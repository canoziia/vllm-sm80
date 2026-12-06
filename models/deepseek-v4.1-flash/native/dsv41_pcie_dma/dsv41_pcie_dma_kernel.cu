// SPDX-License-Identifier: Apache-2.0
// SM80 Copy-Engine Ring DMA collective primitives (lossless BF16).
//
// Data plane runs on dedicated Copy-Engine streams via cudaMemcpyAsync
// (zero SM usage, full PCIe Gen4/Gen5 bidirectional bandwidth, true hardware
// overlap with concurrent GEMM/MoE on compute streams). Control plane uses
// 1-CTA system-scope 64-bit PTX acquire/release flags and <=64-CTA vectorized
// BF16 local reduction kernels.
//
// O(1) Triple-Buffered Ring (K = 3 fixed slots regardless of world_size):
// matches the exact 3-stage slot lifecycle (inbound DMA -> local add/drain ->
// outbound DMA forward) with lightweight bidirectional ACK flow-control so
// slab VRAM stays constant across 2/4/6/8 GPUs with zero pipeline bubbles.
//
// Canonical chunk ownership: rank r owns chunk r = [r * S : (r + 1) * S],
// matching PyTorch dist.reduce_scatter_single / dist.all_gather_single.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace {

constexpr int kRingSlots = 3;

// Zero-SM hardware Command-Processor / Copy-Engine stream memory operations
// loaded lazily from libcuda.so.1 (no link-time -lcuda needed; automatic
// fallback to 1-CTA PTX kernels if unavailable).
using CUdeviceptr_t = unsigned long long;
using CUstream_t = void*;
using CUresult_t = int;
using fn_cuStreamWriteValue64_t = CUresult_t (*)(CUstream_t, CUdeviceptr_t,
                                                 uint64_t, unsigned int);
using fn_cuStreamWaitValue64_t = CUresult_t (*)(CUstream_t, CUdeviceptr_t,
                                                uint64_t, unsigned int);

struct StreamMemOps {
  fn_cuStreamWriteValue64_t write64 = nullptr;
  fn_cuStreamWaitValue64_t wait64 = nullptr;
  bool ready = false;

  StreamMemOps() {
    const char* env = std::getenv("VLLM_DSV41_DMA_HW_MEMOPS");
    if (env && std::strcmp(env, "0") == 0) return;
    void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!h) return;
    write64 = reinterpret_cast<fn_cuStreamWriteValue64_t>(
        dlsym(h, "cuStreamWriteValue64_v2"));
    if (!write64) {
      write64 = reinterpret_cast<fn_cuStreamWriteValue64_t>(
          dlsym(h, "cuStreamWriteValue64"));
    }
    wait64 = reinterpret_cast<fn_cuStreamWaitValue64_t>(
        dlsym(h, "cuStreamWaitValue64_v2"));
    if (!wait64) {
      wait64 = reinterpret_cast<fn_cuStreamWaitValue64_t>(
          dlsym(h, "cuStreamWaitValue64"));
    }
    ready = (write64 != nullptr && wait64 != nullptr);
  }
};

static inline const StreamMemOps& get_memops() {
  static StreamMemOps ops;
  return ops;
}

constexpr unsigned int kCuWaitGeq = 0x0u;
constexpr unsigned int kCuWaitEq = 0x1u;
constexpr unsigned int kCuWriteDefault = 0x0u;

static __device__ __forceinline__ uint64_t ld_acq_sys_u64(const uint64_t* ptr) {
  uint64_t val;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
               : "=l"(val)
               : "l"(ptr)
               : "memory");
  return val;
}

static __device__ __forceinline__ void st_rel_sys_u64(uint64_t* ptr,
                                                      uint64_t val) {
  asm volatile("st.release.sys.global.u64 [%0], %1;"
               :
               : "l"(ptr), "l"(val)
               : "memory");
}

__global__ void dma_publish_flag_kernel(uint64_t* remote_flag,
                                        uint64_t expected) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    st_rel_sys_u64(remote_flag, expected);
  }
}

__global__ void dma_wait_flag_kernel(const uint64_t* local_flag,
                                     uint64_t expected) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    while (ld_acq_sys_u64(local_flag) < expected) {
    }
  }
}

static inline void hw_publish_u64(uint64_t* remote_flag, uint64_t val,
                                  cudaStream_t st) {
  const auto& ops = get_memops();
  if (ops.ready) {
    ops.write64(reinterpret_cast<CUstream_t>(st),
                reinterpret_cast<CUdeviceptr_t>(remote_flag), val,
                kCuWriteDefault);
  } else {
    dma_publish_flag_kernel<<<1, 1, 0, st>>>(remote_flag, val);
  }
}

static inline void hw_wait_geq_u64(const uint64_t* local_flag,
                                   uint64_t expected, cudaStream_t st) {
  const auto& ops = get_memops();
  if (ops.ready) {
    ops.wait64(reinterpret_cast<CUstream_t>(st),
               reinterpret_cast<CUdeviceptr_t>(local_flag), expected,
               kCuWaitGeq);
  } else {
    dma_wait_flag_kernel<<<1, 1, 0, st>>>(local_flag, expected);
  }
}

static inline void hw_wait_reset_u64(uint64_t* local_flag, cudaStream_t st) {
  const auto& ops = get_memops();
  if (ops.ready) {
    ops.wait64(reinterpret_cast<CUstream_t>(st),
               reinterpret_cast<CUdeviceptr_t>(local_flag), 1ULL, kCuWaitEq);
    ops.write64(reinterpret_cast<CUstream_t>(st),
                reinterpret_cast<CUdeviceptr_t>(local_flag), 0ULL,
                kCuWriteDefault);
  } else {
    dma_wait_flag_kernel<<<1, 1, 0, st>>>(local_flag, 1ULL);
    dma_publish_flag_kernel<<<1, 1, 0, st>>>(local_flag, 0ULL);
  }
}

// Single-launch vectorized local gather of 5 peer slots into out[0..5] (16B aligned).
__global__ void dma_gather_5slots_kernel(
    uint8_t* __restrict__ out_base,
    const uint8_t* __restrict__ my_slab,
    int64_t chunk_bytes,
    int64_t slab_stride,
    int my_rank) {
  const int slot_idx = blockIdx.y;  // 0..4
  const int r = (slot_idx < my_rank) ? slot_idx : (slot_idx + 1);
  const uint4* src = reinterpret_cast<const uint4*>(
      my_slab + static_cast<int64_t>(r) * slab_stride);
  uint4* dst = reinterpret_cast<uint4*>(
      out_base + static_cast<int64_t>(r) * chunk_bytes);
  const int64_t n_vec = chunk_bytes >> 4;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = idx; i < n_vec; i += stride) {
    dst[i] = src[i];
  }
}

__device__ __forceinline__ uint32_t add_bf16x2_f32(uint32_t x, uint32_t y) {
  __nv_bfloat162 bx = *reinterpret_cast<__nv_bfloat162*>(&x);
  __nv_bfloat162 by = *reinterpret_cast<__nv_bfloat162*>(&y);
  float2 fx = __bfloat1622float2(bx);
  float2 fy = __bfloat1622float2(by);
  float2 fz = make_float2(fx.x + fy.x, fx.y + fy.y);
  __nv_bfloat162 bz = __float22bfloat162_rn(fz);
  return *reinterpret_cast<uint32_t*>(&bz);
}

// Vectorized BF16 local add: out[i] = bf16(f32(a[i]) + f32(b[i])), 8 BF16/thread.
__global__ void dma_add_bf16_kernel(const __nv_bfloat16* __restrict__ a,
                                    const __nv_bfloat16* __restrict__ b,
                                    __nv_bfloat16* __restrict__ out,
                                    int64_t n_vec8) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const uint4* a4 = reinterpret_cast<const uint4*>(a);
  const uint4* b4 = reinterpret_cast<const uint4*>(b);
  uint4* o4 = reinterpret_cast<uint4*>(out);
  for (int64_t i = idx; i < n_vec8; i += stride) {
    uint4 va = a4[i];
    uint4 vb = b4[i];
    uint4 vo;
    vo.x = add_bf16x2_f32(va.x, vb.x);
    vo.y = add_bf16x2_f32(va.y, vb.y);
    vo.z = add_bf16x2_f32(va.z, vb.z);
    vo.w = add_bf16x2_f32(va.w, vb.w);
    o4[i] = vo;
  }
}

// 128-byte cacheline stride per flag slot (16 * 8 bytes).
static inline uint64_t* data_flag_slot(uint64_t* base, int slot) {
  return base + slot * 16;
}

static inline uint64_t* ack_flag_slot(uint64_t* base, int slot) {
  return base + (kRingSlots + slot) * 16;
}

struct CeRingChannel {
  int rank = 0;
  int world = 0;
  int64_t max_chunk_bytes = 0;
  void* local_slab = nullptr;
  void* next_slab = nullptr;
  uint64_t* local_flags = nullptr;
  uint64_t* next_flags = nullptr;
  uint64_t* prev_flags = nullptr;
  cudaStream_t copy_stream = nullptr;
  cudaStream_t add_stream = nullptr;
  cudaEvent_t ev_entry = nullptr;
  cudaEvent_t ev_copy0_done = nullptr;
  cudaEvent_t ev_add_hop[16] = {nullptr};
  cudaEvent_t ev_ag_hop[16] = {nullptr};
  cudaEvent_t ev_exit_add = nullptr;
  cudaEvent_t ev_exit_copy = nullptr;
  uint64_t seq = 0;

  ~CeRingChannel() {
    if (copy_stream) cudaStreamDestroy(copy_stream);
    if (add_stream) cudaStreamDestroy(add_stream);
    if (ev_entry) cudaEventDestroy(ev_entry);
    if (ev_copy0_done) cudaEventDestroy(ev_copy0_done);
    if (ev_exit_add) cudaEventDestroy(ev_exit_add);
    if (ev_exit_copy) cudaEventDestroy(ev_exit_copy);
    for (int i = 0; i < 16; ++i) {
      if (ev_add_hop[i]) cudaEventDestroy(ev_add_hop[i]);
      if (ev_ag_hop[i]) cudaEventDestroy(ev_ag_hop[i]);
    }
  }
};

static std::unordered_map<int, std::unique_ptr<CeRingChannel>> g_channels;

CeRingChannel* get_chan(int chan_id) {
  auto it = g_channels.find(chan_id);
  TORCH_CHECK(it != g_channels.end() && it->second != nullptr,
              "dsv41_pcie_dma channel not initialized: ", chan_id);
  return it->second.get();
}

}  // namespace

int ring_num_slots() { return kRingSlots; }

int can_access_peer(int dev, int peer) {
  int can = 0;
  cudaError_t err = cudaDeviceCanAccessPeer(&can, dev, peer);
  if (err != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return can;
}

int64_t alloc_ipc_buffer(int64_t nbytes) {
  TORCH_CHECK(nbytes > 0, "alloc_ipc_buffer requires nbytes > 0");
  void* ptr = nullptr;
  cudaError_t err = cudaMalloc(&ptr, static_cast<size_t>(nbytes));
  TORCH_CHECK(err == cudaSuccess,
              "cudaMalloc(", nbytes, ") failed: ", cudaGetErrorString(err));
  err = cudaMemset(ptr, 0, static_cast<size_t>(nbytes));
  TORCH_CHECK(err == cudaSuccess,
              "cudaMemset failed: ", cudaGetErrorString(err));
  return reinterpret_cast<int64_t>(ptr);
}

void free_ipc_buffer(int64_t ptr) {
  if (ptr != 0) {
    cudaFree(reinterpret_cast<void*>(ptr));
  }
}

std::vector<uint8_t> get_ipc_handle_bytes(int64_t ptr) {
  cudaIpcMemHandle_t h;
  cudaError_t err = cudaIpcGetMemHandle(&h, reinterpret_cast<void*>(ptr));
  TORCH_CHECK(err == cudaSuccess,
              "cudaIpcGetMemHandle failed: ", cudaGetErrorString(err));
  std::vector<uint8_t> out(sizeof(cudaIpcMemHandle_t));
  std::memcpy(out.data(), &h, sizeof(cudaIpcMemHandle_t));
  return out;
}

int64_t open_ipc_handle_bytes(const std::vector<uint8_t>& bytes) {
  cudaIpcMemHandle_t h;
  TORCH_CHECK(bytes.size() == sizeof(cudaIpcMemHandle_t),
              "invalid cudaIpcMemHandle byte length");
  std::memcpy(&h, bytes.data(), sizeof(cudaIpcMemHandle_t));
  void* ptr = nullptr;
  cudaError_t err =
      cudaIpcOpenMemHandle(&ptr, h, cudaIpcMemLazyEnablePeerAccess);
  TORCH_CHECK(err == cudaSuccess,
              "cudaIpcOpenMemHandle failed: ", cudaGetErrorString(err));
  return reinterpret_cast<int64_t>(ptr);
}

void close_ipc_handle(int64_t ptr) {
  if (ptr != 0) {
    cudaIpcCloseMemHandle(reinterpret_cast<void*>(ptr));
  }
}

void init_channel(int chan_id, int rank, int world, int64_t max_chunk_bytes,
                  int64_t local_slab_ptr, int64_t next_slab_ptr,
                  int64_t local_flags_ptr, int64_t next_flags_ptr,
                  int64_t prev_flags_ptr) {
  TORCH_CHECK(world >= 2 && world <= 16,
              "dsv41_pcie_dma supports world_size in [2, 16], got ", world);
  TORCH_CHECK(rank >= 0 && rank < world, "invalid rank ", rank);
  TORCH_CHECK(max_chunk_bytes > 0 && (max_chunk_bytes % 16) == 0,
              "max_chunk_bytes must be positive and 16-byte aligned");
  TORCH_CHECK(prev_flags_ptr != 0, "prev_flags_ptr must be non-null");

  auto c = std::make_unique<CeRingChannel>();
  c->rank = rank;
  c->world = world;
  c->max_chunk_bytes = max_chunk_bytes;
  c->local_slab = reinterpret_cast<void*>(local_slab_ptr);
  c->next_slab = reinterpret_cast<void*>(next_slab_ptr);
  c->local_flags = reinterpret_cast<uint64_t*>(local_flags_ptr);
  c->next_flags = reinterpret_cast<uint64_t*>(next_flags_ptr);
  c->prev_flags = reinterpret_cast<uint64_t*>(prev_flags_ptr);
  c->seq = 0;

  int least_prio = 0, greatest_prio = 0;
  cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
  TORCH_CHECK(cudaStreamCreateWithPriority(&c->copy_stream,
                                           cudaStreamNonBlocking,
                                           greatest_prio) == cudaSuccess);
  TORCH_CHECK(cudaStreamCreateWithPriority(&c->add_stream,
                                           cudaStreamNonBlocking,
                                           greatest_prio) == cudaSuccess);
  TORCH_CHECK(cudaEventCreateWithFlags(&c->ev_entry, cudaEventDisableTiming) ==
              cudaSuccess);
  TORCH_CHECK(cudaEventCreateWithFlags(&c->ev_copy0_done,
                                       cudaEventDisableTiming) == cudaSuccess);
  TORCH_CHECK(cudaEventCreateWithFlags(&c->ev_exit_add,
                                       cudaEventDisableTiming) == cudaSuccess);
  TORCH_CHECK(cudaEventCreateWithFlags(&c->ev_exit_copy,
                                       cudaEventDisableTiming) == cudaSuccess);
  for (int i = 0; i < 16; ++i) {
    TORCH_CHECK(cudaEventCreateWithFlags(&c->ev_add_hop[i],
                                         cudaEventDisableTiming) ==
                cudaSuccess);
    TORCH_CHECK(cudaEventCreateWithFlags(&c->ev_ag_hop[i],
                                         cudaEventDisableTiming) ==
                cudaSuccess);
  }
  g_channels[chan_id] = std::move(c);
}


// Vectorized Block-32 symmetric INT8 + FP16-scale quantize:
//   inp: [chunk_elems] bf16 (chunk_elems % 32 == 0)
//   out_bytes layout: [chunk_elems] int8_t followed by [chunk_elems / 32] __half scales.
// 4 threads per 32-element block, each thread handles 8 BF16 elements (128-bit load, 64-bit store).
__global__ void dma_quant_bf16_to_int8_blk32_kernel(
    const __nv_bfloat16* __restrict__ inp,
    uint8_t* __restrict__ out_bytes,
    int64_t n_blocks32) {
  int8_t* q_ptr = reinterpret_cast<int8_t*>(out_bytes);
  __half* s_ptr = reinterpret_cast<__half*>(out_bytes + n_blocks32 * 32);
  const uint4* inp4 = reinterpret_cast<const uint4*>(inp);
  uint2* q2 = reinterpret_cast<uint2*>(q_ptr);

  const int64_t lane_in_blk = threadIdx.x & 3;
  const int64_t blk_start = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 2;
  const int64_t blk_stride = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 2;

  for (int64_t b = blk_start; b < n_blocks32; b += blk_stride) {
    const int64_t v_idx = b * 4 + lane_in_blk;
    uint4 v = inp4[v_idx];
    float f[8];
    const uint32_t words[4] = {v.x, v.y, v.z, v.w};
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      __nv_bfloat162 bx = *reinterpret_cast<const __nv_bfloat162*>(&words[i]);
      float2 fx = __bfloat1622float2(bx);
      f[2 * i] = fx.x;
      f[2 * i + 1] = fx.y;
      amax = fmaxf(amax, fmaxf(fabsf(fx.x), fabsf(fx.y)));
    }
    // 4-thread warp-subgroup reduction (zero SMEM, zero __syncthreads)
    const unsigned sub_mask = 0xFu << (threadIdx.x & 28);
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 2));

    // Clamp tiny/zero amax safely; round scale to __half so quant & dequant match exactly.
    float raw_scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    __half h_scale = __float2half_rn(raw_scale);
    float f_scale = __half2float(h_scale);
    if (amax > 0.0f && f_scale == 0.0f) {
      // Handle subnormal amax that underflowed fp16: bump to smallest positive fp16
      unsigned short min_pos = 1;
      h_scale = *reinterpret_cast<const __half*>(&min_pos);
      f_scale = __half2float(h_scale);
    }
    float inv_scale = (f_scale > 0.0f) ? (1.0f / f_scale) : 0.0f;

    uint32_t p0 = 0, p1 = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      int qv = __float2int_rn(f[i] * inv_scale);
      qv = max(-127, min(127, qv));
      p0 |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qv))) << (i * 8));
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      int qv = __float2int_rn(f[i + 4] * inv_scale);
      qv = max(-127, min(127, qv));
      p1 |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qv))) << (i * 8));
    }
    q2[v_idx] = make_uint2(p0, p1);
    if (lane_in_blk == 0) {
      s_ptr[b] = h_scale;
    }
  }
}

// Vectorized Block-32 symmetric INT8 + FP16-scale dequantize -> BF16.
__global__ void dma_dequant_int8_blk32_to_bf16_kernel(
    const uint8_t* __restrict__ inp_bytes,
    __nv_bfloat16* __restrict__ out,
    int64_t n_blocks32) {
  const int8_t* q_ptr = reinterpret_cast<const int8_t*>(inp_bytes);
  const __half* s_ptr = reinterpret_cast<const __half*>(inp_bytes + n_blocks32 * 32);
  const uint2* q2 = reinterpret_cast<const uint2*>(q_ptr);
  uint4* out4 = reinterpret_cast<uint4*>(out);

  const int64_t lane_in_blk = threadIdx.x & 3;
  const int64_t blk_start = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 2;
  const int64_t blk_stride = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 2;

  for (int64_t b = blk_start; b < n_blocks32; b += blk_stride) {
    const int64_t v_idx = b * 4 + lane_in_blk;
    const uint2 pv = q2[v_idx];
    const float sc = __half2float(s_ptr[b]);
    const int8_t* qb = reinterpret_cast<const int8_t*>(&pv);

    uint4 vo;
    __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(qb[0] * sc, qb[1] * sc));
    __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(qb[2] * sc, qb[3] * sc));
    __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(qb[4] * sc, qb[5] * sc));
    __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(qb[6] * sc, qb[7] * sc));
    vo.x = *reinterpret_cast<uint32_t*>(&b0);
    vo.y = *reinterpret_cast<uint32_t*>(&b1);
    vo.z = *reinterpret_cast<uint32_t*>(&b2);
    vo.w = *reinterpret_cast<uint32_t*>(&b3);
    out4[v_idx] = vo;
  }
}

// In-place Block-32 INT8 dequant + BF16 add + Block-32 INT8 requant.
// All 4 threads of each 32-element block are in the same warp and finish
// reading q2/s_ptr before the warp-subgroup shuffle, so in-place update is
// completely race-free with zero extra scratch buffer.
__global__ void dma_dequant_add_requant_int8_blk32_kernel(
    uint8_t* __restrict__ inout_bytes,
    const __nv_bfloat16* __restrict__ add_bf16,
    int64_t n_blocks32) {
  int8_t* q_ptr = reinterpret_cast<int8_t*>(inout_bytes);
  __half* s_ptr = reinterpret_cast<__half*>(inout_bytes + n_blocks32 * 32);
  uint2* q2 = reinterpret_cast<uint2*>(q_ptr);
  const uint4* add4 = reinterpret_cast<const uint4*>(add_bf16);

  const int64_t lane_in_blk = threadIdx.x & 3;
  const int64_t blk_start =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 2;
  const int64_t blk_stride =
      (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 2;
  const unsigned sub_mask = 0xFu << (threadIdx.x & 28);

  for (int64_t b = blk_start; b < n_blocks32; b += blk_stride) {
    const int64_t v_idx = b * 4 + lane_in_blk;
    const uint2 pv = q2[v_idx];
    const float in_sc = __half2float(s_ptr[b]);
    const int8_t* qb = reinterpret_cast<const int8_t*>(&pv);
    const uint4 av = add4[v_idx];
    const uint32_t words[4] = {av.x, av.y, av.z, av.w};

    float f[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      __nv_bfloat162 bx = *reinterpret_cast<const __nv_bfloat162*>(&words[i]);
      float2 fx = __bfloat1622float2(bx);
      float v0 = qb[2 * i] * in_sc + fx.x;
      float v1 = qb[2 * i + 1] * in_sc + fx.y;
      f[2 * i] = v0;
      f[2 * i + 1] = v1;
      amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 2));

    float raw_scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    __half h_scale = __float2half_rn(raw_scale);
    float f_scale = __half2float(h_scale);
    if (amax > 0.0f && f_scale == 0.0f) {
      unsigned short min_pos = 1;
      h_scale = *reinterpret_cast<const __half*>(&min_pos);
      f_scale = __half2float(h_scale);
    }
    float inv_scale = (f_scale > 0.0f) ? (1.0f / f_scale) : 0.0f;

    uint32_t p0 = 0, p1 = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      int qv = __float2int_rn(f[i] * inv_scale);
      qv = max(-127, min(127, qv));
      p0 |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qv))) << (i * 8));
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      int qv = __float2int_rn(f[i + 4] * inv_scale);
      qv = max(-127, min(127, qv));
      p1 |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qv))) << (i * 8));
    }
    q2[v_idx] = make_uint2(p0, p1);
    if (lane_in_blk == 0) {
      s_ptr[b] = h_scale;
    }
  }
}

// Final hop of Block-32 INT8 Ring Reduce-Scatter: dequant INT8 + add BF16 -> BF16.
__global__ void dma_dequant_add_to_bf16_kernel(
    const uint8_t* __restrict__ inp_bytes,
    const __nv_bfloat16* __restrict__ add_bf16,
    __nv_bfloat16* __restrict__ out,
    int64_t n_blocks32) {
  const int8_t* q_ptr = reinterpret_cast<const int8_t*>(inp_bytes);
  const __half* s_ptr = reinterpret_cast<const __half*>(inp_bytes + n_blocks32 * 32);
  const uint2* q2 = reinterpret_cast<const uint2*>(q_ptr);
  const uint4* add4 = reinterpret_cast<const uint4*>(add_bf16);
  uint4* out4 = reinterpret_cast<uint4*>(out);

  const int64_t lane_in_blk = threadIdx.x & 3;
  const int64_t blk_start =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 2;
  const int64_t blk_stride =
      (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 2;

  for (int64_t b = blk_start; b < n_blocks32; b += blk_stride) {
    const int64_t v_idx = b * 4 + lane_in_blk;
    const uint2 pv = q2[v_idx];
    const float sc = __half2float(s_ptr[b]);
    const int8_t* qb = reinterpret_cast<const int8_t*>(&pv);
    const uint4 av = add4[v_idx];
    const uint32_t words[4] = {av.x, av.y, av.z, av.w};

    uint4 vo;
    uint32_t* owords = reinterpret_cast<uint32_t*>(&vo);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      __nv_bfloat162 bx = *reinterpret_cast<const __nv_bfloat162*>(&words[i]);
      float2 fx = __bfloat1622float2(bx);
      __nv_bfloat162 res = __float22bfloat162_rn(
          make_float2(qb[2 * i] * sc + fx.x, qb[2 * i + 1] * sc + fx.y));
      owords[i] = *reinterpret_cast<const uint32_t*>(&res);
    }
    out4[v_idx] = vo;
  }
}

// Block-32 INT8 compressed Copy-Engine Ring Reduce-Scatter:
//   inp: [W*S, H] bf16 -> out: [S, H] bf16
//   q_scratch: contiguous uint8 buffer with numel >= chunk_elems * 17 / 16
// Cuts PCIe traffic by 1.88x vs BF16 while keeping Copy-Engine immunity to
// cross-socket SM posted-write contention and leaving SMs free for MoE overlap.
void ce_reduce_scatter_int8(int chan_id, torch::Tensor inp, torch::Tensor out,
                            torch::Tensor q_scratch,
                            int64_t caller_stream_int) {
  auto* c = get_chan(chan_id);
  const int W = c->world;
  const int r = c->rank;
  TORCH_CHECK(inp.scalar_type() == torch::kBFloat16 &&
                  out.scalar_type() == torch::kBFloat16,
              "ce_reduce_scatter_int8 requires bfloat16 inp and out");
  TORCH_CHECK(q_scratch.scalar_type() == torch::kUInt8 &&
                  q_scratch.is_contiguous(),
              "ce_reduce_scatter_int8 requires contiguous uint8 q_scratch");
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous(),
              "ce_reduce_scatter_int8 requires contiguous inp and out");
  const int64_t total_elems = inp.numel();
  TORCH_CHECK(total_elems % (W * 32) == 0,
              "inp numel must be divisible by world * 32");
  const int64_t chunk_elems = total_elems / W;
  TORCH_CHECK(out.numel() == chunk_elems, "out numel mismatch");
  const int64_t n_blocks32 = chunk_elems / 32;
  const int64_t packed_bytes = chunk_elems + n_blocks32 * 2;
  TORCH_CHECK(q_scratch.numel() >= packed_bytes, "q_scratch too small");
  TORCH_CHECK(packed_bytes <= c->max_chunk_bytes,
              "packed_bytes exceeds channel max_chunk_bytes");

  cudaStream_t caller_s = reinterpret_cast<cudaStream_t>(caller_stream_int);
  const __nv_bfloat16* inp_ptr =
      reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr());
  __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  uint8_t* q_ptr = reinterpret_cast<uint8_t*>(q_scratch.data_ptr());
  uint8_t* local_base = reinterpret_cast<uint8_t*>(c->local_slab);
  uint8_t* next_base = reinterpret_cast<uint8_t*>(c->next_slab);

  const int threads = 256;
  const int q_grid = static_cast<int>(
      std::min<int64_t>(64, (n_blocks32 * 4 + threads - 1) / threads));
  const int add_grid = static_cast<int>(
      std::min<int64_t>(64, (n_blocks32 * 4 + threads - 1) / threads));

  // Quantize hop-0 send chunk on caller_s before releasing copy_stream.
  const int send_chunk0 = (r - 1 + W) % W;
  dma_quant_bf16_to_int8_blk32_kernel<<<q_grid, threads, 0, caller_s>>>(
      inp_ptr + send_chunk0 * chunk_elems, q_ptr, n_blocks32);

  cudaEventRecord(c->ev_entry, caller_s);
  cudaStreamWaitEvent(c->copy_stream, c->ev_entry, 0);
  cudaStreamWaitEvent(c->add_stream, c->ev_entry, 0);

  for (int h = 0; h < W - 1; ++h) {
    const uint64_t s_seq = ++c->seq;
    const int slot = static_cast<int>((s_seq - 1) % kRingSlots);
    const uint64_t prev_seq = s_seq - 1;
    const int prev_slot =
        (h > 0) ? static_cast<int>((prev_seq - 1) % kRingSlots) : 0;

    const int recv_chunk = (r - 2 - h + 2 * W) % W;
    const uint8_t* src_base =
        (h == 0) ? q_ptr : (local_base + prev_slot * c->max_chunk_bytes);
    uint8_t* dst_remote = next_base + slot * c->max_chunk_bytes;
    uint8_t* recv_local = local_base + slot * c->max_chunk_bytes;
    const __nv_bfloat16* local_add_src = inp_ptr + recv_chunk * chunk_elems;

    if (h > 0) {
      cudaStreamWaitEvent(c->copy_stream, c->ev_add_hop[h - 1], 0);
    }
    if (s_seq > static_cast<uint64_t>(kRingSlots)) {
      hw_wait_geq_u64(ack_flag_slot(c->local_flags, slot), s_seq - kRingSlots,
                      c->copy_stream);
    }
    cudaMemcpyAsync(dst_remote, src_base, packed_bytes,
                    cudaMemcpyDeviceToDevice, c->copy_stream);
    hw_publish_u64(data_flag_slot(c->next_flags, slot), s_seq, c->copy_stream);
    if (h > 0) {
      hw_publish_u64(ack_flag_slot(c->prev_flags, prev_slot), prev_seq,
                     c->copy_stream);
    }

    hw_wait_geq_u64(data_flag_slot(c->local_flags, slot), s_seq, c->add_stream);
    if (h < W - 2) {
      dma_dequant_add_requant_int8_blk32_kernel<<<add_grid, threads, 0,
                                                  c->add_stream>>>(
          recv_local, local_add_src, n_blocks32);
      cudaEventRecord(c->ev_add_hop[h], c->add_stream);
    } else {
      dma_dequant_add_to_bf16_kernel<<<add_grid, threads, 0, c->add_stream>>>(
          recv_local, local_add_src, out_ptr, n_blocks32);
      hw_publish_u64(ack_flag_slot(c->prev_flags, slot), s_seq, c->add_stream);
    }
  }

  cudaEventRecord(c->ev_exit_add, c->add_stream);
  cudaEventRecord(c->ev_exit_copy, c->copy_stream);
  cudaStreamWaitEvent(caller_s, c->ev_exit_add, 0);
  cudaStreamWaitEvent(caller_s, c->ev_exit_copy, 0);
}

// Block-32 INT8 compressed Ring All-Gather with hop-overlapped dequantization:
//   shard: [S, H] bf16 -> out: [W*S, H] bf16 (bitwise identical across ALL W ranks!)
//   q_scratch: contiguous uint8 buffer with numel >= chunk_elems * 17 / 16
void ce_all_gather_int8(int chan_id, torch::Tensor shard, torch::Tensor out,
                        torch::Tensor q_scratch, int64_t caller_stream_int) {
  auto* c = get_chan(chan_id);
  const int W = c->world;
  const int r = c->rank;
  TORCH_CHECK(shard.scalar_type() == torch::kBFloat16 &&
                  out.scalar_type() == torch::kBFloat16,
              "ce_all_gather_int8 requires bfloat16 shard and out");
  TORCH_CHECK(q_scratch.scalar_type() == torch::kUInt8 && q_scratch.is_contiguous(),
              "ce_all_gather_int8 requires contiguous uint8 q_scratch");
  TORCH_CHECK(shard.is_contiguous() && out.is_contiguous(),
              "ce_all_gather_int8 requires contiguous shard and out");
  const int64_t chunk_elems = shard.numel();
  TORCH_CHECK(chunk_elems % 32 == 0, "shard numel must be divisible by 32");
  TORCH_CHECK(out.numel() == chunk_elems * W, "out numel mismatch");
  const int64_t n_blocks32 = chunk_elems / 32;
  const int64_t packed_bytes = chunk_elems + n_blocks32 * 2;
  TORCH_CHECK(q_scratch.numel() >= packed_bytes, "q_scratch too small");
  TORCH_CHECK(packed_bytes <= c->max_chunk_bytes,
              "packed_bytes exceeds channel max_chunk_bytes");

  cudaStream_t caller_s = reinterpret_cast<cudaStream_t>(caller_stream_int);
  const __nv_bfloat16* shard_ptr =
      reinterpret_cast<const __nv_bfloat16*>(shard.data_ptr());
  __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  uint8_t* q_ptr = reinterpret_cast<uint8_t*>(q_scratch.data_ptr());
  uint8_t* local_base = reinterpret_cast<uint8_t*>(c->local_slab);
  uint8_t* next_base = reinterpret_cast<uint8_t*>(c->next_slab);

  // 1. Quantize local shard into q_scratch on caller stream (~6.5 us for S=768, H=5120)
  const int q_threads = 256;
  const int q_grid = static_cast<int>(
      std::min<int64_t>(256, (n_blocks32 * 4 + q_threads - 1) / q_threads));
  dma_quant_bf16_to_int8_blk32_kernel<<<q_grid, q_threads, 0, caller_s>>>(
      shard_ptr, q_ptr, n_blocks32);

  cudaEventRecord(c->ev_entry, caller_s);
  cudaStreamWaitEvent(c->copy_stream, c->ev_entry, 0);
  cudaStreamWaitEvent(c->add_stream, c->ev_entry, 0);

  // 2. Dequantize local shard into out[r] on add_stream so ALL W ranks get
  //    bitwise identical outputs (hidden behind hop 0 PCIe DMA!).
  const int dq_grid = static_cast<int>(
      std::min<int64_t>(128, (n_blocks32 * 4 + q_threads - 1) / q_threads));
  dma_dequant_int8_blk32_to_bf16_kernel<<<dq_grid, q_threads, 0, c->add_stream>>>(
      q_ptr, out_ptr + r * chunk_elems, n_blocks32);

  // 3. Pipelined W-1 ring hops with hop-overlapped dequantization on add_stream
  for (int h = 0; h < W - 1; ++h) {
    const uint64_t s_seq = ++c->seq;
    const int slot = static_cast<int>((s_seq - 1) % kRingSlots);
    const uint64_t prev_seq = s_seq - 1;
    const int prev_slot =
        (h > 0) ? static_cast<int>((prev_seq - 1) % kRingSlots) : 0;

    const int recv_chunk = (r - 1 - h + 2 * W) % W;
    const uint8_t* src_base =
        (h == 0) ? q_ptr : (local_base + prev_slot * c->max_chunk_bytes);
    uint8_t* dst_remote = next_base + slot * c->max_chunk_bytes;
    const uint8_t* recv_local = local_base + slot * c->max_chunk_bytes;

    if (h > 0) {
      hw_wait_geq_u64(data_flag_slot(c->local_flags, prev_slot), prev_seq,
                      c->copy_stream);
    }
    if (s_seq > static_cast<uint64_t>(kRingSlots)) {
      hw_wait_geq_u64(ack_flag_slot(c->local_flags, slot), s_seq - kRingSlots,
                      c->copy_stream);
    }
    cudaMemcpyAsync(dst_remote, src_base, packed_bytes,
                    cudaMemcpyDeviceToDevice, c->copy_stream);
    hw_publish_u64(data_flag_slot(c->next_flags, slot), s_seq, c->copy_stream);
    if (h > 0) {
      cudaStreamWaitEvent(c->copy_stream, c->ev_ag_hop[h - 1], 0);
      hw_publish_u64(ack_flag_slot(c->prev_flags, prev_slot), prev_seq,
                     c->copy_stream);
    }

    hw_wait_geq_u64(data_flag_slot(c->local_flags, slot), s_seq, c->add_stream);
    dma_dequant_int8_blk32_to_bf16_kernel<<<dq_grid, q_threads, 0, c->add_stream>>>(
        recv_local, out_ptr + recv_chunk * chunk_elems, n_blocks32);
    if (h < W - 2) {
      cudaEventRecord(c->ev_ag_hop[h], c->add_stream);
    } else {
      hw_publish_u64(ack_flag_slot(c->prev_flags, slot), s_seq, c->add_stream);
    }
  }

  cudaEventRecord(c->ev_exit_add, c->add_stream);
  cudaEventRecord(c->ev_exit_copy, c->copy_stream);
  cudaStreamWaitEvent(caller_s, c->ev_exit_add, 0);
  cudaStreamWaitEvent(caller_s, c->ev_exit_copy, 0);
}

// Canonical Ring Reduce-Scatter: inp [M, H] bf16 -> out [M/W, H] bf16
// Rank r receives the reduced sum of chunk r = [r * S : (r + 1) * S].
void ce_reduce_scatter(int chan_id, torch::Tensor inp, torch::Tensor out,
                       int64_t caller_stream_int) {
  auto* c = get_chan(chan_id);
  const int W = c->world;
  const int r = c->rank;
  TORCH_CHECK(inp.scalar_type() == torch::kBFloat16 &&
                  out.scalar_type() == torch::kBFloat16,
              "ce_reduce_scatter requires bfloat16 tensors");
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous(),
              "ce_reduce_scatter requires contiguous tensors");
  const int64_t total_elems = inp.numel();
  TORCH_CHECK(total_elems % (W * 8) == 0,
              "numel must be divisible by world * 8");
  const int64_t chunk_elems = total_elems / W;
  TORCH_CHECK(out.numel() == chunk_elems, "out numel mismatch");
  const int64_t chunk_bytes = chunk_elems * 2;
  TORCH_CHECK(chunk_bytes <= c->max_chunk_bytes,
              "chunk_bytes exceeds channel max_chunk_bytes");

  cudaStream_t caller_s = reinterpret_cast<cudaStream_t>(caller_stream_int);
  const __nv_bfloat16* inp_ptr =
      reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr());
  __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  uint8_t* local_base = reinterpret_cast<uint8_t*>(c->local_slab);
  uint8_t* next_base = reinterpret_cast<uint8_t*>(c->next_slab);

  cudaEventRecord(c->ev_entry, caller_s);
  cudaStreamWaitEvent(c->copy_stream, c->ev_entry, 0);
  cudaStreamWaitEvent(c->add_stream, c->ev_entry, 0);

  for (int h = 0; h < W - 1; ++h) {
    const uint64_t s_seq = ++c->seq;
    const int slot = static_cast<int>((s_seq - 1) % kRingSlots);
    const uint64_t prev_seq = s_seq - 1;
    const int prev_slot =
        (h > 0) ? static_cast<int>((prev_seq - 1) % kRingSlots) : 0;

    const int send_chunk = (r - 1 - h + 2 * W) % W;
    const int recv_chunk = (r - 2 - h + 2 * W) % W;
    const __nv_bfloat16* src_base =
        (h == 0) ? (inp_ptr + send_chunk * chunk_elems)
                 : reinterpret_cast<const __nv_bfloat16*>(
                       local_base + prev_slot * c->max_chunk_bytes);
    __nv_bfloat16* dst_remote = reinterpret_cast<__nv_bfloat16*>(
        next_base + slot * c->max_chunk_bytes);
    __nv_bfloat16* recv_local = reinterpret_cast<__nv_bfloat16*>(
        local_base + slot * c->max_chunk_bytes);
    const __nv_bfloat16* local_add_src = inp_ptr + recv_chunk * chunk_elems;
    __nv_bfloat16* local_add_dst = (h == W - 2) ? out_ptr : recv_local;

    if (h > 0) {
      cudaStreamWaitEvent(c->copy_stream, c->ev_add_hop[h - 1], 0);
    }
    if (s_seq > static_cast<uint64_t>(kRingSlots)) {
      hw_wait_geq_u64(ack_flag_slot(c->local_flags, slot), s_seq - kRingSlots,
                      c->copy_stream);
    }
    cudaMemcpyAsync(dst_remote, src_base, chunk_bytes, cudaMemcpyDeviceToDevice,
                    c->copy_stream);
    hw_publish_u64(data_flag_slot(c->next_flags, slot), s_seq, c->copy_stream);
    if (h > 0) {
      hw_publish_u64(ack_flag_slot(c->prev_flags, prev_slot), prev_seq,
                     c->copy_stream);
    }

    hw_wait_geq_u64(data_flag_slot(c->local_flags, slot), s_seq, c->add_stream);
    const int64_t n_vec8 = chunk_elems / 8;
    const int grid =
        static_cast<int>(std::min<int64_t>(64, (n_vec8 + 255) / 256));
    dma_add_bf16_kernel<<<grid, 256, 0, c->add_stream>>>(
        recv_local, local_add_src, local_add_dst, n_vec8);
    if (h < W - 2) {
      cudaEventRecord(c->ev_add_hop[h], c->add_stream);
    } else {
      hw_publish_u64(ack_flag_slot(c->prev_flags, slot), s_seq, c->add_stream);
    }
  }

  cudaEventRecord(c->ev_exit_add, c->add_stream);
  cudaEventRecord(c->ev_exit_copy, c->copy_stream);
  cudaStreamWaitEvent(caller_s, c->ev_exit_add, 0);
  cudaStreamWaitEvent(caller_s, c->ev_exit_copy, 0);
}

// Canonical Ring All-Gather: shard [M/W, H] bf16 -> out [M, H] bf16
// Rank r supplies chunk r = [r * S : (r + 1) * S].
void ce_all_gather(int chan_id, torch::Tensor shard, torch::Tensor out,
                   int64_t caller_stream_int) {
  auto* c = get_chan(chan_id);
  const int W = c->world;
  const int r = c->rank;
  TORCH_CHECK(shard.scalar_type() == torch::kBFloat16 &&
                  out.scalar_type() == torch::kBFloat16,
              "ce_all_gather requires bfloat16 tensors");
  TORCH_CHECK(shard.is_contiguous() && out.is_contiguous(),
              "ce_all_gather requires contiguous tensors");
  const int64_t chunk_elems = shard.numel();
  TORCH_CHECK(chunk_elems % 8 == 0, "shard numel must be divisible by 8");
  TORCH_CHECK(out.numel() == chunk_elems * W, "out numel mismatch");
  const int64_t chunk_bytes = chunk_elems * 2;
  TORCH_CHECK(chunk_bytes <= c->max_chunk_bytes,
              "chunk_bytes exceeds channel max_chunk_bytes");

  cudaStream_t caller_s = reinterpret_cast<cudaStream_t>(caller_stream_int);
  const __nv_bfloat16* shard_ptr =
      reinterpret_cast<const __nv_bfloat16*>(shard.data_ptr());
  __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  uint8_t* local_base = reinterpret_cast<uint8_t*>(c->local_slab);
  uint8_t* next_base = reinterpret_cast<uint8_t*>(c->next_slab);

  cudaEventRecord(c->ev_entry, caller_s);
  cudaStreamWaitEvent(c->copy_stream, c->ev_entry, 0);
  cudaStreamWaitEvent(c->add_stream, c->ev_entry, 0);

  // Copy local shard into out[r] if not already aliased there
  if (out_ptr + r * chunk_elems != shard_ptr) {
    cudaMemcpyAsync(out_ptr + r * chunk_elems, shard_ptr, chunk_bytes,
                    cudaMemcpyDeviceToDevice, c->add_stream);
  }

  for (int h = 0; h < W - 1; ++h) {
    const uint64_t s_seq = ++c->seq;
    const int slot = static_cast<int>((s_seq - 1) % kRingSlots);
    const uint64_t prev_seq = s_seq - 1;
    const int prev_slot =
        (h > 0) ? static_cast<int>((prev_seq - 1) % kRingSlots) : 0;

    const int recv_chunk = (r - 1 - h + 2 * W) % W;
    const __nv_bfloat16* src_base =
        (h == 0) ? shard_ptr
                 : reinterpret_cast<const __nv_bfloat16*>(
                       local_base + prev_slot * c->max_chunk_bytes);
    __nv_bfloat16* dst_remote = reinterpret_cast<__nv_bfloat16*>(
        next_base + slot * c->max_chunk_bytes);
    __nv_bfloat16* recv_local = reinterpret_cast<__nv_bfloat16*>(
        local_base + slot * c->max_chunk_bytes);

    if (h > 0) {
      hw_wait_geq_u64(data_flag_slot(c->local_flags, prev_slot), prev_seq,
                      c->copy_stream);
    }
    if (s_seq > static_cast<uint64_t>(kRingSlots)) {
      hw_wait_geq_u64(ack_flag_slot(c->local_flags, slot), s_seq - kRingSlots,
                      c->copy_stream);
    }
    cudaMemcpyAsync(dst_remote, src_base, chunk_bytes, cudaMemcpyDeviceToDevice,
                    c->copy_stream);
    hw_publish_u64(data_flag_slot(c->next_flags, slot), s_seq, c->copy_stream);
    if (h > 0) {
      cudaStreamWaitEvent(c->copy_stream, c->ev_ag_hop[h - 1], 0);
      hw_publish_u64(ack_flag_slot(c->prev_flags, prev_slot), prev_seq,
                     c->copy_stream);
    }

    hw_wait_geq_u64(data_flag_slot(c->local_flags, slot), s_seq, c->add_stream);
    cudaMemcpyAsync(out_ptr + recv_chunk * chunk_elems, recv_local, chunk_bytes,
                    cudaMemcpyDeviceToDevice, c->add_stream);
    if (h < W - 2) {
      cudaEventRecord(c->ev_ag_hop[h], c->add_stream);
    } else {
      hw_publish_u64(ack_flag_slot(c->prev_flags, slot), s_seq, c->add_stream);
    }
  }

  cudaEventRecord(c->ev_exit_add, c->add_stream);
  cudaEventRecord(c->ev_exit_copy, c->copy_stream);
  cudaStreamWaitEvent(caller_s, c->ev_exit_add, 0);
  cudaStreamWaitEvent(caller_s, c->ev_exit_copy, 0);
}

// Unified in-place Ring All-Reduce: zero caller-stream bounce between RS & AG.
void ce_all_reduce_inplace(int chan_id, torch::Tensor buf,
                           int64_t caller_stream_int) {
  auto* c = get_chan(chan_id);
  const int W = c->world;
  const int r = c->rank;
  TORCH_CHECK(buf.scalar_type() == torch::kBFloat16,
              "ce_all_reduce_inplace requires bfloat16 tensor");
  TORCH_CHECK(buf.is_contiguous(),
              "ce_all_reduce_inplace requires contiguous tensor");
  const int64_t total_elems = buf.numel();
  TORCH_CHECK(total_elems % (W * 8) == 0,
              "numel must be divisible by world * 8");
  const int64_t chunk_elems = total_elems / W;
  const int64_t chunk_bytes = chunk_elems * 2;
  TORCH_CHECK(chunk_bytes <= c->max_chunk_bytes,
              "chunk_bytes exceeds channel max_chunk_bytes");

  cudaStream_t caller_s = reinterpret_cast<cudaStream_t>(caller_stream_int);
  __nv_bfloat16* buf_ptr = reinterpret_cast<__nv_bfloat16*>(buf.data_ptr());
  uint8_t* local_base = reinterpret_cast<uint8_t*>(c->local_slab);
  uint8_t* next_base = reinterpret_cast<uint8_t*>(c->next_slab);

  cudaEventRecord(c->ev_entry, caller_s);
  cudaStreamWaitEvent(c->copy_stream, c->ev_entry, 0);
  cudaStreamWaitEvent(c->add_stream, c->ev_entry, 0);

  // ---- Phase 1: Reduce-Scatter into canonical chunk r ----
  for (int h = 0; h < W - 1; ++h) {
    const uint64_t s_seq = ++c->seq;
    const int slot = static_cast<int>((s_seq - 1) % kRingSlots);
    const uint64_t prev_seq = s_seq - 1;
    const int prev_slot =
        (h > 0) ? static_cast<int>((prev_seq - 1) % kRingSlots) : 0;

    const int send_chunk = (r - 1 - h + 2 * W) % W;
    const int recv_chunk = (r - 2 - h + 2 * W) % W;
    const __nv_bfloat16* src_base =
        (h == 0) ? (buf_ptr + send_chunk * chunk_elems)
                 : reinterpret_cast<const __nv_bfloat16*>(
                       local_base + prev_slot * c->max_chunk_bytes);
    __nv_bfloat16* dst_remote = reinterpret_cast<__nv_bfloat16*>(
        next_base + slot * c->max_chunk_bytes);
    __nv_bfloat16* recv_local = reinterpret_cast<__nv_bfloat16*>(
        local_base + slot * c->max_chunk_bytes);
    const __nv_bfloat16* local_add_src = buf_ptr + recv_chunk * chunk_elems;
    __nv_bfloat16* local_add_dst =
        (h == W - 2) ? (buf_ptr + r * chunk_elems) : recv_local;

    if (h > 0) {
      cudaStreamWaitEvent(c->copy_stream, c->ev_add_hop[h - 1], 0);
    }
    if (s_seq > static_cast<uint64_t>(kRingSlots)) {
      hw_wait_geq_u64(ack_flag_slot(c->local_flags, slot), s_seq - kRingSlots,
                      c->copy_stream);
    }
    cudaMemcpyAsync(dst_remote, src_base, chunk_bytes, cudaMemcpyDeviceToDevice,
                    c->copy_stream);
    if (h == 0) {
      cudaEventRecord(c->ev_copy0_done, c->copy_stream);
    }
    hw_publish_u64(data_flag_slot(c->next_flags, slot), s_seq, c->copy_stream);
    if (h > 0) {
      hw_publish_u64(ack_flag_slot(c->prev_flags, prev_slot), prev_seq,
                     c->copy_stream);
    }

    hw_wait_geq_u64(data_flag_slot(c->local_flags, slot), s_seq, c->add_stream);
    const int64_t n_vec8 = chunk_elems / 8;
    const int grid =
        static_cast<int>(std::min<int64_t>(64, (n_vec8 + 255) / 256));
    dma_add_bf16_kernel<<<grid, 256, 0, c->add_stream>>>(
        recv_local, local_add_src, local_add_dst, n_vec8);
    cudaEventRecord(c->ev_add_hop[h], c->add_stream);
    if (h == W - 2) {
      hw_publish_u64(ack_flag_slot(c->prev_flags, slot), s_seq, c->add_stream);
    }
  }

  // ---- Phase 2: All-Gather from canonical chunk r ----
  cudaStreamWaitEvent(c->add_stream, c->ev_copy0_done, 0);
  cudaStreamWaitEvent(c->copy_stream, c->ev_add_hop[W - 2], 0);

  for (int h = 0; h < W - 1; ++h) {
    const uint64_t s_seq = ++c->seq;
    const int slot = static_cast<int>((s_seq - 1) % kRingSlots);
    const uint64_t prev_seq = s_seq - 1;
    const int prev_slot =
        (h > 0) ? static_cast<int>((prev_seq - 1) % kRingSlots) : 0;

    const int recv_chunk = (r - 1 - h + 2 * W) % W;
    const __nv_bfloat16* src_base =
        (h == 0) ? (buf_ptr + r * chunk_elems)
                 : reinterpret_cast<const __nv_bfloat16*>(
                       local_base + prev_slot * c->max_chunk_bytes);
    __nv_bfloat16* dst_remote = reinterpret_cast<__nv_bfloat16*>(
        next_base + slot * c->max_chunk_bytes);
    __nv_bfloat16* recv_local = reinterpret_cast<__nv_bfloat16*>(
        local_base + slot * c->max_chunk_bytes);

    if (h > 0) {
      hw_wait_geq_u64(data_flag_slot(c->local_flags, prev_slot), prev_seq,
                      c->copy_stream);
    }
    if (s_seq > static_cast<uint64_t>(kRingSlots)) {
      hw_wait_geq_u64(ack_flag_slot(c->local_flags, slot), s_seq - kRingSlots,
                      c->copy_stream);
    }
    cudaMemcpyAsync(dst_remote, src_base, chunk_bytes, cudaMemcpyDeviceToDevice,
                    c->copy_stream);
    hw_publish_u64(data_flag_slot(c->next_flags, slot), s_seq, c->copy_stream);
    if (h > 0) {
      cudaStreamWaitEvent(c->copy_stream, c->ev_ag_hop[h - 1], 0);
      hw_publish_u64(ack_flag_slot(c->prev_flags, prev_slot), prev_seq,
                     c->copy_stream);
    }

    hw_wait_geq_u64(data_flag_slot(c->local_flags, slot), s_seq, c->add_stream);
    cudaMemcpyAsync(buf_ptr + recv_chunk * chunk_elems, recv_local, chunk_bytes,
                    cudaMemcpyDeviceToDevice, c->add_stream);
    if (h < W - 2) {
      cudaEventRecord(c->ev_ag_hop[h], c->add_stream);
    } else {
      hw_publish_u64(ack_flag_slot(c->prev_flags, slot), s_seq, c->add_stream);
    }
  }

  cudaEventRecord(c->ev_exit_add, c->add_stream);
  cudaEventRecord(c->ev_exit_copy, c->copy_stream);
  cudaStreamWaitEvent(caller_s, c->ev_exit_add, 0);
  cudaStreamWaitEvent(caller_s, c->ev_exit_copy, 0);
}

// ============================================================================
// 2-Tier 4+2 PCIe Switch Copy-Engine DMA Collectives (EP=6: {0,1,2,3} + {4,5})
//   - Self-resetting 0/1 flags -> 100% CUDA-Graph capturable & replayable!
//   - Zero SM-copy PCIe writes -> 100% immune to 180W SM posted-write cliff!
//   - Cuts cross-socket SYS volume from 5+5=10 -> 4+2=6 chunks (-20% bottleneck)
//     and cuts INT8 RS requantization hops from 5 -> 2 (rel_l2 ~0.0052).
// ============================================================================

namespace {

constexpr int kTwoTierSlots = 12;

__global__ void dma_publish_one_kernel(uint64_t* remote_flag) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    st_rel_sys_u64(remote_flag, 1ULL);
  }
}

__global__ void dma_publish_acks_kernel(uint64_t* f0, uint64_t* f1,
                                        uint64_t* f2, uint64_t* f3) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    if (f0) st_rel_sys_u64(f0, 1ULL);
    if (f1) st_rel_sys_u64(f1, 1ULL);
    if (f2) st_rel_sys_u64(f2, 1ULL);
    if (f3) st_rel_sys_u64(f3, 1ULL);
  }
}

__global__ void dma_wait_reset_mask_kernel(uint64_t* flags_base, int flag_off,
                                           uint32_t mask) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    uint32_t rem = mask;
    while (rem != 0u) {
      for (int b = 0; b < 16; ++b) {
        const uint32_t bit = 1u << b;
        if (rem & bit) {
          uint64_t* f = flags_base + (flag_off + b) * 16;
          if (ld_acq_sys_u64(f) != 0ULL) {
            st_rel_sys_u64(f, 0ULL);
            rem &= ~bit;
          }
        }
      }
    }
  }
}

static inline bool twotier_hw_wait_enabled() {
  static bool v = []() {
    const char* env = std::getenv("VLLM_DSV41_DMA_TWOTIER_HW_WAIT");
    return (env && std::strcmp(env, "1") == 0);
  }();
  return v;
}

static inline void hw_wait_reset_mask(uint64_t* flags_base, int flag_off,
                                      uint32_t mask, cudaStream_t st) {
  const auto& ops = get_memops();
  if (ops.ready && twotier_hw_wait_enabled()) {
    for (int b = 0; b < 16; ++b) {
      if (mask & (1u << b)) {
        uint64_t* f = flags_base + (flag_off + b) * 16;
        ops.wait64(reinterpret_cast<CUstream_t>(st),
                   reinterpret_cast<CUdeviceptr_t>(f), 1ULL, kCuWaitEq);
        ops.write64(reinterpret_cast<CUstream_t>(st),
                    reinterpret_cast<CUdeviceptr_t>(f), 0ULL, kCuWriteDefault);
      }
    }
  } else {
    dma_wait_reset_mask_kernel<<<1, 1, 0, st>>>(flags_base, flag_off, mask);
  }
}

static inline bool ce_flag_copy_enabled() {
  static bool v = []() {
    const char* env = std::getenv("VLLM_DSV41_DMA_CE_FLAG_COPY");
    return !(env && std::strcmp(env, "0") == 0);
  }();
  return v;
}

static inline void hw_publish_acks(uint64_t* f0, uint64_t* f1, uint64_t* f2,
                                   uint64_t* f3, cudaStream_t st) {
  const auto& ops = get_memops();
  if (ops.ready && !ce_flag_copy_enabled()) {
    if (f0) ops.write64(reinterpret_cast<CUstream_t>(st), reinterpret_cast<CUdeviceptr_t>(f0), 1ULL, kCuWriteDefault);
    if (f1) ops.write64(reinterpret_cast<CUstream_t>(st), reinterpret_cast<CUdeviceptr_t>(f1), 1ULL, kCuWriteDefault);
    if (f2) ops.write64(reinterpret_cast<CUstream_t>(st), reinterpret_cast<CUdeviceptr_t>(f2), 1ULL, kCuWriteDefault);
    if (f3) ops.write64(reinterpret_cast<CUstream_t>(st), reinterpret_cast<CUdeviceptr_t>(f3), 1ULL, kCuWriteDefault);
  } else {
    dma_publish_acks_kernel<<<1, 1, 0, st>>>(f0, f1, f2, f3);
  }
}

__global__ void dma_init_ack_flags_kernel(uint64_t* flags_base) {
  int i = threadIdx.x;
  if (i < 16) {
    flags_base[(16 + i) * 16] = 1ULL;
  }
}

// Quantize all 5 non-local BF16 chunks (c != my_rank) into q_scratch[c] in 1 launch.
__global__ void dma_quant_5chunks_bf16_to_int8_kernel(
    const __nv_bfloat16* __restrict__ inp,
    uint8_t* __restrict__ q_scratch,
    int64_t chunk_elems,
    int64_t packed_stride,
    int64_t n_blocks32,
    int my_rank) {
  const int c_slot = blockIdx.y;  // 0..4
  const int c = (c_slot < my_rank) ? c_slot : (c_slot + 1);
  const __nv_bfloat16* src = inp + static_cast<int64_t>(c) * chunk_elems;
  uint8_t* dst = q_scratch + static_cast<int64_t>(c) * packed_stride;

  int8_t* q_ptr = reinterpret_cast<int8_t*>(dst);
  __half* s_ptr = reinterpret_cast<__half*>(dst + n_blocks32 * 32);
  const uint4* inp4 = reinterpret_cast<const uint4*>(src);
  uint2* q2 = reinterpret_cast<uint2*>(q_ptr);

  const int64_t lane_in_blk = threadIdx.x & 3;
  const int64_t blk_start =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 2;
  const int64_t blk_stride =
      (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 2;
  const unsigned sub_mask = 0xFu << (threadIdx.x & 28);

  for (int64_t b = blk_start; b < n_blocks32; b += blk_stride) {
    const int64_t v_idx = b * 4 + lane_in_blk;
    uint4 v = inp4[v_idx];
    float f[8];
    const uint32_t words[4] = {v.x, v.y, v.z, v.w};
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      __nv_bfloat162 bx = *reinterpret_cast<const __nv_bfloat162*>(&words[i]);
      float2 fx = __bfloat1622float2(bx);
      f[2 * i] = fx.x;
      f[2 * i + 1] = fx.y;
      amax = fmaxf(amax, fmaxf(fabsf(fx.x), fabsf(fx.y)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 2));

    float raw_scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    __half h_scale = __float2half_rn(raw_scale);
    float f_scale = __half2float(h_scale);
    if (amax > 0.0f && f_scale == 0.0f) {
      unsigned short min_pos = 1;
      h_scale = *reinterpret_cast<const __half*>(&min_pos);
      f_scale = __half2float(h_scale);
    }
    float inv_scale = (f_scale > 0.0f) ? (1.0f / f_scale) : 0.0f;

    uint32_t p0 = 0, p1 = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      int qv = max(-127, min(127, __float2int_rn(f[i] * inv_scale)));
      p0 |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qv))) << (i * 8));
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      int qv = max(-127, min(127, __float2int_rn(f[i + 4] * inv_scale)));
      p1 |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qv))) << (i * 8));
    }
    q2[v_idx] = make_uint2(p0, p1);
    if (lane_in_blk == 0) {
      s_ptr[b] = h_scale;
    }
  }
}

// Fused BF16 + K INT8-blk32 chunks -> requant INT8-blk32 (bridge stage, K=1 or 3).
template <int K>
__global__ void dma_reduce_bf16_k_int8_to_int8_kernel(
    const __nv_bfloat16* __restrict__ base_bf16,
    const uint8_t* __restrict__ in0,
    const uint8_t* __restrict__ in1,
    const uint8_t* __restrict__ in2,
    uint8_t* __restrict__ out_bytes,
    int64_t n_blocks32) {
  const uint4* b4 = reinterpret_cast<const uint4*>(base_bf16);
  const uint2* q0 = reinterpret_cast<const uint2*>(in0);
  const __half* s0 = reinterpret_cast<const __half*>(in0 + n_blocks32 * 32);
  const uint2* q1 = (K >= 2) ? reinterpret_cast<const uint2*>(in1) : nullptr;
  const __half* s1 = (K >= 2) ? reinterpret_cast<const __half*>(in1 + n_blocks32 * 32) : nullptr;
  const uint2* q2p = (K >= 3) ? reinterpret_cast<const uint2*>(in2) : nullptr;
  const __half* s2 = (K >= 3) ? reinterpret_cast<const __half*>(in2 + n_blocks32 * 32) : nullptr;

  uint2* oq2 = reinterpret_cast<uint2*>(out_bytes);
  __half* os = reinterpret_cast<__half*>(out_bytes + n_blocks32 * 32);

  const int64_t lane_in_blk = threadIdx.x & 3;
  const int64_t blk_start =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 2;
  const int64_t blk_stride =
      (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 2;
  const unsigned sub_mask = 0xFu << (threadIdx.x & 28);

  for (int64_t b = blk_start; b < n_blocks32; b += blk_stride) {
    const int64_t v_idx = b * 4 + lane_in_blk;
    const uint4 bv = b4[v_idx];
    const uint32_t words[4] = {bv.x, bv.y, bv.z, bv.w};
    float f[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      __nv_bfloat162 bx = *reinterpret_cast<const __nv_bfloat162*>(&words[i]);
      float2 fx = __bfloat1622float2(bx);
      f[2 * i] = fx.x;
      f[2 * i + 1] = fx.y;
    }
    {
      const uint2 pv = q0[v_idx];
      const float sc = __half2float(s0[b]);
      const int8_t* qb = reinterpret_cast<const int8_t*>(&pv);
      #pragma unroll
      for (int i = 0; i < 8; ++i) f[i] += qb[i] * sc;
    }
    if constexpr (K >= 2) {
      const uint2 pv = q1[v_idx];
      const float sc = __half2float(s1[b]);
      const int8_t* qb = reinterpret_cast<const int8_t*>(&pv);
      #pragma unroll
      for (int i = 0; i < 8; ++i) f[i] += qb[i] * sc;
    }
    if constexpr (K >= 3) {
      const uint2 pv = q2p[v_idx];
      const float sc = __half2float(s2[b]);
      const int8_t* qb = reinterpret_cast<const int8_t*>(&pv);
      #pragma unroll
      for (int i = 0; i < 8; ++i) f[i] += qb[i] * sc;
    }

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 2));

    float raw_scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    __half h_scale = __float2half_rn(raw_scale);
    float f_scale = __half2float(h_scale);
    if (amax > 0.0f && f_scale == 0.0f) {
      unsigned short min_pos = 1;
      h_scale = *reinterpret_cast<const __half*>(&min_pos);
      f_scale = __half2float(h_scale);
    }
    float inv_scale = (f_scale > 0.0f) ? (1.0f / f_scale) : 0.0f;

    uint32_t p0 = 0, p1 = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      int qv = max(-127, min(127, __float2int_rn(f[i] * inv_scale)));
      p0 |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qv))) << (i * 8));
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      int qv = max(-127, min(127, __float2int_rn(f[i + 4] * inv_scale)));
      p1 |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qv))) << (i * 8));
    }
    oq2[v_idx] = make_uint2(p0, p1);
    if (lane_in_blk == 0) {
      os[b] = h_scale;
    }
  }
}

// Fused BF16 + K INT8-blk32 chunks -> BF16 output (final stage, K=2 or 4).
template <int K>
__global__ void dma_reduce_bf16_k_int8_to_bf16_kernel(
    const __nv_bfloat16* __restrict__ base_bf16,
    const uint8_t* __restrict__ in0,
    const uint8_t* __restrict__ in1,
    const uint8_t* __restrict__ in2,
    const uint8_t* __restrict__ in3,
    __nv_bfloat16* __restrict__ out,
    int64_t n_blocks32) {
  const uint4* b4 = reinterpret_cast<const uint4*>(base_bf16);
  const uint2* q0 = reinterpret_cast<const uint2*>(in0);
  const __half* s0 = reinterpret_cast<const __half*>(in0 + n_blocks32 * 32);
  const uint2* q1 = reinterpret_cast<const uint2*>(in1);
  const __half* s1 = reinterpret_cast<const __half*>(in1 + n_blocks32 * 32);
  const uint2* q2p = (K >= 3) ? reinterpret_cast<const uint2*>(in2) : nullptr;
  const __half* s2 = (K >= 3) ? reinterpret_cast<const __half*>(in2 + n_blocks32 * 32) : nullptr;
  const uint2* q3 = (K >= 4) ? reinterpret_cast<const uint2*>(in3) : nullptr;
  const __half* s3 = (K >= 4) ? reinterpret_cast<const __half*>(in3 + n_blocks32 * 32) : nullptr;
  uint4* out4 = reinterpret_cast<uint4*>(out);

  const int64_t lane_in_blk = threadIdx.x & 3;
  const int64_t blk_start =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 2;
  const int64_t blk_stride =
      (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 2;

  for (int64_t b = blk_start; b < n_blocks32; b += blk_stride) {
    const int64_t v_idx = b * 4 + lane_in_blk;
    const uint4 bv = b4[v_idx];
    const uint32_t words[4] = {bv.x, bv.y, bv.z, bv.w};
    float f[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      __nv_bfloat162 bx = *reinterpret_cast<const __nv_bfloat162*>(&words[i]);
      float2 fx = __bfloat1622float2(bx);
      f[2 * i] = fx.x;
      f[2 * i + 1] = fx.y;
    }
    {
      const uint2 pv = q0[v_idx];
      const float sc = __half2float(s0[b]);
      const int8_t* qb = reinterpret_cast<const int8_t*>(&pv);
      #pragma unroll
      for (int i = 0; i < 8; ++i) f[i] += qb[i] * sc;
    }
    {
      const uint2 pv = q1[v_idx];
      const float sc = __half2float(s1[b]);
      const int8_t* qb = reinterpret_cast<const int8_t*>(&pv);
      #pragma unroll
      for (int i = 0; i < 8; ++i) f[i] += qb[i] * sc;
    }
    if constexpr (K >= 3) {
      const uint2 pv = q2p[v_idx];
      const float sc = __half2float(s2[b]);
      const int8_t* qb = reinterpret_cast<const int8_t*>(&pv);
      #pragma unroll
      for (int i = 0; i < 8; ++i) f[i] += qb[i] * sc;
    }
    if constexpr (K >= 4) {
      const uint2 pv = q3[v_idx];
      const float sc = __half2float(s3[b]);
      const int8_t* qb = reinterpret_cast<const int8_t*>(&pv);
      #pragma unroll
      for (int i = 0; i < 8; ++i) f[i] += qb[i] * sc;
    }

    uint4 vo;
    uint32_t* owords = reinterpret_cast<uint32_t*>(&vo);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      __nv_bfloat162 res = __float22bfloat162_rn(make_float2(f[2 * i], f[2 * i + 1]));
      owords[i] = *reinterpret_cast<const uint32_t*>(&res);
    }
    out4[v_idx] = vo;
  }
}

struct TwoTierCeChannel {
  int rank = 0;
  int64_t max_chunk_bytes = 0;
  uint8_t* peer_slabs[6] = {nullptr};
  uint64_t* peer_flags[6] = {nullptr};
  uint64_t* d_one = nullptr;
  cudaStream_t copy_pix = nullptr;
  cudaStream_t copy_sys = nullptr;
  cudaStream_t add_stream = nullptr;
  cudaEvent_t ev_entry = nullptr;
  cudaEvent_t ev_b0 = nullptr;
  cudaEvent_t ev_b1 = nullptr;
  cudaEvent_t ev_relay_done = nullptr;
  cudaEvent_t ev_exit_pix = nullptr;
  cudaEvent_t ev_exit_sys = nullptr;
  cudaEvent_t ev_exit_add = nullptr;
  cudaEvent_t ev_hop[4] = {nullptr, nullptr, nullptr, nullptr};

  ~TwoTierCeChannel() {
    if (d_one) cudaFree(d_one);
    if (copy_pix) cudaStreamDestroy(copy_pix);
    if (copy_sys) cudaStreamDestroy(copy_sys);
    if (add_stream) cudaStreamDestroy(add_stream);
    if (ev_entry) cudaEventDestroy(ev_entry);
    if (ev_b0) cudaEventDestroy(ev_b0);
    if (ev_b1) cudaEventDestroy(ev_b1);
    if (ev_relay_done) cudaEventDestroy(ev_relay_done);
    if (ev_exit_pix) cudaEventDestroy(ev_exit_pix);
    if (ev_exit_sys) cudaEventDestroy(ev_exit_sys);
    if (ev_exit_add) cudaEventDestroy(ev_exit_add);
    for (int i = 0; i < 4; ++i) {
      if (ev_hop[i]) cudaEventDestroy(ev_hop[i]);
    }
  }
};

static std::unordered_map<int, std::unique_ptr<TwoTierCeChannel>> g_twotier_channels;

TwoTierCeChannel* get_twotier_chan(int chan_id) {
  auto it = g_twotier_channels.find(chan_id);
  TORCH_CHECK(it != g_twotier_channels.end() && it->second != nullptr,
              "dsv41_pcie_dma twotier channel not initialized: ", chan_id);
  return it->second.get();
}

static inline uint8_t* tt_slot(uint8_t* base, int slot, int64_t stride) {
  return base + static_cast<int64_t>(slot) * stride;
}

static inline uint64_t* tt_dflag(uint64_t* base, int idx) {
  return base + idx * 16;
}

static inline uint64_t* tt_aflag(uint64_t* base, int idx) {
  return base + (16 + idx) * 16;
}

}  // namespace

int twotier_num_slots() { return kTwoTierSlots; }

void init_twotier_channel(int chan_id, int rank, int64_t max_chunk_bytes,
                          const std::vector<int64_t>& peer_slab_ptrs,
                          const std::vector<int64_t>& peer_flag_ptrs) {
  TORCH_CHECK(rank >= 0 && rank < 6, "twotier supports 6 ranks, got ", rank);
  TORCH_CHECK(peer_slab_ptrs.size() == 6 && peer_flag_ptrs.size() == 6,
              "twotier requires 6 peer slab/flag ptrs");
  TORCH_CHECK(max_chunk_bytes > 0 && (max_chunk_bytes % 16) == 0,
              "max_chunk_bytes must be positive and 16B aligned");

  auto c = std::make_unique<TwoTierCeChannel>();
  c->rank = rank;
  c->max_chunk_bytes = max_chunk_bytes;
  for (int i = 0; i < 6; ++i) {
    c->peer_slabs[i] = reinterpret_cast<uint8_t*>(peer_slab_ptrs[i]);
    c->peer_flags[i] = reinterpret_cast<uint64_t*>(peer_flag_ptrs[i]);
  }
  int least_prio = 0, greatest_prio = 0;
  cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
  TORCH_CHECK(cudaStreamCreateWithPriority(&c->copy_pix, cudaStreamNonBlocking,
                                           greatest_prio) == cudaSuccess);
  TORCH_CHECK(cudaStreamCreateWithPriority(&c->copy_sys, cudaStreamNonBlocking,
                                           greatest_prio) == cudaSuccess);
  TORCH_CHECK(cudaStreamCreateWithPriority(&c->add_stream, cudaStreamNonBlocking,
                                           greatest_prio) == cudaSuccess);
  TORCH_CHECK(cudaEventCreateWithFlags(&c->ev_entry, cudaEventDisableTiming) == cudaSuccess);
  TORCH_CHECK(cudaEventCreateWithFlags(&c->ev_b0, cudaEventDisableTiming) == cudaSuccess);
  TORCH_CHECK(cudaEventCreateWithFlags(&c->ev_b1, cudaEventDisableTiming) == cudaSuccess);
  TORCH_CHECK(cudaEventCreateWithFlags(&c->ev_relay_done, cudaEventDisableTiming) == cudaSuccess);
  TORCH_CHECK(cudaEventCreateWithFlags(&c->ev_exit_pix, cudaEventDisableTiming) == cudaSuccess);
  TORCH_CHECK(cudaEventCreateWithFlags(&c->ev_exit_sys, cudaEventDisableTiming) == cudaSuccess);
  TORCH_CHECK(cudaEventCreateWithFlags(&c->ev_exit_add, cudaEventDisableTiming) == cudaSuccess);
  for (int i = 0; i < 4; ++i) {
    TORCH_CHECK(cudaEventCreateWithFlags(&c->ev_hop[i], cudaEventDisableTiming) == cudaSuccess);
  }
  // Pre-initialize local ACK slots [16..31] to 1ULL so ACK-wait-at-start is
  // immediately satisfied on Call #1 and stays 1ULL between every call (eager
  // and CUDA Graph replay). Caller must dist.barrier() after init.
  dma_init_ack_flags_kernel<<<1, 16>>>(c->peer_flags[rank]);
  TORCH_CHECK(cudaMalloc(&c->d_one, sizeof(uint64_t)) == cudaSuccess);
  uint64_t one_h = 1ULL;
  TORCH_CHECK(cudaMemcpy(c->d_one, &one_h, sizeof(uint64_t), cudaMemcpyHostToDevice) == cudaSuccess);
  TORCH_CHECK(cudaDeviceSynchronize() == cudaSuccess);
  g_twotier_channels[chan_id] = std::move(c);
}

// Bit-exact 2-Tier Copy-Engine All-Gather for any contiguous tensor [S, ...] -> [6*S, ...].
// 100% CUDA-Graph safe via self-resetting data & ack flags.
void ce_all_gather_2tier(int chan_id, torch::Tensor shard, torch::Tensor out,
                         int64_t caller_stream_int) {
  auto* c = get_twotier_chan(chan_id);
  const int r = c->rank;
  TORCH_CHECK(shard.is_contiguous() && out.is_contiguous(),
              "ce_all_gather_2tier requires contiguous shard and out");
  const int64_t chunk_bytes = shard.numel() * shard.element_size();
  TORCH_CHECK(out.numel() * out.element_size() == chunk_bytes * 6,
              "out nbytes must be 6 * shard nbytes");
  TORCH_CHECK(chunk_bytes > 0 && chunk_bytes <= c->max_chunk_bytes,
              "chunk_bytes out of range");

  cudaStream_t caller_s = reinterpret_cast<cudaStream_t>(caller_stream_int);
  const uint8_t* src_ptr = reinterpret_cast<const uint8_t*>(shard.data_ptr());
  uint8_t* out_ptr = reinterpret_cast<uint8_t*>(out.data_ptr());
  uint8_t* my_slab = c->peer_slabs[r];
  uint64_t* my_flags = c->peer_flags[r];
  const int64_t S = c->max_chunk_bytes;

  cudaEventRecord(c->ev_entry, caller_s);
  cudaStreamWaitEvent(c->copy_pix, c->ev_entry, 0);
  cudaStreamWaitEvent(c->copy_sys, c->ev_entry, 0);
  cudaStreamWaitEvent(c->add_stream, c->ev_entry, 0);

  auto send_chunk = [&](int dst, int slot, const uint8_t* ptr, cudaStream_t st) {
    cudaMemcpyAsync(tt_slot(c->peer_slabs[dst], slot, S), ptr, chunk_bytes,
                    cudaMemcpyDeviceToDevice, st);
    if (ce_flag_copy_enabled()) {
      cudaMemcpyAsync(tt_dflag(c->peer_flags[dst], slot), c->d_one,
                      sizeof(uint64_t), cudaMemcpyDeviceToDevice, st);
    } else {
      hw_publish_u64(tt_dflag(c->peer_flags[dst], slot), 1ULL, st);
    }
  };

  // Local self-copy on add_stream
  if (out_ptr + static_cast<int64_t>(r) * chunk_bytes != src_ptr) {
    cudaMemcpyAsync(out_ptr + static_cast<int64_t>(r) * chunk_bytes, src_ptr,
                    chunk_bytes, cudaMemcpyDeviceToDevice, c->add_stream);
  }

  // Phase 1: Wait for peers' ACKs from previous call (pre-init=1 -> 0ns wait
  // when compute runs between layers!), then Cross-socket SYS send on copy_sys
  if (r == 0) {
    hw_wait_reset_mask(my_flags, 16, 1u << 4, c->copy_sys);
    send_chunk(4, 0, src_ptr, c->copy_sys);
  } else if (r == 1) {
    hw_wait_reset_mask(my_flags, 16, 1u << 4, c->copy_sys);
    send_chunk(4, 1, src_ptr, c->copy_sys);
  } else if (r == 2) {
    hw_wait_reset_mask(my_flags, 16, 1u << 5, c->copy_sys);
    send_chunk(5, 2, src_ptr, c->copy_sys);
  } else if (r == 3) {
    hw_wait_reset_mask(my_flags, 16, 1u << 5, c->copy_sys);
    send_chunk(5, 3, src_ptr, c->copy_sys);
  } else if (r == 4) {
    hw_wait_reset_mask(my_flags, 16, 1u << 0, c->copy_sys);
    send_chunk(0, 4, src_ptr, c->copy_sys);
  } else {
    hw_wait_reset_mask(my_flags, 16, 1u << 2, c->copy_sys);
    send_chunk(2, 5, src_ptr, c->copy_sys);
  }

  // Phase 1 + 2: Wait PIX ACKs, then Intra-switch PIX sends + bridge relays
  if (r < 4) {
    uint32_t pix_ack = ((1u << 0) | (1u << 1) | (1u << 2) | (1u << 3)) & ~(1u << r);
    hw_wait_reset_mask(my_flags, 16, pix_ack, c->copy_pix);
    for (int p = 0; p < 4; ++p) {
      if (p != r) send_chunk(p, r, src_ptr, c->copy_pix);
    }
    if (r == 0) {
      hw_wait_reset_mask(my_flags, 0, 1u << 4, c->copy_pix);
      cudaEventRecord(c->ev_b0, c->copy_pix);
      const uint8_t* s4 = tt_slot(my_slab, 4, S);
      send_chunk(1, 4, s4, c->copy_pix);
      send_chunk(2, 4, s4, c->copy_pix);
      send_chunk(3, 4, s4, c->copy_pix);
      cudaEventRecord(c->ev_relay_done, c->copy_pix);
    } else if (r == 2) {
      hw_wait_reset_mask(my_flags, 0, 1u << 5, c->copy_pix);
      cudaEventRecord(c->ev_b0, c->copy_pix);
      const uint8_t* s5 = tt_slot(my_slab, 5, S);
      send_chunk(0, 5, s5, c->copy_pix);
      send_chunk(1, 5, s5, c->copy_pix);
      send_chunk(3, 5, s5, c->copy_pix);
      cudaEventRecord(c->ev_relay_done, c->copy_pix);
    }
  } else if (r == 4) {
    hw_wait_reset_mask(my_flags, 16, 1u << 5, c->copy_pix);
    send_chunk(5, 4, src_ptr, c->copy_pix);
    hw_wait_reset_mask(my_flags, 0, 1u << 0, c->copy_pix);
    cudaEventRecord(c->ev_b0, c->copy_pix);
    send_chunk(5, 0, tt_slot(my_slab, 0, S), c->copy_pix);
    hw_wait_reset_mask(my_flags, 0, 1u << 1, c->copy_pix);
    cudaEventRecord(c->ev_b1, c->copy_pix);
    send_chunk(5, 1, tt_slot(my_slab, 1, S), c->copy_pix);
    cudaEventRecord(c->ev_relay_done, c->copy_pix);
  } else {  // r == 5
    hw_wait_reset_mask(my_flags, 16, 1u << 4, c->copy_pix);
    send_chunk(4, 5, src_ptr, c->copy_pix);
    hw_wait_reset_mask(my_flags, 0, 1u << 2, c->copy_pix);
    cudaEventRecord(c->ev_b0, c->copy_pix);
    send_chunk(4, 2, tt_slot(my_slab, 2, S), c->copy_pix);
    hw_wait_reset_mask(my_flags, 0, 1u << 3, c->copy_pix);
    cudaEventRecord(c->ev_b1, c->copy_pix);
    send_chunk(4, 3, tt_slot(my_slab, 3, S), c->copy_pix);
    cudaEventRecord(c->ev_relay_done, c->copy_pix);
  }

  // Phase 3: Single-launch fused 5-slot gather into out[0..5] + fire ACKs (NO trailing wait!)
  const int g_threads = 256;
  const int g_grid_x = static_cast<int>(
      std::min<int64_t>(24, ((chunk_bytes >> 4) + g_threads - 1) / g_threads));
  if (r == 0) {
    cudaStreamWaitEvent(c->add_stream, c->ev_b0, 0);
    hw_wait_reset_mask(my_flags, 0, (1u << 1) | (1u << 2) | (1u << 3) | (1u << 5), c->add_stream);
    dma_gather_5slots_kernel<<<dim3(g_grid_x, 5, 1), g_threads, 0, c->add_stream>>>(
        out_ptr, my_slab, chunk_bytes, S, r);
    cudaStreamWaitEvent(c->add_stream, c->ev_relay_done, 0);
    hw_publish_acks(tt_aflag(c->peer_flags[1], 0), tt_aflag(c->peer_flags[2], 0),
                    tt_aflag(c->peer_flags[3], 0), tt_aflag(c->peer_flags[4], 0), c->add_stream);
  } else if (r == 2) {
    cudaStreamWaitEvent(c->add_stream, c->ev_b0, 0);
    hw_wait_reset_mask(my_flags, 0, (1u << 0) | (1u << 1) | (1u << 3) | (1u << 4), c->add_stream);
    dma_gather_5slots_kernel<<<dim3(g_grid_x, 5, 1), g_threads, 0, c->add_stream>>>(
        out_ptr, my_slab, chunk_bytes, S, r);
    cudaStreamWaitEvent(c->add_stream, c->ev_relay_done, 0);
    hw_publish_acks(tt_aflag(c->peer_flags[0], 2), tt_aflag(c->peer_flags[1], 2),
                    tt_aflag(c->peer_flags[3], 2), tt_aflag(c->peer_flags[5], 2), c->add_stream);
  } else if (r == 1) {
    hw_wait_reset_mask(my_flags, 0, (1u << 0) | (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5), c->add_stream);
    dma_gather_5slots_kernel<<<dim3(g_grid_x, 5, 1), g_threads, 0, c->add_stream>>>(
        out_ptr, my_slab, chunk_bytes, S, r);
    hw_publish_acks(tt_aflag(c->peer_flags[0], 1), tt_aflag(c->peer_flags[2], 1),
                    tt_aflag(c->peer_flags[3], 1), nullptr, c->add_stream);
  } else if (r == 3) {
    hw_wait_reset_mask(my_flags, 0, (1u << 0) | (1u << 1) | (1u << 2) | (1u << 4) | (1u << 5), c->add_stream);
    dma_gather_5slots_kernel<<<dim3(g_grid_x, 5, 1), g_threads, 0, c->add_stream>>>(
        out_ptr, my_slab, chunk_bytes, S, r);
    hw_publish_acks(tt_aflag(c->peer_flags[0], 3), tt_aflag(c->peer_flags[1], 3),
                    tt_aflag(c->peer_flags[2], 3), nullptr, c->add_stream);
  } else if (r == 4) {
    cudaStreamWaitEvent(c->add_stream, c->ev_b0, 0);
    cudaStreamWaitEvent(c->add_stream, c->ev_b1, 0);
    hw_wait_reset_mask(my_flags, 0, (1u << 2) | (1u << 3) | (1u << 5), c->add_stream);
    dma_gather_5slots_kernel<<<dim3(g_grid_x, 5, 1), g_threads, 0, c->add_stream>>>(
        out_ptr, my_slab, chunk_bytes, S, r);
    cudaStreamWaitEvent(c->add_stream, c->ev_relay_done, 0);
    hw_publish_acks(tt_aflag(c->peer_flags[0], 4), tt_aflag(c->peer_flags[1], 4),
                    tt_aflag(c->peer_flags[5], 4), nullptr, c->add_stream);
  } else {  // r == 5
    cudaStreamWaitEvent(c->add_stream, c->ev_b0, 0);
    cudaStreamWaitEvent(c->add_stream, c->ev_b1, 0);
    hw_wait_reset_mask(my_flags, 0, (1u << 0) | (1u << 1) | (1u << 4), c->add_stream);
    dma_gather_5slots_kernel<<<dim3(g_grid_x, 5, 1), g_threads, 0, c->add_stream>>>(
        out_ptr, my_slab, chunk_bytes, S, r);
    cudaStreamWaitEvent(c->add_stream, c->ev_relay_done, 0);
    hw_publish_acks(tt_aflag(c->peer_flags[2], 5), tt_aflag(c->peer_flags[3], 5),
                    tt_aflag(c->peer_flags[4], 5), nullptr, c->add_stream);
  }

  cudaEventRecord(c->ev_exit_pix, c->copy_pix);
  cudaEventRecord(c->ev_exit_sys, c->copy_sys);
  cudaEventRecord(c->ev_exit_add, c->add_stream);
  cudaStreamWaitEvent(caller_s, c->ev_exit_pix, 0);
  cudaStreamWaitEvent(caller_s, c->ev_exit_sys, 0);
  cudaStreamWaitEvent(caller_s, c->ev_exit_add, 0);
}

// Block-32 INT8 2-Tier Copy-Engine Reduce-Scatter: inp [6*S, H] bf16 -> out [S, H] bf16
// q_scratch: contiguous uint8 with numel >= 6 * packed_stride (16B-aligned packed_bytes).
// 100% CUDA-Graph safe via self-resetting flags.
void ce_reduce_scatter_int8_2tier(int chan_id, torch::Tensor inp,
                                  torch::Tensor out, torch::Tensor q_scratch,
                                  int64_t caller_stream_int) {
  auto* c = get_twotier_chan(chan_id);
  const int r = c->rank;
  TORCH_CHECK(inp.scalar_type() == torch::kBFloat16 &&
                  out.scalar_type() == torch::kBFloat16,
              "ce_reduce_scatter_int8_2tier requires bfloat16 inp/out");
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous() &&
                  q_scratch.scalar_type() == torch::kUInt8 &&
                  q_scratch.is_contiguous(),
              "ce_reduce_scatter_int8_2tier requires contiguous tensors");
  const int64_t total_elems = inp.numel();
  TORCH_CHECK(total_elems % (6 * 32) == 0,
              "inp numel must be divisible by 6 * 32");
  const int64_t chunk_elems = total_elems / 6;
  TORCH_CHECK(out.numel() == chunk_elems, "out numel mismatch");
  const int64_t n_blocks32 = chunk_elems / 32;
  const int64_t packed_bytes = chunk_elems + n_blocks32 * 2;
  const int64_t packed_stride = (packed_bytes + 15) & ~int64_t(15);
  TORCH_CHECK(packed_bytes <= c->max_chunk_bytes,
              "packed_bytes exceeds channel max_chunk_bytes");
  TORCH_CHECK(q_scratch.numel() >= 6 * packed_stride,
              "q_scratch must hold 6 * packed_stride bytes");

  cudaStream_t caller_s = reinterpret_cast<cudaStream_t>(caller_stream_int);
  const __nv_bfloat16* inp_ptr =
      reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr());
  __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  uint8_t* q_ptr = reinterpret_cast<uint8_t*>(q_scratch.data_ptr());
  uint8_t* my_slab = c->peer_slabs[r];
  uint64_t* my_flags = c->peer_flags[r];
  const int64_t S = c->max_chunk_bytes;

  const int threads = 256;
  const int q_grid_x = static_cast<int>(
      std::min<int64_t>(24, (n_blocks32 * 4 + threads - 1) / threads));
  const int r_grid = static_cast<int>(
      std::min<int64_t>(64, (n_blocks32 * 4 + threads - 1) / threads));

  // Step 1: Quantize all 5 non-local chunks on caller_s in 1 launch
  dma_quant_5chunks_bf16_to_int8_kernel<<<dim3(q_grid_x, 5, 1), threads, 0,
                                          caller_s>>>(
      inp_ptr, q_ptr, chunk_elems, packed_stride, n_blocks32, r);

  cudaEventRecord(c->ev_entry, caller_s);
  cudaStreamWaitEvent(c->copy_pix, c->ev_entry, 0);
  cudaStreamWaitEvent(c->copy_sys, c->ev_entry, 0);
  cudaStreamWaitEvent(c->add_stream, c->ev_entry, 0);

  auto send_q = [&](int dst, int slot, const uint8_t* ptr, cudaStream_t st) {
    cudaMemcpyAsync(tt_slot(c->peer_slabs[dst], slot, S), ptr, packed_bytes,
                    cudaMemcpyDeviceToDevice, st);
    if (ce_flag_copy_enabled()) {
      cudaMemcpyAsync(tt_dflag(c->peer_flags[dst], slot), c->d_one,
                      sizeof(uint64_t), cudaMemcpyDeviceToDevice, st);
    } else {
      hw_publish_u64(tt_dflag(c->peer_flags[dst], slot), 1ULL, st);
    }
  };
  auto q_of = [&](int ch) -> const uint8_t* {
    return q_ptr + static_cast<int64_t>(ch) * packed_stride;
  };

  // Step 2: Wait PIX ACKs from previous call, then Intra-switch PIX sends on copy_pix
  if (r == 0) {
    hw_wait_reset_mask(my_flags, 16, (1u << 1) | (1u << 2) | (1u << 3), c->copy_pix);
    send_q(2, 6, q_of(5), c->copy_pix);
    send_q(1, 0, q_of(1), c->copy_pix);
    send_q(2, 0, q_of(2), c->copy_pix);
    send_q(3, 0, q_of(3), c->copy_pix);
  } else if (r == 1) {
    hw_wait_reset_mask(my_flags, 16, (1u << 0) | (1u << 2) | (1u << 3), c->copy_pix);
    send_q(0, 6, q_of(4), c->copy_pix);
    send_q(2, 7, q_of(5), c->copy_pix);
    send_q(0, 1, q_of(0), c->copy_pix);
    send_q(2, 1, q_of(2), c->copy_pix);
    send_q(3, 1, q_of(3), c->copy_pix);
  } else if (r == 2) {
    hw_wait_reset_mask(my_flags, 16, (1u << 0) | (1u << 1) | (1u << 3), c->copy_pix);
    send_q(0, 7, q_of(4), c->copy_pix);
    send_q(0, 2, q_of(0), c->copy_pix);
    send_q(1, 2, q_of(1), c->copy_pix);
    send_q(3, 2, q_of(3), c->copy_pix);
  } else if (r == 3) {
    hw_wait_reset_mask(my_flags, 16, (1u << 0) | (1u << 1) | (1u << 2), c->copy_pix);
    send_q(0, 8, q_of(4), c->copy_pix);
    send_q(2, 8, q_of(5), c->copy_pix);
    send_q(0, 3, q_of(0), c->copy_pix);
    send_q(1, 3, q_of(1), c->copy_pix);
    send_q(2, 3, q_of(2), c->copy_pix);
  } else if (r == 4) {
    hw_wait_reset_mask(my_flags, 16, 1u << 5, c->copy_pix);
    send_q(5, 6, q_of(2), c->copy_pix);
    send_q(5, 7, q_of(3), c->copy_pix);
    send_q(5, 4, q_of(5), c->copy_pix);
  } else {  // r == 5
    hw_wait_reset_mask(my_flags, 16, 1u << 4, c->copy_pix);
    send_q(4, 6, q_of(0), c->copy_pix);
    send_q(4, 7, q_of(1), c->copy_pix);
    send_q(4, 5, q_of(4), c->copy_pix);
  }

  // Step 3: Bridge reductions on add_stream -> wait SYS ACKs & cross-socket sends on copy_sys
  if (r == 0) {
    hw_wait_reset_mask(my_flags, 16, 1u << 4, c->copy_sys);
    hw_wait_reset_mask(my_flags, 0, (1u << 6) | (1u << 7) | (1u << 8), c->add_stream);
    dma_reduce_bf16_k_int8_to_int8_kernel<3><<<r_grid, threads, 0, c->add_stream>>>(
        inp_ptr + 4 * chunk_elems, tt_slot(my_slab, 6, S),
        tt_slot(my_slab, 7, S), tt_slot(my_slab, 8, S),
        tt_slot(my_slab, 9, S), n_blocks32);
    cudaEventRecord(c->ev_b0, c->add_stream);
    cudaStreamWaitEvent(c->copy_sys, c->ev_b0, 0);
    send_q(4, 0, tt_slot(my_slab, 9, S), c->copy_sys);
  } else if (r == 2) {
    hw_wait_reset_mask(my_flags, 16, 1u << 5, c->copy_sys);
    hw_wait_reset_mask(my_flags, 0, (1u << 6) | (1u << 7) | (1u << 8), c->add_stream);
    dma_reduce_bf16_k_int8_to_int8_kernel<3><<<r_grid, threads, 0, c->add_stream>>>(
        inp_ptr + 5 * chunk_elems, tt_slot(my_slab, 6, S),
        tt_slot(my_slab, 7, S), tt_slot(my_slab, 8, S),
        tt_slot(my_slab, 9, S), n_blocks32);
    cudaEventRecord(c->ev_b0, c->add_stream);
    cudaStreamWaitEvent(c->copy_sys, c->ev_b0, 0);
    send_q(5, 2, tt_slot(my_slab, 9, S), c->copy_sys);
  } else if (r == 4) {
    hw_wait_reset_mask(my_flags, 16, (1u << 0) | (1u << 1), c->copy_sys);
    hw_wait_reset_mask(my_flags, 0, 1u << 6, c->add_stream);
    dma_reduce_bf16_k_int8_to_int8_kernel<1><<<r_grid, threads, 0, c->add_stream>>>(
        inp_ptr + 0 * chunk_elems, tt_slot(my_slab, 6, S), nullptr, nullptr,
        tt_slot(my_slab, 9, S), n_blocks32);
    cudaEventRecord(c->ev_b0, c->add_stream);
    cudaStreamWaitEvent(c->copy_sys, c->ev_b0, 0);
    send_q(0, 4, tt_slot(my_slab, 9, S), c->copy_sys);

    hw_wait_reset_mask(my_flags, 0, 1u << 7, c->add_stream);
    dma_reduce_bf16_k_int8_to_int8_kernel<1><<<r_grid, threads, 0, c->add_stream>>>(
        inp_ptr + 1 * chunk_elems, tt_slot(my_slab, 7, S), nullptr, nullptr,
        tt_slot(my_slab, 10, S), n_blocks32);
    cudaEventRecord(c->ev_b1, c->add_stream);
    cudaStreamWaitEvent(c->copy_sys, c->ev_b1, 0);
    send_q(1, 4, tt_slot(my_slab, 10, S), c->copy_sys);
  } else if (r == 5) {
    hw_wait_reset_mask(my_flags, 16, (1u << 2) | (1u << 3), c->copy_sys);
    hw_wait_reset_mask(my_flags, 0, 1u << 6, c->add_stream);
    dma_reduce_bf16_k_int8_to_int8_kernel<1><<<r_grid, threads, 0, c->add_stream>>>(
        inp_ptr + 2 * chunk_elems, tt_slot(my_slab, 6, S), nullptr, nullptr,
        tt_slot(my_slab, 9, S), n_blocks32);
    cudaEventRecord(c->ev_b0, c->add_stream);
    cudaStreamWaitEvent(c->copy_sys, c->ev_b0, 0);
    send_q(2, 5, tt_slot(my_slab, 9, S), c->copy_sys);

    hw_wait_reset_mask(my_flags, 0, 1u << 7, c->add_stream);
    dma_reduce_bf16_k_int8_to_int8_kernel<1><<<r_grid, threads, 0, c->add_stream>>>(
        inp_ptr + 3 * chunk_elems, tt_slot(my_slab, 7, S), nullptr, nullptr,
        tt_slot(my_slab, 10, S), n_blocks32);
    cudaEventRecord(c->ev_b1, c->add_stream);
    cudaStreamWaitEvent(c->copy_sys, c->ev_b1, 0);
    send_q(3, 5, tt_slot(my_slab, 10, S), c->copy_sys);
  }

  // Step 4: Final local reduction -> BF16 out + fire ACKs on add_stream (NO trailing wait!)
  if (r == 0) {
    hw_wait_reset_mask(my_flags, 0, (1u << 1) | (1u << 2) | (1u << 3) | (1u << 4), c->add_stream);
    dma_reduce_bf16_k_int8_to_bf16_kernel<4><<<r_grid, threads, 0, c->add_stream>>>(
        inp_ptr + 0 * chunk_elems, tt_slot(my_slab, 1, S), tt_slot(my_slab, 2, S),
        tt_slot(my_slab, 3, S), tt_slot(my_slab, 4, S), out_ptr, n_blocks32);
    hw_publish_acks(tt_aflag(c->peer_flags[1], 0), tt_aflag(c->peer_flags[2], 0),
                    tt_aflag(c->peer_flags[3], 0), tt_aflag(c->peer_flags[4], 0), c->add_stream);
  } else if (r == 1) {
    hw_wait_reset_mask(my_flags, 0, (1u << 0) | (1u << 2) | (1u << 3) | (1u << 4), c->add_stream);
    dma_reduce_bf16_k_int8_to_bf16_kernel<4><<<r_grid, threads, 0, c->add_stream>>>(
        inp_ptr + 1 * chunk_elems, tt_slot(my_slab, 0, S), tt_slot(my_slab, 2, S),
        tt_slot(my_slab, 3, S), tt_slot(my_slab, 4, S), out_ptr, n_blocks32);
    hw_publish_acks(tt_aflag(c->peer_flags[0], 1), tt_aflag(c->peer_flags[2], 1),
                    tt_aflag(c->peer_flags[3], 1), tt_aflag(c->peer_flags[4], 1), c->add_stream);
  } else if (r == 2) {
    hw_wait_reset_mask(my_flags, 0, (1u << 0) | (1u << 1) | (1u << 3) | (1u << 5), c->add_stream);
    dma_reduce_bf16_k_int8_to_bf16_kernel<4><<<r_grid, threads, 0, c->add_stream>>>(
        inp_ptr + 2 * chunk_elems, tt_slot(my_slab, 0, S), tt_slot(my_slab, 1, S),
        tt_slot(my_slab, 3, S), tt_slot(my_slab, 5, S), out_ptr, n_blocks32);
    hw_publish_acks(tt_aflag(c->peer_flags[0], 2), tt_aflag(c->peer_flags[1], 2),
                    tt_aflag(c->peer_flags[3], 2), tt_aflag(c->peer_flags[5], 2), c->add_stream);
  } else if (r == 3) {
    hw_wait_reset_mask(my_flags, 0, (1u << 0) | (1u << 1) | (1u << 2) | (1u << 5), c->add_stream);
    dma_reduce_bf16_k_int8_to_bf16_kernel<4><<<r_grid, threads, 0, c->add_stream>>>(
        inp_ptr + 3 * chunk_elems, tt_slot(my_slab, 0, S), tt_slot(my_slab, 1, S),
        tt_slot(my_slab, 2, S), tt_slot(my_slab, 5, S), out_ptr, n_blocks32);
    hw_publish_acks(tt_aflag(c->peer_flags[0], 3), tt_aflag(c->peer_flags[1], 3),
                    tt_aflag(c->peer_flags[2], 3), tt_aflag(c->peer_flags[5], 3), c->add_stream);
  } else if (r == 4) {
    hw_wait_reset_mask(my_flags, 0, (1u << 0) | (1u << 5), c->add_stream);
    dma_reduce_bf16_k_int8_to_bf16_kernel<2><<<r_grid, threads, 0, c->add_stream>>>(
        inp_ptr + 4 * chunk_elems, tt_slot(my_slab, 0, S), tt_slot(my_slab, 5, S),
        nullptr, nullptr, out_ptr, n_blocks32);
    hw_publish_acks(tt_aflag(c->peer_flags[0], 4), tt_aflag(c->peer_flags[5], 4),
                    nullptr, nullptr, c->add_stream);
  } else {  // r == 5
    hw_wait_reset_mask(my_flags, 0, (1u << 2) | (1u << 4), c->add_stream);
    dma_reduce_bf16_k_int8_to_bf16_kernel<2><<<r_grid, threads, 0, c->add_stream>>>(
        inp_ptr + 5 * chunk_elems, tt_slot(my_slab, 2, S), tt_slot(my_slab, 4, S),
        nullptr, nullptr, out_ptr, n_blocks32);
    hw_publish_acks(tt_aflag(c->peer_flags[2], 5), tt_aflag(c->peer_flags[4], 5),
                    nullptr, nullptr, c->add_stream);
  }

  cudaEventRecord(c->ev_exit_pix, c->copy_pix);
  cudaEventRecord(c->ev_exit_sys, c->copy_sys);
  cudaEventRecord(c->ev_exit_add, c->add_stream);
  cudaStreamWaitEvent(caller_s, c->ev_exit_pix, 0);
  cudaStreamWaitEvent(caller_s, c->ev_exit_sys, 0);
  cudaStreamWaitEvent(caller_s, c->ev_exit_add, 0);
}

// Wave 38: Ring-Relay 4+2 Copy-Engine All-Gather for 4+2 PCIe switch topology
// ({0,1,2,3} PIX + {4,5} PIX). Cuts cross-socket traffic by 40% vs 6-GPU Ring
// (4 chunks S0->S1 + 2 chunks S1->S0 instead of 5+5) while keeping intra-switch
// PIX sends balanced at <=5 chunks/GPU (no star-broadcast bottleneck).
// 100% CUDA-Graph safe via self-resetting data & ack flags.
void ce_all_gather_4plus2(int chan_id, torch::Tensor shard, torch::Tensor out,
                          int64_t caller_stream_int) {
  auto* c = get_twotier_chan(chan_id);
  const int r = c->rank;
  TORCH_CHECK(shard.is_contiguous() && out.is_contiguous(),
              "ce_all_gather_4plus2 requires contiguous shard and out");
  const int64_t chunk_bytes = shard.numel() * shard.element_size();
  TORCH_CHECK(out.numel() * out.element_size() == chunk_bytes * 6,
              "out nbytes must be 6 * shard nbytes");
  TORCH_CHECK(chunk_bytes > 0 && chunk_bytes <= c->max_chunk_bytes,
              "chunk_bytes out of range");

  cudaStream_t caller_s = reinterpret_cast<cudaStream_t>(caller_stream_int);
  const uint8_t* src_ptr = reinterpret_cast<const uint8_t*>(shard.data_ptr());
  uint8_t* out_ptr = reinterpret_cast<uint8_t*>(out.data_ptr());
  uint8_t* my_slab = c->peer_slabs[r];
  uint64_t* my_flags = c->peer_flags[r];
  const int64_t S = c->max_chunk_bytes;

  cudaEventRecord(c->ev_entry, caller_s);
  cudaStreamWaitEvent(c->copy_pix, c->ev_entry, 0);
  cudaStreamWaitEvent(c->copy_sys, c->ev_entry, 0);
  cudaStreamWaitEvent(c->add_stream, c->ev_entry, 0);

  auto send_chunk = [&](int dst, int slot, const uint8_t* ptr, cudaStream_t st) {
    cudaMemcpyAsync(tt_slot(c->peer_slabs[dst], slot, S), ptr, chunk_bytes,
                    cudaMemcpyDeviceToDevice, st);
    if (ce_flag_copy_enabled()) {
      cudaMemcpyAsync(tt_dflag(c->peer_flags[dst], slot), c->d_one,
                      sizeof(uint64_t), cudaMemcpyDeviceToDevice, st);
    } else {
      hw_publish_u64(tt_dflag(c->peer_flags[dst], slot), 1ULL, st);
    }
  };

  // Self-copy on add_stream
  if (out_ptr + static_cast<int64_t>(r) * chunk_bytes != src_ptr) {
    cudaMemcpyAsync(out_ptr + static_cast<int64_t>(r) * chunk_bytes, src_ptr,
                    chunk_bytes, cudaMemcpyDeviceToDevice, c->add_stream);
  }

  // Phase 1: Cross-socket SYS (ONLY 1 chunk per GPU: 4 S0->S1, 2 S1->S0)
  if (r == 0) {
    hw_wait_reset_mask(my_flags, 16, 1u << 4, c->copy_sys);
    send_chunk(4, 0, src_ptr, c->copy_sys);
  } else if (r == 1) {
    hw_wait_reset_mask(my_flags, 16, 1u << 4, c->copy_sys);
    send_chunk(4, 1, src_ptr, c->copy_sys);
  } else if (r == 2) {
    hw_wait_reset_mask(my_flags, 16, 1u << 5, c->copy_sys);
    send_chunk(5, 2, src_ptr, c->copy_sys);
  } else if (r == 3) {
    hw_wait_reset_mask(my_flags, 16, 1u << 5, c->copy_sys);
    send_chunk(5, 3, src_ptr, c->copy_sys);
  } else if (r == 4) {
    hw_wait_reset_mask(my_flags, 16, 1u << 0, c->copy_sys);
    send_chunk(0, 4, src_ptr, c->copy_sys);
  } else {
    hw_wait_reset_mask(my_flags, 16, 1u << 2, c->copy_sys);
    send_chunk(2, 5, src_ptr, c->copy_sys);
  }

  // Phase 2: Intra-socket PIX Ring on {0,1,2,3} (<=5 sends/GPU) & pair {4,5} (3 sends/GPU)
  if (r < 4) {
    const int nxt = (r + 1) & 3;
    const int prv = (r + 3) & 3;
    const int opp = (r + 2) & 3;
    hw_wait_reset_mask(my_flags, 16, 1u << nxt, c->copy_pix);
    // 3-hop 4-GPU PIX ring for c0..c3
    send_chunk(nxt, r, src_ptr, c->copy_pix);
    hw_wait_reset_mask(my_flags, 0, 1u << prv, c->copy_pix);
    send_chunk(nxt, prv, tt_slot(my_slab, prv, S), c->copy_pix);
    hw_wait_reset_mask(my_flags, 0, 1u << opp, c->copy_pix);
    send_chunk(nxt, opp, tt_slot(my_slab, opp, S), c->copy_pix);
    // Acyclic ring relay of c4 (0->1->2->3) and c5 (2->3->0->1)
    if (r == 0) {
      hw_wait_reset_mask(my_flags, 0, 1u << 4, c->copy_pix);
      send_chunk(1, 4, tt_slot(my_slab, 4, S), c->copy_pix);
      hw_wait_reset_mask(my_flags, 0, 1u << 5, c->copy_pix);
      send_chunk(1, 5, tt_slot(my_slab, 5, S), c->copy_pix);
    } else if (r == 1) {
      hw_wait_reset_mask(my_flags, 0, 1u << 4, c->copy_pix);
      send_chunk(2, 4, tt_slot(my_slab, 4, S), c->copy_pix);
    } else if (r == 2) {
      hw_wait_reset_mask(my_flags, 0, 1u << 5, c->copy_pix);
      send_chunk(3, 5, tt_slot(my_slab, 5, S), c->copy_pix);
      hw_wait_reset_mask(my_flags, 0, 1u << 4, c->copy_pix);
      send_chunk(3, 4, tt_slot(my_slab, 4, S), c->copy_pix);
    } else {  // r == 3
      hw_wait_reset_mask(my_flags, 0, 1u << 5, c->copy_pix);
      send_chunk(0, 5, tt_slot(my_slab, 5, S), c->copy_pix);
    }
    cudaEventRecord(c->ev_relay_done, c->copy_pix);
  } else if (r == 4) {
    hw_wait_reset_mask(my_flags, 16, 1u << 5, c->copy_pix);
    send_chunk(5, 4, src_ptr, c->copy_pix);
    hw_wait_reset_mask(my_flags, 0, 1u << 0, c->copy_pix);
    send_chunk(5, 0, tt_slot(my_slab, 0, S), c->copy_pix);
    hw_wait_reset_mask(my_flags, 0, 1u << 1, c->copy_pix);
    send_chunk(5, 1, tt_slot(my_slab, 1, S), c->copy_pix);
    cudaEventRecord(c->ev_relay_done, c->copy_pix);
  } else {  // r == 5
    hw_wait_reset_mask(my_flags, 16, 1u << 4, c->copy_pix);
    send_chunk(4, 5, src_ptr, c->copy_pix);
    hw_wait_reset_mask(my_flags, 0, 1u << 2, c->copy_pix);
    send_chunk(4, 2, tt_slot(my_slab, 2, S), c->copy_pix);
    hw_wait_reset_mask(my_flags, 0, 1u << 3, c->copy_pix);
    send_chunk(4, 3, tt_slot(my_slab, 3, S), c->copy_pix);
    cudaEventRecord(c->ev_relay_done, c->copy_pix);
  }

  // Phase 3: Wait remaining slots + ev_relay_done on add_stream, gather 5 slots, publish ACKs
  const int g_threads = 256;
  const int g_grid_x = static_cast<int>(
      std::min<int64_t>(24, ((chunk_bytes >> 4) + g_threads - 1) / g_threads));
  cudaStreamWaitEvent(c->add_stream, c->ev_relay_done, 0);
  if (r == 0) {
    hw_wait_reset_mask(my_flags, 0, 1u << 1, c->add_stream);
    dma_gather_5slots_kernel<<<dim3(g_grid_x, 5, 1), g_threads, 0, c->add_stream>>>(
        out_ptr, my_slab, chunk_bytes, S, r);
    hw_publish_acks(tt_aflag(c->peer_flags[3], 0), tt_aflag(c->peer_flags[4], 0),
                    nullptr, nullptr, c->add_stream);
  } else if (r == 1) {
    hw_wait_reset_mask(my_flags, 0, (1u << 2) | (1u << 5), c->add_stream);
    dma_gather_5slots_kernel<<<dim3(g_grid_x, 5, 1), g_threads, 0, c->add_stream>>>(
        out_ptr, my_slab, chunk_bytes, S, r);
    hw_publish_acks(tt_aflag(c->peer_flags[0], 1), nullptr,
                    nullptr, nullptr, c->add_stream);
  } else if (r == 2) {
    hw_wait_reset_mask(my_flags, 0, 1u << 3, c->add_stream);
    dma_gather_5slots_kernel<<<dim3(g_grid_x, 5, 1), g_threads, 0, c->add_stream>>>(
        out_ptr, my_slab, chunk_bytes, S, r);
    hw_publish_acks(tt_aflag(c->peer_flags[1], 2), tt_aflag(c->peer_flags[5], 2),
                    nullptr, nullptr, c->add_stream);
  } else if (r == 3) {
    hw_wait_reset_mask(my_flags, 0, (1u << 0) | (1u << 4), c->add_stream);
    dma_gather_5slots_kernel<<<dim3(g_grid_x, 5, 1), g_threads, 0, c->add_stream>>>(
        out_ptr, my_slab, chunk_bytes, S, r);
    hw_publish_acks(tt_aflag(c->peer_flags[2], 3), nullptr,
                    nullptr, nullptr, c->add_stream);
  } else if (r == 4) {
    hw_wait_reset_mask(my_flags, 0, (1u << 2) | (1u << 3) | (1u << 5), c->add_stream);
    dma_gather_5slots_kernel<<<dim3(g_grid_x, 5, 1), g_threads, 0, c->add_stream>>>(
        out_ptr, my_slab, chunk_bytes, S, r);
    hw_publish_acks(tt_aflag(c->peer_flags[0], 4), tt_aflag(c->peer_flags[1], 4),
                    tt_aflag(c->peer_flags[5], 4), nullptr, c->add_stream);
  } else {  // r == 5
    hw_wait_reset_mask(my_flags, 0, (1u << 0) | (1u << 1) | (1u << 4), c->add_stream);
    dma_gather_5slots_kernel<<<dim3(g_grid_x, 5, 1), g_threads, 0, c->add_stream>>>(
        out_ptr, my_slab, chunk_bytes, S, r);
    hw_publish_acks(tt_aflag(c->peer_flags[2], 5), tt_aflag(c->peer_flags[3], 5),
                    tt_aflag(c->peer_flags[4], 5), nullptr, c->add_stream);
  }

  cudaEventRecord(c->ev_exit_pix, c->copy_pix);
  cudaEventRecord(c->ev_exit_sys, c->copy_sys);
  cudaEventRecord(c->ev_exit_add, c->add_stream);
  cudaStreamWaitEvent(caller_s, c->ev_exit_pix, 0);
  cudaStreamWaitEvent(caller_s, c->ev_exit_sys, 0);
  cudaStreamWaitEvent(caller_s, c->ev_exit_add, 0);
}

// Wave 38: Ring-Relay 4+2 Copy-Engine Block-32 INT8 Reduce-Scatter.
// Intra-switch 4-GPU PIX ring on {0,1,2,3} + pair on {4,5} reduces partials
// locally, sending ONLY 2 chunks S0->S1 and 4 chunks S1->S0 across UPI (-40%
// cross-socket traffic vs 6-GPU Ring, <=5 PIX sends/GPU). 100% CUDA-Graph safe.
void ce_reduce_scatter_int8_4plus2(int chan_id, torch::Tensor inp,
                                   torch::Tensor out, torch::Tensor q_scratch,
                                   int64_t caller_stream_int) {
  auto* c = get_twotier_chan(chan_id);
  const int r = c->rank;
  TORCH_CHECK(inp.scalar_type() == torch::kBFloat16 &&
                  out.scalar_type() == torch::kBFloat16,
              "ce_reduce_scatter_int8_4plus2 requires bfloat16 inp/out");
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous() &&
                  q_scratch.scalar_type() == torch::kUInt8 &&
                  q_scratch.is_contiguous(),
              "ce_reduce_scatter_int8_4plus2 requires contiguous tensors");
  const int64_t total_elems = inp.numel();
  TORCH_CHECK(total_elems % (6 * 32) == 0,
              "inp numel must be divisible by 6 * 32");
  const int64_t chunk_elems = total_elems / 6;
  TORCH_CHECK(out.numel() == chunk_elems, "out numel mismatch");
  const int64_t n_blocks32 = chunk_elems / 32;
  const int64_t packed_bytes = chunk_elems + n_blocks32 * 2;
  const int64_t packed_stride = (packed_bytes + 15) & ~int64_t(15);
  TORCH_CHECK(packed_bytes <= c->max_chunk_bytes,
              "packed_bytes exceeds channel max_chunk_bytes");
  TORCH_CHECK(q_scratch.numel() >= 6 * packed_stride,
              "q_scratch must hold 6 * packed_stride bytes");

  cudaStream_t caller_s = reinterpret_cast<cudaStream_t>(caller_stream_int);
  const __nv_bfloat16* inp_ptr =
      reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr());
  __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  uint8_t* q_ptr = reinterpret_cast<uint8_t*>(q_scratch.data_ptr());
  uint8_t* my_slab = c->peer_slabs[r];
  uint64_t* my_flags = c->peer_flags[r];
  const int64_t S = c->max_chunk_bytes;

  const int threads = 256;
  const int q_grid_x = static_cast<int>(
      std::min<int64_t>(24, (n_blocks32 * 4 + threads - 1) / threads));
  const int r_grid = static_cast<int>(
      std::min<int64_t>(64, (n_blocks32 * 4 + threads - 1) / threads));

  // Step 1: Quantize all 5 non-local chunks in 1 launch
  dma_quant_5chunks_bf16_to_int8_kernel<<<dim3(q_grid_x, 5, 1), threads, 0,
                                          caller_s>>>(
      inp_ptr, q_ptr, chunk_elems, packed_stride, n_blocks32, r);

  cudaEventRecord(c->ev_entry, caller_s);
  cudaStreamWaitEvent(c->copy_pix, c->ev_entry, 0);
  cudaStreamWaitEvent(c->copy_sys, c->ev_entry, 0);
  cudaStreamWaitEvent(c->add_stream, c->ev_entry, 0);

  auto send_q = [&](int dst, int slot, const uint8_t* ptr, cudaStream_t st) {
    cudaMemcpyAsync(tt_slot(c->peer_slabs[dst], slot, S), ptr, packed_bytes,
                    cudaMemcpyDeviceToDevice, st);
    if (ce_flag_copy_enabled()) {
      cudaMemcpyAsync(tt_dflag(c->peer_flags[dst], slot), c->d_one,
                      sizeof(uint64_t), cudaMemcpyDeviceToDevice, st);
    } else {
      hw_publish_u64(tt_dflag(c->peer_flags[dst], slot), 1ULL, st);
    }
  };
  auto q_of = [&](int ch) -> const uint8_t* {
    return q_ptr + static_cast<int64_t>(ch) * packed_stride;
  };
  auto inp_of = [&](int ch) -> const __nv_bfloat16* {
    return inp_ptr + static_cast<int64_t>(ch) * chunk_elems;
  };

  if (r < 4) {
    const int nxt = (r + 1) & 3;
    const int prv = (r + 3) & 3;
    hw_wait_reset_mask(my_flags, 16, 1u << nxt, c->copy_pix);
    // Reduce c4 along 1->2->3->0 and c5 along 3->0->1->2 FIRST so bridge SYS fires early!
    if (r == 1) {
      send_q(2, 4, q_of(4), c->copy_pix);
    } else if (r == 3) {
      send_q(0, 5, q_of(5), c->copy_pix);
    } else if (r == 2) {
      hw_wait_reset_mask(my_flags, 0, 1u << 4, c->copy_pix);
      dma_dequant_add_requant_int8_blk32_kernel<<<r_grid, threads, 0, c->copy_pix>>>(
          tt_slot(my_slab, 4, S), inp_of(4), n_blocks32);
      send_q(3, 4, tt_slot(my_slab, 4, S), c->copy_pix);
    } else {  // r == 0
      hw_wait_reset_mask(my_flags, 0, 1u << 5, c->copy_pix);
      dma_dequant_add_requant_int8_blk32_kernel<<<r_grid, threads, 0, c->copy_pix>>>(
          tt_slot(my_slab, 5, S), inp_of(5), n_blocks32);
      send_q(1, 5, tt_slot(my_slab, 5, S), c->copy_pix);
    }
    if (r == 3) {
      hw_wait_reset_mask(my_flags, 0, 1u << 4, c->copy_pix);
      dma_dequant_add_requant_int8_blk32_kernel<<<r_grid, threads, 0, c->copy_pix>>>(
          tt_slot(my_slab, 4, S), inp_of(4), n_blocks32);
      send_q(0, 4, tt_slot(my_slab, 4, S), c->copy_pix);
    } else if (r == 1) {
      hw_wait_reset_mask(my_flags, 0, 1u << 5, c->copy_pix);
      dma_dequant_add_requant_int8_blk32_kernel<<<r_grid, threads, 0, c->copy_pix>>>(
          tt_slot(my_slab, 5, S), inp_of(5), n_blocks32);
      send_q(2, 5, tt_slot(my_slab, 5, S), c->copy_pix);
    } else if (r == 0) {
      hw_wait_reset_mask(my_flags, 0, 1u << 4, c->copy_pix);
      dma_dequant_add_requant_int8_blk32_kernel<<<r_grid, threads, 0, c->copy_pix>>>(
          tt_slot(my_slab, 4, S), inp_of(4), n_blocks32);
      cudaEventRecord(c->ev_b0, c->copy_pix);
      cudaStreamWaitEvent(c->copy_sys, c->ev_b0, 0);
      hw_wait_reset_mask(my_flags, 16, 1u << 4, c->copy_sys);
      send_q(4, 6, tt_slot(my_slab, 4, S), c->copy_sys);
    } else {  // r == 2
      hw_wait_reset_mask(my_flags, 0, 1u << 5, c->copy_pix);
      dma_dequant_add_requant_int8_blk32_kernel<<<r_grid, threads, 0, c->copy_pix>>>(
          tt_slot(my_slab, 5, S), inp_of(5), n_blocks32);
      cudaEventRecord(c->ev_b0, c->copy_pix);
      cudaStreamWaitEvent(c->copy_sys, c->ev_b0, 0);
      hw_wait_reset_mask(my_flags, 16, 1u << 5, c->copy_sys);
      send_q(5, 6, tt_slot(my_slab, 5, S), c->copy_sys);
    }
    // 3-hop 4-GPU PIX Ring Reduce-Scatter for c0..c3 -> final partial in slot 2
    send_q(nxt, 0, q_of(prv), c->copy_pix);
    hw_wait_reset_mask(my_flags, 0, 1u << 0, c->copy_pix);
    dma_dequant_add_requant_int8_blk32_kernel<<<r_grid, threads, 0, c->copy_pix>>>(
        tt_slot(my_slab, 0, S), inp_of((r + 2) & 3), n_blocks32);
    send_q(nxt, 1, tt_slot(my_slab, 0, S), c->copy_pix);
    hw_wait_reset_mask(my_flags, 0, 1u << 1, c->copy_pix);
    dma_dequant_add_requant_int8_blk32_kernel<<<r_grid, threads, 0, c->copy_pix>>>(
        tt_slot(my_slab, 1, S), inp_of((r + 1) & 3), n_blocks32);
    send_q(nxt, 2, tt_slot(my_slab, 1, S), c->copy_pix);
    cudaEventRecord(c->ev_relay_done, c->copy_pix);
  } else if (r == 4) {
    hw_wait_reset_mask(my_flags, 16, 1u << 5, c->copy_pix);
    send_q(5, 0, q_of(2), c->copy_pix);
    send_q(5, 1, q_of(3), c->copy_pix);
    send_q(5, 2, q_of(5), c->copy_pix);
    // Reduce c0 and c1 with peer 5's partials, then fire SYS to 0 and 1
    hw_wait_reset_mask(my_flags, 0, 1u << 0, c->copy_pix);
    dma_dequant_add_requant_int8_blk32_kernel<<<r_grid, threads, 0, c->copy_pix>>>(
        tt_slot(my_slab, 0, S), inp_of(0), n_blocks32);
    cudaEventRecord(c->ev_b0, c->copy_pix);
    hw_wait_reset_mask(my_flags, 0, 1u << 1, c->copy_pix);
    dma_dequant_add_requant_int8_blk32_kernel<<<r_grid, threads, 0, c->copy_pix>>>(
        tt_slot(my_slab, 1, S), inp_of(1), n_blocks32);
    cudaEventRecord(c->ev_b1, c->copy_pix);
    cudaEventRecord(c->ev_relay_done, c->copy_pix);

    hw_wait_reset_mask(my_flags, 16, 1u << 0, c->copy_sys);
    cudaStreamWaitEvent(c->copy_sys, c->ev_b0, 0);
    send_q(0, 6, tt_slot(my_slab, 0, S), c->copy_sys);
    hw_wait_reset_mask(my_flags, 16, 1u << 1, c->copy_sys);
    cudaStreamWaitEvent(c->copy_sys, c->ev_b1, 0);
    send_q(1, 6, tt_slot(my_slab, 1, S), c->copy_sys);
  } else {  // r == 5
    hw_wait_reset_mask(my_flags, 16, 1u << 4, c->copy_pix);
    send_q(4, 0, q_of(0), c->copy_pix);
    send_q(4, 1, q_of(1), c->copy_pix);
    send_q(4, 2, q_of(4), c->copy_pix);
    hw_wait_reset_mask(my_flags, 0, 1u << 0, c->copy_pix);
    dma_dequant_add_requant_int8_blk32_kernel<<<r_grid, threads, 0, c->copy_pix>>>(
        tt_slot(my_slab, 0, S), inp_of(2), n_blocks32);
    cudaEventRecord(c->ev_b0, c->copy_pix);
    hw_wait_reset_mask(my_flags, 0, 1u << 1, c->copy_pix);
    dma_dequant_add_requant_int8_blk32_kernel<<<r_grid, threads, 0, c->copy_pix>>>(
        tt_slot(my_slab, 1, S), inp_of(3), n_blocks32);
    cudaEventRecord(c->ev_b1, c->copy_pix);
    cudaEventRecord(c->ev_relay_done, c->copy_pix);

    hw_wait_reset_mask(my_flags, 16, 1u << 2, c->copy_sys);
    cudaStreamWaitEvent(c->copy_sys, c->ev_b0, 0);
    send_q(2, 6, tt_slot(my_slab, 0, S), c->copy_sys);
    hw_wait_reset_mask(my_flags, 16, 1u << 3, c->copy_sys);
    cudaStreamWaitEvent(c->copy_sys, c->ev_b1, 0);
    send_q(3, 6, tt_slot(my_slab, 1, S), c->copy_sys);
  }

  // Final 2-input local reduction into BF16 out: inp[r] + slot[2] (PIX) + slot[6] (SYS)
  hw_wait_reset_mask(my_flags, 0, (1u << 2) | (1u << 6), c->add_stream);
  dma_reduce_bf16_k_int8_to_bf16_kernel<2><<<r_grid, threads, 0, c->add_stream>>>(
      inp_of(r), tt_slot(my_slab, 2, S), tt_slot(my_slab, 6, S),
      nullptr, nullptr, out_ptr, n_blocks32);

  // Wait for copy_pix AND copy_sys to finish reading my_slab before sending ACKs!
  cudaEventRecord(c->ev_exit_pix, c->copy_pix);
  cudaEventRecord(c->ev_exit_sys, c->copy_sys);
  cudaStreamWaitEvent(c->add_stream, c->ev_exit_pix, 0);
  cudaStreamWaitEvent(c->add_stream, c->ev_exit_sys, 0);
  if (r == 0) {
    hw_publish_acks(tt_aflag(c->peer_flags[3], 0), tt_aflag(c->peer_flags[4], 0),
                    nullptr, nullptr, c->add_stream);
  } else if (r == 1) {
    hw_publish_acks(tt_aflag(c->peer_flags[0], 1), tt_aflag(c->peer_flags[4], 1),
                    nullptr, nullptr, c->add_stream);
  } else if (r == 2) {
    hw_publish_acks(tt_aflag(c->peer_flags[1], 2), tt_aflag(c->peer_flags[5], 2),
                    nullptr, nullptr, c->add_stream);
  } else if (r == 3) {
    hw_publish_acks(tt_aflag(c->peer_flags[2], 3), tt_aflag(c->peer_flags[5], 3),
                    nullptr, nullptr, c->add_stream);
  } else if (r == 4) {
    hw_publish_acks(tt_aflag(c->peer_flags[0], 4), tt_aflag(c->peer_flags[5], 4),
                    nullptr, nullptr, c->add_stream);
  } else {  // r == 5
    hw_publish_acks(tt_aflag(c->peer_flags[2], 5), tt_aflag(c->peer_flags[4], 5),
                    nullptr, nullptr, c->add_stream);
  }
  cudaEventRecord(c->ev_exit_add, c->add_stream);
  cudaStreamWaitEvent(caller_s, c->ev_exit_add, 0);
}

namespace {
struct CeA2aChannel {
  int rank = 0;
  int world = 0;
  int64_t max_peer_bytes = 0;
  uint8_t* peer_slabs[8] = {nullptr};
  uint64_t* peer_flags[8] = {nullptr};
  uint64_t* d_one = nullptr;
  cudaStream_t copy_stream = nullptr;
  cudaEvent_t ev_entry = nullptr;
  cudaEvent_t ev_exit = nullptr;
  ~CeA2aChannel() {
    if (d_one) cudaFree(d_one);
    if (copy_stream) cudaStreamDestroy(copy_stream);
    if (ev_entry) cudaEventDestroy(ev_entry);
    if (ev_exit) cudaEventDestroy(ev_exit);
  }
};
static std::unordered_map<int, std::unique_ptr<CeA2aChannel>> g_a2a_channels;
}  // namespace

void init_a2a_channel(int chan_id, int rank, int world, int64_t max_peer_bytes,
                      const std::vector<int64_t>& peer_slab_ptrs,
                      const std::vector<int64_t>& peer_flag_ptrs) {
  TORCH_CHECK(world >= 2 && world <= 8 && rank >= 0 && rank < world,
              "a2a world/rank out of range");
  TORCH_CHECK(static_cast<int>(peer_slab_ptrs.size()) == world &&
                  static_cast<int>(peer_flag_ptrs.size()) == world,
              "a2a peer ptrs size mismatch");
  TORCH_CHECK(max_peer_bytes > 0 && (max_peer_bytes % 16) == 0,
              "max_peer_bytes must be positive and 16B aligned");
  auto c = std::make_unique<CeA2aChannel>();
  c->rank = rank;
  c->world = world;
  c->max_peer_bytes = max_peer_bytes;
  for (int i = 0; i < world; ++i) {
    c->peer_slabs[i] = reinterpret_cast<uint8_t*>(peer_slab_ptrs[i]);
    c->peer_flags[i] = reinterpret_cast<uint64_t*>(peer_flag_ptrs[i]);
  }
  int least_prio = 0, greatest_prio = 0;
  cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
  TORCH_CHECK(cudaStreamCreateWithPriority(&c->copy_stream, cudaStreamNonBlocking,
                                           greatest_prio) == cudaSuccess);
  TORCH_CHECK(cudaEventCreateWithFlags(&c->ev_entry, cudaEventDisableTiming) == cudaSuccess);
  TORCH_CHECK(cudaEventCreateWithFlags(&c->ev_exit, cudaEventDisableTiming) == cudaSuccess);
  dma_init_ack_flags_kernel<<<1, 16>>>(c->peer_flags[rank]);
  TORCH_CHECK(cudaMalloc(&c->d_one, sizeof(uint64_t)) == cudaSuccess);
  uint64_t one_h = 1ULL;
  TORCH_CHECK(cudaMemcpy(c->d_one, &one_h, sizeof(uint64_t), cudaMemcpyHostToDevice) == cudaSuccess);
  TORCH_CHECK(cudaDeviceSynchronize() == cudaSuccess);
  g_a2a_channels[chan_id] = std::move(c);
}

// Copy-Engine P2P All-To-All: send_buf [world, peer_bytes] -> recv_buf [world, peer_bytes].
// Uses zero SMs during P2P transfer, 100% CUDA-Graph safe, ideal for Engram DP=3 & TP=2.
void ce_all_to_all(int chan_id, torch::Tensor send_buf, torch::Tensor recv_buf,
                   int64_t caller_stream_int) {
  auto it = g_a2a_channels.find(chan_id);
  TORCH_CHECK(it != g_a2a_channels.end() && it->second != nullptr,
              "a2a channel not initialized: ", chan_id);
  auto* c = it->second.get();
  const int r = c->rank;
  const int w = c->world;
  TORCH_CHECK(send_buf.is_contiguous() && recv_buf.is_contiguous(),
              "ce_all_to_all requires contiguous buffers");
  const int64_t total_bytes = send_buf.numel() * send_buf.element_size();
  TORCH_CHECK(recv_buf.numel() * recv_buf.element_size() == total_bytes &&
                  (total_bytes % w) == 0,
              "ce_all_to_all size mismatch");
  const int64_t peer_bytes = total_bytes / w;
  TORCH_CHECK(peer_bytes > 0 && peer_bytes <= c->max_peer_bytes,
              "peer_bytes exceeds max_peer_bytes");

  cudaStream_t caller_s = reinterpret_cast<cudaStream_t>(caller_stream_int);
  const uint8_t* s_ptr = reinterpret_cast<const uint8_t*>(send_buf.data_ptr());
  uint8_t* r_ptr = reinterpret_cast<uint8_t*>(recv_buf.data_ptr());
  uint8_t* my_slab = c->peer_slabs[r];
  uint64_t* my_flags = c->peer_flags[r];
  const int64_t S = c->max_peer_bytes;
  const uint32_t peer_mask = ((1u << w) - 1u) & ~(1u << r);

  cudaEventRecord(c->ev_entry, caller_s);
  cudaStreamWaitEvent(c->copy_stream, c->ev_entry, 0);

  // Self-copy on caller_s in parallel with remote P2P
  cudaMemcpyAsync(r_ptr + static_cast<int64_t>(r) * peer_bytes,
                  s_ptr + static_cast<int64_t>(r) * peer_bytes, peer_bytes,
                  cudaMemcpyDeviceToDevice, caller_s);

  // Wait ACKs from all remote peers, then push peer slices via Copy Engine
  hw_wait_reset_mask(my_flags, 16, peer_mask, c->copy_stream);
  for (int step = 1; step < w; ++step) {
    const int dst = (r + step) % w;
    cudaMemcpyAsync(tt_slot(c->peer_slabs[dst], r, S),
                    s_ptr + static_cast<int64_t>(dst) * peer_bytes, peer_bytes,
                    cudaMemcpyDeviceToDevice, c->copy_stream);
    if (ce_flag_copy_enabled()) {
      cudaMemcpyAsync(tt_dflag(c->peer_flags[dst], r), c->d_one,
                      sizeof(uint64_t), cudaMemcpyDeviceToDevice, c->copy_stream);
    } else {
      hw_publish_u64(tt_dflag(c->peer_flags[dst], r), 1ULL, c->copy_stream);
    }
  }

  // Wait data flags from all remote peers, copy from local slab to recv_buf, publish ACKs
  hw_wait_reset_mask(my_flags, 0, peer_mask, c->copy_stream);
  for (int step = 1; step < w; ++step) {
    const int src = (r + step) % w;
    cudaMemcpyAsync(r_ptr + static_cast<int64_t>(src) * peer_bytes,
                    tt_slot(my_slab, src, S), peer_bytes,
                    cudaMemcpyDeviceToDevice, c->copy_stream);
  }
  uint64_t* af[4] = {nullptr, nullptr, nullptr, nullptr};
  int na = 0;
  for (int step = 1; step < w; ++step) {
    const int p = (r + step) % w;
    af[na++] = tt_aflag(c->peer_flags[p], r);
    if (na == 4) {
      hw_publish_acks(af[0], af[1], af[2], af[3], c->copy_stream);
      af[0] = af[1] = af[2] = af[3] = nullptr;
      na = 0;
    }
  }
  if (na > 0) {
    hw_publish_acks(af[0], af[1], af[2], af[3], c->copy_stream);
  }

  cudaEventRecord(c->ev_exit, c->copy_stream);
  cudaStreamWaitEvent(caller_s, c->ev_exit, 0);
}

// Single-launch gather of 5 ring slots (slot h holds chunk (r - 1 - h + 6) % 6)
__global__ void dma_gather_ring5_kernel(
    uint8_t* __restrict__ out_ptr,
    const uint8_t* __restrict__ my_slab,
    int64_t chunk_bytes,
    int64_t slot_stride,
    int rank) {
  const int h = blockIdx.y;  // 0..4
  const int chunk_id = (rank - 1 - h + 6) % 6;
  const int64_t n_vec = chunk_bytes >> 4;
  const uint4* src = reinterpret_cast<const uint4*>(
      my_slab + static_cast<int64_t>(h) * slot_stride);
  uint4* dst = reinterpret_cast<uint4*>(
      out_ptr + static_cast<int64_t>(chunk_id) * chunk_bytes);
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = idx0; i < n_vec; i += stride) {
    dst[i] = src[i];
  }
}

// Dequant INT8-blk32 + add local BF16 + optional BF16 bias (shared_output) -> BF16 out
__global__ void dma_dequant_add_bias_to_bf16_kernel(
    const uint8_t* __restrict__ inp_bytes,
    const __nv_bfloat16* __restrict__ add_bf16,
    const __nv_bfloat16* __restrict__ bias_bf16,
    __nv_bfloat16* __restrict__ out,
    int64_t n_blocks32) {
  const int8_t* q_ptr = reinterpret_cast<const int8_t*>(inp_bytes);
  const __half* s_ptr = reinterpret_cast<const __half*>(inp_bytes + n_blocks32 * 32);
  const uint2* q2 = reinterpret_cast<const uint2*>(q_ptr);
  const uint4* add4 = reinterpret_cast<const uint4*>(add_bf16);
  const uint4* bias4 = reinterpret_cast<const uint4*>(bias_bf16);
  uint4* out4 = reinterpret_cast<uint4*>(out);

  const int64_t lane_in_blk = threadIdx.x & 3;
  const int64_t blk_start =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 2;
  const int64_t blk_stride =
      (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 2;

  for (int64_t b = blk_start; b < n_blocks32; b += blk_stride) {
    const int64_t v_idx = b * 4 + lane_in_blk;
    const uint2 pv = q2[v_idx];
    const float sc = __half2float(s_ptr[b]);
    const int8_t* qb = reinterpret_cast<const int8_t*>(&pv);
    const uint4 av = add4[v_idx];
    const uint32_t words[4] = {av.x, av.y, av.z, av.w};
    uint4 bv_v;
    uint32_t bwords[4] = {0, 0, 0, 0};
    if (bias4 != nullptr) {
      bv_v = bias4[v_idx];
      bwords[0] = bv_v.x; bwords[1] = bv_v.y; bwords[2] = bv_v.z; bwords[3] = bv_v.w;
    }

    uint4 vo;
    uint32_t* owords = reinterpret_cast<uint32_t*>(&vo);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      __nv_bfloat162 bx = *reinterpret_cast<const __nv_bfloat162*>(&words[i]);
      float2 fx = __bfloat1622float2(bx);
      float x0 = qb[2 * i] * sc + fx.x;
      float x1 = qb[2 * i + 1] * sc + fx.y;
      if (bias4 != nullptr) {
        __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&bwords[i]);
        float2 bf = __bfloat1622float2(b2);
        x0 += bf.x;
        x1 += bf.y;
      }
      __nv_bfloat162 res = __float22bfloat162_rn(make_float2(x0, x1));
      owords[i] = *reinterpret_cast<const uint32_t*>(&res);
    }
    out4[v_idx] = vo;
  }
}

// Wave 38: 100% CUDA-Graph-safe self-resetting 6-GPU Unidir Ring Copy-Engine All-Gather.
// Achieves full 18.8 GB/s wire speed AND zero per-hop ACK overhead for decode S=64..384.
void ce_all_gather_ring_cg(int chan_id, torch::Tensor shard, torch::Tensor out,
                           int64_t caller_stream_int) {
  auto* c = get_twotier_chan(chan_id);
  const int r = c->rank;
  const int nxt = (r + 1) % 6;
  const int prv = (r + 5) % 6;
  TORCH_CHECK(shard.is_contiguous() && out.is_contiguous(),
              "ce_all_gather_ring_cg requires contiguous shard and out");
  const int64_t chunk_bytes = shard.numel() * shard.element_size();
  TORCH_CHECK(out.numel() * out.element_size() == chunk_bytes * 6 &&
                  (chunk_bytes % 16) == 0 && chunk_bytes <= c->max_chunk_bytes,
              "ce_all_gather_ring_cg size/align invalid");

  cudaStream_t caller_s = reinterpret_cast<cudaStream_t>(caller_stream_int);
  const uint8_t* src_ptr = reinterpret_cast<const uint8_t*>(shard.data_ptr());
  uint8_t* out_ptr = reinterpret_cast<uint8_t*>(out.data_ptr());
  uint8_t* my_slab = c->peer_slabs[r];
  uint64_t* my_flags = c->peer_flags[r];
  const int64_t S = c->max_chunk_bytes;

  cudaEventRecord(c->ev_entry, caller_s);
  cudaStreamWaitEvent(c->copy_pix, c->ev_entry, 0);
  cudaStreamWaitEvent(c->add_stream, c->ev_entry, 0);

  if (out_ptr + static_cast<int64_t>(r) * chunk_bytes != src_ptr) {
    cudaMemcpyAsync(out_ptr + static_cast<int64_t>(r) * chunk_bytes, src_ptr,
                    chunk_bytes, cudaMemcpyDeviceToDevice, c->add_stream);
  }

  // Wait single ACK from next rank (pre-init=1 -> 0ns wait between layers)
  hw_wait_reset_mask(my_flags, 16, 1u << nxt, c->copy_pix);
  for (int h = 0; h < 5; ++h) {
    const uint8_t* s_ptr = (h == 0) ? src_ptr : tt_slot(my_slab, h - 1, S);
    if (h > 0) {
      hw_wait_reset_mask(my_flags, 0, 1u << (h - 1), c->copy_pix);
    }
    cudaMemcpyAsync(tt_slot(c->peer_slabs[nxt], h, S), s_ptr, chunk_bytes,
                    cudaMemcpyDeviceToDevice, c->copy_pix);
    if (ce_flag_copy_enabled()) {
      cudaMemcpyAsync(tt_dflag(c->peer_flags[nxt], h), c->d_one,
                      sizeof(uint64_t), cudaMemcpyDeviceToDevice, c->copy_pix);
    } else {
      hw_publish_u64(tt_dflag(c->peer_flags[nxt], h), 1ULL, c->copy_pix);
    }
  }
  cudaEventRecord(c->ev_relay_done, c->copy_pix);

  // Wait for copy_pix to finish reading slots 0..3 and for slot 4 to arrive, then gather all 5
  cudaStreamWaitEvent(c->add_stream, c->ev_relay_done, 0);
  hw_wait_reset_mask(my_flags, 0, 1u << 4, c->add_stream);
  const int g_threads = 256;
  const int g_grid_x = static_cast<int>(
      std::min<int64_t>(24, ((chunk_bytes >> 4) + g_threads - 1) / g_threads));
  dma_gather_ring5_kernel<<<dim3(g_grid_x, 5, 1), g_threads, 0, c->add_stream>>>(
      out_ptr, my_slab, chunk_bytes, S, r);
  hw_publish_acks(tt_aflag(c->peer_flags[prv], r), nullptr, nullptr, nullptr,
                  c->add_stream);

  cudaEventRecord(c->ev_exit_add, c->add_stream);
  cudaStreamWaitEvent(caller_s, c->ev_exit_add, 0);
}

// Wave 38: 100% CUDA-Graph-safe self-resetting 6-GPU Unidir Ring Copy-Engine INT8 RS
// with optional BF16 shared_output epilogue fusion.
void ce_reduce_scatter_int8_ring_cg(int chan_id, torch::Tensor inp,
                                    torch::Tensor out, torch::Tensor q_scratch,
                                    c10::optional<torch::Tensor> add_in_opt,
                                    int64_t caller_stream_int) {
  auto* c = get_twotier_chan(chan_id);
  const int r = c->rank;
  const int nxt = (r + 1) % 6;
  const int prv = (r + 5) % 6;
  TORCH_CHECK(inp.scalar_type() == torch::kBFloat16 &&
                  out.scalar_type() == torch::kBFloat16 &&
                  inp.is_contiguous() && out.is_contiguous() &&
                  q_scratch.scalar_type() == torch::kUInt8 &&
                  q_scratch.is_contiguous(),
              "ce_reduce_scatter_int8_ring_cg tensor types/contiguity");
  const int64_t total_elems = inp.numel();
  TORCH_CHECK(total_elems % (6 * 32) == 0, "inp numel % 192");
  const int64_t chunk_elems = total_elems / 6;
  TORCH_CHECK(out.numel() == chunk_elems, "out numel mismatch");
  const int64_t n_blocks32 = chunk_elems / 32;
  const int64_t packed_bytes = chunk_elems + n_blocks32 * 2;
  TORCH_CHECK(q_scratch.numel() >= packed_bytes && packed_bytes <= c->max_chunk_bytes,
              "q_scratch / max_chunk_bytes");
  const __nv_bfloat16* bias_ptr = nullptr;
  if (add_in_opt.has_value() && add_in_opt->defined()) {
    TORCH_CHECK(add_in_opt->scalar_type() == torch::kBFloat16 &&
                    add_in_opt->is_contiguous() &&
                    add_in_opt->numel() == chunk_elems,
                "add_in invalid");
    bias_ptr = reinterpret_cast<const __nv_bfloat16*>(add_in_opt->data_ptr());
  }

  cudaStream_t caller_s = reinterpret_cast<cudaStream_t>(caller_stream_int);
  const __nv_bfloat16* inp_ptr = reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr());
  __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  uint8_t* q_ptr = reinterpret_cast<uint8_t*>(q_scratch.data_ptr());
  uint8_t* my_slab = c->peer_slabs[r];
  uint64_t* my_flags = c->peer_flags[r];
  const int64_t S = c->max_chunk_bytes;

  const int threads = 256;
  const int grid = static_cast<int>(
      std::min<int64_t>(64, (n_blocks32 * 4 + threads - 1) / threads));

  // Quantize hop-0 chunk on caller_s
  const int send_chunk0 = (r + 5) % 6;
  dma_quant_bf16_to_int8_blk32_kernel<<<grid, threads, 0, caller_s>>>(
      inp_ptr + send_chunk0 * chunk_elems, q_ptr, n_blocks32);

  cudaEventRecord(c->ev_entry, caller_s);
  cudaStreamWaitEvent(c->copy_pix, c->ev_entry, 0);
  cudaStreamWaitEvent(c->add_stream, c->ev_entry, 0);

  // Wait single ACK from next rank (pre-init=1 -> 0ns wait)
  hw_wait_reset_mask(my_flags, 16, 1u << nxt, c->copy_pix);

  for (int h = 0; h < 5; ++h) {
    const int recv_chunk = (r - 2 - h + 12) % 6;
    const uint8_t* src_base = (h == 0) ? q_ptr : tt_slot(my_slab, h - 1, S);
    if (h > 0) {
      cudaStreamWaitEvent(c->copy_pix, c->ev_hop[h - 1], 0);
    }
    cudaMemcpyAsync(tt_slot(c->peer_slabs[nxt], h, S), src_base, packed_bytes,
                    cudaMemcpyDeviceToDevice, c->copy_pix);
    if (ce_flag_copy_enabled()) {
      cudaMemcpyAsync(tt_dflag(c->peer_flags[nxt], h), c->d_one,
                      sizeof(uint64_t), cudaMemcpyDeviceToDevice, c->copy_pix);
    } else {
      hw_publish_u64(tt_dflag(c->peer_flags[nxt], h), 1ULL, c->copy_pix);
    }

    hw_wait_reset_mask(my_flags, 0, 1u << h, c->add_stream);
    if (h < 4) {
      dma_dequant_add_requant_int8_blk32_kernel<<<grid, threads, 0, c->add_stream>>>(
          tt_slot(my_slab, h, S), inp_ptr + recv_chunk * chunk_elems, n_blocks32);
      cudaEventRecord(c->ev_hop[h], c->add_stream);
    } else {
      dma_dequant_add_bias_to_bf16_kernel<<<grid, threads, 0, c->add_stream>>>(
          tt_slot(my_slab, 4, S), inp_ptr + r * chunk_elems, bias_ptr, out_ptr,
          n_blocks32);
    }
  }
  cudaEventRecord(c->ev_exit_pix, c->copy_pix);
  cudaStreamWaitEvent(c->add_stream, c->ev_exit_pix, 0);
  hw_publish_acks(tt_aflag(c->peer_flags[prv], r), nullptr, nullptr, nullptr,
                  c->add_stream);

  cudaEventRecord(c->ev_exit_add, c->add_stream);
  cudaStreamWaitEvent(caller_s, c->ev_exit_add, 0);
}

// Bidirectional Full-Duplex Copy-Engine Ring All-Gather (any contiguous dtype):
//   cw_id:  clockwise ring 0->1->...->W-1->0 (handles first half [0 : half_bytes])
//   ccw_id: counter-clockwise ring 0->W-1->...->1->0 (handles second half [half_bytes : chunk_bytes])
// Saturates both directions of cross-socket PCIe Gen4 x16 / xGMI simultaneously!
void ce_all_gather_bidir(int cw_id, int ccw_id, torch::Tensor shard,
                         torch::Tensor out, int64_t caller_stream_int) {
  auto* cw = get_chan(cw_id);
  auto* ccw = get_chan(ccw_id);
  const int W = cw->world;
  const int r = cw->rank;
  TORCH_CHECK(ccw->world == W && ccw->rank == r, "bidir channel mismatch");
  TORCH_CHECK(shard.is_contiguous() && out.is_contiguous(),
              "ce_all_gather_bidir requires contiguous shard and out");
  const int64_t chunk_bytes = shard.numel() * shard.element_size();
  TORCH_CHECK(out.numel() * out.element_size() == chunk_bytes * W,
              "out nbytes mismatch");
  TORCH_CHECK(chunk_bytes % 32 == 0, "chunk_bytes must be divisible by 32");
  const int64_t half_bytes = chunk_bytes / 2;
  TORCH_CHECK(half_bytes <= cw->max_chunk_bytes && half_bytes <= ccw->max_chunk_bytes,
              "half_bytes exceeds channel max_chunk_bytes");

  cudaStream_t caller_s = reinterpret_cast<cudaStream_t>(caller_stream_int);
  const uint8_t* shard_ptr = reinterpret_cast<const uint8_t*>(shard.data_ptr());
  uint8_t* out_ptr = reinterpret_cast<uint8_t*>(out.data_ptr());

  cudaEventRecord(cw->ev_entry, caller_s);
  cudaStreamWaitEvent(cw->copy_stream, cw->ev_entry, 0);
  cudaStreamWaitEvent(cw->add_stream, cw->ev_entry, 0);
  cudaStreamWaitEvent(ccw->copy_stream, cw->ev_entry, 0);
  cudaStreamWaitEvent(ccw->add_stream, cw->ev_entry, 0);

  if (out_ptr + static_cast<int64_t>(r) * chunk_bytes != shard_ptr) {
    cudaMemcpyAsync(out_ptr + static_cast<int64_t>(r) * chunk_bytes, shard_ptr,
                    half_bytes, cudaMemcpyDeviceToDevice, cw->add_stream);
    cudaMemcpyAsync(out_ptr + static_cast<int64_t>(r) * chunk_bytes + half_bytes,
                    shard_ptr + half_bytes, half_bytes, cudaMemcpyDeviceToDevice,
                    ccw->add_stream);
  }

  auto launch_dir = [&](CeRingChannel* c, int dir, int64_t off) {
    uint8_t* local_base = reinterpret_cast<uint8_t*>(c->local_slab);
    uint8_t* next_base = reinterpret_cast<uint8_t*>(c->next_slab);
    for (int h = 0; h < W - 1; ++h) {
      const uint64_t s_seq = ++c->seq;
      const int slot = static_cast<int>((s_seq - 1) % kRingSlots);
      const uint64_t prev_seq = s_seq - 1;
      const int prev_slot =
          (h > 0) ? static_cast<int>((prev_seq - 1) % kRingSlots) : 0;
      const int recv_chunk = (dir > 0) ? ((r - 1 - h + 2 * W) % W)
                                       : ((r + 1 + h) % W);
      const uint8_t* src_base =
          (h == 0) ? (shard_ptr + off)
                   : (local_base + prev_slot * c->max_chunk_bytes);
      uint8_t* dst_remote = next_base + slot * c->max_chunk_bytes;
      uint8_t* recv_local = local_base + slot * c->max_chunk_bytes;

      if (h > 0) {
        hw_wait_geq_u64(data_flag_slot(c->local_flags, prev_slot), prev_seq,
                        c->copy_stream);
      }
      if (s_seq > static_cast<uint64_t>(kRingSlots)) {
        hw_wait_geq_u64(ack_flag_slot(c->local_flags, slot), s_seq - kRingSlots,
                        c->copy_stream);
      }
      cudaMemcpyAsync(dst_remote, src_base, half_bytes,
                      cudaMemcpyDeviceToDevice, c->copy_stream);
      hw_publish_u64(data_flag_slot(c->next_flags, slot), s_seq,
                     c->copy_stream);
      if (h > 0) {
        cudaStreamWaitEvent(c->copy_stream, c->ev_ag_hop[h - 1], 0);
        hw_publish_u64(ack_flag_slot(c->prev_flags, prev_slot), prev_seq,
                       c->copy_stream);
      }

      hw_wait_geq_u64(data_flag_slot(c->local_flags, slot), s_seq,
                      c->add_stream);
      cudaMemcpyAsync(out_ptr + static_cast<int64_t>(recv_chunk) * chunk_bytes + off,
                      recv_local, half_bytes, cudaMemcpyDeviceToDevice, c->add_stream);
      if (h < W - 2) {
        cudaEventRecord(c->ev_ag_hop[h], c->add_stream);
      } else {
        hw_publish_u64(ack_flag_slot(c->prev_flags, slot), s_seq,
                       c->add_stream);
      }
    }
  };

  launch_dir(cw, +1, 0);
  launch_dir(ccw, -1, half_bytes);

  cudaEventRecord(cw->ev_exit_add, cw->add_stream);
  cudaEventRecord(cw->ev_exit_copy, cw->copy_stream);
  cudaEventRecord(ccw->ev_exit_add, ccw->add_stream);
  cudaEventRecord(ccw->ev_exit_copy, ccw->copy_stream);
  cudaStreamWaitEvent(caller_s, cw->ev_exit_add, 0);
  cudaStreamWaitEvent(caller_s, cw->ev_exit_copy, 0);
  cudaStreamWaitEvent(caller_s, ccw->ev_exit_add, 0);
  cudaStreamWaitEvent(caller_s, ccw->ev_exit_copy, 0);
}

// Bidirectional Full-Duplex Block-32 INT8 Copy-Engine Ring Reduce-Scatter:
//   inp: [W*S, H] bf16 -> out: [S, H] bf16
//   q_scratch: contiguous uint8 with numel >= 2 * half_packed_stride (16B aligned).
void ce_reduce_scatter_int8_bidir(int cw_id, int ccw_id, torch::Tensor inp,
                                  torch::Tensor out, torch::Tensor q_scratch,
                                  int64_t caller_stream_int) {
  auto* cw = get_chan(cw_id);
  auto* ccw = get_chan(ccw_id);
  const int W = cw->world;
  const int r = cw->rank;
  TORCH_CHECK(ccw->world == W && ccw->rank == r, "bidir channel mismatch");
  TORCH_CHECK(inp.scalar_type() == torch::kBFloat16 &&
                  out.scalar_type() == torch::kBFloat16,
              "ce_reduce_scatter_int8_bidir requires bfloat16 inp/out");
  TORCH_CHECK(q_scratch.scalar_type() == torch::kUInt8 && q_scratch.is_contiguous() &&
                  inp.is_contiguous() && out.is_contiguous(),
              "ce_reduce_scatter_int8_bidir requires contiguous tensors");
  const int64_t total_elems = inp.numel();
  TORCH_CHECK(total_elems % (W * 64) == 0,
              "inp numel must be divisible by world * 64");
  const int64_t chunk_elems = total_elems / W;
  TORCH_CHECK(out.numel() == chunk_elems, "out numel mismatch");
  const int64_t half_elems = chunk_elems / 2;
  const int64_t n_blocks32 = half_elems / 32;
  const int64_t packed_bytes = half_elems + n_blocks32 * 2;
  const int64_t packed_stride = (packed_bytes + 15) & ~int64_t(15);
  TORCH_CHECK(q_scratch.numel() >= 2 * packed_stride, "q_scratch too small");
  TORCH_CHECK(packed_bytes <= cw->max_chunk_bytes && packed_bytes <= ccw->max_chunk_bytes,
              "packed_bytes exceeds channel max_chunk_bytes");

  cudaStream_t caller_s = reinterpret_cast<cudaStream_t>(caller_stream_int);
  const __nv_bfloat16* inp_ptr =
      reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr());
  __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  uint8_t* q_cw = reinterpret_cast<uint8_t*>(q_scratch.data_ptr());
  uint8_t* q_ccw = q_cw + packed_stride;

  const int threads = 256;
  const int q_grid = static_cast<int>(
      std::min<int64_t>(64, (n_blocks32 * 4 + threads - 1) / threads));
  const int add_grid = static_cast<int>(
      std::min<int64_t>(64, (n_blocks32 * 4 + threads - 1) / threads));

  // Quantize both hop-0 send halves on caller_s before releasing both rings.
  const int send_cw0 = (r - 1 + W) % W;
  const int send_ccw0 = (r + 1) % W;
  dma_quant_bf16_to_int8_blk32_kernel<<<q_grid, threads, 0, caller_s>>>(
      inp_ptr + send_cw0 * chunk_elems, q_cw, n_blocks32);
  dma_quant_bf16_to_int8_blk32_kernel<<<q_grid, threads, 0, caller_s>>>(
      inp_ptr + send_ccw0 * chunk_elems + half_elems, q_ccw, n_blocks32);

  cudaEventRecord(cw->ev_entry, caller_s);
  cudaStreamWaitEvent(cw->copy_stream, cw->ev_entry, 0);
  cudaStreamWaitEvent(cw->add_stream, cw->ev_entry, 0);
  cudaStreamWaitEvent(ccw->copy_stream, cw->ev_entry, 0);
  cudaStreamWaitEvent(ccw->add_stream, cw->ev_entry, 0);

  auto launch_rs_dir = [&](CeRingChannel* c, int dir, int64_t elem_off, uint8_t* q0) {
    uint8_t* local_base = reinterpret_cast<uint8_t*>(c->local_slab);
    uint8_t* next_base = reinterpret_cast<uint8_t*>(c->next_slab);
    for (int h = 0; h < W - 1; ++h) {
      const uint64_t s_seq = ++c->seq;
      const int slot = static_cast<int>((s_seq - 1) % kRingSlots);
      const uint64_t prev_seq = s_seq - 1;
      const int prev_slot =
          (h > 0) ? static_cast<int>((prev_seq - 1) % kRingSlots) : 0;
      const int recv_chunk = (dir > 0) ? ((r - 2 - h + 2 * W) % W)
                                       : ((r + 2 + h) % W);
      const uint8_t* src_base =
          (h == 0) ? q0 : (local_base + prev_slot * c->max_chunk_bytes);
      uint8_t* dst_remote = next_base + slot * c->max_chunk_bytes;
      uint8_t* recv_local = local_base + slot * c->max_chunk_bytes;
      const __nv_bfloat16* local_add_src =
          inp_ptr + recv_chunk * chunk_elems + elem_off;

      if (h > 0) {
        cudaStreamWaitEvent(c->copy_stream, c->ev_add_hop[h - 1], 0);
      }
      if (s_seq > static_cast<uint64_t>(kRingSlots)) {
        hw_wait_geq_u64(ack_flag_slot(c->local_flags, slot), s_seq - kRingSlots,
                        c->copy_stream);
      }
      cudaMemcpyAsync(dst_remote, src_base, packed_bytes,
                      cudaMemcpyDeviceToDevice, c->copy_stream);
      hw_publish_u64(data_flag_slot(c->next_flags, slot), s_seq,
                     c->copy_stream);
      if (h > 0) {
        hw_publish_u64(ack_flag_slot(c->prev_flags, prev_slot), prev_seq,
                       c->copy_stream);
      }

      hw_wait_geq_u64(data_flag_slot(c->local_flags, slot), s_seq,
                      c->add_stream);
      if (h < W - 2) {
        dma_dequant_add_requant_int8_blk32_kernel<<<add_grid, threads, 0,
                                                    c->add_stream>>>(
            recv_local, local_add_src, n_blocks32);
        cudaEventRecord(c->ev_add_hop[h], c->add_stream);
      } else {
        dma_dequant_add_to_bf16_kernel<<<add_grid, threads, 0, c->add_stream>>>(
            recv_local, local_add_src, out_ptr + elem_off, n_blocks32);
        hw_publish_u64(ack_flag_slot(c->prev_flags, slot), s_seq,
                       c->add_stream);
      }
    }
  };

  launch_rs_dir(cw, +1, 0, q_cw);
  launch_rs_dir(ccw, -1, half_elems, q_ccw);

  cudaEventRecord(cw->ev_exit_add, cw->add_stream);
  cudaEventRecord(cw->ev_exit_copy, cw->copy_stream);
  cudaEventRecord(ccw->ev_exit_add, ccw->add_stream);
  cudaEventRecord(ccw->ev_exit_copy, ccw->copy_stream);
  cudaStreamWaitEvent(caller_s, cw->ev_exit_add, 0);
  cudaStreamWaitEvent(caller_s, cw->ev_exit_copy, 0);
  cudaStreamWaitEvent(caller_s, ccw->ev_exit_add, 0);
  cudaStreamWaitEvent(caller_s, ccw->ev_exit_copy, 0);
}

bool hw_memops_ready() { return get_memops().ready; }

// Fast vectorized CUDA Block-32 INT8 + Meta quantizer (4 threads / 32-elem group).
// Layout per row (H + (H/32)*2 + 64 bytes, 16B aligned when H % 256 == 0):
//   [0 .. H-1]                     : int8 quantized hidden states
//   [H .. H + (H/32)*2 - 1]        : fp16 block scales
//   [H + (H/32)*2 .. +31]          : float32 topk_weights[0..7] (0-padded)
//   [H + (H/32)*2 + 32 .. +63]     : int32 topk_ids[0..7] (0-padded)
__global__ void ep_quant_bf16_to_int8_blk32_meta_cuda_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ tw,
    const int32_t* __restrict__ tid,
    uint8_t* __restrict__ packed,
    int64_t M,
    int64_t H,
    int64_t num_groups,
    int64_t packed_stride,
    int64_t stride_xm,
    int64_t stride_twm,
    int64_t stride_tidm,
    int topk) {
  const int64_t total_groups = M * num_groups;
  const int64_t gid_start =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 2;
  const int64_t gid_stride =
      (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 2;
  const int lane = threadIdx.x & 3;
  const int64_t meta_off = H + num_groups * 2;

  for (int64_t gid = gid_start; gid < total_groups; gid += gid_stride) {
    const int64_t row = gid / num_groups;
    const int64_t g = gid - row * num_groups;

    const __nv_bfloat16* x_row = x + row * stride_xm + g * 32 + lane * 8;
    uint4 v4 = *reinterpret_cast<const uint4*>(x_row);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
    float f[8];
    float local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 p = __bfloat1622float2(b2[i]);
      f[2 * i] = p.x;
      f[2 * i + 1] = p.y;
      local_max = fmaxf(local_max, fmaxf(fabsf(p.x), fabsf(p.y)));
    }
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));

    const float scale = fmaxf(local_max * (1.0f / 127.0f), 1e-7f);
    const float inv_scale = 1.0f / scale;

    uint32_t qlo = 0u, qhi = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int qv = __float2int_rn(fminf(fmaxf(f[i] * inv_scale, -127.0f), 127.0f));
      qlo |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qv)))
              << (8 * i));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int qv =
          __float2int_rn(fminf(fmaxf(f[4 + i] * inv_scale, -127.0f), 127.0f));
      qhi |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qv)))
              << (8 * i));
    }

    uint8_t* row_p = packed + row * packed_stride;
    *reinterpret_cast<uint2*>(row_p + g * 32 + lane * 8) = make_uint2(qlo, qhi);
    if (lane == 0) {
      reinterpret_cast<__half*>(row_p + H)[g] = __float2half_rn(scale);
    }
    if (g == 0) {
      float* tw_dst = reinterpret_cast<float*>(row_p + meta_off);
      int32_t* tid_dst = reinterpret_cast<int32_t*>(row_p + meta_off + 32);
      const int k0 = lane * 2;
      const int k1 = k0 + 1;
      tw_dst[k0] = (k0 < topk) ? tw[row * stride_twm + k0] : 0.0f;
      tw_dst[k1] = (k1 < topk) ? tw[row * stride_twm + k1] : 0.0f;
      tid_dst[k0] = (k0 < topk) ? tid[row * stride_tidm + k0] : 0;
      tid_dst[k1] = (k1 < topk) ? tid[row * stride_tidm + k1] : 0;
    }
  }
}

__global__ void ep_dequant_int8_blk32_meta_cuda_kernel(
    const uint8_t* __restrict__ packed,
    __nv_bfloat16* __restrict__ out_hs,
    float* __restrict__ out_tw,
    int32_t* __restrict__ out_tid,
    int64_t M,
    int64_t H,
    int64_t num_groups,
    int64_t packed_stride,
    int topk) {
  const int64_t total_groups = M * num_groups;
  const int64_t gid_start =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 2;
  const int64_t gid_stride =
      (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 2;
  const int lane = threadIdx.x & 3;
  const int64_t meta_off = H + num_groups * 2;

  for (int64_t gid = gid_start; gid < total_groups; gid += gid_stride) {
    const int64_t row = gid / num_groups;
    const int64_t g = gid - row * num_groups;

    const uint8_t* row_p = packed + row * packed_stride;
    const float scale =
        __half2float(reinterpret_cast<const __half*>(row_p + H)[g]);
    const uint2 q2 = *reinterpret_cast<const uint2*>(row_p + g * 32 + lane * 8);

    uint4 out4;
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(&out4);
    const int8_t* qb = reinterpret_cast<const int8_t*>(&q2);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      dst2[i] = __floats2bfloat162_rn(static_cast<float>(qb[2 * i]) * scale,
                                      static_cast<float>(qb[2 * i + 1]) * scale);
    }
    *reinterpret_cast<uint4*>(out_hs + row * H + g * 32 + lane * 8) = out4;

    if (g == 0) {
      const float* tw_src = reinterpret_cast<const float*>(row_p + meta_off);
      const int32_t* tid_src =
          reinterpret_cast<const int32_t*>(row_p + meta_off + 32);
      const int k0 = lane * 2;
      const int k1 = k0 + 1;
      if (k0 < topk) {
        out_tw[row * topk + k0] = tw_src[k0];
        out_tid[row * topk + k0] = tid_src[k0];
      }
      if (k1 < topk) {
        out_tw[row * topk + k1] = tw_src[k1];
        out_tid[row * topk + k1] = tid_src[k1];
      }
    }
  }
}

void ep_quant_bf16_to_int8_blk32_meta(torch::Tensor x, torch::Tensor tw,
                                      torch::Tensor tid, torch::Tensor packed,
                                      int64_t stream_int) {
  const int64_t M = x.size(0);
  const int64_t H = x.size(1);
  if (M == 0) return;
  const int topk = static_cast<int>(tw.size(1));
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && x.stride(1) == 1 &&
                  (x.stride(0) % 8) == 0 && (H % 32) == 0 && topk <= 8,
              "ep_quant_bf16_to_int8_blk32_meta: invalid x/topk");
  TORCH_CHECK(tw.scalar_type() == torch::kFloat32 && tw.stride(1) == 1 &&
                  tid.scalar_type() == torch::kInt32 && tid.stride(1) == 1 &&
                  packed.scalar_type() == torch::kUInt8 && packed.is_contiguous(),
              "ep_quant_bf16_to_int8_blk32_meta: invalid tw/tid/packed");
  const int64_t num_groups = H / 32;
  const int64_t packed_stride = packed.stride(0);
  TORCH_CHECK(packed_stride >= H + num_groups * 2 + 64 && (packed_stride % 8) == 0,
              "ep_quant_bf16_to_int8_blk32_meta: packed_stride");
  const int threads = 256;
  const int64_t total_threads = M * num_groups * 4;
  const int grid = static_cast<int>(
      std::min<int64_t>(512, (total_threads + threads - 1) / threads));
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_int);
  ep_quant_bf16_to_int8_blk32_meta_cuda_kernel<<<grid, threads, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      tw.data_ptr<float>(), tid.data_ptr<int32_t>(),
      reinterpret_cast<uint8_t*>(packed.data_ptr()), M, H, num_groups,
      packed_stride, x.stride(0), tw.stride(0), tid.stride(0), topk);
}

void ep_dequant_int8_blk32_meta(torch::Tensor packed, torch::Tensor out_hs,
                                torch::Tensor out_tw, torch::Tensor out_tid,
                                int64_t stream_int) {
  const int64_t M = packed.size(0);
  const int64_t H = out_hs.size(1);
  if (M == 0) return;
  const int topk = static_cast<int>(out_tw.size(1));
  TORCH_CHECK(packed.scalar_type() == torch::kUInt8 && packed.is_contiguous() &&
                  out_hs.scalar_type() == torch::kBFloat16 && out_hs.is_contiguous() &&
                  out_tw.scalar_type() == torch::kFloat32 && out_tw.is_contiguous() &&
                  out_tid.scalar_type() == torch::kInt32 && out_tid.is_contiguous() &&
                  (H % 32) == 0 && topk <= 8,
              "ep_dequant_int8_blk32_meta: invalid tensors");
  const int64_t num_groups = H / 32;
  const int64_t packed_stride = packed.stride(0);
  const int threads = 256;
  const int64_t total_threads = M * num_groups * 4;
  const int grid = static_cast<int>(
      std::min<int64_t>(512, (total_threads + threads - 1) / threads));
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_int);
  ep_dequant_int8_blk32_meta_cuda_kernel<<<grid, threads, 0, st>>>(
      reinterpret_cast<const uint8_t*>(packed.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out_hs.data_ptr()),
      out_tw.data_ptr<float>(), out_tid.data_ptr<int32_t>(), M, H, num_groups,
      packed_stride, topk);
}

// ============================================================================
// DeepSeek-V4.1 Host KV Offload: Fused 2-Launch 16-Byte uint4 Adaptive P2P
// ============================================================================
// Replaces the 4-launch uint32 Triton P2P gather pipeline with 2 vectorized
// 16B (uint4) CUDA kernels (18 x uint4 = 288 B NVFP4 record per warp):
//   Phase 1 (pull_push): warp-prefix-sum over swap_c in smem -> if total <
//     p2p_threshold, direct ld.global.cg.v4.u32 UVA gather (zero P2P); else
//     1/world UVA pull + 1-hop uint4 P2P push + CTA arrival barrier + sys
//     release flag.
//   Phase 2 (recv): early-exit when total < p2p_threshold; else sys acquire
//     wait on peer flags + uint4 scatter into hot_slab.
// 100% FULL CUDA-Graph safe (monotonic step_seq, 3-generation staging ring,
// bit-exact with zero sentinel collision).
namespace {

constexpr int kHostKvRowBytes = 288;
constexpr int kHostKvRowU4 = kHostKvRowBytes / 16;  // 18 x uint4 = 288 B
constexpr int kHostKvMaxT = 512;
constexpr int kHostKvNumGens = 3;

__device__ __forceinline__ uint4 host_kv_ldcg_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void host_kv_st_release_sys_u32(uint32_t* ptr,
                                                           uint32_t val) {
  asm volatile("st.release.sys.global.u32 [%0], %1;"
               :
               : "l"(ptr), "r"(val)
               : "memory");
}

__device__ __forceinline__ uint32_t
host_kv_ld_acquire_sys_u32(const uint32_t* ptr) {
  uint32_t val;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
               : "=r"(val)
               : "l"(ptr)
               : "memory");
  return val;
}

__device__ __forceinline__ int32_t host_kv_build_prefix_smem(
    const int32_t* __restrict__ swap_c, int32_t T, int32_t topk,
    int32_t* s_prefix) {
  if (threadIdx.x < 32) {
    int lane = threadIdx.x;
    int32_t running = 0;
    for (int base = 0; base < T; base += 32) {
      int idx = base + lane;
      int32_t c = 0;
      if (idx < T) {
        c = swap_c[idx];
        if (c < 0) c = 0;
        if (c > topk) c = topk;
      }
      int32_t x = c;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        int32_t n = __shfl_up_sync(0xffffffff, x, off);
        if (lane >= off) x += n;
      }
      if (idx < T) {
        s_prefix[idx] = running + (x - c);
      }
      running += __shfl_sync(0xffffffff, x, 31);
    }
    if (lane == 0) {
      s_prefix[T] = running;
    }
  }
  __syncthreads();
  return s_prefix[T];
}

__device__ __forceinline__ int32_t
host_kv_find_row_for_idx(const int32_t* s_prefix, int32_t T, int32_t idx) {
  int lo = 0, hi = T - 1;
  while (lo < hi) {
    int mid = (lo + hi + 1) >> 1;
    if (s_prefix[mid] <= idx) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

__global__ void hisparse_gather_p2p_pull_push_u4_kernel(
    const uint4* __restrict__ host_u4, uint4* __restrict__ hot_u4,
    const int32_t* __restrict__ swap_h, const int32_t* __restrict__ swap_d,
    const int32_t* __restrict__ swap_c, int32_t* __restrict__ total_out,
    int32_t* __restrict__ cta_counter,
    const int64_t* __restrict__ peer_staging_ptrs,
    const int64_t* __restrict__ peer_flag_ptrs,
    int32_t* __restrict__ step_seq_ptr, int32_t T, int32_t topk,
    int32_t hot_block_size, int64_t hot_block_stride_u4, int32_t p2p_threshold,
    int32_t max_rows_per_gen, int32_t rank, int32_t world) {
  __shared__ int32_t s_prefix[kHostKvMaxT + 1];
  int32_t total = host_kv_build_prefix_smem(swap_c, T, topk, s_prefix);

  if (total <= 0) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      total_out[0] = 0;
    }
    return;
  }

  const int num_warps = blockDim.x >> 5;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int global_warp = blockIdx.x * num_warps + warp_id;
  const int total_warps = gridDim.x * num_warps;

  // Fast path: small miss or single GPU -> direct uint4 UVA gather, zero P2P
  if (world <= 1 || total < p2p_threshold || total > max_rows_per_gen) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      total_out[0] = total;
    }
    for (int32_t idx = global_warp; idx < total; idx += total_warps) {
      int32_t g_row = -1;
      int32_t d_slot = -1;
      if (lane == 0) {
        int32_t r = host_kv_find_row_for_idx(s_prefix, T, idx);
        int32_t c = idx - s_prefix[r];
        int64_t pos = static_cast<int64_t>(r) * topk + c;
        g_row = swap_h[pos];
        d_slot = swap_d[pos];
      }
      g_row = __shfl_sync(0xffffffff, g_row, 0);
      d_slot = __shfl_sync(0xffffffff, d_slot, 0);
      if (d_slot >= 0 && g_row >= 0 && lane < kHostKvRowU4) {
        uint4 v = host_kv_ldcg_u4(
            host_u4 + static_cast<int64_t>(g_row) * kHostKvRowU4 + lane);
        int64_t blk = d_slot / hot_block_size;
        int64_t rem = d_slot % hot_block_size;
        hot_u4[blk * hot_block_stride_u4 + rem * kHostKvRowU4 + lane] = v;
      }
    }
    return;
  }

  // Large miss path: symmetric 1/world uint4 UVA pull + 1-hop uint4 P2P push
  uint32_t seq = static_cast<uint32_t>(step_seq_ptr[0]) + 1u;
  int64_t gen = static_cast<int64_t>(seq % kHostKvNumGens);
  int64_t gen_off_u4 =
      gen * static_cast<int64_t>(max_rows_per_gen) * kHostKvRowU4;

  uint4* peer_buf[8];
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    peer_buf[p] = (p < world && p != rank)
                      ? reinterpret_cast<uint4*>(peer_staging_ptrs[p]) +
                            gen_off_u4
                      : nullptr;
  }

  int32_t chunk = (total + world - 1) / world;
  int32_t lo = rank * chunk;
  int32_t hi = lo + chunk;
  if (hi > total) hi = total;

  for (int32_t idx = lo + global_warp; idx < hi; idx += total_warps) {
    int32_t g_row = -1;
    int32_t d_slot = -1;
    if (lane == 0) {
      int32_t r = host_kv_find_row_for_idx(s_prefix, T, idx);
      int32_t c = idx - s_prefix[r];
      int64_t pos = static_cast<int64_t>(r) * topk + c;
      g_row = swap_h[pos];
      d_slot = swap_d[pos];
    }
    g_row = __shfl_sync(0xffffffff, g_row, 0);
    d_slot = __shfl_sync(0xffffffff, d_slot, 0);
    if (d_slot >= 0 && g_row >= 0 && lane < kHostKvRowU4) {
      uint4 v = host_kv_ldcg_u4(
          host_u4 + static_cast<int64_t>(g_row) * kHostKvRowU4 + lane);
      int64_t blk = d_slot / hot_block_size;
      int64_t rem = d_slot % hot_block_size;
      hot_u4[blk * hot_block_stride_u4 + rem * kHostKvRowU4 + lane] = v;
      int64_t stg_off = static_cast<int64_t>(idx) * kHostKvRowU4 + lane;
      for (int p = 0; p < world; ++p) {
        if (peer_buf[p] != nullptr) {
          peer_buf[p][stg_off] = v;
        }
      }
    }
  }

  // Ensure every CTA P2P write is globally visible before signaling peers.
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    int finished = atomicAdd(cta_counter, 1) + 1;
    if (finished == static_cast<int>(gridDim.x)) {
      *cta_counter = 0;
      total_out[0] = total;
      step_seq_ptr[0] = static_cast<int32_t>(seq);
      __threadfence_system();
      for (int p = 0; p < world; ++p) {
        if (p != rank) {
          auto* fptr = reinterpret_cast<uint32_t*>(peer_flag_ptrs[p]) + rank;
          host_kv_st_release_sys_u32(fptr, seq);
        }
      }
    }
  }
}

__global__ void hisparse_gather_p2p_recv_u4_kernel(
    const uint4* __restrict__ local_staging_u4, uint4* __restrict__ hot_u4,
    const int32_t* __restrict__ swap_d, const int32_t* __restrict__ swap_c,
    const int32_t* __restrict__ total_out,
    const int64_t* __restrict__ peer_flag_ptrs,
    const int32_t* __restrict__ step_seq_ptr, int32_t T, int32_t topk,
    int32_t hot_block_size, int64_t hot_block_stride_u4, int32_t p2p_threshold,
    int32_t max_rows_per_gen, int32_t rank, int32_t world) {
  int32_t total = total_out[0];
  if (world <= 1 || total < p2p_threshold || total > max_rows_per_gen) {
    return;
  }

  uint32_t seq = static_cast<uint32_t>(step_seq_ptr[0]);
  if (threadIdx.x == 0) {
    const auto* my_flags =
        reinterpret_cast<const uint32_t*>(peer_flag_ptrs[rank]);
    for (int p = 0; p < world; ++p) {
      if (p != rank) {
        while (host_kv_ld_acquire_sys_u32(my_flags + p) < seq) {
        }
      }
    }
  }
  __syncthreads();

  __shared__ int32_t s_prefix[kHostKvMaxT + 1];
  host_kv_build_prefix_smem(swap_c, T, topk, s_prefix);

  int64_t gen = static_cast<int64_t>(seq % kHostKvNumGens);
  const uint4* stg_u4 =
      local_staging_u4 +
      gen * static_cast<int64_t>(max_rows_per_gen) * kHostKvRowU4;

  const int num_warps = blockDim.x >> 5;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int global_warp = blockIdx.x * num_warps + warp_id;
  const int total_warps = gridDim.x * num_warps;

  int32_t chunk = (total + world - 1) / world;
  int32_t my_lo = rank * chunk;
  int32_t my_hi = my_lo + chunk;
  if (my_hi > total) my_hi = total;

  int32_t peer_total = total - (my_hi - my_lo);
  for (int32_t k = global_warp; k < peer_total; k += total_warps) {
    int32_t idx = (k < my_lo) ? k : (k + (my_hi - my_lo));
    int32_t d_slot = -1;
    if (lane == 0) {
      int32_t r = host_kv_find_row_for_idx(s_prefix, T, idx);
      int32_t c = idx - s_prefix[r];
      d_slot = swap_d[static_cast<int64_t>(r) * topk + c];
    }
    d_slot = __shfl_sync(0xffffffff, d_slot, 0);
    if (d_slot >= 0 && lane < kHostKvRowU4) {
      uint4 v = stg_u4[static_cast<int64_t>(idx) * kHostKvRowU4 + lane];
      int64_t blk = d_slot / hot_block_size;
      int64_t rem = d_slot % hot_block_size;
      hot_u4[blk * hot_block_stride_u4 + rem * kHostKvRowU4 + lane] = v;
    }
  }
}

}  // namespace

void hisparse_gather_adaptive_p2p_u4(
    int64_t host_ptr, torch::Tensor hot_slab, torch::Tensor swap_h,
    torch::Tensor swap_d, torch::Tensor swap_c, torch::Tensor total_out,
    torch::Tensor cta_counter, torch::Tensor local_staging,
    torch::Tensor peer_staging_ptrs, torch::Tensor peer_flag_ptrs,
    torch::Tensor step_seq, int64_t hot_block_size, int64_t p2p_threshold,
    int64_t max_rows_per_gen, int64_t rank, int64_t world,
    int64_t stream_int) {
  const int32_t T = static_cast<int32_t>(swap_h.size(0));
  const int32_t topk = static_cast<int32_t>(swap_h.size(1));
  if (T <= 0) return;
  TORCH_CHECK(T <= kHostKvMaxT, "hisparse_gather_adaptive_p2p_u4: T exceeds ",
              kHostKvMaxT);
  TORCH_CHECK(world >= 1 && world <= 8,
              "hisparse_gather_adaptive_p2p_u4: world must be in [1, 8]");
  TORCH_CHECK(hot_slab.stride(0) % 16 == 0,
              "hisparse_gather_adaptive_p2p_u4: hot_slab stride(0) must be 16B aligned");
  const int64_t hot_block_stride_u4 = hot_slab.stride(0) / 16;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_int);
  const int num_ctas = std::min<int>(64, std::max<int>(8, T * 2));
  constexpr int kThreads = 128;

  hisparse_gather_p2p_pull_push_u4_kernel<<<num_ctas, kThreads, 0, st>>>(
      reinterpret_cast<const uint4*>(host_ptr),
      reinterpret_cast<uint4*>(hot_slab.data_ptr()), swap_h.data_ptr<int32_t>(),
      swap_d.data_ptr<int32_t>(), swap_c.data_ptr<int32_t>(),
      total_out.data_ptr<int32_t>(), cta_counter.data_ptr<int32_t>(),
      peer_staging_ptrs.data_ptr<int64_t>(), peer_flag_ptrs.data_ptr<int64_t>(),
      step_seq.data_ptr<int32_t>(), T, topk,
      static_cast<int32_t>(hot_block_size), hot_block_stride_u4,
      static_cast<int32_t>(p2p_threshold),
      static_cast<int32_t>(max_rows_per_gen), static_cast<int32_t>(rank),
      static_cast<int32_t>(world));

  hisparse_gather_p2p_recv_u4_kernel<<<num_ctas, kThreads, 0, st>>>(
      reinterpret_cast<const uint4*>(local_staging.data_ptr()),
      reinterpret_cast<uint4*>(hot_slab.data_ptr()), swap_d.data_ptr<int32_t>(),
      swap_c.data_ptr<int32_t>(), total_out.data_ptr<int32_t>(),
      peer_flag_ptrs.data_ptr<int64_t>(), step_seq.data_ptr<int32_t>(), T, topk,
      static_cast<int32_t>(hot_block_size), hot_block_stride_u4,
      static_cast<int32_t>(p2p_threshold),
      static_cast<int32_t>(max_rows_per_gen), static_cast<int32_t>(rank),
      static_cast<int32_t>(world));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("hw_memops_ready", &hw_memops_ready);
  m.def("ring_num_slots", &ring_num_slots);
  m.def("twotier_num_slots", &twotier_num_slots);
  m.def("can_access_peer", &can_access_peer);
  m.def("alloc_ipc_buffer", &alloc_ipc_buffer);
  m.def("free_ipc_buffer", &free_ipc_buffer);
  m.def("get_ipc_handle_bytes", &get_ipc_handle_bytes);
  m.def("open_ipc_handle_bytes", &open_ipc_handle_bytes);
  m.def("close_ipc_handle", &close_ipc_handle);
  m.def("init_channel", &init_channel);
  m.def("init_twotier_channel", &init_twotier_channel);
  m.def("ce_reduce_scatter", &ce_reduce_scatter);
  m.def("ce_reduce_scatter_int8", &ce_reduce_scatter_int8,
        "Block-32 INT8 Ring Reduce-Scatter");
  m.def("ce_reduce_scatter_int8_bidir", &ce_reduce_scatter_int8_bidir,
        "Bidirectional Full-Duplex Block-32 INT8 Ring Reduce-Scatter");
  m.def("ce_all_gather_int8", &ce_all_gather_int8, "Block-32 INT8 Ring All-Gather");
  m.def("ce_all_gather", &ce_all_gather);
  m.def("ce_all_gather_bidir", &ce_all_gather_bidir,
        "Bidirectional Full-Duplex Copy-Engine Ring All-Gather");
  m.def("ce_all_reduce_inplace", &ce_all_reduce_inplace);
  m.def("ce_all_gather_2tier", &ce_all_gather_2tier,
        "2-Tier 4+2 PCIe Switch Copy-Engine All-Gather (CUDA-Graph safe)");
  m.def("ce_reduce_scatter_int8_2tier", &ce_reduce_scatter_int8_2tier,
        "2-Tier 4+2 PCIe Switch Copy-Engine INT8 Reduce-Scatter (CUDA-Graph safe)");
  m.def("ce_all_gather_4plus2", &ce_all_gather_4plus2,
        "Ring-Relay 4+2 Copy-Engine All-Gather (CUDA-Graph safe)");
  m.def("ce_reduce_scatter_int8_4plus2", &ce_reduce_scatter_int8_4plus2,
        "Ring-Relay 4+2 Copy-Engine INT8 Reduce-Scatter (CUDA-Graph safe)");
  m.def("init_a2a_channel", &init_a2a_channel,
        "Initialize Copy-Engine P2P All-To-All channel");
  m.def("ce_all_to_all", &ce_all_to_all,
        "Copy-Engine P2P All-To-All (CUDA-Graph safe)");
  m.def("ce_all_gather_ring_cg", &ce_all_gather_ring_cg,
        "CUDA-Graph-safe 6-GPU Unidir Ring Copy-Engine All-Gather");
  m.def("ce_reduce_scatter_int8_ring_cg", &ce_reduce_scatter_int8_ring_cg,
        "CUDA-Graph-safe 6-GPU Unidir Ring Copy-Engine INT8 Reduce-Scatter (+optional bias)");
  m.def("ep_quant_bf16_to_int8_blk32_meta", &ep_quant_bf16_to_int8_blk32_meta,
        "Vectorized CUDA Block-32 INT8 + Meta quantizer");
  m.def("ep_dequant_int8_blk32_meta", &ep_dequant_int8_blk32_meta,
        "Vectorized CUDA Block-32 INT8 + Meta dequantizer");
  m.def("hisparse_gather_adaptive_p2p_u4", &hisparse_gather_adaptive_p2p_u4,
        "Fused 2-launch 16B uint4 adaptive UVA/P2P gather for Host KV Offload");
}
