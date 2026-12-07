# Sparse Host KV Offload — 5× KV Capacity Expansion (Researcher Reference)

This document describes the V4.1-native 4-source-layer **Host-RAM Sparse KV
Offload** subsystem that expands 4× 80G GPU KV capacity by **4.1×–5.3×**
(`2.01M → 8.3M–10.7M` on unified 4×80G TP4 `2.20 GB`, and
**`3.07M → 12.26M–15.92M`** on `2P+4D` 4D `3.10 GB`) while staying 100%
compatible with `FULL_DECODE_ONLY` CUDA Graphs, unmodified `SparseMlaPartial` /
`SparseMlaMerge` CuTe DSL kernels, and `2P+4D` LMCache PD disaggregation
(LMCache L1 RAM + NVMe L2 handles cold/idle multi-turn sessions beyond active
GPU-indexed capacity).

Implementation files:
- `vllm` branch:
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/host_kv_offload.py`
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/quantize.py` (`store_compressed_records_offload`)
  - `vllm/models/deepseek_v41/compressor.py` (static `CompressorStateCache`)
  - `vllm/v1/core/kv_cache_utils.py` (dynamic KV range reporting)
- `main` branch:
  - [`patches/lmcache/0013-host-shm-kv-group.patch`](../../../patches/lmcache/0013-host-shm-kv-group.patch)

Related docs: [`../README.md`](../README.md) · [`BENCHMARKS.md`](BENCHMARKS.md) · [`KERNELS-AND-RUNTIME.md`](KERNELS-AND-RUNTIME.md) · [`ADAPTIVE-SPECULATIVE-DECODING.md`](ADAPTIVE-SPECULATIVE-DECODING.md)

---

## 1. Why DeepSeek-V4.1-Flash Is Uniquely Suited for Sparse Host KV Offload

DeepSeek-V4.1-Flash uses a 20+20 YOCO architecture where global attention KV is
materialized on **only 4 source layers (`[2, 8, 14, 20]`)**, and every global
attention layer attends sparsely to only `index_topk = 512` compressed records:

| KV Component | Layers | Compression / Format | Per-Token Footprint | Share of Context-Scaling KV | Residency |
|---|---|---|---:|---:|---|
| **Compressed Global KV** | `L2, L8, L14` (`cr=2`) + `L20` (`cr=1`) | `288 B` NVFP4 record (`144 B/tok × 3 + 288 B/tok × 1`) | **`720 B/tok`** | **80.9%** | **1× Shared Pinned `/dev/shm` (Host RAM)** |
| **Sparse Indexer K** | `L2, L8, L14, L20` | `68 B` MXFP4 record | **`176 B/tok`** | **19.1%** | **GPU HBM** (100% GPU-speed Top-512 indexing) |
| **Sliding Window (SWA-128)** | 43 layers | `W = 128` fixed window (`528 B` MXFP8) | Bounded per req (does not scale with context) | — | **GPU HBM** |

Because sparse attention reads at most `512 × 288 B = 144 KB` per query token
per source layer regardless of whether prompt length is `64K` or `1M`, moving
the `720 B/tok` compressed KV to shared pinned Host RAM removes **80.9%** of
context-scaling GPU HBM pressure while keeping 100% of Sparse Indexer scoring
and SWA on GPU.

---

## 2. System Architecture

```mermaid
flowchart TB
    subgraph Host["Host RAM — 1× Shared Pinned /dev/shm mmap (Shared Across All 4 TP Ranks)"]
        HCmp["4 Source Layers Compressed KV (720 B/tok)<br/>L2/L8/L14: cr=2 (18,432 B / 128-tok) · L20: cr=1 (36,864 B / 128-tok)"]
    end

    subgraph GPU["Per-GPU HBM (e.g. 3.10 GB KV Budget on 4D)"]
        IdxPool["HMA Pool (2.60 GiB on 4D):<br/>Indexer K (1024-tok blocks) + SWA-128"]
        Slab["Unified GPU Slab (0.29 GiB total static @ max_num_seqs=64):<br/>• Block 0: Null block<br/>• Resident Active Tail: newest 2 blocks/req (zero RAW races)<br/>• 2-Tier Hot-Buffer: 4096 slots/req (c<=32) / 1024 (c=33..64) sharing 144 MiB slab"]
        Comp["Static CompressorStateCache (~3 MiB, outside HMA)"]
    end

    subgraph DataPlane["CUDA-Graph-Safe Data Plane"]
        Res["hisparse_resolve_residency (native cr=1/2)"]
        H2D["Direct 16B uint4 UVA H2D (`hisparse_gather_compact`):<br/>0 miss -> exit (~2 us) | miss -> UVA __ldcg (~13-15 us)"]
        D2H["Async 1/4 D2H Flush (block_id % 4 == rank, 512B-aligned)"]
    end

    subgraph LMC["LMCache Zero-PCIe Host-SHM Bridge (patches/lmcache/0013)"]
        LMC_S["lmcache-server mmaps SharedHostKVPool directly:<br/>81% compressed KV transfers via Host memcpy (0 PCIe)<br/>19% Indexer K + SWA via CUDA IPC + 128<->1024 MXFP4 repack"]
    end

    IdxPool --> Res
    Res -->|Hit| Slab
    Res -->|Miss| H2D --> Slab
    HCmp --> H2D
    Slab -->|Sealed block| D2H --> HCmp
    Slab -->|Unmodified base ptr + stride| MLA["SparseMlaPartial / SparseMlaMerge (Zero Kernel Edits)"]
    HCmp <--> LMC_S
    IdxPool <--> LMC_S
```

---

## 3. Core Engineering Components

### 3.1 1× Shared Pinned `/dev/shm` Pool (`SharedHostKVPool`)
All 4 TP workers map the **same** POSIX `/dev/shm` backing file and call
`cudaHostRegister` independently — consuming `1×` physical Host RAM (`~11 GiB`
at `15.9M` tokens) rather than `4×` (`44 GiB`). Startup checks
`/proc/meminfo` (`MemAvailable`) to guard against host OOM alongside the
`188.8 GiB` `/mnt/engram-shm` table.

### 3.2 Eliminating HMA Pool Fragmentation (`1024`-Token Blocks + Static `CompressorStateCache`)
- Pulling the tiny `~3 MiB` `CompressorStateCache` out of vLLM's unified HMA
  pool prevents its `32,768 B` page size from padding `22,528 B` Indexer K
  pages (`35.4%` VRAM waste avoided).
- Setting `VLLM_DSV41_OFFLOAD_INDEXER_BLOCK_SIZE=1024` aligns GPU Indexer K
  pages directly to `LMCACHE_CHUNK_SIZE=1024`, minimizing page-table metadata
  and maximizing usable token capacity (`2.60 GiB` Indexer K + SWA pool →
  `12.26M–15.92M` dynamic tokens).

### 3.3 Unified Zero-Edit GPU Slab & Default 2-Tier Hot-Buffer
Each source layer owns one contiguous `gpu_slab` holding:
1. **Block 0**: null block.
2. **Resident Active Tail (`2 blocks/req`)**: newly compressed tokens are
   written here on GPU first, eliminating same-layer and next-step read-after-write
   (RAW) races against async Host flushes.
3. **Default 2-Tier Hot-Buffer (shared `144 MiB` slab)**:
   - When `max_num_seqs > 32` (e.g. `64` on 4D), Tier-A (`c <= 32`) gets
     **`4,096` slots/req** (`+33%` hot cache over fixed `3,072`) while Tier-B
     (`c = 33..64`, where `4D` runs `K = 0` top-512) automatically gets
     **`1,024` slots/req** — sharing the exact same physical `144 MiB` GPU slab.
   - Because Active Tail and Hot-Buffer share a single base pointer and
     `cmp_block_bytes` stride, **`SparseMlaPartial` and `SparseMlaMerge` CuTe
     DSL kernels require zero modifications**.
   - `estimate_host_kv_offload_gpu_bytes()` automatically deducts the exact
     static reserve (`0.29 GiB` on `4D` `max_num_seqs=64`, including Active
     Tail, 2-Tier Hot-Buffer, LRU/DGI tables, and `48 MiB` sparse prefill
     staging) inside `GPUWorker.determine_available_memory` so neither
     `--kv-cache-memory` nor `--gpu-memory-utilization` can over-commit VRAM.

### 3.4 CUDA-Graph-Safe Data Plane & 64B-Aligned `1/4 D2H`
- **Fused Step Setup**: single-CTA `_prepare_step_offload_kernel` (~8 µs, zero
  allocations) + `_sync_resident_bt_hi_kernel` (~1.5 µs) update active request
  state and Tier-A/B tables cleanly inside FULL CUDA Graphs, masking padding
  rows (`request_state_indices == -1`) and resetting LRU state after capture.
- **Direct GPU-Dynamic H2D**:
  - `hisparse_resolve_residency` (`source_block_size = block_size // compress_ratio`)
    resolves Resident Tail + Hot-Buffer hits and emits deduplicated miss indices.
  - `total_misses == 0`: immediate exit (`~2 µs`).
  - `total_misses > 0`: direct 16B `uint4` UVA `__ldcg` gather via
    `hisparse_gather_compact` (`~13–15 µs` in FULL CUDA Graph).
- **Cache-Line-Safe `1/4 D2H`**: because each compressed KV record is `288 B`
  (not a multiple of `64 B`), `1/4 D2H` never splits odd/even rows across
  ranks; it flushes whole sealed blocks (`block_id % 4 == rank`, `512 B`-aligned)
  or `576 B` (`2 rows = 9 × 64 B`) aligned pairs, preventing cross-GPU false
  sharing.
- **Prefill / Decode Buffer Isolation**: sparse prefill gathers into an
  independent temporary GPU staging buffer (`48 MiB` reserved), never evicting
  active decode requests from the Hot-Buffer.

### 3.5 Zero-PCIe Host-SHM LMCache Bridge (`patches/lmcache/0013`)
In `2P+4D` PD disaggregation, `2P` runs pure-GPU KV (`3.00 GB/GPU`) while `4D`
runs Sparse Host KV Offload (`3.10 GB/GPU`):
- `patches/lmcache/0013-host-shm-kv-group.patch` adds
  `register_external_shm_storage()` (`CpuShmTensorWrapper`) so `lmcache-server`
  mmaps `4D`'s `SharedHostKVPool` directly with zero copy and no ownership
  transfer.
- During `2P → LMCache → 4D` handoff (and L2 NVMe store/retrieve):
  - **81% of KV (`720 B/tok` compressed KV)** transfers directly via **Host-SHM
    `memcpy` (zero PCIe)** into `4D`'s `/dev/shm` pool.
  - **19% of KV (Indexer K + SWA)** transfers via CUDA IPC into `4D`'s GPU HBM,
    with automatic **MXFP4 Indexer K `128 ↔ 1024` block repacking** bridging
    `2P` (`128`-tok) and `4D` (`1024`-tok) seamlessly.
- Operational note: because `lmcache-server` holds an open `mmap` to `4D`'s
  `/dev/shm/vllm_dsv41_host_kv_*.bin`, always restart `lmcache-server` together
  with `4D` (never `podman rm -f` `4D` repeatedly without restarting
  `lmcache-server`) so deleted SHM segments are released immediately.

---

## 4. Capacity, VRAM & Throughput Impact

| Configuration (`4× 80G` Decode, 180 W) | KV Budget / GPU | Static Offload VRAM | Active KV Token Capacity | `prose c=1` | `prose c=32` | `prose c=64` | Post-Stress Free VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pure TP4 (`compose.yml`, GPU-only KV) | `2.20 GB` | `0 GiB` | `2.01M` (`1.92× 1M`) | `250.2 tok/s` | `1,740.8 tok/s` | — | — |
| Old `2P+4D` 4D (GPU-only KV) | `3.00 GB` | `0 GiB` | `3.07M` (`2.93× 1M`) | `250.9 tok/s` | — | — | `~1.2 GiB` |
| **Current `2P+4D` 4D (Host KV Offload + 2-Tier Hot-Buffer)** | **`3.10 GB`** | **`0.29 GiB`** | **`12.26M – 15.92M`** (**`11.69× – 15.19× 1M`**) | **`258.9 tok/s`** | **`1,805.9 tok/s`** | **`2,425.3 tok/s`** | **`457 – 525 MiB`** |

Under live multi-agent traffic (`Running = 16–18 @ ~55K` avg context), `2P+4D`
with Sparse Host KV Offload sustains **`982 – 1,043 tok/s`** (`58–62 tok/s/req`,
`437–505 MiB` free VRAM, `0` OOM, `0` eager metadata warnings).

---

## 5. Configuration Reference

| Variable | Default / `compose.pd.yml` 4D | Purpose |
|---|---|---|
| `VLLM_DSV41_HOST_KV_OFFLOAD` | `0` (`1` on 4D) | Master switch enabling Sparse Host KV Offload |
| `VLLM_DSV41_OFFLOAD_INDEXER_BLOCK_SIZE` | `1024` | GPU Indexer K block size (matches `LMCACHE_CHUNK_SIZE=1024`) |
| `VLLM_DSV41_HOT_HI_TIER_MAX_REQS` | `32` | Max concurrency for Tier-A high-capacity Hot-Buffer |
| `VLLM_DSV41_HOT_HI_SLOTS` | `4096` | Tier-A Hot-Buffer slots/req (`c <= 32`) |
| `VLLM_DSV41_HOT_SLOTS_CR2` / `CR1` | auto (`1024` if `max_seqs>32`, else `4096`) | Optional override for Tier-B / single-tier Hot-Buffer slots/req |
| `VLLM_DSV41_HOST_KV_GB` | `0` (auto-sized to GPU Indexer blocks) | Optional shared Host RAM pool cap in GiB |
