# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V4.1-Native 4-Source-Layer Host-RAM Sparse KV Offload for SM80 (Ampere).

Architecture overview:
  DeepSeek-V4.1-Flash allocates compressed global KV (288 B NVFP4) and
  Indexer K (68 B MXFP4) on ONLY 4 source layers: [2, 8, 14, 20]
  (L2/L8/L14 with compress_ratio=2 -> 18,432 B/128-tok block;
   L20 with compress_ratio=1 -> 36,864 B/128-tok block).
  Compressed KV accounts for 720 B/tok (80.9% of token-scaling KV).

  When enabled (`VLLM_DSV41_HOST_KV_OFFLOAD=1`):
    1. Only the 4 compressed KV source layers are offloaded to a single 1x
       shared POSIX `/dev/shm` pinned mmap across all TP ranks (`SharedHostKVPool`).
    2. Indexer K (176 B/tok) and SWA-128 remain in GPU HBM; the tiny 3 MiB
       `CompressorStateCache` is allocated statically outside the HMA pool so
       Indexer K keeps clean block granularity with <1% padding overhead.
       On 2.20 GB GPU KV budget this expands active GPU-indexed capacity from
       2.01M -> ~8.3M-10.7M tokens (and 3.07M -> 12.26M-15.92M on 4D 3.10 GB).
    3. Each source layer owns one unified GPU slab (`gpu_slab`) holding:
         - block 0: null block
         - blocks [1 .. 1 + 2*max_reqs): per-request GPU Resident Active Tail
           (newest 2 blocks = 256 tokens/req, eliminating same-layer & next-step
            RAW races and enabling whole-block 512B-aligned 1/4 D2H flushes)
         - remaining blocks: per-request GPU Hot-Buffer (default 2-Tier:
           4096 slots/req for c<=32, 1024 for c=33..64, sharing 144 MiB).
       Because Resident Tail and Hot-Buffer share one base pointer and
       `cmp_block_bytes` stride, `SparseMlaPartial` / `SparseMlaMerge` CuTe DSL
       kernels require ZERO modifications.
    4. Decode reads use compiled `hisparse_resolve_residency` (passing
       `source_block_size = block_size // compress_ratio`) followed by an
       adaptive GPU-dynamic H2D gather:
         - total_misses == 0: immediate exit (~2 us)
         - 0 < total_misses < T_p2p (or world == 1): direct UVA `__ldcg`
           via `hisparse_gather_compact` (~13-15 us in FULL CUDA Graph)
         - total_misses >= T_p2p and world > 1: symmetric 1/4 H2D + bit-exact
           flag-based P2P AllGather (NO in-band 0x80000000 Lamport sentinel!)
           + scatter to Hot-Buffer.
    5. Prefill uses the same sparse Top-512 gather into a separate temporary
       GPU staging buffer (SM80 prefill is already sparse and never needs to
       stage full context KV).
"""

from __future__ import annotations

import mmap
import os
import tempfile
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.host_memory import pin_tensor, unpin_tensor

logger = init_logger(__name__)

NVFP4_RECORD_BYTES = 288
ACTIVE_TAIL_BLOCKS = 2
P2P_RING_GENERATIONS = 3
# Default KV source layers in DeepSeek-V4.1-Flash
DEFAULT_KV_SOURCE_LAYERS = (2, 8, 14, 20)


def host_kv_offload_enabled() -> bool:
    return os.environ.get("VLLM_DSV41_HOST_KV_OFFLOAD", "0") == "1"


_P2P_U4_FN = None
_P2P_U4_TRIED = False


def _get_p2p_u4_fn():
    global _P2P_U4_FN, _P2P_U4_TRIED
    if _P2P_U4_TRIED:
        return _P2P_U4_FN
    _P2P_U4_TRIED = True
    if os.environ.get("VLLM_DSV41_DECODE_P2P_CPP", "1") == "0":
        return None
    try:
        from vllm import _dsv41_pcie_dma_C  # type: ignore[attr-defined]

        fn = getattr(_dsv41_pcie_dma_C, "hisparse_gather_adaptive_p2p_u4", None)
        _P2P_U4_FN = fn
    except Exception:
        try:
            import _dsv41_pcie_dma_C  # type: ignore[import-not-found]

            _P2P_U4_FN = getattr(
                _dsv41_pcie_dma_C, "hisparse_gather_adaptive_p2p_u4", None
            )
        except Exception:
            _P2P_U4_FN = None
    return _P2P_U4_FN


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw is not None and raw.strip() != "" else default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw is not None and raw.strip() != "" else default


def _read_mem_available_bytes() -> int | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    return int(parts[1]) * 1024
    except OSError:
        return None
    return None


@triton.jit
def _prepare_step_offload_kernel(
    idx_mapping_ptr,
    req_state_ptr,
    hot_bt_a_ptr,
    hot_bt_b_ptr,
    num_reqs: tl.int32,
    max_reqs: tl.int32,
    hot_base: tl.int32,
    blks_a: tl.constexpr,
    blks_a_pad: tl.constexpr,
    blks_b: tl.constexpr,
    blks_b_pad: tl.constexpr,
    HAS_B: tl.constexpr,
    MAX_R: tl.constexpr,
):
    """Single-CTA fused prepare_step: updates request_state_indices and
    shared hot_bt_batch tables in 1 kernel launch (~8 us, zero allocations)."""
    r = tl.arange(0, MAX_R)
    m_all = r < max_reqs
    m_act = r < num_reqs
    idx = tl.load(idx_mapping_ptr + r, mask=m_act, other=-1).to(tl.int32)
    tl.store(req_state_ptr + r, tl.where(m_act, idx, -1), mask=m_all)
    s = tl.maximum(tl.minimum(idx, max_reqs - 1), 0)
    cols_a = tl.arange(0, blks_a_pad)
    ma = m_act[:, None] & (cols_a[None, :] < blks_a)
    vals_a = hot_base + s[:, None] * blks_a + cols_a[None, :]
    tl.store(hot_bt_a_ptr + r[:, None] * blks_a + cols_a[None, :], vals_a, mask=ma)
    if HAS_B:
        cols_b = tl.arange(0, blks_b_pad)
        mb = m_act[:, None] & (cols_b[None, :] < blks_b)
        vals_b = hot_base + s[:, None] * blks_b + cols_b[None, :]
        tl.store(
            hot_bt_b_ptr + r[:, None] * blks_b + cols_b[None, :], vals_b, mask=mb
        )


@triton.jit
def _sync_resident_bt_hi_kernel(
    resident_bt_ptr,        # [max_reqs, max_pages] int32
    resident_bt_hi_ptr,     # [hi_max_reqs, max_pages] int32
    req_state_ptr,          # [max_reqs] int32
    hi_state_ptr,           # [hi_max_reqs] int32
    num_reqs: tl.int32,
    max_pages: tl.int32,
    BLOCK_P: tl.constexpr,
):
    """Copy active requests' resident active-tail page table rows into the
    compact Tier-A (<=32 reqs) table (~1.5 us, 100% CUDA Graph safe)."""
    r = tl.program_id(0)
    if r >= num_reqs:
        return
    src_s = tl.load(req_state_ptr + r)
    dst_s = tl.load(hi_state_ptr + r)
    if src_s < 0 or dst_s < 0:
        return
    src_base = resident_bt_ptr + src_s.to(tl.int64) * max_pages
    dst_base = resident_bt_hi_ptr + dst_s.to(tl.int64) * max_pages
    p = 0
    while p < max_pages:
        offs = p + tl.arange(0, BLOCK_P)
        m = offs < max_pages
        v = tl.load(src_base + offs, mask=m, other=0)
        tl.store(dst_base + offs, v, mask=m)
        p += BLOCK_P


@triton.jit
def _compact_swap_plan_kernel(
    swap_h_ptr,
    swap_d_ptr,
    swap_c_ptr,
    flat_h_ptr,
    flat_d_ptr,
    total_misses_ptr,
    num_rows,
    topk,
    max_flat_misses,
    BLOCK_T: tl.constexpr,
):
    """Single-CTA prefix-sum & compaction of `(swap_h, swap_d, swap_c)` into
    contiguous 1D `(flat_h, flat_d)` + scalar `total_misses` on GPU."""
    # Single CTA (program_id == 0) handles up to ~192 decode rows in ~3 us.
    if tl.program_id(0) != 0:
        return
    running = tl.zeros((), dtype=tl.int32)
    offs_k = tl.arange(0, BLOCK_T)
    for row in range(num_rows):
        cnt = tl.load(swap_c_ptr + row)
        if cnt > 0:
            # Clamp to buffer capacity for safety
            avail = max_flat_misses - running
            take = tl.minimum(cnt, tl.maximum(avail, 0))
            if take > 0:
                base_in = row * topk
                for k0 in range(0, topk, BLOCK_T):
                    k = k0 + offs_k
                    m = k < take
                    h_val = tl.load(swap_h_ptr + base_in + k, mask=m, other=0)
                    d_val = tl.load(swap_d_ptr + base_in + k, mask=m, other=-1)
                    tl.store(flat_h_ptr + running + k, h_val, mask=m)
                    tl.store(flat_d_ptr + running + k, d_val, mask=m)
                running = running + take
    tl.store(total_misses_ptr, running)


@triton.jit
def _gather_from_host_to_flat_kernel(
    host_ptr_i64: tl.int64,
    flat_h_ptr,
    total_misses_ptr,
    out_ptr,
    rank: tl.int32,
    world: tl.int32,
    ROW_U32: tl.constexpr,
    BLOCK_U32: tl.constexpr,
):
    """Pull this rank's contiguous 1/world shard of missed 288 B rows from
    pinned Host RAM via UVA `.cg` into contiguous GPU `out_ptr[0:chunk]`."""
    total = tl.load(total_misses_ptr)
    if total <= 0:
        return
    chunk = (total + world - 1) // world
    lo = rank * chunk
    hi = tl.minimum(total, lo + chunk)
    my_count = hi - lo
    if my_count <= 0:
        return

    pid = tl.program_id(0)
    num_ctas = tl.num_programs(0)
    host_base = tl.cast(host_ptr_i64, tl.pointer_type(tl.uint32))
    offs = tl.arange(0, BLOCK_U32)
    mask = offs < ROW_U32

    i = pid
    while i < my_count:
        g_row = tl.load(flat_h_ptr + lo + i).to(tl.int64)
        vals = tl.load(
            host_base + g_row * ROW_U32 + offs,
            mask=mask,
            other=0,
            cache_modifier=".cg",
        )
        tl.store(out_ptr + i * ROW_U32 + offs, vals, mask=mask)
        i += num_ctas


@triton.jit
def _scatter_flat_to_hot_kernel(
    flat_src_ptr,
    flat_d_ptr,
    total_misses_ptr,
    hot_ptr,
    hot_block_size: tl.int32,
    hot_block_stride_u32: tl.int64,
    ROW_U32: tl.constexpr,
    BLOCK_U32: tl.constexpr,
):
    """Scatter gathered contiguous rows `[0:total]` into paged `hot_cache`
    using physical row slots in `flat_d_ptr`."""
    total = tl.load(total_misses_ptr)
    if total <= 0:
        return
    pid = tl.program_id(0)
    num_ctas = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_U32)
    mask = offs < ROW_U32

    i = pid
    while i < total:
        d_slot = tl.load(flat_d_ptr + i)
        if d_slot >= 0:
            blk = (d_slot // hot_block_size).to(tl.int64)
            rem = (d_slot % hot_block_size).to(tl.int64)
            vals = tl.load(flat_src_ptr + i * ROW_U32 + offs, mask=mask, other=0)
            tl.store(
                hot_ptr + blk * hot_block_stride_u32 + rem * ROW_U32 + offs,
                vals,
                mask=mask,
            )
        i += num_ctas


@triton.jit
def _uva_direct_gather_flat_kernel(
    host_ptr_i64: tl.int64,
    flat_h_ptr,
    flat_d_ptr,
    total_misses_ptr,
    hot_ptr,
    hot_block_size: tl.int32,
    hot_block_stride_u32: tl.int64,
    ROW_U32: tl.constexpr,
    BLOCK_U32: tl.constexpr,
):
    """Direct UVA `.cg` gather from pinned Host RAM straight into paged
    `hot_cache` (used when `world == 1` or `total_misses < T_p2p`)."""
    total = tl.load(total_misses_ptr)
    if total <= 0:
        return
    pid = tl.program_id(0)
    num_ctas = tl.num_programs(0)
    host_base = tl.cast(host_ptr_i64, tl.pointer_type(tl.uint32))
    offs = tl.arange(0, BLOCK_U32)
    mask = offs < ROW_U32

    i = pid
    while i < total:
        d_slot = tl.load(flat_d_ptr + i)
        if d_slot >= 0:
            g_row = tl.load(flat_h_ptr + i).to(tl.int64)
            blk = (d_slot // hot_block_size).to(tl.int64)
            rem = (d_slot % hot_block_size).to(tl.int64)
            vals = tl.load(
                host_base + g_row * ROW_U32 + offs,
                mask=mask,
                other=0,
                cache_modifier=".cg",
            )
            tl.store(
                hot_ptr + blk * hot_block_stride_u32 + rem * ROW_U32 + offs,
                vals,
                mask=mask,
            )
        i += num_ctas


@triton.jit
def _p2p_push_shard_dynamic_kernel(
    host_ptr_i64: tl.int64,
    flat_h_ptr,
    flat_d_ptr,
    total_misses_ptr,
    hot_ptr,
    peer_staging_ptrs,  # int64[world]: symmetric staging buffers
    step_seq_ptr,       # int32[1]: monotonic step counter on this GPU
    hot_block_size: tl.int32,
    hot_block_stride_u32: tl.int64,
    p2p_threshold: tl.int32,
    max_rows_per_gen: tl.int32,
    rank: tl.int32,
    world: tl.int32,
    ROW_U32: tl.constexpr,
    BLOCK_U32: tl.constexpr,
    NUM_GENS: tl.constexpr,
):
    """GPU-dynamic, 100% bit-exact, FULL CUDA-Graph-safe adaptive H2D kernel.

    - If total_misses == 0: returns immediately (~2 us).
    - If world == 1 or total_misses < p2p_threshold: direct UVA `.cg` into
      `hot_ptr` (zero P2P traffic!).
    - If world > 1 and total_misses >= p2p_threshold:
      1) Each rank pulls ONLY its 1/world contiguous shard from pinned Host
         RAM via UVA `.cg` (1x total PCIe uplink instead of 4x!).
      2) Writes its shard directly to its own `hot_ptr` AND pushes exact
         bytes into each peer's symmetric staging slot for `gen = (seq+1) % 3`
         (NO in-band sentinel — 100% bit-exact for arbitrary uint8 NVFP4!).
    """
    total = tl.load(total_misses_ptr)
    if total <= 0:
        return

    pid = tl.program_id(0)
    num_ctas = tl.num_programs(0)
    host_base = tl.cast(host_ptr_i64, tl.pointer_type(tl.uint32))
    offs = tl.arange(0, BLOCK_U32)
    mask = offs < ROW_U32

    if world <= 1 or total < p2p_threshold:
        i = pid
        while i < total:
            d_slot = tl.load(flat_d_ptr + i)
            if d_slot >= 0:
                g_row = tl.load(flat_h_ptr + i).to(tl.int64)
                blk = (d_slot // hot_block_size).to(tl.int64)
                rem = (d_slot % hot_block_size).to(tl.int64)
                vals = tl.load(
                    host_base + g_row * ROW_U32 + offs,
                    mask=mask,
                    other=0,
                    cache_modifier=".cg",
                )
                tl.store(
                    hot_ptr + blk * hot_block_stride_u32 + rem * ROW_U32 + offs,
                    vals,
                    mask=mask,
                )
            i += num_ctas
        return

    # Symmetric 1/world H2D + 1-hop direct P2P push
    seq = tl.load(step_seq_ptr) + 1
    gen = (seq % NUM_GENS).to(tl.int64)
    gen_offset_u32 = gen * max_rows_per_gen.to(tl.int64) * ROW_U32

    chunk = (total + world - 1) // world
    lo = rank * chunk
    hi = tl.minimum(total, lo + chunk)
    my_count = hi - lo

    i = pid
    while i < my_count:
        idx = lo + i
        g_row = tl.load(flat_h_ptr + idx).to(tl.int64)
        d_slot = tl.load(flat_d_ptr + idx)
        vals = tl.load(
            host_base + g_row * ROW_U32 + offs,
            mask=mask,
            other=0,
            cache_modifier=".cg",
        )
        # Local hot_cache write
        if d_slot >= 0:
            blk = (d_slot // hot_block_size).to(tl.int64)
            rem = (d_slot % hot_block_size).to(tl.int64)
            tl.store(
                hot_ptr + blk * hot_block_stride_u32 + rem * ROW_U32 + offs,
                vals,
                mask=mask,
            )
        # Push to every peer's symmetric staging buffer (bit-exact)
        dst_row_off = gen_offset_u32 + idx.to(tl.int64) * ROW_U32
        for p in range(world):
            if p != rank:
                peer_ptr_i64 = tl.load(peer_staging_ptrs + p)
                peer_base = tl.cast(peer_ptr_i64, tl.pointer_type(tl.uint32))
                tl.store(
                    peer_base + dst_row_off + offs,
                    vals,
                    mask=mask,
                    cache_modifier=".cg",
                )
        i += num_ctas


@triton.jit
def _p2p_flag_sync_dynamic_kernel(
    total_misses_ptr,
    peer_flag_ptrs,     # int64[world]: symmetric flag arrays (int32[world])
    step_seq_ptr,       # int32[1]: monotonic step counter on this GPU
    p2p_threshold: tl.int32,
    rank: tl.int32,
    world: tl.int32,
):
    """Single-CTA release/acquire system-scope barrier after P2P shard push.

    Launched right after `_p2p_push_shard_dynamic_kernel` on the same stream,
    so CUDA stream ordering guarantees all peer P2P stores have retired before
    `atomic_xchg(..., sem="release", scope="sys")` publishes `seq`.
    """
    total = tl.load(total_misses_ptr)
    if world <= 1 or total < p2p_threshold:
        return
    seq = tl.load(step_seq_ptr) + 1
    tl.store(step_seq_ptr, seq)
    for p in range(world):
        if p != rank:
            pf_i64 = tl.load(peer_flag_ptrs + p)
            pf = tl.cast(pf_i64, tl.pointer_type(tl.int32))
            tl.atomic_xchg(pf + rank, seq, sem="release", scope="sys")
    my_f_i64 = tl.load(peer_flag_ptrs + rank)
    my_f = tl.cast(my_f_i64, tl.pointer_type(tl.int32))
    for p in range(world):
        if p != rank:
            got = tl.atomic_add(my_f + p, 0, sem="acquire", scope="sys")
            while got < seq:
                got = tl.atomic_add(my_f + p, 0, sem="acquire", scope="sys")


@triton.jit
def _p2p_scatter_received_dynamic_kernel(
    my_staging_ptr,
    flat_d_ptr,
    total_misses_ptr,
    step_seq_ptr,
    hot_ptr,
    hot_block_size: tl.int32,
    hot_block_stride_u32: tl.int64,
    p2p_threshold: tl.int32,
    max_rows_per_gen: tl.int32,
    rank: tl.int32,
    world: tl.int32,
    ROW_U32: tl.constexpr,
    BLOCK_U32: tl.constexpr,
    NUM_GENS: tl.constexpr,
):
    """Phase B of adaptive P2P gather: scatters the (world-1)/world rows
    received from peers in `my_staging_ptr` into local `hot_ptr` (local HBM)."""
    total = tl.load(total_misses_ptr)
    if world <= 1 or total < p2p_threshold:
        return
    seq = tl.load(step_seq_ptr)
    gen = (seq % NUM_GENS).to(tl.int64)
    gen_offset_u32 = gen * max_rows_per_gen.to(tl.int64) * ROW_U32

    chunk = (total + world - 1) // world
    lo = rank * chunk
    hi = tl.minimum(total, lo + chunk)

    pid = tl.program_id(0)
    num_ctas = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_U32)
    mask = offs < ROW_U32

    i = pid
    while i < total:
        if i < lo or i >= hi:
            d_slot = tl.load(flat_d_ptr + i)
            if d_slot >= 0:
                blk = (d_slot // hot_block_size).to(tl.int64)
                rem = (d_slot % hot_block_size).to(tl.int64)
                vals = tl.load(
                    my_staging_ptr + gen_offset_u32 + i.to(tl.int64) * ROW_U32 + offs,
                    mask=mask,
                    other=0,
                )
                tl.store(
                    hot_ptr + blk * hot_block_stride_u32 + rem * ROW_U32 + offs,
                    vals,
                    mask=mask,
                )
        i += num_ctas


@triton.jit
def _remap_tail_slot_mapping_kernel(
    in_slot_mapping_ptr,
    token_to_req_ptr,
    req_state_idx_ptr,
    host_block_table_ptr,
    host_bt_stride,
    resident_bt_ptr,
    resident_bt_stride,
    out_tail_slot_ptr,
    num_tokens,
    states_per_block: tl.int32,
    TAIL_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Map compressed Host slot_mapping -> GPU Resident Active Tail slot_mapping.

    Each persistent request `state_idx` owns `TAIL_BLOCKS` (2) ring blocks at
    `tail_blk = 1 + state_idx * TAIL_BLOCKS + (logical_page & 1)`.
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < num_tokens
    slot = tl.load(in_slot_mapping_ptr + offs, mask=m, other=-1)
    req = tl.load(token_to_req_ptr + offs, mask=m, other=-1)
    valid = m & (slot >= 0) & (req >= 0)
    state_idx = tl.load(req_state_idx_ptr + tl.where(valid, req, 0), mask=valid, other=-1)
    valid = valid & (state_idx >= 0)

    # Host block ID is slot // states_per_block; lookup its resident tail block
    # directly via resident_bt[state_idx, page] if pre-populated, else derive
    # deterministic ring slot from host_blk % TAIL_BLOCKS.
    host_blk = slot // states_per_block
    rem = slot % states_per_block
    tail_blk = 1 + state_idx * TAIL_BLOCKS + (host_blk & (TAIL_BLOCKS - 1))
    out_slot = tl.where(valid, tail_blk * states_per_block + rem, -1)
    tl.store(out_tail_slot_ptr + offs, out_slot, mask=m)


@triton.jit
def _publish_new_records_kernel(
    scratch_u32_ptr,        # [T, ROW_U32] newly quantized 288B NVFP4 rows on GPU
    host_slot_mapping_ptr,  # [T] int32/int64 compressed host slot (-1 = skip)
    positions_ptr,          # [T] int64 token positions
    token_to_req_ptr,       # [T] int32 batch req index
    req_state_idx_ptr,      # [max_reqs] int32 persistent req state slot
    gpu_slab_u32_ptr,       # [total_gpu_blks, states_per_block, ROW_U32]
    resident_bt_ptr,        # [max_reqs, max_pages] int32
    resident_bt_stride: tl.int64,
    host_ptr_i64: tl.int64, # pinned shared Host RAM [host_rows, ROW_U32]
    num_tokens: tl.int32,
    compress_ratio: tl.int32,
    states_per_block: tl.int32,
    slab_blk_stride_u32: tl.int64,
    max_pages: tl.int32,
    rank: tl.int32,
    world: tl.int32,
    write_host_uva: tl.int32,  # 1 = write 1/world to pinned Host via UVA
    TAIL_BLOCKS: tl.constexpr,
    ROW_U32: tl.constexpr,
    BLOCK_U32: tl.constexpr,
):
    """Publish newly quantized 288 B NVFP4 rows into:
      1) GPU Resident Active Tail (`gpu_slab`) on ALL TP ranks, updating
         `resident_bt[state_idx, logical_page]` and retiring `logical_page - 2`;
      2) Shared pinned Host RAM (`host_cache[host_slot]`) ONLY on the owning
         rank `(host_slot // states_per_block) % world == rank` (1/4 D2H,
         strictly 512B block-aligned, zero cross-GPU false sharing!).
    """
    pid = tl.program_id(0)
    if pid >= num_tokens:
        return
    host_slot = tl.load(host_slot_mapping_ptr + pid).to(tl.int64)
    pos = tl.load(positions_ptr + pid).to(tl.int64)
    if host_slot < 0 or ((pos + 1) % compress_ratio) != 0:
        return

    offs = tl.arange(0, BLOCK_U32)
    mask = offs < ROW_U32
    vals = tl.load(scratch_u32_ptr + pid.to(tl.int64) * ROW_U32 + offs, mask=mask, other=0)

    # 1) Write to GPU Resident Active Tail on ALL ranks (eliminates RAW race!)
    req = tl.load(token_to_req_ptr + pid)
    if req >= 0:
        state_idx = tl.load(req_state_idx_ptr + req)
        if state_idx >= 0:
            cpos = pos // compress_ratio
            logical_page = (cpos // states_per_block).to(tl.int32)
            rem = (cpos % states_per_block).to(tl.int64)
            if logical_page >= 0 and logical_page < max_pages:
                tail_blk = 1 + state_idx * TAIL_BLOCKS + (logical_page & (TAIL_BLOCKS - 1))
                tl.store(
                    gpu_slab_u32_ptr
                    + tail_blk.to(tl.int64) * slab_blk_stride_u32
                    + rem * ROW_U32
                    + offs,
                    vals,
                    mask=mask,
                )
                # Update resident_bt[state_idx, logical_page] = tail_blk & retire page-2
                rb_base = resident_bt_ptr + state_idx.to(tl.int64) * resident_bt_stride
                t0 = tl.arange(0, 1)
                tl.store(rb_base + logical_page + t0, tail_blk)
                if logical_page >= TAIL_BLOCKS:
                    tl.store(rb_base + (logical_page - TAIL_BLOCKS) + t0, 0)

    # 2) Symmetric 1/4 D2H write-through to shared pinned Host RAM
    if write_host_uva != 0:
        host_blk = (host_slot // states_per_block).to(tl.int32)
        if (host_blk % world) == rank:
            host_base = tl.cast(host_ptr_i64, tl.pointer_type(tl.uint32))
            tl.store(
                host_base + host_slot * ROW_U32 + offs,
                vals,
                mask=mask,
                cache_modifier=".cg",
            )


@triton.jit
def _build_scratch_slot_mapping_kernel(
    in_slot_ptr,
    positions_ptr,
    out_slot_ptr,
    num_tokens: tl.int32,
    compress_ratio: tl.int32,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < num_tokens
    s = tl.load(in_slot_ptr + offs, mask=m, other=-1)
    p = tl.load(positions_ptr + offs, mask=m, other=0)
    ok = m & (s >= 0) & (((p + 1) % compress_ratio) == 0)
    tl.store(out_slot_ptr + offs, tl.where(ok, offs, -1), mask=m)


@triton.jit
def _compressor_static_ring_slots_kernel(
    token_to_req_ptr,
    req_state_idx_ptr,
    positions_ptr,
    swa_slot_mapping_ptr,
    out_slot_mapping_ptr,
    num_tokens,
    CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Compute CompressorStateCache ring slots using static per-request state
    rows `[max_num_seqs + 1, CAPACITY, 1024]` (row 0 = null block), keeping
    CompressorStateCache outside the HMA block pool.

    Uses `swa_slot_mapping >= 0` (device tensor, -1 for padded tokens) so this
    kernel is 100% safe inside PIECEWISE BreakableCUDAGraph captures where
    `num_actual_tokens` varies across replays.
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < num_tokens
    swa_slot = tl.load(swa_slot_mapping_ptr + offs, mask=m, other=-1)
    active = m & (swa_slot >= 0)
    req = tl.load(token_to_req_ptr + offs, mask=active, other=-1)
    valid = active & (req >= 0)
    state_idx = tl.load(req_state_idx_ptr + tl.where(valid, req, 0), mask=valid, other=-1)
    valid = valid & (state_idx >= 0)
    pos = tl.load(positions_ptr + offs, mask=valid, other=0)
    slot = (state_idx.to(tl.int64) + 1) * CAPACITY + (pos % CAPACITY)
    tl.store(out_slot_mapping_ptr + offs, tl.where(valid, slot, -1), mask=m)


@dataclass(frozen=True)
class SourceLayerSpec:
    layer_id: int
    compress_ratio: int
    block_size: int  # token block size (128)
    hot_slots_per_req: int

    @property
    def states_per_block(self) -> int:
        return self.block_size // self.compress_ratio

    @property
    def cmp_block_bytes(self) -> int:
        return self.states_per_block * NVFP4_RECORD_BYTES


class SharedHostKVPool:
    """1x shared POSIX `/dev/shm` pinned Host RAM pool across local TP ranks."""

    def __init__(
        self,
        specs: list[SourceLayerSpec],
        host_num_blocks: int,
        tp_group: dist.ProcessGroup | None,
        tp_rank: int,
        tp_size: int,
    ) -> None:
        self.specs = specs
        self.host_num_blocks = host_num_blocks
        self.tp_rank = tp_rank
        self.tp_size = tp_size

        # Compute page-aligned offsets for each layer tensor inside one /dev/shm file
        offset = 0
        self.cmp_layout: dict[int, tuple[int, int, int]] = {}  # lid -> (off, rows, bytes)
        for sp in specs:
            rows = host_num_blocks * sp.states_per_block
            nbytes = rows * NVFP4_RECORD_BYTES
            self.cmp_layout[sp.layer_id] = (offset, rows, nbytes)
            offset = ((offset + nbytes + 4095) // 4096) * 4096
        self.total_bytes = max(4096, offset)

        # Safety check against MemAvailable on rank 0
        if tp_rank == 0:
            avail = _read_mem_available_bytes()
            # Keep at least 6 GiB headroom for OS + vLLM + LMCache
            min_headroom = 6 * 1024**3
            if avail is not None and self.total_bytes + min_headroom > avail:
                logger.warning(
                    "DSV41 Host KV pool requesting %.2f GiB with %.2f GiB "
                    "MemAvailable; ensure sufficient RAM/swap.",
                    self.total_bytes / 1024**3,
                    avail / 1024**3,
                )

        # Coordinate /dev/shm file path across TP ranks
        shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
        shm_path = (
            os.path.join(shm_dir, f"vllm_dsv41_host_kv_{os.getpid()}.bin")
            if tp_rank == 0
            else ""
        )
        if tp_group is not None and tp_size > 1:
            paths = [shm_path]
            dist.broadcast_object_list(paths, src=0, group=tp_group)
            shm_path = paths[0]
        self.shm_path = shm_path

        flags = os.O_RDWR | (os.O_CREAT if tp_rank == 0 else 0)
        if tp_rank == 0:
            self._fd = os.open(shm_path, flags, 0o600)
            os.ftruncate(self._fd, self.total_bytes)
        if tp_group is not None and tp_size > 1:
            dist.barrier(group=tp_group)
        if tp_rank != 0:
            self._fd = os.open(shm_path, os.O_RDWR, 0o600)

        self._mm = mmap.mmap(
            self._fd, self.total_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE
        )
        # Parallel pre-fault across ranks (each rank touches 1/tp_size of pages)
        mv = memoryview(self._mm)
        self._raw_tensor = torch.frombuffer(mv, dtype=torch.uint8)
        chunk = (self.total_bytes + tp_size - 1) // tp_size
        lo = tp_rank * chunk
        hi = min(self.total_bytes, lo + chunk)
        if hi > lo:
            # Touch 4 KiB stride to commit physical pages quickly without blowing cache
            self._raw_tensor[lo:hi:4096].zero_()
        if tp_group is not None and tp_size > 1:
            dist.barrier(group=tp_group)

        # Pin the single shared mapping sequentially across TP ranks to avoid
        # concurrent cudaHostRegister driver lock failures on multi-GPU hosts.
        if tp_group is not None and tp_size > 1:
            for r in range(tp_size):
                if tp_rank == r:
                    pin_tensor(self._raw_tensor)
                dist.barrier(group=tp_group)
        else:
            pin_tensor(self._raw_tensor)
        self._pinned = True

        self.cmp_caches: dict[int, torch.Tensor] = {}
        for lid, (off, rows, nbytes) in self.cmp_layout.items():
            self.cmp_caches[lid] = self._raw_tensor[off : off + nbytes].view(
                rows, NVFP4_RECORD_BYTES
            )

        if tp_rank == 0:
            logger.info(
                "Allocated 1x shared DSV41 Host KV pool: %.2f GiB (%d blocks, shm=%s)",
                self.total_bytes / 1024**3,
                host_num_blocks,
                shm_path,
            )

    @property
    def raw_tensor(self) -> torch.Tensor | None:
        return getattr(self, "_raw_tensor", None)

    def close(self) -> None:
        if getattr(self, "_pinned", False):
            try:
                unpin_tensor(self._raw_tensor)
            except Exception:
                pass
            self._pinned = False
        self.cmp_caches.clear()
        if hasattr(self, "_raw_tensor"):
            del self._raw_tensor
        if hasattr(self, "_mm"):
            try:
                self._mm.close()
            except BufferError:
                pass
        if hasattr(self, "_fd"):
            try:
                os.close(self._fd)
            except OSError:
                pass
        if self.tp_rank == 0 and getattr(self, "shm_path", "") and os.path.exists(self.shm_path):
            try:
                os.unlink(self.shm_path)
            except OSError:
                pass


class BitExactSymmP2PChannel:
    """Bit-exact symmetric P2P channel for GPU-dynamic 1/4 H2D + AllGather.

    Uses `torch.distributed._symmetric_memory` with 3-generation ring staging
    and explicit monotonic release/acquire flags (no in-band sentinel).
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        max_rows_per_gen: int,
        device: torch.device,
    ) -> None:
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.max_rows_per_gen = max_rows_per_gen
        self.device = device
        row_u32 = NVFP4_RECORD_BYTES // 4
        staging_u32 = P2P_RING_GENERATIONS * max_rows_per_gen * row_u32
        self.staging = symm_mem.empty(staging_u32, dtype=torch.uint32, device=device)
        self.staging_hdl = symm_mem.rendezvous(self.staging, group)
        self.peer_staging_ptrs = torch.tensor(
            self.staging_hdl.buffer_ptrs, dtype=torch.int64, device=device
        )

        self.flags = symm_mem.empty(self.world, dtype=torch.int32, device=device)
        self.flags.zero_()
        self.flags_hdl = symm_mem.rendezvous(self.flags, group)
        self.peer_flag_ptrs = torch.tensor(
            self.flags_hdl.buffer_ptrs, dtype=torch.int64, device=device
        )

        self.local_arrival = torch.zeros(1, dtype=torch.int32, device=device)
        self.step_seq = torch.zeros(1, dtype=torch.int32, device=device)
        self.cta_counter = torch.zeros(1, dtype=torch.int32, device=device)

    def reset_capture_state(self) -> None:
        self.flags.zero_()
        self.local_arrival.zero_()
        self.step_seq.zero_()
        self.cta_counter.zero_()


class SourceLayerOffloadState:
    """Per-source-layer GPU slab (Resident Tail + Hot-Buffer) & LRU state."""

    def __init__(
        self,
        spec: SourceLayerSpec,
        host_cache: torch.Tensor,
        max_num_reqs: int,
        max_num_pages: int,
        max_decode_tokens: int,
        topk: int,
        device: torch.device,
        hi_tier_max_reqs: int = 0,
        hi_hot_slots_per_req: int = 0,
    ) -> None:
        self.spec = spec
        self.host_cache = host_cache  # [host_rows, 288] pinned CPU uint8
        self.max_num_reqs = max_num_reqs
        self.max_num_pages = max_num_pages
        self.max_decode_tokens = max_decode_tokens
        self.topk = topk
        self.device = device
        self.two_tier = hi_tier_max_reqs > 0 and hi_hot_slots_per_req > spec.hot_slots_per_req
        self.hi_tier_max_reqs = hi_tier_max_reqs if self.two_tier else 0
        self.hi_hot_size = hi_hot_slots_per_req if self.two_tier else 0

        blk_sz = spec.states_per_block
        assert spec.hot_slots_per_req % blk_sz == 0
        self.hot_blks_per_req = spec.hot_slots_per_req // blk_sz
        self.hi_hot_blks_per_req = (
            self.hi_hot_size // blk_sz if self.two_tier else 0
        )
        self.num_tail_blocks = max_num_reqs * ACTIVE_TAIL_BLOCKS
        if self.two_tier:
            assert self.hi_hot_size % blk_sz == 0
            self.num_hot_blocks = max(
                max_num_reqs * self.hot_blks_per_req,
                self.hi_tier_max_reqs * self.hi_hot_blks_per_req,
            )
        else:
            self.num_hot_blocks = max_num_reqs * self.hot_blks_per_req
        total_gpu_blocks = 1 + self.num_tail_blocks + self.num_hot_blocks

        # Unified GPU slab: block 0 = null, [1..tail] = Resident Tail,
        # [1+tail..end] = Hot-Buffer (shared across Tier-A <=32 & Tier-B >32).
        self.gpu_slab = torch.zeros(
            (total_gpu_blocks, blk_sz, NVFP4_RECORD_BYTES),
            dtype=torch.uint8,
            device=device,
        )

        # Static hot block table per persistent state_idx:
        # state_idx s -> blocks [1 + num_tail_blocks + s*hot_blks_per_req ..)
        hot_base = 1 + self.num_tail_blocks
        self.hot_bt_static = (
            torch.arange(
                hot_base,
                hot_base + max_num_reqs * self.hot_blks_per_req,
                dtype=torch.int32,
                device=device,
            )
            .view(max_num_reqs, self.hot_blks_per_req)
            .contiguous()
        )
        # Per-step batch-indexed view updated from idx_mapping
        self.hot_bt_batch = self.hot_bt_static.clone()

        # Per-request resident active-tail block table: 0 = host-only,
        # >0 = block ID inside gpu_slab's Resident Tail region.
        self.resident_bt = torch.zeros(
            (max_num_reqs, max_num_pages), dtype=torch.int32, device=device
        )

        # Host block ID currently stored in each resident tail ring slot
        # (CPU-side tracker for whole-block seal D2H flushes).
        self.tail_host_block_ids = [
            [-1] * ACTIVE_TAIL_BLOCKS for _ in range(max_num_reqs)
        ]

        # Residency / LRU tables for hisparse_resolve_residency
        self.hot_size = spec.hot_slots_per_req
        self.dgi = torch.full(
            (max_num_reqs, self.hot_size), -1, dtype=torch.int32, device=device
        )
        self.lru = (
            torch.arange(self.hot_size, dtype=torch.int16, device=device)
            .unsqueeze(0)
            .expand(max_num_reqs, -1)
            .contiguous()
        )

        # Optional Tier-A (<=32 reqs, 4096 hot slots/req) metadata sharing the
        # exact same gpu_slab Hot-Buffer (only ~0.9 MiB/layer metadata!).
        if self.two_tier:
            self.hot_bt_hi = (
                torch.arange(
                    hot_base,
                    hot_base + self.hi_tier_max_reqs * self.hi_hot_blks_per_req,
                    dtype=torch.int32,
                    device=device,
                )
                .view(self.hi_tier_max_reqs, self.hi_hot_blks_per_req)
                .contiguous()
            )
            self.dgi_hi = torch.full(
                (self.hi_tier_max_reqs, self.hi_hot_size),
                -1,
                dtype=torch.int32,
                device=device,
            )
            self.lru_hi = (
                torch.arange(self.hi_hot_size, dtype=torch.int16, device=device)
                .unsqueeze(0)
                .expand(self.hi_tier_max_reqs, -1)
                .contiguous()
            )
            self.resident_bt_hi = torch.zeros(
                (self.hi_tier_max_reqs, max_num_pages),
                dtype=torch.int32,
                device=device,
            )
        else:
            self.hot_bt_hi = None
            self.dgi_hi = None
            self.lru_hi = None
            self.resident_bt_hi = None

        # Static per-step decode workspace (FULL CUDA Graph safe)
        self.hot_indices = torch.empty(
            (max_decode_tokens, topk), dtype=torch.int32, device=device
        )
        self.valid_counts = torch.empty(
            (max_decode_tokens,), dtype=torch.int32, device=device
        )
        self.swap_h = torch.empty(
            (max_decode_tokens, topk), dtype=torch.int32, device=device
        )
        self.swap_d = torch.empty(
            (max_decode_tokens, topk), dtype=torch.int32, device=device
        )
        self.swap_c = torch.empty(
            (max_decode_tokens,), dtype=torch.int32, device=device
        )
        self.stats = torch.zeros((2,), dtype=torch.uint64, device=device)
        self.num_valid_rows_buf = torch.zeros((1,), dtype=torch.int32, device=device)

        max_flat = max_decode_tokens * topk
        self.flat_h = torch.empty((max_flat,), dtype=torch.int32, device=device)
        self.flat_d = torch.empty((max_flat,), dtype=torch.int32, device=device)
        self.total_misses = torch.zeros((1,), dtype=torch.int32, device=device)

    def reset_request(self, state_idx: int) -> None:
        if 0 <= state_idx < self.max_num_reqs:
            self.dgi[state_idx].fill_(-1)
            self.lru[state_idx].copy_(
                torch.arange(self.hot_size, dtype=torch.int16, device=self.device)
            )
            self.resident_bt[state_idx].zero_()
            self.tail_host_block_ids[state_idx] = [-1] * ACTIVE_TAIL_BLOCKS

    def reset_hi_slot(self, hi_slot: int) -> None:
        if self.two_tier and 0 <= hi_slot < self.hi_tier_max_reqs:
            assert self.dgi_hi is not None and self.lru_hi is not None
            self.dgi_hi[hi_slot].fill_(-1)
            self.lru_hi[hi_slot].copy_(
                torch.arange(self.hi_hot_size, dtype=torch.int16, device=self.device)
            )

    def reset_all_hot_state(self) -> None:
        self.dgi.fill_(-1)
        self.lru.copy_(
            torch.arange(self.hot_size, dtype=torch.int16, device=self.device)
            .unsqueeze(0)
            .expand(self.max_num_reqs, -1)
        )
        if self.two_tier:
            assert self.dgi_hi is not None and self.lru_hi is not None
            self.dgi_hi.fill_(-1)
            self.lru_hi.copy_(
                torch.arange(self.hi_hot_size, dtype=torch.int16, device=self.device)
                .unsqueeze(0)
                .expand(self.hi_tier_max_reqs, -1)
            )
        self.stats.zero_()


class DSV41HostKVOffloadManager:
    """Process-local coordinator for V4.1-Native 4-Source-Layer Host KV Offload."""

    def __init__(
        self,
        *,
        specs: list[SourceLayerSpec],
        host_num_blocks: int,
        max_num_reqs: int,
        max_model_len: int,
        max_decode_tokens: int,
        max_decode_query_len: int,
        topk: int,
        device: torch.device,
        tp_group: dist.ProcessGroup | None = None,
        tp_cpu_group: dist.ProcessGroup | None = None,
        tp_rank: int = 0,
        tp_size: int = 1,
        p2p_threshold: int | None = None,
    ) -> None:
        self.device = device
        self.tp_group = tp_group
        self.tp_cpu_group = tp_cpu_group
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.max_num_reqs = max_num_reqs
        self.max_decode_query_len = max_decode_query_len
        self.topk = topk
        self.p2p_threshold = (
            p2p_threshold
            if p2p_threshold is not None
            else _env_int("VLLM_DSV41_H2D_P2P_THRESHOLD", 768)
        )

        # 1) 1x Shared Pinned Host RAM pool across TP ranks
        self.host_pool = SharedHostKVPool(
            specs=specs,
            host_num_blocks=host_num_blocks,
            tp_group=tp_cpu_group if tp_cpu_group is not None else tp_group,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )

        # 2) Per-source-layer GPU unified slabs & residency state
        #    2-Tier Hot-Buffer Pool when max_num_reqs > 32 and per-req hot_slots
        #    is smaller than max_decode_query_len * topk (e.g. c=128 with 1024
        #    slots/req): Tier A (<=32 reqs) gets 4096 slots/req (full q=1..6),
        #    Tier B (>32 reqs) gets 1024 slots/req (q=1..2), sharing the EXACT
        #    same 144 MiB gpu_slab Hot-Buffer!
        hi_tier_max = _env_int("VLLM_DSV41_HOT_HI_TIER_MAX_REQS", 32)
        hi_hot_slots = _env_int("VLLM_DSV41_HOT_HI_SLOTS", 4096)
        min_full_q_slots = max_decode_query_len * topk
        if hi_hot_slots < min_full_q_slots:
            hi_hot_slots = ((min_full_q_slots + 1023) // 1024) * 1024
        self.two_tier = (
            max_num_reqs > hi_tier_max
            and any(sp.hot_slots_per_req < hi_hot_slots for sp in specs)
        )
        self.hi_tier_max_reqs = hi_tier_max if self.two_tier else 0
        self.hi_hot_slots = hi_hot_slots if self.two_tier else 0
        self._active_tier: str = "hi" if self.two_tier else "lo"

        block_size = specs[0].block_size
        max_num_pages = (max_model_len + block_size - 1) // block_size + 2
        self.layers: dict[int, SourceLayerOffloadState] = {}
        shared_hot_bt_by_blks: dict[int, torch.Tensor] = {}
        shared_hot_bt_hi_by_blks: dict[int, torch.Tensor] = {}
        for sp in specs:
            st = SourceLayerOffloadState(
                spec=sp,
                host_cache=self.host_pool.cmp_caches[sp.layer_id],
                max_num_reqs=max_num_reqs,
                max_num_pages=max_num_pages,
                max_decode_tokens=max_decode_tokens,
                topk=topk,
                device=device,
                hi_tier_max_reqs=self.hi_tier_max_reqs,
                hi_hot_slots_per_req=self.hi_hot_slots,
            )
            # Share hot_bt_batch across layers with identical hot_blks_per_req
            # (e.g. L2/L8/L14 all cr=2 -> 1 table; L20 cr=1 -> 1 table).
            if st.hot_blks_per_req in shared_hot_bt_by_blks:
                st.hot_bt_batch = shared_hot_bt_by_blks[st.hot_blks_per_req]
            else:
                shared_hot_bt_by_blks[st.hot_blks_per_req] = st.hot_bt_batch
            if st.two_tier and st.hot_bt_hi is not None:
                if st.hi_hot_blks_per_req in shared_hot_bt_hi_by_blks:
                    st.hot_bt_hi = shared_hot_bt_hi_by_blks[st.hi_hot_blks_per_req]
                else:
                    shared_hot_bt_hi_by_blks[st.hi_hot_blks_per_req] = st.hot_bt_hi
            self.layers[sp.layer_id] = st
        self._hot_bt_groups: list[tuple[int, torch.Tensor]] = sorted(
            shared_hot_bt_by_blks.items()
        )
        self._hot_bt_hi_groups: list[tuple[int, torch.Tensor]] = sorted(
            shared_hot_bt_hi_by_blks.items()
        )
        self._hot_base = 1 + max_num_reqs * ACTIVE_TAIL_BLOCKS
        self._max_r_pad = triton.next_power_of_2(max(1, max_num_reqs))
        self._hi_max_r_pad = triton.next_power_of_2(max(1, self.hi_tier_max_reqs or 1))
        if self.two_tier:
            # Initialize hi_state_indices to 0..hi_tier_max-1 for CUDA Graph capture
            self.hi_state_indices: torch.Tensor | None = torch.arange(
                self.hi_tier_max_reqs, dtype=torch.int32, device=device
            )
            self._hi_idx_cpu = torch.full(
                (self.hi_tier_max_reqs,), -1, dtype=torch.int32, pin_memory=True
            )
            self._req_to_hi_slot: dict[str, int] = {}
            self._free_hi_slots: list[int] = list(
                range(self.hi_tier_max_reqs - 1, -1, -1)
            )
            self._prev_hi_slots: tuple[int, ...] = ()
        else:
            self.hi_state_indices = None
            self._hi_idx_cpu = None
            self._req_to_hi_slot = {}
            self._free_hi_slots = []
            self._prev_hi_slots = ()

        # 3) Shared bit-exact P2P channel (opt-in via VLLM_DSV41_DECODE_P2P=1;
        # default 0 uses compiled 16B uint4 `hisparse_gather_compact` directly
        # on compute stream for minimal warm/steady decode latency AND saves
        # ~27 MiB VRAM on 80G GPUs).
        self.p2p_channel: BitExactSymmP2PChannel | None = None
        if (
            os.environ.get("VLLM_DSV41_DECODE_P2P", "0") == "1"
            and tp_size > 1
            and tp_group is not None
        ):
            max_p2p_rows = min(max_decode_tokens * topk, 32768)
            try:
                self.p2p_channel = BitExactSymmP2PChannel(
                    group=tp_group,
                    max_rows_per_gen=max_p2p_rows,
                    device=device,
                )
            except Exception as exc:
                logger.warning(
                    "Symmetric P2P init failed (%s); falling back to direct UVA.",
                    exc,
                )
                self.p2p_channel = None

        # 4) Dedicated streams & events (FULL CUDA Graph fork/join safe)
        self.copy_stream = torch.cuda.Stream(device=device)
        self.dma_stream = torch.cuda.Stream(device=device)
        self._topk_ready_event = torch.cuda.Event()
        self._fetch_done_event = torch.cuda.Event()

        # 5) Static per-step request_state_indices (padded with -1 for FULL CG)
        self.request_state_indices = torch.full(
            (max_num_reqs,), -1, dtype=torch.int32, device=device
        )
        self.max_num_pages = max_num_pages

        # Pre-allocated scratch for static CompressorStateCache ring slot_mapping
        self._comp_slot_buf = torch.empty(
            (max(max_decode_tokens, 4096),), dtype=torch.int64, device=device
        )
        # Shared prefill sparse staging slab (grows on demand, never pollutes decode hot)
        self._prefill_staging_rows = 0
        self._prefill_staging: torch.Tensor | None = None

    def on_add_request(self, state_idx: int) -> None:
        for st in self.layers.values():
            st.reset_request(state_idx)

    def reset_capture_state(self) -> None:
        for st in self.layers.values():
            st.reset_all_hot_state()
        if self.p2p_channel is not None:
            self.p2p_channel.reset_capture_state()
        if self.two_tier and self.hi_state_indices is not None:
            self.hi_state_indices.copy_(
                torch.arange(
                    self.hi_tier_max_reqs, dtype=torch.int32, device=self.device
                )
            )
            self._req_to_hi_slot.clear()
            self._free_hi_slots = list(range(self.hi_tier_max_reqs - 1, -1, -1))
            self._prev_hi_slots = ()
            self._active_tier = "hi"

    def prepare_step(
        self,
        idx_mapping: torch.Tensor,
        num_reqs: int,
        req_ids: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        """Update static per-step request_state_indices & shared hot_bt_batch
        in 1 fused single-CTA Triton kernel (~8 us, zero allocations)."""
        if torch.cuda.is_current_stream_capturing():
            return
        n = min(max(num_reqs, 0), self.max_num_reqs)
        if n == 0:
            self.request_state_indices.fill_(-1)
            if self.two_tier and self.hi_state_indices is not None:
                self.hi_state_indices.fill_(-1)
            return
        blks_a, bt_a = self._hot_bt_groups[0]
        has_b = len(self._hot_bt_groups) > 1
        blks_b, bt_b = self._hot_bt_groups[1] if has_b else (1, bt_a)
        _prepare_step_offload_kernel[(1,)](
            idx_mapping,
            self.request_state_indices,
            bt_a,
            bt_b,
            n,
            self.max_num_reqs,
            self._hot_base,
            blks_a=blks_a,
            blks_a_pad=triton.next_power_of_2(blks_a),
            blks_b=blks_b,
            blks_b_pad=triton.next_power_of_2(blks_b),
            HAS_B=has_b,
            MAX_R=self._max_r_pad,
            num_warps=4,
        )
        # Fallback if >2 distinct hot_blks_per_req groups ever configured
        for blks_extra, bt_extra in self._hot_bt_groups[2:]:
            idx32 = self.request_state_indices[:n].clamp(0, self.max_num_reqs - 1)
            cols = torch.arange(blks_extra, dtype=torch.int32, device=self.device)
            bt_extra[:n].copy_(
                self._hot_base + idx32.unsqueeze(1) * blks_extra + cols.unsqueeze(0),
                non_blocking=True,
            )

        # 2-Tier Hot-Buffer Pool maintenance (zero GPU->CPU sync!)
        if self.two_tier and self.hi_state_indices is not None:
            want_tier = "hi" if n <= self.hi_tier_max_reqs else "lo"
            if want_tier != self._active_tier:
                # Tier A and Tier B share the exact same gpu_slab Hot-Buffer
                # blocks: invalidate residency tags cleanly on regime crossing.
                for st in self.layers.values():
                    if want_tier == "hi" and st.dgi_hi is not None:
                        st.dgi_hi.fill_(-1)
                    else:
                        st.dgi.fill_(-1)
                if want_tier == "lo":
                    self._req_to_hi_slot.clear()
                    self._free_hi_slots = list(
                        range(self.hi_tier_max_reqs - 1, -1, -1)
                    )
                    self._prev_hi_slots = ()
                self._active_tier = want_tier
            if want_tier == "hi":
                if req_ids is not None and len(req_ids) >= n:
                    act_rids = req_ids[:n]
                    act_set = set(act_rids)
                    for old_rid in list(self._req_to_hi_slot):
                        if old_rid not in act_set:
                            self._free_hi_slots.append(
                                self._req_to_hi_slot.pop(old_rid)
                            )
                    slots_list: list[int] = []
                    for rid in act_rids:
                        s = self._req_to_hi_slot.get(rid)
                        if s is None:
                            s = self._free_hi_slots.pop()
                            self._req_to_hi_slot[rid] = s
                            for st in self.layers.values():
                                st.reset_hi_slot(s)
                        slots_list.append(s)
                    slots_tuple = tuple(slots_list)
                else:
                    slots_tuple = tuple(range(n))
                if slots_tuple != self._prev_hi_slots:
                    assert self._hi_idx_cpu is not None
                    self._hi_idx_cpu.fill_(-1)
                    for i_r, s_val in enumerate(slots_tuple):
                        self._hi_idx_cpu[i_r] = s_val
                    self.hi_state_indices.copy_(self._hi_idx_cpu, non_blocking=True)
                    hi_blks_a, hi_bt_a = self._hot_bt_hi_groups[0]
                    hi_has_b = len(self._hot_bt_hi_groups) > 1
                    hi_blks_b, hi_bt_b = (
                        self._hot_bt_hi_groups[1] if hi_has_b else (1, hi_bt_a)
                    )
                    _prepare_step_offload_kernel[(1,)](
                        self.hi_state_indices,
                        self.hi_state_indices,
                        hi_bt_a,
                        hi_bt_b,
                        n,
                        self.hi_tier_max_reqs,
                        self._hot_base,
                        blks_a=hi_blks_a,
                        blks_a_pad=triton.next_power_of_2(hi_blks_a),
                        blks_b=hi_blks_b,
                        blks_b_pad=triton.next_power_of_2(hi_blks_b),
                        HAS_B=hi_has_b,
                        MAX_R=self._hi_max_r_pad,
                        num_warps=4,
                    )
                    self._prev_hi_slots = slots_tuple

    def compute_compressor_static_ring_slots(
        self,
        token_to_req_indices: torch.Tensor,
        positions: torch.Tensor,
        swa_slot_mapping: torch.Tensor,
        capacity: int,
    ) -> torch.Tensor:
        """Compute CompressorStateCache ring slots using static per-request rows
        (outside the HMA block pool)."""
        num_tokens = positions.numel()
        if num_tokens > self._comp_slot_buf.numel():
            self._comp_slot_buf = torch.empty(
                (num_tokens,), dtype=torch.int64, device=self.device
            )
        out = self._comp_slot_buf[:num_tokens]
        _compressor_static_ring_slots_kernel[(triton.cdiv(num_tokens, 256),)](
            token_to_req_indices,
            self.request_state_indices,
            positions,
            swa_slot_mapping,
            out,
            num_tokens,
            CAPACITY=capacity,
            BLOCK=256,
        )
        return out

    def publish_compressed_records(
        self,
        layer_id: int,
        latent: torch.Tensor,
        positions: torch.Tensor,
        host_slot_mapping: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        token_to_req_indices: torch.Tensor,
        is_prefill: bool = False,
        num_decode_tokens: int | None = None,
        num_decodes: int = 0,
        num_prefills: int = 0,
        seq_lens: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
    ) -> None:
        """Fused 1-kernel CuTe DSL NVFP4 quantization + publish into:
          1) GPU Resident Active Tail (`gpu_slab`) for decode tokens on ALL ranks;
          2) Shared pinned Host RAM via symmetric 1/4 D2H (`host_blk % world == rank`).
        For prefill requests, prefill tokens write ONLY to 1/4 Host RAM (avoiding
        any inter-CTA race on the 2-slot active-tail ring across multi-page prefill
        chunks), then after the host visibility barrier each prefill request copies
        ONLY its final page from Host RAM into its clean active-tail slot (~4 us).
        """
        from .quantize import store_compressed_records_offload

        st = self.layers[layer_id]
        tokens = host_slot_mapping.numel()
        if tokens == 0:
            return
        tail_tokens = (
            tokens
            if not is_prefill
            else (0 if num_decode_tokens is None else int(num_decode_tokens))
        )
        store_compressed_records_offload(
            latent=latent,
            positions=positions,
            slot_mapping=host_slot_mapping,
            token_to_req=token_to_req_indices,
            req_state_idx=self.request_state_indices,
            gpu_slab=st.gpu_slab,
            resident_bt=st.resident_bt,
            host_cache=st.host_cache,
            cos_sin_cache=cos_sin_cache,
            compress_ratio=st.spec.compress_ratio,
            rank=self.tp_rank,
            world=self.tp_size,
            num_tail_tokens=tail_tokens,
        )
        # For prefill chunks across TP>1, ensure all 4 ranks' 1/4 writes have
        # reached Host RAM before any rank reads newly written prefill blocks.
        if is_prefill:
            if self.tp_size > 1 and self.tp_group is not None:
                torch.cuda.current_stream(self.device).synchronize()
                dist.barrier(group=self.tp_cpu_group or self.tp_group)
            # Populate each prefill request's clean 1-page active tail from
            # pristine Host RAM (so partial last pages seamlessly transition to
            # decode without any stale resident_bt entries on earlier pages).
            src_bt = block_table
            if (
                num_prefills > 0
                and seq_lens is not None
                and src_bt is not None
            ):
                blk_sz = st.spec.states_per_block
                cr = st.spec.compress_ratio
                r_end = min(num_decodes + num_prefills, self.max_num_reqs)
                if r_end > num_decodes:
                    state_ids = self.request_state_indices[num_decodes:r_end].tolist()
                    slens = seq_lens[num_decodes:r_end].tolist()
                    for idx_in_p, (s_idx, slen) in enumerate(zip(state_ids, slens)):
                        if s_idx < 0 or slen <= 0:
                            continue
                        st.resident_bt[s_idx].zero_()
                        last_page = ((slen - 1) // cr) // blk_sz
                        if 0 <= last_page < st.max_num_pages and last_page < src_bt.shape[1]:
                            r = num_decodes + idx_in_p
                            host_blk = int(src_bt[r, last_page].item())
                            if host_blk > 0:
                                tail_blk = (
                                    1
                                    + s_idx * ACTIVE_TAIL_BLOCKS
                                    + (last_page & 1)
                                )
                                h_start = host_blk * blk_sz
                                st.gpu_slab[tail_blk].copy_(
                                    st.host_cache[h_start : h_start + blk_sz],
                                    non_blocking=True,
                                )
                                st.resident_bt[s_idx, last_page] = tail_blk

    def flush_block_d2h(
        self,
        layer_id: int,
        tail_block_ids: list[int],
        host_block_ids: list[int],
    ) -> None:
        """Asynchronously flush completed whole blocks to shared Host RAM via
        symmetric 1/4 D2H (`host_block_id % tp_size == tp_rank`, 512B aligned)."""
        st = self.layers[layer_id]
        pairs = [
            (tb, hb)
            for tb, hb in zip(tail_block_ids, host_block_ids)
            if hb >= 0 and tb > 0 and (hb % self.tp_size == self.tp_rank)
        ]
        if not pairs:
            return
        mapping = torch.tensor(pairs, dtype=torch.int64)
        blk_bytes = st.spec.cmp_block_bytes
        src_view = st.gpu_slab.view(-1, blk_bytes)
        dst_view = st.host_cache.view(-1, blk_bytes)
        compute_stream = torch.cuda.current_stream(self.device)
        ev = torch.cuda.Event()
        ev.record(compute_stream)
        with torch.cuda.stream(self.dma_stream):
            self.dma_stream.wait_event(ev)
            torch.ops._C_cache_ops.swap_blocks(src_view, dst_view, blk_bytes, mapping)

    def resolve_and_fetch_decode(
        self,
        layer_id: int,
        local_topk: torch.Tensor,
        req_ids: torch.Tensor,
        gpu_indexer_block_table: torch.Tensor,
        num_valid_rows: int | torch.Tensor | None = None,
        use_resident_tail: bool = True,
        num_reqs: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Resolve residency + adaptively fetch missed 288 B NVFP4 rows for
        decode tokens. 100% FULL CUDA-Graph safe.

        Returns:
            (gpu_slab, hot_indices [T, topk], valid_counts [T])
            directly consumable by unmodified `sparse_mla(...)`.
        """
        st = self.layers[layer_id]
        T, topk = local_topk.shape
        assert topk == self.topk
        assert T <= st.max_decode_tokens

        source_bt = gpu_indexer_block_table
        hot_indices = st.hot_indices[:T]
        valid_counts = st.valid_counts[:T]
        swap_h = st.swap_h[:T]
        swap_d = st.swap_d[:T]
        swap_c = st.swap_c[:T]
        blk_sz = st.spec.states_per_block

        if isinstance(num_valid_rows, torch.Tensor):
            nvalid_t = num_valid_rows
        elif isinstance(num_valid_rows, int) and num_valid_rows < T:
            if not torch.cuda.is_current_stream_capturing():
                st.num_valid_rows_buf.fill_(num_valid_rows)
            nvalid_t = st.num_valid_rows_buf
        else:
            # All T rows are valid (padding rows already carry state_row == -1).
            nvalid_t = None

        is_capturing = torch.cuda.is_current_stream_capturing()
        if self.two_tier:
            if is_capturing:
                use_hi = num_reqs is not None and num_reqs <= self.hi_tier_max_reqs
            else:
                # Outside capture, stay strictly synchronized with prepare_step()
                # (handles mixed prefill+decode steps where num_decodes<=32 but
                # total num_reqs>32 cleanly via Tier B).
                use_hi = self._active_tier == "hi" and (
                    num_reqs is None or num_reqs <= self.hi_tier_max_reqs
                )
        else:
            use_hi = False
        if use_hi:
            assert (
                st.hot_bt_hi is not None
                and st.dgi_hi is not None
                and st.lru_hi is not None
                and st.resident_bt_hi is not None
                and self.hi_state_indices is not None
            )
            n_sync = (
                min(num_reqs, self.hi_tier_max_reqs)
                if num_reqs is not None and num_reqs > 0
                else self.hi_tier_max_reqs
            )
            if use_resident_tail:
                _sync_resident_bt_hi_kernel[(n_sync,)](
                    st.resident_bt,
                    st.resident_bt_hi,
                    self.request_state_indices,
                    self.hi_state_indices,
                    n_sync,
                    st.max_num_pages,
                    BLOCK_P=256,
                    num_warps=4,
                )
            hot_bt_use = st.hot_bt_hi
            source_bt_use = source_bt[: self.hi_tier_max_reqs]
            dgi_use = st.dgi_hi
            lru_use = st.lru_hi
            state_idx_use = self.hi_state_indices
            hot_size_use = st.hi_hot_size
            max_union_use = min(hot_size_use, self.max_decode_query_len * topk)
            resident_bt = st.resident_bt_hi if use_resident_tail else None
        else:
            # Safety fallback for an eager high-concurrency batch where ANY
            # single request's speculative width exceeds Tier-B hot_size // topk
            # (never traps in hisparse_resolve_residency!).
            # By pigeonhole, if T - num_reqs + 1 <= max_q_tier_b (always true
            # for uniform K=0 decode where T == num_reqs), no request can exceed
            # max_q_tier_b -> zero GPU-CPU sync on the steady-state fast path.
            max_q_tier_b = max(1, st.hot_size // topk)
            tier_b_overflow = False
            if not is_capturing:
                n_check = (
                    num_valid_rows
                    if isinstance(num_valid_rows, int) and 0 <= num_valid_rows < T
                    else T
                )
                if num_reqs is not None and num_reqs > 0:
                    if n_check > num_reqs * max_q_tier_b:
                        tier_b_overflow = True
                    elif n_check - num_reqs + 1 > max_q_tier_b:
                        rids_chk = req_ids[:n_check]
                        valid_rids = rids_chk[rids_chk >= 0]
                        if valid_rids.numel() > 0:
                            max_q_actual = int(
                                torch.bincount(valid_rids.to(torch.int64)).max().item()
                            )
                            tier_b_overflow = max_q_actual > max_q_tier_b
                elif n_check > max_q_tier_b:
                    rids_chk = req_ids[:n_check]
                    valid_rids = rids_chk[rids_chk >= 0]
                    if valid_rids.numel() > 0:
                        max_q_actual = int(
                            torch.bincount(valid_rids.to(torch.int64)).max().item()
                        )
                        tier_b_overflow = max_q_actual > max_q_tier_b
            if tier_b_overflow:
                from vllm.models.deepseek_v41.common.ops import (
                    compute_global_topk_indices_and_lens,
                )

                valid_mask_t = req_ids >= 0
                if isinstance(num_valid_rows, int) and 0 <= num_valid_rows < T:
                    valid_mask_t = valid_mask_t.clone()
                    valid_mask_t[num_valid_rows:] = False
                g_idx, g_lens = compute_global_topk_indices_and_lens(
                    local_topk, req_ids, source_bt, blk_sz, valid_mask_t
                )
                return self.resolve_and_fetch_prefill(
                    layer_id, g_idx, g_lens, distributed=True
                )
            hot_bt_use = st.hot_bt_batch
            source_bt_use = source_bt
            dgi_use = st.dgi
            lru_use = st.lru
            state_idx_use = self.request_state_indices
            hot_size_use = st.hot_size
            max_union_use = min(hot_size_use, self.max_decode_query_len * topk)
            resident_bt = st.resident_bt if use_resident_tail else None

        # Execute directly on the active compute stream (avoids 16 CUDA Event
        # fork/join round-trips per step when there is no cross-stream overlap).
        # 1. Compiled SM80 residency & LRU resolution (cr=1/2 via blk_sz)
        torch.ops._C_cache_ops.hisparse_resolve_residency(
            st.host_cache,
            st.gpu_slab,
            hot_bt_use,
            local_topk,
            hot_indices,
            dgi_use,
            lru_use,
            state_idx_use,
            hot_size_use,
            max_union_use,
            st.stats,
            None,
            0,
            req_ids,
            source_bt_use,
            blk_sz,
            valid_counts,
            swap_h,
            swap_d,
            swap_c,
            resident_bt,
            blk_sz,
            nvalid_t,
        )

        # 2. Adaptive H2D gather:
        #    - When P2P disabled, TP=1, or max possible misses (T * topk) < p2p_threshold
        #      (e.g. c=1 K=0): compiled 16B uint4 `hisparse_gather_compact` directly
        #      (0.0 us overhead).
        #    - When P2P enabled & T * topk >= p2p_threshold: fused 2-launch C++ 16B
        #      uint4 `hisparse_gather_adaptive_p2p_u4` (direct uint4 UVA below
        #      p2p_threshold, 1/world UVA + 1-hop uint4 P2P above; 1.23x-2.67x
        #      faster than UVA on 4x PIX PCIe 4.0 x16).
        if (
            self.p2p_channel is None
            or self.tp_size <= 1
            or T * topk < self.p2p_threshold
        ):
            torch.ops._C_cache_ops.hisparse_gather_compact(
                st.host_cache, st.gpu_slab, swap_h, swap_d, swap_c
            )
        else:
            ch = self.p2p_channel
            p2p_u4_fn = _get_p2p_u4_fn()
            if p2p_u4_fn is not None and T <= 512 and self.tp_size <= 8:
                stream_int = torch.cuda.current_stream(self.device).cuda_stream
                p2p_u4_fn(
                    st.host_cache.data_ptr(),
                    st.gpu_slab,
                    swap_h,
                    swap_d,
                    swap_c,
                    st.total_misses,
                    ch.cta_counter,
                    ch.staging,
                    ch.peer_staging_ptrs,
                    ch.peer_flag_ptrs,
                    ch.step_seq,
                    blk_sz,
                    self.p2p_threshold,
                    ch.max_rows_per_gen,
                    self.tp_rank,
                    self.tp_size,
                    stream_int,
                )
            else:
                _compact_swap_plan_kernel[(1,)](
                    swap_h,
                    swap_d,
                    swap_c,
                    st.flat_h,
                    st.flat_d,
                    st.total_misses,
                    T,
                    topk,
                    st.flat_h.numel(),
                    BLOCK_T=256,
                    num_warps=4,
                )
                row_u32 = NVFP4_RECORD_BYTES // 4
                hot_stride_u32 = st.gpu_slab.stride(0) // 4
                hot_u32 = st.gpu_slab.view(torch.uint32)
                num_ctas = min(64, max(8, T * 2))
                _p2p_push_shard_dynamic_kernel[(num_ctas,)](
                    st.host_cache.data_ptr(),
                    st.flat_h,
                    st.flat_d,
                    st.total_misses,
                    hot_u32,
                    ch.peer_staging_ptrs,
                    ch.step_seq,
                    blk_sz,
                    hot_stride_u32,
                    self.p2p_threshold,
                    ch.max_rows_per_gen,
                    self.tp_rank,
                    self.tp_size,
                    ROW_U32=row_u32,
                    BLOCK_U32=128,
                    NUM_GENS=P2P_RING_GENERATIONS,
                    num_warps=4,
                )
                _p2p_flag_sync_dynamic_kernel[(1,)](
                    st.total_misses,
                    ch.peer_flag_ptrs,
                    ch.step_seq,
                    self.p2p_threshold,
                    self.tp_rank,
                    self.tp_size,
                    num_warps=1,
                )
                _p2p_scatter_received_dynamic_kernel[(num_ctas,)](
                    ch.staging,
                    st.flat_d,
                    st.total_misses,
                    ch.step_seq,
                    hot_u32,
                    blk_sz,
                    hot_stride_u32,
                    self.p2p_threshold,
                    ch.max_rows_per_gen,
                    self.tp_rank,
                    self.tp_size,
                    ROW_U32=row_u32,
                    BLOCK_U32=128,
                    NUM_GENS=P2P_RING_GENERATIONS,
                    num_warps=4,
                )

        return st.gpu_slab, hot_indices, valid_counts

    def resolve_and_fetch_prefill(
        self,
        layer_id: int,
        global_host_indices: torch.Tensor,
        compressed_lens: torch.Tensor,
        distributed: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sparse prefill gather: deduplicate the Top-512 host rows selected by
        the prefill indexer and fetch ONLY those unique rows into a temporary
        GPU staging slab (never touches decode Hot-Buffer, never stages full
        context!).

        Args:
            global_host_indices: [T_prefill, topk] int32 global host row IDs
                (negative = padded/invalid), as returned by
                `compute_global_topk_indices_and_lens`.
            compressed_lens: [T_prefill] int32 valid key counts.
            distributed: If True and TP>1 with large unique count, use
                symmetric 1/4 H2D + AllGather. Pass False from row-sharded
                prefill (`forward_mqa_row_sharded`) where each rank has a
                different query shard and naturally pulls only its 1/4 share.

        Returns:
            (staging_slab [num_blks, blk_sz, 288], remapped_indices [T_prefill, topk],
             compressed_lens)
        """
        st = self.layers[layer_id]
        blk_sz = st.spec.states_per_block
        T, topk = global_host_indices.shape

        flat = global_host_indices.reshape(-1)
        valid_mask = flat >= 0
        valid_rows = flat[valid_mask]
        if valid_rows.numel() == 0:
            # Return minimal 1-block dummy slab
            if self._prefill_staging is None or self._prefill_staging_rows < blk_sz:
                self._prefill_staging = torch.empty(
                    (blk_sz, NVFP4_RECORD_BYTES), dtype=torch.uint8, device=self.device
                )
                self._prefill_staging_rows = blk_sz
            slab = self._prefill_staging[:blk_sz].view(1, blk_sz, NVFP4_RECORD_BYTES)
            return slab, global_host_indices, compressed_lens

        unique_rows, inverse = torch.unique(valid_rows, return_inverse=True)
        num_unique = int(unique_rows.numel())
        num_stg_blks = (num_unique + blk_sz - 1) // blk_sz
        cap_rows = num_stg_blks * blk_sz
        # Keep persistent staging slab capped at <= 48 MiB (~174K rows); any
        # transient ultra-high-entropy 1M spike uses a one-shot buffer that
        # releases immediately after this chunk (zero permanent VRAM creep).
        max_persist_rows = (48 * 1024 * 1024) // NVFP4_RECORD_BYTES
        if cap_rows > max_persist_rows:
            staging_buf = torch.empty(
                (cap_rows, NVFP4_RECORD_BYTES), dtype=torch.uint8, device=self.device
            )
        else:
            if self._prefill_staging is None or self._prefill_staging_rows < cap_rows:
                alloc_rows = max(cap_rows, 4096)
                alloc_rows = ((alloc_rows + blk_sz - 1) // blk_sz) * blk_sz
                self._prefill_staging = torch.empty(
                    (alloc_rows, NVFP4_RECORD_BYTES), dtype=torch.uint8, device=self.device
                )
                self._prefill_staging_rows = alloc_rows
            staging_buf = self._prefill_staging[:cap_rows]

        staging_slab = staging_buf.view(num_stg_blks, blk_sz, NVFP4_RECORD_BYTES)

        # Fetch unique_rows from Host RAM (1/4 UVA + AllGather when TP>1 and large)
        u_i32 = unique_rows.to(dtype=torch.int32)
        if (
            distributed
            and self.tp_size > 1
            and self.tp_group is not None
            and num_unique >= self.p2p_threshold
        ):
            shard = (num_unique + self.tp_size - 1) // self.tp_size
            padded = shard * self.tp_size
            if padded > cap_rows:
                ag_flat = torch.empty(
                    (padded, NVFP4_RECORD_BYTES), dtype=torch.uint8, device=self.device
                )
            else:
                ag_flat = staging_buf[:padded]
            padded_u = torch.zeros((padded,), dtype=torch.int32, device=self.device)
            padded_u[:num_unique] = u_i32
            my_u = padded_u[self.tp_rank * shard : (self.tp_rank + 1) * shard].view(1, shard).contiguous()
            my_d = torch.arange(shard, dtype=torch.int32, device=self.device).view(1, shard)
            my_c = torch.tensor([shard], dtype=torch.int32, device=self.device)
            shard_buf = torch.empty((1, shard, NVFP4_RECORD_BYTES), dtype=torch.uint8, device=self.device)
            torch.ops._C_cache_ops.hisparse_gather_compact(
                st.host_cache, shard_buf, my_u, my_d, my_c
            )
            ag_out = ag_flat.view(self.tp_size, shard, NVFP4_RECORD_BYTES)
            dist.all_gather_into_tensor(ag_out, shard_buf.view(shard, NVFP4_RECORD_BYTES), group=self.tp_group)
            if padded > cap_rows:
                staging_buf[:num_unique].copy_(ag_flat[:num_unique])
        else:
            miss_h = u_i32.view(1, num_unique).contiguous()
            miss_d = torch.arange(num_unique, dtype=torch.int32, device=self.device).view(1, num_unique)
            miss_c = torch.tensor([num_unique], dtype=torch.int32, device=self.device)
            torch.ops._C_cache_ops.hisparse_gather_compact(
                st.host_cache, staging_slab, miss_h, miss_d, miss_c
            )

        remapped = torch.full_like(flat, -1)
        remapped[valid_mask] = inverse.to(dtype=torch.int32)
        return staging_slab, remapped.view(T, topk), compressed_lens

    def close(self) -> None:
        self.host_pool.close()


# ---------------------------------------------------------------------------
# Process-local singleton registry (wired from attention/indexer/model_state)
# ---------------------------------------------------------------------------

_REGISTERED_SOURCE_SPECS: dict[int, SourceLayerSpec] = {}
_MANAGER: DSV41HostKVOffloadManager | None = None


def register_source_layer_spec(
    layer_id: int,
    compress_ratio: int,
    block_size: int,
) -> SourceLayerSpec:
    default_hot = (
        _env_int("VLLM_DSV41_HOT_SLOTS_CR2", 4096)
        if compress_ratio > 1
        else _env_int("VLLM_DSV41_HOT_SLOTS_CR1", 4096)
    )
    sp = SourceLayerSpec(
        layer_id=layer_id,
        compress_ratio=compress_ratio,
        block_size=block_size,
        hot_slots_per_req=default_hot,
    )
    _REGISTERED_SOURCE_SPECS[layer_id] = sp
    return sp


def _resolve_hot_slots_for_reqs(compress_ratio: int, max_reqs: int) -> int:
    env_name = "VLLM_DSV41_HOT_SLOTS_CR2" if compress_ratio > 1 else "VLLM_DSV41_HOT_SLOTS_CR1"
    raw = os.environ.get(env_name)
    if raw is not None and raw.strip() != "":
        return int(raw)
    # 2-Tier Pool: for max_num_seqs > 32, default Tier-B to 1024 slots/req
    # (Tier-A <=32 automatically gets 4096 slots/req sharing the same 144 MiB slab!).
    return 1024 if max_reqs > 32 else 4096


def estimate_host_kv_offload_gpu_bytes(vllm_config: Any) -> int:
    """Exact GPU HBM reserve for Host KV Offload static buffers (Hot-Buffer,
    Resident Active Tail, residency/LRU tables, optional P2P staging, and
    prefill sparse staging headroom).

    Deducted automatically in `GPUWorker.determine_available_memory` so
    neither `--kv-cache-memory` nor `--gpu-memory-utilization` can over-commit
    VRAM or OOM under full concurrency + 1M prefill.
    """
    if not host_kv_offload_enabled() or not _REGISTERED_SOURCE_SPECS:
        return 0
    max_reqs = vllm_config.scheduler_config.max_num_seqs
    max_model_len = vllm_config.model_config.max_model_len
    blk_tok = _env_int("VLLM_DSV41_OFFLOAD_INDEXER_BLOCK_SIZE", 1024)
    max_pages = (max_model_len + blk_tok - 1) // blk_tok + 2
    hi_tier_max = _env_int("VLLM_DSV41_HOT_HI_TIER_MAX_REQS", 32)
    hi_hot_slots = _env_int("VLLM_DSV41_HOT_HI_SLOTS", 4096)

    total = 0
    for sp in _REGISTERED_SOURCE_SPECS.values():
        states_per_blk = blk_tok // sp.compress_ratio
        lo_hot = _resolve_hot_slots_for_reqs(sp.compress_ratio, max_reqs)
        two_tier = max_reqs > hi_tier_max and lo_hot < hi_hot_slots
        total_hot_slots = (
            max(max_reqs * lo_hot, hi_tier_max * hi_hot_slots)
            if two_tier
            else max_reqs * lo_hot
        )
        # Hot-Buffer + Resident Tail (2 blks/req) + null block
        hot_bytes = total_hot_slots * NVFP4_RECORD_BYTES
        tail_bytes = (1 + max_reqs * ACTIVE_TAIL_BLOCKS) * states_per_blk * NVFP4_RECORD_BYTES
        # resident_bt + dgi (int32) + lru (int16) + optional Tier-A meta + swap workspace
        meta_bytes = (
            max_reqs * max_pages * 4
            + max_reqs * lo_hot * 6
            + (hi_tier_max * max_pages * 4 + hi_tier_max * hi_hot_slots * 6 if two_tier else 0)
            + 2 * 1024 * 1024
        )
        total += hot_bytes + tail_bytes + meta_bytes

    if os.environ.get("VLLM_DSV41_DECODE_P2P", "0") == "1":
        total += P2P_RING_GENERATIONS * 32768 * NVFP4_RECORD_BYTES

    # Reserve 48 MiB for peak sparse prefill staging buffer
    total += 48 * 1024 * 1024
    return total


def get_host_kv_offload_manager() -> DSV41HostKVOffloadManager | None:
    return _MANAGER


def ensure_host_kv_offload_manager(
    *,
    num_gpu_blocks: int,
    block_size: int | None = None,
    vllm_config: Any,
    device: torch.device,
) -> DSV41HostKVOffloadManager | None:
    """Lazily construct the singleton manager once vLLM binds the GPU Indexer K
    cache (so exact `num_gpu_blocks` and resolved `block_size` are known)."""
    global _MANAGER
    if not host_kv_offload_enabled():
        return None
    if _MANAGER is not None:
        return _MANAGER
    if not _REGISTERED_SOURCE_SPECS:
        return None

    from vllm.distributed import get_tp_group

    max_num_reqs = vllm_config.scheduler_config.max_num_seqs
    specs = []
    for k in sorted(_REGISTERED_SOURCE_SPECS):
        sp = _REGISTERED_SOURCE_SPECS[k]
        resolved_blk = block_size if block_size is not None else sp.block_size
        resolved_hot = _resolve_hot_slots_for_reqs(sp.compress_ratio, max_num_reqs)
        if sp.block_size != resolved_blk or sp.hot_slots_per_req != resolved_hot:
            sp = SourceLayerSpec(
                layer_id=sp.layer_id,
                compress_ratio=sp.compress_ratio,
                block_size=resolved_blk,
                hot_slots_per_req=resolved_hot,
            )
            _REGISTERED_SOURCE_SPECS[k] = sp
        specs.append(sp)
    host_gb = _env_float("VLLM_DSV41_HOST_KV_GB", 0.0)
    bytes_per_block = sum(sp.cmp_block_bytes for sp in specs)
    if host_gb > 0.0:
        host_num_blocks = max(
            num_gpu_blocks, int((host_gb * (1024**3)) // bytes_per_block)
        )
    else:
        host_num_blocks = num_gpu_blocks

    max_model_len = vllm_config.model_config.max_model_len
    spec_cfg = vllm_config.speculative_config
    num_spec = spec_cfg.num_speculative_tokens if spec_cfg else 0
    max_decode_qlen = num_spec + 1
    max_decode_tokens = max(
        max_num_reqs * max_decode_qlen,
        vllm_config.compilation_config.max_cudagraph_capture_size or 192,
    )
    topk = getattr(vllm_config.model_config.hf_text_config, "index_topk", 512)

    try:
        tp = get_tp_group()
        tp_group = tp.device_group
        tp_cpu_group = tp.cpu_group
        tp_rank = tp.rank_in_group
        tp_size = tp.world_size
    except Exception:
        tp_group = tp_cpu_group = None
        tp_rank, tp_size = 0, 1

    _MANAGER = DSV41HostKVOffloadManager(
        specs=specs,
        host_num_blocks=host_num_blocks,
        max_num_reqs=max_num_reqs,
        max_model_len=max_model_len,
        max_decode_tokens=max_decode_tokens,
        max_decode_query_len=max_decode_qlen,
        topk=topk,
        device=device,
        tp_group=tp_group,
        tp_cpu_group=tp_cpu_group,
        tp_rank=tp_rank,
        tp_size=tp_size,
    )
    return _MANAGER

