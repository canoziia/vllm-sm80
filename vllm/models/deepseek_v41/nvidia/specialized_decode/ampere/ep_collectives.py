# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM80 CuTe DSL Lamport row-wise AllGather and ReduceScatter for TP2 & EP6.

Replaces latency-bound PyNCCL calls in CUDA-graph decode across both:
  * TP=2 PIX sequence-parallel boundaries (`sp_all_gather`, `sp_reduce_scatter`)
  * EP=6 full-mesh/ring MoE dispatch & combine (`AgRsAll2AllManager`)

Two zero-barrier, CUDA-graph-safe protocols share one symmetric-memory mailbox
per communicator (in disjoint regions with independent per-row Lamport
generations):
  1. Direct 1-hop P2P push (`world == 2`, or `rows <= ring_min_rows`):
     minimum latency (~3-4 us on TP2 PIX, ~10-15 us on EP6 cross-socket).
  2. Coalesced unidirectional push-ring `0 -> 1 -> ... -> W-1 -> 0`
     (`world > 2` and `rows > ring_min_rows`): avoids cross-socket / PCIe-switch
     incast at medium/large batches (`c=32..192`) by crossing each inter-socket
     link strictly once per hop with 16-byte coalesced `st.relaxed.sys.global.v4`.
"""

from __future__ import annotations

from functools import cache
import logging
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.cute.runtime import make_fake_stream

from vllm.models.common.ops.moe_tail_fusion.primitives import (
    LAMPORT_GENERATIONS,
    NEGATIVE_ZERO_BF16_PAIR,
    NEGATIVE_ZERO_F32_BITS,
    current_cu_stream,
    fragment_is_dirty,
    sanitize_negative_zero_u32,
    store_global_u32x4,
)
from vllm.platforms import current_platform

from .all_gather import sanitize_sentinel
from .all_reduce import (
    FRAGMENT_BYTES,
    VEC,
    load_fragment,
    load_u64,
    poll_no_reset,
    store_fragment,
    store_fragment_ring,
)
from .codecs import load_s32, store_u32
from .mhc import (
    HC,
    fma,
    load_f32x4,
    load_words,
    pack,
    pack_bf16x2,
    rounded,
    store_words,
    unpack,
    warp_sum,
)

logger = logging.getLogger(__name__)

WORDS = 4
MAX_DIRECT_THREADS = 512
SENT_I8 = 0x80808080  # -128 in all 4 bytes: impossible for [-127, 127] & positive BF16 scales.


@cute.jit
def frag_dirty_i8(words: cute.Tensor):
    s = Uint32(SENT_I8)
    return (words[0] == s) | (words[1] == s) | (words[2] == s) | (words[3] == s)


@cute.jit
def poll_i8_no_reset(address: Int64, words: cute.Tensor):
    fragment = load_fragment(address, volatile=True)
    for i in cutlass.range_constexpr(WORDS):
        words[i] = fragment[i]
    dirty = frag_dirty_i8(words)
    while dirty:
        fragment = load_fragment(address, volatile=True)
        for i in cutlass.range_constexpr(WORDS):
            words[i] = fragment[i]
        dirty = frag_dirty_i8(words)


@cute.jit
def pack_i8x4(
    a: Float32, b: Float32, c: Float32, d: Float32, inv_scale: Float32
) -> Uint32:
    def q1(v: Float32) -> Uint32:
        x = v * inv_scale
        x = Float32(127.0) if x > Float32(127.0) else x
        x = Float32(-127.0) if x < Float32(-127.0) else x
        r = Int32(x + Float32(0.5)) if x >= Float32(0.0) else Int32(x - Float32(0.5))
        return Uint32(r & Int32(0xFF))

    return (
        q1(a)
        | (q1(b) << Uint32(8))
        | (q1(c) << Uint32(16))
        | (q1(d) << Uint32(24))
    )


@cute.jit
def unpack_i8x4(w: Uint32, scale: Float32):
    def u1(shift: Int32) -> Float32:
        s = (Int32(w) << shift) >> Int32(24)
        return Float32(s) * scale

    return (u1(Int32(24)), u1(Int32(16)), u1(Int32(8)), u1(Int32(0)))


@cute.jit
def poll_i32_no_reset(address: Int64, words: cute.Tensor):
    """Wait until the slot at `address` holds no INT32_MIN sentinel and read
    it into `words`, deferring the sentinel reset off the critical path."""
    fragment = load_fragment(address, volatile=True)
    for i in cutlass.range_constexpr(WORDS):
        words[i] = fragment[i]
    dirty = fragment_is_dirty(words)
    while dirty:
        fragment = load_fragment(address, volatile=True)
        for i in cutlass.range_constexpr(WORDS):
            words[i] = fragment[i]
        dirty = fragment_is_dirty(words)


class DirectAllGatherRows:
    """1-hop push-based Lamport row-wise AllGather (rank-major).

    Copies this rank's own rows from `local` into `out[rank * rows : (rank+1) * rows]`
    on hop 1 so `local` need not alias `out`.
    """

    def __init__(
        self,
        fragments: int,
        world: int,
        capacity: int,
        slot_base: int = 0,
    ):
        self.fragments = fragments
        self.world = world
        self.capacity = capacity
        self.slot_base = slot_base
        self.threads = min(fragments, MAX_DIRECT_THREADS)
        self.passes = -(-fragments // self.threads)

    def mailbox_bytes(self) -> int:
        return (
            LAMPORT_GENERATIONS
            * self.world
            * self.capacity
            * self.fragments
            * FRAGMENT_BYTES
        )

    @cute.jit
    def slot(
        self, generation: Int32, source: Int32, row: Int32, fragment: Int32
    ) -> Int64:
        return self.slot_base + (
            ((Int64(generation) * self.world + source) * self.capacity + row)
            * self.fragments
            + fragment
        ) * FRAGMENT_BYTES

    @cute.jit
    def __call__(
        self,
        local: Int64,
        out: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        rows: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(local, out, peers, generations, rank, rows).launch(
            grid=(ctas, 1, 1), block=[self.threads, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        local: Int64,
        out: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        rows: Int32,
    ):
        world = self.world
        tid, _, _ = cute.arch.thread_idx()
        unit, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        mailbox = load_u64(peers + Int64(rank) * 8)
        sentinel = Uint32(NEGATIVE_ZERO_F32_BITS)

        while unit < rows * (world - 1):
            row = unit // (world - 1)
            hop = unit % (world - 1) + 1
            generation_address = generations + Int64(unit) * 4
            generation = load_s32(generation_address)
            destination = load_u64(peers + Int64((rank + hop) % world) * 8)

            # Push all fragments before polling.
            for i in cutlass.range_constexpr(self.passes):
                fragment = tid + i * self.threads
                if fragment < self.fragments:
                    words = load_fragment(
                        local
                        + (Int64(row) * self.fragments + fragment) * FRAGMENT_BYTES
                    )
                    clean = [sanitize_sentinel(w) for w in words]
                    store_fragment_ring(
                        destination + self.slot(generation, rank, row, fragment),
                        clean,
                    )
                    if hop == 1:
                        store_global_u32x4(
                            out
                            + ((Int64(rank) * rows + row) * self.fragments + fragment)
                            * FRAGMENT_BYTES,
                            clean,
                        )

            source = (rank + world - hop) % world
            # Poll peer's fragments and write to output.
            for i in cutlass.range_constexpr(self.passes):
                fragment = tid + i * self.threads
                if fragment < self.fragments:
                    in_addr = mailbox + self.slot(generation, source, row, fragment)
                    words = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)
                    poll_i32_no_reset(in_addr, words)
                    store_global_u32x4(
                        out
                        + ((Int64(source) * rows + row) * self.fragments + fragment)
                        * FRAGMENT_BYTES,
                        [words[k] for k in range(WORDS)],
                    )

            # Deferred sentinel reset off the critical path.
            for i in cutlass.range_constexpr(self.passes):
                fragment = tid + i * self.threads
                if fragment < self.fragments:
                    store_fragment_ring(
                        mailbox + self.slot(generation, source, row, fragment),
                        [sentinel] * WORDS,
                    )

            cute.arch.barrier()
            if tid == 0:
                store_u32(
                    generation_address,
                    Uint32((generation + 1) % LAMPORT_GENERATIONS),
                )
            unit += ctas


class RingAllGatherRows:
    """Bidirectional coalesced push-ring Lamport AllGather (rank-major).

    Even rows push clockwise `rank -> (rank + 1) % W`; odd rows push
    counter-clockwise `rank -> (rank - 1) % W`, saturating both inter-socket
    directions simultaneously. Supports zero-copy tiling via `(total_rows, row_off)`.
    """

    def __init__(
        self,
        fragments: int,
        world: int,
        capacity: int,
        slot_base: int = 0,
    ):
        assert 2 < world <= 16
        assert fragments <= 1024
        self.fragments = fragments
        self.world = world
        self.capacity = capacity
        self.slot_base = slot_base
        self.hops = world - 1

    def mailbox_bytes(self) -> int:
        return (
            LAMPORT_GENERATIONS
            * self.hops
            * self.capacity
            * self.fragments
            * FRAGMENT_BYTES
        )

    @cute.jit
    def ring_slot(
        self, generation: Int32, hop: Int32, row: Int32, fragment: Int32
    ) -> Int64:
        return self.slot_base + (
            ((Int64(generation) * self.hops + hop) * self.capacity + row)
            * self.fragments
            + fragment
        ) * FRAGMENT_BYTES

    @cute.jit
    def __call__(
        self,
        local: Int64,
        out: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            local, out, peers, generations, rank, rows, total_rows, row_off
        ).launch(grid=(ctas, 1, 1), block=[self.fragments, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        local: Int64,
        out: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
    ):
        W = self.world
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        mailbox = load_u64(peers + Int64(rank) * 8)
        next_peer_cw = load_u64(peers + Int64((rank + 1) % W) * 8)
        next_peer_ccw = load_u64(peers + Int64((rank + W - 1) % W) * 8)
        sentinel = Uint32(NEGATIVE_ZERO_F32_BITS)

        while row < rows:
            is_ccw = (row & 1) == 1
            dst_peer = next_peer_ccw if is_ccw else next_peer_cw
            g_row = row_off + row
            generation_address = generations + Int64(row) * 4
            generation = load_s32(generation_address)

            raw = load_fragment(
                local + (Int64(g_row) * self.fragments + tid) * FRAGMENT_BYTES
            )
            cur = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)
            words = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)
            for k in cutlass.range_constexpr(WORDS):
                cur[k] = sanitize_sentinel(raw[k])

            # Write this rank's own row immediately.
            store_global_u32x4(
                out
                + ((Int64(rank) * total_rows + g_row) * self.fragments + tid)
                * FRAGMENT_BYTES,
                [cur[k] for k in range(WORDS)],
            )

            for h in cutlass.range_constexpr(W - 1):
                store_fragment_ring(
                    dst_peer + self.ring_slot(generation, Int32(h), row, tid),
                    [cur[k] for k in range(WORDS)],
                )
                poll_i32_no_reset(
                    mailbox + self.ring_slot(generation, Int32(h), row, tid),
                    words,
                )
                src = ((rank + 1 + h) % W) if is_ccw else ((rank + W - 1 - h) % W)
                store_global_u32x4(
                    out
                    + ((Int64(src) * total_rows + g_row) * self.fragments + tid)
                    * FRAGMENT_BYTES,
                    [words[k] for k in range(WORDS)],
                )
                for k in cutlass.range_constexpr(WORDS):
                    cur[k] = words[k]

            # Deferred sentinel reset.
            for h in cutlass.range_constexpr(W - 1):
                store_fragment_ring(
                    mailbox + self.ring_slot(generation, Int32(h), row, tid),
                    [sentinel] * WORDS,
                )

            cute.arch.barrier()
            if tid == 0:
                store_u32(
                    generation_address,
                    Uint32((generation + 1) % LAMPORT_GENERATIONS),
                )
            row += ctas


class DirectReduceScatterRows:
    """1-hop push-based Lamport BF16 ReduceScatter along dim 0 (FP32 accum)."""

    def __init__(
        self,
        hidden: int,
        world: int,
        capacity: int,
        slot_base: int = 0,
    ):
        assert hidden % VEC == 0
        self.hidden = hidden
        self.fragments = hidden // VEC
        assert self.fragments <= 1024
        self.world = world
        self.capacity = capacity
        self.slot_base = slot_base

    def mailbox_bytes(self) -> int:
        return (
            LAMPORT_GENERATIONS
            * self.world
            * self.capacity
            * self.fragments
            * FRAGMENT_BYTES
        )

    @cute.jit
    def slot(
        self, generation: Int32, source: Int32, row: Int32, fragment: Int32
    ) -> Int64:
        return self.slot_base + (
            ((Int64(generation) * self.world + source) * self.capacity + row)
            * self.fragments
            + fragment
        ) * FRAGMENT_BYTES

    @cute.jit
    def __call__(
        self,
        x: Int64,
        out: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        rows: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(x, out, peers, generations, rank, rows).launch(
            grid=(ctas, 1, 1), block=[self.fragments, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        out: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        rows: Int32,
    ):
        W = self.world
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        mailbox = load_u64(peers + Int64(rank) * 8)
        sentinel = Uint32(NEGATIVE_ZERO_BF16_PAIR)

        while row < rows:
            generation_address = generations + Int64(row) * 4
            generation = load_s32(generation_address)

            # Push every peer's chunk without waiting.
            for h in cutlass.range_constexpr(W - 1):
                dst = (rank + h + 1) % W
                dst_peer = load_u64(peers + Int64(dst) * 8)
                frag = load_fragment(
                    x + ((Int64(dst) * rows + row) * self.fragments + tid) * FRAGMENT_BYTES
                )
                clean = [sanitize_negative_zero_u32(w) for w in frag]
                store_fragment_ring(
                    dst_peer + self.slot(generation, rank, row, tid),
                    clean,
                )

            # Accumulate local + peer chunks in FP32.
            own = load_fragment(
                x + ((Int64(rank) * rows + row) * self.fragments + tid) * FRAGMENT_BYTES
            )
            acc = unpack(own)
            words = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)
            for h in cutlass.range_constexpr(W - 1):
                src = (rank + W - (h + 1)) % W
                poll_no_reset(
                    mailbox + self.slot(generation, src, row, tid),
                    words,
                )
                in_f = unpack([words[k] for k in range(WORDS)])
                acc = [acc[i] + in_f[i] for i in range(VEC)]

            packed = [pack_bf16x2(acc[2 * k], acc[2 * k + 1]) for k in range(WORDS)]
            store_global_u32x4(
                out + (Int64(row) * self.fragments + tid) * FRAGMENT_BYTES,
                packed,
            )

            # Deferred sentinel reset.
            for h in cutlass.range_constexpr(W - 1):
                src = (rank + W - (h + 1)) % W
                store_fragment_ring(
                    mailbox + self.slot(generation, src, row, tid),
                    [sentinel] * WORDS,
                )

            cute.arch.barrier()
            if tid == 0:
                store_u32(
                    generation_address,
                    Uint32((generation + 1) % LAMPORT_GENERATIONS),
                )
            row += ctas


class RingReduceScatterRows:
    """Coalesced unidirectional push-ring Lamport BF16 ReduceScatter along dim 0.

    Zero shared memory, `W - 1` hops along `rank -> (rank + 1) % W`.
    """

    def __init__(
        self,
        hidden: int,
        world: int,
        capacity: int,
        slot_base: int = 0,
    ):
        assert hidden % VEC == 0
        assert 2 < world <= 16
        self.hidden = hidden
        self.fragments = hidden // VEC
        assert self.fragments <= 1024
        self.world = world
        self.capacity = capacity
        self.slot_base = slot_base
        self.hops = world - 1

    def mailbox_bytes(self) -> int:
        return (
            LAMPORT_GENERATIONS
            * self.hops
            * self.capacity
            * self.fragments
            * FRAGMENT_BYTES
        )

    @cute.jit
    def ring_slot(
        self, generation: Int32, hop: Int32, row: Int32, fragment: Int32
    ) -> Int64:
        return self.slot_base + (
            ((Int64(generation) * self.hops + hop) * self.capacity + row)
            * self.fragments
            + fragment
        ) * FRAGMENT_BYTES

    @cute.jit
    def __call__(
        self,
        x: Int64,
        out: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        rows: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(x, out, peers, generations, rank, rows).launch(
            grid=(ctas, 1, 1), block=[self.fragments, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        out: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        rows: Int32,
    ):
        W = self.world
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        mailbox = load_u64(peers + Int64(rank) * 8)
        next_peer = load_u64(peers + Int64((rank + 1) % W) * 8)
        sentinel = Uint32(NEGATIVE_ZERO_BF16_PAIR)

        while row < rows:
            generation_address = generations + Int64(row) * 4
            generation = load_s32(generation_address)

            c0 = (rank + W - 1) % W
            raw0 = load_fragment(
                x + ((Int64(c0) * rows + row) * self.fragments + tid) * FRAGMENT_BYTES
            )
            cur = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)
            words = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)
            for k in cutlass.range_constexpr(WORDS):
                cur[k] = sanitize_negative_zero_u32(raw0[k])

            for h in cutlass.range_constexpr(W - 1):
                store_fragment_ring(
                    next_peer + self.ring_slot(generation, Int32(h), row, tid),
                    [cur[k] for k in range(WORDS)],
                )
                poll_no_reset(
                    mailbox + self.ring_slot(generation, Int32(h), row, tid),
                    words,
                )
                rc = (rank + 2 * W - 2 - h) % W
                loc = load_fragment(
                    x + ((Int64(rc) * rows + row) * self.fragments + tid) * FRAGMENT_BYTES
                )
                in_f = unpack([words[k] for k in range(WORDS)])
                loc_f = unpack(loc)
                summed = [in_f[i] + loc_f[i] for i in range(VEC)]
                for k in cutlass.range_constexpr(WORDS):
                    cur[k] = sanitize_negative_zero_u32(
                        pack_bf16x2(summed[2 * k], summed[2 * k + 1])
                    )

            store_global_u32x4(
                out + (Int64(row) * self.fragments + tid) * FRAGMENT_BYTES,
                [cur[k] for k in range(WORDS)],
            )

            for h in cutlass.range_constexpr(W - 1):
                store_fragment_ring(
                    mailbox + self.ring_slot(generation, Int32(h), row, tid),
                    [sentinel] * WORDS,
                )

            cute.arch.barrier()
            if tid == 0:
                store_u32(
                    generation_address,
                    Uint32((generation + 1) % LAMPORT_GENERATIONS),
                )
            row += ctas


class DirectAllGatherHsMeta:
    """Single-pass, single-RTT 1-hop Lamport AllGather fusing
    (hidden_states [S, H] BF16, topk_weights [S, topk] FP32, topk_ids [S, topk] INT32).

    Launches `fragments + 4` threads per CTA (e.g. 644 threads for H=5120):
      * tid in [0, fragments): coalesced 16-byte BF16 hidden_states fragments.
      * tid in [fragments, fragments+2): topk_weights (up to 8 FP32 words).
      * tid in [fragments+2, fragments+4): topk_ids (up to 8 INT32 words).
    Eliminates pack/unpack kernels and the 2nd cross-socket RTT on small decode batches.
    """

    def __init__(
        self,
        hs_fragments: int,
        world: int,
        capacity: int,
        topk: int = 6,
    ):
        assert 1 <= topk <= 8
        assert hs_fragments + 4 <= 1024
        self.hs_fragments = hs_fragments
        self.total_fragments = hs_fragments + 4
        self.world = world
        self.capacity = capacity
        self.topk = topk

    def mailbox_bytes(self) -> int:
        return (
            LAMPORT_GENERATIONS
            * self.world
            * self.capacity
            * self.total_fragments
            * FRAGMENT_BYTES
        )

    @cute.jit
    def slot(
        self, generation: Int32, source: Int32, row: Int32, fragment: Int32
    ) -> Int64:
        return (
            ((Int64(generation) * self.world + source) * self.capacity + row)
            * self.total_fragments
            + fragment
        ) * FRAGMENT_BYTES

    @cute.jit
    def __call__(
        self,
        hs_local: Int64,
        tw_local: Int64,
        tid_local: Int64,
        hs_out: Int64,
        tw_out: Int64,
        tid_out: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        rows: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            hs_local,
            tw_local,
            tid_local,
            hs_out,
            tw_out,
            tid_out,
            peers,
            generations,
            rank,
            rows,
        ).launch(
            grid=(ctas, 1, 1), block=[self.total_fragments, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        hs_local: Int64,
        tw_local: Int64,
        tid_local: Int64,
        hs_out: Int64,
        tw_out: Int64,
        tid_out: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        rows: Int32,
    ):
        world = self.world
        hf = self.hs_fragments
        tk = self.topk
        tid, _, _ = cute.arch.thread_idx()
        unit, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        mailbox = load_u64(peers + Int64(rank) * 8)
        sentinel = Uint32(NEGATIVE_ZERO_F32_BITS)
        smem = cutlass.utils.SmemAllocator()
        s_src_active = smem.allocate_tensor(
            Int32, cute.make_layout(1), byte_alignment=16
        )

        while unit < rows * (world - 1):
            row = unit // (world - 1)
            hop = unit % (world - 1) + 1
            generation_address = generations + Int64(unit) * 4
            generation = load_s32(generation_address)
            destination = load_u64(peers + Int64((rank + hop) % world) * 8)
            source = (rank + world - hop) % world
            my_active = load_s32(tid_local + Int64(row) * tk * 4) >= Int32(0)

            # Phase 1: push hs (only if local row active) & meta in parallel
            # (zero extra RTT for active rows; skips 5.5 KB PCIe/xGMI push on
            # idle-DP dummy rows where topk_ids[0] == -1).
            if tid < hf:
                if my_active:
                    words = load_fragment(
                        hs_local + (Int64(row) * hf + tid) * FRAGMENT_BYTES
                    )
                    clean = [sanitize_sentinel(w) for w in words]
                    store_fragment_ring(
                        destination + self.slot(generation, rank, row, tid),
                        clean,
                    )
                    if hop == 1:
                        store_global_u32x4(
                            hs_out
                            + ((Int64(rank) * rows + row) * hf + tid)
                            * FRAGMENT_BYTES,
                            clean,
                        )
            else:
                meta_lane = tid - hf  # 0,1 = tw; 2,3 = tid
                is_id = meta_lane >= 2
                base_k = (meta_lane % 2) * 4
                src_base = (tid_local if is_id else tw_local) + (Int64(row) * tk) * 4
                out_base = tid_out if is_id else tw_out
                send_w = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)
                for k in cutlass.range_constexpr(WORDS):
                    idx_k = base_k + k
                    if idx_k < tk:
                        val = Uint32(load_s32(src_base + Int64(idx_k) * 4))
                        send_w[k] = sanitize_sentinel(val)
                    else:
                        send_w[k] = Uint32(0)
                store_fragment_ring(
                    destination + self.slot(generation, rank, row, tid),
                    [send_w[k] for k in range(WORDS)],
                )
                if hop == 1:
                    own_row_base = out_base + ((Int64(rank) * rows + row) * tk) * 4
                    for k in cutlass.range_constexpr(WORDS):
                        idx_k = base_k + k
                        if idx_k < tk:
                            store_u32(own_row_base + Int64(idx_k) * 4, send_w[k])
                in_words = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)
                poll_i32_no_reset(
                    mailbox + self.slot(generation, source, row, tid),
                    in_words,
                )
                if meta_lane == 2:
                    s_src_active[0] = (
                        Int32(1) if Int32(in_words[0]) >= Int32(0) else Int32(0)
                    )
                src_row_base = out_base + ((Int64(source) * rows + row) * tk) * 4
                for k in cutlass.range_constexpr(WORDS):
                    idx_k = base_k + k
                    if idx_k < tk:
                        store_u32(src_row_base + Int64(idx_k) * 4, in_words[k])
                store_fragment_ring(
                    mailbox + self.slot(generation, source, row, tid),
                    [sentinel] * WORDS,
                )

            # Phase 2: receive hs only if source row is active (deadlock-free:
            # source pushed hs iff source's tid[0] >= 0 == s_src_active[0]).
            cute.arch.barrier()
            if tid < hf and s_src_active[0] != Int32(0):
                in_words = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)
                poll_i32_no_reset(
                    mailbox + self.slot(generation, source, row, tid),
                    in_words,
                )
                store_global_u32x4(
                    hs_out
                    + ((Int64(source) * rows + row) * hf + tid) * FRAGMENT_BYTES,
                    [in_words[k] for k in range(WORDS)],
                )
                store_fragment_ring(
                    mailbox + self.slot(generation, source, row, tid),
                    [sentinel] * WORDS,
                )

            cute.arch.barrier()
            if tid == 0:
                store_u32(
                    generation_address,
                    Uint32((generation + 1) % LAMPORT_GENERATIONS),
                )
            unit += ctas


@cache
def _direct_ag_hs_meta_kernel(
    device_index: int, hs_fragments: int, world: int, capacity: int, topk: int
):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            DirectAllGatherHsMeta(hs_fragments, world, capacity, topk),
            *(Int64(0),) * 8,
            Int32(0),
            Int32(1),
            Int32(1),
            make_fake_stream(),
        )


class AmpereRowAllGatherHsMeta:
    """Single-RTT fused Lamport AllGather for (hs, topk_weights, topk_ids)."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        hidden: int,
        capacity: int,
        device: torch.device,
        topk: int = 6,
    ):
        assert hidden % VEC == 0
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.hidden = hidden
        self.hs_fragments = hidden // VEC
        self.capacity = capacity
        self.topk = topk
        max_ctas = int(os.environ.get("VLLM_DSV41_EP_DIRECT_AG_MAX_CTAS", "30"))
        self.ctas = min(current_platform.num_compute_units(device.index), max_ctas)
        self.kernel = _direct_ag_hs_meta_kernel(
            device.index, self.hs_fragments, self.world, capacity, topk
        )
        nbytes = DirectAllGatherHsMeta(
            self.hs_fragments, self.world, capacity, topk
        ).mailbox_bytes()
        self.mailbox = symm_mem.empty(nbytes // 4, dtype=torch.int32, device=device)
        handle = symm_mem.rendezvous(self.mailbox, group)
        self.peers = torch.tensor(
            handle.buffer_ptrs, dtype=torch.int64, device=device
        )
        self.mailbox.fill_(torch.iinfo(torch.int32).min)
        self.generations = torch.zeros(
            capacity * (self.world - 1), dtype=torch.int32, device=device
        )
        torch.accelerator.synchronize()
        dist.barrier(group=group)

    def supports(
        self,
        hs: torch.Tensor,
        tw: torch.Tensor,
        tid: torch.Tensor,
    ) -> bool:
        if (
            hs.dim() != 2
            or tw.dim() != 2
            or tid.dim() != 2
            or hs.dtype != torch.bfloat16
            or tw.dtype != torch.float32
            or tid.dtype != torch.int32
            or hs.shape[1] != self.hidden
            or tw.shape[1] != self.topk
            or tid.shape[1] != self.topk
            or hs.shape[0] != tw.shape[0]
            or hs.shape[0] != tid.shape[0]
        ):
            return False
        rows = hs.shape[0]
        return (
            0 < rows <= self.capacity
            and hs.is_contiguous()
            and tw.is_contiguous()
            and tid.is_contiguous()
            and hs.data_ptr() % FRAGMENT_BYTES == 0
        )

    def __call__(
        self,
        hs: torch.Tensor,
        tw: torch.Tensor,
        tid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = hs.shape[0]
        out_hs = hs.new_empty((self.world * rows, self.hidden))
        out_tw = tw.new_empty((self.world * rows, self.topk))
        out_tid = tid.new_empty((self.world * rows, self.topk))
        self.kernel(
            Int64(hs.data_ptr()),
            Int64(tw.data_ptr()),
            Int64(tid.data_ptr()),
            Int64(out_hs.data_ptr()),
            Int64(out_tw.data_ptr()),
            Int64(out_tid.data_ptr()),
            Int64(self.peers.data_ptr()),
            Int64(self.generations.data_ptr()),
            Int32(self.rank),
            Int32(rows),
            Int32(min(rows * (self.world - 1), self.ctas)),
            current_cu_stream(),
        )
        return out_hs, out_tw, out_tid


@cache
def _direct_ag_kernel(
    device_index: int, fragments: int, world: int, capacity: int, slot_base: int
):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            DirectAllGatherRows(fragments, world, capacity, slot_base),
            *(Int64(0),) * 4,
            Int32(0),
            Int32(1),
            Int32(1),
            make_fake_stream(),
        )


@cache
def _ring_ag_kernel(
    device_index: int, fragments: int, world: int, capacity: int, slot_base: int
):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            RingAllGatherRows(fragments, world, capacity, slot_base),
            *(Int64(0),) * 4,
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(1),
            make_fake_stream(),
        )


class RingInt8ReduceScatterRows:
    """Bidirectional 5-hop Lamport Block-32 INT8 ReduceScatter along dim 0.

    320 threads/CTA for H=5120 (16 elems/thread; 2 threads = 32-elem group via 1
    butterfly shuffle). Even rows push clockwise, odd rows push counter-clockwise.
    Payload: 340 * 16B = 5,440 B/row (1.88x smaller than BF16; rel_l2 ~0.0065-0.009).
    Supports zero-copy tiling via `(total_rows, row_off)`.
    """

    def __init__(self, hidden: int, world: int, capacity: int):
        assert hidden % 32 == 0 and (hidden // 32) % 8 == 0
        assert 2 < world <= 16
        self.hidden = hidden
        self.world = world
        self.capacity = capacity
        self.hops = world - 1
        self.data_frags = hidden // 16
        self.num_groups = hidden // 32
        self.scale_frags = self.num_groups // 8
        self.total_frags = self.data_frags + self.scale_frags

    def mailbox_bytes(self) -> int:
        return (
            LAMPORT_GENERATIONS
            * self.hops
            * self.capacity
            * self.total_frags
            * FRAGMENT_BYTES
        )

    @cute.jit
    def ring_slot(
        self, gen: Int32, hop: Int32, row: Int32, frag: Int32
    ) -> Int64:
        return (
            ((Int64(gen) * self.hops + hop) * self.capacity + row)
            * self.total_frags
            + frag
        ) * FRAGMENT_BYTES

    @cute.jit
    def __call__(
        self,
        x: Int64,
        out: Int64,
        add_in: Int64,
        peers: Int64,
        gens: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x,
            out,
            add_in,
            peers,
            gens,
            rank,
            rows,
            total_rows,
            row_off,
        ).launch(grid=(ctas, 1, 1), block=[self.data_frags, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        out: Int64,
        add_in: Int64,
        peers: Int64,
        gens: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
    ):
        W = self.world
        DF = self.data_frags
        SF = self.scale_frags
        NG = self.num_groups
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        mailbox = load_u64(peers + Int64(rank) * 8)
        next_peer_cw = load_u64(peers + Int64((rank + 1) % W) * 8)
        next_peer_ccw = load_u64(peers + Int64((rank + W - 1) % W) * 8)
        sent = Uint32(SENT_I8)

        smem = cutlass.utils.SmemAllocator()
        s_scales = smem.allocate_tensor(
            Float32, cute.make_layout(NG), byte_alignment=16
        )
        s_sfrags = smem.allocate_tensor(
            Uint32, cute.make_layout(SF * WORDS), byte_alignment=16
        )
        cur_f = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        in_w = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)

        while row < rows:
            is_ccw = (row & 1) == 1
            dst_peer = next_peer_ccw if is_ccw else next_peer_cw
            g_row = row_off + row
            gen_addr = gens + Int64(row) * 4
            gen = load_s32(gen_addr)

            c0 = ((rank + 1) % W) if is_ccw else ((rank + W - 1) % W)
            base0 = (
                x
                + ((Int64(c0) * total_rows + g_row) * (DF * 2) + Int64(tid) * 2)
                * FRAGMENT_BYTES
            )
            f0 = unpack(load_fragment(base0))
            f1 = unpack(load_fragment(base0 + FRAGMENT_BYTES))
            for i in cutlass.range_constexpr(8):
                cur_f[i] = f0[i]
                cur_f[8 + i] = f1[i]

            for h in cutlass.range_constexpr(W - 1):
                amax = Float32(0.0)
                for i in cutlass.range_constexpr(16):
                    v = cur_f[i]
                    av = v if v >= Float32(0.0) else -v
                    amax = av if av > amax else amax
                peer_amax = cute.arch.shuffle_sync_bfly(amax, offset=1)
                g_amax = peer_amax if peer_amax > amax else amax
                sc_raw = g_amax * Float32(1.0 / 127.0)
                sc = sc_raw if sc_raw > Float32(1e-12) else Float32(1e-12)
                sc_bf16_u32 = pack_bf16x2(sc, sc)
                sc_q = unpack([sc_bf16_u32, Uint32(0), Uint32(0), Uint32(0)])[0]
                inv_sc = Float32(1.0) / sc_q

                q0 = pack_i8x4(cur_f[0], cur_f[1], cur_f[2], cur_f[3], inv_sc)
                q1 = pack_i8x4(cur_f[4], cur_f[5], cur_f[6], cur_f[7], inv_sc)
                q2 = pack_i8x4(cur_f[8], cur_f[9], cur_f[10], cur_f[11], inv_sc)
                q3 = pack_i8x4(cur_f[12], cur_f[13], cur_f[14], cur_f[15], inv_sc)
                store_fragment_ring(
                    dst_peer + self.ring_slot(gen, Int32(h), row, tid),
                    [q0, q1, q2, q3],
                )

                if (tid & 1) == 0:
                    s_scales[tid >> 1] = sc_q
                cute.arch.barrier()
                if tid < SF:
                    gbase = tid * 8
                    w0 = pack_bf16x2(s_scales[gbase + 0], s_scales[gbase + 1])
                    w1 = pack_bf16x2(s_scales[gbase + 2], s_scales[gbase + 3])
                    w2 = pack_bf16x2(s_scales[gbase + 4], s_scales[gbase + 5])
                    w3 = pack_bf16x2(s_scales[gbase + 6], s_scales[gbase + 7])
                    store_fragment_ring(
                        dst_peer + self.ring_slot(gen, Int32(h), row, DF + tid),
                        [w0, w1, w2, w3],
                    )
                    poll_i8_no_reset(
                        mailbox + self.ring_slot(gen, Int32(h), row, DF + tid),
                        in_w,
                    )
                    for k in cutlass.range_constexpr(WORDS):
                        s_sfrags[tid * WORDS + k] = in_w[k]

                poll_i8_no_reset(
                    mailbox + self.ring_slot(gen, Int32(h), row, tid), in_w
                )
                cute.arch.barrier()

                grp = tid >> 1
                sfrag_idx = grp >> 3
                lane_in_frag = grp & 7
                sw = s_sfrags[sfrag_idx * WORDS + (lane_in_frag >> 1)]
                in_sc_pair = unpack([sw, Uint32(0), Uint32(0), Uint32(0)])
                in_sc = (
                    in_sc_pair[0] if (lane_in_frag & 1) == 0 else in_sc_pair[1]
                )

                rc = ((rank + 2 + h) % W) if is_ccw else ((rank + 2 * W - 2 - h) % W)
                lbase = (
                    x
                    + ((Int64(rc) * total_rows + g_row) * (DF * 2) + Int64(tid) * 2)
                    * FRAGMENT_BYTES
                )
                lf0 = unpack(load_fragment(lbase))
                lf1 = unpack(load_fragment(lbase + FRAGMENT_BYTES))
                d0 = unpack_i8x4(in_w[0], in_sc)
                d1 = unpack_i8x4(in_w[1], in_sc)
                d2 = unpack_i8x4(in_w[2], in_sc)
                d3 = unpack_i8x4(in_w[3], in_sc)
                for i in cutlass.range_constexpr(4):
                    cur_f[0 + i] = d0[i] + lf0[i]
                    cur_f[4 + i] = d1[i] + lf0[4 + i]
                    cur_f[8 + i] = d2[i] + lf1[i]
                    cur_f[12 + i] = d3[i] + lf1[4 + i]

            if add_in != Int64(0):
                abase = (
                    add_in
                    + (Int64(g_row) * (DF * 2) + Int64(tid) * 2) * FRAGMENT_BYTES
                )
                af0 = unpack(load_fragment(abase))
                af1 = unpack(load_fragment(abase + FRAGMENT_BYTES))
                for i in cutlass.range_constexpr(8):
                    cur_f[i] = cur_f[i] + af0[i]
                    cur_f[8 + i] = cur_f[8 + i] + af1[i]

            obase = (
                out + (Int64(g_row) * (DF * 2) + Int64(tid) * 2) * FRAGMENT_BYTES
            )
            p0 = [pack_bf16x2(cur_f[2 * k], cur_f[2 * k + 1]) for k in range(4)]
            p1 = [
                pack_bf16x2(cur_f[8 + 2 * k], cur_f[8 + 2 * k + 1])
                for k in range(4)
            ]
            store_global_u32x4(obase, p0)
            store_global_u32x4(obase + FRAGMENT_BYTES, p1)

            for h in cutlass.range_constexpr(W - 1):
                store_fragment_ring(
                    mailbox + self.ring_slot(gen, Int32(h), row, tid),
                    [sent] * WORDS,
                )
                if tid < SF:
                    store_fragment_ring(
                        mailbox + self.ring_slot(gen, Int32(h), row, DF + tid),
                        [sent] * WORDS,
                    )

            cute.arch.barrier()
            if tid == 0:
                store_u32(gen_addr, Uint32((gen + 1) % LAMPORT_GENERATIONS))
            row += ctas

@cache
def _ring_int8_rs_kernel(device_index: int, hidden: int, world: int, capacity: int):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            RingInt8ReduceScatterRows(hidden, world, capacity),
            *(Int64(0),) * 5,
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(1),
            make_fake_stream(),
        )


def _optimal_ring_ctas(rows: int, max_ctas: int) -> int:
    """Cap SM80 PCIe ring CTAs to avoid cross-socket credit contention."""
    if rows >= 32:
        return min(6, max_ctas)
    return min(rows, max_ctas)


@cute.jit
def _token_active_mask_ep6(
    topk_ids_all: Int64,
    tok_idx: Int64,
    topk: Int32,
    placement_mode: Int32,
) -> Int32:
    """Return 6-bit mask of which EP=6 ranks have >=1 routed expert for tok_idx.
    placement_mode:
      0 -> dense fallback (0x3F for non-padding tokens, 0 for padding tokens)
      1 -> round_robin (owner = eid % 6)
      2 -> linear 384/6 (owner = eid >> 6)
    """
    mask = Int32(0x3F)
    if topk_ids_all != Int64(0):
        base = topk_ids_all + tok_idx * Int64(topk) * 4
        e0 = load_s32(base)
        if e0 < Int32(0):
            mask = Int32(0)
        elif placement_mode == Int32(1):
            m1 = Int32(0)
            for k in cutlass.range_constexpr(6):
                if Int32(k) < topk:
                    eid = load_s32(base + Int64(k) * 4)
                    if eid >= Int32(0):
                        owner = eid % Int32(6)
                        m1 = m1 | (Int32(1) << owner)
            mask = m1
        elif placement_mode == Int32(2):
            m2 = Int32(0)
            for k in cutlass.range_constexpr(6):
                if Int32(k) < topk:
                    eid = load_s32(base + Int64(k) * 4)
                    if eid >= Int32(0):
                        owner = eid >> Int32(6)
                        if owner < Int32(6):
                            m2 = m2 | (Int32(1) << owner)
            mask = m2
        elif placement_mode >= Int32(3):
            m3 = Int32(0)
            for k in cutlass.range_constexpr(6):
                if Int32(k) < topk:
                    eid = load_s32(base + Int64(k) * 4)
                    if eid >= Int32(0):
                        owner = eid // placement_mode
                        if owner < Int32(6):
                            m3 = m3 | (Int32(1) << owner)
            mask = m3
    return mask


class DirectInt8ReduceScatterRows:
    """1-hop Direct Block-32 INT8 ReduceScatter along dim 0 (zero multi-hop ring).

    320 threads/CTA for H=5120 (16 elems/thread; 2 threads = 32-elem group via 1
    butterfly shuffle). Payload: 340 * 16B = 5,440 B/row (1.88x smaller than BF16;
    rel_l2 ~0.0061, 2.5x more accurate than official FP8 E4M3). Supports zero-copy
    tiling via `(total_rows, row_off)`.
    """

    def __init__(self, hidden: int, world: int, capacity: int):
        assert hidden % 32 == 0 and (hidden // 32) % 8 == 0
        assert 2 <= world <= 16
        self.hidden = hidden
        self.world = world
        self.capacity = capacity
        self.data_frags = hidden // 16
        self.num_groups = hidden // 32
        self.scale_frags = self.num_groups // 8
        self.total_frags = self.data_frags + self.scale_frags

    def mailbox_bytes(self) -> int:
        return (
            LAMPORT_GENERATIONS
            * self.world
            * self.capacity
            * self.total_frags
            * FRAGMENT_BYTES
        )

    @cute.jit
    def slot(
        self, gen: Int32, src: Int32, row: Int32, frag: Int32
    ) -> Int64:
        return (
            ((Int64(gen) * self.world + src) * self.capacity + row)
            * self.total_frags
            + frag
        ) * FRAGMENT_BYTES

    @cute.jit
    def __call__(
        self,
        x: Int64,
        out: Int64,
        add_in: Int64,
        peers: Int64,
        gens: Int64,
        topk_ids_all: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
        topk: Int32,
        placement_mode: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x,
            out,
            add_in,
            peers,
            gens,
            topk_ids_all,
            rank,
            rows,
            total_rows,
            row_off,
            topk,
            placement_mode,
        ).launch(grid=(ctas, 1, 1), block=[self.data_frags, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        out: Int64,
        add_in: Int64,
        peers: Int64,
        gens: Int64,
        topk_ids_all: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
        topk: Int32,
        placement_mode: Int32,
    ):
        W = self.world
        DF = self.data_frags
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        lane = tid & 31
        base_lane = lane & 16
        sfrag_idx = tid >> 4
        grp_in_frag = (lane & 15) >> 1
        w_idx = grp_in_frag >> 1
        mailbox = load_u64(peers + Int64(rank) * 8)
        sent = Uint32(SENT_I8)

        acc = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        in_w = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)

        while row < rows:
            g_row = row_off + row
            gen_addr = gens + Int64(row) * 4
            gen = load_s32(gen_addr)

            for h in cutlass.range_constexpr(W - 1):
                dst = (rank + h + 1) % W
                dst_active = topk_ids_all == Int64(0)
                if not dst_active:
                    if W == 6 and placement_mode != Int32(0):
                        dmask = _token_active_mask_ep6(
                            topk_ids_all,
                            Int64(dst) * total_rows + g_row,
                            topk,
                            placement_mode,
                        )
                        dst_active = ((dmask >> rank) & Int32(1)) != Int32(0)
                    else:
                        dst_active = (
                            load_s32(
                                topk_ids_all
                                + (Int64(dst) * total_rows + g_row) * topk * 4
                            )
                            >= Int32(0)
                        )
                if dst_active:
                    dst_peer = load_u64(peers + Int64(dst) * 8)
                    base = (
                        x
                        + ((Int64(dst) * total_rows + g_row) * (DF * 2) + Int64(tid) * 2)
                        * FRAGMENT_BYTES
                    )
                    f0 = unpack(load_fragment(base))
                    f1 = unpack(load_fragment(base + FRAGMENT_BYTES))
                    amax = Float32(0.0)
                    for i in cutlass.range_constexpr(8):
                        v0 = f0[i]
                        a0 = v0 if v0 >= Float32(0.0) else -v0
                        v1 = f1[i]
                        a1 = v1 if v1 >= Float32(0.0) else -v1
                        amax = a0 if a0 > amax else amax
                        amax = a1 if a1 > amax else amax
                    peer_amax = cute.arch.shuffle_sync_bfly(amax, offset=1)
                    g_amax = peer_amax if peer_amax > amax else amax
                    sc_raw = g_amax * Float32(1.0 / 127.0)
                    sc = sc_raw if sc_raw > Float32(1e-12) else Float32(1e-12)
                    sc_bf16_u32 = pack_bf16x2(sc, sc)
                    sc_q = unpack([sc_bf16_u32, Uint32(0), Uint32(0), Uint32(0)])[0]
                    inv_sc = Float32(1.0) / sc_q
                    q0 = pack_i8x4(f0[0], f0[1], f0[2], f0[3], inv_sc)
                    q1 = pack_i8x4(f0[4], f0[5], f0[6], f0[7], inv_sc)
                    q2 = pack_i8x4(f1[0], f1[1], f1[2], f1[3], inv_sc)
                    q3 = pack_i8x4(f1[4], f1[5], f1[6], f1[7], inv_sc)
                    store_fragment_ring(
                        dst_peer + self.slot(gen, rank, row, tid),
                        [q0, q1, q2, q3],
                    )
                    # Warp-local scale pack (16 threads = 8 groups = 1 scale frag, zero CTA barrier).
                    sc0 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 0)
                    sc1 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 2)
                    sc2 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 4)
                    sc3 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 6)
                    sc4 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 8)
                    sc5 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 10)
                    sc6 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 12)
                    sc7 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 14)
                    if (lane & 15) == 0:
                        w0 = pack_bf16x2(sc0, sc1)
                        w1 = pack_bf16x2(sc2, sc3)
                        w2 = pack_bf16x2(sc4, sc5)
                        w3 = pack_bf16x2(sc6, sc7)
                        store_fragment_ring(
                            dst_peer + self.slot(gen, rank, row, DF + sfrag_idx),
                            [w0, w1, w2, w3],
                        )

            my_mask = Int32(0xFFFF)
            if topk_ids_all != Int64(0):
                if W == 6 and placement_mode != Int32(0):
                    my_mask = _token_active_mask_ep6(
                        topk_ids_all,
                        Int64(rank) * total_rows + g_row,
                        topk,
                        placement_mode,
                    )
                else:
                    if (
                        load_s32(
                            topk_ids_all
                            + (Int64(rank) * total_rows + g_row) * topk * 4
                        )
                        < Int32(0)
                    ):
                        my_mask = Int32(0)

            if my_mask != Int32(0):
                if ((my_mask >> rank) & Int32(1)) != Int32(0):
                    obase_in = (
                        x
                        + ((Int64(rank) * total_rows + g_row) * (DF * 2) + Int64(tid) * 2)
                        * FRAGMENT_BYTES
                    )
                    of0 = unpack(load_fragment(obase_in))
                    of1 = unpack(load_fragment(obase_in + FRAGMENT_BYTES))
                    for i in cutlass.range_constexpr(8):
                        acc[i] = of0[i]
                        acc[8 + i] = of1[i]
                else:
                    for i in cutlass.range_constexpr(16):
                        acc[i] = Float32(0.0)

                for h in cutlass.range_constexpr(W - 1):
                    src = (rank + W - (h + 1)) % W
                    if ((my_mask >> src) & Int32(1)) != Int32(0):
                        sc_w0 = Uint32(0)
                        sc_w1 = Uint32(0)
                        sc_w2 = Uint32(0)
                        sc_w3 = Uint32(0)
                        if (lane & 15) == 0:
                            poll_i8_no_reset(
                                mailbox + self.slot(gen, src, row, DF + sfrag_idx), in_w
                            )
                            sc_w0 = in_w[0]
                            sc_w1 = in_w[1]
                            sc_w2 = in_w[2]
                            sc_w3 = in_w[3]
                        b0 = cute.arch.shuffle_sync(sc_w0, offset=base_lane)
                        b1 = cute.arch.shuffle_sync(sc_w1, offset=base_lane)
                        b2 = cute.arch.shuffle_sync(sc_w2, offset=base_lane)
                        b3 = cute.arch.shuffle_sync(sc_w3, offset=base_lane)
                        poll_i8_no_reset(
                            mailbox + self.slot(gen, src, row, tid), in_w
                        )
                        sw = b0 if w_idx == 0 else (b1 if w_idx == 1 else (b2 if w_idx == 2 else b3))
                        in_sc_pair = unpack([sw, Uint32(0), Uint32(0), Uint32(0)])
                        in_sc = (
                            in_sc_pair[0] if (grp_in_frag & 1) == 0 else in_sc_pair[1]
                        )
                        d0 = unpack_i8x4(in_w[0], in_sc)
                        d1 = unpack_i8x4(in_w[1], in_sc)
                        d2 = unpack_i8x4(in_w[2], in_sc)
                        d3 = unpack_i8x4(in_w[3], in_sc)
                        for i in cutlass.range_constexpr(4):
                            acc[0 + i] = acc[0 + i] + d0[i]
                            acc[4 + i] = acc[4 + i] + d1[i]
                            acc[8 + i] = acc[8 + i] + d2[i]
                            acc[12 + i] = acc[12 + i] + d3[i]

                if add_in != Int64(0):
                    abase = (
                        add_in
                        + (Int64(g_row) * (DF * 2) + Int64(tid) * 2) * FRAGMENT_BYTES
                    )
                    af0 = unpack(load_fragment(abase))
                    af1 = unpack(load_fragment(abase + FRAGMENT_BYTES))
                    for i in cutlass.range_constexpr(8):
                        acc[i] = acc[i] + af0[i]
                        acc[8 + i] = acc[8 + i] + af1[i]

                obase = (
                    out + (Int64(g_row) * (DF * 2) + Int64(tid) * 2) * FRAGMENT_BYTES
                )
                p0 = [pack_bf16x2(acc[2 * k], acc[2 * k + 1]) for k in range(4)]
                p1 = [
                    pack_bf16x2(acc[8 + 2 * k], acc[8 + 2 * k + 1])
                    for k in range(4)
                ]
                store_global_u32x4(obase, p0)
                store_global_u32x4(obase + FRAGMENT_BYTES, p1)

                for h in cutlass.range_constexpr(W - 1):
                    src = (rank + W - (h + 1)) % W
                    if ((my_mask >> src) & Int32(1)) != Int32(0):
                        store_fragment_ring(
                            mailbox + self.slot(gen, src, row, tid),
                            [sent] * WORDS,
                        )
                        if (lane & 15) == 0:
                            store_fragment_ring(
                                mailbox + self.slot(gen, src, row, DF + sfrag_idx),
                                [sent] * WORDS,
                            )
            else:
                obase = (
                    out + (Int64(g_row) * (DF * 2) + Int64(tid) * 2) * FRAGMENT_BYTES
                )
                if add_in != Int64(0):
                    abase = (
                        add_in
                        + (Int64(g_row) * (DF * 2) + Int64(tid) * 2) * FRAGMENT_BYTES
                    )
                    store_global_u32x4(obase, load_fragment(abase))
                    store_global_u32x4(
                        obase + FRAGMENT_BYTES, load_fragment(abase + FRAGMENT_BYTES)
                    )
                else:
                    z = [Uint32(0), Uint32(0), Uint32(0), Uint32(0)]
                    store_global_u32x4(obase, z)
                    store_global_u32x4(obase + FRAGMENT_BYTES, z)

            cute.arch.barrier()
            if tid == 0:
                store_u32(gen_addr, Uint32((gen + 1) % LAMPORT_GENERATIONS))
            row += ctas


class TwoTierAllGatherRows:
    """Topology-aware 2-tier Lamport AllGather for 4+2 PCIe switch EP=6 (`{0,1,2,3}` + `{4,5}`).

    Cuts cross-socket traffic by 2x (S0->S1: 4 instead of 8 shards) and 4x
    (S1->S0: 2 instead of 8 shards) by bridging cross-socket transfers once
    (0->4, 1->4, 2->5, 3->5; 4->0, 5->2) and relaying row-by-row over PIX.
    """

    def __init__(self, fragments: int, capacity: int):
        assert 0 < fragments <= 512
        self.fragments = fragments
        self.capacity = capacity
        self.world = 6
        self.threads = ((fragments + 31) // 32) * 32

    def mailbox_bytes(self) -> int:
        return (
            LAMPORT_GENERATIONS
            * self.world
            * self.capacity
            * self.fragments
            * FRAGMENT_BYTES
        )

    @cute.jit
    def slot(
        self, gen: Int32, src: Int32, row: Int32, frag: Int32
    ) -> Int64:
        return (
            ((Int64(gen) * self.world + src) * self.capacity + row)
            * self.fragments
            + frag
        ) * FRAGMENT_BYTES

    @cute.jit
    def _poll_write(
        self,
        mailbox: Int64,
        out: Int64,
        gen: Int32,
        src: Int32,
        row: Int32,
        g_row: Int32,
        total_rows: Int32,
        tid: Int32,
        in_w,
    ):
        poll_i32_no_reset(mailbox + self.slot(gen, src, row, tid), in_w)
        vals = [in_w[k] for k in range(WORDS)]
        store_global_u32x4(
            out
            + ((Int64(src) * total_rows + g_row) * self.fragments + tid)
            * FRAGMENT_BYTES,
            vals,
        )
        return vals

    @cute.jit
    def __call__(
        self,
        local: Int64,
        out: Int64,
        peers: Int64,
        gens: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            local, out, peers, gens, rank, rows, total_rows, row_off
        ).launch(grid=(ctas, 1, 1), block=[self.threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        local: Int64,
        out: Int64,
        peers: Int64,
        gens: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
    ):
        F = self.fragments
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        p0 = load_u64(peers + Int64(0) * 8)
        p1 = load_u64(peers + Int64(1) * 8)
        p2 = load_u64(peers + Int64(2) * 8)
        p3 = load_u64(peers + Int64(3) * 8)
        p4 = load_u64(peers + Int64(4) * 8)
        p5 = load_u64(peers + Int64(5) * 8)
        mailbox = load_u64(peers + Int64(rank) * 8)
        sentinel = Uint32(NEGATIVE_ZERO_F32_BITS)
        in_w = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)

        while row < rows:
            g_row = row_off + row
            gen_addr = gens + Int64(row) * 4
            gen = load_s32(gen_addr)

            if tid < F:
                raw = load_fragment(
                    local + (Int64(g_row) * F + tid) * FRAGMENT_BYTES
                )
                clean = [sanitize_sentinel(w) for w in raw]
                store_global_u32x4(
                    out
                    + ((Int64(rank) * total_rows + g_row) * F + tid)
                    * FRAGMENT_BYTES,
                    clean,
                )

                # Phase 1: simultaneous PIX + minimal cross-socket sends.
                # Alternate cross-socket bridge on odd rows (4->1, 5->3) so all 4
                # Socket-0 GPUs share relay TX evenly (5.5 copies vs 7 on 0/2).
                odd = row & Int32(1)
                if rank == 0:
                    s0 = self.slot(gen, Int32(0), row, tid)
                    store_fragment_ring(p1 + s0, clean)
                    store_fragment_ring(p2 + s0, clean)
                    store_fragment_ring(p3 + s0, clean)
                    store_fragment_ring(p4 + s0, clean)
                elif rank == 1:
                    s1 = self.slot(gen, Int32(1), row, tid)
                    store_fragment_ring(p0 + s1, clean)
                    store_fragment_ring(p2 + s1, clean)
                    store_fragment_ring(p3 + s1, clean)
                    store_fragment_ring(p4 + s1, clean)
                elif rank == 2:
                    s2 = self.slot(gen, Int32(2), row, tid)
                    store_fragment_ring(p0 + s2, clean)
                    store_fragment_ring(p1 + s2, clean)
                    store_fragment_ring(p3 + s2, clean)
                    store_fragment_ring(p5 + s2, clean)
                elif rank == 3:
                    s3 = self.slot(gen, Int32(3), row, tid)
                    store_fragment_ring(p0 + s3, clean)
                    store_fragment_ring(p1 + s3, clean)
                    store_fragment_ring(p2 + s3, clean)
                    store_fragment_ring(p5 + s3, clean)
                elif rank == 4:
                    s4 = self.slot(gen, Int32(4), row, tid)
                    store_fragment_ring(p5 + s4, clean)
                    dst4 = p0 if odd == Int32(0) else p1
                    store_fragment_ring(dst4 + s4, clean)
                else:
                    s5 = self.slot(gen, Int32(5), row, tid)
                    store_fragment_ring(p4 + s5, clean)
                    dst5 = p2 if odd == Int32(0) else p3
                    store_fragment_ring(dst5 + s5, clean)

                # Phase 2: poll bridge chunks first and relay over PIX, then remaining.
                if rank == 0:
                    if odd == Int32(0):
                        v4 = self._poll_write(mailbox, out, gen, Int32(4), row, g_row, total_rows, tid, in_w)
                        s4 = self.slot(gen, Int32(4), row, tid)
                        store_fragment_ring(p1 + s4, v4)
                        store_fragment_ring(p2 + s4, v4)
                        store_fragment_ring(p3 + s4, v4)
                        self._poll_write(mailbox, out, gen, Int32(1), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(2), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(3), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(5), row, g_row, total_rows, tid, in_w)
                    else:
                        self._poll_write(mailbox, out, gen, Int32(1), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(2), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(3), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(4), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(5), row, g_row, total_rows, tid, in_w)
                elif rank == 1:
                    if odd == Int32(1):
                        v4 = self._poll_write(mailbox, out, gen, Int32(4), row, g_row, total_rows, tid, in_w)
                        s4 = self.slot(gen, Int32(4), row, tid)
                        store_fragment_ring(p0 + s4, v4)
                        store_fragment_ring(p2 + s4, v4)
                        store_fragment_ring(p3 + s4, v4)
                        self._poll_write(mailbox, out, gen, Int32(0), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(2), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(3), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(5), row, g_row, total_rows, tid, in_w)
                    else:
                        self._poll_write(mailbox, out, gen, Int32(0), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(2), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(3), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(4), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(5), row, g_row, total_rows, tid, in_w)
                elif rank == 2:
                    if odd == Int32(0):
                        v5 = self._poll_write(mailbox, out, gen, Int32(5), row, g_row, total_rows, tid, in_w)
                        s5 = self.slot(gen, Int32(5), row, tid)
                        store_fragment_ring(p0 + s5, v5)
                        store_fragment_ring(p1 + s5, v5)
                        store_fragment_ring(p3 + s5, v5)
                        self._poll_write(mailbox, out, gen, Int32(0), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(1), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(3), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(4), row, g_row, total_rows, tid, in_w)
                    else:
                        self._poll_write(mailbox, out, gen, Int32(0), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(1), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(3), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(4), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(5), row, g_row, total_rows, tid, in_w)
                elif rank == 3:
                    if odd == Int32(1):
                        v5 = self._poll_write(mailbox, out, gen, Int32(5), row, g_row, total_rows, tid, in_w)
                        s5 = self.slot(gen, Int32(5), row, tid)
                        store_fragment_ring(p0 + s5, v5)
                        store_fragment_ring(p1 + s5, v5)
                        store_fragment_ring(p2 + s5, v5)
                        self._poll_write(mailbox, out, gen, Int32(0), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(1), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(2), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(4), row, g_row, total_rows, tid, in_w)
                    else:
                        self._poll_write(mailbox, out, gen, Int32(0), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(1), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(2), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(4), row, g_row, total_rows, tid, in_w)
                        self._poll_write(mailbox, out, gen, Int32(5), row, g_row, total_rows, tid, in_w)
                elif rank == 4:
                    v0 = self._poll_write(mailbox, out, gen, Int32(0), row, g_row, total_rows, tid, in_w)
                    store_fragment_ring(p5 + self.slot(gen, Int32(0), row, tid), v0)
                    v1 = self._poll_write(mailbox, out, gen, Int32(1), row, g_row, total_rows, tid, in_w)
                    store_fragment_ring(p5 + self.slot(gen, Int32(1), row, tid), v1)
                    self._poll_write(mailbox, out, gen, Int32(5), row, g_row, total_rows, tid, in_w)
                    self._poll_write(mailbox, out, gen, Int32(2), row, g_row, total_rows, tid, in_w)
                    self._poll_write(mailbox, out, gen, Int32(3), row, g_row, total_rows, tid, in_w)
                else:
                    v2 = self._poll_write(mailbox, out, gen, Int32(2), row, g_row, total_rows, tid, in_w)
                    store_fragment_ring(p4 + self.slot(gen, Int32(2), row, tid), v2)
                    v3 = self._poll_write(mailbox, out, gen, Int32(3), row, g_row, total_rows, tid, in_w)
                    store_fragment_ring(p4 + self.slot(gen, Int32(3), row, tid), v3)
                    self._poll_write(mailbox, out, gen, Int32(4), row, g_row, total_rows, tid, in_w)
                    self._poll_write(mailbox, out, gen, Int32(0), row, g_row, total_rows, tid, in_w)
                    self._poll_write(mailbox, out, gen, Int32(1), row, g_row, total_rows, tid, in_w)

                # Reset all 5 incoming mailbox slots off the critical path.
                for s in cutlass.range_constexpr(6):
                    if Int32(s) != rank:
                        store_fragment_ring(
                            mailbox + self.slot(gen, Int32(s), row, tid),
                            [sentinel] * WORDS,
                        )

            cute.arch.barrier()
            if tid == 0:
                store_u32(gen_addr, Uint32((gen + 1) % LAMPORT_GENERATIONS))
            row += ctas


@cache
def _two_tier_ag_kernel(device_index: int, fragments: int, capacity: int):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            TwoTierAllGatherRows(fragments, capacity),
            *(Int64(0),) * 4,
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(1),
            make_fake_stream(),
        )


class ThreePairAllGatherRows:
    """Symmetric 3-PIX-pair EP=6 AllGather ({0,1}, {2,3}, {4,5}).

    Every GPU sends exactly 5.0 copies (2 inter-pair clique + 1 PIX own + 2 PIX
    relay) with zero 2-to-1 incast, beating TwoTier by -0.70ms @ S=64 & -1.16ms @ S=96.
    """

    def __init__(self, fragments: int, capacity: int):
        self.world = 6
        self.fragments = fragments
        self.capacity = capacity
        self.threads = ((fragments + 31) // 32) * 32
        assert self.threads <= 1024

    def mailbox_bytes(self) -> int:
        return (
            LAMPORT_GENERATIONS
            * 6
            * self.capacity
            * self.fragments
            * FRAGMENT_BYTES
        )

    @cute.jit
    def slot(
        self, gen: Int32, src: Int32, row: Int32, frag: Int32
    ) -> Int64:
        return (
            ((Int64(gen) * 6 + src) * self.capacity + row) * self.fragments
            + frag
        ) * FRAGMENT_BYTES

    @cute.jit
    def _poll_write(
        self,
        mailbox: Int64,
        out: Int64,
        gen: Int32,
        src: Int32,
        row: Int32,
        g_row: Int32,
        total_rows: Int32,
        tid: Int32,
        in_w,
    ):
        poll_i32_no_reset(mailbox + self.slot(gen, src, row, tid), in_w)
        vals = [in_w[k] for k in range(WORDS)]
        store_global_u32x4(
            out
            + ((Int64(src) * total_rows + g_row) * self.fragments + tid)
            * FRAGMENT_BYTES,
            vals,
        )
        return vals

    @cute.jit
    def __call__(
        self,
        local: Int64,
        out: Int64,
        peers: Int64,
        gens: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            local, out, peers, gens, rank, rows, total_rows, row_off
        ).launch(grid=(ctas, 1, 1), block=[self.threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        local: Int64,
        out: Int64,
        peers: Int64,
        gens: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
    ):
        F = self.fragments
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        partner = rank ^ Int32(1)
        clique1 = (rank + Int32(2)) % Int32(6)
        clique2 = (rank + Int32(4)) % Int32(6)
        p_part = load_u64(peers + Int64(partner) * 8)
        p_c1 = load_u64(peers + Int64(clique1) * 8)
        p_c2 = load_u64(peers + Int64(clique2) * 8)
        mailbox = load_u64(peers + Int64(rank) * 8)
        sentinel = Uint32(NEGATIVE_ZERO_F32_BITS)
        in_w = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)

        while row < rows:
            g_row = row_off + row
            gen_addr = gens + Int64(row) * 4
            gen = load_s32(gen_addr)
            if tid < F:
                raw = load_fragment(
                    local + (Int64(g_row) * F + tid) * FRAGMENT_BYTES
                )
                clean = [sanitize_sentinel(w) for w in raw]
                store_global_u32x4(
                    out
                    + ((Int64(rank) * total_rows + g_row) * F + tid)
                    * FRAGMENT_BYTES,
                    clean,
                )
                s_own = self.slot(gen, rank, row, tid)
                # Push inter-pair clique first (higher latency), then PIX partner.
                store_fragment_ring(p_c1 + s_own, clean)
                store_fragment_ring(p_c2 + s_own, clean)
                store_fragment_ring(p_part + s_own, clean)

                self._poll_write(
                    mailbox, out, gen, partner, row, g_row, total_rows, tid, in_w
                )
                vc1 = self._poll_write(
                    mailbox, out, gen, clique1, row, g_row, total_rows, tid, in_w
                )
                store_fragment_ring(
                    p_part + self.slot(gen, clique1, row, tid), vc1
                )
                vc2 = self._poll_write(
                    mailbox, out, gen, clique2, row, g_row, total_rows, tid, in_w
                )
                store_fragment_ring(
                    p_part + self.slot(gen, clique2, row, tid), vc2
                )
                self._poll_write(
                    mailbox,
                    out,
                    gen,
                    clique1 ^ Int32(1),
                    row,
                    g_row,
                    total_rows,
                    tid,
                    in_w,
                )
                self._poll_write(
                    mailbox,
                    out,
                    gen,
                    clique2 ^ Int32(1),
                    row,
                    g_row,
                    total_rows,
                    tid,
                    in_w,
                )
                for s in cutlass.range_constexpr(6):
                    if Int32(s) != rank:
                        store_fragment_ring(
                            mailbox + self.slot(gen, Int32(s), row, tid),
                            [sentinel] * WORDS,
                        )
            cute.arch.barrier()
            if tid == 0:
                store_u32(gen_addr, Uint32((gen + 1) % LAMPORT_GENERATIONS))
            row += ctas


@cache
def _three_pair_ag_kernel(device_index: int, fragments: int, capacity: int):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            ThreePairAllGatherRows(fragments, capacity),
            *(Int64(0),) * 4,
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(1),
            make_fake_stream(),
        )


class AmpereRowTwoTierAllGather:
    """CUDA-graph-safe 2-tier / 3-pair topology-aware Lamport AllGather for EP=6."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        row_bytes: int,
        capacity: int,
        device: torch.device,
        max_ctas: int = 30,
    ):
        assert dist.get_world_size(group) == 6
        assert row_bytes % FRAGMENT_BYTES == 0
        self.world = 6
        self.rank = dist.get_rank(group)
        self.row_bytes = row_bytes
        self.capacity = capacity
        self.fragments = row_bytes // FRAGMENT_BYTES
        self.ctas = min(max_ctas, current_platform.num_compute_units(device.index))
        use_3p = os.environ.get("VLLM_DSV41_EP_THREE_PAIR", "1") == "1"
        if use_3p:
            op = ThreePairAllGatherRows(self.fragments, capacity)
            self.kernel = _three_pair_ag_kernel(device.index, self.fragments, capacity)
        else:
            op = TwoTierAllGatherRows(self.fragments, capacity)
            self.kernel = _two_tier_ag_kernel(device.index, self.fragments, capacity)
        self.mailbox = symm_mem.empty(
            op.mailbox_bytes() // 4, dtype=torch.int32, device=device
        )
        handle = symm_mem.rendezvous(self.mailbox, group)
        self.peers = torch.tensor(
            handle.buffer_ptrs, dtype=torch.int64, device=device
        )
        self.mailbox.fill_(torch.iinfo(torch.int32).min)
        self.gens = torch.zeros(capacity, dtype=torch.int32, device=device)
        torch.accelerator.synchronize()
        dist.barrier(group=group)

    def supports(self, local: torch.Tensor, out: torch.Tensor) -> bool:
        rows = local.shape[0] if local.dim() == 2 else 0
        return (
            rows > 0
            and out.dim() == 2
            and local.dtype == out.dtype
            and local.shape[1] * local.element_size() == self.row_bytes
            and out.shape == (6 * rows, local.shape[1])
            and local.is_contiguous()
            and out.is_contiguous()
            and local.data_ptr() % FRAGMENT_BYTES == 0
            and out.data_ptr() % FRAGMENT_BYTES == 0
        )

    def __call__(self, local: torch.Tensor, out: torch.Tensor) -> None:
        total_rows = local.shape[0]
        stream = current_cu_stream()
        off = 0
        while off < total_rows:
            tile = min(total_rows - off, self.capacity)
            # 8 CTAs at tile>=16 minimizes cross-socket/PIX posted-write credit stalls
            # (S=16: 1.67ms, S=32: 2.87ms vs 3.34ms@32, S=64: 5.18ms vs 6.14ms@32)
            # and leaves 118/126 SMs free for overlapped shared_experts.
            ctas = min(8, self.ctas) if tile >= 16 else min(tile, self.ctas)
            self.kernel(
                Int64(local.data_ptr()),
                Int64(out.data_ptr()),
                Int64(self.peers.data_ptr()),
                Int64(self.gens.data_ptr()),
                Int32(self.rank),
                Int32(tile),
                Int32(total_rows),
                Int32(off),
                Int32(ctas),
                stream,
            )
            off += tile


class DirectInt8AllGatherHsMeta:
    """Zero-barrier 1-hop Block-32 INT8+Meta Lamport AllGather for EP=6 (`S=4..15`).

    Fuses BF16->INT8 block-32 quant, (topk_weights, topk_ids) metadata gather,
    1-hop Lamport AllGather, and INT8->BF16 dequant into a single kernel launch
    (lossless verbatim BF16 for local rank's own shard, zero packed HBM traffic).
    """

    def __init__(self, hidden: int, world: int, capacity: int, topk: int = 6):
        assert hidden % 512 == 0
        assert 1 <= topk <= 8
        self.hidden = hidden
        self.world = world
        self.capacity = capacity
        self.topk = topk
        self.data_frags = hidden // 16
        self.num_groups = hidden // 32
        self.scale_frags = self.num_groups // 8
        self.total_frags = self.data_frags + self.scale_frags + 4
        self.threads = self.data_frags + 32

    def mailbox_bytes(self) -> int:
        return (
            LAMPORT_GENERATIONS
            * self.world
            * self.capacity
            * self.total_frags
            * FRAGMENT_BYTES
        )

    @cute.jit
    def slot(
        self, gen: Int32, src: Int32, row: Int32, frag: Int32
    ) -> Int64:
        return (
            ((Int64(gen) * self.world + src) * self.capacity + row)
            * self.total_frags
            + frag
        ) * FRAGMENT_BYTES

    @cute.jit
    def __call__(
        self,
        hs_local: Int64,
        tw_local: Int64,
        tid_local: Int64,
        hs_out: Int64,
        tw_out: Int64,
        tid_out: Int64,
        peers: Int64,
        gens: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            hs_local,
            tw_local,
            tid_local,
            hs_out,
            tw_out,
            tid_out,
            peers,
            gens,
            rank,
            rows,
            total_rows,
            row_off,
        ).launch(grid=(ctas, 1, 1), block=[self.threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        hs_local: Int64,
        tw_local: Int64,
        tid_local: Int64,
        hs_out: Int64,
        tw_out: Int64,
        tid_out: Int64,
        peers: Int64,
        gens: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
    ):
        W = self.world
        DF = self.data_frags
        SF = self.scale_frags
        tk = self.topk
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        lane = tid & 31
        base_lane = lane & 16
        sfrag_idx = tid >> 4
        grp_in_frag = (lane & 15) >> 1
        w_idx = grp_in_frag >> 1
        mailbox = load_u64(peers + Int64(rank) * 8)
        sent = Uint32(SENT_I8)
        in_w = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)

        while row < rows:
            g_row = row_off + row
            gen_addr = gens + Int64(row) * 4
            gen = load_s32(gen_addr)

            if tid < DF:
                lbase = (
                    hs_local
                    + (Int64(g_row) * (DF * 2) + Int64(tid) * 2) * FRAGMENT_BYTES
                )
                raw0 = load_fragment(lbase)
                raw1 = load_fragment(lbase + FRAGMENT_BYTES)
                own_base = (
                    hs_out
                    + ((Int64(rank) * total_rows + g_row) * (DF * 2) + Int64(tid) * 2)
                    * FRAGMENT_BYTES
                )
                store_global_u32x4(own_base, raw0)
                store_global_u32x4(own_base + FRAGMENT_BYTES, raw1)

                f0 = unpack(raw0)
                f1 = unpack(raw1)
                amax = Float32(0.0)
                for i in cutlass.range_constexpr(8):
                    v0 = f0[i]
                    a0 = v0 if v0 >= Float32(0.0) else -v0
                    v1 = f1[i]
                    a1 = v1 if v1 >= Float32(0.0) else -v1
                    amax = a0 if a0 > amax else amax
                    amax = a1 if a1 > amax else amax
                peer_amax = cute.arch.shuffle_sync_bfly(amax, offset=1)
                g_amax = peer_amax if peer_amax > amax else amax
                sc_raw = g_amax * Float32(1.0 / 127.0)
                sc = sc_raw if sc_raw > Float32(1e-12) else Float32(1e-12)
                sc_bf16_u32 = pack_bf16x2(sc, sc)
                sc_q = unpack([sc_bf16_u32, Uint32(0), Uint32(0), Uint32(0)])[0]
                inv_sc = Float32(1.0) / sc_q
                q0 = pack_i8x4(f0[0], f0[1], f0[2], f0[3], inv_sc)
                q1 = pack_i8x4(f0[4], f0[5], f0[6], f0[7], inv_sc)
                q2 = pack_i8x4(f1[0], f1[1], f1[2], f1[3], inv_sc)
                q3 = pack_i8x4(f1[4], f1[5], f1[6], f1[7], inv_sc)
                sc0 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 0)
                sc1 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 2)
                sc2 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 4)
                sc3 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 6)
                sc4 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 8)
                sc5 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 10)
                sc6 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 12)
                sc7 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 14)
                w0 = pack_bf16x2(sc0, sc1)
                w1 = pack_bf16x2(sc2, sc3)
                w2 = pack_bf16x2(sc4, sc5)
                w3 = pack_bf16x2(sc6, sc7)

                for h in cutlass.range_constexpr(W - 1):
                    dst = (rank + h + 1) % W
                    dst_peer = load_u64(peers + Int64(dst) * 8)
                    store_fragment_ring(
                        dst_peer + self.slot(gen, rank, row, tid),
                        [q0, q1, q2, q3],
                    )
                    if (lane & 15) == 0:
                        store_fragment_ring(
                            dst_peer + self.slot(gen, rank, row, DF + sfrag_idx),
                            [w0, w1, w2, w3],
                        )

                for h in cutlass.range_constexpr(W - 1):
                    src = (rank + W - (h + 1)) % W
                    sc_w0 = Uint32(0)
                    sc_w1 = Uint32(0)
                    sc_w2 = Uint32(0)
                    sc_w3 = Uint32(0)
                    if (lane & 15) == 0:
                        poll_i8_no_reset(
                            mailbox + self.slot(gen, src, row, DF + sfrag_idx), in_w
                        )
                        sc_w0 = in_w[0]
                        sc_w1 = in_w[1]
                        sc_w2 = in_w[2]
                        sc_w3 = in_w[3]
                    b0 = cute.arch.shuffle_sync(sc_w0, offset=base_lane)
                    b1 = cute.arch.shuffle_sync(sc_w1, offset=base_lane)
                    b2 = cute.arch.shuffle_sync(sc_w2, offset=base_lane)
                    b3 = cute.arch.shuffle_sync(sc_w3, offset=base_lane)
                    poll_i8_no_reset(
                        mailbox + self.slot(gen, src, row, tid), in_w
                    )
                    sw = b0 if w_idx == 0 else (b1 if w_idx == 1 else (b2 if w_idx == 2 else b3))
                    in_sc_pair = unpack([sw, Uint32(0), Uint32(0), Uint32(0)])
                    in_sc = in_sc_pair[0] if (grp_in_frag & 1) == 0 else in_sc_pair[1]
                    d0 = unpack_i8x4(in_w[0], in_sc)
                    d1 = unpack_i8x4(in_w[1], in_sc)
                    d2 = unpack_i8x4(in_w[2], in_sc)
                    d3 = unpack_i8x4(in_w[3], in_sc)
                    p0 = [
                        pack_bf16x2(d0[0], d0[1]),
                        pack_bf16x2(d0[2], d0[3]),
                        pack_bf16x2(d1[0], d1[1]),
                        pack_bf16x2(d1[2], d1[3]),
                    ]
                    p1 = [
                        pack_bf16x2(d2[0], d2[1]),
                        pack_bf16x2(d2[2], d2[3]),
                        pack_bf16x2(d3[0], d3[1]),
                        pack_bf16x2(d3[2], d3[3]),
                    ]
                    obase = (
                        hs_out
                        + ((Int64(src) * total_rows + g_row) * (DF * 2) + Int64(tid) * 2)
                        * FRAGMENT_BYTES
                    )
                    store_global_u32x4(obase, p0)
                    store_global_u32x4(obase + FRAGMENT_BYTES, p1)

                for h in cutlass.range_constexpr(W - 1):
                    src = (rank + W - (h + 1)) % W
                    store_fragment_ring(
                        mailbox + self.slot(gen, src, row, tid), [sent] * WORDS
                    )
                    if (lane & 15) == 0:
                        store_fragment_ring(
                            mailbox + self.slot(gen, src, row, DF + sfrag_idx),
                            [sent] * WORDS,
                        )
            elif tid < DF + 4:
                meta_lane = tid - DF
                is_id = meta_lane >= 2
                base_k = (meta_lane % 2) * 4
                src_base = (tid_local if is_id else tw_local) + (Int64(g_row) * tk) * 4
                out_base = tid_out if is_id else tw_out
                mfrag = DF + SF + meta_lane
                send_w = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)
                for k in cutlass.range_constexpr(WORDS):
                    idx_k = base_k + k
                    if idx_k < tk:
                        val = Uint32(load_s32(src_base + Int64(idx_k) * 4))
                        send_w[k] = Uint32(0x80808081) if val == sent else val
                    else:
                        send_w[k] = Uint32(0)
                own_row_base = out_base + ((Int64(rank) * total_rows + g_row) * tk) * 4
                for k in cutlass.range_constexpr(WORDS):
                    idx_k = base_k + k
                    if idx_k < tk:
                        store_u32(own_row_base + Int64(idx_k) * 4, send_w[k])
                for h in cutlass.range_constexpr(W - 1):
                    dst = (rank + h + 1) % W
                    dst_peer = load_u64(peers + Int64(dst) * 8)
                    store_fragment_ring(
                        dst_peer + self.slot(gen, rank, row, mfrag),
                        [send_w[k] for k in range(WORDS)],
                    )
                for h in cutlass.range_constexpr(W - 1):
                    src = (rank + W - (h + 1)) % W
                    poll_i8_no_reset(
                        mailbox + self.slot(gen, src, row, mfrag), in_w
                    )
                    src_row_base = out_base + ((Int64(src) * total_rows + g_row) * tk) * 4
                    for k in cutlass.range_constexpr(WORDS):
                        idx_k = base_k + k
                        if idx_k < tk:
                            store_u32(src_row_base + Int64(idx_k) * 4, in_w[k])
                for h in cutlass.range_constexpr(W - 1):
                    src = (rank + W - (h + 1)) % W
                    store_fragment_ring(
                        mailbox + self.slot(gen, src, row, mfrag), [sent] * WORDS
                    )

            cute.arch.barrier()
            if tid == 0:
                store_u32(gen_addr, Uint32((gen + 1) % LAMPORT_GENERATIONS))
            row += ctas


@cache
def _direct_int8_ag_hs_meta_kernel(
    device_index: int, hidden: int, world: int, capacity: int, topk: int
):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            DirectInt8AllGatherHsMeta(hidden, world, capacity, topk),
            *(Int64(0),) * 8,
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(1),
            make_fake_stream(),
        )


class AmpereRowDirectInt8AllGatherHsMeta:
    """CUDA-graph-safe fused 1-hop Direct Block-32 INT8+Meta AllGather."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        hidden: int,
        capacity: int,
        device: torch.device,
        topk: int = 6,
        max_ctas: int = 30,
    ):
        assert hidden % 512 == 0
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.hidden = hidden
        self.capacity = capacity
        self.topk = topk
        self.ctas = min(max_ctas, current_platform.num_compute_units(device.index))
        op = DirectInt8AllGatherHsMeta(hidden, self.world, capacity, topk)
        self.kernel = _direct_int8_ag_hs_meta_kernel(
            device.index, hidden, self.world, capacity, topk
        )
        self.mailbox = symm_mem.empty(
            op.mailbox_bytes() // 4, dtype=torch.uint32, device=device
        )
        handle = symm_mem.rendezvous(self.mailbox, group)
        self.peers = torch.tensor(
            handle.buffer_ptrs, dtype=torch.int64, device=device
        )
        self.mailbox.fill_(SENT_I8)
        self.gens = torch.zeros(capacity, dtype=torch.int32, device=device)
        torch.accelerator.synchronize()
        dist.barrier(group=group)

    def supports(
        self, hs: torch.Tensor, tw: torch.Tensor, tid: torch.Tensor
    ) -> bool:
        rows = hs.shape[0] if hs.dim() == 2 else 0
        return (
            rows > 0
            and hs.dtype == torch.bfloat16
            and hs.shape[1] == self.hidden
            and hs.is_contiguous()
            and hs.data_ptr() % FRAGMENT_BYTES == 0
            and tw.dim() == 2
            and tw.dtype == torch.float32
            and tw.shape == (rows, self.topk)
            and tw.is_contiguous()
            and tid.dim() == 2
            and tid.dtype == torch.int32
            and tid.shape == (rows, self.topk)
            and tid.is_contiguous()
        )

    def __call__(
        self, hs: torch.Tensor, tw: torch.Tensor, tid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        total_rows = hs.shape[0]
        out_hs = hs.new_empty((self.world * total_rows, self.hidden))
        out_tw = tw.new_empty((self.world * total_rows, self.topk))
        out_tid = tid.new_empty((self.world * total_rows, self.topk))
        stream = current_cu_stream()
        off = 0
        while off < total_rows:
            tile = min(total_rows - off, self.capacity)
            self.kernel(
                Int64(hs.data_ptr()),
                Int64(tw.data_ptr()),
                Int64(tid.data_ptr()),
                Int64(out_hs.data_ptr()),
                Int64(out_tw.data_ptr()),
                Int64(out_tid.data_ptr()),
                Int64(self.peers.data_ptr()),
                Int64(self.gens.data_ptr()),
                Int32(self.rank),
                Int32(tile),
                Int32(total_rows),
                Int32(off),
                Int32(min(tile, self.ctas)),
                stream,
            )
            off += tile
        return out_hs, out_tw, out_tid


class TwoTierInt8AllGatherHsMeta:
    """Fused 2-tier 4+2 Block-32 INT8+Meta Lamport AllGather for EP=6 (`{0,1,2,3}` + `{4,5}`).

    Eliminates separate `ep_quant` & `ep_dequant` kernels + 2 HBM roundtrips,
    relays raw INT8+scale bytes to PIX peers BEFORE local dequantization, and
    copies each rank's own rows verbatim in lossless BF16.
    """

    def __init__(self, hidden: int, capacity: int, topk: int = 6):
        assert hidden % 512 == 0
        assert 1 <= topk <= 8
        self.hidden = hidden
        self.world = 6
        self.capacity = capacity
        self.topk = topk
        self.data_frags = hidden // 16
        self.num_groups = hidden // 32
        self.scale_frags = self.num_groups // 8
        self.total_frags = self.data_frags + self.scale_frags + 4
        self.threads = self.data_frags + 32

    def mailbox_bytes(self) -> int:
        return (
            LAMPORT_GENERATIONS
            * self.world
            * self.capacity
            * self.total_frags
            * FRAGMENT_BYTES
        )

    @cute.jit
    def slot(
        self, gen: Int32, src: Int32, row: Int32, frag: Int32
    ) -> Int64:
        return (
            ((Int64(gen) * self.world + src) * self.capacity + row)
            * self.total_frags
            + frag
        ) * FRAGMENT_BYTES

    @cute.jit
    def _send_ds(
        self,
        dst_peer: Int64,
        gen: Int32,
        src: Int32,
        row: Int32,
        tid: Int32,
        lane: Int32,
        sfrag_idx: Int32,
        dvals,
        svals,
    ):
        DF = self.data_frags
        store_fragment_ring(dst_peer + self.slot(gen, src, row, tid), dvals)
        if (lane & 15) == 0:
            store_fragment_ring(
                dst_peer + self.slot(gen, src, row, DF + sfrag_idx), svals
            )

    @cute.jit
    def _poll_ds(
        self,
        mailbox: Int64,
        gen: Int32,
        src: Int32,
        row: Int32,
        tid: Int32,
        lane: Int32,
        sfrag_idx: Int32,
        in_w,
    ):
        DF = self.data_frags
        sc_w0 = Uint32(0)
        sc_w1 = Uint32(0)
        sc_w2 = Uint32(0)
        sc_w3 = Uint32(0)
        if (lane & 15) == 0:
            poll_i8_no_reset(
                mailbox + self.slot(gen, src, row, DF + sfrag_idx), in_w
            )
            sc_w0 = in_w[0]
            sc_w1 = in_w[1]
            sc_w2 = in_w[2]
            sc_w3 = in_w[3]
        poll_i8_no_reset(mailbox + self.slot(gen, src, row, tid), in_w)
        dvals = [in_w[0], in_w[1], in_w[2], in_w[3]]
        svals = [sc_w0, sc_w1, sc_w2, sc_w3]
        return dvals, svals

    @cute.jit
    def _dequant_write(
        self,
        hs_out: Int64,
        src: Int32,
        g_row: Int32,
        total_rows: Int32,
        tid: Int32,
        base_lane: Int32,
        grp_in_frag: Int32,
        w_idx: Int32,
        dvals,
        svals,
    ):
        DF = self.data_frags
        b0 = cute.arch.shuffle_sync(svals[0], offset=base_lane)
        b1 = cute.arch.shuffle_sync(svals[1], offset=base_lane)
        b2 = cute.arch.shuffle_sync(svals[2], offset=base_lane)
        b3 = cute.arch.shuffle_sync(svals[3], offset=base_lane)
        sw = b0 if w_idx == 0 else (b1 if w_idx == 1 else (b2 if w_idx == 2 else b3))
        in_sc_pair = unpack([sw, Uint32(0), Uint32(0), Uint32(0)])
        in_sc = in_sc_pair[0] if (grp_in_frag & 1) == 0 else in_sc_pair[1]
        d0 = unpack_i8x4(dvals[0], in_sc)
        d1 = unpack_i8x4(dvals[1], in_sc)
        d2 = unpack_i8x4(dvals[2], in_sc)
        d3 = unpack_i8x4(dvals[3], in_sc)
        p0 = [
            pack_bf16x2(d0[0], d0[1]),
            pack_bf16x2(d0[2], d0[3]),
            pack_bf16x2(d1[0], d1[1]),
            pack_bf16x2(d1[2], d1[3]),
        ]
        p1 = [
            pack_bf16x2(d2[0], d2[1]),
            pack_bf16x2(d2[2], d2[3]),
            pack_bf16x2(d3[0], d3[1]),
            pack_bf16x2(d3[2], d3[3]),
        ]
        obase = (
            hs_out
            + ((Int64(src) * total_rows + g_row) * (DF * 2) + Int64(tid) * 2)
            * FRAGMENT_BYTES
        )
        store_global_u32x4(obase, p0)
        store_global_u32x4(obase + FRAGMENT_BYTES, p1)

    @cute.jit
    def _poll_dequant(
        self,
        mailbox: Int64,
        hs_out: Int64,
        gen: Int32,
        src: Int32,
        row: Int32,
        g_row: Int32,
        total_rows: Int32,
        tid: Int32,
        lane: Int32,
        base_lane: Int32,
        sfrag_idx: Int32,
        grp_in_frag: Int32,
        w_idx: Int32,
        in_w,
    ):
        dvals, svals = self._poll_ds(
            mailbox, gen, src, row, tid, lane, sfrag_idx, in_w
        )
        self._dequant_write(
            hs_out, src, g_row, total_rows, tid, base_lane, grp_in_frag, w_idx, dvals, svals
        )

    @cute.jit
    def _poll_meta_write(
        self,
        mailbox: Int64,
        out_base: Int64,
        gen: Int32,
        src: Int32,
        row: Int32,
        g_row: Int32,
        total_rows: Int32,
        mfrag: Int32,
        base_k: Int32,
        in_w,
    ):
        tk = self.topk
        poll_i8_no_reset(mailbox + self.slot(gen, src, row, mfrag), in_w)
        vals = [in_w[k] for k in range(WORDS)]
        src_row_base = out_base + ((Int64(src) * total_rows + g_row) * tk) * 4
        for k in cutlass.range_constexpr(WORDS):
            idx_k = base_k + k
            if idx_k < tk:
                store_u32(src_row_base + Int64(idx_k) * 4, vals[k])
        return vals

    @cute.jit
    def __call__(
        self,
        hs_local: Int64,
        tw_local: Int64,
        tid_local: Int64,
        hs_out: Int64,
        tw_out: Int64,
        tid_out: Int64,
        peers: Int64,
        gens: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            hs_local,
            tw_local,
            tid_local,
            hs_out,
            tw_out,
            tid_out,
            peers,
            gens,
            rank,
            rows,
            total_rows,
            row_off,
        ).launch(grid=(ctas, 1, 1), block=[self.threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        hs_local: Int64,
        tw_local: Int64,
        tid_local: Int64,
        hs_out: Int64,
        tw_out: Int64,
        tid_out: Int64,
        peers: Int64,
        gens: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
    ):
        DF = self.data_frags
        SF = self.scale_frags
        tk = self.topk
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        lane = tid & 31
        base_lane = lane & 16
        sfrag_idx = tid >> 4
        grp_in_frag = (lane & 15) >> 1
        w_idx = grp_in_frag >> 1
        p0 = load_u64(peers + Int64(0) * 8)
        p1 = load_u64(peers + Int64(1) * 8)
        p2 = load_u64(peers + Int64(2) * 8)
        p3 = load_u64(peers + Int64(3) * 8)
        p4 = load_u64(peers + Int64(4) * 8)
        p5 = load_u64(peers + Int64(5) * 8)
        mailbox = load_u64(peers + Int64(rank) * 8)
        sent = Uint32(SENT_I8)
        in_w = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)

        while row < rows:
            g_row = row_off + row
            gen_addr = gens + Int64(row) * 4
            gen = load_s32(gen_addr)
            odd = row & Int32(1)

            if tid < DF:
                lbase = (
                    hs_local
                    + (Int64(g_row) * (DF * 2) + Int64(tid) * 2) * FRAGMENT_BYTES
                )
                raw0 = load_fragment(lbase)
                raw1 = load_fragment(lbase + FRAGMENT_BYTES)
                own_base = (
                    hs_out
                    + ((Int64(rank) * total_rows + g_row) * (DF * 2) + Int64(tid) * 2)
                    * FRAGMENT_BYTES
                )
                store_global_u32x4(own_base, raw0)
                store_global_u32x4(own_base + FRAGMENT_BYTES, raw1)

                f0 = unpack(raw0)
                f1 = unpack(raw1)
                amax = Float32(0.0)
                for i in cutlass.range_constexpr(8):
                    v0 = f0[i]
                    a0 = v0 if v0 >= Float32(0.0) else -v0
                    v1 = f1[i]
                    a1 = v1 if v1 >= Float32(0.0) else -v1
                    amax = a0 if a0 > amax else amax
                    amax = a1 if a1 > amax else amax
                peer_amax = cute.arch.shuffle_sync_bfly(amax, offset=1)
                g_amax = peer_amax if peer_amax > amax else amax
                sc_raw = g_amax * Float32(1.0 / 127.0)
                sc = sc_raw if sc_raw > Float32(1e-12) else Float32(1e-12)
                sc_bf16_u32 = pack_bf16x2(sc, sc)
                sc_q = unpack([sc_bf16_u32, Uint32(0), Uint32(0), Uint32(0)])[0]
                inv_sc = Float32(1.0) / sc_q
                q0 = pack_i8x4(f0[0], f0[1], f0[2], f0[3], inv_sc)
                q1 = pack_i8x4(f0[4], f0[5], f0[6], f0[7], inv_sc)
                q2 = pack_i8x4(f1[0], f1[1], f1[2], f1[3], inv_sc)
                q3 = pack_i8x4(f1[4], f1[5], f1[6], f1[7], inv_sc)
                sc0 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 0)
                sc1 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 2)
                sc2 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 4)
                sc3 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 6)
                sc4 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 8)
                sc5 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 10)
                sc6 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 12)
                sc7 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 14)
                dvals = [q0, q1, q2, q3]
                svals = [
                    pack_bf16x2(sc0, sc1),
                    pack_bf16x2(sc2, sc3),
                    pack_bf16x2(sc4, sc5),
                    pack_bf16x2(sc6, sc7),
                ]

                # Phase 1: simultaneous PIX + minimal cross-socket sends.
                if rank == 0:
                    self._send_ds(p1, gen, Int32(0), row, tid, lane, sfrag_idx, dvals, svals)
                    self._send_ds(p2, gen, Int32(0), row, tid, lane, sfrag_idx, dvals, svals)
                    self._send_ds(p3, gen, Int32(0), row, tid, lane, sfrag_idx, dvals, svals)
                    self._send_ds(p4, gen, Int32(0), row, tid, lane, sfrag_idx, dvals, svals)
                elif rank == 1:
                    self._send_ds(p0, gen, Int32(1), row, tid, lane, sfrag_idx, dvals, svals)
                    self._send_ds(p2, gen, Int32(1), row, tid, lane, sfrag_idx, dvals, svals)
                    self._send_ds(p3, gen, Int32(1), row, tid, lane, sfrag_idx, dvals, svals)
                    self._send_ds(p4, gen, Int32(1), row, tid, lane, sfrag_idx, dvals, svals)
                elif rank == 2:
                    self._send_ds(p0, gen, Int32(2), row, tid, lane, sfrag_idx, dvals, svals)
                    self._send_ds(p1, gen, Int32(2), row, tid, lane, sfrag_idx, dvals, svals)
                    self._send_ds(p3, gen, Int32(2), row, tid, lane, sfrag_idx, dvals, svals)
                    self._send_ds(p5, gen, Int32(2), row, tid, lane, sfrag_idx, dvals, svals)
                elif rank == 3:
                    self._send_ds(p0, gen, Int32(3), row, tid, lane, sfrag_idx, dvals, svals)
                    self._send_ds(p1, gen, Int32(3), row, tid, lane, sfrag_idx, dvals, svals)
                    self._send_ds(p2, gen, Int32(3), row, tid, lane, sfrag_idx, dvals, svals)
                    self._send_ds(p5, gen, Int32(3), row, tid, lane, sfrag_idx, dvals, svals)
                elif rank == 4:
                    self._send_ds(p5, gen, Int32(4), row, tid, lane, sfrag_idx, dvals, svals)
                    dst4 = p0 if odd == Int32(0) else p1
                    self._send_ds(dst4, gen, Int32(4), row, tid, lane, sfrag_idx, dvals, svals)
                else:
                    self._send_ds(p4, gen, Int32(5), row, tid, lane, sfrag_idx, dvals, svals)
                    dst5 = p2 if odd == Int32(0) else p3
                    self._send_ds(dst5, gen, Int32(5), row, tid, lane, sfrag_idx, dvals, svals)

                # Phase 2: poll bridge chunks -> relay raw INT8 BEFORE local dequant -> poll remaining.
                if rank == 0:
                    if odd == Int32(0):
                        d4, s4 = self._poll_ds(mailbox, gen, Int32(4), row, tid, lane, sfrag_idx, in_w)
                        self._send_ds(p1, gen, Int32(4), row, tid, lane, sfrag_idx, d4, s4)
                        self._send_ds(p2, gen, Int32(4), row, tid, lane, sfrag_idx, d4, s4)
                        self._send_ds(p3, gen, Int32(4), row, tid, lane, sfrag_idx, d4, s4)
                        self._dequant_write(hs_out, Int32(4), g_row, total_rows, tid, base_lane, grp_in_frag, w_idx, d4, s4)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(1), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(2), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(3), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(5), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                    else:
                        self._poll_dequant(mailbox, hs_out, gen, Int32(1), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(2), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(3), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(4), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(5), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                elif rank == 1:
                    if odd == Int32(1):
                        d4, s4 = self._poll_ds(mailbox, gen, Int32(4), row, tid, lane, sfrag_idx, in_w)
                        self._send_ds(p0, gen, Int32(4), row, tid, lane, sfrag_idx, d4, s4)
                        self._send_ds(p2, gen, Int32(4), row, tid, lane, sfrag_idx, d4, s4)
                        self._send_ds(p3, gen, Int32(4), row, tid, lane, sfrag_idx, d4, s4)
                        self._dequant_write(hs_out, Int32(4), g_row, total_rows, tid, base_lane, grp_in_frag, w_idx, d4, s4)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(0), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(2), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(3), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(5), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                    else:
                        self._poll_dequant(mailbox, hs_out, gen, Int32(0), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(2), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(3), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(4), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(5), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                elif rank == 2:
                    if odd == Int32(0):
                        d5, s5 = self._poll_ds(mailbox, gen, Int32(5), row, tid, lane, sfrag_idx, in_w)
                        self._send_ds(p0, gen, Int32(5), row, tid, lane, sfrag_idx, d5, s5)
                        self._send_ds(p1, gen, Int32(5), row, tid, lane, sfrag_idx, d5, s5)
                        self._send_ds(p3, gen, Int32(5), row, tid, lane, sfrag_idx, d5, s5)
                        self._dequant_write(hs_out, Int32(5), g_row, total_rows, tid, base_lane, grp_in_frag, w_idx, d5, s5)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(0), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(1), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(3), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(4), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                    else:
                        self._poll_dequant(mailbox, hs_out, gen, Int32(0), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(1), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(3), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(4), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(5), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                elif rank == 3:
                    if odd == Int32(1):
                        d5, s5 = self._poll_ds(mailbox, gen, Int32(5), row, tid, lane, sfrag_idx, in_w)
                        self._send_ds(p0, gen, Int32(5), row, tid, lane, sfrag_idx, d5, s5)
                        self._send_ds(p1, gen, Int32(5), row, tid, lane, sfrag_idx, d5, s5)
                        self._send_ds(p2, gen, Int32(5), row, tid, lane, sfrag_idx, d5, s5)
                        self._dequant_write(hs_out, Int32(5), g_row, total_rows, tid, base_lane, grp_in_frag, w_idx, d5, s5)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(0), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(1), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(2), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(4), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                    else:
                        self._poll_dequant(mailbox, hs_out, gen, Int32(0), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(1), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(2), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(4), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                        self._poll_dequant(mailbox, hs_out, gen, Int32(5), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                elif rank == 4:
                    d0, s0 = self._poll_ds(mailbox, gen, Int32(0), row, tid, lane, sfrag_idx, in_w)
                    self._send_ds(p5, gen, Int32(0), row, tid, lane, sfrag_idx, d0, s0)
                    d1, s1 = self._poll_ds(mailbox, gen, Int32(1), row, tid, lane, sfrag_idx, in_w)
                    self._send_ds(p5, gen, Int32(1), row, tid, lane, sfrag_idx, d1, s1)
                    self._dequant_write(hs_out, Int32(0), g_row, total_rows, tid, base_lane, grp_in_frag, w_idx, d0, s0)
                    self._dequant_write(hs_out, Int32(1), g_row, total_rows, tid, base_lane, grp_in_frag, w_idx, d1, s1)
                    self._poll_dequant(mailbox, hs_out, gen, Int32(5), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                    self._poll_dequant(mailbox, hs_out, gen, Int32(2), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                    self._poll_dequant(mailbox, hs_out, gen, Int32(3), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                else:
                    d2, s2 = self._poll_ds(mailbox, gen, Int32(2), row, tid, lane, sfrag_idx, in_w)
                    self._send_ds(p4, gen, Int32(2), row, tid, lane, sfrag_idx, d2, s2)
                    d3, s3 = self._poll_ds(mailbox, gen, Int32(3), row, tid, lane, sfrag_idx, in_w)
                    self._send_ds(p4, gen, Int32(3), row, tid, lane, sfrag_idx, d3, s3)
                    self._dequant_write(hs_out, Int32(2), g_row, total_rows, tid, base_lane, grp_in_frag, w_idx, d2, s2)
                    self._dequant_write(hs_out, Int32(3), g_row, total_rows, tid, base_lane, grp_in_frag, w_idx, d3, s3)
                    self._poll_dequant(mailbox, hs_out, gen, Int32(4), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                    self._poll_dequant(mailbox, hs_out, gen, Int32(0), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                    self._poll_dequant(mailbox, hs_out, gen, Int32(1), row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)

                for s in cutlass.range_constexpr(6):
                    if Int32(s) != rank:
                        store_fragment_ring(
                            mailbox + self.slot(gen, Int32(s), row, tid), [sent] * WORDS
                        )
                        if (lane & 15) == 0:
                            store_fragment_ring(
                                mailbox + self.slot(gen, Int32(s), row, DF + sfrag_idx),
                                [sent] * WORDS,
                            )
            elif tid < DF + 4:
                meta_lane = tid - DF
                is_id = meta_lane >= 2
                base_k = (meta_lane % 2) * 4
                src_base = (tid_local if is_id else tw_local) + (Int64(g_row) * tk) * 4
                out_base = tid_out if is_id else tw_out
                mfrag = DF + SF + meta_lane
                send_w = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)
                for k in cutlass.range_constexpr(WORDS):
                    idx_k = base_k + k
                    if idx_k < tk:
                        val = Uint32(load_s32(src_base + Int64(idx_k) * 4))
                        send_w[k] = Uint32(0x80808081) if val == sent else val
                    else:
                        send_w[k] = Uint32(0)
                mvals = [send_w[k] for k in range(WORDS)]
                own_row_base = out_base + ((Int64(rank) * total_rows + g_row) * tk) * 4
                for k in cutlass.range_constexpr(WORDS):
                    idx_k = base_k + k
                    if idx_k < tk:
                        store_u32(own_row_base + Int64(idx_k) * 4, mvals[k])

                if rank == 0:
                    s0 = self.slot(gen, Int32(0), row, mfrag)
                    store_fragment_ring(p1 + s0, mvals)
                    store_fragment_ring(p2 + s0, mvals)
                    store_fragment_ring(p3 + s0, mvals)
                    store_fragment_ring(p4 + s0, mvals)
                elif rank == 1:
                    s1 = self.slot(gen, Int32(1), row, mfrag)
                    store_fragment_ring(p0 + s1, mvals)
                    store_fragment_ring(p2 + s1, mvals)
                    store_fragment_ring(p3 + s1, mvals)
                    store_fragment_ring(p4 + s1, mvals)
                elif rank == 2:
                    s2 = self.slot(gen, Int32(2), row, mfrag)
                    store_fragment_ring(p0 + s2, mvals)
                    store_fragment_ring(p1 + s2, mvals)
                    store_fragment_ring(p3 + s2, mvals)
                    store_fragment_ring(p5 + s2, mvals)
                elif rank == 3:
                    s3 = self.slot(gen, Int32(3), row, mfrag)
                    store_fragment_ring(p0 + s3, mvals)
                    store_fragment_ring(p1 + s3, mvals)
                    store_fragment_ring(p2 + s3, mvals)
                    store_fragment_ring(p5 + s3, mvals)
                elif rank == 4:
                    s4 = self.slot(gen, Int32(4), row, mfrag)
                    store_fragment_ring(p5 + s4, mvals)
                    dst4 = p0 if odd == Int32(0) else p1
                    store_fragment_ring(dst4 + s4, mvals)
                else:
                    s5 = self.slot(gen, Int32(5), row, mfrag)
                    store_fragment_ring(p4 + s5, mvals)
                    dst5 = p2 if odd == Int32(0) else p3
                    store_fragment_ring(dst5 + s5, mvals)

                if rank == 0:
                    if odd == Int32(0):
                        v4 = self._poll_meta_write(mailbox, out_base, gen, Int32(4), row, g_row, total_rows, mfrag, base_k, in_w)
                        s4 = self.slot(gen, Int32(4), row, mfrag)
                        store_fragment_ring(p1 + s4, v4)
                        store_fragment_ring(p2 + s4, v4)
                        store_fragment_ring(p3 + s4, v4)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(1), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(2), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(3), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(5), row, g_row, total_rows, mfrag, base_k, in_w)
                    else:
                        self._poll_meta_write(mailbox, out_base, gen, Int32(1), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(2), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(3), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(4), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(5), row, g_row, total_rows, mfrag, base_k, in_w)
                elif rank == 1:
                    if odd == Int32(1):
                        v4 = self._poll_meta_write(mailbox, out_base, gen, Int32(4), row, g_row, total_rows, mfrag, base_k, in_w)
                        s4 = self.slot(gen, Int32(4), row, mfrag)
                        store_fragment_ring(p0 + s4, v4)
                        store_fragment_ring(p2 + s4, v4)
                        store_fragment_ring(p3 + s4, v4)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(0), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(2), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(3), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(5), row, g_row, total_rows, mfrag, base_k, in_w)
                    else:
                        self._poll_meta_write(mailbox, out_base, gen, Int32(0), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(2), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(3), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(4), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(5), row, g_row, total_rows, mfrag, base_k, in_w)
                elif rank == 2:
                    if odd == Int32(0):
                        v5 = self._poll_meta_write(mailbox, out_base, gen, Int32(5), row, g_row, total_rows, mfrag, base_k, in_w)
                        s5 = self.slot(gen, Int32(5), row, mfrag)
                        store_fragment_ring(p0 + s5, v5)
                        store_fragment_ring(p1 + s5, v5)
                        store_fragment_ring(p3 + s5, v5)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(0), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(1), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(3), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(4), row, g_row, total_rows, mfrag, base_k, in_w)
                    else:
                        self._poll_meta_write(mailbox, out_base, gen, Int32(0), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(1), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(3), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(4), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(5), row, g_row, total_rows, mfrag, base_k, in_w)
                elif rank == 3:
                    if odd == Int32(1):
                        v5 = self._poll_meta_write(mailbox, out_base, gen, Int32(5), row, g_row, total_rows, mfrag, base_k, in_w)
                        s5 = self.slot(gen, Int32(5), row, mfrag)
                        store_fragment_ring(p0 + s5, v5)
                        store_fragment_ring(p1 + s5, v5)
                        store_fragment_ring(p2 + s5, v5)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(0), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(1), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(2), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(4), row, g_row, total_rows, mfrag, base_k, in_w)
                    else:
                        self._poll_meta_write(mailbox, out_base, gen, Int32(0), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(1), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(2), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(4), row, g_row, total_rows, mfrag, base_k, in_w)
                        self._poll_meta_write(mailbox, out_base, gen, Int32(5), row, g_row, total_rows, mfrag, base_k, in_w)
                elif rank == 4:
                    v0 = self._poll_meta_write(mailbox, out_base, gen, Int32(0), row, g_row, total_rows, mfrag, base_k, in_w)
                    store_fragment_ring(p5 + self.slot(gen, Int32(0), row, mfrag), v0)
                    v1 = self._poll_meta_write(mailbox, out_base, gen, Int32(1), row, g_row, total_rows, mfrag, base_k, in_w)
                    store_fragment_ring(p5 + self.slot(gen, Int32(1), row, mfrag), v1)
                    self._poll_meta_write(mailbox, out_base, gen, Int32(5), row, g_row, total_rows, mfrag, base_k, in_w)
                    self._poll_meta_write(mailbox, out_base, gen, Int32(2), row, g_row, total_rows, mfrag, base_k, in_w)
                    self._poll_meta_write(mailbox, out_base, gen, Int32(3), row, g_row, total_rows, mfrag, base_k, in_w)
                else:
                    v2 = self._poll_meta_write(mailbox, out_base, gen, Int32(2), row, g_row, total_rows, mfrag, base_k, in_w)
                    store_fragment_ring(p4 + self.slot(gen, Int32(2), row, mfrag), v2)
                    v3 = self._poll_meta_write(mailbox, out_base, gen, Int32(3), row, g_row, total_rows, mfrag, base_k, in_w)
                    store_fragment_ring(p4 + self.slot(gen, Int32(3), row, mfrag), v3)
                    self._poll_meta_write(mailbox, out_base, gen, Int32(4), row, g_row, total_rows, mfrag, base_k, in_w)
                    self._poll_meta_write(mailbox, out_base, gen, Int32(0), row, g_row, total_rows, mfrag, base_k, in_w)
                    self._poll_meta_write(mailbox, out_base, gen, Int32(1), row, g_row, total_rows, mfrag, base_k, in_w)

                for s in cutlass.range_constexpr(6):
                    if Int32(s) != rank:
                        store_fragment_ring(
                            mailbox + self.slot(gen, Int32(s), row, mfrag), [sent] * WORDS
                        )

            cute.arch.barrier()
            if tid == 0:
                store_u32(gen_addr, Uint32((gen + 1) % LAMPORT_GENERATIONS))
            row += ctas


@cache
def _two_tier_int8_ag_hs_meta_kernel(
    device_index: int, hidden: int, capacity: int, topk: int
):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            TwoTierInt8AllGatherHsMeta(hidden, capacity, topk),
            *(Int64(0),) * 8,
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(1),
            make_fake_stream(),
        )


class ThreePairInt8AllGatherHsMeta(TwoTierInt8AllGatherHsMeta):
    """Symmetric 3-PIX-pair ({0,1},{2,3},{4,5}) fused Block-32 INT8+Meta AG for EP=6.

    Every rank sends to its PIX mate + 2 symmetric cross-pair clique peers ({0,2,4} /
    {1,3,5}), then relays those 2 clique chunks over PIX to its mate (5.0 copies/GPU,
    zero 2-to-1 incast, ~25% fewer PCIe sends than 4+2 TwoTier).
    """

    @cute.kernel
    def kernel(
        self,
        hs_local: Int64,
        tw_local: Int64,
        tid_local: Int64,
        hs_out: Int64,
        tw_out: Int64,
        tid_out: Int64,
        peers: Int64,
        gens: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
    ):
        DF = self.data_frags
        SF = self.scale_frags
        tk = self.topk
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        lane = tid & 31
        base_lane = lane & 16
        sfrag_idx = tid >> 4
        grp_in_frag = (lane & 15) >> 1
        w_idx = grp_in_frag >> 1
        mate = rank ^ Int32(1)
        c1 = (rank + Int32(2)) % Int32(6)
        c2 = (rank + Int32(4)) % Int32(6)
        r1 = c1 ^ Int32(1)
        r2 = c2 ^ Int32(1)
        p_mate = load_u64(peers + Int64(mate) * 8)
        p_c1 = load_u64(peers + Int64(c1) * 8)
        p_c2 = load_u64(peers + Int64(c2) * 8)
        mailbox = load_u64(peers + Int64(rank) * 8)
        sent = Uint32(SENT_I8)
        in_w = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)

        while row < rows:
            g_row = row_off + row
            gen_addr = gens + Int64(row) * 4
            gen = load_s32(gen_addr)

            if tid < DF:
                lbase = (
                    hs_local
                    + (Int64(g_row) * (DF * 2) + Int64(tid) * 2) * FRAGMENT_BYTES
                )
                raw0 = load_fragment(lbase)
                raw1 = load_fragment(lbase + FRAGMENT_BYTES)
                own_base = (
                    hs_out
                    + ((Int64(rank) * total_rows + g_row) * (DF * 2) + Int64(tid) * 2)
                    * FRAGMENT_BYTES
                )
                store_global_u32x4(own_base, raw0)
                store_global_u32x4(own_base + FRAGMENT_BYTES, raw1)

                f0 = unpack(raw0)
                f1 = unpack(raw1)
                amax = Float32(0.0)
                for i in cutlass.range_constexpr(8):
                    v0 = f0[i]
                    a0 = v0 if v0 >= Float32(0.0) else -v0
                    v1 = f1[i]
                    a1 = v1 if v1 >= Float32(0.0) else -v1
                    amax = a0 if a0 > amax else amax
                    amax = a1 if a1 > amax else amax
                peer_amax = cute.arch.shuffle_sync_bfly(amax, offset=1)
                g_amax = peer_amax if peer_amax > amax else amax
                sc_raw = g_amax * Float32(1.0 / 127.0)
                sc = sc_raw if sc_raw > Float32(1e-12) else Float32(1e-12)
                sc_bf16_u32 = pack_bf16x2(sc, sc)
                sc_q = unpack([sc_bf16_u32, Uint32(0), Uint32(0), Uint32(0)])[0]
                inv_sc = Float32(1.0) / sc_q
                q0 = pack_i8x4(f0[0], f0[1], f0[2], f0[3], inv_sc)
                q1 = pack_i8x4(f0[4], f0[5], f0[6], f0[7], inv_sc)
                q2 = pack_i8x4(f1[0], f1[1], f1[2], f1[3], inv_sc)
                q3 = pack_i8x4(f1[4], f1[5], f1[6], f1[7], inv_sc)
                sc0 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 0)
                sc1 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 2)
                sc2 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 4)
                sc3 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 6)
                sc4 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 8)
                sc5 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 10)
                sc6 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 12)
                sc7 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 14)
                dvals = [q0, q1, q2, q3]
                svals = [
                    pack_bf16x2(sc0, sc1),
                    pack_bf16x2(sc2, sc3),
                    pack_bf16x2(sc4, sc5),
                    pack_bf16x2(sc6, sc7),
                ]

                # Phase 1: send own INT8+scale to PIX mate + 2 clique peers (3 sends total).
                self._send_ds(p_mate, gen, rank, row, tid, lane, sfrag_idx, dvals, svals)
                self._send_ds(p_c1, gen, rank, row, tid, lane, sfrag_idx, dvals, svals)
                self._send_ds(p_c2, gen, rank, row, tid, lane, sfrag_idx, dvals, svals)

                # Phase 2: poll clique peers -> PIX-relay raw INT8 to mate BEFORE dequant -> poll mate & relays.
                dc1, sc_c1 = self._poll_ds(mailbox, gen, c1, row, tid, lane, sfrag_idx, in_w)
                self._send_ds(p_mate, gen, c1, row, tid, lane, sfrag_idx, dc1, sc_c1)
                dc2, sc_c2 = self._poll_ds(mailbox, gen, c2, row, tid, lane, sfrag_idx, in_w)
                self._send_ds(p_mate, gen, c2, row, tid, lane, sfrag_idx, dc2, sc_c2)
                self._dequant_write(hs_out, c1, g_row, total_rows, tid, base_lane, grp_in_frag, w_idx, dc1, sc_c1)
                self._dequant_write(hs_out, c2, g_row, total_rows, tid, base_lane, grp_in_frag, w_idx, dc2, sc_c2)
                self._poll_dequant(mailbox, hs_out, gen, mate, row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                self._poll_dequant(mailbox, hs_out, gen, r1, row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
                self._poll_dequant(mailbox, hs_out, gen, r2, row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)

                for s in cutlass.range_constexpr(6):
                    if Int32(s) != rank:
                        store_fragment_ring(
                            mailbox + self.slot(gen, Int32(s), row, tid), [sent] * WORDS
                        )
                        if (lane & 15) == 0:
                            store_fragment_ring(
                                mailbox + self.slot(gen, Int32(s), row, DF + sfrag_idx),
                                [sent] * WORDS,
                            )
            elif tid < DF + 4:
                meta_lane = tid - DF
                is_id = meta_lane >= 2
                base_k = (meta_lane % 2) * 4
                src_base = (tid_local if is_id else tw_local) + (Int64(g_row) * tk) * 4
                out_base = tid_out if is_id else tw_out
                mfrag = DF + SF + meta_lane
                send_w = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)
                for k in cutlass.range_constexpr(WORDS):
                    idx_k = base_k + k
                    if idx_k < tk:
                        val = Uint32(load_s32(src_base + Int64(idx_k) * 4))
                        send_w[k] = Uint32(0x80808081) if val == sent else val
                    else:
                        send_w[k] = Uint32(0)
                mvals = [send_w[k] for k in range(WORDS)]
                own_row_base = out_base + ((Int64(rank) * total_rows + g_row) * tk) * 4
                for k in cutlass.range_constexpr(WORDS):
                    idx_k = base_k + k
                    if idx_k < tk:
                        store_u32(own_row_base + Int64(idx_k) * 4, mvals[k])

                sr = self.slot(gen, rank, row, mfrag)
                store_fragment_ring(p_mate + sr, mvals)
                store_fragment_ring(p_c1 + sr, mvals)
                store_fragment_ring(p_c2 + sr, mvals)

                vc1 = self._poll_meta_write(mailbox, out_base, gen, c1, row, g_row, total_rows, mfrag, base_k, in_w)
                store_fragment_ring(p_mate + self.slot(gen, c1, row, mfrag), vc1)
                vc2 = self._poll_meta_write(mailbox, out_base, gen, c2, row, g_row, total_rows, mfrag, base_k, in_w)
                store_fragment_ring(p_mate + self.slot(gen, c2, row, mfrag), vc2)
                self._poll_meta_write(mailbox, out_base, gen, mate, row, g_row, total_rows, mfrag, base_k, in_w)
                self._poll_meta_write(mailbox, out_base, gen, r1, row, g_row, total_rows, mfrag, base_k, in_w)
                self._poll_meta_write(mailbox, out_base, gen, r2, row, g_row, total_rows, mfrag, base_k, in_w)

                for s in cutlass.range_constexpr(6):
                    if Int32(s) != rank:
                        store_fragment_ring(
                            mailbox + self.slot(gen, Int32(s), row, mfrag), [sent] * WORDS
                        )

            cute.arch.barrier()
            if tid == 0:
                store_u32(gen_addr, Uint32((gen + 1) % LAMPORT_GENERATIONS))
            row += ctas


@cache
def _three_pair_int8_ag_hs_meta_kernel(
    device_index: int, hidden: int, capacity: int, topk: int
):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            ThreePairInt8AllGatherHsMeta(hidden, capacity, topk),
            *(Int64(0),) * 8,
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(1),
            make_fake_stream(),
        )


class ThreePairInt8AllGatherHs(TwoTierInt8AllGatherHsMeta):
    """Wave 52B: Symmetric 3-pair fused Block-32 INT8 AllGather for hs-only (Rock 50A).

    Shares the exact mailbox slot layout (`total_frags = DF + SF + 4`) with
    `ThreePairInt8AllGatherHsMeta` (0 extra VRAM), launching 320 threads/CTA to fuse
    inline BF16->INT8 quant + 3-pair P2P relay + inline INT8->BF16 dequant in ONE
    kernel (eliminating `ep_quant` + `ep_dequant` + intermediate INT8 HBM buffers).
    """

    @cute.jit
    def __call__(
        self,
        hs_local: Int64,
        hs_out: Int64,
        peers: Int64,
        gens: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            hs_local,
            hs_out,
            peers,
            gens,
            rank,
            rows,
            total_rows,
            row_off,
        ).launch(grid=(ctas, 1, 1), block=[self.data_frags, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        hs_local: Int64,
        hs_out: Int64,
        peers: Int64,
        gens: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
    ):
        DF = self.data_frags
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        lane = tid & 31
        base_lane = lane & 16
        sfrag_idx = tid >> 4
        grp_in_frag = (lane & 15) >> 1
        w_idx = grp_in_frag >> 1
        mate = rank ^ Int32(1)
        c1 = (rank + Int32(2)) % Int32(6)
        c2 = (rank + Int32(4)) % Int32(6)
        r1 = c1 ^ Int32(1)
        r2 = c2 ^ Int32(1)
        p_mate = load_u64(peers + Int64(mate) * 8)
        p_c1 = load_u64(peers + Int64(c1) * 8)
        p_c2 = load_u64(peers + Int64(c2) * 8)
        mailbox = load_u64(peers + Int64(rank) * 8)
        sent = Uint32(SENT_I8)
        in_w = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)

        while row < rows:
            g_row = row_off + row
            gen_addr = gens + Int64(row) * 4
            gen = load_s32(gen_addr)

            lbase = (
                hs_local
                + (Int64(g_row) * (DF * 2) + Int64(tid) * 2) * FRAGMENT_BYTES
            )
            raw0 = load_fragment(lbase)
            raw1 = load_fragment(lbase + FRAGMENT_BYTES)
            own_base = (
                hs_out
                + ((Int64(rank) * total_rows + g_row) * (DF * 2) + Int64(tid) * 2)
                * FRAGMENT_BYTES
            )
            store_global_u32x4(own_base, raw0)
            store_global_u32x4(own_base + FRAGMENT_BYTES, raw1)

            f0 = unpack(raw0)
            f1 = unpack(raw1)
            amax = Float32(0.0)
            for i in cutlass.range_constexpr(8):
                v0 = f0[i]
                a0 = v0 if v0 >= Float32(0.0) else -v0
                v1 = f1[i]
                a1 = v1 if v1 >= Float32(0.0) else -v1
                amax = a0 if a0 > amax else amax
                amax = a1 if a1 > amax else amax
            peer_amax = cute.arch.shuffle_sync_bfly(amax, offset=1)
            g_amax = peer_amax if peer_amax > amax else amax
            sc_raw = g_amax * Float32(1.0 / 127.0)
            sc = sc_raw if sc_raw > Float32(1e-12) else Float32(1e-12)
            sc_bf16_u32 = pack_bf16x2(sc, sc)
            sc_q = unpack([sc_bf16_u32, Uint32(0), Uint32(0), Uint32(0)])[0]
            inv_sc = Float32(1.0) / sc_q
            q0 = pack_i8x4(f0[0], f0[1], f0[2], f0[3], inv_sc)
            q1 = pack_i8x4(f0[4], f0[5], f0[6], f0[7], inv_sc)
            q2 = pack_i8x4(f1[0], f1[1], f1[2], f1[3], inv_sc)
            q3 = pack_i8x4(f1[4], f1[5], f1[6], f1[7], inv_sc)
            sc0 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 0)
            sc1 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 2)
            sc2 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 4)
            sc3 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 6)
            sc4 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 8)
            sc5 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 10)
            sc6 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 12)
            sc7 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 14)
            dvals = [q0, q1, q2, q3]
            svals = [
                pack_bf16x2(sc0, sc1),
                pack_bf16x2(sc2, sc3),
                pack_bf16x2(sc4, sc5),
                pack_bf16x2(sc6, sc7),
            ]

            self._send_ds(p_mate, gen, rank, row, tid, lane, sfrag_idx, dvals, svals)
            self._send_ds(p_c1, gen, rank, row, tid, lane, sfrag_idx, dvals, svals)
            self._send_ds(p_c2, gen, rank, row, tid, lane, sfrag_idx, dvals, svals)

            dc1, sc_c1 = self._poll_ds(mailbox, gen, c1, row, tid, lane, sfrag_idx, in_w)
            self._send_ds(p_mate, gen, c1, row, tid, lane, sfrag_idx, dc1, sc_c1)
            dc2, sc_c2 = self._poll_ds(mailbox, gen, c2, row, tid, lane, sfrag_idx, in_w)
            self._send_ds(p_mate, gen, c2, row, tid, lane, sfrag_idx, dc2, sc_c2)
            self._dequant_write(hs_out, c1, g_row, total_rows, tid, base_lane, grp_in_frag, w_idx, dc1, sc_c1)
            self._dequant_write(hs_out, c2, g_row, total_rows, tid, base_lane, grp_in_frag, w_idx, dc2, sc_c2)
            self._poll_dequant(mailbox, hs_out, gen, mate, row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
            self._poll_dequant(mailbox, hs_out, gen, r1, row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)
            self._poll_dequant(mailbox, hs_out, gen, r2, row, g_row, total_rows, tid, lane, base_lane, sfrag_idx, grp_in_frag, w_idx, in_w)

            for s in cutlass.range_constexpr(6):
                if Int32(s) != rank:
                    store_fragment_ring(
                        mailbox + self.slot(gen, Int32(s), row, tid), [sent] * WORDS
                    )
                    if (lane & 15) == 0:
                        store_fragment_ring(
                            mailbox + self.slot(gen, Int32(s), row, DF + sfrag_idx),
                            [sent] * WORDS,
                        )

            cute.arch.barrier()
            if tid == 0:
                store_u32(gen_addr, Uint32((gen + 1) % LAMPORT_GENERATIONS))
            row += ctas


@cache
def _three_pair_int8_ag_hs_kernel(
    device_index: int, hidden: int, capacity: int, topk: int
):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            ThreePairInt8AllGatherHs(hidden, capacity, topk),
            *(Int64(0),) * 4,
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(1),
            make_fake_stream(),
        )


class AmpereRowTwoTierInt8AllGatherHsMeta:
    """CUDA-graph-safe fused 2-tier / 3-pair Block-32 INT8+Meta AllGather for EP=6."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        hidden: int,
        capacity: int,
        device: torch.device,
        topk: int = 6,
        max_ctas: int = 8,
    ):
        assert dist.get_world_size(group) == 6
        assert hidden % 512 == 0
        self.world = 6
        self.rank = dist.get_rank(group)
        self.hidden = hidden
        self.capacity = capacity
        self.topk = topk
        self.ctas = min(max_ctas, current_platform.num_compute_units(device.index))
        use_3p = os.environ.get("VLLM_DSV41_EP_THREE_PAIR", "1") == "1"
        if use_3p:
            op = ThreePairInt8AllGatherHsMeta(hidden, capacity, topk)
            self.kernel = _three_pair_int8_ag_hs_meta_kernel(
                device.index, hidden, capacity, topk
            )
            self.hs_only_kernel = _three_pair_int8_ag_hs_kernel(
                device.index, hidden, capacity, topk
            )
        else:
            op = TwoTierInt8AllGatherHsMeta(hidden, capacity, topk)
            self.kernel = _two_tier_int8_ag_hs_meta_kernel(
                device.index, hidden, capacity, topk
            )
            self.hs_only_kernel = None
        self.mailbox = symm_mem.empty(
            op.mailbox_bytes() // 4, dtype=torch.uint32, device=device
        )
        handle = symm_mem.rendezvous(self.mailbox, group)
        self.peers = torch.tensor(
            handle.buffer_ptrs, dtype=torch.int64, device=device
        )
        self.mailbox.fill_(SENT_I8)
        self.gens = torch.zeros(capacity, dtype=torch.int32, device=device)
        torch.accelerator.synchronize()
        dist.barrier(group=group)

    def supports_hs_only(self, hs: torch.Tensor) -> bool:
        rows = hs.shape[0] if hs.dim() == 2 else 0
        return (
            self.hs_only_kernel is not None
            and rows > 0
            and hs.dtype == torch.bfloat16
            and hs.shape[1] == self.hidden
            and hs.is_contiguous()
            and hs.data_ptr() % FRAGMENT_BYTES == 0
        )

    def call_hs_only(self, hs: torch.Tensor) -> torch.Tensor:
        total_rows = hs.shape[0]
        out_hs = hs.new_empty((self.world * total_rows, self.hidden))
        stream = current_cu_stream()
        off = 0
        while off < total_rows:
            tile = min(total_rows - off, self.capacity)
            ctas = min(8, self.ctas) if tile >= 16 else min(tile, self.ctas)
            self.hs_only_kernel(
                Int64(hs.data_ptr()),
                Int64(out_hs.data_ptr()),
                Int64(self.peers.data_ptr()),
                Int64(self.gens.data_ptr()),
                Int32(self.rank),
                Int32(tile),
                Int32(total_rows),
                Int32(off),
                Int32(ctas),
                stream,
            )
            off += tile
        return out_hs

    def supports(
        self, hs: torch.Tensor, tw: torch.Tensor, tid: torch.Tensor
    ) -> bool:
        rows = hs.shape[0] if hs.dim() == 2 else 0
        return (
            rows > 0
            and hs.dtype == torch.bfloat16
            and hs.shape[1] == self.hidden
            and hs.is_contiguous()
            and hs.data_ptr() % FRAGMENT_BYTES == 0
            and tw.dim() == 2
            and tw.dtype == torch.float32
            and tw.shape == (rows, self.topk)
            and tw.is_contiguous()
            and tid.dim() == 2
            and tid.dtype == torch.int32
            and tid.shape == (rows, self.topk)
            and tid.is_contiguous()
        )

    def __call__(
        self, hs: torch.Tensor, tw: torch.Tensor, tid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        total_rows = hs.shape[0]
        out_hs = hs.new_empty((self.world * total_rows, self.hidden))
        out_tw = tw.new_empty((self.world * total_rows, self.topk))
        out_tid = tid.new_empty((self.world * total_rows, self.topk))
        stream = current_cu_stream()
        off = 0
        while off < total_rows:
            tile = min(total_rows - off, self.capacity)
            ctas = min(8, self.ctas) if tile >= 16 else min(tile, self.ctas)
            self.kernel(
                Int64(hs.data_ptr()),
                Int64(tw.data_ptr()),
                Int64(tid.data_ptr()),
                Int64(out_hs.data_ptr()),
                Int64(out_tw.data_ptr()),
                Int64(out_tid.data_ptr()),
                Int64(self.peers.data_ptr()),
                Int64(self.gens.data_ptr()),
                Int32(self.rank),
                Int32(tile),
                Int32(total_rows),
                Int32(off),
                Int32(ctas),
                stream,
            )
            off += tile
        return out_hs, out_tw, out_tid


class TwoTierInt8ReduceScatterRows:
    """Topology-aware 2-tier Block-32 INT8 Lamport ReduceScatter for 4+2 EP=6 (`{0,1,2,3}` + `{4,5}`).

    Intra-switch PIX partial reduction cuts cross-socket traffic by 4x (S0->S1: 2
    instead of 8 chunks) and 2x (S1->S0: 4 instead of 8 chunks), with at most
    2 quantization stages along any path (rel_l2 ~ 0.0055).
    """

    NUM_SLOTS = 9

    def __init__(self, hidden: int, capacity: int):
        assert hidden % 32 == 0 and (hidden // 32) % 8 == 0
        self.hidden = hidden
        self.world = 6
        self.capacity = capacity
        self.data_frags = hidden // 16
        self.num_groups = hidden // 32
        self.scale_frags = self.num_groups // 8
        self.total_frags = self.data_frags + self.scale_frags
        assert self.data_frags <= 1024

    def mailbox_bytes(self) -> int:
        return (
            LAMPORT_GENERATIONS
            * self.NUM_SLOTS
            * self.capacity
            * self.total_frags
            * FRAGMENT_BYTES
        )

    @cute.jit
    def slot(
        self, gen: Int32, s_id: Int32, row: Int32, frag: Int32
    ) -> Int64:
        return (
            ((Int64(gen) * self.NUM_SLOTS + s_id) * self.capacity + row)
            * self.total_frags
            + frag
        ) * FRAGMENT_BYTES

    @cute.jit
    def _quant_and_push_vals(
        self,
        vals,
        dst_peer: Int64,
        gen: Int32,
        dst_slot: Int32,
        row: Int32,
        tid: Int32,
        _unused=None,
    ):
        DF = self.data_frags
        lane = tid & 31
        base_lane = lane & 16
        sfrag_idx = tid >> 4
        amax = Float32(0.0)
        for i in cutlass.range_constexpr(16):
            v = vals[i]
            a = v if v >= Float32(0.0) else -v
            amax = a if a > amax else amax
        peer_amax = cute.arch.shuffle_sync_bfly(amax, offset=1)
        g_amax = peer_amax if peer_amax > amax else amax
        sc_raw = g_amax * Float32(1.0 / 127.0)
        sc = sc_raw if sc_raw > Float32(1e-12) else Float32(1e-12)
        sc_bf16_u32 = pack_bf16x2(sc, sc)
        sc_q = unpack([sc_bf16_u32, Uint32(0), Uint32(0), Uint32(0)])[0]
        inv_sc = Float32(1.0) / sc_q
        q0 = pack_i8x4(vals[0], vals[1], vals[2], vals[3], inv_sc)
        q1 = pack_i8x4(vals[4], vals[5], vals[6], vals[7], inv_sc)
        q2 = pack_i8x4(vals[8], vals[9], vals[10], vals[11], inv_sc)
        q3 = pack_i8x4(vals[12], vals[13], vals[14], vals[15], inv_sc)
        store_fragment_ring(
            dst_peer + self.slot(gen, dst_slot, row, tid), [q0, q1, q2, q3]
        )
        # Warp-local scale pack (16 threads = 8 groups = 1 scale frag, zero CTA barrier).
        sc0 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 0)
        sc1 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 2)
        sc2 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 4)
        sc3 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 6)
        sc4 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 8)
        sc5 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 10)
        sc6 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 12)
        sc7 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 14)
        if (lane & 15) == 0:
            w0 = pack_bf16x2(sc0, sc1)
            w1 = pack_bf16x2(sc2, sc3)
            w2 = pack_bf16x2(sc4, sc5)
            w3 = pack_bf16x2(sc6, sc7)
            store_fragment_ring(
                dst_peer + self.slot(gen, dst_slot, row, DF + sfrag_idx),
                [w0, w1, w2, w3],
            )

    @cute.jit
    def _load_chunk_into(
        self,
        x: Int64,
        chunk_idx: Int32,
        g_row: Int32,
        total_rows: Int32,
        tid: Int32,
        dst_rmem,
    ):
        DF = self.data_frags
        base = (
            x
            + ((Int64(chunk_idx) * total_rows + g_row) * (DF * 2) + Int64(tid) * 2)
            * FRAGMENT_BYTES
        )
        f0 = unpack(load_fragment(base))
        f1 = unpack(load_fragment(base + FRAGMENT_BYTES))
        for i in cutlass.range_constexpr(8):
            dst_rmem[i] = f0[i]
            dst_rmem[8 + i] = f1[i]

    @cute.jit
    def _push_bf16_chunk(
        self,
        x: Int64,
        chunk_idx: Int32,
        g_row: Int32,
        total_rows: Int32,
        dst_peer: Int64,
        gen: Int32,
        dst_slot: Int32,
        row: Int32,
        tid: Int32,
        tmp,
        _unused=None,
    ):
        self._load_chunk_into(x, chunk_idx, g_row, total_rows, tid, tmp)
        self._quant_and_push_vals(tmp, dst_peer, gen, dst_slot, row, tid)

    @cute.jit
    def _poll_add_slot(
        self,
        mailbox: Int64,
        gen: Int32,
        src_slot: Int32,
        row: Int32,
        tid: Int32,
        acc,
        in_w,
        _unused=None,
    ):
        DF = self.data_frags
        lane = tid & 31
        base_lane = lane & 16
        sfrag_idx = tid >> 4
        grp_in_frag = (lane & 15) >> 1
        w_idx = grp_in_frag >> 1
        sc_w0 = Uint32(0)
        sc_w1 = Uint32(0)
        sc_w2 = Uint32(0)
        sc_w3 = Uint32(0)
        if (lane & 15) == 0:
            poll_i8_no_reset(
                mailbox + self.slot(gen, src_slot, row, DF + sfrag_idx), in_w
            )
            sc_w0 = in_w[0]
            sc_w1 = in_w[1]
            sc_w2 = in_w[2]
            sc_w3 = in_w[3]
        b0 = cute.arch.shuffle_sync(sc_w0, offset=base_lane)
        b1 = cute.arch.shuffle_sync(sc_w1, offset=base_lane)
        b2 = cute.arch.shuffle_sync(sc_w2, offset=base_lane)
        b3 = cute.arch.shuffle_sync(sc_w3, offset=base_lane)
        poll_i8_no_reset(mailbox + self.slot(gen, src_slot, row, tid), in_w)
        sw = b0 if w_idx == 0 else (b1 if w_idx == 1 else (b2 if w_idx == 2 else b3))
        in_sc_pair = unpack([sw, Uint32(0), Uint32(0), Uint32(0)])
        in_sc = in_sc_pair[0] if (grp_in_frag & 1) == 0 else in_sc_pair[1]
        d0 = unpack_i8x4(in_w[0], in_sc)
        d1 = unpack_i8x4(in_w[1], in_sc)
        d2 = unpack_i8x4(in_w[2], in_sc)
        d3 = unpack_i8x4(in_w[3], in_sc)
        for i in cutlass.range_constexpr(4):
            acc[0 + i] = acc[0 + i] + d0[i]
            acc[4 + i] = acc[4 + i] + d1[i]
            acc[8 + i] = acc[8 + i] + d2[i]
            acc[12 + i] = acc[12 + i] + d3[i]

    @cute.jit
    def _reset_slot(
        self,
        mailbox: Int64,
        gen: Int32,
        s_id: Int32,
        row: Int32,
        tid: Int32,
        sent: Uint32,
    ):
        DF = self.data_frags
        store_fragment_ring(
            mailbox + self.slot(gen, s_id, row, tid), [sent] * WORDS
        )
        if (tid & 15) == 0:
            store_fragment_ring(
                mailbox + self.slot(gen, s_id, row, DF + (tid >> 4)), [sent] * WORDS
            )

    @cute.jit
    def _zero_rmem(self, dst_rmem):
        for i in cutlass.range_constexpr(16):
            dst_rmem[i] = Float32(0.0)

    @cute.jit
    def __call__(
        self,
        x: Int64,
        out: Int64,
        add_in: Int64,
        peers: Int64,
        gens: Int64,
        topk_ids_all: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
        topk: Int32,
        placement_mode: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x,
            out,
            add_in,
            peers,
            gens,
            topk_ids_all,
            rank,
            rows,
            total_rows,
            row_off,
            topk,
            placement_mode,
        ).launch(grid=(ctas, 1, 1), block=[self.data_frags, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        out: Int64,
        add_in: Int64,
        peers: Int64,
        gens: Int64,
        topk_ids_all: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
        topk: Int32,
        placement_mode: Int32,
    ):
        DF = self.data_frags
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        p0 = load_u64(peers + Int64(0) * 8)
        p1 = load_u64(peers + Int64(1) * 8)
        p2 = load_u64(peers + Int64(2) * 8)
        p3 = load_u64(peers + Int64(3) * 8)
        p4 = load_u64(peers + Int64(4) * 8)
        p5 = load_u64(peers + Int64(5) * 8)
        mailbox = load_u64(peers + Int64(rank) * 8)
        sent = Uint32(SENT_I8)

        s_scales = None
        s_sfrags = None
        acc = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        tmp = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        in_w = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)

        while row < rows:
            g_row = row_off + row
            gen_addr = gens + Int64(row) * 4
            gen = load_s32(gen_addr)
            odd = row & Int32(1)
            tr64 = Int64(total_rows)
            gr64 = Int64(g_row)

            m0 = _token_active_mask_ep6(topk_ids_all, gr64, topk, placement_mode)
            m1 = _token_active_mask_ep6(topk_ids_all, tr64 + gr64, topk, placement_mode)
            m2 = _token_active_mask_ep6(topk_ids_all, Int64(2) * tr64 + gr64, topk, placement_mode)
            m3 = _token_active_mask_ep6(topk_ids_all, Int64(3) * tr64 + gr64, topk, placement_mode)
            m4 = _token_active_mask_ep6(topk_ids_all, Int64(4) * tr64 + gr64, topk, placement_mode)
            m5 = _token_active_mask_ep6(topk_ids_all, Int64(5) * tr64 + gr64, topk, placement_mode)

            # Stage 1: pure intra-switch PIX sends (zero cross-socket traffic),
            # symmetric odd/even bridging + exact zero-byte peer-masked skip.
            if rank == 0:
                if odd == Int32(1) and (m4 & Int32(1)) != Int32(0):
                    self._push_bf16_chunk(x, Int32(4), g_row, total_rows, p1, gen, Int32(6), row, tid, tmp, s_scales)
                if (m5 & Int32(1)) != Int32(0):
                    pb5 = p2 if odd == Int32(0) else p3
                    self._push_bf16_chunk(x, Int32(5), g_row, total_rows, pb5, gen, Int32(6), row, tid, tmp, s_scales)
                if (m1 & Int32(1)) != Int32(0):
                    self._push_bf16_chunk(x, Int32(1), g_row, total_rows, p1, gen, Int32(0), row, tid, tmp, s_scales)
                if (m2 & Int32(1)) != Int32(0):
                    self._push_bf16_chunk(x, Int32(2), g_row, total_rows, p2, gen, Int32(0), row, tid, tmp, s_scales)
                if (m3 & Int32(1)) != Int32(0):
                    self._push_bf16_chunk(x, Int32(3), g_row, total_rows, p3, gen, Int32(0), row, tid, tmp, s_scales)
            elif rank == 1:
                if odd == Int32(0) and (m4 & Int32(2)) != Int32(0):
                    self._push_bf16_chunk(x, Int32(4), g_row, total_rows, p0, gen, Int32(6), row, tid, tmp, s_scales)
                if (m5 & Int32(2)) != Int32(0):
                    pb5 = p2 if odd == Int32(0) else p3
                    self._push_bf16_chunk(x, Int32(5), g_row, total_rows, pb5, gen, Int32(7), row, tid, tmp, s_scales)
                if (m0 & Int32(2)) != Int32(0):
                    self._push_bf16_chunk(x, Int32(0), g_row, total_rows, p0, gen, Int32(1), row, tid, tmp, s_scales)
                if (m2 & Int32(2)) != Int32(0):
                    self._push_bf16_chunk(x, Int32(2), g_row, total_rows, p2, gen, Int32(1), row, tid, tmp, s_scales)
                if (m3 & Int32(2)) != Int32(0):
                    self._push_bf16_chunk(x, Int32(3), g_row, total_rows, p3, gen, Int32(1), row, tid, tmp, s_scales)
            elif rank == 2:
                if (m4 & Int32(4)) != Int32(0):
                    pb4 = p0 if odd == Int32(0) else p1
                    self._push_bf16_chunk(x, Int32(4), g_row, total_rows, pb4, gen, Int32(7), row, tid, tmp, s_scales)
                if odd == Int32(1) and (m5 & Int32(4)) != Int32(0):
                    self._push_bf16_chunk(x, Int32(5), g_row, total_rows, p3, gen, Int32(8), row, tid, tmp, s_scales)
                if (m0 & Int32(4)) != Int32(0):
                    self._push_bf16_chunk(x, Int32(0), g_row, total_rows, p0, gen, Int32(2), row, tid, tmp, s_scales)
                if (m1 & Int32(4)) != Int32(0):
                    self._push_bf16_chunk(x, Int32(1), g_row, total_rows, p1, gen, Int32(2), row, tid, tmp, s_scales)
                if (m3 & Int32(4)) != Int32(0):
                    self._push_bf16_chunk(x, Int32(3), g_row, total_rows, p3, gen, Int32(2), row, tid, tmp, s_scales)
            elif rank == 3:
                if (m4 & Int32(8)) != Int32(0):
                    pb4 = p0 if odd == Int32(0) else p1
                    self._push_bf16_chunk(x, Int32(4), g_row, total_rows, pb4, gen, Int32(8), row, tid, tmp, s_scales)
                if odd == Int32(0) and (m5 & Int32(8)) != Int32(0):
                    self._push_bf16_chunk(x, Int32(5), g_row, total_rows, p2, gen, Int32(8), row, tid, tmp, s_scales)
                if (m0 & Int32(8)) != Int32(0):
                    self._push_bf16_chunk(x, Int32(0), g_row, total_rows, p0, gen, Int32(3), row, tid, tmp, s_scales)
                if (m1 & Int32(8)) != Int32(0):
                    self._push_bf16_chunk(x, Int32(1), g_row, total_rows, p1, gen, Int32(3), row, tid, tmp, s_scales)
                if (m2 & Int32(8)) != Int32(0):
                    self._push_bf16_chunk(x, Int32(2), g_row, total_rows, p2, gen, Int32(3), row, tid, tmp, s_scales)
            elif rank == 4:
                if (m2 & Int32(16)) != Int32(0):
                    self._push_bf16_chunk(x, Int32(2), g_row, total_rows, p5, gen, Int32(6), row, tid, tmp, s_scales)
                if (m3 & Int32(16)) != Int32(0):
                    self._push_bf16_chunk(x, Int32(3), g_row, total_rows, p5, gen, Int32(7), row, tid, tmp, s_scales)
                if (m5 & Int32(16)) != Int32(0):
                    self._push_bf16_chunk(x, Int32(5), g_row, total_rows, p5, gen, Int32(4), row, tid, tmp, s_scales)
            else:
                if (m0 & Int32(32)) != Int32(0):
                    self._push_bf16_chunk(x, Int32(0), g_row, total_rows, p4, gen, Int32(6), row, tid, tmp, s_scales)
                if (m1 & Int32(32)) != Int32(0):
                    self._push_bf16_chunk(x, Int32(1), g_row, total_rows, p4, gen, Int32(7), row, tid, tmp, s_scales)
                if (m4 & Int32(32)) != Int32(0):
                    self._push_bf16_chunk(x, Int32(4), g_row, total_rows, p4, gen, Int32(5), row, tid, tmp, s_scales)

            # Stage 2: bridge GPUs reduce PIX partials in FP32 and push ONCE across socket.
            if rank == 0:
                if odd == Int32(0) and (m4 & Int32(0x0F)) != Int32(0):
                    if (m4 & Int32(1)) != Int32(0):
                        self._load_chunk_into(x, Int32(4), g_row, total_rows, tid, tmp)
                    else:
                        self._zero_rmem(tmp)
                    if (m4 & Int32(2)) != Int32(0):
                        self._poll_add_slot(mailbox, gen, Int32(6), row, tid, tmp, in_w, s_sfrags)
                    if (m4 & Int32(4)) != Int32(0):
                        self._poll_add_slot(mailbox, gen, Int32(7), row, tid, tmp, in_w, s_sfrags)
                    if (m4 & Int32(8)) != Int32(0):
                        self._poll_add_slot(mailbox, gen, Int32(8), row, tid, tmp, in_w, s_sfrags)
                    self._quant_and_push_vals(tmp, p4, gen, Int32(0), row, tid, s_scales)
            elif rank == 1:
                if odd == Int32(1) and (m4 & Int32(0x0F)) != Int32(0):
                    if (m4 & Int32(2)) != Int32(0):
                        self._load_chunk_into(x, Int32(4), g_row, total_rows, tid, tmp)
                    else:
                        self._zero_rmem(tmp)
                    if (m4 & Int32(1)) != Int32(0):
                        self._poll_add_slot(mailbox, gen, Int32(6), row, tid, tmp, in_w, s_sfrags)
                    if (m4 & Int32(4)) != Int32(0):
                        self._poll_add_slot(mailbox, gen, Int32(7), row, tid, tmp, in_w, s_sfrags)
                    if (m4 & Int32(8)) != Int32(0):
                        self._poll_add_slot(mailbox, gen, Int32(8), row, tid, tmp, in_w, s_sfrags)
                    self._quant_and_push_vals(tmp, p4, gen, Int32(0), row, tid, s_scales)
            elif rank == 2:
                if odd == Int32(0) and (m5 & Int32(0x0F)) != Int32(0):
                    if (m5 & Int32(4)) != Int32(0):
                        self._load_chunk_into(x, Int32(5), g_row, total_rows, tid, tmp)
                    else:
                        self._zero_rmem(tmp)
                    if (m5 & Int32(1)) != Int32(0):
                        self._poll_add_slot(mailbox, gen, Int32(6), row, tid, tmp, in_w, s_sfrags)
                    if (m5 & Int32(2)) != Int32(0):
                        self._poll_add_slot(mailbox, gen, Int32(7), row, tid, tmp, in_w, s_sfrags)
                    if (m5 & Int32(8)) != Int32(0):
                        self._poll_add_slot(mailbox, gen, Int32(8), row, tid, tmp, in_w, s_sfrags)
                    self._quant_and_push_vals(tmp, p5, gen, Int32(2), row, tid, s_scales)
            elif rank == 3:
                if odd == Int32(1) and (m5 & Int32(0x0F)) != Int32(0):
                    if (m5 & Int32(8)) != Int32(0):
                        self._load_chunk_into(x, Int32(5), g_row, total_rows, tid, tmp)
                    else:
                        self._zero_rmem(tmp)
                    if (m5 & Int32(1)) != Int32(0):
                        self._poll_add_slot(mailbox, gen, Int32(6), row, tid, tmp, in_w, s_sfrags)
                    if (m5 & Int32(2)) != Int32(0):
                        self._poll_add_slot(mailbox, gen, Int32(7), row, tid, tmp, in_w, s_sfrags)
                    if (m5 & Int32(4)) != Int32(0):
                        self._poll_add_slot(mailbox, gen, Int32(8), row, tid, tmp, in_w, s_sfrags)
                    self._quant_and_push_vals(tmp, p5, gen, Int32(2), row, tid, s_scales)
            elif rank == 4:
                if (m0 & Int32(0x30)) != Int32(0):
                    if (m0 & Int32(16)) != Int32(0):
                        self._load_chunk_into(x, Int32(0), g_row, total_rows, tid, tmp)
                    else:
                        self._zero_rmem(tmp)
                    if (m0 & Int32(32)) != Int32(0):
                        self._poll_add_slot(mailbox, gen, Int32(6), row, tid, tmp, in_w, s_sfrags)
                    self._quant_and_push_vals(tmp, p0, gen, Int32(4), row, tid, s_scales)
                if (m1 & Int32(0x30)) != Int32(0):
                    if (m1 & Int32(16)) != Int32(0):
                        self._load_chunk_into(x, Int32(1), g_row, total_rows, tid, tmp)
                    else:
                        self._zero_rmem(tmp)
                    if (m1 & Int32(32)) != Int32(0):
                        self._poll_add_slot(mailbox, gen, Int32(7), row, tid, tmp, in_w, s_sfrags)
                    self._quant_and_push_vals(tmp, p1, gen, Int32(4), row, tid, s_scales)
            else:
                if (m2 & Int32(0x30)) != Int32(0):
                    if (m2 & Int32(32)) != Int32(0):
                        self._load_chunk_into(x, Int32(2), g_row, total_rows, tid, tmp)
                    else:
                        self._zero_rmem(tmp)
                    if (m2 & Int32(16)) != Int32(0):
                        self._poll_add_slot(mailbox, gen, Int32(6), row, tid, tmp, in_w, s_sfrags)
                    self._quant_and_push_vals(tmp, p2, gen, Int32(5), row, tid, s_scales)
                if (m3 & Int32(0x30)) != Int32(0):
                    if (m3 & Int32(32)) != Int32(0):
                        self._load_chunk_into(x, Int32(3), g_row, total_rows, tid, tmp)
                    else:
                        self._zero_rmem(tmp)
                    if (m3 & Int32(16)) != Int32(0):
                        self._poll_add_slot(mailbox, gen, Int32(7), row, tid, tmp, in_w, s_sfrags)
                    self._quant_and_push_vals(tmp, p3, gen, Int32(5), row, tid, s_scales)

            # Stage 3: final local reduction into BF16 out[g_row].
            m_my = (
                m0 if rank == 0 else (
                m1 if rank == 1 else (
                m2 if rank == 2 else (
                m3 if rank == 3 else (
                m4 if rank == 4 else m5))))
            )
            if (m_my & (Int32(1) << rank)) != Int32(0):
                self._load_chunk_into(x, rank, g_row, total_rows, tid, acc)
            else:
                self._zero_rmem(acc)
            if rank == 0:
                if (m0 & Int32(2)) != Int32(0):
                    self._poll_add_slot(mailbox, gen, Int32(1), row, tid, acc, in_w, s_sfrags)
                if (m0 & Int32(4)) != Int32(0):
                    self._poll_add_slot(mailbox, gen, Int32(2), row, tid, acc, in_w, s_sfrags)
                if (m0 & Int32(8)) != Int32(0):
                    self._poll_add_slot(mailbox, gen, Int32(3), row, tid, acc, in_w, s_sfrags)
                if (m0 & Int32(0x30)) != Int32(0):
                    self._poll_add_slot(mailbox, gen, Int32(4), row, tid, acc, in_w, s_sfrags)
            elif rank == 1:
                if (m1 & Int32(1)) != Int32(0):
                    self._poll_add_slot(mailbox, gen, Int32(0), row, tid, acc, in_w, s_sfrags)
                if (m1 & Int32(4)) != Int32(0):
                    self._poll_add_slot(mailbox, gen, Int32(2), row, tid, acc, in_w, s_sfrags)
                if (m1 & Int32(8)) != Int32(0):
                    self._poll_add_slot(mailbox, gen, Int32(3), row, tid, acc, in_w, s_sfrags)
                if (m1 & Int32(0x30)) != Int32(0):
                    self._poll_add_slot(mailbox, gen, Int32(4), row, tid, acc, in_w, s_sfrags)
            elif rank == 2:
                if (m2 & Int32(1)) != Int32(0):
                    self._poll_add_slot(mailbox, gen, Int32(0), row, tid, acc, in_w, s_sfrags)
                if (m2 & Int32(2)) != Int32(0):
                    self._poll_add_slot(mailbox, gen, Int32(1), row, tid, acc, in_w, s_sfrags)
                if (m2 & Int32(8)) != Int32(0):
                    self._poll_add_slot(mailbox, gen, Int32(3), row, tid, acc, in_w, s_sfrags)
                if (m2 & Int32(0x30)) != Int32(0):
                    self._poll_add_slot(mailbox, gen, Int32(5), row, tid, acc, in_w, s_sfrags)
            elif rank == 3:
                if (m3 & Int32(1)) != Int32(0):
                    self._poll_add_slot(mailbox, gen, Int32(0), row, tid, acc, in_w, s_sfrags)
                if (m3 & Int32(2)) != Int32(0):
                    self._poll_add_slot(mailbox, gen, Int32(1), row, tid, acc, in_w, s_sfrags)
                if (m3 & Int32(4)) != Int32(0):
                    self._poll_add_slot(mailbox, gen, Int32(2), row, tid, acc, in_w, s_sfrags)
                if (m3 & Int32(0x30)) != Int32(0):
                    self._poll_add_slot(mailbox, gen, Int32(5), row, tid, acc, in_w, s_sfrags)
            elif rank == 4:
                if (m4 & Int32(32)) != Int32(0):
                    self._poll_add_slot(mailbox, gen, Int32(5), row, tid, acc, in_w, s_sfrags)
                if (m4 & Int32(0x0F)) != Int32(0):
                    self._poll_add_slot(mailbox, gen, Int32(0), row, tid, acc, in_w, s_sfrags)
            else:
                if (m5 & Int32(16)) != Int32(0):
                    self._poll_add_slot(mailbox, gen, Int32(4), row, tid, acc, in_w, s_sfrags)
                if (m5 & Int32(0x0F)) != Int32(0):
                    self._poll_add_slot(mailbox, gen, Int32(2), row, tid, acc, in_w, s_sfrags)

            if add_in != Int64(0):
                abase = (
                    add_in
                    + (Int64(g_row) * (DF * 2) + Int64(tid) * 2) * FRAGMENT_BYTES
                )
                af0 = unpack(load_fragment(abase))
                af1 = unpack(load_fragment(abase + FRAGMENT_BYTES))
                for i in cutlass.range_constexpr(8):
                    acc[i] = acc[i] + af0[i]
                    acc[8 + i] = acc[8 + i] + af1[i]

            obase = (
                out + (Int64(g_row) * (DF * 2) + Int64(tid) * 2) * FRAGMENT_BYTES
            )
            p0_out = [pack_bf16x2(acc[2 * k], acc[2 * k + 1]) for k in range(4)]
            p1_out = [
                pack_bf16x2(acc[8 + 2 * k], acc[8 + 2 * k + 1])
                for k in range(4)
            ]
            store_global_u32x4(obase, p0_out)
            store_global_u32x4(obase + FRAGMENT_BYTES, p1_out)

            # Reset ONLY incoming slots that were actually written & polled.
            if rank == 0:
                if (m0 & Int32(2)) != Int32(0):
                    self._reset_slot(mailbox, gen, Int32(1), row, tid, sent)
                if (m0 & Int32(4)) != Int32(0):
                    self._reset_slot(mailbox, gen, Int32(2), row, tid, sent)
                if (m0 & Int32(8)) != Int32(0):
                    self._reset_slot(mailbox, gen, Int32(3), row, tid, sent)
                if (m0 & Int32(0x30)) != Int32(0):
                    self._reset_slot(mailbox, gen, Int32(4), row, tid, sent)
                if odd == Int32(0):
                    if (m4 & Int32(2)) != Int32(0):
                        self._reset_slot(mailbox, gen, Int32(6), row, tid, sent)
                    if (m4 & Int32(4)) != Int32(0):
                        self._reset_slot(mailbox, gen, Int32(7), row, tid, sent)
                    if (m4 & Int32(8)) != Int32(0):
                        self._reset_slot(mailbox, gen, Int32(8), row, tid, sent)
            elif rank == 1:
                if (m1 & Int32(1)) != Int32(0):
                    self._reset_slot(mailbox, gen, Int32(0), row, tid, sent)
                if (m1 & Int32(4)) != Int32(0):
                    self._reset_slot(mailbox, gen, Int32(2), row, tid, sent)
                if (m1 & Int32(8)) != Int32(0):
                    self._reset_slot(mailbox, gen, Int32(3), row, tid, sent)
                if (m1 & Int32(0x30)) != Int32(0):
                    self._reset_slot(mailbox, gen, Int32(4), row, tid, sent)
                if odd == Int32(1):
                    if (m4 & Int32(1)) != Int32(0):
                        self._reset_slot(mailbox, gen, Int32(6), row, tid, sent)
                    if (m4 & Int32(4)) != Int32(0):
                        self._reset_slot(mailbox, gen, Int32(7), row, tid, sent)
                    if (m4 & Int32(8)) != Int32(0):
                        self._reset_slot(mailbox, gen, Int32(8), row, tid, sent)
            elif rank == 2:
                if (m2 & Int32(1)) != Int32(0):
                    self._reset_slot(mailbox, gen, Int32(0), row, tid, sent)
                if (m2 & Int32(2)) != Int32(0):
                    self._reset_slot(mailbox, gen, Int32(1), row, tid, sent)
                if (m2 & Int32(8)) != Int32(0):
                    self._reset_slot(mailbox, gen, Int32(3), row, tid, sent)
                if (m2 & Int32(0x30)) != Int32(0):
                    self._reset_slot(mailbox, gen, Int32(5), row, tid, sent)
                if odd == Int32(0):
                    if (m5 & Int32(1)) != Int32(0):
                        self._reset_slot(mailbox, gen, Int32(6), row, tid, sent)
                    if (m5 & Int32(2)) != Int32(0):
                        self._reset_slot(mailbox, gen, Int32(7), row, tid, sent)
                    if (m5 & Int32(8)) != Int32(0):
                        self._reset_slot(mailbox, gen, Int32(8), row, tid, sent)
            elif rank == 3:
                if (m3 & Int32(1)) != Int32(0):
                    self._reset_slot(mailbox, gen, Int32(0), row, tid, sent)
                if (m3 & Int32(2)) != Int32(0):
                    self._reset_slot(mailbox, gen, Int32(1), row, tid, sent)
                if (m3 & Int32(4)) != Int32(0):
                    self._reset_slot(mailbox, gen, Int32(2), row, tid, sent)
                if (m3 & Int32(0x30)) != Int32(0):
                    self._reset_slot(mailbox, gen, Int32(5), row, tid, sent)
                if odd == Int32(1):
                    if (m5 & Int32(1)) != Int32(0):
                        self._reset_slot(mailbox, gen, Int32(6), row, tid, sent)
                    if (m5 & Int32(2)) != Int32(0):
                        self._reset_slot(mailbox, gen, Int32(7), row, tid, sent)
                    if (m5 & Int32(4)) != Int32(0):
                        self._reset_slot(mailbox, gen, Int32(8), row, tid, sent)
            elif rank == 4:
                if (m4 & Int32(32)) != Int32(0):
                    self._reset_slot(mailbox, gen, Int32(5), row, tid, sent)
                if (m4 & Int32(0x0F)) != Int32(0):
                    self._reset_slot(mailbox, gen, Int32(0), row, tid, sent)
                if (m0 & Int32(32)) != Int32(0):
                    self._reset_slot(mailbox, gen, Int32(6), row, tid, sent)
                if (m1 & Int32(32)) != Int32(0):
                    self._reset_slot(mailbox, gen, Int32(7), row, tid, sent)
            else:
                if (m5 & Int32(16)) != Int32(0):
                    self._reset_slot(mailbox, gen, Int32(4), row, tid, sent)
                if (m5 & Int32(0x0F)) != Int32(0):
                    self._reset_slot(mailbox, gen, Int32(2), row, tid, sent)
                if (m2 & Int32(16)) != Int32(0):
                    self._reset_slot(mailbox, gen, Int32(6), row, tid, sent)
                if (m3 & Int32(16)) != Int32(0):
                    self._reset_slot(mailbox, gen, Int32(7), row, tid, sent)

            cute.arch.barrier()
            if tid == 0:
                store_u32(gen_addr, Uint32((gen + 1) % LAMPORT_GENERATIONS))
            row += ctas


@cache
def _two_tier_int8_rs_kernel(device_index: int, hidden: int, capacity: int):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            TwoTierInt8ReduceScatterRows(hidden, capacity),
            *(Int64(0),) * 6,
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(6),
            Int32(0),
            Int32(1),
            make_fake_stream(),
        )


class ThreePairInt8ReduceScatterRows:
    """Symmetric 3-PIX-pair Block-32 INT8 Lamport ReduceScatter for EP=6 ({0,1}, {2,3}, {4,5}).

    5 mailbox slots per row per rank (44% smaller than TwoTier); every GPU sends
    <=3 PIX + <=2 inter-pair chunks with zero 2-to-1 incast and independent
    {0,2,4}/{1,3,5} cliques.
    """

    NUM_SLOTS = 5

    def __init__(self, hidden: int, capacity: int):
        assert hidden % 32 == 0 and (hidden // 32) % 8 == 0
        self.hidden = hidden
        self.world = 6
        self.capacity = capacity
        self.data_frags = hidden // 16
        self.num_groups = hidden // 32
        self.scale_frags = self.num_groups // 8
        self.total_frags = self.data_frags + self.scale_frags
        assert self.data_frags <= 1024

    def mailbox_bytes(self) -> int:
        return (
            LAMPORT_GENERATIONS
            * self.NUM_SLOTS
            * self.capacity
            * self.total_frags
            * FRAGMENT_BYTES
        )

    @cute.jit
    def slot(
        self, gen: Int32, s_id: Int32, row: Int32, frag: Int32
    ) -> Int64:
        return (
            ((Int64(gen) * self.NUM_SLOTS + s_id) * self.capacity + row)
            * self.total_frags
            + frag
        ) * FRAGMENT_BYTES

    @cute.jit
    def _quant_and_push_vals(
        self,
        vals,
        dst_peer: Int64,
        gen: Int32,
        dst_slot: Int32,
        row: Int32,
        tid: Int32,
    ):
        DF = self.data_frags
        lane = tid & 31
        base_lane = lane & 16
        sfrag_idx = tid >> 4
        amax = Float32(0.0)
        for i in cutlass.range_constexpr(16):
            v = vals[i]
            a = v if v >= Float32(0.0) else -v
            amax = a if a > amax else amax
        peer_amax = cute.arch.shuffle_sync_bfly(amax, offset=1)
        g_amax = peer_amax if peer_amax > amax else amax
        sc_raw = g_amax * Float32(1.0 / 127.0)
        sc = sc_raw if sc_raw > Float32(1e-12) else Float32(1e-12)
        sc_bf16_u32 = pack_bf16x2(sc, sc)
        sc_q = unpack([sc_bf16_u32, Uint32(0), Uint32(0), Uint32(0)])[0]
        inv_sc = Float32(1.0) / sc_q
        q0 = pack_i8x4(vals[0], vals[1], vals[2], vals[3], inv_sc)
        q1 = pack_i8x4(vals[4], vals[5], vals[6], vals[7], inv_sc)
        q2 = pack_i8x4(vals[8], vals[9], vals[10], vals[11], inv_sc)
        q3 = pack_i8x4(vals[12], vals[13], vals[14], vals[15], inv_sc)
        store_fragment_ring(
            dst_peer + self.slot(gen, dst_slot, row, tid), [q0, q1, q2, q3]
        )
        sc0 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 0)
        sc1 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 2)
        sc2 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 4)
        sc3 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 6)
        sc4 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 8)
        sc5 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 10)
        sc6 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 12)
        sc7 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 14)
        if (lane & 15) == 0:
            store_fragment_ring(
                dst_peer + self.slot(gen, dst_slot, row, DF + sfrag_idx),
                [
                    pack_bf16x2(sc0, sc1),
                    pack_bf16x2(sc2, sc3),
                    pack_bf16x2(sc4, sc5),
                    pack_bf16x2(sc6, sc7),
                ],
            )

    @cute.jit
    def _load_chunk_into(
        self,
        x: Int64,
        dst_rank: Int32,
        g_row: Int32,
        total_rows: Int32,
        tid: Int32,
        dst_rmem,
    ):
        DF = self.data_frags
        base = (
            x
            + ((Int64(dst_rank) * total_rows + g_row) * (DF * 2) + Int64(tid) * 2)
            * FRAGMENT_BYTES
        )
        f0 = unpack(load_fragment(base))
        f1 = unpack(load_fragment(base + FRAGMENT_BYTES))
        for i in cutlass.range_constexpr(8):
            dst_rmem[i] = f0[i]
            dst_rmem[8 + i] = f1[i]

    @cute.jit
    def _push_bf16_chunk(
        self,
        x: Int64,
        dst_rank: Int32,
        g_row: Int32,
        total_rows: Int32,
        dst_peer: Int64,
        gen: Int32,
        dst_slot: Int32,
        row: Int32,
        tid: Int32,
        tmp,
    ):
        self._load_chunk_into(x, dst_rank, g_row, total_rows, tid, tmp)
        self._quant_and_push_vals(tmp, dst_peer, gen, dst_slot, row, tid)

    @cute.jit
    def _poll_add_slot(
        self,
        mailbox: Int64,
        gen: Int32,
        src_slot: Int32,
        row: Int32,
        tid: Int32,
        acc,
        in_w,
    ):
        DF = self.data_frags
        lane = tid & 31
        base_lane = lane & 16
        sfrag_idx = tid >> 4
        grp_in_frag = (lane & 15) >> 1
        w_idx = grp_in_frag >> 1
        sc_w0 = Uint32(0)
        sc_w1 = Uint32(0)
        sc_w2 = Uint32(0)
        sc_w3 = Uint32(0)
        if (lane & 15) == 0:
            poll_i8_no_reset(
                mailbox + self.slot(gen, src_slot, row, DF + sfrag_idx), in_w
            )
            sc_w0 = in_w[0]
            sc_w1 = in_w[1]
            sc_w2 = in_w[2]
            sc_w3 = in_w[3]
        b0 = cute.arch.shuffle_sync(sc_w0, offset=base_lane)
        b1 = cute.arch.shuffle_sync(sc_w1, offset=base_lane)
        b2 = cute.arch.shuffle_sync(sc_w2, offset=base_lane)
        b3 = cute.arch.shuffle_sync(sc_w3, offset=base_lane)
        poll_i8_no_reset(mailbox + self.slot(gen, src_slot, row, tid), in_w)
        sw = b0 if w_idx == 0 else (b1 if w_idx == 1 else (b2 if w_idx == 2 else b3))
        in_sc_pair = unpack([sw, Uint32(0), Uint32(0), Uint32(0)])
        in_sc = in_sc_pair[0] if (grp_in_frag & 1) == 0 else in_sc_pair[1]
        d0 = unpack_i8x4(in_w[0], in_sc)
        d1 = unpack_i8x4(in_w[1], in_sc)
        d2 = unpack_i8x4(in_w[2], in_sc)
        d3 = unpack_i8x4(in_w[3], in_sc)
        for i in cutlass.range_constexpr(4):
            acc[0 + i] = acc[0 + i] + d0[i]
            acc[4 + i] = acc[4 + i] + d1[i]
            acc[8 + i] = acc[8 + i] + d2[i]
            acc[12 + i] = acc[12 + i] + d3[i]

    @cute.jit
    def _reset_slot(
        self,
        mailbox: Int64,
        gen: Int32,
        s_id: Int32,
        row: Int32,
        tid: Int32,
        sent: Uint32,
    ):
        DF = self.data_frags
        store_fragment_ring(
            mailbox + self.slot(gen, s_id, row, tid), [sent] * WORDS
        )
        if (tid & 15) == 0:
            store_fragment_ring(
                mailbox + self.slot(gen, s_id, row, DF + (tid >> 4)),
                [sent] * WORDS,
            )

    @cute.jit
    def __call__(
        self,
        x: Int64,
        out: Int64,
        add_in: Int64,
        peers: Int64,
        gens: Int64,
        topk_ids_all: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
        topk: Int32,
        placement_mode: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x,
            out,
            add_in,
            peers,
            gens,
            topk_ids_all,
            rank,
            rows,
            total_rows,
            row_off,
            topk,
            placement_mode,
        ).launch(grid=(ctas, 1, 1), block=[self.data_frags, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        out: Int64,
        add_in: Int64,
        peers: Int64,
        gens: Int64,
        topk_ids_all: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
        topk: Int32,
        placement_mode: Int32,
    ):
        DF = self.data_frags
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        partner = rank ^ Int32(1)
        c1 = (rank + Int32(2)) % Int32(6)
        c2 = (rank + Int32(4)) % Int32(6)
        c1_p = c1 ^ Int32(1)
        c2_p = c2 ^ Int32(1)
        p_part = load_u64(peers + Int64(partner) * 8)
        p_c1 = load_u64(peers + Int64(c1) * 8)
        p_c2 = load_u64(peers + Int64(c2) * 8)
        mailbox = load_u64(peers + Int64(rank) * 8)
        sent = Uint32(SENT_I8)
        my_bit = Int32(1) << rank
        part_bit = Int32(1) << partner
        pair_bits = my_bit | part_bit
        c1_pair_bits = (Int32(1) << c1) | (Int32(1) << c1_p)
        c2_pair_bits = (Int32(1) << c2) | (Int32(1) << c2_p)

        acc = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        tmp = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        in_w = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)

        while row < rows:
            g_row = row_off + row
            gen_addr = gens + Int64(row) * 4
            gen = load_s32(gen_addr)
            tr64 = Int64(total_rows)
            gr64 = Int64(g_row)

            m_me = _token_active_mask_ep6(
                topk_ids_all, Int64(rank) * tr64 + gr64, topk, placement_mode
            )
            m_part = _token_active_mask_ep6(
                topk_ids_all, Int64(partner) * tr64 + gr64, topk, placement_mode
            )
            m_c1 = _token_active_mask_ep6(
                topk_ids_all, Int64(c1) * tr64 + gr64, topk, placement_mode
            )
            m_c2 = _token_active_mask_ep6(
                topk_ids_all, Int64(c2) * tr64 + gr64, topk, placement_mode
            )
            m_c1p = _token_active_mask_ep6(
                topk_ids_all, Int64(c1_p) * tr64 + gr64, topk, placement_mode
            )
            m_c2p = _token_active_mask_ep6(
                topk_ids_all, Int64(c2_p) * tr64 + gr64, topk, placement_mode
            )

            # Stage 1: PIX sends to partner (relay targets first, then partner own).
            if (m_c1p & my_bit) != Int32(0):
                self._push_bf16_chunk(
                    x, c1_p, g_row, total_rows, p_part, gen, Int32(1), row, tid, tmp
                )
            if (m_c2p & my_bit) != Int32(0):
                self._push_bf16_chunk(
                    x, c2_p, g_row, total_rows, p_part, gen, Int32(2), row, tid, tmp
                )
            if (m_part & my_bit) != Int32(0):
                self._push_bf16_chunk(
                    x, partner, g_row, total_rows, p_part, gen, Int32(0), row, tid, tmp
                )

            # Stage 2: Pair-reduce in FP32 and push once to inter-pair clique peers.
            if (m_c1 & pair_bits) != Int32(0):
                if (m_c1 & my_bit) != Int32(0):
                    self._load_chunk_into(x, c1, g_row, total_rows, tid, tmp)
                else:
                    for i in cutlass.range_constexpr(16):
                        tmp[i] = Float32(0.0)
                if (m_c1 & part_bit) != Int32(0):
                    self._poll_add_slot(mailbox, gen, Int32(1), row, tid, tmp, in_w)
                self._quant_and_push_vals(tmp, p_c1, gen, Int32(4), row, tid)

            if (m_c2 & pair_bits) != Int32(0):
                if (m_c2 & my_bit) != Int32(0):
                    self._load_chunk_into(x, c2, g_row, total_rows, tid, tmp)
                else:
                    for i in cutlass.range_constexpr(16):
                        tmp[i] = Float32(0.0)
                if (m_c2 & part_bit) != Int32(0):
                    self._poll_add_slot(mailbox, gen, Int32(2), row, tid, tmp, in_w)
                self._quant_and_push_vals(tmp, p_c2, gen, Int32(3), row, tid)

            # Stage 3: Final reduce for rank + optional shared_output add_in.
            if (m_me & my_bit) != Int32(0):
                self._load_chunk_into(x, rank, g_row, total_rows, tid, acc)
            else:
                for i in cutlass.range_constexpr(16):
                    acc[i] = Float32(0.0)
            if (m_me & part_bit) != Int32(0):
                self._poll_add_slot(mailbox, gen, Int32(0), row, tid, acc, in_w)
            if (m_me & c1_pair_bits) != Int32(0):
                self._poll_add_slot(mailbox, gen, Int32(3), row, tid, acc, in_w)
            if (m_me & c2_pair_bits) != Int32(0):
                self._poll_add_slot(mailbox, gen, Int32(4), row, tid, acc, in_w)

            if add_in != Int64(0):
                abase = (
                    add_in
                    + (Int64(g_row) * (DF * 2) + Int64(tid) * 2) * FRAGMENT_BYTES
                )
                af0 = unpack(load_fragment(abase))
                af1 = unpack(load_fragment(abase + FRAGMENT_BYTES))
                for i in cutlass.range_constexpr(8):
                    acc[i] = acc[i] + af0[i]
                    acc[8 + i] = acc[8 + i] + af1[i]

            obase = (
                out + (Int64(g_row) * (DF * 2) + Int64(tid) * 2) * FRAGMENT_BYTES
            )
            store_global_u32x4(
                obase, [pack_bf16x2(acc[2 * k], acc[2 * k + 1]) for k in range(4)]
            )
            store_global_u32x4(
                obase + FRAGMENT_BYTES,
                [pack_bf16x2(acc[8 + 2 * k], acc[8 + 2 * k + 1]) for k in range(4)],
            )

            # Reset ONLY incoming slots that were written.
            if (m_me & part_bit) != Int32(0):
                self._reset_slot(mailbox, gen, Int32(0), row, tid, sent)
            if (m_c1 & part_bit) != Int32(0):
                self._reset_slot(mailbox, gen, Int32(1), row, tid, sent)
            if (m_c2 & part_bit) != Int32(0):
                self._reset_slot(mailbox, gen, Int32(2), row, tid, sent)
            if (m_me & c1_pair_bits) != Int32(0):
                self._reset_slot(mailbox, gen, Int32(3), row, tid, sent)
            if (m_me & c2_pair_bits) != Int32(0):
                self._reset_slot(mailbox, gen, Int32(4), row, tid, sent)

            cute.arch.barrier()
            if tid == 0:
                store_u32(gen_addr, Uint32((gen + 1) % LAMPORT_GENERATIONS))
            row += ctas


@cache
def _three_pair_int8_rs_kernel(device_index: int, hidden: int, capacity: int):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            ThreePairInt8ReduceScatterRows(hidden, capacity),
            *(Int64(0),) * 6,
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(6),
            Int32(0),
            Int32(1),
            make_fake_stream(),
        )


class ThreePairInt8ReduceScatterPostCollapse(ThreePairInt8ReduceScatterRows):
    """Wave 52B: Symmetric 3-pair EP=6 Block-32 INT8 ReduceScatter fused with
    `add_in` (shared_output) + `mhc PostCollapse` (residual post-mix + collapse +
    RMSNorm), sharing the exact mailbox layout of `ThreePairInt8ReduceScatterRows`
    (0 extra VRAM), hiding 4-stream residual HBM reads behind Stage-3 PCIe flight,
    and eliminating 37x `[S, 5120]` BF16 write/read + `mhcPostCollapse` launches."""

    def __init__(self, hidden: int, capacity: int):
        super().__init__(hidden, capacity)
        self.warps = self.data_frags // 32
        assert self.data_frags % 32 == 0

    @cute.jit
    def __call__(
        self,
        x: Int64,
        add_in: Int64,
        peers: Int64,
        gens: Int64,
        topk_ids_all: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
        topk: Int32,
        placement_mode: Int32,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        eps: Float32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            sums: cute.struct.MemRange[Float32, self.warps]

        self.kernel(
            x,
            add_in,
            peers,
            gens,
            topk_ids_all,
            rank,
            rows,
            total_rows,
            row_off,
            topk,
            placement_mode,
            residual,
            post,
            comb,
            pre,
            pre_stride,
            weight,
            residual_out,
            layer_input,
            eps,
            Storage,
        ).launch(grid=(ctas, 1, 1), block=[self.data_frags, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        add_in: Int64,
        peers: Int64,
        gens: Int64,
        topk_ids_all: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
        topk: Int32,
        placement_mode: Int32,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        eps: Float32,
        Storage: cutlass.Constexpr,
    ):
        DF = self.data_frags
        hidden = self.hidden
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        lane = tid & 31
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(Storage)
        sSums = storage.sums.get_tensor(cute.make_layout(self.warps))

        partner = rank ^ Int32(1)
        c1 = (rank + Int32(2)) % Int32(6)
        c2 = (rank + Int32(4)) % Int32(6)
        c1_p = c1 ^ Int32(1)
        c2_p = c2 ^ Int32(1)
        p_part = load_u64(peers + Int64(partner) * 8)
        p_c1 = load_u64(peers + Int64(c1) * 8)
        p_c2 = load_u64(peers + Int64(c2) * 8)
        mailbox = load_u64(peers + Int64(rank) * 8)
        sent = Uint32(SENT_I8)
        my_bit = Int32(1) << rank
        part_bit = Int32(1) << partner
        pair_bits = my_bit | part_bit
        c1_pair_bits = (Int32(1) << c1) | (Int32(1) << c1_p)
        c2_pair_bits = (Int32(1) << c2) | (Int32(1) << c2_p)

        col0 = Int64(tid) * 32
        col1 = col0 + Int64(16)
        w0 = unpack(load_words(weight + col0, 4))
        w1 = unpack(load_words(weight + col1, 4))

        acc = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        tmp = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        in_w = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)

        while row < rows:
            g_row = row_off + row
            gen_addr = gens + Int64(row) * 4
            gen = load_s32(gen_addr)
            tr64 = Int64(total_rows)
            gr64 = Int64(g_row)

            m_me = _token_active_mask_ep6(
                topk_ids_all, Int64(rank) * tr64 + gr64, topk, placement_mode
            )
            m_part = _token_active_mask_ep6(
                topk_ids_all, Int64(partner) * tr64 + gr64, topk, placement_mode
            )
            m_c1 = _token_active_mask_ep6(
                topk_ids_all, Int64(c1) * tr64 + gr64, topk, placement_mode
            )
            m_c2 = _token_active_mask_ep6(
                topk_ids_all, Int64(c2) * tr64 + gr64, topk, placement_mode
            )
            m_c1p = _token_active_mask_ep6(
                topk_ids_all, Int64(c1_p) * tr64 + gr64, topk, placement_mode
            )
            m_c2p = _token_active_mask_ep6(
                topk_ids_all, Int64(c2_p) * tr64 + gr64, topk, placement_mode
            )

            # Stage 1: PIX sends to partner.
            if (m_c1p & my_bit) != Int32(0):
                self._push_bf16_chunk(
                    x, c1_p, g_row, total_rows, p_part, gen, Int32(1), row, tid, tmp
                )
            if (m_c2p & my_bit) != Int32(0):
                self._push_bf16_chunk(
                    x, c2_p, g_row, total_rows, p_part, gen, Int32(2), row, tid, tmp
                )
            if (m_part & my_bit) != Int32(0):
                self._push_bf16_chunk(
                    x, partner, g_row, total_rows, p_part, gen, Int32(0), row, tid, tmp
                )

            # Stage 2: Pair-reduce in FP32 and push once to inter-pair clique peers.
            if (m_c1 & pair_bits) != Int32(0):
                if (m_c1 & my_bit) != Int32(0):
                    self._load_chunk_into(x, c1, g_row, total_rows, tid, tmp)
                else:
                    for i in cutlass.range_constexpr(16):
                        tmp[i] = Float32(0.0)
                if (m_c1 & part_bit) != Int32(0):
                    self._poll_add_slot(mailbox, gen, Int32(1), row, tid, tmp, in_w)
                self._quant_and_push_vals(tmp, p_c1, gen, Int32(4), row, tid)

            if (m_c2 & pair_bits) != Int32(0):
                if (m_c2 & my_bit) != Int32(0):
                    self._load_chunk_into(x, c2, g_row, total_rows, tid, tmp)
                else:
                    for i in cutlass.range_constexpr(16):
                        tmp[i] = Float32(0.0)
                if (m_c2 & part_bit) != Int32(0):
                    self._poll_add_slot(mailbox, gen, Int32(2), row, tid, tmp, in_w)
                self._quant_and_push_vals(tmp, p_c2, gen, Int32(3), row, tid)

            # Stage 3: Overlap local chunk + 4-stream residual + mHC mix loads with Stage-3 flight!
            if (m_me & my_bit) != Int32(0):
                self._load_chunk_into(x, rank, g_row, total_rows, tid, acc)
            else:
                for i in cutlass.range_constexpr(16):
                    acc[i] = Float32(0.0)

            streams0 = Int64(g_row) * (HC * hidden * 2) + col0
            streams1 = Int64(g_row) * (HC * hidden * 2) + col1
            r0_w = [load_words(residual + streams0 + j * hidden * 2, 4) for j in range(HC)]
            r1_w = [load_words(residual + streams1 + j * hidden * 2, 4) for j in range(HC)]
            p = load_f32x4(pre + Int64(g_row) * Int64(pre_stride) * 4)
            q = load_f32x4(post + Int64(g_row) * (HC * 4))
            c = [load_f32x4(comb + (Int64(g_row) * HC + k) * (HC * 4)) for k in range(HC)]

            if (m_me & part_bit) != Int32(0):
                self._poll_add_slot(mailbox, gen, Int32(0), row, tid, acc, in_w)
            if (m_me & c1_pair_bits) != Int32(0):
                self._poll_add_slot(mailbox, gen, Int32(3), row, tid, acc, in_w)
            if (m_me & c2_pair_bits) != Int32(0):
                self._poll_add_slot(mailbox, gen, Int32(4), row, tid, acc, in_w)

            if add_in != Int64(0):
                abase = (
                    add_in
                    + (Int64(g_row) * (DF * 2) + Int64(tid) * 2) * FRAGMENT_BYTES
                )
                af0 = unpack(load_fragment(abase))
                af1 = unpack(load_fragment(abase + FRAGMENT_BYTES))
                for i in cutlass.range_constexpr(8):
                    acc[i] = acc[i] + af0[i]
                    acc[8 + i] = acc[8 + i] + af1[i]

            # Reset incoming slots BEFORE PostCollapse barrier so peers can advance immediately.
            if (m_me & part_bit) != Int32(0):
                self._reset_slot(mailbox, gen, Int32(0), row, tid, sent)
            if (m_c1 & part_bit) != Int32(0):
                self._reset_slot(mailbox, gen, Int32(1), row, tid, sent)
            if (m_c2 & part_bit) != Int32(0):
                self._reset_slot(mailbox, gen, Int32(2), row, tid, sent)
            if (m_me & c1_pair_bits) != Int32(0):
                self._reset_slot(mailbox, gen, Int32(3), row, tid, sent)
            if (m_me & c2_pair_bits) != Int32(0):
                self._reset_slot(mailbox, gen, Int32(4), row, tid, sent)

            # Exact PostCollapse epilogue (bit-exact with ThreePairRS -> PostCollapse).
            _, xs0 = rounded([acc[e] for e in range(8)])
            _, xs1 = rounded([acc[8 + e] for e in range(8)])
            r0 = [unpack(r0_w[j]) for j in range(HC)]
            r1 = [unpack(r1_w[j]) for j in range(HC)]
            mixed0 = []
            mixed1 = []
            for j in cutlass.range_constexpr(HC):
                vals0 = []
                vals1 = []
                for e in cutlass.range_constexpr(8):
                    v0 = q[j] * xs0[e]
                    v1 = q[j] * xs1[e]
                    for k in cutlass.range_constexpr(HC):
                        v0 = fma(c[k][j], r0[k][e], v0)
                        v1 = fma(c[k][j], r1[k][e], v1)
                    vals0.append(v0)
                    vals1.append(v1)
                ow0, ov0 = rounded(vals0)
                ow1, ov1 = rounded(vals1)
                store_words(residual_out + streams0 + j * hidden * 2, ow0)
                store_words(residual_out + streams1 + j * hidden * 2, ow1)
                mixed0.append(ov0)
                mixed1.append(ov1)

            col_v0 = []
            col_v1 = []
            for e in cutlass.range_constexpr(8):
                v0 = p[0] * mixed0[0][e]
                v1 = p[0] * mixed1[0][e]
                for j in cutlass.range_constexpr(1, HC):
                    v0 = fma(p[j], mixed0[j][e], v0)
                    v1 = fma(p[j], mixed1[j][e], v1)
                col_v0.append(v0)
                col_v1.append(v1)
            _, col_v0 = rounded(col_v0)
            _, col_v1 = rounded(col_v1)
            squares = Float32(0.0)
            for e in cutlass.range_constexpr(8):
                squares = fma(col_v0[e], col_v0[e], squares)
                squares = fma(col_v1[e], col_v1[e], squares)
            squares = warp_sum(squares, 32)
            if lane == 0:
                sSums[tid >> 5] = squares
            cute.arch.barrier()
            total = sSums[0]
            for i in cutlass.range_constexpr(1, self.warps):
                total = total + sSums[i]
            inv_rms = cute.math.rsqrt(total / Float32(hidden) + eps)
            store_words(
                layer_input + Int64(g_row) * (hidden * 2) + col0,
                pack([col_v0[e] * inv_rms * w0[e] for e in range(8)]),
            )
            store_words(
                layer_input + Int64(g_row) * (hidden * 2) + col1,
                pack([col_v1[e] * inv_rms * w1[e] for e in range(8)]),
            )

            # Single barrier already completed above after mailbox resets + sSums write;
            # second barrier before advancing gen ensures all threads finished reading sSums.
            cute.arch.barrier()
            if tid == 0:
                store_u32(gen_addr, Uint32((gen + 1) % LAMPORT_GENERATIONS))
            row += ctas


@cache
def _three_pair_int8_rs_pc_kernel(device_index: int, hidden: int, capacity: int):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            ThreePairInt8ReduceScatterPostCollapse(hidden, capacity),
            *(Int64(0),) * 5,
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(6),
            Int32(0),
            *(Int64(0),) * 4,
            Int32(HC),
            *(Int64(0),) * 3,
            Float32(1e-6),
            Int32(1),
            make_fake_stream(),
        )


class AmpereRowTwoTierInt8ReduceScatter:
    """CUDA-graph-safe 2-tier / 3-pair topology-aware Block-32 INT8 ReduceScatter for EP=6."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        hidden: int,
        capacity: int,
        device: torch.device,
        max_ctas: int = 24,
    ):
        assert dist.get_world_size(group) == 6
        assert hidden % 32 == 0 and (hidden // 32) % 8 == 0
        self.world = 6
        self.rank = dist.get_rank(group)
        self.hidden = hidden
        self.capacity = capacity
        self.ctas = min(max_ctas, current_platform.num_compute_units(device.index))
        use_3p = os.environ.get("VLLM_DSV41_EP_THREE_PAIR", "1") == "1"
        if use_3p:
            op = ThreePairInt8ReduceScatterRows(hidden, capacity)
            self.kernel = _three_pair_int8_rs_kernel(device.index, hidden, capacity)
            self.pc_kernel = (
                _three_pair_int8_rs_pc_kernel(device.index, hidden, capacity)
                if os.environ.get("VLLM_DSV41_EP_3P_FUSED_PC", "0") == "1"
                else None
            )
        else:
            op = TwoTierInt8ReduceScatterRows(hidden, capacity)
            self.kernel = _two_tier_int8_rs_kernel(device.index, hidden, capacity)
            self.pc_kernel = None
        self.mailbox = symm_mem.empty(
            op.mailbox_bytes() // 4, dtype=torch.uint32, device=device
        )
        handle = symm_mem.rendezvous(self.mailbox, group)
        self.peers = torch.tensor(
            handle.buffer_ptrs, dtype=torch.int64, device=device
        )
        self.mailbox.fill_(SENT_I8)
        self.gens = torch.zeros(capacity, dtype=torch.int32, device=device)
        torch.accelerator.synchronize()
        dist.barrier(group=group)

    def supports_post_collapse(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
        weight: torch.Tensor,
    ) -> bool:
        if (
            self.pc_kernel is None
            or x.dim() != 2
            or x.dtype != torch.bfloat16
            or x.shape[1] != self.hidden
            or x.shape[0] % 6 != 0
            or not x.is_contiguous()
            or x.data_ptr() % FRAGMENT_BYTES != 0
        ):
            return False
        rows = x.shape[0] // 6
        return (
            rows > 0
            and residual.dim() == 3
            and residual.shape == (rows, HC, self.hidden)
            and residual.dtype == torch.bfloat16
            and residual.is_contiguous()
            and residual.data_ptr() % FRAGMENT_BYTES == 0
            and post.dtype == torch.float32
            and post.numel() == rows * HC
            and post.is_contiguous()
            and comb.dtype == torch.float32
            and comb.shape == (rows, HC, HC)
            and comb.is_contiguous()
            and pre.dtype == torch.float32
            and pre.dim() == 2
            and pre.shape == (rows, HC)
            and pre.stride(1) == 1
            and weight.dtype == torch.bfloat16
            and weight.shape == (self.hidden,)
            and weight.is_contiguous()
            and weight.data_ptr() % FRAGMENT_BYTES == 0
        )

    def post_collapse(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        add_in: torch.Tensor | None = None,
        topk_ids_all: torch.Tensor | None = None,
        placement_mode: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        total_rows = residual.shape[0]
        residual_out = torch.empty_like(residual)
        layer_input = residual.new_empty((total_rows, self.hidden))
        stream = current_cu_stream()
        add_ptr = Int64(add_in.data_ptr()) if add_in is not None else Int64(0)
        if (
            topk_ids_all is not None
            and topk_ids_all.is_cuda
            and topk_ids_all.dtype == torch.int32
            and topk_ids_all.dim() == 2
            and topk_ids_all.shape[0] == 6 * total_rows
            and topk_ids_all.is_contiguous()
        ):
            tid_ptr = Int64(topk_ids_all.data_ptr())
            topk = int(topk_ids_all.shape[1])
            pmode = placement_mode if topk <= 6 else 0
        else:
            tid_ptr = Int64(0)
            topk = 6
            pmode = 0
        off = 0
        while off < total_rows:
            tile = min(total_rows - off, self.capacity)
            cap_ctas = 16 if tile <= 32 else 24
            ctas = min(tile, min(cap_ctas, self.ctas))
            self.pc_kernel(
                Int64(x.data_ptr()),
                add_ptr,
                Int64(self.peers.data_ptr()),
                Int64(self.gens.data_ptr()),
                tid_ptr,
                Int32(self.rank),
                Int32(tile),
                Int32(total_rows),
                Int32(off),
                Int32(topk),
                Int32(pmode),
                Int64(residual.data_ptr()),
                Int64(post.data_ptr()),
                Int64(comb.data_ptr()),
                Int64(pre.data_ptr()),
                Int32(pre.stride(0)),
                Int64(weight.data_ptr()),
                Int64(residual_out.data_ptr()),
                Int64(layer_input.data_ptr()),
                Float32(eps),
                Int32(ctas),
                stream,
            )
            off += tile
        return residual_out, layer_input

    def supports(self, x: torch.Tensor, out: torch.Tensor) -> bool:
        if (
            x.dim() != 2
            or out.dim() != 2
            or x.dtype != torch.bfloat16
            or out.dtype != torch.bfloat16
            or x.shape[1] != self.hidden
            or out.shape[1] != self.hidden
            or x.shape[0] % 6 != 0
        ):
            return False
        rows = x.shape[0] // 6
        return (
            rows > 0
            and out.shape[0] == rows
            and x.is_contiguous()
            and out.is_contiguous()
            and x.data_ptr() % FRAGMENT_BYTES == 0
            and out.data_ptr() % FRAGMENT_BYTES == 0
        )

    def __call__(
        self,
        x: torch.Tensor,
        out: torch.Tensor,
        add_in: torch.Tensor | None = None,
        topk_ids_all: torch.Tensor | None = None,
        placement_mode: int = 0,
    ) -> None:
        total_rows = out.shape[0]
        stream = current_cu_stream()
        add_ptr = Int64(add_in.data_ptr()) if add_in is not None else Int64(0)
        if (
            topk_ids_all is not None
            and topk_ids_all.is_cuda
            and topk_ids_all.dtype == torch.int32
            and topk_ids_all.dim() == 2
            and topk_ids_all.shape[0] == 6 * total_rows
            and topk_ids_all.is_contiguous()
        ):
            tid_ptr = Int64(topk_ids_all.data_ptr())
            topk = int(topk_ids_all.shape[1])
            pmode = placement_mode if topk <= 6 else 0
        else:
            tid_ptr = Int64(0)
            topk = 6
            pmode = 0
        off = 0
        while off < total_rows:
            tile = min(total_rows - off, self.capacity)
            # Optimal CTAs on 4+2 PCIe topology: 16 at S<=32 (3.01ms vs 3.74ms@32),
            # 24 at S>32 (5.23ms vs 5.45ms@32).
            cap_ctas = 16 if tile <= 32 else 24
            ctas = min(tile, min(cap_ctas, self.ctas))
            self.kernel(
                Int64(x.data_ptr()),
                Int64(out.data_ptr()),
                add_ptr,
                Int64(self.peers.data_ptr()),
                Int64(self.gens.data_ptr()),
                tid_ptr,
                Int32(self.rank),
                Int32(tile),
                Int32(total_rows),
                Int32(off),
                Int32(topk),
                Int32(pmode),
                Int32(ctas),
                stream,
            )
            off += tile


@cache
def _direct_int8_rs_kernel(
    device_index: int, hidden: int, world: int, capacity: int
):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            DirectInt8ReduceScatterRows(hidden, world, capacity),
            *(Int64(0),) * 6,
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(6),
            Int32(0),
            Int32(1),
            make_fake_stream(),
        )


class AmpereRowDirectInt8ReduceScatter:
    """CUDA-graph-safe tiled 1-hop Direct Block-32 INT8 ReduceScatter."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        hidden: int,
        capacity: int,
        device: torch.device,
        max_ctas: int = 24,
    ):
        assert hidden % 32 == 0 and (hidden // 32) % 8 == 0
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.hidden = hidden
        self.capacity = capacity
        self.ctas = min(max_ctas, current_platform.num_compute_units(device.index))
        op = DirectInt8ReduceScatterRows(hidden, self.world, capacity)
        self.kernel = _direct_int8_rs_kernel(
            device.index, hidden, self.world, capacity
        )
        self.post_collapse_kernel = (
            _direct_int8_rs_post_collapse_kernel(device.index, hidden, capacity)
            if self.world == 2
            else None
        )
        self.post_collapse_ep6_kernel = (
            _direct_int8_rs_post_collapse_ep6_kernel(device.index, hidden, capacity)
            if self.world == 6
            else None
        )
        self.mailbox = symm_mem.empty(
            op.mailbox_bytes() // 4, dtype=torch.uint32, device=device
        )
        handle = symm_mem.rendezvous(self.mailbox, group)
        self.peers = torch.tensor(
            handle.buffer_ptrs, dtype=torch.int64, device=device
        )
        self.mailbox.fill_(SENT_I8)
        self.gens = torch.zeros(capacity, dtype=torch.int32, device=device)
        torch.accelerator.synchronize()
        dist.barrier(group=group)

    def supports(self, x: torch.Tensor, out: torch.Tensor) -> bool:
        if (
            x.dim() != 2
            or out.dim() != 2
            or x.dtype != torch.bfloat16
            or out.dtype != torch.bfloat16
            or x.shape[1] != self.hidden
            or out.shape[1] != self.hidden
            or x.shape[0] % self.world != 0
        ):
            return False
        rows = x.shape[0] // self.world
        return (
            rows > 0
            and out.shape[0] == rows
            and x.is_contiguous()
            and out.is_contiguous()
            and x.data_ptr() % FRAGMENT_BYTES == 0
            and out.data_ptr() % FRAGMENT_BYTES == 0
        )

    def __call__(
        self,
        x: torch.Tensor,
        out: torch.Tensor,
        add_in: torch.Tensor | None = None,
        topk_ids_all: torch.Tensor | None = None,
        placement_mode: int = 0,
    ) -> None:
        total_rows = out.shape[0]
        stream = current_cu_stream()
        add_ptr = Int64(add_in.data_ptr()) if add_in is not None else Int64(0)
        if (
            topk_ids_all is not None
            and topk_ids_all.is_cuda
            and topk_ids_all.dtype == torch.int32
            and topk_ids_all.dim() == 2
            and topk_ids_all.shape[0] == x.shape[0]
            and topk_ids_all.is_contiguous()
        ):
            tid_ptr = Int64(topk_ids_all.data_ptr())
            topk = Int32(topk_ids_all.shape[1])
            pmode = Int32(placement_mode)
        else:
            tid_ptr = Int64(0)
            topk = Int32(0)
            pmode = Int32(0)
        off = 0
        while off < total_rows:
            tile = min(total_rows - off, self.capacity)
            self.kernel(
                Int64(x.data_ptr()),
                Int64(out.data_ptr()),
                add_ptr,
                Int64(self.peers.data_ptr()),
                Int64(self.gens.data_ptr()),
                tid_ptr,
                Int32(self.rank),
                Int32(tile),
                Int32(total_rows),
                Int32(off),
                topk,
                pmode,
                Int32(min(tile, self.ctas)),
                stream,
            )
            off += tile

    def post_collapse(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        comb_mix: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.post_collapse_kernel is not None
        total_rows = residual.shape[0]
        residual_out = torch.empty_like(residual)
        layer_input = torch.empty(
            (total_rows, self.hidden), dtype=torch.bfloat16, device=residual.device
        )
        post_c = post_mix.reshape(total_rows, HC).contiguous()
        comb_c = comb_mix.contiguous()
        pre_stride = pre_mix.stride(0)
        stream = current_cu_stream()
        off = 0
        while off < total_rows:
            tile = min(total_rows - off, self.capacity)
            self.post_collapse_kernel(
                Int64(x.data_ptr()),
                Int64(self.peers.data_ptr()),
                Int64(self.gens.data_ptr()),
                Int32(self.rank),
                Int32(tile),
                Int32(total_rows),
                Int32(off),
                Int64(residual.data_ptr()),
                Int64(post_c.data_ptr()),
                Int64(comb_c.data_ptr()),
                Int64(pre_mix.data_ptr()),
                Int32(pre_stride),
                Int64(norm_weight.data_ptr()),
                Int64(residual_out.data_ptr()),
                Int64(layer_input.data_ptr()),
                Float32(norm_eps),
                Int32(min(tile, 48)),
                stream,
            )
            off += tile
        return residual_out, layer_input

    def supports_post_collapse_ep6(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
        weight: torch.Tensor,
    ) -> bool:
        if (
            self.post_collapse_ep6_kernel is None
            or x.dim() != 2
            or x.dtype != torch.bfloat16
            or x.shape[1] != self.hidden
            or x.shape[0] % self.world != 0
            or not x.is_contiguous()
            or x.data_ptr() % FRAGMENT_BYTES != 0
        ):
            return False
        rows = x.shape[0] // self.world
        return (
            rows > 0
            and residual.dim() == 3
            and residual.shape == (rows, HC, self.hidden)
            and residual.dtype == torch.bfloat16
            and residual.is_contiguous()
            and residual.data_ptr() % FRAGMENT_BYTES == 0
            and post.dtype == torch.float32
            and post.numel() == rows * HC
            and post.is_contiguous()
            and comb.dtype == torch.float32
            and comb.shape == (rows, HC, HC)
            and comb.is_contiguous()
            and pre.dtype == torch.float32
            and pre.dim() == 2
            and pre.shape == (rows, HC)
            and pre.stride(1) == 1
            and weight.dtype == torch.bfloat16
            and weight.shape == (self.hidden,)
            and weight.is_contiguous()
            and weight.data_ptr() % FRAGMENT_BYTES == 0
        )

    def post_collapse_ep6(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        comb_mix: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
        add_in: torch.Tensor | None = None,
        topk_ids_all: torch.Tensor | None = None,
        placement_mode: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.post_collapse_ep6_kernel is not None
        total_rows = residual.shape[0]
        residual_out = torch.empty_like(residual)
        layer_input = torch.empty(
            (total_rows, self.hidden), dtype=torch.bfloat16, device=residual.device
        )
        post_c = post_mix.reshape(total_rows, HC).contiguous()
        comb_c = comb_mix.contiguous()
        pre_stride = pre_mix.stride(0)
        add_ptr = Int64(add_in.data_ptr()) if add_in is not None else Int64(0)
        if (
            topk_ids_all is not None
            and topk_ids_all.is_cuda
            and topk_ids_all.dtype == torch.int32
            and topk_ids_all.dim() == 2
            and topk_ids_all.shape[0] == x.shape[0]
            and topk_ids_all.is_contiguous()
        ):
            tid_ptr = Int64(topk_ids_all.data_ptr())
            topk = Int32(topk_ids_all.shape[1])
            pmode = Int32(placement_mode)
        else:
            tid_ptr = Int64(0)
            topk = Int32(0)
            pmode = Int32(0)
        stream = current_cu_stream()
        off = 0
        while off < total_rows:
            tile = min(total_rows - off, self.capacity)
            self.post_collapse_ep6_kernel(
                Int64(x.data_ptr()),
                add_ptr,
                Int64(self.peers.data_ptr()),
                Int64(self.gens.data_ptr()),
                tid_ptr,
                Int32(self.rank),
                Int32(tile),
                Int32(total_rows),
                Int32(off),
                topk,
                pmode,
                Int64(residual.data_ptr()),
                Int64(post_c.data_ptr()),
                Int64(comb_c.data_ptr()),
                Int64(pre_mix.data_ptr()),
                Int32(pre_stride),
                Int64(norm_weight.data_ptr()),
                Int64(residual_out.data_ptr()),
                Int64(layer_input.data_ptr()),
                Float32(norm_eps),
                Int32(min(tile, self.ctas)),
                stream,
            )
            off += tile
        return residual_out, layer_input


class DirectInt8ReduceScatterPostCollapse:
    """TP=2 (world==2) 1-hop Direct Block-32 INT8 ReduceScatter fused with
    `PostCollapse` (residual post-mix + collapse + RMSNorm), hiding the
    4-stream residual HBM read behind PIX P2P flight and eliminating the
    intermediate `[S, H]` BF16 write/read + `mhcPostCollapse` launch."""

    def __init__(self, hidden: int, capacity: int):
        assert hidden % 32 == 0 and (hidden // 32) % 8 == 0
        self.hidden = hidden
        self.world = 2
        self.capacity = capacity
        self.data_frags = hidden // 16
        self.num_groups = hidden // 32
        self.scale_frags = self.num_groups // 8
        self.total_frags = self.data_frags + self.scale_frags
        self.warps = self.data_frags // 32
        assert self.data_frags % 32 == 0 and self.data_frags <= 1024

    @cute.jit
    def slot(
        self, gen: Int32, src: Int32, row: Int32, frag: Int32
    ) -> Int64:
        return (
            ((Int64(gen) * self.world + src) * self.capacity + row)
            * self.total_frags
            + frag
        ) * FRAGMENT_BYTES

    @cute.jit
    def __call__(
        self,
        x: Int64,
        peers: Int64,
        gens: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        eps: Float32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            sums: cute.struct.MemRange[Float32, self.warps]

        self.kernel(
            x,
            peers,
            gens,
            rank,
            rows,
            total_rows,
            row_off,
            residual,
            post,
            comb,
            pre,
            pre_stride,
            weight,
            residual_out,
            layer_input,
            eps,
            Storage,
        ).launch(grid=(ctas, 1, 1), block=[self.data_frags, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        peers: Int64,
        gens: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        eps: Float32,
        Storage: cutlass.Constexpr,
    ):
        DF = self.data_frags
        hidden = self.hidden
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(Storage)
        sSums = storage.sums.get_tensor(cute.make_layout(self.warps))
        lane = tid & 31
        base_lane = lane & 16
        sfrag_idx = tid >> 4
        grp_in_frag = (lane & 15) >> 1
        w_idx = grp_in_frag >> 1
        dst = Int32(1) - rank
        dst_peer = load_u64(peers + Int64(dst) * 8)
        mailbox = load_u64(peers + Int64(rank) * 8)
        sent = Uint32(SENT_I8)
        col0 = Int64(tid) * 32  # byte offset of 16 bf16 elements (2 * VEC * 2)
        col1 = col0 + Int64(16)
        w0_words = load_words(weight + col0, 4)
        w1_words = load_words(weight + col1, 4)
        w0 = unpack(w0_words)
        w1 = unpack(w1_words)

        acc = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        in_w = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)

        while row < rows:
            g_row = row_off + row
            gen_addr = gens + Int64(row) * 4
            gen = load_s32(gen_addr)

            # 1. Quantize & push peer half over PIX immediately.
            base = (
                x
                + ((Int64(dst) * total_rows + g_row) * (DF * 2) + Int64(tid) * 2)
                * FRAGMENT_BYTES
            )
            f0 = unpack(load_fragment(base))
            f1 = unpack(load_fragment(base + FRAGMENT_BYTES))
            amax = Float32(0.0)
            for i in cutlass.range_constexpr(8):
                v0 = f0[i]
                a0 = v0 if v0 >= Float32(0.0) else -v0
                v1 = f1[i]
                a1 = v1 if v1 >= Float32(0.0) else -v1
                amax = a0 if a0 > amax else amax
                amax = a1 if a1 > amax else amax
            peer_amax = cute.arch.shuffle_sync_bfly(amax, offset=1)
            g_amax = peer_amax if peer_amax > amax else amax
            sc_raw = g_amax * Float32(1.0 / 127.0)
            sc = sc_raw if sc_raw > Float32(1e-12) else Float32(1e-12)
            sc_bf16_u32 = pack_bf16x2(sc, sc)
            sc_q = unpack([sc_bf16_u32, Uint32(0), Uint32(0), Uint32(0)])[0]
            inv_sc = Float32(1.0) / sc_q
            q0 = pack_i8x4(f0[0], f0[1], f0[2], f0[3], inv_sc)
            q1 = pack_i8x4(f0[4], f0[5], f0[6], f0[7], inv_sc)
            q2 = pack_i8x4(f1[0], f1[1], f1[2], f1[3], inv_sc)
            q3 = pack_i8x4(f1[4], f1[5], f1[6], f1[7], inv_sc)
            store_fragment_ring(
                dst_peer + self.slot(gen, rank, row, tid),
                [q0, q1, q2, q3],
            )
            sc0 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 0)
            sc1 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 2)
            sc2 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 4)
            sc3 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 6)
            sc4 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 8)
            sc5 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 10)
            sc6 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 12)
            sc7 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 14)
            if (lane & 15) == 0:
                store_fragment_ring(
                    dst_peer + self.slot(gen, rank, row, DF + sfrag_idx),
                    [
                        pack_bf16x2(sc0, sc1),
                        pack_bf16x2(sc2, sc3),
                        pack_bf16x2(sc4, sc5),
                        pack_bf16x2(sc6, sc7),
                    ],
                )

            # 2. Overlap local half + 4-stream residual + mHC mix loads with PIX flight!
            obase_in = (
                x
                + ((Int64(rank) * total_rows + g_row) * (DF * 2) + Int64(tid) * 2)
                * FRAGMENT_BYTES
            )
            of0 = unpack(load_fragment(obase_in))
            of1 = unpack(load_fragment(obase_in + FRAGMENT_BYTES))
            for i in cutlass.range_constexpr(8):
                acc[i] = of0[i]
                acc[8 + i] = of1[i]

            streams0 = Int64(g_row) * (HC * hidden * 2) + col0
            streams1 = Int64(g_row) * (HC * hidden * 2) + col1
            r0_w = [load_words(residual + streams0 + j * hidden * 2, 4) for j in range(HC)]
            r1_w = [load_words(residual + streams1 + j * hidden * 2, 4) for j in range(HC)]
            p = load_f32x4(pre + Int64(g_row) * Int64(pre_stride) * 4)
            q = load_f32x4(post + Int64(g_row) * (HC * 4))
            c = [load_f32x4(comb + (Int64(g_row) * HC + k) * (HC * 4)) for k in range(HC)]

            # 3. Poll peer INT8 contribution, dequantize, reduce, and reset mailbox.
            sc_w0 = Uint32(0)
            sc_w1 = Uint32(0)
            sc_w2 = Uint32(0)
            sc_w3 = Uint32(0)
            if (lane & 15) == 0:
                poll_i8_no_reset(
                    mailbox + self.slot(gen, dst, row, DF + sfrag_idx), in_w
                )
                sc_w0 = in_w[0]
                sc_w1 = in_w[1]
                sc_w2 = in_w[2]
                sc_w3 = in_w[3]
            b0 = cute.arch.shuffle_sync(sc_w0, offset=base_lane)
            b1 = cute.arch.shuffle_sync(sc_w1, offset=base_lane)
            b2 = cute.arch.shuffle_sync(sc_w2, offset=base_lane)
            b3 = cute.arch.shuffle_sync(sc_w3, offset=base_lane)
            poll_i8_no_reset(mailbox + self.slot(gen, dst, row, tid), in_w)
            sw = b0 if w_idx == 0 else (b1 if w_idx == 1 else (b2 if w_idx == 2 else b3))
            in_sc_pair = unpack([sw, Uint32(0), Uint32(0), Uint32(0)])
            in_sc = in_sc_pair[0] if (grp_in_frag & 1) == 0 else in_sc_pair[1]
            d0 = unpack_i8x4(in_w[0], in_sc)
            d1 = unpack_i8x4(in_w[1], in_sc)
            d2 = unpack_i8x4(in_w[2], in_sc)
            d3 = unpack_i8x4(in_w[3], in_sc)
            for i in cutlass.range_constexpr(4):
                acc[0 + i] = acc[0 + i] + d0[i]
                acc[4 + i] = acc[4 + i] + d1[i]
                acc[8 + i] = acc[8 + i] + d2[i]
                acc[12 + i] = acc[12 + i] + d3[i]
            store_fragment_ring(mailbox + self.slot(gen, dst, row, tid), [sent] * WORDS)
            if (lane & 15) == 0:
                store_fragment_ring(
                    mailbox + self.slot(gen, dst, row, DF + sfrag_idx),
                    [sent] * WORDS,
                )

            # 4. Exact PostCollapse (post-mix, stream update, collapse, RMSNorm).
            # Round reduced x to BF16 to match unfused DirectInt8ReduceScatter -> PostCollapse.
            _, xs0 = rounded([acc[e] for e in range(8)])
            _, xs1 = rounded([acc[8 + e] for e in range(8)])
            r0 = [unpack(r0_w[j]) for j in range(HC)]
            r1 = [unpack(r1_w[j]) for j in range(HC)]
            mixed0 = []
            mixed1 = []
            for j in cutlass.range_constexpr(HC):
                vals0 = []
                vals1 = []
                for e in cutlass.range_constexpr(8):
                    v0 = q[j] * xs0[e]
                    v1 = q[j] * xs1[e]
                    for k in cutlass.range_constexpr(HC):
                        v0 = fma(c[k][j], r0[k][e], v0)
                        v1 = fma(c[k][j], r1[k][e], v1)
                    vals0.append(v0)
                    vals1.append(v1)
                ow0, ov0 = rounded(vals0)
                ow1, ov1 = rounded(vals1)
                store_words(residual_out + streams0 + j * hidden * 2, ow0)
                store_words(residual_out + streams1 + j * hidden * 2, ow1)
                mixed0.append(ov0)
                mixed1.append(ov1)

            col_v0 = []
            col_v1 = []
            for e in cutlass.range_constexpr(8):
                v0 = p[0] * mixed0[0][e]
                v1 = p[0] * mixed1[0][e]
                for j in cutlass.range_constexpr(1, HC):
                    v0 = fma(p[j], mixed0[j][e], v0)
                    v1 = fma(p[j], mixed1[j][e], v1)
                col_v0.append(v0)
                col_v1.append(v1)
            _, col_v0 = rounded(col_v0)
            _, col_v1 = rounded(col_v1)
            squares = Float32(0.0)
            for e in cutlass.range_constexpr(8):
                squares = fma(col_v0[e], col_v0[e], squares)
                squares = fma(col_v1[e], col_v1[e], squares)
            squares = warp_sum(squares, 32)
            if lane == 0:
                sSums[tid >> 5] = squares
            cute.arch.barrier()
            total = sSums[0]
            for i in cutlass.range_constexpr(1, self.warps):
                total = total + sSums[i]
            inv_rms = cute.math.rsqrt(total / Float32(hidden) + eps)
            store_words(
                layer_input + Int64(g_row) * (hidden * 2) + col0,
                pack([col_v0[e] * inv_rms * w0[e] for e in range(8)]),
            )
            store_words(
                layer_input + Int64(g_row) * (hidden * 2) + col1,
                pack([col_v1[e] * inv_rms * w1[e] for e in range(8)]),
            )
            if tid == 0:
                store_u32(gen_addr, Uint32((gen + 1) % LAMPORT_GENERATIONS))
            row += ctas


@cache
def _direct_int8_rs_post_collapse_kernel(
    device_index: int, hidden: int, capacity: int
):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            DirectInt8ReduceScatterPostCollapse(hidden, capacity),
            *(Int64(0),) * 3,
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(0),
            *(Int64(0),) * 4,
            Int32(4),
            *(Int64(0),) * 3,
            Float32(1e-6),
            Int32(1),
            make_fake_stream(),
        )


class DirectInt8ReduceScatterPostCollapseEP6:
    """Wave 53: EP=6 (world==6) 1-hop Direct Block-32 INT8 ReduceScatter + active-peer
    skip + shared_output add_in fused with `PostCollapse` (residual update + collapse +
    RMSNorm). Eliminates 37x `mhcPostCollapse` + intermediate HBM roundtrip for S=4..31
    (prose c=16, c=48, c=64) while hiding the 4-stream residual load behind PCIe flight!"""

    def __init__(self, hidden: int, capacity: int):
        assert hidden % 32 == 0 and (hidden // 32) % 8 == 0
        self.hidden = hidden
        self.world = 6
        self.capacity = capacity
        self.data_frags = hidden // 16
        self.num_groups = hidden // 32
        self.scale_frags = self.num_groups // 8
        self.total_frags = self.data_frags + self.scale_frags
        self.warps = self.data_frags // 32
        assert self.data_frags % 32 == 0 and self.data_frags <= 1024

    @cute.jit
    def slot(self, gen: Int32, src: Int32, row: Int32, frag: Int32) -> Int64:
        return (
            ((Int64(gen) * self.world + src) * self.capacity + row)
            * self.total_frags
            + frag
        ) * FRAGMENT_BYTES

    @cute.jit
    def __call__(
        self,
        x: Int64,
        add_in: Int64,
        peers: Int64,
        gens: Int64,
        topk_ids_all: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
        topk: Int32,
        placement_mode: Int32,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        eps: Float32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            sums: cute.struct.MemRange[Float32, self.warps]

        self.kernel(
            x,
            add_in,
            peers,
            gens,
            topk_ids_all,
            rank,
            rows,
            total_rows,
            row_off,
            topk,
            placement_mode,
            residual,
            post,
            comb,
            pre,
            pre_stride,
            weight,
            residual_out,
            layer_input,
            eps,
            Storage,
        ).launch(grid=(ctas, 1, 1), block=[self.data_frags, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        add_in: Int64,
        peers: Int64,
        gens: Int64,
        topk_ids_all: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
        topk: Int32,
        placement_mode: Int32,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        eps: Float32,
        Storage: cutlass.Constexpr,
    ):
        W = 6
        DF = self.data_frags
        hidden = self.hidden
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(Storage)
        sSums = storage.sums.get_tensor(cute.make_layout(self.warps))
        lane = tid & 31
        base_lane = lane & 16
        sfrag_idx = tid >> 4
        grp_in_frag = (lane & 15) >> 1
        w_idx = grp_in_frag >> 1
        mailbox = load_u64(peers + Int64(rank) * 8)
        sent = Uint32(SENT_I8)
        col0 = Int64(tid) * 32
        col1 = col0 + Int64(16)
        w0 = unpack(load_words(weight + col0, 4))
        w1 = unpack(load_words(weight + col1, 4))

        acc = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        in_w = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)

        while row < rows:
            g_row = row_off + row
            gen_addr = gens + Int64(row) * 4
            gen = load_s32(gen_addr)

            # 1. Quantize & push active slices to 5 peers immediately.
            for h in cutlass.range_constexpr(W - 1):
                dst = (rank + h + 1) % W
                dst_active = topk_ids_all == Int64(0)
                if not dst_active:
                    if placement_mode != Int32(0):
                        dmask = _token_active_mask_ep6(
                            topk_ids_all,
                            Int64(dst) * total_rows + g_row,
                            topk,
                            placement_mode,
                        )
                        dst_active = ((dmask >> rank) & Int32(1)) != Int32(0)
                    else:
                        dst_active = (
                            load_s32(
                                topk_ids_all
                                + (Int64(dst) * total_rows + g_row) * topk * 4
                            )
                            >= Int32(0)
                        )
                if dst_active:
                    dst_peer = load_u64(peers + Int64(dst) * 8)
                    base = (
                        x
                        + ((Int64(dst) * total_rows + g_row) * (DF * 2) + Int64(tid) * 2)
                        * FRAGMENT_BYTES
                    )
                    f0 = unpack(load_fragment(base))
                    f1 = unpack(load_fragment(base + FRAGMENT_BYTES))
                    amax = Float32(0.0)
                    for i in cutlass.range_constexpr(8):
                        v0 = f0[i]
                        a0 = v0 if v0 >= Float32(0.0) else -v0
                        v1 = f1[i]
                        a1 = v1 if v1 >= Float32(0.0) else -v1
                        amax = a0 if a0 > amax else amax
                        amax = a1 if a1 > amax else amax
                    peer_amax = cute.arch.shuffle_sync_bfly(amax, offset=1)
                    g_amax = peer_amax if peer_amax > amax else amax
                    sc_raw = g_amax * Float32(1.0 / 127.0)
                    sc = sc_raw if sc_raw > Float32(1e-12) else Float32(1e-12)
                    sc_bf16_u32 = pack_bf16x2(sc, sc)
                    sc_q = unpack([sc_bf16_u32, Uint32(0), Uint32(0), Uint32(0)])[0]
                    inv_sc = Float32(1.0) / sc_q
                    q0 = pack_i8x4(f0[0], f0[1], f0[2], f0[3], inv_sc)
                    q1 = pack_i8x4(f0[4], f0[5], f0[6], f0[7], inv_sc)
                    q2 = pack_i8x4(f1[0], f1[1], f1[2], f1[3], inv_sc)
                    q3 = pack_i8x4(f1[4], f1[5], f1[6], f1[7], inv_sc)
                    store_fragment_ring(
                        dst_peer + self.slot(gen, rank, row, tid),
                        [q0, q1, q2, q3],
                    )
                    sc0 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 0)
                    sc1 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 2)
                    sc2 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 4)
                    sc3 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 6)
                    sc4 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 8)
                    sc5 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 10)
                    sc6 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 12)
                    sc7 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 14)
                    if (lane & 15) == 0:
                        store_fragment_ring(
                            dst_peer + self.slot(gen, rank, row, DF + sfrag_idx),
                            [
                                pack_bf16x2(sc0, sc1),
                                pack_bf16x2(sc2, sc3),
                                pack_bf16x2(sc4, sc5),
                                pack_bf16x2(sc6, sc7),
                            ],
                        )

            # 2. Overlap local shard + 4-stream residual + mHC coeffs with PCIe flight!
            my_mask = Int32(0xFFFF)
            if topk_ids_all != Int64(0):
                if placement_mode != Int32(0):
                    my_mask = _token_active_mask_ep6(
                        topk_ids_all,
                        Int64(rank) * total_rows + g_row,
                        topk,
                        placement_mode,
                    )
                else:
                    if (
                        load_s32(
                            topk_ids_all
                            + (Int64(rank) * total_rows + g_row) * topk * 4
                        )
                        < Int32(0)
                    ):
                        my_mask = Int32(0)

            streams0 = Int64(g_row) * (HC * hidden * 2) + col0
            streams1 = Int64(g_row) * (HC * hidden * 2) + col1
            r0_w = [load_words(residual + streams0 + j * hidden * 2, 4) for j in range(HC)]
            r1_w = [load_words(residual + streams1 + j * hidden * 2, 4) for j in range(HC)]
            p = load_f32x4(pre + Int64(g_row) * Int64(pre_stride) * 4)
            q = load_f32x4(post + Int64(g_row) * (HC * 4))
            c = [load_f32x4(comb + (Int64(g_row) * HC + k) * (HC * 4)) for k in range(HC)]

            if ((my_mask >> rank) & Int32(1)) != Int32(0):
                obase_in = (
                    x
                    + ((Int64(rank) * total_rows + g_row) * (DF * 2) + Int64(tid) * 2)
                    * FRAGMENT_BYTES
                )
                of0 = unpack(load_fragment(obase_in))
                of1 = unpack(load_fragment(obase_in + FRAGMENT_BYTES))
                for i in cutlass.range_constexpr(8):
                    acc[i] = of0[i]
                    acc[8 + i] = of1[i]
            else:
                for i in cutlass.range_constexpr(16):
                    acc[i] = Float32(0.0)

            # 3. Poll active peers, dequant, accumulate, add shared_output, reset mailboxes.
            if my_mask != Int32(0):
                for h in cutlass.range_constexpr(W - 1):
                    src = (rank + W - (h + 1)) % W
                    if ((my_mask >> src) & Int32(1)) != Int32(0):
                        sc_w0 = Uint32(0)
                        sc_w1 = Uint32(0)
                        sc_w2 = Uint32(0)
                        sc_w3 = Uint32(0)
                        if (lane & 15) == 0:
                            poll_i8_no_reset(
                                mailbox + self.slot(gen, src, row, DF + sfrag_idx), in_w
                            )
                            sc_w0 = in_w[0]
                            sc_w1 = in_w[1]
                            sc_w2 = in_w[2]
                            sc_w3 = in_w[3]
                        b0 = cute.arch.shuffle_sync(sc_w0, offset=base_lane)
                        b1 = cute.arch.shuffle_sync(sc_w1, offset=base_lane)
                        b2 = cute.arch.shuffle_sync(sc_w2, offset=base_lane)
                        b3 = cute.arch.shuffle_sync(sc_w3, offset=base_lane)
                        poll_i8_no_reset(
                            mailbox + self.slot(gen, src, row, tid), in_w
                        )
                        sw = b0 if w_idx == 0 else (b1 if w_idx == 1 else (b2 if w_idx == 2 else b3))
                        in_sc_pair = unpack([sw, Uint32(0), Uint32(0), Uint32(0)])
                        in_sc = in_sc_pair[0] if (grp_in_frag & 1) == 0 else in_sc_pair[1]
                        d0 = unpack_i8x4(in_w[0], in_sc)
                        d1 = unpack_i8x4(in_w[1], in_sc)
                        d2 = unpack_i8x4(in_w[2], in_sc)
                        d3 = unpack_i8x4(in_w[3], in_sc)
                        for i in cutlass.range_constexpr(4):
                            acc[0 + i] = acc[0 + i] + d0[i]
                            acc[4 + i] = acc[4 + i] + d1[i]
                            acc[8 + i] = acc[8 + i] + d2[i]
                            acc[12 + i] = acc[12 + i] + d3[i]
                        store_fragment_ring(
                            mailbox + self.slot(gen, src, row, tid), [sent] * WORDS
                        )
                        if (lane & 15) == 0:
                            store_fragment_ring(
                                mailbox + self.slot(gen, src, row, DF + sfrag_idx),
                                [sent] * WORDS,
                            )

            if add_in != Int64(0):
                abase = (
                    add_in
                    + (Int64(g_row) * (DF * 2) + Int64(tid) * 2) * FRAGMENT_BYTES
                )
                af0 = unpack(load_fragment(abase))
                af1 = unpack(load_fragment(abase + FRAGMENT_BYTES))
                for i in cutlass.range_constexpr(8):
                    acc[i] = acc[i] + af0[i]
                    acc[8 + i] = acc[8 + i] + af1[i]

            # 4. Exact PostCollapse (post-mix, stream update, collapse, RMSNorm).
            _, xs0 = rounded([acc[e] for e in range(8)])
            _, xs1 = rounded([acc[8 + e] for e in range(8)])
            r0 = [unpack(r0_w[j]) for j in range(HC)]
            r1 = [unpack(r1_w[j]) for j in range(HC)]
            mixed0 = []
            mixed1 = []
            for j in cutlass.range_constexpr(HC):
                vals0 = []
                vals1 = []
                for e in cutlass.range_constexpr(8):
                    v0 = q[j] * xs0[e]
                    v1 = q[j] * xs1[e]
                    for k in cutlass.range_constexpr(HC):
                        v0 = fma(c[k][j], r0[k][e], v0)
                        v1 = fma(c[k][j], r1[k][e], v1)
                    vals0.append(v0)
                    vals1.append(v1)
                ow0, ov0 = rounded(vals0)
                ow1, ov1 = rounded(vals1)
                store_words(residual_out + streams0 + j * hidden * 2, ow0)
                store_words(residual_out + streams1 + j * hidden * 2, ow1)
                mixed0.append(ov0)
                mixed1.append(ov1)

            col_v0 = []
            col_v1 = []
            for e in cutlass.range_constexpr(8):
                v0 = p[0] * mixed0[0][e]
                v1 = p[0] * mixed1[0][e]
                for j in cutlass.range_constexpr(1, HC):
                    v0 = fma(p[j], mixed0[j][e], v0)
                    v1 = fma(p[j], mixed1[j][e], v1)
                col_v0.append(v0)
                col_v1.append(v1)
            _, col_v0 = rounded(col_v0)
            _, col_v1 = rounded(col_v1)
            squares = Float32(0.0)
            for e in cutlass.range_constexpr(8):
                squares = fma(col_v0[e], col_v0[e], squares)
                squares = fma(col_v1[e], col_v1[e], squares)
            squares = warp_sum(squares, 32)
            if lane == 0:
                sSums[tid >> 5] = squares
            cute.arch.barrier()
            total = sSums[0]
            for i in cutlass.range_constexpr(1, self.warps):
                total = total + sSums[i]
            inv_rms = cute.math.rsqrt(total / Float32(hidden) + eps)
            store_words(
                layer_input + Int64(g_row) * (hidden * 2) + col0,
                pack([col_v0[e] * inv_rms * w0[e] for e in range(8)]),
            )
            store_words(
                layer_input + Int64(g_row) * (hidden * 2) + col1,
                pack([col_v1[e] * inv_rms * w1[e] for e in range(8)]),
            )
            if tid == 0:
                store_u32(gen_addr, Uint32((gen + 1) % LAMPORT_GENERATIONS))
            row += ctas


@cache
def _direct_int8_rs_post_collapse_ep6_kernel(
    device_index: int, hidden: int, capacity: int
):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            DirectInt8ReduceScatterPostCollapseEP6(hidden, capacity),
            *(Int64(0),) * 5,
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(6),
            Int32(1),
            *(Int64(0),) * 4,
            Int32(4),
            *(Int64(0),) * 3,
            Float32(1e-6),
            Int32(1),
            make_fake_stream(),
        )


class AmpereRowInt8ReduceScatter:
    """CUDA-graph-safe tiled Bidirectional Block-32 INT8 Ring ReduceScatter."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        hidden: int,
        capacity: int,
        device: torch.device,
    ):
        assert hidden % 32 == 0 and (hidden // 32) % 8 == 0
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.hidden = hidden
        self.capacity = capacity
        self.ctas = current_platform.num_compute_units(device.index)
        op = RingInt8ReduceScatterRows(hidden, self.world, capacity)
        self.kernel = _ring_int8_rs_kernel(device.index, hidden, self.world, capacity)
        self.mailbox = symm_mem.empty(
            op.mailbox_bytes() // 4, dtype=torch.uint32, device=device
        )
        handle = symm_mem.rendezvous(self.mailbox, group)
        self.peers = torch.tensor(
            handle.buffer_ptrs, dtype=torch.int64, device=device
        )
        self.mailbox.fill_(SENT_I8)
        self.gens = torch.zeros(capacity, dtype=torch.int32, device=device)
        torch.accelerator.synchronize()
        dist.barrier(group=group)

    def supports(self, x: torch.Tensor, out: torch.Tensor) -> bool:
        if (
            x.dim() != 2
            or out.dim() != 2
            or x.dtype != torch.bfloat16
            or out.dtype != torch.bfloat16
            or x.shape[1] != self.hidden
            or out.shape[1] != self.hidden
            or x.shape[0] % self.world != 0
        ):
            return False
        rows = x.shape[0] // self.world
        return (
            rows > 0
            and out.shape[0] == rows
            and x.is_contiguous()
            and out.is_contiguous()
            and x.data_ptr() % FRAGMENT_BYTES == 0
            and out.data_ptr() % FRAGMENT_BYTES == 0
        )

    def __call__(
        self,
        x: torch.Tensor,
        out: torch.Tensor,
        add_in: torch.Tensor | None = None,
    ) -> None:
        total_rows = out.shape[0]
        stream = current_cu_stream()
        add_ptr = Int64(add_in.data_ptr()) if add_in is not None else Int64(0)
        off = 0
        while off < total_rows:
            tile = min(total_rows - off, self.capacity)
            self.kernel(
                Int64(x.data_ptr()),
                Int64(out.data_ptr()),
                add_ptr,
                Int64(self.peers.data_ptr()),
                Int64(self.gens.data_ptr()),
                Int32(self.rank),
                Int32(tile),
                Int32(total_rows),
                Int32(off),
                Int32(_optimal_ring_ctas(tile, self.ctas)),
                stream,
            )
            off += tile


@cache
def _direct_rs_kernel(
    device_index: int, hidden: int, world: int, capacity: int, slot_base: int
):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            DirectReduceScatterRows(hidden, world, capacity, slot_base),
            *(Int64(0),) * 4,
            Int32(0),
            Int32(1),
            Int32(1),
            make_fake_stream(),
        )


@cache
def _ring_rs_kernel(
    device_index: int, hidden: int, world: int, capacity: int, slot_base: int
):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            RingReduceScatterRows(hidden, world, capacity, slot_base),
            *(Int64(0),) * 4,
            Int32(0),
            Int32(1),
            Int32(1),
            make_fake_stream(),
        )


class AmpereRowAllGather:
    """CUDA-graph-safe Lamport row-wise AllGather (Direct 1-hop + Push-Ring)."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        row_bytes: int,
        capacity: int,
        device: torch.device,
        ring_min_rows: int = 16,
        direct_max_ctas: int | None = None,
    ):
        assert row_bytes % FRAGMENT_BYTES == 0
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.row_bytes = row_bytes
        self.capacity = capacity
        self.fragments = row_bytes // FRAGMENT_BYTES
        self.ctas = current_platform.num_compute_units(device.index)
        self.direct_ctas = (
            min(direct_max_ctas, self.ctas)
            if direct_max_ctas is not None and direct_max_ctas > 0
            else self.ctas
        )
        self.use_ring = (
            self.world > 2
            and capacity > ring_min_rows
            and self.fragments <= 1024
        )
        self.ring_min_rows = ring_min_rows if self.use_ring else capacity + 1
        direct_cap = min(capacity, ring_min_rows) if self.use_ring else capacity

        direct_bytes = DirectAllGatherRows(
            self.fragments, self.world, direct_cap, 0
        ).mailbox_bytes()
        ring_bytes = (
            RingAllGatherRows(
                self.fragments, self.world, capacity, direct_bytes
            ).mailbox_bytes()
            if self.use_ring
            else 0
        )
        total_bytes = direct_bytes + ring_bytes
        use_meta_only = (
            self.row_bytes == 1024 and self.world == 6 and not self.use_ring
        )
        self.direct_kernel = (
            None
            if use_meta_only
            else _direct_ag_kernel(
                device.index, self.fragments, self.world, direct_cap, 0
            )
        )
        self.ring_kernel = (
            _ring_ag_kernel(
                device.index, self.fragments, self.world, capacity, direct_bytes
            )
            if self.use_ring
            else None
        )
        self.mailbox = symm_mem.empty(
            total_bytes // 4, dtype=torch.int32, device=device
        )
        handle = symm_mem.rendezvous(self.mailbox, group)
        self.peers = torch.tensor(
            handle.buffer_ptrs, dtype=torch.int64, device=device
        )
        self.mailbox.fill_(torch.iinfo(torch.int32).min)
        self.direct_gens = torch.zeros(
            direct_cap * (self.world - 1), dtype=torch.int32, device=device
        )
        self.ring_gens = (
            torch.zeros(capacity, dtype=torch.int32, device=device)
            if self.use_ring
            else None
        )
        self.meta_kernel = (
            _direct_ag_meta_kernel(device.index, self.world, direct_cap, 6, 0)
            if use_meta_only
            else None
        )
        torch.accelerator.synchronize()
        dist.barrier(group=group)

    def call_meta(
        self, tw: torch.Tensor, tid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.meta_kernel is None:
            return None
        rows = tw.shape[0]
        n_blks = (rows + 15) // 16
        if (
            rows <= 0
            or n_blks > self.capacity
            or tw.shape[1] != 6
            or tid.shape != (rows, 6)
            or tw.dtype != torch.float32
            or tid.dtype != torch.int32
            or not tw.is_contiguous()
            or not tid.is_contiguous()
        ):
            return None
        out_tw = tw.new_empty((self.world * rows, 6))
        out_tid = tid.new_empty((self.world * rows, 6))
        self.meta_kernel(
            Int64(tw.data_ptr()),
            Int64(tid.data_ptr()),
            Int64(out_tw.data_ptr()),
            Int64(out_tid.data_ptr()),
            Int64(self.peers.data_ptr()),
            Int64(self.direct_gens.data_ptr()),
            Int32(self.rank),
            Int32(rows),
            Int32(n_blks),
            Int32(min(n_blks * (self.world - 1), self.direct_ctas)),
            current_cu_stream(),
        )
        return out_tw, out_tid

    def supports(self, local: torch.Tensor, out: torch.Tensor) -> bool:
        rows = local.shape[0] if local.dim() == 2 else 0
        max_rows_ok = rows > 0 if self.ring_kernel is not None else (0 < rows <= self.capacity)
        return (
            max_rows_ok
            and out.dim() == 2
            and local.dtype == out.dtype
            and local.shape[1] * local.element_size() == self.row_bytes
            and out.shape == (self.world * rows, local.shape[1])
            and local.is_contiguous()
            and out.is_contiguous()
            and local.data_ptr() % FRAGMENT_BYTES == 0
            and out.data_ptr() % FRAGMENT_BYTES == 0
        )

    def __call__(self, local: torch.Tensor, out: torch.Tensor) -> None:
        rows = local.shape[0]
        stream = current_cu_stream()
        if self.ring_kernel is not None and rows > self.ring_min_rows:
            assert self.ring_gens is not None
            off = 0
            while off < rows:
                tile = min(rows - off, self.capacity)
                self.ring_kernel(
                    Int64(local.data_ptr()),
                    Int64(out.data_ptr()),
                    Int64(self.peers.data_ptr()),
                    Int64(self.ring_gens.data_ptr()),
                    Int32(self.rank),
                    Int32(tile),
                    Int32(rows),
                    Int32(off),
                    Int32(_optimal_ring_ctas(tile, self.ctas)),
                    stream,
                )
                off += tile
        else:
            self.direct_kernel(
                Int64(local.data_ptr()),
                Int64(out.data_ptr()),
                Int64(self.peers.data_ptr()),
                Int64(self.direct_gens.data_ptr()),
                Int32(self.rank),
                Int32(rows),
                Int32(min(rows * (self.world - 1), self.direct_ctas)),
                stream,
            )


class DirectAllGatherMeta:
    """Wave 52B: Single-kernel 1-RTT fused Lamport AllGather for (topk_weights, topk_ids).

    Packs 16 tokens x 64B = 1024B per block (64 threads x 16B/thread) directly from
    `(tw_local, tid_local)` into `(out_tw, out_tid)`, sharing `AmpereRowAllGather`'s
    exact 1024B-row mailbox layout (0 extra VRAM) and eliminating all 5 PyTorch
    pack/unpack elementwise kernels (~0.44 ms/step on prose c=192!).
    """

    def __init__(self, world: int, capacity: int, topk: int = 6, slot_base: int = 0):
        assert 1 <= topk <= 8
        self.world = world
        self.capacity = capacity
        self.topk = topk
        self.fragments = 64  # 16 tokens * 4 fragments/token = 1024B/blk
        self.slot_base = slot_base

    @cute.jit
    def slot(self, generation: Int32, source: Int32, blk: Int32, frag: Int32) -> Int64:
        return self.slot_base + (
            ((Int64(generation) * self.world + source) * self.capacity + blk)
            * self.fragments
            + frag
        ) * FRAGMENT_BYTES

    @cute.jit
    def __call__(
        self,
        tw_local: Int64,
        tid_local: Int64,
        tw_out: Int64,
        tid_out: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        rows: Int32,
        n_blks: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            tw_local,
            tid_local,
            tw_out,
            tid_out,
            peers,
            generations,
            rank,
            rows,
            n_blks,
        ).launch(grid=(ctas, 1, 1), block=[self.fragments, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        tw_local: Int64,
        tid_local: Int64,
        tw_out: Int64,
        tid_out: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        rows: Int32,
        n_blks: Int32,
    ):
        tk = self.topk
        W = self.world
        tid, _, _ = cute.arch.thread_idx()
        unit, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        mailbox = load_u64(peers + Int64(rank) * 8)
        sentinel = Uint32(NEGATIVE_ZERO_F32_BITS)
        tok_in_blk = tid >> 2  # 0..15
        sub = tid & 3  # 0,1 = tw; 2,3 = tid
        is_id = sub >= 2
        base_k = (sub & 1) * 4
        src_ptr = tid_local if is_id else tw_local
        dst_ptr = tid_out if is_id else tw_out
        send_w = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)
        in_w = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)

        total_units = n_blks * (W - 1)
        while unit < total_units:
            blk = unit // (W - 1)
            hop = (unit % (W - 1)) + 1
            dest_rank = (rank + hop) % W
            src_rank = (rank + W - hop) % W
            dest_peer = load_u64(peers + Int64(dest_rank) * 8)
            gen_addr = generations + Int64(unit) * 4
            gen = load_s32(gen_addr)
            tok = blk * 16 + tok_in_blk

            if tok < rows:
                sbase = src_ptr + (Int64(tok) * tk) * 4
                for k in cutlass.range_constexpr(WORDS):
                    ik = base_k + k
                    if ik < tk:
                        send_w[k] = sanitize_sentinel(
                            Uint32(load_s32(sbase + Int64(ik) * 4))
                        )
                    else:
                        send_w[k] = Uint32(0)
            else:
                for k in cutlass.range_constexpr(WORDS):
                    send_w[k] = Uint32(0)

            svals = [send_w[k] for k in range(WORDS)]
            store_fragment_ring(
                dest_peer + self.slot(gen, rank, blk, tid), svals
            )
            if hop == 1 and tok < rows:
                obase = dst_ptr + ((Int64(rank) * rows + tok) * tk) * 4
                for k in cutlass.range_constexpr(WORDS):
                    ik = base_k + k
                    if ik < tk:
                        store_u32(obase + Int64(ik) * 4, svals[k])

            poll_i32_no_reset(mailbox + self.slot(gen, src_rank, blk, tid), in_w)
            if tok < rows:
                rbase = dst_ptr + ((Int64(src_rank) * rows + tok) * tk) * 4
                for k in cutlass.range_constexpr(WORDS):
                    ik = base_k + k
                    if ik < tk:
                        store_u32(rbase + Int64(ik) * 4, in_w[k])

            store_fragment_ring(
                mailbox + self.slot(gen, src_rank, blk, tid), [sentinel] * WORDS
            )
            cute.arch.barrier()
            if tid == 0:
                store_u32(gen_addr, Uint32((gen + 1) % LAMPORT_GENERATIONS))
            unit += ctas


@cache
def _direct_ag_meta_kernel(
    device_index: int, world: int, capacity: int, topk: int, slot_base: int
):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            DirectAllGatherMeta(world, capacity, topk, slot_base),
            *(Int64(0),) * 6,
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(1),
            make_fake_stream(),
        )


class DirectReduceScatterActiveBF16(DirectReduceScatterRows):
    """Wave 52B: 1-hop Lamport BF16 ReduceScatter with active-rank skip + add_in fusion.

    Shares `DirectReduceScatterRows`'s exact mailbox layout (0 extra VRAM). For EP=6
    at c=1 (`S=1..3`), skipping idle DP ranks & inactive expert peers cuts PCIe
    traffic ~6x and fuses `shared_output` add_in!
    """

    @cute.jit
    def __call__(
        self,
        x: Int64,
        out: Int64,
        add_in: Int64,
        peers: Int64,
        generations: Int64,
        topk_ids_all: Int64,
        rank: Int32,
        rows: Int32,
        topk: Int32,
        placement_mode: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x, out, add_in, peers, generations, topk_ids_all, rank, rows, topk, placement_mode
        ).launch(grid=(ctas, 1, 1), block=[self.fragments, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        out: Int64,
        add_in: Int64,
        peers: Int64,
        generations: Int64,
        topk_ids_all: Int64,
        rank: Int32,
        rows: Int32,
        topk: Int32,
        placement_mode: Int32,
    ):
        W = self.world
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        mailbox = load_u64(peers + Int64(rank) * 8)
        sentinel = Uint32(NEGATIVE_ZERO_BF16_PAIR)
        my_bit = Int32(1) << rank
        acc = cute.make_rmem_tensor(cute.make_layout(VEC), Float32)
        words = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)

        while row < rows:
            generation_address = generations + Int64(row) * 4
            generation = load_s32(generation_address)

            for h in cutlass.range_constexpr(W - 1):
                dst = (rank + h + 1) % W
                m_dst = (
                    _token_active_mask_ep6(
                        topk_ids_all, Int64(dst) * Int64(rows) + Int64(row), topk, placement_mode
                    )
                    if W == 6
                    else Int32(-1)
                )
                if (m_dst & my_bit) != Int32(0):
                    dst_peer = load_u64(peers + Int64(dst) * 8)
                    frag = load_fragment(
                        x + ((Int64(dst) * rows + row) * self.fragments + tid) * FRAGMENT_BYTES
                    )
                    clean = [sanitize_negative_zero_u32(w) for w in frag]
                    store_fragment_ring(
                        dst_peer + self.slot(generation, rank, row, tid),
                        clean,
                    )

            m_me = (
                _token_active_mask_ep6(
                    topk_ids_all, Int64(rank) * Int64(rows) + Int64(row), topk, placement_mode
                )
                if W == 6
                else Int32(-1)
            )
            if (m_me & my_bit) != Int32(0):
                own_f = unpack(
                    load_fragment(
                        x + ((Int64(rank) * rows + row) * self.fragments + tid) * FRAGMENT_BYTES
                    )
                )
                for i in cutlass.range_constexpr(VEC):
                    acc[i] = own_f[i]
            else:
                for i in cutlass.range_constexpr(VEC):
                    acc[i] = Float32(0.0)

            for h in cutlass.range_constexpr(W - 1):
                src = (rank + W - (h + 1)) % W
                if (m_me & (Int32(1) << src)) != Int32(0):
                    poll_no_reset(
                        mailbox + self.slot(generation, src, row, tid),
                        words,
                    )
                    in_f = unpack([words[k] for k in range(WORDS)])
                    for i in cutlass.range_constexpr(VEC):
                        acc[i] = acc[i] + in_f[i]

            if add_in != Int64(0):
                af = unpack(
                    load_fragment(add_in + (Int64(row) * self.fragments + tid) * FRAGMENT_BYTES)
                )
                for i in cutlass.range_constexpr(VEC):
                    acc[i] = acc[i] + af[i]

            packed = [pack_bf16x2(acc[2 * k], acc[2 * k + 1]) for k in range(WORDS)]
            store_global_u32x4(
                out + (Int64(row) * self.fragments + tid) * FRAGMENT_BYTES,
                packed,
            )

            for h in cutlass.range_constexpr(W - 1):
                src = (rank + W - (h + 1)) % W
                if (m_me & (Int32(1) << src)) != Int32(0):
                    store_fragment_ring(
                        mailbox + self.slot(generation, src, row, tid),
                        [sentinel] * WORDS,
                    )

            cute.arch.barrier()
            if tid == 0:
                store_u32(
                    generation_address,
                    Uint32((generation + 1) % LAMPORT_GENERATIONS),
                )
            row += ctas


class DirectReduceScatterPostCollapseBF16(DirectReduceScatterRows):
    """Wave 52B: 1-hop Lamport BF16 ReduceScatter (world=2 TP SP or world=6 EP)
    fused with active-rank skip + add_in (shared_output) + mHC PostCollapse.

    Shares `AmpereRowReduceScatter`'s exact mailbox layout (0 extra VRAM). Eliminates
    80x `mhcPostCollapse` + 40x `CUDAFunctor_add` + ~83% idle EP RS traffic at c=1!
    """

    def __init__(self, hidden: int, world: int, capacity: int, slot_base: int = 0):
        super().__init__(hidden, world, capacity, slot_base)
        self.warps = self.fragments // 32
        assert self.fragments % 32 == 0

    @cute.jit
    def __call__(
        self,
        x: Int64,
        add_in: Int64,
        peers: Int64,
        generations: Int64,
        topk_ids_all: Int64,
        rank: Int32,
        rows: Int32,
        topk: Int32,
        placement_mode: Int32,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        eps: Float32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            sums: cute.struct.MemRange[Float32, self.warps]

        self.kernel(
            x,
            add_in,
            peers,
            generations,
            topk_ids_all,
            rank,
            rows,
            topk,
            placement_mode,
            residual,
            post,
            comb,
            pre,
            pre_stride,
            weight,
            residual_out,
            layer_input,
            eps,
            Storage,
        ).launch(grid=(ctas, 1, 1), block=[self.fragments, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        add_in: Int64,
        peers: Int64,
        generations: Int64,
        topk_ids_all: Int64,
        rank: Int32,
        rows: Int32,
        topk: Int32,
        placement_mode: Int32,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        eps: Float32,
        Storage: cutlass.Constexpr,
    ):
        W = self.world
        hidden = self.hidden
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        lane = tid & 31
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(Storage)
        sSums = storage.sums.get_tensor(cute.make_layout(self.warps))
        mailbox = load_u64(peers + Int64(rank) * 8)
        sentinel = Uint32(NEGATIVE_ZERO_BF16_PAIR)
        my_bit = Int32(1) << rank
        col = Int64(tid) * (VEC * 2)
        w = unpack(load_words(weight + col, 4))
        acc = cute.make_rmem_tensor(cute.make_layout(VEC), Float32)
        words = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)

        while row < rows:
            generation_address = generations + Int64(row) * 4
            generation = load_s32(generation_address)

            # 1. Push only active peer chunks immediately.
            for h in cutlass.range_constexpr(W - 1):
                dst = (rank + h + 1) % W
                m_dst = (
                    _token_active_mask_ep6(
                        topk_ids_all, Int64(dst) * Int64(rows) + Int64(row), topk, placement_mode
                    )
                    if W == 6
                    else Int32(-1)
                )
                if (m_dst & my_bit) != Int32(0):
                    dst_peer = load_u64(peers + Int64(dst) * 8)
                    frag = load_fragment(
                        x + ((Int64(dst) * rows + row) * self.fragments + tid) * FRAGMENT_BYTES
                    )
                    clean = [sanitize_negative_zero_u32(w_i) for w_i in frag]
                    store_fragment_ring(
                        dst_peer + self.slot(generation, rank, row, tid),
                        clean,
                    )

            # 2. Overlap local chunk + 4-stream residual + mHC mix loads with P2P flight!
            m_me = (
                _token_active_mask_ep6(
                    topk_ids_all, Int64(rank) * Int64(rows) + Int64(row), topk, placement_mode
                )
                if W == 6
                else Int32(-1)
            )
            if (m_me & my_bit) != Int32(0):
                own_f = unpack(
                    load_fragment(
                        x + ((Int64(rank) * rows + row) * self.fragments + tid) * FRAGMENT_BYTES
                    )
                )
                for i in cutlass.range_constexpr(VEC):
                    acc[i] = own_f[i]
            else:
                for i in cutlass.range_constexpr(VEC):
                    acc[i] = Float32(0.0)

            streams = Int64(row) * (HC * hidden * 2) + col
            r_w = [load_words(residual + streams + j * hidden * 2, 4) for j in range(HC)]
            p = load_f32x4(pre + Int64(row) * Int64(pre_stride) * 4)
            q = load_f32x4(post + Int64(row) * (HC * 4))
            c = [load_f32x4(comb + (Int64(row) * HC + k) * (HC * 4)) for k in range(HC)]

            # 3. Poll only active peers, reduce, add optional shared_output, reset mailbox.
            for h in cutlass.range_constexpr(W - 1):
                src = (rank + W - (h + 1)) % W
                if (m_me & (Int32(1) << src)) != Int32(0):
                    poll_no_reset(
                        mailbox + self.slot(generation, src, row, tid),
                        words,
                    )
                    in_f = unpack([words[k] for k in range(WORDS)])
                    for i in cutlass.range_constexpr(VEC):
                        acc[i] = acc[i] + in_f[i]

            if add_in != Int64(0):
                af = unpack(
                    load_fragment(add_in + (Int64(row) * self.fragments + tid) * FRAGMENT_BYTES)
                )
                for i in cutlass.range_constexpr(VEC):
                    acc[i] = acc[i] + af[i]

            for h in cutlass.range_constexpr(W - 1):
                src = (rank + W - (h + 1)) % W
                if (m_me & (Int32(1) << src)) != Int32(0):
                    store_fragment_ring(
                        mailbox + self.slot(generation, src, row, tid),
                        [sentinel] * WORDS,
                    )

            # 4. Exact PostCollapse epilogue (bit-exact with unfused RS -> PostCollapse).
            _, xs = rounded([acc[i] for i in range(VEC)])
            r = [unpack(r_w[j]) for j in range(HC)]
            mixed = []
            for j in cutlass.range_constexpr(HC):
                vals = []
                for e in cutlass.range_constexpr(VEC):
                    v = q[j] * xs[e]
                    for k in cutlass.range_constexpr(HC):
                        v = fma(c[k][j], r[k][e], v)
                    vals.append(v)
                ow, ov = rounded(vals)
                store_words(residual_out + streams + j * hidden * 2, ow)
                mixed.append(ov)

            col_v = []
            for e in cutlass.range_constexpr(VEC):
                v = p[0] * mixed[0][e]
                for j in cutlass.range_constexpr(1, HC):
                    v = fma(p[j], mixed[j][e], v)
                col_v.append(v)
            _, col_v = rounded(col_v)
            squares = Float32(0.0)
            for e in cutlass.range_constexpr(VEC):
                squares = fma(col_v[e], col_v[e], squares)
            squares = warp_sum(squares, 32)
            if lane == 0:
                sSums[tid >> 5] = squares
            cute.arch.barrier()
            total = sSums[0]
            for i in cutlass.range_constexpr(1, self.warps):
                total = total + sSums[i]
            inv_rms = cute.math.rsqrt(total / Float32(hidden) + eps)
            store_words(
                layer_input + Int64(row) * (hidden * 2) + col,
                pack([col_v[e] * inv_rms * w[e] for e in range(VEC)]),
            )

            cute.arch.barrier()
            if tid == 0:
                store_u32(
                    generation_address,
                    Uint32((generation + 1) % LAMPORT_GENERATIONS),
                )
            row += ctas


@cache
def _direct_rs_active_bf16_kernel(
    device_index: int, hidden: int, world: int, capacity: int, slot_base: int
):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            DirectReduceScatterActiveBF16(hidden, world, capacity, slot_base),
            *(Int64(0),) * 6,
            Int32(0),
            Int32(1),
            Int32(6),
            Int32(0),
            Int32(1),
            make_fake_stream(),
        )


@cache
def _direct_rs_pc_bf16_kernel(
    device_index: int, hidden: int, world: int, capacity: int, slot_base: int
):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            DirectReduceScatterPostCollapseBF16(hidden, world, capacity, slot_base),
            *(Int64(0),) * 5,
            Int32(0),
            Int32(1),
            Int32(6),
            Int32(0),
            *(Int64(0),) * 4,
            Int32(HC),
            *(Int64(0),) * 3,
            Float32(1e-6),
            Int32(1),
            make_fake_stream(),
        )


class AmpereRowReduceScatter:
    """CUDA-graph-safe Lamport BF16 ReduceScatter (Direct 1-hop + Push-Ring)."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        hidden: int,
        capacity: int,
        device: torch.device,
        ring_min_rows: int = 16,
    ):
        assert hidden % VEC == 0
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.hidden = hidden
        self.capacity = capacity
        self.ctas = current_platform.num_compute_units(device.index)
        self.use_ring = self.world > 2 and capacity > ring_min_rows
        self.ring_min_rows = ring_min_rows if self.use_ring else capacity + 1
        direct_cap = min(capacity, ring_min_rows) if self.use_ring else capacity

        direct_bytes = DirectReduceScatterRows(
            hidden, self.world, direct_cap, 0
        ).mailbox_bytes()
        ring_bytes = (
            RingReduceScatterRows(
                hidden, self.world, capacity, direct_bytes
            ).mailbox_bytes()
            if self.use_ring
            else 0
        )
        total_bytes = direct_bytes + ring_bytes
        self.direct_kernel = (
            None
            if self.world == 6
            else _direct_rs_kernel(
                device.index, hidden, self.world, direct_cap, 0
            )
        )
        self.direct_active_kernel = (
            _direct_rs_active_bf16_kernel(
                device.index, hidden, self.world, direct_cap, 0
            )
            if self.world == 6
            else None
        )
        self.direct_pc_kernel = (
            _direct_rs_pc_bf16_kernel(
                device.index, hidden, self.world, direct_cap, 0
            )
            if (self.world in (2, 6) and (hidden // VEC) % 32 == 0)
            else None
        )
        self.ring_kernel = (
            _ring_rs_kernel(
                device.index, hidden, self.world, capacity, direct_bytes
            )
            if self.use_ring
            else None
        )
        # Initialize every 16-bit BF16 lane to 0x8000 (BF16 negative zero).
        self.mailbox = symm_mem.empty(
            total_bytes // 2, dtype=torch.int16, device=device
        )
        handle = symm_mem.rendezvous(self.mailbox, group)
        self.peers = torch.tensor(
            handle.buffer_ptrs, dtype=torch.int64, device=device
        )
        self.mailbox.fill_(torch.iinfo(torch.int16).min)
        self.direct_gens = torch.zeros(
            direct_cap, dtype=torch.int32, device=device
        )
        self.ring_gens = (
            torch.zeros(capacity, dtype=torch.int32, device=device)
            if self.use_ring
            else None
        )
        self.direct_cap = direct_cap
        torch.accelerator.synchronize()
        dist.barrier(group=group)

    def supports_post_collapse(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
        weight: torch.Tensor,
    ) -> bool:
        if (
            self.direct_pc_kernel is None
            or x.dim() != 2
            or x.dtype != torch.bfloat16
            or x.shape[1] != self.hidden
            or x.shape[0] % self.world != 0
            or not x.is_contiguous()
            or x.data_ptr() % FRAGMENT_BYTES != 0
        ):
            return False
        rows = x.shape[0] // self.world
        return (
            0 < rows <= min(self.direct_cap, self.ring_min_rows)
            and residual.dim() == 3
            and residual.shape == (rows, HC, self.hidden)
            and residual.dtype == torch.bfloat16
            and residual.is_contiguous()
            and residual.data_ptr() % FRAGMENT_BYTES == 0
            and post.dtype == torch.float32
            and post.numel() == rows * HC
            and post.is_contiguous()
            and comb.dtype == torch.float32
            and comb.shape == (rows, HC, HC)
            and comb.is_contiguous()
            and pre.dtype == torch.float32
            and pre.dim() == 2
            and pre.shape == (rows, HC)
            and pre.stride(1) == 1
            and weight.dtype == torch.bfloat16
            and weight.shape == (self.hidden,)
            and weight.is_contiguous()
            and weight.data_ptr() % FRAGMENT_BYTES == 0
        )

    def post_collapse(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        add_in: torch.Tensor | None = None,
        topk_ids_all: torch.Tensor | None = None,
        placement_mode: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = residual.shape[0]
        residual_out = torch.empty_like(residual)
        layer_input = residual.new_empty((rows, self.hidden))
        add_ptr = Int64(add_in.data_ptr()) if add_in is not None else Int64(0)
        if (
            self.world == 6
            and topk_ids_all is not None
            and topk_ids_all.is_cuda
            and topk_ids_all.dtype == torch.int32
            and topk_ids_all.dim() == 2
            and topk_ids_all.shape[0] == 6 * rows
            and topk_ids_all.is_contiguous()
        ):
            tid_ptr = Int64(topk_ids_all.data_ptr())
            topk = int(topk_ids_all.shape[1])
            pmode = placement_mode if topk <= 6 else 0
        else:
            tid_ptr = Int64(0)
            topk = 6
            pmode = 0
        self.direct_pc_kernel(
            Int64(x.data_ptr()),
            add_ptr,
            Int64(self.peers.data_ptr()),
            Int64(self.direct_gens.data_ptr()),
            tid_ptr,
            Int32(self.rank),
            Int32(rows),
            Int32(topk),
            Int32(pmode),
            Int64(residual.data_ptr()),
            Int64(post.data_ptr()),
            Int64(comb.data_ptr()),
            Int64(pre.data_ptr()),
            Int32(pre.stride(0)),
            Int64(weight.data_ptr()),
            Int64(residual_out.data_ptr()),
            Int64(layer_input.data_ptr()),
            Float32(eps),
            Int32(min(rows, self.ctas)),
            current_cu_stream(),
        )
        return residual_out, layer_input

    def supports(self, x: torch.Tensor, out: torch.Tensor) -> bool:
        if (
            x.dim() != 2
            or out.dim() != 2
            or x.dtype != torch.bfloat16
            or out.dtype != torch.bfloat16
            or x.shape[1] != self.hidden
            or out.shape[1] != self.hidden
            or x.shape[0] % self.world != 0
        ):
            return False
        rows = x.shape[0] // self.world
        return (
            0 < rows <= self.capacity
            and out.shape[0] == rows
            and x.is_contiguous()
            and out.is_contiguous()
            and x.data_ptr() % FRAGMENT_BYTES == 0
            and out.data_ptr() % FRAGMENT_BYTES == 0
        )

    def __call__(
        self,
        x: torch.Tensor,
        out: torch.Tensor,
        add_in: torch.Tensor | None = None,
        topk_ids_all: torch.Tensor | None = None,
        placement_mode: int = 0,
    ) -> None:
        rows = out.shape[0]
        if self.ring_kernel is not None and rows > self.ring_min_rows:
            assert self.ring_gens is not None
            self.ring_kernel(
                Int64(x.data_ptr()),
                Int64(out.data_ptr()),
                Int64(self.peers.data_ptr()),
                Int64(self.ring_gens.data_ptr()),
                Int32(self.rank),
                Int32(rows),
                Int32(min(rows, self.ctas)),
                current_cu_stream(),
            )
        elif self.direct_active_kernel is not None and (
            self.direct_kernel is None or add_in is not None or topk_ids_all is not None
        ):
            add_ptr = Int64(add_in.data_ptr()) if add_in is not None else Int64(0)
            if (
                self.world == 6
                and topk_ids_all is not None
                and topk_ids_all.is_cuda
                and topk_ids_all.dtype == torch.int32
                and topk_ids_all.dim() == 2
                and topk_ids_all.shape[0] == 6 * rows
                and topk_ids_all.is_contiguous()
            ):
                tid_ptr = Int64(topk_ids_all.data_ptr())
                topk = int(topk_ids_all.shape[1])
                pmode = placement_mode if topk <= 6 else 0
            else:
                tid_ptr = Int64(0)
                topk = 6
                pmode = 0
            self.direct_active_kernel(
                Int64(x.data_ptr()),
                Int64(out.data_ptr()),
                add_ptr,
                Int64(self.peers.data_ptr()),
                Int64(self.direct_gens.data_ptr()),
                tid_ptr,
                Int32(self.rank),
                Int32(rows),
                Int32(topk),
                Int32(pmode),
                Int32(min(rows, self.ctas)),
                current_cu_stream(),
            )
        else:
            self.direct_kernel(
                Int64(x.data_ptr()),
                Int64(out.data_ptr()),
                Int64(self.peers.data_ptr()),
                Int64(self.direct_gens.data_ptr()),
                Int32(self.rank),
                Int32(rows),
                Int32(min(rows, self.ctas)),
                current_cu_stream(),
            )


class DirectAllToAllRows:
    """1-hop tiled Lamport AllToAll along dim 0 for `[world, total_slot, row_bytes]`.

    CUDA-graph safe, zero NCCL. Each rank sends `send[dst, row_off:row_off+tile]`
    to peer `dst` and receives `recv[src, row_off:row_off+tile]` from peer `src`.
    """

    def __init__(self, fragments: int, world: int, capacity: int, slot_base: int = 0):
        self.fragments = fragments
        self.world = world
        self.capacity = capacity
        self.slot_base = slot_base
        self.threads = min(fragments, MAX_DIRECT_THREADS)
        self.passes = -(-fragments // self.threads)

    def mailbox_bytes(self) -> int:
        return (
            LAMPORT_GENERATIONS
            * self.world
            * self.capacity
            * self.fragments
            * FRAGMENT_BYTES
        )

    @cute.jit
    def slot(
        self, generation: Int32, source: Int32, row: Int32, fragment: Int32
    ) -> Int64:
        return self.slot_base + (
            ((Int64(generation) * self.world + source) * self.capacity + row)
            * self.fragments
            + fragment
        ) * FRAGMENT_BYTES

    @cute.jit
    def __call__(
        self,
        send: Int64,
        recv: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        tile_rows: Int32,
        total_rows: Int32,
        row_off: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            send, recv, peers, generations, rank, tile_rows, total_rows, row_off
        ).launch(grid=(ctas, 1, 1), block=[self.threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        send: Int64,
        recv: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        tile_rows: Int32,
        total_rows: Int32,
        row_off: Int32,
    ):
        world = self.world
        tid, _, _ = cute.arch.thread_idx()
        unit, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        mailbox = load_u64(peers + Int64(rank) * 8)
        sentinel = Uint32(NEGATIVE_ZERO_F32_BITS)

        while unit < tile_rows * (world - 1):
            r = unit // (world - 1)
            hop = unit % (world - 1) + 1
            global_row = row_off + r
            generation_address = generations + Int64(unit) * 4
            generation = load_s32(generation_address)
            dst = (rank + hop) % world
            src = (rank + world - hop) % world
            destination = load_u64(peers + Int64(dst) * 8)

            for i in cutlass.range_constexpr(self.passes):
                fragment = tid + i * self.threads
                if fragment < self.fragments:
                    words = load_fragment(
                        send
                        + ((Int64(dst) * total_rows + global_row) * self.fragments + fragment)
                        * FRAGMENT_BYTES
                    )
                    clean = [sanitize_sentinel(w) for w in words]
                    store_fragment_ring(
                        destination + self.slot(generation, rank, r, fragment),
                        clean,
                    )
                    if hop == 1:
                        own = load_fragment(
                            send
                            + ((Int64(rank) * total_rows + global_row) * self.fragments + fragment)
                            * FRAGMENT_BYTES
                        )
                        store_global_u32x4(
                            recv
                            + ((Int64(rank) * total_rows + global_row) * self.fragments + fragment)
                            * FRAGMENT_BYTES,
                            own,
                        )

            for i in cutlass.range_constexpr(self.passes):
                fragment = tid + i * self.threads
                if fragment < self.fragments:
                    in_addr = mailbox + self.slot(generation, src, r, fragment)
                    words = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)
                    poll_i32_no_reset(in_addr, words)
                    store_global_u32x4(
                        recv
                        + ((Int64(src) * total_rows + global_row) * self.fragments + fragment)
                        * FRAGMENT_BYTES,
                        [words[k] for k in range(WORDS)],
                    )

            for i in cutlass.range_constexpr(self.passes):
                fragment = tid + i * self.threads
                if fragment < self.fragments:
                    store_fragment_ring(
                        mailbox + self.slot(generation, src, r, fragment),
                        [sentinel] * WORDS,
                    )

            cute.arch.barrier()
            if tid == 0:
                store_u32(
                    generation_address,
                    Uint32((generation + 1) % LAMPORT_GENERATIONS),
                )
            unit += ctas


@cache
def _direct_a2a_kernel(
    device_index: int, fragments: int, world: int, capacity: int, slot_base: int
):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            DirectAllToAllRows(fragments, world, capacity, slot_base),
            *(Int64(0),) * 4,
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(1),
            make_fake_stream(),
        )


class AmpereRowAllToAll:
    """CUDA-graph-safe tiled 1-hop Lamport AllToAll along dim 0."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        row_bytes: int,
        capacity: int,
        device: torch.device,
    ):
        assert row_bytes % FRAGMENT_BYTES == 0
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.row_bytes = row_bytes
        self.capacity = capacity
        self.fragments = row_bytes // FRAGMENT_BYTES
        self.ctas = current_platform.num_compute_units(device.index)
        total_bytes = DirectAllToAllRows(
            self.fragments, self.world, capacity, 0
        ).mailbox_bytes()
        self.kernel = _direct_a2a_kernel(
            device.index, self.fragments, self.world, capacity, 0
        )
        self.mailbox = symm_mem.empty(
            total_bytes // 4, dtype=torch.int32, device=device
        )
        handle = symm_mem.rendezvous(self.mailbox, group)
        self.peers = torch.tensor(
            handle.buffer_ptrs, dtype=torch.int64, device=device
        )
        self.mailbox.fill_(torch.iinfo(torch.int32).min)
        self.gens = torch.zeros(
            capacity * (self.world - 1), dtype=torch.int32, device=device
        )
        torch.accelerator.synchronize()
        dist.barrier(group=group)

    def supports(self, send: torch.Tensor, recv: torch.Tensor, slot: int) -> bool:
        return (
            slot > 0
            and send.dim() == 2
            and recv.dim() == 2
            and send.dtype == recv.dtype
            and send.shape == (self.world * slot, send.shape[1])
            and recv.shape == send.shape
            and send.shape[1] * send.element_size() == self.row_bytes
            and send.is_contiguous()
            and recv.is_contiguous()
            and send.data_ptr() % FRAGMENT_BYTES == 0
            and recv.data_ptr() % FRAGMENT_BYTES == 0
        )

    def __call__(self, send: torch.Tensor, recv: torch.Tensor, slot: int) -> None:
        stream = current_cu_stream()
        off = 0
        while off < slot:
            tile = min(slot - off, self.capacity)
            ctas = min(self.ctas, tile * (self.world - 1))
            self.kernel(
                Int64(send.data_ptr()),
                Int64(recv.data_ptr()),
                Int64(self.peers.data_ptr()),
                Int64(self.gens.data_ptr()),
                Int32(self.rank),
                Int32(tile),
                Int32(slot),
                Int32(off),
                Int32(ctas),
                stream,
            )
            off += tile


class DirectInt8AllGatherRows:
    """Zero-barrier 1-hop Block-32 INT8 Lamport AllGather for BF16 `[rows, hidden]`.

    Uses warp-local scale shuffle (16 threads = 8 groups = 1 scale fragment) for
    zero shared memory and zero CTA barriers inside the push/poll loop, cutting
    PCIe traffic by 1.88x vs BF16 (rel_l2 ~ 0.0055).
    """

    def __init__(self, hidden: int, world: int, capacity: int):
        assert hidden % 512 == 0
        self.hidden = hidden
        self.world = world
        self.capacity = capacity
        self.data_frags = hidden // 16
        self.num_groups = hidden // 32
        self.scale_frags = self.num_groups // 8
        self.total_frags = self.data_frags + self.scale_frags

    def mailbox_bytes(self) -> int:
        return (
            LAMPORT_GENERATIONS
            * self.world
            * self.capacity
            * self.total_frags
            * FRAGMENT_BYTES
        )

    @cute.jit
    def slot(
        self, gen: Int32, src: Int32, row: Int32, frag: Int32
    ) -> Int64:
        return (
            ((Int64(gen) * self.world + src) * self.capacity + row)
            * self.total_frags
            + frag
        ) * FRAGMENT_BYTES

    @cute.jit
    def __call__(
        self,
        local: Int64,
        out: Int64,
        peers: Int64,
        gens: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            local, out, peers, gens, rank, rows, total_rows, row_off
        ).launch(grid=(ctas, 1, 1), block=[self.data_frags, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        local: Int64,
        out: Int64,
        peers: Int64,
        gens: Int64,
        rank: Int32,
        rows: Int32,
        total_rows: Int32,
        row_off: Int32,
    ):
        W = self.world
        DF = self.data_frags
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        lane = tid & 31
        base_lane = lane & 16
        sfrag_idx = tid >> 4
        grp_in_frag = (lane & 15) >> 1
        w_idx = grp_in_frag >> 1
        mailbox = load_u64(peers + Int64(rank) * 8)
        sent = Uint32(SENT_I8)
        in_w = cute.make_rmem_tensor(cute.make_layout(WORDS), Uint32)

        while row < rows:
            g_row = row_off + row
            gen_addr = gens + Int64(row) * 4
            gen = load_s32(gen_addr)

            lbase = local + (Int64(g_row) * (DF * 2) + Int64(tid) * 2) * FRAGMENT_BYTES
            raw0 = load_fragment(lbase)
            raw1 = load_fragment(lbase + FRAGMENT_BYTES)
            # Copy local rank's own shard verbatim into out.
            own_base = (
                out
                + ((Int64(rank) * total_rows + g_row) * (DF * 2) + Int64(tid) * 2)
                * FRAGMENT_BYTES
            )
            store_global_u32x4(own_base, raw0)
            store_global_u32x4(own_base + FRAGMENT_BYTES, raw1)

            f0 = unpack(raw0)
            f1 = unpack(raw1)
            amax = Float32(0.0)
            for i in cutlass.range_constexpr(8):
                v0 = f0[i]
                a0 = v0 if v0 >= Float32(0.0) else -v0
                v1 = f1[i]
                a1 = v1 if v1 >= Float32(0.0) else -v1
                amax = a0 if a0 > amax else amax
                amax = a1 if a1 > amax else amax
            peer_amax = cute.arch.shuffle_sync_bfly(amax, offset=1)
            g_amax = peer_amax if peer_amax > amax else amax
            sc_raw = g_amax * Float32(1.0 / 127.0)
            sc = sc_raw if sc_raw > Float32(1e-12) else Float32(1e-12)
            sc_bf16_u32 = pack_bf16x2(sc, sc)
            sc_q = unpack([sc_bf16_u32, Uint32(0), Uint32(0), Uint32(0)])[0]
            inv_sc = Float32(1.0) / sc_q
            q0 = pack_i8x4(f0[0], f0[1], f0[2], f0[3], inv_sc)
            q1 = pack_i8x4(f0[4], f0[5], f0[6], f0[7], inv_sc)
            q2 = pack_i8x4(f1[0], f1[1], f1[2], f1[3], inv_sc)
            q3 = pack_i8x4(f1[4], f1[5], f1[6], f1[7], inv_sc)
            sc0 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 0)
            sc1 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 2)
            sc2 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 4)
            sc3 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 6)
            sc4 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 8)
            sc5 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 10)
            sc6 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 12)
            sc7 = cute.arch.shuffle_sync(sc_q, offset=base_lane + 14)
            w0 = pack_bf16x2(sc0, sc1)
            w1 = pack_bf16x2(sc2, sc3)
            w2 = pack_bf16x2(sc4, sc5)
            w3 = pack_bf16x2(sc6, sc7)

            for h in cutlass.range_constexpr(W - 1):
                dst = (rank + h + 1) % W
                dst_peer = load_u64(peers + Int64(dst) * 8)
                store_fragment_ring(
                    dst_peer + self.slot(gen, rank, row, tid),
                    [q0, q1, q2, q3],
                )
                if (lane & 15) == 0:
                    store_fragment_ring(
                        dst_peer + self.slot(gen, rank, row, DF + sfrag_idx),
                        [w0, w1, w2, w3],
                    )

            for h in cutlass.range_constexpr(W - 1):
                src = (rank + W - (h + 1)) % W
                sc_w0 = Uint32(0)
                sc_w1 = Uint32(0)
                sc_w2 = Uint32(0)
                sc_w3 = Uint32(0)
                if (lane & 15) == 0:
                    poll_i8_no_reset(
                        mailbox + self.slot(gen, src, row, DF + sfrag_idx), in_w
                    )
                    sc_w0 = in_w[0]
                    sc_w1 = in_w[1]
                    sc_w2 = in_w[2]
                    sc_w3 = in_w[3]
                b0 = cute.arch.shuffle_sync(sc_w0, offset=base_lane)
                b1 = cute.arch.shuffle_sync(sc_w1, offset=base_lane)
                b2 = cute.arch.shuffle_sync(sc_w2, offset=base_lane)
                b3 = cute.arch.shuffle_sync(sc_w3, offset=base_lane)
                poll_i8_no_reset(
                    mailbox + self.slot(gen, src, row, tid), in_w
                )
                sw = b0 if w_idx == 0 else (b1 if w_idx == 1 else (b2 if w_idx == 2 else b3))
                in_sc_pair = unpack([sw, Uint32(0), Uint32(0), Uint32(0)])
                in_sc = in_sc_pair[0] if (grp_in_frag & 1) == 0 else in_sc_pair[1]
                d0 = unpack_i8x4(in_w[0], in_sc)
                d1 = unpack_i8x4(in_w[1], in_sc)
                d2 = unpack_i8x4(in_w[2], in_sc)
                d3 = unpack_i8x4(in_w[3], in_sc)
                p0 = [
                    pack_bf16x2(d0[0], d0[1]),
                    pack_bf16x2(d0[2], d0[3]),
                    pack_bf16x2(d1[0], d1[1]),
                    pack_bf16x2(d1[2], d1[3]),
                ]
                p1 = [
                    pack_bf16x2(d2[0], d2[1]),
                    pack_bf16x2(d2[2], d2[3]),
                    pack_bf16x2(d3[0], d3[1]),
                    pack_bf16x2(d3[2], d3[3]),
                ]
                obase = (
                    out
                    + ((Int64(src) * total_rows + g_row) * (DF * 2) + Int64(tid) * 2)
                    * FRAGMENT_BYTES
                )
                store_global_u32x4(obase, p0)
                store_global_u32x4(obase + FRAGMENT_BYTES, p1)

            for h in cutlass.range_constexpr(W - 1):
                src = (rank + W - (h + 1)) % W
                store_fragment_ring(
                    mailbox + self.slot(gen, src, row, tid),
                    [sent] * WORDS,
                )
                if (lane & 15) == 0:
                    store_fragment_ring(
                        mailbox + self.slot(gen, src, row, DF + sfrag_idx),
                        [sent] * WORDS,
                    )

            cute.arch.barrier()
            if tid == 0:
                store_u32(gen_addr, Uint32((gen + 1) % LAMPORT_GENERATIONS))
            row += ctas


@cache
def _direct_int8_ag_kernel(
    device_index: int, hidden: int, world: int, capacity: int
):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            DirectInt8AllGatherRows(hidden, world, capacity),
            *(Int64(0),) * 4,
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(0),
            Int32(1),
            make_fake_stream(),
        )


class AmpereRowDirectInt8AllGather:
    """CUDA-graph-safe tiled 1-hop Direct Block-32 INT8 AllGather."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        hidden: int,
        capacity: int,
        device: torch.device,
        max_ctas: int = 64,
    ):
        assert hidden % 512 == 0
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.hidden = hidden
        self.capacity = capacity
        self.ctas = min(max_ctas, current_platform.num_compute_units(device.index))
        op = DirectInt8AllGatherRows(hidden, self.world, capacity)
        self.kernel = _direct_int8_ag_kernel(
            device.index, hidden, self.world, capacity
        )
        self.mailbox = symm_mem.empty(
            op.mailbox_bytes() // 4, dtype=torch.uint32, device=device
        )
        handle = symm_mem.rendezvous(self.mailbox, group)
        self.peers = torch.tensor(
            handle.buffer_ptrs, dtype=torch.int64, device=device
        )
        self.mailbox.fill_(SENT_I8)
        self.gens = torch.zeros(capacity, dtype=torch.int32, device=device)
        torch.accelerator.synchronize()
        dist.barrier(group=group)

    def supports(self, local: torch.Tensor, out: torch.Tensor) -> bool:
        rows = local.shape[0] if local.dim() == 2 else 0
        return (
            rows > 0
            and out.dim() == 2
            and local.dtype == torch.bfloat16
            and out.dtype == torch.bfloat16
            and local.shape[1] == self.hidden
            and out.shape == (self.world * rows, self.hidden)
            and local.is_contiguous()
            and out.is_contiguous()
            and local.data_ptr() % FRAGMENT_BYTES == 0
            and out.data_ptr() % FRAGMENT_BYTES == 0
        )

    def __call__(self, local: torch.Tensor, out: torch.Tensor) -> None:
        total_rows = local.shape[0]
        stream = current_cu_stream()
        off = 0
        while off < total_rows:
            tile = min(total_rows - off, self.capacity)
            self.kernel(
                Int64(local.data_ptr()),
                Int64(out.data_ptr()),
                Int64(self.peers.data_ptr()),
                Int64(self.gens.data_ptr()),
                Int32(self.rank),
                Int32(tile),
                Int32(total_rows),
                Int32(off),
                Int32(min(tile, self.ctas)),
                stream,
            )
            off += tile


# ---------------------------------------------------------------------------
# Process-global registries for TP SP & EP MoE collectives
# ---------------------------------------------------------------------------

_TP_SP_AG: AmpereRowAllGather | None = None
_TP_SP_KV_AG: AmpereRowAllGather | None = None
_TP_SP_RS: AmpereRowReduceScatter | None = None
_TP_SP_AG_INT8: AmpereRowDirectInt8AllGather | None = None
_TP_SP_RS_INT8: AmpereRowDirectInt8ReduceScatter | None = None
_TP_SP_INT8_MIN_ROWS: int = 24
_TP_ENGRAM_AG: AmpereRowAllGather | None = None
_TP_ENGRAM_SP_A2A: AmpereRowAllToAll | None = None
_TP_ENGRAM_CE_A2A = None
_DP_ENGRAM_A2A: AmpereRowAllToAll | None = None
_DP_ENGRAM_CE_A2A = None
_DP_ENGRAM_HASH_AG: AmpereRowAllGather | None = None
_TP_DMA_RING = None

_EP_AG_BF16: AmpereRowAllGather | None = None
_EP_AG_BF16_META: AmpereRowAllGatherHsMeta | None = None
_EP_AG_INT8: AmpereRowAllGather | None = None
_EP_AG_INT8_META: AmpereRowAllGather | None = None
_EP_AG_TWOTIER_INT8_META: AmpereRowTwoTierAllGather | None = None
_EP_AG_DIRECT_INT8_FUSED: AmpereRowDirectInt8AllGatherHsMeta | None = None
_EP_AG_TWOTIER_INT8_FUSED: AmpereRowTwoTierInt8AllGatherHsMeta | None = None
_EP_AG_META: AmpereRowAllGather | None = None
_PENDING_EP_COMBINE_ADD: dict[tuple[int | None, int], torch.Tensor] = {}
_PENDING_EP_POST_COLLAPSE: dict[tuple[int | None, int], tuple] = {}
_FUSED_EP_POST_COLLAPSE: dict[
    tuple[int | None, int], tuple[int, torch.Tensor, torch.Tensor]
] = {}
_LAST_EP_TOPK_IDS: dict[tuple[int | None, int], torch.Tensor] = {}
_EP_RS_BF16: AmpereRowReduceScatter | None = None
_EP_RS_DIRECT_INT8: AmpereRowDirectInt8ReduceScatter | None = None
_EP_RS_TWOTIER_INT8: AmpereRowTwoTierInt8ReduceScatter | None = None
_EP_RS_INT8: AmpereRowInt8ReduceScatter | None = None
_EP_RS_INT8_MIN_ROWS: int = 1
_EP_RS_RING_MIN_ROWS: int = 96
_EP_TWOTIER_AG_MIN_ROWS: int = 48
_EP_TWOTIER_RS_MIN_ROWS: int = 4
_EP_RS_PLACEMENT_MODE: int = 0
_EP_DMA_RING = None
_EP_RING_CG = None
_EP_RING_CG_MIN_ROWS: int = 64


def _is_ep6_4plus2_topology(ep_group) -> bool:
    """Detect whether 6 EP ranks sit on two PCIe switches `{0,1,2,3}` + `{4,5}`."""
    if ep_group.world_size != 6:
        return False
    mode = os.environ.get("VLLM_DSV41_EP_TWO_TIER", "auto").strip().lower()
    if mode in ("0", "false", "no", "off"):
        return False
    if mode in ("1", "true", "yes", "force"):
        return True
    try:
        from vllm.dsv41_opt_profile import pcie_switch_connected_nvml

        raw_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        vis = [tok.strip() for tok in raw_vis.split(",") if tok.strip()] if raw_vis else []
        local_idx = torch.cuda.current_device()
        phys_dev: int | str = (
            (int(vis[local_idx]) if vis[local_idx].isdigit() else vis[local_idx])
            if local_idx < len(vis)
            else local_idx
        )
        all_devs: list[int | str | None] = [None] * 6
        dist.all_gather_object(all_devs, phys_dev, group=ep_group.cpu_group)
        if any(d is None for d in all_devs):
            return False
        s0_ok, _ = pcie_switch_connected_nvml(all_devs[:4])  # type: ignore[arg-type]
        s1_ok, _ = pcie_switch_connected_nvml(all_devs[4:])  # type: ignore[arg-type]
        cross_ok, _ = pcie_switch_connected_nvml([all_devs[0], all_devs[4]])  # type: ignore[arg-type]
        return bool(s0_ok and s1_ok and not cross_ok)
    except Exception:
        return False


def init_tp_sp_collectives(
    tp_group,
    hidden: int,
    capacity: int,
    max_prefill_tokens: int = 4096,
    engram_sp_row_bytes: int = 12 * 256 * 2,
) -> None:
    """Initialize TP=2 PIX Lamport SP AG/RS + Engram SP A2A + Prefill Copy-Engine DMA Ring."""
    global _TP_SP_AG, _TP_SP_KV_AG, _TP_SP_RS, _TP_SP_AG_INT8, _TP_SP_RS_INT8, _TP_SP_INT8_MIN_ROWS
    global _TP_ENGRAM_AG, _TP_ENGRAM_SP_A2A, _TP_ENGRAM_CE_A2A, _TP_DMA_RING
    if _TP_SP_AG is not None:
        return
    if os.environ.get("VLLM_DSV41_LAMPORT_SP", "0") != "1":
        return
    world = tp_group.world_size
    if world < 2:
        return
    device = torch.device(f"cuda:{torch.cuda.current_device()}")
    try:
        _TP_SP_AG = AmpereRowAllGather(
            tp_group.device_group,
            row_bytes=hidden * 2,
            capacity=capacity,
            device=device,
        )
        if world == 2:
            # 1-hop PIX Lamport AllGather for bit-exact BF16 projections whose
            # width is a multiple of 256 BF16 (512 B: KV=512, kv_score=1024,
            # q_a=1280, qkv_a=1792, qkv_a+idx_w=2048, +kv_score=3072).
            _TP_SP_KV_AG = AmpereRowAllGather(
                tp_group.device_group,
                row_bytes=512,
                capacity=max(capacity * 12, 4096),
                device=device,
                ring_min_rows=99999,
                direct_max_ctas=16,
            )
        _TP_SP_RS = AmpereRowReduceScatter(
            tp_group.device_group,
            hidden=hidden,
            capacity=capacity,
            device=device,
        )
        _TP_SP_INT8_MIN_ROWS = int(
            os.environ.get("VLLM_DSV41_TP_SP_INT8_MIN_ROWS", "24")
        )
        if (
            os.environ.get("VLLM_DSV41_TP_SP_INT8", "0") == "1"
            and hidden % 512 == 0
        ):
            tp_sp_ctas = int(
                os.environ.get("VLLM_DSV41_TP_SP_INT8_MAX_CTAS", "64")
            )
            _TP_SP_AG_INT8 = AmpereRowDirectInt8AllGather(
                tp_group.device_group,
                hidden=hidden,
                capacity=capacity,
                device=device,
                max_ctas=tp_sp_ctas,
            )
            _TP_SP_RS_INT8 = AmpereRowDirectInt8ReduceScatter(
                tp_group.device_group,
                hidden=hidden,
                capacity=capacity,
                device=device,
                max_ctas=tp_sp_ctas,
            )
        if world == 2 and engram_sp_row_bytes > 0 and engram_sp_row_bytes % FRAGMENT_BYTES == 0:
            _TP_ENGRAM_SP_A2A = AmpereRowAllToAll(
                tp_group.device_group,
                row_bytes=engram_sp_row_bytes,
                capacity=max(capacity, 1024),
                device=device,
            )
            _TP_ENGRAM_AG = None
        logger.info_once(
            "DSV4.1 TP=%d SP Lamport AG/RS enabled (hidden=%d, capacity=%d rows/rank, int8_sp=%s [min_rows=%d], engram_sp_row=%dB).",
            world,
            hidden,
            capacity,
            _TP_SP_AG_INT8 is not None,
            _TP_SP_INT8_MIN_ROWS,
            engram_sp_row_bytes,
        )
    except Exception as exc:
        logger.warning_once("DSV4.1 TP SP Lamport init failed: %s", exc)
        _TP_SP_AG = None
        _TP_SP_RS = None
        _TP_SP_AG_INT8 = None
        _TP_SP_RS_INT8 = None
        _TP_ENGRAM_SP_A2A = None

    if os.environ.get("VLLM_DSV41_PREFILL_DMA_RING", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "auto",
        "force",
    ):
        from .pcie_dma_ring import get_or_init_pcie_dma_ring

        _TP_DMA_RING = get_or_init_pcie_dma_ring(
            tp_group, hidden_size=hidden, max_tokens=max_prefill_tokens
        )
    if world == 2 and engram_sp_row_bytes > 0 and engram_sp_row_bytes % 16 == 0:
        from .pcie_dma_ring import get_or_init_ce_a2a

        max_tp_engram_rows = max(max_prefill_tokens // 2, 2048)
        _TP_ENGRAM_CE_A2A = get_or_init_ce_a2a(
            tp_group, max_peer_bytes=max_tp_engram_rows * engram_sp_row_bytes
        )


_DMA_Q_SCRATCH: dict[tuple[int, str], torch.Tensor] = {}


def _get_dma_q_scratch(
    device: torch.device, nbytes: int, tag: str
) -> torch.Tensor:
    key = (device.index if device.index is not None else 0, tag)
    buf = _DMA_Q_SCRATCH.get(key)
    if buf is None or buf.numel() < nbytes:
        buf = torch.empty(nbytes, dtype=torch.uint8, device=device)
        _DMA_Q_SCRATCH[key] = buf
    return buf[:nbytes]


def try_tp_sp_all_gather_exact(x: torch.Tensor) -> torch.Tensor | None:
    """Bit-exact BF16 TP SP AllGather (CE DMA in prefill, Lamport in decode/CG).

    Used for KV (dim=512) and compressor kv_score (dim=1024) projections in
    row-sharded replicated attention where KV cache values must remain lossless BF16.
    """
    if x.dim() != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        return None
    if (
        _TP_DMA_RING is not None
        and not torch.cuda.is_current_stream_capturing()
        and x.shape[0] >= 128
    ):
        xc = x.contiguous()
        if _TP_DMA_RING.supports_shard(xc):
            out = xc.new_empty((_TP_DMA_RING.world * xc.shape[0], xc.shape[1]))
            _TP_DMA_RING.all_gather(xc, out)
            return out
    if _TP_SP_KV_AG is not None and (x.shape[1] % 256) == 0 and x.shape[1] > 0:
        xc = x.contiguous()
        s = xc.shape[0]
        d = xc.shape[1]
        k = d // 256
        xc2 = xc.view(k * s, 256)
        out2 = xc.new_empty((_TP_SP_KV_AG.world * k * s, 256))
        if _TP_SP_KV_AG.supports(xc2, out2):
            _TP_SP_KV_AG(xc2, out2)
            return out2.view(_TP_SP_KV_AG.world * s, d)
    return None


def try_tp_sp_all_gather(x: torch.Tensor) -> torch.Tensor | None:
    """Fast TP SP AllGather: CE DMA INT8 in eager prefill, Lamport in decode."""
    if x.dim() != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        return None
    if (
        _TP_DMA_RING is not None
        and not torch.cuda.is_current_stream_capturing()
        and x.shape[0] >= 256
    ):
        xc = x.contiguous()
        out = xc.new_empty((_TP_DMA_RING.world * xc.shape[0], xc.shape[1]))
        if _TP_DMA_RING.supports_shard_int8(xc):
            numel = xc.numel()
            q_scratch = _get_dma_q_scratch(
                xc.device, numel + (numel // 32) * 2, "tp_ag"
            )
            _TP_DMA_RING.all_gather_int8(xc, out, q_scratch)
            return out
        if _TP_DMA_RING.supports_shard(xc):
            _TP_DMA_RING.all_gather(xc, out)
            return out
    if _TP_SP_AG_INT8 is not None and x.shape[0] >= _TP_SP_INT8_MIN_ROWS:
        xc = x.contiguous()
        out = xc.new_empty((_TP_SP_AG_INT8.world * xc.shape[0], xc.shape[1]))
        if _TP_SP_AG_INT8.supports(xc, out):
            _TP_SP_AG_INT8(xc, out)
            return out
    if _TP_SP_AG is not None:
        out = x.new_empty((_TP_SP_AG.world * x.shape[0], x.shape[1]))
        if _TP_SP_AG.supports(x, out):
            _TP_SP_AG(x, out)
            return out
    return None


def try_tp_sp_reduce_scatter(x: torch.Tensor) -> torch.Tensor | None:
    """Fast TP SP ReduceScatter: CE DMA INT8 in eager prefill, Lamport in decode."""
    if x.dim() != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        return None
    if (
        _TP_DMA_RING is not None
        and not torch.cuda.is_current_stream_capturing()
        and x.shape[0] >= 512
        and x.shape[0] % _TP_DMA_RING.world == 0
    ):
        xc = x.contiguous()
        out = xc.new_empty((xc.shape[0] // _TP_DMA_RING.world, xc.shape[1]))
        if (
            os.environ.get("VLLM_DSV41_EP_DMA_RS_INT8", "1") == "1"
            and _TP_DMA_RING.supports_full_int8(xc)
        ):
            chunk_elems = xc.numel() // _TP_DMA_RING.world
            q_scratch = _get_dma_q_scratch(
                xc.device, chunk_elems + (chunk_elems // 32) * 2 + 64, "tp_rs"
            )
            _TP_DMA_RING.reduce_scatter_int8(xc, out, q_scratch)
            return out
        if _TP_DMA_RING.supports_full(xc):
            _TP_DMA_RING.reduce_scatter(xc, out)
            return out
    if (
        _TP_SP_RS_INT8 is not None
        and x.shape[0] % _TP_SP_RS_INT8.world == 0
        and x.shape[0] // _TP_SP_RS_INT8.world >= _TP_SP_INT8_MIN_ROWS
    ):
        xc = x.contiguous()
        out = xc.new_empty((xc.shape[0] // _TP_SP_RS_INT8.world, xc.shape[1]))
        if _TP_SP_RS_INT8.supports(xc, out):
            _TP_SP_RS_INT8(xc, out)
            return out
    if _TP_SP_RS is not None and x.shape[0] % _TP_SP_RS.world == 0:
        out = x.new_empty((x.shape[0] // _TP_SP_RS.world, x.shape[1]))
        if _TP_SP_RS.supports(x, out):
            _TP_SP_RS(x, out)
            return out
    return None


def try_tp_sp_reduce_scatter_post_collapse(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fused TP=2 SP (BF16 small-S or INT8 mid-S) ReduceScatter + mHC PostCollapse."""
    if os.environ.get("VLLM_DSV41_TP_SP_RS_FUSE_MHC", "1") != "1":
        return None
    if (
        x.dim() != 2
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or x.shape[0] % 2 != 0
        or residual.dim() != 3
        or residual.dtype != torch.bfloat16
        or residual.shape[1] != HC
        or not residual.is_contiguous()
        or not norm_weight.is_contiguous()
        or norm_weight.dtype != torch.bfloat16
        or pre_mix.dtype != torch.float32
        or pre_mix.stride(1) != 1
        or post_mix.dtype != torch.float32
        or comb_mix.dtype != torch.float32
    ):
        return None
    rows = x.shape[0] // 2
    if rows <= 0 or rows > 48 or residual.shape[0] != rows:
        return None
    xc = x.contiguous()
    if xc.data_ptr() % FRAGMENT_BYTES != 0 or residual.data_ptr() % FRAGMENT_BYTES != 0:
        return None
    # Wave 52B: Small-S BF16 fused path (c=1..8, S < _TP_SP_INT8_MIN_ROWS -> eliminates 40x mhcPostCollapse!).
    if (
        rows < _TP_SP_INT8_MIN_ROWS
        and _TP_SP_RS is not None
        and _TP_SP_RS.world == 2
        and residual.shape[2] == _TP_SP_RS.hidden
    ):
        pmix_c = post_mix.reshape(rows, HC).contiguous()
        if _TP_SP_RS.supports_post_collapse(
            xc, residual, pmix_c, comb_mix, pre_mix, norm_weight
        ):
            return _TP_SP_RS.post_collapse(
                xc, residual, pmix_c, comb_mix, pre_mix, norm_weight, norm_eps
            )
    if (
        _TP_SP_RS_INT8 is None
        or _TP_SP_RS_INT8.post_collapse_kernel is None
        or residual.shape[2] != _TP_SP_RS_INT8.hidden
        or rows < _TP_SP_INT8_MIN_ROWS
    ):
        return None
    return _TP_SP_RS_INT8.post_collapse(
        xc, residual, post_mix, comb_mix, pre_mix, norm_weight, norm_eps
    )


def init_ep_collectives(
    ep_group,
    hidden: int,
    capacity: int,
    max_prefill_tokens_per_rank: int = 2048,
) -> None:
    """Initialize EP=6 Lamport Direct+BiDirRing AG/RS (with Block-32 INT8 RS)."""
    global _EP_AG_BF16, _EP_AG_BF16_META, _EP_AG_INT8, _EP_AG_INT8_META, _EP_AG_META
    global _EP_AG_TWOTIER_INT8_META, _EP_RS_TWOTIER_INT8
    global _EP_AG_DIRECT_INT8_FUSED, _EP_AG_TWOTIER_INT8_FUSED
    global _EP_TWOTIER_AG_MIN_ROWS, _EP_TWOTIER_RS_MIN_ROWS
    global _EP_RS_BF16, _EP_RS_DIRECT_INT8, _EP_RS_INT8, _EP_RS_INT8_MIN_ROWS
    global _EP_RS_RING_MIN_ROWS, _EP_RS_PLACEMENT_MODE, _EP_DMA_RING
    global _EP_RING_CG, _EP_RING_CG_MIN_ROWS
    if _EP_RS_BF16 is not None or _EP_RS_INT8 is not None:
        return
    if os.environ.get("VLLM_DSV41_LAMPORT_EP", "0") != "1":
        return
    world = ep_group.world_size
    if world < 2:
        return
    device = torch.device(f"cuda:{torch.cuda.current_device()}")
    _EP_RS_PLACEMENT_MODE = 0
    if world == 6 and os.environ.get("VLLM_DSV41_EP_RS_PEER_SKIP", "1") == "1":
        try:
            from vllm.config import get_current_vllm_config

            vcfg = get_current_vllm_config()
            pcfg = getattr(vcfg, "parallel_config", None)
            if pcfg is not None:
                if getattr(pcfg, "enable_eplb", False):
                    n_exp = getattr(
                        getattr(vcfg, "model_config", None),
                        "hf_config",
                        None,
                    )
                    tc = getattr(n_exp, "text_config", n_exp)
                    n_routed = int(getattr(tc, "n_routed_experts", 0) or 0)
                    ecfg = getattr(pcfg, "eplb_config", None)
                    n_red = int(getattr(ecfg, "num_redundant_experts", 0) or 0)
                    total_phys = n_routed + n_red
                    if total_phys > 0 and total_phys % world == 0:
                        local_e = total_phys // world
                        if local_e >= 3:
                            _EP_RS_PLACEMENT_MODE = local_e
                else:
                    strat = getattr(pcfg, "expert_placement_strategy", "")
                    if strat == "round_robin":
                        _EP_RS_PLACEMENT_MODE = 1
                    elif strat == "linear":
                        n_exp = getattr(
                            getattr(vcfg, "model_config", None),
                            "hf_config",
                            None,
                        )
                        tc = getattr(n_exp, "text_config", n_exp)
                        n_routed = int(getattr(tc, "n_routed_experts", 0) or 0)
                        if n_routed == 384:
                            _EP_RS_PLACEMENT_MODE = 2
        except Exception:
            _EP_RS_PLACEMENT_MODE = 0
    ring_min = int(os.environ.get("VLLM_DSV41_LAMPORT_EP_RING_MIN_ROWS", "96"))
    _EP_RS_RING_MIN_ROWS = ring_min
    legacy_tt = os.environ.get("VLLM_DSV41_EP_TWO_TIER_MIN_ROWS", "")
    _EP_TWOTIER_AG_MIN_ROWS = int(
        os.environ.get("VLLM_DSV41_EP_TWOTIER_AG_MIN_ROWS", legacy_tt or "24")
    )
    _EP_TWOTIER_RS_MIN_ROWS = int(
        os.environ.get("VLLM_DSV41_EP_TWOTIER_RS_MIN_ROWS", legacy_tt or "4")
    )
    use_two_tier = _is_ep6_4plus2_topology(ep_group)
    use_int8_rs = (
        world > 2
        and os.environ.get("VLLM_DSV41_EP_COMBINE_INT8", "1") == "1"
        and hidden % 32 == 0
        and (hidden // 32) % 8 == 0
    )
    _EP_RS_INT8_MIN_ROWS = int(
        os.environ.get("VLLM_DSV41_EP_COMBINE_INT8_MIN_ROWS", "1")
    )
    ring_cap = max(capacity, 1024)
    int8_row_bytes = hidden + (hidden // 32) * 2
    int8_meta_row_bytes = int8_row_bytes + 64  # +32B topk_w + 32B topk_id
    try:
        # Fused single-RTT BF16+meta AG for fallback when dispatch INT8 is disabled.
        bf16_cap = min(capacity, 16)
        _EP_AG_BF16_META = AmpereRowAllGatherHsMeta(
            ep_group.device_group,
            hidden=hidden,
            capacity=bf16_cap,
            device=device,
            topk=6,
        )
        # Fused INT8+meta AG (5,504 B/row): 1-hop Direct for S <= ring_min,
        # zero-copy tiled BiDir ring for S > ring_min. Cap direct CTAs to leave
        # >=96 SMs free for concurrent shared_experts (dense_mxfp8 92-CTA).
        direct_ag_ctas = int(
            os.environ.get("VLLM_DSV41_EP_DIRECT_AG_MAX_CTAS", "30")
        )
        direct_rs_ctas = int(
            os.environ.get("VLLM_DSV41_EP_DIRECT_RS_MAX_CTAS", "24")
        )
        _EP_AG_INT8_META = AmpereRowAllGather(
            ep_group.device_group,
            row_bytes=int8_meta_row_bytes,
            capacity=ring_cap,
            device=device,
            ring_min_rows=ring_min,
            direct_max_ctas=direct_ag_ctas,
        )
        _EP_AG_BF16 = None
        _EP_AG_INT8 = None
        if os.environ.get("VLLM_DSV41_EP_OVERLAP_ROUTER", "0") == "1":
            # 1-RTT Lamport AllGather for (topk_weights, topk_ids): packs 16 tokens
            # (16 * 64B = 1024B/row) per CTA so S <= 256 completes in a SINGLE RTT
            # (instead of 16 serial RTTs at 64B/row with 4 CTAs!).
            meta_blk_cap = max((max(capacity, 256) + 15) // 16, 16)
            _EP_AG_META = AmpereRowAllGather(
                ep_group.device_group,
                row_bytes=1024,
                capacity=meta_blk_cap,
                device=device,
                ring_min_rows=99999,
                direct_max_ctas=meta_blk_cap,
            )
        else:
            _EP_AG_META = None
        if not use_int8_rs or _EP_RS_INT8_MIN_ROWS > 1:
            bf16_rs_cap = (
                min(capacity, max(16, _EP_RS_INT8_MIN_ROWS - 1))
                if use_int8_rs
                else capacity
            )
            _EP_RS_BF16 = AmpereRowReduceScatter(
                ep_group.device_group,
                hidden=hidden,
                capacity=bf16_rs_cap,
                device=device,
                ring_min_rows=min(ring_min, bf16_rs_cap),
            )
        else:
            _EP_RS_BF16 = None
        if use_int8_rs:
            _EP_RS_DIRECT_INT8 = AmpereRowDirectInt8ReduceScatter(
                ep_group.device_group,
                hidden=hidden,
                capacity=max(ring_min, 16),
                device=device,
                max_ctas=direct_rs_ctas,
            )
            if (
                os.environ.get("VLLM_DSV41_EP_FUSED_INT8_AG", "0") == "1"
                and hidden % 512 == 0
            ):
                _EP_AG_DIRECT_INT8_FUSED = AmpereRowDirectInt8AllGatherHsMeta(
                    ep_group.device_group,
                    hidden=hidden,
                    capacity=max(min(ring_min, 32), 16),
                    device=device,
                    topk=6,
                    max_ctas=direct_ag_ctas,
                )
            if use_two_tier:
                tt_ag_ctas = int(
                    os.environ.get("VLLM_DSV41_EP_TWOTIER_AG_MAX_CTAS", "32")
                )
                tt_rs_ctas = int(
                    os.environ.get("VLLM_DSV41_EP_TWOTIER_RS_MAX_CTAS", "32")
                )
                _EP_AG_TWOTIER_INT8_META = AmpereRowTwoTierAllGather(
                    ep_group.device_group,
                    row_bytes=int8_meta_row_bytes,
                    capacity=max(ring_min, 16),
                    device=device,
                    max_ctas=tt_ag_ctas,
                )
                if (
                    os.environ.get("VLLM_DSV41_EP_FUSED_INT8_AG", "1") == "1"
                    and hidden % 512 == 0
                ):
                    _EP_AG_TWOTIER_INT8_FUSED = AmpereRowTwoTierInt8AllGatherHsMeta(
                        ep_group.device_group,
                        hidden=hidden,
                        capacity=max(ring_min, 16),
                        device=device,
                        topk=6,
                        max_ctas=tt_ag_ctas,
                    )
                _EP_RS_TWOTIER_INT8 = AmpereRowTwoTierInt8ReduceScatter(
                    ep_group.device_group,
                    hidden=hidden,
                    capacity=max(ring_min, 16),
                    device=device,
                    max_ctas=tt_rs_ctas,
                )
            _EP_RS_INT8 = AmpereRowInt8ReduceScatter(
                ep_group.device_group,
                hidden=hidden,
                capacity=ring_cap,
                device=device,
            )
        logger.info_once(
            "DSV4.1 EP=%d Lamport Fused Direct/TwoTier/BiDir INT8 AG+Meta/RS enabled "
            "(hidden=%d, ring_cap=%d, ring_min=%d, two_tier=%s [ag>=%d, rs>=%d], int8_rs=%s [min_rows=%d], int8_meta_row=%dB, peer_skip_mode=%d).",
            world,
            hidden,
            ring_cap,
            ring_min,
            use_two_tier,
            _EP_TWOTIER_AG_MIN_ROWS,
            _EP_TWOTIER_RS_MIN_ROWS,
            use_int8_rs,
            _EP_RS_INT8_MIN_ROWS,
            int8_meta_row_bytes,
            _EP_RS_PLACEMENT_MODE,
        )
    except Exception as exc:
        logger.warning_once("DSV4.1 EP Lamport init failed: %s", exc)
        _EP_AG_BF16 = None
        _EP_AG_BF16_META = None
        _EP_AG_INT8 = None
        _EP_AG_INT8_META = None
        _EP_AG_TWOTIER_INT8_META = None
        _EP_AG_META = None
        _EP_RS_BF16 = None
        _EP_RS_DIRECT_INT8 = None
        _EP_RS_TWOTIER_INT8 = None
        _EP_RS_INT8 = None

    if os.environ.get("VLLM_DSV41_EP_PREFILL_DMA_RING", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "force",
    ):
        from .pcie_dma_ring import get_or_init_pcie_dma_ring

        _EP_DMA_RING = get_or_init_pcie_dma_ring(
            ep_group,
            hidden_size=hidden,
            max_tokens=max_prefill_tokens_per_rank * world,
        )
    _EP_RING_CG_MIN_ROWS = int(
        os.environ.get("VLLM_DSV41_EP_RING_CG_MIN_ROWS", "64")
    )
    if world == 6 and _EP_RING_CG_MIN_ROWS > 0:
        from .pcie_dma_ring import get_or_init_ep_ring_cg

        _EP_RING_CG = get_or_init_ep_ring_cg(
            ep_group, max_rows_per_rank=384, max_row_bytes=5504
        )


def _set_last_ep_topk_ids(topk_ids_i32: torch.Tensor) -> None:
    dev = topk_ids_i32.device
    key = (dev.index, torch.cuda.current_stream(dev).cuda_stream)
    _LAST_EP_TOPK_IDS[key] = topk_ids_i32


def _clear_last_ep_topk_ids(dev: torch.device) -> None:
    key = (dev.index, torch.cuda.current_stream(dev).cuda_stream)
    _LAST_EP_TOPK_IDS.pop(key, None)


def _pop_valid_ep_topk_ids(
    dev: torch.device, total_rows: int
) -> torch.Tensor | None:
    key = (dev.index, torch.cuda.current_stream(dev).cuda_stream)
    t = _LAST_EP_TOPK_IDS.pop(key, None)
    if (
        t is not None
        and t.is_cuda
        and t.dtype == torch.int32
        and t.dim() == 2
        and t.shape[0] == total_rows
        and t.is_contiguous()
    ):
        return t
    return None


def try_ep_all_gather_bf16_with_meta(
    hs: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Single-RTT fused 1-hop Lamport AllGather for (hs BF16, topk_w, topk_id)."""
    if _EP_AG_BF16_META is None:
        return None
    orig_id_dtype = topk_ids.dtype
    tid_i32 = topk_ids if orig_id_dtype == torch.int32 else topk_ids.to(torch.int32)
    hsc = hs.contiguous()
    twc = topk_weights.contiguous()
    tidc = tid_i32.contiguous()
    if not _EP_AG_BF16_META.supports(hsc, twc, tidc):
        return None
    out_hs, out_tw, out_tid = _EP_AG_BF16_META(hsc, twc, tidc)
    _set_last_ep_topk_ids(out_tid)
    if orig_id_dtype != torch.int32:
        out_tid = out_tid.to(orig_id_dtype)
    return out_hs, out_tw, out_tid


def set_pending_ep_combine_add(shared_output: torch.Tensor) -> None:
    """Register local shared_output [S, H] BF16 for epilogue fusion in EP RS."""
    dev = shared_output.device
    key = (dev.index, torch.cuda.current_stream(dev).cuda_stream)
    _PENDING_EP_COMBINE_ADD[key] = shared_output


def clear_pending_ep_combine_add(dev: torch.device) -> None:
    key = (dev.index, torch.cuda.current_stream(dev).cuda_stream)
    _PENDING_EP_COMBINE_ADD.pop(key, None)


def set_pending_ep_post_collapse(
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    res_mix: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    mhc_stream: torch.cuda.Stream | None,
) -> None:
    """Wave 52B: Register next-layer PostCollapse params for EP RS epilogue fusion."""
    if os.environ.get("VLLM_DSV41_EP_FUSED_POST_COLLAPSE", "1") != "1":
        return
    dev = residual.device
    key = (dev.index, torch.cuda.current_stream(dev).cuda_stream)
    _PENDING_EP_POST_COLLAPSE[key] = (
        residual,
        post_mix,
        res_mix,
        pre_mix,
        norm_weight,
        float(norm_eps),
        mhc_stream,
    )
    _FUSED_EP_POST_COLLAPSE.pop(key, None)


def clear_pending_ep_post_collapse(dev: torch.device) -> None:
    key = (dev.index, torch.cuda.current_stream(dev).cuda_stream)
    _PENDING_EP_POST_COLLAPSE.pop(key, None)


def pop_fused_ep_post_collapse(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return `(residual_out, layer_input)` if EP RS already fused PostCollapse for `x`."""
    if not isinstance(x, torch.Tensor) or not x.is_cuda:
        return None
    dev = x.device
    key = (dev.index, torch.cuda.current_stream(dev).cuda_stream)
    entry = _FUSED_EP_POST_COLLAPSE.pop(key, None)
    if entry is not None and entry[0] == x.data_ptr():
        return entry[1], entry[2]
    return None


def _pop_pending_ep_post_collapse(dev: torch.device) -> tuple | None:
    key = (dev.index, torch.cuda.current_stream(dev).cuda_stream)
    return _PENDING_EP_POST_COLLAPSE.pop(key, None)


def _mark_fused_ep_post_collapse(
    out: torch.Tensor, residual_out: torch.Tensor, layer_input: torch.Tensor
) -> None:
    dev = out.device
    key = (dev.index, torch.cuda.current_stream(dev).cuda_stream)
    _FUSED_EP_POST_COLLAPSE[key] = (out.data_ptr(), residual_out, layer_input)


def _pop_valid_ep_combine_add(
    dev: torch.device, rows: int, hidden: int
) -> torch.Tensor | None:
    key = (dev.index, torch.cuda.current_stream(dev).cuda_stream)
    t = _PENDING_EP_COMBINE_ADD.pop(key, None)
    if (
        t is not None
        and t.is_cuda
        and t.dtype == torch.bfloat16
        and t.dim() == 2
        and t.shape == (rows, hidden)
        and t.is_contiguous()
        and t.data_ptr() % FRAGMENT_BYTES == 0
    ):
        return t
    return None


def try_ep_all_gather_int8_fused_with_meta(
    hs: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Single-kernel fused Block-32 INT8+Meta Lamport AG (Direct/TwoTier, zero packed HBM)."""
    if not hs.is_cuda or hs.dim() != 2 or hs.dtype != torch.bfloat16:
        return None
    rows = hs.shape[0]
    if rows <= 0 or rows > _EP_RS_RING_MIN_ROWS:
        return None
    # If CG Ring CE-DMA handles rows >= _EP_RING_CG_MIN_ROWS, let the packed path take it.
    if _EP_RING_CG is not None and _EP_RING_CG_MIN_ROWS <= rows <= 384:
        return None
    op = None
    if _EP_AG_TWOTIER_INT8_FUSED is not None and rows >= _EP_TWOTIER_AG_MIN_ROWS:
        op = _EP_AG_TWOTIER_INT8_FUSED
    elif _EP_AG_DIRECT_INT8_FUSED is not None and rows < _EP_TWOTIER_AG_MIN_ROWS:
        op = _EP_AG_DIRECT_INT8_FUSED
    if op is None:
        return None
    orig_id_dtype = topk_ids.dtype
    tid_i32 = topk_ids if orig_id_dtype == torch.int32 else topk_ids.to(torch.int32)
    hsc = hs.contiguous()
    twc = topk_weights.contiguous()
    tidc = tid_i32.contiguous()
    if not op.supports(hsc, twc, tidc):
        return None
    out_hs, out_tw, out_tid = op(hsc, twc, tidc)
    if out_tid.shape[0] <= 576:
        _set_last_ep_topk_ids(out_tid)
    else:
        _clear_last_ep_topk_ids(hs.device)
    if orig_id_dtype != torch.int32:
        out_tid = out_tid.to(orig_id_dtype)
    return out_hs, out_tw, out_tid


def try_ep_all_gather_int8_fused_hs_only(hs: torch.Tensor) -> torch.Tensor | None:
    """Wave 52B: Single-kernel fused Block-32 INT8 ThreePair AG for hs-only (Rock 50A)."""
    if (
        _EP_AG_TWOTIER_INT8_FUSED is None
        or not hs.is_cuda
        or hs.dim() != 2
        or hs.dtype != torch.bfloat16
    ):
        return None
    rows = hs.shape[0]
    if rows < _EP_TWOTIER_AG_MIN_ROWS or rows > _EP_RS_RING_MIN_ROWS:
        return None
    if _EP_RING_CG is not None and _EP_RING_CG_MIN_ROWS <= rows <= 384:
        return None
    hsc = hs.contiguous()
    if not _EP_AG_TWOTIER_INT8_FUSED.supports_hs_only(hsc):
        return None
    return _EP_AG_TWOTIER_INT8_FUSED.call_hs_only(hsc)


def can_ep_overlap_router(rows: int) -> bool:
    """True when independent EP_AG(hs) + EP_AG(meta) buffers are ready for `rows`."""
    min_rows = int(os.environ.get("VLLM_DSV41_EP_OVERLAP_ROUTER_MIN_ROWS", "32"))
    max_cap = (_EP_AG_META.capacity * 16) if _EP_AG_META is not None else 0
    return (
        _EP_AG_META is not None
        and (
            _EP_AG_TWOTIER_INT8_FUSED is not None
            or _EP_AG_TWOTIER_INT8_META is not None
            or _EP_AG_INT8_META is not None
        )
        and min_rows <= rows <= min(128, max_cap)
    )


def try_ep_all_gather_int8_meta(
    packed: torch.Tensor, *, clear_topk_cache: bool = True
) -> torch.Tensor | None:
    """Single-RTT Lamport Direct/Ring or Copy-Engine DMA AllGather for INT8+Meta `[S, 5504]`."""
    if packed.dim() != 2 or not packed.is_cuda:
        return None
    if clear_topk_cache:
        _clear_last_ep_topk_ids(packed.device)
    if (
        _EP_DMA_RING is not None
        and not torch.cuda.is_current_stream_capturing()
        and packed.shape[0] >= 512
        and (packed.shape[1] % 16) == 0
        and packed.shape[0] * packed.shape[1] <= _EP_DMA_RING.max_chunk_bytes
    ):
        xc = packed.contiguous()
        out = xc.new_empty((_EP_DMA_RING.world * xc.shape[0], xc.shape[1]))
        _EP_DMA_RING.all_gather(xc.view(torch.bfloat16), out.view(torch.bfloat16))
        return out
    if (
        _EP_RING_CG is not None
        and _EP_RING_CG_MIN_ROWS <= packed.shape[0] <= 384
        and (packed.shape[1] % 16) == 0
        and packed.shape[0] * packed.shape[1] <= _EP_RING_CG.max_chunk_bytes
    ):
        xc = packed.contiguous()
        out = xc.new_empty((_EP_RING_CG.world * xc.shape[0], xc.shape[1]))
        _EP_RING_CG.all_gather(xc, out)
        return out
    if (
        _EP_AG_TWOTIER_INT8_META is not None
        and _EP_TWOTIER_AG_MIN_ROWS <= packed.shape[0] <= _EP_RS_RING_MIN_ROWS
    ):
        xc = packed.contiguous()
        out = xc.new_empty((_EP_AG_TWOTIER_INT8_META.world * xc.shape[0], xc.shape[1]))
        if _EP_AG_TWOTIER_INT8_META.supports(xc, out):
            _EP_AG_TWOTIER_INT8_META(xc, out)
            return out
    if _EP_AG_INT8_META is None:
        return None
    xc = packed.contiguous()
    out = xc.new_empty((_EP_AG_INT8_META.world * xc.shape[0], xc.shape[1]))
    if _EP_AG_INT8_META.supports(xc, out):
        _EP_AG_INT8_META(xc, out)
        return out
    return None


def try_ep_all_gather_hs(
    hs: torch.Tensor,
    *,
    is_int8_packed: bool,
) -> torch.Tensor | None:
    """Fast uniform-size EP AllGather for hidden_states (BF16 or INT8-packed)."""
    if hs.dim() != 2 or not hs.is_cuda:
        return None
    _clear_last_ep_topk_ids(hs.device)
    ag = _EP_AG_INT8 if is_int8_packed else _EP_AG_BF16
    if ag is not None:
        xc = hs.contiguous()
        out = xc.new_empty((ag.world * xc.shape[0], xc.shape[1]))
        if ag.supports(xc, out):
            ag(xc, out)
            return out
    if (
        not is_int8_packed
        and _EP_DMA_RING is not None
        and not torch.cuda.is_current_stream_capturing()
        and hs.shape[0] >= 128
    ):
        xc = hs.contiguous()
        out = xc.new_empty((_EP_DMA_RING.world * xc.shape[0], xc.shape[1]))
        if _EP_DMA_RING.supports_shard_int8(xc):
            numel = xc.numel()
            q_scratch = _get_dma_q_scratch(
                xc.device, numel + (numel // 32) * 2, "ep_ag"
            )
            _EP_DMA_RING.all_gather_int8(xc, out, q_scratch)
            return out
        if _EP_DMA_RING.supports_shard(xc):
            _EP_DMA_RING.all_gather(xc, out)
            return out
    return None


def pack_ep_meta(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> tuple[torch.Tensor, int, int, torch.dtype] | None:
    """Pre-pack (topk_weights, topk_ids) into 16-token blocks (1024B/row) BEFORE
    waiting on EP_AG(hs) so the 3 pack kernels hide completely inside ThreePairAG(hs)!"""
    if _EP_AG_META is None:
        return None
    rows, topk = topk_weights.shape
    n_blks = (rows + 15) // 16
    if (
        rows <= 0
        or n_blks > _EP_AG_META.capacity
        or topk > 8
        or topk_weights.dtype != torch.float32
        or topk_ids.dtype not in (torch.int32, torch.int64)
    ):
        return None
    pad_rows = n_blks * 16
    packed = torch.zeros((pad_rows, 16), dtype=torch.int32, device=topk_weights.device)
    packed[:rows, :topk] = topk_weights.view(torch.int32)
    packed[:rows, 8 : 8 + topk] = topk_ids.to(torch.int32)
    return packed.view(n_blks, 256), rows, topk, topk_ids.dtype


def try_ep_all_gather_packed_meta(
    packed_blk: torch.Tensor,
    rows: int,
    topk: int,
    orig_id_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Single-RTT 1-hop Lamport AllGather on pre-packed 16-token meta blocks."""
    if _EP_AG_META is None:
        return None
    n_blks = packed_blk.shape[0]
    pad_rows = n_blks * 16
    out_blk = packed_blk.new_empty((_EP_AG_META.world * n_blks, 256))
    if not _EP_AG_META.supports(packed_blk, out_blk):
        return None
    _EP_AG_META(packed_blk, out_blk)
    if pad_rows == rows:
        out = out_blk.view(_EP_AG_META.world * rows, 16)
    else:
        out = out_blk.view(_EP_AG_META.world, pad_rows, 16)[:, :rows, :].reshape(
            _EP_AG_META.world * rows, 16
        )
    out_w = out[:, :topk].contiguous().view(torch.float32)
    out_id = out[:, 8 : 8 + topk].contiguous()
    if out_id.shape[0] <= 576:
        _set_last_ep_topk_ids(out_id)
    else:
        _clear_last_ep_topk_ids(packed_blk.device)
    if orig_id_dtype == torch.int64:
        out_id = out_id.to(torch.int64)
    return out_w, out_id


def try_ep_all_gather_meta(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Wave 52B: Single-kernel 1-RTT fused Lamport AllGather for (topk_weights, topk_ids)."""
    if _EP_AG_META is not None and _EP_AG_META.meta_kernel is not None:
        orig_id_dtype = topk_ids.dtype
        twc = topk_weights.contiguous()
        tidc = (
            topk_ids.contiguous()
            if orig_id_dtype == torch.int32
            else topk_ids.to(torch.int32).contiguous()
        )
        res = _EP_AG_META.call_meta(twc, tidc)
        if res is not None:
            out_w, out_id = res
            if out_id.shape[0] <= 576:
                _set_last_ep_topk_ids(out_id)
            else:
                _clear_last_ep_topk_ids(topk_weights.device)
            if orig_id_dtype == torch.int64:
                out_id = out_id.to(torch.int64)
            return out_w, out_id
    pm = pack_ep_meta(topk_weights, topk_ids)
    if pm is None:
        return None
    return try_ep_all_gather_packed_meta(*pm)


def try_ep_reduce_scatter(x: torch.Tensor) -> torch.Tensor | None:
    """Fast uniform-size EP ReduceScatter for MoE combine."""
    if x.dim() != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        return None
    if (
        _EP_DMA_RING is not None
        and not torch.cuda.is_current_stream_capturing()
        and x.shape[0] >= 512 * _EP_DMA_RING.world
        and x.shape[0] % _EP_DMA_RING.world == 0
    ):
        xc = x.contiguous()
        out = xc.new_empty((xc.shape[0] // _EP_DMA_RING.world, xc.shape[1]))
        if (
            os.environ.get("VLLM_DSV41_EP_DMA_RS_INT8", "1") == "1"
            and _EP_DMA_RING.supports_full_int8(xc)
        ):
            chunk_elems = xc.numel() // _EP_DMA_RING.world
            q_scratch = _get_dma_q_scratch(
                xc.device, chunk_elems + (chunk_elems // 32) * 2 + 64, "ep_rs"
            )
            _EP_DMA_RING.reduce_scatter_int8(xc, out, q_scratch)
            return out
        if _EP_DMA_RING.supports_full(xc):
            _EP_DMA_RING.reduce_scatter(xc, out)
            return out
    if (
        _EP_RING_CG is not None
        and x.shape[0] % _EP_RING_CG.world == 0
    ):
        rows = x.shape[0] // _EP_RING_CG.world
        if _EP_RING_CG_MIN_ROWS <= rows <= 384 and (x.numel() % (6 * 32)) == 0:
            chunk_elems = x.numel() // 6
            packed_bytes = chunk_elems + (chunk_elems // 32) * 2
            if packed_bytes <= _EP_RING_CG.max_chunk_bytes:
                xc = x.contiguous()
                out = xc.new_empty((rows, xc.shape[1]))
                add_t = _pop_valid_ep_combine_add(xc.device, rows, xc.shape[1])
                _pop_valid_ep_topk_ids(xc.device, xc.shape[0])
                q_scratch = _get_dma_q_scratch(
                    xc.device, packed_bytes + 64, "ep_rs_cg"
                )
                _EP_RING_CG.reduce_scatter_int8(xc, out, q_scratch, add_in=add_t)
                if add_t is not None:
                    from vllm.model_executor.layers.fused_moe import (
                        dsv4_mxfp4_decode as _dsv4_dec,
                    )

                    _dsv4_dec.mark_fused_shared(out, add_t)
                return out
    if (
        _EP_RS_TWOTIER_INT8 is not None
        and x.shape[0] % _EP_RS_TWOTIER_INT8.world == 0
    ):
        rows = x.shape[0] // _EP_RS_TWOTIER_INT8.world
        if _EP_TWOTIER_RS_MIN_ROWS <= rows <= _EP_RS_RING_MIN_ROWS:
            xc = x.contiguous()
            out = xc.new_empty((rows, xc.shape[1]))
            if _EP_RS_TWOTIER_INT8.supports(xc, out):
                add_t = _pop_valid_ep_combine_add(xc.device, rows, xc.shape[1])
                tid_t = _pop_valid_ep_topk_ids(xc.device, xc.shape[0])
                pc = (
                    _pop_pending_ep_post_collapse(xc.device)
                    if os.environ.get("VLLM_DSV41_EP_3P_FUSED_PC", "0") == "1"
                    else None
                )
                if pc is not None and add_t is not None:
                    res, pmix, rmix, premix, nw, neps, mhc_s = pc
                    pmix_c = pmix.reshape(rows, HC).contiguous()
                    if _EP_RS_TWOTIER_INT8.supports_post_collapse(
                        xc, res, pmix_c, rmix, premix, nw
                    ):
                        if mhc_s is not None:
                            torch.cuda.current_stream(xc.device).wait_stream(mhc_s)
                        res_out, linp = _EP_RS_TWOTIER_INT8.post_collapse(
                            xc,
                            res,
                            pmix_c,
                            rmix,
                            premix,
                            nw,
                            neps,
                            add_in=add_t,
                            topk_ids_all=tid_t,
                            placement_mode=_EP_RS_PLACEMENT_MODE,
                        )
                        from vllm.model_executor.layers.fused_moe import (
                            dsv4_mxfp4_decode as _dsv4_dec,
                        )

                        _dsv4_dec.mark_fused_shared(out, add_t)
                        _mark_fused_ep_post_collapse(out, res_out, linp)
                        return out
                _EP_RS_TWOTIER_INT8(
                    xc,
                    out,
                    add_in=add_t,
                    topk_ids_all=tid_t,
                    placement_mode=_EP_RS_PLACEMENT_MODE,
                )
                if add_t is not None:
                    from vllm.model_executor.layers.fused_moe import (
                        dsv4_mxfp4_decode as _dsv4_dec,
                    )

                    _dsv4_dec.mark_fused_shared(out, add_t)
                return out
    if (
        _EP_RS_DIRECT_INT8 is not None
        and x.shape[0] % _EP_RS_DIRECT_INT8.world == 0
    ):
        rows = x.shape[0] // _EP_RS_DIRECT_INT8.world
        if _EP_RS_INT8_MIN_ROWS <= rows <= _EP_RS_RING_MIN_ROWS:
            xc = x.contiguous()
            out = xc.new_empty((rows, xc.shape[1]))
            if _EP_RS_DIRECT_INT8.supports(xc, out):
                add_t = _pop_valid_ep_combine_add(xc.device, rows, xc.shape[1])
                tid_t = _pop_valid_ep_topk_ids(xc.device, xc.shape[0])
                pc = (
                    _pop_pending_ep_post_collapse(xc.device)
                    if os.environ.get("VLLM_DSV41_EP_DIRECT_INT8_FUSED_PC", "1") == "1"
                    else None
                )
                if pc is not None and add_t is not None:
                    res, pmix, rmix, premix, nw, neps, mhc_s = pc
                    pmix_c = pmix.reshape(rows, HC).contiguous()
                    if _EP_RS_DIRECT_INT8.supports_post_collapse_ep6(
                        xc, res, pmix_c, rmix, premix, nw
                    ):
                        if mhc_s is not None:
                            torch.cuda.current_stream(xc.device).wait_stream(mhc_s)
                        res_out, linp = _EP_RS_DIRECT_INT8.post_collapse_ep6(
                            xc,
                            res,
                            pmix_c,
                            rmix,
                            premix,
                            nw,
                            neps,
                            add_in=add_t,
                            topk_ids_all=tid_t,
                            placement_mode=_EP_RS_PLACEMENT_MODE,
                        )
                        from vllm.model_executor.layers.fused_moe import (
                            dsv4_mxfp4_decode as _dsv4_dec,
                        )

                        _dsv4_dec.mark_fused_shared(out, add_t)
                        _mark_fused_ep_post_collapse(out, res_out, linp)
                        return out
                _EP_RS_DIRECT_INT8(
                    xc,
                    out,
                    add_in=add_t,
                    topk_ids_all=tid_t,
                    placement_mode=_EP_RS_PLACEMENT_MODE,
                )
                if add_t is not None:
                    from vllm.model_executor.layers.fused_moe import (
                        dsv4_mxfp4_decode as _dsv4_dec,
                    )

                    _dsv4_dec.mark_fused_shared(out, add_t)
                return out
    if (
        _EP_RS_INT8 is not None
        and x.shape[0] % _EP_RS_INT8.world == 0
        and x.shape[0] // _EP_RS_INT8.world >= _EP_RS_INT8_MIN_ROWS
    ):
        rows = x.shape[0] // _EP_RS_INT8.world
        xc = x.contiguous()
        out = xc.new_empty((rows, xc.shape[1]))
        if _EP_RS_INT8.supports(xc, out):
            add_t = _pop_valid_ep_combine_add(xc.device, rows, xc.shape[1])
            _EP_RS_INT8(xc, out, add_in=add_t)
            if add_t is not None:
                from vllm.model_executor.layers.fused_moe import (
                    dsv4_mxfp4_decode as _dsv4_dec,
                )

                _dsv4_dec.mark_fused_shared(out, add_t)
            return out
    if _EP_RS_BF16 is not None and x.shape[0] % _EP_RS_BF16.world == 0:
        rows = x.shape[0] // _EP_RS_BF16.world
        xc = x.contiguous()
        out = xc.new_empty((rows, xc.shape[1]))
        if _EP_RS_BF16.supports(xc, out):
            add_t = _pop_valid_ep_combine_add(xc.device, rows, xc.shape[1])
            tid_t = _pop_valid_ep_topk_ids(xc.device, xc.shape[0])
            pc = _pop_pending_ep_post_collapse(xc.device)
            if pc is not None and add_t is not None:
                res, pmix, rmix, premix, nw, neps, mhc_s = pc
                pmix_c = pmix.reshape(rows, HC).contiguous()
                if _EP_RS_BF16.supports_post_collapse(
                    xc, res, pmix_c, rmix, premix, nw
                ):
                    if mhc_s is not None:
                        torch.cuda.current_stream(xc.device).wait_stream(mhc_s)
                    res_out, linp = _EP_RS_BF16.post_collapse(
                        xc,
                        res,
                        pmix_c,
                        rmix,
                        premix,
                        nw,
                        neps,
                        add_in=add_t,
                        topk_ids_all=tid_t,
                        placement_mode=_EP_RS_PLACEMENT_MODE,
                    )
                    from vllm.model_executor.layers.fused_moe import (
                        dsv4_mxfp4_decode as _dsv4_dec,
                    )

                    _dsv4_dec.mark_fused_shared(out, add_t)
                    _mark_fused_ep_post_collapse(out, res_out, linp)
                    return out
            _EP_RS_BF16(
                xc,
                out,
                add_in=add_t,
                topk_ids_all=tid_t,
                placement_mode=_EP_RS_PLACEMENT_MODE,
            )
            if add_t is not None:
                from vllm.model_executor.layers.fused_moe import (
                    dsv4_mxfp4_decode as _dsv4_dec,
                )

                _dsv4_dec.mark_fused_shared(out, add_t)
            return out
    return None


def try_ep_reduce_scatter_into(x: torch.Tensor, out: torch.Tensor) -> bool:
    """Fast uniform-size EP ReduceScatter writing directly into `out`."""
    if (
        x.dim() != 2
        or out.dim() != 2
        or x.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or not x.is_cuda
        or not out.is_cuda
    ):
        return False
    if (
        _EP_DMA_RING is not None
        and not torch.cuda.is_current_stream_capturing()
        and x.shape[0] >= 512 * _EP_DMA_RING.world
        and x.shape[0] % _EP_DMA_RING.world == 0
        and out.is_contiguous()
        and out.shape == (x.shape[0] // _EP_DMA_RING.world, x.shape[1])
    ):
        xc = x.contiguous()
        if (
            os.environ.get("VLLM_DSV41_EP_DMA_RS_INT8", "1") == "1"
            and _EP_DMA_RING.supports_full_int8(xc)
        ):
            chunk_elems = xc.numel() // _EP_DMA_RING.world
            q_scratch = _get_dma_q_scratch(
                xc.device, chunk_elems + (chunk_elems // 32) * 2 + 64, "ep_rs_into"
            )
            _EP_DMA_RING.reduce_scatter_int8(xc, out, q_scratch)
            return True
        if _EP_DMA_RING.supports_full(xc):
            _EP_DMA_RING.reduce_scatter(xc, out)
            return True
    if (
        _EP_RING_CG is not None
        and x.shape[0] % _EP_RING_CG.world == 0
    ):
        rows = x.shape[0] // _EP_RING_CG.world
        if _EP_RING_CG_MIN_ROWS <= rows <= 384 and (x.numel() % (6 * 32)) == 0:
            chunk_elems = x.numel() // 6
            packed_bytes = chunk_elems + (chunk_elems // 32) * 2
            if packed_bytes <= _EP_RING_CG.max_chunk_bytes:
                xc = x.contiguous()
                _pop_valid_ep_topk_ids(xc.device, xc.shape[0])
                q_scratch = _get_dma_q_scratch(
                    xc.device, packed_bytes + 64, "ep_rs_into_cg"
                )
                _EP_RING_CG.reduce_scatter_int8(xc, out, q_scratch)
                return True
    if (
        _EP_RS_TWOTIER_INT8 is not None
        and x.shape[0] % _EP_RS_TWOTIER_INT8.world == 0
    ):
        rows = x.shape[0] // _EP_RS_TWOTIER_INT8.world
        if _EP_TWOTIER_RS_MIN_ROWS <= rows <= _EP_RS_RING_MIN_ROWS:
            xc = x.contiguous()
            if _EP_RS_TWOTIER_INT8.supports(xc, out):
                add_t = _pop_valid_ep_combine_add(xc.device, rows, xc.shape[1])
                tid_t = _pop_valid_ep_topk_ids(xc.device, xc.shape[0])
                pc = (
                    _pop_pending_ep_post_collapse(xc.device)
                    if os.environ.get("VLLM_DSV41_EP_3P_FUSED_PC", "0") == "1"
                    else None
                )
                if pc is not None and add_t is not None:
                    res, pmix, rmix, premix, nw, neps, mhc_s = pc
                    pmix_c = pmix.reshape(rows, HC).contiguous()
                    if _EP_RS_TWOTIER_INT8.supports_post_collapse(
                        xc, res, pmix_c, rmix, premix, nw
                    ):
                        if mhc_s is not None:
                            torch.cuda.current_stream(xc.device).wait_stream(mhc_s)
                        res_out, linp = _EP_RS_TWOTIER_INT8.post_collapse(
                            xc,
                            res,
                            pmix_c,
                            rmix,
                            premix,
                            nw,
                            neps,
                            add_in=add_t,
                            topk_ids_all=tid_t,
                            placement_mode=_EP_RS_PLACEMENT_MODE,
                        )
                        from vllm.model_executor.layers.fused_moe import (
                            dsv4_mxfp4_decode as _dsv4_dec,
                        )

                        _dsv4_dec.mark_fused_shared(out, add_t)
                        _mark_fused_ep_post_collapse(out, res_out, linp)
                        return True
                _EP_RS_TWOTIER_INT8(
                    xc,
                    out,
                    add_in=add_t,
                    topk_ids_all=tid_t,
                    placement_mode=_EP_RS_PLACEMENT_MODE,
                )
                if add_t is not None:
                    from vllm.model_executor.layers.fused_moe import (
                        dsv4_mxfp4_decode as _dsv4_dec,
                    )

                    _dsv4_dec.mark_fused_shared(out, add_t)
                return True
    if (
        _EP_RS_DIRECT_INT8 is not None
        and x.shape[0] % _EP_RS_DIRECT_INT8.world == 0
    ):
        rows = x.shape[0] // _EP_RS_DIRECT_INT8.world
        if _EP_RS_INT8_MIN_ROWS <= rows <= _EP_RS_RING_MIN_ROWS:
            xc = x.contiguous()
            if _EP_RS_DIRECT_INT8.supports(xc, out):
                add_t = _pop_valid_ep_combine_add(xc.device, rows, xc.shape[1])
                tid_t = _pop_valid_ep_topk_ids(xc.device, xc.shape[0])
                pc = (
                    _pop_pending_ep_post_collapse(xc.device)
                    if os.environ.get("VLLM_DSV41_EP_DIRECT_INT8_FUSED_PC", "1") == "1"
                    else None
                )
                if pc is not None and add_t is not None:
                    res, pmix, rmix, premix, nw, neps, mhc_s = pc
                    pmix_c = pmix.reshape(rows, HC).contiguous()
                    if _EP_RS_DIRECT_INT8.supports_post_collapse_ep6(
                        xc, res, pmix_c, rmix, premix, nw
                    ):
                        if mhc_s is not None:
                            torch.cuda.current_stream(xc.device).wait_stream(mhc_s)
                        res_out, linp = _EP_RS_DIRECT_INT8.post_collapse_ep6(
                            xc,
                            res,
                            pmix_c,
                            rmix,
                            premix,
                            nw,
                            neps,
                            add_in=add_t,
                            topk_ids_all=tid_t,
                            placement_mode=_EP_RS_PLACEMENT_MODE,
                        )
                        from vllm.model_executor.layers.fused_moe import (
                            dsv4_mxfp4_decode as _dsv4_dec,
                        )

                        _dsv4_dec.mark_fused_shared(out, add_t)
                        _mark_fused_ep_post_collapse(out, res_out, linp)
                        return True
                _EP_RS_DIRECT_INT8(
                    xc,
                    out,
                    add_in=add_t,
                    topk_ids_all=tid_t,
                    placement_mode=_EP_RS_PLACEMENT_MODE,
                )
                if add_t is not None:
                    from vllm.model_executor.layers.fused_moe import (
                        dsv4_mxfp4_decode as _dsv4_dec,
                    )

                    _dsv4_dec.mark_fused_shared(out, add_t)
                return True
    if (
        _EP_RS_INT8 is not None
        and x.shape[0] % _EP_RS_INT8.world == 0
        and x.shape[0] // _EP_RS_INT8.world >= _EP_RS_INT8_MIN_ROWS
    ):
        rows = x.shape[0] // _EP_RS_INT8.world
        xc = x.contiguous()
        if _EP_RS_INT8.supports(xc, out):
            add_t = _pop_valid_ep_combine_add(xc.device, rows, xc.shape[1])
            _EP_RS_INT8(xc, out, add_in=add_t)
            if add_t is not None:
                from vllm.model_executor.layers.fused_moe import (
                    dsv4_mxfp4_decode as _dsv4_dec,
                )

                _dsv4_dec.mark_fused_shared(out, add_t)
            return True
    if _EP_RS_BF16 is not None and x.shape[0] % _EP_RS_BF16.world == 0:
        rows = x.shape[0] // _EP_RS_BF16.world
        xc = x.contiguous()
        if _EP_RS_BF16.supports(xc, out):
            add_t = _pop_valid_ep_combine_add(xc.device, rows, xc.shape[1])
            tid_t = _pop_valid_ep_topk_ids(xc.device, xc.shape[0])
            pc = _pop_pending_ep_post_collapse(xc.device)
            if pc is not None and add_t is not None:
                res, pmix, rmix, premix, nw, neps, mhc_s = pc
                pmix_c = pmix.reshape(rows, HC).contiguous()
                if _EP_RS_BF16.supports_post_collapse(
                    xc, res, pmix_c, rmix, premix, nw
                ):
                    if mhc_s is not None:
                        torch.cuda.current_stream(xc.device).wait_stream(mhc_s)
                    res_out, linp = _EP_RS_BF16.post_collapse(
                        xc,
                        res,
                        pmix_c,
                        rmix,
                        premix,
                        nw,
                        neps,
                        add_in=add_t,
                        topk_ids_all=tid_t,
                        placement_mode=_EP_RS_PLACEMENT_MODE,
                    )
                    from vllm.model_executor.layers.fused_moe import (
                        dsv4_mxfp4_decode as _dsv4_dec,
                    )

                    _dsv4_dec.mark_fused_shared(out, add_t)
                    _mark_fused_ep_post_collapse(out, res_out, linp)
                    return True
            _EP_RS_BF16(
                xc,
                out,
                add_in=add_t,
                topk_ids_all=tid_t,
                placement_mode=_EP_RS_PLACEMENT_MODE,
            )
            if add_t is not None:
                from vllm.model_executor.layers.fused_moe import (
                    dsv4_mxfp4_decode as _dsv4_dec,
                )

                _dsv4_dec.mark_fused_shared(out, add_t)
            return True
    return False


_EP_COMM_STREAMS: dict[int, torch.cuda.Stream] = {}


def get_ep_comm_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    s = _EP_COMM_STREAMS.get(idx)
    if s is None:
        # High-priority stream prevents marlin_moe_wna16 from starving comm launches.
        s = torch.cuda.Stream(device=device, priority=-1)
        _EP_COMM_STREAMS[idx] = s
    return s


def ep_2mb_collectives_ready() -> bool:
    return (_EP_DMA_RING is not None) or (
        _EP_AG_INT8_META is not None and _EP_RS_INT8 is not None
    )


def init_dp_engram_collectives(
    dp_group,
    row_bytes: int = 4 * 256 * 2,
    capacity: int = 1024,
    hash_row_bytes: int = 2 * 24 * 4,
) -> None:
    """Initialize DP Lamport 1-hop tiled AllToAll + hash AllGather + CE-DMA A2A for Engram."""
    global _DP_ENGRAM_A2A, _DP_ENGRAM_CE_A2A, _DP_ENGRAM_HASH_AG
    if _DP_ENGRAM_A2A is not None:
        return
    if os.environ.get("VLLM_DSV41_ENGRAM_DP_A2A", "1") != "1":
        return
    world = dp_group.world_size
    if world < 2:
        return
    device = torch.device(f"cuda:{torch.cuda.current_device()}")
    capacity = max(capacity, 1024)
    try:
        _DP_ENGRAM_A2A = AmpereRowAllToAll(
            dp_group.device_group,
            row_bytes=row_bytes,
            capacity=capacity,
            device=device,
        )
        if hash_row_bytes > 0 and hash_row_bytes % FRAGMENT_BYTES == 0:
            _DP_ENGRAM_HASH_AG = AmpereRowAllGather(
                dp_group.device_group,
                row_bytes=hash_row_bytes,
                capacity=max(capacity, 512),
                device=device,
                ring_min_rows=min(capacity, 384),
            )
        from .pcie_dma_ring import get_or_init_ce_a2a

        _DP_ENGRAM_CE_A2A = get_or_init_ce_a2a(
            dp_group, max_peer_bytes=6144 * row_bytes
        )
        logger.info_once(
            "DSV4.1 Engram DP=%d Lamport+CE AllToAll+HashAG enabled "
            "(row_bytes=%d, hash_row_bytes=%d, tile_cap=%d, ce_a2a=%s).",
            world,
            row_bytes,
            hash_row_bytes,
            capacity,
            _DP_ENGRAM_CE_A2A is not None,
        )
    except Exception as exc:
        logger.warning_once("DSV4.1 Engram DP Lamport AllToAll init failed: %s", exc)
        _DP_ENGRAM_A2A = None
        _DP_ENGRAM_CE_A2A = None
        _DP_ENGRAM_HASH_AG = None


def dp_engram_ce_a2a_ready() -> bool:
    return _DP_ENGRAM_CE_A2A is not None


def try_dp_engram_hash_all_gather(hash_ids: torch.Tensor) -> torch.Tensor | None:
    """CUDA-graph-safe DP Lamport AllGather for Engram `[slot, ...]` int32 hashes."""
    if (
        _DP_ENGRAM_HASH_AG is None
        or not hash_ids.is_cuda
        or hash_ids.dtype != torch.int32
        or hash_ids.shape[0] <= 0
    ):
        return None
    hc = hash_ids.contiguous()
    flat = hc.view(hc.shape[0], -1)
    out = flat.new_empty((_DP_ENGRAM_HASH_AG.world * flat.shape[0], flat.shape[1]))
    if not _DP_ENGRAM_HASH_AG.supports(flat, out):
        return None
    _DP_ENGRAM_HASH_AG(flat, out)
    return out.view(_DP_ENGRAM_HASH_AG.world * hc.shape[0], *hc.shape[1:])


def try_dp_engram_all_to_all(staged: torch.Tensor, slot: int) -> torch.Tensor | None:
    """CUDA-graph-safe tiled 1-hop Lamport or Copy-Engine AllToAll for Engram `[DP*slot, H, D]` BF16."""
    if (
        not staged.is_cuda
        or staged.dtype != torch.bfloat16
        or staged.dim() != 3
        or slot <= 0
    ):
        return None
    if (
        _DP_ENGRAM_CE_A2A is not None
        and not torch.cuda.is_current_stream_capturing()
        and slot >= 256
        and staged.shape[0] == _DP_ENGRAM_CE_A2A.world * slot
    ):
        sc = staged.contiguous()
        if _DP_ENGRAM_CE_A2A.supports(sc):
            recv = torch.empty_like(sc)
            _DP_ENGRAM_CE_A2A.all_to_all(sc, recv)
            return recv
    if _DP_ENGRAM_A2A is None or staged.shape[0] != _DP_ENGRAM_A2A.world * slot:
        return None
    flat = staged.contiguous().view(staged.shape[0], -1)
    recv = torch.empty_like(flat)
    if not _DP_ENGRAM_A2A.supports(flat, recv, slot):
        return None
    _DP_ENGRAM_A2A(flat, recv, slot)
    return recv.view_as(staged)


def try_tp_engram_sp_all_to_all(
    rows: torch.Tensor, chunk: int
) -> torch.Tensor | None:
    """CUDA-graph-safe tiled 1-hop TP=2 PIX AllToAll (CE-DMA in prefill, Lamport in decode)."""
    if (
        not rows.is_cuda
        or rows.dtype != torch.bfloat16
        or rows.dim() != 3
        or chunk <= 0
    ):
        return None
    if (
        _TP_ENGRAM_CE_A2A is not None
        and not torch.cuda.is_current_stream_capturing()
        and chunk >= 256
    ):
        tp_size = _TP_ENGRAM_CE_A2A.world
        num_tokens, local_heads, dim = rows.shape
        total_rows = tp_size * chunk
        r_in = (
            torch.nn.functional.pad(rows, (0, 0, 0, 0, 0, total_rows - num_tokens))
            if num_tokens < total_rows
            else rows
        )
        rc = r_in.contiguous()
        if _TP_ENGRAM_CE_A2A.supports(rc):
            recv = torch.empty_like(rc)
            _TP_ENGRAM_CE_A2A.all_to_all(rc, recv)
            return (
                recv.view(tp_size, chunk, local_heads, dim)
                .transpose(0, 1)
                .reshape(chunk, tp_size * local_heads, dim)
                .contiguous()
            )
    if _TP_ENGRAM_SP_A2A is None:
        return None
    tp_size = _TP_ENGRAM_SP_A2A.world
    num_tokens, local_heads, dim = rows.shape
    total_rows = tp_size * chunk
    if num_tokens < total_rows:
        rows = torch.nn.functional.pad(rows, (0, 0, 0, 0, 0, total_rows - num_tokens))
    flat = rows.contiguous().view(total_rows, local_heads * dim)
    recv = torch.empty_like(flat)
    if not _TP_ENGRAM_SP_A2A.supports(flat, recv, chunk):
        return None
    _TP_ENGRAM_SP_A2A(flat, recv, chunk)
    return (
        recv.view(tp_size, chunk, local_heads, dim)
        .transpose(0, 1)
        .reshape(chunk, tp_size * local_heads, dim)
        .contiguous()
    )


def try_tp_engram_all_gather(out: torch.Tensor) -> torch.Tensor | None:
    """1-hop Lamport PIX AllGather for Engram `[M, 6, 256]` BF16 -> `[M, 12, 256]`."""
    if (
        _TP_ENGRAM_AG is None
        or out.dim() != 3
        or out.dtype != torch.bfloat16
        or not out.is_cuda
        or out.shape[1] != 6
        or out.shape[2] != 256
    ):
        return None
    m = out.shape[0]
    flat = out.contiguous().view(m, 6 * 256)
    gathered = flat.new_empty((_TP_ENGRAM_AG.world * m, 6 * 256))
    if not _TP_ENGRAM_AG.supports(flat, gathered):
        return None
    _TP_ENGRAM_AG(flat, gathered)
    return (
        gathered.view(_TP_ENGRAM_AG.world, m, 6, 256)
        .transpose(0, 1)
        .reshape(m, _TP_ENGRAM_AG.world * 6, 256)
        .contiguous()
    )


def try_tp_dma_all_gather_raw(local: torch.Tensor) -> torch.Tensor | None:
    """Bit-exact Copy-Engine PIX DMA AllGather along dim 0 for arbitrary dtypes."""
    if (
        _TP_DMA_RING is None
        or not local.is_cuda
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    lc = local.contiguous()
    nbytes = lc.numel() * lc.element_size()
    if nbytes < 131072 or (nbytes % 16) != 0 or nbytes > _TP_DMA_RING.max_chunk_bytes:
        return None
    out = lc.new_empty((_TP_DMA_RING.world * lc.shape[0], *lc.shape[1:]))
    _TP_DMA_RING.all_gather(
        lc.view(torch.uint8).view(torch.bfloat16),
        out.view(torch.uint8).view(torch.bfloat16),
    )
    return out


def try_tp_dma_all_reduce_inplace(buf: torch.Tensor) -> bool:
    """Bit-exact Copy-Engine PIX DMA AllReduce in-place for large prefill BF16."""
    if (
        _TP_DMA_RING is None
        or not buf.is_cuda
        or torch.cuda.is_current_stream_capturing()
        or not _TP_DMA_RING.supports_full(buf)
    ):
        return False
    _TP_DMA_RING.all_reduce_inplace(buf)
    return True
