# SPDX-License-Identifier: Apache-2.0
"""SM80 Copy-Engine Ring DMA collective wrapper (lossless BF16).

Uses `_dsv41_pcie_dma_C` (pure `cudaMemcpyAsync` ring on dedicated Copy-Engine
streams + 1-CTA system-scope 64-bit PTX flags + <=64-CTA vectorized BF16 local
add) with a fixed O(1) triple-buffered slab (K = 3 slots regardless of
world_size) and lightweight bidirectional ACK flow-control.

Canonical chunk ownership: rank `r` owns chunk `r = [r * S : (r + 1) * S]`,
identical to `torch.distributed.reduce_scatter_single` and `all_gather_single`.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

_CHANNELS: dict[tuple[int, int], "PcieDmaRing | None"] = {}
_NEXT_CHAN_ID = 0
_RING_SLOTS = 3


def pcie_dma_ring_enabled() -> bool:
    raw = os.environ.get("VLLM_DSV41_PREFILL_DMA_RING", "0").strip().lower()
    return raw in ("1", "true", "yes", "auto", "force")


def prefill_row_shard_enabled() -> bool:
    raw = os.environ.get("VLLM_DSV41_PREFILL_ROW_SHARD", "0").strip().lower()
    return raw in ("1", "true", "yes", "auto", "force")


def prefill_row_shard_attn_enabled() -> bool:
    raw = os.environ.get("VLLM_DSV41_PREFILL_ROW_SHARD_ATTN", "0").strip().lower()
    return raw in ("1", "true", "yes", "force")


def prefill_ag_int8_enabled() -> bool:
    raw = os.environ.get("VLLM_DSV41_PREFILL_AG_INT8", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def prefill_2mb_oproj_enabled() -> bool:
    raw = os.environ.get("VLLM_DSV41_PREFILL_2MB_OPROJ", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def prefill_async_engram_enabled() -> bool:
    raw = os.environ.get("VLLM_DSV41_PREFILL_ASYNC_ENGRAM", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def prefill_2mb_moe_enabled(
    num_tokens: int, ep_size: int, world_size: int = 4
) -> bool:
    raw = os.environ.get("VLLM_DSV41_PREFILL_2MB_MOE", "auto").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "force"):
        return num_tokens >= 1024
    # Auto: splitting MoE into 2 microbatches re-reads all 384 experts' weights
    # from HBM. On TP2 (world_size<=2, ni=1152), per-GPU MoE weights are 2x larger
    # (~3.35 GiB/layer) while ring traffic is 0.5x (1 hop), so 2-MB MoE loses ~11%
    # even at M=4096. On EP>=6 or 4+ GPUs with M>=4096, smaller per-GPU weights
    # against heavier multi-hop collectives make 2-MB MoE a net win.
    if world_size <= 2:
        return False
    return (num_tokens >= 4096) or (ep_size >= 6 and num_tokens >= 3072)


def _load_ext():
    try:
        from vllm import _dsv41_pcie_dma_C  # type: ignore[attr-defined]

        return _dsv41_pcie_dma_C
    except Exception:
        try:
            import _dsv41_pcie_dma_C  # type: ignore[import-not-found]

            return _dsv41_pcie_dma_C
        except Exception:
            return None


class PcieDmaRing:
    """One initialized Copy-Engine Ring DMA channel over a TP group."""

    def __init__(
        self,
        *,
        ext: Any,
        chan_id: int,
        rank: int,
        world: int,
        max_chunk_bytes: int,
        device: torch.device,
        local_slab_ptr: int,
        local_flags_ptr: int,
        next_slab_ptr: int,
        next_flags_ptr: int,
        prev_flags_ptr: int,
        ccw_chan_id: int = -1,
        ccw_max_chunk_bytes: int = 0,
        ccw_ptrs: tuple[int, ...] = (),
    ) -> None:
        self._ext = ext
        self.chan_id = chan_id
        self.rank = rank
        self.world = world
        self.max_chunk_bytes = max_chunk_bytes
        self.device = device
        # Raw cudaMalloc base pointers (0-offset, safe for cudaIpcGetMemHandle).
        self._local_slab_ptr = local_slab_ptr
        self._local_flags_ptr = local_flags_ptr
        self._next_slab_ptr = next_slab_ptr
        self._next_flags_ptr = next_flags_ptr
        self._prev_flags_ptr = prev_flags_ptr
        self.ccw_chan_id = ccw_chan_id
        self.ccw_max_chunk_bytes = ccw_max_chunk_bytes
        self._ccw_ptrs = ccw_ptrs

    def supports_full(self, x: torch.Tensor) -> bool:
        if (
            x.dtype != torch.bfloat16
            or not x.is_cuda
            or not x.is_contiguous()
            or x.device != self.device
        ):
            return False
        numel = x.numel()
        if numel == 0 or (numel % (self.world * 8)) != 0:
            return False
        return (numel // self.world) * 2 <= self.max_chunk_bytes

    def supports_shard(self, shard: torch.Tensor) -> bool:
        if (
            shard.dtype != torch.bfloat16
            or not shard.is_cuda
            or not shard.is_contiguous()
            or shard.device != self.device
        ):
            return False
        numel = shard.numel()
        if numel == 0 or (numel % 8) != 0:
            return False
        return numel * 2 <= self.max_chunk_bytes

    def reduce_scatter(
        self,
        inp: torch.Tensor,
        out: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        s = stream if stream is not None else torch.cuda.current_stream(self.device)
        self._ext.ce_reduce_scatter(self.chan_id, inp, out, int(s.cuda_stream))

    def supports_full_int8(self, x: torch.Tensor) -> bool:
        if (
            not hasattr(self._ext, "ce_reduce_scatter_int8")
            or x.dtype != torch.bfloat16
            or not x.is_cuda
            or not x.is_contiguous()
            or x.device != self.device
        ):
            return False
        numel = x.numel()
        if numel == 0 or (numel % (self.world * 32)) != 0:
            return False
        chunk_elems = numel // self.world
        packed_bytes = chunk_elems + (chunk_elems // 32) * 2
        return packed_bytes <= self.max_chunk_bytes

    def reduce_scatter_int8(
        self,
        inp: torch.Tensor,
        out: torch.Tensor,
        q_scratch: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        s = stream if stream is not None else torch.cuda.current_stream(self.device)
        if (
            self.ccw_chan_id >= 0
            and hasattr(self._ext, "ce_reduce_scatter_int8_bidir")
            and (inp.numel() % (self.world * 64)) == 0
        ):
            half_elems = inp.numel() // (self.world * 2)
            packed = half_elems + (half_elems // 32) * 2
            stride = (packed + 15) & ~15
            if packed <= self.ccw_max_chunk_bytes and q_scratch.numel() >= 2 * stride:
                self._ext.ce_reduce_scatter_int8_bidir(
                    self.chan_id, self.ccw_chan_id, inp, out, q_scratch, int(s.cuda_stream)
                )
                return
        self._ext.ce_reduce_scatter_int8(
            self.chan_id, inp, out, q_scratch, int(s.cuda_stream)
        )

    def all_gather(
        self,
        shard: torch.Tensor,
        out: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        s = stream if stream is not None else torch.cuda.current_stream(self.device)
        nbytes = shard.numel() * shard.element_size()
        if (
            self.ccw_chan_id >= 0
            and hasattr(self._ext, "ce_all_gather_bidir")
            and (nbytes % 32) == 0
            and (nbytes // 2) <= self.ccw_max_chunk_bytes
        ):
            self._ext.ce_all_gather_bidir(
                self.chan_id, self.ccw_chan_id, shard, out, int(s.cuda_stream)
            )
            return
        self._ext.ce_all_gather(self.chan_id, shard, out, int(s.cuda_stream))

    def supports_shard_int8(self, shard: torch.Tensor) -> bool:
        if (
            not hasattr(self._ext, "ce_all_gather_int8")
            or shard.dtype != torch.bfloat16
            or not shard.is_cuda
            or not shard.is_contiguous()
            or shard.device != self.device
        ):
            return False
        numel = shard.numel()
        if numel == 0 or (numel % 32) != 0:
            return False
        packed_bytes = numel + (numel // 32) * 2
        return packed_bytes <= self.max_chunk_bytes

    def all_gather_int8(
        self,
        shard: torch.Tensor,
        out: torch.Tensor,
        q_scratch: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        s = stream if stream is not None else torch.cuda.current_stream(self.device)
        self._ext.ce_all_gather_int8(
            self.chan_id, shard, out, q_scratch, int(s.cuda_stream)
        )

    def all_reduce_inplace(
        self,
        buf: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        s = stream if stream is not None else torch.cuda.current_stream(self.device)
        self._ext.ce_all_reduce_inplace(self.chan_id, buf, int(s.cuda_stream))


def get_or_init_pcie_dma_ring(
    tp_group: Any,
    hidden_size: int,
    max_tokens: int,
) -> PcieDmaRing | None:
    """Collectively initialize (or fetch cached) Copy-Engine Ring DMA channel."""
    global _NEXT_CHAN_ID
    if not pcie_dma_ring_enabled():
        return None
    world = tp_group.world_size
    if world < 2 or world > 16:
        return None
    rank = tp_group.rank_in_group
    device = torch.device(f"cuda:{torch.cuda.current_device()}")
    key = (id(tp_group), int(device.index or 0))
    if key in _CHANNELS:
        return _CHANNELS[key]

    ext = _load_ext()
    if ext is None:
        logger.warning_once(
            "DSV4.1 PCIe DMA Ring requested but _dsv41_pcie_dma_C is unavailable; "
            "falling back to PyNCCL."
        )
        _CHANNELS[key] = None
        return None

    cpu_group = tp_group.cpu_group
    # 1. Verify bidirectional CUDA P2P access along the ring on every rank.
    my_dev = int(device.index or 0)
    all_devs: list[int | None] = [None] * world
    dist.all_gather_object(all_devs, my_dev, group=cpu_group)
    next_rank = (rank + 1) % world
    prev_rank = (rank - 1 + world) % world
    next_dev = int(all_devs[next_rank])  # type: ignore[arg-type]
    prev_dev = int(all_devs[prev_rank])  # type: ignore[arg-type]
    peer_ok = bool(ext.can_access_peer(my_dev, next_dev)) and bool(
        ext.can_access_peer(my_dev, prev_dev)
    )
    all_ok: list[bool | None] = [None] * world
    dist.all_gather_object(all_ok, peer_ok, group=cpu_group)
    if not all(all_ok):
        logger.info_once(
            "DSV4.1 PCIe DMA Ring: P2P access unavailable along ring (%s); "
            "falling back to PyNCCL.",
            all_ok,
        )
        _CHANNELS[key] = None
        return None

    # 2. Size O(1) triple-buffered slab (K=3 fixed slots independent of world_size).
    cap_tokens = max(1024, min(int(max_tokens), 4096 * world))
    aligned_tokens = ((cap_tokens + world - 1) // world) * world
    chunk_rows = aligned_tokens // world
    max_chunk_bytes = chunk_rows * hidden_size * 2
    # 16-byte align
    max_chunk_bytes = ((max_chunk_bytes + 15) // 16) * 16
    num_slots = int(ext.ring_num_slots()) if hasattr(ext, "ring_num_slots") else _RING_SLOTS
    slab_bytes = num_slots * max_chunk_bytes

    # 2 * num_slots 128-byte cachelines (data + ack flags), page-aligned.
    flags_bytes = 4096
    local_slab_ptr = 0
    local_flags_ptr = 0
    next_slab_ptr = 0
    next_flags_ptr = 0
    prev_flags_ptr = 0
    try:
        # Allocate dedicated 0-offset cudaMalloc buffers outside PyTorch's
        # CUDACachingAllocator (cudaIpcGetMemHandle ignores sub-block offsets!).
        local_slab_ptr = int(ext.alloc_ipc_buffer(slab_bytes))
        local_flags_ptr = int(ext.alloc_ipc_buffer(flags_bytes))
        h_slab = ext.get_ipc_handle_bytes(local_slab_ptr)
        h_flags = ext.get_ipc_handle_bytes(local_flags_ptr)
        all_slabs: list[Any] = [None] * world
        all_flags: list[Any] = [None] * world
        dist.all_gather_object(all_slabs, h_slab, group=cpu_group)
        dist.all_gather_object(all_flags, h_flags, group=cpu_group)

        next_slab_ptr = int(ext.open_ipc_handle_bytes(all_slabs[next_rank]))
        next_flags_ptr = int(ext.open_ipc_handle_bytes(all_flags[next_rank]))
        # For world == 2, prev_rank == next_rank: reuse the open IPC handle
        # rather than opening the same handle twice (cudaErrorAlreadyMapped).
        if prev_rank == next_rank:
            prev_flags_ptr = next_flags_ptr
        else:
            prev_flags_ptr = int(ext.open_ipc_handle_bytes(all_flags[prev_rank]))

        chan_id = _NEXT_CHAN_ID
        _NEXT_CHAN_ID += 1
        ext.init_channel(
            chan_id,
            rank,
            world,
            max_chunk_bytes,
            local_slab_ptr,
            next_slab_ptr,
            local_flags_ptr,
            next_flags_ptr,
            prev_flags_ptr,
        )
        ccw_chan_id = -1
        ccw_max_chunk_bytes = 0
        ccw_ptrs: tuple[int, ...] = ()
        if (
            world >= 3
            and hasattr(ext, "ce_all_gather_bidir")
            and os.environ.get("VLLM_DSV41_EP_DMA_BIDIR", "0") == "1"
        ):
            ccw_max_chunk_bytes = (((max_chunk_bytes + 1) // 2) + 15) & ~15
            ccw_slab_bytes = num_slots * ccw_max_chunk_bytes
            c_loc_slab = int(ext.alloc_ipc_buffer(ccw_slab_bytes))
            c_loc_flags = int(ext.alloc_ipc_buffer(flags_bytes))
            hc_slab = ext.get_ipc_handle_bytes(c_loc_slab)
            hc_flags = ext.get_ipc_handle_bytes(c_loc_flags)
            all_c_slabs: list[Any] = [None] * world
            all_c_flags: list[Any] = [None] * world
            dist.all_gather_object(all_c_slabs, hc_slab, group=cpu_group)
            dist.all_gather_object(all_c_flags, hc_flags, group=cpu_group)
            # CCW ring: next is prev_rank, prev is next_rank!
            c_next_slab = int(ext.open_ipc_handle_bytes(all_c_slabs[prev_rank]))
            c_next_flags = int(ext.open_ipc_handle_bytes(all_c_flags[prev_rank]))
            c_prev_flags = int(ext.open_ipc_handle_bytes(all_c_flags[next_rank]))
            ccw_chan_id = _NEXT_CHAN_ID
            _NEXT_CHAN_ID += 1
            ext.init_channel(
                ccw_chan_id,
                rank,
                world,
                ccw_max_chunk_bytes,
                c_loc_slab,
                c_next_slab,
                c_loc_flags,
                c_next_flags,
                c_prev_flags,
            )
            ccw_ptrs = (c_loc_slab, c_loc_flags, c_next_slab, c_next_flags, c_prev_flags)
        dist.barrier(group=cpu_group)
    except Exception as exc:
        if prev_flags_ptr and prev_flags_ptr != next_flags_ptr:
            ext.close_ipc_handle(prev_flags_ptr)
        if next_flags_ptr:
            ext.close_ipc_handle(next_flags_ptr)
        if next_slab_ptr:
            ext.close_ipc_handle(next_slab_ptr)
        if local_slab_ptr:
            ext.free_ipc_buffer(local_slab_ptr)
        if local_flags_ptr:
            ext.free_ipc_buffer(local_flags_ptr)
        logger.warning_once(
            "DSV4.1 PCIe DMA Ring initialization failed (%s); falling back to PyNCCL.",
            exc,
        )
        _CHANNELS[key] = None
        return None

    ring = PcieDmaRing(
        ext=ext,
        chan_id=chan_id,
        rank=rank,
        world=world,
        max_chunk_bytes=max_chunk_bytes,
        device=device,
        local_slab_ptr=local_slab_ptr,
        local_flags_ptr=local_flags_ptr,
        next_slab_ptr=next_slab_ptr,
        next_flags_ptr=next_flags_ptr,
        prev_flags_ptr=prev_flags_ptr,
        ccw_chan_id=ccw_chan_id,
        ccw_max_chunk_bytes=ccw_max_chunk_bytes,
        ccw_ptrs=ccw_ptrs,
    )
    _CHANNELS[key] = ring
    hw_ok = bool(ext.hw_memops_ready()) if hasattr(ext, "hw_memops_ready") else False
    logger.info_once(
        "DSV4.1 Prefill: Copy-Engine Ring DMA enabled (world=%d, bidir=%s, hw_memops=%s, "
        "slots=%d, max_tokens=%d, slab=%.1f MiB/rank).",
        world,
        ccw_chan_id >= 0,
        hw_ok,
        num_slots,
        aligned_tokens,
        slab_bytes / (1024 * 1024),
    )
    return ring


_A2A_CHANNELS: dict[tuple[int, int, int], "CeA2aChannel | None"] = {}
_RING_CG_CHANNELS: dict[tuple[int, int], "CeRingCgChannel | None"] = {}


class CeA2aChannel:
    """Copy-Engine P2P All-To-All channel (zero SM usage, CUDA-Graph safe)."""

    def __init__(
        self,
        *,
        ext: Any,
        chan_id: int,
        rank: int,
        world: int,
        max_peer_bytes: int,
        device: torch.device,
        ptrs: tuple[int, ...],
    ) -> None:
        self._ext = ext
        self.chan_id = chan_id
        self.rank = rank
        self.world = world
        self.max_peer_bytes = max_peer_bytes
        self.device = device
        self._ptrs = ptrs

    def supports(self, send_buf: torch.Tensor) -> bool:
        if not send_buf.is_cuda or not send_buf.is_contiguous() or send_buf.device != self.device:
            return False
        total = send_buf.numel() * send_buf.element_size()
        if total <= 0 or (total % self.world) != 0:
            return False
        return (total // self.world) <= self.max_peer_bytes

    def all_to_all(
        self,
        send_buf: torch.Tensor,
        recv_buf: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        s = stream if stream is not None else torch.cuda.current_stream(self.device)
        self._ext.ce_all_to_all(self.chan_id, send_buf, recv_buf, int(s.cuda_stream))


def get_or_init_ce_a2a(
    group: Any,
    *,
    max_peer_bytes: int,
) -> CeA2aChannel | None:
    """Initialize a Copy-Engine P2P All-To-All channel for `group`."""
    global _NEXT_CHAN_ID
    world = group.world_size
    if world < 2 or world > 8:
        return None
    rank = group.rank_in_group
    device = torch.device(f"cuda:{torch.cuda.current_device()}")
    aligned_bytes = ((max_peer_bytes + 15) // 16) * 16
    key = (id(group.cpu_group), world, aligned_bytes)
    if key in _A2A_CHANNELS:
        return _A2A_CHANNELS[key]

    ext = _load_ext()
    if ext is None or not hasattr(ext, "init_a2a_channel"):
        _A2A_CHANNELS[key] = None
        return None

    cpu_group = group.cpu_group
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    all_devs: list[Any] = [None] * world
    dist.all_gather_object(all_devs, dev_idx, group=cpu_group)
    p2p_ok = all(
        bool(ext.can_access_peer(dev_idx, int(d)))
        for p, d in enumerate(all_devs)
        if p != rank
    )
    all_ok: list[Any] = [None] * world
    dist.all_gather_object(all_ok, p2p_ok, group=cpu_group)
    if not all(all_ok):
        _A2A_CHANNELS[key] = None
        return None

    slab_bytes = world * aligned_bytes
    flags_bytes = 4096
    loc_slab = loc_flags = 0
    opened: list[int] = []
    try:
        loc_slab = int(ext.alloc_ipc_buffer(slab_bytes))
        loc_flags = int(ext.alloc_ipc_buffer(flags_bytes))
        all_slabs: list[Any] = [None] * world
        all_flags: list[Any] = [None] * world
        dist.all_gather_object(all_slabs, ext.get_ipc_handle_bytes(loc_slab), group=cpu_group)
        dist.all_gather_object(all_flags, ext.get_ipc_handle_bytes(loc_flags), group=cpu_group)
        peer_slabs: list[int] = []
        peer_flags: list[int] = []
        for p in range(world):
            if p == rank:
                peer_slabs.append(loc_slab)
                peer_flags.append(loc_flags)
            else:
                ps = int(ext.open_ipc_handle_bytes(all_slabs[p]))
                pf = int(ext.open_ipc_handle_bytes(all_flags[p]))
                opened.extend([ps, pf])
                peer_slabs.append(ps)
                peer_flags.append(pf)
        chan_id = _NEXT_CHAN_ID
        _NEXT_CHAN_ID += 1
        ext.init_a2a_channel(chan_id, rank, world, aligned_bytes, peer_slabs, peer_flags)
        dist.barrier(group=cpu_group)
    except Exception as exc:
        for ptr in opened:
            ext.close_ipc_handle(ptr)
        if loc_slab:
            ext.free_ipc_buffer(loc_slab)
        if loc_flags:
            ext.free_ipc_buffer(loc_flags)
        logger.warning_once("DSV4.1 CE A2A init failed (world=%d): %s", world, exc)
        _A2A_CHANNELS[key] = None
        return None

    ch = CeA2aChannel(
        ext=ext,
        chan_id=chan_id,
        rank=rank,
        world=world,
        max_peer_bytes=aligned_bytes,
        device=device,
        ptrs=(loc_slab, loc_flags, *opened),
    )
    _A2A_CHANNELS[key] = ch
    logger.info_once(
        "DSV4.1 Copy-Engine P2P A2A enabled (world=%d, max_peer=%.2f MiB, slab=%.2f MiB/rank).",
        world,
        aligned_bytes / (1024 * 1024),
        slab_bytes / (1024 * 1024),
    )
    return ch


class CeRingCgChannel:
    """CUDA-Graph-safe self-resetting 6-GPU Unidir Ring Copy-Engine DMA channel."""

    def __init__(
        self,
        *,
        ext: Any,
        ag_chan_id: int,
        rs_chan_id: int,
        rank: int,
        max_chunk_bytes: int,
        device: torch.device,
        ptrs: tuple[int, ...],
    ) -> None:
        self._ext = ext
        self.ag_chan_id = ag_chan_id
        self.rs_chan_id = rs_chan_id
        self.rank = rank
        self.world = 6
        self.max_chunk_bytes = max_chunk_bytes
        self.device = device
        self._ptrs = ptrs

    def all_gather(
        self,
        shard: torch.Tensor,
        out: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        s = stream if stream is not None else torch.cuda.current_stream(self.device)
        self._ext.ce_all_gather_ring_cg(self.ag_chan_id, shard, out, int(s.cuda_stream))

    def reduce_scatter_int8(
        self,
        inp: torch.Tensor,
        out: torch.Tensor,
        q_scratch: torch.Tensor,
        add_in: torch.Tensor | None = None,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        s = stream if stream is not None else torch.cuda.current_stream(self.device)
        self._ext.ce_reduce_scatter_int8_ring_cg(
            self.rs_chan_id, inp, out, q_scratch, add_in, int(s.cuda_stream)
        )


def get_or_init_ep_ring_cg(
    ep_group: Any,
    *,
    max_rows_per_rank: int = 384,
    max_row_bytes: int = 5504,
) -> CeRingCgChannel | None:
    """Initialize dedicated CUDA-Graph-safe 6-GPU Unidir Ring CE-DMA channels for AG & RS."""
    global _NEXT_CHAN_ID
    world = ep_group.world_size
    if world != 6:
        return None
    rank = ep_group.rank_in_group
    device = torch.device(f"cuda:{torch.cuda.current_device()}")
    max_chunk_bytes = ((max_rows_per_rank * max_row_bytes + 15) // 16) * 16
    key = (id(ep_group.cpu_group), max_chunk_bytes)
    if key in _RING_CG_CHANNELS:
        return _RING_CG_CHANNELS[key]

    ext = _load_ext()
    if (
        ext is None
        or not hasattr(ext, "ce_all_gather_ring_cg")
        or not hasattr(ext, "ce_reduce_scatter_int8_ring_cg")
    ):
        _RING_CG_CHANNELS[key] = None
        return None

    cpu_group = ep_group.cpu_group
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    all_devs: list[Any] = [None] * world
    dist.all_gather_object(all_devs, dev_idx, group=cpu_group)
    p2p_ok = all(
        bool(ext.can_access_peer(dev_idx, int(d)))
        for p, d in enumerate(all_devs)
        if p != rank
    )
    all_ok: list[Any] = [None] * world
    dist.all_gather_object(all_ok, p2p_ok, group=cpu_group)
    if not all(all_ok):
        _RING_CG_CHANNELS[key] = None
        return None

    num_slots = int(ext.twotier_num_slots())
    slab_bytes = num_slots * max_chunk_bytes
    flags_bytes = 4096
    all_ptrs: list[int] = []
    cids: list[int] = []
    try:
        for _ in range(2):  # separate AG & RS channels so ACK masks never collide
            loc_slab = int(ext.alloc_ipc_buffer(slab_bytes))
            loc_flags = int(ext.alloc_ipc_buffer(flags_bytes))
            all_ptrs.extend([loc_slab, loc_flags])
            slabs_h: list[Any] = [None] * world
            flags_h: list[Any] = [None] * world
            dist.all_gather_object(slabs_h, ext.get_ipc_handle_bytes(loc_slab), group=cpu_group)
            dist.all_gather_object(flags_h, ext.get_ipc_handle_bytes(loc_flags), group=cpu_group)
            peer_slabs = []
            peer_flags = []
            for p in range(world):
                if p == rank:
                    peer_slabs.append(loc_slab)
                    peer_flags.append(loc_flags)
                else:
                    ps = int(ext.open_ipc_handle_bytes(slabs_h[p]))
                    pf = int(ext.open_ipc_handle_bytes(flags_h[p]))
                    all_ptrs.extend([ps, pf])
                    peer_slabs.append(ps)
                    peer_flags.append(pf)
            cid = _NEXT_CHAN_ID
            _NEXT_CHAN_ID += 1
            ext.init_twotier_channel(cid, rank, max_chunk_bytes, peer_slabs, peer_flags)
            cids.append(cid)
        dist.barrier(group=cpu_group)
    except Exception as exc:
        logger.warning_once("DSV4.1 EP Ring-CG CE-DMA init failed: %s", exc)
        _RING_CG_CHANNELS[key] = None
        return None

    ch = CeRingCgChannel(
        ext=ext,
        ag_chan_id=cids[0],
        rs_chan_id=cids[1],
        rank=rank,
        max_chunk_bytes=max_chunk_bytes,
        device=device,
        ptrs=tuple(all_ptrs),
    )
    _RING_CG_CHANNELS[key] = ch
    logger.info_once(
        "DSV4.1 EP=6 CUDA-Graph-safe Ring CE-DMA enabled (max_rows=%d, slab=%.1f MiB x2/rank).",
        max_rows_per_rank,
        slab_bytes / (1024 * 1024),
    )
    return ch

