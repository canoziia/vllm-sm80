# SPDX-License-Identifier: Apache-2.0
"""Bounded direct-I/O Engram lookup (O_DIRECT + Linux AIO) on top of
libdsv41_cuda.so, with the host-side decode kept off the critical path.

Rows live in the checkpoint safetensors on disk (the Engram table is never
materialised into host RAM); ``EngramSSD.lookup`` reads just the requested rows
through the C++ ``libdsv41_cuda.so`` (O_DIRECT + ``io_submit`` batching) and
decodes them into the BF16 staging buffer the decoder consumes.

The original ``buliaoyin/vllm-backport`` implementation issues its reads from a
``cudaLaunchHostFunc`` callback, which cannot run inside a CUDA stream capture,
so it must be paired with a breakable (PIECEWISE) decode graph. This module keeps
the whole lookup on the caller's stream *outside* any graph replay: the host only
enqueues the AIO (returns immediately) and the compute stream waits on a CUDA
event, so it composes with both PIECEWISE and FULL decode graphs.

Enable with ``VLLM_DSV41_ENGRAM_STORAGE=ssd``. The manifest
(``<shm_dir>/manifest.json``) points each layer's shard at the checkpoint file
and byte offsets, so no SHM materialisation is needed.
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path

import torch
import triton
import triton.language as tl

_LIB = None


def _library():
    global _LIB
    if _LIB is None:
        default = str(Path(__file__).parent / "libdsv41_cuda.so")
        path = os.environ.get("VLLM_DSV41_ENGRAM_SSD_LIB", default)
        lib = ctypes.CDLL(path)
        ptr, i32, u64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64
        sigs = {
            "version": ([], i32),
            "create": (
                [ctypes.c_char_p, u64, ctypes.c_char_p, u64]
                + [i32] * 5
                + [u64]
                + [ptr] * 3,
                ptr,
            ),
            "error": ([ptr], ctypes.c_char_p),
            "task": ([ptr, i32], ptr),
            "enqueue": ([ptr, ptr], i32),
            "stats": ([ptr, ptr], None),
            "clear_cache": ([ptr], None),
            "destroy": ([ptr, ptr, i32], None),
        }
        for name, (args, result) in sigs.items():
            fn = getattr(lib, f"dsv41_engram_ssd_{name}")
            fn.argtypes, fn.restype = args, result
        if lib.dsv41_engram_ssd_version() != 1:
            raise RuntimeError("Rebuild libdsv41_cuda.so (unexpected ABI version)")
        _LIB = lib
    return _LIB


@triton.jit
def _unpack_rows(
    raw,
    status,
    output,
    rows,
    DIM: tl.constexpr,
    QUANT_BLOCK: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    # An I/O failure must terminate inference, including during graph replay.
    tl.device_assert(tl.load(status) == 0, "Engram SSD I/O failed")
    row = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    col = tl.arange(0, DIM)
    stride: tl.constexpr = DIM + DIM // QUANT_BLOCK
    mask = row[:, None] < rows
    w = tl.load(raw + row[:, None] * stride + col[None, :], mask=mask, other=0)
    # e4m3fn -> f32 (explicit decode; no fork-specific helper needed).
    u = w.to(tl.int32)
    sign = (u >> 7) & 1
    exp = (u >> 3) & 0xF
    mant = (u & 0x7).to(tl.float32)
    val = tl.where(
        exp == 0,
        mant * (2.0**-9),
        (1.0 + mant * 0.125) * tl.exp2((exp - 7).to(tl.float32)),
    )
    val = tl.where(sign == 1, -val, val)
    val = tl.where((exp == 15) & (u & 0x7 == 7), 0.0, val)
    s = tl.load(
        raw + row[:, None] * stride + DIM + col[None, :] // QUANT_BLOCK,
        mask=mask,
        other=0,
    )
    sf = (s.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    tl.store(
        output + row[:, None] * DIM + col[None, :],
        (val * sf).to(tl.bfloat16),
        mask=mask,
    )


class EngramSSD:
    """One direct-I/O stream + fixed workspaces per local Engram table."""

    def __init__(
        self,
        manifest_path: str,
        layer_id: int,
        vocab_start: int,
        vocab_end: int,
        dim: int,
        block_size: int,
        max_rows: int,
        cache_gib: float = 0.0,
    ) -> None:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        lmeta = manifest["layers"][str(layer_id)]
        if int(lmeta["dim"]) != dim or int(lmeta["block_size"]) != block_size:
            raise ValueError("Engram SSD manifest geometry mismatch")
        if bool(lmeta.get("packed_fp4", False)):
            raise NotImplementedError(
                "Engram SSD direct-I/O does not support packed_fp4 manifests"
            )
        shard = None
        for s in lmeta["shards"]:
            if int(s["vocab_start"]) == vocab_start and int(s["vocab_end"]) == vocab_end:
                shard = s
                break
        if shard is None:
            raise ValueError(
                f"Engram SSD needs one shard covering vocab [{vocab_start}, {vocab_end})"
            )
        self.dim, self.block_size = dim, block_size
        self.scale_dim = dim // block_size
        self.ref = vocab_start
        self.max_rows = max_rows
        self.cache_bytes = int(cache_gib * (1 << 30))
        self.ids = torch.empty(max_rows, dtype=torch.int32, device="cpu", pin_memory=True)
        self.raw = torch.empty(
            max_rows, dim + self.scale_dim, dtype=torch.uint8, device="cpu", pin_memory=True
        )
        self.status = torch.zeros(1, dtype=torch.int32, device="cpu", pin_memory=True)
        self.device_raw = torch.empty_like(self.raw, device="cuda")
        self.device_status = torch.empty_like(self.status, device="cuda")
        self.stream = torch.cuda.Stream()
        self.ready = torch.cuda.Event()
        self.handle = _library().dsv41_engram_ssd_create(
            os.fsencode(shard["weight_file"]),
            int(shard["weight_byte_offset"]),
            os.fsencode(shard["scale_file"]),
            int(shard["scale_byte_offset"]),
            dim,
            self.scale_dim,
            max_rows,
            vocab_start,
            vocab_end,
            self.cache_bytes,
            self.ids.data_ptr(),
            self.raw.data_ptr(),
            self.status.data_ptr(),
        )
        if not self.handle:
            raise RuntimeError(_library().dsv41_engram_ssd_error(None).decode())
        self._tasks: dict[int, ctypes.c_void_p] = {}

    def lookup(self, indices: torch.Tensor, output: torch.Tensor) -> None:
        rows = indices.numel()
        if not rows:
            return
        if rows > self.max_rows or indices.dtype != torch.int32:
            raise ValueError("Engram SSD row ids exceed workspace or are not int32")
        if output.dtype != torch.bfloat16 or not output.is_contiguous():
            raise ValueError(
                f"Engram SSD expects contiguous bfloat16 output, got "
                f"dtype={output.dtype} contiguous={output.is_contiguous()}"
            )
        lib = _library()
        task = self._tasks.get(rows)
        if task is None:
            task = lib.dsv41_engram_ssd_task(self.handle, rows)
            if not task:
                raise RuntimeError("Cannot create Engram SSD host task")
            self._tasks[rows] = task
        main = torch.cuda.current_stream()
        self.stream.wait_stream(main)
        with torch.cuda.stream(self.stream):
            self.ids[:rows].copy_(indices.reshape(-1), non_blocking=True)
            rc = lib.dsv41_engram_ssd_enqueue(task, self.stream.cuda_stream)
            if rc:
                raise RuntimeError(f"Cannot enqueue Engram SSD read: CUDA {rc}")
            self.device_raw[:rows].copy_(self.raw[:rows], non_blocking=True)
            self.device_status.copy_(self.status, non_blocking=True)
            _unpack_rows[(triton.cdiv(rows, 16),)](
                self.device_raw,
                self.device_status,
                output,
                rows,
                DIM=self.dim,
                QUANT_BLOCK=self.block_size,
                BLOCK_R=16,
            )
            self.ready.record(self.stream)
        # GPU-side wait only: the host never blocks on the I/O.
        main.wait_event(self.ready)

    def check_error(self) -> None:
        err = _library().dsv41_engram_ssd_error(self.handle)
        if err:
            raise RuntimeError(err.decode())

    def close(self) -> None:
        if self.handle:
            tasks = (ctypes.c_void_p * len(self._tasks))(*self._tasks.values())
            _library().dsv41_engram_ssd_destroy(self.handle, tasks, len(tasks))
            self.handle = None
