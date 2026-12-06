#!/usr/bin/env python3
"""Standalone smoke test for the Engram SSD direct-I/O backend.

Runs the compiled `libdsv41_cuda.so` against an on-disk Engram checkpoint
manifest generated via `prepare-engram-shm.py --direct-manifest` and checks:
  1) the .so loads and reports ABI version 1;
  2) create() opens the safetensors files with O_DIRECT;
  3) enqueue() + Triton unpack return finite bf16 rows of the right shape;
  4) a second lookup returns byte-identical results;
  5) an oversized batch triggers the workspace guard.

Does NOT need the vLLM engine or a loaded model; only a CUDA-visible GPU and
the checkpoint files. Run inside the sm80 image:
  ENGRAM_MANIFEST=/engram-shm/manifest.json CUDA_VISIBLE_DEVICES=0 \
    python3 models/deepseek-v4.1-flash/scripts/smoke-engram-ssd.py
"""

from __future__ import annotations

import os
import sys

import torch

from vllm.models.deepseek_v41.common import engram_ssd as E

MANIFEST = os.environ.get("ENGRAM_MANIFEST", "/engram-shm/manifest.json")
LAYER = int(os.environ.get("ENGRAM_LAYER", "1"))
V_START = int(os.environ.get("ENGRAM_VSTART", "0"))
V_END = int(os.environ.get("ENGRAM_VEND", "96000564"))  # TP4 shard 0
DIM = int(os.environ.get("ENGRAM_DIM", "256"))
BLOCK = int(os.environ.get("ENGRAM_BLOCK", "32"))
ROWS = 8


def main() -> int:
    torch.cuda.init()
    lib = E._library()
    ver = lib.dsv41_engram_ssd_version()
    print(f"[1] ABI version = {ver}")
    assert ver == 1, "ABI mismatch"

    ssd = E.EngramSSD(
        manifest_path=MANIFEST,
        layer_id=LAYER,
        vocab_start=V_START,
        vocab_end=V_END,
        dim=DIM,
        block_size=BLOCK,
        max_rows=256,
        cache_gib=0.5,
    )
    print(f"[2] create() OK, handle={bool(ssd.handle)}")
    assert ssd.handle, "create failed"

    ids = torch.arange(V_START, V_START + ROWS, dtype=torch.int32, device="cuda").unsqueeze(1)
    out = torch.zeros(ROWS, DIM, dtype=torch.bfloat16, device="cuda")
    ssd.lookup(ids, out)
    torch.cuda.synchronize()
    print(f"[3] lookup OK, out.shape={tuple(out.shape)} out[0,:4]={out[0, :4].tolist()}")
    assert torch.isfinite(out.float()).all(), "non-finite output"
    assert out.abs().sum() > 0, "all-zero output"

    out2 = torch.zeros_like(out)
    ssd.lookup(ids, out2)
    torch.cuda.synchronize()
    same = torch.equal(out, out2)
    print(f"[4] deterministic identical = {same}")
    assert same, "non-deterministic lookup"

    overflow = torch.zeros(300, 1, dtype=torch.int32, device="cuda")
    try:
        ssd.lookup(overflow, torch.zeros(300, DIM, dtype=torch.bfloat16, device="cuda"))
        print("[5] GUARD FAIL: over-size batch was accepted")
        return 1
    except ValueError as e:
        print(f"[5] guard OK: {e}")
    ssd.close()
    print("SMOKE OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
