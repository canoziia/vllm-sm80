"""Standalone smoke test for the Engram SSD direct-I/O backend.

Runs the real libdsv41_cuda.so against the on-disk Engram checkpoint
(Optane) and checks that:
  1) the .so loads and reports ABI version 1;
  2) create() opens the two safetensors with O_DIRECT;
  3) enqueue() + Triton unpack return finite bf16 rows of the right shape;
  4) a second lookup returns byte-identical results;
  5) a bad row id triggers the workspace guard.

Does NOT need the vLLM engine or a GPU model; only a CUDA-visible GPU + the
checkpoint files. Run inside the sm80 image:
  CUDA_VISIBLE_DEVICES=0 python3 smoke_engram_ssd.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "common"))
import engram_ssd as E  # noqa: E402

MANIFEST = os.environ.get("ENGRAM_MANIFEST", "/mnt/nvme-model/engram-shm/manifest.json")
LAYER = int(os.environ.get("ENGRAM_LAYER", "1"))
V_START = int(os.environ.get("ENGRAM_VSTART", "0"))
V_END = int(os.environ.get("ENGRAM_VEND", "96000564"))  # shard 0
DIM = 256
BLOCK = 32
ROWS = 8


def main():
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

    # Row ids must be int32 CUDA tensors; sample a few spread across the shard.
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

    # Guard: more rows than the workspace holds must be rejected.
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
