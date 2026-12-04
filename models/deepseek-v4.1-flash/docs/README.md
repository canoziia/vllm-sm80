# Engram SSD direct-I/O (DeepSeek-V4.1-Flash)

Reads the Engram (n-gram) embedding table **directly from the checkpoint
safetensors on disk** (`O_DIRECT` + Linux AIO) instead of materialising it into
host RAM, cutting the DeepSeek-V4.1-Flash host footprint by ~137 GiB
(e.g. 204 GiB → 66.6 GiB on a 4× SM80 node) at ~-1..-5% single-stream decode
and unchanged prefill.

## Why this works without slowing decode

The Engram host gather cannot run inside a FULL CUDA graph replay (replays run no
Python). Backports that issue the read from a `cudaLaunchHostFunc` callback cannot
use it inside a stream capture at all, so they must run a breakable (PIECEWISE)
graph. This implementation keeps the lookup **outside** any graph: the host only
enqueues the AIO (`io_submit`, returns immediately) on a side stream, and the
compute stream waits on a CUDA event. That composes with the existing decode graph
(both PIECEWISE and FULL) and keeps the total table off the host heap.

## Pieces

| Component | Location |
|---|---|
| C++ direct-I/O backend (`libdsv41_cuda.so`) | `native/dsv41_engram_ssd/engram_ssd.cpp` |
| Python wrapper (`EngramSSD`) | `vllm/models/deepseek_v41/common/engram_ssd.py` (on the `vllm` branch) |
| Engram integration (SSD branch) | `vllm/models/deepseek_v41/common/engram.py` (on the `vllm` branch) |
| Build | `native/dsv41_engram_ssd/build.sh` (wired in by `scripts/build-deepseek-v41-image.sh`) |

## Enable

Set the env in `deploy-env.example.yml`:
`VLLM_DSV41_ENGRAM_STORAGE=ssd`, `VLLM_DSV41_ENGRAM_SHM_REGISTER=0`,
`VLLM_DSV41_ENGRAM_SSD_CACHE_GIB=8`, plus a `manifest.json` (see
`manifest.example.json`) and the checkpoint mounted read-only.

Rollback = unset these env vars / set `STORAGE` back to the default and restart
the engine; no rebuild required.

## Status

Development preview. Measured on 4× CMP 170HX (SM80, 80 GB, PMEM-class Optane
disk) at `:782`: decode c1 counting 676.4 / code 577.5 / prose 242.5 tok/s,
prefill 859K 8101.6 tok/s, host 66.6 GiB. See
`engram-ssd-benchmark.md` for the full c1..c32 and prefill tables.

## Known limits

- DeepSeek-V4.1-Flash Engram path only.
- Direct I/O needs a filesystem that honours `O_DIRECT`; a fast (PMEM/NVMe) disk
  keeps decode near full-pinned performance, a slow disk will bottleneck the gather.
- Requires the `libdsv41_cuda.so` built from `native/dsv41_engram_ssd/`.

## Docs

- `engram-ssd-design.md` — why the lookup is outside the graph, data flow, memory account (Chinese)
- `engram-ssd-integration.md` — file placement, env list, patch application (Chinese)
- `engram-ssd-pitfalls.md` — pinned device, head slice, capture caveats (Chinese)
- `engram-ssd-benchmark.md` — measured c1..c32 / prefill / soak (Chinese)
