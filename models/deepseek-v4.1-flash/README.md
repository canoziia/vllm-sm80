# DeepSeek-V4.1-Flash on SM80 GPUs

Ready-to-run Podman Compose deployments and prebuilt GHCR images for
`deepseek-ai/DeepSeek-V4.1-Flash-1017` on NVIDIA SM80 GPUs (A100 / CMP 170HX),
using unmodified official weights.

- **Unified vLLM SM80 image**: `ghcr.io/canoziia/vllm-sm80:latest` *(auto-detects topology and NVLink/PCIe via `VLLM_DSV41_OPT_PROFILE=auto`; non-DeepSeek models run untouched upstream vLLM)*
- **Shared LMCache Server**: `ghcr.io/canoziia/vllm-sm80/lmcache-server:latest`
- **PD Disaggregation Router**: `ghcr.io/canoziia/vllm-sm80/vllm-router:latest`

---

## Deployment Modes

Choose the Compose file matching your GPU count and workload:

| Mode & Compose File | GPUs | KV Capacity | Best For |
|---|---|---|---|
| **6× 80G `2P+4D` PD + Host KV Offload** ([`compose.pd.yml`](compose.pd.yml)) | `6× 80G` (`2P` Prefill + `4D` Decode) | **`12.26M – 15.92M`** tokens | **Recommended for production**: massive KV capacity, `c=1..64` concurrency, zero decode jitter during long prefill. |
| **4× 80G Pure TP4** ([`compose.yml`](compose.yml)) | `4× 80G` (`TP=4, EP=1`) | **`2.01M`** GPU tokens + LMCache L1/L2 | Best 4-GPU single-node setup: lowest latency (`278–719 tok/s` `c=1`) and up to `12.9K tok/s` `1M` prefill. *(Legacy `TEP4` supported via `--enable-expert-parallel`.)* |
| **6× 80G High-Concurrency `DP3×EP6`** ([`compose.dp3-ep6.yml`](compose.dp3-ep6.yml)) | `6× 80G` (`TP=2 × DP=3 × EP=6`) | `~48M` GPU tokens (`16 GB/GPU`) | High aggregate batch throughput up to `c=192` (`5.0–5.3K tok/s` `prose`, `22.2K tok/s` `64K c=3` prefill). |
| **8× 80G `2P+6D` PD** ([`compose.pd-2p6d.yml`](compose.pd-2p6d.yml)) | `8× 80G` (`2P` Prefill + `6D` `DP3×EP6`) | `~26.1M` GPU tokens (`6D`) | 8-GPU PD split combining isolated `2P` prefill with `6D` high-concurrency decode. |
| **6× CMP 170HX `PP6`** ([`compose.pp6.yml`](compose.pp6.yml)) | `6× CMP 170HX` (`PP=6`) | LMCache KV + CPU Engram | Low-VRAM pipeline-parallel deployment (`7,7,7,7,7,5`). |

---

## Quickstart

> **Podman Compose note**: `podman-compose` v1.3.0 ignores `ipc: host` in YAML
> unless `--in-pod=0 --podman-run-args="--ipc=host"` is passed explicitly.

### 1. 6× 80G `2P+4D` PD Disaggregation + Host KV Offload (Recommended)

Multi-container modes (`compose.pd.yml`, `compose.dp3-ep6.yml`,
`compose.pd-2p6d.yml`) share one pre-packed Engram table in `/mnt/engram-shm`
(`188.83 GiB`, one-time host prep):

```bash
# One-time host Engram tmpfs setup
sudo mkdir -p /mnt/engram-shm
sudo mount -t tmpfs -o size=195G,mpol=interleave tmpfs /mnt/engram-shm
python3 models/deepseek-v4.1-flash/scripts/prepare-engram-shm.py \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1017 \
  --out-dir /mnt/engram-shm

# Configure & launch 2P+4D (router listens on :8000)
cd models/deepseek-v4.1-flash
cp .env.pd.example .env.pd && chmod 600 .env.pd
# Edit VLLM_API_KEY, MODEL_ROOT, and GPU indices in .env.pd
podman-compose --in-pod=0 --podman-run-args="--ipc=host" --env-file .env.pd -f compose.pd.yml up -d
```

### 2. 4× 80G Pure TP4 (Single-Node 4-GPU)

```bash
cd models/deepseek-v4.1-flash
cp .env.example .env && chmod 600 .env
# Edit VLLM_API_KEY, MODEL_ROOT, cache/LMCache paths, and DSV41_GPU_0..3 in .env
podman-compose --in-pod=0 --podman-run-args="--ipc=host" up -d
```

### 3. Other Modes (`DP3×EP6`, `2P+6D`, `PP6`)

```bash
# 6x 80G DP3xEP6 (requires /mnt/engram-shm prep above)
cp .env.dp3-ep6.example .env.dp3-ep6 && chmod 600 .env.dp3-ep6
podman-compose --in-pod=0 --podman-run-args="--ipc=host" --env-file .env.dp3-ep6 -f compose.dp3-ep6.yml up -d

# 8x 80G 2P+6D PD (requires /mnt/engram-shm prep above)
cp .env.pd-2p6d.example .env.pd-2p6d && chmod 600 .env.pd-2p6d
podman-compose --in-pod=0 --podman-run-args="--ipc=host" --env-file .env.pd-2p6d -f compose.pd-2p6d.yml up -d

# 6x CMP 170HX PP6
cp .env.pp6.example .env && chmod 600 .env
podman-compose --in-pod=0 --podman-run-args="--ipc=host" -f compose.pp6.yml up -d
```

### Local Validation & Build (Optional)

```bash
# Offline test & syntax gate (no container build)
VALIDATE_ONLY=1 bash scripts/build-deepseek-v41-image.sh

# Build unified SM80 vLLM image locally from the `vllm` branch + native extensions
CONTAINER_ENGINE=podman OUTPUT_IMAGE=localhost/vllm-sm80:latest bash scripts/build-deepseek-v41-image.sh
```

Never commit `.env*` (other than `.example`), API keys, model weights, or host-specific paths/UUIDs.

---

## Benchmarks by Deployment Mode

All numbers measured on SM80 80G PCIe Gen4 GPUs with unmodified official
weights via `scripts/benchmark-vllm.mjs` (`max_tokens=500`, `cached_tokens=0`
on cold prefill, `exact_token_ids=true`).

### 1. 6× 80G `2P+4D` PD + Host KV Offload (`compose.pd.yml`, `12.26M–15.92M` KV, 180 W)

- **Cold Prefill (`2P` via Router `:8000`)**: `32K` **`8,799 tok/s`** · `64K` **`8,147 tok/s`** · `128K` **`7,758 tok/s`** *(zero decode jitter during concurrent 90K prefill)*
- **54K Long-Context Decode (`temp=0.7`)**: `c=1` **`192.3/req`** (`9.36 ms`) · `c=8` **`82.0/req`** (`20.8 ms`) · `c=12` **`66.4/req`** (`24.8 ms`) · `c=16` **`54.9/req`** (`28.0 ms`) · `c=18` **`49.9/req`** (`30.8 ms`)
- **Live Multi-Agent Load (`Running=16–18 @ ~55K` avg ctx)**: **`982 – 1,043 tok/s`** (`58–62 tok/s/req`, `0` OOM)

| Concurrency `c` | `1` | `8` | `16` | `32` | `48` | `64` |
|---|---:|---:|---:|---:|---:|---:|
| **`prose` (`tok/s`)** | **258.9** | **922.3** | **1,291.6** | **1,805.9** | **2,176.6** | **2,425.3** |
| **`code` (`tok/s`)** | **577.9** | **1,934.9** | **2,280.0** | **2,407.9** | — | — |

### 2. 4× 80G Pure TP4 (`compose.yml`, Pure GPU KV & Optional `~10M` Host KV Offload)

#### 2a. Pure GPU KV (`2.01M` GPU KV, `180 W / 250 W`)

- **Cold Prefill (`c=1`, 180 W / 250 W)**: `64K` **`11.3K / 12.9K`** · `128K` **`11.9K / 12.8K`** · `512K` **`10.3K / 11.6K`** · `1M` **`8.9K / 9.8K tok/s`**

| Concurrency `c` | `prose` (`180 W / 250 W`) | `code` (`180 W / 250 W`) | `counting` (`180 W / 250 W`) |
|---:|---:|---:|---:|
| **1** | **250.2 / 278.3** | **577.5 / 621.9** | **670.7 / 718.5** |
| **8** | **1,037.4 / 1,098.7** | **1,884.8 / 2,141.1** | **2,540.5 / 2,767.0** |
| **16** | **1,319.3 / 1,460.6** | **2,604.4 / 2,858.0** | **3,202.8 / 3,572.1** |
| **32** | **1,740.8 / 1,979.7** | **3,317.9 / 3,624.4** | **3,918.5 / 4,310.0** |

#### 2b. Unified 4× 80G TP4 + Sparse Host KV Offload (`~10M` Active KV, `180 W`)

- **Cold Prefill (180 W)**: `64K c=1` **`9,350 tok/s`** · `64K c=16` **`9,603 tok/s`** · `128K c=1` **`9,261 tok/s`** · `1M c=1` **`7,020 tok/s`** (Needle PASS, `0` OOM)

| Concurrency `c` | `1` | `8` | `16` | `32` | `48` | `64` |
|---|---:|---:|---:|---:|---:|---:|
| **`prose` (`tok/s`)** | **253.8** | **943.6** | **1,355.3** | **1,823.1** | **2,142.3** | **2,438.7** |
| **`code` (`tok/s`)** | **554.6** | **1,993.1** | **2,833.2** | **3,524.3** | **3,706.5** | **4,011.2** |
| **`counting` (`tok/s`)** | **635.7** | **2,485.4** | **3,117.5** | **4,108.8** | **4,391.6** | **4,627.8** |

### 3. 6× 80G `DP3×EP6` (`compose.dp3-ep6.yml`, 180 W)

- **Cold Prefill**: `64K c=1` **`9,596 tok/s`** · `64K c=3` **`22,217 tok/s`** · `128K c=1` **`9,399 tok/s`**

| Total Concurrency `c` | `1` | `16` | `32` | `64` | `96` | `192` |
|---|---:|---:|---:|---:|---:|---:|
| **`prose` (`tok/s`)** | **206.0** | **1,562.0** | **2,236.6** | **3,217.9** | **4,083.5** | **5,328.0** |
| **`code` (`tok/s`)** | **433.6** | **3,305.5** | **4,423.5** | **6,212.3** | **7,145.8** | **7,406.9** |
| **`counting` (`tok/s`)** | **495.9** | **3,889.7** | **5,308.4** | **7,010.0** | **8,297.7** | **7,999.1** |

---

## Supported Serving & API Features

- **5× KV Capacity Expansion (Sparse Host KV Offload)**: enabled by default on `compose.pd.yml` (`VLLM_DSV41_HOST_KV_OFFLOAD=1`), expanding 4-GPU active KV capacity from `3.07M` to **`12.26M – 15.92M` tokens** (`~11 GiB` shared Host RAM, zero PCIe transfer for 81% of PD KV). Can also be enabled on 4× 80G Pure TP4 (`2.01M → 8.3M–10.7M`).
- **Optional Engram SSD Direct-I/O**: read the `188.8 GiB` Engram n-gram table directly from checkpoint safetensors via `O_DIRECT` + Linux AIO (`native/dsv41_engram_ssd/`, cutting ~`137 GiB` host RAM on fast NVMe/Optane while preserving `FULL_DECODE_ONLY` CUDA graphs). Enable with `VLLM_DSV41_ENGRAM_STORAGE=ssd` + `VLLM_DSV41_ENGRAM_SHM_REGISTER=0` + `prepare-engram-shm.py --direct-manifest` (see [`docs/README.md`](docs/README.md)).
- **Multimodal Vision**: full image understanding with automatic CPU Vision offload (`0 B` permanent VRAM) on `< 6` GPUs and HBM residency on `>= 6` GPUs.
- **Checkpoint `1017` Encoding**: reasoning effort `low`/`high`/`max` (`50`/`75`/`100`), tool namespaces (`ns::name`), and preserved reasoning across tool turns.
- **Top-Level Thinking Switch**: `"thinking": {"type": "enabled" | "disabled"}`.
- **Adaptive & Manual Speculative Width**: automatic per-request speculative depth by default; override per request with `"vllm_xargs": {"spec_k": 0..5}`.

---

## For Researchers & Developers

Detailed technical documentation of our benchmarks, SM80 kernels, KV expansion,
and adaptive speculative decoding algorithm lives in `docs/`:

- **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** — Full per-mode, per-`K` (`k=0..5`) hardware step curves, long-context `54K`/`64K` sweeps, PD anti-jitter & SJF stress tests, and MoE phase-locking analysis.
- **[`docs/HOST-KV-OFFLOAD.md`](docs/HOST-KV-OFFLOAD.md)** — Sparse Host KV Offload (`5×` KV capacity expansion): 4-source-layer NVFP4 offload (`720 B/tok`) to `1×` shared pinned `/dev/shm`, zero-edit GPU slab (`Resident Active Tail` + 2-Tier Hot-Buffer `4096/1024`), and zero-PCIe Host-SHM LMCache (`0013`) + MXFP4 Indexer K `128↔1024` repack.
- **[`docs/KERNELS-AND-RUNTIME.md`](docs/KERNELS-AND-RUNTIME.md)** — All 7 SM80 native CUDA/C++ extensions, PCIe/NVLink collectives, CUDA Graph / share-padded Metadata Graphs, optimisation profiles, and EPYC BIOS/PCIe tuning.
- **[`docs/ADAPTIVE-SPECULATIVE-DECODING.md`](docs/ADAPTIVE-SPECULATIVE-DECODING.md)** — Mathematical formulation of `Policy`, two-level `OnlineCostModel` (NNLS physical MoE surface + empirical-Bayes shrinkage), `CapturedGraphIndex` in-graph clamping, `K=0` dynamic bypass, and batch-level capping.
- **[`docs/README.md`](docs/README.md)** — Optional Engram SSD direct-I/O (`O_DIRECT` + Linux AIO) design, integration, pitfalls, and Optane benchmarks (`engram-ssd-*.md`).
