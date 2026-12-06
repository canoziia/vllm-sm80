# 设计：为何把 Engram lookup 放在 graph 之外

## 背景问题

DeepSeek-V4.1-Flash 的 Engram（ngram）embedding 表共 **188.8 GiB**（2 层 × 4 卡 × 23.61 GiB）。
改造前用 `VLLM_DSV41_ENGRAM_SHM_REGISTER=1` 走 `cudaHostRegister(cudaHostRegisterMapped)`，
nvidia driver 对可写注册强制 COW，把页从 file-backed 变成 **anon + mlock**：

```
REGISTER=1
 → engram.py::_allocate_from_shm_dir() → want_cuda_reg=True
 → mmap(MAP_PRIVATE|PROT_READ|PROT_WRITE) → cudaHostRegister
 → 源码注释: "GUP for a writable registration force-breaks COW,
              so the window becomes private anonymous pages"
 → mlock → VmLck 47.2 GiB/卡 → 永不可回收
```

结果：全机 188.8 GiB 死占，available 只剩 12 GiB（已有 full stall）。
**drop_caches 实测只释放 0.5 GiB**——反证页被 mlock 钉死，回收不了。

## 数据本来就在傲腾盘上

`/models` = 宿主 `/mnt/nvme-model` = **Intel Optane `SSDPE21K750GAL`（傲腾）**。
manifest 的 `source: checkpoint-direct` 直指 safetensors 字节偏移，**零物化**——表数据本来就在盘上。
问题不在于「数据要搬去盘」，而在于「别把它强塞进 RAM」。

## 核心洞察：FULL 图 raplay 不执行 Python

vLLM 的 FULL cudagraph 在 **raplay 时只跑 CUDA 推荐，不执行任何 Python**。
所以 Engram 的 host gather **不能放在 graph 内**：

- 原作者路线：`enqueue` 用 `cudaLaunchHostFunc(stream, run_task, task)`。
  该 API **不能在 stream capture 中使用** → 只能把 lookup 放在 **breakable cudagraph 的 eager 段**
  → 必须 **PIECEWISE**，牺牲性能（attention eager break ≈ 42 段，慢 5.3×）。
- 本仓库路线：把整个 lookup 放在 **graph 之外**（沿用方案 C 的外部预计算时机）
  → **保住 FULL decode graph**，性能不塌陷。

## 数据流（本仓库）

```
graph 外（当前 stream，每步执行）：
  hash(GPU) → ids.copy_(idx, non_blocking) → cudaLaunchHostFunc(发起 AIO，立即返回)
                                            ↓ 独立 stream 上 io_submit + 轮询完成
                                            → pinned raw 填好 → H2D → Triton unpack 写 staged_rows
                                            → ready.record → 主 stream wait_event

graph 内（FULL_DECODE_ONLY，30/30 捕获成功）：
  只读 staged_rows（不做任何 host 调用）
```

主线程全程不阻塞（D2H `non_blocking`、host 回调异步、主 stream 只 `wait_event`），
**完整表不进内存**（每层每卡仅占 pinned staging ≈ 5 MB + 可配 CPU RAM 4-way 行缓存 `VLLM_DSV41_ENGRAM_SSD_CACHE_GIB`，默认 `8 GiB/层/卡`，即 TP4 下 `2 × 4 × 8 = 64 GiB` 宿主内存）。

## 为何 SSD 直读能省 137 GiB

| | REGISTER=1（改造前） | SSD 直读（本仓库） |
|---|---|---|
| 表驻留形态 | cudaHostRegister → anon + mlock | 从 safetensors 直读，**零全表常驻** |
| 常驻 RAM | **188.8 GiB mlock 死占** | 按需可配的 CPU 4-way 行缓存（`2 × TP × cache_gib`）+ ~5 MB staging/层 |
| 冷数据位置 | 无（全在 RAM） | **傲腾/高速 NVMe 盘** |
| GPU 读表 | UVA 原生查表（零拷贝） | CPU 读盘 → pinned staging → async H2D → Triton dequant |
| 实测 DS cgroup | 204.2 GiB | **66.6–78.6 GiB（省 ~137 GiB）** |

## 与上游相同路径的 C++ 后端

`csrc/engram_ssd.cpp` 是 **原作者的 C++ 直读后端**（O_DIRECT + Linux AIO + CUDA runtime，
无第三方库）。它实现：

- `dsv41_engram_ssd_create`：open(O_DIRECT) 源文件、预分配 workspaces、建 AIO context
- `dsv41_engram_ssd_enqueue`：发起一次 `io_submit`（不阻塞）
- `dsv41_engram_ssd_task`：每个 rows 值的 host callback task
- `dsv41_engram_ssd_error/stats/clear_cache/destroy`

Triton 侧 `engram_ssd.py::_unpack_rows` 负责把读回的 e4m3fn raw 解码成 bfloat16，
写入 `staged_rows`，供 FULL 图读取。
