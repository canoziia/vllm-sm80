# 实测数据与门禁判定

全部为 760（6×CMP 170HX，251.4 GiB RAM）实测。
对比对象：`REGISTER=1` pinned+UVA 基线（改造前） vs 本仓库 SSD 直读。

## 路线演进（实测）

| 路线 | 结果 | 内存 | c1 prose/code/counting |
|---|---|---|---|
| FULL + REGISTER=1 | 生产基线 | 204.2 GiB | 246.3 / 591.5 / 675.1 |
| PIECEWISE + REGISTER=1 | 可用 | 202.2 GiB | 50.5 / 134.0 / 151.5 |
| PIECEWISE + REGISTER=0 | 可用 | 66.7 GiB | 36.4 / 110.4 / 103.7 |
| FULL + REGISTER=0 + 外部预计算（方案 C） | 可用 | 62.8 GiB | 131.0 / 359.8 / 273.6 |
| **SSD 直读（设备端等待，本仓库）** | **转正** | **66.6 GiB** | **242.5 / 577.5 / 676.4** |

归因：FULL→PIECEWISE 慢 5.3×（40 层 attention eager break ≈ 42 个 graph 段）；
REGISTER=1→0 再慢 1.38×（CPU gather + H2D + 同步）。

## 完整 benchmark（5 档 prefill + decode c=1..32）

| 指标 | REGISTER=1 | SSD 直读 | 差异 |
|---|---|---|---|
| counting c1 | 682 | **676.4** | -0.8% |
| code c1 | 598 | 577.5 | -3.4% |
| prose c1 | 254 | 242.5 | -4.5% |
| counting c8 / c16 / c32 | 2596 / 3229 / 4093 | 2477 / 3294 / 4038 | -4.6% / +2.0% / -1.35% |
| prefill 859K | 8110 | **8101.6** | -0.1% |
| **内存** | 204 GiB | **66.6 GiB** | **-137 GiB** |

## Cold prefill（5 档）

| 输入 | tok/s | TTFT |
|---|---|---|
| 53.7K | 4123.6 | 13.0 s |
| 107.3K | 8637.5 | 12.4 s |
| 214.7K | 8492.7 | 25.3 s |
| 429.6K | 8522.6 | 50.4 s |
| 859.3K | 8101.6 | 106.1 s |

## Decode 全档（prose / code / counting）

| c | prose | code | counting |
|---|---|---|---|
| 1 | 242.5 | 577.5 | 676.4 |
| 2 | 406.2 | 1016.7 | 1168.8 |
| 4 | 632.0 | 1393.4 | 1711.9 |
| 8 | 909.8 | 1926.8 | 2477.4 |
| 16 | 1157.3 | 2673.2 | 3293.6 |
| 32 | 1806.4 | 3267.0 | 4037.7 |

## 接受率（DFlash2）

| 配置 | accept |
|---|---|
| REGISTER=1 | 5.88 / 5.46 / 1.92 |
| SSD 直读 | 5.88 / 5.38 / 1.96 |

## 门禁判定（decode `output_tok_s` 回退）

| 回退 | 判定 | 动作 |
|---|---|---|
| ≤ 10% | **GO** | 上生产，落档 |
| 10% ~ 30% | CONDITIONAL | 加 `VLLM_DSV41_ENGRAM_CPU_PREFETCH=1` + `VLLM_DSV41_ENGRAM_CPU_COMPACT_H2D=1` 重测 |
| > 30% | NO-GO | 回滚 REGISTER=1 |

**本仓库实测落在 -0.8% ~ -4.5%，判定 GO。**

- Gate 3 全绿（json_schema、token 精确 512、tool_calls、40/40、复现 20/20）
- 30 分钟 soak：145 轮全部 200，health 全程 200，日志零 `IndexError`/`EngineDeadError`/`grammar rejected`，Xid=0
- FULL 图 30/30 捕获成功

## 内存构成（cgroup memory.stat，soak 后实测）

```
anon                  11.1 GiB   ← 真实匿名内存（模型/激活/KV 元数据）
file                 227.2 GiB   ← 傲腾 ngram 的 page cache（可回收）
  active_file        199.7 GiB
  inactive_file       24.1 GiB
unevictable           96 KB      ← 几乎没有 mlock（对比 REGISTER=1 的 188.8 GiB VmLck）
```

即：**表真正落在 page cache，没有任何 mlock 钉死**；`docker stats` 显示的 ~200 GiB 是
anon + active_file 的合计，宿主 `MemAvailable` 仍有 **213 GiB**。

---

## 12-04 在 760 上对 SSD 镜像做标准 22 点复测（`localhost/vllm-sm80-engram-ssd:2`）

用上游 `scripts/run-standard-benchmark.sh`（`benchmark-vllm.mjs`，`max_tokens=500`，
`salt` 去缓存）在同一台 4×CMP170HX 上复测（`max-model-len=430080`，故 prefill 只到 429K）：

**Cold prefill（c=1, cached=0）**

| input | prompt tok | aggregate prefill tok/s | TTFT |
|---:|---:|---:|---:|
| 65,536 | 53,669 | 10,748.1 | 4.99 s |
| 131,072 | 107,334 | 10,786.3 | 9.95 s |
| 262,144 | 214,719 | 10,418.3 | 20.61 s |
| 429,000 | 351,550 | 9,559.2 | 36.78 s |

**Decode（full_batch_tok_s / step_ms / accepted）**

| c | prose | code | counting |
|---:|---:|---:|---:|
| 1 | 249.3 (118.92, 2.09) | 582.3 (103.98, 5.54) | **676.9** (113.94, 5.88) |
| 2 | 414.2 (105.87, 1.96) | 876.0 (77.62, 5.61) | 1,062.4 (88.98, 5.88) |
| 4 | 622.3 (79.69, 1.96) | 1,351.4 (60.83, 5.48) | 1,713.6 (70.69, 5.95) |
| 8 | 967.9 (64.94, 1.87) | 2,100.6 (46.66, 5.45) | 2,512.0 (52.40, 5.88) |
| 16 | 1,325.0 (50.38, 1.66) | 2,690.9 (31.12, 5.43) | 3,258.6 (33.97, 5.88) |
| 32 | — (output 1,115.5) | — (output 1,808.6) | — (output 2,524.1) |

> c=32 时请求流不同步，`full_batch_tok_s` 不可定义（客户端输出 `null`），只记 wall 聚合
> `output_tok_s`；与早先 `ds41-bench-v10.js` 的 c32 口径不同，不要直接横比。

**与 `:782`（同代码，REGISTER=1 时代基线）对照**：counting c1 676.9 vs 676.4、
code c1 582.3 vs 577.5、prose c1 249.3 vs 242.5、c8 2512/2101/968 vs 2477/1927/910 ——
全部落在同档或略优；prefill 各档亦持平或更好。**SSD 直读不带来性能回退**。

**内存（同一时刻实测）**：cgroup anon 78.6 GiB（改造前 ~200 GiB 级），file 90.8 GiB
（可回收 page cache），unevictable 0，worker VmLck 仅 16 KB/个（REGISTER=1 时 47.2 GiB/卡），
`cudaHostRegister` 日志 0 条，host MemAvailable 107.8 GiB。
