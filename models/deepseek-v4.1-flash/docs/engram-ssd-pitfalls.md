# 踩坑记录

## 1. pinned 分配必须显式 `device="cpu"`

vLLM 把默认 device 设为 `cuda`。在 `EngramSSD.__init__` 里
`torch.empty(..., pin_memory=True)` 若不显式 `device="cpu"` 会报：

```
Only dense CPU tensors can be pinned
```

（`:780` / `:781` 两轮都踩了这个坑）

## 2. `indices` 是全 TP heads（24 列），每 rank 只有 6 列

`EngramSSD.lookup` 收到的 `indices` 是 **全 24 列**（所有 TP heads），
但每 rank 只有 `part_n_hash_cols=6` 列。不切片会导致 `numel` 超 `max_rows`：

```
Engram SSD row ids exceed workspace
```

（`:781` c32 崩）正解：SSD 分支取 `indices[:, head_start : head_start + local_valid_heads]`。

## 3. `cudaLaunchHostFunc` 不能在 capture 中用

这正是「SSD 路线」与「原作者的 PIECEWISE」路线的分水岭：

- `cudaLaunchHostFunc(stream, run_task, task)` **不能在 stream capture 中使用**
- 原作者因此只能把 `lookup()` 放 breakable cudagraph 的 eager 段 → 必须 PIECEWISE
- 本仓库把 lookup 放 **graph 之外**（`_precompute_engram` 时机）→ **保住 FULL**

## 4. capture 内不能等 worker stream 的 event

`_ready_rows()` 里 `_finish_prefetch(self._prefetch_done)` 在 capture 内会非法：
prefetch event 活在 worker 的（未捕获）stream 上。正解：

```python
if self._prefetch_done is not None and not _is_graph_capture_active():
    self._finish_prefetch(self._prefetch_done)
```

external precompute 已经在 graph raplay 前把 gather 排好了，graph 内无需再等。

## 5. TP>1 时 `EngramBatch.create()` 返回 None

TP>1 时 `EngramBatch.create()` 返回 `None`（`table.tp_size > 1`）→ 走逐层 `layer.engram` 路径。
`_precompute_engram` 必须兼容两种：有 `engram_batch` 用 batch，否则逐层 gather。

```python
owner = engram_batch
if owner is None:
    for layer in islice(lm.layers, lm.start_layer, lm.end_layer):
        owner = getattr(layer, "engram", None)
        if owner is not None:
            break
```

## 6. engram 模块在 `VLMSpan.language_model.model`

engram 在 `VLMSpan.language_model.model`（`DeepseekV4Model`），**不在 `language_model` 上**。
`_find_engram_module()` 需在 `language_model` / `model` 两路向下查找（递归栈）。

## 7. `image_sentinel_mask` 在 `common/mm_preprocess.py`

不在 `engram.py`。`_precompute_engram` 里要 `from vllm.models.deepseek_v41.common.mm_preprocess import image_sentinel_mask`。

## 8. `EngramConfig.disk_offload` 只在 Qwen4Exp 路径实现

DS-V4.1 的 `engram.py` 里 `disk_offload` **零出现** → 不要走 `disk_offload`，走本仓库的 `STORAGE=ssd`。

## 9. lmcache 的 python stdout 是块缓冲

`docker logs` 会长时间空 → **看到空日志不等于进程死了**（本次 15:53 启动，15:57:55 才刷首行）。

## 10. manifest 的 4 个 shard 必须与 TP4 的 vocab 边界精确对齐

otherwise `Enram SSD needs one shard covering vocab [vocab_start, vocab_end)`。
`source: checkpoint-direct` 只需单文件 + 偏移，无需物化。

## 11. capture 默认 global 模式会让 engram 异步 worker 的 CUDA 调用 invalidate capture

breakable cudagraph 的 capture 默认 global 模式，enagram 异步 worker 线程的 CUDA 调用会
invalidate capture；`capture_error_mode="thread_local"` 可解决（PIECEWISE 路线用；
本仓库走 FULL + graph 外预计算，遇不到）。
