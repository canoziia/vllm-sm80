# 与上游集成

本仓库是**叠加**在 [`canoziia/vllm-sm80`](https://github.com/canoziia/vllm-sm80) 之上的改动集合。
`src/vllm/` 下的文件与上游同路径，**可直接替换**上游同名文件；`csrc/` 是新增的 C++ 后端。

## 文件落位

| 本仓库文件 | 落到 vllm-sm80 树的位置 |
|---|---|
| `src/vllm/models/deepseek_v41/common/engram.py` | `<vllm>/vllm/models/deepseek_v41/common/engram.py` |
| `src/vllm/models/deepseek_v41/common/engram_ssd.py` | `<vllm>/vllm/models/deepseek_v41/common/engram_ssd.py`（新增）|
| `src/vllm/v1/worker/gpu/model_runner.py` | `<vllm>/vllm/v1/worker/gpu/model_runner.py` |
| `csrc/engram_ssd.cpp` | `<vllm>/csrc/cpu/dsv41/engram_ssd.cpp`（新增）|
| `csrc/libdsv41_cuda.so`（编译产物）| `<vllm>/vllm/models/deepseek_v41/common/libdsv41_cuda.so`（新增）|
| `csrc/dsv41.cmake` | `<vllm>/cmake/external_projects/dsv41.cmake`（新增）|

> `csrc/dsv41.cmake` 是上游 CMake target 形态；若不想改 CMake，用 `csrc/build.sh`
> 直接 g++ 编出相同 `.so` 即可。

## 两个 Python 文件改了哪些（对比 `:761` 基线）

`patches/engram.py.diff`（137 行）主要改动：

1. `Engram.load_weight`：`_ssd is not None` 时直接 return（行由 safetensors 直读，不走 weight loader）
2. `Engram.__init__`：新增 `self._ssd = None`
3. `_allocate_from_shm_dir`：`STORAGE=ssd` 时构造 `EngramSSD`，返回空 host view
4. `_storage()`：`_ssd is not None` 时抛错（SSD 表无 host storage）
5. `lookup()`：`_ssd is not None` 时走 `self._ssd.lookup(cols, out)`，按 head 切片
6. 新增 `precompute_embeddings()` / `external_prepare` 属性（外部预计算）
7. `prepare_embeddings()`：`external_prepare` 时 no-op（graph 内不做 host gather）
8. `_ready_rows()`：`_is_graph_capture_active()` 时不 `_finish_prefetch`（capture 内不能等 worker stream）

`patches/model_runner.py.diff`（149 行）主要改动：

1. 新增 `_find_engram_module()`：定位持有 `engram_batch/engram_hash` 的模块
2. 新增 `_precompute_engram()`：在 `run_fullgraph` 前做 hash + 逐层 host gather，写 staged_rows
3. `execute_model`：`run_model` 前调用 `self._precompute_engram(...)`

## 应用补丁

```bash
# diff 头是 v761/engram.py / v782/engram.py，按 basename 应用到目标同名文件
cd <vllm>/vllm/models/deepseek_v41/common
patch engram.py < repo-ngram-optane/patches/engram.py.diff

cd <vllm>/vllm/v1/worker/gpu
patch model_runner.py < repo-ngram-optane/patches/model_runner.py.diff
```

> `patch` 默认取较短路径（basename），所以对应到当前目录的 `engram.py` / `model_runner.py`。
> 若打 patch 不顺，直接用本仓库 `src/vllm/` 的终态文件覆盖上游同名文件即可（二者等价）。

## compose ENV

见 [`../scripts/deploy-env.md`](../scripts/deploy-env.md)，核心 6 个变量：

```yaml
VLLM_DSV41_ENGRAM_STORAGE: "ssd"
VLLM_DSV41_ENGRAM_EXTERNAL_PREPARE: "1"
VLLM_DSV41_ENGRAM_SSD_CACHE_GIB: "8"
VLLM_DSV41_ENGRAM_SHM_REGISTER: "0"
VLLM_DSV41_ENGRAM_SHM_DIR: "/mnt/engram-shm"
VLLM_DSV41_ENGRAM_SSD_LIB: "/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v41/common/libdsv41_cuda.so"
```

## 回滚锚

回滚 = 把上面 6 个 ENV 删掉 / 改回 `REGISTER=1` + `STORAGE` 默认，重启 DS 容器即可。
**成本 = 一次 DS 重启（约 5 分钟加载）。** 不要回滚 C++ 库或 Python 文件本身，只切 ENV。
