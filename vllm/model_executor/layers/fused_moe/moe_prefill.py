# SPDX-License-Identifier: Apache-2.0
"""DSV4.1 MXFP4 split-list prefill; opt-in dispatch lives in marlin_moe.py.

Gated on VLLM_DSV41_MOE_PREFILL_SPLIT=1 (off by default on TEP4).
Same Marlin kernels, activation callback and caller's ordered sum. Not bitwise
identical: stream-K changes. Only immutable cover tables are cached; writable
scratch is per call (graph-private under capture). Missing tables in capture
fall back before writing output.
"""

import os

import torch

from . import moe_split_align as split

_TABLES = {}
_WORKSPACES = {}
_SPLIT_ALIGN_OP = None
_SPLIT_ALIGN_TRIED = False

_MIN_M = {384: 512, 128: 1024, 96: 1024, 68: 4096, 66: 4096, 64: 4096, 32: 2048}
_MAX_M = 12288
_SUPPORTED_TOPK = (3, 6)
# cover_table(R) is a pure prefix table: row r depends only on r, never on R.
# Keep a single table per device instead of caching per (device, ids.numel())
# (which leaked ~0.05-0.75 MiB per distinct batch size M in [512..8192] up to
# ~3 GiB/GPU on long-running prefill engines).
_DEFAULT_TABLE_T = _MAX_M * max(_SUPPORTED_TOPK)


def _get_split_align_op():
    global _SPLIT_ALIGN_OP, _SPLIT_ALIGN_TRIED
    if _SPLIT_ALIGN_TRIED:
        return _SPLIT_ALIGN_OP
    _SPLIT_ALIGN_TRIED = True
    if os.environ.get("VLLM_DSV41_MOE_SPLIT_ALIGN_CUDA", "1") == "0":
        return None
    try:
        if not hasattr(torch.ops._dsv4_moe_C, "split_align"):
            import vllm

            so_path = os.path.join(
                os.path.dirname(os.path.abspath(vllm.__file__)),
                "_dsv4_moe_C.abi3.so",
            )
            if os.path.isfile(so_path):
                torch.ops.load_library(so_path)
        op = getattr(torch.ops._dsv4_moe_C, "split_align", None)
        _SPLIT_ALIGN_OP = op
    except Exception:
        _SPLIT_ALIGN_OP = None
    return _SPLIT_ALIGN_OP


def _alloc_workspace(dev, T, E):
    def empty(n):
        return torch.empty(n, device=dev, dtype=torch.int32)

    return {
        "t_max": T,
        "E": E,
        "hist": empty(((T + split.CHUNK - 1) // split.CHUNK) * E),
        "info": empty(8 * E),
        "ntpp": empty(4),
        "s": [empty(T + bs * E) for bs in split.SIZES],
        "e": [empty((T + bs * E) // bs + 1) for bs in split.SIZES],
    }


def eligible(
    x,
    w1,
    w2,
    sc1,
    sc2,
    ids,
    qt,
    bias1,
    bias2,
    expert_map,
    input_dtype=None,
    global_scale1=None,
    global_scale2=None,
    input_global_scale1=None,
    input_global_scale2=None,
    w1_zeros=None,
    w2_zeros=None,
    apply_router_weight_on_input=False,
):
    from vllm.scalar_type import scalar_types

    if not (
        x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous() and x.ndim == 2
    ):
        return False
    E = w1.shape[0] if w1.ndim == 3 else -1
    min_m = _MIN_M.get(E)
    if min_m is None:
        return False
    ni = w2.shape[1] * 16 if w2.ndim == 3 else -1
    if ni not in (2304, 1152, 576):
        return False
    import os

    if (
        E == 384
        and ni == 576
        and expert_map is None
        and os.environ.get("VLLM_DSV4_MXFP4_DECODE", "0") == "1"
        and os.environ.get("VLLM_DSV4_MXFP4_TP4_HYBRID", "1") == "1"
    ):
        min_m = max(min_m, 577)
    return (
        min_m <= x.shape[0] <= _MAX_M
        and x.shape[1] == 5120
        and tuple(w1.shape) == (E, 320, 4 * ni)
        and tuple(w2.shape) == (E, ni // 16, 10240)
        and ids.ndim == 2
        and ids.shape[0] == x.shape[0]
        and ids.shape[1] in _SUPPORTED_TOPK
        and ids.dtype in (torch.int32, torch.int64)
        and ids.is_cuda
        and qt == scalar_types.float4_e2m1f
        and sc1.dtype == torch.float8_e8m0fnu
        and sc2.dtype == torch.float8_e8m0fnu
        and tuple(sc1.shape) == (E, 160, 2 * ni)
        and tuple(sc2.shape) == (E, ni // 32, 5120)
        and (
            expert_map is None
            or (
                expert_map.is_cuda
                and expert_map.ndim == 1
                and expert_map.is_contiguous()
                and expert_map.dtype == torch.int32
                and expert_map.numel() >= E
            )
        )
        and all(
            v is None
            for v in (
                bias1,
                bias2,
                input_dtype,
                global_scale1,
                global_scale2,
                input_global_scale1,
                input_global_scale2,
                w1_zeros,
                w2_zeros,
            )
        )
        and not apply_router_weight_on_input
        and w1.is_contiguous()
        and w2.is_contiguous()
        and torch.cuda.get_device_capability(x.device) == (8, 0)
    )


def lists(ids, E=384, expert_map=None):
    T = ids.numel()
    dev = ids.device
    capturing = torch.cuda.is_current_stream_capturing()
    table = _TABLES.get(dev)
    if table is None or table.shape[0] <= T:
        if capturing:
            return None
        table = split.cover_table(max(T, _DEFAULT_TABLE_T)).to(dev)
        torch.cuda.current_stream(dev).synchronize()
        _TABLES[dev] = table

    if capturing:
        ws = _alloc_workspace(dev, T, E)
    else:
        ws_key = (dev, E)
        ws = _WORKSPACES.get(ws_key)
        if ws is None or ws["t_max"] < T:
            ws = _alloc_workspace(dev, max(T, _DEFAULT_TABLE_T), E)
            _WORKSPACES[ws_key] = ws

    op = _get_split_align_op() if E <= 512 else None
    if op is not None:
        ids_i32 = (
            ids.reshape(-1)
            if ids.dtype == torch.int32 and ids.is_contiguous()
            else ids.reshape(-1).to(torch.int32).contiguous()
        )
        emap = (
            expert_map.contiguous()
            if expert_map is not None and not expert_map.is_contiguous()
            else expert_map
        )
        s0, s1, s2, s3 = ws["s"]
        e0, e1, e2, e3 = ws["e"]
        ntpp = ws["ntpp"]
        op(
            ids_i32,
            int(E),
            table,
            ws["hist"],
            ws["info"],
            ntpp,
            s0,
            s1,
            s2,
            s3,
            e0,
            e1,
            e2,
            e3,
            emap,
        )
        return [
            (bs, s, e, ntpp[i : i + 1])
            for i, (bs, s, e) in enumerate(zip(split.SIZES, ws["s"], ws["e"]))
        ]

    buf = {
        "t_max": ws["t_max"],
        "E": E,
        "tab": table,
        "hist": ws["hist"],
        "info": ws["info"],
        "ntpp": ws["ntpp"],
        "s": ws["s"],
        "e": ws["e"],
    }
    return split.split_align(ids, E, buf, expert_map=expert_map)


def split_gemm(block_lists, *args, **kwargs):
    from vllm import _custom_ops as ops

    args = list(args)
    for bs, sorted_ids, expert_ids, ntpp in block_lists:
        args[8:11] = [sorted_ids, expert_ids, ntpp]
        kwargs["moe_block_size"] = bs
        ops.moe_wna16_marlin_gemm(*args, **kwargs)
    return args[1]
