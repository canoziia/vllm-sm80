# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SM80 and SM90 TP all-gathers along the last dimension: logits and
Engram.

Some of a decode step's tensors are split by columns across the TP ranks and
all-gathered side by side, every rank's columns of a row next to each other:

* the vocabulary-parallel logits of the target and the DSpark draft model:
  each rank's LM head computes every row over its slice of the vocabulary
  (16,160 BF16 values at TP8) and sampling needs all of it;
* the two Engram layers' embedded hash heads (split by heads) and their
  `wkv` output (split by output columns).

vLLM gathers them with NCCL's ring into rank-major blocks and then copies the
blocks side by side: at 96 rows on 8x A100 about 170 + 60 us for a step's
logits and 35 + 70 us (with their copies) for an Engram layer. Here they go
through the Lamport all-gather of `all_gather.py` laid out side by side,
which writes the gathered rows in place. The kernel uses SM80 instructions
only, so H100 (SM90) takes it too.

`init_column_gathers` builds one `AmpereAllGather` per row size in use
(a mailbox each), collectively, where `supports_column_gathers` holds.
`all_gather_columns` picks the one for a tensor's row size and falls back to
the TP group's all-gather for shapes it does not take (more than
`MAX_ROWS` rows, another row size, or before `init_column_gathers`).
Every rank makes the same calls, so all take the same path.
"""

from typing import TYPE_CHECKING, cast

import os

import torch

from vllm.config import VllmConfig
from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.platforms import current_platform

from .all_gather import AmpereAllGather
from .all_reduce import (
    FRAGMENT_BYTES,
    MAX_ROWS,
    ampere_peer_topology,
    default_ampere_ag_capacity,
)

if TYPE_CHECKING:
    from vllm.distributed.device_communicators.cuda_communicator import (
        CudaCommunicator,
    )

# The side-by-side all-gathers by the bytes of a rank's row.
_gathers: dict[int, AmpereAllGather] = {}


def supports_column_gathers(vllm_config: VllmConfig) -> bool:
    """Whether the model gathers its logits and Engram columns with the
    Lamport kernel: on SM80 and SM90 at TP 2, 4 or 8 over full NVLink or
    opted-in PCIe P2P (`VLLM_DSV41_AMPERE_PCIE_COLLECTIVES=1`)."""
    if vllm_config.parallel_config.tensor_parallel_size not in (2, 4, 8) or not (
        current_platform.is_device_capability(80)
        or current_platform.is_device_capability(90)
    ):
        return False
    return ampere_peer_topology() is not None


def column_gathers_ready() -> bool:
    """Whether `init_column_gathers` has built any gather: the target model
    builds them before its DSpark draft model, whose head then shares the
    logits gather (a row size without a gather keeps the TP group's)."""
    return bool(_gathers)


def _is_amd_family_23() -> bool:
    """Return True on AMD Family 23 (Zen/Zen2, e.g. EPYC 7002 Rome), where
    cross-NBIO All-to-All PCIe posted writes suffer severe credit starvation."""
    try:
        vendor_amd = False
        with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("vendor_id") and "AuthenticAMD" in line:
                    vendor_amd = True
                elif line.startswith("cpu family"):
                    fam = int(line.split(":", 1)[1].strip())
                    return vendor_amd and fam == 23
    except Exception:
        pass
    return False


def _column_gather_max_row_bytes(topo: str) -> int | None:
    """Optional per-row byte cap for `AmpereAllGather` (rows above this fall
    back to NCCL `tensor_model_parallel_all_gather`).

    Overridable via `VLLM_DSV41_AMPERE_COLUMN_GATHER_MAX_ROW_BYTES` (`0` =
    no cap). Defaults to `64` on `pcie_node` + AMD Family 23 (EPYC Rome,
    where All-to-All `lm_head` gathers collapse 10-14x), and uncapped on
    EPYC Milan/Genoa (Family 25+) and other topologies where CuTe AllGather
    outperforms NCCL Ring at c>=8.
    """
    raw = os.environ.get("VLLM_DSV41_AMPERE_COLUMN_GATHER_MAX_ROW_BYTES", "").strip()
    if raw:
        val = int(raw)
        return val if val > 0 else None
    if topo == "pcie_node" and _is_amd_family_23():
        return 64
    return None


def init_column_gathers(row_bytes: list[int]) -> None:
    """Build the side-by-side all-gathers for rows of these sizes, up to
    topology-appropriate rows a call; sizes that are not whole 16-byte fragments
    keep the TP group's all-gather. Collective over the TP group: every rank
    calls it with the same sizes."""
    group = get_tp_group()
    topo = ampere_peer_topology() or "pcie"
    max_row_bytes = _column_gather_max_row_bytes(topo)
    for size in row_bytes:
        if size % FRAGMENT_BYTES == 0 and size not in _gathers:
            if max_row_bytes is not None and size > max_row_bytes:
                continue
            cap = default_ampere_ag_capacity(topo, size, MAX_ROWS)
            _gathers[size] = AmpereAllGather(
                group.device_group, size, cap, group.device, side_by_side=True
            )


def all_gather_columns(x: torch.Tensor) -> torch.Tensor:
    """The TP all-gather of a 2-D `x` along its last dimension, `[rows,
    world * columns]`.

    Args:
        x: This rank's columns of every row.

    """
    gather = _gathers.get(x.shape[-1] * x.element_size()) if x.dim() == 2 else None
    if gather is not None:
        out = gather.gather_columns(x)
        if out is not None:
            return out
    return tensor_model_parallel_all_gather(x)


class AmpereLogitsProcessor(LogitsProcessor):
    """`LogitsProcessor` gathering the vocabulary shards with
    `all_gather_columns`."""

    def _gather_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """The logits over the whole vocabulary, on every rank."""
        if self.use_all_gather and logits.dim() == 2:
            return all_gather_columns(logits)
        return super()._gather_logits(logits)
