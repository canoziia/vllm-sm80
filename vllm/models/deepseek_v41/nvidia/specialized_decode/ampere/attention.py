# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DeepSeek-V4.1 attention layer on SM80.

DeepSeek-V4.1 attends each query token to two key sets: the last
`sliding_window` tokens of its request (the SWA cache, 528-byte MXFP8
records) and the `index_topk` compressed tokens its indexer selected (the
compressed cache, 288-byte NVFP4 records here). On SM90 and SM100 FlashMLA
runs that sparse MLA; on SM80 this layer does, with the same records:

* the SWA records are written by the stock fused Q/KV kernel, which runs on
  SM80;
* the compressor writes its NVFP4 records with `AmpereCompressor`;
* `forward_mqa` attends decode and prefill tokens alike, each over its own
  window and selected compressed keys, and writes the output already
  inverse-RoPE'd, so `_o_proj` is a BF16 grouped `wo_a` and `wo_b`.

The metadata is the stock one, minus FlashMLA's tile scheduler and DeepGEMM's
paged-logits schedule: the SWA and indexer builders here plan neither.
Prefill context parallelism is not supported.
"""

import os
from typing import TYPE_CHECKING, Any, ClassVar, cast

import torch

from vllm.config.cache import CacheDType
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.models.deepseek_v41.attention import (
    DeepseekV4Attention,
    DeepseekV4Indexer,
    DeepseekV4IndexerCache,
)
from vllm.models.deepseek_v41.common.ops import compute_global_topk_indices_and_lens
from vllm.models.deepseek_v41.compressor import DeepseekCompressor
from vllm.models.deepseek_v41.nvidia.flashmla import (
    DeepseekSparseSWAFlashMLABackend,
    DeepseekSparseSWAFlashMLAMetadataBuilder,
)
from vllm.models.deepseek_v41.sparse_mla import (
    DeepseekV4FlashMLABackend,
    DeepseekV4FlashMLAMetadata,
)
from vllm.platforms.interface import DeviceCapability

from . import AMPERE_CAPABILITY, rope_table_f32
from .indexer import AmpereIndexer, AmpereIndexerCache
from .quantize import store_compressed_records
from .sparse_mla import sparse_mla

if TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata


class AmpereSWAMetadataBuilder(DeepseekSparseSWAFlashMLAMetadataBuilder):
    """SWA metadata without FlashMLA's tile-scheduler plans."""

    def build_tile_scheduler(self, num_decode_tokens: int) -> dict[str, Any]:
        """No plans: the base builds none for a step without decode tokens."""
        return super().build_tile_scheduler(0)


class AmpereSWABackend(DeepseekSparseSWAFlashMLABackend):
    """The SWA cache backend of the SM80 layer."""

    @classmethod
    def supports_pcp(cls) -> bool:
        return False

    @staticmethod
    def get_builder_cls() -> type[AmpereSWAMetadataBuilder]:
        return AmpereSWAMetadataBuilder


class AmpereSparseMLABackend(DeepseekV4FlashMLABackend):
    """The compressed-cache backend of the SM80 layer: FlashMLA's metadata
    and paging, with the NVFP4 compressed record."""

    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "fp8",
        "nvfp4_ds_mla",
    ]

    @classmethod
    def supports_pcp(cls) -> bool:
        return False

    @staticmethod
    def get_name() -> str:
        return "AMPERE_SPARSE_MLA_DSV41"

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.to_int() == AMPERE_CAPABILITY


class AmpereCompressor(DeepseekCompressor):
    """The compressor, writing its 288-byte NVFP4 records on SM80."""

    def insert_cache(
        self,
        latent: torch.Tensor | None,
        positions: torch.Tensor,
        rotary_emb,
    ) -> None:
        """Publish the group-boundary latents as NVFP4 compressed records."""
        if latent is None:
            return
        attn_metadata = get_forward_context().attn_metadata
        assert isinstance(attn_metadata, dict)
        slot_mapping = cast(Any, attn_metadata[self.k_cache_prefix]).slot_mapping
        kv_cache = self._static_forward_context[self.k_cache_prefix].kv_cache
        store_compressed_records(
            latent,
            positions,
            slot_mapping,
            rope_table_f32(rotary_emb),
            self.compress_ratio,
            kv_cache,
        )


class _TpLinearHolder:
    """Lightweight holder for TP-sliced Marlin MXFP8 views of replicated weights."""

    def __init__(
        self,
        size_k: int,
        size_n: int,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        workspace: torch.Tensor | None,
    ) -> None:
        self.input_size_per_partition = size_k
        self.output_size_per_partition = size_n
        self.weight = weight
        self.weight_scale = weight_scale
        self.workspace = workspace
        self.bias = None
        self.gather_output = False
        self._dense_mxfp8_ok = False


class DeepseekV41AmpereAttention(DeepseekV4Attention):
    """DeepSeek-V4.1 attention on SM80 (A100)."""

    backend_cls = AmpereSparseMLABackend
    swa_backend_cls = AmpereSWABackend
    compressor_cls = AmpereCompressor

    @property
    def packed_kv_cache_dtype(self) -> CacheDType:
        """The NVFP4 compressed record, as on SM100's mega attention."""
        return "nvfp4_ds_mla"

    @classmethod
    def get_padded_num_q_heads(cls, num_heads: int) -> int:
        """No padding: the kernel takes any head count."""
        return num_heads

    def _indexer_cls(
        self, k_cache: DeepseekV4IndexerCache | None
    ) -> type[DeepseekV4Indexer]:
        """The indexer with SM80 query quantization and logits."""
        return AmpereIndexer

    def _indexer_cache_cls(self) -> type[DeepseekV4IndexerCache]:
        """The index K cache with the SM80 indexer metadata."""
        return AmpereIndexerCache

    def process_weights_after_loading(
        self, act_dtype: torch.dtype | None = None
    ) -> None:
        super().process_weights_after_loading(act_dtype)
        weight = self.wo_a.weight
        if isinstance(weight, torch.Tensor) and weight.element_size() == 1 and weight.is_cuda:
            from vllm.v1.attention.ops.dsv41_thin_woa import (
                _scale_bf16_ok,
                prepare_woa_mxfp8_marlin,
                warmup_thin_woa_mxfp8,
            )

            if not prepare_woa_mxfp8_marlin(self.wo_a, self.n_local_groups):
                _scale_bf16_ok(self.wo_a.weight_scale)
                warmup_thin_woa_mxfp8(weight.device, self.n_local_groups)
        self._tp_sliced_ready = False
        self._prepare_tp_sliced_decode()

    def _prepare_tp_sliced_decode(self) -> None:
        """Prepare TP=2 half-head views/slices for zero-overhead decode when
        encoder layers use replicated_attn for row-sharded prefill.

        wo_a and wo_b slices are 100% zero-copy contiguous views (0 extra HBM);
        only wq_b allocates a contiguous TP-local N-half (~21 MB/layer).
        """
        if (
            os.environ.get("VLLM_DSV41_YOCO_PREFILL_ONLY", "0") == "1"
            or os.environ.get("VLLM_DSV41_TP_SLICED_DECODE", "1") == "0"
        ):
            return
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        tp_size = get_tensor_model_parallel_world_size()
        if (
            not self.replicated_attn
            or tp_size != 2
            or self.n_local_heads % 2 != 0
            or self.n_local_groups % 2 != 0
            or not getattr(self.wo_a, "_woa_marlin", False)
            or not hasattr(self.wo_b, "weight_scale")
        ):
            return
        from vllm.model_executor.kernels.linear.mxfp8 import dsv41_dense_mxfp8
        from vllm.models.deepseek_v41.attention import _FusedWqBIdxHolder

        tp_rank = get_tensor_model_parallel_rank()
        half_heads = self.n_local_heads // 2
        half_groups = self.n_local_groups // 2
        n1_half = half_heads * self.head_dim

        # wo_b Marlin weight is [K/16, 4*N] and scale is [K/32, N] -> K-half is
        # a contiguous zero-copy slice!
        wo_b_k = self.wo_b.input_size_per_partition
        wo_b_n = self.wo_b.output_size_per_partition
        if (
            wo_b_k % 64 != 0
            or self.wo_b.weight.shape != (wo_b_k // 16, 4 * wo_b_n)
            or self.wo_b.weight_scale.shape != (wo_b_k // 32, wo_b_n)
        ):
            return
        k_half = wo_b_k // 2
        wob_w = self.wo_b.weight[
            tp_rank * (k_half // 16) : (tp_rank + 1) * (k_half // 16)
        ]
        wob_s = self.wo_b.weight_scale[
            tp_rank * (k_half // 32) : (tp_rank + 1) * (k_half // 32)
        ]
        if not (wob_w.is_contiguous() and wob_s.is_contiguous()):
            return
        wo_b_holder = _TpLinearHolder(
            size_k=k_half,
            size_n=wo_b_n,
            weight=wob_w,
            weight_scale=wob_s,
            workspace=getattr(self.wo_b, "workspace", None),
        )
        dsv41_dense_mxfp8.prepare(wo_b_holder)

        # wq_b Marlin weight is [K/16, 4*N] -> slice TP-local N-half (and keep
        # full indexer.wq_b fused when present).
        if self._wq_b_idx_fused:
            holder_full = self._wq_b_idx_layer
            w_full = self._wq_b_idx_weight
            s_full = self._wq_b_idx_scale
            assert holder_full is not None and w_full is not None and s_full is not None
            size_k = holder_full.input_size_per_partition
            n1_full = holder_full.n1
            n2 = holder_full.n2
            if n1_full != 2 * n1_half:
                return
            w_q_tp = w_full[:, tp_rank * 4 * n1_half : (tp_rank + 1) * 4 * n1_half]
            w_idx = w_full[:, 4 * n1_full :]
            s_u8 = s_full.view(torch.uint8)
            s_q_tp = s_u8[:, tp_rank * n1_half : (tp_rank + 1) * n1_half]
            s_idx = s_u8[:, n1_full :]
            w_tp = torch.cat([w_q_tp, w_idx], dim=1).contiguous()
            s_tp = torch.cat([s_q_tp, s_idx], dim=1).contiguous().view(s_full.dtype)
            wq_holder = _FusedWqBIdxHolder(
                size_k=size_k,
                n1=n1_half,
                n2=n2,
                weight=w_tp,
                weight_scale=s_tp,
                workspace=holder_full.workspace,
            )
            dsv41_dense_mxfp8.prepare(wq_holder)
            self._tp_wq_b_fused = True
            self._tp_wq_b_holder: Any = wq_holder
        else:
            if not hasattr(self.wq_b, "weight_scale"):
                return
            size_k = self.wq_b.input_size_per_partition
            n1_full = self.wq_b.output_size_per_partition
            if (
                n1_full != 2 * n1_half
                or self.wq_b.weight.shape != (size_k // 16, 4 * n1_full)
                or self.wq_b.weight_scale.shape != (size_k // 32, n1_full)
            ):
                return
            w_tp = self.wq_b.weight[
                :, tp_rank * 4 * n1_half : (tp_rank + 1) * 4 * n1_half
            ].contiguous()
            s_tp = (
                self.wq_b.weight_scale.view(torch.uint8)[
                    :, tp_rank * n1_half : (tp_rank + 1) * n1_half
                ]
                .contiguous()
                .view(self.wq_b.weight_scale.dtype)
            )
            wq_holder = _TpLinearHolder(
                size_k=size_k,
                size_n=n1_half,
                weight=w_tp,
                weight_scale=s_tp,
                workspace=getattr(self.wq_b, "workspace", None),
            )
            dsv41_dense_mxfp8.prepare(wq_holder)
            self._tp_wq_b_fused = False
            self._tp_wq_b_holder = wq_holder

        self._tp_n_heads = half_heads
        self._tp_n_groups = half_groups
        self._tp_attn_sink = self.attn_sink[
            tp_rank * half_heads : (tp_rank + 1) * half_heads
        ].contiguous()
        self._tp_wo_a_weight = self.wo_a.weight[
            tp_rank * half_groups : (tp_rank + 1) * half_groups
        ]
        self._tp_wo_a_scale = self.wo_a.weight_scale[
            tp_rank * half_groups : (tp_rank + 1) * half_groups
        ]
        self._tp_wo_b_holder = wo_b_holder
        self._tp_sliced_ready = True

    def _o_proj(
        self,
        attn_out: "torch.Tensor | QuantizedActivation",
        positions: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`wo_a` per head group (1x MXFP8 thin GEMM or BF16 batched GEMM), then `wo_b`.

        `forward_mqa` already applied the inverse RoPE. `wo_a` is either the
        1-byte MXFP8 weight `[groups * o_lora_rank, K]` (register-dequantized
        in `thin_woa_mxfp8`), its in-place Marlin-8bit repack (`thin_woa_marlin`),
        or the BF16 weight dequantized at load.
        """
        import os

        assert isinstance(attn_out, torch.Tensor)
        weight = self.wo_a.weight
        assert isinstance(weight, torch.Tensor)
        num_tokens = attn_out.shape[0]
        groups = self.n_local_groups
        if getattr(self.wo_a, "_woa_marlin", False):
            from vllm.v1.attention.ops.dsv41_thin_woa import thin_woa_marlin

            o = attn_out.view(num_tokens, groups, -1)
            z = thin_woa_marlin(o, weight, self.wo_a.weight_scale)
            return self._wo_b_proj(z.reshape(num_tokens, -1), out=out)
        if weight.element_size() == 1:
            from vllm.v1.attention.ops.dsv41_thin_woa import thin_woa_mxfp8

            o = attn_out.view(num_tokens, groups, -1)
            z = thin_woa_mxfp8(o, weight, self.wo_a.weight_scale)
            return self._wo_b_proj(z.reshape(num_tokens, -1), out=out)
        assert weight.dtype == torch.bfloat16, (
            "the SM80 wo_a needs either 1-byte MXFP8 weight or BF16 weight"
        )
        if os.environ.get("VLLM_DSV41_THIN_WOA", "0") == "1":
            from vllm.v1.attention.ops.dsv41_thin_woa import thin_woa

            o = attn_out.view(num_tokens, groups, -1)
            z = thin_woa(o, weight.view(groups, self.o_lora_rank, -1))
            return self._wo_b_proj(z.reshape(num_tokens, -1), out=out)
        o = attn_out.view(num_tokens, groups, -1).transpose(0, 1)
        z = torch.bmm(o, weight.view(groups, self.o_lora_rank, -1).transpose(1, 2))
        return self._wo_b_proj(z.transpose(0, 1).reshape(num_tokens, -1), out=out)

    def forward_mqa(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        """Sparse MLA of every token over its window and selected keys."""
        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        if not isinstance(attn_metadata, dict):
            # Profile run: no metadata and nothing to read.
            output.zero_()
            return
        swa_metadata = cast(
            "DeepseekSparseSWAMetadata", attn_metadata[self.swa_cache_layer.prefix]
        )
        compressed_metadata = (
            cast(
                DeepseekV4FlashMLAMetadata, attn_metadata[self.compressed_cache_prefix]
            )
            if self.compressed_cache_prefix is not None
            else None
        )
        num_decode = swa_metadata.num_decode_tokens
        num_prefill = swa_metadata.num_prefill_tokens
        output[num_decode + num_prefill :].zero_()
        segments = []
        if num_decode > 0:
            assert swa_metadata.decode_swa_indices is not None
            assert swa_metadata.decode_swa_lens is not None
            segments.append(
                (
                    0,
                    num_decode,
                    swa_metadata.decode_swa_indices.view(num_decode, -1),
                    swa_metadata.decode_swa_lens,
                )
            )
        if num_prefill > 0:
            assert swa_metadata.prefill_swa_indices is not None
            assert swa_metadata.prefill_swa_lens is not None
            segments.append(
                (
                    num_decode,
                    num_prefill,
                    swa_metadata.prefill_swa_indices.view(num_prefill, -1),
                    swa_metadata.prefill_swa_lens,
                )
            )
        for start, count, swa_indices, swa_lens in segments:
            rows = slice(start, start + count)
            compressed_cache = compressed_indices = compressed_lens = None
            if compressed_metadata is not None:
                assert self.topk_indices_buffer is not None
                assert swa_metadata.token_to_req_indices is not None
                assert swa_metadata.is_valid_token is not None
                reuse_topk = (
                    os.environ.get("VLLM_DSV41_TOPK_RAGGED_REUSE", "1") == "1"
                )
                blk_size = compressed_metadata.block_size // self.compress_ratio
                topk_cache: dict | None = None
                cache_key = None
                if reuse_topk:
                    topk_cache = getattr(forward_context, "_dsv41_topk_cache", None)
                    if topk_cache is None:
                        topk_cache = {}
                        forward_context._dsv41_topk_cache = topk_cache
                    cache_key = (
                        getattr(forward_context, "_dsv41_topk_ver", 0),
                        self.topk_indices_buffer.data_ptr(),
                        start,
                        count,
                        swa_metadata.token_to_req_indices.data_ptr(),
                        compressed_metadata.block_table.data_ptr(),
                        blk_size,
                        swa_metadata.is_valid_token.data_ptr(),
                    )
                cached_pair = (
                    topk_cache.get(cache_key)
                    if topk_cache is not None and cache_key is not None
                    else None
                )
                if cached_pair is not None:
                    compressed_indices, compressed_lens = cached_pair
                else:
                    compressed_indices, compressed_lens = (
                        compute_global_topk_indices_and_lens(
                            self.topk_indices_buffer[rows],
                            swa_metadata.token_to_req_indices[rows],
                            compressed_metadata.block_table,
                            blk_size,
                            swa_metadata.is_valid_token[rows],
                        )
                    )
                    if topk_cache is not None and cache_key is not None:
                        topk_cache[cache_key] = (compressed_indices, compressed_lens)
                compressed_cache = self._compressed_kv_cache()
            sink = (
                self._tp_attn_sink
                if getattr(self, "_tp_sliced_ready", False)
                and q.shape[1] == self._tp_n_heads
                else self.attn_sink[: self.n_local_heads]
            )
            sparse_mla(
                q[rows],
                self.swa_cache_layer.kv_cache,
                swa_indices,
                swa_lens,
                compressed_cache,
                compressed_indices,
                compressed_lens,
                sink,
                self.scale,
                positions[rows],
                rope_table_f32(self.rotary_emb),
                output[rows],
            )

    def forward_mqa_row_sharded(
        self,
        q_loc: torch.Tensor,
        pos_loc: torch.Tensor,
        output_loc: torch.Tensor,
        r_lo: int,
        r_hi: int,
    ) -> None:
        """Sparse MLA for ONLY local prefill or decode query rows [r_lo, r_hi) with all heads."""
        if r_hi <= r_lo:
            return
        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        assert isinstance(attn_metadata, dict)
        swa_metadata = cast(
            "DeepseekSparseSWAMetadata", attn_metadata[self.swa_cache_layer.prefix]
        )
        rows = slice(r_lo, r_hi)
        if swa_metadata.num_decode_tokens == 0:
            assert swa_metadata.prefill_swa_indices is not None
            assert swa_metadata.prefill_swa_lens is not None
            swa_indices = swa_metadata.prefill_swa_indices.view(
                swa_metadata.num_prefill_tokens, -1
            )[rows]
            swa_lens = swa_metadata.prefill_swa_lens[rows].contiguous()
        else:
            assert swa_metadata.num_prefill_tokens == 0
            assert swa_metadata.decode_swa_indices is not None
            assert swa_metadata.decode_swa_lens is not None
            swa_indices = swa_metadata.decode_swa_indices.view(
                swa_metadata.num_decode_tokens, -1
            )[rows]
            swa_lens = swa_metadata.decode_swa_lens[rows].contiguous()

        compressed_metadata = (
            cast(
                DeepseekV4FlashMLAMetadata, attn_metadata[self.compressed_cache_prefix]
            )
            if self.compressed_cache_prefix is not None
            else None
        )
        compressed_cache = compressed_indices = compressed_lens = None
        if compressed_metadata is not None:
            assert self.topk_indices_buffer is not None
            assert swa_metadata.token_to_req_indices is not None
            assert swa_metadata.is_valid_token is not None
            reuse_topk = (
                os.environ.get("VLLM_DSV41_TOPK_RAGGED_REUSE", "1") == "1"
            )
            blk_size = compressed_metadata.block_size // self.compress_ratio
            topk_cache: dict | None = None
            cache_key = None
            if reuse_topk:
                topk_cache = getattr(forward_context, "_dsv41_topk_cache", None)
                if topk_cache is None:
                    topk_cache = {}
                    forward_context._dsv41_topk_cache = topk_cache
                cache_key = (
                    getattr(forward_context, "_dsv41_topk_ver", 0),
                    self.topk_indices_buffer.data_ptr(),
                    r_lo,
                    r_hi - r_lo,
                    swa_metadata.token_to_req_indices.data_ptr(),
                    compressed_metadata.block_table.data_ptr(),
                    blk_size,
                    swa_metadata.is_valid_token.data_ptr(),
                )
            cached_pair = (
                topk_cache.get(cache_key)
                if topk_cache is not None and cache_key is not None
                else None
            )
            if cached_pair is not None:
                compressed_indices, compressed_lens = cached_pair
            else:
                compressed_indices, compressed_lens = (
                    compute_global_topk_indices_and_lens(
                        self.topk_indices_buffer[rows],
                        swa_metadata.token_to_req_indices[rows],
                        compressed_metadata.block_table,
                        blk_size,
                        swa_metadata.is_valid_token[rows],
                    )
                )
                if topk_cache is not None and cache_key is not None:
                    topk_cache[cache_key] = (compressed_indices, compressed_lens)
            compressed_cache = self._compressed_kv_cache()
        sparse_mla(
            q_loc,
            self.swa_cache_layer.kv_cache,
            swa_indices,
            swa_lens,
            compressed_cache,
            compressed_indices,
            compressed_lens,
            self.attn_sink[: self.n_local_heads],
            self.scale,
            pos_loc,
            rope_table_f32(self.rotary_emb),
            output_loc,
        )

    def _prepare_and_attn_row_sharded(
        self,
        qr_loc: torch.Tensor,
        kv_full: torch.Tensor,
        kv_score_full: torch.Tensor | None,
        indexer_weights_loc: torch.Tensor | None,
        positions: torch.Tensor,
        r_lo: int,
        r_hi: int,
        attn_out_loc: torch.Tensor,
    ) -> None:
        """Row-sharded prefill attention: full-M KV/compressor cache writes,
        local [r_lo, r_hi) query projection, RoPE, indexer scoring, and MLA."""
        from vllm.models.deepseek_v4.attention import fill_short_context_topk_indices
        from vllm.models.deepseek_v41.attention import _dsv41_swa_ops
        from vllm.triton_utils import triton
        from vllm.utils.multi_stream_utils import maybe_execute_in_parallel

        attn_metadata = get_forward_context().attn_metadata
        assert isinstance(attn_metadata, dict)
        swa_metadata = cast(
            "DeepseekSparseSWAMetadata", attn_metadata[self.swa_cache_layer.prefix]
        )
        swa_kv_cache = self.swa_cache_layer.kv_cache
        cos_sin_cache = self.rotary_emb.cos_sin_cache
        slot_mapping = swa_metadata.slot_mapping

        valid = r_hi - r_lo
        pos_loc = positions[r_lo:r_hi].contiguous() if valid > 0 else positions[:0]
        indexer = self.indexer
        compressor = self.compressor
        aux_streams = self.aux_stream_list
        aux_stream = (
            aux_streams[0] if aux_streams is not None and not self.use_pcp else None
        )
        precomputed_index_q_loc: torch.Tensor | None = None

        def project_local_q_and_cache_full_kv() -> torch.Tensor | None:
            nonlocal precomputed_index_q_loc
            # 1. Publish ALL M tokens' SWA KV records identically on every rank.
            _dsv41_swa_ops().fused_deepseek_v4_kv_rope_insert(
                kv_full.contiguous(),
                swa_kv_cache,
                slot_mapping,
                positions,
                cos_sin_cache,
                swa_metadata.block_size,
                self._flashinfer_fp8_kv_scale
                if swa_kv_cache.dtype == torch.float8_e4m3fn
                else None,
                self.kv_mxfp8,
            )
            if valid <= 0:
                return None
            # 2. Project & RoPE ONLY local [r_lo, r_hi) queries (all 64 heads).
            if self._wq_b_idx_fused:
                q_raw, precomputed_index_q_loc = self._wq_b_idx_proj(qr_loc, None)
            else:
                q_raw = self._wq_b_proj(qr_loc, None)
            q_loc = q_raw.view(valid, self.n_local_heads, self.head_dim)
            swa_kv_cache_2d = swa_kv_cache.view(swa_kv_cache.shape[0], -1)
            q_roped = _dsv41_swa_ops().fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
                q_loc,
                kv_full[r_lo:r_hi].contiguous(),
                swa_kv_cache_2d,
                slot_mapping[:0],
                pos_loc,
                cos_sin_cache,
                self.padded_heads,
                self.eps,
                swa_metadata.block_size,
                False,
                self.kv_mxfp8,
                True,
                False,
            )
            return q_roped

        latent: torch.Tensor | None = None
        if compressor is not None:
            assert kv_score_full is not None
            q_loc, latent = maybe_execute_in_parallel(
                project_local_q_and_cache_full_kv,
                lambda: compressor(kv_score_full, positions),
                self.ln_events[0],
                self.ln_events[1],
                aux_stream,
            )
        else:
            q_loc = project_local_q_and_cache_full_kv()

        def prepare_indexer_local():
            if indexer is None:
                return None, None, None
            indexer_metadata = cast(Any, attn_metadata[indexer.k_cache.prefix])
            if (
                indexer_metadata.max_seq_len // indexer.compress_ratio
                <= indexer.topk_tokens
                and not torch.cuda.is_current_stream_capturing()
            ):
                if indexer.owns_k:
                    indexer._produce_k(latent, positions, self.indexer_rotary_emb)
                assert indexer.topk_indices_buffer is not None
                num_tokens = (
                    indexer_metadata.num_decode_tokens
                    + indexer_metadata.num_prefill_tokens
                )
                if num_tokens > 0:
                    fill_short_context_topk_indices[(num_tokens,)](
                        indexer.topk_indices_buffer,
                        positions,
                        TOP_K=indexer.topk_tokens,
                        COMPRESS_RATIO=indexer.compress_ratio,
                        PADDED_TOP_K=triton.next_power_of_2(indexer.topk_tokens),
                        num_warps=8,
                    )
                return None, None, None
            if indexer.owns_k:
                indexer._produce_k(latent, positions, self.indexer_rotary_emb)
            if valid <= 0:
                return None, None, None
            assert indexer_weights_loc is not None
            return indexer.forward_q(
                qr_loc,
                None,
                indexer_weights_loc,
                pos_loc,
                self.indexer_rotary_emb,
                precomputed_index_q=precomputed_index_q_loc,
            )

        if compressor is not None:
            indexer_result, _ = maybe_execute_in_parallel(
                prepare_indexer_local,
                lambda: compressor.insert_cache(latent, positions, self.rotary_emb),
                self.ln_events[0],
                self.ln_events[1],
                aux_stream,
            )
        else:
            indexer_result = prepare_indexer_local()

        index_q_loc, index_q_scale_loc, index_weights_out_loc = indexer_result
        if (
            indexer is not None
            and index_q_loc is not None
            and index_q_scale_loc is not None
            and index_weights_out_loc is not None
        ):
            indexer.indexer_op.forward_row_sharded(
                r_lo,
                r_hi,
                (index_q_loc, index_q_scale_loc),
                index_weights_out_loc,
            )

        if q_loc is not None and valid > 0:
            self.forward_mqa_row_sharded(q_loc, pos_loc, attn_out_loc, r_lo, r_hi)

    def _wq_b_tp_proj(self, qr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run TP-sliced wq_b (and fused indexer.wq_b when present) for decode."""
        from vllm.model_executor.kernels.linear.mxfp8 import dsv41_dense_mxfp8
        from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
            apply_mxfp8_marlin_linear,
        )

        holder = self._tp_wq_b_holder
        size_k = holder.input_size_per_partition
        if self._tp_wq_b_fused:
            n1, n2 = holder.n1, holder.n2
            if holder._dense_mxfp8_ok:
                split_out = dsv41_dense_mxfp8.try_apply_split(
                    qr, holder.weight, holder.weight_scale, n1, n2, size_k
                )
                if split_out is not None:
                    return split_out
            out = apply_mxfp8_marlin_linear(
                input=qr,
                weight=holder.weight,
                weight_scale=holder.weight_scale,
                workspace=holder.workspace,
                size_n=n1 + n2,
                size_k=size_k,
                bias=None,
            )
            return out[..., :n1].contiguous(), out[..., n1:].contiguous()

        size_n = holder.output_size_per_partition
        if holder._dense_mxfp8_ok:
            res = dsv41_dense_mxfp8.try_apply(qr, holder, size_n, size_k, None)
            if res is not None:
                return res, None
        return (
            apply_mxfp8_marlin_linear(
                input=qr,
                weight=holder.weight,
                weight_scale=holder.weight_scale,
                workspace=holder.workspace,
                size_n=size_n,
                size_k=size_k,
                bias=None,
            ),
            None,
        )

    def _o_proj_tp_sliced(self, attn_out: torch.Tensor) -> torch.Tensor:
        """Run TP-sliced wo_a (4 groups) + wo_b (K=4096) returning unreduced TP partial."""
        from vllm.model_executor.kernels.linear.mxfp8 import dsv41_dense_mxfp8
        from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
            apply_mxfp8_marlin_linear,
        )
        from vllm.v1.attention.ops.dsv41_thin_woa import thin_woa_marlin

        num_tokens = attn_out.shape[0]
        o = attn_out.view(num_tokens, self._tp_n_groups, -1)
        z = thin_woa_marlin(o, self._tp_wo_a_weight, self._tp_wo_a_scale).reshape(
            num_tokens, -1
        )
        holder = self._tp_wo_b_holder
        size_n = holder.output_size_per_partition
        size_k = holder.input_size_per_partition
        if holder._dense_mxfp8_ok:
            res = dsv41_dense_mxfp8.try_apply(z, holder, size_n, size_k, None)
            if res is not None:
                return res
        return apply_mxfp8_marlin_linear(
            input=z,
            weight=holder.weight,
            weight_scale=holder.weight_scale,
            workspace=holder.workspace,
            size_n=size_n,
            size_k=size_k,
            bias=None,
        )

    def forward_preproj(
        self,
        positions: torch.Tensor,
        qr_kv: torch.Tensor,
        kv_score: torch.Tensor | None,
        indexer_weights: torch.Tensor | None,
    ) -> torch.Tensor:
        """Decoder/standard attention taking pre-projected (post-AG) input projections."""
        attn_out = self._alloc_attn_out(qr_kv.shape[0], qr_kv)
        qr, qr_scale, kv = self._split_qkv_and_norm(qr_kv)
        self._prepare_and_attn(
            qr,
            qr,
            kv,
            qr_scale,
            kv_score,
            indexer_weights,
            positions,
            attn_out,
        )
        return self._o_proj(attn_out, positions)

    def forward_tp_sliced(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """TP=2 sharded attention forward using half-head views of replicated weights.

        Bit-exact and memory-traffic-identical to non-replicated TP=2 decode,
        returning the unreduced [M, H] partial for caller's sp_reduce_scatter.
        """
        qr_kv, kv_score, indexer_weights = self._run_parallel_input_projections(
            hidden_states
        )
        return self.forward_tp_sliced_preproj(
            positions, qr_kv, kv_score, indexer_weights
        )

    def forward_tp_sliced_preproj(
        self,
        positions: torch.Tensor,
        qr_kv: torch.Tensor,
        kv_score: torch.Tensor | None,
        indexer_weights: torch.Tensor | None,
    ) -> torch.Tensor:
        """TP=2 sharded attention forward from pre-projected (post-AG) qkv_a/kv_score/idx_w."""
        from vllm.models.deepseek_v41.attention import _dsv41_swa_ops
        from vllm.utils.multi_stream_utils import maybe_execute_in_parallel

        num_tokens = qr_kv.shape[0]
        attn_out = torch.empty(
            (num_tokens, self._tp_n_heads, self.head_dim),
            dtype=qr_kv.dtype,
            device=qr_kv.device,
        )
        qr, qr_scale, kv = self._split_qkv_and_norm(qr_kv)
        assert isinstance(qr, torch.Tensor)
        hidden_states = qr

        attn_metadata = get_forward_context().attn_metadata
        indexer = self.indexer
        compressor = self.compressor
        aux_streams = self.aux_stream_list
        aux_stream = (
            aux_streams[0] if aux_streams is not None and not self.use_pcp else None
        )
        precomputed_index_q: torch.Tensor | None = None

        def project_query_and_cache_kv() -> torch.Tensor:
            nonlocal precomputed_index_q
            q_raw, precomputed_index_q = self._wq_b_tp_proj(qr)
            from vllm.model_executor.layers.fused_moe.dsv4_mxfp4_decode import (
                _ops_r2,
                fire_pending_mhc_coeff,
            )

            fire_pending_mhc_coeff(qr.device)
            q = q_raw.view(-1, self._tp_n_heads, self.head_dim)
            if not isinstance(attn_metadata, dict):
                return q
            swa_metadata = cast(
                "DeepseekSparseSWAMetadata", attn_metadata[self.swa_cache_layer.prefix]
            )
            swa_kv_cache = self.swa_cache_layer.kv_cache
            swa_kv_cache_2d = swa_kv_cache.view(swa_kv_cache.shape[0], -1)
            cos_sin_cache = self.rotary_emb.cos_sin_cache
            slot_mapping = swa_metadata.slot_mapping
            r2 = _ops_r2()
            if (
                r2 is not None
                and hasattr(r2, "fast_qrope_kv_mxfp8_insert")
                and self.kv_mxfp8
                and q.is_contiguous()
                and kv.is_contiguous()
                and cos_sin_cache.dtype == torch.float32
                and cos_sin_cache.shape[1] == 64
            ):
                r2.fast_qrope_kv_mxfp8_insert(
                    q,
                    kv,
                    swa_kv_cache_2d,
                    slot_mapping,
                    positions,
                    cos_sin_cache,
                    swa_metadata.block_size,
                )
                return q
            return _dsv41_swa_ops().fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
                q,
                kv,
                swa_kv_cache_2d,
                slot_mapping,
                positions,
                cos_sin_cache,
                self._tp_n_heads,
                self.eps,
                swa_metadata.block_size,
                False,
                self.kv_mxfp8,
                True,
                False,
            )

        latent: torch.Tensor | None = None
        if compressor is not None:
            assert kv_score is not None
            q, latent = maybe_execute_in_parallel(
                project_query_and_cache_kv,
                lambda: compressor(kv_score, positions),
                self.ln_events[0],
                self.ln_events[1],
                aux_stream,
            )
        else:
            q = project_query_and_cache_kv()

        def prepare_indexer():
            if indexer is None:
                return None, None, None
            return indexer(
                qr,
                latent,
                indexer_weights,
                positions,
                self.indexer_rotary_emb,
                qr_scale,
                cache_latent=latent,
                cache_positions=positions,
                precomputed_index_q=precomputed_index_q,
            )

        if compressor is not None:
            indexer_result, _ = maybe_execute_in_parallel(
                prepare_indexer,
                lambda: compressor.insert_cache(latent, positions, self.rotary_emb),
                self.ln_events[0],
                self.ln_events[1],
                aux_stream,
            )
        else:
            indexer_result = prepare_indexer()
        index_q, index_q_scale, index_weights_out = indexer_result

        self._sparse_indexer_and_attn(
            hidden_states,
            index_q,
            index_q_scale,
            index_weights_out,
            q,
            kv,
            positions,
            attn_out,
        )
        return self._o_proj_tp_sliced(attn_out)
