# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM-native Mistral Large 5 (ML5) model implementation for NVIDIA GPUs.

Implements ML5's hybrid architecture purely on vLLM's modeling, attention,
linear-attention, MoE, and quantization stacks:

- 3-stream wide residual connections (`WideResidualConnection` / `WideResidualReadout`)
  with fused write + next-read + RMSNorm + MXFP8 input quantization.
- Hybrid GDP linear-attention (`MistralGDPAttention`) and DSA sparse MQA
  (`MistralSparseMQAAttention` + `MistralLarge5Indexer`) blocks.
- Clamped squared-ReLU dense FFNs (`ClampedReLU2FeedForward`) and shortcut
  latent MoE (`MistralLatentMoE`) blocks.
- Consolidated Mistral sublayer weight loading with on-the-fly BF16 +
  `qscale_weight` -> MXFP8 + UE8M0 conversion.
- Multimodal Pixtral wrapper (`MistralLarge5ForConditionalGeneration`).
"""

from collections.abc import Callable, Iterable, Sequence
import math
import os
from typing import ClassVar, cast
import weakref

import regex as re
import torch
from torch import nn
from transformers import PreTrainedConfig

import vllm.envs as envs
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.config import RoutedScaleMode
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_VALUE_DTYPE,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    HasInnerState,
    IsHybrid,
    MixtureOfExperts,
    SupportsMambaPrefixCaching,
    SupportsPP,
)
from vllm.model_executor.models.pixtral import (
    PixtralDummyInputsBuilder,
    PixtralForConditionalGeneration,
    PixtralMultiModalProcessor,
    PixtralProcessingInfo,
    VisionLanguageAdapter,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    make_layers,
    maybe_prefix,
)
from vllm.models.mistral.common.layer_pattern import (
    MistralLarge5LayerSpec,
    blocks_of_sublayers,
    get_ml5_layer_specs,
)
from vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual import (
    _get_or_create_workspace,
    _roce_wide_residual_finish_fake,
    is_fused_allreduce_wide_residual_enabled,
    warmup_fused_allreduce_wide_residual,
)
from vllm.models.mistral.mistral_large5.nvidia.gdp import MistralGDPAttention
from vllm.models.mistral.mistral_large5.nvidia.indexer import (
    packed_hybrid_block_size,
)
from vllm.models.mistral.mistral_large5.nvidia.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral_large5.nvidia.moe import (
    ENV_FFN_OWN_SLICE_DENSE,
    ENV_FFN_OWN_SLICE_OVERLAP,
    ENV_FUSED_GATHER_DOWN_GATE,
    MistralLatentMoE,
    _get_shared_overlap_stream,
    is_ffn_own_slice_dense_enabled,
    is_ffn_own_slice_overlap_enabled,
    is_fused_gather_down_gate_enabled,
    is_up_proj_shard_enabled,
)
from vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts import (
    ML5_MXFP4_MOE_METHODS,
)
from vllm.models.mistral.mistral_large5.nvidia.routed_moe_overlap import (
    RoutedMoEOverlap,
    make_routed_moe_stream,
)
from vllm.models.mistral.mistral_large5.nvidia.sp_residual import (
    LocalPrologue,
    SPResidual,
    gather_mxfp8,
    make_sp_residual,
    maybe_scatter_sublayer,
    sp_residual_ops,
    sp_shard,
)
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
    MistralSparseMQAAttention,
)
from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
    WideRead,
    WideReadResult,
    WideResidualConnection,
    WideResidualReadout,
    wide_reads,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import _encode_layer_name, direct_register_custom_op

logger = init_logger(__name__)

ENV_MIXER_AR_OVERLAP = "VLLM_MISTRAL5_MIXER_AR_OVERLAP"
ENV_MIXER_WR_SPLIT_OVERLAP = "VLLM_MISTRAL5_MIXER_WR_SPLIT_OVERLAP"
ENV_DECODE_SPLIT_AG_MIXER_OVERLAP = "VLLM_MISTRAL5_DECODE_SPLIT_AG_MIXER_OVERLAP"
ENV_DECODE_A1_SCHEDULE = "VLLM_MISTRAL5_DECODE_A1_SCHEDULE"
ENV_DECODE_A1_GDP_OVERLAP = "VLLM_MISTRAL5_DECODE_A1_GDP_OVERLAP"
ENV_DECODE_A1_W2_OVERLAP = "VLLM_MISTRAL5_DECODE_A1_W2_OVERLAP"
ENV_DECODE_A1_DSA_W2_OVERLAP = "VLLM_MISTRAL5_DECODE_A1_DSA_W2_OVERLAP"
ENV_DECODE_A2_EARLY_W1 = "VLLM_MISTRAL5_DECODE_A2_EARLY_W1"
ENV_DECODE_A2_GDP_EARLY_W1 = "VLLM_MISTRAL5_DECODE_A2_GDP_EARLY_W1"
ENV_DECODE_A2_DSA_EARLY_W1 = "VLLM_MISTRAL5_DECODE_A2_DSA_EARLY_W1"
_MIXER_AR_OVERLAP_FALSY = frozenset(("", "0", "false", "no", "off"))
_MIXER_AR_OVERLAP_MAX_TOKENS = 32


def is_mixer_ar_overlap_enabled() -> bool:
    """Whether `VLLM_MISTRAL5_MIXER_AR_OVERLAP` opts into overlapping mixer AR."""
    raw = os.getenv(ENV_MIXER_AR_OVERLAP)
    if raw is None:
        return False
    return raw.strip().lower() not in _MIXER_AR_OVERLAP_FALSY


def is_mixer_wr_split_overlap_enabled() -> bool:
    """Whether `VLLM_MISTRAL5_MIXER_WR_SPLIT_OVERLAP` overlaps the mixer
    wide-residual RoCE all-reduce with `gate + down_proj + humming` on a single
    CUDA stream during DECODE (`M <= max_tokens`)."""
    raw = os.getenv(ENV_MIXER_WR_SPLIT_OVERLAP)
    if raw is None:
        return False
    return raw.strip().lower() not in _MIXER_AR_OVERLAP_FALSY


def is_decode_split_ag_mixer_overlap_enabled() -> bool:
    """Whether `VLLM_MISTRAL5_DECODE_SPLIT_AG_MIXER_OVERLAP` overlaps BOTH:
    (1) pre-mixer sharded `down+gate[+wq_b]` packed RoCE AG behind GDP/qkv_proj,
    and (2) post-mixer wide-residual RoCE AR behind Humming MoE on a single CUDA
    stream during DECODE (`M <= max_tokens`), keeping 1/8 sharded `down+gate`."""
    raw = os.getenv(ENV_DECODE_SPLIT_AG_MIXER_OVERLAP)
    if raw is None:
        return False
    return raw.strip().lower() not in _MIXER_AR_OVERLAP_FALSY


def is_decode_a1_schedule_enabled() -> bool:
    """Whether `VLLM_MISTRAL5_DECODE_A1_SCHEDULE` (default OFF) enables the A1
    dual-stream schedule on top of `VLLM_MISTRAL5_DECODE_SPLIT_AG_MIXER_OVERLAP`:
    (a) overlap GDP `roce_ag_down_gate_finish` + routing + alignment on `cur`
        (RoCE-first) with GDP tail (decay/beta, conv1d, recurrence, o_norm,
        o_proj) on the shared side stream after `wqkv_gate`, and
    (b) overlap mixer `roce_wide_residual_finish` on `cur` (RoCE-first) with
        MoE `w2` (`w2_zero_skip` or Humming `w2` + weighted sum) on the shared
        side stream after `w1`.

    Bit-exact (0 differing bits), keeps all RoCE collectives and split
    start/finish pairs on `cur`, preserves exclusive split reservations, and
    joins `side -> cur` before every subsequent collective.
    """
    raw = os.getenv(ENV_DECODE_A1_SCHEDULE)
    if raw is None:
        return False
    return raw.strip().lower() not in _MIXER_AR_OVERLAP_FALSY


def is_decode_a1_gdp_overlap_enabled() -> bool:
    """Part (a) sub-flag: defaults to `is_decode_a1_schedule_enabled()` when
    unset; set `VLLM_MISTRAL5_DECODE_A1_GDP_OVERLAP=0` to ablate (b) alone."""
    if not is_decode_a1_schedule_enabled():
        return False
    raw = os.getenv(ENV_DECODE_A1_GDP_OVERLAP)
    if raw is None:
        return True
    return raw.strip().lower() not in _MIXER_AR_OVERLAP_FALSY


def is_decode_a1_w2_overlap_enabled() -> bool:
    """Part (b) sub-flag: defaults to `is_decode_a1_schedule_enabled()` when
    unset; set `VLLM_MISTRAL5_DECODE_A1_W2_OVERLAP=0` to ablate (a) alone."""
    if not is_decode_a1_schedule_enabled():
        return False
    raw = os.getenv(ENV_DECODE_A1_W2_OVERLAP)
    if raw is None:
        return True
    return raw.strip().lower() not in _MIXER_AR_OVERLAP_FALSY


def is_decode_a1_dsa_w2_overlap_enabled() -> bool:
    """Opt-in sub-flag for Part (b) on DSA+MoE layers (default OFF).

    On 8 Sparks, overlapping the 10.5 us mixer wide-residual finish with
    bandwidth-saturated `w2_zero_skip` does not pay on DSA+MoE layers (-15 to
    +10 us in `logs/k3-3.log`), so Part (b) is enabled by default on GDP+MoE
    layers only (`isinstance(self.self_attn, MistralGDPAttention)` — identical
    layer-type decision on every TP rank). Set
    `VLLM_MISTRAL5_DECODE_A1_DSA_W2_OVERLAP=1` to force Part (b) on DSA layers.
    """
    if not is_decode_a1_w2_overlap_enabled():
        return False
    raw = os.getenv(ENV_DECODE_A1_DSA_W2_OVERLAP)
    if raw is None:
        return False
    return raw.strip().lower() not in _MIXER_AR_OVERLAP_FALSY


def is_decode_a2_early_w1_enabled() -> bool:
    """Whether `VLLM_MISTRAL5_DECODE_A2_EARLY_W1=1` (default OFF) enables the
    unified A2 Early-W1 decode schedule across all 36 MoE layers on top of
    `VLLM_MISTRAL5_DECODE_SPLIT_AG_MIXER_OVERLAP=1`:
    - On the 24 GDP+MoE layers: overlaps `ag_finish + topk + align + humming w1`
      on `cur` (RoCE-first) with the entire GDP tail (`decay_beta`, `conv1d`,
      low-BW FP32 recurrence, `o_norm`, `o_proj`) on `side`, joins before
      `wr_start`, then runs `w2` (`w2_zero_skip` / Humming `w2`) cleanly on
      `cur` to hide the mixer wide-residual before `wr_finish`.
    - On the 12 DSA+MoE layers: moves `wk_weights_proj + k_norm_cache_write`
      before `ag_finish` (extending pre-AG flight from ~25.5 us to ~35.3 us),
      then overlaps DSA indexer scoring + top-K (including the 10 us memset
      gap and long-ctx `key_split` AG) + SparseMQA attention on `cur`
      (RoCE-safe) with MoE `topk + align + humming w1` on `side` using
      dedicated non-workspace-manager scratch buffers (zero aliasing with
      `persistent_topk`), joins before uncontended `o_proj -> wr_start -> w2 ->
      wr_finish`.

    Bit-exact (0 differing bits), keeps all RoCE collectives on `cur`,
    preserves exclusive split reservations, and disables A1 Part (b) contention.
    """
    raw = os.getenv(ENV_DECODE_A2_EARLY_W1)
    if raw is None:
        return False
    return raw.strip().lower() not in _MIXER_AR_OVERLAP_FALSY


def is_decode_a2_gdp_early_w1_enabled() -> bool:
    """Sub-flag for the 24 GDP+MoE layers under A2 Early-W1; defaults to
    `is_decode_a2_early_w1_enabled()` when unset (`=0` ablates DSA alone)."""
    if not is_decode_a2_early_w1_enabled():
        return False
    raw = os.getenv(ENV_DECODE_A2_GDP_EARLY_W1)
    if raw is None:
        return True
    return raw.strip().lower() not in _MIXER_AR_OVERLAP_FALSY


def is_decode_a2_dsa_early_w1_enabled() -> bool:
    """Sub-flag for the 12 DSA+MoE layers under A2 Early-W1; defaults to
    `is_decode_a2_early_w1_enabled()` when unset (`=0` ablates GDP alone)."""
    if not is_decode_a2_early_w1_enabled():
        return False
    raw = os.getenv(ENV_DECODE_A2_DSA_EARLY_W1)
    if raw is None:
        return True
    return raw.strip().lower() not in _MIXER_AR_OVERLAP_FALSY


def _mixer_ar_overlap_max_tokens() -> int:
    raw = os.getenv("VLLM_ROCENANTE_FUSED_WIDE_MAX_TOKENS")
    if not raw or not raw.strip():
        return _MIXER_AR_OVERLAP_MAX_TOKENS
    return max(0, min(_MIXER_AR_OVERLAP_MAX_TOKENS, int(raw)))


class _MixerArOverlap:
    """Overlap one MoE block's mixer wide-residual RoCE all-reduce with its
    `gate` + `routed_expert_down_proj` on `_SHARED_OVERLAP_STREAM`.

    Split into two `direct_register_custom_op` ops (`fork` before
    `connection.write_and_read`, `run_join` after it) so that:
    - `connection.write_and_read` is ALWAYS enqueued first on the current stream
      (RoCE-first ordering prevents CTA starvation and inter-rank skew).
    - `torch.compile` traces a single graph for all `M` without graph breaks
      and cannot reorder `fork` past `write_and_read` or `run_join` before it.
    - Both ops sit inside the same CUDA graph segment (after `self_attn`'s
      splitting op and before `self.mlp.experts`).
    """

    def __init__(
        self,
        mlp: MistralLatentMoE,
        side_stream: torch.cuda.Stream,
        max_tokens: int,
        key: str,
    ) -> None:
        self.mlp = mlp
        self.side_stream = side_stream
        self.max_tokens = max_tokens
        self.key = key
        self.fork_event = torch.cuda.Event()
        self.join_event = torch.cuda.Event()
        self._forked = False

    def fork(self, shortcut: torch.Tensor) -> None:
        num_tokens = shortcut.shape[0]
        if 0 < num_tokens <= self.max_tokens:
            cur = torch.cuda.current_stream(shortcut.device)
            self.fork_event.record(cur)
            self.side_stream.wait_event(self.fork_event)
            self._forked = True
        else:
            self._forked = False

    def run_join(
        self,
        shortcut: torch.Tensor,
        quant_data: torch.Tensor | None,
        quant_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        down_in: torch.Tensor | QuantizedActivation
        if quant_data is not None:
            assert quant_scale is not None, "MXFP8 data without scale"
            down_in = QuantizedActivation(
                data=quant_data,
                scale=quant_scale,
                orig_dtype=shortcut.dtype,
                orig_shape=shortcut.shape,
                quant_key=kMxfp8Dynamic,
            )
        else:
            down_in = shortcut

        if not self._forked:
            router_logits, _ = self.mlp.gate(shortcut)
            routed_input, _ = self.mlp.routed_expert_down_proj(down_in)
            return routed_input, router_logits

        self._forked = False
        cur = torch.cuda.current_stream(shortcut.device)
        shortcut.record_stream(self.side_stream)
        if quant_data is not None:
            quant_data.record_stream(self.side_stream)
            assert quant_scale is not None
            quant_scale.record_stream(self.side_stream)

        with torch.cuda.stream(self.side_stream):
            router_logits, _ = self.mlp.gate(shortcut)
            routed_input, _ = self.mlp.routed_expert_down_proj(down_in)

        self.join_event.record(self.side_stream)
        cur.wait_event(self.join_event)
        router_logits.record_stream(cur)
        routed_input.record_stream(cur)
        return routed_input, router_logits


_MIXER_AR_OVERLAP_REGISTRY: weakref.WeakValueDictionary[str, _MixerArOverlap] = (
    weakref.WeakValueDictionary()
)


def _get_mixer_ar_overlap(layer_key: str) -> _MixerArOverlap:
    overlap = _MIXER_AR_OVERLAP_REGISTRY.get(layer_key)
    assert overlap is not None, f"Missing mixer AR overlap state for {layer_key}"
    return overlap


def _mistral_large5_mixer_ar_overlap_fork(
    shortcut: torch.Tensor,
    mixer_output: torch.Tensor,
    layer_key: str,
) -> torch.Tensor:
    """Record the fork event on `cur` before the mixer wide-residual all-reduce.

    `mixer_output` is declared mutated (without writing it) so `torch.compile`
    / Inductor orders this op after `self_attn` and strictly before
    `connection.write_and_read` consumes `mixer_output`.
    """
    _get_mixer_ar_overlap(layer_key).fork(shortcut)
    return shortcut.new_empty(0)


def _mistral_large5_mixer_ar_overlap_fork_fake(
    shortcut: torch.Tensor,
    mixer_output: torch.Tensor,
    layer_key: str,
) -> torch.Tensor:
    return shortcut.new_empty(0)


def _mistral_large5_mixer_ar_overlap_run_join(
    token: torch.Tensor,
    shortcut: torch.Tensor,
    quant_data: torch.Tensor | None,
    quant_scale: torch.Tensor | None,
    after: torch.Tensor,
    layer_key: str,
    latent_size: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch `gate` + `routed_expert_down_proj` on the side stream after the
    mixer wide-residual all-reduce has been enqueued on `cur`, then join back.

    `after` (`residual_streams` returned by `connection.write_and_read`) orders
    this op strictly after the RoCE all-reduce launch; `shortcut`, `quant_data`,
    and `quant_scale` keep those buffers live across the side-stream read.
    """
    return _get_mixer_ar_overlap(layer_key).run_join(shortcut, quant_data, quant_scale)


def _mistral_large5_mixer_ar_overlap_run_join_fake(
    token: torch.Tensor,
    shortcut: torch.Tensor,
    quant_data: torch.Tensor | None,
    quant_scale: torch.Tensor | None,
    after: torch.Tensor,
    layer_key: str,
    latent_size: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    routed_input = shortcut.new_empty((*shortcut.shape[:-1], latent_size))
    router_logits = shortcut.new_empty(
        (*shortcut.shape[:-1], num_experts), dtype=torch.float32
    )
    return routed_input, router_logits


direct_register_custom_op(
    op_name="mistral_large5_mixer_ar_overlap_fork",
    op_func=_mistral_large5_mixer_ar_overlap_fork,
    mutates_args=["mixer_output"],
    fake_impl=_mistral_large5_mixer_ar_overlap_fork_fake,
)
direct_register_custom_op(
    op_name="mistral_large5_mixer_ar_overlap_run_join",
    op_func=_mistral_large5_mixer_ar_overlap_run_join,
    fake_impl=_mistral_large5_mixer_ar_overlap_run_join_fake,
)


class _A1ScheduleOverlap:
    """A1 dual-stream decode schedule for `VLLM_MISTRAL5_DECODE_A1_SCHEDULE=1`.

    Keeps ALL RoCE collectives and split start/finish pairs on the main capture
    stream `cur` (RoCE-first launch ordering) while running pure local disjoint
    compute on `_SHARED_OVERLAP_STREAM` (`side`):

    - Part (a) [GDP+MoE, after `wqkv_gate`]:
        `cur` (FIRST):  `roce_ag_down_gate_finish` -> `router.select_experts`
                        -> `prepare_humming_moe_kwargs` (when align is needed)
        `side` (SECOND): `self_attn.forward_after_wqkv_gate(qkv_gate, normed)`
                         (decay/beta, conv1d, recurrence, o_norm, o_proj with
                         `reduce_results=False`, zero collectives)
        Join `side -> cur` strictly before `wide_residual_start`.

    - Part (b) [all MoE layers, after `wide_residual_start` + `w1`]:
        `cur` (FIRST):  `roce_wide_residual_finish` (8 CTAs; advances epoch and
                        releases `rt._split_owner = None`)
        `side` (SECOND): `humming.run_w2_stage` (`ml5_mxfp4_w2_zero_skip` or
                         Humming `w2` + `moe_fused_mul_sum`, zero collectives)
        Join `side -> cur` strictly before returning to `MistralLatentMoE`
        (strictly before the next latent AR collective / `shared_experts`).
    """

    def __init__(
        self,
        *,
        self_attn: MistralGDPAttention | MistralSparseMQAAttention,
        mlp: MistralLatentMoE,
        side_stream: torch.cuda.Stream,
        max_tokens: int,
        top_k: int,
        key: str,
        enable_gdp_overlap: bool,
        enable_w2_overlap: bool,
    ) -> None:
        self.self_attn = self_attn
        self.mlp = mlp
        self.side_stream = side_stream
        self.max_tokens = max_tokens
        self.top_k = top_k
        self.key = key
        self.enable_gdp_overlap = enable_gdp_overlap
        self.enable_w2_overlap = enable_w2_overlap
        self.gdp_fork_event = torch.cuda.Event()
        self.gdp_join_event = torch.cuda.Event()
        self.w2_fork_event = torch.cuda.Event()
        self.w2_join_event = torch.cuda.Event()
        # Holds `(id(topk_ids), topk_ids, pre_moe_kwargs)` across
        # `wide_residual_start` between Part (a) and Part (b) so alignment
        # buffers stay pinned and cannot be consumed by a mismatched call.
        self._pending_pre_route: tuple[int, torch.Tensor, object | None] | None = None
        self._humming_ctx: tuple[object, ...] | None = None
        self._humming_checked = False

    def clear_pending(self) -> None:
        self._pending_pre_route = None

    def _resolve_humming_ctx(self) -> tuple[object, ...] | None:
        """Lazily resolve and validate the Humming NoDPEP modular MoE context.

        Only caches once `moe_kernel` is attached after weight loading; returns
        `None` cleanly for any non-Humming / EP / DP / PCP / LoRA / padded
        configuration so callers fall back to the exact unsplit path.
        """
        if self._humming_checked:
            return self._humming_ctx
        runner = self.mlp.experts
        routed_experts = getattr(runner, "routed_experts", None)
        quant_method = getattr(routed_experts, "quant_method", None)
        moe_kernel = getattr(quant_method, "moe_kernel", None)
        if moe_kernel is None:
            # Weights / kernels not finalized yet; retry on next call.
            return None

        from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
            HummingIndexedExperts,
        )
        from vllm.model_executor.layers.fused_moe.modular_kernel import (
            FusedMoEKernelModularImpl,
        )
        from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
            MoEPrepareAndFinalizeNoDPEPModular,
        )
        from vllm.model_executor.layers.fused_moe.router.zero_expert_router import (
            ZeroExpertRouter,
        )
        from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
            TopKWeightAndReduceNoOP,
        )

        self._humming_checked = True
        w1 = getattr(
            routed_experts,
            "w13_weight_triton",
            getattr(routed_experts, "w13_weight", None),
        )
        w2 = getattr(
            routed_experts,
            "w2_weight_triton",
            getattr(routed_experts, "w2_weight", None),
        )
        moe_cfg = runner.moe_config
        if (
            moe_kernel.is_monolithic
            or not isinstance(moe_kernel.impl, FusedMoEKernelModularImpl)
            or not isinstance(moe_kernel.fused_experts, HummingIndexedExperts)
            or not isinstance(
                moe_kernel.prepare_finalize, MoEPrepareAndFinalizeNoDPEPModular
            )
            or moe_kernel.prepare_finalize.supports_async()
            or not moe_kernel.fused_experts.expects_unquantized_inputs
            or not isinstance(
                moe_kernel.fused_experts.finalize_weight_and_reduce_impl(),
                TopKWeightAndReduceNoOP,
            )
            or not moe_cfg.skip_final_all_reduce
            or moe_cfg.dp_size != 1
            or moe_cfg.pcp_size != 1
            or moe_cfg.use_ep
            or moe_cfg.is_sequence_parallel
            or moe_cfg.use_deferred_moe_finalize
            or moe_cfg.is_lora_enabled
            or quant_method.has_unpadded_output
            or routed_experts.expert_map is not None
            or getattr(routed_experts, "routing_sink", None) is not None
            or getattr(runner, "routed_input_transform", None) is not None
            or getattr(runner, "routed_output_transform", None) is not None
            or getattr(runner, "_shared_experts", None) is not None
            or getattr(routed_experts, "apply_router_weight_on_input", False)
            or runner.routed_scale_mode is not RoutedScaleMode.ROUTER
            or isinstance(runner.router, ZeroExpertRouter)
            or getattr(moe_kernel.fused_experts, "_lora_context", None) is not None
            or quant_method.topk_indices_dtype not in (None, torch.int32)
            or not isinstance(w1, torch.Tensor)
            or not isinstance(w2, torch.Tensor)
        ):
            self._humming_ctx = None
            return None

        self._humming_ctx = (
            runner,
            routed_experts,
            quant_method,
            moe_kernel,
            moe_kernel.fused_experts,
            w1,
            w2,
        )
        return self._humming_ctx

    def run_gdp_ag_overlap(
        self,
        qkv_gate: torch.Tensor,
        normed: torch.Tensor,
        down_slice: torch.Tensor,
        gate_slice: torch.Tensor,
        split_token: torch.Tensor,
        tp_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Part (a): overlap GDP `ag_finish + topk + align` (cur, RoCE-first)
        with GDP tail (side) after `wqkv_gate`, joining before `wr_start`."""
        self.clear_pending()
        assert isinstance(self.self_attn, MistralGDPAttention)
        num_tokens = qkv_gate.shape[0]
        ctx = self._resolve_humming_ctx()
        fwd_ctx = get_forward_context() if is_forward_context_available() else None
        can_overlap = (
            self.enable_gdp_overlap
            and 0 < num_tokens <= self.max_tokens
            and ctx is not None
            and fwd_ctx is not None
            and fwd_ctx.attn_metadata is not None
            and fwd_ctx.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
            and not getattr(self.self_attn.o_proj, "reduce_results", True)
        )
        if not can_overlap:
            mixer_output = self.self_attn.forward_after_wqkv_gate(
                qkv_gate, normed, direct_core=False
            )
            routed_input, router_logits = (
                torch.ops.vllm.mistral_large5_roce_ag_down_gate_finish(
                    down_slice, gate_slice, tp_size, split_token, mixer_output
                )
            )
            dummy_weights = router_logits.new_empty(
                (num_tokens, self.top_k), dtype=torch.float32
            )
            dummy_ids = router_logits.new_empty(
                (num_tokens, self.top_k), dtype=torch.int32
            )
            return mixer_output, routed_input, router_logits, dummy_weights, dummy_ids

        runner, _re, quant_method, _mk, humming, w1, _w2 = ctx
        cur = torch.cuda.current_stream(qkv_gate.device)
        self.gdp_fork_event.record(cur)
        self.side_stream.wait_event(self.gdp_fork_event)
        qkv_gate.record_stream(self.side_stream)
        normed.record_stream(self.side_stream)

        # RoCE-first on `cur`: finishes AG on the same capture stream as start,
        # releases `rt._split_owner = None`, and runs topk + align (~9.5 us
        # total, 1-6 CTAs) before the heavier GDP tail launches on `side`.
        # If `ag_finish` raises, nothing is launched on `side`.
        routed_input, router_logits = (
            torch.ops.vllm.mistral_large5_roce_ag_down_gate_finish(
                down_slice, gate_slice, tp_size, split_token, qkv_gate
            )
        )
        topk_weights, topk_ids = runner.router.select_experts(
            hidden_states=routed_input,
            router_logits=router_logits,
            topk_indices_dtype=quant_method.topk_indices_dtype,
        )
        pre_moe_kwargs = None
        if (
            routed_input.shape[-1] == runner.moe_config.hidden_dim
            and humming.needs_moe_align(
                hidden_states=routed_input,
                w1=w1,
                topk_ids=topk_ids,
                expert_map=None,
                a1q_scale=None,
                output_dtype=routed_input.dtype,
                output_hidden_dim=humming.output_hidden_dim(routed_input.size(-1)),
            )
        ):
            pre_moe_kwargs = humming.prepare_humming_moe_kwargs(
                topk_ids=topk_ids,
                expert_map=None,
                expert_tokens_meta=None,
            )

        # Pure local GDP tail on `side` (`o_proj.reduce_results == False`).
        try:
            with torch.cuda.stream(self.side_stream):
                mixer_output = self.self_attn.forward_after_wqkv_gate(
                    qkv_gate, normed, direct_core=True
                )
        finally:
            self.gdp_join_event.record(self.side_stream)
            cur.wait_event(self.gdp_join_event)
        mixer_output.record_stream(cur)

        self._pending_pre_route = (id(topk_ids), topk_ids, pre_moe_kwargs)
        return mixer_output, routed_input, router_logits, topk_weights, topk_ids

    def run_moe_wr_overlap(
        self,
        streams: torch.Tensor,
        update: torch.Tensor,
        write_logit: torch.Tensor,
        retention_logit: torch.Tensor,
        max_forget: float,
        read_logit: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        store_normed: bool,
        quantize: bool,
        split_token: torch.Tensor,
        routed_input: torch.Tensor,
        router_logits: torch.Tensor,
        pre_topk_weights: torch.Tensor | None,
        pre_topk_ids: torch.Tensor | None,
        overlap_w2: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Part (b): run `w1` on `cur`, then overlap `roce_wide_residual_finish`
        (cur, RoCE-first) with `w2` (`w2_zero_skip` or Humming `w2` + mul_sum)
        on `side`, joining before returning."""
        pending = self._pending_pre_route
        self._pending_pre_route = None
        ctx = self._resolve_humming_ctx()
        num_tokens = routed_input.shape[0]
        if (
            ctx is None
            or num_tokens <= 0
            or num_tokens > self.max_tokens
            or routed_input.shape[-1] != ctx[0].moe_config.hidden_dim
        ):
            routed_output = self.mlp.experts(routed_input, router_logits)
            new_streams, out1, q1, scales1 = (
                torch.ops.vllm.mistral_large5_roce_wide_residual_finish(
                    streams,
                    update,
                    write_logit,
                    retention_logit,
                    max_forget,
                    read_logit,
                    norm_weight,
                    eps,
                    store_normed,
                    quantize,
                    split_token,
                    routed_output,
                )
            )
            return new_streams, out1, q1, scales1, routed_output

        runner, routed_experts, quant_method, moe_kernel, humming, w1, w2 = ctx
        use_pre_route = (
            pending is not None
            and pre_topk_ids is not None
            and pre_topk_weights is not None
            and (
                (pending[0] == id(pre_topk_ids) and pending[1] is pre_topk_ids)
                or (
                    hasattr(pending[1], "data_ptr")
                    and hasattr(pre_topk_ids, "data_ptr")
                    and pending[1].data_ptr() == pre_topk_ids.data_ptr()
                    and pending[1].shape == pre_topk_ids.shape
                    and pending[1].dtype == pre_topk_ids.dtype
                )
            )
        )
        if use_pre_route:
            assert pre_topk_weights is not None and pre_topk_ids is not None
            topk_weights = pre_topk_weights
            topk_ids = pre_topk_ids
            pre_moe_kwargs = pending[2]
        else:
            topk_weights, topk_ids = runner.router.select_experts(
                hidden_states=routed_input,
                router_logits=router_logits,
                topk_indices_dtype=quant_method.topk_indices_dtype,
            )
            pre_moe_kwargs = None

        _, m_full, n_inter, k_hid, top_k = humming.moe_problem_size(
            routed_input, w1, w2, topk_ids
        )
        local_num_experts = w1.shape[0]
        global_num_experts = routed_experts.global_num_experts
        if global_num_experts == -1:
            global_num_experts = local_num_experts
        out_hidden_dim = humming.output_hidden_dim(routed_input.size(-1))

        # Match `FusedMoEKernelModularImpl._allocate_buffers` (`modular_kernel.py`):
        #   workspace13 (common_workspace): `quanted_down_input` (w1 -> w2)
        #   workspace2 (disjoint storage):  `gate_up_output` (unfused w1 only)
        #                                   and `down_output` (Humming w2 -> mul_sum)
        #   routed_output (fresh tensor):   disjoint from workspace13 & workspace2
        workspace13, workspace2, fused_out, fused_out_is_specialized = (
            moe_kernel.impl._allocate_buffers(
                out_dtype=routed_input.dtype,
                device=routed_input.device,
                M_chunk=m_full,
                M_full=m_full,
                N=n_inter,
                K=k_hid,
                top_k=top_k,
                global_num_experts=global_num_experts,
                local_num_experts=local_num_experts,
                expert_tokens_meta=None,
                activation=routed_experts.activation,
            )
        )
        assert not fused_out_is_specialized, (
            "A1 schedule requires non-specialized NoDPEP output allocation"
        )
        del fused_out

        # Stage 1 on `cur`: Humming `w1` (~140 us) runs while the mixer wide-
        # residual wire (~35-55 us) arrives in flight.
        w2_state = humming.run_w1_stage(
            hidden_states=routed_input,
            w1=w1,
            topk_ids=topk_ids,
            activation=routed_experts.activation,
            expert_map=None,
            a1q_scale=None,
            workspace13=workspace13,
            workspace2=workspace2,
            expert_tokens_meta=None,
            output_dtype=routed_input.dtype,
            output_hidden_dim=out_hidden_dim,
            output_is_contiguous=True,
            precomputed_moe_kwargs=pre_moe_kwargs,
        )

        if not overlap_w2:
            routed_output = routed_input.new_empty(
                (*routed_input.shape[:-1], out_hidden_dim)
            )
            humming.run_w2_stage(
                w2_state=w2_state,
                output=routed_output,
                w2=w2,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                expert_map=None,
            )
            new_streams, out1, q1, scales1 = (
                torch.ops.vllm.mistral_large5_roce_wide_residual_finish(
                    streams,
                    update,
                    write_logit,
                    retention_logit,
                    max_forget,
                    read_logit,
                    norm_weight,
                    eps,
                    store_normed,
                    quantize,
                    split_token,
                    routed_output,
                )
            )
            return new_streams, out1, q1, scales1, routed_output

        # Stage 2 diamond overlap:
        #   1. Record fork `cur -> side` and pin every `w2` input tensor on `side`.
        #   2. Enqueue `roce_wide_residual_finish` on `cur` FIRST (RoCE-first,
        #      8 CTAs, ~10.5 us; advances epoch and releases `rt._split_owner`).
        #   3. Enqueue `w2` (`w2_zero_skip` ~57 us or Humming `w2` + mul_sum)
        #      on `side` SECOND (zero RoCE collectives).
        #   4. Join `side -> cur` strictly before returning (and strictly
        #      before the next latent AR collective / `shared_experts`).
        cur = torch.cuda.current_stream(routed_input.device)
        self.w2_fork_event.record(cur)
        self.side_stream.wait_event(self.w2_fork_event)
        humming.record_w2_state_streams(w2_state, self.side_stream)
        topk_ids.record_stream(self.side_stream)
        topk_weights.record_stream(self.side_stream)

        dep_w1 = w2_state["w2_input"]
        new_streams, out1, q1, scales1 = (
            torch.ops.vllm.mistral_large5_roce_wide_residual_finish(
                streams,
                update,
                write_logit,
                retention_logit,
                max_forget,
                read_logit,
                norm_weight,
                eps,
                store_normed,
                quantize,
                split_token,
                dep_w1,
            )
        )

        try:
            with torch.cuda.stream(self.side_stream):
                routed_output = routed_input.new_empty(
                    (*routed_input.shape[:-1], out_hidden_dim)
                )
                humming.run_w2_stage(
                    w2_state=w2_state,
                    output=routed_output,
                    w2=w2,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    expert_map=None,
                )
        finally:
            self.w2_join_event.record(self.side_stream)
            cur.wait_event(self.w2_join_event)
        routed_output.record_stream(cur)

        # Keep strong references to all side-stream inputs live past the join.
        del w2_state, pre_moe_kwargs
        return new_streams, out1, q1, scales1, routed_output


_A1_SCHEDULE_OVERLAP_REGISTRY: weakref.WeakValueDictionary[str, _A1ScheduleOverlap] = (
    weakref.WeakValueDictionary()
)


def _get_a1_schedule_overlap(layer_key: str) -> _A1ScheduleOverlap:
    overlap = _A1_SCHEDULE_OVERLAP_REGISTRY.get(layer_key)
    assert overlap is not None, f"Missing A1 schedule overlap state for {layer_key}"
    return overlap


def _mistral_large5_a1_gdp_ag_overlap(
    qkv_gate: torch.Tensor,
    normed: torch.Tensor,
    down_slice: torch.Tensor,
    gate_slice: torch.Tensor,
    split_token: torch.Tensor,
    tp_size: int,
    layer_key: str,
    hidden_size: int,
    num_experts: int,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del hidden_size, num_experts, top_k
    return _get_a1_schedule_overlap(layer_key).run_gdp_ag_overlap(
        qkv_gate, normed, down_slice, gate_slice, split_token, tp_size
    )


def _mistral_large5_a1_gdp_ag_overlap_fake(
    qkv_gate: torch.Tensor,
    normed: torch.Tensor,
    down_slice: torch.Tensor,
    gate_slice: torch.Tensor,
    split_token: torch.Tensor,
    tp_size: int,
    layer_key: str,
    hidden_size: int,
    num_experts: int,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del qkv_gate, split_token, layer_key
    m = down_slice.shape[0]
    mixer_output = normed.new_empty((m, hidden_size))
    routed_input = down_slice.new_empty((m, down_slice.shape[1] * tp_size))
    router_logits = gate_slice.new_empty((m, num_experts), dtype=torch.float32)
    topk_weights = gate_slice.new_empty((m, top_k), dtype=torch.float32)
    topk_ids = gate_slice.new_empty((m, top_k), dtype=torch.int32)
    return mixer_output, routed_input, router_logits, topk_weights, topk_ids


def _mistral_large5_a1_moe_wr_overlap(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    store_normed: bool,
    quantize: bool,
    split_token: torch.Tensor,
    routed_input: torch.Tensor,
    router_logits: torch.Tensor,
    pre_topk_weights: torch.Tensor | None,
    pre_topk_ids: torch.Tensor | None,
    layer_key: str,
    overlap_w2: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _get_a1_schedule_overlap(layer_key).run_moe_wr_overlap(
        streams,
        update,
        write_logit,
        retention_logit,
        max_forget,
        read_logit,
        norm_weight,
        eps,
        store_normed,
        quantize,
        split_token,
        routed_input,
        router_logits,
        pre_topk_weights,
        pre_topk_ids,
        overlap_w2,
    )


def _mistral_large5_a1_moe_wr_overlap_fake(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    store_normed: bool,
    quantize: bool,
    split_token: torch.Tensor,
    routed_input: torch.Tensor,
    router_logits: torch.Tensor,
    pre_topk_weights: torch.Tensor | None,
    pre_topk_ids: torch.Tensor | None,
    layer_key: str,
    overlap_w2: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del router_logits, pre_topk_weights, pre_topk_ids, layer_key, overlap_w2
    new_streams, out1, q1, scales1 = _roce_wide_residual_finish_fake(
        streams,
        update,
        write_logit,
        retention_logit,
        max_forget,
        read_logit,
        norm_weight,
        eps,
        store_normed,
        quantize,
        split_token,
        routed_input,
    )
    routed_output = routed_input.new_empty(routed_input.shape)
    return new_streams, out1, q1, scales1, routed_output


direct_register_custom_op(
    op_name="mistral_large5_a1_gdp_ag_overlap",
    op_func=_mistral_large5_a1_gdp_ag_overlap,
    fake_impl=_mistral_large5_a1_gdp_ag_overlap_fake,
)
direct_register_custom_op(
    op_name="mistral_large5_a1_moe_wr_overlap",
    op_func=_mistral_large5_a1_moe_wr_overlap,
    fake_impl=_mistral_large5_a1_moe_wr_overlap_fake,
)


def _allocate_disjoint_w1_buffers(
    humming: object,
    *,
    out_dtype: torch.dtype,
    device: torch.device,
    m_full: int,
    n_inter: int,
    k_hid: int,
    top_k: int,
    global_num_experts: int,
    local_num_experts: int,
    activation: object,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate Humming `workspace13` and `workspace2` directly via
    `torch.empty` instead of `current_workspace_manager().get_simultaneous`.

    Exact shape/dtype/backing-size match with
    `FusedMoEKernelModularImpl._allocate_buffers` (`modular_kernel.py`), while
    remaining 100% disjoint from `current_workspace_manager()` (used
    concurrently on `cur` by `persistent_topk` / `SparseAttnIndexer` during
    DSA A2 early-W1 overlap, and kept live across `wr_start` until
    `run_w2_stage` completes).
    """
    workspace_dtype = humming.workspace_dtype(out_dtype)  # type: ignore[attr-defined]
    workspace13_shape, workspace2_shape, fused_out_shape = (
        humming.workspace_shapes(  # type: ignore[attr-defined]
            m_full,
            n_inter,
            k_hid,
            top_k,
            global_num_experts,
            local_num_experts,
            None,
            activation,
        )
    )
    max_shape_size = max(
        1, math.prod(workspace13_shape), math.prod(fused_out_shape)
    )
    common_workspace = torch.empty(
        (max_shape_size,), dtype=workspace_dtype, device=device
    )
    workspace2 = torch.empty(
        workspace2_shape, dtype=workspace_dtype, device=device
    )
    w13_numel = math.prod(workspace13_shape)
    workspace13 = common_workspace[:w13_numel].view(workspace13_shape)
    return workspace13, workspace2


class _A2EarlyW1Overlap:
    """Unified A2 Early-W1 decode schedule (`VLLM_MISTRAL5_DECODE_A2_EARLY_W1=1`)
    across all 36 MoE layers (24 GDP+MoE + 12 DSA+MoE).

    Bit-exact (0 differing bits), keeps every RoCE collective and split
    start/finish pair strictly on `cur`, preserves exclusive split reservations,
    and avoids `current_workspace_manager()` aliasing by allocating tiny
    (~2 MB) decode `workspace13`/`workspace2` buffers via `torch.empty`:

    - GDP+MoE (24 layers):
        After `wqkv_gate`, fork `cur -> side`:
        `cur` (RoCE-first): `roce_ag_down_gate_finish` -> `select_experts` ->
                            `humming.run_w1_stage` (align + w1 + activation)
        `side` (local):     GDP tail (`decay_beta`, `conv1d`, low-BW FP32
                            recurrence, `o_norm`, `o_proj`, zero collectives)
        Join `side -> cur` before `wr_start`, then `humming.run_w2_stage`
        (`w2_zero_skip` / Humming `w2`) runs uncontended on `cur` while the
        mixer wide-residual is in flight, followed by `wr_finish`.

    - DSA+MoE (12 layers):
        Before `ag_finish`, `qkv_proj` + `indexer.prepare_k_and_weights`
        (`wk_weights_proj` + `k_norm_cache_write`) extend the pre-AG flight
        window from ~25.5 us to ~35.3 us. After `ag_finish` releases
        `rt._split_owner = None`, fork `cur -> side`:
        `cur` (RoCE-safe):  `indexer.finish_with_precomputed_k` (scoring +
                            10 us memset gap + `persistent_topk` + long-ctx
                            `key_split` AG) + `SparseMQA` attention (before
                            `o_proj`)
        `side` (local):     `select_experts` -> `humming.run_w1_stage` (align
                            + w1 + activation, dedicated disjoint scratch)
        Join `side -> cur` BEFORE `o_proj` (zero GEMV-vs-GEMV DRAM contention
        and zero `wr_start` starvation), then uncontended `o_proj -> wr_start
        -> humming.run_w2_stage -> wr_finish` on `cur`.
    """

    def __init__(
        self,
        *,
        self_attn: MistralGDPAttention | MistralSparseMQAAttention,
        mlp: MistralLatentMoE,
        side_stream: torch.cuda.Stream,
        max_tokens: int,
        top_k: int,
        key: str,
        enable_gdp_early_w1: bool,
        enable_dsa_early_w1: bool,
    ) -> None:
        self.self_attn = self_attn
        self.mlp = mlp
        self.side_stream = side_stream
        self.max_tokens = max_tokens
        self.top_k = top_k
        self.key = key
        self.enable_gdp_early_w1 = enable_gdp_early_w1
        self.enable_dsa_early_w1 = enable_dsa_early_w1
        self.fork_event = torch.cuda.Event()
        self.join_event = torch.cuda.Event()
        # Holds `(id(w2_token), w2_token, w2_state, out_hidden_dim)` across
        # `o_proj`/`wr_start` between `run_*_early_w1` and `run_moe_w2_only`
        # so all w1->w2 scratch buffers stay strongly referenced and pinned.
        self._pending_w2_state: (
            tuple[int, torch.Tensor, dict[str, object], int] | None
        ) = None
        self._humming_ctx: tuple[object, ...] | None = None
        self._humming_checked = False

    def clear_pending(self) -> None:
        self._pending_w2_state = None

    def _resolve_humming_ctx(self) -> tuple[object, ...] | None:
        return _A1ScheduleOverlap._resolve_humming_ctx(self)  # type: ignore[arg-type]

    def run_gdp_early_w1(
        self,
        qkv_gate: torch.Tensor,
        normed: torch.Tensor,
        down_slice: torch.Tensor,
        gate_slice: torch.Tensor,
        split_token: torch.Tensor,
        tp_size: int,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """GDP+MoE A2: overlap `ag_finish + topk + align + w1` (cur, RoCE-first)
        with GDP tail (side) after `wqkv_gate`, joining before `wr_start`."""
        self.clear_pending()
        assert isinstance(self.self_attn, MistralGDPAttention)
        num_tokens = qkv_gate.shape[0]
        ctx = self._resolve_humming_ctx()
        fwd_ctx = get_forward_context() if is_forward_context_available() else None
        can_overlap = (
            self.enable_gdp_early_w1
            and 0 < num_tokens <= self.max_tokens
            and ctx is not None
            and fwd_ctx is not None
            and fwd_ctx.attn_metadata is not None
            and fwd_ctx.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
            and not getattr(self.self_attn.o_proj, "reduce_results", True)
            and down_slice.shape[1] * tp_size == ctx[0].moe_config.hidden_dim  # type: ignore[attr-defined]
        )
        if not can_overlap:
            mixer_output = self.self_attn.forward_after_wqkv_gate(
                qkv_gate, normed, direct_core=False
            )
            routed_input, router_logits = (
                torch.ops.vllm.mistral_large5_roce_ag_down_gate_finish(
                    down_slice, gate_slice, tp_size, split_token, mixer_output
                )
            )
            dummy_weights = router_logits.new_empty(
                (num_tokens, self.top_k), dtype=torch.float32
            )
            dummy_ids = router_logits.new_empty(
                (num_tokens, self.top_k), dtype=torch.int32
            )
            dummy_tok = routed_input.new_empty((1,), dtype=torch.int8)
            return (
                mixer_output,
                routed_input,
                router_logits,
                dummy_weights,
                dummy_ids,
                dummy_tok,
            )

        runner, routed_experts, quant_method, _mk, humming, w1, w2 = ctx
        cur = torch.cuda.current_stream(qkv_gate.device)
        self.fork_event.record(cur)
        self.side_stream.wait_event(self.fork_event)
        qkv_gate.record_stream(self.side_stream)
        normed.record_stream(self.side_stream)

        # RoCE-first on `cur`: finish AG (releases `rt._split_owner = None`),
        # then run topk + align + humming w1 directly on `cur` while the
        # low-BW GDP tail runs concurrently on `side`. If `ag_finish` raises,
        # nothing is launched on `side`.
        routed_input, router_logits = (
            torch.ops.vllm.mistral_large5_roce_ag_down_gate_finish(
                down_slice, gate_slice, tp_size, split_token, qkv_gate
            )
        )
        topk_weights, topk_ids = runner.router.select_experts(  # type: ignore[attr-defined]
            hidden_states=routed_input,
            router_logits=router_logits,
            topk_indices_dtype=quant_method.topk_indices_dtype,  # type: ignore[attr-defined]
        )
        _, m_full, n_inter, k_hid, top_k = humming.moe_problem_size(  # type: ignore[attr-defined]
            routed_input, w1, w2, topk_ids
        )
        local_num_experts = w1.shape[0]  # type: ignore[attr-defined]
        global_num_experts = routed_experts.global_num_experts  # type: ignore[attr-defined]
        if global_num_experts == -1:
            global_num_experts = local_num_experts
        out_hidden_dim = humming.output_hidden_dim(routed_input.size(-1))  # type: ignore[attr-defined]
        workspace13, workspace2 = _allocate_disjoint_w1_buffers(
            humming,
            out_dtype=routed_input.dtype,
            device=routed_input.device,
            m_full=m_full,
            n_inter=n_inter,
            k_hid=k_hid,
            top_k=top_k,
            global_num_experts=global_num_experts,
            local_num_experts=local_num_experts,
            activation=routed_experts.activation,  # type: ignore[attr-defined]
        )
        w2_state = humming.run_w1_stage(  # type: ignore[attr-defined]
            hidden_states=routed_input,
            w1=w1,
            topk_ids=topk_ids,
            activation=routed_experts.activation,  # type: ignore[attr-defined]
            expert_map=None,
            a1q_scale=None,
            workspace13=workspace13,
            workspace2=workspace2,
            expert_tokens_meta=None,
            output_dtype=routed_input.dtype,
            output_hidden_dim=out_hidden_dim,
            output_is_contiguous=True,
            precomputed_moe_kwargs=None,
        )

        # Pure local GDP tail on `side` (`o_proj.reduce_results == False`).
        try:
            with torch.cuda.stream(self.side_stream):
                mixer_output = self.self_attn.forward_after_wqkv_gate(
                    qkv_gate, normed, direct_core=True
                )
        finally:
            self.join_event.record(self.side_stream)
            cur.wait_event(self.join_event)
        mixer_output.record_stream(cur)

        w2_token = routed_input.new_empty((1,), dtype=torch.int8)
        self._pending_w2_state = (id(w2_token), w2_token, w2_state, out_hidden_dim)
        return (
            mixer_output,
            routed_input,
            router_logits,
            topk_weights,
            topk_ids,
            w2_token,
        )

    def run_dsa_early_w1(
        self,
        qkv: torch.Tensor,
        linear_input: torch.Tensor,
        normed: torch.Tensor | None,
        precomputed_wqb_q: torch.Tensor | None,
        precomputed_indexer_weights: torch.Tensor | None,
        routed_input: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """DSA+MoE A2: overlap indexer + SparseMQA attention (cur, RoCE-safe)
        with MoE `topk + align + w1` (side, dedicated non-workspace-manager
        scratch), join BEFORE `o_proj`, then run uncontended `o_proj` on `cur`."""
        self.clear_pending()
        assert isinstance(self.self_attn, MistralSparseMQAAttention)
        num_tokens = qkv.shape[0]
        ctx = self._resolve_humming_ctx()
        fwd_ctx = get_forward_context() if is_forward_context_available() else None
        can_overlap = (
            self.enable_dsa_early_w1
            and 0 < num_tokens <= self.max_tokens
            and ctx is not None
            and fwd_ctx is not None
            and fwd_ctx.attn_metadata is not None
            and fwd_ctx.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
            and not getattr(self.self_attn.o_proj, "reduce_results", True)
            and routed_input.shape[-1] == ctx[0].moe_config.hidden_dim  # type: ignore[attr-defined]
        )
        if not can_overlap:
            mixer_output = self.self_attn.forward_after_qkv(
                qkv,
                linear_input,
                normed_hidden_states=normed,
                precomputed_wqb_q=precomputed_wqb_q,
                precomputed_indexer_weights=precomputed_indexer_weights,
            )
            dummy_weights = router_logits.new_empty(
                (num_tokens, self.top_k), dtype=torch.float32
            )
            dummy_ids = router_logits.new_empty(
                (num_tokens, self.top_k), dtype=torch.int32
            )
            dummy_tok = routed_input.new_empty((1,), dtype=torch.int8)
            return mixer_output, dummy_weights, dummy_ids, dummy_tok

        runner, routed_experts, quant_method, _mk, humming, w1, w2 = ctx
        cur = torch.cuda.current_stream(qkv.device)
        self.fork_event.record(cur)
        self.side_stream.wait_event(self.fork_event)
        routed_input.record_stream(self.side_stream)
        router_logits.record_stream(self.side_stream)

        # RoCE-first on `cur`: runs indexer scoring + top-K (including any
        # long-ctx `key_split` RoCE all-gather and the 10 us `persistent_topk`
        # memset barrier) + SparseMQA attention strictly on `cur`.
        attn_output = self.self_attn.forward_attn_without_oproj(
            qkv,
            linear_input,
            normed_hidden_states=normed,
            precomputed_wqb_q=precomputed_wqb_q,
            precomputed_indexer_weights=precomputed_indexer_weights,
        )

        # Pure local MoE `topk + align + w1` on `side` using dedicated
        # `torch.empty` scratch buffers (zero `current_workspace_manager()`
        # calls -> zero aliasing with `persistent_topk` / `SparseAttnIndexer`).
        if isinstance(humming.locks, torch.Tensor):  # type: ignore[attr-defined]
            humming.locks.record_stream(self.side_stream)  # type: ignore[attr-defined]
        try:
            with torch.cuda.stream(self.side_stream):
                topk_weights, topk_ids = runner.router.select_experts(  # type: ignore[attr-defined]
                    hidden_states=routed_input,
                    router_logits=router_logits,
                    topk_indices_dtype=quant_method.topk_indices_dtype,  # type: ignore[attr-defined]
                )
                _, m_full, n_inter, k_hid, top_k = humming.moe_problem_size(  # type: ignore[attr-defined]
                    routed_input, w1, w2, topk_ids
                )
                local_num_experts = w1.shape[0]  # type: ignore[attr-defined]
                global_num_experts = routed_experts.global_num_experts  # type: ignore[attr-defined]
                if global_num_experts == -1:
                    global_num_experts = local_num_experts
                out_hidden_dim = humming.output_hidden_dim(routed_input.size(-1))  # type: ignore[attr-defined]
                workspace13, workspace2 = _allocate_disjoint_w1_buffers(
                    humming,
                    out_dtype=routed_input.dtype,
                    device=routed_input.device,
                    m_full=m_full,
                    n_inter=n_inter,
                    k_hid=k_hid,
                    top_k=top_k,
                    global_num_experts=global_num_experts,
                    local_num_experts=local_num_experts,
                    activation=routed_experts.activation,  # type: ignore[attr-defined]
                )
                w2_state = humming.run_w1_stage(  # type: ignore[attr-defined]
                    hidden_states=routed_input,
                    w1=w1,
                    topk_ids=topk_ids,
                    activation=routed_experts.activation,  # type: ignore[attr-defined]
                    expert_map=None,
                    a1q_scale=None,
                    workspace13=workspace13,
                    workspace2=workspace2,
                    expert_tokens_meta=None,
                    output_dtype=routed_input.dtype,
                    output_hidden_dim=out_hidden_dim,
                    output_is_contiguous=True,
                    precomputed_moe_kwargs=None,
                )
        finally:
            self.join_event.record(self.side_stream)
            cur.wait_event(self.join_event)
        humming.record_w2_state_streams(w2_state, cur)  # type: ignore[attr-defined]
        if isinstance(humming.locks, torch.Tensor):  # type: ignore[attr-defined]
            humming.locks.record_stream(cur)  # type: ignore[attr-defined]
        topk_weights.record_stream(cur)
        topk_ids.record_stream(cur)

        # Uncontended `o_proj` on `cur` after `side -> cur` join (zero DRAM
        # contention with `w1` and zero `wr_start` starvation).
        mixer_output = self.self_attn.forward_oproj_only(attn_output)

        w2_token = routed_input.new_empty((1,), dtype=torch.int8)
        self._pending_w2_state = (id(w2_token), w2_token, w2_state, out_hidden_dim)
        return mixer_output, topk_weights, topk_ids, w2_token

    def run_moe_w2_only(
        self,
        routed_input: torch.Tensor,
        router_logits: torch.Tensor,
        pre_topk_weights: torch.Tensor | None,
        pre_topk_ids: torch.Tensor | None,
        w2_token: torch.Tensor,
    ) -> torch.Tensor:
        """Consume precomputed `w2_state` and run `humming.run_w2_stage` on
        `cur` while mixer wide-residual is in flight (falls back cleanly to
        `self.mlp.experts` if `run_*_early_w1` took its serial fallback)."""
        pending = self._pending_w2_state
        self._pending_w2_state = None
        ctx = self._resolve_humming_ctx()
        matched = (
            ctx is not None
            and pending is not None
            and pre_topk_weights is not None
            and pre_topk_ids is not None
            and (
                (pending[0] == id(w2_token) and pending[1] is w2_token)
                or (
                    hasattr(pending[1], "data_ptr")
                    and hasattr(w2_token, "data_ptr")
                    and pending[1].data_ptr() == w2_token.data_ptr()
                    and pending[1].shape == w2_token.shape
                    and pending[1].dtype == w2_token.dtype
                )
            )
        )
        if not matched:
            return self.mlp.experts(routed_input, router_logits)

        assert ctx is not None and pending is not None
        assert pre_topk_weights is not None and pre_topk_ids is not None
        _runner, _re, _qm, _mk, humming, _w1, w2 = ctx
        _, _, w2_state, out_hidden_dim = pending
        routed_output = routed_input.new_empty(
            (*routed_input.shape[:-1], out_hidden_dim)
        )
        humming.run_w2_stage(  # type: ignore[attr-defined]
            w2_state=w2_state,
            output=routed_output,
            w2=w2,
            topk_weights=pre_topk_weights,
            topk_ids=pre_topk_ids,
            expert_map=None,
        )
        del w2_state, pending
        return routed_output


_A2_EARLY_W1_REGISTRY: weakref.WeakValueDictionary[str, _A2EarlyW1Overlap] = (
    weakref.WeakValueDictionary()
)


def _get_a2_early_w1(layer_key: str) -> _A2EarlyW1Overlap:
    overlap = _A2_EARLY_W1_REGISTRY.get(layer_key)
    assert overlap is not None, f"Missing A2 early-W1 state for {layer_key}"
    return overlap


def _mistral_large5_a2_gdp_early_w1(
    qkv_gate: torch.Tensor,
    normed: torch.Tensor,
    down_slice: torch.Tensor,
    gate_slice: torch.Tensor,
    split_token: torch.Tensor,
    tp_size: int,
    layer_key: str,
    hidden_size: int,
    num_experts: int,
    top_k: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    del hidden_size, num_experts, top_k
    return _get_a2_early_w1(layer_key).run_gdp_early_w1(
        qkv_gate, normed, down_slice, gate_slice, split_token, tp_size
    )


def _mistral_large5_a2_gdp_early_w1_fake(
    qkv_gate: torch.Tensor,
    normed: torch.Tensor,
    down_slice: torch.Tensor,
    gate_slice: torch.Tensor,
    split_token: torch.Tensor,
    tp_size: int,
    layer_key: str,
    hidden_size: int,
    num_experts: int,
    top_k: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    del qkv_gate, split_token, layer_key
    m = down_slice.shape[0]
    mixer_output = normed.new_empty((m, hidden_size))
    routed_input = down_slice.new_empty((m, down_slice.shape[1] * tp_size))
    router_logits = gate_slice.new_empty((m, num_experts), dtype=torch.float32)
    topk_weights = gate_slice.new_empty((m, top_k), dtype=torch.float32)
    topk_ids = gate_slice.new_empty((m, top_k), dtype=torch.int32)
    w2_token = routed_input.new_empty((1,), dtype=torch.int8)
    return mixer_output, routed_input, router_logits, topk_weights, topk_ids, w2_token


def _mistral_large5_a2_dsa_early_w1(
    qkv: torch.Tensor,
    linear_input: torch.Tensor,
    normed: torch.Tensor | None,
    precomputed_wqb_q: torch.Tensor | None,
    precomputed_indexer_weights: torch.Tensor | None,
    routed_input: torch.Tensor,
    router_logits: torch.Tensor,
    layer_key: str,
    hidden_size: int,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del hidden_size, top_k
    return _get_a2_early_w1(layer_key).run_dsa_early_w1(
        qkv,
        linear_input,
        normed,
        precomputed_wqb_q,
        precomputed_indexer_weights,
        routed_input,
        router_logits,
    )


def _mistral_large5_a2_dsa_early_w1_fake(
    qkv: torch.Tensor,
    linear_input: torch.Tensor,
    normed: torch.Tensor | None,
    precomputed_wqb_q: torch.Tensor | None,
    precomputed_indexer_weights: torch.Tensor | None,
    routed_input: torch.Tensor,
    router_logits: torch.Tensor,
    layer_key: str,
    hidden_size: int,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del qkv, normed, precomputed_wqb_q, precomputed_indexer_weights, layer_key
    m = linear_input.shape[0]
    mixer_output = linear_input.new_empty((m, hidden_size))
    topk_weights = router_logits.new_empty((m, top_k), dtype=torch.float32)
    topk_ids = router_logits.new_empty((m, top_k), dtype=torch.int32)
    w2_token = routed_input.new_empty((1,), dtype=torch.int8)
    return mixer_output, topk_weights, topk_ids, w2_token


def _mistral_large5_a2_moe_w2_only(
    routed_input: torch.Tensor,
    router_logits: torch.Tensor,
    pre_topk_weights: torch.Tensor | None,
    pre_topk_ids: torch.Tensor | None,
    w2_token: torch.Tensor,
    layer_key: str,
) -> torch.Tensor:
    return _get_a2_early_w1(layer_key).run_moe_w2_only(
        routed_input, router_logits, pre_topk_weights, pre_topk_ids, w2_token
    )


def _mistral_large5_a2_moe_w2_only_fake(
    routed_input: torch.Tensor,
    router_logits: torch.Tensor,
    pre_topk_weights: torch.Tensor | None,
    pre_topk_ids: torch.Tensor | None,
    w2_token: torch.Tensor,
    layer_key: str,
) -> torch.Tensor:
    del router_logits, pre_topk_weights, pre_topk_ids, w2_token, layer_key
    return routed_input.new_empty(routed_input.shape)


direct_register_custom_op(
    op_name="mistral_large5_a2_gdp_early_w1",
    op_func=_mistral_large5_a2_gdp_early_w1,
    fake_impl=_mistral_large5_a2_gdp_early_w1_fake,
)
direct_register_custom_op(
    op_name="mistral_large5_a2_dsa_early_w1",
    op_func=_mistral_large5_a2_dsa_early_w1,
    fake_impl=_mistral_large5_a2_dsa_early_w1_fake,
)
direct_register_custom_op(
    op_name="mistral_large5_a2_moe_w2_only",
    op_func=_mistral_large5_a2_moe_w2_only,
    fake_impl=_mistral_large5_a2_moe_w2_only_fake,
)

_SUBLAYER_WEIGHT = re.compile(r"^layers\.(\d+)\.(.+)$")
_CONNECTION_LOGIT = re.compile(
    r"^(attention|ffn|shortcut_moe)"
    r"(?:_connection\.(?:reader\.|writer\.|writer\.discount\.)|_reader\.)"
    r"(read|write|retention)_logit$"
)
_VISION_ONLY_PREFIXES = (
    "mm_embeddings.vision_encoder.",
    "mm_embeddings.patch_merger.",
    "mm_embeddings.pre_mm_projector_norm.",
    "mm_embeddings.vision_language_projection.",
)


def mxfp8_scale_exponents(scale: torch.Tensor) -> torch.Tensor:
    """Convert power-of-two FP32 MXFP8 scales into E8M0 uint8 exponents."""
    scale_f32 = scale.float().contiguous()
    bits = scale_f32.view(torch.int32)
    if scale_f32.device.type == "cpu":
        # Positive normal power-of-two IEEE-754 float32 has sign=0, mantissa=0,
        # and biased exponent in [1, 254].
        assert torch.all((bits & 0x807FFFFF) == 0).item(), (
            "MXFP8 weight scales must be positive powers of 2"
        )
        exp = (bits >> 23) & 0xFF
        assert torch.all((exp >= 1) & (exp <= 254)).item(), (
            "MXFP8 scale exponent out of E8M0 range"
        )
        return exp.to(torch.uint8)
    # On accelerator, avoid per-tensor host syncs during 77k-tensor loads.
    return ((bits >> 23) & 0xFF).to(torch.uint8)


def quantize_weight_to_mxfp8(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a BF16 weight using its FP32 or E8M0 uint8 block scale."""
    m, n = scale.shape
    assert weight.shape[0] % m == 0 and weight.shape[1] % n == 0, (
        f"Weight shape {tuple(weight.shape)} is not divisible by scale shape "
        f"{tuple(scale.shape)}"
    )
    if (
        weight.device.type == "cpu"
        and current_platform.is_cuda()
        and torch.cuda.is_initialized()
    ):
        device = torch.device("cuda", current_platform.current_device())
        weight = weight.to(device, non_blocking=True)
        scale = scale.to(device, non_blocking=True)
    elif scale.device != weight.device:
        scale = scale.to(weight.device, non_blocking=True)
    if scale.dtype == torch.uint8:
        e8m0 = scale
        scale_f32 = (scale.to(torch.int32) << 23).view(torch.float32)
    else:
        e8m0 = mxfp8_scale_exponents(scale)
        scale_f32 = scale
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    scaled = (weight.view(m, bm, n, bn) / scale_f32.view(m, 1, n, 1)).reshape_as(weight)
    finfo = torch.finfo(MXFP8_VALUE_DTYPE)
    qweight = scaled.clamp(finfo.min, finfo.max).to(MXFP8_VALUE_DTYPE)
    return qweight, e8m0


def dequantize_fp8_weight_to_bf16(
    weight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Dequantize an FP8 weight + block/tensor scale (FP32 or E8M0) to BF16."""
    if (
        weight.device.type == "cpu"
        and current_platform.is_cuda()
        and torch.cuda.is_initialized()
    ):
        device = torch.device("cuda", current_platform.current_device())
        weight = weight.to(device, non_blocking=True)
        scale = scale.to(device, non_blocking=True)
    elif scale.device != weight.device:
        scale = scale.to(weight.device, non_blocking=True)
    if scale.dtype == torch.uint8:
        scale_f32 = (scale.to(torch.int32) << 23).view(torch.float32)
    else:
        scale_f32 = scale.float()
    if scale_f32.ndim == 0 or scale_f32.numel() == 1:
        return (weight.float() * scale_f32).to(torch.bfloat16)
    m, n = scale_f32.shape
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    deq = weight.float().view(m, bm, n, bn) * scale_f32.view(m, 1, n, 1)
    return deq.reshape_as(weight).to(torch.bfloat16)


def _make_empty_wide_residual_intermediate_tensors_factory(
    hidden_size: int,
    num_residual_streams: int,
    residual_in_fp32: bool,
):
    width = hidden_size * num_residual_streams

    def make_empty_intermediate_tensors(
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        stream_dtype = torch.float32 if residual_in_fp32 else dtype
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    (batch_size, width), dtype=stream_dtype, device=device
                )
            }
        )

    return make_empty_intermediate_tensors


def _map_ml5_layer_subname(rest: str) -> str:
    """Map a Mistral consolidated per-sublayer parameter path to vLLM-native names."""
    conn_match = _CONNECTION_LOGIT.match(rest)
    if conn_match is not None:
        branch, kind = conn_match.groups()
        if branch == "attention":
            return f"attention_wide_residual.{kind}_logit"
        if branch == "ffn":
            return f"ffn_wide_residual.{kind}_logit"
        return f"mlp.shortcut_wide_residual.{kind}_logit"

    if rest.startswith("attention_norm."):
        return "input_layernorm." + rest.removeprefix("attention_norm.")
    if rest.startswith("ffn_norm."):
        return "post_attention_layernorm." + rest.removeprefix("ffn_norm.")
    if rest.startswith("shortcut_moe_pre_norm."):
        return "mlp.shortcut_norm." + rest.removeprefix("shortcut_moe_pre_norm.")
    if rest == "attention.decay.A_log":
        return "self_attn.A_log"
    if rest == "attention.decay.dt_bias":
        return "self_attn.dt_bias"
    if rest.startswith("attention.wo."):
        return "self_attn.o_proj." + rest.removeprefix("attention.wo.")
    if rest.startswith("attention."):
        return "self_attn." + rest.removeprefix("attention.")
    if rest.startswith("ffn.ffn."):
        return "mlp." + rest.removeprefix("ffn.ffn.")
    if rest.startswith("feed_forward."):
        return "mlp." + rest.removeprefix("feed_forward.")
    if rest.startswith(
        (
            "gate.",
            "router_biases",
            "routed_expert_",
            "shared_experts.",
            "experts.",
        )
    ):
        return f"mlp.{rest}"
    return rest


def map_ml5_weight_name(name: str, sublayer_blocks: Sequence[int]) -> str | None:
    """Map a Mistral consolidated ML5 weight name to `MistralLarge5ForCausalLM`."""
    if name.startswith("mtp_") or ".image_tokens_fake_quantizer" in name:
        return None
    if name.startswith(_VISION_ONLY_PREFIXES):
        return None
    if name in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight"):
        return "model.embed_tokens.weight"
    if name == "norm.weight":
        return "model.norm.weight"
    if name == "output.weight":
        return "lm_head.weight"
    if name == "wide_residual_readout.read_logit":
        return "model.wide_residual_readout.read_logit"

    match = _SUBLAYER_WEIGHT.match(name)
    if match is not None:
        sublayer_idx = int(match.group(1))
        if sublayer_idx >= len(sublayer_blocks):
            raise ValueError(
                f"Sublayer index {sublayer_idx} in {name!r} exceeds pattern "
                f"length {len(sublayer_blocks)}"
            )
        block_idx = sublayer_blocks[sublayer_idx]
        mapped_rest = _map_ml5_layer_subname(match.group(2))
        return f"model.layers.{block_idx}.{mapped_rest}"

    return name


class MistralLarge5DecoderLayer(nn.Module):
    """One fused ML5 wide-residual block: mixer (GDP or DSA) + optional FFN/MoE."""

    # Attached by `make_sp_residual` when local prologue is active.
    sp_residual_local_prologue: LocalPrologue | None = None
    _l2_prefetch = False

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        spec: MistralLarge5LayerSpec,
        layer_idx: int,
        topk_indices_buffer: torch.Tensor | None,
        fuse_wide_ar: bool,
        moe_side_stream: torch.cuda.Stream | None,
        prefix: str,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.fuse_wide_ar = fuse_wide_ar
        if (
            fuse_wide_ar
            and os.getenv("VLLM_MISTRAL5_L2_PREFETCH") == "1"
            and vllm_config.parallel_config.tensor_parallel_size == 8
        ):
            from .sm121_l2_prefetch import prepare_prefetch

            self._l2_prefetch = prepare_prefetch()
        self.routed_moe_overlap: RoutedMoEOverlap | None = None
        num_streams = config.num_residual_streams
        max_forget = config.wide_residual_max_forget

        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention_wide_residual = WideResidualConnection(num_streams, max_forget)

        self.post_attention_layernorm: RMSNorm | None = None
        self.ffn_wide_residual: WideResidualConnection | None = None
        self.mlp: MistralLatentMoE | ClampedReLU2FeedForward | None = None
        if spec.has_ffn:
            self.post_attention_layernorm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.ffn_wide_residual = WideResidualConnection(num_streams, max_forget)
            if spec.is_moe:
                self.mlp = MistralLatentMoE(
                    vllm_config=vllm_config,
                    config=config,
                    prefix=f"{prefix}.mlp",
                    reduce_results=not self.fuse_wide_ar,
                )
                if moe_side_stream is not None:
                    self.routed_moe_overlap = RoutedMoEOverlap.register(
                        self.mlp.experts,
                        moe_side_stream,
                        prefix,
                        vllm_config.compilation_config,
                        self.mlp.routed_prologue,
                        self.mlp.routed_epilogue,
                        self.mlp.latent_size,
                    )
                    if self.routed_moe_overlap is not None:
                        if self.mlp._up_proj_shard:
                            raise ValueError(
                                "VLLM_MISTRAL5_UP_PROJ_SHARD=1 cannot be combined "
                                "with VLLM_MISTRAL_ROUTED_MOE_OVERLAP=1"
                            )
                        if self.mlp._shard_down_gate:
                            raise ValueError(
                                f"{ENV_FUSED_GATHER_DOWN_GATE}=1 cannot be combined "
                                "with VLLM_MISTRAL_ROUTED_MOE_OVERLAP=1"
                            )
                        self.mlp.shared_experts.w2.reduce_results = False
            else:
                self.mlp = ClampedReLU2FeedForward(
                    hidden_size=config.hidden_size,
                    intermediate_size=config.intermediate_size,
                    clamp_scale=config.activation_tanh_clamp_scale,
                    quant_config=vllm_config.quant_config,
                    prefix=f"{prefix}.mlp",
                    reduce_results=not self.fuse_wide_ar,
                )

        mixer_reduce = self.routed_moe_overlap is None and not self.fuse_wide_ar
        self.self_attn: MistralGDPAttention | MistralSparseMQAAttention
        if spec.is_linear_attention:
            self.self_attn = MistralGDPAttention(
                vllm_config=vllm_config,
                prefix=f"{prefix}.self_attn",
                reduce_results=mixer_reduce,
            )
        else:
            assert topk_indices_buffer is not None, (
                "Sparse MQA layer requires a shared topk_indices_buffer"
            )
            self.self_attn = MistralSparseMQAAttention(
                vllm_config=vllm_config,
                config=config,
                topk_indices_buffer=topk_indices_buffer,
                has_indexer=spec.has_indexer,
                prefix=f"{prefix}.self_attn",
                reduce_results=mixer_reduce,
            )

        # Populated by MistralLarge5Model to fuse this block's final write with
        # the next block's reads (or the final readout on the last block).
        self.next_wide_reads: Callable[[], tuple[WideRead, ...]] | None = None

        parallel_cfg = vllm_config.parallel_config
        self._mixer_wr_split_max_tokens = _mixer_ar_overlap_max_tokens()
        self._fused_gather_down_gate = bool(
            isinstance(self.mlp, MistralLatentMoE)
            and self.mlp._shard_down_gate
            and self.fuse_wide_ar
            and self.routed_moe_overlap is None
        )
        want_decode_split_ag_mixer = bool(
            is_decode_split_ag_mixer_overlap_enabled()
            and current_platform.is_cuda()
            and self._fused_gather_down_gate
            and isinstance(self.mlp, MistralLatentMoE)
            # CRITICAL: guarantees self.mlp.experts skips its final all-reduce
            # so zero RoCE collectives run between write_and_read_start/finish.
            and self.mlp._overlap_shared_with_ar
            and self.routed_moe_overlap is None
            and not envs.VLLM_BATCH_INVARIANT
            and parallel_cfg.tensor_parallel_size > 1
            and parallel_cfg.data_parallel_size == 1
            and not parallel_cfg.enable_expert_parallel
        )
        self._decode_split_ag_mixer_overlap = want_decode_split_ag_mixer
        if self._decode_split_ag_mixer_overlap:
            logger.info_once(
                "%s=1 enabled: single-stream DECODE pre-mixer split AG "
                "(down+gate[+wq_b] overlapped with GDP/qkv_proj) + split mixer "
                "wide-residual overlapped with humming (M<=%d).",
                ENV_DECODE_SPLIT_AG_MIXER_OVERLAP,
                self._mixer_wr_split_max_tokens,
            )
        elif (
            is_decode_split_ag_mixer_overlap_enabled()
            and isinstance(self.mlp, MistralLatentMoE)
            and self.fuse_wide_ar
        ):
            logger.info_once(
                "%s=1 inactive on MoE layers (requires %s=1 and "
                "VLLM_MISTRAL5_MOE_SHARED_OVERLAP=1).",
                ENV_DECODE_SPLIT_AG_MIXER_OVERLAP,
                ENV_FUSED_GATHER_DOWN_GATE,
            )

        is_gdp_layer = isinstance(self.self_attn, MistralGDPAttention)
        want_a2_gdp = bool(
            self._decode_split_ag_mixer_overlap
            and is_gdp_layer
            and is_decode_a2_gdp_early_w1_enabled()
            and vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.PIECEWISE
        )
        want_a2_dsa = bool(
            self._decode_split_ag_mixer_overlap
            and not is_gdp_layer
            and is_decode_a2_dsa_early_w1_enabled()
            and vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.PIECEWISE
        )
        self._a2_early_w1: _A2EarlyW1Overlap | None = None
        if want_a2_gdp or want_a2_dsa:
            assert isinstance(self.mlp, MistralLatentMoE)
            a2_key = f"{prefix}.a2_early_w1.{id(self)}"
            self._a2_early_w1 = _A2EarlyW1Overlap(
                self_attn=self.self_attn,
                mlp=self.mlp,
                side_stream=_get_shared_overlap_stream(),
                max_tokens=self._mixer_wr_split_max_tokens,
                top_k=config.num_experts_per_tok,
                key=a2_key,
                enable_gdp_early_w1=want_a2_gdp,
                enable_dsa_early_w1=want_a2_dsa,
            )
            _A2_EARLY_W1_REGISTRY[a2_key] = self._a2_early_w1
            logger.info_once(
                "%s=1 enabled: A2 Early-W1 decode schedule overlapping "
                "GDP(ag_finish+topk+align+w1 vs GDP tail)=%s, "
                "DSA(pre-AG wk+k_cache, indexer+attn vs topk+align+w1, "
                "uncontended o_proj+wr_start+w2)=%s (M<=%d).",
                ENV_DECODE_A2_EARLY_W1,
                is_decode_a2_gdp_early_w1_enabled(),
                is_decode_a2_dsa_early_w1_enabled(),
                self._mixer_wr_split_max_tokens,
            )
        elif (
            is_decode_a2_early_w1_enabled()
            and isinstance(self.mlp, MistralLatentMoE)
            and self.fuse_wide_ar
        ):
            logger.info_once(
                "%s=1 inactive on MoE layers (requires %s=1 and non-PIECEWISE CG).",
                ENV_DECODE_A2_EARLY_W1,
                ENV_DECODE_SPLIT_AG_MIXER_OVERLAP,
            )

        want_a1_gdp = bool(
            self._a2_early_w1 is None
            and self._decode_split_ag_mixer_overlap
            and is_gdp_layer
            and is_decode_a1_gdp_overlap_enabled()
            and vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.PIECEWISE
        )
        want_a1_w2 = bool(
            self._a2_early_w1 is None
            and self._decode_split_ag_mixer_overlap
            and is_decode_a1_w2_overlap_enabled()
            and (is_gdp_layer or is_decode_a1_dsa_w2_overlap_enabled())
        )
        self._a1_schedule_overlap: _A1ScheduleOverlap | None = None
        if want_a1_gdp or want_a1_w2:
            assert isinstance(self.mlp, MistralLatentMoE)
            a1_key = f"{prefix}.a1_schedule_overlap.{id(self)}"
            self._a1_schedule_overlap = _A1ScheduleOverlap(
                self_attn=self.self_attn,
                mlp=self.mlp,
                side_stream=_get_shared_overlap_stream(),
                max_tokens=self._mixer_wr_split_max_tokens,
                top_k=config.num_experts_per_tok,
                key=a1_key,
                enable_gdp_overlap=want_a1_gdp,
                enable_w2_overlap=want_a1_w2,
            )
            _A1_SCHEDULE_OVERLAP_REGISTRY[a1_key] = self._a1_schedule_overlap
            logger.info_once(
                "%s=1 enabled: A1 decode schedule overlapping "
                "(a) GDP ag_finish+topk+align with GDP tail=%s, "
                "(b) mixer wide-residual finish with MoE w2 after w1 "
                "(gdp=%s, dsa=%s; RoCE-first on cur, pure local compute on "
                "shared side stream, M<=%d).",
                ENV_DECODE_A1_SCHEDULE,
                is_decode_a1_gdp_overlap_enabled(),
                is_decode_a1_w2_overlap_enabled(),
                is_decode_a1_dsa_w2_overlap_enabled(),
                self._mixer_wr_split_max_tokens,
            )
        elif (
            is_decode_a1_schedule_enabled()
            and isinstance(self.mlp, MistralLatentMoE)
            and self.fuse_wide_ar
        ):
            logger.info_once(
                "%s=1 inactive on MoE layers (requires %s=1).",
                ENV_DECODE_A1_SCHEDULE,
                ENV_DECODE_SPLIT_AG_MIXER_OVERLAP,
            )
        want_mixer_wr_split = bool(
            is_mixer_wr_split_overlap_enabled()
            and current_platform.is_cuda()
            and self.fuse_wide_ar
            and isinstance(self.mlp, MistralLatentMoE)
            # CRITICAL: guarantees self.mlp.experts skips its final all-reduce
            # so zero RoCE collectives run between write_and_read_start/finish.
            and self.mlp._overlap_shared_with_ar
            and self.routed_moe_overlap is None
            and not envs.VLLM_BATCH_INVARIANT
            and parallel_cfg.tensor_parallel_size > 1
            and parallel_cfg.data_parallel_size == 1
            and not parallel_cfg.enable_expert_parallel
        )
        self._mixer_wr_split_overlap = bool(
            want_mixer_wr_split and not self._fused_gather_down_gate
        )
        if want_mixer_wr_split and self._fused_gather_down_gate:
            logger.info_once(
                "%s=1 supersedes %s=1 on MoE target layers during DECODE "
                "(sharded gate+down_proj + fused gather beats replicated "
                "gate+down_proj + split mixer wide-residual by ~1.58 ms/round "
                "at TP8 BF16; unset %s to force split mixer overlap).",
                ENV_FUSED_GATHER_DOWN_GATE,
                ENV_MIXER_WR_SPLIT_OVERLAP,
                ENV_FUSED_GATHER_DOWN_GATE,
            )
        elif self._mixer_wr_split_overlap:
            logger.info_once(
                "%s=1 enabled: single-stream DECODE mixer wide-residual split "
                "overlapped with gate + down_proj + humming (M<=%d).",
                ENV_MIXER_WR_SPLIT_OVERLAP,
                self._mixer_wr_split_max_tokens,
            )
        want_mixer_ar_overlap = (
            not self._mixer_wr_split_overlap
            and is_mixer_ar_overlap_enabled()
            and current_platform.is_cuda()
            and self.fuse_wide_ar
            and isinstance(self.mlp, MistralLatentMoE)
            and self.routed_moe_overlap is None
            and parallel_cfg.tensor_parallel_size > 1
            and parallel_cfg.data_parallel_size == 1
            and not parallel_cfg.enable_expert_parallel
        )
        if self._fused_gather_down_gate and want_mixer_ar_overlap:
            logger.info_once(
                "%s=1 supersedes %s=1 on MoE layers (sharded down_proj/gate "
                "slices must be computed before the mixer RoCE all-reduce to "
                "ride in the same packet); disabling mixer AR overlap.",
                ENV_FUSED_GATHER_DOWN_GATE,
                ENV_MIXER_AR_OVERLAP,
            )
            want_mixer_ar_overlap = False
        self._mixer_ar_overlap: _MixerArOverlap | None = None
        if want_mixer_ar_overlap:
            assert isinstance(self.mlp, MistralLatentMoE)
            max_toks = _mixer_ar_overlap_max_tokens()
            ovl_key = f"{prefix}.mixer_ar_overlap.{id(self)}"
            self._mixer_ar_overlap = _MixerArOverlap(
                mlp=self.mlp,
                side_stream=_get_shared_overlap_stream(),
                max_tokens=max_toks,
                key=ovl_key,
            )
            _MIXER_AR_OVERLAP_REGISTRY[ovl_key] = self._mixer_ar_overlap
            logger.info_once(
                "%s=1 enabled: overlapping mixer wide-residual RoCE all-reduce "
                "with MoE gate + routed_expert_down_proj on shared side stream "
                "(RoCE enqueued first, M<=%d)",
                ENV_MIXER_AR_OVERLAP,
                max_toks,
            )
        self._ffn_own_slice_overlap = bool(
            is_ffn_own_slice_overlap_enabled()
            and current_platform.is_cuda()
            and self.fuse_wide_ar
            and self.mlp is not None
            and self.routed_moe_overlap is None
            and not envs.VLLM_BATCH_INVARIANT
            and parallel_cfg.tensor_parallel_size in (4, 8)
            and parallel_cfg.data_parallel_size == 1
            and not parallel_cfg.enable_expert_parallel
        )
        self._ffn_own_slice_tp_rank = (
            get_tensor_model_parallel_rank() if self._ffn_own_slice_overlap else 0
        )
        self._ffn_own_slice_tp_size = (
            parallel_cfg.tensor_parallel_size if self._ffn_own_slice_overlap else 1
        )
        self._ffn_own_slice_dense = bool(
            self._ffn_own_slice_overlap
            and isinstance(self.mlp, ClampedReLU2FeedForward)
            and is_ffn_own_slice_dense_enabled()
        )
        if self._ffn_own_slice_overlap:
            logger.info_once(
                "%s=1 enabled: splitting MoE FFN output projections (shared.w2, "
                "sharded up_proj; dense=%s via %s) into peer (TP-1)/TP -> "
                "two-shot P1 publish (+ early L2 prefetch) -> own 1/TP in flight "
                "-> P2+P3 finish (TP=%d, M<=8).",
                ENV_FFN_OWN_SLICE_OVERLAP,
                is_ffn_own_slice_dense_enabled(),
                ENV_FFN_OWN_SLICE_DENSE,
                self._ffn_own_slice_tp_size,
            )
        self._record_dense_w2_sparsity = False
        self._dense_w2_tag = ""
        if isinstance(self.mlp, ClampedReLU2FeedForward):
            from vllm.models.mistral.mistral_large5.nvidia.w2_sparsity_counter import (
                is_w2_sparsity_recording_enabled,
                record_dense_or_shared_w2_sparsity,
            )

            self._record_dense_w2_sparsity = is_w2_sparsity_recording_enabled()
            if self._record_dense_w2_sparsity:
                _dense_tag = f"{prefix}.mlp.w2"
                self._dense_w2_tag = _dense_tag
                self.mlp.w2.register_forward_pre_hook(
                    lambda _m, inp, _tag=_dense_tag: record_dense_or_shared_w2_sparsity(
                        "dense_w2", _tag, inp[0]
                    )
                    if inp and isinstance(inp[0], torch.Tensor)
                    else None
                )

    def _can_split_dense_ffn_own_slice(
        self,
        num_tokens: int,
        ffn_input: torch.Tensor | QuantizedActivation,
    ) -> bool:
        """Whether this Dense FFN (`ClampedReLU2FeedForward`) can split `mlp.w2`
        into peer-(TP-1)/TP before two-shot P1 and own-1/TP while P1 is in flight.
        Opt-in via ``VLLM_MISTRAL5_FFN_OWN_SLICE_DENSE=1`` (default OFF)."""
        if (
            not getattr(self, "_ffn_own_slice_dense", False)
            or not isinstance(self.mlp, ClampedReLU2FeedForward)
            or not (1 <= num_tokens <= 8)
            or isinstance(ffn_input, QuantizedActivation)
            or not ffn_input.is_cuda
            or ffn_input.dtype != torch.bfloat16
            or self.hidden_size % self._ffn_own_slice_tp_size != 0
            or ((self.hidden_size // self._ffn_own_slice_tp_size) & 15) != 0
        ):
            return False
        from vllm.models.mistral.mistral_large5.nvidia._roce_wide_residual_ops import (
            is_rocenante_wide_two_shot_enabled,
            rocenante_wide_two_shot_min_bytes,
        )

        if (
            is_rocenante_wide_two_shot_enabled()
            and num_tokens * self.hidden_size * 2 < rocenante_wide_two_shot_min_bytes()
        ):
            return False
        w2 = self.mlp.w2
        if (
            w2.reduce_results
            or w2.bias is not None
            or not isinstance(w2.quant_method, UnquantizedLinearMethod)
            or not getattr(w2.quant_method, "_use_sm121_bf16_decode", False)
            or (int(w2.weight.shape[1]) & 31) != 0
        ):
            return False
        from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_packed_gemv import (
            can_use_sm121_bf16_subset_gemv,
        )

        return can_use_sm121_bf16_subset_gemv(w2.weight)

    def sp_residual_mxfp8_readers(
        self,
    ) -> tuple[nn.Module | None, nn.Module | None]:
        """Single-reader MXFP8 projections for `sp_residual`'s local prologue."""
        mixer: nn.Module | None = None
        if (
            isinstance(self.self_attn, MistralSparseMQAAttention)
            and self.self_attn.indexer is None
        ):
            mixer = self.self_attn.qkv_proj
        ffn: nn.Module | None = None
        if isinstance(self.mlp, MistralLatentMoE):
            ffn = self.mlp.shared_experts.w1
        elif isinstance(self.mlp, ClampedReLU2FeedForward):
            ffn = self.mlp.w1
        return mixer, ffn

    def _prefetch_weight(self, linear: nn.Module) -> torch.Tensor | None:
        if self._l2_prefetch and getattr(
            getattr(linear, "quant_method", None), "_use_sm121_bf16_decode", False
        ):
            return linear.weight
        return None

    def input_reads(self) -> tuple[WideRead, ...]:
        """Wide-residual reads consumed at the start of this block."""
        if isinstance(self.self_attn, MistralGDPAttention):
            mixer_read = WideRead(
                self.attention_wide_residual,
                self.input_layernorm,
                self.self_attn.wqkv_gate,
                prefetch_weight=self._prefetch_weight(self.self_attn.wqkv_gate),
            )
        elif self.self_attn.indexer is None:
            mixer_read = WideRead(
                self.attention_wide_residual,
                self.input_layernorm,
                self.self_attn.qkv_proj,
                store_normed=False,
                prefetch_weight=self._prefetch_weight(self.self_attn.qkv_proj),
            )
        else:
            mixer_read = WideRead(
                self.attention_wide_residual,
                self.input_layernorm,
                prefetch_weight=(
                    self._prefetch_weight(self.self_attn.qkv_proj)
                    if self._l2_prefetch
                    else None
                ),
            )

        if isinstance(self.mlp, MistralLatentMoE):
            assert self.mlp.shortcut_wide_residual is not None
            assert self.mlp.shortcut_norm is not None
            shortcut_read = WideRead(
                self.mlp.shortcut_wide_residual,
                self.mlp.shortcut_norm,
                self.mlp.routed_expert_down_proj,
            )
            return (mixer_read, shortcut_read)
        return (mixer_read,)

    def forward(
        self,
        positions: torch.Tensor,
        residual_streams: torch.Tensor,
        block_input: tuple[WideReadResult, ...] | None = None,
        *,
        sp_residual: bool = False,
    ) -> tuple[torch.Tensor, tuple[WideReadResult, ...] | None]:
        num_tokens = positions.shape[-1]
        gather: Callable[[torch.Tensor], torch.Tensor] | None = None
        scatter: Callable[[torch.Tensor], torch.Tensor] | None = None
        local: LocalPrologue | None = None
        if sp_residual:
            gather, scatter = sp_residual_ops(num_tokens)
            local = self.sp_residual_local_prologue
            if local is not None and num_tokens < local.min_tokens:
                local = None
        reduce_update = self.fuse_wide_ar and not sp_residual
        overlap = self.routed_moe_overlap

        def reads_for(reads: tuple[WideRead, ...]) -> tuple[WideRead, ...]:
            if gather is None:
                return reads
            return tuple(WideRead(read.readout, read.norm) for read in reads)

        def stored_normed(result: WideReadResult) -> torch.Tensor:
            assert result[0] is not None, "SP residual reads store the normed rows"
            return result[0]

        if block_input is None:
            _, block_input = wide_reads(residual_streams, reads_for(self.input_reads()))

        normed: torch.Tensor | None
        linear_input: torch.Tensor | QuantizedActivation
        if gather is not None:
            normed_mixer = stored_normed(block_input[0])
            if local is not None and local.mxfp8_mixer:
                normed = None
                linear_input = gather_mxfp8(normed_mixer, num_tokens)
            else:
                gathered = gather(normed_mixer)
                normed = gathered
                linear_input = gathered
        else:
            normed, linear_input = block_input[0]

        quant_data: torch.Tensor | None = None
        quant_scale: torch.Tensor | None = None
        if overlap is not None and gather is not None:
            assert isinstance(self.mlp, MistralLatentMoE)
            layer_name = _encode_layer_name(overlap.name)
            overlap_shortcut, router_logits = self.mlp.sp_routed_prologue(
                stored_normed(block_input[1]),
                gather,
                local is not None and local.local_moe,
            )
            token = torch.ops.vllm.mistral_large5_routed_moe_fork_routed(
                overlap_shortcut, router_logits, layer_name
            )
        elif overlap is not None:
            layer_name = _encode_layer_name(overlap.name)
            normed_shortcut, overlap_down_proj_input = block_input[1]
            assert normed_shortcut is not None, "The router reads the normed shortcut"
            overlap_shortcut = normed_shortcut
            if isinstance(overlap_down_proj_input, QuantizedActivation):
                quant_data = overlap_down_proj_input.data
                quant_scale = overlap_down_proj_input.scale
            token = torch.ops.vllm.mistral_large5_routed_moe_fork(
                overlap_shortcut,
                linear_input.data
                if isinstance(linear_input, QuantizedActivation)
                else linear_input,
                quant_data,
                quant_scale,
                layer_name,
            )

        pre_gathered_routed: tuple[torch.Tensor, torch.Tensor] | None = None
        pre_topk_weights: torch.Tensor | None = None
        pre_topk_ids: torch.Tensor | None = None
        a2_w2_token: torch.Tensor | None = None
        use_decode_split_ag_mixer = (
            self._decode_split_ag_mixer_overlap
            and reduce_update
            and scatter is None
            and gather is None
            and overlap is None
            and 0 < num_tokens <= self._mixer_wr_split_max_tokens
            and (
                isinstance(self.self_attn, MistralGDPAttention)
                or not getattr(self.self_attn.qkv_proj, "gather_output", False)
            )
        )
        if use_decode_split_ag_mixer:
            assert isinstance(self.mlp, MistralLatentMoE)
            if not self.mlp._down_gate_ready:
                self.mlp.process_weights_after_loading()
            use_decode_split_ag_mixer = (
                num_tokens <= self.mlp._down_gate_active_max_tokens
            )

        if use_decode_split_ag_mixer:
            assert isinstance(self.mlp, MistralLatentMoE)
            shortcut_opt, down_proj_input = block_input[1]
            assert shortcut_opt is not None
            down_slice, gate_slice = self.mlp.compute_local_down_gate(
                shortcut_opt, down_proj_input
            )
            if isinstance(self.self_attn, MistralGDPAttention):
                assert normed is not None
                ag_tok = torch.ops.vllm.mistral_large5_roce_ag_down_gate_start(
                    down_slice, gate_slice
                )
                if (
                    self._a2_early_w1 is not None
                    and self._a2_early_w1.enable_gdp_early_w1
                ):
                    qkv_gate, _ = self.self_attn.wqkv_gate(linear_input)
                    (
                        mixer_output,
                        routed_in,
                        router_lg,
                        pre_topk_weights,
                        pre_topk_ids,
                        a2_w2_token,
                    ) = torch.ops.vllm.mistral_large5_a2_gdp_early_w1(
                        qkv_gate,
                        normed,
                        down_slice,
                        gate_slice,
                        ag_tok,
                        self.mlp._down_gate_tp_size,
                        self._a2_early_w1.key,
                        self.hidden_size,
                        self.mlp.gate.output_size,
                        self._a2_early_w1.top_k,
                    )
                    pre_gathered_routed = (routed_in, router_lg)
                elif (
                    self._a1_schedule_overlap is not None
                    and self._a1_schedule_overlap.enable_gdp_overlap
                ):
                    qkv_gate, _ = self.self_attn.wqkv_gate(linear_input)
                    (
                        mixer_output,
                        routed_in,
                        router_lg,
                        pre_topk_weights,
                        pre_topk_ids,
                    ) = torch.ops.vllm.mistral_large5_a1_gdp_ag_overlap(
                        qkv_gate,
                        normed,
                        down_slice,
                        gate_slice,
                        ag_tok,
                        self.mlp._down_gate_tp_size,
                        self._a1_schedule_overlap.key,
                        self.hidden_size,
                        self.mlp.gate.output_size,
                        self._a1_schedule_overlap.top_k,
                    )
                    pre_gathered_routed = (routed_in, router_lg)
                else:
                    mixer_output = self.self_attn(
                        positions, normed, qkv_gate_input=linear_input
                    )
                    pre_gathered_routed = (
                        torch.ops.vllm.mistral_large5_roce_ag_down_gate_finish(
                            down_slice,
                            gate_slice,
                            self.mlp._down_gate_tp_size,
                            ag_tok,
                            mixer_output,
                        )
                    )
            else:
                assert isinstance(self.self_attn, MistralSparseMQAAttention)
                indexer_input = normed if normed is not None else linear_input
                use_a2_dsa = (
                    self._a2_early_w1 is not None
                    and self._a2_early_w1.enable_dsa_early_w1
                    and isinstance(linear_input, torch.Tensor)
                )
                if (
                    isinstance(indexer_input, torch.Tensor)
                    and self.self_attn.can_split_wqb_with_qkv(indexer_input)
                ):
                    assert self.self_attn.indexer is not None
                    wqb_slice = self.self_attn.indexer.compute_local_wqb_slice(
                        indexer_input
                    )
                    ag_tok = (
                        torch.ops.vllm.mistral_large5_roce_ag_down_gate_wqb_start(
                            down_slice, gate_slice, wqb_slice
                        )
                    )
                    qkv = self.self_attn.forward_qkv_only(linear_input)
                    pre_idx_weights: torch.Tensor | None = None
                    ag_dep: torch.Tensor = qkv
                    if use_a2_dsa and self.self_attn.can_precompute_indexer_k(
                        indexer_input
                    ):
                        pre_idx_weights = (
                            self.self_attn.indexer.prepare_k_and_weights(
                                indexer_input
                            )
                        )
                        ag_dep = pre_idx_weights
                    routed_in, router_lg, wqb_q = (
                        torch.ops.vllm.mistral_large5_roce_ag_down_gate_wqb_finish(
                            down_slice,
                            gate_slice,
                            wqb_slice,
                            self.mlp._down_gate_tp_size,
                            ag_tok,
                            ag_dep,
                        )
                    )
                    pre_gathered_routed = (routed_in, router_lg)
                    if use_a2_dsa:
                        assert self._a2_early_w1 is not None
                        assert isinstance(linear_input, torch.Tensor)
                        (
                            mixer_output,
                            pre_topk_weights,
                            pre_topk_ids,
                            a2_w2_token,
                        ) = torch.ops.vllm.mistral_large5_a2_dsa_early_w1(
                            qkv,
                            linear_input,
                            normed,
                            wqb_q,
                            pre_idx_weights,
                            routed_in,
                            router_lg,
                            self._a2_early_w1.key,
                            self.hidden_size,
                            self._a2_early_w1.top_k,
                        )
                    else:
                        mixer_output = self.self_attn.forward_after_qkv(
                            qkv,
                            linear_input,
                            normed_hidden_states=normed,
                            precomputed_wqb_q=wqb_q,
                        )
                else:
                    ag_tok = (
                        torch.ops.vllm.mistral_large5_roce_ag_down_gate_start(
                            down_slice, gate_slice
                        )
                    )
                    qkv = self.self_attn.forward_qkv_only(linear_input)
                    pre_idx_weights = None
                    ag_dep = qkv
                    if (
                        use_a2_dsa
                        and isinstance(indexer_input, torch.Tensor)
                        and self.self_attn.can_precompute_indexer_k(indexer_input)
                    ):
                        assert self.self_attn.indexer is not None
                        pre_idx_weights = (
                            self.self_attn.indexer.prepare_k_and_weights(
                                indexer_input
                            )
                        )
                        ag_dep = pre_idx_weights
                    routed_in, router_lg = (
                        torch.ops.vllm.mistral_large5_roce_ag_down_gate_finish(
                            down_slice,
                            gate_slice,
                            self.mlp._down_gate_tp_size,
                            ag_tok,
                            ag_dep,
                        )
                    )
                    pre_gathered_routed = (routed_in, router_lg)
                    if use_a2_dsa:
                        assert self._a2_early_w1 is not None
                        assert isinstance(linear_input, torch.Tensor)
                        (
                            mixer_output,
                            pre_topk_weights,
                            pre_topk_ids,
                            a2_w2_token,
                        ) = torch.ops.vllm.mistral_large5_a2_dsa_early_w1(
                            qkv,
                            linear_input,
                            normed,
                            None,
                            pre_idx_weights,
                            routed_in,
                            router_lg,
                            self._a2_early_w1.key,
                            self.hidden_size,
                            self._a2_early_w1.top_k,
                        )
                    else:
                        mixer_output = self.self_attn.forward_after_qkv(
                            qkv,
                            linear_input,
                            normed_hidden_states=normed,
                        )
        elif isinstance(self.self_attn, MistralGDPAttention):
            assert normed is not None
            mixer_output = self.self_attn(
                positions, normed, qkv_gate_input=linear_input
            )
        else:
            mixer_output = self.self_attn(linear_input, normed_hidden_states=normed)

        connection = self.attention_wide_residual
        update = (
            maybe_scatter_sublayer(self.self_attn, mixer_output, scatter)
            if scatter is not None
            else mixer_output
        )
        if overlap is not None:
            torch.ops.vllm.mistral_large5_routed_moe_late_fork(
                overlap_shortcut, mixer_output, layer_name, 1
            )
            if not reduce_update and scatter is None:
                update = tensor_model_parallel_all_reduce(update)
                if overlap.runs_side_all_reduce:
                    torch.ops.vllm.mistral_large5_routed_moe_late_fork(
                        overlap_shortcut, update, layer_name, 2
                    )

        extra_update: torch.Tensor | None = None
        if self.mlp is not None:
            assert self.ffn_wide_residual is not None
            assert self.post_attention_layernorm is not None
            if gather is not None:
                ffn_read = WideRead(
                    self.ffn_wide_residual, self.post_attention_layernorm
                )
            else:
                ffn_w1 = (
                    self.mlp.shared_experts.w1
                    if isinstance(self.mlp, MistralLatentMoE)
                    else self.mlp.w1
                )
                ffn_read = WideRead(
                    self.ffn_wide_residual,
                    self.post_attention_layernorm,
                    ffn_w1,
                    store_normed=False,
                    # A1 hides MoE mixer waits behind Humming. Only dense
                    # mixers have an exposed exchange immediately before W1.
                    prefetch_weight=(
                        self._prefetch_weight(ffn_w1)
                        if isinstance(self.mlp, ClampedReLU2FeedForward)
                        else None
                    ),
                )
            precomputed_routed: tuple[torch.Tensor, torch.Tensor] | None = None
            precomputed_routed_output: torch.Tensor | None = None
            if self._fused_gather_down_gate:
                assert isinstance(self.mlp, MistralLatentMoE)
                if not self.mlp._down_gate_ready:
                    self.mlp.process_weights_after_loading()
            if (
                pre_gathered_routed is not None
                and reduce_update
                and scatter is None
                and gather is None
                and update.dtype == torch.bfloat16
                and update.is_contiguous()
                and 0 < num_tokens <= self._mixer_wr_split_max_tokens
            ):
                # DECODE-only overlap keeping 1/8 sharded down+gate:
                # pre-mixer AG already completed behind GDP/qkv_proj; now ring
                # mixer wide-residual RoCE doorbell (~2.5us), run humming at full
                # 48 SMs (~175us, zero RoCE collectives), then finish already-
                # arrived mixer wide-residual (~10.5us, zero network wait).
                # When `VLLM_MISTRAL5_DECODE_A1_SCHEDULE=1`, `w1` runs on `cur`,
                # then `wr_finish` (cur, RoCE-first) overlaps with `w2` (side).
                assert isinstance(self.mlp, MistralLatentMoE)
                routed_input, router_logits = pre_gathered_routed
                wr_tok = connection.write_and_read_start(update)
                if self._a2_early_w1 is not None and a2_w2_token is not None:
                    precomputed_routed_output = (
                        torch.ops.vllm.mistral_large5_a2_moe_w2_only(
                            routed_input,
                            router_logits,
                            pre_topk_weights,
                            pre_topk_ids,
                            a2_w2_token,
                            self._a2_early_w1.key,
                        )
                    )
                    residual_streams, (ffn_result,) = connection.write_and_read_finish(
                        residual_streams,
                        update,
                        (ffn_read,),
                        wr_tok,
                        precomputed_routed_output,
                    )
                elif (
                    self._a1_schedule_overlap is not None
                    and (
                        self._a1_schedule_overlap.enable_w2_overlap
                        or pre_topk_ids is not None
                    )
                    and current_platform.is_cuda()
                    and not envs.VLLM_BATCH_INVARIANT
                    and ffn_read.norm.weight.dtype in (torch.bfloat16, torch.float16)
                    and residual_streams.dtype
                    in (torch.float32, ffn_read.norm.weight.dtype)
                ):
                    ffn_weight = ffn_read.norm.weight
                    ffn_quantize = (
                        ffn_read.linear is not None
                        and ffn_weight.dtype == torch.bfloat16
                        and ffn_weight.shape[0] % 128 == 0
                        and get_input_quant_key(ffn_read.linear) == kMxfp8Dynamic
                    )
                    ffn_store_normed = ffn_read.store_normed or not ffn_quantize
                    (
                        residual_streams,
                        out1,
                        q1,
                        scales1,
                        precomputed_routed_output,
                    ) = torch.ops.vllm.mistral_large5_a1_moe_wr_overlap(
                        residual_streams,
                        update,
                        connection.write_logit,
                        connection.retention_logit,
                        connection.max_forget,
                        ffn_read.readout.read_logit,
                        ffn_weight,
                        ffn_read.norm.variance_epsilon,
                        ffn_store_normed,
                        ffn_quantize,
                        wr_tok,
                        routed_input,
                        router_logits,
                        pre_topk_weights,
                        pre_topk_ids,
                        self._a1_schedule_overlap.key,
                        self._a1_schedule_overlap.enable_w2_overlap,
                    )
                    ffn_result = (
                        out1 if ffn_store_normed else None,
                        QuantizedActivation(
                            data=q1,
                            scale=scales1,
                            orig_dtype=ffn_weight.dtype,
                            orig_shape=q1.shape,
                            quant_key=kMxfp8Dynamic,
                        )
                        if ffn_quantize
                        else out1,
                    )
                else:
                    if self._a1_schedule_overlap is not None:
                        self._a1_schedule_overlap.clear_pending()
                    if self._a2_early_w1 is not None:
                        self._a2_early_w1.clear_pending()
                    precomputed_routed_output = self.mlp.experts(
                        routed_input, router_logits
                    )
                    residual_streams, (ffn_result,) = connection.write_and_read_finish(
                        residual_streams,
                        update,
                        (ffn_read,),
                        wr_tok,
                        precomputed_routed_output,
                    )
            elif pre_gathered_routed is not None:
                if self._a1_schedule_overlap is not None:
                    self._a1_schedule_overlap.clear_pending()
                if self._a2_early_w1 is not None:
                    self._a2_early_w1.clear_pending()
                precomputed_routed = pre_gathered_routed
                residual_streams, (ffn_result,) = connection.write_and_read(
                    residual_streams,
                    update,
                    None,
                    (ffn_read,),
                    reduce_update=reduce_update,
                )
            elif (
                self._mixer_wr_split_overlap
                and reduce_update
                and scatter is None
                and gather is None
                and update.dtype == torch.bfloat16
                and update.is_contiguous()
                and 0 < num_tokens <= self._mixer_wr_split_max_tokens
            ):
                # DECODE-only single-stream overlap: ring mixer wide-residual
                # RoCE doorbell (~2us), run gate + down_proj + humming at full
                # 48 SMs (~210-228us, zero RoCE collectives), then finish
                # already-arrived mixer wide-residual (~4us).
                assert isinstance(self.mlp, MistralLatentMoE)
                shortcut_opt, down_proj_input = block_input[1]
                assert shortcut_opt is not None
                wr_tok = connection.write_and_read_start(update)
                router_logits, _ = self.mlp.gate(shortcut_opt)
                routed_input, _ = self.mlp.routed_expert_down_proj(down_proj_input)
                precomputed_routed_output = self.mlp.experts(
                    routed_input, router_logits
                )
                residual_streams, (ffn_result,) = connection.write_and_read_finish(
                    residual_streams,
                    update,
                    (ffn_read,),
                    wr_tok,
                    precomputed_routed_output,
                )
            elif (
                self._fused_gather_down_gate
                and reduce_update
                and scatter is None
                and gather is None
                and 0 < num_tokens <= self.mlp._down_gate_active_max_tokens
            ):
                assert isinstance(self.mlp, MistralLatentMoE)
                shortcut_opt, down_proj_input = block_input[1]
                assert shortcut_opt is not None
                down_slice, gate_slice = self.mlp.compute_local_down_gate(
                    shortcut_opt, down_proj_input
                )
                residual_streams, (ffn_result,), precomputed_routed = (
                    connection.write_and_read_with_gather(
                        residual_streams,
                        update,
                        (ffn_read,),
                        down_slice,
                        gate_slice,
                        self.mlp._down_gate_tp_size,
                        reduce_update=reduce_update,
                    )
                )
            elif (
                self._mixer_ar_overlap is not None
                and reduce_update
                and scatter is None
                and gather is None
            ):
                assert isinstance(self.mlp, MistralLatentMoE)
                shortcut_opt, down_proj_input = block_input[1]
                assert shortcut_opt is not None
                shortcut = shortcut_opt
                if isinstance(down_proj_input, QuantizedActivation):
                    ovl_q_data: torch.Tensor | None = down_proj_input.data
                    ovl_q_scale: torch.Tensor | None = down_proj_input.scale
                else:
                    assert down_proj_input is shortcut, (
                        "Expected shortcut and down_proj_input to alias when "
                        "unquantized"
                    )
                    ovl_q_data = None
                    ovl_q_scale = None

                ovl_token = torch.ops.vllm.mistral_large5_mixer_ar_overlap_fork(
                    shortcut, update, self._mixer_ar_overlap.key
                )
                # Enqueue the mixer wide-residual RoCE all-reduce FIRST on cur
                # so its 1..8 CTAs claim SMs and ring the proxy doorbell
                # immediately (no CTA starvation behind gate/down_proj and no
                # inter-rank arrival skew).
                residual_streams, (ffn_result,) = connection.write_and_read(
                    residual_streams,
                    update,
                    None,
                    (ffn_read,),
                    reduce_update=reduce_update,
                )
                precomputed_routed = (
                    torch.ops.vllm.mistral_large5_mixer_ar_overlap_run_join(
                        ovl_token,
                        shortcut,
                        ovl_q_data,
                        ovl_q_scale,
                        residual_streams,
                        self._mixer_ar_overlap.key,
                        self.mlp.latent_size,
                        self.mlp.gate.output_size,
                    )
                )
            else:
                residual_streams, (ffn_result,) = connection.write_and_read(
                    residual_streams,
                    update,
                    None,
                    (ffn_read,),
                    reduce_update=reduce_update,
                )
            if overlap is not None and reduce_update and overlap.runs_side_all_reduce:
                torch.ops.vllm.mistral_large5_routed_moe_late_fork(
                    overlap_shortcut, residual_streams, layer_name, 2
                )
            if gather is not None:
                normed_ffn = stored_normed(ffn_result)
                ffn_input: torch.Tensor | QuantizedActivation = (
                    gather_mxfp8(normed_ffn, num_tokens)
                    if local is not None and local.mxfp8_ffn
                    else gather(normed_ffn)
                )
            else:
                ffn_input = ffn_result[1]
            connection = self.ffn_wide_residual
            if isinstance(self.mlp, MistralLatentMoE):
                if overlap is not None:
                    shared_output = self.mlp.shared_experts(ffn_input)
                    if scatter is not None:
                        shared_output = maybe_scatter_sublayer(
                            self.mlp.shared_experts, shared_output, scatter
                        )
                        routed_output = torch.ops.vllm.mistral_large5_routed_moe_join(
                            token,
                            overlap_shortcut,
                            None,
                            None,
                            shared_output,
                            layer_name,
                            overlap.latent_size,
                        )
                        routed_output = self.mlp.routed_expert_norm(
                            scatter(routed_output)
                        )
                        routed_output, _ = self.mlp.routed_expert_up_proj(routed_output)
                    elif overlap.runs_side_all_reduce:
                        routed_output, shared_output = (
                            torch.ops.vllm.mistral_large5_routed_moe_join_ordered(
                                token,
                                overlap_shortcut,
                                quant_data,
                                quant_scale,
                                shared_output,
                                layer_name,
                                self.hidden_size,
                                not reduce_update,
                            )
                        )
                    else:
                        if not reduce_update:
                            shared_output = tensor_model_parallel_all_reduce(
                                shared_output
                            )
                        routed_output = torch.ops.vllm.mistral_large5_routed_moe_join(
                            token,
                            overlap_shortcut,
                            quant_data,
                            quant_scale,
                            shared_output,
                            layer_name,
                            overlap.latent_size,
                        )
                        routed_output = self.mlp.routed_epilogue(
                            routed_output, reduced=False
                        )
                else:
                    use_local_moe = (
                        gather is not None and local is not None and local.local_moe
                    )
                    if gather is not None:
                        shortcut = stored_normed(block_input[1])
                        if not use_local_moe:
                            shortcut = gather(shortcut)
                        down_proj_input: torch.Tensor | QuantizedActivation = shortcut
                    else:
                        shortcut_opt, down_proj_input = block_input[1]
                        assert shortcut_opt is not None
                        shortcut = shortcut_opt
                    if (
                        self._ffn_own_slice_overlap
                        and reduce_update
                        and scatter is None
                        and gather is None
                        and self.next_wide_reads is not None
                        and self.mlp.can_split_ffn_own_slice(num_tokens, ffn_input)
                    ):
                        assert isinstance(ffn_input, torch.Tensor)
                        shared_p, own_state = self.mlp.forward_ffn_peer_7_8(
                            ffn_input,
                            shortcut,
                            down_proj_input,
                            precomputed_routed=precomputed_routed,
                            precomputed_routed_output=precomputed_routed_output,
                        )
                        next_reads = reads_for(self.next_wide_reads())
                        p1_tok = connection.write_and_read_twoshot_p1_start(
                            residual_streams,
                            shared_p,
                            None,
                            next_reads,
                        )
                        shared_p = self.mlp.finish_ffn_own_1_8(own_state, p1_tok)
                        return connection.write_and_read_twoshot_p2p3_finish(
                            residual_streams,
                            shared_p,
                            None,
                            next_reads,
                            p1_tok,
                            shared_p,
                        )
                    routed_output, shared_output = self.mlp(
                        ffn_input,
                        shortcut,
                        down_proj_input,
                        scatter=scatter,
                        gather_routed=gather if use_local_moe else None,
                        precomputed_routed=precomputed_routed,
                        precomputed_routed_output=precomputed_routed_output,
                    )
                    if scatter is not None:
                        assert shared_output is not None
                        shared_output = maybe_scatter_sublayer(
                            self.mlp.shared_experts, shared_output, scatter
                        )
                if reduce_update:
                    assert shared_output is not None
                    update, extra_update = shared_output, routed_output
                else:
                    assert routed_output is not None
                    update, extra_update = routed_output, shared_output
            else:
                if (
                    self._ffn_own_slice_overlap
                    and reduce_update
                    and scatter is None
                    and gather is None
                    and self.next_wide_reads is not None
                    and self._can_split_dense_ffn_own_slice(num_tokens, ffn_input)
                ):
                    assert isinstance(self.mlp, ClampedReLU2FeedForward)
                    assert isinstance(ffn_input, torch.Tensor)
                    x_w1, _ = self.mlp.w1(ffn_input)
                    x_act = torch.ops.vllm.mistral_large5_clamped_relu2(
                        x_w1, self.mlp.clamp_scale
                    )
                    if self._record_dense_w2_sparsity:
                        from vllm.models.mistral.mistral_large5.nvidia.w2_sparsity_counter import (
                            record_dense_or_shared_w2_sparsity,
                        )

                        record_dense_or_shared_w2_sparsity(
                            "dense_w2", self._dense_w2_tag, x_act
                        )
                    slice_cols = self.hidden_size // self._ffn_own_slice_tp_size
                    own_start = self._ffn_own_slice_tp_rank * slice_cols
                    peer_cols = self.hidden_size - slice_cols
                    update = torch.empty(
                        (num_tokens, self.hidden_size),
                        dtype=torch.bfloat16,
                        device=x_act.device,
                    )
                    torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                        x_act,
                        self.mlp.w2.weight,
                        update,
                        False,
                        0,
                        peer_cols,
                        own_start,
                        slice_cols,
                        False,
                        None,
                        0,
                    )
                    next_reads = reads_for(self.next_wide_reads())
                    p1_tok = connection.write_and_read_twoshot_p1_start(
                        residual_streams,
                        update,
                        None,
                        next_reads,
                    )
                    torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                        x_act,
                        self.mlp.w2.weight,
                        update,
                        False,
                        own_start,
                        slice_cols,
                        self.hidden_size,
                        0,
                        False,
                        p1_tok,
                        0,
                    )
                    return connection.write_and_read_twoshot_p2p3_finish(
                        residual_streams,
                        update,
                        None,
                        next_reads,
                        p1_tok,
                        update,
                    )
                update = self.mlp(ffn_input)
                if scatter is not None:
                    update = maybe_scatter_sublayer(self.mlp, update, scatter)

        if self.next_wide_reads is None:
            if reduce_update:
                update = tensor_model_parallel_all_reduce(update)
            if extra_update is not None:
                update = update + extra_update
            return connection.write(residual_streams, update), None
        return connection.write_and_read(
            residual_streams,
            update,
            extra_update,
            reads_for(self.next_wide_reads()),
            reduce_update=reduce_update,
        )


@support_torch_compile
class MistralLarge5Model(nn.Module):
    """ML5 decoder trunk with wide-residual streams and hybrid GDP/DSA blocks."""

    sp_residual: SPResidual | None = None

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.layer_specs = get_ml5_layer_specs(config)
        self.num_residual_streams = config.num_residual_streams
        self.residual_in_fp32 = bool(getattr(config, "residual_in_fp32", False))

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "embed_tokens"),
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.topk_indices_buffer: torch.Tensor | None = None
        if any(spec.use_sparse for spec in self.layer_specs):
            max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            self.topk_indices_buffer = torch.empty(
                max_tokens,
                config.index_topk,
                dtype=torch.int32,
                device=current_platform.device_type,
            )

        parallel_config = vllm_config.parallel_config
        fuse_wide_ar = is_fused_allreduce_wide_residual_enabled(
            config.hidden_size,
            tp_size=parallel_config.tensor_parallel_size,
            dcp_size=parallel_config.decode_context_parallel_size,
        )
        if fuse_wide_ar:
            fuse_wide_ar = warmup_fused_allreduce_wide_residual(
                hidden_size=config.hidden_size,
                num_streams=self.num_residual_streams,
                has_mxfp8=vllm_config.quant_config is not None,
            )
            if fuse_wide_ar and (
                is_up_proj_shard_enabled() or is_fused_gather_down_gate_enabled()
            ):
                from vllm.models.mistral.mistral_large5.nvidia._roce_wide_residual_ops import (
                    RoceWideResidual,
                )

                ws = _get_or_create_workspace(
                    config.hidden_size, self.num_residual_streams
                )
                if isinstance(ws, RoceWideResidual):
                    if is_up_proj_shard_enabled() and ws.capacity_fp32 <= 0:
                        raise RuntimeError(
                            "VLLM_MISTRAL5_UP_PROJ_SHARD=1 requires RoCEnante max_size "
                            f">= {config.hidden_size * 4} bytes for FP32 fused "
                            f"wide-residual, got {ws._rt.max_size}"
                        )
                    if (
                        is_fused_gather_down_gate_enabled()
                        and ws.capacity_gather <= 0
                    ):
                        min_b = ws.gather_packet_bytes_per_token(ws.tp)
                        raise RuntimeError(
                            f"{ENV_FUSED_GATHER_DOWN_GATE}=1 requires RoCEnante "
                            f"max_size >= {min_b} bytes for fused AR+gather, "
                            f"got {ws._rt.max_size}"
                        )
        moe_side_stream = make_routed_moe_stream(vllm_config)

        self.start_layer, self.end_layer, self.layers = make_layers(
            len(self.layer_specs),
            lambda prefix: MistralLarge5DecoderLayer(
                vllm_config=vllm_config,
                config=config,
                spec=self.layer_specs[int(prefix.rsplit(".", 1)[-1])],
                layer_idx=int(prefix.rsplit(".", 1)[-1]),
                topk_indices_buffer=self.topk_indices_buffer,
                fuse_wide_ar=fuse_wide_ar,
                moe_side_stream=moe_side_stream,
                prefix=prefix,
            ),
            prefix=maybe_prefix(prefix, "layers"),
        )

        if get_pp_group().is_last_rank:
            self.wide_residual_readout = WideResidualReadout(self.num_residual_streams)
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.wide_residual_readout = PPMissingLayer()
            self.norm = PPMissingLayer()

        # Wire cross-block wide-residual write+read fusion.
        for idx in range(self.start_layer, self.end_layer - 1):
            cur_layer = cast(MistralLarge5DecoderLayer, self.layers[idx])
            next_layer = cast(MistralLarge5DecoderLayer, self.layers[idx + 1])
            cur_layer.next_wide_reads = next_layer.input_reads
        if get_pp_group().is_last_rank and self.end_layer > self.start_layer:
            last_layer = cast(
                MistralLarge5DecoderLayer, self.layers[self.end_layer - 1]
            )
            last_layer.next_wide_reads = lambda: (
                WideRead(self.wide_residual_readout, self.norm),
            )

        self.sp_residual = make_sp_residual(vllm_config, self)

        self.make_empty_intermediate_tensors = (
            _make_empty_wide_residual_intermediate_tensors_factory(
                config.hidden_size,
                self.num_residual_streams,
                self.residual_in_fp32,
            )
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                assert input_ids is not None
                hidden_states = self.embed_input_ids(input_ids)
            if self.residual_in_fp32:
                hidden_states = hidden_states.float()
            residual_streams = hidden_states.repeat(1, self.num_residual_streams)
        else:
            assert intermediate_tensors is not None
            residual_streams = intermediate_tensors["hidden_states"]

        num_tokens = positions.shape[-1]
        if self.sp_residual is not None and self.sp_residual.applies(num_tokens):
            residual_streams = sp_shard(residual_streams)
            with self.sp_residual.active():
                block_input: tuple[WideReadResult, ...] | None = None
                for idx in range(self.start_layer, self.end_layer):
                    layer = self.layers[idx]
                    residual_streams, block_input = layer(
                        positions, residual_streams, block_input, sp_residual=True
                    )
            assert block_input is not None and block_input[0][0] is not None
            gather, _ = sp_residual_ops(num_tokens)
            return gather(block_input[0][0])

        block_input = None
        for idx in range(self.start_layer, self.end_layer):
            layer = self.layers[idx]
            residual_streams, block_input = layer(
                positions, residual_streams, block_input
            )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors({"hidden_states": residual_streams})

        if block_input is not None:
            output = block_input[0][0]
            assert output is not None
            return output
        return self.wide_residual_readout.read_normed(residual_streams, self.norm)


class MistralLarge5HybridState(HasInnerState, IsHybrid, SupportsMambaPrefixCaching):
    """Linear-attention state layout & hybrid block packing for ML5."""

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        return MistralGDPAttention.state_dtype(
            cast(torch.dtype, vllm_config.model_config.dtype),
            vllm_config.cache_config,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        return MistralGDPAttention.state_shape(
            vllm_config.model_config.hf_text_config,
            vllm_config.parallel_config.tensor_parallel_size,
            vllm_config.num_speculative_tokens,
        )

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    @classmethod
    def get_packed_hybrid_block_size(
        cls,
        vllm_config: VllmConfig,
        attn_page_size_1_token: int,
        mamba_page_size: int,
        alignment: int,
    ) -> int | None:
        return packed_hybrid_block_size(
            vllm_config, attn_page_size_1_token, mamba_page_size, alignment
        )


def _linear_precision_sets_for_module(
    root: nn.Module,
    packed_modules_mapping: dict[str, list[str]],
) -> tuple[set[str], set[str], set[str], set[str]]:
    """Classify checkpoint-expanded layer paths by target weight precision."""
    mxfp8_linears: set[str] = set()
    bf16_linears: set[str] = set()
    mxfp8_moe_prefixes: set[str] = set()
    mxfp4_moe_prefixes: set[str] = set()
    for name, module in root.named_modules():
        if isinstance(module, LinearBase):
            parent, dot, leaf = name.rpartition(".")
            shards = packed_modules_mapping.get(leaf, [leaf])
            expanded = [f"{parent}{dot}{shard}" for shard in shards]
            if isinstance(module.quant_method, UnquantizedLinearMethod):
                bf16_linears.update(expanded)
            elif hasattr(module, "weight") and module.weight.dtype == MXFP8_VALUE_DTYPE:
                mxfp8_linears.update(expanded)
        elif isinstance(module, RoutedExperts) and isinstance(
            getattr(module, "quant_method", None),
            ML5_MXFP4_MOE_METHODS,
        ):
            mxfp4_moe_prefixes.add(f"{name}.")
            if name.endswith(".routed_experts"):
                mxfp4_moe_prefixes.add(name.removesuffix("routed_experts"))
        elif (
            hasattr(module, "w13_weight")
            and module.w13_weight.dtype == MXFP8_VALUE_DTYPE
        ):
            mxfp8_moe_prefixes.add(f"{name}.")
            if name.endswith(".routed_experts"):
                mxfp8_moe_prefixes.add(name.removesuffix("routed_experts"))
    return mxfp8_linears, mxfp8_moe_prefixes, mxfp4_moe_prefixes, bf16_linears


def prepare_ml5_weights(
    root: nn.Module,
    packed_modules_mapping: dict[str, list[str]],
    weights: Iterable[tuple[str, torch.Tensor]],
    map_name: Callable[[str], str | None],
) -> Iterable[tuple[str, torch.Tensor]]:
    """Convert BF16 + FP32 `qscale_weight` pairs on the fly with CPU staging."""
    (
        mxfp8_linears,
        mxfp8_moe_prefixes,
        mxfp4_moe_prefixes,
        bf16_linears,
    ) = _linear_precision_sets_for_module(root, packed_modules_mapping)
    mxfp8_moe_prefix_tuple = tuple(mxfp8_moe_prefixes)
    mxfp4_moe_prefix_tuple = tuple(mxfp4_moe_prefixes)

    pending_bf16: dict[str, torch.Tensor] = {}
    pending_scales: dict[str, torch.Tensor] = {}
    already_fp8: set[str] = set()
    already_bf16: set[str] = set()
    pending_bf16_fp8_weights: dict[str, torch.Tensor] = {}
    pending_bf16_scales: dict[str, torch.Tensor] = {}

    for raw_name, tensor in weights:
        mapped_name = map_name(raw_name)
        if mapped_name is None:
            continue

        layer, _, leaf = mapped_name.rpartition(".")
        is_mxfp8_target = layer in mxfp8_linears or (
            bool(mxfp8_moe_prefix_tuple) and layer.startswith(mxfp8_moe_prefix_tuple)
        )

        if is_mxfp8_target:
            if leaf == "qscale_act":
                continue
            if leaf == "qscale_weight":
                if layer in pending_bf16:
                    bf16_w = pending_bf16.pop(layer)
                    qweight, qscale = quantize_weight_to_mxfp8(bf16_w, tensor)
                    yield f"{layer}.weight", qweight
                    yield f"{layer}.weight_scale", qscale
                elif layer in already_fp8:
                    already_fp8.remove(layer)
                    yield f"{layer}.weight_scale", mxfp8_scale_exponents(tensor)
                else:
                    pending_scales[layer] = (
                        mxfp8_scale_exponents(tensor).detach().to("cpu", copy=True)
                    )
                continue
            if leaf == "weight":
                if tensor.dtype == MXFP8_VALUE_DTYPE:
                    yield mapped_name, tensor
                    if layer in pending_scales:
                        yield f"{layer}.weight_scale", pending_scales.pop(layer)
                    else:
                        already_fp8.add(layer)
                else:
                    if layer in pending_scales:
                        scale = pending_scales.pop(layer)
                        qweight, qscale = quantize_weight_to_mxfp8(tensor, scale)
                        yield mapped_name, qweight
                        yield f"{layer}.weight_scale", qscale
                    else:
                        pending_bf16[layer] = tensor.detach().to("cpu", copy=True)
                continue
            yield mapped_name, tensor
            continue

        is_mxfp4_moe_target = bool(mxfp4_moe_prefix_tuple) and layer.startswith(
            mxfp4_moe_prefix_tuple
        )
        if is_mxfp4_moe_target:
            if leaf in ("qscale_act", "qscale_weight"):
                continue
            yield mapped_name, tensor
            continue

        if layer in bf16_linears:
            if leaf == "qscale_act":
                continue
            if leaf in ("qscale_weight", "weight_scale"):
                if layer in already_bf16:
                    continue
                if layer in pending_bf16_fp8_weights:
                    fp8_w = pending_bf16_fp8_weights.pop(layer)
                    yield (
                        f"{layer}.weight",
                        dequantize_fp8_weight_to_bf16(fp8_w, tensor),
                    )
                else:
                    pending_bf16_scales[layer] = tensor.detach().to("cpu", copy=True)
                continue
            if leaf == "weight":
                if tensor.dtype == MXFP8_VALUE_DTYPE:
                    if layer in pending_bf16_scales:
                        scale = pending_bf16_scales.pop(layer)
                        yield (
                            f"{layer}.weight",
                            dequantize_fp8_weight_to_bf16(tensor, scale),
                        )
                    else:
                        pending_bf16_fp8_weights[layer] = tensor.detach().to(
                            "cpu", copy=True
                        )
                    continue
                pending_bf16_scales.pop(layer, None)
                already_bf16.add(layer)
                yield mapped_name, tensor
                continue

        yield mapped_name, tensor

    assert not pending_bf16, (
        f"MXFP8 target layers missing qscale_weight: {sorted(pending_bf16)[:8]}"
    )
    assert not pending_scales, (
        f"MXFP8 qscale_weight missing paired weight: {sorted(pending_scales)[:8]}"
    )
    assert not pending_bf16_fp8_weights, (
        f"Unpaired FP8 weights on BF16 layers: {sorted(pending_bf16_fp8_weights)[:8]}"
    )


class MistralLarge5ForCausalLM(
    nn.Module,
    MistralLarge5HybridState,
    SupportsPP,
    MixtureOfExperts,
):
    """vLLM-native text CausalLM for Mistral Large 5."""

    packed_modules_mapping: ClassVar[dict[str, list[str]]] = {
        "qkv_proj": ["wq", "wk", "wv"],
        "wqkv_gate": ["wq", "wk", "wv", "wo_gate"],
        "w_decay_beta": ["w_decay", "w_beta"],
        "conv1d": ["q_conv1d", "k_conv1d", "v_conv1d"],
        "wk_weights_proj": ["wk", "weights_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.quant_config = vllm_config.quant_config
        self.model = MistralLarge5Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            if config.tie_word_embeddings:
                self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
            self.logits_processor = LogitsProcessor(
                config.vocab_size,
                soft_cap=getattr(config, "softmax_tanh_gating", None),
            )
        else:
            self.lm_head = PPMissingLayer()

        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self._init_moe_metadata()

    def _init_moe_metadata(self) -> None:
        self.expert_weights = []
        self.moe_layers = []
        example_moe: MistralLatentMoE | None = None
        for layer in self.model.layers:
            if isinstance(layer, MistralLarge5DecoderLayer) and isinstance(
                layer.mlp, MistralLatentMoE
            ):
                example_moe = layer.mlp
                self.moe_layers.append(layer.mlp.experts)
        self.num_moe_layers = len(self.moe_layers)
        self.num_expert_groups = int(getattr(self.config, "n_group", 1))
        self.num_shared_experts = int(getattr(self.config, "n_shared_experts", 0))
        if example_moe is not None:
            moe_cfg = example_moe.experts.moe_config
            num_experts = int(getattr(self.config, "n_routed_experts", 0))
            redundant = int(
                getattr(
                    example_moe.experts.expert_map_manager,
                    "num_redundant_experts",
                    0,
                )
            )
            self.num_routed_experts = num_experts
            self.num_logical_experts = num_experts
            self.num_physical_experts = moe_cfg.num_experts
            self.num_local_physical_experts = moe_cfg.num_local_experts
            self.num_redundant_experts = redundant
        else:
            self.num_routed_experts = 0
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_redundant_experts = 0

    def set_eplb_state(
        self,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
    ) -> None:
        self.expert_weights = []
        for layer_idx, layer in enumerate(self.moe_layers):
            self.expert_weights.append(
                [
                    w.view(torch.uint8) if w.element_size() == 1 else w
                    for w in layer.get_expert_weights()
                ]
            )
            layer.set_eplb_state(
                moe_layer_idx=layer_idx,
                expert_load_view=expert_load_view,
                logical_to_physical_map=logical_to_physical_map,
                logical_replica_count=logical_replica_count,
            )

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for layer in self.moe_layers:
            layer.moe_config.num_local_experts = num_local_physical_experts
            layer.moe_config.num_experts = num_physical_experts
            layer.expert_map_manager.num_redundant_experts = self.num_redundant_experts
            layer.update_expert_map()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        from vllm.forward_context import get_forward_context, is_forward_context_available
        from vllm.models.mistral.mistral_large5.nvidia.prefill_moe_comm_overlap import (
            can_run_prefill_moe_comm_overlap,
            forward_prefill_moe_comm_overlap,
            sp_moe_comm_overlap_step,
        )
        from vllm.models.mistral.mistral_large5.nvidia.prefill_sp_residual import (
            can_run_prefill_sp_residual,
            forward_prefill_sp_residual,
            is_prefill_short_opt_enabled,
            warmup_prefill_short_opt,
        )

        num_tokens = positions.shape[-1]
        if (
            is_prefill_short_opt_enabled()
            and current_platform.is_cuda()
            and not torch.cuda.is_current_stream_capturing()
            and get_forward_context().attn_metadata is None
        ):
            warmup_prefill_short_opt(self.model, max_num_tokens=num_tokens)
        sp_on = can_run_prefill_sp_residual(
            self.model, num_tokens, intermediate_tensors
        )
        ovl_on = can_run_prefill_moe_comm_overlap(
            self.model, num_tokens, intermediate_tensors
        )
        if sp_on:
            return forward_prefill_sp_residual(
                self.model,
                input_ids,
                positions,
                inputs_embeds=inputs_embeds,
                moe_overlap_fn=sp_moe_comm_overlap_step if ovl_on else None,
            )
        if ovl_on:
            return forward_prefill_moe_comm_overlap(
                self.model, input_ids, positions, inputs_embeds=inputs_embeds
            )
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def _packed_weights_mapper(self) -> WeightsMapper:
        stacked: dict[str, tuple[str, int | str]] = {}
        for idx, spec in enumerate(self.model.layer_specs):
            attn = f"model.layers.{idx}.self_attn"
            if spec.is_linear_attention:
                stacked[f"{attn}.wq."] = (f"{attn}.wqkv_gate.", 0)
                stacked[f"{attn}.wk."] = (f"{attn}.wqkv_gate.", 1)
                stacked[f"{attn}.wv."] = (f"{attn}.wqkv_gate.", 2)
                stacked[f"{attn}.wo_gate."] = (f"{attn}.wqkv_gate.", 3)
                stacked[f"{attn}.w_decay."] = (f"{attn}.w_decay_beta.", 0)
                stacked[f"{attn}.w_beta."] = (f"{attn}.w_decay_beta.", 1)
                stacked[f"{attn}.q_conv1d."] = (f"{attn}.conv1d.", 0)
                stacked[f"{attn}.k_conv1d."] = (f"{attn}.conv1d.", 1)
                stacked[f"{attn}.v_conv1d."] = (f"{attn}.conv1d.", 2)
            else:
                stacked[f"{attn}.wq."] = (f"{attn}.qkv_proj.", "q")
                stacked[f"{attn}.wk."] = (f"{attn}.qkv_proj.", "k")
                stacked[f"{attn}.wv."] = (f"{attn}.qkv_proj.", "v")
                stacked[f"{attn}.indexer.wk."] = (
                    f"{attn}.indexer.wk_weights_proj.",
                    0,
                )
                stacked[f"{attn}.indexer.weights_proj."] = (
                    f"{attn}.indexer.wk_weights_proj.",
                    1,
                )
        return WeightsMapper(orig_to_new_stacked=stacked)

    def _prepare_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        sublayer_blocks = blocks_of_sublayers(self.config.hybrid_layer_pattern)
        return prepare_ml5_weights(
            self,
            self.packed_modules_mapping,
            weights,
            lambda raw_name: map_ml5_weight_name(raw_name, sublayer_blocks),
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(
            self._prepare_weights(weights),
            mapper=self._packed_weights_mapper(),
        )


@MULTIMODAL_REGISTRY.register_processor(
    PixtralMultiModalProcessor,
    info=PixtralProcessingInfo,
    dummy_inputs=PixtralDummyInputsBuilder,
)
class MistralLarge5ForConditionalGeneration(
    PixtralForConditionalGeneration,
    MistralLarge5HybridState,
    MixtureOfExperts,
):
    """Pixtral multimodal wrapper around vLLM-native `MistralLarge5ForCausalLM`."""

    language_model: MistralLarge5ForCausalLM

    _trainer_vision_mapper = WeightsMapper(
        orig_to_new_regex={
            re.compile(r"(^|\.)image_tokens_fake_quantizer(\.|$)"): None
        },
        orig_to_new_substr={
            "vision_language_projection.0.": "vision_language_adapter.w_in.",
            "vision_language_projection.2": "vision_language_adapter.w_out",
        },
        orig_to_new_prefix={"mm_embeddings.": "", "mtp_": None},
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if isinstance(self.vision_language_adapter, VisionLanguageAdapter):
            self.vision_language_adapter.gelu.approximate = (
                "tanh"
                if getattr(
                    self.config.vision_config,
                    "projector_gelu_tanh_approximate",
                    False,
                )
                else "none"
            )
        if isinstance(self.pre_mm_projector_norm, RMSNorm):
            self.pre_mm_projector_norm.variance_epsilon = (
                vllm_config.model_config.hf_text_config.rms_norm_eps
            )
        self._sync_moe_metadata_from_language_model()

    def _sync_moe_metadata_from_language_model(self) -> None:
        lm = self.language_model
        self.expert_weights = lm.expert_weights
        self.moe_layers = lm.moe_layers
        self.num_moe_layers = lm.num_moe_layers
        self.num_expert_groups = lm.num_expert_groups
        self.num_shared_experts = lm.num_shared_experts
        self.num_routed_experts = lm.num_routed_experts
        self.num_logical_experts = lm.num_logical_experts
        self.num_physical_experts = lm.num_physical_experts
        self.num_local_physical_experts = lm.num_local_physical_experts
        self.num_redundant_experts = lm.num_redundant_experts

    def set_eplb_state(
        self,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
    ) -> None:
        self.language_model.set_eplb_state(
            expert_load_view, logical_to_physical_map, logical_replica_count
        )
        self._sync_moe_metadata_from_language_model()

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        self.language_model.update_physical_experts_metadata(
            num_physical_experts, num_local_physical_experts
        )
        self._sync_moe_metadata_from_language_model()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        # Override PixtralForConditionalGeneration.forward, which calls
        # self.language_model.model(...) directly and bypasses
        # MistralLarge5ForCausalLM.forward (where eager prefill SP-residual and
        # MoE-collective overlap dispatch live). Decode / CUDA-graph paths still
        # fall straight through to self.language_model.model(...) unchanged.
        if intermediate_tensors is not None:
            inputs_embeds = None
        return self.language_model(
            input_ids,
            positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(self._trainer_vision_mapper.apply(weights))
