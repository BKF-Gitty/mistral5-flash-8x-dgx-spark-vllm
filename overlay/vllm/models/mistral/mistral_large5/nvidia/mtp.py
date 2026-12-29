# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM-native sequential MTP drafter (`MistralLarge5MTP`) for Mistral Large 5."""

import copy
import os
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from typing import ClassVar

import regex as re
import torch
from torch import nn
from transformers import PreTrainedConfig

import vllm.envs as envs
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMultiModalEmbeddings,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    _merge_multimodal_embeddings,
    get_draft_quant_config,
    maybe_prefix,
)
from vllm.models.mistral.mistral_large5.nvidia.fp8_scales import (
    exclude_ml5_draft_latent_projections_without_fp8_scales,
)
from vllm.models.mistral.mistral_large5.nvidia.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral_large5.nvidia.model import (
    _map_ml5_layer_subname,
    prepare_ml5_weights,
)
from vllm.models.mistral.mistral_large5.nvidia.moe import MistralLatentMoE
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
    MistralSparseMQAAttention,
)
from vllm.platforms import current_platform

_MTP_LAYER_WEIGHT = re.compile(r"^mtp_layers\.(\d+)\.(.+)$")

logger = init_logger(__name__)

ENV_PREFILL_MTP_KV_ONLY = "VLLM_MISTRAL5_PREFILL_MTP_KV_ONLY"
ENV_DRAFT_FIRST_STEP_LAST_ROW = "VLLM_MISTRAL5_DRAFT_FIRST_STEP_LAST_ROW"
ENV_DRAFT_ROCE_OVERLAP = "VLLM_MISTRAL5_DRAFT_ROCE_OVERLAP"
ENV_DRAFT_ROCE_OVERLAP_MAX_TOKENS = "VLLM_MISTRAL5_DRAFT_ROCE_OVERLAP_MAX_TOKENS"
DEFAULT_DRAFT_ROCE_OVERLAP_MAX_TOKENS = 32
_MTP_KV_ONLY_FALSY = frozenset(("", "0", "false", "no", "off"))
_SUPPRESS_DRAFT_FIRST_STEP_LAST_ROW = 0


@contextmanager
def suppress_draft_first_step_last_row() -> Generator[None, None, None]:
    """Temporarily suppress selected-row first-step MTP (e.g. during PIECEWISE
    CUDA graph eager warmup, which passes `CUDAGraphMode.NONE` before capturing
    the full-token `PIECEWISE` path)."""
    global _SUPPRESS_DRAFT_FIRST_STEP_LAST_ROW
    _SUPPRESS_DRAFT_FIRST_STEP_LAST_ROW += 1
    try:
        yield
    finally:
        _SUPPRESS_DRAFT_FIRST_STEP_LAST_ROW -= 1


def is_prefill_mtp_kv_only_enabled() -> bool:
    """Whether `VLLM_MISTRAL5_PREFILL_MTP_KV_ONLY=1` skips dead MTP drafter
    prefill work on single-layer ML5 MTP.

    - Non-final prefill chunks (`skip_sample=True`): only updates the draft KV
      and indexer K caches; skips indexer `wq_b`/scoring/top-K, SparseMQA
      attention, `o_proj` (+ TP AR), `mlp` (MoE + shared + 2x TP AR), and
      `norm`. Bit-exact on every written KV/indexer cache byte.
    - Final prefill chunks (`skip_sample=False`, `M > num_reqs`): populates KV
      and indexer caches and runs attention for all `M` tokens, then slices to
      `last_token_indices` before `o_proj`, `mlp`, and `norm`, skipping dead
      FFN/MoE/AR work on the `M - num_reqs` tokens whose hidden states are
      never sampled.
    """
    raw = os.getenv(ENV_PREFILL_MTP_KV_ONLY)
    if raw is None:
        return False
    return raw.strip().lower() not in _MTP_KV_ONLY_FALSY


def is_draft_first_step_last_row_enabled() -> bool:
    """Whether `VLLM_MISTRAL5_DRAFT_FIRST_STEP_LAST_ROW=1` captures and runs
    selected-row MTP on the first draft step (step 0): preserves all KV and
    indexer writes across the full `num_tokens` verify batch, then selects
    `last_token_indices` (`num_reqs` rows) before `o_proj`, `mlp`, and `norm`.
    """
    if _SUPPRESS_DRAFT_FIRST_STEP_LAST_ROW > 0:
        return False
    raw = os.getenv(ENV_DRAFT_FIRST_STEP_LAST_ROW)
    if raw is None:
        return False
    return raw.strip().lower() not in _MTP_KV_ONLY_FALSY


def is_draft_roce_overlap_enabled() -> bool:
    """Whether `VLLM_MISTRAL5_DRAFT_ROCE_OVERLAP=1` overlaps the three exposed
    RoCE exchanges inside `MistralLarge5MTPDecoderLayer` on decode (without any
    extra embedding copy):
      1. `indexer.wq_b` split AG (`ag_bf16_start/finish`) behind `qkv_proj` +
         `indexer.prepare_k_and_weights` (~50 us window; skipped in `short` mode),
      2. `down+gate` split AG (`ag_down_gate_start/finish`) behind
         `shared_experts.w1 + clamped_relu2` (~26 us window, eliminates Cat +
         2x unpack),
      3. `latent` split AR (`ar_bf16_start/finish`) behind `shared_experts.w2`
         (~23 us window).
    """
    raw = os.getenv(ENV_DRAFT_ROCE_OVERLAP)
    if raw is None:
        return False
    return raw.strip().lower() not in _MTP_KV_ONLY_FALSY


def draft_roce_overlap_max_tokens() -> int:
    """Max token count eligible for drafter split-RoCE overlap (default 32)."""
    raw = os.getenv(ENV_DRAFT_ROCE_OVERLAP_MAX_TOKENS, "").strip()
    if not raw:
        return DEFAULT_DRAFT_ROCE_OVERLAP_MAX_TOKENS
    return max(0, int(raw))


def map_ml5_mtp_weight_name(
    raw_name: str,
    layer_offset: int,
    *,
    latent_moe_shortcut: bool,
) -> str | None:
    """Map a consolidated `mtp_*` checkpoint weight to `MistralLarge5MTP`."""
    if not raw_name.startswith("mtp_"):
        return None
    if ".shortcut_moe_" in raw_name and not latent_moe_shortcut:
        raise ValueError(
            f"The MTP head has {raw_name}: it was trained with shortcut MoE, "
            "but params.json does not set mtp.shortcut_moe: true."
        )
    if raw_name.startswith("mtp_linear."):
        return "model.eagle_linear." + raw_name.removeprefix("mtp_linear.")
    if raw_name.startswith("mtp_norm."):
        return "model.norm." + raw_name.removeprefix("mtp_norm.")
    if raw_name.startswith("mtp_norm_e."):
        return "model.norm_e." + raw_name.removeprefix("mtp_norm_e.")
    if raw_name.startswith("mtp_norm_h."):
        return "model.norm_h." + raw_name.removeprefix("mtp_norm_h.")
    match = _MTP_LAYER_WEIGHT.match(raw_name)
    if match is None:
        return None
    layer_idx = layer_offset + int(match.group(1))
    subname = _map_ml5_layer_subname(match.group(2))
    return f"model.layers.{layer_idx}.{subname}"


def _shard_eagle_inputs(
    inputs_embeds: torch.Tensor,
    hidden_states: torch.Tensor,
    tp_rank: int,
    tp_size: int,
) -> torch.Tensor:
    """Slice `[inputs_embeds, hidden_states]` for this TP rank without a full cat."""
    hidden_size = inputs_embeds.shape[-1]
    total_size = 2 * hidden_size
    assert total_size % tp_size == 0, f"{total_size=} not divisible by {tp_size=}"
    shard_size = total_size // tp_size
    start = tp_rank * shard_size
    end = start + shard_size
    if end <= hidden_size:
        return inputs_embeds[..., start:end]
    if start >= hidden_size:
        return hidden_states[..., start - hidden_size : end - hidden_size]
    return torch.cat(
        (inputs_embeds[..., start:], hidden_states[..., : end - hidden_size]), dim=-1
    )


class MistralLarge5MTPInputProjection(RowParallelLinear):
    """Project `[inputs_embeds, hidden_states]` -> `hidden_size`."""

    def forward(  # type: ignore[override]
        self, inputs_embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        if self.input_is_parallel:
            proj_in = _shard_eagle_inputs(
                inputs_embeds, hidden_states, self.tp_rank, self.tp_size
            )
        else:
            proj_in = torch.cat((inputs_embeds, hidden_states), dim=-1)
        out, _ = super().forward(proj_in)
        return out


class MistralLarge5MTPDecoderLayer(nn.Module):
    """Single-residual-stream SparseMQA + MoE/dense decoder block for ML5 MTP."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        is_moe: bool,
        topk_indices_buffer: torch.Tensor,
        prefix: str,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        if getattr(config, "index_topk", None) is None:
            raise ValueError(
                "MistralLarge5MTP requires mtp.dsa with index_topk configured"
            )
        self.self_attn = MistralSparseMQAAttention(
            vllm_config=vllm_config,
            config=config,
            has_indexer=True,
            topk_indices_buffer=topk_indices_buffer,
            prefix=f"{prefix}.self_attn",
        )
        self.has_shortcut = bool(getattr(config, "latent_moe_shortcut", False))
        parallel_cfg = vllm_config.parallel_config
        self._draft_tp_size = int(parallel_cfg.tensor_parallel_size)
        self._draft_roce_overlap = bool(
            is_draft_roce_overlap_enabled()
            and current_platform.is_cuda()
            and not envs.VLLM_BATCH_INVARIANT
            and self._draft_tp_size > 1
            and parallel_cfg.data_parallel_size == 1
        )
        self._draft_roce_overlap_max_tokens = (
            draft_roce_overlap_max_tokens() if self._draft_roce_overlap else 0
        )
        if self._draft_roce_overlap:
            logger.info_once(
                "%s=1 enabled: overlapping drafter wq_b AG (behind qkv_proj + "
                "indexer K), down+gate AG (behind shared.w1), and latent AR "
                "(behind shared.w2) for M<=%d (0 extra weight VRAM)",
                ENV_DRAFT_ROCE_OVERLAP,
                self._draft_roce_overlap_max_tokens,
            )
        self.mlp: MistralLatentMoE | ClampedReLU2FeedForward
        if is_moe:
            self.mlp = MistralLatentMoE(
                vllm_config=vllm_config,
                config=config,
                prefix=f"{prefix}.mlp",
                has_shortcut=self.has_shortcut,
                uses_wide_residual=False,
                draft_roce_overlap=self._draft_roce_overlap,
                draft_roce_overlap_max_tokens=self._draft_roce_overlap_max_tokens,
            )
        else:
            self.mlp = ClampedReLU2FeedForward(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                clamp_scale=config.activation_tanh_clamp_scale,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.mlp",
            )

    def _run_self_attn(
        self,
        normed_attn: torch.Tensor,
        *,
        output_token_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run `self.self_attn`, overlapping `indexer.wq_b` split AG behind
        `qkv_proj` + `indexer.prepare_k_and_weights` when
        `VLLM_MISTRAL5_DRAFT_ROCE_OVERLAP=1` and `M <= cap`."""
        if (
            self._draft_roce_overlap
            and not envs.VLLM_BATCH_INVARIANT
            and normed_attn.is_cuda
            and normed_attn.ndim == 2
            and 0 < normed_attn.shape[0] <= self._draft_roce_overlap_max_tokens
            and self.self_attn.can_split_wqb_with_qkv(
                normed_attn, allow_quantized=True
            )
        ):
            import vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual  # noqa: F401, E501

            assert self.self_attn.indexer is not None
            wqb_slice = self.self_attn.indexer.compute_local_wqb_slice(normed_attn)
            wqb_tok = torch.ops.vllm.mistral_large5_roce_ag_bf16_start(wqb_slice)
            qkv = self.self_attn.forward_qkv_only(normed_attn)
            pre_idx_w = (
                self.self_attn.indexer.prepare_k_and_weights(normed_attn)
                if self.self_attn.can_precompute_indexer_k(normed_attn)
                else None
            )
            dep = pre_idx_w if pre_idx_w is not None else qkv
            wqb_q = torch.ops.vllm.mistral_large5_roce_ag_bf16_finish(
                wqb_slice, self._draft_tp_size, wqb_tok, dep
            )
            return self.self_attn.forward_after_qkv(
                qkv,
                normed_attn,
                precomputed_wqb_q=wqb_q,
                precomputed_indexer_weights=pre_idx_w,
                output_token_indices=output_token_indices,
            )
        return self.self_attn(normed_attn, output_token_indices=output_token_indices)

    def forward_kv_cache_only(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> None:
        """Populate draft KV + indexer K cache only (for `skip_sample=True` on
        a 1-layer MTP drafter where no token hidden state is ever read)."""
        if residual is None:
            normed_attn = self.input_layernorm(hidden_states)
        else:
            normed_attn, _ = self.input_layernorm(hidden_states, residual)
        self.self_attn.forward_kv_cache_only(normed_attn)

    def forward_selected_tokens(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        output_token_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Populate full-chunk KV + indexer caches and run attention, then slice
        to `output_token_indices` before `o_proj`, `post_attention_layernorm`,
        and `mlp` (exact for 1-layer causal MTP drafters)."""
        if residual is None:
            residual = hidden_states
            normed_attn = self.input_layernorm(hidden_states)
        else:
            normed_attn, residual = self.input_layernorm(hidden_states, residual)

        idx = output_token_indices.long()
        residual_sel = (
            residual.index_select(0, idx)
            if hasattr(residual, "index_select")
            else residual[idx]
        )
        shortcut_in = residual_sel if self.has_shortcut else None
        attn_out = self._run_self_attn(normed_attn, output_token_indices=idx)
        normed_ffn, residual_sel = self.post_attention_layernorm(attn_out, residual_sel)

        if isinstance(self.mlp, MistralLatentMoE):
            if self.has_shortcut:
                assert shortcut_in is not None and self.mlp.shortcut_norm is not None
                routed_in = self.mlp.shortcut_norm(shortcut_in)
            else:
                routed_in = normed_ffn
            routed_out, shared_out = self.mlp(normed_ffn, routed_in, routed_in)
            if routed_out is None:
                assert shared_out is not None
                ffn_out = shared_out
            elif shared_out is None:
                ffn_out = routed_out
            else:
                ffn_out = routed_out + shared_out
        else:
            ffn_out = self.mlp(normed_ffn)
        return ffn_out, residual_sel

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            normed_attn = self.input_layernorm(hidden_states)
        else:
            normed_attn, residual = self.input_layernorm(hidden_states, residual)

        shortcut_in = residual if self.has_shortcut else None
        attn_out = self._run_self_attn(normed_attn)
        normed_ffn, residual = self.post_attention_layernorm(attn_out, residual)

        if isinstance(self.mlp, MistralLatentMoE):
            if self.has_shortcut:
                assert shortcut_in is not None and self.mlp.shortcut_norm is not None
                routed_in = self.mlp.shortcut_norm(shortcut_in)
            else:
                routed_in = normed_ffn
            routed_out, shared_out = self.mlp(normed_ffn, routed_in, routed_in)
            assert routed_out is not None
            ffn_out = routed_out if shared_out is None else routed_out + shared_out
        else:
            ffn_out = self.mlp(normed_ffn)
        return ffn_out, residual


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "hidden_states": 0,
        "inputs_embeds": 0,
    }
)
class MistralLarge5MTPModel(nn.Module):
    """Inner model container for `MistralLarge5MTP` (shares target embeds/buffer)."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        layer_offset: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_offset = layer_offset
        hidden_size = config.hidden_size

        # Placeholder replaced by `load_eagle_model` with the target's embeddings.
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )

        norm_strategy = getattr(config, "mtp_norm_strategy", "eagle")
        self.norm_e: RMSNorm | None = None
        self.norm_h: RMSNorm | None = None
        if norm_strategy == "megatron":
            self.norm_e = RMSNorm(hidden_size, eps=config.rms_norm_eps)
            self.norm_h = RMSNorm(hidden_size, eps=config.rms_norm_eps)
        elif norm_strategy != "eagle":
            raise ValueError(f"Unsupported ML5 MTP norm_strategy={norm_strategy!r}")

        self.eagle_linear = MistralLarge5MTPInputProjection(
            hidden_size * 2,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "eagle_linear"),
        )

        topk = getattr(config, "index_topk", None)
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.topk_indices_buffer = torch.empty(
            max_tokens,
            topk if topk is not None else 1,
            dtype=torch.int32,
            device=current_platform.device_type,
        )

        ffn_types = getattr(
            config, "ffn_layer_types", ["moe"] * config.num_hidden_layers
        )
        self.layers = nn.ModuleDict(
            {
                str(layer_offset + i): MistralLarge5MTPDecoderLayer(
                    vllm_config=vllm_config,
                    config=config,
                    is_moe=(ffn_types[i] == "moe"),
                    topk_indices_buffer=self.topk_indices_buffer,
                    prefix=maybe_prefix(prefix, f"layers.{layer_offset + i}"),
                )
                for i in range(config.num_hidden_layers)
            }
        )
        self.norm = RMSNorm(hidden_size, eps=config.rms_norm_eps)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward_prefill_fast(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        *,
        skip_sample: bool = False,
        output_token_indices: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Eager 1-layer prefill fast path (called outside `@support_torch_compile`)."""
        del positions
        assert self.config.num_hidden_layers == 1, (
            "forward_prefill_fast requires a single-layer MTP model"
        )
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        if self.norm_e is not None:
            assert self.norm_h is not None
            inputs_embeds = self.norm_e(inputs_embeds)
            hidden_states = self.norm_h(hidden_states)

        x = self.eagle_linear(inputs_embeds, hidden_states)
        layer = self.layers[str(self.layer_offset)]
        if skip_sample:
            layer.forward_kv_cache_only(x, None)
            return None
        if output_token_indices is not None:
            x, residual = layer.forward_selected_tokens(x, None, output_token_indices)
            x, _ = self.norm(x, residual)
            return x
        x, residual = layer(x, None)
        x, _ = self.norm(x, residual)
        return x

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del positions
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        if self.norm_e is not None:
            assert self.norm_h is not None
            inputs_embeds = self.norm_e(inputs_embeds)
            hidden_states = self.norm_h(hidden_states)

        x = self.eagle_linear(inputs_embeds, hidden_states)
        residual: torch.Tensor | None = None
        for i in range(self.config.num_hidden_layers):
            layer = self.layers[str(self.layer_offset + i)]
            x, residual = layer(x, residual)
        if residual is not None:
            x, _ = self.norm(x, residual)
        else:
            x = self.norm(x)
        return x


class MistralLarge5MTP(nn.Module, SupportsMultiModalEmbeddings):
    """vLLM-native sequential MTP drafter for ML5 Nano and Flash."""

    has_own_embed_tokens = False
    has_own_lm_head = False

    packed_modules_mapping: ClassVar[dict[str, list[str]]] = {
        "qkv_proj": ["wq", "wk", "wv"],
        "wk_weights_proj": ["wk", "weights_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None, "ML5 MTP requires a speculative config"
        assert speculative_config.draft_model_config is not None, (
            "ML5 MTP requires a draft model config"
        )

        target_model_config = vllm_config.model_config
        target_quant_config = vllm_config.quant_config
        layer_offset = target_model_config.get_total_num_hidden_layers()

        draft_model_config = copy.copy(speculative_config.draft_model_config)
        draft_hf_config = draft_model_config.hf_config.get_text_config()
        draft_model_config.hf_config = draft_hf_config
        draft_model_config.hf_text_config = draft_hf_config
        # Draft prefill shares the target's SparseMQA metadata and indexer
        # prefill workspaces, so size them from the target's max_model_len.
        draft_model_config.max_model_len = target_model_config.max_model_len

        draft_quant_config = get_draft_quant_config(vllm_config)
        if draft_quant_config is not None:
            configure_quant_config(draft_quant_config, type(self))
            draft_load_config = (
                speculative_config.draft_load_config or vllm_config.load_config
            )
            exclude_ml5_draft_latent_projections_without_fp8_scales(
                draft_quant_config,
                draft_model_config,
                str(draft_load_config.load_format),
            )
            import os

            if os.environ.get("VLLM_MISTRAL5_DRAFT_ONLINE_MXFP8", "0").strip().lower() not in (
                "",
                "0",
                "false",
                "no",
                "off",
            ):
                # Shallow-copy so the target model's quant_config is never mutated.
                draft_quant_config = copy.copy(draft_quant_config)
                draft_quant_config._ml5_draft_online_mxfp8 = True  # type: ignore[attr-defined]

        self.config = draft_hf_config
        self.quant_config = draft_quant_config
        self.layer_offset = layer_offset

        vllm_config.model_config = draft_model_config
        vllm_config.quant_config = draft_quant_config
        try:
            self.model = MistralLarge5MTPModel(
                vllm_config=vllm_config,
                config=draft_hf_config,
                layer_offset=layer_offset,
                prefix=maybe_prefix(prefix, "model"),
            )
        finally:
            vllm_config.model_config = target_model_config
            vllm_config.quant_config = target_quant_config

        # Unquantized placeholder replaced by `load_eagle_model` with target lm_head.
        self.lm_head = ParallelLMHead(
            draft_hf_config.vocab_size,
            draft_hf_config.hidden_size,
            quant_config=None,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(
            draft_hf_config.vocab_size,
            soft_cap=getattr(draft_hf_config, "softmax_tanh_gating", None),
        )

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
        handle_oov_mm_token: bool = False,
    ) -> torch.Tensor:
        inputs_embeds = self.model.embed_input_ids(input_ids)
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        assert is_multimodal is not None
        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def supports_prefill_kv_only(self) -> bool:
        """Whether `forward_prefill_fast` is opted in and supported."""
        if not is_prefill_mtp_kv_only_enabled():
            return False
        if self.config.num_hidden_layers != 1:
            return False
        layer = self.model.layers[str(self.layer_offset)]
        if not isinstance(layer, MistralLarge5MTPDecoderLayer):
            return False
        return layer.self_attn.can_run_kv_cache_only()

    def supports_first_step_last_row(self) -> bool:
        """Whether `VLLM_MISTRAL5_DRAFT_FIRST_STEP_LAST_ROW=1` selected-row
        first-step draft execution (including FULL CUDA graph capture) is
        opted in and supported on this 1-layer causal MTP model."""
        if not is_draft_first_step_last_row_enabled():
            return False
        if self.config.num_hidden_layers != 1:
            return False
        layer = self.model.layers[str(self.layer_offset)]
        return isinstance(layer, MistralLarge5MTPDecoderLayer)

    def forward_prefill_fast(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        *,
        skip_sample: bool = False,
        output_token_indices: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        return self.model.forward_prefill_fast(
            input_ids,
            positions,
            hidden_states,
            inputs_embeds,
            skip_sample=skip_sample,
            output_token_indices=output_token_indices,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, hidden_states, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor.get_top_tokens(self.lm_head, hidden_states)

    def get_top_tokens_and_confidence(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.logits_processor.get_top_tokens_and_confidence(
            self.lm_head, hidden_states
        )

    def is_checkpoint_tensor_used(self, name: str) -> bool:
        return name.startswith("mtp_")

    def _packed_weights_mapper(self) -> WeightsMapper:
        stacked: dict[str, tuple[str, int | str]] = {}
        for i in range(self.config.num_hidden_layers):
            attn = f"model.layers.{self.layer_offset + i}.self_attn"
            stacked[f"{attn}.wq."] = (f"{attn}.qkv_proj.", "q")
            stacked[f"{attn}.wk."] = (f"{attn}.qkv_proj.", "k")
            stacked[f"{attn}.wv."] = (f"{attn}.qkv_proj.", "v")
            stacked[f"{attn}.indexer.wk."] = (f"{attn}.indexer.wk_weights_proj.", 0)
            stacked[f"{attn}.indexer.weights_proj."] = (
                f"{attn}.indexer.wk_weights_proj.",
                1,
            )
        return WeightsMapper(orig_to_new_stacked=stacked)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if hasattr(weights, "filtered"):
            mtp_weights = weights.filtered(self.is_checkpoint_tensor_used)
        else:
            mtp_weights = (
                (name, w) for name, w in weights if self.is_checkpoint_tensor_used(name)
            )
        latent_shortcut = bool(getattr(self.config, "latent_moe_shortcut", False))
        prepared = prepare_ml5_weights(
            self,
            self.packed_modules_mapping,
            mtp_weights,
            lambda raw_name: map_ml5_mtp_weight_name(
                raw_name, self.layer_offset, latent_moe_shortcut=latent_shortcut
            ),
        )
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(prepared, mapper=self._packed_weights_mapper())
        # embed_tokens and lm_head are shared from the target by `load_eagle_model`.
        return loaded | {"model.embed_tokens.weight", "lm_head.weight"}
