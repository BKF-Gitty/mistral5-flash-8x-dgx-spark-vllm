# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill MoE-compute / NCCL-collective overlap for Mistral Large 5.

Opt-in via ``VLLM_MISTRAL5_PREFILL_MOE_COMM_OVERLAP=1`` (default OFF).

In every ML5 MoE block, ``block_input[1]`` (the normed shortcut for the routed
MoE branch) is produced at the start of the block, BEFORE ``self_attn`` runs,
and has zero data dependency on the mixer output, mixer collective, attention
wide-residual write/read, or ``shared_experts``.

Launching routed MoE on a dedicated side stream STRICTLY AFTER ``self_attn``
finishes (so ``SparseMQA``/``Indexer`` never share ``current_workspace_manager``
with ``FusedMoE``) and STRICTLY AFTER enqueueing the mixer collective FIRST on
the main stream (NCCL-first ordering so NCCL claims its network CTAs and rings
RDMA doorbells immediately):

1. **Standalone mode** (``VLLM_MISTRAL5_PREFILL_SP_RESIDUAL=0``):
   - Phase 1: main stream runs ``AR(mixer_partial) -> attn_wide_res -> shared_experts``
     while the side stream runs ``gate + routed_expert_down_proj`` (+ ``experts``
     when Humming does not use Stream-K).
   - Phase 2: after ``AR(experts_partial)`` on main, main stream enqueues
     ``AR(shared_partial)`` FIRST while the side stream runs
     ``routed_expert_norm + routed_expert_up_proj``.
   - Every floating-point op, input tensor, and reduction is **100% bit-identical**
     to the baseline eager prefill path.

2. **Combined mode** (with ``VLLM_MISTRAL5_PREFILL_SP_RESIDUAL=1``):
   - Main stream enqueues ``RS(mixer_partial)`` FIRST, then runs local
     ``attn_wide_res -> AG(ffn_in) -> shared_experts -> RS(shared_partial)``,
     while the side stream runs ``experts`` with precomputed routing (zero
     collectives inside ``experts``) whenever Humming does not use Stream-K.

Deadlock safety:
- Humming MXFP4 MoE only enables Stream-K (cross-CTA atomic barriers) when
  ``tokens_per_expert < 43.2`` (``M <= 2,211`` for ``E=512, top_k=10``). At large
  prefill chunks (``M >= 2,212``, including ``M=3916, 4480, 8000, 8192``),
  ``use_stream_k == False`` (purely data-parallel CTAs, zero cross-CTA locks).
- ``humming_uses_stream_k()`` inspects ``w13_tuning_config`` and
  ``w2_tuning_config`` at ``valid_shape_m = num_tokens * top_k`` and returns
  ``True`` conservatively whenever Stream-K is enabled or cannot be verified,
  ensuring Humming NEVER overlaps with NCCL when Stream-K is active.
- Every collective stays strictly on the main stream in fixed layer order.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
from vllm.config import CUDAGraphMode
from vllm.distributed import (
    get_pp_group,
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.parallel_state import model_parallel_is_initialized
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.models.mistral.mistral_large5.nvidia.gdp import MistralGDPAttention
from vllm.models.mistral.mistral_large5.nvidia.moe import MistralLatentMoE
from vllm.models.mistral.mistral_large5.nvidia.prefill_sp_residual import (
    _run_experts_with_precomputed_routing,
    _stored_normed,
    _unreduced_sublayers_context,
    sp_all_gather_dim0,
    sp_reduce_scatter_dim0,
)
from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
    WideRead,
    WideReadResult,
    wide_reads,
)
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import current_stream

if TYPE_CHECKING:
    from vllm.models.mistral.mistral_large5.nvidia.model import (
        MistralLarge5DecoderLayer,
        MistralLarge5Model,
    )

logger = init_logger(__name__)

ENV_PREFILL_MOE_COMM_OVERLAP = "VLLM_MISTRAL5_PREFILL_MOE_COMM_OVERLAP"
ENV_PREFILL_MOE_COMM_OVERLAP_MIN_TOKENS = (
    "VLLM_MISTRAL5_PREFILL_MOE_COMM_OVERLAP_MIN_TOKENS"
)
DEFAULT_PREFILL_MOE_COMM_OVERLAP_MIN_TOKENS = 1024

_FALSY = frozenset(("", "0", "false", "no", "off"))
_PREFILL_MOE_OVERLAP_STREAM: torch.cuda.Stream | None = None


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in _FALSY


def is_prefill_moe_comm_overlap_enabled() -> bool:
    """Whether ``VLLM_MISTRAL5_PREFILL_MOE_COMM_OVERLAP=1`` is enabled."""
    return _env_flag(ENV_PREFILL_MOE_COMM_OVERLAP, default=False)


def prefill_moe_comm_overlap_min_tokens() -> int:
    raw = os.getenv(ENV_PREFILL_MOE_COMM_OVERLAP_MIN_TOKENS)
    if raw and raw.strip():
        return max(1, int(raw))
    return DEFAULT_PREFILL_MOE_COMM_OVERLAP_MIN_TOKENS


def _get_prefill_moe_overlap_stream() -> torch.cuda.Stream:
    global _PREFILL_MOE_OVERLAP_STREAM
    if _PREFILL_MOE_OVERLAP_STREAM is None:
        _PREFILL_MOE_OVERLAP_STREAM = torch.cuda.Stream()
    return _PREFILL_MOE_OVERLAP_STREAM


def _record_if_tensor(x: Any, stream: torch.cuda.Stream) -> None:
    if isinstance(x, torch.Tensor):
        x.record_stream(stream)
    elif isinstance(x, QuantizedActivation):
        x.data.record_stream(stream)
        if x.scale is not None:
            x.scale.record_stream(stream)


def _tuning_config_uses_stream_k(tuning_config: Any, valid_shape_m: int) -> bool:
    """Inspect a Humming tuning config (dict or list of ``[lo, hi, cfg]``
    intervals) for ``valid_shape_m``. Returns ``True`` conservatively whenever
    Stream-K is enabled or cannot be determined."""
    if tuning_config is None:
        return True
    if isinstance(tuning_config, dict):
        return bool(tuning_config.get("use_stream_k", True))
    if isinstance(tuning_config, (list, tuple)):
        if not tuning_config:
            return True
        matched = []
        for entry in tuning_config:
            if not isinstance(entry, (list, tuple)) or len(entry) < 3:
                return True
            lo, hi, cfg = entry[0], entry[1], entry[2]
            if not isinstance(cfg, dict):
                return True
            if valid_shape_m == 0:
                if lo <= 0 <= hi:
                    matched.append(cfg)
            elif lo < valid_shape_m <= hi:
                matched.append(cfg)
        if not matched:
            return True
        return any(bool(cfg.get("use_stream_k", True)) for cfg in matched)
    return True


def humming_uses_stream_k(experts_runner: Any, num_tokens: int) -> bool:
    """Return ``False`` ONLY when ``experts_runner`` is proven to launch
    non-Stream-K Humming kernels for ``num_tokens`` (zero cross-CTA locks).

    Conservative: returns ``True`` for non-Humming backends, monolithic kernels,
    or any shape where either ``w13`` or ``w2`` enables ``use_stream_k``.
    """
    if num_tokens <= 0:
        return True
    moe_cfg = getattr(experts_runner, "moe_config", None)
    top_k = getattr(moe_cfg, "experts_per_token", None)
    if top_k is None:
        router = getattr(experts_runner, "router", None)
        top_k = getattr(router, "top_k", None)
    if not isinstance(top_k, int) or top_k <= 0:
        return True

    routed_experts = getattr(experts_runner, "routed_experts", None)
    quant_method = getattr(routed_experts, "quant_method", None)
    if quant_method is None or getattr(quant_method, "is_monolithic", True):
        return True
    moe_kernel = getattr(quant_method, "moe_kernel", None)
    fused_experts = getattr(moe_kernel, "fused_experts", None)
    if fused_experts is None:
        return True

    w13_cfg = getattr(fused_experts, "w13_tuning_config", None)
    w2_cfg = getattr(fused_experts, "w2_tuning_config", None)
    if w13_cfg is None or w2_cfg is None:
        return True

    valid_shape_m = num_tokens * top_k
    return _tuning_config_uses_stream_k(
        w13_cfg, valid_shape_m
    ) or _tuning_config_uses_stream_k(w2_cfg, valid_shape_m)


def _model_supports_prefill_moe_comm_overlap(model: "MistralLarge5Model") -> bool:
    cached = getattr(model, "_prefill_moe_comm_overlap_supported", None)
    if cached is not None:
        return bool(cached)

    ok = True
    reason = ""
    if model.sp_residual is not None:
        ok, reason = False, "model.sp_residual is already active"
    elif not model_parallel_is_initialized():
        ok, reason = False, "model_parallel_is_initialized() is False"
    elif get_pp_group().world_size != 1 or get_tp_group().world_size <= 1:
        ok, reason = (
            False,
            f"requires pp=1 and tp>1 (got pp={get_pp_group().world_size}, tp={get_tp_group().world_size})",
        )
    else:
        has_moe = False
        for idx in range(model.start_layer, model.end_layer):
            layer = model.layers[idx]
            if getattr(layer, "routed_moe_overlap", None) is not None:
                ok, reason = False, f"layer {idx} has routed_moe_overlap active"
                break
            mlp = getattr(layer, "mlp", None)
            if isinstance(mlp, MistralLatentMoE):
                has_moe = True
                experts = mlp.experts
                if (
                    experts.is_monolithic
                    or experts._fused_output_is_reduced
                    or experts.moe_config.dp_size != 1
                    or experts.moe_config.pcp_size != 1
                    or experts.moe_config.use_ep
                ):
                    ok, reason = (
                        False,
                        f"layer {idx} experts unsupported "
                        f"(monolithic={experts.is_monolithic}, "
                        f"reduced={experts._fused_output_is_reduced}, "
                        f"dp={experts.moe_config.dp_size}, "
                        f"pcp={experts.moe_config.pcp_size}, "
                        f"ep={experts.moe_config.use_ep})",
                    )
                    break
        if ok and not has_moe:
            ok, reason = False, "no MistralLatentMoE layers found"

    model._prefill_moe_comm_overlap_supported = ok
    if ok:
        logger.info_once(
            "%s=1 active for %s (tp=%d, min_tokens=%d)",
            ENV_PREFILL_MOE_COMM_OVERLAP,
            type(model).__name__,
            get_tp_group().world_size,
            prefill_moe_comm_overlap_min_tokens(),
        )
    else:
        logger.warning_once(
            "%s=1 skipped for %s: %s",
            ENV_PREFILL_MOE_COMM_OVERLAP,
            type(model).__name__,
            reason,
        )
    return ok


def can_run_prefill_moe_comm_overlap(
    model: "MistralLarge5Model",
    num_tokens: int,
    intermediate_tensors: IntermediateTensors | None,
) -> bool:
    """Whether this eager prefill step should overlap MoE with NCCL collectives."""
    if not is_prefill_moe_comm_overlap_enabled():
        return False
    if intermediate_tensors is not None:
        return False
    if num_tokens < prefill_moe_comm_overlap_min_tokens():
        return False
    if envs.VLLM_BATCH_INVARIANT:
        return False
    if not current_platform.is_cuda():
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    if get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE:
        return False
    return _model_supports_prefill_moe_comm_overlap(model)


def sp_moe_comm_overlap_step(
    *,
    layer: "MistralLarge5DecoderLayer",
    mlp: MistralLatentMoE,
    local_streams: torch.Tensor,
    mixer_partial: torch.Tensor,
    ffn_read: WideRead,
    routed_input: torch.Tensor,
    local_logits: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    num_tokens: int,
    tp_size: int,
    pad_scratch: dict[tuple[torch.device, torch.dtype, tuple[int, ...]], torch.Tensor]
    | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combined hook for ``forward_prefill_sp_residual(..., moe_overlap_fn=...)``.

    Enqueues ``RS(mixer_partial)`` FIRST on the main stream, then overlaps
    non-Stream-K ``mlp.experts(...)`` on a dedicated side stream against
    ``RS(mixer_partial) -> local attn_wide_res -> AG(ffn_in) -> shared_experts
    -> RS(shared_partial)`` on the main stream.
    """
    if humming_uses_stream_k(mlp.experts, num_tokens):
        mixer_local = sp_reduce_scatter_dim0(mixer_partial, num_tokens, tp_size, pad_scratch)
        local_streams, (ffn_res,) = layer.attention_wide_residual.write_and_read(
            local_streams,
            mixer_local,
            None,
            (ffn_read,),
            reduce_update=False,
        )
        ffn_input = sp_all_gather_dim0(_stored_normed(ffn_res), num_tokens)
        shared_partial = mlp.shared_experts(ffn_input)
        shared_local = sp_reduce_scatter_dim0(
            shared_partial, num_tokens, tp_size, pad_scratch=pad_scratch
        )
        experts_partial = _run_experts_with_precomputed_routing(
            mlp, routed_input, local_logits, topk_weights, topk_ids
        )
        routed_local = sp_reduce_scatter_dim0(
            experts_partial, num_tokens, tp_size, pad_scratch=pad_scratch
        )
        routed_local = mlp.routed_expert_norm(routed_local)
        routed_local, _ = mlp.routed_expert_up_proj(routed_local)
        return local_streams, shared_local, routed_local

    cur = current_stream()
    side = _get_prefill_moe_overlap_stream()

    # Synchronize side stream AFTER self_attn completes so SparseMQA/Indexer
    # workspace allocations are completely done before Humming touches the
    # workspace manager.
    ev_fork = torch.cuda.Event()
    ev_fork.record(cur)

    # NCCL-first ordering: enqueue RS(mixer_partial) on main stream BEFORE
    # launching Humming CTAs on side stream.
    mixer_local = sp_reduce_scatter_dim0(mixer_partial, num_tokens, tp_size, pad_scratch)

    with torch.cuda.stream(side):
        side.wait_event(ev_fork)
        _record_if_tensor(routed_input, side)
        _record_if_tensor(local_logits, side)
        _record_if_tensor(topk_weights, side)
        _record_if_tensor(topk_ids, side)
        experts_partial = _run_experts_with_precomputed_routing(
            mlp, routed_input, local_logits, topk_weights, topk_ids
        )
        ev_experts_done = torch.cuda.Event()
        ev_experts_done.record(side)

    local_streams, (ffn_res,) = layer.attention_wide_residual.write_and_read(
        local_streams,
        mixer_local,
        None,
        (ffn_read,),
        reduce_update=False,
    )
    ffn_input = sp_all_gather_dim0(_stored_normed(ffn_res), num_tokens)
    shared_partial = mlp.shared_experts(ffn_input)
    shared_local = sp_reduce_scatter_dim0(
        shared_partial, num_tokens, tp_size, pad_scratch=pad_scratch
    )

    cur.wait_event(ev_experts_done)
    _record_if_tensor(experts_partial, cur)

    routed_local = sp_reduce_scatter_dim0(
        experts_partial, num_tokens, tp_size, pad_scratch=pad_scratch
    )
    routed_local = mlp.routed_expert_norm(routed_local)
    routed_local, _ = mlp.routed_expert_up_proj(routed_local)
    return local_streams, shared_local, routed_local


def _run_mixer_standalone(
    layer: "MistralLarge5DecoderLayer",
    positions: torch.Tensor,
    normed: torch.Tensor | None,
    linear_input: torch.Tensor | QuantizedActivation,
) -> torch.Tensor:
    if isinstance(layer.self_attn, MistralGDPAttention):
        assert normed is not None
        return layer.self_attn(positions, normed, qkv_gate_input=linear_input)
    return layer.self_attn(linear_input, normed_hidden_states=normed)


def forward_prefill_moe_comm_overlap(
    model: "MistralLarge5Model",
    input_ids: torch.Tensor | None,
    positions: torch.Tensor,
    inputs_embeds: torch.Tensor | None = None,
) -> torch.Tensor:
    """Standalone bit-identical eager prefill with MoE-collective overlap.

    Runs when ``VLLM_MISTRAL5_PREFILL_MOE_COMM_OVERLAP=1`` and
    ``VLLM_MISTRAL5_PREFILL_SP_RESIDUAL=0``. Every op, dtype, and collective
    matches baseline eager prefill bit-for-bit; routed MoE compute runs on a
    dedicated side stream behind the mixer and shared-expert NCCL all-reduces.
    """
    if inputs_embeds is not None:
        hidden_states = inputs_embeds
    else:
        assert input_ids is not None
        hidden_states = model.embed_input_ids(input_ids)

    num_tokens = positions.shape[-1]
    assert hidden_states.shape[0] == num_tokens
    if model.residual_in_fp32:
        hidden_states = hidden_states.float()
    residual_streams = hidden_states.repeat(1, model.num_residual_streams)

    layers = [model.layers[idx] for idx in range(model.start_layer, model.end_layer)]
    cur = current_stream()
    side = _get_prefill_moe_overlap_stream()
    block_input: tuple[WideReadResult, ...] | None = None

    with _unreduced_sublayers_context(layers):
        for layer in layers:
            if block_input is None:
                _, block_input = wide_reads(residual_streams, layer.input_reads())

            normed, linear_input = block_input[0]
            mixer_partial = _run_mixer_standalone(layer, positions, normed, linear_input)
            mlp = layer.mlp

            if isinstance(mlp, MistralLatentMoE):
                assert layer.ffn_wide_residual is not None
                assert layer.post_attention_layernorm is not None
                ffn_read = WideRead(
                    layer.ffn_wide_residual,
                    layer.post_attention_layernorm,
                    mlp.shared_experts.w1,
                    store_normed=False,
                )
                shortcut_opt, down_proj_input = block_input[1]
                assert shortcut_opt is not None
                shortcut = shortcut_opt
                overlap_experts = not humming_uses_stream_k(mlp.experts, num_tokens)

                # Phase 1: enqueue mixer AR FIRST on main, overlap gate +
                # down_proj (+ non-Stream-K experts) on side stream against
                # mixer AR -> wide_residual -> shared_experts.
                ev_fork = torch.cuda.Event()
                ev_fork.record(cur)

                mixer_reduced = tensor_model_parallel_all_reduce(mixer_partial)

                with torch.cuda.stream(side):
                    side.wait_event(ev_fork)
                    _record_if_tensor(shortcut, side)
                    _record_if_tensor(down_proj_input, side)
                    router_logits, _ = mlp.gate(shortcut)
                    routed_input, _ = mlp.routed_expert_down_proj(down_proj_input)
                    experts_partial: torch.Tensor | None = None
                    if overlap_experts:
                        experts_partial = mlp.experts(routed_input, router_logits)
                    ev_side1_done = torch.cuda.Event()
                    ev_side1_done.record(side)

                residual_streams, (ffn_res,) = (
                    layer.attention_wide_residual.write_and_read(
                        residual_streams,
                        mixer_reduced,
                        None,
                        (ffn_read,),
                        reduce_update=False,
                    )
                )
                shared_partial = mlp.shared_experts(ffn_res[1])

                cur.wait_event(ev_side1_done)
                if overlap_experts:
                    assert experts_partial is not None
                    _record_if_tensor(experts_partial, cur)
                else:
                    _record_if_tensor(routed_input, cur)
                    _record_if_tensor(router_logits, cur)
                    experts_partial = mlp.experts(routed_input, router_logits)

                routed_reduced = tensor_model_parallel_all_reduce(experts_partial)

                # Phase 2: enqueue shared AR FIRST on main, overlap
                # routed_expert_norm + routed_expert_up_proj on side stream.
                ev_routed_ready = torch.cuda.Event()
                ev_routed_ready.record(cur)

                shared_reduced = tensor_model_parallel_all_reduce(shared_partial)

                with torch.cuda.stream(side):
                    side.wait_event(ev_routed_ready)
                    _record_if_tensor(routed_reduced, side)
                    routed_out = mlp.routed_expert_norm(routed_reduced)
                    routed_out, _ = mlp.routed_expert_up_proj(routed_out)
                    ev_side2_done = torch.cuda.Event()
                    ev_side2_done.record(side)

                cur.wait_event(ev_side2_done)
                _record_if_tensor(routed_out, cur)

                connection = layer.ffn_wide_residual
                update = shared_reduced
                extra_update: torch.Tensor | None = routed_out
            else:
                mixer_reduced = tensor_model_parallel_all_reduce(mixer_partial)
                if mlp is not None:
                    assert layer.ffn_wide_residual is not None
                    assert layer.post_attention_layernorm is not None
                    ffn_read = WideRead(
                        layer.ffn_wide_residual,
                        layer.post_attention_layernorm,
                        mlp.w1,
                        store_normed=False,
                    )
                    residual_streams, (ffn_res,) = (
                        layer.attention_wide_residual.write_and_read(
                            residual_streams,
                            mixer_reduced,
                            None,
                            (ffn_read,),
                            reduce_update=False,
                        )
                    )
                    ffn_partial = mlp(ffn_res[1])
                    update = tensor_model_parallel_all_reduce(ffn_partial)
                    extra_update = None
                    connection = layer.ffn_wide_residual
                else:
                    update = mixer_reduced
                    extra_update = None
                    connection = layer.attention_wide_residual

            if layer.next_wide_reads is None:
                if extra_update is not None:
                    update = update.float() + extra_update.float()
                residual_streams = connection.write(residual_streams, update)
                block_input = None
            else:
                residual_streams, block_input = connection.write_and_read(
                    residual_streams,
                    update,
                    extra_update,
                    layer.next_wide_reads(),
                    reduce_update=False,
                )

    if block_input is not None:
        out = block_input[0][0]
        assert out is not None
        return out
    return model.wide_residual_readout.read_normed(residual_streams, model.norm)
