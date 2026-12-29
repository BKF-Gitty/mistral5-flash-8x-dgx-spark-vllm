# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-NCCL sequence-parallel wide-residual execution for ML5 prefill.

Opt-in via ``VLLM_MISTRAL5_PREFILL_SP_RESIDUAL=1`` (default OFF).

Unlike upstream ``sp_residual.py`` (which requires SM100 NVLink ``Sm100GemmRsAr``
and ``CompilationMode.NONE``), this path runs on any CUDA TP>1 cluster (including
8x DGX Spark SM121 over RoCEv2) during eager prefill chunks
(``cudagraph_runtime_mode == CUDAGraphMode.NONE``, ``M >= min_tokens``), outside
``@support_torch_compile`` so decode/verify CUDA graphs and compiled graphs are
completely untouched.

For a full 8,192-token prefill chunk at TP8 (``local_tokens = 1,024``):
- Wide-residual 3-stream read/write/RMSNorm traffic drops 8x across all 92
  sublayer boundaries (``~76 GB -> ~9.5 GB`` LPDDR5x traffic per chunk).
- Replicated MoE projections (``gate``, ``routed_expert_down_proj``,
  ``routed_expert_norm``, ``routed_expert_up_proj``) shrink 8x across all 36
  MoE layers with ZERO increase in total collective wire bytes
  (``ReduceScatter + AllGather == AllReduce`` in NCCL Ring).
- Mixer input (``[local, 5632]``) and routed down-projection output
  (``[local, 1536]``) are packed into a single ``[local, 7168]`` AllGather on
  MoE blocks, eliminating 36 extra collective launches.
- Unaligned chunk lengths (e.g., ``M=1594``, ``M=3916``) are zero-padded along
  dim 0 to a multiple of ``tp_size`` before ReduceScatter and sliced back to
  ``[:num_tokens]`` after AllGather.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn

import vllm.envs as envs
from vllm.config import CUDAGraphMode
from vllm.distributed import (
    get_pp_group,
    get_tp_group,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_reduce_scatter,
)
from vllm.distributed.parallel_state import model_parallel_is_initialized
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.layers.fused_moe.router.custom_routing_router import (
    CustomRoutingRouter,
)
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.models.mistral.mistral_large5.nvidia.gdp import MistralGDPAttention
from vllm.models.mistral.mistral_large5.nvidia.moe import MistralLatentMoE
from vllm.models.mistral.mistral_large5.nvidia.sp_residual import (
    local_router_logits,
)
from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
    WideRead,
    WideReadResult,
    wide_reads,
)
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

if TYPE_CHECKING:
    from vllm.models.mistral.mistral_large5.nvidia.model import (
        MistralLarge5DecoderLayer,
        MistralLarge5Model,
    )

logger = init_logger(__name__)

ENV_PREFILL_SP_RESIDUAL = "VLLM_MISTRAL5_PREFILL_SP_RESIDUAL"
ENV_PREFILL_SP_RESIDUAL_MIN_TOKENS = "VLLM_MISTRAL5_PREFILL_SP_RESIDUAL_MIN_TOKENS"
ENV_PREFILL_SP_PACK_MOE_AG = "VLLM_MISTRAL5_PREFILL_SP_PACK_MOE_AG"
ENV_PREFILL_SP_ROCE_AG_MAX_BYTES = "VLLM_MISTRAL5_PREFILL_SP_ROCE_AG_MAX_BYTES"
ENV_PREFILL_SHORT_OPT = "VLLM_MISTRAL5_PREFILL_SHORT_OPT"
DEFAULT_PREFILL_SP_MIN_TOKENS = 1024
# Keep RoCEnante one-shot all-gather for small metadata gathers (e.g. packed
# top-k, 80 KiB at M=8192) while routing larger activation shards (>256 KiB,
# e.g. M=1024..1488 BF16 activations where 7-to-1 one-shot incast trails ring
# AG) directly through PyNCCL.
DEFAULT_PREFILL_SP_ROCE_AG_MAX_BYTES = 262_144
# Representative short/tail, 1500..8000 prefill, and SP-local token counts
# warmed at startup under VLLM_MISTRAL5_PREFILL_SHORT_OPT=1 so cuBLASLt cubins
# (nvjet_sm121_*) are pre-loaded before serving instead of stalling the first
# 2K-8K prompt or 10K/37K/73K second/tail chunk.
_SHORT_OPT_WARMUP_M_SHAPES = (
    168,
    224,
    256,
    308,
    384,
    512,
    586,
    750,
    1000,
    1024,
    1342,
    1500,
    1788,
    2048,
    2464,
    3000,
    4000,
    4096,
    4681,
    5000,
    6000,
    7000,
    8000,
    8192,
)
_PREFILL_SHORT_WARMED_DEVICES: set[int] = set()

_FALSY = frozenset(("", "0", "false", "no", "off"))


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in _FALSY


def is_prefill_short_opt_enabled() -> bool:
    """Whether ``VLLM_MISTRAL5_PREFILL_SHORT_OPT=1`` enables short-prompt /
    tail-chunk optimizations (eager startup warmup of Humming intervals, FLA
    prefill, SparseMQA prefill, cuBLAS short/tail shapes, and overlap stream;
    cached RS padding scratch; and Humming block_m>=32 data-parallel SP
    overlap)."""
    return _env_flag(ENV_PREFILL_SHORT_OPT, default=False)


def is_prefill_sp_residual_enabled() -> bool:
    """Whether ``VLLM_MISTRAL5_PREFILL_SP_RESIDUAL=1`` opts into SP prefill."""
    return _env_flag(ENV_PREFILL_SP_RESIDUAL, default=False)


def prefill_sp_residual_min_tokens() -> int:
    raw = os.getenv(ENV_PREFILL_SP_RESIDUAL_MIN_TOKENS)
    if raw and raw.strip():
        return max(1, int(raw))
    return DEFAULT_PREFILL_SP_MIN_TOKENS


def is_prefill_sp_pack_moe_ag_enabled() -> bool:
    return _env_flag(ENV_PREFILL_SP_PACK_MOE_AG, default=True)


def prefill_sp_roce_ag_max_bytes() -> int:
    raw = os.getenv(ENV_PREFILL_SP_ROCE_AG_MAX_BYTES)
    if not raw or not raw.strip():
        return DEFAULT_PREFILL_SP_ROCE_AG_MAX_BYTES
    return max(0, int(raw))


def sp_pad_amount(num_tokens: int, tp_size: int) -> int:
    """Number of trailing zero rows needed so ``num_tokens + pad`` divides ``tp_size``."""
    assert tp_size > 0
    return (-num_tokens) % tp_size


def sp_local_tokens(num_tokens: int, tp_size: int) -> int:
    """Rows held per TP rank under sequence-parallel sharding."""
    return (num_tokens + sp_pad_amount(num_tokens, tp_size)) // tp_size


def sp_shard_dim0(x: torch.Tensor, tp_rank: int, tp_size: int) -> torch.Tensor:
    """Slice ``x`` along dim 0 for ``tp_rank``, zero-padding tail rows if needed."""
    num_tokens = x.shape[0]
    local_tokens = sp_local_tokens(num_tokens, tp_size)
    start = tp_rank * local_tokens
    end = min(start + local_tokens, num_tokens)
    if end - start == local_tokens:
        return x[start:end].contiguous()
    out = x.new_zeros((local_tokens, *x.shape[1:]))
    if end > start:
        out[: end - start].copy_(x[start:end])
    return out


def sp_all_gather_dim0(x_local: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """All-gather ``[local_tokens, ...]`` along dim 0 and strip any padding tail.

    Shards larger than ``VLLM_MISTRAL5_PREFILL_SP_ROCE_AG_MAX_BYTES`` (default
    256 KiB) go straight to PyNCCL Ring AllGather when available, avoiding
    RoCEnante 7-to-1 one-shot incast for 512 KiB–2 MiB activation gathers while
    still letting small gathers (such as packed top-k, 80 KiB) use RoCEnante.
    """
    x_contig = x_local.contiguous()
    shard_bytes = x_contig.numel() * x_contig.element_size()
    if shard_bytes > prefill_sp_roce_ag_max_bytes():
        tp_group = get_tp_group()
        dev_comm = getattr(tp_group, "device_communicator", None)
        pynccl = getattr(dev_comm, "pynccl_comm", None)
        if pynccl is not None and not getattr(pynccl, "disabled", True):
            out_shape = (x_contig.shape[0] * tp_group.world_size, *x_contig.shape[1:])
            gathered = torch.empty(out_shape, dtype=x_contig.dtype, device=x_contig.device)
            pynccl.all_gather(gathered, x_contig)
            return gathered if gathered.shape[0] == num_tokens else gathered[:num_tokens]
    gathered = tensor_model_parallel_all_gather(x_contig, dim=0)
    if gathered.shape[0] == num_tokens:
        return gathered
    return gathered[:num_tokens]


def warmup_prefill_short_opt(
    model: "MistralLarge5Model", *, max_num_tokens: int = 8192
) -> None:
    """Eagerly warm prefill side stream, Humming MoE intervals, and short/tail
    cuBLASLt shapes once during ``profile_run`` (zero persistent VRAM, zero
    collectives)."""
    if not (
        is_prefill_short_opt_enabled()
        and current_platform.is_cuda()
        and torch.cuda.is_available()
        and not torch.cuda.is_current_stream_capturing()
    ):
        return
    dev_idx = torch.cuda.current_device()
    if dev_idx in _PREFILL_SHORT_WARMED_DEVICES:
        return
    _PREFILL_SHORT_WARMED_DEVICES.add(dev_idx)

    # 1. Create the MoE-overlap side stream eagerly so first prefill never pays
    #    stream creation overhead.
    from vllm.models.mistral.mistral_large5.nvidia.prefill_moe_comm_overlap import (
        _get_prefill_moe_overlap_stream,
        is_prefill_moe_comm_overlap_enabled,
    )

    if is_prefill_moe_comm_overlap_enabled():
        _get_prefill_moe_overlap_stream()

    # 2. Load every Humming MoE interval cubin (block_m=8, 16, 32, 48, 64, ...)
    #    into the CUDA context on the main stream (avoids lazy cuModuleLoadData
    #    at M=1,788 / M=1,342 inside the overlap side stream during serving).
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingIndexedExperts,
    )

    loaded_humming = 0
    for idx in range(model.start_layer, model.end_layer):
        mlp = getattr(model.layers[idx], "mlp", None)
        if not isinstance(mlp, MistralLatentMoE):
            continue
        routed = getattr(mlp.experts, "routed_experts", None)
        qm = getattr(routed, "quant_method", None)
        mk = getattr(qm, "moe_kernel", None)
        fe = getattr(mk, "fused_experts", None)
        w1 = getattr(routed, "w13_weight", None)
        w2 = getattr(routed, "w2_weight", None)
        if (
            isinstance(fe, HummingIndexedExperts)
            and isinstance(w1, torch.Tensor)
            and isinstance(w2, torch.Tensor)
        ):
            loaded_humming += fe.warmup_all_intervals(w1, w2)

    # 3. Pre-load cuBLASLt kernels (nvjet_sm121_*) for short/tail & SP-local M
    #    buckets across each unique unquantized BF16/FP16 linear (K, N) shape.
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
    from vllm.model_executor.layers.linear import (
        LinearBase,
        UnquantizedLinearMethod,
    )

    m_shapes = tuple(m for m in _SHORT_OPT_WARMUP_M_SHAPES if 0 < m <= max_num_tokens)
    warmed_shapes = 0
    if m_shapes:
        max_m = max(m_shapes)
        # Group unique (K, N, dtype, is_gate) weights by (K, dtype) so only one
        # contiguous activation scratch is alive at a time (<= 52 MB peak).
        by_k: dict[
            tuple[int, torch.dtype, torch.device],
            list[tuple[torch.Tensor, GateLinear | None]],
        ] = {}
        seen_specs: set[tuple[int, int, torch.dtype, bool]] = set()
        for mod in model.modules():
            if not isinstance(mod, LinearBase):
                continue
            if not isinstance(getattr(mod, "quant_method", None), UnquantizedLinearMethod):
                continue
            w = getattr(mod, "weight", None)
            if not (
                isinstance(w, torch.Tensor)
                and w.is_cuda
                and w.ndim == 2
                and w.dtype in (torch.bfloat16, torch.float16)
            ):
                continue
            n_out, k_in = int(w.shape[0]), int(w.shape[1])
            is_gate = isinstance(mod, GateLinear)
            spec = (k_in, n_out, w.dtype, is_gate)
            if spec in seen_specs:
                continue
            seen_specs.add(spec)
            by_k.setdefault((k_in, w.dtype, w.device), []).append(
                (w, mod if is_gate else None)
            )

        with torch.inference_mode():
            for (k_in, dtype, dev), entries in by_k.items():
                x_buf = torch.zeros((max_m, k_in), dtype=dtype, device=dev)
                for w, gate_mod in entries:
                    wt = w.t()
                    for m in m_shapes:
                        xm = x_buf[:m]
                        if gate_mod is not None:
                            gate_mod(xm)
                        else:
                            torch.mm(xm, wt)
                    warmed_shapes += 1
                del x_buf

    logger.info_once(
        "%s=1 startup warmup complete (humming_intervals=%d, cublas_shapes=%d, m_buckets=%s)",
        ENV_PREFILL_SHORT_OPT,
        loaded_humming,
        warmed_shapes,
        m_shapes,
    )


def sp_reduce_scatter_dim0(
    x_full: torch.Tensor,
    num_tokens: int,
    tp_size: int,
    pad_scratch: dict[tuple[torch.device, torch.dtype, tuple[int, ...]], torch.Tensor]
    | None = None,
) -> torch.Tensor:
    """Pad ``[num_tokens, ...]`` with zero rows if unaligned, then reduce-scatter.

    When ``pad_scratch`` is provided (call-scoped inside
    ``forward_prefill_sp_residual`` when ``VLLM_MISTRAL5_PREFILL_SHORT_OPT=1``),
    reuses one padded buffer per ``(device, dtype, tail_shape)`` across layers
    instead of allocating a fresh ``F.pad`` tensor on every sublayer RS call.
    """
    pad = sp_pad_amount(num_tokens, tp_size)
    if pad > 0:
        padded_rows = num_tokens + pad
        if pad_scratch is not None:
            key = (x_full.device, x_full.dtype, tuple(x_full.shape[1:]))
            buf = pad_scratch.get(key)
            if buf is None or buf.shape[0] < padded_rows:
                buf = torch.empty(
                    (padded_rows, *x_full.shape[1:]),
                    dtype=x_full.dtype,
                    device=x_full.device,
                )
                pad_scratch[key] = buf
            view = buf[:padded_rows]
            view[:num_tokens].copy_(x_full)
            view[num_tokens:padded_rows].zero_()
            return tensor_model_parallel_reduce_scatter(view, dim=0)
        # F.pad takes pairs from last dim to first dim.
        pad_spec = (0, 0) * (x_full.ndim - 1) + (0, pad)
        x_full = F.pad(x_full, pad_spec)
    return tensor_model_parallel_reduce_scatter(x_full.contiguous(), dim=0)


def _gather_packed_topk(
    local_weights: torch.Tensor,
    local_ids: torch.Tensor,
    num_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ``(weights [L, K] fp32, ids [L, K] int32)`` into one dim-0 all-gather.

    Uses a bit-exact ``float32`` view when byte size is 16-byte aligned so
    small gathers (e.g. ``1024 x 20 x 4 = 80 KiB``) can take RoCEnante all-gather
    instead of PyNCCL.
    """
    topk = local_weights.shape[-1]
    packed_i32 = torch.cat(
        (local_weights.float().view(torch.int32), local_ids.to(torch.int32)), dim=-1
    ).contiguous()
    if (packed_i32.numel() * 4) % 16 == 0:
        gathered = sp_all_gather_dim0(packed_i32.view(torch.float32), num_tokens)
        gathered_i32 = gathered.view(torch.int32)
    else:
        gathered_i32 = sp_all_gather_dim0(packed_i32, num_tokens)
    weights = gathered_i32[:, :topk].contiguous().view(torch.float32)
    ids = gathered_i32[:, topk:].contiguous()
    return weights, ids


def _plain_reads(reads: tuple[WideRead, ...]) -> tuple[WideRead, ...]:
    """Strip linear pre-quantization hooks so SP reads store plain BF16 normed rows."""
    return tuple(WideRead(read.readout, read.norm) for read in reads)


def _stored_normed(result: WideReadResult) -> torch.Tensor:
    normed = result[0]
    assert normed is not None, "SP prefill wide reads must store normed rows"
    return normed


@contextlib.contextmanager
def _unreduced_sublayers_context(
    layers: list["MistralLarge5DecoderLayer"],
) -> Iterator[None]:
    """Temporarily disable internal TP all-reduces on output projections and
    routed MoE runners so the caller can perform ReduceScatter (or overlapped
    collectives) explicitly."""
    saved_linears: list[tuple[RowParallelLinear, bool]] = []
    saved_runners: list[tuple[Any, bool]] = []
    for layer in layers:
        o_proj = getattr(layer.self_attn, "o_proj", None)
        if isinstance(o_proj, RowParallelLinear) and o_proj.reduce_results:
            saved_linears.append((o_proj, True))
            o_proj.reduce_results = False
        mlp = layer.mlp
        if isinstance(mlp, MistralLatentMoE):
            w2 = mlp.shared_experts.w2
            if isinstance(w2, RowParallelLinear) and w2.reduce_results:
                saved_linears.append((w2, True))
                w2.reduce_results = False
            cfg = mlp.experts.moe_config
            if not cfg.skip_final_all_reduce:
                saved_runners.append((cfg, False))
                cfg.skip_final_all_reduce = True
        elif mlp is not None:
            w2 = getattr(mlp, "w2", None)
            if isinstance(w2, RowParallelLinear) and w2.reduce_results:
                saved_linears.append((w2, True))
                w2.reduce_results = False
    try:
        yield
    finally:
        for linear, prev in saved_linears:
            linear.reduce_results = prev
        for cfg, prev in saved_runners:
            cfg.skip_final_all_reduce = prev


def _run_experts_with_precomputed_routing(
    mlp: MistralLatentMoE,
    routed_input: torch.Tensor,
    router_logits_stub: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """Run ``mlp.experts`` with already-gathered ``(topk_weights, topk_ids)``,
    issuing zero collectives inside the MoE runner."""
    router = mlp.experts.router
    assert isinstance(router, CustomRoutingRouter)
    orig_fn = router.custom_routing_function

    def _return_precomputed(**_kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return topk_weights, topk_ids

    router.custom_routing_function = _return_precomputed
    try:
        return mlp.experts(routed_input, router_logits_stub)
    finally:
        router.custom_routing_function = orig_fn


def _compute_local_moe_prologue(
    mlp: MistralLatentMoE,
    local_shortcut: torch.Tensor,
    num_tokens: int,
    tp_rank: int,
    tp_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run ``gate``, ``sigmoid_bias_routing``, and ``routed_expert_down_proj`` on
    this rank's ``local_tokens`` rows, and gather ``(topk_weights, topk_ids)``.

    Returns ``(local_down [local, D], local_logits_stub [local, E],
    full_topk_weights [M, K], full_topk_ids [M, K])``.
    """
    router = mlp.experts.router
    assert isinstance(router, CustomRoutingRouter)
    local_logits = local_router_logits(mlp.gate, local_shortcut)
    is_padding = get_moe_padding_mask(num_tokens)
    local_padding: torch.Tensor | None = None
    if is_padding is not None:
        local_padding = sp_shard_dim0(is_padding, tp_rank, tp_size)
        pad = sp_pad_amount(num_tokens, tp_size)
        if pad > 0 and tp_rank == tp_size - 1:
            local_padding[-pad:] = True
    local_weights, local_ids = router.custom_routing_function(
        hidden_states=local_shortcut,
        gating_output=local_logits,
        topk=router.top_k,
        renormalize=router.renormalize,
        is_padding=local_padding,
    )
    local_down, _ = mlp.routed_expert_down_proj(local_shortcut)
    full_weights, full_ids = _gather_packed_topk(local_weights, local_ids, num_tokens)
    return local_down, local_logits, full_weights, full_ids


def _model_supports_prefill_sp(model: "MistralLarge5Model") -> bool:
    """Cached structural check on ``model`` (evaluated after weight loading)."""
    cached = getattr(model, "_prefill_sp_supported", None)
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
        for idx in range(model.start_layer, model.end_layer):
            layer = model.layers[idx]
            if getattr(layer, "routed_moe_overlap", None) is not None:
                ok, reason = False, f"layer {idx} has routed_moe_overlap active"
                break
            mlp = getattr(layer, "mlp", None)
            if isinstance(mlp, MistralLatentMoE):
                experts = mlp.experts
                if (
                    experts.is_monolithic
                    or experts._fused_output_is_reduced
                    or not isinstance(
                        getattr(experts, "router", None), CustomRoutingRouter
                    )
                    or experts.moe_config.dp_size != 1
                    or experts.moe_config.pcp_size != 1
                    or experts.moe_config.use_ep
                ):
                    ok, reason = (
                        False,
                        f"layer {idx} experts unsupported "
                        f"(monolithic={experts.is_monolithic}, "
                        f"reduced={experts._fused_output_is_reduced}, "
                        f"router={type(getattr(experts, 'router', None)).__name__}, "
                        f"dp={experts.moe_config.dp_size}, "
                        f"pcp={experts.moe_config.pcp_size}, "
                        f"ep={experts.moe_config.use_ep})",
                    )
                    break

    model._prefill_sp_supported = ok
    if ok:
        logger.info_once(
            "%s=1 active for %s (tp=%d, min_tokens=%d, pack_moe_ag=%s)",
            ENV_PREFILL_SP_RESIDUAL,
            type(model).__name__,
            get_tp_group().world_size,
            prefill_sp_residual_min_tokens(),
            is_prefill_sp_pack_moe_ag_enabled(),
        )
    else:
        logger.warning_once(
            "%s=1 skipped for %s: %s",
            ENV_PREFILL_SP_RESIDUAL,
            type(model).__name__,
            reason,
        )
    return ok


def can_run_prefill_sp_residual(
    model: "MistralLarge5Model",
    num_tokens: int,
    intermediate_tensors: IntermediateTensors | None,
) -> bool:
    """Whether this forward pass should execute the pure-NCCL SP prefill path."""
    if not is_prefill_sp_residual_enabled():
        return False
    if intermediate_tensors is not None:
        return False
    if num_tokens < prefill_sp_residual_min_tokens():
        return False
    if envs.VLLM_BATCH_INVARIANT:
        return False
    if not current_platform.is_cuda():
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    if get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE:
        return False
    return _model_supports_prefill_sp(model)


def _run_mixer(
    layer: "MistralLarge5DecoderLayer",
    positions: torch.Tensor,
    mixer_input: torch.Tensor,
) -> torch.Tensor:
    if isinstance(layer.self_attn, MistralGDPAttention):
        return layer.self_attn(positions, mixer_input, qkv_gate_input=mixer_input)
    return layer.self_attn(mixer_input, normed_hidden_states=mixer_input)


def forward_prefill_sp_residual(
    model: "MistralLarge5Model",
    input_ids: torch.Tensor | None,
    positions: torch.Tensor,
    inputs_embeds: torch.Tensor | None = None,
    *,
    moe_overlap_fn: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    | None = None,
) -> torch.Tensor:
    """Execute ``MistralLarge5Model`` with sharded wide-residual streams and
    local MoE prologue/epilogue for large eager prefill chunks.

    ``moe_overlap_fn`` is an optional hook used by
    ``VLLM_MISTRAL5_PREFILL_MOE_COMM_OVERLAP=1`` to overlap routed MoE compute
    with the mixer/FFN NCCL collectives on a dedicated side stream.
    """
    tp_group = get_tp_group()
    tp_rank = tp_group.rank_in_group
    tp_size = tp_group.world_size
    pack_moe_ag = is_prefill_sp_pack_moe_ag_enabled()

    if inputs_embeds is not None:
        hidden_states = inputs_embeds
    else:
        assert input_ids is not None
        hidden_states = model.embed_input_ids(input_ids)

    num_tokens = positions.shape[-1]
    assert hidden_states.shape[0] == num_tokens
    # Shard BEFORE repeating across num_residual_streams to cut transient
    # allocation and copy bandwidth by tp_size (e.g., 34 MB vs 277 MB).
    local_hidden = sp_shard_dim0(hidden_states, tp_rank, tp_size)
    if model.residual_in_fp32:
        local_hidden = local_hidden.float()
    local_streams = local_hidden.repeat(1, model.num_residual_streams)

    layers = [model.layers[idx] for idx in range(model.start_layer, model.end_layer)]
    block_input: tuple[WideReadResult, ...] | None = None
    # Call-scoped scratch buffer for unaligned RS zero-padding (freed on return,
    # zero persistent VRAM footprint during decode).
    pad_scratch: (
        dict[tuple[torch.device, torch.dtype, tuple[int, ...]], torch.Tensor] | None
    ) = {} if (is_prefill_short_opt_enabled() and sp_pad_amount(num_tokens, tp_size) > 0) else None

    with _unreduced_sublayers_context(layers):
        for layer in layers:
            if block_input is None:
                _, block_input = wide_reads(
                    local_streams, _plain_reads(layer.input_reads())
                )

            local_normed_mixer = _stored_normed(block_input[0])
            mlp = layer.mlp

            if isinstance(mlp, MistralLatentMoE):
                local_shortcut = _stored_normed(block_input[1])
                local_down, local_logits, topk_weights, topk_ids = (
                    _compute_local_moe_prologue(
                        mlp, local_shortcut, num_tokens, tp_rank, tp_size
                    )
                )
                if pack_moe_ag and local_normed_mixer.dtype == local_down.dtype:
                    packed_in = torch.cat((local_normed_mixer, local_down), dim=-1)
                    packed_full = sp_all_gather_dim0(packed_in, num_tokens)
                    h_dim = local_normed_mixer.shape[-1]
                    mixer_input = packed_full[:, :h_dim].contiguous()
                    routed_input = packed_full[:, h_dim:].contiguous()
                else:
                    mixer_input = sp_all_gather_dim0(local_normed_mixer, num_tokens)
                    routed_input = sp_all_gather_dim0(local_down, num_tokens)

                mixer_partial = _run_mixer(layer, positions, mixer_input)
                assert layer.ffn_wide_residual is not None
                assert layer.post_attention_layernorm is not None
                ffn_read = WideRead(
                    layer.ffn_wide_residual, layer.post_attention_layernorm
                )

                if moe_overlap_fn is not None:
                    local_streams, shared_local, routed_local = moe_overlap_fn(
                        layer=layer,
                        mlp=mlp,
                        local_streams=local_streams,
                        mixer_partial=mixer_partial,
                        ffn_read=ffn_read,
                        routed_input=routed_input,
                        local_logits=local_logits,
                        topk_weights=topk_weights,
                        topk_ids=topk_ids,
                        num_tokens=num_tokens,
                        tp_size=tp_size,
                        pad_scratch=pad_scratch,
                    )
                else:
                    mixer_local = sp_reduce_scatter_dim0(
                        mixer_partial, num_tokens, tp_size, pad_scratch=pad_scratch
                    )
                    local_streams, (ffn_res,) = (
                        layer.attention_wide_residual.write_and_read(
                            local_streams,
                            mixer_local,
                            None,
                            (ffn_read,),
                            reduce_update=False,
                        )
                    )
                    ffn_input = sp_all_gather_dim0(
                        _stored_normed(ffn_res), num_tokens
                    )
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

                connection = layer.ffn_wide_residual
                update_local: torch.Tensor = shared_local
                extra_local: torch.Tensor | None = routed_local
            else:
                mixer_input = sp_all_gather_dim0(local_normed_mixer, num_tokens)
                mixer_partial = _run_mixer(layer, positions, mixer_input)
                mixer_local = sp_reduce_scatter_dim0(
                    mixer_partial, num_tokens, tp_size, pad_scratch=pad_scratch
                )
                if mlp is not None:
                    assert layer.ffn_wide_residual is not None
                    assert layer.post_attention_layernorm is not None
                    ffn_read = WideRead(
                        layer.ffn_wide_residual, layer.post_attention_layernorm
                    )
                    local_streams, (ffn_res,) = (
                        layer.attention_wide_residual.write_and_read(
                            local_streams,
                            mixer_local,
                            None,
                            (ffn_read,),
                            reduce_update=False,
                        )
                    )
                    ffn_input = sp_all_gather_dim0(
                        _stored_normed(ffn_res), num_tokens
                    )
                    ffn_partial = mlp(ffn_input)
                    update_local = sp_reduce_scatter_dim0(
                        ffn_partial, num_tokens, tp_size, pad_scratch=pad_scratch
                    )
                    extra_local = None
                    connection = layer.ffn_wide_residual
                else:
                    update_local = mixer_local
                    extra_local = None
                    connection = layer.attention_wide_residual

            if layer.next_wide_reads is None:
                if extra_local is not None:
                    update_local = update_local.float() + extra_local.float()
                local_streams = connection.write(local_streams, update_local)
                block_input = None
            else:
                local_streams, block_input = connection.write_and_read(
                    local_streams,
                    update_local,
                    extra_local,
                    _plain_reads(layer.next_wide_reads()),
                    reduce_update=False,
                )

    if block_input is not None:
        local_out = _stored_normed(block_input[0])
    else:
        local_out = model.wide_residual_readout.read_normed(local_streams, model.norm)
    return sp_all_gather_dim0(local_out, num_tokens)
