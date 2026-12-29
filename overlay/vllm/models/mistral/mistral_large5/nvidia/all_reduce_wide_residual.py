# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused TP all-reduce + wide-residual write/read + RMSNorm + MXFP8 custom op.

Provides `torch.ops.vllm.mistral_large5_fused_allreduce_wide_write_read_rms_norm`
plus lazy workspace initialization and warmup for Blackwell MNNVL GPUs. Whenever
an invocation is ineligible at run time (large prefill `M > max_tokens`, missing
MNNVL multicast, non-Blackwell GPU, or `VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0`),
it falls back to `get_tp_group().all_reduce(update)` followed by the existing
Triton `mistral_large5_fused_wide_write_read_rms_norm` kernel.
"""

import importlib.util
import logging
import os
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather
from vllm.distributed.parallel_state import (
    get_dcp_world_size_and_rank,
    model_parallel_is_initialized,
)
from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
    _fused_wide_write_read_rms_norm,
    _fused_wide_write_read_rms_norm_fake,
    _Outputs,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

if TYPE_CHECKING:
    from vllm.models.mistral.mistral_large5.nvidia import (
        _all_reduce_wide_residual_cutedsl as _cutedsl,
    )
    from vllm.models.mistral.mistral_large5.nvidia._roce_wide_residual_ops import (
        RoceWideResidual,
    )

    AllReduceWideResidual = _cutedsl.AllReduceWideResidual

logger = logging.getLogger(__name__)

_VEC_BF16 = 8
_WARP_SIZE = 32
_MAX_THREADS_PER_BLOCK = 1024


def _align_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def pick_geometry(hidden_size: int, num_tokens: int) -> tuple[bool, int, int]:
    """Return `(reduced_input, cluster_size, threads)` tuned for 4xGB300.

    - `M <= 32`: one-shot LL with largest feasible cluster (8x96 for H=5632).
    - `32 < M <= 64`: two-shot BT with mid cluster (4x192 for H=5632).
    - `M > 64`: two-shot BT with 1 CTA/token where possible (1x704 for H=5632).
    """
    if hidden_size <= 0 or hidden_size % _VEC_BF16 != 0:
        raise ValueError(
            f"hidden_size={hidden_size} must be positive and divisible by {_VEC_BF16}"
        )
    fragments = hidden_size // _VEC_BF16
    cluster_sizes: tuple[int, ...]
    if num_tokens <= 32:
        reduced_input, cluster_sizes, min_threads = False, (8, 4, 2, 1), 64
    elif num_tokens <= 64:
        reduced_input, cluster_sizes, min_threads = True, (4, 2, 1), 64
    else:
        reduced_input, cluster_sizes, min_threads = True, (1, 2, 4, 8), 32
    for cs in cluster_sizes:
        threads = _align_up((fragments + cs - 1) // cs, _WARP_SIZE)
        if min_threads <= threads <= _MAX_THREADS_PER_BLOCK:
            return (reduced_input, cs, threads)
    raise ValueError(
        f"Unsupported hidden_size={hidden_size} for fused AR+wide-residual "
        f"(fragments={fragments} cannot fit in <=8 CTAs x 1024 threads)"
    )


def geometries_for_hidden(hidden_size: int) -> tuple[tuple[bool, int, int], ...]:
    """Distinct `(reduced_input, cluster_size, threads)` regimes for `hidden_size`."""
    seen: list[tuple[bool, int, int]] = []
    for sample_m in (1, 64, 128):
        geom = pick_geometry(hidden_size, sample_m)
        if geom not in seen:
            seen.append(geom)
    return tuple(seen)


# Canonical ML5 wide-residual variant flag tuples:
# (has_extra_update, store_normed1, quantize1, read2, store_normed2, quantize2)
_ML5_BF16_VARIANTS: tuple[tuple[bool, bool, bool, bool, bool, bool], ...] = (
    (False, True, False, False, False, False),
    (True, True, False, False, False, False),
    (True, True, False, True, True, False),
    (False, True, False, True, True, False),
)
_ML5_MXFP8_VARIANTS: tuple[tuple[bool, bool, bool, bool, bool, bool], ...] = (
    (False, False, True, False, False, False),
    (False, True, True, False, False, False),
    (True, True, True, False, False, False),
    (False, False, True, True, True, False),
    (False, True, True, True, True, False),
    (False, True, True, True, True, True),
    (True, True, True, True, True, False),
    (True, True, True, True, True, True),
)

# Keyed by (id(device_group), hidden_size, num_streams); None caches init failure.
_WORKSPACE_CACHE: dict[
    tuple[int, int, int], "AllReduceWideResidual | RoceWideResidual | None"
] = {}
_CAPTURED_FALLBACK_WARNED: set[tuple[bool, bool, bool, bool, bool, bool]] = set()


def _max_fused_tokens() -> int:
    val = int(os.getenv("VLLM_MISTRAL_FUSED_AR_WIDE_MAX_TOKENS", "1024"))
    assert val > 0, f"Expected VLLM_MISTRAL_FUSED_AR_WIDE_MAX_TOKENS > 0, got {val}"
    return val


def _cutedsl_deps_available() -> bool:
    return all(
        importlib.util.find_spec(module) is not None
        for module in (
            "cutlass.cute",
            "flashinfer.comm.mnnvl_cutedsl.cute_dsl_primitives",
            "vllm.models.common.ops.moe_tail_fusion.primitives",
            "vllm.models.deepseek_v41.nvidia.ops.cute_dsl.all_reduce_mhc",
        )
    )


def is_fused_allreduce_wide_residual_enabled(
    hidden_size: int,
    *,
    tp_size: int | None = None,
    dcp_size: int = 1,
) -> bool:
    """Whether the fused CuTe DSL all-reduce + wide-residual path should be wired.

    When `VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL` is unset (`None`), it is on for
    TP2 to TP8 without DCP or with DCP equal to TP. Setting the env var to `1`
    also allows other DCP sizes up to TP8; `0` disables everywhere.
    """
    from vllm.models.mistral.mistral_large5.nvidia._roce_wide_residual_ops import (
        is_rocenante_fused_wide_residual_enabled,
    )

    if not envs.VLLM_BATCH_INVARIANT and is_rocenante_fused_wide_residual_enabled(
        hidden_size, tp_size=tp_size, dcp_size=dcp_size
    ):
        return True

    raw = os.getenv("VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL")
    flag = None if raw is None else bool(int(raw))
    if flag is False:
        return False
    if tp_size is not None:
        if tp_size <= 1 or tp_size > 8:
            return False
        if flag is None and dcp_size not in (1, tp_size):
            return False
    if envs.VLLM_BATCH_INVARIANT or not current_platform.is_cuda():
        return False
    if hidden_size <= 256 or hidden_size > 65536 or hidden_size % _VEC_BF16 != 0:
        return False
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability()[0] < 10:
        return False
    return _cutedsl_deps_available()


def _get_or_create_workspace(
    hidden_size: int, num_streams: int
) -> "AllReduceWideResidual | RoceWideResidual | None":
    if not model_parallel_is_initialized():
        return None
    tp_group = get_tp_group()
    if tp_group.world_size <= 1 or tp_group.world_size > 8:
        return None
    device_group = tp_group.device_group
    key = (id(device_group), hidden_size, num_streams)
    if key in _WORKSPACE_CACHE:
        return _WORKSPACE_CACHE[key]
    dcp_size = get_dcp_world_size_and_rank()[0]
    if not is_fused_allreduce_wide_residual_enabled(
        hidden_size,
        tp_size=tp_group.world_size,
        dcp_size=dcp_size,
    ):
        return None
    if torch.cuda.is_current_stream_capturing():
        return None

    from vllm.models.mistral.mistral_large5.nvidia._roce_wide_residual_ops import (
        RoceWideResidual,
        is_rocenante_fused_wide_residual_enabled,
    )

    if is_rocenante_fused_wide_residual_enabled(
        hidden_size, tp_size=tp_group.world_size, dcp_size=dcp_size
    ):
        try:
            roce_op = RoceWideResidual(
                tp_group.device_communicator.roce_ar_comm,
                hidden_size=hidden_size,
                num_streams=num_streams,
            )
        except Exception:  # noqa: BLE001 - fall back cleanly to unfused RoCE+Triton
            logger.warning(
                "RoCEnante fused all-reduce + wide-residual initialization failed; "
                "falling back to unfused all-reduce + Triton.",
                exc_info=True,
            )
            _WORKSPACE_CACHE[key] = None
            return None
        _WORKSPACE_CACHE[key] = roce_op
        return roce_op

    from vllm.models.mistral.mistral_large5.nvidia import (
        _all_reduce_wide_residual_cutedsl as _cutedsl,
    )

    AllReduceWideResidual = _cutedsl.AllReduceWideResidual
    MnnvlUnavailableError = _cutedsl.MnnvlUnavailableError

    try:
        op = AllReduceWideResidual(
            hidden_size=hidden_size,
            num_streams=num_streams,
            max_num_tokens=_max_fused_tokens(),
            group=device_group,
            device=torch.device("cuda", torch.accelerator.current_device_index()),
            enable_pdl=current_platform.is_arch_support_pdl(),
        )
    except MnnvlUnavailableError:
        logger.warning(
            "NVLink multicast/peer mapping unavailable for fused all-reduce + "
            "wide-residual; falling back to unfused all-reduce + Triton.",
            exc_info=True,
        )
        _WORKSPACE_CACHE[key] = None
        return None
    _WORKSPACE_CACHE[key] = op
    return op


def warmup_fused_allreduce_wide_residual(
    *,
    hidden_size: int,
    num_streams: int,
    has_mxfp8: bool = True,
) -> bool:
    """Eagerly allocate the symmetric-memory workspace and compile CuTe DSL
    variants before vLLM starts CUDA graph capture."""
    op = _get_or_create_workspace(hidden_size, num_streams)
    if op is None:
        return False
    from vllm.models.mistral.mistral_large5.nvidia._roce_wide_residual_ops import (
        RoceWideResidual,
    )

    if isinstance(op, RoceWideResidual):
        logger.info(
            "ROCENANTE_FUSED_WIDE_RESIDUAL_READY tp=%d hidden=%d streams=%d "
            "max_tokens=%d rails=%d",
            op.tp,
            op.hidden_size,
            op.num_streams,
            op.capacity,
            op._rt.rail_count,
        )
        return True
    combos = (
        _ML5_BF16_VARIANTS + _ML5_MXFP8_VARIANTS
        if has_mxfp8 and hidden_size % 128 == 0
        else _ML5_BF16_VARIANTS
    )
    op.warmup_variants(combos)
    logger.info(
        "Initialized fused CuTe DSL all-reduce + wide-residual workspace "
        "(tp=%d, hidden=%d, streams=%d, max_tokens=%d, variants=%d).",
        op.tp,
        op.hidden_size,
        op.num_streams,
        op.capacity,
        len(op._consumers),
    )
    return True


def _fused_allreduce_wide_write_read_rms_norm(
    streams: torch.Tensor,
    update: torch.Tensor | None,
    extra_update: torch.Tensor | None,
    write_logit: torch.Tensor | None,
    retention_logit: torch.Tensor | None,
    max_forget: float,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    store_normed: bool,
    quantize: bool,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    eps2: float,
    store_normed2: bool,
    quantize2: bool,
    prefetch_weight: torch.Tensor | None = None,
) -> _Outputs:
    """Fuse `tp_all_reduce(update)` into wide-residual write+read+RMSNorm.

    Falls back to an explicit TP all-reduce + Triton wide-residual kernel when
    ineligible (e.g., `M > max_fused_tokens`, non-FP32 streams, non-BF16 update,
    or unavailable MNNVL symmetric memory).
    """
    assert update is not None, "fused all-reduce wide-residual requires an update"
    assert write_logit is not None and retention_logit is not None, (
        "fused all-reduce wide-residual requires write_logit and retention_logit"
    )
    num_tokens, width = streams.shape
    hidden_size = weight.shape[0]
    num_streams = width // hidden_size

    if num_tokens == 0:
        return _fused_wide_write_read_rms_norm_fake(
            streams,
            update,
            extra_update,
            write_logit,
            retention_logit,
            max_forget,
            read_logit,
            weight,
            eps,
            store_normed,
            quantize,
            read_logit2,
            weight2,
            eps2,
            store_normed2,
            quantize2,
        )

    op = (
        _get_or_create_workspace(hidden_size, num_streams)
        if (
            streams.dtype in (torch.float32, torch.bfloat16)
            and (
                update.dtype == torch.bfloat16
                or (update.dtype == torch.float32 and extra_update is None)
            )
            and weight.dtype == torch.bfloat16
            and (weight2 is None or weight2.dtype == torch.bfloat16)
            and (extra_update is None or extra_update.dtype == torch.bfloat16)
            and streams.is_contiguous()
            and update.is_contiguous()
            and (extra_update is None or extra_update.is_contiguous())
            and width == num_streams * hidden_size
        )
        else None
    )

    if op is not None:
        from vllm.models.mistral.mistral_large5.nvidia._roce_wide_residual_ops import (
            RoceWideResidual,
        )

        if isinstance(op, RoceWideResidual):
            update_is_fp32 = update.dtype == torch.float32
            cap = op.capacity_fp32 if update_is_fp32 else op.capacity
            read2 = read_logit2 is not None
            flags = op.encode_flags(
                has_extra_update=extra_update is not None,
                store_normed1=store_normed,
                quantize1=quantize,
                read2=read2,
                store_normed2=read2 and store_normed2,
                quantize2=read2 and quantize2,
            )
            flags_ok = (
                op.supports_flags_fp32(flags)
                if update_is_fp32
                else op.supports_flags(flags)
            )
            logits_ok = (
                num_tokens <= cap
                and write_logit.dtype == torch.float32
                and retention_logit.dtype == torch.float32
                and read_logit.dtype == torch.float32
                and write_logit.is_contiguous()
                and retention_logit.is_contiguous()
                and read_logit.is_contiguous()
                and (
                    not read2
                    or (
                        read_logit2 is not None
                        and read_logit2.dtype == torch.float32
                        and read_logit2.is_contiguous()
                        and weight2 is not None
                        and weight2.is_contiguous()
                    )
                )
                and weight.is_contiguous()
            )
            if logits_ok and flags_ok:
                outputs = _fused_wide_write_read_rms_norm_fake(
                    streams,
                    update,
                    extra_update,
                    write_logit,
                    retention_logit,
                    max_forget,
                    read_logit,
                    weight,
                    eps,
                    store_normed,
                    quantize,
                    read_logit2,
                    weight2,
                    eps2,
                    store_normed2,
                    quantize2,
                )
                new_streams, out1, q1, scales1, out2, q2, scales2 = outputs
                # Keep the fork inside this custom op so compilation cannot
                # move it over the exchange. No branches on symbolic M.
                after_p1 = None
                run_prefetch = None
                if prefetch_weight is not None and num_tokens <= 8 and op.tp == 8:
                    from .sm121_l2_prefetch import (
                        fork_prefetch,
                        is_l2_prefetch_post_p1_enabled,
                        prepare_deferred_prefetch,
                    )

                    if is_l2_prefetch_post_p1_enabled():
                        deferred = prepare_deferred_prefetch(
                            prefetch_weight,
                            read2=read2,
                            update_is_fp32=update_is_fp32,
                        )
                        if deferred is not None:
                            after_p1, run_prefetch = deferred
                    else:
                        run_prefetch = fork_prefetch(prefetch_weight)
                run_extra = {"after_p1": after_p1} if after_p1 is not None else {}
                op.run_into(
                    partial=update,
                    streams=streams,
                    extra_update=extra_update,
                    write_logit=write_logit,
                    retention_logit=retention_logit,
                    max_forget=max_forget,
                    read_logit1=read_logit,
                    gamma1=weight,
                    eps1=eps,
                    read_logit2=read_logit2,
                    gamma2=weight2,
                    eps2=eps2,
                    flags=flags,
                    outputs=(
                        new_streams,
                        out1 if store_normed else None,
                        q1 if quantize else None,
                        scales1 if quantize else None,
                        out2 if (read2 and store_normed2) else None,
                        q2 if (read2 and quantize2) else None,
                        scales2 if (read2 and quantize2) else None,
                    ),
                    update_is_fp32=update_is_fp32,
                    **run_extra,
                )
                if run_prefetch is not None:
                    run_prefetch()
                return outputs
        elif (
            num_tokens <= op.capacity
            and streams.dtype == torch.float32
            and update.dtype == torch.bfloat16
        ):
            from vllm.models.mistral.mistral_large5.nvidia import (
                _all_reduce_wide_residual_cutedsl as _cutedsl,
            )

            WideResidualVariant = _cutedsl.WideResidualVariant

            read2 = read_logit2 is not None
            reduced_input, cs, th = pick_geometry(hidden_size, num_tokens)
            variant = WideResidualVariant(
                has_extra_update=extra_update is not None,
                store_normed1=store_normed,
                quantize1=quantize,
                read2=read2,
                store_normed2=read2 and store_normed2,
                quantize2=read2 and quantize2,
                reduced_input=reduced_input,
                cluster_size=cs,
                threads=th,
            )
            # Never invoke CuTe DSL JIT compilation inside CUDA graph capture.
            if not torch.cuda.is_current_stream_capturing() or op.has_variant(variant):
                outputs = _fused_wide_write_read_rms_norm_fake(
                    streams,
                    update,
                    extra_update,
                    write_logit,
                    retention_logit,
                    max_forget,
                    read_logit,
                    weight,
                    eps,
                    store_normed,
                    quantize,
                    read_logit2,
                    weight2,
                    eps2,
                    store_normed2,
                    quantize2,
                )
                new_streams, out1, q1, scales1, out2, q2, scales2 = outputs
                op.run_into(
                    partial=update,
                    streams=streams,
                    extra_update=extra_update,
                    write_logit=write_logit,
                    retention_logit=retention_logit,
                    max_forget=max_forget,
                    read_logit1=read_logit,
                    gamma1=weight,
                    eps1=eps,
                    read_logit2=read_logit2,
                    gamma2=weight2,
                    eps2=eps2,
                    variant=variant,
                    outputs=(
                        new_streams,
                        out1 if store_normed else None,
                        q1 if quantize else None,
                        scales1 if quantize else None,
                        out2 if (read2 and store_normed2) else None,
                        q2 if (read2 and quantize2) else None,
                        scales2 if (read2 and quantize2) else None,
                    ),
                )
                return outputs

            flags_key = (
                variant.has_extra_update,
                variant.store_normed1,
                variant.quantize1,
                variant.read2,
                variant.store_normed2,
                variant.quantize2,
            )
            if flags_key not in _CAPTURED_FALLBACK_WARNED:
                _CAPTURED_FALLBACK_WARNED.add(flags_key)
                logger.warning(
                    "Unwarmed CuTe DSL wide-residual variant %s seen during CUDA "
                    "graph capture; falling back to unfused all-reduce + Triton.",
                    variant,
                )

    reduced = (
        get_tp_group().all_reduce(update)
        if model_parallel_is_initialized() and get_tp_group().world_size > 1
        else update
    )
    return _fused_wide_write_read_rms_norm(
        streams,
        reduced,
        extra_update,
        write_logit,
        retention_logit,
        max_forget,
        read_logit,
        weight,
        eps,
        store_normed,
        quantize,
        read_logit2,
        weight2,
        eps2,
        store_normed2,
        quantize2,
    )


direct_register_custom_op(
    op_name="mistral_large5_fused_allreduce_wide_write_read_rms_norm",
    op_func=_fused_allreduce_wide_write_read_rms_norm,
    fake_impl=_fused_wide_write_read_rms_norm_fake,
)


_GatherOutputs = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]


def gather_down_gate_packed(
    down_slice: torch.Tensor,
    gate_slice: torch.Tensor,
    tp_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather sharded `(down_slice [M, D/TP] bf16, gate_slice [M, E/TP] fp32)`
    into contiguous `([M, D] bf16, [M, E] fp32)` in ONE packed all-gather.

    Packing both slices into one BF16 `[M, D/TP + 2*E/TP]` tensor uses a single
    collective (RoCEnante up to `VLLM_ROCENANTE_GATHER_MAX_SIZE`, PyNCCL above)
    and preserves every bit of FP32 `gate_slice` via `view(bfloat16)->view(float32)`.
    """
    m, d_local = down_slice.shape
    e_local = gate_slice.shape[-1]
    if tp_size <= 1:
        return down_slice.contiguous(), gate_slice.contiguous()
    if m == 0:
        return (
            down_slice.new_empty((0, d_local * tp_size)),
            gate_slice.new_empty((0, e_local * tp_size)),
        )
    down_c = down_slice.contiguous()
    gate_c = gate_slice.contiguous()
    if down_c.dtype == torch.bfloat16 and gate_c.dtype == torch.float32:
        gate_as_bf16 = gate_c.view(torch.bfloat16)
        packed = torch.cat((down_c, gate_as_bf16), dim=-1)
        gathered = tensor_model_parallel_all_gather(packed, dim=-1)
        g3d = gathered.view(m, tp_size, d_local + e_local * 2)
        down_out = g3d[:, :, :d_local].contiguous().view(m, d_local * tp_size)
        gate_out = (
            g3d[:, :, d_local:]
            .contiguous()
            .view(torch.float32)
            .view(m, e_local * tp_size)
        )
        return down_out, gate_out
    down_out = tensor_model_parallel_all_gather(down_c, dim=-1)
    gate_out = tensor_model_parallel_all_gather(gate_c, dim=-1)
    return down_out, gate_out


def _fused_allreduce_wide_write_read_rms_norm_gather_fake(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    store_normed: bool,
    quantize: bool,
    down_slice: torch.Tensor,
    gate_slice: torch.Tensor,
    tp_size: int,
) -> _GatherOutputs:
    new_streams, out1, q1, scales1, _, _, _ = _fused_wide_write_read_rms_norm_fake(
        streams,
        update,
        None,
        write_logit,
        retention_logit,
        max_forget,
        read_logit,
        weight,
        eps,
        store_normed,
        quantize,
        None,
        None,
        0.0,
        False,
        False,
    )
    m = streams.shape[0]
    down_out = down_slice.new_empty((m, down_slice.shape[-1] * tp_size))
    gate_out = gate_slice.new_empty((m, gate_slice.shape[-1] * tp_size))
    return new_streams, out1, q1, scales1, down_out, gate_out


def _fused_allreduce_wide_write_read_rms_norm_gather(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    store_normed: bool,
    quantize: bool,
    down_slice: torch.Tensor,
    gate_slice: torch.Tensor,
    tp_size: int,
) -> _GatherOutputs:
    """Fused mixer wide-residual all-reduce + down_proj/gate all-gather.

    For `M <= RoceWideResidual.capacity_gather` (up to 32 tokens by default),
    piggybacks `down_slice` and `gate_slice` onto the mixer wide-residual RoCE
    packet so zero collectives are added. When RoCEnante is unavailable or
    exceeded by an explicit caller, falls back to standard mixer wide-residual +
    one packed `tensor_model_parallel_all_gather` for `(down_slice, gate_slice)`.
    """
    num_tokens, width = streams.shape
    hidden_size = weight.shape[0]
    num_streams = width // hidden_size

    if num_tokens == 0:
        return _fused_allreduce_wide_write_read_rms_norm_gather_fake(
            streams,
            update,
            write_logit,
            retention_logit,
            max_forget,
            read_logit,
            weight,
            eps,
            store_normed,
            quantize,
            down_slice,
            gate_slice,
            tp_size,
        )

    op = (
        _get_or_create_workspace(hidden_size, num_streams)
        if (
            streams.dtype in (torch.float32, torch.bfloat16)
            and update.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and down_slice.dtype == torch.bfloat16
            and gate_slice.dtype == torch.float32
            and streams.is_contiguous()
            and update.is_contiguous()
            and width == num_streams * hidden_size
        )
        else None
    )

    if op is not None:
        from vllm.models.mistral.mistral_large5.nvidia._roce_wide_residual_ops import (
            _SUPPORTED_GATHER_DOWN,
            _SUPPORTED_GATHER_GATE,
            RoceWideResidual,
        )

        if isinstance(op, RoceWideResidual):
            flags = op.encode_flags(
                has_extra_update=False,
                store_normed1=store_normed,
                quantize1=quantize,
                read2=False,
                store_normed2=False,
                quantize2=False,
            )
            down_c = down_slice if down_slice.is_contiguous() else down_slice.contiguous()
            gate_c = gate_slice if gate_slice.is_contiguous() else gate_slice.contiguous()
            eligible = (
                tp_size == op.tp
                and num_tokens <= op.capacity_gather
                and op.supports_flags_gather(flags)
                and down_c.shape[-1] * tp_size == _SUPPORTED_GATHER_DOWN
                and gate_c.shape[-1] * tp_size == _SUPPORTED_GATHER_GATE
                and write_logit.dtype == torch.float32
                and retention_logit.dtype == torch.float32
                and read_logit.dtype == torch.float32
                and write_logit.is_contiguous()
                and retention_logit.is_contiguous()
                and read_logit.is_contiguous()
                and weight.is_contiguous()
            )
            if eligible:
                outputs = _fused_allreduce_wide_write_read_rms_norm_gather_fake(
                    streams,
                    update,
                    write_logit,
                    retention_logit,
                    max_forget,
                    read_logit,
                    weight,
                    eps,
                    store_normed,
                    quantize,
                    down_c,
                    gate_c,
                    tp_size,
                )
                new_streams, out1, q1, scales1, down_out, gate_out = outputs
                op.run_into_with_gather(
                    partial=update,
                    streams=streams,
                    write_logit=write_logit,
                    retention_logit=retention_logit,
                    max_forget=max_forget,
                    read_logit1=read_logit,
                    gamma1=weight,
                    eps1=eps,
                    flags=flags,
                    down_slice=down_c,
                    gate_slice=gate_c,
                    outputs=(
                        new_streams,
                        out1 if store_normed else None,
                        q1 if quantize else None,
                        scales1 if quantize else None,
                        down_out,
                        gate_out,
                    ),
                )
                return outputs

    new_streams, out1, q1, scales1, _, _, _ = _fused_allreduce_wide_write_read_rms_norm(
        streams,
        update,
        None,
        write_logit,
        retention_logit,
        max_forget,
        read_logit,
        weight,
        eps,
        store_normed,
        quantize,
        None,
        None,
        0.0,
        False,
        False,
    )
    down_out, gate_out = gather_down_gate_packed(down_slice, gate_slice, tp_size)
    return new_streams, out1, q1, scales1, down_out, gate_out


direct_register_custom_op(
    op_name="mistral_large5_fused_allreduce_wide_write_read_rms_norm_gather",
    op_func=_fused_allreduce_wide_write_read_rms_norm_gather,
    fake_impl=_fused_allreduce_wide_write_read_rms_norm_gather_fake,
)


# ---------------------------------------------------------------------------
# Split-phase non-blocking RoCEnante custom ops for single-stream DECODE overlap
# ---------------------------------------------------------------------------


def _get_roce_split_op() -> "RoceWideResidual | None":
    """Return the active RoceWideResidual workspace (hidden=5632, streams=3), else None."""
    from vllm.models.mistral.mistral_large5.nvidia._roce_wide_residual_ops import (
        _SUPPORTED_HIDDEN,
        _SUPPORTED_STREAMS,
        RoceWideResidual,
    )

    op = _get_or_create_workspace(_SUPPORTED_HIDDEN, _SUPPORTED_STREAMS)
    return op if isinstance(op, RoceWideResidual) else None


def _require_split_fallback_safe(op: "RoceWideResidual | None") -> None:
    # Only a no-op start can fall back. Never stage another operation at
    # the outstanding epoch, even if the fallback would bypass RoCE.
    if op is not None:
        with op._rt._lock:
            op._rt._require_no_split()
            if getattr(op, "_split_prefetch_join", None) is not None:
                raise RuntimeError(
                    "Dangling _split_prefetch_join on RoCE split fallback path"
                )


def _roce_ar_bf16_start_fake(partial: torch.Tensor) -> torch.Tensor:
    return partial.new_empty((1,), dtype=torch.int8)


def _roce_ar_bf16_start(partial: torch.Tensor) -> torch.Tensor:
    """Start non-blocking RoCEnante BF16 all-reduce on the current CUDA stream.

    Returns a 1-byte token tensor that MUST be passed into
    `mistral_large5_roce_ar_bf16_finish` (enforces compiler scheduling order).
    Falls back cleanly to a no-op if RoCEnante is unavailable or ineligible.
    """
    token = partial.new_empty((1,), dtype=torch.int8)
    op = _get_roce_split_op()
    if (
        op is not None
        and partial.is_cuda
        and partial.dtype == torch.bfloat16
        and partial.is_contiguous()
        and 0 < partial.numel() * 2 <= op._rt.max_size
        and (partial.numel() * 2) % 16 == 0
    ):
        op.ar_bf16_start(partial)
    return token


def _roce_ar_bf16_finish_fake(
    partial: torch.Tensor,
    split_token: torch.Tensor,
    dep: torch.Tensor,
) -> torch.Tensor:
    return torch.empty_like(partial)


def _roce_ar_bf16_finish(
    partial: torch.Tensor,
    split_token: torch.Tensor,
    dep: torch.Tensor,
) -> torch.Tensor:
    """Complete a non-blocking RoCEnante BF16 all-reduce started by `_roce_ar_bf16_start`.

    `dep` is an arbitrary tensor produced during the overlap window whose edge
    prevents Inductor/FX from hoisting `finish` above the overlapped compute.
    """
    del split_token, dep
    op = _get_roce_split_op()
    if op is not None and op._split_in_flight == "ar_bf16":
        out = torch.empty_like(partial)
        op.ar_bf16_finish(out)
        return out
    _require_split_fallback_safe(op)
    if model_parallel_is_initialized() and get_tp_group().world_size > 1:
        return get_tp_group().all_reduce(partial)
    return partial


direct_register_custom_op(
    op_name="mistral_large5_roce_ar_bf16_start",
    op_func=_roce_ar_bf16_start,
    fake_impl=_roce_ar_bf16_start_fake,
)

direct_register_custom_op(
    op_name="mistral_large5_roce_ar_bf16_finish",
    op_func=_roce_ar_bf16_finish,
    fake_impl=_roce_ar_bf16_finish_fake,
)


_SplitWrFinishOutputs = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]


def _roce_wide_residual_start_fake(update: torch.Tensor) -> torch.Tensor:
    return update.new_empty((1,), dtype=torch.int8)


def _roce_wide_residual_start(update: torch.Tensor) -> torch.Tensor:
    """Stage `[M, 5632]` BF16 mixer update and ring the RoCE proxy doorbell."""
    token = update.new_empty((1,), dtype=torch.int8)
    op = _get_roce_split_op()
    if (
        op is not None
        and update.is_cuda
        and update.dtype == torch.bfloat16
        and update.ndim == 2
        and update.shape[1] == op.hidden_size
        and update.is_contiguous()
        and 0 < update.shape[0] <= op.capacity
    ):
        op.wide_residual_start(update)
    return token


def _roce_wide_residual_finish_fake(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    store_normed: bool,
    quantize: bool,
    split_token: torch.Tensor,
    dep: torch.Tensor,
) -> _SplitWrFinishOutputs:
    del split_token, dep
    new_streams, out1, q1, scales1, _, _, _ = _fused_wide_write_read_rms_norm_fake(
        streams,
        update,
        None,
        write_logit,
        retention_logit,
        max_forget,
        read_logit,
        weight,
        eps,
        store_normed,
        quantize,
        None,
        None,
        0.0,
        False,
        False,
    )
    return new_streams, out1, q1, scales1


def _roce_wide_residual_finish(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    store_normed: bool,
    quantize: bool,
    split_token: torch.Tensor,
    dep: torch.Tensor,
) -> _SplitWrFinishOutputs:
    """Finish a non-blocking mixer wide-residual AR started by `_roce_wide_residual_start`."""
    del split_token, dep
    num_tokens, width = streams.shape
    hidden_size = weight.shape[0]
    num_streams = width // hidden_size
    op = _get_roce_split_op()
    if (
        op is not None
        and op._split_in_flight == "wide_residual"
        and num_tokens > 0
        and num_tokens == op._split_num_tokens
        and width == op.hidden_size * op.num_streams
        and streams.device == op._rt.device
        and weight.device == streams.device
        and weight.numel() == op.hidden_size
        and write_logit.numel() == retention_logit.numel() == read_logit.numel() == num_streams
        and write_logit.device == retention_logit.device == read_logit.device == streams.device
        and hidden_size == op.hidden_size
        and num_streams == op.num_streams
        and streams.dtype in (torch.float32, torch.bfloat16)
        and streams.is_contiguous()
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and write_logit.dtype == torch.float32
        and retention_logit.dtype == torch.float32
        and read_logit.dtype == torch.float32
        and write_logit.is_contiguous()
        and retention_logit.is_contiguous()
        and read_logit.is_contiguous()
    ):
        flags = op.encode_flags(
            has_extra_update=False,
            store_normed1=store_normed,
            quantize1=quantize,
            read2=False,
            store_normed2=False,
            quantize2=False,
        )
        if op.supports_flags_gather(flags):
            outputs = _fused_wide_write_read_rms_norm_fake(
                streams,
                update,
                None,
                write_logit,
                retention_logit,
                max_forget,
                read_logit,
                weight,
                eps,
                store_normed,
                quantize,
                None,
                None,
                0.0,
                False,
                False,
            )
            new_streams, out1, q1, scales1, _, _, _ = outputs
            op.wide_residual_finish(
                streams=streams,
                write_logit=write_logit,
                retention_logit=retention_logit,
                max_forget=max_forget,
                read_logit1=read_logit,
                gamma1=weight,
                eps1=eps,
                flags=flags,
                outputs=(
                    new_streams,
                    out1 if store_normed else None,
                    q1 if quantize else None,
                    scales1 if quantize else None,
                ),
            )
            return new_streams, out1, q1, scales1
        # If flags were unsupported after start, complete the in-flight op safely
        # would violate protocol; raise loudly rather than corrupting RoCE epoch.
        raise RuntimeError(
            f"Unsupported flags=0x{flags:x} in _roce_wide_residual_finish "
            "after wide_residual_start"
        )

    _require_split_fallback_safe(op)
    new_streams, out1, q1, scales1, _, _, _ = _fused_allreduce_wide_write_read_rms_norm(
        streams,
        update,
        None,
        write_logit,
        retention_logit,
        max_forget,
        read_logit,
        weight,
        eps,
        store_normed,
        quantize,
        None,
        None,
        0.0,
        False,
        False,
    )
    return new_streams, out1, q1, scales1


direct_register_custom_op(
    op_name="mistral_large5_roce_wide_residual_start",
    op_func=_roce_wide_residual_start,
    fake_impl=_roce_wide_residual_start_fake,
)

direct_register_custom_op(
    op_name="mistral_large5_roce_wide_residual_finish",
    op_func=_roce_wide_residual_finish,
    fake_impl=_roce_wide_residual_finish_fake,
)


def _roce_ag_down_gate_start_fake(
    down_slice: torch.Tensor,
    gate_slice: torch.Tensor,
) -> torch.Tensor:
    del gate_slice
    return down_slice.new_empty((1,), dtype=torch.int8)


def _roce_ag_down_gate_start(
    down_slice: torch.Tensor,
    gate_slice: torch.Tensor,
) -> torch.Tensor:
    """Start non-blocking RoCEnante packed AG of `(down_slice, gate_slice)`."""
    token = down_slice.new_empty((1,), dtype=torch.int8)
    op = _get_roce_split_op()
    if (
        op is not None
        and down_slice.is_cuda
        and gate_slice.is_cuda
        and down_slice.dtype == torch.bfloat16
        and gate_slice.dtype == torch.float32
        and down_slice.ndim == 2
        and gate_slice.ndim == 2
        and down_slice.is_contiguous()
        and gate_slice.is_contiguous()
        and down_slice.shape[0] > 0
        and down_slice.shape[0] == gate_slice.shape[0]
        and (down_slice.shape[1] * 2) % 16 == 0
        and (gate_slice.shape[1] * 4) % 16 == 0
        and down_slice.data_ptr() % 16 == 0
        and gate_slice.data_ptr() % 16 == 0
        and down_slice.shape[0] * (down_slice.shape[1] * 2 + gate_slice.shape[1] * 4)
        <= op._rt.max_size
    ):
        op.ag_packed3_start(down_slice, gate_slice, None)
    return token


def _roce_ag_down_gate_finish_fake(
    down_slice: torch.Tensor,
    gate_slice: torch.Tensor,
    tp_size: int,
    split_token: torch.Tensor,
    dep: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    del split_token, dep
    m = down_slice.shape[0]
    return (
        down_slice.new_empty((m, down_slice.shape[1] * tp_size)),
        gate_slice.new_empty((m, gate_slice.shape[1] * tp_size)),
    )


def _roce_ag_down_gate_finish(
    down_slice: torch.Tensor,
    gate_slice: torch.Tensor,
    tp_size: int,
    split_token: torch.Tensor,
    dep: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Complete a prior `_roce_ag_down_gate_start` (falls back cleanly if not started)."""
    del split_token, dep
    op = _get_roce_split_op()
    if op is not None and op._split_in_flight == "ag_packed3":
        m = down_slice.shape[0]
        down_out = down_slice.new_empty((m, down_slice.shape[1] * tp_size))
        gate_out = gate_slice.new_empty((m, gate_slice.shape[1] * tp_size))
        op.ag_packed3_finish(down_out, gate_out, None)
        return down_out, gate_out
    _require_split_fallback_safe(op)
    return gather_down_gate_packed(down_slice, gate_slice, tp_size)


direct_register_custom_op(
    op_name="mistral_large5_roce_ag_down_gate_start",
    op_func=_roce_ag_down_gate_start,
    fake_impl=_roce_ag_down_gate_start_fake,
)

direct_register_custom_op(
    op_name="mistral_large5_roce_ag_down_gate_finish",
    op_func=_roce_ag_down_gate_finish,
    fake_impl=_roce_ag_down_gate_finish_fake,
)


def _roce_ag_down_gate_wqb_start_fake(
    down_slice: torch.Tensor,
    gate_slice: torch.Tensor,
    wqb_slice: torch.Tensor,
) -> torch.Tensor:
    del gate_slice, wqb_slice
    return down_slice.new_empty((1,), dtype=torch.int8)


def _roce_ag_down_gate_wqb_start(
    down_slice: torch.Tensor,
    gate_slice: torch.Tensor,
    wqb_slice: torch.Tensor,
) -> torch.Tensor:
    """Start non-blocking RoCEnante packed AG of `(down_slice, gate_slice, wqb_slice)`."""
    token = down_slice.new_empty((1,), dtype=torch.int8)
    op = _get_roce_split_op()
    if (
        op is not None
        and down_slice.is_cuda
        and gate_slice.is_cuda
        and wqb_slice.is_cuda
        and down_slice.dtype == torch.bfloat16
        and gate_slice.dtype == torch.float32
        and wqb_slice.dtype == torch.bfloat16
        and down_slice.ndim == 2
        and gate_slice.ndim == 2
        and wqb_slice.ndim == 2
        and down_slice.is_contiguous()
        and gate_slice.is_contiguous()
        and wqb_slice.is_contiguous()
        and down_slice.shape[0] > 0
        and down_slice.shape[0] == gate_slice.shape[0] == wqb_slice.shape[0]
        and (down_slice.shape[1] * 2) % 16 == 0
        and (gate_slice.shape[1] * 4) % 16 == 0
        and (wqb_slice.shape[1] * 2) % 16 == 0
        and down_slice.data_ptr() % 16 == 0
        and gate_slice.data_ptr() % 16 == 0
        and wqb_slice.data_ptr() % 16 == 0
        and down_slice.shape[0]
        * (down_slice.shape[1] * 2 + gate_slice.shape[1] * 4 + wqb_slice.shape[1] * 2)
        <= op._rt.max_size
    ):
        op.ag_packed3_start(down_slice, gate_slice, wqb_slice)
    return token


def _roce_ag_down_gate_wqb_finish_fake(
    down_slice: torch.Tensor,
    gate_slice: torch.Tensor,
    wqb_slice: torch.Tensor,
    tp_size: int,
    split_token: torch.Tensor,
    dep: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del split_token, dep
    m = down_slice.shape[0]
    return (
        down_slice.new_empty((m, down_slice.shape[1] * tp_size)),
        gate_slice.new_empty((m, gate_slice.shape[1] * tp_size)),
        wqb_slice.new_empty((m, wqb_slice.shape[1] * tp_size)),
    )


def _roce_ag_down_gate_wqb_finish(
    down_slice: torch.Tensor,
    gate_slice: torch.Tensor,
    wqb_slice: torch.Tensor,
    tp_size: int,
    split_token: torch.Tensor,
    dep: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Complete a prior `_roce_ag_down_gate_wqb_start`."""
    del split_token, dep
    op = _get_roce_split_op()
    if op is not None and op._split_in_flight == "ag_packed3":
        m = down_slice.shape[0]
        down_out = down_slice.new_empty((m, down_slice.shape[1] * tp_size))
        gate_out = gate_slice.new_empty((m, gate_slice.shape[1] * tp_size))
        wqb_out = wqb_slice.new_empty((m, wqb_slice.shape[1] * tp_size))
        op.ag_packed3_finish(down_out, gate_out, wqb_out)
        return down_out, gate_out, wqb_out
    _require_split_fallback_safe(op)
    down_out, gate_out = gather_down_gate_packed(down_slice, gate_slice, tp_size)
    if model_parallel_is_initialized() and get_tp_group().world_size > 1:
        wqb_out = get_tp_group().all_gather(wqb_slice, dim=-1)
    else:
        wqb_out = wqb_slice
    return down_out, gate_out, wqb_out


direct_register_custom_op(
    op_name="mistral_large5_roce_ag_down_gate_wqb_start",
    op_func=_roce_ag_down_gate_wqb_start,
    fake_impl=_roce_ag_down_gate_wqb_start_fake,
)

direct_register_custom_op(
    op_name="mistral_large5_roce_ag_down_gate_wqb_finish",
    op_func=_roce_ag_down_gate_wqb_finish,
    fake_impl=_roce_ag_down_gate_wqb_finish_fake,
)


def _roce_ag_bf16_start_fake(slice_tensor: torch.Tensor) -> torch.Tensor:
    return slice_tensor.new_empty((1,), dtype=torch.int8)


def _roce_ag_bf16_start(slice_tensor: torch.Tensor) -> torch.Tensor:
    """Start non-blocking RoCEnante split AG of a single 2D BF16 slice `[M, D/TP]`."""
    token = slice_tensor.new_empty((1,), dtype=torch.int8)
    op = _get_roce_split_op()
    if (
        op is not None
        and slice_tensor.is_cuda
        and slice_tensor.dtype == torch.bfloat16
        and slice_tensor.ndim == 2
        and slice_tensor.is_contiguous()
        and slice_tensor.shape[0] > 0
        and slice_tensor.shape[1] > 0
        and (slice_tensor.shape[1] * 2) % 16 == 0
        and slice_tensor.data_ptr() % 16 == 0
        and slice_tensor.shape[0] * slice_tensor.shape[1] * 2 <= op._rt.max_size
    ):
        op.ag_bf16_start(slice_tensor)
    return token


def _roce_ag_bf16_finish_fake(
    slice_tensor: torch.Tensor,
    tp_size: int,
    split_token: torch.Tensor,
    dep: torch.Tensor,
) -> torch.Tensor:
    del split_token, dep
    return slice_tensor.new_empty((slice_tensor.shape[0], slice_tensor.shape[1] * tp_size))


def _roce_ag_bf16_finish(
    slice_tensor: torch.Tensor,
    tp_size: int,
    split_token: torch.Tensor,
    dep: torch.Tensor,
) -> torch.Tensor:
    """Complete a prior `_roce_ag_bf16_start` (falls back cleanly if not started)."""
    del split_token, dep
    op = _get_roce_split_op()
    if op is not None and op._split_in_flight == "ag_bf16":
        out = slice_tensor.new_empty(
            (slice_tensor.shape[0], slice_tensor.shape[1] * tp_size)
        )
        op.ag_bf16_finish(out)
        return out
    _require_split_fallback_safe(op)
    if model_parallel_is_initialized() and get_tp_group().world_size > 1:
        return get_tp_group().all_gather(slice_tensor, dim=-1)
    return slice_tensor


direct_register_custom_op(
    op_name="mistral_large5_roce_ag_bf16_start",
    op_func=_roce_ag_bf16_start,
    fake_impl=_roce_ag_bf16_start_fake,
)

direct_register_custom_op(
    op_name="mistral_large5_roce_ag_bf16_finish",
    op_func=_roce_ag_bf16_finish,
    fake_impl=_roce_ag_bf16_finish_fake,
)


def _is_split_twoshot_early_prefetch_enabled() -> bool:
    """Start L2 prefetch in `p1_start` (default ON) so the 12 MB prefetch overlaps
    K1 + own_1_8 + K2 + K3 instead of stalling past K3 inside `p2p3_finish`.
    Set `VLLM_MISTRAL5_FFN_OWN_SLICE_EARLY_PREFETCH=0` only for ablation tests."""
    raw = os.getenv("VLLM_MISTRAL5_FFN_OWN_SLICE_EARLY_PREFETCH")
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in ("", "0", "false", "no", "off")


def _roce_wide_twoshot_p1_start_fake(
    update: torch.Tensor,
    has_extra_update: bool,
    store_normed: bool,
    quantize: bool,
    read2: bool,
    store_normed2: bool,
    quantize2: bool,
    prefetch_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    del (
        has_extra_update,
        store_normed,
        quantize,
        read2,
        store_normed2,
        quantize2,
        prefetch_weight,
    )
    return update.new_empty((1,), dtype=torch.int8)


def _roce_wide_twoshot_p1_start(
    update: torch.Tensor,
    has_extra_update: bool,
    store_normed: bool,
    quantize: bool,
    read2: bool,
    store_normed2: bool,
    quantize2: bool,
    prefetch_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Publish two-shot Phase 1 scatter for peer 7/8 columns of ``update``.

    Never reads own 1/TP columns ``[rank * slice, (rank + 1) * slice)``.
    When ``prefetch_weight`` is supplied (``VLLM_MISTRAL5_L2_PREFETCH=1``),
    starts the read-only L2 prefetch on the dedicated prefetch stream right
    alongside K1 so the 12 MB prefetch overlaps across K1 + ``own_1_8`` + K2 +
    K3 and joins in ``p2p3_finish`` with zero prefetch overhang stall.
    Returns a 1-byte token passed to own-slice GEMVs and ``p2p3_finish`` to
    enforce FX/Inductor scheduling order. Falls back cleanly to a no-op if
    RoCEnante two-shot is unavailable or ineligible.
    """
    token = update.new_empty((1,), dtype=torch.int8)
    op = _get_roce_split_op()
    if op is None or not update.is_cuda or update.ndim != 2 or not update.is_contiguous():
        return token
    from vllm.models.mistral.mistral_large5.nvidia._roce_wide_residual_ops import (
        _SUPPORTED_TWOSHOT_WORLD_SIZES,
    )

    if (
        op.tp not in _SUPPORTED_TWOSHOT_WORLD_SIZES
        or update.shape[1] != op.hidden_size
        or update.data_ptr() % 16 != 0
        or update.dtype not in (torch.bfloat16, torch.float32)
    ):
        return token
    update_is_fp32 = update.dtype == torch.float32
    if update_is_fp32 and has_extra_update:
        return token
    num_tokens = int(update.shape[0])
    cap = op.capacity_fp32 if update_is_fp32 else op.capacity
    elem_bytes = 4 if update_is_fp32 else 2
    if (
        num_tokens <= 0
        or num_tokens > cap
        or num_tokens * op.hidden_size * elem_bytes > op._rt._slot_bytes
    ):
        return token
    flags = op.encode_flags(
        has_extra_update=has_extra_update,
        store_normed1=store_normed,
        quantize1=quantize,
        read2=read2,
        store_normed2=read2 and store_normed2,
        quantize2=read2 and quantize2,
    )
    flags_ok = (
        op.supports_flags_fp32(flags)
        if update_is_fp32
        else op.supports_flags(flags)
    )
    if not flags_ok:
        return token
    split_pf = None
    if (
        prefetch_weight is not None
        and num_tokens <= 8
        and op.tp == 8
        and _is_split_twoshot_early_prefetch_enabled()
    ):
        from .sm121_l2_prefetch import prepare_split_prefetch

        split_pf = prepare_split_prefetch(
            prefetch_weight,
            read2=read2,
            update_is_fp32=update_is_fp32,
        )
    try:
        op.wide_twoshot_p1_start(
            update,
            flags=flags,
            update_is_fp32=update_is_fp32,
        )
    except Exception:
        if split_pf is not None:
            split_pf[1]()
        raise
    if split_pf is not None:
        launch_pf, join_pf = split_pf
        launch_pf()
        op._split_prefetch_join = join_pf
    return token


def _roce_wide_twoshot_p2p3_finish_fake(
    streams: torch.Tensor,
    update: torch.Tensor,
    extra_update: torch.Tensor | None,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    store_normed: bool,
    quantize: bool,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    eps2: float,
    store_normed2: bool,
    quantize2: bool,
    split_token: torch.Tensor,
    dep: torch.Tensor,
    prefetch_weight: torch.Tensor | None = None,
) -> _Outputs:
    del split_token, dep, prefetch_weight
    return _fused_wide_write_read_rms_norm_fake(
        streams,
        update,
        extra_update,
        write_logit,
        retention_logit,
        max_forget,
        read_logit,
        weight,
        eps,
        store_normed,
        quantize,
        read_logit2,
        weight2,
        eps2,
        store_normed2,
        quantize2,
    )


def _roce_wide_twoshot_p2p3_finish(
    streams: torch.Tensor,
    update: torch.Tensor,
    extra_update: torch.Tensor | None,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    store_normed: bool,
    quantize: bool,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    eps2: float,
    store_normed2: bool,
    quantize2: bool,
    split_token: torch.Tensor,
    dep: torch.Tensor,
    prefetch_weight: torch.Tensor | None = None,
) -> _Outputs:
    """Finish a split two-shot FFN wide-residual started by ``p1_start``.

    If ``p1_start`` was a no-op (e.g. non-RoCE / 1-GPU / ineligible), safely
    delegates to ``_fused_allreduce_wide_write_read_rms_norm`` on the now-complete
    8/8 ``update`` tensor.
    """
    del split_token, dep
    num_tokens, width = streams.shape
    hidden_size = weight.shape[0]
    num_streams = width // hidden_size
    op = _get_roce_split_op()
    if op is not None and op._split_in_flight == "wide_twoshot_p1":
        update_is_fp32 = update.dtype == torch.float32
        read2 = read_logit2 is not None
        flags = op.encode_flags(
            has_extra_update=extra_update is not None,
            store_normed1=store_normed,
            quantize1=quantize,
            read2=read2,
            store_normed2=read2 and store_normed2,
            quantize2=read2 and quantize2,
        )
        valid = (
            num_tokens > 0
            and num_tokens == op._split_num_tokens
            and width == op.hidden_size * op.num_streams
            and hidden_size == op.hidden_size
            and num_streams == op.num_streams
            and streams.device == op._rt.device
            and update.device == streams.device
            and weight.device == streams.device
            and streams.dtype in (torch.float32, torch.bfloat16)
            and streams.is_contiguous()
            and update.is_contiguous()
            and (extra_update is None or (extra_update.is_contiguous() and extra_update.dtype == torch.bfloat16))
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
            and write_logit.dtype == torch.float32
            and retention_logit.dtype == torch.float32
            and read_logit.dtype == torch.float32
            and write_logit.is_contiguous()
            and retention_logit.is_contiguous()
            and read_logit.is_contiguous()
            and (
                not read2
                or (
                    read_logit2 is not None
                    and read_logit2.dtype == torch.float32
                    and read_logit2.is_contiguous()
                    and weight2 is not None
                    and weight2.dtype == torch.bfloat16
                    and weight2.is_contiguous()
                )
            )
        )
        join_prefetch = getattr(op, "_split_prefetch_join", None)
        op._split_prefetch_join = None
        if not valid:
            if join_prefetch is not None:
                join_prefetch()
            raise RuntimeError(
                "Invalid inputs in _roce_wide_twoshot_p2p3_finish after "
                "wide_twoshot_p1_start"
            )
        outputs = _fused_wide_write_read_rms_norm_fake(
            streams,
            update,
            extra_update,
            write_logit,
            retention_logit,
            max_forget,
            read_logit,
            weight,
            eps,
            store_normed,
            quantize,
            read_logit2,
            weight2,
            eps2,
            store_normed2,
            quantize2,
        )
        new_streams, out1, q1, scales1, out2, q2, scales2 = outputs
        run_prefetch = None
        if (
            join_prefetch is None
            and prefetch_weight is not None
            and num_tokens <= 8
            and op.tp == 8
        ):
            from .sm121_l2_prefetch import fork_prefetch

            run_prefetch = fork_prefetch(prefetch_weight)
        try:
            op.wide_twoshot_p2p3_finish(
                partial=update,
                streams=streams,
                extra_update=extra_update,
                write_logit=write_logit,
                retention_logit=retention_logit,
                max_forget=max_forget,
                read_logit1=read_logit,
                gamma1=weight,
                eps1=eps,
                read_logit2=read_logit2,
                gamma2=weight2,
                eps2=eps2,
                flags=flags,
                outputs=(
                    new_streams,
                    out1 if store_normed else None,
                    q1 if quantize else None,
                    scales1 if quantize else None,
                    out2 if (read2 and store_normed2) else None,
                    q2 if (read2 and quantize2) else None,
                    scales2 if (read2 and quantize2) else None,
                ),
                update_is_fp32=update_is_fp32,
            )
        finally:
            if join_prefetch is not None:
                join_prefetch()
        if run_prefetch is not None:
            run_prefetch()
        return outputs

    _require_split_fallback_safe(op)
    return _fused_allreduce_wide_write_read_rms_norm(
        streams,
        update,
        extra_update,
        write_logit,
        retention_logit,
        max_forget,
        read_logit,
        weight,
        eps,
        store_normed,
        quantize,
        read_logit2,
        weight2,
        eps2,
        store_normed2,
        quantize2,
        prefetch_weight,
    )


direct_register_custom_op(
    op_name="mistral_large5_roce_wide_twoshot_p1_start",
    op_func=_roce_wide_twoshot_p1_start,
    fake_impl=_roce_wide_twoshot_p1_start_fake,
)

direct_register_custom_op(
    op_name="mistral_large5_roce_wide_twoshot_p2p3_finish",
    op_func=_roce_wide_twoshot_p2p3_finish,
    fake_impl=_roce_wide_twoshot_p2p3_finish_fake,
)
