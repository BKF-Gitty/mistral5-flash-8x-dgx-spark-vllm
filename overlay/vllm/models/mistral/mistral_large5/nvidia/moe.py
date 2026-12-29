# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Latent shortcut MoE with clamped squared-ReLU activation for Mistral Large 5."""

from collections.abc import Callable
from functools import partial
import os
from typing import Literal, NamedTuple, assert_never
import weakref

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedConfig

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.logger import init_logger
from vllm.model_executor.determinism.batch_invariant import (
    linear_batch_invariant,
)
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    RoutedScaleMode,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
    UnquantizedMoeBackend,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.mistral.mistral_large5.nvidia.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_gemv import (
    ENV_FUSED_DOWN_GATE_GEMV,
    is_fused_down_gate_gemv_enabled,
)
from vllm.models.mistral.mistral_large5.nvidia.sp_residual import (
    call_row_parallel,
    local_router_logits,
)
from vllm.models.mistral.mistral_large5.nvidia.wide_residual import WideResidualReadout
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

RouterBiasSpace = Literal["logit", "score"]

ENV_UP_PROJ_SHARD = "VLLM_MISTRAL5_UP_PROJ_SHARD"
ENV_UP_PROJ_SHARD_BF16_AR = "VLLM_MISTRAL5_UP_PROJ_SHARD_BF16_AR"
ENV_UP_PROJ_SHARD_MAX_TOKENS = "VLLM_MISTRAL5_UP_PROJ_SHARD_MAX_TOKENS"
ENV_UP_PROJ_STRIDED_X = "VLLM_MISTRAL5_UP_PROJ_STRIDED_X"
ENV_UP_PROJ_FUSED_ADD = "VLLM_MISTRAL5_UP_PROJ_FUSED_ADD"
ENV_FFN_OWN_SLICE_OVERLAP = "VLLM_MISTRAL5_FFN_OWN_SLICE_OVERLAP"
ENV_FFN_OWN_SLICE_DENSE = "VLLM_MISTRAL5_FFN_OWN_SLICE_DENSE"
DEFAULT_UP_PROJ_SHARD_MAX_TOKENS = 16
_DEFAULT_SHARED_OVERLAP_MAX_TOKENS = 32
ENV_FUSED_GATHER_DOWN_GATE = "VLLM_MISTRAL5_FUSED_GATHER_DOWN_GATE"
ENV_FUSED_GATHER_MAX_TOKENS = "VLLM_MISTRAL5_FUSED_GATHER_MAX_TOKENS"
DEFAULT_FUSED_GATHER_MAX_TOKENS = 32
ENV_MOE_UP_PROJ_OVERLAP = "VLLM_MISTRAL5_MOE_UP_PROJ_OVERLAP"
ENV_ROCE_SPLIT_OVERLAP = "VLLM_MISTRAL5_ROCE_SPLIT_OVERLAP"
ENV_MOE_POST_WR_ORDER = "VLLM_MISTRAL5_MOE_POST_WR_ORDER"
_VALID_POST_WR_ORDERS = frozenset(("split_w1", "hi_prio", "hi_prio_oneshot"))
_FALSY = frozenset(("", "0", "false", "no", "off"))
_UP_PROJ_SHARD_K_ALIGN = 32
_VERIFIED_UP_PROJ_SHARD_SHAPES: set[tuple[str, int, int, int]] = set()
_VERIFIED_DOWN_GATE_SHARD_SHAPES: set[tuple[str, int, int, int]] = set()

_INT64_MIN = tl.constexpr(-(2**63))
_SHARED_OVERLAP_STREAM: torch.cuda.Stream | None = None
_HI_PRIO_OVERLAP_STREAM: torch.cuda.Stream | None = None


def is_up_proj_shard_enabled() -> bool:
    """Whether `VLLM_MISTRAL5_UP_PROJ_SHARD` opts into sharded routed up-proj."""
    raw = os.getenv(ENV_UP_PROJ_SHARD)
    if raw is None:
        return False
    return raw.strip().lower() not in _FALSY


def is_up_proj_shard_bf16_ar_enabled() -> bool:
    """Whether `VLLM_MISTRAL5_UP_PROJ_SHARD_BF16_AR=1` casts the sharded
    `shared_partial + routed_partial` sum from FP32 to BF16 before the FFN
    wide-residual all-reduce (halving wire payload 135 KB -> 68 KB at M=6,
    ~-1.15 ms/round; opt-in non-bit-exact BF16 AR precision, verify KL)."""
    raw = os.getenv(ENV_UP_PROJ_SHARD_BF16_AR)
    if raw is None:
        return False
    return raw.strip().lower() not in _FALSY


def is_up_proj_strided_x_enabled() -> bool:
    """Whether `VLLM_MISTRAL5_UP_PROJ_STRIDED_X=1` reads the local `[M, K/TP]`
    column slice of `routed_expert_up_proj` directly from strided/full-width
    `routed_output` without an intermediate `.contiguous()` copy."""
    raw = os.getenv(ENV_UP_PROJ_STRIDED_X)
    if raw is None:
        return False
    return raw.strip().lower() not in _FALSY


def is_up_proj_fused_add_enabled() -> bool:
    """Whether `VLLM_MISTRAL5_UP_PROJ_FUSED_ADD=1` accumulates the sharded
    `routed_expert_up_proj` result directly into `shared_partial` inside the
    SM121 BF16 GEMV kernel with provably identical IEEE-754 RN rounding."""
    raw = os.getenv(ENV_UP_PROJ_FUSED_ADD)
    if raw is None:
        return False
    return raw.strip().lower() not in _FALSY


def is_ffn_own_slice_overlap_enabled() -> bool:
    """Whether `VLLM_MISTRAL5_FFN_OWN_SLICE_OVERLAP=1` splits MoE FFN output
    projections (`shared_experts.w2` and sharded `routed_expert_up_proj`) into
    peer-7/8 -> two-shot Phase 1 publish -> own-1/8 -> Phase 2+3 finish so our
    own 1/TP columns compute while Phase 1 is in flight."""
    raw = os.getenv(ENV_FFN_OWN_SLICE_OVERLAP)
    if raw is None:
        return False
    return raw.strip().lower() not in _FALSY


def is_ffn_own_slice_dense_enabled() -> bool:
    """Opt-in sub-flag (`VLLM_MISTRAL5_FFN_OWN_SLICE_DENSE=1`, default OFF) to
    also split the 4 Dense FFN (`dense.w2`) layers under `FFN_OWN_SLICE_OVERLAP`.
    Off by default because Dense FFN is BF16 (smaller wire, <45 KiB for M<=3)
    with a 3.96 MB own-1/8 slice that loses ~2-6 us/layer on 8 Sparks."""
    raw = os.getenv(ENV_FFN_OWN_SLICE_DENSE)
    if raw is None:
        return False
    return raw.strip().lower() not in _FALSY


class _MoEOwnSliceState(NamedTuple):
    """Per-layer state carried across two-shot Phase 1 for MoE own-slice overlap."""

    shared_partial: torch.Tensor
    routed_partial: torch.Tensor | None
    x_shared: torch.Tensor
    up_x_2d: torch.Tensor
    up_x_col_offset: int
    own_start: int
    slice_cols: int
    fuse_add: bool


def _add_peer_cols_(
    dst: torch.Tensor,
    src: torch.Tensor,
    own_start: int,
    own_end: int,
) -> None:
    """In-place FP32 add combining peer columns in ONE contiguous vectorized
    kernel (~1.1 us, zero inter-rank skew vs two strided slices on ranks 1..6).

    Own columns ``[own_start, own_end)`` are never read by K1 (`p == rank`
    skipped) and are completely overwritten by ``finish_ffn_own_1_8``
    (``add_out=False`` on ``shared.w2``) before K2 reads them.
    """
    del own_start, own_end
    dst.add_(src)


def is_moe_up_proj_overlap_enabled() -> bool:
    """Whether `VLLM_MISTRAL5_MOE_UP_PROJ_OVERLAP` runs `routed_expert_up_proj`
    on `cur` before joining `_shared_stream` during decode."""
    raw = os.getenv(ENV_MOE_UP_PROJ_OVERLAP)
    if raw is None:
        return False
    return raw.strip().lower() not in _FALSY


def is_roce_split_overlap_enabled() -> bool:
    """Whether `VLLM_MISTRAL5_ROCE_SPLIT_OVERLAP` uses single-stream split-phase
    RoCEnante (`start` doorbell -> `shared_experts` at full 48 SMs -> `finish`)
    during DECODE instead of a concurrent `_shared_stream`."""
    raw = os.getenv(ENV_ROCE_SPLIT_OVERLAP)
    if raw is None:
        return False
    return raw.strip().lower() not in _FALSY


def get_moe_post_wr_order() -> str | None:
    """Return the active exact non-starving MoE Post-WR ordering mode from
    `VLLM_MISTRAL5_MOE_POST_WR_ORDER`, or `None` when disabled (default OFF).

    Modes (all 0 differing bits, zero extra weight VRAM):
      - `1` / `true` / `split_w1`:
          uncontended `ar_bf16_start` on `cur` -> `shared.w1 + relu2` on `cur`
          (full 48 SMs, zero polling contention) -> `ar_bf16_finish` (wire
          already arrived -> 0 spin) -> `rms_norm` + `x_slice.contiguous()` on
          `cur` (guaranteed 0 us starvation even without graph stream priority)
          -> `up_proj` on high-priority stream (`priority=-1`) concurrent with
          `shared.w2` on `cur` (`priority=0`) -> join + `add_`.
      - `hi_prio`:
          uncontended `ar_bf16_start` on `cur` -> fork `shared.w1 + relu2 + w2`
          on `side` (`priority=0`) while `cur` finishes `ar_bf16_finish` and
          hands off `rms_norm` + `slice` + `up_proj` to `hi_stream`
          (`priority=-1`) to preempt `shared.w2` (`g=5632`).
      - `hi_prio_oneshot`:
          keep blocking `tensor_model_parallel_all_reduce` on `cur` concurrent
          with `shared_experts` on `side` (`priority=0`), and run `rms_norm` +
          `slice` + `up_proj` on `hi_stream` (`priority=-1`).
    """
    raw = os.getenv(ENV_MOE_POST_WR_ORDER)
    if raw is None:
        return None
    val = raw.strip().lower()
    if val in _FALSY:
        return None
    if val in ("1", "true", "yes", "on"):
        return "split_w1"
    if val in _VALID_POST_WR_ORDERS:
        return val
    raise ValueError(
        f"Invalid {ENV_MOE_POST_WR_ORDER}={raw!r}; expected one of "
        f"0, 1, {', '.join(sorted(_VALID_POST_WR_ORDERS))}"
    )


def _up_proj_shard_max_tokens() -> int:
    """Max token count that uses the sharded FP32 `routed_expert_up_proj` path.

    Above this threshold (e.g., 4-user verify `M=20/24` and prefill `M=2048..8192`),
    we run the unmodified replicated BF16 path so the 2x FP32 all-reduce wire
    volume never regresses multi-user decode or prefill.
    """
    raw = os.getenv(ENV_UP_PROJ_SHARD_MAX_TOKENS)
    if not raw or not raw.strip():
        return DEFAULT_UP_PROJ_SHARD_MAX_TOKENS
    return max(0, int(raw))


def _shared_overlap_max_tokens() -> int:
    """Max token count for `VLLM_MISTRAL5_MOE_SHARED_OVERLAP=1`."""
    raw = os.getenv("VLLM_ROCENANTE_FUSED_WIDE_MAX_TOKENS")
    if not raw or not raw.strip():
        return _DEFAULT_SHARED_OVERLAP_MAX_TOKENS
    return max(0, min(_DEFAULT_SHARED_OVERLAP_MAX_TOKENS, int(raw)))


class _MoEShardFinalizeMethod(QuantizeMethodBase):
    """Post-load hook placed on the LAST child module of `MistralLatentMoE`.

    vLLM's `process_weights_after_loading(model, ...)` walks `named_modules()`
    in registration order and invokes `quant_method.process_weights_after_loading`
    on every `QuantizeMethodBase`. Registering `_shard_finalizer` last guarantees
    every child linear (`gate`, `routed_expert_down_proj`, `routed_expert_up_proj`,
    `shared_experts.w2`) has already finished its own post-load packing (including
    online MXFP8 `b12x_mxfp8_packed_weight`) before we slice and probe shards.
    """

    supports_pre_processed_weights = True

    def create_weights(
        self, layer: torch.nn.Module, *weight_args, **extra_weight_attrs
    ) -> None:
        pass

    def apply(self, layer: torch.nn.Module, *args, **kwargs):
        raise RuntimeError("_MoEShardFinalizeMethod is a post-load hook only")

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        parent = layer._parent_moe()
        if parent is not None:
            parent.process_weights_after_loading()


class _MoEShardFinalizer(nn.Module):
    """Zero-parameter child sentinel triggering `MistralLatentMoE.process_weights_after_loading`."""

    def __init__(self, parent_moe: "MistralLatentMoE") -> None:
        super().__init__()
        self._parent_moe = weakref.ref(parent_moe)
        self.quant_method = _MoEShardFinalizeMethod()


def is_fused_gather_down_gate_enabled() -> bool:
    """Whether `VLLM_MISTRAL5_FUSED_GATHER_DOWN_GATE` opts into sharded
    `routed_expert_down_proj` + `gate` fused into the mixer wide-residual RoCE
    all-reduce packet."""
    raw = os.getenv(ENV_FUSED_GATHER_DOWN_GATE)
    if raw is None:
        return False
    return raw.strip().lower() not in _FALSY


def _fused_gather_max_tokens() -> int:
    """Max token count that uses zero-copy row-slice views + fused AR+gather.

    Defaults to `min(VLLM_ROCENANTE_FUSED_WIDE_MAX_TOKENS, 32)` (32 when unset),
    covering 1-user decode/verify (M<=8) and 4-user verify (M=20 at MTP_K=4,
    M=24 at MTP_K=5). Above this threshold (e.g., prefill M=2048..8192), we run
    Today's full replicated path with zero extra all-gathers.
    """
    raw = os.getenv(ENV_FUSED_GATHER_MAX_TOKENS)
    if raw and raw.strip():
        return max(0, int(raw))
    raw_wide = os.getenv("VLLM_ROCENANTE_FUSED_WIDE_MAX_TOKENS")
    if raw_wide and raw_wide.strip():
        return max(0, min(DEFAULT_FUSED_GATHER_MAX_TOKENS, int(raw_wide)))
    return DEFAULT_FUSED_GATHER_MAX_TOKENS


def validate_fused_gather_down_gate_config(
    *,
    latent_size: int,
    hidden_size: int,
    num_experts: int,
    tp_size: int,
    dp_size: int,
    enable_expert_parallel: bool,
) -> bool:
    """Validate shapes/parallelism for `VLLM_MISTRAL5_FUSED_GATHER_DOWN_GATE=1`.

    Raises `ValueError` for unsupported shapes/configurations instead of
    falling back silently. Returns True when TP > 1 (sharding active) and False
    when TP == 1 (nothing to shard across ranks).
    """
    if tp_size <= 0:
        raise ValueError(
            f"{ENV_FUSED_GATHER_DOWN_GATE}=1: invalid tp_size={tp_size}"
        )
    if dp_size != 1:
        raise ValueError(
            f"{ENV_FUSED_GATHER_DOWN_GATE}=1 requires data_parallel_size == 1, "
            f"got {dp_size}"
        )
    if enable_expert_parallel:
        raise ValueError(
            f"{ENV_FUSED_GATHER_DOWN_GATE}=1 does not support "
            "enable_expert_parallel=True"
        )
    if hidden_size <= 0 or hidden_size % 8 != 0:
        raise ValueError(
            f"{ENV_FUSED_GATHER_DOWN_GATE}=1 requires hidden_size divisible by 8, "
            f"got hidden_size={hidden_size}"
        )
    if latent_size <= 0 or latent_size % tp_size != 0:
        raise ValueError(
            f"{ENV_FUSED_GATHER_DOWN_GATE}=1 requires latent_size ({latent_size}) "
            f"divisible by tp_size ({tp_size})"
        )
    down_n_local = latent_size // tp_size
    if down_n_local % 8 != 0:
        raise ValueError(
            f"{ENV_FUSED_GATHER_DOWN_GATE}=1 requires per-rank "
            f"routed_expert_down_proj N={down_n_local} ({latent_size}/{tp_size}) "
            "divisible by 8 (16-byte BF16 pack alignment)"
        )
    if num_experts <= 0 or num_experts % tp_size != 0:
        raise ValueError(
            f"{ENV_FUSED_GATHER_DOWN_GATE}=1 requires num_experts ({num_experts}) "
            f"divisible by tp_size ({tp_size})"
        )
    gate_n_local = num_experts // tp_size
    if gate_n_local % 4 != 0:
        raise ValueError(
            f"{ENV_FUSED_GATHER_DOWN_GATE}=1 requires per-rank gate "
            f"N={gate_n_local} ({num_experts}/{tp_size}) divisible by 4 "
            "(16-byte FP32 pack alignment)"
        )
    return tp_size > 1


def validate_up_proj_shard_config(
    *,
    latent_size: int,
    hidden_size: int,
    shared_intermediate_size: int,
    tp_size: int,
    dp_size: int,
    enable_expert_parallel: bool,
) -> bool:
    """Validate shapes/parallelism for `VLLM_MISTRAL5_UP_PROJ_SHARD=1` at startup.

    Raises `ValueError` for unsupported shapes/configurations instead of
    falling back silently. Returns True when TP > 1 (sharding active) and False
    when TP == 1 (nothing to shard across ranks).
    """
    if tp_size <= 0:
        raise ValueError(f"{ENV_UP_PROJ_SHARD}=1: invalid tp_size={tp_size}")
    if dp_size != 1:
        raise ValueError(
            f"{ENV_UP_PROJ_SHARD}=1 requires data_parallel_size == 1, got {dp_size}"
        )
    if enable_expert_parallel:
        raise ValueError(
            f"{ENV_UP_PROJ_SHARD}=1 does not support enable_expert_parallel=True"
        )
    if hidden_size <= 0 or hidden_size % 8 != 0:
        raise ValueError(
            f"{ENV_UP_PROJ_SHARD}=1 requires hidden_size divisible by 8, "
            f"got hidden_size={hidden_size}"
        )
    if latent_size <= 0 or latent_size % tp_size != 0:
        raise ValueError(
            f"{ENV_UP_PROJ_SHARD}=1 requires latent_size ({latent_size}) "
            f"divisible by tp_size ({tp_size})"
        )
    up_k_local = latent_size // tp_size
    if up_k_local % _UP_PROJ_SHARD_K_ALIGN != 0:
        raise ValueError(
            f"{ENV_UP_PROJ_SHARD}=1 requires per-rank routed_expert_up_proj "
            f"K={up_k_local} ({latent_size}/{tp_size}) to be divisible by "
            f"{_UP_PROJ_SHARD_K_ALIGN}"
        )
    if shared_intermediate_size <= 0 or shared_intermediate_size % tp_size != 0:
        raise ValueError(
            f"{ENV_UP_PROJ_SHARD}=1 requires shared_experts intermediate_size "
            f"({shared_intermediate_size}) divisible by tp_size ({tp_size})"
        )
    shared_k_local = shared_intermediate_size // tp_size
    if shared_k_local % _UP_PROJ_SHARD_K_ALIGN != 0:
        raise ValueError(
            f"{ENV_UP_PROJ_SHARD}=1 requires per-rank shared_experts.w2 "
            f"K={shared_k_local} ({shared_intermediate_size}/{tp_size}) to be "
            f"divisible by {_UP_PROJ_SHARD_K_ALIGN}"
        )
    return tp_size > 1


def _apply_row_parallel_fp32(
    layer: RowParallelLinear, x: torch.Tensor
) -> torch.Tensor:
    """Run an unreduced `RowParallelLinear` and return an exact FP32 partial.

    Preserves FP32 precision across both `routed_expert_up_proj` and
    `shared_experts.w2` so their partials can be summed locally and all-reduced
    in FP32 with zero intermediate BF16 rounding.
    """
    if not layer.input_is_parallel:
        k_local = layer.input_size_per_partition
        start = layer.tp_rank * k_local
        x = x[..., start : start + k_local]
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
    m, k = x_2d.shape
    if m == 0:
        return x_2d.new_empty((*orig_shape[:-1], layer.output_size), dtype=torch.float32)

    quant_method = layer.quant_method
    if isinstance(quant_method, UnquantizedLinearMethod):
        if (
            x_2d.is_cuda
            and x_2d.dtype == torch.bfloat16
            and layer.weight.dtype == torch.bfloat16
        ):
            if envs.VLLM_BATCH_INVARIANT:
                out = linear_batch_invariant(x_2d, layer.weight, None).float()
            elif getattr(quant_method, "_use_sm121_bf16_decode", False) and 1 <= m <= 8:
                assert (k & (_UP_PROJ_SHARD_K_ALIGN - 1)) == 0, (
                    f"SM121 BF16 GEMV requires K % {_UP_PROJ_SHARD_K_ALIGN} == 0, got K={k}"
                )
                assert layer.weight.is_contiguous(), (
                    f"SM121 BF16 GEMV requires contiguous weight for {layer.prefix}"
                )
                out = torch.ops.vllm.ml5_sm121_bf16_gemv(x_2d, layer.weight, True)
            else:
                out = torch.mm(x_2d, layer.weight.T, out_dtype=torch.float32)
        else:
            out = F.linear(x_2d.float(), layer.weight.float())
    elif hasattr(layer, "b12x_mxfp8_packed_weight"):
        from vllm.model_executor.kernels.linear.mxfp8.b12x import (
            _apply_b12x_mxfp8_packed_linear,
        )

        out = _apply_b12x_mxfp8_packed_linear(layer, x_2d, None, out_fp32=True)
    else:
        out = quant_method.apply(layer, x_2d, bias=None)
        if out.dtype != torch.float32:
            out = out.float()
    return out.view(*orig_shape[:-1], layer.output_size)


def _get_shared_overlap_stream() -> torch.cuda.Stream:
    global _SHARED_OVERLAP_STREAM
    if _SHARED_OVERLAP_STREAM is None:
        _SHARED_OVERLAP_STREAM = torch.cuda.Stream()
    return _SHARED_OVERLAP_STREAM


def _get_high_priority_overlap_stream() -> torch.cuda.Stream:
    """Return a shared high-priority CUDA stream (`priority=-1`, i.e. greatest
    hardware CTA scheduling priority) so tiny `rms_norm` / `slice` / `up_proj`
    kernels preempt `shared_experts.w2` (`g=5632`) instead of starving."""
    global _HI_PRIO_OVERLAP_STREAM
    if _HI_PRIO_OVERLAP_STREAM is None:
        _HI_PRIO_OVERLAP_STREAM = torch.cuda.Stream(priority=-1)
    return _HI_PRIO_OVERLAP_STREAM


@triton.jit(do_not_specialize=["logits_stride", "routed_scale"])
def _sigmoid_bias_topk_kernel(
    logits_ptr: tl.tensor,
    bias_ptr: tl.tensor,
    topk_weights_ptr: tl.tensor,
    topk_ids_ptr: tl.tensor,
    is_padding_ptr: tl.tensor,
    logits_stride: tl.tensor,
    routed_scale: tl.tensor,
    NUM_EXPERTS: tl.constexpr,
    TOPK: tl.constexpr,
    BIAS_ON_LOGITS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BITONIC: tl.constexpr,
    HAS_PADDING: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * logits_stride
    cols = tl.arange(0, BLOCK_E)
    col_mask = cols < NUM_EXPERTS
    logits = tl.load(row_ptr + cols, mask=col_mask, other=0.0)
    bias = tl.load(bias_ptr + cols, mask=col_mask, other=0.0)
    keys = logits + bias if BIAS_ON_LOGITS else tl.sigmoid(logits) + bias
    keys = tl.where(keys != keys, float("inf"), keys)
    bits = keys.to(tl.int32, bitcast=True)
    ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    packed = (ordered.to(tl.int64) << 32) | (BLOCK_E - 1 - cols).to(tl.int64)
    packed = tl.where(col_mask, packed, _INT64_MIN)

    k_cols = tl.arange(0, BLOCK_K)
    k_mask = k_cols < TOPK
    if BITONIC:
        top = tl.topk(packed, BLOCK_K)
        topk_ids = (BLOCK_E - 1 - (top & 0x7FFFFFFF)).to(tl.int32)
    else:
        topk_ids = tl.zeros((BLOCK_K,), dtype=tl.int32)
        for k in tl.static_range(TOPK):
            best = tl.max(packed, axis=0)
            packed = tl.where(packed == best, _INT64_MIN, packed)
            best_id = (BLOCK_E - 1 - (best & 0x7FFFFFFF)).to(tl.int32)
            topk_ids = tl.where(k_cols == k, best_id, topk_ids)

    weights = tl.load(row_ptr + topk_ids, mask=k_mask, other=0.0)
    weights = tl.where(k_mask, tl.sigmoid(weights), 0.0)
    weights = weights / tl.sum(weights, axis=0) * routed_scale
    if HAS_PADDING:
        is_padding = tl.load(is_padding_ptr + row)
        topk_ids = tl.where(is_padding, -1, topk_ids)
        weights = tl.where(is_padding, 0.0, weights)
    tl.store(topk_ids_ptr + row * TOPK + k_cols, topk_ids, mask=k_mask)
    tl.store(topk_weights_ptr + row * TOPK + k_cols, weights, mask=k_mask)


def sigmoid_bias_topk(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    routed_scale: float,
    bias_space: RouterBiasSpace,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused sigmoid routing with load-balancing bias (logit or score space)."""
    num_tokens, num_experts = logits.shape
    assert bias.shape == (num_experts,), f"{bias.shape=} for {num_experts=}"
    assert logits.dtype == bias.dtype == torch.float32, (
        f"Expected float32 router logits and bias, got {logits.dtype=}, {bias.dtype=}"
    )
    assert 0 < topk <= num_experts, f"{topk=} for {num_experts=}"
    assert logits.stride(1) == 1 and bias.is_contiguous()
    topk_weights = torch.empty(
        num_tokens, topk, dtype=torch.float32, device=logits.device
    )
    topk_ids = torch.empty(num_tokens, topk, dtype=torch.int32, device=logits.device)
    match bias_space:
        case "logit":
            bias_on_logits = True
        case "score":
            bias_on_logits = False
        case _:
            assert_never(bias_space)
    if num_tokens > 0:
        bitonic, num_warps = (True, 4) if num_tokens <= 256 else (False, 1)
        _sigmoid_bias_topk_kernel[(num_tokens,)](
            logits,
            bias,
            topk_weights,
            topk_ids,
            is_padding,
            logits.stride(0),
            routed_scale,
            NUM_EXPERTS=num_experts,
            TOPK=topk,
            BIAS_ON_LOGITS=bias_on_logits,
            BLOCK_E=triton.next_power_of_2(num_experts),
            BLOCK_K=max(triton.next_power_of_2(topk), 2),
            BITONIC=bitonic,
            HAS_PADDING=is_padding is not None,
            num_warps=num_warps,
        )
    return topk_weights, topk_ids


def sigmoid_bias_routing(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    *,
    router_biases: torch.Tensor | None,
    routed_scale: float,
    bias_space: RouterBiasSpace,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Custom routing function for `FusedMoEFactory` matching ML5 training."""
    del hidden_states
    assert renormalize, "ML5 sigmoid routing always renormalizes top-k weights"
    if is_padding is None:
        is_padding = get_moe_padding_mask(gating_output.shape[0])
    if router_biases is not None and gating_output.is_cuda:
        return sigmoid_bias_topk(
            gating_output,
            router_biases,
            topk,
            routed_scale,
            bias_space,
            is_padding=is_padding,
        )
    logits = gating_output.float()
    scores = torch.sigmoid(logits)
    if router_biases is not None:
        bias = router_biases.float()
        keys = logits + bias if bias_space == "logit" else scores + bias
    else:
        keys = scores
    topk_ids = torch.topk(keys, k=topk, dim=-1).indices.to(torch.int32)
    topk_weights = scores.gather(1, topk_ids.long())
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True) * routed_scale
    if is_padding is not None:
        topk_ids = topk_ids.masked_fill(is_padding[:, None], -1)
        topk_weights = topk_weights.masked_fill(is_padding[:, None], 0.0)
    return topk_weights, topk_ids


def clamped_relu2(input: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    """Apply ML5's tanh-clamped squared ReLU with its BF16 rounding point."""
    clamped = clamp_scale * torch.tanh(input.float() / clamp_scale)
    clamped = clamped.to(input.dtype)
    return torch.relu(clamped).square()


class ClampedReLU2TritonExperts(TritonExperts):
    """Triton experts fallback for ML5 on pre-Blackwell CUDA GPUs."""

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return (
            activation == MoEActivation.CLAMPED_RELU2_NO_MUL
            or TritonExperts._supports_activation(activation)
        )

    def activation(
        self,
        activation: MoEActivation,
        output: torch.Tensor,
        input: torch.Tensor,
        **kwargs: object,
    ) -> None:
        if activation == MoEActivation.CLAMPED_RELU2_NO_MUL:
            clamp_scale = self.moe_config.activation_clamped_relu2_limit
            assert clamp_scale is not None, (
                "clamped_relu2_no_mul needs activation_clamped_relu2_limit"
            )
            output.copy_(clamped_relu2(input, clamp_scale))
            return
        super().activation(activation, output, input, **kwargs)


class ClampedReLU2UnquantizedFusedMoEMethod(UnquantizedFusedMoEMethod):
    def __init__(self, moe: FusedMoEConfig) -> None:
        supported, reason = ClampedReLU2TritonExperts.is_supported_config(
            ClampedReLU2TritonExperts,
            moe,
            None,
            None,
            moe.activation_format,
        )
        if not supported:
            raise NotImplementedError(
                "ML5 MoE Triton fallback does not support this deployment "
                f"configuration: {reason or 'unknown reason'}"
            )
        if moe.moe_backend not in ("auto", "triton"):
            raise NotImplementedError(
                "ML5 MoE Triton fallback cannot honor "
                f"moe_backend={moe.moe_backend!r}; use 'auto' or 'triton'"
            )
        FusedMoEMethodBase.__init__(self, moe)
        self.unquantized_backend = UnquantizedMoeBackend.TRITON
        self.experts_cls = ClampedReLU2TritonExperts
        self.supports_pre_processed_weights = True


class ClampedReLU2RoutedExperts(RoutedExperts):
    def _get_quant_method(
        self,
        prefix: str,
        quant_config: QuantizationConfig | None,
        moe_config: FusedMoEConfig,
    ) -> FusedMoEMethodBase:
        if (
            quant_config is not None
            and moe_config.moe_backend == "auto"
            and current_platform.is_cuda()
            and (current_platform.is_device_capability(90) or current_platform.is_device_capability_family(120))
        ):
            moe_config.moe_backend = "humming"
        if (
            quant_config is not None
            or not current_platform.is_cuda()
            or current_platform.is_device_capability_family(100)
        ):
            return super()._get_quant_method(prefix, quant_config, moe_config)
        return ClampedReLU2UnquantizedFusedMoEMethod(moe_config)


class MistralLatentMoE(nn.Module):
    """Shortcut latent MoE with clamped squared-ReLU routed & shared experts."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        prefix: str,
        reduce_results: bool = True,
        has_shortcut: bool = True,
        uses_wide_residual: bool = True,
        draft_roce_overlap: bool = False,
        draft_roce_overlap_max_tokens: int = 32,
    ) -> None:
        super().__init__()
        quant_config = vllm_config.quant_config
        hidden_size = config.hidden_size
        latent_size = config.moe_latent_size
        num_experts = config.n_routed_experts
        num_shared = config.n_shared_experts
        clamp_scale = config.activation_tanh_clamp_scale

        self.shortcut_wide_residual = (
            WideResidualReadout(config.num_residual_streams)
            if uses_wide_residual
            else None
        )
        self.shortcut_norm = (
            RMSNorm(hidden_size, eps=config.rms_norm_eps) if has_shortcut else None
        )

        self._prefix = prefix
        self._uses_wide_residual = uses_wide_residual
        self._shard_down_gate = False
        self._down_gate_tp_rank = 0
        self._down_gate_tp_size = 1
        self._down_n_local = latent_size
        self._gate_n_local = num_experts
        self._down_gate_max_tokens = 0
        self._down_gate_active_max_tokens = 0
        self._down_gate_ready = False
        self._down_shard_use_sm121_bf16 = False
        self._fused_down_gate_gemv = False
        if is_fused_gather_down_gate_enabled():
            parallel_cfg = vllm_config.parallel_config
            self._shard_down_gate = validate_fused_gather_down_gate_config(
                latent_size=latent_size,
                hidden_size=hidden_size,
                num_experts=num_experts,
                tp_size=parallel_cfg.tensor_parallel_size,
                dp_size=parallel_cfg.data_parallel_size,
                enable_expert_parallel=parallel_cfg.enable_expert_parallel,
            )
            if self._shard_down_gate:
                self._down_gate_tp_rank = get_tensor_model_parallel_rank()
                self._down_gate_tp_size = parallel_cfg.tensor_parallel_size
                self._down_n_local = latent_size // self._down_gate_tp_size
                self._gate_n_local = num_experts // self._down_gate_tp_size
                self._down_gate_max_tokens = _fused_gather_max_tokens()
                self._down_gate_active_max_tokens = self._down_gate_max_tokens
                self._fused_down_gate_gemv = bool(
                    current_platform.is_cuda() and is_fused_down_gate_gemv_enabled()
                )
                if self._fused_down_gate_gemv:
                    logger.info_once(
                        "%s=1 enabled: fusing sharded down_proj (N=%d bf16) + "
                        "gate (N=%d fp32) into a single zero-copy SM121 BF16 "
                        "GEMV launch at M<=8 (0 B extra VRAM, 0 bit diffs vs 1row)",
                        ENV_FUSED_DOWN_GATE_GEMV,
                        self._down_n_local,
                        self._gate_n_local,
                    )
                logger.info_once(
                    "%s=1 enabled: using zero-copy row-slice views for "
                    "routed_expert_down_proj (N=%d/rank) and gate (N=%d/rank) "
                    "across TP=%d with fused mixer AR+gather at M<=%d (0 B extra "
                    "weight RAM; M>%d keeps Today's replicated path)",
                    ENV_FUSED_GATHER_DOWN_GATE,
                    self._down_n_local,
                    self._gate_n_local,
                    self._down_gate_tp_size,
                    self._down_gate_max_tokens,
                    self._down_gate_max_tokens,
                )

        # Keep full replicated `gate` and `routed_expert_down_proj` weights so
        # M > cap (prefill) executes Today's exact path with zero extra
        # collectives. Row slices along dim 0 are contiguous zero-copy views
        # bound in `process_weights_after_loading()` (0 bytes extra memory).
        self.gate = GateLinear(
            hidden_size,
            num_experts,
            out_dtype=torch.float32,
            force_fp32_compute=True,
            prefix=f"{prefix}.gate",
        )
        self.routed_expert_down_proj = ReplicatedLinear(
            hidden_size,
            latent_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.routed_expert_down_proj",
        )
        if self._shard_down_gate and self._down_gate_max_tokens >= 8:
            # Decode M<=8 uses the 192x5632 zero-copy row slice, never the full
            # 1536x5632 replicated weight; skip packing ~435 MB/rank of dead data.
            self.routed_expert_down_proj._skip_sm121_bf16_pack = True
        self.register_buffer("_down_proj_shard_weight", None, persistent=False)
        self.register_buffer("_down_proj_shard_fp8_values", None, persistent=False)
        self.register_buffer("_down_proj_shard_fp8_scales", None, persistent=False)
        self.register_buffer("_gate_shard_weight", None, persistent=False)
        self.router_biases: nn.Parameter | None = (
            nn.Parameter(torch.empty(num_experts, dtype=torch.float32))
            if getattr(config, "use_load_balancing_bias", True)
            else None
        )
        self._up_proj_shard = False
        self._reduce_combined = False
        self._up_proj_tp_rank = 0
        self._up_proj_tp_size = 1
        self._up_proj_k_local = latent_size
        self._up_proj_shard_max_tokens = 0
        self._up_proj_shard_active_max_tokens = 0
        self._up_proj_shard_ready = False
        self._up_proj_shard_use_sm121_bf16 = False
        self._up_proj_shard_bf16_ar = False
        self._up_proj_strided_x = False
        self._up_proj_fused_add = False
        if is_up_proj_shard_enabled():
            parallel_cfg = vllm_config.parallel_config
            self._up_proj_shard = validate_up_proj_shard_config(
                latent_size=latent_size,
                hidden_size=hidden_size,
                shared_intermediate_size=config.moe_intermediate_size * num_shared,
                tp_size=parallel_cfg.tensor_parallel_size,
                dp_size=parallel_cfg.data_parallel_size,
                enable_expert_parallel=parallel_cfg.enable_expert_parallel,
            )
            if self._up_proj_shard:
                self._reduce_combined = reduce_results
                self._up_proj_tp_rank = get_tensor_model_parallel_rank()
                self._up_proj_tp_size = parallel_cfg.tensor_parallel_size
                self._up_proj_k_local = latent_size // self._up_proj_tp_size
                self._up_proj_shard_max_tokens = _up_proj_shard_max_tokens()
                self._up_proj_shard_active_max_tokens = self._up_proj_shard_max_tokens
                self._up_proj_shard_bf16_ar = is_up_proj_shard_bf16_ar_enabled()
                self._up_proj_strided_x = is_up_proj_strided_x_enabled()
                self._up_proj_fused_add = is_up_proj_fused_add_enabled()
                logger.info_once(
                    "%s=1 enabled: keeping full replicated routed_expert_up_proj for "
                    "M>%d and extracting contiguous K=%d/rank slice (TP=%d) for "
                    "%s combined FFN all-reduce at M<=%d (strided_x=%s, fused_add=%s)",
                    ENV_UP_PROJ_SHARD,
                    self._up_proj_shard_max_tokens,
                    self._up_proj_k_local,
                    self._up_proj_tp_size,
                    "BF16 (opt-in BF16_AR)" if self._up_proj_shard_bf16_ar else "FP32",
                    self._up_proj_shard_max_tokens,
                    self._up_proj_strided_x,
                    self._up_proj_fused_add,
                )

        # Keep the full replicated up_proj weight so M > cap executes the exact
        # unmodified BF16 replicated path (zero prefill / multi-user regression).
        # The small contiguous [hidden_size, latent_size // TP] slice is extracted
        # into non-persistent buffers in `process_weights_after_loading()`.
        self.routed_expert_norm = RMSNorm(latent_size, eps=config.rms_norm_eps)
        self.routed_expert_up_proj = ReplicatedLinear(
            latent_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.routed_expert_up_proj",
        )
        if self._up_proj_shard and self._up_proj_shard_max_tokens >= 8:
            # Decode M<=8 uses the contiguous 5632x192 shard, never the full
            # 5632x1536 replicated weight; skip packing ~435 MB/rank of dead data.
            self.routed_expert_up_proj._skip_sm121_bf16_pack = True
        self.register_buffer("_up_proj_shard_weight", None, persistent=False)
        self.register_buffer("_up_proj_shard_fp8_values", None, persistent=False)
        self.register_buffer("_up_proj_shard_fp8_scales", None, persistent=False)

        scoring_func = getattr(config, "scoring_func", "sigmoid")
        routed_scale = getattr(config, "routed_scaling_factor", 1.0)
        bias_space: RouterBiasSpace = getattr(config, "router_bias_space", "logit")
        score_bias: torch.Tensor | None
        routing_function: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None
        if scoring_func == "sigmoid":
            score_bias = None
            routing_function = partial(
                sigmoid_bias_routing,
                router_biases=self.router_biases,
                routed_scale=routed_scale,
                bias_space=bias_space,
            )
        else:
            assert bias_space == "score", f"{bias_space=} needs sigmoid scores"
            score_bias, routing_function = self.router_biases, None

        want_shared_overlap = (
            os.environ.get("VLLM_MISTRAL5_MOE_SHARED_OVERLAP", "0") == "1"
            and current_platform.is_cuda()
            and not reduce_results
            and vllm_config.parallel_config.tensor_parallel_size > 1
            and vllm_config.parallel_config.data_parallel_size == 1
            and not vllm_config.parallel_config.enable_expert_parallel
        )
        want_draft_roce_overlap = (
            bool(draft_roce_overlap)
            and not uses_wide_residual
            and current_platform.is_cuda()
            and not envs.VLLM_BATCH_INVARIANT
            and vllm_config.parallel_config.tensor_parallel_size > 1
            and vllm_config.parallel_config.data_parallel_size == 1
            and not vllm_config.parallel_config.enable_expert_parallel
        )
        self.experts = FusedMoEFactory(
            num_experts=num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=latent_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=getattr(config, "norm_topk_prob", True),
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            scoring_func=scoring_func,
            routed_scaling_factor=routed_scale,
            e_score_correction_bias=score_bias,
            custom_routing_function=routing_function,
            activation=MoEActivation.CLAMPED_RELU2_NO_MUL.value,
            activation_clamped_relu2_limit=clamp_scale,
            ckpt_names=("w1", "w2", None),
            routed_scale_mode=RoutedScaleMode.ROUTER,
            router_logits_dtype=torch.float32,
            routed_experts_cls=ClampedReLU2RoutedExperts,
            reduce_results=not (want_shared_overlap or want_draft_roce_overlap),
        )
        self._overlap_shared_with_ar = bool(
            want_shared_overlap and self.experts.moe_config.skip_final_all_reduce
        )
        self._draft_roce_overlap = bool(
            want_draft_roce_overlap
            and not self._overlap_shared_with_ar
            and self.experts.moe_config.skip_final_all_reduce
        )
        self._draft_roce_overlap_max_tokens = (
            max(0, int(draft_roce_overlap_max_tokens))
            if self._draft_roce_overlap
            else 0
        )
        self._overlap_up_proj_with_shared = bool(
            self._overlap_shared_with_ar and is_moe_up_proj_overlap_enabled()
        )
        want_roce_split = bool(
            self._overlap_shared_with_ar
            and is_roce_split_overlap_enabled()
            and not envs.VLLM_BATCH_INVARIANT
        )
        self._roce_split_overlap = bool(
            want_roce_split and not self._overlap_up_proj_with_shared
        )
        if want_roce_split and self._overlap_up_proj_with_shared:
            logger.info_once(
                "%s=1 supersedes %s=1 on MoE layers during DECODE "
                "(dual-stream latent AR + rms_norm + routed_expert_up_proj "
                "overlapped with shared_experts avoids ~0.48 ms/round serial "
                "start/finish/rms_norm overhead; unset %s to force single-stream "
                "split-phase latent AR).",
                ENV_MOE_UP_PROJ_OVERLAP,
                ENV_ROCE_SPLIT_OVERLAP,
                ENV_MOE_UP_PROJ_OVERLAP,
            )
        elif self._roce_split_overlap:
            logger.info_once(
                "%s=1 enabled: single-stream split-phase RoCE latent AR "
                "overlapped with shared_experts on DECODE (M<=%d)",
                ENV_ROCE_SPLIT_OVERLAP,
                _shared_overlap_max_tokens(),
            )
        self._shared_overlap_max_tokens = _shared_overlap_max_tokens()
        requested_post_wr = get_moe_post_wr_order()
        self._post_wr_order: str | None = (
            requested_post_wr
            if (
                requested_post_wr is not None
                and self._overlap_shared_with_ar
                and not envs.VLLM_BATCH_INVARIANT
            )
            else None
        )
        if self._post_wr_order is not None:
            logger.info_once(
                "%s=%s enabled: exact non-starving MoE Post-WR ordering on "
                "DECODE (M<=%d, hi_prio_stream priority=-1, 0 differing bits)",
                ENV_MOE_POST_WR_ORDER,
                self._post_wr_order,
                self._shared_overlap_max_tokens,
            )
        self._shared_stream: torch.cuda.Stream | None = (
            _get_shared_overlap_stream() if self._overlap_shared_with_ar else None
        )
        self._shared_fork_ev: torch.cuda.Event | None = (
            torch.cuda.Event() if self._overlap_shared_with_ar else None
        )
        self._shared_join_ev: torch.cuda.Event | None = (
            torch.cuda.Event() if self._overlap_shared_with_ar else None
        )
        self._hi_prio_stream: torch.cuda.Stream | None = (
            _get_high_priority_overlap_stream()
            if self._post_wr_order is not None
            else None
        )
        self._hi_fork_ev: torch.cuda.Event | None = (
            torch.cuda.Event() if self._post_wr_order is not None else None
        )
        self._hi_join_ev: torch.cuda.Event | None = (
            torch.cuda.Event() if self._post_wr_order is not None else None
        )
        self.latent_size = latent_size
        self.hidden_size = hidden_size
        self.shared_experts = ClampedReLU2FeedForward(
            hidden_size=hidden_size,
            intermediate_size=config.moe_intermediate_size * num_shared,
            clamp_scale=clamp_scale,
            quant_config=quant_config,
            prefix=f"{prefix}.shared_experts",
            reduce_results=reduce_results,
        )
        # Registered LAST so vLLM's post-load walk visits all child linears first.
        self._shard_finalizer: _MoEShardFinalizer | None = (
            _MoEShardFinalizer(self)
            if (self._up_proj_shard or self._shard_down_gate)
            else None
        )
        from vllm.models.mistral.mistral_large5.nvidia.w2_sparsity_counter import (
            is_w2_sparsity_recording_enabled,
            record_dense_or_shared_w2_sparsity,
        )

        self._record_w2_sparsity = is_w2_sparsity_recording_enabled()
        if self._record_w2_sparsity:
            _layer_tag = f"{prefix}.shared_experts.w2"
            self.shared_experts.w2.register_forward_pre_hook(
                lambda _m, inp, _tag=_layer_tag: record_dense_or_shared_w2_sparsity(
                    "shared_w2", _tag, inp[0]
                )
                if inp and isinstance(inp[0], torch.Tensor)
                else None
            )

    def process_weights_after_loading(self) -> None:
        """Validate startup kernel support for `VLLM_MISTRAL5_UP_PROJ_SHARD=1`
        and `VLLM_MISTRAL5_FUSED_GATHER_DOWN_GATE=1`.

        Raises immediately at startup if the active SM121 BF16 or MXFP8 decode
        kernel does not support a sharded `(N, K)` shape instead of silently
        falling back to a slower path.
        """
        if not self._up_proj_shard and not self._shard_down_gate:
            return
        from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_gemv import (
            is_sm121_bf16_decode_enabled,
        )
        from vllm.models.mistral.mistral_large5.nvidia.sm121_fp8_decode import (
            is_sm121_fp8_decode_enabled,
        )

        if self._up_proj_shard:
            up_proj = self.routed_expert_up_proj
            if not isinstance(up_proj, ReplicatedLinear):
                raise RuntimeError(
                    f"{ENV_UP_PROJ_SHARD}=1 requires {self._prefix}.routed_expert_up_proj "
                    f"to be ReplicatedLinear, got {type(up_proj).__name__}"
                )
            k_local = self._up_proj_k_local
            start = self._up_proj_tp_rank * k_local
            end = start + k_local
            n_out = int(up_proj.output_size)
            if (
                k_local <= 0
                or k_local % _UP_PROJ_SHARD_K_ALIGN != 0
                or end > int(up_proj.input_size)
            ):
                raise ValueError(
                    f"{ENV_UP_PROJ_SHARD}=1: unsupported shape (N={n_out}, K={k_local}) "
                    f"for {self._prefix}.routed_expert_up_proj; K must be a positive "
                    f"multiple of {_UP_PROJ_SHARD_K_ALIGN}"
                )
            if hasattr(up_proj, "b12x_mxfp8_packed_weight"):
                pw = up_proj.b12x_mxfp8_packed_weight
                pw_k = int(pw.in_features)
                pw_pad_k = int(pw.padded_in_features)
                pw_n = int(pw.out_features)
                if pw_n != n_out or pw_k != self.latent_size or end > pw_pad_k:
                    raise RuntimeError(
                        f"{ENV_UP_PROJ_SHARD}=1: packed MXFP8 shape mismatch on "
                        f"{self._prefix}.routed_expert_up_proj: got "
                        f"(N={pw_n}, K={pw_k}, padded_K={pw_pad_k}), expected "
                        f"(N={n_out}, K={self.latent_size})"
                    )
                if pw.weight.values.is_cuda:
                    if not is_sm121_fp8_decode_enabled():
                        raise RuntimeError(
                            f"{ENV_UP_PROJ_SHARD}=1 on MXFP8 requires "
                            "VLLM_MISTRAL5_SM121_MXFP8_DECODE=1 for exact FP32 "
                            f"sharded decode on {self._prefix}.routed_expert_up_proj"
                        )
                    if not getattr(up_proj, "_sm121_fast_mxfp8_decode", False):
                        raise RuntimeError(
                            f"{ENV_UP_PROJ_SHARD}=1 with VLLM_MISTRAL5_SM121_MXFP8_DECODE=1 "
                            f"requires SM121 W8A16 decode support for "
                            f"{self._prefix}.routed_expert_up_proj "
                            f"(N={pw_n}, K={pw_k}, padded_K={pw_pad_k}), but "
                            "_sm121_fast_mxfp8_decode is False"
                        )
                src_vals = pw.weight.values[:n_out, start:end].detach()
                src_scales = (
                    pw.weight.scale_rows.view(pw_n, pw_pad_k // 32)[
                        :n_out, start // 32 : end // 32
                    ].detach()
                )
                if (
                    self._up_proj_shard_fp8_values is not None
                    and self._up_proj_shard_fp8_values.shape == src_vals.shape
                    and self._up_proj_shard_fp8_values.dtype == src_vals.dtype
                    and self._up_proj_shard_fp8_values.device == src_vals.device
                ):
                    self._up_proj_shard_fp8_values.copy_(src_vals)
                else:
                    self._up_proj_shard_fp8_values = src_vals.contiguous()
                if (
                    self._up_proj_shard_fp8_scales is not None
                    and self._up_proj_shard_fp8_scales.shape == src_scales.shape
                    and self._up_proj_shard_fp8_scales.dtype == src_scales.dtype
                    and self._up_proj_shard_fp8_scales.device == src_scales.device
                ):
                    self._up_proj_shard_fp8_scales.copy_(src_scales)
                else:
                    self._up_proj_shard_fp8_scales = src_scales.contiguous()
                self._up_proj_shard_weight = None
                self._up_proj_shard_use_sm121_bf16 = False
                # SM121 W8A16 supports M=1..8 with exact FP32 out and zero scale_mma
                # copy; M>8 falls back cleanly to Today's replicated b12x W8A8 path.
                self._up_proj_shard_active_max_tokens = min(
                    8, self._up_proj_shard_max_tokens
                )
                shape_key = ("mxfp8_up_shard", n_out, k_local, k_local)
                if shape_key not in _VERIFIED_UP_PROJ_SHARD_SHAPES:
                    dev = self._up_proj_shard_fp8_values.device
                    if dev.type == "cuda":
                        from vllm.models.mistral.mistral_large5.nvidia.sm121_fp8_decode import (
                            sm121_mxfp8_w8a16,
                        )

                        probe_x = torch.zeros(
                            (1, k_local), dtype=torch.bfloat16, device=dev
                        )
                        try:
                            probe_y = sm121_mxfp8_w8a16(
                                probe_x,
                                self._up_proj_shard_fp8_values,
                                self._up_proj_shard_fp8_scales,
                                out_fp32=True,
                            )
                        except Exception as exc:
                            raise RuntimeError(
                                f"{ENV_UP_PROJ_SHARD}=1: SM121 MXFP8 decode kernel "
                                f"failed startup probe for "
                                f"{self._prefix}.routed_expert_up_proj "
                                f"(N={n_out}, K={k_local}): {exc}"
                            ) from exc
                        if (
                            probe_y.shape != (1, n_out)
                            or probe_y.dtype != torch.float32
                        ):
                            raise RuntimeError(
                                f"{ENV_UP_PROJ_SHARD}=1: unexpected probe output "
                                f"{tuple(probe_y.shape)} {probe_y.dtype} for "
                                f"{self._prefix}.routed_expert_up_proj"
                            )
                    _VERIFIED_UP_PROJ_SHARD_SHAPES.add(shape_key)
            elif isinstance(up_proj.quant_method, UnquantizedLinearMethod):
                if up_proj.weight.ndim != 2 or tuple(up_proj.weight.shape) != (
                    n_out,
                    self.latent_size,
                ):
                    raise RuntimeError(
                        f"{ENV_UP_PROJ_SHARD}=1: invalid BF16 weight on "
                        f"{self._prefix}.routed_expert_up_proj: "
                        f"shape={tuple(up_proj.weight.shape)}, "
                        f"expected={(n_out, self.latent_size)}"
                    )
                src_w = up_proj.weight[:, start:end].detach()
                if (
                    self._up_proj_shard_weight is not None
                    and self._up_proj_shard_weight.shape == src_w.shape
                    and self._up_proj_shard_weight.dtype == src_w.dtype
                    and self._up_proj_shard_weight.device == src_w.device
                ):
                    self._up_proj_shard_weight.copy_(src_w)
                else:
                    self._up_proj_shard_weight = src_w.contiguous()
                self._up_proj_shard_fp8_values = None
                self._up_proj_shard_fp8_scales = None
                self._up_proj_shard_active_max_tokens = self._up_proj_shard_max_tokens
                use_sm121 = False
                if (
                    is_sm121_bf16_decode_enabled()
                    and self._up_proj_shard_weight.is_cuda
                    and self._up_proj_shard_weight.dtype == torch.bfloat16
                    and not envs.VLLM_BATCH_INVARIANT
                ):
                    if not getattr(
                        up_proj.quant_method, "_use_sm121_bf16_decode", False
                    ):
                        raise RuntimeError(
                            f"{ENV_UP_PROJ_SHARD}=1 with VLLM_MISTRAL5_SM121_BF16_DECODE=1 "
                            f"requires SM121 BF16 GEMV support for "
                            f"{self._prefix}.routed_expert_up_proj "
                            f"(N={n_out}, K={k_local}), but _use_sm121_bf16_decode is False"
                        )
                    use_sm121 = True
                    from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_packed_gemv import (
                        maybe_pack_bf16_weight,
                    )

                    maybe_pack_bf16_weight(
                        self._up_proj_shard_weight,
                        prefix=f"{self._prefix}.routed_expert_up_proj_shard",
                    )
                    shape_key = ("bf16_up_shard", n_out, k_local, k_local)
                    if shape_key not in _VERIFIED_UP_PROJ_SHARD_SHAPES:
                        probe_x = torch.zeros(
                            (1, k_local),
                            dtype=torch.bfloat16,
                            device=self._up_proj_shard_weight.device,
                        )
                        try:
                            probe_y = torch.ops.vllm.ml5_sm121_bf16_gemv(
                                probe_x, self._up_proj_shard_weight, True
                            )
                        except Exception as exc:
                            raise RuntimeError(
                                f"{ENV_UP_PROJ_SHARD}=1: SM121 BF16 GEMV kernel "
                                f"failed startup probe for "
                                f"{self._prefix}.routed_expert_up_proj "
                                f"(N={n_out}, K={k_local}): {exc}"
                            ) from exc
                        if (
                            probe_y.shape != (1, n_out)
                            or probe_y.dtype != torch.float32
                        ):
                            raise RuntimeError(
                                f"{ENV_UP_PROJ_SHARD}=1: unexpected probe output "
                                f"{tuple(probe_y.shape)} {probe_y.dtype} for "
                                f"{self._prefix}.routed_expert_up_proj"
                            )
                        _VERIFIED_UP_PROJ_SHARD_SHAPES.add(shape_key)
                self._up_proj_shard_use_sm121_bf16 = use_sm121
            elif is_sm121_fp8_decode_enabled():
                from vllm.model_executor.layers.quantization.online.mxfp8 import (
                    Mxfp8OnlineLinearMethod,
                )

                if isinstance(up_proj.quant_method, Mxfp8OnlineLinearMethod):
                    raise RuntimeError(
                        f"{ENV_UP_PROJ_SHARD}=1 with VLLM_MISTRAL5_SM121_MXFP8_DECODE=1 "
                        f"expected b12x_mxfp8_packed_weight on "
                        f"{self._prefix}.routed_expert_up_proj (N={n_out}, K={k_local})"
                    )

            # Validate `shared_experts.w2` (keeps its original reduce_results so
            # M > cap executes Today's path unmodified; `_apply_row_parallel_fp32`
            # always returns the unreduced FP32 partial for M <= cap).
            proj = self.shared_experts.w2
            name = "shared_experts.w2"
            if not isinstance(proj, RowParallelLinear):
                raise RuntimeError(
                    f"{ENV_UP_PROJ_SHARD}=1 requires {self._prefix}.{name} to be "
                    f"RowParallelLinear, got {type(proj).__name__}"
                )
            sh_k_local = int(proj.input_size_per_partition)
            sh_n_out = int(proj.output_size)
            if sh_k_local <= 0 or sh_k_local % _UP_PROJ_SHARD_K_ALIGN != 0:
                raise ValueError(
                    f"{ENV_UP_PROJ_SHARD}=1: unsupported shape (N={sh_n_out}, K={sh_k_local}) "
                    f"for {self._prefix}.{name}; K must be a positive multiple of "
                    f"{_UP_PROJ_SHARD_K_ALIGN}"
                )
            if hasattr(proj, "b12x_mxfp8_packed_weight"):
                pw = proj.b12x_mxfp8_packed_weight
                pw_k = int(pw.in_features)
                pw_pad_k = int(pw.padded_in_features)
                pw_n = int(pw.out_features)
                if pw_k != sh_k_local or pw_k % _UP_PROJ_SHARD_K_ALIGN != 0:
                    raise RuntimeError(
                        f"{ENV_UP_PROJ_SHARD}=1: packed MXFP8 shape mismatch on "
                        f"{self._prefix}.{name}: got (N={pw_n}, K={pw_k}, "
                        f"padded_K={pw_pad_k}), expected K={sh_k_local}"
                    )
                if is_sm121_fp8_decode_enabled():
                    if not getattr(proj, "_sm121_fast_mxfp8_decode", False):
                        raise RuntimeError(
                            f"{ENV_UP_PROJ_SHARD}=1 with VLLM_MISTRAL5_SM121_MXFP8_DECODE=1 "
                            f"requires SM121 W8A16 decode support for {self._prefix}.{name} "
                            f"(N={pw_n}, K={pw_k}, padded_K={pw_pad_k}), but "
                            "_sm121_fast_mxfp8_decode is False (would fall back silently to "
                            "b12x W8A8). Ensure K % 32 == 0 support is present in "
                            "b12x.py and sm121_fp8_decode.py."
                        )
                    shape_key = ("mxfp8", pw_n, pw_k, pw_pad_k)
                    if shape_key not in _VERIFIED_UP_PROJ_SHARD_SHAPES:
                        dev = pw.weight.values.device
                        if dev.type == "cuda":
                            from vllm.model_executor.kernels.linear.mxfp8.b12x import (
                                _apply_b12x_mxfp8_packed_linear,
                            )

                            probe_x = torch.zeros(
                                (1, pw_k), dtype=torch.bfloat16, device=dev
                            )
                            try:
                                probe_y = _apply_b12x_mxfp8_packed_linear(
                                    proj, probe_x, None, out_fp32=True
                                )
                            except Exception as exc:
                                raise RuntimeError(
                                    f"{ENV_UP_PROJ_SHARD}=1: SM121 MXFP8 decode kernel "
                                    f"failed startup probe for {self._prefix}.{name} "
                                    f"(N={pw_n}, K={pw_k}, padded_K={pw_pad_k}): {exc}"
                                ) from exc
                            if (
                                probe_y.shape != (1, pw_n)
                                or probe_y.dtype != torch.float32
                            ):
                                raise RuntimeError(
                                    f"{ENV_UP_PROJ_SHARD}=1: unexpected probe output "
                                    f"{tuple(probe_y.shape)} {probe_y.dtype} for "
                                    f"{self._prefix}.{name}"
                                )
                        _VERIFIED_UP_PROJ_SHARD_SHAPES.add(shape_key)
            elif isinstance(proj.quant_method, UnquantizedLinearMethod):
                if (
                    proj.weight.ndim != 2
                    or tuple(proj.weight.shape) != (sh_n_out, sh_k_local)
                    or not proj.weight.is_contiguous()
                ):
                    raise RuntimeError(
                        f"{ENV_UP_PROJ_SHARD}=1: invalid BF16 weight on "
                        f"{self._prefix}.{name}: shape={tuple(proj.weight.shape)}, "
                        f"expected={(sh_n_out, sh_k_local)}, "
                        f"contiguous={proj.weight.is_contiguous()}"
                    )
                if (
                    is_sm121_bf16_decode_enabled()
                    and proj.weight.is_cuda
                    and proj.weight.dtype == torch.bfloat16
                    and not envs.VLLM_BATCH_INVARIANT
                ):
                    if not getattr(proj.quant_method, "_use_sm121_bf16_decode", False):
                        raise RuntimeError(
                            f"{ENV_UP_PROJ_SHARD}=1 with VLLM_MISTRAL5_SM121_BF16_DECODE=1 "
                            f"requires SM121 BF16 GEMV support for {self._prefix}.{name} "
                            f"(N={sh_n_out}, K={sh_k_local}), but _use_sm121_bf16_decode is False"
                        )
                    shape_key = ("bf16", sh_n_out, sh_k_local, sh_k_local)
                    if shape_key not in _VERIFIED_UP_PROJ_SHARD_SHAPES:
                        probe_x = torch.zeros(
                            (1, sh_k_local),
                            dtype=torch.bfloat16,
                            device=proj.weight.device,
                        )
                        try:
                            probe_y = torch.ops.vllm.ml5_sm121_bf16_gemv(
                                probe_x, proj.weight, True
                            )
                        except Exception as exc:
                            raise RuntimeError(
                                f"{ENV_UP_PROJ_SHARD}=1: SM121 BF16 GEMV kernel "
                                f"failed startup probe for {self._prefix}.{name} "
                                f"(N={sh_n_out}, K={sh_k_local}): {exc}"
                            ) from exc
                        if (
                            probe_y.shape != (1, sh_n_out)
                            or probe_y.dtype != torch.float32
                        ):
                            raise RuntimeError(
                                f"{ENV_UP_PROJ_SHARD}=1: unexpected probe output "
                                f"{tuple(probe_y.shape)} {probe_y.dtype} for "
                                f"{self._prefix}.{name}"
                            )
                        _VERIFIED_UP_PROJ_SHARD_SHAPES.add(shape_key)
            elif is_sm121_fp8_decode_enabled():
                from vllm.model_executor.layers.quantization.online.mxfp8 import (
                    Mxfp8OnlineLinearMethod,
                )

                if isinstance(proj.quant_method, Mxfp8OnlineLinearMethod):
                    raise RuntimeError(
                        f"{ENV_UP_PROJ_SHARD}=1 with VLLM_MISTRAL5_SM121_MXFP8_DECODE=1 "
                        f"expected b12x_mxfp8_packed_weight on {self._prefix}.{name} "
                        f"(N={sh_n_out}, K={sh_k_local})"
                    )
            self._up_proj_shard_ready = True

        if self._shard_down_gate:
            down_proj = self.routed_expert_down_proj
            if not isinstance(down_proj, ReplicatedLinear):
                raise RuntimeError(
                    f"{ENV_FUSED_GATHER_DOWN_GATE}=1 requires "
                    f"{self._prefix}.routed_expert_down_proj to be ReplicatedLinear, "
                    f"got {type(down_proj).__name__}"
                )
            d_n_local = self._down_n_local
            d_start = self._down_gate_tp_rank * d_n_local
            d_end = d_start + d_n_local
            d_k = int(down_proj.input_size)
            if d_n_local <= 0 or d_n_local % 8 != 0 or d_end > int(down_proj.output_size):
                raise ValueError(
                    f"{ENV_FUSED_GATHER_DOWN_GATE}=1: unsupported down_proj slice "
                    f"(N_local={d_n_local}, start={d_start}, full_N={down_proj.output_size})"
                )
            if hasattr(down_proj, "b12x_mxfp8_packed_weight"):
                pw = down_proj.b12x_mxfp8_packed_weight
                pw_n = int(pw.out_features)
                pw_k = int(pw.in_features)
                pw_pad_k = int(pw.padded_in_features)
                if pw_n != self.latent_size or pw_k != d_k or d_end > pw_n:
                    raise RuntimeError(
                        f"{ENV_FUSED_GATHER_DOWN_GATE}=1: packed MXFP8 shape mismatch on "
                        f"{self._prefix}.routed_expert_down_proj: got (N={pw_n}, K={pw_k}), "
                        f"expected (N={self.latent_size}, K={d_k})"
                    )
                if pw.weight.values.is_cuda:
                    if not is_sm121_fp8_decode_enabled():
                        raise RuntimeError(
                            f"{ENV_FUSED_GATHER_DOWN_GATE}=1 on MXFP8 requires "
                            "VLLM_MISTRAL5_SM121_MXFP8_DECODE=1 for bit-exact "
                            "zero-copy sharded decode on "
                            f"{self._prefix}.routed_expert_down_proj"
                        )
                    if not getattr(down_proj, "_sm121_fast_mxfp8_decode", False):
                        raise RuntimeError(
                            f"{ENV_FUSED_GATHER_DOWN_GATE}=1 with "
                            "VLLM_MISTRAL5_SM121_MXFP8_DECODE=1 requires SM121 W8A16 decode "
                            f"support for {self._prefix}.routed_expert_down_proj "
                            f"(N={pw_n}, K={pw_k}, padded_K={pw_pad_k}), but "
                            "_sm121_fast_mxfp8_decode is False"
                        )
                # Zero-copy contiguous row-slice views along dim 0 (0 B extra RAM).
                vals_view = pw.weight.values[d_start:d_end].detach()
                scales_view = pw.weight.scale_rows.view(pw_n, pw_pad_k // 32)[
                    d_start:d_end
                ].detach()
                if not vals_view.is_contiguous() or not scales_view.is_contiguous():
                    raise RuntimeError(
                        f"{ENV_FUSED_GATHER_DOWN_GATE}=1: expected contiguous MXFP8 "
                        f"row views on {self._prefix}.routed_expert_down_proj"
                    )
                self._down_proj_shard_fp8_values = vals_view
                self._down_proj_shard_fp8_scales = scales_view
                self._down_proj_shard_weight = None
                self._down_shard_use_sm121_bf16 = False
                # SM121 W8A16 supports M=1..8 directly on zero-copy views (0 B extra
                # RAM, 0 bit diffs); M>8 falls back to Today's replicated b12x W8A8.
                self._down_gate_active_max_tokens = min(
                    8, self._down_gate_max_tokens
                )
                shape_key = ("down_mxfp8_view", d_n_local, pw_k, pw_pad_k)
                if shape_key not in _VERIFIED_DOWN_GATE_SHARD_SHAPES:
                    dev = vals_view.device
                    if dev.type == "cuda":
                        from vllm.models.mistral.mistral_large5.nvidia.sm121_fp8_decode import (
                            sm121_mxfp8_w8a16,
                        )

                        probe_x = torch.zeros(
                            (1, pw_k), dtype=torch.bfloat16, device=dev
                        )
                        probe_y = sm121_mxfp8_w8a16(
                            probe_x, vals_view, scales_view, out_fp32=False
                        )
                        if (
                            probe_y.shape != (1, d_n_local)
                            or probe_y.dtype != torch.bfloat16
                        ):
                            raise RuntimeError(
                                f"{ENV_FUSED_GATHER_DOWN_GATE}=1: unexpected "
                                f"down_proj probe output {tuple(probe_y.shape)} "
                                f"{probe_y.dtype}"
                            )
                    _VERIFIED_DOWN_GATE_SHARD_SHAPES.add(shape_key)
            elif isinstance(down_proj.quant_method, UnquantizedLinearMethod):
                if (
                    down_proj.weight.ndim != 2
                    or tuple(down_proj.weight.shape) != (self.latent_size, d_k)
                    or not down_proj.weight.is_contiguous()
                ):
                    raise RuntimeError(
                        f"{ENV_FUSED_GATHER_DOWN_GATE}=1: invalid BF16 weight on "
                        f"{self._prefix}.routed_expert_down_proj: "
                        f"shape={tuple(down_proj.weight.shape)}, "
                        f"expected={(self.latent_size, d_k)}"
                    )
                # Zero-copy contiguous row-slice view along dim 0 (0 B extra RAM).
                down_view = down_proj.weight.detach()[d_start:d_end]
                if not down_view.is_contiguous():
                    raise RuntimeError(
                        f"{ENV_FUSED_GATHER_DOWN_GATE}=1: expected contiguous BF16 "
                        f"down_proj row view on {self._prefix}.routed_expert_down_proj"
                    )
                use_sm121_down = False
                if (
                    is_sm121_bf16_decode_enabled()
                    and down_view.is_cuda
                    and down_view.dtype == torch.bfloat16
                    and not envs.VLLM_BATCH_INVARIANT
                ):
                    if not getattr(
                        down_proj.quant_method, "_use_sm121_bf16_decode", False
                    ):
                        raise RuntimeError(
                            f"{ENV_FUSED_GATHER_DOWN_GATE}=1 with "
                            "VLLM_MISTRAL5_SM121_BF16_DECODE=1 requires SM121 BF16 GEMV "
                            f"support for {self._prefix}.routed_expert_down_proj "
                            f"(N={d_n_local}, K={d_k})"
                        )
                    use_sm121_down = True
                    shape_key = ("down_bf16_view", d_n_local, d_k, d_k)
                    if shape_key not in _VERIFIED_DOWN_GATE_SHARD_SHAPES:
                        probe_x = torch.zeros(
                            (1, d_k),
                            dtype=torch.bfloat16,
                            device=down_view.device,
                        )
                        probe_y = torch.ops.vllm.ml5_sm121_bf16_gemv(
                            probe_x, down_view, False
                        )
                        if (
                            probe_y.shape != (1, d_n_local)
                            or probe_y.dtype != torch.bfloat16
                        ):
                            raise RuntimeError(
                                f"{ENV_FUSED_GATHER_DOWN_GATE}=1: unexpected "
                                f"down_proj probe output {tuple(probe_y.shape)} "
                                f"{probe_y.dtype}"
                            )
                        _VERIFIED_DOWN_GATE_SHARD_SHAPES.add(shape_key)
                self._down_proj_shard_weight = down_view
                self._down_proj_shard_fp8_values = None
                self._down_proj_shard_fp8_scales = None
                self._down_shard_use_sm121_bf16 = use_sm121_down
                self._down_gate_active_max_tokens = self._down_gate_max_tokens
            elif is_sm121_fp8_decode_enabled():
                from vllm.model_executor.layers.quantization.online.mxfp8 import (
                    Mxfp8OnlineLinearMethod,
                )

                if isinstance(down_proj.quant_method, Mxfp8OnlineLinearMethod):
                    raise RuntimeError(
                        f"{ENV_FUSED_GATHER_DOWN_GATE}=1 with "
                        "VLLM_MISTRAL5_SM121_MXFP8_DECODE=1 expected "
                        f"b12x_mxfp8_packed_weight on {self._prefix}.routed_expert_down_proj"
                    )

            gate = self.gate
            if not isinstance(gate, GateLinear):
                raise RuntimeError(
                    f"{ENV_FUSED_GATHER_DOWN_GATE}=1 requires {self._prefix}.gate to be "
                    f"GateLinear, got {type(gate).__name__}"
                )
            g_n_local = self._gate_n_local
            g_start = self._down_gate_tp_rank * g_n_local
            g_end = g_start + g_n_local
            g_k = int(gate.input_size)
            if (
                gate.weight.ndim != 2
                or tuple(gate.weight.shape) != (gate.output_size, g_k)
                or not gate.weight.is_contiguous()
                or g_end > gate.output_size
            ):
                raise RuntimeError(
                    f"{ENV_FUSED_GATHER_DOWN_GATE}=1: invalid gate weight on "
                    f"{self._prefix}.gate: shape={tuple(gate.weight.shape)}, "
                    f"expected={(gate.output_size, g_k)}"
                )
            # Zero-copy contiguous row-slice view along dim 0 (0 B extra RAM).
            gate_view = gate.weight.detach()[g_start:g_end]
            if not gate_view.is_contiguous():
                raise RuntimeError(
                    f"{ENV_FUSED_GATHER_DOWN_GATE}=1: expected contiguous gate row "
                    f"view on {self._prefix}.gate"
                )
            self._gate_shard_weight = gate_view
            if gate_view.is_cuda:
                shape_key = (
                    "gate_view",
                    g_n_local,
                    g_k,
                    int(gate_view.dtype == torch.float32),
                )
                if shape_key not in _VERIFIED_DOWN_GATE_SHARD_SHAPES:
                    probe_x = torch.zeros(
                        (1, g_k), dtype=torch.bfloat16, device=gate_view.device
                    )
                    probe_g = self._run_gate_shard(probe_x)
                    if probe_g.shape != (1, g_n_local) or probe_g.dtype != torch.float32:
                        raise RuntimeError(
                            f"{ENV_FUSED_GATHER_DOWN_GATE}=1: unexpected gate probe "
                            f"output {tuple(probe_g.shape)} {probe_g.dtype}"
                        )
                    _VERIFIED_DOWN_GATE_SHARD_SHAPES.add(shape_key)
            self._down_gate_ready = True

    def _run_gate_shard(self, router_input: torch.Tensor) -> torch.Tensor:
        """Compute this TP rank's FP32 gate logits `[..., E/TP]` on the zero-copy
        row-slice view, mirroring `GateLinear.forward` tier-for-tier so M<=8 is
        bit-identical to the replicated gate."""
        w = self._gate_shard_weight
        assert w is not None, (
            f"{ENV_FUSED_GATHER_DOWN_GATE}=1: gate shard view not initialized for {self._prefix}"
        )
        orig_shape = router_input.shape
        x_2d = router_input.reshape(-1, orig_shape[-1])
        m = x_2d.shape[0]
        if m == 0:
            return x_2d.new_empty(
                (*orig_shape[:-1], self._gate_n_local), dtype=torch.float32
            )
        gate = self.gate
        if (
            gate.allow_ll_bf16_gemm
            and m <= gate.ll_bf16_max_tokens
            and x_2d.dtype == torch.bfloat16
        ):
            from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import (
                ll_bf16_gemm,
            )

            out = ll_bf16_gemm(x_2d, w)
        elif (
            gate._use_sm121_bf16_decode
            and gate.is_unquantized
            and gate.out_dtype == torch.float32
            and w.dtype == torch.bfloat16
            and x_2d.dtype == torch.bfloat16
            and x_2d.is_cuda
            and 1 <= m <= 8
            and w.is_contiguous()
        ):
            out = torch.ops.vllm.ml5_sm121_bf16_gemv(
                x_2d if x_2d.is_contiguous() else x_2d.contiguous(),
                w,
                True,
            )
        elif gate.allow_cublas_router_gemm and x_2d.dtype == torch.bfloat16:
            out = torch.mm(x_2d, w.T, out_dtype=torch.float32)
        else:
            x_in = x_2d.to(w.dtype) if x_2d.dtype != w.dtype else x_2d
            if envs.VLLM_BATCH_INVARIANT and x_in.is_cuda:
                out = linear_batch_invariant(x_in, w, None)
            else:
                out = F.linear(x_in, w)
            if out.dtype != torch.float32:
                out = out.float()
        return out.view(*orig_shape[:-1], self._gate_n_local)

    def _run_down_proj_shard(
        self,
        router_input: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
    ) -> torch.Tensor:
        """Compute this TP rank's BF16 `routed_expert_down_proj` slice
        `[..., D/TP]` directly on the zero-copy row-slice view."""
        if self._down_proj_shard_fp8_values is not None:
            assert self._down_proj_shard_fp8_scales is not None
            x = (
                router_input
                if isinstance(down_proj_input, QuantizedActivation)
                else down_proj_input
            )
            orig_shape = x.shape
            x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
            if x_2d.shape[0] == 0:
                return x_2d.new_empty(
                    (*orig_shape[:-1], self._down_n_local), dtype=torch.bfloat16
                )
            from vllm.models.mistral.mistral_large5.nvidia.sm121_fp8_decode import (
                sm121_mxfp8_w8a16,
            )

            out = sm121_mxfp8_w8a16(
                x_2d,
                self._down_proj_shard_fp8_values,
                self._down_proj_shard_fp8_scales,
                out_fp32=False,
            )
            return out.view(*orig_shape[:-1], self._down_n_local)

        w = self._down_proj_shard_weight
        assert w is not None, (
            f"{ENV_FUSED_GATHER_DOWN_GATE}=1: down_proj shard view not initialized "
            f"for {self._prefix}"
        )
        assert not isinstance(down_proj_input, QuantizedActivation)
        orig_shape = down_proj_input.shape
        x_2d = down_proj_input.reshape(-1, orig_shape[-1])
        m = x_2d.shape[0]
        if m == 0:
            return x_2d.new_empty(
                (*orig_shape[:-1], self._down_n_local), dtype=w.dtype
            )
        if envs.VLLM_BATCH_INVARIANT and x_2d.is_cuda:
            out = linear_batch_invariant(x_2d, w, None)
        elif (
            self._down_shard_use_sm121_bf16
            and x_2d.is_cuda
            and x_2d.dtype == torch.bfloat16
            and w.dtype == torch.bfloat16
            and 1 <= m <= 8
        ):
            out = torch.ops.vllm.ml5_sm121_bf16_gemv(
                x_2d if x_2d.is_contiguous() else x_2d.contiguous(),
                w,
                False,
            )
        else:
            out = F.linear(x_2d, w)
        return out.view(*orig_shape[:-1], self._down_n_local)

    def compute_local_down_gate(
        self,
        router_input: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute local sharded `(down_slice [M, D/TP] bf16, gate_slice [M, E/TP] fp32)`
        using zero-copy row-slice views."""
        if not self._down_gate_ready:
            self.process_weights_after_loading()
        if (
            self._fused_down_gate_gemv
            and not isinstance(down_proj_input, QuantizedActivation)
            and self._down_proj_shard_fp8_values is None
            and self._down_shard_use_sm121_bf16
            and self.gate._use_sm121_bf16_decode
            and self.gate.is_unquantized
            and self.gate.out_dtype == torch.float32
            and not envs.VLLM_BATCH_INVARIANT
            and router_input.is_cuda
            and router_input.dtype == torch.bfloat16
            and down_proj_input.dtype == torch.bfloat16
            and down_proj_input.shape == router_input.shape
            and down_proj_input.data_ptr() == router_input.data_ptr()
            and self._down_proj_shard_weight is not None
            and self._gate_shard_weight is not None
            and self._down_proj_shard_weight.dtype == torch.bfloat16
            and self._gate_shard_weight.dtype == torch.bfloat16
            and self._down_proj_shard_weight.is_contiguous()
            and self._gate_shard_weight.is_contiguous()
        ):
            orig_shape = router_input.shape
            x_2d = router_input.reshape(-1, orig_shape[-1])
            m, k = x_2d.shape
            if 1 <= m <= 8 and (k & 7) == 0:
                x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
                down_out, gate_out = torch.ops.vllm.ml5_sm121_bf16_gemv_dual(
                    x_c,
                    self._down_proj_shard_weight,
                    self._gate_shard_weight,
                )
                return (
                    down_out.view(*orig_shape[:-1], self._down_n_local),
                    gate_out.view(*orig_shape[:-1], self._gate_n_local),
                )
        gate_slice = self._run_gate_shard(router_input)
        down_slice = self._run_down_proj_shard(router_input, down_proj_input)
        return down_slice, gate_slice

    def _can_fuse_up_proj_add(
        self, ffn_tokens: int, routed_output: torch.Tensor
    ) -> bool:
        """Whether `_run_up_proj_shard_fp32` can fuse exact FP32 accumulation
        directly into `shared_partial` inside the SM121 BF16 GEMV kernel."""
        if (
            not self._up_proj_fused_add
            or not self._up_proj_shard_use_sm121_bf16
            or self._up_proj_shard_fp8_values is not None
            or self._up_proj_shard_weight is None
            or envs.VLLM_BATCH_INVARIANT
            or not (1 <= ffn_tokens <= 8)
            or not routed_output.is_cuda
            or routed_output.dtype != torch.bfloat16
        ):
            return False
        from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_packed_gemv import (
            can_use_sm121_bf16_subset_gemv,
        )

        return can_use_sm121_bf16_subset_gemv(self._up_proj_shard_weight)

    def _prepare_up_proj_shard_input(
        self,
        routed_output: torch.Tensor,
        *,
        allow_strided: bool,
    ) -> tuple[torch.Tensor, int, tuple[int, ...]]:
        """Prepare `(x_2d, x_col_offset, orig_shape)` for the local up_proj shard.

        When `allow_strided` is True and `routed_output` is 2D (or contiguous
        N-D) BF16 CUDA with 16B-aligned slice pointer and 8-elem-aligned stride,
        returns the contiguous `[M, latent_size]` buffer with `x_col_offset =
        rank * k_local` (avoiding `.contiguous()` even under `torch.compile`).
        Otherwise returns a contiguous `[M, k_local]` copy with `x_col_offset = 0`.
        """
        k_local = self._up_proj_k_local
        start = self._up_proj_tp_rank * k_local
        orig_shape = (*routed_output.shape[:-1], k_local)
        if (
            allow_strided
            and routed_output.is_cuda
            and routed_output.dtype == torch.bfloat16
            and self._up_proj_shard_fp8_values is None
            and not envs.VLLM_BATCH_INVARIANT
        ):
            if routed_output.ndim == 2:
                full_2d: torch.Tensor | None = routed_output
            elif routed_output.is_contiguous():
                full_2d = routed_output.view(-1, self.latent_size)
            else:
                full_2d = None
            if (
                full_2d is not None
                and full_2d.stride(1) == 1
                and (start & 7) == 0
                and (full_2d.shape[0] <= 1 or (full_2d.stride(0) & 7) == 0)
            ):
                return full_2d, start, orig_shape
        x_slice = routed_output[..., start : start + k_local]
        return x_slice.reshape(-1, k_local).contiguous(), 0, orig_shape

    def _slice_up_proj_input(
        self, routed_output: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Size]:
        """Extract this TP rank's contiguous 2D `[M, latent_size // TP]` slice."""
        k_local = self._up_proj_k_local
        start = self._up_proj_tp_rank * k_local
        x_slice = routed_output[..., start : start + k_local]
        orig_shape = x_slice.shape
        return x_slice.reshape(-1, k_local).contiguous(), orig_shape

    def _run_up_proj_shard_fp32_from_2d(
        self,
        x_2d: torch.Tensor,
        orig_shape: torch.Size | tuple[int, ...],
        *,
        x_col_offset: int = 0,
        out_add: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute this TP rank's exact FP32 `routed_expert_up_proj` partial
        from a pre-sliced contiguous 2D `[M, latent_size // TP]` tensor (or a
        strided `[M, latent_size]` view with `x_col_offset` when
        `VLLM_MISTRAL5_UP_PROJ_STRIDED_X=1`)."""
        k_local = self._up_proj_k_local
        m = x_2d.shape[0]
        if m == 0:
            if out_add is not None:
                return out_add
            return x_2d.new_empty(
                (*orig_shape[:-1], self.hidden_size), dtype=torch.float32
            )
        is_strided = (x_2d.shape[1] != k_local) or (not x_2d.is_contiguous())
        if self._up_proj_shard_fp8_values is not None:
            assert self._up_proj_shard_fp8_scales is not None
            from vllm.models.mistral.mistral_large5.nvidia.sm121_fp8_decode import (
                sm121_mxfp8_w8a16,
            )

            x_c = (
                x_2d[:, x_col_offset : x_col_offset + k_local].contiguous()
                if is_strided
                else x_2d
            )
            out = sm121_mxfp8_w8a16(
                x_c,
                self._up_proj_shard_fp8_values,
                self._up_proj_shard_fp8_scales,
                out_fp32=True,
            )
        else:
            w = self._up_proj_shard_weight
            assert w is not None, (
                f"{ENV_UP_PROJ_SHARD}=1: shard weight not initialized for {self._prefix}"
            )
            if (
                x_2d.is_cuda
                and x_2d.dtype == torch.bfloat16
                and w.dtype == torch.bfloat16
            ):
                if envs.VLLM_BATCH_INVARIANT:
                    x_c = (
                        x_2d[:, x_col_offset : x_col_offset + k_local].contiguous()
                        if is_strided
                        else x_2d
                    )
                    out = linear_batch_invariant(x_c, w, None).float()
                elif self._up_proj_shard_use_sm121_bf16 and 1 <= m <= 8:
                    want_fused_add = bool(
                        out_add is not None
                        and getattr(self, "_up_proj_fused_add", False)
                    )
                    if want_fused_add or is_strided:
                        from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_packed_gemv import (
                            can_use_sm121_bf16_subset_gemv,
                        )

                        subset_ok = can_use_sm121_bf16_subset_gemv(w)
                        if (
                            want_fused_add
                            and subset_ok
                            and out_add is not None
                            and out_add.is_cuda
                            and out_add.dtype == torch.float32
                            and out_add.is_contiguous()
                            and out_add.numel() == m * self.hidden_size
                        ):
                            out_add_2d = out_add.view(m, self.hidden_size)
                            torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                                x_2d,
                                w,
                                out_add_2d,
                                True,
                                0,
                                self.hidden_size,
                                self.hidden_size,
                                0,
                                True,
                                None,
                                x_col_offset,
                            )
                            return out_add
                        if is_strided and subset_ok:
                            out = torch.ops.vllm.ml5_sm121_bf16_gemv_strided(
                                x_2d, w, True, x_col_offset
                            )
                        else:
                            x_c = (
                                x_2d[
                                    :, x_col_offset : x_col_offset + k_local
                                ].contiguous()
                                if is_strided
                                else x_2d
                            )
                            out = torch.ops.vllm.ml5_sm121_bf16_gemv(x_c, w, True)
                    else:
                        out = torch.ops.vllm.ml5_sm121_bf16_gemv(x_2d, w, True)
                else:
                    x_mm = (
                        x_2d[:, x_col_offset : x_col_offset + k_local]
                        if x_2d.shape[1] != k_local
                        else x_2d
                    )
                    out = torch.mm(x_mm, w.T, out_dtype=torch.float32)
            else:
                x_c = (
                    x_2d[:, x_col_offset : x_col_offset + k_local].contiguous()
                    if is_strided
                    else x_2d
                )
                out = F.linear(x_c.float(), w.float())
        out_view = out.view(*orig_shape[:-1], self.hidden_size)
        if out_add is not None:
            return out_add.add_(out_view)
        return out_view

    def _run_up_proj_shard_fp32(
        self,
        routed_output: torch.Tensor,
        *,
        out_add: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute this TP rank's exact FP32 `routed_expert_up_proj` partial
        using the small contiguous `[hidden_size, latent_size // TP]` slice."""
        if getattr(self, "_up_proj_strided_x", False):
            x_2d, x_col_offset, orig_shape = self._prepare_up_proj_shard_input(
                routed_output, allow_strided=True
            )
            return self._run_up_proj_shard_fp32_from_2d(
                x_2d, orig_shape, x_col_offset=x_col_offset, out_add=out_add
            )
        x_2d, orig_shape = self._slice_up_proj_input(routed_output)
        if out_add is None:
            return self._run_up_proj_shard_fp32_from_2d(x_2d, orig_shape)
        return self._run_up_proj_shard_fp32_from_2d(x_2d, orig_shape, out_add=out_add)

    def _run_post_wr_ordered_up_shard(
        self,
        ffn_input: torch.Tensor | QuantizedActivation,
        routed_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Exact non-starving MoE Post-WR ordering (`VLLM_MISTRAL5_MOE_POST_WR_ORDER`)
        for the sharded `up_proj` FP32 combined-AR path (0 differing bits)."""
        assert self._hi_prio_stream is not None
        assert self._hi_fork_ev is not None
        assert self._hi_join_ev is not None
        cur = torch.cuda.current_stream()
        mode = self._post_wr_order
        can_split_ar = bool(
            routed_output.is_cuda
            and routed_output.dtype == torch.bfloat16
            and routed_output.is_contiguous()
            and not envs.VLLM_BATCH_INVARIANT
        )
        if mode in ("split_w1", "hi_prio") and not can_split_ar:
            mode = "hi_prio_oneshot"

        ffn_tokens = (
            ffn_input.orig_shape[0]
            if isinstance(ffn_input, QuantizedActivation)
            else ffn_input.shape[0]
        )
        use_strided_x = bool(getattr(self, "_up_proj_strided_x", False))
        want_fuse_add = bool(getattr(self, "_up_proj_fused_add", False))

        if mode == "split_w1":
            import vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual  # noqa: F401, E501

            # Phase 1 (single-stream on cur, 0 contention, 0 spin):
            # Uncontended doorbell -> full-48-SM shared.w1+relu2 -> ar_finish ->
            # rms_norm + contiguous slice (or strided view when UP_PROJ_STRIDED_X=1).
            split_tok = torch.ops.vllm.mistral_large5_roce_ar_bf16_start(routed_output)
            shared_act = self._run_shared_experts_w1_act(ffn_input)
            routed_output = torch.ops.vllm.mistral_large5_roce_ar_bf16_finish(
                routed_output, split_tok, shared_act
            )
            routed_output = self.routed_expert_norm(routed_output)
            fuse_add = bool(
                want_fuse_add and self._can_fuse_up_proj_add(ffn_tokens, routed_output)
            )
            if use_strided_x:
                x_2d, x_col_offset, orig_shape = self._prepare_up_proj_shard_input(
                    routed_output, allow_strided=True
                )
            else:
                x_2d, orig_shape = self._slice_up_proj_input(routed_output)
                x_col_offset = 0

            if fuse_add:
                # Single-stream full-48-SM shared.w2 -> fused up_proj add_out=True
                # (zero routed_partial alloc, zero add_ kernel, zero stream race).
                shared_partial = self._run_shared_experts_w2_fp32(shared_act)
                shared_partial = self._run_up_proj_shard_fp32_from_2d(
                    x_2d,
                    orig_shape,
                    x_col_offset=x_col_offset,
                    out_add=shared_partial,
                )
            else:
                # Phase 2: launch up_proj (g=704, ~14us) FIRST on hi_stream (prio=-1)
                # concurrent with shared.w2 (g=5632/352, ~45-48us) on cur (prio=0).
                self._hi_fork_ev.record(cur)
                self._hi_prio_stream.wait_event(self._hi_fork_ev)
                x_2d.record_stream(self._hi_prio_stream)
                with torch.cuda.stream(self._hi_prio_stream):
                    if x_col_offset == 0 and not use_strided_x:
                        routed_partial = self._run_up_proj_shard_fp32_from_2d(
                            x_2d, orig_shape
                        )
                    else:
                        routed_partial = self._run_up_proj_shard_fp32_from_2d(
                            x_2d, orig_shape, x_col_offset=x_col_offset
                        )
                self._hi_join_ev.record(self._hi_prio_stream)

                shared_partial = self._run_shared_experts_w2_fp32(shared_act)
                cur.wait_event(self._hi_join_ev)
                routed_partial.record_stream(cur)
                shared_partial.add_(routed_partial)
            if self._up_proj_shard_bf16_ar:
                return None, shared_partial.to(routed_output.dtype)
            return None, shared_partial

        assert self._shared_stream is not None
        assert self._shared_fork_ev is not None
        assert self._shared_join_ev is not None
        if mode == "hi_prio":
            import vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual  # noqa: F401, E501

            # Ring doorbell uncontended BEFORE forking shared_experts to side.
            split_tok = torch.ops.vllm.mistral_large5_roce_ar_bf16_start(routed_output)
            self._shared_fork_ev.record(cur)
            self._shared_stream.wait_event(self._shared_fork_ev)
            routed_output = torch.ops.vllm.mistral_large5_roce_ar_bf16_finish(
                routed_output, split_tok, routed_output
            )
        else:
            # hi_prio_oneshot: keep RoceOneshotLaunch on cur, fork side prio=0.
            self._shared_fork_ev.record(cur)
            self._shared_stream.wait_event(self._shared_fork_ev)
            routed_output = tensor_model_parallel_all_reduce(routed_output)

        # Always keep rms_norm + up_proj on hi_stream (priority=-1) in hi_prio /
        # hi_prio_oneshot so it preempts shared.w1/w2 (priority=0) rather than
        # serializing a latency-bound ~14 us up_proj after shared.w2 to save a
        # 1.1 us contiguous add_. Strided X (SX=1) still applies inside
        # _run_up_proj_shard_fp32.
        self._hi_fork_ev.record(cur)
        self._hi_prio_stream.wait_event(self._hi_fork_ev)
        routed_output.record_stream(self._hi_prio_stream)
        with torch.cuda.stream(self._hi_prio_stream):
            routed_normed = self.routed_expert_norm(routed_output)
            routed_partial = self._run_up_proj_shard_fp32(routed_normed)
        self._hi_join_ev.record(self._hi_prio_stream)

        if isinstance(ffn_input, QuantizedActivation):
            ffn_input.data.record_stream(self._shared_stream)
            ffn_input.scale.record_stream(self._shared_stream)
        else:
            ffn_input.record_stream(self._shared_stream)
        with torch.cuda.stream(self._shared_stream):
            shared_partial = self._run_shared_experts_fp32(ffn_input)
        self._shared_join_ev.record(self._shared_stream)

        cur.wait_event(self._hi_join_ev)
        cur.wait_event(self._shared_join_ev)
        shared_partial.record_stream(cur)
        routed_partial.record_stream(cur)
        shared_partial.add_(routed_partial)
        if self._up_proj_shard_bf16_ar:
            return None, shared_partial.to(routed_output.dtype)
        return None, shared_partial

    def _run_post_wr_ordered_unsharded(
        self,
        ffn_input: torch.Tensor | QuantizedActivation,
        routed_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact non-starving MoE Post-WR ordering (`VLLM_MISTRAL5_MOE_POST_WR_ORDER`)
        for the unsharded `routed_expert_up_proj` path (0 differing bits)."""
        assert self._hi_prio_stream is not None
        assert self._hi_fork_ev is not None
        assert self._hi_join_ev is not None
        cur = torch.cuda.current_stream()
        mode = self._post_wr_order
        can_split_ar = bool(
            routed_output.is_cuda
            and routed_output.dtype == torch.bfloat16
            and routed_output.is_contiguous()
            and not envs.VLLM_BATCH_INVARIANT
        )
        if mode in ("split_w1", "hi_prio") and not can_split_ar:
            mode = "hi_prio_oneshot"

        if mode == "split_w1":
            import vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual  # noqa: F401, E501

            split_tok = torch.ops.vllm.mistral_large5_roce_ar_bf16_start(routed_output)
            shared_act = self._run_shared_experts_w1_act(ffn_input)
            routed_output = torch.ops.vllm.mistral_large5_roce_ar_bf16_finish(
                routed_output, split_tok, shared_act
            )
            routed_normed = self.routed_expert_norm(routed_output)

            self._hi_fork_ev.record(cur)
            self._hi_prio_stream.wait_event(self._hi_fork_ev)
            routed_normed.record_stream(self._hi_prio_stream)
            with torch.cuda.stream(self._hi_prio_stream):
                routed_up, _ = self.routed_expert_up_proj(routed_normed)
            self._hi_join_ev.record(self._hi_prio_stream)

            shared_output, _ = call_row_parallel(self.shared_experts.w2, shared_act)
            cur.wait_event(self._hi_join_ev)
            routed_up.record_stream(cur)
            return routed_up, shared_output

        assert self._shared_stream is not None
        assert self._shared_fork_ev is not None
        assert self._shared_join_ev is not None
        if mode == "hi_prio":
            import vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual  # noqa: F401, E501

            split_tok = torch.ops.vllm.mistral_large5_roce_ar_bf16_start(routed_output)
            self._shared_fork_ev.record(cur)
            self._shared_stream.wait_event(self._shared_fork_ev)
            routed_output = torch.ops.vllm.mistral_large5_roce_ar_bf16_finish(
                routed_output, split_tok, routed_output
            )
        else:
            self._shared_fork_ev.record(cur)
            self._shared_stream.wait_event(self._shared_fork_ev)
            routed_output = tensor_model_parallel_all_reduce(routed_output)

        self._hi_fork_ev.record(cur)
        self._hi_prio_stream.wait_event(self._hi_fork_ev)
        routed_output.record_stream(self._hi_prio_stream)
        with torch.cuda.stream(self._hi_prio_stream):
            routed_normed = self.routed_expert_norm(routed_output)
            routed_up, _ = self.routed_expert_up_proj(routed_normed)
        self._hi_join_ev.record(self._hi_prio_stream)

        if isinstance(ffn_input, QuantizedActivation):
            ffn_input.data.record_stream(self._shared_stream)
            ffn_input.scale.record_stream(self._shared_stream)
        else:
            ffn_input.record_stream(self._shared_stream)
        with torch.cuda.stream(self._shared_stream):
            shared_output = self.shared_experts(ffn_input)
        self._shared_join_ev.record(self._shared_stream)

        cur.wait_event(self._hi_join_ev)
        cur.wait_event(self._shared_join_ev)
        routed_up.record_stream(cur)
        shared_output.record_stream(cur)
        return routed_up, shared_output

    def _run_shared_experts_w1_act(
        self, ffn_input: torch.Tensor | QuantizedActivation
    ) -> torch.Tensor:
        x, _ = self.shared_experts.w1(ffn_input)
        if x.is_cuda:
            return torch.ops.vllm.mistral_large5_clamped_relu2(
                x, self.shared_experts.clamp_scale
            )
        return clamped_relu2(x, self.shared_experts.clamp_scale)

    def _run_shared_experts_w2_fp32(self, shared_act: torch.Tensor) -> torch.Tensor:
        if self._record_w2_sparsity:
            from vllm.models.mistral.mistral_large5.nvidia.w2_sparsity_counter import (
                record_dense_or_shared_w2_sparsity,
            )

            record_dense_or_shared_w2_sparsity(
                "shared_w2", f"{self._prefix}.shared_experts.w2", shared_act
            )
        return _apply_row_parallel_fp32(self.shared_experts.w2, shared_act)

    def _run_shared_experts_w2_local(self, shared_act: torch.Tensor) -> torch.Tensor:
        """Run `shared_experts.w2` local matmul without its TP all-reduce,
        matching `RowParallelLinear.forward` bit-for-bit prior to `all_reduce`."""
        if self._record_w2_sparsity:
            from vllm.models.mistral.mistral_large5.nvidia.w2_sparsity_counter import (
                record_dense_or_shared_w2_sparsity,
            )

            record_dense_or_shared_w2_sparsity(
                "shared_w2", f"{self._prefix}.shared_experts.w2", shared_act
            )
        w2 = self.shared_experts.w2
        if w2.input_is_parallel:
            x_in = shared_act
        else:
            k_local = w2.input_size_per_partition
            start = w2.tp_rank * k_local
            x_in = shared_act[..., start : start + k_local].contiguous()
        bias_ = None if (w2.tp_rank > 0 or w2.skip_bias_add) else w2.bias
        orig_shape = x_in.shape
        x_2d = x_in.reshape(-1, orig_shape[-1])
        assert w2.quant_method is not None
        out = w2.quant_method.apply(w2, x_2d, bias=bias_)
        return out.view(*orig_shape[:-1], w2.output_size)

    def _run_shared_experts_fp32(
        self, ffn_input: torch.Tensor | QuantizedActivation
    ) -> torch.Tensor:
        shared_act = self._run_shared_experts_w1_act(ffn_input)
        return self._run_shared_experts_w2_fp32(shared_act)

    def _forward_draft_roce_overlap(
        self,
        ffn_input: torch.Tensor | QuantizedActivation,
        router_input: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Single-stream split-RoCE overlap for MTP drafter MoE (`M <= cap`).

        1. `down+gate` split AG (`ag_down_gate_start/finish`) overlapped with
           `shared_experts.w1 + clamped_relu2` (eliminates `Cat` + 2x unpack and
           hides `down+gate` AG behind ~26 us of `shared.w1`).
        2. `routed_output = self.experts(routed_input, router_logits)` (unreduced).
        3. `latent` split AR (`ar_bf16_start/finish`) overlapped with
           `shared_experts.w2` (~23 us, hides ~16-18 us latent AR).
        4. `routed_expert_norm` -> `routed_expert_up_proj` -> combine + final AR.

        Bit-exact with the serial path; zero extra weight VRAM.
        """
        import vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual  # noqa: F401, E501

        ffn_tokens = (
            ffn_input.orig_shape[0]
            if isinstance(ffn_input, QuantizedActivation)
            else ffn_input.shape[0]
        )
        if self._up_proj_shard and not self._up_proj_shard_ready:
            self.process_weights_after_loading()
        use_up_shard = bool(
            self._up_proj_shard
            and 0 < ffn_tokens <= self._up_proj_shard_active_max_tokens
        )
        use_dg_split = bool(
            self._shard_down_gate
            and 0 < router_input.shape[0] <= min(8, self._down_gate_active_max_tokens)
            and router_input.is_cuda
            and router_input.dtype == torch.bfloat16
        )

        shared_act: torch.Tensor | None = None
        if use_dg_split:
            down_slice, gate_slice = self.compute_local_down_gate(
                router_input, down_proj_input
            )
            dg_tok = torch.ops.vllm.mistral_large5_roce_ag_down_gate_start(
                down_slice, gate_slice
            )
            shared_act = self._run_shared_experts_w1_act(ffn_input)
            routed_input, router_logits = (
                torch.ops.vllm.mistral_large5_roce_ag_down_gate_finish(
                    down_slice,
                    gate_slice,
                    self._down_gate_tp_size,
                    dg_tok,
                    shared_act,
                )
            )
        else:
            router_logits, _ = self.gate(router_input)
            routed_input, _ = self.routed_expert_down_proj(down_proj_input)

        routed_output = self.experts(routed_input, router_logits)

        can_split_lat = bool(
            routed_output.is_cuda
            and routed_output.dtype == torch.bfloat16
            and routed_output.is_contiguous()
        )
        if use_up_shard:
            if can_split_lat:
                lat_tok = torch.ops.vllm.mistral_large5_roce_ar_bf16_start(
                    routed_output
                )
                if shared_act is None:
                    shared_partial = self._run_shared_experts_fp32(ffn_input)
                else:
                    shared_partial = self._run_shared_experts_w2_fp32(shared_act)
                routed_output = torch.ops.vllm.mistral_large5_roce_ar_bf16_finish(
                    routed_output, lat_tok, shared_partial
                )
            else:
                routed_output = tensor_model_parallel_all_reduce(routed_output)
                if shared_act is None:
                    shared_partial = self._run_shared_experts_fp32(ffn_input)
                else:
                    shared_partial = self._run_shared_experts_w2_fp32(shared_act)
            routed_output = self.routed_expert_norm(routed_output)
            if getattr(self, "_up_proj_fused_add", False) and self._can_fuse_up_proj_add(
                ffn_tokens, routed_output
            ):
                combined_partial = self._run_up_proj_shard_fp32(
                    routed_output, out_add=shared_partial
                )
            else:
                routed_partial = self._run_up_proj_shard_fp32(routed_output)
                combined_partial = shared_partial.add_(routed_partial)
            if self._up_proj_shard_bf16_ar:
                combined_partial = combined_partial.to(routed_output.dtype)
            if self._reduce_combined:
                combined = tensor_model_parallel_all_reduce(combined_partial)
                if not self._uses_wide_residual and combined.dtype != routed_output.dtype:
                    combined = combined.to(routed_output.dtype)
                return combined, None
            return None, combined_partial

        w2 = self.shared_experts.w2
        if can_split_lat:
            lat_tok = torch.ops.vllm.mistral_large5_roce_ar_bf16_start(routed_output)
            if shared_act is None:
                shared_act = self._run_shared_experts_w1_act(ffn_input)
            shared_local = self._run_shared_experts_w2_local(shared_act)
            routed_output = torch.ops.vllm.mistral_large5_roce_ar_bf16_finish(
                routed_output, lat_tok, shared_local
            )
        else:
            routed_output = tensor_model_parallel_all_reduce(routed_output)
            if shared_act is None:
                shared_act = self._run_shared_experts_w1_act(ffn_input)
            shared_local = self._run_shared_experts_w2_local(shared_act)
        if w2.reduce_results and w2.tp_size > 1:
            shared_output = tensor_model_parallel_all_reduce(shared_local)
        else:
            shared_output = shared_local
        routed_output = self.routed_expert_norm(routed_output)
        routed_output, _ = self.routed_expert_up_proj(routed_output)
        return routed_output, shared_output

    def _compute_routed_output(
        self,
        router_input: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
        *,
        gather_routed: Callable[[torch.Tensor], torch.Tensor] | None = None,
        precomputed_routed: tuple[torch.Tensor, torch.Tensor] | None = None,
        precomputed_routed_output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._shard_down_gate and not self._down_gate_ready:
            self.process_weights_after_loading()
        if precomputed_routed_output is not None:
            return precomputed_routed_output
        if precomputed_routed is not None:
            routed_input, router_logits = precomputed_routed
        elif (
            self._shard_down_gate
            and not self._uses_wide_residual
            and gather_routed is None
            and 0 < router_input.shape[0] <= min(8, self._down_gate_active_max_tokens)
        ):
            from vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual import (
                gather_down_gate_packed,
            )

            down_slice, gate_slice = self.compute_local_down_gate(
                router_input, down_proj_input
            )
            routed_input, router_logits = gather_down_gate_packed(
                down_slice, gate_slice, self._down_gate_tp_size
            )
        elif gather_routed is not None:
            router_logits = local_router_logits(self.gate, router_input)
            routed_input, _ = self.routed_expert_down_proj(down_proj_input)
            routed_input = gather_routed(routed_input)
        else:
            router_logits, _ = self.gate(router_input)
            routed_input, _ = self.routed_expert_down_proj(down_proj_input)
        return self.experts(routed_input, router_logits)

    def can_split_ffn_own_slice(
        self,
        ffn_tokens: int,
        ffn_input: torch.Tensor | QuantizedActivation,
    ) -> bool:
        """Whether this MoE layer can split `shared_experts.w2` and sharded
        `routed_expert_up_proj` into peer-(TP-1)/TP before two-shot Phase 1 and
        own-1/TP while Phase 1 is in flight (exact 0-bit diff, M<=8 BF16)."""
        if self._up_proj_shard and not self._up_proj_shard_ready:
            self.process_weights_after_loading()
        if (
            not self._up_proj_shard
            or self._up_proj_shard_bf16_ar
            or self._up_proj_shard_fp8_values is not None
            or not self._up_proj_shard_use_sm121_bf16
            or self._up_proj_shard_weight is None
            or envs.VLLM_BATCH_INVARIANT
            or not (1 <= ffn_tokens <= min(8, self._up_proj_shard_active_max_tokens))
            or self._up_proj_tp_size not in (4, 8)
            or self.hidden_size % self._up_proj_tp_size != 0
            or ((self.hidden_size // self._up_proj_tp_size) & 15) != 0
            or isinstance(ffn_input, QuantizedActivation)
            or not ffn_input.is_cuda
            or ffn_input.dtype != torch.bfloat16
        ):
            return False
        sh_w2 = self.shared_experts.w2
        if (
            not isinstance(sh_w2, RowParallelLinear)
            or not sh_w2.input_is_parallel
            or not isinstance(sh_w2.quant_method, UnquantizedLinearMethod)
            or not getattr(sh_w2.quant_method, "_use_sm121_bf16_decode", False)
            or (int(sh_w2.weight.shape[1]) & (_UP_PROJ_SHARD_K_ALIGN - 1)) != 0
        ):
            return False
        from vllm.models.mistral.mistral_large5.nvidia._roce_wide_residual_ops import (
            is_rocenante_wide_two_shot_enabled,
            rocenante_wide_two_shot_min_bytes,
        )

        if (
            is_rocenante_wide_two_shot_enabled()
            and ffn_tokens * self.hidden_size * 4 < rocenante_wide_two_shot_min_bytes()
        ):
            # Below two-shot crossover (e.g. M=1 FP32 = 22.5 KiB < 45 KiB),
            # keep fast one-shot instead of forcing two RDMA hops.
            return False
        from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_packed_gemv import (
            can_use_sm121_bf16_subset_gemv,
        )

        return can_use_sm121_bf16_subset_gemv(
            sh_w2.weight
        ) and can_use_sm121_bf16_subset_gemv(self._up_proj_shard_weight)

    def forward_ffn_peer_7_8(
        self,
        ffn_input: torch.Tensor,
        router_input: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
        *,
        precomputed_routed: tuple[torch.Tensor, torch.Tensor] | None = None,
        precomputed_routed_output: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, _MoEOwnSliceState]:
        """Compute MoE experts + latent AR + peer (TP-1)/TP columns of
        `shared_experts.w2` and sharded `routed_expert_up_proj`, leaving own
        1/TP columns `[rank*slice, (rank+1)*slice)` to run during Phase 1."""
        routed_output = self._compute_routed_output(
            router_input,
            down_proj_input,
            precomputed_routed=precomputed_routed,
            precomputed_routed_output=precomputed_routed_output,
        )
        ffn_tokens = int(ffn_input.shape[0])
        tp_rank = self._up_proj_tp_rank
        tp_size = self._up_proj_tp_size
        slice_cols = self.hidden_size // tp_size
        own_start = tp_rank * slice_cols
        own_end = own_start + slice_cols
        peer_cols = self.hidden_size - slice_cols
        w_shared = self.shared_experts.w2.weight
        w_up = self._up_proj_shard_weight
        assert w_up is not None
        fuse_add = self._up_proj_fused_add

        def _maybe_record_shared_w2_sparsity(x_act: torch.Tensor) -> None:
            if self._record_w2_sparsity:
                from vllm.models.mistral.mistral_large5.nvidia.w2_sparsity_counter import (
                    record_dense_or_shared_w2_sparsity,
                )

                record_dense_or_shared_w2_sparsity(
                    "shared_w2", f"{self._prefix}.shared_experts.w2", x_act
                )

        routed_p: torch.Tensor | None = None
        if self._overlap_shared_with_ar and ffn_tokens <= self._shared_overlap_max_tokens:
            if self._post_wr_order is not None:
                assert self._hi_prio_stream is not None
                assert self._hi_fork_ev is not None
                assert self._hi_join_ev is not None
                cur = torch.cuda.current_stream()
                post_wr_mode = self._post_wr_order
                can_split_ar = bool(
                    routed_output.is_cuda
                    and routed_output.dtype == torch.bfloat16
                    and routed_output.is_contiguous()
                )
                if post_wr_mode in ("split_w1", "hi_prio") and not can_split_ar:
                    post_wr_mode = "hi_prio_oneshot"

                if post_wr_mode == "split_w1":
                    import vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual  # noqa: F401, E501

                    # Phase 1 (single-stream on cur, 0 contention, 0 spin):
                    # Uncontended latent AR doorbell -> full-48-SM shared.w1+relu2
                    # -> ar_finish (releases split lock before P1 start) ->
                    # rms_norm + up_proj input prep.
                    split_tok = torch.ops.vllm.mistral_large5_roce_ar_bf16_start(
                        routed_output
                    )
                    x_shared = self._run_shared_experts_w1_act(ffn_input)
                    _maybe_record_shared_w2_sparsity(x_shared)
                    routed_output = torch.ops.vllm.mistral_large5_roce_ar_bf16_finish(
                        routed_output, split_tok, x_shared
                    )
                    routed_output = self.routed_expert_norm(routed_output)
                    up_x_2d, up_col_off, _ = self._prepare_up_proj_shard_input(
                        routed_output, allow_strided=self._up_proj_strided_x
                    )
                    shared_p = torch.empty(
                        (ffn_tokens, self.hidden_size),
                        dtype=torch.float32,
                        device=x_shared.device,
                    )
                    if fuse_add:
                        # Single-stream full-48-SM PEER 7/8 shared.w2 -> fused
                        # PEER 7/8 up_proj add_out=True (zero routed_p alloc,
                        # zero add_ kernel, zero stream race).
                        torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                            x_shared,
                            w_shared,
                            shared_p,
                            True,
                            0,
                            peer_cols,
                            own_start,
                            slice_cols,
                            False,
                            None,
                            0,
                        )
                        torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                            up_x_2d,
                            w_up,
                            shared_p,
                            True,
                            0,
                            peer_cols,
                            own_start,
                            slice_cols,
                            True,
                            None,
                            up_col_off,
                        )
                    else:
                        # Phase 2: launch PEER 7/8 up_proj FIRST on hi_stream
                        # (priority=-1) concurrent with PEER 7/8 shared.w2 on cur.
                        self._hi_fork_ev.record(cur)
                        self._hi_prio_stream.wait_event(self._hi_fork_ev)
                        up_x_2d.record_stream(self._hi_prio_stream)
                        with torch.cuda.stream(self._hi_prio_stream):
                            routed_p = torch.empty(
                                (ffn_tokens, self.hidden_size),
                                dtype=torch.float32,
                                device=up_x_2d.device,
                            )
                            torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                                up_x_2d,
                                w_up,
                                routed_p,
                                True,
                                0,
                                peer_cols,
                                own_start,
                                slice_cols,
                                False,
                                None,
                                up_col_off,
                            )
                        self._hi_join_ev.record(self._hi_prio_stream)
                        torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                            x_shared,
                            w_shared,
                            shared_p,
                            True,
                            0,
                            peer_cols,
                            own_start,
                            slice_cols,
                            False,
                            None,
                            0,
                        )
                        cur.wait_event(self._hi_join_ev)
                        routed_p.record_stream(cur)
                        _add_peer_cols_(shared_p, routed_p, own_start, own_end)
                else:
                    assert self._shared_stream is not None
                    assert self._shared_fork_ev is not None
                    assert self._shared_join_ev is not None
                    if post_wr_mode == "hi_prio":
                        import vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual  # noqa: F401, E501

                        # Ring latent AR doorbell uncontended BEFORE forking
                        # shared_experts (PEER 7/8) to side stream.
                        split_tok = torch.ops.vllm.mistral_large5_roce_ar_bf16_start(
                            routed_output
                        )
                        self._shared_fork_ev.record(cur)
                        self._shared_stream.wait_event(self._shared_fork_ev)
                        routed_output = (
                            torch.ops.vllm.mistral_large5_roce_ar_bf16_finish(
                                routed_output, split_tok, routed_output
                            )
                        )
                    else:
                        # hi_prio_oneshot: blocking AR on cur, fork side prio=0.
                        self._shared_fork_ev.record(cur)
                        self._shared_stream.wait_event(self._shared_fork_ev)
                        routed_output = tensor_model_parallel_all_reduce(routed_output)

                    # Always keep rms_norm + PEER 7/8 up_proj on hi_stream
                    # (priority=-1) so it overlaps/preempts shared.w1/w2
                    # (priority=0) instead of serializing a latency-bound
                    # ~13 us up_proj after shared.w2 to save a 1.1 us add_.
                    # `finish_ffn_own_1_8` still honors `fuse_add=True` on the
                    # serial own-1/8 pass during Phase 1 RDMA.
                    self._hi_fork_ev.record(cur)
                    self._hi_prio_stream.wait_event(self._hi_fork_ev)
                    routed_output.record_stream(self._hi_prio_stream)
                    with torch.cuda.stream(self._hi_prio_stream):
                        routed_normed = self.routed_expert_norm(routed_output)
                        up_x_2d, up_col_off, _ = self._prepare_up_proj_shard_input(
                            routed_normed, allow_strided=self._up_proj_strided_x
                        )
                        routed_p = torch.empty(
                            (ffn_tokens, self.hidden_size),
                            dtype=torch.float32,
                            device=up_x_2d.device,
                        )
                        torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                            up_x_2d,
                            w_up,
                            routed_p,
                            True,
                            0,
                            peer_cols,
                            own_start,
                            slice_cols,
                            False,
                            None,
                            up_col_off,
                        )
                    self._hi_join_ev.record(self._hi_prio_stream)

                    ffn_input.record_stream(self._shared_stream)
                    with torch.cuda.stream(self._shared_stream):
                        x_shared = self._run_shared_experts_w1_act(ffn_input)
                        _maybe_record_shared_w2_sparsity(x_shared)
                        shared_p = torch.empty(
                            (ffn_tokens, self.hidden_size),
                            dtype=torch.float32,
                            device=x_shared.device,
                        )
                        torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                            x_shared,
                            w_shared,
                            shared_p,
                            True,
                            0,
                            peer_cols,
                            own_start,
                            slice_cols,
                            False,
                            None,
                            0,
                        )
                    self._shared_join_ev.record(self._shared_stream)

                    cur.wait_event(self._hi_join_ev)
                    cur.wait_event(self._shared_join_ev)
                    up_x_2d.record_stream(cur)
                    shared_p.record_stream(cur)
                    x_shared.record_stream(cur)
                    routed_p.record_stream(cur)
                    _add_peer_cols_(shared_p, routed_p, own_start, own_end)
            elif (
                self._roce_split_overlap
                and routed_output.dtype == torch.bfloat16
                and routed_output.is_contiguous()
            ):
                import vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual  # noqa: F401, E501

                split_tok = torch.ops.vllm.mistral_large5_roce_ar_bf16_start(
                    routed_output
                )
                x_shared = self._run_shared_experts_w1_act(ffn_input)
                _maybe_record_shared_w2_sparsity(x_shared)
                shared_p = torch.empty(
                    (ffn_tokens, self.hidden_size),
                    dtype=torch.float32,
                    device=x_shared.device,
                )
                torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                    x_shared,
                    w_shared,
                    shared_p,
                    True,
                    0,
                    peer_cols,
                    own_start,
                    slice_cols,
                    False,
                    None,
                    0,
                )
                routed_output = torch.ops.vllm.mistral_large5_roce_ar_bf16_finish(
                    routed_output, split_tok, shared_p
                )
                routed_output = self.routed_expert_norm(routed_output)
                up_x_2d, up_col_off, _ = self._prepare_up_proj_shard_input(
                    routed_output, allow_strided=self._up_proj_strided_x
                )
                if fuse_add:
                    torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                        up_x_2d,
                        w_up,
                        shared_p,
                        True,
                        0,
                        peer_cols,
                        own_start,
                        slice_cols,
                        True,
                        None,
                        up_col_off,
                    )
                else:
                    routed_p = torch.empty(
                        (ffn_tokens, self.hidden_size),
                        dtype=torch.float32,
                        device=x_shared.device,
                    )
                    torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                        up_x_2d,
                        w_up,
                        routed_p,
                        True,
                        0,
                        peer_cols,
                        own_start,
                        slice_cols,
                        False,
                        None,
                        up_col_off,
                    )
                    _add_peer_cols_(shared_p, routed_p, own_start, own_end)
            else:
                assert self._shared_stream is not None
                assert self._shared_fork_ev is not None
                assert self._shared_join_ev is not None
                cur = torch.cuda.current_stream()
                self._shared_fork_ev.record(cur)
                self._shared_stream.wait_event(self._shared_fork_ev)
                routed_output = tensor_model_parallel_all_reduce(routed_output)
                routed_output = self.routed_expert_norm(routed_output)
                ffn_input.record_stream(self._shared_stream)
                with torch.cuda.stream(self._shared_stream):
                    x_shared = self._run_shared_experts_w1_act(ffn_input)
                    _maybe_record_shared_w2_sparsity(x_shared)
                    shared_p = torch.empty(
                        (ffn_tokens, self.hidden_size),
                        dtype=torch.float32,
                        device=x_shared.device,
                    )
                    torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                        x_shared,
                        w_shared,
                        shared_p,
                        True,
                        0,
                        peer_cols,
                        own_start,
                        slice_cols,
                        False,
                        None,
                        0,
                    )
                self._shared_join_ev.record(self._shared_stream)
                up_x_2d, up_col_off, _ = self._prepare_up_proj_shard_input(
                    routed_output, allow_strided=self._up_proj_strided_x
                )
                if self._overlap_up_proj_with_shared and not fuse_add:
                    routed_p = torch.empty(
                        (ffn_tokens, self.hidden_size),
                        dtype=torch.float32,
                        device=routed_output.device,
                    )
                    torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                        up_x_2d,
                        w_up,
                        routed_p,
                        True,
                        0,
                        peer_cols,
                        own_start,
                        slice_cols,
                        False,
                        None,
                        up_col_off,
                    )
                    cur.wait_event(self._shared_join_ev)
                    shared_p.record_stream(cur)
                    x_shared.record_stream(cur)
                    _add_peer_cols_(shared_p, routed_p, own_start, own_end)
                else:
                    cur.wait_event(self._shared_join_ev)
                    shared_p.record_stream(cur)
                    x_shared.record_stream(cur)
                    if fuse_add:
                        torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                            up_x_2d,
                            w_up,
                            shared_p,
                            True,
                            0,
                            peer_cols,
                            own_start,
                            slice_cols,
                            True,
                            None,
                            up_col_off,
                        )
                    else:
                        routed_p = torch.empty(
                            (ffn_tokens, self.hidden_size),
                            dtype=torch.float32,
                            device=x_shared.device,
                        )
                        torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                            up_x_2d,
                            w_up,
                            routed_p,
                            True,
                            0,
                            peer_cols,
                            own_start,
                            slice_cols,
                            False,
                            None,
                            up_col_off,
                        )
                        _add_peer_cols_(shared_p, routed_p, own_start, own_end)
        else:
            if self._overlap_shared_with_ar:
                routed_output = tensor_model_parallel_all_reduce(routed_output)
            routed_output = self.routed_expert_norm(routed_output)
            x_shared = self._run_shared_experts_w1_act(ffn_input)
            _maybe_record_shared_w2_sparsity(x_shared)
            shared_p = torch.empty(
                (ffn_tokens, self.hidden_size),
                dtype=torch.float32,
                device=x_shared.device,
            )
            torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                x_shared,
                w_shared,
                shared_p,
                True,
                0,
                peer_cols,
                own_start,
                slice_cols,
                False,
                None,
                0,
            )
            up_x_2d, up_col_off, _ = self._prepare_up_proj_shard_input(
                routed_output, allow_strided=self._up_proj_strided_x
            )
            if fuse_add:
                torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                    up_x_2d,
                    w_up,
                    shared_p,
                    True,
                    0,
                    peer_cols,
                    own_start,
                    slice_cols,
                    True,
                    None,
                    up_col_off,
                )
            else:
                routed_p = torch.empty(
                    (ffn_tokens, self.hidden_size),
                    dtype=torch.float32,
                    device=x_shared.device,
                )
                torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                    up_x_2d,
                    w_up,
                    routed_p,
                    True,
                    0,
                    peer_cols,
                    own_start,
                    slice_cols,
                    False,
                    None,
                    up_col_off,
                )
                _add_peer_cols_(shared_p, routed_p, own_start, own_end)

        state = _MoEOwnSliceState(
            shared_partial=shared_p,
            routed_partial=routed_p,
            x_shared=x_shared,
            up_x_2d=up_x_2d,
            up_x_col_offset=up_col_off,
            own_start=own_start,
            slice_cols=slice_cols,
            fuse_add=fuse_add,
        )
        return shared_p, state

    def finish_ffn_own_1_8(
        self,
        state: _MoEOwnSliceState,
        p1_tok: torch.Tensor,
    ) -> torch.Tensor:
        """Compute own 1/TP columns `[own_start, own_start + slice_cols)` of
        `shared_experts.w2` and sharded `routed_expert_up_proj` while two-shot
        Phase 1 RDMA is in flight."""
        w_shared = self.shared_experts.w2.weight
        w_up = self._up_proj_shard_weight
        assert w_up is not None
        own_start = state.own_start
        slice_cols = state.slice_cols
        own_end = own_start + slice_cols
        torch.ops.vllm.ml5_sm121_bf16_gemv_into(
            state.x_shared,
            w_shared,
            state.shared_partial,
            True,
            own_start,
            slice_cols,
            self.hidden_size,
            0,
            False,
            p1_tok,
            0,
        )
        if state.fuse_add:
            torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                state.up_x_2d,
                w_up,
                state.shared_partial,
                True,
                own_start,
                slice_cols,
                self.hidden_size,
                0,
                True,
                p1_tok,
                state.up_x_col_offset,
            )
        else:
            assert state.routed_partial is not None
            torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                state.up_x_2d,
                w_up,
                state.routed_partial,
                True,
                own_start,
                slice_cols,
                self.hidden_size,
                0,
                False,
                p1_tok,
                state.up_x_col_offset,
            )
            state.shared_partial[:, own_start:own_end].add_(
                state.routed_partial[:, own_start:own_end]
            )
        return state.shared_partial

    def routed_prologue(
        self,
        shortcut: torch.Tensor,
        quantized: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(routed_input, router_logits)` from the normed shortcut."""
        router_logits, _ = self.gate(shortcut)
        down_in: torch.Tensor | QuantizedActivation
        if quantized is not None:
            data, scale = quantized
            down_in = QuantizedActivation(
                data=data,
                scale=scale,
                orig_dtype=shortcut.dtype,
                orig_shape=shortcut.shape,
                quant_key=kMxfp8Dynamic,
            )
        else:
            down_in = shortcut
        routed_input, _ = self.routed_expert_down_proj(down_in)
        return routed_input, router_logits

    def sp_routed_prologue(
        self,
        local_shortcut: torch.Tensor,
        gather: Callable[[torch.Tensor], torch.Tensor],
        local_moe: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(routed_input, router_logits)` on an SP-residual step."""
        if local_moe:
            router_logits = local_router_logits(self.gate, local_shortcut)
            routed_input, _ = self.routed_expert_down_proj(local_shortcut)
            return gather(routed_input), router_logits
        shortcut = gather(local_shortcut)
        router_logits, _ = self.gate(shortcut)
        routed_input, _ = self.routed_expert_down_proj(shortcut)
        return routed_input, router_logits

    def routed_epilogue(
        self, routed_output: torch.Tensor, reduced: bool
    ) -> torch.Tensor:
        """All-reduce if needed, apply latent norm, and project back to hidden_size."""
        assert not self._up_proj_shard, (
            f"{ENV_UP_PROJ_SHARD}=1 cannot be used with routed_epilogue"
        )
        if not reduced:
            routed_output = tensor_model_parallel_all_reduce(routed_output)
        routed_output = self.routed_expert_norm(routed_output)
        routed_output, _ = self.routed_expert_up_proj(routed_output)
        return routed_output

    def forward(
        self,
        ffn_input: torch.Tensor | QuantizedActivation,
        router_input: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
        *,
        scatter: Callable[[torch.Tensor], torch.Tensor] | None = None,
        gather_routed: Callable[[torch.Tensor], torch.Tensor] | None = None,
        precomputed_routed: tuple[torch.Tensor, torch.Tensor] | None = None,
        precomputed_routed_output: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self._shard_down_gate and not self._down_gate_ready:
            self.process_weights_after_loading()
        ffn_tokens = (
            ffn_input.orig_shape[0]
            if isinstance(ffn_input, QuantizedActivation)
            else ffn_input.shape[0]
        )
        if (
            self._draft_roce_overlap
            and not envs.VLLM_BATCH_INVARIANT
            and scatter is None
            and gather_routed is None
            and precomputed_routed is None
            and precomputed_routed_output is None
            and 0 < ffn_tokens <= self._draft_roce_overlap_max_tokens
        ):
            return self._forward_draft_roce_overlap(
                ffn_input, router_input, down_proj_input
            )
        if precomputed_routed_output is not None:
            routed_output = precomputed_routed_output
        else:
            if precomputed_routed is not None:
                routed_input, router_logits = precomputed_routed
            elif (
                self._shard_down_gate
                and not self._uses_wide_residual
                and gather_routed is None
                and 0 < router_input.shape[0] <= min(8, self._down_gate_active_max_tokens)
            ):
                # MTP draft steps (M<=8): sharded zero-copy views + 1 packed RoCE
                # all-gather (~12 + 13 us vs ~97 us replicated BF16). MTP prefill
                # (M>8) and target layers without fused mixer AR stay on Today's
                # full replicated path with zero extra collectives.
                from vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual import (
                    gather_down_gate_packed,
                )

                down_slice, gate_slice = self.compute_local_down_gate(
                    router_input, down_proj_input
                )
                routed_input, router_logits = gather_down_gate_packed(
                    down_slice, gate_slice, self._down_gate_tp_size
                )
            elif gather_routed is not None:
                router_logits = local_router_logits(self.gate, router_input)
                routed_input, _ = self.routed_expert_down_proj(down_proj_input)
                routed_input = gather_routed(routed_input)
            else:
                router_logits, _ = self.gate(router_input)
                routed_input, _ = self.routed_expert_down_proj(down_proj_input)
            routed_output = self.experts(routed_input, router_logits)
            if self._draft_roce_overlap and not self._overlap_shared_with_ar:
                routed_output = tensor_model_parallel_all_reduce(routed_output)
        if self._up_proj_shard and not self._up_proj_shard_ready:
            self.process_weights_after_loading()
        if (
            self._up_proj_shard
            and scatter is None
            and 0 < ffn_tokens <= self._up_proj_shard_active_max_tokens
        ):
            if self._overlap_shared_with_ar:
                if 0 < ffn_tokens <= self._shared_overlap_max_tokens:
                    if (
                        self._post_wr_order is not None
                        and not envs.VLLM_BATCH_INVARIANT
                    ):
                        return self._run_post_wr_ordered_up_shard(
                            ffn_input, routed_output
                        )
                    if (
                        self._roce_split_overlap
                        and routed_output.dtype == torch.bfloat16
                        and routed_output.is_contiguous()
                    ):
                        # Single-stream DECODE split-phase overlap: ring RoCE
                        # doorbell (~2us), run shared_experts at full 48 SMs
                        # (~70-85us), finish already-arrived latent AR (~2us).
                        import vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual  # noqa: F401, E501

                        split_tok = torch.ops.vllm.mistral_large5_roce_ar_bf16_start(
                            routed_output
                        )
                        shared_partial = self._run_shared_experts_fp32(ffn_input)
                        routed_output = (
                            torch.ops.vllm.mistral_large5_roce_ar_bf16_finish(
                                routed_output, split_tok, shared_partial
                            )
                        )
                        routed_output = self.routed_expert_norm(routed_output)
                        if getattr(
                            self, "_up_proj_fused_add", False
                        ) and self._can_fuse_up_proj_add(ffn_tokens, routed_output):
                            shared_partial = self._run_up_proj_shard_fp32(
                                routed_output, out_add=shared_partial
                            )
                        else:
                            routed_partial = self._run_up_proj_shard_fp32(routed_output)
                            shared_partial.add_(routed_partial)
                        if self._up_proj_shard_bf16_ar:
                            return None, shared_partial.to(routed_output.dtype)
                        return None, shared_partial
                    assert self._shared_stream is not None
                    assert self._shared_fork_ev is not None
                    assert self._shared_join_ev is not None
                    cur = torch.cuda.current_stream()
                    self._shared_fork_ev.record(cur)
                    self._shared_stream.wait_event(self._shared_fork_ev)
                    # Enqueue 1-CTA latent RoCE AR + RMSNorm FIRST on cur.
                    routed_output = tensor_model_parallel_all_reduce(routed_output)
                    routed_output = self.routed_expert_norm(routed_output)
                    if isinstance(ffn_input, QuantizedActivation):
                        ffn_input.data.record_stream(self._shared_stream)
                        ffn_input.scale.record_stream(self._shared_stream)
                    else:
                        ffn_input.record_stream(self._shared_stream)
                    with torch.cuda.stream(self._shared_stream):
                        shared_partial = self._run_shared_experts_fp32(ffn_input)
                    self._shared_join_ev.record(self._shared_stream)
                    fuse_add = bool(
                        getattr(self, "_up_proj_fused_add", False)
                        and self._can_fuse_up_proj_add(ffn_tokens, routed_output)
                    )
                    if self._overlap_up_proj_with_shared and not fuse_add:
                        routed_partial = self._run_up_proj_shard_fp32(routed_output)
                        cur.wait_event(self._shared_join_ev)
                        shared_partial.record_stream(cur)
                        shared_partial.add_(routed_partial)
                    else:
                        cur.wait_event(self._shared_join_ev)
                        shared_partial.record_stream(cur)
                        if fuse_add:
                            shared_partial = self._run_up_proj_shard_fp32(
                                routed_output, out_add=shared_partial
                            )
                        else:
                            routed_partial = self._run_up_proj_shard_fp32(routed_output)
                            shared_partial.add_(routed_partial)
                    if self._up_proj_shard_bf16_ar:
                        return None, shared_partial.to(routed_output.dtype)
                    return None, shared_partial
                routed_output = tensor_model_parallel_all_reduce(routed_output)
            routed_output = self.routed_expert_norm(routed_output)
            if getattr(self, "_up_proj_fused_add", False) and self._can_fuse_up_proj_add(
                ffn_tokens, routed_output
            ):
                shared_partial = self._run_shared_experts_fp32(ffn_input)
                combined_partial = self._run_up_proj_shard_fp32(
                    routed_output, out_add=shared_partial
                )
            else:
                routed_partial = self._run_up_proj_shard_fp32(routed_output)
                shared_partial = self._run_shared_experts_fp32(ffn_input)
                combined_partial = shared_partial.add_(routed_partial)
            if self._up_proj_shard_bf16_ar:
                combined_partial = combined_partial.to(routed_output.dtype)
            if self._reduce_combined:
                combined = tensor_model_parallel_all_reduce(combined_partial)
                if not self._uses_wide_residual and combined.dtype != routed_output.dtype:
                    combined = combined.to(routed_output.dtype)
                return combined, None
            return None, combined_partial
        if self._overlap_shared_with_ar:
            if scatter is None and 0 < ffn_tokens <= self._shared_overlap_max_tokens:
                if (
                    self._post_wr_order is not None
                    and not envs.VLLM_BATCH_INVARIANT
                ):
                    return self._run_post_wr_ordered_unsharded(
                        ffn_input, routed_output
                    )
                if (
                    self._roce_split_overlap
                    and routed_output.dtype == torch.bfloat16
                    and routed_output.is_contiguous()
                ):
                    import vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual  # noqa: F401, E501

                    split_tok = torch.ops.vllm.mistral_large5_roce_ar_bf16_start(
                        routed_output
                    )
                    shared_output = self.shared_experts(ffn_input)
                    routed_output = torch.ops.vllm.mistral_large5_roce_ar_bf16_finish(
                        routed_output, split_tok, shared_output
                    )
                    routed_output = self.routed_expert_norm(routed_output)
                    routed_output, _ = self.routed_expert_up_proj(routed_output)
                    return routed_output, shared_output
                assert self._shared_stream is not None
                assert self._shared_fork_ev is not None
                assert self._shared_join_ev is not None
                cur = torch.cuda.current_stream()
                self._shared_fork_ev.record(cur)
                self._shared_stream.wait_event(self._shared_fork_ev)
                # Enqueue the 1-CTA latent RoCE all-reduce + 5-CTA RMSNorm FIRST
                # on cur so it claims 1 SM immediately (no 90us starvation behind
                # shared_experts' 1792 CTAs and no inter-rank arrival skew).
                routed_output = tensor_model_parallel_all_reduce(routed_output)
                routed_output = self.routed_expert_norm(routed_output)
                if isinstance(ffn_input, QuantizedActivation):
                    ffn_input.data.record_stream(self._shared_stream)
                    ffn_input.scale.record_stream(self._shared_stream)
                else:
                    ffn_input.record_stream(self._shared_stream)
                with torch.cuda.stream(self._shared_stream):
                    shared_output = self.shared_experts(ffn_input)
                self._shared_join_ev.record(self._shared_stream)
                if self._overlap_up_proj_with_shared:
                    routed_output, _ = self.routed_expert_up_proj(routed_output)
                    cur.wait_event(self._shared_join_ev)
                    shared_output.record_stream(cur)
                else:
                    cur.wait_event(self._shared_join_ev)
                    shared_output.record_stream(cur)
                    routed_output, _ = self.routed_expert_up_proj(routed_output)
                return routed_output, shared_output
            routed_output = tensor_model_parallel_all_reduce(routed_output)
        if scatter is not None:
            routed_output = scatter(routed_output)
        routed_output = self.routed_expert_norm(routed_output)
        routed_output, _ = self.routed_expert_up_proj(routed_output)
        shared_output = self.shared_experts(ffn_input)
        return routed_output, shared_output
