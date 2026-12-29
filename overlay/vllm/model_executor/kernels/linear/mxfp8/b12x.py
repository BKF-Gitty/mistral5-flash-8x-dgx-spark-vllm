# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import re

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    MXFP8_SCALE_DTYPE,
    MXFP8_VALUE_DTYPE,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.utils.b12x import B12xWarmupUnit, reuse_packed_weight_storage
from vllm.utils.b12x import (
    get_b12x_mxfp8_linear as _import_b12x_mxfp8,
)
from vllm.utils.torch_utils import current_stream

from .Mxfp8LinearKernel import Mxfp8LinearKernel, Mxfp8LinearLayerConfig

logger = init_logger(__name__)

_LAYER_INDEX_RE = re.compile(r"\.\d+\.")
_LOGGED_SM121_MXFP8_FALLBACKS: set[tuple[str, int, int, int, str]] = set()


def _normalize_layer_prefix(layer: torch.nn.Module) -> tuple[str, str]:
    raw = str(getattr(layer, "prefix", "") or type(layer).__name__)
    return raw, _LAYER_INDEX_RE.sub(".*.", raw)


def _sm121_fast_decode_helpers():
    from vllm.models.mistral.mistral_large5.nvidia.sm121_fp8_decode import (
        SM121_DECODE_MAX_M,
        is_sm121_fp8_decode_enabled,
        sm121_mxfp8_dispatch,
        warmup_sm121_fp8_decode,
    )

    return (
        SM121_DECODE_MAX_M,
        is_sm121_fp8_decode_enabled,
        sm121_mxfp8_dispatch,
        warmup_sm121_fp8_decode,
    )


def _apply_b12x_mxfp8_packed_linear(
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    out_fp32: bool = False,
) -> torch.Tensor:
    packed_weight = layer.b12x_mxfp8_packed_weight

    input_2d = x.reshape(-1, x.shape[-1]).contiguous()
    output_shape = [*x.shape[:-1], int(packed_weight.out_features)]

    if (
        getattr(layer, "_sm121_fast_mxfp8_decode", False)
        and input_2d.dtype == torch.bfloat16
    ):
        from vllm.models.mistral.mistral_large5.nvidia.sm121_fp8_decode import (
            sm121_mxfp8_dispatch,
        )

        output = sm121_mxfp8_dispatch(
            input_2d,
            packed_weight.weight.values,
            packed_weight.weight.scale_rows,
            packed_weight.weight.scale_mma,
            bias=bias,
            out_fp32=out_fp32,
        )
        return output.view(*output_shape)

    mxfp8 = _import_b12x_mxfp8()
    assert mxfp8 is not None
    output = mxfp8.mm(
        input_2d,
        packed_weight,
        bias=bias,
        expected_m=max(1, int(input_2d.shape[0])),
    )
    if out_fp32 and output.dtype != torch.float32:
        output = output.float()
    return output.view(*output_shape)


class B12xMxfp8LinearKernel(Mxfp8LinearKernel):
    """ModelOpt MXFP8 linear through the native b12x SM120 dense GEMM path."""

    @classmethod
    def is_supported(
        cls,
        compute_capability: int | None = None,
    ) -> tuple[bool, str | None]:
        del compute_capability
        if not current_platform.is_cuda():
            return False, "b12x MXFP8 kernels are only available on CUDA"
        if not current_platform.is_device_capability_family(120):
            return False, "b12x MXFP8 kernels require a Blackwell 12x device"
        mxfp8 = _import_b12x_mxfp8()
        if mxfp8 is None:
            return False, "The b12x backend requires flashinfer-python>=0.7.2"
        if not mxfp8.is_supported():
            return False, "b12x.gemm.mxfp8_linear is not supported"
        return True, None

    @classmethod
    def can_implement(cls, c: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        del c
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = layer.weight.data
        assert weight.dtype == MXFP8_VALUE_DTYPE, (
            f"b12x MXFP8 requires {MXFP8_VALUE_DTYPE}, got {weight.dtype}"
        )
        assert weight.ndim == 2, f"b12x MXFP8 weight must be 2D, got {weight.ndim}D"
        assert hasattr(layer, "weight_scale"), "b12x MXFP8 linear requires weight_scale"

        out_features, in_features = map(int, weight.shape)
        assert in_features % MXFP8_BLOCK_SIZE == 0, (
            "b12x MXFP8 requires input features divisible by "
            f"{MXFP8_BLOCK_SIZE}, got {in_features}"
        )
        weight_scale = layer.weight_scale.data
        assert weight_scale.dtype == MXFP8_SCALE_DTYPE, (
            f"b12x MXFP8 requires {MXFP8_SCALE_DTYPE} weight_scale, "
            f"got {weight_scale.dtype}"
        )
        assert weight_scale.ndim == 2, (
            f"b12x MXFP8 weight_scale must be 2D, got {weight_scale.ndim}D"
        )

        mxfp8 = _import_b12x_mxfp8()
        assert mxfp8 is not None
        scale_k = in_features // MXFP8_BLOCK_SIZE
        packed_weight = mxfp8.pack_weight(
            weight[:out_features, :in_features].detach(),
            weight_scale[:out_features, :scale_k].detach(),
        )
        layer.b12x_mxfp8_packed_weight = reuse_packed_weight_storage(
            getattr(layer, "b12x_mxfp8_packed_weight", None),
            packed_weight,
        )
        replace_parameter(layer, "weight", weight.new_empty((0,)))
        replace_parameter(layer, "weight_scale", weight_scale.new_empty((0,)))
        layer.b12x_warmup_provider = self
        _, is_enabled, _, warmup_ext = _sm121_fast_decode_helpers()
        pw = layer.b12x_mxfp8_packed_weight
        in_f = int(pw.in_features)
        pad_in_f = int(pw.padded_in_features)
        out_f = int(pw.out_features)
        if not is_enabled():
            layer._sm121_fast_mxfp8_decode = False
        else:
            reasons: list[str] = []
            if in_f <= 0 or in_f % 32 != 0:
                reasons.append(f"in_features={in_f} not a positive multiple of 32")
            if pad_in_f < in_f or pad_in_f % 32 != 0:
                reasons.append(
                    f"padded_in_features={pad_in_f} invalid for in_features={in_f}"
                )
            if int(pw.weight.values.shape[0]) != out_f:
                reasons.append(
                    f"values.shape[0]={int(pw.weight.values.shape[0])} != "
                    f"out_features={out_f}"
                )
            if int(pw.weight.values.shape[1]) != pad_in_f:
                reasons.append(
                    f"values.shape[1]={int(pw.weight.values.shape[1])} != "
                    f"padded_in_features={pad_in_f}"
                )
            expected_scales = out_f * (pad_in_f // 32)
            if int(pw.weight.scale_rows.numel()) != expected_scales:
                reasons.append(
                    f"scale_rows.numel()={int(pw.weight.scale_rows.numel())} != "
                    f"{expected_scales}"
                )
            if not pw.weight.values.is_contiguous():
                reasons.append("values tensor not contiguous")
            if not pw.weight.scale_rows.is_contiguous():
                reasons.append("scale_rows tensor not contiguous")
            if not reasons and not warmup_ext():
                reasons.append("sm121_fp8_decode extension unavailable")

            layer._sm121_fast_mxfp8_decode = not reasons
            if reasons:
                raw_prefix, norm_prefix = _normalize_layer_prefix(layer)
                reason_str = "; ".join(reasons)
                log_key = (norm_prefix, out_f, in_f, pad_in_f, reason_str)
                if log_key not in _LOGGED_SM121_MXFP8_FALLBACKS:
                    _LOGGED_SM121_MXFP8_FALLBACKS.add(log_key)
                    logger.warning(
                        "SM121 MXFP8 W8A16 decode skipped for %s "
                        "(N=%d, K=%d, K_pad=%d) -> b12x W8A8 fallback: %s",
                        raw_prefix,
                        out_f,
                        in_f,
                        pad_in_f,
                        reason_str,
                    )

    def get_b12x_warmup_unit(
        self,
        layer: torch.nn.Module,
        token_counts: tuple[int, ...],
        output_dtype: torch.dtype,
    ) -> B12xWarmupUnit:
        packed_weight = layer.b12x_mxfp8_packed_weight
        device = torch.device(packed_weight.weight.values.device)
        fast_decode = bool(getattr(layer, "_sm121_fast_mxfp8_decode", False))

        def compile() -> None:
            if fast_decode:
                _, _, _, warmup_ext = _sm121_fast_decode_helpers()
                warmup_ext()
            mxfp8 = _import_b12x_mxfp8()
            assert mxfp8 is not None
            for tokens in token_counts:
                source = torch.zeros(
                    (tokens, int(packed_weight.in_features)),
                    dtype=output_dtype,
                    device=device,
                )
                if fast_decode and output_dtype == torch.bfloat16:
                    # Prepare the exact runtime dispatch path: SM121 W8A16 for
                    # M <= 8 and torch.ops.b12x.blockscaled_bf16(..., "any", m)
                    # for M > 8 (mxfp8.mm uses activation_mode="auto", which
                    # can prepare a different b12x plan key).
                    _apply_b12x_mxfp8_packed_linear(layer, source, None)
                else:
                    mxfp8.mm(
                        source,
                        packed_weight,
                        expected_m=max(1, int(tokens)),
                        stream=current_stream().cuda_stream,
                    )

        return B12xWarmupUnit(
            name="MXFP8",
            key=(
                type(self),
                device,
                int(packed_weight.in_features),
                int(packed_weight.padded_in_features),
                int(packed_weight.out_features),
                output_dtype,
                fast_decode,
            ),
            compile=compile,
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _apply_b12x_mxfp8_packed_linear(layer, x, bias)
