# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused MoE utilities for Humming."""

import json
import math
import os
import struct
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
import vllm.utils.humming as _hm
from vllm import envs
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation_supported,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.fused_globalize_align_block_size import (
    fused_globalize_align_block_size,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import moe_fused_mul_sum
from vllm.model_executor.layers.fused_moe.moe_output import (
    permuted_moe_output,
    route_major_moe_output,
)
from vllm.model_executor.layers.fused_moe.moe_permute_unpermute import (
    MoEPermuteScratch,
    get_moe_permute_scratch,
    moe_permute,
    moe_permute_unpermute_supported,
    moe_prepare_scatter,
    moe_unpermute,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    INT4_DTYPE,
    INT8_DTYPE,
    GroupShape,
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
    kInt4Static,
    kInt8DynamicTokenSym,
    kInt8Static,
    kInt8StaticChannelSym,
    kMxfp4Dynamic,
    kMxfp4Static,
    kMxfp6E2M3Static,
    kMxfp8Dynamic,
    kMxfp8Static,
    kNvfp4Dynamic,
    kNvfp4Static,
    kStaticTensorScale,
)
from vllm.platforms import current_platform
from vllm.scalar_type import ScalarType
from vllm.utils.humming import create_humming_locks
from vllm.utils.import_utils import has_humming
from vllm.utils.platform_utils import num_compute_units

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.quantization.utils.humming import (
        HummingMoEQuantConfig,
    )
    from vllm.utils.humming import (
        GemmType as HummingGemmType,
    )
    from vllm.utils.humming import (
        LayerConfig as HummingLayerConfig,
    )


logger = init_logger(__name__)


_FALSY_ENV = frozenset(("", "0", "false", "no", "off"))
ENV_HUMMING_PREFILL_NO_STREAM_K = "VLLM_MISTRAL5_HUMMING_PREFILL_NO_STREAM_K"
ENV_HUMMING_PREFILL_NO_STREAM_K_MIN_M = (
    "VLLM_MISTRAL5_HUMMING_PREFILL_NO_STREAM_K_MIN_M"
)
ENV_HUMMING_PREFILL_NUM_SMS = "VLLM_MISTRAL5_HUMMING_PREFILL_NUM_SMS"
ENV_PREFILL_SHORT_OPT = "VLLM_MISTRAL5_PREFILL_SHORT_OPT"
_HUMMING_INTERVALS_WARMED: set[tuple[Any, ...]] = set()


def _is_prefill_short_opt_enabled() -> bool:
    """Whether ``VLLM_MISTRAL5_PREFILL_SHORT_OPT=1`` extends non-Stream-K
    prefill Humming configs down to ``block_m >= 32`` (``M >= 768`` on ML5
    E=512, top_k=10), unlocking MoE-comm overlap on 1K-2.2K prompts and small
    tail chunks (e.g. 10K's 1,788-token chunk and 73K's 1,343-token chunk)."""
    raw = os.environ.get(ENV_PREFILL_SHORT_OPT)
    if raw is None:
        return False
    return raw.strip().lower() not in _FALSY_ENV


def _is_ml5_fast_process_input_enabled() -> bool:
    return os.environ.get("VLLM_ML5_MOE_FAST_PROCESS_INPUT", "0") == "1"


def _is_humming_prefill_no_stream_k_enabled() -> bool:
    """Whether large-M Humming MoE intervals should disable Stream-K.

    On ML5 TP8, ``w13`` has ``K=1536 > 1024``, so Humming's base heuristic
    keeps ``use_stream_k=True`` even at ``M=8000`` (~10,500 output tiles = 218
    waves on 48 SMs, where Stream-K gives zero wave-tail gain and its
    cross-CTA atomic locks prevent safe concurrent overlap with NCCL).
    Enabled explicitly via ``VLLM_MISTRAL5_HUMMING_PREFILL_NO_STREAM_K=1`` or
    implicitly when ``VLLM_MISTRAL5_PREFILL_MOE_COMM_OVERLAP=1`` (unless
    explicitly set to ``0``).
    """
    raw = os.environ.get(ENV_HUMMING_PREFILL_NO_STREAM_K)
    if raw is not None:
        return raw.strip().lower() not in _FALSY_ENV
    ovl = os.environ.get("VLLM_MISTRAL5_PREFILL_MOE_COMM_OVERLAP")
    if ovl is None:
        return False
    return ovl.strip().lower() not in _FALSY_ENV


def _humming_prefill_num_sms_policy() -> tuple[int | None, int]:
    """Return ``(explicit_cap, reserve_sms)`` for large-M Humming intervals.

    When overlapping persistent Humming MoE CTAs with NCCL collectives on GB10
    (48 SMs), partitioning SMs (e.g. ``NCCL_MAX_NCHANNELS=4`` + 44 Humming SMs)
    eliminates persistent-CTA tail bubbles (measured ``10.86 -> 8.57 ms`` on
    4-rank RS + Humming vs ``10.66 -> 12.62 ms`` without SM partitioning).
    """
    raw_cap = os.environ.get(ENV_HUMMING_PREFILL_NUM_SMS, "").strip()
    if raw_cap:
        cap = int(raw_cap)
        if cap < 1:
            raise ValueError(f"{ENV_HUMMING_PREFILL_NUM_SMS}={cap} must be >= 1")
        return cap, 0
    ovl = os.environ.get("VLLM_MISTRAL5_PREFILL_MOE_COMM_OVERLAP")
    if ovl is not None and ovl.strip().lower() not in _FALSY_ENV:
        raw_ch = os.environ.get("NCCL_MAX_NCHANNELS", "").strip()
        if raw_ch:
            try:
                ch = int(raw_ch)
            except ValueError:
                ch = 0
            if 1 <= ch <= 16:
                return None, ch
    return None, 0


def _disable_large_m_stream_k(
    tuning_configs: list[list[Any]],
    min_shape_m: int,
    *,
    num_sms_cap: int | None = None,
    reserve_sms: int = 0,
    min_block_m: int = 64,
) -> list[list[Any]]:
    """Return a copy of ``tuning_configs`` with ``use_stream_k=False`` (and
    optional SM cap for clean Humming+NCCL SM partitioning) for all
    ``valid_shape_m > min_shape_m`` (splitting any straddling interval cleanly
    so decode and small-M configs are byte-for-byte untouched)."""
    out: list[list[Any]] = []
    for entry in tuning_configs:
        lo, hi, cfg = entry[0], entry[1], entry[2]
        if isinstance(cfg, dict) and hi > min_shape_m:
            block_m = cfg.get("block_shape", (0,))[0]
            if block_m >= min_block_m:
                new_cfg = dict(cfg)
                if new_cfg.get("use_stream_k", False):
                    new_cfg["use_stream_k"] = False
                cur_sms = new_cfg.get("num_sms")
                if isinstance(cur_sms, int) and cur_sms > 1:
                    if num_sms_cap is not None:
                        new_cfg["num_sms"] = min(cur_sms, num_sms_cap)
                    elif reserve_sms > 0:
                        new_cfg["num_sms"] = max(1, cur_sms - reserve_sms)
                if new_cfg != cfg:
                    if lo < min_shape_m:
                        out.append([lo, min_shape_m, dict(cfg)])
                        out.append([min_shape_m, hi, new_cfg])
                    else:
                        out.append([lo, hi, new_cfg])
                    continue
        out.append([lo, hi, dict(cfg) if isinstance(cfg, dict) else cfg])
    return out


def _is_humming_quant_method() -> bool:
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    return (
        vllm_config is not None
        and vllm_config.model_config is not None
        and vllm_config.model_config.quantization == "humming"
    )


def _is_supported_wna16_weight_key(weight_key: QuantKey | None) -> bool:
    if weight_key is None or weight_key.scale2 is not None:
        return False

    group_shape = weight_key.scale.group_shape
    if not (
        group_shape == GroupShape.PER_CHANNEL
        or (group_shape.row == 1 and group_shape.col > 0)
    ):
        return False

    dtype = weight_key.dtype
    if dtype in (INT4_DTYPE, INT8_DTYPE, torch.uint8):
        return True

    return (
        isinstance(dtype, ScalarType)
        and dtype.is_integer()
        and not dtype.is_signed()
        and 2 <= dtype.size_bits <= 8
    )


def get_humming_moe_gemm_type(moe_config: FusedMoEConfig | None = None) -> str:
    env_gemm_type: str | None = envs.VLLM_HUMMING_MOE_GEMM_TYPE
    if env_gemm_type is not None and env_gemm_type.lower() != "auto":
        env_gemm_type = env_gemm_type.lower()
        if env_gemm_type == "grouped":
            gemm_type = "grouped_contiguous"
        else:
            gemm_type = env_gemm_type
    elif moe_config is not None and moe_config.moe_parallel_config.use_ep:
        gemm_type = "grouped_contiguous"
    else:
        gemm_type = "indexed"

    logger.info_once(f"Using {gemm_type} gemm for humming moe")  # noqa
    return gemm_type


def _humming_fp8_weight_schema(
    layer: "RoutedExperts", weight: torch.Tensor, weight_scale: torch.Tensor
) -> dict[str, Any]:
    """Build the humming weight schema from the canonical on-device fp8/mxfp8
    tensors (scale dtype/shape, block size), not the producing quant method."""
    # mxfp8: e8m0 group-32 scales (stored as uint8 bytes or e8m0). humming has
    # no compressed-tensors mxfp8 loader; its modelopt schema fits both sources.
    if weight_scale.dtype in (torch.uint8, torch.float8_e8m0fnu):
        return {"quant_method": "modelopt", "quant_algo": "mxfp8"}

    if hasattr(layer, "w13_weight_scale_inv"):
        assert hasattr(layer, "weight_block_size")
        return {"quant_method": "fp8", "weight_block_size": layer.weight_block_size}

    # fp8 (e4m3): recover the strategy from the scale layout (block from
    # weight_block_size, else channel vs tensor by per-expert scale count).
    config: dict[str, Any] = {
        "quant_method": "compressed-tensors",
        "format": "float-quantized",
        "type": "float",
        "num_bits": 8,
        "symmetric": True,
    }
    weight_block_size = getattr(layer, "weight_block_size", None)
    num_experts, num_output = weight.shape[0], weight.shape[-2]
    if weight_block_size is not None:
        config["strategy"] = "block"
        config["block_structure"] = list(weight_block_size)
    elif weight_scale.numel() >= num_experts * num_output:
        config["strategy"] = "channel"
    else:
        config["strategy"] = "tensor"
    return config


class HummingExpertsBase(mk.FusedMoEExpertsModular):
    @staticmethod
    def prepare_mxfp4_weights(
        layer: torch.nn.Module,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        w13_bias: torch.Tensor | None,
        w2_bias: torch.Tensor | None,
        activation_key: QuantKey | None,
    ) -> mk.Mxfp4MoEWeights:
        from vllm.model_executor.layers.quantization.utils.humming import (
            convert_to_humming_moe_kernel_format,
            humming_moe_input_schema,
            stage_moe_weights_for_humming,
        )
        from vllm.models.mistral.mistral_large5.nvidia.mxfp4_w2_zero_skip import (
            is_moe_w2_zero_skip_enabled,
            repack_mxfp4_w2_to_col,
        )

        if (
            is_moe_w2_zero_skip_enabled()
            and w2_weight.is_cuda
            and w2_weight_scale.is_cuda
            and w2_weight.ndim == 3
            and w2_weight_scale.ndim == 3
            and (w2_weight.shape[1] & 3) == 0
            and ((w2_weight.shape[2] * 2) & 31) == 0
        ):
            w2_col, w2_scale_col = repack_mxfp4_w2_to_col(
                w2_weight, w2_weight_scale, track_stats=True
            )
            layer._ml5_w2_col = w2_col
            layer._ml5_w2_scale_col = w2_scale_col

        stage_moe_weights_for_humming(
            layer, w13_weight, w2_weight, w13_weight_scale, w2_weight_scale
        )
        convert_to_humming_moe_kernel_format(
            layer,
            quant_config={"quant_method": "mxfp4"},
            input_schema=humming_moe_input_schema(activation_key),
            allow_input_schema_fallback=False,
        )
        return (
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
            getattr(layer, "w13_bias", None),
            getattr(layer, "w2_bias", None),
        )

    quant_config: "HummingMoEQuantConfig"

    @staticmethod
    def prepare_fp8_weights(
        layer: "RoutedExperts",
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        w13_input_scale: torch.Tensor | None,
        w2_input_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from vllm.model_executor.layers.quantization.utils.humming import (
            convert_to_humming_moe_kernel_format,
            stage_moe_weights_for_humming,
        )
        from vllm.model_executor.utils import move_parameter, set_kernel_parameter

        scale_name = stage_moe_weights_for_humming(
            layer, w13, w2, w13_scale, w2_scale, w13_input_scale, w2_input_scale
        )
        convert_to_humming_moe_kernel_format(
            layer, quant_config=_humming_fp8_weight_schema(layer, w13, w13_scale)
        )
        if scale_name == "weight_scale_inv":
            # One param under both names: the loaded `_inv` holds the runtime scale.
            for prefix in ("w13", "w2"):
                scale = layer._parameters.pop(f"{prefix}_weight_scale").data
                move_parameter(
                    layer, f"{prefix}_{scale_name}", f"{prefix}_weight_scale"
                )
                set_kernel_parameter(layer, f"{prefix}_weight_scale", scale)
        return (
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
        )

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int | None = None,
        num_dispatchers: int | None = None,
    ):
        humming_quant_config = cast("HummingMoEQuantConfig", quant_config)
        self.humming_configs: dict[str, HummingLayerConfig] = {
            "w13": humming_quant_config.w1_humming_config,
            "w2": humming_quant_config.w2_humming_config,
        }
        self.locks = create_humming_locks(moe_config.device)
        self.num_experts = moe_config.num_local_experts
        self.global_num_experts = moe_config.num_experts
        self.quant_config = humming_quant_config
        self.init_humming_moe()

        if self.is_batched():
            assert max_num_tokens is not None and num_dispatchers is not None

        super().__init__(
            moe_config=moe_config,
            quant_config=quant_config,
            max_num_tokens=max_num_tokens,
            num_dispatchers=num_dispatchers,
        )
        self._init_ml5_fast_moe()

    def _init_ml5_fast_moe(self) -> None:
        self._disable_process_input_pdl = False
        self._fuse_clamped_relu2_epilogue = False
        self._use_fast_moe_align = False
        self._w13_fused_compute_config_str: str | None = None
        self._w13_fused_tuning_config_str: str | None = None
        self._w2_fused_tuning_config_str: str | None = None
        from vllm.models.mistral.mistral_large5.nvidia.w2_sparsity_counter import (
            is_w2_sparsity_recording_enabled,
        )
        from vllm.models.mistral.mistral_large5.nvidia.mxfp4_w2_zero_skip import (
            is_moe_w2_zero_skip_enabled,
            warmup_mxfp4_w2_zero_skip,
        )
        from vllm.models.mistral.mistral_large5.nvidia.sm121_mxfp4_expert_gemv import (
            is_sm121_mxfp4_expert_gemv_enabled,
            warmup_sm121_mxfp4_expert_gemv,
        )

        self._record_w2_sparsity = is_w2_sparsity_recording_enabled()
        self._use_w2_zero_skip = bool(
            isinstance(self, HummingIndexedExperts)
            and is_moe_w2_zero_skip_enabled()
            and self.quant_config.w2_col is not None
            and self.quant_config.w2_scale_col is not None
            and self.quant_config.w2_bias is None
            and (self.quant_config.w2_hadamard_block_size or 1) <= 1
            and self._down_a_torch_dtype == torch.bfloat16
            and self._c_torch_dtype == torch.bfloat16
            and not self.is_batched()
            and warmup_mxfp4_w2_zero_skip()
        )
        if self._use_w2_zero_skip:
            logger.info_once(
                "VLLM_MISTRAL5_MOE_W2_ZERO_SKIP=1 enabled: column-ordered MXFP4 "
                "exact zero-skipping decode for M<=8 (prefill keeps Humming w2)"
            )

        self._use_sm121_mxfp4_w1 = False
        self._sm121_w1_use_native_dequant = False
        self._sm121_w1_padded_n = 0
        self._sm121_w1_k = 0
        self._sm121_w1_clamp_limit = 0.0
        if isinstance(self, HummingIndexedExperts) and is_sm121_mxfp4_expert_gemv_enabled():
            w13_cfg = self.humming_configs["w13"]
            w1_hadamard = getattr(self.quant_config, "w1_hadamard_block_size", None)
            w1_n = int(w13_cfg.shape_n - w13_cfg.pad_shape_n)
            w1_k = int(w13_cfg.shape_k - w13_cfg.pad_shape_k)
            w1_supported = (
                not self.is_batched()
                and w13_cfg.a_dtype == _hm.dtypes.bfloat16
                and w13_cfg.b_dtype == _hm.dtypes.float4e2m1
                and w13_cfg.c_dtype == _hm.dtypes.bfloat16
                and w13_cfg.bs_dtype == _hm.dtypes.float8e8m0
                and bool(w13_cfg.is_group_weight_scale)
                and not bool(w13_cfg.is_block_weight_scale)
                and int(w13_cfg.weight_scale_group_size) == 32
                and int(w13_cfg.weight_scale_group_size_n) <= 1
                and not bool(w13_cfg.is_channel_weight_scale_2)
                and not bool(w13_cfg.is_tensor_weight_scale_2)
                and not bool(w13_cfg.has_bias)
                and not bool(w13_cfg.has_zero_point)
                and not bool(w13_cfg.input_quant_mode.should_quantize)
                and not bool(w13_cfg.use_raw_weight)
                and not bool(w13_cfg.use_flat_weight)
                and not bool(w13_cfg.use_packed_k_layout)
                and not bool(w13_cfg.use_ldmatrix_dequant)
                and not bool(w13_cfg.use_block_scaled_mma)
                and not bool(w13_cfg.use_fused_e8m0_scale)
                and not bool(w13_cfg.use_int_weight_scale)
                and not bool(w13_cfg.should_apply_bs_on_c)
                and self.quant_config.w1_scale is not None
                and self.quant_config.w1_bias is None
                and self.quant_config.w1_zp is None
                and self.quant_config.g1_alphas is None
                and (w1_hadamard is None or w1_hadamard <= 1)
                and int(w13_cfg.pad_shape_k) == 0
                and (w1_k % 32) == 0
                and (int(w13_cfg.shape_n) % 64) == 0
                and (w1_n % 8) == 0
                and warmup_sm121_mxfp4_expert_gemv()
            )
            if w1_supported:
                self._use_sm121_mxfp4_w1 = True
                self._sm121_w1_use_native_dequant = bool(w13_cfg.use_native_dequant)
                self._sm121_w1_padded_n = int(w13_cfg.shape_n)
                self._sm121_w1_k = w1_k
                limit = self.activation_config.activation_clamped_relu2_limit
                if limit is not None and float(limit) > 0.0:
                    self._sm121_w1_clamp_limit = float(limit)
                logger.info_once(
                    "VLLM_MISTRAL5_SM121_MXFP4_EXPERT_GEMV=1 enabled: zero-copy "
                    "SM121 MXFP4 w1 decode for M<=8 (N=%d, padded_N=%d, K=%d, "
                    "native_dequant=%s; prefill keeps Humming)",
                    w1_n,
                    self._sm121_w1_padded_n,
                    self._sm121_w1_k,
                    self._sm121_w1_use_native_dequant,
                )

        if not _is_ml5_fast_process_input_enabled():
            return

        # Disabling PDL on process_input prevents scheduling it early behind
        # w13's Stream-K griddepcontrol_launch_dependents() (which stalls
        # process_input CTAs for ~150 us waiting on w13 in CUPTI traces).
        self._disable_process_input_pdl = True

        if isinstance(self, HummingIndexedExperts):
            w13_cfg = self.humming_configs["w13"]
            w2_cfg = self.humming_configs["w2"]
            w1_hadamard = getattr(self.quant_config, "w1_hadamard_block_size", None)
            w2_hadamard = getattr(self.quant_config, "w2_hadamard_block_size", None)
            limit = self.activation_config.activation_clamped_relu2_limit
            can_fuse = (
                self.moe_config.activation == MoEActivation.CLAMPED_RELU2_NO_MUL
                and limit is not None
                and float(limit) > 0.0
                and not w13_cfg.input_quant_mode.should_quantize
                and not w2_cfg.input_quant_mode.should_quantize
                and (w1_hadamard is None or w1_hadamard <= 1)
                and (w2_hadamard is None or w2_hadamard <= 1)
                and self._gate_up_dim == self._intermediate_dim
                and self._c_torch_dtype == torch.bfloat16
                and self._down_a_torch_dtype == torch.bfloat16
                and not self.is_batched()
            )
            if can_fuse:
                limit_bits = struct.unpack("<I", struct.pack("<f", float(limit)))[0]
                fused_compute = dict(self.compute_config)
                fused_compute["clamped_relu2_limit_bits"] = limit_bits
                self._w13_fused_compute_config_str = json.dumps(fused_compute)
                # With process_input eliminated between w13 and w2, back-to-back
                # w13(use_pdl=True) -> w2(use_pdl=True) launches w2 while
                # Stream-K w13 still occupies SMs and can deadlock on SM12x.
                self._w13_fused_tuning_config_str = json.dumps(
                    [
                        [lo, hi, {**cfg, "use_pdl": False}]
                        for lo, hi, cfg in self.w13_tuning_config
                    ]
                )
                self._w2_fused_tuning_config_str = json.dumps(
                    [
                        [lo, hi, {**cfg, "use_pdl": False}]
                        for lo, hi, cfg in self.w2_tuning_config
                    ]
                )
                self._fuse_clamped_relu2_epilogue = True
                logger.info_once(
                    "ML5 MoE fast path: fusing CLAMPED_RELU2_NO_MUL (limit=%s) "
                    "into Humming w13 epilogue (PDL disabled on w13/w2)",
                    limit,
                )

            if current_platform.is_cuda() and self.global_num_experts <= 512:
                from vllm.model_executor.layers.fused_moe.ml5_fast_moe_align import (
                    warmup_ml5_fast_moe_align,
                )

                if warmup_ml5_fast_moe_align():
                    self._use_fast_moe_align = True
                    logger.info_once(
                        "ML5 MoE fast path: enabled single-CTA fast moe_align_block_size"
                    )

    def init_humming_moe(self):
        from vllm.utils.humming import get_heuristics_config

        self._init_buffer_layout()

        self.compute_config = {
            "use_batch_invariant": envs.VLLM_BATCH_INVARIANT,
            "use_f16_accum": envs.VLLM_HUMMING_USE_F16_ACCUM,
            "gemm_type": self.humming_gemm_type().value,
        }
        self.w13_tuning_config = get_heuristics_config(
            layer_config=self.humming_configs["w13"],
            use_f16_accum=envs.VLLM_HUMMING_USE_F16_ACCUM,
            use_batch_invariant=envs.VLLM_BATCH_INVARIANT,
            gemm_type=self.humming_gemm_type(),
        )
        self.w2_tuning_config = get_heuristics_config(
            layer_config=self.humming_configs["w2"],
            use_f16_accum=envs.VLLM_HUMMING_USE_F16_ACCUM,
            use_batch_invariant=envs.VLLM_BATCH_INVARIANT,
            gemm_type=self.humming_gemm_type(),
        )
        if _is_humming_prefill_no_stream_k_enabled():
            raw_min = os.environ.get(ENV_HUMMING_PREFILL_NO_STREAM_K_MIN_M, "").strip()
            short_opt = _is_prefill_short_opt_enabled()
            min_block_m = 32 if short_opt else 64
            per_expert_mult = 15 if short_opt else 44
            default_min = max(1, int(self.num_experts or 1) * per_expert_mult)
            min_shape_m = int(raw_min) if raw_min else default_min
            num_sms_cap, reserve_sms = _humming_prefill_num_sms_policy()
            self.w13_tuning_config = _disable_large_m_stream_k(
                self.w13_tuning_config,
                min_shape_m,
                num_sms_cap=num_sms_cap,
                reserve_sms=reserve_sms,
                min_block_m=min_block_m,
            )
            self.w2_tuning_config = _disable_large_m_stream_k(
                self.w2_tuning_config,
                min_shape_m,
                num_sms_cap=num_sms_cap,
                reserve_sms=reserve_sms,
                min_block_m=min_block_m,
            )
            logger.info_once(
                "Humming prefill data-parallel mode active: use_stream_k=False "
                "for valid_shape_m > %d (block_m >= %d, num_sms_cap=%s, reserve_sms=%d)",
                min_shape_m,
                min_block_m,
                num_sms_cap,
                reserve_sms,
            )
        self.compute_config_str = json.dumps(self.compute_config)
        self.w13_tuning_config_str = json.dumps(self.w13_tuning_config)
        self.w2_tuning_config_str = json.dumps(self.w2_tuning_config)

    def _init_buffer_layout(self) -> None:
        """Precompute the M-independent part of `get_buffer_metas`."""
        dtypes = _hm.dtypes
        w13_config = self.humming_configs["w13"]
        w2_config = self.humming_configs["w2"]
        gate_up_dim = w13_config.shape_n - w13_config.pad_shape_n
        intermediate_dim = w2_config.shape_k - w2_config.pad_shape_k
        hidden_dim = w13_config.shape_k - w13_config.pad_shape_k
        assert isinstance(self.num_experts, int)
        assert isinstance(gate_up_dim, int)
        assert isinstance(intermediate_dim, int)
        assert isinstance(hidden_dim, int)

        torch_dtype_map = {
            dtypes.float16: torch.float16,
            dtypes.bfloat16: torch.bfloat16,
            dtypes.float32: torch.float32,
            dtypes.float8e3m4: torch.uint8,
            dtypes.float8e4m3: torch.float8_e4m3fn,
            dtypes.float8e5m2: torch.float8_e5m2,
            dtypes.int8: torch.int8,
            dtypes.int4: torch.uint8,
            dtypes.float4e0m3: torch.uint8,
            dtypes.float4e2m1: torch.uint8,
        }

        def packed_width(key: str, width: int, num_bits: int) -> int:
            if num_bits != 4:
                return width
            if width % 2 != 0:
                raise ValueError(
                    f"Int4 packing requires last dimension to be even, "
                    f"got {width} for buffer '{key}'"
                )
            return width // 2

        self._gate_up_dim = gate_up_dim
        self._intermediate_dim = intermediate_dim
        self._hidden_dim = hidden_dim
        self._indexed_input = self.humming_gemm_type() == _hm.GemmType.INDEXED
        self._gate_up_input_width = packed_width(
            "quanted_gate_up_input", hidden_dim, w13_config.a_dtype.num_bits
        )
        self._down_input_width = packed_width(
            "quanted_down_input", intermediate_dim, w2_config.a_dtype.num_bits
        )
        self._a_torch_dtype = torch_dtype_map[w13_config.a_dtype]
        self._c_torch_dtype = torch_dtype_map[w13_config.c_dtype]
        self._down_a_torch_dtype = torch_dtype_map[w2_config.a_dtype]

    def process_input(
        self,
        sublayer_name: str,
        inputs: torch.Tensor,
        quanted_input: torch.Tensor | None,
        input_scale: torch.Tensor | None = None,
        expert_tokens: torch.Tensor | None = None,
        activation: MoEActivation | None = None,
        scatter_idx: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        from vllm.model_executor.layers.quantization.utils.humming.activation import (
            get_humming_activation,
        )

        if input_scale is not None:
            assert scatter_idx is None
            if activation is not None:
                raise ValueError("Cannot apply activation to prequantized input")
            return inputs, input_scale, None

        quant_config = self.quant_config
        config = self.humming_configs[sublayer_name]
        prefix = "w1" if sublayer_name == "w13" else "w2"
        mode = config.input_quant_mode
        hadamard_block_size = getattr(quant_config, f"{prefix}_hadamard_block_size")
        has_input_processing = (
            mode.should_quantize
            or (hadamard_block_size is not None and hadamard_block_size > 1)
            or activation is not None
            or scatter_idx is not None
            or num_valid_tokens is not None
        )
        if not has_input_processing:
            # may_process_input would return the inputs unchanged, without scales.
            return inputs, None, None

        activation_kwargs = {}
        if activation is not None:
            activation_kwargs = get_humming_activation(
                activation, self.activation_config
            )

        scale = getattr(quant_config, f"{prefix}_input_scale")
        scale2 = getattr(quant_config, f"{prefix}_input_scale_2")
        layout = "grouped_mask" if self.is_batched() else "normal"
        if scatter_idx is not None:
            layout = "scatter"

        # Module attribute, not a function-level import: importing from the lazy
        # facade inside a hot function costs a failed `__path__` lookup per call.
        inputs, group_scales, token_scales = _hm.may_process_input(
            config,
            inputs=inputs,
            outputs=quanted_input,
            token_scales=scale2 if mode.has_secondary_scale else scale,
            hadamard_block_size=hadamard_block_size,
            layout=layout,
            expert_tokens=expert_tokens if layout == "grouped_mask" else None,
            scatter_idx=scatter_idx,
            num_valid_tokens=num_valid_tokens,
            use_pdl=False if getattr(self, "_disable_process_input_pdl", False) else None,
            **activation_kwargs,
        )
        input_scale = group_scales if mode.has_group_scale else token_scales
        input_scale_2 = token_scales if mode.has_secondary_scale else None
        return inputs, input_scale, input_scale_2

    def humming_forward(
        self,
        sublayer_name: str,
        inputs: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor | None,
        outputs: torch.Tensor,
        input_scale_2: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        index = 1 if sublayer_name == "w13" else 2
        return _hm.humming_forward(
            self.humming_configs[sublayer_name],
            inputs=inputs,
            weight=weight,
            weight_scale=getattr(self.quant_config, f"w{index}_scale"),
            zero_point=getattr(self.quant_config, f"w{index}_zp"),
            bias=getattr(self.quant_config, f"w{index}_bias"),
            weight_scale_2=getattr(self.quant_config, f"g{index}_alphas"),
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=outputs,
            locks=self.locks,
            **kwargs,
        )

    def _get_permute_scratch(self) -> MoEPermuteScratch | None:
        if not moe_permute_unpermute_supported():
            return None

        return get_moe_permute_scratch(
            num_experts=self.moe_config.num_experts,
            num_local_experts=self.moe_config.num_local_experts,
            device=torch.device(self.moe_config.device),
        )

    def get_global_valid_shape_m(self, topk_ids: torch.Tensor):
        ctx = get_forward_context()
        if ctx.dp_metadata is not None:
            num_tokens = ctx.dp_metadata.num_tokens_across_dp_cpu.sum().item()
            return num_tokens * self.moe_config.experts_per_token

        return topk_ids.size(0) * topk_ids.size(1)

    def estimate_local_valid_shape_m(self, topk_ids: torch.Tensor):
        # estimate shape_m for kernel tuning
        global_valid_shape_m = self.get_global_valid_shape_m(topk_ids)
        num_experts = self.num_experts
        global_num_experts = self.global_num_experts
        return math.ceil(global_valid_shape_m * num_experts / global_num_experts)

    @staticmethod
    def humming_gemm_type() -> "HummingGemmType":
        raise NotImplementedError

    @classmethod
    def is_batched(cls) -> bool:
        return cls.activation_format().is_batched

    @staticmethod
    def executed_activation_key(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> QuantKey | None:
        # Humming runs the input schema its weights are converted with. The
        # Humming quant method, VLLM_HUMMING_INPUT_QUANT_CONFIG and the W4A8
        # (INT4), MXFP4 and MXFP6 paths supply one; the FP8/NVFP4/MXFP8/INT8 oracles
        # convert checkpoint weights for unquantized activations.
        if (
            envs.VLLM_HUMMING_INPUT_QUANT_CONFIG
            or weight_key in (kInt4Static, kMxfp4Static, kMxfp6E2M3Static)
            or _is_supported_wna16_weight_key(weight_key)
            or _is_humming_quant_method()
        ):
            return activation_key
        return None

    @staticmethod
    def _supports_expert_bias() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        if (
            activation_key is not None
            and activation_key.scale == kNvfp4Dynamic.scale
            and activation_key.dtype == kNvfp4Dynamic.dtype
            and activation_key.scale2 is not None
            and not activation_key.scale2.static
            and activation_key.scale2.group_shape == GroupShape.PER_TOKEN
            and activation_key.scale2.dtype == torch.float32
        ):
            activation_key = replace(activation_key, scale2=kStaticTensorScale)
        SUPPORTED_W_A = [
            (kMxfp4Static, None),
            (kMxfp4Static, kMxfp4Dynamic),
            (kMxfp4Static, kMxfp8Dynamic),
            (kMxfp4Static, kFp8DynamicTokenSym),
            # MXFP4 weight (group-32 e8m0) with block-FP8 activation
            # (group-128 float32). Runs via WGMMA software dequant, so it
            # works on Hopper (SM90/H200) as well as Blackwell.
            (kMxfp4Static, kFp8Dynamic128Sym),
            # Packed MXFP6 E2M3 weight (compressed-tensors mxfp6-pack-quantized).
            (kMxfp6E2M3Static, None),
            (kMxfp6E2M3Static, kMxfp8Dynamic),
            (kNvfp4Static, None),
            (kNvfp4Static, kFp8DynamicTokenSym),
            (kMxfp8Static, None),
            (kMxfp8Static, kFp8DynamicTokenSym),
            (kFp8StaticChannelSym, None),
            (kFp8StaticChannelSym, kFp8DynamicTokenSym),
            (kFp8Static128BlockSym, None),
            (kFp8Static128BlockSym, kFp8DynamicTokenSym),
            (kInt4Static, None),
            (kInt4Static, kFp8DynamicTokenSym),
            (kInt8Static, None),
            (kInt8Static, kFp8DynamicTokenSym),
            # Checkpoint-driven (weight, activation) pairs the dense/MoE oracles
            # pass. Humming defers input quant (see expects_unquantized_inputs),
            # so the activation key does not constrain support.
            # fp8 (compressed-tensors / native / modelopt)
            (kFp8StaticChannelSym, kFp8StaticTensorSym),
            (kFp8StaticChannelSym, kFp8Dynamic128Sym),
            (kFp8StaticTensorSym, None),
            (kFp8StaticTensorSym, kFp8DynamicTokenSym),
            (kFp8StaticTensorSym, kFp8StaticTensorSym),
            (kFp8StaticTensorSym, kFp8Dynamic128Sym),
            (kFp8Static128BlockSym, kFp8Dynamic128Sym),
            # int8 (compressed-tensors w8a8 / experts_int8)
            (kInt8StaticChannelSym, None),
            (kInt8StaticChannelSym, kInt8DynamicTokenSym),
            # nvfp4 (compressed-tensors / modelopt / quark)
            (kNvfp4Static, kNvfp4Dynamic),
            # mxfp8 (compressed-tensors / modelopt / online)
            (kMxfp8Static, kMxfp8Dynamic),
        ]
        return (weight_key, activation_key) in SUPPORTED_W_A or (
            activation_key in (None, kFp8DynamicTokenSym, kInt8DynamicTokenSym)
            and _is_supported_wna16_weight_key(weight_key)
        )

    def _prequantizes_dispatch_activation(self) -> bool:
        """Whether the prepare/finalize step should quantize activations before
        the (EP all-to-all) dispatch instead of leaving it to Humming.

        This is enabled only for block-FP8 (group-128) activations: quantizing
        to FP8 before dispatch sends FP8 rather than BF16 over the interconnect,
        and Humming then consumes the pre-quantized FP8 + scale directly (see
        the apply() methods, which forward the dispatch scale into
        HummingExpertsBase.process_input, which is a
        no-op when an input scale is already supplied). The scale layout
        produced by vLLM's block-FP8 quantization ([M, K // 128] float32,
        row-major) matches what the Humming WGMMA grouped GEMM expects.
        """
        quant_config = self.quant_config
        return (
            quant_config.is_block_quantized
            and quant_config.quant_dtype == current_platform.fp8_dtype()
        )

    @property
    def expects_unquantized_inputs(self) -> bool:
        """Whether the prepare/finalize step should defer input quantization to
        the experts (by setting defer_input_quant=True and passing unquantized
        inputs).

        Humming normally quantizes inputs internally via
        HummingExpertsBase.process_input() in apply(), so we defer quantization
        (return True) to avoid quantizing twice -- once in prepare and once in
        Humming's apply().

        The exception is block-FP8 (group-128) activations, which are quantized
        before the dispatch to save interconnect bandwidth (see
        _prequantizes_dispatch_activation): for those we must NOT defer.
        """
        return not self._prequantizes_dispatch_activation()

    @staticmethod
    def _supports_current_device() -> bool:
        platform = current_platform
        return (
            has_humming()
            and platform.is_cuda()
            and platform.has_device_capability((7, 5))
        )

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return (
            apply_moe_activation_supported(activation)
            or activation == MoEActivation.CLAMPED_RELU2_NO_MUL
        )

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return True

    @staticmethod
    def _supports_batch_invariance() -> bool:
        return True

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        meta1 = self.humming_configs["w13"]
        meta2 = self.humming_configs["w2"]

        assert meta1.num_experts == meta2.num_experts

        num_experts = meta1.num_experts
        top_k = topk_ids.size(1)
        assert w1.size(0) == num_experts
        assert w2.size(0) == num_experts

        if not self.is_batched():
            num_tokens = a1.size(0)
            assert topk_ids.size(0) == num_tokens
        else:
            assert a1.dim() == 3
            assert a1.size(0) == num_experts
            num_tokens = a1.size(1)

        intermediate_dim = meta2.shape_k - meta2.pad_shape_k
        hidden_dim = meta1.shape_k - meta1.pad_shape_k
        return meta1.num_experts, num_tokens, intermediate_dim, hidden_dim, top_k

    def get_buffer_metas(self, M: int, topk: int, activation: MoEActivation):
        num_experts = self.num_experts
        gate_up_dim = self._gate_up_dim
        intermediate_dim = self._intermediate_dim
        K = self._hidden_dim
        assert intermediate_dim == self.adjust_N_for_activation(gate_up_dim, activation)

        # hidden_states
        # -> quanted_gate_up_input (Hadamard + optional quantization)
        # -> gate_up_output
        # -> quanted_down_input (activation + Hadamard + optional quantization)
        # -> down_output
        # (-> output) (if not is_batched)
        # Neighboring nodes are required to utilize distinct workspaces.
        # The final output buffer is supplied by the modular kernel and may
        # alias workspace1.

        output_shape: tuple[int, ...]
        down_output_shape: tuple[int, ...]
        is_batched = self.is_batched()
        if is_batched:
            max_num_tokens = self.max_num_tokens
            num_dispatchers = self.num_dispatchers
            assert max_num_tokens is not None and num_dispatchers is not None
            real_shape_m = num_experts * max_num_tokens * num_dispatchers
            input_shape_m = real_shape_m
            output_shape = (num_experts, max_num_tokens * num_dispatchers, K)
            down_output_shape = output_shape
        else:
            real_shape_m = M * topk
            input_shape_m = M if self._indexed_input else real_shape_m
            output_shape = (M, K)
            down_output_shape = (real_shape_m, K)

        c_dtype = self._c_torch_dtype
        buffer_metas = {
            "quanted_gate_up_input": {
                "shape": (input_shape_m, self._gate_up_input_width),
                "dtype": self._a_torch_dtype,
            },
            "gate_up_output": {
                "shape": (real_shape_m, gate_up_dim),
                "dtype": c_dtype,
            },
            "quanted_down_input": {
                "shape": (real_shape_m, self._down_input_width),
                "dtype": self._down_a_torch_dtype,
            },
            "down_output": {"shape": down_output_shape, "dtype": c_dtype},
            "output": {"shape": output_shape, "dtype": c_dtype},
        }

        required_buffers = [
            "quanted_gate_up_input",
            "gate_up_output",
            "quanted_down_input",
            "down_output",
        ]

        # batched moe use down_output as output
        if not is_batched:
            required_buffers.append("output")

        return buffer_metas, required_buffers

    def _workspace_shapes(self, M: int, topk: int, activation: MoEActivation):
        buffer_metas, required_buffers = self.get_buffer_metas(M, topk, activation)

        workspace1_nbytes = 0
        workspace2_nbytes = 0

        for index, name in enumerate(required_buffers[::-1]):
            buffer_meta = buffer_metas[name]
            nelement = math.prod(buffer_meta["shape"])
            nbytes = nelement * buffer_meta["dtype"].itemsize
            if index % 2 == 0:
                workspace1_nbytes = max(workspace1_nbytes, nbytes)
            else:
                workspace2_nbytes = max(workspace2_nbytes, nbytes)

        output_key = "down_output" if self.is_batched() else "output"
        output_shape = buffer_metas[output_key]["shape"]
        elem_size = self.moe_config.in_dtype.itemsize

        return (
            (workspace1_nbytes // elem_size,),
            (workspace2_nbytes // elem_size,),
            output_shape,
        )

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        return self._workspace_shapes(M, topk, activation)

    def prepare_buffers(
        self,
        workspace1: torch.Tensor,
        workspace2: torch.Tensor,
        M: int,
        topk: int,
        activation: MoEActivation,
    ) -> dict[str, torch.Tensor]:
        """Views of the intermediate buffers in the workspaces. The final
        output (`output`, or `down_output` when batched) is supplied by the
        modular kernel, so no view is made for it."""
        buffer_metas, required_buffers = self.get_buffer_metas(M, topk, activation)
        buffers = {}
        for index, name in enumerate(required_buffers[::-1]):
            if index == 0:
                continue
            buffer_meta = buffer_metas[name]
            workspace = workspace1 if index % 2 == 0 else workspace2
            workspace = workspace.view(buffer_meta["dtype"])
            buffers[name] = _resize_cache(workspace, buffer_meta["shape"])

        return buffers

    # Note: apply method is implemented by subclasses following the
    # standard FusedMoEExpertsModular.apply signature

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        if (
            moe_config.activation == MoEActivation.CLAMPED_RELU2_NO_MUL
            and moe_config.moe_backend != "humming"
        ):
            return False, "Humming runs CLAMPED_RELU2_NO_MUL only when requested"
        # Check the gemm type first: the base check warns about activation
        # quantization fallbacks of kernels it accepts.
        if cls._supports_current_device():
            assert hasattr(cls, "humming_gemm_type")
            gemm_type = cls.humming_gemm_type().value.lower()
            preferred_gemm_type = get_humming_moe_gemm_type(moe_config)
            if preferred_gemm_type.lower() != gemm_type:
                return False, (
                    f"preferred gemm type {preferred_gemm_type} != "
                    f"supported gemm type {gemm_type}"
                )
        return mk.FusedMoEExpertsModular.is_supported_config(
            cls,
            moe_config,
            weight_key,
            activation_key,
            activation_format,
        )

    def apply_activation(
        self,
        activation: MoEActivation,
        output: torch.Tensor,
        input: torch.Tensor,
        valid_token_counts: torch.Tensor | None = None,
    ) -> None:
        activation_kwargs: dict[str, Any] = dict(
            activation=activation,
            input=input,
            output=output,
        )
        if valid_token_counts is not None:
            activation_kwargs["valid_token_counts"] = valid_token_counts
        self.activation(**activation_kwargs)


class HummingIndexedExperts(HummingExpertsBase):
    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.PaddedStandard

    @staticmethod
    def humming_gemm_type() -> "HummingGemmType":
        from vllm.utils.humming import GemmType as HummingGemmType

        return HummingGemmType.INDEXED

    def warmup_all_intervals(self, w1: torch.Tensor, w2: torch.Tensor) -> int:
        """Eagerly load every ``valid_shape_m`` interval cubin into the CUDA
        context via tiny 1-token dummy launches (zero persistent VRAM).

        ``HummingKernel.prepare_kernels`` registers all cubins on disk at
        startup, but ``launcher.cpp:get_or_load_kernel`` defers
        ``cuModuleLoadData`` until the first launch hitting each interval.
        Without this warmup, the first ``M=1,788`` (``block_m=48``) or
        ``M=1,342`` (``block_m=32``) prefill chunk pays ``cuModuleLoadData``
        lazily across all 8 ranks inside the MoE overlap side stream.
        """
        if (
            not current_platform.is_cuda()
            or not w1.is_cuda
            or self.is_batched()
            or torch.cuda.is_current_stream_capturing()
        ):
            return 0
        use_fused = bool(
            self._fuse_clamped_relu2_epilogue
            and self.moe_config.activation == MoEActivation.CLAMPED_RELU2_NO_MUL
        )
        w13_comp = (
            self._w13_fused_compute_config_str
            if use_fused and self._w13_fused_compute_config_str is not None
            else self.compute_config_str
        )
        w13_tune = (
            self._w13_fused_tuning_config_str
            if use_fused and self._w13_fused_tuning_config_str is not None
            else self.w13_tuning_config_str
        )
        w2_tune = (
            self._w2_fused_tuning_config_str
            if use_fused and self._w2_fused_tuning_config_str is not None
            else self.w2_tuning_config_str
        )
        key = (
            w1.device.index,
            self.humming_configs["w13"].to_str(),
            w13_comp,
            w13_tune,
            self.humming_configs["w2"].to_str(),
            self.compute_config_str,
            w2_tune,
        )
        if key in _HUMMING_INTERVALS_WARMED:
            return 0

        device = w1.device
        top_k = max(1, int(self.moe_config.experts_per_token))
        dummy_topk = (
            torch.arange(top_k, dtype=torch.int32, device=device)
            .remainder(max(1, int(self.global_num_experts)))
            .unsqueeze(0)
        )
        dummy_x = torch.zeros(
            (1, self._hidden_dim), dtype=self.moe_config.in_dtype, device=device
        )
        out1 = torch.empty(
            (top_k, self._gate_up_dim), dtype=self._c_torch_dtype, device=device
        )
        out2 = torch.empty(
            (top_k, self._hidden_dim), dtype=self._c_torch_dtype, device=device
        )

        if use_fused:
            in1, s1, s1_2 = dummy_x, None, None
        else:
            q1_buf = torch.empty(
                (1, self._gate_up_input_width),
                dtype=self._a_torch_dtype,
                device=device,
            )
            in1, s1, s1_2 = self.process_input(
                "w13", inputs=dummy_x, quanted_input=q1_buf
            )

        align_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        def _align(block_m: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            res = align_cache.get(block_m)
            if res is None:
                res = moe_align_block_size(
                    topk_ids=dummy_topk,
                    block_size=block_m,
                    num_experts=self.global_num_experts,
                    expert_map=None,
                    ignore_invalid_experts=True,
                )
                align_cache[block_m] = res
            return res

        launched = 0
        with torch.inference_mode():
            for lo, hi, cfg in self.w13_tuning_config:
                if hi <= lo:
                    continue
                sample_m = max(1, int(lo) + 1)
                block_m = int(cfg["block_shape"][0])
                sorted_ids, expert_ids, num_tokens_padded = _align(block_m)
                self.humming_forward(
                    "w13",
                    inputs=in1,
                    weight=w1,
                    input_scale=s1,
                    input_scale_2=s1_2,
                    outputs=out1,
                    sorted_ids=sorted_ids,
                    expert_ids=expert_ids,
                    num_tokens_padded=num_tokens_padded,
                    compute_config=w13_comp,
                    tuning_config=w13_tune,
                    valid_shape_m=sample_m,
                    top_k=top_k,
                )
                launched += 1

            if use_fused:
                in2, s2, s2_2 = out1, None, None
            else:
                q2_buf = torch.empty(
                    (top_k, self._down_input_width),
                    dtype=self._down_a_torch_dtype,
                    device=device,
                )
                in2, s2, s2_2 = self.process_input(
                    "w2",
                    inputs=out1,
                    quanted_input=q2_buf,
                    activation=self.moe_config.activation,
                )

            for lo, hi, cfg in self.w2_tuning_config:
                if hi <= lo:
                    continue
                sample_m = max(1, int(lo) + 1)
                block_m = int(cfg["block_shape"][0])
                sorted_ids, expert_ids, num_tokens_padded = _align(block_m)
                self.humming_forward(
                    "w2",
                    inputs=in2,
                    weight=w2,
                    input_scale=s2,
                    input_scale_2=s2_2,
                    outputs=out2,
                    sorted_ids=sorted_ids,
                    expert_ids=expert_ids,
                    num_tokens_padded=num_tokens_padded,
                    compute_config=self.compute_config_str,
                    tuning_config=w2_tune,
                    valid_shape_m=sample_m,
                    top_k=1,
                )
                launched += 1

        _HUMMING_INTERVALS_WARMED.add(key)
        return launched

    def prepare_humming_moe_kwargs(
        self,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
    ) -> tuple[dict[str, Any], dict[str, Any], torch.Tensor | None]:
        valid_shape_m = self.estimate_local_valid_shape_m(topk_ids)

        moe_block_size = None
        for min_shape_m, max_shape_m, config in self.w13_tuning_config:
            if valid_shape_m > min_shape_m and valid_shape_m <= max_shape_m:
                moe_block_size = config["block_shape"][0]
                break

        if moe_block_size is None:
            logger.warning_once(
                "No tuning config found for shape %s, using default block_size=64",
                valid_shape_m,
            )
            moe_block_size = 64

        use_scatter = False
        if expert_map is not None:
            num_sms = num_compute_units(topk_ids.get_device())
            use_scatter = topk_ids.numel() > 2 * num_sms

        # When DeepEP-v2 deferred globalization, fuse globalize + align + sort
        # into one launch (topk_ids globalized in place); else align only.
        rank_expert_offset = (
            expert_tokens_meta.rank_expert_offset
            if expert_tokens_meta is not None
            else None
        )
        psum = (
            expert_tokens_meta.psum_recv_per_rank
            if expert_tokens_meta is not None
            else None
        )
        use_fast_align = (
            self._use_fast_moe_align
            and expert_map is None
            and not use_scatter
            and topk_ids.is_cuda
            and topk_ids.dtype == torch.int32
            and topk_ids.is_contiguous()
            and topk_ids.numel() <= 256
            and self.global_num_experts <= 512
        )
        if (
            current_platform.is_cuda()
            and rank_expert_offset is not None
            and psum is not None
        ):
            alignment = fused_globalize_align_block_size(
                recv_topk_idx=topk_ids,
                psum_recv_per_rank=psum,
                rank_expert_offset=rank_expert_offset,
                global_num_experts=self.global_num_experts,
                local_num_experts=self.num_experts,
                block_size=moe_block_size,
                return_scatter_idx=use_scatter,
            )
            _, sorted_ids, expert_ids, num_tokens_padded = alignment[:4]
            scatter_idx = alignment[4] if use_scatter else None
        elif use_fast_align:
            from vllm.model_executor.layers.fused_moe.ml5_fast_moe_align import (
                ml5_fast_moe_align_block_size,
            )

            sorted_ids, expert_ids, num_tokens_padded = ml5_fast_moe_align_block_size(
                topk_ids=topk_ids,
                block_size=moe_block_size,
                num_experts=self.global_num_experts,
            )
            scatter_idx = None
        else:
            alignment = moe_align_block_size(
                topk_ids=topk_ids,
                block_size=moe_block_size,
                num_experts=self.global_num_experts,
                expert_map=expert_map,
                ignore_invalid_experts=True,
                return_scatter_idx=use_scatter,
            )
            sorted_ids, expert_ids, num_tokens_padded = alignment[:3]
            scatter_idx = alignment[3] if len(alignment) == 4 else None

        moe_common_kwargs = {
            "sorted_ids": sorted_ids,
            "expert_ids": expert_ids,
            "num_tokens_padded": num_tokens_padded,
            "compute_config": self.compute_config_str,
            "valid_shape_m": valid_shape_m,
        }

        top_k = topk_ids.size(1)
        moe_kwargs1 = {"top_k": top_k, "tuning_config": self.w13_tuning_config_str}
        moe_kwargs2 = {"top_k": 1, "tuning_config": self.w2_tuning_config_str}
        moe_kwargs1.update(moe_common_kwargs)
        moe_kwargs2.update(moe_common_kwargs)

        w2_block_size = 64
        for lower, upper, config in self.w2_tuning_config:
            if lower < valid_shape_m <= upper:
                w2_block_size = config["block_shape"][0]
                break
        if w2_block_size != moe_block_size:
            if use_fast_align:
                from vllm.model_executor.layers.fused_moe.ml5_fast_moe_align import (
                    ml5_fast_moe_align_block_size,
                )

                sorted_ids2, expert_ids2, num_tokens_padded2 = (
                    ml5_fast_moe_align_block_size(
                        topk_ids=topk_ids,
                        block_size=w2_block_size,
                        num_experts=self.global_num_experts,
                    )
                )
            else:
                sorted_ids2, expert_ids2, num_tokens_padded2 = moe_align_block_size(
                    topk_ids=topk_ids,
                    block_size=w2_block_size,
                    num_experts=self.global_num_experts,
                    expert_map=expert_map,
                    ignore_invalid_experts=True,
                )
            moe_kwargs2.update(
                sorted_ids=sorted_ids2,
                expert_ids=expert_ids2,
                num_tokens_padded=num_tokens_padded2,
            )

        return moe_kwargs1, moe_kwargs2, scatter_idx

    def _check_sm121_fast_paths(
        self,
        *,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        valid_tokens: torch.Tensor | None,
        output_dtype: torch.dtype,
        output_hidden_dim: int,
        output_is_contiguous: bool = True,
    ) -> tuple[bool, bool]:
        """Return `(use_sm121_w1, can_use_w2_zero_skip)` with identical guards
        shared between `apply()`, `needs_moe_align()`, and `run_w1_stage()`."""
        m_tokens = topk_ids.size(0)
        top_k = topk_ids.size(1)
        w1_scale = self.quant_config.w1_scale
        use_sm121_w1 = (
            self._use_sm121_mxfp4_w1
            and 0 < m_tokens <= 8
            and m_tokens * top_k <= 128
            and a1q_scale is None
            and expert_map is None
            and valid_tokens is None
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
            and topk_ids.is_cuda
            and topk_ids.dtype == torch.int32
            and topk_ids.is_contiguous()
            and w1.is_cuda
            and w1.is_contiguous()
            and w1_scale is not None
            and w1_scale.is_cuda
            and w1_scale.is_contiguous()
            and hidden_states.shape[-1] == self._sm121_w1_k
            and w1.ndim == 3
            and w1.shape[1] == (self._sm121_w1_k // 16)
            and w1.shape[2] == (self._sm121_w1_padded_n * 2)
            and w1_scale.ndim == 3
            and w1_scale.shape[1] == (self._sm121_w1_k // 32)
            and w1_scale.shape[2] == self._sm121_w1_padded_n
        )
        can_use_w2_zero_skip = (
            self._use_w2_zero_skip
            and 0 < m_tokens <= 8
            and m_tokens * top_k <= 128
            and expert_map is None
            and valid_tokens is None
            and not self._uses_post_gemm2_hook(m_tokens)
            and output_dtype == torch.bfloat16
            and output_is_contiguous
            and self.quant_config.w2_col is not None
            and self.quant_config.w2_scale_col is not None
            and self.quant_config.w2_col.ndim == 4
            and self._down_input_width == self.quant_config.w2_col.shape[2]
            and (output_hidden_dim + 255) // 256 == self.quant_config.w2_col.shape[1]
        )
        return use_sm121_w1, can_use_w2_zero_skip

    def needs_moe_align(
        self,
        *,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        output_dtype: torch.dtype,
        output_hidden_dim: int,
    ) -> bool:
        """Whether `run_w1_stage` / `run_w2_stage` needs `moe_align_block_size`."""
        use_sm121_w1, can_use_w2_zero_skip = self._check_sm121_fast_paths(
            hidden_states=hidden_states.view(-1, hidden_states.size(-1)),
            w1=w1,
            topk_ids=topk_ids,
            expert_map=expert_map,
            a1q_scale=a1q_scale,
            valid_tokens=None,
            output_dtype=output_dtype,
            output_hidden_dim=output_hidden_dim,
            output_is_contiguous=True,
        )
        return not (use_sm121_w1 and can_use_w2_zero_skip)

    def run_w1_stage(
        self,
        *,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        output_dtype: torch.dtype,
        output_hidden_dim: int,
        output_is_contiguous: bool = True,
        precomputed_moe_kwargs: tuple[
            dict[str, Any], dict[str, Any], torch.Tensor | None
        ]
        | None = None,
    ) -> dict[str, Any]:
        """Run `w1` (and activation / input processing for `w2`) on the current
        stream and return a self-contained state dict for `run_w2_stage`.

        Produces bit-identical intermediates to `apply()` so `run_w2_stage()`
        can overlap on a side stream with `roce_wide_residual_finish` on `cur`.
        """
        hidden_states = hidden_states.view(-1, hidden_states.size(-1))
        m_tokens = topk_ids.size(0)
        top_k = topk_ids.size(1)
        buffers = self.prepare_buffers(
            workspace13,
            workspace2,
            m_tokens,
            top_k,
            activation,
        )

        valid_tokens = None
        if expert_tokens_meta and expert_tokens_meta.psum_recv_per_rank is not None:
            valid_tokens = expert_tokens_meta.psum_recv_per_rank[-1:]

        w1_scale = self.quant_config.w1_scale
        use_sm121_w1, can_use_w2_zero_skip = self._check_sm121_fast_paths(
            hidden_states=hidden_states,
            w1=w1,
            topk_ids=topk_ids,
            expert_map=expert_map,
            a1q_scale=a1q_scale,
            valid_tokens=valid_tokens,
            output_dtype=output_dtype,
            output_hidden_dim=output_hidden_dim,
            output_is_contiguous=output_is_contiguous,
        )

        # When BOTH custom w1 and w2_zero_skip execute on M <= 8, neither needs
        # moe_align_block_size (~2.0 us/layer saved on top of w1/w2 speedups).
        if use_sm121_w1 and can_use_w2_zero_skip:
            can_run_fused = (
                self._fuse_clamped_relu2_epilogue
                and self._sm121_w1_clamp_limit > 0.0
                and activation == MoEActivation.CLAMPED_RELU2_NO_MUL
                and hidden_states.untyped_storage().data_ptr()
                != workspace13.untyped_storage().data_ptr()
            )
            if can_run_fused:
                activated_down_input = buffers["quanted_down_input"]
                torch.ops.vllm.ml5_sm121_mxfp4_w1_gemv(
                    hidden_states,
                    w1,
                    w1_scale,
                    topk_ids,
                    activated_down_input,
                    self._sm121_w1_padded_n,
                    self._sm121_w1_use_native_dequant,
                    self._sm121_w1_clamp_limit,
                )
                if self._record_w2_sparsity:
                    from vllm.models.mistral.mistral_large5.nvidia.w2_sparsity_counter import (
                        record_routed_w2_sparsity,
                    )

                    record_routed_w2_sparsity(
                        self.quant_config.layer_name or f"humming_moe.{id(self)}",
                        activated_down_input,
                        topk_ids,
                    )
                return {
                    "mode": "w2_zero_skip",
                    "w2_input": activated_down_input,
                    "workspace13": workspace13,
                    "workspace2": workspace2,
                }
            if (
                hidden_states.untyped_storage().data_ptr()
                != workspace2.untyped_storage().data_ptr()
            ):
                torch.ops.vllm.ml5_sm121_mxfp4_w1_gemv(
                    hidden_states,
                    w1,
                    w1_scale,
                    topk_ids,
                    buffers["gate_up_output"],
                    self._sm121_w1_padded_n,
                    self._sm121_w1_use_native_dequant,
                    0.0,
                )
                inputs, input_scale, _ = self.process_input(
                    "w2",
                    inputs=buffers["gate_up_output"],
                    quanted_input=buffers["quanted_down_input"],
                    activation=activation,
                    scatter_idx=None,
                )
                if input_scale is None and inputs.dtype == torch.bfloat16:
                    if self._record_w2_sparsity:
                        from vllm.models.mistral.mistral_large5.nvidia.w2_sparsity_counter import (
                            record_routed_w2_sparsity,
                        )

                        record_routed_w2_sparsity(
                            self.quant_config.layer_name or f"humming_moe.{id(self)}",
                            inputs,
                            topk_ids,
                        )
                    return {
                        "mode": "w2_zero_skip",
                        "w2_input": inputs,
                        "workspace13": workspace13,
                        "workspace2": workspace2,
                    }

        if precomputed_moe_kwargs is not None:
            moe_kwargs1_src, moe_kwargs2_src, scatter_idx = precomputed_moe_kwargs
            moe_kwargs1 = dict(moe_kwargs1_src)
            moe_kwargs2 = dict(moe_kwargs2_src)
        else:
            moe_kwargs1, moe_kwargs2, scatter_idx = self.prepare_humming_moe_kwargs(
                topk_ids=topk_ids,
                expert_map=expert_map,
                expert_tokens_meta=expert_tokens_meta,
            )

        can_run_fused = (
            self._fuse_clamped_relu2_epilogue
            and a1q_scale is None
            and scatter_idx is None
            and activation == MoEActivation.CLAMPED_RELU2_NO_MUL
            and hidden_states.untyped_storage().data_ptr()
            != workspace13.untyped_storage().data_ptr()
        )
        if can_run_fused:
            # Write fused w13+activation output directly into quanted_down_input
            # (workspace13), keeping it disjoint from hidden_states and from
            # down_output (workspace2) written by w2.
            moe_kwargs1["compute_config"] = self._w13_fused_compute_config_str
            moe_kwargs1["tuning_config"] = self._w13_fused_tuning_config_str
            moe_kwargs2["tuning_config"] = self._w2_fused_tuning_config_str
            activated_down_input = buffers["quanted_down_input"]
            if use_sm121_w1 and self._sm121_w1_clamp_limit > 0.0:
                torch.ops.vllm.ml5_sm121_mxfp4_w1_gemv(
                    hidden_states,
                    w1,
                    w1_scale,
                    topk_ids,
                    activated_down_input,
                    self._sm121_w1_padded_n,
                    self._sm121_w1_use_native_dequant,
                    self._sm121_w1_clamp_limit,
                )
            else:
                self.humming_forward(
                    "w13",
                    inputs=hidden_states,
                    weight=w1,
                    input_scale=None,
                    input_scale_2=None,
                    outputs=activated_down_input,
                    **moe_kwargs1,
                )
            if self._record_w2_sparsity:
                from vllm.models.mistral.mistral_large5.nvidia.w2_sparsity_counter import (
                    record_routed_w2_sparsity,
                )

                record_routed_w2_sparsity(
                    self.quant_config.layer_name or f"humming_moe.{id(self)}",
                    activated_down_input,
                    topk_ids,
                )
            if (
                can_use_w2_zero_skip
                and activated_down_input.dtype == torch.bfloat16
                and activated_down_input.shape[-1] == self.quant_config.w2_col.shape[2]
            ):
                return {
                    "mode": "w2_zero_skip",
                    "w2_input": activated_down_input,
                    "workspace13": workspace13,
                    "workspace2": workspace2,
                }
            return {
                "mode": "humming_w2",
                "w2_input": activated_down_input,
                "input_scale": None,
                "input_scale_2": None,
                "down_output": buffers["down_output"],
                "hidden_dim": hidden_states.size(-1),
                "moe_kwargs2": moe_kwargs2,
                "workspace13": workspace13,
                "workspace2": workspace2,
                "valid_tokens": valid_tokens,
            }

        if (
            use_sm121_w1
            and scatter_idx is None
            and hidden_states.untyped_storage().data_ptr()
            != workspace2.untyped_storage().data_ptr()
        ):
            torch.ops.vllm.ml5_sm121_mxfp4_w1_gemv(
                hidden_states,
                w1,
                w1_scale,
                topk_ids,
                buffers["gate_up_output"],
                self._sm121_w1_padded_n,
                self._sm121_w1_use_native_dequant,
                0.0,
            )
        else:
            inputs, input_scale, input_scale_2 = self.process_input(
                "w13",
                inputs=hidden_states,
                input_scale=a1q_scale,
                quanted_input=buffers.get("quanted_gate_up_input", None),
            )
            self.humming_forward(
                "w13",
                inputs=inputs,
                weight=w1,
                input_scale=input_scale,
                input_scale_2=input_scale_2,
                outputs=buffers["gate_up_output"],
                **moe_kwargs1,
            )

        inputs, input_scale, input_scale_2 = self.process_input(
            "w2",
            inputs=buffers["gate_up_output"],
            quanted_input=buffers["quanted_down_input"],
            activation=activation,
            scatter_idx=scatter_idx,
        )
        if self._record_w2_sparsity and input_scale is None:
            from vllm.models.mistral.mistral_large5.nvidia.w2_sparsity_counter import (
                record_routed_w2_sparsity,
            )

            record_routed_w2_sparsity(
                self.quant_config.layer_name or f"humming_moe.{id(self)}",
                inputs,
                topk_ids,
            )
        if (
            can_use_w2_zero_skip
            and input_scale is None
            and scatter_idx is None
            and inputs.dtype == torch.bfloat16
            and inputs.shape[-1] == self.quant_config.w2_col.shape[2]
        ):
            return {
                "mode": "w2_zero_skip",
                "w2_input": inputs,
                "workspace13": workspace13,
                "workspace2": workspace2,
            }
        return {
            "mode": "humming_w2",
            "w2_input": inputs,
            "input_scale": input_scale,
            "input_scale_2": input_scale_2,
            "down_output": buffers["down_output"],
            "hidden_dim": hidden_states.size(-1),
            "moe_kwargs2": moe_kwargs2,
            "workspace13": workspace13,
            "workspace2": workspace2,
            "valid_tokens": valid_tokens,
        }

    def record_w2_state_streams(
        self, w2_state: dict[str, Any], stream: torch.cuda.Stream
    ) -> None:
        """Record `stream` on every tensor read/written by `run_w2_stage` so
        PyTorch's caching allocator and CUDA graph pool keep them alive."""
        for key in (
            "w2_input",
            "workspace13",
            "workspace2",
            "input_scale",
            "input_scale_2",
            "down_output",
            "valid_tokens",
        ):
            val = w2_state.get(key)
            if isinstance(val, torch.Tensor):
                val.record_stream(stream)
        moe_kwargs2 = w2_state.get("moe_kwargs2")
        if isinstance(moe_kwargs2, dict):
            for val in moe_kwargs2.values():
                if isinstance(val, torch.Tensor):
                    val.record_stream(stream)
            if isinstance(self.locks, torch.Tensor):
                self.locks.record_stream(stream)

    def run_w2_stage(
        self,
        *,
        w2_state: dict[str, Any],
        output: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
    ) -> None:
        """Run `w2` + top-k weighted reduction on the current stream (may be a
        side stream overlapped with `roce_wide_residual_finish` on `cur`)."""
        mode = w2_state["mode"]
        if mode == "w2_zero_skip":
            torch.ops.vllm.ml5_mxfp4_w2_zero_skip(
                w2_state["w2_input"],
                self.quant_config.w2_col,
                self.quant_config.w2_scale_col,
                topk_ids,
                topk_weights,
                output,
            )
            return
        assert mode == "humming_w2", f"Unexpected w2_state mode {mode!r}"
        down_output = w2_state["down_output"]
        self.humming_forward(
            "w2",
            inputs=w2_state["w2_input"],
            weight=w2,
            input_scale=w2_state["input_scale"],
            input_scale_2=w2_state["input_scale_2"],
            outputs=down_output.view(-1, w2_state["hidden_dim"]),
            **w2_state["moe_kwargs2"],
        )
        valid_tokens = w2_state["valid_tokens"]
        if self._uses_post_gemm2_hook(topk_ids.size(0)):
            if valid_tokens is not None:
                raise NotImplementedError(
                    "post_gemm2_hook does not support deferred-globalization dispatch."
                )
            self._run_post_gemm2_hook(
                route_major_moe_output(
                    down_output, topk_weights, topk_ids, expert_map
                ),
                output,
            )
            return
        moe_fused_mul_sum(
            inputs=down_output.view(*topk_ids.shape, -1),
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_map=expert_map,
            outputs=output,
            num_valid_tokens=valid_tokens,
        )

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        """Standard apply implementation for Humming indexed experts.

        Note: Humming kernels handle weights internally through the layer
        object, so w1, w2, a2_scale are unused. a1q_scale is None on the usual
        path (Humming quantizes the w13 input itself); for block-FP8 activations
        it carries the scale computed before dispatch, which is forwarded to
        process_input so Humming skips the redundant w13 quantization. The
        output is written into the `output` tensor the modular kernel supplies.
        """
        assert not apply_router_weight_on_input
        w2_state = self.run_w1_stage(
            hidden_states=hidden_states,
            w1=w1,
            topk_ids=topk_ids,
            activation=activation,
            expert_map=expert_map,
            a1q_scale=a1q_scale,
            workspace13=workspace13,
            workspace2=workspace2,
            expert_tokens_meta=expert_tokens_meta,
            output_dtype=output.dtype,
            output_hidden_dim=output.shape[-1],
            output_is_contiguous=output.is_contiguous(),
        )
        self.run_w2_stage(
            w2_state=w2_state,
            output=output,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_map=expert_map,
        )


class HummingGroupedExperts(HummingExpertsBase):
    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.PaddedStandard

    @staticmethod
    def humming_gemm_type() -> "HummingGemmType":
        from vllm.utils.humming import GemmType as HummingGemmType

        return HummingGemmType.GROUPED_CONTIGUOUS

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        """Standard apply implementation for Humming grouped experts.

        Note: Humming kernels handle weights internally through the layer
        object, so w1, w2, a2_scale are unused. a1q_scale is None on the usual
        path (Humming quantizes the w13 input itself); for block-FP8 activations
        it carries the scale computed before dispatch. It is permuted alongside
        the tokens by moe_permute and forwarded to may_quant_input so Humming
        skips the redundant w13 quantization. The output is written into the
        `output` tensor the modular kernel supplies.
        """
        assert not apply_router_weight_on_input

        valid_shape_m = self.estimate_local_valid_shape_m(topk_ids)

        buffers = self.prepare_buffers(
            workspace13,
            workspace2,
            topk_ids.size(0),
            topk_ids.size(1),
            activation,
        )

        scratch = self._get_permute_scratch()
        if a1q_scale is None:
            assert scratch is not None
            scatter_metadata = moe_prepare_scatter(topk_ids, expert_map, scratch)
            expert_offsets, scatter_idx = scatter_metadata
            inv_perm = scatter_idx.flatten()
            # Bound the dynamic input quantization to the valid routes. Rows
            # past expert_offsets[-1] belong to non-local experts or to invalid
            # routes (e.g. -1 for padding tokens), with or without expert_map.
            num_valid_tokens = expert_offsets[-1:]
        else:
            # Prequantized inputs skip w13 quantization, so its buffer is free
            # to hold the permuted hidden states.
            permuted_hidden_states = buffers["quanted_gate_up_input"]
            assert permuted_hidden_states.dtype == hidden_states.dtype
            hidden_states, a1q_scale, expert_offsets, inv_perm, _ = moe_permute(
                hidden_states=hidden_states,
                a1q_scale=a1q_scale,
                topk_ids=topk_ids,
                n_expert=global_num_experts,
                n_local_expert=self.num_experts,
                expert_map=expert_map,
                permuted_hidden_states=permuted_hidden_states,
                scratch=scratch,
            )
            scatter_idx = None
            num_valid_tokens = None

        inputs, input_scale, input_scale_2 = self.process_input(
            "w13",
            inputs=hidden_states,
            input_scale=a1q_scale,
            quanted_input=buffers.get("quanted_gate_up_input", None),
            scatter_idx=scatter_idx,
            num_valid_tokens=num_valid_tokens,
        )

        self.humming_forward(
            "w13",
            inputs=inputs,
            weight=w1,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=buffers["gate_up_output"],
            valid_shape_m=valid_shape_m,
            expert_layout=expert_offsets,
            compute_config=self.compute_config_str,
            tuning_config=self.w13_tuning_config_str,
        )

        inputs, input_scale, input_scale_2 = self.process_input(
            "w2",
            inputs=buffers["gate_up_output"],
            quanted_input=buffers["quanted_down_input"],
            activation=activation,
            num_valid_tokens=expert_offsets[-1:],
        )

        self.humming_forward(
            "w2",
            inputs=inputs,
            weight=w2,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=buffers["down_output"],
            valid_shape_m=valid_shape_m,
            expert_layout=expert_offsets,
            compute_config=self.compute_config_str,
            tuning_config=self.w2_tuning_config_str,
        )

        if self._uses_post_gemm2_hook(topk_ids.size(0)):
            self._run_post_gemm2_hook(
                permuted_moe_output(
                    buffers["down_output"], topk_weights, topk_ids, expert_map, inv_perm
                ),
                output,
            )
            return

        moe_unpermute(
            out=output,
            permuted_hidden_states=buffers["down_output"].view(*topk_ids.shape, -1),
            topk_weights=topk_weights,
            inv_permuted_idx=inv_perm,
            expert_first_token_offset=expert_offsets,
        )


class BatchedHummingGroupedExperts(HummingExpertsBase):
    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceDelegate()

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.BatchedExperts

    @staticmethod
    def humming_gemm_type() -> "HummingGemmType":
        from vllm.utils.humming import GemmType as HummingGemmType

        return HummingGemmType.GROUPED_MASKED

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        """Standard apply implementation for Humming batched grouped experts.

        Note: Humming kernels handle weights internally through the layer
        object, so w1, w2, a2_scale are unused. a1q_scale is None on the usual
        path (Humming quantizes the w13 input itself); for block-FP8 activations
        it carries the scale computed before dispatch, which is forwarded to
        process_input so Humming skips the redundant w13 quantization. The
        output is written into the `output` tensor the modular kernel supplies.
        """
        assert not apply_router_weight_on_input
        assert expert_tokens_meta is not None

        hidden_states = hidden_states.view(-1, hidden_states.size(-1))
        # Keep the (batched) block-FP8 scale row-aligned with the flattened
        # [num_experts * max_tokens, K] hidden states above.
        if a1q_scale is not None and a1q_scale.dim() == 3:
            a1q_scale = a1q_scale.view(-1, a1q_scale.size(-1))
        valid_shape_m = self.estimate_local_valid_shape_m(topk_ids)
        expert_num_tokens = expert_tokens_meta.expert_num_tokens

        buffers = self.prepare_buffers(
            workspace13,
            workspace2,
            topk_ids.size(0),
            topk_ids.size(1),
            activation,
        )

        inputs, input_scale, input_scale_2 = self.process_input(
            "w13",
            inputs=hidden_states,
            input_scale=a1q_scale,
            quanted_input=buffers.get("quanted_gate_up_input", None),
            expert_tokens=expert_num_tokens,
        )

        self.humming_forward(
            "w13",
            inputs=inputs,
            weight=w1,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=buffers["gate_up_output"],
            valid_shape_m=valid_shape_m,
            expert_layout=expert_num_tokens,
            compute_config=self.compute_config_str,
            tuning_config=self.w13_tuning_config_str,
        )

        inputs, input_scale, input_scale_2 = self.process_input(
            "w2",
            inputs=buffers["gate_up_output"],
            quanted_input=buffers["quanted_down_input"],
            expert_tokens=expert_num_tokens,
            activation=activation,
        )

        self.humming_forward(
            "w2",
            inputs=inputs,
            weight=w2,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=output.view(-1, hidden_states.size(-1)),
            valid_shape_m=valid_shape_m,
            expert_layout=expert_num_tokens,
            compute_config=self.compute_config_str,
            tuning_config=self.w2_tuning_config_str,
        )
