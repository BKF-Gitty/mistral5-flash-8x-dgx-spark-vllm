# SPDX-License-Identifier: Apache-2.0
"""Opt-in SM121 (GB10) zero-copy MXFP4 MoE w1 decode kernel (M <= 8).

Enabled via ``VLLM_MISTRAL5_SM121_MXFP4_EXPERT_GEMV=1`` (default OFF).
Prefill (``M > 8``) stays on Humming.

Reads Humming's already-resident repacked ``w13_weight`` and
``w13_weight_scale`` directly in place (``+0.00 GiB`` extra VRAM), supports
both ``use_native_dequant=False`` (``interleave_mode=3``) and
``use_native_dequant=True`` (CUDA >= 13.2 native ``cvt.rn.bf16x2.e2m1x2``),
fuses exact Mistral 5 ``clamped_relu2`` (or identity BF16 when unfused) into
a single deterministic CUDA-graph-safe launch, and skips
``moe_align_block_size`` completely when paired with
``VLLM_MISTRAL5_MOE_W2_ZERO_SKIP=1``.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
import time
from pathlib import Path

import torch

from vllm.logger import init_logger
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

ENV_SM121_MXFP4_EXPERT_GEMV = "VLLM_MISTRAL5_SM121_MXFP4_EXPERT_GEMV"
ENV_SM121_MXFP4_W1_VARIANT = "VLLM_MISTRAL5_SM121_MXFP4_W1_VARIANT"
_FALSY = frozenset(("", "0", "false", "no", "off"))

_MAX_M = 8
_MAX_PAIRS = 128

_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_AVAILABLE: bool | None = None
_NUM_SMS_CACHE: dict[int, int] = {}


def is_sm121_mxfp4_expert_gemv_enabled() -> bool:
    """Whether ``VLLM_MISTRAL5_SM121_MXFP4_EXPERT_GEMV=1`` is enabled (default OFF)."""
    raw = os.getenv(ENV_SM121_MXFP4_EXPERT_GEMV)
    if raw is None:
        return False
    return raw.strip().lower() not in _FALSY


def _get_variant(variant: int | None = None) -> int:
    if variant is not None:
        return int(variant)
    raw = os.getenv(ENV_SM121_MXFP4_W1_VARIANT)
    if raw is None or not raw.strip():
        return 0
    try:
        v = int(raw.strip())
    except ValueError:
        return 0
    return v if 0 <= v <= 6 else 0


def _cache_dir() -> Path:
    env_dir = os.getenv("VLLM_MISTRAL5_SM121_MXFP4_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    if os.path.isdir("/cache") and os.access("/cache", os.W_OK):
        return Path("/cache/vllm/sm121_mxfp4_expert_gemv")
    return Path.home() / ".cache" / "vllm" / "sm121_mxfp4_expert_gemv"


def _cuda_arch_flag() -> str:
    major, minor = torch.cuda.get_device_capability()
    suffix = "a" if major >= 9 else ""
    return f"sm_{major}{minor}{suffix}"


def _get_num_sms(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sms = _NUM_SMS_CACHE.get(idx)
    if sms is None:
        sms = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _NUM_SMS_CACHE[idx] = sms
    return sms


def _load_library() -> ctypes.CDLL:
    cu_path = Path(__file__).with_name("_sm121_mxfp4_expert_gemv.cu")
    if not cu_path.is_file():
        raise FileNotFoundError(f"Missing CUDA source: {cu_path}")
    arch = _cuda_arch_flag()
    src_hash = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:16]
    key = f"{arch}_{src_hash}"
    cached = _LIB_CACHE.get(key)
    if cached is not None:
        return cached

    out_dir = _cache_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / f"sm121_mxfp4_expert_gemv_{key}.so"
    if not so_path.is_file():
        t0 = time.perf_counter()
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".sm121_mxfp4_expert_gemv_{key}_", suffix=".so", dir=str(out_dir)
        )
        os.close(fd)
        try:
            # No --use_fast_math: preserve exact IEEE FP32 accumulation & BF16 subnormals.
            cmd = [
                "nvcc",
                "-O3",
                f"-arch={arch}",
                "--compiler-options",
                "-fPIC",
                "-shared",
                str(cu_path),
                "-o",
                tmp_name,
            ]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            os.replace(tmp_name, so_path)
            logger.info(
                "ML5 SM121 MXFP4 expert w1 extension compiled in %.2fs (%s)",
                time.perf_counter() - t0,
                so_path.name,
            )
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    lib = ctypes.CDLL(str(so_path))
    i32 = ctypes.c_int
    f32 = ctypes.c_float
    u64 = ctypes.c_uint64

    lib.ml5_sm121_mxfp4_w1_gemv.restype = i32
    lib.ml5_sm121_mxfp4_w1_gemv.argtypes = [
        i32,  # M
        i32,  # top_k
        i32,  # num_experts
        i32,  # N
        i32,  # padded_N
        i32,  # K
        i32,  # use_native_dequant
        i32,  # fuse_clamped_relu2
        f32,  # clamp_limit
        i32,  # variant
        i32,  # num_sms
        u64,  # x_ptr
        u64,  # w_ptr
        u64,  # s_ptr
        u64,  # topk_ids_ptr
        u64,  # y_ptr
        u64,  # stream_ptr
    ]

    _LIB_CACHE[key] = lib
    return lib


def warmup_sm121_mxfp4_expert_gemv() -> bool:
    """Eagerly compile/load the CUDA library before CUDA graph capture."""
    global _AVAILABLE
    if _AVAILABLE is not None:
        return _AVAILABLE
    if not torch.cuda.is_available():
        _AVAILABLE = False
        return False
    try:
        major, _minor = torch.cuda.get_device_capability()
        if major < 8:
            _AVAILABLE = False
            return False
        _load_library()
        _get_num_sms(torch.device("cuda"))
        _AVAILABLE = True
    except Exception as exc:  # noqa: BLE001
        logger.warning("ML5 SM121 MXFP4 expert w1 kernel unavailable: %s", exc)
        _AVAILABLE = False
    return _AVAILABLE


def run_sm121_mxfp4_w1_gemv(
    hidden_states: torch.Tensor,
    w1_humming: torch.Tensor,
    w1_scale_humming: torch.Tensor,
    topk_ids: torch.Tensor,
    output: torch.Tensor,
    *,
    padded_n: int,
    use_native_dequant: bool,
    clamp_limit: float = 0.0,
    variant: int | None = None,
) -> None:
    """Execute the single-launch zero-copy SM121 MXFP4 MoE w1 GEMV.

    Args:
        hidden_states:    ``bf16[M, K]`` contiguous CUDA tensor (``1 <= M <= 8``).
        w1_humming:       Humming repacked ``int32[E, K//16, padded_N*2]`` CUDA tensor.
        w1_scale_humming: Humming permuted ``uint8/e8m0[E, K//32, padded_N]`` CUDA tensor.
        topk_ids:         ``int32[M, top_k]`` contiguous CUDA tensor (``<0`` = padding).
        output:           ``bf16[M * top_k, N]`` contiguous CUDA tensor (written in place).
        padded_n:         Humming ``shape_n`` (multiple of 64, ``>= N``).
        use_native_dequant: Matches ``w13_humming_config.use_native_dequant``.
        clamp_limit:      ``> 0`` fuses exact ``clamped_relu2(limit)``; ``<= 0`` writes
                          unfused BF16 output.
        variant:          Optional kernel variant override (``0=auto, 1..6``).
    """
    m, k = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    top_k = int(topk_ids.shape[1])
    num_experts = int(w1_humming.shape[0])
    n = int(output.shape[1])
    p = m * top_k

    if m <= 0 or m > _MAX_M or top_k <= 0 or p > _MAX_PAIRS:
        raise ValueError(
            f"Unsupported decode batch for SM121 MXFP4 w1: M={m}, top_k={top_k}"
        )
    if (k & 31) != 0 or (n & 7) != 0 or padded_n < n or (padded_n & 63) != 0:
        raise ValueError(
            f"Unsupported shape for SM121 MXFP4 w1: N={n}, padded_N={padded_n}, K={k}"
        )
    if (
        w1_humming.ndim != 3
        or w1_humming.element_size() != 4
        or tuple(w1_humming.shape) != (num_experts, k // 16, padded_n * 2)
    ):
        raise ValueError(
            f"Unexpected Humming w13_weight shape/dtype: {tuple(w1_humming.shape)} "
            f"(itemsize={w1_humming.element_size()}), expected "
            f"({num_experts}, {k // 16}, {padded_n * 2}) itemsize=4"
        )
    if (
        w1_scale_humming.ndim != 3
        or w1_scale_humming.element_size() != 1
        or tuple(w1_scale_humming.shape) != (num_experts, k // 32, padded_n)
    ):
        raise ValueError(
            f"Unexpected Humming w13_weight_scale shape/dtype: "
            f"{tuple(w1_scale_humming.shape)} "
            f"(itemsize={w1_scale_humming.element_size()}), expected "
            f"({num_experts}, {k // 32}, {padded_n}) itemsize=1"
        )
    if tuple(output.shape) != (p, n):
        raise ValueError(
            f"Unexpected output shape: {tuple(output.shape)}, expected ({p}, {n})"
        )

    lib = _load_library()
    dev = hidden_states.device
    stream_ptr = torch.cuda.current_stream(dev).cuda_stream
    fuse = 1 if clamp_limit > 0.0 else 0
    rc = lib.ml5_sm121_mxfp4_w1_gemv(
        m,
        top_k,
        num_experts,
        n,
        int(padded_n),
        k,
        1 if use_native_dequant else 0,
        fuse,
        float(clamp_limit) if fuse else 0.0,
        _get_variant(variant),
        _get_num_sms(dev),
        hidden_states.data_ptr(),
        w1_humming.data_ptr(),
        w1_scale_humming.data_ptr(),
        topk_ids.data_ptr(),
        output.data_ptr(),
        stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(f"ml5_sm121_mxfp4_w1_gemv failed with cudaError={rc}")


def _ml5_sm121_mxfp4_w1_gemv_impl(
    hidden_states: torch.Tensor,
    w1_humming: torch.Tensor,
    w1_scale_humming: torch.Tensor,
    topk_ids: torch.Tensor,
    output: torch.Tensor,
    padded_n: int,
    use_native_dequant: bool,
    clamp_limit: float,
) -> None:
    run_sm121_mxfp4_w1_gemv(
        hidden_states,
        w1_humming,
        w1_scale_humming,
        topk_ids,
        output,
        padded_n=padded_n,
        use_native_dequant=use_native_dequant,
        clamp_limit=clamp_limit,
    )


def _ml5_sm121_mxfp4_w1_gemv_fake(
    hidden_states: torch.Tensor,
    w1_humming: torch.Tensor,
    w1_scale_humming: torch.Tensor,
    topk_ids: torch.Tensor,
    output: torch.Tensor,
    padded_n: int,
    use_native_dequant: bool,
    clamp_limit: float,
) -> None:
    return None


direct_register_custom_op(
    op_name="ml5_sm121_mxfp4_w1_gemv",
    op_func=_ml5_sm121_mxfp4_w1_gemv_impl,
    mutates_args=["output"],
    fake_impl=_ml5_sm121_mxfp4_w1_gemv_fake,
)
