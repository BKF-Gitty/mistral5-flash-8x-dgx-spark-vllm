# SPDX-License-Identifier: Apache-2.0
"""Opt-in exact SM121 (GB10) small-M (M <= 8) BF16 GEMV custom op.

Enabled via ``VLLM_MISTRAL5_SM121_BF16_DECODE=1`` (default OFF).
Preserves original BF16 weights and BF16 activations with exact IEEE FP32
accumulation (compiled without ``--use_fast_math``) and zero extra workspace
memory, achieving 245-266 GB/s (90-97% of GB10's 273 GB/s LPDDR5x ceiling)
across all Mistral 5 Flash non-expert linears and the FP32-output target
``lm_head`` at ``M <= 8``.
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

ENV_SM121_BF16_DECODE = "VLLM_MISTRAL5_SM121_BF16_DECODE"
ENV_SM121_BF16_TP8_TUNE = "VLLM_MISTRAL5_SM121_BF16_TP8_TUNE"
ENV_FUSED_DOWN_GATE_GEMV = "VLLM_MISTRAL5_FUSED_DOWN_GATE_GEMV"
_FALSY = frozenset(("", "0", "false", "no", "off"))

_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_SUBSET_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_AVAILABLE: bool | None = None


def _any_subset_gemv_flag_enabled() -> bool:
    for env_name in (
        "VLLM_MISTRAL5_UP_PROJ_STRIDED_X",
        "VLLM_MISTRAL5_UP_PROJ_FUSED_ADD",
        "VLLM_MISTRAL5_FFN_OWN_SLICE_OVERLAP",
    ):
        raw = os.getenv(env_name)
        if raw is not None and raw.strip().lower() not in _FALSY:
            return True
    return False


def is_sm121_bf16_decode_enabled() -> bool:
    raw = os.getenv(ENV_SM121_BF16_DECODE)
    if raw is None:
        return False
    return raw.strip().lower() not in _FALSY


def get_sm121_bf16_tp8_tune_mode() -> int:
    """Return TP8 BF16 GEMV tuning mode from ``VLLM_MISTRAL5_SM121_BF16_TP8_TUNE``.

    ``0`` (default): legacy dispatch.
    ``1`` (or ``true``/``on``): TP8 multirow_wk1 (K<=512) + WK=6 (K=1408..1536).
    ``2``: opt-in 2-row WK=4 (shared.w1/dsa.qkv) + zero-SMEM multirow (shared.w2).
    ``3``: opt-in 2-row WK=11 (0 bit diffs vs 1row<11>) + 2-row WK=2 (shared.w2).
    """
    raw = os.getenv(ENV_SM121_BF16_TP8_TUNE)
    if raw is None:
        return 0
    norm = raw.strip().lower()
    if norm in _FALSY:
        return 0
    if norm in ("2", "3"):
        return int(norm)
    return 1


def is_sm121_bf16_tp8_tune_enabled() -> bool:
    return get_sm121_bf16_tp8_tune_mode() > 0


def is_fused_down_gate_gemv_enabled() -> bool:
    """Whether `VLLM_MISTRAL5_FUSED_DOWN_GATE_GEMV=1` fuses MoE sharded
    `down_proj` (BF16 out) + `gate` (FP32 out) into a single zero-copy launch."""
    raw = os.getenv(ENV_FUSED_DOWN_GATE_GEMV)
    if raw is None:
        return False
    return raw.strip().lower() not in _FALSY


def _cache_dir() -> Path:
    env_dir = os.getenv("VLLM_MISTRAL5_BF16_GEMV_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    if os.path.isdir("/cache") and os.access("/cache", os.W_OK):
        return Path("/cache/vllm/sm121_bf16_gemv")
    return Path.home() / ".cache" / "vllm" / "sm121_bf16_gemv"


def _cuda_arch_flag() -> str:
    major, minor = torch.cuda.get_device_capability()
    suffix = "a" if major >= 9 else ""
    return f"sm_{major}{minor}{suffix}"


def _load_library() -> ctypes.CDLL:
    cu_path = Path(__file__).with_name("_sm121_bf16_gemv.cu")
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
    so_path = out_dir / f"sm121_bf16_gemv_{key}.so"
    if not so_path.is_file():
        t0 = time.perf_counter()
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".sm121_bf16_gemv_{key}_", suffix=".so", dir=str(out_dir)
        )
        os.close(fd)
        try:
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
                "SM121 exact BF16 GEMV extension compiled in %.2fs (%s)",
                time.perf_counter() - t0,
                so_path.name,
            )
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    lib = ctypes.CDLL(str(so_path))
    lib.sm121_launch_bf16_gemv.restype = ctypes.c_int
    lib.sm121_launch_bf16_gemv.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    lib.sm121_launch_bf16_gemv_v2.restype = ctypes.c_int
    lib.sm121_launch_bf16_gemv_v2.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    lib.sm121_launch_bf16_gemv_dual.restype = ctypes.c_int
    lib.sm121_launch_bf16_gemv_dual.argtypes = [
        ctypes.c_int,     # M
        ctypes.c_int,     # N1
        ctypes.c_int,     # N2
        ctypes.c_int,     # K
        ctypes.c_int,     # mode
        ctypes.c_uint64,  # x_ptr
        ctypes.c_uint64,  # w1_ptr
        ctypes.c_uint64,  # w2_ptr
        ctypes.c_uint64,  # y1_ptr
        ctypes.c_uint64,  # y2_ptr
        ctypes.c_uint64,  # stream_raw
    ]
    _LIB_CACHE[key] = lib
    return lib


def _load_subset_library() -> ctypes.CDLL:
    """Lazily compile/load the separate subset/strided/fused-add CUDA unit.

    Kept separate from ``_sm121_bf16_gemv.cu`` so the default full-row,
    contiguous-X, store-only library stays byte-for-byte identical to 7ab3bf3
    and incurs zero extra compile time or register pressure when opt-in flags
    are OFF.
    """
    cu_path = Path(__file__).with_name("_sm121_bf16_gemv_subset.cu")
    if not cu_path.is_file():
        raise FileNotFoundError(f"Missing CUDA source: {cu_path}")
    arch = _cuda_arch_flag()
    src_hash = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:16]
    key = f"{arch}_{src_hash}"
    cached = _SUBSET_LIB_CACHE.get(key)
    if cached is not None:
        return cached

    out_dir = _cache_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / f"sm121_bf16_gemv_subset_{key}.so"
    if not so_path.is_file():
        t0 = time.perf_counter()
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".sm121_bf16_gemv_subset_{key}_", suffix=".so", dir=str(out_dir)
        )
        os.close(fd)
        try:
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
                "SM121 exact BF16 subset GEMV extension compiled in %.2fs (%s)",
                time.perf_counter() - t0,
                so_path.name,
            )
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    lib = ctypes.CDLL(str(so_path))
    lib.sm121_launch_bf16_gemv_v3.restype = ctypes.c_int
    lib.sm121_launch_bf16_gemv_v3.argtypes = [
        ctypes.c_int,     # M
        ctypes.c_int,     # N
        ctypes.c_int,     # K
        ctypes.c_int,     # x_stride
        ctypes.c_int,     # row_start
        ctypes.c_int,     # row_count
        ctypes.c_int,     # skip_start
        ctypes.c_int,     # skip_len
        ctypes.c_int,     # out_fp32
        ctypes.c_int,     # add_out
        ctypes.c_int,     # mode
        ctypes.c_uint64,  # x_ptr
        ctypes.c_uint64,  # w_ptr
        ctypes.c_uint64,  # y_ptr
        ctypes.c_uint64,  # stream_raw
    ]
    _SUBSET_LIB_CACHE[key] = lib
    return lib


def warmup_sm121_bf16_gemv() -> bool:
    """Eagerly compile/load the exact SM121 BF16 GEMV library before capture."""
    global _AVAILABLE
    if _AVAILABLE is not None:
        return _AVAILABLE
    if not torch.cuda.is_available():
        _AVAILABLE = False
        return False
    try:
        _load_library()
        if _any_subset_gemv_flag_enabled():
            _load_subset_library()
        _AVAILABLE = True
        logger.info("SM121 exact BF16 decode GEMV enabled (M<=8, FP32 acc)")
        from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_packed_gemv import (
            get_sm121_bf16_lossless_pack_mode,
            is_sm121_bf16_mma_decode_enabled,
            warmup_sm121_bf16_packed_gemv,
        )

        if (
            get_sm121_bf16_lossless_pack_mode() is not None
            or is_sm121_bf16_mma_decode_enabled()
        ):
            warmup_sm121_bf16_packed_gemv()
    except Exception as exc:  # noqa: BLE001
        logger.warning("SM121 exact BF16 GEMV unavailable: %s", exc)
        _AVAILABLE = False
    return _AVAILABLE


def sm121_bf16_gemv_with_mode(
    x: torch.Tensor,
    weight: torch.Tensor,
    out_fp32: bool,
    mode: int,
) -> torch.Tensor:
    m, k = x.shape
    n = weight.shape[0]
    out_dtype = torch.float32 if out_fp32 else torch.bfloat16
    out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    if m == 0 or n == 0:
        return out
    lib = _load_library()
    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
    rc = lib.sm121_launch_bf16_gemv_v2(
        m,
        n,
        k,
        1 if out_fp32 else 0,
        int(mode),
        x.data_ptr(),
        weight.data_ptr(),
        out.data_ptr(),
        stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(
            f"sm121_launch_bf16_gemv_v2 failed with rc={rc} "
            f"(M={m}, N={n}, K={k}, out_fp32={out_fp32}, mode={mode})"
        )
    return out


def _ml5_sm121_bf16_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    out_fp32: bool,
) -> torch.Tensor:
    from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_packed_gemv import (
        maybe_dispatch_packed_or_mma_gemv,
    )

    packed_out = maybe_dispatch_packed_or_mma_gemv(x, weight, out_fp32)
    if packed_out is not None:
        return packed_out
    mode = get_sm121_bf16_tp8_tune_mode()
    return sm121_bf16_gemv_with_mode(x, weight, out_fp32, mode)


def _ml5_sm121_bf16_gemv_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    out_fp32: bool,
) -> torch.Tensor:
    out_dtype = torch.float32 if out_fp32 else torch.bfloat16
    return torch.empty((x.shape[0], weight.shape[0]), dtype=out_dtype, device=x.device)


direct_register_custom_op(
    op_name="ml5_sm121_bf16_gemv",
    op_func=_ml5_sm121_bf16_gemv,
    fake_impl=_ml5_sm121_bf16_gemv_fake,
)


def sm121_bf16_gemv_into_with_mode(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    out_fp32: bool,
    mode: int,
    *,
    row_start: int = 0,
    row_count: int | None = None,
    skip_start: int | None = None,
    skip_len: int = 0,
    add_out: bool = False,
    x_col_offset: int = 0,
) -> None:
    """In-place plain SM121 BF16 GEMV supporting strided X, row subset, and exact add."""
    m = int(x.shape[0])
    n, k = int(weight.shape[0]), int(weight.shape[1])
    x_col_off = int(x_col_offset)
    rcount = n if row_count is None else int(row_count)
    sstart = n if skip_start is None else int(skip_start)
    if m == 0 or n == 0 or rcount == 0:
        return
    if x.ndim != 2 or x.stride(1) != 1 or x_col_off < 0 or x_col_off + k > int(x.shape[1]):
        raise ValueError(
            f"sm121_bf16_gemv_into requires 2D x with stride(1)==1 and valid x_col_offset, "
            f"got shape={tuple(x.shape)} stride={tuple(x.stride())} "
            f"x_col_offset={x_col_off} for K={k}"
        )
    x_ptr = x.data_ptr() + x_col_off * 2
    x_stride = int(x.stride(0)) if m > 1 else k
    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
    if (
        int(row_start) == 0
        and rcount == n
        and int(skip_len) == 0
        and (m <= 1 or x_stride == k)
        and not add_out
    ):
        lib = _load_library()
        rc = lib.sm121_launch_bf16_gemv_v2(
            m,
            n,
            k,
            1 if out_fp32 else 0,
            int(mode),
            x_ptr,
            weight.data_ptr(),
            out.data_ptr(),
            stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(
                f"sm121_launch_bf16_gemv_v2 failed with rc={rc} "
                f"(M={m}, N={n}, K={k}, out_fp32={out_fp32}, mode={mode})"
            )
        return
    lib = _load_subset_library()
    rc = lib.sm121_launch_bf16_gemv_v3(
        m,
        n,
        k,
        x_stride,
        int(row_start),
        rcount,
        sstart,
        int(skip_len),
        1 if out_fp32 else 0,
        1 if add_out else 0,
        int(mode),
        x_ptr,
        weight.data_ptr(),
        out.data_ptr(),
        stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(
            f"sm121_launch_bf16_gemv_v3 failed with rc={rc} "
            f"(M={m}, N={n}, K={k}, x_stride={x_stride}, x_col_offset={x_col_off}, "
            f"subset=({row_start},{rcount},{sstart},{skip_len}), "
            f"out_fp32={out_fp32}, add_out={add_out}, mode={mode})"
        )


def _ensure_strided_x_aligned(
    x: torch.Tensor,
    k: int,
    x_col_offset: int,
) -> tuple[torch.Tensor, int]:
    """Ensure ``(x, x_col_offset)`` satisfies 16B base and 8-elem stride alignment
    for SM121 BF16 GEMV; only copies if a runtime pointer or stride is misaligned."""
    m = int(x.shape[0])
    x_ptr = x.data_ptr() + x_col_offset * 2
    if (
        x.ndim == 2
        and x.stride(1) == 1
        and (x_ptr & 15) == 0
        and (m <= 1 or (int(x.stride(0)) & 7) == 0)
    ):
        return x, x_col_offset
    return x[:, x_col_offset : x_col_offset + k].contiguous(), 0


def _ml5_sm121_bf16_gemv_strided(
    x: torch.Tensor,
    weight: torch.Tensor,
    out_fp32: bool,
    x_col_offset: int = 0,
) -> torch.Tensor:
    out_dtype = torch.float32 if out_fp32 else torch.bfloat16
    out = torch.empty((x.shape[0], weight.shape[0]), dtype=out_dtype, device=x.device)
    if x.shape[0] == 0 or weight.shape[0] == 0:
        return out
    x_use, off_use = _ensure_strided_x_aligned(x, int(weight.shape[1]), int(x_col_offset))
    from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_packed_gemv import (
        maybe_dispatch_packed_or_mma_gemv_into,
    )

    if maybe_dispatch_packed_or_mma_gemv_into(
        x_use, weight, out, out_fp32, x_col_offset=off_use
    ):
        return out
    mode = get_sm121_bf16_tp8_tune_mode()
    sm121_bf16_gemv_into_with_mode(
        x_use, weight, out, out_fp32, mode, x_col_offset=off_use
    )
    return out


def _ml5_sm121_bf16_gemv_strided_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    out_fp32: bool,
    x_col_offset: int = 0,
) -> torch.Tensor:
    del x_col_offset
    out_dtype = torch.float32 if out_fp32 else torch.bfloat16
    return torch.empty((x.shape[0], weight.shape[0]), dtype=out_dtype, device=x.device)


direct_register_custom_op(
    op_name="ml5_sm121_bf16_gemv_strided",
    op_func=_ml5_sm121_bf16_gemv_strided,
    fake_impl=_ml5_sm121_bf16_gemv_strided_fake,
)


def _ml5_sm121_bf16_gemv_into(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    out_fp32: bool,
    row_start: int,
    row_count: int,
    skip_start: int,
    skip_len: int,
    add_out: bool,
    dep: torch.Tensor | None = None,
    x_col_offset: int = 0,
) -> None:
    """In-place SM121 BF16 GEMV supporting strided X, row subset, and exact add.

    ``dep`` is an optional token tensor (e.g. from ``roce_wide_twoshot_p1_start``)
    whose SSA edge prevents Inductor/FX from hoisting own-slice work above P1.
    """
    del dep
    if x.shape[0] == 0 or weight.shape[0] == 0 or row_count == 0:
        return
    x_use, off_use = _ensure_strided_x_aligned(x, int(weight.shape[1]), int(x_col_offset))
    from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_packed_gemv import (
        maybe_dispatch_packed_or_mma_gemv_into,
    )

    if maybe_dispatch_packed_or_mma_gemv_into(
        x_use,
        weight,
        out,
        out_fp32,
        row_start=row_start,
        row_count=row_count,
        skip_start=skip_start,
        skip_len=skip_len,
        add_out=add_out,
        x_col_offset=off_use,
    ):
        return
    mode = get_sm121_bf16_tp8_tune_mode()
    sm121_bf16_gemv_into_with_mode(
        x_use,
        weight,
        out,
        out_fp32,
        mode,
        row_start=row_start,
        row_count=row_count,
        skip_start=skip_start,
        skip_len=skip_len,
        add_out=add_out,
        x_col_offset=off_use,
    )


def _ml5_sm121_bf16_gemv_into_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    out_fp32: bool,
    row_start: int,
    row_count: int,
    skip_start: int,
    skip_len: int,
    add_out: bool,
    dep: torch.Tensor | None = None,
    x_col_offset: int = 0,
) -> None:
    del (
        x,
        weight,
        out,
        out_fp32,
        row_start,
        row_count,
        skip_start,
        skip_len,
        add_out,
        dep,
        x_col_offset,
    )


direct_register_custom_op(
    op_name="ml5_sm121_bf16_gemv_into",
    op_func=_ml5_sm121_bf16_gemv_into,
    fake_impl=_ml5_sm121_bf16_gemv_into_fake,
    mutates_args=["out"],
)


def sm121_bf16_gemv_dual_with_mode(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    mode: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape
    n1 = w1.shape[0]
    n2 = w2.shape[0]
    y1 = torch.empty((m, n1), dtype=torch.bfloat16, device=x.device)
    y2 = torch.empty((m, n2), dtype=torch.float32, device=x.device)
    if m == 0 or (n1 == 0 and n2 == 0):
        return y1, y2
    lib = _load_library()
    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
    rc = lib.sm121_launch_bf16_gemv_dual(
        m,
        n1,
        n2,
        k,
        int(mode),
        x.data_ptr(),
        w1.data_ptr(),
        w2.data_ptr(),
        y1.data_ptr(),
        y2.data_ptr(),
        stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(
            f"sm121_launch_bf16_gemv_dual failed with rc={rc} "
            f"(M={m}, N1={n1}, N2={n2}, K={k}, mode={mode})"
        )
    return y1, y2


def _ml5_sm121_bf16_gemv_dual(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return sm121_bf16_gemv_dual_with_mode(x, w1, w2, mode=0)


def _ml5_sm121_bf16_gemv_dual_fake(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty((x.shape[0], w1.shape[0]), dtype=torch.bfloat16, device=x.device),
        torch.empty((x.shape[0], w2.shape[0]), dtype=torch.float32, device=x.device),
    )


direct_register_custom_op(
    op_name="ml5_sm121_bf16_gemv_dual",
    op_func=_ml5_sm121_bf16_gemv_dual,
    fake_impl=_ml5_sm121_bf16_gemv_dual_fake,
)
