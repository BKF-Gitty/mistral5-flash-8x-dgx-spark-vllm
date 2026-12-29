# SPDX-License-Identifier: Apache-2.0
"""Opt-in exact SM121 (GB10) BF16 Tensor-Core MMA & 100% bit-exact lossless
BF16 exponent-packed small-M (M <= 8) decode GEMV kernels.

Env flags (all default OFF):
  - ``VLLM_MISTRAL5_SM121_BF16_MMA_DECODE=1``:
        Uncompressed exact Tensor-Core ``mma.m16n8k16`` BF16 decode (zero extra
        VRAM; recovers ~255-265 GB/s at M=5..8 where the scalar 1-row kernel
        drops to ~225 GB/s).
  - ``VLLM_MISTRAL5_SM121_BF16_LOSSLESS_PACK=auto|exp3|exp4|huff`` (or ``1`` -> ``exp3``):
        100% bit-exact lossless per-16-row/per-row exponent packing + pre-permuted
        lane-contiguous MMA decode:
          * ``auto``: per-matrix fastest of ``plain``, ``exp4`` and ``exp3`` from
            shape + live GPU exception/escape probes (skips packing and extra VRAM
            where ``plain`` wins, falls back from ``exp4`` -> ``exp3`` -> ``plain``
            when exceptions/escapes exceed thresholds).
          * ``exp4``: 12.0 bits/weight (0.750x BF16, branchless K-loop,
            rare <0.02% sparse exception epilogue; falls back to ``exp3`` when
            exception rate > 0.5%).
          * ``exp3``: ~11.2 bits/weight (~0.70x BF16, 7-entry per-row palette in
            2 u32 registers + warp-ballot 1B/escape stream).
        Original BF16 weights stay untouched for prefill (M > 8).
  - ``VLLM_MISTRAL5_SM121_BF16_PACK_MIN_N`` (default ``768``):
        Minimum output rows ``N`` (``768 = 48 SMs * 16 rows/CTA`` on GB10).
  - ``VLLM_MISTRAL5_SM121_BF16_PACK_EXCLUDE`` (default ``""``):
        Optional comma-separated layer prefix substrings to skip packing.
"""

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import os
import subprocess
import tempfile
import time
import weakref
from pathlib import Path
from typing import Literal

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

ENV_SM121_BF16_MMA_DECODE = "VLLM_MISTRAL5_SM121_BF16_MMA_DECODE"
ENV_SM121_BF16_LOSSLESS_PACK = "VLLM_MISTRAL5_SM121_BF16_LOSSLESS_PACK"
ENV_SM121_BF16_PACK_MIN_N = "VLLM_MISTRAL5_SM121_BF16_PACK_MIN_N"
ENV_SM121_BF16_PACK_MIN_K = "VLLM_MISTRAL5_SM121_BF16_PACK_MIN_K"
ENV_SM121_BF16_PACK_EXCLUDE = "VLLM_MISTRAL5_SM121_BF16_PACK_EXCLUDE"
ENV_SM121_BF16_EXP3_SPLITK = "VLLM_MISTRAL5_SM121_BF16_EXP3_SPLITK"
ENV_SM121_BF16_EXP3_MAX_ESC = "VLLM_MISTRAL5_SM121_BF16_EXP3_MAX_ESC"
ENV_SM121_BF16_AUTO_EXP4_MAX_EXC = "VLLM_MISTRAL5_SM121_BF16_AUTO_EXP4_MAX_EXC"
ENV_SM121_BF16_AUTO_EXP3_MAX_ESC = "VLLM_MISTRAL5_SM121_BF16_AUTO_EXP3_MAX_ESC"

_FALSY = frozenset(("", "0", "false", "no", "off"))
ConcretePackMode = Literal["exp3", "exp4", "huff"]
PackMode = Literal["exp3", "exp4", "huff", "auto"]

_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_SUBSET_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_HUFF_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_AVAILABLE: bool | None = None
_HUFF_AVAILABLE: bool | None = None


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


@dataclasses.dataclass
class PackedBF16Weight:
    """Bit-exact lossless packed representation of a 2D ``[N, K]`` BF16 weight."""

    mode: ConcretePackMode
    n: int
    k: int
    warps_k: int
    sm: torch.Tensor
    exp_codes: torch.Tensor
    pal: torch.Tensor
    # EXP4 sparse exception fixup tensors (None for EXP3)
    exc_off: torch.Tensor | None = None
    exc_meta: torch.Tensor | None = None
    exc_val: torch.Tensor | None = None
    # EXP3 warp-ballot escape stream tensors (None for EXP4)
    esc_warp_off: torch.Tensor | None = None
    esc_exp: torch.Tensor | None = None
    # Diagnostics
    raw_bytes: int = 0
    packed_bytes: int = 0
    num_exceptions: int = 0
    owner_ref: weakref.ReferenceType | None = None

    @property
    def compression_ratio(self) -> float:
        return self.packed_bytes / self.raw_bytes if self.raw_bytes > 0 else 1.0

    @property
    def bits_per_weight(self) -> float:
        return 16.0 * self.compression_ratio

    @property
    def exception_rate(self) -> float:
        elems = self.n * self.k
        return self.num_exceptions / elems if elems > 0 else 0.0


# Keyed by (weight.data_ptr(), N, K, mode) -> PackedBF16Weight
_PACKED_CACHE: dict[tuple[int, int, int, str], PackedBF16Weight] = {}
_EXCLUDED_PTRS: set[int] = set()
_EXCLUDED_KEYS: set[tuple[int, int, int, str]] = set()
_PACK_STATS = {
    "count": 0,
    "exp4_count": 0,
    "exp3_count": 0,
    "huff_count": 0,
    "skipped_plain": 0,
    "raw_bytes": 0,
    "packed_bytes": 0,
    "skipped_raw_bytes": 0,
    "exceptions": 0,
}
_LOGGED_CAPTURE_FALLBACK: set[tuple[int, int]] = set()


def is_sm121_bf16_mma_decode_enabled() -> bool:
    raw = os.getenv(ENV_SM121_BF16_MMA_DECODE)
    if raw is None:
        return False
    return raw.strip().lower() not in _FALSY


def get_sm121_bf16_lossless_pack_mode() -> PackMode | None:
    raw = os.getenv(ENV_SM121_BF16_LOSSLESS_PACK)
    if raw is None:
        return None
    norm = raw.strip().lower()
    if norm in _FALSY:
        return None
    if norm == "auto":
        return "auto"
    if norm in ("1", "true", "yes", "on", "exp3"):
        return "exp3"
    if norm == "exp4":
        return "exp4"
    if norm in ("huff", "exp_huff", "huffman"):
        return "huff"
    logger.warning(
        "Ignoring unknown %s=%r (expected auto, exp3, exp4, huff, or 0)",
        ENV_SM121_BF16_LOSSLESS_PACK,
        raw,
    )
    return None


def get_sm121_bf16_pack_min_n() -> int:
    raw = os.getenv(ENV_SM121_BF16_PACK_MIN_N)
    if not raw:
        return 768
    try:
        return max(16, int(raw))
    except ValueError:
        return 768


def get_sm121_bf16_pack_min_k() -> int:
    raw = os.getenv(ENV_SM121_BF16_PACK_MIN_K)
    if not raw:
        # Skip K < 256 by default (e.g. TP8 moe.up_proj K=192, where
        # multirow_wk1 runs 10.7 us vs EXP3 13.2 us, saving ~80 MB/rank VRAM).
        return 256
    try:
        return max(64, int(raw))
    except ValueError:
        return 256


def get_sm121_bf16_exp3_max_esc() -> float:
    raw = os.getenv(ENV_SM121_BF16_EXP3_MAX_ESC)
    if not raw:
        return 0.25
    try:
        return max(0.0, min(1.0, float(raw)))
    except ValueError:
        return 0.25


def get_sm121_bf16_auto_exp4_max_exc() -> float:
    raw = os.getenv(ENV_SM121_BF16_AUTO_EXP4_MAX_EXC)
    if not raw:
        return 0.005
    try:
        return max(0.0, min(1.0, float(raw)))
    except ValueError:
        return 0.005


def get_sm121_bf16_auto_exp3_max_esc() -> float:
    raw = os.getenv(ENV_SM121_BF16_AUTO_EXP3_MAX_ESC)
    if not raw:
        return 0.08
    try:
        return max(0.0, min(1.0, float(raw)))
    except ValueError:
        return 0.08


def select_auto_pack_candidate(n: int, k: int) -> Literal["plain", "exp3", "exp4"]:
    """Shape-based preferred format for ``VLLM_MISTRAL5_SM121_BF16_LOSSLESS_PACK=auto``.

    Grounded in GB10 hardware cold-DRAM + live ``xe-n4`` / ``xe-r6`` measurements:
      - ``k >= 5120`` with ``n_tiles = N/16 < 96`` (e.g. TP8 ``shared.w1 896x5632``
        with 56 tiles = 48+8 wave tail): ``plain`` beats ``exp3`` by 8-13 us/call
        and saves ~255 MB/rank VRAM. (Live TP8 ``dsa.qkv_proj 1536x5632`` has 96
        tiles = exact 2x48 SMs and wins strongly packed.)
      - Huge bandwidth-bound matrices ``N * K >= 100_000_000`` (e.g. ``target.lm_head
        32768x5632`` = 369 MB): ``exp3`` (~11.2 b/w) beats ``exp4`` (~12.0 b/w) by
        ~40 us and saves ~37 MB/rank VRAM.
      - All other eligible shapes (``gdp.wqkv_gate``, ``gdp.o_proj``, ``dsa.qkv_proj``,
        ``dsa.o_proj``, ``dense.w1/w2``, ``shared.w2``, ``mtp.linear``): prefer
        branchless ``exp4`` (falling back via live probe to ``exp3`` if exc > 0.5%,
        then to ``plain`` with 0 extra VRAM if esc > 8.0%).
    """
    n_tiles = n >> 4
    if k >= 5120 and n_tiles < 96:
        return "plain"
    if n * k >= 100_000_000:
        return "exp3"
    return "exp4"


def _should_use_exp3_splitk(packed: PackedBF16Weight) -> bool:
    if packed.mode not in ("exp3", "huff") or packed.warps_k <= 1:
        return False
    raw = os.getenv(ENV_SM121_BF16_EXP3_SPLITK)
    if raw is not None:
        norm = raw.strip().lower()
        if norm in _FALSY:
            return False
        if norm in ("1", "true", "yes", "on", "always"):
            return True
    # Auto: eliminate severe 48-SM wave tails (e.g. shared.w1 N=896 -> 56 CTAs
    # = 48+8 on GB10 -> 448 1-warp CTAs = 9.33 CTAs/SM, 0 SMEM, 0 bit diffs).
    n_tiles = packed.n >> 4
    return n_tiles < 144 and (n_tiles % 48) != 0


def _is_excluded_prefix(prefix: str) -> bool:
    raw = os.getenv(ENV_SM121_BF16_PACK_EXCLUDE, "").strip()
    if not raw or not prefix:
        return False
    for pat in raw.split(","):
        pat = pat.strip()
        if pat and pat in prefix:
            return True
    return False


def is_shape_eligible_for_mma_or_pack(
    weight: torch.Tensor, *, min_n: int | None = None, min_k: int | None = None
) -> bool:
    if (
        not isinstance(weight, torch.Tensor)
        or not weight.is_cuda
        or weight.dtype != torch.bfloat16
        or weight.ndim != 2
        or not weight.is_contiguous()
    ):
        return False
    n, k = int(weight.shape[0]), int(weight.shape[1])
    thresh_n = get_sm121_bf16_pack_min_n() if min_n is None else min_n
    thresh_k = get_sm121_bf16_pack_min_k() if min_k is None else min_k
    return (
        n >= thresh_n
        and (n & 15) == 0
        and k >= thresh_k
        and (k & 63) == 0
        and (weight.data_ptr() & 15) == 0
    )


def _cache_dir() -> Path:
    env_dir = os.getenv("VLLM_MISTRAL5_BF16_PACKED_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    if os.path.isdir("/cache") and os.access("/cache", os.W_OK):
        return Path("/cache/vllm/sm121_bf16_packed_gemv")
    return Path.home() / ".cache" / "vllm" / "sm121_bf16_packed_gemv"


def _cuda_arch_flag() -> str:
    major, minor = torch.cuda.get_device_capability()
    suffix = "a" if major >= 9 else ""
    return f"sm_{major}{minor}{suffix}"


def _load_library() -> ctypes.CDLL:
    cu_path = Path(__file__).with_name("_sm121_bf16_packed_gemv.cu")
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
    so_path = out_dir / f"sm121_bf16_packed_gemv_{key}.so"
    if not so_path.is_file():
        t0 = time.perf_counter()
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".sm121_bf16_packed_gemv_{key}_", suffix=".so", dir=str(out_dir)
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
                "SM121 BF16 MMA/lossless-packed GEMV compiled in %.2fs (%s)",
                time.perf_counter() - t0,
                so_path.name,
            )
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    lib = ctypes.CDLL(str(so_path))
    u64 = ctypes.c_uint64
    i32 = ctypes.c_int

    lib.sm121_bf16_packed_warps_k.restype = i32
    lib.sm121_bf16_packed_warps_k.argtypes = [i32]

    lib.sm121_launch_bf16_mma_gemv.restype = i32
    lib.sm121_launch_bf16_mma_gemv.argtypes = [
        i32, i32, i32, i32, u64, u64, u64, u64,
    ]

    lib.sm121_build_bf16_palettes.restype = i32
    lib.sm121_build_bf16_palettes.argtypes = [
        i32, i32, i32, u64, u64, u64, u64,
    ]

    lib.sm121_count_bf16_exp4_exc.restype = i32
    lib.sm121_count_bf16_exp4_exc.argtypes = [
        i32, i32, u64, u64, u64, u64,
    ]

    lib.sm121_pack_bf16_exp4.restype = i32
    lib.sm121_pack_bf16_exp4.argtypes = [
        i32, i32, u64, u64, u64, u64, u64, u64, u64, u64,
    ]

    lib.sm121_unpack_bf16_exp4.restype = i32
    lib.sm121_unpack_bf16_exp4.argtypes = [
        i32, i32, u64, u64, u64, u64, u64, u64, u64, u64,
    ]

    lib.sm121_launch_bf16_exp4_gemv.restype = i32
    lib.sm121_launch_bf16_exp4_gemv.argtypes = [
        i32, i32, i32, i32, u64, u64, u64, u64, u64, u64, u64, u64, u64,
    ]

    lib.sm121_count_bf16_exp3_esc.restype = i32
    lib.sm121_count_bf16_exp3_esc.argtypes = [
        i32, i32, u64, u64, u64, u64,
    ]

    lib.sm121_pack_bf16_exp3.restype = i32
    lib.sm121_pack_bf16_exp3.argtypes = [
        i32, i32, u64, u64, u64, u64, u64, u64, u64,
    ]

    lib.sm121_unpack_bf16_exp3.restype = i32
    lib.sm121_unpack_bf16_exp3.argtypes = [
        i32, i32, u64, u64, u64, u64, u64, u64, u64,
    ]

    lib.sm121_launch_bf16_exp3_gemv.restype = i32
    lib.sm121_launch_bf16_exp3_gemv.argtypes = [
        i32, i32, i32, i32, u64, u64, u64, u64, u64, u64, u64, u64,
    ]

    lib.sm121_launch_bf16_exp3_gemv_splitk.restype = i32
    lib.sm121_launch_bf16_exp3_gemv_splitk.argtypes = [
        i32, i32, i32, i32, u64, u64, u64, u64, u64, u64, u64, u64, u64,
    ]

    _LIB_CACHE[key] = lib
    return lib


def _load_subset_library() -> ctypes.CDLL:
    """Lazily compile/load the separate packed/MMA subset/strided/fused-add unit.

    Kept separate from ``_sm121_bf16_packed_gemv.cu`` so the default full-row,
    contiguous-X, store-only packed/MMA library stays byte-for-byte identical
    to 7ab3bf3 and incurs zero extra compile time or register pressure when
    opt-in flags are OFF.
    """
    cu_path = Path(__file__).with_name("_sm121_bf16_packed_gemv_subset.cu")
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
    so_path = out_dir / f"sm121_bf16_packed_gemv_subset_{key}.so"
    if not so_path.is_file():
        t0 = time.perf_counter()
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".sm121_bf16_packed_gemv_subset_{key}_",
            suffix=".so",
            dir=str(out_dir),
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
                "SM121 BF16 MMA/lossless-packed subset GEMV compiled in %.2fs (%s)",
                time.perf_counter() - t0,
                so_path.name,
            )
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    lib = ctypes.CDLL(str(so_path))
    u64 = ctypes.c_uint64
    i32 = ctypes.c_int

    lib.sm121_launch_bf16_mma_gemv_v2.restype = i32
    lib.sm121_launch_bf16_mma_gemv_v2.argtypes = [
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, u64, u64, u64, u64,
    ]

    lib.sm121_launch_bf16_exp4_gemv_v2.restype = i32
    lib.sm121_launch_bf16_exp4_gemv_v2.argtypes = [
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        u64, u64, u64, u64, u64, u64, u64, u64, u64,
    ]

    lib.sm121_launch_bf16_exp3_gemv_v2.restype = i32
    lib.sm121_launch_bf16_exp3_gemv_v2.argtypes = [
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        u64, u64, u64, u64, u64, u64, u64, u64,
    ]

    lib.sm121_launch_bf16_exp3_gemv_splitk_v2.restype = i32
    lib.sm121_launch_bf16_exp3_gemv_splitk_v2.argtypes = [
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        u64, u64, u64, u64, u64, u64, u64, u64, u64,
    ]

    _SUBSET_LIB_CACHE[key] = lib
    return lib


def _load_huff_library() -> ctypes.CDLL:
    """Compile/load the separate HUFF CUDA unit on demand (ONLY when mode=='huff')."""
    cu_path = Path(__file__).with_name("_sm121_bf16_huff_gemv.cu")
    if not cu_path.is_file():
        raise FileNotFoundError(f"Missing CUDA source: {cu_path}")
    arch = _cuda_arch_flag()
    src_hash = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:16]
    key = f"{arch}_{src_hash}"
    cached = _HUFF_LIB_CACHE.get(key)
    if cached is not None:
        return cached

    out_dir = _cache_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / f"sm121_bf16_huff_gemv_{key}.so"
    if not so_path.is_file():
        t0 = time.perf_counter()
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".sm121_bf16_huff_gemv_{key}_", suffix=".so", dir=str(out_dir)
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
                "SM121 BF16 Huffman GEMV compiled in %.2fs (%s)",
                time.perf_counter() - t0,
                so_path.name,
            )
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    lib = ctypes.CDLL(str(so_path))
    u64 = ctypes.c_uint64
    i32 = ctypes.c_int

    lib.sm121_bf16_huff_warps_k.restype = i32
    lib.sm121_bf16_huff_warps_k.argtypes = [i32]

    lib.sm121_build_bf16_huff_tables.restype = i32
    lib.sm121_build_bf16_huff_tables.argtypes = [
        i32, i32, u64, u64, u64, u64, u64,
    ]

    lib.sm121_count_bf16_huff_words.restype = i32
    lib.sm121_count_bf16_huff_words.argtypes = [
        i32, i32, u64, u64, u64, u64, u64,
    ]

    lib.sm121_pack_bf16_huff.restype = i32
    lib.sm121_pack_bf16_huff.argtypes = [
        i32, i32, u64, u64, u64, u64, u64, u64, u64,
    ]

    lib.sm121_unpack_bf16_huff.restype = i32
    lib.sm121_unpack_bf16_huff.argtypes = [
        i32, i32, u64, u64, u64, u64, u64, u64,
    ]

    lib.sm121_launch_bf16_huff_gemv.restype = i32
    lib.sm121_launch_bf16_huff_gemv.argtypes = [
        i32, i32, i32, i32, u64, u64, u64, u64, u64, u64, u64,
    ]

    lib.sm121_launch_bf16_huff_gemv_splitk.restype = i32
    lib.sm121_launch_bf16_huff_gemv_splitk.argtypes = [
        i32, i32, i32, i32, u64, u64, u64, u64, u64, u64, u64, u64,
    ]

    _HUFF_LIB_CACHE[key] = lib
    return lib


def warmup_sm121_bf16_packed_gemv() -> bool:
    """Eagerly compile/load the SM121 BF16 MMA & lossless-packed library.

    The separate Huffman CUDA unit is compiled ONLY when ``mode=='huff'``.
    """
    global _AVAILABLE, _HUFF_AVAILABLE
    if _AVAILABLE is None:
        if not torch.cuda.is_available():
            _AVAILABLE = False
        else:
            try:
                _load_library()
                if _any_subset_gemv_flag_enabled():
                    _load_subset_library()
                _AVAILABLE = True
            except Exception as exc:  # noqa: BLE001
                logger.warning("SM121 BF16 MMA/lossless-packed GEMV unavailable: %s", exc)
                _AVAILABLE = False
    if not _AVAILABLE:
        return False
    if get_sm121_bf16_lossless_pack_mode() == "huff":
        if _HUFF_AVAILABLE is None:
            try:
                _load_huff_library()
                _HUFF_AVAILABLE = True
            except Exception as exc:  # noqa: BLE001
                logger.warning("SM121 BF16 Huffman GEMV unavailable: %s", exc)
                _HUFF_AVAILABLE = False
        return bool(_HUFF_AVAILABLE)
    return True


def _validate_pack_weight(weight: torch.Tensor) -> tuple[int, int]:
    if (
        not weight.is_cuda
        or weight.dtype != torch.bfloat16
        or weight.ndim != 2
        or not weight.is_contiguous()
    ):
        raise ValueError(
            f"Expected contiguous CUDA BF16 2D weight, got "
            f"shape={tuple(weight.shape)} dtype={weight.dtype} cuda={weight.is_cuda}"
        )
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if (n & 15) != 0 or (k & 63) != 0 or n <= 0 or k <= 0:
        raise ValueError(f"Expected N%16==0 and K%64==0, got N={n}, K={k}")
    return n, k


def _probe_bf16_exp4(
    weight: torch.Tensor, lib: ctypes.CDLL, stream_ptr: int
) -> tuple[float, int, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Probe EXP4 per-16-row exception rate without allocating packed weight buffers."""
    n, k = int(weight.shape[0]), int(weight.shape[1])
    n_tiles = n >> 4
    device = weight.device
    inv_lut = torch.empty((n_tiles, 256), dtype=torch.uint8, device=device)
    pal = torch.empty((n_tiles, 16), dtype=torch.uint8, device=device)
    rc = lib.sm121_build_bf16_palettes(
        n, k, 15, weight.data_ptr(), pal.data_ptr(), inv_lut.data_ptr(), stream_ptr
    )
    if rc != 0:
        raise RuntimeError(f"sm121_build_bf16_palettes(15) failed: rc={rc}")

    counts = torch.empty((n_tiles,), dtype=torch.int32, device=device)
    rc = lib.sm121_count_bf16_exp4_exc(
        n, k, weight.data_ptr(), inv_lut.data_ptr(), counts.data_ptr(), stream_ptr
    )
    if rc != 0:
        raise RuntimeError(f"sm121_count_bf16_exp4_exc failed: rc={rc}")

    exc_off = torch.empty((n_tiles + 1,), dtype=torch.int32, device=device)
    exc_off[0] = 0
    torch.cumsum(counts, dim=0, out=exc_off[1:])
    total_exc = int(exc_off[-1].item())
    exc_rate = total_exc / (n * k)
    return exc_rate, total_exc, pal, inv_lut, exc_off


def _finish_pack_bf16_exp4(
    weight: torch.Tensor,
    lib: ctypes.CDLL,
    stream_ptr: int,
    warps_k: int,
    total_exc: int,
    pal: torch.Tensor,
    inv_lut: torch.Tensor,
    exc_off: torch.Tensor,
) -> PackedBF16Weight:
    n, k = int(weight.shape[0]), int(weight.shape[1])
    n_tiles = n >> 4
    k_tiles = k >> 6
    device = weight.device
    raw_bytes = n * k * 2

    sm = torch.empty((n_tiles, k_tiles, 2, 32, 16), dtype=torch.uint8, device=device)
    alloc_exc = max(total_exc, 1)
    exc_meta = torch.empty((alloc_exc,), dtype=torch.int32, device=device)
    exc_val = torch.empty((alloc_exc,), dtype=torch.int16, device=device)
    exp4 = torch.empty((n_tiles, k_tiles, 32, 16), dtype=torch.uint8, device=device)

    rc = lib.sm121_pack_bf16_exp4(
        n,
        k,
        weight.data_ptr(),
        inv_lut.data_ptr(),
        sm.data_ptr(),
        exp4.data_ptr(),
        exc_off.data_ptr(),
        exc_meta.data_ptr(),
        exc_val.data_ptr(),
        stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(f"sm121_pack_bf16_exp4 failed: rc={rc}")

    packed_bytes = (
        sm.numel()
        + exp4.numel()
        + pal.numel()
        + exc_off.numel() * 4
        + total_exc * 6
    )
    return PackedBF16Weight(
        mode="exp4",
        n=n,
        k=k,
        warps_k=warps_k,
        sm=sm,
        exp_codes=exp4,
        pal=pal,
        exc_off=exc_off,
        exc_meta=exc_meta,
        exc_val=exc_val,
        raw_bytes=raw_bytes,
        packed_bytes=packed_bytes,
        num_exceptions=total_exc,
    )


def _probe_bf16_exp3(
    weight: torch.Tensor, lib: ctypes.CDLL, stream_ptr: int, warps_k: int
) -> tuple[float, int, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Probe EXP3 per-row escape rate without allocating packed weight buffers."""
    n, k = int(weight.shape[0]), int(weight.shape[1])
    n_tiles = n >> 4
    device = weight.device
    inv_lut = torch.empty((n, 256), dtype=torch.uint8, device=device)
    pal = torch.empty((n, 8), dtype=torch.uint8, device=device)
    rc = lib.sm121_build_bf16_palettes(
        n, k, 7, weight.data_ptr(), pal.data_ptr(), inv_lut.data_ptr(), stream_ptr
    )
    if rc != 0:
        raise RuntimeError(f"sm121_build_bf16_palettes(7) failed: rc={rc}")

    warp_counts = torch.empty((n_tiles * warps_k,), dtype=torch.int32, device=device)
    rc = lib.sm121_count_bf16_exp3_esc(
        n, k, weight.data_ptr(), inv_lut.data_ptr(), warp_counts.data_ptr(), stream_ptr
    )
    if rc != 0:
        raise RuntimeError(f"sm121_count_bf16_exp3_esc failed: rc={rc}")

    counts_i64 = warp_counts.to(torch.int64)
    cum_i64 = torch.cumsum(counts_i64, dim=0)
    total_esc = int(cum_i64[-1].item()) if cum_i64.numel() > 0 else 0
    if total_esc >= (1 << 31):
        raise OverflowError(
            f"EXP3 escape stream exceeded int32 range ({total_esc} escapes)"
        )
    esc_warp_off = (cum_i64 - counts_i64).to(torch.int32).contiguous()
    esc_rate = total_esc / (n * k)
    return esc_rate, total_esc, pal, inv_lut, esc_warp_off


def _finish_pack_bf16_exp3(
    weight: torch.Tensor,
    lib: ctypes.CDLL,
    stream_ptr: int,
    warps_k: int,
    total_esc: int,
    pal: torch.Tensor,
    inv_lut: torch.Tensor,
    esc_warp_off: torch.Tensor,
) -> PackedBF16Weight:
    n, k = int(weight.shape[0]), int(weight.shape[1])
    n_tiles = n >> 4
    k_tiles = k >> 6
    device = weight.device
    raw_bytes = n * k * 2

    sm = torch.empty((n_tiles, k_tiles, 2, 32, 16), dtype=torch.uint8, device=device)
    alloc_esc = max(total_esc, 1)
    esc_exp = torch.empty((alloc_esc,), dtype=torch.uint8, device=device)
    if total_esc == 0:
        esc_exp.zero_()
    exp3 = torch.empty((n_tiles, k_tiles, 3, 32), dtype=torch.int32, device=device)

    rc = lib.sm121_pack_bf16_exp3(
        n,
        k,
        weight.data_ptr(),
        inv_lut.data_ptr(),
        sm.data_ptr(),
        exp3.data_ptr(),
        esc_warp_off.data_ptr(),
        esc_exp.data_ptr(),
        stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(f"sm121_pack_bf16_exp3 failed: rc={rc}")

    packed_bytes = (
        sm.numel()
        + exp3.numel() * 4
        + pal.numel()
        + esc_warp_off.numel() * 4
        + total_esc
    )
    return PackedBF16Weight(
        mode="exp3",
        n=n,
        k=k,
        warps_k=warps_k,
        sm=sm,
        exp_codes=exp3,
        pal=pal,
        esc_warp_off=esc_warp_off,
        esc_exp=esc_exp,
        raw_bytes=raw_bytes,
        packed_bytes=packed_bytes,
        num_exceptions=total_esc,
    )


def pack_bf16_weight(
    weight: torch.Tensor,
    mode: ConcretePackMode = "exp3",
) -> PackedBF16Weight:
    """Losslessly GPU-pack a contiguous ``[N, K]`` BF16 weight (``N%16==0, K%64==0``)."""
    n, k = _validate_pack_weight(weight)
    if mode not in ("exp3", "exp4", "huff"):
        raise ValueError(f"Unsupported pack mode: {mode!r}")

    if mode == "huff":
        hlib = _load_huff_library()
        device = weight.device
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        n_tiles = n >> 4
        k_tiles = k >> 6
        warps_k = int(hlib.sm121_bf16_huff_warps_k(k))
        raw_bytes = n * k * 2
        sm = torch.empty(
            (n_tiles, k_tiles, 2, 32, 16), dtype=torch.uint8, device=device
        )
        enc_table = torch.empty((n_tiles, 256), dtype=torch.int16, device=device)
        esc_meta = torch.empty((n_tiles,), dtype=torch.int16, device=device)
        dec_lut = torch.empty((n_tiles, 256), dtype=torch.int16, device=device)
        rc = hlib.sm121_build_bf16_huff_tables(
            n,
            k,
            weight.data_ptr(),
            enc_table.data_ptr(),
            esc_meta.data_ptr(),
            dec_lut.data_ptr(),
            stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"sm121_build_bf16_huff_tables failed: rc={rc}")

        warp_word_counts = torch.empty(
            (n_tiles * warps_k,), dtype=torch.int32, device=device
        )
        rc = hlib.sm121_count_bf16_huff_words(
            n,
            k,
            weight.data_ptr(),
            enc_table.data_ptr(),
            esc_meta.data_ptr(),
            warp_word_counts.data_ptr(),
            stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"sm121_count_bf16_huff_words failed: rc={rc}")

        counts_i64 = warp_word_counts.to(torch.int64)
        cum_i64 = torch.cumsum(counts_i64, dim=0)
        total_steps = int(cum_i64[-1].item()) if cum_i64.numel() > 0 else 0
        if total_steps >= (1 << 31):
            raise OverflowError(
                f"HUFF stream exceeded int32 word-step range ({total_steps})"
            )
        warp_word_off = (cum_i64 - counts_i64).to(torch.int32).contiguous()

        # +4 zero-padded word steps at tail so initial 64-bit preload + final
        # refill never read past the allocation.
        huff_stream = torch.zeros(
            (total_steps + 4, 32), dtype=torch.int32, device=device
        )
        rc = hlib.sm121_pack_bf16_huff(
            n,
            k,
            weight.data_ptr(),
            enc_table.data_ptr(),
            esc_meta.data_ptr(),
            sm.data_ptr(),
            warp_word_off.data_ptr(),
            huff_stream.data_ptr(),
            stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"sm121_pack_bf16_huff failed: rc={rc}")

        packed_bytes = (
            sm.numel()
            + total_steps * 32 * 4
            + dec_lut.numel() * 2
            + warp_word_off.numel() * 4
        )
        return PackedBF16Weight(
            mode="huff",
            n=n,
            k=k,
            warps_k=warps_k,
            sm=sm,
            exp_codes=huff_stream,
            pal=dec_lut,
            esc_warp_off=warp_word_off,
            raw_bytes=raw_bytes,
            packed_bytes=packed_bytes,
            num_exceptions=0,
        )

    lib = _load_library()
    device = weight.device
    stream_ptr = torch.cuda.current_stream(device).cuda_stream
    warps_k = int(lib.sm121_bf16_packed_warps_k(k))

    if mode == "exp4":
        _, total_exc, pal, inv_lut, exc_off = _probe_bf16_exp4(weight, lib, stream_ptr)
        return _finish_pack_bf16_exp4(
            weight, lib, stream_ptr, warps_k, total_exc, pal, inv_lut, exc_off
        )

    # mode == "exp3": per-row 7-entry palette (eliminates cross-row scale spread
    # on dense.w1/shared.w1, cutting escapes from ~18% to ~2.4% at 0 extra cost).
    _, total_esc, pal, inv_lut, esc_warp_off = _probe_bf16_exp3(
        weight, lib, stream_ptr, warps_k
    )
    return _finish_pack_bf16_exp3(
        weight, lib, stream_ptr, warps_k, total_esc, pal, inv_lut, esc_warp_off
    )


def pack_bf16_weight_auto(
    weight: torch.Tensor,
    *,
    prefix: str = "",
) -> PackedBF16Weight | None:
    """Select and GPU-pack the fastest bit-exact format (``plain`` -> ``None``,
    ``exp4``, or ``exp3``) for ``weight`` without allocating buffers for rejected
    formats.

    Fallback chain:
      - Wave-tail small-N x large-K (``K>=5120, N/16<96``) -> ``None`` (plain, 0 B VRAM)
      - Huge matrices (``N*K>=1e8``, e.g. ``lm_head``) -> ``exp3`` (if esc <= max_esc, else ``None``)
      - Otherwise -> probe ``exp4`` (accept if exc <= 0.5%) -> probe ``exp3`` (accept
        if esc <= 8.0%) -> ``None`` (plain, 0 B VRAM).
    """
    n, k = _validate_pack_weight(weight)
    candidate = select_auto_pack_candidate(n, k)
    if candidate == "plain":
        return None

    lib = _load_library()
    stream_ptr = torch.cuda.current_stream(weight.device).cuda_stream
    warps_k = int(lib.sm121_bf16_packed_warps_k(k))
    max_exp4_exc = get_sm121_bf16_auto_exp4_max_exc()
    max_exp3_esc = get_sm121_bf16_auto_exp3_max_esc()

    if candidate == "exp4":
        exc_rate, total_exc, pal, inv_lut, exc_off = _probe_bf16_exp4(
            weight, lib, stream_ptr
        )
        if exc_rate <= max_exp4_exc:
            return _finish_pack_bf16_exp4(
                weight, lib, stream_ptr, warps_k, total_exc, pal, inv_lut, exc_off
            )
        # Drop EXP4 probe buffers before probing EXP3 (zero EXP4 weight allocation).
        del pal, inv_lut, exc_off

    esc_rate, total_esc, pal3, inv_lut3, esc_warp_off = _probe_bf16_exp3(
        weight, lib, stream_ptr, warps_k
    )
    if esc_rate <= max_exp3_esc:
        return _finish_pack_bf16_exp3(
            weight, lib, stream_ptr, warps_k, total_esc, pal3, inv_lut3, esc_warp_off
        )
    logger.debug(
        "SM121 BF16 auto pack: skipping %s (%d,%d) to plain (exp3 esc %.2f%% > %.1f%%)",
        prefix or "<weight>",
        n,
        k,
        100.0 * esc_rate,
        100.0 * max_exp3_esc,
    )
    return None


def unpack_bf16_weight(packed: PackedBF16Weight) -> torch.Tensor:
    """Losslessly unpack ``PackedBF16Weight`` back to bit-identical ``[N, K]`` BF16."""
    device = packed.sm.device
    stream_ptr = torch.cuda.current_stream(device).cuda_stream
    w_out = torch.empty((packed.n, packed.k), dtype=torch.bfloat16, device=device)
    if packed.mode == "exp4":
        lib = _load_library()
        assert (
            packed.exc_off is not None
            and packed.exc_meta is not None
            and packed.exc_val is not None
        )
        rc = lib.sm121_unpack_bf16_exp4(
            packed.n,
            packed.k,
            packed.sm.data_ptr(),
            packed.exp_codes.data_ptr(),
            packed.pal.data_ptr(),
            packed.exc_off.data_ptr(),
            packed.exc_meta.data_ptr(),
            packed.exc_val.data_ptr(),
            w_out.data_ptr(),
            stream_ptr,
        )
    elif packed.mode == "huff":
        hlib = _load_huff_library()
        assert packed.esc_warp_off is not None
        rc = hlib.sm121_unpack_bf16_huff(
            packed.n,
            packed.k,
            packed.sm.data_ptr(),
            packed.pal.data_ptr(),
            packed.esc_warp_off.data_ptr(),
            packed.exp_codes.data_ptr(),
            w_out.data_ptr(),
            stream_ptr,
        )
    else:
        lib = _load_library()
        assert packed.esc_warp_off is not None and packed.esc_exp is not None
        rc = lib.sm121_unpack_bf16_exp3(
            packed.n,
            packed.k,
            packed.sm.data_ptr(),
            packed.exp_codes.data_ptr(),
            packed.pal.data_ptr(),
            packed.esc_warp_off.data_ptr(),
            packed.esc_exp.data_ptr(),
            w_out.data_ptr(),
            stream_ptr,
        )
    if rc != 0:
        raise RuntimeError(f"sm121_unpack_bf16_{packed.mode} failed: rc={rc}")
    return w_out


def sm121_bf16_mma_gemv_into(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    out_fp32: bool = False,
    *,
    row_start: int = 0,
    row_count: int | None = None,
    skip_start: int | None = None,
    skip_len: int = 0,
    add_out: bool = False,
    x_col_offset: int = 0,
) -> None:
    """In-place uncompressed exact MMA BF16 GEMV supporting strided X, row subset,
    and exact output accumulation."""
    m = int(x.shape[0])
    n, k = int(weight.shape[0]), int(weight.shape[1])
    x_col_off = int(x_col_offset)
    rcount = n if row_count is None else int(row_count)
    sstart = n if skip_start is None else int(skip_start)
    if m == 0 or n == 0 or rcount == 0:
        return
    if x.ndim != 2 or x.stride(1) != 1 or x_col_off < 0 or x_col_off + k > int(x.shape[1]):
        raise ValueError(
            f"sm121_bf16_mma_gemv_into invalid x shape={tuple(x.shape)} "
            f"stride={tuple(x.stride())} x_col_offset={x_col_off} for K={k}"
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
        rc = lib.sm121_launch_bf16_mma_gemv(
            m,
            n,
            k,
            1 if out_fp32 else 0,
            x_ptr,
            weight.data_ptr(),
            out.data_ptr(),
            stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(
                f"sm121_launch_bf16_mma_gemv failed rc={rc} "
                f"(M={m}, N={n}, K={k}, out_fp32={out_fp32})"
            )
        return
    lib = _load_subset_library()
    rc = lib.sm121_launch_bf16_mma_gemv_v2(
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
        x_ptr,
        weight.data_ptr(),
        out.data_ptr(),
        stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(
            f"sm121_launch_bf16_mma_gemv_v2 failed rc={rc} "
            f"(M={m}, N={n}, K={k}, x_stride={x_stride}, x_col_offset={x_col_off}, "
            f"subset=({row_start},{rcount},{sstart},{skip_len}), "
            f"out_fp32={out_fp32}, add_out={add_out})"
        )


def sm121_bf16_packed_gemv_into(
    x: torch.Tensor,
    packed: PackedBF16Weight,
    out: torch.Tensor,
    out_fp32: bool = False,
    *,
    row_start: int = 0,
    row_count: int | None = None,
    skip_start: int | None = None,
    skip_len: int = 0,
    add_out: bool = False,
    x_col_offset: int = 0,
    force_splitk: bool | None = None,
) -> None:
    """In-place lossless-packed MMA BF16 GEMV supporting strided X, row subset
    (16-row tile granularity), and exact output accumulation."""
    m = int(x.shape[0])
    n, k = packed.n, packed.k
    x_col_off = int(x_col_offset)
    if x.ndim != 2 or x.stride(1) != 1 or x_col_off < 0 or x_col_off + k > int(x.shape[1]):
        raise ValueError(
            f"sm121_bf16_packed_gemv_into invalid x shape={tuple(x.shape)} "
            f"stride={tuple(x.stride())} x_col_offset={x_col_off} for K={k}"
        )
    rcount = n if row_count is None else int(row_count)
    sstart = n if skip_start is None else int(skip_start)
    if m == 0 or n == 0 or rcount == 0:
        return
    if packed.mode == "huff":
        raise ValueError("Row-subset / in-place add is not supported for HUFF mode")
    x_ptr = x.data_ptr() + x_col_off * 2
    x_stride = int(x.stride(0)) if m > 1 else k
    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
    is_default_full = (
        int(row_start) == 0
        and rcount == n
        and int(skip_len) == 0
        and (m <= 1 or x_stride == k)
        and not add_out
    )
    lib = _load_library() if is_default_full else _load_subset_library()
    if packed.mode == "exp4":
        assert (
            packed.exc_off is not None
            and packed.exc_meta is not None
            and packed.exc_val is not None
        )
        if is_default_full:
            rc = lib.sm121_launch_bf16_exp4_gemv(
                m,
                n,
                k,
                1 if out_fp32 else 0,
                x_ptr,
                packed.sm.data_ptr(),
                packed.exp_codes.data_ptr(),
                packed.pal.data_ptr(),
                packed.exc_off.data_ptr(),
                packed.exc_meta.data_ptr(),
                packed.exc_val.data_ptr(),
                out.data_ptr(),
                stream_ptr,
            )
        else:
            rc = lib.sm121_launch_bf16_exp4_gemv_v2(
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
                x_ptr,
                packed.sm.data_ptr(),
                packed.exp_codes.data_ptr(),
                packed.pal.data_ptr(),
                packed.exc_off.data_ptr(),
                packed.exc_meta.data_ptr(),
                packed.exc_val.data_ptr(),
                out.data_ptr(),
                stream_ptr,
            )
    else:
        assert packed.esc_warp_off is not None and packed.esc_exp is not None
        use_splitk = (
            _should_use_exp3_splitk(packed)
            if force_splitk is None
            else (bool(force_splitk) and packed.warps_k > 1)
        )
        if use_splitk:
            tile_count = rcount >> 4
            partial = torch.empty(
                (tile_count * packed.warps_k * 128,),
                dtype=torch.float32,
                device=x.device,
            )
            if is_default_full:
                rc = lib.sm121_launch_bf16_exp3_gemv_splitk(
                    m,
                    n,
                    k,
                    1 if out_fp32 else 0,
                    x_ptr,
                    packed.sm.data_ptr(),
                    packed.exp_codes.data_ptr(),
                    packed.pal.data_ptr(),
                    packed.esc_warp_off.data_ptr(),
                    packed.esc_exp.data_ptr(),
                    partial.data_ptr(),
                    out.data_ptr(),
                    stream_ptr,
                )
            else:
                rc = lib.sm121_launch_bf16_exp3_gemv_splitk_v2(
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
                    x_ptr,
                    packed.sm.data_ptr(),
                    packed.exp_codes.data_ptr(),
                    packed.pal.data_ptr(),
                    packed.esc_warp_off.data_ptr(),
                    packed.esc_exp.data_ptr(),
                    partial.data_ptr(),
                    out.data_ptr(),
                    stream_ptr,
                )
        elif is_default_full:
            rc = lib.sm121_launch_bf16_exp3_gemv(
                m,
                n,
                k,
                1 if out_fp32 else 0,
                x_ptr,
                packed.sm.data_ptr(),
                packed.exp_codes.data_ptr(),
                packed.pal.data_ptr(),
                packed.esc_warp_off.data_ptr(),
                packed.esc_exp.data_ptr(),
                out.data_ptr(),
                stream_ptr,
            )
        else:
            rc = lib.sm121_launch_bf16_exp3_gemv_v2(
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
                x_ptr,
                packed.sm.data_ptr(),
                packed.exp_codes.data_ptr(),
                packed.pal.data_ptr(),
                packed.esc_warp_off.data_ptr(),
                packed.esc_exp.data_ptr(),
                out.data_ptr(),
                stream_ptr,
            )
    if rc != 0:
        raise RuntimeError(
            f"sm121_launch_bf16_{packed.mode}_gemv_v2 failed rc={rc} "
            f"(M={m}, N={n}, K={k}, x_stride={x_stride}, x_col_offset={x_col_off}, "
            f"subset=({row_start},{rcount},{sstart},{skip_len}), "
            f"out_fp32={out_fp32}, add_out={add_out})"
        )


def sm121_bf16_mma_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    out_fp32: bool = False,
) -> torch.Tensor:
    """Uncompressed exact Tensor-Core MMA BF16 GEMV (M <= 8, N%16==0, K%64==0)."""
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(weight.shape[0])
    out_dtype = torch.float32 if out_fp32 else torch.bfloat16
    out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    if m == 0 or n == 0:
        return out
    lib = _load_library()
    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
    rc = lib.sm121_launch_bf16_mma_gemv(
        m,
        n,
        k,
        1 if out_fp32 else 0,
        x.data_ptr(),
        weight.data_ptr(),
        out.data_ptr(),
        stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(
            f"sm121_launch_bf16_mma_gemv failed rc={rc} "
            f"(M={m}, N={n}, K={k}, out_fp32={out_fp32})"
        )
    return out


def sm121_bf16_packed_gemv(
    x: torch.Tensor,
    packed: PackedBF16Weight,
    out_fp32: bool = False,
    *,
    force_splitk: bool | None = None,
) -> torch.Tensor:
    """Bit-exact lossless-packed Tensor-Core MMA BF16 GEMV (M <= 8)."""
    m, k = int(x.shape[0]), int(x.shape[1])
    if k != packed.k:
        raise ValueError(f"K mismatch: x has K={k}, packed has K={packed.k}")
    out_dtype = torch.float32 if out_fp32 else torch.bfloat16
    out = torch.empty((m, packed.n), dtype=out_dtype, device=x.device)
    if m == 0 or packed.n == 0:
        return out
    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
    if packed.mode == "exp4":
        lib = _load_library()
        assert (
            packed.exc_off is not None
            and packed.exc_meta is not None
            and packed.exc_val is not None
        )
        rc = lib.sm121_launch_bf16_exp4_gemv(
            m,
            packed.n,
            packed.k,
            1 if out_fp32 else 0,
            x.data_ptr(),
            packed.sm.data_ptr(),
            packed.exp_codes.data_ptr(),
            packed.pal.data_ptr(),
            packed.exc_off.data_ptr(),
            packed.exc_meta.data_ptr(),
            packed.exc_val.data_ptr(),
            out.data_ptr(),
            stream_ptr,
        )
    elif packed.mode == "huff":
        hlib = _load_huff_library()
        assert packed.esc_warp_off is not None
        use_splitk = (
            _should_use_exp3_splitk(packed)
            if force_splitk is None
            else (bool(force_splitk) and packed.warps_k > 1)
        )
        if use_splitk:
            n_tiles = packed.n >> 4
            partial = torch.empty(
                (n_tiles * packed.warps_k * 128,),
                dtype=torch.float32,
                device=x.device,
            )
            rc = hlib.sm121_launch_bf16_huff_gemv_splitk(
                m,
                packed.n,
                packed.k,
                1 if out_fp32 else 0,
                x.data_ptr(),
                packed.sm.data_ptr(),
                packed.pal.data_ptr(),
                packed.esc_warp_off.data_ptr(),
                packed.exp_codes.data_ptr(),
                partial.data_ptr(),
                out.data_ptr(),
                stream_ptr,
            )
        else:
            rc = hlib.sm121_launch_bf16_huff_gemv(
                m,
                packed.n,
                packed.k,
                1 if out_fp32 else 0,
                x.data_ptr(),
                packed.sm.data_ptr(),
                packed.pal.data_ptr(),
                packed.esc_warp_off.data_ptr(),
                packed.exp_codes.data_ptr(),
                out.data_ptr(),
                stream_ptr,
            )
    else:
        lib = _load_library()
        assert packed.esc_warp_off is not None and packed.esc_exp is not None
        use_splitk = (
            _should_use_exp3_splitk(packed)
            if force_splitk is None
            else (bool(force_splitk) and packed.warps_k > 1)
        )
        if use_splitk:
            n_tiles = packed.n >> 4
            partial = torch.empty(
                (n_tiles * packed.warps_k * 128,),
                dtype=torch.float32,
                device=x.device,
            )
            rc = lib.sm121_launch_bf16_exp3_gemv_splitk(
                m,
                packed.n,
                packed.k,
                1 if out_fp32 else 0,
                x.data_ptr(),
                packed.sm.data_ptr(),
                packed.exp_codes.data_ptr(),
                packed.pal.data_ptr(),
                packed.esc_warp_off.data_ptr(),
                packed.esc_exp.data_ptr(),
                partial.data_ptr(),
                out.data_ptr(),
                stream_ptr,
            )
        else:
            rc = lib.sm121_launch_bf16_exp3_gemv(
                m,
                packed.n,
                packed.k,
                1 if out_fp32 else 0,
                x.data_ptr(),
                packed.sm.data_ptr(),
                packed.exp_codes.data_ptr(),
                packed.pal.data_ptr(),
                packed.esc_warp_off.data_ptr(),
                packed.esc_exp.data_ptr(),
                out.data_ptr(),
                stream_ptr,
            )
    if rc != 0:
        raise RuntimeError(
            f"sm121_launch_bf16_{packed.mode}_gemv failed rc={rc} "
            f"(M={m}, N={packed.n}, K={packed.k}, out_fp32={out_fp32})"
        )
    return out


def _evict_packed_key(key: tuple[int, int, int, str], entry: PackedBF16Weight) -> None:
    if _PACKED_CACHE.get(key) is entry:
        _PACKED_CACHE.pop(key, None)


def _storage_owner(weight: torch.Tensor) -> torch.Tensor:
    base = getattr(weight, "_base", None)
    return base if isinstance(base, torch.Tensor) else weight


def _record_excluded_key(
    key: tuple[int, int, int, str], owner: torch.Tensor
) -> None:
    if key not in _EXCLUDED_KEYS:
        _EXCLUDED_KEYS.add(key)
        weakref.finalize(owner, _EXCLUDED_KEYS.discard, key)


def maybe_pack_bf16_weight(
    weight: torch.Tensor,
    *,
    prefix: str = "",
) -> PackedBF16Weight | None:
    """Eagerly pack ``weight`` and register it in the O(1) decode dispatch cache.

    No-op if ``VLLM_MISTRAL5_SM121_BF16_LOSSLESS_PACK`` is OFF, shape is
    ineligible, prefix is excluded, ``auto`` selects ``plain`` (0 B extra VRAM),
    or CUDA stream capture is active.
    """
    mode = get_sm121_bf16_lossless_pack_mode()
    if mode is None:
        return None
    if not is_shape_eligible_for_mma_or_pack(weight):
        return None
    ptr = weight.data_ptr()
    owner = _storage_owner(weight)
    if _is_excluded_prefix(prefix):
        if ptr not in _EXCLUDED_PTRS:
            _EXCLUDED_PTRS.add(ptr)
            weakref.finalize(owner, _EXCLUDED_PTRS.discard, ptr)
        return None
    if ptr in _EXCLUDED_PTRS:
        return None
    if not warmup_sm121_bf16_packed_gemv():
        return None

    n, k = int(weight.shape[0]), int(weight.shape[1])
    key = (ptr, n, k, mode)
    if key in _EXCLUDED_KEYS:
        return None
    cached = _PACKED_CACHE.get(key)
    if cached is not None and cached.owner_ref is not None and cached.owner_ref() is owner:
        return cached

    if torch.cuda.is_current_stream_capturing():
        shape_key = (n, k)
        if shape_key not in _LOGGED_CAPTURE_FALLBACK:
            _LOGGED_CAPTURE_FALLBACK.add(shape_key)
            logger.warning(
                "SM121 BF16 lossless pack (%s) skipped during CUDA graph capture "
                "for unpacked weight shape=%s (falling back to plain/MMA)",
                mode,
                shape_key,
            )
        return None

    packed: PackedBF16Weight | None
    if mode == "auto":
        packed = pack_bf16_weight_auto(weight, prefix=prefix)
        if packed is None:
            _record_excluded_key(key, owner)
            _PACK_STATS["skipped_plain"] += 1
            _PACK_STATS["skipped_raw_bytes"] += n * k * 2
            return None
    elif mode == "exp4":
        lib = _load_library()
        stream_ptr = torch.cuda.current_stream(weight.device).cuda_stream
        warps_k = int(lib.sm121_bf16_packed_warps_k(k))
        max_exp4_exc = get_sm121_bf16_auto_exp4_max_exc()
        exc_rate, total_exc, pal, inv_lut, exc_off = _probe_bf16_exp4(
            weight, lib, stream_ptr
        )
        if exc_rate <= max_exp4_exc:
            packed = _finish_pack_bf16_exp4(
                weight, lib, stream_ptr, warps_k, total_exc, pal, inv_lut, exc_off
            )
        else:
            # High-exception matrices (e.g. dense.w1/w2, shared.w1/w2) suffer
            # warp-0 atomicAdd contention in EXP4; fall back to EXP3 before
            # allocating EXP4 weight/exception buffers.
            logger.info(
                "SM121 BF16 EXP4 exception rate %.2f%% > %.2f%% for %s %s; using EXP3",
                100.0 * exc_rate,
                100.0 * max_exp4_exc,
                prefix or "<weight>",
                (n, k),
            )
            del pal, inv_lut, exc_off
            max_esc = get_sm121_bf16_exp3_max_esc()
            esc_rate, total_esc, pal3, inv_lut3, esc_warp_off = _probe_bf16_exp3(
                weight, lib, stream_ptr, warps_k
            )
            if esc_rate > max_esc:
                logger.info(
                    "SM121 BF16 EXP3 fallback escape rate %.2f%% > %.1f%% for %s %s; "
                    "keeping plain GEMV",
                    100.0 * esc_rate,
                    100.0 * max_esc,
                    prefix or "<weight>",
                    (n, k),
                )
                _record_excluded_key(key, owner)
                _PACK_STATS["skipped_plain"] += 1
                _PACK_STATS["skipped_raw_bytes"] += n * k * 2
                return None
            packed = _finish_pack_bf16_exp3(
                weight, lib, stream_ptr, warps_k, total_esc, pal3, inv_lut3, esc_warp_off
            )
    elif mode == "exp3":
        lib = _load_library()
        stream_ptr = torch.cuda.current_stream(weight.device).cuda_stream
        warps_k = int(lib.sm121_bf16_packed_warps_k(k))
        max_esc = get_sm121_bf16_exp3_max_esc()
        esc_rate, total_esc, pal3, inv_lut3, esc_warp_off = _probe_bf16_exp3(
            weight, lib, stream_ptr, warps_k
        )
        if esc_rate > max_esc:
            logger.info(
                "SM121 BF16 EXP3 escape rate %.2f%% > %.1f%% for %s %s; "
                "keeping baseline 1row GEMV",
                100.0 * esc_rate,
                100.0 * max_esc,
                prefix or "<weight>",
                (n, k),
            )
            _record_excluded_key(key, owner)
            _PACK_STATS["skipped_plain"] += 1
            _PACK_STATS["skipped_raw_bytes"] += n * k * 2
            return None
        packed = _finish_pack_bf16_exp3(
            weight, lib, stream_ptr, warps_k, total_esc, pal3, inv_lut3, esc_warp_off
        )
    else:
        packed = pack_bf16_weight(weight, mode=mode)

    packed.owner_ref = weakref.ref(owner)
    _PACKED_CACHE[key] = packed
    weakref.finalize(owner, _evict_packed_key, key, packed)

    _PACK_STATS["count"] += 1
    _PACK_STATS[f"{packed.mode}_count"] += 1
    _PACK_STATS["raw_bytes"] += packed.raw_bytes
    _PACK_STATS["packed_bytes"] += packed.packed_bytes
    _PACK_STATS["exceptions"] += packed.num_exceptions
    if _PACK_STATS["count"] in (1, 16, 64, 128, 192, 256, 384):
        raw_mb = _PACK_STATS["raw_bytes"] / 1e6
        pk_mb = _PACK_STATS["packed_bytes"] / 1e6
        skip_mb = _PACK_STATS["skipped_raw_bytes"] / 1e6
        ratio = pk_mb / raw_mb if raw_mb > 0 else 1.0
        logger.info(
            "SM121 BF16 lossless pack (%s): %d packed (exp4=%d exp3=%d huff=%d) "
            "+ %d plain-skipped (%.1f MB saved), %.1f MB -> %.1f MB (%.3fx, %.2f b/w)",
            mode,
            _PACK_STATS["count"],
            _PACK_STATS["exp4_count"],
            _PACK_STATS["exp3_count"],
            _PACK_STATS["huff_count"],
            _PACK_STATS["skipped_plain"],
            skip_mb,
            raw_mb,
            pk_mb,
            ratio,
            16.0 * ratio,
        )
    return packed


def cached_decode_weight(weight: torch.Tensor) -> PackedBF16Weight | None:
    """Read-only capture lookup. Never probe, pack, or change the dispatch cache."""
    mode = get_sm121_bf16_lossless_pack_mode()
    if mode is None or not is_shape_eligible_for_mma_or_pack(weight):
        return None
    ptr = weight.data_ptr()
    key = (ptr, int(weight.shape[0]), int(weight.shape[1]), mode)
    if ptr in _EXCLUDED_PTRS or key in _EXCLUDED_KEYS:
        return None
    cached = _PACKED_CACHE.get(key)
    if cached is not None and cached.owner_ref is not None:
        if cached.owner_ref() is _storage_owner(weight):
            return cached
    return None


def can_use_sm121_bf16_subset_gemv(weight: torch.Tensor) -> bool:
    """Return True when ``weight`` can run via row-subset / add-out SM121 BF16 GEMV
    (plain, MMA, EXP4, EXP3, or EXP3 split-K; excludes HUFF).

    Pure metadata check (no ``data_ptr()``), safe under ``torch.compile``.
    """
    if (
        not isinstance(weight, torch.Tensor)
        or not weight.is_cuda
        or weight.dtype != torch.bfloat16
        or weight.ndim != 2
        or not weight.is_contiguous()
    ):
        return False
    pack_mode = get_sm121_bf16_lossless_pack_mode()
    if pack_mode == "huff":
        return False
    return True


def maybe_dispatch_packed_or_mma_gemv_into(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    out_fp32: bool,
    *,
    row_start: int = 0,
    row_count: int | None = None,
    skip_start: int | None = None,
    skip_len: int = 0,
    add_out: bool = False,
    x_col_offset: int = 0,
) -> bool:
    """In-place packed/MMA dispatch supporting strided X, row subset, and exact add.

    Returns ``True`` if handled by packed/MMA, or ``False`` to fall through to
    the baseline plain ``_sm121_bf16_gemv.cu`` kernel.
    """
    pack_mode = get_sm121_bf16_lossless_pack_mode()
    use_mma = is_sm121_bf16_mma_decode_enabled()
    if pack_mode is None and not use_mma:
        return False
    m = int(x.shape[0])
    n, k = int(weight.shape[0]), int(weight.shape[1])
    x_col_off = int(x_col_offset)
    x_ptr = x.data_ptr() + x_col_off * 2
    x_stride = int(x.stride(0)) if m > 1 else k
    if (
        not is_shape_eligible_for_mma_or_pack(weight)
        or x.ndim != 2
        or x.stride(1) != 1
        or x_col_off < 0
        or x_col_off + k > int(x.shape[1])
        or x_stride < k
        or (x_stride & 1) != 0
        or (x_ptr & 3) != 0
        or not (1 <= m <= 8)
    ):
        return False
    if not warmup_sm121_bf16_packed_gemv():
        return False

    rcount = n if row_count is None else int(row_count)
    sstart = n if skip_start is None else int(skip_start)

    def _check_tile_align() -> None:
        if (
            (row_start & 15) != 0
            or (rcount & 15) != 0
            or (sstart & 15) != 0
            or (skip_len & 15) != 0
        ):
            raise ValueError(
                f"Packed/MMA row-subset requires 16-row alignment, got "
                f"({row_start}, {rcount}, {sstart}, {skip_len})"
            )

    if pack_mode is not None:
        ptr = weight.data_ptr()
        key = (ptr, n, k, pack_mode)
        if ptr in _EXCLUDED_PTRS or key in _EXCLUDED_KEYS:
            if use_mma:
                _check_tile_align()
                sm121_bf16_mma_gemv_into(
                    x,
                    weight,
                    out,
                    out_fp32=out_fp32,
                    row_start=row_start,
                    row_count=rcount,
                    skip_start=sstart,
                    skip_len=skip_len,
                    add_out=add_out,
                    x_col_offset=x_col_off,
                )
                return True
            return False
        packed = maybe_pack_bf16_weight(weight)
        if packed is not None:
            if packed.mode == "huff":
                raise ValueError(
                    "Row-subset / in-place add is not supported for HUFF mode"
                )
            _check_tile_align()
            sm121_bf16_packed_gemv_into(
                x,
                packed,
                out,
                out_fp32=out_fp32,
                row_start=row_start,
                row_count=rcount,
                skip_start=sstart,
                skip_len=skip_len,
                add_out=add_out,
                x_col_offset=x_col_off,
            )
            return True
        if use_mma:
            _check_tile_align()
            sm121_bf16_mma_gemv_into(
                x,
                weight,
                out,
                out_fp32=out_fp32,
                row_start=row_start,
                row_count=rcount,
                skip_start=sstart,
                skip_len=skip_len,
                add_out=add_out,
                x_col_offset=x_col_off,
            )
            return True
        return False

    _check_tile_align()
    sm121_bf16_mma_gemv_into(
        x,
        weight,
        out,
        out_fp32=out_fp32,
        row_start=row_start,
        row_count=rcount,
        skip_start=sstart,
        skip_len=skip_len,
        add_out=add_out,
        x_col_offset=x_col_off,
    )
    return True


def maybe_dispatch_packed_or_mma_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    out_fp32: bool,
) -> torch.Tensor | None:
    """Return GEMV output if lossless-packed or uncompressed MMA decode is active
    and eligible for ``(x, weight)``; otherwise return ``None`` to fall through
    to the baseline 1-row/multirow BF16 GEMV kernel."""
    pack_mode = get_sm121_bf16_lossless_pack_mode()
    use_mma = is_sm121_bf16_mma_decode_enabled()
    if pack_mode is None and not use_mma:
        return None
    if (
        not is_shape_eligible_for_mma_or_pack(weight)
        or (x.data_ptr() & 3) != 0
        or not (1 <= int(x.shape[0]) <= 8)
    ):
        return None
    if not warmup_sm121_bf16_packed_gemv():
        return None

    if pack_mode is not None:
        ptr = weight.data_ptr()
        key = (ptr, int(weight.shape[0]), int(weight.shape[1]), pack_mode)
        if ptr in _EXCLUDED_PTRS or key in _EXCLUDED_KEYS:
            return sm121_bf16_mma_gemv(x, weight, out_fp32=out_fp32) if use_mma else None
        packed = maybe_pack_bf16_weight(weight)
        if packed is not None:
            return sm121_bf16_packed_gemv(x, packed, out_fp32=out_fp32)
        # Excluded (plain-selected by auto, extreme escape rate, or unpacked during
        # CUDA graph capture): fall through cleanly to baseline plain/MMA kernel.
        return sm121_bf16_mma_gemv(x, weight, out_fp32=out_fp32) if use_mma else None

    return sm121_bf16_mma_gemv(x, weight, out_fp32=out_fp32)


def evict_packed_bf16_weight(weight: torch.Tensor) -> bool:
    """Evict any cached packed entry for ``weight`` and return whether one existed."""
    ptr = weight.data_ptr()
    removed = False
    for key in [k for k in _PACKED_CACHE if k[0] == ptr]:
        _PACKED_CACHE.pop(key, None)
        removed = True
    for key in [k for k in _EXCLUDED_KEYS if k[0] == ptr]:
        _EXCLUDED_KEYS.discard(key)
    return removed


def clear_packed_cache() -> None:
    """Clear the packed weight cache (for tests)."""
    _PACKED_CACHE.clear()
    _EXCLUDED_PTRS.clear()
    _EXCLUDED_KEYS.clear()
    _PACK_STATS.update(
        count=0,
        exp4_count=0,
        exp3_count=0,
        huff_count=0,
        skipped_plain=0,
        raw_bytes=0,
        packed_bytes=0,
        skipped_raw_bytes=0,
        exceptions=0,
    )
    _LOGGED_CAPTURE_FALLBACK.clear()
