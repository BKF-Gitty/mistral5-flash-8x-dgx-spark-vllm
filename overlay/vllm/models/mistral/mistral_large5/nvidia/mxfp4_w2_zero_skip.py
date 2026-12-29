# SPDX-License-Identifier: Apache-2.0
"""Opt-in exact tiled column-ordered MXFP4 MoE w2 zero-skipping decode kernel (M <= 8).

Enabled via ``VLLM_MISTRAL5_MOE_W2_ZERO_SKIP=1`` (default OFF).
Keeps Humming's tiled w2 layout untouched for prefill (M > 8) and builds a
bit-exact tiled column-ordered copy of w2 (N_TILE=256 -> 128B full L2 cache
line per active column, 256B contiguous scale block, +0.349 GiB/layer ->
+12.90 GiB/rank across 36 target + 1 MTP MoE layers at TP8, automatically
accounted for by vLLM before KV cache profiling).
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

ENV_MOE_W2_ZERO_SKIP = "VLLM_MISTRAL5_MOE_W2_ZERO_SKIP"
ENV_MOE_W2_ZERO_SKIP_GROUP = "VLLM_MISTRAL5_MOE_W2_ZERO_SKIP_GROUP"
ENV_MOE_W2_ZERO_SKIP_KSPLITS = "VLLM_MISTRAL5_MOE_W2_ZERO_SKIP_KSPLITS"
_FALSY = frozenset(("", "0", "false", "no", "off"))

_MAX_M = 8
_MAX_PAIRS = 128
_MAX_PARTIAL_SLOTS = 512
_MAX_KSPLITS = 28
_N_TILE = 256

_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_AVAILABLE: bool | None = None
_WORKSPACES: dict[int, dict[str, torch.Tensor]] = {}
_ALLOC_STATS = {"layers": 0, "bytes": 0}


def is_moe_w2_zero_skip_enabled() -> bool:
    """Whether ``VLLM_MISTRAL5_MOE_W2_ZERO_SKIP=1`` is enabled (default OFF)."""
    raw = os.getenv(ENV_MOE_W2_ZERO_SKIP)
    if raw is None:
        return False
    return raw.strip().lower() not in _FALSY


def _use_expert_grouping() -> bool:
    """Whether to group shared experts into union slots (default OFF in V3:
    inline-ballot L2-cached per-pair kernel eliminates the prep kernel and is
    faster across M=1..8 with 0-bit parity)."""
    raw = os.getenv(ENV_MOE_W2_ZERO_SKIP_GROUP)
    if raw is None:
        return False
    return raw.strip().lower() not in _FALSY


def _get_k_splits(k_splits: int | None = None) -> int:
    """Return explicit k_splits override, or 0 for C auto-select (14/7/4)."""
    if k_splits is not None:
        return max(0, min(_MAX_KSPLITS, int(k_splits)))
    raw = os.getenv(ENV_MOE_W2_ZERO_SKIP_KSPLITS)
    if raw is None or not raw.strip():
        return 0
    try:
        return max(0, min(_MAX_KSPLITS, int(raw.strip())))
    except ValueError:
        return 0


def _cache_dir() -> Path:
    env_dir = os.getenv("VLLM_MISTRAL5_W2_ZERO_SKIP_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    if os.path.isdir("/cache") and os.access("/cache", os.W_OK):
        return Path("/cache/vllm/mxfp4_w2_zero_skip")
    return Path.home() / ".cache" / "vllm" / "mxfp4_w2_zero_skip"


def _cuda_arch_flag() -> str:
    major, minor = torch.cuda.get_device_capability()
    suffix = "a" if major >= 9 else ""
    return f"sm_{major}{minor}{suffix}"


def _load_library() -> ctypes.CDLL:
    cu_path = Path(__file__).with_name("_mxfp4_w2_zero_skip.cu")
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
    so_path = out_dir / f"mxfp4_w2_zero_skip_{key}.so"
    if not so_path.is_file():
        t0 = time.perf_counter()
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".mxfp4_w2_zero_skip_{key}_", suffix=".so", dir=str(out_dir)
        )
        os.close(fd)
        try:
            # No --use_fast_math: preserve exact IEEE FP32 accumulation.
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
                "ML5 MXFP4 w2 zero-skip extension compiled in %.2fs (%s)",
                time.perf_counter() - t0,
                so_path.name,
            )
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    lib = ctypes.CDLL(str(so_path))
    i32 = ctypes.c_int
    u64 = ctypes.c_uint64

    lib.ml5_mxfp4_w2_repack_col.restype = i32
    lib.ml5_mxfp4_w2_repack_col.argtypes = [
        i32, i32, i32, u64, u64, u64, u64, u64,
    ]

    lib.ml5_mxfp4_w2_zero_skip_pairs.restype = i32
    lib.ml5_mxfp4_w2_zero_skip_pairs.argtypes = [
        i32, i32, i32, i32, i32, i32, i32, i32,
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
    ]

    lib.ml5_mxfp4_w2_zero_skip_fused.restype = i32
    lib.ml5_mxfp4_w2_zero_skip_fused.argtypes = [
        i32, i32, i32, i32, i32, i32, i32, i32,
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
    ]

    lib.ml5_mxfp4_w2_zero_skip_stage_group.restype = i32
    lib.ml5_mxfp4_w2_zero_skip_stage_group.argtypes = [
        i32, i32, i32, i32,
        u64, u64, u64, u64, u64, u64, u64,
    ]

    lib.ml5_mxfp4_w2_zero_skip_stage_prep.restype = i32
    lib.ml5_mxfp4_w2_zero_skip_stage_prep.argtypes = [
        i32, i32, i32, i32, i32,
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
    ]

    lib.ml5_mxfp4_w2_zero_skip_stage_gemv.restype = i32
    lib.ml5_mxfp4_w2_zero_skip_stage_gemv.argtypes = [
        i32, i32, i32, i32, i32, i32, i32,
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
    ]

    lib.ml5_mxfp4_w2_zero_skip_stage_sum.restype = i32
    lib.ml5_mxfp4_w2_zero_skip_stage_sum.argtypes = [
        i32, i32, i32, i32, i32, i32, i32,
        u64, u64, u64, u64, u64,
    ]

    _LIB_CACHE[key] = lib
    return lib


def warmup_mxfp4_w2_zero_skip() -> bool:
    """Eagerly compile/load the CUDA library before CUDA graph capture."""
    global _AVAILABLE
    if _AVAILABLE is not None:
        return _AVAILABLE
    if not torch.cuda.is_available():
        _AVAILABLE = False
        return False
    try:
        _load_library()
        _AVAILABLE = True
    except Exception as exc:  # noqa: BLE001
        logger.warning("ML5 MXFP4 w2 zero-skip kernel unavailable: %s", exc)
        _AVAILABLE = False
    return _AVAILABLE


def _get_workspace(
    device: torch.device, *, min_n_stride: int = 1536, min_k_in: int = 1792
) -> dict[str, torch.Tensor]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    ws = _WORKSPACES.get(dev_idx)
    if (
        ws is not None
        and ws["partial_fp32"].shape[1] >= min_n_stride
        and ws["slot_nz_cols"].shape[1] >= min_k_in
    ):
        return ws
    n_cap = max(min_n_stride, 2048 if ws is None else int(ws["partial_fp32"].shape[1]))
    k_cap = max(min_k_in, 2048 if ws is None else int(ws["slot_nz_cols"].shape[1]))
    kb_cap = k_cap // 32
    ws = {
        "d_num_slots": torch.empty((1,), dtype=torch.int32, device=device),
        "d_work_ctr": torch.empty((1,), dtype=torch.int32, device=device),
        "slot_expert": torch.empty((_MAX_PAIRS,), dtype=torch.int32, device=device),
        "slot_count": torch.empty((_MAX_PAIRS,), dtype=torch.int32, device=device),
        "slot_pairs": torch.empty((_MAX_PAIRS, 4), dtype=torch.int32, device=device),
        # Use int16 storage for CUDA uint16_t buffers (matches PyTorch CUDA support).
        "slot_blk_off": torch.empty((_MAX_PAIRS, kb_cap + 1), dtype=torch.int16, device=device),
        "slot_nz_cols": torch.empty((_MAX_PAIRS, k_cap), dtype=torch.int16, device=device),
        "slot_nz_a": torch.empty((_MAX_PAIRS, k_cap, 4), dtype=torch.int16, device=device),
        "partial_fp32": torch.empty(
            (_MAX_PARTIAL_SLOTS, n_cap), dtype=torch.float32, device=device
        ),
    }
    _WORKSPACES[dev_idx] = ws
    return ws


@torch.no_grad()
def repack_mxfp4_w2_to_col(
    w2_weight: torch.Tensor,
    w2_weight_scale: torch.Tensor,
    *,
    track_stats: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build bit-exact tiled column-ordered MXFP4 w2 + E8M0 scales on GPU.

    Input (canonical row-major MXFP4):
      - ``w2_weight``:       ``uint8[E, N_out, K_in // 2]``
      - ``w2_weight_scale``: ``uint8[E, N_out, K_in // 32]`` (or ``float8_e8m0fnu``)

    Output (tiled column-ordered, N_TILE=256, bit-for-bit identical values & scales):
      - ``w2_col``:          ``uint8[E, ceil(N_out/256), K_in, 128]``
      - ``w2_scale_col``:    ``uint8[E, ceil(N_out/256), K_in // 32, 256]``
    """
    if not w2_weight.is_cuda or not w2_weight_scale.is_cuda:
        raise ValueError("repack_mxfp4_w2_to_col requires CUDA tensors")
    w_raw = w2_weight.view(torch.uint8).contiguous()
    s_raw = w2_weight_scale.view(torch.uint8).contiguous()
    if w_raw.ndim != 3 or s_raw.ndim != 3:
        raise ValueError(
            f"Expected 3D MXFP4 w2/scale, got {tuple(w_raw.shape)} and {tuple(s_raw.shape)}"
        )
    num_experts, n_out, half_k = (int(x) for x in w_raw.shape)
    k_in = half_k * 2
    num_kb = k_in // 32
    if (
        (n_out & 3) != 0
        or (k_in & 31) != 0
        or num_kb > 128
        or tuple(s_raw.shape) != (num_experts, n_out, num_kb)
    ):
        raise ValueError(
            f"Incompatible MXFP4 shapes: w2={tuple(w_raw.shape)}, scale={tuple(s_raw.shape)}"
        )

    lib = _load_library()
    device = w_raw.device
    n_tiles = (n_out + _N_TILE - 1) // _N_TILE
    w2_col = torch.empty(
        (num_experts, n_tiles, k_in, _N_TILE // 2), dtype=torch.uint8, device=device
    )
    s2_col = torch.empty(
        (num_experts, n_tiles, num_kb, _N_TILE), dtype=torch.uint8, device=device
    )
    stream_ptr = torch.cuda.current_stream(device).cuda_stream
    rc = lib.ml5_mxfp4_w2_repack_col(
        num_experts,
        n_out,
        k_in,
        w_raw.data_ptr(),
        s_raw.data_ptr(),
        w2_col.data_ptr(),
        s2_col.data_ptr(),
        stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(f"ml5_mxfp4_w2_repack_col failed rc={rc}")

    # Pre-warm per-device scratch workspace outside CUDA graph capture.
    _get_workspace(device, min_n_stride=n_tiles * _N_TILE, min_k_in=k_in)

    if track_stats:
        nbytes = w2_col.numel() + s2_col.numel()
        _ALLOC_STATS["layers"] += 1
        _ALLOC_STATS["bytes"] += nbytes
        if _ALLOC_STATS["layers"] in (1, 12, 24, 36, 37):
            logger.info(
                "ML5 MXFP4 w2 zero-skip tiled column copy: %d layers staged, "
                "+%.2f GiB/rank (shape E=%d, N=%d, K=%d, n_tiles=%d)",
                _ALLOC_STATS["layers"],
                _ALLOC_STATS["bytes"] / (1024**3),
                num_experts,
                n_out,
                k_in,
                n_tiles,
            )
    return w2_col, s2_col


def mxfp4_w2_zero_skip_pairs(
    activated_down_input: torch.Tensor,
    w2_col: torch.Tensor,
    w2_scale_col: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    n_out: int | None = None,
    out_fp32: bool = True,
    group_experts: bool | None = None,
    k_splits: int | None = None,
) -> torch.Tensor:
    """Compute per-(token, expert) w2 outputs `[M * top_k, N_out]` (for tests/benchmarks)."""
    m, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    num_experts, n_tiles, k_in, _ = (int(x) for x in w2_col.shape)
    out_n = n_tiles * _N_TILE if n_out is None else int(n_out)
    a_c = activated_down_input.reshape(m * top_k, k_in).contiguous()
    ids_c = (
        topk_ids.reshape(m * top_k).contiguous()
        if topk_ids.dtype == torch.int32
        else topk_ids.reshape(m * top_k).to(torch.int32).contiguous()
    )
    out = torch.zeros(
        (m * top_k, out_n),
        dtype=torch.float32 if out_fp32 else torch.bfloat16,
        device=a_c.device,
    )
    lib = _load_library()
    ws = _get_workspace(a_c.device, min_n_stride=n_tiles * _N_TILE, min_k_in=k_in)
    stream_ptr = torch.cuda.current_stream(a_c.device).cuda_stream
    use_grp = _use_expert_grouping() if group_experts is None else bool(group_experts)
    ks = _get_k_splits(k_splits)
    rc = lib.ml5_mxfp4_w2_zero_skip_pairs(
        m,
        top_k,
        num_experts,
        out_n,
        k_in,
        1 if out_fp32 else 0,
        1 if use_grp else 0,
        ks,
        a_c.data_ptr(),
        w2_col.data_ptr(),
        w2_scale_col.data_ptr(),
        ids_c.data_ptr(),
        ws["d_num_slots"].data_ptr(),
        ws["d_work_ctr"].data_ptr(),
        ws["slot_expert"].data_ptr(),
        ws["slot_count"].data_ptr(),
        ws["slot_pairs"].data_ptr(),
        ws["slot_blk_off"].data_ptr(),
        ws["slot_nz_cols"].data_ptr(),
        ws["slot_nz_a"].data_ptr(),
        ws["partial_fp32"].data_ptr(),
        out.data_ptr(),
        stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(f"ml5_mxfp4_w2_zero_skip_pairs failed rc={rc}")
    return out


def mxfp4_w2_zero_skip_into(
    activated_down_input: torch.Tensor,
    w2_col: torch.Tensor,
    w2_scale_col: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output: torch.Tensor,
    *,
    group_experts: bool | None = None,
    k_splits: int | None = None,
) -> None:
    """Zero-skipping MXFP4 w2 + deterministic FP32 weighted sum -> single BF16 rounding."""
    m, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    num_experts, n_tiles, k_in, _ = (int(x) for x in w2_col.shape)
    n_out = int(output.shape[-1])
    a_c = activated_down_input.reshape(m * top_k, k_in)
    if not a_c.is_contiguous():
        a_c = a_c.contiguous()
    ids_c = (
        topk_ids.reshape(m * top_k).contiguous()
        if topk_ids.dtype == torch.int32
        else topk_ids.reshape(m * top_k).to(torch.int32).contiguous()
    )
    if topk_weights.dtype in (torch.float32, torch.bfloat16):
        w_c = topk_weights.reshape(m * top_k)
        if not w_c.is_contiguous():
            w_c = w_c.contiguous()
    else:
        w_c = topk_weights.reshape(m * top_k).to(torch.float32).contiguous()
    weights_is_bf16 = 1 if w_c.dtype == torch.bfloat16 else 0

    out_2d = output.view(m, n_out)
    assert out_2d.is_contiguous() and out_2d.dtype == torch.bfloat16

    lib = _load_library()
    ws = _get_workspace(a_c.device, min_n_stride=n_tiles * _N_TILE, min_k_in=k_in)
    stream_ptr = torch.cuda.current_stream(a_c.device).cuda_stream
    use_grp = _use_expert_grouping() if group_experts is None else bool(group_experts)
    ks = _get_k_splits(k_splits)
    rc = lib.ml5_mxfp4_w2_zero_skip_fused(
        m,
        top_k,
        num_experts,
        n_out,
        k_in,
        weights_is_bf16,
        1 if use_grp else 0,
        ks,
        a_c.data_ptr(),
        w2_col.data_ptr(),
        w2_scale_col.data_ptr(),
        ids_c.data_ptr(),
        w_c.data_ptr(),
        ws["d_num_slots"].data_ptr(),
        ws["d_work_ctr"].data_ptr(),
        ws["slot_expert"].data_ptr(),
        ws["slot_count"].data_ptr(),
        ws["slot_pairs"].data_ptr(),
        ws["slot_blk_off"].data_ptr(),
        ws["slot_nz_cols"].data_ptr(),
        ws["slot_nz_a"].data_ptr(),
        ws["partial_fp32"].data_ptr(),
        out_2d.data_ptr(),
        stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(
            f"ml5_mxfp4_w2_zero_skip_fused failed rc={rc} "
            f"(M={m}, top_k={top_k}, E={num_experts}, N={n_out}, K={k_in}, ks={ks})"
        )


def mxfp4_w2_zero_skip_stage_calls(
    activated_down_input: torch.Tensor,
    w2_col: torch.Tensor,
    w2_scale_col: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output: torch.Tensor,
    *,
    stage: str,
    group_experts: bool = False,
    k_splits: int = 0,
) -> None:
    """Invoke a single stage ('group', 'prep', 'gemv', 'prep_gemv', 'sum') for profiling."""
    m, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    num_experts, n_tiles, k_in, _ = (int(x) for x in w2_col.shape)
    n_out = int(output.shape[-1])
    a_c = activated_down_input.reshape(m * top_k, k_in).contiguous()
    ids_c = topk_ids.reshape(m * top_k).to(torch.int32).contiguous()
    w_c = topk_weights.reshape(m * top_k).contiguous()
    weights_is_bf16 = 1 if w_c.dtype == torch.bfloat16 else 0
    out_2d = output.view(m, n_out)

    lib = _load_library()
    ws = _get_workspace(a_c.device, min_n_stride=n_tiles * _N_TILE, min_k_in=k_in)
    stream_ptr = torch.cuda.current_stream(a_c.device).cuda_stream
    grp = 1 if group_experts else 0
    ks = _get_k_splits(k_splits)

    if stage == "group":
        rc = lib.ml5_mxfp4_w2_zero_skip_stage_group(
            m, top_k, num_experts, grp,
            ids_c.data_ptr(),
            ws["d_num_slots"].data_ptr(), ws["d_work_ctr"].data_ptr(),
            ws["slot_expert"].data_ptr(), ws["slot_count"].data_ptr(),
            ws["slot_pairs"].data_ptr(),
            stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"stage_group failed rc={rc}")
        return

    if stage in ("prep", "prep_gemv"):
        rc = lib.ml5_mxfp4_w2_zero_skip_stage_prep(
            m, top_k, num_experts, k_in, grp,
            a_c.data_ptr(), ids_c.data_ptr(),
            ws["d_num_slots"].data_ptr(), ws["d_work_ctr"].data_ptr(),
            ws["slot_expert"].data_ptr(), ws["slot_count"].data_ptr(),
            ws["slot_pairs"].data_ptr(), ws["slot_blk_off"].data_ptr(),
            ws["slot_nz_cols"].data_ptr(), ws["slot_nz_a"].data_ptr(),
            stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"stage_prep failed rc={rc}")
    if stage in ("gemv", "prep_gemv"):
        rc = lib.ml5_mxfp4_w2_zero_skip_stage_gemv(
            m, top_k, num_experts, n_out, k_in, grp, ks,
            a_c.data_ptr(), ids_c.data_ptr(),
            w2_col.data_ptr(), w2_scale_col.data_ptr(),
            ws["d_num_slots"].data_ptr(), ws["d_work_ctr"].data_ptr(),
            ws["slot_expert"].data_ptr(), ws["slot_count"].data_ptr(),
            ws["slot_pairs"].data_ptr(), ws["slot_blk_off"].data_ptr(),
            ws["slot_nz_cols"].data_ptr(), ws["slot_nz_a"].data_ptr(),
            ws["partial_fp32"].data_ptr(), stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"stage_gemv failed rc={rc}")
    elif stage == "sum":
        rc = lib.ml5_mxfp4_w2_zero_skip_stage_sum(
            m, top_k, num_experts, n_out, k_in, weights_is_bf16, ks,
            ws["partial_fp32"].data_ptr(), w_c.data_ptr(), ids_c.data_ptr(),
            out_2d.data_ptr(), stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"stage_sum failed rc={rc}")
    elif stage != "prep":
        raise ValueError(f"Unknown stage: {stage!r}")


def _ml5_mxfp4_w2_zero_skip(
    activated_down_input: torch.Tensor,
    w2_col: torch.Tensor,
    w2_scale_col: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output: torch.Tensor,
) -> None:
    mxfp4_w2_zero_skip_into(
        activated_down_input, w2_col, w2_scale_col, topk_ids, topk_weights, output
    )


def _ml5_mxfp4_w2_zero_skip_fake(
    activated_down_input: torch.Tensor,
    w2_col: torch.Tensor,
    w2_scale_col: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output: torch.Tensor,
) -> None:
    del activated_down_input, w2_col, w2_scale_col, topk_ids, topk_weights, output


direct_register_custom_op(
    op_name="ml5_mxfp4_w2_zero_skip",
    op_func=_ml5_mxfp4_w2_zero_skip,
    mutates_args=["output"],
    fake_impl=_ml5_mxfp4_w2_zero_skip_fake,
)
