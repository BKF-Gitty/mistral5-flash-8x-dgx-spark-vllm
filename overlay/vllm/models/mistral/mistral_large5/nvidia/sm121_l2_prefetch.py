# SPDX-License-Identifier: Apache-2.0
"""Read-only L2 hints for SM121 decode GEMVs and routed MXFP4 experts."""

from __future__ import annotations

import ctypes
import functools
import hashlib
import logging
import os
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import torch

from .sm121_bf16_gemv import _cache_dir, _cuda_arch_flag, is_sm121_bf16_decode_enabled
from .sm121_bf16_packed_gemv import (
    PackedBF16Weight,
    _should_use_exp3_splitk,
    cached_decode_weight,
)

BLOCKS = 8
MAX_BLOCKS = 48
MB = 1_000_000

ENV_L2_PREFETCH = "VLLM_MISTRAL5_L2_PREFETCH"
ENV_L2_PREFETCH_POST_P1 = "VLLM_MISTRAL5_L2_PREFETCH_POST_P1"
ENV_L2_PREFETCH_BLOCKS = "VLLM_MISTRAL5_L2_PREFETCH_BLOCKS"
ENV_L2_PREFETCH_DIRECT_BLOCKS = "VLLM_MISTRAL5_L2_PREFETCH_DIRECT_BLOCKS"
ENV_L2_PREFETCH_MOE_BLOCKS = "VLLM_MISTRAL5_L2_PREFETCH_MOE_BLOCKS"
ENV_L2_PREFETCH_DSA_BLOCKS = "VLLM_MISTRAL5_L2_PREFETCH_DSA_BLOCKS"
ENV_L2_PREFETCH_DENSE_BLOCKS = "VLLM_MISTRAL5_L2_PREFETCH_DENSE_BLOCKS"

_SITE_BLOCKS_ENV = {
    "direct_ffn_gdp": ENV_L2_PREFETCH_DIRECT_BLOCKS,
    "moe_ffn_gdp": ENV_L2_PREFETCH_MOE_BLOCKS,
    "gdp_dsa": ENV_L2_PREFETCH_DSA_BLOCKS,
    "dense_w1": ENV_L2_PREFETCH_DENSE_BLOCKS,
}


def is_l2_prefetch_post_p1_enabled() -> bool:
    """Return True when post-Phase-1 L2 prefetch timing & per-class CTAs are enabled."""
    return os.getenv(ENV_L2_PREFETCH_POST_P1) == "1"


def _parse_blocks_env(env_name: str, default: int) -> int:
    raw = os.getenv(env_name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{env_name} must be an integer, got {raw!r}") from exc
    if not 0 <= val <= MAX_BLOCKS:
        raise ValueError(f"{env_name} must be in 0..{MAX_BLOCKS}, got {val}")
    return val


def classify_prefetch_site(
    rows: int,
    *,
    read2: bool,
    update_is_fp32: bool = False,
) -> str:
    """Classify an ML5 TP8 wide-residual prefetch site by target matrix and read count.

    - ``direct_ffn_gdp``: 12 direct MoE FFN->GDP (no-FFN, ``update_is_fp32=True``)
      plus 3 dense FFN->GDP exchanges where ``wqkv_gate`` (3840x5632) runs
      immediately after the exchange (``read2=False``).
    - ``moe_ffn_gdp``: the other 24 MoE FFN->GDP exchanges (``read2=True``,
      ``down_gate`` runs between the exchange and ``wqkv_gate``).
    - ``gdp_dsa``: 12 GDP(no-FFN)->DSA exchanges (``qkv_proj``, 1536x5632).
    - ``dense_w1``: 4 dense mixer->FFN exchanges (``dense_w1``, 2816x5632).
    """
    del update_is_fp32
    if rows == 3840:
        return "moe_ffn_gdp" if read2 else "direct_ffn_gdp"
    if rows == 1536:
        return "gdp_dsa"
    if rows == 2816:
        return "dense_w1"
    return "other"


def resolve_prefetch_blocks(
    rows: int,
    *,
    read2: bool,
    update_is_fp32: bool = False,
) -> int:
    """Return the CTA count for this exchange site (0 disables prefetch for it).

    Always returns ``BLOCKS`` (8) when ``VLLM_MISTRAL5_L2_PREFETCH_POST_P1`` is
    off so flag-off behavior is strictly unchanged.
    """
    if not is_l2_prefetch_post_p1_enabled():
        return BLOCKS
    base = _parse_blocks_env(ENV_L2_PREFETCH_BLOCKS, BLOCKS)
    site = classify_prefetch_site(rows, read2=read2, update_is_fp32=update_is_fp32)
    env_name = _SITE_BLOCKS_ENV.get(site)
    return _parse_blocks_env(env_name, base) if env_name is not None else base


@functools.lru_cache(maxsize=1)
def _load_library() -> ctypes.CDLL:
    src = Path(__file__).with_name("_sm121_l2_prefetch.cu")
    arch = _cuda_arch_flag()
    key = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    dest = _cache_dir() / f"ml5_prefetch_{arch}_{key}.so"
    if not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            so = Path(tmp) / dest.name
            subprocess.run(
                [
                    "nvcc",
                    "-std=c++17",
                    "-O3",
                    f"-arch={arch}",
                    "-Xcompiler",
                    "-fPIC",
                    "-shared",
                    str(src),
                    "-o",
                    str(so),
                ],
                check=True,
            )
            os.replace(so, dest)
    lib = ctypes.CDLL(str(dest))
    i, ptr = ctypes.c_int, ctypes.c_void_p
    lib.ml5_prefetch.argtypes = [i, ptr, ptr, i, i, ptr]
    lib.ml5_prefetch.restype = i
    lib.ml5_prefetch_experts.argtypes = [ptr, i, ptr, i, i, i, i, ptr]
    lib.ml5_prefetch_experts.restype = i
    lib.ml5_prefetch_prepare.argtypes = []
    lib.ml5_prefetch_prepare.restype = i
    lib.ml5_prefetch_l2_bytes.argtypes = [i]
    lib.ml5_prefetch_l2_bytes.restype = i
    return lib


def l2_bytes(device: int) -> int:
    lib = _load_library()
    size = lib.ml5_prefetch_l2_bytes(device)
    if size <= 0:
        raise RuntimeError(f"cudaDevAttrL2CacheSize failed ({size})")
    return size


def prefix_tiles(exp: int, n: int, k: int, budget: int) -> int:
    # 1024 sign/mantissa bytes + exp * 128 code bytes, or 1024 plain bytes.
    capacity = n * k * (1 if exp else 2) // 1024
    return min(capacity, budget // (1024 + exp * 128))


def launch_prefix(
    weight: torch.Tensor,
    packed: PackedBF16Weight | None,
    budget: int,
    stream: torch.cuda.Stream,
    blocks: int = BLOCKS,
) -> int:
    """Enqueue hints on stream. Return actual bytes covered, excluding metadata."""
    if blocks <= 0:
        return 0
    if blocks > MAX_BLOCKS:
        raise ValueError(f"prefetch blocks must be in 0..{MAX_BLOCKS}, got {blocks}")
    if packed is not None:
        if packed.mode not in ("exp3", "exp4"):
            return 0
        exp = 3 if packed.mode == "exp3" else 4
        data, codes = packed.sm, packed.exp_codes.data_ptr()
    else:
        exp, data, codes = 0, weight, None
    tiles = prefix_tiles(exp, *weight.shape, budget)
    if tiles <= 0:
        return 0
    rc = _load_library().ml5_prefetch(
        exp, data.data_ptr(), codes, tiles, blocks, stream.cuda_stream
    )
    if rc:
        raise RuntimeError(f"ml5_prefetch failed ({rc})")
    return tiles * (1024 + exp * 128)


def launch_experts(
    routes: torch.Tensor,
    weight: torch.Tensor,
    budget: int,
    stream: torch.cuda.Stream,
    blocks: int = BLOCKS,
    *,
    slot_capacity: int = 0,
) -> None:
    """Hint live expert planes, without copying IDs or synchronizing the host.

    The caller orders the stream after routing and joins it before reuse of
    the ID buffer. Budget is in bytes over distinct experts, excluding padding.
    Use 0 for indexed Humming, 8 for the SM121 expert GEMV and 4 for
    grouped zero-skip W2. The latter two order experts by slot occupancy.
    """
    if budget < 128 or (routes.ndim == 2 and not 1 <= routes.shape[0] <= 8):
        return
    if (
        routes.ndim != 2
        or routes.shape[1] != 10
        or routes.dtype != torch.int32
        or not routes.is_contiguous()
        or not routes.is_cuda
        or routes.device != weight.device
        or routes.device != stream.device
        or weight.ndim < 2
        or weight.shape[0] != 512
        or not weight.is_contiguous()
        or weight.data_ptr() % 128
    ):
        raise ValueError(
            "expected contiguous CUDA int32 [M,10] routes and 512 expert planes"
        )
    plane = weight.stride(0) * weight.element_size()
    if plane not in (1536 * 896 // 2, 1536 * 896 // 32):
        raise ValueError(f"unexpected TP8 MXFP4 expert stride {plane} bytes")
    rc = _load_library().ml5_prefetch_experts(
        routes.data_ptr(),
        routes.numel(),
        weight.data_ptr(),
        plane // 128,
        min(budget, plane * routes.numel()) // 128,
        blocks,
        slot_capacity,
        stream.cuda_stream,
    )
    if rc:
        raise RuntimeError(f"ml5_prefetch_experts failed ({rc})")


# One capture stream per local device. All its branches rejoin before returning
# from the custom op. Graph replay uses the captured DAG, not this Python state.
_BRANCHES: dict[int, tuple[torch.cuda.Stream, int]] = {}
logger = logging.getLogger(__name__)


def prepare_prefetch() -> bool:
    """Create the stream and load the library once, outside graph capture."""
    if (
        os.getenv("VLLM_MISTRAL5_L2_PREFETCH") != "1"
        or not is_sm121_bf16_decode_enabled()
        or torch.cuda.get_device_capability() != (12, 1)
    ):
        return False
    device = torch.cuda.current_device()
    if device not in _BRANCHES:
        size = l2_bytes(device)
        rc = _load_library().ml5_prefetch_prepare()
        if rc:
            raise RuntimeError(f"ml5_prefetch_prepare failed ({rc})")
        requested = int(os.getenv("VLLM_MISTRAL5_L2_PREFETCH_MB", "6"))
        if requested <= 0:
            raise ValueError("VLLM_MISTRAL5_L2_PREFETCH_MB must be positive")
        # Leave at least half the cache for residuals, shortcut projections,
        # indexer and KV. The 16/20 MB sweep points are diagnostic only on GB10.
        budget = min(requested * MB, size // 2)
        _BRANCHES[device] = torch.cuda.Stream(device=device), budget
        if is_l2_prefetch_post_p1_enabled():
            b_direct = resolve_prefetch_blocks(3840, read2=False, update_is_fp32=True)
            b_moe = resolve_prefetch_blocks(3840, read2=True, update_is_fp32=True)
            b_dsa = resolve_prefetch_blocks(1536, read2=True, update_is_fp32=False)
            b_dense = resolve_prefetch_blocks(2816, read2=False, update_is_fp32=False)
            logger.info(
                "ML5 L2 prefetch prepared: %d bytes of %d L2, post_p1=1 "
                "CTAs(direct=%d, moe=%d, dsa=%d, dense=%d), TP8 M<=8",
                budget,
                size,
                b_direct,
                b_moe,
                b_dsa,
                b_dense,
            )
        else:
            logger.info(
                "ML5 L2 prefetch prepared: %d bytes of %d L2, %d CTAs, TP8 M<=8",
                budget,
                size,
                BLOCKS,
            )
    return True


def _prepare_prefetch_plan(
    weight: torch.Tensor,
    *,
    blocks: int | None = None,
    read2: bool = False,
    update_is_fp32: bool = False,
) -> tuple[
    PackedBF16Weight | None,
    torch.cuda.Stream,
    int,
    torch.cuda.Stream,
    int,
] | None:
    if (
        os.getenv(ENV_L2_PREFETCH) != "1"
        or not torch.cuda.is_current_stream_capturing()
        or weight.dtype != torch.bfloat16
        or not weight.is_cuda
        or not weight.is_contiguous()
        or weight.ndim != 2
        or weight.shape[1] != 5632
        or weight.shape[0] not in (3840, 1536, 2816)
        or weight.device.index != torch.cuda.current_device()
    ):
        return None
    branch = _BRANCHES.get(weight.device.index)
    if branch is None:
        return None
    cta_blocks = (
        resolve_prefetch_blocks(
            weight.shape[0], read2=read2, update_is_fp32=update_is_fp32
        )
        if blocks is None
        else int(blocks)
    )
    if cta_blocks == 0:
        return None
    if not 1 <= cta_blocks <= MAX_BLOCKS:
        raise ValueError(f"prefetch blocks must be in 0..{MAX_BLOCKS}, got {cta_blocks}")
    packed = cached_decode_weight(weight)
    if packed is not None and (
        packed.mode == "huff" or _should_use_exp3_splitk(packed)
    ):
        # Split-K launches in warp-major order. Its first wave is strided.
        return None
    side, budget = branch
    current = torch.cuda.current_stream(weight.device)
    if current.cuda_stream == side.cuda_stream:
        return None
    return packed, side, budget, current, cta_blocks


def _launch_on_side(
    weight: torch.Tensor,
    packed: PackedBF16Weight | None,
    budget: int,
    side: torch.cuda.Stream,
    cta_blocks: int,
) -> None:
    # Preserve the 4-arg call signature when using default BLOCKS so existing
    # tests that patch launch_prefix with a 4-arg hook remain compatible.
    if cta_blocks == BLOCKS:
        launch_prefix(weight, packed, budget, side)
    else:
        launch_prefix(weight, packed, budget, side, cta_blocks)


def fork_prefetch(
    weight: torch.Tensor,
    *,
    blocks: int | None = None,
    read2: bool = False,
    update_is_fp32: bool = False,
) -> Callable[[], None] | None:
    """Fork before RoCE, enqueue RoCE first, then issue hints on the sibling."""
    plan = _prepare_prefetch_plan(
        weight, blocks=blocks, read2=read2, update_is_fp32=update_is_fp32
    )
    if plan is None:
        return None
    packed, side, budget, current, cta_blocks = plan
    side.wait_stream(current)

    def run_and_join() -> None:
        _launch_on_side(weight, packed, budget, side, cta_blocks)
        # Stream capture requires a join. Bound cache pressure to the exposed
        # exchange, and keep the independent A1/Humming path entirely untouched.
        current.wait_stream(side)

    return run_and_join


def prepare_deferred_prefetch(
    weight: torch.Tensor,
    *,
    blocks: int | None = None,
    read2: bool = False,
    update_is_fp32: bool = False,
) -> tuple[Callable[[], None], Callable[[], None]] | None:
    """Return ``(fork_after_p1, run_and_join)`` for post-Phase-1 L2 prefetch.

    ``fork_after_p1`` records ``side.wait_stream(current)`` right after K1
    publishes the Phase-1 RDMA doorbell (``_roce_wide_residual_twoshot.cu:849``),
    so K1 stages and rings its doorbell unobstructed. ``run_and_join`` then
    launches ``ml5_l2_prefetch`` on ``side`` after K2/K3 are enqueued (giving
    K2 dispatch priority) and joins ``side`` back to ``current``.
    """
    plan = _prepare_prefetch_plan(
        weight, blocks=blocks, read2=read2, update_is_fp32=update_is_fp32
    )
    if plan is None:
        return None
    packed, side, budget, current, cta_blocks = plan
    forked = False

    def fork_after_p1() -> None:
        nonlocal forked
        if not forked:
            side.wait_stream(current)
            forked = True

    def run_and_join() -> None:
        if not forked:
            side.wait_stream(current)
        _launch_on_side(weight, packed, budget, side, cta_blocks)
        current.wait_stream(side)

    return fork_after_p1, run_and_join


def prepare_split_prefetch(
    weight: torch.Tensor,
    *,
    blocks: int | None = None,
    read2: bool = False,
    update_is_fp32: bool = False,
) -> tuple[Callable[[], None], Callable[[], None]] | None:
    """Return ``(launch_after_k1, join_at_p2p3_finish)`` for split two-shot FFN
    own-slice overlap (``p1_start`` -> ``own_1_8`` -> ``p2p3_finish``).

    Without ``VLLM_MISTRAL5_L2_PREFETCH_POST_P1=1`` (live default), records
    ``side.wait_stream(current)`` immediately before K1 (exact same fork point
    as ``fork_prefetch``), then ``launch_after_k1`` enqueues ``ml5_l2_prefetch``
    on ``side`` right after K1 is enqueued on ``current`` so the 12 MB prefetch
    overlaps across K1 + ``own_1_8`` + K2 + K3 instead of stalling past K3.
    With ``POST_P1=1``, defers ``side.wait_stream(current)`` until right after
    K1 inside ``launch_after_k1``. In both modes, ``join_at_p2p3_finish`` joins
    ``current.wait_stream(side)`` once K2+K3 finish.
    """
    plan = _prepare_prefetch_plan(
        weight, blocks=blocks, read2=read2, update_is_fp32=update_is_fp32
    )
    if plan is None:
        return None
    packed, side, budget, current, cta_blocks = plan
    post_p1 = is_l2_prefetch_post_p1_enabled()
    if not post_p1:
        side.wait_stream(current)

    def launch_after_k1() -> None:
        if post_p1:
            side.wait_stream(current)
        _launch_on_side(weight, packed, budget, side, cta_blocks)

    def join_at_p2p3_finish() -> None:
        current.wait_stream(side)

    return launch_after_k1, join_at_p2p3_finish
