# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RoCEnante fused TP all-reduce + ML5 3-stream wide-residual write/read + RMSNorm.

Shares the active ``b12x.comm.roce.RoceOneshotAllReduce`` pinned region, RDMA
proxy thread, device epoch, power-of-two stage/tail counters, and timeout
poisoning protocol so fused layer boundaries interleave seamlessly with
standalone RoCEnante all-reduces and all-gathers inside the same CUDA graph.

Opt-in via ``VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL=1`` (default off; requires
``VLLM_ROCENANTE_ALLREDUCE=1``).
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import subprocess
import tempfile
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch

from vllm.distributed import get_tp_group
from vllm.distributed.device_communicators.rocenante_all_reduce import (
    is_rocenante_enabled,
)
from vllm.distributed.parallel_state import model_parallel_is_initialized
from vllm.platforms import current_platform

logger = logging.getLogger(__name__)

ENV_FUSED_WIDE = "VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL"
ENV_FUSED_WIDE_MAX_TOKENS = "VLLM_ROCENANTE_FUSED_WIDE_MAX_TOKENS"
ENV_FUSED_WIDE_FLOOR_GRID = "VLLM_ROCENANTE_FUSED_WIDE_FLOOR_GRID"
ENV_WIDE_TWO_SHOT = "VLLM_ROCENANTE_WIDE_TWO_SHOT"
ENV_WIDE_TWO_SHOT_MIN_BYTES = "VLLM_ROCENANTE_WIDE_TWO_SHOT_MIN_BYTES"
ENV_WIDE_LOW_REG = "VLLM_ROCENANTE_WIDE_LOW_REG"
ENV_WIDE_BLOCK0_POLL = "VLLM_ROCENANTE_WIDE_BLOCK0_POLL"
ENV_WIDE_VALID_ROWS = "VLLM_ROCENANTE_WIDE_VALID_ROWS"
DEFAULT_FUSED_WIDE_MAX_TOKENS = 32
# Default two-shot crossover: 44 KiB (= 4 * 5632 * 2 B).
# At TP8: M=1..3 BF16 mixer (11-36 KB) stays one-shot; M>=4 BF16 mixer (45-95 KB)
# and M>=2 FFN FP32 (45-180 KB) take two-shot (3.45x-4.0x less wire).
DEFAULT_WIDE_TWO_SHOT_MIN_BYTES = 4 * 5632 * 2

_SUPPORTED_HIDDEN = 5632
_SUPPORTED_STREAMS = 3
_SUPPORTED_GATHER_DOWN = 1536
_SUPPORTED_GATHER_GATE = 512
_SUPPORTED_WORLD_SIZES = (2, 4, 8)
_SUPPORTED_TWOSHOT_WORLD_SIZES = (4, 8)
_SUPPORTED_RAIL_COUNTS = (1, 2)
_PACK_BYTES = 16
_FALSY = frozenset(("", "0", "false", "no", "off"))

# Single-read EU=0 variants supported by roce_launch_fused_wide_residual_gather
_SUPPORTED_FLAGS_GATHER: frozenset[int] = frozenset(
    (sn1 << 1) | (q1 << 2) for sn1, q1 in ((1, 0), (0, 1), (1, 1))
)

# Bitmask: (extra_update<<0)|(sn1<<1)|(q1<<2)|(read2<<3)|(sn2<<4)|(q2<<5)
_SUPPORTED_FLAGS: frozenset[int] = frozenset(
    (eu << 0) | (sn1 << 1) | (q1 << 2) | (r2 << 3) | (sn2 << 4) | (q2 << 5)
    for eu, sn1, q1, r2, sn2, q2 in (
        # BF16 variants
        (0, 1, 0, 0, 0, 0),
        (1, 1, 0, 0, 0, 0),
        (0, 1, 0, 1, 1, 0),
        (1, 1, 0, 1, 1, 0),
        # MXFP8 variants
        (0, 0, 1, 0, 0, 0),
        (0, 1, 1, 0, 0, 0),
        (1, 0, 1, 0, 0, 0),
        (1, 1, 1, 0, 0, 0),
        (0, 0, 1, 1, 1, 0),
        (0, 1, 1, 1, 1, 0),
        (0, 0, 1, 1, 1, 1),
        (0, 1, 1, 1, 1, 1),
        (1, 0, 1, 1, 1, 0),
        (1, 1, 1, 1, 1, 0),
        (1, 0, 1, 1, 1, 1),
        (1, 1, 1, 1, 1, 1),
    )
)

_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_TWOSHOT_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_TWOSHOT_PTXAS_LOG: dict[str, str] = {}


def is_rocenante_fused_wide_residual_flag_enabled() -> bool:
    raw = os.getenv(ENV_FUSED_WIDE)
    if raw is None:
        return False
    return raw.strip().lower() not in _FALSY


def is_rocenante_fused_wide_floor_grid_enabled() -> bool:
    raw = os.getenv(ENV_FUSED_WIDE_FLOOR_GRID)
    if raw is None:
        return False
    return raw.strip().lower() not in _FALSY


def is_rocenante_wide_two_shot_enabled() -> bool:
    """Whether ``VLLM_ROCENANTE_WIDE_TWO_SHOT=1`` enables two-shot (RS + AG)."""
    raw = os.getenv(ENV_WIDE_TWO_SHOT)
    if raw is None:
        return False
    return raw.strip().lower() not in _FALSY


def rocenante_wide_two_shot_min_bytes() -> int:
    """Minimum one-shot payload byte count to select two-shot over one-shot."""
    raw = os.getenv(ENV_WIDE_TWO_SHOT_MIN_BYTES)
    if raw is None or not raw.strip():
        return DEFAULT_WIDE_TWO_SHOT_MIN_BYTES
    return max(0, int(raw))


def is_rocenante_wide_low_reg_enabled() -> bool:
    """Whether ``VLLM_ROCENANTE_WIDE_LOW_REG=1`` or
    ``VLLM_ROCENANTE_WIDE_BLOCK0_POLL=1`` enables the <=40-reg, block-0-polled
    one-shot kernel."""
    for name in (ENV_WIDE_LOW_REG, ENV_WIDE_BLOCK0_POLL):
        raw = os.getenv(name)
        if raw is not None and raw.strip().lower() not in _FALSY:
            return True
    return False


def is_rocenante_wide_valid_rows_enabled() -> bool:
    """Whether ``VLLM_ROCENANTE_WIDE_VALID_ROWS=1`` shortens RoCE wide-residual
    and split-collective payloads to the common valid-row prefix from the GPU
    ``is_padding`` mask (zeroing trailing dead output rows)."""
    raw = os.getenv(ENV_WIDE_VALID_ROWS)
    if raw is None:
        return False
    return raw.strip().lower() not in _FALSY


def compute_valid_rows_from_mask(is_padding: Any, num_tokens: int) -> int:
    """Reference for device ``compute_valid_rows``: ``clamp(last_valid + 1, 1, M)``."""
    if is_padding is None or num_tokens <= 1:
        return int(num_tokens)
    valid = int(num_tokens)
    while valid > 1 and bool(is_padding[valid - 1]):
        valid -= 1
    return valid


def twoshot_wire_bytes_per_rank(
    world_size: int,
    num_tokens: int,
    *,
    update_is_fp32: bool,
    gather_dg: bool,
) -> tuple[int, int, int]:
    """Return ``(phase1_wire, phase2_wire, total_wire)`` bytes sent per rank."""
    if world_size not in _SUPPORTED_TWOSHOT_WORLD_SIZES:
        raise ValueError(f"Two-shot requires world_size in {_SUPPORTED_TWOSHOT_WORLD_SIZES}")
    if update_is_fp32 and gather_dg:
        raise ValueError("update_is_fp32 and gather_dg are mutually exclusive")
    elem_bytes = 4 if update_is_fp32 else 2
    slice_bytes = num_tokens * (_SUPPORTED_HIDDEN // world_size) * elem_bytes
    gather_bytes = (
        num_tokens
        * ((_SUPPORTED_GATHER_DOWN // world_size) * 2 + (_SUPPORTED_GATHER_GATE // world_size) * 4)
        if gather_dg
        else 0
    )
    peers = world_size - 1
    p1 = peers * (slice_bytes + gather_bytes)
    p2 = peers * slice_bytes
    return p1, p2, p1 + p2


def actual_payload_bytes(
    world_size: int,
    valid_rows: int,
    *,
    update_is_fp32: bool,
    gather_dg: bool,
) -> int:
    """Exact one-shot payload bytes per peer for ``valid_rows`` active rows.

    Matches device ``compute_actual_full_bytes`` in ``_roce_wide_residual_twoshot.cu``
    byte-for-byte.
    """
    if valid_rows <= 0:
        return 0
    if update_is_fp32 and gather_dg:
        raise ValueError("update_is_fp32 and gather_dg are mutually exclusive")
    elem_bytes = 4 if update_is_fp32 else 2
    gather_bytes = (
        valid_rows
        * ((_SUPPORTED_GATHER_DOWN // world_size) * 2 + (_SUPPORTED_GATHER_GATE // world_size) * 4)
        if gather_dg
        else 0
    )
    return valid_rows * _SUPPORTED_HIDDEN * elem_bytes + gather_bytes


def should_use_wide_two_shot(
    world_size: int,
    num_tokens: int,
    *,
    update_is_fp32: bool,
    gather_dg: bool,
    slot_bytes: int,
) -> bool:
    """Select two-shot vs one-shot by world size, payload size, and slot fit."""
    if not is_rocenante_wide_two_shot_enabled():
        return False
    if world_size not in _SUPPORTED_TWOSHOT_WORLD_SIZES or num_tokens <= 0:
        return False
    if update_is_fp32 and gather_dg:
        return False
    full_payload_bytes = actual_payload_bytes(
        world_size,
        num_tokens,
        update_is_fp32=update_is_fp32,
        gather_dg=gather_dg,
    )
    if full_payload_bytes < rocenante_wide_two_shot_min_bytes():
        return False
    elem_bytes = 4 if update_is_fp32 else 2
    gather_bytes = (
        num_tokens
        * ((_SUPPORTED_GATHER_DOWN // world_size) * 2 + (_SUPPORTED_GATHER_GATE // world_size) * 4)
        if gather_dg
        else 0
    )
    slice_bytes = num_tokens * (_SUPPORTED_HIDDEN // world_size) * elem_bytes
    peer_bytes = slice_bytes + gather_bytes
    return (world_size * peer_bytes) <= slot_bytes


def pick_twoshot_p1_grid_x(num_tokens: int, max_blocks: int) -> int:
    """Power-of-two CTA count for Phase 1 RS stage and local slice reduction."""
    if num_tokens <= 2:
        return 1
    if num_tokens <= 4:
        return min(2, int(max_blocks))
    return min(4, int(max_blocks))


def is_rocenante_fused_wide_residual_enabled(
    hidden_size: int,
    *,
    tp_size: int | None = None,
    dcp_size: int = 1,
) -> bool:
    """Return True when RoCEnante fused wide-residual is opted in and eligible."""
    if not is_rocenante_fused_wide_residual_flag_enabled():
        return False
    if not is_rocenante_enabled():
        return False
    if dcp_size != 1:
        return False
    if tp_size is not None and tp_size not in _SUPPORTED_WORLD_SIZES:
        return False
    if hidden_size != _SUPPORTED_HIDDEN:
        return False
    if not current_platform.is_cuda() or not torch.cuda.is_available():
        return False
    if not model_parallel_is_initialized():
        return False
    tp_group = get_tp_group()
    if tp_group.world_size not in _SUPPORTED_WORLD_SIZES:
        return False
    dev_comm = getattr(tp_group, "device_communicator", None)
    roce_comm = getattr(dev_comm, "roce_ar_comm", None)
    if roce_comm is None or roce_comm.disabled:
        return False
    raw = roce_comm.raw_runtime
    if raw is None or raw.rail_count not in _SUPPORTED_RAIL_COUNTS:
        return False
    return True


def _cache_dir() -> Path:
    env_dir = os.getenv("B12X_ROCE_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    if os.path.isdir("/cache") and os.access("/cache", os.W_OK):
        return Path("/cache/b12x/roce")
    return Path.home() / ".cache" / "b12x" / "roce"


def _cuda_arch_flag() -> str:
    major, minor = torch.cuda.get_device_capability()
    suffix = "a" if major >= 9 else ""
    return f"sm_{major}{minor}{suffix}"


def _load_fused_library() -> ctypes.CDLL:
    cu_path = Path(__file__).with_name("_roce_wide_residual.cu")
    if not cu_path.is_file():
        raise FileNotFoundError(f"Missing CUDA source: {cu_path}")
    arch = _cuda_arch_flag()
    use_recv_cg = os.getenv("VLLM_ROCENANTE_FUSED_WIDE_RECV_CG", "0").strip().lower() not in _FALSY
    src_hash = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:16]
    key = f"{arch}_{src_hash}_{'cg' if use_recv_cg else 'sys'}"
    cached = _LIB_CACHE.get(key)
    if cached is not None:
        return cached

    out_dir = _cache_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / f"roce_wide_residual_{key}.so"
    if not so_path.is_file():
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".roce_wr_{key}_", suffix=".so", dir=str(out_dir)
        )
        os.close(fd)
        try:
            cmd = [
                "nvcc",
                "-O3",
                f"-arch={arch}",
                *(["-DROCE_WR_RECV_CG=1"] if use_recv_cg else []),
                "--compiler-options",
                "-fPIC",
                "-shared",
                str(cu_path),
                "-o",
                tmp_name,
            ]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            os.replace(tmp_name, so_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    lib = ctypes.CDLL(str(so_path))
    argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_float,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_float,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_float,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    for fn_name in (
        "roce_launch_fused_wide_residual",
        "roce_launch_fused_wide_residual_fp32",
    ):
        fn = getattr(lib, fn_name)
        fn.restype = ctypes.c_int
        fn.argtypes = argtypes
        fn_vr = getattr(lib, f"{fn_name}_vr")
        fn_vr.restype = ctypes.c_int
        fn_vr.argtypes = [*argtypes, ctypes.c_uint64]
    gather_argtypes = [
        ctypes.c_int,     # world_size
        ctypes.c_int,     # rail_count
        ctypes.c_int,     # streams_is_bf16
        ctypes.c_int,     # flags
        ctypes.c_int,     # grid_x
        ctypes.c_void_p,  # stream_ptr
        ctypes.c_uint64,  # update_base
        ctypes.c_int,     # num_tokens
        ctypes.c_int,     # rank
        ctypes.c_uint64,  # recv_base
        ctypes.c_uint64,  # flag_base
        ctypes.c_uint64,  # send_base
        ctypes.c_uint64,  # ctrl_base
        ctypes.c_int64,   # slot_bytes
        ctypes.c_int,     # flag_stride
        ctypes.c_uint64,  # epoch_ptr
        ctypes.c_uint64,  # stage_counter_ptr
        ctypes.c_uint64,  # tail_counter_ptr
        ctypes.c_uint64,  # poison_ptr
        ctypes.c_uint32,  # spin_limit
        ctypes.c_uint64,  # streams_ptr
        ctypes.c_uint64,  # write_logit_ptr
        ctypes.c_uint64,  # retention_logit_ptr
        ctypes.c_float,   # max_forget
        ctypes.c_uint64,  # read_logit1_ptr
        ctypes.c_uint64,  # weight1_base
        ctypes.c_float,   # eps1
        ctypes.c_uint64,  # new_streams_ptr
        ctypes.c_uint64,  # out1_base
        ctypes.c_uint64,  # q1_ptr
        ctypes.c_uint64,  # scale1_ptr
        ctypes.c_uint64,  # down_in_base
        ctypes.c_uint64,  # gate_in_base
        ctypes.c_uint64,  # down_out_base
        ctypes.c_uint64,  # gate_out_base
    ]
    gfn = lib.roce_launch_fused_wide_residual_gather
    gfn.restype = ctypes.c_int
    gfn.argtypes = gather_argtypes
    gfn_vr = lib.roce_launch_fused_wide_residual_gather_vr
    gfn_vr.restype = ctypes.c_int
    gfn_vr.argtypes = [*gather_argtypes, ctypes.c_uint64]

    ar_start_argtypes = [
        ctypes.c_int,     # grid_x
        ctypes.c_void_p,  # stream_ptr
        ctypes.c_uint64,  # src_base
        ctypes.c_int,     # size_packs
        ctypes.c_uint64,  # send_base
        ctypes.c_uint64,  # ctrl_base
        ctypes.c_int64,   # slot_bytes
        ctypes.c_uint64,  # epoch_ptr
        ctypes.c_uint64,  # stage_counter_ptr
        ctypes.c_uint64,  # poison_ptr
    ]
    ar_start = lib.roce_launch_ar_bf16_start
    ar_start.restype = ctypes.c_int
    ar_start.argtypes = ar_start_argtypes
    ar_start_vr = lib.roce_launch_ar_bf16_start_vr
    ar_start_vr.restype = ctypes.c_int
    ar_start_vr.argtypes = [*ar_start_argtypes, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]

    ar_finish_argtypes = [
        ctypes.c_int,     # world_size
        ctypes.c_int,     # rail_count
        ctypes.c_int,     # grid_x
        ctypes.c_void_p,  # stream_ptr
        ctypes.c_uint64,  # dst_base
        ctypes.c_int,     # size_packs
        ctypes.c_int,     # rank
        ctypes.c_uint64,  # recv_base
        ctypes.c_uint64,  # flag_base
        ctypes.c_uint64,  # send_base
        ctypes.c_uint64,  # ctrl_base
        ctypes.c_int64,   # slot_bytes
        ctypes.c_int,     # flag_stride
        ctypes.c_uint64,  # epoch_ptr
        ctypes.c_uint64,  # tail_counter_ptr
        ctypes.c_uint64,  # poison_ptr
        ctypes.c_uint32,  # spin_limit
    ]
    ar_finish = lib.roce_launch_ar_bf16_finish
    ar_finish.restype = ctypes.c_int
    ar_finish.argtypes = ar_finish_argtypes
    ar_finish_vr = lib.roce_launch_ar_bf16_finish_vr
    ar_finish_vr.restype = ctypes.c_int
    ar_finish_vr.argtypes = [*ar_finish_argtypes, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]

    wr_start_argtypes = [
        ctypes.c_int,     # grid_x
        ctypes.c_void_p,  # stream_ptr
        ctypes.c_uint64,  # update_base
        ctypes.c_int,     # num_tokens
        ctypes.c_uint64,  # send_base
        ctypes.c_uint64,  # ctrl_base
        ctypes.c_int64,   # slot_bytes
        ctypes.c_uint64,  # epoch_ptr
        ctypes.c_uint64,  # stage_counter_ptr
        ctypes.c_uint64,  # poison_ptr
    ]
    wr_start = lib.roce_launch_fused_wide_residual_start
    wr_start.restype = ctypes.c_int
    wr_start.argtypes = wr_start_argtypes
    wr_start_vr = lib.roce_launch_fused_wide_residual_start_vr
    wr_start_vr.restype = ctypes.c_int
    wr_start_vr.argtypes = [*wr_start_argtypes, ctypes.c_uint64]

    wr_finish_argtypes = [
        ctypes.c_int,     # world_size
        ctypes.c_int,     # rail_count
        ctypes.c_int,     # streams_is_bf16
        ctypes.c_int,     # flags
        ctypes.c_int,     # grid_x
        ctypes.c_void_p,  # stream_ptr
        ctypes.c_int,     # num_tokens
        ctypes.c_int,     # rank
        ctypes.c_uint64,  # recv_base
        ctypes.c_uint64,  # flag_base
        ctypes.c_uint64,  # send_base
        ctypes.c_uint64,  # ctrl_base
        ctypes.c_int64,   # slot_bytes
        ctypes.c_int,     # flag_stride
        ctypes.c_uint64,  # epoch_ptr
        ctypes.c_uint64,  # tail_counter_ptr
        ctypes.c_uint64,  # poison_ptr
        ctypes.c_uint32,  # spin_limit
        ctypes.c_uint64,  # streams_ptr
        ctypes.c_uint64,  # write_logit_ptr
        ctypes.c_uint64,  # retention_logit_ptr
        ctypes.c_float,   # max_forget
        ctypes.c_uint64,  # read_logit1_ptr
        ctypes.c_uint64,  # weight1_base
        ctypes.c_float,   # eps1
        ctypes.c_uint64,  # new_streams_ptr
        ctypes.c_uint64,  # out1_base
        ctypes.c_uint64,  # q1_ptr
        ctypes.c_uint64,  # scale1_ptr
    ]
    wr_finish = lib.roce_launch_fused_wide_residual_finish
    wr_finish.restype = ctypes.c_int
    wr_finish.argtypes = wr_finish_argtypes
    wr_finish_vr = lib.roce_launch_fused_wide_residual_finish_vr
    wr_finish_vr.restype = ctypes.c_int
    wr_finish_vr.argtypes = [*wr_finish_argtypes, ctypes.c_uint64]

    ag3_start_argtypes = [
        ctypes.c_void_p,  # stream_ptr
        ctypes.c_uint64,  # down_in_base
        ctypes.c_uint64,  # gate_in_base
        ctypes.c_uint64,  # wqb_in_base
        ctypes.c_int,     # num_tokens
        ctypes.c_int,     # down_packs
        ctypes.c_int,     # gate_packs
        ctypes.c_int,     # wqb_packs
        ctypes.c_uint64,  # send_base
        ctypes.c_uint64,  # ctrl_base
        ctypes.c_int64,   # slot_bytes
        ctypes.c_uint64,  # epoch_ptr
        ctypes.c_uint64,  # poison_ptr
    ]
    ag3_start = lib.roce_launch_ag_packed3_start
    ag3_start.restype = ctypes.c_int
    ag3_start.argtypes = ag3_start_argtypes
    ag3_start_vr = lib.roce_launch_ag_packed3_start_vr
    ag3_start_vr.restype = ctypes.c_int
    ag3_start_vr.argtypes = [*ag3_start_argtypes, ctypes.c_uint64]

    ag3_finish_argtypes = [
        ctypes.c_int,     # world_size
        ctypes.c_int,     # rail_count
        ctypes.c_void_p,  # stream_ptr
        ctypes.c_uint64,  # down_out_base
        ctypes.c_uint64,  # gate_out_base
        ctypes.c_uint64,  # wqb_out_base
        ctypes.c_int,     # num_tokens
        ctypes.c_int,     # down_packs
        ctypes.c_int,     # gate_packs
        ctypes.c_int,     # wqb_packs
        ctypes.c_int,     # rank
        ctypes.c_uint64,  # recv_base
        ctypes.c_uint64,  # flag_base
        ctypes.c_uint64,  # send_base
        ctypes.c_uint64,  # ctrl_base
        ctypes.c_int64,   # slot_bytes
        ctypes.c_int,     # flag_stride
        ctypes.c_uint64,  # epoch_ptr
        ctypes.c_uint64,  # poison_ptr
        ctypes.c_uint32,  # spin_limit
    ]
    ag3_finish = lib.roce_launch_ag_packed3_finish
    ag3_finish.restype = ctypes.c_int
    ag3_finish.argtypes = ag3_finish_argtypes
    ag3_finish_vr = lib.roce_launch_ag_packed3_finish_vr
    ag3_finish_vr.restype = ctypes.c_int
    ag3_finish_vr.argtypes = [*ag3_finish_argtypes, ctypes.c_uint64]

    _LIB_CACHE[key] = lib
    return lib


def _load_twoshot_library() -> ctypes.CDLL:
    cu_path = Path(__file__).with_name("_roce_wide_residual_twoshot.cu")
    if not cu_path.is_file():
        raise FileNotFoundError(f"Missing CUDA source: {cu_path}")
    arch = _cuda_arch_flag()
    use_recv_cg = (
        os.getenv("VLLM_ROCENANTE_FUSED_WIDE_RECV_CG", "0").strip().lower()
        not in _FALSY
    )
    src_hash = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:16]
    key = f"{arch}_{src_hash}_{'cg' if use_recv_cg else 'sys'}"
    cached = _TWOSHOT_LIB_CACHE.get(key)
    if cached is not None:
        return cached

    out_dir = _cache_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / f"roce_wide_residual_twoshot_{key}.so"
    ptxas_path = out_dir / f"roce_wide_residual_twoshot_{key}.ptxas.log"
    if not so_path.is_file():
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".roce_wr_ts_{key}_", suffix=".so", dir=str(out_dir)
        )
        os.close(fd)
        try:
            cmd = [
                "nvcc",
                "-O3",
                f"-arch={arch}",
                "--ptxas-options=-v",
                *(["-DROCE_WR_RECV_CG=1"] if use_recv_cg else []),
                "--compiler-options",
                "-fPIC",
                "-shared",
                str(cu_path),
                "-o",
                tmp_name,
            ]
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
            os.replace(tmp_name, so_path)
            try:
                tmp_log = f"{ptxas_path}.{os.getpid()}.tmp"
                Path(tmp_log).write_text(proc.stderr or "", encoding="utf-8")
                os.replace(tmp_log, ptxas_path)
            except OSError:
                pass
            _TWOSHOT_PTXAS_LOG[key] = proc.stderr or ""
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
    elif ptxas_path.is_file():
        try:
            _TWOSHOT_PTXAS_LOG[key] = ptxas_path.read_text(encoding="utf-8")
        except OSError:
            pass

    lib = ctypes.CDLL(str(so_path))
    ts_argtypes = [
        ctypes.c_int,     # world_size
        ctypes.c_int,     # rail_count
        ctypes.c_int,     # streams_is_bf16
        ctypes.c_int,     # update_is_fp32
        ctypes.c_int,     # gather_dg
        ctypes.c_int,     # flags
        ctypes.c_int,     # grid_p1
        ctypes.c_int,     # grid_p2
        ctypes.c_void_p,  # stream_ptr
        ctypes.c_uint64,  # update_base
        ctypes.c_int,     # num_tokens
        ctypes.c_int,     # rank
        ctypes.c_uint64,  # recv_base
        ctypes.c_uint64,  # flag_base
        ctypes.c_uint64,  # send_base
        ctypes.c_uint64,  # ctrl_base
        ctypes.c_int64,   # slot_bytes
        ctypes.c_int,     # flag_stride
        ctypes.c_uint64,  # epoch_ptr
        ctypes.c_uint64,  # stage_counter_p1_ptr
        ctypes.c_uint64,  # tail_counter_p2_ptr
        ctypes.c_uint64,  # poison_ptr
        ctypes.c_uint32,  # spin_limit
        ctypes.c_uint64,  # ready_seq_ptr
        ctypes.c_uint64,  # streams_ptr
        ctypes.c_uint64,  # extra_update_base
        ctypes.c_uint64,  # write_logit_ptr
        ctypes.c_uint64,  # retention_logit_ptr
        ctypes.c_float,   # max_forget
        ctypes.c_uint64,  # read_logit1_ptr
        ctypes.c_uint64,  # weight1_base
        ctypes.c_float,   # eps1
        ctypes.c_uint64,  # read_logit2_ptr
        ctypes.c_uint64,  # weight2_base
        ctypes.c_float,   # eps2
        ctypes.c_uint64,  # new_streams_ptr
        ctypes.c_uint64,  # out1_base
        ctypes.c_uint64,  # q1_ptr
        ctypes.c_uint64,  # scale1_ptr
        ctypes.c_uint64,  # out2_base
        ctypes.c_uint64,  # q2_ptr
        ctypes.c_uint64,  # scale2_ptr
        ctypes.c_uint64,  # down_in_base
        ctypes.c_uint64,  # gate_in_base
        ctypes.c_uint64,  # down_out_base
        ctypes.c_uint64,  # gate_out_base
    ]
    ts_fn = lib.roce_launch_fused_wide_residual_twoshot
    ts_fn.restype = ctypes.c_int
    ts_fn.argtypes = ts_argtypes
    ts_fn_vr = lib.roce_launch_fused_wide_residual_twoshot_vr
    ts_fn_vr.restype = ctypes.c_int
    ts_fn_vr.argtypes = [*ts_argtypes, ctypes.c_uint64, ctypes.c_int64]

    ts_p1_vr = lib.roce_launch_fused_wide_residual_twoshot_p1_vr
    ts_p1_vr.restype = ctypes.c_int
    ts_p1_vr.argtypes = [
        ctypes.c_int,     # world_size
        ctypes.c_int,     # rail_count
        ctypes.c_int,     # update_is_fp32
        ctypes.c_int,     # gather_dg
        ctypes.c_int,     # flags
        ctypes.c_int,     # grid_p1
        ctypes.c_void_p,  # stream_ptr
        ctypes.c_uint64,  # update_base
        ctypes.c_int,     # num_tokens
        ctypes.c_int,     # rank
        ctypes.c_uint64,  # send_base
        ctypes.c_uint64,  # ctrl_base
        ctypes.c_int64,   # slot_bytes
        ctypes.c_uint64,  # epoch_ptr
        ctypes.c_uint64,  # stage_counter_p1_ptr
        ctypes.c_uint64,  # poison_ptr
        ctypes.c_uint64,  # down_in_base
        ctypes.c_uint64,  # gate_in_base
        ctypes.c_uint64,  # is_padding_ptr
        ctypes.c_int64,   # min_twoshot_bytes
    ]
    ts_p2p3_vr = lib.roce_launch_fused_wide_residual_twoshot_p2p3_vr
    ts_p2p3_vr.restype = ctypes.c_int
    ts_p2p3_vr.argtypes = [*ts_argtypes, ctypes.c_uint64, ctypes.c_int64]

    lr_argtypes = [
        ctypes.c_int,     # world_size
        ctypes.c_int,     # rail_count
        ctypes.c_int,     # streams_is_bf16
        ctypes.c_int,     # update_is_fp32
        ctypes.c_int,     # gather_dg
        ctypes.c_int,     # flags
        ctypes.c_int,     # grid_x
        ctypes.c_void_p,  # stream_ptr
        ctypes.c_uint64,  # update_base
        ctypes.c_int,     # num_tokens
        ctypes.c_int,     # rank
        ctypes.c_uint64,  # recv_base
        ctypes.c_uint64,  # flag_base
        ctypes.c_uint64,  # send_base
        ctypes.c_uint64,  # ctrl_base
        ctypes.c_int64,   # slot_bytes
        ctypes.c_int,     # flag_stride
        ctypes.c_uint64,  # epoch_ptr
        ctypes.c_uint64,  # stage_counter_ptr
        ctypes.c_uint64,  # tail_counter_ptr
        ctypes.c_uint64,  # poison_ptr
        ctypes.c_uint32,  # spin_limit
        ctypes.c_uint64,  # doorbell_seq_ptr
        ctypes.c_uint64,  # ready_seq_ptr
        ctypes.c_uint64,  # streams_ptr
        ctypes.c_uint64,  # extra_update_base
        ctypes.c_uint64,  # write_logit_ptr
        ctypes.c_uint64,  # retention_logit_ptr
        ctypes.c_float,   # max_forget
        ctypes.c_uint64,  # read_logit1_ptr
        ctypes.c_uint64,  # weight1_base
        ctypes.c_float,   # eps1
        ctypes.c_uint64,  # read_logit2_ptr
        ctypes.c_uint64,  # weight2_base
        ctypes.c_float,   # eps2
        ctypes.c_uint64,  # new_streams_ptr
        ctypes.c_uint64,  # out1_base
        ctypes.c_uint64,  # q1_ptr
        ctypes.c_uint64,  # scale1_ptr
        ctypes.c_uint64,  # out2_base
        ctypes.c_uint64,  # q2_ptr
        ctypes.c_uint64,  # scale2_ptr
        ctypes.c_uint64,  # down_in_base
        ctypes.c_uint64,  # gate_in_base
        ctypes.c_uint64,  # down_out_base
        ctypes.c_uint64,  # gate_out_base
    ]
    lr_fn = lib.roce_launch_fused_wide_residual_lowreg
    lr_fn.restype = ctypes.c_int
    lr_fn.argtypes = lr_argtypes
    lr_fn_vr = lib.roce_launch_fused_wide_residual_lowreg_vr
    lr_fn_vr.restype = ctypes.c_int
    lr_fn_vr.argtypes = [*lr_argtypes, ctypes.c_uint64]

    _TWOSHOT_LIB_CACHE[key] = lib
    return lib


def get_twoshot_ptxas_report() -> str:
    """Return the cached `nvcc --ptxas-options=-v` register/spill report."""
    for v in _TWOSHOT_PTXAS_LOG.values():
        if v:
            return v
    return ""


def pick_grid_x(
    num_tokens: int,
    max_blocks: int,
    *,
    floor_pow2: bool | None = None,
) -> int:
    """Return a power-of-two CTA count <= ``max_blocks``.

    Must remain a power of two so ``RoceOneshotAllReduce._counter_addresses``
    and the 32-bit wraparound modulo ``(prior + 1) % gdim == 0`` stay valid.
    Default rounds up to 1 CTA/token (M=5 -> 8). With ``floor_pow2=True``
    (``VLLM_ROCENANTE_FUSED_WIDE_FLOOR_GRID=1``), rounds down so every CTA
    processes >= 1 row with zero idle CTAs (M=5 -> 4).
    """
    if num_tokens <= 1:
        return 1
    use_floor = (
        is_rocenante_fused_wide_floor_grid_enabled()
        if floor_pow2 is None
        else floor_pow2
    )
    if use_floor:
        return min(1 << (num_tokens.bit_length() - 1), int(max_blocks))
    return min(1 << (num_tokens - 1).bit_length(), int(max_blocks))


class RoceWideResidual:
    """Fused RoCEnante all-reduce + ML5 3-stream wide-residual launcher."""

    def __init__(self, roce_comm: Any, hidden_size: int, num_streams: int) -> None:
        if hidden_size != _SUPPORTED_HIDDEN or num_streams != _SUPPORTED_STREAMS:
            raise ValueError(
                f"RoceWideResidual supports hidden={_SUPPORTED_HIDDEN}, "
                f"streams={_SUPPORTED_STREAMS}; got hidden={hidden_size}, "
                f"streams={num_streams}"
            )
        rt = roce_comm.raw_runtime
        if rt is None:
            raise RuntimeError("RoCEnante runtime is not initialized")
        if rt.world_size not in _SUPPORTED_WORLD_SIZES:
            raise ValueError(f"Unsupported world_size={rt.world_size}")
        if rt.rail_count not in _SUPPORTED_RAIL_COUNTS:
            raise ValueError(f"Unsupported rail_count={rt.rail_count}")

        self._roce_comm = roce_comm
        self._rt = rt
        self.tp = rt.world_size
        self.hidden_size = hidden_size
        self.num_streams = num_streams

        max_by_slot = rt.max_size // (hidden_size * 2)
        max_by_slot_fp32 = rt.max_size // (hidden_size * 4)
        per_tok_gather = (
            hidden_size * 2
            + (_SUPPORTED_GATHER_DOWN // self.tp) * 2
            + (_SUPPORTED_GATHER_GATE // self.tp) * 4
        )
        max_by_slot_gather = rt.max_size // per_tok_gather
        env_cap = int(
            os.getenv(ENV_FUSED_WIDE_MAX_TOKENS, str(DEFAULT_FUSED_WIDE_MAX_TOKENS))
        )
        if env_cap <= 0:
            raise ValueError(f"{ENV_FUSED_WIDE_MAX_TOKENS} must be > 0, got {env_cap}")
        self.capacity = min(env_cap, max_by_slot)
        self.capacity_fp32 = min(env_cap, max_by_slot_fp32)
        self.capacity_gather = min(env_cap, max_by_slot_gather)
        if self.capacity <= 0:
            raise ValueError(
                f"RoCEnante max_size={rt.max_size} too small for hidden={hidden_size}"
            )
        self._lib = _load_fused_library()
        want_twoshot_eager = (
            is_rocenante_wide_two_shot_enabled()
            or is_rocenante_wide_low_reg_enabled()
            or (
                os.getenv("VLLM_MISTRAL5_FFN_OWN_SLICE_OVERLAP", "").strip().lower()
                not in _FALSY
            )
        )
        self._twoshot_lib: ctypes.CDLL | None = (
            _load_twoshot_library() if want_twoshot_eager else None
        )
        # GPU-local 2x uint32 synchronization words for block-0-only polling:
        #   [0]: doorbell_seq_ptr (one-shot low-reg: last staging block -> block 0)
        #   [1]: ready_seq_ptr    (two-shot & low-reg: block 0 -> blocks 1..gdim-1)
        self._sync_words = torch.zeros(2, dtype=torch.int32, device=rt.device)
        self._doorbell_seq_address = self._sync_words.data_ptr()
        self._ready_seq_address = self._sync_words.data_ptr() + 4
        self._announced = False
        self._announced_gather = False
        self._announced_twoshot = False
        self._announced_split_ar = False
        self._announced_split_wr = False
        self._announced_split_ag = False
        self._announced_split_twoshot = False
        self._announced_split_ag_bf16 = False
        self._split_in_flight: str | None = None
        self._split_stream_ptr: int = 0
        self._split_grid_x: int = 0
        self._split_grid_p1: int = 0
        self._split_size_packs: int = 0
        self._split_num_tokens: int = 0
        self._split_row_packs: int = 0
        self._split_is_padding_ptr: int = 0
        self._split_ag_packs: tuple[int, int, int] = (0, 0, 0)
        self._split_update_fp32: bool = False
        self._split_flags: int = 0
        self._split_prefetch_join: Callable[[], None] | None = None

    @contextmanager
    def _finish_split(self):
        # Called under rt._lock. A validation or launch error must retain
        # ownership: the doorbell already rang but epoch has not advanced.
        if self._rt._split_owner is not self:
            raise RuntimeError("RoCE split finish does not own the reserved epoch")
        yield
        self._split_in_flight = None
        self._split_is_padding_ptr = 0
        self._split_prefetch_join = None
        self._rt._split_owner = None

    def _resolve_valid_rows_padding_ptr(
        self,
        num_tokens: int,
        is_padding: torch.Tensor | None = None,
    ) -> int:
        """Return device pointer of a validated 1D CUDA bool ``is_padding[num_tokens]``
        mask when ``VLLM_ROCENANTE_WIDE_VALID_ROWS=1``; otherwise 0."""
        if num_tokens <= 1 or not is_rocenante_wide_valid_rows_enabled():
            return 0
        pad = is_padding
        if pad is None:
            try:
                import vllm.envs as envs
                from vllm.forward_context import (
                    get_forward_context,
                    is_forward_context_available,
                )

                if not getattr(envs, "VLLM_MOE_SKIP_PADDING", True):
                    return 0
                if not is_forward_context_available():
                    return 0
                pad = get_forward_context().is_padding
            except Exception:
                return 0
        if (
            pad is None
            or not pad.is_cuda
            or pad.dtype != torch.bool
            or not pad.is_contiguous()
            or pad.ndim != 1
            or pad.shape[0] != num_tokens
            or pad.device != self._rt.device
        ):
            return 0
        return int(pad.data_ptr())

    def prepare_twoshot(self) -> ctypes.CDLL:
        """Eagerly compile/load `_roce_wide_residual_twoshot.cu` ahead of capture."""
        if self._twoshot_lib is None:
            self._twoshot_lib = _load_twoshot_library()
        return self._twoshot_lib

    @staticmethod
    def encode_flags(
        *,
        has_extra_update: bool,
        store_normed1: bool,
        quantize1: bool,
        read2: bool,
        store_normed2: bool,
        quantize2: bool,
    ) -> int:
        return (
            (int(has_extra_update) << 0)
            | (int(store_normed1) << 1)
            | (int(quantize1) << 2)
            | (int(read2) << 3)
            | (int(read2 and store_normed2) << 4)
            | (int(read2 and quantize2) << 5)
        )

    @classmethod
    def supports_flags(cls, flags: int) -> bool:
        return flags in _SUPPORTED_FLAGS

    @classmethod
    def supports_flags_fp32(cls, flags: int) -> bool:
        return flags in _SUPPORTED_FLAGS and (flags & 1) == 0

    @classmethod
    def supports_flags_gather(cls, flags: int) -> bool:
        return flags in _SUPPORTED_FLAGS_GATHER

    @classmethod
    def gather_packet_bytes_per_token(cls, tp_size: int) -> int:
        if tp_size not in _SUPPORTED_WORLD_SIZES:
            raise ValueError(f"Unsupported tp_size={tp_size} for fused gather")
        return (
            _SUPPORTED_HIDDEN * 2
            + (_SUPPORTED_GATHER_DOWN // tp_size) * 2
            + (_SUPPORTED_GATHER_GATE // tp_size) * 4
        )

    def run_into(
        self,
        *,
        partial: torch.Tensor,
        streams: torch.Tensor,
        extra_update: torch.Tensor | None,
        write_logit: torch.Tensor,
        retention_logit: torch.Tensor,
        max_forget: float,
        read_logit1: torch.Tensor,
        gamma1: torch.Tensor,
        eps1: float,
        read_logit2: torch.Tensor | None,
        gamma2: torch.Tensor | None,
        eps2: float,
        flags: int,
        outputs: tuple[
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
        ],
        update_is_fp32: bool = False,
        is_padding: torch.Tensor | None = None,
        after_p1: Callable[[], None] | None = None,
    ) -> None:
        rt = self._rt
        if self._roce_comm.disabled or rt._closed or rt._proxy is None:
            raise RuntimeError("RoCEnante runtime is closed")
        num_tokens = streams.shape[0]
        cap = self.capacity_fp32 if update_is_fp32 else self.capacity
        if num_tokens <= 0 or num_tokens > cap:
            raise ValueError(f"num_tokens={num_tokens} outside [1, {cap}]")
        if update_is_fp32:
            if partial.dtype != torch.float32:
                raise ValueError(
                    f"Expected float32 partial for update_is_fp32, got {partial.dtype}"
                )
            if extra_update is not None or not self.supports_flags_fp32(flags):
                raise ValueError(
                    f"FP32 fused wide-residual does not support extra_update/flags=0x{flags:x}"
                )
        if streams.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"Unsupported streams.dtype={streams.dtype}")
        streams_is_bf16 = int(streams.dtype == torch.bfloat16)
        new_streams, out1, q1, scale1, out2, q2, scale2 = outputs
        read2 = read_logit2 is not None
        grid_x = pick_grid_x(num_tokens, rt._blocks)
        stage_c, tail_c = rt._counter_addresses(grid_x)
        is_padding_ptr = self._resolve_valid_rows_padding_ptr(num_tokens, is_padding)
        use_two_shot = should_use_wide_two_shot(
            rt.world_size,
            num_tokens,
            update_is_fp32=update_is_fp32,
            gather_dg=False,
            slot_bytes=rt._slot_bytes,
        )
        use_lowreg = (not use_two_shot) and is_rocenante_wide_low_reg_enabled()
        launch_fn = (
            self._lib.roce_launch_fused_wide_residual_fp32_vr
            if update_is_fp32
            else self._lib.roce_launch_fused_wide_residual_vr
        )

        with rt._lock:
            rt._require_no_split()
            rt.check_health()
            with torch.cuda.device(rt.device):
                capturing = torch.cuda.is_current_stream_capturing()
                src = partial
                if src.data_ptr() % _PACK_BYTES != 0:
                    src = rt._aligned_scratch(0, partial)
                    src.copy_(partial)
                ext = extra_update
                if ext is not None and ext.data_ptr() % _PACK_BYTES != 0:
                    ext = rt._aligned_scratch(1, extra_update)
                    ext.copy_(extra_update)
                if use_two_shot and not self._announced_twoshot:
                    self._announced_twoshot = True
                    p1_w, p2_w, tot_w = twoshot_wire_bytes_per_rank(
                        rt.world_size,
                        num_tokens,
                        update_is_fp32=update_is_fp32,
                        gather_dg=False,
                    )
                    logger.info(
                        "ROCENANTE_FUSED_WIDE_RESIDUAL_TWO_SHOT_ROUTE rank=%d first_M=%d "
                        "update=%s flags=0x%x min_bytes=%d wire_per_rank=%dB(p1=%d,p2=%d)",
                        rt.rank,
                        num_tokens,
                        "float32" if update_is_fp32 else "bfloat16",
                        flags,
                        rocenante_wide_two_shot_min_bytes(),
                        tot_w,
                        p1_w,
                        p2_w,
                    )
                if not self._announced:
                    self._announced = True
                    logger.info(
                        "ROCENANTE_FUSED_WIDE_RESIDUAL_ROUTE rank=%d first_M=%d "
                        "streams=%s update=%s flags=0x%x grid_x=%d max_tokens=%d mode=%s",
                        rt.rank,
                        num_tokens,
                        str(streams.dtype).replace("torch.", ""),
                        "float32" if update_is_fp32 else "bfloat16",
                        flags,
                        grid_x,
                        cap,
                        "two_shot" if use_two_shot else ("one_shot_lowreg" if use_lowreg else "one_shot"),
                    )
                rt._order_stream(capturing)
                stream_ptr = torch.cuda.current_stream(rt.device).cuda_stream
                if use_two_shot:
                    ts_lib = self.prepare_twoshot()
                    grid_p1 = pick_twoshot_p1_grid_x(num_tokens, rt._blocks)
                    stage_c_p1, _ = rt._counter_addresses(grid_p1)
                    min_ts_bytes = rocenante_wide_two_shot_min_bytes()
                    if after_p1 is not None:
                        # Split two-shot between K1 (Phase-1 publication at
                        # _roce_wide_residual_twoshot.cu:849) and K2+K3 so
                        # post-P1 L2 prefetch starts immediately after K1 exits
                        # without contending with staging or fence.sc.sys.
                        rc = ts_lib.roce_launch_fused_wide_residual_twoshot_p1_vr(
                            rt.world_size,
                            rt.rail_count,
                            int(update_is_fp32),
                            0,
                            flags,
                            grid_p1,
                            ctypes.c_void_p(stream_ptr),
                            src.data_ptr(),
                            num_tokens,
                            rt.rank,
                            rt._send_base,
                            rt._ctrl_base,
                            rt._slot_bytes,
                            rt._epoch_address,
                            stage_c_p1,
                            rt._poison_address,
                            0,
                            0,
                            is_padding_ptr,
                            min_ts_bytes,
                        )
                        if rc != 0:
                            raise RuntimeError(
                                f"roce_launch_fused_wide_residual_twoshot_p1_vr failed with rc={rc} "
                                f"(world={rt.world_size}, rails={rt.rail_count}, flags=0x{flags:x})"
                            )
                        after_p1()
                        rc = ts_lib.roce_launch_fused_wide_residual_twoshot_p2p3_vr(
                            rt.world_size,
                            rt.rail_count,
                            streams_is_bf16,
                            int(update_is_fp32),
                            0,
                            flags,
                            grid_p1,
                            grid_x,
                            ctypes.c_void_p(stream_ptr),
                            src.data_ptr(),
                            num_tokens,
                            rt.rank,
                            rt._recv_base,
                            rt._flag_base,
                            rt._send_base,
                            rt._ctrl_base,
                            rt._slot_bytes,
                            rt._layout.flag_stride,
                            rt._epoch_address,
                            stage_c_p1,
                            tail_c,
                            rt._poison_address,
                            rt.spin_limit,
                            self._ready_seq_address,
                            streams.data_ptr(),
                            0 if ext is None else ext.data_ptr(),
                            write_logit.data_ptr(),
                            retention_logit.data_ptr(),
                            float(max_forget),
                            read_logit1.data_ptr(),
                            gamma1.data_ptr(),
                            float(eps1),
                            0 if not read2 else read_logit2.data_ptr(),
                            0 if (not read2 or gamma2 is None) else gamma2.data_ptr(),
                            float(eps2 if read2 else 0.0),
                            new_streams.data_ptr(),
                            0 if out1 is None else out1.data_ptr(),
                            0 if q1 is None else q1.data_ptr(),
                            0 if scale1 is None else scale1.data_ptr(),
                            0 if out2 is None else out2.data_ptr(),
                            0 if q2 is None else q2.data_ptr(),
                            0 if scale2 is None else scale2.data_ptr(),
                            0,
                            0,
                            0,
                            0,
                            is_padding_ptr,
                            min_ts_bytes,
                        )
                        if rc != 0:
                            raise RuntimeError(
                                f"roce_launch_fused_wide_residual_twoshot_p2p3_vr failed with rc={rc} "
                                f"(world={rt.world_size}, rails={rt.rail_count}, flags=0x{flags:x})"
                            )
                    else:
                        rc = ts_lib.roce_launch_fused_wide_residual_twoshot_vr(
                            rt.world_size,
                            rt.rail_count,
                            streams_is_bf16,
                            int(update_is_fp32),
                            0,
                            flags,
                            grid_p1,
                            grid_x,
                            ctypes.c_void_p(stream_ptr),
                            src.data_ptr(),
                            num_tokens,
                            rt.rank,
                            rt._recv_base,
                            rt._flag_base,
                            rt._send_base,
                            rt._ctrl_base,
                            rt._slot_bytes,
                            rt._layout.flag_stride,
                            rt._epoch_address,
                            stage_c_p1,
                            tail_c,
                            rt._poison_address,
                            rt.spin_limit,
                            self._ready_seq_address,
                            streams.data_ptr(),
                            0 if ext is None else ext.data_ptr(),
                            write_logit.data_ptr(),
                            retention_logit.data_ptr(),
                            float(max_forget),
                            read_logit1.data_ptr(),
                            gamma1.data_ptr(),
                            float(eps1),
                            0 if not read2 else read_logit2.data_ptr(),
                            0 if (not read2 or gamma2 is None) else gamma2.data_ptr(),
                            float(eps2 if read2 else 0.0),
                            new_streams.data_ptr(),
                            0 if out1 is None else out1.data_ptr(),
                            0 if q1 is None else q1.data_ptr(),
                            0 if scale1 is None else scale1.data_ptr(),
                            0 if out2 is None else out2.data_ptr(),
                            0 if q2 is None else q2.data_ptr(),
                            0 if scale2 is None else scale2.data_ptr(),
                            0,
                            0,
                            0,
                            0,
                            is_padding_ptr,
                            min_ts_bytes,
                        )
                        if rc != 0:
                            raise RuntimeError(
                                f"roce_launch_fused_wide_residual_twoshot_vr failed with rc={rc} "
                                f"(world={rt.world_size}, rails={rt.rail_count}, flags=0x{flags:x})"
                            )
                elif use_lowreg:
                    if after_p1 is not None:
                        after_p1()
                    ts_lib = self.prepare_twoshot()
                    rc = ts_lib.roce_launch_fused_wide_residual_lowreg_vr(
                        rt.world_size,
                        rt.rail_count,
                        streams_is_bf16,
                        int(update_is_fp32),
                        0,
                        flags,
                        grid_x,
                        ctypes.c_void_p(stream_ptr),
                        src.data_ptr(),
                        num_tokens,
                        rt.rank,
                        rt._recv_base,
                        rt._flag_base,
                        rt._send_base,
                        rt._ctrl_base,
                        rt._slot_bytes,
                        rt._layout.flag_stride,
                        rt._epoch_address,
                        stage_c,
                        tail_c,
                        rt._poison_address,
                        rt.spin_limit,
                        self._doorbell_seq_address,
                        self._ready_seq_address,
                        streams.data_ptr(),
                        0 if ext is None else ext.data_ptr(),
                        write_logit.data_ptr(),
                        retention_logit.data_ptr(),
                        float(max_forget),
                        read_logit1.data_ptr(),
                        gamma1.data_ptr(),
                        float(eps1),
                        0 if not read2 else read_logit2.data_ptr(),
                        0 if (not read2 or gamma2 is None) else gamma2.data_ptr(),
                        float(eps2 if read2 else 0.0),
                        new_streams.data_ptr(),
                        0 if out1 is None else out1.data_ptr(),
                        0 if q1 is None else q1.data_ptr(),
                        0 if scale1 is None else scale1.data_ptr(),
                        0 if out2 is None else out2.data_ptr(),
                        0 if q2 is None else q2.data_ptr(),
                        0 if scale2 is None else scale2.data_ptr(),
                        0,
                        0,
                        0,
                        0,
                        is_padding_ptr,
                    )
                    if rc != 0:
                        raise RuntimeError(
                            f"roce_launch_fused_wide_residual_lowreg_vr failed with rc={rc} "
                            f"(world={rt.world_size}, rails={rt.rail_count}, flags=0x{flags:x})"
                        )
                else:
                    if after_p1 is not None:
                        after_p1()
                    rc = launch_fn(
                        rt.world_size,
                        rt.rail_count,
                        streams_is_bf16,
                        flags,
                        grid_x,
                        ctypes.c_void_p(stream_ptr),
                        src.data_ptr(),
                        num_tokens,
                        rt.rank,
                        rt._recv_base,
                        rt._flag_base,
                        rt._send_base,
                        rt._ctrl_base,
                        rt._slot_bytes,
                        rt._layout.flag_stride,
                        rt._epoch_address,
                        stage_c,
                        tail_c,
                        rt._poison_address,
                        rt.spin_limit,
                        streams.data_ptr(),
                        0 if ext is None else ext.data_ptr(),
                        write_logit.data_ptr(),
                        retention_logit.data_ptr(),
                        float(max_forget),
                        read_logit1.data_ptr(),
                        gamma1.data_ptr(),
                        float(eps1),
                        0 if not read2 else read_logit2.data_ptr(),
                        0 if (not read2 or gamma2 is None) else gamma2.data_ptr(),
                        float(eps2 if read2 else 0.0),
                        new_streams.data_ptr(),
                        0 if out1 is None else out1.data_ptr(),
                        0 if q1 is None else q1.data_ptr(),
                        0 if scale1 is None else scale1.data_ptr(),
                        0 if out2 is None else out2.data_ptr(),
                        0 if q2 is None else q2.data_ptr(),
                        0 if scale2 is None else scale2.data_ptr(),
                        is_padding_ptr,
                    )
                    if rc != 0:
                        raise RuntimeError(
                            f"roce_launch_fused_wide_residual"
                            f"{'_fp32' if update_is_fp32 else ''}_vr failed with rc={rc} "
                            f"(world={rt.world_size}, rails={rt.rail_count}, flags=0x{flags:x})"
                        )
                rt._mark_stream(capturing)
        if not capturing:
            rt.check_health()

    def run_into_with_gather(
        self,
        *,
        partial: torch.Tensor,
        streams: torch.Tensor,
        write_logit: torch.Tensor,
        retention_logit: torch.Tensor,
        max_forget: float,
        read_logit1: torch.Tensor,
        gamma1: torch.Tensor,
        eps1: float,
        flags: int,
        down_slice: torch.Tensor,
        gate_slice: torch.Tensor,
        outputs: tuple[
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor,
            torch.Tensor,
        ],
        is_padding: torch.Tensor | None = None,
    ) -> None:
        rt = self._rt
        if self._roce_comm.disabled or rt._closed or rt._proxy is None:
            raise RuntimeError("RoCEnante runtime is closed")
        num_tokens = streams.shape[0]
        if num_tokens <= 0 or num_tokens > self.capacity_gather:
            raise ValueError(
                f"num_tokens={num_tokens} outside [1, {self.capacity_gather}]"
            )
        if not self.supports_flags_gather(flags):
            raise ValueError(
                f"Fused AR+gather wide-residual does not support flags=0x{flags:x}"
            )
        if streams.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"Unsupported streams.dtype={streams.dtype}")
        expected_down = _SUPPORTED_GATHER_DOWN // self.tp
        expected_gate = _SUPPORTED_GATHER_GATE // self.tp
        if (
            down_slice.dtype != torch.bfloat16
            or tuple(down_slice.shape) != (num_tokens, expected_down)
            or not down_slice.is_contiguous()
        ):
            raise ValueError(
                f"Expected contiguous bfloat16 down_slice ({num_tokens}, {expected_down}), "
                f"got {down_slice.dtype} {tuple(down_slice.shape)}"
            )
        if (
            gate_slice.dtype != torch.float32
            or tuple(gate_slice.shape) != (num_tokens, expected_gate)
            or not gate_slice.is_contiguous()
        ):
            raise ValueError(
                f"Expected contiguous float32 gate_slice ({num_tokens}, {expected_gate}), "
                f"got {gate_slice.dtype} {tuple(gate_slice.shape)}"
            )
        streams_is_bf16 = int(streams.dtype == torch.bfloat16)
        new_streams, out1, q1, scale1, down_out, gate_out = outputs
        grid_x = pick_grid_x(num_tokens, rt._blocks)
        stage_c, tail_c = rt._counter_addresses(grid_x)
        is_padding_ptr = self._resolve_valid_rows_padding_ptr(num_tokens, is_padding)
        use_two_shot = should_use_wide_two_shot(
            rt.world_size,
            num_tokens,
            update_is_fp32=False,
            gather_dg=True,
            slot_bytes=rt._slot_bytes,
        )
        use_lowreg = (not use_two_shot) and is_rocenante_wide_low_reg_enabled()

        with rt._lock:
            rt._require_no_split()
            rt.check_health()
            with torch.cuda.device(rt.device):
                capturing = torch.cuda.is_current_stream_capturing()
                src = partial
                if src.data_ptr() % _PACK_BYTES != 0:
                    src = rt._aligned_scratch(0, partial)
                    src.copy_(partial)
                d_in = down_slice
                if d_in.data_ptr() % _PACK_BYTES != 0:
                    d_in = d_in.clone()
                g_in = gate_slice
                if g_in.data_ptr() % _PACK_BYTES != 0:
                    g_in = g_in.clone()
                if use_two_shot and not self._announced_twoshot:
                    self._announced_twoshot = True
                    p1_w, p2_w, tot_w = twoshot_wire_bytes_per_rank(
                        rt.world_size,
                        num_tokens,
                        update_is_fp32=False,
                        gather_dg=True,
                    )
                    logger.info(
                        "ROCENANTE_FUSED_WIDE_RESIDUAL_TWO_SHOT_ROUTE rank=%d first_M=%d "
                        "update=bfloat16+gather flags=0x%x min_bytes=%d wire_per_rank=%dB(p1=%d,p2=%d)",
                        rt.rank,
                        num_tokens,
                        flags,
                        rocenante_wide_two_shot_min_bytes(),
                        tot_w,
                        p1_w,
                        p2_w,
                    )
                if not self._announced_gather:
                    self._announced_gather = True
                    logger.info(
                        "ROCENANTE_FUSED_WIDE_RESIDUAL_GATHER_ROUTE rank=%d first_M=%d "
                        "streams=%s flags=0x%x grid_x=%d max_tokens=%d bytes_per_tok=%d mode=%s",
                        rt.rank,
                        num_tokens,
                        str(streams.dtype).replace("torch.", ""),
                        flags,
                        grid_x,
                        self.capacity_gather,
                        self.gather_packet_bytes_per_token(self.tp),
                        "two_shot" if use_two_shot else ("one_shot_lowreg" if use_lowreg else "one_shot"),
                    )
                rt._order_stream(capturing)
                stream_ptr = torch.cuda.current_stream(rt.device).cuda_stream
                if use_two_shot:
                    ts_lib = self.prepare_twoshot()
                    grid_p1 = pick_twoshot_p1_grid_x(num_tokens, rt._blocks)
                    stage_c_p1, _ = rt._counter_addresses(grid_p1)
                    rc = ts_lib.roce_launch_fused_wide_residual_twoshot_vr(
                        rt.world_size,
                        rt.rail_count,
                        streams_is_bf16,
                        0,
                        1,
                        flags,
                        grid_p1,
                        grid_x,
                        ctypes.c_void_p(stream_ptr),
                        src.data_ptr(),
                        num_tokens,
                        rt.rank,
                        rt._recv_base,
                        rt._flag_base,
                        rt._send_base,
                        rt._ctrl_base,
                        rt._slot_bytes,
                        rt._layout.flag_stride,
                        rt._epoch_address,
                        stage_c_p1,
                        tail_c,
                        rt._poison_address,
                        rt.spin_limit,
                        self._ready_seq_address,
                        streams.data_ptr(),
                        0,
                        write_logit.data_ptr(),
                        retention_logit.data_ptr(),
                        float(max_forget),
                        read_logit1.data_ptr(),
                        gamma1.data_ptr(),
                        float(eps1),
                        0,
                        0,
                        0.0,
                        new_streams.data_ptr(),
                        0 if out1 is None else out1.data_ptr(),
                        0 if q1 is None else q1.data_ptr(),
                        0 if scale1 is None else scale1.data_ptr(),
                        0,
                        0,
                        0,
                        d_in.data_ptr(),
                        g_in.data_ptr(),
                        down_out.data_ptr(),
                        gate_out.data_ptr(),
                        is_padding_ptr,
                        rocenante_wide_two_shot_min_bytes(),
                    )
                    if rc != 0:
                        raise RuntimeError(
                            f"roce_launch_fused_wide_residual_twoshot_vr(gather) failed with rc={rc} "
                            f"(world={rt.world_size}, rails={rt.rail_count}, flags=0x{flags:x})"
                        )
                elif use_lowreg:
                    ts_lib = self.prepare_twoshot()
                    rc = ts_lib.roce_launch_fused_wide_residual_lowreg_vr(
                        rt.world_size,
                        rt.rail_count,
                        streams_is_bf16,
                        0,
                        1,
                        flags,
                        grid_x,
                        ctypes.c_void_p(stream_ptr),
                        src.data_ptr(),
                        num_tokens,
                        rt.rank,
                        rt._recv_base,
                        rt._flag_base,
                        rt._send_base,
                        rt._ctrl_base,
                        rt._slot_bytes,
                        rt._layout.flag_stride,
                        rt._epoch_address,
                        stage_c,
                        tail_c,
                        rt._poison_address,
                        rt.spin_limit,
                        self._doorbell_seq_address,
                        self._ready_seq_address,
                        streams.data_ptr(),
                        0,
                        write_logit.data_ptr(),
                        retention_logit.data_ptr(),
                        float(max_forget),
                        read_logit1.data_ptr(),
                        gamma1.data_ptr(),
                        float(eps1),
                        0,
                        0,
                        0.0,
                        new_streams.data_ptr(),
                        0 if out1 is None else out1.data_ptr(),
                        0 if q1 is None else q1.data_ptr(),
                        0 if scale1 is None else scale1.data_ptr(),
                        0,
                        0,
                        0,
                        d_in.data_ptr(),
                        g_in.data_ptr(),
                        down_out.data_ptr(),
                        gate_out.data_ptr(),
                        is_padding_ptr,
                    )
                    if rc != 0:
                        raise RuntimeError(
                            f"roce_launch_fused_wide_residual_lowreg_vr(gather) failed with rc={rc} "
                            f"(world={rt.world_size}, rails={rt.rail_count}, flags=0x{flags:x})"
                        )
                else:
                    rc = self._lib.roce_launch_fused_wide_residual_gather_vr(
                        rt.world_size,
                        rt.rail_count,
                        streams_is_bf16,
                        flags,
                        grid_x,
                        ctypes.c_void_p(stream_ptr),
                        src.data_ptr(),
                        num_tokens,
                        rt.rank,
                        rt._recv_base,
                        rt._flag_base,
                        rt._send_base,
                        rt._ctrl_base,
                        rt._slot_bytes,
                        rt._layout.flag_stride,
                        rt._epoch_address,
                        stage_c,
                        tail_c,
                        rt._poison_address,
                        rt.spin_limit,
                        streams.data_ptr(),
                        write_logit.data_ptr(),
                        retention_logit.data_ptr(),
                        float(max_forget),
                        read_logit1.data_ptr(),
                        gamma1.data_ptr(),
                        float(eps1),
                        new_streams.data_ptr(),
                        0 if out1 is None else out1.data_ptr(),
                        0 if q1 is None else q1.data_ptr(),
                        0 if scale1 is None else scale1.data_ptr(),
                        d_in.data_ptr(),
                        g_in.data_ptr(),
                        down_out.data_ptr(),
                        gate_out.data_ptr(),
                        is_padding_ptr,
                    )
                    if rc != 0:
                        raise RuntimeError(
                            f"roce_launch_fused_wide_residual_gather_vr failed with rc={rc} "
                            f"(world={rt.world_size}, rails={rt.rail_count}, flags=0x{flags:x})"
                        )
                rt._mark_stream(capturing)
        if not capturing:
            rt.check_health()

    def ar_bf16_start(
        self,
        partial: torch.Tensor,
        *,
        is_padding: torch.Tensor | None = None,
    ) -> None:
        """Stage a contiguous BF16 tensor into RoCE send[slot] and ring the proxy
        doorbell without waiting for peers (must be paired with `ar_bf16_finish`)."""
        rt = self._rt
        if self._roce_comm.disabled or rt._closed or rt._proxy is None:
            raise RuntimeError("RoCEnante runtime is closed")
        if partial.dtype != torch.bfloat16 or not partial.is_contiguous():
            raise ValueError(
                f"ar_bf16_start requires contiguous bfloat16, got {partial.dtype}"
            )
        nbytes = partial.numel() * partial.element_size()
        if nbytes <= 0 or nbytes > rt.max_size or nbytes % _PACK_BYTES != 0:
            raise ValueError(
                f"ar_bf16_start invalid nbytes={nbytes} (max={rt.max_size})"
            )
        size_packs = nbytes // _PACK_BYTES
        num_tokens = 1
        row_packs = size_packs
        is_padding_ptr = 0
        if partial.ndim == 2 and (partial.shape[1] * 2) % _PACK_BYTES == 0:
            num_tokens = int(partial.shape[0])
            row_packs = (int(partial.shape[1]) * 2) // _PACK_BYTES
            is_padding_ptr = self._resolve_valid_rows_padding_ptr(num_tokens, is_padding)
        packs_per_block = 2 * 512
        required = max(1, (size_packs + packs_per_block - 1) // packs_per_block)
        grid_x = min(1 << (required - 1).bit_length(), int(rt._blocks))
        stage_c, _ = rt._counter_addresses(grid_x)

        with rt._lock:
            rt._require_no_split()
            rt.check_health()
            with torch.cuda.device(rt.device):
                capturing = torch.cuda.is_current_stream_capturing()
                src = partial
                if src.data_ptr() % _PACK_BYTES != 0:
                    src = rt._aligned_scratch(0, partial)
                    src.copy_(partial)
                if not self._announced_split_ar:
                    self._announced_split_ar = True
                    logger.info(
                        "ROCENANTE_SPLIT_AR_BF16_ROUTE rank=%d first_bytes=%d grid_x=%d valid_rows=%s",
                        rt.rank,
                        nbytes,
                        grid_x,
                        bool(is_padding_ptr),
                    )
                rt._order_stream(capturing)
                stream_ptr = torch.cuda.current_stream(rt.device).cuda_stream
                rc = self._lib.roce_launch_ar_bf16_start_vr(
                    grid_x,
                    ctypes.c_void_p(stream_ptr),
                    src.data_ptr(),
                    size_packs,
                    rt._send_base,
                    rt._ctrl_base,
                    rt._slot_bytes,
                    rt._epoch_address,
                    stage_c,
                    rt._poison_address,
                    num_tokens,
                    row_packs,
                    is_padding_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"roce_launch_ar_bf16_start_vr failed rc={rc}")
                rt._split_owner = self
                self._split_in_flight = "ar_bf16"
                self._split_stream_ptr = stream_ptr
                self._split_grid_x = grid_x
                self._split_size_packs = size_packs
                self._split_num_tokens = num_tokens
                self._split_row_packs = row_packs
                self._split_is_padding_ptr = is_padding_ptr

    def ar_bf16_finish(self, out: torch.Tensor) -> None:
        """Complete a prior `ar_bf16_start` on the same stream and advance epoch."""
        rt = self._rt
        if self._roce_comm.disabled or rt._closed or rt._proxy is None:
            raise RuntimeError("RoCEnante runtime is closed")
        if out.device != rt.device or out.dtype != torch.bfloat16 or not out.is_contiguous():
            raise ValueError(
                f"ar_bf16_finish requires contiguous bfloat16 out, got {out.dtype}"
            )
        nbytes = out.numel() * out.element_size()
        size_packs = nbytes // _PACK_BYTES

        with rt._lock:
            if self._split_in_flight != "ar_bf16":
                raise RuntimeError(
                    f"ar_bf16_finish expected 'ar_bf16' in flight, got {self._split_in_flight!r}"
                )
            if nbytes != self._split_size_packs * _PACK_BYTES:
                raise ValueError(
                    f"ar_bf16_finish size mismatch: {size_packs} != {self._split_size_packs}"
                )
            grid_x = self._split_grid_x
            expected_stream = self._split_stream_ptr
            num_tokens = self._split_num_tokens
            row_packs = self._split_row_packs
            is_padding_ptr = self._split_is_padding_ptr
            _, tail_c = rt._counter_addresses(grid_x)
            with self._finish_split():
                with torch.cuda.device(rt.device):
                    capturing = torch.cuda.is_current_stream_capturing()
                    stream_ptr = torch.cuda.current_stream(rt.device).cuda_stream
                    if stream_ptr != expected_stream:
                        raise RuntimeError(
                            "ar_bf16_finish must run on the same CUDA stream as ar_bf16_start"
                        )
                    dst = (
                        out
                        if out.data_ptr() % _PACK_BYTES == 0
                        else rt._aligned_scratch(1, out)
                    )
                    rc = self._lib.roce_launch_ar_bf16_finish_vr(
                        rt.world_size,
                        rt.rail_count,
                        grid_x,
                        ctypes.c_void_p(stream_ptr),
                        dst.data_ptr(),
                        size_packs,
                        rt.rank,
                        rt._recv_base,
                        rt._flag_base,
                        rt._send_base,
                        rt._ctrl_base,
                        rt._slot_bytes,
                        rt._layout.flag_stride,
                        rt._epoch_address,
                        tail_c,
                        rt._poison_address,
                        rt.spin_limit,
                        num_tokens,
                        row_packs,
                        is_padding_ptr,
                    )
                    if rc != 0:
                        raise RuntimeError(f"roce_launch_ar_bf16_finish_vr failed rc={rc}")
                    if dst is not out:
                        out.copy_(dst)
                    rt._mark_stream(capturing)
        if not capturing:
            rt.check_health()

    def wide_residual_start(
        self,
        partial: torch.Tensor,
        *,
        is_padding: torch.Tensor | None = None,
    ) -> None:
        """Stage `[M, 5632]` BF16 mixer update and ring the proxy doorbell without
        waiting for peers (must be paired with `wide_residual_finish`)."""
        rt = self._rt
        if self._roce_comm.disabled or rt._closed or rt._proxy is None:
            raise RuntimeError("RoCEnante runtime is closed")
        if (
            partial.dtype != torch.bfloat16
            or partial.ndim != 2
            or partial.shape[1] != self.hidden_size
            or not partial.is_contiguous()
        ):
            raise ValueError(
                f"wide_residual_start requires contiguous [M, {self.hidden_size}] bf16, "
                f"got {partial.dtype} {tuple(partial.shape)}"
            )
        num_tokens = partial.shape[0]
        if num_tokens <= 0 or num_tokens > self.capacity:
            raise ValueError(f"num_tokens={num_tokens} outside [1, {self.capacity}]")
        grid_x = pick_grid_x(num_tokens, rt._blocks)
        stage_c, _ = rt._counter_addresses(grid_x)
        is_padding_ptr = self._resolve_valid_rows_padding_ptr(num_tokens, is_padding)

        with rt._lock:
            rt._require_no_split()
            rt.check_health()
            with torch.cuda.device(rt.device):
                capturing = torch.cuda.is_current_stream_capturing()
                src = partial
                if src.data_ptr() % _PACK_BYTES != 0:
                    src = rt._aligned_scratch(0, partial)
                    src.copy_(partial)
                if not self._announced_split_wr:
                    self._announced_split_wr = True
                    logger.info(
                        "ROCENANTE_SPLIT_WIDE_RESIDUAL_ROUTE rank=%d first_M=%d grid_x=%d "
                        "max_tokens=%d valid_rows=%s",
                        rt.rank,
                        num_tokens,
                        grid_x,
                        self.capacity,
                        bool(is_padding_ptr),
                    )
                rt._order_stream(capturing)
                stream_ptr = torch.cuda.current_stream(rt.device).cuda_stream
                rc = self._lib.roce_launch_fused_wide_residual_start_vr(
                    grid_x,
                    ctypes.c_void_p(stream_ptr),
                    src.data_ptr(),
                    num_tokens,
                    rt._send_base,
                    rt._ctrl_base,
                    rt._slot_bytes,
                    rt._epoch_address,
                    stage_c,
                    rt._poison_address,
                    is_padding_ptr,
                )
                if rc != 0:
                    raise RuntimeError(
                        f"roce_launch_fused_wide_residual_start_vr failed rc={rc}"
                    )
                rt._split_owner = self
                self._split_in_flight = "wide_residual"
                self._split_stream_ptr = stream_ptr
                self._split_grid_x = grid_x
                self._split_num_tokens = num_tokens
                self._split_is_padding_ptr = is_padding_ptr

    def wide_residual_finish(
        self,
        *,
        streams: torch.Tensor,
        write_logit: torch.Tensor,
        retention_logit: torch.Tensor,
        max_forget: float,
        read_logit1: torch.Tensor,
        gamma1: torch.Tensor,
        eps1: float,
        flags: int,
        outputs: tuple[
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
        ],
    ) -> None:
        """Complete a prior `wide_residual_start`: wait, reduce, write/read/RMSNorm, advance epoch."""
        rt = self._rt
        if self._roce_comm.disabled or rt._closed or rt._proxy is None:
            raise RuntimeError("RoCEnante runtime is closed")
        num_tokens = streams.shape[0]
        if not self.supports_flags_gather(flags):
            raise ValueError(
                f"Split wide-residual finish does not support flags=0x{flags:x}"
            )
        if streams.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"Unsupported streams.dtype={streams.dtype}")
        streams_is_bf16 = int(streams.dtype == torch.bfloat16)
        new_streams, out1, q1, scale1 = outputs

        with rt._lock:
            if self._split_in_flight != "wide_residual":
                raise RuntimeError(
                    f"wide_residual_finish expected 'wide_residual' in flight, "
                    f"got {self._split_in_flight!r}"
                )
            if num_tokens != self._split_num_tokens:
                raise ValueError(
                    f"wide_residual_finish num_tokens={num_tokens} != {self._split_num_tokens}"
                )
            grid_x = self._split_grid_x
            expected_stream = self._split_stream_ptr
            is_padding_ptr = self._split_is_padding_ptr
            _, tail_c = rt._counter_addresses(grid_x)
            with self._finish_split():
                with torch.cuda.device(rt.device):
                    capturing = torch.cuda.is_current_stream_capturing()
                    stream_ptr = torch.cuda.current_stream(rt.device).cuda_stream
                    if stream_ptr != expected_stream:
                        raise RuntimeError(
                            "wide_residual_finish must run on the same CUDA stream as start"
                        )
                    rc = self._lib.roce_launch_fused_wide_residual_finish_vr(
                        rt.world_size,
                        rt.rail_count,
                        streams_is_bf16,
                        flags,
                        grid_x,
                        ctypes.c_void_p(stream_ptr),
                        num_tokens,
                        rt.rank,
                        rt._recv_base,
                        rt._flag_base,
                        rt._send_base,
                        rt._ctrl_base,
                        rt._slot_bytes,
                        rt._layout.flag_stride,
                        rt._epoch_address,
                        tail_c,
                        rt._poison_address,
                        rt.spin_limit,
                        streams.data_ptr(),
                        write_logit.data_ptr(),
                        retention_logit.data_ptr(),
                        float(max_forget),
                        read_logit1.data_ptr(),
                        gamma1.data_ptr(),
                        float(eps1),
                        new_streams.data_ptr(),
                        0 if out1 is None else out1.data_ptr(),
                        0 if q1 is None else q1.data_ptr(),
                        0 if scale1 is None else scale1.data_ptr(),
                        is_padding_ptr,
                    )
                    if rc != 0:
                        raise RuntimeError(
                            f"roce_launch_fused_wide_residual_finish_vr failed rc={rc}"
                        )
                    rt._mark_stream(capturing)
        if not capturing:
            rt.check_health()

    def ag_packed3_start(
        self,
        down_slice: torch.Tensor,
        gate_slice: torch.Tensor,
        wqb_slice: torch.Tensor | None = None,
        *,
        is_padding: torch.Tensor | None = None,
    ) -> None:
        """Stage packed `[down_slice | gate_slice | optional wqb_slice]` into
        RoCE send[slot] and ring the proxy doorbell without waiting for peers
        (must be paired with `ag_packed3_finish`)."""
        rt = self._rt
        if self._roce_comm.disabled or rt._closed or rt._proxy is None:
            raise RuntimeError("RoCEnante runtime is closed")
        if (
            down_slice.dtype != torch.bfloat16
            or gate_slice.dtype != torch.float32
            or down_slice.ndim != 2
            or gate_slice.ndim != 2
            or not down_slice.is_contiguous()
            or not gate_slice.is_contiguous()
        ):
            raise ValueError(
                f"ag_packed3_start requires contiguous 2D bf16 down_slice and fp32 gate_slice"
            )
        num_tokens = down_slice.shape[0]
        if num_tokens <= 0 or gate_slice.shape[0] != num_tokens:
            raise ValueError(
                f"ag_packed3_start token mismatch: down={tuple(down_slice.shape)}, "
                f"gate={tuple(gate_slice.shape)}"
            )
        down_row_bytes = down_slice.shape[1] * 2
        gate_row_bytes = gate_slice.shape[1] * 4
        if down_row_bytes % _PACK_BYTES != 0 or gate_row_bytes % _PACK_BYTES != 0:
            raise ValueError(
                f"ag_packed3_start requires 16B-aligned row bytes, got "
                f"down={down_row_bytes}, gate={gate_row_bytes}"
            )
        down_packs = down_row_bytes // _PACK_BYTES
        gate_packs = gate_row_bytes // _PACK_BYTES
        wqb_packs = 0
        if wqb_slice is not None:
            if (
                wqb_slice.dtype != torch.bfloat16
                or wqb_slice.ndim != 2
                or wqb_slice.shape[0] != num_tokens
                or not wqb_slice.is_contiguous()
            ):
                raise ValueError(
                    f"ag_packed3_start invalid wqb_slice: {wqb_slice.dtype} {tuple(wqb_slice.shape)}"
                )
            wqb_row_bytes = wqb_slice.shape[1] * 2
            if wqb_row_bytes <= 0 or wqb_row_bytes % _PACK_BYTES != 0:
                raise ValueError(
                    f"ag_packed3_start requires 16B-aligned wqb row bytes, got {wqb_row_bytes}"
                )
            wqb_packs = wqb_row_bytes // _PACK_BYTES
        total_bytes = num_tokens * (down_packs + gate_packs + wqb_packs) * _PACK_BYTES
        if total_bytes <= 0 or total_bytes > rt.max_size:
            raise ValueError(
                f"ag_packed3_start payload {total_bytes}B outside (0, {rt.max_size}]"
            )
        is_padding_ptr = self._resolve_valid_rows_padding_ptr(num_tokens, is_padding)

        with rt._lock:
            rt._require_no_split()
            rt.check_health()
            with torch.cuda.device(rt.device):
                capturing = torch.cuda.is_current_stream_capturing()
                if (
                    down_slice.data_ptr() % _PACK_BYTES != 0
                    or gate_slice.data_ptr() % _PACK_BYTES != 0
                    or (wqb_slice is not None and wqb_slice.data_ptr() % _PACK_BYTES != 0)
                ):
                    raise ValueError("ag_packed3_start requires 16B-aligned tensor pointers")
                if not self._announced_split_ag:
                    self._announced_split_ag = True
                    logger.info(
                        "ROCENANTE_SPLIT_AG_PACKED3_ROUTE rank=%d first_M=%d "
                        "packs=(%d,%d,%d) bytes=%d valid_rows=%s",
                        rt.rank,
                        num_tokens,
                        down_packs,
                        gate_packs,
                        wqb_packs,
                        total_bytes,
                        bool(is_padding_ptr),
                    )
                rt._order_stream(capturing)
                stream_ptr = torch.cuda.current_stream(rt.device).cuda_stream
                rc = self._lib.roce_launch_ag_packed3_start_vr(
                    ctypes.c_void_p(stream_ptr),
                    down_slice.data_ptr(),
                    gate_slice.data_ptr(),
                    0 if wqb_slice is None else wqb_slice.data_ptr(),
                    num_tokens,
                    down_packs,
                    gate_packs,
                    wqb_packs,
                    rt._send_base,
                    rt._ctrl_base,
                    rt._slot_bytes,
                    rt._epoch_address,
                    rt._poison_address,
                    is_padding_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"roce_launch_ag_packed3_start_vr failed rc={rc}")
                rt._split_owner = self
                self._split_in_flight = "ag_packed3"
                self._split_stream_ptr = stream_ptr
                self._split_num_tokens = num_tokens
                self._split_ag_packs = (down_packs, gate_packs, wqb_packs)
                self._split_is_padding_ptr = is_padding_ptr

    def ag_packed3_finish(
        self,
        down_out: torch.Tensor,
        gate_out: torch.Tensor,
        wqb_out: torch.Tensor | None = None,
    ) -> None:
        """Complete a prior `ag_packed3_start`: wait, scatter peer slices, advance epoch."""
        rt = self._rt
        if self._roce_comm.disabled or rt._closed or rt._proxy is None:
            raise RuntimeError("RoCEnante runtime is closed")
        with rt._lock:
            if self._split_in_flight != "ag_packed3":
                raise RuntimeError(
                    f"ag_packed3_finish expected 'ag_packed3' in flight, "
                    f"got {self._split_in_flight!r}"
                )
            num_tokens = self._split_num_tokens
            down_packs, gate_packs, wqb_packs = self._split_ag_packs
            expected_stream = self._split_stream_ptr
            is_padding_ptr = self._split_is_padding_ptr
            with self._finish_split():
                expected_down_cols = rt.world_size * (down_packs * _PACK_BYTES // 2)
                expected_gate_cols = rt.world_size * (gate_packs * _PACK_BYTES // 4)
                if (
                    down_out.device != rt.device
                    or gate_out.device != rt.device
                    or down_out.dtype != torch.bfloat16
                    or gate_out.dtype != torch.float32
                    or not down_out.is_contiguous()
                    or not gate_out.is_contiguous()
                    or tuple(down_out.shape) != (num_tokens, expected_down_cols)
                    or tuple(gate_out.shape) != (num_tokens, expected_gate_cols)
                    or down_out.data_ptr() % _PACK_BYTES != 0
                    or gate_out.data_ptr() % _PACK_BYTES != 0
                ):
                    raise ValueError(
                        f"ag_packed3_finish invalid down_out={tuple(down_out.shape)} or "
                        f"gate_out={tuple(gate_out.shape)}"
                    )
                if wqb_packs > 0:
                    expected_wqb_cols = rt.world_size * (wqb_packs * _PACK_BYTES // 2)
                    if (
                        wqb_out is None
                        or wqb_out.device != rt.device
                        or wqb_out.dtype != torch.bfloat16
                        or not wqb_out.is_contiguous()
                        or tuple(wqb_out.shape) != (num_tokens, expected_wqb_cols)
                        or wqb_out.data_ptr() % _PACK_BYTES != 0
                    ):
                        raise ValueError(
                            f"ag_packed3_finish invalid wqb_out for wqb_packs={wqb_packs}"
                        )
                elif wqb_out is not None:
                    raise ValueError("ag_packed3_finish got unexpected wqb_out when wqb_packs==0")
                with torch.cuda.device(rt.device):
                    capturing = torch.cuda.is_current_stream_capturing()
                    stream_ptr = torch.cuda.current_stream(rt.device).cuda_stream
                    if stream_ptr != expected_stream:
                        raise RuntimeError(
                            "ag_packed3_finish must run on the same CUDA stream as start"
                        )
                    rc = self._lib.roce_launch_ag_packed3_finish_vr(
                        rt.world_size,
                        rt.rail_count,
                        ctypes.c_void_p(stream_ptr),
                        down_out.data_ptr(),
                        gate_out.data_ptr(),
                        0 if wqb_out is None else wqb_out.data_ptr(),
                        num_tokens,
                        down_packs,
                        gate_packs,
                        wqb_packs,
                        rt.rank,
                        rt._recv_base,
                        rt._flag_base,
                        rt._send_base,
                        rt._ctrl_base,
                        rt._slot_bytes,
                        rt._layout.flag_stride,
                        rt._epoch_address,
                        rt._poison_address,
                        rt.spin_limit,
                        is_padding_ptr,
                    )
                    if rc != 0:
                        raise RuntimeError(
                            f"roce_launch_ag_packed3_finish_vr failed rc={rc}"
                        )
                    rt._mark_stream(capturing)
        if not capturing:
            rt.check_health()

    def ag_bf16_start(
        self,
        slice_tensor: torch.Tensor,
        *,
        is_padding: torch.Tensor | None = None,
    ) -> None:
        """Stage a single contiguous 2D BF16 slice `[M, D/TP]` into RoCE
        send[slot] and ring the proxy doorbell without waiting for peers
        (must be paired with `ag_bf16_finish`).

        Reuses `roce_launch_ag_packed3_start_vr` with `gate_packs=0, wqb_packs=0`
        so there is zero extra kernel footprint and full valid-rows (`V1`)
        compatibility."""
        rt = self._rt
        if self._roce_comm.disabled or rt._closed or rt._proxy is None:
            raise RuntimeError("RoCEnante runtime is closed")
        if (
            slice_tensor.dtype != torch.bfloat16
            or slice_tensor.ndim != 2
            or not slice_tensor.is_contiguous()
        ):
            raise ValueError(
                f"ag_bf16_start requires contiguous 2D bf16 tensor, "
                f"got {slice_tensor.dtype} {tuple(slice_tensor.shape)}"
            )
        num_tokens = slice_tensor.shape[0]
        if num_tokens <= 0:
            raise ValueError(f"ag_bf16_start requires M > 0, got {num_tokens}")
        row_bytes = slice_tensor.shape[1] * 2
        if row_bytes <= 0 or row_bytes % _PACK_BYTES != 0:
            raise ValueError(
                f"ag_bf16_start requires positive 16B-aligned row bytes, got {row_bytes}"
            )
        packs = row_bytes // _PACK_BYTES
        total_bytes = num_tokens * row_bytes
        if total_bytes > rt.max_size:
            raise ValueError(
                f"ag_bf16_start payload {total_bytes}B exceeds max_size={rt.max_size}"
            )
        is_padding_ptr = self._resolve_valid_rows_padding_ptr(num_tokens, is_padding)

        with rt._lock:
            rt._require_no_split()
            rt.check_health()
            with torch.cuda.device(rt.device):
                capturing = torch.cuda.is_current_stream_capturing()
                if slice_tensor.data_ptr() % _PACK_BYTES != 0:
                    raise ValueError(
                        "ag_bf16_start requires 16B-aligned tensor pointer"
                    )
                if not self._announced_split_ag_bf16:
                    self._announced_split_ag_bf16 = True
                    logger.info(
                        "ROCENANTE_SPLIT_AG_BF16_ROUTE rank=%d first_M=%d "
                        "packs=%d bytes=%d valid_rows=%s",
                        rt.rank,
                        num_tokens,
                        packs,
                        total_bytes,
                        bool(is_padding_ptr),
                    )
                rt._order_stream(capturing)
                stream_ptr = torch.cuda.current_stream(rt.device).cuda_stream
                rc = self._lib.roce_launch_ag_packed3_start_vr(
                    ctypes.c_void_p(stream_ptr),
                    slice_tensor.data_ptr(),
                    0,
                    0,
                    num_tokens,
                    packs,
                    0,
                    0,
                    rt._send_base,
                    rt._ctrl_base,
                    rt._slot_bytes,
                    rt._epoch_address,
                    rt._poison_address,
                    is_padding_ptr,
                )
                if rc != 0:
                    raise RuntimeError(
                        f"roce_launch_ag_packed3_start_vr (ag_bf16) failed rc={rc}"
                    )
                rt._split_owner = self
                self._split_in_flight = "ag_bf16"
                self._split_stream_ptr = stream_ptr
                self._split_num_tokens = num_tokens
                self._split_ag_packs = (packs, 0, 0)
                self._split_is_padding_ptr = is_padding_ptr

    def ag_bf16_finish(self, out: torch.Tensor) -> None:
        """Complete a prior `ag_bf16_start`: wait, scatter peer slices, advance epoch."""
        rt = self._rt
        if self._roce_comm.disabled or rt._closed or rt._proxy is None:
            raise RuntimeError("RoCEnante runtime is closed")
        with rt._lock:
            if self._split_in_flight != "ag_bf16":
                raise RuntimeError(
                    f"ag_bf16_finish expected 'ag_bf16' in flight, "
                    f"got {self._split_in_flight!r}"
                )
            num_tokens = self._split_num_tokens
            packs, gate_packs, wqb_packs = self._split_ag_packs
            expected_stream = self._split_stream_ptr
            is_padding_ptr = self._split_is_padding_ptr
            with self._finish_split():
                assert gate_packs == 0 and wqb_packs == 0
                expected_cols = rt.world_size * (packs * _PACK_BYTES // 2)
                if (
                    out.device != rt.device
                    or out.dtype != torch.bfloat16
                    or not out.is_contiguous()
                    or tuple(out.shape) != (num_tokens, expected_cols)
                    or out.data_ptr() % _PACK_BYTES != 0
                ):
                    raise ValueError(
                        f"ag_bf16_finish invalid out={out.dtype} {tuple(out.shape)}, "
                        f"expected bf16 ({num_tokens}, {expected_cols})"
                    )
                with torch.cuda.device(rt.device):
                    capturing = torch.cuda.is_current_stream_capturing()
                    stream_ptr = torch.cuda.current_stream(rt.device).cuda_stream
                    if stream_ptr != expected_stream:
                        raise RuntimeError(
                            "ag_bf16_finish must run on the same CUDA stream as start"
                        )
                    rc = self._lib.roce_launch_ag_packed3_finish_vr(
                        rt.world_size,
                        rt.rail_count,
                        ctypes.c_void_p(stream_ptr),
                        out.data_ptr(),
                        0,
                        0,
                        num_tokens,
                        packs,
                        0,
                        0,
                        rt.rank,
                        rt._recv_base,
                        rt._flag_base,
                        rt._send_base,
                        rt._ctrl_base,
                        rt._slot_bytes,
                        rt._layout.flag_stride,
                        rt._epoch_address,
                        rt._poison_address,
                        rt.spin_limit,
                        is_padding_ptr,
                    )
                    if rc != 0:
                        raise RuntimeError(
                            f"roce_launch_ag_packed3_finish_vr (ag_bf16) failed rc={rc}"
                        )
                    rt._mark_stream(capturing)
        if not capturing:
            rt.check_health()

    def wide_twoshot_p1_start(
        self,
        partial: torch.Tensor,
        *,
        flags: int,
        update_is_fp32: bool = False,
        is_padding: torch.Tensor | None = None,
    ) -> None:
        """Publish two-shot Phase 1 (peer 7/8 scatter + seq1 doorbell) without
        reading own 1/TP columns ``[rank * slice, (rank + 1) * slice)``.

        Passes ``min_twoshot_bytes=0`` so K1 unconditionally executes two-shot
        scatter (skipping ``p == rank``) even when dynamic ``valid_rows`` shrinks
        below ``DEFAULT_WIDE_TWO_SHOT_MIN_BYTES``. Must be paired with
        ``wide_twoshot_p2p3_finish`` on the same CUDA stream.
        """
        rt = self._rt
        if self._roce_comm.disabled or rt._closed or rt._proxy is None:
            raise RuntimeError("RoCEnante runtime is closed")
        if rt.world_size not in _SUPPORTED_TWOSHOT_WORLD_SIZES:
            raise ValueError(
                f"wide_twoshot_p1_start requires world_size in "
                f"{sorted(_SUPPORTED_TWOSHOT_WORLD_SIZES)}, got {rt.world_size}"
            )
        expected_dtype = torch.float32 if update_is_fp32 else torch.bfloat16
        if (
            partial.dtype != expected_dtype
            or partial.ndim != 2
            or partial.shape[1] != self.hidden_size
            or not partial.is_contiguous()
        ):
            raise ValueError(
                f"wide_twoshot_p1_start requires contiguous [M, {self.hidden_size}] "
                f"{expected_dtype}, got {partial.dtype} {tuple(partial.shape)}"
            )
        if partial.data_ptr() % _PACK_BYTES != 0:
            raise ValueError(
                f"wide_twoshot_p1_start requires 16B-aligned partial, "
                f"got ptr=0x{partial.data_ptr():x}"
            )
        num_tokens = int(partial.shape[0])
        cap = self.capacity_fp32 if update_is_fp32 else self.capacity
        if num_tokens <= 0 or num_tokens > cap:
            raise ValueError(f"num_tokens={num_tokens} outside [1, {cap}]")
        elem_bytes = 4 if update_is_fp32 else 2
        if num_tokens * self.hidden_size * elem_bytes > rt._slot_bytes:
            raise ValueError(
                f"wide_twoshot_p1_start scatter payload "
                f"{num_tokens * self.hidden_size * elem_bytes}B exceeds "
                f"slot_bytes={rt._slot_bytes}"
            )
        flags_ok = (
            self.supports_flags_fp32(flags)
            if update_is_fp32
            else self.supports_flags(flags)
        )
        if not flags_ok:
            raise ValueError(
                f"wide_twoshot_p1_start does not support flags=0x{flags:x} "
                f"(update_is_fp32={update_is_fp32})"
            )

        ts_lib = self.prepare_twoshot()
        grid_p1 = pick_twoshot_p1_grid_x(num_tokens, rt._blocks)
        stage_c_p1, _ = rt._counter_addresses(grid_p1)
        is_padding_ptr = self._resolve_valid_rows_padding_ptr(num_tokens, is_padding)

        with rt._lock:
            rt._require_no_split()
            rt.check_health()
            with torch.cuda.device(rt.device):
                capturing = torch.cuda.is_current_stream_capturing()
                if not self._announced_split_twoshot:
                    self._announced_split_twoshot = True
                    logger.info(
                        "ROCENANTE_SPLIT_WIDE_TWOSHOT_P1_ROUTE rank=%d first_M=%d "
                        "update=%s flags=0x%x grid_p1=%d valid_rows=%s",
                        rt.rank,
                        num_tokens,
                        "float32" if update_is_fp32 else "bfloat16",
                        flags,
                        grid_p1,
                        bool(is_padding_ptr),
                    )
                rt._order_stream(capturing)
                stream_ptr = torch.cuda.current_stream(rt.device).cuda_stream
                rc = ts_lib.roce_launch_fused_wide_residual_twoshot_p1_vr(
                    rt.world_size,
                    rt.rail_count,
                    int(update_is_fp32),
                    0,
                    flags,
                    grid_p1,
                    ctypes.c_void_p(stream_ptr),
                    partial.data_ptr(),
                    num_tokens,
                    rt.rank,
                    rt._send_base,
                    rt._ctrl_base,
                    rt._slot_bytes,
                    rt._epoch_address,
                    stage_c_p1,
                    rt._poison_address,
                    0,
                    0,
                    is_padding_ptr,
                    0,
                )
                if rc != 0:
                    raise RuntimeError(
                        f"roce_launch_fused_wide_residual_twoshot_p1_vr(split) "
                        f"failed with rc={rc} (world={rt.world_size}, "
                        f"rails={rt.rail_count}, flags=0x{flags:x})"
                    )
                rt._split_owner = self
                self._split_in_flight = "wide_twoshot_p1"
                self._split_stream_ptr = stream_ptr
                self._split_grid_p1 = grid_p1
                self._split_num_tokens = num_tokens
                self._split_is_padding_ptr = is_padding_ptr
                self._split_update_fp32 = bool(update_is_fp32)
                self._split_flags = int(flags)

    def wide_twoshot_p2p3_finish(
        self,
        *,
        partial: torch.Tensor,
        streams: torch.Tensor,
        extra_update: torch.Tensor | None,
        write_logit: torch.Tensor,
        retention_logit: torch.Tensor,
        max_forget: float,
        read_logit1: torch.Tensor,
        gamma1: torch.Tensor,
        eps1: float,
        read_logit2: torch.Tensor | None,
        gamma2: torch.Tensor | None,
        eps2: float,
        flags: int,
        outputs: tuple[
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
        ],
        update_is_fp32: bool = False,
    ) -> None:
        """Complete a prior ``wide_twoshot_p1_start``: K2 waits for Phase 1,
        reduces own 1/TP slice (computed in flight) in strict rank order, rings
        Phase 2, and K3 finishes wide-residual write+read+RMSNorm and advances
        epoch."""
        rt = self._rt
        if self._roce_comm.disabled or rt._closed or rt._proxy is None:
            raise RuntimeError("RoCEnante runtime is closed")
        num_tokens = int(streams.shape[0])
        if streams.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"Unsupported streams.dtype={streams.dtype}")
        expected_dtype = torch.float32 if update_is_fp32 else torch.bfloat16
        if (
            partial.dtype != expected_dtype
            or partial.ndim != 2
            or partial.shape != (num_tokens, self.hidden_size)
            or not partial.is_contiguous()
        ):
            raise ValueError(
                f"wide_twoshot_p2p3_finish invalid partial: {partial.dtype} "
                f"{tuple(partial.shape)}, expected ({num_tokens}, {self.hidden_size}) "
                f"{expected_dtype}"
            )
        if update_is_fp32:
            if extra_update is not None or not self.supports_flags_fp32(flags):
                raise ValueError(
                    f"FP32 split two-shot does not support extra_update/flags=0x{flags:x}"
                )
        elif not self.supports_flags(flags):
            raise ValueError(
                f"BF16 split two-shot does not support flags=0x{flags:x}"
            )
        streams_is_bf16 = int(streams.dtype == torch.bfloat16)
        new_streams, out1, q1, scale1, out2, q2, scale2 = outputs
        read2 = read_logit2 is not None
        grid_x = pick_grid_x(num_tokens, rt._blocks)

        with rt._lock:
            if self._split_in_flight != "wide_twoshot_p1":
                raise RuntimeError(
                    f"wide_twoshot_p2p3_finish expected 'wide_twoshot_p1' in flight, "
                    f"got {self._split_in_flight!r}"
                )
            if num_tokens != self._split_num_tokens:
                raise ValueError(
                    f"wide_twoshot_p2p3_finish num_tokens={num_tokens} != "
                    f"{self._split_num_tokens}"
                )
            if bool(update_is_fp32) != self._split_update_fp32:
                raise ValueError(
                    f"wide_twoshot_p2p3_finish update_is_fp32={update_is_fp32} != "
                    f"{self._split_update_fp32}"
                )
            if int(flags) != self._split_flags:
                raise ValueError(
                    f"wide_twoshot_p2p3_finish flags=0x{flags:x} != "
                    f"0x{self._split_flags:x}"
                )
            grid_p1 = self._split_grid_p1
            expected_stream = self._split_stream_ptr
            is_padding_ptr = self._split_is_padding_ptr
            stage_c_p1, _ = rt._counter_addresses(grid_p1)
            _, tail_c = rt._counter_addresses(grid_x)
            with self._finish_split():
                with torch.cuda.device(rt.device):
                    capturing = torch.cuda.is_current_stream_capturing()
                    stream_ptr = torch.cuda.current_stream(rt.device).cuda_stream
                    if stream_ptr != expected_stream:
                        raise RuntimeError(
                            "wide_twoshot_p2p3_finish must run on the same CUDA "
                            "stream as wide_twoshot_p1_start"
                        )
                    src = partial
                    if src.data_ptr() % _PACK_BYTES != 0:
                        src = rt._aligned_scratch(0, partial)
                        src.copy_(partial)
                    ext = extra_update
                    if ext is not None and ext.data_ptr() % _PACK_BYTES != 0:
                        ext = rt._aligned_scratch(1, extra_update)
                        ext.copy_(extra_update)
                    ts_lib = self.prepare_twoshot()
                    rc = ts_lib.roce_launch_fused_wide_residual_twoshot_p2p3_vr(
                        rt.world_size,
                        rt.rail_count,
                        streams_is_bf16,
                        int(update_is_fp32),
                        0,
                        flags,
                        grid_p1,
                        grid_x,
                        ctypes.c_void_p(stream_ptr),
                        src.data_ptr(),
                        num_tokens,
                        rt.rank,
                        rt._recv_base,
                        rt._flag_base,
                        rt._send_base,
                        rt._ctrl_base,
                        rt._slot_bytes,
                        rt._layout.flag_stride,
                        rt._epoch_address,
                        stage_c_p1,
                        tail_c,
                        rt._poison_address,
                        rt.spin_limit,
                        self._ready_seq_address,
                        streams.data_ptr(),
                        0 if ext is None else ext.data_ptr(),
                        write_logit.data_ptr(),
                        retention_logit.data_ptr(),
                        float(max_forget),
                        read_logit1.data_ptr(),
                        gamma1.data_ptr(),
                        float(eps1),
                        0 if not read2 else read_logit2.data_ptr(),
                        0 if (not read2 or gamma2 is None) else gamma2.data_ptr(),
                        float(eps2 if read2 else 0.0),
                        new_streams.data_ptr(),
                        0 if out1 is None else out1.data_ptr(),
                        0 if q1 is None else q1.data_ptr(),
                        0 if scale1 is None else scale1.data_ptr(),
                        0 if out2 is None else out2.data_ptr(),
                        0 if q2 is None else q2.data_ptr(),
                        0 if scale2 is None else scale2.data_ptr(),
                        0,
                        0,
                        0,
                        0,
                        is_padding_ptr,
                        0,
                    )
                    if rc != 0:
                        raise RuntimeError(
                            f"roce_launch_fused_wide_residual_twoshot_p2p3_vr(split) "
                            f"failed with rc={rc} (world={rt.world_size}, "
                            f"rails={rt.rail_count}, flags=0x{flags:x})"
                        )
                    rt._mark_stream(capturing)
        if not capturing:
            rt.check_health()
