#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""1-GPU (`--simulate-1gpu`) and 8-rank real-server-path test for:
  1. VLLM_MISTRAL5_UP_PROJ_STRIDED_X=1   (Part 1: zero-copy strided X for up_proj)
  2. VLLM_MISTRAL5_UP_PROJ_FUSED_ADD=1   (Part 2: exact in-kernel add_out for up_proj)
  3. VLLM_MISTRAL5_FFN_OWN_SLICE_OVERLAP=1 (Part 3: row-subset peer-(TP-1)/TP ->
     two-shot P1 publish -> own-1/TP in flight -> P2+P3 finish for all 36 MoE FFNs
     and all 4 Dense FFNs)

Covers ALL M=1..24 across plain and auto (exp4/exp3/plain) packing, ALL 8 flag
combinations {0,1}^3, READ2=0 and READ2=1, CUDA graph capture + dynamic
WIDE_VALID_ROWS shrinking valid_rows inside a captured M=6 graph, and NaN
poisoning of own 1/TP columns before K1.

COLLECTS ALL FAILURES before reporting and exiting non-zero (never stops at
the first mismatch).

Usage:
  1-GPU simulation (no cluster needed):
      python3 tests/test_tp8_ffn_own_slice_overlap.py --simulate-1gpu

  8-rank hardware (run on all eight nodes inside vLLM container):
      RANK=$r WORLD_SIZE=8 MASTER_ADDR=10.0.0.1 MASTER_PORT=29631 \\
          B12X_ROCE_ROTATE_PEERS=1 B12X_ROCE_PROXY_TUNE=1 B12X_ROCE_PROXY_RT=1 \\
          B12X_ROCE_HUGEPAGES=1 \\
          python3 /tests/test_tp8_ffn_own_slice_overlap.py
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import ctypes
import faulthandler
import fcntl
from functools import partial
import gc
import hashlib
import os
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from vllm.config import (
    CompilationConfig,
    CUDAGraphMode,
    DeviceConfig,
    LoadConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import (
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.models.mistral.mistral_large5.nvidia._roce_wide_residual_ops import (
    RoceWideResidual,
    _load_twoshot_library,
    pick_grid_x,
    pick_twoshot_p1_grid_x,
)
from vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual import (
    warmup_fused_allreduce_wide_residual,
)
from vllm.models.mistral.mistral_large5.nvidia.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral_large5.nvidia.model import (
    MistralLarge5DecoderLayer,
)
from vllm.models.mistral.mistral_large5.nvidia.moe import (
    MistralLatentMoE,
)
from vllm.models.mistral.mistral_large5.nvidia import (
    sm121_bf16_gemv as _sm121_gemv_mod,
    sm121_bf16_packed_gemv as _sm121_packed_mod,
)
from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_gemv import (
    sm121_bf16_gemv_into_with_mode,
    sm121_bf16_gemv_with_mode,
    warmup_sm121_bf16_gemv,
)
from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_packed_gemv import (
    clear_packed_cache,
    maybe_pack_bf16_weight,
    pack_bf16_weight,
    sm121_bf16_mma_gemv,
    sm121_bf16_mma_gemv_into,
    sm121_bf16_packed_gemv,
    sm121_bf16_packed_gemv_into,
    warmup_sm121_bf16_packed_gemv,
)
from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
    WideRead,
    WideResidualConnection,
    wide_reads,
)

# Exact Mistral Large 5 Flash dimensions (TP8: K_up=192, K_sh=896, K_dense=2816)
HIDDEN = 5632
LATENT = 1536
MOE_INTER = 1792
ROUTED_MOE_INTER_LOCAL = 896  # TP8 per-rank routed expert intermediate dim (7168/8)
N_SHARED = 4
SHARED_INTER = MOE_INTER * N_SHARED  # 7168 (896 per rank @ TP8)
DENSE_INTER = 22528  # 2816 per rank @ TP8
N_ROUTED_EXPERTS = 512
TOP_K = 10
NUM_STREAMS = 3
CLAMP_SCALE = 7.0
MAX_FORGET = 0.25
RMS_EPS = 1e-6

ALL_MS = tuple(range(1, 25))
ALL_FLAG_COMBOS = (
    (0, 0, 0),
    (1, 0, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 1, 0),
    (1, 0, 1),
    (0, 1, 1),
    (1, 1, 1),
)

_POPCOUNT_LUT = torch.tensor(
    [bin(i).count("1") for i in range(256)], dtype=torch.int64
)


@contextlib.contextmanager
def _env_override(updates: dict[str, str | None]):
    saved = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextlib.contextmanager
def _default_dtype(dtype: torch.dtype):
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


def _diff_bits(a: torch.Tensor, b: torch.Tensor) -> tuple[int, int, int]:
    """Return (diff_bits, total_bits, diff_elems) comparing raw bit patterns."""
    assert a.shape == b.shape and a.dtype == b.dtype, (
        f"shape/dtype mismatch: {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}"
    )
    ab = a.detach().contiguous().view(torch.uint8).cpu()
    bb = b.detach().contiguous().view(torch.uint8).cpu()
    xb = torch.bitwise_xor(ab, bb)
    diff_bits = int(_POPCOUNT_LUT[xb.to(torch.int64)].sum().item())
    total_bits = int(ab.numel()) * 8
    diff_elems = int(xb.view(-1, a.element_size()).any(dim=-1).sum().item())
    return diff_bits, total_bits, diff_elems


def _clone_tree(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.clone()
    if isinstance(obj, tuple):
        return tuple(_clone_tree(x) for x in obj)
    if isinstance(obj, list):
        return [_clone_tree(x) for x in obj]
    return obj


def _make_nan_poison(shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if dtype == torch.float32:
        raw = torch.full(shape, 0x7FC01234, dtype=torch.int32, device=device)
        return raw.view(torch.float32)
    if dtype == torch.bfloat16:
        raw = torch.full(shape, 0x7FC1, dtype=torch.int16, device=device)
        return raw.view(torch.bfloat16)
    raise ValueError(f"Unsupported poison dtype {dtype}")


def _detect_fabric_ip(iface: str) -> str | None:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            res = fcntl.ioctl(
                s.fileno(),
                0x8915,
                struct.pack("256s", iface.encode("utf-8")[:15]),
            )
            return socket.inet_ntoa(res[20:24])
        finally:
            s.close()
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["ip", "-4", "-o", "addr", "show", iface],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return None
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 4:
            return parts[3].split("/")[0]
    return None


def _resolve_dist_env(args: argparse.Namespace) -> tuple[int, int, int, str, int]:
    if args.simulate_1gpu:
        os.environ["RANK"] = "0"
        os.environ["WORLD_SIZE"] = "1"
        os.environ["LOCAL_RANK"] = "0"
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(args.master_port))
        return 0, 1, 0, os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"])

    world_size = int(os.environ.get("WORLD_SIZE", str(args.world_size)))
    master_port = int(os.environ.get("MASTER_PORT", str(args.master_port)))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    fab_ip = _detect_fabric_ip(args.fabric_if)

    if "RANK" in os.environ:
        rank = int(os.environ["RANK"])
    elif world_size == 1:
        rank = 0
    else:
        if fab_ip is None:
            raise RuntimeError(
                f"RANK not set and could not read IPv4 on {args.fabric_if}"
            )
        rank = int(fab_ip.rsplit(".", 1)[-1]) - args.base_octet
        if not (0 <= rank < world_size):
            raise RuntimeError(
                f"Derived rank={rank} from {fab_ip} outside [0, {world_size})"
            )

    if "MASTER_ADDR" in os.environ:
        master_addr = os.environ["MASTER_ADDR"]
    elif args.master_addr:
        master_addr = args.master_addr
    elif world_size == 1:
        master_addr = "127.0.0.1"
    elif fab_ip is not None:
        master_addr = f"{fab_ip.rsplit('.', 1)[0]}.{args.base_octet}"
    else:
        master_addr = "10.0.0.1"

    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(local_rank)
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)
    if fab_ip is not None and world_size > 1:
        os.environ.setdefault("VLLM_HOST_IP", fab_ip)
    return rank, world_size, local_rank, master_addr, master_port


def _parse_ms(spec: str) -> tuple[int, ...]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ".." in part:
            lo_s, hi_s = part.split("..", 1)
            out.extend(range(int(lo_s), int(hi_s) + 1))
        elif "-" in part:
            lo_s, hi_s = part.split("-", 1)
            out.extend(range(int(lo_s), int(hi_s) + 1))
        else:
            out.append(int(part))
    return tuple(dict.fromkeys(out))


# ---------------------------------------------------------------------------
# Section 1A: 1-GPU Kernel Exactness (Plain mode=0..3, MMA, EXP4, EXP3, SplitK)
# ---------------------------------------------------------------------------


def run_1gpu_gemv_kernel_checks(
    device: torch.device,
    failures: list[str],
    ms: tuple[int, ...],
) -> None:
    """Verify strided-X, exact FP32/BF16 add_out, and row-subset (peer + own)
    with NaN poison across plain (modes 0..3), MMA, EXP4, EXP3, EXP3 split-K,
    plus cuBLAS strided torch.mm for M=9..24."""
    assert warmup_sm121_bf16_gemv(), "SM121 BF16 GEMV library unavailable"
    assert warmup_sm121_bf16_packed_gemv(), "SM121 BF16 packed GEMV library unavailable"

    decode_ms = [m for m in ms if 1 <= m <= 8]
    mm_ms = [m for m in ms if m >= 9]

    # (name, N, K, x_full_cols, tp_size, out_fp32, test_ranks)
    shapes = (
        ("up_proj_tp8", HIDDEN, 192, LATENT, 8, True, (0, 3, 7)),
        ("shared_w2_tp8", HIDDEN, 896, 896, 8, True, (0, 4, 7)),
        ("dense_w2_tp8", HIDDEN, 2816, 2816, 8, False, (0, 2, 7)),
        ("up_proj_tp4", HIDDEN, 384, LATENT, 4, True, (0, 3)),
        ("shared_w2_tp4", HIDDEN, 1792, 1792, 4, True, (0, 2)),
    )

    for sname, n, k, x_full_cols, tp_size, out_fp32, test_ranks in shapes:
        slice_cols = n // tp_size
        peer_cols = n - slice_cols
        out_dtype = torch.float32 if out_fp32 else torch.bfloat16
        g = torch.Generator(device="cpu").manual_seed(1000 + k + (1 if out_fp32 else 0))
        w = (torch.randn(n, k, generator=g, dtype=torch.bfloat16) * (k**-0.5)).to(device)

        packed_exp4 = pack_bf16_weight(w, mode="exp4")
        packed_exp3 = pack_bf16_weight(w, mode="exp3")

        # Build backend runners: (tag, full_fn(x_contig)->Tensor, into_fn(x, out, rs, rc, ss, sl, add_out, x_off)->None)
        backends: list[tuple[str, Any, Any]] = []
        for mode in (0, 1, 2, 3):
            backends.append(
                (
                    f"plain_m{mode}",
                    lambda xc, _w=w, _fp32=out_fp32, _m=mode: sm121_bf16_gemv_with_mode(
                        xc, _w, _fp32, _m
                    ),
                    lambda x, out, rs, rc, ss, sl, add, off, _w=w, _fp32=out_fp32, _m=mode: sm121_bf16_gemv_into_with_mode(
                        x,
                        _w,
                        out,
                        _fp32,
                        _m,
                        row_start=rs,
                        row_count=rc,
                        skip_start=ss,
                        skip_len=sl,
                        add_out=add,
                        x_col_offset=off,
                    ),
                )
            )
        backends.append(
            (
                "mma",
                lambda xc, _w=w, _fp32=out_fp32: sm121_bf16_mma_gemv(
                    xc, _w, out_fp32=_fp32
                ),
                lambda x, out, rs, rc, ss, sl, add, off, _w=w, _fp32=out_fp32: sm121_bf16_mma_gemv_into(
                    x,
                    _w,
                    out,
                    out_fp32=_fp32,
                    row_start=rs,
                    row_count=rc,
                    skip_start=ss,
                    skip_len=sl,
                    add_out=add,
                    x_col_offset=off,
                ),
            )
        )
        backends.append(
            (
                "exp4",
                lambda xc, _p=packed_exp4, _fp32=out_fp32: sm121_bf16_packed_gemv(
                    xc, _p, out_fp32=_fp32
                ),
                lambda x, out, rs, rc, ss, sl, add, off, _p=packed_exp4, _fp32=out_fp32: sm121_bf16_packed_gemv_into(
                    x,
                    _p,
                    out,
                    out_fp32=_fp32,
                    row_start=rs,
                    row_count=rc,
                    skip_start=ss,
                    skip_len=sl,
                    add_out=add,
                    x_col_offset=off,
                ),
            )
        )
        backends.append(
            (
                "exp3",
                lambda xc, _p=packed_exp3, _fp32=out_fp32: sm121_bf16_packed_gemv(
                    xc, _p, out_fp32=_fp32, force_splitk=False
                ),
                lambda x, out, rs, rc, ss, sl, add, off, _p=packed_exp3, _fp32=out_fp32: sm121_bf16_packed_gemv_into(
                    x,
                    _p,
                    out,
                    out_fp32=_fp32,
                    row_start=rs,
                    row_count=rc,
                    skip_start=ss,
                    skip_len=sl,
                    add_out=add,
                    x_col_offset=off,
                    force_splitk=False,
                ),
            )
        )
        if packed_exp3.warps_k > 1:
            backends.append(
                (
                    "exp3_splitk",
                    lambda xc, _p=packed_exp3, _fp32=out_fp32: sm121_bf16_packed_gemv(
                        xc, _p, out_fp32=_fp32, force_splitk=True
                    ),
                    lambda x, out, rs, rc, ss, sl, add, off, _p=packed_exp3, _fp32=out_fp32: sm121_bf16_packed_gemv_into(
                        x,
                        _p,
                        out,
                        out_fp32=_fp32,
                        row_start=rs,
                        row_count=rc,
                        skip_start=ss,
                        skip_len=sl,
                        add_out=add,
                        x_col_offset=off,
                        force_splitk=True,
                    ),
                )
            )

        for m in decode_ms:
            gx = torch.Generator(device="cpu").manual_seed(2000 + m * 17 + k)
            x_full = (torch.randn(m, x_full_cols, generator=gx, dtype=torch.bfloat16) * 0.5).to(device)
            # Adversarial base tensor for add_out rounding proof: mix opposite signs,
            # signed zeros, tiny subnormals, and BF16 half-ULP tie-inducing magnitudes.
            base = (torch.randn(m, n, generator=gx, dtype=out_dtype) * 0.5).to(device)
            if n >= 64:
                base[:, 0:8] = -0.0
                base[:, 8:16] = 0.0
                base[:, 16:32] = torch.tensor(1.0, dtype=out_dtype, device=device)
                base[:, 32:48] = torch.tensor(1e-6 if out_fp32 else 1e-4, dtype=out_dtype, device=device)

            for r in test_ranks:
                col_off = (r * k) if x_full_cols > k else 0
                x_slice_view = x_full[:, col_off : col_off + k]
                x_contig = x_slice_view.contiguous()
                own_start = r * slice_cols
                own_end = own_start + slice_cols

                for btag, full_fn, into_fn in backends:
                    label = f"1A[{sname} {btag} M={m} r={r}]"
                    try:
                        ref_full = full_fn(x_contig)
                        ref_add = base.clone().add_(ref_full)

                        # 1) Strided X via full-width + x_col_offset
                        y_strided_off = torch.empty((m, n), dtype=out_dtype, device=device)
                        into_fn(x_full, y_strided_off, 0, n, n, 0, False, col_off)
                        db, _, de = _diff_bits(y_strided_off, ref_full)
                        if db != 0:
                            failures.append(
                                f"{label} strided(x_col_offset): diff_bits={db} diff_elems={de}"
                            )

                        # 2) Strided X via pre-sliced 2D view (x_col_offset=0)
                        y_strided_view = torch.empty((m, n), dtype=out_dtype, device=device)
                        into_fn(x_slice_view, y_strided_view, 0, n, n, 0, False, 0)
                        db, _, de = _diff_bits(y_strided_view, ref_full)
                        if db != 0:
                            failures.append(
                                f"{label} strided(view): diff_bits={db} diff_elems={de}"
                            )

                        # 3) Fused add_out=True (exact FP32 or two-step BF16 RN rounding)
                        y_add = base.clone()
                        into_fn(x_full, y_add, 0, n, n, 0, True, col_off)
                        db, _, de = _diff_bits(y_add, ref_add)
                        if db != 0:
                            failures.append(
                                f"{label} fused_add(fp32={out_fp32}): diff_bits={db} diff_elems={de}"
                            )

                        # 4) Row-subset (peer then own) with NaN poison on own 1/TP
                        y_sub = _make_nan_poison((m, n), out_dtype, device)
                        into_fn(x_full, y_sub, 0, peer_cols, own_start, slice_cols, False, col_off)
                        # Verify own slice STILL 100% NaN untouched
                        own_after_peer = y_sub[:, own_start:own_end]
                        if not torch.isnan(own_after_peer).all().item():
                            failures.append(
                                f"{label} peer_pass overwrote own slice [{own_start}:{own_end}]"
                            )
                        # Verify peer slices match ref_full bit-for-bit
                        if own_start > 0:
                            db_l, _, _ = _diff_bits(y_sub[:, :own_start], ref_full[:, :own_start])
                            if db_l != 0:
                                failures.append(f"{label} peer_left diff_bits={db_l}")
                        if own_end < n:
                            db_r, _, _ = _diff_bits(y_sub[:, own_end:], ref_full[:, own_end:])
                            if db_r != 0:
                                failures.append(f"{label} peer_right diff_bits={db_r}")
                        # Run own 1/TP pass
                        into_fn(x_full, y_sub, own_start, slice_cols, n, 0, False, col_off)
                        db, _, de = _diff_bits(y_sub, ref_full)
                        if db != 0:
                            failures.append(
                                f"{label} subset_full: diff_bits={db} diff_elems={de}"
                            )

                        # 5) Row-subset + fused add_out=True combined
                        y_sub_add = base.clone()
                        into_fn(x_full, y_sub_add, 0, peer_cols, own_start, slice_cols, True, col_off)
                        db_own_untouched, _, _ = _diff_bits(
                            y_sub_add[:, own_start:own_end], base[:, own_start:own_end]
                        )
                        if db_own_untouched != 0:
                            failures.append(
                                f"{label} subset_add peer touched own slice ({db_own_untouched} bits)"
                            )
                        into_fn(x_full, y_sub_add, own_start, slice_cols, n, 0, True, col_off)
                        db, _, de = _diff_bits(y_sub_add, ref_add)
                        if db != 0:
                            failures.append(
                                f"{label} subset_add_full: diff_bits={db} diff_elems={de}"
                            )
                    except Exception as exc:
                        failures.append(f"{label} EXC: {exc}")

        # Check M=9..24 strided torch.mm exactness for up_proj_tp8
        if sname == "up_proj_tp8":
            for m in mm_ms:
                gx = torch.Generator(device="cpu").manual_seed(3000 + m)
                x_full = (torch.randn(m, LATENT, generator=gx, dtype=torch.bfloat16) * 0.5).to(device)
                for r in range(8):
                    st = r * k
                    x_view = x_full[:, st : st + k]
                    y_ref = torch.mm(x_view.contiguous(), w.T, out_dtype=torch.float32)
                    y_str = torch.mm(x_view, w.T, out_dtype=torch.float32)
                    db, _, de = _diff_bits(y_str, y_ref)
                    if db != 0:
                        failures.append(
                            f"1A[up_proj_mm M={m} r={r}] strided torch.mm diff_bits={db} diff_elems={de}"
                        )

        del packed_exp4, packed_exp3, w
        clear_packed_cache()

    print(
        f"  Section 1A (SM121 GEMV kernels M={ms[0]}..{ms[-1]}): "
        f"{'PASS' if not failures else f'{len(failures)} failure(s)'}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Section 1B: Simulated 8-Rank & 4-Rank Split Two-Shot K1(min_bytes=0) ->
#             Own 1/TP -> K2+K3 with NaN Poison & Dynamic valid_rows
# ---------------------------------------------------------------------------


def run_1gpu_split_twoshot_kernel_checks(
    device: torch.device,
    failures: list[str],
    ms: tuple[int, ...],
) -> None:
    """Verify K1(p1_vr, min_twoshot_bytes=0) never reads NaN-poisoned own 1/TP
    columns even when dynamic valid_rows shrinks below 45 KiB, and K1 -> write
    own 1/TP -> K2+K3(p2p3_vr, min_twoshot_bytes=0) is 0-bit identical to
    unsplit two-shot."""
    ts_lib = _load_twoshot_library()
    decode_ms = [m for m in ms if 1 <= m <= 8]
    slot_bytes = 2 * 1024 * 1024
    flag_stride = 64

    write_logit = torch.tensor([0.2, -0.3, 0.5], dtype=torch.float32, device=device)
    retention_logit = torch.tensor([-0.4, 0.1, 0.6], dtype=torch.float32, device=device)
    read_logit1 = torch.tensor([0.3, -0.2, 0.1], dtype=torch.float32, device=device)
    read_logit2 = torch.tensor([-0.1, 0.4, -0.5], dtype=torch.float32, device=device)
    g_w = torch.Generator(device="cpu").manual_seed(4242)
    gamma1 = (torch.randn(HIDDEN, generator=g_w, dtype=torch.bfloat16) * 0.5 + 1.0).to(device)
    gamma2 = (torch.randn(HIDDEN, generator=g_w, dtype=torch.bfloat16) * 0.5 + 1.0).to(device)

    configs = (
        # (world, rails, rank, update_fp32, streams_dtype, read2)
        (8, 2, 0, True, torch.bfloat16, True),
        (8, 2, 3, True, torch.bfloat16, False),
        (8, 2, 7, False, torch.bfloat16, False),
        (8, 1, 5, True, torch.float32, True),
        (4, 2, 2, True, torch.bfloat16, True),
        (4, 1, 1, False, torch.bfloat16, False),
    )

    f0 = len(failures)
    for world, rails, rank, update_fp32, s_dtype, read2 in configs:
        upd_dtype = torch.float32 if update_fp32 else torch.bfloat16
        elem_bytes = 4 if update_fp32 else 2
        slice_cols = HIDDEN // world
        own_start = rank * slice_cols
        own_end = own_start + slice_cols
        flags = RoceWideResidual.encode_flags(
            has_extra_update=False,
            store_normed1=True,
            quantize1=False,
            read2=read2,
            store_normed2=read2,
            quantize2=False,
        )

        for m in decode_ms:
            valid_choices = sorted({1, min(3, m), m})
            for vr in valid_choices:
                label = (
                    f"1B[W{world}R{rails} r={rank} fp32={int(update_fp32)} "
                    f"r2={int(read2)} M={m} vr={vr}]"
                )
                try:
                    gp = torch.Generator(device="cpu").manual_seed(5000 + m * 31 + vr * 7 + rank)
                    partials = [
                        (torch.randn(m, HIDDEN, generator=gp, dtype=upd_dtype) * 0.25).to(device)
                        for _ in range(world)
                    ]
                    streams = (torch.randn(m, NUM_STREAMS, HIDDEN, generator=gp, dtype=s_dtype) * 0.25).to(device)
                    is_pad = torch.zeros(m, dtype=torch.bool, device=device)
                    if vr < m:
                        is_pad[vr:] = True

                    # Pre-populate simulated RDMA recv slots for peers p != rank:
                    #   slot1 (seq=1): peer p's slice for our rank (`partials[p][:vr, own_start:own_end]`)
                    #   slot2 (seq=2): peer p's already-reduced slice `sum_{s=0..W-1} partials[s][:vr, p*slice:(p+1)*slice]`
                    slice_bytes = vr * slice_cols * elem_bytes
                    recv_buf = torch.zeros(world * 2 * slot_bytes, dtype=torch.uint8, device=device)
                    flag_buf = torch.zeros(world * 2 * rails * flag_stride, dtype=torch.uint8, device=device)
                    for p in range(world):
                        if p == rank:
                            continue
                        p_s1 = partials[p][:vr, own_start:own_end].contiguous().view(torch.uint8).reshape(-1)
                        off1 = (p * 2 + 1) * slot_bytes
                        recv_buf[off1 : off1 + slice_bytes].copy_(p_s1)
                        # Reduced slice p in strict rank order 0..world-1
                        p0 = p * slice_cols
                        p1 = p0 + slice_cols
                        acc = partials[0][:vr, p0:p1].float()
                        for s in range(1, world):
                            acc = acc + partials[s][:vr, p0:p1].float()
                        p_s2 = acc.to(upd_dtype).contiguous().view(torch.uint8).reshape(-1)
                        off2 = (p * 2 + 0) * slot_bytes
                        recv_buf[off2 : off2 + slice_bytes].copy_(p_s2)
                        for rail in range(rails):
                            f1 = ((p * 2 + 1) * rails + rail) * flag_stride
                            flag_buf[f1 : f1 + 4].view(torch.int32).fill_(1 ^ slice_bytes ^ 4)
                            f2 = ((p * 2 + 0) * rails + rail) * flag_stride
                            flag_buf[f2 : f2 + 4].view(torch.int32).fill_(2 ^ slice_bytes)

                    grid_p1 = pick_twoshot_p1_grid_x(m, 8)
                    grid_p2 = pick_grid_x(m, 8)
                    stream_ptr = torch.cuda.current_stream(device).cuda_stream

                    def _run_unsplit():
                        send_b = torch.zeros(2 * slot_bytes, dtype=torch.uint8, device=device)
                        ctrl_b = torch.zeros(64, dtype=torch.uint8, device=device)
                        ep = torch.zeros(1, dtype=torch.int32, device=device)
                        sc = torch.zeros(1, dtype=torch.int32, device=device)
                        tc = torch.zeros(1, dtype=torch.int32, device=device)
                        po = torch.zeros(1, dtype=torch.int32, device=device)
                        rs = torch.zeros(1, dtype=torch.int32, device=device)
                        ns = torch.empty_like(streams)
                        o1 = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device)
                        o2 = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device) if read2 else None
                        rc = ts_lib.roce_launch_fused_wide_residual_twoshot_vr(
                            world, rails, int(s_dtype == torch.bfloat16), int(update_fp32), 0,
                            flags, grid_p1, grid_p2, ctypes.c_void_p(stream_ptr),
                            partials[rank].data_ptr(), m, rank,
                            recv_buf.data_ptr(), flag_buf.data_ptr(), send_b.data_ptr(),
                            ctrl_b.data_ptr(), slot_bytes, flag_stride, ep.data_ptr(),
                            sc.data_ptr(), tc.data_ptr(), po.data_ptr(), 100000,
                            rs.data_ptr(), streams.data_ptr(), 0,
                            write_logit.data_ptr(), retention_logit.data_ptr(), float(MAX_FORGET),
                            read_logit1.data_ptr(), gamma1.data_ptr(), float(RMS_EPS),
                            read_logit2.data_ptr() if read2 else 0,
                            gamma2.data_ptr() if read2 else 0,
                            float(RMS_EPS if read2 else 0.0),
                            ns.data_ptr(), o1.data_ptr(), 0, 0,
                            o2.data_ptr() if o2 is not None else 0, 0, 0,
                            0, 0, 0, 0, is_pad.data_ptr(), 0,
                        )
                        assert rc == 0, f"unsplit twoshot_vr rc={rc}"
                        return ns, o1, o2, send_b

                    ref_ns, ref_o1, ref_o2, ref_send = _run_unsplit()

                    # Split: poison own 1/TP with NaN BEFORE K1!
                    poisoned = partials[rank].clone()
                    poisoned[:, own_start:own_end].copy_(
                        _make_nan_poison((m, slice_cols), upd_dtype, device)
                    )
                    send_s = torch.zeros(2 * slot_bytes, dtype=torch.uint8, device=device)
                    ctrl_s = torch.zeros(64, dtype=torch.uint8, device=device)
                    ep_s = torch.zeros(1, dtype=torch.int32, device=device)
                    sc_s = torch.zeros(1, dtype=torch.int32, device=device)
                    tc_s = torch.zeros(1, dtype=torch.int32, device=device)
                    po_s = torch.zeros(1, dtype=torch.int32, device=device)
                    rs_s = torch.zeros(1, dtype=torch.int32, device=device)
                    ns_s = torch.empty_like(streams)
                    o1_s = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device)
                    o2_s = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device) if read2 else None

                    rc1 = ts_lib.roce_launch_fused_wide_residual_twoshot_p1_vr(
                        world, rails, int(update_fp32), 0, flags, grid_p1,
                        ctypes.c_void_p(stream_ptr), poisoned.data_ptr(), m, rank,
                        send_s.data_ptr(), ctrl_s.data_ptr(), slot_bytes,
                        ep_s.data_ptr(), sc_s.data_ptr(), po_s.data_ptr(),
                        0, 0, is_pad.data_ptr(), 0,
                    )
                    assert rc1 == 0, f"p1_vr rc={rc1}"
                    torch.cuda.synchronize(device)
                    # Check K1 staged byte-identical peer scatter into send[slot1] with ZERO NaNs
                    slot1_off = slot_bytes
                    for p in range(world):
                        if p == rank:
                            continue
                        p_off = slot1_off + p * slice_bytes
                        staged_p = send_s[p_off : p_off + slice_bytes]
                        ref_staged_p = ref_send[p_off : p_off + slice_bytes]
                        db_p, _, _ = _diff_bits(staged_p, ref_staged_p)
                        if db_p != 0:
                            failures.append(f"{label} K1 staged peer={p} diff_bits={db_p}")
                        staged_vals = staged_p.view(upd_dtype)
                        if torch.isnan(staged_vals).any().item():
                            failures.append(f"{label} K1 leaked NaN into peer={p} scatter!")

                    # Now populate own 1/TP slice (simulating own-1/8 GEMVs running in flight)
                    poisoned[:, own_start:own_end].copy_(partials[rank][:, own_start:own_end])

                    rc2 = ts_lib.roce_launch_fused_wide_residual_twoshot_p2p3_vr(
                        world, rails, int(s_dtype == torch.bfloat16), int(update_fp32), 0,
                        flags, grid_p1, grid_p2, ctypes.c_void_p(stream_ptr),
                        poisoned.data_ptr(), m, rank,
                        recv_buf.data_ptr(), flag_buf.data_ptr(), send_s.data_ptr(),
                        ctrl_s.data_ptr(), slot_bytes, flag_stride, ep_s.data_ptr(),
                        sc_s.data_ptr(), tc_s.data_ptr(), po_s.data_ptr(), 100000,
                        rs_s.data_ptr(), streams.data_ptr(), 0,
                        write_logit.data_ptr(), retention_logit.data_ptr(), float(MAX_FORGET),
                        read_logit1.data_ptr(), gamma1.data_ptr(), float(RMS_EPS),
                        read_logit2.data_ptr() if read2 else 0,
                        gamma2.data_ptr() if read2 else 0,
                        float(RMS_EPS if read2 else 0.0),
                        ns_s.data_ptr(), o1_s.data_ptr(), 0, 0,
                        o2_s.data_ptr() if o2_s is not None else 0, 0, 0,
                        0, 0, 0, 0, is_pad.data_ptr(), 0,
                    )
                    assert rc2 == 0, f"p2p3_vr rc={rc2}"
                    torch.cuda.synchronize(device)

                    db_ns, _, _ = _diff_bits(ns_s, ref_ns)
                    db_o1, _, _ = _diff_bits(o1_s, ref_o1)
                    db_o2 = _diff_bits(o2_s, ref_o2)[0] if read2 and o2_s is not None and ref_o2 is not None else 0
                    if db_ns or db_o1 or db_o2:
                        failures.append(
                            f"{label} split!=unsplit: ns={db_ns}b o1={db_o1}b o2={db_o2}b"
                        )
                except Exception as exc:
                    failures.append(f"{label} EXC: {exc}")

    new_f = len(failures) - f0
    print(
        f"  Section 1B (Split Two-Shot K1+K2K3 NaN-poison & valid_rows): "
        f"{'PASS' if new_f == 0 else f'{new_f} failure(s)'}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Shared Real-Server Layer Builders (used in both 1-GPU & 8-Rank tests)
# ---------------------------------------------------------------------------


class _DeterministicStubExperts(nn.Module):
    """Lightweight deterministic TP-sharded stub matching FusedMoEFactory's
    contract without allocating 512 full experts in test RAM."""

    def __init__(self, tp_rank: int, tp_size: int, skip_ar: bool, device: torch.device):
        super().__init__()
        self.moe_config = SimpleNamespace(skip_final_all_reduce=skip_ar)
        self.tp_size = tp_size
        g = torch.Generator(device="cpu").manual_seed(1000 + tp_rank)
        self.register_buffer(
            "mix_w",
            (torch.randn(LATENT, LATENT, generator=g, dtype=torch.bfloat16) * (LATENT**-0.5)).to(device),
        )
        self.register_buffer(
            "gate_proj",
            (torch.randn(LATENT, N_ROUTED_EXPERTS, generator=g, dtype=torch.bfloat16) * (N_ROUTED_EXPERTS**-0.5)).to(device),
        )

    def forward(self, routed_input: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(router_logits).to(routed_input.dtype)
        gate_scale = F.linear(probs, self.gate_proj) * 0.1 + 1.0
        partial = (F.linear(routed_input, self.mix_w) * gate_scale) / float(self.tp_size)
        if not self.moe_config.skip_final_all_reduce and self.tp_size > 1:
            return tensor_model_parallel_all_reduce(partial)
        return partial


class _DeterministicStubMixer(nn.Module):
    """Deterministic unreduced mixer partial producer for MistralLarge5DecoderLayer."""

    def __init__(self, tp_rank: int, tp_size: int, device: torch.device):
        super().__init__()
        self.indexer = object()
        g = torch.Generator(device="cpu").manual_seed(2000 + tp_rank)
        self.register_buffer(
            "w",
            (torch.randn(HIDDEN, HIDDEN, generator=g, dtype=torch.bfloat16) * ((HIDDEN * tp_size) ** -0.5)).to(device),
        )

    def forward(
        self,
        linear_input: Any,
        normed_hidden_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = normed_hidden_states if normed_hidden_states is not None else linear_input
        return F.linear(x, self.w)


def _make_ml5_hf_config() -> SimpleNamespace:
    return SimpleNamespace(
        model_type="mistral_large_5",
        hidden_size=HIDDEN,
        intermediate_size=DENSE_INTER,
        moe_latent_size=LATENT,
        moe_intermediate_size=MOE_INTER,
        n_routed_experts=N_ROUTED_EXPERTS,
        n_shared_experts=N_SHARED,
        num_experts_per_tok=TOP_K,
        num_residual_streams=NUM_STREAMS,
        max_forget=MAX_FORGET,
        wide_residual_max_forget=MAX_FORGET,
        activation_tanh_clamp_scale=CLAMP_SCALE,
        rms_norm_eps=RMS_EPS,
        scoring_func="sigmoid",
        routed_scaling_factor=1.0,
        router_bias_space="logit",
        norm_topk_prob=True,
        use_load_balancing_bias=True,
        residual_in_fp32=False,
    )


def _make_vllm_config(tp_size: int) -> VllmConfig:
    vllm_config = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=tp_size,
            nnodes=tp_size,
            node_rank=int(os.environ.get("RANK", "0")),
            master_addr=os.environ.get("MASTER_ADDR", "127.0.0.1"),
            master_port=int(os.environ.get("MASTER_PORT", "29631")),
            distributed_executor_backend="mp",
        ),
        device_config=DeviceConfig("cuda"),
        load_config=LoadConfig(),
        compilation_config=CompilationConfig(custom_ops=["all"]),
    )
    hf_cfg = _make_ml5_hf_config()
    vllm_config.model_config = SimpleNamespace(
        dtype=torch.bfloat16,
        head_dtype=torch.float32,
        is_moe=True,
        is_multimodal_model=False,
        multimodal_config=None,
        quantization=None,
        quantization_config=None,
        hf_config=hf_cfg,
        hf_text_config=hf_cfg,
        sleep_mode_offload_cudagraph=False,
        enable_sleep_mode=False,
        sleep_mode_backend=None,
        architectures=[],
        max_model_len=4096,
    )
    vllm_config.quant_config = None
    vllm_config.cache_config = SimpleNamespace(block_size=64)
    vllm_config.scheduler_config = SimpleNamespace(
        max_num_batched_tokens=2048, max_num_seqs=8
    )
    return vllm_config


def _make_deterministic_weights() -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(777)
    return {
        "gate": torch.randn(N_ROUTED_EXPERTS, HIDDEN, generator=g, dtype=torch.bfloat16) * (HIDDEN**-0.5),
        "router_biases": torch.randn(N_ROUTED_EXPERTS, generator=g, dtype=torch.float32) * 0.05,
        "down_proj": torch.randn(LATENT, HIDDEN, generator=g, dtype=torch.bfloat16) * (HIDDEN**-0.5),
        "up_proj": torch.randn(HIDDEN, LATENT, generator=g, dtype=torch.bfloat16) * (LATENT**-0.5),
        "sh_w1": torch.randn(SHARED_INTER, HIDDEN, generator=g, dtype=torch.bfloat16) * (HIDDEN**-0.5),
        "sh_w2": torch.randn(HIDDEN, SHARED_INTER, generator=g, dtype=torch.bfloat16) * (SHARED_INTER**-0.5),
        "dense_w1": torch.randn(DENSE_INTER, HIDDEN, generator=g, dtype=torch.bfloat16) * (HIDDEN**-0.5),
        "dense_w2": torch.randn(HIDDEN, DENSE_INTER, generator=g, dtype=torch.bfloat16) * (DENSE_INTER**-0.5),
        "routed_norm": torch.randn(LATENT, generator=g, dtype=torch.bfloat16) * 0.1 + 1.0,
        "shortcut_norm": torch.randn(HIDDEN, generator=g, dtype=torch.bfloat16) * 0.1 + 1.0,
    }


def _finalize_module_weights(mod: nn.Module) -> None:
    for _, sub in mod.named_modules():
        qm = getattr(sub, "quant_method", None)
        if isinstance(qm, QuantizeMethodBase):
            qm.process_weights_after_loading(sub)


def _build_real_decoder_layer(
    *,
    vllm_cfg: VllmConfig,
    hf_cfg: SimpleNamespace,
    weights: dict[str, torch.Tensor],
    tp_rank: int,
    tp_size: int,
    device: torch.device,
    prefix: str,
    is_moe: bool,
    read2: bool,
    enable_own_slice: bool,
) -> MistralLarge5DecoderLayer:
    """Build a REAL MistralLarge5DecoderLayer (either MoE FFN or Dense FFN)
    wired with real WideResidualConnections, real MistralLatentMoE or
    ClampedReLU2FeedForward, and lightweight deterministic stub mixer/experts."""
    layer = object.__new__(MistralLarge5DecoderLayer)
    nn.Module.__init__(layer)
    layer.hidden_size = HIDDEN
    layer.fuse_wide_ar = tp_size > 1
    layer.routed_moe_overlap = None
    layer.sp_residual_local_prologue = None
    layer._l2_prefetch = False
    layer._mixer_wr_split_max_tokens = 32
    layer._fused_gather_down_gate = False
    layer._decode_split_ag_mixer_overlap = False
    layer._a2_early_w1 = None
    layer._a1_schedule_overlap = None
    layer._mixer_wr_split_overlap = False
    layer._mixer_ar_overlap = None
    layer._ffn_own_slice_overlap = bool(enable_own_slice and tp_size in (4, 8))
    layer._ffn_own_slice_tp_rank = tp_rank if layer._ffn_own_slice_overlap else 0
    layer._ffn_own_slice_tp_size = tp_size if layer._ffn_own_slice_overlap else 1
    layer._ffn_own_slice_dense = False
    layer._record_dense_w2_sparsity = False
    layer._dense_w2_tag = ""

    with _default_dtype(torch.bfloat16), torch.device(device):
        layer.input_layernorm = RMSNorm(HIDDEN, eps=RMS_EPS)
        layer.attention_wide_residual = WideResidualConnection(NUM_STREAMS, MAX_FORGET)
        layer.post_attention_layernorm = RMSNorm(HIDDEN, eps=RMS_EPS)
        layer.ffn_wide_residual = WideResidualConnection(NUM_STREAMS, MAX_FORGET)
        if is_moe:
            layer.mlp = MistralLatentMoE(
                vllm_config=vllm_cfg,
                config=hf_cfg,
                prefix=f"{prefix}.mlp",
                reduce_results=not layer.fuse_wide_ar,
            )
        else:
            layer.mlp = ClampedReLU2FeedForward(
                hidden_size=HIDDEN,
                intermediate_size=DENSE_INTER,
                clamp_scale=CLAMP_SCALE,
                quant_config=None,
                prefix=f"{prefix}.mlp",
                reduce_results=not layer.fuse_wide_ar,
            )
        next_conn1 = WideResidualConnection(NUM_STREAMS, MAX_FORGET)
        next_norm1 = RMSNorm(HIDDEN, eps=RMS_EPS)
        next_conn2 = WideResidualConnection(NUM_STREAMS, MAX_FORGET)
        next_norm2 = RMSNorm(HIDDEN, eps=RMS_EPS)

    if is_moe:
        assert isinstance(layer.mlp, MistralLatentMoE)
        skip_ar = bool(layer.mlp.experts.moe_config.skip_final_all_reduce)
        layer.mlp.experts = _DeterministicStubExperts(tp_rank, tp_size, skip_ar, device)  # type: ignore[assignment]
        gc.collect()
        layer.mlp.gate.weight.weight_loader(
            layer.mlp.gate.weight, weights["gate"].to(layer.mlp.gate.weight.dtype)
        )
        if layer.mlp.router_biases is not None:
            layer.mlp.router_biases.data.copy_(weights["router_biases"].to(device))
        layer.mlp.routed_expert_down_proj.weight.weight_loader(
            layer.mlp.routed_expert_down_proj.weight, weights["down_proj"]
        )
        layer.mlp.routed_expert_up_proj.weight.weight_loader(
            layer.mlp.routed_expert_up_proj.weight, weights["up_proj"]
        )
        layer.mlp.shared_experts.w1.weight.weight_loader(
            layer.mlp.shared_experts.w1.weight, weights["sh_w1"]
        )
        layer.mlp.shared_experts.w2.weight.weight_loader(
            layer.mlp.shared_experts.w2.weight, weights["sh_w2"]
        )
        layer.mlp.routed_expert_norm.weight.data.copy_(weights["routed_norm"].to(device))
        if layer.mlp.shortcut_norm is not None:
            layer.mlp.shortcut_norm.weight.data.copy_(weights["shortcut_norm"].to(device))
        _finalize_module_weights(layer.mlp)
    else:
        assert isinstance(layer.mlp, ClampedReLU2FeedForward)
        layer.mlp.w1.weight.weight_loader(layer.mlp.w1.weight, weights["dense_w1"])
        layer.mlp.w2.weight.weight_loader(layer.mlp.w2.weight, weights["dense_w2"])
        _finalize_module_weights(layer.mlp)

    layer.self_attn = _DeterministicStubMixer(tp_rank, tp_size, device)  # type: ignore[assignment]

    g_l = torch.Generator(device="cpu").manual_seed(456 + (100 if is_moe else 200))
    for mod in (layer.attention_wide_residual, layer.ffn_wide_residual, next_conn1, next_conn2):
        mod.write_logit.data.copy_(torch.randn(NUM_STREAMS, generator=g_l).to(device) * 0.25)
        mod.retention_logit.data.copy_(torch.randn(NUM_STREAMS, generator=g_l).to(device) * 0.25)
        mod.read_logit.data.copy_(torch.randn(NUM_STREAMS, generator=g_l).to(device) * 0.25)
    if is_moe and getattr(layer.mlp, "shortcut_wide_residual", None) is not None:
        layer.mlp.shortcut_wide_residual.read_logit.data.copy_(
            torch.randn(NUM_STREAMS, generator=g_l).to(device) * 0.25
        )
    for ln in (layer.input_layernorm, layer.post_attention_layernorm, next_norm1, next_norm2):
        ln.weight.data.copy_(
            (torch.randn(HIDDEN, generator=g_l, dtype=torch.bfloat16) * 0.1 + 1.0).to(device)
        )

    layer._test_keepalive = (next_conn1, next_norm1, next_conn2, next_norm2)
    if read2:
        layer.next_wide_reads = lambda: (
            WideRead(next_conn1, next_norm1),
            WideRead(next_conn2, next_norm2),
        )
    else:
        layer.next_wide_reads = lambda: (WideRead(next_conn1, next_norm1),)
    return layer


def _run_layer_forward(
    layer: MistralLarge5DecoderLayer,
    positions: torch.Tensor,
    streams_in: torch.Tensor,
) -> tuple[torch.Tensor, tuple[Any, ...]]:
    _, block_input = wide_reads(streams_in, layer.input_reads())
    return layer.forward(
        positions,
        streams_in,
        block_input,
    )


def _capture_and_replay(fn, device: torch.device):
    tp_group = get_tp_group()
    dev_comm = getattr(tp_group, "device_communicator", None)
    roce_comm = getattr(dev_comm, "roce_ar_comm", None) if dev_comm is not None else None
    use_roce = roce_comm is not None and not roce_comm.disabled
    cpu_group = (
        tp_group.cpu_group
        if dist.is_initialized() and tp_group.world_size > 1
        else None
    )

    torch.cuda.synchronize(device)
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.synchronize(device)
    if cpu_group is not None:
        dist.barrier(group=cpu_group)

    cg = torch.cuda.CUDAGraph()
    cap_ctx = roce_comm.capture(stream) if use_roce else contextlib.nullcontext()
    with torch.cuda.stream(stream), cap_ctx:
        with torch.cuda.graph(cg, stream=stream):
            out = fn()
    torch.cuda.synchronize(device)
    if cpu_group is not None:
        dist.barrier(group=cpu_group)

    with torch.cuda.stream(stream):
        cg.replay()
    torch.cuda.synchronize(device)
    if use_roce:
        roce_comm.check_health()
    if cpu_group is not None:
        dist.barrier(group=cpu_group)
    cloned = _clone_tree(out)
    torch.cuda.synchronize(device)
    del cg
    return cloned


def _time_graph_us(
    graph: torch.cuda.CUDAGraph,
    stream: torch.cuda.Stream,
    warmup: int = 10,
    iters: int = 100,
) -> float:
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            graph.replay()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(stream):
        e0.record(stream)
        for _ in range(iters):
            graph.replay()
        e1.record(stream)
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000.0 / iters


def _time_graphs_interleaved_us(
    graphs: dict[str, tuple[torch.cuda.CUDAGraph, torch.cuda.Stream]],
    cpu_group,
    *,
    prewarm: int = 60,
    rounds: int = 3,
    iters: int = 100,
) -> dict[str, float]:
    names = list(graphs.keys())
    for name in names:
        if cpu_group is not None:
            dist.barrier(group=cpu_group)
        g, st = graphs[name]
        with torch.cuda.stream(st):
            for _ in range(prewarm):
                g.replay()
        torch.cuda.synchronize()
    samples: dict[str, list[float]] = {n: [] for n in names}
    for r in range(rounds):
        order = names if (r % 2 == 0) else list(reversed(names))
        for name in order:
            if cpu_group is not None:
                dist.barrier(group=cpu_group)
            g, st = graphs[name]
            samples[name].append(_time_graph_us(g, st, warmup=10, iters=iters))
    return {name: statistics.median(vals) for name, vals in samples.items()}


# ---------------------------------------------------------------------------
# Section 1C: 1-GPU Server-Path Check Across ALL M=1..24
# ---------------------------------------------------------------------------


def run_1gpu_server_path_checks(
    device: torch.device,
    failures: list[str],
    ms: tuple[int, ...],
) -> None:
    """Exercise MistralLatentMoE (simulated TP8 shard) and ClampedReLU2FeedForward
    + WideResidualConnection fallback across ALL M=1..24 and all 8 flag combos."""
    f0 = len(failures)
    vllm_cfg = _make_vllm_config(tp_size=1)
    hf_cfg = _make_ml5_hf_config()
    weights = _make_deterministic_weights()

    for pack_mode in ("0", "auto"):
        clear_packed_cache()
        env_base = {
            "VLLM_MISTRAL5_SM121_BF16_DECODE": "1",
            "VLLM_MISTRAL5_SM121_BF16_TP8_TUNE": "1",
            "VLLM_MISTRAL5_SM121_BF16_LOSSLESS_PACK": pack_mode,
            "VLLM_MISTRAL5_UP_PROJ_SHARD": "0",
            "VLLM_MISTRAL5_UP_PROJ_STRIDED_X": "0",
            "VLLM_MISTRAL5_UP_PROJ_FUSED_ADD": "0",
            "VLLM_MISTRAL5_FFN_OWN_SLICE_OVERLAP": "0",
        }
        with set_current_vllm_config(vllm_cfg), _env_override(env_base):
            moe = _build_real_decoder_layer(
                vllm_cfg=vllm_cfg,
                hf_cfg=hf_cfg,
                weights=weights,
                tp_rank=0,
                tp_size=1,
                device=device,
                prefix=f"sim1gpu.pack_{pack_mode}.moe",
                is_moe=True,
                read2=True,
                enable_own_slice=False,
            )
            dense = _build_real_decoder_layer(
                vllm_cfg=vllm_cfg,
                hf_cfg=hf_cfg,
                weights=weights,
                tp_rank=0,
                tp_size=1,
                device=device,
                prefix=f"sim1gpu.pack_{pack_mode}.dense",
                is_moe=False,
                read2=False,
                enable_own_slice=False,
            )
            # Configure simulated TP8 shard attributes on moe.mlp so Part 1/2/3
            # methods execute their REAL GPU code on 1 GPU (with non-RoCE fallback
            # in wide_twoshot_p1_start / wide_twoshot_p2p3_finish).
            mlp = moe.mlp
            assert isinstance(mlp, MistralLatentMoE)
            sim_rank = 3
            sim_tp = 8
            k_local = LATENT // sim_tp
            mlp._up_proj_shard = True
            mlp._up_proj_tp_rank = sim_rank
            mlp._up_proj_tp_size = sim_tp
            mlp._up_proj_k_local = k_local
            mlp._up_proj_shard_max_tokens = 16
            mlp._up_proj_shard_active_max_tokens = 16
            mlp._up_proj_shard_ready = True
            mlp._up_proj_shard_use_sm121_bf16 = True
            mlp._up_proj_shard_weight = (
                mlp.routed_expert_up_proj.weight[:, sim_rank * k_local : (sim_rank + 1) * k_local]
                .detach()
                .contiguous()
            )
            mlp._reduce_combined = False
            # Also slice shared_experts.w2 to K=896 (TP8 local K)
            sh_k = SHARED_INTER // sim_tp
            mlp.shared_experts.w2.weight = nn.Parameter(
                mlp.shared_experts.w2.weight[:, :sh_k].detach().contiguous()
            )
            mlp.shared_experts.w1.weight = nn.Parameter(
                mlp.shared_experts.w1.weight[:sh_k, :].detach().contiguous()
            )
            mlp.shared_experts.w2.input_size_per_partition = sh_k
            mlp.shared_experts.w2.reduce_results = False
            mlp.shared_experts.w2.input_is_parallel = True
            # Slice dense.mlp to K=2816 (TP8 local K)
            dmlp = dense.mlp
            assert isinstance(dmlp, ClampedReLU2FeedForward)
            dn_k = DENSE_INTER // sim_tp
            dmlp.w1.weight = nn.Parameter(dmlp.w1.weight[:dn_k, :].detach().contiguous())
            dmlp.w2.weight = nn.Parameter(dmlp.w2.weight[:, :dn_k].detach().contiguous())
            dmlp.w2.reduce_results = False
            dense.fuse_wide_ar = True
            moe.fuse_wide_ar = True
            clear_packed_cache()

            for m in ms:
                gi = torch.Generator(device="cpu").manual_seed(6000 + m)
                streams_in = (torch.randn(m, NUM_STREAMS * HIDDEN, generator=gi, dtype=torch.bfloat16) * 0.25).to(device)
                positions = torch.arange(m, dtype=torch.int64, device=device)
                is_pad = torch.zeros(m, dtype=torch.bool, device=device)

                with set_forward_context(
                    {"sim_layer": object()},
                    vllm_cfg,
                    cudagraph_runtime_mode=CUDAGraphMode.NONE,
                    is_padding=is_pad,
                ), torch.no_grad():
                    # Baseline (0, 0, 0)
                    mlp._up_proj_strided_x = False
                    mlp._up_proj_fused_add = False
                    moe._ffn_own_slice_overlap = False
                    dense._ffn_own_slice_overlap = False
                    ref_moe_s, ref_moe_r = _run_layer_forward(moe, positions, streams_in)
                    ref_dn_s, ref_dn_r = _run_layer_forward(dense, positions, streams_in)

                    for s_x, f_add, own_s in ALL_FLAG_COMBOS[1:]:
                        label = f"1C[pack={pack_mode} M={m} flags={s_x}{f_add}{own_s}]"
                        try:
                            mlp._up_proj_strided_x = bool(s_x)
                            mlp._up_proj_fused_add = bool(f_add)
                            moe._ffn_own_slice_overlap = bool(own_s)
                            moe._ffn_own_slice_tp_rank = sim_rank if own_s else 0
                            moe._ffn_own_slice_tp_size = sim_tp if own_s else 1
                            got_moe_s, got_moe_r = _run_layer_forward(moe, positions, streams_in)
                            db_s, _, _ = _diff_bits(got_moe_s, ref_moe_s)
                            db_r0, _, _ = _diff_bits(got_moe_r[0][0], ref_moe_r[0][0])
                            db_r1, _, _ = _diff_bits(got_moe_r[1][0], ref_moe_r[1][0])
                            if db_s or db_r0 or db_r1:
                                failures.append(
                                    f"{label} MoE diff_bits: s={db_s} r0={db_r0} r1={db_r1}"
                                )
                        except Exception as exc:
                            failures.append(f"{label} MoE EXC: {exc}")

                        if s_x == 0 and f_add == 0 and own_s == 1:
                            try:
                                # Dense own-slice defaults OFF unless opted in via
                                # VLLM_MISTRAL5_FFN_OWN_SLICE_DENSE=1; verify opt-in.
                                dense._ffn_own_slice_overlap = True
                                dense._ffn_own_slice_dense = True
                                dense._ffn_own_slice_tp_rank = sim_rank
                                dense._ffn_own_slice_tp_size = sim_tp
                                got_dn_s, got_dn_r = _run_layer_forward(dense, positions, streams_in)
                                db_s, _, _ = _diff_bits(got_dn_s, ref_dn_s)
                                db_r0, _, _ = _diff_bits(got_dn_r[0][0], ref_dn_r[0][0])
                                if db_s or db_r0:
                                    failures.append(
                                        f"{label} Dense diff_bits: s={db_s} r0={db_r0}"
                                    )
                            except Exception as exc:
                                failures.append(f"{label} Dense EXC: {exc}")
            del moe, dense
            gc.collect()
            torch.cuda.empty_cache()

    new_f = len(failures) - f0
    print(
        f"  Section 1C (1-GPU real-server-path MoE+Dense M={ms[0]}..{ms[-1]}): "
        f"{'PASS' if new_f == 0 else f'{new_f} failure(s)'}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Section 1D: 1-GPU Cold-DRAM Timing vs Real 7ab3bf3 Baseline (M=1, 5, 6)
# ---------------------------------------------------------------------------

_SHA256_7AB3BF3_GEMV_CU = (
    "69871fcf65ea3073e3581190ff46f5e094e42d0cb13452170ba77476afb5c179"
)
_SHA256_7AB3BF3_PACKED_CU = (
    "9e0881d90854c319e70a2b78bfa79231cf33296944f668a7d24e1c4dc2177b1a"
)


def _load_7ab3bf3_reference_libs(
    failures: list[str],
) -> tuple[ctypes.CDLL, ctypes.CDLL, str]:
    """Verify default .cu files match 7ab3bf3 byte-for-byte, and if `.git`
    with commit 7ab3bf3 is available, also compile independent 7ab3bf3 .so
    libraries + diff nvcc PTX output directly."""
    gemv_cu = Path(_sm121_gemv_mod.__file__).with_name("_sm121_bf16_gemv.cu")
    packed_cu = Path(_sm121_packed_mod.__file__).with_name("_sm121_bf16_packed_gemv.cu")
    got_gemv_sha = hashlib.sha256(gemv_cu.read_bytes()).hexdigest()
    got_packed_sha = hashlib.sha256(packed_cu.read_bytes()).hexdigest()
    if got_gemv_sha != _SHA256_7AB3BF3_GEMV_CU:
        failures.append(
            f"1D: _sm121_bf16_gemv.cu sha256 mismatch vs 7ab3bf3: "
            f"{got_gemv_sha} != {_SHA256_7AB3BF3_GEMV_CU}"
        )
    if got_packed_sha != _SHA256_7AB3BF3_PACKED_CU:
        failures.append(
            f"1D: _sm121_bf16_packed_gemv.cu sha256 mismatch vs 7ab3bf3: "
            f"{got_packed_sha} != {_SHA256_7AB3BF3_PACKED_CU}"
        )

    repo_root = Path(__file__).resolve().parents[1]
    has_git_ref = False
    try:
        subprocess.run(
            ["git", "-C", str(repo_root), "cat-file", "-e", "7ab3bf3^{commit}"],
            check=True,
            capture_output=True,
        )
        has_git_ref = True
    except Exception:
        has_git_ref = False

    if not has_git_ref:
        return (
            _sm121_gemv_mod._load_library(),
            _sm121_packed_mod._load_library(),
            f"sha256-verified exact 7ab3bf3 ({got_gemv_sha[:12]} / {got_packed_sha[:12]})",
        )

    arch = _sm121_gemv_mod._cuda_arch_flag()
    tmp_dir = Path(tempfile.mkdtemp(prefix="sm121_7ab3bf3_ref_"))
    atexit.register(shutil.rmtree, tmp_dir, True)
    ref_gemv_cu = tmp_dir / "_sm121_bf16_gemv_7ab3bf3.cu"
    ref_packed_cu = tmp_dir / "_sm121_bf16_packed_gemv_7ab3bf3.cu"
    ref_gemv_cu.write_bytes(
        subprocess.check_output(
            [
                "git",
                "-C",
                str(repo_root),
                "show",
                "7ab3bf3:overlay/vllm/models/mistral/mistral_large5/nvidia/_sm121_bf16_gemv.cu",
            ]
        )
    )
    ref_packed_cu.write_bytes(
        subprocess.check_output(
            [
                "git",
                "-C",
                str(repo_root),
                "show",
                "7ab3bf3:overlay/vllm/models/mistral/mistral_large5/nvidia/_sm121_bf16_packed_gemv.cu",
            ]
        )
    )

    # Compare PTX between 7ab3bf3 and current default .cu files
    def _norm_ptx(src: Path) -> list[str]:
        out_ptx = tmp_dir / f"{src.stem}.ptx"
        subprocess.run(
            ["nvcc", "-O3", f"-arch={arch}", "-ptx", str(src), "-o", str(out_ptx)],
            check=True,
            capture_output=True,
            text=True,
        )
        return [
            ln
            for ln in out_ptx.read_text().splitlines()
            if not ln.lstrip().startswith(("//", ".file"))
        ]

    if _norm_ptx(ref_gemv_cu) != _norm_ptx(gemv_cu):
        failures.append("1D: PTX diff detected on _sm121_bf16_gemv.cu vs 7ab3bf3!")
    if _norm_ptx(ref_packed_cu) != _norm_ptx(packed_cu):
        failures.append("1D: PTX diff detected on _sm121_bf16_packed_gemv.cu vs 7ab3bf3!")

    def _compile_so(src: Path) -> ctypes.CDLL:
        so = tmp_dir / f"{src.stem}.so"
        subprocess.run(
            [
                "nvcc",
                "-O3",
                f"-arch={arch}",
                "--compiler-options",
                "-fPIC",
                "-shared",
                str(src),
                "-o",
                str(so),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return ctypes.CDLL(str(so))

    r_gemv = _compile_so(ref_gemv_cu)
    u64, i32 = ctypes.c_uint64, ctypes.c_int
    r_gemv.sm121_launch_bf16_gemv_v2.restype = i32
    r_gemv.sm121_launch_bf16_gemv_v2.argtypes = [
        i32, i32, i32, i32, i32, u64, u64, u64, u64,
    ]
    r_packed = _compile_so(ref_packed_cu)
    r_packed.sm121_launch_bf16_exp4_gemv.restype = i32
    r_packed.sm121_launch_bf16_exp4_gemv.argtypes = [
        i32, i32, i32, i32, u64, u64, u64, u64, u64, u64, u64, u64, u64,
    ]
    r_packed.sm121_launch_bf16_exp3_gemv.restype = i32
    r_packed.sm121_launch_bf16_exp3_gemv.argtypes = [
        i32, i32, i32, i32, u64, u64, u64, u64, u64, u64, u64, u64,
    ]
    return r_gemv, r_packed, "git-7ab3bf3 compiled + PTX 0-diff verified"


def _time_cold_variants_us(
    variants: dict[str, Any],
    *,
    copies_per_replay: int,
    device: torch.device,
    rounds: int = 8,
    replays_per_round: int = 16,
    prewarm_replays: int = 12,
) -> dict[str, float]:
    """Capture each variant (which runs `copies_per_replay` cold-DRAM weight
    copies in a loop) on the SAME CUDA stream and shared `graph_pool_handle()`,
    warm up GPU/memory boost clocks, and measure an EVEN number of interleaved
    alternating rounds, returning median microseconds per single GEMV call.

    Sharing the stream and graph pool with identical output-tensor lifetimes
    guarantees that identical reference and default paths write to the exact
    same distinct output addresses (no single-buffer aliasing or private-pool
    segment bias)."""
    assert rounds > 0 and rounds % 2 == 0, f"rounds must be positive even, got {rounds}"
    st = torch.cuda.Stream(device=device)
    pool = torch.cuda.graph_pool_handle()
    graphs: dict[str, torch.cuda.CUDAGraph] = {}
    for name, fn in variants.items():
        with torch.cuda.stream(st):
            fn()
        torch.cuda.synchronize(device)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(st):
            with torch.cuda.graph(g, pool=pool, stream=st):
                fn()
        torch.cuda.synchronize(device)
        graphs[name] = g

    names = list(graphs.keys())
    with torch.cuda.stream(st):
        for _ in range(prewarm_replays):
            for name in names:
                graphs[name].replay()
    torch.cuda.synchronize(device)

    samples: dict[str, list[float]] = {n: [] for n in names}
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    for r in range(rounds):
        order = names if (r % 2 == 0) else list(reversed(names))
        for name in order:
            g = graphs[name]
            with torch.cuda.stream(st):
                e0.record(st)
                for _ in range(replays_per_round):
                    g.replay()
                e1.record(st)
            torch.cuda.synchronize(device)
            total_us = e0.elapsed_time(e1) * 1000.0
            samples[name].append(total_us / (replays_per_round * copies_per_replay))

    del graphs, pool
    return {n: statistics.median(v) for n, v in samples.items()}


def run_1gpu_gemv_7ab3bf3_regression_bench(
    device: torch.device,
    failures: list[str],
    ms: tuple[int, ...],
) -> None:
    """Cold-DRAM (>=64 MB rotating weight sets) interleaved CUDA-graph timing
    comparing the exact 7ab3bf3 kernels vs the new default path vs the new
    subset / strided-X / fused-add kernels on live TP8 shapes at M=1, 5, 6.

    Flags any default-path regression > 1.0 us as a failure."""
    f0 = len(failures)
    bench_ms = [m for m in (1, 5, 6) if m in ms]
    if not bench_ms:
        bench_ms = [m for m in ms if 1 <= m <= 8][:3]
    if not bench_ms:
        return

    assert warmup_sm121_bf16_gemv(), "SM121 BF16 GEMV library unavailable"
    assert warmup_sm121_bf16_packed_gemv(), "SM121 BF16 packed GEMV library unavailable"
    ref_gemv_lib, ref_packed_lib, proof_note = _load_7ab3bf3_reference_libs(failures)
    print(
        f"\n=== Section 1D: 1-GPU Cold-DRAM Timing vs 7ab3bf3 Baseline "
        f"(M={bench_ms}, {proof_note}) ===",
        flush=True,
    )

    sim_rank = 3
    sim_tp = 8
    max_default_regression_us = 1.0

    # ------------------------------------------------------------------
    # 1) Plain mode=1 shapes + live auto shapes: shared.w1, up_proj,
    #    shared.w2 (plain + exp4), dense.w2 (exp4), wqkv_gate (plain + exp4).
    # ------------------------------------------------------------------
    with _env_override(
        {
            "VLLM_MISTRAL5_SM121_BF16_DECODE": "1",
            "VLLM_MISTRAL5_SM121_BF16_TP8_TUNE": "1",
            "VLLM_MISTRAL5_SM121_BF16_LOSSLESS_PACK": "auto",
        }
    ):
        # A. shared.w1 (896 x 5632, BF16 out; auto selects plain)
        n, k, n_copies = 896, HIDDEN, 8  # 8 x 10.1 MB = 80.7 MB cold DRAM
        g = torch.Generator(device="cpu").manual_seed(7101)
        ws = [
            (torch.randn(n, k, generator=g, dtype=torch.bfloat16) * (k**-0.5)).to(device)
            for _ in range(n_copies)
        ]
        clear_packed_cache()
        for w in ws:
            maybe_pack_bf16_weight(w, prefix="bench.shared.w1")
        for idx_m, m in enumerate(bench_ms):
            x = (torch.randn(m, k, generator=g, dtype=torch.bfloat16) * 0.5).to(device)

            def _run_ref_sh_w1():
                sp = torch.cuda.current_stream(device).cuda_stream
                outs = []
                for w_i in ws:
                    y_i = torch.empty((m, n), dtype=torch.bfloat16, device=device)
                    rc = ref_gemv_lib.sm121_launch_bf16_gemv_v2(
                        m, n, k, 0, 1, x.data_ptr(), w_i.data_ptr(), y_i.data_ptr(), sp
                    )
                    assert rc == 0
                    outs.append(y_i)
                return outs

            def _run_def_sh_w1():
                outs = []
                for w_i in ws:
                    outs.append(torch.ops.vllm.ml5_sm121_bf16_gemv(x, w_i, False))
                return outs

            # Bit-exactness check
            ys_ref = _run_ref_sh_w1()
            ys_def = _run_def_sh_w1()
            db, _, _ = _diff_bits(ys_def[0], ys_ref[0])
            del ys_ref, ys_def
            if db != 0:
                failures.append(f"1D[shared.w1 M={m}] default != 7ab3bf3: {db}b")

            t = _time_cold_variants_us(
                {"ref": _run_ref_sh_w1, "def": _run_def_sh_w1, "ref2": _run_ref_sh_w1},
                copies_per_replay=n_copies,
                device=device,
                prewarm_replays=24 if idx_m == 0 else 12,
            )
            delta = t["def"] - t["ref"]
            self_noise = t["ref2"] - t["ref"]
            if delta > max_default_regression_us:
                failures.append(
                    f"1D[shared.w1 M={m}] default regressed +{delta:.2f}us "
                    f"(ref={t['ref']:.2f}us def={t['def']:.2f}us ref2={t['ref2']:.2f}us)"
                )
            print(
                f"  shared.w1  896x5632  plain M={m}: 7ab3bf3={t['ref']:5.2f}us "
                f"new_def={t['def']:5.2f}us (delta={delta:+5.2f}us, "
                f"ref2_noise={self_noise:+5.2f}us)",
                flush=True,
            )
        del ws
        clear_packed_cache()

        # B. up_proj shard (5632 x 192, FP32 out; auto skips packing K<256 -> plain)
        n, k, n_copies = HIDDEN, 192, 32  # 32 x 2.16 MB = 69.2 MB cold DRAM
        slice_cols = n // sim_tp
        own_start = sim_rank * slice_cols
        peer_cols = n - slice_cols
        col_off = sim_rank * k
        ws = [
            (torch.randn(n, k, generator=g, dtype=torch.bfloat16) * (k**-0.5)).to(device)
            for _ in range(n_copies)
        ]
        for m in bench_ms:
            x_full = (torch.randn(m, LATENT, generator=g, dtype=torch.bfloat16) * 0.5).to(device)
            x_contig = x_full[:, col_off : col_off + k].contiguous()
            ys_acc = [torch.zeros((m, n), dtype=torch.float32, device=device) for _ in range(n_copies)]

            def _run_ref_up_gemv_only():
                sp = torch.cuda.current_stream(device).cuda_stream
                outs = []
                for w_i in ws:
                    y_i = torch.empty((m, n), dtype=torch.float32, device=device)
                    rc = ref_gemv_lib.sm121_launch_bf16_gemv_v2(
                        m, n, k, 1, 1, x_contig.data_ptr(), w_i.data_ptr(), y_i.data_ptr(), sp
                    )
                    assert rc == 0
                    outs.append(y_i)
                return outs

            def _run_ref_up_e2e():
                sp = torch.cuda.current_stream(device).cuda_stream
                outs = []
                for w_i, a_i in zip(ws, ys_acc):
                    xc = x_full[:, col_off : col_off + k].contiguous()
                    y_i = torch.empty((m, n), dtype=torch.float32, device=device)
                    rc = ref_gemv_lib.sm121_launch_bf16_gemv_v2(
                        m, n, k, 1, 1, xc.data_ptr(), w_i.data_ptr(), y_i.data_ptr(), sp
                    )
                    assert rc == 0
                    a_i.add_(y_i)
                    outs.append(y_i)
                return outs

            def _run_def_up():
                outs = []
                for w_i in ws:
                    outs.append(torch.ops.vllm.ml5_sm121_bf16_gemv(x_contig, w_i, True))
                return outs

            def _run_strided_up():
                outs = []
                for w_i in ws:
                    outs.append(
                        torch.ops.vllm.ml5_sm121_bf16_gemv_strided(x_full, w_i, True, col_off)
                    )
                return outs

            def _run_fused_up():
                for w_i, a_i in zip(ws, ys_acc):
                    torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                        x_full, w_i, a_i, True, 0, n, n, 0, True, None, col_off
                    )

            def _run_sub_p7_up():
                for w_i, a_i in zip(ws, ys_acc):
                    torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                        x_full, w_i, a_i, True, 0, peer_cols, own_start, slice_cols, True, None, col_off
                    )

            def _run_sub_o1_up():
                for w_i, a_i in zip(ws, ys_acc):
                    torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                        x_full, w_i, a_i, True, own_start, slice_cols, n, 0, True, None, col_off
                    )

            ys_ref = _run_ref_up_gemv_only()
            ys_def = _run_def_up()
            db, _, _ = _diff_bits(ys_def[0], ys_ref[0])
            del ys_ref, ys_def
            if db != 0:
                failures.append(f"1D[up_proj M={m}] default != 7ab3bf3: {db}b")

            t = _time_cold_variants_us(
                {
                    "ref_e2e": _run_ref_up_e2e,
                    "ref_gemv": _run_ref_up_gemv_only,
                    "def": _run_def_up,
                    "strided": _run_strided_up,
                    "fused": _run_fused_up,
                    "sub_p7": _run_sub_p7_up,
                    "sub_o1": _run_sub_o1_up,
                },
                copies_per_replay=n_copies,
                device=device,
            )
            delta = t["def"] - t["ref_gemv"]
            if delta > max_default_regression_us:
                failures.append(
                    f"1D[up_proj M={m}] default regressed +{delta:.2f}us "
                    f"(ref={t['ref_gemv']:.2f}us def={t['def']:.2f}us)"
                )
            print(
                f"  up_proj    5632x192  plain M={m}: 7ab3bf3={t['ref_gemv']:5.2f}us "
                f"new_def={t['def']:5.2f}us (d={delta:+5.2f}us) | "
                f"e2e(cpy+gemv+add)={t['ref_e2e']:5.2f}us strided={t['strided']:5.2f}us "
                f"fused={t['fused']:5.2f}us p7/8={t['sub_p7']:5.2f}us o1/8={t['sub_o1']:5.2f}us",
                flush=True,
            )
        del ws
        clear_packed_cache()

        # C. shared.w2 (5632 x 896, FP32 out) — BOTH plain AND auto (exp4)
        n, k, n_copies = HIDDEN, 896, 8  # 8 x 10.1 MB = 80.7 MB cold DRAM
        slice_cols = n // sim_tp
        own_start = sim_rank * slice_cols
        peer_cols = n - slice_cols
        ws = [
            (torch.randn(n, k, generator=g, dtype=torch.bfloat16) * (k**-0.5)).to(device)
            for _ in range(n_copies)
        ]
        for pack_tag in ("0", "auto"):
            clear_packed_cache()
            with _env_override({"VLLM_MISTRAL5_SM121_BF16_LOSSLESS_PACK": pack_tag}):
                pks = (
                    [maybe_pack_bf16_weight(w, prefix="bench.shared.w2") for w in ws]
                    if pack_tag == "auto"
                    else [None] * n_copies
                )
                for m in bench_ms:
                    x = (torch.randn(m, k, generator=g, dtype=torch.bfloat16) * 0.5).to(device)
                    ys_sub = [torch.empty((m, n), dtype=torch.float32, device=device) for _ in range(n_copies)]

                    def _run_ref_sh_w2():
                        sp = torch.cuda.current_stream(device).cuda_stream
                        outs = []
                        for w_i, pk_i in zip(ws, pks):
                            y_i = torch.empty((m, n), dtype=torch.float32, device=device)
                            if pk_i is not None and pk_i.mode == "exp4":
                                rc = ref_packed_lib.sm121_launch_bf16_exp4_gemv(
                                    m, n, k, 1, x.data_ptr(),
                                    pk_i.sm.data_ptr(), pk_i.exp_codes.data_ptr(), pk_i.pal.data_ptr(),
                                    pk_i.exc_off.data_ptr(), pk_i.exc_meta.data_ptr(), pk_i.exc_val.data_ptr(),
                                    y_i.data_ptr(), sp,
                                )
                            elif pk_i is not None and pk_i.mode == "exp3":
                                rc = ref_packed_lib.sm121_launch_bf16_exp3_gemv(
                                    m, n, k, 1, x.data_ptr(),
                                    pk_i.sm.data_ptr(), pk_i.exp_codes.data_ptr(), pk_i.pal.data_ptr(),
                                    pk_i.esc_warp_off.data_ptr(), pk_i.esc_exp.data_ptr(),
                                    y_i.data_ptr(), sp,
                                )
                            else:
                                rc = ref_gemv_lib.sm121_launch_bf16_gemv_v2(
                                    m, n, k, 1, 1, x.data_ptr(), w_i.data_ptr(), y_i.data_ptr(), sp
                                )
                            assert rc == 0
                            outs.append(y_i)
                        return outs

                    def _run_def_sh_w2():
                        outs = []
                        for w_i in ws:
                            outs.append(torch.ops.vllm.ml5_sm121_bf16_gemv(x, w_i, True))
                        return outs

                    def _run_sub_p7_sh_w2():
                        for w_i, y_i in zip(ws, ys_sub):
                            torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                                x, w_i, y_i, True, 0, peer_cols, own_start, slice_cols, False, None, 0
                            )

                    def _run_sub_o1_sh_w2():
                        for w_i, y_i in zip(ws, ys_sub):
                            torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                                x, w_i, y_i, True, own_start, slice_cols, n, 0, False, None, 0
                            )

                    ys_ref = _run_ref_sh_w2()
                    ys_def = _run_def_sh_w2()
                    db, _, _ = _diff_bits(ys_def[0], ys_ref[0])
                    if db != 0:
                        failures.append(f"1D[shared.w2 pack={pack_tag} M={m}] default != 7ab3bf3: {db}b")
                    _run_sub_p7_sh_w2()
                    _run_sub_o1_sh_w2()
                    db_s, _, _ = _diff_bits(ys_sub[0], ys_ref[0])
                    del ys_ref, ys_def
                    if db_s != 0:
                        failures.append(f"1D[shared.w2 pack={pack_tag} M={m}] subset != 7ab3bf3: {db_s}b")

                    t = _time_cold_variants_us(
                        {
                            "ref": _run_ref_sh_w2,
                            "def": _run_def_sh_w2,
                            "sub_p7": _run_sub_p7_sh_w2,
                            "sub_o1": _run_sub_o1_sh_w2,
                        },
                        copies_per_replay=n_copies,
                        device=device,
                    )
                    delta = t["def"] - t["ref"]
                    if delta > max_default_regression_us:
                        failures.append(
                            f"1D[shared.w2 pack={pack_tag} M={m}] default regressed +{delta:.2f}us "
                            f"(ref={t['ref']:.2f}us def={t['def']:.2f}us)"
                        )
                    fmt = pks[0].mode if pks[0] is not None else "plain"
                    print(
                        f"  shared.w2  5632x896  {fmt:5s} M={m}: 7ab3bf3={t['ref']:5.2f}us "
                        f"new_def={t['def']:5.2f}us (d={delta:+5.2f}us) | "
                        f"p7/8={t['sub_p7']:5.2f}us o1/8={t['sub_o1']:5.2f}us "
                        f"sum={t['sub_p7']+t['sub_o1']:5.2f}us",
                        flush=True,
                    )
        del ws
        clear_packed_cache()

        # D. dense.w2 (5632 x 2816, BF16 out, auto -> exp4), wqkv_gate (1408 x 5632,
        #    BF16 out, auto -> plain), and live TP8 gdp.wqkv (3840 x 5632, auto -> exp4)
        for sname, n, k, n_copies, do_sub in (
            ("dense.w2", HIDDEN, 2816, 3, True),
            ("wqkv_gate", 1408, HIDDEN, 6, False),
            ("gdp.wqkv", 3840, HIDDEN, 3, False),
        ):
            ws = [
                (torch.randn(n, k, generator=g, dtype=torch.bfloat16) * (k**-0.5)).to(device)
                for _ in range(n_copies)
            ]
            clear_packed_cache()
            pks = [maybe_pack_bf16_weight(w, prefix=f"bench.{sname}") for w in ws]
            slice_cols = n // sim_tp
            own_start = sim_rank * slice_cols
            peer_cols = n - slice_cols
            for m in bench_ms:
                x = (torch.randn(m, k, generator=g, dtype=torch.bfloat16) * 0.5).to(device)
                ys_sub = [torch.empty((m, n), dtype=torch.bfloat16, device=device) for _ in range(n_copies)]

                def _run_ref_big():
                    sp = torch.cuda.current_stream(device).cuda_stream
                    outs = []
                    for w_i, pk_i in zip(ws, pks):
                        y_i = torch.empty((m, n), dtype=torch.bfloat16, device=device)
                        if pk_i is not None and pk_i.mode == "exp4":
                            rc = ref_packed_lib.sm121_launch_bf16_exp4_gemv(
                                m, n, k, 0, x.data_ptr(),
                                pk_i.sm.data_ptr(), pk_i.exp_codes.data_ptr(), pk_i.pal.data_ptr(),
                                pk_i.exc_off.data_ptr(), pk_i.exc_meta.data_ptr(), pk_i.exc_val.data_ptr(),
                                y_i.data_ptr(), sp,
                            )
                        elif pk_i is not None and pk_i.mode == "exp3":
                            rc = ref_packed_lib.sm121_launch_bf16_exp3_gemv(
                                m, n, k, 0, x.data_ptr(),
                                pk_i.sm.data_ptr(), pk_i.exp_codes.data_ptr(), pk_i.pal.data_ptr(),
                                pk_i.esc_warp_off.data_ptr(), pk_i.esc_exp.data_ptr(),
                                y_i.data_ptr(), sp,
                            )
                        else:
                            rc = ref_gemv_lib.sm121_launch_bf16_gemv_v2(
                                m, n, k, 0, 1, x.data_ptr(), w_i.data_ptr(), y_i.data_ptr(), sp
                            )
                        assert rc == 0
                        outs.append(y_i)
                    return outs

                def _run_def_big():
                    outs = []
                    for w_i in ws:
                        outs.append(torch.ops.vllm.ml5_sm121_bf16_gemv(x, w_i, False))
                    return outs

                variants: dict[str, Any] = {"ref": _run_ref_big, "def": _run_def_big}
                if do_sub:
                    def _run_sub_p7_big():
                        for w_i, y_i in zip(ws, ys_sub):
                            torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                                x, w_i, y_i, False, 0, peer_cols, own_start, slice_cols, False, None, 0
                            )

                    def _run_sub_o1_big():
                        for w_i, y_i in zip(ws, ys_sub):
                            torch.ops.vllm.ml5_sm121_bf16_gemv_into(
                                x, w_i, y_i, False, own_start, slice_cols, n, 0, False, None, 0
                            )

                    variants["sub_p7"] = _run_sub_p7_big
                    variants["sub_o1"] = _run_sub_o1_big

                ys_ref = _run_ref_big()
                ys_def = _run_def_big()
                db, _, _ = _diff_bits(ys_def[0], ys_ref[0])
                del ys_ref, ys_def
                if db != 0:
                    failures.append(f"1D[{sname} M={m}] default != 7ab3bf3: {db}b")

                t = _time_cold_variants_us(
                    variants,
                    copies_per_replay=n_copies,
                    device=device,
                )
                delta = t["def"] - t["ref"]
                if delta > max_default_regression_us:
                    failures.append(
                        f"1D[{sname} M={m}] default regressed +{delta:.2f}us "
                        f"(ref={t['ref']:.2f}us def={t['def']:.2f}us)"
                    )
                fmt = pks[0].mode if pks[0] is not None else "plain"
                extra = (
                    f" | p7/8={t['sub_p7']:6.2f}us o1/8={t['sub_o1']:5.2f}us "
                    f"sum={t['sub_p7']+t['sub_o1']:6.2f}us"
                    if do_sub
                    else ""
                )
                print(
                    f"  {sname:10s} {n}x{k:<4d} {fmt:5s} M={m}: 7ab3bf3={t['ref']:6.2f}us "
                    f"new_def={t['def']:6.2f}us (d={delta:+5.2f}us){extra}",
                    flush=True,
                )
            del ws
            clear_packed_cache()

    gc.collect()
    torch.cuda.empty_cache()
    new_f = len(failures) - f0
    print(
        f"  Section 1D (1-GPU 7ab3bf3 baseline regression check): "
        f"{'PASS' if new_f == 0 else f'{new_f} failure(s)'}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Section 2: 8-Rank Real-Server-Path Exactness (M=1..24) + Dynamic valid_rows +
#            Interleaved CUDA-Graph Timing
# ---------------------------------------------------------------------------


def run_distributed_8rank_tests(
    tp_rank: int,
    tp_size: int,
    device: torch.device,
    failures: list[str],
    ms: tuple[int, ...],
    skip_bench: bool,
) -> None:
    """Run REAL MistralLarge5DecoderLayer (MoE READ2=1, MoE READ2=0, Dense
    READ2=0) across ALL 8 ranks for EVERY M in ms (default 1..24), both plain
    and auto packing, all 8 flag combos, eager + CUDA graphs + dynamic
    WIDE_VALID_ROWS inside captured M=6 graph."""
    tp_group = get_tp_group()
    cpu_group = tp_group.cpu_group
    hf_cfg = _make_ml5_hf_config()
    weights = _make_deterministic_weights()

    # Test plain and auto packing, PROD_SAFE (MOE_UP_PROJ_OVERLAP=1),
    # ROCE_SPLIT_OVERLAP=1, AND all 3 VLLM_MISTRAL5_MOE_POST_WR_ORDER modes
    # (split_w1, hi_prio, hi_prio_oneshot) combined with FFN_OWN_SLICE_OVERLAP=1.
    matrix_configs = (
        # (cfg_name, pack_mode, up_ovl, roce_split, post_wr_order)
        ("plain", "0", "1", "0", "0"),
        ("auto", "auto", "1", "0", "0"),
        ("auto_splitlat", "auto", "0", "1", "0"),
        ("auto_postwr_split_w1", "auto", "1", "0", "split_w1"),
        ("auto_postwr_hi_prio", "auto", "1", "0", "hi_prio"),
        ("auto_postwr_hi_prio_oneshot", "auto", "1", "0", "hi_prio_oneshot"),
    )

    for cfg_name, pack_mode, up_ovl, roce_split, post_wr_order in matrix_configs:
        is_postwr_cfg = post_wr_order != "0"
        clear_packed_cache()
        vllm_cfg = _make_vllm_config(tp_size=tp_size)
        env = {
            "VLLM_ROCENANTE_ALLREDUCE": "1",
            "VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL": "1",
            "VLLM_ROCENANTE_WIDE_TWO_SHOT": "1",
            "VLLM_ROCENANTE_WIDE_VALID_ROWS": "1",
            "VLLM_MISTRAL5_SM121_BF16_DECODE": "1",
            "VLLM_MISTRAL5_SM121_BF16_TP8_TUNE": "1",
            "VLLM_MISTRAL5_SM121_BF16_LOSSLESS_PACK": pack_mode,
            "VLLM_MISTRAL5_UP_PROJ_SHARD": "1",
            "VLLM_MISTRAL5_MOE_SHARED_OVERLAP": "1",
            "VLLM_MISTRAL5_MOE_UP_PROJ_OVERLAP": up_ovl,
            "VLLM_MISTRAL5_ROCE_SPLIT_OVERLAP": roce_split,
            "VLLM_MISTRAL5_MOE_POST_WR_ORDER": post_wr_order,
            "VLLM_MISTRAL5_UP_PROJ_STRIDED_X": "0",
            "VLLM_MISTRAL5_UP_PROJ_FUSED_ADD": "0",
            "VLLM_MISTRAL5_FFN_OWN_SLICE_OVERLAP": "0",
        }
        with set_current_vllm_config(vllm_cfg), _env_override(env):
            warmup_fused_allreduce_wide_residual(
                hidden_size=HIDDEN, num_streams=NUM_STREAMS, has_mxfp8=False
            )
            moe_r2 = _build_real_decoder_layer(
                vllm_cfg=vllm_cfg,
                hf_cfg=hf_cfg,
                weights=weights,
                tp_rank=tp_rank,
                tp_size=tp_size,
                device=device,
                prefix=f"tp{tp_size}.{cfg_name}.moe_r2",
                is_moe=True,
                read2=True,
                enable_own_slice=False,
            )
            moe_r1 = _build_real_decoder_layer(
                vllm_cfg=vllm_cfg,
                hf_cfg=hf_cfg,
                weights=weights,
                tp_rank=tp_rank,
                tp_size=tp_size,
                device=device,
                prefix=f"tp{tp_size}.{cfg_name}.moe_r1",
                is_moe=True,
                read2=False,
                enable_own_slice=False,
            )
            assert isinstance(moe_r2.mlp, MistralLatentMoE)
            assert isinstance(moe_r1.mlp, MistralLatentMoE)
            expected_pwr = post_wr_order if is_postwr_cfg else None
            if moe_r2.mlp._post_wr_order != expected_pwr:
                failures.append(
                    f"r{tp_rank} 8R[{cfg_name}] expected _post_wr_order={expected_pwr!r}, "
                    f"got {moe_r2.mlp._post_wr_order!r}"
                )
            if is_postwr_cfg and moe_r2.mlp._hi_prio_stream is None:
                failures.append(
                    f"r{tp_rank} 8R[{cfg_name}] expected _hi_prio_stream != None"
                )
            dense_l = (
                None
                if is_postwr_cfg
                else _build_real_decoder_layer(
                    vllm_cfg=vllm_cfg,
                    hf_cfg=hf_cfg,
                    weights=weights,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    device=device,
                    prefix=f"tp{tp_size}.{cfg_name}.dense",
                    is_moe=False,
                    read2=False,
                    enable_own_slice=False,
                )
            )

            # For auto_splitlat, check key decode + fallback M values;
            # for plain, auto, and ALL 3 Post-WR configs, check EVERY M in ms (all M=1..24!).
            cfg_ms = ms if cfg_name != "auto_splitlat" else tuple(
                m for m in ms if m in (1, 3, 5, 6, 8, 12, 16, 20, 24)
            )
            if cfg_name == "auto":
                combos_to_run = ALL_FLAG_COMBOS[1:]
            elif is_postwr_cfg:
                # Include (0,0,0) with Post-WR ON vs pure Post-WR=OFF baseline, plus
                # every own-slice combo (001, 101, 011, 111) and non-own-slice (100, 010).
                combos_to_run = ALL_FLAG_COMBOS
            else:
                combos_to_run = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1))

            for m in cfg_ms:
                gi = torch.Generator(device="cpu").manual_seed(8000 + m)
                streams_in = (torch.randn(m, NUM_STREAMS * HIDDEN, generator=gi, dtype=torch.bfloat16) * 0.25).to(device)
                positions = torch.arange(m, dtype=torch.int64, device=device)
                is_pad = torch.zeros(m, dtype=torch.bool, device=device)

                with set_forward_context(
                    {"tp_layer": object()},
                    vllm_cfg,
                    cudagraph_runtime_mode=CUDAGraphMode.NONE,
                    is_padding=is_pad,
                ), torch.no_grad():
                    # Pure baseline: (0, 0, 0) with _post_wr_order=None so Post-WR +
                    # Own-Slice is verified bit-identical to pure tp8-int baseline!
                    for lay in (moe_r2, moe_r1):
                        assert isinstance(lay.mlp, MistralLatentMoE)
                        lay.mlp._post_wr_order = None
                        lay.mlp._up_proj_strided_x = False
                        lay.mlp._up_proj_fused_add = False
                        lay._ffn_own_slice_overlap = False
                    if dense_l is not None:
                        dense_l._ffn_own_slice_overlap = False

                    ref_m2_s, ref_m2_r = _run_layer_forward(moe_r2, positions, streams_in)
                    run_r1_at_m = (not is_postwr_cfg) or (m in (1, 5, 6, 8, 16, 24))
                    ref_m1_s, ref_m1_r = (
                        _run_layer_forward(moe_r1, positions, streams_in)
                        if run_r1_at_m
                        else (None, None)
                    )
                    ref_dn_s, ref_dn_r = (
                        _run_layer_forward(dense_l, positions, streams_in)
                        if dense_l is not None
                        else (None, None)
                    )

                    # Restore Post-WR mode for this config's test matrix
                    for lay in (moe_r2, moe_r1):
                        assert isinstance(lay.mlp, MistralLatentMoE)
                        lay.mlp._post_wr_order = expected_pwr

                    for s_x, f_add, own_s in combos_to_run:
                        tag = f"8R[{cfg_name} M={m} flags={s_x}{f_add}{own_s}]"
                        # MoE READ2=1 & READ2=0
                        moe_targets = [("MoE_r2", moe_r2, ref_m2_s, ref_m2_r, True)]
                        if run_r1_at_m:
                            moe_targets.append(("MoE_r1", moe_r1, ref_m1_s, ref_m1_r, False))
                        for mtag, lay, ref_s, ref_r, has_r2 in moe_targets:
                            try:
                                assert isinstance(lay.mlp, MistralLatentMoE)
                                lay.mlp._up_proj_strided_x = bool(s_x)
                                lay.mlp._up_proj_fused_add = bool(f_add)
                                lay._ffn_own_slice_overlap = bool(own_s)
                                lay._ffn_own_slice_tp_rank = tp_rank if own_s else 0
                                lay._ffn_own_slice_tp_size = tp_size if own_s else 1

                                got_s, got_r = _run_layer_forward(lay, positions, streams_in)
                                db_s, _, _ = _diff_bits(got_s, ref_s)
                                db_r0, _, _ = _diff_bits(got_r[0][0], ref_r[0][0])
                                db_r1 = (
                                    _diff_bits(got_r[1][0], ref_r[1][0])[0]
                                    if has_r2
                                    else 0
                                )
                                if db_s or db_r0 or db_r1:
                                    failures.append(
                                        f"r{tp_rank} {tag} {mtag} eager diff_bits: "
                                        f"s={db_s} r0={db_r0} r1={db_r1}"
                                    )
                                # CUDA graph check for decode M<=8:
                                # - auto: (1,1,1) for all M=1..8
                                # - auto_postwr_*: BOTH (0,0,1) (exercises hi_stream
                                #   up_proj PEER 7/8 fork) AND (1,1,1) (exercises
                                #   fused add_out PEER 7/8) at M in (1, 5, 6, 8)
                                run_cg = (
                                    (m <= 8 and (s_x, f_add, own_s) == (1, 1, 1) and cfg_name == "auto")
                                    or (
                                        is_postwr_cfg
                                        and has_r2
                                        and m in (1, 5, 6, 8)
                                        and (s_x, f_add, own_s) in ((0, 0, 1), (1, 1, 1))
                                    )
                                )
                                if run_cg:
                                    s_buf = streams_in.clone()
                                    p_buf = positions.clone()
                                    cg_s, cg_r = _capture_and_replay(
                                        lambda _l=lay, _p=p_buf, _s=s_buf: _run_layer_forward(_l, _p, _s),
                                        device,
                                    )
                                    db_cs, _, _ = _diff_bits(cg_s, ref_s)
                                    db_cr0, _, _ = _diff_bits(cg_r[0][0], ref_r[0][0])
                                    db_cr1 = (
                                        _diff_bits(cg_r[1][0], ref_r[1][0])[0]
                                        if has_r2
                                        else 0
                                    )
                                    if db_cs or db_cr0 or db_cr1:
                                        failures.append(
                                            f"r{tp_rank} {tag} {mtag} CG diff_bits: "
                                            f"s={db_cs} r0={db_cr0} r1={db_cr1}"
                                        )
                                # Cross-rank bit-equality check vs rank 0
                                if (
                                    (s_x, f_add, own_s) in ((0, 0, 1), (1, 1, 1))
                                    and m in (1, 6, 8, 16, 24)
                                ):
                                    r0_s = got_s.clone()
                                    dist.broadcast(r0_s, src=0)
                                    db_xr, _, _ = _diff_bits(got_s, r0_s)
                                    if db_xr != 0:
                                        failures.append(
                                            f"r{tp_rank} {tag} {mtag} cross-rank diff vs r0: {db_xr}b"
                                        )
                            except Exception as exc:
                                failures.append(f"r{tp_rank} {tag} {mtag} EXC: {exc}")

                        # Dense FFN (opt-in via VLLM_MISTRAL5_FFN_OWN_SLICE_DENSE=1;
                        # verify opt-in path stays 0-bit identical across all M=1..24)
                        if dense_l is not None and (s_x, f_add, own_s) == (0, 0, 1):
                            try:
                                dense_l._ffn_own_slice_overlap = True
                                dense_l._ffn_own_slice_dense = True
                                dense_l._ffn_own_slice_tp_rank = tp_rank
                                dense_l._ffn_own_slice_tp_size = tp_size
                                got_ds, got_dr = _run_layer_forward(dense_l, positions, streams_in)
                                db_s, _, _ = _diff_bits(got_ds, ref_dn_s)
                                db_r0, _, _ = _diff_bits(got_dr[0][0], ref_dn_r[0][0])
                                if db_s or db_r0:
                                    failures.append(
                                        f"r{tp_rank} {tag} Dense eager diff_bits: s={db_s} r0={db_r0}"
                                    )
                                if m <= 8 and cfg_name == "auto":
                                    s_buf = streams_in.clone()
                                    p_buf = positions.clone()
                                    cg_s, cg_r = _capture_and_replay(
                                        lambda _l=dense_l, _p=p_buf, _s=s_buf: _run_layer_forward(_l, _p, _s),
                                        device,
                                    )
                                    db_cs, _, _ = _diff_bits(cg_s, ref_dn_s)
                                    db_cr0, _, _ = _diff_bits(cg_r[0][0], ref_dn_r[0][0])
                                    if db_cs or db_cr0:
                                        failures.append(
                                            f"r{tp_rank} {tag} Dense CG diff_bits: s={db_cs} r0={db_cr0}"
                                        )
                            except Exception as exc:
                                failures.append(f"r{tp_rank} {tag} Dense EXC: {exc}")

            # Dynamic WIDE_VALID_ROWS inside ONE captured M=6 CUDA graph
            # (critical regression check: valid_rows=1,2,3 < 45 KiB must NEVER
            # fall back to 1-shot inside K1 and read uncomputed own 1/8!).
            if (cfg_name == "auto" or is_postwr_cfg) and 6 in ms:
                m_vr = 6
                gi = torch.Generator(device="cpu").manual_seed(9999)
                streams_vr = (torch.randn(m_vr, NUM_STREAMS * HIDDEN, generator=gi, dtype=torch.bfloat16) * 0.25).to(device)
                pos_vr = torch.arange(m_vr, dtype=torch.int64, device=device)
                pad_vr = torch.zeros(m_vr, dtype=torch.bool, device=device)

                dev_comm = getattr(tp_group, "device_communicator", None)
                roce_comm = getattr(dev_comm, "roce_ar_comm", None) if dev_comm is not None else None
                use_roce = roce_comm is not None and not roce_comm.disabled

                dyn_targets: list[tuple[str, MistralLarge5DecoderLayer, bool]] = [
                    ("MoE_r2", moe_r2, True),
                ]
                if dense_l is not None:
                    dyn_targets.append(("Dense", dense_l, False))

                for vtag, lay, has_r2 in dyn_targets:
                    try:
                        if isinstance(lay.mlp, MistralLatentMoE):
                            lay.mlp._post_wr_order = expected_pwr
                            lay.mlp._up_proj_strided_x = True
                            lay.mlp._up_proj_fused_add = True
                        lay._ffn_own_slice_overlap = True
                        lay._ffn_own_slice_dense = not isinstance(lay.mlp, MistralLatentMoE)
                        lay._ffn_own_slice_tp_rank = tp_rank
                        lay._ffn_own_slice_tp_size = tp_size

                        st_cap = torch.cuda.Stream(device=device)
                        with set_forward_context(
                            {"tp_layer": object()},
                            vllm_cfg,
                            cudagraph_runtime_mode=CUDAGraphMode.NONE,
                            is_padding=pad_vr,
                        ), torch.no_grad():
                            with torch.cuda.stream(st_cap):
                                _run_layer_forward(lay, pos_vr, streams_vr)
                            torch.cuda.synchronize(device)
                            dist.barrier(group=cpu_group)
                            cg_vr = torch.cuda.CUDAGraph()
                            cap_ctx = roce_comm.capture(st_cap) if use_roce else contextlib.nullcontext()
                            with torch.cuda.stream(st_cap), cap_ctx:
                                with torch.cuda.graph(cg_vr, stream=st_cap):
                                    out_vr = _run_layer_forward(lay, pos_vr, streams_vr)
                            torch.cuda.synchronize(device)
                            dist.barrier(group=cpu_group)

                            for vr in (1, 2, 3, 5, 6):
                                pad_vr.zero_()
                                if vr < m_vr:
                                    pad_vr[vr:] = True
                                dist.barrier(group=cpu_group)
                                with torch.cuda.stream(st_cap):
                                    cg_vr.replay()
                                torch.cuda.synchronize(device)
                                got_s, got_r = _clone_tree(out_vr)

                                # Compare valid rows [0:vr] against eager pure baseline (0,0,0, post_wr=None)
                                if isinstance(lay.mlp, MistralLatentMoE):
                                    lay.mlp._post_wr_order = None
                                    lay.mlp._up_proj_strided_x = False
                                    lay.mlp._up_proj_fused_add = False
                                lay._ffn_own_slice_overlap = False
                                ref_s, ref_r = _run_layer_forward(lay, pos_vr, streams_vr)
                                if isinstance(lay.mlp, MistralLatentMoE):
                                    lay.mlp._post_wr_order = expected_pwr
                                    lay.mlp._up_proj_strided_x = True
                                    lay.mlp._up_proj_fused_add = True
                                lay._ffn_own_slice_overlap = True

                                db_vs, _, _ = _diff_bits(got_s[:vr], ref_s[:vr])
                                db_vr0, _, _ = _diff_bits(got_r[0][0][:vr], ref_r[0][0][:vr])
                                db_vr1 = (
                                    _diff_bits(got_r[1][0][:vr], ref_r[1][0][:vr])[0]
                                    if has_r2
                                    else 0
                                )
                                # Dead rows [vr:] must be exact zeros (K3 zero_dead_wide_residual_outputs)
                                dead_nz = 0
                                if vr < m_vr:
                                    dead_nz += int((got_s[vr:] != 0).sum().item())
                                    dead_nz += int((got_r[0][0][vr:] != 0).sum().item())
                                    if has_r2:
                                        dead_nz += int((got_r[1][0][vr:] != 0).sum().item())
                                if db_vs or db_vr0 or db_vr1 or dead_nz:
                                    failures.append(
                                        f"r{tp_rank} 8R[{cfg_name} dyn_vr {vtag} M=6 vr={vr}] "
                                        f"diff_bits: s={db_vs} r0={db_vr0} r1={db_vr1} dead_nz={dead_nz}"
                                    )
                            del cg_vr
                    except Exception as exc:
                        failures.append(f"r{tp_rank} 8R[{cfg_name} dyn_vr {vtag}] EXC: {exc}")

            # Steady-state interleaved CUDA-graph timing on auto AND all 3 Post-WR configs (M=5, 6)
            if (cfg_name == "auto" or is_postwr_cfg) and not skip_bench:
                dev_comm = getattr(tp_group, "device_communicator", None)
                roce_comm = getattr(dev_comm, "roce_ar_comm", None) if dev_comm is not None else None
                use_roce = roce_comm is not None and not roce_comm.disabled
                for bm in (5, 6):
                    if bm not in ms:
                        continue
                    gi = torch.Generator(device="cpu").manual_seed(12000 + bm)
                    streams_b = (torch.randn(bm, NUM_STREAMS * HIDDEN, generator=gi, dtype=torch.bfloat16) * 0.25).to(device)
                    pos_b = torch.arange(bm, dtype=torch.int64, device=device)
                    pad_b = torch.zeros(bm, dtype=torch.bool, device=device)

                    graphs_moe: dict[str, tuple[torch.cuda.CUDAGraph, torch.cuda.Stream]] = {}
                    graphs_dn: dict[str, tuple[torch.cuda.CUDAGraph, torch.cuda.Stream]] = {}
                    with set_forward_context(
                        {"tp_layer": object()},
                        vllm_cfg,
                        cudagraph_runtime_mode=CUDAGraphMode.NONE,
                        is_padding=pad_b,
                    ), torch.no_grad():
                        bench_variants = (
                            (
                                ("base_000", (0, 0, 0)),
                                ("p3_001", (0, 0, 1)),
                                ("p13_101", (1, 0, 1)),
                                ("p123_111", (1, 1, 1)),
                            )
                            if is_postwr_cfg
                            else (
                                ("base_000", (0, 0, 0)),
                                ("p1_100", (1, 0, 0)),
                                ("p12_110", (1, 1, 0)),
                                ("p123_111", (1, 1, 1)),
                            )
                        )
                        for cname, (s_x, f_add, own_s) in bench_variants:
                            assert isinstance(moe_r2.mlp, MistralLatentMoE)
                            moe_r2.mlp._post_wr_order = expected_pwr
                            moe_r2.mlp._up_proj_strided_x = bool(s_x)
                            moe_r2.mlp._up_proj_fused_add = bool(f_add)
                            moe_r2._ffn_own_slice_overlap = bool(own_s)
                            moe_r2._ffn_own_slice_tp_rank = tp_rank if own_s else 0
                            moe_r2._ffn_own_slice_tp_size = tp_size if own_s else 1
                            st = torch.cuda.Stream(device=device)
                            with torch.cuda.stream(st):
                                _run_layer_forward(moe_r2, pos_b, streams_b)
                            torch.cuda.synchronize(device)
                            dist.barrier(group=cpu_group)
                            g = torch.cuda.CUDAGraph()
                            cap_ctx = roce_comm.capture(st) if use_roce else contextlib.nullcontext()
                            with torch.cuda.stream(st), cap_ctx:
                                with torch.cuda.graph(g, stream=st):
                                    _run_layer_forward(moe_r2, pos_b, streams_b)
                            torch.cuda.synchronize(device)
                            graphs_moe[cname] = (g, st)

                        if dense_l is not None:
                            for cname, own_s in (("base_0", 0), ("own_1", 1)):
                                dense_l._ffn_own_slice_overlap = bool(own_s)
                                dense_l._ffn_own_slice_dense = bool(own_s)
                                dense_l._ffn_own_slice_tp_rank = tp_rank if own_s else 0
                                dense_l._ffn_own_slice_tp_size = tp_size if own_s else 1
                                st = torch.cuda.Stream(device=device)
                                with torch.cuda.stream(st):
                                    _run_layer_forward(dense_l, pos_b, streams_b)
                                torch.cuda.synchronize(device)
                                dist.barrier(group=cpu_group)
                                g = torch.cuda.CUDAGraph()
                                cap_ctx = roce_comm.capture(st) if use_roce else contextlib.nullcontext()
                                with torch.cuda.stream(st), cap_ctx:
                                    with torch.cuda.graph(g, stream=st):
                                        _run_layer_forward(dense_l, pos_b, streams_b)
                                torch.cuda.synchronize(device)
                                graphs_dn[cname] = (g, st)

                        t_moe = _time_graphs_interleaved_us(graphs_moe, cpu_group)
                        t_dn = (
                            _time_graphs_interleaved_us(graphs_dn, cpu_group)
                            if graphs_dn
                            else None
                        )
                        if tp_rank == 0:
                            if is_postwr_cfg:
                                best_us = min(
                                    t_moe["p3_001"], t_moe["p13_101"], t_moe["p123_111"]
                                )
                                d_best = t_moe["base_000"] - best_us
                                d_111 = t_moe["base_000"] - t_moe["p123_111"]
                                print(
                                    f"  TIMING [M={bm} {cfg_name}]: "
                                    f"MoE base_000={t_moe['base_000']:.1f}us "
                                    f"p3_001={t_moe['p3_001']:.1f}us "
                                    f"p13_101={t_moe['p13_101']:.1f}us "
                                    f"p123_111={t_moe['p123_111']:.1f}us "
                                    f"(d111={d_111:+.1f}us/layer x36={36*d_111:+.0f}us, "
                                    f"best={d_best:+.1f}us/layer x36={36*d_best:+.0f}us)",
                                    flush=True,
                                )
                            else:
                                assert t_dn is not None
                                d_moe = t_moe["base_000"] - t_moe["p123_111"]
                                d_dn = t_dn["base_0"] - t_dn["own_1"]
                                proj_round = 36.0 * d_moe + 4.0 * d_dn
                                print(
                                    f"  TIMING [M={bm} auto]: "
                                    f"MoE base={t_moe['base_000']:.1f}us p1={t_moe['p1_100']:.1f}us "
                                    f"p12={t_moe['p12_110']:.1f}us p123={t_moe['p123_111']:.1f}us "
                                    f"(delta={d_moe:+.1f}us/layer x36={36*d_moe:+.0f}us) | "
                                    f"Dense base={t_dn['base_0']:.1f}us own={t_dn['own_1']:.1f}us "
                                    f"(delta={d_dn:+.1f}us/layer x4={4*d_dn:+.0f}us) | "
                                    f"PROJECTED ROUND SAVING={proj_round:+.0f}us",
                                    flush=True,
                                )
                        del graphs_moe, graphs_dn

            del moe_r2, moe_r1, dense_l
            gc.collect()
            torch.cuda.empty_cache()

        dist.barrier(group=cpu_group)


# ---------------------------------------------------------------------------
# Section 3: 2-Consecutive-Real-Layer 8-Rank Benchmark & Exactness Check
#            (A2_EARLY_W1=1 + L2_PREFETCH=12MB + MOE_POST_WR_ORDER=hi_prio +
#             live-like plain shared.w2 + real Humming W1 + W2 zero-skip)
# ---------------------------------------------------------------------------


class _SM121LinearModule(nn.Module):
    """Lightweight SM121 BF16 decode linear with real weight + quant_method
    metadata so `MistralLarge5DecoderLayer._prefetch_weight`, `get_input_quant_key`,
    and `sm121_l2_prefetch.prepare_split_prefetch` execute the exact live path."""

    def __init__(
        self,
        out_features: int,
        in_features: int,
        *,
        prefix: str,
        device: torch.device,
        seed: int,
        reduce_results: bool = False,
    ) -> None:
        super().__init__()
        self.reduce_results = reduce_results
        self.requires_unquantized_input = False
        self._input_quant_key = None
        self.quant_method = SimpleNamespace(_use_sm121_bf16_decode=True)
        g = torch.Generator(device="cpu").manual_seed(seed)
        w = (
            torch.randn(out_features, in_features, generator=g, dtype=torch.bfloat16)
            * (in_features**-0.5)
        ).to(device)
        self.weight = nn.Parameter(w.contiguous(), requires_grad=False)
        maybe_pack_bf16_weight(self.weight, prefix=prefix)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        if x.shape[0] <= 8:
            return torch.ops.vllm.ml5_sm121_bf16_gemv(x, self.weight, False), None
        return F.linear(x, self.weight), None


def _build_real_humming_runner_tp8(
    *,
    device: torch.device,
    bias: torch.Tensor,
    layer_name: str,
    seed: int,
):
    """Build the REAL vLLM Humming + NoDPEP + MoERunner stack at exact TP8
    dimensions (`E=512, top_k=10, hidden=1536, inter=896`) with MXFP4 zero-skip
    W2 column-ordered weights staged identically to live server startup."""
    import vllm.model_executor.layers.fused_moe.modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutedScaleMode,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingIndexedExperts,
    )
    from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
        FusedMoEMethodBase,
    )
    from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
        MoEPrepareAndFinalizeNoDPEPModular,
    )
    from vllm.model_executor.layers.fused_moe.router.custom_routing_router import (
        CustomRoutingRouter,
    )
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.model_executor.layers.quantization.utils.humming.moe import (
        convert_to_humming_moe_kernel_format,
        get_humming_moe_quant_config,
        stage_moe_weights_for_humming,
    )
    from vllm.model_executor.layers.quantization.utils.humming.schema import (
        humming_moe_input_schema,
    )
    from vllm.models.mistral.mistral_large5.nvidia.moe import sigmoid_bias_routing
    from vllm.models.mistral.mistral_large5.nvidia.mxfp4_w2_zero_skip import (
        is_moe_w2_zero_skip_enabled,
        repack_mxfp4_w2_to_col,
    )

    torch.manual_seed(seed)
    w13 = torch.randint(
        0,
        256,
        (N_ROUTED_EXPERTS, ROUTED_MOE_INTER_LOCAL, LATENT // 2),
        dtype=torch.uint8,
        device=device,
    )
    w13_s = torch.randint(
        120,
        129,
        (N_ROUTED_EXPERTS, ROUTED_MOE_INTER_LOCAL, LATENT // 32),
        dtype=torch.uint8,
        device=device,
    )
    w2 = torch.randint(
        0,
        256,
        (N_ROUTED_EXPERTS, LATENT, ROUTED_MOE_INTER_LOCAL // 2),
        dtype=torch.uint8,
        device=device,
    )
    w2_s = torch.randint(
        120,
        129,
        (N_ROUTED_EXPERTS, LATENT, ROUTED_MOE_INTER_LOCAL // 32),
        dtype=torch.uint8,
        device=device,
    )

    p_cfg = FusedMoEParallelConfig.make_no_parallel()
    moe_cfg = FusedMoEConfig(
        num_experts=N_ROUTED_EXPERTS,
        experts_per_token=TOP_K,
        hidden_dim=LATENT,
        intermediate_size=ROUTED_MOE_INTER_LOCAL,
        num_local_experts=N_ROUTED_EXPERTS,
        num_logical_experts=N_ROUTED_EXPERTS,
        activation=MoEActivation.CLAMPED_RELU2_NO_MUL,
        device=device,
        routing_method=RoutingMethodType.Custom,
        moe_parallel_config=p_cfg,
        in_dtype=torch.bfloat16,
        router_logits_dtype=torch.float32,
        max_num_tokens=2048,
        moe_backend="humming",
        skip_final_all_reduce=True,
        activation_clamped_relu2_limit=CLAMP_SCALE,
    )

    class _ServerHummingMoEMethod(FusedMoEMethodBase):
        def __init__(self, moe, qcfg, kernel):
            super().__init__(moe)
            self.moe_quant_config = qcfg
            self.moe_kernel = kernel

        def create_weights(self, *args, **kwargs):
            pass

        def get_fused_moe_quant_config(self, layer):
            return self.moe_quant_config

        def apply(
            self,
            layer,
            x,
            topk_weights,
            topk_ids,
            shared_experts,
            shared_experts_input,
        ):
            assert self.moe_kernel is not None
            return self.moe_kernel.apply(
                hidden_states=x,
                w1=layer.w13_weight,
                w2=layer.w2_weight,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=layer.activation,
                global_num_experts=layer.global_num_experts,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
                expert_map=layer.expert_map,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
            )

    class _ServerRoutedExperts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.moe_config = moe_cfg
            self.params_dtype = torch.bfloat16
            self.layer_name = layer_name
            self.expert_map = None
            self.routing_sink = None
            self.apply_router_weight_on_input = False
            self.global_num_experts = N_ROUTED_EXPERTS
            self.activation = MoEActivation.CLAMPED_RELU2_NO_MUL
            self.quant_method: FusedMoEMethodBase | None = None

        def _ensure_moe_quant_config_init(self) -> None:
            return

        def forward_modular(
            self,
            x,
            topk_weights,
            topk_ids,
            shared_experts=None,
            shared_experts_input=None,
        ):
            assert self.quant_method is not None
            return self.quant_method.apply(
                layer=self,
                x=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
            )

    routed_experts = _ServerRoutedExperts()
    if is_moe_w2_zero_skip_enabled():
        w2_col, w2_scale_col = repack_mxfp4_w2_to_col(w2, w2_s, track_stats=False)
        routed_experts._ml5_w2_col = w2_col
        routed_experts._ml5_w2_scale_col = w2_scale_col
    stage_moe_weights_for_humming(routed_experts, w13, w2, w13_s, w2_s)
    humming_cfgs = convert_to_humming_moe_kernel_format(
        routed_experts,
        quant_config={"quant_method": "mxfp4"},
        input_schema=humming_moe_input_schema(None),
        allow_input_schema_fallback=False,
    )
    qcfg = get_humming_moe_quant_config(routed_experts, humming_configs=humming_cfgs)
    experts = HummingIndexedExperts(moe_config=moe_cfg, quant_config=qcfg)
    moe_kernel = mk.FusedMoEKernel(MoEPrepareAndFinalizeNoDPEPModular(), experts)
    routed_experts.quant_method = _ServerHummingMoEMethod(moe_cfg, qcfg, moe_kernel)
    router = CustomRoutingRouter(
        top_k=TOP_K,
        global_num_experts=N_ROUTED_EXPERTS,
        custom_routing_function=partial(
            sigmoid_bias_routing,
            router_biases=bias,
            routed_scale=1.0,
            bias_space="logit",
        ),
        renormalize=True,
    )
    runner = MoERunner(
        layer_name=layer_name,
        moe_config=moe_cfg,
        router=router,
        routed_experts=routed_experts,
        routed_scale_mode=RoutedScaleMode.ROUTER,
    )
    return runner, experts


def _build_live_like_gdp_moe_layer(
    *,
    vllm_cfg: VllmConfig,
    hf_cfg: SimpleNamespace,
    tp_rank: int,
    tp_size: int,
    device: torch.device,
    prefix: str,
    seed: int,
) -> MistralLarge5DecoderLayer:
    """Build ONE live-like GDP+MoE `MistralLarge5DecoderLayer` with:
      - real `MistralGDPAttention` subclass (`wqkv_gate 3840x5632 exp4` L2
        prefetch target, `decay_beta 20x5632`, FP32 recurrence, `o_proj 5632x640 exp4`),
      - real `MistralLatentMoE` (`UP_PROJ_SHARD=1`, `FUSED_GATHER_DOWN_GATE=1`,
        `FUSED_DOWN_GATE_GEMV=1`, live plain `shared.w1/w2`, `MOE_POST_WR_ORDER`),
      - real `HummingIndexedExperts` (`inter=896`, `MOE_W2_ZERO_SKIP=1`),
      - real `_A2EarlyW1Overlap` registered in `_A2_EARLY_W1_REGISTRY`,
      - `_l2_prefetch = True` so `input_reads()` attaches `wqkv_gate.weight`.
    """
    from vllm.models.mistral.mistral_large5.nvidia.gdp import MistralGDPAttention
    from vllm.models.mistral.mistral_large5.nvidia.model import (
        _A2_EARLY_W1_REGISTRY,
        _A2EarlyW1Overlap,
    )
    from vllm.models.mistral.mistral_large5.nvidia.moe import (
        _get_shared_overlap_stream,
    )

    class _LiveLikeGDPAttn(MistralGDPAttention):
        def __init__(self) -> None:
            nn.Module.__init__(self)
            self.wqkv_gate = _SM121LinearModule(
                3840,
                HIDDEN,
                prefix=f"{prefix}.self_attn.wqkv_gate",
                device=device,
                seed=seed + 11,
                reduce_results=False,
            )
            self.o_proj = _SM121LinearModule(
                HIDDEN,
                640,
                prefix=f"{prefix}.self_attn.o_proj",
                device=device,
                seed=seed + 23,
                reduce_results=False,
            )
            g_db = torch.Generator(device="cpu").manual_seed(seed + 37)
            self._w_db = nn.Parameter(
                (torch.randn(20, HIDDEN, generator=g_db, dtype=torch.bfloat16) * (HIDDEN**-0.5))
                .to(device)
                .contiguous(),
                requires_grad=False,
            )

        def forward_after_wqkv_gate(
            self,
            qkv_gate: torch.Tensor,
            hidden_states: torch.Tensor,
            *,
            direct_core: bool = False,
        ) -> torch.Tensor:
            del direct_core
            if hidden_states.shape[0] <= 8:
                db = torch.ops.vllm.ml5_sm121_bf16_gemv(
                    hidden_states, self._w_db, False
                )
            else:
                db = F.linear(hidden_states, self._w_db)
            rec = qkv_gate[:, :640].float()
            gate = torch.sigmoid(db[:, :1].float())
            for _ in range(6):
                rec = rec * gate + 0.01
            out, _ = self.o_proj(rec.to(torch.bfloat16))
            return out

        def forward(
            self,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            *,
            qkv_gate_input: Any = None,
        ) -> torch.Tensor:
            del positions
            x_in = hidden_states if qkv_gate_input is None else qkv_gate_input
            qkv_gate, _ = self.wqkv_gate(x_in)
            return self.forward_after_wqkv_gate(qkv_gate, hidden_states)

    layer = object.__new__(MistralLarge5DecoderLayer)
    nn.Module.__init__(layer)
    layer.hidden_size = HIDDEN
    layer.fuse_wide_ar = tp_size > 1
    layer.routed_moe_overlap = None
    layer.sp_residual_local_prologue = None
    layer._l2_prefetch = True
    layer._mixer_wr_split_max_tokens = 32
    layer._fused_gather_down_gate = tp_size > 1
    layer._decode_split_ag_mixer_overlap = tp_size > 1
    layer._a1_schedule_overlap = None
    layer._mixer_wr_split_overlap = False
    layer._mixer_ar_overlap = None
    layer._ffn_own_slice_overlap = False
    layer._ffn_own_slice_tp_rank = 0
    layer._ffn_own_slice_tp_size = 1
    layer._ffn_own_slice_dense = False
    layer._record_dense_w2_sparsity = False
    layer._dense_w2_tag = ""

    with _default_dtype(torch.bfloat16), torch.device(device):
        layer.input_layernorm = RMSNorm(HIDDEN, eps=RMS_EPS)
        layer.attention_wide_residual = WideResidualConnection(NUM_STREAMS, MAX_FORGET)
        layer.post_attention_layernorm = RMSNorm(HIDDEN, eps=RMS_EPS)
        layer.ffn_wide_residual = WideResidualConnection(NUM_STREAMS, MAX_FORGET)
        layer.mlp = MistralLatentMoE(
            vllm_config=vllm_cfg,
            config=hf_cfg,
            prefix=f"{prefix}.mlp",
            reduce_results=not layer.fuse_wide_ar,
        )
    layer.self_attn = _LiveLikeGDPAttn()  # type: ignore[assignment]

    g_w = torch.Generator(device="cpu").manual_seed(seed + 100)
    assert isinstance(layer.mlp, MistralLatentMoE)
    bias = (
        torch.randn(N_ROUTED_EXPERTS, generator=g_w, dtype=torch.float32) * 0.05
    ).to(device)
    # MistralLatentMoE registered its own runner under this name; the test replaces it.
    ctx = vllm_cfg.compilation_config
    ctx.static_forward_context.pop(f"{prefix}.mlp.experts", None)
    if f"{prefix}.mlp.experts" in ctx.static_all_moe_layers:
        ctx.static_all_moe_layers.remove(f"{prefix}.mlp.experts")
    runner, experts = _build_real_humming_runner_tp8(
        device=device,
        bias=bias,
        layer_name=f"{prefix}.mlp.experts",
        seed=seed + 200 + tp_rank * 17,
    )
    layer.mlp.experts = runner  # type: ignore[assignment]
    layer._test_humming_experts = experts
    gc.collect()

    w_gate = (
        torch.randn(N_ROUTED_EXPERTS, HIDDEN, generator=g_w, dtype=torch.bfloat16)
        * (HIDDEN**-0.5)
    )
    w_down = (
        torch.randn(LATENT, HIDDEN, generator=g_w, dtype=torch.bfloat16)
        * (HIDDEN**-0.5)
    )
    w_up = (
        torch.randn(HIDDEN, LATENT, generator=g_w, dtype=torch.bfloat16)
        * (LATENT**-0.5)
    )
    w_sh1 = (
        torch.randn(SHARED_INTER, HIDDEN, generator=g_w, dtype=torch.bfloat16)
        * (HIDDEN**-0.5)
    )
    w_sh2 = (
        torch.randn(HIDDEN, SHARED_INTER, generator=g_w, dtype=torch.bfloat16)
        * (SHARED_INTER**-0.5)
    )
    layer.mlp.gate.weight.weight_loader(
        layer.mlp.gate.weight, w_gate.to(layer.mlp.gate.weight.dtype)
    )
    if layer.mlp.router_biases is not None:
        layer.mlp.router_biases.data.copy_(bias)
    layer.mlp.routed_expert_down_proj.weight.weight_loader(
        layer.mlp.routed_expert_down_proj.weight, w_down
    )
    layer.mlp.routed_expert_up_proj.weight.weight_loader(
        layer.mlp.routed_expert_up_proj.weight, w_up
    )
    layer.mlp.shared_experts.w1.weight.weight_loader(
        layer.mlp.shared_experts.w1.weight, w_sh1
    )
    layer.mlp.shared_experts.w2.weight.weight_loader(
        layer.mlp.shared_experts.w2.weight, w_sh2
    )
    layer.mlp.routed_expert_norm.weight.data.copy_(
        (torch.randn(LATENT, generator=g_w, dtype=torch.bfloat16) * 0.1 + 1.0).to(device)
    )
    if layer.mlp.shortcut_norm is not None:
        layer.mlp.shortcut_norm.weight.data.copy_(
            (torch.randn(HIDDEN, generator=g_w, dtype=torch.bfloat16) * 0.1 + 1.0).to(device)
        )
    _finalize_module_weights(layer.mlp)

    for mod in (layer.attention_wide_residual, layer.ffn_wide_residual):
        mod.write_logit.data.copy_(torch.randn(NUM_STREAMS, generator=g_w).to(device) * 0.25)
        mod.retention_logit.data.copy_(torch.randn(NUM_STREAMS, generator=g_w).to(device) * 0.25)
        mod.read_logit.data.copy_(torch.randn(NUM_STREAMS, generator=g_w).to(device) * 0.25)
    if layer.mlp.shortcut_wide_residual is not None:
        layer.mlp.shortcut_wide_residual.read_logit.data.copy_(
            torch.randn(NUM_STREAMS, generator=g_w).to(device) * 0.25
        )
    for ln in (layer.input_layernorm, layer.post_attention_layernorm):
        ln.weight.data.copy_(
            (torch.randn(HIDDEN, generator=g_w, dtype=torch.bfloat16) * 0.1 + 1.0).to(device)
        )

    a2_key = f"{prefix}.a2_early_w1.{id(layer)}"
    layer._a2_early_w1 = _A2EarlyW1Overlap(
        self_attn=layer.self_attn,
        mlp=layer.mlp,
        side_stream=_get_shared_overlap_stream(),
        max_tokens=32,
        top_k=TOP_K,
        key=a2_key,
        enable_gdp_early_w1=True,
        enable_dsa_early_w1=False,
    )
    _A2_EARLY_W1_REGISTRY[a2_key] = layer._a2_early_w1
    return layer


def _run_2layer_chain(
    layer0: MistralLarge5DecoderLayer,
    layer1: MistralLarge5DecoderLayer,
    positions: torch.Tensor,
    streams_in: torch.Tensor,
) -> tuple[torch.Tensor, tuple[Any, ...]]:
    _, bi0 = wide_reads(streams_in, layer0.input_reads())
    s1, bi1 = layer0.forward(positions, streams_in, bi0)
    assert bi1 is not None
    s2, bi2 = layer1.forward(positions, s1, bi1)
    assert bi2 is not None
    return s2, bi2


def run_2layer_a2_l2p_bench(
    tp_rank: int,
    tp_size: int,
    device: torch.device,
    failures: list[str],
    ms: tuple[int, ...],
    skip_bench: bool,
) -> None:
    """Two consecutive REAL GDP+MoE layers on 8 Sparks with:
      - VLLM_MISTRAL5_DECODE_A2_EARLY_W1=1 (real Humming W1 || GDP tail,
        then wr_start -> real MXFP4 W2 zero-skip -> wr_finish),
      - VLLM_MISTRAL5_L2_PREFETCH=1, VLLM_MISTRAL5_L2_PREFETCH_MB=12
        (~184 MB working set across 2 layers = 7.7x GB10 24 MB L2 -> true cold L2!),
      - live-like plain shared.w2 (`PACK_EXCLUDE=shared_experts.w2`, matching xe-s6),
      - VLLM_MISTRAL5_MOE_POST_WR_ORDER=hi_prio,
      - ablation of late prefetch (40f1f33) vs fixed early prefetch in p1_start,
      - 0-bit exactness check across M in (1, 3, 5, 6) + dynamic valid_rows.
    """
    from vllm.model_executor.layers.fused_moe.ml5_fast_moe_align import (
        warmup_ml5_fast_moe_align,
    )
    from vllm.models.mistral.mistral_large5.nvidia.model import (
        _A2_EARLY_W1_REGISTRY,
    )
    from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_packed_gemv import (
        cached_decode_weight,
    )
    from vllm.models.mistral.mistral_large5.nvidia.sm121_l2_prefetch import (
        prepare_prefetch,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    bench_ms = [m for m in (1, 3, 5, 6) if m in ms]
    if not bench_ms:
        bench_ms = [m for m in ms if 1 <= m <= 8][:4]
    if not bench_ms:
        return

    tp_group = get_tp_group()
    cpu_group = tp_group.cpu_group
    hf_cfg = _make_ml5_hf_config()
    vllm_cfg = _make_vllm_config(tp_size=tp_size)

    env = {
        "VLLM_ROCENANTE_ALLREDUCE": "1",
        "VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL": "1",
        "VLLM_ROCENANTE_WIDE_TWO_SHOT": "1",
        "VLLM_ROCENANTE_WIDE_VALID_ROWS": "1",
        "VLLM_MISTRAL5_SM121_BF16_DECODE": "1",
        "VLLM_MISTRAL5_SM121_BF16_TP8_TUNE": "1",
        "VLLM_MISTRAL5_SM121_BF16_LOSSLESS_PACK": "auto",
        # Match live xe-s6 where shared.w2 runs plain 1row (g=5632 -> 4928+704)
        # while wqkv_gate (3840x5632) and gdp.o_proj (5632x640) run exp4.
        "VLLM_MISTRAL5_SM121_BF16_PACK_EXCLUDE": "shared_experts.w2",
        "VLLM_MISTRAL5_SM121_ROUTER_BF16": "1",
        "VLLM_MISTRAL5_UP_PROJ_SHARD": "1",
        "VLLM_MISTRAL5_FUSED_GATHER_DOWN_GATE": "1",
        "VLLM_MISTRAL5_FUSED_DOWN_GATE_GEMV": "1",
        "VLLM_MISTRAL5_DECODE_SPLIT_AG_MIXER_OVERLAP": "1",
        "VLLM_MISTRAL5_DECODE_A2_EARLY_W1": "1",
        "VLLM_MISTRAL5_HUMMING_PAD_N_128": "1",
        "VLLM_MISTRAL5_MOE_W2_ZERO_SKIP": "1",
        "VLLM_MISTRAL5_MOE_SHARED_OVERLAP": "1",
        "VLLM_MISTRAL5_MOE_UP_PROJ_OVERLAP": "1",
        "VLLM_MISTRAL5_MOE_POST_WR_ORDER": "hi_prio",
        "VLLM_MISTRAL5_L2_PREFETCH": "1",
        "VLLM_MISTRAL5_L2_PREFETCH_MB": "12",
        "VLLM_MISTRAL5_L2_PREFETCH_POST_P1": "0",
        "VLLM_MISTRAL5_FFN_OWN_SLICE_OVERLAP": "1",
        "VLLM_MISTRAL5_FFN_OWN_SLICE_EARLY_PREFETCH": "1",
        "VLLM_MISTRAL5_UP_PROJ_STRIDED_X": "1",
        "VLLM_MISTRAL5_UP_PROJ_FUSED_ADD": "1",
    }

    clear_packed_cache()
    f0 = len(failures)
    with set_current_vllm_config(vllm_cfg), _env_override(env):
        init_workspace_manager(device)
        warmup_ml5_fast_moe_align()
        assert warmup_sm121_bf16_gemv(), "SM121 BF16 GEMV unavailable"
        assert warmup_sm121_bf16_packed_gemv(), "SM121 BF16 packed GEMV unavailable"
        warmup_fused_allreduce_wide_residual(
            hidden_size=HIDDEN, num_streams=NUM_STREAMS, has_mxfp8=False
        )
        pf_ok = prepare_prefetch()
        if not pf_ok:
            failures.append(f"r{tp_rank} Sec3: prepare_prefetch() returned False on SM121")

        layer0 = _build_live_like_gdp_moe_layer(
            vllm_cfg=vllm_cfg,
            hf_cfg=hf_cfg,
            tp_rank=tp_rank,
            tp_size=tp_size,
            device=device,
            prefix="live2l.layers.4",
            seed=2001,
        )
        layer1 = _build_live_like_gdp_moe_layer(
            vllm_cfg=vllm_cfg,
            hf_cfg=hf_cfg,
            tp_rank=tp_rank,
            tp_size=tp_size,
            device=device,
            prefix="live2l.layers.5",
            seed=3001,
        )
        layer0.next_wide_reads = layer1.input_reads
        layer1.next_wide_reads = layer0.input_reads

        # Sanity-check every live path precondition (fail loudly if anything fell back).
        for lname, lay in (("layer0", layer0), ("layer1", layer1)):
            assert isinstance(lay.mlp, MistralLatentMoE)
            if lay._a2_early_w1 is None or lay._a2_early_w1._resolve_humming_ctx() is None:
                failures.append(f"r{tp_rank} Sec3 {lname}: A2 _resolve_humming_ctx() is None")
            if not getattr(lay._test_humming_experts, "_use_w2_zero_skip", False):
                failures.append(f"r{tp_rank} Sec3 {lname}: W2 zero-skip inactive")
            pk_qkv = cached_decode_weight(lay.self_attn.wqkv_gate.weight)
            if pk_qkv is None or pk_qkv.mode != "exp4":
                failures.append(f"r{tp_rank} Sec3 {lname}: wqkv_gate not exp4 ({pk_qkv})")
            pk_sh2 = cached_decode_weight(lay.mlp.shared_experts.w2.weight)
            if pk_sh2 is not None:
                failures.append(f"r{tp_rank} Sec3 {lname}: shared.w2 unexpectedly packed ({pk_sh2.mode})")
            if lay.input_reads()[0].prefetch_weight is not lay.self_attn.wqkv_gate.weight:
                failures.append(f"r{tp_rank} Sec3 {lname}: prefetch_weight not wired")

        # Eager Humming warmup for max_m before CUDA graph capture.
        max_bm = max(bench_ms)
        warm_pad = torch.zeros((max_bm,), dtype=torch.bool, device=device)
        with set_forward_context(
            {"live2l.layers.4": object(), "live2l.layers.5": object()},
            vllm_cfg,
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
            is_padding=warm_pad,
        ), torch.no_grad():
            for lay in (layer0, layer1):
                assert isinstance(lay.mlp, MistralLatentMoE)
                _ = lay.mlp.experts(
                    torch.zeros((max_bm, LATENT), dtype=torch.bfloat16, device=device),
                    torch.zeros((max_bm, N_ROUTED_EXPERTS), dtype=torch.float32, device=device),
                )
        torch.cuda.synchronize(device)
        del warm_pad

        dev_comm = getattr(tp_group, "device_communicator", None)
        roce_comm = getattr(dev_comm, "roce_ar_comm", None) if dev_comm is not None else None
        use_roce = roce_comm is not None and not roce_comm.disabled

        # (variant_name, post_wr, sx, fa, ow, l2p, early_pf)
        variants = (
            ("base_a2_l2p", None, False, False, False, True, True),
            ("hi_base", "hi_prio", False, False, False, True, True),
            ("hi_sx_fa", "hi_prio", True, True, False, True, True),
            ("hi_ow_late_pf", "hi_prio", True, True, True, True, False),
            ("hi_ow_early_pf", "hi_prio", True, True, True, True, True),
            ("no_po_ow_early", None, True, True, True, True, True),
            ("hi_base_nol2p", "hi_prio", False, False, False, False, True),
            ("hi_ow_nol2p", "hi_prio", True, True, True, False, True),
        )

        def _configure_chain(
            post_wr: str | None,
            sx: bool,
            fa: bool,
            ow: bool,
            l2p: bool,
        ) -> None:
            for lay in (layer0, layer1):
                assert isinstance(lay.mlp, MistralLatentMoE)
                lay.mlp._post_wr_order = post_wr
                lay.mlp._up_proj_strided_x = sx
                lay.mlp._up_proj_fused_add = fa
                lay._ffn_own_slice_overlap = ow
                lay._ffn_own_slice_tp_rank = tp_rank if ow else 0
                lay._ffn_own_slice_tp_size = tp_size if ow else 1
                lay._l2_prefetch = l2p

        if tp_rank == 0:
            print(
                f"\n=== Section 3: 2-Consecutive-Real-Layer (GDP+MoE -> GDP+MoE) "
                f"A2_EARLY_W1=1 + L2_PREFETCH=12MB + Live Plain shared.w2 (M={bench_ms}) ===",
                flush=True,
            )

        try:
            for bm in bench_ms:
                gi = torch.Generator(device="cpu").manual_seed(15000 + bm)
                streams_b = (
                    torch.randn(bm, NUM_STREAMS * HIDDEN, generator=gi, dtype=torch.bfloat16)
                    * 0.25
                ).to(device)
                pos_b = torch.arange(bm, dtype=torch.int64, device=device)
                pad_b = torch.zeros(bm, dtype=torch.bool, device=device)

                # Warm Humming intervals for this exact M outside capture
                with set_forward_context(
                    {"live2l.layers.4": object(), "live2l.layers.5": object()},
                    vllm_cfg,
                    cudagraph_runtime_mode=CUDAGraphMode.NONE,
                    is_padding=pad_b,
                ), torch.no_grad():
                    for lay in (layer0, layer1):
                        assert isinstance(lay.mlp, MistralLatentMoE)
                        _ = lay.mlp.experts(
                            torch.zeros((bm, LATENT), dtype=torch.bfloat16, device=device),
                            torch.zeros((bm, N_ROUTED_EXPERTS), dtype=torch.float32, device=device),
                        )
                torch.cuda.synchronize(device)

                graphs: dict[str, tuple[torch.cuda.CUDAGraph, torch.cuda.Stream]] = {}
                graph_outs: dict[str, tuple[torch.Tensor, tuple[Any, ...]]] = {}
                outputs_by_var: dict[str, tuple[torch.Tensor, tuple[Any, ...]]] = {}

                for vname, post_wr, sx, fa, ow, l2p, early_pf in variants:
                    _configure_chain(post_wr, sx, fa, ow, l2p)
                    with _env_override(
                        {
                            "VLLM_MISTRAL5_L2_PREFETCH": "1" if l2p else "0",
                            "VLLM_MISTRAL5_FFN_OWN_SLICE_EARLY_PREFETCH": (
                                "1" if early_pf else "0"
                            ),
                        }
                    ), set_forward_context(
                        {"live2l.layers.4": object(), "live2l.layers.5": object()},
                        vllm_cfg,
                        cudagraph_runtime_mode=CUDAGraphMode.FULL,
                        is_padding=pad_b,
                    ), torch.no_grad():
                        st = torch.cuda.Stream(device=device)
                        with torch.cuda.stream(st):
                            _run_2layer_chain(layer0, layer1, pos_b, streams_b)
                        torch.cuda.synchronize(device)
                        dist.barrier(group=cpu_group)
                        g = torch.cuda.CUDAGraph()
                        cap_ctx = (
                            roce_comm.capture(st)
                            if use_roce
                            else contextlib.nullcontext()
                        )
                        with torch.cuda.stream(st), cap_ctx:
                            with torch.cuda.graph(g, stream=st):
                                out_v = _run_2layer_chain(layer0, layer1, pos_b, streams_b)
                        torch.cuda.synchronize(device)
                        dist.barrier(group=cpu_group)
                        with torch.cuda.stream(st):
                            g.replay()
                        torch.cuda.synchronize(device)
                        if use_roce:
                            roce_comm.check_health()
                        outputs_by_var[vname] = _clone_tree(out_v)
                        graph_outs[vname] = out_v
                        graphs[vname] = (g, st)

                # Exactness: 0 differing bits for EVERY variant vs base_a2_l2p
                ref_s2, ref_bi2 = outputs_by_var["base_a2_l2p"]
                for vname in outputs_by_var:
                    if vname == "base_a2_l2p":
                        continue
                    got_s2, got_bi2 = outputs_by_var[vname]
                    db_s, _, _ = _diff_bits(got_s2, ref_s2)
                    db_r0, _, _ = _diff_bits(got_bi2[0][0], ref_bi2[0][0])
                    db_r1, _, _ = _diff_bits(got_bi2[1][0], ref_bi2[1][0])
                    if db_s or db_r0 or db_r1:
                        failures.append(
                            f"r{tp_rank} Sec3[M={bm} {vname}] diff_bits vs base_a2_l2p: "
                            f"s2={db_s} r0={db_r0} r1={db_r1}"
                        )
                # Cross-rank bit-equality check on fixed path
                fixed_s2 = outputs_by_var["hi_ow_early_pf"][0]
                r0_s2 = fixed_s2.clone()
                dist.broadcast(r0_s2, src=0)
                db_xr, _, _ = _diff_bits(fixed_s2, r0_s2)
                if db_xr != 0:
                    failures.append(
                        f"r{tp_rank} Sec3[M={bm} hi_ow_early_pf] cross-rank diff vs r0: {db_xr}b"
                    )

                # Dynamic WIDE_VALID_ROWS check directly on CAPTURED M=6 graphs
                if bm == 6:
                    g_ref, st_ref = graphs["base_a2_l2p"]
                    g_fix, st_fix = graphs["hi_ow_early_pf"]
                    for vr in (1, 3, 5, 6):
                        pad_b.zero_()
                        if vr < bm:
                            pad_b[vr:] = True
                        dist.barrier(group=cpu_group)
                        with torch.cuda.stream(st_ref):
                            g_ref.replay()
                        torch.cuda.synchronize(device)
                        vr_ref_s2, vr_ref_bi2 = _clone_tree(graph_outs["base_a2_l2p"])
                        dist.barrier(group=cpu_group)
                        with torch.cuda.stream(st_fix):
                            g_fix.replay()
                        torch.cuda.synchronize(device)
                        vr_fix_s2, vr_fix_bi2 = _clone_tree(graph_outs["hi_ow_early_pf"])

                        db_vs, _, _ = _diff_bits(vr_fix_s2[:vr], vr_ref_s2[:vr])
                        db_vr0, _, _ = _diff_bits(vr_fix_bi2[0][0][:vr], vr_ref_bi2[0][0][:vr])
                        db_vr1, _, _ = _diff_bits(vr_fix_bi2[1][0][:vr], vr_ref_bi2[1][0][:vr])
                        dead_nz = 0
                        if vr < bm:
                            dead_nz += int((vr_fix_s2[vr:] != 0).sum().item())
                            dead_nz += int((vr_fix_bi2[0][0][vr:] != 0).sum().item())
                            dead_nz += int((vr_fix_bi2[1][0][vr:] != 0).sum().item())
                        if db_vs or db_vr0 or db_vr1 or dead_nz:
                            failures.append(
                                f"r{tp_rank} Sec3[dyn_vr CG M=6 vr={vr}] diff_bits: "
                                f"s2={db_vs} r0={db_vr0} r1={db_vr1} dead_nz={dead_nz}"
                            )
                    pad_b.zero_()

                if not skip_bench:
                    t_2l = _time_graphs_interleaved_us(
                        graphs, cpu_group, prewarm=20, rounds=3, iters=50
                    )
                    if tp_rank == 0:
                        pl = {k: v / 2.0 for k, v in t_2l.items()}
                        d_tot = pl["base_a2_l2p"] - pl["hi_ow_early_pf"]
                        d_ow_hi = pl["hi_base"] - pl["hi_ow_early_pf"]
                        d_pf_fix = pl["hi_ow_late_pf"] - pl["hi_ow_early_pf"]
                        d_no_po = pl["base_a2_l2p"] - pl["no_po_ow_early"]
                        d_l2p_on = pl["hi_ow_nol2p"] - pl["hi_ow_early_pf"]
                        print(
                            f"  2L-A2+L2P [M={bm}] us/layer: "
                            f"base={pl['base_a2_l2p']:6.1f} | "
                            f"hi={pl['hi_base']:6.1f} "
                            f"hi+sxfa={pl['hi_sx_fa']:6.1f} "
                            f"hi+ow(latePF)={pl['hi_ow_late_pf']:6.1f} "
                            f"hi+ow(earlyPF)={pl['hi_ow_early_pf']:6.1f} | "
                            f"noPO+ow={pl['no_po_ow_early']:6.1f} | "
                            f"noL2P(hi={pl['hi_base_nol2p']:5.1f} ow={pl['hi_ow_nol2p']:5.1f})\n"
                            f"             deltas (x36 MoE): "
                            f"earlyPF_vs_latePF={d_pf_fix:+5.1f}us ({36*d_pf_fix:+5.0f}us) | "
                            f"hi+ow_vs_hi={d_ow_hi:+5.1f}us ({36*d_ow_hi:+5.0f}us) | "
                            f"hi+ow_vs_base={d_tot:+5.1f}us ({36*d_tot:+5.0f}us) | "
                            f"noPO+ow_vs_base={d_no_po:+5.1f}us ({36*d_no_po:+5.0f}us) | "
                            f"L2P_12MB_gain_with_ow={d_l2p_on:+5.1f}us",
                            flush=True,
                        )
                del graphs, graph_outs, outputs_by_var
                gc.collect()
                torch.cuda.empty_cache()
        finally:
            for lay in (layer0, layer1):
                if lay._a2_early_w1 is not None:
                    lay._a2_early_w1.clear_pending()
                    _A2_EARLY_W1_REGISTRY.pop(lay._a2_early_w1.key, None)
            del layer0, layer1
            clear_packed_cache()
            gc.collect()
            torch.cuda.empty_cache()

    dist.barrier(group=cpu_group)
    if tp_rank == 0:
        new_f = len(failures) - f0
        print(
            f"  Section 3 (2-Layer A2_EARLY_W1 + L2_PREFETCH=12MB): "
            f"{'PASS' if new_f == 0 else f'{new_f} failure(s)'}",
            flush=True,
        )


_SYNC_CHECK_OVERLAY_FILES = (
    "model.py",
    "moe.py",
    "all_reduce_wide_residual.py",
    "_roce_wide_residual_ops.py",
    "sm121_bf16_gemv.py",
    "sm121_bf16_packed_gemv.py",
    "sm121_l2_prefetch.py",
)


def _local_code_fingerprint() -> dict[str, str]:
    """Return short SHA-256 digests of this test script and key overlay files."""
    script_path = Path(__file__).resolve()
    nv_dir = Path(_sm121_gemv_mod.__file__).resolve().parent
    fp: dict[str, str] = {
        script_path.name: hashlib.sha256(script_path.read_bytes()).hexdigest()[:12],
    }
    for fname in _SYNC_CHECK_OVERLAY_FILES:
        p = nv_dir / fname
        fp[fname] = (
            hashlib.sha256(p.read_bytes()).hexdigest()[:12]
            if p.is_file()
            else "MISSING"
        )
    return fp


def _format_code_sync_mismatches(
    all_fps: list[dict[str, str]],
) -> list[str]:
    """Return human-readable mismatch descriptions if any rank differs from rank 0."""
    if not all_fps:
        return []
    keys = sorted({k for fp in all_fps for k in fp})
    mismatches: list[str] = []
    for k in keys:
        by_hash: dict[str, list[int]] = {}
        for r, fp in enumerate(all_fps):
            by_hash.setdefault(fp.get(k, "MISSING"), []).append(r)
        if len(by_hash) > 1:
            detail = ", ".join(
                f"{h}:ranks={rs}" for h, rs in sorted(by_hash.items(), key=lambda kv: kv[1][0])
            )
            mismatches.append(f"{k} differs across ranks ({detail})")
    return mismatches


def _verify_cross_rank_code_sync(
    rank: int,
    world_size: int,
    cpu_group: Any,
) -> list[str]:
    """Verify all ranks run the exact same test script and overlay files BEFORE
    any RoCE collective, so a partial rsync of /tests/ or /overlay/ fails
    immediately instead of causing a mid-test RoCE phase disagreement."""
    my_fp = _local_code_fingerprint()
    all_fps: list[dict[str, str]] = [None] * world_size  # type: ignore[list-item]
    dist.all_gather_object(all_fps, my_fp, group=cpu_group)
    mismatches = _format_code_sync_mismatches(all_fps)
    if rank == 0:
        if mismatches:
            print(
                "FATAL: Cross-rank code mismatch detected BEFORE RoCE collectives "
                "(rsync both tests/ and overlay/ to all 8 Sparks!):",
                flush=True,
            )
            for msg in mismatches:
                print(f"  - {msg}", flush=True)
        else:
            script_sha = my_fp.get(Path(__file__).name, "?")
            print(
                f"  [code-sync] All {world_size} ranks verified identical script "
                f"({script_sha}) + {len(_SYNC_CHECK_OVERLAY_FILES)} overlay files.",
                flush=True,
            )
    return mismatches


def main() -> int:
    faulthandler.enable()
    parser = argparse.ArgumentParser(
        description="1-GPU & 8-rank real-server-path test for FFN strided-X, fused add, and own-slice overlap"
    )
    parser.add_argument("--simulate-1gpu", action="store_true")
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--master-addr", type=str, default="")
    parser.add_argument("--master-port", type=int, default=29631)
    parser.add_argument("--fabric-if", type=str, default="enp1s0f1np1")
    parser.add_argument("--base-octet", type=int, default=1)
    parser.add_argument("--ms", type=str, default="1..24")
    parser.add_argument("--skip-kernel-sim", action="store_true")
    parser.add_argument("--skip-bench", action="store_true")
    parser.add_argument("--bench-only", action="store_true")
    args = parser.parse_args()

    ms = _parse_ms(args.ms)
    rank, world_size, local_rank, master_addr, master_port = _resolve_dist_env(args)
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)

    failures: list[str] = []

    if args.simulate_1gpu or world_size == 1:
        print(
            f"=== FFN Own-Slice Overlap 1-GPU Test (M={ms[0]}..{ms[-1]}, {len(ms)} widths) ===",
            flush=True,
        )
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"tcp://{master_addr}:{master_port}",
            local_rank=0,
        )
        vllm_cfg_init = _make_vllm_config(tp_size=1)
        with set_current_vllm_config(vllm_cfg_init):
            initialize_model_parallel(tensor_model_parallel_size=1)
        try:
            if not args.bench_only:
                if not args.skip_kernel_sim:
                    run_1gpu_gemv_kernel_checks(device, failures, ms)
                    run_1gpu_split_twoshot_kernel_checks(device, failures, ms)
                run_1gpu_server_path_checks(device, failures, ms)
            if not args.skip_bench or args.bench_only:
                run_1gpu_gemv_7ab3bf3_regression_bench(device, failures, ms)
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()

        if failures:
            print(f"\nFAIL: {len(failures)} failure(s) collected:", flush=True)
            for idx, msg in enumerate(failures, 1):
                print(f"  [{idx}] {msg}", flush=True)
            return 1
        print(
            f"\nPASS: ALL 1-GPU FFN own-slice / strided-X / fused-add checks PASSED "
            f"(0 differing bits across M={ms[0]}..{ms[-1]})!",
            flush=True,
        )
        return 0

    # 8-rank live distributed run
    init_distributed_environment(
        world_size=world_size,
        rank=rank,
        distributed_init_method=f"tcp://{master_addr}:{master_port}",
        local_rank=local_rank,
    )
    vllm_cfg_init = _make_vllm_config(tp_size=world_size)
    with set_current_vllm_config(vllm_cfg_init):
        initialize_model_parallel(tensor_model_parallel_size=world_size)

    try:
        cpu_group = get_tp_group().cpu_group
        sync_mismatches = _verify_cross_rank_code_sync(rank, world_size, cpu_group)
        if sync_mismatches:
            failures.extend(f"CODE_SYNC: {m}" for m in sync_mismatches)
            combined = list(failures)
        else:
            if rank == 0:
                print(
                    f"=== FFN Own-Slice Overlap {world_size}-Rank Real-Server-Path Test "
                    f"(M={ms[0]}..{ms[-1]}, {len(ms)} widths) ===",
                    flush=True,
                )
                if not args.skip_kernel_sim and not args.bench_only:
                    run_1gpu_gemv_kernel_checks(device, failures, ms)
                    run_1gpu_split_twoshot_kernel_checks(device, failures, ms)
            dist.barrier(group=cpu_group)

            if not args.bench_only:
                run_distributed_8rank_tests(
                    tp_rank=rank,
                    tp_size=world_size,
                    device=device,
                    failures=failures,
                    ms=ms,
                    skip_bench=args.skip_bench,
                )
            run_2layer_a2_l2p_bench(
                tp_rank=rank,
                tp_size=world_size,
                device=device,
                failures=failures,
                ms=ms,
                skip_bench=args.skip_bench,
            )

            # Gather ALL failures from ALL ranks so every rank sees the full list
            all_rank_failures: list[list[str]] = [None] * world_size  # type: ignore[list-item]
            dist.all_gather_object(all_rank_failures, failures, group=cpu_group)
            combined = [msg for rlist in all_rank_failures for msg in rlist]
    except Exception:
        traceback.print_exc()
        combined = failures + [f"r{rank} FATAL: {traceback.format_exc()}"]
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()

    if combined:
        if rank == 0:
            print(f"\nFAIL: {len(combined)} total failure(s) across {world_size} ranks:", flush=True)
            for idx, msg in enumerate(combined, 1):
                print(f"  [{idx}] {msg}", flush=True)
        return 1

    if rank == 0:
        print(
            f"\nPASS: ALL {world_size}-rank FFN own-slice / strided-X / fused-add checks "
            f"PASSED (0 differing bits across ALL M={ms[0]}..{ms[-1]})!",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
