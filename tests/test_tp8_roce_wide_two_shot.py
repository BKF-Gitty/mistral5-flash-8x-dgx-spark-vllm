#!/usr/bin/env python3
"""8-Spark (and --simulate-1gpu) verification & benchmark for:
  - VLLM_ROCENANTE_WIDE_TWO_SHOT=1 (fused wide-residual Reduce-Scatter + All-Gather)
  - VLLM_ROCENANTE_WIDE_LOW_REG=1 / VLLM_ROCENANTE_WIDE_BLOCK0_POLL=1 (<=40 regs, block-0 poll)
  - B12X_ROCE_HUGEPAGES=1 (2 MiB huge-page pinned RDMA region)
  - B12X_ROCE_PROXY_RT=1 (SCHED_FIFO proxy thread diagnostics)
  - Interoperability with split start/finish (DECODE_SPLIT_AG_MIXER_OVERLAP)

Reports:
  1. ptxas -v register & spill counts of the compiled receive/reduce kernels.
  2. Per-rank RDMA region backing page info (/proc/self/smaps) and proxy RT/pin status.
  3. Exactness across all 8 ranks (bit-identical across ranks, 0-bit diff vs one-shot,
     max abs & rel L2 error against FP64 reference) at M=1,2,3,5,6,8 for BOTH payload
     types (Mixer BF16 + fused down/gate gather AND FFN FP32 r2) plus BF16/FP32 streams
     and MXFP8 quantization.
  4. Mixed CUDA-graph interleaving (two-shot + split start/finish + standalone AR/AG).
  5. Latency in us at M=1,2,3,5,6,8 for BOTH payload types:
       - Isolated (CUDA graph)
       - Under memory load:
           (a) Cold-L2 / 48 MB DRAM flush immediately before each collective
           (b) Concurrent 32 MB LPDDR5x streaming load on an auxiliary CUDA stream
     comparing 1-shot (80 regs, all-poll), 1-shot low-reg (<=40 regs, block-0 poll),
     2-shot forced (MIN_BYTES=0), and 2-shot auto (default 44 KiB crossover).

Usage:
  # Single-GPU simulated verification (no RDMA cluster needed):
  python3 tests/test_tp8_roce_wide_two_shot.py --simulate-1gpu

  # Live 8-Spark run (on each rank inside the container; auto-detects rank from enp1s0f1np1):
  B12X_ROCE_ROTATE_PEERS=1 B12X_ROCE_PROXY_TUNE=1 B12X_ROCE_PROXY_RT=1 B12X_ROCE_HUGEPAGES=1 \\
    python3 /tests/test_tp8_roce_wide_two_shot.py --world-size 8 --master-port 29595
"""

from __future__ import annotations

import argparse
import ctypes
import faulthandler
import fcntl
import os
import re
import socket
import statistics
import struct
import subprocess
from types import SimpleNamespace

import torch
import torch.distributed as dist

from vllm.models.mistral.mistral_large5.nvidia._roce_wide_residual_ops import (
    DEFAULT_WIDE_TWO_SHOT_MIN_BYTES,
    RoceWideResidual,
    _load_fused_library,
    _load_twoshot_library,
    actual_payload_bytes,
    compute_valid_rows_from_mask,
    get_twoshot_ptxas_report,
    pick_grid_x,
    pick_twoshot_p1_grid_x,
    twoshot_wire_bytes_per_rank,
)

HIDDEN = 5632
STREAMS = 3
DOWN_TOTAL = 1536
GATE_TOTAL = 512
BENCH_M_VALUES = (1, 2, 3, 5, 6, 8)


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


def _resolve_dist_env(args: argparse.Namespace) -> tuple[int, int, str, int]:
    world_size = int(os.environ.get("WORLD_SIZE", str(args.world_size)))
    master_port = int(os.environ.get("MASTER_PORT", str(args.master_port)))
    fab_ip = _detect_fabric_ip(args.fabric_if)

    if "RANK" in os.environ:
        rank = int(os.environ["RANK"])
    else:
        assert fab_ip is not None, f"Could not detect IP on {args.fabric_if}"
        rank = int(fab_ip.rsplit(".", 1)[-1]) - args.base_octet
        assert 0 <= rank < world_size, f"Derived rank {rank} out of [0, {world_size})"

    if "MASTER_ADDR" in os.environ:
        master_addr = os.environ["MASTER_ADDR"]
    elif args.master_addr:
        master_addr = args.master_addr
    elif fab_ip is not None:
        master_addr = f"{fab_ip.rsplit('.', 1)[0]}.{args.base_octet}"
    else:
        master_addr = "10.0.0.1"

    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)
    if fab_ip is not None:
        os.environ.setdefault("VLLM_HOST_IP", fab_ip)
    return rank, world_size, master_addr, master_port


def _parse_ptxas_registers(log: str) -> list[tuple[str, int, int, int]]:
    """Parse `(kernel_short_name, regs, spill_stores, spill_loads)` from ptxas -v."""
    out: list[tuple[str, int, int, int]] = []
    cur_name: str | None = None
    cur_sp_st = 0
    cur_sp_ld = 0
    for line in log.splitlines():
        m_fn = re.search(r"Compiling entry function '([^']+)'", line)
        if m_fn:
            cur_name = m_fn.group(1)
            cur_sp_st = 0
            cur_sp_ld = 0
            continue
        m_sp = re.search(r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", line)
        if m_sp:
            cur_sp_st = int(m_sp.group(1))
            cur_sp_ld = int(m_sp.group(2))
            continue
        m_reg = re.search(r"Used\s+(\d+)\s+registers", line)
        if m_reg and cur_name is not None:
            out.append((cur_name, int(m_reg.group(1)), cur_sp_st, cur_sp_ld))
            cur_name = None
    return out


def _print_ptxas_summary(log_fn) -> None:
    report = get_twoshot_ptxas_report()
    entries = _parse_ptxas_registers(report)
    if not entries:
        log_fn("PTXAS_REGS: (cached .so without ptxas log; clear cache to inspect)")
        return
    by_family: dict[str, list[tuple[int, int, int]]] = {}
    for name, regs, sp_st, sp_ld in entries:
        for fam in (
            "roce_wr_twoshot_rs_start_kernel",
            "roce_wr_twoshot_rs_reduce_ag_start_kernel",
            "roce_wr_twoshot_finish_kernel",
            "roce_fused_wide_residual_lowreg_kernel",
        ):
            if fam in name:
                by_family.setdefault(fam, []).append((regs, sp_st, sp_ld))
                break
    log_fn("=== PTXAS REGISTER & SPILL SUMMARY (_roce_wide_residual_twoshot.cu) ===")
    for fam, vals in sorted(by_family.items()):
        regs = [v[0] for v in vals]
        max_sp_st = max(v[1] for v in vals)
        max_sp_ld = max(v[2] for v in vals)
        log_fn(
            f"  {fam:<44}: n={len(vals):3d} regs=[min={min(regs):2d}, med={int(statistics.median(regs)):2d}, max={max(regs):2d}] "
            f"max_spill_bytes=(st={max_sp_st}, ld={max_sp_ld})"
        )


def _ref_fp64(
    partials: list[torch.Tensor],
    streams: torch.Tensor,
    extra_update: torch.Tensor | None,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    read_logit1: torch.Tensor,
    gamma1: torch.Tensor,
    eps1: float,
    read_logit2: torch.Tensor | None = None,
    gamma2: torch.Tensor | None = None,
    eps2: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Full FP64 ground-truth reference (no intermediate BF16 rounding)."""
    acc = torch.zeros_like(partials[0], dtype=torch.float64)
    for p in partials:
        acc = acc + p.double()
    if extra_update is not None:
        acc = acc + extra_update.double()

    w_s = torch.sigmoid(write_logit.double()) * 2.0
    ret_s = 1.0 - float(max_forget) * torch.sigmoid(-retention_logit.double())
    r1_s = torch.sigmoid(read_logit1.double())
    r2_s = torch.sigmoid(read_logit2.double()) if read_logit2 is not None else None

    s_in = streams.double().view(streams.shape[0], STREAMS, HIDDEN)
    new_s_list = []
    mix1 = torch.zeros_like(acc)
    mix2 = torch.zeros_like(acc) if r2_s is not None else None
    for s in range(STREAMS):
        xn = acc * w_s[s] + s_in[:, s] * ret_s[s]
        new_s_list.append(xn)
        mix1 = mix1 + r1_s[s] * xn
        if mix2 is not None and r2_s is not None:
            mix2 = mix2 + r2_s[s] * xn
    new_streams = torch.stack(new_s_list, dim=1).reshape(streams.shape)

    inv1 = torch.rsqrt((mix1 * mix1).mean(dim=-1, keepdim=True) + float(eps1))
    out1 = mix1 * inv1 * gamma1.double()
    out2 = None
    if mix2 is not None and gamma2 is not None:
        inv2 = torch.rsqrt((mix2 * mix2).mean(dim=-1, keepdim=True) + float(eps2))
        out2 = mix2 * inv2 * gamma2.double()
    return new_streams, out1, out2


def _err_vs_fp64(got: torch.Tensor, ref64: torch.Tensor) -> tuple[float, float]:
    diff = got.double() - ref64
    max_abs = float(diff.abs().max().item())
    rel_l2 = float(diff.norm().item() / max(ref64.norm().item(), 1e-12))
    return max_abs, rel_l2


def _summarize_row_diffs(
    a: torch.Tensor,
    b: torch.Tensor,
    row_indices: list[int] | None = None,
    max_rows: int = 16,
) -> tuple[int, list[str]]:
    """Return ``(total_diff_bytes, per_row_diff_summaries)`` for bit-exact diagnostics."""
    ac = a.contiguous()
    bc = b.contiguous()
    ab = ac.view(torch.uint8)
    bb = bc.view(torch.uint8)
    if ab.shape != bb.shape:
        return -1, [f"shape_mismatch got={tuple(ac.shape)} ref={tuple(bc.shape)}"]
    diff_mask = ab != bb
    total = int(diff_mask.sum().item())
    if total == 0:
        return 0, []
    if ac.ndim == 0:
        return total, [f"scalar: {total}B (got={ac.item()}, ref={bc.item()})"]
    n_rows = ac.shape[0]
    ab_2d = ab.reshape(n_rows, -1)
    bb_2d = bb.reshape(n_rows, -1)
    dm_2d = ab_2d != bb_2d
    row_bytes = ab_2d.shape[1]
    ac_2d = ac.reshape(n_rows, -1)
    bc_2d = bc.reshape(n_rows, -1)
    per_row: list[str] = []
    for i in range(n_rows):
        rdiffs = int(dm_2d[i].sum().item())
        if rdiffs == 0:
            continue
        orig_r = row_indices[i] if row_indices is not None and i < len(row_indices) else i
        if len(per_row) < max_rows:
            elem_sz = ac.element_size()
            first_byte = int(dm_2d[i].nonzero(as_tuple=False)[0].item())
            first_elem = first_byte // elem_sz
            got_v = ac_2d[i, first_elem].item()
            ref_v = bc_2d[i, first_elem].item()
            per_row.append(
                f"row={orig_r}:{rdiffs}/{row_bytes}B(elem={first_elem}:got={got_v},ref={ref_v})"
            )
    if len(per_row) == max_rows:
        n_bad_rows = int((dm_2d.sum(dim=1) > 0).sum().item())
        if n_bad_rows > max_rows:
            per_row.append(f"...(+{n_bad_rows - max_rows} more rows)")
    return total, per_row


def _assert_bit_identical(
    a: torch.Tensor,
    b: torch.Tensor,
    label: str,
    *,
    rank: int | None = None,
    valid_rows: int | None = None,
    row_indices: list[int] | None = None,
    extra_info: str = "",
) -> None:
    diffs, row_info = _summarize_row_diffs(a, b, row_indices=row_indices)
    if diffs != 0:
        parts = []
        if rank is not None:
            parts.append(f"rank={rank}")
        if valid_rows is not None:
            parts.append(f"valid_rows={valid_rows}")
        if extra_info:
            parts.append(extra_info)
        ctx = (" [" + " ".join(parts) + "]") if parts else ""
        msg = f"{label}{ctx}: {diffs} differing bytes! differing_rows={row_info}"
        print(f"FAIL {msg}", flush=True)
        raise AssertionError(msg)


def _assert_all_zero_bytes(
    t: torch.Tensor,
    label: str,
    *,
    rank: int | None = None,
    valid_rows: int | None = None,
    row_indices: list[int] | None = None,
    extra_info: str = "",
) -> None:
    tc = t.contiguous()
    tb = tc.view(torch.uint8)
    nz = int((tb != 0).sum().item())
    if nz != 0:
        n_rows = tc.shape[0] if tc.ndim >= 1 else 1
        tb_2d = tb.reshape(n_rows, -1)
        row_bytes = tb_2d.shape[1]
        bad_rows = []
        for i in range(n_rows):
            rnz = int((tb_2d[i] != 0).sum().item())
            if rnz > 0:
                orig_r = row_indices[i] if row_indices is not None and i < len(row_indices) else i
                bad_rows.append(f"row={orig_r}:{rnz}/{row_bytes}B")
        parts = []
        if rank is not None:
            parts.append(f"rank={rank}")
        if valid_rows is not None:
            parts.append(f"valid_rows={valid_rows}")
        if extra_info:
            parts.append(extra_info)
        ctx = (" [" + " ".join(parts) + "]") if parts else ""
        msg = (
            f"{label}{ctx}: expected all-zero dead rows, found {nz} nonzero bytes! "
            f"nonzero_rows={bad_rows}"
        )
        print(f"FAIL {msg}", flush=True)
        raise AssertionError(msg)


def _interior_poison_rows(
    mask_list: list[bool], valid: int, check_rows: list[int]
) -> list[int]:
    """Return interior padding row indices in ``[0, valid)`` that are not active ``check_rows``.

    For ``1u_cap_allpad`` (``mask=[True]*6``, ``valid=1``, ``check_rows=[0]``),
    row 0 is the clamped active prefix row and must NOT be poisoned relative to
    the clean baseline; for ``2u_M12_v8``, rows ``[3, 4, 5]`` ARE interior
    padding rows and get poisoned to verify isolation from active rows.
    """
    check_set = set(check_rows)
    return [r for r in range(valid) if mask_list[r] and r not in check_set]


def _wait_proxy_caught_up(roce_comm, timeout_s: float = 0.1) -> dict:
    """Wait briefly until the local RoCE proxy thread's ``last_seq`` reaches device ``epoch``."""
    import time

    st = roce_comm.stats()
    raw = getattr(roce_comm, "raw_runtime", roce_comm)
    proxy = getattr(raw, "_proxy", None)
    ctx = getattr(proxy, "_ctx", None) if proxy is not None else None
    lib = getattr(proxy, "_lib", None) if proxy is not None else None
    if ctx is None or lib is None:
        return st
    target_epoch = int(st.get("epoch", 0))
    deadline = time.monotonic() + timeout_s
    while int(lib.roce_stat(ctx, 2)) != target_epoch and time.monotonic() < deadline:
        time.sleep(0.0001)
    return roce_comm.stats()


def _poison_dead_rows(t: torch.Tensor, start_row: int) -> None:
    """Inject toxic garbage (NaN, +Inf, -Inf, 1e30, -1e30) into rows [start_row, M)."""
    m = t.shape[0]
    if start_row >= m:
        return
    vals = [float("nan"), float("inf"), float("-inf"), 1e30, -1e30]
    for idx, r in enumerate(range(start_row, m)):
        v = vals[idx % len(vals)]
        if t.dtype in (torch.float32, torch.bfloat16, torch.float16):
            t[r].fill_(v)
            # Also mix NaN and Inf within the same row across columns
            if t.shape[-1] >= 4:
                t[r, 0::4] = float("nan")
                t[r, 1::4] = float("inf")
                t[r, 2::4] = float("-inf")
                t[r, 3::4] = 1e30
        else:
            t[r].fill_(0xFF)


def _prefill_nan_outputs(outs: tuple[torch.Tensor | None, ...]) -> None:
    """Pre-fill output tensors with NaN/0xFF so dead rows must be actively zeroed."""
    for t in outs:
        if t is None:
            continue
        if t.dtype in (torch.float32, torch.bfloat16, torch.float16):
            t.fill_(float("nan"))
        else:
            t.fill_(0xFF)


def _run_sim1gpu_valid_rows_tests(
    base_lib,
    ts_lib,
    device: torch.device,
    wl: torch.Tensor,
    rl: torch.Tensor,
    r1: torch.Tensor,
    r2: torch.Tensor,
    g1: torch.Tensor,
    g2: torch.Tensor,
    max_forget: float,
    eps1: float,
    eps2: float,
) -> None:
    """--simulate-1gpu torture tests for VLLM_ROCENANTE_WIDE_VALID_ROWS=1:
      - Toxic NaN/Inf/1e30 garbage in dead rows [valid_rows, M) across ALL inputs
      - Pre-filled NaN/0xFF in ALL output tensors (proves dead rows are actively zeroed)
      - Single-user M=6 (valid=1..6), all-padding capture ([T]*6 -> valid=1),
        and multi-user M=12 (req0=3 valid, req1=2 valid -> valid=8)
      - Covers 1-shot BF16+EU, 1-shot FFN FP32+MXFP8, 1-shot Mixer+Gather,
        split wide_residual_start/finish, split ag_packed3_start/finish (2 & 3 tensors),
        split ar_bf16_start/finish, low-reg 1-shot, and two-shot dynamic actual-byte
        1-shot/2-shot switching!
    """
    print("\n=== --simulate-1gpu: VLLM_ROCENANTE_WIDE_VALID_ROWS=1 GARBAGE & DYNAMIC-BYTE TESTS ===", flush=True)
    world = 8
    rails = 2
    rank = 0
    slot_bytes = 2 * 1024 * 1024
    flag_stride = 128
    min_ts_bytes = DEFAULT_WIDE_TWO_SHOT_MIN_BYTES  # 45,056 B
    stream_ptr = torch.cuda.current_stream(device).cuda_stream

    fl_r1 = RoceWideResidual.encode_flags(
        has_extra_update=False, store_normed1=True, quantize1=False,
        read2=False, store_normed2=False, quantize2=False,
    )
    fl_eu_r1 = RoceWideResidual.encode_flags(
        has_extra_update=True, store_normed1=True, quantize1=False,
        read2=False, store_normed2=False, quantize2=False,
    )
    fl_r2_q = RoceWideResidual.encode_flags(
        has_extra_update=False, store_normed1=True, quantize1=True,
        read2=True, store_normed2=True, quantize2=True,
    )

    masks = [
        ("1u_allpad_cap", [True] * 6),                                                         # clamps to valid=1
        ("1u_v2", [False, False, True, True, True, True]),                                     # valid=2 (<44KB mixer, >=44KB ffn)
        ("1u_v3", [False, False, False, True, True, True]),                                    # valid=3 (<44KB mixer, >=44KB ffn)
        ("1u_v4", [False, False, False, False, True, True]),                                   # valid=4 (>=44KB both)
        ("1u_v5", [False, False, False, False, False, True]),                                  # valid=5
        ("1u_v6", [False] * 6),                                                                # valid=6
        ("2u_m12_v8", [False, False, False, True, True, True, False, False, True, True, True, True]),  # multi-user!
    ]

    for tag, mask_list in masks:
        m = len(mask_list)
        valid = compute_valid_rows_from_mask(mask_list, m)
        pad_t = torch.tensor(mask_list, dtype=torch.bool, device=device)
        grid_x = pick_grid_x(m, 8)
        grid_p1 = pick_twoshot_p1_grid_x(m, 8)
        padded_m = ((m + 127) // 128) * 128
        sf_size = padded_m * (HIDDEN // 32)

        # Clean inputs for [0, m), plus poisoned copies with toxic NaN/Inf/1e30 in [valid, m)
        parts_bf_clean = [torch.randn(m, HIDDEN, dtype=torch.bfloat16, device=device) * 0.25 for _ in range(world)]
        parts_f32_clean = [torch.randn(m, HIDDEN, dtype=torch.float32, device=device) * 0.25 for _ in range(world)]
        streams_clean = torch.randn(m, STREAMS * HIDDEN, dtype=torch.bfloat16, device=device) * 0.25
        extra_clean = torch.randn(m, HIDDEN, dtype=torch.bfloat16, device=device) * 0.25
        downs_clean = [torch.randn(m, DOWN_TOTAL // world, dtype=torch.bfloat16, device=device) * 0.25 for _ in range(world)]
        gates_clean = [torch.randn(m, GATE_TOTAL // world, dtype=torch.float32, device=device) * 0.25 for _ in range(world)]
        wqbs_clean = [torch.randn(m, 256, dtype=torch.bfloat16, device=device) * 0.25 for _ in range(world)]
        lats_clean = [torch.randn(m, 1536, dtype=torch.bfloat16, device=device) * 0.25 for _ in range(world)]

        parts_bf = [t.clone() for t in parts_bf_clean]
        parts_f32 = [t.clone() for t in parts_f32_clean]
        streams = streams_clean.clone()
        extra = extra_clean.clone()
        downs = [t.clone() for t in downs_clean]
        gates = [t.clone() for t in gates_clean]
        wqbs = [t.clone() for t in wqbs_clean]
        lats = [t.clone() for t in lats_clean]
        for t_list in (parts_bf, parts_f32, downs, gates, wqbs, lats):
            for t in t_list:
                _poison_dead_rows(t, valid)
        _poison_dead_rows(streams, valid)
        _poison_dead_rows(extra, valid)

        # --- Helper to build clean valid-row reference via legacy full-M kernel on sliced [:valid] ---
        def _run_legacy_clean(upd_fp32: bool, gather_dg: bool, eu: bool, flags_v: int):
            r_buf = torch.zeros(world * 2 * slot_bytes, dtype=torch.uint8, device=device)
            s_buf = torch.zeros(2 * slot_bytes, dtype=torch.uint8, device=device)
            f_buf = torch.zeros(world * 2 * rails * flag_stride, dtype=torch.uint8, device=device)
            c_buf = torch.zeros(128, dtype=torch.uint8, device=device)
            ep = torch.zeros(1, dtype=torch.int32, device=device)
            sc = torch.zeros(1, dtype=torch.int32, device=device)
            tc = torch.zeros(1, dtype=torch.int32, device=device)
            po = torch.zeros(1, dtype=torch.int32, device=device)
            src_list = parts_f32_clean if upd_fp32 else parts_bf_clean
            elem_b = 4 if upd_fp32 else 2
            mb = valid * HIDDEN * elem_b
            db = valid * (DOWN_TOTAL // world) * 2 if gather_dg else 0
            gb = valid * (GATE_TOTAL // world) * 4 if gather_dg else 0
            for src in range(1, world):
                off = (src * 2 + 1) * slot_bytes
                r_buf[off : off + mb].copy_(src_list[src][:valid].contiguous().view(torch.uint8).reshape(-1))
                if gather_dg:
                    r_buf[off + mb : off + mb + db].copy_(downs_clean[src][:valid].contiguous().view(torch.uint8).reshape(-1))
                    r_buf[off + mb + db : off + mb + db + gb].copy_(gates_clean[src][:valid].contiguous().view(torch.uint8).reshape(-1))
                for rail in range(rails):
                    foff = ((src * 2 + 1) * rails + rail) * flag_stride
                    f_buf[foff : foff + 4].view(torch.int32).fill_(1 ^ (mb + db + gb))
            gx = pick_grid_x(valid, 8)
            ns_r = torch.empty(valid, STREAMS * HIDDEN, dtype=torch.bfloat16, device=device)
            o1_r = torch.empty(valid, HIDDEN, dtype=torch.bfloat16, device=device)
            q1_r = torch.empty(valid, HIDDEN, dtype=torch.uint8, device=device) if (flags_v & 4) else None
            s1_r = torch.full((sf_size,), 0xFF, dtype=torch.uint8, device=device) if (flags_v & 4) else None
            o2_r = torch.empty(valid, HIDDEN, dtype=torch.bfloat16, device=device) if (flags_v & 16) else None
            q2_r = torch.empty(valid, HIDDEN, dtype=torch.uint8, device=device) if (flags_v & 32) else None
            s2_r = torch.full((sf_size,), 0xFF, dtype=torch.uint8, device=device) if (flags_v & 32) else None
            do_r = torch.empty(valid, DOWN_TOTAL, dtype=torch.bfloat16, device=device) if gather_dg else None
            go_r = torch.empty(valid, GATE_TOTAL, dtype=torch.float32, device=device) if gather_dg else None
            if gather_dg:
                rc = base_lib.roce_launch_fused_wide_residual_gather(
                    world, rails, 1, flags_v, gx, ctypes.c_void_p(stream_ptr),
                    src_list[0][:valid].contiguous().data_ptr(), valid, rank,
                    r_buf.data_ptr(), f_buf.data_ptr(), s_buf.data_ptr(), c_buf.data_ptr(),
                    slot_bytes, flag_stride, ep.data_ptr(), sc.data_ptr(), tc.data_ptr(), po.data_ptr(), 100000,
                    streams_clean[:valid].contiguous().data_ptr(), wl.data_ptr(), rl.data_ptr(),
                    max_forget, r1.data_ptr(), g1.data_ptr(), eps1,
                    ns_r.data_ptr(), o1_r.data_ptr(), 0, 0,
                    downs_clean[0][:valid].contiguous().data_ptr(),
                    gates_clean[0][:valid].contiguous().data_ptr(),
                    do_r.data_ptr(), go_r.data_ptr(),
                )
            else:
                fn = base_lib.roce_launch_fused_wide_residual_fp32 if upd_fp32 else base_lib.roce_launch_fused_wide_residual
                rc = fn(
                    world, rails, 1, flags_v, gx, ctypes.c_void_p(stream_ptr),
                    src_list[0][:valid].contiguous().data_ptr(), valid, rank,
                    r_buf.data_ptr(), f_buf.data_ptr(), s_buf.data_ptr(), c_buf.data_ptr(),
                    slot_bytes, flag_stride, ep.data_ptr(), sc.data_ptr(), tc.data_ptr(), po.data_ptr(), 100000,
                    streams_clean[:valid].contiguous().data_ptr(),
                    extra_clean[:valid].contiguous().data_ptr() if eu else 0,
                    wl.data_ptr(), rl.data_ptr(), max_forget,
                    r1.data_ptr(), g1.data_ptr(), eps1,
                    r2.data_ptr() if (flags_v & 8) else 0, g2.data_ptr() if (flags_v & 8) else 0,
                    eps2 if (flags_v & 8) else 0.0,
                    ns_r.data_ptr(), o1_r.data_ptr(),
                    0 if q1_r is None else q1_r.data_ptr(), 0 if s1_r is None else s1_r.data_ptr(),
                    0 if o2_r is None else o2_r.data_ptr(),
                    0 if q2_r is None else q2_r.data_ptr(), 0 if s2_r is None else s2_r.data_ptr(),
                )
            assert rc == 0
            torch.cuda.synchronize()
            return ns_r, o1_r, q1_r, s1_r, o2_r, q2_r, s2_r, do_r, go_r

        # 1. Mixer+Gather: 1-shot _vr, lowreg _vr, AND twoshot _vr (dynamic actual-byte!)
        ref_mg = _run_legacy_clean(False, True, False, fl_r1)
        mb_v = valid * HIDDEN * 2
        db_v = valid * (DOWN_TOTAL // world) * 2
        gb_v = valid * (GATE_TOTAL // world) * 4
        # Populate 1-shot recv buffer with valid_rows data + NaN tail bytes beyond valid_rows!
        recv_os = torch.full((world * 2 * slot_bytes,), 0x7F, dtype=torch.uint8, device=device)
        send_os = torch.zeros(2 * slot_bytes, dtype=torch.uint8, device=device)
        flag_os = torch.zeros(world * 2 * rails * flag_stride, dtype=torch.uint8, device=device)
        for src in range(1, world):
            off = (src * 2 + 1) * slot_bytes
            recv_os[off : off + mb_v].copy_(parts_bf[src][:valid].contiguous().view(torch.uint8).reshape(-1))
            recv_os[off + mb_v : off + mb_v + db_v].copy_(downs[src][:valid].contiguous().view(torch.uint8).reshape(-1))
            recv_os[off + mb_v + db_v : off + mb_v + db_v + gb_v].copy_(gates[src][:valid].contiguous().view(torch.uint8).reshape(-1))
            for rail in range(rails):
                foff = ((src * 2 + 1) * rails + rail) * flag_stride
                flag_os[foff : foff + 4].view(torch.int32).fill_(1 ^ (mb_v + db_v + gb_v))

        for variant in ("1shot_vr", "lowreg_vr"):
            ctrl = torch.zeros(128, dtype=torch.uint8, device=device)
            ep = torch.zeros(1, dtype=torch.int32, device=device)
            sc = torch.zeros(1, dtype=torch.int32, device=device)
            tc = torch.zeros(1, dtype=torch.int32, device=device)
            po = torch.zeros(1, dtype=torch.int32, device=device)
            sw = torch.zeros(2, dtype=torch.int32, device=device)
            ns = torch.empty(m, STREAMS * HIDDEN, dtype=torch.bfloat16, device=device)
            o1 = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device)
            do = torch.empty(m, DOWN_TOTAL, dtype=torch.bfloat16, device=device)
            go = torch.empty(m, GATE_TOTAL, dtype=torch.float32, device=device)
            _prefill_nan_outputs((ns, o1, do, go))
            if variant == "1shot_vr":
                rc = base_lib.roce_launch_fused_wide_residual_gather_vr(
                    world, rails, 1, fl_r1, grid_x, ctypes.c_void_p(stream_ptr),
                    parts_bf[0].data_ptr(), m, rank,
                    recv_os.data_ptr(), flag_os.data_ptr(), send_os.data_ptr(), ctrl.data_ptr(),
                    slot_bytes, flag_stride, ep.data_ptr(), sc.data_ptr(), tc.data_ptr(), po.data_ptr(), 100000,
                    streams.data_ptr(), wl.data_ptr(), rl.data_ptr(), max_forget,
                    r1.data_ptr(), g1.data_ptr(), eps1,
                    ns.data_ptr(), o1.data_ptr(), 0, 0,
                    downs[0].data_ptr(), gates[0].data_ptr(), do.data_ptr(), go.data_ptr(),
                    pad_t.data_ptr(),
                )
            else:
                rc = ts_lib.roce_launch_fused_wide_residual_lowreg_vr(
                    world, rails, 1, 0, 1, fl_r1, grid_x, ctypes.c_void_p(stream_ptr),
                    parts_bf[0].data_ptr(), m, rank,
                    recv_os.data_ptr(), flag_os.data_ptr(), send_os.data_ptr(), ctrl.data_ptr(),
                    slot_bytes, flag_stride, ep.data_ptr(), sc.data_ptr(), tc.data_ptr(), po.data_ptr(), 100000,
                    sw.data_ptr(), sw.data_ptr() + 4, streams.data_ptr(), 0,
                    wl.data_ptr(), rl.data_ptr(), max_forget, r1.data_ptr(), g1.data_ptr(), eps1,
                    0, 0, 0.0, ns.data_ptr(), o1.data_ptr(), 0, 0, 0, 0, 0,
                    downs[0].data_ptr(), gates[0].data_ptr(), do.data_ptr(), go.data_ptr(),
                    pad_t.data_ptr(),
                )
            assert rc == 0
            torch.cuda.synchronize()
            assert int(ep.item()) == 1 and int(po.item()) == 0
            assert int(ctrl.view(torch.int32)[5].item()) == mb_v + db_v + gb_v
            if variant == "lowreg_vr":
                _assert_all_zero_bytes(sw, f"{tag} lowreg_vr doorbell/ready latches")
            _assert_bit_identical(ns[:valid], ref_mg[0], f"{tag} {variant} ns[:valid]")
            _assert_bit_identical(o1[:valid], ref_mg[1], f"{tag} {variant} o1[:valid]")
            _assert_bit_identical(do[:valid], ref_mg[7], f"{tag} {variant} down[:valid]")
            _assert_bit_identical(go[:valid], ref_mg[8], f"{tag} {variant} gate[:valid]")
            if valid < m:
                _assert_all_zero_bytes(ns[valid:], f"{tag} {variant} ns[valid:]")
                _assert_all_zero_bytes(o1[valid:], f"{tag} {variant} o1[valid:]")
                _assert_all_zero_bytes(do[valid:], f"{tag} {variant} down[valid:]")
                _assert_all_zero_bytes(go[valid:], f"{tag} {variant} gate[valid:]")

        # 2. Mixer+Gather twoshot_vr with dynamic actual-byte threshold (45,056 B):
        #    valid <= 3 takes 1-shot (epoch=1, broadcast); valid >= 4 takes 2-shot (epoch=2, scatter)!
        want_ts_mg = actual_payload_bytes(world, valid, update_is_fp32=False, gather_dg=True) >= min_ts_bytes
        recv_ts = torch.full((world * 2 * slot_bytes,), 0x7F, dtype=torch.uint8, device=device)
        send_ts = torch.zeros(2 * slot_bytes, dtype=torch.uint8, device=device)
        flag_ts = torch.zeros(world * 2 * rails * flag_stride, dtype=torch.uint8, device=device)
        ctrl_ts = torch.zeros(128, dtype=torch.uint8, device=device)
        ep_ts = torch.zeros(1, dtype=torch.int32, device=device)
        sc_ts = torch.zeros(1, dtype=torch.int32, device=device)
        tc_ts = torch.zeros(1, dtype=torch.int32, device=device)
        po_ts = torch.zeros(1, dtype=torch.int32, device=device)
        sw_ts = torch.zeros(2, dtype=torch.int32, device=device)
        slice_w = HIDDEN // world
        slice_b = valid * slice_w * 2
        if want_ts_mg:
            for src in range(1, world):
                off1 = (src * 2 + 1) * slot_bytes
                recv_ts[off1 : off1 + slice_b].copy_(parts_bf[src][:valid, :slice_w].contiguous().view(torch.uint8).reshape(-1))
                recv_ts[off1 + slice_b : off1 + slice_b + db_v].copy_(downs[src][:valid].contiguous().view(torch.uint8).reshape(-1))
                recv_ts[off1 + slice_b + db_v : off1 + slice_b + db_v + gb_v].copy_(gates[src][:valid].contiguous().view(torch.uint8).reshape(-1))
                acc_sl = parts_bf[0][:valid, src * slice_w : (src + 1) * slice_w].float().clone()
                for r_i in range(1, world):
                    acc_sl = acc_sl + parts_bf[r_i][:valid, src * slice_w : (src + 1) * slice_w].float()
                off2 = (src * 2 + 0) * slot_bytes
                recv_ts[off2 : off2 + slice_b].copy_(acc_sl.bfloat16().contiguous().view(torch.uint8).reshape(-1))
                for rail in range(rails):
                    flag_ts[((src * 2 + 1) * rails + rail) * flag_stride : ((src * 2 + 1) * rails + rail) * flag_stride + 4].view(torch.int32).fill_(1 ^ (slice_b + db_v + gb_v) ^ 4)
                    flag_ts[((src * 2 + 0) * rails + rail) * flag_stride : ((src * 2 + 0) * rails + rail) * flag_stride + 4].view(torch.int32).fill_(2 ^ slice_b)
        else:
            recv_ts.copy_(recv_os)
            flag_ts.copy_(flag_os)

        ns = torch.empty(m, STREAMS * HIDDEN, dtype=torch.bfloat16, device=device)
        o1 = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device)
        do = torch.empty(m, DOWN_TOTAL, dtype=torch.bfloat16, device=device)
        go = torch.empty(m, GATE_TOTAL, dtype=torch.float32, device=device)
        _prefill_nan_outputs((ns, o1, do, go))
        rc = ts_lib.roce_launch_fused_wide_residual_twoshot_vr(
            world, rails, 1, 0, 1, fl_r1, grid_p1, grid_x, ctypes.c_void_p(stream_ptr),
            parts_bf[0].data_ptr(), m, rank,
            recv_ts.data_ptr(), flag_ts.data_ptr(), send_ts.data_ptr(), ctrl_ts.data_ptr(),
            slot_bytes, flag_stride, ep_ts.data_ptr(), sc_ts.data_ptr(), tc_ts.data_ptr(), po_ts.data_ptr(), 100000,
            sw_ts.data_ptr() + 4, streams.data_ptr(), 0,
            wl.data_ptr(), rl.data_ptr(), max_forget, r1.data_ptr(), g1.data_ptr(), eps1,
            0, 0, 0.0, ns.data_ptr(), o1.data_ptr(), 0, 0, 0, 0, 0,
            downs[0].data_ptr(), gates[0].data_ptr(), do.data_ptr(), go.data_ptr(),
            pad_t.data_ptr(), min_ts_bytes,
        )
        assert rc == 0
        torch.cuda.synchronize()
        ci = ctrl_ts.view(torch.int32).cpu().tolist()
        assert int(po_ts.item()) == 0
        _assert_all_zero_bytes(sw_ts, f"{tag} mixer twoshot_vr latches")
        if want_ts_mg:
            assert int(ep_ts.item()) == 2 and ci[5] == (slice_b + db_v + gb_v) | 4 and ci[4] == slice_b
        else:
            assert int(ep_ts.item()) == 1 and ci[5] == mb_v + db_v + gb_v
        _assert_bit_identical(ns[:valid], ref_mg[0], f"{tag} twoshot_vr_mg ns[:valid]")
        _assert_bit_identical(o1[:valid], ref_mg[1], f"{tag} twoshot_vr_mg o1[:valid]")
        _assert_bit_identical(do[:valid], ref_mg[7], f"{tag} twoshot_vr_mg down[:valid]")
        _assert_bit_identical(go[:valid], ref_mg[8], f"{tag} twoshot_vr_mg gate[:valid]")
        if valid < m:
            _assert_all_zero_bytes(ns[valid:], f"{tag} twoshot_vr_mg ns[valid:]")
            _assert_all_zero_bytes(o1[valid:], f"{tag} twoshot_vr_mg o1[valid:]")
            _assert_all_zero_bytes(do[valid:], f"{tag} twoshot_vr_mg down[valid:]")
            _assert_all_zero_bytes(go[valid:], f"{tag} twoshot_vr_mg gate[valid:]")

        # 3. FFN FP32 + r2 + MXFP8 quant: 1-shot _vr AND twoshot _vr (verifies scale dead+pad zero-fill!)
        ref_ffn = _run_legacy_clean(True, False, False, fl_r2_q)
        mb_f32 = valid * HIDDEN * 4
        want_ts_ffn = actual_payload_bytes(world, valid, update_is_fp32=True, gather_dg=False) >= min_ts_bytes
        recv_f1 = torch.full((world * 2 * slot_bytes,), 0x7F, dtype=torch.uint8, device=device)
        for src in range(1, world):
            off = (src * 2 + 1) * slot_bytes
            recv_f1[off : off + mb_f32].copy_(parts_f32[src][:valid].contiguous().view(torch.uint8).reshape(-1))
        flag_os.view(world, 2, rails, -1)[:, 1, :, :4].view(torch.int32).fill_(1 ^ mb_f32)
        for variant in ("fp32_1shot_vr", "fp32_twoshot_vr"):
            ns = torch.empty(m, STREAMS * HIDDEN, dtype=torch.bfloat16, device=device)
            o1 = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device)
            q1 = torch.empty(m, HIDDEN, dtype=torch.uint8, device=device)
            s1 = torch.empty(sf_size, dtype=torch.uint8, device=device)
            o2 = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device)
            q2 = torch.empty(m, HIDDEN, dtype=torch.uint8, device=device)
            s2 = torch.empty(sf_size, dtype=torch.uint8, device=device)
            _prefill_nan_outputs((ns, o1, q1, s1, o2, q2, s2))
            ctrl = torch.zeros(128, dtype=torch.uint8, device=device)
            ep = torch.zeros(1, dtype=torch.int32, device=device)
            sc = torch.zeros(1, dtype=torch.int32, device=device)
            tc = torch.zeros(1, dtype=torch.int32, device=device)
            po = torch.zeros(1, dtype=torch.int32, device=device)
            sw = torch.zeros(2, dtype=torch.int32, device=device)
            if variant == "fp32_1shot_vr":
                rc = base_lib.roce_launch_fused_wide_residual_fp32_vr(
                    world, rails, 1, fl_r2_q, grid_x, ctypes.c_void_p(stream_ptr),
                    parts_f32[0].data_ptr(), m, rank,
                    recv_f1.data_ptr(), flag_os.data_ptr(), send_os.data_ptr(), ctrl.data_ptr(),
                    slot_bytes, flag_stride, ep.data_ptr(), sc.data_ptr(), tc.data_ptr(), po.data_ptr(), 100000,
                    streams.data_ptr(), 0, wl.data_ptr(), rl.data_ptr(), max_forget,
                    r1.data_ptr(), g1.data_ptr(), eps1, r2.data_ptr(), g2.data_ptr(), eps2,
                    ns.data_ptr(), o1.data_ptr(), q1.data_ptr(), s1.data_ptr(),
                    o2.data_ptr(), q2.data_ptr(), s2.data_ptr(), pad_t.data_ptr(),
                )
            else:
                recv_f2 = torch.full((world * 2 * slot_bytes,), 0x7F, dtype=torch.uint8, device=device)
                flag_f2 = torch.zeros(world * 2 * rails * flag_stride, dtype=torch.uint8, device=device)
                sb_f32 = valid * slice_w * 4
                if want_ts_ffn:
                    for src in range(1, world):
                        off1 = (src * 2 + 1) * slot_bytes
                        recv_f2[off1 : off1 + sb_f32].copy_(parts_f32[src][:valid, :slice_w].contiguous().view(torch.uint8).reshape(-1))
                        acc_sl = parts_f32[0][:valid, src * slice_w : (src + 1) * slice_w].clone()
                        for r_i in range(1, world):
                            acc_sl = acc_sl + parts_f32[r_i][:valid, src * slice_w : (src + 1) * slice_w]
                        off2 = (src * 2 + 0) * slot_bytes
                        recv_f2[off2 : off2 + sb_f32].copy_(acc_sl.contiguous().view(torch.uint8).reshape(-1))
                        for rail in range(rails):
                            flag_f2[((src * 2 + 1) * rails + rail) * flag_stride : ((src * 2 + 1) * rails + rail) * flag_stride + 4].view(torch.int32).fill_(1 ^ sb_f32 ^ 4)
                            flag_f2[((src * 2 + 0) * rails + rail) * flag_stride : ((src * 2 + 0) * rails + rail) * flag_stride + 4].view(torch.int32).fill_(2 ^ sb_f32)
                else:
                    recv_f2.copy_(recv_f1)
                    flag_f2.copy_(flag_os)
                rc = ts_lib.roce_launch_fused_wide_residual_twoshot_vr(
                    world, rails, 1, 1, 0, fl_r2_q, grid_p1, grid_x, ctypes.c_void_p(stream_ptr),
                    parts_f32[0].data_ptr(), m, rank,
                    recv_f2.data_ptr(), flag_f2.data_ptr(), send_ts.data_ptr(), ctrl.data_ptr(),
                    slot_bytes, flag_stride, ep.data_ptr(), sc.data_ptr(), tc.data_ptr(), po.data_ptr(), 100000,
                    sw.data_ptr() + 4, streams.data_ptr(), 0,
                    wl.data_ptr(), rl.data_ptr(), max_forget,
                    r1.data_ptr(), g1.data_ptr(), eps1, r2.data_ptr(), g2.data_ptr(), eps2,
                    ns.data_ptr(), o1.data_ptr(), q1.data_ptr(), s1.data_ptr(),
                    o2.data_ptr(), q2.data_ptr(), s2.data_ptr(),
                    0, 0, 0, 0, pad_t.data_ptr(), min_ts_bytes,
                )
            assert rc == 0
            torch.cuda.synchronize()
            assert int(po.item()) == 0
            if variant == "fp32_twoshot_vr":
                assert int(ep.item()) == (2 if want_ts_ffn else 1)
                _assert_all_zero_bytes(sw, f"{tag} FFN twoshot_vr latches")
            _assert_bit_identical(ns[:valid], ref_ffn[0], f"{tag} {variant} ns[:valid]")
            _assert_bit_identical(o1[:valid], ref_ffn[1], f"{tag} {variant} o1[:valid]")
            _assert_bit_identical(q1[:valid], ref_ffn[2], f"{tag} {variant} q1[:valid]")
            _assert_bit_identical(s1, ref_ffn[3], f"{tag} {variant} scale1 (valid+dead+pad!)")
            _assert_bit_identical(o2[:valid], ref_ffn[4], f"{tag} {variant} o2[:valid]")
            _assert_bit_identical(q2[:valid], ref_ffn[5], f"{tag} {variant} q2[:valid]")
            _assert_bit_identical(s2, ref_ffn[6], f"{tag} {variant} scale2 (valid+dead+pad!)")
            if valid < m:
                _assert_all_zero_bytes(ns[valid:], f"{tag} {variant} ns[valid:]")
                _assert_all_zero_bytes(o1[valid:], f"{tag} {variant} o1[valid:]")
                _assert_all_zero_bytes(q1[valid:], f"{tag} {variant} q1[valid:]")
                _assert_all_zero_bytes(o2[valid:], f"{tag} {variant} o2[valid:]")
                _assert_all_zero_bytes(q2[valid:], f"{tag} {variant} q2[valid:]")

        # 4. BF16 + extra_update 1-shot _vr (proves eu0 prefetch guard bidx < valid_rows!)
        flag_os.view(world, 2, rails, -1)[:, 1, :, :4].view(torch.int32).fill_(1 ^ mb_v)
        ref_eu = _run_legacy_clean(False, False, True, fl_eu_r1)
        ns = torch.empty(m, STREAMS * HIDDEN, dtype=torch.bfloat16, device=device)
        o1 = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device)
        _prefill_nan_outputs((ns, o1))
        ctrl = torch.zeros(128, dtype=torch.uint8, device=device)
        ep = torch.zeros(1, dtype=torch.int32, device=device)
        sc = torch.zeros(1, dtype=torch.int32, device=device)
        tc = torch.zeros(1, dtype=torch.int32, device=device)
        po = torch.zeros(1, dtype=torch.int32, device=device)
        rc = base_lib.roce_launch_fused_wide_residual_vr(
            world, rails, 1, fl_eu_r1, grid_x, ctypes.c_void_p(stream_ptr),
            parts_bf[0].data_ptr(), m, rank,
            recv_os.data_ptr(), flag_os.data_ptr(), send_os.data_ptr(), ctrl.data_ptr(),
            slot_bytes, flag_stride, ep.data_ptr(), sc.data_ptr(), tc.data_ptr(), po.data_ptr(), 100000,
            streams.data_ptr(), extra.data_ptr(), wl.data_ptr(), rl.data_ptr(), max_forget,
            r1.data_ptr(), g1.data_ptr(), eps1, 0, 0, 0.0,
            ns.data_ptr(), o1.data_ptr(), 0, 0, 0, 0, 0, pad_t.data_ptr(),
        )
        assert rc == 0
        torch.cuda.synchronize()
        _assert_bit_identical(ns[:valid], ref_eu[0], f"{tag} bf16_eu_vr ns[:valid]")
        _assert_bit_identical(o1[:valid], ref_eu[1], f"{tag} bf16_eu_vr o1[:valid]")
        if valid < m:
            _assert_all_zero_bytes(ns[valid:], f"{tag} bf16_eu_vr ns[valid:]")
            _assert_all_zero_bytes(o1[valid:], f"{tag} bf16_eu_vr o1[valid:]")

        # 5. Split wide_residual_start_vr + finish_vr
        ns = torch.empty(m, STREAMS * HIDDEN, dtype=torch.bfloat16, device=device)
        o1 = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device)
        _prefill_nan_outputs((ns, o1))
        ctrl = torch.zeros(128, dtype=torch.uint8, device=device)
        ep = torch.zeros(1, dtype=torch.int32, device=device)
        sc = torch.zeros(1, dtype=torch.int32, device=device)
        tc = torch.zeros(1, dtype=torch.int32, device=device)
        po = torch.zeros(1, dtype=torch.int32, device=device)
        assert base_lib.roce_launch_fused_wide_residual_start_vr(
            grid_x, ctypes.c_void_p(stream_ptr), parts_bf[0].data_ptr(), m,
            send_os.data_ptr(), ctrl.data_ptr(), slot_bytes, ep.data_ptr(), sc.data_ptr(), po.data_ptr(),
            pad_t.data_ptr(),
        ) == 0
        assert base_lib.roce_launch_fused_wide_residual_finish_vr(
            world, rails, 1, fl_r1, grid_x, ctypes.c_void_p(stream_ptr), m, rank,
            recv_os.data_ptr(), flag_os.data_ptr(), send_os.data_ptr(), ctrl.data_ptr(),
            slot_bytes, flag_stride, ep.data_ptr(), tc.data_ptr(), po.data_ptr(), 100000,
            streams.data_ptr(), wl.data_ptr(), rl.data_ptr(), max_forget,
            r1.data_ptr(), g1.data_ptr(), eps1, ns.data_ptr(), o1.data_ptr(), 0, 0, pad_t.data_ptr(),
        ) == 0
        torch.cuda.synchronize()
        assert int(ep.item()) == 1 and int(ctrl.view(torch.int32)[5].item()) == mb_v
        _assert_bit_identical(ns[:valid], ref_mg[0], f"{tag} split_wr_vr ns[:valid]")
        _assert_bit_identical(o1[:valid], ref_mg[1], f"{tag} split_wr_vr o1[:valid]")
        if valid < m:
            _assert_all_zero_bytes(ns[valid:], f"{tag} split_wr_vr ns[valid:]")
            _assert_all_zero_bytes(o1[valid:], f"{tag} split_wr_vr o1[valid:]")

        # 6. Split ag_packed3_start_vr + finish_vr (3 tensors: down + gate + wqb)
        down_p, gate_p, wqb_p = (DOWN_TOTAL // world) * 2 // 16, (GATE_TOTAL // world) * 4 // 16, 256 * 2 // 16
        row_p = down_p + gate_p + wqb_p
        flag_os.view(world, 2, rails, -1)[:, 1, :, :4].view(torch.int32).fill_(1 ^ (valid * row_p * 16))
        recv_ag = torch.full((world * 2 * slot_bytes,), 0x7F, dtype=torch.uint8, device=device)
        for src in range(1, world):
            packed_rows = torch.cat(
                [
                    downs[src][:valid].contiguous().view(torch.uint8).view(valid, -1),
                    gates[src][:valid].contiguous().view(torch.uint8).view(valid, -1),
                    wqbs[src][:valid].contiguous().view(torch.uint8).view(valid, -1),
                ],
                dim=1,
            ).reshape(-1)
            off = (src * 2 + 1) * slot_bytes
            recv_ag[off : off + packed_rows.numel()].copy_(packed_rows)
        do3 = torch.empty(m, DOWN_TOTAL, dtype=torch.bfloat16, device=device)
        go3 = torch.empty(m, GATE_TOTAL, dtype=torch.float32, device=device)
        wo3 = torch.empty(m, 256 * world, dtype=torch.bfloat16, device=device)
        _prefill_nan_outputs((do3, go3, wo3))
        ctrl = torch.zeros(128, dtype=torch.uint8, device=device)
        ep = torch.zeros(1, dtype=torch.int32, device=device)
        po = torch.zeros(1, dtype=torch.int32, device=device)
        assert base_lib.roce_launch_ag_packed3_start_vr(
            ctypes.c_void_p(stream_ptr), downs[0].data_ptr(), gates[0].data_ptr(), wqbs[0].data_ptr(),
            m, down_p, gate_p, wqb_p, send_os.data_ptr(), ctrl.data_ptr(), slot_bytes,
            ep.data_ptr(), po.data_ptr(), pad_t.data_ptr(),
        ) == 0
        assert base_lib.roce_launch_ag_packed3_finish_vr(
            world, rails, ctypes.c_void_p(stream_ptr), do3.data_ptr(), go3.data_ptr(), wo3.data_ptr(),
            m, down_p, gate_p, wqb_p, rank, recv_ag.data_ptr(), flag_os.data_ptr(), send_os.data_ptr(),
            ctrl.data_ptr(), slot_bytes, flag_stride, ep.data_ptr(), po.data_ptr(), 100000, pad_t.data_ptr(),
        ) == 0
        torch.cuda.synchronize()
        assert int(ep.item()) == 1 and int(ctrl.view(torch.int32)[5].item()) == valid * row_p * 16
        _assert_bit_identical(do3[:valid], torch.cat([t[:valid] for t in downs_clean], dim=-1), f"{tag} ag3 down[:valid]")
        _assert_bit_identical(go3[:valid], torch.cat([t[:valid] for t in gates_clean], dim=-1), f"{tag} ag3 gate[:valid]")
        _assert_bit_identical(wo3[:valid], torch.cat([t[:valid] for t in wqbs_clean], dim=-1), f"{tag} ag3 wqb[:valid]")
        if valid < m:
            _assert_all_zero_bytes(do3[valid:], f"{tag} ag3 down[valid:]")
            _assert_all_zero_bytes(go3[valid:], f"{tag} ag3 gate[valid:]")
            _assert_all_zero_bytes(wo3[valid:], f"{tag} ag3 wqb[valid:]")

        # 7. Split ar_bf16_start_vr + finish_vr on 2D [M, 1536]
        ar_row_p = (1536 * 2) // 16
        ar_sz_p = m * ar_row_p
        flag_os.view(world, 2, rails, -1)[:, 1, :, :4].view(torch.int32).fill_(1 ^ (valid * ar_row_p * 16))
        recv_ar = torch.full((world * 2 * slot_bytes,), 0x7F, dtype=torch.uint8, device=device)
        for src in range(1, world):
            off = (src * 2 + 1) * slot_bytes
            b = valid * 1536 * 2
            recv_ar[off : off + b].copy_(lats[src][:valid].contiguous().view(torch.uint8).reshape(-1))
        ar_out = torch.empty(m, 1536, dtype=torch.bfloat16, device=device)
        _prefill_nan_outputs((ar_out,))
        ctrl = torch.zeros(128, dtype=torch.uint8, device=device)
        ep = torch.zeros(1, dtype=torch.int32, device=device)
        sc = torch.zeros(1, dtype=torch.int32, device=device)
        tc = torch.zeros(1, dtype=torch.int32, device=device)
        po = torch.zeros(1, dtype=torch.int32, device=device)
        assert base_lib.roce_launch_ar_bf16_start_vr(
            1, ctypes.c_void_p(stream_ptr), lats[0].data_ptr(), ar_sz_p,
            send_os.data_ptr(), ctrl.data_ptr(), slot_bytes, ep.data_ptr(), sc.data_ptr(), po.data_ptr(),
            m, ar_row_p, pad_t.data_ptr(),
        ) == 0
        assert base_lib.roce_launch_ar_bf16_finish_vr(
            world, rails, 1, ctypes.c_void_p(stream_ptr), ar_out.data_ptr(), ar_sz_p, rank,
            recv_ar.data_ptr(), flag_os.data_ptr(), send_os.data_ptr(), ctrl.data_ptr(),
            slot_bytes, flag_stride, ep.data_ptr(), tc.data_ptr(), po.data_ptr(), 100000,
            m, ar_row_p, pad_t.data_ptr(),
        ) == 0
        torch.cuda.synchronize()
        assert int(ep.item()) == 1 and int(ctrl.view(torch.int32)[5].item()) == valid * ar_row_p * 16
        ref_ar = lats_clean[0][:valid].float().clone()
        for src in range(1, world):
            ref_ar = ref_ar + lats_clean[src][:valid].float()
        _assert_bit_identical(ar_out[:valid], ref_ar.bfloat16(), f"{tag} ar_bf16_vr[:valid]")
        if valid < m:
            _assert_all_zero_bytes(ar_out[valid:], f"{tag} ar_bf16_vr[valid:]")

        print(
            f"  PASS sim1gpu VALID_ROWS {tag:<14} (M={m:2d}, valid={valid:2d}): "
            f"1shot/lowreg/2shot(mg={'2sh' if want_ts_mg else '1sh'},ffn={'2sh' if want_ts_ffn else '1sh'})/"
            f"split_wr/split_ag3/split_ar 0-BIT-DIFF + DEAD-ROWS==0x00!",
            flush=True,
        )


# ============================================================================
# Part A: Single-GPU simulated verification (--simulate-1gpu)
# ============================================================================
def run_simulate_1gpu() -> None:
    device = torch.device("cuda", 0)
    torch.manual_seed(1234)
    base_lib = _load_fused_library()
    ts_lib = _load_twoshot_library()
    _print_ptxas_summary(lambda m: print(m, flush=True))

    slot_bytes = 2 * 1024 * 1024
    flag_stride = 128

    wl = torch.tensor([0.2, -0.3, 0.5], dtype=torch.float32, device=device)
    rl = torch.tensor([-0.4, 0.1, 0.6], dtype=torch.float32, device=device)
    r1 = torch.tensor([0.3, -0.2, 0.1], dtype=torch.float32, device=device)
    r2 = torch.tensor([-0.1, 0.4, -0.5], dtype=torch.float32, device=device)
    g1 = torch.randn(HIDDEN, dtype=torch.bfloat16, device=device) * 0.5 + 1.0
    g2 = torch.randn(HIDDEN, dtype=torch.bfloat16, device=device) * 0.5 + 1.0
    max_forget = 0.25
    eps1 = eps2 = 1e-6

    cases = [
        # (world, rails, s_dtype, m, update_fp32, gather_dg, flags_tuple)
        (8, 2, torch.bfloat16, 1, False, False, (0, 1, 0, 0, 0, 0)),
        (8, 2, torch.bfloat16, 6, False, True, (0, 1, 0, 0, 0, 0)),
        (8, 2, torch.bfloat16, 6, True, False, (0, 1, 0, 1, 1, 0)),
        (8, 2, torch.bfloat16, 6, True, False, (0, 1, 0, 0, 0, 0)),
        (8, 2, torch.bfloat16, 5, False, False, (1, 1, 0, 1, 1, 0)),
        (8, 2, torch.float32, 6, True, False, (0, 1, 0, 1, 1, 0)),
        (8, 2, torch.float32, 6, False, True, (0, 1, 0, 0, 0, 0)),
        (8, 2, torch.bfloat16, 8, False, True, (0, 1, 1, 0, 0, 0)),
        (8, 2, torch.bfloat16, 6, True, False, (0, 1, 1, 1, 1, 1)),
        (8, 1, torch.bfloat16, 6, True, False, (0, 1, 0, 1, 1, 0)),
        (4, 2, torch.bfloat16, 6, False, True, (0, 1, 0, 0, 0, 0)),
        (4, 2, torch.bfloat16, 6, True, False, (0, 1, 0, 1, 1, 0)),
        (4, 1, torch.float32, 5, False, False, (1, 1, 1, 1, 1, 1)),
    ]

    for world, rails, s_dtype, m, upd_fp32, gather_dg, (eu, sn1, q1, rd2, sn2, q2) in cases:
        flags = RoceWideResidual.encode_flags(
            has_extra_update=bool(eu),
            store_normed1=bool(sn1),
            quantize1=bool(q1),
            read2=bool(rd2),
            store_normed2=bool(sn2),
            quantize2=bool(q2),
        )
        rank = 0
        u_dtype = torch.float32 if upd_fp32 else torch.bfloat16
        partials = [
            torch.randn(m, HIDDEN, dtype=u_dtype, device=device) * 0.25
            for _ in range(world)
        ]
        streams = torch.randn(m, STREAMS * HIDDEN, dtype=s_dtype, device=device) * 0.25
        extra = torch.randn(m, HIDDEN, dtype=torch.bfloat16, device=device) * 0.25 if eu else None
        down_slices = [
            torch.randn(m, DOWN_TOTAL // world, dtype=torch.bfloat16, device=device) * 0.25
            for _ in range(world)
        ] if gather_dg else None
        gate_slices = [
            torch.randn(m, GATE_TOTAL // world, dtype=torch.float32, device=device) * 0.25
            for _ in range(world)
        ] if gather_dg else None

        grid_x = pick_grid_x(m, 8)
        grid_p1 = pick_twoshot_p1_grid_x(m, 8)
        padded_m = ((m + 127) // 128) * 128
        sf_size = padded_m * (HIDDEN // 32)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream

        def _alloc_outs():
            return (
                torch.empty_like(streams),
                torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device) if sn1 else None,
                torch.empty(m, HIDDEN, dtype=torch.uint8, device=device) if q1 else None,
                torch.full((sf_size,), 0xFF, dtype=torch.uint8, device=device) if q1 else None,
                torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device) if (rd2 and sn2) else None,
                torch.empty(m, HIDDEN, dtype=torch.uint8, device=device) if (rd2 and q2) else None,
                torch.full((sf_size,), 0xFF, dtype=torch.uint8, device=device) if (rd2 and q2) else None,
                torch.empty(m, DOWN_TOTAL, dtype=torch.bfloat16, device=device) if gather_dg else None,
                torch.empty(m, GATE_TOTAL, dtype=torch.float32, device=device) if gather_dg else None,
            )

        # --- 1. Reference: existing one-shot kernel ---
        recv_1 = torch.zeros(world * 2 * slot_bytes, dtype=torch.uint8, device=device)
        send_1 = torch.zeros(2 * slot_bytes, dtype=torch.uint8, device=device)
        flag_1 = torch.zeros(world * 2 * rails * flag_stride, dtype=torch.uint8, device=device)
        ctrl_1 = torch.zeros(128, dtype=torch.uint8, device=device)
        ep_1 = torch.zeros(1, dtype=torch.int32, device=device)
        sc_1 = torch.zeros(1, dtype=torch.int32, device=device)
        tc_1 = torch.zeros(1, dtype=torch.int32, device=device)
        po_1 = torch.zeros(1, dtype=torch.int32, device=device)
        elem_b = 4 if upd_fp32 else 2
        mixer_b = m * HIDDEN * elem_b
        down_b = m * (DOWN_TOTAL // world) * 2 if gather_dg else 0
        gate_b = m * (GATE_TOTAL // world) * 4 if gather_dg else 0
        for src in range(1, world):
            off = (src * 2 + 1) * slot_bytes
            recv_1[off : off + mixer_b].copy_(partials[src].view(torch.uint8).reshape(-1))
            if gather_dg:
                assert down_slices is not None and gate_slices is not None
                recv_1[off + mixer_b : off + mixer_b + down_b].copy_(
                    down_slices[src].view(torch.uint8).reshape(-1)
                )
                recv_1[off + mixer_b + down_b : off + mixer_b + down_b + gate_b].copy_(
                    gate_slices[src].view(torch.uint8).reshape(-1)
                )
            for rail in range(rails):
                foff = ((src * 2 + 1) * rails + rail) * flag_stride
                flag_1[foff : foff + 4].view(torch.int32).fill_(1 ^ (mixer_b + down_b + gate_b))

        o_ref = _alloc_outs()
        if gather_dg:
            assert down_slices is not None and gate_slices is not None
            rc = base_lib.roce_launch_fused_wide_residual_gather(
                world, rails, int(s_dtype == torch.bfloat16), flags, grid_x,
                ctypes.c_void_p(stream_ptr), partials[0].data_ptr(), m, rank,
                recv_1.data_ptr(), flag_1.data_ptr(), send_1.data_ptr(), ctrl_1.data_ptr(),
                slot_bytes, flag_stride, ep_1.data_ptr(), sc_1.data_ptr(), tc_1.data_ptr(),
                po_1.data_ptr(), 100000, streams.data_ptr(), wl.data_ptr(), rl.data_ptr(),
                max_forget, r1.data_ptr(), g1.data_ptr(), eps1,
                o_ref[0].data_ptr(), 0 if o_ref[1] is None else o_ref[1].data_ptr(),
                0 if o_ref[2] is None else o_ref[2].data_ptr(),
                0 if o_ref[3] is None else o_ref[3].data_ptr(),
                down_slices[0].data_ptr(), gate_slices[0].data_ptr(),
                o_ref[7].data_ptr(), o_ref[8].data_ptr(),
            )
        else:
            fn = base_lib.roce_launch_fused_wide_residual_fp32 if upd_fp32 else base_lib.roce_launch_fused_wide_residual
            rc = fn(
                world, rails, int(s_dtype == torch.bfloat16), flags, grid_x,
                ctypes.c_void_p(stream_ptr), partials[0].data_ptr(), m, rank,
                recv_1.data_ptr(), flag_1.data_ptr(), send_1.data_ptr(), ctrl_1.data_ptr(),
                slot_bytes, flag_stride, ep_1.data_ptr(), sc_1.data_ptr(), tc_1.data_ptr(),
                po_1.data_ptr(), 100000, streams.data_ptr(),
                0 if extra is None else extra.data_ptr(), wl.data_ptr(), rl.data_ptr(),
                max_forget, r1.data_ptr(), g1.data_ptr(), eps1,
                0 if not rd2 else r2.data_ptr(), 0 if not rd2 else g2.data_ptr(),
                eps2 if rd2 else 0.0, o_ref[0].data_ptr(),
                0 if o_ref[1] is None else o_ref[1].data_ptr(),
                0 if o_ref[2] is None else o_ref[2].data_ptr(),
                0 if o_ref[3] is None else o_ref[3].data_ptr(),
                0 if o_ref[4] is None else o_ref[4].data_ptr(),
                0 if o_ref[5] is None else o_ref[5].data_ptr(),
                0 if o_ref[6] is None else o_ref[6].data_ptr(),
            )
        assert rc == 0
        torch.cuda.synchronize()

        # --- 2. One-shot low-reg + block-0-poll ---
        # The reference launch already populated its slot and doorbell. Give
        # lowreg fresh buffers so a missed store cannot pass by inheritance.
        send_lr = torch.full_like(send_1, 0xA5)
        ctrl_lr = torch.zeros_like(ctrl_1)
        ep_lr = torch.zeros(1, dtype=torch.int32, device=device)
        sc_lr = torch.zeros(1, dtype=torch.int32, device=device)
        tc_lr = torch.zeros(1, dtype=torch.int32, device=device)
        po_lr = torch.zeros(1, dtype=torch.int32, device=device)
        sw_lr = torch.zeros(2, dtype=torch.int32, device=device)
        o_lr = _alloc_outs()
        rc = ts_lib.roce_launch_fused_wide_residual_lowreg(
            world, rails, int(s_dtype == torch.bfloat16), int(upd_fp32), int(gather_dg),
            flags, grid_x, ctypes.c_void_p(stream_ptr), partials[0].data_ptr(), m, rank,
            recv_1.data_ptr(), flag_1.data_ptr(), send_lr.data_ptr(), ctrl_lr.data_ptr(),
            slot_bytes, flag_stride, ep_lr.data_ptr(), sc_lr.data_ptr(), tc_lr.data_ptr(),
            po_lr.data_ptr(), 100000, sw_lr.data_ptr(), sw_lr.data_ptr() + 4,
            streams.data_ptr(), 0 if extra is None else extra.data_ptr(),
            wl.data_ptr(), rl.data_ptr(), max_forget, r1.data_ptr(), g1.data_ptr(), eps1,
            0 if not rd2 else r2.data_ptr(), 0 if not rd2 else g2.data_ptr(),
            eps2 if rd2 else 0.0, o_lr[0].data_ptr(),
            0 if o_lr[1] is None else o_lr[1].data_ptr(),
            0 if o_lr[2] is None else o_lr[2].data_ptr(),
            0 if o_lr[3] is None else o_lr[3].data_ptr(),
            0 if o_lr[4] is None else o_lr[4].data_ptr(),
            0 if o_lr[5] is None else o_lr[5].data_ptr(),
            0 if o_lr[6] is None else o_lr[6].data_ptr(),
            0 if not gather_dg else down_slices[0].data_ptr(),
            0 if not gather_dg else gate_slices[0].data_ptr(),
            0 if o_lr[7] is None else o_lr[7].data_ptr(),
            0 if o_lr[8] is None else o_lr[8].data_ptr(),
        )
        assert rc == 0
        torch.cuda.synchronize()
        assert int(ep_lr.item()) == 1 and int(po_lr.item()) == 0
        # The last CTA clears both kernel-local latches before advancing
        # epoch. With one CTA they never need to be set.
        _assert_all_zero_bytes(sw_lr, "lowreg doorbell/ready latches")
        assert int(sc_lr.item()) == int(tc_lr.item()) == grid_x
        packet = mixer_b + down_b + gate_b
        ctrl = ctrl_lr.view(torch.int32).tolist()
        assert ctrl[0] == 1 and ctrl[1] == ctrl[5] == packet and ctrl[2] == 0, ctrl
        slot = slice(slot_bytes, slot_bytes + packet)
        _assert_bit_identical(send_lr[slot], send_1[slot], "lowreg staged packet vs oneshot")

        # --- 3. Two-shot (Phase 1 RS in slot=1, Phase 2 AG in slot=0) ---
        recv_2 = torch.zeros(world * 2 * slot_bytes, dtype=torch.uint8, device=device)
        send_2 = torch.zeros(2 * slot_bytes, dtype=torch.uint8, device=device)
        flag_2 = torch.zeros(world * 2 * rails * flag_stride, dtype=torch.uint8, device=device)
        ctrl_2 = torch.zeros(128, dtype=torch.uint8, device=device)
        ep_2 = torch.zeros(1, dtype=torch.int32, device=device)
        sc_2 = torch.zeros(1, dtype=torch.int32, device=device)
        tc_2 = torch.zeros(1, dtype=torch.int32, device=device)
        po_2 = torch.zeros(1, dtype=torch.int32, device=device)
        sw_2 = torch.zeros(2, dtype=torch.int32, device=device)

        slice_w = HIDDEN // world
        slice_b = m * slice_w * elem_b
        # Pre-populate peer Phase 1 scatter arrivals into recv[src, slot=1] (slice 0 for rank=0 + down/gate)
        for src in range(1, world):
            off1 = (src * 2 + 1) * slot_bytes
            sl0 = partials[src][:, :slice_w].contiguous()
            recv_2[off1 : off1 + slice_b].copy_(sl0.view(torch.uint8).reshape(-1))
            if gather_dg:
                assert down_slices is not None and gate_slices is not None
                recv_2[off1 + slice_b : off1 + slice_b + down_b].copy_(
                    down_slices[src].view(torch.uint8).reshape(-1)
                )
                recv_2[off1 + slice_b + down_b : off1 + slice_b + down_b + gate_b].copy_(
                    gate_slices[src].view(torch.uint8).reshape(-1)
                )
            for rail in range(rails):
                foff1 = ((src * 2 + 1) * rails + rail) * flag_stride
                flag_2[foff1 : foff1 + 4].view(torch.int32).fill_(1 ^ (slice_b + down_b + gate_b) ^ 4)

            # Pre-populate peer Phase 2 reduced slices into recv[owner=src, slot=0]
            # (strict rank order src_r = 0..world-1 in FP32, rounded to BF16 if not upd_fp32)
            acc_sl = partials[0][:, src * slice_w : (src + 1) * slice_w].float().clone()
            for r_i in range(1, world):
                acc_sl = acc_sl + partials[r_i][:, src * slice_w : (src + 1) * slice_w].float()
            red_sl = acc_sl.contiguous() if upd_fp32 else acc_sl.bfloat16().contiguous()
            off2 = (src * 2 + 0) * slot_bytes
            recv_2[off2 : off2 + slice_b].copy_(red_sl.view(torch.uint8).reshape(-1))
            for rail in range(rails):
                foff2 = ((src * 2 + 0) * rails + rail) * flag_stride
                flag_2[foff2 : foff2 + 4].view(torch.int32).fill_(2 ^ slice_b)

        o_ts = _alloc_outs()
        rc = ts_lib.roce_launch_fused_wide_residual_twoshot(
            world, rails, int(s_dtype == torch.bfloat16), int(upd_fp32), int(gather_dg),
            flags, grid_p1, grid_x, ctypes.c_void_p(stream_ptr), partials[0].data_ptr(), m, rank,
            recv_2.data_ptr(), flag_2.data_ptr(), send_2.data_ptr(), ctrl_2.data_ptr(),
            slot_bytes, flag_stride, ep_2.data_ptr(), sc_2.data_ptr(), tc_2.data_ptr(),
            po_2.data_ptr(), 100000, sw_2.data_ptr() + 4,
            streams.data_ptr(), 0 if extra is None else extra.data_ptr(),
            wl.data_ptr(), rl.data_ptr(), max_forget, r1.data_ptr(), g1.data_ptr(), eps1,
            0 if not rd2 else r2.data_ptr(), 0 if not rd2 else g2.data_ptr(),
            eps2 if rd2 else 0.0, o_ts[0].data_ptr(),
            0 if o_ts[1] is None else o_ts[1].data_ptr(),
            0 if o_ts[2] is None else o_ts[2].data_ptr(),
            0 if o_ts[3] is None else o_ts[3].data_ptr(),
            0 if o_ts[4] is None else o_ts[4].data_ptr(),
            0 if o_ts[5] is None else o_ts[5].data_ptr(),
            0 if o_ts[6] is None else o_ts[6].data_ptr(),
            0 if not gather_dg else down_slices[0].data_ptr(),
            0 if not gather_dg else gate_slices[0].data_ptr(),
            0 if o_ts[7] is None else o_ts[7].data_ptr(),
            0 if o_ts[8] is None else o_ts[8].data_ptr(),
        )
        assert rc == 0
        torch.cuda.synchronize()

        assert int(ep_2.item()) == 2, f"Expected epoch=2, got {ep_2.item()}"
        assert int(po_2.item()) == 0, "Unexpected poison"
        _assert_all_zero_bytes(sw_2, "twoshot latches")
        ctrl_i32 = ctrl_2.view(torch.int32).cpu().tolist()
        peer_b = slice_b + down_b + gate_b
        assert ctrl_i32[0] == 2, f"ctrl[0]={ctrl_i32[0]}"
        assert ctrl_i32[5] == (peer_b | 4), ctrl_i32
        assert ctrl_i32[4] == slice_b, f"ctrl[4](slot0_nbytes)={ctrl_i32[4]} != {slice_b}"

        # Verify every byte of send[slot1] peer slices staged by Kernel 1!
        for p in range(1, world):
            p_off = slot_bytes + p * peer_b
            want_p = partials[0][:, p * slice_w : (p + 1) * slice_w].contiguous().view(torch.uint8).reshape(-1)
            _assert_bit_identical(send_2[p_off : p_off + slice_b], want_p, f"send[slot1] peer={p} slice")
            if gather_dg:
                assert down_slices is not None and gate_slices is not None
                _assert_bit_identical(
                    send_2[p_off + slice_b : p_off + slice_b + down_b],
                    down_slices[0].view(torch.uint8).reshape(-1),
                    f"send[slot1] peer={p} down",
                )
                _assert_bit_identical(
                    send_2[p_off + slice_b + down_b : p_off + peer_b],
                    gate_slices[0].view(torch.uint8).reshape(-1),
                    f"send[slot1] peer={p} gate",
                )

        # Verify 0-bit diff between one-shot, one-shot lowreg, and two-shot!
        names = ("new_streams", "out1", "q1", "scale1", "out2", "q2", "scale2", "down_out", "gate_out")
        for idx, nm in enumerate(names):
            if o_ref[idx] is not None:
                _assert_bit_identical(o_lr[idx], o_ref[idx], f"lowreg vs oneshot ({nm})")
                _assert_bit_identical(o_ts[idx], o_ref[idx], f"twoshot vs oneshot ({nm})")

        # Compare against FP64 reference.
        ref_ns64, ref_o1_64, ref_o2_64 = _ref_fp64(
            partials, streams, extra, wl, rl, max_forget, r1, g1, eps1,
            r2 if rd2 else None, g2 if rd2 else None, eps2,
        )
        ns_max, ns_rel = _err_vs_fp64(o_ts[0], ref_ns64)
        o1_str = ""
        if o_ts[1] is not None:
            o1_max, o1_rel = _err_vs_fp64(o_ts[1], ref_o1_64)
            o1_str = f" o1_fp64=(max={o1_max:.5f}, rel={o1_rel:.6f})"
        print(
            f"  PASS sim1gpu W={world} R={rails} {str(s_dtype).split('.')[-1]:8s} M={m} "
            f"{'FP32' if upd_fp32 else ('GATH' if gather_dg else 'BF16')} fl=0x{flags:02x}: "
            f"0-BIT-DIFF vs 1shot | ns_fp64=(max={ns_max:.5f}, rel={ns_rel:.6f}){o1_str}",
            flush=True,
        )

    _run_sim1gpu_valid_rows_tests(
        base_lib, ts_lib, device, wl, rl, r1, r2, g1, g2, max_forget, eps1, eps2
    )
    print("\nALL --simulate-1gpu TWO-SHOT, LOW-REG & VALID-ROWS FUSED WIDE-RESIDUAL TESTS PASSED!", flush=True)


# ============================================================================
# Part B: Live 8-rank (or 4-rank) correctness + isolated & memory-load bench
# ============================================================================
def _make_vllm_config(tp_size: int, master_addr: str, master_port: int):
    from vllm.config import (
        CompilationConfig,
        DeviceConfig,
        LoadConfig,
        ParallelConfig,
        VllmConfig,
    )

    vllm_config = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=tp_size,
            nnodes=tp_size,
            distributed_executor_backend="mp",
            master_addr=master_addr,
            master_port=master_port,
        ),
        device_config=DeviceConfig("cuda"),
        load_config=LoadConfig(),
        compilation_config=CompilationConfig(custom_ops=["all"]),
    )
    vllm_config.model_config = None
    vllm_config.quant_config = None
    vllm_config.cache_config = SimpleNamespace(block_size=64)
    vllm_config.scheduler_config = SimpleNamespace(
        max_num_batched_tokens=2048, max_num_seqs=8
    )
    return vllm_config


def _bench_graph_us(
    op_fn,
    roce_comm,
    cpu_group,
    device: torch.device,
    *,
    ops: int,
    warmup: int,
    iters: int,
    flush_bufs: tuple[torch.Tensor, torch.Tensor] | None = None,
    flush_baseline_us: float = 0.0,
    concurrent_bufs: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[float, float, float]:
    """Capture `ops` replays in a CUDA graph and return `(rank0_med_us, max_rank_med_us, rank0_p90_us)`.

    When ``concurrent_bufs`` is set, a background CUDA graph on ``aux_stream``
    continuously streams DRAM traffic across the entire ``g.replay()`` window,
    while ``ev_s..ev_e`` times ONLY the collectives on ``stream`` (never waiting
    on ``aux_stream`` to finish).
    """
    # Ensure any default-stream tensor initializations or pad_buf mutations
    # complete on all ranks before the non-blocking benchmark stream runs.
    torch.cuda.synchronize(device)
    dist.barrier(group=cpu_group)

    stream = torch.cuda.Stream(device=device)
    aux_stream = torch.cuda.Stream(device=device) if concurrent_bufs is not None else None
    ev_mem_started = torch.cuda.Event() if aux_stream is not None else None

    def _body():
        for _ in range(ops):
            if flush_bufs is not None:
                torch.add(flush_bufs[0], 1.0, out=flush_bufs[1])
            op_fn(stream)

    with torch.cuda.stream(stream):
        op_fn(stream)
        op_fn(stream)
    torch.cuda.synchronize(device)
    dist.barrier(group=cpu_group)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), roce_comm.capture(stream):
        with torch.cuda.graph(g, stream=stream):
            _body()

    g_mem = None
    if aux_stream is not None and concurrent_bufs is not None:
        with torch.cuda.stream(aux_stream):
            torch.mul(concurrent_bufs[0], 1.0001, out=concurrent_bufs[1])
        torch.cuda.synchronize(device)
        # 24 x 32 MB = 768 MB continuous LPDDR5x streaming (~3 ms on GB10),
        # outlasting any 30-op collective graph so every op sees live DRAM load.
        g_mem = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_mem, stream=aux_stream):
            for _ in range(24):
                torch.mul(concurrent_bufs[0], 1.0001, out=concurrent_bufs[1])
    torch.cuda.synchronize(device)
    dist.barrier(group=cpu_group)

    with torch.cuda.stream(stream):
        for _ in range(warmup):
            g.replay()
    torch.cuda.synchronize(device)
    roce_comm.check_health()
    dist.barrier(group=cpu_group)

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    samples: list[float] = []
    for _ in range(iters):
        if g_mem is not None and aux_stream is not None and concurrent_bufs is not None:
            assert ev_mem_started is not None
            with torch.cuda.stream(aux_stream):
                # Prime 1 streaming pass before releasing main stream so LPDDR5x
                # is already saturated when op 0 starts.
                torch.mul(concurrent_bufs[0], 1.0001, out=concurrent_bufs[1])
                ev_mem_started.record(aux_stream)
                g_mem.replay()
            with torch.cuda.stream(stream):
                stream.wait_event(ev_mem_started)
                ev_s.record(stream)
                g.replay()
                ev_e.record(stream)
            torch.cuda.synchronize(device)
        else:
            with torch.cuda.stream(stream):
                ev_s.record(stream)
                g.replay()
                ev_e.record(stream)
                stream.synchronize()
        per_op = (ev_s.elapsed_time(ev_e) * 1000.0 - flush_baseline_us) / ops
        samples.append(per_op)
    roce_comm.check_health()
    del g
    if g_mem is not None:
        del g_mem

    s = sorted(samples)
    med = statistics.median(s)
    p90 = s[min(len(s) - 1, int(0.9 * (len(s) - 1)))]
    all_meds = [0.0] * dist.get_world_size(group=cpu_group)
    dist.all_gather_object(all_meds, med, group=cpu_group)
    return all_meds[0], max(all_meds), p90


def _measure_flush_baseline_us(
    flush_bufs: tuple[torch.Tensor, torch.Tensor],
    device: torch.device,
    *,
    ops: int,
    warmup: int,
    iters: int,
) -> float:
    torch.cuda.synchronize(device)
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        torch.add(flush_bufs[0], 1.0, out=flush_bufs[1])
    torch.cuda.synchronize(device)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        for _ in range(ops):
            torch.add(flush_bufs[0], 1.0, out=flush_bufs[1])
    torch.cuda.synchronize(device)
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            g.replay()
    torch.cuda.synchronize(device)
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    vals = []
    with torch.cuda.stream(stream):
        for _ in range(iters):
            ev_s.record(stream)
            g.replay()
            ev_e.record(stream)
            stream.synchronize()
            vals.append(ev_s.elapsed_time(ev_e) * 1000.0)
    del g
    return statistics.median(vals)


def run_distributed(args: argparse.Namespace) -> None:
    from vllm.config import set_current_vllm_config
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        get_tp_group,
        init_distributed_environment,
        initialize_model_parallel,
    )

    rank, world_size, master_addr, master_port = _resolve_dist_env(args)
    assert world_size in (4, 8), f"Expected world_size in (4, 8), got {world_size}"
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)

    os.environ.setdefault("VLLM_ROCENANTE_ALLREDUCE", "1")
    os.environ.setdefault("VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL", "1")
    if not os.getenv("B12X_ROCE_CACHE_DIR") and os.path.isdir("/cache") and os.access("/cache", os.W_OK):
        os.environ["B12X_ROCE_CACHE_DIR"] = "/cache/b12x/roce"
    os.environ.setdefault("B12X_ROCE_SPIN_LIMIT", "200000000")

    vllm_cfg = _make_vllm_config(world_size, master_addr, master_port)
    with set_current_vllm_config(vllm_cfg):
        faulthandler.enable()
        faulthandler.dump_traceback_later(180, repeat=True)
        init_distributed_environment(
            world_size=world_size,
            rank=rank,
            distributed_init_method=f"tcp://{master_addr}:{master_port}",
            local_rank=0,
        )
        initialize_model_parallel(
            tensor_model_parallel_size=world_size,
            pipeline_model_parallel_size=1,
        )
        faulthandler.cancel_dump_traceback_later()

    tp_group = get_tp_group()
    cpu_group = tp_group.cpu_group
    roce_comm = tp_group.device_communicator.roce_ar_comm
    assert roce_comm is not None and not roce_comm.disabled

    def log(msg: str) -> None:
        if rank == 0:
            print(msg, flush=True)

    try:
        fused_op = RoceWideResidual(roce_comm, HIDDEN, STREAMS)
        fused_op.prepare_twoshot()

        my_stats = roce_comm.stats()
        all_stats: list[dict] = [None] * world_size  # type: ignore[list-item]
        dist.all_gather_object(all_stats, my_stats, group=cpu_group)

        log(
            f"=== TP{world_size} ROCENANTE TWO-SHOT WIDE-RESIDUAL TEST "
            f"(rails={roce_comm.raw_runtime.rail_count}, "
            f"HUGEPAGES={os.getenv('B12X_ROCE_HUGEPAGES', '0')}, "
            f"PROXY_RT={os.getenv('B12X_ROCE_PROXY_RT', '0')}, "
            f"PROXY_TUNE={os.getenv('B12X_ROCE_PROXY_TUNE', '0')}, "
            f"ROTATE_PEERS={os.getenv('B12X_ROCE_ROTATE_PEERS', '0')}) ==="
        )
        _print_ptxas_summary(log)
        log("=== PER-RANK RDMA REGION & PROXY STATUS ===")
        for r, st in enumerate(all_stats):
            hp = st.get("region_hugepages", {})
            log(
                f"  rank {r}: hp_mode={hp.get('mode','?')} aligned2MB={hp.get('aligned_2mb','?')} "
                f"anonHuge={hp.get('anon_huge_kb',0)}kB kPage={hp.get('kernel_page_kb',0)}kB "
                f"size={hp.get('size_kb',0)}kB | proxy_rt={st.get('proxy_rt_status','?')} "
                f"pin_cpu={st.get('proxy_pin_cpu',-1)}"
            )

        # Shared fixed parameters (identical across ranks via fixed seed)
        g_shared = torch.Generator(device="cpu").manual_seed(20261228)
        wl = torch.tensor([0.2, -0.3, 0.5], dtype=torch.float32, device=device)
        rl = torch.tensor([-0.4, 0.1, 0.6], dtype=torch.float32, device=device)
        r1 = torch.tensor([0.3, -0.2, 0.1], dtype=torch.float32, device=device)
        r2 = torch.tensor([-0.1, 0.4, -0.5], dtype=torch.float32, device=device)
        g1 = (torch.randn(HIDDEN, generator=g_shared) * 0.5 + 1.0).to(device=device, dtype=torch.bfloat16)
        g2 = (torch.randn(HIDDEN, generator=g_shared) * 0.5 + 1.0).to(device=device, dtype=torch.bfloat16)
        max_forget = 0.25
        eps1 = eps2 = 1e-6

        fl_r1 = RoceWideResidual.encode_flags(
            has_extra_update=False, store_normed1=True, quantize1=False,
            read2=False, store_normed2=False, quantize2=False,
        )
        fl_r2 = RoceWideResidual.encode_flags(
            has_extra_update=False, store_normed1=True, quantize1=False,
            read2=True, store_normed2=True, quantize2=False,
        )
        fl_r2_q = RoceWideResidual.encode_flags(
            has_extra_update=False, store_normed1=True, quantize1=True,
            read2=True, store_normed2=True, quantize2=True,
        )

        # =====================================================================
        # PART 1: EXACTNESS (bit-identical across 8 ranks + 0-bit vs 1-shot + FP64 error)
        # =====================================================================
        log("\n=== PART 1: BIT-EXACTNESS ACROSS ALL RANKS & ERROR VS FP64 ===")
        log(
            f"{'Payload':<18} {'M':>2} | {'AllRanks':<10} {'vs1Shot':<10} | "
            f"{'ns MaxErr64':>11} {'ns RelL2_64':>11} | {'o1 MaxErr64':>11} {'o1 RelL2_64':>11}"
        )
        log("-" * 98)

        def _check_all_ranks_bit_exact(
            t: torch.Tensor,
            label: str,
            *,
            valid_rows: int | None = None,
            extra_info: str = "",
        ) -> None:
            raw = t.contiguous().view(torch.uint8).cpu()
            gathered = [torch.empty_like(raw) for _ in range(world_size)]
            dist.all_gather(gathered, raw, group=cpu_group)
            all_valids: list[int | None] | None = None
            if valid_rows is not None:
                all_valids = [None] * world_size
                dist.all_gather_object(all_valids, int(valid_rows), group=cpu_group)
            n_rows = t.shape[0] if t.ndim >= 1 else 1
            for r_i in range(1, world_size):
                diffs = int((gathered[r_i] != gathered[0]).sum().item())
                if diffs != 0:
                    g0_2d = gathered[0].reshape(n_rows, -1)
                    gr_2d = gathered[r_i].reshape(n_rows, -1)
                    row_b = g0_2d.shape[1]
                    bad_rows = []
                    for r_idx in range(n_rows):
                        rd = int((gr_2d[r_idx] != g0_2d[r_idx]).sum().item())
                        if rd > 0:
                            bad_rows.append(f"row={r_idx}:{rd}/{row_b}B")
                    v_str = f" all_rank_valids={all_valids}" if all_valids is not None else ""
                    e_str = f" {extra_info}" if extra_info else ""
                    msg = (
                        f"[rank={rank}] {label}: rank {r_i} differs from rank 0 by {diffs} bytes! "
                        f"differing_rows={bad_rows}{v_str}{e_str}"
                    )
                    print(f"FAIL {msg}", flush=True)
                    raise AssertionError(msg)

        for m in BENCH_M_VALUES:
            g_rank = torch.Generator(device="cpu").manual_seed(9000 + rank * 131 + m * 17)
            g_com = torch.Generator(device="cpu").manual_seed(7000 + m * 17)
            streams_bf16 = (torch.randn(m, STREAMS * HIDDEN, generator=g_com) * 0.25).to(device=device, dtype=torch.bfloat16)
            part_bf16 = (torch.randn(m, HIDDEN, generator=g_rank) * 0.25).to(device=device, dtype=torch.bfloat16)
            part_fp32 = (torch.randn(m, HIDDEN, generator=g_rank) * 0.25).to(device=device, dtype=torch.float32)
            down_sl = (torch.randn(m, DOWN_TOTAL // world_size, generator=g_rank) * 0.25).to(device=device, dtype=torch.bfloat16)
            gate_sl = (torch.randn(m, GATE_TOTAL // world_size, generator=g_rank) * 0.25).to(device=device, dtype=torch.float32)

            # Gather full inputs on CPU for FP64 ground truth
            all_bf16 = [torch.empty_like(part_bf16.cpu()) for _ in range(world_size)]
            all_fp32 = [torch.empty_like(part_fp32.cpu()) for _ in range(world_size)]
            all_down = [torch.empty_like(down_sl.cpu()) for _ in range(world_size)]
            all_gate = [torch.empty_like(gate_sl.cpu()) for _ in range(world_size)]
            dist.all_gather(all_bf16, part_bf16.cpu(), group=cpu_group)
            dist.all_gather(all_fp32, part_fp32.cpu(), group=cpu_group)
            dist.all_gather(all_down, down_sl.cpu(), group=cpu_group)
            dist.all_gather(all_gate, gate_sl.cpu(), group=cpu_group)

            # --- 1a. Mixer BF16 + Gather ---
            outs_mg = {}
            for mode, env_map in (
                ("1shot", {"VLLM_ROCENANTE_WIDE_TWO_SHOT": "0", "VLLM_ROCENANTE_WIDE_LOW_REG": "0"}),
                ("lowreg", {"VLLM_ROCENANTE_WIDE_TWO_SHOT": "0", "VLLM_ROCENANTE_WIDE_LOW_REG": "1"}),
                ("2shot", {"VLLM_ROCENANTE_WIDE_TWO_SHOT": "1", "VLLM_ROCENANTE_WIDE_TWO_SHOT_MIN_BYTES": "0", "VLLM_ROCENANTE_WIDE_LOW_REG": "0"}),
            ):
                os.environ.update(env_map)
                ns = torch.empty_like(streams_bf16)
                o1 = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device)
                do = torch.empty(m, DOWN_TOTAL, dtype=torch.bfloat16, device=device)
                go = torch.empty(m, GATE_TOTAL, dtype=torch.float32, device=device)
                fused_op.run_into_with_gather(
                    partial=part_bf16, streams=streams_bf16,
                    write_logit=wl, retention_logit=rl, max_forget=max_forget,
                    read_logit1=r1, gamma1=g1, eps1=eps1, flags=fl_r1,
                    down_slice=down_sl, gate_slice=gate_sl,
                    outputs=(ns, o1, None, None, do, go),
                )
                torch.cuda.synchronize(device)
                outs_mg[mode] = (ns, o1, do, go)

            for idx, nm in enumerate(("ns", "o1", "down", "gate")):
                _check_all_ranks_bit_exact(outs_mg["2shot"][idx], f"mixer_gather M={m} {nm}")
                _assert_bit_identical(outs_mg["2shot"][idx], outs_mg["1shot"][idx], f"2shot vs 1shot M={m} {nm}")
                _assert_bit_identical(outs_mg["lowreg"][idx], outs_mg["1shot"][idx], f"lowreg vs 1shot M={m} {nm}")
            # Verify gathered down/gate exact match to concatenated CPU slices!
            _assert_bit_identical(outs_mg["2shot"][2].cpu(), torch.cat(all_down, dim=-1), f"down exact M={m}")
            _assert_bit_identical(outs_mg["2shot"][3].cpu(), torch.cat(all_gate, dim=-1), f"gate exact M={m}")

            ref_ns64, ref_o1_64, _ = _ref_fp64(
                all_bf16, streams_bf16.cpu(), None, wl.cpu(), rl.cpu(), max_forget, r1.cpu(), g1.cpu(), eps1
            )
            ns_max, ns_rel = _err_vs_fp64(outs_mg["2shot"][0].cpu(), ref_ns64)
            o1_max, o1_rel = _err_vs_fp64(outs_mg["2shot"][1].cpu(), ref_o1_64)
            log(
                f"{'Mixer BF16+Gather':<18} {m:>2} | {'0-BIT-DIFF':<10} {'0-BIT-DIFF':<10} | "
                f"{ns_max:>11.5f} {ns_rel:>11.6f} | {o1_max:>11.5f} {o1_rel:>11.6f}"
            )

            # --- 1b. FFN FP32 (r2) ---
            outs_ffn = {}
            for mode, env_map in (
                ("1shot", {"VLLM_ROCENANTE_WIDE_TWO_SHOT": "0", "VLLM_ROCENANTE_WIDE_LOW_REG": "0"}),
                ("lowreg", {"VLLM_ROCENANTE_WIDE_TWO_SHOT": "0", "VLLM_ROCENANTE_WIDE_LOW_REG": "1"}),
                ("2shot", {"VLLM_ROCENANTE_WIDE_TWO_SHOT": "1", "VLLM_ROCENANTE_WIDE_TWO_SHOT_MIN_BYTES": "0", "VLLM_ROCENANTE_WIDE_LOW_REG": "0"}),
            ):
                os.environ.update(env_map)
                ns = torch.empty_like(streams_bf16)
                o1 = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device)
                o2 = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device)
                fused_op.run_into(
                    partial=part_fp32, streams=streams_bf16, extra_update=None,
                    write_logit=wl, retention_logit=rl, max_forget=max_forget,
                    read_logit1=r1, gamma1=g1, eps1=eps1,
                    read_logit2=r2, gamma2=g2, eps2=eps2,
                    flags=fl_r2, outputs=(ns, o1, None, None, o2, None, None),
                    update_is_fp32=True,
                )
                torch.cuda.synchronize(device)
                outs_ffn[mode] = (ns, o1, o2)

            for idx, nm in enumerate(("ns", "o1", "o2")):
                _check_all_ranks_bit_exact(outs_ffn["2shot"][idx], f"ffn_fp32 M={m} {nm}")
                _assert_bit_identical(outs_ffn["2shot"][idx], outs_ffn["1shot"][idx], f"ffn 2shot vs 1shot M={m} {nm}")
                _assert_bit_identical(outs_ffn["lowreg"][idx], outs_ffn["1shot"][idx], f"ffn lowreg vs 1shot M={m} {nm}")

            ref_ns64, ref_o1_64, ref_o2_64 = _ref_fp64(
                all_fp32, streams_bf16.cpu(), None, wl.cpu(), rl.cpu(), max_forget,
                r1.cpu(), g1.cpu(), eps1, r2.cpu(), g2.cpu(), eps2,
            )
            ns_max, ns_rel = _err_vs_fp64(outs_ffn["2shot"][0].cpu(), ref_ns64)
            o1_max, o1_rel = _err_vs_fp64(outs_ffn["2shot"][1].cpu(), ref_o1_64)
            log(
                f"{'FFN FP32 (r2)':<18} {m:>2} | {'0-BIT-DIFF':<10} {'0-BIT-DIFF':<10} | "
                f"{ns_max:>11.5f} {ns_rel:>11.6f} | {o1_max:>11.5f} {o1_rel:>11.6f}"
            )

        # Extra check: MXFP8 dual-read + FP32 streams at M=6
        # Use identical seed across ranks for shared streams and rank-specific seed for partial!
        os.environ["VLLM_ROCENANTE_WIDE_TWO_SHOT"] = "1"
        os.environ["VLLM_ROCENANTE_WIDE_TWO_SHOT_MIN_BYTES"] = "0"
        m = 6
        sf_size = 128 * (HIDDEN // 32)
        g_q_com = torch.Generator(device="cpu").manual_seed(77777)
        g_q_rk = torch.Generator(device="cpu").manual_seed(88888 + rank * 97)
        s_fp32 = (torch.randn(m, STREAMS * HIDDEN, generator=g_q_com) * 0.25).to(device=device, dtype=torch.float32)
        p_fp32 = (torch.randn(m, HIDDEN, generator=g_q_rk) * 0.25).to(device=device, dtype=torch.float32)
        ns_q = torch.empty_like(s_fp32)
        o1_q = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device)
        q1_q = torch.empty(m, HIDDEN, dtype=torch.uint8, device=device)
        s1_q = torch.empty(sf_size, dtype=torch.uint8, device=device)
        o2_q = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device)
        q2_q = torch.empty(m, HIDDEN, dtype=torch.uint8, device=device)
        s2_q = torch.empty(sf_size, dtype=torch.uint8, device=device)
        fused_op.run_into(
            partial=p_fp32, streams=s_fp32, extra_update=None,
            write_logit=wl, retention_logit=rl, max_forget=max_forget,
            read_logit1=r1, gamma1=g1, eps1=eps1,
            read_logit2=r2, gamma2=g2, eps2=eps2,
            flags=fl_r2_q, outputs=(ns_q, o1_q, q1_q, s1_q, o2_q, q2_q, s2_q),
            update_is_fp32=True,
        )
        torch.cuda.synchronize(device)
        _check_all_ranks_bit_exact(ns_q, "fp32_streams_mxfp8 ns")
        _check_all_ranks_bit_exact(q1_q, "fp32_streams_mxfp8 q1")
        _check_all_ranks_bit_exact(s1_q, "fp32_streams_mxfp8 s1")
        _check_all_ranks_bit_exact(q2_q, "fp32_streams_mxfp8 q2")
        _check_all_ranks_bit_exact(s2_q, "fp32_streams_mxfp8 s2")
        log("  PASS FP32-streams + MXFP8 dual-read two-shot: 0-BIT-DIFF across all ranks")

        # Verify proxy scatter counter incremented
        st_after = roce_comm.stats()
        assert st_after.get("scatter_ops_posted", 0) > 0, "Expected scatter_ops_posted > 0!"
        log(f"  PASS proxy scatter_ops_posted={st_after['scatter_ops_posted']} (total ops={st_after['ops_posted']})")

        # =====================================================================
        # PART 1B: VLLM_ROCENANTE_WIDE_VALID_ROWS=1 — GARBAGE DEAD-ROW TORTURE,
        #          MULTI-USER BATCHING, SPLIT PAIRS & STATIC-GRAPH DYNAMIC SWITCH
        # =====================================================================
        log("\n=== PART 1B: VLLM_ROCENANTE_WIDE_VALID_ROWS=1 (GARBAGE DEAD ROWS + MULTI-USER + SPLIT + DYNAMIC 1sh/2sh) ===")
        vr_cases = [
            ("1u_cap_allpad", [True] * 6, [0]),
            ("1u_M6_v2", [False, False, True, True, True, True], [0, 1]),
            ("1u_M6_v3", [False, False, False, True, True, True], [0, 1, 2]),
            ("1u_M6_v4", [False, False, False, False, True, True], [0, 1, 2, 3]),
            ("1u_M6_v5", [False, False, False, False, False, True], [0, 1, 2, 3, 4]),
            ("1u_M6_v6", [False] * 6, [0, 1, 2, 3, 4, 5]),
            (
                "2u_M12_v8",
                [False, False, False, True, True, True, False, False, True, True, True, True],
                [0, 1, 2, 6, 7],
            ),
        ]
        for cname, mask_list, check_rows in vr_cases:
            m = len(mask_list)
            valid = compute_valid_rows_from_mask(mask_list, m)
            pad_t = torch.tensor(mask_list, dtype=torch.bool, device=device)
            local_valid = compute_valid_rows_from_mask(pad_t.cpu().tolist(), m)
            all_rank_valids: list[int] = [0] * world_size
            dist.all_gather_object(all_rank_valids, local_valid, group=cpu_group)
            assert all(v == valid for v in all_rank_valids), (
                f"[rank={rank}] vr {cname}: rank valid_rows disagreement {all_rank_valids} (expected {valid})"
            )
            vr_ctx = f"all_rank_valids={all_rank_valids} mask={mask_list}"
            dead_rows = list(range(valid, m))

            g_rk = torch.Generator(device="cpu").manual_seed(41000 + rank * 193 + m * 13 + valid)
            g_cm = torch.Generator(device="cpu").manual_seed(42000 + m * 13 + valid)
            s_clean = (torch.randn(m, STREAMS * HIDDEN, generator=g_cm) * 0.25).to(device=device, dtype=torch.bfloat16)
            p_bf_clean = (torch.randn(m, HIDDEN, generator=g_rk) * 0.25).to(device=device, dtype=torch.bfloat16)
            p_f32_clean = (torch.randn(m, HIDDEN, generator=g_rk) * 0.25).to(device=device, dtype=torch.float32)
            d_clean = (torch.randn(m, DOWN_TOTAL // world_size, generator=g_rk) * 0.25).to(device=device, dtype=torch.bfloat16)
            g_clean = (torch.randn(m, GATE_TOTAL // world_size, generator=g_rk) * 0.25).to(device=device, dtype=torch.float32)
            w_clean = (torch.randn(m, 256, generator=g_rk) * 0.25).to(device=device, dtype=torch.bfloat16)
            l_clean = (torch.randn(m, 1536, generator=g_rk) * 0.25).to(device=device, dtype=torch.bfloat16)

            # Poison trailing dead rows [valid, m) with NaN / +Inf / -Inf / 1e30!
            s_bad = s_clean.clone()
            p_bf_bad = p_bf_clean.clone()
            p_f32_bad = p_f32_clean.clone()
            d_bad = d_clean.clone()
            g_bad = g_clean.clone()
            w_bad = w_clean.clone()
            l_bad = l_clean.clone()
            for t in (s_bad, p_bf_bad, p_f32_bad, d_bad, g_bad, w_bad, l_bad):
                _poison_dead_rows(t, valid)
            # For multi-user interior padding (rows 3..5 in 2u_M12_v8), also inject
            # huge finite junk ONLY on interior padding rows outside `check_rows`
            # (never overwriting clamped row 0 in `1u_cap_allpad`!).
            for r_int in _interior_poison_rows(mask_list, valid, check_rows):
                for t in (s_bad, p_bf_bad, p_f32_bad, d_bad, g_bad, w_bad, l_bad):
                    t[r_int].fill_(1234.5 if (r_int & 1) == 0 else -4321.5)

            # Baseline VALID_ROWS=0 on clean inputs
            os.environ["VLLM_ROCENANTE_WIDE_VALID_ROWS"] = "0"
            os.environ["VLLM_ROCENANTE_WIDE_TWO_SHOT"] = "0"
            os.environ["VLLM_ROCENANTE_WIDE_LOW_REG"] = "0"
            ns_ref_mg, o1_ref_mg = torch.empty_like(s_clean), torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device)
            do_ref_mg = torch.empty(m, DOWN_TOTAL, dtype=torch.bfloat16, device=device)
            go_ref_mg = torch.empty(m, GATE_TOTAL, dtype=torch.float32, device=device)
            fused_op.run_into_with_gather(
                partial=p_bf_clean, streams=s_clean, write_logit=wl, retention_logit=rl,
                max_forget=max_forget, read_logit1=r1, gamma1=g1, eps1=eps1, flags=fl_r1,
                down_slice=d_clean, gate_slice=g_clean,
                outputs=(ns_ref_mg, o1_ref_mg, None, None, do_ref_mg, go_ref_mg),
            )
            ns_ref_ff, o1_ref_ff, o2_ref_ff = (
                torch.empty_like(s_clean),
                torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device),
                torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device),
            )
            fused_op.run_into(
                partial=p_f32_clean, streams=s_clean, extra_update=None, write_logit=wl,
                retention_logit=rl, max_forget=max_forget, read_logit1=r1, gamma1=g1, eps1=eps1,
                read_logit2=r2, gamma2=g2, eps2=eps2, flags=fl_r2,
                outputs=(ns_ref_ff, o1_ref_ff, None, None, o2_ref_ff, None, None),
                update_is_fp32=True,
            )
            do_ref_ag = torch.empty(m, DOWN_TOTAL, dtype=torch.bfloat16, device=device)
            go_ref_ag = torch.empty(m, GATE_TOTAL, dtype=torch.float32, device=device)
            wo_ref_ag = torch.empty(m, 256 * world_size, dtype=torch.bfloat16, device=device)
            fused_op.ag_packed3_start(d_clean, g_clean, w_clean)
            fused_op.ag_packed3_finish(do_ref_ag, go_ref_ag, wo_ref_ag)
            l_ref = torch.empty_like(l_clean)
            fused_op.ar_bf16_start(l_clean)
            fused_op.ar_bf16_finish(l_ref)
            torch.cuda.synchronize(device)

            # Now test VALID_ROWS=1 on POISONED inputs across 1shot, lowreg, dynamic 2shot, split WR, split AG3, split AR!
            os.environ["VLLM_ROCENANTE_WIDE_VALID_ROWS"] = "1"
            for mode_name, env_map in (
                ("1shot", {"VLLM_ROCENANTE_WIDE_TWO_SHOT": "0", "VLLM_ROCENANTE_WIDE_LOW_REG": "0"}),
                ("lowreg", {"VLLM_ROCENANTE_WIDE_TWO_SHOT": "0", "VLLM_ROCENANTE_WIDE_LOW_REG": "1"}),
                ("2shot_auto", {"VLLM_ROCENANTE_WIDE_TWO_SHOT": "1", "VLLM_ROCENANTE_WIDE_TWO_SHOT_MIN_BYTES": "45056", "VLLM_ROCENANTE_WIDE_LOW_REG": "0"}),
            ):
                os.environ.update(env_map)
                ns_t, o1_t = torch.empty_like(s_bad), torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device)
                do_t = torch.empty(m, DOWN_TOTAL, dtype=torch.bfloat16, device=device)
                go_t = torch.empty(m, GATE_TOTAL, dtype=torch.float32, device=device)
                _prefill_nan_outputs((ns_t, o1_t, do_t, go_t))
                fused_op.run_into_with_gather(
                    partial=p_bf_bad, streams=s_bad, write_logit=wl, retention_logit=rl,
                    max_forget=max_forget, read_logit1=r1, gamma1=g1, eps1=eps1, flags=fl_r1,
                    down_slice=d_bad, gate_slice=g_bad,
                    outputs=(ns_t, o1_t, None, None, do_t, go_t), is_padding=pad_t,
                )
                ns_f, o1_f, o2_f = (
                    torch.empty_like(s_bad),
                    torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device),
                    torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device),
                )
                _prefill_nan_outputs((ns_f, o1_f, o2_f))
                fused_op.run_into(
                    partial=p_f32_bad, streams=s_bad, extra_update=None, write_logit=wl,
                    retention_logit=rl, max_forget=max_forget, read_logit1=r1, gamma1=g1, eps1=eps1,
                    read_logit2=r2, gamma2=g2, eps2=eps2, flags=fl_r2,
                    outputs=(ns_f, o1_f, None, None, o2_f, None, None),
                    update_is_fp32=True, is_padding=pad_t,
                )
                torch.cuda.synchronize(device)
                for got_t, ref_t, nm in (
                    (ns_t, ns_ref_mg, "mg_ns"), (o1_t, o1_ref_mg, "mg_o1"),
                    (do_t, do_ref_mg, "mg_down"), (go_t, go_ref_mg, "mg_gate"),
                    (ns_f, ns_ref_ff, "ff_ns"), (o1_f, o1_ref_ff, "ff_o1"), (o2_f, o2_ref_ff, "ff_o2"),
                ):
                    _check_all_ranks_bit_exact(
                        got_t, f"vr {cname} {mode_name} {nm}",
                        valid_rows=local_valid, extra_info=vr_ctx,
                    )
                    _assert_bit_identical(
                        got_t[check_rows], ref_t[check_rows],
                        f"vr {cname} {mode_name} {nm}[valid]",
                        rank=rank, valid_rows=local_valid,
                        row_indices=check_rows, extra_info=vr_ctx,
                    )
                    if valid < m:
                        _assert_all_zero_bytes(
                            got_t[valid:], f"vr {cname} {mode_name} {nm}[dead]",
                            rank=rank, valid_rows=local_valid,
                            row_indices=dead_rows, extra_info=vr_ctx,
                        )

            # Split WR + Split AG3 + Split AR with poisoned dead rows!
            ns_s, o1_s = torch.empty_like(s_bad), torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device)
            do_s = torch.empty(m, DOWN_TOTAL, dtype=torch.bfloat16, device=device)
            go_s = torch.empty(m, GATE_TOTAL, dtype=torch.float32, device=device)
            wo_s = torch.empty(m, 256 * world_size, dtype=torch.bfloat16, device=device)
            l_s = torch.empty_like(l_bad)
            _prefill_nan_outputs((ns_s, o1_s, do_s, go_s, wo_s, l_s))
            fused_op.wide_residual_start(p_bf_bad, is_padding=pad_t)
            fused_op.wide_residual_finish(
                streams=s_bad, write_logit=wl, retention_logit=rl, max_forget=max_forget,
                read_logit1=r1, gamma1=g1, eps1=eps1, flags=fl_r1,
                outputs=(ns_s, o1_s, None, None),
            )
            fused_op.ag_packed3_start(d_bad, g_bad, w_bad, is_padding=pad_t)
            fused_op.ag_packed3_finish(do_s, go_s, wo_s)
            fused_op.ar_bf16_start(l_bad, is_padding=pad_t)
            fused_op.ar_bf16_finish(l_s)
            torch.cuda.synchronize(device)
            for got_t, ref_t, nm in (
                (ns_s, ns_ref_mg, "split_wr_ns"), (o1_s, o1_ref_mg, "split_wr_o1"),
                (do_s, do_ref_ag, "split_ag3_down"), (go_s, go_ref_ag, "split_ag3_gate"),
                (wo_s, wo_ref_ag, "split_ag3_wqb"), (l_s, l_ref, "split_ar_bf16"),
            ):
                _check_all_ranks_bit_exact(
                    got_t, f"vr {cname} {nm}",
                    valid_rows=local_valid, extra_info=vr_ctx,
                )
                _assert_bit_identical(
                    got_t[check_rows], ref_t[check_rows],
                    f"vr {cname} {nm}[valid]",
                    rank=rank, valid_rows=local_valid,
                    row_indices=check_rows, extra_info=vr_ctx,
                )
                if valid < m:
                    _assert_all_zero_bytes(
                        got_t[valid:], f"vr {cname} {nm}[dead]",
                        rank=rank, valid_rows=local_valid,
                        row_indices=dead_rows, extra_info=vr_ctx,
                    )

            log(
                f"  PASS VALID_ROWS {cname:<14} (M={m:2d}, valid={valid:2d}, rank_valids={all_rank_valids}): "
                f"garbage-immune 0-BIT-DIFF across all {world_size} ranks + dead==0x00"
            )

        # Static M=6 CUDA-graph test: capture ONCE with persistent pad_buf, replay
        # across valid_rows = [2, 3, 4, 5, 6, 3, 1, 5, 2] mutating pad_buf in place
        # and verifying dynamic 1-shot (+1 op, +0 scatter) vs 2-shot (+2 ops, +1 scatter)!
        os.environ["VLLM_ROCENANTE_WIDE_VALID_ROWS"] = "1"
        os.environ["VLLM_ROCENANTE_WIDE_TWO_SHOT"] = "1"
        os.environ["VLLM_ROCENANTE_WIDE_TWO_SHOT_MIN_BYTES"] = "45056"
        os.environ["VLLM_ROCENANTE_WIDE_LOW_REG"] = "0"
        m6 = 6
        pad6 = torch.ones(m6, dtype=torch.bool, device=device)  # capture with all-True like vLLM!
        g_dyn_c = torch.Generator(device="cpu").manual_seed(51000)
        g_dyn_r = torch.Generator(device="cpu").manual_seed(52000 + rank * 89)
        s6_c = (torch.randn(m6, STREAMS * HIDDEN, generator=g_dyn_c) * 0.25).to(device=device, dtype=torch.bfloat16)
        p6_bf_c = (torch.randn(m6, HIDDEN, generator=g_dyn_r) * 0.25).to(device=device, dtype=torch.bfloat16)
        p6_f32_c = (torch.randn(m6, HIDDEN, generator=g_dyn_r) * 0.25).to(device=device, dtype=torch.float32)
        d6_c = (torch.randn(m6, DOWN_TOTAL // world_size, generator=g_dyn_r) * 0.25).to(device=device, dtype=torch.bfloat16)
        g6_c = (torch.randn(m6, GATE_TOTAL // world_size, generator=g_dyn_r) * 0.25).to(device=device, dtype=torch.float32)
        s6_live = s6_c.clone()
        p6_bf_live = p6_bf_c.clone()
        p6_f32_live = p6_f32_c.clone()
        d6_live = d6_c.clone()
        g6_live = g6_c.clone()
        ns6_1, o1_6_1 = torch.empty_like(s6_live), torch.empty(m6, HIDDEN, dtype=torch.bfloat16, device=device)
        do6_1, go6_1 = torch.empty(m6, DOWN_TOTAL, dtype=torch.bfloat16, device=device), torch.empty(m6, GATE_TOTAL, dtype=torch.float32, device=device)
        ns6_2, o1_6_2, o2_6_2 = torch.empty_like(s6_live), torch.empty_like(o1_6_1), torch.empty_like(o1_6_1)
        ns6_3, o1_6_3 = torch.empty_like(s6_live), torch.empty_like(o1_6_1)

        # Compute clean full-M=6 baseline with VALID_ROWS=0 so every dynamic replay
        # can assert 0-BIT-DIFF against it on [:v_step] even with NaN/Inf in [v_step:]!
        os.environ["VLLM_ROCENANTE_WIDE_VALID_ROWS"] = "0"
        os.environ["VLLM_ROCENANTE_WIDE_TWO_SHOT"] = "0"
        ref_ns6_1, ref_o1_6_1 = torch.empty_like(s6_c), torch.empty(m6, HIDDEN, dtype=torch.bfloat16, device=device)
        ref_do6_1, ref_go6_1 = torch.empty(m6, DOWN_TOTAL, dtype=torch.bfloat16, device=device), torch.empty(m6, GATE_TOTAL, dtype=torch.float32, device=device)
        ref_ns6_2, ref_o1_6_2, ref_o2_6_2 = torch.empty_like(s6_c), torch.empty_like(ref_o1_6_1), torch.empty_like(ref_o1_6_1)
        ref_ns6_3, ref_o1_6_3 = torch.empty_like(s6_c), torch.empty_like(ref_o1_6_1)
        fused_op.run_into_with_gather(
            partial=p6_bf_c, streams=s6_c, write_logit=wl, retention_logit=rl,
            max_forget=max_forget, read_logit1=r1, gamma1=g1, eps1=eps1, flags=fl_r1,
            down_slice=d6_c, gate_slice=g6_c,
            outputs=(ref_ns6_1, ref_o1_6_1, None, None, ref_do6_1, ref_go6_1),
        )
        fused_op.run_into(
            partial=p6_f32_c, streams=ref_ns6_1, extra_update=None, write_logit=wl,
            retention_logit=rl, max_forget=max_forget, read_logit1=r1, gamma1=g1, eps1=eps1,
            read_logit2=r2, gamma2=g2, eps2=eps2, flags=fl_r2,
            outputs=(ref_ns6_2, ref_o1_6_2, None, None, ref_o2_6_2, None, None),
            update_is_fp32=True,
        )
        fused_op.wide_residual_start(p6_bf_c)
        fused_op.wide_residual_finish(
            streams=ref_ns6_2, write_logit=wl, retention_logit=rl, max_forget=max_forget,
            read_logit1=r1, gamma1=g1, eps1=eps1, flags=fl_r1,
            outputs=(ref_ns6_3, ref_o1_6_3, None, None),
        )
        torch.cuda.synchronize(device)
        os.environ["VLLM_ROCENANTE_WIDE_VALID_ROWS"] = "1"
        os.environ["VLLM_ROCENANTE_WIDE_TWO_SHOT"] = "1"
        os.environ["VLLM_ROCENANTE_WIDE_TWO_SHOT_MIN_BYTES"] = "45056"

        def _dyn_graph_body():
            fused_op.run_into_with_gather(
                partial=p6_bf_live, streams=s6_live, write_logit=wl, retention_logit=rl,
                max_forget=max_forget, read_logit1=r1, gamma1=g1, eps1=eps1, flags=fl_r1,
                down_slice=d6_live, gate_slice=g6_live,
                outputs=(ns6_1, o1_6_1, None, None, do6_1, go6_1), is_padding=pad6,
            )
            fused_op.run_into(
                partial=p6_f32_live, streams=ns6_1, extra_update=None, write_logit=wl,
                retention_logit=rl, max_forget=max_forget, read_logit1=r1, gamma1=g1, eps1=eps1,
                read_logit2=r2, gamma2=g2, eps2=eps2, flags=fl_r2,
                outputs=(ns6_2, o1_6_2, None, None, o2_6_2, None, None),
                update_is_fp32=True, is_padding=pad6,
            )
            fused_op.wide_residual_start(p6_bf_live, is_padding=pad6)
            fused_op.wide_residual_finish(
                streams=ns6_2, write_logit=wl, retention_logit=rl, max_forget=max_forget,
                read_logit1=r1, gamma1=g1, eps1=eps1, flags=fl_r1,
                outputs=(ns6_3, o1_6_3, None, None),
            )

        dyn_stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(dyn_stream):
            _dyn_graph_body()
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)
        g_dyn = torch.cuda.CUDAGraph()
        with torch.cuda.stream(dyn_stream), roce_comm.capture(dyn_stream):
            with torch.cuda.graph(g_dyn, stream=dyn_stream):
                _dyn_graph_body()
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)

        for v_step in (0, 2, 3, 4, 5, 6, 3, 1, 5, 2):
            pad6.fill_(True)
            if v_step > 0:
                pad6[:v_step].fill_(False)
            pad6_list = pad6.cpu().tolist()
            eff_valid = compute_valid_rows_from_mask(pad6_list, m6)
            all_cg_valids: list[int] = [0] * world_size
            dist.all_gather_object(all_cg_valids, eff_valid, group=cpu_group)
            assert all(v == eff_valid for v in all_cg_valids), (
                f"[rank={rank}] dyn_cg v_step={v_step}: rank valid_rows disagreement {all_cg_valids}"
            )
            cg_ctx = f"v_step={v_step} all_rank_valids={all_cg_valids} mask={pad6_list}"
            valid_idx = list(range(eff_valid))
            dead_idx = list(range(eff_valid, m6))

            s6_live.copy_(s6_c)
            p6_bf_live.copy_(p6_bf_c)
            p6_f32_live.copy_(p6_f32_c)
            d6_live.copy_(d6_c)
            g6_live.copy_(g6_c)
            for t in (s6_live, p6_bf_live, p6_f32_live, d6_live, g6_live):
                _poison_dead_rows(t, eff_valid)
            _prefill_nan_outputs((ns6_1, o1_6_1, do6_1, go6_1, ns6_2, o1_6_2, o2_6_2, ns6_3, o1_6_3))
            torch.cuda.synchronize(device)
            dist.barrier(group=cpu_group)

            st_b = _wait_proxy_caught_up(roce_comm)
            with torch.cuda.stream(dyn_stream):
                g_dyn.replay()
            torch.cuda.synchronize(device)
            dist.barrier(group=cpu_group)
            st_e = _wait_proxy_caught_up(roce_comm)

            mg_is_2sh = actual_payload_bytes(world_size, eff_valid, update_is_fp32=False, gather_dg=True) >= 45056
            ff_is_2sh = actual_payload_bytes(world_size, eff_valid, update_is_fp32=True, gather_dg=False) >= 45056
            exp_ops = (2 if mg_is_2sh else 1) + (2 if ff_is_2sh else 1) + 1
            exp_scat = int(mg_is_2sh) + int(ff_is_2sh)
            got_ops = st_e["ops_posted"] - st_b["ops_posted"]
            got_scat = st_e["scatter_ops_posted"] - st_b["scatter_ops_posted"]
            assert got_ops == exp_ops, (
                f"[rank={rank}] dyn_cg {cg_ctx}: ops delta {got_ops} != {exp_ops}"
            )
            assert got_scat == exp_scat, (
                f"[rank={rank}] dyn_cg {cg_ctx}: scatter delta {got_scat} != {exp_scat}"
            )
            _check_all_ranks_bit_exact(ns6_3, f"dyn_cg v={eff_valid} ns6_3", valid_rows=eff_valid, extra_info=cg_ctx)
            _check_all_ranks_bit_exact(o1_6_3, f"dyn_cg v={eff_valid} o1_6_3", valid_rows=eff_valid, extra_info=cg_ctx)
            for got_t, ref_t, nm in (
                (ns6_1, ref_ns6_1, "ns6_1"), (do6_1, ref_do6_1, "do6_1"), (go6_1, ref_go6_1, "go6_1"),
                (ns6_2, ref_ns6_2, "ns6_2"), (ns6_3, ref_ns6_3, "ns6_3"), (o1_6_3, ref_o1_6_3, "o1_6_3"),
            ):
                _assert_bit_identical(
                    got_t[:eff_valid], ref_t[:eff_valid],
                    f"dyn_cg v={eff_valid} {nm}[:v]",
                    rank=rank, valid_rows=eff_valid, row_indices=valid_idx, extra_info=cg_ctx,
                )
                if eff_valid < m6:
                    _assert_all_zero_bytes(
                        got_t[eff_valid:], f"dyn_cg v={eff_valid} {nm}[dead]",
                        rank=rank, valid_rows=eff_valid, row_indices=dead_idx, extra_info=cg_ctx,
                    )
        del g_dyn
        os.environ["VLLM_ROCENANTE_WIDE_VALID_ROWS"] = "0"
        log("  PASS: Single captured M=6 CUDA graph dynamically switched 1-shot/2-shot across v_step=[0(allpad->1),2,3,4,5,6,3,1,5,2] with exact op/scatter counts & 0-BIT-DIFF!")

        # =====================================================================
        # PART 2: MIXED CUDA-GRAPH INTERLEAVING (2-shot + split start/finish + AR/AG)
        # =====================================================================
        log("\n=== PART 2: MIXED CUDA-GRAPH INTERLEAVING (TWO-SHOT + SPLIT START/FINISH + AR/AG) ===")
        os.environ["VLLM_ROCENANTE_WIDE_TWO_SHOT"] = "1"
        os.environ["VLLM_ROCENANTE_WIDE_TWO_SHOT_MIN_BYTES"] = "45056"
        os.environ["VLLM_ROCENANTE_WIDE_LOW_REG"] = "0"

        m6 = 6
        g_m_com = torch.Generator(device="cpu").manual_seed(55555)
        g_m_rk = torch.Generator(device="cpu").manual_seed(66666 + rank * 71)
        s6 = (torch.randn(m6, STREAMS * HIDDEN, generator=g_m_com) * 0.25).to(device=device, dtype=torch.bfloat16)
        p6_bf = (torch.randn(m6, HIDDEN, generator=g_m_rk) * 0.25).to(device=device, dtype=torch.bfloat16)
        p6_f32 = (torch.randn(m6, HIDDEN, generator=g_m_rk) * 0.25).to(device=device, dtype=torch.float32)
        d6 = (torch.randn(m6, DOWN_TOTAL // world_size, generator=g_m_rk) * 0.25).to(device=device, dtype=torch.bfloat16)
        g6 = (torch.randn(m6, GATE_TOTAL // world_size, generator=g_m_rk) * 0.25).to(device=device, dtype=torch.float32)
        lat6 = (torch.randn(m6, 1536, generator=g_m_rk) * 0.25).to(device=device, dtype=torch.bfloat16)
        lat6_out = torch.empty_like(lat6)
        ag_in = torch.randn(m6, 4, generator=g_m_rk).to(device=device, dtype=torch.float32)
        ag_out = torch.empty(m6, 4 * world_size, dtype=torch.float32, device=device)
        ns_a, o1_a = torch.empty_like(s6), torch.empty(m6, HIDDEN, dtype=torch.bfloat16, device=device)
        do_a = torch.empty(m6, DOWN_TOTAL, dtype=torch.bfloat16, device=device)
        go_a = torch.empty(m6, GATE_TOTAL, dtype=torch.float32, device=device)
        ns_b, o1_b, o2_b = torch.empty_like(s6), torch.empty_like(o1_a), torch.empty_like(o1_a)
        ns_c, o1_c = torch.empty_like(s6), torch.empty_like(o1_a)

        def _mixed_step():
            # 1. Two-shot Mixer+Gather (advances epoch +2)
            fused_op.run_into_with_gather(
                partial=p6_bf, streams=s6, write_logit=wl, retention_logit=rl,
                max_forget=max_forget, read_logit1=r1, gamma1=g1, eps1=eps1, flags=fl_r1,
                down_slice=d6, gate_slice=g6, outputs=(ns_a, o1_a, None, None, do_a, go_a),
            )
            # 2. Split AR start/finish (DECODE_SPLIT_AG_MIXER_OVERLAP, advances epoch +1)
            fused_op.ar_bf16_start(lat6)
            fused_op.ar_bf16_finish(lat6_out)
            # 3. Two-shot FFN FP32 (advances epoch +2)
            fused_op.run_into(
                partial=p6_f32, streams=ns_a, extra_update=None, write_logit=wl,
                retention_logit=rl, max_forget=max_forget, read_logit1=r1, gamma1=g1,
                eps1=eps1, read_logit2=r2, gamma2=g2, eps2=eps2, flags=fl_r2,
                outputs=(ns_b, o1_b, None, None, o2_b, None, None), update_is_fp32=True,
            )
            # 4. Split wide_residual start/finish (advances epoch +1)
            fused_op.wide_residual_start(p6_bf)
            fused_op.wide_residual_finish(
                streams=ns_b, write_logit=wl, retention_logit=rl, max_forget=max_forget,
                read_logit1=r1, gamma1=g1, eps1=eps1, flags=fl_r1,
                outputs=(ns_c, o1_c, None, None),
            )
            # 5. Standalone RoCE AG (advances epoch +1)
            roce_comm.all_gather(ag_in, dim=-1, out=ag_out)

        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)
        cg_stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(cg_stream):
            _mixed_step()
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)
        g_mix = torch.cuda.CUDAGraph()
        with torch.cuda.stream(cg_stream), roce_comm.capture(cg_stream):
            with torch.cuda.graph(g_mix, stream=cg_stream):
                _mixed_step()
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)
        with torch.cuda.stream(cg_stream):
            for _ in range(50):
                g_mix.replay()
        torch.cuda.synchronize(device)
        roce_comm.check_health()
        del g_mix
        _check_all_ranks_bit_exact(ns_c, "mixed_cg ns_c")
        _check_all_ranks_bit_exact(o1_c, "mixed_cg o1_c")
        _check_all_ranks_bit_exact(lat6_out, "mixed_cg split_ar")
        _check_all_ranks_bit_exact(ag_out, "mixed_cg ag_out")
        log("  PASS: 50x mixed CUDA-graph replays (2-shot + split start/finish + standalone AG) 0-BIT-DIFF")

        # =====================================================================
        # PART 3: LATENCY BENCHMARK (us) AT M=1,2,3,5,6,8 — ISOLATED & MEMORY LOAD
        # =====================================================================
        # 48 MB L2-flush buffers (24 MB read + 24 MB write -> evicts GB10 L2 & loads LPDDR5x)
        flush_src = torch.randn((6 * 1024 * 1024,), dtype=torch.float32, device=device)
        flush_dst = torch.empty_like(flush_src)
        # 32 MB concurrent aux-stream LPDDR5x load (16 MB read + 16 MB write)
        conc_src = torch.randn((4 * 1024 * 1024,), dtype=torch.float32, device=device)
        conc_dst = torch.empty_like(conc_src)

        flush_base_us = _measure_flush_baseline_us(
            (flush_src, flush_dst), device, ops=args.ops, warmup=args.warmup, iters=args.iters
        )
        log(f"\n=== PART 3: LATENCY BENCHMARK (ops={args.ops}, iters={args.iters}, L2-flush={flush_base_us/args.ops:.1f}us/op) ===")

        for load_name, fl_bufs, fl_us, c_bufs in (
            ("ISOLATED", None, 0.0, None),
            ("UNDER MEMORY LOAD (48MB cold-L2 flush before each op)", (flush_src, flush_dst), flush_base_us, None),
            ("UNDER CONCURRENT LPDDR5x STREAM (32MB aux stream)", None, 0.0, (conc_src, conc_dst)),
        ):
            log(f"\n--- {load_name} ---")
            log(
                f"{'Payload':<15} {'M':>2} {'1shKB':>6} {'2shKB':>6} | "
                f"{'1shot':>8} {'1sh_LR':>8} {'2shot':>8} {'Auto':>8} | "
                f"{'2sh vs 1sh':>10} {'LR vs 1sh':>10}"
            )
            log("-" * 100)

            m6_savings = {}
            for payload in ("Mixer+Gather", "FFN_FP32_r2"):
                is_fp32 = payload == "FFN_FP32_r2"
                is_gather = payload == "Mixer+Gather"
                for m in BENCH_M_VALUES:
                    s_t = torch.randn(m, STREAMS * HIDDEN, dtype=torch.bfloat16, device=device) * 0.25
                    p_t = torch.randn(
                        m, HIDDEN, dtype=torch.float32 if is_fp32 else torch.bfloat16, device=device
                    ) * 0.25
                    d_t = torch.randn(m, DOWN_TOTAL // world_size, dtype=torch.bfloat16, device=device) * 0.25
                    g_t = torch.randn(m, GATE_TOTAL // world_size, dtype=torch.float32, device=device) * 0.25
                    ns_t = torch.empty_like(s_t)
                    o1_t = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device)
                    o2_t = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device)
                    do_t = torch.empty(m, DOWN_TOTAL, dtype=torch.bfloat16, device=device)
                    go_t = torch.empty(m, GATE_TOTAL, dtype=torch.float32, device=device)

                    def _call_op(_s):
                        if is_gather:
                            fused_op.run_into_with_gather(
                                partial=p_t, streams=s_t, write_logit=wl, retention_logit=rl,
                                max_forget=max_forget, read_logit1=r1, gamma1=g1, eps1=eps1,
                                flags=fl_r1, down_slice=d_t, gate_slice=g_t,
                                outputs=(ns_t, o1_t, None, None, do_t, go_t),
                            )
                        else:
                            fused_op.run_into(
                                partial=p_t, streams=s_t, extra_update=None, write_logit=wl,
                                retention_logit=rl, max_forget=max_forget, read_logit1=r1,
                                gamma1=g1, eps1=eps1, read_logit2=r2, gamma2=g2, eps2=eps2,
                                flags=fl_r2, outputs=(ns_t, o1_t, None, None, o2_t, None, None),
                                update_is_fp32=True,
                            )

                    res = {}
                    for tag, env_map in (
                        ("1shot", {"VLLM_ROCENANTE_WIDE_TWO_SHOT": "0", "VLLM_ROCENANTE_WIDE_LOW_REG": "0"}),
                        ("lowreg", {"VLLM_ROCENANTE_WIDE_TWO_SHOT": "0", "VLLM_ROCENANTE_WIDE_LOW_REG": "1"}),
                        ("2shot", {"VLLM_ROCENANTE_WIDE_TWO_SHOT": "1", "VLLM_ROCENANTE_WIDE_TWO_SHOT_MIN_BYTES": "0", "VLLM_ROCENANTE_WIDE_LOW_REG": "0"}),
                        ("auto", {"VLLM_ROCENANTE_WIDE_TWO_SHOT": "1", "VLLM_ROCENANTE_WIDE_TWO_SHOT_MIN_BYTES": "45056", "VLLM_ROCENANTE_WIDE_LOW_REG": "1"}),
                    ):
                        os.environ.update(env_map)
                        r0_med, _max_med, _p90 = _bench_graph_us(
                            _call_op, roce_comm, cpu_group, device,
                            ops=args.ops, warmup=args.warmup, iters=args.iters,
                            flush_bufs=fl_bufs, flush_baseline_us=fl_us,
                            concurrent_bufs=c_bufs,
                        )
                        res[tag] = r0_med

                    one_kb = (
                        (world_size - 1)
                        * m
                        * (
                            HIDDEN * (4 if is_fp32 else 2)
                            + ((DOWN_TOTAL // world_size) * 2 + (GATE_TOTAL // world_size) * 4 if is_gather else 0)
                        )
                        / 1000.0
                    )
                    _, _, two_b = twoshot_wire_bytes_per_rank(
                        world_size, m, update_is_fp32=is_fp32, gather_dg=is_gather
                    )
                    two_kb = two_b / 1000.0
                    log(
                        f"{payload:<15} {m:>2} {one_kb:>5.0f}K {two_kb:>5.0f}K | "
                        f"{res['1shot']:>6.1f}us {res['lowreg']:>6.1f}us "
                        f"{res['2shot']:>6.1f}us {res['auto']:>6.1f}us | "
                        f"{res['2shot'] - res['1shot']:>+8.1f}us {res['lowreg'] - res['1shot']:>+8.1f}us"
                    )
                    if m == 6:
                        m6_savings[payload] = (res["1shot"], res["lowreg"], res["2shot"])

            if "Mixer+Gather" in m6_savings and "FFN_FP32_r2" in m6_savings:
                mg_1, mg_lr, mg_2 = m6_savings["Mixer+Gather"]
                ff_1, ff_lr, ff_2 = m6_savings["FFN_FP32_r2"]
                # Estimate across 92 calls/round at M=6: 56 mixer-width + 36 FFN FP32
                tot_1 = (56 * mg_1 + 36 * ff_1) / 1000.0
                tot_lr = (56 * mg_lr + 36 * ff_lr) / 1000.0
                tot_2 = (56 * mg_2 + 36 * ff_2) / 1000.0
                log(
                    f"  Est 92-call M=6 round WR total: 1-shot={tot_1:.2f}ms | "
                    f"1-shot-LR={tot_lr:.2f}ms ({tot_lr-tot_1:+.2f}ms) | "
                    f"2-shot={tot_2:.2f}ms ({tot_2-tot_1:+.2f}ms)"
                )

        # =====================================================================
        # PART 3B: VLLM_ROCENANTE_WIDE_VALID_ROWS=1 LATENCY AT M_static=6
        #          (valid_rows=2..6 + Astra 27/11/5/4 weighted 3.70-row round!)
        # =====================================================================
        log("\n=== PART 3B: VALID-ROWS SHORTENING LATENCY AT M_static=6 (ISOLATED & CONCURRENT DRAM LOAD) ===")
        m6 = 6
        s6_b = torch.randn(m6, STREAMS * HIDDEN, dtype=torch.bfloat16, device=device) * 0.25
        p6_bf_b = torch.randn(m6, HIDDEN, dtype=torch.bfloat16, device=device) * 0.25
        p6_f32_b = torch.randn(m6, HIDDEN, dtype=torch.float32, device=device) * 0.25
        d6_b = torch.randn(m6, DOWN_TOTAL // world_size, dtype=torch.bfloat16, device=device) * 0.25
        g6_b = torch.randn(m6, GATE_TOTAL // world_size, dtype=torch.float32, device=device) * 0.25
        ns6_b, o1_6_b = torch.empty_like(s6_b), torch.empty(m6, HIDDEN, dtype=torch.bfloat16, device=device)
        o2_6_b = torch.empty_like(o1_6_b)
        do6_b = torch.empty(m6, DOWN_TOTAL, dtype=torch.bfloat16, device=device)
        go6_b = torch.empty(m6, GATE_TOTAL, dtype=torch.float32, device=device)
        pad6_b = torch.zeros(m6, dtype=torch.bool, device=device)

        astra_weights = {3: 27 / 47.0, 4: 11 / 47.0, 5: 5 / 47.0, 6: 4 / 47.0}
        for lname, c_bufs in (
            ("ISOLATED (M_static=6)", None),
            ("CONCURRENT 32MB LPDDR5x STREAM (M_static=6)", (conc_src, conc_dst)),
        ):
            log(f"\n--- {lname} ---")
            log(
                f"{'Payload':<15} {'valid':>5} | {'VR=0 1sh':>9} {'VR=1 1sh':>9} "
                f"{'VR=1 LR':>9} {'VR=1+2sh':>9} | {'VR=1 Δ':>8} {'VR+2sh Δ':>9}"
            )
            log("-" * 92)
            weighted: dict[tuple[str, str], float] = {}
            for payload in ("Mixer+Gather", "Split_WR", "FFN_FP32_r2"):
                def _call_vr(_s):
                    if payload == "Mixer+Gather":
                        fused_op.run_into_with_gather(
                            partial=p6_bf_b, streams=s6_b, write_logit=wl, retention_logit=rl,
                            max_forget=max_forget, read_logit1=r1, gamma1=g1, eps1=eps1, flags=fl_r1,
                            down_slice=d6_b, gate_slice=g6_b,
                            outputs=(ns6_b, o1_6_b, None, None, do6_b, go6_b), is_padding=pad6_b,
                        )
                    elif payload == "Split_WR":
                        fused_op.wide_residual_start(p6_bf_b, is_padding=pad6_b)
                        fused_op.wide_residual_finish(
                            streams=s6_b, write_logit=wl, retention_logit=rl, max_forget=max_forget,
                            read_logit1=r1, gamma1=g1, eps1=eps1, flags=fl_r1,
                            outputs=(ns6_b, o1_6_b, None, None),
                        )
                    else:
                        fused_op.run_into(
                            partial=p6_f32_b, streams=s6_b, extra_update=None, write_logit=wl,
                            retention_logit=rl, max_forget=max_forget, read_logit1=r1, gamma1=g1,
                            eps1=eps1, read_logit2=r2, gamma2=g2, eps2=eps2, flags=fl_r2,
                            outputs=(ns6_b, o1_6_b, None, None, o2_6_b, None, None),
                            update_is_fp32=True, is_padding=pad6_b,
                        )

                for v_rows in (2, 3, 4, 5, 6):
                    pad6_b.fill_(True)
                    pad6_b[:v_rows].fill_(False)
                    r = {}
                    for tag, env_map in (
                        ("vr0", {"VLLM_ROCENANTE_WIDE_VALID_ROWS": "0", "VLLM_ROCENANTE_WIDE_TWO_SHOT": "0", "VLLM_ROCENANTE_WIDE_LOW_REG": "0"}),
                        ("vr1_1sh", {"VLLM_ROCENANTE_WIDE_VALID_ROWS": "1", "VLLM_ROCENANTE_WIDE_TWO_SHOT": "0", "VLLM_ROCENANTE_WIDE_LOW_REG": "0"}),
                        ("vr1_lr", {"VLLM_ROCENANTE_WIDE_VALID_ROWS": "1", "VLLM_ROCENANTE_WIDE_TWO_SHOT": "0", "VLLM_ROCENANTE_WIDE_LOW_REG": "1"}),
                        ("vr1_2sh", {"VLLM_ROCENANTE_WIDE_VALID_ROWS": "1", "VLLM_ROCENANTE_WIDE_TWO_SHOT": "1", "VLLM_ROCENANTE_WIDE_TWO_SHOT_MIN_BYTES": "45056", "VLLM_ROCENANTE_WIDE_LOW_REG": "1"}),
                    ):
                        os.environ.update(env_map)
                        r0_m, _, _ = _bench_graph_us(
                            _call_vr, roce_comm, cpu_group, device,
                            ops=args.ops, warmup=args.warmup, iters=args.iters,
                            concurrent_bufs=c_bufs,
                        )
                        r[tag] = r0_m
                        if v_rows in astra_weights:
                            weighted[(payload, tag)] = weighted.get((payload, tag), 0.0) + astra_weights[v_rows] * r0_m
                    log(
                        f"{payload:<15} {v_rows:>5} | {r['vr0']:>7.1f}us {r['vr1_1sh']:>7.1f}us "
                        f"{r['vr1_lr']:>7.1f}us {r['vr1_2sh']:>7.1f}us | "
                        f"{r['vr1_1sh'] - r['vr0']:>+7.1f}us {r['vr1_2sh'] - r['vr0']:>+8.1f}us"
                    )
            os.environ["VLLM_ROCENANTE_WIDE_VALID_ROWS"] = "0"
            # Report Astra-weighted (3.70 valid rows/round) totals for 92 exposed vs 56 exposed (A1 hiding 36 mixers)
            for tag, label in (("vr0", "VR=0 1sh"), ("vr1_1sh", "VR=1 1sh"), ("vr1_lr", "VR=1 LR"), ("vr1_2sh", "VR=1+2sh")):
                t_92 = (56 * weighted[("Mixer+Gather", tag)] + 36 * weighted[("FFN_FP32_r2", tag)]) / 1000.0
                t_a1 = (20 * weighted[("Mixer+Gather", tag)] + 36 * weighted[("FFN_FP32_r2", tag)]) / 1000.0
                b_92 = (56 * weighted[("Mixer+Gather", "vr0")] + 36 * weighted[("FFN_FP32_r2", "vr0")]) / 1000.0
                b_a1 = (20 * weighted[("Mixer+Gather", "vr0")] + 36 * weighted[("FFN_FP32_r2", "vr0")]) / 1000.0
                log(
                    f"  Astra-weighted (3.70 valid rows) {label:<8}: "
                    f"92-exposed={t_92:.2f}ms ({t_92-b_92:+.2f}ms) | "
                    f"A1-56-exposed={t_a1:.2f}ms ({t_a1-b_a1:+.2f}ms)"
                )

        log(f"\nFINAL_ROCENANTE_STATS {roce_comm.stats()}")
        log("ALL 8-RANK TWO-SHOT & VALID-ROWS FUSED WIDE-RESIDUAL TESTS PASSED!")
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate-1gpu", action="store_true")
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--master-addr", type=str, default="")
    parser.add_argument("--master-port", type=int, default=29595)
    parser.add_argument("--fabric-if", type=str, default="enp1s0f1np1")
    parser.add_argument("--base-octet", type=int, default=1)
    parser.add_argument("--ops", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iters", type=int, default=25)
    args = parser.parse_args()

    if args.simulate_1gpu:
        run_simulate_1gpu()
    else:
        run_distributed(args)


if __name__ == "__main__":
    main()
