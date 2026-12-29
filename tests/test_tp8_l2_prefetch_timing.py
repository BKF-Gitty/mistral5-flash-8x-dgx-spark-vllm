#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""8-Spark (and --simulate-1gpu) verification & timing benchmark for Astra's rank-2
L2 prefetch timing optimization:
  - VLLM_MISTRAL5_L2_PREFETCH_POST_P1=1 (default 0): starts L2 prefetch hints
    right after Phase-1 publication of the two-shot exchange
    (_roce_wide_residual_twoshot.cu:849) instead of concurrently with K1 staging.
  - Per-class CTA counts:
      * VLLM_MISTRAL5_L2_PREFETCH_DIRECT_BLOCKS (12 direct MoE FFN->GDP + 3 dense FFN->GDP)
      * VLLM_MISTRAL5_L2_PREFETCH_MOE_BLOCKS    (24 other MoE FFN->GDP, read2=True)
      * VLLM_MISTRAL5_L2_PREFETCH_DSA_BLOCKS    (12 GDP->DSA, 1536x5632)
      * VLLM_MISTRAL5_L2_PREFETCH_DENSE_BLOCKS  (4 dense mixer->dense_w1, 2816x5632)

For each exchange class and setting (off, pre_p1@8, post_p1@B for B in --blocks),
captures a real CUDA graph with cold-L2 flush + warm residual inputs, verifies
0 differing bits across all 8 ranks, and prints in-graph GPU medians for:
  - exchange (+ prefetch join) us
  - down_gate us (for read2=True classes)
  - next QKV (wqkv_gate / qkv_proj) us
  - exchange + next QKV total us (and paired delta vs pre_p1@8 and vs off)

Usage:
  # Single-GPU simulated verification (no RDMA cluster needed):
  python3 tests/test_tp8_l2_prefetch_timing.py --simulate-1gpu

  # Live 8-Spark benchmark (run on all 8 Sparks inside the container):
  B12X_ROCE_ROTATE_PEERS=1 B12X_ROCE_PROXY_TUNE=1 B12X_ROCE_PROXY_RT=1 B12X_ROCE_HUGEPAGES=1 \\
    python3 /tests/test_tp8_l2_prefetch_timing.py --world-size 8 --master-port 29596 \\
      --ms 6 --prefetch-mb 12 --blocks 2,4,6,8,12,16,24 --samples 51
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import faulthandler
import os
import random
import statistics as stats
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from vllm.models.mistral.mistral_large5.nvidia import (  # noqa: E402
    all_reduce_wide_residual as ar,
    sm121_bf16_packed_gemv as pack,
    sm121_l2_prefetch as pf,
)
from vllm.models.mistral.mistral_large5.nvidia._roce_wide_residual_ops import (  # noqa: E402
    RoceWideResidual,
    _load_twoshot_library,
    pick_grid_x,
    pick_twoshot_p1_grid_x,
)
from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_gemv import (  # noqa: E402
    sm121_bf16_gemv_dual_with_mode,
)
from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (  # noqa: E402
    WideRead,
    WideResidualConnection,
)

HIDDEN = 5632
STREAMS = 3
DOWN_LOCAL = 1536 // 8  # 192
GATE_LOCAL = 512 // 8   # 64

# (name, label, qkv_n, read2, update_is_fp32, site_env, model_count)
CASE_SPECS = {
    "direct": (
        "direct",
        "12 direct MoE FFN->GDP (READ2=0, FP32, wqkv_gate 3840x5632)",
        3840,
        False,
        True,
        pf.ENV_L2_PREFETCH_DIRECT_BLOCKS,
        12,
    ),
    "other24": (
        "other24",
        "24 other MoE FFN->GDP (READ2=1, FP32, down_gate + wqkv_gate 3840x5632)",
        3840,
        True,
        True,
        pf.ENV_L2_PREFETCH_MOE_BLOCKS,
        24,
    ),
    "dsa": (
        "dsa",
        "12 GDP->DSA (READ2=1, BF16, down_gate + qkv_proj 1536x5632)",
        1536,
        True,
        False,
        pf.ENV_L2_PREFETCH_DSA_BLOCKS,
        12,
    ),
}


def _bit_diff_count(a: torch.Tensor, b: torch.Tensor) -> int:
    if a.dtype == torch.float32:
        return int((a.view(torch.int32) != b.view(torch.int32)).sum().item())
    if a.dtype == torch.bfloat16:
        return int((a.view(torch.int16) != b.view(torch.int16)).sum().item())
    return int((a.view(torch.uint8) != b.view(torch.uint8)).sum().item())


def _set_prefetch_env(
    *,
    enabled: bool,
    post_p1: bool,
    site_env: str | None = None,
    blocks: int | None = None,
) -> None:
    os.environ[pf.ENV_L2_PREFETCH] = "1" if enabled else "0"
    os.environ[pf.ENV_L2_PREFETCH_POST_P1] = "1" if post_p1 else "0"
    for k in (
        pf.ENV_L2_PREFETCH_BLOCKS,
        pf.ENV_L2_PREFETCH_DIRECT_BLOCKS,
        pf.ENV_L2_PREFETCH_MOE_BLOCKS,
        pf.ENV_L2_PREFETCH_DSA_BLOCKS,
        pf.ENV_L2_PREFETCH_DENSE_BLOCKS,
    ):
        os.environ.pop(k, None)
    if post_p1 and site_env is not None and blocks is not None:
        os.environ[site_env] = str(int(blocks))


# ============================================================================
# Part A: Single-GPU simulated verification (--simulate-1gpu)
# ============================================================================
def run_simulate_1gpu(prefetch_mb: int) -> None:
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.manual_seed(703)

    os.environ["VLLM_MISTRAL5_SM121_BF16_DECODE"] = "1"
    os.environ["VLLM_MISTRAL5_SM121_BF16_TP8_TUNE"] = "1"
    os.environ[pack.ENV_SM121_BF16_LOSSLESS_PACK] = "auto"
    os.environ[pf.ENV_L2_PREFETCH] = "1"
    os.environ["VLLM_MISTRAL5_L2_PREFETCH_MB"] = str(prefetch_mb)
    os.environ[pf.ENV_L2_PREFETCH_POST_P1] = "1"
    assert pf.prepare_prefetch()

    # 1. Verify split C entry points (p1_vr + p2p3_vr) are 0-bit identical to
    #    unsplit twoshot_vr on single GPU with synthetic Phase-1 / Phase-2 buffers.
    ts_lib = _load_twoshot_library()
    world, rails, rank = 8, 2, 0
    slot_bytes = 2 * 1024 * 1024
    flag_stride = 128
    wl = torch.tensor([0.2, -0.3, 0.5], dtype=torch.float32, device=device)
    rl = torch.tensor([-0.4, 0.1, 0.6], dtype=torch.float32, device=device)
    r1 = torch.tensor([0.3, -0.2, 0.1], dtype=torch.float32, device=device)
    r2 = torch.tensor([-0.1, 0.4, -0.5], dtype=torch.float32, device=device)
    g1 = torch.randn(HIDDEN, dtype=torch.bfloat16, device=device) * 0.5 + 1.0
    g2 = torch.randn(HIDDEN, dtype=torch.bfloat16, device=device) * 0.5 + 1.0

    for label, m, upd_fp32, read2 in (
        ("direct_ffn_gdp", 6, True, False),
        ("other24_moe_gdp", 6, True, True),
        ("gdp_dsa", 6, False, True),
        ("direct_m5", 5, True, False),
    ):
        flags = RoceWideResidual.encode_flags(
            has_extra_update=False,
            store_normed1=True,
            quantize1=False,
            read2=read2,
            store_normed2=read2,
            quantize2=False,
        )
        u_dtype = torch.float32 if upd_fp32 else torch.bfloat16
        elem_b = 4 if upd_fp32 else 2
        slice_cols = HIDDEN // world
        slice_b = m * slice_cols * elem_b
        partials = [torch.randn(m, HIDDEN, dtype=u_dtype, device=device) * 0.25 for _ in range(world)]
        streams = torch.randn(m, STREAMS * HIDDEN, dtype=torch.bfloat16, device=device) * 0.25

        # Build synthetic Phase-1 (slot=1) and Phase-2 (slot=0) recv/flag buffers
        recv = torch.zeros(world * 2 * slot_bytes, dtype=torch.uint8, device=device)
        flag = torch.zeros(world * 2 * rails * flag_stride, dtype=torch.uint8, device=device)
        for src in range(1, world):
            # Phase 1 (seq1=1 -> slot1=1): each peer sends rank 0's slice [0:slice_cols]
            p1_slice = partials[src][:, :slice_cols].contiguous()
            off1 = (src * 2 + 1) * slot_bytes
            recv[off1 : off1 + slice_b].copy_(p1_slice.view(torch.uint8).reshape(-1))
            for rail in range(rails):
                foff1 = ((src * 2 + 1) * rails + rail) * flag_stride
                flag[foff1 : foff1 + 4].view(torch.int32).fill_(1 ^ (slice_b | 4))
            # Phase 2 (seq2=2 -> slot2=0): peer `src` broadcasts reduced slice `src`
            acc = partials[0][:, src * slice_cols : (src + 1) * slice_cols].float().clone()
            for r in range(1, world):
                acc = acc + partials[r][:, src * slice_cols : (src + 1) * slice_cols].float()
            red_slice = (acc if upd_fp32 else acc.bfloat16()).contiguous()
            off2 = (src * 2 + 0) * slot_bytes
            recv[off2 : off2 + slice_b].copy_(red_slice.view(torch.uint8).reshape(-1))
            for rail in range(rails):
                foff2 = ((src * 2 + 0) * rails + rail) * flag_stride
                flag[foff2 : foff2 + 4].view(torch.int32).fill_(2 ^ slice_b)

        grid_p1 = pick_twoshot_p1_grid_x(m, 8)
        grid_x = pick_grid_x(m, 8)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream

        def _run(split: bool):
            send = torch.zeros(2 * slot_bytes, dtype=torch.uint8, device=device)
            ctrl = torch.zeros(128, dtype=torch.uint8, device=device)
            ep = torch.zeros(1, dtype=torch.int32, device=device)
            sc = torch.zeros(1, dtype=torch.int32, device=device)
            tc = torch.zeros(1, dtype=torch.int32, device=device)
            po = torch.zeros(1, dtype=torch.int32, device=device)
            rs = torch.zeros(1, dtype=torch.int32, device=device)
            ns = torch.empty_like(streams)
            o1 = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device)
            o2 = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device) if read2 else None
            if split:
                rc1 = ts_lib.roce_launch_fused_wide_residual_twoshot_p1_vr(
                    world, rails, int(upd_fp32), 0, flags, grid_p1,
                    ctypes.c_void_p(stream_ptr), partials[0].data_ptr(), m, rank,
                    send.data_ptr(), ctrl.data_ptr(), slot_bytes, ep.data_ptr(),
                    sc.data_ptr(), po.data_ptr(), 0, 0, 0, 0,
                )
                assert rc1 == 0, f"p1_vr failed rc={rc1}"
                # Verify Phase-1 doorbell seq1=1 published before P2/P3!
                torch.cuda.synchronize(device)
                assert int(ctrl.view(torch.int32)[0].item()) == 1
                rc2 = ts_lib.roce_launch_fused_wide_residual_twoshot_p2p3_vr(
                    world, rails, 1, int(upd_fp32), 0, flags, grid_p1, grid_x,
                    ctypes.c_void_p(stream_ptr), partials[0].data_ptr(), m, rank,
                    recv.data_ptr(), flag.data_ptr(), send.data_ptr(), ctrl.data_ptr(),
                    slot_bytes, flag_stride, ep.data_ptr(), sc.data_ptr(), tc.data_ptr(),
                    po.data_ptr(), 100000, rs.data_ptr(), streams.data_ptr(), 0,
                    wl.data_ptr(), rl.data_ptr(), 0.25, r1.data_ptr(), g1.data_ptr(),
                    1e-6, r2.data_ptr() if read2 else 0, g2.data_ptr() if read2 else 0,
                    1e-6 if read2 else 0.0, ns.data_ptr(), o1.data_ptr(), 0, 0,
                    o2.data_ptr() if o2 is not None else 0, 0, 0, 0, 0, 0, 0, 0, 0,
                )
                assert rc2 == 0, f"p2p3_vr failed rc={rc2}"
            else:
                rc = ts_lib.roce_launch_fused_wide_residual_twoshot_vr(
                    world, rails, 1, int(upd_fp32), 0, flags, grid_p1, grid_x,
                    ctypes.c_void_p(stream_ptr), partials[0].data_ptr(), m, rank,
                    recv.data_ptr(), flag.data_ptr(), send.data_ptr(), ctrl.data_ptr(),
                    slot_bytes, flag_stride, ep.data_ptr(), sc.data_ptr(), tc.data_ptr(),
                    po.data_ptr(), 100000, rs.data_ptr(), streams.data_ptr(), 0,
                    wl.data_ptr(), rl.data_ptr(), 0.25, r1.data_ptr(), g1.data_ptr(),
                    1e-6, r2.data_ptr() if read2 else 0, g2.data_ptr() if read2 else 0,
                    1e-6 if read2 else 0.0, ns.data_ptr(), o1.data_ptr(), 0, 0,
                    o2.data_ptr() if o2 is not None else 0, 0, 0, 0, 0, 0, 0, 0, 0,
                )
                assert rc == 0, f"twoshot_vr failed rc={rc}"
            torch.cuda.synchronize(device)
            assert int(ep.item()) == 2
            return ns, o1, o2, send

        ns_ref, o1_ref, o2_ref, send_ref = _run(split=False)
        ns_sp, o1_sp, o2_sp, send_sp = _run(split=True)
        assert _bit_diff_count(ns_ref, ns_sp) == 0
        assert _bit_diff_count(o1_ref, o1_sp) == 0
        assert _bit_diff_count(send_ref, send_sp) == 0
        if o2_ref is not None and o2_sp is not None:
            assert _bit_diff_count(o2_ref, o2_sp) == 0
        print(f"  PASS sim1gpu split p1+p2p3 vs twoshot_vr {label:<16} M={m}: 0-BIT-DIFF", flush=True)

    # 2. Verify graph capture + after_p1 callback + per-class CTA counts via LocalExchange.
    class _SimExchange(RoceWideResidual):
        def __init__(self):
            self.tp = 8
            self.capacity = self.capacity_fp32 = 32
            self.after_p1_calls = 0

        def run_into(self, *, partial, streams, outputs, after_p1=None, **kwargs):
            new, first, _, _, second, _, _ = outputs
            new.copy_(streams)
            if after_p1 is not None:
                self.after_p1_calls += 1
                after_p1()
            first.copy_(partial.to(torch.bfloat16))
            if second is not None:
                second.copy_(streams[:, :HIDDEN])

    sim_ex = _SimExchange()
    stream = torch.cuda.Stream()
    conn = WideResidualConnection(STREAMS, 0.25).cuda()
    for p in conn.parameters():
        p.normal_(std=0.2)
    norm = SimpleNamespace(weight=torch.ones(HIDDEN, dtype=torch.bfloat16, device=device), variance_epsilon=1e-6)
    w_qkv = (torch.randn(3840, HIDDEN, device=device) * 0.02).bfloat16()
    pack.maybe_pack_bf16_weight(w_qkv)
    streams_in = torch.randn(6, STREAMS * HIDDEN, dtype=torch.bfloat16, device=device)
    update_in = torch.randn(6, HIDDEN, dtype=torch.float32, device=device)

    seen_blocks: list[int] = []
    orig_launch = pf.launch_prefix

    def _audit_launch(weight, packed, budget, side, blocks=pf.BLOCKS):
        seen_blocks.append(blocks)
        return orig_launch(weight, packed, budget, side, blocks)

    with patch.object(ar, "_get_or_create_workspace", return_value=sim_ex), patch.object(
        pf, "launch_prefix", _audit_launch
    ):
        for name, read2, site_env, blocks in (
            ("pre_p1@8", False, None, 8),
            ("post_p1_direct@16", False, pf.ENV_L2_PREFETCH_DIRECT_BLOCKS, 16),
            ("post_p1_moe@4", True, pf.ENV_L2_PREFETCH_MOE_BLOCKS, 4),
            ("post_p1_skip@0", False, pf.ENV_L2_PREFETCH_DIRECT_BLOCKS, 0),
        ):
            seen_blocks.clear()
            before_cb = sim_ex.after_p1_calls
            _set_prefetch_env(
                enabled=True,
                post_p1=(name != "pre_p1@8"),
                site_env=site_env,
                blocks=blocks,
            )
            reads = (WideRead(conn, norm, prefetch_weight=w_qkv),)
            if read2:
                reads += (WideRead(conn, norm),)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream), torch.cuda.graph(g, stream=stream):
                ns, res = conn.write_and_read(streams_in, update_in, None, reads, reduce_update=True)
                y = torch.ops.vllm.ml5_sm121_bf16_gemv(res[0][1], w_qkv, False)
            g.replay()
            stream.synchronize()
            expected_cb = int(name != "pre_p1@8" and blocks > 0)
            assert sim_ex.after_p1_calls - before_cb == expected_cb, (name, sim_ex.after_p1_calls - before_cb)
            expected_seen = [] if blocks == 0 else [blocks]
            assert seen_blocks == expected_seen, (name, seen_blocks, expected_seen)
            print(f"  PASS sim1gpu graph {name:<20}: after_p1={expected_cb} blocks={seen_blocks}", flush=True)

    print("\nALL --simulate-1gpu L2 PREFETCH POST-P1 TESTS PASSED!", flush=True)


# ============================================================================
# Part B: Live 8-Spark correctness + exchange+QKV timing sweep
# ============================================================================
@contextlib.contextmanager
def _tp8_env(args: argparse.Namespace):
    from test_tp8_roce_wide_two_shot import _make_vllm_config, _resolve_dist_env
    from vllm.config import set_current_vllm_config
    from vllm.distributed import get_tp_group, parallel_state as ps

    os.environ.setdefault("VLLM_ROCENANTE_ALLREDUCE", "1")
    os.environ.setdefault("VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL", "1")
    os.environ.setdefault("VLLM_ROCENANTE_WIDE_TWO_SHOT", "1")
    os.environ.setdefault("B12X_ROCE_SPIN_LIMIT", "200000000")
    os.environ["VLLM_MISTRAL5_SM121_BF16_DECODE"] = "1"
    os.environ["VLLM_MISTRAL5_SM121_BF16_TP8_TUNE"] = "1"
    os.environ.setdefault(pack.ENV_SM121_BF16_LOSSLESS_PACK, "auto")
    os.environ[pf.ENV_L2_PREFETCH] = "1"
    os.environ["VLLM_MISTRAL5_L2_PREFETCH_MB"] = str(args.prefetch_mb)

    rank, world, addr, port = _resolve_dist_env(args)
    assert world == 8, f"Expected world_size=8, got {world}"
    torch.cuda.set_device(0)
    with set_current_vllm_config(_make_vllm_config(world, addr, port)):
        ps.init_distributed_environment(
            world_size=world,
            rank=rank,
            distributed_init_method=f"tcp://{addr}:{port}",
            local_rank=0,
        )
        ps.initialize_model_parallel(
            tensor_model_parallel_size=world, pipeline_model_parallel_size=1
        )
    try:
        op = ar._get_or_create_workspace(HIDDEN, STREAMS)
        assert isinstance(op, RoceWideResidual), f"Expected RoceWideResidual, got {type(op)}"
        op.prepare_twoshot()
        assert pf.prepare_prefetch(), "prepare_prefetch() failed on SM121"
        tp_group = get_tp_group()
        comm = tp_group.device_communicator.roce_ar_comm
        yield rank, world, tp_group.cpu_group, comm, op
    finally:
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()


def _sync_all(cpu_group) -> None:
    torch.cuda.synchronize()
    dist.barrier(group=cpu_group)


def _bench_case_tp8(
    case_key: str,
    m: int,
    blocks_sweep: list[int],
    args: argparse.Namespace,
    rank: int,
    cpu_group,
    comm,
    flush: torch.Tensor,
    case_idx: int,
) -> dict[str, float]:
    name, desc, qkv_n, read2, upd_fp32, site_env, model_count = CASE_SPECS[case_key]
    device = torch.device("cuda", 0)

    # Identical shared weights across ranks; distinct rank partials for real 8-rank AR.
    torch.manual_seed(703 + case_idx * 17 + m)
    w_qkv = (torch.randn(qkv_n, HIDDEN, device=device) * 0.02).bfloat16()
    packed = pack.maybe_pack_bf16_weight(w_qkv)
    pack_mode = packed.mode if packed is not None else "plain"
    w_down = (torch.randn(DOWN_LOCAL, HIDDEN, device=device) * 0.02).bfloat16() if read2 else None
    w_gate = (torch.randn(GATE_LOCAL, HIDDEN, device=device) * 0.02).bfloat16() if read2 else None
    streams_src = (torch.randn(m, STREAMS * HIDDEN, device=device) * 0.25).bfloat16()
    norm1 = SimpleNamespace(
        weight=(torch.randn(HIDDEN, device=device) * 0.1 + 1.0).bfloat16(),
        variance_epsilon=1e-6,
    )
    norm2 = (
        SimpleNamespace(
            weight=(torch.randn(HIDDEN, device=device) * 0.1 + 1.0).bfloat16(),
            variance_epsilon=1e-6,
        )
        if read2
        else None
    )
    conn = WideResidualConnection(STREAMS, 0.25).cuda()
    for p in conn.parameters():
        p.normal_(std=0.2)

    torch.manual_seed(1703 + case_idx * 31 + m * 13 + rank)
    u_dtype = torch.float32 if upd_fp32 else torch.bfloat16
    update_src = (torch.randn(m, HIDDEN, device=device) * 0.25).to(u_dtype)

    streams = streams_src.clone()
    update = update_src.clone()

    # Settings: (label, enabled, post_p1, blocks)
    settings: list[tuple[str, bool, bool, int]] = [
        ("off", False, False, 0),
        ("pre_p1@8", True, False, pf.BLOCKS),
    ]
    for b in blocks_sweep:
        settings.append((f"post_p1@{b}", True, True, b))

    # Warm all kernels eagerly outside graph capture.
    stream = torch.cuda.Stream(device=device)
    _sync_all(cpu_group)
    with torch.cuda.stream(stream):
        flush.add_(1)
        update.copy_(update_src)
        streams.copy_(streams_src)
        warm_reads = (WideRead(conn, norm1),)
        if read2:
            assert norm2 is not None
            warm_reads += (WideRead(conn, norm2),)
        _, wres = conn.write_and_read(streams, update, None, warm_reads, reduce_update=True)
        if read2:
            assert w_down is not None and w_gate is not None
            sm121_bf16_gemv_dual_with_mode(wres[1][1], w_down, w_gate, mode=0)
        torch.ops.vllm.ml5_sm121_bf16_gemv(wres[0][1], w_qkv, False)
        pf.launch_prefix(w_qkv, packed, pf.MB, stream, pf.BLOCKS)
    _sync_all(cpu_group)
    comm.check_health()

    # Capture one CUDA graph per setting with external timing events.
    captured: dict[str, tuple] = {}
    orig_launch = pf.launch_prefix
    for label, enabled, post_p1, blocks in settings:
        _set_prefetch_env(
            enabled=enabled,
            post_p1=post_p1,
            site_env=site_env if post_p1 else None,
            blocks=blocks if post_p1 else None,
        )
        launched_blocks: list[int] = []

        def _audit(weight, pk, budget, side, blk=pf.BLOCKS):
            launched_blocks.append(blk)
            return orig_launch(weight, pk, budget, side, blk)

        reads = (WideRead(conn, norm1, prefetch_weight=w_qkv if enabled else None),)
        if read2:
            assert norm2 is not None
            reads += (WideRead(conn, norm2),)

        ev_start = torch.cuda.Event(enable_timing=True, external=True)
        ev_after_exch = torch.cuda.Event(enable_timing=True, external=True)
        ev_before_qkv = torch.cuda.Event(enable_timing=True, external=True)
        ev_after_qkv = torch.cuda.Event(enable_timing=True, external=True)
        graph = torch.cuda.CUDAGraph()

        with patch.object(pf, "launch_prefix", _audit):
            with torch.cuda.stream(stream), comm.capture(stream), torch.cuda.graph(
                graph, stream=stream
            ):
                # Evict 3x hardware L2 so w_qkv starts cold in DRAM, then make
                # streams/update L2-warm (matching live post-add state).
                flush.add_(1)
                update.copy_(update_src)
                streams.copy_(streams_src)
                ev_start.record(stream)
                new_streams, res = conn.write_and_read(
                    streams, update, None, reads, reduce_update=True
                )
                ev_after_exch.record(stream)
                dg_out = None
                if read2:
                    assert w_down is not None and w_gate is not None
                    dg_out = sm121_bf16_gemv_dual_with_mode(
                        res[1][1], w_down, w_gate, mode=0
                    )
                ev_before_qkv.record(stream)
                qkv_out = torch.ops.vllm.ml5_sm121_bf16_gemv(res[0][1], w_qkv, False)
                ev_after_qkv.record(stream)

        expected_launched = [blocks] if (enabled and blocks > 0) else []
        assert launched_blocks == expected_launched, (
            f"rank={rank} {name} {label}: expected launch blocks={expected_launched}, "
            f"got {launched_blocks}"
        )
        outs = [new_streams, res[0][1], qkv_out]
        if read2:
            assert dg_out is not None
            outs.extend([res[1][1], dg_out[0], dg_out[1]])
        captured[label] = (graph, ev_start, ev_after_exch, ev_before_qkv, ev_after_qkv, tuple(outs))

    # Bit-exactness verification across all settings on all 8 ranks (vs `off`).
    _sync_all(cpu_group)
    ref_tensors: tuple[torch.Tensor, ...] | None = None
    bit_diffs: dict[str, int] = {}
    with torch.cuda.stream(stream):
        for label, _, _, _ in settings:
            graph, _, _, _, _, outs = captured[label]
            graph.replay()
            stream.synchronize()
            comm.check_health()
            if label == "off":
                ref_tensors = tuple(t.clone() for t in outs)
                bit_diffs[label] = 0
            else:
                assert ref_tensors is not None
                diffs = sum(_bit_diff_count(a, b) for a, b in zip(outs, ref_tensors, strict=True))
                assert diffs == 0, f"rank={rank} {name} M={m} {label}: {diffs} differing bits!"
                bit_diffs[label] = diffs
    _sync_all(cpu_group)

    # Interleaved paired timing across all 8 ranks with identical deterministic shuffle.
    labels = [s[0] for s in settings]
    samples: dict[str, list[tuple[float, float, float, float, float]]] = {k: [] for k in labels}
    rng = random.Random(387 + case_idx * 101 + m)
    with torch.cuda.stream(stream):
        for it in range(-args.warmup, args.samples):
            order = list(labels)
            rng.shuffle(order)
            for label in order:
                graph, ev_s, ev_ae, ev_bq, ev_aq, _ = captured[label]
                graph.replay()
                stream.synchronize()
                if it >= 0:
                    exch_us = ev_s.elapsed_time(ev_ae) * 1000.0
                    dg_us = ev_ae.elapsed_time(ev_bq) * 1000.0 if read2 else 0.0
                    qkv_us = ev_bq.elapsed_time(ev_aq) * 1000.0
                    exch_qkv_us = exch_us + qkv_us
                    total_us = ev_s.elapsed_time(ev_aq) * 1000.0
                    samples[label].append((exch_us, dg_us, qkv_us, exch_qkv_us, total_us))
        comm.check_health()

    # Gather local medians across all 8 ranks so rank 0 prints both rank-0 & 8-rank max.
    local_meds = {}
    for label in labels:
        ex, dg, qk, eq, tot = zip(*samples[label], strict=True)
        local_meds[label] = (
            stats.median(ex),
            stats.median(dg),
            stats.median(qk),
            stats.median(eq),
            stats.median(tot),
            bit_diffs[label],
        )
    all_rank_meds: list[dict] = [None] * 8  # type: ignore[list-item]
    dist.all_gather_object(all_rank_meds, local_meds, group=cpu_group)

    best_summary: dict[str, float] = {}
    if rank == 0:
        print(
            f"\n=== [{name}] M={m} pack={pack_mode} budget={args.prefetch_mb}MB "
            f"samples={args.samples} | {desc} ===",
            flush=True,
        )
        if read2:
            print(
                f"{'setting':<12} {'exch_r0':>8} {'exch_max':>8} {'dg_r0':>7} "
                f"{'qkv_r0':>8} {'ex+qkv':>8} {'tot_r0':>8} {'tot_max':>8} "
                f"{'d_pre8':>8} {'[p10,p90]':>17} {'d_off':>8} {'bits':>5}",
                flush=True,
            )
        else:
            print(
                f"{'setting':<12} {'exch_r0':>8} {'exch_max':>8} "
                f"{'qkv_r0':>8} {'ex+qkv':>8} {'eq_max':>8} "
                f"{'d_pre8':>8} {'[p10,p90]':>17} {'d_off':>8} {'bits':>5}",
                flush=True,
            )

        pre8_samples = samples["pre_p1@8"]
        off_samples = samples["off"]
        best_post_label = ""
        best_post_eq = float("inf")
        best_post_gain_pre8 = 0.0
        best_post_gain_off = 0.0
        for label in labels:
            ex0, dg0, qk0, eq0, tot0, _ = all_rank_meds[0][label]
            ex_max = max(rm[label][0] for rm in all_rank_meds)
            eq_max = max(rm[label][3] for rm in all_rank_meds)
            tot_max = max(rm[label][4] for rm in all_rank_meds)
            tot_bits = sum(rm[label][5] for rm in all_rank_meds)
            # Paired deltas on total_us (positive = faster than baseline)
            d_pre8_list = [b[4] - a[4] for b, a in zip(pre8_samples, samples[label], strict=True)]
            d_off_list = [b[4] - a[4] for b, a in zip(off_samples, samples[label], strict=True)]
            d_pre8 = stats.median(d_pre8_list)
            d_off = stats.median(d_off_list)
            qs = stats.quantiles(d_pre8_list, n=10, method="inclusive") if len(d_pre8_list) >= 3 else [d_pre8] * 9
            q_str = f"[{qs[0]:+6.1f},{qs[8]:+6.1f}]"
            if label.startswith("post_p1@") and tot0 < best_post_eq:
                best_post_eq = tot0
                best_post_label = label
                best_post_gain_pre8 = d_pre8
                best_post_gain_off = d_off
            if read2:
                print(
                    f"{label:<12} {ex0:8.2f} {ex_max:8.2f} {dg0:7.2f} "
                    f"{qk0:8.2f} {eq0:8.2f} {tot0:8.2f} {tot_max:8.2f} "
                    f"{d_pre8:+8.2f} {q_str:>17} {d_off:+8.2f} {tot_bits:5d}",
                    flush=True,
                )
            else:
                print(
                    f"{label:<12} {ex0:8.2f} {ex_max:8.2f} "
                    f"{qk0:8.2f} {eq0:8.2f} {eq_max:8.2f} "
                    f"{d_pre8:+8.2f} {q_str:>17} {d_off:+8.2f} {tot_bits:5d}",
                    flush=True,
                )
        print(
            f"  BEST {name} ({model_count}x/round): {best_post_label} "
            f"d_vs_pre8={best_post_gain_pre8:+.2f}us ({best_post_gain_pre8 * model_count:+.1f}us/round) "
            f"d_vs_off={best_post_gain_off:+.2f}us ({best_post_gain_off * model_count:+.1f}us/round)",
            flush=True,
        )
        best_summary = {
            "count": float(model_count),
            "d_pre8": best_post_gain_pre8,
            "d_off": best_post_gain_off,
            "best_blocks": float(best_post_label.split("@")[-1]) if "@" in best_post_label else 0.0,
        }
    _sync_all(cpu_group)
    del captured
    return best_summary


@torch.inference_mode()
def main() -> None:
    faulthandler.enable()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate-1gpu", action="store_true")
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--master-addr", type=str, default="")
    parser.add_argument("--master-port", type=int, default=29596)
    parser.add_argument("--fabric-if", type=str, default="enp1s0f1np1")
    parser.add_argument("--base-octet", type=int, default=1)
    parser.add_argument("--ms", type=str, default="6", help="Comma-separated M values (e.g. 5,6)")
    parser.add_argument(
        "--cases",
        type=str,
        default="direct,other24,dsa",
        help="Comma-separated exchange classes from {direct,other24,dsa}",
    )
    parser.add_argument(
        "--blocks",
        type=str,
        default="2,4,6,8,12,16,24",
        help="Comma-separated post-P1 CTA counts to sweep",
    )
    parser.add_argument("--prefetch-mb", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=51)
    args = parser.parse_args()

    if args.simulate_1gpu:
        run_simulate_1gpu(args.prefetch_mb)
        return

    ms = [int(x) for x in args.ms.split(",") if x.strip()]
    cases = [x.strip() for x in args.cases.split(",") if x.strip()]
    blocks_sweep = [int(x) for x in args.blocks.split(",") if x.strip()]
    for m in ms:
        if not 1 <= m <= 8:
            parser.error(f"M must be in 1..8, got {m}")
    for c in cases:
        if c not in CASE_SPECS:
            parser.error(f"Unknown case {c!r}; choose from {sorted(CASE_SPECS)}")
    for b in blocks_sweep:
        if not 0 <= b <= pf.MAX_BLOCKS:
            parser.error(f"CTA blocks must be in 0..{pf.MAX_BLOCKS}, got {b}")

    with _tp8_env(args) as (rank, world, cpu_group, comm, _op):
        cache = pf.l2_bytes(0)
        flush = torch.randint(0, 2**30, (3 * cache // 4,), device="cuda", dtype=torch.int32)
        if rank == 0:
            print(
                f"TP8 L2 PREFETCH POST-P1 BENCH: {torch.cuda.get_device_name()} "
                f"L2={cache / 2**20:.1f}MiB budget={args.prefetch_mb}MB "
                f"ms={ms} cases={cases} blocks={blocks_sweep} samples={args.samples}",
                flush=True,
            )
            print(
                "Medians in us (positive d_pre8 / d_off = faster than baseline; "
                "d_pre8 = paired total(pre_p1@8) - total(setting)).",
                flush=True,
            )

        for m in ms:
            proj_pre8 = 0.0
            proj_off = 0.0
            best_map: dict[str, int] = {}
            for idx, c in enumerate(cases):
                res = _bench_case_tp8(
                    c, m, blocks_sweep, args, rank, cpu_group, comm, flush, idx
                )
                if rank == 0 and res:
                    proj_pre8 += res["count"] * res["d_pre8"]
                    proj_off += res["count"] * res["d_off"]
                    best_map[c] = int(res["best_blocks"])
            if rank == 0:
                print(
                    f"\n>>> M={m} PROJECTED ROUND SAVING ({cases}): "
                    f"vs pre_p1@8 = {proj_pre8:+.1f} us/round | "
                    f"vs off = {proj_off:+.1f} us/round | "
                    f"best_blocks={best_map} | bit_diffs=0 <<<",
                    flush=True,
                )
        _sync_all(cpu_group)
        if rank == 0:
            print("\nPASS TP8 L2 PREFETCH POST-P1 TIMING & EXACTNESS BENCH", flush=True)


if __name__ == "__main__":
    main()
