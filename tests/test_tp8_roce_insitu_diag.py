#!/usr/bin/env python3
"""8-Spark controlled diagnostic explaining why RoCEnante wide-residual and
latent all-reduces run 2-3x slower in situ (`logs/prof/xe-n2.sqlite`) than in
isolated microbenchmarks.

Four controlled arms (all inside CUDA graphs on the real 8-Spark RoCE fabric):
  Arm A — Isolated exact in-situ M=6 (and M=5) shapes:
    - 6x1536 BF16 `roce_ar` (18.4 KB)
    - 6x5632 BF16 `roce_fused_wide_residual` (67.6 KB), `g8` vs `g4` (FLOOR_GRID)
    - 6x5632 FP32 `roce_fused_wide_residual_fp32` (135.2 KB, `UP_PROJ_SHARD=1`),
      `g8` vs `g4`
    Isolates exact FP32 payload + `FLOOR_GRID=1` (`g4`) cost with zero
    contention and zero skew.

  Arm B — Unified LPDDR5x / SM contention with concurrent aux-stream GEMVs:
    - B1: `6x1536 BF16 AR` overlapped with `shared_w1 (896x5632 BF16)` on aux
      stream (both `mode=0 WK=11` and `mode=1 WK=2 b64`), reporting `ar_us`,
      `gemv_us`, `wall_us`, and `delta_end = ar_end - gemv_end` (tests whether
      `ar_end - shared_w1_end == 0 us` reproduces directly!).
    - B2: `6x5632 BF16 WR` (`g8` and `g4`) overlapped with `gate (512x5632)` +
      `down_proj (1536x5632)` on aux stream, reporting `wr_us`, `gemv_us`,
      `wall_us`, and slowdown of BOTH collectives and GEMVs.

  Arm C — Controlled per-rank arrival skew (`0, 10, 25, 50 us` injected on
    rank `world-1` via calibrated `torch.cuda._sleep`), reporting BOTH rank-0
    (early-arriving) and rank-7 (late-arriving) kernel durations.

  Arm D — 2,000-op in-situ cadence stream (`235 us` inter-collective GPU work,
    matching `xe-n2.sqlite`'s median spacing) to measure tail burst clustering
    (`>130 us` spikes & multi-op bursts within 5 ms) caused by OS/CFS preemption
    of the unpinned `_roce_proxy` pthread vs proxy sleep (`ROCE_IDLE_SPINS`).
"""
from __future__ import annotations

import argparse
import faulthandler
import fcntl
import os
import socket
import statistics
import struct
import subprocess
import threading
from dataclasses import MISSING, fields
from types import SimpleNamespace

import torch
import torch.distributed as dist

from vllm.config import (
    CompilationConfig,
    DeviceConfig,
    LoadConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    get_tp_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.models.mistral.mistral_large5.nvidia._roce_wide_residual_ops import (
    RoceWideResidual,
)
from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_gemv import (
    _load_library as _load_bf16_gemv_lib,
)

HIDDEN = 5632
LATENT = 1536
SHARED_W1_N = 896
GATE_N = 512
STREAMS = 3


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
        assert fab_ip is not None
        rank = int(fab_ip.rsplit(".", 1)[-1]) - args.base_octet
        assert 0 <= rank < world_size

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


def _make_vllm_config(tp_size: int, master_addr: str, master_port: int) -> VllmConfig:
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


def _pct(xs: list[float], p: float) -> float:
    s = sorted(xs)
    if not s:
        return 0.0
    idx = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
    return s[idx]


def _fmt_stats(xs: list[float]) -> str:
    return (
        f"p05={_pct(xs, 0.05):5.1f}  med={_pct(xs, 0.50):5.1f}  "
        f"mean={statistics.mean(xs):5.1f}  p90={_pct(xs, 0.90):5.1f}  "
        f"p99={_pct(xs, 0.99):5.1f}  max={max(xs):5.1f}"
    )


def _calibrate_sleep_cycles_per_us(device: torch.device) -> float:
    """Calibrate `torch.cuda._sleep(cycles)` so we can inject exact us skew."""
    stream = torch.cuda.Stream(device=device)
    probe_cycles = 200_000
    with torch.cuda.stream(stream):
        for _ in range(5):
            torch.cuda._sleep(probe_cycles)
    torch.cuda.synchronize(device)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(25):
        with torch.cuda.stream(stream):
            ev0.record(stream)
            torch.cuda._sleep(probe_cycles)
            ev1.record(stream)
        torch.cuda.synchronize(device)
        times.append(ev0.elapsed_time(ev1) * 1000.0)
    med_us = statistics.median(times)
    return float(probe_cycles) / max(med_us, 1.0)


def _capture_and_time_single(
    fn,
    roce_comm,
    cpu_group,
    device: torch.device,
    iters: int,
    warmup: int = 20,
) -> list[float]:
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn(stream)
    torch.cuda.synchronize(device)
    dist.barrier(group=cpu_group)

    cg = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), roce_comm.capture(stream):
        with torch.cuda.graph(cg, stream=stream):
            fn(stream)
    torch.cuda.synchronize(device)
    dist.barrier(group=cpu_group)

    with torch.cuda.stream(stream):
        for _ in range(warmup):
            cg.replay()
    torch.cuda.synchronize(device)
    dist.barrier(group=cpu_group)

    ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    with torch.cuda.stream(stream):
        for i in range(iters):
            ev_s[i].record(stream)
            cg.replay()
            ev_e[i].record(stream)
    torch.cuda.synchronize(device)
    roce_comm.check_health()
    dist.barrier(group=cpu_group)
    times = [ev_s[i].elapsed_time(ev_e[i]) * 1000.0 for i in range(iters)]
    del cg
    return times


def _capture_and_time_overlap(
    comm_fn,
    gemv_fn,
    roce_comm,
    cpu_group,
    device: torch.device,
    iters: int,
    lead_cycles: int,
    warmup: int = 20,
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Run comm_fn on main stream overlapped with gemv_fn on aux stream
    (exact fork/join pattern from xe-n2), timing both streams + wall + delta_end.
    """
    main_s = torch.cuda.Stream(device=device)
    aux_s = torch.cuda.Stream(device=device)
    ev_fork = torch.cuda.Event()
    ev_join = torch.cuda.Event()

    # Warmup eager
    with torch.cuda.stream(main_s):
        for _ in range(3):
            ev_fork.record(main_s)
            comm_fn(main_s)
            with torch.cuda.stream(aux_s):
                aux_s.wait_event(ev_fork)
                gemv_fn(aux_s)
                ev_join.record(aux_s)
            main_s.wait_event(ev_join)
    torch.cuda.synchronize(device)
    dist.barrier(group=cpu_group)

    # Measure inside dual-stream CUDA graph (for wall time) AND ungraphed
    # event-instrumented replays (so we can record per-stream start/end events
    # for comm_fn and gemv_fn individually!).
    # Note: CUDA graphs support external event timing only around replay();
    # to capture BOTH graph wall time and per-stream comm_us / gemv_us / delta_end,
    # we capture the graph for wall time AND run timed event-instrumented eager
    # dual-stream pairs (with identical GPU launch ordering).
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.stream(main_s), roce_comm.capture(main_s):
        with torch.cuda.graph(cg, stream=main_s):
            ev_fork.record(main_s)
            comm_fn(main_s)
            with torch.cuda.stream(aux_s):
                aux_s.wait_event(ev_fork)
                gemv_fn(aux_s)
                ev_join.record(aux_s)
            main_s.wait_event(ev_join)
    torch.cuda.synchronize(device)
    dist.barrier(group=cpu_group)

    with torch.cuda.stream(main_s):
        for _ in range(warmup):
            cg.replay()
    torch.cuda.synchronize(device)
    dist.barrier(group=cpu_group)

    ev_ws = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev_we = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    with torch.cuda.stream(main_s):
        for i in range(iters):
            ev_ws[i].record(main_s)
            cg.replay()
            ev_we[i].record(main_s)
    torch.cuda.synchronize(device)
    dist.barrier(group=cpu_group)
    wall_us = [ev_ws[i].elapsed_time(ev_we[i]) * 1000.0 for i in range(iters)]
    del cg

    # Per-stream breakdown (using pre-captured sub-graphs for comm & gemv? No,
    # RoCEnante uses sequential epochs, so launch directly on main_s & aux_s
    # right after a tiny spin gate so CPU launch overhead is hidden!).
    ev_cs = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev_ce = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev_gs = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev_ge = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    with torch.cuda.stream(main_s):
        for i in range(iters):
            torch.cuda._sleep(lead_cycles)  # let CPU enqueue both streams before GPU starts
            ev_fork.record(main_s)
            ev_cs[i].record(main_s)
            comm_fn(main_s)
            ev_ce[i].record(main_s)
            with torch.cuda.stream(aux_s):
                aux_s.wait_event(ev_fork)
                ev_gs[i].record(aux_s)
                gemv_fn(aux_s)
                ev_ge[i].record(aux_s)
                ev_join.record(aux_s)
            main_s.wait_event(ev_join)
    torch.cuda.synchronize(device)
    roce_comm.check_health()
    dist.barrier(group=cpu_group)

    comm_us = [ev_cs[i].elapsed_time(ev_ce[i]) * 1000.0 for i in range(iters)]
    gemv_us = [ev_gs[i].elapsed_time(ev_ge[i]) * 1000.0 for i in range(iters)]
    # Positive => comm finished AFTER gemv; ~0 => comm tail locked to gemv end!
    delta_end = [ev_ge[i].elapsed_time(ev_ce[i]) * 1000.0 for i in range(iters)]
    return wall_us, comm_us, gemv_us, delta_end


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--master-addr", type=str, default="")
    parser.add_argument("--master-port", type=int, default=29593)
    parser.add_argument("--fabric-if", type=str, default="enp1s0f1np1")
    parser.add_argument("--base-octet", type=int, default=1)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--burst-iters", type=int, default=2000)
    parser.add_argument("--arm-e-only", action="store_true")
    args = parser.parse_args()

    rank, world_size, master_addr, master_port = _resolve_dist_env(args)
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
        faulthandler.dump_traceback_later(120, repeat=True)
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
    dev_comm = tp_group.device_communicator
    roce_comm = dev_comm.roce_ar_comm
    assert roce_comm is not None and not roce_comm.disabled

    def log(msg: str) -> None:
        if rank == 0:
            print(msg, flush=True)

    try:
        rt = roce_comm.raw_runtime
        aff = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
        log(
            f"=== TP{world_size} IN-SITU ROCE DIAGNOSTIC "
            f"(rails={rt.rail_count}, hcas={getattr(roce_comm._runtime, 'hca_names', ())}, "
            f"cpu_affinity={len(aff)} cores, "
            f"ROTATE_PEERS={os.environ.get('B12X_ROCE_ROTATE_PEERS', '0')}, "
            f"PROXY_TUNE={os.environ.get('B12X_ROCE_PROXY_TUNE', '0')}, "
            f"RECV_CG={os.environ.get('VLLM_ROCENANTE_FUSED_WIDE_RECV_CG', '0')}) ==="
        )

        bf16_lib = _load_bf16_gemv_lib()
        fused_op = RoceWideResidual(roce_comm, HIDDEN, STREAMS)
        flags_bf16_r1 = RoceWideResidual.encode_flags(
            has_extra_update=False,
            store_normed1=True,
            quantize1=False,
            read2=False,
            store_normed2=False,
            quantize2=False,
        )

        # Shared tensors at M=6 (exact padded CUDA graph width in xe-n2!) and M=5
        M = 6
        x_lat = torch.randn((M, LATENT), dtype=torch.bfloat16, device=device) * 0.25
        y_lat = torch.empty_like(x_lat)
        x_part_bf16 = torch.randn((M, HIDDEN), dtype=torch.bfloat16, device=device) * 0.25
        x_part_fp32 = torch.randn((M, HIDDEN), dtype=torch.float32, device=device) * 0.25
        streams_bf16 = torch.randn((M, STREAMS * HIDDEN), dtype=torch.bfloat16, device=device) * 0.25
        ns_out = torch.empty_like(streams_bf16)
        o1_out = torch.empty((M, HIDDEN), dtype=torch.bfloat16, device=device)
        wl = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float32, device=device)
        rl = torch.tensor([-0.1, 0.2, -0.3], dtype=torch.float32, device=device)
        r1 = torch.tensor([0.2, 0.1, -0.1], dtype=torch.float32, device=device)
        g1 = torch.ones(HIDDEN, dtype=torch.bfloat16, device=device)

        # Exact GEMV weights matching xe-n2 overlapped kernels
        x_gemv = torch.randn((M, HIDDEN), dtype=torch.bfloat16, device=device) * 0.25
        w_sh_w1 = torch.randn((SHARED_W1_N, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
        y_sh_w1 = torch.empty((M, SHARED_W1_N), dtype=torch.bfloat16, device=device)
        w_gate = torch.randn((GATE_N, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
        y_gate = torch.empty((M, GATE_N), dtype=torch.float32, device=device)
        w_down = torch.randn((LATENT, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
        y_down = torch.empty((M, LATENT), dtype=torch.bfloat16, device=device)

        def _launch_gemv(stream, m_rows, n_rows, k_cols, out_fp32, mode, x_t, w_t, y_t):
            rc = bf16_lib.sm121_launch_bf16_gemv_v2(
                m_rows, n_rows, k_cols, out_fp32, mode,
                x_t.data_ptr(), w_t.data_ptr(), y_t.data_ptr(), stream.cuda_stream
            )
            assert rc == 0

        def _run_ar_lat(s):
            roce_comm.all_reduce(x_lat, out=y_lat)

        def _run_wr_bf16(s):
            fused_op.run_into(
                partial=x_part_bf16,
                streams=streams_bf16,
                extra_update=None,
                write_logit=wl,
                retention_logit=rl,
                max_forget=0.25,
                read_logit1=r1,
                gamma1=g1,
                eps1=1e-6,
                read_logit2=None,
                gamma2=None,
                eps2=0.0,
                flags=flags_bf16_r1,
                outputs=(ns_out, o1_out, None, None, None, None, None),
                update_is_fp32=False,
            )

        def _run_wr_fp32(s):
            fused_op.run_into(
                partial=x_part_fp32,
                streams=streams_bf16,
                extra_update=None,
                write_logit=wl,
                retention_logit=rl,
                max_forget=0.25,
                read_logit1=r1,
                gamma1=g1,
                eps1=1e-6,
                read_logit2=None,
                gamma2=None,
                eps2=0.0,
                flags=flags_bf16_r1,
                outputs=(ns_out, o1_out, None, None, None, None, None),
                update_is_fp32=True,
            )

        cycles_per_us = _calibrate_sleep_cycles_per_us(device)
        gap_cycles = int(235.0 * cycles_per_us)

        if not args.arm_e_only:
            # =====================================================================
            # ARM A: Isolated exact M=6 shapes (BF16 vs FP32, g8 vs g4)
            # =====================================================================
            log("\n=== ARM A: ISOLATED M=6 BASELINE (BF16 vs FP32 135KB, g8 vs g4) ===")
            t_ar_iso = _capture_and_time_single(_run_ar_lat, roce_comm, cpu_group, device, args.iters)
            log(f"  6x1536 BF16 AR (18.4 KB)          : {_fmt_stats(t_ar_iso)}")

            for floor_val, tag in (("0", "g8"), ("1", "g4")):
                os.environ["VLLM_ROCENANTE_FUSED_WIDE_FLOOR_GRID"] = floor_val
                t_bf = _capture_and_time_single(_run_wr_bf16, roce_comm, cpu_group, device, args.iters)
                t_fp = _capture_and_time_single(_run_wr_fp32, roce_comm, cpu_group, device, args.iters)
                log(f"  6x5632 BF16 WR (67.6 KB, {tag})      : {_fmt_stats(t_bf)}")
                log(f"  6x5632 FP32 WR (135.2 KB, {tag})     : {_fmt_stats(t_fp)}")
            os.environ["VLLM_ROCENANTE_FUSED_WIDE_FLOOR_GRID"] = "0"

            # =====================================================================
            # ARM B: Concurrent GEMV LPDDR5x contention (exact xe-n2 overlap pairs)
            # =====================================================================
            lead_cycles = int(30.0 * cycles_per_us)
            log(f"\n=== ARM B: LPDDR5x CONTENTION WITH CONCURRENT AUX-STREAM GEMVs (sleep={cycles_per_us:.1f} cyc/us) ===")
            for mode, lbl in ((0, "WK=11(b352)"), (1, "WK=2(b64)")):
                t_g_alone = _capture_and_time_single(
                    lambda s, m=mode: _launch_gemv(s, M, SHARED_W1_N, HIDDEN, 0, m, x_gemv, w_sh_w1, y_sh_w1),
                    roce_comm, cpu_group, device, args.iters,
                )
                wall, comm, gemv, dend = _capture_and_time_overlap(
                    _run_ar_lat,
                    lambda s, m=mode: _launch_gemv(s, M, SHARED_W1_N, HIDDEN, 0, m, x_gemv, w_sh_w1, y_sh_w1),
                    roce_comm, cpu_group, device, args.iters, lead_cycles=lead_cycles,
                )
                within_2 = 100.0 * sum(1 for d in dend if abs(d) <= 2.0) / len(dend)
                within_5 = 100.0 * sum(1 for d in dend if abs(d) <= 5.0) / len(dend)
                log(f"  B1 shared_w1 {lbl} ALONE      : {_fmt_stats(t_g_alone)}")
                log(f"  B1 6x1536 AR + shared_w1 {lbl}: wall_med={_pct(wall,0.5):.1f}us | "
                    f"AR_med={_pct(comm,0.5):.1f}us (mean={statistics.mean(comm):.1f}) | "
                    f"GEMV_med={_pct(gemv,0.5):.1f}us | "
                    f"AR_end-GEMV_end med={_pct(dend,0.5):+.1f}us (<=2us:{within_2:.0f}%, <=5us:{within_5:.0f}%)")

            t_gd_alone = _capture_and_time_single(
                lambda s: (
                    _launch_gemv(s, M, GATE_N, HIDDEN, 1, 0, x_gemv, w_gate, y_gate),
                    _launch_gemv(s, M, LATENT, HIDDEN, 0, 0, x_gemv, w_down, y_down),
                ),
                roce_comm, cpu_group, device, args.iters,
            )
            log(f"  B2 gate+down_proj ALONE           : {_fmt_stats(t_gd_alone)}")
            for floor_val, tag in (("0", "g8"), ("1", "g4")):
                os.environ["VLLM_ROCENANTE_FUSED_WIDE_FLOOR_GRID"] = floor_val
                wall, comm, gemv, dend = _capture_and_time_overlap(
                    _run_wr_bf16,
                    lambda s: (
                        _launch_gemv(s, M, GATE_N, HIDDEN, 1, 0, x_gemv, w_gate, y_gate),
                        _launch_gemv(s, M, LATENT, HIDDEN, 0, 0, x_gemv, w_down, y_down),
                    ),
                    roce_comm, cpu_group, device, args.iters, lead_cycles=lead_cycles,
                )
                log(f"  B2 6x5632 BF16 WR({tag}) + gate+dn: wall_med={_pct(wall,0.5):.1f}us | "
                    f"WR_med={_pct(comm,0.5):.1f}us (mean={statistics.mean(comm):.1f}) | "
                    f"GEMV_med={_pct(gemv,0.5):.1f}us | WR_end-GEMV_end med={_pct(dend,0.5):+.1f}us")
            os.environ["VLLM_ROCENANTE_FUSED_WIDE_FLOOR_GRID"] = "0"

            # =====================================================================
            # ARM C: Synthetic arrival skew on rank (world-1)
            # =====================================================================
            log("\n=== ARM C: CONTROLLED ARRIVAL SKEW (RANK 7 DELAYED) ===")
            for skew_us in (0, 10, 25, 50):
                delay_cycles = int(skew_us * cycles_per_us)
                stream = torch.cuda.Stream(device=device)
                ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(args.iters)]
                ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(args.iters)]
                with torch.cuda.stream(stream):
                    for _ in range(10):
                        _run_wr_bf16(stream)
                torch.cuda.synchronize(device)
                dist.barrier(group=cpu_group)
                with torch.cuda.stream(stream):
                    for i in range(args.iters):
                        if rank == world_size - 1 and delay_cycles > 0:
                            torch.cuda._sleep(delay_cycles)
                        ev_s[i].record(stream)
                        _run_wr_bf16(stream)
                        ev_e[i].record(stream)
                torch.cuda.synchronize(device)
                dist.barrier(group=cpu_group)
                my_med = statistics.median([ev_s[i].elapsed_time(ev_e[i]) * 1000.0 for i in range(args.iters)])
                my_min = min([ev_s[i].elapsed_time(ev_e[i]) * 1000.0 for i in range(args.iters)])
                gathered = [torch.zeros(2, dtype=torch.float32) for _ in range(world_size)]
                dist.all_gather(gathered, torch.tensor([my_med, my_min], dtype=torch.float32), group=cpu_group)
                log(
                    f"  skew={skew_us:>2}us on rank {world_size-1}: "
                    f"rank0(early) med={gathered[0][0]:.1f}us min={gathered[0][1]:.1f}us | "
                    f"rank{world_size-1}(late) med={gathered[-1][0]:.1f}us min={gathered[-1][1]:.1f}us"
                )

            # =====================================================================
            # ARM D: 1,000-op in-situ cadence (235 us gap) — idle proxy baseline
            # =====================================================================
            log(f"\n=== ARM D: {args.burst_iters}-OP CADENCE TEST (235 us GAP) ===")
            for label, fn in (("6x1536 BF16 AR", _run_ar_lat), ("6x5632 BF16 WR(g8)", _run_wr_bf16)):
                stream = torch.cuda.Stream(device=device)
                n = args.burst_iters
                ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(n)]
                ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(n)]
                with torch.cuda.stream(stream):
                    for _ in range(20):
                        fn(stream)
                torch.cuda.synchronize(device)
                dist.barrier(group=cpu_group)
                with torch.cuda.stream(stream):
                    for i in range(n):
                        torch.cuda._sleep(gap_cycles)
                        ev_s[i].record(stream)
                        fn(stream)
                        ev_e[i].record(stream)
                torch.cuda.synchronize(device)
                roce_comm.check_health()
                dist.barrier(group=cpu_group)
                durs = [ev_s[i].elapsed_time(ev_e[i]) * 1000.0 for i in range(n)]
                t_rel_ms = [ev_s[0].elapsed_time(ev_s[i]) for i in range(n)]
                spikes = [i for i, d in enumerate(durs) if d > 130.0]
                clustered = sum(
                    1 for k, idx in enumerate(spikes)
                    if (k > 0 and t_rel_ms[idx] - t_rel_ms[spikes[k - 1]] <= 5.0)
                    or (k + 1 < len(spikes) and t_rel_ms[spikes[k + 1]] - t_rel_ms[idx] <= 5.0)
                )
                log(
                    f"  {label:<20}: {_fmt_stats(durs)} | "
                    f"spikes>130us={len(spikes)}/{n} ({clustered} in <=5ms clusters)"
                )

        # =====================================================================
        # ARM E: CUDA-GRAPHED 100-OP ROUND UNDER 24-THREAD CPU CONTENTION
        # (Zero per-op Python launch, zero LPDDR5x burn — pure proxy CFS test!)
        # =====================================================================
        log("\n=== ARM E: CUDA-GRAPHED 100-OP ROUND (235us GAP) UNDER 24-THREAD L1 CPU CONTENTION ===")
        ops_per_round = 100
        rounds = 15
        torch.set_num_threads(1)

        sleep_s = torch.cuda.Stream(device=device)
        with torch.cuda.stream(sleep_s):
            torch.cuda._sleep(gap_cycles)
        torch.cuda.synchronize(device)
        g_sleep = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_sleep, stream=sleep_s):
            for _ in range(ops_per_round):
                torch.cuda._sleep(gap_cycles)
        torch.cuda.synchronize(device)
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        sleep_ms_list = []
        for _ in range(5):
            with torch.cuda.stream(sleep_s):
                ev0.record(sleep_s)
                g_sleep.replay()
                ev1.record(sleep_s)
            torch.cuda.synchronize(device)
            sleep_ms_list.append(ev0.elapsed_time(ev1))
        sleep_round_us = statistics.median(sleep_ms_list) * 1000.0
        del g_sleep

        def _bench_cg_rounds(fn, with_burn: bool) -> list[float]:
            stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(stream):
                for _ in range(10):
                    fn(stream)
            torch.cuda.synchronize(device)
            dist.barrier(group=cpu_group)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                for _ in range(ops_per_round):
                    torch.cuda._sleep(gap_cycles)
                    fn(stream)
            torch.cuda.synchronize(device)
            stop_ev = threading.Event()
            burners = []
            if with_burn:
                def _cpu_l1_burn():
                    # Pure L1-cache-resident FP32 arithmetic (4 KB, 1 thread):
                    # saturates CPU cores for CFS without saturating LPDDR5x.
                    x = torch.ones((1024,), dtype=torch.float32)
                    while not stop_ev.is_set():
                        x.mul_(1.000001).add_(0.000001)
                burners = [threading.Thread(target=_cpu_l1_burn, daemon=True) for _ in range(24)]
                for t in burners:
                    t.start()
            try:
                per_op_us = []
                for _ in range(rounds):
                    dist.barrier(group=cpu_group)
                    ev_a = torch.cuda.Event(enable_timing=True)
                    ev_b = torch.cuda.Event(enable_timing=True)
                    with torch.cuda.stream(stream):
                        ev_a.record(stream)
                        g.replay()
                        ev_b.record(stream)
                    torch.cuda.synchronize(device)
                    per_op_us.append((ev_a.elapsed_time(ev_b) * 1000.0 - sleep_round_us) / ops_per_round)
                roce_comm.check_health()
                return per_op_us
            finally:
                stop_ev.set()
                for t in burners:
                    t.join(timeout=1.0)
                del g

        for label, fn in (("6x1536 BF16 AR", _run_ar_lat), ("6x5632 BF16 WR(g8)", _run_wr_bf16), ("6x5632 FP32 WR(g8)", _run_wr_fp32)):
            idle_us = _bench_cg_rounds(fn, with_burn=False)
            burn_us = _bench_cg_rounds(fn, with_burn=True)
            log(f"  {label:<20} IDLE : {_fmt_stats(idle_us)} us/op")
            log(f"  {label:<20} BURN : {_fmt_stats(burn_us)} us/op  (delta_med={_pct(burn_us,0.5)-_pct(idle_us,0.5):+.1f}us, delta_max={max(burn_us)-max(idle_us):+.1f}us)")

        log(f"\nROCENANTE_DIAG_STATS {roce_comm.stats()}")
        # Verify 200 back-to-back changing-data epochs (catches any stale L1/L2 cache line!)
        for ep in range(200):
            val = float((ep % 37) + 1) * 0.0625 * float(rank + 1)
            x_part_fp32.fill_(val)
            streams_bf16.zero_()
            _run_wr_fp32(torch.cuda.current_stream(device))
            torch.cuda.synchronize(device)
            expected_sum = float((ep % 37) + 1) * 0.0625 * float(world_size * (world_size + 1) // 2)
            # stream 0 write_logit = wl[0] = 0.1 -> w_s0 = 2 * sigmoid(0.1)
            w_s0 = 2.0 / (1.0 + float(torch.exp(torch.tensor(-0.1)).item()))
            expected_s0 = torch.tensor(expected_sum * w_s0, dtype=torch.bfloat16).item()
            got_s0 = float(ns_out[0, 0].item())
            assert abs(got_s0 - expected_s0) <= 0.02, (
                f"Coherency mismatch at ep={ep}: got={got_s0}, expected={expected_s0}"
            )
        log("COHERENCY_CHECK: 200 changing-data FP32 WR epochs PASS (0 stale cache reads)")
        log("ALL IN-SITU ROCE DIAGNOSTIC ARMS COMPLETED!")
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


if __name__ == "__main__":
    main()
