#!/usr/bin/env python3
"""8-rank RoCEnante vs NCCL correctness & latency benchmark on DGX Spark cluster.

Tests inside ``nemochonk-vllm:ead53fb`` (with ``overlay/`` applied) across all
8 Sparks (or any ``WORLD_SIZE`` >= 2):
  1. All-Reduce BF16: (1..8, 5632), plus latent MoE (1, 4, 5, 8) x 1536 and
     larger crossover points (16, 64) x 5632 — eager and CUDA graph, exactness
     against strict rank-order FP32 reference, bit-identity across all ranks,
     and median us/call vs PyNCCL.
  2. All-Gather: draft local-argmax+LSE quad (1, 2, 4, 5, 8) x 4 FP32 dim=-1,
     draft FR-Spec 96K shard (1, 4) x 12288 FP32 dim=-1, target verify lm_head
     TP8 shard (1, 4, 5, 8) x 32768 FP32 dim=-1, indexer key-split candidates
     (1, 4, 5) x (2048, 2) FP32 dim=0, plus an int32 probe for TP8 indexer
     row-split (256, 2048) int32 dim=0 — eager and CUDA graph, 0-diff
     correctness and median us/call vs PyNCCL.
  3. Fused wide-residual (``RoceWideResidual`` / ``roce_launch_fused_wide_residual``)
     for M in (1, 4, 5, 8), BF16 and FP32 residual streams, BF16 and MXFP8
     variants (with scale padding zero-fill and cosine check), mixed CUDA graph
     interleaving standalone AR + fused wide-residual + standalone AG, and
     median us/call vs unfused (RoCEnante AR + Triton wide_residual) and
     (PyNCCL AR + Triton wide_residual).

Rail count (1 rail vs 2 rails) is controlled by ``NCCL_IB_HCA`` (and optionally
verified with ``--expect-rails 1`` or ``--expect-rails 2``):
  - 1 rail:  ``NCCL_IB_HCA=rocep1s0f1``
  - 2 rails: ``NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1``

Rank can be passed via ``RANK`` or auto-derived from the IPv4 address of
``--fabric-if`` (default ``enp1s0f1np1``: ``10.0.0.(base+rank)``).
"""

from __future__ import annotations

import argparse
import faulthandler
import fcntl
import hashlib
import inspect
import os
import socket
import statistics
import struct
import subprocess
import sys
from typing import Any, Callable

import torch
import torch.distributed as dist

HIDDEN = 5632
LATENT = 1536
STREAMS = 3


def _detect_fabric_ip(iface: str) -> str | None:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            res = fcntl.ioctl(
                s.fileno(),
                0x8915,  # SIOCGIFADDR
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
        if fab_ip is None:
            raise RuntimeError(
                f"RANK not set and could not read IPv4 on {args.fabric_if}"
            )
        last_octet = int(fab_ip.rsplit(".", 1)[-1])
        rank = last_octet - args.base_octet
        if not (0 <= rank < world_size):
            raise RuntimeError(
                f"Derived rank={rank} from {fab_ip} (base={args.base_octet}) "
                f"outside [0, {world_size})"
            )

    if "MASTER_ADDR" in os.environ:
        master_addr = os.environ["MASTER_ADDR"]
    elif args.master_addr:
        master_addr = args.master_addr
    elif fab_ip is not None:
        prefix = fab_ip.rsplit(".", 1)[0]
        master_addr = f"{prefix}.{args.base_octet}"
    else:
        master_addr = "10.0.0.1"

    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)
    if fab_ip is not None:
        os.environ.setdefault("VLLM_HOST_IP", fab_ip)
    return rank, world_size, master_addr, master_port


def _tensor_sha256(t: torch.Tensor) -> str:
    raw = t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _check_all_ranks_equal(
    t: torch.Tensor, cpu_group: dist.ProcessGroup, label: str
) -> None:
    digest = _tensor_sha256(t)
    world = dist.get_world_size(group=cpu_group)
    digests: list[str] = [""] * world
    dist.all_gather_object(digests, digest, group=cpu_group)
    if len(set(digests)) != 1:
        raise AssertionError(
            f"{label}: ranks diverged! unique digests={len(set(digests))} ({digests})"
        )


def _gather_cpu_tensors(
    t: torch.Tensor, cpu_group: dist.ProcessGroup
) -> list[torch.Tensor]:
    world = dist.get_world_size(group=cpu_group)
    out: list[Any] = [None] * world
    dist.all_gather_object(out, t.detach().cpu(), group=cpu_group)
    return out


def _nccl_all_reduce(
    dev_comm: Any, device_group: dist.ProcessGroup, x: torch.Tensor
) -> torch.Tensor:
    pynccl = getattr(dev_comm, "pynccl_comm", None)
    if pynccl is not None and not pynccl.disabled:
        out = pynccl.all_reduce(x)
        if out is not None:
            return out
    out = x.clone()
    dist.all_reduce(out, group=device_group)
    return out


def _nccl_all_gather(
    dev_comm: Any,
    device_group: dist.ProcessGroup,
    world_size: int,
    x: torch.Tensor,
    dim: int,
) -> torch.Tensor:
    if dim < 0:
        dim += x.dim()
    inp = x.contiguous()
    in_shape = inp.size()
    out_shape = (in_shape[0] * world_size,) + in_shape[1:]
    out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
    pynccl = getattr(dev_comm, "pynccl_comm", None)
    if pynccl is not None and not pynccl.disabled:
        pynccl.all_gather(out, inp)
    else:
        dist.all_gather_into_tensor(out, inp, group=device_group)
    if dim == 0:
        return out
    out = out.reshape((world_size,) + in_shape).movedim(0, dim)
    return out.reshape(
        in_shape[:dim] + (world_size * in_shape[dim],) + in_shape[dim + 1 :]
    )


def _bench_eager(
    fn: Callable[[], Any],
    *,
    ops: int,
    warmup: int,
    iters: int,
    cpu_group: dist.ProcessGroup,
    device: torch.device,
) -> tuple[float, float, float, float]:
    """Return (rank0_median_us, p10_us, p90_us, max_rank_median_us)."""
    torch.cuda.synchronize(device)
    dist.barrier(group=cpu_group)
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    dist.barrier(group=cpu_group)

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    samples: list[float] = []
    for _ in range(iters):
        ev_s.record()
        for _ in range(ops):
            fn()
        ev_e.record()
        torch.cuda.synchronize(device)
        samples.append(ev_s.elapsed_time(ev_e) * 1000.0 / ops)

    samples.sort()
    med = statistics.median(samples)
    p10 = samples[max(0, int(0.10 * (len(samples) - 1)))]
    p90 = samples[min(len(samples) - 1, int(0.90 * (len(samples) - 1)))]
    all_meds: list[float] = [0.0] * dist.get_world_size(group=cpu_group)
    dist.all_gather_object(all_meds, med, group=cpu_group)
    return all_meds[0], p10, p90, max(all_meds)


def _bench_graph(
    fn: Callable[[], Any],
    *,
    roce_comm: Any | None,
    ops: int,
    warmup: int,
    iters: int,
    cpu_group: dist.ProcessGroup,
    device: torch.device,
) -> tuple[float, float, float, float]:
    """Capture ``ops`` invocations in a CUDA graph and measure us/op."""
    stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    dist.barrier(group=cpu_group)

    # Eager warmup on capture stream before graph capture.
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.synchronize(device)
    dist.barrier(group=cpu_group)

    g = torch.cuda.CUDAGraph()
    if roce_comm is not None:
        with torch.cuda.stream(stream), roce_comm.capture(stream):
            with torch.cuda.graph(g, stream=stream):
                for _ in range(ops):
                    fn()
    else:
        with torch.cuda.stream(stream), torch.cuda.graph(g, stream=stream):
            for _ in range(ops):
                fn()

    torch.cuda.synchronize(device)
    dist.barrier(group=cpu_group)

    with torch.cuda.stream(stream):
        for _ in range(warmup):
            g.replay()
    torch.cuda.synchronize(device)
    dist.barrier(group=cpu_group)

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    samples: list[float] = []
    with torch.cuda.stream(stream):
        for _ in range(iters):
            ev_s.record(stream)
            g.replay()
            ev_e.record(stream)
            stream.synchronize()
            samples.append(ev_s.elapsed_time(ev_e) * 1000.0 / ops)

    del g
    torch.cuda.synchronize(device)
    dist.barrier(group=cpu_group)

    samples.sort()
    med = statistics.median(samples)
    p10 = samples[max(0, int(0.10 * (len(samples) - 1)))]
    p90 = samples[min(len(samples) - 1, int(0.90 * (len(samples) - 1)))]
    all_meds: list[float] = [0.0] * dist.get_world_size(group=cpu_group)
    dist.all_gather_object(all_meds, med, group=cpu_group)
    return all_meds[0], p10, p90, max(all_meds)


def _ref_wide_residual(
    partials: list[torch.Tensor],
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    acc = torch.zeros_like(partials[0], dtype=torch.float32)
    for p in partials:
        acc = acc + p.float()
    acc = acc.bfloat16().float()
    if extra_update is not None:
        acc = acc + extra_update.float()

    w_s = torch.sigmoid(write_logit) * 2.0
    ret_s = 1.0 - max_forget * torch.sigmoid(-retention_logit)
    r1_s = torch.sigmoid(read_logit1)
    r2_s = torch.sigmoid(read_logit2) if read_logit2 is not None else None
    is_bf16 = streams.dtype == torch.bfloat16
    if is_bf16:
        r1_s = r1_s.bfloat16().float()
        if r2_s is not None:
            r2_s = r2_s.bfloat16().float()

    new_s_list = []
    mix1 = torch.zeros_like(acc)
    mix2 = torch.zeros_like(acc) if read_logit2 is not None else None
    for s in range(STREAMS):
        xn = acc * w_s[s] + streams[:, s].float() * ret_s[s]
        if is_bf16:
            xn = xn.bfloat16().float()
        new_s_list.append(xn.to(streams.dtype))
        mix1 = mix1 + r1_s[s] * xn
        if mix2 is not None and r2_s is not None:
            mix2 = mix2 + r2_s[s] * xn
    new_streams = torch.stack(new_s_list, dim=1)

    mix1 = mix1.bfloat16().float()
    inv1 = torch.rsqrt((mix1 * mix1).mean(dim=-1, keepdim=True) + eps1)
    out1 = (mix1 * inv1 * gamma1.float()).bfloat16()

    out2 = None
    if mix2 is not None and gamma2 is not None:
        mix2 = mix2.bfloat16().float()
        inv2 = torch.rsqrt((mix2 * mix2).mean(dim=-1, keepdim=True) + eps2)
        out2 = (mix2 * inv2 * gamma2.float()).bfloat16()
    return new_streams, out1, out2


def _swizzled_scale_offset(row: int, group: int) -> int:
    return (
        (group & 3)
        + (group >> 2) * 512
        + (row & 31) * 16
        + ((row & 127) >> 5) * 4
        + (row >> 7) * 128 * (HIDDEN // 32)
    )


def _dequant_mxfp8(q: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    q_f = q.view(torch.float8_e4m3fn).float().cpu()
    s_cpu = scales.view(torch.uint8).reshape(-1).cpu()
    m = q_f.shape[0]
    deq = torch.empty_like(q_f)
    for row in range(m):
        for g_col in range(HIDDEN // 32):
            e8m0 = int(s_cpu[_swizzled_scale_offset(row, g_col)].item())
            sc = float(2.0 ** (e8m0 - 127)) if e8m0 > 0 else 0.0
            deq[row, g_col * 32 : (g_col + 1) * 32] = (
                q_f[row, g_col * 32 : (g_col + 1) * 32] * sc
            )
    return deq


def main() -> None:
    parser = argparse.ArgumentParser(
        description="8-rank RoCEnante vs NCCL correctness & latency benchmark"
    )
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--master-addr", type=str, default="")
    parser.add_argument("--master-port", type=int, default=29581)
    parser.add_argument("--fabric-if", type=str, default="enp1s0f1np1")
    parser.add_argument("--base-octet", type=int, default=1)
    parser.add_argument(
        "--rails",
        type=int,
        choices=(0, 1, 2),
        default=0,
        help="Optional shortcut: 1 sets NCCL_IB_HCA=rocep1s0f1, 2 sets dual-rail.",
    )
    parser.add_argument(
        "--expect-rails",
        type=int,
        default=0,
        help="If >0 (1 or 2), assert RoCEnante initialized with this rail count.",
    )
    parser.add_argument("--ar-ops", type=int, default=40)
    parser.add_argument("--ag-ops", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iters", type=int, default=25)
    parser.add_argument("--skip-ag", action="store_true")
    parser.add_argument("--skip-wide-residual", action="store_true")
    args = parser.parse_args()

    if args.rails == 1:
        os.environ["NCCL_IB_HCA"] = "rocep1s0f1"
        os.environ["B12X_ROCE_HCA"] = "rocep1s0f1"
        if args.expect_rails == 0:
            args.expect_rails = 1
    elif args.rails == 2:
        os.environ["NCCL_IB_HCA"] = "rocep1s0f1,roceP2p1s0f1"
        os.environ["B12X_ROCE_HCA"] = "rocep1s0f1,roceP2p1s0f1"
        if args.expect_rails == 0:
            args.expect_rails = 2

    rank, world_size, master_addr, master_port = _resolve_dist_env(args)
    is_root = rank == 0

    def log(msg: str) -> None:
        if is_root:
            print(msg, flush=True)

    # Enable RoCEnante + fused wide-residual before initializing TP group.
    os.environ["VLLM_ROCENANTE_ALLREDUCE"] = "1"
    os.environ["VLLM_ROCENANTE_ALLGATHER"] = "1"
    os.environ["VLLM_ROCENANTE_REQUIRE"] = "1"
    os.environ["VLLM_ROCENANTE_SELFTEST"] = "1"
    os.environ["VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL"] = "1"
    os.environ.setdefault("VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL", "0")

    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)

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
        is_rocenante_fused_wide_residual_enabled,
    )
    from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
        _fused_wide_write_read_rms_norm,
        _fused_wide_write_read_rms_norm_fake,
    )

    log(
        f"=== TP{world_size} RoCEnante vs NCCL Test "
        f"(host={socket.gethostname()}, master={master_addr}:{master_port}, "
        f"NCCL_IB_HCA={os.environ.get('NCCL_IB_HCA', '<unset>')}) ==="
    )

    vllm_config = VllmConfig.__new__(VllmConfig)
    vllm_config.model_config = None
    vllm_config.parallel_config = ParallelConfig(
        tensor_parallel_size=world_size,
        nnodes=world_size,
        distributed_executor_backend="mp",
        master_addr=master_addr,
        master_port=master_port,
    )
    vllm_config.device_config = DeviceConfig("cuda")
    vllm_config.load_config = LoadConfig()
    vllm_config.quant_config = None
    vllm_config.cache_config = type("CC", (), {"block_size": 16})()
    vllm_config.scheduler_config = type(
        "SC", (), {"max_num_batched_tokens": 2048, "max_num_seqs": 8}
    )()
    vllm_config.compilation_config = CompilationConfig(custom_ops=["all"])

    with set_current_vllm_config(vllm_config):
        faulthandler.enable()
        faulthandler.dump_traceback_later(60, repeat=True)
        log("STEP: init_distributed_environment...")
        init_distributed_environment(
            world_size=world_size,
            rank=rank,
            distributed_init_method=f"tcp://{master_addr}:{master_port}",
            local_rank=0,
        )
        log("STEP: initialize_model_parallel...")
        initialize_model_parallel(
            tensor_model_parallel_size=world_size,
            pipeline_model_parallel_size=1,
        )
        faulthandler.cancel_dump_traceback_later()
        log("STEP: model parallel initialized!")

    tp_group = get_tp_group()
    cpu_group = tp_group.cpu_group
    device_group = tp_group.device_group
    dev_comm = tp_group.device_communicator
    roce_comm = getattr(dev_comm, "roce_ar_comm", None)

    assert roce_comm is not None and not roce_comm.disabled, (
        f"Rank {rank}: RoCEnante failed to initialize or is disabled"
    )
    rt = roce_comm.raw_runtime
    assert rt is not None
    stats0 = roce_comm.stats()
    log(
        f"ROCENANTE_INIT world={rt.world_size} rails={rt.rail_count} "
        f"hcas={getattr(roce_comm._runtime, 'hca_names', ())} "
        f"api={getattr(roce_comm._runtime, 'api', '?')} "
        f"slot_bytes={stats0.get('slot_bytes', '?')} "
        f"max_ar={roce_comm.max_size} max_ag={roce_comm.max_gather}"
    )

    if args.expect_rails > 0 and rt.rail_count != args.expect_rails:
        from b12x.comm import roce as b12x_roce

        sig = inspect.signature(b12x_roce.AllReduce.from_exchange_group)
        raise AssertionError(
            f"Expected {args.expect_rails} rail(s), got rail_count={rt.rail_count} "
            f"(NCCL_IB_HCA={os.environ.get('NCCL_IB_HCA')!r}, "
            f"hcas={getattr(roce_comm._runtime, 'hca_names', ())}, "
            f"from_exchange_group signature={sig})"
        )

    # Probe int32 all-gather eligibility (TP8 indexer row-split: 256 x 2048 int32 = 2 MiB)
    probe_i32 = torch.zeros((256, 2048), dtype=torch.int32, device=device)
    accepts_i32 = roce_comm.should_all_gather(probe_i32, 0)
    i32_issue: str | None = None
    log(
        f"INT32_AG_PROBE (256, 2048) int32 (2 MiB, TP8 indexer row-split): "
        f"should_all_gather={accepts_i32}"
    )
    if accepts_i32:
        try:
            x_i32 = torch.full((256, 2048), rank + 1, dtype=torch.int32, device=device)
            y_i32_r = roce_comm.all_gather(x_i32, dim=0)
            y_i32_n = _nccl_all_gather(dev_comm, device_group, world_size, x_i32, 0)
            torch.cuda.synchronize(device)
            assert torch.equal(y_i32_r, y_i32_n), "int32 AG mismatch vs PyNCCL"
            log("INT32_AG_PROBE eager execution: PASS (0-DIFF vs PyNCCL)")
        except Exception as exc:
            i32_issue = f"int32 AG accepted by should_all_gather but failed: {exc}"
            log(f"INT32_AG_PROBE WARNING: {i32_issue}")

    # =========================================================================
    # SECTION 1: ALL-REDUCE (BF16) — Correctness & Latency (Eager + CUDA Graph)
    # =========================================================================
    log("\n=== 1. ALL-REDUCE BF16 (Eager & CUDA Graph: RoCEnante vs PyNCCL) ===")
    log(
        f"{'Shape':<14} {'Bytes':>8} | {'Eager NCCL':>10} {'Eager RoCE':>10} {'Spd':>6} | "
        f"{'Graph NCCL':>10} {'Graph RoCE':>10} {'Spd':>6} | {'MaxRank':>8} {'Exact'}"
    )
    log("-" * 106)

    ar_shapes = [
        # Required 1..8 rows x 5632 BF16
        (1, HIDDEN),
        (2, HIDDEN),
        (3, HIDDEN),
        (4, HIDDEN),
        (5, HIDDEN),
        (6, HIDDEN),
        (7, HIDDEN),
        (8, HIDDEN),
        # Latent MoE widths (H=1536 BF16, 1..5 + 8 rows)
        (1, LATENT),
        (2, LATENT),
        (3, LATENT),
        (4, LATENT),
        (5, LATENT),
        (8, LATENT),
        # Larger prefill / batch crossover checks
        (16, HIDDEN),
        (64, HIDDEN),
    ]

    for shape in ar_shapes:
        gen = torch.Generator(device="cpu").manual_seed(1000 + rank * 97 + shape[0] * 13 + shape[1])
        x = (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25).to(
            device=device, dtype=torch.bfloat16
        )
        nbytes = x.numel() * x.element_size()
        assert roce_comm.should_all_reduce(x), f"Expected RoCEnante AR for {shape}"

        # Exact strict rank-order FP32 reference
        all_inputs = _gather_cpu_tensors(x, cpu_group)
        ref = torch.zeros(shape, dtype=torch.float32)
        for p in all_inputs:
            ref = ref + p.float()
        ref_bf16 = ref.bfloat16().to(device)

        # Eager correctness
        y_roce = roce_comm.all_reduce(x)
        y_nccl = _nccl_all_reduce(dev_comm, device_group, x)
        torch.cuda.synchronize(device)
        _check_all_ranks_equal(y_roce, cpu_group, f"AR eager {shape}")
        bit_exact_eager = bool(torch.equal(y_roce, ref_bf16))
        ref_diff = (y_roce.float() - ref_bf16.float()).abs().max().item()
        nccl_diff = (y_roce.float() - y_nccl.float()).abs().max().item()
        assert bit_exact_eager or ref_diff <= 1e-5, (
            f"AR eager {shape} mismatch vs rank-order ref: max_diff={ref_diff}"
        )
        assert nccl_diff <= 0.0625, (
            f"AR eager {shape} mismatch vs NCCL: max_diff={nccl_diff}"
        )

        # Graph correctness (1-op capture)
        y_graph = torch.empty_like(x)
        s_chk = torch.cuda.Stream(device=device)
        with torch.cuda.stream(s_chk):
            roce_comm.all_reduce(x, out=y_graph)
        torch.cuda.synchronize(device)
        g_chk = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s_chk), roce_comm.capture(s_chk):
            with torch.cuda.graph(g_chk, stream=s_chk):
                roce_comm.all_reduce(x, out=y_graph)
        y_graph.zero_()
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)
        with torch.cuda.stream(s_chk):
            g_chk.replay()
        torch.cuda.synchronize(device)
        _check_all_ranks_equal(y_graph, cpu_group, f"AR graph {shape}")
        bit_exact_graph = bool(torch.equal(y_graph, ref_bf16))
        assert bit_exact_graph, f"AR graph {shape} not bit-exact vs rank-order ref"
        del g_chk

        # Timing: eager & CUDA graph
        out_roce = torch.empty_like(x)
        e_nccl, _, _, _ = _bench_eager(
            lambda: _nccl_all_reduce(dev_comm, device_group, x),
            ops=args.ar_ops,
            warmup=args.warmup,
            iters=args.iters,
            cpu_group=cpu_group,
            device=device,
        )
        e_roce, _, _, _ = _bench_eager(
            lambda: roce_comm.all_reduce(x, out=out_roce),
            ops=args.ar_ops,
            warmup=args.warmup,
            iters=args.iters,
            cpu_group=cpu_group,
            device=device,
        )
        g_nccl, _, _, _ = _bench_graph(
            lambda: _nccl_all_reduce(dev_comm, device_group, x),
            roce_comm=None,
            ops=args.ar_ops,
            warmup=args.warmup,
            iters=args.iters,
            cpu_group=cpu_group,
            device=device,
        )
        g_roce, _, _, g_roce_max = _bench_graph(
            lambda: roce_comm.all_reduce(x, out=out_roce),
            roce_comm=roce_comm,
            ops=args.ar_ops,
            warmup=args.warmup,
            iters=args.iters,
            cpu_group=cpu_group,
            device=device,
        )

        exact_str = "BIT-EXACT" if (bit_exact_eager and bit_exact_graph) else f"err={ref_diff:.1e}"
        log(
            f"{str(shape):<14} {nbytes:>8d} | "
            f"{e_nccl:>8.1f}us {e_roce:>8.1f}us {e_nccl / e_roce:>5.2f}x | "
            f"{g_nccl:>8.1f}us {g_roce:>8.1f}us {g_nccl / g_roce:>5.2f}x | "
            f"{g_roce_max:>6.1f}us {exact_str}"
        )

    # =========================================================================
    # SECTION 2: ALL-GATHER — Draft Quad, FR-Spec, Target LM Head, Indexer H2/H1
    # =========================================================================
    log("\n=== 2. ALL-GATHER (Eager & CUDA Graph: RoCEnante vs PyNCCL) ===")
    log(
        f"{'Role / Shard':<32} {'ShardB':>8} | {'Eager NCCL':>10} {'Eager RoCE':>10} {'Spd':>6} | "
        f"{'Graph NCCL':>10} {'Graph RoCE':>10} {'Spd':>6} | {'Exact'}"
    )
    log("-" * 116)

    ag_cases: list[tuple[str, tuple[int, ...], torch.dtype, int]] = [
        # Draft local-argmax + LSE 16B quad (LogitsProcessor.get_top_tokens_and_confidence)
        ("draft_quad (1,4) f32 d=-1", (1, 4), torch.float32, -1),
        ("draft_quad (2,4) f32 d=-1", (2, 4), torch.float32, -1),
        ("draft_quad (4,4) f32 d=-1", (4, 4), torch.float32, -1),
        ("draft_quad (5,4) f32 d=-1", (5, 4), torch.float32, -1),
        ("draft_quad (8,4) f32 d=-1", (8, 4), torch.float32, -1),
        # Draft FR-Spec 96K TP8 shard (98304 / 8 = 12288)
        ("frspec_96k (1,12288) f32 d=-1", (1, 12288), torch.float32, -1),
        ("frspec_96k (4,12288) f32 d=-1", (4, 12288), torch.float32, -1),
        # Target lm_head TP8 shard (262144 / 8 = 32768)
        ("target_head (1,32768) f32 d=-1", (1, 32768), torch.float32, -1),
        ("target_head (4,32768) f32 d=-1", (4, 32768), torch.float32, -1),
        ("target_head (5,32768) f32 d=-1", (5, 32768), torch.float32, -1),
        ("target_head (8,32768) f32 d=-1", (8, 32768), torch.float32, -1),
        # Indexer key-split (H2) candidates dim=0
        ("idx_key (1,2048,2) f32 d=0", (1, 2048, 2), torch.float32, 0),
        ("idx_key (4,2048,2) f32 d=0", (4, 2048, 2), torch.float32, 0),
        ("idx_key (5,2048,2) f32 d=0", (5, 2048, 2), torch.float32, 0),
    ]
    if accepts_i32 and i32_issue is None:
        ag_cases.append(
            ("idx_row (256,2048) i32 d=0", (256, 2048), torch.int32, 0)
        )
    if args.skip_ag:
        ag_cases = []

    for label, shape, dtype, dim in ag_cases:
        gen = torch.Generator(device="cpu").manual_seed(2000 + rank * 131 + shape[0])
        if dtype == torch.int32:
            x = torch.randint(
                0, 100000, shape, generator=gen, dtype=torch.int32
            ).to(device)
        else:
            x = torch.randn(shape, generator=gen, dtype=torch.float32).to(
                device=device, dtype=dtype
            )
        shard_bytes = x.numel() * x.element_size()
        assert roce_comm.should_all_gather(x, dim), (
            f"Expected RoCEnante AG for {label} ({shard_bytes} B)"
        )

        # Eager correctness vs PyNCCL
        y_roce = roce_comm.all_gather(x, dim=dim)
        y_nccl = _nccl_all_gather(dev_comm, device_group, world_size, x, dim)
        torch.cuda.synchronize(device)
        _check_all_ranks_equal(y_roce, cpu_group, f"AG eager {label}")
        assert torch.equal(y_roce, y_nccl), f"AG eager mismatch for {label}"

        # Graph correctness
        y_graph = torch.empty_like(y_nccl)
        s_chk = torch.cuda.Stream(device=device)
        with torch.cuda.stream(s_chk):
            roce_comm.all_gather(x, dim=dim, out=y_graph)
        torch.cuda.synchronize(device)
        g_chk = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s_chk), roce_comm.capture(s_chk):
            with torch.cuda.graph(g_chk, stream=s_chk):
                roce_comm.all_gather(x, dim=dim, out=y_graph)
        y_graph.zero_()
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)
        with torch.cuda.stream(s_chk):
            g_chk.replay()
        torch.cuda.synchronize(device)
        _check_all_ranks_equal(y_graph, cpu_group, f"AG graph {label}")
        assert torch.equal(y_graph, y_nccl), f"AG graph mismatch for {label}"
        del g_chk

        out_roce = torch.empty_like(y_nccl)
        e_nccl, _, _, _ = _bench_eager(
            lambda: _nccl_all_gather(dev_comm, device_group, world_size, x, dim),
            ops=args.ag_ops,
            warmup=args.warmup,
            iters=args.iters,
            cpu_group=cpu_group,
            device=device,
        )
        e_roce, _, _, _ = _bench_eager(
            lambda: roce_comm.all_gather(x, dim=dim, out=out_roce),
            ops=args.ag_ops,
            warmup=args.warmup,
            iters=args.iters,
            cpu_group=cpu_group,
            device=device,
        )
        g_nccl, _, _, _ = _bench_graph(
            lambda: _nccl_all_gather(dev_comm, device_group, world_size, x, dim),
            roce_comm=None,
            ops=args.ag_ops,
            warmup=args.warmup,
            iters=args.iters,
            cpu_group=cpu_group,
            device=device,
        )
        g_roce, _, _, _ = _bench_graph(
            lambda: roce_comm.all_gather(x, dim=dim, out=out_roce),
            roce_comm=roce_comm,
            ops=args.ag_ops,
            warmup=args.warmup,
            iters=args.iters,
            cpu_group=cpu_group,
            device=device,
        )
        log(
            f"{label:<32} {shard_bytes:>8d} | "
            f"{e_nccl:>8.1f}us {e_roce:>8.1f}us {e_nccl / e_roce:>5.2f}x | "
            f"{g_nccl:>8.1f}us {g_roce:>8.1f}us {g_nccl / g_roce:>5.2f}x | 0-DIFF"
        )

    # =========================================================================
    # SECTION 3: FUSED WIDE-RESIDUAL (BF16 & FP32 streams, BF16 & MXFP8)
    # =========================================================================
    if not args.skip_wide_residual:
        log("\n=== 3. FUSED ROCENANTE WIDE-RESIDUAL (H=5632, S=3, TP8) ===")
        assert is_rocenante_fused_wide_residual_enabled(
            HIDDEN, tp_size=world_size, dcp_size=1
        ), f"Expected is_rocenante_fused_wide_residual_enabled=True for TP{world_size}"
        fused_op = RoceWideResidual(roce_comm, hidden_size=HIDDEN, num_streams=STREAMS)
        log(
            f"FUSED_WIDE_INIT tp={fused_op.tp} hidden={fused_op.hidden_size} "
            f"streams={fused_op.num_streams} capacity={fused_op.capacity} "
            f"rails={rt.rail_count}"
        )

        # Shared deterministic weights across all ranks
        g_shared = torch.Generator(device="cpu").manual_seed(777)
        write_logit = torch.tensor([0.2, -0.3, 0.5], dtype=torch.float32, device=device)
        retention_logit = torch.tensor([-0.4, 0.1, 0.6], dtype=torch.float32, device=device)
        read_logit1 = torch.tensor([0.3, -0.2, 0.1], dtype=torch.float32, device=device)
        read_logit2 = torch.tensor([-0.1, 0.4, -0.5], dtype=torch.float32, device=device)
        gamma1 = (torch.randn(HIDDEN, generator=g_shared) * 0.5 + 1.0).to(
            device=device, dtype=torch.bfloat16
        )
        gamma2 = (torch.randn(HIDDEN, generator=g_shared) * 0.5 + 1.0).to(
            device=device, dtype=torch.bfloat16
        )
        max_forget = 0.25
        eps1 = eps2 = 1e-6

        wr_cases = [
            # (M, stream_dtype, name, (eu, sn1, q1, r2, sn2, q2))
            (1, torch.bfloat16, "bf16_s1", (0, 1, 0, 0, 0, 0)),
            (1, torch.bfloat16, "bf16_eu_r2", (1, 1, 0, 1, 1, 0)),
            (1, torch.bfloat16, "mxfp8_eu_r2_q12", (1, 1, 1, 1, 1, 1)),
            (4, torch.bfloat16, "bf16_s1", (0, 1, 0, 0, 0, 0)),
            (4, torch.bfloat16, "bf16_eu_r2", (1, 1, 0, 1, 1, 0)),
            (4, torch.bfloat16, "mxfp8_s1_q1", (0, 0, 1, 0, 0, 0)),
            (4, torch.bfloat16, "mxfp8_eu_r2_q12", (1, 1, 1, 1, 1, 1)),
            (5, torch.bfloat16, "bf16_eu_r2", (1, 1, 0, 1, 1, 0)),
            (5, torch.bfloat16, "mxfp8_eu_r2_q12", (1, 1, 1, 1, 1, 1)),
            (8, torch.bfloat16, "bf16_s1", (0, 1, 0, 0, 0, 0)),
            (8, torch.bfloat16, "mxfp8_eu_r2_q12", (1, 1, 1, 1, 1, 1)),
            (4, torch.float32, "fp32s_eu_r2", (1, 1, 0, 1, 1, 0)),
        ]

        log(
            f"{'Case':<24} | {'Unfused NCCL':>12} {'Unfused RoCE':>12} {'Fused RoCE':>11} "
            f"{'Delta':>8} | {'Status'}"
        )
        log("-" * 94)

        for m, s_dtype, name, (eu, sn1, q1, r2, sn2, q2) in wr_cases:
            flags = RoceWideResidual.encode_flags(
                has_extra_update=bool(eu),
                store_normed1=bool(sn1),
                quantize1=bool(q1),
                read2=bool(r2),
                store_normed2=bool(sn2),
                quantize2=bool(q2),
            )
            assert RoceWideResidual.supports_flags(flags)

            g_rank = torch.Generator(device="cpu").manual_seed(3000 + rank * 41 + m)
            g_comm = torch.Generator(device="cpu").manual_seed(4000 + m)
            partial = (torch.randn(m, HIDDEN, generator=g_rank) * 0.25).to(
                device=device, dtype=torch.bfloat16
            )
            streams_3d = (torch.randn(m, STREAMS, HIDDEN, generator=g_comm) * 0.25).to(
                device=device, dtype=s_dtype
            )
            streams_2d = streams_3d.reshape(m, STREAMS * HIDDEN).contiguous()
            extra = (
                (torch.randn(m, HIDDEN, generator=g_comm) * 0.25).to(
                    device=device, dtype=torch.bfloat16
                )
                if eu
                else None
            )

            all_partials = [p.to(device) for p in _gather_cpu_tensors(partial, cpu_group)]
            ref_ns_3d, ref_o1, ref_o2 = _ref_wide_residual(
                all_partials,
                streams_3d,
                extra,
                write_logit,
                retention_logit,
                max_forget,
                read_logit1,
                gamma1,
                eps1,
                read_logit2 if r2 else None,
                gamma2 if r2 else None,
                eps2,
            )

            # Allocate outputs matching Triton wide_residual contract
            outs = _fused_wide_write_read_rms_norm_fake(
                streams_2d,
                partial,
                extra,
                write_logit,
                retention_logit,
                max_forget,
                read_logit1,
                gamma1,
                eps1,
                bool(sn1),
                bool(q1),
                read_logit2 if r2 else None,
                gamma2 if r2 else None,
                eps2,
                bool(sn2),
                bool(q2),
            )
            new_streams, out1, q1_t, s1_t, out2, q2_t, s2_t = outs
            if q1 and s1_t is not None:
                s1_t.view(torch.uint8).fill_(0xFF)
            if r2 and q2 and s2_t is not None:
                s2_t.view(torch.uint8).fill_(0xFF)

            def _run_fused() -> None:
                fused_op.run_into(
                    partial=partial,
                    streams=streams_2d,
                    extra_update=extra,
                    write_logit=write_logit,
                    retention_logit=retention_logit,
                    max_forget=max_forget,
                    read_logit1=read_logit1,
                    gamma1=gamma1,
                    eps1=eps1,
                    read_logit2=read_logit2 if r2 else None,
                    gamma2=gamma2 if r2 else None,
                    eps2=eps2,
                    flags=flags,
                    outputs=(
                        new_streams,
                        out1 if sn1 else None,
                        q1_t if q1 else None,
                        s1_t if q1 else None,
                        out2 if (r2 and sn2) else None,
                        q2_t if (r2 and q2) else None,
                        s2_t if (r2 and q2) else None,
                    ),
                )

            # Eager correctness
            _run_fused()
            torch.cuda.synchronize(device)
            _check_all_ranks_equal(new_streams, cpu_group, f"WR new_streams M={m} {name}")
            ns_err = (new_streams.view(m, STREAMS, HIDDEN).float() - ref_ns_3d.float()).abs().max().item()
            assert ns_err < 2e-2, f"WR M={m} {name}: new_streams err={ns_err}"

            if sn1 and out1 is not None:
                _check_all_ranks_equal(out1, cpu_group, f"WR out1 M={m} {name}")
                o1_err = (out1.float() - ref_o1.float()).abs().max().item()
                assert o1_err < 2e-2, f"WR M={m} {name}: out1 err={o1_err}"
            if r2 and sn2 and out2 is not None and ref_o2 is not None:
                _check_all_ranks_equal(out2, cpu_group, f"WR out2 M={m} {name}")
                o2_err = (out2.float() - ref_o2.float()).abs().max().item()
                assert o2_err < 2e-2, f"WR M={m} {name}: out2 err={o2_err}"
            if q1 and q1_t is not None and s1_t is not None:
                _check_all_ranks_equal(q1_t, cpu_group, f"WR q1 M={m} {name}")
                _check_all_ranks_equal(s1_t, cpu_group, f"WR s1 M={m} {name}")
                padded_m = ((m + 127) // 128) * 128
                s1_cpu = s1_t.view(torch.uint8).reshape(-1).cpu()
                for r_pad in (m, m + 1, padded_m - 1):
                    for g_col in (0, 7, 175):
                        assert s1_cpu[_swizzled_scale_offset(r_pad, g_col)].item() == 0, (
                            f"Scale padding not zeroed at row={r_pad}, g={g_col}"
                        )
                deq1 = _dequant_mxfp8(q1_t, s1_t)
                cos1 = torch.nn.functional.cosine_similarity(
                    deq1.flatten(), ref_o1.float().cpu().flatten(), dim=0
                ).item()
                assert cos1 > 0.999, f"WR M={m} {name}: q1 cos={cos1}"
            if r2 and q2 and q2_t is not None and s2_t is not None and ref_o2 is not None:
                deq2 = _dequant_mxfp8(q2_t, s2_t)
                cos2 = torch.nn.functional.cosine_similarity(
                    deq2.flatten(), ref_o2.float().cpu().flatten(), dim=0
                ).item()
                assert cos2 > 0.999, f"WR M={m} {name}: q2 cos={cos2}"

            # Unfused Triton baselines inside CUDA graph
            ar_buf = torch.empty_like(partial)

            def _run_unfused_roce() -> None:
                red = roce_comm.all_reduce(partial, out=ar_buf)
                _fused_wide_write_read_rms_norm(
                    streams_2d,
                    red,
                    extra,
                    write_logit,
                    retention_logit,
                    max_forget,
                    read_logit1,
                    gamma1,
                    eps1,
                    bool(sn1),
                    bool(q1),
                    read_logit2 if r2 else None,
                    gamma2 if r2 else None,
                    eps2,
                    bool(sn2),
                    bool(q2),
                )

            def _run_unfused_nccl() -> None:
                red = _nccl_all_reduce(dev_comm, device_group, partial)
                _fused_wide_write_read_rms_norm(
                    streams_2d,
                    red,
                    extra,
                    write_logit,
                    retention_logit,
                    max_forget,
                    read_logit1,
                    gamma1,
                    eps1,
                    bool(sn1),
                    bool(q1),
                    read_logit2 if r2 else None,
                    gamma2 if r2 else None,
                    eps2,
                    bool(sn2),
                    bool(q2),
                )

            t_unf_nccl, _, _, _ = _bench_graph(
                _run_unfused_nccl,
                roce_comm=None,
                ops=args.ar_ops,
                warmup=args.warmup,
                iters=args.iters,
                cpu_group=cpu_group,
                device=device,
            )
            t_unf_roce, _, _, _ = _bench_graph(
                _run_unfused_roce,
                roce_comm=roce_comm,
                ops=args.ar_ops,
                warmup=args.warmup,
                iters=args.iters,
                cpu_group=cpu_group,
                device=device,
            )
            t_fused, _, _, _ = _bench_graph(
                _run_fused,
                roce_comm=roce_comm,
                ops=args.ar_ops,
                warmup=args.warmup,
                iters=args.iters,
                cpu_group=cpu_group,
                device=device,
            )

            case_lbl = f"M={m} {name}"
            log(
                f"{case_lbl:<24} | {t_unf_nccl:>10.1f}us {t_unf_roce:>10.1f}us "
                f"{t_fused:>9.1f}us {t_fused - t_unf_roce:>+7.1f}us | "
                f"PASS (ns_err={ns_err:.4f})"
            )

        # Mixed CUDA graph interleaving: standalone AR + fused wide-residual + AG
        log("\n=== 4. MIXED CUDA GRAPH INTERLEAVING (AR + Fused WR + AG) ===")
        m_mix = 4
        x_lat = torch.full((m_mix, LATENT), float(rank + 1), dtype=torch.bfloat16, device=device)
        y_lat = torch.empty_like(x_lat)
        x_quad = torch.full((m_mix, 4), float(rank), dtype=torch.float32, device=device)
        y_quad = torch.empty((m_mix, world_size * 4), dtype=torch.float32, device=device)
        x_part = torch.full((m_mix, HIDDEN), float(rank + 1) * 0.125, dtype=torch.bfloat16, device=device)
        s_mix = torch.zeros((m_mix, STREAMS * HIDDEN), dtype=torch.bfloat16, device=device)
        fl_mix = RoceWideResidual.encode_flags(
            has_extra_update=False,
            store_normed1=True,
            quantize1=False,
            read2=False,
            store_normed2=False,
            quantize2=False,
        )
        ns_mix = torch.empty_like(s_mix)
        o1_mix = torch.empty((m_mix, HIDDEN), dtype=torch.bfloat16, device=device)

        def _mixed_step() -> None:
            roce_comm.all_reduce(x_lat, out=y_lat)
            fused_op.run_into(
                partial=x_part,
                streams=s_mix,
                extra_update=None,
                write_logit=write_logit,
                retention_logit=retention_logit,
                max_forget=max_forget,
                read_logit1=read_logit1,
                gamma1=gamma1,
                eps1=eps1,
                read_logit2=None,
                gamma2=None,
                eps2=0.0,
                flags=fl_mix,
                outputs=(ns_mix, o1_mix, None, None, None, None, None),
            )
            roce_comm.all_gather(x_quad, dim=-1, out=y_quad)
            roce_comm.all_reduce(x_lat, out=y_lat)

        s_m = torch.cuda.Stream(device=device)
        with torch.cuda.stream(s_m):
            _mixed_step()
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)
        g_mix = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s_m), roce_comm.capture(s_m):
            with torch.cuda.graph(g_mix, stream=s_m):
                _mixed_step()
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)
        with torch.cuda.stream(s_m):
            for _ in range(20):
                g_mix.replay()
        torch.cuda.synchronize(device)
        expected_sum = world_size * (world_size + 1) // 2
        assert bool((y_lat == expected_sum).all()), f"Mixed AR got {y_lat[0, :4]}"
        want_q = torch.arange(world_size, dtype=torch.float32, device=device).repeat_interleave(4)
        assert bool((y_quad[0] == want_q).all()), f"Mixed AG got {y_quad[0]}"
        _check_all_ranks_equal(ns_mix, cpu_group, "Mixed graph fused WR new_streams")
        _check_all_ranks_equal(o1_mix, cpu_group, "Mixed graph fused WR out1")
        del g_mix
        log("PASS: 20x mixed CUDA graph replays (AR + Fused WR + AG + AR) bit-exact across all ranks")

    roce_comm.check_health()
    stats_end = roce_comm.stats()
    log(f"\nROCENANTE_FINAL_STATS {stats_end}")
    dist.barrier(group=cpu_group)
    destroy_model_parallel()
    destroy_distributed_environment()
    if i32_issue is not None:
        raise RuntimeError(i32_issue)
    log(f"\nALL TP{world_size} ROCENANTE TESTS PASSED (rails={rt.rail_count})!")


if __name__ == "__main__":
    main()
