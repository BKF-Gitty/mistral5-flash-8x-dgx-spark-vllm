#!/usr/bin/env python3
"""8-rank prototype comparing 1-shot RoCEnante AllReduce (7 peers) vs 2-step
hierarchical RoCEnante AllReduce (4x2: 4-rank quad + 2-rank partner = 4 peers,
and 2x4: 2-rank partner + 4-rank quad) inside CUDA graphs.

Benchmarks 1-shot with only rt8 open, then closes rt8 and benchmarks 2-step
with only (rt4, rt2) open so proxy threads do not cross-interfere, and uses the
same barrier-free CUDA-graph replay loop as test_tp8_rocenante.py.
"""

from __future__ import annotations

import argparse
import os
import statistics
import torch
import torch.distributed as dist

HIDDEN = 5632
LATENT = 1536


def _bench_graph(fn, rts, ops: int, warmup: int, iters: int, cpu_group, device):
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        fn(stream)
        fn(stream)
    torch.cuda.synchronize(device)
    dist.barrier(group=cpu_group)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        ctxs = [rt.capture(stream) for rt in rts]
        for c in ctxs:
            c.__enter__()
        try:
            with torch.cuda.graph(g, stream=stream):
                for _ in range(ops):
                    fn(stream)
        finally:
            for c in reversed(ctxs):
                c.__exit__(None, None, None)
    torch.cuda.synchronize(device)
    dist.barrier(group=cpu_group)

    with torch.cuda.stream(stream):
        for _ in range(warmup):
            g.replay()
    torch.cuda.synchronize(device)
    for rt in rts:
        rt.check_health()
    dist.barrier(group=cpu_group)

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    samples = []
    # Do NOT put a Gloo TCP barrier inside the loop; the RDMA AR itself synchronizes ranks.
    with torch.cuda.stream(stream):
        for _ in range(iters):
            ev_s.record(stream)
            g.replay()
            ev_e.record(stream)
            stream.synchronize()
            samples.append(ev_s.elapsed_time(ev_e) * 1000.0 / ops)
    for rt in rts:
        rt.check_health()
    del g
    med = statistics.median(samples)
    all_meds = [0.0] * dist.get_world_size(group=cpu_group)
    dist.all_gather_object(all_meds, med, group=cpu_group)
    return all_meds[0], max(all_meds)


def _make_rt_and_plan(roce, group, device):
    from b12x.preparation import PreparationSession, PreparedCall

    rt = roce.AllReduce.from_exchange_group(
        exchange_group=group,
        device=device,
        max_size=2 * 1024 * 1024,
        max_gather_bytes=16,
    )
    query = roce.query_from_runtime(
        rt,
        surface="AllReduce.all_reduce",
        call={"dtypes": ("bfloat16",)},
        topology="roce_rdma",
        peer_hosts=tuple(f"rank-{r}" for r in range(rt.world_size)),
    )
    plan = roce.plan(query, runtime=rt)
    session = PreparationSession(device=device, autotune=False, compile_workers=0)
    session.prepare(
        (plan.request(name="test_2step", prepare_call=lambda _s: PreparedCall(run=lambda: None)),)
    )
    return rt, plan, session


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rails", type=int, default=2)
    parser.add_argument("--ops", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iters", type=int, default=21)
    args = parser.parse_args()

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    assert world == 8, f"Expected world=8, got {world}"
    master_addr = os.environ["MASTER_ADDR"]
    master_port = os.environ["MASTER_PORT"]

    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://{master_addr}:{master_port}",
        world_size=world,
        rank=rank,
    )
    cpu_group = dist.group.WORLD

    quad_groups = [
        dist.new_group(ranks=[0, 1, 2, 3], backend="gloo"),
        dist.new_group(ranks=[4, 5, 6, 7], backend="gloo"),
    ]
    pair_groups = [
        dist.new_group(ranks=[r, r + 4], backend="gloo")
        for r in range(4)
    ]
    my_quad = quad_groups[rank // 4]
    my_pair = pair_groups[rank % 4]

    from b12x.comm import roce

    hcas = "rocep1s0f1,roceP2p1s0f1" if args.rails == 2 else "rocep1s0f1"
    os.environ["B12X_ROCE_HCA"] = hcas
    if not os.getenv("B12X_ROCE_CACHE_DIR") and os.path.isdir("/cache") and os.access("/cache", os.W_OK):
        os.environ["B12X_ROCE_CACHE_DIR"] = "/cache/b12x/roce"
    os.environ.setdefault("B12X_ROCE_SPIN_LIMIT", "200000000")

    shapes = [
        (1, HIDDEN),
        (2, HIDDEN),
        (3, HIDDEN),
        (4, HIDDEN),
        (5, HIDDEN),
        (6, HIDDEN),
        (8, HIDDEN),
        (1, LATENT),
        (4, LATENT),
        (5, LATENT),
        (16, HIDDEN),
        (64, HIDDEN),
    ]

    inputs = {}
    for shape in shapes:
        gen = torch.Generator(device="cpu").manual_seed(5000 + rank * 71 + shape[0] * 17 + shape[1])
        inputs[shape] = (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25).to(
            device=device, dtype=torch.bfloat16
        )

    # Phase 1: 1-shot alone (only rt8 open)
    rt8, plan8, sess8 = _make_rt_and_plan(roce, cpu_group, device)
    rails_actual = rt8.rail_count
    refs = {}
    t1_map = {}
    for shape in shapes:
        x = inputs[shape]
        y1 = torch.empty_like(x)
        rt8.all_reduce(x, out=y1, plan=plan8)
        torch.cuda.synchronize(device)
        refs[shape] = y1.cpu()
        t1_r0, t1_max = _bench_graph(
            lambda s, _x=x, _y=y1: rt8.all_reduce(_x, out=_y, stream=s, plan=plan8),
            [rt8], args.ops, args.warmup, args.iters, cpu_group, device,
        )
        t1_map[shape] = (t1_r0, t1_max)
    sess8.close()
    rt8.close()
    dist.barrier(group=cpu_group)

    # Phase 2: 2-step alone (only rt4 + rt2 open)
    rt4, plan4, sess4 = _make_rt_and_plan(roce, my_quad, device)
    rt2, plan2, sess2 = _make_rt_and_plan(roce, my_pair, device)
    dist.barrier(group=cpu_group)

    rot = os.environ.get("B12X_ROCE_ROTATE_PEERS", "0")
    if rank == 0:
        print(
            f"=== 8-rank 1-shot vs 2-step (4x2 & 2x4) RoCEnante AR "
            f"(rails={rails_actual}, rotate={rot}, ops={args.ops}) ===",
            flush=True,
        )
        print(
            f"{'Shape':<14} {'Bytes':>8} | {'1-shot':>8} {'2-st(4x2)':>10} {'2-st(2x4)':>10} | "
            f"{'4x2 vs 1sh':>10} {'2x4 vs 1sh':>10} | {'MaxDiff4x2':>10}",
            flush=True,
        )
        print("-" * 102, flush=True)

    for shape in shapes:
        x = inputs[shape]
        tmp = torch.empty_like(x)
        y42 = torch.empty_like(x)
        y24 = torch.empty_like(x)

        rt4.all_reduce(x, out=tmp, plan=plan4)
        rt2.all_reduce(tmp, out=y42, plan=plan2)
        rt2.all_reduce(x, out=tmp, plan=plan2)
        rt4.all_reduce(tmp, out=y24, plan=plan4)
        torch.cuda.synchronize(device)
        ref = refs[shape].float()
        diff42 = (y42.cpu().float() - ref).abs().max().item()
        diff24 = (y24.cpu().float() - ref).abs().max().item()
        assert diff42 <= 0.0625 and diff24 <= 0.0625, f"{shape}: diff42={diff42}, diff24={diff24}"

        t42_r0, _ = _bench_graph(
            lambda s, _x=x, _t=tmp, _y=y42: (
                rt4.all_reduce(_x, out=_t, stream=s, plan=plan4),
                rt2.all_reduce(_t, out=_y, stream=s, plan=plan2),
            ),
            [rt4, rt2], args.ops, args.warmup, args.iters, cpu_group, device,
        )
        t24_r0, _ = _bench_graph(
            lambda s, _x=x, _t=tmp, _y=y24: (
                rt2.all_reduce(_x, out=_t, stream=s, plan=plan2),
                rt4.all_reduce(_t, out=_y, stream=s, plan=plan4),
            ),
            [rt2, rt4], args.ops, args.warmup, args.iters, cpu_group, device,
        )
        t1_r0, _ = t1_map[shape]
        if rank == 0:
            nbytes = x.numel() * 2
            print(
                f"{str(shape):<14} {nbytes:>8d} | {t1_r0:>6.1f}us {t42_r0:>8.1f}us {t24_r0:>8.1f}us | "
                f"{t1_r0 / t42_r0:>9.2f}x {t1_r0 / t24_r0:>9.2f}x | {diff42:>10.4f}",
                flush=True,
            )

    sess2.close()
    sess4.close()
    rt2.close()
    rt4.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
