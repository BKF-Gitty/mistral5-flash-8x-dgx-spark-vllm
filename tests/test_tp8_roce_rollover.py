#!/usr/bin/env python3
"""Run inside the overlay image, alongside test_tp8_roce_wide_two_shot.py.

python3 tests/test_tp8_roce_rollover.py --simulate-1gpu
python3 tests/test_tp8_roce_rollover.py --master-port 29637  # on each of eight ranks

Optional --fault rows|phase|timeout ends in an expected poisoned graph at seq 0.
The test-only C entry is compiled here, never installed in the server.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes as ct
import os
from pathlib import Path
import subprocess
import tempfile
import threading
from types import SimpleNamespace

import torch
import torch.distributed as dist

from test_tp8_roce_wide_two_shot import (
    HIDDEN,
    STREAMS,
    RoceWideResidual,
    _make_vllm_config,
    _resolve_dist_env,
)

WORLD, M, MASK = 8, 6, 0xFFFFFFFF
BF = torch.bfloat16
# Substitute only the verbs post. The production thread still decodes doorbells,
# forms stripes and inline flags, and chooses the per-destination send address.
# Python supplies remote payloads before each replay. Compare each outbound
# stripe with a separate expected packet before returning the peer's flag.
TEST_C = r"""
#define _GNU_SOURCE
#include <infiniband/verbs.h>
static int loopback(struct ibv_qp*, struct ibv_send_wr*, struct ibv_send_wr**);
#define ibv_post_send loopback
#include "_roce_proxy.c"

static roce_ctx_t sim;
static struct ibv_mr mr;
static uint8_t *expected;
static uint32_t corrupt;
static int loopback(struct ibv_qp *qp, struct ibv_send_wr *wr, struct ibv_send_wr **bad) {
    int p = wr->wr_id;
    if (wr->next) {
        size_t off = wr->wr.rdma.remote_addr - sim.peer_addr[p];
        if (off + wr->sg_list->length > 2 * sim.slot_bytes ||
            memcmp(expected + p*2*sim.slot_bytes + off,
                   (void*)wr->sg_list->addr, wr->sg_list->length)) return EIO;
        wr = wr->next;
    }
    uint32_t arrival = *(uint32_t*)wr->sg_list->addr;
    if (p == 7) arrival ^= corrupt;
    __atomic_store_n((uint32_t*)wr->wr.rdma.remote_addr, arrival, __ATOMIC_RELEASE);
    // No CQ in loopback. The production loop increments these after posting.
    sim.hca[0].outstanding[p] = sim.hca[0].total_outstanding = 0;
    return 0;
}

void *make_sim(uint8_t *region, size_t slot_bytes, uint8_t *packets) {
    uint64_t layout[7];
    if (roce_layout(8, slot_bytes, layout)) return NULL;
    expected = packets;
    sim.world = 8;
    sim.n_rail = 2;
    sim.region = region;
    sim.slot_bytes = slot_bytes;
    sim.flag_off = layout[1];
    sim.send_off = layout[2];
    sim.ctrl_off = layout[3];
    sim.hca[0].mr = &mr;
    sim.proxy_pin_cpu = -1;
    for (int p=1; p<8; ++p)
        sim.peer_addr[p] = (uintptr_t)region + p*2*sim.n_rail*ROCE_FLAG_STRIDE;
    return &sim;
}

// Caller has synchronized CUDA, barriered all ranks and joined the proxy.
// With every rank past the last exchange, no more old writes can arrive.
int seed_stopped(roce_ctx_t *c, uint32_t seq, uint32_t flip) {
    uint32_t *ctrl = (uint32_t*)(c->region + c->ctrl_off);
    if (atomic_load(&c->running) || !c->started || atomic_load(&c->failed) ||
        ctrl[2] || c->last_seq != ctrl[0]) return -1;
    corrupt = flip;
    c->last_seq = ctrl[0] = seq;
    ctrl[1] = ctrl[4] = ctrl[5] = 16;
    for (int p=0; p<c->world; ++p)
        for (int k=0; k<2; ++k)
            for (int h=0; h<c->n_rail; ++h) {
                uint32_t prior = seq - k;
                size_t i = (p*2 + (prior&1))*c->n_rail + h;
                *(uint32_t*)(c->region + c->flag_off + i*ROCE_FLAG_STRIDE) = prior ^ 16u;
            }
    return 0;
}
"""


def build_library(roce):
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "loopback.so"
        subprocess.run(
            [
                "cc",
                "-O2",
                "-shared",
                "-fPIC",
                "-Wl,-Bsymbolic",
                "-I",
                str(Path(roce.__file__).parent),
                "-x",
                "c",
                "-",
                "-libverbs",
                "-lpthread",
                "-o",
                str(so),
            ],
            input=TEST_C,
            text=True,
            check=True,
        )
        lib = ct.CDLL(str(so))
    ptr = ct.c_void_p
    lib.make_sim.argtypes = [ptr, ct.c_size_t, ptr]
    lib.make_sim.restype = ptr
    lib.seed_stopped.argtypes = [ptr, ct.c_uint32, ct.c_uint32]
    for name in ("roce_start", "roce_stop", "roce_failed", "roce_error"):
        getattr(lib, name).argtypes = [ptr]
    lib.roce_stop.restype = None
    lib.roce_error.restype = ct.c_char_p
    return lib


@contextmanager
def simulated(roce, lib):
    rt = roce.RoceOneshotAllReduce.__new__(roce.RoceOneshotAllReduce)
    rt._closed = True
    rt.device, rt.world_size, rt.rank, rt.rail_count = (
        torch.device("cuda", 0),
        WORLD,
        0,
        2,
    )
    rt._threads, rt._blocks = 512, 8
    rt._counter_classes = rt._blocks.bit_length()
    rt._lock, rt._split_owner = threading.Lock(), None
    rt._stream_event, rt._last_stream = torch.cuda.Event(), None
    rt.spin_limit = 20_000_000
    rt.max_size = rt.max_gather_bytes = rt._slot_bytes = 256 * 1024
    rt._layout = layout = roce.Layout(WORLD, rt._slot_bytes)
    rt._region = torch.zeros(layout.total_bytes, dtype=torch.uint8, pin_memory=True)
    base = rt._region.data_ptr()
    assert rt._device_pointer(base) == base
    for name in ("recv", "flag", "send", "ctrl"):
        setattr(rt, f"_{name}_base", base + getattr(layout, f"{name}_off"))
    rt._ctrl_np = rt._region[layout.ctrl_off :][:32].view(torch.int32).numpy()
    rt._counters = torch.zeros(
        2 + 2 * rt._counter_classes, dtype=torch.int32, device=rt.device
    )
    rt._epoch_address = rt._counters.data_ptr()
    rt._poison_address = rt._epoch_address + rt._counters.nbytes - 4
    rt.expected = torch.zeros(WORLD, 2, rt._slot_bytes, dtype=torch.uint8)
    ctx = lib.make_sim(base, rt._slot_bytes, rt.expected.data_ptr())
    assert ctx
    rt._proxy = SimpleNamespace(
        _ctx=ctx,
        failed=lambda: lib.roce_failed(ctx),
        error=lambda: lib.roce_error(ctx),
        stop=lambda: lib.roce_stop(ctx),
        start=lambda: start(lib, ctx),
    )
    prepared = SimpleNamespace(
        reduce_launchers={BF: roce.get_launcher(*rt._launcher_key(BF))},
        gather_launcher=roce._allgather_cute.get_launcher(*rt._gather_launcher_key()),
    )
    comm = SimpleNamespace(
        raw_runtime=rt,
        disabled=False,
        capture=rt.capture,
        all_reduce=lambda x, out: rt._run_prepared_all_reduce(
            x, prepared=prepared, out=out
        ),
        all_gather=lambda x, dim, out: rt._run_prepared_all_gather(
            x, dim=dim, prepared=prepared, out=out
        ),
    )
    rt._closed = False
    rt._proxy.start()
    try:
        yield comm, lambda: None
    finally:
        rt._proxy.stop()
        rt._closed = True


def start(lib, ctx):
    if lib.roce_start(ctx):
        raise RuntimeError(lib.roce_error(ctx))


@contextmanager
def distributed(args):
    from vllm.config import set_current_vllm_config
    from vllm.distributed import parallel_state as ps

    rank, world, addr, port = _resolve_dist_env(args)
    assert world == WORLD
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
    group = ps.get_tp_group()
    try:
        comm = group.device_communicator.roce_ar_comm
        assert comm is not None and not comm.disabled
        yield comm, lambda: dist.barrier(group=group.cpu_group)
    finally:
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()


def seed(rt, lib, barrier, seq, flip=0):
    torch.cuda.synchronize()
    rt.check_health()
    barrier()
    rt._proxy.stop()
    # Also wrap each power-of-two class's stage/tail counters independently.
    rt._counters[1:-1].fill_(-rt._blocks)
    rt._counters[0] = ct.c_int32(seq).value
    assert lib.seed_stopped(rt._proxy._ctx, seq, flip) == 0
    torch.cuda.synchronize()
    rt._proxy.start()
    barrier()


def check(got, want, label):
    raw = got.cpu().contiguous().view(torch.uint8)
    ref = want.contiguous().view(torch.uint8)
    if not torch.equal(raw, ref):
        raise AssertionError(f"{label}: {int((raw != ref).sum())} different bytes")


def refused(call):
    try:
        call()
    except RuntimeError as exc:
        if "reserved" in str(exc):
            return
        raise
    raise AssertionError("standalone collective accepted during split")


class Exchange:
    """A captured operation, its outbound and inbound packets, and its oracle."""

    def __init__(self, comm, op, kind, index):
        self.rt = rt = comm.raw_runtime
        self.op, self.comm, self.kind = op, comm, kind
        self.wide = kind in ("wr", "fp32", "legacy", "lowreg", "split-wr")
        self.width = HIDDEN if self.wide else 64
        dtype = torch.float32 if kind == "fp32" else BF
        # Exact integer sums, different for every owner, source, row and op.
        col = torch.arange(self.width).view(1, -1)
        values = col // (self.width // WORLD) + col % 3 + torch.arange(M).view(-1, 1)
        self.parts = [(values + r + index).to(dtype) for r in range(WORLD)]
        self.total = torch.stack(self.parts).float().sum(0).to(dtype)
        self.x = self.parts[rt.rank].cuda()
        self.pad = torch.zeros(M, dtype=torch.bool, device=rt.device)
        self.streams = torch.zeros((M, STREAMS * HIDDEN), dtype=BF, device=rt.device)
        self.logit = torch.zeros(STREAMS, dtype=torch.float32, device=rt.device)
        self.gamma = torch.ones(HIDDEN, dtype=BF, device=rt.device)
        self.params = dict(
            streams=self.streams,
            write_logit=self.logit,
            retention_logit=self.logit,
            max_forget=0.5,
            read_logit1=self.logit,
            gamma1=self.gamma,
            eps1=1e-5,
            flags=2,
        )
        self.wire = self.parts
        self.oracles = {}
        if self.wide:
            self.want = [self.total.to(BF).repeat(1, STREAMS)]
            self.outputs = [
                torch.empty_like(self.streams),
                torch.empty_like(self.gamma.expand(M, -1)),
            ]
        else:
            self.want = (
                [self.total]
                if kind in ("ar", "split-ar")
                else [torch.cat(self.parts, dim=1)]
            )
            if kind == "split-ag":
                self.gate, self.wqb = self.x.float(), self.x[:, :16].contiguous()
                self.want += [
                    self.want[0].float(),
                    torch.cat([p[:, :16] for p in self.parts], 1),
                ]
                self.wire = [
                    torch.cat(
                        [
                            p.view(torch.uint8),
                            p.float().view(torch.uint8),
                            p[:, :16].view(torch.uint8),
                        ],
                        dim=1,
                    )
                    for p in self.parts
                ]
            self.outputs = [torch.empty_like(x, device=rt.device) for x in self.want]

    def launch(self, ordinary=False):
        op, kind = self.op, self.kind
        if kind == "ar":
            self.comm.all_reduce(self.x, out=self.outputs[0])
        elif kind == "ag":
            self.comm.all_gather(self.x, dim=-1, out=self.outputs[0])
        elif kind == "split-ar":
            op.ar_bf16_start(self.x, is_padding=self.pad)
            if ordinary:
                # A rejected finish must leave the reservation intact.
                try:
                    op.ar_bf16_finish(self.outputs[0][:1])
                except ValueError:
                    pass
                else:
                    raise AssertionError("accepted wrong-size finish")
                refused(lambda: self.comm.all_reduce(self.x, out=self.outputs[0]))
                refused(lambda: self.comm.all_gather(self.x, dim=-1, out=None))
            op.ar_bf16_finish(self.outputs[0])
        elif kind == "split-ag":
            op.ag_packed3_start(self.x, self.gate, self.wqb, is_padding=self.pad)
            op.ag_packed3_finish(*self.outputs)
        elif kind == "split-wr" and not ordinary:
            op.wide_residual_start(self.x, is_padding=self.pad)
            op.wide_residual_finish(**self.params, outputs=(*self.outputs, None, None))
        else:
            os.environ["VLLM_ROCENANTE_WIDE_TWO_SHOT"] = str(
                int(not ordinary and kind in ("wr", "fp32"))
            )
            os.environ["VLLM_ROCENANTE_WIDE_LOW_REG"] = str(
                int(not ordinary and kind == "lowreg")
            )
            op.run_into(
                partial=self.x,
                extra_update=None,
                **self.params,
                read_logit2=None,
                gamma2=None,
                eps2=0.0,
                update_is_fp32=kind == "fp32",
                outputs=(*self.outputs, None, None, None, None, None),
                is_padding=self.pad,
            )

    def capture(self, stream):
        self.graph = torch.cuda.CUDAGraph()
        with self.comm.capture(stream), torch.cuda.graph(self.graph, stream=stream):
            self.launch()

    def prepare(self, epoch, live, ordinary=False):
        for t in self.outputs:
            t.view(torch.uint8).fill_(0xA5)
        self.pad[:live].zero_()
        self.pad[live:].fill_(True)
        # A hole before a live row must not shorten the packet.
        if 2 < live < M:
            self.pad[1] = True
        two = (
            not ordinary
            and self.kind in ("wr", "fp32")
            and self.x[:live].nbytes >= 4 * HIDDEN * 2
        )
        rt = self.rt
        if hasattr(rt, "expected"):
            recv = rt._region[: rt._layout.flag_off].view(WORLD, 2, rt._slot_bytes)
            recv.fill_(0x7F)
            rt.expected.fill_(0xCD)

            def put(p, slot, outgoing, incoming):
                for buf, packet in ((rt.expected, outgoing), (recv, incoming)):
                    data = packet.contiguous().view(torch.uint8).reshape(-1)
                    buf[p, slot, : data.numel()].copy_(data)

            slot = (epoch + 1) & 1
            for p in range(1, WORLD):
                if two:
                    w = HIDDEN // WORLD
                    own, peer = slice(0, w), slice(p * w, (p + 1) * w)
                    put(p, slot, self.parts[0][:live, peer], self.parts[p][:live, own])
                    put(p, slot ^ 1, self.total[:live, own], self.total[:live, peer])
                else:
                    put(p, slot, self.wire[0][:live], self.wire[p][:live])
        return (epoch + 1 + int(two)) & MASK

    def run(self, epoch, live, ordinary=False):
        target = self.prepare(epoch, live, ordinary)
        if ordinary:
            self.launch(ordinary=True)
        else:
            self.graph.replay()
        torch.cuda.synchronize()
        self.rt.check_health()
        label = f"rank={self.rt.rank} {self.kind} valid={live} seq={target}"
        assert int(self.rt._counters[0]) & MASK == target, label
        assert int(self.rt._ctrl_np[0]) & MASK == target, label
        assert (
            not int(self.rt._counters[-1]) and not self.op._sync_words.any().item()
        ), label
        if ordinary:
            expected = [x.clone() for x in self.want]
            for t in expected:
                t[live:].zero_()
            if self.wide:
                # Independent integer reference for all streams. For the RMS
                # output use the exact legacy one-shot CUDA reduction tree.
                expected.append(self.outputs[1].cpu())
                assert not expected[1][live:].view(torch.uint8).any().item()
            self.oracles[live] = expected
        for got, ref in zip(self.outputs, self.oracles[live], strict=True):
            check(got, ref, label)
        return target


def run(comm, barrier, lib, fault):
    rt = comm.raw_runtime
    op = RoceWideResidual(comm, HIDDEN, STREAMS)
    kinds = (
        "wr",
        "ar",
        "split-wr",
        "fp32",
        "ag",
        "split-ar",
        "split-ag",
        "lowreg",
        "legacy",
    )
    cases = {k: Exchange(comm, op, k, i) for i, k in enumerate(kinds)}
    # Two of the same captured graphs change phase count with the mask alone.
    schedule = [
        ("wr", 5),
        ("ar", 6),
        ("split-wr", 4),
        ("fp32", 1),
        ("ag", 6),
        ("split-ar", 3),
        ("wr", 2),
        ("split-ag", 5),
        ("fp32", 6),
        ("lowreg", 3),
        ("legacy", 5),
    ]
    torch.cuda.synchronize()
    barrier()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        epoch = int(rt._counters[0]) & MASK
        for kind, live in schedule:
            epoch = cases[kind].run(epoch, live, ordinary=True)
        for case in cases.values():
            case.capture(stream)
        barrier()
        # 13 wire operations per pass. Put each one, including both phases,
        # at sequence zero in turn. 13 x 3 x 11 = 429 checked replays.
        for i in range(13):
            epoch = (-14 - i) & MASK
            seed(rt, lib, barrier, epoch)
            for kind, live in schedule * 3:
                epoch = cases[kind].run(epoch, live)
            assert epoch == 25 - i
        barrier()
        print(
            f"rank={rt.rank} PASS 429 mixed replays, 13 wraps, 0 differing bytes",
            flush=True,
        )
        if fault:
            # Rank 7 sends fewer rows (both scatter, or straddling the
            # crossover). In simulation corrupt only its inline arrival.
            case = cases["wr"]
            local = 5 if fault == "rows" else 4
            other = local - 1
            live = other if rt.rank == 7 else local
            stripe = HIDDEN * 2 // WORLD
            flip = (local * stripe | 4) ^ (
                (other * stripe | 4) if other >= 4 else other * HIDDEN * 2
            )
            rt.spin_limit = 2_000_000
            case.capture(stream)
            seed(rt, lib, barrier, MASK, flip if fault != "timeout" else 0)
            if fault == "timeout":
                rt._proxy.stop()
            case.prepare(MASK, live)
            barrier()
            case.graph.replay()
            torch.cuda.synchronize()
            assert (
                int(rt._counters[-1])
                and int(rt._ctrl_np[2])
                and int(rt._ctrl_np[7]) == 0
            )
            try:
                rt.check_health()
            except RuntimeError as exc:
                assert "sequence 0 " in str(exc), str(exc)
                print(f"rank={rt.rank} PASS {fault}: {exc}", flush=True)
            else:
                raise AssertionError("failed graph looked healthy")
            barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate-1gpu", action="store_true")
    parser.add_argument("--fault", choices=("rows", "phase", "timeout"))
    parser.add_argument("--world-size", type=int, default=WORLD)
    parser.add_argument("--master-addr", default="")
    parser.add_argument("--master-port", type=int, default=29637)
    parser.add_argument("--fabric-if", default="enp1s0f1np1")
    parser.add_argument("--base-octet", type=int, default=1)
    args = parser.parse_args()
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    for name in (
        "ALLREDUCE",
        "ALLGATHER",
        "REQUIRE",
        "FUSED_WIDE_RESIDUAL",
        "WIDE_TWO_SHOT",
        "WIDE_VALID_ROWS",
    ):
        os.environ["VLLM_ROCENANTE_" + name] = "1"
    os.environ["VLLM_ROCENANTE_WIDE_TWO_SHOT_MIN_BYTES"] = str(4 * HIDDEN * 2)
    os.environ["VLLM_ROCENANTE_WIDE_BLOCK0_POLL"] = "0"
    from b12x.comm.roce import roce_oneshot as roce

    lib = build_library(roce)
    context = simulated(roce, lib) if args.simulate_1gpu else distributed(args)
    with context as (comm, barrier):
        run(comm, barrier, lib, args.fault)


if __name__ == "__main__":
    main()
