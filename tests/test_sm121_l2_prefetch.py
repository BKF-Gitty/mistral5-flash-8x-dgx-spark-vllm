#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One GB10, no model or network. Run inside the image with the overlay installed.

python3 /tests/test_sm121_l2_prefetch.py --m 6 --wait-us 40 --samples 51
MB is decimal. Projection uses the auto checkpoint audit and A1 schedule:
36 MoE->GDP, 3 dense->GDP, 12 GDP->DSA, 4 GDP->dense. No split waits.
Synthetic Gaussian BF16 data exercise the real packing and decode kernels.
"""

from __future__ import annotations

import argparse
import ctypes
import random
import statistics as stats
import subprocess
import tempfile
from pathlib import Path

import torch

from vllm.models.mistral.mistral_large5.nvidia import sm121_l2_prefetch as pf
from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_gemv import (
    sm121_bf16_gemv_with_mode,
)
from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_packed_gemv import (
    pack_bf16_weight,
    sm121_bf16_packed_gemv,
)

SIZES = (0, 1, 2, 4, 6, 8, 12, 16, 20)
CASES = (
    ("gdp", 3840, "exp4", 39),
    ("gdp", 3840, "exp3", 0),
    ("gdp", 3840, "plain", 0),
    ("dsa", 1536, "exp4", 12),
    ("dense", 2816, "exp3", 4),
)

# Mapped host memory. GPU rings the doorbell, CPU waits the requested interval
# *from that point* and acknowledges it. No Python sleeps or fixed GPU delay.
# The CPU runs answer() while the graph is flushing L2 on its way to poll().
POLL = r"""
#include <cuda_runtime.h>
#include <chrono>
#include <stdint.h>

__device__ __forceinline__ uint64_t now_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__global__ void poll(unsigned* flags, const int4* hot, int4* out, int vectors) {
    if (threadIdx.x == 0) {
        unsigned ready;
        if (blockIdx.x == 0)
            asm volatile("st.release.sys.global.u32 [%0], 1;" :: "l"(flags) : "memory");
        const uint64_t start = now_ns();
        do {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                         : "=r"(ready) : "l"(flags + 32) : "memory");
            if (now_ns() - start > 500000000ull) {
                asm volatile("st.release.sys.global.u32 [%0], 1;"
                             :: "l"(flags + 64 + blockIdx.x) : "memory");
                break;
            }
        } while (!ready);
    }
    __syncthreads();
    // Read a warm residual-sized working set after the wait, including any
    // eviction penalty in poll time. No RDMA, reduction or RMS math here.
    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < vectors; i += gridDim.x * blockDim.x)
        out[i] = hot[i];
}

extern "C" int map_flags(void* p, void** device) {
    return int(cudaHostGetDevicePointer(device, p, 0));
}
extern "C" int launch_poll(unsigned* flags, const int4* hot, int4* out,
                            int vectors, cudaStream_t s) {
    poll<<<8, 256, 0, s>>>(flags, hot, out, vectors);
    return int(cudaGetLastError());
}
extern "C" int answer(unsigned* flags, int delay_us) {
    using namespace std::chrono;
    auto limit = steady_clock::now() + seconds(2);
    while (!__atomic_load_n(flags, __ATOMIC_ACQUIRE)) {
        if (steady_clock::now() > limit) return 1;
    }
    auto until = steady_clock::now() + microseconds(delay_us);
    while (steady_clock::now() < until) {}
    __atomic_store_n(flags + 32, 1u, __ATOMIC_RELEASE);
    return 0;
}
"""


class Proxy:
    def __init__(self, m, delay):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "poll.cu"
            src.write_text(POLL)
            so = src.with_suffix(".so")
            subprocess.run(
                [
                    "nvcc",
                    "-std=c++17",
                    "-O3",
                    "-arch=sm_121a",
                    "-Xcompiler",
                    "-fPIC",
                    "-shared",
                    str(src),
                    "-o",
                    str(so),
                ],
                check=True,
            )
            self.lib = ctypes.CDLL(str(so))
        ptr = ctypes.c_void_p
        self.lib.map_flags.argtypes = [ptr, ctypes.POINTER(ptr)]
        self.lib.launch_poll.argtypes = [ptr, ptr, ptr, ctypes.c_int, ptr]
        self.lib.answer.argtypes = [ptr, ctypes.c_int]
        self.flags = torch.zeros(96, dtype=torch.int32, pin_memory=True)
        self.dev = ptr()
        if self.lib.map_flags(self.flags.data_ptr(), ctypes.byref(self.dev)):
            raise RuntimeError("Unable to map the pinned CPU doorbell")
        self.delay = delay
        self.hot = torch.randn(m, 3, 5632, device="cuda")
        self.out = torch.empty_like(self.hot)

    def launch(self, stream):
        rc = self.lib.launch_poll(
            self.dev,
            self.hot.data_ptr(),
            self.out.data_ptr(),
            self.hot.numel() // 4,
            stream.cuda_stream,
        )
        if rc:
            raise RuntimeError(f"poll launch failed ({rc})")

    def answer(self):
        if self.lib.answer(self.flags.data_ptr(), self.delay):
            raise RuntimeError("Host timed out waiting for GPU doorbell")


def bitcheck(got, expected, label):
    if not torch.equal(got.view(torch.int16), expected.view(torch.int16)):
        raise AssertionError(f"nonzero bit difference in {label}")


def capture(main, side, flush, proxy, gemv, prefetch, size):
    graph = torch.cuda.CUDAGraph()
    # External record nodes provide actual in-graph timestamps on every replay.
    start, ack, before, end = [
        torch.cuda.Event(enable_timing=True, external=True) for _ in range(4)
    ]
    with torch.cuda.graph(graph, stream=main):
        flush.add_(1)  # read/modify/write 3x hardware L2 before every sample
        if proxy:
            proxy.hot.add_(1)
        start.record()
        if proxy:
            if size:
                side.wait_stream(main)
            proxy.launch(main)
            ack.record()
            if size:
                touched = prefetch(size, side)
                main.wait_stream(side)
            else:
                touched = 0
        else:
            touched = prefetch(size, main)
        before.record()
        out = gemv()
        end.record()

    def sample(ref, check):
        if proxy:
            proxy.flags.zero_()
        graph.replay()
        if proxy:
            proxy.answer()
        torch.cuda.current_stream().synchronize()
        if proxy and any(proxy.flags[64:72].tolist()):
            raise RuntimeError("GPU timed out waiting for host acknowledgement")
        if check:
            bitcheck(out, ref, f"{size} MB, polling={bool(proxy)}")
            if proxy:
                bitcheck(proxy.out, proxy.hot, "hot residual")
        # microseconds: standalone prefetch or overlapped critical section,
        # GEMV alone, poll alone, graph segment including the join and GEMV.
        return (
            start.elapsed_time(before) * 1000,
            before.elapsed_time(end) * 1000,
            start.elapsed_time(ack) * 1000 if proxy else 0,
            start.elapsed_time(end) * 1000,
        )

    return sample, touched


def bench_case(case, args, flush, proxy):
    role, n, mode, count = case
    x = torch.randn(args.m, 5632, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn(n, 5632, device="cuda") * 0.02).bfloat16()
    packed = None if mode == "plain" else pack_bf16_weight(w, mode=mode)

    def gemv():
        if packed is None:
            return sm121_bf16_gemv_with_mode(x, w, False, 1)
        return sm121_bf16_packed_gemv(x, packed)

    def prefetch(size, stream):
        return pf.launch_prefix(w, packed, size * pf.MB, stream, args.blocks)

    print(f"\n{role} {n}x5632 {mode} ({count} calls projected)", flush=True)
    main, side = torch.cuda.Stream(), torch.cuda.Stream()
    # Materialize libraries, kernels and tensor data before graph capture.
    ref = gemv()
    prefetch(1, torch.cuda.current_stream())
    torch.cuda.synchronize()
    graphs, samples, actual = {}, {}, {}
    for size in SIZES:
        for poll in (False, True):
            key = size, poll
            graphs[key], actual[size] = capture(
                main, side, flush, proxy if poll else None, gemv, prefetch, size
            )
            samples[key] = []
    order = list(graphs)
    rng = random.Random(387)
    for iteration in range(-4, args.samples):
        rng.shuffle(order)
        for key in order:
            values = graphs[key](ref, iteration in (-4, args.samples - 1))
            if iteration >= 0:
                samples[key].append(values)

    print(
        " X MB actual   PF_us GEMV_us  poll_us  dPoll  join_us GEMV_after  total_us    net_us [p10,p90]"
    )
    gains = {}
    for size in SIZES:
        pf_us, alone, _, _ = map(stats.median, zip(*samples[size, False]))
        joined, after, wait, total = map(stats.median, zip(*samples[size, True]))
        pairs = list(zip(samples[0, True], samples[size, True], strict=True))
        dw = stats.median(a[2] - b[2] for b, a in pairs)
        net = [b[3] - a[3] for b, a in pairs]
        gains[size] = net
        deciles = stats.quantiles(net, n=10, method="inclusive")
        print(
            f"{size:4d} {actual[size] / pf.MB:6.3f} {pf_us:7.2f} {alone:7.2f}"
            f" {wait:8.2f} {dw:+6.2f} {joined:8.2f} {after:10.2f} {total:9.2f}"
            f" {stats.median(net):+8.2f} [{deciles[0]:+.2f},{deciles[8]:+.2f}]"
        )
    return gains


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, choices=range(1, 9), default=6)
    parser.add_argument("--wait-us", type=int, default=40)
    parser.add_argument("--samples", type=int, default=51)
    parser.add_argument("--blocks", type=int, default=pf.BLOCKS)
    args = parser.parse_args()
    if args.samples < 3 or not 1 <= args.blocks <= 48 or not 0 <= args.wait_us <= 10000:
        parser.error("need samples>=3, blocks=1..48 and wait-us=0..10000")
    torch.manual_seed(183)
    cache = pf.l2_bytes(torch.cuda.current_device())
    print(
        f"{torch.cuda.get_device_name()} L2={cache} bytes ({cache / 2**20:.2f} MiB)"
        f" 24 MiB={'yes' if cache == 24 * 2**20 else 'no'} M={args.m}"
        f" wait={args.wait_us} us CTAs={args.blocks} paired samples={args.samples}",
        flush=True,
    )
    print(
        "Median us. GEMV_after excludes wait. Join includes poll. Net = total(0) - total(X)."
    )
    flush = torch.randint(0, 2**30, (3 * cache // 4,), device="cuda", dtype=torch.int32)
    proxy = Proxy(args.m, args.wait_us)
    projection = dict.fromkeys(SIZES, 0.0)
    for case in CASES:
        gains = bench_case(case, args, flush, proxy)
        for size, values in gains.items():
            projection[size] += case[-1] * stats.median(values)
    best = max(projection, key=projection.get)
    deploy = max((x for x in SIZES if x * pf.MB <= cache // 2), key=projection.get)
    calls = sum(c[-1] for c in CASES)
    print(
        f"VERDICT best_X={best}MB saved={projection[best] / calls:.2f}us/call "
        f"projected={projection[best] / 1000:.3f}ms/round ({calls} waits, auto+A1 proxy) "
        f"within_half_L2={deploy}MB/{projection[deploy] / 1000:.3f}ms bit_diffs=0"
    )


if __name__ == "__main__":
    main()
