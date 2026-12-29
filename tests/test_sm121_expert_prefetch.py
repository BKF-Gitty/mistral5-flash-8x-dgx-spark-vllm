#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Cold single-GB10 test of routed L2 hints. No checkpoint, TP or network.

Run with the overlay installed and the tests directory mounted.
    python3 /tests/test_sm121_expert_prefetch.py --m 6
    python3 /tests/test_sm121_expert_prefetch.py --m 6 --dsa
    python3 /tests/test_sm121_expert_prefetch.py --m 6 --live 3
    python3 /tests/test_sm121_expert_prefetch.py --m 5 --zero-skip
    # Once the SM121 MXFP4 W1 implementation is in the same overlay:
    python3 /tests/test_sm121_expert_prefetch.py --m 6 --expert-gemv --zero-skip

Default: actual router -> align + fused W1 -> W2 + reduction. Hints start
after routing, in parallel with align/W1. No invented free exchange wait.
With --dsa, issue a duplicate top-k and W1 hints after the gate gather.
Overlap them with real indexer and output GEMVs surrounding a host-flag
stand-in for the rest of short-context attention. This models contention
with the projections only. A1 already hides the mixer WR behind the experts.
--lead-us alone gives the optimistic pure-wait bound, without the projections.

Uses the real HummingIndexedExperts.apply, including the optional Z1 path.
MB are decimal. Projections count 36 target MoEs, 12 for DSA-only. Draft
steps have different M and expert locality and are excluded.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import statistics as stats
from contextlib import ExitStack
from unittest.mock import patch

import torch

import test_mxfp4_w2_zero_skip as moe
from test_sm121_l2_prefetch import Proxy, bitcheck

from vllm.models.mistral.mistral_large5.nvidia import sm121_l2_prefetch as pf
from vllm.models.mistral.mistral_large5.nvidia.moe import sigmoid_bias_topk
from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_gemv import (
    sm121_bf16_gemv_with_mode,
)
from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_packed_gemv import (
    pack_bf16_weight,
    sm121_bf16_packed_gemv,
)

SIZES = (1, 2, 4, 6, 8, 12)
OFF = (0, 0)


def routes(m, unique, seed, device):
    # A shuffled pool with controlled reuse. Avoid accidentally benchmarking
    # one contiguous interval of experts, or repeated experts in one token.
    rng = random.Random(seed)
    pool = rng.sample(range(moe.E), unique)
    ids = []
    for row in range(m):
        first = row * (unique - moe.TOPK) // max(1, m - 1)
        pick = pool[first : first + moe.TOPK]
        rng.shuffle(pick)
        ids.append(pick)
    logits = torch.full((m, moe.E), -5.0)
    logits.scatter_(
        1,
        torch.tensor(ids, dtype=torch.long),
        torch.linspace(2, 1, moe.TOPK).expand(m, -1),
    )
    return logits.to(device)


class Trial:
    def __init__(self, args, layer, experts, flush, device):
        self.args, self.layer, self.experts = args, layer, experts
        self.main, self.side = torch.cuda.Stream(), torch.cuda.Stream()
        self.proxy = Proxy(args.m, args.lead_us) if args.lead_us else None
        if args.dsa:
            # xe-r9: AG finish -> W1 median 91 us, including ~12 us for
            # wk_weights_proj and ~44 us for o_proj. Charge both to the trial.
            self.normed = torch.randn(args.m, 5632, device=device, dtype=torch.bfloat16)
            self.wk = torch.randn(136, 5632, device=device, dtype=torch.bfloat16)
            self.attn = torch.randn(args.m, 1024, device=device, dtype=torch.bfloat16)
            self.wo = pack_bf16_weight(
                (torch.randn(5632, 1024, device=device) * 0.02).bfloat16(), mode="exp4"
            )
            self.ref_k = sm121_bf16_gemv_with_mode(self.normed, self.wk, False, 1)
            self.ref_o = sm121_bf16_packed_gemv(self.attn, self.wo)
        self.flush = flush
        self.x = torch.randn(args.m, moe.HIDDEN, device=device, dtype=torch.bfloat16)
        self.bias = torch.zeros(moe.E, device=device)
        self.pad = torch.arange(args.m, device=device) >= args.live
        self.logits = torch.empty(args.m, moe.E, device=device)
        self.w1 = layer.w13_weight
        if not experts._fuse_clamped_relu2_epilogue:
            raise RuntimeError("expected fused W1 + clamped ReLU2")
        if bool(experts._use_w2_zero_skip) != args.zero_skip:
            raise RuntimeError("unexpected W2 backend, check the overlay")
        if bool(getattr(experts, "_use_sm121_mxfp4_w1", False)) != args.expert_gemv:
            raise RuntimeError(
                "requested W1 implementation unavailable in this overlay"
            )
        # Z1 reads a separate column copy, never the packed Humming W2.
        # The dense prefix is speculative: W1 has not produced its zero mask.
        self.w2 = experts.quant_config.w2_col if args.zero_skip else layer.w2_weight
        self.scales = experts.quant_config.w2_scale_col if args.zero_skip else None
        self.inputs = []
        for i in range(8):
            logits = torch.zeros_like(self.logits)
            logits[: args.live].copy_(routes(args.live, args.unique, 1729 + i, device))
            self.logits.copy_(logits)
            weights, ids = self.route()
            if ids[: args.live].unique().numel() != args.unique:
                raise AssertionError("unexpected number of routed experts")
            reference = moe._run_full_apply(layer, experts, self.x, ids, weights)
            if not torch.isfinite(reference[: args.live]).all():
                raise AssertionError("non-finite reference output")
            self.inputs.append((logits, reference))
        self.side.wait_stream(torch.cuda.current_stream())
        for weight in (self.w1, self.w2):
            self.hint(ids, weight, 1)
        torch.cuda.synchronize()

    def route(self):
        return sigmoid_bias_topk(
            self.logits, self.bias, moe.TOPK, 1.0, "logit", self.pad
        )

    def hint(self, ids, weight, mb):
        cap = 0
        if weight is self.w1:
            if self.args.expert_gemv:
                cap = 8
        elif self.args.zero_skip:
            cap = 4
        pf.launch_experts(
            ids, weight, mb * pf.MB, self.side, self.args.blocks, slot_capacity=cap
        )

    def capture(self, key, detailed=True):
        w1, w2 = key
        main, side, proxy = self.main, self.side, self.proxy
        g = torch.cuda.CUDAGraph()
        start, ready, w1_done, joined, end = [
            torch.cuda.Event(enable_timing=True, external=True) for _ in range(5)
        ]
        forward = self.experts.humming_forward
        calls = []

        def after_w1():
            if detailed:
                w1_done.record()
            if w1 or w2:
                main.wait_stream(side)
            if detailed:
                joined.record()

        def observe(name, *args, **kwargs):
            # Capture-time instrumentation only. Preserve the real alignment,
            # tuning, scratch reuse, optional Z1 dispatch and route reduction.
            calls.append(name)
            out = forward(name, *args, **kwargs)
            if name == "w13":
                after_w1()
            return out

        with ExitStack() as hooks:
            hooks.enter_context(
                patch.object(self.experts, "humming_forward", new=observe)
            )
            if self.args.expert_gemv:
                op = torch.ops.vllm.ml5_sm121_mxfp4_w1_gemv

                def observe_gemv(*args, **kwargs):
                    calls.append("gemv")
                    result = op(*args, **kwargs)
                    after_w1()
                    return result

                hooks.enter_context(
                    patch.object(
                        torch.ops.vllm, "ml5_sm121_mxfp4_w1_gemv", new=observe_gemv
                    )
                )
            with torch.cuda.graph(g, stream=main):
                self.flush.add_(1)
                if proxy:
                    proxy.hot.add_(1)
                start.record()
                if proxy:
                    if w1:
                        side.wait_stream(main)
                    if self.args.dsa:
                        k = sm121_bf16_gemv_with_mode(self.normed, self.wk, False, 1)
                    proxy.launch(main)
                    if self.args.dsa:
                        o = sm121_bf16_packed_gemv(self.attn, self.wo)
                    if detailed:
                        ready.record()
                    if w1:
                        with torch.cuda.stream(side):
                            _, early_ids = self.route()
                            self.hint(early_ids, self.w1, w1)
                weights, ids = self.route()
                if w2 or (w1 and not proxy):
                    side.wait_stream(main)
                    if w1 and not proxy:
                        self.hint(ids, self.w1, w1)
                    if w2 == "scale":
                        self.hint(ids, self.scales, 4)
                    elif w2:
                        self.hint(ids, self.w2, w2)
                out = moe._run_full_apply(
                    self.layer, self.experts, self.x, ids, weights
                )
                end.record()
        expected = ["gemv" if self.args.expert_gemv else "w13"]
        if not self.args.zero_skip:
            expected.append("w2")
        if calls != expected:
            raise RuntimeError(
                f"unexpected expert schedule {calls}, expected {expected}"
            )

        def replay(index, padded=False):
            logits, ref = self.inputs[index]
            self.logits.copy_(logits)
            if padded:
                # Exercise a hole and a live final row, not just a dead suffix.
                self.pad[0] = True
            if proxy:
                proxy.flags.zero_()
            g.replay()
            if proxy:
                proxy.answer()
            end.synchronize()
            if proxy:
                if proxy.flags[64:].any():
                    raise RuntimeError("poll timed out")
                bitcheck(proxy.out, proxy.hot, "residual")
                if self.args.dsa:
                    bitcheck(k, self.ref_k, "indexer")
                    bitcheck(o, self.ref_o, "o_proj")
            if padded:
                # Don't inspect uninitialized outputs for rows with all IDs -1.
                w, r = self.route()
                ref = moe._run_full_apply(self.layer, self.experts, self.x, r, w)
                bitcheck(out[~self.pad], ref[~self.pad], "padded expert output")
                self.pad[0] = False
            else:
                live = self.args.live
                bitcheck(out[:live], ref[:live], f"routes {index}, budgets {key}")
            total = start.elapsed_time(end) * 1000
            if not detailed:
                return (total,)
            before = ready if proxy else start
            return (
                total,
                start.elapsed_time(ready) * 1000 if proxy else 0.0,
                before.elapsed_time(w1_done) * 1000,
                w1_done.elapsed_time(joined) * 1000,
                joined.elapsed_time(end) * 1000,
            )

        return replay

    def measure(self, keys, detailed, seed):
        # Reuse graph input buffers only after the previous end event. Every
        # variant in one randomized sweep gets exactly the same route set.
        graphs = {key: self.capture(key, detailed) for key in keys}
        data = {key: [] for key in keys}
        order = list(keys)
        rng = random.Random(seed)
        for i in range(-4, self.args.samples):
            rng.shuffle(order)
            for key in order:
                result = graphs[key](
                    i % len(self.inputs), padded=(i == -4 and self.args.live > 1)
                )
                if i >= 0:
                    data[key].append(result)
        return data


def gains(data, key):
    return [b[0] - x[0] for b, x in zip(data[OFF], data[key], strict=True)]


def summary(values):
    q = stats.quantiles(values, n=10, method="inclusive")
    return f"{stats.median(values):+7.2f} [{q[0]:+.2f},{q[-1]:+.2f}]"


def run(trial):
    keys = [OFF] + [(x, 0) for x in SIZES] + [(0, x) for x in SIZES]
    # Sequential W1 then W2 hints on one stream, capped at 12 MB combined.
    keys += [(x, x) for x in SIZES if x <= 6]
    if trial.scales is not None:
        # Unlike columns, essentially all 32-column scale groups are used.
        # Even 80 different routes fit inside the 4 MB cap.
        keys.append((0, "scale"))
    data = trial.measure(keys, detailed=True, seed=817)
    print(
        " W1_MB W2_MB   lead   route+align+W1    join  W2+sum   total    net [p10,p90] us"
    )
    for key in keys:
        total, poll, front, join, back = map(stats.median, zip(*data[key]))
        print(
            f"{key[0]:6d} {key[1]!s:>5} {poll:7.2f} {front:16.2f} {join:7.2f}"
            f" {back:7.2f} {total:7.2f} {summary(gains(data, key))}",
            flush=True,
        )
    # Pick the best challenger even if it lost. Confirm with fresh randomized
    # pairs and NO internal timing nodes before reporting a potential win.
    best = max(keys[1:], key=lambda k: stats.median(gains(data, k)))
    check = trial.measure([OFF, best], detailed=False, seed=144)
    delta = gains(check, best)
    net = stats.median(delta)
    # One-sided paired sign test on the confirmation run. Count timing
    # ties against prefetch so a sub-resolution gain cannot get promoted.
    n = len(delta)
    wins = sum(d > 0 for d in delta)
    p = sum(math.comb(n, k) for k in range(wins, n + 1)) / (1 << n)
    layers = 12 if trial.proxy else 36
    print(
        f"VERDICT {'early DSA proxy' if trial.proxy else 'adjacent'}"
        f" W1_MB={best[0]} W2_MB={best[1]} vs off, saved {summary(delta)} us/pair,"
        f" {layers}x={net * layers / 1000:+.3f} ms/round,"
        f" wins={wins}/{n}, {'candidate' if p < 0.05 else 'keep off'}, 0 differing live bits",
        flush=True,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, choices=range(1, 9), default=6)
    parser.add_argument(
        "--live", type=int, help="non-padding rows, e.g. 3 for k=2, default M"
    )
    parser.add_argument("--unique", type=int)
    parser.add_argument("--samples", type=int, default=51)
    parser.add_argument("--blocks", type=int, default=pf.BLOCKS)
    parser.add_argument(
        "--lead-us",
        type=int,
        help="host flag wait, default 28 with --dsa and 0 otherwise",
    )
    parser.add_argument(
        "--dsa",
        action="store_true",
        help="include the real short-context DSA projections",
    )
    parser.add_argument("--zero-skip", action="store_true")
    parser.add_argument(
        "--expert-gemv",
        action="store_true",
        help="use the SM121 MXFP4 W1 kernel if installed",
    )
    args = parser.parse_args()
    if args.lead_us is None:
        args.lead_us = 28 if args.dsa else 0
    if args.dsa and not args.lead_us:
        parser.error("--dsa requires a positive --lead-us")
    if args.live is None:
        args.live = args.m
    if not 1 <= args.live <= args.m:
        parser.error("live must be between 1 and M")
    if args.unique is None:
        args.unique = (10, 15, 19, 22, 25, 27, 30, 32)[args.live - 1]
    if not moe.TOPK <= args.unique <= args.live * moe.TOPK:
        parser.error("unique must be between 10 and live * 10")
    if args.samples < 3 or not 1 <= args.blocks <= 48 or not 0 <= args.lead_us <= 10000:
        parser.error("need samples>=3, blocks=1..48 and lead-us=0..10000")
    torch.manual_seed(817)
    os.environ["VLLM_MISTRAL5_SM121_MXFP4_EXPERT_GEMV"] = (
        "1" if args.expert_gemv else "0"
    )
    os.environ["VLLM_MISTRAL5_MOE_W2_ZERO_SKIP_GROUP"] = "1"
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    cache = pf.l2_bytes(0)
    print(
        f"{torch.cuda.get_device_name()} L2={cache} B, M={args.m} live={args.live} U={args.unique},"
        f" plane={moe.HIDDEN * moe.INTER_TP8 // 2} B/expert,"
        f" W1={'expert GEMV' if args.expert_gemv else 'Humming'},"
        f" W2={'Z1' if args.zero_skip else 'Humming'}, CTAs={args.blocks},"
        f" DSA projections={args.dsa}, proxy wait={args.lead_us} us, {args.samples} paired samples",
        flush=True,
    )
    flush = torch.randint(0, 2**30, (3 * cache // 4,), device=device, dtype=torch.int32)
    cfg, fwd = moe._make_vllm_context()
    with cfg, fwd:
        weights = moe._make_raw_weights(moe.E, moe.HIDDEN, moe.INTER_TP8, 42, device)
        layer, experts = moe._build_humming_experts(
            *weights, zero_skip=args.zero_skip, device=device
        )
        del weights
        run(Trial(args, layer, experts, flush, device))


if __name__ == "__main__":
    main()
