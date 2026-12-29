#!/usr/bin/env python3
"""Single-GB10 in-image test of VLLM_MISTRAL5_DRAFT_LEAF and VLLM_MISTRAL5_DRAFT_CALIBRATION.

The real compiled kernels, inside CUDA graphs as in the server. The gate is bit equality:
a round whose leaf hits must leave the same bits behind as a plain round whose chain
contained that token. Every case has two or more requests, whose leaves differ.

- drafting: tokens and confidences of the leaf path over 8 simulated TP shards equal
  `get_top_tokens_and_confidence`; the second choice equals the unsharded top 2;
- leaf choice and calibration inside a graph with a conditional IF node;
- verification: the stock rule without a leaf, a Python reference with one;
- GDP convolution, recurrence, move and the next round, at the model's own size;
- indexer top-k with the kernel the server uses, next to how far that kernel repeats itself,
  for whole contexts and for contexts split over 8 simulated ranks (key split);
- `DraftLeaf` bookkeeping: which rounds may carry leaves, arm, verify, commit, give up.
"""
from __future__ import annotations

import functools
import math
import os
import random
from types import SimpleNamespace

import numpy as np
import torch

import vllm.distributed as dist_mod
import vllm.model_executor.layers.logits_processor as lp_mod
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (
    dcp_topk_id_bits,
    dcp_topk_score_bits,
    pack_dcp_topk_candidates_cutedsl,
    stable_topk_from_gathered_candidates_cutedsl,
)
from vllm.model_executor.layers.indexer_topk import get_indexer_topk
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.model_executor.layers.sparse_attn_indexer import check_key_split_saturation
from vllm.models.mistral.mistral_large5.nvidia import short_indexer, target_greedy_argmax
from vllm.models.mistral.mistral_large5.nvidia.sm121_glue_fusion import sm121_gdp_fused_decode
from vllm.models.mistral.mistral_large5.nvidia.target_greedy_argmax import (
    greedy_rejection_sample_from_argmax,
)
from vllm.v1.worker.gpu.spec_decode import draft_calibration as calibration
from vllm.v1.worker.gpu.spec_decode import draft_leaf as leaf
from vllm.v1.worker.workspace import init_workspace_manager

DEVICE = torch.device("cuda")
TP, K = 8, 5
ROWS = K + 1
PAIRS = [(k, i) for k in range(1, K) for i in range(k)]  # chain length, parent row


def ints(*values, dtype=torch.int32):
    return torch.tensor(values, dtype=dtype, device=DEVICE)


IDLE = [-1, -1, 0, 0]


@functools.cache
def workspace():
    init_workspace_manager(DEVICE)


def set_ctl(state, *windows):
    """The leaves of a round: (row, parent, hit, target row) per request."""
    state.ctl.copy_(ints(*windows, *[IDLE] * (4 - len(windows))))


def capture(fn):
    """`fn` as a CUDA graph; run once before to compile its kernels."""
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=torch.cuda.graph_pool_handle()):
        graph.result = fn()
    return graph


def same(a, b):
    """Equal bits, so that -0.0, 0.0 and NaN count as different or equal by their bits."""
    kind = {2: torch.int16, 4: torch.int32}[a.element_size()]
    return torch.equal(a.contiguous().view(kind), b.contiguous().view(kind))


# ---- drafting ----------------------------------------------------------------


def _draft_model(shard, start, frspec_ids):
    lp = SimpleNamespace(
        scale=1.0, soft_cap=None, org_vocab_size=1 << 30, _use_fused_draft_top_conf=True,
        _apply_head=lambda head, hidden, bias: shard,
    )
    lp.get_top_tokens_and_confidence = LogitsProcessor.get_top_tokens_and_confidence.__get__(lp)
    head = SimpleNamespace(
        tp_size=TP, _frspec_token_ids=frspec_ids,
        shard_indices=SimpleNamespace(num_org_vocab_padding=0, org_vocab_start_index=start),
    )
    return SimpleNamespace(logits_processor=lp, lm_head=head)


def test_draft_tokens_and_second_choice():
    torch.manual_seed(1)
    vocab = 131072
    subset = torch.sort(torch.randperm(vocab, device=DEVICE)[:98304]).values
    patched = [(m, m.tensor_model_parallel_all_gather) for m in (dist_mod, lp_mod)]
    hidden = torch.zeros(1, 8, device=DEVICE)
    step = ints(3, dtype=torch.int64).squeeze()
    try:
        for dtype in (torch.bfloat16, torch.float32):
            for ids in (torch.arange(vocab, device=DEVICE), subset):
                n = ids.numel() // TP
                logits = (torch.randn(1, ids.numel(), device=DEVICE) * 2).to(dtype)
                # Winner and second choice in one shard, then in two.
                for spots in ((5, 900), (5, 3 * n + 7), (7 * n + 1, 2)):
                    row = logits.clone()
                    row[0, spots[0]], row[0, spots[1]] = 20, 19
                    probs = torch.softmax(row.double(), dim=-1)[0]
                    models = [
                        _draft_model(
                            row[:, r * n : (r + 1) * n].clone(), r * n,
                            ids[r * n : (r + 1) * n].clone() if ids is subset else None,
                        )
                        for r in range(TP)
                    ]
                    state = leaf.DraftLeaf(2, K, DEVICE)
                    runs = (
                        lambda m: m.logits_processor.get_top_tokens_and_confidence(m.lm_head, hidden),
                        lambda m: state.top_tokens_and_confidence(m, hidden, step),
                    )
                    results = []
                    for run in runs:
                        sent = []
                        for module, _ in patched:
                            module.tensor_model_parallel_all_gather = lambda x, dim=-1: (
                                sent.append(x.clone()) or torch.cat([x] * TP, dim=dim)
                            )
                        for model in models:
                            run(model)
                        assert len(sent) == TP
                        for module, _ in patched:
                            module.tensor_model_parallel_all_gather = lambda x, dim=-1: torch.cat(sent, dim=dim)
                        results.append(run(models[0]))
                    assert torch.equal(results[0][0], results[1][0])
                    assert same(results[0][1], results[1][1])
                    assert results[1][0].item() == ids[spots[0]].item()
                    assert state.second_ids[0].tolist() == [-1, -1, -1, ids[spots[1]].item(), -1]
                    assert abs(state.second_probs[0, 3].item() - probs[spots[1]].item()) < 1e-5
    finally:
        for module, original in patched:
            module.tensor_model_parallel_all_gather = original


def test_fused_second_choice():
    """VLLM_MISTRAL5_DRAFT_LEAF_FUSED=1: tokens, confidences, second choices, their
    probabilities and the chosen leaf have the bits of the separate kernels."""
    torch.manual_seed(15)
    n = 98304 // TP  # the draft vocabulary of one rank
    subset = torch.sort(torch.randperm(131072, device=DEVICE)[: n * TP]).values
    original = dist_mod.tensor_model_parallel_all_gather
    os.environ["VLLM_MISTRAL5_DRAFT_LEAF_FUSED"] = "1"
    fused = leaf.DraftLeaf(4, K, DEVICE)
    os.environ["VLLM_MISTRAL5_DRAFT_LEAF_FUSED"] = "0"
    states = (leaf.DraftLeaf(4, K, DEVICE), fused)
    assert [s.fused for s in states] == [False, True]
    step = ints(0, dtype=torch.int64).squeeze()
    try:
        for dtype in (torch.bfloat16, torch.float32):
            for rows in (1, 2, 3, 4):
                hidden = torch.zeros(rows, 8, device=DEVICE)
                specs = [
                    SimpleNamespace(
                        draft_tokens=torch.zeros((4, K), dtype=torch.int64, device=DEVICE),
                        _ee_actual_k=ints(3).squeeze(),
                        _step_confidences=torch.ones((4, K), device=DEVICE),
                    )
                    for _ in states
                ]
                for s in range(K):
                    step.fill_(s)
                    # BF16 logits of this spread have many ties, also for the second place.
                    logits = (torch.randn(rows, n * TP, device=DEVICE) * 2).to(dtype)
                    if s % 2:
                        logits[:, torch.randperm(n * TP, device=DEVICE)[:3]] = 12.0
                    models = [
                        _draft_model(logits[:, r * n : (r + 1) * n].clone(), r * n, subset[r * n : (r + 1) * n].clone())
                        for r in range(TP)
                    ]
                    results = []
                    for state, spec in zip(states, specs):
                        sent = []
                        dist_mod.tensor_model_parallel_all_gather = lambda x, dim=-1: (
                            sent.append(x.clone()) or torch.cat([x] * TP, dim=dim)
                        )
                        for model in models:
                            state.top_tokens_and_confidence(model, hidden, step)
                        dist_mod.tensor_model_parallel_all_gather = lambda x, dim=-1: torch.cat(sent, dim=dim)
                        results.append((state.top_tokens_and_confidence(models[0], hidden, step), torch.cat(sent, dim=-1)))
                        spec.draft_tokens[:rows, s] = results[-1][0][0]
                        spec._step_confidences[:rows, s] = results[-1][0][1]
                    assert torch.equal(results[0][0][0], results[1][0][0])
                    assert same(results[0][0][1], results[1][0][1]) and same(results[0][1], results[1][1])
                for stopped in range(1, K + 1):
                    before = [spec.draft_tokens.clone() for spec in specs]
                    for state, spec in zip(states, specs):
                        spec._ee_actual_k.fill_(stopped)
                        state.choose(spec, rows, early_exit=True)
                    assert torch.equal(states[0].second_ids, states[1].second_ids)
                    assert same(states[0].second_probs[:rows], states[1].second_probs[:rows])
                    assert torch.equal(states[0].proposed[:rows], states[1].proposed[:rows])
                    assert torch.equal(specs[0].draft_tokens, specs[1].draft_tokens)
                    for spec, tokens in zip(specs, before):
                        spec.draft_tokens.copy_(tokens)
        shard = torch.randn(1, n, device=DEVICE).to(torch.bfloat16)
        model, hidden = _draft_model(shard, 0, subset[:n].clone()), torch.zeros(1, 8, device=DEVICE)
        dist_mod.tensor_model_parallel_all_gather = lambda x, dim=-1: torch.cat([x] * TP, dim=dim)
        step.zero_()
        times = _time_per_layer(
            [lambda state=state: state.top_tokens_and_confidence(model, hidden, step) for state in states], ["0", "0"]
        )
        print(f"  first and second choice per draft step, without lm_head: separate kernels "
              f"{times[0]:.2f} us, fused {times[1]:.2f} us")
    finally:
        dist_mod.tensor_model_parallel_all_gather = original


def test_choice_and_calibration_in_a_graph():
    rng = random.Random(2)
    n = 4
    state = leaf.DraftLeaf(n, K, DEVICE)
    spec = SimpleNamespace(
        draft_tokens=torch.zeros((n, K), dtype=torch.int64, device=DEVICE),
        _ee_actual_k=ints(3).squeeze(),
        _step_confidences=torch.ones((n, K), device=DEVICE),
    )
    table = torch.tensor((calibration.EDGES, *calibration.TABLE), dtype=torch.float32, device=DEVICE)
    raw = torch.zeros(1, device=DEVICE)
    step = ints(0, dtype=torch.int64).squeeze()
    taken = torch.ones((), dtype=torch.bool, device=DEVICE)
    calibrated = torch.zeros(1, device=DEVICE)

    def body(requests, early_exit):
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing:
            graph = torch.cuda.CUDAGraph.get_currently_capturing_graph()
            graph.begin_capture_to_if_node(taken)
            torch.cuda.set_stream(torch.cuda.current_stream())
        calibrated.copy_(calibration.calibrate_confidence(raw, step, table))
        if capturing:
            graph.end_capture_to_conditional_node()
            torch.cuda.set_stream(torch.cuda.current_stream())
        state.choose(spec, requests, early_exit)

    replaced = 0
    for requests, early_exit in ((1, True), (3, True), (1, False), (n, False)):
        graph = capture(lambda: body(requests, early_exit))
        for case in range(60):
            # Without early exit the graph must not look at the length it left behind.
            stopped = rng.randint(1, K)
            k = stopped if early_exit else K
            conf = [[rng.random() ** 0.3 for _ in range(K)] for _ in range(n)]
            second = [[rng.random() * (1 - p) for p in row] for row in conf]
            chain = [100 + s if s < k else -1 for s in range(K)]
            spec.draft_tokens.copy_(ints(*chain, dtype=torch.int64))
            spec._ee_actual_k.fill_(stopped)
            spec._step_confidences.copy_(torch.tensor(conf, device=DEVICE))
            state.second_probs.copy_(torch.tensor(second, device=DEVICE))
            state.second_ids.copy_(torch.arange(200, 200 + n * K, device=DEVICE).view(n, K))
            state.begin_propose()
            raw.fill_(conf[0][0])
            step.fill_(case % K)
            taken.fill_(case % 3 != 0)
            calibrated.fill_(-7.0)
            graph.replay()
            torch.cuda.synchronize()
            if case % 3 == 0:
                assert calibrated.item() == -7.0
            else:
                cell = sum(conf[0][0] >= edge for edge in calibration.EDGES[1:])
                assert abs(calibrated.item() - calibration.TABLE[min(case % K, 2)][cell]) < 1e-6
            for r in range(n):
                want, at, col = list(chain), [-1, -1], min(k, K - 1)
                score = [math.prod(conf[r][:s]) * second[r][s] for s in range(col)]
                parent = max(range(col), key=score.__getitem__)
                # A full chain gives up its last token only for something likelier.
                if r < requests and (k < K or score[parent] > math.prod(conf[r])):
                    want[col], at = 200 + r * K + parent, [col, parent]
                    replaced += k == K
                assert state.proposed[r].tolist() == at, (requests, early_exit, case, r)
                assert spec.draft_tokens[r].tolist() == want
    assert replaced > 20


# ---- verification --------------------------------------------------------------


def test_verify():
    rng = random.Random(3)
    requests = 3
    state = leaf.DraftLeaf(requests, K, DEVICE)
    cu = ints(*(r * ROWS for r in range(requests + 1)))
    for case in range(200):
        rounds = []
        for r in range(requests):
            target = [rng.randint(1, 3) for _ in range(ROWS)]
            k = rng.randint(1, K - 1)
            parent = rng.randrange(k)
            chain = [rng.choice((target[c], rng.randint(1, 3))) for c in range(k)]
            token = rng.randint(1, 3)
            while token == chain[parent]:  # a second choice never equals the first
                token = rng.randint(1, 3)
            rounds.append((target, k, parent, chain, token, (case + r) % 3 != 0))
        drafts = [
            ([0] + chain + ([token] if with_leaf else []) + [-1] * K)[:ROWS]
            for _, _, _, chain, token, with_leaf in rounds
        ]
        set_ctl(state, *((k + 1, i, 0, 0) if on else IDLE for _, k, i, _, _, on in rounds))
        targets = ints(*sum((r[0] for r in rounds), []), dtype=torch.int64)
        inputs = ints(*sum(drafts, []), dtype=torch.int64)
        sampled, count = state.verify(targets, inputs, cu, K)
        stock, stock_count = greedy_rejection_sample_from_argmax(targets, inputs, cu, K)
        for r, (target, k, parent, chain, token, with_leaf) in enumerate(rounds):
            accepted = 0
            while accepted < k and chain[accepted] == target[accepted]:
                accepted += 1
            want = target[: accepted + 1]
            hit = with_leaf and accepted == parent and token == target[parent]
            if hit:
                want = want + [target[k + 1]]
            assert count[r].item() == len(want), (case, r, target, drafts[r])
            assert sampled[r, : len(want)].tolist() == want
            if with_leaf:
                assert state.ctl[r].tolist() == [k + 1, parent, int(hit), parent + 1]
            else:
                assert stock_count[r].item() == len(want)
                assert stock[r, : len(want)].tolist() == want


# ---- GDP and the move ------------------------------------------------------------

H = HV = 10
KD, VD, NH = 128, 64, 3
DIM = H * KD * (1 + NH) + HV * NH * VD
SLOTS, COLS, REQS = 13, 3 + ROWS - 1, 2


class Gdp:
    """One GDP layer's verify step as `MistralGDPAttention._forward_spec` runs it, for
    two requests."""

    def __init__(self, dim_first, bv, ctl):
        self.dim_first, self.bv, self.ctl = dim_first, bv, ctl
        shape = (SLOTS, DIM, COLS) if dim_first else (SLOTS, COLS, DIM)
        self.conv_raw = torch.zeros(shape, dtype=torch.bfloat16, device=DEVICE)
        self.state = torch.zeros((SLOTS, HV, VD, KD), device=DEVICE)
        self.conv = self.conv_raw if dim_first else self.conv_raw.transpose(-1, -2)
        self.weight = torch.randn(DIM, 4, dtype=torch.bfloat16, device=DEVICE) * 0.5
        self.a_log = torch.randn(HV, device=DEVICE) * 0.5
        self.dt = torch.randn(HV, device=DEVICE) * 0.3
        self.x = torch.zeros((REQS * ROWS, DIM), dtype=torch.bfloat16, device=DEVICE)
        self.gate = torch.zeros((REQS * ROWS, HV * (1 + NH)), dtype=torch.bfloat16, device=DEVICE)
        self.slots = ints(3, 1, 4, 2, 6, 5, 9, 12, 7, 8, 11, 10).view(REQS, ROWS)
        self.starts, self.accepted = ints(0, ROWS, 2 * ROWS), ints(1, 1)
        self.out = torch.zeros((REQS * ROWS, HV, VD), dtype=torch.bfloat16, device=DEVICE)
        self.start = (
            torch.randn_like(self.conv_raw) * 0.5, torch.randn_like(self.state) * 0.2
        )
        self.with_leaf = capture(lambda: self.step(self.ctl))
        self.plain = capture(lambda: self.step(None))

    def step(self, ctl):
        qkv = causal_conv1d_update(
            self.x.clone(), self.conv, self.weight, None, "silu",
            conv_state_indices=self.slots[:, 0], num_accepted_tokens=self.accepted,
            query_start_loc=self.starts, max_query_len=ROWS, validate_data=False,
        )
        if ctl is not None:
            leaf.leaf_conv_row(ctl, self.slots, self.conv, self.weight, qkv)
        decay, beta = self.gate.split([HV, HV * NH], dim=-1)
        sm121_gdp_fused_decode(
            qkv, decay, beta, self.a_log, self.dt, -10.0, self.state, self.slots,
            self.starts, self.accepted, self.out, H, HV, NH, bv=self.bv, leaf_ctl=ctl,
        )

    def reset(self):
        self.conv_raw.copy_(self.start[0])
        self.state.copy_(self.start[1])

    def run(self, graph, rows, accepted):
        self.x.copy_(rows[0])
        self.gate.copy_(rows[1])
        self.accepted.copy_(ints(*accepted))
        graph.replay()
        torch.cuda.synchronize()
        return self.out.clone()


def test_fused_convolution():
    """VLLM_MISTRAL5_DRAFT_LEAF_FUSED=1: update and leaf row in one launch, against
    `causal_conv1d_update` + `leaf_conv_row`. Every leaf, 1 to 4 windows, also padding."""
    torch.manual_seed(14)
    rng = random.Random(14)
    leaves = [(-1, -1), *((k + 1, i) for k, i in PAIRS), *((K, i) for i in range(K - 1))]
    weight = torch.randn(DIM, 4, dtype=torch.bfloat16, device=DEVICE) * 0.5
    for dim_first in (True, False):
        for n in (1, 2, 3, 4):
            shape = (SLOTS, DIM, COLS) if dim_first else (SLOTS, COLS, DIM)
            raw = [torch.zeros(shape, dtype=torch.bfloat16, device=DEVICE) for _ in range(2)]
            conv = [r if dim_first else r.transpose(-1, -2) for r in raw]
            x = torch.zeros((n * ROWS, DIM), dtype=torch.bfloat16, device=DEVICE)
            ctl = torch.zeros((n, 4), dtype=torch.int32, device=DEVICE)
            slots = torch.zeros((n, ROWS), dtype=torch.int32, device=DEVICE)
            accepted = torch.ones(n, dtype=torch.int32, device=DEVICE)
            starts = torch.arange(0, n * ROWS + 1, ROWS, dtype=torch.int32, device=DEVICE)
            out = [torch.zeros_like(x) for _ in range(2)]

            def old():
                qkv = causal_conv1d_update(
                    out[0], conv[0], weight, None, "silu", conv_state_indices=slots[:, 0],
                    num_accepted_tokens=accepted, query_start_loc=starts, max_query_len=ROWS,
                    validate_data=False,
                )
                assert qkv.data_ptr() == out[0].data_ptr()
                leaf.leaf_conv_row(ctl, slots, conv[0], weight, qkv)

            def new():
                assert leaf.leaf_conv_update(ctl, out[1], conv[1], weight, slots, accepted, starts)

            slots[:, 0] = torch.arange(1, n + 1, device=DEVICE)
            os.environ["VLLM_MISTRAL5_DRAFT_LEAF_FUSED"] = "0"
            assert not leaf.leaf_conv_update(ctl, out[1], conv[1], weight, slots, accepted, starts)
            os.environ["VLLM_MISTRAL5_DRAFT_LEAF_FUSED"] = "1"
            try:
                graphs = [capture(fn) for fn in (old, new)]
            finally:
                os.environ["VLLM_MISTRAL5_DRAFT_LEAF_FUSED"] = "0"
            for case in range(2 * len(leaves)):
                windows = [leaves[case % len(leaves)], *(rng.choice(leaves) for _ in range(n - 1))]
                ctl.copy_(ints(*((row, i, 0, 0) for row, i in windows)))
                index = rng.sample(range(1, SLOTS), n)
                if n > 1 and case % 5 == 4:
                    index[-1] = 0  # a padding window
                slots[:, 0] = ints(*index)
                accepted.copy_(ints(*(rng.randint(1, ROWS) for _ in range(n))))
                x.normal_(0, 0.4)
                start = torch.randn(shape, dtype=torch.bfloat16, device=DEVICE) * 0.5
                for side, graph in enumerate(graphs):
                    out[side].copy_(x)
                    raw[side].copy_(start)
                    graph.replay()
                torch.cuda.synchronize()
                assert same(out[0], out[1]), (dim_first, n, windows)
                assert same(raw[0], raw[1]), (dim_first, n, windows)
                assert not same(raw[0], start)
            if n in (1, 4):
                times = _time_per_layer([old, new], ["0", "1"])
                print(f"  convolution, {n} window(s), dim_first={dim_first}: two launches "
                      f"{times[0]:.2f} us per layer, one launch {times[1]:.2f} us")


def _time_per_layer(steps, flags, layers=40, rounds=60):
    """Median microseconds per call of each step, `layers` calls to one CUDA graph."""
    graphs = []
    for step, flag in zip(steps, flags):
        os.environ["VLLM_MISTRAL5_DRAFT_LEAF_FUSED"] = flag
        graphs.append(capture(lambda step=step: [step() for _ in range(layers)] and None))
    os.environ["VLLM_MISTRAL5_DRAFT_LEAF_FUSED"] = "0"
    times = [[] for _ in graphs]
    for _ in range(rounds):  # taken in turns, so that a clock change hits all of them
        for graph, found in zip(graphs, times):
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record()
            graph.replay()
            end.record()
            torch.cuda.synchronize()
            found.append(begin.elapsed_time(end) * 1000 / layers)
    return [sorted(found)[len(found) // 2] for found in times]


def _new_rows(n):
    return (
        torch.randn((n, DIM), dtype=torch.bfloat16, device=DEVICE) * 0.4,
        torch.randn((n, HV * (1 + NH)), dtype=torch.bfloat16, device=DEVICE) * 0.5,
    )


def test_gdp_round_and_move():
    torch.manual_seed(4)
    state = leaf.DraftLeaf(REQS, K, DEVICE)
    state._lib = leaf._load_library()
    state._groups = [("gdp", True)]
    n = REQS * ROWS
    hidden = torch.zeros((n, 5632), dtype=torch.bfloat16, device=DEVICE)
    tokens = torch.zeros(n, dtype=torch.int64, device=DEVICE)
    for dim_first, bv in ((True, None), (False, None), (True, 1), (True, 2), (True, 4), (False, 8)):
        gdp = Gdp(dim_first, bv, state.ctl[:REQS])
        jobs = leaf._state_jobs(gdp.conv, gdp.state, 0)
        state._jobs = ints(*(j for j, _ in jobs), dtype=torch.int64)
        state._chunks = ints(*leaf.chunk_jobs(jobs))
        metadata = {"gdp": SimpleNamespace(spec_state_indices_tensor=gdp.slots)}

        def conv_row(raw, slot):
            return raw[slot] if dim_first else raw[slot].transpose(0, 1)

        for case, pair in enumerate(PAIRS):
            # (first row of the window, chain length, parent row) of both requests
            leaves = [(w * ROWS, *p) for w, p in enumerate((pair, PAIRS[(case + 4) % len(PAIRS)]))]
            ours, later = _new_rows(n), _new_rows(n)
            # The plain chain has the leaf's token in row i+1 and other tokens after it.
            theirs = _new_rows(n)
            for a, b in zip(theirs, ours):
                for at, k, i in leaves:
                    a[at : at + i + 1] = b[at : at + i + 1]
                    a[at + i + 1] = b[at + k + 1]
            follow = [i + 2 for _, _, i in leaves]

            gdp.reset()
            plain = gdp.run(gdp.plain, theirs, (2, 3))
            want = (gdp.conv_raw.clone(), gdp.state.clone())
            want_next = gdp.run(gdp.plain, later, follow)

            gdp.reset()
            today = gdp.run(gdp.plain, ours, (2, 3))
            today_state = (gdp.conv_raw.clone(), gdp.state.clone())
            gdp.reset()
            state.reset()
            assert same(gdp.run(gdp.with_leaf, ours, (2, 3)), today)
            assert same(gdp.conv_raw, today_state[0]) and same(gdp.state, today_state[1])

            for hits in ((0, 0), (0, 1), (1, 1)):
                gdp.reset()
                set_ctl(state, *((k + 1, i, 0, 0) for _, k, i in leaves))
                out = gdp.run(gdp.with_leaf, ours, (2, 3))
                for at, k, i in leaves:
                    assert same(out[at : at + k + 1], today[at : at + k + 1])
                    assert same(out[at + k + 1], plain[at + i + 1]), (dim_first, bv, k, i)
                    assert not same(out[at + k + 1], today[at + k + 1])
                before = (gdp.conv_raw.clone(), gdp.state.clone())
                hidden.normal_()
                tokens.copy_(torch.arange(10, 10 + n))
                rows, ids = hidden.clone(), tokens.clone()
                set_ctl(state, *((k + 1, i, hit, i + 1) for (_, k, i), hit in zip(leaves, hits)))
                state.armed = REQS
                state.commit(metadata, hidden, tokens)
                assert state.ctl.tolist() == [IDLE] * 4 and not state.armed
                for (at, k, i), hit in zip(leaves, hits):
                    if hit:
                        rows[at + i + 1] = rows[at + k + 1]
                        ids[at + i + 1] = ids[at + k + 1]
                assert same(hidden, rows) and torch.equal(tokens, ids)
                after = (gdp.conv_raw.clone(), gdp.state.clone())
                following = gdp.run(gdp.plain, later, follow)
                for w, ((at, k, i), hit) in enumerate(zip(leaves, hits)):
                    slots = gdp.slots[w].tolist()
                    if not hit:
                        assert same(after[0][slots[0]], before[0][slots[0]])
                        assert all(same(after[1][s], before[1][s]) for s in slots)
                        continue
                    for row in range(i + 2):
                        assert same(after[1][slots[row]], want[1][slots[row]])
                    # Two inputs before row 0, then rows 0..i+1.
                    conv, reference = (conv_row(raw, slots[0]) for raw in (after[0], want[0]))
                    assert same(conv[:, : i + 4], reference[:, : i + 4])
                    assert same(following[at : at + ROWS], want_next[at : at + ROWS])


def test_move_of_cache_rows():
    torch.manual_seed(5)
    state = leaf.DraftLeaf(REQS, K, DEVICE)
    state._lib = leaf._load_library()
    state._groups = [("attention", False), ("indexer", False)]
    page, blocks, kv_row = 128, 6, 1056
    # Attention rows and indexer keys (128 values, 4 bytes of scale) in one allocation.
    # The indexer has pages of 64 rows, counted over whole block rows (18 in each), and
    # so its own row slots.
    stride = page * (kv_row + 132)
    per_block = stride // (64 * 132)
    assert per_block * 64 * 132 == stride
    raw = torch.randint(0, 256, (blocks * stride,), dtype=torch.uint8, device=DEVICE)
    kv = raw.as_strided((blocks, page, kv_row), (stride, kv_row, 1))
    keys = raw.as_strided(
        ((blocks - 1) * per_block + 2, 64, 132), (64 * 132, 132, 1), page * kv_row
    )
    jobs = leaf._kv_jobs(kv, 0) + leaf._indexer_jobs(keys, 1)
    state._jobs = ints(*(j for j, _ in jobs), dtype=torch.int64)
    state._chunks = ints(*leaf.chunk_jobs(jobs))
    hidden = torch.zeros((REQS * ROWS, 64), dtype=torch.bfloat16, device=DEVICE)
    tokens = torch.zeros(REQS * ROWS, dtype=torch.int64, device=DEVICE)
    # (block, row in it): the first request spans two blocks, the second two indexer pages.
    places = [(0, 126), (0, 127), *((4, r) for r in range(4)), *((5, 61 + r) for r in range(ROWS))]
    slots = [b * page + r for b, r in places]
    key_slots = [(b * per_block + r // 64) * 64 + r % 64 for b, r in places]
    metadata = {
        "attention": SimpleNamespace(slot_mapping=ints(*slots, dtype=torch.int64)),
        "indexer": SimpleNamespace(slot_mapping=ints(*key_slots, dtype=torch.int64)),
    }
    for windows in (
        ((4, 1, 1, 2), IDLE), ((5, 0, 1, 1), (3, 1, 1, 2)), ((3, 1, 0, 2), (5, 3, 1, 4)), (IDLE, IDLE),
    ):
        want = raw.clone()
        for w, (row, _, hit, target) in enumerate(windows):
            if not hit:
                continue
            for rows, length, block, start, size in (
                (slots, page, stride, 0, kv_row),
                (key_slots, 64, 64 * 132, page * kv_row, 128),
                (key_slots, 64, 64 * 132, page * kv_row + 64 * 128, 4),
            ):
                src, dst = (
                    rows[w * ROWS + r] // length * block + start + rows[w * ROWS + r] % length * size
                    for r in (row, target)
                )
                want[dst : dst + size] = raw[src : src + size]
        set_ctl(state, *windows)
        state.armed = REQS
        state.commit(metadata, hidden, tokens)
        assert torch.equal(raw, want), windows


# ---- sparse indexer ----------------------------------------------------------------


KINDS = ("same", "other order", "tied scores", "REAL DIFFERENCE")


def _difference(got, got_scores, want, want_scores):
    """Index into KINDS for two top-k rows. "tied scores": other entries, equal scores."""
    if torch.equal(got, want):
        return 0
    if torch.equal(got.sort().values, want.sort().values):
        return 1
    values = [
        torch.where(ids >= 0, row[ids.clamp(min=0).long()], -torch.inf).sort().values
        for ids, row in ((got, got_scores), (want, want_scores))
    ]
    return 2 if torch.equal(*values) else 3


def _explain(got, got_scores, want, want_scores):
    """The entries only one side has, with their scores, best first."""
    sides = []
    for ids, other, row in ((got, want, got_scores), (want, got, want_scores)):
        only = sorted(set(ids.tolist()) - set(other.tolist()), key=lambda c: -row[c].item())
        sides.append(", ".join(f"{c}: {row[c].item():.6g}" for c in only[:8]) + f" ({len(only)} in all)")
    return f"only here [{sides[0]}] / only expected [{sides[1]}]"


def test_indexer_rows():
    """The stock top-k gives rows longer than k in the order in which its threads arrive,
    and picks among scores tied at the cut-off the same way. So a leaf round is held to
    what the stock kernel keeps: the same entries up to such ties, and the same order
    where a row is not longer than k. Stock against stock shows what repeats at all."""
    torch.manual_seed(6)
    workspace()
    width = 16384
    ctl = ints(IDLE)
    logits = torch.zeros((ROWS, width), device=DEVICE)
    lengths = torch.zeros((1, ROWS), dtype=torch.int32, device=DEVICE)
    select = get_indexer_topk("auto")
    counts, problems = {}, []

    for topk in (512, 2048):
        found = torch.zeros((ROWS, topk), dtype=torch.int32, device=DEVICE)
        print(f"  top-{topk} kernel: {select.resolve_backend(logits, topk, ROWS)}")

        def with_leaf():
            row_lens = leaf.leaf_topk_input(ctl, logits, lengths)
            select(logits, row_lens, ROWS, found, topk, width)
            leaf.leaf_topk_output(ctl, lengths, found)

        def stock():
            select(logits, lengths, ROWS, found, topk, width)

        leaf_graph, stock_graph = capture(with_leaf), capture(stock)

        def run(graph, scores, *control):
            ctl.copy_(ints(*(control or (-1, -1)), 0, 0).view(1, 4))
            logits.copy_(scores)
            found.fill_(-9)  # an entry nobody wrote must not pass for an earlier result
            graph.replay()
            torch.cuda.synchronize()
            return found.clone()

        def check(what, scale, before, pair, rows, got, got_scores, want, want_scores):
            for row, (r, w) in enumerate(rows):
                n = before + 1 + w
                size = "row <= k" if n <= topk else "k < row <= 8192" if n <= 8192 else "row > 8192"
                args = got[r], got_scores[r], want[w], want_scores[w]
                kind = _difference(*args)
                counts.setdefault((topk, scale, size, what), [0] * len(KINDS))[kind] += 1
                if kind == 3 or (kind and n <= topk):
                    problems.append(
                        f"{what}, top-{topk}, {scale}, P={before}, (k, i)={pair}, row {r}, "
                        f"{n} columns: {KINDS[kind]}; {_explain(*args)}"
                    )

        for scale in ("distinct scores", "BF16 scores"):
            for before in (3, topk - 5, topk - 2, topk + 200, 3500, 8188, 12000):
                lengths[0] = before + 1 + torch.arange(ROWS, device=DEVICE)
                for k, i in PAIRS:
                    scores = torch.randn((ROWS, width), device=DEVICE)
                    if scale == "BF16 scores":  # as the server's: many ties
                        scores = scores.to(torch.bfloat16).float()
                    own, stored = before + i + 1, before + k + 1
                    scores[k + 1, stored] = 9.0 if (k + i) % 2 else -9.0
                    plain_scores = scores.clone()
                    plain_scores[i + 1] = scores[k + 1]
                    plain_scores[i + 1, own] = scores[k + 1, stored]
                    today = run(stock_graph, scores)
                    every = [(r, r) for r in range(ROWS)]
                    others = [(r, r) for r in range(ROWS) if r != k + 1]
                    case = scale, before, (k, i)
                    check("stock twice", *case, every, run(stock_graph, scores), scores, today, scores)
                    check("no leaf", *case, every, run(leaf_graph, scores), scores, today, scores)
                    got = run(leaf_graph, scores, k + 1, i)
                    check("leaf, other rows", *case, others, got, scores, today, scores)
                    # The leaf row against its row of the plain chain, whose own entry the
                    # leaf keeps in another column.
                    plain = run(stock_graph, plain_scores)
                    plain = torch.where(plain == own, stored, plain)
                    check("leaf row", *case, [(k + 1, i + 1)], got, scores, plain, plain_scores)

    print("  rows that are: " + " / ".join(KINDS))
    for (topk, scale, size, what), kinds in counts.items():
        print(f"    top-{topk}, {scale}, {size}, {what}: {' / '.join(map(str, kinds))}")
    for line in problems[:20]:
        print("  PROBLEM", line)
    assert not problems, f"{len(problems)} rows differ"
    for (topk, scale, size, what), kinds in counts.items():
        control = counts[topk, scale, size, "stock twice"]
        if what == "no leaf" and control[0] == sum(control):
            assert kinds[0] == sum(kinds), (
                f"top-{topk}, {scale}, {size}: the stock kernel repeats itself exactly, "
                f"the leaf graph without a leaf does not: {kinds}"
            )


def test_fused_indexer_rows():
    """VLLM_MISTRAL5_DRAFT_LEAF_FUSED=1 with the short indexer: its kernel after the
    scorer also finishes the long leaf rows, with the bits of `leaf_topk_output`."""
    torch.manual_seed(16)
    topk, n = short_indexer.SHORT_LIMIT, REQS * ROWS
    ctl = ints(IDLE, IDLE)
    lengths = torch.zeros(n, dtype=torch.int32, device=DEVICE)
    found = torch.zeros((n, topk), dtype=torch.int32, device=DEVICE)

    def finish():
        fused = leaf.is_draft_leaf_fused_enabled()
        short_indexer.fill_follows = True
        try:
            leaf.leaf_topk_output(ctl, lengths, found)
        finally:
            short_indexer.fill_follows = False
        short_indexer.causal_indices(lengths, found, ctl, move_own=fused)

    graphs = []
    for flag in ("0", "1"):
        os.environ["VLLM_MISTRAL5_DRAFT_LEAF_FUSED"] = flag
        graphs.append(capture(finish))
    os.environ["VLLM_MISTRAL5_DRAFT_LEAF_FUSED"] = "0"
    moved = 0
    for before in (3, topk - 5, topk - 3, topk - 1, topk + 200, 9000):
        lengths.copy_(torch.cat([p + 1 + torch.arange(ROWS) for p in (before, 5000)]))
        for k, i in PAIRS:
            for other in ((-1, -1), (k + 1, i)):
                ctl.copy_(ints((k + 1, i, 0, 0), (*other, 0, 0)))
                selected = torch.full((n, topk), -1, dtype=torch.int32)
                for row, size in enumerate(lengths.tolist()):
                    leaf_row, parent = ((k + 1, i), other)[row // ROWS]
                    if row % ROWS == leaf_row:
                        size += parent + 1 - leaf_row  # as `leaf_topk_input` leaves it
                    ids = size - 1 - torch.randperm(size)[:topk]
                    selected[row, : len(ids)] = ids.int()
                results = []
                for graph in graphs:
                    found.copy_(selected)
                    graph.replay()
                    torch.cuda.synchronize()
                    results.append(found.clone())
                assert torch.equal(*results), (before, k, i, other)
                moved += not torch.equal(results[0].cpu(), selected)
    assert moved
    lengths.copy_(torch.cat([5001 + torch.arange(ROWS)] * REQS))
    ctl.copy_(ints((K, 0, 0, 0), IDLE))
    times = _time_per_layer([finish, finish], ["0", "1"], layers=12)
    print(f"  indexer rows after the top-k, per layer: separate {times[0]:.2f} us, fused {times[1]:.2f} us")


def test_indexer_rows_with_key_split():
    """Long contexts: 8 simulated ranks score their own positions, exchange their best and
    merge them, for two requests of different length with a leaf each. While a rank has at
    most k positions of a row the result is defined to the last entry; beyond that the
    ranks' own top-k may choose freely among tied scores."""
    torch.manual_seed(7)
    workspace()
    topk, group, local_width = 2048, 64, 4096
    width, n = TP * local_width, REQS * ROWS
    ctl = ints(IDLE, IDLE)
    columns = torch.arange(local_width, device=DEVICE)
    positions = [(columns // group * TP + r) * group + columns % group for r in range(TP)]
    shards = [torch.zeros((n, local_width), device=DEVICE) for _ in range(TP)]
    lengths = torch.zeros(n, dtype=torch.int32, device=DEVICE)
    local_lengths = [torch.zeros(n, dtype=torch.int32, device=DEVICE) for _ in range(TP)]
    found = torch.zeros((n, topk), dtype=torch.int32, device=DEVICE)
    rescue = torch.zeros((), dtype=torch.bool, device=DEVICE)
    select = get_indexer_topk("auto")

    def candidates(k, leaf_ctl):
        """What each rank sends."""
        sent = []
        for r in range(TP):
            local = torch.empty((n, k), dtype=torch.int32, device=DEVICE)
            select(shards[r], local_lengths[r], 1, local, k, local_width)
            if leaf_ctl is not None:
                leaf.leaf_split_drop(leaf_ctl, lengths, local, r, TP, group)
            packed = torch.empty((n, k, 2), device=DEVICE)
            pack_dcp_topk_candidates_cutedsl(shards[r], local, packed, r, TP, group, None)
            sent.append(packed)
        return sent

    def round_(leaf_ctl, local_topk, dtype):
        bits = dict(score_bits=dcp_topk_score_bits(dtype), id_bits=dcp_topk_id_bits(width))
        if leaf_ctl is not None:
            for r in range(TP):
                leaf.leaf_split_hide(leaf_ctl, shards[r], lengths, r, TP, group)
        full = stable_topk_from_gathered_candidates_cutedsl(
            torch.stack(candidates(topk, leaf_ctl)), topk, **bits
        )
        if not local_topk:
            found.copy_(full)
            return
        # The reduced exchange, and the full one where the engine's check asks for it.
        sent = torch.cat([x.view(n, -1) for x in candidates(local_topk, leaf_ctl)], dim=-1)
        merged = stable_topk_from_gathered_candidates_cutedsl(
            sent.view(n, TP * local_topk // topk, topk, 2).transpose(0, 1), topk, **bits
        )
        check_key_split_saturation(
            sent, rescue, tp_world_size=TP, local_topk=local_topk, global_topk=topk
        )
        found.copy_(torch.where(rescue, full, merged))

    counts, problems, rescued = {}, [], [0, 0]
    for dtype in (torch.float32, torch.bfloat16):
        for local_topk in (0, 512):
            graphs = [
                capture(lambda on=on: round_(ctl if on else None, local_topk, dtype))
                for on in (False, True)
            ]

            def run(graph, scores, *leaves):
                ctl.copy_(ints(*(leaves or (IDLE, IDLE))))
                for shard, where in zip(shards, positions):
                    shard.copy_(scores[:, where])
                found.fill_(-9)
                graph.replay()
                torch.cuda.synchronize()
                rescued[int(rescue.item())] += bool(local_topk)
                return found.clone()

            for before in ((12000, 40), (16100, 12290), (12283, 28000), (32000, 700)):
                tokens_seen = [before[w] + 1 + r for w in range(REQS) for r in range(ROWS)]
                lengths.copy_(ints(*tokens_seen))
                for where, local in zip(positions, local_lengths):
                    local.copy_(ints(*((where < t).sum().item() for t in tokens_seen)))
                most = torch.stack(local_lengths).amax(dim=0).tolist()
                for case, pair in enumerate(PAIRS):
                    leaves = [pair, PAIRS[(case + 4) % len(PAIRS)]]
                    scores = torch.randn((n, width), device=DEVICE).to(dtype).float()
                    plain_scores = scores.clone()
                    moved = []
                    for w, (k, i) in enumerate(leaves):
                        source, target = w * ROWS + k + 1, w * ROWS + i + 1
                        own, stored = before[w] + i + 1, before[w] + k + 1
                        scores[source, stored] = 9.0 if (case + w) % 2 else -9.0
                        plain_scores[target] = scores[source]
                        plain_scores[target, own] = scores[source, stored]
                        moved.append((source, target, own, stored))
                    today = run(graphs[0], scores)
                    again, idle = run(graphs[0], scores), run(graphs[1], scores)
                    got = run(graphs[1], scores, *((k + 1, i, 0, 0) for k, i in leaves))
                    plain = run(graphs[0], plain_scores)
                    checks = [
                        ("stock twice", again, scores, today, [(r, r) for r in range(n)]),
                        ("no leaf", idle, scores, today, [(r, r) for r in range(n)]),
                        ("leaf, other rows", got, scores, today,
                         [(r, r) for r in range(n) if all(r != m[0] for m in moved)]),
                    ]
                    for source, target, own, stored in moved:
                        want = torch.where(plain == own, stored, plain)
                        checks.append(("leaf row", got, plain_scores, want, [(source, target)]))
                    for what, a, a_scores, b, rows in checks:
                        for r, t in rows:
                            size = "rank <= k" if most[r] <= topk else "rank > k"
                            if what == "leaf row":
                                args = a[r], scores[r], b[t], scores[r]
                            else:
                                args = a[r], a_scores[r], b[t], a_scores[r]
                            kind = _difference(*args)
                            key = str(dtype)[6:], local_topk, size, what
                            counts.setdefault(key, [0] * len(KINDS))[kind] += 1
                            # The stock top-k repeats the set, not the order (control 'stock twice').
                            if kind == 3 or (kind == 2 and most[r] <= topk):
                                problems.append(
                                    f"{key}, P={before}, (k, i)={leaves}, row {r}: "
                                    f"{KINDS[kind]}; {_explain(*args)}"
                                )

    print("  rows that are: " + " / ".join(KINDS))
    for (dtype, local_topk, size, what), kinds in counts.items():
        print(f"    {dtype}, exchange {local_topk or topk}, {size}, {what}: {' / '.join(map(str, kinds))}")
    print(f"  reduced exchanges that were enough / not enough: {rescued[0]} / {rescued[1]}")
    for line in problems[:20]:
        print("  PROBLEM", line)
    assert not problems, f"{len(problems)} rows differ"


# ---- bookkeeping ---------------------------------------------------------------------


def test_rounds_that_may_carry_leaves():
    """Only full rounds of up to 4 requests, in a graph whose every version has the leaf
    kernels in all layers."""
    state = leaf.DraftLeaf(8, K, DEVICE)
    state.leaf_layers = frozenset(("gdp", "indexer"))
    state.recorded = {
        (ROWS, "replicated"): {"gdp", "indexer"}, (ROWS, "key_split"): {"gdp", "indexer"},
        (2 * ROWS, "replicated"): {"gdp", "indexer"}, (2 * ROWS, "key_split"): {"gdp"},
        (4 * ROWS, None): {"gdp", "indexer"},
    }

    def ask(requests, graph_requests, drafts=K, greedy=True, prefill=False, structured=False,
            mode=CUDAGraphMode.FULL):
        target_greedy_argmax.can_use_target_greedy_local_argmax = lambda *a: (greedy, None, None)
        target_greedy_argmax.why_not_target_greedy_local_argmax = lambda *a: "test"
        return not state._refusal(
            None,
            SimpleNamespace(cg_mode=mode, num_reqs=graph_requests, num_ubatches=1,
                            num_tokens=graph_requests * ROWS),
            SimpleNamespace(idx_mapping_np=np.arange(requests), has_prefill=prefill,
                            num_draft_tokens_np=np.array([K] * (requests - 1) + [drafts])),
            SimpleNamespace(has_structured_output_requests=structured),
        )

    names = "can_use_target_greedy_local_argmax", "why_not_target_greedy_local_argmax"
    original = [getattr(target_greedy_argmax, name) for name in names]
    try:
        assert ask(1, 1) and ask(4, 4) and ask(3, 4)
        assert not ask(2, 2)  # one of its two graphs lacks a layer
        assert not ask(5, 8) and not ask(1, 8)
        assert not ask(1, 1, drafts=K - 1) and not ask(1, 1, greedy=False)
        assert not ask(1, 1, prefill=True) and not ask(1, 1, structured=True)
        assert not ask(1, 1, mode=CUDAGraphMode.NONE)
        state.grammar = True  # VLLM_MISTRAL5_DRAFT_LEAF_GRAMMAR=1
        assert ask(1, 1, structured=True)
    finally:
        for name, function in zip(names, original):
            setattr(target_greedy_argmax, name, function)


def test_leaf_code_for_the_scheduler():
    state = leaf.DraftLeaf(4, K, DEVICE)
    state.proposed[:3] = ints([3, 1], [-1, -1], [4, 2])
    rows = [[5, 6, 7, 131071, -1], [1, 2, -1, -1, -1], [1, 2, 3, 4, -1]]
    drafts = torch.tensor(rows, dtype=torch.int64, device=DEVICE)
    state.encode_for_scheduler(drafts)
    assert drafts.tolist() == rows  # flag off
    state.grammar = True
    state.encode_for_scheduler(drafts)
    rows[0][3] = -2 - (131071 * leaf.LEAF_CODE_RADIX + 1)
    assert drafts.tolist() == rows  # the third leaf was cut off, so there is none to send


def test_arm_give_up_and_reset():
    state = leaf.DraftLeaf(3, K, DEVICE)
    drafts = torch.full((3, K), -1, dtype=torch.int64, device=DEVICE)
    runner = SimpleNamespace(req_states=SimpleNamespace(draft_tokens=drafts))
    refusal = ""
    state._refusal = lambda *args: refusal
    # Slot 2 has a leaf in an empty column, slot 1 one that replaced its last token.
    stored = {2: [5, 6, 7, 77, -1], 1: [1, 2, 3, 4, 88]}
    without = {2: [5, 6, 7, -1, -1], 1: [1, 2, 3, 4, -1]}

    def propose(keep=True):
        state.begin_propose()
        state.proposed[:2] = ints([3, 1], [4, 0])
        for slot, row in stored.items():
            drafts[slot] = ints(*row, dtype=torch.int64)
        state.end_propose(np.array([2, 1]), ints(2, 1, dtype=torch.int64), drafts, keep)

    def batch(*slots):
        return SimpleNamespace(
            idx_mapping_np=np.array(slots), num_draft_tokens_np=np.full(len(slots), K)
        )

    def check(armed, *windows):
        assert state.armed == armed
        assert [w[:2] for w in state.ctl.tolist()] == [*windows, *[[-1, -1]] * (4 - len(windows))]

    def rows():
        return {slot: drafts[slot].tolist() for slot in stored}

    propose()
    state.arm(runner, None, batch(1, 0, 2), None)  # another order, and one without a leaf
    check(3, [5, 0], [-1, -1], [4, 1])
    assert rows() == stored
    inputs = ints(9, *stored[1], 9, *[-1] * K, 9, *stored[2], dtype=torch.int64)
    state.give_up(inputs)  # another sampler takes over: it must reject the leaves
    assert inputs.tolist() == [9, *without[1], 9, *[-1] * K, 9, *without[2]]
    assert not state.armed and (state.ctl[:, 0] == -1).all()

    state.reset()
    propose()
    refusal = "a request reads its prompt"
    state.arm(runner, None, batch(0, 1, 2), None)
    assert state.round_reasons == ["no drafts proposed yet", refusal, refusal]
    check(0)
    assert rows() == without

    propose(keep=False)
    assert not state.maybe_leaf.any() and rows() == without

    state.arm(runner, None, batch(1), None)
    assert "a grammar" in state.round_reasons[0]

    refusal = ""
    propose()
    state.arm(runner, None, batch(1), None)  # slot 2 waits a round and keeps its leaf
    check(1, [5, 0])
    state.arm(runner, None, None, None)  # a dummy run right after must see no leaf
    check(0)
    assert state.ctl.tolist() == [IDLE] * 4
    state.arm(runner, None, batch(1), None)
    check(0)  # a leaf is used once
    state.arm(runner, None, batch(0, 2), None)
    check(2, [-1, -1], [4, 1])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name, flush=True)
    print("ALL DRAFT-LEAF TESTS PASSED!")
