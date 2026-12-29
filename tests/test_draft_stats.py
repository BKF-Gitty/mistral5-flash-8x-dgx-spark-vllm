#!/usr/bin/env python3
"""Single-GB10 in-image test of VLLM_MISTRAL5_DRAFT_STATS: the top-3 pass.

- top-3 ids and probabilities over 8 simulated TP shards (full and FR-Spec vocabulary) against the unsharded softmax;
- the recorder inside a CUDA graph with a conditional IF node: taken, skipped, and replayed with new inputs;
- `sample_draft` returns the same tokens and confidences with the recorder on and off.
"""
from __future__ import annotations

from types import SimpleNamespace

import torch

import vllm.distributed as dist_mod
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.v1.worker.gpu.spec_decode.draft_stats import DraftTopRecorder, draft_top_tokens
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

DEVICE = torch.device("cuda")
TP = 8


def _processor(shard_logits):
    """The real LogitsProcessor methods over a head that returns `shard_logits()`."""
    lp = SimpleNamespace(
        scale=1.0,
        soft_cap=None,
        org_vocab_size=1 << 30,
        _use_fused_draft_top_conf=False,
        _apply_head=lambda lm_head, hidden, bias: shard_logits(),
    )
    for name in (
        "_mask_outside_vocab",
        "_compute_local_logits_for_top",
        "_map_local_to_global_ids",
        "get_top_tokens_and_confidence",
    ):
        setattr(lp, name, getattr(LogitsProcessor, name).__get__(lp))
    return lp


def _head(tp_size, start, frspec_ids=None):
    return SimpleNamespace(
        tp_size=tp_size,
        _frspec_token_ids=frspec_ids,
        shard_indices=SimpleNamespace(num_org_vocab_padding=0, org_vocab_start_index=start),
    )


def test_top3_over_tp_shards():
    torch.manual_seed(3)
    vocab = 131072
    full_ids = torch.arange(vocab, device=DEVICE)
    sub_ids = torch.sort(torch.randperm(vocab, device=DEVICE)[:98304]).values
    original = dist_mod.tensor_model_parallel_all_gather
    try:
        for dtype in (torch.float32, torch.bfloat16):
            for ids in (full_ids, sub_ids):
                logits = (torch.randn(3, vocab, device=DEVICE) * 3).to(dtype)[:, ids]
                for row in range(3):  # distinct winners, two of them in one shard
                    logits[row, 100 + row], logits[row, 200 + row], logits[row, -5 - row] = 18, 19, 17
                probs, order = torch.softmax(logits.float(), dim=-1).topk(3, dim=-1)
                n = ids.numel() // TP
                sent = []

                def shard(r):
                    frspec = ids[r * n : (r + 1) * n] if ids is sub_ids else None
                    lp = _processor(lambda: logits[:, r * n : (r + 1) * n].clone())
                    return lp, _head(TP, r * n, frspec)

                dist_mod.tensor_model_parallel_all_gather = lambda x, dim=-1: (
                    sent.append(x) or torch.cat([x] * TP, dim=dim)
                )
                for r in range(TP):
                    draft_top_tokens(*shard(r), torch.zeros(3, 8, device=DEVICE))
                assert all(x.shape == (3, 8) and x.dtype == torch.float32 for x in sent)
                dist_mod.tensor_model_parallel_all_gather = lambda x, dim=-1: torch.cat(sent, dim=dim)
                got_ids, got_probs = draft_top_tokens(*shard(0), torch.zeros(3, 8, device=DEVICE))
                assert torch.equal(got_ids, ids[order]), (got_ids, ids[order])
                assert (got_probs - probs).abs().max().item() < 1e-5
    finally:
        dist_mod.tensor_model_parallel_all_gather = original


def test_recorder_in_cuda_graph_if_node():
    logits = torch.zeros(1, 4096, device=DEVICE)
    model = SimpleNamespace(logits_processor=_processor(lambda: logits * 1.0), lm_head=_head(1, 0))
    rec = DraftTopRecorder(2, 4, DEVICE)
    step = torch.zeros((), dtype=torch.int64, device=DEVICE)
    take = torch.ones((), dtype=torch.bool, device=DEVICE)
    hidden = torch.zeros(1, 8, device=DEVICE)
    rec.record(model, hidden, step)  # warm up outside capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=torch.cuda.graph_pool_handle()):
        step.fill_(1)
        rec.record(model, hidden, step)
        capturing = torch.cuda.CUDAGraph.get_currently_capturing_graph()
        capturing.begin_capture_to_if_node(take)
        torch.cuda.set_stream(torch.cuda.current_stream())
        step.fill_(2)
        rec.record(model, hidden, step)
        capturing.end_capture_to_conditional_node()
        torch.cuda.set_stream(torch.cuda.current_stream())
    for winners, taken in (((5, 9, 7), True), ((40, 30, 20), False), ((1, 2, 3), True)):
        rec.ids.fill_(-7)
        logits.zero_()
        for value, token in zip((12.0, 11.0, 10.0), winners):
            logits[0, token] = value
        take.fill_(taken)
        graph.replay()
        torch.cuda.synchronize()
        want = torch.softmax(logits, dim=-1)[0, list(winners)]
        assert rec.ids[0, 1].tolist() == list(winners)
        assert (rec.probs[0, 1] - want).abs().max().item() < 1e-6
        assert rec.ids[0, 2].tolist() == (list(winners) if taken else [-7] * 3)
        assert (rec.ids[1] == -7).all() and (rec.ids[0, 3] == -7).all()


def test_sample_draft_is_unchanged():
    torch.manual_seed(5)
    logits = torch.randn(2, 4096, device=DEVICE) * 4
    lp, lm_head = _processor(lambda: logits.clone()), _head(1, 0)
    model = SimpleNamespace(
        logits_processor=lp,
        lm_head=lm_head,
        get_top_tokens_and_confidence=lambda h: lp.get_top_tokens_and_confidence(lm_head, h),
    )
    results = []
    for recorder in (None, DraftTopRecorder(2, 3, DEVICE)):
        spec = SimpleNamespace(
            model=model,
            draft_top_recorder=recorder,
            use_local_argmax_reduction=True,
            dynamic_draft_enabled=True,
            _last_step_confidence=torch.ones(2, device=DEVICE),
            _step_confidences=torch.ones(2, 3, device=DEVICE),
        )
        for name in ("sample_draft", "get_draft_top_tokens_and_confidence", "_store_step_confidence"):
            setattr(spec, name, getattr(DraftModelSpeculator, name).__get__(spec))
        step = torch.ones((), dtype=torch.int64, device=DEVICE)
        tokens = spec.sample_draft(torch.zeros(2, 8, device=DEVICE), None, None, None, None, step, None)
        results.append((tokens, spec._step_confidences))
    assert torch.equal(results[0][0], results[1][0])
    assert torch.equal(results[0][1], results[1][1])
    assert torch.equal(recorder.ids[:, 1, 0], results[0][0])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
    print("ALL DRAFT-STATS TESTS PASSED!")
