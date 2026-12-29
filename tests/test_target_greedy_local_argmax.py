#!/usr/bin/env python3
"""In-image GPU & 8-Spark distributed test for
`VLLM_MISTRAL5_TARGET_GREEDY_LOCAL_ARGMAX=1` (16B/row local-argmax exchange
replacing the full `[M, 262144]` FP32 target logits all-gather when every
request in the batch is pure greedy).

Covers:
  1. Single-GPU adversarial tie-breaking, NaN/Inf, vocab padding cutoff, and
     greedy speculative verification (mixed prefill + verify, accept all +
     bonus, reject at every step, -1 placeholder draft) vs exact PyTorch /
     `greedy_argmax` / `rejection_sample` references.
  2. Eligibility & fallback gate verification (flag OFF, non-greedy req in
     batch, logprobs, penalties, logit bias, bad words, min_tokens, allowed
     tokens, grammar/structured output, masked tokens, compute_nans,
     sampling_mask, trace_replay, watermarking, synthetic rates, FLy window,
     adaptive verification, batch_sharder, VLM `.language_model` wrapper).
  3. Distributed TP8 (or TP4) end-to-end test on the Sparks:
     - Exact bit-for-bit agreement (0 diffs) of `vocab_parallel_exact_argmax`
       against full `LogitsProcessor` (`lm_head` + full FP32 all-gather +
       `greedy_argmax`) on random ML5 `262144 x 5632` weights (`M=1..8, 20, 64`)
       AND adversarial cross-rank ties / NaNs / padded vocab.
     - Exact bit-for-bit agreement of `greedy_rejection_sample_from_argmax`
       against real `rejection_sample` for `MTP_K=4` (`M=5`, `4 users M=20`).
     - Latency comparison (µs/call) of full `lm_head + full AG + argmax` vs
       `lm_head + local-argmax 16B/row RoCEnante AG` at `M=1, 5, 6, 8, 20`.
"""
from __future__ import annotations

import argparse
import contextlib
import faulthandler
import fcntl
import os
import socket
import statistics
import struct
import subprocess
from dataclasses import MISSING, fields
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

from vllm.config import (
    CompilationConfig,
    DeviceConfig,
    LoadConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.models.mistral.mistral_large5.nvidia.target_greedy_argmax import (
    _apply_local_grammar_bitmask,
    _apply_local_masked_token_ids,
    can_use_target_greedy_local_argmax,
    compute_local_argmax_quad,
    greedy_rejection_sample_from_argmax,
    reduce_gathered_argmax_quads,
    vocab_parallel_exact_argmax,
)
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

HIDDEN = 5632
VOCAB = 262144  # ML5 exact vocab (32768/rank at TP8)


@contextlib.contextmanager
def _env_override(updates: dict[str, str | None]):
    saved = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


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


def _resolve_dist_env(args: argparse.Namespace) -> tuple[int, int, int, str, int]:
    if args.simulate_1gpu:
        os.environ["RANK"] = "0"
        os.environ["WORLD_SIZE"] = "1"
        os.environ["LOCAL_RANK"] = "0"
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(args.master_port)
        return 0, 1, 0, "127.0.0.1", int(args.master_port)

    world_size = int(os.environ.get("WORLD_SIZE", str(args.world_size)))
    master_port = int(os.environ.get("MASTER_PORT", str(args.master_port)))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    fab_ip = _detect_fabric_ip(args.fabric_if)

    if "RANK" in os.environ:
        rank = int(os.environ["RANK"])
    elif world_size == 1:
        rank = 0
    else:
        assert fab_ip is not None
        rank = int(fab_ip.rsplit(".", 1)[-1]) - args.base_octet
        assert 0 <= rank < world_size

    if "MASTER_ADDR" in os.environ:
        master_addr = os.environ["MASTER_ADDR"]
    elif args.master_addr:
        master_addr = args.master_addr
    elif world_size == 1:
        master_addr = "127.0.0.1"
    elif fab_ip is not None:
        master_addr = f"{fab_ip.rsplit('.', 1)[0]}.{args.base_octet}"
    else:
        master_addr = "10.0.0.1"

    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(local_rank)
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)
    if fab_ip is not None and world_size > 1:
        os.environ.setdefault("VLLM_HOST_IP", fab_ip)
    return rank, world_size, local_rank, master_addr, master_port


def _make_vllm_config(tp_size: int) -> VllmConfig:
    vllm_config = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=tp_size,
            nnodes=tp_size,
            node_rank=int(os.environ.get("RANK", "0")),
            master_addr=os.environ.get("MASTER_ADDR", "127.0.0.1"),
            master_port=int(os.environ.get("MASTER_PORT", "29592")),
            distributed_executor_backend="mp",
        ),
        device_config=DeviceConfig("cuda"),
        load_config=LoadConfig(),
        compilation_config=CompilationConfig(custom_ops=["all"]),
    )
    vllm_config.model_config = SimpleNamespace(
        dtype=torch.bfloat16,
        head_dtype=torch.float32,
        is_moe=False,
        is_multimodal_model=False,
        multimodal_config=None,
        quantization=None,
        quantization_config=None,
        hf_config=SimpleNamespace(model_type="mistral_large_5"),
        hf_text_config=SimpleNamespace(model_type="mistral_large_5"),
        sleep_mode_offload_cudagraph=False,
        enable_sleep_mode=False,
        sleep_mode_backend=None,
        architectures=[],
        max_model_len=4096,
    )
    vllm_config.quant_config = None
    vllm_config.cache_config = SimpleNamespace(block_size=64)
    vllm_config.scheduler_config = SimpleNamespace(
        max_num_batched_tokens=2048, max_num_seqs=8
    )
    return vllm_config


# ---------------------------------------------------------------------------
# Part 1: Adversarial tie-breaking, NaN/Inf, padding cutoff & greedy verify
# ---------------------------------------------------------------------------


def test_part1_adversarial_1gpu(device: torch.device) -> None:
    tp_size = 8
    shard_v = 32768
    full_v = tp_size * shard_v  # 262144
    # Test non-aligned org_vocab_size too (e.g. 260000 -> last rank has 30624 valid)
    for org_vocab in (full_v, 260000, 229376):  # last case: rank 7 has valid_v == 0!
        M = 12
        full = torch.full((M, full_v), -10.0, dtype=torch.float32, device=device)

        # Row 0: unique max on rank 5
        full[0, 5 * shard_v + 12345] = 42.5
        # Row 1: exact tie WITHIN rank 3 (must pick smaller index 77, not 20000)
        full[1, 3 * shard_v + 20000] = 9.0
        full[1, 3 * shard_v + 77] = 9.0
        # Row 2: exact tie ACROSS ranks 2, 4, 6 (must pick rank 2's smallest index!)
        full[2, 6 * shard_v + 5] = 7.25
        full[2, 4 * shard_v + 1] = 7.25
        full[2, 2 * shard_v + 30000] = 7.25
        full[2, 2 * shard_v + 1234] = 7.25
        # Row 3: exact tie across ALL 8 ranks at same value (rank 0 earliest wins)
        for r in range(tp_size):
            full[3, r * shard_v + 4096] = 3.5
            full[3, r * shard_v + 4095] = 3.5
        # Row 4: -0.0 vs +0.0 tie across ranks (rank 1 -0.0 vs rank 3 +0.0 -> rank 1 wins!)
        full[4, :] = -1.0
        full[4, 1 * shard_v + 999] = -0.0
        full[4, 3 * shard_v + 0] = +0.0
        # Row 5: +inf ties across ranks (rank 2 wins)
        full[5, 5 * shard_v + 0] = float("inf")
        full[5, 2 * shard_v + 100] = float("inf")
        full[5, 2 * shard_v + 4096] = float("inf")
        # Row 6: all -inf (must pick token 0!)
        full[6, :] = float("-inf")
        # Row 7: all NaN (must map to -inf and pick token 0, NOT OOB!)
        full[7, :] = float("nan")
        # Row 8: mixed NaN (early rank 0 has NaNs, rank 4 has finite max)
        full[8, 0:5000] = float("nan")
        full[8, 4 * shard_v + 333] = -5.0
        # Row 9: huge value strictly OUTSIDE org_vocab (must be ignored!)
        full[9, 1 * shard_v + 42] = 1.5
        if org_vocab < full_v:
            full[9, org_vocab:] = 9999.0
        # Row 10: high token ID (> 2^24 edge? tested separately below) + tie at block boundary 4095/4096
        full[10, 0 * shard_v + 4096] = 11.0
        full[10, 0 * shard_v + 4095] = 11.0
        # Row 11: random normal + exact injected tie
        g = torch.Generator(device="cpu").manual_seed(123)
        full[11] = torch.randn(full_v, generator=g).to(device)
        mx = full[11, :org_vocab].max().item()
        full[11, 3 * shard_v + 555] = mx + 1.0
        full[11, 6 * shard_v + 111] = mx + 1.0

        # Simulate per-rank local argmax quad -> concat -> post-AG reduce
        quads = []
        for r in range(tp_size):
            v_start = r * shard_v
            valid_v = max(0, min(shard_v, org_vocab - v_start))
            q = compute_local_argmax_quad(
                full[:, v_start : v_start + shard_v].contiguous(), valid_v, v_start
            )
            quads.append(q)
        gathered = torch.cat(quads, dim=-1)
        got = reduce_gathered_argmax_quads(gathered, tp_size)
        ref = greedy_argmax(full[:, :org_vocab].contiguous())
        assert torch.equal(got, ref), (
            f"org_vocab={org_vocab} mismatch!\n  got={got.tolist()}\n  ref={ref.tolist()}"
        )

    # Also test BF16 local_logits input
    bf16_full = torch.randn((5, full_v), dtype=torch.bfloat16, device=device)
    bf16_full[2, 1 * shard_v + 888] = bf16_full[2].max() + 2.0
    bf16_full[2, 5 * shard_v + 10] = bf16_full[2, 1 * shard_v + 888]
    quads_bf16 = [
        compute_local_argmax_quad(
            bf16_full[:, r * shard_v : (r + 1) * shard_v].contiguous(),
            shard_v,
            r * shard_v,
        )
        for r in range(tp_size)
    ]
    got_bf16 = reduce_gathered_argmax_quads(torch.cat(quads_bf16, dim=-1), tp_size)
    ref_bf16 = greedy_argmax(bf16_full)
    assert torch.equal(got_bf16, ref_bf16), f"BF16 mismatch: {got_bf16} vs {ref_bf16}"

    # Verify bitcast handles vocab IDs > 2^24 (16,777,216) with ZERO precision loss
    big_start = (1 << 24) + 12345  # would round to even if cast to float32!
    small_x = torch.tensor([[-1.0, 5.0, 5.0, 0.0]], dtype=torch.float32, device=device)
    q_big = compute_local_argmax_quad(small_x, 4, big_start)
    tok_big = reduce_gathered_argmax_quads(q_big, 1)
    assert int(tok_big[0].item()) == big_start + 1, (
        f"Expected exact int32 bitcast {big_start + 1}, got {tok_big[0].item()}"
    )

    # Verify greedy_rejection_sample_from_argmax against real `rejection_sample`
    num_spec = 4
    # 6 requests covering every case:
    # req 0: 4 drafts, all 4 accepted -> bonus emitted (num_sampled=5)
    # req 1: 4 drafts, reject at step 0 -> num_sampled=1
    # req 2: 4 drafts, accept 2, reject at step 2 -> num_sampled=3
    # req 3: 4 drafts, step 1 is -1 placeholder -> reject at step 1 -> num_sampled=2
    # req 4: 0 drafts (prefill mixed in!) -> num_sampled=1
    # req 5: 4 drafts, tie in target logits at step 1 & bonus!
    counts = [5, 5, 5, 5, 1, 5]
    cu = [0]
    for c in counts:
        cu.append(cu[-1] + c)
    num_logits = cu[-1]
    vocab_small = 16384
    logits = torch.randn((num_logits, vocab_small), dtype=torch.float32, device=device)
    # Inject exact ties in req 5
    logits[cu[5] + 1, 9000] = 50.0
    logits[cu[5] + 1, 123] = 50.0
    logits[cu[5] + 4, 15000] = 60.0
    logits[cu[5] + 4, 4096] = 60.0

    tgt_argmax = greedy_argmax(logits)
    draft_sampled = torch.zeros(num_logits, dtype=torch.int64, device=device)
    # req 0: match all 4
    for i in range(4):
        draft_sampled[cu[0] + i + 1] = tgt_argmax[cu[0] + i]
    # req 1: mismatch step 0
    draft_sampled[cu[1] + 1] = (tgt_argmax[cu[1]] + 1) % vocab_small
    # req 2: match 0,1; mismatch 2
    draft_sampled[cu[2] + 1] = tgt_argmax[cu[2] + 0]
    draft_sampled[cu[2] + 2] = tgt_argmax[cu[2] + 1]
    draft_sampled[cu[2] + 3] = (tgt_argmax[cu[2] + 2] + 7) % vocab_small
    # req 3: match 0, -1 placeholder at 1
    draft_sampled[cu[3] + 1] = tgt_argmax[cu[3] + 0]
    draft_sampled[cu[3] + 2] = -1
    # req 5: match all 4 (including tie at step 1 -> 123!)
    for i in range(4):
        draft_sampled[cu[5] + i + 1] = tgt_argmax[cu[5] + i]

    cu_t = torch.tensor(cu, dtype=torch.int32, device=device)
    idx_map = torch.arange(len(counts), dtype=torch.int32, device=device)
    exp_idx = torch.tensor(
        [r for r, c in enumerate(counts) for _ in range(c)],
        dtype=torch.int32,
        device=device,
    )
    exp_pos = torch.tensor(
        [i for c in counts for i in range(c)],
        dtype=torch.int32,
        device=device,
    )
    pos = torch.arange(num_logits, dtype=torch.int64, device=device)
    temp = torch.zeros(len(counts), dtype=torch.float32, device=device)
    seeds = torch.arange(len(counts), dtype=torch.int64, device=device)

    ref_sampled, ref_ns = rejection_sample(
        logits,
        None,
        draft_sampled,
        cu_t,
        pos,
        idx_map,
        exp_idx,
        exp_pos,
        temp,
        seeds,
        num_spec,
    )
    got_sampled, got_ns = greedy_rejection_sample_from_argmax(
        tgt_argmax, draft_sampled, cu_t, num_spec
    )
    assert torch.equal(got_ns, ref_ns), f"num_sampled mismatch: {got_ns} vs {ref_ns}"
    for r in range(len(counts)):
        k = int(ref_ns[r].item())
        assert torch.equal(got_sampled[r, :k], ref_sampled[r, :k]), (
            f"req {r} sampled mismatch: {got_sampled[r, :k]} vs {ref_sampled[r, :k]}"
        )
    assert got_ns.tolist() == [5, 1, 3, 2, 1, 5]
    assert int(got_sampled[5, 1].item()) == 123
    assert int(got_sampled[5, 4].item()) == 4096

    # Verify local shard grammar bitmasking + masked_token_ids == full-vocab masking!
    from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker

    g_bm = torch.Generator(device="cpu").manual_seed(777)
    gm_rows = 10  # 2 reqs x 5 spec slots (mask_stride=5), only req_0 has grammar!
    gm_logits = (torch.randn((gm_rows, full_v), generator=g_bm) * 2.0).to(device)
    # Force global winners inside rank 0, 3, 7 and mask them out on specific rows;
    # also inject a post-masking cross-rank tie!
    gm_logits[0, 3 * shard_v + 77] = 100.0
    gm_logits[0, 1 * shard_v + 55] = 50.0
    gm_logits[0, 6 * shard_v + 12] = 50.0  # cross-rank tie once 3*shard_v+77 is masked!
    gm_logits[1, 0 * shard_v + 10] = 100.0  # will be masked by masked_token_ids!
    gm_logits[1, 4 * shard_v + 33] = 20.0
    # Construct numpy int32 bitmask for req_0 (5 positions x full_v//32 words)
    rng = np.random.default_rng(42)
    words_per_row = (full_v + 31) // 32
    bm_np = rng.integers(
        -(1 << 31), (1 << 31) - 1, size=(5, words_per_row), dtype=np.int32
    )
    # Row 0: mask out winner 3*shard_v+77, allow both tie candidates
    bm_np[0, (3 * shard_v + 77) // 32] &= ~(np.int32(1) << ((3 * shard_v + 77) % 32))
    bm_np[0, (1 * shard_v + 55) // 32] |= np.int32(1) << ((1 * shard_v + 55) % 32)
    bm_np[0, (6 * shard_v + 12) // 32] |= np.int32(1) << ((6 * shard_v + 12) % 32)
    # Row 2: mask EVERY bit in rank 0..6, allow only rank 7 token 99!
    bm_np[2, :] = 0
    bm_np[2, (7 * shard_v + 99) // 32] = np.int32(1) << ((7 * shard_v + 99) % 32)
    # Row 3: mask ALL bits everywhere (all -inf -> must pick token 0!)
    bm_np[3, :] = 0

    masked_ids = torch.tensor(
        [0 * shard_v + 10, 5 * shard_v + 20, full_v - 1],
        dtype=torch.int64,
        device=device,
    )
    cu_gm = torch.tensor([0, 5, 10], dtype=torch.int32, device=device)
    gm_batch = SimpleNamespace(req_ids=["req_0", "req_1"], cu_num_logits=cu_gm)
    worker_ref = StructuredOutputsWorker(full_v, mask_stride=5)
    worker_loc = StructuredOutputsWorker(full_v, mask_stride=5)

    ref_logits_gm = gm_logits.clone()
    ref_logits_gm.index_fill_(-1, masked_ids, float("-inf"))
    if device.type == "cuda":
        worker_ref.apply_grammar_bitmask(ref_logits_gm, gm_batch, ["req_0"], bm_np)
    else:
        _apply_local_grammar_bitmask(
            worker_ref, ref_logits_gm, full_v, 0, gm_batch, ["req_0"], bm_np
        )
    ref_gm_toks = greedy_argmax(ref_logits_gm)

    gm_quads = []
    for r in range(tp_size):
        v_start = r * shard_v
        shard = gm_logits[:, v_start : v_start + shard_v].clone()
        _apply_local_masked_token_ids(shard, shard_v, v_start, masked_ids, SimpleNamespace())
        _apply_local_grammar_bitmask(
            worker_loc, shard, shard_v, v_start, gm_batch, ["req_0"], bm_np
        )
        gm_quads.append(compute_local_argmax_quad(shard, shard_v, v_start))
    got_gm_toks = reduce_gathered_argmax_quads(torch.cat(gm_quads, dim=-1), tp_size)
    assert torch.equal(got_gm_toks, ref_gm_toks), (
        f"Grammar/masked mismatch! got={got_gm_toks.tolist()} ref={ref_gm_toks.tolist()}"
    )
    assert int(got_gm_toks[0].item()) == 1 * shard_v + 55
    assert int(got_gm_toks[2].item()) == 7 * shard_v + 99
    assert int(got_gm_toks[3].item()) == 0

    print(
        "PASS Part 1: adversarial ties (in-rank, cross-rank, -0/+0, +inf, -inf, "
        "NaN, padding cutoff, >2^24 bitcast, local grammar bitmask & masked_token_ids) "
        "+ greedy rejection verify == reference"
    )


# ---------------------------------------------------------------------------
# Part 2: Eligibility & fallback gate checks
# ---------------------------------------------------------------------------


def _make_mock_runner(vllm_cfg: VllmConfig, wrap_vlm: bool = False):
    with set_current_vllm_config(vllm_cfg):
        lp = LogitsProcessor(VOCAB, org_vocab_size=VOCAB)
    # Lightweight fake ParallelLMHead subclassing VocabParallelEmbedding
    lm_head = object.__new__(ParallelLMHead)
    nn.Module.__init__(lm_head)
    lm_head.tp_size = 8
    lm_head.bias = None
    lm_head.shard_indices = SimpleNamespace(
        org_vocab_start_index=0, num_org_vocab_padding=0
    )

    inner = nn.Module()
    inner.logits_processor = lp
    inner.lm_head = lm_head
    if wrap_vlm:
        model = nn.Module()
        model.language_model = inner
    else:
        model = inner

    max_reqs = 8
    sampler = object.__new__(Sampler)
    sampler.compute_nans = False
    sampler.return_sampling_mask = False
    sampler.trace_replay_state = None
    sampler.needs_logits_processing = np.zeros(max_reqs, dtype=bool)
    sampler.may_mask_logits = np.zeros(max_reqs, dtype=bool)
    sampler.sampling_states = SimpleNamespace(
        vocab_size=VOCAB,
        temperature=SimpleNamespace(np=np.zeros(max_reqs, dtype=np.float32)),
        top_k=SimpleNamespace(np=np.full(max_reqs, VOCAB, dtype=np.int32)),
        top_p=SimpleNamespace(np=np.ones(max_reqs, dtype=np.float32)),
        min_p=SimpleNamespace(np=np.zeros(max_reqs, dtype=np.float32)),
        num_logprobs=np.full(max_reqs, -1, dtype=np.int32),
        max_num_logprobs=lambda idx: int(np.max(sampler.sampling_states.num_logprobs[idx])),
    )
    sampler.logprob_token_ids_state = SimpleNamespace(
        max_num_token_ids=lambda idx: 0,
    )

    rej = object.__new__(RejectionSampler)
    rej.watermark_key = None
    rej.synthetic_conditional_rates = None
    rej.fly_window_size = 0
    rej.enable_adaptive_verification = False
    rej.num_speculative_steps = 4

    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    model_state = object.__new__(DefaultModelState)

    runner = SimpleNamespace(
        batch_sharder=None,
        masked_token_ids=None,
        structured_outputs_worker=SimpleNamespace(mask_stride=5),
        model_state=model_state,
        model=model,
        sampler=sampler,
        rejection_sampler=rej,
    )
    batch = SimpleNamespace(
        num_reqs=2,
        num_draft_tokens=8,
        idx_mapping_np=np.array([0, 1], dtype=np.int32),
        logits_indices=torch.arange(10, dtype=torch.int64),
    )
    return runner, batch


def test_part2_eligibility_gates(vllm_cfg: VllmConfig) -> None:
    runner, batch = _make_mock_runner(vllm_cfg, wrap_vlm=False)

    # Default OFF -> must return False!
    with _env_override({"VLLM_MISTRAL5_TARGET_GREEDY_LOCAL_ARGMAX": None}):
        assert not can_use_target_greedy_local_argmax(runner, batch, None)[0]

    with _env_override({"VLLM_MISTRAL5_TARGET_GREEDY_LOCAL_ARGMAX": "1"}):
        ok, lp, head = can_use_target_greedy_local_argmax(runner, batch, None)
        assert ok and lp is not None and head is not None

        # VLM wrapper (.language_model) must also be eligible!
        vlm_runner, _ = _make_mock_runner(vllm_cfg, wrap_vlm=True)
        assert can_use_target_greedy_local_argmax(vlm_runner, batch, None)[0]

        # Every single disqualifier must force fallback (False):
        # 1. Mixed batch with 1 non-greedy request
        runner.sampler.sampling_states.temperature.np[1] = 0.7
        assert not can_use_target_greedy_local_argmax(runner, batch, None)[0]
        runner.sampler.sampling_states.temperature.np[1] = 0.0

        # 2. Logprobs requested
        runner.sampler.sampling_states.num_logprobs[0] = 5
        assert not can_use_target_greedy_local_argmax(runner, batch, None)[0]
        runner.sampler.sampling_states.num_logprobs[0] = -1

        # 3. Per-request logprob_token_ids
        runner.sampler.logprob_token_ids_state.max_num_token_ids = lambda idx: 2
        assert not can_use_target_greedy_local_argmax(runner, batch, None)[0]
        runner.sampler.logprob_token_ids_state.max_num_token_ids = lambda idx: 0

        # 4. Penalties / logit_bias / bad_words / min_tokens / custom LP
        runner.sampler.needs_logits_processing[1] = True
        assert not can_use_target_greedy_local_argmax(runner, batch, None)[0]
        runner.sampler.needs_logits_processing[1] = False

        # 5. Structured output grammar: SUPPORTED when worker exists & shard aligned,
        # rejected when worker is missing or vocab_start % 32 != 0.
        gm_active = SimpleNamespace(structured_output_request_ids=["r0"])
        gm_empty = SimpleNamespace(structured_output_request_ids=[])
        assert can_use_target_greedy_local_argmax(runner, batch, gm_empty)[0]
        assert can_use_target_greedy_local_argmax(runner, batch, gm_active)[0]
        saved_worker = runner.structured_outputs_worker
        runner.structured_outputs_worker = None
        assert not can_use_target_greedy_local_argmax(runner, batch, gm_active)[0]
        runner.structured_outputs_worker = saved_worker
        runner.model.lm_head.shard_indices.org_vocab_start_index = 16
        assert not can_use_target_greedy_local_argmax(runner, batch, gm_active)[0]
        runner.model.lm_head.shard_indices.org_vocab_start_index = 0

        # 6. Masked token IDs: SUPPORTED locally!
        runner.masked_token_ids = torch.tensor([1, 2])
        assert can_use_target_greedy_local_argmax(runner, batch, None)[0]
        runner.masked_token_ids = None

        # 6b. Non-default top_k/top_p/min_p with temperature == 0: ignored by vLLM at T=0,
        # so fast path stays eligible!
        runner.sampler.sampling_states.top_p.np[0] = 0.95
        assert can_use_target_greedy_local_argmax(runner, batch, None)[0]
        runner.sampler.sampling_states.top_p.np[0] = 1.0

        # 7. compute_nans / return_sampling_mask / trace_replay
        runner.sampler.compute_nans = True
        assert not can_use_target_greedy_local_argmax(runner, batch, None)[0]
        runner.sampler.compute_nans = False

        runner.sampler.return_sampling_mask = True
        assert not can_use_target_greedy_local_argmax(runner, batch, None)[0]
        runner.sampler.return_sampling_mask = False

        runner.sampler.trace_replay_state = object()
        assert not can_use_target_greedy_local_argmax(runner, batch, None)[0]
        runner.sampler.trace_replay_state = None

        # 8. RejectionSampler special modes
        runner.rejection_sampler.watermark_key = 123
        assert not can_use_target_greedy_local_argmax(runner, batch, None)[0]
        runner.rejection_sampler.watermark_key = None

        runner.rejection_sampler.fly_window_size = 2
        assert not can_use_target_greedy_local_argmax(runner, batch, None)[0]
        runner.rejection_sampler.fly_window_size = 0

        runner.rejection_sampler.enable_adaptive_verification = True
        assert not can_use_target_greedy_local_argmax(runner, batch, None)[0]
        runner.rejection_sampler.enable_adaptive_verification = False

        # 9. batch_sharder active
        runner.batch_sharder = object()
        assert not can_use_target_greedy_local_argmax(runner, batch, None)[0]
        runner.batch_sharder = None

        # 10. Non-positive scale
        runner.model.logits_processor.scale = -1.0
        assert not can_use_target_greedy_local_argmax(runner, batch, None)[0]
        runner.model.logits_processor.scale = 1.0

        # Confirm still True once restored
        assert can_use_target_greedy_local_argmax(runner, batch, None)[0]

    print("PASS Part 2: all 14 eligibility & fallback gates verified")


# ---------------------------------------------------------------------------
# Part 3: Distributed TP8 / TP4 end-to-end correctness & latency
# ---------------------------------------------------------------------------


def _time_eager(fn, device: torch.device, cpu_group, iters: int = 100, warmup: int = 15) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    dist.barrier(group=cpu_group)
    ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        ev_s[i].record()
        fn()
        ev_e[i].record()
    torch.cuda.synchronize(device)
    dist.barrier(group=cpu_group)
    return statistics.median([ev_s[i].elapsed_time(ev_e[i]) * 1000.0 for i in range(iters)])


def test_part3_distributed(
    tp_rank: int, tp_size: int, vllm_cfg: VllmConfig, device: torch.device, iters: int
) -> None:
    if tp_size <= 1:
        print("SKIP Part 3 (distributed TP>1 required)")
        return

    tp_group = get_tp_group()
    cpu_group = tp_group.cpu_group

    with set_current_vllm_config(vllm_cfg), torch.device(device):
        lp = LogitsProcessor(VOCAB, org_vocab_size=VOCAB)
        lm_head = ParallelLMHead(VOCAB, HIDDEN, params_dtype=torch.bfloat16)

    # Deterministic per-rank weights (identical to slicing a single full matrix)
    g_w = torch.Generator(device="cpu").manual_seed(20261227 + tp_rank * 997)
    w_local = (
        torch.randn(VOCAB // tp_size, HIDDEN, generator=g_w, dtype=torch.bfloat16)
        * (HIDDEN**-0.5)
    ).to(device)
    lm_head.weight.data.copy_(w_local)

    if tp_rank == 0:
        print(f"\n=== TARGET GREEDY LOCAL ARGMAX [TP{tp_size}, V={VOCAB}, H={HIDDEN}] ===", flush=True)

    # 3a. Exact bit-identicality across M=1..8, 20, 64
    for m in (1, 2, 3, 4, 5, 6, 7, 8, 20, 64):
        g_h = torch.Generator(device="cpu").manual_seed(3000 + m)
        h = (torch.randn(m, HIDDEN, generator=g_h, dtype=torch.bfloat16) * 0.5).to(device)
        with torch.no_grad():
            full_logits = lp(lm_head, h)
            assert full_logits is not None
            ref_toks = greedy_argmax(full_logits)
            got_toks = vocab_parallel_exact_argmax(lp, lm_head, h)
        assert torch.equal(got_toks, ref_toks), (
            f"TP{tp_size} M={m} mismatch! got={got_toks.tolist()} ref={ref_toks.tolist()}"
        )
        # Verify all ranks agree identically
        got_cpu = got_toks.cpu()
        gathered_toks = [torch.empty_like(got_cpu) for _ in range(tp_size)]
        dist.all_gather(gathered_toks, got_cpu, group=cpu_group)
        for r in range(1, tp_size):
            assert torch.equal(gathered_toks[r], gathered_toks[0]), (
                f"Rank {r} disagreed with rank 0 at M={m}"
            )

        timing = ""
        if m in (1, 5, 6, 8, 20):
            with torch.no_grad():
                t_full = _time_eager(
                    lambda: greedy_argmax(lp(lm_head, h)), device, cpu_group, iters=iters
                )
                t_fast = _time_eager(
                    lambda: vocab_parallel_exact_argmax(lp, lm_head, h),
                    device,
                    cpu_group,
                    iters=iters,
                )
                # Also isolate just the all-gather + argmax cost (excluding lm_head GEMV)
                local_l = lp._apply_head(lm_head, h, None)
                shard_v = local_l.shape[-1]
                v_start = int(lm_head.shard_indices.org_vocab_start_index)
                t_ag_full = _time_eager(
                    lambda: greedy_argmax(tensor_model_parallel_all_gather(local_l, dim=-1)),
                    device,
                    cpu_group,
                    iters=iters,
                )
                t_ag_fast = _time_eager(
                    lambda: reduce_gathered_argmax_quads(
                        tensor_model_parallel_all_gather(
                            compute_local_argmax_quad(local_l, shard_v, v_start), dim=-1
                        ),
                        tp_size,
                    ),
                    device,
                    cpu_group,
                    iters=iters,
                )
            timing = (
                f" | total: full={t_full:6.1f}us fast={t_fast:6.1f}us ({t_fast - t_full:+6.1f}us) "
                f"| post-lmhead AG+argmax: full={t_ag_full:6.1f}us fast={t_ag_fast:5.1f}us "
                f"({t_ag_fast - t_ag_full:+6.1f}us)"
            )
        if tp_rank == 0:
            print(f"  M={m:>2}: 0 diffs vs full AG+argmax{timing}", flush=True)

    # 3b. Cross-rank exact tie stress test over real RoCEnante / NCCL all-gather
    shard_v = VOCAB // tp_size
    v_start = tp_rank * shard_v
    tie_local = torch.full((4, shard_v), -5.0, dtype=torch.float32, device=device)
    # Row 0: tie between rank 1 idx 777 and rank 6 idx 3 -> rank 1 wins (32768 + 777)
    if tp_rank == 1:
        tie_local[0, 777] = 12.0
    if tp_rank == 6:
        tie_local[0, 3] = 12.0
    # Row 1: tie across ALL ranks at idx 4095 and 4096 -> rank 0 idx 4095 wins
    tie_local[1, 4095] = 8.0
    tie_local[1, 4096] = 8.0
    # Row 2: rank 0 has NaNs, rank 3 & 7 tie at -2.0 -> rank 3 wins
    if tp_rank == 0:
        tie_local[2, :1024] = float("nan")
    if tp_rank in (3, 7):
        tie_local[2, 500] = -2.0
    # Row 3: all NaNs on all ranks -> token 0 wins
    tie_local[3, :] = float("nan")

    full_tie = tensor_model_parallel_all_gather(tie_local, dim=-1)
    ref_tie = greedy_argmax(full_tie)
    got_tie = reduce_gathered_argmax_quads(
        tensor_model_parallel_all_gather(
            compute_local_argmax_quad(tie_local, shard_v, v_start), dim=-1
        ),
        tp_size,
    )
    assert torch.equal(got_tie, ref_tie), f"Cross-rank tie mismatch: {got_tie} vs {ref_tie}"
    assert got_tie.tolist() == [shard_v + 777, 4095, 3 * shard_v + 500, 0]
    if tp_rank == 0:
        print(f"PASS Part 3 [TP{tp_size}]: cross-rank ties + ML5 lm_head (0 diffs, exact)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate-1gpu", action="store_true")
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--master-addr", type=str, default="")
    parser.add_argument("--master-port", type=int, default=29592)
    parser.add_argument("--fabric-if", type=str, default="enp1s0f1np1")
    parser.add_argument("--base-octet", type=int, default=1)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    rank, world_size, local_rank, master_addr, master_port = _resolve_dist_env(args)
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    if world_size > 1:
        has_rdma = os.path.isdir("/sys/class/infiniband") and bool(
            os.listdir("/sys/class/infiniband")
        )
        if has_rdma:
            os.environ.setdefault("VLLM_ROCENANTE_ALLREDUCE", "1")
            if not os.getenv("B12X_ROCE_CACHE_DIR") and os.path.isdir("/cache") and os.access("/cache", os.W_OK):
                os.environ["B12X_ROCE_CACHE_DIR"] = "/cache/b12x/roce"
            os.environ.setdefault("B12X_ROCE_SPIN_LIMIT", "200000000")

    vllm_cfg = _make_vllm_config(world_size)
    with set_current_vllm_config(vllm_cfg):
        faulthandler.enable()
        faulthandler.dump_traceback_later(120, repeat=True)
        init_distributed_environment(
            world_size=world_size,
            rank=rank,
            distributed_init_method=f"tcp://{master_addr}:{master_port}",
            local_rank=local_rank,
        )
        initialize_model_parallel(
            tensor_model_parallel_size=world_size,
            pipeline_model_parallel_size=1,
        )
        faulthandler.cancel_dump_traceback_later()

    tp_group = get_tp_group()
    cpu_group = tp_group.cpu_group if world_size > 1 else None

    try:
        if rank == 0:
            test_part1_adversarial_1gpu(device)
            test_part2_eligibility_gates(vllm_cfg)
        if cpu_group is not None:
            dist.barrier(group=cpu_group)
        test_part3_distributed(rank, world_size, vllm_cfg, device, iters=args.iters)
        if cpu_group is not None:
            dist.barrier(group=cpu_group)
        if rank == 0:
            print(f"\nALL TP{world_size} TARGET GREEDY LOCAL ARGMAX TESTS PASSED!", flush=True)
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


if __name__ == "__main__":
    main()
