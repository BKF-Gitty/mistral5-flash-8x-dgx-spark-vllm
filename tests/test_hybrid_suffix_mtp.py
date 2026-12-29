"""Unit tests for the opt-in Hybrid Suffix + MTP gate (VLLM_MISTRAL5_HYBRID_SUFFIX).

CPU structural, AST, and algorithm-reference checks always run locally.
GPU/Triton and CUDA-graph IF-node checks execute when PyTorch+CUDA+Triton are present.
"""

from __future__ import annotations

import ast
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OVERLAY_ROOT = os.path.join(REPO_ROOT, "overlay")

HYBRID_SUFFIX_PATH = os.path.join(
    OVERLAY_ROOT, "vllm/v1/worker/gpu/spec_decode/hybrid_suffix.py"
)
SPECULATOR_PATH = os.path.join(
    OVERLAY_ROOT, "vllm/v1/worker/gpu/spec_decode/speculator.py"
)
AR_SPECULATOR_PATH = os.path.join(
    OVERLAY_ROOT, "vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py"
)
TDAR_SPECULATOR_PATH = os.path.join(
    OVERLAY_ROOT,
    "vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py",
)
MODEL_RUNNER_PATH = os.path.join(
    OVERLAY_ROOT, "vllm/v1/worker/gpu/model_runner.py"
)


def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _ref_hybrid_suffix_match(
    sequences: list[list[int]],
    num_sampled: list[int],
    *,
    num_spec_steps: int,
    max_model_len: int,
    min_match: int = 4,
    min_draft: int = 2,
    max_depth: int = 32,
    block: int = 512,
) -> tuple[bool, bool, list[list[int]]]:
    """Exact Python reference mirroring _hybrid_suffix_scan_kernel + select."""
    lp1 = max_model_len + 1
    drafts: list[list[int]] = []
    all_hit = len(sequences) > 0

    for row, ns in zip(sequences, num_sampled):
        seq_len = len(row)
        max_pos = seq_len - min_draft
        if ns <= 0 or seq_len < min_match + min_draft:
            all_hit = False
            drafts.append([-1] * num_spec_steps)
            continue

        block_bests: list[int] = []
        active_n_blocks = max(1, (max_pos + block) // block)
        for blk in range(active_n_blocks):
            blk_best = 0
            start = blk * block
            end = min(start + block, max_pos + 1)
            for pos in range(max(min_match, start), end):
                mlen = 0
                for t in range(max_depth):
                    tail_pos = seq_len - 1 - t
                    src_pos = pos - 1 - t
                    if tail_pos < 0 or src_pos < 0:
                        break
                    if row[src_pos] != row[tail_pos]:
                        break
                    mlen += 1
                if mlen >= min_match:
                    score = mlen * lp1 + pos
                    if score > blk_best:
                        blk_best = score
            block_bests.append(blk_best)

        best = max(block_bests, default=0)
        match_len = best // lp1
        pos = best % lp1
        row_hit = (
            best > 0
            and ns > 0
            and match_len >= min_match
            and min_match <= pos <= max_pos
        )
        all_hit = all_hit and row_hit
        if not row_hit:
            drafts.append([-1] * num_spec_steps)
        else:
            row_draft = [
                row[pos + k] if (pos + k) < seq_len else -1
                for k in range(num_spec_steps)
            ]
            drafts.append(row_draft)

    return all_hit, (not all_hit), drafts


def test_cpu_ast_and_default_off_invariants() -> None:
    for path in (
        HYBRID_SUFFIX_PATH,
        SPECULATOR_PATH,
        AR_SPECULATOR_PATH,
        TDAR_SPECULATOR_PATH,
        MODEL_RUNNER_PATH,
    ):
        ast.parse(_read_text(path), filename=path)

    spec_src = _read_text(SPECULATOR_PATH)
    spec_tree = ast.parse(spec_src)
    spec_cls = next(
        n
        for n in ast.walk(spec_tree)
        if isinstance(n, ast.ClassDef) and n.name == "DraftModelSpeculator"
    )
    init_fn = next(
        n
        for n in spec_cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    arg_names = [a.arg for a in init_fn.args.args]
    assert "req_states" in arg_names, f"Missing req_states in {arg_names}"
    assert (
        'os.environ.get("VLLM_MISTRAL5_HYBRID_SUFFIX", "0") == "1"' in spec_src
    )
    assert "HybridSuffixMatcher" in spec_src

    runner_src = _read_text(MODEL_RUNNER_PATH)
    assert (
        'os.environ.get("VLLM_MISTRAL5_HYBRID_SUFFIX", "0") == "1"'
        in runner_src
    )

    ar_src = _read_text(AR_SPECULATOR_PATH)
    ar_tree = ast.parse(ar_src)
    ar_init = next(
        n
        for n in ast.walk(ar_tree)
        if isinstance(n, ast.FunctionDef)
        and n.name == "__init__"
        and any("req_states" == a.arg for a in n.args.args)
    )
    assert ar_init is not None
    assert "self._hybrid_suffix_miss_step" in ar_src
    assert "_hybrid_suffix_apply_kernel" in ar_src
    assert "cg.begin_capture_to_if_node(self._hybrid_suffix_miss_step)" in ar_src
    # Regression guard for 0737d93: all per-step early-exit IF nodes must close
    # BEFORE `_ee_finalize_drafts_kernel` so trailing draft slots are masked to
    # -1 even when early exit stops at `k_act < num_speculative_steps`; only
    # the outer `miss_if_open` node closes after `_ee_finalize_drafts_kernel`.
    cond_fn_src = ar_src[ar_src.index("def _fused_conditional_multi_step_decode") :]
    step_close_idx = cond_fn_src.index("for _ in range(step_if_nodes):")
    finalize_idx = cond_fn_src.index("_ee_finalize_drafts_kernel[(1,)]")
    miss_close_idx = cond_fn_src.index("if miss_if_open:")
    assert step_close_idx < finalize_idx < miss_close_idx, (
        "step_if_nodes must close before _ee_finalize_drafts_kernel, and "
        "miss_if_open must close after it"
    )

    tdar_src = _read_text(TDAR_SPECULATOR_PATH)
    prefill_end_idx = tdar_src.index("self.on_prefill_end(num_reqs)")
    match_idx = tdar_src.index("self._hybrid_suffix_matcher.match(")
    early_exit_sync_idx = tdar_src.index("if self.syncfree_early_exit:")
    assert prefill_end_idx < match_idx < early_exit_sync_idx, (
        "MTP step-0 prefill must complete before hybrid suffix gating"
    )
    assert "bool(self._hybrid_suffix_hit_step.item())" in tdar_src


def test_cpu_reference_suffix_logic() -> None:
    # 1. Exact long match across BLOCK=512 boundary picks latest longest match.
    prefix = [100 + (i % 97) for i in range(600)]
    needle = [5001, 5002, 5003, 5004, 5005, 5006]
    # Earlier occurrence at pos=520 (len 4 match), fuller len-6 occurrence at 560.
    seq = list(prefix)
    seq[516:520] = needle[2:6]
    seq[520:525] = [901, 902, 903, 904, 905]
    seq[554:560] = needle
    seq[560:565] = [801, 802, 803, 804, 805]
    seq.extend([10, 11, 12] + needle)
    hit, miss, drafts = _ref_hybrid_suffix_match(
        [seq], [1], num_spec_steps=5, max_model_len=2048
    )
    assert hit and not miss
    assert drafts == [[801, 802, 803, 804, 805]], drafts

    # 2. Short self-overlapping dead-end repeat ending at seq_len - 1 (only 1
    # continuation token) must NOT shadow an earlier occurrence with >= min_draft
    # continuation tokens.
    seq_deadend = (
        [7001, 7001, 7001, 7001]
        + [31, 32, 33, 34, 35]
        + [99]
        + [7001, 7001, 7001, 7001, 7001]
    )
    hit, miss, drafts = _ref_hybrid_suffix_match(
        [seq_deadend], [1], num_spec_steps=5, max_model_len=2048, min_draft=2
    )
    assert hit and not miss
    assert drafts == [[31, 32, 33, 34, 35]], drafts

    # 3. Valid partial continuation (2 <= valid_len < K) pads trailing slots -1.
    seq_partial = [401, 402, 403, 404, 71, 72] + [401, 402, 403, 404]
    hit, miss, drafts = _ref_hybrid_suffix_match(
        [seq_partial], [1], num_spec_steps=5, max_model_len=2048, min_draft=2
    )
    assert hit and not miss
    assert drafts == [[71, 72, 401, 402, 403]], drafts
    seq_edge = [401, 402, 403, 404, 71] + [401, 402, 403]
    # Test valid_len=2 when match ends cleanly at seq_len - 2? Force unique tokens:
    seq_short = (
        [1, 2, 3, 4, 5, 6, 7]
        + [401, 402, 403, 404]
        + [71, 72]
        + [10, 11, 12, 13, 14]
    )
    seq_short = (
        [1, 2, 3]
        + [401, 402, 403, 404]
        + [91, 92]
        + [401, 402, 403, 404]
    )
    # pos=7 has seq_len=13, 13 - 7 = 6 -> [91, 92, 401, 402, 403]; if no repeat
    # after it: e.g. only 2 tokens exist after seq_len - 2 wait pos+k < seq_len
    # when pos=seq_len-2 never leaves more than 2 tokens!
    seq_tail2 = [11, 12, 13, 14] + [401, 402, 403, 404] + [999]
    hit2, _, drafts2 = _ref_hybrid_suffix_match(
        [seq_tail2], [1], num_spec_steps=5, max_model_len=2048, min_draft=2
    )
    assert not hit2 and drafts2 == [[-1, -1, -1, -1, -1]]
    seq_tail2b = [401, 402, 403, 404, 91, 92, 401, 402, 403, 404]
    # Here pos=4, valid_len=6 -> fills 5. To get valid_len=2 strictly, suffix length=4:
    # seq[pos : seq_len] includes suffix itself only if suffix is short, so
    # if seq = [401, 402, 403, 404, 91, 92] suffix=[3,4,91,92] doesn't repeat;
    # max valid_len=2 only happens if min_match + min_draft <= seq_len - pos < K,
    # e.g. K=8 and suffix=4: valid_len=6 -> trailing 2 are -1!
    hit_k8, _, drafts_k8 = _ref_hybrid_suffix_match(
        [seq_tail2b], [1], num_spec_steps=8, max_model_len=2048, min_draft=2
    )
    assert hit_k8 and drafts_k8 == [[91, 92, 401, 402, 403, 404, -1, -1]]

    # 4. Chunked prefill safety (num_sampled == 0) must miss cleanly.
    hit, miss, drafts = _ref_hybrid_suffix_match(
        [seq], [0], num_spec_steps=5, max_model_len=2048
    )
    assert not hit and miss and drafts == [[-1] * 5]

    # 5. Multi-request batch requires all active rows to hit.
    hit, miss, _ = _ref_hybrid_suffix_match(
        [seq, [1, 2, 3, 4, 5, 6]], [1, 1], num_spec_steps=5, max_model_len=2048
    )
    assert not hit and miss

    print("PASS CPU checks: AST wiring, default-OFF, suffix scan/tie-break reference")


def test_gpu_triton_and_cudagraph_if_available() -> None:
    try:
        import torch
        import triton  # noqa: F401
    except ImportError as exc:
        print(f"SKIP GPU checks: {exc}")
        return

    if not torch.cuda.is_available():
        print("SKIP GPU checks: CUDA unavailable")
        return

    if OVERLAY_ROOT not in sys.path:
        sys.path.insert(0, OVERLAY_ROOT)

    from vllm.v1.worker.gpu.spec_decode.hybrid_suffix import (
        HybridSuffixMatcher,
        _hybrid_suffix_apply_kernel,
    )

    device = torch.device("cuda")
    max_reqs = 2
    max_model_len = 4096
    k_steps = 5

    matcher = HybridSuffixMatcher(
        max_reqs=max_reqs,
        max_model_len=max_model_len,
        num_speculative_steps=k_steps,
        min_match=4,
        min_draft=2,
        max_depth=32,
        device=device,
    )

    token_ids = torch.zeros((4, max_model_len + 1), dtype=torch.int32, device=device)
    total_len = torch.zeros((4,), dtype=torch.int32, device=device)
    idx_mapping = torch.tensor([2, 0], dtype=torch.int32, device=device)
    num_sampled = torch.tensor([1, 1], dtype=torch.int32, device=device)
    out_drafts = torch.full((max_reqs, k_steps), -1, dtype=torch.int64, device=device)
    draft_tokens = torch.full((4, k_steps), -1, dtype=torch.int64, device=device)
    hit_step = torch.zeros((), dtype=torch.bool, device=device)
    miss_step = torch.ones((), dtype=torch.bool, device=device)
    stats_enabled = torch.ones((), dtype=torch.bool, device=device)
    hist_gpu = torch.zeros((2,), dtype=torch.int64, device=device)

    # Multi-block match crossing BLOCK=512 boundary in slot 2.
    seq = [100 + (i % 113) for i in range(1300)]
    needle = [9101, 9102, 9103, 9104, 9105]
    seq[1018:1023] = needle
    seq[1023:1028] = [701, 702, 703, 704, 705]
    seq.extend(needle)
    token_ids[2, : len(seq)] = torch.tensor(seq, dtype=torch.int32, device=device)
    total_len[2] = len(seq)

    matcher.match(
        token_ids=token_ids,
        total_len=total_len,
        idx_mapping=idx_mapping,
        num_sampled=num_sampled,
        num_reqs=1,
        max_seq_len=len(seq),
        out_drafts=out_drafts,
        hit_out=hit_step,
        miss_out=miss_step,
    )
    ref_hit, ref_miss, ref_drafts = _ref_hybrid_suffix_match(
        [seq], [1], num_spec_steps=k_steps, max_model_len=max_model_len
    )
    assert bool(hit_step.item()) == ref_hit
    assert bool(miss_step.item()) == ref_miss
    assert out_drafts[0].tolist() == ref_drafts[0]

    # CUDA graph IF-node gating check if CUDA >= 12.4 conditional graph API exists.
    if hasattr(torch.cuda.CUDAGraph, "begin_capture_to_if_node"):
        mtp_counter = torch.zeros((), dtype=torch.int64, device=device)
        mtp_fake_drafts = torch.tensor(
            [[11, 12, 13, 14, 15]], dtype=torch.int64, device=device
        )
        miss_step.fill_(True)
        hit_step.fill_(False)

        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            # Warmup Triton kernel prior to capture.
            _hybrid_suffix_apply_kernel[(1,)](
                draft_tokens,
                draft_tokens.stride(0),
                out_drafts,
                out_drafts.stride(0),
                hit_step,
                stats_enabled,
                hist_gpu,
                NUM_REQS=1,
                K=k_steps,
                num_warps=1,
            )
            hist_gpu.zero_()
            with torch.cuda.graph(graph, stream=stream):
                cg = torch.cuda.CUDAGraph.get_currently_capturing_graph()
                cg.begin_capture_to_if_node(miss_step)
                torch.cuda.set_stream(torch.cuda.current_stream())
                mtp_counter.add_(1)
                draft_tokens[:1].copy_(mtp_fake_drafts)
                cg.end_capture_to_conditional_node()
                torch.cuda.set_stream(torch.cuda.current_stream())
                _hybrid_suffix_apply_kernel[(1,)](
                    draft_tokens,
                    draft_tokens.stride(0),
                    out_drafts,
                    out_drafts.stride(0),
                    hit_step,
                    stats_enabled,
                    hist_gpu,
                    NUM_REQS=1,
                    K=k_steps,
                    num_warps=1,
                )

            # Replay 1: suffix hit -> MTP body skipped, suffix tokens written.
            hit_step.fill_(True)
            miss_step.fill_(False)
            graph.replay()
            torch.cuda.current_stream().synchronize()
            assert int(mtp_counter.item()) == 0
            assert draft_tokens[0].tolist() == [701, 702, 703, 704, 705]
            assert hist_gpu.tolist() == [0, 1]

            # Replay 2: suffix miss -> MTP body executes.
            hit_step.fill_(False)
            miss_step.fill_(True)
            graph.replay()
            torch.cuda.current_stream().synchronize()
            assert int(mtp_counter.item()) == 1
            assert draft_tokens[0].tolist() == [11, 12, 13, 14, 15]
            assert hist_gpu.tolist() == [1, 1]

    print("PASS GPU checks: Triton suffix scan + CUDA graph conditional IF gate")


def main() -> None:
    test_cpu_ast_and_default_off_invariants()
    test_cpu_reference_suffix_logic()
    test_gpu_triton_and_cudagraph_if_available()
    print("\nALL HYBRID SUFFIX + MTP TESTS PASSED!")


if __name__ == "__main__":
    main()
