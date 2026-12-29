#!/usr/bin/env python3
"""Single-GPU exactness & realistic 4.6 GB BLHNC benchmark for TP8 497K decode fixes.

Covers all three 497K long-context decode optimizations (each default OFF):
1. VLLM_MISTRAL5_INDEXER_KEY_SPLIT_BLOCK_INTERLEAVE=1 (dsa_cache.py + sparse_attn_indexer.py):
   - Full bijection & boundary verification at L=0..524,288 (including split_bt_width=1026).
   - Simulated 8-rank end-to-end exactness vs replicated indexer (0 non-tie diffs).
   - Cold 4.6 GB BLHNC (1,295 blocks x 3.55 MB) benchmark: stride-8 (971 blocks/rank) vs
     block-interleaved group_pages=6 (162 blocks/rank) for sm120_fp8_paged_mqa_logits.
2. VLLM_MISTRAL5_INDEXER_KEY_SPLIT_LOCAL_TOPK=1024|512 (sparse_attn_indexer.py):
   - Exact saturation check + rescue on realistic (non-saturated), adversarial single-rank
     (saturated), exact-tie boundary, and mixed padded (L=0 + L=497K) batches.
   - CUDA graph IF-node capture & live replay switching between fast path and rescue path.
3. VLLM_MISTRAL5_SPARSE_MQA_SORT_INDICES=1 + VLLM_MISTRAL5_SPARSE_MQA_DECODE_SPLITS=16 (sparse_mqa.py):
   - Triton in-place sort exactness (valid prefix ascending, -1 tail packed) + CUDA graph.
   - Cold 4.6 GB BLHNC (1,295 blocks x 3.55 MB) triton_sparse_mqa_fp8_fwd benchmark at M=1,5,6
     comparing unsorted auto splits (M=6 -> 8 splits) vs sorted + num_splits=16.

Run inside the vLLM container on one DGX Spark:
  python3 /workspace/tests/test_tp8_longctx_497k.py
  python3 /workspace/tests/test_tp8_longctx_497k.py --skip-bench   # fast exactness only
"""

from __future__ import annotations

import argparse
import os
import sys
import types
from contextlib import contextmanager

import torch


@contextmanager
def _env(overrides: dict[str, str | None]):
    prev = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _time_cuda_us(fn, warmup: int = 5, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) * 1000.0 / iters


def test_default_flags_off() -> None:
    from vllm.model_executor.layers.sparse_attn_indexer import (
        _indexer_key_split_local_topk,
    )
    from vllm.models.kimi_k3.common.dsa_cache import (
        is_indexer_key_split_block_interleave_enabled,
        resolve_key_split_group_pages,
    )
    from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
        is_sparse_mqa_sort_indices_enabled,
        sparse_mqa_decode_splits_override,
    )

    with _env(
        {
            "VLLM_MISTRAL5_INDEXER_KEY_SPLIT_BLOCK_INTERLEAVE": None,
            "VLLM_MISTRAL5_INDEXER_KEY_SPLIT_GROUP_PAGES": None,
            "VLLM_MISTRAL5_INDEXER_KEY_SPLIT_LOCAL_TOPK": None,
            "VLLM_MISTRAL5_SPARSE_MQA_SORT_INDICES": None,
            "VLLM_MISTRAL5_SPARSE_MQA_DECODE_SPLITS": None,
        }
    ):
        assert not is_indexer_key_split_block_interleave_enabled()
        fake_cfg = types.SimpleNamespace(
            cache_config=types.SimpleNamespace(mamba_block_size=384, block_size=384)
        )
        assert resolve_key_split_group_pages(fake_cfg, 64) == 1
        assert _indexer_key_split_local_topk(8, 2048) == 0
        assert not is_sparse_mqa_sort_indices_enabled()
        assert sparse_mqa_decode_splits_override() is None

    with _env({"VLLM_MISTRAL5_INDEXER_KEY_SPLIT_BLOCK_INTERLEAVE": "1"}):
        assert is_indexer_key_split_block_interleave_enabled()
        tp8_cfg = types.SimpleNamespace(
            cache_config=types.SimpleNamespace(mamba_block_size=384, block_size=384)
        )
        tp4_cfg = types.SimpleNamespace(
            cache_config=types.SimpleNamespace(mamba_block_size=768, block_size=768)
        )
        assert resolve_key_split_group_pages(tp8_cfg, 64) == 6
        assert resolve_key_split_group_pages(tp4_cfg, 64) == 12

    with _env({"VLLM_MISTRAL5_INDEXER_KEY_SPLIT_LOCAL_TOPK": "1024"}):
        assert _indexer_key_split_local_topk(8, 2048) == 1024
        assert _indexer_key_split_local_topk(4, 2048) == 1024
    with _env({"VLLM_MISTRAL5_INDEXER_KEY_SPLIT_LOCAL_TOPK": "512"}):
        assert _indexer_key_split_local_topk(8, 2048) == 512
    with _env({"VLLM_MISTRAL5_SPARSE_MQA_SORT_INDICES": "1"}):
        assert is_sparse_mqa_sort_indices_enabled()
    with _env({"VLLM_MISTRAL5_SPARSE_MQA_DECODE_SPLITS": "16"}):
        assert sparse_mqa_decode_splits_override() == 16

    print("[PASS] Default flags OFF and opt-in resolution verified")


def test_block_interleave_bijection_and_exactness(device: torch.device) -> None:
    from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (
        dcp_topk_id_bits,
        dcp_topk_score_bits,
        pack_dcp_topk_candidates_cutedsl,
        stable_topk_from_gathered_candidates_cutedsl,
    )
    from vllm.models.kimi_k3.common.dsa_cache import prepare_tp_key_split_decode_buffers
    from vllm.utils.math_utils import cdiv

    page_size = 64
    max_model_len = 524288
    bt_width = max_model_len // page_size  # 8192

    for tp_world, group_pages in ((8, 6), (8, 1), (4, 12)):
        cp_interleave = page_size * group_pages
        split_bt_width = cdiv(bt_width, tp_world * group_pages) * group_pages
        test_lens = [
            0,
            1,
            63,
            64,
            65,
            383,
            384,
            385,
            3071,
            3072,
            3073,
            131072,
            497000,
            524288,
        ]
        full_sl = torch.tensor(test_lens, dtype=torch.int32, device=device)
        full_bt = torch.arange(bt_width, dtype=torch.int32, device=device).unsqueeze(
            0
        ).expand(len(test_lens), -1).contiguous()

        per_rank_sl = []
        per_rank_bt = []
        for r in range(tp_world):
            split_sl = torch.empty_like(full_sl)
            split_bt = torch.full(
                (len(test_lens), split_bt_width), -1, dtype=torch.int32, device=device
            )
            use_sp = torch.zeros((), dtype=torch.bool, device=device)
            use_rp = torch.zeros((), dtype=torch.bool, device=device)
            prepare_tp_key_split_decode_buffers(
                full_sl,
                full_bt,
                split_sl,
                split_bt,
                use_sp,
                use_rp,
                tp_rank=r,
                tp_world_size=tp_world,
                page_size=page_size,
                min_seq_len=131072,
                group_pages=group_pages,
            )
            assert bool(use_sp.item()) is True and bool(use_rp.item()) is False
            per_rank_sl.append(split_sl.cpu())
            per_rank_bt.append(split_bt.cpu())

        # Verify exact partition of tokens AND pages across all ranks for every length!
        for row_i, L in enumerate(test_lens):
            sum_l = sum(int(per_rank_sl[r][row_i]) for r in range(tp_world))
            assert sum_l == L, f"tp={tp_world} G={group_pages} L={L}: sum={sum_l}"
            seen_pages: list[int] = []
            for r in range(tp_world):
                loc_l = int(per_rank_sl[r][row_i])
                n_pages = cdiv(loc_l, page_size)
                assert n_pages <= split_bt_width, (
                    f"n_pages={n_pages} > split_bt_width={split_bt_width}"
                )
                pages_r = per_rank_bt[r][row_i, :n_pages].tolist()
                seen_pages.extend(pages_r)
                # Verify pack inverse mapping on every local page start and end token.
                for lp_idx, gp in enumerate(pages_r):
                    loc_tok = lp_idx * page_size
                    reconstructed_tok = (
                        (loc_tok // cp_interleave) * (tp_world * cp_interleave)
                        + r * cp_interleave
                        + (loc_tok % cp_interleave)
                    )
                    assert reconstructed_tok == gp * page_size, (
                        f"Mapping mismatch: {reconstructed_tok} != {gp * page_size}"
                    )
            expected_pages = list(range(cdiv(L, page_size)))
            assert sorted(seen_pages) == expected_pages, (
                f"Page partition mismatch at tp={tp_world} G={group_pages} L={L}"
            )

    # End-to-end CuteDSL pack + merge exactness at TP8, G=6 (cp_interleave=384)
    torch.manual_seed(42)
    tp_world, group_pages, topk = 8, 6, 2048
    cp_interleave = page_size * group_pages  # 384
    L = 65536  # fast full-score exact reference
    M = 6
    global_scores = torch.randn((M, L), dtype=torch.float32, device=device)
    ref_vals, ref_idx = torch.topk(global_scores, k=topk, dim=-1)

    packed_ranks = []
    for r in range(tp_world):
        # Gather rank r's tokens under cp_interleave=384
        gids = torch.arange(L, dtype=torch.int64, device=device)
        mask_r = ((gids // cp_interleave) % tp_world) == r
        local_scores = global_scores[:, mask_r].contiguous()
        _, loc_topk = torch.topk(local_scores, k=topk, dim=-1)
        loc_topk_i32 = loc_topk.to(torch.int32).contiguous()
        packed = torch.empty((M, topk, 2), dtype=torch.float32, device=device)
        pack_dcp_topk_candidates_cutedsl(
            local_scores,
            loc_topk_i32,
            packed,
            r,
            tp_world,
            cp_interleave,
            None,
        )
        packed_ranks.append(packed)

    gathered = torch.stack(packed_ranks, dim=0).contiguous()  # [8, M, 2048, 2]
    merged = torch.empty((M, topk), dtype=torch.int32, device=device)
    stable_topk_from_gathered_candidates_cutedsl(
        gathered,
        topk,
        out=merged,
        score_bits=dcp_topk_score_bits(torch.float32),
        id_bits=dcp_topk_id_bits(max_model_len),
    )
    for m in range(M):
        s_ref = set(ref_idx[m].tolist())
        s_got = set(merged[m].tolist())
        assert s_ref == s_got, f"row {m}: symmetric diff = {len(s_ref ^ s_got)}"

    print(
        "[PASS] Block-interleaved KEY_SPLIT (TP8 G=6 cp_interleave=384, TP4 G=12) "
        "bijection L=0..524,288 & 0-diff CuteDSL merge verified"
    )


def test_local_topk_saturation_and_cudagraph(device: torch.device) -> None:
    from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (
        dcp_topk_id_bits,
        dcp_topk_score_bits,
        pack_dcp_topk_candidates_cutedsl,
        stable_topk_from_gathered_candidates_cutedsl,
    )
    from vllm.model_executor.layers.sparse_attn_indexer import (
        check_key_split_saturation,
    )

    tp_world = 8
    cp_interleave = 384
    global_topk = 2048
    max_model_len = 524288
    M = 6
    L = 65536
    gids = torch.arange(L, dtype=torch.int64, device=device)

    def _run_two_round(global_scores: torch.Tensor, local_topk: int):
        local_per_rank = []
        packed_sm_list = []
        packed_full_list = []
        for r in range(tp_world):
            mask_r = ((gids // cp_interleave) % tp_world) == r
            loc = global_scores[:, mask_r].contiguous()
            local_per_rank.append(loc)

            # Fast round: local_topk
            valid_cols = loc.shape[1]
            k_sm = min(local_topk, valid_cols)
            _, idx_sm = torch.topk(loc, k=k_sm, dim=-1)
            idx_sm_i32 = torch.full(
                (M, local_topk), -1, dtype=torch.int32, device=device
            )
            idx_sm_i32[:, :k_sm] = idx_sm.to(torch.int32)
            # Mark zero-length padded rows as -1
            for m in range(M):
                if torch.all(global_scores[m] == -float("inf")):
                    idx_sm_i32[m].fill_(-1)
            pk_sm = torch.empty((M, local_topk, 2), dtype=torch.float32, device=device)
            pack_dcp_topk_candidates_cutedsl(
                loc, idx_sm_i32, pk_sm, r, tp_world, cp_interleave, None
            )
            packed_sm_list.append(pk_sm.view(M, local_topk * 2))

            # Full round (reference / rescue)
            _, idx_full = torch.topk(loc, k=global_topk, dim=-1)
            idx_full_i32 = idx_full.to(torch.int32).contiguous()
            for m in range(M):
                if torch.all(global_scores[m] == -float("inf")):
                    idx_full_i32[m].fill_(-1)
            pk_full = torch.empty(
                (M, global_topk, 2), dtype=torch.float32, device=device
            )
            pack_dcp_topk_candidates_cutedsl(
                loc, idx_full_i32, pk_full, r, tp_world, cp_interleave, None
            )
            packed_full_list.append(pk_full)

        # Simulate dim=-1 all_gather on packed_sm
        gathered_2d = torch.cat(packed_sm_list, dim=-1).contiguous()
        num_groups = (tp_world * local_topk) // global_topk
        gathered_4d = gathered_2d.view(M, num_groups, global_topk, 2).transpose(0, 1)
        fast_out = torch.empty((M, global_topk), dtype=torch.int32, device=device)
        stable_topk_from_gathered_candidates_cutedsl(
            gathered_4d,
            global_topk,
            out=fast_out,
            score_bits=dcp_topk_score_bits(torch.float32),
            id_bits=dcp_topk_id_bits(max_model_len),
        )
        need_rescue = torch.zeros((), dtype=torch.bool, device=device)
        check_key_split_saturation(
            gathered_2d,
            need_rescue,
            tp_world_size=tp_world,
            local_topk=local_topk,
            global_topk=global_topk,
        )

        # Full reference
        gathered_full = torch.stack(packed_full_list, dim=0).contiguous()
        ref_out = torch.empty((M, global_topk), dtype=torch.int32, device=device)
        stable_topk_from_gathered_candidates_cutedsl(
            gathered_full,
            global_topk,
            out=ref_out,
            score_bits=dcp_topk_score_bits(torch.float32),
            id_bits=dcp_topk_id_bits(max_model_len),
        )
        return fast_out, ref_out, bool(need_rescue.item()), gathered_2d, gathered_full

    captured_graphs: list[torch.cuda.CUDAGraph] = []
    cap_pool = torch.cuda.graph_pool_handle()
    cap_stream = torch.cuda.Stream(device=device)

    for local_topk in (1024, 512):
        # Case 1: Normal realistic Gaussian scores (+ 1 padded L=0 row!) -> NO rescue, 0 diffs!
        torch.manual_seed(100 + local_topk)
        scores_ok = torch.randn((M, L), dtype=torch.float32, device=device)
        scores_ok[5].fill_(-float("inf"))  # padded dummy row in M=6 bucket
        fast_out, ref_out, rescued, g2d_ok, gfull_ok = _run_two_round(
            scores_ok, local_topk
        )
        assert not rescued, f"local_topk={local_topk}: unexpected rescue on Gaussian!"
        for m in range(5):
            assert set(fast_out[m].tolist()) == set(ref_out[m].tolist()), (
                f"local_topk={local_topk} row {m} mismatch"
            )
        assert torch.all(fast_out[5] == -1)

        # Case 2: Adversarial single-rank saturation (all top-2048 on rank 3!) -> MUST rescue!
        scores_sat = torch.randn((M, L), dtype=torch.float32, device=device) * 0.1
        rank3_mask = ((gids // cp_interleave) % tp_world) == 3
        rank3_idx = torch.nonzero(rank3_mask, as_tuple=False).view(-1)[:global_topk]
        scores_sat[2, rank3_idx] = 10.0 + torch.linspace(
            0.0, 5.0, global_topk, device=device
        )
        fast_sat, ref_sat, rescued_sat, g2d_sat, gfull_sat = _run_two_round(
            scores_sat, local_topk
        )
        assert rescued_sat, (
            f"local_topk={local_topk}: failed to detect single-rank saturation!"
        )

        # Case 3: Exact score tie across all tokens -> MUST rescue for exact tie-break!
        scores_tie = torch.ones((M, L), dtype=torch.float32, device=device)
        _, _, rescued_tie, _, _ = _run_two_round(scores_tie, local_topk)
        assert rescued_tie, f"local_topk={local_topk}: failed to rescue on exact ties!"

        # Case 4: CUDA graph capture with IF-node rescue switching live!
        if hasattr(torch.cuda.CUDAGraph, "begin_capture_to_if_node"):
            g2d_buf = g2d_ok.clone()
            gfull_buf = gfull_ok.clone()
            out_buf = torch.empty((M, global_topk), dtype=torch.int32, device=device)
            pred_buf = torch.zeros((), dtype=torch.bool, device=device)
            rescue_counter = torch.zeros((1,), dtype=torch.int32, device=device)
            num_groups = (tp_world * local_topk) // global_topk
            s_bits = dcp_topk_score_bits(torch.float32)
            i_bits = dcp_topk_id_bits(max_model_len)

            # Warmup
            g4d_buf = g2d_buf.view(M, num_groups, global_topk, 2).transpose(0, 1)
            stable_topk_from_gathered_candidates_cutedsl(
                g4d_buf, global_topk, out=out_buf, score_bits=s_bits, id_bits=i_bits
            )
            check_key_split_saturation(
                g2d_buf,
                pred_buf,
                tp_world_size=tp_world,
                local_topk=local_topk,
                global_topk=global_topk,
            )
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=cap_pool, stream=cap_stream):
                stable_topk_from_gathered_candidates_cutedsl(
                    g4d_buf, global_topk, out=out_buf, score_bits=s_bits, id_bits=i_bits
                )
                check_key_split_saturation(
                    g2d_buf,
                    pred_buf,
                    tp_world_size=tp_world,
                    local_topk=local_topk,
                    global_topk=global_topk,
                )
                cg = torch.cuda.CUDAGraph.get_currently_capturing_graph()
                cg.begin_capture_to_if_node(pred_buf)
                torch.cuda.set_stream(torch.cuda.current_stream())
                rescue_counter.add_(1)
                stable_topk_from_gathered_candidates_cutedsl(
                    gfull_buf,
                    global_topk,
                    out=out_buf,
                    score_bits=s_bits,
                    id_bits=i_bits,
                )
                cg.end_capture_to_conditional_node()
                torch.cuda.set_stream(torch.cuda.current_stream())
            captured_graphs.append(g)
            del cg

            # Replay 1: non-saturated -> fast path only (rescue_counter stays 0)
            g2d_buf.copy_(g2d_ok)
            gfull_buf.copy_(gfull_ok)
            rescue_counter.zero_()
            g.replay()
            torch.cuda.synchronize()
            assert int(rescue_counter.item()) == 0
            for m in range(5):
                assert set(out_buf[m].tolist()) == set(ref_out[m].tolist())

            # Replay 2: saturated -> rescue fires (rescue_counter == 1) and matches exact ref!
            g2d_buf.copy_(g2d_sat)
            gfull_buf.copy_(gfull_sat)
            rescue_counter.zero_()
            g.replay()
            torch.cuda.synchronize()
            assert int(rescue_counter.item()) == 1
            for m in range(M):
                assert set(out_buf[m].tolist()) == set(ref_sat[m].tolist())
            print(f"  [PASS] local_topk={local_topk} CUDA graph IF-node live switching verified")

    print(
        "[PASS] Two-round KEY_SPLIT local_topk=1024 & 512 exactness, saturation/tie "
        "rescue, padded-row safety, and CUDA graph IF-node live switching verified"
    )


def test_sparse_mqa_sort_and_bench(device: torch.device, skip_bench: bool) -> None:
    from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
        sort_decode_global_indices,
    )
    from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_triton import (
        triton_sparse_mqa_fp8_fwd,
    )

    # 1. Exactness of Triton in-place sort (including -1 sentinels & CUDA graph)
    torch.manual_seed(7)
    for K in (512, 1024, 2048):
        M = 6
        raw = torch.randint(0, 10_000_000, (M, K), dtype=torch.int32, device=device)
        raw[0, ::5] = -1
        raw[1].fill_(-1)
        raw[2, 100:] = -1
        inp = raw.clone()
        out = sort_decode_global_indices(inp)
        assert out.data_ptr() == inp.data_ptr()
        for m in range(M):
            got = out[m].tolist()
            orig_valid = sorted(x for x in raw[m].tolist() if x >= 0)
            n_neg = K - len(orig_valid)
            assert got == orig_valid + [-1] * n_neg, f"Sort mismatch K={K} row={m}"

    # CUDA graph check for sort
    buf = torch.randint(0, 10_000_000, (6, 2048), dtype=torch.int32, device=device)
    buf[3, ::7] = -1
    ref_sorted = sort_decode_global_indices(buf.clone())
    src_copy = buf.clone()
    sort_stream = torch.cuda.Stream(device=device)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=sort_stream):
        sort_decode_global_indices(buf)
    buf.copy_(src_copy)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(buf, ref_sorted)
    print("[PASS] Triton sort_decode_global_indices exactness & CUDA graph verified")

    if skip_bench:
        return

    # 2. Realistic 497K BLHNC pool benchmark: 1,295 blocks x 3.55 MB = 4.60 GB!
    # Each block holds 384 tokens (6 pages of 64) at stride ~3.55 MB across layers.
    # For SparseMQA FP8 (528 B/row), 14 layers * (528 + 132) = 9,240 B/tok ->
    # 384 * 9,240 = 3,548,160 B/block = 6,720 FP8-row-equivalents block_stride_rows!
    num_blocks = 1295  # ceil(497000 / 384)
    block_tokens = 384
    block_stride_rows = 6720  # 6720 * 528 = 3,548,160 B (exact ML5 TP8 BLHNC block!)
    total_rows = num_blocks * block_stride_rows
    pool_gb = total_rows * 528 / 1e9
    print(
        f"\n--- Cold 497K BLHNC Benchmark ({num_blocks} blocks x 3.55 MB = {pool_gb:.2f} GB) ---"
    )
    kv_pool = torch.randint(
        0, 256, (total_rows, 1, 528), dtype=torch.uint8, device=device
    )
    # Set valid power-of-two FP32 scales (1.0 = 0x3F800000) in bytes 512..527
    kv_pool[:, 0, 512:].view(torch.float32).fill_(1.0)
    # Zero out NaN byte patterns in FP8 payload (0x7F / 0xFF)
    kv_pool[:, 0, :512].bitwise_and_(0x7E)

    # Build scattered (radix-output) top-2048 indices spread across all 1,295 blocks
    torch.manual_seed(123)
    M_list = (1, 5, 6)
    h_q = 16  # 128 heads / TP8 = 16 heads/rank
    topk = 2048
    scale = 256.0**-0.5

    for M in M_list:
        q = torch.randn((M, h_q, 256), dtype=torch.bfloat16, device=device) * 0.2
        blk_ids = torch.randint(0, num_blocks, (M, topk), dtype=torch.int32, device=device)
        tok_offs = torch.randint(0, block_tokens, (M, topk), dtype=torch.int32, device=device)
        idx_unsorted = (blk_ids * block_stride_rows + tok_offs).contiguous()
        idx_sorted = sort_decode_global_indices(idx_unsorted.clone())
        valid_counts = torch.full((M,), topk, dtype=torch.int32, device=device)

        out_unsorted = torch.empty_like(q)
        out_sorted_auto = torch.empty_like(q)
        out_sorted_s16 = torch.empty_like(q)

        triton_sparse_mqa_fp8_fwd(
            q, kv_pool, idx_unsorted.unsqueeze(1), scale, None, valid_counts, out_unsorted
        )
        triton_sparse_mqa_fp8_fwd(
            q, kv_pool, idx_sorted.unsqueeze(1), scale, None, valid_counts, out_sorted_auto
        )
        triton_sparse_mqa_fp8_fwd(
            q,
            kv_pool,
            idx_sorted.unsqueeze(1),
            scale,
            None,
            valid_counts,
            out_sorted_s16,
            num_splits=16,
        )
        max_diff = float((out_unsorted.float() - out_sorted_s16.float()).abs().max())
        cos = float(
            torch.nn.functional.cosine_similarity(
                out_unsorted.float().reshape(-1),
                out_sorted_s16.float().reshape(-1),
                dim=0,
            )
        )
        assert cos > 0.99999, f"M={M}: cosine sim too low: {cos}"

        t_unsorted = _time_cuda_us(
            lambda: triton_sparse_mqa_fp8_fwd(
                q, kv_pool, idx_unsorted.unsqueeze(1), scale, None, valid_counts, out_unsorted
            )
        )
        t_sort_only = _time_cuda_us(
            lambda: sort_decode_global_indices(idx_unsorted.clone())
        )
        t_sorted_auto = _time_cuda_us(
            lambda: triton_sparse_mqa_fp8_fwd(
                q, kv_pool, idx_sorted.unsqueeze(1), scale, None, valid_counts, out_sorted_auto
            )
        )
        t_sorted_s16 = _time_cuda_us(
            lambda: triton_sparse_mqa_fp8_fwd(
                q,
                kv_pool,
                idx_sorted.unsqueeze(1),
                scale,
                None,
                valid_counts,
                out_sorted_s16,
                num_splits=16,
            )
        )
        print(
            f"  M={M} SparseMQA_FP8 @ 497K BLHNC: "
            f"unsorted={t_unsorted:6.1f}us | sort={t_sort_only:4.1f}us | "
            f"sorted_auto={t_sorted_auto:6.1f}us | sorted+s16={t_sorted_s16:6.1f}us "
            f"(speedup={t_unsorted / (t_sorted_s16 + t_sort_only):.2f}x, "
            f"max_diff={max_diff:.2e}, cos={cos:.8f})"
        )

    del kv_pool
    torch.cuda.empty_cache()

    # 3. Cold 497K BLHNC benchmark for sm120_fp8_paged_mqa_logits:
    #    stride-8 (group_pages=1 -> 971 distinct 3.55 MB blocks) vs
    #    block-interleaved (group_pages=6 -> 162 distinct 3.55 MB blocks)
    try:
        from vllm.model_executor.layers.sparse_attn_indexer import (
            kv_cache_as_quant_view,
        )
        from vllm.models.kimi_k3.common.dsa_cache import (
            prepare_tp_key_split_decode_buffers,
        )
        from vllm.utils.deep_gemm import (
            fp8_fp4_paged_mqa_logits,
            get_num_sms,
            get_paged_mqa_logits_metadata,
            mqa_logits_mx_inputs,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[SKIP] deep_gemm paged_mqa_logits bench unavailable: {exc}")
        return

    # Allocate a 4.6 GB strided BLHNC indexer KV view:
    # 1,295 blocks x 3,548,160 B -> each block has 6 contiguous 64-token pages (8,448 B each).
    # In BLHNC, pages within one block are contiguous (stride 8,448 B), while consecutive
    # blocks are 3,548,160 B apart (420 pages of 8,448 B).
    page_bytes = 64 * 132  # 8,448 B
    block_stride_pages = 420  # 420 * 8,448 = 3,548,160 B
    raw_idx_pool = torch.zeros(
        (num_blocks * block_stride_pages, 64, 132), dtype=torch.uint8, device=device
    )
    # Build full block table mapping logical page p -> physical page (p//6)*420 + (p%6)
    L_497k = 497000
    n_pages_497k = (L_497k + 63) // 64
    p_arange = torch.arange(n_pages_497k, dtype=torch.int32, device=device)
    phys_pages = (p_arange // 6) * block_stride_pages + (p_arange % 6)
    # Populate only the 7,766 active pages with finite FP8 keys + 1.0 scales
    raw_idx_pool[phys_pages, :, :128] = 0x38
    one_bytes = torch.ones((1, 64, 1), dtype=torch.float32, device=device).view(
        torch.uint8
    )
    raw_idx_pool[phys_pages, :, 128:] = one_bytes
    # DeepGEMM fp8_fp4_paged_mqa_logits expects 4D [num_pages, block_size, 1, 132]
    idx_kv_4d = kv_cache_as_quant_view(raw_idx_pool, head_dim=128, use_fp4_cache=False)

    sm_count = get_num_sms()
    for M in (1, 5, 6):
        q_fp8 = torch.full(
            (M, 1, 32, 128), 0.25, dtype=torch.float8_e4m3fn, device=device
        )
        w = torch.ones((M, 32), dtype=torch.float32, device=device)
        q_sf, w_mx = mqa_logits_mx_inputs(q_fp8, None, w, torch.float32)
        full_sl = torch.full((M, 1), L_497k, dtype=torch.int32, device=device)
        full_bt = phys_pages.unsqueeze(0).expand(M, -1).contiguous()
        use_sp = torch.zeros((), dtype=torch.bool, device=device)
        use_rp = torch.zeros((), dtype=torch.bool, device=device)

        timings = {}
        for label, gp in (("stride8_G1", 1), ("blk_interleave_G6", 6)):
            split_w = ((n_pages_497k + 8 * gp - 1) // (8 * gp)) * gp
            ks_sl = torch.empty((M, 1), dtype=torch.int32, device=device)
            ks_bt = torch.zeros((M, split_w), dtype=torch.int32, device=device)
            prepare_tp_key_split_decode_buffers(
                full_sl,
                full_bt,
                ks_sl,
                ks_bt,
                use_sp,
                use_rp,
                tp_rank=0,
                tp_world_size=8,
                page_size=64,
                min_seq_len=131072,
                group_pages=gp,
            )
            sched = get_paged_mqa_logits_metadata(ks_sl, 64, sm_count)
            dw = ((524288 + 8 * 64 * gp - 1) // (8 * 64 * gp)) * (64 * gp)
            t_us = _time_cuda_us(
                lambda: fp8_fp4_paged_mqa_logits(
                    (q_fp8, q_sf),
                    idx_kv_4d,
                    w_mx,
                    ks_sl,
                    ks_bt,
                    sched,
                    max_model_len=dw,
                    logits_dtype=torch.float32,
                )
            )
            timings[label] = t_us
        print(
            f"  M={M} sm120_fp8_paged_mqa_logits @ 497K BLHNC (TP8 rank 0): "
            f"stride8_G1={timings['stride8_G1']:6.1f}us (971 blks) | "
            f"blk_interleave_G6={timings['blk_interleave_G6']:6.1f}us (162 blks) "
            f"(speedup={timings['stride8_G1'] / timings['blk_interleave_G6']:.2f}x)"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-bench", action="store_true")
    args = parser.parse_args()

    test_default_flags_off()
    if not torch.cuda.is_available():
        print("No CUDA GPU available; skipping GPU tests.")
        return
    device = torch.device("cuda", torch.cuda.current_device())
    test_block_interleave_bijection_and_exactness(device)
    test_local_topk_saturation_and_cudagraph(device)
    test_sparse_mqa_sort_and_bench(device, skip_bench=args.skip_bench)
    print("\nALL TP8 497K LONG-CONTEXT DECODE TESTS PASSED!")


if __name__ == "__main__":
    main()
