# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hybrid Suffix + MTP GPU gate for lossless prompt-grounded speculative drafting.

Scans each active request's committed token history (``req_states.all_token_ids``)
with Triton kernels to find the longest exact local suffix match (ending with at
least ``min_draft`` committed continuation tokens). When all active requests hit,
draft steps ``1..K-1`` of the MTP drafter are bypassed via a CUDA graph ``IF`` node
(under ``syncfree_early_exit``) or host-side skip, preserving the step-0 MTP KV
cache update so the next round resumes seamlessly.
"""

import torch

from vllm.triton_utils import tl, triton

_SCAN_BLOCK = 512
_REDUCE_BLOCK = 256


@triton.jit
def _hybrid_suffix_scan_kernel(
    token_ids_ptr,  # *int32  [max_num_reqs, token_ids_stride]
    token_ids_stride,
    idx_mapping_ptr,  # *int32  [B]  batch_idx -> req_state_idx
    total_len_ptr,  # *int32  [max_num_reqs]
    num_sampled_ptr,  # *int32  [B]
    scratch_ptr,  # *int64  [B, scratch_stride]
    scratch_stride,
    lp1,  # int64 packing radix (> max_model_len)
    MIN_MATCH: tl.constexpr,
    MIN_DRAFT: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Per (request, block): best ``match_len * lp1 + pos`` packed into int64.

    ``pos`` is the exclusive end of an earlier occurrence of the request's tail
    (and the inclusive start of its continuation), constrained to
    ``[MIN_MATCH, seq_len - MIN_DRAFT]`` so short dead-end matches at the very
    end of history do not shadow full-length historical matches.
    """
    b = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    req = tl.load(idx_mapping_ptr + b).to(tl.int64)
    seq_len = tl.load(total_len_ptr + req).to(tl.int64)
    num_sampled = tl.load(num_sampled_ptr + b)
    row = token_ids_ptr + req * token_ids_stride

    scratch_off = b * scratch_stride + blk
    max_pos = seq_len - MIN_DRAFT
    if (
        blk * BLOCK > max_pos
        or seq_len < MIN_MATCH + MIN_DRAFT
        or num_sampled <= 0
    ):
        tl.store(scratch_ptr + scratch_off, tl.zeros((), dtype=tl.int64))
        return

    pos = blk * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = (pos >= MIN_MATCH) & (pos <= max_pos)

    # Fast prefilter on the last MIN_MATCH tokens; 99.9%+ of blocks exit here.
    for t in tl.static_range(MIN_MATCH):
        tail_pos = seq_len - 1 - t
        tail_tok = tl.load(row + tail_pos, mask=tail_pos >= 0, other=-2)
        src_pos = pos - 1 - t
        ok = active & (src_pos >= 0) & (tail_pos >= 0)
        tok = tl.load(row + src_pos, mask=ok, other=-1)
        active = ok & (tok == tail_tok)

    if tl.max(active.to(tl.int32), axis=0) == 0:
        tl.store(scratch_ptr + scratch_off, tl.zeros((), dtype=tl.int64))
        return

    match_len = tl.where(active, MIN_MATCH, 0).to(tl.int64)
    for t in range(MIN_MATCH, MAX_DEPTH):
        tail_pos = seq_len - 1 - t
        tail_tok = tl.load(row + tail_pos, mask=tail_pos >= 0, other=-2)
        src_pos = pos - 1 - t
        ok = active & (src_pos >= 0) & (tail_pos >= 0)
        tok = tl.load(row + src_pos, mask=ok, other=-1)
        active = ok & (tok == tail_tok)
        match_len += active.to(tl.int64)

    zero_i64 = tl.zeros((), dtype=tl.int64)
    score = tl.where(match_len >= MIN_MATCH, match_len * lp1 + pos, zero_i64)
    tl.store(scratch_ptr + scratch_off, tl.max(score, axis=0))


@triton.jit
def _hybrid_suffix_select_kernel(
    token_ids_ptr,  # *int32  [max_num_reqs, token_ids_stride]
    token_ids_stride,
    idx_mapping_ptr,  # *int32  [NUM_REQS]
    total_len_ptr,  # *int32  [max_num_reqs]
    num_sampled_ptr,  # *int32  [NUM_REQS]
    scratch_ptr,  # *int64  [max_reqs, scratch_stride]
    scratch_stride,
    out_drafts_ptr,  # *int64  [max_reqs, out_drafts_stride]
    out_drafts_stride,
    hit_out_ptr,  # *bool scalar
    miss_out_ptr,  # *bool scalar
    active_n_blocks,  # int32
    lp1,  # int64
    NUM_REQS: tl.constexpr,
    K: tl.constexpr,
    MIN_MATCH: tl.constexpr,
    MIN_DRAFT: tl.constexpr,
    REDUCE_BLOCK: tl.constexpr,
):
    """Reduce per-block suffix scores and materialize continuation drafts."""
    all_hit = tl.full((), 1, tl.int32)
    offs = tl.arange(0, REDUCE_BLOCK).to(tl.int64)

    for b in tl.static_range(NUM_REQS):
        req = tl.load(idx_mapping_ptr + b).to(tl.int64)
        seq_len = tl.load(total_len_ptr + req).to(tl.int64)
        num_sampled = tl.load(num_sampled_ptr + b)

        best = tl.zeros((), dtype=tl.int64)
        for start in range(0, active_n_blocks, REDUCE_BLOCK):
            blk_idx = start + offs
            m = blk_idx < active_n_blocks
            vals = tl.load(
                scratch_ptr + b * scratch_stride + blk_idx, mask=m, other=0
            )
            best = tl.maximum(best, tl.max(vals, axis=0))

        match_len = best // lp1
        pos = best % lp1
        row_hit = (
            (best > 0)
            & (num_sampled > 0)
            & (match_len >= MIN_MATCH)
            & (pos >= MIN_MATCH)
            & (pos <= seq_len - MIN_DRAFT)
        )
        all_hit = all_hit & row_hit.to(tl.int32)

        for k in tl.static_range(K):
            d_pos = pos + k
            valid_k = row_hit & (d_pos < seq_len)
            tok = tl.load(
                token_ids_ptr + req * token_ids_stride + d_pos,
                mask=valid_k,
                other=-1,
            ).to(tl.int64)
            tok = tl.where(valid_k, tok, -1)
            tl.store(out_drafts_ptr + b * out_drafts_stride + k, tok)

    hit_bool = all_hit != 0
    tl.store(hit_out_ptr, hit_bool)
    tl.store(miss_out_ptr, ~hit_bool)


@triton.jit
def _hybrid_suffix_apply_kernel(
    draft_tokens_ptr,  # *int64 [max_reqs, draft_stride]
    draft_stride,
    suffix_drafts_ptr,  # *int64 [max_reqs, suffix_stride]
    suffix_stride,
    hit_ptr,  # *bool scalar
    stats_enabled_ptr,  # *bool scalar
    hist_ptr,  # *int64 [2] -> [miss, hit]
    NUM_REQS: tl.constexpr,
    K: tl.constexpr,
):
    """Overwrite ``draft_tokens`` with matched suffix tokens when ``hit_ptr``."""
    hit = tl.load(hit_ptr) != 0
    stats_enabled = tl.load(stats_enabled_ptr) != 0
    if hit:
        for r in tl.static_range(NUM_REQS):
            for s in tl.static_range(K):
                tok = tl.load(suffix_drafts_ptr + r * suffix_stride + s)
                tl.store(draft_tokens_ptr + r * draft_stride + s, tok)

    if stats_enabled:
        idx = 1 if hit else 0
        prev = tl.load(hist_ptr + idx)
        tl.store(hist_ptr + idx, prev + 1)


class HybridSuffixMatcher:
    """GPU local-history suffix matcher driving the MTP conditional skip gate."""

    def __init__(
        self,
        max_reqs: int,
        max_model_len: int,
        num_speculative_steps: int,
        min_match: int,
        min_draft: int,
        max_depth: int,
        device: torch.device,
    ) -> None:
        self.max_reqs = max_reqs
        self.max_model_len = max_model_len
        self.lp1 = max_model_len + 1
        self.num_speculative_steps = num_speculative_steps
        self.min_match = min_match
        self.min_draft = min_draft
        self.max_depth = max(min_match, max_depth)
        self.block_l = _SCAN_BLOCK
        self.max_n_blocks = max(1, (max_model_len + self.block_l - 1) // self.block_l)
        self.scratch = torch.zeros(
            (max_reqs, self.max_n_blocks), dtype=torch.int64, device=device
        )

    def match(
        self,
        token_ids: torch.Tensor,
        total_len: torch.Tensor,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor,
        num_reqs: int,
        max_seq_len: int,
        out_drafts: torch.Tensor,
        hit_out: torch.Tensor,
        miss_out: torch.Tensor,
    ) -> None:
        """Scan local history on GPU and write ``out_drafts`` + bool predicates."""
        if (
            num_reqs <= 0
            or num_reqs > self.max_reqs
            or max_seq_len < self.min_match + self.min_draft
        ):
            hit_out.fill_(False)
            miss_out.fill_(True)
            return

        active_n_blocks = min(
            self.max_n_blocks,
            max(1, (max_seq_len - self.min_draft + self.block_l) // self.block_l),
        )
        _hybrid_suffix_scan_kernel[(num_reqs, active_n_blocks)](
            token_ids,
            token_ids.stride(0),
            idx_mapping[:num_reqs],
            total_len,
            num_sampled[:num_reqs],
            self.scratch,
            self.scratch.stride(0),
            self.lp1,
            MIN_MATCH=self.min_match,
            MIN_DRAFT=self.min_draft,
            MAX_DEPTH=self.max_depth,
            BLOCK=self.block_l,
            num_warps=4,
        )
        _hybrid_suffix_select_kernel[(1,)](
            token_ids,
            token_ids.stride(0),
            idx_mapping[:num_reqs],
            total_len,
            num_sampled[:num_reqs],
            self.scratch,
            self.scratch.stride(0),
            out_drafts,
            out_drafts.stride(0),
            hit_out,
            miss_out,
            active_n_blocks,
            self.lp1,
            NUM_REQS=num_reqs,
            K=self.num_speculative_steps,
            MIN_MATCH=self.min_match,
            MIN_DRAFT=self.min_draft,
            REDUCE_BLOCK=_REDUCE_BLOCK,
            num_warps=1,
        )
