# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in draft leaf: `VLLM_MISTRAL5_DRAFT_LEAF=1` (default off).

A *leaf* is the draft head's second choice for one chain position, verified in the
same round as the chain, as an alternative to that chain token. It takes the first
verify row that early exit leaves empty. A full chain has no empty row: there the
leaf takes the place of the last chain token, if it is likelier to be of use.

Rows of one request's verify window (always 1+K): row 0 is the last sampled token,
rows 1..k the chain, row L = k+1 the leaf. The leaf's parent is row i < k, so the
leaf is an alternative to the chain token in row i+1. The target must compute row L
as if it were row i+1 of a plain chain:

  - GDP convolution: its three earlier inputs are those of rows i-2..i;
  - GDP recurrence: it starts from the state after row i, not after row k;
  - sparse attention: it sees positions up to row i, and itself.

The leaf hits when the target accepts exactly i chain tokens and its own next
token is the leaf. The round then also emits the target's token after the leaf,
and everything row L wrote is moved to row i+1. From there on the round looks
like a plain one whose chain contained the leaf.

`ctl` (int32[requests, 4], on the GPU) carries (L, i, hit, i+1) per window. L = -1
means no leaf: every kernel then does nothing. It is read inside the verify CUDA
graph.

Up to MAX_LEAF_REQS requests, all decoding with K drafts at temperature 0. Every
other round drops its leaves before the verify inputs are built. So does a round with
a grammar, which every chat request has with the Mistral parser, unless
`VLLM_MISTRAL5_DRAFT_LEAF_GRAMMAR=1` (default off): then the scheduler computes the
mask of the leaf's row too, see `draft_leaf_scheduler.py`.

`VLLM_MISTRAL5_DRAFT_LEAF_FUSED=1` (default off) gives the same bits with fewer
launches: the GDP convolution treats the leaf row in its own update kernel, and the
draft head's two reduction kernels find the second choice next to the first.
"""

import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode import stage_check

logger = init_logger(__name__)

ENV_DRAFT_LEAF = "VLLM_MISTRAL5_DRAFT_LEAF"
ENV_DRAFT_LEAF_GRAMMAR = "VLLM_MISTRAL5_DRAFT_LEAF_GRAMMAR"
ENV_DRAFT_LEAF_FUSED = "VLLM_MISTRAL5_DRAFT_LEAF_FUSED"
_FALSY = frozenset(("", "0", "false", "no", "off"))

# Leaf kernels are recorded only in verify graphs of up to this many requests, each
# with 1+K rows, at most MAX_LEAF_ROWS.
MAX_LEAF_REQS = 4
MAX_LEAF_ROWS = 8
# To the scheduler a leaf `token` with parent row `parent` travels as
# -2 - (token * LEAF_CODE_RADIX + parent).
LEAF_CODE_RADIX = MAX_LEAF_ROWS

# How a move job finds the storage of a row (see `_draft_leaf.cu`).
JOB_KV, JOB_STATE, JOB_CONV = 0, 1, 2
_CHUNK_ELEMS = 2048
_GRAMMAR_REASON = f"a grammar, as every chat request has ({ENV_DRAFT_LEAF_GRAMMAR}=0)"
_MAX_GROUPS = 16


def is_draft_leaf_enabled() -> bool:
    return os.environ.get(ENV_DRAFT_LEAF, "0").strip().lower() not in _FALSY


def is_draft_leaf_grammar_enabled() -> bool:
    return os.environ.get(ENV_DRAFT_LEAF_GRAMMAR, "0").strip().lower() not in _FALSY


def is_draft_leaf_fused_enabled() -> bool:
    return os.environ.get(ENV_DRAFT_LEAF_FUSED, "0").strip().lower() not in _FALSY


# ---------------------------------------------------------------------------
# Draft side: second choices and the choice of the leaf
# ---------------------------------------------------------------------------


@triton.jit
def _pack_local_second_kernel(
    logits_ptr,
    logits_stride,
    valid_v,
    ids_ptr,
    vocab_start,
    quad_ptr,
    out_ptr,
    HAS_IDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Append this shard's best token other than its winner to the winner's quad."""
    row = tl.program_id(0).to(tl.int64)
    top_id = tl.load(quad_ptr + row * 4 + 1)
    best_val = tl.full((), float("-inf"), tl.float32)
    best_id = tl.full((), -1.0, tl.float32)
    for start in range(0, valid_v, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < valid_v
        if HAS_IDS:
            ids = tl.load(ids_ptr + cols, mask=mask, other=-1).to(tl.float32)
        else:
            ids = (cols + vocab_start).to(tl.float32)
        vals = tl.load(
            logits_ptr + row * logits_stride + cols, mask=mask, other=float("-inf")
        ).to(tl.float32)
        vals = tl.where((vals == vals) & (ids != top_id), vals, float("-inf"))
        block_val = tl.max(vals, axis=0)
        # Smallest column on ties, as the winner's reduction does.
        first = tl.min(tl.where(vals == block_val, tl.arange(0, BLOCK), BLOCK - 1), axis=0)
        block_id = tl.sum(tl.where(tl.arange(0, BLOCK) == first, ids, 0.0), axis=0)
        better = block_val > best_val
        best_id = tl.where(better, block_id, best_id)
        best_val = tl.where(better, block_val, best_val)
    lane = tl.arange(0, 4)
    tl.store(out_ptr + row * 8 + lane, tl.load(quad_ptr + row * 4 + lane))
    tl.store(out_ptr + row * 8 + 4, best_val)
    tl.store(out_ptr + row * 8 + 5, best_id)
    tl.store(out_ptr + row * 8 + 6, 0.0)
    tl.store(out_ptr + row * 8 + 7, 0.0)


@triton.jit
def _select_second_kernel(
    gathered_ptr,
    top_ids_ptr,
    top_probs_ptr,
    draft_step_ptr,
    second_ids_ptr,
    second_probs_ptr,
    TP_SIZE: tl.constexpr,
    K: tl.constexpr,
):
    """The best token over all shards other than the drafted one, and its
    probability: p(top) * exp(second - top)."""
    row = tl.program_id(0).to(tl.int64)
    top_id = tl.load(top_ids_ptr + row).to(tl.float32)
    base = gathered_ptr + row * TP_SIZE * 8
    top_val = tl.full((), float("-inf"), tl.float32)
    best_val = tl.full((), float("-inf"), tl.float32)
    best_id = tl.full((), -1.0, tl.float32)
    for rank in tl.static_range(TP_SIZE):
        top_val = tl.maximum(top_val, tl.load(base + rank * 8))
        for lane in tl.static_range(2):
            val = tl.load(base + rank * 8 + lane * 4)
            idx = tl.load(base + rank * 8 + lane * 4 + 1)
            better = (idx != top_id) & (val > best_val)
            best_id = tl.where(better, idx, best_id)
            best_val = tl.where(better, val, best_val)
    prob = tl.load(top_probs_ptr + row) * tl.exp(best_val - top_val)
    step = tl.load(draft_step_ptr)
    tl.store(second_ids_ptr + row * K + step, best_id.to(tl.int64))
    tl.store(second_probs_ptr + row * K + step, prob)


@triton.jit
def _choose_leaf_kernel(
    draft_tokens_ptr,
    draft_tokens_stride,
    actual_k_ptr,
    conf_ptr,
    conf_stride,
    second_ids_ptr,
    second_probs_ptr,
    proposed_ptr,
    gaps_ptr,
    step_probs_ptr,
    K: tl.constexpr,
    EARLY_EXIT: tl.constexpr,
    FROM_GAPS: tl.constexpr,
):
    """One request per program. The leaf is the second choice with the highest (chance
    that the chain gets there) * (its own probability). It goes to draft column k if
    the chain stopped at k < K. Otherwise it replaces the last chain token, if the
    chance that this one is accepted is lower. FROM_GAPS: first compute the second
    choices' probabilities as `_select_second_kernel` does, from the winners'."""
    row = tl.program_id(0).to(tl.int64)
    if EARLY_EXIT:
        k = tl.load(actual_k_ptr).to(tl.int32)
    else:
        k = tl.full((), K, tl.int32)
    col = tl.minimum(k, K - 1)
    reach = tl.full((), 1.0, tl.float32)
    best = tl.full((), -1.0, tl.float32)
    parent = tl.full((), -1, tl.int32)
    token = tl.full((), -1, tl.int64)
    for s in tl.static_range(K):
        if FROM_GAPS:
            prob = tl.load(step_probs_ptr + row * K + s) * tl.exp(
                tl.load(gaps_ptr + row * K + s)
            )
            tl.store(second_probs_ptr + row * K + s, prob)
        else:
            prob = tl.load(second_probs_ptr + row * K + s)
        score = reach * prob
        better = (s < col) & (score > best)
        best = tl.where(better, score, best)
        parent = tl.where(better, s, parent)
        token = tl.where(better, tl.load(second_ids_ptr + row * K + s), token)
        reach = reach * tl.load(conf_ptr + row * conf_stride + s)
    # With k == K, `reach` is now the chance that the whole chain is accepted.
    found = (token >= 0) & ((k < K) | (best > reach))
    if found:
        tl.store(draft_tokens_ptr + row * draft_tokens_stride + col, token)
    tl.store(proposed_ptr + row * 2, tl.where(found, col, -1))
    tl.store(proposed_ptr + row * 2 + 1, tl.where(found, parent, -1))


@triton.jit
def _encode_leaf_kernel(
    draft_tokens_ptr, draft_tokens_stride, proposed_ptr, RADIX: tl.constexpr
):
    """Write the leaf with its parent as one number below -1, for the scheduler."""
    row = tl.program_id(0).to(tl.int64)
    col = tl.load(proposed_ptr + row * 2)
    parent = tl.load(proposed_ptr + row * 2 + 1).to(tl.int64)
    if col >= 0:
        cell = draft_tokens_ptr + row * draft_tokens_stride + col
        token = tl.load(cell)
        if token >= 0:
            tl.store(cell, -2 - (token * RADIX + parent))


# ---------------------------------------------------------------------------
# Verify side
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["slot", "window"])
def _arm_leaf_kernel(
    draft_tokens_ptr,
    draft_tokens_stride,
    slot_leaf_ptr,
    ctl_ptr,
    slot,
    window,
    ALLOWED: tl.constexpr,
):
    """Publish the slot's leaf for its window of this round, or take it out of the
    drafts."""
    leaf = slot_leaf_ptr + slot * 2
    col = tl.load(leaf)
    parent = tl.load(leaf + 1)
    if col >= 0:
        cell = draft_tokens_ptr + slot * draft_tokens_stride + col
        if ALLOWED:
            ok = tl.load(cell) >= 0
            tl.store(ctl_ptr + window * 4, tl.where(ok, col + 1, -1))
            tl.store(ctl_ptr + window * 4 + 1, tl.where(ok, parent, -1))
        else:
            tl.store(cell, -1)
        tl.store(leaf, -1)


@triton.jit
def _leaf_conv_row_kernel(
    ctl_ptr,
    state_indices_ptr,
    stride_window,
    conv_state_ptr,
    weight_ptr,
    out_ptr,
    stride_state_slot,
    stride_state_dim,
    stride_state_col,
    stride_w_dim,
    stride_w_width,
    stride_out_row,
    dim,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Recompute the convolution of the leaf row from its own three predecessors.

    After `causal_conv1d_update`, state column 2+t holds the input of row t, and
    columns 0-1 the two inputs before row 0. The arithmetic below is the update
    kernel's for width 4, so the result has the same bits as in a plain chain.
    """
    window = tl.program_id(1).to(tl.int64)
    leaf_row = tl.load(ctl_ptr + window * 4).to(tl.int64)
    if leaf_row < 0:
        return
    parent = tl.load(ctl_ptr + window * 4 + 1).to(tl.int64)
    slot = tl.load(state_indices_ptr + window * stride_window).to(tl.int64)
    if slot <= 0:
        return
    feats = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = feats < dim
    state = conv_state_ptr + slot * stride_state_slot + feats * stride_state_dim
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for j in tl.static_range(4):
        if j == 3:
            col = leaf_row + 2
        else:
            col = parent + j
        x = tl.load(state + col * stride_state_col, mask=mask, other=0.0)
        w = tl.load(weight_ptr + feats * stride_w_dim + j * stride_w_width, mask=mask, other=0.0)
        acc += x.to(tl.float32) * w.to(tl.float32)
    acc = acc / (1 + tl.exp(-acc))
    out_row = window * WINDOW + leaf_row
    tl.store(out_ptr + out_row * stride_out_row + feats, acc, mask=mask)


@triton.jit
def _leaf_conv_update_kernel(
    ctl_ptr,
    x_ptr,
    weight_ptr,
    conv_state_ptr,
    state_indices_ptr,
    accepted_ptr,
    starts_ptr,
    dim,
    stride_x_row,
    stride_w_dim,
    stride_w_width,
    stride_state_slot,
    stride_state_dim,
    stride_state_col,
    stride_window,
    BLOCK: tl.constexpr,
):
    """`_causal_conv1d_update_kernel` (width 4, SiLU, speculative windows, in place)
    and `_leaf_conv_row_kernel` in one pass, with the arithmetic of both.

    The inputs of rows i-2..i are at hand when the loop reaches row i+1. They are kept
    for row L; the rows after L still see the chain, as they do without this kernel.
    """
    window = tl.program_id(1).to(tl.int64)
    slot = tl.load(state_indices_ptr + window * stride_window).to(tl.int64)
    if slot == 0:
        return
    start = tl.load(starts_ptr + window).to(tl.int64)
    rows = (tl.load(starts_ptr + window + 1).to(tl.int64) - start).to(tl.int32)
    if rows <= 0:
        return
    leaf_row = tl.load(ctl_ptr + window * 4).to(tl.int32)
    after_parent = tl.load(ctl_ptr + window * 4 + 1).to(tl.int32) + 1
    first = tl.load(accepted_ptr + window).to(tl.int64) - 1

    feats = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = feats < dim
    state = conv_state_ptr + slot * stride_state_slot + feats * stride_state_dim
    col0 = tl.load(state + first * stride_state_col, mask=mask, other=0.0)
    col1 = tl.load(state + (first + 1) * stride_state_col, mask=mask, other=0.0)
    col2 = tl.load(state + (first + 2) * stride_state_col, mask=mask, other=0.0)
    weight = weight_ptr + feats * stride_w_dim
    w0 = tl.load(weight, mask=mask, other=0.0)
    w1 = tl.load(weight + stride_w_width, mask=mask, other=0.0)
    w2 = tl.load(weight + 2 * stride_w_width, mask=mask, other=0.0)
    w3 = tl.load(weight + 3 * stride_w_width, mask=mask, other=0.0)
    # The new columns 0.. overlap the old ones that other threads may still read.
    tl.debug_barrier()
    tl.store(state, col1, mask=mask)
    tl.store(state + stride_state_col, col2, mask=mask)

    kept0, kept1, kept2 = col0, col1, col2
    for row in tl.range(rows):
        cells = x_ptr + (start + row) * stride_x_row + feats
        x = tl.load(cells, mask=mask, other=0.0)
        tl.debug_barrier()  # the output takes the place of the input
        tl.store(state + (row + 2) * stride_state_col, x, mask=mask)
        here = row == after_parent
        kept0 = tl.where(here, col0, kept0)
        kept1 = tl.where(here, col1, kept1)
        kept2 = tl.where(here, col2, kept2)
        is_leaf = row == leaf_row
        x0 = tl.where(is_leaf, kept0, col0)
        x1 = tl.where(is_leaf, kept1, col1)
        x2 = tl.where(is_leaf, kept2, col2)
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        acc += x0.to(tl.float32) * w0.to(tl.float32)
        acc += x1.to(tl.float32) * w1.to(tl.float32)
        acc += x2.to(tl.float32) * w2.to(tl.float32)
        acc += x.to(tl.float32) * w3.to(tl.float32)
        acc = acc / (1 + tl.exp(-acc))
        tl.store(cells, acc, mask=mask)
        col0 = col1
        col1 = col2
        col2 = x


@triton.jit
def _leaf_topk_input_kernel(
    ctl_ptr,
    logits_ptr,
    logits_stride,
    seq_lens_ptr,
    row_lens_ptr,
    WINDOW: tl.constexpr,
):
    """Shorten the leaf row to its plain-chain length: positions up to its parent,
    then its own score, which moves next to them."""
    row = tl.program_id(0)
    ctl = ctl_ptr + (row // WINDOW) * 4
    n = tl.load(seq_lens_ptr + row)
    leaf_row = tl.load(ctl)
    if row % WINDOW == leaf_row:
        own = n - leaf_row + tl.load(ctl + 1)
        base = logits_ptr + row.to(tl.int64) * logits_stride
        tl.store(base + own, tl.load(base + (n - 1)))
        n = own + 1
    tl.store(row_lens_ptr + row, n)


@triton.jit
def _leaf_topk_output_kernel(
    ctl_ptr,
    seq_lens_ptr,
    indices_ptr,
    indices_stride,
    topk,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Point the leaf row's own entry back at the position that holds its KV."""
    window = tl.program_id(1)
    leaf_row = tl.load(ctl_ptr + window * 4)
    if leaf_row < 0:
        return
    row = window * WINDOW + leaf_row
    n = tl.load(seq_lens_ptr + row)
    own = n - leaf_row + tl.load(ctl_ptr + window * 4 + 1)
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < topk
    cells = indices_ptr + row.to(tl.int64) * indices_stride + cols
    found = tl.load(cells, mask=mask, other=-1)
    tl.store(cells, tl.where(found == own, n - 1, found), mask=mask)


# Key split (long contexts): rank r scores only the positions of its own groups of
# INTERLEAVE tokens, packed next to each other. The leaf row must not see the chain
# tokens after its parent, positions n-L+i .. n-2. Its own position n-1 stays.


@triton.jit
def _leaf_split_hide_kernel(
    ctl_ptr,
    logits_ptr,
    logits_stride,
    seq_lens_ptr,
    WINDOW: tl.constexpr,
    TP_RANK: tl.constexpr,
    TP_WORLD: tl.constexpr,
    INTERLEAVE: tl.constexpr,
):
    """Before this rank's top-k: hidden positions lose against every other one."""
    window = tl.program_id(0)
    leaf_row = tl.load(ctl_ptr + window * 4)
    if leaf_row < 0:
        return
    row = window * WINDOW + leaf_row
    n = tl.load(seq_lens_ptr + row)
    base = logits_ptr + row.to(tl.int64) * logits_stride
    for position in range(n - leaf_row + tl.load(ctl_ptr + window * 4 + 1), n - 1):
        group = position // INTERLEAVE
        if group % TP_WORLD == TP_RANK:
            col = (group // TP_WORLD) * INTERLEAVE + position % INTERLEAVE
            tl.store(base + col, float("-inf"))


@triton.jit
def _leaf_split_drop_kernel(
    ctl_ptr,
    seq_lens_ptr,
    indices_ptr,
    indices_stride,
    topk,
    WINDOW: tl.constexpr,
    TP_RANK: tl.constexpr,
    TP_WORLD: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """After it: a rank with fewer positions than k selects hidden ones all the same.
    They become empty candidates (-1), as beyond a row's length."""
    window = tl.program_id(1)
    leaf_row = tl.load(ctl_ptr + window * 4)
    if leaf_row < 0:
        return
    row = window * WINDOW + leaf_row
    n = tl.load(seq_lens_ptr + row)
    first = n - leaf_row + tl.load(ctl_ptr + window * 4 + 1)
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < topk
    cells = indices_ptr + row.to(tl.int64) * indices_stride + cols
    found = tl.load(cells, mask=mask, other=-1)
    local = tl.maximum(found, 0)
    group = (local // INTERLEAVE) * TP_WORLD + TP_RANK
    position = group * INTERLEAVE + local % INTERLEAVE
    hidden = (position >= first) & (position < n - 1)
    tl.store(cells, tl.where(hidden, -1, found), mask=mask)


@triton.jit
def _leaf_verify_kernel(
    ctl_ptr,
    sampled_ptr,
    sampled_stride,
    num_sampled_ptr,
    target_ptr,
    drafts_ptr,
    cu_num_logits_ptr,
):
    """Greedy verification of one request (program) with a leaf in row L.

    The chain is accepted only up to its own length L-1. The stock rule would go
    on and take row L for the next chain token, although it was computed from
    another parent.
    """
    request = tl.program_id(0)
    start = tl.load(cu_num_logits_ptr + request)
    num_drafts = tl.load(cu_num_logits_ptr + request + 1) - start - 1
    ctl = ctl_ptr + request * 4
    sampled = sampled_ptr + request * sampled_stride
    targets = target_ptr + start
    drafts = drafts_ptr + start
    leaf_row = tl.load(ctl).to(tl.int32)
    parent = tl.load(ctl + 1).to(tl.int32)
    chain = tl.where(leaf_row >= 0, leaf_row - 1, num_drafts).to(tl.int32)
    accepted = tl.full((), 0, tl.int32)
    verifying = tl.full((), 1, tl.int32)
    for row in range(chain):
        target = tl.load(targets + row).to(tl.int64)
        draft = tl.load(drafts + row + 1).to(tl.int64)
        if verifying != 0:
            tl.store(sampled + row, target)
        ok = (target == draft) & (draft >= 0)
        verifying = verifying * ok.to(tl.int32)
        accepted = accepted + verifying
    if accepted == chain:
        tl.store(sampled + chain, tl.load(targets + chain).to(tl.int64))
    hit = tl.full((), 0, tl.int32)
    if leaf_row >= 0:
        leaf = tl.load(drafts + leaf_row).to(tl.int64)
        wanted = tl.load(targets + parent).to(tl.int64)
        hit = ((accepted == parent) & (leaf == wanted) & (leaf >= 0)).to(tl.int32)
        if hit != 0:
            tl.store(
                sampled + parent + 1, tl.load(targets + leaf_row).to(tl.int64)
            )
    tl.store(num_sampled_ptr + request, accepted + 1 + hit)
    tl.store(ctl + 2, hit)
    tl.store(ctl + 3, parent + 1)


@triton.jit
def _disarm_leaf_kernel(ctl_ptr, input_ids_ptr, WINDOW: tl.constexpr):
    """No leaf verdict this round: make the stock sampler reject the leaf rows."""
    window = tl.program_id(0)
    leaf_row = tl.load(ctl_ptr + window * 4)
    if leaf_row >= 0:
        tl.store(input_ids_ptr + window * WINDOW + leaf_row, -1)
    tl.store(ctl_ptr + window * 4, -1)
    tl.store(ctl_ptr + window * 4 + 2, 0)


@triton.jit
def _move_leaf_row_kernel(
    ctl_ptr,
    hidden_ptr,
    hidden_stride,
    hidden_size,
    input_ids_ptr,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """On a hit, the draft head reads the leaf's hidden state and token in row i+1."""
    window = tl.program_id(1).to(tl.int64)
    ctl = ctl_ptr + window * 4
    if tl.load(ctl + 2) <= 0:
        return
    src = window * WINDOW + tl.load(ctl)
    dst = window * WINDOW + tl.load(ctl + 3)
    part = tl.program_id(0)
    cols = part * BLOCK + tl.arange(0, BLOCK)
    mask = cols < hidden_size
    row = tl.load(hidden_ptr + src * hidden_stride + cols, mask=mask, other=0.0)
    tl.store(hidden_ptr + dst * hidden_stride + cols, row, mask=mask)
    if part == 0:
        tl.store(input_ids_ptr + dst, tl.load(input_ids_ptr + src))


# ---------------------------------------------------------------------------
# The move of everything row L wrote (state, conv inputs, KV, indexer keys)
# ---------------------------------------------------------------------------


def _load_library() -> ctypes.CDLL:
    from vllm.models.mistral.mistral_large5.nvidia import sm121_glue_fusion as glue

    source = Path(__file__).with_name("_draft_leaf.cu")
    arch = glue._cuda_arch_flag()
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    out_dir = glue._cache_dir().with_name("draft_leaf")
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / f"draft_leaf_{arch}_{digest}.so"
    if not so_path.is_file():
        fd, tmp_name = tempfile.mkstemp(suffix=".so", dir=str(out_dir))
        os.close(fd)
        try:
            subprocess.run(
                ["nvcc", "-O3", f"-arch={arch}", "--compiler-options", "-fPIC"]
                + ["-shared", str(source), "-o", tmp_name],
                check=True,
                capture_output=True,
                text=True,
            )
            os.replace(tmp_name, so_path)
        except subprocess.CalledProcessError as error:
            os.unlink(tmp_name)
            raise RuntimeError(f"nvcc failed on {source}:\n{error.stderr}") from error
    lib = ctypes.CDLL(str(so_path))
    lib.draft_leaf_launch_move.restype = ctypes.c_int
    lib.draft_leaf_launch_move.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    return lib


def move_job(
    kind: int,
    group: int,
    base: int,
    block_stride: int,
    row_stride: int,
    elem_stride: int,
    elem_bytes: int,
    count: int,
    page: int = 1,
) -> tuple[list[int], int]:
    """One storage area that keeps something per row; all strides in bytes."""
    if elem_bytes not in (2, 4, 16) or base % elem_bytes or count <= 0:
        raise ValueError(f"bad move job: {base=} {elem_bytes=} {count=}")
    return [
        base, block_stride, row_stride, elem_stride, page, group, kind, elem_bytes
    ], count


def chunk_jobs(jobs: list[tuple[list[int], int]]) -> list[list[int]]:
    """`[job, first element, elements, 0]` per launched block."""
    return [
        [index, first, min(_CHUNK_ELEMS, count - first), 0]
        for index, (_, count) in enumerate(jobs)
        for first in range(0, count, _CHUNK_ELEMS)
    ]


def _kv_jobs(cache: torch.Tensor, group: int) -> list[tuple[list[int], int]]:
    """Attention rows: `[blocks, page, row]` with contiguous rows."""
    size = cache.element_size()
    row_bytes = cache.shape[2] * size
    if cache.stride(2) != 1 or row_bytes % 4:
        raise RuntimeError(f"{ENV_DRAFT_LEAF}: unsupported KV layout {cache.shape}")
    return [
        move_job(
            JOB_KV, group, cache.data_ptr(), cache.stride(0) * size,
            cache.stride(1) * size, 4, 4, row_bytes // 4, cache.shape[1],
        )
    ]


def _indexer_jobs(cache: torch.Tensor, group: int) -> list[tuple[list[int], int]]:
    """Indexer keys: a page holds all rows of 128 FP8 values, then all 4-byte scales."""
    if cache.element_size() != 1 or cache.shape[2] != 132 or cache.stride(2) != 1:
        raise RuntimeError(f"{ENV_DRAFT_LEAF}: unsupported indexer cache {cache.shape}")
    base, stride, page = cache.data_ptr(), cache.stride(0), cache.shape[1]
    return [
        move_job(JOB_KV, group, base, stride, 128, 4, 4, 32, page),
        move_job(JOB_KV, group, base + page * 128, stride, 4, 4, 4, 1, page),
    ]


def _state_jobs(
    conv: torch.Tensor, state: torch.Tensor, group: int
) -> list[tuple[list[int], int]]:
    """GDP: the recurrent state of a row's slot, and its convolution input."""
    size = conv.element_size()
    if state.element_size() != 4 or not state[0].is_contiguous():
        raise RuntimeError(f"{ENV_DRAFT_LEAF}: unsupported GDP state {state.shape}")
    return [
        move_job(
            JOB_STATE, group, state.data_ptr(), state.stride(0) * 4, 0, 16, 16,
            state[0].numel() // 4,
        ),
        move_job(
            JOB_CONV, group, conv.data_ptr(), conv.stride(0) * size,
            conv.stride(2) * size, conv.stride(1) * size, size, conv.shape[1],
        ),
    ]


# ---------------------------------------------------------------------------
# Host side
# ---------------------------------------------------------------------------

# Set by `DraftLeaf.bind_target`; read by the target's GDP and indexer layers.
_TARGET: "DraftLeaf | None" = None


def _in_full_graph() -> bool:
    """Verify rounds with leaves replay whole-model graphs only. A piecewise prompt
    graph of the same width must not count: it may leave out layers."""
    from vllm.config.compilation import CUDAGraphMode
    from vllm.forward_context import get_forward_context

    return get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL


def target_leaf_ctl(
    layer_name: str, num_rows: int, num_requests: int | None = None
) -> torch.Tensor | None:
    """The control rows of a batch, one per window of 1+K rows, if `layer_name`
    belongs to the target and the batch can carry leaves, else None (always None
    with the flag off)."""
    if _TARGET is None or layer_name not in _TARGET.leaf_layers:
        return None
    windows, rest = divmod(num_rows, _TARGET.num_steps + 1)
    if (
        rest
        or not 1 <= windows <= MAX_LEAF_REQS
        or num_requests not in (None, windows)
    ):
        return None
    if torch.cuda.is_current_stream_capturing() and _in_full_graph():
        from vllm.models.kimi_k3.common.dsa_cache import get_key_split_capture_mode

        # With the dual indexer graphs, one width has a short and a long graph.
        graph = (num_rows, get_key_split_capture_mode())
        if graph not in _TARGET.recorded:
            from vllm.forward_context import get_forward_context

            _TARGET.check_slots(get_forward_context().attn_metadata)
        _TARGET.recorded.setdefault(graph, set()).add(layer_name)
    return _TARGET.ctl[:windows]


def leaf_conv_row(
    ctl: torch.Tensor,
    state_indices: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Fix the leaf rows of `out` ([rows, dim]) after `causal_conv1d_update`."""
    assert weight.shape[1] == 4 and out.stride(1) == 1
    assert conv_state.dtype == out.dtype
    windows, dim = ctl.shape[0], out.shape[1]
    _leaf_conv_row_kernel[(triton.cdiv(dim, 256), windows)](
        ctl,
        state_indices,
        state_indices.stride(0),
        conv_state,
        weight,
        out,
        *conv_state.stride(),
        *weight.stride(),
        out.stride(0),
        dim,
        WINDOW=out.shape[0] // windows,
        BLOCK=256,
        num_warps=4,
    )


def leaf_conv_update(
    ctl: torch.Tensor | None,
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> bool:
    """VLLM_MISTRAL5_DRAFT_LEAF_FUSED=1: `causal_conv1d_update` of `x` ([rows, dim], in
    place) and `leaf_conv_row` in one launch. False if the caller must run those two."""
    if (
        ctl is None
        or not is_draft_leaf_fused_enabled()
        or weight.shape[1] != 4
        or not x.dtype == conv_state.dtype == weight.dtype
        or x.stride(1) != 1
    ):
        return False
    dim = x.shape[1]
    _leaf_conv_update_kernel[(triton.cdiv(dim, 256), ctl.shape[0])](
        ctl,
        x,
        weight,
        conv_state,
        state_indices,
        num_accepted_tokens,
        query_start_loc,
        dim,
        x.stride(0),
        *weight.stride(),
        *conv_state.stride(),
        state_indices.stride(0),
        BLOCK=256,
        num_warps=4,
    )
    return True


def leaf_topk_input(
    ctl: torch.Tensor, logits: torch.Tensor, seq_lens: torch.Tensor
) -> torch.Tensor:
    """Give the leaf rows the logits of a plain chain; returns the row lengths."""
    rows = logits.shape[0]
    if seq_lens.numel() != rows or logits.stride(1) != 1:
        raise RuntimeError(f"{ENV_DRAFT_LEAF}: expected one indexer length per row")
    flat = seq_lens.reshape(-1).contiguous()
    row_lens = torch.empty_like(flat)
    _leaf_topk_input_kernel[(rows,)](
        ctl,
        logits,
        logits.stride(0),
        flat,
        row_lens,
        WINDOW=rows // ctl.shape[0],
        num_warps=1,
    )
    return row_lens.view(seq_lens.shape)


def leaf_topk_output(
    ctl: torch.Tensor, seq_lens: torch.Tensor, topk_indices: torch.Tensor
) -> None:
    if is_draft_leaf_fused_enabled():
        from vllm.models.mistral.mistral_large5.nvidia import short_indexer

        if short_indexer.fill_follows:
            return  # `causal_indices` runs next and does this in its own launch
    windows, topk = ctl.shape[0], topk_indices.shape[1]
    _leaf_topk_output_kernel[(triton.cdiv(topk, 512), windows)](
        ctl,
        seq_lens.reshape(-1).contiguous(),
        topk_indices,
        topk_indices.stride(0),
        topk,
        WINDOW=topk_indices.shape[0] // windows,
        BLOCK=512,
        num_warps=4,
    )


def leaf_split_hide(
    ctl: torch.Tensor,
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    tp_rank: int,
    tp_world_size: int,
    interleave: int,
) -> None:
    """Key split: `logits` are this rank's, `seq_lens` the whole contexts'."""
    rows = logits.shape[0]
    if seq_lens.numel() != rows or logits.stride(1) != 1:
        raise RuntimeError(f"{ENV_DRAFT_LEAF}: expected one indexer length per row")
    _leaf_split_hide_kernel[(ctl.shape[0],)](
        ctl,
        logits,
        logits.stride(0),
        seq_lens.reshape(-1).contiguous(),
        WINDOW=rows // ctl.shape[0],
        TP_RANK=tp_rank,
        TP_WORLD=tp_world_size,
        INTERLEAVE=interleave,
        num_warps=1,
    )


def leaf_split_drop(
    ctl: torch.Tensor,
    seq_lens: torch.Tensor,
    local_indices: torch.Tensor,
    tp_rank: int,
    tp_world_size: int,
    interleave: int,
) -> None:
    """Key split: clean this rank's candidates before they are exchanged."""
    windows, topk = ctl.shape[0], local_indices.shape[1]
    _leaf_split_drop_kernel[(triton.cdiv(topk, 512), windows)](
        ctl,
        seq_lens.reshape(-1).contiguous(),
        local_indices,
        local_indices.stride(0),
        topk,
        WINDOW=local_indices.shape[0] // windows,
        TP_RANK=tp_rank,
        TP_WORLD=tp_world_size,
        INTERLEAVE=interleave,
        BLOCK=512,
        num_warps=4,
    )


def leaf_indexer_warm_up(
    ctl: torch.Tensor,
    seq_lens: torch.Tensor,
    topk_indices: torch.Tensor,
    tp_rank: int,
    tp_world_size: int,
    interleave: int,
) -> None:
    """Compile all indexer leaf kernels before graph capture. An eager run takes only
    one of the two indexer paths. `ctl` holds no leaf, so nothing changes."""
    rank_groups = (tp_rank, tp_world_size, interleave)
    for dtype in (torch.bfloat16, torch.float32):
        logits = torch.zeros((seq_lens.numel(), 64), dtype=dtype, device=ctl.device)
        leaf_topk_input(ctl, logits, seq_lens)
        leaf_split_hide(ctl, logits, seq_lens, *rank_groups)
    leaf_topk_output(ctl, seq_lens, topk_indices)
    leaf_split_drop(ctl, seq_lens, topk_indices, *rank_groups)


class DraftLeaf:
    """Buffers and per-round bookkeeping of the draft leaf, one per model runner."""

    def __init__(self, max_num_reqs: int, num_steps: int, device: Any) -> None:
        self.num_steps = num_steps
        self.window = num_steps + 1  # verify rows per request
        self.second_ids = torch.full(
            (max_num_reqs, num_steps), -1, dtype=torch.int64, device=device
        )
        self.second_probs = torch.zeros(
            (max_num_reqs, num_steps), dtype=torch.float32, device=device
        )
        # VLLM_MISTRAL5_DRAFT_LEAF_FUSED: what the reduction kernel leaves for `choose`,
        # the second choice's distance in logits and the first choice's probability.
        self.fused = is_draft_leaf_fused_enabled()
        self._second_gaps = torch.zeros_like(self.second_probs)
        self._step_probs = torch.zeros_like(self.second_probs)
        # (draft column, parent row) of the leaves proposed last, or -1.
        self.proposed = torch.full(
            (max_num_reqs, 2), -1, dtype=torch.int32, device=device
        )
        # The same per request slot, until the slot's next verify round.
        self.slot_leaf = torch.full(
            (max_num_reqs, 2), -1, dtype=torch.int32, device=device
        )
        self.ctl = torch.tensor(
            [[-1, -1, 0, 0]] * MAX_LEAF_REQS, dtype=torch.int32, device=device
        )
        self._idle = self.ctl.clone()
        # The scheduler can mask a leaf's row, so requests with a grammar may have one.
        self.grammar = is_draft_leaf_grammar_enabled()
        # Slots that may hold a leaf; the CPU never learns whether they do.
        self.maybe_leaf = np.zeros(max_num_reqs, dtype=bool)
        self.armed = 0  # requests in this round's verify batch, if it may have leaves
        # Why a slot has no leaf to verify, and the same for this round's windows ("" =
        # none known on the CPU).
        self._slot_reason = ["no drafts proposed yet"] * max_num_reqs
        self.round_reasons: list[str] = []
        # Only with VLLM_MISTRAL5_DRAFT_STATS, on the rank that writes the log.
        self.trace = False
        self.target_argmax: torch.Tensor | None = None
        self._offers: dict[int, dict[str, Any]] = {}
        # Layers that run leaf kernels, and those recorded per (graph rows, indexer
        # capture mode).
        self.leaf_layers: frozenset[str] = frozenset()
        self.recorded: dict[tuple[int, str | None], set[str]] = {}
        self._lib: Any = None
        self._jobs: torch.Tensor | None = None
        self._chunks: torch.Tensor | None = None
        # (layer whose metadata has the group's row slots, is a state group)
        self._groups: list[tuple[str, bool]] = []
        # All layers that move with those slots, per group.
        self._members: list[list[str]] = []
        # (blocks, rows per block) of each group's smallest cache.
        self._limits: list[tuple[int, int]] = []

    @classmethod
    def create(cls, speculator: Any) -> "DraftLeaf | None":
        """The leaf state when the flag is set, else None. Refuses to start when
        the draft side lacks what the leaf builds on."""
        if not is_draft_leaf_enabled():
            return None
        steps = speculator.num_speculative_steps
        missing = [
            text
            for ok, text in (
                (
                    speculator.syncfree_early_exit,
                    "VLLM_MISTRAL5_SYNCFREE_EARLY_EXIT=1 with a cut-off "
                    "VLLM_MISTRAL5_DYNAMIC_DRAFT_THRESHOLD > 0",
                ),
                (
                    1 <= speculator.dynamic_draft_min_k < steps,
                    "VLLM_MISTRAL5_DYNAMIC_DRAFT_MIN_K between 1 and MTP_K - 1",
                ),
                (steps < MAX_LEAF_ROWS, f"MTP_K below {MAX_LEAF_ROWS}"),
                (
                    speculator.use_local_argmax_reduction,
                    "VLLM_MISTRAL5_DRAFT_LOCAL_ARGMAX=1",
                ),
                (
                    os.environ.get("VLLM_MISTRAL5_TARGET_GREEDY_LOCAL_ARGMAX", "0")
                    .strip()
                    .lower()
                    not in _FALSY,
                    "VLLM_MISTRAL5_TARGET_GREEDY_LOCAL_ARGMAX=1",
                ),
                (
                    not is_draft_leaf_grammar_enabled()
                    or ".draft_leaf_scheduler."
                    in str(speculator.vllm_config.scheduler_config.scheduler_cls),
                    "async scheduling and no other --scheduler-cls for "
                    f"{ENV_DRAFT_LEAF_GRAMMAR}=1",
                ),
            )
            if not ok
        ]
        if missing:
            raise ValueError(f"{ENV_DRAFT_LEAF}=1 needs " + "; ".join(missing))
        return cls(speculator.max_num_reqs, steps, speculator.device)

    # Draft side -----------------------------------------------------------

    def check_draft_head(self, model: Any) -> None:
        """The draft head must take the fused top-1 path, which the leaf extends."""
        lp, head = model.logits_processor, model.lm_head
        if not (
            lp._use_fused_draft_top_conf
            and lp.soft_cap is None
            and lp.scale == 1.0
            and head.tp_size > 1
        ):
            raise ValueError(
                f"{ENV_DRAFT_LEAF}=1 needs VLLM_MISTRAL5_GLUE_FUSION=1, an unscaled "
                "draft head and more than one TP rank"
            )

    def top_tokens_and_confidence(
        self, model: Any, hidden_states: torch.Tensor, draft_step: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`LogitsProcessor.get_top_tokens_and_confidence`, same kernels and bits,
        that also records the second choice. The all-gather grows from 16 to 32
        bytes per row."""
        from vllm.distributed import tensor_model_parallel_all_gather
        from vllm.models.mistral.mistral_large5.nvidia.sm121_glue_fusion import (
            sm121_draft_local_max_lse_quad,
            sm121_draft_post_ag_reduce,
        )

        lp, head = model.logits_processor, model.lm_head
        logits = lp._apply_head(head, hidden_states, None)
        frspec_ids = getattr(head, "_frspec_token_ids", None)
        vocab_start = int(head.shard_indices.org_vocab_start_index)
        valid_v = int(logits.shape[-1])
        if frspec_ids is None:
            valid_v -= max(0, int(head.shard_indices.num_org_vocab_padding))
            valid_v = max(min(valid_v, int(lp.org_vocab_size) - vocab_start), 0)
        if valid_v <= 0:
            raise RuntimeError(f"{ENV_DRAFT_LEAF}: this rank holds no draft vocabulary")
        rows, tp_size = logits.shape[0], head.tp_size
        if self.fused:
            packed, _, _ = sm121_draft_local_max_lse_quad(
                logits, valid_v, frspec_ids, vocab_start, tp_size, second=True
            )
            return sm121_draft_post_ag_reduce(
                tensor_model_parallel_all_gather(packed, dim=-1),
                tp_size,
                (draft_step, self.second_ids, self._second_gaps, self._step_probs),
            )
        quad, _, _ = sm121_draft_local_max_lse_quad(
            logits, valid_v, frspec_ids, vocab_start, tp_size
        )
        packed = torch.empty((rows, 8), dtype=torch.float32, device=logits.device)
        _pack_local_second_kernel[(rows,)](
            logits,
            logits.stride(0),
            valid_v,
            frspec_ids,
            vocab_start,
            quad,
            packed,
            HAS_IDS=frspec_ids is not None,
            BLOCK=1024,
            num_warps=4,
        )
        gathered = (
            tensor_model_parallel_all_gather(packed, dim=-1)
            .contiguous()
            .view(rows, tp_size, 8)
        )
        tokens, probs = sm121_draft_post_ag_reduce(
            gathered[:, :, :4].reshape(rows, tp_size * 4), tp_size
        )
        _select_second_kernel[(rows,)](
            gathered,
            tokens,
            probs,
            draft_step,
            self.second_ids,
            self.second_probs,
            TP_SIZE=tp_size,
            K=self.num_steps,
            num_warps=1,
        )
        return tokens, probs

    def choose(self, speculator: Any, num_reqs: int, early_exit: bool) -> None:
        """Recorded at the end of the draft graphs of up to MAX_LEAF_REQS requests."""
        if num_reqs > MAX_LEAF_REQS:
            return
        _choose_leaf_kernel[(num_reqs,)](
            speculator.draft_tokens,
            speculator.draft_tokens.stride(0),
            speculator._ee_actual_k,
            speculator._step_confidences,
            speculator._step_confidences.stride(0),
            self.second_ids,
            self.second_probs,
            self.proposed,
            self._second_gaps if self.fused else None,
            self._step_probs if self.fused else None,
            K=self.num_steps,
            EARLY_EXIT=early_exit,
            FROM_GAPS=self.fused,
            num_warps=1,
        )

    def begin_propose(self) -> None:
        # Draft paths other than the graphs above propose no leaf.
        # A round that copies its drafts (VLLM_MISTRAL5_HYBRID_SUFFIX) skips `choose`
        # on the GPU, so it keeps this -1 too.
        self.proposed.fill_(-1)

    def end_propose(
        self,
        slots: np.ndarray,
        slots_gpu: torch.Tensor,
        draft_tokens: torch.Tensor,
        keep: bool,
    ) -> None:
        """Remember the proposed leaves with their requests, whose drafts were just
        stored in `draft_tokens` ([slots, K]). Without `keep` they are taken out."""
        self.maybe_leaf[slots] = False
        reason = "" if keep else _GRAMMAR_REASON
        if reason:
            logger.warning_once("Draft leaf dropped at least once: %s", reason)
        if len(slots) > MAX_LEAF_REQS:
            reason = f"drafted with more than {MAX_LEAF_REQS} requests"
        for slot in slots:
            self._slot_reason[int(slot)] = reason
        if len(slots) > MAX_LEAF_REQS:
            return
        self.slot_leaf[slots_gpu] = self.proposed[: len(slots)]
        if keep:
            self.maybe_leaf[slots] = True
        else:
            for slot in slots:
                self._launch_arm(int(slot), draft_tokens, 0, allowed=False)

    def encode_for_scheduler(self, draft_tokens: torch.Tensor) -> None:
        """Mark the leaves in `draft_tokens` ([requests of this batch, K]), a copy that
        only the scheduler gets."""
        if self.grammar and draft_tokens.shape[0] <= MAX_LEAF_REQS:
            _encode_leaf_kernel[(draft_tokens.shape[0],)](
                draft_tokens,
                draft_tokens.stride(0),
                self.proposed,
                RADIX=LEAF_CODE_RADIX,
                num_warps=1,
            )

    # Verify side ----------------------------------------------------------

    def _launch_arm(
        self, slot: int, draft_tokens: torch.Tensor, window: int, allowed: bool
    ) -> None:
        _arm_leaf_kernel[(1,)](
            draft_tokens,
            draft_tokens.stride(0),
            self.slot_leaf,
            self.ctl,
            slot,
            window,
            ALLOWED=allowed,
            num_warps=1,
        )

    def _refusal(
        self, runner: Any, batch_desc: Any, batch: Any, scheduler_output: Any
    ) -> str:
        """"" if this round runs a graph with leaf kernels and ends in the greedy
        local-argmax path, else what is in the way. CPU state only, equal on all TP
        ranks."""
        from vllm.config.compilation import CUDAGraphMode
        from vllm.models.mistral.mistral_large5.nvidia.target_greedy_argmax import (
            can_use_target_greedy_local_argmax,
            why_not_target_greedy_local_argmax,
        )

        slots, drafts = batch.idx_mapping_np, batch.num_draft_tokens_np
        if len(slots) > MAX_LEAF_REQS:
            return f"more than {MAX_LEAF_REQS} requests"
        if batch.has_prefill:
            return "a request reads its prompt"
        if drafts is None:
            return "round without drafts"
        if not (drafts == self.num_steps).all():
            return f"fewer than {self.num_steps} drafts scheduled"
        grammar = None
        if scheduler_output.has_structured_output_requests:
            if not self.grammar:
                return _GRAMMAR_REASON
            grammar = SimpleNamespace(structured_output_request_ids=["any"])
        if batch_desc.cg_mode != CUDAGraphMode.FULL:
            return f"verify graph mode {batch_desc.cg_mode}"
        if (
            batch_desc.num_reqs is None
            or batch_desc.num_tokens != batch_desc.num_reqs * self.window
        ):
            return (
                f"verify graph of {batch_desc.num_tokens} rows for "
                f"{batch_desc.num_reqs} requests"
            )
        if batch_desc.num_ubatches > 1:
            return "split batch"
        # Whichever indexer graph of this width the engine picks must have the kernels.
        graphs = [
            layers
            for (rows, _), layers in self.recorded.items()
            if rows == batch_desc.num_tokens
        ]
        if not graphs or any(layers != self.leaf_layers for layers in graphs):
            found = "/".join(str(len(layers)) for layers in graphs) or "0"
            return (
                f"the {batch_desc.num_tokens}-row verify graph has leaf kernels in "
                f"{found} of {len(self.leaf_layers)} layers"
            )
        num_drafts = int(drafts.sum())
        shape = SimpleNamespace(
            num_reqs=len(slots),
            logits_indices=np.empty(num_drafts + len(slots)),
            idx_mapping_np=slots,
            num_draft_tokens=num_drafts,
        )
        if can_use_target_greedy_local_argmax(runner, shape, grammar)[0]:
            return ""
        return "not greedy: " + why_not_target_greedy_local_argmax(runner, shape)

    def arm(
        self, runner: Any, batch_desc: Any, batch: Any, scheduler_output: Any
    ) -> None:
        """Before the verify inputs are built from `req_states.draft_tokens`.
        `batch` is None for dummy runs."""
        if self.armed:  # the previous round never reached its verdict
            self.reset()
        self.round_reasons = []
        self.target_argmax = None
        if batch is None:
            return
        slots = batch.idx_mapping_np
        self.round_reasons = [self._slot_reason[int(slot)] for slot in slots]
        if not self.maybe_leaf[slots].any():
            return
        refusal = self._refusal(runner, batch_desc, batch, scheduler_output)
        allowed = not refusal
        if refusal:
            self.round_reasons = [own or refusal for own in self.round_reasons]
            logger.warning_once("Draft leaf dropped at least once: %s", refusal)
        for window, slot in enumerate(slots):
            if self.maybe_leaf[slot]:
                self._launch_arm(
                    int(slot), runner.req_states.draft_tokens, window, allowed
                )
                self._slot_reason[int(slot)] = "leaf already used"
        self.maybe_leaf[slots] = False
        self.armed = len(slots) if allowed else 0

    def verify(
        self,
        target_argmax: torch.Tensor,
        draft_sampled: torch.Tensor,
        cu_num_logits: torch.Tensor,
        num_steps: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`greedy_rejection_sample_from_argmax` for a round that may have leaves."""
        num_reqs = cu_num_logits.shape[0] - 1
        sampled = draft_sampled.new_full(
            (num_reqs, num_steps + 1), -1, dtype=torch.int64
        )
        num_sampled = sampled.new_empty(num_reqs, dtype=torch.int32)
        _leaf_verify_kernel[(num_reqs,)](
            self.ctl,
            sampled,
            sampled.stride(0),
            num_sampled,
            target_argmax,
            draft_sampled,
            cu_num_logits,
            num_warps=1,
        )
        return sampled, num_sampled

    def give_up(self, input_ids: torch.Tensor) -> None:
        """The round ends in another sampler after all."""
        if self.armed:
            reason = "the greedy path was not taken after the forward pass"
            self.round_reasons = [own or reason for own in self.round_reasons]
            logger.warning_once("Draft leaf dropped at least once: %s", reason)
            _disarm_leaf_kernel[(self.armed,)](
                self.ctl, input_ids, WINDOW=self.window, num_warps=1
            )
            self.armed = 0

    def reset(self) -> None:
        self.ctl.copy_(self._idle)
        self.armed = 0

    def commit(
        self,
        attn_metadata: dict[str, Any] | None,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> None:
        """After `verify`, before the engine advances any state: on a hit move all
        that the leaf rows wrote to rows i+1. Without a hit the launches return at once."""
        if not self.armed:
            return
        assert attn_metadata is not None and self._jobs is not None
        if stage_check.ENABLED:
            self.check_move(attn_metadata)
        pointers, layouts, windows = [], [], []
        for layer_name, is_state in self._groups:
            metadata = attn_metadata[layer_name]
            if is_state:  # [request, row]
                rows = metadata.spec_state_indices_tensor
                window_stride, row_stride = rows.stride()
            else:  # all rows, request by request
                rows = metadata.slot_mapping
                row_stride = rows.stride(0)
                window_stride = row_stride * self.window
            size = rows.element_size()
            pointers.append(rows.data_ptr())
            layouts.append(row_stride * size * 16 + size)
            windows.append(window_stride * size)
        count = len(pointers)
        status = self._lib.draft_leaf_launch_move(
            self._jobs.data_ptr(),
            self._chunks.data_ptr(),
            self._chunks.shape[0],
            self.ctl.data_ptr(),
            count,
            (ctypes.c_uint64 * count)(*pointers),
            (ctypes.c_int * count)(*layouts),
            (ctypes.c_int64 * count)(*windows),
            self.armed,
            int(torch.cuda.current_stream().cuda_stream),
        )
        if status != 0:
            raise RuntimeError(f"draft leaf move failed with status {status}")
        self._move_row(hidden_states, input_ids, self.armed)
        self.reset()

    def check_slots(self, attn_metadata: dict[str, Any]) -> None:
        """At server start, while a verify graph is recorded: every layer must write
        at the very slots its group's move will use."""
        for (name, is_state), members in zip(self._groups, self._members):
            field = "spec_state_indices_tensor" if is_state else "slot_mapping"
            expected = getattr(attn_metadata[name], field)
            if expected is None:  # not a verify batch
                continue
            where = (expected.data_ptr(), expected.stride(), expected.dtype)
            for member in members:
                rows = getattr(attn_metadata[member], field)
                if (rows.data_ptr(), rows.stride(), rows.dtype) != where:
                    raise RuntimeError(
                        f"{ENV_DRAFT_LEAF}=1: {member} does not write at the row slots "
                        f"of {name}, which its move would use"
                    )

    def check_move(self, attn_metadata: dict[str, Any]) -> None:
        """VLLM_MISTRAL5_STAGE_CHECK=1: compare every slot the move reads with the
        size of its cache, on the CPU."""
        ctl = self.ctl[: self.armed].tolist()
        blocks: dict[str, Any] = {}
        bad = []
        for (name, is_state), (count, page) in zip(self._groups, self._limits):
            metadata = attn_metadata[name]
            rows = (
                metadata.spec_state_indices_tensor if is_state else metadata.slot_mapping
            )
            slots = rows.reshape(-1)[: self.armed * self.window].tolist()
            for window, (row, _, hit, target) in enumerate(ctl):
                if row < 0 or not hit:
                    continue
                for r in (row, target):
                    index = window * self.window + r
                    if not 0 <= r < self.window or index >= len(slots):
                        bad.append(f"{name}: row {r} of window {window}")
                    elif slots[index] >= count * page:
                        bad.append(f"{name}: slot {slots[index]} of {count * page}")
            blocks[name] = [slot // page for slot in slots]
        stage_check.note(f"leaf (row, parent, hit, target) {ctl}, blocks {blocks}")
        if bad:
            raise RuntimeError(f"{ENV_DRAFT_LEAF}: move out of range: {bad}")

    def _move_row(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor, num_reqs: int
    ) -> None:
        hidden_size = hidden_states.shape[1]
        _move_leaf_row_kernel[(triton.cdiv(hidden_size, 1024), num_reqs)](
            self.ctl,
            hidden_states,
            hidden_states.stride(0),
            hidden_size,
            input_ids,
            WINDOW=self.window,
            BLOCK=1024,
            num_warps=4,
        )

    # VLLM_MISTRAL5_DRAFT_STATS --------------------------------------------

    def note_offers(self, speculator: Any, slots: np.ndarray) -> None:
        """After `end_propose`: keep what the GPU chose for the log of the round that
        verifies it."""
        count = len(slots)
        if count > MAX_LEAF_REQS:
            for slot in slots:
                self._offers.pop(int(slot), None)
            return
        drafted = self.num_steps
        if count <= speculator.syncfree_max_reqs:  # else no early exit
            drafted = int(speculator._ee_actual_k)  # one length for the whole batch
        columns = zip(
            slots,
            self.proposed[:count].tolist(),
            self.second_ids[:count].tolist(),
            self.second_probs[:count].tolist(),
        )
        for slot, (col, parent), ids, probs in columns:
            offer: dict[str, Any] = {"k": drafted, "row": col + 1, "par": parent}
            if col >= 0:
                offer.update(tok=ids[parent], prob=round(probs[parent], 5))
            self._offers[int(slot)] = offer

    def round_log(
        self, slots: np.ndarray, input_ids: torch.Tensor, cu_num_logits: torch.Tensor
    ) -> list[dict[str, Any]]:
        """Per request what became of its leaf. Between the verdict and `commit`, which
        overwrites rows. See draft_stats.py for the fields."""
        ctl = self.ctl.tolist() if self.armed else []
        reasons = self.round_reasons or [""] * len(slots)
        targets = None if self.target_argmax is None else self.target_argmax.tolist()
        starts = cu_num_logits.tolist()
        inputs = input_ids[: self.armed * self.window].tolist()
        out = []
        for window, slot in enumerate(slots):
            entry = self._offers.pop(int(slot), {"row": 0, "par": -1})
            row, _, hit, _ = ctl[window] if ctl else (-1, -1, 0, 0)
            if row >= 0:
                entry["in"] = inputs[window * self.window + row]
                entry["hit"] = hit
            else:
                entry["why"] = reasons[window] or (
                    "taken out of the drafts"
                    if entry["row"] > 0
                    else "the draft pass chose none"
                )
            if targets is not None:
                entry["arg"] = targets[starts[window] : starts[window + 1]]
            out.append(entry)
        self.target_argmax = None
        return out

    # Startup --------------------------------------------------------------

    def bind_target(
        self,
        layers: dict[str, Any],
        kv_cache_config: Any,
        hidden_size: int,
        dtype: torch.dtype,
    ) -> None:
        """Find every target layer that keeps something per row. Runs after the KV
        cache is allocated and before graphs are captured."""
        global _TARGET
        from vllm.model_executor.layers.attention import Attention
        from vllm.models.mistral.mistral_large5.nvidia.gdp import MistralGDPAttention
        from vllm.models.mistral.mistral_large5.nvidia.indexer import (
            MistralIndexerCache,
        )
        from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import SparseMQAImpl

        jobs: list[tuple[list[int], int]] = []
        # Layers that share their row slots. Attention and indexer layers of one cache
        # group do not: the indexer addresses 64-token pages packed into the group's
        # blocks and derives its own slots (`KimiK3IndexerMetadataBuilder.build`).
        groups: dict[tuple[int, type], int] = {}
        members: list[list[str]] = []
        limits: dict[int, tuple[int, int]] = {}
        names: list[tuple[str, bool]] = []
        leaf_layers: set[str] = set()
        counts = {"gdp": 0, "attention": 0, "indexer": 0}
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
            for name in group.layer_names:
                layer = layers[name]
                if getattr(layer, "is_draft_layer", False):
                    continue
                is_state = isinstance(layer, MistralGDPAttention)
                key = (group_id, type(layer))
                if key not in groups:
                    groups[key] = len(names)
                    names.append((name, is_state))
                    members.append([])
                index = groups[key]
                members[index].append(name)
                if is_state:
                    if layer.cake_windows or not layer._use_sm121_gdp_fused_decode:
                        raise ValueError(
                            f"{ENV_DRAFT_LEAF}=1 needs VLLM_MISTRAL5_GLUE_FUSION=1 "
                            f"(the fused GDP kernel); {name} does not use it"
                        )
                    conv, _ = layer._conv_state_and_weight()
                    jobs += _state_jobs(conv, layer.kv_cache[1], index)
                    size = (min(conv.shape[0], layer.kv_cache[1].shape[0]), 1)
                    leaf_layers.add(name)
                    counts["gdp"] += 1
                elif isinstance(layer, MistralIndexerCache):
                    jobs += _indexer_jobs(layer.kv_cache, index)
                    size = tuple(layer.kv_cache.shape[:2])
                    leaf_layers.add(name)
                    counts["indexer"] += 1
                elif isinstance(layer, Attention) and isinstance(
                    layer.impl, SparseMQAImpl
                ):
                    jobs += _kv_jobs(layer.kv_cache[:, 0], index)
                    size = tuple(layer.kv_cache[:, 0].shape[:2])
                    counts["attention"] += 1
                else:
                    raise ValueError(
                        f"{ENV_DRAFT_LEAF}=1 cannot roll {name} "
                        f"({type(layer).__name__}) forward to a leaf"
                    )
                limits[index] = min(limits.get(index, size), size)
        if not all(counts.values()) or len(names) > _MAX_GROUPS:
            raise ValueError(f"{ENV_DRAFT_LEAF}=1: unexpected target layers {counts}")
        device = self.ctl.device
        self._groups = names
        self._members = members
        self._limits = [limits[index] for index in range(len(names))]
        self._jobs = torch.tensor([j for j, _ in jobs], dtype=torch.int64, device=device)
        self._chunks = torch.tensor(chunk_jobs(jobs), dtype=torch.int32, device=device)
        self.leaf_layers = frozenset(leaf_layers)
        self.recorded = {}
        self._lib = _load_library()
        _TARGET = self
        self._warm_up(hidden_size, dtype)
        logger.info(
            "Draft leaf enabled: %d GDP, %d attention and %d indexer layers, "
            "%d move blocks",
            *counts.values(),
            self._chunks.shape[0],
        )

    def _warm_up(self, hidden_size: int, dtype: torch.dtype) -> None:
        """Compile the kernels that run outside CUDA graphs, on idle buffers."""
        device, rows = self.ctl.device, self.window
        tokens = torch.zeros((2, self.num_steps), dtype=torch.int64, device=device)
        ids = torch.zeros(MAX_LEAF_ROWS, dtype=torch.int64, device=device)
        for allowed in (False, True):
            self._launch_arm(0, tokens, 0, allowed)
        self.encode_for_scheduler(tokens)
        self.verify(
            ids, ids, torch.tensor([0, rows], dtype=torch.int32, device=device), rows - 1
        )
        self._move_row(
            torch.zeros((rows, hidden_size), dtype=dtype, device=device), ids, 1
        )
        self.armed = 1
        self.give_up(ids)
        self.reset()
