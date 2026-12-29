# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact causal selection for ML5 when the entire history fits in the index.

The short FULL graph omits Q, scoring and selection. It still writes every K
through the regular path. Mixed-length batches use the regular graph, with the
same chronological order for each short row. All indices are request-relative.
"""

import os
from typing import Any

import torch

from vllm.triton_utils import tl, triton

ENV_SHORT_INDEXER = "VLLM_MISTRAL5_INDEXER_SHORT_DECODE"
SHORT_LIMIT = 2048

# True while the scorer of a graph runs whose selection `causal_indices` finishes.
# With VLLM_MISTRAL5_DRAFT_LEAF_FUSED=1 the leaf rows are then finished there too.
fill_follows = False


def enabled() -> bool:
    return os.getenv(ENV_SHORT_INDEXER, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def supported(config: Any) -> bool:
    """Use only replicated, uncompressed ML5 decode with rank-local CPU bounds."""
    if not enabled():
        return False
    from vllm.config.compilation import CompilationMode

    text = config.model_config.hf_text_config
    parallel = config.parallel_config
    return (
        getattr(text, "index_topk", None) == SHORT_LIMIT
        and getattr(text, "dsa_fp8_indexer", True)
        and config.compilation_config.mode == CompilationMode.NONE
        and parallel.data_parallel_size == 1
        and parallel.pipeline_parallel_size == 1
        and parallel.prefill_context_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
    )


def can_replay(bounds: torch.Tensor | None, lookahead: int = 0) -> bool:
    # The bound includes rejected rows, padding excluded. An unknown bound
    # always uses the scored graph, including dummy runs and other speculators.
    if (
        bounds is None
        or bounds.device.type != "cpu"
        or bounds.numel() == 0
        or lookahead < 0
    ):
        return False
    upper_bound = int(bounds.max().item())
    return 0 < upper_bound <= SHORT_LIMIT - lookahead


def row_lengths(metadata: Any, rows: int) -> torch.Tensor | None:
    """Use the same persistent GPU lengths as paged MQA, including on MTP replay."""
    decode = getattr(metadata, "decode", None)
    if (
        decode is None
        or metadata.num_decode_tokens != rows
        or decode.requires_padding
        or decode.global_seq_lens is not None
        or decode.indices is not None
        or decode.seq_lens.numel() != rows
    ):
        return None
    return decode.seq_lens


@triton.jit
def _causal_indices_kernel(
    lengths,
    indices,
    stride,
    ctl,
    WINDOW: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    MOVE_OWN: tl.constexpr = False,
):
    row = tl.program_id(0)
    n = tl.maximum(tl.load(lengths + row), 0)
    # For a leaf, n-1 is its actual KV position. Its logical history ends
    # just after the parent. Never include intervening sibling positions.
    history = n
    if WINDOW > 0:
        control = ctl + (row // WINDOW) * 4
        leaf = tl.load(control)
        parent = tl.load(control + 1)
        if (row % WINDOW == leaf) & (n > 0):
            history = n - leaf + parent
    visible = history + (history < n).to(tl.int32)
    # Long rows in a scored batch retain their original set AND order.
    if visible <= K:
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        values = tl.where(cols < history, cols, tl.where(cols < visible, n - 1, -1))
        tl.store(indices + row.to(tl.int64) * stride + cols, values)
    elif MOVE_OWN:
        # A long leaf row was scored with its own key next to its parent's
        # (`leaf_topk_input`). Point that entry at the key's real position.
        if history < n:
            cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
            cells = indices + row.to(tl.int64) * stride + cols
            found = tl.load(cells)
            tl.store(cells, tl.where(found == history, n - 1, found))


def causal_indices(
    lengths: torch.Tensor,
    indices: torch.Tensor,
    ctl: torch.Tensor | None,
    move_own: bool = False,
) -> None:
    """Fill all 2048 columns, including the -1 tail, for every eligible row.
    `move_own`: also finish the long leaf rows, in place of `leaf_topk_output`."""
    rows = indices.shape[0]
    assert lengths.numel() == rows and indices.shape[1] == SHORT_LIMIT
    assert indices.stride(1) == 1
    assert ctl is None or (ctl.shape[0] > 0 and rows % ctl.shape[0] == 0)
    _causal_indices_kernel[(rows, SHORT_LIMIT // 512)](
        lengths.reshape(-1).contiguous(),
        indices,
        indices.stride(0),
        ctl,
        WINDOW=0 if ctl is None else rows // ctl.shape[0],
        K=SHORT_LIMIT,
        BLOCK=512,
        MOVE_OWN=move_own and ctl is not None,
        num_warps=4,
    )
