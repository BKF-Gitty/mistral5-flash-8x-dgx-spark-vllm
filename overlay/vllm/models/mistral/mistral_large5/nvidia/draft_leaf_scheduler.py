# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Grammar masks for the draft leaf: `VLLM_MISTRAL5_DRAFT_LEAF_GRAMMAR=1` (default off).

vLLM's Mistral parser gives every chat request a grammar, also plain prose without
tools. The scheduler then masks each verify row: row j allows what the grammar allows
after the first j drafts. It takes the drafts for one chain, but the draft leaf (see
`draft_leaf.py`) in row k+1 follows its parent, not the end of the chain.

So the worker sends the leaf in coded form, as a number below -1. This scheduler takes
it out, which leaves the plain chain, and lets the stock code compute all masks. Then
it asks the same stock code for the masks of the chain up to the parent plus the leaf,
and puts the one after the leaf into the leaf's row. All of this runs while the GPU
computes the verify round.

`config/vllm.py` selects one of the two classes at the end. Only asynchronous scheduling
is supported; without it the scheduler trims drafts and no row is left for a leaf.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any

from vllm.v1.worker.gpu.spec_decode.draft_leaf import LEAF_CODE_RADIX


def take_leaf(drafts: list[int]) -> tuple[int, int, int] | None:
    """Replace the coded leaf in `drafts` by -1; returns (column, parent, token)."""
    for column, value in enumerate(drafts):
        if value < -1:
            drafts[column] = -1
            token, parent = divmod(-2 - value, LEAF_CODE_RADIX)
            return column, parent, token
    return None


class _DraftLeafMasks:
    """Goes in front of an async vLLM scheduler."""

    _draft_leaves: dict[str, tuple[int, int, int]] = {}

    def update_draft_token_ids_in_output(
        self, draft_token_ids: Any, scheduler_output: Any
    ) -> None:
        leaves = {}
        for req_id, drafts in zip(
            draft_token_ids.req_ids, draft_token_ids.draft_token_ids
        ):
            leaf = take_leaf(drafts)
            if leaf is not None:
                leaves[req_id] = leaf
        super().update_draft_token_ids_in_output(draft_token_ids, scheduler_output)  # type: ignore[misc]
        self._draft_leaves = leaves

    def get_grammar_bitmask(self, scheduler_output: Any) -> Any:
        leaves, self._draft_leaves = self._draft_leaves, {}
        output = super().get_grammar_bitmask(scheduler_output)  # type: ignore[misc]
        if output is None or not leaves:
            return output
        chains = scheduler_output.scheduled_spec_decode_tokens
        paths = {
            req_id: [*chains[req_id][:parent], token]
            for req_id, (column, parent, token) in leaves.items()
            if req_id in output.structured_output_request_ids
            and column < len(chains.get(req_id, ()))
        }
        if not paths:
            return output
        # The second call fills the same buffer again.
        masks = output.grammar_bitmask.copy()
        stride = len(masks) // len(output.structured_output_request_ids)
        second = super().get_grammar_bitmask(  # type: ignore[misc]
            SimpleNamespace(
                has_structured_output_requests=True,
                num_scheduled_tokens=dict.fromkeys(paths, 0),
                scheduled_spec_decode_tokens=paths,
            )
        )
        for index, req_id in enumerate(second.structured_output_request_ids):
            block = output.structured_output_request_ids.index(req_id) * stride
            column, parent, _ = leaves[req_id]
            masks[block + column + 1] = second.grammar_bitmask[
                index * stride + parent + 1
            ]
        return dataclasses.replace(output, grammar_bitmask=masks)


try:
    from vllm.models.mistral.mistral_large5.nvidia.fair_scheduler import (
        MistralFairAsyncScheduler as _FairAsyncScheduler,
    )
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler as _AsyncScheduler
except ImportError:  # CPU-only tests without vLLM
    _AsyncScheduler = _FairAsyncScheduler = object  # type: ignore[assignment, misc]


class DraftLeafAsyncScheduler(_DraftLeafMasks, _AsyncScheduler):  # type: ignore[valid-type, misc]
    """vLLM's async scheduler with grammar masks for draft leaves."""


class DraftLeafFairAsyncScheduler(_DraftLeafMasks, _FairAsyncScheduler):  # type: ignore[valid-type, misc]
    """`MistralFairAsyncScheduler` with grammar masks for draft leaves."""
