# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in calibrated early exit: `VLLM_MISTRAL5_DRAFT_CALIBRATION=1` (default off).

Early exit multiplies the draft head's confidences into the chance that the chain
survives. The raw ones are too high between 0.4 and 0.95. With the flag on, each
one is replaced by the measured acceptance rate of such tokens before it is used.
Drafted tokens and accept decisions do not change, only where the chain stops, so
`VLLM_MISTRAL5_DYNAMIC_DRAFT_THRESHOLD` has to be set anew: 0.24 fits
`VLLM_MISTRAL5_DRAFT_LEAF=1` as well as no leaf (costs of 2026-12-27).

The table is `bench/draftcal.py` on logs/draft-w1.jsonl (2026-12-27, K=5), fitted
on the first half of its prompts (2,493 rounds) and checked on the other half.
"""

import os
from typing import Any

import torch

from vllm.triton_utils import tl, triton

ENV_DRAFT_CALIBRATION = "VLLM_MISTRAL5_DRAFT_CALIBRATION"

EDGES = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
# Acceptance rate given that all earlier tokens were accepted, per confidence bin;
# one row for draft step 0, one for step 1, one for all later steps.
TABLE = (
    (0.181, 0.305, 0.305, 0.365, 0.484, 0.572, 0.676, 0.755, 0.826, 0.917, 0.981),
    (0.101, 0.314, 0.314, 0.315, 0.432, 0.522, 0.710, 0.710, 0.744, 0.835, 0.978),
    (0.101, 0.193, 0.253, 0.339, 0.497, 0.497, 0.564, 0.625, 0.850, 0.850, 0.967),
)


@triton.jit
def _calibrate_confidence_kernel(
    conf_ptr,
    draft_step_ptr,
    table_ptr,
    out_ptr,
    CLASSES: tl.constexpr,
    BINS: tl.constexpr,
):
    """`table` holds the bin edges first, then one row of rates per step class."""
    row = tl.program_id(0)
    conf = tl.load(conf_ptr + row)
    step = tl.load(draft_step_ptr).to(tl.int32)
    cls = tl.minimum(step, CLASSES - 1)
    cell = tl.full((), 0, tl.int32)
    for j in tl.static_range(1, BINS):
        cell += (conf >= tl.load(table_ptr + j)).to(tl.int32)
    tl.store(out_ptr + row, tl.load(table_ptr + (1 + cls) * BINS + cell))


def confidence_table(device: Any) -> torch.Tensor | None:
    """The table on `device`, or None with the flag off."""
    raw = os.environ.get(ENV_DRAFT_CALIBRATION, "0").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return None
    return torch.tensor((EDGES, *TABLE), dtype=torch.float32, device=device)


def calibrate_confidence(
    conf: torch.Tensor, draft_step: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(conf)
    _calibrate_confidence_kernel[(conf.shape[0],)](
        conf,
        draft_step,
        table,
        out,
        CLASSES=len(TABLE),
        BINS=len(EDGES),
        num_warps=1,
    )
    return out
