# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in fault finder: `VLLM_MISTRAL5_STAGE_CHECK=1` (default off, slow).

CUDA reports an illegal memory access at some later call, often in the next step.
With the flag set the CPU waits for the GPU after every stage of a round, so the
error names the stage that caused it. A CUDA graph counts as one stage. Works with
and without VLLM_MISTRAL5_DRAFT_LEAF; with it, every address row of the leaf move is
also compared with the size of its cache before the move starts.
"""

import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

ENV_STAGE_CHECK = "VLLM_MISTRAL5_STAGE_CHECK"
ENABLED = os.environ.get(ENV_STAGE_CHECK, "0").strip().lower() not in (
    "", "0", "false", "no", "off",
)

_last_good = "startup"
_notes: list[str] = []


def note(text: str) -> None:
    """Keep the last few facts; after a fault the GPU can no longer be read."""
    _notes.append(text)
    del _notes[:-4]


def stage_done(name: str) -> None:
    """Wait for everything launched so far. Does nothing with the flag off."""
    global _last_good
    if not ENABLED:
        return
    try:
        torch.cuda.synchronize()
    except Exception:
        logger.error(
            "STAGE_CHECK: GPU fault in stage '%s' (last good stage: '%s'). %s",
            name,
            _last_good,
            " | ".join(_notes),
        )
        raise
    _last_good = name
