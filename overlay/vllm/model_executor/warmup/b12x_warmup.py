# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warm b12x JIT kernels used by a loaded model (and its draft model, if any)."""

from collections import Counter
from collections.abc import Iterable
from contextlib import nullcontext
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.b12x import B12xWarmupUnit, b12x_warmup_token_counts

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)


def _collect_warmup_units(
    model: torch.nn.Module,
    token_counts: tuple[int, ...],
    output_dtype: torch.dtype,
) -> Iterable[B12xWarmupUnit]:
    units: dict[object, B12xWarmupUnit] = {}
    for layer in model.modules():
        provider = getattr(layer, "b12x_warmup_provider", None)
        get_unit = getattr(provider, "get_b12x_warmup_unit", None)
        if not callable(get_unit):
            continue
        unit = get_unit(layer, token_counts, output_dtype)
        assert isinstance(unit, B12xWarmupUnit)
        units.setdefault(unit.key, unit)
    return units.values()


def _collect_draft_capture_token_counts(
    worker: "Worker",
    max_tokens: int,
) -> set[int]:
    """Return every exact row count that the draft model can execute inside
    captured CUDA graphs (both full-batch `num_tokens` for pre-slice linears
    and `PIECEWISE` graphs, and reduced `num_reqs` for post-slice linears under
    `VLLM_MISTRAL5_DRAFT_FIRST_STEP_LAST_ROW=1`, draft `lm_head`, and draft
    decode steps)."""
    sizes: set[int] = set()
    scheduler_cfg = getattr(worker, "scheduler_config", None)
    max_num_seqs = int(getattr(scheduler_cfg, "max_num_seqs", 0) or 0)
    if max_num_seqs > 0:
        # Always cover 1..min(max_num_seqs, 16) so selected-row first-step and
        # decode shapes (e.g. 1..8 requests) are explicitly prepared.
        for n in range(1, min(max_num_seqs, 16) + 1):
            if n <= max_tokens:
                sizes.add(n)

    model_runner = getattr(worker, "model_runner", None)
    speculator = getattr(model_runner, "speculator", None)
    if speculator is not None:
        for mgr_name in ("prefill_cudagraph_manager", "decode_cudagraph_manager"):
            mgr = getattr(speculator, mgr_name, None)
            capture_descs = getattr(mgr, "_capture_descs", None)
            if not isinstance(capture_descs, dict):
                continue
            mgr_max_reqs = int(getattr(mgr, "max_num_reqs", max_num_seqs) or max_num_seqs)
            for descs in capture_descs.values():
                for desc in descs:
                    nt = getattr(desc, "num_tokens", None)
                    if isinstance(nt, int) and 0 < nt <= max_tokens:
                        sizes.add(nt)
                    dummy_fn = getattr(desc, "dummy_num_reqs", None)
                    if callable(dummy_fn) and mgr_max_reqs > 0:
                        nr = int(dummy_fn(mgr_max_reqs))
                        if 0 < nr <= max_tokens:
                            sizes.add(nr)
                    else:
                        nr = getattr(desc, "num_reqs", None)
                        if isinstance(nr, int) and 0 < nr <= max_tokens:
                            sizes.add(nr)

    vllm_config = getattr(worker, "vllm_config", None)
    if vllm_config is not None:
        get_draft_req_sizes = getattr(
            vllm_config, "get_draft_decode_cudagraph_request_sizes", None
        )
        if callable(get_draft_req_sizes):
            for n in get_draft_req_sizes() or ():
                if isinstance(n, int) and 0 < n <= max_tokens:
                    sizes.add(n)
    return sizes


def _compile_warmup_units(
    units: Iterable[B12xWarmupUnit],
) -> Counter[str]:
    warmed: Counter[str] = Counter()
    with torch.inference_mode():
        for unit in units:
            unit.compile()
            warmed[unit.name] += 1
        if warmed:
            torch.accelerator.synchronize()
    return warmed


def b12x_warmup(worker: "Worker", cudagraph_capture_sizes: list[int]) -> None:
    if not current_platform.is_cuda():
        return
    if not current_platform.is_device_capability_family(120):
        return

    output_dtype = getattr(
        getattr(worker, "model_config", None),
        "dtype",
        torch.bfloat16,
    )
    if output_dtype not in (torch.bfloat16, torch.float16):
        output_dtype = torch.bfloat16
    compile_sizes = worker.vllm_config.compilation_config.compile_sizes or []
    max_num_batched_tokens = worker.scheduler_config.max_num_batched_tokens
    serving_sizes = [
        max_num_batched_tokens,
        *cudagraph_capture_sizes,
        *(size for size in compile_sizes if isinstance(size, int)),
    ]
    max_tokens = max_num_batched_tokens
    max_num_scheduled_tokens = worker.scheduler_config.max_num_scheduled_tokens
    if max_num_scheduled_tokens is not None:
        max_tokens = max(max_tokens, max_num_scheduled_tokens)
    token_counts = b12x_warmup_token_counts(
        max_tokens=max_tokens,
        cudagraph_capture_sizes=serving_sizes,
    )
    warmed = _compile_warmup_units(
        _collect_warmup_units(
            worker.get_model(),
            token_counts,
            output_dtype,
        )
    )

    # The drafter lives outside the target's module tree (e.g. Mistral 5 MTP
    # with DRAFT_ONLINE_MXFP8=1 and/or DRAFT_LM_HEAD_QUANT=nvfp4). Prepare its
    # b12x plans across every exact captured num_tokens and selected-row
    # num_reqs shape before CUDA graph capture begins.
    get_draft_model = getattr(worker, "get_draft_model", None)
    draft_model = get_draft_model() if callable(get_draft_model) else None
    if draft_model is not None:
        draft_sizes = _collect_draft_capture_token_counts(
            worker, max_num_batched_tokens
        )
        draft_serving = [
            *serving_sizes,
            *sorted(draft_sizes),
        ]
        draft_base = b12x_warmup_token_counts(
            max_tokens=max_num_batched_tokens,
            cudagraph_capture_sizes=draft_serving,
        )
        # Explicitly keep every exact draft capture row count (in case
        # b12x_warmup_token_counts coarsens or filters serving_sizes).
        draft_token_counts = tuple(
            sorted(
                t
                for t in (set(draft_base) | draft_sizes)
                if 0 < t <= max_num_batched_tokens
            )
        )
        draft_ctx_fn = getattr(
            getattr(worker, "model_runner", None), "draft_context", None
        )
        draft_ctx = draft_ctx_fn() if callable(draft_ctx_fn) else nullcontext()
        with draft_ctx:
            draft_warmed = _compile_warmup_units(
                _collect_warmup_units(
                    draft_model,
                    draft_token_counts,
                    output_dtype,
                )
            )
        warmed.update(draft_warmed)

    for name, count in warmed.items():
        logger.info_once(
            "Warmed up %d b12x %s kernel signature(s).",
            count,
            name,
        )
