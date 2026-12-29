# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact vocab-parallel local-argmax fast path for greedy target sampling.

When enabled via ``VLLM_MISTRAL5_TARGET_GREEDY_LOCAL_ARGMAX=1`` and every
request in the batch is pure greedy (temperature == 0, no logprobs, no
penalties/bias/bad-words/custom logits processors/thinking budget, no
watermarking/synthetic/FLy/adaptive verify), each TP rank applies any
``masked_token_ids`` and ``grammar_output`` bitmask locally on its vocabulary
shard, computes the exact local ``(max_val, global_token_id)`` over that shard,
and gathers only 16 bytes/row (4 x float32, bitcasting int32 token IDs with
zero precision loss) instead of all-gathering full ``[M, V]`` FP32 target
logits.

Tie-breaking strictly picks the smallest global token ID (matching
``greedy_argmax`` and ``RejectionSampler``), and NaNs are mapped to ``-inf``
so they never win over finite logits or produce out-of-range token IDs.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from vllm.distributed import tensor_model_parallel_all_gather
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.input_batch import InputBatch, get_num_sampled_and_rejected
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    RejectionSampler,
    gather_draft_sampled,
)


def is_target_greedy_local_argmax_enabled() -> bool:
    return os.environ.get(
        "VLLM_MISTRAL5_TARGET_GREEDY_LOCAL_ARGMAX", "0"
    ).strip().lower() not in ("", "0", "false", "no", "off")


@triton.jit
def _local_argmax_partial_kernel(
    X_ptr,
    PV_ptr,
    PI_ptr,
    valid_v,
    sx,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    col = part * BLOCK + tl.arange(0, BLOCK)
    mask = col < valid_v
    val = tl.load(X_ptr + row * sx + col, mask=mask, other=float("-inf")).to(
        tl.float32
    )
    # Treat NaN as -inf (matching greedy_argmax / rejection_sampler).
    val = tl.where(val != val, float("-inf"), val)
    max_val = tl.max(val, axis=0)
    # Exact smallest-index tie-breaking independent of backend tl.argmax ties.
    cand = tl.where(mask & (val == max_val), col, valid_v)
    best_col = tl.min(cand, axis=0)
    best_col = tl.where(best_col < valid_v, best_col, 0)
    tl.store(PV_ptr + row * SPLITS + part, max_val)
    tl.store(PI_ptr + row * SPLITS + part, best_col.to(tl.int32))


@triton.jit
def _local_argmax_finish_quad_kernel(
    PV_ptr,
    PI_ptr,
    OUT_F32_ptr,
    OUT_I32_ptr,
    vocab_start,
    SPLITS: tl.constexpr,
    PADDED_SPLITS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    part = tl.arange(0, PADDED_SPLITS)
    mask = part < SPLITS
    vals = tl.load(PV_ptr + row * SPLITS + part, mask=mask, other=float("-inf"))
    max_val = tl.max(vals, axis=0)
    cand = tl.where(mask & (vals == max_val), part, PADDED_SPLITS)
    best_part = tl.min(cand, axis=0)
    best_part = tl.where(best_part < SPLITS, best_part, 0)
    local_col = tl.load(PI_ptr + row * SPLITS + best_part).to(tl.int32)
    global_id = (local_col + vocab_start).to(tl.int32)

    base = row * 4
    tl.store(OUT_F32_ptr + base + 0, max_val)
    # Bitcast int32 token ID into lane 1 so token IDs up to 2^31-1 have 0 loss.
    tl.store(OUT_I32_ptr + base + 1, global_id)
    tl.store(OUT_F32_ptr + base + 2, 0.0)
    tl.store(OUT_F32_ptr + base + 3, 0.0)


@triton.jit
def _post_ag_argmax_kernel(
    GATHERED_F32_ptr,
    GATHERED_I32_ptr,
    OUT_TOKENS_ptr,
    TP_SIZE: tl.constexpr,
    PADDED_TP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, PADDED_TP)
    mask = r < TP_SIZE
    row_base = row * TP_SIZE * 4
    vals = tl.load(GATHERED_F32_ptr + row_base + r * 4, mask=mask, other=float("-inf"))
    # Ranks partition vocab in strictly ascending order of global token IDs, so
    # choosing the smallest rank achieving max_val guarantees exact smallest
    # global token ID tie-breaking.
    max_val = tl.max(vals, axis=0)
    cand = tl.where(mask & (vals == max_val), r, PADDED_TP)
    best_rank = tl.min(cand, axis=0)
    best_rank = tl.where(best_rank < TP_SIZE, best_rank, 0)
    best_id = tl.load(GATHERED_I32_ptr + row_base + best_rank * 4 + 1).to(tl.int64)
    tl.store(OUT_TOKENS_ptr + row, best_id)


@triton.jit
def _greedy_verify_from_argmax_kernel(
    sampled_ptr,
    sampled_stride,
    num_sampled_ptr,
    target_argmax_ptr,
    draft_sampled_ptr,
    cu_num_logits_ptr,
):
    req_idx = tl.program_id(0)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1).to(tl.int64)
    num_draft_tokens = end_idx - start_idx - 1

    accepted_length = tl.zeros((), tl.int64)
    verifying = True
    for i in range(num_draft_tokens):
        logit_idx = start_idx + i
        draft_tok = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
        is_valid_draft = draft_tok >= 0
        if verifying:
            tgt_tok = tl.load(target_argmax_ptr + logit_idx).to(tl.int64)
            accepted = (tgt_tok == draft_tok) & is_valid_draft
            verifying = accepted
            accepted_length += accepted
            # If accepted: tgt_tok == draft_tok; if rejected: tgt_tok replaces draft.
            tl.store(sampled_ptr + req_idx * sampled_stride + i, tgt_tok)

    if accepted_length == num_draft_tokens:
        bonus_tok = tl.load(target_argmax_ptr + end_idx - 1).to(tl.int64)
        tl.store(sampled_ptr + req_idx * sampled_stride + num_draft_tokens, bonus_tok)

    tl.store(num_sampled_ptr + req_idx, (accepted_length + 1).to(tl.int32))


def compute_local_argmax_quad(
    local_logits: torch.Tensor,
    valid_v: int,
    vocab_start: int,
) -> torch.Tensor:
    """Compute exact ``[M, 4]`` float32 summary ``(max_val, bitcast_i32(gid), 0, 0)``
    over ``local_logits[:, :valid_v]`` with smallest-index tie-breaking and
    NaN -> ``-inf`` handling.
    """
    assert local_logits.ndim == 2
    rows = local_logits.shape[0]
    device = local_logits.device
    out_quad = torch.zeros((rows, 4), dtype=torch.float32, device=device)
    if rows == 0:
        return out_quad

    if valid_v <= 0:
        out_quad[:, 0] = float("-inf")
        out_quad.view(torch.int32)[:, 1] = int(vocab_start)
        return out_quad

    if (
        local_logits.is_cuda
        and local_logits.dtype in (torch.float32, torch.bfloat16)
        and local_logits.stride(1) == 1
    ):
        block = 4096
        splits = triton.cdiv(valid_v, block)
        pv = torch.empty((rows, splits), dtype=torch.float32, device=device)
        pi = torch.empty((rows, splits), dtype=torch.int32, device=device)
        _local_argmax_partial_kernel[(rows, splits)](
            local_logits,
            pv,
            pi,
            valid_v,
            local_logits.stride(0),
            SPLITS=splits,
            BLOCK=block,
            num_warps=4,
        )
        _local_argmax_finish_quad_kernel[(rows,)](
            pv,
            pi,
            out_quad,
            out_quad.view(torch.int32),
            vocab_start,
            SPLITS=splits,
            PADDED_SPLITS=triton.next_power_of_2(splits),
            num_warps=1,
        )
        return out_quad

    # Exact fallback for CPU / non-contiguous / other dtypes.
    sliced = local_logits[:, :valid_v].float()
    cleaned = torch.where(torch.isnan(sliced), float("-inf"), sliced)
    local_max, local_idx = cleaned.max(dim=-1)
    out_quad[:, 0] = local_max
    out_quad.view(torch.int32)[:, 1] = (local_idx + vocab_start).to(torch.int32)
    return out_quad


def reduce_gathered_argmax_quads(
    gathered: torch.Tensor, tp_size: int
) -> torch.Tensor:
    """Deterministically reduce ``[M, tp_size * 4]`` (or ``[M, tp_size, 4]``)
    gathered float32 quads to ``[M]`` int64 global token IDs, breaking ties in
    favor of the smallest rank (smallest global token ID).
    """
    rows = gathered.shape[0]
    device = gathered.device
    out_tokens = torch.empty((rows,), dtype=torch.int64, device=device)
    if rows == 0:
        return out_tokens

    flat = gathered.contiguous().view(rows, tp_size * 4)
    if flat.is_cuda:
        _post_ag_argmax_kernel[(rows,)](
            flat,
            flat.view(torch.int32),
            out_tokens,
            TP_SIZE=tp_size,
            PADDED_TP=triton.next_power_of_2(tp_size),
            num_warps=1,
        )
        return out_tokens

    view_f32 = flat.view(rows, tp_size, 4)
    view_i32 = flat.view(torch.int32).view(rows, tp_size, 4)
    vals = view_f32[:, :, 0]
    # PyTorch argmax returns the first (smallest) index on exact ties.
    best_rank = vals.argmax(dim=-1, keepdim=True)
    return view_i32[:, :, 1].gather(dim=-1, index=best_rank).squeeze(-1).to(torch.int64)


def _apply_local_masked_token_ids(
    local_logits: torch.Tensor,
    valid_v: int,
    vocab_start: int,
    masked_token_ids: torch.Tensor | None,
    cache_holder: Any,
) -> None:
    if masked_token_ids is None or valid_v <= 0 or local_logits.shape[0] == 0:
        return
    cache: dict[tuple[int, int, int], torch.Tensor] | None = getattr(
        cache_holder, "_local_masked_token_cache", None
    )
    if cache is None:
        cache = {}
        cache_holder._local_masked_token_cache = cache
    key = (id(masked_token_ids), vocab_start, valid_v)
    local_ids = cache.get(key)
    if local_ids is None:
        mask = (masked_token_ids >= vocab_start) & (
            masked_token_ids < vocab_start + valid_v
        )
        local_ids = (masked_token_ids[mask] - vocab_start).contiguous()
        cache[key] = local_ids
    if local_ids.numel() > 0:
        local_logits.index_fill_(-1, local_ids, float("-inf"))


def _apply_local_grammar_bitmask(
    worker: Any,
    local_logits: torch.Tensor,
    valid_v: int,
    vocab_start: int,
    input_batch: InputBatch,
    grammar_req_ids: list[str],
    grammar_bitmask: np.ndarray,
) -> None:
    """Apply `grammar_bitmask` to this rank's `[vocab_start, vocab_start + valid_v)`
    vocab shard in-place, bit-identical to full-vocab `apply_grammar_bitmask`."""
    if not grammar_req_ids or valid_v <= 0 or local_logits.shape[0] == 0:
        return
    assert vocab_start % 32 == 0, f"vocab_start={vocab_start} must be divisible by 32"
    word_start = vocab_start // 32
    shard_words = (valid_v + 31) // 32
    total_words = grammar_bitmask.shape[1]
    if word_start >= total_words:
        return
    word_end = min(word_start + shard_words, total_words)
    actual_words = word_end - word_start
    local_bm = np.ascontiguousarray(grammar_bitmask[:, word_start:word_end])
    shard_logits = local_logits[:, :valid_v]

    if shard_logits.is_cuda:
        from vllm.v1.worker.gpu.buffer_utils import UvaBufferPool
        from vllm.v1.worker.gpu.structured_outputs import (
            _apply_grammar_bitmask_kernel,
        )

        req_id_to_idx = {req_id: i for i, req_id in enumerate(input_batch.req_ids)}
        mask_stride = worker.mask_stride
        mapping = [
            req_id_to_idx[req_id] * mask_stride + position
            for req_id in grammar_req_ids
            for position in range(mask_stride)
        ]
        num_masks = local_bm.shape[0]
        assert num_masks == len(mapping)
        logits_indices = worker.logits_indices.copy_to_uva(mapping)

        pools: dict[int, UvaBufferPool] | None = getattr(
            worker, "_local_shard_bitmask_pools", None
        )
        if pools is None:
            pools = {}
            worker._local_shard_bitmask_pools = pools
        pool = pools.get(actual_words)
        if pool is None:
            pool = UvaBufferPool((1, actual_words), torch.int32)
            pools[actual_words] = pool
        bitmask = pool.copy_to_uva(local_bm)

        grid = lambda meta: (num_masks, triton.cdiv(valid_v, meta["BLOCK_SIZE"]))
        _apply_grammar_bitmask_kernel[grid](
            shard_logits,
            shard_logits.stride(0),
            logits_indices,
            input_batch.cu_num_logits,
            bitmask,
            bitmask.stride(0),
            valid_v,
            MASK_STRIDE=mask_stride,
        )
        return

    # CPU reference fallback for unit tests.
    req_id_to_idx = {req_id: i for i, req_id in enumerate(input_batch.req_ids)}
    mask_stride = worker.mask_stride
    cu = input_batch.cu_num_logits.tolist()
    bm_row = 0
    for req_id in grammar_req_ids:
        r_idx = req_id_to_idx[req_id]
        start_l = cu[r_idx]
        num_l = cu[r_idx + 1] - start_l
        for pos in range(mask_stride):
            if pos < num_l:
                words = local_bm[bm_row]
                bits = ((words[:, None] >> np.arange(32, dtype=np.int32)[None, :]) & 1) == 0
                flat_mask = torch.from_numpy(bits.reshape(-1)[:valid_v])
                shard_logits[start_l + pos].masked_fill_(flat_mask, float("-inf"))
            bm_row += 1


def vocab_parallel_exact_argmax(
    lp: LogitsProcessor,
    lm_head: VocabParallelEmbedding,
    hidden_states: torch.Tensor,
    *,
    masked_token_ids: torch.Tensor | None = None,
    masked_cache_holder: Any = None,
    grammar_worker: Any = None,
    grammar_output: Any = None,
    input_batch: InputBatch | None = None,
) -> torch.Tensor:
    """Compute exact target greedy argmax across TP ranks via a 16B/row
    all-gather instead of all-gathering full ``[M, V]`` logits.
    """
    flat_h = hidden_states.reshape(-1, hidden_states.shape[-1])
    local_logits = lp._apply_head(lm_head, flat_h, None)
    if lp.soft_cap is not None:
        local_logits.div_(lp.soft_cap).tanh_().mul_(lp.soft_cap)
    if lp.scale != 1.0:
        local_logits *= lp.scale

    shard_indices = lm_head.shard_indices
    vocab_start = int(shard_indices.org_vocab_start_index)
    valid_v = int(local_logits.shape[-1]) - max(
        0, int(shard_indices.num_org_vocab_padding)
    )
    cutoff = int(lp.org_vocab_size) - vocab_start
    if cutoff < valid_v:
        valid_v = max(cutoff, 0)

    if masked_token_ids is not None:
        _apply_local_masked_token_ids(
            local_logits,
            valid_v,
            vocab_start,
            masked_token_ids,
            masked_cache_holder if masked_cache_holder is not None else lm_head,
        )

    if (
        grammar_output is not None
        and grammar_output.structured_output_request_ids
        and local_logits.shape[0] > 0
    ):
        assert grammar_worker is not None and input_batch is not None
        _apply_local_grammar_bitmask(
            grammar_worker,
            local_logits,
            valid_v,
            vocab_start,
            input_batch,
            grammar_output.structured_output_request_ids,
            grammar_output.grammar_bitmask,
        )

    local_quad = compute_local_argmax_quad(local_logits, valid_v, vocab_start)
    tp_size = int(lm_head.tp_size)
    if tp_size == 1:
        return local_quad.view(torch.int32)[:, 1].to(torch.int64)

    gathered = tensor_model_parallel_all_gather(local_quad, dim=-1)
    return reduce_gathered_argmax_quads(gathered, tp_size)


def greedy_rejection_sample_from_argmax(
    target_argmax: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_speculative_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact greedy speculative verification from precomputed ``target_argmax``.

    Matches ``rejection_sample`` for greedy requests (temperature == 0, no
    watermarking, no synthetic rates, no FLy window).
    """
    num_reqs = cu_num_logits.shape[0] - 1
    sampled = draft_sampled.new_full(
        (num_reqs, num_speculative_steps + 1), -1, dtype=torch.int64
    )
    num_sampled = sampled.new_empty(num_reqs, dtype=torch.int32)
    if num_reqs == 0:
        return sampled, num_sampled

    if target_argmax.is_cuda:
        _greedy_verify_from_argmax_kernel[(num_reqs,)](
            sampled,
            sampled.stride(0),
            num_sampled,
            target_argmax,
            draft_sampled,
            cu_num_logits,
            num_warps=1,
        )
        return sampled, num_sampled

    # CPU reference fallback for unit tests.
    cu_cpu = cu_num_logits.tolist()
    for r in range(num_reqs):
        start = cu_cpu[r]
        end = cu_cpu[r + 1]
        n_draft = end - start - 1
        acc = 0
        for i in range(n_draft):
            d_tok = int(draft_sampled[start + i + 1].item())
            t_tok = int(target_argmax[start + i].item())
            sampled[r, i] = t_tok
            if d_tok < 0 or t_tok != d_tok:
                break
            acc += 1
        if acc == n_draft:
            sampled[r, n_draft] = int(target_argmax[end - 1].item())
        num_sampled[r] = acc + 1
    return sampled, num_sampled


def _resolve_logits_processor_and_lm_head(
    model: nn.Module,
) -> tuple[LogitsProcessor | None, VocabParallelEmbedding | None]:
    target: Any = model
    if not (hasattr(target, "logits_processor") and hasattr(target, "lm_head")):
        lm = getattr(model, "language_model", None)
        if lm is not None and hasattr(lm, "logits_processor") and hasattr(lm, "lm_head"):
            target = lm
        else:
            return None, None

    lp = target.logits_processor
    lm_head = target.lm_head
    if not isinstance(lp, LogitsProcessor):
        return None, None
    if lp.logits_as_input:
        return None, None
    if lp.scale <= 0.0 and lp.scale != 1.0:
        return None, None
    if not isinstance(lm_head, VocabParallelEmbedding):
        return None, None
    if getattr(lm_head, "tp_size", 1) <= 1:
        return None, None
    if getattr(lm_head, "bias", None) is not None:
        return None, None
    if getattr(lm_head, "_frspec_token_ids", None) is not None:
        return None, None
    if getattr(lm_head, "_frspec_full_token_ids", None) is not None:
        return None, None
    return lp, lm_head


def can_use_target_greedy_local_argmax(
    runner: Any,
    input_batch: InputBatch,
    grammar_output: Any,
) -> tuple[bool, LogitsProcessor | None, VocabParallelEmbedding | None]:
    """Return ``(True, lp, lm_head)`` iff the entire batch can use the exact
    16B/row local-argmax path without changing any output.

    All checks inspect CPU-resident metadata shared identically across TP ranks
    (zero GPU synchronization, strict SPMD consistency).
    """
    if not is_target_greedy_local_argmax_enabled():
        return False, None, None
    if getattr(runner, "batch_sharder", None) is not None:
        return False, None, None
    if input_batch.num_reqs <= 0 or input_batch.logits_indices.shape[0] <= 0:
        return False, None, None

    model_state = getattr(runner, "model_state", None)
    if (
        model_state is None
        or type(model_state).compute_sample_logits is not ModelState.compute_sample_logits
    ):
        return False, None, None

    sampler = getattr(runner, "sampler", None)
    if sampler is None or type(sampler) is not Sampler:
        return False, None, None
    if (
        sampler.compute_nans
        or sampler.return_sampling_mask
        or sampler.trace_replay_state is not None
    ):
        return False, None, None

    idx_mapping_np = input_batch.idx_mapping_np
    states = sampler.sampling_states
    if not bool(np.all(states.temperature.np[idx_mapping_np] == 0.0)):
        return False, None, None
    if sampler.get_logprobs_dims(idx_mapping_np) is not None:
        return False, None, None
    if bool(np.any(sampler.needs_logits_processing[idx_mapping_np])):
        return False, None, None
    if bool(np.any(sampler.may_mask_logits[idx_mapping_np])):
        return False, None, None

    rejection_sampler = getattr(runner, "rejection_sampler", None)
    if input_batch.num_draft_tokens > 0 and rejection_sampler is not None:
        if type(rejection_sampler) is not RejectionSampler:
            return False, None, None
        if (
            rejection_sampler.watermark_key is not None
            or rejection_sampler.synthetic_conditional_rates is not None
            or rejection_sampler.fly_window_size != 0
            or rejection_sampler.enable_adaptive_verification
        ):
            return False, None, None

    lp, lm_head = _resolve_logits_processor_and_lm_head(runner.model)
    if lp is None or lm_head is None:
        return False, None, None

    # Local grammar bitmasking requires 32-token-aligned shard start and worker.
    if grammar_output is not None and getattr(
        grammar_output, "structured_output_request_ids", None
    ):
        if getattr(runner, "structured_outputs_worker", None) is None:
            return False, None, None
        vocab_start = int(lm_head.shard_indices.org_vocab_start_index)
        if vocab_start % 32 != 0:
            return False, None, None

    return True, lp, lm_head


def why_not_target_greedy_local_argmax(runner: Any, input_batch: InputBatch) -> str:
    """For logs: which request setting made `can_use_target_greedy_local_argmax` say no."""
    sampler, slots = getattr(runner, "sampler", None), input_batch.idx_mapping_np
    if not is_target_greedy_local_argmax_enabled() or type(sampler) is not Sampler:
        return "server setup"
    if not bool(np.all(sampler.sampling_states.temperature.np[slots] == 0.0)):
        return "temperature"
    if sampler.get_logprobs_dims(slots) is not None:
        return "logprobs"
    if bool(np.any(sampler.may_mask_logits[slots])):
        return "a filter, forced tokens, a logits processor or a thinking budget"
    if bool(np.any(sampler.needs_logits_processing[slots])):
        return "penalties or logit bias"
    return "server setup"


def sample_target_greedy_local_argmax(
    runner: Any,
    hidden_states: torch.Tensor,
    input_batch: InputBatch,
    lp: LogitsProcessor,
    lm_head: VocabParallelEmbedding,
    grammar_output: Any = None,
) -> SamplerOutput:
    """Execute the exact greedy local-argmax target sampling path for both
    non-speculative and speculative decoding batches.
    """
    sample_hidden_states = hidden_states[input_batch.logits_indices]
    target_argmax = vocab_parallel_exact_argmax(
        lp,
        lm_head,
        sample_hidden_states,
        masked_token_ids=getattr(runner, "masked_token_ids", None),
        masked_cache_holder=runner,
        grammar_worker=getattr(runner, "structured_outputs_worker", None),
        grammar_output=grammar_output,
        input_batch=input_batch,
    )

    sampler: Sampler = runner.sampler
    rejection_sampler: RejectionSampler | None = runner.rejection_sampler

    if input_batch.num_draft_tokens == 0 or rejection_sampler is None:
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            input_batch.seq_lens.new_empty(input_batch.num_reqs),
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            sampler.req_states.prefill_len.gpu,
            single_token=True,
        )
        return SamplerOutput(
            sampled_token_ids=target_argmax.view(-1, 1),
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            sampling_mask_tensors=None,
        )

    draft_sampled, _ = gather_draft_sampled(
        input_batch.input_ids,
        input_batch.positions,
        input_batch.logits_indices,
        input_batch.expanded_idx_mapping,
        input_batch.expanded_local_pos,
        sampler.req_states.prefill_len.gpu,
    )
    draft_leaf = getattr(runner, "draft_leaf", None)
    if draft_leaf is not None and draft_leaf.trace:
        draft_leaf.target_argmax = target_argmax
    if draft_leaf is not None and draft_leaf.armed:
        sampled, num_sampled = draft_leaf.verify(
            target_argmax,
            draft_sampled,
            input_batch.cu_num_logits,
            rejection_sampler.num_speculative_steps,
        )
    else:
        sampled, num_sampled = greedy_rejection_sample_from_argmax(
            target_argmax,
            draft_sampled,
            input_batch.cu_num_logits,
            rejection_sampler.num_speculative_steps,
        )
    num_sampled, num_rejected = get_num_sampled_and_rejected(
        num_sampled,
        input_batch.seq_lens,
        input_batch.cu_num_logits,
        input_batch.idx_mapping,
        sampler.req_states.prefill_len.gpu,
    )
    return SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
        sampling_mask_tensors=None,
    )
