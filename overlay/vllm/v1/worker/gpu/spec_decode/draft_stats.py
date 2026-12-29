# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in draft diagnostics: `VLLM_MISTRAL5_DRAFT_STATS=<file>` (default off).

Per verified round and request, TP rank 0 appends one JSON line:

  r  internal request id (contains the client's X-Request-Id)
  n  round number of this request, from 0
  d  drafted tokens that were verified, in order (no -1 padding)
  t  the draft head's top-3 token ids per drafted position
  p  their probabilities (softmax over the draft head's vocabulary)
  a  how many of `d` the target accepted
  y  the target's token after the accepted ones: at the first rejection if
     a < len(d), else the bonus token
  v  1 if `y` is in the draft head's (possibly reduced) vocabulary
  s  tokens the round emitted (num_sampled): `a` + 1, plus 1 if a leaf hit
  l  only with VLLM_MISTRAL5_DRAFT_LEAF, whether or not a leaf was verified:
       k     tokens the draft head drafted; `d` is one shorter if the leaf took the
             place of the last one, which is then `t[k-1][0]`
       row   verify row the leaf was drafted for (k+1, or k in place of the last
             token), 0 if none was chosen
       par   its parent row: the leaf is an alternative to `d[par]`
       tok   the leaf, as the draft pass chose it, and `prob`, its probability
       in    the token that stood in the leaf's verify row (must equal `tok`)
       hit   1 if it hit
       why   instead of `in` and `hit`: why no leaf was verified
       arg   the target's argmax in every verify row; `arg[par]` is what the leaf
             had to be, `arg[row]` what followed it. Missing if the round did not
             end in the greedy local-argmax path

A line with "hdr" precedes the rounds of each server start.

The drafted tokens and the early-exit confidence still come from the unchanged
code path. The top-3 is a second, separate pass over the draft lm_head whose
result only this file reads, so drafts and accept decisions stay the same. It
costs one extra lm_head pass and all-gather per draft step plus a host sync per
round. Every TP rank must have the flag set: all of them join the all-gather.
"""

import json
import os
from typing import Any, TextIO

import torch

ENV_DRAFT_STATS = "VLLM_MISTRAL5_DRAFT_STATS"
TOP = 3


def draft_stats_path() -> str | None:
    """Output file, or None when the diagnostic is off."""
    raw = os.environ.get(ENV_DRAFT_STATS, "").strip()
    return None if raw.lower() in ("", "0", "false", "no", "off") else raw


def _top(scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-3 `(values, indices)` per row, best first. Overwrites `scores`.

    Repeated max instead of torch.topk: the draft graphs already record max
    inside their IF nodes, and those accept few other node types.
    """
    values, indices = [], []
    for _ in range(TOP):
        value, index = scores.max(dim=-1, keepdim=True)
        scores.scatter_(-1, index, float("-inf"))
        values.append(value)
        indices.append(index)
    return torch.cat(values, dim=-1), torch.cat(indices, dim=-1)


def draft_top_tokens(
    logits_processor: Any, lm_head: Any, hidden_states: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-3 `(ids [M, 3] int64, probs [M, 3] float32)` over all TP shards.

    One 32-byte-per-row all-gather (3 values, 3 ids, local logsumexp, pad), so
    it takes the same 16-byte-aligned route as the drafter's own reduction.
    """
    logits = logits_processor._compute_local_logits_for_top(
        lm_head, hidden_states
    ).float()
    rows, tp_size = logits.shape[0], lm_head.tp_size
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    values, indices = _top(logits)
    ids = logits_processor._map_local_to_global_ids(lm_head, indices)
    if tp_size > 1:
        from vllm.distributed import tensor_model_parallel_all_gather

        # Vocabulary ids stay below 2^24, so float32 holds them exactly.
        local = torch.cat([values, ids.float(), lse, torch.zeros_like(lse)], dim=-1)
        gathered = tensor_model_parallel_all_gather(local, dim=-1).view(
            rows, tp_size, 2 * TOP + 2
        )
        values, order = _top(gathered[:, :, :TOP].reshape(rows, -1).clone())
        ids = gathered[:, :, TOP : 2 * TOP].reshape(rows, -1).gather(-1, order)
        lse = torch.logsumexp(gathered[:, :, 2 * TOP], dim=-1, keepdim=True)
    return ids.to(torch.int64), torch.exp(values - lse)


class DraftTopRecorder:
    """Per-step top-3 buffers, written inside `sample_draft` on every rank.

    Fixed buffers and GPU-side indexing by `draft_step` only, so the writes can
    be recorded in the draft CUDA graphs, including their IF nodes.
    """

    def __init__(self, max_num_reqs: int, num_steps: int, device: Any) -> None:
        shape = (max_num_reqs, num_steps, TOP)
        self.ids = torch.zeros(shape, dtype=torch.int64, device=device)
        self.probs = torch.zeros(shape, dtype=torch.float32, device=device)

    def record(
        self, model: Any, hidden_states: torch.Tensor, draft_step: torch.Tensor
    ) -> None:
        ids, probs = draft_top_tokens(
            model.logits_processor, model.lm_head, hidden_states
        )
        rows, step = ids.shape[0], draft_step.view(1)
        self.ids[:rows].index_copy_(1, step, ids.unsqueeze(1))
        self.probs[:rows].index_copy_(1, step, probs.unsqueeze(1))


class DraftStatsWriter:
    """Joins each round's verdict with the top-3 of the drafts it judged."""

    def __init__(
        self, out: TextIO, header: dict[str, Any], draft_vocab: set[int] | None
    ) -> None:
        self.out = out
        self.draft_vocab = draft_vocab
        # Top-3 of the drafts proposed last, waiting for their verification.
        self.pending: dict[str, tuple[list[list[int]], list[list[float]]]] = {}
        self.rounds: dict[str, int] = {}
        self._write({"hdr": 1, **header})

    def _write(self, record: dict[str, Any]) -> None:
        # The container is stopped with `docker rm -f`, so leave nothing buffered.
        self.out.write(json.dumps(record, separators=(",", ":")) + "\n")
        self.out.flush()

    def on_verify(
        self,
        req_ids: list[str],
        drafts: list[list[int]],
        num_scheduled: list[int],
        num_sampled: list[int],
        sampled: list[list[int]],
        leaf: list[dict[str, Any]] | None = None,
    ) -> None:
        """Log a verified round. Must run before `on_propose` of the same step.
        `leaf` is `DraftLeaf.round_log` of the round, one entry per request."""
        for i, req_id in enumerate(req_ids):
            top = self.pending.pop(req_id, None)
            chain = drafts[i][: num_scheduled[i]]
            chain = chain[: chain.index(-1)] if -1 in chain else chain
            # No verdict: a prefill chunk, or a decode without drafts.
            if top is None or not chain or num_sampled[i] < 1:
                continue
            accepted = num_sampled[i] - 1
            shown = len(chain)
            extra: dict[str, Any] = {}
            if leaf is not None:
                entry = extra["l"] = leaf[i]
                row = entry["row"]
                if row > 0:  # the leaf is not part of the chain
                    chain = chain[: row - 1]
                    # Show also the token that the leaf replaced.
                    replaced = row == entry["k"] and len(chain) == row - 1
                    shown = len(chain) + replaced
                accepted -= entry.get("hit", 0)
            target = sampled[i][accepted]
            n = self.rounds.get(req_id, 0)
            self.rounds[req_id] = n + 1
            self._write(
                {
                    "r": req_id,
                    "n": n,
                    "d": chain,
                    "t": top[0][:shown],
                    "p": [[round(x, 5) for x in probs] for probs in top[1][:shown]],
                    "a": accepted,
                    "s": num_sampled[i],
                    "y": target,
                    "v": int(self.draft_vocab is None or target in self.draft_vocab),
                    **extra,
                }
            )

    def on_propose(
        self,
        req_ids: list[str],
        ids: list[list[list[int]]],
        probs: list[list[list[float]]],
    ) -> None:
        for i, req_id in enumerate(req_ids):
            self.pending[req_id] = (ids[i], probs[i])

    def discard(self, req_id: str) -> None:
        self.pending.pop(req_id, None)
        self.rounds.pop(req_id, None)


def create_draft_stats_writer(speculator: Any) -> DraftStatsWriter | None:
    """The writer on TP rank 0 when the flag is set, else None.

    Needs the draft model to be loaded. An unusable path fails at startup.
    """
    path = draft_stats_path()
    if path is None or getattr(speculator, "draft_top_recorder", None) is None:
        return None
    lm_head = speculator.model.lm_head
    if lm_head.tp_rank != 0:
        return None
    vocab = getattr(lm_head, "_frspec_full_token_ids", None)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    header = {
        "k": speculator.num_speculative_steps,
        "thr": speculator.dynamic_draft_threshold,
        "min_k": speculator.dynamic_draft_min_k,
        "mode": speculator.dynamic_draft_mode,
        "draft_vocab": None if vocab is None else int(vocab.numel()),
        "env": {
            k: v for k, v in sorted(os.environ.items()) if k.startswith("VLLM_MISTRAL5_")
        },
    }
    return DraftStatsWriter(
        open(path, "a", encoding="utf-8"),
        header,
        None if vocab is None else set(vocab.tolist()),
    )
