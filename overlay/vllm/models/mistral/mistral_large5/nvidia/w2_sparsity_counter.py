# SPDX-License-Identifier: Apache-2.0
"""Lightweight opt-in activation zero-share counter for Mistral 5 Flash w2 layers.

Activated ONLY when ``VLLM_MISTRAL5_W2_SPARSITY_DIR=<dir>`` is set (default OFF:
zero overhead when unset). Records exact-zero shares (``(bf16_bits & 0x7FFF) == 0``)
during eager decode (``1 <= M <= 8``) per ``(domain_tag, kind, layer_name)`` for:
  - ``routed_w2``: 36 target MoE layers + MTP MoE layer (single-row zero%,
    per-active-expert union zero%, non-empty 32-col block fraction, distinct experts)
  - ``shared_w2``: 36 shared expert layers (single-row zero%, all-M union zero%)
  - ``dense_w2``:  4 dense FFN layers (single-row zero%, all-M union zero%)

Domain separation on a live server: write ``english``, ``arabic``, or ``json`` to
``<VLLM_MISTRAL5_W2_SPARSITY_DIR>/tag.txt`` before sending each domain's requests.
Writes ``rank<r>_summary.json`` atomically every flush interval and at process exit.
"""

from __future__ import annotations

import atexit
import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

ENV_W2_SPARSITY_DIR = "VLLM_MISTRAL5_W2_SPARSITY_DIR"
ENV_W2_SPARSITY_MAX_M = "VLLM_MISTRAL5_W2_SPARSITY_MAX_M"

_INITIALIZED = False
_OUT_DIR: Path | None = None
_MAX_M: int = 8
_RANK: int = 0
_CURRENT_TAG: str = "default"
_LAST_TAG_CHECK: float = 0.0
_RECORD_CALLS: int = 0


@dataclass
class _LayerSparsityStats:
    kind: str
    layer: str
    calls: int = 0
    total_m: int = 0
    single_zeros: int = 0
    single_elems: int = 0
    union_zeros: int = 0
    union_elems: int = 0
    nonempty_kb32: int = 0
    total_kb32: int = 0
    distinct_experts_sum: int = 0
    active_pairs_sum: int = 0
    by_m: dict[str, dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "layer": self.layer,
            "calls": self.calls,
            "mean_m": self.total_m / self.calls if self.calls else 0.0,
            "single_zero_frac": (
                self.single_zeros / self.single_elems if self.single_elems else 0.0
            ),
            "union_zero_frac": (
                self.union_zeros / self.union_elems if self.union_elems else 0.0
            ),
            "nonempty_kb32_frac": (
                self.nonempty_kb32 / self.total_kb32 if self.total_kb32 else 0.0
            ),
            "mean_distinct_experts": (
                self.distinct_experts_sum / self.calls if self.calls else 0.0
            ),
            "mean_active_pairs": (
                self.active_pairs_sum / self.calls if self.calls else 0.0
            ),
            "single_zeros": self.single_zeros,
            "single_elems": self.single_elems,
            "union_zeros": self.union_zeros,
            "union_elems": self.union_elems,
            "nonempty_kb32": self.nonempty_kb32,
            "total_kb32": self.total_kb32,
            "distinct_experts_sum": self.distinct_experts_sum,
            "active_pairs_sum": self.active_pairs_sum,
            "by_m": self.by_m,
        }


# Nested: tag -> (kind, layer) -> _LayerSparsityStats
_STATS: dict[str, dict[tuple[str, str], _LayerSparsityStats]] = {}


def _init_if_needed() -> None:
    global _INITIALIZED, _OUT_DIR, _MAX_M, _RANK
    if _INITIALIZED:
        return
    _INITIALIZED = True
    raw = os.getenv(ENV_W2_SPARSITY_DIR, "").strip()
    if not raw:
        _OUT_DIR = None
        return
    _OUT_DIR = Path(raw)
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_m = os.getenv(ENV_W2_SPARSITY_MAX_M, "").strip()
    if raw_m:
        try:
            _MAX_M = max(1, int(raw_m))
        except ValueError:
            _MAX_M = 8
    try:
        _RANK = int(os.getenv("RANK", os.getenv("LOCAL_RANK", "0")))
    except ValueError:
        _RANK = 0
    atexit.register(flush_w2_sparsity_summary)


def is_w2_sparsity_recording_enabled() -> bool:
    """Fast O(1) check; returns False unless ``VLLM_MISTRAL5_W2_SPARSITY_DIR`` is set."""
    if not _INITIALIZED:
        _init_if_needed()
    return _OUT_DIR is not None


def reset_w2_sparsity_counter(*, out_dir: str | Path | None = None, max_m: int = 8) -> None:
    """Reset counter state (for unit tests and offline scripts)."""
    global _INITIALIZED, _OUT_DIR, _MAX_M, _CURRENT_TAG, _LAST_TAG_CHECK, _RECORD_CALLS
    _STATS.clear()
    _RECORD_CALLS = 0
    _CURRENT_TAG = "default"
    _LAST_TAG_CHECK = 0.0
    _MAX_M = max_m
    if out_dir is not None:
        _OUT_DIR = Path(out_dir)
        _OUT_DIR.mkdir(parents=True, exist_ok=True)
        _INITIALIZED = True
    else:
        _INITIALIZED = False
        _OUT_DIR = None


def set_w2_sparsity_tag(tag: str) -> None:
    global _CURRENT_TAG, _LAST_TAG_CHECK
    _CURRENT_TAG = tag.strip() or "default"
    _LAST_TAG_CHECK = time.monotonic()


def _get_tag() -> str:
    global _CURRENT_TAG, _LAST_TAG_CHECK
    now = time.monotonic()
    if _OUT_DIR is not None and (now - _LAST_TAG_CHECK) >= 0.25:
        _LAST_TAG_CHECK = now
        tag_file = _OUT_DIR / "tag.txt"
        if tag_file.is_file():
            try:
                txt = tag_file.read_text().strip()
                if txt:
                    _CURRENT_TAG = txt
            except OSError:
                pass
    return _CURRENT_TAG


def _exact_nonzero_mask(x: torch.Tensor) -> torch.Tensor:
    """Exact IEEE nonzero boolean mask (treats both +0.0 and -0.0 as zero)."""
    if x.dtype == torch.bfloat16:
        return (x.contiguous().view(torch.int16) & 0x7FFF) != 0
    return x != 0


def _get_entry(tag: str, kind: str, layer: str) -> _LayerSparsityStats:
    by_tag = _STATS.setdefault(tag, {})
    key = (kind, layer)
    entry = by_tag.get(key)
    if entry is None:
        entry = _LayerSparsityStats(kind=kind, layer=layer)
        by_tag[key] = entry
    return entry


def _update_by_m(
    entry: _LayerSparsityStats,
    m: int,
    single_zeros: int,
    single_elems: int,
    union_zeros: int,
    union_elems: int,
    distinct_experts: int,
) -> None:
    mk = str(m)
    rec = entry.by_m.get(mk)
    if rec is None:
        rec = {
            "calls": 0,
            "single_zeros": 0,
            "single_elems": 0,
            "union_zeros": 0,
            "union_elems": 0,
            "distinct_experts_sum": 0,
        }
        entry.by_m[mk] = rec
    rec["calls"] += 1
    rec["single_zeros"] += single_zeros
    rec["single_elems"] += single_elems
    rec["union_zeros"] += union_zeros
    rec["union_elems"] += union_elems
    rec["distinct_experts_sum"] += distinct_experts


def record_routed_w2_sparsity(
    layer: str,
    activated_down_input: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    tag: str | None = None,
) -> None:
    """Record exact-zero share for routed MoE `w2` input `[M*top_k, K_in]`.

    Only runs during eager execution (never during CUDA graph capture) and for
    decode batches `1 <= M <= _MAX_M`.
    """
    global _RECORD_CALLS
    if not is_w2_sparsity_recording_enabled():
        return
    if activated_down_input.is_cuda and torch.cuda.is_current_stream_capturing():
        return
    m = int(topk_ids.shape[0])
    if m <= 0 or m > _MAX_M:
        return

    with torch.no_grad():
        top_k = int(topk_ids.shape[1])
        k_in = int(activated_down_input.shape[-1])
        x = activated_down_input.reshape(m * top_k, k_in)
        ids = topk_ids.reshape(m * top_k)
        valid_mask = ids >= 0
        if not bool(valid_mask.any().item()):
            return
        valid_ids = ids[valid_mask]
        nz = _exact_nonzero_mask(x[valid_mask])  # [P_valid, K_in] bool

        p_valid = int(nz.shape[0])
        single_elems = p_valid * k_in
        single_nz = int(nz.sum().item())
        single_zeros = single_elems - single_nz

        # Per-active-expert union across rows sharing an expert in this step
        uniq_experts, inv = torch.unique(valid_ids, return_inverse=True)
        n_uniq = int(uniq_experts.numel())
        union_nz_per_e = torch.zeros((n_uniq, k_in), dtype=torch.bool, device=nz.device)
        union_nz_per_e.index_reduce_(0, inv, nz, "amax", include_self=True)
        union_elems = n_uniq * k_in
        union_nz = int(union_nz_per_e.sum().item())
        union_zeros = union_elems - union_nz

        num_kb = k_in // 32
        if num_kb > 0 and k_in % 32 == 0:
            kb_any = union_nz_per_e.view(n_uniq, num_kb, 32).any(dim=-1)
            nonempty_kb32 = int(kb_any.sum().item())
            total_kb32 = n_uniq * num_kb
        else:
            nonempty_kb32 = 0
            total_kb32 = 0

    use_tag = tag if tag is not None else _get_tag()
    entry = _get_entry(use_tag, "routed_w2", layer)
    entry.calls += 1
    entry.total_m += m
    entry.single_zeros += single_zeros
    entry.single_elems += single_elems
    entry.union_zeros += union_zeros
    entry.union_elems += union_elems
    entry.nonempty_kb32 += nonempty_kb32
    entry.total_kb32 += total_kb32
    entry.distinct_experts_sum += n_uniq
    entry.active_pairs_sum += p_valid
    _update_by_m(entry, m, single_zeros, single_elems, union_zeros, union_elems, n_uniq)

    _RECORD_CALLS += 1
    if _RECORD_CALLS % 512 == 0:
        flush_w2_sparsity_summary()


def record_dense_or_shared_w2_sparsity(
    kind: str,
    layer: str,
    activated_input: torch.Tensor,
    *,
    tag: str | None = None,
) -> None:
    """Record exact-zero share for `shared_w2` or `dense_w2` input `[M, K_in]`."""
    global _RECORD_CALLS
    if not is_w2_sparsity_recording_enabled():
        return
    if activated_input.is_cuda and torch.cuda.is_current_stream_capturing():
        return
    if activated_input.ndim < 2:
        return
    x = activated_input.reshape(-1, activated_input.shape[-1])
    m, k_in = int(x.shape[0]), int(x.shape[1])
    if m <= 0 or m > _MAX_M:
        return

    with torch.no_grad():
        nz = _exact_nonzero_mask(x)  # [M, K_in]
        single_elems = m * k_in
        single_nz = int(nz.sum().item())
        single_zeros = single_elems - single_nz

        union_nz_row = nz.any(dim=0)  # [K_in]
        union_elems = k_in
        union_nz = int(union_nz_row.sum().item())
        union_zeros = union_elems - union_nz

        num_kb = k_in // 32
        if num_kb > 0 and k_in % 32 == 0:
            kb_any = union_nz_row.view(num_kb, 32).any(dim=-1)
            nonempty_kb32 = int(kb_any.sum().item())
            total_kb32 = num_kb
        else:
            nonempty_kb32 = 0
            total_kb32 = 0

    use_tag = tag if tag is not None else _get_tag()
    entry = _get_entry(use_tag, kind, layer)
    entry.calls += 1
    entry.total_m += m
    entry.single_zeros += single_zeros
    entry.single_elems += single_elems
    entry.union_zeros += union_zeros
    entry.union_elems += union_elems
    entry.nonempty_kb32 += nonempty_kb32
    entry.total_kb32 += total_kb32
    entry.distinct_experts_sum += 1
    entry.active_pairs_sum += m
    _update_by_m(entry, m, single_zeros, single_elems, union_zeros, union_elems, 1)

    _RECORD_CALLS += 1
    if _RECORD_CALLS % 512 == 0:
        flush_w2_sparsity_summary()


def get_w2_sparsity_snapshot() -> dict:
    """Return a JSON-serializable snapshot of all recorded sparsity counters."""
    return {
        "rank": _RANK,
        "max_m": _MAX_M,
        "tags": {
            tag: [e.to_dict() for _, e in sorted(entries.items())]
            for tag, entries in sorted(_STATS.items())
        },
    }


def flush_w2_sparsity_summary() -> Path | None:
    """Atomically write ``rank<r>_summary.json`` into ``VLLM_MISTRAL5_W2_SPARSITY_DIR``."""
    if _OUT_DIR is None or not _STATS:
        return None
    out_path = _OUT_DIR / f"rank{_RANK}_summary.json"
    payload = json.dumps(get_w2_sparsity_snapshot(), indent=2)
    fd, tmp_name = tempfile.mkstemp(prefix=".w2_sparsity_", suffix=".json", dir=str(_OUT_DIR))
    try:
        with os.fdopen(fd, "w") as f:
            f.write(payload)
        os.replace(tmp_name, out_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return out_path
