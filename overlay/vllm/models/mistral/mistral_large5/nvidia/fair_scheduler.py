# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fair chunked-prefill and decode-interleaving scheduler for Mistral Large 5.

Opt-in via ``VLLM_MISTRAL5_FAIR_SCHEDULER=1`` (default OFF), or explicitly via
``--scheduler-cls vllm.models.mistral.mistral_large5.nvidia.fair_scheduler.MistralFairScheduler``
(or ``MistralFairAsyncScheduler`` when ``async_scheduling`` is enabled).

Why stock vLLM V1 options do not solve mixed-load starvation on ML5:
  1. ``--max-num-partial-prefills`` and ``--max-long-partial-prefills`` are V0
     options and are not enforced by vLLM V1's unified ``Scheduler``.
  2. ``--long-prefill-token-threshold`` is enforced in V1, but unconditionally
     shrinks EVERY request's chunk even for a single user (slowing solo 37K/73K
     prefill), still allows 2+ running long prefills to exhaust the 8,192
     budget before ``waiting`` is scanned, and never yields pure CUDA-graph
     decode bursts to active chats.

Design (wrapper around ``super().schedule()`` so KV cache allocation, prefix
caching, 320-token Mamba block alignment, Pixtral multimodal encoder budgets,
preemption, and MTP speculative tokens stay 100% delegated to vLLM):
  1. **Zero single-user overhead**: when ``len(running) + len(waiting) <= 1``
     (or when there are no long prefills competing with other requests),
     delegates straight to ``super().schedule()`` untouched.
  2. **Short-prompt / image fast lane**: when a waiting short prompt
     (``<= short_threshold``, default 4,096 — including 878-token image
     requests) arrives behind a running long prefill (``> long_threshold``,
     default 8,000), reserves enough token budget (aligned to the Mamba block
     size, e.g. 320) so the short prompt finishes in 1 step (~1-2 s instead of
     ~174 s behind a 480K prompt). For short prompts that fit alongside a
     >= short_need 320-aligned long chunk (every prompt <= 3,840 tokens at
     budget=8,192), BOTH run in the same step (~97% batch utilization); for
     3,841..4,096 tokens, the short prompt gets one dedicated unsplit step.
  3. **Round-robin full-chunk rotation for concurrent long prefills**: when
     multiple long prefills (e.g. four 120K chats) compete, rotates full
     8,000-token chunks across up to ``max_concurrent_long`` (default 4)
     requests (subject to KV free-block headroom ``min_kv_free_for_new_long``),
     avoiding both strict serial starvation AND 4x ``GatherKV`` overhead from
     splitting one step across 4 long sequences.
  4. **Bounded decode latency via pure-decode bursts**: when active decode
     chats share the server with a long prefill, caps the long prefill's chunk
     to a 320-aligned ``long_chunk_with_decode`` (default 4,160 -> ~950 ms
     worst-case stall vs ~1,800 ms) and interleaves ``decode_burst_steps``
     (default 6) pure CUDA-graph + MTP decode steps (~186 ms, ~14 tokens)
     after every long-prefill chunk.
  5. **Strict safety invariants**: never pauses a decoding request (only
     partial prefills with ``num_output_placeholders == 0``), decrements
     ``max_num_running_reqs`` by the paused count so ``max_num_seqs`` is never
     exceeded, and automatically falls back to unpaused ``super().schedule()``
     if a planned step schedules 0 tokens (e.g. tight KV memory requiring
     preemption).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

ENV_FAIR_SCHEDULER = "VLLM_MISTRAL5_FAIR_SCHEDULER"
ENV_FAIR_SHORT_THRESHOLD = "VLLM_MISTRAL5_FAIR_SHORT_THRESHOLD"
ENV_FAIR_LONG_THRESHOLD = "VLLM_MISTRAL5_FAIR_LONG_THRESHOLD"
ENV_FAIR_DECODE_BURST_STEPS = "VLLM_MISTRAL5_FAIR_DECODE_BURST_STEPS"
ENV_FAIR_LONG_CHUNK_WITH_DECODE = "VLLM_MISTRAL5_FAIR_LONG_CHUNK_WITH_DECODE"
ENV_FAIR_MAX_CONCURRENT_LONG = "VLLM_MISTRAL5_FAIR_MAX_CONCURRENT_LONG"
ENV_FAIR_MIN_KV_FREE_FOR_NEW_LONG = "VLLM_MISTRAL5_FAIR_MIN_KV_FREE_FOR_NEW_LONG"
ENV_FAIR_MAX_SHORT_SOLO_STREAK = "VLLM_MISTRAL5_FAIR_MAX_SHORT_SOLO_STREAK"

DEFAULT_SHORT_THRESHOLD = 4096
DEFAULT_LONG_THRESHOLD = 8000
DEFAULT_DECODE_BURST_STEPS = 6
DEFAULT_LONG_CHUNK_WITH_DECODE = 4160  # 13 * 320 (above SP 2560 threshold)
DEFAULT_MAX_CONCURRENT_LONG = 4
DEFAULT_MIN_KV_FREE_FOR_NEW_LONG = 0.30
DEFAULT_MAX_SHORT_SOLO_STREAK = 2

_FALSY = frozenset(("", "0", "false", "no", "off"))


def is_fair_scheduler_enabled() -> bool:
    raw = os.getenv(ENV_FAIR_SCHEDULER)
    if raw is None:
        return False
    return raw.strip().lower() not in _FALSY


def _env_int(name: str, default: int, minimum: int = 0) -> int:
    raw = os.getenv(name)
    if not raw or not raw.strip():
        return default
    return max(minimum, int(raw))


def _env_float(name: str, default: float, lo: float = 0.0, hi: float = 1.0) -> float:
    raw = os.getenv(name)
    if not raw or not raw.strip():
        return default
    return min(hi, max(lo, float(raw)))


def align_down(tokens: int, alignment: int) -> int:
    if alignment <= 1:
        return max(0, tokens)
    if tokens <= 0:
        return 0
    return (tokens // alignment) * alignment


def remaining_prefill_tokens(req: Any) -> int:
    prompt_len = int(getattr(req, "num_prompt_tokens", 0))
    computed = int(getattr(req, "num_computed_tokens", 0))
    return max(0, prompt_len - computed)


def is_request_decoding(req: Any) -> bool:
    if remaining_prefill_tokens(req) == 0:
        return True
    # AsyncScheduler sets num_output_placeholders > 0 once a request has
    # entered generation (or finished its final prefill chunk in flight).
    if int(getattr(req, "num_output_placeholders", 0)) > 0:
        return True
    return False


def _req_id(req: Any) -> str:
    return str(getattr(req, "request_id", id(req)))


@dataclass(frozen=True)
class FairSchedulerConfig:
    short_threshold: int = DEFAULT_SHORT_THRESHOLD
    long_threshold: int = DEFAULT_LONG_THRESHOLD
    decode_burst_steps: int = DEFAULT_DECODE_BURST_STEPS
    long_chunk_with_decode: int = DEFAULT_LONG_CHUNK_WITH_DECODE
    max_concurrent_long: int = DEFAULT_MAX_CONCURRENT_LONG
    min_kv_free_for_new_long: float = DEFAULT_MIN_KV_FREE_FOR_NEW_LONG
    max_short_solo_streak: int = DEFAULT_MAX_SHORT_SOLO_STREAK

    @classmethod
    def from_env(cls) -> "FairSchedulerConfig":
        return cls(
            short_threshold=_env_int(
                ENV_FAIR_SHORT_THRESHOLD, DEFAULT_SHORT_THRESHOLD, minimum=1
            ),
            long_threshold=_env_int(
                ENV_FAIR_LONG_THRESHOLD, DEFAULT_LONG_THRESHOLD, minimum=1
            ),
            decode_burst_steps=_env_int(
                ENV_FAIR_DECODE_BURST_STEPS, DEFAULT_DECODE_BURST_STEPS, minimum=0
            ),
            long_chunk_with_decode=_env_int(
                ENV_FAIR_LONG_CHUNK_WITH_DECODE,
                DEFAULT_LONG_CHUNK_WITH_DECODE,
                minimum=320,
            ),
            max_concurrent_long=_env_int(
                ENV_FAIR_MAX_CONCURRENT_LONG, DEFAULT_MAX_CONCURRENT_LONG, minimum=1
            ),
            min_kv_free_for_new_long=_env_float(
                ENV_FAIR_MIN_KV_FREE_FOR_NEW_LONG,
                DEFAULT_MIN_KV_FREE_FOR_NEW_LONG,
                lo=0.0,
                hi=1.0,
            ),
            max_short_solo_streak=_env_int(
                ENV_FAIR_MAX_SHORT_SOLO_STREAK,
                DEFAULT_MAX_SHORT_SOLO_STREAK,
                minimum=1,
            ),
        )


@dataclass(frozen=True)
class StepPlan:
    """Action plan applied around ``super().schedule()`` for one step."""

    passthrough: bool = False
    mode: str = "passthrough"
    paused_running_ids: frozenset[str] = frozenset()
    visible_waiting_ids: tuple[str, ...] | None = None
    long_token_cap: int | None = None


class FairSchedulingPolicy:
    """Stateful, framework-independent fairness policy for ML5 scheduling."""

    def __init__(self, config: FairSchedulerConfig | None = None) -> None:
        self.cfg = config or FairSchedulerConfig.from_env()
        self.step_index: int = 0
        self.decode_burst_remaining: int = 0
        self.short_solo_streak: int = 0
        self.chunks_served: dict[str, int] = {}
        self.last_served_step: dict[str, int] = {}
        self.last_admit_long_step: int = -1

    def _is_long_prefill(self, req: Any) -> bool:
        return (
            not is_request_decoding(req)
            and remaining_prefill_tokens(req) > self.cfg.long_threshold
        )

    def _is_short_prefill(self, req: Any) -> bool:
        rem = remaining_prefill_tokens(req)
        return not is_request_decoding(req) and 0 < rem <= self.cfg.short_threshold

    def _pick_next_running_long(self, running_long: list[Any]) -> Any:
        # Lowest (chunks_served, last_served_step) ensures strict round-robin
        # progress across concurrent long prefills (e.g. four 120K chats).
        return min(
            running_long,
            key=lambda r: (
                self.chunks_served.get(_req_id(r), 0),
                self.last_served_step.get(_req_id(r), -1),
            ),
        )

    def plan_step(
        self,
        *,
        running: list[Any],
        waiting: list[Any],
        max_budget: int,
        max_num_seqs: int,
        alignment: int = 320,
        num_spec_tokens: int = 0,
        kv_free_ratio: float = 1.0,
    ) -> StepPlan:
        """Compute which long prefills to pause, which waiting requests to
        expose, and what 320-aligned per-request token cap to apply."""
        # Fast path: single user or empty server -> 0% overhead, exact stock path.
        if len(running) + len(waiting) <= 1:
            self.decode_burst_remaining = 0
            self.short_solo_streak = 0
            return StepPlan(passthrough=True, mode="single_user")

        running_decodes = [r for r in running if is_request_decoding(r)]
        running_long = [r for r in running if self._is_long_prefill(r)]
        running_other_prefill = [
            r
            for r in running
            if not is_request_decoding(r) and not self._is_long_prefill(r)
        ]

        waiting_short = [r for r in waiting if self._is_short_prefill(r)]
        waiting_long = [r for r in waiting if self._is_long_prefill(r)]
        waiting_other = [
            r
            for r in waiting
            if not self._is_short_prefill(r) and not self._is_long_prefill(r)
        ]

        has_any_long = bool(running_long or waiting_long)
        # No contention involving long prefills -> exact stock path.
        if not has_any_long:
            self.decode_burst_remaining = 0
            self.short_solo_streak = 0
            return StepPlan(passthrough=True, mode="no_long_contention")

        # Pure-decode burst: after a long-prefill chunk ran alongside active
        # decoding chats, give those chats `decode_burst_steps` pure CUDA-graph
        # decode steps (hiding long prefills and waiting queue for ~31 ms each).
        if (
            self.decode_burst_remaining > 0
            and running_decodes
            and not running_other_prefill
        ):
            paused = frozenset(_req_id(r) for r in running_long)
            return StepPlan(
                passthrough=False,
                mode="decode_burst",
                paused_running_ids=paused,
                visible_waiting_ids=(),
                long_token_cap=None,
            )

        # Conservative decode token reservation (1 + spec_k per active decode).
        decode_reserve = len(running_decodes) * (1 + max(0, num_spec_tokens))
        decode_aligned_cap = align_down(
            min(self.cfg.long_chunk_with_decode, max_budget - decode_reserve),
            alignment,
        )
        if decode_aligned_cap < alignment:
            decode_aligned_cap = align_down(max_budget, alignment)

        # Short-prompt / image fast lane: admit waiting short requests ahead of
        # long prefills whenever a request slot is available.
        has_seq_slot = len(running) < max_num_seqs
        if waiting_short and has_seq_slot:
            # Pack as many front waiting short prompts as fit within the
            # short reservation cap while respecting available seq slots.
            free_slots = max_num_seqs - len(running)
            chosen_short: list[Any] = []
            short_need = 0
            max_short_batch = max(self.cfg.short_threshold, max_budget // 2)
            for req in waiting_short:
                if len(chosen_short) >= free_slots:
                    break
                rem = remaining_prefill_tokens(req)
                if chosen_short and short_need + rem > max_short_batch:
                    break
                chosen_short.append(req)
                short_need += rem

            max_single_short = max(remaining_prefill_tokens(r) for r in chosen_short)
            avail_for_long = align_down(
                max_budget - decode_reserve - short_need, alignment
            )
            if running_decodes:
                avail_for_long = min(avail_for_long, decode_aligned_cap)

            # Subcase A: long prefill and short prompt(s) co-run in ONE full
            # batch without clamping any short prompt (avail_for_long >= max_single_short).
            if (
                running_long
                and avail_for_long >= max(alignment, max_single_short)
                and not running_other_prefill
            ):
                target_long = self._pick_next_running_long(running_long)
                paused = frozenset(
                    _req_id(r) for r in running_long if _req_id(r) != _req_id(target_long)
                )
                return StepPlan(
                    passthrough=False,
                    mode="short_plus_long",
                    paused_running_ids=paused,
                    visible_waiting_ids=tuple(_req_id(r) for r in chosen_short),
                    long_token_cap=avail_for_long,
                )

            # Subcase B: short prompt is large enough (e.g. 3841..4096) or
            # running_long is empty -> give short prompt(s) a clean unsplit step
            # (guarded by max_short_solo_streak so running_long never starves).
            if (not running_long) or (
                self.short_solo_streak < self.cfg.max_short_solo_streak
            ):
                paused = frozenset(_req_id(r) for r in running_long)
                return StepPlan(
                    passthrough=False,
                    mode="short_priority",
                    paused_running_ids=paused,
                    visible_waiting_ids=tuple(_req_id(r) for r in chosen_short),
                    long_token_cap=None,
                )

        # Medium waiting prompt (short_threshold < rem <= long_threshold, e.g.
        # 4K-8K) behind a running long prefill: give it a single dedicated step
        # (guarded by max_short_solo_streak) so a 6K prompt never waits 174s
        # behind a 480K prompt.
        if (
            waiting_other
            and running_long
            and has_seq_slot
            and self.short_solo_streak < self.cfg.max_short_solo_streak
        ):
            paused = frozenset(_req_id(r) for r in running_long)
            return StepPlan(
                passthrough=False,
                mode="short_priority",
                paused_running_ids=paused,
                visible_waiting_ids=(_req_id(waiting_other[0]),),
                long_token_cap=None,
            )

        # If a medium/short prefill is already in-flight in `running`, let it
        # finish cleanly without being blocked behind a long prefill.
        if running_other_prefill and running_long:
            paused = frozenset(_req_id(r) for r in running_long)
            return StepPlan(
                passthrough=False,
                mode="finish_short_running",
                paused_running_ids=paused,
                visible_waiting_ids=tuple(_req_id(r) for r in waiting_short + waiting_other),
                long_token_cap=None,
            )

        # Multiple long prefills (e.g. four 120K chats): rotate full aligned
        # chunks across up to `max_concurrent_long` requests, checking KV free
        # headroom before admitting an additional concurrent long prefill.
        long_cap = decode_aligned_cap if running_decodes else None
        can_admit_new_long = (
            bool(waiting_long)
            and has_seq_slot
            and len(running_long) < self.cfg.max_concurrent_long
            and kv_free_ratio >= self.cfg.min_kv_free_for_new_long
        )
        if can_admit_new_long:
            # Admit a new long prefill whenever none is running yet OR every
            # currently running long prefill has received at least 1 chunk.
            min_served = (
                min(self.chunks_served.get(_req_id(r), 0) for r in running_long)
                if running_long
                else 1
            )
            if not running_long or min_served >= 1:
                paused = frozenset(_req_id(r) for r in running_long)
                next_long = waiting_long[0]
                return StepPlan(
                    passthrough=False,
                    mode="admit_long_rr",
                    paused_running_ids=paused,
                    visible_waiting_ids=(_req_id(next_long),),
                    long_token_cap=long_cap,
                )

        if len(running_long) > 1:
            target_long = self._pick_next_running_long(running_long)
            paused = frozenset(
                _req_id(r) for r in running_long if _req_id(r) != _req_id(target_long)
            )
            return StepPlan(
                passthrough=False,
                mode="long_rr",
                paused_running_ids=paused,
                visible_waiting_ids=(),
                long_token_cap=long_cap,
            )

        # Single running long prefill + running decodes (no waiting short, no
        # second long to admit): cap its chunk to `decode_aligned_cap` so the
        # active decode chats see bounded ITL and get a pure-decode burst next.
        if running_long and running_decodes:
            return StepPlan(
                passthrough=False,
                mode="long_with_decode_cap",
                paused_running_ids=frozenset(),
                visible_waiting_ids=(),
                long_token_cap=decode_aligned_cap,
            )

        # Single running long prefill with waiting_long blocked by concurrency
        # or KV cap: run full-budget chunk on the running long prefill.
        return StepPlan(passthrough=True, mode="single_long_full")

    def observe_step(
        self,
        *,
        plan: StepPlan,
        running_after: list[Any],
        waiting_after: list[Any],
        scheduled_tokens_by_req: dict[str, int],
        long_req_ids_before: set[str],
    ) -> None:
        """Update fairness counters after ``super().schedule()`` completes."""
        self.step_index += 1

        if plan.mode == "decode_burst":
            self.decode_burst_remaining = max(0, self.decode_burst_remaining - 1)
        elif plan.mode == "short_priority":
            self.short_solo_streak += 1
        else:
            self.short_solo_streak = 0

        # Track chunks served for every long prefill that actually advanced.
        any_long_advanced = False
        for rid, ntok in scheduled_tokens_by_req.items():
            if ntok > 0 and rid in long_req_ids_before:
                self.chunks_served[rid] = self.chunks_served.get(rid, 0) + 1
                self.last_served_step[rid] = self.step_index
                any_long_advanced = True

        # Arm pure-decode burst whenever a long prefill chunk ran alongside
        # active decoding requests (and not already inside a burst).
        has_running_decodes = any(is_request_decoding(r) for r in running_after)
        has_running_long = any(self._is_long_prefill(r) for r in running_after)
        if (
            any_long_advanced
            and has_running_decodes
            and has_running_long
            and self.cfg.decode_burst_steps > 0
            and plan.mode != "decode_burst"
        ):
            self.decode_burst_remaining = self.cfg.decode_burst_steps
        elif not has_running_decodes or not has_running_long:
            self.decode_burst_remaining = 0

        # Prune finished/aborted requests so dicts never grow unbounded.
        live_ids = {_req_id(r) for r in running_after} | {
            _req_id(r) for r in waiting_after
        }
        for rid in list(self.chunks_served):
            if rid not in live_ids:
                self.chunks_served.pop(rid, None)
                self.last_served_step.pop(rid, None)


class _MistralFairSchedulerMixin:
    """Mixin adding ``FairSchedulingPolicy`` around vLLM V1 ``Scheduler.schedule()``.

    Leaves all KV block allocation, prefix caching, Mamba 320-token alignment,
    multimodal encoder budgeting, preemption, and MTP spec-token management to
    ``super().schedule()``.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._fair_policy = FairSchedulingPolicy(FairSchedulerConfig.from_env())

    def _fair_mamba_alignment(self) -> int:
        vllm_cfg = getattr(self, "vllm_config", None)
        cache_cfg = getattr(vllm_cfg, "cache_config", None)
        mbs = getattr(cache_cfg, "mamba_block_size", None)
        if isinstance(mbs, int) and mbs > 1:
            return mbs
        # Fallback if Scheduler exposes block alignment directly.
        for attr in ("mamba_block_size", "prefill_chunk_alignment"):
            val = getattr(self, attr, None)
            if isinstance(val, int) and val > 1:
                return val
        return 1

    def _fair_num_spec_tokens(self) -> int:
        vllm_cfg = getattr(self, "vllm_config", None)
        spec_cfg = getattr(vllm_cfg, "speculative_config", None)
        if spec_cfg is not None:
            n = getattr(spec_cfg, "num_speculative_tokens", 0)
            if isinstance(n, int) and n > 0:
                return n
        return 0

    def _fair_kv_free_ratio(self) -> float:
        kv_mgr = getattr(self, "kv_cache_manager", None)
        pool = getattr(kv_mgr, "block_pool", None)
        if pool is not None:
            get_free = getattr(pool, "get_num_free_blocks", None)
            total = getattr(pool, "num_gpu_blocks", None)
            if callable(get_free) and isinstance(total, int) and total > 0:
                try:
                    return max(0.0, min(1.0, float(get_free()) / float(total)))
                except Exception:
                    return 1.0
        return 1.0

    def _fair_get_waiting_list(self) -> list[Any]:
        return list(self.waiting)  # type: ignore[attr-defined]

    def _fair_set_waiting_order(self, ordered: list[Any]) -> None:
        q = self.waiting  # type: ignore[attr-defined]
        while len(q) > 0:
            q.pop_request()
        for req in ordered:
            q.add_request(req)

    def schedule(self, *args: Any, **kwargs: Any) -> Any:
        running: list[Any] = self.running  # type: ignore[attr-defined]
        waiting_list = self._fair_get_waiting_list()
        max_budget = int(
            getattr(
                self,
                "max_num_scheduled_tokens",
                getattr(self.scheduler_config, "max_num_batched_tokens", 8192),  # type: ignore[attr-defined]
            )
        )
        max_num_seqs = int(
            getattr(
                self,
                "max_num_running_reqs",
                getattr(self.scheduler_config, "max_num_seqs", 8),  # type: ignore[attr-defined]
            )
        )
        alignment = self._fair_mamba_alignment()
        num_spec = self._fair_num_spec_tokens()
        kv_free_ratio = self._fair_kv_free_ratio()

        plan = self._fair_policy.plan_step(
            running=running,
            waiting=waiting_list,
            max_budget=max_budget,
            max_num_seqs=max_num_seqs,
            alignment=alignment,
            num_spec_tokens=num_spec,
            kv_free_ratio=kv_free_ratio,
        )

        long_ids_before = {
            _req_id(r)
            for r in running + waiting_list
            if self._fair_policy._is_long_prefill(r)
        }

        if plan.passthrough:
            sched_out = super().schedule(*args, **kwargs)  # type: ignore[misc]
            self._fair_policy.observe_step(
                plan=plan,
                running_after=list(self.running),  # type: ignore[attr-defined]
                waiting_after=self._fair_get_waiting_list(),
                scheduled_tokens_by_req=dict(
                    getattr(sched_out, "num_scheduled_tokens", {})
                ),
                long_req_ids_before=long_ids_before,
            )
            return sched_out

        # Snapshot original state so restoration is exact even on exceptions.
        orig_running = list(running)
        orig_waiting = list(waiting_list)
        orig_waiting_ids = {_req_id(r) for r in orig_waiting}
        orig_max_running = getattr(self, "max_num_running_reqs", None)

        paused_running = [
            r for r in orig_running if _req_id(r) in plan.paused_running_ids
        ]
        visible_running = [
            r for r in orig_running if _req_id(r) not in plan.paused_running_ids
        ]

        if plan.visible_waiting_ids is not None:
            waiting_by_id = {_req_id(r): r for r in orig_waiting}
            visible_waiting = [
                waiting_by_id[rid]
                for rid in plan.visible_waiting_ids
                if rid in waiting_by_id
            ]
            vis_wait_set = set(plan.visible_waiting_ids)
            hidden_waiting_ids = {
                _req_id(r) for r in orig_waiting if _req_id(r) not in vis_wait_set
            }
        else:
            visible_waiting = orig_waiting
            hidden_waiting_ids = set()

        has_self_thresh = hasattr(self, "long_prefill_token_threshold")
        orig_self_thresh = getattr(self, "long_prefill_token_threshold", None)
        sched_cfg = getattr(self, "scheduler_config", None)
        has_cfg_thresh = sched_cfg is not None and hasattr(
            sched_cfg, "long_prefill_token_threshold"
        )
        orig_cfg_thresh = (
            getattr(sched_cfg, "long_prefill_token_threshold", None)
            if has_cfg_thresh
            else None
        )

        # Apply temporary plan views.
        running[:] = visible_running
        if orig_max_running is not None and paused_running:
            # Critical invariant: keep (visible_running + admitted + paused) <= max_num_seqs.
            self.max_num_running_reqs = max(0, orig_max_running - len(paused_running))  # type: ignore[attr-defined]
        if plan.visible_waiting_ids is not None:
            self._fair_set_waiting_order(visible_waiting)
        if plan.long_token_cap is not None:
            cap = int(plan.long_token_cap)
            if has_self_thresh:
                self.long_prefill_token_threshold = cap  # type: ignore[attr-defined]
            if has_cfg_thresh:
                sched_cfg.long_prefill_token_threshold = cap

        sched_out = None
        try:
            sched_out = super().schedule(*args, **kwargs)  # type: ignore[misc]
        finally:
            # Restore threshold & max_num_running_reqs unconditionally.
            if orig_max_running is not None:
                self.max_num_running_reqs = orig_max_running  # type: ignore[attr-defined]
            if has_self_thresh:
                self.long_prefill_token_threshold = orig_self_thresh  # type: ignore[attr-defined]
            if has_cfg_thresh:
                sched_cfg.long_prefill_token_threshold = orig_cfg_thresh

            # Restore waiting queue: keep any newly preempted requests at the
            # front, followed by un-admitted requests in their original order.
            post_waiting = self._fair_get_waiting_list()
            post_waiting_ids = {_req_id(r) for r in post_waiting}
            preempted = [r for r in post_waiting if _req_id(r) not in orig_waiting_ids]
            restored_waiting = preempted + [
                r
                for r in orig_waiting
                if _req_id(r) in post_waiting_ids or _req_id(r) in hidden_waiting_ids
            ]
            if plan.visible_waiting_ids is not None:
                self._fair_set_waiting_order(restored_waiting)

            # Restore paused running requests (excluding any already present).
            cur_running_ids = {_req_id(r) for r in running}
            cur_waiting_ids = {_req_id(r) for r in self._fair_get_waiting_list()}
            for r in paused_running:
                rid = _req_id(r)
                if rid not in cur_running_ids and rid not in cur_waiting_ids:
                    running.append(r)

        # Deadlock / KV-pressure safety fallback: if our narrowed view produced
        # 0 scheduled tokens while requests exist, fall back immediately to an
        # unpaused stock schedule() so preemption or admission can proceed.
        total_sched = int(getattr(sched_out, "total_num_scheduled_tokens", 0))
        if total_sched == 0 and (len(running) > 0 or len(self.waiting) > 0):  # type: ignore[attr-defined]
            self._fair_policy.decode_burst_remaining = 0
            sched_out = super().schedule(*args, **kwargs)  # type: ignore[misc]
            plan = StepPlan(passthrough=True, mode="fallback_zero_scheduled")

        self._fair_policy.observe_step(
            plan=plan,
            running_after=list(running),
            waiting_after=self._fair_get_waiting_list(),
            scheduled_tokens_by_req=dict(
                getattr(sched_out, "num_scheduled_tokens", {})
            ),
            long_req_ids_before=long_ids_before,
        )
        return sched_out


try:
    from vllm.v1.core.sched.scheduler import Scheduler as _BaseV1Scheduler
except ImportError:  # pragma: no cover - CPU-only test environments without vLLM
    _BaseV1Scheduler = object  # type: ignore[assignment, misc]

try:
    from vllm.v1.core.sched.async_scheduler import (
        AsyncScheduler as _BaseV1AsyncScheduler,
    )
except ImportError:  # pragma: no cover - CPU-only test environments without vLLM
    _BaseV1AsyncScheduler = _BaseV1Scheduler  # type: ignore[assignment, misc]


class MistralFairScheduler(_MistralFairSchedulerMixin, _BaseV1Scheduler):  # type: ignore[valid-type, misc]
    """Synchronous vLLM V1 Scheduler with ML5 fair prefill/decode policy."""


class MistralFairAsyncScheduler(_MistralFairSchedulerMixin, _BaseV1AsyncScheduler):  # type: ignore[valid-type, misc]
    """Async vLLM V1 Scheduler with ML5 fair prefill/decode policy."""
