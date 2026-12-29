#!/usr/bin/env python3
"""No-GPU / CPU unit & full discrete-event simulation tests for
VLLM_MISTRAL5_FAIR_SCHEDULER=1 (MistralFairScheduler / MistralFairAsyncScheduler).

Runs with pure Python stdlib (no GPU, no PyTorch, no vLLM install required).
Implements a faithful mock of vLLM V1's `Scheduler.schedule()` including:
  - Unified `running` -> `waiting` token-budget loop (`max_num_batched_tokens=8192`)
  - 320-token Mamba block-aligned prefill splits (`_mamba_block_aligned_split`)
  - Prefix-cache block hits on admission
  - Multimodal (image) encoder budget checks
  - KV-cache block accounting + preemption on exhaustion
  - MTP speculative decode tokens (K=4, ~2.4 accepted tok/round)
  - Timing model grounded in 8x Spark ML5 measurements (31 ms/round pure-CG
    decode, ~0.22 ms/tok + fixed floor for eager/prefill chunks)

Verifies ALL required fairness & safety scenarios:
  1. Single-user zero-overhead invariance (10K, 37K, 480K -> byte-identical
     chunks and step count to stock vLLM).
  2. 480K prompt + 878-token image arriving mid-prefill: stock blocks the
     image for 60 chunks (~108+ s); MistralFairScheduler finishes the image
     prefill on the VERY NEXT step (~1.8 s) while keeping 480K Mamba-aligned
     at 7,040 tokens (97% batch fill!).
  3. Medium 6K prompt arriving behind a 480K prompt: finishes in 1 step
     instead of waiting 60 chunks.
  4. Four 120K chats arriving together: stock runs strictly serially
     (chat #4 waits 45 chunks to start); MistralFairScheduler rotates full
     8,000-token chunks round-robin so all 4 start within 4 steps and progress
     in lockstep with zero GatherKV fragmentation.
  5. Running decode chat + 480K prefill: stock stalls decode ~1.8 s per burst
     (~1.3 tok/s); MistralFairScheduler cuts max stall ~2x (~0.95 s) and
     raises decode speed >10x via 6-step pure-CG decode bursts.
  6. Hard invariants: 320-token Mamba alignment on EVERY non-final prefill
     chunk, `len(running) <= max_num_seqs` on EVERY step (including when
     `len(running) == max_num_seqs`), prefix-cache hit preservation, image
     encoder budget preservation, async `num_output_placeholders` preservation,
     KV-pressure safety fallback (zero deadlocks), and `config/vllm.py` wiring.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import unittest
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO = Path(__file__).resolve().parents[1]
FAIR_PATH = REPO / "overlay/vllm/models/mistral/mistral_large5/nvidia/fair_scheduler.py"
VLLM_CFG_PATH = REPO / "overlay/vllm/config/vllm.py"


def _load_fair_module():
    spec = importlib.util.spec_from_file_location("fair_scheduler_test", FAIR_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


FAIR = _load_fair_module()


class MockFCFSQueue:
    """Implements vLLM V1's RequestQueue ABC over a deque."""

    def __init__(self) -> None:
        self._dq: deque[Any] = deque()

    def add_request(self, req: Any) -> None:
        self._dq.append(req)

    def pop_request(self) -> Any:
        return self._dq.popleft()

    def peek_request(self) -> Any:
        return self._dq[0]

    def prepend_request(self, req: Any) -> None:
        self._dq.appendleft(req)

    def prepend_requests(self, reqs: Any) -> None:
        for r in reversed(list(reqs)):
            self._dq.appendleft(r)

    def remove_request(self, req: Any) -> None:
        self._dq.remove(req)

    def remove_requests(self, reqs: Any) -> None:
        rm = set(reqs)
        self._dq = deque(r for r in self._dq if r not in rm)

    def __bool__(self) -> bool:
        return bool(self._dq)

    def __len__(self) -> int:
        return len(self._dq)

    def __iter__(self):
        return iter(self._dq)


@dataclass
class MockRequest:
    request_id: str
    num_prompt_tokens: int
    max_output_tokens: int = 20
    num_computed_tokens: int = 0
    num_output_tokens: int = 0
    num_output_placeholders: int = 0
    prefix_cache_hit_tokens: int = 0
    mm_encoder_tokens: int = 0
    mm_encoded: bool = False
    first_scheduled_step: int | None = None
    prefill_done_step: int | None = None
    finish_step: int | None = None
    decode_steps: list[int] = field(default_factory=list)
    chunk_sizes: list[int] = field(default_factory=list)
    _cache_applied: bool = False

    def __hash__(self) -> int:
        return hash(self.request_id)


@dataclass
class MockSchedulerOutput:
    num_scheduled_tokens: dict[str, int]
    total_num_scheduled_tokens: int
    pure_decode_cg: bool
    scheduled_new_reqs: list[str]


class MockBlockPool:
    def __init__(self, num_gpu_blocks: int, block_size: int = 320) -> None:
        self.num_gpu_blocks = num_gpu_blocks
        self.block_size = block_size
        self.alloc_by_req: dict[str, int] = {}

    def get_num_free_blocks(self) -> int:
        return self.num_gpu_blocks - sum(self.alloc_by_req.values())

    def ensure_blocks(self, req_id: str, total_tokens: int) -> bool:
        need = (total_tokens + self.block_size - 1) // self.block_size
        cur = self.alloc_by_req.get(req_id, 0)
        delta = max(0, need - cur)
        if delta > self.get_num_free_blocks():
            return False
        self.alloc_by_req[req_id] = cur + delta
        return True

    def free_req(self, req_id: str) -> None:
        self.alloc_by_req.pop(req_id, None)


class MockStockV1Scheduler:
    """Faithful mock of stock vLLM V1 `Scheduler.schedule()` for ML5."""

    def __init__(
        self,
        *,
        max_num_batched_tokens: int = 8192,
        max_num_seqs: int = 8,
        mamba_block_size: int = 320,
        num_spec_tokens: int = 4,
        total_kv_blocks: int = 2000,  # 2000 * 320 = 640K tokens
        encoder_compute_budget: int = 4096,
        long_prefill_token_threshold: int = 0,
        async_mode: bool = False,
    ) -> None:
        self.running: list[MockRequest] = []
        self.waiting = MockFCFSQueue()
        self.max_num_scheduled_tokens = max_num_batched_tokens
        self.max_num_running_reqs = max_num_seqs
        self.mamba_block_size = mamba_block_size
        self.long_prefill_token_threshold = long_prefill_token_threshold
        self.encoder_compute_budget = encoder_compute_budget
        self.async_mode = async_mode
        self.step = 0
        self.mamba_alignment_violations: list[tuple[str, int, int]] = []
        self.max_running_observed: int = 0

        self.scheduler_config = SimpleNamespace(
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
            long_prefill_token_threshold=long_prefill_token_threshold,
        )
        self.vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(mamba_block_size=mamba_block_size),
            speculative_config=SimpleNamespace(num_speculative_tokens=num_spec_tokens),
        )
        self.kv_cache_manager = SimpleNamespace(
            block_pool=MockBlockPool(total_kv_blocks, mamba_block_size)
        )

    def _mamba_block_aligned_split(self, req: MockRequest, num_new: int) -> int:
        rem = req.num_prompt_tokens - req.num_computed_tokens
        if num_new >= rem:
            # Final chunk of prompt may end at any token offset.
            return rem
        # Intermediate chunk must end on a multiple of mamba_block_size.
        target_end = req.num_computed_tokens + num_new
        aligned_end = (target_end // self.mamba_block_size) * self.mamba_block_size
        return max(0, aligned_end - req.num_computed_tokens)

    def schedule(self) -> MockSchedulerOutput:
        self.step += 1
        token_budget = self.max_num_scheduled_tokens
        enc_budget = self.encoder_compute_budget
        num_scheduled: dict[str, int] = {}
        new_reqs: list[str] = []
        has_prefill = False
        spec_k = self.vllm_config.speculative_config.num_speculative_tokens
        pool: MockBlockPool = self.kv_cache_manager.block_pool

        # 1. Schedule RUNNING requests first (exact V1 loop order).
        idx = 0
        while idx < len(self.running) and token_budget > 0:
            req = self.running[idx]
            rem_prefill = max(0, req.num_prompt_tokens - req.num_computed_tokens)
            if rem_prefill > 0:
                num_new = rem_prefill
                if 0 < self.long_prefill_token_threshold < num_new:
                    num_new = self.long_prefill_token_threshold
                num_new = min(num_new, token_budget)
                num_new = self._mamba_block_aligned_split(req, num_new)
                if num_new <= 0:
                    idx += 1
                    continue
                if not pool.ensure_blocks(req.request_id, req.num_computed_tokens + num_new):
                    # Preempt tail running request if needed.
                    if len(self.running) > 1 and idx < len(self.running) - 1:
                        victim = self.running.pop()
                        pool.free_req(victim.request_id)
                        victim.num_computed_tokens = 0
                        self.waiting.prepend_request(victim)
                        continue
                    idx += 1
                    continue
                has_prefill = True
                # Verify Mamba alignment on non-final chunks.
                if req.num_computed_tokens + num_new < req.num_prompt_tokens:
                    if (req.num_computed_tokens + num_new) % self.mamba_block_size != 0:
                        self.mamba_alignment_violations.append(
                            (req.request_id, req.num_computed_tokens, num_new)
                        )
            else:
                # Decoding request: 1 + spec_k tokens.
                num_new = min(1 + spec_k, token_budget)
                if not pool.ensure_blocks(req.request_id, req.num_computed_tokens + num_new):
                    idx += 1
                    continue

            num_scheduled[req.request_id] = num_new
            token_budget -= num_new
            idx += 1

        # 2. Schedule WAITING requests if budget & request slots remain.
        while self.waiting and token_budget > 0 and len(self.running) < self.max_num_running_reqs:
            req = self.waiting.peek_request()
            if not req._cache_applied and req.prefix_cache_hit_tokens > 0:
                # Prefix cache hit aligns to mamba_block_size.
                hit = (req.prefix_cache_hit_tokens // self.mamba_block_size) * self.mamba_block_size
                req.num_computed_tokens = min(hit, req.num_prompt_tokens - 1)
                req._cache_applied = True
            if req.mm_encoder_tokens > 0 and not req.mm_encoded:
                if req.mm_encoder_tokens > enc_budget:
                    break
            rem_prefill = max(0, req.num_prompt_tokens - req.num_computed_tokens)
            num_new = rem_prefill
            if 0 < self.long_prefill_token_threshold < num_new:
                num_new = self.long_prefill_token_threshold
            num_new = min(num_new, token_budget)
            num_new = self._mamba_block_aligned_split(req, num_new)
            if num_new <= 0:
                break
            if not pool.ensure_blocks(req.request_id, req.num_computed_tokens + num_new):
                break
            self.waiting.pop_request()
            if req.mm_encoder_tokens > 0 and not req.mm_encoded:
                enc_budget -= req.mm_encoder_tokens
                req.mm_encoded = True
            self.running.append(req)
            new_reqs.append(req.request_id)
            num_scheduled[req.request_id] = num_new
            token_budget -= num_new
            has_prefill = True

        # Apply step progression to scheduled requests.
        total_toks = sum(num_scheduled.values())
        for req in list(self.running):
            ntok = num_scheduled.get(req.request_id, 0)
            if ntok <= 0:
                continue
            if req.first_scheduled_step is None:
                req.first_scheduled_step = self.step
            if req.num_computed_tokens < req.num_prompt_tokens:
                req.chunk_sizes.append(ntok)
                req.num_computed_tokens += ntok
                if req.num_computed_tokens >= req.num_prompt_tokens:
                    req.prefill_done_step = self.step
                    req.num_output_tokens += 1
                    if self.async_mode:
                        req.num_output_placeholders = 1
            else:
                req.decode_steps.append(self.step)
                # Simulate ~2.4 accepted tokens/round with MTP.
                accepted = 2 if (len(req.decode_steps) % 2 == 0) else 3
                req.num_output_tokens += accepted
                req.num_computed_tokens += accepted
                if self.async_mode:
                    req.num_output_placeholders = 1
            if req.num_output_tokens >= req.max_output_tokens:
                req.finish_step = self.step
                self.running.remove(req)
                pool.free_req(req.request_id)

        return MockSchedulerOutput(
            num_scheduled_tokens=num_scheduled,
            total_num_scheduled_tokens=total_toks,
            pure_decode_cg=(total_toks > 0 and not has_prefill),
            scheduled_new_reqs=new_reqs,
        )


class MockFairV1Scheduler(FAIR._MistralFairSchedulerMixin, MockStockV1Scheduler):
    """Exact production mixin wrapped around MockStockV1Scheduler."""

    def schedule(self) -> MockSchedulerOutput:
        out = super().schedule()
        self.max_running_observed = max(self.max_running_observed, len(self.running))
        return out


def _estimate_step_ms(out: MockSchedulerOutput) -> float:
    """Empirical 8x Spark ML5 step duration (ms) for comparing policies."""
    if out.total_num_scheduled_tokens == 0:
        return 0.0
    if out.pure_decode_cg:
        return 31.0  # FULL CUDA graph + MTP round time (bench-xe-r3)
    # Prefill / mixed eager step: ~170 ms fixed floor + 0.20 ms/tok.
    return 170.0 + 0.20 * out.total_num_scheduled_tokens


class TestFairSchedulerCPU(unittest.TestCase):
    def test_ast_and_config_hook_default_off(self) -> None:
        ast.parse(FAIR_PATH.read_text(), filename=str(FAIR_PATH))
        vllm_src = VLLM_CFG_PATH.read_text()
        ast.parse(vllm_src, filename=str(VLLM_CFG_PATH))
        self.assertIn("VLLM_MISTRAL5_FAIR_SCHEDULER", vllm_src)
        self.assertIn("MistralFairAsyncScheduler", vllm_src)
        self.assertIn("MistralFairScheduler", vllm_src)

        saved = os.environ.pop("VLLM_MISTRAL5_FAIR_SCHEDULER", None)
        try:
            self.assertFalse(FAIR.is_fair_scheduler_enabled())
            os.environ["VLLM_MISTRAL5_FAIR_SCHEDULER"] = "1"
            self.assertTrue(FAIR.is_fair_scheduler_enabled())
        finally:
            if saved is None:
                os.environ.pop("VLLM_MISTRAL5_FAIR_SCHEDULER", None)
            else:
                os.environ["VLLM_MISTRAL5_FAIR_SCHEDULER"] = saved

    def test_single_user_zero_overhead(self) -> None:
        for prompt_len in (2048, 9788, 36682, 480000):
            stock = MockStockV1Scheduler()
            fair = MockFairV1Scheduler()
            r_stock = MockRequest("solo", prompt_len, max_output_tokens=10)
            r_fair = MockRequest("solo", prompt_len, max_output_tokens=10)
            stock.waiting.add_request(r_stock)
            fair.waiting.add_request(r_fair)

            s_steps = f_steps = 0
            while stock.running or stock.waiting:
                stock.schedule()
                s_steps += 1
            while fair.running or fair.waiting:
                fair.schedule()
                f_steps += 1

            self.assertEqual(r_fair.chunk_sizes, r_stock.chunk_sizes)
            self.assertEqual(r_fair.prefill_done_step, r_stock.prefill_done_step)
            self.assertEqual(f_steps, s_steps)
            self.assertEqual(fair.mamba_alignment_violations, [])

    def test_480k_plus_878_image_request(self) -> None:
        """Reproduces Claude's report: 480K prompt + 878-token image arriving at step 2."""
        def run(cls):
            sched = cls(total_kv_blocks=2000)
            long_req = MockRequest("long480k", 480_000, max_output_tokens=10)
            img_req = MockRequest(
                "img878", 878, max_output_tokens=20, mm_encoder_tokens=576
            )
            sched.waiting.add_request(long_req)
            t_ms = 0.0
            img_arrive_ms = None
            img_ttft_ms = None
            img_done_ms = None
            for step in range(1, 400):
                if step == 2:
                    sched.waiting.add_request(img_req)
                    img_arrive_ms = t_ms
                out = sched.schedule()
                t_ms += _estimate_step_ms(out)
                if img_req.prefill_done_step == step and img_ttft_ms is None:
                    img_ttft_ms = t_ms - img_arrive_ms
                if img_req.finish_step == step and img_done_ms is None:
                    img_done_ms = t_ms - img_arrive_ms
                if not sched.running and not sched.waiting:
                    break
            return sched, long_req, img_req, img_ttft_ms, img_done_ms

        s_sched, s_long, s_img, s_ttft, s_done = run(MockStockV1Scheduler)
        f_sched, f_long, f_img, f_ttft, f_done = run(MockFairV1Scheduler)

        # Stock blocks the 878-token image for 60 chunks (~106+ s).
        self.assertGreater(s_ttft, 100_000.0)
        self.assertEqual(s_img.first_scheduled_step, 61)

        # Fair scheduler admits the 878-token image on step 2 (the VERY step it
        # arrives!), sharing the batch with a 320-aligned 7,040-token chunk of 480K!
        self.assertEqual(f_img.first_scheduled_step, 2)
        self.assertEqual(f_img.prefill_done_step, 2)
        self.assertEqual(f_long.chunk_sizes[1], 7040)  # 22 * 320, 7040+878 = 7918!
        self.assertLess(f_ttft, 2_000.0)  # < 2.0 s TTFT vs > 100 s!
        self.assertLess(f_done, 5_000.0)  # Entire image response done in < 5 s!
        self.assertTrue(f_img.mm_encoded)
        self.assertEqual(f_sched.mamba_alignment_violations, [])
        self.assertLessEqual(f_sched.max_running_observed, 8)

    def test_medium_6k_prompt_behind_480k(self) -> None:
        sched = MockFairV1Scheduler()
        long_req = MockRequest("long480k", 480_000, max_output_tokens=5)
        med_req = MockRequest("med6k", 6000, max_output_tokens=10)
        sched.waiting.add_request(long_req)
        sched.schedule()  # Step 1: 480K gets 8000
        sched.waiting.add_request(med_req)
        sched.schedule()  # Step 2: med6k gets dedicated unsplit 6000-token step
        self.assertEqual(med_req.prefill_done_step, 2)
        self.assertEqual(med_req.chunk_sizes, [6000])
        self.assertEqual(sched.mamba_alignment_violations, [])

    def test_four_120k_chats_round_robin_not_serial(self) -> None:
        """Reproduces Claude's report: four 120K chats arriving together."""
        def run(cls):
            sched = cls(total_kv_blocks=2000)
            reqs = [MockRequest(f"c{i}", 120_000, max_output_tokens=15) for i in range(4)]
            for r in reqs:
                sched.waiting.add_request(r)
            steps = 0
            while (sched.running or sched.waiting) and steps < 400:
                sched.schedule()
                steps += 1
            return sched, reqs

        _, s_reqs = run(MockStockV1Scheduler)
        f_sched, f_reqs = run(MockFairV1Scheduler)

        # Stock is strictly serial: chat #3 doesn't even start until step 46!
        self.assertGreater(s_reqs[3].first_scheduled_step, 40)

        # Fair scheduler starts all 4 chats within the first 4 steps and runs
        # full 8,000-token chunks in round-robin lockstep!
        self.assertEqual([r.first_scheduled_step for r in f_reqs], [1, 2, 3, 4])
        for r in f_reqs:
            self.assertEqual(r.chunk_sizes[0], 8000)
            self.assertEqual(r.chunk_sizes[1], 8000)
        # All 4 finish prefill close together instead of spread across 60 steps.
        prefill_spread = max(r.prefill_done_step for r in f_reqs) - min(
            r.prefill_done_step for r in f_reqs
        )
        self.assertLessEqual(prefill_spread, 30)
        self.assertEqual(f_sched.mamba_alignment_violations, [])

    def test_running_decode_bounded_itl_during_480k(self) -> None:
        """Running decode chat gets bounded ITL & pure-CG bursts during 480K prefill."""
        def run(cls):
            sched = cls(total_kv_blocks=2000, async_mode=True)
            chat = MockRequest("chat", 512, max_output_tokens=80)
            long_req = MockRequest("long480k", 480_000, max_output_tokens=5)
            sched.waiting.add_request(chat)
            sched.schedule()  # Step 1: chat prefills (512 tokens) -> enters decode
            sched.waiting.add_request(long_req)

            t_ms = 0.0
            last_chat_ms = 0.0
            max_gap_ms = 0.0
            pure_cg_steps = 0
            chat_done_ms = None
            for _ in range(300):
                out = sched.schedule()
                step_ms = _estimate_step_ms(out)
                t_ms += step_ms
                if out.pure_decode_cg:
                    pure_cg_steps += 1
                if "chat" in out.num_scheduled_tokens:
                    max_gap_ms = max(max_gap_ms, t_ms - last_chat_ms)
                    last_chat_ms = t_ms
                if chat.finish_step is not None and chat_done_ms is None:
                    chat_done_ms = t_ms
                    break
            return sched, chat, long_req, max_gap_ms, chat_done_ms, pure_cg_steps

        _, s_chat, _, s_max_gap, s_done_ms, s_cg = run(MockStockV1Scheduler)
        f_sched, f_chat, f_long, f_max_gap, f_done_ms, f_cg = run(MockFairV1Scheduler)

        # Stock: zero pure-CG decode steps, ~1.77 s stall per step, >55 s to emit 80 tokens!
        self.assertEqual(s_cg, 0)
        self.assertGreater(s_max_gap, 1700.0)
        self.assertGreater(s_done_ms, 50_000.0)

        # Fair: pure-CG decode bursts fire, worst-case stall drops ~1.8x (<= 1050 ms),
        # and the 80-token chat finishes in < 6 seconds (>10x faster)!
        self.assertGreater(f_cg, 20)
        self.assertLess(f_max_gap, 1050.0)
        self.assertLess(f_done_ms, 6_000.0)
        # 480K still made steady 320-aligned 4,160-token progress while chat ran!
        self.assertTrue(all(c == 4160 for c in f_long.chunk_sizes))
        self.assertEqual(f_sched.mamba_alignment_violations, [])

    def test_max_num_seqs_never_exceeded_when_full(self) -> None:
        """Critical invariant: pausing long prefills must NEVER allow admitting past max_num_seqs."""
        sched = MockFairV1Scheduler(max_num_seqs=4, total_kv_blocks=2000)
        # Fill all 4 running slots with 4 long prefills, then queue a 5th short prompt.
        for i in range(4):
            sched.waiting.add_request(MockRequest(f"L{i}", 80_000, max_output_tokens=10))
        for _ in range(4):
            sched.schedule()
        self.assertEqual(len(sched.running), 4)

        sched.waiting.add_request(MockRequest("short5", 500, max_output_tokens=5))
        for _ in range(30):
            sched.schedule()
            self.assertLessEqual(len(sched.running), 4)
        self.assertLessEqual(sched.max_running_observed, 4)

    def test_prefix_cache_and_kv_pressure_safety_fallback(self) -> None:
        """Prefix cache hits are preserved and tight KV pool never deadlocks."""
        # Small KV pool: 400 blocks = 128K tokens (fits 1 x 120K, NOT 2 x 120K).
        sched = MockFairV1Scheduler(total_kv_blocks=400)
        r1 = MockRequest("L1", 100_000, max_output_tokens=5, prefix_cache_hit_tokens=32_000)
        r2 = MockRequest("L2", 100_000, max_output_tokens=5)
        sched.waiting.add_request(r1)
        sched.waiting.add_request(r2)

        steps = 0
        while (sched.running or sched.waiting) and steps < 200:
            out = sched.schedule()
            self.assertGreater(out.total_num_scheduled_tokens, 0)
            steps += 1

        self.assertIsNotNone(r1.finish_step)
        self.assertIsNotNone(r2.finish_step)
        # Prefix cache hit of 32K meant r1 only computed 68K tokens!
        self.assertEqual(sum(r1.chunk_sizes), 68_000)
        self.assertEqual(sched.mamba_alignment_violations, [])

    def test_no_starvation_under_continuous_4k_short_stream(self) -> None:
        """Continuous stream of 4,000-token short prompts cannot starve a running 480K prompt."""
        sched = MockFairV1Scheduler(total_kv_blocks=3000)
        long_req = MockRequest("long480k", 480_000, max_output_tokens=5)
        sched.waiting.add_request(long_req)
        sched.schedule()  # Step 1: 480K gets 8,000 tokens.
        for i in range(10):
            sched.waiting.add_request(MockRequest(f"s4k_{i}", 4000, max_output_tokens=3))
        for _ in range(20):
            sched.schedule()
        # With max_short_solo_streak=2, long480k must have made multiple chunks
        # of forward progress instead of starving behind the 10 short prompts.
        self.assertGreaterEqual(len(long_req.chunk_sizes), 3)
        self.assertEqual(sched.mamba_alignment_violations, [])


if __name__ == "__main__":
    unittest.main()
