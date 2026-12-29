#!/usr/bin/env python3
"""Container & live-server verification test for VLLM_MISTRAL5_FAIR_SCHEDULER=1.

Two modes:
  1. Default (no `--url`, runs inside the Spark container image without a GPU):
     Verifies real `vllm.v1.core.sched.scheduler.Scheduler` and
     `AsyncScheduler` inheritance, `resolve_obj_by_qualname` resolution, and
     `VLLM_MISTRAL5_FAIR_SCHEDULER` default-OFF / opt-in class selection.
  2. Live server (`--url http://10.0.0.1:8895`):
     Runs a controlled mixed-load fairness probe (one long prompt + an arriving
     short prompt + a concurrent decoding chat) and prints TTFT and max decode
     ITL.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import threading
import time
import urllib.request


def test_in_image_classes() -> None:
    from vllm.utils.import_utils import resolve_obj_by_qualname
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.scheduler import Scheduler

    from vllm.models.mistral.mistral_large5.nvidia.fair_scheduler import (
        MistralFairAsyncScheduler,
        MistralFairScheduler,
        is_fair_scheduler_enabled,
    )

    assert issubclass(MistralFairScheduler, Scheduler)
    assert issubclass(MistralFairAsyncScheduler, AsyncScheduler)
    assert (
        resolve_obj_by_qualname(
            "vllm.models.mistral.mistral_large5.nvidia.fair_scheduler.MistralFairScheduler"
        )
        is MistralFairScheduler
    )
    assert (
        resolve_obj_by_qualname(
            "vllm.models.mistral.mistral_large5.nvidia.fair_scheduler.MistralFairAsyncScheduler"
        )
        is MistralFairAsyncScheduler
    )
    saved = os.environ.pop("VLLM_MISTRAL5_FAIR_SCHEDULER", None)
    try:
        assert not is_fair_scheduler_enabled()
        os.environ["VLLM_MISTRAL5_FAIR_SCHEDULER"] = "1"
        assert is_fair_scheduler_enabled()
    finally:
        if saved is None:
            os.environ.pop("VLLM_MISTRAL5_FAIR_SCHEDULER", None)
        else:
            os.environ["VLLM_MISTRAL5_FAIR_SCHEDULER"] = saved
    print("[in-image] PASS: MistralFairScheduler & MistralFairAsyncScheduler verified")


def _stream_request(url: str, model: str, content: str, max_tokens: int) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "low",
    }
    req = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    stamps: list[float] = []
    usage = None
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            if d.get("choices"):
                delta = d["choices"][0]["delta"]
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    stamps.append(time.perf_counter() - t0)
    total = time.perf_counter() - t0
    ttft = stamps[0] if stamps else total
    max_itl = max((b - a for a, b in zip(stamps, stamps[1:])), default=0.0)
    return {
        "prompt_tokens": (usage or {}).get("prompt_tokens", 0),
        "completion_tokens": (usage or {}).get("completion_tokens", 0),
        "ttft_s": ttft,
        "total_s": total,
        "max_itl_s": max_itl,
    }


def run_live_probe(url: str, model: str, long_tokens: int) -> None:
    rnd = random.Random(time.time_ns())
    long_text = " ".join(
        f"Clause {i}: item {rnd.randint(1, 99999)} shall settle in {rnd.randint(2, 90)} days."
        for i in range(long_tokens // 14)
    ) + "\nSummarize in one sentence."
    short_text = "What is 17 * 23? Answer with just the number."
    chat_text = "Write a 300-word explanation of how commercial lease break options work."

    results: dict[str, dict] = {}

    def _run(key: str, text: str, max_tok: int, delay: float) -> None:
        if delay > 0:
            time.sleep(delay)
        results[key] = _stream_request(url, model, text, max_tok)

    threads = [
        threading.Thread(target=_run, args=("long", long_text, 16, 0.0)),
        threading.Thread(target=_run, args=("short", short_text, 16, 1.5)),
        threading.Thread(target=_run, args=("decode", chat_text, 250, 0.2)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    for k in ("long", "short", "decode"):
        r = results[k]
        print(
            f"[live] {k:6s}: pt={r['prompt_tokens']:6d} ct={r['completion_tokens']:4d} "
            f"ttft={r['ttft_s']:6.2f}s total={r['total_s']:6.2f}s max_itl={r['max_itl_s']*1e3:7.1f}ms"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="", help="Live vLLM /v1/chat/completions URL")
    parser.add_argument("--model", default="mistral-5-flash")
    parser.add_argument("--long-tokens", type=int, default=120000)
    args = parser.parse_args()
    if args.url:
        run_live_probe(args.url, args.model, args.long_tokens)
    else:
        test_in_image_classes()


if __name__ == "__main__":
    main()
