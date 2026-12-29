#!/usr/bin/env python3
"""Replay decode across a cache page, cancel a peer and immediately submit vision + JSON.

MHOST=10.0.0.1:8895 python3 bench/leafstress.py --trials 12
Use --page-size N when /metrics does not advertise the serving block size.
Use --stats FILE with rank 0's existing VLLM_MISTRAL5_DRAFT_STATS JSONL to
prove a hit moved between pages. HTTP alone cannot identify a leaf or slot.
Run on an otherwise idle server. Each trial has independent cache namespaces.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import struct
import time
import urllib.error
import urllib.request
import uuid
import zlib


BASE = "http://" + os.getenv("MHOST", "localhost:8895")
MODEL = os.getenv("MODEL", "mistral-5-flash")
HEADERS = {"Content-Type": "application/json"}
if os.getenv("KEY"):
    HEADERS["Authorization"] = "Bearer " + os.environ["KEY"]


def request(path, rid, **body):
    req = urllib.request.Request(
        BASE + path,
        json.dumps({"model": MODEL, **body}).encode(),
        {**HEADERS, "X-Request-Id": rid},
    )
    try:
        return urllib.request.urlopen(req, timeout=300)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{rid} HTTP {exc.code} {exc.read(1024)!r}") from exc


def post(path, rid, **body):
    with request(path, rid, **body) as response:
        data = json.load(response)
    if "error" in data:
        raise RuntimeError(f"{rid} {data['error']}")
    return data


def metrics():
    try:
        req = urllib.request.Request(BASE + "/metrics", headers=HEADERS)
        with urllib.request.urlopen(req, timeout=5) as response:
            return response.read().decode()
    except OSError:
        return ""


def page_size(text):
    match = re.search(r'^vllm:cache_config_info\{[^}]*\bblock_size="(\d+)"', text, re.M)
    return int(match[1]) if match else None


def hits(text):
    counts = re.findall(
        r"^vllm:prefix_cache_hits_total(?:\{[^}]*\})? (\S+)", text, re.M
    )
    return int(sum(map(float, counts))) if counts else None


def make_prompt(trial, page, gap, tag):
    def encode(text, special):
        return post(
            "/tokenize",
            tag + "-tok" + str(int(special)),
            prompt=text,
            add_special_tokens=special,
        )["tokens"]

    suffix = encode(
        [
            "\n\nA detailed guide to the early termination of commercial leases. Chapter 1. ",
            "\n\nشرح تفصيلي لبنود عقد الإيجار التجاري. الفصل الأول: ",
            "\n\nOn the night the lighthouse went dark, the keeper heard a knock. ",
        ][trial % 3],
        False,
    )
    target = ((len(suffix) + 32 + gap + page - 1) // page) * page - gap
    prefix = encode(
        f"Archive {trial}. " + "A record of the coastal district. " * (target // 4 + 4),
        True,
    )
    prompt = prefix[: target - len(suffix)] + suffix
    if len(prompt) != target:
        raise RuntimeError("tokenizer returned too few padding tokens")
    return prompt


def complete(prompt, n, rid, salt, ordinary):
    # logprobs disables the local greedy verifier (and therefore its leaf).
    # No min_tokens processor on the candidate: that can disqualify the leaf.
    extra = {"logprobs": 5, "return_tokens_as_token_ids": True} if ordinary else {}
    reply = post(
        "/v1/completions",
        rid,
        prompt=prompt,
        cache_salt=salt,
        temperature=0,
        ignore_eos=True,
        max_tokens=n,
        return_token_ids=True,
        add_special_tokens=False,
        **extra,
    )
    c = reply["choices"][0]
    if (c.get("prompt_token_ids") or reply.get("prompt_token_ids")) != prompt:
        raise RuntimeError(f"{rid} prompt ids changed, boundary is invalid")
    if len(c["token_ids"]) != n or c["finish_reason"] != "length":
        raise RuntimeError(f"{rid} truncated completion {c['finish_reason']}")
    if ordinary:
        lp = c["logprobs"]
        if len(lp["token_logprobs"]) != n or not all(
            map(math.isfinite, lp["token_logprobs"])
        ):
            raise RuntimeError(f"{rid} invalid token logprobs")
    return c, (reply["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")


def abort_peer(tag):
    # Close an unfinished response after actual decode output. Never consume
    # the rest of the SSE stream, which would allow the request to finish.
    with request(
        "/v1/completions",
        tag + "-abort",
        prompt=f"{tag} A long tale of the sea.",
        temperature=0,
        stream=True,
        ignore_eos=True,
        max_tokens=2048,
    ) as stream:
        chunks = 0
        for line in stream:
            if not line.startswith(b"data:") or line.strip().endswith(b"[DONE]"):
                continue
            data = json.loads(line[5:])
            if "error" in data:
                raise RuntimeError(data["error"])
            for choice in data["choices"]:
                if choice.get("finish_reason"):
                    raise RuntimeError("second user finished before cancellation")
                if choice.get("text") or choice.get("token_ids"):
                    chunks += 1
                    if chunks == 4:
                        return
    raise RuntimeError("second user did not stream enough text to abort")


def image_request(tag, trial):
    # Small RGB PNG generated locally. Vary the image and the required string
    # so another user's cached grammar or image cannot satisfy the assertion.
    colors = {"red": b"\xff\x00\x00", "green": b"\x00\xff\x00", "blue": b"\x00\x00\xff"}
    color = list(colors)[trial % len(colors)]

    def chunk(kind, data):
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data))
        )

    pixels = (b"\0" + colors[color] * 256) * 256
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 256, 256, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(pixels))
        + chunk(b"IEND", b"")
    )
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["color", "code"],
        "properties": {
            "color": {"type": "string", "enum": list(colors)},
            "code": {"type": "string", "enum": [tag]},
        },
    }
    msg = [
        {
            "type": "image_url",
            "image_url": {
                "url": "data:image/png;base64," + base64.b64encode(png).decode()
            },
        },
        {
            "type": "text",
            "text": f"Return the solid color of the image and code {tag} as JSON.",
        },
    ]
    result = post(
        "/v1/chat/completions",
        tag + "-image",
        temperature=0,
        max_tokens=512,
        reasoning_effort="low",
        messages=[{"role": "user", "content": msg}],
        structured_outputs={"json": schema},
    )
    choice = result["choices"][0]
    content = choice["message"]["content"]
    if choice["finish_reason"] != "stop" or json.loads(content) != {
        "color": color,
        "code": tag,
    }:
        raise AssertionError(f"{tag} image or grammar mismatch {content!r}")


def leaf_moves(stats, rid, prompt_len, ids, page):
    # First verified window starts at the sampled prefill token (output[0]).
    # Only claim a source/destination when the trace aligns to the HTTP ids.
    seen, base, count, crossings = 0, 0, 0, []
    with stats.open() as f:
        for line in f:
            if rid not in line or not line.endswith("\n"):
                continue
            row = json.loads(line)
            if rid not in row.get("r", "") or base + 1 >= len(ids):
                continue
            a = row["a"]
            prefix = row["d"][:a] + [row["y"]]
            if (
                row["n"] != seen
                or ids[base + 1 : base + 1 + len(prefix)]
                != prefix[: len(ids) - 1 - base]
            ):
                raise RuntimeError(f"{rid} unaligned draft trace at round {seen}")
            parent, leaf, hit = row.get("l", (0, None, 0))
            if hit and base + 1 + a < len(ids):
                if parent != a or leaf != row["y"]:
                    raise AssertionError(f"{rid} invalid hit {row}")
                count += 1
                src = prompt_len + base + len(row["d"]) + 1
                dst = prompt_len + base + parent + 1
                if src // page != dst // page:
                    crossings.append((src, dst))
            seen += 1
            base += a + 1 + hit
    if not seen:
        raise RuntimeError(f"{rid} missing from --stats, check rank 0's draft log")
    return count, crossings


def compare(name, got, ref, offset):
    for i, (left, right) in enumerate(
        zip(got["token_ids"], ref["token_ids"], strict=True)
    ):
        if left != right:
            top = ref["logprobs"]["top_logprobs"][i]
            g = top.get(f"token_id:{left}"); g = None if g is None else top[f"token_id:{right}"] - g
            if os.environ.get("NEAR_TIE") and g is not None and g <= float(os.environ["NEAR_TIE"]):
                print(f"NEAR TIE {name} at {offset + i}: {g:.3f} nats"); return
            raise AssertionError(
                f"{name} first difference at {offset + i}, got {left}, "
                f"ordinary {right}, ordinary top 5 {top}"
            )


def trial_run(args, trial, pool):
    tag = "ls-" + uuid.uuid4().hex[:12]
    gap = 2 + trial % (args.k - 1)
    prompt = make_prompt(trial, args.page_size, gap, tag)
    rid = tag + "-live"
    print(f"{rid} trial={trial} prompt={len(prompt)} gap={gap}", flush=True)
    active = pool.submit(complete, prompt, args.tokens, rid, tag, False)
    time.sleep(0.15)
    abort_peer(tag)
    if active.done():
        active.result()
        raise RuntimeError("survivor finished before abort, increase --tokens")
    vision = pool.submit(image_request, tag, trial)
    live, _ = active.result()
    ids = live["token_ids"]
    count, moves = (
        leaf_moves(args.stats, rid, len(prompt), ids, args.page_size)
        if args.stats
        else (None, [])
    )
    # Add one token beyond the completed page. vLLM must compute at least
    # one token and can reuse the entire page containing the committed row.
    boundary = len(prompt) + gap
    if moves:
        boundary = (moves[0][1] // args.page_size + 1) * args.page_size
    cut = boundary + 1 - len(prompt)
    if cut > len(ids):
        raise RuntimeError("crossing too close to the end, increase --tokens")
    replay = prompt + ids[:cut]
    before = hits(metrics())
    warm, cached = complete(replay, args.continuation, tag + "-warm", tag, True)
    after = hits(metrics()) if cached is None else None
    vision.result()
    cold, cold_hits = complete(
        replay, args.continuation, tag + "-cold", tag + "-cold", True
    )
    if cold_hits:
        raise RuntimeError(f"{tag} cold control unexpectedly reused {cold_hits} tokens")
    ordinary, _ = complete(
        prompt, args.tokens, tag + "-ordinary", tag + "-ordinary", True
    )
    compare(tag + " survivor", live, ordinary, len(prompt))
    compare(tag + " prefix", warm, cold, len(replay))
    delta = max(
        abs(x - y)
        for x, y in zip(
            warm["logprobs"]["token_logprobs"],
            cold["logprobs"]["token_logprobs"],
            strict=True,
        )
    )
    evidence = cached
    if evidence is None and before is not None and after is not None:
        evidence = after - before
    print(
        f"{tag} tokens match, image OK, max |Δ logp|={delta:.6g}, "
        f"cached={cached} aggregate_hit_delta={None if cached is not None else evidence} "
        f"needed={boundary} leaf_hits={count} cross_page_moves={moves}",
        flush=True,
    )
    return bool(moves), evidence is not None and evidence >= boundary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=192)
    parser.add_argument("--continuation", type=int, default=24)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--page-size", type=int)
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--require-cache", action="store_true")
    args = parser.parse_args()
    args.page_size = args.page_size or page_size(metrics())
    if not args.page_size:
        parser.error(
            "cache block size missing from /metrics, pass --page-size in tokens"
        )
    if (
        min(args.trials, args.continuation) < 1
        or not 2 <= args.k < args.page_size
        or args.tokens <= args.k
    ):
        parser.error(
            "need positive trials/continuation and 2 <= k < page size and output length"
        )
    print(f"page={args.page_size} k={args.k} trials={args.trials}", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [trial_run(args, trial, pool) for trial in range(args.trials)]
    crossed = sum(x for x, _ in results)
    reused = sum(y for _, y in results)
    print(
        f"{len(results)} exact comparisons of both sequences, cache evidence in {reused} trials, "
        f"crossing evidence in {crossed if args.stats else 'unknown'} trials. "
        "HTTP cannot confirm internal slot identity."
    )
    if args.stats and not crossed:
        raise SystemExit("INCOMPLETE: no page-crossing hit in trace")
    if args.require_cache and not any(y and (x or not args.stats) for x, y in results):
        raise SystemExit("INCOMPLETE: no matching cache evidence for the target page")


if __name__ == "__main__":
    main()
