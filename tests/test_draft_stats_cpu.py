#!/usr/bin/env python3
"""No-GPU tests for VLLM_MISTRAL5_DRAFT_STATS and bench/draftreport.py.

Pure standard library (Python 3.10+; also runs under pytest). `torch` is stubbed when missing: only the flag, the log
writer and the report are exercised here. The top-3 pass itself is covered in-image by test_draft_stats.py.
SHOW=1 prints the report made from the synthetic log.
"""
from __future__ import annotations

import ast
import contextlib
import http.server
import importlib.util
import io
import json
import math
import os
import random
import sys
import tempfile
import threading
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GPU = REPO / "overlay/vllm/v1/worker/gpu"


def _import(path: Path):
    stubbed = False
    try:
        import torch  # noqa: F401
    except ImportError:
        sys.modules["torch"] = types.SimpleNamespace(Tensor=object)  # type: ignore[assignment]
        stubbed = True
    try:
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if stubbed:
            del sys.modules["torch"]


stats = _import(GPU / "spec_decode/draft_stats.py")
report = _import(REPO / "bench/draftreport.py")


def test_flag_default_off():
    old = os.environ.pop(stats.ENV_DRAFT_STATS, None)
    try:
        assert stats.draft_stats_path() is None
        for raw in ("", "0", "false", "Off", " no "):
            os.environ[stats.ENV_DRAFT_STATS] = raw
            assert stats.draft_stats_path() is None, raw
        os.environ[stats.ENV_DRAFT_STATS] = "/cache/x.jsonl"
        assert stats.draft_stats_path() == "/cache/x.jsonl"
    finally:
        os.environ.pop(stats.ENV_DRAFT_STATS, None)
        if old is not None:
            os.environ[stats.ENV_DRAFT_STATS] = old


def test_every_hook_is_guarded():
    """With the flag off, nothing of the diagnostic runs beyond an `is not None` check."""
    for path, name in (
        (GPU / "spec_decode/speculator.py", "draft_top_recorder"),
        (GPU / "model_runner.py", "draft_stats"),
    ):
        tree = ast.parse(path.read_text())
        guarded, calls = set(), []
        for node in ast.walk(tree):
            if isinstance(node, ast.If) and f"self.{name} is not None" in ast.unparse(node.test):
                guarded.update(id(n) for stmt in node.body for n in ast.walk(stmt))
            if isinstance(node, ast.Call) and ast.unparse(node.func).startswith(f"self.{name}."):
                calls.append(node)
        assert calls, path
        assert all(id(c) in guarded for c in calls), path


def test_writer_joins_verdict_with_the_drafts_it_judged():
    out = io.StringIO()
    w = stats.DraftStatsWriter(out, {"k": 4}, {1, 2, 3, 4, 5, 9})

    def top(*firsts):
        return [[f, f + 100, f + 200] for f in firsts]

    probs = [[0.5, 0.25, 0.125]] * 4
    # Prompt pass: nothing to judge yet, then the first drafts.
    w.on_verify(["a"], [[-1] * 4], [0], [1], [[7, 0, 0, 0, 0]])
    w.on_propose(["a"], [top(1, 2, 3, 4)], [probs])
    # Early exit after 3; two accepted, the third replaced by 9.
    w.on_verify(["a"], [[1, 2, 3, -1]], [4], [3], [[1, 2, 9, 0, 0]])
    w.on_propose(["a"], [top(5, 6, 7, 8)], [probs])
    # "b" has no drafts pending; the scheduler trimmed "a" to 2 drafts, all accepted, bonus token 77.
    w.on_verify(
        ["b", "a"], [[-1] * 4, [5, 6, 7, 8]], [0, 2], [1, 3],
        [[3, 0, 0, 0, 0], [5, 6, 77, 0, 0]],
    )
    w.on_propose(["a", "b"], [top(1, 2, 3, 4)] * 2, [probs] * 2)
    w.discard("a")
    w.on_verify(["a"], [[1, 2, 3, 4]], [4], [1], [[9, 0, 0, 0, 0]])
    lines = [json.loads(x) for x in out.getvalue().splitlines()]
    assert lines[0] == {"hdr": 1, "k": 4}
    assert lines[1] == {"r": "a", "n": 0, "d": [1, 2, 3], "t": top(1, 2, 3), "p": probs[:3], "a": 2, "s": 3, "y": 9, "v": 1}
    assert lines[2] == {"r": "a", "n": 1, "d": [5, 6], "t": top(5, 6), "p": probs[:2], "a": 2, "s": 3, "y": 77, "v": 0}
    assert len(lines) == 3


def test_writer_keeps_the_leaf_apart_from_the_chain():
    top = [[1, 11, 21], [2, 12, 22], [3, 13, 23], [4, 14, 24]]
    probs = [[0.5, 0.25, 0.125]] * 4
    empty = {"k": 3, "row": 4, "par": 1, "tok": 12, "prob": 0.25}
    last = {**empty, "k": 4}  # the same leaf in place of token 4
    for leaf, drafts, emitted, count, want in (
        # Leaf 12 replaces token 2 (parent row 1): it hit, and one more token came with it.
        ({**empty, "in": 12, "hit": 1}, [1, 2, 3, 12], [1, 12, 50], 3, {"a": 1, "y": 12, "v": 1}),
        # Missed: a plain rejection, then a fully accepted chain.
        ({**empty, "in": 12, "hit": 0}, [1, 2, 3, 12], [1, 9, 0], 2, {"a": 1, "y": 9, "v": 0}),
        ({**empty, "in": 12, "hit": 0}, [1, 2, 3, 12], [1, 2, 3, 60], 4, {"a": 3, "y": 60, "v": 0}),
        # In place of the last token, which the log still shows; the target wanted it.
        ({**last, "in": 12, "hit": 0}, [1, 2, 3, 12], [1, 2, 3, 4], 4, {"a": 3, "y": 4, "v": 0}),
        # Not verified: taken out of the drafts before the round, or only before sampling.
        ({**empty, "why": "x"}, [1, 2, 3, -1], [1, 12, 0], 2, {"a": 1, "y": 12, "v": 1}),
        ({**last, "why": "x"}, [1, 2, 3, 12], [1, 12, 0], 2, {"a": 1, "y": 12, "v": 1}),
        # None chosen.
        ({"k": 4, "row": 0, "par": -1, "why": "x"}, [1, 2, 3, 4], [1, 2, 3, 4, 5], 5, {"a": 4, "y": 5, "v": 0}),
    ):
        out = io.StringIO()
        w = stats.DraftStatsWriter(out, {"k": 4}, {1, 2, 3, 12})
        w.on_propose(["b", "a"], [top] * 2, [probs] * 2)
        other = {"row": 0, "par": -1, "why": "y"}  # of "b", which has no verdict
        w.on_verify(["b", "a"], [drafts] * 2, [0, 4], [1, count], [[1, 0, 0], emitted], [other, leaf])
        line = json.loads(out.getvalue().splitlines()[1])
        chain = top if leaf["row"] == 0 else top[:3]
        shown = 3 if leaf["k"] == 3 else 4
        assert line == {
            "r": "a", "n": 0, "d": [t[0] for t in chain], "t": top[:shown], "p": probs[:shown],
            "s": count, "l": leaf, **want,
        }, line


def test_early_exit_rule_matches_the_engine():
    """The cases of test_syncfree_early_exit.py (cut-off 0.55)."""
    for conf, min_k, want in (
        ([0.40, 0.90, 0.90, 0.90, 0.90], 2, 2),
        ([0.80, 0.80, 0.70, 0.90, 0.90], 2, 3),
        ([0.90, 0.90, 0.90, 0.60, 0.90], 2, 4),
        ([0.95] * 5, 2, 5),
        ([0.40, 0.90, 0.90, 0.90, 0.90], 1, 1),
        ([0.70, 0.70, 0.90, 0.90, 0.90], 1, 2),
    ):
        assert report.drafted(conf, 5, 0.55, min_k) == want, conf
    assert report.drafted([0.90, 0.40, 0.90, 0.90], 4, 0.55, 1, "step") == 2
    assert report.drafted([0.9, 0.9], 5, 0.55, 2) == 3  # wants one more than the log has


def test_a_leaf_hit_yields_exactly_one_more_token():
    r = {"d": [1, 2, 3], "a": 1, "y": 22, "second": [11, 22, 33], "third": [0, 0, 0]}
    assert report.play(r, 3) == (2, 3, 0, False)
    assert report.play(r, 3, (0,)) == (2, 3, 1, False)
    assert report.play(r, 3, (0, 1)) == (3, 3, 2, False)
    assert report.play(r, 1, (0, 1)) == (2, 1, 1, False)  # position 2 not drafted: no leaf there
    assert report.play({**r, "a": 3}, 5) == (4, 3, 0, True)  # all accepted, and the rule wanted more


def test_leaf_in_the_row_early_exit_left_empty():
    r = {"d": [1, 2, 3], "a": 1, "y": 22, "conf": [.9, .5, .9], "second": [11, 22, 33], "second_p": [.05, .4, .05]}
    assert report.likeliest_leaf(r, 3) == (1,)
    assert report.likeliest_leaf(r, 1) == (0,)
    # Position 3 has the best second choice, but the chain rarely gets there.
    assert report.likeliest_leaf({**r, "conf": [.9, .1, .5], "second_p": [.05, .3, .45]}, 3) == (1,)


def test_isotonic():
    f = report.isotonic([(x / 100, int(x >= 50)) for x in range(100)])
    assert f(0.1) < 0.05 and f(0.9) > 0.95 and f(0.0) <= f(0.4) <= f(0.6) <= f(1)
    g = report.isotonic([(x / 100, int(x < 50)) for x in range(100)], rising=False)
    assert g(0.1) > 0.95 and g(0.9) < 0.05
    flat = report.isotonic([(0.7, int(i % 10 < 7)) for i in range(100)])
    assert abs(flat(0.7) - 0.7) < 1e-9  # equal confidences share one value


def test_cost_aware_rule():
    r = {"d": [1] * 5, "conf": [0.7] * 5}
    model = {c: (lambda x: 0.7, lambda x: 0.12, 0.7) for c in range(3)}
    # One token is worth 12 ms: every step pays at 0.5 + 0.3 ms, position 3's leaf (0.49 * 0.12 * 12 = 0.71 ms) included.
    assert report.cost_aware(r, model, 12, 0.5, 0.3, 5, 3) == (5, [0, 1, 2], 5)
    # At 0.8 ms per verified token that leaf no longer pays.
    assert report.cost_aware(r, model, 12, 0.8, 0.3, 5, 3) == (5, [0, 1], 5)
    # At 4 ms: position 3 would save 0.343 * 12 = 4.1 ms, less than a pass plus a verified token.
    assert report.cost_aware(r, model, 12, 4.0, 0.3, 5, 3) == (2, [], 2)


def _synthetic(path: Path, bench: Path):
    """Chains of 5 with P(accept) = 0.7 per position; the second choice is right in 40% of first rejections."""
    rng, truth, rows = random.Random(1), [], []
    with open(path, "w") as log:

        def put(**record):
            log.write(json.dumps(record) + "\n")

        put(hdr=1, k=5, thr=0.01, min_k=2, mode="survival", draft_vocab=98304)
        put(r="chatcmpl-other", n=0, d=[1], t=[[1, 2, 3]], p=[[1, 0, 0]], a=1, y=4, v=1)
        for lang in ("en", "ar"):
            for q in range(10):
                rid, made, n = f"chatcmpl-draftbench-{lang}-{q:02d}", 1, 0
                while made < 300 + 9:  # some rounds run past the last token
                    a = 0
                    while a < 5 and rng.random() < 0.7:
                        a += 1
                    hit = a < 5 and rng.random() < 0.4
                    put(r=rid + "-abc", n=n, d=[10, 11, 12, 13, 14],
                        t=[[10 + i, 20 + i, 30 + i] for i in range(5)],
                        p=[[0.7, 0.2, 0.05]] * 5, a=a, y=20 + a if hit else 99, v=int(hit))
                    if 40 <= made < 300:
                        truth.append((lang, a, hit))
                    made, n = made + a + 1, n + 1
                rows.append({"id": rid[9:], "resp_id": rid, "tokens": 300, "answer_from": 40})
    bench.write_text(json.dumps({"rows": rows}))
    return truth


def test_report_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        log, bench = Path(tmp) / "log.jsonl", Path(tmp) / "bench.json"
        truth = _synthetic(log, bench)
        header, rounds, unknown = report.load(log, bench)
        assert unknown == 1 and header["k"] == 5
        answer = [r for r in rounds if r["lang"] in ("en", "ar")]
        assert len(answer) == len(truth)
        assert any(r["lang"] == "en reasoning" for r in rounds)
        want = sum(min(a, 3) + 1 for _, a, _ in truth) / len(truth)
        want_leaf = sum(min(a, 3) + 1 + (hit and a < 3) for _, a, hit in truth) / len(truth)
        argv, sys.argv = sys.argv, ["draftreport.py", str(log), "--bench", str(bench), "--today", "3:0.01:2"]
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                report.main()
        finally:
            sys.argv = argv
        text = out.getvalue()
        both = text[text.index("--- simulated rules, both"):].splitlines()

        def tokens(label):
            row = next(x for x in both if x.startswith(f"  {label:48s} "))
            return float(row[50:].split()[0])

        assert abs(tokens("today") - want) < 1e-3
        assert abs(tokens("today + leaves at positions 1-3") - want_leaf) < 1e-3
        # A cut-off of 0.01 leaves no row empty, so a leaf that only takes an empty row changes nothing.
        assert tokens("today + 1 leaf only if early exit left a row") == tokens("today")
        assert tokens("today") <= tokens("today + 1 leaf every round (one row wider)") <= tokens("today + leaves at positions 1-3")
        # Acceptance is 0.7 whatever the confidence, so drafting on always pays.
        full = sum(r["a"] + 1 for r in answer) / len(answer)
        assert abs(tokens("cost-aware at 0.3 ms") - full) < 1e-3
        if os.environ.get("SHOW"):
            print(text)


def _leaf_log(path, bench, rng, fault=None):
    """Rounds of a server with leaves (K 5, cut-off 0.4, at least 2), and what the report must find in them."""
    k_max, truth, rows = 5, dict.fromkeys(("rounds", "tokens", "hits", "missed", "replaced", "leaves"), 0), []
    with open(path, "w") as log:
        log.write(json.dumps({"hdr": 1, "k": k_max, "thr": 0.4, "min_k": 2, "mode": "survival"}) + "\n")
        for q in range(6):
            rid, made, n = f"chatcmpl-draftbench-en-{q:02d}", 1, 0
            while made < 400:
                first = [rng.choice((0.5, 0.8, 0.95)) for _ in range(k_max)]
                second = [round((1 - x) * rng.random(), 5) for x in first]
                k, reach = 0, 1.0
                while k < k_max and (k < 2 or reach >= 0.4):
                    reach *= first[k]
                    k += 1
                col = min(k, k_max - 1)
                score = [math.prod(first[:i]) * second[i] for i in range(col)]
                parent = score.index(max(score))
                leaf = k < k_max or max(score) > reach
                chain = k - (leaf and k == k_max)
                a = 0
                while a < chain and rng.random() < first[a]:
                    a += 1
                # What the target says after the accepted tokens: the head's second choice, for a full chain its
                # next token, or something else.
                y = 20 + a if a < chain and rng.random() < 0.6 else 10 + a if a == chain else 99
                right = leaf and a == parent and y == 20 + parent
                entry = {"k": k, "row": 0, "par": -1}
                verified = leaf and fault != "never verified" and rng.random() < 0.8
                if leaf:
                    entry = {"k": k, "row": col + 1, "par": parent, "tok": 20 + parent, "prob": second[parent]}
                hit = int(right and verified and fault != "not counted")
                if verified:
                    entry.update({"in": 20 + parent, "hit": hit})
                else:
                    entry["why"] = "refused" if leaf else "the draft pass chose none"
                arg = [10 + i for i in range(a)] + [y] + [98] * (k_max - a)
                log.write(json.dumps({
                    "r": rid + "-abc", "n": n, "d": [10 + i for i in range(chain)],
                    "t": [[10 + i, 20 + i, 30 + i] for i in range(k)], "p": [[first[i], second[i], 0.0] for i in range(k)],
                    "a": a, "s": a + 1 + hit, "y": y, "v": 1, "l": {**entry, "arg": arg},
                }) + "\n")
                made, n = made + a + 1 + hit, n + 1
                truth["rounds"] += 1
                truth["tokens"] += a + 1 + hit
                truth["hits"] += hit
                truth["missed"] += bool(right) and not hit
                truth["leaves"] += verified
                truth["replaced"] += bool(leaf) and k == k_max and a == chain
            rows.append({"id": rid[9:], "resp_id": rid, "tokens": 400, "answer_from": 0})
    bench.write_text(json.dumps({"rows": rows}))
    return truth


def test_leaf_section_of_the_report():
    with tempfile.TemporaryDirectory() as tmp:
        log, bench = Path(tmp) / "log.jsonl", Path(tmp) / "bench.json"
        for fault in (None, "never verified", "not counted"):
            truth = _leaf_log(log, bench, random.Random(7), fault)
            _, rounds, _ = report.load(log, bench)
            c, why, after = report.leaf_counts(rounds, 5)
            assert len(rounds) == truth["rounds"] and c["tokens"] == truth["tokens"]
            assert c["verified"] == truth["leaves"] and c["hits"] == truth["hits"]
            assert c["lost replaced"] == truth["replaced"] > 0
            assert c["sim hits"] == truth["hits"] + truth["missed"] > 50  # hits a sound server would have had
            assert c["same choice"] == truth["rounds"]
            assert not (c["false hits"] or c["other input"] or c["odd count"] or c["odd accept"])
            lost = c["lost unverified"], c["lost uncounted"]
            assert sum(lost) == truth["missed"] > 0
            assert lost[0] > 0 and (lost[1] > 0) == (fault == "not counted")
            assert (c["hits"] == 0) == bool(fault) and bool(after[True]) == (not fault)
            assert set(why) == {"refused", "the draft pass chose none"}
            argv, sys.argv = sys.argv, ["draftreport.py", str(log), "--bench", str(bench), "--leaf"]
            out = io.StringIO()
            try:
                with contextlib.redirect_stdout(out):
                    report.main()
            finally:
                sys.argv = argv
            text = out.getvalue()
            assert f"{sum(lost[:1])} right leaves never verified" in text and "output check, 6 texts" in text
            assert "simulated rules" not in text
            if os.environ.get("SHOW"):
                print(fault, text)


def test_bench_against_a_stub_server():
    """Counts, joins and prints right against a server that yields 3 tokens per round, 4 rounds of reasoning first."""
    state = {"drafts": 0, "ids": []}

    class Stub(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(f'vllm:spec_decode_num_drafts_total{{engine="0"}} {float(state["drafts"])}\n'.encode())

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            rid = "chatcmpl-" + self.headers["X-Request-Id"]
            state["ids"].append(rid)
            assert body["temperature"] == 0 and body["stream_options"]["continuous_usage_stats"]
            self.send_response(200)
            self.end_headers()
            for n in range(1, body["max_tokens"] + 1, 3):
                state["drafts"] += n > 1
                delta = {"content": "x"} if n > 12 else {"reasoning": "x"}
                chunk = {"id": rid, "choices": [{"delta": delta}], "usage": {"completion_tokens": n}}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    bench = _import(REPO / "bench/draftbench.py")
    argv, host = sys.argv, os.environ.get("MHOST")
    with tempfile.TemporaryDirectory() as tmp:
        sys.argv = ["draftbench.py", "--tokens", "61", "--limit", "2", "--out", f"{tmp}/b.json"]
        os.environ["MHOST"] = f"127.0.0.1:{server.server_port}"
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                bench.main()
        finally:
            sys.argv = argv
            os.environ.pop("MHOST")
            if host is not None:
                os.environ["MHOST"] = host
            server.shutdown()
        rows = json.loads(Path(tmp, "b.json").read_text())["rows"]
    assert [r["id"] for r in rows] == [f"draftbench-{x}-0{i}" for x in ("en", "ar") for i in (0, 1)]
    assert all(r["tokens"] == 61 and r["rounds"] == 20 and r["answer_from"] == 10 for r in rows), rows
    assert all(r["resp_id"] == "chatcmpl-" + r["id"] for r in rows)
    assert out.getvalue().count("tokens/round   3.00 [3.00, 3.00]") == 5, out.getvalue()
    assert "chunks merged by the stream: 0.0%" in out.getvalue()
    assert len(set(bench.EN)) == len(set(bench.AR)) == 20


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
    print("ALL CPU DRAFT-STATS TESTS PASSED!")
