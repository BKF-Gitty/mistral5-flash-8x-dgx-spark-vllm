#!/usr/bin/env python3
"""Fit the confidence table of VLLM_MISTRAL5_DRAFT_CALIBRATION on half the prompts of
a VLLM_MISTRAL5_DRAFT_STATS log and check it on the other half.

    python3 bench/draftcal.py draft.jsonl --ms-round 29.7 --ms-verify 0.35 --ms-draft 0.86

The log must come from a run that drafted (nearly) full chains (cut-off 0.01).
Cut-offs are chosen on the fitting half only; "gain" is tokens per second against
today's rule on the other half. Simulated from the log, not measured on a server.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import draftreport as report  # noqa: E402

EDGES = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
CLASSES = 3  # draft step 0, 1, and 2 or later


def bin_of(p):
    return sum(p >= edge for edge in EDGES[1:])


def fit_table(rounds):
    """Acceptance rate per (step class, confidence bin): shrunk a little towards the
    class average, and never falling as the confidence rises."""
    table = []
    for cls in range(CLASSES):
        cells = [[] for _ in EDGES]
        for r in rounds:
            for i in range(min(r["a"] + 1, len(r["d"]))):
                if min(i, CLASSES - 1) == cls:
                    cells[bin_of(r["conf"][i])].append(int(i < r["a"]))
        mean = sum(map(sum, cells)) / sum(map(len, cells))
        row = [(sum(c) + 2 * mean) / (len(c) + 2) for c in cells]
        for j in range(1, len(row)):
            row[j] = max(row[j], row[j - 1])
        table.append([round(x, 3) for x in row])
    return table


def evaluate(rounds, k_max, cut, min_k, table, leaf, args):
    tokens = ms = 0.0
    for r in rounds:
        survival, k = 1.0, len(r["d"])
        for i, p in enumerate(r["conf"]):
            survival *= table[min(i, CLASSES - 1)][bin_of(p)] if table else p
            if i + 1 >= min_k and survival < cut:
                k = i + 1
                break
        leaves = report.likeliest_leaf(r, k) if leaf and k < k_max else ()
        got, rows, extra = report.play(r, k, leaves)[:3]
        tokens += got
        ms += args.ms_verify * (rows + extra) + args.ms_draft * k
    return tokens / len(rounds), ms / len(rounds)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("log")
    ap.add_argument("--ms-round", type=float, required=True)
    ap.add_argument("--ms-verify", type=float, required=True)
    ap.add_argument("--ms-draft", type=float, required=True)
    ap.add_argument("--today", default="0.55:2", help="cut-off:min_k running today")
    args = ap.parse_args()
    _, rounds, _ = report.load(args.log)
    k_max = max(len(r["d"]) for r in rounds)
    # A chain cut short by the logging run itself says nothing about longer ones.
    rounds = [r for r in rounds if len(r["d"]) == k_max or r["a"] < len(r["d"])]
    prompts = sorted({r["prompt"] for r in rounds})
    cut0, min_k = args.today.split(":")
    cut0, min_k = float(cut0), int(min_k)
    fixed = args.ms_round - evaluate(rounds, k_max, cut0, min_k, None, False, args)[1]

    def speed(rs, cut, table, leaf):
        tokens, ms = evaluate(rs, k_max, cut, min_k, table, leaf, args)
        return 1000 * tokens / (fixed + ms), tokens

    for fold in (0, 1):
        fit = [r for r in rounds if prompts.index(r["prompt"]) % 2 == fold]
        test = [r for r in rounds if prompts.index(r["prompt"]) % 2 != fold]
        table = fit_table(fit)
        base = speed(test, cut0, None, False)
        print(f"fit on half {fold}: {len(fit)} rounds; tested on {len(test)}")
        for row in table:
            print("    (" + ", ".join(f"{x:.3f}" for x in row) + "),")
        print(f"  today              tokens {base[1]:.3f}")
        for leaf in (False, True):
            for name, tab in (("raw", None), ("calibrated", table)):
                cut = max((c / 100 for c in range(8, 72, 2)), key=lambda c: speed(fit, c, tab, leaf)[0])
                rate, tokens = speed(test, cut, tab, leaf)
                print(
                    f"  {'leaf' if leaf else 'no leaf':7} {name:10} cut-off {cut:.2f}  "
                    f"tokens {tokens:.3f}  gain {100 * (rate / base[0] - 1):+.1f}%"
                )


if __name__ == "__main__":
    main()
