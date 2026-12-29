"""Read a VLLM_MISTRAL5_DRAFT_STATS log and simulate other drafting rules on it. Standard library only.

  python3 draftreport.py LOG.jsonl [--leaf] [--bench draftbench.json] [--today K:CUTOFF:MIN_K] [--ms-round 31] [--ms-verify 0.3,0.8] [--ms-draft 0.3]

--bench    draftbench.py's --out file of the same run: separates the answer from the reasoning text before it, and drops rounds
           the server ran after the last token. Without it, all rounds of a prompt count.
--leaf     print only the draft-leaf section (it appears by itself if the log was made with VLLM_MISTRAL5_DRAFT_LEAF=1)
--today    the rule to call "today" (default: the one the log was made with). Give it when the log comes from a wide run
           (large MTP_K, cut-off 0.01), which is the right log for judging other K and lower cut-offs.
--ms-round measured ms per round under today's rule WITHOUT the stats flag; --ms-verify cost of one more verified token (one or
           more values); --ms-draft cost of one draft pass. They only affect the tok/s columns and the cost-aware rule.

What a simulated round yields: accepted tokens + 1. A leaf is the head's second choice at a drafted position, verified next to
the first choice. If the first choice is rejected there and the leaf is the target's token, the round yields ONE more token: the
leaf itself is the correction the round delivers anyway, and the target's token after it is the gain.
Simulated rounds start where the logged rounds started. A rule that yields more or less would start elsewhere, so read
differences between rules, not absolute values. "open" is the share of rounds in which a rule wanted more drafts than were
logged and all logged ones were accepted: there the simulated yield is a lower bound.
"""
import argparse, json, random, re, statistics, sys
from collections import defaultdict

BINS = [0, .2, .3, .4, .5, .6, .7, .8, .9, .95, .99, 1.0001]


def load(path, bench=None):
    """[round], each with lang, prompt, d, a, y, v, conf (first choice), second, third (token ids)."""
    spans = {}
    if bench:
        for row in json.load(open(bench))["rows"]:
            spans[row["id"]] = (row["resp_id"], row["tokens"], row["answer_from"])
    header, rounds, made, unknown = {}, [], defaultdict(lambda: 1), 0
    for line in open(path):
        rec = json.loads(line)
        if "hdr" in rec:
            header = rec
            continue
        tag = re.search(r"draftbench-(en|ar)-(\d+)", rec["r"])
        if not tag:
            unknown += 1
            continue
        start = made[rec["r"]]
        made[rec["r"]] = start + rec.get("s", rec["a"] + 1)
        part = tag.group(1)
        if spans:
            resp_id, tokens, answer_from = spans.get(tag.group(0), ("", 0, None))
            if not resp_id or not rec["r"].startswith(resp_id) or start >= tokens:
                continue  # another run of the bench, or a round after the last token
            if answer_from is None or start < answer_from:
                part += " reasoning"
        others = [[t for t in ids if t != d] for ids, d in zip(rec["t"], rec["d"])]
        others_p = [[p for t, p in zip(ids, ps) if t != d] for ids, ps, d in zip(rec["t"], rec["p"], rec["d"])]
        rounds.append({"lang": part, "prompt": rec["r"], "n": rec["n"], "start": start, "s": rec.get("s", rec["a"] + 1),
                       "leaf": rec.get("l"), "t": rec["t"], "p": rec["p"], "d": rec["d"], "a": rec["a"], "y": rec["y"], "v": rec["v"],
                       "conf": [ps[ids.index(d)] if d in ids else 0.0 for ps, ids, d in zip(rec["p"], rec["t"], rec["d"])],
                       "odd": sum(ids[0] != d for ids, d in zip(rec["t"], rec["d"])),
                       "second_p": [o[0] for o in others_p], "second": [o[0] for o in others], "third": [o[1] for o in others]})
    return header, rounds, unknown


def drafted(conf, k, cut, min_k, mode="survival"):
    """How many tokens the early-exit rule drafts, given the confidences along the chain (more than logged = wants more)."""
    score = 1.0
    for i, p in enumerate(conf):
        score = p if mode == "step" else score * p
        if i + 1 >= k:
            return k
        if i + 1 >= max(1, min_k) and score < cut:
            return i + 1
    return len(conf) + 1


def likeliest_leaf(r, k):
    """The one position whose second choice the head itself finds likeliest to be needed: chain survives so far x second choice."""
    reach, best, at = 1.0, -1.0, ()
    for i in range(min(k, len(r["d"]))):
        if reach * r["second_p"][i] > best:
            best, at = reach * r["second_p"][i], (i,)
        reach *= r["conf"][i]
    return at


def play(r, k, leaves=()):
    """(tokens, first choices verified, leaves verified, open) of one round that drafts k tokens with leaves at those positions."""
    have = min(k, len(r["d"]))
    a = min(r["a"], have)
    leaves = [i for i in leaves if i < have]
    hit = a < have and a in leaves and r["second"][a] == r["y"]
    return a + 1 + hit, have, len(leaves), k > len(r["d"]) and a == len(r["d"])


# ---- cost-aware rule -------------------------------------------------------------------------------------------------------

def isotonic(pairs, rising=True):
    """Monotone fit of outcome (0/1) on confidence; returns a step function. Starts from a weak prior at the mean."""
    if not pairs:
        return lambda x: 0.0
    tied = defaultdict(lambda: [0, 0])  # equal confidences must share one value
    for x, y in pairs:
        tied[x][0] += y if rising else 1 - y
        tied[x][1] += 1
    blocks = []
    for x in sorted(tied):
        blocks.append([tied[x][0], tied[x][1], x])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] >= blocks[-1][0] / blocks[-1][1]:
            s, n, top = blocks.pop()
            blocks[-1] = [blocks[-1][0] + s, blocks[-1][1] + n, top]
    mean = sum(b[0] for b in blocks) / len(pairs)
    steps = [(top, (s + 2 * mean) / (n + 2)) for s, n, top in blocks]

    def f(x):
        value = next((v for top, v in steps if x <= top), steps[-1][1])
        return value if rising else 1 - value
    return f


def fit(rounds):
    """Per position class (1, 2, 3+): P(accepted | confidence), P(second choice right | confidence), mean acceptance."""
    acc, sec = defaultdict(list), defaultdict(list)
    for r in rounds:
        for i in range(min(r["a"] + 1, len(r["d"]))):  # positions the target really judged
            c = min(i, 2)
            acc[c].append((r["conf"][i], int(i < r["a"])))
            sec[c].append((r["conf"][i], int(i == r["a"] and r["second"][i] == r["y"])))
    return {c: (isotonic(acc[c]), isotonic(sec[c], rising=False), sum(y for _, y in acc[c]) / max(1, len(acc[c]))) for c in range(3)}


def cost_aware(r, model, ms_token, ms_verify, ms_draft, k_max, leaf_depth):
    """Verify a token while its expected time saving beats its cost; the same for a further draft pass and for each leaf."""
    reach, k, leaves, passes = 1.0, 0, [], 0
    for i in range(min(k_max, len(r["d"]) + 1)):
        accepted, second, mean = model[min(i, 2)]
        if i and reach * mean * ms_token <= ms_verify + ms_draft:
            break
        if i == len(r["d"]):
            return i + 1, leaves, passes + 1  # wants a draft the log does not have
        passes += 1
        if i < leaf_depth and reach * second(r["conf"][i]) * ms_token > ms_verify:
            leaves.append(i)
        p = accepted(r["conf"][i])
        if i and reach * p * ms_token <= ms_verify and i not in leaves:
            break
        k, reach = i + 1, reach * p
    return k, leaves, passes


# ---- live draft leaf -------------------------------------------------------------------------------------------------------

def leaf_choice(r, k_max):
    """What the engine's rule (`_choose_leaf_kernel`) picks from the logged top-3: (verify row, parent row, token) or None."""
    k = r["leaf"].get("k", 0)
    if not 0 < k <= len(r["t"]):
        return None  # the log does not have the whole chain
    first = [r["d"][i] if i < len(r["d"]) else r["t"][i][0] for i in range(k)]
    reach, best, parent, token = 1.0, -1.0, -1, -1
    for i in range(k):
        others = [(t, p) for t, p in zip(r["t"][i], r["p"][i]) if t != first[i]]
        if i < min(k, k_max - 1) and reach * others[0][1] > best:
            best, parent, token = reach * others[0][1], i, others[0][0]
        reach *= next((p for t, p in zip(r["t"][i], r["p"][i]) if t == first[i]), 0.0)
    if parent < 0 or (k == k_max and best <= reach):
        return None
    return min(k, k_max - 1) + 1, parent, token


def leaf_counts(rounds, k_max):
    """Everything `leaf_section` prints, as numbers."""
    c = defaultdict(int)
    why, after = defaultdict(int), {True: [], False: []}
    following = {(r["prompt"], r["n"]): r for r in rounds}
    for r in rounds:
        entry, sim = r["leaf"], leaf_choice(r, k_max)
        verified, hit = "why" not in entry, entry.get("hit", 0)
        c["tokens"] += r["s"]
        c["verified"] += verified
        c["replaced"] += verified and entry["row"] == entry.get("k")
        c["hits"] += hit
        if not verified:
            why[entry["why"]] += 1
        # The target's verdict on the leaf that was chosen, verified or not.
        earned = entry["row"] > 0 and r["a"] == entry["par"] and r["y"] == entry["tok"]
        c["lost unverified"] += earned and not verified
        c["lost uncounted"] += earned and verified and not hit
        c["false hits"] += bool(hit) and not earned
        # The same with the rule replayed on the logged top-3.
        c["sim"] += sim is not None
        c["sim hits"] += sim is not None and r["a"] == sim[1] and r["y"] == sim[2]
        chosen = (entry["row"], entry["par"], entry["tok"]) if entry["row"] > 0 else None
        c["same choice"] += chosen == sim
        # A replaced last token that the target wanted.
        gone = entry["row"] > 0 and entry["row"] == entry.get("k") and len(r["d"]) == entry["k"] - 1
        c["lost replaced"] += bool(gone) and r["a"] == len(r["d"]) and r["y"] == r["t"][entry["k"] - 1][0]
        # Consistency of the round itself.
        c["other input"] += verified and entry["in"] != entry["tok"]
        c["odd count"] += r["s"] != r["a"] + 1 + hit
        if "arg" in entry:
            a = next((i for i, (d, y) in enumerate(zip(r["d"], entry["arg"])) if d != y), len(r["d"]))
            c["odd accept"] += a != r["a"]
        if (r["prompt"], r["n"] + 1) in following:
            after[bool(hit)].append(following[r["prompt"], r["n"] + 1])
    return c, why, after


def leaf_section(name, rounds, k_max):
    n = len(rounds)
    c, why, after = leaf_counts(rounds, k_max)
    print(f"\n=== draft leaf, {name}: {n} rounds, {c['tokens'] / n:.3f} tokens per round")
    print(f"  rounds with a verified leaf   {pct(c['verified'], n)}   (in the empty row {pct(c['verified'] - c['replaced'], n).strip()}, "
          f"in place of the last token {pct(c['replaced'], n).strip()}); the rule on the logged top-3 wants {pct(c['sim'], n).strip()}")
    for reason, number in sorted(why.items(), key=lambda x: -x[1]):
        print(f"    no leaf in                  {pct(number, n)}   {reason}")
    print(f"  hits                 live     {c['hits']:6d}   {c['hits'] / n:.3f} per round, {pct(c['hits'], c['verified']).strip()} of leaves")
    print(f"             simulated, same    {c['sim hits']:6d}   {c['sim hits'] / n:.3f} per round, {pct(c['sim hits'], c['sim']).strip()} of leaves")
    print(f"  GPU and simulation chose the same in {pct(c['same choice'], n).strip()} of rounds")
    print(f"  tokens lost: {c['lost unverified']} right leaves never verified, {c['lost uncounted']} verified but not counted as a hit, "
          f"{c['lost replaced']} right last tokens that a leaf replaced")
    net = c["hits"] - c["lost replaced"]
    print(f"  net gain of the leaf in these rounds: {net / n:+.3f} tokens per round ({(c['tokens'] - net) / n:.3f} without it)")
    for hit, label in ((True, "a hit"), (False, "no hit")):
        if after[hit]:
            m = len(after[hit])
            print(f"  round after {label:7s} {m:6d}   {sum(x['s'] for x in after[hit]) / m:.3f} tokens, first draft accepted {pct(sum(x['a'] > 0 for x in after[hit]), m).strip()}")
    print(f"  must be 0: hits without cause {c['false hits']}, leaf row held another token {c['other input']}, "
          f"emitted count off {c['odd count']}, accepted count off {c['odd accept']}")


def output_check(log, bench):
    """Did the client get every token the engine emitted? Compares the log's sums with draftbench.py's counts."""
    rows = {row["resp_id"]: row["tokens"] for row in json.load(open(bench))["rows"]}
    made, late = defaultdict(int), defaultdict(int)
    for line in open(log):
        rec = json.loads(line)
        rid = next((x for x in rows if x and rec.get("r", "").startswith(x)), None)
        if rid:
            text = rid, rec["r"]  # a second run of the bench has the same ids up to a suffix
            late[text] += made[text] + 1 >= rows[rid]
            made[text] += rec.get("s", rec["a"] + 1)
    if made:
        n = len(made)
        print(f"\noutput check, {n} texts: the client got {sum(rows[rid] for rid, _ in made) / n:.1f} tokens per text, the engine emitted "
              f"{sum(made.values()) / n + 1:.1f}; {sum(late.values()) / n:.1f} rounds per text ran after the last token "
              "(1 or 2 are normal; many more mean that emitted tokens are cut off)")


# ---- printing --------------------------------------------------------------------------------------------------------------

def pct(num, den):
    return f"{100 * num / den:5.1f}%" if den else "    - "


def tables(name, rounds):
    depth = max(len(r["d"]) for r in rounds)
    print(f"\n=== {name}: {len({r['prompt'] for r in rounds})} prompts, {len(rounds)} rounds, "
          f"{sum(r['a'] + 1 for r in rounds) / len(rounds):.3f} tokens per logged round")
    print("position  judged  accepted | first rejections: number  2nd choice right  3rd right  neither  | target token outside the draft vocabulary")
    for i in range(depth):
        judged = [r for r in rounds if r["a"] >= i and len(r["d"]) > i]
        rej = [r for r in judged if r["a"] == i]
        s2 = sum(r["second"][i] == r["y"] for r in rej)
        s3 = sum(r["third"][i] == r["y"] for r in rej)
        print(f"   {i + 1}     {len(judged):6d}   {pct(len(judged) - len(rej), len(judged))}  |                  {len(rej):6d}       {pct(s2, len(rej))}"
              f"          {pct(s3, len(rej))}   {pct(len(rej) - s2 - s3, len(rej))}   | {pct(sum(not r['v'] for r in rej), len(rej))}")
    print("calibration (tokens the target judged): head's confidence -> share accepted, by position")
    print("  confidence   " + "".join(f"  pos {c}: n  said  true  " for c in ("1 ", "2 ", "3+")))
    for lo, hi in zip(BINS, BINS[1:]):
        cells = []
        for c in range(3):
            got = [(r["conf"][i], i < r["a"]) for r in rounds for i in range(min(r["a"] + 1, len(r["d"])))
                   if min(i, 2) == c and lo <= r["conf"][i] < hi]
            cells.append(f"  {len(got):7d} {sum(x for x, _ in got) / len(got):5.2f} {sum(y for _, y in got) / len(got):5.2f}  " if got
                         else f"  {0:7d}     -     -  ")
        print(f"  {lo:4.2f}-{min(hi, 1):4.2f}   " + "".join(cells))


def simulate(name, rounds, args, today):
    k0, cut0, min0, mode = today
    by_prompt = defaultdict(list)
    for i, r in enumerate(rounds):
        by_prompt[r["prompt"]].append(i)
    prompts = sorted(by_prompt)
    depth = max(len(r["d"]) for r in rounds)
    rng = random.Random(0)
    draws = [rng.choices(prompts, k=len(prompts)) for _ in range(500)]
    rows = {}

    def run(label, choose):
        """choose(index, round) -> (k, leaf positions, draft passes)."""
        got = []
        for i, r in enumerate(rounds):
            k, leaves, passes = choose(i, r)
            got.append(play(r, k, leaves) + (min(passes, len(r["d"])),))
        n = len(got)
        rows[label] = {"tok": sum(g[0] for g in got) / n, "ver": sum(g[1] for g in got) / n, "leaf": sum(g[2] for g in got) / n,
                       "open": sum(g[3] for g in got) / n, "pass": sum(g[4] for g in got) / n,
                       "sum": {p: sum(got[i][0] for i in by_prompt[p]) for p in prompts}}
        return rows[label]

    def speeds(x):
        return [1000 * x["tok"] / (args.ms_round + v * (x["ver"] + x["leaf"] - base["ver"]) + args.ms_draft * (x["pass"] - base["pass"]))
                for v in args.ms_verify]

    def rule(k, cut, min_k, leaves=()):
        def choose(_, r):
            n = drafted(r["conf"], k, cut, min_k, mode)
            return n, leaves, n
        return choose

    base = run("today", rule(k0, cut0, min0))

    def show(label):
        x = rows[label]
        diff = sorted(sum(x["sum"][p] - base["sum"][p] for p in d) / sum(len(by_prompt[p]) for p in d) for d in draws)
        ci = "" if x is base else f"{x['tok'] - base['tok']:+.3f} [{diff[12]:+.3f}, {diff[487]:+.3f}]"
        print(f"  {label:48s} {x['tok']:6.3f}  {ci:26s} {x['ver']:5.2f} {x['leaf']:5.2f} {x['pass']:6.2f}  {100 * x['open']:4.1f}%  {' '.join(f'{t:6.1f}' for t in speeds(x))}")

    print(f"\n--- simulated rules, {name}. today = K {k0}, cut-off {cut0}, at least {min0}, {mode}")
    print(f"  {'rule':48s} tokens  difference to today [95%]  chain leaves passes  open  tok/s at {'/'.join(map(str, args.ms_verify))} ms per verified token")
    show("today")
    for n in (1, 2, 3):
        label = "today + leaf at position 1" if n == 1 else f"today + leaves at positions 1-{n}"
        run(label, rule(k0, cut0, min0, range(n)))
        show(label)
    for label, spare in (("today + 1 leaf only if early exit left a row", True), ("today + 1 leaf every round (one row wider)", False)):
        def choose(_, r, spare=spare):
            n = drafted(r["conf"], k0, cut0, min0, mode)
            return n, () if spare and n >= k0 else likeliest_leaf(r, n), n
        run(label, choose)
        show(label)
    cuts, grid = (0.01, .2, .3, .4, .5, .55, .7), []
    for k in range(2, max(depth, k0) + 1):
        for cut in cuts:
            grid.append(f"K {k}, cut-off {cut}")
            run(grid[-1], rule(k, cut, min(min0, k)))
    best = []
    for j in range(len(args.ms_verify)):
        best.append(max(grid, key=lambda g: speeds(rows[g])[j]))
    for label in dict.fromkeys(best):
        show(label)
    # Calibration is fitted on the other half of the prompts, so the rule never sees the answers it is judged on.
    half = {p: j % 2 for j, p in enumerate(prompts)}
    models = [fit([r for r in rounds if half[r["prompt"]] != h]) for h in (0, 1)]
    ms_token = args.ms_round / base["tok"]
    for v in args.ms_verify:
        for leaf_depth in (0, 3):
            label = f"cost-aware at {v} ms" + (", leaves 1-3 where worth it" if leaf_depth else "")
            run(label, lambda i, r: cost_aware(r, models[half[r["prompt"]]], ms_token, v, args.ms_draft, max(depth, k0), leaf_depth))
            show(label)
    print("  Other K and cut-offs (the best per verify cost are listed above). Each cell: tokens per round / drafted / tok/s at the "
          "middle verify cost; * = 'open' above 2%")
    print("     " + "".join(f"  cut-off {c:<8}" for c in cuts))
    for n in range(0, len(grid), len(cuts)):
        cells = []
        for g in grid[n:n + len(cuts)]:
            x = rows[g]
            cells.append(f"  {x['tok']:.2f}/{x['ver']:.1f}/{statistics.mean(speeds(x)):5.1f}{'*' if x['open'] > .02 else ' '}  ")
        print(f"  {grid[n].split(',')[0]} " + "".join(cells))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--bench")
    ap.add_argument("--today")
    ap.add_argument("--leaf", action="store_true")
    ap.add_argument("--ms-round", type=float, default=31.0)
    ap.add_argument("--ms-verify", type=lambda s: [float(x) for x in s.split(",")], default=[0.3, 0.8])
    ap.add_argument("--ms-draft", type=float, default=0.3)
    args = ap.parse_args()
    header, rounds, unknown = load(args.log, args.bench)
    if not rounds:
        sys.exit("no draftbench rounds in this log" + (" that match --bench" if args.bench else ""))
    logged = (header.get("k", 5), header.get("thr", 0.0), header.get("min_k", 2), header.get("mode", "survival"))
    today = logged
    if args.today:
        k, cut, min_k = args.today.split(":")
        today = (int(k), float(cut), int(min_k), logged[3])
    print(f"log made with K {logged[0]}, cut-off {logged[1]}, at least {logged[2]}, {logged[3]}; draft vocabulary {header.get('draft_vocab')}; "
          f"{len(rounds)} rounds used, {unknown} from other requests ignored")
    langs = [x for x in ("en", "ar", "en reasoning", "ar reasoning") if any(r["lang"] == x for r in rounds)]
    with_leaf = [r for r in rounds if r["leaf"]]
    if with_leaf:
        for lang in langs:
            some = [r for r in with_leaf if r["lang"] == lang]
            if some:
                leaf_section(lang, some, logged[0])
        leaf_section("all of these", with_leaf, logged[0])
        if header.get("env", {}).get("VLLM_MISTRAL5_DRAFT_CALIBRATION", "0") != "0":
            print("  (draft calibration was on: the simulation uses the raw confidences and may choose other leaves)")
        if args.bench:
            output_check(args.log, args.bench)
    if args.leaf:
        if not with_leaf:
            sys.exit("this log has no leaf fields: was VLLM_MISTRAL5_DRAFT_LEAF=1 set?")
        return
    odd = sum(r["odd"] for r in rounds)
    off = sum(drafted(r["conf"], *logged) != len(r["d"]) for r in rounds)
    print(f"self-check: drafted token is not the logged first choice {odd} times; the rule explains the chain length in "
          f"{pct(len(rounds) - off, len(rounds)).strip()} of rounds (the last rounds before the token limit are shorter)")
    for lang in langs:
        tables(lang, [r for r in rounds if r["lang"] == lang])
    answers = [x for x in langs if "reasoning" not in x]
    for lang in answers:
        simulate(lang, [r for r in rounds if r["lang"] == lang], args, today)
    if len(answers) > 1:
        simulate("both languages", [r for r in rounds if r["lang"] in answers], args, today)


if __name__ == "__main__":
    main()
