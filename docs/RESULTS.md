# Results

All numbers come from `scripts/bench.sh`, `scripts/soak.sh` and `scripts/longctx.sh`, run on 2026-12-29 from a clean
checkout, with the image built by `scripts/build-image.sh`. The output is in
[`bench/results/`](../bench/results/), without the answer texts.

**Changed for publication:** the test texts and questions were made neutral (names of places, currencies, tax rates), and
the two memos of the accuracy test were left out. The numbers here are from the original texts, so a new run can differ
slightly.

## Setup

- 8x DGX Spark (GB10), one 200G port each, on one switch. Memory setting 0.70, 512K limit, 8 requests at most.
- **Stock:** `profiles/stock.env`, the image as built, with the fork's default of 3 draft tokens.
- **This recipe:** `profiles/recommended.env`.
- One start of each. The clients run on the second node. One user unless stated, temperature 0, `reasoning_effort: low`.
- Writing speed is counted after the first token. Reading speed is prompt tokens divided by the time to the first token,
  for a fresh prompt that is not in the cache.

## Writing

| workload | stock | this recipe | change |
|---|---|---|---|
| new text, 40 prompts, 300 tokens each | 34.2 [33.5-34.9] | **97.7** [95.6-99.8] | 2.9x |
| - 20 English | 34.4 | **99.2** | |
| - 20 Arabic | 33.9 | **96.3** | |
| one English explanation, 500 tokens (median of 3) | 36.2 (34.7-38.7) | **112.2** (98.2-113.0) | 3.1x |
| one Arabic explanation, 500 tokens (median of 3) | 34.4 (33.9-34.7) | **104.2** (101.0-105.9) | 3.0x |
| document extraction, 4K-token prompt | 42.1 (41.5-43.3) | **129.7** (127.1-132.4) | 3.1x |
| document to JSON, 4K-token prompt | 42.3 (40.7-45.7) | **130.2** (117.5-130.3) | 3.1x |
| edits (5 texts, 2 rounds) | 56.2-58.6 | **201.1-223.3** | 3.4-3.9x |
| with ~30K tokens of context | 39.5 | **106.4** | 2.7x |
| 4 users at once, total | 121.3 | **195.6** | 1.6x |

Square brackets are 95% intervals over the prompts. Round brackets are the lowest and highest run.

The 40 prompts are the number to compare with: the single explanations are two prompts only, and happen to be easier to
guess. Per round, stock takes 67.0 ms and keeps 2.29 tokens; this recipe takes 25.5 ms and keeps 2.49.

## Reading

| prompt | stock (two runs) | this recipe (two runs) |
|---|---|---|
| ~10K tokens | 1,925, 2,012 | **3,894, 4,036** |
| ~37K tokens | 1,683, 2,201 | **4,264, 4,314** |
| ~73K tokens | 1,066, 2,177 | **4,306, 4,308** |

The first stock pass at the larger sizes is slow. The second is the fairer comparison.

## Long prompts

Three facts planted at 10%, 50% and 90% of a contract-like document, asked back together with a summary. Stock was not
measured at these lengths on eight nodes.

| prompt | reading | time to first word | writing afterwards | facts found |
|---|---|---|---|---|
| 258K tokens | 4,025 tok/s | 64 s | 107.2 tok/s | 3 of 3 |
| 507K tokens | 3,696 tok/s | 137 s | 93.9 tok/s | 3 of 3 |

## Accuracy

`bench/kl.py` gives both builds four texts and reads their prediction for every next token (top 20). *Same first choice*
is how often both rank the same token first. *KL* is how far the whole prediction moved; 0 is identical.

| text (tokens) | same first choice | KL | perplexity, stock and this recipe |
|---|---|---|---|
| Arabic finance and legal memo (953) | 98.53% | 0.00154 | 2.679, 2.681 |
| English lease memo (907) | 98.90% | 0.00142 | 2.321, 2.321 |
| Technical README (3,567) | 96.83% | 0.00296 | 5.852, 5.849 |
| Apache License 2.0 (2,192) | 100% | 0.00009 | 1.025, 1.025 |
| **all (7,619)** | **98.20%** | **0.00177** | 2.880, 2.879 |

Rounding alone moves these numbers. In our 4-node tests with the same texts, stock compared with itself after a restart
gave 98.50% and 0.00176. We did not repeat that restart on eight nodes.

At temperature 0, one of six short answers is identical to stock for its full length. The other five follow it for 11-59
tokens and then take another word where the top choices were close (at most 0.37 nats apart on stock).

## Quality

- **17 of 17** questions with one right answer, on both builds: arithmetic, finance, law, Arabic, JSON, a tool call, and
  facts from a long document. The published wording was run again on this recipe with the same result, not on stock.
- **Tool calls with free-form data:** 48 of 48 exact. Stock 37 of 48; in the failures we read, values such as `962.3` or
  `null` came back as text.
- **Edits:** 0 wrong words on both builds.

Measured the same day with the same code on the earlier image build, on eight nodes: 96 of 96 image questions; 4 of 800
easily confused amounts on page images wrong, the same 4 as without copied drafts; and text written at full speed, then
read back by the server, with about 1% of tokens not its first choice. That share was the same with the second guess on
and off in an earlier build.

## 30-minute load

`scripts/soak.sh`: waves of 1-6 users with chat, prose, Arabic, documents, JSON, tool calls and sampled answers, and a
~120K-token request in every 12th wave. **356 of 356 requests correct** in 125 waves, 202,315 tokens written, 0 errors in
any node's log.
