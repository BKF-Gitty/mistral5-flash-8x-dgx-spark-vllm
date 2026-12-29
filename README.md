# Mistral 5 Flash (422B MoE) on 8x NVIDIA DGX Spark, original quality

This recipe serves [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)
as one server across **8 DGX Sparks** (tensor-parallel, one rank per node) on Mistral's vLLM fork. It reads images and
takes requests of up to 512K tokens (tested with 507K).

The model's own weights are not reduced further: BF16 for everything except the experts, which the checkpoint ships in
MXFP4. Only the drafter, which guesses ahead, uses smaller formats. The model checks its guesses.

It is the 8-node successor of
[mistral5-flash-4x-dgx-spark-vllm](https://github.com/BKF-Gitty/mistral5-flash-4x-dgx-spark-vllm).

## Results

Measured on 2026-12-29 with this repository's scripts, from a clean checkout. Temperature 0. "Stock" is the same image
without our changes, on the same eight nodes. Details and method: [docs/RESULTS.md](docs/RESULTS.md).

| one user | stock | **this recipe** |
|---|---|---|
| new text, 40 prompts (20 English, 20 Arabic) | 34.2 tok/s | **97.7 tok/s** (95% range 95.6-99.8) |
| extraction and JSON from a 4K-token document | 42 tok/s | **130 tok/s** |
| edits to a text in the prompt (contract, Arabic, code) | 56-59 tok/s | **201-223 tok/s** |
| with ~30K tokens of context | 39.5 tok/s | **106 tok/s** |
| reading a ~10K-token prompt | 1,925-2,012 tok/s | **3,894-4,036 tok/s** |
| reading a ~37K-token prompt | 1,683-2,201 tok/s | **4,264-4,314 tok/s** |
| reading a ~507K-token prompt | not measured | **3,696 tok/s** (137 s) |
| four users at once, total | 121 tok/s | **196 tok/s** |

One 40-prompt run moves by about 1 tok/s either way, so 97 and 99 are the same result. In a chat, copied drafts also
speed up new text that repeats something from the conversation.

### Quality checks

| check | result |
|---|---|
| Predictions compared with stock (7,619 tokens) | 98.2% same first choice, KL 0.0018. Stock against itself after a restart, on four nodes: 98.5% and 0.0018 |
| Questions with one right answer | 17 of 17, as on stock |
| Tool calls with free-form data | 48 of 48 exact; stock 37 of 48 |
| 30-minute mixed load, up to 6 users, with ~120K-token requests | 356 of 356 requests correct, no errors on any node |
| Facts planted in 258K- and 507K-token documents | 6 of 6 |
| Edits with one right answer | 0 wrong words |
| Image questions * | 96 of 96 |
| 800 easily confused amounts on page images * | 4 wrong; the build without copied drafts misreads the same 4 |

\* Measured the same day with the same code on the earlier image build (see "The image" below), not repeated here.

Four ~120K-token prompts sent at the same moment wait for each other: the first words came after 102-115 s.

## What is different from the 4-node recipe

Every speed change has its own switch in `profiles/recommended.env`. [docs/CHANGES.md](docs/CHANGES.md) describes them
one by one.

**Reading the prompt.** Work that later steps do not need is skipped, the attention index is split over the nodes, and
network exchanges run while the experts compute.

**Writing.**

- *Own kernels for 8 nodes.* The matrix kernels are tuned for the smaller slice each node holds, and several small
  launches are merged into one.
- *Two-step exchange over both halves of the network port.* Each node sums its own eighth, then the results are shared.
- *Work hidden behind the network.* The first expert matrix and the next weights are started while an exchange is
  under way.
- *Second guess.* When the drafter stops early, the free slot checks its second choice for the most doubtful token.
  This gives about 10% more tokens per round.
- *Copied drafts.* When the last 12 or more tokens already appear earlier in the text, the next tokens are copied
  from there as the guess. This helps edits, and does not slow new text.

**Two tool-call fixes.** They matter to anyone who runs this vLLM fork with tools, at any speed:

1. *The right token could be blocked.* Trying draft tokens on the live grammar matcher left a stale mask behind in
   llguidance before 1.10 ([guidance-ai/llguidance#389](https://github.com/guidance-ai/llguidance/issues/389)). Drafts
   are now tried on a copy, which costs about 4 microseconds. In a simulation of 93,005 steps, the old code gave 254
   wrong masks and blocked the right token 56 times; the new code did neither. The approach follows a patch in
   [getrefined/nemochonk-flash-4x-dgx-spark](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark).
2. *Numbers arrived as text.* If a tool names no type for a value, vLLM treated it as text, so `483.5` became
   `"483.5"` ([vllm#70330](https://github.com/vllm-project/vllm/issues/70330)). Values now stay as the model wrote
   them. Before the fix, 29 of 72 test calls came back changed.

## What you need

- **8x DGX Spark** (GB10, 128 GB), with **one 200G port of every node cabled to one switch**, the same port on
  each. A Spark shows each port as two network devices, and the recipe uses both.
  Put their names in `cluster.env`.
- The full checkpoint on every node (241 GB each) and the serving image (about 28 GB).
- A computer with ssh access to all eight nodes to run the scripts from.

## Run it

```bash
cp cluster.env.example cluster.env && $EDITOR cluster.env   # eight nodes, rank 0 first
scripts/build-image.sh                                      # the image, on every node
scripts/install.sh                                          # launcher and overlay, on every node
scripts/start.sh                                            # 5 minutes; about 10 the first time
curl http://$MASTER_IP:8895/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "mistral-5-flash", "messages": [{"role": "user", "content": "Hello"}]}'
scripts/stop.sh
```

The scripts use their own container name (`vllm_mistral5_8x`), folder and cache, so they do not touch an installation of
the 4-node recipe. Both recipes cannot serve on the same nodes at once.

To repeat the measurements: `scripts/start.sh profiles/stock.env && scripts/bench.sh stock`, then
`scripts/start.sh && scripts/bench.sh recommended`, `scripts/soak.sh recommended` and `scripts/longctx.sh recommended`.

### The image

`scripts/build-image.sh` builds `image/Dockerfile` on every node: the vLLM v0.35.0 release image, the vLLM build that
Mistral's fork is based on, and the fork. Earlier recipes, ours included, started from a vLLM *nightly* image. vLLM
deletes those from Docker Hub after about two weeks, and the one needed here is gone. The result holds the same Python
code as the old image, file for file, with slightly different versions of some libraries. Our changes are copied over it
when a container starts; the image itself is not modified.

## Good to know

- **Memory.** At the default setting of 0.70, each node keeps 22-25 GB available while serving, and the chat memory holds
  3.4 million tokens (6.5 full 512K requests). The stock profile leaves only 4-8 GB at the same setting.
- **Use a different port for experiments** if a gateway points at this server. Otherwise users can reach a build you
  are about to stop.
- **Seven draft tokens instead of five** make edits faster (about 217-280 tok/s) but new text about 2% slower. Set
  `MTP_K=7` and `VLLM_MISTRAL5_HYBRID_SUFFIX_MIN_DRAFT=7` if you mostly edit.
- **Do not run the two-step exchange from an older copy of this code.** An early version had a counter that wrapped
  after about 7 days and corrupted results. This version contains the fix.
- **Faster 8-node builds exist** that reduce the weights to 3 or 4 bits, for example
  [ericlewis/spark-nemochonk](https://github.com/ericlewis/spark-nemochonk), whose author reports 137-152 tok/s. This
  recipe keeps the original weights.

## Credits and licence

Built with Google Gemini, OpenAI GPT and Anthropic Claude under the repository owner's direction. It builds on
Mistral's vLLM fork and [benjaminpetit/nemochonk-gb10](https://github.com/benjaminpetit/nemochonk-gb10). Model weights
are not included; they come from Mistral AI under their own licence. See `LICENSE` and `NOTICE`.
