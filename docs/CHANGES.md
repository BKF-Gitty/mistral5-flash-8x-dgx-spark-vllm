# What each change does

Every change lives in `overlay/` (a copy of the files it modifies or adds, laid out like the image's
`site-packages`) and sits behind its own environment variable, off by default. The two tool-call fixes in section 14
are the exception: they are always on. `profiles/recommended.env` turns on the set measured in
[RESULTS.md](RESULTS.md).

**What stays exact.** The model's own weights are used as shipped: BF16, and MXFP4 for the routed experts. The changes
below leave the arithmetic as it was, or change only the order in which FP32 values are added. Smaller number formats
are used only in the drafter, whose guesses the full model checks.

Sections 1-8 come from the 4-node recipe,
[mistral5-flash-4x-dgx-spark-vllm](https://github.com/BKF-Gitty/mistral5-flash-4x-dgx-spark-vllm). Sections 9-14 are
new for eight nodes.

## 1. One-shot RoCE sums across the nodes

`VLLM_ROCENANTE_ALLREDUCE=1`, `VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL=1`

(Timings in sections 1-7 come from the 4-node recipe, where these changes were first made.)

On a multi-node GB10 cluster the fork falls back to NCCL for every tensor-parallel sum: ~84 us each, 147 per
round. FlashInfer already ships RoCEnante (`b12x.comm.roce`), a one-shot RDMA all-reduce and all-gather for small
messages; this change wires it into vLLM's TP communicator for messages up to 2 MiB (NCCL keeps larger ones, such
as prefill chunks) and records it inside the CUDA graphs. A 4 x 5632 BF16 all-reduce drops from 67 us to 20.5 us
and the drafter's logits all-gather from 497 us to 179 us.

The second flag fuses the sum with the model's 3-stream "wide residual" update and RMSNorm at each of the
92 wide-residual boundaries of a forward pass (one per attention or feed-forward sub-layer of the 52 layers), in one
CUDA kernel, which removes 92 launches per forward pass. The fork's own fused version uses
torch symmetric memory and only works on one node, which is why it is switched off
(`VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0`) in the launcher.

Startup runs a self-test of every collective and logs `ROCENANTE_READY`. Both RoCE devices of the cabled port are used.

## 2. MoE input preparation without the wait

`VLLM_ML5_MOE_FAST_PROCESS_INPUT=1`

The profile showed 6.3 ms per round in Humming's `process_input` kernel. That turned out to be a profiling
artifact: Humming launches it early with programmatic dependent launch (PDL), and the kernel waits on the GPU for
the previous GEMM, so the profiler charges the wait to it. Its real work is about 1 us. With that understood, the
change fuses the clamped squared-ReLU epilogue into the expert GEMM, turns PDL off for this kernel and uses a
single-CTA align. Results are bit-identical; MoE time during prefill drops 7-10%. The expert GEMMs themselves
already run at 97-99% of the GB10's measured memory bandwidth, so they were left alone.

## 3. BF16 router with FP32 output

`VLLM_MISTRAL5_SM121_ROUTER_BF16=1`

The fork runs each MoE router (512 experts) as an FP32 GEMM. Its weights are BF16 in the checkpoint and its input
is BF16, so every product is exact in FP32 either way. This change runs it as BF16 x BF16 with FP32 accumulation
and FP32 output (`ll_bf16` for 1-4 rows, cuBLAS above, the crossover measured on GB10), and does the same for the
GDP decay projection. Only the summation order changes; over 16,384 test tokens the chosen top-10 experts matched
the FP32 router on every token. Based on [PR #23](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/23).

## 4. Smarter drafting

`VLLM_MISTRAL5_DRAFT_LM_HEAD_QUANT=nvfp4`, `VLLM_MISTRAL5_DRAFT_VOCAB_SIZE=98304`, `VLLM_MISTRAL5_DRAFT_INPLACE_META=1`,
`VLLM_MISTRAL5_DRAFT_LOCAL_ARGMAX=1`, `VLLM_MISTRAL5_DYNAMIC_DRAFT_THRESHOLD`, `_MIN_K=2`, `_MODE=survival`, `MTP_K`

The model's built-in MTP drafter guesses the next few tokens and the full model checks all of them in one pass.
The full model verifies every guess with its own BF16 weights, so none of these changes can alter what the model
outputs; they only change how many guesses are right and how much the guessing costs.

- **Cheaper drafter head.** The drafter's head is stored in NVFP4 (Marlin W4A16) instead of BF16, and it scores
  only the 98,304 tokens that matter for English and Arabic (FR-Spec style): all 15,260 Arabic tokens of the
  Tekken v15 vocabulary are kept, and the list covers 99.4% of tokens in held-out text. The target model's head is
  untouched and still scores all 262,144 tokens. Head time per round fell 64%. (A 32K list missed 9% of tokens and
  was slower overall.) The quantized draft head builds on
  [PR #18](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/18).
- **Early exit.** The drafter now drafts up to `MTP_K` tokens but stops once its running confidence (the product of
  its top-1 probabilities) falls below the threshold, never before 2. Only for 1-2 requests at once; with more, the
  draft length stays fixed.
- **Sync-free early exit.** Deciding to stop on the CPU costs a GPU-to-CPU sync (`.item()`), which drains the
  scheduler's look-ahead: ~2.5-3 ms per round. `VLLM_MISTRAL5_SYNCFREE_EARLY_EXIT=1` makes the decision on the GPU
  instead: later draft steps sit inside CUDA graph conditional nodes, skipped draft slots are written as `-1`, and
  the fixed-width verify pass marks them as padding so the MoE layers skip them. A `-1` slot can never be accepted,
  and the model's recurrent state is rolled back to the accepted length exactly as for any rejected guess.
  Host gap per round fell from 2.89 ms to 0.36 ms.
- **Draft-path clean-ups.** The sparse-attention and indexer metadata for draft steps is updated in place inside
  the CUDA graph instead of being rebuilt eagerly; each rank finds its local best token and the ranks exchange
  16 bytes instead of all their logits (draft all-gather -70%).

## 5. Exact BF16 matrix-vector kernel for decode

`VLLM_MISTRAL5_SM121_BF16_DECODE=1`

With BF16 weights, reading those weights is most of the time per round. vLLM's built-in skinny-GEMM plans target
other hidden sizes and miss all of this model's 5632-wide shapes. This kernel handles every unquantized
non-expert linear, the target head and the router when 8 or fewer rows go through them (decode and verify):
one weight row per CTA, read once with 16-byte streaming loads, dot products against all rows in registers with
plain IEEE FP32 `fmaf` (no fast-math), a deterministic shared-memory reduction, no atomics and no workspace.
It reaches 250-266 GB/s, 92-97% of the GB10's memory bandwidth. Prefill keeps the existing GEMMs.

## 6. Exact glue kernels

`VLLM_MISTRAL5_GLUE_FUSION=1`

- **GDP decode**: the 22 small operations per gated-delta-product layer and token (SiLU, softplus, exp, L2 norm,
  the three Householder updates and the state copies for rollback) become one kernel computing in FP32. Output and
  state match the eager FP32 reference exactly (max error 0.0). Ideas from
  [PR #15](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/15) (fused Householder decode) and
  [PR #26](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/26) (narrow BV tiles on SM12x).
- **Indexer LayerNorm** (5632 wide): one 704-thread kernel, FP32; at most 1 BF16 ULP from ATen on rounding ties.
- **Draft top-1 and log-sum-exp**: 31 small operations per draft step become 2 kernels.

Kernel launches per round fell from 2,152 to 1,221; small elementwise kernels from 946 to 90.

## 7. Shared expert in parallel with the MoE sum

`VLLM_MISTRAL5_MOE_SHARED_OVERLAP=1`

During decode (16 tokens or fewer), each MoE layer's shared expert now runs on a side stream while the routed
experts' one-CTA RoCE all-reduce runs on the main stream. The all-reduce is enqueued first so the shared expert's
1,792 CTAs cannot starve it. Bit-exact: the same operations on the same data, only overlapped.

## 8. The sparse-attention indexer, split across the nodes (long context)

`VLLM_MISTRAL5_INDEXER_ROW_SPLIT=1`, `VLLM_MISTRAL5_INDEXER_KEY_SPLIT=1`

Each of the 12 sparse-attention layers (and the drafter's one) picks, for every token, the 2,048 earlier tokens it
attends to: an FP8 score for every earlier key, then a top-2,048 selection. The stock build runs this indexer in full
on every rank, and its cost grows with the context. In a profile of the stock build at ~150K tokens it was about
a third of prefill time (the scoring 19%, the top-k 12.5%); at ~256K it was about 15% of decode, because past ~180K
tokens one copy of the indexer keys no longer fits the GB10's 24 MB L2 cache.

- **Prefill (`ROW_SPLIT`):** each rank scores its share of the prompt's rows, and the ranks' top-2,048 index
  rows are gathered. Each row is scored exactly as before; only the rank that does it changes. Used when the
  context is at least 16,384 tokens; shorter prompts keep the replicated path.
- **Decode and verify (`KEY_SPLIT`):** each rank scores an interleaved share of the key pages (small enough to stay
  in L2) and takes its own top-2,048; the candidate lists (score and position) are gathered and merged into the
  global top-2,048 by score, all inside the CUDA graph. A CUDA-graph conditional node takes this path only when the
  longest request in the batch has at least 131,072 tokens; otherwise the replicated path runs.

Exact: every key gets the same score from the same kernel, and both paths keep the 2,048 highest, so the selected set
is the same. Only the order of the selected positions can differ, as it already does between stock runs (the stock
prefill top-k writes its results in a non-deterministic order), and an exact tie at the 2,048th place (rare with FP32
scores) may be broken the other way. Checked on one GB10 (`tests/test_indexer_row_split.py`,
`tests/test_indexer_key_split.py`: identical index sets against the replicated path, 1 to 2,048 rows and 0 to 500K
keys) and on the cluster, with the original-quality build: on a ~153K-token document, next-token agreement between the build with these switches and
without them was 97.95-97.98% at every depth, the same as the build without them against itself on a second run
(97.95%).

The checks above were made on four nodes. On eight, see section 11.

## 9. Kernels for the smaller slices of eight nodes

- `VLLM_MISTRAL5_SM121_BF16_TP8_TUNE=1`, `VLLM_MISTRAL5_HUMMING_PAD_N_128=1`: at eight nodes each rank holds half as
  many rows per matrix as at four, and the kernels of section 5 and the expert kernels are tiled for those shapes.
- `VLLM_MISTRAL5_SM121_BF16_LOSSLESS_PACK=auto`: BF16 weights are stored in memory with their exponent bits packed, so
  decode reads fewer bytes. The packing is lossless: every weight comes back bit for bit. For each matrix the server
  picks the format that saves most, or leaves it plain.
- `VLLM_MISTRAL5_FUSED_GATHER_DOWN_GATE=1`, `VLLM_MISTRAL5_FUSED_DOWN_GATE_GEMV=1`: the MoE down-projection and the
  router are split over the ranks and run in one launch; their results travel with the exchange that follows.
- `VLLM_MISTRAL5_UP_PROJ_SHARD=1`: each rank computes its share of the MoE up-projection, and one FP32 sum combines it
  with the shared expert.
- `VLLM_MISTRAL5_SM121_DECAY_BETA_GEMV=1`: the recurrent layers' decay projection uses the kernel of section 5.
- `VLLM_MISTRAL5_MOE_W2_ZERO_SKIP=1`: the experts' activation sets many values to exactly zero. The second expert
  matrix skips the columns that would be multiplied by zero.
- `VLLM_MISTRAL5_TARGET_GREEDY_LOCAL_ARGMAX=1`: at temperature 0 each rank finds its own best token, and the ranks
  exchange those instead of all logits.

## 10. A faster exchange, with work hidden behind it

- `VLLM_ROCENANTE_WIDE_TWO_SHOT=1`: with eight ranks, sending everything to everyone costs seven full copies. Now each
  rank sums its own eighth (reduce-scatter) and shares the result (all-gather), over both halves of the network port.
- `VLLM_ROCENANTE_WIDE_VALID_ROWS=1`: only rows that hold a real token are sent.
- `B12X_ROCE_ROTATE_PEERS=1`, `B12X_ROCE_PROXY_TUNE=1`, `B12X_ROCE_PROXY_RT=1`, `B12X_ROCE_HUGEPAGES=1`,
  `VLLM_ROCENANTE_FUSED_WIDE_RECV_CG=1`: ranks send in rotated order so they do not all send to the same node at once, and the
  thread that drives the network cards runs at real-time priority. This is why the container needs `SYS_NICE` and
  `--ulimit rtprio=99`.
- `VLLM_MISTRAL5_MIXER_AR_OVERLAP=1`, `VLLM_MISTRAL5_DECODE_SPLIT_AG_MIXER_OVERLAP=1`,
  `VLLM_MISTRAL5_MOE_UP_PROJ_OVERLAP=1`, `VLLM_MISTRAL5_DECODE_A2_EARLY_W1=1`: matrices that do not depend on an
  exchange run while it is under way. The largest step is the last one: the first expert matrix starts beside the end
  of the attention or recurrent layer.
- `VLLM_MISTRAL5_L2_PREFETCH=1`, `_MB=12`: while the exchange waits, the next weights are loaded into the GPU's cache.

**Counter fix.** The exchange tells old packets from new ones by a counter. In the first version it wrapped after about
seven days of serving, and old data could then pass as new. This version keeps all 32 bits, checks them on both halves of the port,
and stops the server on a failed check instead of returning a wrong answer.

## 11. Long chats

- `VLLM_MISTRAL5_INDEXER_SHORT_DECODE=1`: while the whole chat fits in the 2,048 positions the attention selects anyway,
  scoring them is skipped.
- `VLLM_MISTRAL5_INDEXER_KEY_SPLIT_DUAL_CG=1`, `_BLOCK_INTERLEAVE=1`, `_LOCAL_TOPK=1024`,
  `VLLM_MISTRAL5_INDEXER_WQB_ROW_SPLIT=1`: the split of section 8 for eight ranks. Each rank first offers its best
  1,024 candidates; if that could miss one, it sends the full list.
- `VLLM_MISTRAL5_FAIR_SCHEDULER=1`: a very long prompt is read in turns with the other users' work, so it no longer
  blocks them.

## 12. Reading the prompt

- `BATCHED=8192`: prompts are read 8,192 tokens per step instead of 2,048.
- `VLLM_MISTRAL5_PREFILL_MTP_KV_ONLY=1`: during the prompt, the drafter only fills its cache.
- `VLLM_MISTRAL5_PREFILL_SP_RESIDUAL=1`: the wide residual is split over the ranks by position.
- `VLLM_MISTRAL5_PREFILL_MOE_COMM_OVERLAP=1`, `NCCL_MAX_NCHANNELS=4`: exchanges run while experts compute.
- `VLLM_MISTRAL5_INDEXER_PREFILL_OPT=1`, `VLLM_MISTRAL5_SPARSE_MQA_COALESCED_K=1`: a cheaper index and attention pass.
- `VLLM_MISTRAL5_GDP_FLA_CHECKPOINTS=1`: the recurrent state is saved in mid-chunk, so a prompt's tail does not need an
  extra step.
- `VLLM_MISTRAL5_PREFILL_SHORT_OPT=1`, `VLLM_MISTRAL5_PREFILL_LONG_CTX_OPT=1`: tuning for short and very long prompts.

## 13. Better guesses

None of these can change what the model writes. A guess counts only if the full model picks the same token.

- `VLLM_MISTRAL5_DRAFT_ONLINE_MXFP8=1`: the drafter's own layers run in 8 bits. The full model stays as shipped.
- `VLLM_MISTRAL5_DRAFT_FIRST_STEP_LAST_ROW=1`: the first draft step computes only the row it needs.
- `VLLM_MISTRAL5_DYNAMIC_DRAFT_THRESHOLD=0.40`: drafting stops when the chain's confidence falls below 40%.
- **Second guess:** `VLLM_MISTRAL5_DRAFT_LEAF=1`, `_LEAF_GRAMMAR=1`. When drafting stops early, one slot of the check is
  free. It tests the drafter's second choice for the most doubtful token. If the first choice is wrong and the second
  is right, the round keeps one more token. `_LEAF_GRAMMAR` does the same under a grammar.
- **Copied drafts:** `VLLM_MISTRAL5_HYBRID_SUFFIX=1`, `_MIN_MATCH=12`, `_MIN_DRAFT=5`. When the last 12 or more tokens
  already appear earlier in the text, the next guesses are copied from there instead of drafted. Used for one request
  at a time.

## 14. Two tool-call fixes (always on)

- **Stale grammar masks** (`structured_output/backend_guidance.py`, `structured_output/__init__.py`): draft tokens are
  tried on a copy of the grammar matcher. Trying them on the live one could block the right token in llguidance before
  1.10 ([llguidance#389](https://github.com/guidance-ai/llguidance/issues/389)). Test:
  `tests/test_grammar_rollback_cpu.py`.
- **Untyped values** (`parser/engine/parser_engine.py`): numbers, true/false and null keep their type when a tool does
  not name one ([vllm#70330](https://github.com/vllm-project/vllm/issues/70330)). Test:
  `tests/test_untyped_args_cpu.py`.

## In the code, but not switched on

The overlay also holds switches that did not make the recommended profile, for example 8-bit weights for the full model
(`VLLM_MISTRAL5_ONLINE_MXFP8`, from the 4-node 8-bit recipe), Huffman packing, an own kernel for the first expert
matrix, and further overlaps. They were slower, not faster, or changed the output, so leave them off.
