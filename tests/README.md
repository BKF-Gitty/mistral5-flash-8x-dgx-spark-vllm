# Single-GB10 kernel and integration tests

Self-contained harnesses verifying every kernel and optimization in this recipe on **one NVIDIA DGX Spark (GB10, `sm_121`)** inside `nemochonk-vllm:v0.35.0-16916ca`. **No model weights required.**

## Test Suite

| Script | Features Covered | Expected Result |
|---|---|---|
| `test_short_indexer_cpu.py` | CPU simulation of the causal selection kernel, draft leaves, padding, mixed rows and MTP lookahead with `VLLM_MISTRAL5_INDEXER_SHORT_DECODE` (default off) | Chronological indices up to and including 2,048 visible keys. Longer rows retain the scored order. |
| `test_tp8_short_indexer.py` | One GB10, no weights. Replay the stock and short indexers through the FP8 SparseMQA output with synthetic projections and real paged kernels. Exercise both 524,288 and 16,384 capture bounds, changing 64-token indexer pages, 320-token KV blocks, rolled-back windows, lengths and leaf parents. | Identical short-row sets, physical KV addresses, valid counts, cache bytes and bitwise BF16 outputs at M=6,12,24 and draft M=1,2,4. Prints order differences and compares differing outputs against dense FP64 attention. |
| `test_tp8_short_indexer_dsa.py` | Eight ranks using the split AG test launcher. Keep both `test_tp8_short_indexer.py` and `test_tp8_decode_split_ag_mixer_overlap.py` alongside it. Replays a DSA decoder layer with synthetic weights and pages, real Humming, both wide residuals and an intervening draft input and communication test. | Stock, scored and short shared-pool captures at M=6,12,24. Check bytes, split ownership, device epoch, both slot descriptors and MTP handoff on all ranks. |
| `test_mxfp8_and_router.py` | PR #19 `B12xMxfp8LinearKernel` priority, `VLLM_MISTRAL5_ONLINE_MXFP8=1` (vision exclusion, target `lm_head` BF16), `VLLM_MISTRAL5_SM121_MXFP8_DECODE=1` (`M<=8` CUDA graph + `M>8` b12x prefill + `torch.compile(fullgraph=True)` single graph), `VLLM_MISTRAL5_SM121_ROUTER_BF16=1`, `VLLM_MISTRAL5_DRAFT_LM_HEAD_QUANT=nvfp4` (full + FR-Spec 96K, `fp8` rejected), default-OFF | `ALL 8-BIT MXFP8 + ROUTER + NVFP4 DRAFT HEAD TESTS PASSED!` (`cos > 0.999` MXFP8, `unique_graphs=1`, router `max_abs_diff < 5e-4`) |
| `test_roce_wide_residual.py` | `VLLM_ROCENANTE_ALLREDUCE` / `VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL` default-OFF & limits, `nvcc` compilation of `_roce_wide_residual.cu`, BF16 + MXFP8 flag support, simulated-peer GPU execution for BF16/FP32 streams + MXFP8 quant & swizzled E8M0 scale padding zero-fill | `ALL 8-BIT ROCE FUSED WIDE-RESIDUAL TESTS PASSED!` (`ns_err < 2e-2`, MXFP8 `cos > 0.999`, scale padding zeroed) |
| `test_moe_fast_process_input.py` | `VLLM_ML5_MOE_FAST_PROCESS_INPUT=1`: fused `CLAMPED_RELU2_NO_MUL` Humming epilogue bit-exactness (`0 bit diffs`), single-CTA `ml5_fast_moe_align_block_size_512`, CUPTI `0` `process_input_kernel` launches, CUDA graph replay, `torch.compile(fullgraph=True)` | `ALL FAST MOE PROCESS_INPUT TESTS PASSED!` |
| `test_spec_decode_and_frspec.py` | Multi-`q` CUDA graph schedule, 20-step variable-width GDP conv1d+SSM rollback, TP4 16B-quad local argmax + `p_max` + FR-Spec `98304` table (and 32K/64K absence), in-place `SparseMQA` + `KimiK3Indexer` draft metadata across 64-token page boundaries | `ALL SPEC-DECODE + FR-SPEC TESTS PASSED!` |
| `test_syncfree_early_exit.py` | `VLLM_MISTRAL5_SYNCFREE_EARLY_EXIT=1`: nested CUDA graph conditional `IF`-node draft early exit (`min_k=0,1,2`, `survival`/`step`), trailing `-1` masking, Option 1B GPU `is_padding` MoE-skip mask (`k_max=4,5`) | `ALL SYNC-FREE EARLY EXIT TESTS PASSED!` |
| `test_sm121_glue_fusion.py` | `VLLM_MISTRAL5_GLUE_FUSION=1`: fused GDP Householder decode + 12-step fixed-width CUDA-graph rollback, 704-thread LayerNorm `H=5632`, fused draft local max+LSE quad + post-AG reduce | `ALL SM121 GLUE FUSION TESTS PASSED!` |
| `test_sm121_bf16_gemv.py` | `VLLM_MISTRAL5_SM121_BF16_DECODE=1`: exact IEEE-FP32-acc BF16 GEMV across all 14 ML5 shapes × `M=1..8`, `UnquantizedLinearMethod.apply` (M=16 fallback, bias fallback, CUDA graph); pass `--bench` for cold-L2 timings | `ALL SM121 EXACT BF16 GEMV TESTS PASSED!` (`FP32 < 2e-5`, `BF16 <= 1 ULP`) |
| `test_indexer_row_split.py` | `VLLM_MISTRAL5_INDEXER_ROW_SPLIT=1`: default-OFF check, multi-chunk coalescing, simulated TP4 prefill query-row split + dim-0 all-gather across `N=1..2048` (unaligned padding, mixed decode+prefill, multi-request, 150K multi-chunk, `min_rows`/`min_seqlen=16384` fallbacks) | `ALL INDEXER ROW-SPLIT (H1) TESTS PASSED!` (`0` sorted diffs vs replicated) |
| `test_indexer_key_split.py` | `VLLM_MISTRAL5_INDEXER_KEY_SPLIT=1`: default-OFF check, Triton page-interleaved decode key-split metadata kernel (`page=64`), simulated TP4 decode key-split + `pack_dcp_topk_candidates_cutedsl` + `stable_topk_from_gathered_candidates_cutedsl` merge across `B=1,5,16` × `L=0..500K`, standalone and nested sync-free CUDA graph `IF`-node capture/replay | `ALL INDEXER KEY-SPLIT (H2) TESTS PASSED!` (`0` non-tie diffs, short/long branch switching) |
| `test_up_proj_shard_and_mixer_overlap_cpu.py` | **No-GPU / no-PyTorch** unit & accuracy suite for `VLLM_MISTRAL5_UP_PROJ_SHARD=1` and `VLLM_MISTRAL5_MIXER_AR_OVERLAP=1`: default-OFF env parsing, `DEFAULT_FUSED_WIDE_MAX_TOKENS=32`, `_up_proj_shard_max_tokens=16`, `validate_up_proj_shard_config` (TP1/2/4/8 valid + invalid shape rejection), `RoceWideResidual.supports_flags_fp32` bitmasks, exact IEEE-754 RNE BF16/FP32 accuracy regression (Today vs naive BF16 vs FP32-combined across TP4/TP8 + 36-layer drift + MXFP8 block-32 sharding bit-exactness), and `_MixerArOverlap` RoCE-first ordering + side-stream reuse + bit-identicality | `ALL CPU UP_PROJ_SHARD + MIXER_AR_OVERLAP TESTS PASSED!` (`pytest`: 7 passed) |
| `test_tp8_up_proj_shard_and_mixer_overlap.py` | **In-image 8-Spark (TP8 / TP4) & `--simulate-1gpu`** comparison suite: `_roce_wide_residual.cu` FP32 entrypoint (`world=4,8`, `rails=1,2`, `M=1..32`, BF16/FP32 streams, MXFP8 reads + scale padding), `VLLM_MISTRAL5_UP_PROJ_SHARD=1` flag-OFF vs flag-ON (full `ReplicatedLinear` kept + small contiguous shard buffer via `_MoEShardFinalizer`, startup kernel probe rejection, FULL CUDA graph `M<=8`, exact `0`-bit-diff Today fallback on `M=20,24,32,128` BF16 / `M>8` MXFP8, `MOE_SHARED_OVERLAP=1`, MTP layer), and `VLLM_MISTRAL5_MIXER_AR_OVERLAP=1` bit-identicality (`0` bit diffs across `M<=32` + prefill, eager, FULL CUDA graph, `torch.compile(fullgraph=True)`, and combined flags) | `ALL IN-IMAGE TP8 UP_PROJ_SHARD + MIXER_AR_OVERLAP TESTS PASSED!` |
| `test_fused_gather_down_gate_cpu.py` | **No-GPU / no-PyTorch** unit suite for `VLLM_MISTRAL5_FUSED_GATHER_DOWN_GATE=1`: default-OFF env parsing, `_fused_gather_max_tokens=32`, `validate_fused_gather_down_gate_config` (TP1/2/4/8 valid + invalid rejection), `RoceWideResidual.supports_flags_gather` & `gather_packet_bytes_per_token` (16B alignment, `M<=32` slot sizing), bit-exact section-contiguous staging + 704-thread scatter emulation (`world=2,4,8`, `M=1..32`, `gdim=1,4,8`), packed BF16 fallback all-gather bit round-trip, zero-copy view invariants, and MXFP8 row-sharding bit-exactness | `ALL CPU FUSED_GATHER_DOWN_GATE TESTS PASSED!` (`pytest`: 5 passed) |
| `test_tp8_fused_gather_down_gate.py` | **In-image `--simulate-1gpu` & 8-Spark (TP8 / TP4)** comparison suite for `VLLM_MISTRAL5_FUSED_GATHER_DOWN_GATE=1`: `_roce_wide_residual.cu` gather kernel (`world=2,4,8`, `rails=1,2`, `M=1..32`, BF16/FP32/MXFP8, floor+ceil `grid_x`, CUDA graph), zero-copy row-slice view storage check (`0 B` extra weight RAM), flag-ON vs flag-OFF bit-identicality (`0` bit diffs @ `M<=8` eager & FULL CUDA graph for BF16 `XE` and online MXFP8 `X8` incl. real `sigmoid_bias_routing` top-k), 4-user `M=24,32` fused gather on BF16, exact `0`-bit-diff / `0`-all-gather Today replicated fallback on prefill `M=64,128` & `fuse_wide_ar=False`, MTP layer (`M<=8` packed + `M>8` replicated), `torch.compile(fullgraph=True)`, and combined `UP_PROJ_SHARD=1 + MOE_SHARED_OVERLAP=1` | `ALL IN-IMAGE TP8 FUSED_GATHER_DOWN_GATE TESTS PASSED!` |
| `test_draft_stats_cpu.py` | **No-GPU / no-PyTorch** suite for `VLLM_MISTRAL5_DRAFT_STATS=<file>`: default-OFF parsing, every hook behind `is not None`, log writer (early exit, scheduler trim, bonus token, rounds with a draft leaf), `bench/draftreport.py` (draft-leaf section on logs of a sound server and of servers that never verify leaves or miscount hits, early-exit rule vs engine cases, leaf gain, calibration fit, cost-aware rule, synthetic log end to end) and `bench/draftbench.py` against a stub server | `ALL CPU DRAFT-STATS TESTS PASSED!` |
| `test_draft_stats.py` | Top-3 pass over 8 simulated TP shards (full and 98304 FR-Spec vocabulary) vs the unsharded softmax, recorder inside a CUDA graph `IF` node, `sample_draft` tokens and confidences identical with the recorder on and off | `ALL DRAFT-STATS TESTS PASSED!` |
| `test_draft_leaf_cpu.py` | **No-GPU / no-PyTorch** suite for `VLLM_MISTRAL5_DRAFT_LEAF=1` and `VLLM_MISTRAL5_DRAFT_CALIBRATION=1`: the real Triton and CUDA sources run on the CPU (`cpu_shim/`, needs clang++ or g++). Default-OFF and startup checks, leaf choice (empty row, or in place of a full chain's last token), verify rule incl. the wrong-parent trap, GDP convolution + recurrence, indexer rows for whole contexts and for contexts split over ranks (key split), the move after a hit (also over all 64 target layers in the real 37 GB pool layout, up to the last block, with the start check of the row slots) and the round after it, one reason per cause for a dropped leaf, the per-round leaf log, text under a grammar with `VLLM_MISTRAL5_DRAFT_LEAF_GRAMMAR=1` (scheduler masks for the leaf row, toy grammars, 1-4 requests), the fault finder `VLLM_MISTRAL5_STAGE_CHECK=1` (stage names, range check of the move), with other requests in the same batch, each bit for bit against a plain chain that contained the leaf's token. Set `VLLM_IMAGE_SRC` to a copy of the image's `vllm` folder for the convolution cases `VLLM_MISTRAL5_DRAFT_LEAF_FUSED=1`: the convolution of the leaf row inside the update kernel and the second choice inside the draft kernels give the bits of the separate kernels. | `ALL CPU DRAFT-LEAF TESTS PASSED!` |
| `test_draft_leaf.py` | The same two flags with the compiled kernels inside CUDA graphs, at the model's GDP size: draft tokens and confidences unchanged over 8 simulated TP shards, leaf choice for 1-4 requests and calibration behind an `IF` node, verify vs the stock rule, GDP round + move + next round for two requests (`bv` 1, 2, 4, 8, both convolution layouts), cache rows, indexer top-k (`auto`) for whole contexts and with the key split over 8 simulated ranks (full and reduced exchange), which rounds may carry leaves, the leaf code for the scheduler, `DraftLeaf` bookkeeping. The indexer cases print how often rows are equal, in another order, differ in tied scores or really differ, next to the stock kernel run twice. Does not cover the attention kernel or a real multi-Spark round `VLLM_MISTRAL5_DRAFT_LEAF_FUSED=1` against the separate kernels: 0 differing bits for the convolution (every leaf row and parent, no leaf, 1-4 windows) and the second choice (1-4 rows, BF16 and FP32, every stop step) and the indexer rows after the top-k; prints the time per layer and per draft step for both. | `ALL DRAFT-LEAF TESTS PASSED!` |

## How to Run (One GB10)

From a host with `nemochonk-vllm:v0.35.0-16916ca` and this checkout at `$REPO`:

```bash
docker run --rm --gpus all --entrypoint bash \
  -v "$REPO/overlay:/overlay:ro" \
  -v "$REPO/tests:/tests:ro" \
  nemochonk-vllm:v0.35.0-16916ca -lc '
    cp -r /overlay/. /usr/local/lib/python3.14/dist-packages/
    for t in /tests/test_*.py; do
      echo "=== Running $t ==="
      python3 "$t" || exit 1
    done
  '
```

## TP8 decode L2 prefetch

With the overlay and tests from the same commit in `$REPO`, run on one idle GB10.
No checkpoint or RoCE setup is needed for this first run.

```bash
docker run --rm --gpus all --entrypoint bash \
  -v "$REPO/overlay:/overlay:ro" -v "$REPO/tests:/tests:ro" \
  nemochonk-vllm:v0.35.0-16916ca -ec '
    cp -r /overlay/. /usr/local/lib/python3.14/dist-packages/
    python3 -u /tests/test_sm121_l2_prefetch.py --m 6 --wait-us 40 --samples 51
    python3 -u /tests/test_sm121_l2_prefetch.py --m 5 --wait-us 60 --samples 51
    python3 -u /tests/test_sm121_l2_prefetch_graph.py
  '
```

The sweep prints hardware L2 size, standalone prefetch and GEMV times, and
the two-stream graph with an actual CPU acknowledgement. `dPoll` is the change
in time to finish polling and copy a warm residual-sized buffer. Positive means
slower. `net_us` includes the join and GEMV. Positive means faster. `VERDICT`
weights median paired savings by 39 GDP EXP4, 12 DSA EXP4 and 4 dense EXP3
projections under auto packing and A1. X=0 competes with every other size.
The proxy omits RDMA traffic, peer skew, intervening shortcut projections and
the second exchange phase. Confirm a win with live off/on measurements.

For bitwise validation with real two-shot exchange, run the following on all
eight ranks concurrently inside the usual TP8 test containers, with the same
overlay and tests mounted. The test derives rank from the fabric interface.

```bash
VLLM_ROCENANTE_ALLREDUCE=1 VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL=1 \
VLLM_ROCENANTE_WIDE_TWO_SHOT=1 B12X_ROCE_ROTATE_PEERS=1 B12X_ROCE_PROXY_TUNE=1 \
python3 -u /tests/test_sm121_l2_prefetch_graph.py --tp8
```

Both graph tests toggle the flag and compare residuals, normalized rows and
GEMV results bitwise over four replays with changing inputs. M=9 must issue
zero hints. To try the branch on the server, append
`VLLM_MISTRAL5_L2_PREFETCH=1` to the existing decode flags before capture.
The default budget is 6 decimal MB per exchange. Set
`VLLM_MISTRAL5_L2_PREFETCH_MB` to a positive integer to tune it. The server
caps it at half the reported L2, so use the sweep's `within_half_L2` result.
If that result is zero, leave the flag off. Cache hints cannot reserve lines.
