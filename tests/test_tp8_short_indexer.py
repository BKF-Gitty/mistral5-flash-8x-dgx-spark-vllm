#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One GB10, no weights or process group. Run inside the overlaid vLLM image.

Replay the stock, short and scored-with-canonicalization indexers on the same
inputs. Feed synthetic projection outputs to the real fused Q quantization, K
cache writer, paged MQA, top-k and leaf kernels. Compare sets on short rows,
the exact scored output on long rows, and every byte of each persistent cache.
Run the real SparseMQAImpl with distinct 320-token KV blocks and 64-token
indexer pages. Check the addresses the FP8 kernel consumes and its BF16 output.
The large bound is important: persistent_topk dispatches on capture max_seq_len.
"""

import os
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm.config import CUDAGraphMode
from vllm.model_executor.layers import sparse_attn_indexer as sparse
from vllm.models.kimi_k3.common.dsa_cache import key_split_capture_mode
from vllm.models.mistral.mistral_large5.nvidia import indexer, short_indexer
from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa as mqa
from vllm.utils.deep_gemm import get_num_sms, get_paged_mqa_logits_metadata
from vllm.v1.attention.backends.mla.indexer import (
    DeepSeekV32IndexerDecodeMetadata,
    DeepseekV32IndexerMetadata,
)
from vllm.v1.worker.gpu import cudagraph_utils as cg
from vllm.v1.worker.gpu.spec_decode import draft_leaf
from vllm.v1.worker.workspace import init_workspace_manager

DEVICE = torch.device("cuda")
K, PAGE, HEADS, DIM = 2048, 64, 8, 128
KV_BLOCK, KV_STRIDE, Q_HEADS, D = 320, 384, 4, 256
MAX_HISTORY = 4096
NAME = "layer0.k_cache"
IDLE = (-1, -1)


def capture(fn):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph


class Attention:
    """Observe the actual indices and valid counts at the FP8 kernel boundary."""

    def __init__(self, rows, initial):
        self.storage = initial.clone()
        self.kv = self.storage[:, None, :KV_BLOCK, :]
        self.physical = torch.empty(rows, K, dtype=torch.int32, device=DEVICE)
        self.counts = torch.empty(rows, dtype=torch.int32, device=DEVICE)
        self.output = torch.empty(rows, Q_HEADS, D, dtype=torch.bfloat16, device=DEVICE)

    def kernel(self, q, kv, indices, scale, sink, counts, out, **kwargs):
        self.physical.copy_(indices[:, 0])
        self.counts.copy_(counts)
        return mqa.triton_sparse_mqa_fp8_fwd(
            q, kv, indices, scale, sink, counts, out, **kwargs
        )

    def forward(self, layer, qkv, metadata):
        query, key, value = qkv.split([Q_HEADS * D, D, D], dim=-1)
        query = query.view(-1, Q_HEADS, D)
        # Exercise both methods of the image backend, without loading model weights.
        impl = SimpleNamespace(
            scale=D**-0.5,
            is_fp8=True,
            fp8_kv_cache_scale_floor=0.0,
            kernel=self.kernel,
            dcp_world_size=1,
            _sort_decode_indices=False,
            _decode_splits_override=None,
        )
        mqa.SparseMQAImpl.do_kv_cache_update(
            impl, layer, key, value, self.kv, metadata.slot_mapping
        )
        mqa.SparseMQAImpl.forward(
            impl, layer, query, key, value, self.kv, metadata, self.output
        )

    def oracle(self, qkv, row, expected):
        """Independent dense attention on the intended dequantized KV rows."""
        if not expected:
            return torch.zeros_like(self.output[row], dtype=torch.float64)
        raw = self.storage.view(-1, mqa.FP8_ROW_BYTES)[expected]
        scales = raw[:, 2 * D :].contiguous().view(torch.float32).double()
        vals = raw[:, : 2 * D].contiguous().view(torch.float8_e4m3fn).float().double()
        k, v = (vals * scales.repeat_interleave(128, dim=1)).chunk(2, dim=1)
        q = qkv[row, : Q_HEADS * D].view(Q_HEADS, D).double()
        return torch.softmax(q @ k.T * (D**-0.5), dim=-1) @ v


def run(windows, width, bound, leaves=False):
    rows = windows * width
    lens = torch.ones(rows, 1, device=DEVICE, dtype=torch.int32)
    slots = torch.arange(rows, device=DEVICE, dtype=torch.int64)
    table = torch.zeros(rows, bound // PAGE, device=DEVICE, dtype=torch.int32)
    ctl = None
    if leaves:
        ctl = torch.tensor([[-1, -1, 0, 0]] * windows, device=DEVICE, dtype=torch.int32)

    def schedule():
        return get_paged_mqa_logits_metadata(lens, PAGE, get_num_sms())

    sched = schedule().clone()
    meta = DeepseekV32IndexerMetadata(
        seq_lens=lens.view(-1),
        max_seq_len=bound,
        slot_mapping=slots,
        num_decodes=rows,
        num_decode_tokens=rows,
        num_prefills=0,
        num_prefill_tokens=0,
        decode=DeepSeekV32IndexerDecodeMetadata(
            block_table=table,
            seq_lens=lens,
            decode_lens=torch.ones_like(lens[:, 0]),
            requires_padding=False,
            schedule_metadata=sched,
        ),
        prefill=None,
    )
    fc = SimpleNamespace(
        attn_metadata={NAME: meta},
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
        no_compile_layers={},
    )
    hidden = torch.randn(rows, DIM + HEADS, device=DEVICE, dtype=torch.bfloat16)
    query = torch.randn(rows, HEADS * DIM, device=DEVICE, dtype=torch.bfloat16)
    norm = SimpleNamespace(
        weight=torch.ones(DIM, device=DEVICE, dtype=torch.bfloat16),
        bias=torch.zeros(DIM, device=DEVICE, dtype=torch.bfloat16),
        eps=1e-5,
    )
    # Five contiguous kernel pages per 320-token manager block. Leave page 0
    # unused. The slots and page table both change between graph replays.
    blocks = (MAX_HISTORY + KV_BLOCK - 1) // KV_BLOCK
    pages = 1 + windows * blocks * 5
    initial = torch.zeros(pages, PAGE, DIM + 4, dtype=torch.uint8, device=DEVICE)
    with patch.object(indexer, "get_forward_context", return_value=fc):
        meta.slot_mapping = torch.arange(PAGE, pages * PAGE, device=DEVICE)
        indexer._ml5_indexer_k_norm_cache_write(
            torch.randn((pages - 1) * PAGE, DIM, device=DEVICE, dtype=torch.bfloat16),
            norm.weight,
            norm.bias,
            norm.eps,
            initial,
            NAME,
        )
        meta.slot_mapping = slots

    ref_cache, cache = initial.clone(), initial.clone()
    out = torch.empty(rows, K, dtype=torch.int32, device=DEVICE)
    ref = torch.empty_like(out)
    scored = torch.empty_like(out)
    calls = torch.zeros((), dtype=torch.int32, device=DEVICE)

    # BLHNC can have gaps between consecutive blocks. The stride in physical
    # rows is intentionally different from both the page and block sizes.
    kv_blocks = windows * blocks + 1
    seed = torch.zeros(
        kv_blocks, KV_STRIDE, mqa.FP8_ROW_BYTES, dtype=torch.uint8, device=DEVICE
    )
    prefix = torch.randn(
        2, (kv_blocks - 1) * KV_BLOCK, D, dtype=torch.bfloat16, device=DEVICE
    )
    mqa.write_fp8_rows(
        prefix[0],
        prefix[1],
        seed[:, :KV_BLOCK],
        torch.arange(KV_BLOCK, kv_blocks * KV_BLOCK, device=DEVICE),
    )
    ref_attn, test_attn = Attention(rows, seed), Attention(rows, seed)
    qkv = torch.randn(rows, (Q_HEADS + 2) * D, dtype=torch.bfloat16, device=DEVICE)
    req = torch.arange(windows, dtype=torch.int32, device=DEVICE).repeat_interleave(
        width
    )
    kv_table = torch.zeros(
        windows, (bound + KV_BLOCK - 1) // KV_BLOCK, device=DEVICE, dtype=torch.int32
    )
    kv_slots = torch.full_like(slots, -1)
    metadata = mqa.SparseMQAMetadata(
        num_actual_tokens=rows,
        block_table=kv_table,
        slot_mapping=kv_slots,
        token_to_req=req,
        num_fp8_tokens=rows,
    )

    def build(mode, store, result):
        layer = indexer.MistralLarge5Indexer.__new__(indexer.MistralLarge5Indexer)
        torch.nn.Module.__init__(layer)
        layer._short_decode = mode != "stock"
        layer.use_fused_fp8 = True
        layer.head_dim, layer.n_heads, layer.n_heads_padded = DIM, HEADS, 32
        layer.weights_scale = (DIM * HEADS) ** -0.5
        layer.q_amax_floor = layer.k_amax_floor = 1e-10
        layer.k_norm = norm
        layer.k_cache = SimpleNamespace(prefix=NAME, kv_cache=store)
        layer.topk_tokens, layer.topk_indices_buffer = K, result
        layer.wk_weights_proj = lambda x: (x, None)
        layer._wqb_hybrid_split = layer._use_fast_q_input_norm = False
        layer.q_input_norm = lambda x: x

        def wqb(x):
            assert mode != "short", "short graph still projects queries"
            return query, None

        def score(x, q, k, weights):
            assert mode != "short", "short graph still scores keys"
            answer = sparse.sparse_attn_indexer(
                x,
                NAME,
                store,
                q,
                None,
                k,
                weights,
                DIM,
                "ue8m0",
                K,
                DIM,
                bound,
                1024,
                result,
                skip_k_cache_insert=True,
                use_pcp=False,
                pcp_shard_decode_requests=False,
                dense_mha_metadata_layer_name="",
                skip_topk_buffer_clear=True,
            )
            if mode != "stock":
                scored.copy_(answer)
                calls.add_(1)
            return answer

        layer.wq_b = wqb
        layer.indexer_op = score
        with (
            patch.object(indexer, "get_forward_context", return_value=fc),
            patch.object(sparse, "get_forward_context", return_value=fc),
            patch.object(sparse, "target_leaf_ctl", return_value=ctl),
            patch.object(draft_leaf, "target_leaf_ctl", return_value=ctl),
            key_split_capture_mode("short" if mode == "short" else "replicated"),
        ):
            if mode == "short":
                assert not layer.can_compute_local_wqb_slice(hidden)
            attention = ref_attn if mode == "stock" else test_attn

            def forward():
                layer(hidden)
                attention.forward(layer, qkv, metadata)

            return capture(forward)

    stock = build("stock", ref_cache, ref)
    full = build("scored", cache, out)
    short = build("short", cache, out)
    cache.copy_(initial)
    ref_cache.copy_(initial)
    desc = cg.BatchExecutionDescriptor(CUDAGraphMode.FULL, rows, windows, width)
    runner = SimpleNamespace(
        graphs={desc: full},
        short_ctx_graphs={desc: short},
        long_ctx_graphs={},
    )
    nshort = nfull = 0
    checked = reordered = differences = 0
    worst = 0.0
    label = f"M={rows} width={width} bound={bound} leaf={leaves}"
    print(f"Checking {label}", flush=True)
    # Reuse exactly the same request-to-page mappings for the crossing steps.
    mapping = None
    for step, (last, ahead, flip) in enumerate(
        [
            (64, 0, False),
            (321, 0, True),
            (878 + width, 0, False),
            (2043, 5, False),
            (2044, 5, False),
            (2047, 0, False),
            (2048, 0, False),
            (2048 + width, 0, False),
            (2049, 0, True),
            (4096, 0, False),
            (321, 0, True),
            (2048, 0, True),
            # Short prompts, partly rejected windows and two page crossings.
            # Advance by 2 then 1, overwriting the previous unaccepted suffix.
            (19 + width, 0, True),
            (21 + width, 0, False),
            (22 + width, 0, False),
            (62 + width, 0, False),
            (318 + width, 0, False),
            (878 + width, 0, False),
            (880 + width, 0, False),
        ]
    ):
        if mapping is None or flip:
            permutation = torch.randperm(windows * blocks, device=DEVICE)
            mapping = 1 + permutation[:, None] * 5 + torch.arange(5, device=DEVICE)
            mapping = mapping.view(windows, -1)
            table[:, : blocks * 5].copy_(mapping.repeat_interleave(width, dim=0))
            # The attention and indexer caches have DIFFERENT slot numbers.
            kv_table[:, :blocks].copy_(1 + permutation.view(windows, blocks))
        ends = [last] + [min(320 + step, last)] * (windows - 1)
        if windows > 1 and step % 2 and step < 12 and step != 7:
            ends.reverse()
        controls = [IDLE] * windows
        if ctl is not None:
            if step not in (6, 7):
                controls[step % windows] = (5, step % 4)
            # Leaf physically past K, but still able to see its entire ancestry.
            if last == 2049:
                controls[ends.index(last)] = (5, 0)
            ctl.copy_(torch.tensor([[a, b, 0, 0] for a, b in controls], device=DEVICE))
        ns = [end - width + j + 1 for end in ends for j in range(width)]
        if step == 1 and windows > 1:
            ns[-width:] = [0] * width
            ends[-1] = 0
            if ctl is not None:
                ctl[-1, :2].fill_(-1)
                controls[-1] = IDLE
        lens[:, 0].copy_(torch.tensor(ns, device=DEVICE))
        pos = (lens[:, 0].long() - 1).clamp(min=0)
        physical = table[torch.arange(rows, device=DEVICE), pos // PAGE]
        slots.copy_(
            torch.where(lens[:, 0] > 0, physical.long() * PAGE + pos % PAGE, -1)
        )
        block_ids = kv_table[req.long(), pos // KV_BLOCK]
        kv_slots.copy_(
            torch.where(
                lens[:, 0] > 0, block_ids.long() * KV_BLOCK + pos % KV_BLOCK, -1
            )
        )
        qkv.normal_()
        sched.copy_(schedule())
        hidden.normal_()
        query.normal_()
        before = cache.clone()
        out.fill_(-7)
        ref.fill_(-8)
        calls.zero_()
        for attn in (ref_attn, test_attn):
            attn.output.fill_(float("nan"))
            attn.counts.fill_(-1)
            attn.physical.fill_(-2)
        stock.replay()
        with patch.object(cg, "get_offloader"):
            cg.CudaGraphManager.run_fullgraph(
                runner,
                desc,
                seq_lens_cpu_upper_bound=torch.tensor(ends, device="cpu"),
                lookahead=ahead,
            )
        use_short = max(ends) + ahead <= K
        assert calls.item() == int(not use_short), (ends, ahead)
        nshort += int(use_short)
        nfull += int(not use_short)
        assert torch.equal(cache, ref_cache) and not torch.equal(before, cache), ends
        assert torch.equal(cache[0], initial[0]), "wrote the sentinel page"
        assert torch.equal(ref_attn.storage, test_attn.storage), (ends, "attention KV")
        assert torch.equal(test_attn.storage[0], seed[0]), "wrote KV sentinel"
        kv_blocks_cpu = kv_table[:, :blocks].tolist()
        for row, n in enumerate(ns):
            leaf, parent = controls[row // width]
            if row % width == leaf:
                visible = list(range(n - leaf + parent)) + [n - 1]
            else:
                visible = list(range(n))
            if len(visible) <= K:
                want = visible + [-1] * (K - len(visible))
                assert out[row].tolist() == want, (ends, row, "order or padding")
                stock_list = ref[row].tolist()
                assert sorted(stock_list) == sorted(want), (
                    label,
                    ends,
                    row,
                    "stock set",
                    sorted(set(want) - set(stock_list))[:8],
                    sorted(set(stock_list) - set(want))[:8],
                )
                checked += 1
                reordered += int(stock_list != want)
                # Validate the prefix actually consumed, including the current
                # key. Equal sets with a hole before count would fail here.
                block_map = kv_blocks_cpu[row // width]
                expected = [
                    block_map[j // KV_BLOCK] * KV_STRIDE + j % KV_BLOCK for j in visible
                ]
                for which, attn in (("stock", ref_attn), ("test", test_attn)):
                    count = int(attn.counts[row])
                    actual = attn.physical[row, :count].tolist()
                    assert count == len(visible) and sorted(actual) == sorted(
                        expected
                    ), (
                        label,
                        ends,
                        row,
                        which,
                        "KV addresses",
                        count,
                        len(expected),
                        sorted(set(expected) - set(actual))[:8],
                        sorted(set(actual) - set(expected))[:8],
                    )
                a, b = ref_attn.output[row], test_attn.output[row]
                assert torch.isfinite(a).all() and torch.isfinite(b).all(), (
                    label,
                    step,
                    row,
                )
                unequal = (a.view(torch.int16) != b.view(torch.int16)).sum().item()
                if unequal:
                    delta = (a.float() - b.float()).abs().max().item()
                    if delta > worst or differences == 0:
                        gold = test_attn.oracle(qkv, row, expected)
                        print(
                            f"  step={step} row={row} n={n} reordered={stock_list != want} "
                            f"BF16 differences={unequal} max_abs={delta:.6g} "
                            f"dense FP64 RMSE stock={(a - gold).square().mean().sqrt().item():.6g} "
                            f"test={(b - gold).square().mean().sqrt().item():.6g} "
                            f"stock[:12]={stock_list[:12]}",
                            flush=True,
                        )
                    differences += unequal
                    worst = max(worst, delta)
            else:
                # Tied scores at the cutoff can vary across stock launches.
                # Compare against the same invocation before post-processing.
                assert not use_short and torch.equal(out[row], scored[row]), (ends, row)
    print(
        f"{'DIFF' if differences else 'PASS'} {label}: {nshort} short, {nfull} scored, "
        f"{checked} rows with identical cache bytes, sets, counts and physical keys, "
        f"{reordered} reordered, {differences} unequal BF16 output elements, max_abs={worst:.6g}",
        flush=True,
    )
    return differences


if __name__ == "__main__":
    os.environ[short_indexer.ENV_SHORT_INDEXER] = "1"
    assert short_indexer.enabled()
    torch.manual_seed(20261228)
    init_workspace_manager(DEVICE)
    with torch.inference_mode():
        diffs = 0
        for limit in (524288, 16384):
            for batch in (1, 2, 4):
                diffs += run(batch, 6, limit)
        for batch in (1, 2, 4):
            diffs += run(batch, 1, 524288)
            diffs += run(batch, 6, 524288, leaves=True)
        assert diffs == 0, f"{diffs} BF16 attention output elements changed"
