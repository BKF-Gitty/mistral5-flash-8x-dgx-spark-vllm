#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the real short-indexer kernel on bounded CPU storage. No CUDA or torch."""

import ast
import random
import sys
from types import SimpleNamespace
from unittest.mock import patch

from test_draft_leaf_cpu import GPU, NVIDIA, _import, environment, ints

short = _import(NVIDIA / "short_indexer.py")
K = 2048


def bounds(*lengths, device="cpu"):
    return SimpleNamespace(
        device=SimpleNamespace(type=device),
        numel=lambda: len(lengths),
        max=lambda: SimpleNamespace(item=lambda: max(lengths)),
    )


def test_gate():
    for value in (None, "", "0", "false", "off"):
        with environment(VLLM_MISTRAL5_INDEXER_SHORT_DECODE=value):
            assert not short.enabled()
    with environment(VLLM_MISTRAL5_INDEXER_SHORT_DECODE="1"):
        assert short.enabled()
    assert not short.can_replay(None)
    assert not short.can_replay(bounds())
    assert not short.can_replay(bounds(42, device="cuda"))
    assert not short.can_replay(bounds(0))
    assert not short.can_replay(bounds(2049), -1)
    for n in (1, 63, 64, 319, 320, 878, 2043, 2044, 2047, 2048, 2049, 524288):
        for lookahead in (0, 1, 5):
            for batch in ((n,), (1, n, 0), (n, 1, 0), (n, 2049)):
                assert short.can_replay(bounds(*batch), lookahead) == (
                    max(batch) + lookahead <= K
                )
    lens = bounds(10, 73)
    decode = SimpleNamespace(
        requires_padding=False, global_seq_lens=None, indices=None, seq_lens=lens
    )
    metadata = SimpleNamespace(num_decode_tokens=2, decode=decode)
    assert short.row_lengths(metadata, 2) is lens
    assert short.row_lengths(None, 2) is None
    assert short.row_lengths(metadata, 1) is None
    for attr, value in (
        ("requires_padding", True),
        ("global_seq_lens", lens),
        ("indices", [0]),
        ("seq_lens", bounds(1)),
    ):
        old = getattr(decode, attr)
        setattr(decode, attr, value)
        assert short.row_lengths(metadata, 2) is None
        setattr(decode, attr, old)


def test_graph_replay():
    """Execute the production manager's dispatch with three recording graphs."""
    code = (GPU / "cudagraph_utils.py").read_text()
    method = next(
        fn
        for cls in ast.parse(code).body
        if isinstance(cls, ast.ClassDef) and cls.name == "CudaGraphManager"
        for fn in cls.body
        if isinstance(fn, ast.FunctionDef) and fn.name == "run_fullgraph"
    )
    log = []
    ns = dict(
        CUDAGraphMode=SimpleNamespace(FULL=1),
        get_offloader=lambda: SimpleNamespace(
            sync_prev_onload=lambda: log.append("sync")
        ),
    )
    exec("from __future__ import annotations\n" + ast.unparse(method), ns)
    desc = type("Desc", (), {"cg_mode": 1})()

    def graphs(tag):
        return {desc: SimpleNamespace(replay=lambda: log.append(tag))}

    manager = SimpleNamespace(
        graphs=graphs("stock"),
        short_ctx_graphs=graphs("short"),
        long_ctx_graphs=graphs("split"),
    )
    stubs = {
        "vllm.models.mistral.mistral_large5.nvidia": SimpleNamespace(
            short_indexer=short
        ),
        "vllm.models.kimi_k3.common.dsa_cache": SimpleNamespace(
            is_key_split_active_long_ctx=lambda: active
        ),
    }
    with patch.dict(sys.modules, stubs):
        for active, lens, lookahead, expected in [
            (False, None, 0, "stock"),
            (False, bounds(2048, 1), 0, "short"),
            (False, bounds(1, 2049), 0, "stock"),
            (False, bounds(2044, 1), 5, "stock"),
            (False, bounds(2043, 1), 5, "short"),
            (True, bounds(300000, 10), 0, "split"),
            (False, bounds(1, 2048, 0), 0, "short"),
            (False, bounds(2049, 1), 0, "stock"),
        ]:
            log.clear()
            ns["run_fullgraph"](
                manager, desc, seq_lens_cpu_upper_bound=lens, lookahead=lookahead
            )
            assert log == ["sync", expected]
        manager.short_ctx_graphs.clear()
        log.clear()
        ns["run_fullgraph"](manager, desc, seq_lens_cpu_upper_bound=bounds(1))
        assert log == ["sync", "stock"]


def test_piecewise_prefill():
    """Trace the indexer around the eager graph break, replay a different layout."""
    code = (NVIDIA / "indexer.py").read_text()
    method = next(
        fn
        for cls in ast.parse(code).body
        if isinstance(cls, ast.ClassDef) and cls.name == "MistralLarge5Indexer"
        for fn in cls.body
        if isinstance(fn, ast.FunctionDef) and fn.name == "forward"
    )
    # A 16-token PIECEWISE capture can have eight dummy decodes of width 2.
    # The live scorer sees one 14-token prefill. Only the scorer is a break.
    ns = SimpleNamespace
    modes = ns(PIECEWISE=1, FULL=2)
    dummy = [1, 2] * 8
    lengths = bounds(*dummy)
    decode = ns(
        seq_lens=lengths, requires_padding=False, indices=None, global_seq_lens=None
    )
    fc = ns(
        cudagraph_runtime_mode=modes.PIECEWISE,
        attn_metadata={"idx": ns(num_decode_tokens=16, decode=decode)},
    )
    ops = ns(
        mistral_large5_indexer_q_quant_scale=lambda *args: (None, None),
        mistral_large5_indexer_k_norm_cache_write=lambda *args: None,
    )
    scope = dict(
        get_forward_context=lambda: fc,
        get_key_split_capture_mode=lambda: None,
        short_indexer=short,
        torch=ns(ops=ns(vllm=ops)),
        CUDAGraphMode=modes,
        _encode_layer_name=str,
    )
    exec("from __future__ import annotations\n" + ast.unparse(method), scope)
    out = ints(*([-1] * (16 * K)))
    recorded = []

    def fill(lens):
        assert lens is lengths
        recorded.append(dummy)

    layer = ns(
        _short_decode=True,
        k_cache=ns(prefix="idx", kv_cache=None),
        n_heads=32,
        n_heads_padded=32,
        head_dim=128,
        use_fused_fp8=True,
        wk_weights_proj=lambda x: (ns(split=lambda *a, **kw: (None, None)), None),
        k_norm=ns(weight=1, bias=0, eps=1e-5),
        weights_scale=1,
        q_amax_floor=0,
        k_amax_floor=0,
        topk_indices_buffer=out,
        indexer_op=lambda *args: out,
        _fill_short_rows=fill,
    )
    x = ns(shape=(16, 5632))
    q = ns(view=lambda *a: None)
    scope["forward"](layer, x, precomputed_q=q)
    # At the break the real prompt's last row has all 14 keys.
    offset = 13 * K
    out.data[offset : offset + 14] = range(14)
    for lens in recorded:
        short._causal_indices_kernel[(16, 4)](
            ints(*lens), out, K, None, WINDOW=0, K=K, BLOCK=512
        )
    actual = out.data[offset : offset + 14]
    assert actual == list(range(14)), actual
    assert not recorded
    # The scored FULL graph still canonicalizes short rows of mixed batches.
    fc.cudagraph_runtime_mode = modes.FULL
    scope["forward"](layer, x, precomputed_q=q)
    assert recorded == [dummy]


def run(lens, windows=()):
    stride = K + 3
    out = ints(*([-7] * (len(lens) * stride)))
    ctl = ints(*(x for pair in windows for x in (*pair, 0, 0))) if windows else None
    short._causal_indices_kernel[(len(lens), K // 512)](
        ints(*lens), out, stride, ctl, WINDOW=6 if windows else 0, K=K, BLOCK=512
    )
    for row, n in enumerate(lens):
        items = list(range(min(n, K + 6)))
        if windows:
            leaf, parent = windows[row // 6]
            if row % 6 == leaf and n:
                items = list(range(n - 1 - leaf + parent + 1)) + [n - 1]
        expected = items + [-1] * (K - len(items)) if len(items) <= K else [-7] * K
        assert out.data[row * stride : (row + 1) * stride] == expected + [-7] * 3


def test_indices():
    run([0, 1, 63, 64, 65, 319, 320, 321, 878, 2047, 2048, 2049, 524288])
    for leaf in range(2, 6):
        for parent in range(leaf - 1):
            windows = [(leaf, parent), (-1, -1), (4, 0), (-1, -1)]
            for prefixes in [(878, 2046, 318, 0), (2046, 2050, 62, 0)]:
                lens = [p + j + 1 if p else 0 for p in prefixes for j in range(6)]
                run(lens, windows)


def test_long_leaf_rows():
    """VLLM_MISTRAL5_DRAFT_LEAF_FUSED=1: this kernel finishes what the scorer selected
    exactly as `leaf_topk_output` does before it, and touches no other row."""
    from test_draft_leaf_cpu import leaf

    rng, stride, moved = random.Random(3), K + 3, 0
    for leaf_row in range(2, 6):
        for parent in range(leaf_row - 1):
            for prefix in (100, 2043, 2045, 2047, 9000):
                lens = [p + j + 1 for p in (prefix, 5000) for j in range(6)]
                ctl = ints(leaf_row, parent, 0, 0, -1, -1, 0, 0)
                selected = []
                for row, n in enumerate(lens):
                    history = n - leaf_row + parent if row == leaf_row else n - 1
                    # The scorer's rows: any order; its own key at `history`, or not taken.
                    ids = rng.sample(range(history), min(K - 1, history)) + [history] * rng.randint(0, 1)
                    rng.shuffle(ids)
                    selected += ids + [-1] * (K - len(ids)) + [-7] * 3
                old, new = ints(*selected), ints(*selected)
                lengths, grid = ints(*lens), (len(lens), K // 512)
                size = dict(WINDOW=6, K=K, BLOCK=512)
                leaf._leaf_topk_output_kernel[(K // 512, 2)](ctl, lengths, old, stride, K, WINDOW=6, BLOCK=512)
                moved += list(old.data) != selected
                short._causal_indices_kernel[grid](lengths, old, stride, ctl, **size)
                short._causal_indices_kernel[grid](lengths, new, stride, ctl, MOVE_OWN=True, **size)
                assert list(new.data) == list(old.data)
    assert moved > 20


if __name__ == "__main__":
    test_long_leaf_rows()
    test_gate()
    test_graph_replay()
    test_piecewise_prefill()
    test_indices()
    print("PASS short indexer CPU dispatch, chronological order, leaves and mixed rows")
