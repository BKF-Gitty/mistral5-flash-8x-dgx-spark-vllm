#!/usr/bin/env python3
"""No-GPU / CPU unit tests for VLLM_MISTRAL5_PREFILL_MTP_KV_ONLY=1.

Runs with pure Python stdlib (no GPU, no PyTorch, no NumPy required; also
runnable under pytest). Exercises the actual flag parser and MTP prefill
fast-path methods directly from `overlay/`.
"""

from __future__ import annotations

import ast
import math
import os
import random
import unittest
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
MTP_PATH = REPO / "overlay/vllm/models/mistral/mistral_large5/nvidia/mtp.py"
SPARSE_MQA_PATH = REPO / "overlay/vllm/models/mistral/mistral_large5/nvidia/sparse_mqa.py"
INDEXER_PATH = REPO / "overlay/vllm/models/mistral/mistral_large5/nvidia/indexer.py"
SPECULATOR_PATH = (
    REPO / "overlay/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py"
)


class _FakeTensor:
    """Minimal 2D float tensor supporting indexing, `.long()`, `+`, `.shape`."""

    def __init__(self, rows: list[list[float]]) -> None:
        self.rows = [list(r) for r in rows]

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.rows), len(self.rows[0]) if self.rows else 0)

    def long(self) -> "_FakeTensor":
        return self

    def __getitem__(self, idx: Any) -> "_FakeTensor":
        if isinstance(idx, _FakeTensor):
            inds = [int(v) for v in idx.rows[0]]
            return _FakeTensor([self.rows[i] for i in inds])
        if isinstance(idx, list):
            return _FakeTensor([self.rows[int(i)] for i in idx])
        raise TypeError(type(idx))

    def __add__(self, other: "_FakeTensor") -> "_FakeTensor":
        assert self.shape == other.shape
        return _FakeTensor(
            [[a + b for a, b in zip(r1, r2)] for r1, r2 in zip(self.rows, other.rows)]
        )

    def clone(self) -> "_FakeTensor":
        return _FakeTensor([list(r) for r in self.rows])


def _matmul_t(x: _FakeTensor, w: list[list[float]]) -> _FakeTensor:
    out: list[list[float]] = []
    for row in x.rows:
        out.append([sum(a * b for a, b in zip(row, wr)) for wr in w])
    return _FakeTensor(out)


def _rmsnorm(x: _FakeTensor, weight: list[float], eps: float = 1e-6) -> _FakeTensor:
    out: list[list[float]] = []
    for row in x.rows:
        ms = sum(v * v for v in row) / len(row)
        inv = 1.0 / math.sqrt(ms + eps)
        out.append([v * inv * w for v, w in zip(row, weight)])
    return _FakeTensor(out)


def _load_mtp_helpers() -> dict[str, Any]:
    src = MTP_PATH.read_text()
    tree = ast.parse(src, filename=str(MTP_PATH))
    wanted = {
        "ENV_PREFILL_MTP_KV_ONLY",
        "_MTP_KV_ONLY_FALSY",
        "is_prefill_mtp_kv_only_enabled",
    }
    body = [ast.Import(names=[ast.alias(name="os")])]
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in wanted for t in node.targets
        ):
            body.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted:
            body.append(node)
    ns: dict[str, Any] = {}
    mod = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    exec(compile(mod, str(MTP_PATH), "exec"), ns)
    return ns


def _load_method_from_class(path: Path, class_name: str, method_name: str, extra_ns: dict[str, Any]):
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    mod = ast.Module(body=[item], type_ignores=[])
                    ns: dict[str, Any] = dict(extra_ns)
                    exec(compile(mod, str(path), "exec"), ns)
                    return ns[method_name]
    raise AssertionError(f"Missing {class_name}.{method_name} in {path}")


class _StubRMSNorm:
    def __init__(self, weight: list[float]) -> None:
        self.weight = weight

    def __call__(self, x: _FakeTensor, residual: _FakeTensor | None = None):
        if residual is not None:
            residual = residual + x
            return _rmsnorm(residual, self.weight), residual
        return _rmsnorm(x, self.weight)


class _StubLatentMoE:
    def __init__(self, h: int, rng: random.Random) -> None:
        self.w1 = [[rng.uniform(-0.2, 0.2) for _ in range(h)] for _ in range(6)]
        self.w2 = [[rng.uniform(-0.2, 0.2) for _ in range(6)] for _ in range(h)]
        self.w_sh = [[rng.uniform(-0.2, 0.2) for _ in range(h)] for _ in range(h)]
        self.shortcut_norm = _StubRMSNorm([1.0] * h)
        self.seen_tokens: list[int] = []

    def __call__(
        self, ffn_in: _FakeTensor, routed_in: _FakeTensor, down_in: _FakeTensor
    ) -> tuple[_FakeTensor, _FakeTensor]:
        assert routed_in is down_in
        self.seen_tokens.append(ffn_in.shape[0])
        mid = _matmul_t(routed_in, self.w1)
        mid = _FakeTensor([[max(0.0, v) ** 2 for v in r] for r in mid.rows])
        routed = _matmul_t(mid, self.w2)
        shared = _matmul_t(ffn_in, self.w_sh)
        return routed, shared


class _StubSparseMQA:
    def __init__(self, h: int, d: int, rng: random.Random) -> None:
        self.d = d
        self.wq = [[rng.uniform(-0.2, 0.2) for _ in range(h)] for _ in range(d)]
        self.wk = [[rng.uniform(-0.2, 0.2) for _ in range(h)] for _ in range(d)]
        self.wv = [[rng.uniform(-0.2, 0.2) for _ in range(h)] for _ in range(d)]
        self.wik = [[rng.uniform(-0.2, 0.2) for _ in range(h)] for _ in range(d)]
        self.wo = [[rng.uniform(-0.2, 0.2) for _ in range(d)] for _ in range(h)]
        self.k_cache: _FakeTensor | None = None
        self.v_cache: _FakeTensor | None = None
        self.ik_cache: _FakeTensor | None = None
        self.attn_calls = 0
        self.o_proj_tokens: list[int] = []

    def _causal_attn(self, q: _FakeTensor, k: _FakeTensor, v: _FakeTensor) -> _FakeTensor:
        self.attn_calls += 1
        m, d = q.shape
        out_rows: list[list[float]] = []
        scale = d ** -0.5
        for i in range(m):
            logits = [
                sum(q.rows[i][c] * k.rows[j][c] for c in range(d)) * scale
                for j in range(i + 1)
            ]
            mx = max(logits)
            exps = [math.exp(v_ - mx) for v_ in logits]
            denom = sum(exps)
            out_row = [0.0] * d
            for j, e in enumerate(exps):
                p = e / denom
                for c in range(d):
                    out_row[c] += p * v.rows[j][c]
            out_rows.append(out_row)
        return _FakeTensor(out_rows)

    def forward_kv_cache_only(self, x: _FakeTensor) -> None:
        self.k_cache = _matmul_t(x, self.wk)
        self.v_cache = _matmul_t(x, self.wv)
        self.ik_cache = _matmul_t(x, self.wik)

    def __call__(
        self, x: _FakeTensor, *, output_token_indices: _FakeTensor | None = None
    ) -> _FakeTensor:
        q = _matmul_t(x, self.wq)
        k = _matmul_t(x, self.wk)
        v = _matmul_t(x, self.wv)
        self.k_cache = k
        self.v_cache = v
        self.ik_cache = _matmul_t(x, self.wik)
        attn_out = self._causal_attn(q, k, v)
        if output_token_indices is not None:
            attn_out = attn_out[output_token_indices.long()]
        self.o_proj_tokens.append(attn_out.shape[0])
        return _matmul_t(attn_out, self.wo)


class _DummyTorch:
    Tensor = _FakeTensor


class TestPrefillMtpKvOnlyCPU(unittest.TestCase):
    def test_syntax_and_guards(self) -> None:
        for path in (MTP_PATH, SPARSE_MQA_PATH, INDEXER_PATH, SPECULATOR_PATH):
            ast.parse(path.read_text(), filename=str(path))
        mtp_src = MTP_PATH.read_text()
        self.assertIn('ENV_PREFILL_MTP_KV_ONLY = "VLLM_MISTRAL5_PREFILL_MTP_KV_ONLY"', mtp_src)
        self.assertIn("def is_prefill_mtp_kv_only_enabled()", mtp_src)
        self.assertIn("def forward_kv_cache_only(", mtp_src)
        self.assertIn("def forward_selected_tokens(", mtp_src)
        self.assertIn("def forward_prefill_fast(", mtp_src)
        self.assertIn("def supports_prefill_kv_only(", mtp_src)

        spec_src = SPECULATOR_PATH.read_text()
        self.assertIn("allow_fast_prefill=(not dummy_run and not is_profile)", spec_src)
        self.assertIn("cudagraph_runtime_mode == CUDAGraphMode.NONE", spec_src)
        self.assertIn("self.pcp_manager is None", spec_src)
        self.assertIn("self.dp_size == 1", spec_src)
        self.assertIn("not torch.cuda.is_current_stream_capturing()", spec_src)

        idx_src = INDEXER_PATH.read_text()
        self.assertIn("def can_run_kv_cache_only(", idx_src)
        self.assertIn("def forward_kv_cache_only(", idx_src)

        mqa_src = SPARSE_MQA_PATH.read_text()
        self.assertIn("def can_run_kv_cache_only(", mqa_src)
        self.assertIn("def forward_kv_cache_only(", mqa_src)
        self.assertIn("output_token_indices: torch.Tensor | None = None", mqa_src)

    def test_env_flag_default_off_and_parsing(self) -> None:
        ns = _load_mtp_helpers()
        fn = ns["is_prefill_mtp_kv_only_enabled"]
        prev = os.environ.get("VLLM_MISTRAL5_PREFILL_MTP_KV_ONLY")
        try:
            os.environ.pop("VLLM_MISTRAL5_PREFILL_MTP_KV_ONLY", None)
            self.assertFalse(fn())
            for v in ("", "0", "false", "False", "no", "off"):
                os.environ["VLLM_MISTRAL5_PREFILL_MTP_KV_ONLY"] = v
                self.assertFalse(fn(), f"Expected False for {v!r}")
            for v in ("1", "true", "YES", "on"):
                os.environ["VLLM_MISTRAL5_PREFILL_MTP_KV_ONLY"] = v
                self.assertTrue(fn(), f"Expected True for {v!r}")
        finally:
            if prev is None:
                os.environ.pop("VLLM_MISTRAL5_PREFILL_MTP_KV_ONLY", None)
            else:
                os.environ["VLLM_MISTRAL5_PREFILL_MTP_KV_ONLY"] = prev

    def test_actual_overlay_layer_methods_exactness(self) -> None:
        """Execute the real overlay methods from `mtp.py` on both shortcut modes."""
        extra_ns = {"torch": _DummyTorch, "MistralLatentMoE": _StubLatentMoE}
        fwd_full = _load_method_from_class(MTP_PATH, "MistralLarge5MTPDecoderLayer", "forward", extra_ns)
        fwd_kv = _load_method_from_class(MTP_PATH, "MistralLarge5MTPDecoderLayer", "forward_kv_cache_only", extra_ns)
        fwd_sel = _load_method_from_class(MTP_PATH, "MistralLarge5MTPDecoderLayer", "forward_selected_tokens", extra_ns)

        for has_shortcut in (False, True):
            rng = random.Random(101 + int(has_shortcut))
            h, d, m = 8, 4, 20

            class _Layer:
                pass

            layer = _Layer()
            layer.input_layernorm = _StubRMSNorm([1.0 + 0.05 * i for i in range(h)])
            layer.post_attention_layernorm = _StubRMSNorm([1.0 - 0.03 * i for i in range(h)])
            layer.self_attn = _StubSparseMQA(h, d, rng)
            layer.has_shortcut = has_shortcut
            layer.mlp = _StubLatentMoE(h, rng)
            norm = _StubRMSNorm([1.0 + 0.02 * i for i in range(h)])

            x = _FakeTensor([[rng.uniform(-1.0, 1.0) for _ in range(h)] for _ in range(m)])

            # 1. Full reference forward
            ffn_full, res_full = fwd_full(layer, x, None)
            out_full, _ = norm(ffn_full, res_full)
            k_ref = layer.self_attn.k_cache.clone()
            v_ref = layer.self_attn.v_cache.clone()
            ik_ref = layer.self_attn.ik_cache.clone()
            self.assertEqual(layer.self_attn.attn_calls, 1)
            self.assertEqual(layer.self_attn.o_proj_tokens, [m])
            self.assertEqual(layer.mlp.seen_tokens, [m])

            # 2. Non-final prefill chunk (`skip_sample=True`): KV-only fast path
            layer.self_attn.k_cache = None
            layer.self_attn.v_cache = None
            layer.self_attn.ik_cache = None
            layer.self_attn.attn_calls = 0
            layer.self_attn.o_proj_tokens.clear()
            layer.mlp.seen_tokens.clear()

            fwd_kv(layer, x, None)
            self.assertEqual(layer.self_attn.k_cache.rows, k_ref.rows)
            self.assertEqual(layer.self_attn.v_cache.rows, v_ref.rows)
            self.assertEqual(layer.self_attn.ik_cache.rows, ik_ref.rows)
            self.assertEqual(layer.self_attn.attn_calls, 0)
            self.assertEqual(layer.self_attn.o_proj_tokens, [])
            self.assertEqual(layer.mlp.seen_tokens, [])

            # 3. Final prefill chunk (`skip_sample=False`): selected tokens only
            for sel_list in ([m - 1], [3, 11, m - 1], [0, m - 1]):
                layer.self_attn.o_proj_tokens.clear()
                layer.mlp.seen_tokens.clear()
                idx = _FakeTensor([sel_list])
                ffn_sel, res_sel = fwd_sel(layer, x, None, idx)
                out_sel, _ = norm(ffn_sel, res_sel)
                expected = out_full[idx]
                self.assertEqual(layer.self_attn.k_cache.rows, k_ref.rows)
                self.assertEqual(layer.self_attn.v_cache.rows, v_ref.rows)
                self.assertEqual(layer.self_attn.ik_cache.rows, ik_ref.rows)
                self.assertEqual(layer.self_attn.o_proj_tokens, [len(sel_list)])
                self.assertEqual(layer.mlp.seen_tokens, [len(sel_list)])
                for r_got, r_exp in zip(out_sel.rows, expected.rows):
                    for a, b in zip(r_got, r_exp):
                        self.assertAlmostEqual(a, b, places=12)

    def test_multilayer_mtp_guard_rejects_fast_path(self) -> None:
        ns = _load_mtp_helpers()
        supports_fn = _load_method_from_class(
            MTP_PATH,
            "MistralLarge5MTP",
            "supports_prefill_kv_only",
            {
                "is_prefill_mtp_kv_only_enabled": ns["is_prefill_mtp_kv_only_enabled"],
                "MistralLarge5MTPDecoderLayer": type("_L", (), {}),
            },
        )
        prev = os.environ.get("VLLM_MISTRAL5_PREFILL_MTP_KV_ONLY")
        try:
            os.environ["VLLM_MISTRAL5_PREFILL_MTP_KV_ONLY"] = "1"

            class _StubMTP:
                def __init__(self, n_layers: int) -> None:
                    self.config = type("C", (), {"num_hidden_layers": n_layers})()
                    self.layer_offset = 52
                    self.model = type("M", (), {"layers": {}})()

            self.assertFalse(supports_fn(_StubMTP(2)))
        finally:
            if prev is None:
                os.environ.pop("VLLM_MISTRAL5_PREFILL_MTP_KV_ONLY", None)
            else:
                os.environ["VLLM_MISTRAL5_PREFILL_MTP_KV_ONLY"] = prev

    def test_actual_mtp_model_forward_prefill_fast_with_mm_and_megatron_norm(self) -> None:
        extra_ns = {"torch": _DummyTorch}
        fwd_fast = _load_method_from_class(
            MTP_PATH, "MistralLarge5MTPModel", "forward_prefill_fast", extra_ns
        )
        rng = random.Random(2026)
        h, m = 8, 12

        class _StubLayer:
            def __init__(self) -> None:
                self.kv_only_seen = 0
                self.sel_seen: list[int] = []

            def forward_kv_cache_only(self, x: _FakeTensor, res: Any) -> None:
                assert res is None
                self.kv_only_seen += x.shape[0]

            def forward_selected_tokens(
                self, x: _FakeTensor, res: Any, idx: _FakeTensor
            ) -> tuple[_FakeTensor, _FakeTensor]:
                assert res is None
                sel = x[idx]
                self.sel_seen.append(sel.shape[0])
                return sel, sel

        class _StubModel:
            def __init__(self) -> None:
                self.config = type("C", (), {"num_hidden_layers": 1})()
                self.layer_offset = 52
                self.norm_e = _StubRMSNorm([1.0] * h)
                self.norm_h = _StubRMSNorm([1.0] * h)
                self.layer = _StubLayer()
                self.layers = {"52": self.layer}
                self.norm = _StubRMSNorm([1.0] * h)

            def eagle_linear(self, emb: _FakeTensor, hid: _FakeTensor) -> _FakeTensor:
                return emb + hid

        model = _StubModel()
        mm_embeds = _FakeTensor([[rng.uniform(-1, 1) for _ in range(h)] for _ in range(m)])
        hid = _FakeTensor([[rng.uniform(-1, 1) for _ in range(h)] for _ in range(m)])
        res_skip = fwd_fast(
            model, None, None, hid, inputs_embeds=mm_embeds, skip_sample=True
        )
        self.assertIsNone(res_skip)
        self.assertEqual(model.layer.kv_only_seen, m)
        self.assertEqual(model.layer.sel_seen, [])

        idx = _FakeTensor([[0, m - 1]])
        res_sel = fwd_fast(
            model,
            None,
            None,
            hid,
            inputs_embeds=mm_embeds,
            skip_sample=False,
            output_token_indices=idx,
        )
        self.assertIsNotNone(res_sel)
        self.assertEqual(res_sel.shape, (2, h))
        self.assertEqual(model.layer.sel_seen, [2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
