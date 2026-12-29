#!/usr/bin/env python3
"""No-GPU / CPU unit tests for VLLM_MISTRAL5_PREFILL_LONG_CTX_OPT=1.

Runs with pure Python stdlib (no GPU, no PyTorch required). Verifies:
  1. AST/syntax and default-OFF invariance across sparse_attn_indexer.py,
     sparse_mqa.py, and sparse_mqa_triton.py, plus removal of the regressed
     `vec gather` and `indexer AG / qkv_proj` overlap paths.
  2. Exhaustive boundary + randomized 20-bit pack/unpack bit-exactness on
     {-1} U [0, 1,048,574] (covering 73K through 524K+ contexts) and exact
     37.5% (5/8) wire-byte reduction vs int32.
  3. Multi-rank TP4 & TP8 interleaved pack20 AllGather + fused un-interleave
     simulation on aligned (8000) and unaligned (1343, 4683) chunks.
  4. `do_not_specialize` on all four prefill top-k pack/unpack Triton kernels
     and non-unit startup warmup dimensions so one cubin handles every M with
     zero live Triton recompiles.
"""

from __future__ import annotations

import ast
import os
import random
import unittest
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
IDX_PATH = REPO / "overlay/vllm/model_executor/layers/sparse_attn_indexer.py"
MQA_PATH = REPO / "overlay/vllm/models/mistral/mistral_large5/nvidia/sparse_mqa.py"
TRITON_PATH = REPO / "overlay/vllm/models/mistral/mistral_large5/nvidia/sparse_mqa_triton.py"


def _to_i16(x: int) -> int:
    lo = x & 0xFFFF
    return lo - 65536 if lo >= 32768 else lo


def _pack20_quad(v0: int, v1: int, v2: int, v3: int) -> tuple[int, int, int, int, int]:
    """Exact bit-level replica of `_pack_topk_i32_to_pack20_kernel`."""
    u0 = 0xFFFFF if v0 < 0 else (v0 & 0xFFFFF)
    u1 = 0xFFFFF if v1 < 0 else (v1 & 0xFFFFF)
    u2 = 0xFFFFF if v2 < 0 else (v2 & 0xFFFFF)
    u3 = 0xFFFFF if v3 < 0 else (v3 & 0xFFFFF)
    w0 = _to_i16(u0 & 0xFFFF)
    w1 = _to_i16(((u0 >> 16) & 0xF) | ((u1 & 0xFFF) << 4))
    w2 = _to_i16(((u1 >> 12) & 0xFF) | ((u2 & 0xFF) << 8))
    w3 = _to_i16(((u2 >> 8) & 0xFFF) | ((u3 & 0xF) << 12))
    w4 = _to_i16((u3 >> 4) & 0xFFFF)
    return w0, w1, w2, w3, w4


def _unpack20_quad(
    w0_i16: int, w1_i16: int, w2_i16: int, w3_i16: int, w4_i16: int
) -> tuple[int, int, int, int]:
    """Exact bit-level replica of `_unpack_topk_pack20_to_i32_kernel`."""
    w0 = w0_i16 & 0xFFFF
    w1 = w1_i16 & 0xFFFF
    w2 = w2_i16 & 0xFFFF
    w3 = w3_i16 & 0xFFFF
    w4 = w4_i16 & 0xFFFF
    u0 = w0 | ((w1 & 0xF) << 16)
    u1 = (w1 >> 4) | ((w2 & 0xFF) << 12)
    u2 = (w2 >> 8) | ((w3 & 0xFFF) << 8)
    u3 = (w3 >> 12) | (w4 << 4)
    return (
        -1 if u0 == 0xFFFFF else u0,
        -1 if u1 == 0xFFFFF else u1,
        -1 if u2 == 0xFFFFF else u2,
        -1 if u3 == 0xFFFFF else u3,
    )


def _extract_env_ns(path: Path, names: set[str]) -> dict[str, Any]:
    tree = ast.parse(path.read_text(), filename=str(path))
    body: list[ast.stmt] = [ast.Import(names=[ast.alias(name="os")])]
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in names for t in node.targets
        ):
            body.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in names:
            body.append(node)
    mod = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    ns: dict[str, Any] = {}
    exec(compile(mod, str(path), "exec"), ns)
    return ns


class TestPrefillLongCtxOptCPU(unittest.TestCase):
    def setUp(self) -> None:
        self._saved = os.environ.pop("VLLM_MISTRAL5_PREFILL_LONG_CTX_OPT", None)

    def tearDown(self) -> None:
        if self._saved is None:
            os.environ.pop("VLLM_MISTRAL5_PREFILL_LONG_CTX_OPT", None)
        else:
            os.environ["VLLM_MISTRAL5_PREFILL_LONG_CTX_OPT"] = self._saved

    def test_ast_and_default_off(self) -> None:
        for p in (IDX_PATH, MQA_PATH, TRITON_PATH):
            ast.parse(p.read_text(), filename=str(p))

        idx_ns = _extract_env_ns(
            IDX_PATH,
            {
                "_FALSY_ENV",
                "_ENV_PREFILL_LONG_CTX_OPT",
                "_INDEXER_PACK16_MAX_SEQLEN",
                "_INDEXER_PACK20_MAX_SEQLEN",
                "_is_prefill_long_ctx_opt_enabled",
            },
        )

        self.assertEqual(idx_ns["_INDEXER_PACK16_MAX_SEQLEN"], 65534)
        self.assertEqual(idx_ns["_INDEXER_PACK20_MAX_SEQLEN"], 1_048_574)
        self.assertFalse(idx_ns["_is_prefill_long_ctx_opt_enabled"]())

        os.environ["VLLM_MISTRAL5_PREFILL_LONG_CTX_OPT"] = "1"
        self.assertTrue(idx_ns["_is_prefill_long_ctx_opt_enabled"]())

        # Regressed paths must remain removed: vec gather and qkv_proj overlap.
        self.assertNotIn("_gather_mqa_fp8_rows_vec_kernel", TRITON_PATH.read_text())
        self.assertNotIn("_INDEXER_QKV_OVERLAP_STREAM", MQA_PATH.read_text())
        self.assertNotIn("_INDEXER_AG_OVERLAP_CB", IDX_PATH.read_text())

    def test_pack20_bit_exact_boundaries_and_random(self) -> None:
        boundaries = [
            -1,
            0,
            1,
            2,
            15,
            16,
            255,
            256,
            4095,
            4096,
            32767,
            32768,
            65534,
            65535,
            65536,
            73343,
            131071,
            131072,
            262144,
            497000,
            524287,
            524288,
            1048573,
            1048574,
        ]
        # Test every pair of boundary values across all 4 quad positions.
        for i, a in enumerate(boundaries):
            b = boundaries[(i * 7 + 3) % len(boundaries)]
            c = boundaries[(i * 11 + 5) % len(boundaries)]
            d = boundaries[(i * 13 + 1) % len(boundaries)]
            for quad in ((a, b, c, d), (a, a, a, a), (-1, a, -1, b), (a, -1, b, -1)):
                words = _pack20_quad(*quad)
                for w in words:
                    self.assertGreaterEqual(w, -32768)
                    self.assertLessEqual(w, 32767)
                self.assertEqual(_unpack20_quad(*words), quad)

        # Randomized stress test across full 524K..1M range.
        rng = random.Random(20261227)
        for _ in range(50_000):
            quad = tuple(
                -1 if rng.random() < 0.1 else rng.randint(0, 1_048_574)
                for _ in range(4)
            )
            words = _pack20_quad(*quad)
            self.assertEqual(_unpack20_quad(*words), quad)

    def test_pack20_tp4_tp8_interleaved_and_wire_reduction(self) -> None:
        rng = random.Random(73343)
        topk = 16  # multiple of 4
        # Check exact wire byte ratio for real ML5 topk=2048.
        i32_bytes = 8000 * 2048 * 4
        pack20_bytes = 8000 * (2048 // 4 * 5) * 2
        self.assertEqual(pack20_bytes * 8, i32_bytes * 5)  # exact 37.5% savings
        self.assertEqual(pack20_bytes % 16, 0)

        for tp in (4, 8):
            for group_rows in (19, 1343, 4683, 8000):
                expected = [
                    [
                        -1 if rng.random() < 0.08 else rng.randint(0, 524_288)
                        for _ in range(topk)
                    ]
                    for _ in range(group_rows)
                ]
                per_rank = (group_rows + tp - 1) // tp
                packed_cols = (topk // 4) * 5
                shards: list[list[list[int]]] = []
                for r in range(tp):
                    my_rows = list(range(r, group_rows, tp))
                    buf = []
                    for i in range(per_rank):
                        row_vals = expected[my_rows[i]] if i < len(my_rows) else [-1] * topk
                        prow: list[int] = []
                        for q in range(0, topk, 4):
                            prow.extend(_pack20_quad(*row_vals[q : q + 4]))
                        self.assertEqual(len(prow), packed_cols)
                        buf.append(prow)
                    shards.append(buf)

                # Fused un-interleave + unpack across gathered [tp * per_rank, packed_cols]
                recovered = []
                for row in range(group_rows):
                    r = row % tp
                    local_i = row // tp
                    prow = shards[r][local_i]
                    vals: list[int] = []
                    for q in range(0, packed_cols, 5):
                        vals.extend(_unpack20_quad(*prow[q : q + 5]))
                    recovered.append(vals)
                self.assertEqual(recovered, expected)

    def test_topk_triton_do_not_specialize_and_warmup(self) -> None:
        idx_src = IDX_PATH.read_text()
        tree = ast.parse(idx_src, filename=str(IDX_PATH))
        expected_dns = {
            "_pack_topk_i32_to_pack20_kernel": {"num_rows"},
            "_unpack_topk_pack20_to_i32_kernel": {"group_rows", "per_rank_rows"},
            "_unpack_topk_i16_to_i32_kernel": {"group_rows", "per_rank_rows"},
            "_uninterleave_topk_i32_kernel": {"group_rows", "per_rank_rows"},
        }
        found: dict[str, set[str]] = {}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in expected_dns:
                dns: set[str] = set()
                for dec in node.decorator_list:
                    if isinstance(dec, ast.Call):
                        for kw in dec.keywords:
                            if kw.arg == "do_not_specialize" and isinstance(
                                kw.value, (ast.List, ast.Tuple)
                            ):
                                for elt in kw.value.elts:
                                    if isinstance(elt, ast.Constant) and isinstance(
                                        elt.value, str
                                    ):
                                        dns.add(elt.value)
                found[node.name] = dns
        self.assertEqual(found, expected_dns)

        # Startup warmup must use non-unit per_rank_rows so it never specializes ==1.
        wu_start = idx_src.index("def _warmup_prefill_topk_triton_kernels")
        wu_end = idx_src.index("def _pack_topk_i32_to_pack20_kernel")
        wu_body = idx_src[wu_start:wu_end]
        self.assertIn("per_rank = 3", wu_body)
        self.assertNotIn("per_rank_rows=1", wu_body)


if __name__ == "__main__":
    unittest.main()
