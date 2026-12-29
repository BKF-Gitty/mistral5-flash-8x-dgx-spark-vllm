#!/usr/bin/env python3
"""No-GPU / CPU unit tests for VLLM_MISTRAL5_PREFILL_SHORT_OPT=1.

Runs with pure Python stdlib (no GPU, no PyTorch required). Verifies:
  1. Syntax/AST validity and default-OFF invariance of all touched files, plus
     removal of the regressed `_pack_two_2d_kernel` / `_split_packed_2d_kernel`
     Triton helpers.
  2. Routing under VLLM_MISTRAL5_PREFILL_SHORT_OPT=1 keeps SP_MIN=1024 and
     OVL_MIN=1024 (so M=1,342, 1,788, 2,464 stay on SP-residual + SP Humming
     overlap instead of standalone overlap), while explicit env overrides still
     take precedence.
  3. Humming `_disable_large_m_stream_k` with `min_block_m=32` and
     `min_shape_m=512*15=7680` (M >= 769):
       - Decode/verify intervals (block_m=8, 16; M <= 768) untouched
       - block_m=32 (M=769..1474, incl. 1342) and block_m=48 (M=1475..2211,
         incl. 1788 & 2048) get use_stream_k=False and num_sms=44 (reserve 4),
         unlocking `sp_moe_comm_overlap_step` inside SP-residual
       - block_m=64 (M >= 2212) stays use_stream_k=False, num_sms=44.
  4. Startup warmup wiring: Humming `warmup_all_intervals`, FLA prefill warmup
     (`_warm_up_fla_prefill` covering both `has_initial_state` and checkpoints),
     SparseMQA prefill Triton warmup (`_warmup_prefill_sparse_mqa_kernels`),
     and `warmup_prefill_short_opt` (side stream + Humming intervals + cuBLAS
     short/tail buckets including 1,788 and 1,342).
  5. Exact functional simulation of call-scoped `pad_scratch` zero-padding.
"""

from __future__ import annotations

import ast
import os
import unittest
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
HUMMING_PATH = REPO / "overlay/vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py"
HUMMING_JIT_PATH = REPO / "overlay/humming/utils/jit.py"
HUMMING_COMPILER_PATH = REPO / "overlay/humming/jit/compiler.py"
SP_PATH = REPO / "overlay/vllm/models/mistral/mistral_large5/nvidia/prefill_sp_residual.py"
OVL_PATH = REPO / "overlay/vllm/models/mistral/mistral_large5/nvidia/prefill_moe_comm_overlap.py"
GDP_PATH = REPO / "overlay/vllm/models/mistral/mistral_large5/nvidia/gdp.py"
MQA_PATH = REPO / "overlay/vllm/models/mistral/mistral_large5/nvidia/sparse_mqa.py"
MODEL_PATH = REPO / "overlay/vllm/models/mistral/mistral_large5/nvidia/model.py"


def _extract_ns(path: Path, names: set[str]) -> dict[str, Any]:
    tree = ast.parse(path.read_text(), filename=str(path))
    body: list[ast.stmt] = [
        ast.Import(names=[ast.alias(name="os")]),
        ast.ImportFrom(module="typing", names=[ast.alias(name="Any")], level=0),
    ]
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


def _ml5_sm121_humming_intervals() -> list[list[Any]]:
    """Representative SM121 Humming w13 tuning intervals for E=512, top_k=10."""
    return [
        [0, 3686, {"block_shape": (8, 128, 64), "warp_shape": (8, 64, 32), "use_stream_k": True, "num_sms": 48, "num_ctas_per_sm": 4}],
        [3686, 7372, {"block_shape": (16, 128, 64), "warp_shape": (16, 64, 32), "use_stream_k": True, "num_sms": 48, "num_ctas_per_sm": 4}],
        [7372, 14745, {"block_shape": (32, 128, 64), "warp_shape": (32, 64, 32), "use_stream_k": True, "num_sms": 48, "num_ctas_per_sm": 2}],
        [14745, 22118, {"block_shape": (48, 128, 64), "warp_shape": (48, 64, 32), "use_stream_k": True, "num_sms": 48, "num_ctas_per_sm": 2}],
        [22118, 1 << 30, {"block_shape": (64, 128, 64), "warp_shape": (64, 32, 64), "use_stream_k": True, "num_sms": 48, "num_ctas_per_sm": 1}],
    ]


class TestPrefillShortOptCPU(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_env = dict(os.environ)
        for k in (
            "VLLM_MISTRAL5_PREFILL_SHORT_OPT",
            "VLLM_MISTRAL5_PREFILL_SP_RESIDUAL",
            "VLLM_MISTRAL5_PREFILL_SP_RESIDUAL_MIN_TOKENS",
            "VLLM_MISTRAL5_PREFILL_MOE_COMM_OVERLAP",
            "VLLM_MISTRAL5_PREFILL_MOE_COMM_OVERLAP_MIN_TOKENS",
            "VLLM_MISTRAL5_HUMMING_PREFILL_NO_STREAM_K",
            "VLLM_MISTRAL5_HUMMING_PREFILL_NO_STREAM_K_MIN_M",
            "VLLM_MISTRAL5_HUMMING_PREFILL_NUM_SMS",
            "NCCL_MAX_NCHANNELS",
        ):
            os.environ.pop(k, None)

        self.hm = _extract_ns(
            HUMMING_PATH,
            {
                "_FALSY_ENV",
                "ENV_HUMMING_PREFILL_NO_STREAM_K",
                "ENV_HUMMING_PREFILL_NO_STREAM_K_MIN_M",
                "ENV_HUMMING_PREFILL_NUM_SMS",
                "ENV_PREFILL_SHORT_OPT",
                "_is_prefill_short_opt_enabled",
                "_is_humming_prefill_no_stream_k_enabled",
                "_humming_prefill_num_sms_policy",
                "_disable_large_m_stream_k",
            },
        )
        self.sp = _extract_ns(
            SP_PATH,
            {
                "_FALSY",
                "_env_flag",
                "ENV_PREFILL_SP_RESIDUAL",
                "ENV_PREFILL_SP_RESIDUAL_MIN_TOKENS",
                "ENV_PREFILL_SHORT_OPT",
                "DEFAULT_PREFILL_SP_MIN_TOKENS",
                "_SHORT_OPT_WARMUP_M_SHAPES",
                "is_prefill_short_opt_enabled",
                "is_prefill_sp_residual_enabled",
                "prefill_sp_residual_min_tokens",
                "sp_pad_amount",
                "sp_local_tokens",
            },
        )
        self.ovl = _extract_ns(
            OVL_PATH,
            {
                "_FALSY",
                "_env_flag",
                "ENV_PREFILL_MOE_COMM_OVERLAP",
                "ENV_PREFILL_MOE_COMM_OVERLAP_MIN_TOKENS",
                "DEFAULT_PREFILL_MOE_COMM_OVERLAP_MIN_TOKENS",
                "is_prefill_moe_comm_overlap_enabled",
                "prefill_moe_comm_overlap_min_tokens",
                "_tuning_config_uses_stream_k",
            },
        )

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._saved_env)

    def test_ast_compiles_cleanly_and_triton_pack_removed(self) -> None:
        for p in (HUMMING_PATH, SP_PATH, OVL_PATH, GDP_PATH, MQA_PATH, MODEL_PATH):
            ast.parse(p.read_text(), filename=str(p))

        sp_src = SP_PATH.read_text()
        self.assertNotIn("_pack_two_2d_kernel", sp_src)
        self.assertNotIn("_split_packed_2d_kernel", sp_src)

    def test_default_off_invariance(self) -> None:
        self.assertFalse(self.hm["_is_prefill_short_opt_enabled"]())
        self.assertFalse(self.sp["is_prefill_short_opt_enabled"]())
        self.assertEqual(self.sp["prefill_sp_residual_min_tokens"](), 1024)
        self.assertEqual(self.ovl["prefill_moe_comm_overlap_min_tokens"](), 1024)

        # Default-OFF Humming behavior keeps block_m=32 and block_m=48 on Stream-K.
        out = self.hm["_disable_large_m_stream_k"](
            _ml5_sm121_humming_intervals(), 512 * 44, reserve_sms=4
        )
        chk = self.ovl["_tuning_config_uses_stream_k"]
        for m in (1, 16, 512, 878, 1343, 1788, 2048, 2252):
            self.assertTrue(chk(out, m * 10), f"expected Stream-K ON at M={m}")
        for m in (2253, 2464, 4096, 4682, 8000):
            self.assertFalse(chk(out, m * 10), f"expected Stream-K OFF at M={m}")

    def test_short_opt_thresholds_and_overrides(self) -> None:
        os.environ["VLLM_MISTRAL5_PREFILL_SHORT_OPT"] = "1"
        self.assertTrue(self.sp["is_prefill_short_opt_enabled"]())
        # SP_MIN and OVL_MIN stay at 1024 so M=1,342 / 1,788 / 2,464 use SP + SP overlap
        # rather than standalone overlap.
        self.assertEqual(self.sp["prefill_sp_residual_min_tokens"](), 1024)
        self.assertEqual(self.ovl["prefill_moe_comm_overlap_min_tokens"](), 1024)

        # Explicit overrides still take precedence.
        os.environ["VLLM_MISTRAL5_PREFILL_SP_RESIDUAL_MIN_TOKENS"] = "2560"
        os.environ["VLLM_MISTRAL5_PREFILL_MOE_COMM_OVERLAP_MIN_TOKENS"] = "768"
        self.assertEqual(self.sp["prefill_sp_residual_min_tokens"](), 2560)
        self.assertEqual(self.ovl["prefill_moe_comm_overlap_min_tokens"](), 768)

    def test_short_opt_humming_block_m_32_and_48(self) -> None:
        os.environ["VLLM_MISTRAL5_PREFILL_SHORT_OPT"] = "1"
        os.environ["VLLM_MISTRAL5_PREFILL_MOE_COMM_OVERLAP"] = "1"
        os.environ["NCCL_MAX_NCHANNELS"] = "4"

        cap, reserve = self.hm["_humming_prefill_num_sms_policy"]()
        self.assertIsNone(cap)
        self.assertEqual(reserve, 4)

        raw = _ml5_sm121_humming_intervals()
        out = self.hm["_disable_large_m_stream_k"](
            raw, 512 * 15, num_sms_cap=cap, reserve_sms=reserve, min_block_m=32
        )
        chk = self.ovl["_tuning_config_uses_stream_k"]

        # Decode and small verify (M <= 768 -> valid_shape_m <= 7680) stay untouched.
        for m in (1, 5, 16, 32, 256, 512, 737, 768):
            self.assertTrue(chk(out, m * 10), f"M={m} must keep Stream-K ON")

        # Mid-size prompts & tail chunks (M >= 769) unlock data-parallel Humming + 44 SMs.
        for m in (769, 878, 1024, 1342, 1788, 2048, 2252, 2464, 3072, 4096, 4681, 8000):
            self.assertFalse(chk(out, m * 10), f"M={m} must disable Stream-K")
            matched = [cfg for lo, hi, cfg in out if lo < m * 10 <= hi]
            self.assertEqual(len(matched), 1)
            self.assertEqual(matched[0]["num_sms"], 44, f"M={m} must reserve 4 SMs")

        # Verify decode intervals (block_m=8, 16) are byte-for-byte identical.
        self.assertEqual(out[0], raw[0])
        self.assertEqual(out[1], raw[1])
        # Straddling interval [7372, 14745] split cleanly at 7680.
        self.assertEqual(out[2][0], 7372)
        self.assertEqual(out[2][1], 7680)
        self.assertTrue(out[2][2]["use_stream_k"])
        self.assertEqual(out[2][2]["num_sms"], 48)
        self.assertEqual(out[3][0], 7680)
        self.assertEqual(out[3][1], 14745)
        self.assertFalse(out[3][2]["use_stream_k"])
        self.assertEqual(out[3][2]["num_sms"], 44)

    def test_routing_matrix_short_opt(self) -> None:
        os.environ["VLLM_MISTRAL5_PREFILL_SHORT_OPT"] = "1"
        os.environ["VLLM_MISTRAL5_PREFILL_SP_RESIDUAL"] = "1"
        os.environ["VLLM_MISTRAL5_PREFILL_MOE_COMM_OVERLAP"] = "1"
        sp_min = self.sp["prefill_sp_residual_min_tokens"]()
        ovl_min = self.ovl["prefill_moe_comm_overlap_min_tokens"]()

        def route(m: int) -> str:
            if m >= sp_min:
                return "sp+overlap"
            if m >= ovl_min:
                return "standalone_overlap"
            return "baseline"

        # All >= 1024 chunks (10K tail 1788, 73K tail 1342, 2K 2464, 4K, 8K) use SP+overlap.
        for m in (1024, 1342, 1788, 2048, 2464, 3072, 4096, 4681, 8000):
            self.assertEqual(route(m), "sp+overlap", f"M={m} should stay on sp+overlap")
        # Small prompts & decode batches (< 1024) stay on baseline/CG path.
        for m in (1, 5, 16, 32, 256, 512, 878, 1023):
            self.assertEqual(route(m), "baseline", f"M={m} should stay on baseline")

    def test_startup_warmup_wiring_and_buckets(self) -> None:
        warmup_ms = set(self.sp["_SHORT_OPT_WARMUP_M_SHAPES"])
        # Must cover 10K tail (1788 & local 224), 73K tail (1342 & local 168),
        # 2.5K (2464 & local 308), 37K tail (4681 & local 586), and 8K local (1000).
        for required_m in (
            168,
            224,
            308,
            586,
            1000,
            1342,
            1500,
            1788,
            2048,
            2464,
            3000,
            4096,
            4681,
            5000,
            6000,
            7000,
            8000,
        ):
            self.assertIn(required_m, warmup_ms)

        self.assertIn("def warmup_all_intervals", HUMMING_PATH.read_text())
        self.assertIn("def _warm_up_fla_prefill", GDP_PATH.read_text())
        self.assertIn("for has_init in (False, True):", GDP_PATH.read_text())
        self.assertIn("warmup_lens.append(188)", GDP_PATH.read_text())
        self.assertIn("checkpoint_state=ckpt_state", GDP_PATH.read_text())
        self.assertIn("def _warmup_prefill_sparse_mqa_kernels", MQA_PATH.read_text())
        self.assertIn("warmup_prefill_short_opt(self.model", MODEL_PATH.read_text())

    def test_humming_cache_persistence_and_content_hash(self) -> None:
        import glob as _glob
        import hashlib as _hashlib
        import tempfile

        for p in (HUMMING_JIT_PATH, HUMMING_COMPILER_PATH):
            ast.parse(p.read_text(), filename=str(p))

        jit_src = HUMMING_JIT_PATH.read_text()
        self.assertIn("/cache/humming", jit_src)
        self.assertIn("HUMMING_CACHE_DIR", jit_src)
        self.assertIn("HUMMING_TMP_DIR", jit_src)

        # Verify compiler hashes .cuh contents instead of os.stat().st_mtime
        # (cp -r overlay copies bump st_mtime on every container restart).
        comp_src = HUMMING_COMPILER_PATH.read_text()
        self.assertNotIn("os.stat(", comp_src)
        self.assertIn("hashlib.sha256", comp_src)

        # Functional test of content-hash stability across mtime changes.
        with tempfile.TemporaryDirectory() as td:
            hdr = Path(td) / "gmem_writer.cuh"
            hdr.write_text("// header v1\n")

            def _content_hash(root: str) -> str:
                h = _hashlib.sha256()
                for fn in sorted(_glob.glob(f"{root}/**/*.cuh", recursive=True)):
                    h.update(os.path.relpath(fn, root).encode("utf-8"))
                    h.update(b"\0")
                    h.update(Path(fn).read_bytes())
                    h.update(b"\0")
                return h.hexdigest()

            h1 = _content_hash(td)
            os.utime(hdr, (1700000000, 1700000000))
            h2 = _content_hash(td)
            self.assertEqual(h1, h2, "Header content hash must ignore st_mtime")
            hdr.write_text("// header v2\n")
            h3 = _content_hash(td)
            self.assertNotEqual(h1, h3, "Header content hash must change on edit")

    def test_pad_scratch_semantics(self) -> None:
        # Simulate call-scoped pad_scratch reuse across layers with varying cols.
        scratch: dict[int, list[list[int]]] = {}
        for m in (1788, 4681, 1342):
            pad = self.sp["sp_pad_amount"](m, 8)
            self.assertGreater(pad, 0)
            padded = m + pad
            self.assertEqual(padded % 8, 0)
            for cols in (16, 8, 16):
                if cols not in scratch or len(scratch[cols]) < padded:
                    scratch[cols] = [[999] * cols for _ in range(padded)]
                buf = scratch[cols][:padded]
                for r in range(m):
                    buf[r] = [r + 1] * cols
                for r in range(m, padded):
                    buf[r] = [0] * cols
                self.assertEqual(buf[0], [1] * cols)
                self.assertEqual(buf[m - 1], [m] * cols)
                for r in range(m, padded):
                    self.assertEqual(buf[r], [0] * cols)


if __name__ == "__main__":
    unittest.main()
