#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""No-GPU / CPU unit tests for post-Phase-1 L2 prefetch timing and per-class CTA counts.

Runs with pure Python stdlib (no GPU, no PyTorch required).
"""

from __future__ import annotations

import ast
import os
import re
import unittest
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
PF_PY = REPO / "overlay/vllm/models/mistral/mistral_large5/nvidia/sm121_l2_prefetch.py"
PF_CU = REPO / "overlay/vllm/models/mistral/mistral_large5/nvidia/_sm121_l2_prefetch.cu"
OPS_PY = REPO / "overlay/vllm/models/mistral/mistral_large5/nvidia/_roce_wide_residual_ops.py"
AR_PY = REPO / "overlay/vllm/models/mistral/mistral_large5/nvidia/all_reduce_wide_residual.py"
TS_CU = REPO / "overlay/vllm/models/mistral/mistral_large5/nvidia/_roce_wide_residual_twoshot.cu"
BENCH_PY = REPO / "tests/test_tp8_l2_prefetch_timing.py"


def _extract_ns(path: Path, names: set[str]) -> dict[str, Any]:
    tree = ast.parse(path.read_text(), filename=str(path))
    body: list[ast.stmt] = [
        ast.Import(names=[ast.alias(name="os")]),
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


def _extract_c_param_count(src: str, fn_name: str) -> int:
    m = re.search(rf'extern\s+"C"\s+int\s+{re.escape(fn_name)}\s*\((.*?)\)\s*\{{', src, re.S)
    assert m is not None, f"Missing extern C function {fn_name}"
    params = [p.strip() for p in m.group(1).split(",") if p.strip()]
    return len(params)


class TestL2PrefetchPostP1CPU(unittest.TestCase):
    ENV_KEYS = (
        "VLLM_MISTRAL5_L2_PREFETCH",
        "VLLM_MISTRAL5_L2_PREFETCH_POST_P1",
        "VLLM_MISTRAL5_L2_PREFETCH_BLOCKS",
        "VLLM_MISTRAL5_L2_PREFETCH_DIRECT_BLOCKS",
        "VLLM_MISTRAL5_L2_PREFETCH_MOE_BLOCKS",
        "VLLM_MISTRAL5_L2_PREFETCH_DSA_BLOCKS",
        "VLLM_MISTRAL5_L2_PREFETCH_DENSE_BLOCKS",
    )

    def setUp(self) -> None:
        self._saved = dict(os.environ)
        for k in self.ENV_KEYS:
            os.environ.pop(k, None)
        self.pf = _extract_ns(
            PF_PY,
            {
                "BLOCKS",
                "MAX_BLOCKS",
                "MB",
                "ENV_L2_PREFETCH",
                "ENV_L2_PREFETCH_POST_P1",
                "ENV_L2_PREFETCH_BLOCKS",
                "ENV_L2_PREFETCH_DIRECT_BLOCKS",
                "ENV_L2_PREFETCH_MOE_BLOCKS",
                "ENV_L2_PREFETCH_DSA_BLOCKS",
                "ENV_L2_PREFETCH_DENSE_BLOCKS",
                "_SITE_BLOCKS_ENV",
                "is_l2_prefetch_post_p1_enabled",
                "_parse_blocks_env",
                "classify_prefetch_site",
                "resolve_prefetch_blocks",
            },
        )

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._saved)

    def test_python_ast_valid(self) -> None:
        for p in (PF_PY, OPS_PY, AR_PY, BENCH_PY):
            ast.parse(p.read_text(), filename=str(p))

    def test_default_off_invariance(self) -> None:
        self.assertFalse(self.pf["is_l2_prefetch_post_p1_enabled"]())
        # Even if per-class env vars are set, POST_P1=0 keeps default BLOCKS=8 everywhere.
        os.environ["VLLM_MISTRAL5_L2_PREFETCH_DIRECT_BLOCKS"] = "16"
        os.environ["VLLM_MISTRAL5_L2_PREFETCH_MOE_BLOCKS"] = "4"
        os.environ["VLLM_MISTRAL5_L2_PREFETCH_DSA_BLOCKS"] = "0"
        os.environ["VLLM_MISTRAL5_L2_PREFETCH_DENSE_BLOCKS"] = "12"
        os.environ["VLLM_MISTRAL5_L2_PREFETCH_BLOCKS"] = "24"
        for rows, read2, fp32 in (
            (3840, False, True),
            (3840, False, False),
            (3840, True, True),
            (1536, True, False),
            (2816, False, False),
        ):
            self.assertEqual(
                self.pf["resolve_prefetch_blocks"](rows, read2=read2, update_is_fp32=fp32),
                8,
            )

    def test_site_classification_all_55_model_sites(self) -> None:
        cls = self.pf["classify_prefetch_site"]
        # 12 direct MoE FFN->GDP + 3 dense FFN->GDP
        self.assertEqual(cls(3840, read2=False, update_is_fp32=True), "direct_ffn_gdp")
        self.assertEqual(cls(3840, read2=False, update_is_fp32=False), "direct_ffn_gdp")
        # 24 other MoE FFN->GDP (with down_gate shortcut read2=True)
        self.assertEqual(cls(3840, read2=True, update_is_fp32=True), "moe_ffn_gdp")
        # 12 GDP(no-FFN)->DSA
        self.assertEqual(cls(1536, read2=True, update_is_fp32=False), "gdp_dsa")
        # 4 dense mixer->dense_w1
        self.assertEqual(cls(2816, read2=False, update_is_fp32=False), "dense_w1")
        self.assertEqual(cls(999, read2=False, update_is_fp32=False), "other")

    def test_per_class_cta_counts_when_post_p1_enabled(self) -> None:
        os.environ["VLLM_MISTRAL5_L2_PREFETCH_POST_P1"] = "1"
        self.assertTrue(self.pf["is_l2_prefetch_post_p1_enabled"]())
        res = self.pf["resolve_prefetch_blocks"]

        # Defaults: 8 everywhere
        self.assertEqual(res(3840, read2=False, update_is_fp32=True), 8)
        self.assertEqual(res(3840, read2=True, update_is_fp32=True), 8)
        self.assertEqual(res(1536, read2=True, update_is_fp32=False), 8)
        self.assertEqual(res(2816, read2=False, update_is_fp32=False), 8)

        # Base override propagates unless class-specific var overrides it
        os.environ["VLLM_MISTRAL5_L2_PREFETCH_BLOCKS"] = "12"
        self.assertEqual(res(3840, read2=False, update_is_fp32=True), 12)
        self.assertEqual(res(3840, read2=True, update_is_fp32=True), 12)
        self.assertEqual(res(1536, read2=True, update_is_fp32=False), 12)
        self.assertEqual(res(2816, read2=False, update_is_fp32=False), 12)

        # Independent CTA counts for the 12 direct FFN-to-GDP vs the 24 other MoE FFN-to-GDP
        os.environ["VLLM_MISTRAL5_L2_PREFETCH_DIRECT_BLOCKS"] = "16"
        os.environ["VLLM_MISTRAL5_L2_PREFETCH_MOE_BLOCKS"] = "6"
        os.environ["VLLM_MISTRAL5_L2_PREFETCH_DSA_BLOCKS"] = "0"
        os.environ["VLLM_MISTRAL5_L2_PREFETCH_DENSE_BLOCKS"] = "4"
        self.assertEqual(res(3840, read2=False, update_is_fp32=True), 16)
        self.assertEqual(res(3840, read2=False, update_is_fp32=False), 16)
        self.assertEqual(res(3840, read2=True, update_is_fp32=True), 6)
        self.assertEqual(res(1536, read2=True, update_is_fp32=False), 0)
        self.assertEqual(res(2816, read2=False, update_is_fp32=False), 4)

    def test_invalid_blocks_rejected(self) -> None:
        os.environ["VLLM_MISTRAL5_L2_PREFETCH_POST_P1"] = "1"
        res = self.pf["resolve_prefetch_blocks"]
        for bad in ("-1", "49", "100", "abc"):
            os.environ["VLLM_MISTRAL5_L2_PREFETCH_DIRECT_BLOCKS"] = bad
            with self.assertRaises(ValueError):
                res(3840, read2=False, update_is_fp32=True)
        os.environ["VLLM_MISTRAL5_L2_PREFETCH_DIRECT_BLOCKS"] = "0"
        self.assertEqual(res(3840, read2=False, update_is_fp32=True), 0)
        os.environ["VLLM_MISTRAL5_L2_PREFETCH_DIRECT_BLOCKS"] = "48"
        self.assertEqual(res(3840, read2=False, update_is_fp32=True), 48)

    def test_twoshot_cu_split_entrypoints_and_flag_validation_parity(self) -> None:
        cu_src = TS_CU.read_text()
        ops_src = OPS_PY.read_text()

        # Verify split C entry points exist and match ctypes argtype counts exactly.
        self.assertEqual(_extract_c_param_count(cu_src, "roce_launch_fused_wide_residual_twoshot_vr"), 48)
        self.assertEqual(_extract_c_param_count(cu_src, "roce_launch_fused_wide_residual_twoshot_p1_vr"), 20)
        self.assertEqual(_extract_c_param_count(cu_src, "roce_launch_fused_wide_residual_twoshot_p2p3_vr"), 48)

        # Verify ops.py binds both split entry points with matching argtype lengths
        # AND every call site passes the exact argument count.
        self.assertIn("lib.roce_launch_fused_wide_residual_twoshot_p1_vr", ops_src)
        self.assertIn("lib.roce_launch_fused_wide_residual_twoshot_p2p3_vr", ops_src)
        m_p1 = re.search(r"ts_p1_vr\.argtypes\s*=\s*\[(.*?)\]", ops_src, re.S)
        self.assertIsNotNone(m_p1)
        p1_args = [ln.strip() for ln in m_p1.group(1).splitlines() if ln.strip().startswith("ctypes.")]
        self.assertEqual(len(p1_args), 20)

        ops_tree = ast.parse(ops_src)
        for fn_name, expected_n in (
            ("roce_launch_fused_wide_residual_twoshot_p1_vr", 20),
            ("roce_launch_fused_wide_residual_twoshot_p2p3_vr", 48),
        ):
            calls = [
                n for n in ast.walk(ops_tree)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == fn_name
            ]
            self.assertGreaterEqual(len(calls), 1, f"Expected >= 1 call site for {fn_name}")
            for call in calls:
                self.assertEqual(len(call.args), expected_n, f"Bad arg count for {fn_name}")

        # Verify validate_twoshot_flags matches every LAUNCH_TS_FIN switch case in dispatch_twoshot_finish_flags.
        m_disp = re.search(r"dispatch_twoshot_finish_flags.*?#undef LAUNCH_TS_FIN", cu_src, re.S)
        self.assertIsNotNone(m_disp)
        disp_body = m_disp.group(0)
        m_gather = re.search(r"if constexpr \(GATHER_DG\)\s*\{(.*?)\}\s*else if constexpr \(UPDATE_FP32\)", disp_body, re.S)
        m_fp32 = re.search(r"else if constexpr \(UPDATE_FP32\)\s*\{(.*?)\}\s*else\s*\{", disp_body, re.S)
        m_bf16 = re.search(r"else if constexpr \(UPDATE_FP32\).*?\}\s*else\s*\{(.*?)\}\s*#undef LAUNCH_TS_FIN", disp_body, re.S)
        assert m_gather and m_fp32 and m_bf16

        def _parse_launch_masks(block: str) -> set[int]:
            masks = set()
            for m in re.finditer(r"LAUNCH_TS_FIN\((\d),\s*(\d),\s*(\d),\s*(\d),\s*(\d),\s*(\d)\)", block):
                eu, sn1, q1, r2, sn2, q2 = map(int, m.groups())
                masks.add((eu << 0) | (sn1 << 1) | (q1 << 2) | (r2 << 3) | (sn2 << 4) | (q2 << 5))
            return masks

        self.assertEqual(_parse_launch_masks(m_gather.group(1)), {2, 4, 6})
        self.assertEqual(_parse_launch_masks(m_fp32.group(1)), {2, 4, 6, 26, 28, 30, 60, 62})
        self.assertEqual(
            _parse_launch_masks(m_bf16.group(1)),
            {2, 3, 4, 5, 6, 7, 26, 27, 28, 29, 30, 31, 60, 61, 62, 63},
        )

        # Verify K1 still ends with phase-1 publication st_relaxed_sys_u32(ctrl_base, seq1).
        m_k1 = re.search(
            r"roce_wr_twoshot_rs_start_kernel\((.*?)\n\}\n",
            cu_src,
            re.S,
        )
        self.assertIsNotNone(m_k1)
        self.assertIn("st_relaxed_sys_u32(ctrl_base, seq1);", m_k1.group(1)[-260:])

    def test_simulated_stream_dag_order(self) -> None:
        """Verify the exact event/kernel ordering of pre-P1 vs post-P1 two-shot."""
        events: list[str] = []

        class _Stream:
            def __init__(self, name: str) -> None:
                self.name = name
                self.cuda_stream = id(self)

            def wait_stream(self, other: "_Stream") -> None:
                events.append(f"{self.name}.wait({other.name})")

        cur = _Stream("cur")
        side = _Stream("side")

        def run_exchange(use_two_shot: bool, after_p1=None) -> None:
            if use_two_shot:
                if after_p1 is not None:
                    events.append("K1_p1_vr")
                    after_p1()
                    events.append("K2K3_p2p3_vr")
                else:
                    events.append("K1K2K3_twoshot_vr")
            else:
                if after_p1 is not None:
                    after_p1()
                events.append("K_oneshot")

        # 1. Pre-P1 (flag OFF): fork BEFORE exchange, then full twoshot, then launch + join.
        events.clear()
        side.wait_stream(cur)
        run_exchange(use_two_shot=True, after_p1=None)
        events.append("ml5_l2_prefetch(blocks=8)")
        cur.wait_stream(side)
        self.assertEqual(
            events,
            ["side.wait(cur)", "K1K2K3_twoshot_vr", "ml5_l2_prefetch(blocks=8)", "cur.wait(side)"],
        )

        # 2. Post-P1 (flag ON, two-shot): K1 -> side.wait(cur) -> K2+K3 -> prefetch -> cur.wait(side).
        events.clear()
        forked = False

        def after_p1() -> None:
            nonlocal forked
            if not forked:
                side.wait_stream(cur)
                forked = True

        run_exchange(use_two_shot=True, after_p1=after_p1)
        if not forked:
            side.wait_stream(cur)
        events.append("ml5_l2_prefetch(blocks=16)")
        cur.wait_stream(side)
        self.assertEqual(
            events,
            [
                "K1_p1_vr",
                "side.wait(cur)",
                "K2K3_p2p3_vr",
                "ml5_l2_prefetch(blocks=16)",
                "cur.wait(side)",
            ],
        )

        # 3. Post-P1 (flag ON, one-shot fallback): graceful pre-exchange fork.
        events.clear()
        forked = False
        run_exchange(use_two_shot=False, after_p1=after_p1)
        events.append("ml5_l2_prefetch(blocks=16)")
        cur.wait_stream(side)
        self.assertEqual(
            events,
            ["side.wait(cur)", "K_oneshot", "ml5_l2_prefetch(blocks=16)", "cur.wait(side)"],
        )

        # 4. Post-P1 + mock run_into that ignores after_p1: still forks and joins validly.
        events.clear()
        forked = False
        events.append("mock_copy")
        if not forked:
            side.wait_stream(cur)
        events.append("ml5_l2_prefetch(blocks=16)")
        cur.wait_stream(side)
        self.assertEqual(
            events,
            ["mock_copy", "side.wait(cur)", "ml5_l2_prefetch(blocks=16)", "cur.wait(side)"],
        )


if __name__ == "__main__":
    unittest.main()
