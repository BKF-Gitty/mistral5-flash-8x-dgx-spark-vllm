# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for VLLM_MISTRAL5_PREFILL_MOE_COMM_OVERLAP=1.

Runs without GPU, PyTorch, or pytest (stdlib only):
    python3 tests/test_prefill_moe_comm_overlap_cpu.py
"""

from __future__ import annotations

import ast
import os
import pathlib
import types
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
MOD_PATH = (
    REPO_ROOT
    / "overlay/vllm/models/mistral/mistral_large5/nvidia/prefill_moe_comm_overlap.py"
)
MODEL_PATH = REPO_ROOT / "overlay/vllm/models/mistral/mistral_large5/nvidia/model.py"
HUMMING_PATH = (
    REPO_ROOT / "overlay/vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py"
)


def _load_pure_helpers() -> dict[str, object]:
    src = MOD_PATH.read_text()
    tree = ast.parse(src, filename=str(MOD_PATH))
    keep_names = {
        "ENV_PREFILL_MOE_COMM_OVERLAP",
        "ENV_PREFILL_MOE_COMM_OVERLAP_MIN_TOKENS",
        "DEFAULT_PREFILL_MOE_COMM_OVERLAP_MIN_TOKENS",
        "_FALSY",
        "_env_flag",
        "is_prefill_moe_comm_overlap_enabled",
        "prefill_moe_comm_overlap_min_tokens",
        "_tuning_config_uses_stream_k",
        "humming_uses_stream_k",
    }
    selected: list[ast.stmt] = [ast.Import(names=[ast.alias(name="os")])]
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(t in keep_names for t in targets):
                selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in keep_names:
            selected.append(node)
    mod_ast = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod_ast)
    ns: dict[str, object] = {}
    exec(compile(mod_ast, str(MOD_PATH), "exec"), ns)
    return ns


def _make_mock_runner(
    *,
    top_k: int = 10,
    is_monolithic: bool = False,
    w13_cfg: object = None,
    w2_cfg: object = None,
) -> object:
    fused = types.SimpleNamespace(
        w13_tuning_config=w13_cfg,
        w2_tuning_config=w2_cfg,
    )
    mk = types.SimpleNamespace(fused_experts=fused)
    qm = types.SimpleNamespace(is_monolithic=is_monolithic, moe_kernel=mk)
    re = types.SimpleNamespace(quant_method=qm)
    cfg = types.SimpleNamespace(experts_per_token=top_k)
    return types.SimpleNamespace(moe_config=cfg, routed_experts=re)


class TestPrefillMoECommOverlapCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.h = _load_pure_helpers()

    def test_env_defaults(self) -> None:
        env_key = self.h["ENV_PREFILL_MOE_COMM_OVERLAP"]
        min_key = self.h["ENV_PREFILL_MOE_COMM_OVERLAP_MIN_TOKENS"]
        prev_e = os.environ.pop(env_key, None)
        prev_m = os.environ.pop(min_key, None)
        try:
            self.assertFalse(self.h["is_prefill_moe_comm_overlap_enabled"]())
            self.assertEqual(self.h["prefill_moe_comm_overlap_min_tokens"](), 1024)
            os.environ[env_key] = "1"
            os.environ[min_key] = "2048"
            self.assertTrue(self.h["is_prefill_moe_comm_overlap_enabled"]())
            self.assertEqual(self.h["prefill_moe_comm_overlap_min_tokens"](), 2048)
        finally:
            if prev_e is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = prev_e
            if prev_m is None:
                os.environ.pop(min_key, None)
            else:
                os.environ[min_key] = prev_m

    def test_stream_k_safety_gating(self) -> None:
        # Realistic SM121 ML5 Humming heuristic intervals (E=512, top_k=10):
        # tokens_per_expert < 43.2 => valid_shape_m <= 22112 uses Stream-K;
        # valid_shape_m > 22112 uses data-parallel (use_stream_k=False).
        intervals = [
            [0, 4096, {"block_shape": (8, 128, 64), "use_stream_k": True}],
            [4096, 8192, {"block_shape": (16, 128, 64), "use_stream_k": True}],
            [8192, 16384, {"block_shape": (32, 128, 64), "use_stream_k": True}],
            [16384, 22144, {"block_shape": (48, 128, 64), "use_stream_k": True}],
            [22144, 1 << 30, {"block_shape": (64, 128, 64), "use_stream_k": False}],
        ]
        runner = _make_mock_runner(top_k=10, w13_cfg=intervals, w2_cfg=intervals)
        uses_sk = self.h["humming_uses_stream_k"]

        # Small/tail batches hit Stream-K -> MUST return True (no Humming overlap)
        for m in (0, 1, 16, 204, 1024, 1594, 2048, 2214):
            self.assertTrue(uses_sk(runner, m), f"Expected Stream-K=True at M={m}")
        # Prefill chunks >= 2215 (including 3916, 4480, 8000, 8192) -> safe!
        for m in (2215, 2560, 3916, 4480, 8000, 8192, 16384):
            self.assertFalse(uses_sk(runner, m), f"Expected Stream-K=False at M={m}")

        # Asymmetric: if w2 uses Stream-K even when w13 doesn't -> MUST return True
        w2_sk = [[0, 1 << 30, {"use_stream_k": True}]]
        runner_asym = _make_mock_runner(top_k=10, w13_cfg=intervals, w2_cfg=w2_sk)
        self.assertTrue(uses_sk(runner_asym, 8192))

        # Monolithic or missing configs -> conservative True
        self.assertTrue(
            uses_sk(
                _make_mock_runner(
                    top_k=10, is_monolithic=True, w13_cfg=intervals, w2_cfg=intervals
                ),
                8192,
            )
        )
        self.assertTrue(uses_sk(_make_mock_runner(top_k=10, w13_cfg=None, w2_cfg=intervals), 8192))

    def test_nccl_first_ordering_and_wiring(self) -> None:
        mod_src = MOD_PATH.read_text()
        model_src = MODEL_PATH.read_text()
        ast.parse(mod_src)
        ast.parse(model_src)

        # Verify model.py wires both combined SP+overlap and standalone overlap.
        self.assertIn("can_run_prefill_moe_comm_overlap", model_src)
        self.assertIn("sp_moe_comm_overlap_step", model_src)
        self.assertIn("forward_prefill_moe_comm_overlap", model_src)

        # Verify NCCL-first ordering in BOTH sp_moe_comm_overlap_step and
        # forward_prefill_moe_comm_overlap: mixer collective is enqueued BEFORE
        # entering `with torch.cuda.stream(side):`.
        sp_fn_start = mod_src.index("def sp_moe_comm_overlap_step")
        sp_fn_end = mod_src.index("def _run_mixer_standalone")
        sp_body = mod_src[sp_fn_start:sp_fn_end]
        rs_pos = sp_body.index("mixer_local = sp_reduce_scatter_dim0(mixer_partial")
        # Find the SECOND occurrence (inside the overlapped path after ev_fork)
        rs_pos2 = sp_body.index(
            "mixer_local = sp_reduce_scatter_dim0(mixer_partial", rs_pos + 1
        )
        side_pos = sp_body.index("with torch.cuda.stream(side):")
        self.assertLess(
            rs_pos2,
            side_pos,
            "SP overlap must enqueue RS(mixer_partial) BEFORE launching side stream",
        )

        st_body = mod_src[mod_src.index("def forward_prefill_moe_comm_overlap") :]
        ar1_pos = st_body.index("mixer_reduced = tensor_model_parallel_all_reduce")
        side1_pos = st_body.index("with torch.cuda.stream(side):")
        self.assertLess(
            ar1_pos,
            side1_pos,
            "Standalone overlap must enqueue AR(mixer_partial) BEFORE side stream",
        )
        ar2_pos = st_body.index("shared_reduced = tensor_model_parallel_all_reduce")
        side2_pos = st_body.index("with torch.cuda.stream(side):", side1_pos + 1)
        self.assertLess(
            ar2_pos,
            side2_pos,
            "Standalone overlap Phase 2 must enqueue AR(shared_partial) BEFORE side stream",
        )

    def test_humming_prefill_no_stream_k_unlocks_w13_overlap(self) -> None:
        """Verify _disable_large_m_stream_k rewrites w13 (K=1536) large-M
        intervals while leaving decode/small-M Stream-K untouched."""
        src = HUMMING_PATH.read_text()
        tree = ast.parse(src, filename=str(HUMMING_PATH))
        keep = {
            "_FALSY_ENV",
            "ENV_HUMMING_PREFILL_NO_STREAM_K",
            "ENV_HUMMING_PREFILL_NUM_SMS",
            "_is_humming_prefill_no_stream_k_enabled",
            "_humming_prefill_num_sms_policy",
            "_disable_large_m_stream_k",
        }
        selected: list[ast.stmt] = [ast.Import(names=[ast.alias(name="os")])]
        for node in tree.body:
            if isinstance(node, ast.Assign):
                targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
                if any(t in keep for t in targets):
                    selected.append(node)
            elif isinstance(node, ast.FunctionDef) and node.name in keep:
                selected.append(node)
        mod_ast = ast.Module(body=selected, type_ignores=[])
        ast.fix_missing_locations(mod_ast)
        ns: dict[str, object] = {}
        exec(compile(mod_ast, str(HUMMING_PATH), "exec"), ns)

        # Actual ML5 TP8 w13 shape (K=1536 > 1024): base heuristic leaves
        # use_stream_k=True even on block_m=64 for [22144, 1<<30]!
        w13_raw = [
            [0, 4096, {"block_shape": (8, 128, 64), "use_stream_k": True, "num_sms": 48}],
            [4096, 22144, {"block_shape": (48, 128, 64), "use_stream_k": True, "num_sms": 48}],
            [22144, 1 << 30, {"block_shape": (64, 128, 64), "use_stream_k": True, "num_sms": 48}],
        ]
        # w2 (K=448 <= 1024): already use_stream_k=False at block_m=64
        w2_raw = [
            [0, 22144, {"block_shape": (48, 128, 64), "use_stream_k": True, "num_sms": 48}],
            [22144, 1 << 30, {"block_shape": (64, 256, 64), "use_stream_k": False, "num_sms": 48}],
        ]
        uses_sk = self.h["humming_uses_stream_k"]

        # Without the rewrite, humming_uses_stream_k safely detects w13 Stream-K!
        runner_raw = _make_mock_runner(top_k=10, w13_cfg=w13_raw, w2_cfg=w2_raw)
        self.assertTrue(uses_sk(runner_raw, 8000))

        # With _disable_large_m_stream_k(min_shape_m=22528), straddling interval
        # splits cleanly: decode/tail M<=2252 keep Stream-K; M>=2253 unlock overlap!
        w13_opt = ns["_disable_large_m_stream_k"](w13_raw, 22528)
        w2_opt = ns["_disable_large_m_stream_k"](w2_raw, 22528)
        runner_opt = _make_mock_runner(top_k=10, w13_cfg=w13_opt, w2_cfg=w2_opt)
        self.assertTrue(uses_sk(runner_opt, 1))
        self.assertTrue(uses_sk(runner_opt, 1594))
        self.assertTrue(uses_sk(runner_opt, 2252))
        self.assertFalse(uses_sk(runner_opt, 2253))
        self.assertFalse(uses_sk(runner_opt, 3916))
        self.assertFalse(uses_sk(runner_opt, 8000))
        self.assertFalse(uses_sk(runner_opt, 8192))

        # SM partitioning: reserve_sms=4 caps BOTH w13 and w2 large-M intervals to 44 SMs
        # while keeping decode/small-M untouched at 48 SMs!
        w13_part = ns["_disable_large_m_stream_k"](w13_raw, 22528, reserve_sms=4)
        w2_part = ns["_disable_large_m_stream_k"](w2_raw, 22528, reserve_sms=4)
        self.assertEqual(w13_part[0][2]["num_sms"], 48)
        self.assertEqual(w13_part[-1][2]["num_sms"], 44)
        self.assertEqual(w2_part[-2][2]["num_sms"], 48)
        self.assertEqual(w2_part[-1][2]["num_sms"], 44)

        # Default OFF when neither flag is set; ON when PREFILL_MOE_COMM_OVERLAP=1
        keys = (
            "VLLM_MISTRAL5_HUMMING_PREFILL_NO_STREAM_K",
            "VLLM_MISTRAL5_HUMMING_PREFILL_NUM_SMS",
            "VLLM_MISTRAL5_PREFILL_MOE_COMM_OVERLAP",
            "NCCL_MAX_NCHANNELS",
        )
        saved = {k: os.environ.pop(k, None) for k in keys}
        try:
            self.assertFalse(ns["_is_humming_prefill_no_stream_k_enabled"]())
            self.assertEqual(ns["_humming_prefill_num_sms_policy"](), (None, 0))
            os.environ["VLLM_MISTRAL5_PREFILL_MOE_COMM_OVERLAP"] = "1"
            self.assertTrue(ns["_is_humming_prefill_no_stream_k_enabled"]())
            os.environ["NCCL_MAX_NCHANNELS"] = "4"
            self.assertEqual(ns["_humming_prefill_num_sms_policy"](), (None, 4))
            os.environ["VLLM_MISTRAL5_HUMMING_PREFILL_NUM_SMS"] = "40"
            self.assertEqual(ns["_humming_prefill_num_sms_policy"](), (40, 0))
            os.environ["VLLM_MISTRAL5_HUMMING_PREFILL_NO_STREAM_K"] = "0"
            self.assertFalse(ns["_is_humming_prefill_no_stream_k_enabled"]())
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


if __name__ == "__main__":
    unittest.main(verbosity=2)
