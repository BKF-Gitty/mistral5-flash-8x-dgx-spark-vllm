# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for VLLM_MISTRAL5_SPARSE_MQA_COALESCED_K=1.

Runs without GPU, PyTorch, or pytest (stdlib only):
    python3 tests/test_sparse_mqa_coalesced_k_cpu.py
"""

from __future__ import annotations

import ast
import os
import pathlib
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
TRITON_PATH = (
    REPO_ROOT
    / "overlay/vllm/models/mistral/mistral_large5/nvidia/sparse_mqa_triton.py"
)


def _load_helpers() -> dict[str, object]:
    src = TRITON_PATH.read_text()
    tree = ast.parse(src, filename=str(TRITON_PATH))
    keep = {
        "_BLOCK_N",
        "_PREFILL_COALESCED_MIN_TOKENS",
        "ENV_SPARSE_MQA_COALESCED_K",
        "ENV_SPARSE_MQA_BLOCK_N",
        "ENV_SPARSE_MQA_NUM_STAGES",
        "_FALSY",
        "is_sparse_mqa_coalesced_k_enabled",
        "sparse_mqa_block_n",
        "sparse_mqa_num_stages",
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
    exec(compile(mod_ast, str(TRITON_PATH), "exec"), ns)
    return ns


class TestSparseMqaCoalescedKCPU(unittest.TestCase):
    def test_env_defaults_and_block_n_validation(self) -> None:
        h = _load_helpers()
        k_env = h["ENV_SPARSE_MQA_COALESCED_K"]
        bn_env = h["ENV_SPARSE_MQA_BLOCK_N"]
        ns_env = h["ENV_SPARSE_MQA_NUM_STAGES"]
        prev_k = os.environ.pop(k_env, None)
        prev_bn = os.environ.pop(bn_env, None)
        prev_ns = os.environ.pop(ns_env, None)
        try:
            self.assertFalse(h["is_sparse_mqa_coalesced_k_enabled"]())
            self.assertEqual(h["sparse_mqa_block_n"](False, s_q=8000), 64)
            self.assertEqual(h["sparse_mqa_num_stages"](False, s_q=8000), 2)
            # Flag ON: prefill BF16 (s_q >= 64) selects BN=32, ns=4; decode keeps BN=64, ns=2
            self.assertEqual(h["sparse_mqa_block_n"](True, is_fp8=False, s_q=8000), 32)
            self.assertEqual(h["sparse_mqa_num_stages"](True, is_fp8=False, s_q=8000), 4)
            self.assertEqual(h["sparse_mqa_block_n"](True, is_fp8=False, s_q=5), 64)
            self.assertEqual(h["sparse_mqa_num_stages"](True, is_fp8=False, s_q=5), 2)
            self.assertEqual(h["sparse_mqa_block_n"](True, is_fp8=True, s_q=8000), 64)

            os.environ[k_env] = "1"
            os.environ[bn_env] = "64"
            os.environ[ns_env] = "3"
            self.assertTrue(h["is_sparse_mqa_coalesced_k_enabled"]())
            self.assertEqual(h["sparse_mqa_block_n"](True, s_q=8000), 64)
            self.assertEqual(h["sparse_mqa_num_stages"](True, s_q=8000), 3)
            # Flag OFF ignores overrides
            self.assertEqual(h["sparse_mqa_block_n"](False, s_q=8000), 64)
            self.assertEqual(h["sparse_mqa_num_stages"](False, s_q=8000), 2)

            os.environ[bn_env] = "48"
            with self.assertRaises(ValueError):
                h["sparse_mqa_block_n"](True, s_q=8000)
        finally:
            if prev_k is None:
                os.environ.pop(k_env, None)
            else:
                os.environ[k_env] = prev_k
            if prev_bn is None:
                os.environ.pop(bn_env, None)
            else:
                os.environ[bn_env] = prev_bn
            if prev_ns is None:
                os.environ.pop(ns_env, None)
            else:
                os.environ[ns_env] = prev_ns

    def test_kernel_structure_and_coalesced_layout(self) -> None:
        src = TRITON_PATH.read_text()
        ast.parse(src)
        # Coalesced [BLOCK_N, HEAD_DIM] K load + tl.trans(k) and L2 cache hints
        self.assertIn("COALESCED_K: tl.constexpr", src)
        self.assertIn("tl.dot(q, tl.trans(k))", src)
        self.assertIn("tl.dot(q0, tl.trans(k0))", src)
        self.assertIn('eviction_policy="evict_first"', src)
        self.assertIn('eviction_policy="evict_last"', src)
        # Strictly prefill-only gating so decode CUDA graphs (s_q < 64) are untouched
        self.assertIn(
            "is_sparse_mqa_coalesced_k_enabled() and s_q >= _PREFILL_COALESCED_MIN_TOKENS",
            src,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
