# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for VLLM_MISTRAL5_INDEXER_PREFILL_OPT=1.

Runs without GPU, PyTorch, or pytest (stdlib only):
    python3 tests/test_indexer_prefill_opt_cpu.py
"""

from __future__ import annotations

import ast
import os
import pathlib
import random
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
INDEXER_PATH = (
    REPO_ROOT / "overlay/vllm/models/mistral/mistral_large5/nvidia/indexer.py"
)
SPARSE_INDEXER_PATH = (
    REPO_ROOT / "overlay/vllm/model_executor/layers/sparse_attn_indexer.py"
)


def _pack_i32_to_i16(val: int) -> int:
    """Reference int32 -> int16 two's complement truncation."""
    low16 = val & 0xFFFF
    return low16 - 65536 if low16 >= 32768 else low16


def _unpack_i16_to_i32(val: int) -> int:
    """Reference inverse of _pack_i32_to_i16 on {-1} U [0, 65534]."""
    if val == -1:
        return -1
    return val & 0xFFFF


def _load_env_helpers(path: pathlib.Path, keep_names: set[str]) -> dict[str, object]:
    src = path.read_text()
    tree = ast.parse(src, filename=str(path))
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
    exec(compile(mod_ast, str(path), "exec"), ns)
    return ns


class TestIndexerPrefillOptCPU(unittest.TestCase):
    def test_env_flag_defaults_and_min_seqlen(self) -> None:
        idx_h = _load_env_helpers(
            INDEXER_PATH,
            {
                "ENV_INDEXER_PREFILL_OPT",
                "ENV_INDEXER_WQB_SPLIT_MAX_TOKENS",
                "DEFAULT_INDEXER_WQB_SPLIT_MAX_TOKENS",
                "is_indexer_prefill_opt_enabled",
                "indexer_wqb_split_max_tokens",
            },
        )
        sp_h = _load_env_helpers(
            SPARSE_INDEXER_PATH,
            {
                "_FALSY_ENV",
                "_ENV_INDEXER_PREFILL_OPT",
                "_ENV_INDEXER_ROW_SPLIT_MIN_SEQLEN",
                "_is_indexer_prefill_opt_enabled",
                "_indexer_row_split_min_seqlen",
            },
        )
        keys = (
            "VLLM_MISTRAL5_INDEXER_PREFILL_OPT",
            "VLLM_MISTRAL5_INDEXER_WQB_SPLIT_MAX_TOKENS",
            "VLLM_MISTRAL5_INDEXER_ROW_SPLIT_MIN_SEQLEN",
        )
        saved = {k: os.environ.pop(k, None) for k in keys}
        try:
            self.assertFalse(idx_h["is_indexer_prefill_opt_enabled"]())
            self.assertEqual(idx_h["indexer_wqb_split_max_tokens"](), 32)
            self.assertEqual(sp_h["_indexer_row_split_min_seqlen"](), 16384)

            os.environ["VLLM_MISTRAL5_INDEXER_PREFILL_OPT"] = "1"
            self.assertTrue(idx_h["is_indexer_prefill_opt_enabled"]())
            self.assertEqual(sp_h["_indexer_row_split_min_seqlen"](), 12000)

            os.environ["VLLM_MISTRAL5_INDEXER_ROW_SPLIT_MIN_SEQLEN"] = "8000"
            self.assertEqual(sp_h["_indexer_row_split_min_seqlen"](), 8000)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_pack16_bit_exact_exhaustive(self) -> None:
        """Exhaustively verify all valid indices in {-1} U [0, 65534]."""
        self.assertEqual(_unpack_i16_to_i32(_pack_i32_to_i16(-1)), -1)
        for v in range(0, 65535):
            packed = _pack_i32_to_i16(v)
            self.assertGreaterEqual(packed, -32768)
            self.assertLessEqual(packed, 32767)
            self.assertNotEqual(packed, -1, f"value {v} collided with -1 sentinel")
            self.assertEqual(_unpack_i16_to_i32(packed), v)

    def test_interleaved_row_split_exact_order_and_causal_balance(self) -> None:
        """Simulate TP4 and TP8 interleaved split on aligned and unaligned sizes."""
        rng = random.Random(123)
        for tp in (4, 8):
            for group_rows in (19, 204, 1594, 3916, 4480, 8000, 8192):
                # Synthetic per-row topk lists (K=4 for fast test)
                topk = 4
                expected = [
                    [rng.randint(-1, 65534) for _ in range(topk)]
                    for _ in range(group_rows)
                ]
                per_rank = (group_rows + tp - 1) // tp
                shards = []
                rank_causal_work = []
                for r in range(tp):
                    my_rows = list(range(r, group_rows, tp))
                    # Causal key count on chunk 0 (row i attends i+1 keys)
                    rank_causal_work.append(sum(i + 1 for i in my_rows))
                    buf = [[-1] * topk for _ in range(per_rank)]
                    for idx, orig_row in enumerate(my_rows):
                        buf[idx] = [_pack_i32_to_i16(x) for x in expected[orig_row]]
                    shards.append(buf)

                # Dim-0 AllGather -> [tp, per_rank, topk] -> transpose(0,1) -> reshape
                uninterleaved = []
                for local_i in range(per_rank):
                    for r in range(tp):
                        uninterleaved.append(
                            [_unpack_i16_to_i32(x) for x in shards[r][local_i]]
                        )
                recovered = uninterleaved[:group_rows]
                self.assertEqual(recovered, expected)

                # Verify causal balance on large chunks (vs ~1.875x contiguous skew!)
                if group_rows >= 1000:
                    ratio = max(rank_causal_work) / min(rank_causal_work)
                    self.assertLess(ratio, 1.02, f"Imbalance {ratio} at M={group_rows}")

    def test_524k_long_context_stays_int32(self) -> None:
        src = SPARSE_INDEXER_PATH.read_text()
        idx_src = INDEXER_PATH.read_text()
        ast.parse(src)
        ast.parse(idx_src)
        self.assertIn("_INDEXER_PACK16_MAX_SEQLEN = 65534", src)
        self.assertIn("first.max_seqlen_k <= _INDEXER_PACK16_MAX_SEQLEN", src)
        self.assertIn("_warmup_prefill_topk_triton_kernels", src)
        # Hybrid BF16 wq_b must inspect wq_b.quant_method (UnquantizedLinearMethod),
        # NOT vllm_config.quant_config is None (which is False on XE due to MXFP4 experts).
        self.assertNotIn("and vllm_config.quant_config is None", idx_src)
        self.assertIn("isinstance(rep.quant_method, UnquantizedLinearMethod)", idx_src)
        self.assertIn(
            "isinstance(self.wq_b.quant_method, UnquantizedLinearMethod)", idx_src
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
