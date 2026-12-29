# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for VLLM_MISTRAL5_GDP_FLA_CHECKPOINTS=1.

Runs without GPU, PyTorch, or pytest (stdlib only):
    python3 tests/test_gdp_fla_checkpoints_cpu.py
"""

from __future__ import annotations

import ast
import os
import pathlib
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
GDP_PATH = REPO_ROOT / "overlay/vllm/models/mistral/mistral_large5/nvidia/gdp.py"


def _load_env_helper() -> dict[str, object]:
    src = GDP_PATH.read_text()
    tree = ast.parse(src, filename=str(GDP_PATH))
    keep = {
        "ENV_GDP_FLA_CHECKPOINTS",
        "_FALSY",
        "is_gdp_fla_checkpoints_enabled",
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
    exec(compile(mod_ast, str(GDP_PATH), "exec"), ns)
    return ns


def _schedule_chunks(prompt_len: int, max_batch: int, block_size: int, has_ckpt: bool) -> list[int]:
    """Model vLLM align-mode Mamba prefill chunking with vs without checkpoint export."""
    chunks: list[int] = []
    done = 0
    while done < prompt_len:
        rem = prompt_len - done
        if has_ckpt:
            # With checkpoint export, scheduler sends full max_batch (or full tail).
            step = min(max_batch, rem)
        else:
            # Without checkpoint export, align-mode stops at largest multiple of
            # block_size <= min(max_batch, rem) whenever >= block_size remains.
            cap = min(max_batch, rem)
            aligned = (cap // block_size) * block_size
            step = aligned if aligned > 0 else rem
        chunks.append(step)
        done += step
    return chunks


class TestGdpFlaCheckpointsCPU(unittest.TestCase):
    def test_env_flag_default_off(self) -> None:
        h = _load_env_helper()
        key = h["ENV_GDP_FLA_CHECKPOINTS"]
        prev = os.environ.pop(key, None)
        try:
            self.assertFalse(h["is_gdp_fla_checkpoints_enabled"]())
            os.environ[key] = "1"
            self.assertTrue(h["is_gdp_fla_checkpoints_enabled"]())
            os.environ[key] = "0"
            self.assertFalse(h["is_gdp_fla_checkpoints_enabled"]())
        finally:
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev

    def test_householder_step_alignment(self) -> None:
        """Every 64-token checkpoint offset expands to an exact multiple of FLA_CHUNK_SIZE=64."""
        fla_chunk = 64
        mamba_block = 320
        self.assertEqual(mamba_block % fla_chunk, 0)
        for num_householder in (1, 2, 3, 4):
            for blocks in (0, 1, 5, 14, 25, 128):
                tok_offset = blocks * mamba_block
                step_offset = tok_offset * num_householder
                self.assertEqual(step_offset % fla_chunk, 0)

    def test_chunk_schedule_eliminates_tail_split(self) -> None:
        """Reproduce xe-prefill.sqlite 37K chunks (8000x4+4480+204) and 10K chunks
        and verify checkpoint export eliminates the extra <320-token pass."""
        # 37K prompt from xe-prefill.sqlite: 36,684 tokens
        off_37k = _schedule_chunks(36684, max_batch=8192, block_size=320, has_ckpt=False)
        on_37k = _schedule_chunks(36684, max_batch=8192, block_size=320, has_ckpt=True)
        self.assertEqual(off_37k, [8000, 8000, 8000, 8000, 4480, 204])
        self.assertEqual(on_37k, [8192, 8192, 8192, 8192, 3916])
        self.assertEqual(len(off_37k) - len(on_37k), 1)

        # 10K prompt: 9,786 tokens
        off_10k = _schedule_chunks(9786, max_batch=8192, block_size=320, has_ckpt=False)
        on_10k = _schedule_chunks(9786, max_batch=8192, block_size=320, has_ckpt=True)
        self.assertEqual(off_10k, [8000, 1600, 186])
        self.assertEqual(on_10k, [8192, 1594])
        self.assertEqual(len(off_10k) - len(on_10k), 1)

    def test_syntax_and_wiring(self) -> None:
        src = GDP_PATH.read_text()
        ast.parse(src)
        self.assertIn("is_gdp_fla_checkpoints_enabled", src)
        self.assertIn("checkpoint_offsets * num_householder", src)
        self.assertIn("self._checkpoint_exporter.export", src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
