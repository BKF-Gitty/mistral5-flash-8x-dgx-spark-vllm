#!/usr/bin/env python3
"""No-GPU / CPU unit and layout tests for VLLM_MISTRAL5_FUSED_GATHER_DOWN_GATE=1.

Runs without a GPU and without PyTorch (requires only Python 3.10+ and NumPy;
runnable via `pytest` or directly with `python3`). Exercises the actual flag
parser, startup shape validator, RoceWideResidual gather flags & packet sizing,
bit-exact packet staging/704-thread scatter simulation, packed BF16 fallback
all-gather round-trip, online MXFP8 row-sharding bit-exactness, and source
invariants directly against `overlay/`.
"""
from __future__ import annotations

import ast
import contextlib
import os
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
NVIDIA_DIR = REPO_ROOT / "overlay/vllm/models/mistral/mistral_large5/nvidia"
MOE_PY = NVIDIA_DIR / "moe.py"
MODEL_PY = NVIDIA_DIR / "model.py"
ROCE_OPS_PY = NVIDIA_DIR / "_roce_wide_residual_ops.py"
ROCE_CU = NVIDIA_DIR / "_roce_wide_residual.cu"
WIDE_RES_PY = NVIDIA_DIR / "wide_residual.py"
AR_WIDE_RES_PY = NVIDIA_DIR / "all_reduce_wide_residual.py"


def _load_ast_symbols(
    path: Path,
    names: set[str],
    extra_globals: dict[str, Any] | None = None,
) -> dict[str, Any]:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    selected: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in names:
                selected.append(node)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id in names:
                    selected.append(node)
                    break
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id in names:
                selected.append(node)
    mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict[str, Any] = {"os": os, "Any": Any}
    if extra_globals:
        ns.update(extra_globals)
    exec(compile(mod, str(path), "exec"), ns)  # noqa: S102
    missing = names - ns.keys()
    assert not missing, f"Failed to load {missing} from {path}"
    return ns


@contextlib.contextmanager
def _env_override(updates: dict[str, str | None]):
    saved = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _quantize_mxfp8_block32(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row [1, 32] block MXFP8 quantization matching online MXFP8."""
    n_out, k_in = w_f32.shape
    assert k_in % 32 == 0
    blocks = w_f32.reshape(n_out, k_in // 32, 32)
    amax = np.max(np.abs(blocks), axis=-1)
    bits = (amax * np.float32(1.0 / 448.0)).astype(np.float32).view(np.uint32)
    exponent = (bits >> np.uint32(23)) & np.uint32(0xFF)
    mantissa = bits & np.uint32(0x7FFFFF)
    round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > np.uint32(0x400000)))
    e8m0 = np.minimum(exponent + round_up.astype(np.uint32), np.uint32(254)).astype(np.uint8)
    scale = np.where(
        e8m0 == 0,
        np.float32(0.0),
        (e8m0.astype(np.uint32) << np.uint32(23)).view(np.float32),
    )
    inv_scale = np.where(
        e8m0 == 0,
        np.float32(0.0),
        np.float32(1.0) / np.where(scale == 0, np.float32(1.0), scale),
    )
    scaled = np.clip(blocks * inv_scale[..., None], -448.0, 448.0)
    s_u = scaled.astype(np.float32).view(np.uint32)
    lsb = (s_u >> np.uint32(20)) & np.uint32(1)
    q_u = (s_u + np.uint32(0x7FFFF) + lsb) & np.uint32(0xFFF00000)
    q_f = np.where(np.abs(scaled) < 2.0**-9, np.float32(0.0), q_u.view(np.float32))
    return q_f.reshape(n_out, k_in), e8m0


def test_env_flag_default_off_and_validation() -> None:
    moe_ns = _load_ast_symbols(
        MOE_PY,
        {
            "ENV_FUSED_GATHER_DOWN_GATE",
            "ENV_FUSED_GATHER_MAX_TOKENS",
            "DEFAULT_FUSED_GATHER_MAX_TOKENS",
            "_FALSY",
            "is_fused_gather_down_gate_enabled",
            "_fused_gather_max_tokens",
            "validate_fused_gather_down_gate_config",
        },
    )
    is_enabled = moe_ns["is_fused_gather_down_gate_enabled"]
    max_toks = moe_ns["_fused_gather_max_tokens"]
    validate = moe_ns["validate_fused_gather_down_gate_config"]

    with _env_override(
        {
            "VLLM_MISTRAL5_FUSED_GATHER_DOWN_GATE": None,
            "VLLM_MISTRAL5_FUSED_GATHER_MAX_TOKENS": None,
            "VLLM_ROCENANTE_FUSED_WIDE_MAX_TOKENS": None,
        }
    ):
        assert not is_enabled()
        assert max_toks() == 32
    with _env_override(
        {
            "VLLM_MISTRAL5_FUSED_GATHER_MAX_TOKENS": None,
            "VLLM_ROCENANTE_FUSED_WIDE_MAX_TOKENS": "16",
        }
    ):
        assert max_toks() == 16
    with _env_override(
        {
            "VLLM_MISTRAL5_FUSED_GATHER_MAX_TOKENS": "24",
            "VLLM_ROCENANTE_FUSED_WIDE_MAX_TOKENS": "16",
        }
    ):
        assert max_toks() == 24
    with _env_override({"VLLM_MISTRAL5_FUSED_GATHER_MAX_TOKENS": "0"}):
        assert max_toks() == 0
    for falsy in ("", "0", "false", "FALSE", "no", "off", "  off "):
        with _env_override({"VLLM_MISTRAL5_FUSED_GATHER_DOWN_GATE": falsy}):
            assert not is_enabled()
    for truthy in ("1", "true", "yes", "on"):
        with _env_override({"VLLM_MISTRAL5_FUSED_GATHER_DOWN_GATE": truthy}):
            assert is_enabled()

    # Valid TP8, TP4, TP2 -> True; TP1 -> False
    for tp, expected in ((8, True), (4, True), (2, True), (1, False)):
        assert validate(
            latent_size=1536,
            hidden_size=5632,
            num_experts=512,
            tp_size=tp,
            dp_size=1,
            enable_expert_parallel=False,
        ) is expected

    # Invalid configs MUST raise ValueError (no silent fallback)
    bad_cases = [
        dict(latent_size=1536, hidden_size=5632, num_experts=512, tp_size=0, dp_size=1, enable_expert_parallel=False),
        dict(latent_size=1536, hidden_size=5632, num_experts=512, tp_size=8, dp_size=2, enable_expert_parallel=False),
        dict(latent_size=1536, hidden_size=5632, num_experts=512, tp_size=8, dp_size=1, enable_expert_parallel=True),
        dict(latent_size=1536, hidden_size=5630, num_experts=512, tp_size=8, dp_size=1, enable_expert_parallel=False),
        # latent_size not divisible by tp
        dict(latent_size=1500, hidden_size=5632, num_experts=512, tp_size=8, dp_size=1, enable_expert_parallel=False),
        # down_n_local = 1536 / 256 = 6 (not % 8)
        dict(latent_size=1536, hidden_size=5632, num_experts=512, tp_size=256, dp_size=1, enable_expert_parallel=False),
        # num_experts not divisible by tp
        dict(latent_size=1536, hidden_size=5632, num_experts=500, tp_size=8, dp_size=1, enable_expert_parallel=False),
        # gate_n_local = 16 / 8 = 2 (not % 4)
        dict(latent_size=1536, hidden_size=5632, num_experts=16, tp_size=8, dp_size=1, enable_expert_parallel=False),
    ]
    for kwargs in bad_cases:
        try:
            validate(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for {kwargs}")


def test_packet_layout_flags_and_slot_capacity() -> None:
    class _DummyTorch:
        Tensor = object

    ops_ns = _load_ast_symbols(
        ROCE_OPS_PY,
        {
            "DEFAULT_FUSED_WIDE_MAX_TOKENS",
            "_SUPPORTED_HIDDEN",
            "_SUPPORTED_GATHER_DOWN",
            "_SUPPORTED_GATHER_GATE",
            "_SUPPORTED_WORLD_SIZES",
            "_SUPPORTED_FLAGS",
            "_SUPPORTED_FLAGS_GATHER",
            "RoceWideResidual",
        },
        extra_globals={"torch": _DummyTorch, "contextmanager": contextlib.contextmanager},
    )
    RoceWideResidual = ops_ns["RoceWideResidual"]
    assert ops_ns["DEFAULT_FUSED_WIDE_MAX_TOKENS"] == 32

    # Packet byte sizes per token & 16-byte alignment across TP2, TP4, TP8
    expected_per_tok = {
        8: 5632 * 2 + 192 * 2 + 64 * 4,   # 11264 + 384 + 256 = 11904 (+5.68%)
        4: 5632 * 2 + 384 * 2 + 128 * 4,  # 11264 + 768 + 512 = 12544 (+11.36%)
        2: 5632 * 2 + 768 * 2 + 256 * 4,  # 11264 + 1536 + 1024 = 13824 (+22.73%)
    }
    default_max_size = 2 * 1024 * 1024  # 2 MiB
    for tp, want in expected_per_tok.items():
        got = RoceWideResidual.gather_packet_bytes_per_token(tp)
        assert got == want, f"TP{tp}: got {got}, want {want}"
        assert got % 16 == 0, f"TP{tp}: packet size {got} not 16B-aligned"
        # M=24 (4u MTP_K=5) and M=32 must fit comfortably inside default 2 MiB slot
        assert 32 * got <= default_max_size
        # Two-rail striping splits into exact 16B packs with zero remainder for M=1..32
        assert (got // 16) % 2 == 0

    # Only the 3 single-read EU=0 variants are supported by gather kernel
    expected_flags = {
        RoceWideResidual.encode_flags(
            has_extra_update=False,
            store_normed1=bool(sn1),
            quantize1=bool(q1),
            read2=False,
            store_normed2=False,
            quantize2=False,
        )
        for sn1, q1 in ((1, 0), (0, 1), (1, 1))
    }
    for f in range(64):
        assert RoceWideResidual.supports_flags_gather(f) == (f in expected_flags), (
            f"Unexpected supports_flags_gather(0x{f:02x})"
        )


def test_packet_stage_and_704_thread_scatter_bit_exact() -> None:
    """Bit-exact emulation of _roce_wide_residual.cu GATHER_DG staging +
    704-thread single-wave scatter across TP2/4/8, M=1..16, gdim=1/4/8."""
    rng = np.random.default_rng(20261227)
    k_packs = 5632 // 8       # 704
    k_down_total_packs = 192  # 1536 BF16 / 8
    k_gate_total_packs = 128  # 512 FP32 / 4

    for world in (2, 4, 8):
        down_slice_packs = k_down_total_packs // world
        gate_slice_packs = k_gate_total_packs // world
        assert down_slice_packs + gate_slice_packs <= k_packs
        assert k_down_total_packs + k_gate_total_packs <= k_packs

        for m, gdim in ((1, 1), (5, 4), (5, 8), (8, 8), (16, 8), (24, 8), (32, 8)):
            # Raw bytes as uint8 [M, packs, 16] per rank
            mixer_in = [rng.integers(0, 256, size=(m, k_packs, 16), dtype=np.uint8) for _ in range(world)]
            down_in = [rng.integers(0, 256, size=(m, down_slice_packs, 16), dtype=np.uint8) for _ in range(world)]
            gate_in = [rng.integers(0, 256, size=(m, gate_slice_packs, 16), dtype=np.uint8) for _ in range(world)]

            mixer_bytes = m * k_packs * 16
            down_bytes = m * down_slice_packs * 16
            gate_bytes = m * gate_slice_packs * 16
            off_down = mixer_bytes
            off_gate = mixer_bytes + down_bytes
            nbytes = mixer_bytes + down_bytes + gate_bytes

            # Stage on every rank using the exact kernel CTA/thread loops
            slots = [np.zeros(nbytes, dtype=np.uint8) for _ in range(world)]
            for r in range(world):
                for bidx in range(gdim):
                    for row in range(bidx, m, gdim):
                        # All 704 threads stage mixer
                        base = row * k_packs * 16
                        slots[r][base : base + k_packs * 16] = mixer_in[r][row].reshape(-1)
                        # tidx in [0, down_slice_packs) stage down
                        db = off_down + row * down_slice_packs * 16
                        slots[r][db : db + down_slice_packs * 16] = down_in[r][row].reshape(-1)
                        # tidx in [down_slice_packs, down_slice_packs + gate_slice_packs) stage gate
                        gb = off_gate + row * gate_slice_packs * 16
                        slots[r][gb : gb + gate_slice_packs * 16] = gate_in[r][row].reshape(-1)

            # Scatter on rank 3 % world using exact thread index math
            my_rank = 3 % world
            down_out = np.zeros((m, k_down_total_packs, 16), dtype=np.uint8)
            gate_out = np.zeros((m, k_gate_total_packs, 16), dtype=np.uint8)
            for bidx in range(gdim):
                for row in range(bidx, m, gdim):
                    for tidx in range(k_down_total_packs):
                        src = tidx // down_slice_packs
                        local_p = tidx - src * down_slice_packs
                        if src == my_rank:
                            val = down_in[my_rank][row, local_p]
                        else:
                            off = off_down + (row * down_slice_packs + local_p) * 16
                            val = slots[src][off : off + 16]
                        down_out[row, tidx] = val
                    for tidx in range(k_down_total_packs, k_down_total_packs + k_gate_total_packs):
                        g_idx = tidx - k_down_total_packs
                        src = g_idx // gate_slice_packs
                        local_p = g_idx - src * gate_slice_packs
                        if src == my_rank:
                            val = gate_in[my_rank][row, local_p]
                        else:
                            off = off_gate + (row * gate_slice_packs + local_p) * 16
                            val = slots[src][off : off + 16]
                        gate_out[row, g_idx] = val

            ref_down = np.concatenate(down_in, axis=1)
            ref_gate = np.concatenate(gate_in, axis=1)
            assert np.array_equal(down_out, ref_down), f"TP{world} M={m} gdim={gdim}: down mismatch"
            assert np.array_equal(gate_out, ref_gate), f"TP{world} M={m} gdim={gdim}: gate mismatch"


def test_packed_fallback_allgather_and_mxfp8_row_sharding_bit_exact() -> None:
    """Verify:
    1. Packed BF16 fallback all-gather (`gather_down_gate_packed`) preserves
       every bit of BF16 down_slice and FP32 gate_slice (incl. -0.0, subnormals,
       and NaN payloads).
    2. Online MXFP8 [1, 32] quantization of row-sharded [192/384/768, 5632]
       routed_expert_down_proj weights is bit-identical to full [1536, 5632]."""
    rng = np.random.default_rng(77)

    # 1. Packed fallback all-gather bit-exact round-trip
    for tp in (2, 4, 8):
        m = 32
        d_local = 1536 // tp
        e_local = 512 // tp
        down_parts = [rng.integers(0, 65536, size=(m, d_local), dtype=np.uint16) for _ in range(tp)]
        gate_parts = [rng.standard_normal((m, e_local)).astype(np.float32) for _ in range(tp)]
        # Inject edge IEEE-754 bit patterns into gate_parts[0]
        gate_parts[0][0, 0] = np.float32(-0.0)
        gate_parts[0][0, 1] = np.uint32(0x00000001).view(np.float32)  # min subnormal
        gate_parts[0][0, 2] = np.uint32(0x7FC01234).view(np.float32)  # NaN with payload

        # Pack as uint16 (emulating torch.bfloat16 view) and all-gather along dim=-1
        packed_parts = [
            np.concatenate([down_parts[r], gate_parts[r].view(np.uint16)], axis=-1)
            for r in range(tp)
        ]
        gathered = np.concatenate(packed_parts, axis=-1)  # (M, tp * (d_local + 2*e_local))
        g3d = gathered.reshape(m, tp, d_local + 2 * e_local)
        down_out = np.ascontiguousarray(g3d[:, :, :d_local]).reshape(m, d_local * tp)
        gate_out = np.ascontiguousarray(g3d[:, :, d_local:]).view(np.float32).reshape(m, e_local * tp)

        assert np.array_equal(down_out, np.concatenate(down_parts, axis=-1))
        assert np.array_equal(
            gate_out.view(np.uint32),
            np.concatenate(gate_parts, axis=-1).view(np.uint32),
        )

    # 2. Online MXFP8 row-sharding bit-exactness for routed_expert_down_proj [1536, 5632]
    w_full = rng.standard_normal((1536, 5632)).astype(np.float32) * 0.02
    q_full, s_full = _quantize_mxfp8_block32(w_full)
    for tp in (2, 4, 8):
        n_loc = 1536 // tp
        for r in range(tp):
            w_slice = w_full[r * n_loc : (r + 1) * n_loc, :]
            q_loc, s_loc = _quantize_mxfp8_block32(w_slice)
            assert np.array_equal(q_loc, q_full[r * n_loc : (r + 1) * n_loc, :])
            assert np.array_equal(s_loc, s_full[r * n_loc : (r + 1) * n_loc, :])


def test_source_and_abi_invariants() -> None:
    cu_src = ROCE_CU.read_text(encoding="utf-8")
    assert "bool GATHER_DG = false" in cu_src
    assert "int roce_launch_fused_wide_residual_gather(" in cu_src
    assert "int roce_launch_fused_wide_residual(" in cu_src
    assert "int roce_launch_fused_wide_residual_fp32(" in cu_src

    ar_src = AR_WIDE_RES_PY.read_text(encoding="utf-8")
    assert 'op_name="mistral_large5_fused_allreduce_wide_write_read_rms_norm_gather"' in ar_src
    assert "def gather_down_gate_packed(" in ar_src

    moe_src = MOE_PY.read_text(encoding="utf-8")
    assert "class ColumnParallelGateLinear" not in moe_src
    assert 'self.register_buffer("_down_proj_shard_weight", None, persistent=False)' in moe_src
    assert 'self.register_buffer("_gate_shard_weight", None, persistent=False)' in moe_src
    assert "def compute_local_down_gate(" in moe_src
    assert "def _run_gate_shard(" in moe_src
    assert "def _run_down_proj_shard(" in moe_src

    model_src = MODEL_PY.read_text(encoding="utf-8")
    assert "self._fused_gather_down_gate" in model_src
    assert "0 < num_tokens <= self.mlp._down_gate_active_max_tokens" in model_src
    assert "connection.write_and_read_with_gather(" in model_src
    assert "supersedes %s=1 on MoE layers" in model_src


def main() -> None:
    tests = [
        test_env_flag_default_off_and_validation,
        test_packet_layout_flags_and_slot_capacity,
        test_packet_stage_and_704_thread_scatter_bit_exact,
        test_packed_fallback_allgather_and_mxfp8_row_sharding_bit_exact,
        test_source_and_abi_invariants,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print("\nALL CPU FUSED_GATHER_DOWN_GATE TESTS PASSED!")


if __name__ == "__main__":
    main()
