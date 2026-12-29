#!/usr/bin/env python3
"""No-GPU / CPU unit and numerical accuracy tests for:
  1. VLLM_MISTRAL5_UP_PROJ_SHARD=1 (sharded routed_expert_up_proj + FP32
     combined FFN wide-residual all-reduce)
  2. VLLM_MISTRAL5_MIXER_AR_OVERLAP=1 (RoCE-first overlap of mixer
     wide-residual all-reduce with MoE gate + routed_expert_down_proj)

Runs without a GPU and without PyTorch (requires only Python 3.10+ and NumPy;
also runnable under pytest). Executes the actual flag parsers, startup shape
validators, FP32 flag bitmask checks, and _MixerArOverlap control logic directly
from `overlay/`, plus exact IEEE-754 RNE BF16/FP32 accuracy verification across
TP4 and TP8.
"""
from __future__ import annotations

import ast
import contextlib
import os
from pathlib import Path
from typing import Any
import weakref

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
NVIDIA_DIR = REPO_ROOT / "overlay/vllm/models/mistral/mistral_large5/nvidia"
MOE_PY = NVIDIA_DIR / "moe.py"
MODEL_PY = NVIDIA_DIR / "model.py"
MTP_PY = NVIDIA_DIR / "mtp.py"
ROCE_OPS_PY = NVIDIA_DIR / "_roce_wide_residual_ops.py"
ROCE_CU = NVIDIA_DIR / "_roce_wide_residual.cu"
WIDE_RES_PY = NVIDIA_DIR / "wide_residual.py"
AR_WIDE_RES_PY = NVIDIA_DIR / "all_reduce_wide_residual.py"
LINEAR_PY = REPO_ROOT / "overlay/vllm/model_executor/layers/linear.py"


# ---------------------------------------------------------------------------
# Helpers to load actual pure functions / classes directly from overlay ASTs
# without importing torch or vllm (works on CPU-only Mac/Linux dev hosts).
# ---------------------------------------------------------------------------


def _load_ast_symbols(
    path: Path,
    names: set[str],
    extra_globals: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile and exec selected top-level assignments/defs/classes from `path`."""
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
    ns: dict[str, Any] = {"os": os, "weakref": weakref, "Any": Any}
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


# ---------------------------------------------------------------------------
# Exact IEEE-754 Round-to-Nearest-Even FP32 <-> BF16 and MXFP8 helpers
# ---------------------------------------------------------------------------


def bf16(x: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 RNE float32 -> bfloat16 -> float32."""
    x32 = np.asarray(x, dtype=np.float32)
    u = x32.view(np.uint32)
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb
    truncated = rounded & np.uint32(0xFFFF0000)
    out = np.where(is_nan, (u & np.uint32(0xFFFF0000)) | np.uint32(0x00400000), truncated)
    return out.astype(np.uint32).view(np.float32)


def _quantize_mxfp8_block32(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Match online MXFP8 block-32 weight quantization (E8M0 power-of-2 scales)."""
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
    inv_scale = np.where(e8m0 == 0, np.float32(0.0), np.float32(1.0) / np.where(scale == 0, np.float32(1.0), scale))
    scaled = np.clip(blocks * inv_scale[..., None], -448.0, 448.0)
    # Emulate FP8 E4M3 quantization grid (3 mantissa bits)
    s_u = scaled.astype(np.float32).view(np.uint32)
    # Round mantissa from 23 bits to 3 bits (drop lower 20 bits with RNE)
    lsb = (s_u >> np.uint32(20)) & np.uint32(1)
    q_u = (s_u + np.uint32(0x7FFFF) + lsb) & np.uint32(0xFFF00000)
    q_f = np.where(np.abs(scaled) < 2.0**-9, np.float32(0.0), q_u.view(np.float32))
    return q_f.reshape(n_out, k_in), e8m0


def _rms_norm_bf16(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x_f = bf16(x)
    var = np.mean(x_f * x_f, axis=-1, keepdims=True, dtype=np.float32)
    return bf16(x_f * (1.0 / np.sqrt(var + np.float32(eps))) * bf16(gamma))


def _clamped_relu2_bf16(x: np.ndarray, clamp_scale: float = 7.0) -> np.ndarray:
    y = np.maximum(x.astype(np.float32), np.float32(0.0))
    y = y * y
    y = np.float32(clamp_scale) * np.tanh(y / np.float32(clamp_scale))
    return bf16(y)


# ---------------------------------------------------------------------------
# Test 1: Env flags (default OFF) and startup shape/parallelism validator
# ---------------------------------------------------------------------------


def test_env_flags_default_off_and_parsing() -> None:
    moe_ns = _load_ast_symbols(
        MOE_PY,
        {
            "ENV_UP_PROJ_SHARD",
            "ENV_UP_PROJ_SHARD_MAX_TOKENS",
            "DEFAULT_UP_PROJ_SHARD_MAX_TOKENS",
            "_DEFAULT_SHARED_OVERLAP_MAX_TOKENS",
            "_FALSY",
            "_UP_PROJ_SHARD_K_ALIGN",
            "is_up_proj_shard_enabled",
            "_up_proj_shard_max_tokens",
            "_shared_overlap_max_tokens",
            "validate_up_proj_shard_config",
        },
    )
    model_ns = _load_ast_symbols(
        MODEL_PY,
        {
            "ENV_MIXER_AR_OVERLAP",
            "_MIXER_AR_OVERLAP_FALSY",
            "_MIXER_AR_OVERLAP_MAX_TOKENS",
            "is_mixer_ar_overlap_enabled",
            "_mixer_ar_overlap_max_tokens",
        },
    )
    ops_ns = _load_ast_symbols(
        ROCE_OPS_PY,
        {"DEFAULT_FUSED_WIDE_MAX_TOKENS"},
    )
    is_up = moe_ns["is_up_proj_shard_enabled"]
    up_max_toks = moe_ns["_up_proj_shard_max_tokens"]
    sh_ovl_max_toks = moe_ns["_shared_overlap_max_tokens"]
    is_ovl = model_ns["is_mixer_ar_overlap_enabled"]
    max_toks = model_ns["_mixer_ar_overlap_max_tokens"]

    assert ops_ns["DEFAULT_FUSED_WIDE_MAX_TOKENS"] == 32

    # Both flags default OFF when unset.
    with _env_override(
        {
            "VLLM_MISTRAL5_UP_PROJ_SHARD": None,
            "VLLM_MISTRAL5_UP_PROJ_SHARD_MAX_TOKENS": None,
            "VLLM_MISTRAL5_MIXER_AR_OVERLAP": None,
            "VLLM_ROCENANTE_FUSED_WIDE_MAX_TOKENS": None,
        }
    ):
        assert not is_up()
        assert not is_ovl()
        assert up_max_toks() == 16
        assert sh_ovl_max_toks() == 32
        assert max_toks() == 32

    for falsy in ("", "0", "false", "FALSE", "no", "off", "  off  "):
        with _env_override(
            {
                "VLLM_MISTRAL5_UP_PROJ_SHARD": falsy,
                "VLLM_MISTRAL5_MIXER_AR_OVERLAP": falsy,
            }
        ):
            assert not is_up(), f"Expected falsy for {falsy!r}"
            assert not is_ovl(), f"Expected falsy for {falsy!r}"

    for truthy in ("1", "true", "yes", "on"):
        with _env_override(
            {
                "VLLM_MISTRAL5_UP_PROJ_SHARD": truthy,
                "VLLM_MISTRAL5_MIXER_AR_OVERLAP": truthy,
            }
        ):
            assert is_up(), f"Expected truthy for {truthy!r}"
            assert is_ovl(), f"Expected truthy for {truthy!r}"

    # _up_proj_shard_max_tokens overrides
    with _env_override({"VLLM_MISTRAL5_UP_PROJ_SHARD_MAX_TOKENS": ""}):
        assert up_max_toks() == 16
    with _env_override({"VLLM_MISTRAL5_UP_PROJ_SHARD_MAX_TOKENS": "8"}):
        assert up_max_toks() == 8
    with _env_override({"VLLM_MISTRAL5_UP_PROJ_SHARD_MAX_TOKENS": "24"}):
        assert up_max_toks() == 24
    with _env_override({"VLLM_MISTRAL5_UP_PROJ_SHARD_MAX_TOKENS": "0"}):
        assert up_max_toks() == 0

    # _mixer_ar_overlap_max_tokens & _shared_overlap_max_tokens clamping
    with _env_override({"VLLM_ROCENANTE_FUSED_WIDE_MAX_TOKENS": ""}):
        assert max_toks() == 32
        assert sh_ovl_max_toks() == 32
    with _env_override({"VLLM_ROCENANTE_FUSED_WIDE_MAX_TOKENS": "8"}):
        assert max_toks() == 8
        assert sh_ovl_max_toks() == 8
    with _env_override({"VLLM_ROCENANTE_FUSED_WIDE_MAX_TOKENS": "16"}):
        assert max_toks() == 16
        assert sh_ovl_max_toks() == 16
    with _env_override({"VLLM_ROCENANTE_FUSED_WIDE_MAX_TOKENS": "32"}):
        assert max_toks() == 32
        assert sh_ovl_max_toks() == 32
    with _env_override({"VLLM_ROCENANTE_FUSED_WIDE_MAX_TOKENS": "64"}):
        assert max_toks() == 32
        assert sh_ovl_max_toks() == 32
    with _env_override({"VLLM_ROCENANTE_FUSED_WIDE_MAX_TOKENS": "0"}):
        assert max_toks() == 0
        assert sh_ovl_max_toks() == 0


def test_validate_up_proj_shard_config_shapes() -> None:
    moe_ns = _load_ast_symbols(
        MOE_PY,
        {
            "ENV_UP_PROJ_SHARD",
            "_UP_PROJ_SHARD_K_ALIGN",
            "validate_up_proj_shard_config",
        },
    )
    validate = moe_ns["validate_up_proj_shard_config"]

    # Valid Mistral 5 Flash configurations: TP8 (K=192), TP4 (K=384), TP2 (K=768), TP1 (no-op)
    assert validate(
        latent_size=1536,
        hidden_size=5632,
        shared_intermediate_size=7168,
        tp_size=8,
        dp_size=1,
        enable_expert_parallel=False,
    ) is True
    assert validate(
        latent_size=1536,
        hidden_size=5632,
        shared_intermediate_size=7168,
        tp_size=4,
        dp_size=1,
        enable_expert_parallel=False,
    ) is True
    assert validate(
        latent_size=1536,
        hidden_size=5632,
        shared_intermediate_size=7168,
        tp_size=2,
        dp_size=1,
        enable_expert_parallel=False,
    ) is True
    assert validate(
        latent_size=1536,
        hidden_size=5632,
        shared_intermediate_size=7168,
        tp_size=1,
        dp_size=1,
        enable_expert_parallel=False,
    ) is False

    # Invalid configurations MUST raise ValueError (no silent fallback)
    bad_cases = [
        # tp_size <= 0
        dict(latent_size=1536, hidden_size=5632, shared_intermediate_size=7168, tp_size=0, dp_size=1, enable_expert_parallel=False),
        # dp_size != 1
        dict(latent_size=1536, hidden_size=5632, shared_intermediate_size=7168, tp_size=8, dp_size=2, enable_expert_parallel=False),
        # expert parallel enabled
        dict(latent_size=1536, hidden_size=5632, shared_intermediate_size=7168, tp_size=8, dp_size=1, enable_expert_parallel=True),
        # hidden_size not divisible by 8
        dict(latent_size=1536, hidden_size=5630, shared_intermediate_size=7168, tp_size=8, dp_size=1, enable_expert_parallel=False),
        # K_up = 1536/32 = 48 (not divisible by 32!)
        dict(latent_size=1536, hidden_size=5632, shared_intermediate_size=7168, tp_size=32, dp_size=1, enable_expert_parallel=False),
        # latent_size not divisible by tp_size
        dict(latent_size=1500, hidden_size=5632, shared_intermediate_size=7168, tp_size=8, dp_size=1, enable_expert_parallel=False),
        # shared_intermediate_size not divisible by tp_size
        dict(latent_size=1536, hidden_size=5632, shared_intermediate_size=7168, tp_size=6, dp_size=1, enable_expert_parallel=False),
        # K_shared = 128/8 = 16 (not divisible by 32!)
        dict(latent_size=1536, hidden_size=5632, shared_intermediate_size=128, tp_size=8, dp_size=1, enable_expert_parallel=False),
    ]
    for kwargs in bad_cases:
        try:
            validate(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for invalid config: {kwargs}")


# ---------------------------------------------------------------------------
# Test 2: RoCE FP32 wide-residual flags & source/ABI invariants
# ---------------------------------------------------------------------------


def test_roce_fp32_flags_and_source_invariants() -> None:
    class _DummyTorch:
        Tensor = object

    ops_ns = _load_ast_symbols(
        ROCE_OPS_PY,
        {"_SUPPORTED_FLAGS", "RoceWideResidual"},
        extra_globals={"torch": _DummyTorch, "contextmanager": contextlib.contextmanager},
    )
    supported_bf16 = ops_ns["_SUPPORTED_FLAGS"]
    RoceWideResidual = ops_ns["RoceWideResidual"]

    # All 8 EU=0 variants must be supported in FP32 mode; ALL EU=1 variants rejected.
    expected_fp32 = {
        RoceWideResidual.encode_flags(
            has_extra_update=False,
            store_normed1=bool(sn1),
            quantize1=bool(q1),
            read2=bool(r2),
            store_normed2=bool(sn2),
            quantize2=bool(q2),
        )
        for sn1, q1, r2, sn2, q2 in (
            (1, 0, 0, 0, 0),
            (1, 0, 1, 1, 0),
            (0, 1, 0, 0, 0),
            (1, 1, 0, 0, 0),
            (0, 1, 1, 1, 0),
            (1, 1, 1, 1, 0),
            (0, 1, 1, 1, 1),
            (1, 1, 1, 1, 1),
        )
    }
    for f in range(64):
        assert RoceWideResidual.supports_flags_fp32(f) == (f in expected_fp32), (
            f"Unexpected supports_flags_fp32(0x{f:02x})"
        )
        if f & 1:
            assert not RoceWideResidual.supports_flags_fp32(f)
    assert expected_fp32.issubset(supported_bf16)

    # Check CUDA kernel defines both original BF16 ABI and new FP32 entrypoint.
    cu_src = ROCE_CU.read_text(encoding="utf-8")
    assert "int roce_launch_fused_wide_residual(" in cu_src
    assert "int roce_launch_fused_wide_residual_fp32(" in cu_src
    assert "bool UPDATE_FP32 = false" in cu_src
    assert "unpack_f32x8" in cu_src and "accum_f32x8" in cu_src

    # Check linear.py preserves default-OFF min-K gate and only unlocks K>=32 when flagged.
    linear_src = LINEAR_PY.read_text(encoding="utf-8")
    assert "layer.weight.shape[1] >= _SM121_BF16_MIN_K" in linear_src or "layer.weight.shape[1] >= 256" in linear_src
    assert 'getattr(layer, "_allow_small_k_sm121_bf16", False)' in linear_src
    assert "layer.weight.shape[1] >= 32" in linear_src
    assert "(layer.weight.shape[1] & 31) == 0" in linear_src

    # Check moe.py keeps full ReplicatedLinear up_proj, extracts contiguous shard
    # slice via _MoEShardFinalizer, caps FP32 combined AR at active_max_tokens,
    # enforces startup checks (no silent fallback), and mtp.py handles shared_out is None.
    moe_src = MOE_PY.read_text(encoding="utf-8")
    assert "def process_weights_after_loading(self) -> None:" in moe_src
    assert "class _MoEShardFinalizer(nn.Module):" in moe_src
    assert "self.register_buffer(\"_up_proj_shard_weight\", None, persistent=False)" in moe_src
    assert "0 < ffn_tokens <= self._up_proj_shard_active_max_tokens" in moe_src
    assert "_sm121_fast_mxfp8_decode is False" in moe_src
    assert "_use_sm121_bf16_decode is False" in moe_src
    mtp_src = MTP_PY.read_text(encoding="utf-8")
    assert "routed_out if shared_out is None else routed_out + shared_out" in mtp_src


# ---------------------------------------------------------------------------
# Test 3: Exact IEEE-754 RNE BF16/FP32 accuracy verification (TP4 & TP8)
# ---------------------------------------------------------------------------


def test_up_proj_shard_accuracy_and_mxfp8_block_alignment() -> None:
    rng = np.random.default_rng(20261227)
    m, h, latent, sh_inter = 5, 512, 1536, 7168  # real K_up=192/384, K_sh=896/1792

    # 3a. Verify online MXFP8 block-32 weight sharding is bit-identical to full-width
    # quantization sliced along K for both TP8 (K=192 = 6*32) and TP4 (K=384 = 12*32).
    w_up_full = bf16(rng.standard_normal((h, latent)).astype(np.float32) * 0.04)
    q_full, s_full = _quantize_mxfp8_block32(w_up_full)
    for tp in (4, 8):
        k_loc = latent // tp
        b_loc = k_loc // 32
        for r in range(tp):
            w_slice = w_up_full[:, r * k_loc : (r + 1) * k_loc]
            q_loc, s_loc = _quantize_mxfp8_block32(w_slice)
            assert np.array_equal(q_loc, q_full[:, r * k_loc : (r + 1) * k_loc]), (
                f"TP{tp} rank {r}: MXFP8 values differ from full-width slice"
            )
            assert np.array_equal(s_loc, s_full[:, r * b_loc : (r + 1) * b_loc]), (
                f"TP{tp} rank {r}: MXFP8 E8M0 scales differ from full-width slice"
            )

    # 3b. Compare Today vs Naive BF16 (V1) vs FP32-combined (V3c, implemented)
    # against exact FP32 oracle across realistic regimes at TP8 and TP4.
    w_sh_full = bf16(rng.standard_normal((h, sh_inter)).astype(np.float32) * (1.0 / np.sqrt(sh_inter)))
    w_up_full = bf16(rng.standard_normal((h, latent)).astype(np.float32) * (1.0 / np.sqrt(latent)))
    gamma_r = bf16(np.exp(rng.standard_normal(latent).astype(np.float32) * 0.3))

    def eval_regime(x_sh: np.ndarray, x_up: np.ndarray, tp: int) -> tuple[float, float, float]:
        k_sh = sh_inter // tp
        k_up = latent // tp
        s_parts = [x_sh[:, r * k_sh : (r + 1) * k_sh] @ w_sh_full[:, r * k_sh : (r + 1) * k_sh].T for r in range(tp)]
        r_parts = [x_up[:, r * k_up : (r + 1) * k_up] @ w_up_full[:, r * k_up : (r + 1) * k_up].T for r in range(tp)]

        oracle = (x_sh @ w_sh_full.T) + (x_up @ w_up_full.T)
        denom = float(np.sqrt(np.mean(oracle * oracle)))

        # Today: shared partials -> BF16 -> FP32 sum -> BF16; routed full-width -> BF16; added in FP32
        s_today = bf16(sum((bf16(p) for p in s_parts), np.zeros_like(oracle)))
        r_today = bf16(x_up @ w_up_full.T)
        u_today = s_today + r_today

        # Naive BF16 sharding (V1): BF16(BF16(S_r) + BF16(R_r)) -> FP32 sum -> BF16
        c_v1 = [bf16(bf16(s_parts[r]) + bf16(r_parts[r])) for r in range(tp)]
        u_v1 = bf16(sum(c_v1, np.zeros_like(oracle)))

        # Implemented FP32-combined (V3c): (S_r + R_r) in FP32 -> strict rank-order FP32 AR
        u_v3c = np.zeros_like(oracle)
        for r in range(tp):
            u_v3c = u_v3c + (s_parts[r] + r_parts[r])

        rmse = lambda a: float(np.sqrt(np.mean((a - oracle) ** 2))) / denom
        return rmse(u_today), rmse(u_v1), rmse(u_v3c)

    # Regime 1: Realistic balanced (clamped-ReLU^2 shared + RMSNorm routed)
    x_sh_bal = _clamped_relu2_bf16(rng.standard_normal((m, sh_inter)).astype(np.float32) * 0.9)
    x_up_bal = _rms_norm_bf16(rng.standard_normal((m, latent)).astype(np.float32), gamma_r)
    for tp in (4, 8):
        e_today, e_v1, e_v3c = eval_regime(x_sh_bal, x_up_bal, tp)
        assert e_v1 > e_today * 1.3, f"Expected naive V1 to degrade vs Today (tp={tp}): {e_v1} vs {e_today}"
        assert e_v3c < 1e-5, f"Expected V3c relRMSE < 1e-5 (tp={tp}), got {e_v3c}"
        assert e_v3c < e_today * 1e-2, f"Expected V3c >> more accurate than Today (tp={tp})"

    # Regime 2: Routed K-cancellation across TP halves (pathological for naive BF16)
    x_sh_can = bf16(rng.standard_normal((m, sh_inter)).astype(np.float32) * 0.25)
    base_half = rng.standard_normal((m, latent // 2)).astype(np.float32)
    x_up_can = bf16(
        np.concatenate([base_half * 15.0, -base_half * 15.0 + rng.standard_normal((m, latent // 2)).astype(np.float32) * 0.5], axis=-1)
    )
    # Mirror w_up across K halves so the two TP halves strongly cancel
    w_half = w_up_full[:, : latent // 2].copy()
    w_up_full[:, latent // 2 :] = w_half
    e_today_c, e_v1_c, e_v3c_c = eval_regime(x_sh_can, x_up_can, tp=8)
    assert e_v1_c > e_today_c * 3.0, f"Expected naive V1 severe degradation on K-cancel: {e_v1_c} vs {e_today_c}"
    assert e_v3c_c < 1e-5, f"Expected V3c immune to K-cancel, got {e_v3c_c}"


def test_wide_residual_fp32_update_and_36layer_drift() -> None:
    """Verify exact 3-stream wide-residual FP32 update math (BF16 streams) and
    36-layer cumulative drift across Today vs Naive BF16 (V1) vs FP32-combined (V3c)."""
    rng = np.random.default_rng(12345)
    m, h, n_streams, tp = 5, 256, 3, 8
    max_forget = np.float32(0.25)
    w_logit = np.array([0.2, -0.3, 0.5], dtype=np.float32)
    ret_logit = np.array([-0.4, 0.1, 0.6], dtype=np.float32)
    w_s = (1.0 / (1.0 + np.exp(-w_logit))).astype(np.float32) * np.float32(2.0)
    ret_s = np.float32(1.0) - max_forget * (1.0 / (1.0 + np.exp(ret_logit))).astype(np.float32)

    init_streams = bf16(rng.standard_normal((m, n_streams, h)).astype(np.float32))
    s_oracle = init_streams.copy()
    s_today = init_streams.copy()
    s_v1 = init_streams.copy()
    s_v3c = init_streams.copy()

    for _layer in range(36):
        s_parts = [rng.standard_normal((m, h)).astype(np.float32) * (0.2 / np.sqrt(tp)) for _ in range(tp)]
        r_parts = [rng.standard_normal((m, h)).astype(np.float32) * (0.2 / np.sqrt(tp)) for _ in range(tp)]
        u_oracle = sum(s_parts, np.zeros((m, h), dtype=np.float32)) + sum(r_parts, np.zeros((m, h), dtype=np.float32))
        u_today = bf16(sum((bf16(p) for p in s_parts), np.zeros((m, h), dtype=np.float32))) + bf16(
            sum(r_parts, np.zeros((m, h), dtype=np.float32))
        )
        u_v1 = bf16(sum((bf16(bf16(s_parts[r]) + bf16(r_parts[r])) for r in range(tp)), np.zeros((m, h), dtype=np.float32)))
        u_v3c = np.zeros((m, h), dtype=np.float32)
        for r in range(tp):
            u_v3c = u_v3c + (s_parts[r] + r_parts[r])

        for st, upd in ((s_oracle, u_oracle), (s_today, u_today), (s_v1, u_v1), (s_v3c, u_v3c)):
            for s in range(n_streams):
                st[:, s, :] = bf16(upd * w_s[s] + st[:, s, :] * ret_s[s])

    denom = float(np.sqrt(np.mean(s_oracle * s_oracle)))
    err_today = float(np.sqrt(np.mean((s_today - s_oracle) ** 2))) / denom
    err_v1 = float(np.sqrt(np.mean((s_v1 - s_oracle) ** 2))) / denom
    err_v3c = float(np.sqrt(np.mean((s_v3c - s_oracle) ** 2))) / denom
    assert err_v1 > err_today, f"Expected 36-layer V1 drift > Today: {err_v1} vs {err_today}"
    assert err_v3c < 5e-4, f"Expected 36-layer V3c drift < 5e-4, got {err_v3c}"
    assert err_v3c < err_today * 0.05, f"Expected 36-layer V3c << Today: {err_v3c} vs {err_today}"


def test_row_parallel_fp32_slicing_equivalence() -> None:
    """Verify per-rank input slicing + local FP32 combine across TP4 and TP8
    reproduces exact full-width FP32 routed + shared sum with zero extra collectives."""
    rng = np.random.default_rng(99)
    m, h, latent, sh_inter = 5, 256, 1536, 7168
    x_up = bf16(rng.standard_normal((m, latent)).astype(np.float32))
    w_up = bf16(rng.standard_normal((h, latent)).astype(np.float32) * 0.03)
    x_sh = bf16(rng.standard_normal((m, sh_inter)).astype(np.float32))
    w_sh = bf16(rng.standard_normal((h, sh_inter)).astype(np.float32) * 0.02)

    ref_full = (x_up @ w_up.T) + (x_sh @ w_sh.T)
    denom = float(np.sqrt(np.mean(ref_full * ref_full)))

    for tp in (4, 8):
        k_up = latent // tp
        k_sh = sh_inter // tp
        acc = np.zeros_like(ref_full)
        for rank in range(tp):
            # Matches _apply_row_parallel_fp32 slicing: x[..., rank*k_local:(rank+1)*k_local]
            x_up_r = x_up[..., rank * k_up : (rank + 1) * k_up]
            w_up_r = w_up[:, rank * k_up : (rank + 1) * k_up]
            x_sh_r = x_sh[..., rank * k_sh : (rank + 1) * k_sh]
            w_sh_r = w_sh[:, rank * k_sh : (rank + 1) * k_sh]
            local_combined = (x_sh_r @ w_sh_r.T) + (x_up_r @ w_up_r.T)
            acc = acc + local_combined
        rel_err = float(np.sqrt(np.mean((acc - ref_full) ** 2))) / denom
        assert rel_err < 1e-6, f"TP{tp}: FP32 sharded sum rel_err={rel_err}"


# ---------------------------------------------------------------------------
# Test 4: Item 2 (_MixerArOverlap) RoCE-first ordering & bit-identicality
# ---------------------------------------------------------------------------


def test_mixer_ar_overlap_roce_first_ordering_and_bit_identicality() -> None:
    trace: list[tuple[str, str]] = []

    class _MockStream:
        def __init__(self, name: str) -> None:
            self.name = name

        def wait_event(self, ev: "_MockEvent") -> None:
            trace.append((f"wait_event({ev.name})", self.name))

    cur_stream = _MockStream("cur")
    side_stream = _MockStream("side")
    active = [cur_stream]

    class _MockEvent:
        _next_id = 0

        def __init__(self) -> None:
            _MockEvent._next_id += 1
            self.name = f"ev{_MockEvent._next_id}"

        def record(self, stream: _MockStream) -> None:
            trace.append((f"record({self.name})", stream.name))

    @contextlib.contextmanager
    def _stream_ctx(s: _MockStream):
        prev = active[0]
        active[0] = s
        try:
            yield
        finally:
            active[0] = prev

    class _MockTensor:
        def __init__(self, arr: np.ndarray, name: str = "t") -> None:
            self.arr = arr
            self.shape = arr.shape
            self.dtype = arr.dtype
            self.device = "cuda:0"
            self.name = name

        def record_stream(self, s: _MockStream) -> None:
            trace.append((f"record_stream({self.name}->{s.name})", active[0].name))

    class _MockQuantizedActivation:
        def __init__(self, data, scale, orig_dtype, orig_shape, quant_key) -> None:
            self.data = data
            self.scale = scale
            self.orig_dtype = orig_dtype
            self.orig_shape = orig_shape
            self.quant_key = quant_key

    class _MockCuda:
        Stream = _MockStream
        Event = _MockEvent

        @staticmethod
        def current_stream(_device=None) -> _MockStream:
            return active[0]

        @staticmethod
        def stream(s: _MockStream):
            return _stream_ctx(s)

    class _MockTorch:
        cuda = _MockCuda
        Tensor = _MockTensor

    model_ns = _load_ast_symbols(
        MODEL_PY,
        {"_MixerArOverlap"},
        extra_globals={
            "torch": _MockTorch,
            "QuantizedActivation": _MockQuantizedActivation,
            "kMxfp8Dynamic": "mxfp8_dynamic",
            "MistralLatentMoE": object,
        },
    )
    MixerArOverlap = model_ns["_MixerArOverlap"]

    rng = np.random.default_rng(7)
    w_gate = rng.standard_normal((64, 128)).astype(np.float32)
    w_down = rng.standard_normal((32, 128)).astype(np.float32)

    class _MockMLP:
        def gate(self, x: _MockTensor):
            trace.append(("mlp.gate", active[0].name))
            return _MockTensor(x.arr @ w_gate.T, "router_logits"), None

        def routed_expert_down_proj(self, x):
            trace.append(("mlp.routed_expert_down_proj", active[0].name))
            arr = x.data.arr * x.scale.arr if isinstance(x, _MockQuantizedActivation) else x.arr
            return _MockTensor(arr @ w_down.T, "routed_input"), None

    mlp = _MockMLP()
    ovl = MixerArOverlap(mlp=mlp, side_stream=side_stream, max_tokens=32, key="layer0")

    # Case 1: M=1,5,16,24,32 (decode/verify) BF16 -> RoCE enqueued FIRST on cur, gate+down_proj on side
    for m in (1, 5, 16, 24, 32):
        trace.clear()
        shortcut = _MockTensor(rng.standard_normal((m, 128)).astype(np.float32), "shortcut")

        # Baseline (flag OFF)
        ref_logits = shortcut.arr @ w_gate.T
        ref_routed = shortcut.arr @ w_down.T

        # Overlapped sequence (exact order from MistralLarge5DecoderLayer.forward)
        ovl.fork(shortcut)
        trace.append(("connection.write_and_read(RoCE)", active[0].name))
        routed_out, logits_out = ovl.run_join(shortcut, None, None)

        # Bit-identical output
        assert np.array_equal(logits_out.arr, ref_logits), f"M={m}: logits not bit-identical"
        assert np.array_equal(routed_out.arr, ref_routed), f"M={m}: routed_input not bit-identical"

        # Strict ordering assertions
        ops = [op for op, _ in trace]
        idx_fork_rec = ops.index(f"record({ovl.fork_event.name})")
        idx_side_wait = ops.index(f"wait_event({ovl.fork_event.name})")
        idx_roce = ops.index("connection.write_and_read(RoCE)")
        idx_gate = ops.index("mlp.gate")
        idx_down = ops.index("mlp.routed_expert_down_proj")
        idx_join_rec = ops.index(f"record({ovl.join_event.name})")
        idx_cur_wait = ops.index(f"wait_event({ovl.join_event.name})")

        assert idx_fork_rec < idx_side_wait < idx_roce < idx_gate < idx_down < idx_join_rec < idx_cur_wait, (
            f"M={m}: violated RoCE-first ordering: {trace}"
        )
        assert trace[idx_roce][1] == "cur"
        assert trace[idx_gate][1] == "side"
        assert trace[idx_down][1] == "side"
        assert trace[idx_join_rec][1] == "side"
        assert trace[idx_cur_wait][1] == "cur"
        assert ("record_stream(shortcut->side)", "cur") in trace
        assert ("record_stream(router_logits->cur)", "cur") in trace
        assert ("record_stream(routed_input->cur)", "cur") in trace

    # Case 2: M=5 MXFP8 (QuantizedActivation) -> records streams on data and scale too
    trace.clear()
    shortcut = _MockTensor(rng.standard_normal((5, 128)).astype(np.float32), "shortcut")
    q_data = _MockTensor(rng.standard_normal((5, 128)).astype(np.float32), "q_data")
    q_scale = _MockTensor(np.full((5, 128), 0.5, dtype=np.float32), "q_scale")
    ovl.fork(shortcut)
    trace.append(("connection.write_and_read(RoCE)", active[0].name))
    routed_q, logits_q = ovl.run_join(shortcut, q_data, q_scale)
    assert np.array_equal(logits_q.arr, shortcut.arr @ w_gate.T)
    assert np.array_equal(routed_q.arr, (q_data.arr * q_scale.arr) @ w_down.T)
    assert ("record_stream(q_data->side)", "cur") in trace
    assert ("record_stream(q_scale->side)", "cur") in trace

    # Case 3: Prefill M=33 and M=0 -> no side-stream switch, runs directly on cur
    for m in (0, 33, 64):
        trace.clear()
        shortcut = _MockTensor(rng.standard_normal((m, 128)).astype(np.float32), "shortcut")
        ovl.fork(shortcut)
        trace.append(("connection.write_and_read(RoCE)", active[0].name))
        routed_p, logits_p = ovl.run_join(shortcut, None, None)
        assert np.array_equal(logits_p.arr, shortcut.arr @ w_gate.T)
        assert np.array_equal(routed_p.arr, shortcut.arr @ w_down.T)
        assert all(stream_name == "cur" for _, stream_name in trace), (
            f"M={m}: expected no side-stream work, got {trace}"
        )
        assert not any(op.startswith(("record(", "wait_event(")) for op, _ in trace)

    # Case 4: Structural AST check on model.py verifying fork -> write_and_read -> run_join
    # and reuse of _get_shared_overlap_stream()
    model_src = MODEL_PY.read_text(encoding="utf-8")
    p_fork = model_src.index("torch.ops.vllm.mistral_large5_mixer_ar_overlap_fork(")
    p_war = model_src.index("connection.write_and_read(", p_fork)
    p_join = model_src.index("torch.ops.vllm.mistral_large5_mixer_ar_overlap_run_join(", p_fork)
    assert p_fork < p_war < p_join, "model.py must call fork -> write_and_read -> run_join"
    assert "side_stream=_get_shared_overlap_stream()" in model_src
    assert 'mutates_args=["mixer_output"]' in model_src


def main() -> None:
    tests = [
        test_env_flags_default_off_and_parsing,
        test_validate_up_proj_shard_config_shapes,
        test_roce_fp32_flags_and_source_invariants,
        test_up_proj_shard_accuracy_and_mxfp8_block_alignment,
        test_wide_residual_fp32_update_and_36layer_drift,
        test_row_parallel_fp32_slicing_equivalence,
        test_mixer_ar_overlap_roce_first_ordering_and_bit_identicality,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print("\nALL CPU UP_PROJ_SHARD + MIXER_AR_OVERLAP TESTS PASSED!")


if __name__ == "__main__":
    main()
