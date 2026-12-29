#!/usr/bin/env python3
"""Verification & microbenchmark for SM121 BF16 MMA and 100% bit-exact lossless
exponent-packed (EXP4 / EXP3) small-M decode GEMV kernels.

Run on a Spark GPU inside the vLLM container:
    python3 tests/test_sm121_bf16_packed_gemv.py
    python3 tests/test_sm121_bf16_packed_gemv.py --bench-m 1,5,6,8
    python3 tests/test_sm121_bf16_packed_gemv.py --checkpoint-dir /var/tmp/models/...
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import sys
import time
from pathlib import Path

import torch

from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_gemv import (
    sm121_bf16_gemv_with_mode,
    warmup_sm121_bf16_gemv,
)
from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_packed_gemv import (
    ENV_SM121_BF16_LOSSLESS_PACK,
    ENV_SM121_BF16_MMA_DECODE,
    ENV_SM121_BF16_PACK_EXCLUDE,
    ENV_SM121_BF16_PACK_MIN_K,
    ENV_SM121_BF16_PACK_MIN_N,
    _HUFF_LIB_CACHE,
    _PACKED_CACHE,
    clear_packed_cache,
    get_sm121_bf16_lossless_pack_mode,
    maybe_pack_bf16_weight,
    pack_bf16_weight,
    pack_bf16_weight_auto,
    select_auto_pack_candidate,
    sm121_bf16_mma_gemv,
    sm121_bf16_packed_gemv,
    unpack_bf16_weight,
    warmup_sm121_bf16_packed_gemv,
)


def _make_realistic_weight(
    n: int, k: int, kind: str, device: torch.device, seed: int = 0
) -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(seed)
    if kind == "gaussian":
        w = torch.randn((n, k), generator=g, device=device, dtype=torch.float32) * 0.02
        return w.to(torch.bfloat16).contiguous()
    if kind == "student_t":
        # Heavy-tailed Student-t(df=3) mimicking outlier LLM weights
        z = torch.randn((n, k), generator=g, device=device, dtype=torch.float32)
        chi2 = (
            torch.randn((n, k), generator=g, device=device, dtype=torch.float32) ** 2
            + torch.randn((n, k), generator=g, device=device, dtype=torch.float32) ** 2
            + torch.randn((n, k), generator=g, device=device, dtype=torch.float32) ** 2
        )
        w = (z / torch.sqrt(chi2 / 3.0).clamp_min(1e-4)) * 0.015
        return w.to(torch.bfloat16).contiguous()
    if kind == "multiscale_qkv":
        # Different row groups with 16x varying scale (like Q/K/V/Gate concat)
        w = torch.randn((n, k), generator=g, device=device, dtype=torch.float32)
        scales = torch.tensor([0.005, 0.02, 0.04, 0.12], device=device)
        row_s = scales[(torch.arange(n, device=device) * 4) // n].unsqueeze(1)
        return (w * row_s).to(torch.bfloat16).contiguous()
    if kind == "zero_exc":
        # Only 4 distinct exponents -> 0 exceptions in both EXP3 and EXP4
        exps = torch.tensor([120, 121, 122, 123], device=device, dtype=torch.int32)
        e_idx = torch.randint(0, 4, (n, k), generator=g, device=device)
        sign = torch.randint(0, 2, (n, k), generator=g, device=device, dtype=torch.int32)
        mant = torch.randint(0, 128, (n, k), generator=g, device=device, dtype=torch.int32)
        bits = ((sign << 15) | (exps[e_idx] << 7) | mant).to(torch.uint16)
        return bits.view(torch.bfloat16).contiguous()
    if kind == "high_exc":
        # Random finite BF16 across 48 exponents -> heavy exception/escape stress
        exps = torch.randint(96, 144, (n, k), generator=g, device=device, dtype=torch.int32)
        sign = torch.randint(0, 2, (n, k), generator=g, device=device, dtype=torch.int32)
        mant = torch.randint(0, 128, (n, k), generator=g, device=device, dtype=torch.int32)
        bits = ((sign << 15) | (exps << 7) | mant).to(torch.uint16)
        return bits.view(torch.bfloat16).contiguous()
    raise ValueError(f"Unknown kind: {kind}")


def test_bit_exact_roundtrip(device: torch.device, *, include_huff: bool = False) -> None:
    print("=== 1. Bit-Exact Lossless Pack/Unpack Round-Trip ===")

    modes = ("exp4", "exp3", "huff") if include_huff else ("exp4", "exp3")
    # 1a. Exhaustive all 65,536 BF16 bit patterns (0x0000..0xFFFF including NaN/Inf/subnormals/-0)
    all_u16 = torch.arange(65536, device=device, dtype=torch.int32).to(torch.uint16)
    w_all = all_u16.view(16, 4096).view(torch.bfloat16).contiguous()
    for mode in modes:
        packed = pack_bf16_weight(w_all, mode=mode)
        unpacked = unpack_bf16_weight(packed)
        diffs = int((unpacked.view(torch.uint16) != w_all.view(torch.uint16)).sum().item())
        print(
            f"  [all 65536 uint16] mode={mode:4s}: diffs={diffs}/65536 "
            f"ratio={packed.compression_ratio:.3f}x ({packed.bits_per_weight:.2f} b/w) "
            f"exc={100.0 * packed.exception_rate:.2f}%"
        )
        assert diffs == 0, f"{mode} all-65536 roundtrip had {diffs} differing bits!"

    # 1b. Distributions across every WARPS_K bucket (WK=2: K=64,192,320; WK=4: K=896,1024; WK=8: K=5632)
    cases = [
        (32, 64, "zero_exc"),
        (64, 192, "gaussian"),
        (48, 320, "high_exc"),
        (896, 896, "student_t"),
        (1024, 1024, "multiscale_qkv"),
        (768, 5632, "gaussian"),
        (768, 5632, "student_t"),
        (768, 5632, "multiscale_qkv"),
        (128, 5632, "zero_exc"),
        (128, 5632, "high_exc"),
    ]
    for n, k, kind in cases:
        w = _make_realistic_weight(n, k, kind, device, seed=n * 17 + k)
        for mode in modes:
            packed = pack_bf16_weight(w, mode=mode)
            unpacked = unpack_bf16_weight(packed)
            diffs = int((unpacked.view(torch.uint16) != w.view(torch.uint16)).sum().item())
            assert diffs == 0, (
                f"{mode} roundtrip failed for ({n},{k},{kind}): {diffs} diffs"
            )
            if kind == "zero_exc":
                assert packed.num_exceptions == 0, (
                    f"{mode} zero_exc expected 0 exceptions, got {packed.num_exceptions}"
                )
            if n >= 768 and k == 5632:
                print(
                    f"  [({n:4d},{k:4d}) {kind:14s}] mode={mode:4s}: diffs=0 "
                    f"ratio={packed.compression_ratio:.4f}x "
                    f"({packed.bits_per_weight:.2f} b/w) "
                    f"exc={100.0 * packed.exception_rate:.3f}%"
                )
    print("  PASS: 0/0 differing bits across all round-trip cases.\n")


def _err_stats(got: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float]:
    gf = got.float()
    rf = ref.float()
    diff = (gf - rf).abs()
    max_abs = float(diff.max().item())
    rel = float(diff.norm().item() / max(rf.norm().item(), 1e-12))
    cos = float(
        torch.nn.functional.cosine_similarity(
            gf.flatten().unsqueeze(0), rf.flatten().unsqueeze(0)
        ).item()
    )
    return max_abs, rel, cos


def test_gemv_exactness(device: torch.device, *, include_huff: bool = False) -> None:
    print("=== 2. Exact GEMV Accuracy vs FP32 Reference (M=1..8, BF16 & FP32) ===")
    shapes = [
        (64, 64, "zero_exc"),
        (256, 192, "gaussian"),
        (512, 320, "high_exc"),
        (896, 896, "student_t"),
        (896, 5632, "student_t"),
        (5632, 896, "high_exc"),
        (1024, 1408, "multiscale_qkv"),
        (3840, 5632, "gaussian"),
        (768, 5632, "high_exc"),
    ]
    for n, k, kind in shapes:
        w = _make_realistic_weight(n, k, kind, device, seed=1000 + n + k)
        p_exp4 = pack_bf16_weight(w, mode="exp4")
        p_exp3 = pack_bf16_weight(w, mode="exp3")
        p_huff = pack_bf16_weight(w, mode="huff") if include_huff else None
        for m in (1, 2, 5, 6, 8):
            g = torch.Generator(device=device).manual_seed(m * 97 + k)
            x = (torch.randn((m, k), generator=g, device=device) * 0.5).to(torch.bfloat16)
            ref_fp32 = torch.mm(x.float(), w.float().T)
            for out_fp32 in (False, True):
                ref = ref_fp32 if out_fp32 else ref_fp32.to(torch.bfloat16)
                y_1row = sm121_bf16_gemv_with_mode(x, w, out_fp32, 1)
                y_mma = sm121_bf16_mma_gemv(x, w, out_fp32=out_fp32)
                y_exp4 = sm121_bf16_packed_gemv(x, p_exp4, out_fp32=out_fp32)
                y_exp3 = sm121_bf16_packed_gemv(
                    x, p_exp3, out_fp32=out_fp32, force_splitk=False
                )
                y_huff = (
                    sm121_bf16_packed_gemv(
                        x, p_huff, out_fp32=out_fp32, force_splitk=False
                    )
                    if p_huff is not None
                    else None
                )

                # EXP3 and HUFF reconstruct exact BF16 tiles in-register before
                # the exact same MMA -> MUST be 0-bit identical to uncompressed MMA!
                view_dt = torch.int32 if out_fp32 else torch.uint16
                exp3_vs_mma_diffs = int(
                    (y_exp3.view(view_dt) != y_mma.view(view_dt)).sum().item()
                )
                assert exp3_vs_mma_diffs == 0, (
                    f"EXP3 != MMA for ({n},{k},{kind},M={m},fp32={out_fp32}): "
                    f"{exp3_vs_mma_diffs} diffs"
                )
                if y_huff is not None:
                    huff_vs_mma_diffs = int(
                        (y_huff.view(view_dt) != y_mma.view(view_dt)).sum().item()
                    )
                    assert huff_vs_mma_diffs == 0, (
                        f"HUFF != MMA for ({n},{k},{kind},M={m},fp32={out_fp32}): "
                        f"{huff_vs_mma_diffs} diffs"
                    )
                if p_exp3.warps_k > 1:
                    y_exp3_sk = sm121_bf16_packed_gemv(
                        x, p_exp3, out_fp32=out_fp32, force_splitk=True
                    )
                    sk_diffs = int(
                        (y_exp3_sk.view(view_dt) != y_mma.view(view_dt)).sum().item()
                    )
                    assert sk_diffs == 0, (
                        f"EXP3 split-K != MMA for ({n},{k},{kind},M={m},fp32={out_fp32}): "
                        f"{sk_diffs} diffs"
                    )
                    if p_huff is not None:
                        y_huff_sk = sm121_bf16_packed_gemv(
                            x, p_huff, out_fp32=out_fp32, force_splitk=True
                        )
                        hsk_diffs = int(
                            (y_huff_sk.view(view_dt) != y_mma.view(view_dt)).sum().item()
                        )
                        assert hsk_diffs == 0, (
                            f"HUFF split-K != MMA for ({n},{k},{kind},M={m},fp32={out_fp32}): "
                            f"{hsk_diffs} diffs"
                        )
                if p_exp4.num_exceptions == 0:
                    exp4_vs_mma_diffs = int(
                        (y_exp4.view(view_dt) != y_mma.view(view_dt)).sum().item()
                    )
                    assert exp4_vs_mma_diffs == 0, (
                        f"Zero-exc EXP4 != MMA for ({n},{k},M={m},fp32={out_fp32}): "
                        f"{exp4_vs_mma_diffs} diffs"
                    )

                checks = [
                    ("1row", y_1row),
                    ("mma", y_mma),
                    ("exp4", y_exp4),
                    ("exp3", y_exp3),
                ]
                if y_huff is not None:
                    checks.append(("huff", y_huff))
                for name, y in checks:
                    max_abs, rel, cos = _err_stats(y, ref)
                    rel_tol = 1e-4 if out_fp32 else 4e-3
                    assert rel < rel_tol and cos > 0.999999, (
                        f"{name} failed accuracy for ({n},{k},{kind},M={m},fp32={out_fp32}): "
                        f"max_abs={max_abs:.3e} rel={rel:.3e} cos={cos:.8f}"
                    )
        print(
            f"  PASS ({n:4d}x{k:4d} {kind:14s}): M in (1,2,5,6,8), BF16+FP32, "
            f"EXP3==MMA 0-bit diff, EXP4 exc={p_exp4.num_exceptions}"
        )
    print("  PASS: All GEMV exactness checks passed.\n")


def test_custom_op_and_cudagraph(device: torch.device, *, include_huff: bool = False) -> None:
    print("=== 3. Custom Op Dispatch, Prefix Exclude, Weakref GC & CUDA Graph ===")
    n, k, m = 1536, 5632, 6
    w = _make_realistic_weight(n, k, "student_t", device, seed=42)
    x = (torch.randn((m, k), device=device) * 0.5).to(torch.bfloat16)
    ref = torch.mm(x.float(), w.float().T)

    saved = {
        k_env: os.environ.get(k_env)
        for k_env in (
            ENV_SM121_BF16_MMA_DECODE,
            ENV_SM121_BF16_LOSSLESS_PACK,
            ENV_SM121_BF16_PACK_MIN_N,
            ENV_SM121_BF16_PACK_MIN_K,
            ENV_SM121_BF16_PACK_EXCLUDE,
        )
    }
    try:
        os.environ[ENV_SM121_BF16_PACK_MIN_N] = "768"
        os.environ.pop(ENV_SM121_BF16_PACK_MIN_K, None)
        os.environ[ENV_SM121_BF16_PACK_EXCLUDE] = "skip_me"

        # 3a. Prefix exclusion persists into lazy op dispatch
        clear_packed_cache()
        os.environ[ENV_SM121_BF16_MMA_DECODE] = "0"
        os.environ[ENV_SM121_BF16_LOSSLESS_PACK] = "exp3"
        w_skip = _make_realistic_weight(768, 5632, "gaussian", device, seed=99)
        assert maybe_pack_bf16_weight(w_skip, prefix="layers.0.skip_me") is None
        _ = torch.ops.vllm.ml5_sm121_bf16_gemv(x, w_skip, False)
        assert len(_PACKED_CACHE) == 0, "Excluded weight should not have been lazily packed!"

        # 3b. Weakref auto-eviction on GC
        w_tmp = _make_realistic_weight(768, 5632, "gaussian", device, seed=101)
        assert maybe_pack_bf16_weight(w_tmp, prefix="layers.0.tmp") is not None
        assert len(_PACKED_CACHE) == 1
        del w_tmp
        gc.collect()
        assert len(_PACKED_CACHE) == 0, "Packed entry was not evicted after weight GC!"

        # 3c. CUDA graph capture & replay for mma, exp4, exp3, auto (+ optional huff)
        cg_cases = [
            ("mma", "1", "0"),
            ("exp4", "0", "exp4"),
            ("exp3", "0", "exp3"),
            ("auto", "0", "auto"),
        ]
        if include_huff:
            cg_cases.append(("huff", "0", "huff"))
        for label, mma_val, pack_val in cg_cases:
            clear_packed_cache()
            os.environ[ENV_SM121_BF16_MMA_DECODE] = mma_val
            os.environ[ENV_SM121_BF16_LOSSLESS_PACK] = pack_val

            # Eager warmup (packs weight if lossless_pack enabled)
            y_eager = torch.ops.vllm.ml5_sm121_bf16_gemv(x, w, True)
            torch.cuda.synchronize()
            if pack_val in ("exp3", "exp4", "huff", "auto"):
                assert len(_PACKED_CACHE) == 1, f"{label} did not populate cache!"

            g_in = x.clone()
            g_out = torch.empty_like(y_eager)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                tmp = torch.ops.vllm.ml5_sm121_bf16_gemv(g_in, w, True)
                g_out.copy_(tmp)
            graph.replay()
            torch.cuda.synchronize()

            cg_diffs = int((g_out.view(torch.int32) != y_eager.view(torch.int32)).sum().item())
            max_abs, rel, cos = _err_stats(g_out, ref)
            print(
                f"  [{label:4s} CUDA Graph] eager==replay diffs={cg_diffs}, "
                f"vs_fp32 rel={rel:.3e} cos={cos:.8f}"
            )
            assert cg_diffs == 0, f"{label} CUDA graph replay differed from eager!"
            assert rel < 1e-4

        # 3c2. Auto mode shape + exception/escape fallback verification
        assert select_auto_pack_candidate(896, 5632) == "plain"
        assert select_auto_pack_candidate(1088, 5632) == "plain"
        assert select_auto_pack_candidate(1536, 5632) == "exp4"
        assert select_auto_pack_candidate(3840, 5632) == "exp4"
        assert select_auto_pack_candidate(5632, 320) == "exp4"
        assert select_auto_pack_candidate(5632, 896) == "exp4"
        assert select_auto_pack_candidate(5632, 1024) == "exp4"
        assert select_auto_pack_candidate(32768, 5632) == "exp3"

        clear_packed_cache()
        os.environ[ENV_SM121_BF16_MMA_DECODE] = "0"
        os.environ[ENV_SM121_BF16_LOSSLESS_PACK] = "auto"
        assert get_sm121_bf16_lossless_pack_mode() == "auto"

        # (i) Wave-tail shared.w1 (896x5632) -> skips packing completely (plain, 0 VRAM)
        w_auto_sh1 = _make_realistic_weight(896, 5632, "gaussian", device, seed=201)
        assert maybe_pack_bf16_weight(w_auto_sh1, prefix="layers.5.shared_experts.w1") is None
        _ = torch.ops.vllm.ml5_sm121_bf16_gemv(x, w_auto_sh1, False)
        assert len(_PACKED_CACHE) == 0, "auto must not pack shared.w1 896x5632"

        # (ii) Low-exc 1536x5632 (dsa.qkv_proj) -> selects exp4
        w_auto_qkv = _make_realistic_weight(1536, 5632, "gaussian", device, seed=202)
        p_qkv = maybe_pack_bf16_weight(w_auto_qkv, prefix="layers.5.self_attn.qkv_proj")
        assert p_qkv is not None and p_qkv.mode == "exp4", f"expected exp4, got {p_qkv}"

        # (iii) Per-row scale spread (high exp4 exc > 0.5%, low per-row exp3 esc ~2%) -> falls back to exp3
        w_auto_dw1 = _make_realistic_weight(1536, 5632, "gaussian", device, seed=203).float()
        row_scales = (2.0 ** torch.linspace(-6, 6, 16, device=device)).repeat(1536 // 16)
        w_auto_dw1 = (w_auto_dw1 * row_scales[:, None]).to(torch.bfloat16).contiguous()
        p_dw1 = maybe_pack_bf16_weight(w_auto_dw1, prefix="layers.1.mlp.w1")
        assert p_dw1 is not None and p_dw1.mode == "exp3", f"expected exp3 fallback, got {p_dw1}"

        # (iv) Extreme per-row escape rate (> 8%, like early shared.w2/dense.w2) -> skips packing to plain
        w_auto_hi = _make_realistic_weight(1536, 896, "high_exc", device, seed=204)
        n_before = len(_PACKED_CACHE)
        assert maybe_pack_bf16_weight(w_auto_hi, prefix="layers.5.shared_experts.w2") is None
        x_896 = (torch.randn((m, 896), device=device) * 0.5).to(torch.bfloat16)
        y_hi = torch.ops.vllm.ml5_sm121_bf16_gemv(x_896, w_auto_hi, True)
        assert len(_PACKED_CACHE) == n_before, "auto must not cache high-escape plain fallback"
        _, rel_hi, _ = _err_stats(y_hi, torch.mm(x_896.float(), w_auto_hi.float().T))
        assert rel_hi < 1e-4

        # (v) Explicit exp4 on high-exc tensor probes first and falls back to exp3
        clear_packed_cache()
        os.environ[ENV_SM121_BF16_LOSSLESS_PACK] = "exp4"
        p_exp4_fb = maybe_pack_bf16_weight(w_auto_dw1, prefix="layers.1.mlp.w1")
        assert p_exp4_fb is not None and p_exp4_fb.mode == "exp3"
        print("  [auto mode policy & fallbacks] shared.w1->plain, qkv->exp4, row-spread->exp3, high-esc->plain PASS")

        # 3d. Split-K wave-tail CUDA graph capture & replay (shared.w1 896x5632)
        sk_modes = ("exp3", "huff") if include_huff else ("exp3",)
        for sk_mode in sk_modes:
            clear_packed_cache()
            os.environ[ENV_SM121_BF16_MMA_DECODE] = "0"
            os.environ[ENV_SM121_BF16_LOSSLESS_PACK] = sk_mode
            w_sh1 = _make_realistic_weight(896, 5632, "student_t", device, seed=55)
            y_sh1_eager = torch.ops.vllm.ml5_sm121_bf16_gemv(x, w_sh1, False)
            torch.cuda.synchronize()
            g_sh1_out = torch.empty_like(y_sh1_eager)
            graph_sh1 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph_sh1):
                tmp_sh1 = torch.ops.vllm.ml5_sm121_bf16_gemv(x, w_sh1, False)
                g_sh1_out.copy_(tmp_sh1)
            graph_sh1.replay()
            torch.cuda.synchronize()
            sh1_diffs = int(
                (g_sh1_out.view(torch.uint16) != y_sh1_eager.view(torch.uint16)).sum().item()
            )
            assert sh1_diffs == 0, f"{sk_mode} split-K CUDA graph differed from eager: {sh1_diffs}"
            print(f"  [{sk_mode} split-K 896x5632 CUDA Graph] eager==replay diffs=0 PASS")

        # 3e. Default MIN_K=256 skips K=192 (moe.up_proj stays on faster multirow_wk1)
        clear_packed_cache()
        os.environ[ENV_SM121_BF16_MMA_DECODE] = "0"
        os.environ[ENV_SM121_BF16_LOSSLESS_PACK] = "exp3"
        w_k192 = _make_realistic_weight(768, 192, "gaussian", device, seed=103)
        assert maybe_pack_bf16_weight(w_k192, prefix="layers.0.up_shard") is None
        x_k192 = (torch.randn((6, 192), device=device) * 0.5).to(torch.bfloat16)
        _ = torch.ops.vllm.ml5_sm121_bf16_gemv(x_k192, w_k192, True)
        assert len(_PACKED_CACHE) == 0, "K=192 should skip packing under default MIN_K=256"

        # 3f. Capture-time fallback when weight was NOT eagerly packed
        clear_packed_cache()
        os.environ[ENV_SM121_BF16_MMA_DECODE] = "0"
        os.environ[ENV_SM121_BF16_LOSSLESS_PACK] = "exp3"
        g_out2 = torch.empty((m, n), dtype=torch.float32, device=device)
        graph2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph2):
            tmp2 = torch.ops.vllm.ml5_sm121_bf16_gemv(x, w, True)
            g_out2.copy_(tmp2)
        graph2.replay()
        torch.cuda.synchronize()
        _, rel2, _ = _err_stats(g_out2, ref)
        assert rel2 < 1e-4, f"Unpacked capture fallback failed: rel={rel2}"
        print("  [capture fallback] PASS (unpacked weight safely fell back to 1row)")
    finally:
        clear_packed_cache()
        for k_env, v_env in saved.items():
            if v_env is None:
                os.environ.pop(k_env, None)
            else:
                os.environ[k_env] = v_env
    print("  PASS: Dispatch, exclusion, GC, and CUDA graph tests passed.\n")


def _bench_us(fn, warmup: int = 20, iters: int = 120) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) * 1000.0 / iters


def benchmark_tp8_shapes(
    device: torch.device, m_list: list[int], dist_kind: str
) -> None:
    print(f"=== 4. Mistral 5 Flash TP8 Shapes Benchmark (weight dist={dist_kind}) ===")
    # (name, N, K, out_fp32, calls_per_round)
    tp8_shapes = [
        ("gdp.wqkv_gate", 3840, 5632, False, 40),
        ("lm_head", 32768, 5632, True, 1),
        ("dsa.wqkv", 1536, 5632, False, 14),
        ("dsa.o_proj", 5632, 1024, False, 14),
        ("dsa.wq_b_repl", 1024, 5632, False, 14),
        ("shared.w1", 896, 5632, False, 36),
        ("shared.w2", 5632, 896, True, 36),
        ("dense.w1", 2816, 5632, False, 4),
        ("dense.w2", 5632, 2816, False, 4),
        ("gdp.o_proj", 5632, 320, False, 40),
        ("moe.up_proj", 5632, 192, True, 36),
        ("draft.eagle", 5632, 1408, False, 3),
    ]

    for m in m_list:
        print(f"\n--- M = {m} ---")
        print(
            f"{'Shape':<15} {'NxK':<11} {'calls':>5} | "
            f"{'1row us':>8} {'GB/s':>6} | "
            f"{'mma us':>8} {'GB/s':>6} | "
            f"{'exp4 us':>8} {'effGB':>6} {'b/w':>5} | "
            f"{'exp3 us':>8} {'effGB':>6} {'b/w':>5}"
        )
        tot_1row = tot_mma = tot_exp4 = tot_exp3 = 0.0
        for name, n, k, out_fp32, calls in tp8_shapes:
            w = _make_realistic_weight(n, k, dist_kind, device, seed=n + k)
            x = (torch.randn((m, k), device=device) * 0.5).to(torch.bfloat16)
            p4 = pack_bf16_weight(w, mode="exp4")
            p3 = pack_bf16_weight(w, mode="exp3")
            raw_bytes = 2.0 * n * k

            t_1row = _bench_us(lambda: sm121_bf16_gemv_with_mode(x, w, out_fp32, 1))
            t_mma = _bench_us(lambda: sm121_bf16_mma_gemv(x, w, out_fp32=out_fp32))
            t_exp4 = _bench_us(lambda: sm121_bf16_packed_gemv(x, p4, out_fp32=out_fp32))
            t_exp3 = _bench_us(lambda: sm121_bf16_packed_gemv(x, p3, out_fp32=out_fp32))

            g_1row = raw_bytes / (t_1row * 1e3)
            g_mma = raw_bytes / (t_mma * 1e3)
            g_exp4 = raw_bytes / (t_exp4 * 1e3)
            g_exp3 = raw_bytes / (t_exp3 * 1e3)

            if name != "dsa.wq_b_repl":
                tot_1row += t_1row * calls / 1000.0
                tot_mma += t_mma * calls / 1000.0
                tot_exp4 += t_exp4 * calls / 1000.0
                tot_exp3 += t_exp3 * calls / 1000.0

            print(
                f"{name:<15} {n:5d}x{k:<5d} {calls:5d} | "
                f"{t_1row:8.1f} {g_1row:6.0f} | "
                f"{t_mma:8.1f} {g_mma:6.0f} | "
                f"{t_exp4:8.1f} {g_exp4:6.0f} {p4.bits_per_weight:5.2f} | "
                f"{t_exp3:8.1f} {g_exp3:6.0f} {p3.bits_per_weight:5.2f}"
            )
            del w, x, p4, p3
        print(
            f"TOTAL (excl wq_b_repl): "
            f"1row={tot_1row:.2f} ms | mma={tot_mma:.2f} ms ({tot_mma - tot_1row:+.2f} ms) | "
            f"exp4={tot_exp4:.2f} ms ({tot_exp4 - tot_1row:+.2f} ms) | "
            f"exp3={tot_exp3:.2f} ms ({tot_exp3 - tot_1row:+.2f} ms)"
        )


def _bench_us_cold(fns: list, warmup: int = 12, iters: int = 80) -> float:
    """Cycle through >=80 MB of distinct weight copies inside a CUDA Graph to
    eliminate Python/ctypes launch overhead AND L2 cache hits."""
    nc = len(fns)
    # Warm up eagerly before capture
    for fn in fns:
        fn()
    torch.cuda.synchronize()
    # Capture a graph containing `reps` calls cycling across all `nc` copies
    reps = max(nc, min(64, ((iters + nc - 1) // nc) * nc))
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(graph, stream=s):
            for i in range(reps):
                fns[i % nc]()
    torch.cuda.current_stream().wait_stream(s)
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    n_replays = max(3, (iters + reps - 1) // reps)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(n_replays):
        graph.replay()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) * 1000.0 / (n_replays * reps)


def _bench_us_l2_cold(
    fn, flush_buf: torch.Tensor, warmup: int = 6, iters: int = 31
) -> float:
    """Measure median single-call CUDA-graph replay latency after a read-only
    64 MB L2 cache eviction before EVERY call, matching live 46-layer cold-DRAM
    traffic with ZERO dirty L2 writebacks bleeding into the timed kernel."""
    fn()
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(graph, stream=s):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    for _ in range(warmup):
        _ = flush_buf.sum()
        torch.cuda.synchronize()
        graph.replay()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    times_us: list[float] = []
    for _ in range(iters):
        _ = flush_buf.sum()
        torch.cuda.synchronize()
        ev0.record()
        graph.replay()
        ev1.record()
        torch.cuda.synchronize()
        times_us.append(ev0.elapsed_time(ev1) * 1000.0)
    times_us.sort()
    return times_us[len(times_us) // 2]


def benchmark_real_checkpoint(
    ckpt_dir: str, device: torch.device, m_list: list[int], flush_l2: bool = True
) -> None:
    """Load real Mistral 5 Flash TP8-sharded BF16 weights from safetensors, verify
    0-bit-diff round-trip & exact GEMV vs FP32, report real compression ratio &
    extra GPU VRAM, and benchmark 1row / mma / exp4 / exp3 cold from DRAM."""
    import json
    from safetensors import safe_open

    ckpt = Path(ckpt_dir)
    idx_path = ckpt / "consolidated.safetensors.index.json"
    assert idx_path.is_file(), f"Missing {idx_path}"
    weight_map = json.loads(idx_path.read_text())["weight_map"]

    def _load(key: str) -> torch.Tensor:
        fpath = ckpt / weight_map[key]
        with safe_open(str(fpath), framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    def _shard_row(t: torch.Tensor, tp: int = 8) -> torch.Tensor:
        return t[: t.shape[0] // tp, :].contiguous()

    def _shard_col(t: torch.Tensor, tp: int = 8) -> torch.Tensor:
        return t[:, : t.shape[1] // tp].contiguous()

    print(f"\n=== 5. REAL Mistral 5 Flash TP8 Checkpoint Audit & Cold-DRAM Bench ===")
    print(f"Checkpoint: {ckpt_dir}")

    # Auto-discover early/late dense.w2 and shared.w2 layer indices from weight_map
    dense_w2_layers = sorted(
        int(k.split(".")[1])
        for k in weight_map
        if k.startswith("layers.") and k.endswith(".ffn.ffn.w2.weight")
    )
    shared_w2_layers = sorted(
        int(k.split(".")[1])
        for k in weight_map
        if k.startswith("layers.") and k.endswith(".shared_experts.w2.weight")
    )
    dw2_early = dense_w2_layers[0] if dense_w2_layers else 1
    dw2_late = dense_w2_layers[-1] if len(dense_w2_layers) > 1 else dw2_early
    sw2_early = shared_w2_layers[0] if shared_w2_layers else 5
    sw2_late = shared_w2_layers[-1] if len(shared_w2_layers) > 1 else sw2_early

    # Assemble exact rank-0 TP8 live weight tensors for every target + draft matrix.
    # Note: SparseMQA has 1 replicated KV head (wk=256, wv=256) + TP-sharded wq (8192/8=1024)
    # -> real TP8 dsa.qkv_proj is 1536x5632 (96 tiles = exact 2x48 SMs).
    real_specs: list[tuple[str, torch.Tensor, bool, int]] = [
        (
            "gdp.wqkv_gate",
            torch.cat(
                [
                    _shard_row(_load("layers.0.attention.wq.weight")),
                    _shard_row(_load("layers.0.attention.wk.weight")),
                    _shard_row(_load("layers.0.attention.wv.weight")),
                    _shard_row(_load("layers.0.attention.wo_gate.weight")),
                ],
                dim=0,
            ),
            False,
            40,
        ),
        ("gdp.o_proj", _shard_col(_load("layers.0.attention.wo.weight")), False, 40),
        ("dense.w1", _shard_row(_load("layers.1.ffn.ffn.w1.weight")), False, 4),
        (
            f"dense.w2.L{dw2_early}",
            _shard_col(_load(f"layers.{dw2_early}.ffn.ffn.w2.weight")),
            False,
            2,
        ),
        (
            f"dense.w2.L{dw2_late}",
            _shard_col(_load(f"layers.{dw2_late}.ffn.ffn.w2.weight")),
            False,
            2,
        ),
        (
            "dsa.qkv_proj",
            torch.cat(
                [
                    _shard_row(_load("layers.5.attention.wq.weight")),
                    _load("layers.5.attention.wk.weight").contiguous(),
                    _load("layers.5.attention.wv.weight").contiguous(),
                ],
                dim=0,
            ),
            False,
            13,
        ),
        ("dsa.o_proj", _shard_col(_load("layers.5.attention.wo.weight")), False, 13),
        ("shared.w1", _shard_row(_load("layers.5.shared_experts.w1.weight")), False, 36),
        (
            f"shared.w2.L{sw2_early}",
            _shard_col(_load(f"layers.{sw2_early}.shared_experts.w2.weight")),
            True,
            12,
        ),
        (
            f"shared.w2.L{sw2_late}",
            _shard_col(_load(f"layers.{sw2_late}.shared_experts.w2.weight")),
            True,
            24,
        ),
        (
            "moe.up_proj",
            _shard_col(_load("layers.5.routed_expert_up_proj.weight")),
            True,
            36,
        ),
        ("target.lm_head", _shard_row(_load("output.weight")), True, 1),
        ("mtp.linear", _shard_col(_load("mtp_linear.weight")), False, 3),
    ]

    # 5a. Compression ratio, exactness (bits), auto choice, and projected extra VRAM
    print(
        f"\n{'Matrix':<15} {'TP8 NxK':<11} {'Calls':>5} {'RawMB':>6} | "
        f"{'EXP4 b/w':>8} {'Exc%':>6} | "
        f"{'EXP3 b/w':>8} {'Esc%':>6} | "
        f"{'AUTO':>5} {'AutoMB':>6}"
    )
    tot_raw_mb = 0.0
    tot_exp4_mb = 0.0
    tot_exp3_mb = 0.0
    tot_auto_mb = 0.0
    gpu_entries = []
    for name, w_cpu, out_fp32, calls in real_specs:
        assert w_cpu.dtype == torch.bfloat16, f"{name} dtype={w_cpu.dtype}"
        n, k = int(w_cpu.shape[0]), int(w_cpu.shape[1])
        w = w_cpu.to(device).contiguous()
        p4 = pack_bf16_weight(w, mode="exp4")
        p3 = pack_bf16_weight(w, mode="exp3")
        pa = pack_bf16_weight_auto(w, prefix=name) if k >= 256 else None
        d4 = int((unpack_bf16_weight(p4).view(torch.uint16) != w.view(torch.uint16)).sum().item())
        d3 = int((unpack_bf16_weight(p3).view(torch.uint16) != w.view(torch.uint16)).sum().item())
        assert d4 == 0 and d3 == 0, f"Bit mismatch on real {name}: d4={d4}, d3={d3}"

        # GEMV exactness at M=6 against FP32 reference + EXP3 vs MMA bit diff
        g = torch.Generator(device=device).manual_seed(777 + n + k)
        x6 = (torch.randn((6, k), generator=g, device=device) * 0.5).to(torch.bfloat16)
        ref = torch.mm(x6.float(), w.float().T)
        ref_t = ref if out_fp32 else ref.to(torch.bfloat16)
        y_mma = sm121_bf16_mma_gemv(x6, w, out_fp32=out_fp32)
        y_exp4 = sm121_bf16_packed_gemv(x6, p4, out_fp32=out_fp32)
        y_exp3 = sm121_bf16_packed_gemv(x6, p3, out_fp32=out_fp32)
        vdt = torch.int32 if out_fp32 else torch.uint16
        mma_e3_diff = int((y_exp3.view(vdt) != y_mma.view(vdt)).sum().item())
        assert mma_e3_diff == 0, f"Real {name}: EXP3={mma_e3_diff} diffs vs MMA"
        for tag, yy in (("mma", y_mma), ("exp4", y_exp4), ("exp3", y_exp3)):
            _, rel, cos = _err_stats(yy, ref_t)
            tol = 1e-4 if out_fp32 else 4e-3
            assert rel < tol and cos > 0.999999, f"Real {name} {tag}: rel={rel} cos={cos}"

        raw_mb = p4.raw_bytes / 1e6
        e4_mb = p4.packed_bytes / 1e6
        e3_mb = p3.packed_bytes / 1e6
        auto_choice = "plain" if pa is None else pa.mode
        auto_mb = 0.0 if pa is None else (pa.packed_bytes / 1e6)
        if name != "mtp.linear":
            tot_raw_mb += raw_mb * calls
            tot_exp4_mb += e4_mb * calls
            tot_exp3_mb += e3_mb * calls
            tot_auto_mb += auto_mb * calls
        print(
            f"{name:<15} {n:5d}x{k:<5d} {calls:5d} {raw_mb:6.1f} | "
            f"{p4.bits_per_weight:8.3f} {100*p4.exception_rate:5.3f}% | "
            f"{p3.bits_per_weight:8.3f} {100*p3.exception_rate:5.2f}% | "
            f"{auto_choice:>5} {auto_mb:6.1f}"
        )
        gpu_entries.append((name, w_cpu, out_fp32, calls, auto_choice))
        del w, p4, p3, pa, x6, ref, y_mma, y_exp4, y_exp3
        torch.cuda.empty_cache()

    print(
        f"\nProjected rank-0 target BF16 pack-eligible footprint:\n"
        f"  Raw BF16 : {tot_raw_mb:7.1f} MB\n"
        f"  EXP4 pack: {tot_exp4_mb:7.1f} MB ({tot_exp4_mb/tot_raw_mb:.4f}x) -> extra VRAM +{tot_exp4_mb/1024:.2f} GiB/rank\n"
        f"  EXP3 pack: {tot_exp3_mb:7.1f} MB ({tot_exp3_mb/tot_raw_mb:.4f}x) -> extra VRAM +{tot_exp3_mb/1024:.2f} GiB/rank\n"
        f"  AUTO pack: {tot_auto_mb:7.1f} MB ({tot_auto_mb/tot_raw_mb:.4f}x) -> extra VRAM +{tot_auto_mb/1024:.2f} GiB/rank"
    )

    # 5b. Cold-DRAM microbenchmark at requested M values
    flush_buf = (
        torch.ones((16 * 1024 * 1024,), dtype=torch.int32, device=device)
        if flush_l2
        else None
    )
    for m in m_list:
        mode_lbl = "L2-FLUSHED COLD-DRAM" if flush_l2 else "CYCLIC COLD-DRAM"
        print(f"\n--- REAL WEIGHTS {mode_lbl} BENCH: M = {m} ---")
        print(
            f"{'Matrix':<15} {'NxK':<11} {'Cp':>2} {'Calls':>5} {'Auto':>5} | "
            f"{'plain us':>8} {'GB/s':>5} | "
            f"{'exp4 us':>8} {'effGB':>5} | "
            f"{'exp3 us':>8} {'effGB':>5} | "
            f"{'auto us':>8} {'effGB':>5}"
        )
        tot_1row = tot_exp4 = tot_exp3 = tot_auto = 0.0
        for name, w_cpu, out_fp32, calls, auto_choice in gpu_entries:
            n, k = int(w_cpu.shape[0]), int(w_cpu.shape[1])
            raw_bytes = 2.0 * n * k
            x = (torch.randn((m, k), device=device) * 0.5).to(torch.bfloat16)
            if flush_buf is not None:
                copies = 1
                w0 = w_cpu.to(device).contiguous()
                p4_0 = pack_bf16_weight(w0, mode="exp4")
                p3_0 = pack_bf16_weight(w0, mode="exp3")
                t_1row = _bench_us_l2_cold(
                    lambda: sm121_bf16_gemv_with_mode(x, w0, out_fp32, 1), flush_buf
                )
                t_exp4 = _bench_us_l2_cold(
                    lambda: sm121_bf16_packed_gemv(x, p4_0, out_fp32=out_fp32),
                    flush_buf,
                )
                t_exp3 = _bench_us_l2_cold(
                    lambda: sm121_bf16_packed_gemv(x, p3_0, out_fp32=out_fp32),
                    flush_buf,
                )
                del w0, p4_0, p3_0
            else:
                copies = max(1, min(24, math.ceil(80e6 / raw_bytes)))
                w_list = [w_cpu.to(device).contiguous() for _ in range(copies)]
                p4_list = [pack_bf16_weight(wi, mode="exp4") for wi in w_list]
                p3_list = [pack_bf16_weight(wi, mode="exp3") for wi in w_list]

                t_1row = _bench_us_cold(
                    [lambda wi=wi: sm121_bf16_gemv_with_mode(x, wi, out_fp32, 1) for wi in w_list]
                )
                t_exp4 = _bench_us_cold(
                    [lambda pi=pi: sm121_bf16_packed_gemv(x, pi, out_fp32=out_fp32) for pi in p4_list]
                )
                t_exp3 = _bench_us_cold(
                    [lambda pi=pi: sm121_bf16_packed_gemv(x, pi, out_fp32=out_fp32) for pi in p3_list]
                )
                del w_list, p4_list, p3_list

            t_auto = (
                t_1row
                if auto_choice == "plain"
                else (t_exp4 if auto_choice == "exp4" else t_exp3)
            )
            g_1row = raw_bytes / (t_1row * 1e3)
            g_exp4 = raw_bytes / (t_exp4 * 1e3)
            g_exp3 = raw_bytes / (t_exp3 * 1e3)
            g_auto = raw_bytes / (t_auto * 1e3)

            if name != "mtp.linear":
                tot_1row += t_1row * calls / 1000.0
                tot_exp4 += t_exp4 * calls / 1000.0
                tot_exp3 += t_exp3 * calls / 1000.0
                tot_auto += t_auto * calls / 1000.0

            print(
                f"{name:<15} {n:5d}x{k:<5d} {copies:2d} {calls:5d} {auto_choice:>5} | "
                f"{t_1row:8.1f} {g_1row:5.0f} | "
                f"{t_exp4:8.1f} {g_exp4:5.0f} | "
                f"{t_exp3:8.1f} {g_exp3:5.0f} | "
                f"{t_auto:8.1f} {g_auto:5.0f}"
            )
            del x
            torch.cuda.empty_cache()

        print(
            f"TARGET TOTAL (M={m}): "
            f"plain={tot_1row:.2f} ms | "
            f"exp3={tot_exp3:.2f} ms ({tot_exp3 - tot_1row:+.2f} ms) | "
            f"auto={tot_auto:.2f} ms ({tot_auto - tot_1row:+.2f} ms vs plain, "
            f"{tot_auto - tot_exp3:+.2f} ms vs exp3)"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-m", default="5,6", help="Comma-separated M values to benchmark")
    ap.add_argument(
        "--dist",
        default="student_t",
        choices=("gaussian", "student_t", "multiscale_qkv"),
        help="Synthetic weight distribution for benchmark",
    )
    ap.add_argument("--checkpoint-dir", default="", help="Optional path to BF16 safetensors dir")
    ap.add_argument("--no-flush-l2", action="store_true", help="Use cyclic buffer instead of 48 MB L2 flush")
    ap.add_argument("--include-huff", action="store_true", help="Also compile & test optional HUFF unit")
    ap.add_argument("--skip-bench", action="store_true")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    print(f"Device: {torch.cuda.get_device_name(0)} cap={torch.cuda.get_device_capability(0)}")
    assert warmup_sm121_bf16_gemv(), "sm121_bf16_gemv failed to compile/load"
    assert warmup_sm121_bf16_packed_gemv(), "sm121_bf16_packed_gemv failed to compile/load"

    test_bit_exact_roundtrip(device, include_huff=args.include_huff)
    test_gemv_exactness(device, include_huff=args.include_huff)
    test_custom_op_and_cudagraph(device, include_huff=args.include_huff)
    if not args.include_huff:
        assert len(_HUFF_LIB_CACHE) == 0, "HUFF library must NOT be compiled/loaded when not chosen!"
    m_list = [int(s) for s in args.bench_m.split(",") if s.strip()]
    if not args.skip_bench:
        benchmark_tp8_shapes(device, m_list, args.dist)
    if args.checkpoint_dir:
        benchmark_real_checkpoint(args.checkpoint_dir, device, m_list, flush_l2=not args.no_flush_l2)
    test_plain_small_shapes_bandwidth(device, m_list, run_bench=not args.skip_bench)
    print("ALL TESTS PASSED.")


def test_plain_small_shapes_bandwidth(
    device: torch.device, m_list: list[int], *, run_bench: bool = True
) -> None:
    """Verify exactness & compare plain (0 extra VRAM) BF16 GEMV kernels on
    shared.w1 / shared.w2 / dsa.qkv / dense.w2 / wqkv_gate under BOTH cyclic
    cold-DRAM (no inter-call flush stall) and L2-flushed single-copy timing."""
    print("\n=== 6. Plain BF16 GEMV Bandwidth Study (0 B extra VRAM: mode=1 vs 2 vs 3 vs MMA) ===")
    shapes = [
        ("shared.w1", 896, 5632, False),
        ("shared.w2", 5632, 896, True),
        ("dsa.qkv_proj", 1536, 5632, False),
        ("dense.w2", 5632, 2816, False),
        ("gdp.wqkv_gate", 3840, 5632, False),
    ]
    # Exactness across M=1..8 for mode=2 and mode=3 (and 0-bit-diff check for mode=3 on K=5632)
    for name, n, k, out_fp32 in shapes:
        w = _make_realistic_weight(n, k, "student_t", device, seed=900 + n + k)
        for m in (1, 2, 5, 6, 8):
            x = (torch.randn((m, k), device=device) * 0.5).to(torch.bfloat16)
            ref = torch.mm(x.float(), w.float().T)
            ref_t = ref if out_fp32 else ref.to(torch.bfloat16)
            y1 = sm121_bf16_gemv_with_mode(x, w, out_fp32, 1)
            y2 = sm121_bf16_gemv_with_mode(x, w, out_fp32, 2)
            y3 = sm121_bf16_gemv_with_mode(x, w, out_fp32, 3)
            tol = 1e-4 if out_fp32 else 4e-3
            for tag, yy in (("mode2", y2), ("mode3", y3)):
                _, rel, cos = _err_stats(yy, ref_t)
                assert rel < tol and cos > 0.999999, f"{name} M={m} {tag}: rel={rel} cos={cos}"
            if k > 2048:
                vdt = torch.int32 if out_fp32 else torch.uint16
                diffs = int((y3.view(vdt) != y1.view(vdt)).sum().item())
                assert diffs == 0, f"{name} M={m} mode3 2row<11> vs mode1 1row<11> diffs={diffs}"
        del w
    print("  PASS: mode=2 and mode=3 exact across M=1..8 (mode=3 2row<11> == 1row<11> 0 bit diffs)")
    if not run_bench:
        return

    flush_buf = torch.ones((16 * 1024 * 1024,), dtype=torch.int32, device=device)
    for m in m_list:
        print(f"\n--- PLAIN CYCLIC COLD-DRAM (no flush stall) vs L2-FLUSHED: M = {m} ---")
        print(
            f"{'Shape':<14} {'NxK':<10} {'Cp':>2} | "
            f"{'m1 cyc':>7} {'GB/s':>4} | "
            f"{'m2 cyc':>7} {'GB/s':>4} | "
            f"{'m3 cyc':>7} {'GB/s':>4} | "
            f"{'mma cyc':>7} {'GB/s':>4} | "
            f"{'m1 flsh':>7}"
        )
        for name, n, k, out_fp32 in shapes:
            raw_bytes = 2.0 * n * k
            copies = max(2, min(16, math.ceil(80e6 / raw_bytes)))
            w_list = [
                _make_realistic_weight(n, k, "gaussian", device, seed=1000 + i)
                for i in range(copies)
            ]
            x = (torch.randn((m, k), device=device) * 0.5).to(torch.bfloat16)
            t1 = _bench_us_cold([lambda wi=wi: sm121_bf16_gemv_with_mode(x, wi, out_fp32, 1) for wi in w_list])
            t2 = _bench_us_cold([lambda wi=wi: sm121_bf16_gemv_with_mode(x, wi, out_fp32, 2) for wi in w_list])
            t3 = _bench_us_cold([lambda wi=wi: sm121_bf16_gemv_with_mode(x, wi, out_fp32, 3) for wi in w_list])
            tm = _bench_us_cold([lambda wi=wi: sm121_bf16_mma_gemv(x, wi, out_fp32=out_fp32) for wi in w_list])
            t1_f = _bench_us_l2_cold(lambda: sm121_bf16_gemv_with_mode(x, w_list[0], out_fp32, 1), flush_buf)
            gb = lambda t: raw_bytes / (t * 1e3)
            print(
                f"{name:<14} {n:4d}x{k:<4d}  {copies:2d} | "
                f"{t1:7.1f} {gb(t1):4.0f} | "
                f"{t2:7.1f} {gb(t2):4.0f} | "
                f"{t3:7.1f} {gb(t3):4.0f} | "
                f"{tm:7.1f} {gb(tm):4.0f} | "
                f"{t1_f:7.1f}"
            )
            del w_list, x
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
