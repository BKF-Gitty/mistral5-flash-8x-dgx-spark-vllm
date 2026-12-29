#!/usr/bin/env python3
"""Single-GB10 exactness (vs FP32 reference) & cold-L2 GB/s benchmark for EVERY
custom GEMV / small-M linear kernel at Mistral 5 Flash TP8 shapes.

Run inside ``nemochonk-vllm:ead53fb`` (with ``overlay/`` applied) on one GB10
GPU (e.g. one node while the server is stopped). No model weights required.

Covers:
  1. SM121 exact BF16 GEMV (``ml5_sm121_bf16_gemv`` / ``_sm121_bf16_gemv.cu``):
     All 17 TP8 linear shapes (including ``moe.up_proj_tp8 (5632, 192)``,
     ``gdp.o_proj (5632, 320)``, ``mtp.eagle_lin (5632, 1408)``,
     ``moe.up_proj (5632, 1536)``, ``moe.shared.w1 (896, 5632)``, and
     ``indexer.wq_b (1024, 5632)``) across M=1..8, FP32 (<2e-5) & BF16
     (<=1 ULP) exactness vs FP32 reference, old vs new (``TP8_TUNE=0`` vs
     ``TP8_TUNE=1``, plus pre-TP8 ``WK=4`` on K=192/320) cold-L2 GB/s vs cuBLAS,
     ``UnquantizedLinearMethod.apply`` routing for K=192 & K=320, and startup
     fallback warning-once verification.
  2. SM121 MXFP8 W8A16 decode (``sm121_fp8_decode.py`` + ``B12xMxfp8LinearKernel``
     + ``Mxfp8OnlineLinearMethod``):
     - Direct kernel unit tests for ALL K%128 remainders (0, 32, 64, 96) in both
       nosmem (K<=1024) and smem (K>1024) paths, with both K_pad==K and padded
       K_pad=align128(K), verified for BOTH old (``TP8_TUNE=0``) and new
       (``TP8_TUNE=1``) against exact dequantized FP32 reference.
     - All 13 MXFP8-quantized TP8 shapes (including ``gdp.o_proj (5632, 320)``
       AND sharded ``moe.up_proj_tp8 (5632, 192)``!) via real
       ``Mxfp8OnlineLinearMethod`` + ``B12xMxfp8LinearKernel`` — asserting
       ``_sm121_fast_mxfp8_decode == True`` on EVERY shape, verifying M<=8
       CUDA graph decode + M=16/64 prefill handoff vs FP32 reference, startup
       fallback warning-once, and old vs new cold-L2 GB/s vs b12x W8A8.
  3. MoE Router ``GateLinear (512, 5632)`` (BF16->FP32: ``ll_bf16_gemm`` vs
     ``ml5_sm121_bf16_gemv`` vs cuBLAS) & GDP ``w_decay_beta (20, 5632)``
     (BF16->BF16: ``ll_bf16_gemm`` at TP8 N=20 vs ``ml5_sm121_bf16_gemv`` vs cuBLAS).
  4. Draft FR-Spec NVFP4 Marlin ``lm_head`` at TP8 ``(12288, 5632)`` and full
     NVFP4 draft head ``(32768, 5632)`` -> FP32 logits: exactness vs FP32 ref +
     cold-L2 GB/s.
  5. TP8 glue-fusion & wide-residual A/B checks:
     - Fused GDP Householder decode at ``H=HV=5``: old (``bv=2``) vs new
       (``VLLM_MISTRAL5_GDP_FUSED_BV1=1``, ``bv=1``) bit-exactness + graph us/call.
     - Fused draft local-argmax+LSE + post-AG reduce at ``tp_size=8, V_local=12288``.
     - Fused wide-residual ``M=5`` old (``grid_x=8``) vs new (``grid_x=4``)
       simulated-peer exactness (plus multi-row M=5,7,9 WAR-race check) + us/call.
"""

from __future__ import annotations

import argparse
import ctypes
import logging
import math
import os
import statistics
import time
from typing import Any, Callable

import torch
import torch.nn.functional as F

PEAK_GB_S = 273.0  # GB10 LPDDR5x theoretical ceiling


def _parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _choose_cold_copies(weight_bytes: int, target_bytes: int = 72 * 1024 * 1024) -> int:
    """Pick enough rotating weight copies to exceed GB10's 24 MiB L2 cache."""
    if weight_bytes <= 0:
        return 4
    nc = max(2, math.ceil(target_bytes / weight_bytes))
    max_by_mem = max(2, (1536 * 1024 * 1024) // max(1, weight_bytes))
    return min(nc, 256, max_by_mem)


def _bench_cold_graph(
    fn: Callable[[int], Any],
    ncopies: int,
    *,
    warmup: int = 3,
    iters: int = 11,
) -> float:
    """Capture ``ncopies`` rotating-weight invocations in a CUDA graph and return median us/call."""
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        fn(0)
        if ncopies > 1:
            fn(1)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(g, stream=stream):
        for i in range(ncopies):
            fn(i)
    torch.cuda.synchronize()

    with torch.cuda.stream(stream):
        for _ in range(warmup):
            g.replay()
    torch.cuda.synchronize()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    samples: list[float] = []
    with torch.cuda.stream(stream):
        for _ in range(iters):
            ev_s.record(stream)
            g.replay()
            ev_e.record(stream)
            stream.synchronize()
            samples.append(ev_s.elapsed_time(ev_e) * 1000.0 / ncopies)
    del g
    return statistics.median(samples)


def _check_bf16_exact_vs_fp32(
    y: torch.Tensor, ref_f32: torch.Tensor, label: str
) -> tuple[float, float]:
    """Assert BF16 output is within 1 ULP of FP32 reference; return (max_abs, max_excess_ulp)."""
    assert y.dtype == torch.bfloat16, f"{label}: expected bf16, got {y.dtype}"
    ref_bf16 = ref_f32.bfloat16()
    inf_t = torch.tensor(float("inf"), device=y.device, dtype=torch.bfloat16)
    ulp = (torch.nextafter(ref_bf16.abs(), inf_t) - ref_bf16.abs()).float()
    diff_f32 = (y.float() - ref_f32).abs()
    excess = (diff_f32 - (0.501 * ulp + 2e-5)).max().item()
    max_abs = diff_f32.max().item()
    assert excess <= 0.0, f"{label}: BF16 exceeded 1 ULP (excess={excess:.3e}, max_abs={max_abs:.3e})"
    return max_abs, excess


def _dequant_mxfp8_rowmajor(
    values_fp8: torch.Tensor, scale_rows_u8: torch.Tensor, k_logical: int
) -> torch.Tensor:
    """Exact FP32 dequantization of row-major [N, K_pad] E4M3 + [N, K_pad/32] E8M0."""
    n, k_pad = values_fp8.shape
    w_f32 = values_fp8.view(torch.float8_e4m3fn).float()
    sf_u8 = scale_rows_u8.view(torch.uint8).reshape(n, k_pad // 32).to(torch.int32)
    sf_f32 = torch.where(
        sf_u8 == 0,
        torch.zeros_like(sf_u8, dtype=torch.float32),
        torch.ldexp(torch.ones_like(sf_u8, dtype=torch.float32), sf_u8 - 127),
    )
    deq = w_f32.view(n, k_pad // 32, 32) * sf_f32.unsqueeze(-1)
    return deq.view(n, k_pad)[:, :k_logical].contiguous()


def _quantize_synthetic_mxfp8(
    w_f32: torch.Tensor, k_pad: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] FP32 into row-major [N, K_pad] E4M3 + [N, K_pad/32] uint8 E8M0."""
    n, k = w_f32.shape
    assert k % 32 == 0 and k_pad >= k and k_pad % 32 == 0
    if k_pad > k:
        w_pad = F.pad(w_f32, (0, k_pad - k))
    else:
        w_pad = w_f32
    blocks = w_pad.view(n, k_pad // 32, 32)
    amax = blocks.abs().amax(dim=-1)
    # Match E8M0 round-up exponent encoding (max E4M3 = 448.0)
    scaled = amax / 448.0
    bits = scaled.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    round_up = ((mant != 0) & ((exp != 0) | (mant > 0x400000))).to(torch.int32)
    e8m0 = (exp + round_up).clamp(0, 254)
    inv_sc = torch.where(
        e8m0 == 0,
        torch.zeros_like(e8m0, dtype=torch.float32),
        torch.ldexp(torch.ones_like(e8m0, dtype=torch.float32), 127 - e8m0),
    )
    q = (blocks * inv_sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(n, k_pad).contiguous(), e8m0.to(torch.uint8).contiguous()


def run_section_bf16_gemv(bench_ms: list[int], iters: int) -> None:
    print("\n" + "=" * 124)
    print("SECTION 1: SM121 EXACT BF16 GEMV (_sm121_bf16_gemv.cu) — ALL TP8 SHAPES (OLD vs NEW)")
    print("=" * 124)

    from vllm.model_executor.layers import linear as linear_mod
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_gemv import (
        ENV_SM121_BF16_TP8_TUNE,
        is_sm121_bf16_decode_enabled,
        is_sm121_bf16_tp8_tune_enabled,
        sm121_bf16_gemv_with_mode,
        warmup_sm121_bf16_gemv,
    )

    assert is_sm121_bf16_decode_enabled()
    os.environ.pop(ENV_SM121_BF16_TP8_TUNE, None)
    assert not is_sm121_bf16_tp8_tune_enabled(), "BF16 TP8 tune flag must default OFF"
    t0 = time.perf_counter()
    assert warmup_sm121_bf16_gemv(), "Failed to compile/load sm121_bf16_gemv"
    print(f"Loaded sm121_bf16_gemv in {time.perf_counter() - t0:.2f}s (TP8_TUNE default OFF)")

    # (role, N, K, out_fp32)
    tp8_bf16_shapes: list[tuple[str, int, int, bool]] = [
        ("gdp.wqkv_gate (40x)", 3840, 5632, False),
        ("gdp.o_proj (40x) [K=320]", 5632, 320, False),
        ("gdp.w_decay_beta (40x)", 20, 5632, False),
        ("dsa.qkv_proj (13x)", 1536, 5632, False),
        ("dsa.o_proj (13x)", 5632, 1024, False),
        ("indexer.wq_b (13x) [N=1024]", 1024, 5632, False),
        ("indexer.wk_w (13x)", 136, 5632, False),
        ("moe.down_proj (37x repl)", 1536, 5632, False),
        ("moe.up_proj (37x repl) [1536]", 5632, 1536, False),
        ("moe.up_proj_tp8 (37x) [K=192]", 5632, 192, False),
        ("moe.shared.w1 (37x) [N=896]", 896, 5632, False),
        ("moe.shared.w2 (37x) [K=896]", 5632, 896, False),
        ("dense_ffn.w1 (4x)", 2816, 5632, False),
        ("dense_ffn.w2 (4x)", 5632, 2816, False),
        ("mtp.eagle_lin (1x) [K=1408]", 5632, 1408, False),
        ("moe.gate (37x FP32)", 512, 5632, True),
        ("target.lm_head (1x FP32)", 32768, 5632, True),
        # Small-N multirow_wk1 RN=1 & odd-N edge coverage
        ("synth_smalln_k192 [RN=1]", 257, 192, False),
        ("synth_smalln_k320 [RN=1]", 513, 320, False),
    ]

    # 1A: Exactness across M=1..8 for BOTH mode=0 (old) and mode=1 (new TP8 tune)
    torch.manual_seed(42)
    for role, n, k, out_fp32 in tp8_bf16_shapes:
        w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * (k**-0.5)
        for m in range(1, 9):
            if n >= 32768 and m not in (1, 4, 5, 8):
                continue
            x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
            ref_f32 = F.linear(x.float(), w.float())
            modes = (-1, 0, 1) if k in (192, 320) else (0, 1)
            for mode in modes:
                y = sm121_bf16_gemv_with_mode(x, w, out_fp32, mode)
                if out_fp32:
                    assert y.dtype == torch.float32
                    err = (y - ref_f32).abs().max().item()
                    assert err < 2e-5, f"{role} ({n},{k}) M={m} mode={mode} FP32 err={err}"
                else:
                    _check_bf16_exact_vs_fp32(
                        y, ref_f32, f"{role} ({n},{k}) M={m} mode={mode}"
                    )
    print(
        f"PASS 1A: Exactness verified for all {len(tp8_bf16_shapes)} TP8 BF16 shapes "
        f"x M=1..8 in old (mode=0) AND new (mode=1) kernels (FP32 < 2e-5, BF16 <= 1 ULP)"
    )

    # 1B: Verify UnquantizedLinearMethod.apply routes BOTH K=192 and K=320 cleanly,
    # and logs ONCE on an ineligible shape (e.g. K=96 < 128).
    method = UnquantizedLinearMethod()
    assert method._use_sm121_bf16_decode
    for k_test in (192, 320):
        lay = torch.nn.Module()
        lay.prefix = f"model.layers.0.test_k{k_test}"
        lay.bias = None
        lay.weight = torch.nn.Parameter(
            torch.randn(5632, k_test, dtype=torch.bfloat16, device="cuda") * (k_test**-0.5)
        )
        method.process_weights_after_loading(lay)
        for m in (1, 4, 8, 16):
            x = torch.randn(m, k_test, dtype=torch.bfloat16, device="cuda")
            y = method.apply(lay, x, None)
            ref = F.linear(x.float(), lay.weight.float())
            _check_bf16_exact_vs_fp32(
                y, ref, f"UnquantizedLinearMethod K={k_test} M={m}"
            )

    # Verify startup fallback warning fires exactly once across repeated layers
    records: list[str] = []

    class _CapHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record.getMessage())

    h = _CapHandler()
    linear_mod.logger.addHandler(h)
    try:
        for layer_idx in (0, 1):
            bad = torch.nn.Module()
            bad.prefix = f"model.layers.{layer_idx}.synthetic_ineligible_bf16"
            bad.bias = None
            bad.weight = torch.nn.Parameter(
                torch.randn(64, 96, dtype=torch.bfloat16, device="cuda")
            )
            method.process_weights_after_loading(bad)
    finally:
        linear_mod.logger.removeHandler(h)
    bf16_warns = [r for r in records if "synthetic_ineligible_bf16" in r]
    assert len(bf16_warns) == 1, f"Expected 1 startup BF16 skip warning, got {bf16_warns}"
    print(
        "PASS 1B: UnquantizedLinearMethod.apply routes K=192 & K=320 to SM121 BF16 GEMV "
        "and logs once at startup on ineligible linears"
    )

    # 1C: Cold-L2 GB/s benchmark: cuBLAS vs Old (TP8_TUNE=0) vs New (TP8_TUNE=1)
    print(
        f"\n{'Shape (N,K)':<29} {'M':>2} {'Out':>4} {'Cp':>3} | "
        f"{'cuBLAS':>8} {'Old':>8} {'New':>8} {'N/O':>6} | "
        f"{'OldGB/s':>7} {'NewGB/s':>7} {'%Pk':>5} | {'OldErr':>8} {'NewErr':>8}"
    )
    print("-" * 124)

    tuned_shapes = {
        (5632, 192),
        (5632, 320),
        (5632, 1408),
        (5632, 1536),
        (896, 5632),
        (1024, 5632),
    }

    for role, n, k, out_fp32 in tp8_bf16_shapes:
        if role.startswith("synth_"):
            continue
        w_bytes = n * k * 2
        nc = _choose_cold_copies(w_bytes)
        ws = [
            torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * (k**-0.5)
            for _ in range(nc)
        ]
        for m in bench_ms:
            x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
            ref_f32 = F.linear(x.float(), ws[0].float())

            os.environ[ENV_SM121_BF16_TP8_TUNE] = "0"
            y_old = torch.ops.vllm.ml5_sm121_bf16_gemv(x, ws[0], out_fp32)
            err_old = (y_old.float() - ref_f32).abs().max().item()
            t_old = _bench_cold_graph(
                lambda i: torch.ops.vllm.ml5_sm121_bf16_gemv(x, ws[i], out_fp32),
                nc,
                iters=iters,
            )

            os.environ[ENV_SM121_BF16_TP8_TUNE] = "1"
            y_new = torch.ops.vllm.ml5_sm121_bf16_gemv(x, ws[0], out_fp32)
            err_new = (y_new.float() - ref_f32).abs().max().item()
            t_new = _bench_cold_graph(
                lambda i: torch.ops.vllm.ml5_sm121_bf16_gemv(x, ws[i], out_fp32),
                nc,
                iters=iters,
            )
            os.environ.pop(ENV_SM121_BF16_TP8_TUNE, None)

            if out_fp32:
                t_cublas = _bench_cold_graph(
                    lambda i: torch.mm(x, ws[i].t(), out_dtype=torch.float32),
                    nc,
                    iters=iters,
                )
            else:
                t_cublas = _bench_cold_graph(
                    lambda i: F.linear(x, ws[i]), nc, iters=iters
                )
            total_bytes = w_bytes + m * k * 2 + m * n * (4 if out_fp32 else 2)
            gb_old = total_bytes / (t_old * 1e-6) / 1e9
            gb_new = total_bytes / (t_new * 1e-6) / 1e9
            out_lbl = "fp32" if out_fp32 else "bf16"
            mark = "*" if (n, k) in tuned_shapes else " "
            print(
                f"{mark}{role:<28} {m:>2d} {out_lbl:>4} {nc:>3d} | "
                f"{t_cublas:>6.1f}us {t_old:>6.1f}us {t_new:>6.1f}us {t_old / t_new:>5.2f}x | "
                f"{gb_old:>7.1f} {gb_new:>7.1f} {100.0 * gb_new / PEAK_GB_S:>4.1f}% | "
                f"{err_old:>8.2e} {err_new:>8.2e}"
            )
            if (n, k) in ((5632, 192), (5632, 320)):
                t_pre = _bench_cold_graph(
                    lambda i: sm121_bf16_gemv_with_mode(x, ws[i], out_fp32, -1),
                    nc,
                    iters=iters,
                )
                gb_pre = total_bytes / (t_pre * 1e-6) / 1e9
                print(
                    f"   └─ pre-TP8 WK=4 baseline:   {t_pre:>6.1f}us "
                    f"({gb_pre:>5.1f} GB/s) -> New speedup vs WK=4: {t_pre / t_new:.2f}x"
                )
        del ws
        torch.cuda.empty_cache()


def run_section_mxfp8_decode(
    qcfg: Any, bench_ms: list[int], iters: int
) -> None:
    print("\n" + "=" * 130)
    print("SECTION 2: SM121 W8A16 MXFP8 DECODE (sm121_fp8_decode.py + B12xMxfp8LinearKernel) — OLD vs NEW")
    print("=" * 130)

    from vllm.model_executor.kernels.linear.mxfp8 import b12x as b12x_mod
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.layers.quantization.online.mxfp8 import (
        Mxfp8OnlineLinearMethod,
    )
    from vllm.models.mistral.mistral_large5.nvidia.sm121_fp8_decode import (
        ENV_SM121_MXFP8_TP8_TUNE,
        is_sm121_fp8_decode_enabled,
        is_sm121_fp8_tp8_tune_enabled,
        warmup_sm121_fp8_decode,
    )
    from vllm.utils.b12x import get_b12x_mxfp8_linear

    assert is_sm121_fp8_decode_enabled()
    os.environ.pop(ENV_SM121_MXFP8_TP8_TUNE, None)
    assert not is_sm121_fp8_tp8_tune_enabled(), "MXFP8 TP8 tune flag must default OFF"
    t0 = time.perf_counter()
    assert warmup_sm121_fp8_decode(), "Failed to build/load sm121_fp8_decode"
    print(f"Loaded sm121_fp8_decode in {time.perf_counter() - t0:.2f}s (TP8_TUNE default OFF)")

    # 2A: Direct kernel unit tests covering ALL K%128 remainders (0, 32, 64, 96)
    # in BOTH nosmem (K<=1024) and smem (K>1024) paths, with K_pad==K and K_pad>K,
    # for BOTH TP8_TUNE=0 (old) and TP8_TUNE=1 (new 256-step / single-sync tail)!
    torch.manual_seed(123)
    tail_cases = [
        # (N, K, K_pad) — nosmem (K <= 1024)
        (256, 32, 32),
        (256, 32, 128),
        (256, 64, 64),
        (256, 64, 128),
        (256, 96, 96),
        (256, 96, 128),
        (256, 160, 160),
        (256, 160, 256),
        (512, 192, 192),
        (512, 192, 256),
        (256, 256, 256),     # exact 256-step
        (256, 288, 384),     # 256 + 32
        (5632, 320, 320),    # TP8 gdp.o_proj unpadded (256 + 64)
        (5632, 320, 384),    # TP8 gdp.o_proj padded to 128
        (256, 480, 512),     # 256 + 128 + 64 + 32
        (5632, 896, 896),    # TP8 shared.w2 (512 + 256 + 128)
        (5632, 1024, 1024),  # TP8 dsa.o_proj
        # smem (K > 1024)
        (256, 1056, 1056),   # +32 tail in smem
        (256, 1056, 1152),   # +32 tail + K_pad > K in smem
        (256, 1088, 1088),   # +64 tail in smem
        (256, 1088, 1152),   # +64 tail + K_pad > K in smem
        (512, 1120, 1120),   # +96 (64+32) tail in smem
        (5632, 1408, 1408),  # TP8 mtp.eagle_lin (2*512 + 256 + 128)
        (2048, 1472, 1536),  # +448 (256+128+64) + RN=2 WARPS=8 smem
        (512, 1504, 1536),   # +480 (256+128+64+32) in smem
        (896, 5632, 5632),   # TP8 shared.w1 (N < 1536 WARPS=4 wave fix)
        (3840, 5632, 5632),  # TP8 gdp.wqkv_gate
    ]
    try:
        for tune_flag in ("0", "1"):
            os.environ[ENV_SM121_MXFP8_TP8_TUNE] = tune_flag
            for n, k, k_pad in tail_cases:
                w_f32 = torch.randn(n, k, device="cuda", dtype=torch.float32) * (k**-0.5)
                w_q, sf_u8 = _quantize_synthetic_mxfp8(w_f32, k_pad)
                w_deq = _dequant_mxfp8_rowmajor(w_q, sf_u8, k)
                for m in (1, 4, 5, 8):
                    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
                    ref_deq = F.linear(x.float(), w_deq)
                    y_fp32 = torch.ops.vllm.ml5_sm121_mxfp8_w8a16(x, w_q, sf_u8, True)
                    y_bf16 = torch.ops.vllm.ml5_sm121_mxfp8_w8a16(x, w_q, sf_u8, False)
                    err_f32 = (y_fp32 - ref_deq).abs().max().item()
                    cos_f32 = F.cosine_similarity(
                        y_fp32.reshape(-1), ref_deq.reshape(-1), dim=0
                    ).item()
                    assert err_f32 < 2e-3 and cos_f32 > 0.99999, (
                        f"Direct MXFP8 tune={tune_flag} ({n},{k},pad={k_pad}) M={m}: "
                        f"err_f32={err_f32:.3e} cos={cos_f32:.7f}"
                    )
                    _check_bf16_exact_vs_fp32(
                        y_bf16,
                        ref_deq,
                        f"Direct MXFP8 BF16 tune={tune_flag} ({n},{k},pad={k_pad}) M={m}",
                    )
    finally:
        os.environ.pop(ENV_SM121_MXFP8_TP8_TUNE, None)
    print(
        f"PASS 2A: Direct SM121 MXFP8 kernel exactness across all {len(tail_cases)} "
        f"K%32/K_pad tail cases for BOTH old (TP8_TUNE=0) and new (TP8_TUNE=1) "
        f"(nosmem + smem, M=1,4,5,8, cos > 0.99999 vs dequant FP32)"
    )

    # 2B: End-to-end Mxfp8OnlineLinearMethod + B12xMxfp8LinearKernel on ALL 13 TP8 shapes
    # (including neon-b's sharded routed_expert_up_proj 5632x192!)
    tp8_mxfp8_shapes: list[tuple[str, int, int, str]] = [
        ("gdp.wqkv_gate (40x)", 3840, 5632, "language_model.model.layers.0.self_attn.wqkv_gate"),
        ("gdp.o_proj (40x) [K=320]", 5632, 320, "language_model.model.layers.0.self_attn.o_proj"),
        ("dsa.qkv_proj (13x)", 1536, 5632, "language_model.model.layers.3.self_attn.qkv_proj"),
        ("dsa.o_proj (13x)", 5632, 1024, "language_model.model.layers.3.self_attn.o_proj"),
        ("indexer.wq_b (13x) [N=1024]", 1024, 5632, "language_model.model.layers.3.self_attn.indexer.wq_b"),
        ("moe.down_proj (37x)", 1536, 5632, "language_model.model.layers.4.mlp.routed_expert_down_proj"),
        ("moe.up_proj (37x repl)", 5632, 1536, "language_model.model.layers.4.mlp.routed_expert_up_proj"),
        ("moe.up_proj_tp8 (37x) [192]", 5632, 192, "language_model.model.layers.4.mlp.routed_expert_up_proj"),
        ("moe.shared.w1 (37x) [N=896]", 896, 5632, "language_model.model.layers.4.mlp.shared_experts.w1"),
        ("moe.shared.w2 (37x) [K=896]", 5632, 896, "language_model.model.layers.4.mlp.shared_experts.w2"),
        ("dense_ffn.w1 (4x)", 2816, 5632, "language_model.model.layers.0.mlp.w1"),
        ("dense_ffn.w2 (4x)", 5632, 2816, "language_model.model.layers.0.mlp.w2"),
        ("mtp.eagle_lin (1x) [K=1408]", 5632, 1408, "language_model.model.mtp.eagle_linear"),
    ]

    mxfp8_mod = get_b12x_mxfp8_linear()
    assert mxfp8_mod is not None

    # Verify b12x startup fallback logger emits ZERO warnings across all 13 TP8 shapes
    mx_records: list[str] = []

    class _MxCapHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            mx_records.append(record.getMessage())

    assert (
        b12x_mod._normalize_layer_prefix(
            type("L", (), {"prefix": "model.layers.17.self_attn.o_proj"})()
        )[1]
        == "model.layers.*.self_attn.o_proj"
    )
    mh = _MxCapHandler()
    b12x_mod.logger.addHandler(mh)

    print(
        f"\n{'Shape (N,K)':<29} {'Kpd':>4} {'M':>2} {'Cp':>3} | "
        f"{'b12x':>8} {'Old':>8} {'New':>8} {'N/O':>6} | "
        f"{'OldGB/s':>7} {'NewGB/s':>7} {'%Pk':>5} | {'MaxErrD':>8} {'CosDeq':>8} {'CosBF16':>7}"
    )
    print("-" * 130)

    tuned_mx_shapes = {
        (5632, 192),
        (5632, 320),
        (5632, 896),
        (5632, 1408),
        (896, 5632),
        (1024, 5632),
    }

    try:
        for role, n, k, prefix in tp8_mxfp8_shapes:
            with torch.device("cuda"):
                lin = ReplicatedLinear(
                    k, n, bias=False, quant_config=qcfg, prefix=prefix
                )
            assert isinstance(lin.quant_method, Mxfp8OnlineLinearMethod), (
                f"{role}: expected Mxfp8OnlineLinearMethod, got {type(lin.quant_method)}"
            )
            w_bf16 = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * (k**-0.5)
            lin.weight.weight_loader(lin.weight, w_bf16.cpu())
            if not hasattr(lin, "b12x_mxfp8_packed_weight"):
                lin.quant_method.process_weights_after_loading(lin)

            fast_on = getattr(lin, "_sm121_fast_mxfp8_decode", False)
            pw = lin.b12x_mxfp8_packed_weight
            k_pad = int(pw.padded_in_features)
            assert fast_on, (
                f"SILENT FALLBACK on {role} (N={n}, K={k}, K_pad={k_pad}): "
                f"_sm121_fast_mxfp8_decode={fast_on}"
            )
            w_deq = _dequant_mxfp8_rowmajor(pw.weight.values, pw.weight.scale_rows, k)

            # Verify decode M=1..8 (CUDA graph) AND prefill handoff M=16, 64 for BOTH old & new!
            try:
                for tune_flag in ("0", "1"):
                    os.environ[ENV_SM121_MXFP8_TP8_TUNE] = tune_flag
                    for m in (1, 4, 5, 8, 16, 64):
                        if tune_flag == "1" and m > 8:
                            continue
                        x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
                        ref_bf16 = F.linear(x.float(), w_bf16.float())
                        ref_deq = F.linear(x.float(), w_deq)
                        if m <= 8:
                            _ = lin(x)[0]
                            g = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g):
                                out, _ = lin(x)
                            g.replay()
                            torch.cuda.synchronize()
                            del g
                        else:
                            out, _ = lin(x)
                            torch.cuda.synchronize()
                        cos_bf16 = F.cosine_similarity(
                            ref_bf16.reshape(-1), out.float().reshape(-1), dim=0
                        ).item()
                        cos_deq = F.cosine_similarity(
                            ref_deq.reshape(-1), out.float().reshape(-1), dim=0
                        ).item()
                        assert cos_bf16 > 0.9985, (
                            f"{role} tune={tune_flag} M={m} cos_bf16={cos_bf16}"
                        )
                        if m <= 8:
                            assert cos_deq > 0.99995, (
                                f"{role} tune={tune_flag} M={m} cos_deq={cos_deq}"
                            )
            finally:
                os.environ.pop(ENV_SM121_MXFP8_TP8_TUNE, None)

            # Cold-L2 GB/s benchmark: b12x W8A8 vs SM121 Old (tune=0) vs SM121 New (tune=1)
            w_bytes = n * k + n * (k // 32)
            w_pad_bytes = int(pw.weight.values.numel()) + int(pw.weight.scale_rows.numel())
            nc = _choose_cold_copies(w_pad_bytes)
            vals = [pw.weight.values.clone() for _ in range(nc)]
            sfs = [pw.weight.scale_rows.clone() for _ in range(nc)]
            smmas = [pw.weight.scale_mma.clone() for _ in range(nc)]

            for m in bench_ms:
                x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
                x_pad = F.pad(x, (0, k_pad - k)) if k < k_pad else x
                _ = mxfp8_mod.mm(x, pw, expected_m=m)
                torch.cuda.synchronize()

                ref_bf16 = F.linear(x.float(), w_bf16.float())
                ref_deq = F.linear(x.float(), w_deq)

                os.environ[ENV_SM121_MXFP8_TP8_TUNE] = "0"
                t_old = _bench_cold_graph(
                    lambda i: torch.ops.vllm.ml5_sm121_mxfp8_w8a16(
                        x, vals[i], sfs[i], False
                    ),
                    nc,
                    iters=iters,
                )

                os.environ[ENV_SM121_MXFP8_TP8_TUNE] = "1"
                y_new = torch.ops.vllm.ml5_sm121_mxfp8_w8a16(x, vals[0], sfs[0], False)
                max_err_deq = (y_new.float() - ref_deq).abs().max().item()
                cos_deq = F.cosine_similarity(
                    ref_deq.reshape(-1), y_new.float().reshape(-1), dim=0
                ).item()
                cos_bf16 = F.cosine_similarity(
                    ref_bf16.reshape(-1), y_new.float().reshape(-1), dim=0
                ).item()
                t_new = _bench_cold_graph(
                    lambda i: torch.ops.vllm.ml5_sm121_mxfp8_w8a16(
                        x, vals[i], sfs[i], False
                    ),
                    nc,
                    iters=iters,
                )
                os.environ.pop(ENV_SM121_MXFP8_TP8_TUNE, None)

                t_b12x = _bench_cold_graph(
                    lambda i: torch.ops.b12x.blockscaled_bf16(
                        x_pad, vals[i], smmas[i], None, None, "none", None, 0, "any", m
                    ),
                    nc,
                    iters=iters,
                )
                total_bytes = w_bytes + m * k * 2 + m * n * 2
                gb_old = total_bytes / (t_old * 1e-6) / 1e9
                gb_new = total_bytes / (t_new * 1e-6) / 1e9
                mark = "*" if (n, k) in tuned_mx_shapes else " "
                print(
                    f"{mark}{role:<28} {k_pad:>4d} {m:>2d} {nc:>3d} | "
                    f"{t_b12x:>6.1f}us {t_old:>6.1f}us {t_new:>6.1f}us {t_old / t_new:>5.2f}x | "
                    f"{gb_old:>7.1f} {gb_new:>7.1f} {100.0 * gb_new / PEAK_GB_S:>4.1f}% | "
                    f"{max_err_deq:>8.2e} {cos_deq:>8.6f} {cos_bf16:>7.5f}"
                )
            del lin, pw, vals, sfs, smmas, w_bf16, w_deq
            torch.cuda.empty_cache()
    finally:
        b12x_mod.logger.removeHandler(mh)
    assert not mx_records, f"Unexpected MXFP8 fallback warnings: {mx_records}"
    print(
        "PASS 2B: All 13 TP8 MXFP8 shapes (incl. K=320 & K=192) hit "
        "_sm121_fast_mxfp8_decode in both old & new modes (0 fallback warnings, "
        "M<=8 + M=16/64 handoff)"
    )


def run_section_router_and_decay_beta(bench_ms: list[int], iters: int) -> None:
    print("\n" + "=" * 102)
    print("SECTION 3: ROUTER GateLinear (512,5632) & GDP w_decay_beta (20,5632) [ll_bf16 vs SM121]")
    print("=" * 102)

    from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import (
        is_available as is_ll_bf16_available,
        ll_bf16_gemm,
    )
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

    ll_avail = is_ll_bf16_available()
    print(f"ll_bf16_gemm available={ll_avail}")

    # 3A: GateLinear (512, 5632) BF16 -> FP32
    gate = GateLinear(
        5632,
        512,
        out_dtype=torch.float32,
        force_fp32_compute=True,
        prefix="model.layers.4.mlp.gate",
    ).to("cuda")
    gate.weight.data.normal_(0, 5632**-0.5)
    assert gate.weight.dtype == torch.bfloat16
    assert gate.allow_ll_bf16_gemm == ll_avail
    for m in (1, 2, 4, 5, 6, 8, 16):
        x = torch.randn(m, 5632, dtype=torch.bfloat16, device="cuda")
        ref = F.linear(x.float(), gate.weight.float())
        out, _ = gate(x)
        assert out.dtype == torch.float32
        max_err = (out - ref).abs().max().item()
        assert max_err < 5e-4, f"GateLinear M={m} max_err={max_err}"
    print("PASS 3A: GateLinear (512x5632) BF16->FP32 exactness across M=1,2,4,5,6,8,16 (<5e-4)")

    # 3B: GDP w_decay_beta (20, 5632) BF16 -> BF16 (TP8 N=20, where 20 % 8 != 0!)
    w_db = torch.randn(20, 5632, dtype=torch.bfloat16, device="cuda") * (5632**-0.5)
    ll_db_ok = False
    if ll_avail:
        try:
            for m in (1, 2, 4, 5, 8, 16, 32):
                x = torch.randn(m, 5632, dtype=torch.bfloat16, device="cuda")
                ref = F.linear(x.float(), w_db.float())
                y_ll = ll_bf16_gemm(x.contiguous(), w_db, torch.bfloat16)
                _check_bf16_exact_vs_fp32(y_ll, ref, f"ll_bf16 w_decay_beta(20,5632) M={m}")
            ll_db_ok = True
            print("PASS 3B: ll_bf16_gemm supports TP8 w_decay_beta (20x5632) across M=1..32 (<=1 ULP)")
        except Exception as exc:
            print(f"FAIL 3B: ll_bf16_gemm FAILED on TP8 w_decay_beta (20x5632): {exc}")
            raise

    # 3C: Cold-L2 timing comparison
    print(
        f"\n{'Kernel / Shape':<32} {'M':>2} {'Copy':>4} | "
        f"{'cuBLAS':>9} {'ll_bf16':>9} {'SM121':>9} | {'Best GB/s':>9} {'%Peak':>6}"
    )
    print("-" * 102)

    for label, n, k, out_fp32 in (
        ("moe.gate (512,5632) fp32", 512, 5632, True),
        ("gdp.w_decay_beta (20,5632) bf16", 20, 5632, False),
    ):
        w_bytes = n * k * 2
        nc = _choose_cold_copies(w_bytes)
        ws = [
            torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * (k**-0.5)
            for _ in range(nc)
        ]
        for m in bench_ms:
            x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
            if out_fp32:
                t_cub = _bench_cold_graph(
                    lambda i: torch.mm(x, ws[i].t(), out_dtype=torch.float32),
                    nc,
                    iters=iters,
                )
            else:
                t_cub = _bench_cold_graph(
                    lambda i: F.linear(x, ws[i]), nc, iters=iters
                )
            if ll_avail and (out_fp32 or ll_db_ok):
                if out_fp32:
                    t_ll = _bench_cold_graph(
                        lambda i: ll_bf16_gemm(x, ws[i]), nc, iters=iters
                    )
                else:
                    t_ll = _bench_cold_graph(
                        lambda i: ll_bf16_gemm(x, ws[i], torch.bfloat16),
                        nc,
                        iters=iters,
                    )
            else:
                t_ll = float("nan")
            t_sm = _bench_cold_graph(
                lambda i: torch.ops.vllm.ml5_sm121_bf16_gemv(x, ws[i], out_fp32),
                nc,
                iters=iters,
            )
            best_t = min(t for t in (t_cub, t_ll, t_sm) if not math.isnan(t))
            total_bytes = w_bytes + m * k * 2 + m * n * (4 if out_fp32 else 2)
            gb_s = total_bytes / (best_t * 1e-6) / 1e9
            ll_s = f"{t_ll:>7.1f}us" if not math.isnan(t_ll) else "      n/a"
            print(
                f"{label:<32} {m:>2d} {nc:>4d} | "
                f"{t_cub:>7.1f}us {ll_s} {t_sm:>7.1f}us | "
                f"{gb_s:>9.1f} {100.0 * gb_s / PEAK_GB_S:>5.1f}%"
            )
        del ws
        torch.cuda.empty_cache()


def run_section_nvfp4_draft_head(qcfg: Any, bench_ms: list[int], iters: int) -> None:
    print("\n" + "=" * 102)
    print("SECTION 4: DRAFT NVFP4 MARLIN LM_HEAD AT TP8 SHARD WIDTHS (12288 & 32768 x 5632)")
    print("=" * 102)

    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.quantization.online.lm_head import (
        quantized_lm_head_copy,
        reduced_quantized_lm_head_copy,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    # Build a single-rank ParallelLMHead representing 1 TP8 shard (32768 rows)
    # and test both full TP8 shard (32768x5632) and FR-Spec 96K TP8 shard (12288x5632).
    target_shard = ParallelLMHead(
        32768,
        5632,
        params_dtype=torch.bfloat16,
        quant_config=qcfg,
        prefix="language_model.lm_head",
    ).to("cuda")
    target_shard.weight.data.normal_(0, 5632**-0.5)
    lp = LogitsProcessor(32768)

    sub_ids = torch.arange(0, 12288, dtype=torch.int64)
    fr_head = reduced_quantized_lm_head_copy(
        target_shard, "nvfp4", token_ids=sub_ids
    )
    full_nvfp4 = quantized_lm_head_copy(target_shard, "nvfp4")

    # Verify LogitsProcessor.get_top_tokens returns a single Tensor under glue fusion
    x_chk = torch.randn(2, 5632, dtype=torch.bfloat16, device="cuda")
    top_only = lp.get_top_tokens(fr_head, x_chk)
    top_tok, top_prob = lp.get_top_tokens_and_confidence(fr_head, x_chk)
    assert isinstance(top_only, torch.Tensor) and top_only.shape == (2,)
    assert torch.equal(top_only, top_tok) and top_prob.shape == (2,)

    print(
        f"{'Draft Head (N,K)':<30} {'M':>2} {'Copy':>4} | "
        f"{'Time':>9} {'GB/s':>7} {'%Peak':>6} | {'CosVsFP32':>10}"
    )
    print("-" * 102)

    for label, head, ref_w in (
        ("draft.frspec_96k (12288,5632)", fr_head, target_shard.weight.data[:12288]),
        ("draft.full_tp8 (32768,5632)", full_nvfp4, target_shard.weight.data),
    ):
        n = ref_w.shape[0]
        k = ref_w.shape[1]
        # NVFP4 packed weights (0.5 B/param) + E4M3 group-16 scales (1/16 B/param)
        w_bytes = (n * k) // 2 + (n * k) // 16
        # Measure with rotating L2-flush buffer so Marlin weights are cold-L2
        flush_buf = torch.empty(48 * 1024 * 1024, dtype=torch.uint8, device="cuda")

        for m in [mv for mv in bench_ms if mv <= 8]:
            x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
            ref_f32 = F.linear(x.float(), ref_w.float())
            out = lp._apply_head(head, x, None)
            assert out.dtype == torch.float32
            assert out.shape == (m, n), f"{label} expected {(m, n)}, got {tuple(out.shape)}"
            cos = F.cosine_similarity(
                ref_f32.reshape(-1), out.reshape(-1), dim=0
            ).item()
            assert cos > 0.99, f"{label} M={m} cos={cos}"
            if n == 12288:
                full_out = lp(head, x)
                assert full_out.shape == (m, 32768)
                assert torch.equal(full_out[:, :12288], out)
                assert torch.isneginf(full_out[:, 12288:]).all()

            # Cold-L2 measurement via two weight copies or flush between replays
            nc = _choose_cold_copies(w_bytes, target_bytes=64 * 1024 * 1024)
            # Clone head weights for genuine cold-L2 graph replay (cap at 4 copies for speed)
            nc = min(nc, 4)
            if nc >= 2 and w_bytes >= 32 * 1024 * 1024:
                heads = [head]
                for _ in range(nc - 1):
                    heads.append(
                        reduced_quantized_lm_head_copy(
                            target_shard, "nvfp4", token_ids=sub_ids
                        )
                        if n == 12288
                        else quantized_lm_head_copy(target_shard, "nvfp4")
                    )
                t_us = _bench_cold_graph(
                    lambda i: lp._apply_head(heads[i], x, None), nc, iters=iters
                )
                del heads
            else:
                # Explicitly flush L2 outside the timed event pair (eager replay)
                stream = torch.cuda.Stream()
                with torch.cuda.stream(stream):
                    _ = lp._apply_head(head, x, None)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.stream(stream), torch.cuda.graph(g, stream=stream):
                    _ = lp._apply_head(head, x, None)
                torch.cuda.synchronize()
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                samples = []
                for _ in range(iters):
                    flush_buf.zero_()
                    torch.cuda.synchronize()
                    with torch.cuda.stream(stream):
                        ev_s.record(stream)
                        g.replay()
                        ev_e.record(stream)
                        stream.synchronize()
                    samples.append(ev_s.elapsed_time(ev_e) * 1000.0)
                del g
                t_us = statistics.median(samples)
                nc = 1

            total_bytes = w_bytes + m * k * 2 + m * n * 4
            gb_s = total_bytes / (t_us * 1e-6) / 1e9
            print(
                f"{label:<30} {m:>2d} {nc:>4d} | "
                f"{t_us:>7.1f}us {gb_s:>7.1f} {100.0 * gb_s / PEAK_GB_S:>5.1f}% | "
                f"{cos:>10.6f}"
            )
        del flush_buf
    del target_shard, fr_head, full_nvfp4
    torch.cuda.empty_cache()
    print("PASS 4: TP8 NVFP4 Marlin draft lm_head verified (cos > 0.99 vs FP32 ref)")


def run_section_tp8_glue_smoke(iters: int) -> None:
    print("\n" + "=" * 108)
    print("SECTION 5: TP8 GLUE-FUSION (GDP BV=2 vs BV=1, Draft TP=8) & WIDE-RESIDUAL (M=5 grid_x=8 vs 4)")
    print("=" * 108)

    from vllm.models.mistral.mistral_large5.nvidia._roce_wide_residual_ops import (
        ENV_FUSED_WIDE_FLOOR_GRID,
        RoceWideResidual,
        _load_fused_library,
        pick_grid_x,
    )
    from vllm.models.mistral.mistral_large5.nvidia.gdp import (
        compute_log_decay,
        gated_delta_net_decode,
    )
    from vllm.models.mistral.mistral_large5.nvidia.sm121_glue_fusion import (
        ENV_GDP_FUSED_BV1,
        pick_gdp_fused_bv,
        sm121_draft_local_max_lse_quad,
        sm121_draft_post_ag_reduce,
        sm121_gdp_fused_decode,
        warmup_sm121_glue_fusion,
    )

    assert warmup_sm121_glue_fusion()
    device = torch.device("cuda")
    torch.manual_seed(7)

    # Verify GDP BV=1 flag gating (default OFF; TP4 HV=10 stays BV=2 even when ON)
    os.environ.pop(ENV_GDP_FUSED_BV1, None)
    assert pick_gdp_fused_bv(1, 5) == 2
    os.environ[ENV_GDP_FUSED_BV1] = "1"
    assert pick_gdp_fused_bv(1, 5) == 1
    assert pick_gdp_fused_bv(1, 10) == 2
    assert pick_gdp_fused_bv(2, 5) == 2
    os.environ.pop(ENV_GDP_FUSED_BV1, None)

    # 5A: Fused GDP Householder decode at TP8 H=HV=5 — BV=2 (old) vs BV=1 (new)
    H = HV = 5
    K, V, NH = 128, 64, 3
    q_dim, k_dim, v_dim = H * K, H * NH * K, HV * NH * V
    conv_dim, out_dim = q_dim + k_dim + v_dim, HV * V
    a_log = torch.randn(HV, device=device, dtype=torch.float32) * 0.5
    dt_bias = torch.randn(HV, device=device, dtype=torch.float32) * 0.3
    for B, M in ((1, 1), (1, 5), (2, 5)):
        total = B * M
        qkv_gate = torch.randn(total, conv_dim + out_dim, device=device, dtype=torch.bfloat16) * 0.3
        mixed_qkv = qkv_gate[:, :conv_dim]
        decay_beta = torch.randn(total, HV * (1 + NH), device=device, dtype=torch.bfloat16) * 0.5
        decay, beta_flat = decay_beta.split([HV, HV * NH], dim=-1)
        ssm_ref = torch.randn(1 + B * 6, HV, V, K, device=device, dtype=torch.float32) * 0.2
        ssm_ref[0].zero_()
        ssm_bv2 = ssm_ref.clone()
        ssm_bv1 = ssm_ref.clone()
        sidx = torch.arange(1, 1 + B * 6, dtype=torch.int32, device=device).view(B, 6)
        qsl = torch.arange(0, total + 1, M, dtype=torch.int32, device=device)
        nacc = torch.randint(1, 6, (B,), dtype=torch.int32, device=device) if M > 1 else None
        if M == 1:
            sidx = sidx[:, :1].contiguous()
        q, k, v = mixed_qkv.split([q_dim, k_dim, v_dim], dim=-1)
        g_ref = compute_log_decay(a_log, decay, dt_bias, -10.0)
        b_ref = beta_flat.unflatten(-1, (HV, NH)).float().sigmoid()
        out_ref = gated_delta_net_decode(
            q.view(total, H, K),
            k.view(total, H, NH, K),
            v.view(total, HV, NH, V),
            g_ref,
            b_ref,
            ssm_ref,
            sidx,
            qsl,
            nacc,
        )
        out_bv2 = torch.empty(total, HV, V, device=device, dtype=torch.bfloat16)
        out_bv1 = torch.empty(total, HV, V, device=device, dtype=torch.bfloat16)
        sm121_gdp_fused_decode(
            mixed_qkv, decay, beta_flat, a_log, dt_bias, -10.0,
            ssm_bv2, sidx, qsl, nacc, out_bv2, H, HV, NH, bv=2,
        )
        sm121_gdp_fused_decode(
            mixed_qkv, decay, beta_flat, a_log, dt_bias, -10.0,
            ssm_bv1, sidx, qsl, nacc, out_bv1, H, HV, NH, bv=1,
        )
        torch.cuda.synchronize()
        assert torch.equal(out_bv1, out_bv2), f"GDP BV=1 vs BV=2 not bit-exact (B={B}, M={M})"
        ssm_diff = (ssm_bv1 - ssm_bv2).abs().max().item()
        assert ssm_diff <= 1e-6, f"GDP state BV=1 vs BV=2 diff too large: {ssm_diff} (B={B}, M={M})"
        assert (out_bv1.float() - out_ref.float()).abs().max().item() <= 2e-2
        assert (ssm_bv1 - ssm_ref).abs().max().item() <= 1e-4

        if B == 1:
            nc_g = 32
            ssms = [ssm_ref.clone() for _ in range(nc_g)]
            outs = [torch.empty_like(out_bv2) for _ in range(nc_g)]
            t_bv2 = _bench_cold_graph(
                lambda i: sm121_gdp_fused_decode(
                    mixed_qkv, decay, beta_flat, a_log, dt_bias, -10.0,
                    ssms[i], sidx, qsl, nacc, outs[i], H, HV, NH, bv=2,
                ),
                nc_g,
                iters=iters,
            )
            t_bv1 = _bench_cold_graph(
                lambda i: sm121_gdp_fused_decode(
                    mixed_qkv, decay, beta_flat, a_log, dt_bias, -10.0,
                    ssms[i], sidx, qsl, nacc, outs[i], H, HV, NH, bv=1,
                ),
                nc_g,
                iters=iters,
            )
            print(
                f"  GDP H=HV=5 B=1 M={M}: BV=2 (old, 160 CTAs) {t_bv2:>6.2f}us | "
                f"BV=1 (new, 320 CTAs) {t_bv1:>6.2f}us | speedup {t_bv2 / t_bv1:.2f}x (bit-exact)"
            )
            del ssms, outs
    print("PASS 5A: sm121_gdp_fused_decode BV=2 vs BV=1 verified bit-exact at TP8 H=HV=5")

    # 5B: Draft local-argmax + LSE quad & post-AG reduce at TP=8, V_local=12288
    v_local = 12288
    tp_size = 8
    frspec_ids = torch.arange(0, v_local * tp_size, dtype=torch.int64, device=device) * 2
    for dtype in (torch.float32, torch.bfloat16):
        for m in (1, 4, 8):
            shards = [torch.randn(m, v_local, device=device, dtype=dtype) * 4.0 for _ in range(tp_size)]
            ref_q, fus_q = [], []
            for r in range(tp_size):
                lf = shards[r].float()
                mv, mi = lf.max(dim=-1)
                lse = torch.logsumexp(lf, dim=-1)
                r_ids = frspec_ids[r * v_local : (r + 1) * v_local]
                ref_q.append(torch.stack([mv, r_ids[mi].float(), lse, torch.zeros_like(mv)], dim=-1))
                q_r, _, _ = sm121_draft_local_max_lse_quad(shards[r], v_local, r_ids, 0, tp_size)
                fus_q.append(q_r)
            ref_g = torch.cat(ref_q, dim=-1).view(m, tp_size, 4)
            rmv, rri = ref_g[:, :, 0].max(dim=-1)
            rtok = ref_g[:, :, 1].gather(-1, rri.unsqueeze(-1)).squeeze(-1).to(torch.int64)
            rprob = torch.exp(rmv - torch.logsumexp(ref_g[:, :, 2], dim=-1))

            fus_g = torch.cat(fus_q, dim=-1).view(m, tp_size, 4)
            ftok, fprob = sm121_draft_post_ag_reduce(fus_g, tp_size)
            assert torch.equal(ftok, rtok), f"TP8 draft argmax mismatch ({dtype}, M={m})"
            assert (fprob - rprob).abs().max().item() < 1e-5
    print("PASS 5B: sm121_draft_local_max_lse_quad + post_ag_reduce exact at TP=8, V_local=12288")

    # 5C: Fused wide-residual M=5 grid_x=8 (old) vs grid_x=4 (new floor pow2)
    os.environ.pop(ENV_FUSED_WIDE_FLOOR_GRID, None)
    assert pick_grid_x(5, 8) == 8
    assert pick_grid_x(5, 8, floor_pow2=True) == 4
    lib_wr = _load_fused_library()
    hidden = 5632
    slot_bytes = 16 * hidden * 2
    flag_stride = 64
    write_logit = torch.tensor([0.2, -0.3, 0.5], dtype=torch.float32, device=device)
    ret_logit = torch.tensor([-0.4, 0.1, 0.6], dtype=torch.float32, device=device)
    r1_logit = torch.tensor([0.3, -0.2, 0.1], dtype=torch.float32, device=device)
    r2_logit = torch.tensor([-0.1, 0.4, -0.5], dtype=torch.float32, device=device)
    gamma1 = torch.randn(hidden, dtype=torch.bfloat16, device=device) * 0.5 + 1.0
    gamma2 = torch.randn(hidden, dtype=torch.bfloat16, device=device) * 0.5 + 1.0
    flags_bf16 = RoceWideResidual.encode_flags(
        has_extra_update=True,
        store_normed1=True,
        quantize1=False,
        read2=True,
        store_normed2=True,
        quantize2=False,
    )
    for m_wr in (5, 7, 9):
        partials = [
            torch.randn(m_wr, hidden, dtype=torch.bfloat16, device=device) * 0.25
            for _ in range(8)
        ]
        streams_in = torch.randn(m_wr, 3, hidden, dtype=torch.bfloat16, device=device) * 0.25
        extra_in = torch.randn(m_wr, hidden, dtype=torch.bfloat16, device=device) * 0.25
        outs_by_gx: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for gx in (8, 4) if m_wr < 8 else (8,):
            recv_b = torch.zeros(8 * 2 * slot_bytes, dtype=torch.uint8, device=device)
            send_b = torch.zeros(2 * slot_bytes, dtype=torch.uint8, device=device)
            flag_b = torch.zeros(8 * 2 * 2 * flag_stride, dtype=torch.uint8, device=device)
            ctrl_b = torch.zeros(64, dtype=torch.uint8, device=device)
            epoch_t = torch.zeros(1, dtype=torch.int32, device=device)
            stage_c = torch.zeros(1, dtype=torch.int32, device=device)
            tail_c = torch.zeros(1, dtype=torch.int32, device=device)
            poison_t = torch.zeros(1, dtype=torch.int32, device=device)
            nbytes = m_wr * hidden * 2
            for src in range(1, 8):
                off = (src * 2 + 1) * slot_bytes
                recv_b[off : off + nbytes].copy_(partials[src].view(torch.uint8).reshape(-1))
                for rail in range(2):
                    foff = ((src * 2 + 1) * 2 + rail) * flag_stride
                    flag_b[foff : foff + 4].view(torch.int32).fill_(1 ^ nbytes)
            ns_t = torch.empty_like(streams_in)
            o1_t = torch.empty(m_wr, hidden, dtype=torch.bfloat16, device=device)
            o2_t = torch.empty(m_wr, hidden, dtype=torch.bfloat16, device=device)
            rc = lib_wr.roce_launch_fused_wide_residual(
                8, 2, 1, flags_bf16, gx,
                ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream),
                partials[0].data_ptr(), m_wr, 0,
                recv_b.data_ptr(), flag_b.data_ptr(), send_b.data_ptr(), ctrl_b.data_ptr(),
                slot_bytes, flag_stride,
                epoch_t.data_ptr(), stage_c.data_ptr(), tail_c.data_ptr(), poison_t.data_ptr(),
                100000,
                streams_in.data_ptr(), extra_in.data_ptr(),
                write_logit.data_ptr(), ret_logit.data_ptr(), 0.25,
                r1_logit.data_ptr(), gamma1.data_ptr(), 1e-6,
                r2_logit.data_ptr(), gamma2.data_ptr(), 1e-6,
                ns_t.data_ptr(), o1_t.data_ptr(), 0, 0, o2_t.data_ptr(), 0, 0,
            )
            assert rc == 0
            torch.cuda.synchronize()
            assert int(epoch_t.item()) == 1 and int(poison_t.item()) == 0
            outs_by_gx[gx] = (ns_t, o1_t, o2_t)
        if 4 in outs_by_gx and 8 in outs_by_gx:
            for a, b_t in zip(outs_by_gx[4], outs_by_gx[8]):
                assert torch.equal(a, b_t), f"Wide-residual M={m_wr} grid_x=4 vs 8 mismatch!"
        # Also verify against FP32 reference (covers multi-row M=5,7,9 WAR-race fix)
        acc = torch.zeros_like(partials[0], dtype=torch.float32)
        for p in partials:
            acc = acc + p.float()
        acc = acc.bfloat16().float() + extra_in.float()
        w_s = torch.sigmoid(write_logit) * 2.0
        ret_s = 1.0 - 0.25 * torch.sigmoid(-ret_logit)
        r1_s = torch.sigmoid(r1_logit).bfloat16().float()
        r2_s = torch.sigmoid(r2_logit).bfloat16().float()
        ns_list = []
        m1 = torch.zeros_like(acc)
        m2 = torch.zeros_like(acc)
        for s_i in range(3):
            xn = (acc * w_s[s_i] + streams_in[:, s_i].float() * ret_s[s_i]).bfloat16().float()
            ns_list.append(xn.bfloat16())
            m1 = m1 + r1_s[s_i] * xn
            m2 = m2 + r2_s[s_i] * xn
        ref_ns = torch.stack(ns_list, dim=1)
        m1 = m1.bfloat16().float()
        m2 = m2.bfloat16().float()
        ref_o1 = (m1 * torch.rsqrt((m1 * m1).mean(dim=-1, keepdim=True) + 1e-6) * gamma1.float()).bfloat16()
        ref_o2 = (m2 * torch.rsqrt((m2 * m2).mean(dim=-1, keepdim=True) + 1e-6) * gamma2.float()).bfloat16()
        for gx, (ns_t, o1_t, o2_t) in outs_by_gx.items():
            assert (ns_t.float() - ref_ns.float()).abs().max().item() < 2e-2
            assert (o1_t.float() - ref_o1.float()).abs().max().item() < 2e-2
            assert (o2_t.float() - ref_o2.float()).abs().max().item() < 2e-2
    print("PASS 5C: Fused wide-residual M=5/7/9 multi-row & grid_x=4 vs grid_x=8 verified exact")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Single-GB10 exactness & cold-L2 GB/s benchmark for all TP8 GEMV kernels"
    )
    parser.add_argument(
        "--bench-m",
        type=str,
        default="1,4,5,8",
        help="Comma-separated M values for cold-L2 GB/s benchmarks (default: 1,4,5,8)",
    )
    parser.add_argument("--iters", type=int, default=11)
    parser.add_argument("--skip-nvfp4", action="store_true")
    args = parser.parse_args()
    bench_ms = _parse_int_list(args.bench_m)

    os.environ["VLLM_MISTRAL5_SM121_BF16_DECODE"] = "1"
    os.environ["VLLM_MISTRAL5_ONLINE_MXFP8"] = "1"
    os.environ["VLLM_MISTRAL5_SM121_MXFP8_DECODE"] = "1"
    os.environ["VLLM_MISTRAL5_SM121_ROUTER_BF16"] = "1"
    os.environ["VLLM_MISTRAL5_GLUE_FUSION"] = "1"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ.setdefault("MASTER_PORT", "29597")

    torch.set_default_dtype(torch.bfloat16)
    dev_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    print(f"Device: {dev_name} (sm_{cc[0]}{cc[1]}), bench_m={bench_ms}, iters={args.iters}")

    from vllm.config import (
        CompilationConfig,
        DeviceConfig,
        LoadConfig,
        ParallelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts import (
        MistralBf16Mxfp4Mxfp8RoutedExpertsConfig,
    )

    qcfg = MistralBf16Mxfp4Mxfp8RoutedExpertsConfig()
    vllm_config = VllmConfig.__new__(VllmConfig)
    vllm_config.model_config = type(
        "MC",
        (),
        {
            "dtype": torch.bfloat16,
            "head_dtype": torch.float32,
            "is_moe": True,
            "is_multimodal_model": False,
            "multimodal_config": None,
            "quantization_config": None,
        },
    )()
    vllm_config.parallel_config = ParallelConfig(tensor_parallel_size=1)
    vllm_config.device_config = DeviceConfig("cuda")
    vllm_config.load_config = LoadConfig()
    vllm_config.quant_config = qcfg
    vllm_config.cache_config = type("CC", (), {"block_size": 16})()
    vllm_config.scheduler_config = type(
        "SC", (), {"max_num_batched_tokens": 2048, "max_num_seqs": 8}
    )()
    vllm_config.compilation_config = CompilationConfig(custom_ops=["all"])
    vllm_config.kernel_config = type(
        "KC", (), {"linear_backend": "auto", "linear_backend_per_quant": None}
    )()

    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=1, rank=0, distributed_init_method="env://", local_rank=0
        )
        initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        try:
            run_section_bf16_gemv(bench_ms, args.iters)
            run_section_mxfp8_decode(qcfg, bench_ms, args.iters)
            run_section_router_and_decay_beta(bench_ms, args.iters)
            if not args.skip_nvfp4:
                run_section_nvfp4_draft_head(qcfg, bench_ms, args.iters)
            run_section_tp8_glue_smoke(args.iters)
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()

    print("\nALL TP8 CUSTOM GEMV EXACTNESS & BENCHMARK TESTS PASSED!")


if __name__ == "__main__":
    main()
