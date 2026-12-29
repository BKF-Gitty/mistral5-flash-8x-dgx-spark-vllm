#!/usr/bin/env python3
"""Exactness & cold-DRAM benchmark for fused zero-copy `down_proj + gate`
single-launch SM121 BF16 GEMV (`VLLM_MISTRAL5_FUSED_DOWN_GATE_GEMV=1`).

Usage inside `nemochonk-vllm:ead53fb` with `/overlay` applied (1 Spark GPU):
  python3 /workspace/tests/test_sm121_fused_down_gate_gemv.py
"""

from __future__ import annotations

import contextlib
import os

import torch


@contextlib.contextmanager
def _env(overrides: dict[str, str | None]):
    saved = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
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


def test_default_flag_off() -> None:
    from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_gemv import (
        is_fused_down_gate_gemv_enabled,
    )

    with _env({"VLLM_MISTRAL5_FUSED_DOWN_GATE_GEMV": None}):
        assert not is_fused_down_gate_gemv_enabled()
    with _env({"VLLM_MISTRAL5_FUSED_DOWN_GATE_GEMV": "0"}):
        assert not is_fused_down_gate_gemv_enabled()
    with _env({"VLLM_MISTRAL5_FUSED_DOWN_GATE_GEMV": "1"}):
        assert is_fused_down_gate_gemv_enabled()
    print("[PASS] VLLM_MISTRAL5_FUSED_DOWN_GATE_GEMV defaults OFF and toggles cleanly")


def _bench_cold_dram_us(
    fn,
    flush_src: torch.Tensor,
    flush_out: torch.Tensor,
    warmup: int = 10,
    iters: int = 80,
) -> float:
    """Measure kernel time with a read-only L2 flush between every call (clean DRAM)."""
    for _ in range(warmup):
        torch.sum(flush_src, dim=0, keepdim=True, out=flush_out)
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(iters):
        torch.sum(flush_src, dim=0, keepdim=True, out=flush_out)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        times_ms.append(e0.elapsed_time(e1))
    times_ms.sort()
    return times_ms[len(times_ms) // 2] * 1000.0


def _bench_cyclic_graph_us(fns: list, iters: int = 128) -> float:
    """Cycle through >=80 MB of distinct weight copies inside a CUDA Graph to
    measure cold-DRAM latency without inter-call flush-drain overhead."""
    nc = len(fns)
    for fn in fns:
        fn()
    torch.cuda.synchronize()
    reps = max(nc, min(64, ((iters + nc - 1) // nc) * nc))
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            for i in range(reps):
                fns[i % nc]()
    torch.cuda.current_stream().wait_stream(s)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    n_replays = max(3, (iters + reps - 1) // reps)
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(n_replays):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000.0 / (n_replays * reps)


def test_gpu_exactness_and_bench() -> None:
    from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_gemv import (
        sm121_bf16_gemv_dual_with_mode,
        sm121_bf16_gemv_with_mode,
        warmup_sm121_bf16_gemv,
    )

    assert warmup_sm121_bf16_gemv(), "SM121 BF16 GEMV library failed to load"
    device = torch.device("cuda", 0)
    torch.manual_seed(2028)

    # 1. Exhaustive exactness across TP8 (192+64) and TP4 (384+128), M=1..8
    for label, n1, n2, k in [
        ("TP8 down+gate", 192, 64, 5632),
        ("TP4 down+gate", 384, 128, 5632),
        ("Small-K K=1536", 192, 64, 1536),
        ("Small-K K=320", 192, 64, 320),
    ]:
        w1 = torch.randn((n1, k), dtype=torch.bfloat16, device=device) * 0.02
        w2 = torch.randn((n2, k), dtype=torch.bfloat16, device=device) * 0.02
        for m in range(1, 9):
            x = torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.5
            ref_d = sm121_bf16_gemv_with_mode(x, w1, out_fp32=False, mode=0)
            ref_g = sm121_bf16_gemv_with_mode(x, w2, out_fp32=True, mode=0)
            fp32_d = torch.mm(x.float(), w1.float().T)
            fp32_g = torch.mm(x.float(), w2.float().T)

            got_d, got_g = torch.ops.vllm.ml5_sm121_bf16_gemv_dual(x, w1, w2)
            diff_d = int((got_d.view(torch.int16) != ref_d.view(torch.int16)).sum().item())
            diff_g = int((got_g.view(torch.int32) != ref_g.view(torch.int32)).sum().item())
            assert diff_d == 0 and diff_g == 0, (
                f"{label} M={m} mode=0 bit diffs: down={diff_d}, gate={diff_g}"
            )
            max_err_g = float((got_g - fp32_g).abs().max().item())
            assert max_err_g < 1e-4, f"{label} M={m} gate err vs FP32={max_err_g}"
            max_err_d = float((got_d.float() - fp32_d.bfloat16().float()).abs().max().item())
            assert max_err_d <= 0.02, f"{label} M={m} down err vs FP32={max_err_d}"

            # Also check mode=1 (single-wave WK=8 on K=5632, N1+N2<=288)
            got_d1, got_g1 = sm121_bf16_gemv_dual_with_mode(x, w1, w2, mode=1)
            err_g1 = float((got_g1 - fp32_g).abs().max().item())
            assert err_g1 < 1e-4, f"{label} M={m} mode=1 gate err={err_g1}"
            err_d1 = float((got_d1.float() - fp32_d.bfloat16().float()).abs().max().item())
            assert err_d1 <= 0.02, f"{label} M={m} mode=1 down err={err_d1}"

    print("[PASS] Dual GEMV exactness: 0 bit diffs vs separate 1row across M=1..8 (TP8/TP4/small-K)")

    # 2. CUDA graph capture & replay
    w1 = torch.randn((192, 5632), dtype=torch.bfloat16, device=device) * 0.02
    w2 = torch.randn((64, 5632), dtype=torch.bfloat16, device=device) * 0.02
    x = torch.randn((6, 5632), dtype=torch.bfloat16, device=device) * 0.5
    ref_d = sm121_bf16_gemv_with_mode(x, w1, out_fp32=False, mode=0)
    ref_g = sm121_bf16_gemv_with_mode(x, w2, out_fp32=True, mode=0)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cg_d, cg_g = torch.ops.vllm.ml5_sm121_bf16_gemv_dual(x, w1, w2)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(cg_d.view(torch.int16), ref_d.view(torch.int16))
    assert torch.equal(cg_g.view(torch.int32), ref_g.view(torch.int32))
    print("[PASS] Dual GEMV CUDA graph capture + replay 0-bit-diff")

    # 3. Cold-DRAM benchmarks (both cyclic CUDA-graph >=92 MB and L2-flushed)
    flush_src = torch.ones((32 * 1024 * 1024,), dtype=torch.float32, device=device)
    flush_out = torch.empty((1,), dtype=torch.float32, device=device)
    copies = 32  # 32 x 2.88 MB = 92.3 MB (> GB10 L2)
    w1_list = [torch.randn((192, 5632), dtype=torch.bfloat16, device=device) * 0.02 for _ in range(copies)]
    w2_list = [torch.randn((64, 5632), dtype=torch.bfloat16, device=device) * 0.02 for _ in range(copies)]
    total_bytes = (192 + 64) * 5632 * 2
    print(f"\n=== Cold-DRAM Benchmark: TP8 down(192x5632) + gate(64x5632) ({total_bytes / 1e6:.2f} MB) ===")
    print(
        f"{'M':>2s} | {'Cyc Sep':>8s} {'Cyc WK11':>9s} {'Cyc WK8':>8s} {'GB/s':>5s} {'Saved/37':>9s} | "
        f"{'Flsh Sep':>9s} {'Flsh WK11':>9s}"
    )
    for m in (1, 5, 6):
        xm = torch.randn((m, 5632), dtype=torch.bfloat16, device=device) * 0.5
        c_sep = _bench_cyclic_graph_us(
            [
                (lambda a=a, b=b: (sm121_bf16_gemv_with_mode(xm, a, False, 0), sm121_bf16_gemv_with_mode(xm, b, True, 0)))
                for a, b in zip(w1_list, w2_list)
            ]
        )
        c_wk11 = _bench_cyclic_graph_us(
            [
                (lambda a=a, b=b: sm121_bf16_gemv_dual_with_mode(xm, a, b, mode=0))
                for a, b in zip(w1_list, w2_list)
            ]
        )
        c_wk8 = _bench_cyclic_graph_us(
            [
                (lambda a=a, b=b: sm121_bf16_gemv_dual_with_mode(xm, a, b, mode=1))
                for a, b in zip(w1_list, w2_list)
            ]
        )
        t_sep = _bench_cold_dram_us(
            lambda: (
                sm121_bf16_gemv_with_mode(xm, w1, False, 0),
                sm121_bf16_gemv_with_mode(xm, w2, True, 0),
            ),
            flush_src,
            flush_out,
        )
        t_wk11 = _bench_cold_dram_us(
            lambda: sm121_bf16_gemv_dual_with_mode(xm, w1, w2, mode=0),
            flush_src,
            flush_out,
        )
        gbps = total_bytes / (c_wk11 * 1e3)
        saved_ms = (c_sep - c_wk11) * 37.0 / 1000.0
        print(
            f"{m:2d} | {c_sep:7.2f}u {c_wk11:8.2f}u {c_wk8:7.2f}u {gbps:5.0f} {saved_ms:+8.3f}ms | "
            f"{t_sep:8.2f}u {t_wk11:8.2f}u"
        )


def main() -> None:
    test_default_flag_off()
    if not torch.cuda.is_available():
        print("No CUDA GPU available; skipping GPU exactness and benchmark.")
        return
    test_gpu_exactness_and_bench()
    print("\nALL FUSED DOWN+GATE GEMV TESTS PASSED!")


if __name__ == "__main__":
    main()
