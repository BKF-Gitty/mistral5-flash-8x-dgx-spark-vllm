#!/usr/bin/env python3
"""Single-GB10 diagnostic explaining why 8-bit MXFP8 prefill is slower than BF16
and flat from TP4 -> TP8:
  1. Checks vLLM SchedulerConfig default max_num_batched_tokens.
  2. Benchmarks BF16 cuBLAS vs MXFP8 b12x across all 11 ML5 dense linear shapes
     at TP4 and TP8 for M=2048, 4096, 8192, decomposing MXFP8 into:
       - online activation quantization (mxfp8_rows) + K-padding copy
       - b12x CuTe-DSL blockscaled dense GEMM (and exact selected tile/split_k)
  3. Checks GDP BV=1 vs BV=2 exactness and speed at TP8 H=HV=5.
"""

from __future__ import annotations

import inspect
import os
import statistics
import torch
import torch.nn.functional as F


def _bench_ms(fn, warmup: int = 3, iters: int = 11) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(iters):
        ev_s.record()
        fn()
        ev_e.record()
        torch.cuda.synchronize()
        ts.append(ev_s.elapsed_time(ev_e))
    return statistics.median(ts)


def check_gdp_bv1(device: torch.device) -> None:
    print("\n=== A. GDP BV=1 vs BV=2 EXACTNESS & SPEED (TP8 H=HV=5) ===")
    os.environ["VLLM_MISTRAL5_GLUE_FUSION"] = "1"
    from vllm.models.mistral.mistral_large5.nvidia.gdp import (
        compute_log_decay,
        gated_delta_net_decode,
    )
    from vllm.models.mistral.mistral_large5.nvidia.sm121_glue_fusion import (
        sm121_gdp_fused_decode,
        warmup_sm121_glue_fusion,
    )

    warmup_sm121_glue_fusion()
    torch.manual_seed(7)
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
        out_ref = gated_delta_net_decode(
            q.view(total, H, K),
            k.view(total, H, NH, K),
            v.view(total, HV, NH, V),
            compute_log_decay(a_log, decay, dt_bias, -10.0),
            beta_flat.unflatten(-1, (HV, NH)).float().sigmoid(),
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
        d_ssm = (ssm_bv1 - ssm_bv2).abs().max().item()
        n_ssm = int((ssm_bv1 != ssm_bv2).sum().item())
        d_ref_o = (out_bv1.float() - out_ref.float()).abs().max().item()
        d_ref_s = (ssm_bv1 - ssm_ref).abs().max().item()
        print(
            f"  B={B} M={M}: out_eq={torch.equal(out_bv1, out_bv2)} "
            f"ssm_eq={torch.equal(ssm_bv1, ssm_bv2)} (n_diff={n_ssm}, maxd={d_ssm:.3e}) "
            f"vs_ref=(out:{d_ref_o:.3e}, ssm:{d_ref_s:.3e})"
        )
        if B == 1:
            def _cg(bv: int) -> float:
                ssms = [ssm_ref.clone() for _ in range(32)]
                outs = [torch.empty_like(out_bv2) for _ in range(32)]
                s = torch.cuda.Stream(device=device)
                with torch.cuda.stream(s):
                    sm121_gdp_fused_decode(
                        mixed_qkv, decay, beta_flat, a_log, dt_bias, -10.0,
                        ssms[0], sidx, qsl, nacc, outs[0], H, HV, NH, bv=bv,
                    )
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
                    for i in range(32):
                        sm121_gdp_fused_decode(
                            mixed_qkv, decay, beta_flat, a_log, dt_bias, -10.0,
                            ssms[i], sidx, qsl, nacc, outs[i], H, HV, NH, bv=bv,
                        )
                torch.cuda.synchronize()
                with torch.cuda.stream(s):
                    for _ in range(3):
                        g.replay()
                torch.cuda.synchronize()
                es, ee = torch.cuda.Event(True), torch.cuda.Event(True)
                ts = []
                with torch.cuda.stream(s):
                    for _ in range(15):
                        es.record(s)
                        g.replay()
                        ee.record(s)
                        s.synchronize()
                        ts.append(es.elapsed_time(ee) * 1000.0 / 32)
                del g, ssms, outs
                return statistics.median(ts)

            t2, t1 = _cg(2), _cg(1)
            print(f"    COLD-L2 B=1 M={M}: BV=2={t2:.2f}us, BV=1={t1:.2f}us, speedup={t2/t1:.2f}x")


def main() -> None:
    os.environ["VLLM_MISTRAL5_ONLINE_MXFP8"] = "1"
    os.environ["VLLM_MISTRAL5_SM121_MXFP8_DECODE"] = "1"
    device = torch.device("cuda", 0)
    print(f"Device: {torch.cuda.get_device_name(0)} (sm_{torch.cuda.get_device_capability()[0]}{torch.cuda.get_device_capability()[1]})")

    from vllm.config.scheduler import SchedulerConfig
    print("\n=== 0. vLLM SchedulerConfig default max_num_batched_tokens ===")
    for line in inspect.getsource(SchedulerConfig).splitlines():
        if "max_num_batched_tokens" in line and any(t in line for t in ("=", "2048", "8192", "16384", "default")):
            print(" ", line.strip())

    check_gdp_bv1(device)

    from b12x.gemm import mxfp8_linear as mxfp8_mod
    from b12x.gemm.blockscaled._preparation import heuristic_plan
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery
    from b12x.preparation.types import require_prepared
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize

    # (name, count_per_model, (N_tp4, K_tp4), (N_tp8, K_tp8))
    layers = [
        ("gdp.wqkv_gate", 40, (7680, 5632), (3840, 5632)),
        ("gdp.o_proj", 40, (5632, 640), (5632, 320)),
        ("dsa.qkv_proj", 12, (2560, 5632), (1536, 5632)),
        ("dsa.o_proj", 12, (5632, 2048), (5632, 1024)),
        ("indexer.wq_b", 12, (1024, 5632), (1024, 5632)),
        ("moe.down_proj", 36, (1536, 5632), (1536, 5632)),
        ("moe.up_proj", 36, (5632, 1536), (5632, 1536)),
        ("moe.shared.w1", 36, (1792, 5632), (896, 5632)),
        ("moe.shared.w2", 36, (5632, 1792), (5632, 896)),
        ("dense_ffn.w1", 4, (5632, 5632), (2816, 5632)),
        ("dense_ffn.w2", 4, (5632, 5632), (5632, 2816)),
    ]

    for m in (2048, 8192):
        for tp_lbl, idx in (("TP4", 2), ("TP8", 3)):
            print(f"\n=== {tp_lbl} Prefill M={m}: BF16 cuBLAS vs MXFP8 b12x (quant + GEMM breakdown) ===")
            print(
                f"{'Layer':<15} {'Cnt':>3} {'(N,K)':<11} | "
                f"{'BF16':>7} {'BF_TF':>6} | {'MX_tot':>7} {'Quant':>6} {'GEMM':>7} {'MX_TF':>6} | "
                f"{'MX/BF':>5} {'Q%':>4} | {'Tile(M,N,K) Load SK'}"
            )
            print("-" * 116)
            tot_bf = tot_mx = tot_q = tot_g = 0.0
            for name, cnt, s4, s8 in layers:
                n, k = s4 if idx == 2 else s8
                w_bf = torch.randn(n, k, dtype=torch.bfloat16, device=device) * (k**-0.5)
                wf, ws = mxfp8_e4m3_quantize(w_bf)
                pw = mxfp8_mod.pack_weight(wf, ws)
                x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
                iters = 11 if m <= 2048 else 7
                t_bf = _bench_ms(lambda: F.linear(x, w_bf), warmup=2, iters=iters)
                y = mxfp8_mod.mm(x, pw, expected_m=m)
                torch.cuda.synchronize()
                q = BlockscaledQuery(
                    recipe="mxfp8",
                    num_tokens=m,
                    in_features=k,
                    padded_in_features=pw.padded_in_features,
                    out_features=n,
                    global_scale_kind="none",
                    expected_m=m,
                    activation_mode="auto",
                    activation_scale_available=False,
                    source_contiguous=True,
                    source_aligned=True,
                    output_mode="functional",
                    workspace_form="owned",
                )
                decl = heuristic_plan(q, device)
                st = require_prepared(decl, "gemm.blockscaled_precision", device)
                core = st.short_dense if (st.short_dense is not None and m < 2048) else st.dense
                lw = core.lowering
                sk = getattr(lw, "split_k", getattr(lw, "num_k_slices", getattr(lw, "k_slices", 1)))
                tile_str = f"({lw.mma_tiler_mn[0]},{lw.mma_tiler_mn[1]},{lw.tile_k}) {lw.load_path} sk={sk}"
                t_mx = _bench_ms(lambda: mxfp8_mod.mm(x, pw, expected_m=m), warmup=2, iters=iters)
                k_pad = pw.padded_in_features
                xp = x if k == k_pad else F.pad(x, (0, k_pad - k))
                packed = st._mxfp8_rows(m)
                t_q = _bench_ms(
                    lambda: st.programs["quantize"](xp, packed.values, packed.scale_rows, packed.scale_mma),
                    warmup=2,
                    iters=iters,
                )
                t_g = _bench_ms(
                    lambda: core.run(
                        (packed.values.view(m, k_pad, 1), packed.scale_mma),
                        (pw.weight.values.view(n, k_pad, 1), pw.weight.scale_mma.view(torch.float8_e8m0fnu)),
                    ),
                    warmup=2,
                    iters=iters,
                )
                flops = 2.0 * m * n * k
                bf_tf = flops / (t_bf * 1e-3) / 1e12
                mx_tf = flops / (t_mx * 1e-3) / 1e12
                tot_bf += cnt * t_bf
                tot_mx += cnt * t_mx
                tot_q += cnt * t_q
                tot_g += cnt * t_g
                print(
                    f"{name:<15} {cnt:>3d} {f'({n},{k})':<11} | "
                    f"{t_bf:>6.3f}m {bf_tf:>5.1f} | {t_mx:>6.3f}m {t_q:>5.3f}m {t_g:>6.3f}m {mx_tf:>5.1f} | "
                    f"{t_mx/t_bf:>4.2f}x {100*t_q/t_mx:>3.0f}% | {tile_str}"
                )
                del w_bf, wf, ws, pw, x, xp, y
                torch.cuda.empty_cache()
            print(
                f"TOTAL {tp_lbl} M={m}: BF16={tot_bf:.1f}ms ({m/(tot_bf/1000):.0f} tok/s), "
                f"MXFP8={tot_mx:.1f}ms ({m/(tot_mx/1000):.0f} tok/s; quant={tot_q:.1f}ms [{100*tot_q/tot_mx:.1f}%], "
                f"gemm={tot_g:.1f}ms), MX/BF={tot_mx/tot_bf:.2f}x"
            )


if __name__ == "__main__":
    main()
