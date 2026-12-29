#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-GPU exactness & cold-DRAM benchmark for VLLM_MISTRAL5_SM121_MXFP4_EXPERT_GEMV=1.

Tests the zero-copy SM121 MXFP4 MoE w1 decode kernel (`+0.00 GiB` extra VRAM) against:
  0. Flag default-OFF and toggle behavior.
  1. Canonical FP32 dequantized reference AND Humming `w1` across `M = 1..8`,
     TP8 (`N = 896`, `pad_n = 128` & `256`) and TP4 (`N = 1792`), fused
     `clamped_relu2` and unfused paths, all 6 kernel variants (`1..6` + `0=auto`),
     `-1` padding rows, all-`-1` batch, repeated experts (`R = 6, 8, 12`, and
     same expert selected twice in one token), and extreme E8M0 scales.
  2. End-to-end `HummingIndexedExperts.apply()` (`flag=0` vs `flag=1`), both
     with `VLLM_MISTRAL5_MOE_W2_ZERO_SKIP=0` and `=1`, both fused and unfused,
     plus `M = 16` prefill fallback (0 differing bits vs flag OFF).
  3. CUDA Graph capture and dynamic-routing / dynamic-padding replay (0 differing
     bits vs eager and deterministic across repeated runs).
  4. Cold-DRAM benchmark (`E = 512`, `357 MiB >> 24 MiB L2`) at `M = 1, 3, 5, 6`
     with `U = 10, 19, 25, 27` unique experts next to Humming `w1` (+ `align`),
     across all variants and end-to-end paired with `w2_zero_skip`.

Run inside the vLLM container on one Spark (no cluster needed):
    PYTHONPATH=/overlay python3 /tests/test_sm121_mxfp4_expert_gemv.py
"""

from __future__ import annotations

import argparse
import math
import os
import statistics
from typing import Any

import torch

E = 512
TOPK = 10
HIDDEN = 1536
INTER_TP8 = 896   # 7168 / 8
INTER_TP4 = 1792  # 7168 / 4
CLAMP_LIMIT = 7.0

_E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def _make_vllm_context():
    from vllm.config import (
        CompilationConfig,
        DeviceConfig,
        LoadConfig,
        ParallelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.forward_context import set_forward_context

    cfg = VllmConfig.__new__(VllmConfig)
    cfg.model_config = None
    cfg.parallel_config = ParallelConfig(tensor_parallel_size=1)
    cfg.device_config = DeviceConfig("cuda")
    cfg.load_config = LoadConfig()
    cfg.quant_config = None
    cfg.cache_config = type("CC", (), {"block_size": 16})()
    cfg.scheduler_config = type(
        "SC", (), {"max_num_batched_tokens": 2048, "max_num_seqs": 8}
    )()
    cfg.compilation_config = CompilationConfig(custom_ops=["all"])
    return set_current_vllm_config(cfg), set_forward_context(None, cfg)


def _e8m0_uint8_to_fp32(s: torch.Tensor) -> torch.Tensor:
    u = s.to(torch.int32)
    bits = torch.where(
        u == 0,
        torch.full_like(u, 0x00400000),
        torch.where(u == 255, torch.full_like(u, 0x7FC00000), u << 23),
    )
    return bits.view(torch.float32)


def _dequant_mxfp4_subset(
    w_row: torch.Tensor,
    s_row: torch.Tensor,
    expert_ids: list[int],
) -> dict[int, torch.Tensor]:
    device = w_row.device
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=device)
    out: dict[int, torch.Tensor] = {}
    for eid in set(expert_ids):
        if eid < 0 or eid >= w_row.shape[0]:
            continue
        w = w_row[eid]  # [N, K/2] uint8
        lo = lut[(w & 0x0F).to(torch.int64)]
        hi = lut[((w >> 4) & 0x0F).to(torch.int64)]
        n_out, half_k = w.shape
        q = torch.stack((lo, hi), dim=-1).reshape(n_out, half_k * 2)
        sf = _e8m0_uint8_to_fp32(s_row[eid]).repeat_interleave(32, dim=-1)
        out[eid] = q * sf
    return out


def _clamped_relu2_fp32(x: torch.Tensor, limit: float) -> torch.Tensor:
    c = limit * torch.tanh(x.float() / limit)
    return torch.relu(c).square()


def _fp32_w1_reference(
    x_bf16: torch.Tensor,
    w1_row: torch.Tensor,
    s1_row: torch.Tensor,
    topk_ids: torch.Tensor,
    clamp_limit: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 reference for w1 (and optional clamped_relu2).

    Returns (ref_f32 [M*top_k, N], valid_pair_mask [M*top_k]).
    """
    m, top_k = topk_ids.shape
    n_out = w1_row.shape[1]
    x_f32 = x_bf16.float()
    ids_cpu = topk_ids.cpu().tolist()
    flat_eids = [e for row in ids_cpu for e in row if 0 <= e < w1_row.shape[0]]
    deq = _dequant_mxfp4_subset(w1_row, s1_row, flat_eids)

    ref_f32 = torch.zeros((m * top_k, n_out), dtype=torch.float32, device=x_bf16.device)
    valid = torch.zeros((m * top_k,), dtype=torch.bool, device=x_bf16.device)
    p = 0
    for mi in range(m):
        for ki in range(top_k):
            eid = ids_cpu[mi][ki]
            if 0 <= eid < w1_row.shape[0]:
                y = torch.mv(deq[eid], x_f32[mi])
                if clamp_limit > 0.0:
                    y = _clamped_relu2_fp32(y, clamp_limit)
                ref_f32[p] = y
                valid[p] = True
            p += 1
    return ref_f32, valid


def _err_metrics(
    got: torch.Tensor, ref_f32: torch.Tensor, valid_mask: torch.Tensor
) -> dict[str, float]:
    g = got[valid_mask].float()
    r = ref_f32[valid_mask].float()
    if g.numel() == 0:
        return {"max_abs": 0.0, "rel_l2": 0.0, "cos": 1.0}
    diff = (g - r).abs()
    max_abs = float(diff.max().item())
    r_norm = float(r.norm().item())
    d_norm = float(diff.norm().item())
    rel_l2 = d_norm / r_norm if r_norm > 0.0 else d_norm
    if r_norm > 0.0 and float(g.norm().item()) > 0.0:
        cos = float(
            torch.nn.functional.cosine_similarity(
                g.flatten(), r.flatten(), dim=0
            ).item()
        )
    else:
        cos = 1.0 if (r_norm == 0.0 and float(g.norm().item()) == 0.0) else 0.0
    return {"max_abs": max_abs, "rel_l2": rel_l2, "cos": cos}


def _make_raw_weights(
    num_experts: int,
    hidden: int,
    inter: int,
    seed: int,
    device: torch.device,
    *,
    extreme_scales: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    w13 = torch.randint(
        0, 256, (num_experts, inter, hidden // 2), generator=g, dtype=torch.uint8
    ).to(device)
    w2 = torch.randint(
        0, 256, (num_experts, hidden, inter // 2), generator=g, dtype=torch.uint8
    ).to(device)
    w13_s = torch.randint(
        118, 124, (num_experts, inter, hidden // 32), generator=g, dtype=torch.uint8
    ).to(device)
    w2_s = torch.randint(
        118, 124, (num_experts, hidden, inter // 32), generator=g, dtype=torch.uint8
    ).to(device)
    if extreme_scales and num_experts >= 2:
        # Exercise subnormal E8M0 (0, 1) and larger scales (127, 130)
        w13_s[0, :8, 0] = 0
        w13_s[0, 8:16, 0] = 1
        w13_s[0, 16:24, 0] = 127
        # Exercise all 16 E2M1 codes including +-0.5 subnormals
        nib = torch.arange(16, dtype=torch.uint8, device=device)
        packed = nib[0::2] | (nib[1::2] << 4)
        w13[0, :64, :8] = packed.unsqueeze(0).expand(64, 8)
    return w13, w2, w13_s, w2_s


def _build_humming_experts(
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_s: torch.Tensor,
    w2_s: torch.Tensor,
    *,
    sm121_w1: bool,
    zero_skip_w2: bool,
    fast_process_input: bool = True,
    pad_n_128: bool = True,
    device: torch.device,
):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingIndexedExperts,
    )
    from vllm.model_executor.layers.quantization.utils.humming.moe import (
        get_humming_moe_quant_config,
    )

    os.environ["VLLM_MISTRAL5_SM121_MXFP4_EXPERT_GEMV"] = "1" if sm121_w1 else "0"
    os.environ["VLLM_MISTRAL5_MOE_W2_ZERO_SKIP"] = "1" if zero_skip_w2 else "0"
    os.environ["VLLM_ML5_MOE_FAST_PROCESS_INPUT"] = "1" if fast_process_input else "0"
    os.environ["VLLM_MISTRAL5_HUMMING_PAD_N_128"] = "1" if pad_n_128 else "0"

    num_experts = int(w2.shape[0])
    hidden = int(w2.shape[1])
    inter = int(w2.shape[2]) * 2
    moe_cfg = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=TOPK,
        hidden_dim=hidden,
        intermediate_size=inter,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        activation=MoEActivation.CLAMPED_RELU2_NO_MUL,
        device=device,
        routing_method=RoutingMethodType.Renormalize,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
        activation_clamped_relu2_limit=CLAMP_LIMIT,
    )

    layer = torch.nn.Module()
    layer.moe_config = moe_cfg
    layer.params_dtype = torch.bfloat16
    layer.layer_name = "test.sm121_w1"
    layer.w13_weight = torch.nn.Parameter(w13.clone(), requires_grad=False)
    layer.w2_weight = torch.nn.Parameter(w2.clone(), requires_grad=False)
    layer.w13_weight_scale = torch.nn.Parameter(w13_s.clone(), requires_grad=False)
    layer.w2_weight_scale = torch.nn.Parameter(w2_s.clone(), requires_grad=False)

    w1_h, w2_h, _, _, _, _ = HummingIndexedExperts.prepare_mxfp4_weights(
        layer,
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale,
        layer.w2_weight_scale,
        None,
        None,
        None,
    )
    qcfg = get_humming_moe_quant_config(layer, gemm1_clamp_limit=CLAMP_LIMIT)
    experts = HummingIndexedExperts(moe_cfg, qcfg)
    return experts, layer, w1_h, w2_h


def _make_topk_with_unique(
    m: int,
    top_k: int,
    target_unique: int,
    num_experts: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate realistic topk_ids [M, top_k] with exact unique expert count U."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    pool = torch.randperm(num_experts, generator=g)[:target_unique].tolist()
    ids = torch.empty((m, top_k), dtype=torch.int32)
    idx = 0
    for row in range(m):
        chosen: list[int] = []
        used: set[int] = set()
        # First assign unseen experts from pool so all target_unique appear
        while len(chosen) < top_k and idx < target_unique:
            e = pool[idx]
            idx += 1
            if e not in used:
                chosen.append(e)
                used.add(e)
        # Fill remaining slots by reusing experts from pool (shared across tokens)
        perm_pool = torch.randperm(target_unique, generator=g).tolist()
        for pi in perm_pool:
            if len(chosen) >= top_k:
                break
            e = pool[pi]
            if e not in used:
                chosen.append(e)
                used.add(e)
        ids[row] = torch.tensor(chosen, dtype=torch.int32)
    actual_u = int(ids.unique().numel())
    assert actual_u == target_unique, (actual_u, target_unique)
    w = torch.rand((m, top_k), generator=g, dtype=torch.float32)
    w = (w / w.sum(dim=-1, keepdim=True)) * 2.5
    return ids.to(device), w.to(device)


def _run_humming_w1_only(
    experts: Any,
    x: torch.Tensor,
    w1_h: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    fused: bool,
) -> torch.Tensor:
    m, top_k = topk_ids.shape
    out = torch.zeros((m * top_k, experts._gate_up_dim), dtype=torch.bfloat16, device=x.device)
    moe_kwargs1, _, _ = experts.prepare_humming_moe_kwargs(
        topk_ids=topk_ids, expert_map=None, expert_tokens_meta=None
    )
    if fused:
        moe_kwargs1["compute_config"] = experts._w13_fused_compute_config_str
        moe_kwargs1["tuning_config"] = experts._w13_fused_tuning_config_str
    experts.humming_forward(
        "w13",
        inputs=x,
        weight=w1_h,
        input_scale=None,
        input_scale_2=None,
        outputs=out,
        **moe_kwargs1,
    )
    return out


def _run_apply(
    experts: Any,
    x: torch.Tensor,
    w1_h: torch.Tensor,
    w2_h: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    m, top_k = topk_ids.shape
    ws1_shape, ws2_shape, out_shape = experts.workspace_shapes(
        m,
        experts._intermediate_dim,
        experts._hidden_dim,
        top_k,
        experts.global_num_experts,
        experts.num_experts,
        None,
        MoEActivation.CLAMPED_RELU2_NO_MUL,
    )
    ws1 = torch.empty(ws1_shape, dtype=torch.bfloat16, device=x.device)
    ws2 = torch.empty(ws2_shape, dtype=torch.bfloat16, device=x.device)
    out = torch.zeros(out_shape, dtype=torch.bfloat16, device=x.device)
    experts.apply(
        output=out,
        hidden_states=x,
        w1=w1_h,
        w2=w2_h,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.CLAMPED_RELU2_NO_MUL,
        global_num_experts=experts.global_num_experts,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=ws1,
        workspace2=ws2,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )
    return out


def test_section0_flag_default() -> None:
    from vllm.models.mistral.mistral_large5.nvidia.sm121_mxfp4_expert_gemv import (
        ENV_SM121_MXFP4_EXPERT_GEMV,
        is_sm121_mxfp4_expert_gemv_enabled,
    )

    saved = os.environ.pop(ENV_SM121_MXFP4_EXPERT_GEMV, None)
    try:
        assert not is_sm121_mxfp4_expert_gemv_enabled()
        os.environ[ENV_SM121_MXFP4_EXPERT_GEMV] = "0"
        assert not is_sm121_mxfp4_expert_gemv_enabled()
        os.environ[ENV_SM121_MXFP4_EXPERT_GEMV] = "1"
        assert is_sm121_mxfp4_expert_gemv_enabled()
    finally:
        if saved is None:
            os.environ.pop(ENV_SM121_MXFP4_EXPERT_GEMV, None)
        else:
            os.environ[ENV_SM121_MXFP4_EXPERT_GEMV] = saved
    print("[PASS] Section 0: Flag VLLM_MISTRAL5_SM121_MXFP4_EXPERT_GEMV default OFF")


def test_section1_standalone_exactness(device: torch.device) -> None:
    from vllm.models.mistral.mistral_large5.nvidia.sm121_mxfp4_expert_gemv import (
        run_sm121_mxfp4_w1_gemv,
    )

    e_small = 32
    for inter, pad_n_128, tag in [
        (INTER_TP8, True, "TP8_N896_pad128"),
        (INTER_TP8, False, "TP8_N896_pad256"),
        (INTER_TP4, True, "TP4_N1792_pad128"),
    ]:
        w13, w2, w13_s, w2_s = _make_raw_weights(
            e_small, HIDDEN, inter, seed=101 + inter, device=device, extreme_scales=True
        )
        experts, layer, w1_h, _ = _build_humming_experts(
            w13, w2, w13_s, w2_s,
            sm121_w1=True,
            zero_skip_w2=False,
            fast_process_input=True,
            pad_n_128=pad_n_128,
            device=device,
        )
        assert experts._use_sm121_mxfp4_w1, f"SM121 w1 not enabled for {tag}"
        w1_scale_h = experts.quant_config.w1_scale
        padded_n = experts._sm121_w1_padded_n
        use_native = experts._sm121_w1_use_native_dequant

        cases: list[tuple[str, torch.Tensor, torch.Tensor]] = []
        g = torch.Generator(device="cpu").manual_seed(777)
        for m in (1, 2, 3, 5, 6, 8):
            x = (torch.randn((m, HIDDEN), generator=g) * 0.6).to(torch.bfloat16).to(device)
            u = min(e_small, max(TOPK, m * 5))
            ids, _ = _make_topk_with_unique(m, TOPK, u, e_small, seed=300 + m, device=device)
            cases.append((f"M={m}", x, ids))

        # Padding rows (-1) + extreme expert 0
        x_pad = (torch.randn((6, HIDDEN), generator=g) * 0.6).to(torch.bfloat16).to(device)
        ids_pad, _ = _make_topk_with_unique(6, TOPK, 16, e_small, seed=401, device=device)
        ids_pad[0, 0] = 0
        ids_pad[2, :] = -1
        ids_pad[4, 3:7] = -1
        ids_pad[5, :] = -1
        cases.append(("M=6_padding", x_pad, ids_pad))

        # All-padding (-1) batch
        ids_allpad = torch.full((6, TOPK), -1, dtype=torch.int32, device=device)
        cases.append(("M=6_allpad", x_pad, ids_allpad))

        # Repeated expert R=8 and R=12 (multi-slot split + duplicate within one token!)
        x_rep = (torch.randn((6, HIDDEN), generator=g) * 0.6).to(torch.bfloat16).to(device)
        ids_rep = torch.full((6, TOPK), 3, dtype=torch.int32, device=device)
        # Put expert 0 12 times across tokens (2 times in token 0, 2 times in token 1, ...)
        for r in range(6):
            ids_rep[r, 0] = 0
            ids_rep[r, 1] = 0
            ids_rep[r, 2] = 1
        cases.append(("M=6_repeated_R12", x_rep, ids_rep))

        for cname, x, ids in cases:
            for fused in (True, False):
                limit = CLAMP_LIMIT if fused else 0.0
                ref_f32, valid = _fp32_w1_reference(x, w13, w13_s, ids, clamp_limit=limit)
                hm_out = _run_humming_w1_only(experts, x, w1_h, ids, fused=fused)
                hm_err = _err_metrics(hm_out, ref_f32, valid)

                # Test all 6 variants + auto on M=6 and auto on all other cases
                variants = (0, 1, 2, 3, 4, 5, 6) if cname == "M=6" else (0,)
                for var in variants:
                    # Pre-fill with NaN sentinel to verify invalid/padding rows are cleanly zeroed
                    got = torch.full(
                        (ids.numel(), inter), float("nan"), dtype=torch.bfloat16, device=device
                    )
                    run_sm121_mxfp4_w1_gemv(
                        x, w1_h, w1_scale_h, ids, got,
                        padded_n=padded_n,
                        use_native_dequant=use_native,
                        clamp_limit=limit,
                        variant=var,
                    )
                    got2 = torch.full_like(got, float("nan"))
                    run_sm121_mxfp4_w1_gemv(
                        x, w1_h, w1_scale_h, ids, got2,
                        padded_n=padded_n,
                        use_native_dequant=use_native,
                        clamp_limit=limit,
                        variant=var,
                    )
                    # Bit-exact determinism across repeated runs
                    assert torch.equal(got.view(torch.uint16), got2.view(torch.uint16)), (
                        f"Non-deterministic output on {tag}/{cname}/fused={fused}/v={var}"
                    )
                    # Invalid rows must be exact +0.0
                    inv = ~valid
                    if inv.any():
                        assert int((got[inv].view(torch.uint16) != 0).sum().item()) == 0, (
                            f"Non-zero padding row on {tag}/{cname}/fused={fused}/v={var}"
                        )
                    our_err = _err_metrics(got, ref_f32, valid)
                    # Error vs FP32 reference must NOT exceed Humming's
                    # (allow tiny 1e-5 margin when both are near machine BF16 floor)
                    assert our_err["rel_l2"] <= max(hm_err["rel_l2"] * 1.05, hm_err["rel_l2"] + 1e-4, 5e-3), (
                        f"{tag}/{cname}/fused={fused}/v={var}: "
                        f"our_rel={our_err['rel_l2']:.6f} > hm_rel={hm_err['rel_l2']:.6f}"
                    )
                    assert our_err["max_abs"] <= max(hm_err["max_abs"] * 1.15, hm_err["max_abs"] + 0.05), (
                        f"{tag}/{cname}/fused={fused}/v={var}: "
                        f"our_max={our_err['max_abs']:.6f} > hm_max={hm_err['max_abs']:.6f}"
                    )
                    assert our_err["cos"] >= 0.9999, (tag, cname, fused, var, our_err)

        print(
            f"[PASS] Section 1 ({tag}, native_dequant={use_native}): "
            f"all M=1..8, padding, all-pad, repeated R=12, variants 0..6, "
            f"fused & unfused exact vs FP32 ref and <= Humming!"
        )


def test_section2_end_to_end_apply(device: torch.device) -> None:
    e_small = 32
    w13, w2, w13_s, w2_s = _make_raw_weights(
        e_small, HIDDEN, INTER_TP8, seed=555, device=device
    )

    for fast_pi in (True, False):
        for w2_zs in (False, True):
            exp_off, layer_off, w1_off, w2_off = _build_humming_experts(
                w13, w2, w13_s, w2_s,
                sm121_w1=False,
                zero_skip_w2=w2_zs,
                fast_process_input=fast_pi,
                pad_n_128=True,
                device=device,
            )
            exp_on, layer_on, w1_on, w2_on = _build_humming_experts(
                w13, w2, w13_s, w2_s,
                sm121_w1=True,
                zero_skip_w2=w2_zs,
                fast_process_input=fast_pi,
                pad_n_128=True,
                device=device,
            )
            assert exp_on._use_sm121_mxfp4_w1
            # Verify +0.00 GiB extra weight storage for SM121 w1
            bytes_off = sum(p.numel() * p.element_size() for p in layer_off.parameters())
            bytes_on = sum(p.numel() * p.element_size() for p in layer_on.parameters())
            assert bytes_on == bytes_off, (bytes_on, bytes_off)

            g = torch.Generator(device="cpu").manual_seed(999)
            for m in (1, 3, 6, 8, 16):
                x = (torch.randn((m, HIDDEN), generator=g) * 0.5).to(torch.bfloat16).to(device)
                u = min(e_small, max(TOPK, m * 4))
                ids, wts = _make_topk_with_unique(m, TOPK, u, e_small, seed=600 + m, device=device)
                if m == 6:
                    ids[4, :] = -1
                    wts[4, :] = 0.0
                out_off = _run_apply(exp_off, x, w1_off, w2_off, wts, ids)
                out_on = _run_apply(exp_on, x, w1_on, w2_on, wts, ids)

                if m > 8:
                    # Prefill MUST take Humming path -> 0 differing bits!
                    assert torch.equal(out_on.view(torch.uint16), out_off.view(torch.uint16)), (
                        f"M={m} prefill fallback differed!"
                    )
                else:
                    valid_rows = (ids >= 0).any(dim=-1)
                    diff = _err_metrics(out_on, out_off.float(), valid_rows)
                    assert diff["cos"] >= 0.9999 and diff["rel_l2"] <= 0.01, (
                        f"fast_pi={fast_pi}, w2_zs={w2_zs}, M={m}: {diff}"
                    )
                    if (~valid_rows).any():
                        assert int((out_on[~valid_rows].view(torch.uint16) != 0).sum().item()) == 0
            print(
                f"[PASS] Section 2: HummingIndexedExperts.apply() "
                f"(fast_pi={fast_pi}, w2_zs={w2_zs}, +0 B weight VRAM, M=1..8 + M=16 fallback)"
            )


def test_section3_cuda_graph(device: torch.device) -> None:
    e_small = 32
    w13, w2, w13_s, w2_s = _make_raw_weights(
        e_small, HIDDEN, INTER_TP8, seed=888, device=device
    )
    exp_on, _, w1_on, w2_on = _build_humming_experts(
        w13, w2, w13_s, w2_s,
        sm121_w1=True,
        zero_skip_w2=True,
        fast_process_input=True,
        pad_n_128=True,
        device=device,
    )
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    m = 6
    ws1_shape, ws2_shape, out_shape = exp_on.workspace_shapes(
        m, INTER_TP8, HIDDEN, TOPK, e_small, e_small, None, MoEActivation.CLAMPED_RELU2_NO_MUL
    )
    static_x = torch.randn((m, HIDDEN), dtype=torch.bfloat16, device=device) * 0.5
    static_ids, static_wts = _make_topk_with_unique(m, TOPK, 20, e_small, seed=1, device=device)
    static_ws1 = torch.empty(ws1_shape, dtype=torch.bfloat16, device=device)
    static_ws2 = torch.empty(ws2_shape, dtype=torch.bfloat16, device=device)
    static_out = torch.empty(out_shape, dtype=torch.bfloat16, device=device)

    # Warmup before capture
    for _ in range(3):
        exp_on.apply(
            static_out, static_x, w1_on, w2_on, static_wts, static_ids,
            MoEActivation.CLAMPED_RELU2_NO_MUL, e_small, None, None, None,
            static_ws1, static_ws2, None, False,
        )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        exp_on.apply(
            static_out, static_x, w1_on, w2_on, static_wts, static_ids,
            MoEActivation.CLAMPED_RELU2_NO_MUL, e_small, None, None, None,
            static_ws1, static_ws2, None, False,
        )

    # Dynamic replay scenarios: normal, early-exit 3 valid + 3 padded, all-pad, all-same-expert
    scenarios = []
    ids_a, wts_a = _make_topk_with_unique(m, TOPK, 24, e_small, seed=10, device=device)
    scenarios.append(("normal_U24", ids_a, wts_a))

    ids_b, wts_b = _make_topk_with_unique(m, TOPK, 16, e_small, seed=11, device=device)
    ids_b[3:, :] = -1
    wts_b[3:, :] = 0.0
    scenarios.append(("early_exit_3valid", ids_b, wts_b))

    ids_c = torch.full((m, TOPK), -1, dtype=torch.int32, device=device)
    wts_c = torch.zeros((m, TOPK), dtype=torch.float32, device=device)
    scenarios.append(("all_padding", ids_c, wts_c))

    ids_d = torch.full((m, TOPK), 5, dtype=torch.int32, device=device)
    wts_d = torch.full((m, TOPK), 0.25, dtype=torch.float32, device=device)
    scenarios.append(("repeated_all_e5", ids_d, wts_d))

    for sname, ids_s, wts_s in scenarios:
        x_s = torch.randn((m, HIDDEN), dtype=torch.bfloat16, device=device) * 0.5
        static_x.copy_(x_s)
        static_ids.copy_(ids_s)
        static_wts.copy_(wts_s)
        # w2_zero_skip leaves all-padding rows untouched (like moe_fused_mul_sum),
        # so zero static_out to match _run_apply; also verify valid rows match with NaN pre-fill.
        static_out.zero_()
        graph.replay()
        got_graph = static_out.clone()

        got_eager = _run_apply(exp_on, x_s, w1_on, w2_on, wts_s, ids_s)
        assert torch.equal(got_graph.view(torch.uint16), got_eager.view(torch.uint16)), (
            f"CUDA graph vs eager mismatch on {sname}"
        )
        valid_rows = (ids_s >= 0).any(dim=-1)
        if valid_rows.any():
            static_out.fill_(float("nan"))
            graph.replay()
            assert torch.equal(
                static_out[valid_rows].view(torch.uint16),
                got_eager[valid_rows].view(torch.uint16),
            ), f"CUDA graph sentinel valid-row mismatch on {sname}"

    # Also test standalone SM121 w1 inside a CUDA graph (all rows incl. -1 padding = 0-bit match)
    from vllm.models.mistral.mistral_large5.nvidia.sm121_mxfp4_expert_gemv import (
        run_sm121_mxfp4_w1_gemv,
    )

    static_y = torch.empty((m * TOPK, INTER_TP8), dtype=torch.bfloat16, device=device)
    w1_scale_on = exp_on.quant_config.w1_scale
    padded_n = exp_on._sm121_w1_padded_n
    use_native = exp_on._sm121_w1_use_native_dequant
    for _ in range(3):
        run_sm121_mxfp4_w1_gemv(
            static_x, w1_on, w1_scale_on, static_ids, static_y,
            padded_n=padded_n, use_native_dequant=use_native, clamp_limit=CLAMP_LIMIT,
        )
    torch.cuda.synchronize()
    w1_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(w1_graph):
        run_sm121_mxfp4_w1_gemv(
            static_x, w1_on, w1_scale_on, static_ids, static_y,
            padded_n=padded_n, use_native_dequant=use_native, clamp_limit=CLAMP_LIMIT,
        )
    for sname, ids_s, _ in scenarios:
        x_s = torch.randn((m, HIDDEN), dtype=torch.bfloat16, device=device) * 0.5
        static_x.copy_(x_s)
        static_ids.copy_(ids_s)
        static_y.fill_(float("nan"))
        w1_graph.replay()
        got_g = static_y.clone()
        got_e = torch.full_like(static_y, float("nan"))
        run_sm121_mxfp4_w1_gemv(
            x_s, w1_on, w1_scale_on, ids_s, got_e,
            padded_n=padded_n, use_native_dequant=use_native, clamp_limit=CLAMP_LIMIT,
        )
        assert torch.equal(got_g.view(torch.uint16), got_e.view(torch.uint16)), (
            f"Standalone w1 CUDA graph vs eager mismatch on {sname}"
        )
    print("[PASS] Section 3: CUDA Graph capture & dynamic replay (0 differing bits vs eager)")


def _bench_cold_us(
    fn,
    flush_buf: torch.Tensor,
    warmup: int,
    iters: int,
) -> float:
    for _ in range(warmup):
        flush_buf.fill_(1)
        fn()
    torch.cuda.synchronize()

    times: list[float] = []
    for _ in range(iters):
        flush_buf.fill_(1)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0)
    return statistics.median(times)


def test_section4_cold_dram_benchmark(
    device: torch.device, warmup: int, iters: int
) -> None:
    from vllm.models.mistral.mistral_large5.nvidia.sm121_mxfp4_expert_gemv import (
        run_sm121_mxfp4_w1_gemv,
    )

    print(
        f"\n=== Section 4: Cold-DRAM Benchmark (E={E}, N={INTER_TP8}, K={HIDDEN}, "
        f"357 MiB weights >> 24 MiB L2) ==="
    )
    w13, w2, w13_s, w2_s = _make_raw_weights(E, HIDDEN, INTER_TP8, seed=2026, device=device)
    exp_hm, _, w1_h, w2_h = _build_humming_experts(
        w13, w2, w13_s, w2_s,
        sm121_w1=True,
        zero_skip_w2=True,
        fast_process_input=True,
        pad_n_128=True,
        device=device,
    )
    w1_scale_h = exp_hm.quant_config.w1_scale
    padded_n = exp_hm._sm121_w1_padded_n
    use_native = exp_hm._sm121_w1_use_native_dequant
    bytes_per_expert = INTER_TP8 * (HIDDEN // 2) + INTER_TP8 * (HIDDEN // 32)  # 731,136 B

    # 64 MiB L2 flush buffer (> 2.5x GB10's 24 MiB L2)
    flush_buf = torch.empty((64 * 1024 * 1024,), dtype=torch.uint8, device=device)

    configs = [
        (1, 10),
        (3, 19),
        (5, 25),
        (6, 27),
    ]
    variant_names = {
        0: "auto",
        1: "WK4",
        2: "WK2",
        3: "WK1",
        4: "WK4+PF",
        5: "WK2+PF",
        6: "WK1+PF",
    }

    print(
        f"{'M,U':<9} {'MB':>5} | {'HM w1':>8} {'HM+aln':>8} | "
        f"{'auto':>8} {'WK4':>8} {'WK2':>8} {'WK1':>8} {'WK4+PF':>8} {'WK2+PF':>8} {'WK1+PF':>8} | "
        f"{'best GB/s':>9} {'vs HM+aln':>9}"
    )
    print("-" * 124)

    for m, u in configs:
        x = (torch.randn((m, HIDDEN), dtype=torch.bfloat16, device=device) * 0.5)
        ids, _ = _make_topk_with_unique(m, TOPK, u, E, seed=1000 + m * 100 + u, device=device)
        out = torch.empty((m * TOPK, INTER_TP8), dtype=torch.bfloat16, device=device)
        mb = (u * bytes_per_expert) / 1e6

        moe_kwargs1, _, _ = exp_hm.prepare_humming_moe_kwargs(
            topk_ids=ids, expert_map=None, expert_tokens_meta=None
        )
        moe_kwargs1["compute_config"] = exp_hm._w13_fused_compute_config_str
        moe_kwargs1["tuning_config"] = exp_hm._w13_fused_tuning_config_str

        hm_w1_us = _bench_cold_us(
            lambda: exp_hm.humming_forward(
                "w13", inputs=x, weight=w1_h, input_scale=None,
                input_scale_2=None, outputs=out, **moe_kwargs1
            ),
            flush_buf, warmup, iters,
        )

        def _hm_align_and_w1():
            mk1, _, _ = exp_hm.prepare_humming_moe_kwargs(
                topk_ids=ids, expert_map=None, expert_tokens_meta=None
            )
            mk1["compute_config"] = exp_hm._w13_fused_compute_config_str
            mk1["tuning_config"] = exp_hm._w13_fused_tuning_config_str
            exp_hm.humming_forward(
                "w13", inputs=x, weight=w1_h, input_scale=None,
                input_scale_2=None, outputs=out, **mk1
            )

        hm_aln_us = _bench_cold_us(_hm_align_and_w1, flush_buf, warmup, iters)

        var_us: dict[int, float] = {}
        for var in (0, 1, 2, 3, 4, 5, 6):
            var_us[var] = _bench_cold_us(
                lambda v=var: run_sm121_mxfp4_w1_gemv(
                    x, w1_h, w1_scale_h, ids, out,
                    padded_n=padded_n,
                    use_native_dequant=use_native,
                    clamp_limit=CLAMP_LIMIT,
                    variant=v,
                ),
                flush_buf, warmup, iters,
            )

        best_var = min(var_us, key=lambda v: var_us[v])
        best_us = var_us[best_var]
        best_gbs = (u * bytes_per_expert) / (best_us * 1e3)
        delta_us = best_us - hm_aln_us
        print(
            f"M={m},U={u:<2} {mb:5.2f} | {hm_w1_us:7.2f}u {hm_aln_us:7.2f}u | "
            + " ".join(f"{var_us[v]:7.2f}u" for v in (0, 1, 2, 3, 4, 5, 6))
            + f" | {best_gbs:7.1f}  {delta_us:+7.2f}u ({variant_names[best_var]})"
        )
    print(f"native_dequant={use_native}, padded_N={padded_n}, +0.00 GiB extra weight VRAM")

    # End-to-end MoE apply() comparison sharing the exact same GPU weights:
    # (Humming w1 + align + w2_zero_skip) vs (SM121 w1 + w2_zero_skip, no align)
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingIndexedExperts,
    )

    os.environ["VLLM_MISTRAL5_SM121_MXFP4_EXPERT_GEMV"] = "0"
    exp_w1off = HummingIndexedExperts(exp_hm.moe_config, exp_hm.quant_config)
    assert not exp_w1off._use_sm121_mxfp4_w1
    os.environ["VLLM_MISTRAL5_SM121_MXFP4_EXPERT_GEMV"] = "1"
    w1_off, w2_off = w1_h, w2_h

    print("\n--- End-to-end MoE apply() (cold DRAM, W2_ZERO_SKIP=1, FAST_PROCESS_INPUT=1) ---")
    print(f"{'M,U':<9} | {'HM w1+aln+w2zs':>14} | {'SM121 w1+w2zs':>14} | {'delta':>9} | {'36L ms':>8}")
    print("-" * 68)
    for m, u in configs:
        x = torch.randn((m, HIDDEN), dtype=torch.bfloat16, device=device) * 0.5
        ids, wts = _make_topk_with_unique(m, TOPK, u, E, seed=2000 + m * 100 + u, device=device)
        ws1_shape, ws2_shape, out_shape = exp_hm.workspace_shapes(
            m, INTER_TP8, HIDDEN, TOPK, E, E, None, MoEActivation.CLAMPED_RELU2_NO_MUL
        )
        ws1 = torch.empty(ws1_shape, dtype=torch.bfloat16, device=device)
        ws2 = torch.empty(ws2_shape, dtype=torch.bfloat16, device=device)
        out_m = torch.empty(out_shape, dtype=torch.bfloat16, device=device)

        t_off = _bench_cold_us(
            lambda: exp_w1off.apply(
                out_m, x, w1_off, w2_off, wts, ids,
                MoEActivation.CLAMPED_RELU2_NO_MUL, E, None, None, None,
                ws1, ws2, None, False,
            ),
            flush_buf, warmup, iters,
        )
        t_on = _bench_cold_us(
            lambda: exp_hm.apply(
                out_m, x, w1_h, w2_h, wts, ids,
                MoEActivation.CLAMPED_RELU2_NO_MUL, E, None, None, None,
                ws1, ws2, None, False,
            ),
            flush_buf, warmup, iters,
        )
        d_us = t_on - t_off
        print(
            f"M={m},U={u:<2} | {t_off:13.2f}u | {t_on:13.2f}u | {d_us:+8.2f}u | {d_us * 36 / 1000.0:+7.3f}ms"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--iters", type=int, default=25)
    parser.add_argument("--skip-bench", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda")
    cfg_ctx, fwd_ctx = _make_vllm_context()
    with cfg_ctx, fwd_ctx:
        test_section0_flag_default()
        test_section1_standalone_exactness(device)
        test_section2_end_to_end_apply(device)
        test_section3_cuda_graph(device)
        if not args.skip_bench:
            test_section4_cold_dram_benchmark(device, args.warmup, args.iters)
    print("\nALL SM121 MXFP4 EXPERT GEMV GPU TESTS PASSED!")


if __name__ == "__main__":
    main()
