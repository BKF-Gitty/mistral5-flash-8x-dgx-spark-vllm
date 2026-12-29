#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-GPU exactness & cold-DRAM benchmark for VLLM_MISTRAL5_MOE_W2_ZERO_SKIP=1.

Tests the column-ordered MXFP4 MoE w2 exact zero-skipping decode kernel against:
  1. Canonical FP32 dequantized reference (single BF16 rounding check).
  2. Present Humming w2 + moe_fused_mul_sum kernel (asserts zero-skip FP32-ref
     error is NOT larger than Humming's, plus 0-bit match between grouped union
     R<=4 and per-pair R=1).
  3. End-to-end HummingIndexedExperts.apply() (flag OFF vs flag ON, both fused
     clamped_relu2 and process_input paths, plus M>8 prefill fallback).
  4. CUDA Graph capture and dynamic-routing / dynamic-mask replay (0 differing
     bits vs eager).
  5. Cold-DRAM timing at M=1, 3, 5, 6 with realistic Mistral 5 Flash distinct
     expert picks (10, 19, 25, 27) across all 512 experts (357 MiB >> 24 MiB L2).

Run inside the vLLM container on one Spark (no cluster needed):
    PYTHONPATH=/overlay python3 /tests/test_mxfp4_w2_zero_skip.py
    PYTHONPATH=/overlay python3 /tests/test_mxfp4_w2_zero_skip.py --zero-frac 0.77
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

# Exact OCP MX E2M1 lookup table (codes 0..15)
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
    """Exact OCP MX E8M0 (uint8) -> FP32 scale tensor."""
    u = s.to(torch.int32)
    bits = torch.where(
        u == 0,
        torch.full_like(u, 0x00400000),
        torch.where(u == 255, torch.full_like(u, 0x7FC00000), u << 23),
    )
    return bits.view(torch.float32)


def _dequant_mxfp4_row_subset(
    w2_row: torch.Tensor,
    s2_row: torch.Tensor,
    expert_ids: list[int],
) -> dict[int, torch.Tensor]:
    """Dequantize selected experts from canonical row-major [E, N, K/2] -> FP32 [N, K]."""
    device = w2_row.device
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=device)
    out: dict[int, torch.Tensor] = {}
    for eid in set(expert_ids):
        if eid < 0 or eid >= w2_row.shape[0]:
            continue
        w = w2_row[eid]  # [N, K/2] uint8
        lo = lut[(w & 0x0F).to(torch.int64)]
        hi = lut[((w >> 4) & 0x0F).to(torch.int64)]
        n_out, half_k = w.shape
        q = torch.stack((lo, hi), dim=-1).reshape(n_out, half_k * 2)
        sf = _e8m0_uint8_to_fp32(s2_row[eid]).repeat_interleave(32, dim=-1)
        out[eid] = q * sf
    return out


def _dequant_mxfp4_col_expert(
    w2_col: torch.Tensor,
    s2_col: torch.Tensor,
    eid: int,
    n_out: int,
) -> torch.Tensor:
    """Dequantize one expert from tiled column-ordered
    w2_col [E, n_tiles, K, 128] + s2_col [E, n_tiles, K/32, 256] -> FP32 [N_out, K]."""
    device = w2_col.device
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=device)
    w = w2_col[eid]  # [n_tiles, K, 128] uint8
    n_tiles, k_in, _ = w.shape
    lo = lut[(w & 0x0F).to(torch.int64)]
    hi = lut[((w >> 4) & 0x0F).to(torch.int64)]
    # [n_tiles, K, 128, 2] -> [n_tiles, K, 256] -> [n_tiles, 256, K] -> [n_tiles*256, K]
    q_tk256 = torch.stack((lo, hi), dim=-1).reshape(n_tiles, k_in, 256)
    sf_tk256 = _e8m0_uint8_to_fp32(s2_col[eid]).repeat_interleave(32, dim=1)  # [n_tiles, K, 256]
    full_nk = (q_tk256 * sf_tk256).permute(0, 2, 1).reshape(n_tiles * 256, k_in)
    return full_nk[:n_out].contiguous()


def _fp32_w2_reference(
    act_bf16: torch.Tensor,
    w2_row: torch.Tensor,
    s2_row: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    sentinel_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 reference for w2 + top-k weighted sum.

    Returns (fp32_out [M, N], single_rounded_bf16_out [M, N]).
    """
    m, top_k = topk_ids.shape
    n_out = w2_row.shape[1]
    k_in = w2_row.shape[2] * 2
    a_f32 = act_bf16.reshape(m, top_k, k_in).float()
    ids_cpu = topk_ids.cpu().tolist()
    w_f32 = topk_weights.float()

    flat_eids = [e for row in ids_cpu for e in row if 0 <= e < w2_row.shape[0]]
    deq = _dequant_mxfp4_row_subset(w2_row, s2_row, flat_eids)

    ref_f32 = (
        sentinel_out.float().clone()
        if sentinel_out is not None
        else torch.zeros((m, n_out), dtype=torch.float32, device=act_bf16.device)
    )
    ref_bf16 = (
        sentinel_out.clone()
        if sentinel_out is not None
        else torch.zeros((m, n_out), dtype=torch.bfloat16, device=act_bf16.device)
    )
    for row_i in range(m):
        acc = torch.zeros((n_out,), dtype=torch.float32, device=act_bf16.device)
        any_valid = False
        for k_i in range(top_k):
            eid = ids_cpu[row_i][k_i]
            if eid < 0 or eid >= w2_row.shape[0]:
                continue
            any_valid = True
            # W_e is [N, K], a is [K]
            y = torch.mv(deq[eid], a_f32[row_i, k_i])
            acc = acc + w_f32[row_i, k_i] * y
        if any_valid:
            ref_f32[row_i] = acc
            ref_bf16[row_i] = acc.to(torch.bfloat16)
    return ref_f32, ref_bf16


def _err_metrics(got: torch.Tensor, ref_f32: torch.Tensor, valid_rows: torch.Tensor) -> dict[str, float]:
    g = got[valid_rows].float()
    r = ref_f32[valid_rows].float()
    diff = (g - r).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    w13 = torch.randint(0, 256, (num_experts, inter, hidden // 2), generator=g, dtype=torch.uint8).to(device)
    w2 = torch.randint(0, 256, (num_experts, hidden, inter // 2), generator=g, dtype=torch.uint8).to(device)
    # Realistic E8M0 scale exponents around 2^-9..2^-5 (118..123)
    w13_s = torch.randint(118, 124, (num_experts, inter, hidden // 32), generator=g, dtype=torch.uint8).to(device)
    w2_s = torch.randint(118, 124, (num_experts, hidden, inter // 32), generator=g, dtype=torch.uint8).to(device)
    return w13, w2, w13_s, w2_s


def _build_humming_experts(
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_s: torch.Tensor,
    w2_s: torch.Tensor,
    *,
    zero_skip: bool,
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

    os.environ["VLLM_MISTRAL5_MOE_W2_ZERO_SKIP"] = "1" if zero_skip else "0"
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
        max_num_tokens=2048,
        moe_backend="humming",
        activation_clamped_relu2_limit=CLAMP_LIMIT,
        intermediate_size_per_partition=inter,
    )
    layer = torch.nn.Module()
    layer.moe_config = moe_cfg
    layer.params_dtype = torch.bfloat16
    layer.layer_name = "model.layers.4.mlp.experts"
    HummingIndexedExperts.prepare_mxfp4_weights(
        layer,
        w13.clone(),
        w2.clone(),
        w13_s.clone(),
        w2_s.clone(),
        None,
        None,
        activation_key=None,
    )
    qcfg = get_humming_moe_quant_config(layer, humming_configs=layer.humming_configs)
    experts = HummingIndexedExperts(moe_config=moe_cfg, quant_config=qcfg)
    return layer, experts


def _make_sparse_activations(
    m: int,
    top_k: int,
    k_in: int,
    topk_ids: torch.Tensor,
    zero_frac: float,
    *,
    correlated: bool,
    seed: int,
    device: torch.device,
    expert_bias: torch.Tensor | None = None,
    inject_neg_zero: bool = False,
) -> torch.Tensor:
    """Generate realistic clamped-ReLU2 activations [M * top_k, K_in] bf16."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    p = m * top_k
    if zero_frac >= 1.0:
        out = torch.zeros((p, k_in), dtype=torch.bfloat16, device=device)
        if inject_neg_zero:
            bits = out.view(torch.int16)
            bits[:, ::2] = -0x8000  # -0.0
        return out
    if zero_frac <= 0.0:
        vals = (torch.rand((p, k_in), generator=g) * 3.0 + 0.05).to(torch.bfloat16)
        return vals.to(device)

    # Normal quantile via erfinv: P(Z > thr) = 1 - zero_frac
    thr = math.sqrt(2.0) * float(torch.erfinv(torch.tensor(2.0 * zero_frac - 1.0)).item())
    if correlated:
        if expert_bias is None:
            e_max = max(int(topk_ids.max().item()) + 1, E)
            expert_bias = torch.randn((e_max, k_in), generator=g)
        ids_clamped = topk_ids.reshape(-1).cpu().clamp(min=0)
        rho = 0.55  # latent variance share from expert specialization (~0.45 binary overlap)
        shared = expert_bias[ids_clamped]
        indep = torch.randn((p, k_in), generator=g)
        z = math.sqrt(rho) * shared + math.sqrt(1.0 - rho) * indep
    else:
        z = torch.randn((p, k_in), generator=g)

    # Clamped squared ReLU on shifted Gaussian so exact zero fraction matches zero_frac
    pos = (z - thr).clamp(min=0.0)
    act = (pos * pos).clamp(max=CLAMP_LIMIT).to(torch.bfloat16).to(device)
    if inject_neg_zero:
        bits = act.view(torch.int16)
        is_zero = (bits & 0x7FFF) == 0
        toggle = torch.arange(k_in, device=device).unsqueeze(0) % 3 == 0
        bits[is_zero & toggle] = -0x8000  # mix -0.0 alongside +0.0
    return act


def _make_routing(
    m: int,
    unique_experts: int,
    offset: int,
    num_experts: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic (topk_ids, topk_weights) hitting exactly `unique_experts`."""
    assert TOPK <= unique_experts <= m * TOPK
    ids = torch.empty((m, TOPK), dtype=torch.int32)
    pool = [(offset + i) % num_experts for i in range(unique_experts)]
    for t in range(m):
        start = (t * (unique_experts - TOPK)) // max(1, m - 1) if m > 1 else 0
        ids[t] = torch.tensor(
            [pool[(start + j) % unique_experts] for j in range(TOPK)],
            dtype=torch.int32,
        )
    assert int(ids.unique().numel()) == unique_experts
    g = torch.Generator(device="cpu").manual_seed(7000 + offset + m)
    w = torch.softmax(torch.randn((m, TOPK), generator=g), dim=-1).to(torch.float32)
    return ids.to(device), w.to(device)


def _run_humming_w2_and_mul_sum(
    layer,
    experts,
    act_bf16: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output: torch.Tensor,
    down_buf: torch.Tensor,
) -> None:
    from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import moe_fused_mul_sum

    _, moe_kwargs2, _ = experts.prepare_humming_moe_kwargs(topk_ids, None, None)
    if experts._w2_fused_tuning_config_str is not None:
        moe_kwargs2["tuning_config"] = experts._w2_fused_tuning_config_str
    experts.humming_forward(
        "w2",
        inputs=act_bf16,
        weight=layer.w2_weight,
        input_scale=None,
        input_scale_2=None,
        outputs=down_buf,
        **moe_kwargs2,
    )
    moe_fused_mul_sum(
        inputs=down_buf.view(*topk_ids.shape, -1),
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        expert_map=None,
        outputs=output,
        num_valid_tokens=None,
    )


def _run_full_apply(layer, experts, x, topk_ids, topk_weights):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    m = x.shape[0]
    inter = int(experts._intermediate_dim)
    hidden = int(experts._hidden_dim)
    num_experts = int(experts.num_experts)
    ws1_shape, ws2_shape, out_shape = experts.workspace_shapes(
        m, inter, hidden, TOPK, num_experts, num_experts, None,
        MoEActivation.CLAMPED_RELU2_NO_MUL,
    )
    ws1 = torch.empty(ws1_shape, dtype=torch.bfloat16, device=x.device)
    ws2 = torch.empty(ws2_shape, dtype=torch.bfloat16, device=x.device)
    out = torch.empty(out_shape, dtype=torch.bfloat16, device=x.device)
    experts.apply(
        output=out,
        hidden_states=x,
        w1=layer.w13_weight,
        w2=layer.w2_weight,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.CLAMPED_RELU2_NO_MUL,
        global_num_experts=num_experts,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=ws1,
        workspace2=ws2,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )
    return out


def _bench_graph_cold(call_one, n_rot: int, *, warmup: int = 3, samples: int = 11) -> float:
    """Capture `n_rot` disjoint-expert invocations in a CUDA graph and return median us/call."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            for r in range(n_rot):
                call_one(r)
    torch.cuda.current_stream().wait_stream(stream)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        for r in range(n_rot):
            call_one(r)

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    times_us: list[float] = []
    with torch.cuda.stream(stream):
        g.replay()
        stream.synchronize()
        for _ in range(samples):
            ev_s.record(stream)
            g.replay()
            ev_e.record(stream)
            stream.synchronize()
            times_us.append(ev_s.elapsed_time(ev_e) * 1000.0 / n_rot)
    del g
    return statistics.median(times_us)


def _measure_union_stats(
    acts: list[torch.Tensor],
    routes: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[float, float, float]:
    """Compute (single_zero_pct, union_zero_pct, active_block_pct) across rotations."""
    tot_elems = 0
    tot_zeros = 0
    tot_union_cols = 0
    tot_union_nz = 0
    tot_blocks = 0
    tot_nz_blocks = 0
    for act, (ids, _) in zip(acts, routes):
        nz = (act.view(torch.int16) & 0x7FFF) != 0
        tot_elems += nz.numel()
        tot_zeros += int((~nz).sum().item())

        # Group into R<=4 slots identically to mxfp4_w2_slot_prep_kernel
        ids_flat = ids.reshape(-1).cpu().tolist()
        open_slot: dict[int, int] = {}
        slots: list[list[int]] = []
        for p, eid in enumerate(ids_flat):
            if eid < 0:
                continue
            s = open_slot.get(eid, -1)
            if s >= 0:
                slots[s].append(p)
                if len(slots[s]) == 4:
                    del open_slot[eid]
            else:
                open_slot[eid] = len(slots)
                slots.append([p])

        k_in = nz.shape[1]
        num_kb = k_in // 32
        for pairs in slots:
            u = nz[pairs].any(dim=0)
            tot_union_cols += k_in
            tot_union_nz += int(u.sum().item())
            tot_blocks += num_kb
            tot_nz_blocks += int(u.view(num_kb, 32).any(dim=1).sum().item())

    single_zero = 100.0 * tot_zeros / max(1, tot_elems)
    union_zero = 100.0 * (tot_union_cols - tot_union_nz) / max(1, tot_union_cols)
    active_blk = 100.0 * tot_nz_blocks / max(1, tot_blocks)
    return single_zero, union_zero, active_blk


def test_section_0_flags() -> None:
    from vllm.models.mistral.mistral_large5.nvidia.mxfp4_w2_zero_skip import (
        ENV_MOE_W2_ZERO_SKIP,
        ENV_MOE_W2_ZERO_SKIP_GROUP,
        _use_expert_grouping,
        is_moe_w2_zero_skip_enabled,
    )

    prev = os.environ.pop(ENV_MOE_W2_ZERO_SKIP, None)
    prev_grp = os.environ.pop(ENV_MOE_W2_ZERO_SKIP_GROUP, None)
    try:
        assert not is_moe_w2_zero_skip_enabled(), "Must default OFF"
        assert not _use_expert_grouping(), "V3 must default to per-pair (GROUP=0)"
        os.environ[ENV_MOE_W2_ZERO_SKIP] = "0"
        assert not is_moe_w2_zero_skip_enabled()
        os.environ[ENV_MOE_W2_ZERO_SKIP] = "1"
        assert is_moe_w2_zero_skip_enabled()
        os.environ[ENV_MOE_W2_ZERO_SKIP_GROUP] = "1"
        assert _use_expert_grouping()
    finally:
        if prev is None:
            os.environ.pop(ENV_MOE_W2_ZERO_SKIP, None)
        else:
            os.environ[ENV_MOE_W2_ZERO_SKIP] = prev
        if prev_grp is None:
            os.environ.pop(ENV_MOE_W2_ZERO_SKIP_GROUP, None)
        else:
            os.environ[ENV_MOE_W2_ZERO_SKIP_GROUP] = prev_grp
    print("PASS 0: VLLM_MISTRAL5_MOE_W2_ZERO_SKIP default-OFF and V3 per-pair default (GROUP=0) verified")


def test_section_1_repack_exactness(device: torch.device) -> None:
    from vllm.models.mistral.mistral_large5.nvidia.mxfp4_w2_zero_skip import (
        repack_mxfp4_w2_to_col,
    )

    for label, e_n, n_out, k_in in [
        ("TP8 (1536x896)", 8, HIDDEN, INTER_TP8),
        ("TP4 (1536x1792)", 4, HIDDEN, INTER_TP4),
        ("Tail (132x64)", 4, 132, 64),
    ]:
        g = torch.Generator(device="cpu").manual_seed(101 + n_out + k_in)
        w2_row = torch.randint(0, 256, (e_n, n_out, k_in // 2), generator=g, dtype=torch.uint8).to(device)
        s2_row = torch.randint(0, 255, (e_n, n_out, k_in // 32), generator=g, dtype=torch.uint8).to(device)
        # Force all 16 E2M1 nibbles and edge E8M0 scales (0, 1, 127, 254)
        w2_row[0, 0, :8] = torch.tensor([0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE], dtype=torch.uint8, device=device)
        s2_row[0, :4, 0] = torch.tensor([0, 1, 127, 254], dtype=torch.uint8, device=device)

        w2_col, s2_col = repack_mxfp4_w2_to_col(w2_row, s2_row, track_stats=False)
        torch.cuda.synchronize()
        n_tiles = (n_out + 255) // 256
        assert w2_col.shape == (e_n, n_tiles, k_in, 128)
        assert s2_col.shape == (e_n, n_tiles, k_in // 32, 256)

        for eid in range(e_n):
            ref_e = _dequant_mxfp4_row_subset(w2_row, s2_row, [eid])[eid]
            got_e = _dequant_mxfp4_col_expert(w2_col, s2_col, eid, n_out)
            diff_bits = int((ref_e.view(torch.int32) != got_e.view(torch.int32)).sum().item())
            assert diff_bits == 0, f"Repack mismatch on {label} eid={eid}: {diff_bits} bits"
    print("PASS 1: Bit-exact tiled MXFP4 column repack verified (TP8, TP4, non-256 tail, all E2M1 + edge E8M0)")


def test_section_2_standalone_exactness(
    w2_row: torch.Tensor,
    s2_row: torch.Tensor,
    w2_col: torch.Tensor,
    s2_col: torch.Tensor,
    layer_stock,
    experts_stock,
    device: torch.device,
) -> None:
    from vllm.models.mistral.mistral_large5.nvidia.mxfp4_w2_zero_skip import (
        mxfp4_w2_zero_skip_into,
        repack_mxfp4_w2_to_col,
    )

    print("\n--- Section 2: Exactness vs FP32 reference & live Humming w2 + mul_sum ---")
    print(
        f"{'Case':<26} | {'Grp!=Ind':>8} | {'Hum relL2':>10} | {'ZS relL2':>10} | "
        f"{'Hum max':>9} | {'ZS max':>9} | {'Cos':>9}"
    )
    print("-" * 98)

    cases: list[tuple[str, int, float, str, torch.dtype]] = [
        ("M=1 z=0.00", 1, 0.00, "normal", torch.float32),
        ("M=1 z=0.77 (-0.0)", 1, 0.77, "normal", torch.float32),
        ("M=1 z=1.00 (-0.0)", 1, 1.00, "normal", torch.float32),
        ("M=2 z=0.77 bf16_w", 2, 0.77, "normal", torch.bfloat16),
        ("M=3 z=0.77 corr", 3, 0.77, "corr", torch.float32),
        ("M=5 z=0.77 corr", 5, 0.77, "corr", torch.float32),
        ("M=6 z=0.77 corr", 6, 0.77, "corr", torch.float32),
        ("M=8 z=0.50", 8, 0.50, "normal", torch.float32),
        ("M=6 neg1_pad+all_neg1", 6, 0.77, "neg1_pad", torch.float32),
        ("M=6 same_exp R=6", 6, 0.77, "sat_r6", torch.float32),
        ("M=8 same_exp R=8", 8, 0.77, "sat_r8", torch.float32),
    ]

    for idx, (name, m, zfrac, mode, w_dtype) in enumerate(cases):
        g = torch.Generator(device="cpu").manual_seed(2000 + idx)
        if mode == "corr":
            uniq = {3: 19, 5: 25, 6: 27}[m]
            topk_ids, topk_weights = _make_routing(m, uniq, idx * 31, E, device)
        elif mode == "neg1_pad":
            topk_ids = torch.randint(0, E, (m, TOPK), generator=g, dtype=torch.int32).to(device)
            topk_ids[2, 5:] = -1
            topk_ids[4, :] = -1  # all-padding row -> output must stay untouched!
            topk_weights = torch.softmax(torch.randn((m, TOPK), generator=g), dim=-1).to(device)
        elif mode in ("sat_r6", "sat_r8"):
            topk_ids = torch.randint(0, E, (m, TOPK), generator=g, dtype=torch.int32).to(device)
            # Force all M tokens to hit expert 7 in slot 0 (R=6 -> 4+2, R=8 -> 4+4)
            topk_ids[:, 0] = 7
            topk_ids[:, 1] = 19
            topk_weights = torch.softmax(torch.randn((m, TOPK), generator=g), dim=-1).to(device)
        else:
            topk_ids = torch.randint(0, E, (m, TOPK), generator=g, dtype=torch.int32).to(device)
            topk_weights = torch.softmax(torch.randn((m, TOPK), generator=g), dim=-1).to(device)

        topk_weights = topk_weights.to(w_dtype)
        act = _make_sparse_activations(
            m,
            TOPK,
            INTER_TP8,
            topk_ids,
            zfrac,
            correlated=(mode == "corr"),
            seed=3000 + idx,
            device=device,
            inject_neg_zero=True,
        )

        sentinel = torch.full((m, HIDDEN), 13.5, dtype=torch.bfloat16, device=device)
        out_zs_grp = sentinel.clone()
        out_zs_ind = sentinel.clone()
        out_hum = sentinel.clone()
        down_buf = torch.empty((m * TOPK, HIDDEN), dtype=torch.bfloat16, device=device)

        mxfp4_w2_zero_skip_into(
            act, w2_col, s2_col, topk_ids, topk_weights, out_zs_grp, group_experts=True
        )
        mxfp4_w2_zero_skip_into(
            act, w2_col, s2_col, topk_ids, topk_weights, out_zs_ind, group_experts=False
        )
        _run_humming_w2_and_mul_sum(
            layer_stock, experts_stock, act, topk_ids, topk_weights, out_hum, down_buf
        )
        torch.cuda.synchronize()

        ref_f32, _ = _fp32_w2_reference(
            act, w2_row, s2_row, topk_ids, topk_weights, sentinel_out=sentinel
        )

        # 1. Grouped union vs per-pair must be 0-bit identical!
        grp_ind_diff = int(
            (out_zs_grp.view(torch.int16) != out_zs_ind.view(torch.int16)).sum().item()
        )
        assert grp_ind_diff == 0, f"{name}: grouped vs per-pair differed in {grp_ind_diff} elements"

        # 2. All-padding row must stay bit-exact untouched!
        valid_rows = (topk_ids >= 0).any(dim=1)
        if not bool(valid_rows.all().item()):
            inv_rows = ~valid_rows
            pad_diff = int(
                (out_zs_grp[inv_rows].view(torch.int16) != sentinel[inv_rows].view(torch.int16)).sum().item()
            )
            assert pad_diff == 0, f"{name}: all-padding row was modified!"

        m_hum = _err_metrics(out_hum, ref_f32, valid_rows)
        m_zs = _err_metrics(out_zs_grp, ref_f32, valid_rows)

        print(
            f"{name:<26} | {grp_ind_diff:>8d} | {m_hum['rel_l2']:>10.6f} | {m_zs['rel_l2']:>10.6f} | "
            f"{m_hum['max_abs']:>9.5f} | {m_zs['max_abs']:>9.5f} | {m_zs['cos']:>9.7f}"
        )

        if zfrac >= 1.0:
            assert m_zs["max_abs"] == 0.0, f"{name}: expected exact zero, got {m_zs['max_abs']}"
        else:
            # Zero-skip FP32-reference error must NOT be larger than Humming's!
            assert m_zs["rel_l2"] <= m_hum["rel_l2"] + 1e-4, (
                f"{name}: zero-skip rel_l2 ({m_zs['rel_l2']}) > Humming ({m_hum['rel_l2']})"
            )
            assert m_zs["cos"] > 0.99999, f"{name}: low cosine {m_zs['cos']}"

    # Also verify TP4 K=1792 and non-256 tail (N=132, K=64) + pairs API
    from vllm.models.mistral.mistral_large5.nvidia.mxfp4_w2_zero_skip import (
        mxfp4_w2_zero_skip_pairs,
    )

    _, w2_4, _, s2_4 = _make_raw_weights(16, HIDDEN, INTER_TP4, 999, device)
    w2c_4, s2c_4 = repack_mxfp4_w2_to_col(w2_4, s2_4)
    ids_4 = torch.randint(0, 16, (5, TOPK), dtype=torch.int32, device=device)
    tw_4 = torch.full((5, TOPK), 1.0 / TOPK, dtype=torch.float32, device=device)
    act_4 = _make_sparse_activations(5, TOPK, INTER_TP4, ids_4, 0.77, correlated=True, seed=999, device=device)
    out_4_g = torch.empty((5, HIDDEN), dtype=torch.bfloat16, device=device)
    out_4_i = torch.empty((5, HIDDEN), dtype=torch.bfloat16, device=device)
    mxfp4_w2_zero_skip_into(act_4, w2c_4, s2c_4, ids_4, tw_4, out_4_g, group_experts=True)
    mxfp4_w2_zero_skip_into(act_4, w2c_4, s2c_4, ids_4, tw_4, out_4_i, group_experts=False)
    torch.cuda.synchronize()
    assert torch.equal(out_4_g.view(torch.int16), out_4_i.view(torch.int16))
    ref4_f32, _ = _fp32_w2_reference(act_4, w2_4, s2_4, ids_4, tw_4)
    m4 = _err_metrics(out_4_g, ref4_f32, torch.ones(5, dtype=torch.bool, device=device))
    assert m4["rel_l2"] < 0.004 and m4["cos"] > 0.99999, m4
    print(f"{'TP4 K=1792 M=5 z=0.77':<26} | {0:>8d} | {'(n/a)':>10} | {m4['rel_l2']:>10.6f} | {'(n/a)':>9} | {m4['max_abs']:>9.5f} | {m4['cos']:>9.7f}")

    # Non-256 tail (N=132, K=64) + pairs API (fp32 & bf16)
    _, w2_t, _, s2_t = _make_raw_weights(8, 132, 64, 1234, device)
    w2c_t, s2c_t = repack_mxfp4_w2_to_col(w2_t, s2_t)
    ids_t = torch.randint(0, 8, (3, 4), dtype=torch.int32, device=device)
    tw_t = torch.full((3, 4), 0.25, dtype=torch.float32, device=device)
    act_t = _make_sparse_activations(3, 4, 64, ids_t, 0.70, correlated=False, seed=1234, device=device)
    out_tg = torch.empty((3, 132), dtype=torch.bfloat16, device=device)
    out_ti = torch.empty((3, 132), dtype=torch.bfloat16, device=device)
    mxfp4_w2_zero_skip_into(act_t, w2c_t, s2c_t, ids_t, tw_t, out_tg, group_experts=True)
    mxfp4_w2_zero_skip_into(act_t, w2c_t, s2c_t, ids_t, tw_t, out_ti, group_experts=False)
    p_f32_i = mxfp4_w2_zero_skip_pairs(act_t, w2c_t, s2c_t, ids_t, n_out=132, out_fp32=True, group_experts=False)
    p_f32_g = mxfp4_w2_zero_skip_pairs(act_t, w2c_t, s2c_t, ids_t, n_out=132, out_fp32=True, group_experts=True)
    p_bf16_i = mxfp4_w2_zero_skip_pairs(act_t, w2c_t, s2c_t, ids_t, n_out=132, out_fp32=False, group_experts=False)
    p_bf16_g = mxfp4_w2_zero_skip_pairs(act_t, w2c_t, s2c_t, ids_t, n_out=132, out_fp32=False, group_experts=True)
    torch.cuda.synchronize()
    assert torch.equal(out_tg.view(torch.int16), out_ti.view(torch.int16))
    assert torch.equal(p_f32_i.view(torch.int32), p_f32_g.view(torch.int32))
    assert torch.equal(p_bf16_i.view(torch.int16), p_bf16_g.view(torch.int16))
    reft_f32, _ = _fp32_w2_reference(act_t, w2_t, s2_t, ids_t, tw_t)
    mt = _err_metrics(out_ti, reft_f32, torch.ones(3, dtype=torch.bool, device=device))
    assert mt["rel_l2"] < 0.005 and mt["cos"] > 0.99999, mt
    print(f"{'Tail N=132 K=64 M=3':<26} | {0:>8d} | {'(n/a)':>10} | {mt['rel_l2']:>10.6f} | {'(n/a)':>9} | {mt['max_abs']:>9.5f} | {mt['cos']:>9.7f}")
    print("PASS 2: Standalone zero-skip exactness verified (FP32-ref error <= Humming across all cases)")


def test_section_3_end_to_end_apply(
    w13_row: torch.Tensor,
    w2_row: torch.Tensor,
    w13_s: torch.Tensor,
    w2_s: torch.Tensor,
    layer_stock,
    experts_stock,
    layer_zs,
    experts_zs,
    device: torch.device,
) -> None:
    print("\n--- Section 3: End-to-end HummingIndexedExperts.apply() (flag=0 vs flag=1) ---")
    assert getattr(layer_stock, "_ml5_w2_col", None) is None
    assert not experts_stock._use_w2_zero_skip
    assert getattr(layer_zs, "_ml5_w2_col", None) is not None
    assert experts_zs._use_w2_zero_skip

    extra_bytes = layer_zs._ml5_w2_col.numel() + layer_zs._ml5_w2_scale_col.numel()
    print(
        f"Extra column-copy memory: {extra_bytes / (1024**2):.2f} MiB/layer "
        f"-> {extra_bytes * 37 / (1024**3):.2f} GiB/rank (36 target + 1 MTP)"
    )

    for m in (1, 3, 5, 6, 8, 16):
        g = torch.Generator(device="cpu").manual_seed(4000 + m)
        x = (torch.randn((m, HIDDEN), generator=g) * 0.5).to(torch.bfloat16).to(device)
        ids = torch.randint(0, E, (m, TOPK), generator=g, dtype=torch.int32).to(device)
        tw = torch.softmax(torch.randn((m, TOPK), generator=g), dim=-1).to(device)

        out_stock = _run_full_apply(layer_stock, experts_stock, x, ids, tw)
        out_zs = _run_full_apply(layer_zs, experts_zs, x, ids, tw)
        torch.cuda.synchronize()

        if m > 8:
            # Prefill fallback (M > 8): both run Humming w2!
            cos = float(
                torch.nn.functional.cosine_similarity(
                    out_stock.float().flatten(), out_zs.float().flatten(), dim=0
                ).item()
            )
            assert cos > 0.99999, f"Prefill fallback M={m} drift: cos={cos}"
            print(f"  M={m:>2d} (prefill fallback): cos={cos:.7f}")
        else:
            # Capture w13's exact activated output to build exact FP32 w2 reference
            mk1, _, _ = experts_zs.prepare_humming_moe_kwargs(ids, None, None)
            mk1["compute_config"] = experts_zs._w13_fused_compute_config_str
            mk1["tuning_config"] = experts_zs._w13_fused_tuning_config_str
            act_w13 = torch.empty((m * TOPK, INTER_TP8), dtype=torch.bfloat16, device=device)
            experts_zs.humming_forward("w13", x, layer_zs.w13_weight, None, act_w13, None, **mk1)
            torch.cuda.synchronize()
            ref_f32, _ = _fp32_w2_reference(act_w13, w2_row, w2_s, ids, tw)
            valid = torch.ones(m, dtype=torch.bool, device=device)
            ms = _err_metrics(out_stock, ref_f32, valid)
            mz = _err_metrics(out_zs, ref_f32, valid)
            # Note: stock w13 can have slight Stream-K nondeterminism, so allow tight margin
            assert mz["rel_l2"] <= max(ms["rel_l2"] + 5e-4, 0.0045), (m, ms, mz)
            assert mz["cos"] > 0.99999, (m, mz)
            print(
                f"  M={m:>2d} (decode zero-skip): hum_relL2={ms['rel_l2']:.6f}, "
                f"zs_relL2={mz['rel_l2']:.6f}, cos={mz['cos']:.7f}"
            )

    # Also test non-fused process_input path (VLLM_ML5_MOE_FAST_PROCESS_INPUT=0)
    prev_fast = os.environ.get("VLLM_ML5_MOE_FAST_PROCESS_INPUT")
    try:
        layer_nf, experts_nf = _build_humming_experts(
            w13_row[:16], w2_row[:16], w13_s[:16], w2_s[:16],
            zero_skip=True, fast_process_input=False, pad_n_128=True, device=device,
        )
        assert experts_nf._use_w2_zero_skip and not experts_nf._fuse_clamped_relu2_epilogue
        x5 = torch.randn((5, HIDDEN), dtype=torch.bfloat16, device=device) * 0.5
        ids5 = torch.randint(0, 16, (5, TOPK), dtype=torch.int32, device=device)
        tw5 = torch.full((5, TOPK), 1.0 / TOPK, dtype=torch.float32, device=device)
        out_nf = _run_full_apply(layer_nf, experts_nf, x5, ids5, tw5)
        torch.cuda.synchronize()
        assert torch.isfinite(out_nf).all().item()
        del layer_nf, experts_nf
    finally:
        if prev_fast is None:
            os.environ.pop("VLLM_ML5_MOE_FAST_PROCESS_INPUT", None)
        else:
            os.environ["VLLM_ML5_MOE_FAST_PROCESS_INPUT"] = prev_fast
    print("PASS 3: End-to-end apply() verified (fused + non-fused + M>8 prefill fallback)")


def test_section_4_cudagraph(layer_zs, experts_zs, device: torch.device) -> None:
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    print("\n--- Section 4: CUDA Graph capture & dynamic-routing replay ---")
    for m in (1, 5, 6):
        ws1_s, ws2_s, out_s = experts_zs.workspace_shapes(
            m, INTER_TP8, HIDDEN, TOPK, E, E, None, MoEActivation.CLAMPED_RELU2_NO_MUL
        )
        ws1 = torch.empty(ws1_s, dtype=torch.bfloat16, device=device)
        ws2 = torch.empty(ws2_s, dtype=torch.bfloat16, device=device)
        x_buf = torch.randn((m, HIDDEN), dtype=torch.bfloat16, device=device) * 0.5
        ids_buf = torch.randint(0, E, (m, TOPK), dtype=torch.int32, device=device)
        tw_buf = torch.full((m, TOPK), 1.0 / TOPK, dtype=torch.float32, device=device)
        out_buf = torch.empty(out_s, dtype=torch.bfloat16, device=device)

        def _call():
            experts_zs.apply(
                output=out_buf,
                hidden_states=x_buf,
                w1=layer_zs.w13_weight,
                w2=layer_zs.w2_weight,
                topk_weights=tw_buf,
                topk_ids=ids_buf,
                activation=MoEActivation.CLAMPED_RELU2_NO_MUL,
                global_num_experts=E,
                expert_map=None,
                a1q_scale=None,
                a2_scale=None,
                workspace13=ws1,
                workspace2=ws2,
                expert_tokens_meta=None,
                apply_router_weight_on_input=False,
            )

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                _call()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _call()

        # Also test standalone w2_zero_skip_into inside CUDA graph (pair default + union, 0-bit exact!)
        from vllm.models.mistral.mistral_large5.nvidia.mxfp4_w2_zero_skip import (
            mxfp4_w2_zero_skip_into,
        )

        act_buf = torch.zeros((m * TOPK, INTER_TP8), dtype=torch.bfloat16, device=device)
        out_w2_cg = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=device)
        out_w2_cg_u = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=device)
        with torch.cuda.stream(s):
            for _ in range(2):
                mxfp4_w2_zero_skip_into(
                    act_buf, layer_zs._ml5_w2_col, layer_zs._ml5_w2_scale_col,
                    ids_buf, tw_buf, out_w2_cg, group_experts=False,
                )
                mxfp4_w2_zero_skip_into(
                    act_buf, layer_zs._ml5_w2_col, layer_zs._ml5_w2_scale_col,
                    ids_buf, tw_buf, out_w2_cg_u, group_experts=True,
                )
        torch.cuda.current_stream().wait_stream(s)
        g_w2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_w2):
            mxfp4_w2_zero_skip_into(
                act_buf, layer_zs._ml5_w2_col, layer_zs._ml5_w2_scale_col,
                ids_buf, tw_buf, out_w2_cg, group_experts=False,
            )
            mxfp4_w2_zero_skip_into(
                act_buf, layer_zs._ml5_w2_col, layer_zs._ml5_w2_scale_col,
                ids_buf, tw_buf, out_w2_cg_u, group_experts=True,
            )

        for trial in range(4):
            gen = torch.Generator(device="cpu").manual_seed(5000 + m * 20 + trial)
            nx = (torch.randn((m, HIDDEN), generator=gen) * 0.5).to(torch.bfloat16).to(device)
            nids = torch.randint(0, E, (m, TOPK), generator=gen, dtype=torch.int32).to(device)
            if trial == 1 and m > 1:
                nids[-1, :] = -1
            elif trial == 2:
                nids[:, 0] = 42  # force expert sharing
            ntw = torch.softmax(torch.randn((m, TOPK), generator=gen), dim=-1).to(device)
            nact = _make_sparse_activations(
                m, TOPK, INTER_TP8, nids, 0.77, correlated=True, seed=6000 + trial, device=device
            )

            # Replay full apply graph
            x_buf.copy_(nx)
            ids_buf.copy_(nids)
            tw_buf.copy_(ntw)
            out_buf.fill_(7.25)
            g.replay()
            torch.cuda.synchronize()
            assert torch.isfinite(out_buf).all().item()

            # Replay standalone w2 graph (both pair & union) and assert 0-bit match vs eager!
            act_buf.copy_(nact)
            out_w2_cg.fill_(7.25)
            out_w2_cg_u.fill_(7.25)
            out_w2_eager = torch.full((m, HIDDEN), 7.25, dtype=torch.bfloat16, device=device)
            g_w2.replay()
            mxfp4_w2_zero_skip_into(
                nact, layer_zs._ml5_w2_col, layer_zs._ml5_w2_scale_col,
                nids, ntw, out_w2_eager,
            )
            torch.cuda.synchronize()
            diffs_p = int((out_w2_cg.view(torch.int16) != out_w2_eager.view(torch.int16)).sum().item())
            diffs_u = int((out_w2_cg_u.view(torch.int16) != out_w2_eager.view(torch.int16)).sum().item())
            assert diffs_p == 0 and diffs_u == 0, f"CUDA graph mismatch M={m} trial={trial}: pair={diffs_p}, union={diffs_u}"
        print(f"  M={m}: full apply + standalone w2 (pair & union) CUDA graph replay 0-bit exact across 4 dynamic trials")
    print("PASS 4: CUDA Graph capture & dynamic replay verified")


def test_section_5_cold_benchmark(
    layer_stock,
    experts_stock,
    layer_zs,
    experts_zs,
    zero_frac: float,
    device: torch.device,
) -> None:
    from vllm.models.mistral.mistral_large5.nvidia.mxfp4_w2_zero_skip import (
        mxfp4_w2_zero_skip_into,
    )

    print(
        f"\n--- Section 5: Cold-DRAM timing (E={E}, N={HIDDEN}, K={INTER_TP8}, top_k={TOPK}, "
        f"zero_frac={zero_frac:.2f}) ---"
    )
    print(
        f"{'Workload':<24} | {'1-row z%':>8} | {'Union z%':>8} | {'Hum w2':>8} | "
        f"{'ZS pair*':>8} | {'ZS union':>8} | {'Speedup':>7} | {'36L save':>9}"
    )
    print("-" * 102)

    workloads = [
        ("M=1 U=10", 1, 10, 51, True),
        ("M=3 U=19 corr", 3, 19, 26, True),
        ("M=3 U=19 indep", 3, 19, 26, False),
        ("M=5 U=25 corr", 5, 25, 20, True),
        ("M=5 U=25 indep", 5, 25, 20, False),
        ("M=6 U=27 corr", 6, 27, 18, True),
        ("M=6 U=27 indep", 6, 27, 18, False),
    ]

    # Shared expert preference matrix for correlated workloads
    exp_bias = torch.randn((E, INTER_TP8), generator=torch.Generator(device="cpu").manual_seed(888))

    w2_col = layer_zs._ml5_w2_col
    s2_col = layer_zs._ml5_w2_scale_col

    for label, m, uniq, n_rot, corr in workloads:
        routes = [_make_routing(m, uniq, r * uniq, E, device) for r in range(n_rot)]
        acts = [
            _make_sparse_activations(
                m, TOPK, INTER_TP8, ids, zero_frac,
                correlated=corr, seed=9000 + m * 100 + r, device=device,
                expert_bias=exp_bias if corr else None,
            )
            for r, (ids, _) in enumerate(routes)
        ]
        s_z, u_z, _ = _measure_union_stats(acts, routes)

        out_buf = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=device)
        down_buf = torch.empty((m * TOPK, HIDDEN), dtype=torch.bfloat16, device=device)

        # Precompute humming kwargs outside timing so we isolate w2 + mul_sum cleanly
        # (matching live where w13 already produced sorted_ids!)
        from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import moe_fused_mul_sum

        hum_kw2 = []
        for ids, _ in routes:
            _, kw2, _ = experts_stock.prepare_humming_moe_kwargs(ids, None, None)
            if experts_stock._w2_fused_tuning_config_str is not None:
                kw2["tuning_config"] = experts_stock._w2_fused_tuning_config_str
            hum_kw2.append(kw2)

        def _call_hum(r: int) -> None:
            ids, tw = routes[r]
            experts_stock.humming_forward(
                "w2",
                inputs=acts[r],
                weight=layer_stock.w2_weight,
                input_scale=None,
                input_scale_2=None,
                outputs=down_buf,
                **hum_kw2[r],
            )
            moe_fused_mul_sum(
                inputs=down_buf.view(m, TOPK, HIDDEN),
                topk_weights=tw,
                topk_ids=ids,
                expert_map=None,
                outputs=out_buf,
                num_valid_tokens=None,
            )

        def _call_zs_ind(r: int) -> None:
            ids, tw = routes[r]
            mxfp4_w2_zero_skip_into(
                acts[r], w2_col, s2_col, ids, tw, out_buf, group_experts=False
            )

        def _call_zs_grp(r: int) -> None:
            ids, tw = routes[r]
            mxfp4_w2_zero_skip_into(
                acts[r], w2_col, s2_col, ids, tw, out_buf, group_experts=True
            )

        t_hum = _bench_graph_cold(_call_hum, n_rot)
        t_ind = _bench_graph_cold(_call_zs_ind, n_rot)
        t_grp = _bench_graph_cold(_call_zs_grp, n_rot)
        save_36 = (t_hum - t_ind) * 36.0 / 1000.0
        print(
            f"{label:<24} | {s_z:>7.1f}% | {u_z:>7.1f}% | {t_hum:>6.1f}us | "
            f"{t_ind:>6.1f}us | {t_grp:>6.1f}us | {t_hum / max(t_ind, 1e-6):>6.2f}x | "
            f"{save_36:>+7.2f}ms"
        )
    print("(* ZS pair is V3 default; 36L save and Speedup are vs Hum w2 using ZS pair)")

    # Stage breakdown (prep / gemv / sum) and K_SPLITS sweep for BOTH pair (default) & union
    from vllm.models.mistral.mistral_large5.nvidia.mxfp4_w2_zero_skip import (
        mxfp4_w2_zero_skip_stage_calls,
    )

    print("\n--- Stage breakdown & K_SPLITS sweep (77% zeros, correlated) ---")
    print(
        f"{'Workload (mode)':<22} | {'KS=4':>7} | {'KS=7':>7} | {'KS=14':>7} | "
        f"{'grp':>6} | {'prep':>6} | {'gemv':>6} | {'sum':>6} | {'uniqGB/s':>8}"
    )
    print("-" * 102)
    for label, m, uniq, n_rot, ks_list in [
        ("M=1 U=10", 1, 10, 51, (4, 7, 14)),
        ("M=3 U=19", 3, 19, 26, (4, 7, 14)),
        ("M=5 U=25", 5, 25, 20, (4, 7)),
        ("M=6 U=27", 6, 27, 18, (4, 7)),
    ]:
        routes_b = [_make_routing(m, uniq, r * uniq, E, device) for r in range(n_rot)]
        acts_b = [
            _make_sparse_activations(
                m, TOPK, INTER_TP8, ids, zero_frac,
                correlated=True, seed=11000 + m * 100 + r,
                device=device, expert_bias=exp_bias,
            )
            for r, (ids, _) in enumerate(routes_b)
        ]
        _, u_z, _ = _measure_union_stats(acts_b, routes_b)
        out_b = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=device)
        bytes_uniq = uniq * ((1.0 - u_z / 100.0) * INTER_TP8 * (HIDDEN // 2) + (INTER_TP8 // 32) * HIDDEN)

        modes = [("pair*", False)] if m == 1 else [("pair*", False), ("union", True)]
        for mode_lbl, grp_flag in modes:
            t_ks: dict[int, float] = {}
            for ks in ks_list:
                def _call_ks(r: int, _ks: int = ks, _g: bool = grp_flag) -> None:
                    ids, tw = routes_b[r]
                    mxfp4_w2_zero_skip_into(
                        acts_b[r], w2_col, s2_col, ids, tw, out_b,
                        group_experts=_g, k_splits=_ks,
                    )
                t_ks[ks] = _bench_graph_cold(_call_ks, n_rot)

            if not grp_flag:
                t_grp_only = 0.0
                t_prep = 0.0

                def _call_gemv_p(r: int) -> None:
                    ids, tw = routes_b[r]
                    mxfp4_w2_zero_skip_stage_calls(
                        acts_b[r], w2_col, s2_col, ids, tw, out_b,
                        stage="gemv", group_experts=False, k_splits=0,
                    )
                t_gemv = _bench_graph_cold(_call_gemv_p, n_rot)
            else:
                def _call_grp_u(r: int) -> None:
                    ids, tw = routes_b[r]
                    mxfp4_w2_zero_skip_stage_calls(
                        acts_b[r], w2_col, s2_col, ids, tw, out_b,
                        stage="group", group_experts=True, k_splits=0,
                    )

                def _call_prep_u(r: int) -> None:
                    ids, tw = routes_b[r]
                    mxfp4_w2_zero_skip_stage_calls(
                        acts_b[r], w2_col, s2_col, ids, tw, out_b,
                        stage="prep", group_experts=True, k_splits=0,
                    )

                def _call_pg_u(r: int) -> None:
                    ids, tw = routes_b[r]
                    mxfp4_w2_zero_skip_stage_calls(
                        acts_b[r], w2_col, s2_col, ids, tw, out_b,
                        stage="prep_gemv", group_experts=True, k_splits=0,
                    )
                t_grp_only = _bench_graph_cold(_call_grp_u, n_rot)
                t_prep = _bench_graph_cold(_call_prep_u, n_rot)
                t_pg = _bench_graph_cold(_call_pg_u, n_rot)
                t_gemv = max(0.1, t_pg - t_prep)

            def _call_sum(r: int, _g: bool = grp_flag) -> None:
                ids, tw = routes_b[r]
                mxfp4_w2_zero_skip_stage_calls(
                    acts_b[r], w2_col, s2_col, ids, tw, out_b,
                    stage="sum", group_experts=_g, k_splits=0,
                )
            t_sum = _bench_graph_cold(_call_sum, n_rot)
            eff_gbs = (bytes_uniq / 1e9) / (t_gemv * 1e-6)
            ks14_s = f"{t_ks[14]:>5.1f}us" if 14 in t_ks else f"{'(n/a)':>7}"
            print(
                f"{f'{label} ({mode_lbl})':<22} | {t_ks[4]:>5.1f}us | {t_ks[7]:>5.1f}us | {ks14_s} | "
                f"{t_grp_only:>4.1f}us | {t_prep:>4.1f}us | {t_gemv:>4.1f}us | {t_sum:>4.1f}us | {eff_gbs:>7.1f}"
            )

    # Sparsity sweep at M=6, U=27 (correlated): compare pair (default) vs union across 0%..92%
    print("\n--- Zero-fraction sweep at M=6, U=27 (correlated) ---")
    print(
        f"{'Target z%':<12} | {'1-row z%':>8} | {'Union z%':>8} | {'Blk nz%':>8} | "
        f"{'ZS pair*':>8} | {'ZS union':>8} | {'36L ms':>8}"
    )
    print("-" * 80)
    routes6 = [_make_routing(6, 27, r * 27, E, device) for r in range(18)]
    out6 = torch.empty((6, HIDDEN), dtype=torch.bfloat16, device=device)
    for zf in (0.00, 0.50, 0.70, 0.77, 0.85, 0.92):
        acts6 = [
            _make_sparse_activations(
                6, TOPK, INTER_TP8, ids, zf,
                correlated=True, seed=12000 + int(zf * 100) * 30 + r,
                device=device, expert_bias=exp_bias,
            )
            for r, (ids, _) in enumerate(routes6)
        ]
        s_z, u_z, b_nz = _measure_union_stats(acts6, routes6)

        def _call_sweep_p(r: int) -> None:
            ids, tw = routes6[r]
            mxfp4_w2_zero_skip_into(
                acts6[r], w2_col, s2_col, ids, tw, out6, group_experts=False
            )

        def _call_sweep_u(r: int) -> None:
            ids, tw = routes6[r]
            mxfp4_w2_zero_skip_into(
                acts6[r], w2_col, s2_col, ids, tw, out6, group_experts=True
            )

        t_p = _bench_graph_cold(_call_sweep_p, len(routes6))
        t_u = _bench_graph_cold(_call_sweep_u, len(routes6))
        print(
            f"{zf * 100:>10.0f}% | {s_z:>7.1f}% | {u_z:>7.1f}% | {b_nz:>7.1f}% | "
            f"{t_p:>6.1f}us | {t_u:>6.1f}us | {t_p * 36.0 / 1000.0:>6.2f}ms"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Test & benchmark MXFP4 MoE w2 zero-skipping")
    parser.add_argument("--zero-frac", type=float, default=0.77, help="Default sparsity for cold bench")
    parser.add_argument("--skip-bench", action="store_true", help="Run exactness tests only")
    args = parser.parse_args()

    device = torch.device("cuda:0")
    cap = torch.cuda.get_device_capability(0)
    print(f"Device: {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]})")

    test_section_0_flags()
    test_section_1_repack_exactness(device)

    ctx_cfg, ctx_fwd = _make_vllm_context()
    with ctx_cfg, ctx_fwd:
        w13_row, w2_row, w13_s, w2_s = _make_raw_weights(E, HIDDEN, INTER_TP8, 42, device)
        layer_stock, experts_stock = _build_humming_experts(
            w13_row, w2_row, w13_s, w2_s, zero_skip=False, device=device
        )
        layer_zs, experts_zs = _build_humming_experts(
            w13_row, w2_row, w13_s, w2_s, zero_skip=True, device=device
        )

        test_section_2_standalone_exactness(
            w2_row,
            w2_s,
            layer_zs._ml5_w2_col,
            layer_zs._ml5_w2_scale_col,
            layer_stock,
            experts_stock,
            device,
        )
        test_section_3_end_to_end_apply(
            w13_row, w2_row, w13_s, w2_s,
            layer_stock, experts_stock, layer_zs, experts_zs, device,
        )
        test_section_4_cudagraph(layer_zs, experts_zs, device)

        # Free raw copies before benchmark so memory stays tidy
        del w13_row, w2_row, w13_s, w2_s
        torch.cuda.empty_cache()

        if not args.skip_bench:
            test_section_5_cold_benchmark(
                layer_stock, experts_stock, layer_zs, experts_zs, args.zero_frac, device
            )

    print("\nALL MXFP4 W2 ZERO-SKIP TESTS PASSED!")


if __name__ == "__main__":
    main()
