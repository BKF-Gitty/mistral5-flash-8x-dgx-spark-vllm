#!/usr/bin/env python3
"""Single-GB10 bit-exactness & cold-L2 benchmark for TP8 Humming MXFP4 MoE:
  1. Prove pad_n_to_multiple=128 (w13 N=896) vs pad_n_to_multiple=256 (w13 N=1024)
     output exactness (checking torch.equal + max_abs_diff) at M=1 (10 experts),
     M=5 (25 unique experts), M=8, and M=128 (prefill).
  2. Benchmark pad_n=256 (1024) vs pad_n=128 (896) and Humming block_N=64 vs 128
     at N=896 for 10 active experts (M=1) and 25 active experts (M=5) with
     rotating expert routing sets (100% cold-L2 on GB10 24 MiB L2).
"""

from __future__ import annotations

import json
import os
import statistics
import time
from typing import Any

import torch

E = 512
TOPK = 10
HIDDEN = 1536
INTER = 896  # TP8: 7168 / 8
CLAMP_SCALE = 7.0


def _make_mxfp4_weights(seed: int, device: torch.device):
    """Create canonical uint8 packed MXFP4 weights & E8M0 scales matching ML5 TP8."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    # Packed FP4 uint8: (E, N, K//2), E8M0 scales uint8: (E, N, K//32)
    # Realistic scale range (exponent 118..122 -> 2^-9..2^-5) so outputs are O(1)
    w13 = torch.randint(0, 256, (E, INTER, HIDDEN // 2), generator=g, dtype=torch.uint8).to(device)
    w2 = torch.randint(0, 256, (E, HIDDEN, INTER // 2), generator=g, dtype=torch.uint8).to(device)
    w13_s = torch.randint(118, 123, (E, INTER, HIDDEN // 32), generator=g, dtype=torch.uint8).to(device)
    w2_s = torch.randint(118, 123, (E, HIDDEN, INTER // 32), generator=g, dtype=torch.uint8).to(device)
    return w13, w2, w13_s, w2_s


def _build_humming_experts(
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_s: torch.Tensor,
    w2_s: torch.Tensor,
    *,
    pad_n_128: bool,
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
        convert_to_humming_moe_kernel_format,
        get_humming_moe_quant_config,
        stage_moe_weights_for_humming,
    )
    from vllm.model_executor.layers.quantization.utils.humming.schema import (
        humming_moe_input_schema,
    )

    os.environ["VLLM_MISTRAL5_HUMMING_PAD_N_128"] = "1" if pad_n_128 else "0"
    p_cfg = FusedMoEParallelConfig.make_no_parallel()
    moe_cfg = FusedMoEConfig(
        num_experts=E,
        experts_per_token=TOPK,
        hidden_dim=HIDDEN,
        intermediate_size=INTER,
        num_local_experts=E,
        num_logical_experts=E,
        activation=MoEActivation.CLAMPED_RELU2_NO_MUL,
        device=device,
        routing_method=RoutingMethodType.Renormalize,
        moe_parallel_config=p_cfg,
        in_dtype=torch.bfloat16,
        max_num_tokens=2048,
        moe_backend="humming",
        activation_clamped_relu2_limit=CLAMP_SCALE,
    )
    layer = torch.nn.Module()
    layer.moe_config = moe_cfg
    layer.params_dtype = torch.bfloat16
    layer.layer_name = "model.layers.4.mlp.experts"
    stage_moe_weights_for_humming(
        layer, w13.clone(), w2.clone(), w13_s.clone(), w2_s.clone()
    )
    humming_cfgs = convert_to_humming_moe_kernel_format(
        layer,
        quant_config={"quant_method": "mxfp4"},
        input_schema=humming_moe_input_schema(None),
        allow_input_schema_fallback=False,
    )
    qcfg = get_humming_moe_quant_config(layer, humming_configs=humming_cfgs)
    experts = HummingIndexedExperts(moe_config=moe_cfg, quant_config=qcfg)
    weight_bytes = sum(p.numel() * p.element_size() for p in layer.parameters())
    return layer, experts, humming_cfgs, weight_bytes


def _make_routing(m: int, unique_experts: int, offset: int, device: torch.device):
    """Build deterministic (topk_ids, topk_weights) hitting exactly `unique_experts`."""
    total_slots = m * TOPK
    assert unique_experts <= total_slots and unique_experts >= TOPK
    # Assign each token TOPK distinct experts drawn from [offset .. offset + unique_experts)
    ids = torch.empty((m, TOPK), dtype=torch.int32)
    pool = [(offset + i) % E for i in range(unique_experts)]
    for t in range(m):
        # Stride through pool so every pool expert is hit at least once and each row has distinct IDs
        start = (t * (unique_experts - TOPK)) // max(1, m - 1) if m > 1 else 0
        row = [pool[(start + j) % unique_experts] for j in range(TOPK)]
        ids[t] = torch.tensor(row, dtype=torch.int32)
    actual_u = int(ids.unique().numel())
    assert actual_u == unique_experts, f"Expected {unique_experts} unique, got {actual_u}"
    w = torch.full((m, TOPK), 1.0 / TOPK, dtype=torch.float32)
    return ids.to(device), w.to(device)


def _run_experts(layer, experts, x, topk_ids, topk_weights):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    m = x.shape[0]
    ws1_shape, ws2_shape, out_shape = experts.workspace_shapes(
        m, INTER, HIDDEN, TOPK, E, E, None, MoEActivation.CLAMPED_RELU2_NO_MUL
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
        global_num_experts=E,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=ws1,
        workspace2=ws2,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )
    return out


def _bench_moe_cold(
    layer,
    experts,
    x: torch.Tensor,
    routes: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    warmup: int = 3,
    iters: int = 11,
    only_w13: bool = False,
) -> float:
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    m = x.shape[0]
    ws1_shape, ws2_shape, out_shape = experts.workspace_shapes(
        m, INTER, HIDDEN, TOPK, E, E, None, MoEActivation.CLAMPED_RELU2_NO_MUL
    )
    ws1 = torch.empty(ws1_shape, dtype=torch.bfloat16, device=x.device)
    ws2 = torch.empty(ws2_shape, dtype=torch.bfloat16, device=x.device)
    out = torch.empty(out_shape, dtype=torch.bfloat16, device=x.device)
    n_rot = len(routes)

    def _call_one(r_idx: int) -> None:
        tids, tws = routes[r_idx]
        if only_w13:
            buffers = experts.prepare_buffers(
                ws1, ws2, m, TOPK, MoEActivation.CLAMPED_RELU2_NO_MUL
            )
            mk1, _, _ = experts.prepare_humming_moe_kwargs(tids, None, None)
            if experts._fuse_clamped_relu2_epilogue:
                mk1["compute_config"] = experts._w13_fused_compute_config_str
                mk1["tuning_config"] = experts._w13_fused_tuning_config_str
                experts.humming_forward(
                    "w13",
                    inputs=x,
                    weight=layer.w13_weight,
                    input_scale=None,
                    input_scale_2=None,
                    outputs=buffers["quanted_down_input"],
                    **mk1,
                )
            else:
                inp, s1, s2 = experts.process_input(
                    "w13", inputs=x, input_scale=None, quanted_input=buffers.get("quanted_gate_up_input")
                )
                experts.humming_forward(
                    "w13",
                    inputs=inp,
                    weight=layer.w13_weight,
                    input_scale=s1,
                    input_scale_2=s2,
                    outputs=buffers["gate_up_output"],
                    **mk1,
                )
        else:
            experts.apply(
                output=out,
                hidden_states=x,
                w1=layer.w13_weight,
                w2=layer.w2_weight,
                topk_weights=tws,
                topk_ids=tids,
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

    stream = torch.cuda.Stream(device=x.device)
    with torch.cuda.stream(stream):
        _call_one(0)
        if n_rot > 1:
            _call_one(1)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(g, stream=stream):
        for r in range(n_rot):
            _call_one(r)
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
            samples.append(ev_s.elapsed_time(ev_e) * 1000.0 / n_rot)
    del g
    return statistics.median(samples)


def main() -> None:
    os.environ["VLLM_ML5_MOE_FAST_PROCESS_INPUT"] = "1"
    device = torch.device("cuda", 0)
    torch.manual_seed(42)
    print(f"Device: {torch.cuda.get_device_name(0)} (sm_{torch.cuda.get_device_capability()[0]}{torch.cuda.get_device_capability()[1]}), FAST_PROCESS_INPUT=1")

    from vllm.config import (
        CompilationConfig,
        DeviceConfig,
        LoadConfig,
        ParallelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.forward_context import set_forward_context

    vllm_config = VllmConfig.__new__(VllmConfig)
    vllm_config.model_config = None
    vllm_config.parallel_config = ParallelConfig(tensor_parallel_size=1)
    vllm_config.device_config = DeviceConfig("cuda")
    vllm_config.load_config = LoadConfig()
    vllm_config.quant_config = None
    vllm_config.cache_config = type("CC", (), {"block_size": 16})()
    vllm_config.scheduler_config = type("SC", (), {"max_num_batched_tokens": 2048, "max_num_seqs": 8})()
    vllm_config.compilation_config = CompilationConfig(custom_ops=["all"])

    with set_current_vllm_config(vllm_config), set_forward_context(None, vllm_config):
        w13, w2, w13_s, w2_s = _make_mxfp4_weights(123, device)
        l256, e256, cfg256, bytes256 = _build_humming_experts(
            w13, w2, w13_s, w2_s, pad_n_128=False, device=device
        )
        l128, e128, cfg128, bytes128 = _build_humming_experts(
            w13, w2, w13_s, w2_s, pad_n_128=True, device=device
        )
        del w13, w2, w13_s, w2_s
        torch.cuda.empty_cache()

        print(
            f"pad_n=256: w13 shape_n={cfg256['w13'].shape_n} (pad={cfg256['w13'].pad_shape_n}), "
            f"w2 shape_k={cfg256['w2'].shape_k} (pad={cfg256['w2'].pad_shape_k}), "
            f"bytes={bytes256/1e6:.2f} MB/layer ({bytes256*38/1e9:.2f} GB x38)"
        )
        print(
            f"pad_n=128: w13 shape_n={cfg128['w13'].shape_n} (pad={cfg128['w13'].pad_shape_n}), "
            f"w2 shape_k={cfg128['w2'].shape_k} (pad={cfg128['w2'].pad_shape_k}), "
            f"bytes={bytes128/1e6:.2f} MB/layer ({bytes128*38/1e9:.2f} GB x38), "
            f"saved={(bytes256-bytes128)*38/1e9:.2f} GB/rank"
        )
        assert cfg256["w13"].shape_n == 1024 and cfg256["w13"].pad_shape_n == 128
        assert cfg128["w13"].shape_n == 896 and cfg128["w13"].pad_shape_n == 0

        print("\nALL Humming heuristics (pad_n=256 w13):")
        for lo, hi, c in e256.w13_tuning_config:
            print(f"  ({lo}, {hi}]: blk={c['block_shape']} warp={c['warp_shape']} ctas={c['num_ctas_per_sm']} SK={c['use_stream_k']} stg={c['num_stages']}")
        print("ALL Humming heuristics (pad_n=128 w13):")
        for lo, hi, c in e128.w13_tuning_config:
            print(f"  ({lo}, {hi}]: blk={c['block_shape']} warp={c['warp_shape']} ctas={c['num_ctas_per_sm']} SK={c['use_stream_k']} stg={c['num_stages']}")
        print("ALL Humming heuristics (pad_n=128 w2):")
        for lo, hi, c in e128.w2_tuning_config:
            print(f"  ({lo}, {hi}]: blk={c['block_shape']} warp={c['warp_shape']} ctas={c['num_ctas_per_sm']} SK={c['use_stream_k']} stg={c['num_stages']}")

        # 1. Exactness: pad_n=128 vs pad_n=256 (both deterministic SK=False AND production SK=True)
        print(
            f"\n_fuse_clamped_relu2_epilogue: e256={e256._fuse_clamped_relu2_epilogue}, "
            f"e128={e128._fuse_clamped_relu2_epilogue}"
        )

        def _set_w13_cfg(exp, cfg_list):
            exp.w13_tuning_config = cfg_list
            exp.w13_tuning_config_str = json.dumps(cfg_list)
            if exp._fuse_clamped_relu2_epilogue:
                exp._w13_fused_tuning_config_str = json.dumps(
                    [[lo, hi, {**c, "use_pdl": False}] for lo, hi, c in cfg_list]
                )

        def _set_w2_cfg(exp, cfg_list):
            exp.w2_tuning_config = cfg_list
            exp.w2_tuning_config_str = json.dumps(cfg_list)
            if exp._fuse_clamped_relu2_epilogue:
                exp._w2_fused_tuning_config_str = json.dumps(
                    [[lo, hi, {**c, "use_pdl": False}] for lo, hi, c in cfg_list]
                )

        orig_256_w13 = e256.w13_tuning_config
        orig_256_w2 = e256.w2_tuning_config
        orig_128_w13 = e128.w13_tuning_config
        orig_128_w2 = e128.w2_tuning_config

        print("\n=== 1A. BIT-EXACTNESS CHECK (deterministic SK=False): pad_n=128 (896) vs pad_n=256 (1024) ===")
        _set_w13_cfg(e256, [(lo, hi, {**c, "use_stream_k": False}) for lo, hi, c in orig_256_w13])
        _set_w2_cfg(e256, [(lo, hi, {**c, "use_stream_k": False}) for lo, hi, c in orig_256_w2])
        _set_w13_cfg(e128, [(lo, hi, {**c, "use_stream_k": False}) for lo, hi, c in orig_128_w13])
        _set_w2_cfg(e128, [(lo, hi, {**c, "use_stream_k": False}) for lo, hi, c in orig_128_w2])
        for label, m, uniq in (
            ("M=1 (10 experts)", 1, 10),
            ("M=5 (25 experts)", 5, 25),
            ("M=8 (45 experts)", 8, 45),
            ("M=128 (prefill)", 128, 300),
        ):
            x = torch.randn(m, HIDDEN, dtype=torch.bfloat16, device=device) * 0.5
            tids, tws = _make_routing(m, uniq, 0, device)
            vm = e128.estimate_local_valid_shape_m(tids)
            o256 = _run_experts(l256, e256, x, tids, tws)
            o128 = _run_experts(l128, e128, x, tids, tws)
            torch.cuda.synchronize()
            bit_eq = bool(torch.equal(o256, o128))
            diff = (o256.float() - o128.float()).abs()
            max_d = diff.max().item()
            omax = o256.float().abs().max().item()
            n_diff = int((o256 != o128).sum().item())
            print(
                f"  {label:<20} (valid_m={vm:>4}): bit_identical={bit_eq} "
                f"n_diff={n_diff}/{o128.numel()} max_abs={max_d:.3e} omax={omax:.3e}"
            )
            assert bit_eq, f"SK=False {label}: expected bit-identical, got n_diff={n_diff}, max_d={max_d}"

        print("\n=== 1B. PRODUCTION STREAM-K (SK=True, fused epilogue): pad_n=128 (896) vs pad_n=256 (1024) ===")
        _set_w13_cfg(e256, orig_256_w13)
        _set_w2_cfg(e256, orig_256_w2)
        _set_w13_cfg(e128, orig_128_w13)
        _set_w2_cfg(e128, orig_128_w2)
        for label, m, uniq in (
            ("M=1 (10 experts)", 1, 10),
            ("M=5 (25 experts)", 5, 25),
            ("M=8 (45 experts)", 8, 45),
            ("M=128 (prefill)", 128, 300),
        ):
            x = torch.randn(m, HIDDEN, dtype=torch.bfloat16, device=device) * 0.5
            tids, tws = _make_routing(m, uniq, 0, device)
            o256 = _run_experts(l256, e256, x, tids, tws)
            o128 = _run_experts(l128, e128, x, tids, tws)
            torch.cuda.synchronize()
            bit_eq = bool(torch.equal(o256, o128))
            diff = (o256.float() - o128.float()).abs()
            max_d = diff.max().item()
            omax = o256.float().abs().max().item()
            rel = max_d / max(omax, 1e-6)
            cos = torch.nn.functional.cosine_similarity(
                o256.float().reshape(-1), o128.float().reshape(-1), dim=0
            ).item()
            n_diff = int((o256 != o128).sum().item())
            print(
                f"  {label:<20}: bit_identical={bit_eq} n_diff={n_diff}/{o128.numel()} "
                f"max_abs={max_d:.3e} rel={rel:.3e} cos={cos:.7f} omax={omax:.3e}"
            )

        # 2. Cold-L2 benchmark: pad_n=256 vs pad_n=128 AND block_N=64 vs 128 at N=896
        print("\n=== 2. COLD-L2 BENCHMARK (rotating expert IDs across all 512 experts, FAST_PROCESS_INPUT=1) ===")
        workloads = [
            ("10 experts (M=1)", 1, 10, 32),
            ("25 experts (M=5)", 5, 25, 16),
        ]
        # Candidate w13 tuning configs at N=896 (block_M=8)
        base_128_cfg = dict(e128.w13_tuning_config[0][2])
        candidates: list[tuple[str, Any]] = [
            ("pad256_default (N=1024)", None),
            ("pad128_default (N=896)", "DEFAULT"),
            (
                "pad128 bN=128 bK=128 ctas=1 SK=T",
                {**base_128_cfg, "block_shape": (8, 128, 128), "warp_shape": (8, 64, 32), "num_ctas_per_sm": 1, "num_stages": 4, "use_stream_k": True},
            ),
            (
                "pad128 bN=128 bK=128 ctas=2 SK=T",
                {**base_128_cfg, "block_shape": (8, 128, 128), "warp_shape": (8, 64, 32), "num_ctas_per_sm": 2, "num_stages": 4, "use_stream_k": True},
            ),
            (
                "pad128 bN=128 bK=64  ctas=2 SK=T",
                {**base_128_cfg, "block_shape": (8, 128, 64), "warp_shape": (8, 64, 32), "num_ctas_per_sm": 2, "num_stages": 4, "use_stream_k": True},
            ),
            (
                "pad128 bN=128 bK=64  ctas=3 SK=T",
                {**base_128_cfg, "block_shape": (8, 128, 64), "warp_shape": (8, 64, 32), "num_ctas_per_sm": 3, "num_stages": 4, "use_stream_k": True},
            ),
            (
                "pad128 bN=128 bK=64  ctas=3 SK=F",
                {**base_128_cfg, "block_shape": (8, 128, 64), "warp_shape": (8, 64, 32), "num_ctas_per_sm": 3, "num_stages": 4, "use_stream_k": False},
            ),
            (
                "pad128 bN=64  bK=128 ctas=1 SK=T",
                {**base_128_cfg, "block_shape": (8, 64, 128), "warp_shape": (8, 32, 32), "num_ctas_per_sm": 1, "num_stages": 5, "use_stream_k": True},
            ),
            (
                "pad128 bN=64  bK=128 ctas=2 SK=T",
                {**base_128_cfg, "block_shape": (8, 64, 128), "warp_shape": (8, 64, 32), "num_ctas_per_sm": 2, "num_stages": 4, "use_stream_k": True},
            ),
            (
                "pad128 bN=64  bK=128 ctas=3 SK=T",
                {**base_128_cfg, "block_shape": (8, 64, 128), "warp_shape": (8, 64, 32), "num_ctas_per_sm": 3, "num_stages": 4, "use_stream_k": True},
            ),
            (
                "pad128 bN=64  bK=128 ctas=3 SK=F",
                {**base_128_cfg, "block_shape": (8, 64, 128), "warp_shape": (8, 64, 32), "num_ctas_per_sm": 3, "num_stages": 4, "use_stream_k": False},
            ),
            (
                "pad128 bN=64  bK=64  ctas=3 SK=T",
                {**base_128_cfg, "block_shape": (8, 64, 64), "warp_shape": (8, 64, 32), "num_ctas_per_sm": 3, "num_stages": 4, "use_stream_k": True},
            ),
            (
                "pad128 bN=64  bK=64  ctas=4 SK=T",
                {**base_128_cfg, "block_shape": (8, 64, 64), "warp_shape": (8, 64, 32), "num_ctas_per_sm": 4, "num_stages": 4, "use_stream_k": True},
            ),
        ]

        for wl_name, m, uniq, n_rot in workloads:
            x = torch.randn(m, HIDDEN, dtype=torch.bfloat16, device=device) * 0.5
            routes = [_make_routing(m, uniq, r * uniq, device) for r in range(n_rot)]
            vm = e128.estimate_local_valid_shape_m(routes[0][0])
            print(f"\n--- Workload: {wl_name} (n_rot={n_rot}, valid_m={vm}) ---")
            print(f"{'Config':<35} | {'w13 only':>10} | {'Full MoE':>10} | {'Exact vs pad256'}")
            print("-" * 80)
            ref_out = _run_experts(l256, e256, x, routes[0][0], routes[0][1])
            torch.cuda.synchronize()

            for cname, override in candidates:
                try:
                    if override is None:
                        t_w13 = _bench_moe_cold(l256, e256, x, routes, only_w13=True)
                        t_full = _bench_moe_cold(l256, e256, x, routes, only_w13=False)
                        ex = "REF"
                    else:
                        if override == "DEFAULT":
                            patched = orig_128_w13
                        else:
                            patched = [(lo, hi, override) for lo, hi, _ in orig_128_w13]
                        _set_w13_cfg(e128, patched)
                        out_c = _run_experts(l128, e128, x, routes[0][0], routes[0][1])
                        torch.cuda.synchronize()
                        beq = bool(torch.equal(out_c, ref_out))
                        md = (out_c.float() - ref_out.float()).abs().max().item()
                        ex = "BIT-EQ" if beq else f"max_d={md:.2e}"
                        t_w13 = _bench_moe_cold(l128, e128, x, routes, only_w13=True)
                        t_full = _bench_moe_cold(l128, e128, x, routes, only_w13=False)
                    print(f"{cname:<35} | {t_w13:>8.1f}us | {t_full:>8.1f}us | {ex}")
                except Exception as exc:
                    print(f"{cname:<35} | FAILED: {exc}")
            _set_w13_cfg(e128, orig_128_w13)


if __name__ == "__main__":
    main()
