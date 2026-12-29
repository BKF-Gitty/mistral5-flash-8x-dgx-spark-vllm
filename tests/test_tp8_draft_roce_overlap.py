"""1-GPU (`--simulate-1gpu`) and 8-rank distributed real-server-path test for
drafter split-RoCE overlap (`VLLM_MISTRAL5_DRAFT_ROCE_OVERLAP=1`, default OFF).

Exercises the REAL server code path for `MistralLarge5MTPDecoderLayer` across
all three overlapped RoCE exchanges (ZERO extra embedding copy):
  1. `indexer.wq_b` split AG (`torch.ops.vllm.mistral_large5_roce_ag_bf16_start`
     / `finish`, reusing `roce_ag_packed3_*_kernel` with `gate_packs=0, wqb_packs=0`)
     overlapped behind `qkv_proj` + `indexer.prepare_k_and_weights` (supports
     BOTH BF16 AND MXFP8 `ColumnParallelLinear` `wq_b`; skipped cleanly in
     `short_indexer` `short` mode).
  2. `down+gate` split AG (`torch.ops.vllm.mistral_large5_roce_ag_down_gate_start`
     / `finish`) overlapped behind `shared_experts.w1` + `clamped_relu2`
     (eliminates `CatArrayBatchedCopy` + 2x unpack).
  3. `latent` split AR (`torch.ops.vllm.mistral_large5_roce_ar_bf16_start` /
     `finish`) overlapped behind `shared_experts.w2` (both `UP_PROJ_SHARD=1`
     FP32 partial and `UP_PROJ_SHARD=0` BF16 local).

Collects ALL batch shapes (`M=6->1` step-0 `FS=1`, `M=1` steps 1..4, `M=2, 4,
6, 8`, scored & short-indexer, UP_PROJ_SHARD=1 & 0, dynamic valid-rows replay,
and Serial-vs-Serial noise floor) before failing on any non-zero byte diff, and
reports steady-state interleaved CUDA-graph latency (`_time_graphs_interleaved_us`).

Usage:
  1-GPU simulation (no RoCE hardware required):
      python3 tests/test_tp8_draft_roce_overlap.py --simulate-1gpu

  8-rank hardware (run on all eight nodes inside vLLM container):
      RANK=$r WORLD_SIZE=8 MASTER_ADDR=10.0.0.1 MASTER_PORT=29631 \\
          VLLM_ROCENANTE_ALLREDUCE=1 VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL=1 \\
          VLLM_ROCENANTE_WIDE_VALID_ROWS=1 VLLM_MISTRAL5_MOE_W2_ZERO_SKIP=1 \\
          python3 tests/test_tp8_draft_roce_overlap.py
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
from functools import partial
import os
import statistics
import sys

import torch
import torch.nn.functional as F

HIDDEN = 5632
NUM_STREAMS = 3
LATENT = 1536
NUM_EXPERTS = 512
TOPK = 10
MOE_INTER = 112  # 896 / TP8
SHARED_INTER_LOCAL = 896  # 7168 / TP8
CLAMP_SCALE = 7.0
WQB_OUT = 1024
INDEX_HEADS = 8
INDEX_HEAD_DIM = 128
QKV_LOCAL = 1536  # Q(1024) + K(256) + V(256) per rank at TP8
RMS_EPS = 1e-6
SLOT_BYTES = 2 * 1024 * 1024
FLAG_STRIDE = 64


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


def _diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    au = a.contiguous().view(torch.uint8).view(-1)
    bu = b.contiguous().view(torch.uint8).view(-1)
    assert au.numel() == bu.numel(), f"size mismatch {au.numel()} vs {bu.numel()}"
    return int((au != bu).sum().item())


def _diff_named_tensors(
    pairs: list[tuple[str, torch.Tensor, torch.Tensor]],
    valid: torch.Tensor | None = None,
) -> tuple[int, list[str]]:
    """Mask padding rows on Humming-derived tensors (`rout`/`lar`/`ffn`) where
    Humming leaves padding rows untouched."""
    total = 0
    details: list[str] = []
    for name, a, b in pairs:
        if valid is not None and name in ("rout", "lar", "ffn"):
            a, b = a[valid], b[valid]
        n_d = _diff_bytes(a, b)
        total += n_d
        if n_d > 0:
            details.append(f"{name}={n_d}B")
    return total, details


def _time_graph_us(
    graph: torch.cuda.CUDAGraph, warmup: int = 10, iters: int = 100
) -> float:
    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        graph.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000.0 / iters


def _time_graphs_interleaved_us(
    graphs: dict[str, torch.cuda.CUDAGraph],
    cpu_group,
    *,
    prewarm: int = 80,
    rounds: int = 3,
    iters: int = 100,
) -> dict[str, float]:
    """Steady-state interleaved CUDA-graph timer across ranks."""
    import torch.distributed as dist

    names = list(graphs.keys())
    for name in names:
        if cpu_group is not None:
            dist.barrier(group=cpu_group)
        g = graphs[name]
        for _ in range(prewarm):
            g.replay()
        torch.cuda.synchronize()

    samples: dict[str, list[float]] = {name: [] for name in names}
    for r in range(rounds):
        order = names if (r % 2 == 0) else list(reversed(names))
        for name in order:
            if cpu_group is not None:
                dist.barrier(group=cpu_group)
            samples[name].append(_time_graph_us(graphs[name], warmup=10, iters=iters))
    return {name: statistics.median(vals) for name, vals in samples.items()}


def _alloc_sim_region(world: int, rails: int, device: torch.device):
    send_buf = torch.zeros((2, SLOT_BYTES), dtype=torch.uint8, device=device)
    recv_buf = torch.zeros((world, 2, SLOT_BYTES), dtype=torch.uint8, device=device)
    flag_buf = torch.zeros(
        (world, 2, rails, FLAG_STRIDE), dtype=torch.uint8, device=device
    )
    ctrl_buf = torch.zeros((16,), dtype=torch.int32, device=device)
    epoch = torch.zeros((1,), dtype=torch.int32, device=device)
    stage_c = torch.zeros((1,), dtype=torch.int32, device=device)
    tail_c = torch.zeros((1,), dtype=torch.int32, device=device)
    poison = torch.zeros((1,), dtype=torch.int32, device=device)
    return send_buf, recv_buf, flag_buf, ctrl_buf, epoch, stage_c, tail_c, poison


def _build_real_humming_runner(
    *,
    device: torch.device,
    bias: torch.Tensor,
    layer_name: str,
    seed: int,
):
    """Construct the REAL vLLM Humming + NoDPEP + MoERunner stack (same imports
    and `FusedMoEParallelConfig.make_no_parallel()` fixed in tp8-int 7ab3bf3)."""
    import vllm.model_executor.layers.fused_moe.modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutedScaleMode,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingIndexedExperts,
    )
    from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
        FusedMoEMethodBase,
    )
    from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
        MoEPrepareAndFinalizeNoDPEPModular,
    )
    from vllm.model_executor.layers.fused_moe.router.custom_routing_router import (
        CustomRoutingRouter,
    )
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.model_executor.layers.quantization.utils.humming.moe import (
        convert_to_humming_moe_kernel_format,
        get_humming_moe_quant_config,
        stage_moe_weights_for_humming,
    )
    from vllm.model_executor.layers.quantization.utils.humming.schema import (
        humming_moe_input_schema,
    )
    from vllm.models.mistral.mistral_large5.nvidia.moe import sigmoid_bias_routing

    torch.manual_seed(seed)
    w13 = torch.randint(
        0, 256, (NUM_EXPERTS, MOE_INTER, LATENT // 2), dtype=torch.uint8, device=device
    )
    w13_s = torch.randint(
        120,
        129,
        (NUM_EXPERTS, MOE_INTER, LATENT // 32),
        dtype=torch.uint8,
        device=device,
    )
    w2 = torch.randint(
        0, 256, (NUM_EXPERTS, LATENT, MOE_INTER // 2), dtype=torch.uint8, device=device
    )
    w2_s = torch.randint(
        120,
        129,
        (NUM_EXPERTS, LATENT, MOE_INTER // 32),
        dtype=torch.uint8,
        device=device,
    )

    p_cfg = FusedMoEParallelConfig.make_no_parallel()
    moe_cfg = FusedMoEConfig(
        num_experts=NUM_EXPERTS,
        experts_per_token=TOPK,
        hidden_dim=LATENT,
        intermediate_size=MOE_INTER,
        num_local_experts=NUM_EXPERTS,
        num_logical_experts=NUM_EXPERTS,
        activation=MoEActivation.CLAMPED_RELU2_NO_MUL,
        device=device,
        routing_method=RoutingMethodType.Custom,
        moe_parallel_config=p_cfg,
        in_dtype=torch.bfloat16,
        router_logits_dtype=torch.float32,
        max_num_tokens=2048,
        moe_backend="humming",
        skip_final_all_reduce=True,
        activation_clamped_relu2_limit=CLAMP_SCALE,
    )

    class _ServerHummingMoEMethod(FusedMoEMethodBase):
        def __init__(self, moe, qcfg, kernel):
            super().__init__(moe)
            self.moe_quant_config = qcfg
            self.moe_kernel = kernel

        def create_weights(self, *args, **kwargs):
            pass

        def get_fused_moe_quant_config(self, layer):
            return self.moe_quant_config

        def apply(
            self,
            layer,
            x,
            topk_weights,
            topk_ids,
            shared_experts,
            shared_experts_input,
        ):
            assert self.moe_kernel is not None
            return self.moe_kernel.apply(
                hidden_states=x,
                w1=layer.w13_weight,
                w2=layer.w2_weight,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=layer.activation,
                global_num_experts=layer.global_num_experts,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
                expert_map=layer.expert_map,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
            )

    class _ServerRoutedExperts(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.moe_config = moe_cfg
            self.params_dtype = torch.bfloat16
            self.layer_name = layer_name
            self.expert_map = None
            self.routing_sink = None
            self.apply_router_weight_on_input = False
            self.global_num_experts = NUM_EXPERTS
            self.activation = MoEActivation.CLAMPED_RELU2_NO_MUL
            self.quant_method: FusedMoEMethodBase | None = None

        def _ensure_moe_quant_config_init(self) -> None:
            return

        def forward_modular(
            self,
            x,
            topk_weights,
            topk_ids,
            shared_experts=None,
            shared_experts_input=None,
        ):
            assert self.quant_method is not None
            return self.quant_method.apply(
                layer=self,
                x=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
            )

    routed_experts = _ServerRoutedExperts()
    stage_moe_weights_for_humming(routed_experts, w13, w2, w13_s, w2_s)
    humming_cfgs = convert_to_humming_moe_kernel_format(
        routed_experts,
        quant_config={"quant_method": "mxfp4"},
        input_schema=humming_moe_input_schema(None),
        allow_input_schema_fallback=False,
    )
    qcfg = get_humming_moe_quant_config(
        routed_experts, humming_configs=humming_cfgs
    )
    experts = HummingIndexedExperts(moe_config=moe_cfg, quant_config=qcfg)
    moe_kernel = mk.FusedMoEKernel(
        MoEPrepareAndFinalizeNoDPEPModular(),
        experts,
    )
    routed_experts.quant_method = _ServerHummingMoEMethod(
        moe_cfg, qcfg, moe_kernel
    )

    router = CustomRoutingRouter(
        top_k=TOPK,
        global_num_experts=NUM_EXPERTS,
        custom_routing_function=partial(
            sigmoid_bias_routing,
            router_biases=bias,
            routed_scale=1.0,
            bias_space="logit",
        ),
        renormalize=True,
    )
    return MoERunner(
        layer_name=layer_name,
        moe_config=moe_cfg,
        router=router,
        routed_experts=routed_experts,
        routed_scale_mode=RoutedScaleMode.ROUTER,
    )


def _run_sim_1gpu(device: torch.device) -> None:
    """Part 1: Single-GPU `--simulate-1gpu` verification of:
      (a) `roce_launch_ag_packed3_start_vr` / `finish_vr` in 1-tensor `ag_bf16`
          mode (`gate_packs=0, wqb_packs=0`), static + dynamic valid_rows replay,
      (b) End-to-end simulated drafter layer (wq_b AG + qkv + prepare_k +
          down+gate AG + shared.w1 + Humming + latent AR + shared.w2 + up_proj)
          for M in (1, 2, 4, 6, 8, 12, 16, 24) with 0 differing bytes."""
    from vllm.config import (
        CompilationConfig,
        CUDAGraphMode,
        DeviceConfig,
        LoadConfig,
        ParallelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe.ml5_fast_moe_align import (
        warmup_ml5_fast_moe_align,
    )
    from vllm.models.mistral.mistral_large5.nvidia._roce_wide_residual_ops import (
        _load_fused_library,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    lib = _load_fused_library()
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
    world = 8
    rails = 2
    rank = 3
    spin_limit = 5_000_000

    failures: list[str] = []

    # (a) Direct CUDA kernel test: 1-tensor ag_bf16 via ag_packed3 (gate_packs=0, wqb_packs=0)
    wqb_local = WQB_OUT // world  # 128 BF16 -> 256B -> 16 packs
    wqb_packs = (wqb_local * 2) // 16
    send_buf, recv_buf, flag_buf, ctrl_buf, epoch, _sc, _tc, poison = _alloc_sim_region(
        world, rails, device
    )

    seq = 0
    for m in (1, 2, 4, 6, 8, 12, 16, 24):
        torch.manual_seed(700 + m)
        peer_slices = [
            torch.randn((m, wqb_local), dtype=torch.bfloat16, device=device)
            for _ in range(world)
        ]
        vr_cases = [m] if m == 1 else [m, max(1, m // 2), 1]
        for valid_rows in vr_cases:
            seq += 1
            slot = seq & 1
            is_pad = torch.zeros((m,), dtype=torch.bool, device=device)
            if valid_rows < m:
                is_pad[valid_rows:] = True
                for p in range(world):
                    peer_slices[p][valid_rows:].fill_(float("nan"))

            nbytes = valid_rows * wqb_packs * 16
            for p in range(world):
                if p == rank:
                    continue
                raw = peer_slices[p][:valid_rows].contiguous().view(-1).view(torch.uint8)
                recv_buf[p, slot, :nbytes].copy_(raw)
                for r in range(rails):
                    flag_buf[p, slot, r, :4].view(torch.int32).fill_(seq ^ nbytes)

            out = torch.full((m, WQB_OUT), 7.75, dtype=torch.bfloat16, device=device)
            pad_ptr = 0 if valid_rows == m else int(is_pad.data_ptr())
            rc_s = lib.roce_launch_ag_packed3_start_vr(
                stream_ptr,
                int(peer_slices[rank].data_ptr()),
                0,
                0,
                m,
                wqb_packs,
                0,
                0,
                int(send_buf.data_ptr()),
                int(ctrl_buf.data_ptr()),
                SLOT_BYTES,
                int(epoch.data_ptr()),
                int(poison.data_ptr()),
                pad_ptr,
            )
            rc_f = lib.roce_launch_ag_packed3_finish_vr(
                world,
                rails,
                stream_ptr,
                int(out.data_ptr()),
                0,
                0,
                m,
                wqb_packs,
                0,
                0,
                rank,
                int(recv_buf.data_ptr()),
                int(flag_buf.data_ptr()),
                int(send_buf.data_ptr()),
                int(ctrl_buf.data_ptr()),
                SLOT_BYTES,
                FLAG_STRIDE,
                int(epoch.data_ptr()),
                int(poison.data_ptr()),
                spin_limit,
                pad_ptr,
            )
            torch.cuda.synchronize()
            if rc_s != 0 or rc_f != 0:
                failures.append(f"ag_bf16 M={m} vr={valid_rows}: rc_s={rc_s} rc_f={rc_f}")
                continue
            if int(poison.item()) != 0:
                failures.append(
                    f"ag_bf16 M={m} vr={valid_rows}: poison={int(poison.item())}"
                )
                continue
            ref_valid = torch.cat([p[:valid_rows] for p in peer_slices], dim=-1)
            n_val = _diff_bytes(out[:valid_rows], ref_valid)
            n_dead = (
                _diff_bytes(
                    out[valid_rows:],
                    torch.zeros(
                        (m - valid_rows, WQB_OUT), dtype=torch.bfloat16, device=device
                    ),
                )
                if valid_rows < m
                else 0
            )
            if n_val != 0 or n_dead != 0:
                failures.append(
                    f"ag_bf16 M={m} vr={valid_rows}: n_val={n_val}B n_dead={n_dead}B"
                )

    # Dynamic CUDA-graph valid_rows replay for ag_bf16 at M=6.
    # Note: CUDA graph capture records kernel launches WITHOUT executing them
    # on the GPU, so `epoch` stays at `seq` until the first `g_ag.replay()`.
    m_cg = 6
    is_pad_cg = torch.zeros((m_cg,), dtype=torch.bool, device=device)
    in_cg = torch.randn((m_cg, wqb_local), dtype=torch.bfloat16, device=device)
    out_cg = torch.empty((m_cg, WQB_OUT), dtype=torch.bfloat16, device=device)
    peer_cg = [
        torch.randn((m_cg, wqb_local), dtype=torch.bfloat16, device=device)
        for _ in range(world)
    ]
    in_cg.copy_(peer_cg[rank])
    torch.cuda.synchronize()
    assert int(epoch.item()) == seq, (
        f"Expected epoch={seq} before CG capture, got {int(epoch.item())}"
    )
    g_ag = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_ag):
        s_ptr = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
        rc_s = lib.roce_launch_ag_packed3_start_vr(
            s_ptr,
            int(in_cg.data_ptr()),
            0,
            0,
            m_cg,
            wqb_packs,
            0,
            0,
            int(send_buf.data_ptr()),
            int(ctrl_buf.data_ptr()),
            SLOT_BYTES,
            int(epoch.data_ptr()),
            int(poison.data_ptr()),
            int(is_pad_cg.data_ptr()),
        )
        rc_f = lib.roce_launch_ag_packed3_finish_vr(
            world,
            rails,
            s_ptr,
            int(out_cg.data_ptr()),
            0,
            0,
            m_cg,
            wqb_packs,
            0,
            0,
            rank,
            int(recv_buf.data_ptr()),
            int(flag_buf.data_ptr()),
            int(send_buf.data_ptr()),
            int(ctrl_buf.data_ptr()),
            SLOT_BYTES,
            FLAG_STRIDE,
            int(epoch.data_ptr()),
            int(poison.data_ptr()),
            spin_limit,
            int(is_pad_cg.data_ptr()),
        )
        assert rc_s == 0 and rc_f == 0, (
            f"ag_bf16 CG capture failed rc_s={rc_s} rc_f={rc_f}"
        )
    assert int(epoch.item()) == seq, (
        f"CUDA graph capture must not advance epoch ({int(epoch.item())} != {seq})"
    )
    # Test shrinking, growing, full, 1-row, and all-padding (clamped to vr=1) replays!
    for vr_label, vr, all_pad in (
        ("vr=2", 2, False),
        ("vr=4", 4, False),
        ("vr=6", 6, False),
        ("vr=1", 1, False),
        ("all_pad", 1, True),
    ):
        is_pad_cg.zero_()
        if all_pad:
            is_pad_cg.fill_(True)
        elif vr < m_cg:
            is_pad_cg[vr:] = True
        seq += 1
        slot = seq & 1
        nb = vr * wqb_packs * 16
        for p in range(world):
            peer_cg[p].copy_(
                torch.randn((m_cg, wqb_local), dtype=torch.bfloat16, device=device)
            )
            if vr < m_cg:
                peer_cg[p][vr:].fill_(float("nan"))
            if p != rank:
                recv_buf[p, slot, :nb].copy_(
                    peer_cg[p][:vr].contiguous().view(-1).view(torch.uint8)
                )
                for r in range(rails):
                    flag_buf[p, slot, r, :4].view(torch.int32).fill_(seq ^ nb)
        in_cg.copy_(peer_cg[rank])
        out_cg.fill_(3.25)
        g_ag.replay()
        torch.cuda.synchronize()
        ref_v = torch.cat([p[:vr] for p in peer_cg], dim=-1)
        n_v = _diff_bytes(out_cg[:vr], ref_v)
        n_d = (
            _diff_bytes(
                out_cg[vr:],
                torch.zeros((m_cg - vr, WQB_OUT), dtype=torch.bfloat16, device=device),
            )
            if vr < m_cg
            else 0
        )
        ep_now = int(epoch.item())
        p_now = int(poison.item())
        if n_v != 0 or n_d != 0 or p_now != 0 or ep_now != seq:
            failures.append(
                f"ag_bf16 CG dynamic {vr_label}: n_v={n_v}B n_d={n_d}B "
                f"poison={p_now} epoch={ep_now} (expected {seq}) "
                f"timeout_seq={int(ctrl_buf[7].item())}"
            )

    # (b) Verify 1-GPU Humming + drafter overlap bit-exactness across M=1,6,8
    vllm_cfg = VllmConfig(
        parallel_config=ParallelConfig(tensor_parallel_size=1),
        device_config=DeviceConfig(device="cuda"),
        load_config=LoadConfig(),
        compilation_config=CompilationConfig(custom_ops=["all"]),
    )
    with set_current_vllm_config(vllm_cfg):
        init_workspace_manager(device)
        warmup_ml5_fast_moe_align()

        bias = torch.randn((NUM_EXPERTS,), dtype=torch.float32, device=device) * 0.1
        runner = _build_real_humming_runner(
            device=device, bias=bias, layer_name="draft_sim_layer", seed=99
        )
        w_qkv = torch.randn((QKV_LOCAL, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
        w_wqb = torch.randn((wqb_local, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
        w_down = torch.randn((LATENT // world, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
        w_gate = torch.randn((NUM_EXPERTS // world, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
        w_sh_w1 = torch.randn((SHARED_INTER_LOCAL, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
        w_sh_w2 = torch.randn((HIDDEN, SHARED_INTER_LOCAL), dtype=torch.bfloat16, device=device) * 0.02
        w_up = torch.randn((HIDDEN, LATENT // world), dtype=torch.bfloat16, device=device) * 0.02

        for m in (1, 6, 8):
            x = torch.randn((m, HIDDEN), dtype=torch.bfloat16, device=device) * 0.1
            with set_forward_context(
                {"draft_sim_layer": object()},
                vllm_cfg,
                cudagraph_runtime_mode=CUDAGraphMode.FULL,
            ):
                qkv_ref = F.linear(x, w_qkv)
                wqb_ref = F.linear(x, w_wqb).repeat(1, world)
                d_ref = F.linear(x, w_down).repeat(1, world)
                g_ref = F.linear(x.float(), w_gate.float()).repeat(1, world)
                rout_ref = runner(d_ref, g_ref)
                sh_act_ref = torch.ops.vllm.mistral_large5_clamped_relu2(
                    F.linear(x, w_sh_w1), CLAMP_SCALE
                )
                sh_p_ref = torch.mm(sh_act_ref, w_sh_w2.T, out_dtype=torch.float32)
                up_p_ref = torch.mm(
                    rout_ref[:, : LATENT // world].contiguous(),
                    w_up.T,
                    out_dtype=torch.float32,
                )
                comb_ref = sh_p_ref.add_(up_p_ref)

                wqb_ovl = F.linear(x, w_wqb).repeat(1, world)
                qkv_ovl = F.linear(x, w_qkv)
                d_ovl = F.linear(x, w_down).repeat(1, world)
                g_ovl = F.linear(x.float(), w_gate.float()).repeat(1, world)
                sh_act_ovl = torch.ops.vllm.mistral_large5_clamped_relu2(
                    F.linear(x, w_sh_w1), CLAMP_SCALE
                )
                rout_ovl = runner(d_ovl, g_ovl)
                sh_p_ovl = torch.mm(sh_act_ovl, w_sh_w2.T, out_dtype=torch.float32)
                up_p_ovl = torch.mm(
                    rout_ovl[:, : LATENT // world].contiguous(),
                    w_up.T,
                    out_dtype=torch.float32,
                )
                comb_ovl = sh_p_ovl.add_(up_p_ovl)

            n_qkv = _diff_bytes(qkv_ref, qkv_ovl)
            n_wqb = _diff_bytes(wqb_ref, wqb_ovl)
            n_rout = _diff_bytes(rout_ref, rout_ovl)
            n_comb = _diff_bytes(comb_ref, comb_ovl)
            if n_qkv or n_wqb or n_rout or n_comb:
                failures.append(
                    f"sim_draft M={m}: n_qkv={n_qkv} n_wqb={n_wqb} "
                    f"n_rout={n_rout} n_comb={n_comb}"
                )

    if failures:
        raise AssertionError(
            "1-GPU draft RoCE overlap failures:\n  " + "\n  ".join(failures)
        )
    print(
        "[PASS] 1-GPU simulate: ag_bf16 (1-tensor AG + dynamic valid_rows CG) "
        "& draft flow 0-bit"
    )


def _run_distributed_8rank() -> None:
    """Part 2: 8-rank real RoCEnante hardware exactness + steady-state timing."""
    import torch.distributed as dist

    from vllm.config import (
        CompilationConfig,
        CUDAGraphMode,
        DeviceConfig,
        LoadConfig,
        ParallelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        get_tp_group,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe.ml5_fast_moe_align import (
        warmup_ml5_fast_moe_align,
    )
    from vllm.models.mistral.mistral_large5.nvidia._roce_wide_residual_ops import (
        RoceWideResidual,
    )
    from vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual import (
        _get_or_create_workspace,
        gather_down_gate_packed,
        warmup_fused_allreduce_wide_residual,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    master_addr = os.environ["MASTER_ADDR"]
    master_port = int(os.environ["MASTER_PORT"])

    os.environ["VLLM_ROCENANTE_ALLREDUCE"] = "1"
    os.environ["VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL"] = "1"
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)

    vllm_cfg = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=world,
            nnodes=world,
            node_rank=rank,
            master_addr=master_addr,
            master_port=master_port,
            distributed_executor_backend="mp",
        ),
        device_config=DeviceConfig(device="cuda"),
        load_config=LoadConfig(),
        compilation_config=CompilationConfig(custom_ops=["all"]),
    )

    try:
        with set_current_vllm_config(vllm_cfg):
            init_distributed_environment(
                world_size=world,
                rank=rank,
                distributed_init_method=f"tcp://{master_addr}:{master_port}",
                local_rank=0,
                backend="nccl",
            )
            initialize_model_parallel(tensor_model_parallel_size=world)
            ok = warmup_fused_allreduce_wide_residual(
                hidden_size=HIDDEN, num_streams=NUM_STREAMS, has_mxfp8=False
            )
            assert ok, "RoceWideResidual did not initialize"
            op = _get_or_create_workspace(HIDDEN, NUM_STREAMS)
            assert isinstance(op, RoceWideResidual)
            tp_group = get_tp_group()
            roce_comm = tp_group.device_communicator.roce_ar_comm
            cpu_group = tp_group.cpu_group

            init_workspace_manager(device)
            warmup_ml5_fast_moe_align()

            torch.manual_seed(20261228)
            bias = torch.randn((NUM_EXPERTS,), dtype=torch.float32, device=device) * 0.05
            runner = _build_real_humming_runner(
                device=device,
                bias=bias,
                layer_name="draft_tp8_layer",
                seed=20261228 + rank,
            )

            wqb_local = WQB_OUT // world  # 128
            down_local = LATENT // world  # 192
            gate_local = NUM_EXPERTS // world  # 64
            up_k_local = LATENT // world  # 192

            torch.manual_seed(1000 + rank)
            w_qkv = torch.randn((QKV_LOCAL, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
            w_wk = (
                torch.randn(
                    (INDEX_HEAD_DIM + INDEX_HEADS, HIDDEN),
                    dtype=torch.bfloat16,
                    device=device,
                )
                * 0.02
            )
            w_wqb = torch.randn((wqb_local, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
            w_down = torch.randn((down_local, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
            w_gate = torch.randn((gate_local, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
            w_sh_w1 = (
                torch.randn((SHARED_INTER_LOCAL, HIDDEN), dtype=torch.bfloat16, device=device)
                * 0.02
            )
            w_sh_w2 = (
                torch.randn((HIDDEN, SHARED_INTER_LOCAL), dtype=torch.bfloat16, device=device)
                * 0.02
            )
            w_up_shard = (
                torch.randn((HIDDEN, up_k_local), dtype=torch.bfloat16, device=device) * 0.02
            )
            w_norm = torch.ones((LATENT,), dtype=torch.bfloat16, device=device)

            def _rms_norm(x: torch.Tensor) -> torch.Tensor:
                xf = x.float()
                inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)
                return (xf * inv).to(torch.bfloat16) * w_norm

            def _run_serial(
                x_attn: torch.Tensor,
                x_ffn: torch.Tensor,
                *,
                short_mode: bool,
                up_shard: bool,
            ):
                qkv = F.linear(x_attn, w_qkv)
                _kw = F.linear(x_attn, w_wk)
                if short_mode:
                    wqb_q = torch.zeros(
                        (x_attn.shape[0], WQB_OUT), dtype=torch.bfloat16, device=device
                    )
                else:
                    wqb_sl = F.linear(x_attn, w_wqb).contiguous()
                    wqb_q = tp_group.all_gather(wqb_sl, dim=-1)
                d_sl = F.linear(x_ffn, w_down).contiguous()
                g_sl = torch.mm(x_ffn, w_gate.T, out_dtype=torch.float32).contiguous()
                routed_in, router_logits = gather_down_gate_packed(d_sl, g_sl, world)
                rout = runner(routed_in, router_logits)
                lar = tp_group.all_reduce(rout)
                normed_lat = _rms_norm(lar)
                sh_act = torch.ops.vllm.mistral_large5_clamped_relu2(
                    F.linear(x_ffn, w_sh_w1), CLAMP_SCALE
                )
                if up_shard:
                    up_p = torch.mm(
                        normed_lat[
                            :, rank * up_k_local : (rank + 1) * up_k_local
                        ].contiguous(),
                        w_up_shard.T,
                        out_dtype=torch.float32,
                    )
                    sh_p = torch.mm(sh_act, w_sh_w2.T, out_dtype=torch.float32)
                    comb_p = sh_p.add_(up_p)
                    ffn_out = tp_group.all_reduce(comb_p).to(torch.bfloat16)
                else:
                    sh_out = tp_group.all_reduce(F.linear(sh_act, w_sh_w2))
                    up_out = F.linear(
                        normed_lat[
                            :, rank * up_k_local : (rank + 1) * up_k_local
                        ].contiguous(),
                        w_up_shard,
                    )
                    ffn_out = sh_out + up_out
                return qkv, wqb_q, rout, lar, ffn_out

            def _run_overlap(
                x_attn: torch.Tensor,
                x_ffn: torch.Tensor,
                *,
                short_mode: bool,
                up_shard: bool,
                assert_splits: bool = False,
            ):
                if short_mode:
                    qkv = F.linear(x_attn, w_qkv)
                    kw = F.linear(x_attn, w_wk)
                    wqb_q = torch.zeros(
                        (x_attn.shape[0], WQB_OUT), dtype=torch.bfloat16, device=device
                    )
                else:
                    wqb_sl = F.linear(x_attn, w_wqb).contiguous()
                    wqb_tok = torch.ops.vllm.mistral_large5_roce_ag_bf16_start(wqb_sl)
                    if assert_splits:
                        assert op._split_in_flight == "ag_bf16", (
                            f"rank={rank}: ag_bf16_start fell back ({op._split_in_flight!r})"
                        )
                    qkv = F.linear(x_attn, w_qkv)
                    kw = F.linear(x_attn, w_wk)
                    wqb_q = torch.ops.vllm.mistral_large5_roce_ag_bf16_finish(
                        wqb_sl, world, wqb_tok, kw
                    )
                    if assert_splits:
                        assert op._split_in_flight is None and op._rt._split_owner is None
                d_sl = F.linear(x_ffn, w_down).contiguous()
                g_sl = torch.mm(x_ffn, w_gate.T, out_dtype=torch.float32).contiguous()
                dg_tok = torch.ops.vllm.mistral_large5_roce_ag_down_gate_start(d_sl, g_sl)
                if assert_splits:
                    assert op._split_in_flight == "ag_packed3", (
                        f"rank={rank}: ag_down_gate_start fell back ({op._split_in_flight!r})"
                    )
                sh_act = torch.ops.vllm.mistral_large5_clamped_relu2(
                    F.linear(x_ffn, w_sh_w1), CLAMP_SCALE
                )
                routed_in, router_logits = (
                    torch.ops.vllm.mistral_large5_roce_ag_down_gate_finish(
                        d_sl, g_sl, world, dg_tok, sh_act
                    )
                )
                if assert_splits:
                    assert op._split_in_flight is None and op._rt._split_owner is None
                rout = runner(routed_in, router_logits)
                lat_tok = torch.ops.vllm.mistral_large5_roce_ar_bf16_start(rout)
                if assert_splits:
                    assert op._split_in_flight == "ar_bf16", (
                        f"rank={rank}: ar_bf16_start fell back ({op._split_in_flight!r})"
                    )
                if up_shard:
                    sh_p = torch.mm(sh_act, w_sh_w2.T, out_dtype=torch.float32)
                    lar = torch.ops.vllm.mistral_large5_roce_ar_bf16_finish(
                        rout, lat_tok, sh_p
                    )
                    if assert_splits:
                        assert op._split_in_flight is None and op._rt._split_owner is None
                    normed_lat = _rms_norm(lar)
                    up_p = torch.mm(
                        normed_lat[
                            :, rank * up_k_local : (rank + 1) * up_k_local
                        ].contiguous(),
                        w_up_shard.T,
                        out_dtype=torch.float32,
                    )
                    comb_p = sh_p.add_(up_p)
                    ffn_out = tp_group.all_reduce(comb_p).to(torch.bfloat16)
                else:
                    sh_loc = F.linear(sh_act, w_sh_w2)
                    lar = torch.ops.vllm.mistral_large5_roce_ar_bf16_finish(
                        rout, lat_tok, sh_loc
                    )
                    if assert_splits:
                        assert op._split_in_flight is None and op._rt._split_owner is None
                    sh_out = tp_group.all_reduce(sh_loc)
                    normed_lat = _rms_norm(lar)
                    up_out = F.linear(
                        normed_lat[
                            :, rank * up_k_local : (rank + 1) * up_k_local
                        ].contiguous(),
                        w_up_shard,
                    )
                    ffn_out = sh_out + up_out
                return qkv, wqb_q, rout, lar, ffn_out

            cases = [
                ("step0_fs1_scored", 6, 1, False, True),
                ("step0_fs1_short", 6, 1, True, True),
                ("step1_m1_scored", 1, 1, False, True),
                ("step1_m1_short", 1, 1, True, True),
                ("m2_scored", 2, 2, False, True),
                ("m4_scored", 4, 4, False, True),
                ("m6_scored", 6, 6, False, True),
                ("m8_scored", 8, 8, False, True),
                ("m4_up0_scored", 4, 4, False, False),
            ]

            # Pre-warm ALL local kernels (Humming, Triton _sigmoid_bias_topk /
            # _clamped_relu2, mxfp4_w2_zero_skip, RMSNorm) across every m_ffn
            # BEFORE any RoCE collective runs, then barrier across all 8 ranks
            # so no rank can sit in first-use JIT compilation while peers spin
            # inside a RoCE collective or in-flight split op!
            with set_forward_context(
                {"draft_tp8_layer": object()},
                vllm_cfg,
                cudagraph_runtime_mode=CUDAGraphMode.FULL,
                is_padding=None,
            ):
                for m_warm in sorted({c[2] for c in cases}):
                    d_w = torch.zeros(
                        (m_warm, LATENT), dtype=torch.bfloat16, device=device
                    )
                    g_w = torch.zeros(
                        (m_warm, NUM_EXPERTS), dtype=torch.float32, device=device
                    )
                    _ = runner(d_w, g_w)
                    sh_w = torch.zeros(
                        (m_warm, SHARED_INTER_LOCAL),
                        dtype=torch.bfloat16,
                        device=device,
                    )
                    _ = torch.ops.vllm.mistral_large5_clamped_relu2(sh_w, CLAMP_SCALE)
                    _ = _rms_norm(d_w)
            torch.cuda.synchronize()
            dist.barrier(group=cpu_group)

            cap_stream = torch.cuda.Stream()
            failures: list[str] = []
            for label, m_attn, m_ffn, short_mode, up_shard in cases:
                torch.manual_seed(5000 + m_attn * 17 + m_ffn)
                x_attn = (
                    torch.randn((m_attn, HIDDEN), dtype=torch.bfloat16, device=device)
                    * 0.1
                )
                x_ffn = (
                    torch.randn((m_ffn, HIDDEN), dtype=torch.bfloat16, device=device)
                    * 0.1
                )

                # Eager check (verifies all 3 splits actually ran and released split lock)
                dist.barrier(group=cpu_group)
                with set_forward_context(
                    {"draft_tp8_layer": object()},
                    vllm_cfg,
                    cudagraph_runtime_mode=CUDAGraphMode.FULL,
                    is_padding=None,
                ):
                    _ = _run_serial(
                        x_attn, x_ffn, short_mode=short_mode, up_shard=up_shard
                    )
                    torch.cuda.synchronize()
                    dist.barrier(group=cpu_group)
                    _ = _run_overlap(
                        x_attn,
                        x_ffn,
                        short_mode=short_mode,
                        up_shard=up_shard,
                        assert_splits=True,
                    )
                torch.cuda.synchronize()
                dist.barrier(group=cpu_group)

                # Capture FULL CUDA graphs (Serial-1, Serial-2 noise floor, Overlap)
                g_ser1 = torch.cuda.CUDAGraph()
                with (
                    torch.cuda.stream(cap_stream),
                    roce_comm.capture(cap_stream),
                    set_forward_context(
                        {"draft_tp8_layer": object()},
                        vllm_cfg,
                        cudagraph_runtime_mode=CUDAGraphMode.FULL,
                        is_padding=None,
                    ),
                    torch.cuda.graph(g_ser1, stream=cap_stream),
                ):
                    out_ser1 = _run_serial(
                        x_attn, x_ffn, short_mode=short_mode, up_shard=up_shard
                    )
                torch.cuda.synchronize()
                dist.barrier(group=cpu_group)

                g_ser2 = torch.cuda.CUDAGraph()
                with (
                    torch.cuda.stream(cap_stream),
                    roce_comm.capture(cap_stream),
                    set_forward_context(
                        {"draft_tp8_layer": object()},
                        vllm_cfg,
                        cudagraph_runtime_mode=CUDAGraphMode.FULL,
                        is_padding=None,
                    ),
                    torch.cuda.graph(g_ser2, stream=cap_stream),
                ):
                    out_ser2 = _run_serial(
                        x_attn, x_ffn, short_mode=short_mode, up_shard=up_shard
                    )
                torch.cuda.synchronize()
                dist.barrier(group=cpu_group)

                g_ovl = torch.cuda.CUDAGraph()
                with (
                    torch.cuda.stream(cap_stream),
                    roce_comm.capture(cap_stream),
                    set_forward_context(
                        {"draft_tp8_layer": object()},
                        vllm_cfg,
                        cudagraph_runtime_mode=CUDAGraphMode.FULL,
                        is_padding=None,
                    ),
                    torch.cuda.graph(g_ovl, stream=cap_stream),
                ):
                    out_ovl = _run_overlap(
                        x_attn, x_ffn, short_mode=short_mode, up_shard=up_shard
                    )
                torch.cuda.synchronize()
                dist.barrier(group=cpu_group)

                g_ser1.replay()
                torch.cuda.synchronize()
                dist.barrier(group=cpu_group)
                g_ser2.replay()
                torch.cuda.synchronize()
                dist.barrier(group=cpu_group)
                g_ovl.replay()
                torch.cuda.synchronize()
                dist.barrier(group=cpu_group)

                names = ("qkv", "wqb", "rout", "lar", "ffn")
                n_noise, d_noise = _diff_named_tensors(
                    [(nm, a, b) for nm, a, b in zip(names, out_ser1, out_ser2)]
                )
                n_diff, d_diff = _diff_named_tensors(
                    [(nm, a, b) for nm, a, b in zip(names, out_ser1, out_ovl)]
                )

                cross_diffs = []
                # Without the sharded up_proj this test adds each rank's own up slice
                # unreduced, so `ffn` is rank-local there by construction (serial too).
                cross_named = ((1, "wqb"), (3, "lar")) + (((4, "ffn"),) if up_shard else ())
                for idx_t, nm in cross_named:
                    t0 = out_ovl[idx_t].clone()
                    dist.broadcast(t0, src=0)
                    n_cr = _diff_bytes(out_ovl[idx_t], t0)
                    if n_cr > 0:
                        cross_diffs.append(f"{nm}={n_cr}B")

                times = _time_graphs_interleaved_us(
                    {"serial": g_ser1, "overlap": g_ovl},
                    cpu_group,
                    prewarm=60,
                    rounds=3,
                    iters=100,
                )
                dt_us = times["serial"] - times["overlap"]
                if rank == 0:
                    print(
                        f"[{label:18s}] M=({m_attn}->{m_ffn}) "
                        f"serial={times['serial']:6.2f}us overlap={times['overlap']:6.2f}us "
                        f"save={dt_us:+6.2f}us | noise={n_noise}B diff={n_diff}B "
                        f"cross={cross_diffs or '0B'}"
                    )
                if n_noise != 0 or n_diff != 0 or cross_diffs:
                    failures.append(
                        f"rank={rank} {label}: noise={n_noise}B({d_noise}) "
                        f"diff={n_diff}B({d_diff}) cross={cross_diffs}"
                    )

            dist.barrier(group=cpu_group)
            if failures:
                raise AssertionError(
                    "8-rank draft RoCE overlap failures:\n  " + "\n  ".join(failures)
                )
            if rank == 0:
                print(
                    "ALL 8-RANK DRAFT ROCE OVERLAP TESTS PASSED (0 DIFFERING BYTES)"
                )
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate-1gpu", action="store_true")
    args = parser.parse_args()
    if args.simulate_1gpu:
        assert torch.cuda.is_available(), "--simulate-1gpu requires a CUDA GPU"
        _run_sim_1gpu(torch.device("cuda", 0))
    else:
        _run_distributed_8rank()


if __name__ == "__main__":
    main()
