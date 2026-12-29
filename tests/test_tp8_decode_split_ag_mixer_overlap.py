#!/usr/bin/env python3
"""Single-GPU (`--simulate-1gpu`) & 8-Spark distributed exactness + latency test for
DECODE-only single-stream pre-mixer split AG + split mixer wide-residual overlap
(`VLLM_MISTRAL5_DECODE_SPLIT_AG_MIXER_OVERLAP=1`):
  - GDP+MoE: `down+gate` 2-tensor split AG overlapped with GDP (~190 us), then
    mixer wide-residual overlapped with Humming (~175 us).
  - DSA+MoE: `down+gate+wq_b` 3-tensor split AG overlapped with `qkv_proj` (~63 us),
    then mixer wide-residual overlapped with Humming (~175 us).
  - Keeps 1/8 sharded `down_proj`, `gate`, and `wq_b` with 0 differing bits.

Usage inside `nemochonk-vllm:ead53fb` with `/overlay` applied:
  1. Single-GPU (1 Spark, no cluster):
       python3 /workspace/tests/test_tp8_decode_split_ag_mixer_overlap.py --simulate-1gpu
  2. Full 8-Spark RoCEnante hardware exactness + CUDA-graphed overlap latency:
       RANK=<r> WORLD_SIZE=8 MASTER_ADDR=10.0.0.1 MASTER_PORT=29591 \\
         VLLM_ROCENANTE_ALLREDUCE=1 VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL=1 \\
         python3 /workspace/tests/test_tp8_decode_split_ag_mixer_overlap.py
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
from functools import partial
import os
from types import SimpleNamespace

import torch

from vllm.models.mistral.mistral_large5.nvidia._roce_wide_residual_ops import (
    RoceWideResidual,
    _load_fused_library,
)

HIDDEN = 5632
LATENT = 1536
MOE_INTER = 896  # TP8: 7168 / 8
NUM_EXPERTS = 512
TOPK = 10
CLAMP_SCALE = 7.0
WQB_OUT = 1024
NUM_STREAMS = 3
MAX_FORGET = 0.25
RMS_EPS = 1e-6
FLAG_STRIDE = 64
SLOT_BYTES = 2 * 1024 * 1024


def _cuda_last_error_text() -> str:
    """Return `cudaGetErrorString(cudaGetLastError())` for diagnostic asserts."""
    try:
        cudart = ctypes.CDLL("libcudart.so")
        cudart.cudaGetLastError.restype = ctypes.c_int
        cudart.cudaGetErrorString.argtypes = [ctypes.c_int]
        cudart.cudaGetErrorString.restype = ctypes.c_char_p
        err = int(cudart.cudaGetLastError())
        raw = cudart.cudaGetErrorString(err)
        msg = raw.decode("utf-8", errors="replace") if raw else "unknown"
        return f"cudaErr={err} ({msg})"
    except Exception as exc:
        return f"cudaErr=<unavailable: {exc}>"


def _assert_launch_ok(rc: int, op_name: str, **ctx: object) -> None:
    if rc != 0:
        cuda_txt = _cuda_last_error_text()
        ctx_str = ", ".join(f"{k}={v!r}" for k, v in ctx.items())
        raise AssertionError(
            f"{op_name} failed: rc={rc}, {cuda_txt}"
            + (f" [{ctx_str}]" if ctx_str else "")
        )


def _diff_named_tensors(
    named_pairs: list[tuple[str, torch.Tensor, torch.Tensor]],
) -> tuple[int, list[str]]:
    """Return `(total_diff_bytes, per_tensor_summaries)` for non-zero diffs."""
    total_bytes = 0
    details: list[str] = []
    for name, a_t, b_t in named_pairs:
        a_u8 = a_t.contiguous().view(torch.uint8)
        b_u8 = b_t.contiguous().view(torch.uint8)
        d_bytes = int((a_u8 != b_u8).sum().item())
        if d_bytes > 0:
            total_bytes += d_bytes
            a_f = a_t.float()
            b_f = b_t.float()
            # Element-wise bit diff (handles NaNs/signed zeros accurately)
            elem_bytes = a_t.element_size()
            d_elems = int(
                (a_u8.view(-1, elem_bytes) != b_u8.view(-1, elem_bytes))
                .any(dim=-1)
                .sum()
                .item()
            )
            max_abs = float((a_f - b_f).abs().max().item()) if a_f.numel() else 0.0
            details.append(
                f"{name}:{d_bytes}B({d_elems}el,max={max_abs:.3e})"
            )
    return total_bytes, details


def _forced_streamk_gt3_mblocks(valid_m: int) -> int | None:
    """Return a target unique-expert count `m_blocks` with `m_blocks % 12 == 3`
    (guaranteed to trigger Humming `w2` Stream-K `slice_count == 4 > 3` on 36
    tiles when `N=1536, K=896, blk=(8,128,64), grid=144`), or `None` if `valid_m`
    cannot reach >= 15 unique experts."""
    max_unique = min(valid_m * TOPK, NUM_EXPERTS)
    if max_unique < 15:
        return None
    # Largest integer `<= max_unique` congruent to 3 mod 12 (e.g. M=5->39, M=6->51,
    # M=8->75, M=12->111, M=18->171, M=24->231).
    cand = ((max_unique - 3) // 12) * 12 + 3
    return cand if cand >= 15 else None


def _fill_forced_mblocks_gate_slice(
    gate_s: torch.Tensor,
    *,
    rank: int,
    world: int,
    valid_m: int,
    target_m_blocks: int,
) -> None:
    """Populate `gate_s[m, NUM_EXPERTS // world]` on `rank` so all-gathered
    router logits select EXACTLY `target_m_blocks` unique experts across the
    first `valid_m` tokens (with <= 2 tokens per expert, so `m_blocks ==
    target_m_blocks`)."""
    local_e = NUM_EXPERTS // world
    lo = rank * local_e
    hi = lo + local_e
    gate_s.fill_(-10.0)
    next_new = 0
    for t in range(valid_m):
        chosen: list[int] = []
        while len(chosen) < TOPK and next_new < target_m_blocks:
            chosen.append(next_new)
            next_new += 1
        reuse = 0
        while len(chosen) < TOPK:
            if reuse not in chosen:
                chosen.append(reuse)
            reuse += 1
        for eid in chosen:
            if lo <= eid < hi:
                gate_s[t, eid - lo] = 10.0


def _build_real_a1_server_layer(
    *,
    device: torch.device,
    bias: torch.Tensor,
    w_gdp_out: torch.Tensor,
    layer_name: str,
    seed: int = 123,
):
    """Build the REAL server-path MoE + GDP + `_A1ScheduleOverlap` stack:
      - real `FusedMoEConfig` (`skip_final_all_reduce=True`)
      - real MXFP4 Humming weights + `HummingIndexedExperts`
      - real `FusedMoEKernel(MoEPrepareAndFinalizeNoDPEPModular(), experts)`
        with real `FusedMoEKernelModularImpl._allocate_buffers` & workspace mgr
      - real `CustomRoutingRouter` (`sigmoid_bias_routing`)
      - real `MoERunner(..., routed_scale_mode=RoutedScaleMode.ROUTER)`
      - real `MistralGDPAttention` subclass (`forward_after_wqkv_gate`)
      - real `_A1ScheduleOverlap` registered in `_A1_SCHEDULE_OVERLAP_REGISTRY`
        and invoked via `torch.ops.vllm.mistral_large5_a1_{gdp_ag,moe_wr}_overlap`.
    """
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
    from vllm.models.mistral.mistral_large5.nvidia.gdp import MistralGDPAttention
    from vllm.models.mistral.mistral_large5.nvidia.model import (
        _A1_SCHEDULE_OVERLAP_REGISTRY,
        _A1ScheduleOverlap,
    )
    from vllm.models.mistral.mistral_large5.nvidia.moe import (
        _get_shared_overlap_stream,
        sigmoid_bias_routing,
    )

    os.environ.setdefault("VLLM_ML5_MOE_FAST_PROCESS_INPUT", "1")
    os.environ.setdefault("VLLM_MISTRAL5_HUMMING_PAD_N_128", "1")
    os.environ.setdefault("VLLM_MOE_SKIP_PADDING", "1")

    g_cpu = torch.Generator(device="cpu").manual_seed(seed)
    w13 = torch.randint(
        0, 256, (NUM_EXPERTS, MOE_INTER, LATENT // 2), generator=g_cpu, dtype=torch.uint8
    ).to(device)
    w2 = torch.randint(
        0, 256, (NUM_EXPERTS, LATENT, MOE_INTER // 2), generator=g_cpu, dtype=torch.uint8
    ).to(device)
    w13_s = torch.randint(
        118, 123, (NUM_EXPERTS, MOE_INTER, LATENT // 32), generator=g_cpu, dtype=torch.uint8
    ).to(device)
    w2_s = torch.randint(
        118, 123, (NUM_EXPERTS, LATENT, MOE_INTER // 32), generator=g_cpu, dtype=torch.uint8
    ).to(device)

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
    runner = MoERunner(
        layer_name=layer_name,
        moe_config=moe_cfg,
        router=router,
        routed_experts=routed_experts,
        routed_scale_mode=RoutedScaleMode.ROUTER,
    )

    class _ServerGDPAttn(MistralGDPAttention):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.o_proj = SimpleNamespace(reduce_results=False)
            self._w_gdp_out = w_gdp_out

        def forward_after_wqkv_gate(
            self, qkv_gate, hidden_states, *, direct_core: bool = False
        ):
            del hidden_states, direct_core
            return torch.nn.functional.linear(qkv_gate, self._w_gdp_out)

    gdp_attn = _ServerGDPAttn()
    mlp_stub = SimpleNamespace(experts=runner)
    a1_key = f"{layer_name}.a1_server_test.{id(runner)}"
    ovl = _A1ScheduleOverlap(
        self_attn=gdp_attn,
        mlp=mlp_stub,
        side_stream=_get_shared_overlap_stream(),
        max_tokens=32,
        top_k=TOPK,
        key=a1_key,
        enable_gdp_overlap=True,
        enable_w2_overlap=True,
    )
    _A1_SCHEDULE_OVERLAP_REGISTRY[a1_key] = ovl

    # CRITICAL: prove `_resolve_humming_ctx()` accepts the real server objects
    # and does NOT silently fall back to the unsplit path!
    ctx = ovl._resolve_humming_ctx()
    assert ctx is not None, (
        "_A1ScheduleOverlap._resolve_humming_ctx() unexpectedly returned None "
        "on real Humming/MoERunner/FusedMoEKernel stack!"
    )
    return gdp_attn, runner, ovl, a1_key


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


def _time_graph_us(
    graph: torch.cuda.CUDAGraph, warmup: int = 20, iters: int = 200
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
    """Steady-state interleaved CUDA-graph timer across ranks.

    Pre-warms GPU/NIC clocks before timing and interleaves all graphs across
    multiple rounds (taking median per graph) so the first-timed graph never
    pays a post-barrier clock/NIC ramp penalty.
    """
    import statistics

    import torch.distributed as dist

    names = list(graphs.keys())
    # Steady-state warm-up across all graphs before any measurement.
    for name in names:
        dist.barrier(group=cpu_group)
        g = graphs[name]
        for _ in range(prewarm):
            g.replay()
        torch.cuda.synchronize()

    samples: dict[str, list[float]] = {name: [] for name in names}
    for r in range(rounds):
        order = names if (r % 2 == 0) else list(reversed(names))
        for name in order:
            dist.barrier(group=cpu_group)
            samples[name].append(_time_graph_us(graphs[name], warmup=10, iters=iters))
    return {name: statistics.median(vals) for name, vals in samples.items()}


def test_default_flag_off() -> None:
    from vllm.models.mistral.mistral_large5.nvidia.model import (
        is_decode_a1_dsa_w2_overlap_enabled,
        is_decode_a1_gdp_overlap_enabled,
        is_decode_a1_schedule_enabled,
        is_decode_a1_w2_overlap_enabled,
        is_decode_split_ag_mixer_overlap_enabled,
    )

    with _env({"VLLM_MISTRAL5_DECODE_SPLIT_AG_MIXER_OVERLAP": None}):
        assert not is_decode_split_ag_mixer_overlap_enabled()
    with _env({"VLLM_MISTRAL5_DECODE_SPLIT_AG_MIXER_OVERLAP": "0"}):
        assert not is_decode_split_ag_mixer_overlap_enabled()
    with _env({"VLLM_MISTRAL5_DECODE_SPLIT_AG_MIXER_OVERLAP": "1"}):
        assert is_decode_split_ag_mixer_overlap_enabled()

    with _env(
        {
            "VLLM_MISTRAL5_DECODE_A1_SCHEDULE": None,
            "VLLM_MISTRAL5_DECODE_A1_GDP_OVERLAP": None,
            "VLLM_MISTRAL5_DECODE_A1_W2_OVERLAP": None,
            "VLLM_MISTRAL5_DECODE_A1_DSA_W2_OVERLAP": None,
        }
    ):
        assert not is_decode_a1_schedule_enabled()
        assert not is_decode_a1_gdp_overlap_enabled()
        assert not is_decode_a1_w2_overlap_enabled()
        assert not is_decode_a1_dsa_w2_overlap_enabled()
    with _env(
        {
            "VLLM_MISTRAL5_DECODE_A1_SCHEDULE": "0",
            "VLLM_MISTRAL5_DECODE_A1_GDP_OVERLAP": "1",
            "VLLM_MISTRAL5_DECODE_A1_W2_OVERLAP": "1",
            "VLLM_MISTRAL5_DECODE_A1_DSA_W2_OVERLAP": "1",
        }
    ):
        assert not is_decode_a1_schedule_enabled()
        assert not is_decode_a1_gdp_overlap_enabled()
        assert not is_decode_a1_w2_overlap_enabled()
        assert not is_decode_a1_dsa_w2_overlap_enabled()
    with _env(
        {
            "VLLM_MISTRAL5_DECODE_A1_SCHEDULE": "1",
            "VLLM_MISTRAL5_DECODE_A1_GDP_OVERLAP": None,
            "VLLM_MISTRAL5_DECODE_A1_W2_OVERLAP": None,
            "VLLM_MISTRAL5_DECODE_A1_DSA_W2_OVERLAP": None,
        }
    ):
        assert is_decode_a1_schedule_enabled()
        assert is_decode_a1_gdp_overlap_enabled()
        assert is_decode_a1_w2_overlap_enabled()
        assert not is_decode_a1_dsa_w2_overlap_enabled()
    with _env(
        {
            "VLLM_MISTRAL5_DECODE_A1_SCHEDULE": "1",
            "VLLM_MISTRAL5_DECODE_A1_GDP_OVERLAP": None,
            "VLLM_MISTRAL5_DECODE_A1_W2_OVERLAP": None,
            "VLLM_MISTRAL5_DECODE_A1_DSA_W2_OVERLAP": "1",
        }
    ):
        assert is_decode_a1_dsa_w2_overlap_enabled()
    with _env(
        {
            "VLLM_MISTRAL5_DECODE_A1_SCHEDULE": "1",
            "VLLM_MISTRAL5_DECODE_A1_GDP_OVERLAP": "0",
            "VLLM_MISTRAL5_DECODE_A1_W2_OVERLAP": "1",
        }
    ):
        assert not is_decode_a1_gdp_overlap_enabled()
        assert is_decode_a1_w2_overlap_enabled()
    with _env(
        {
            "VLLM_MISTRAL5_DECODE_A1_SCHEDULE": "1",
            "VLLM_MISTRAL5_DECODE_A1_GDP_OVERLAP": "1",
            "VLLM_MISTRAL5_DECODE_A1_W2_OVERLAP": "0",
        }
    ):
        assert is_decode_a1_gdp_overlap_enabled()
        assert not is_decode_a1_w2_overlap_enabled()

    print(
        "[PASS] VLLM_MISTRAL5_DECODE_SPLIT_AG_MIXER_OVERLAP and "
        "VLLM_MISTRAL5_DECODE_A1_SCHEDULE (+ sub-flags) default OFF and toggle cleanly"
    )


def _alloc_sim_region(world: int, rails: int, device: torch.device):
    send_buf = torch.zeros((2, SLOT_BYTES), dtype=torch.uint8, device=device)
    recv_buf = torch.zeros((world, 2, SLOT_BYTES), dtype=torch.uint8, device=device)
    flag_buf = torch.zeros((world, 2, rails, FLAG_STRIDE), dtype=torch.uint8, device=device)
    ctrl_buf = torch.zeros((16,), dtype=torch.int32, device=device)
    epoch = torch.zeros((1,), dtype=torch.int32, device=device)
    poison = torch.zeros((1,), dtype=torch.int32, device=device)
    return send_buf, recv_buf, flag_buf, ctrl_buf, epoch, poison


def _pack_peer_payload(
    down_slice: torch.Tensor,
    gate_slice: torch.Tensor,
    wqb_slice: torch.Tensor | None,
) -> torch.Tensor:
    """Reference row-interleaved packed bytes matching `roce_ag_packed3_start_kernel`."""
    m = down_slice.shape[0]
    parts = [
        down_slice.contiguous().view(torch.uint8).view(m, -1),
        gate_slice.contiguous().view(torch.uint8).view(m, -1),
    ]
    if wqb_slice is not None:
        parts.append(wqb_slice.contiguous().view(torch.uint8).view(m, -1))
    return torch.cat(parts, dim=1).contiguous().view(-1)


def _populate_peers_ag3(
    recv_buf: torch.Tensor,
    flag_buf: torch.Tensor,
    downs: list[torch.Tensor],
    gates: list[torch.Tensor],
    wqbs: list[torch.Tensor] | None,
    rank: int,
    seq: int,
    rails: int,
) -> None:
    slot = seq & 1
    for p in range(len(downs)):
        if p == rank:
            continue
        payload = _pack_peer_payload(
            downs[p], gates[p], None if wqbs is None else wqbs[p]
        )
        recv_buf[p, slot, : payload.numel()].copy_(payload)
        for rail in range(rails):
            flag_buf[p, slot, rail, :4].view(torch.int32).fill_(seq ^ payload.numel())


def test_simulate_1gpu(device: torch.device) -> None:
    lib = _load_fused_library()
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
    spin_limit = 5_000_000

    dummy_a = torch.randn((6, HIDDEN), dtype=torch.bfloat16, device=device)
    dummy_b = torch.randn((HIDDEN, 1024), dtype=torch.bfloat16, device=device)
    torch.manual_seed(2027)

    # 1. Exhaustive 2-tensor and 3-tensor split AG exactness across world=2,4,8, rails=1,2, M=1..20
    for world in (2, 4, 8):
        for rails in (1, 2):
            rank = world - 1 if world > 2 else 0
            send_buf, recv_buf, flag_buf, ctrl_buf, epoch, poison = _alloc_sim_region(
                world, rails, device
            )
            seq = 0
            for use_wqb in (False, True):
                for m in (1, 5, 6, 8, 20):
                    seq += 1
                    slot = seq & 1
                    down_cols = LATENT // world
                    gate_cols = NUM_EXPERTS // world
                    wqb_cols = WQB_OUT // world

                    downs = [
                        torch.randn((m, down_cols), dtype=torch.bfloat16, device=device)
                        for _ in range(world)
                    ]
                    gates = [
                        torch.randn((m, gate_cols), dtype=torch.float32, device=device)
                        for _ in range(world)
                    ]
                    wqbs = (
                        [
                            torch.randn((m, wqb_cols), dtype=torch.bfloat16, device=device)
                            for _ in range(world)
                        ]
                        if use_wqb
                        else None
                    )
                    down_packs = (down_cols * 2) // 16
                    gate_packs = (gate_cols * 4) // 16
                    wqb_packs = (wqb_cols * 2) // 16 if use_wqb else 0
                    expected_bytes = m * (down_packs + gate_packs + wqb_packs) * 16

                    rc = lib.roce_launch_ag_packed3_start(
                        stream_ptr,
                        downs[rank].data_ptr(),
                        gates[rank].data_ptr(),
                        0 if wqbs is None else wqbs[rank].data_ptr(),
                        m,
                        down_packs,
                        gate_packs,
                        wqb_packs,
                        send_buf.data_ptr(),
                        ctrl_buf.data_ptr(),
                        SLOT_BYTES,
                        epoch.data_ptr(),
                        poison.data_ptr(),
                    )
                    assert rc == 0
                    torch.cuda.synchronize()
                    assert int(ctrl_buf[0].item()) == seq
                    assert int(ctrl_buf[1].item()) == expected_bytes
                    assert int(ctrl_buf[4 + slot].item()) == expected_bytes
                    assert int(epoch.item()) == seq - 1

                    # Simulate overlap GEMM + RDMA arrival from peers
                    _ = torch.mm(dummy_a, dummy_b)
                    _populate_peers_ag3(
                        recv_buf, flag_buf, downs, gates, wqbs, rank, seq, rails
                    )

                    down_out = torch.empty((m, LATENT), dtype=torch.bfloat16, device=device)
                    gate_out = torch.empty((m, NUM_EXPERTS), dtype=torch.float32, device=device)
                    wqb_out = (
                        torch.empty((m, WQB_OUT), dtype=torch.bfloat16, device=device)
                        if use_wqb
                        else None
                    )
                    rc = lib.roce_launch_ag_packed3_finish(
                        world,
                        rails,
                        stream_ptr,
                        down_out.data_ptr(),
                        gate_out.data_ptr(),
                        0 if wqb_out is None else wqb_out.data_ptr(),
                        m,
                        down_packs,
                        gate_packs,
                        wqb_packs,
                        rank,
                        recv_buf.data_ptr(),
                        flag_buf.data_ptr(),
                        send_buf.data_ptr(),
                        ctrl_buf.data_ptr(),
                        SLOT_BYTES,
                        FLAG_STRIDE,
                        epoch.data_ptr(),
                        poison.data_ptr(),
                        spin_limit,
                    )
                    assert rc == 0
                    torch.cuda.synchronize()
                    assert int(epoch.item()) == seq
                    assert int(poison.item()) == 0

                    ref_down = torch.cat(downs, dim=-1)
                    ref_gate = torch.cat(gates, dim=-1)
                    assert torch.equal(down_out.view(torch.int16), ref_down.view(torch.int16)), (
                        f"down_out mismatch world={world} rails={rails} use_wqb={use_wqb} M={m}"
                    )
                    assert torch.equal(gate_out.view(torch.int32), ref_gate.view(torch.int32)), (
                        f"gate_out mismatch world={world} rails={rails} use_wqb={use_wqb} M={m}"
                    )
                    if use_wqb:
                        assert wqb_out is not None and wqbs is not None
                        ref_wqb = torch.cat(wqbs, dim=-1)
                        assert torch.equal(wqb_out.view(torch.int16), ref_wqb.view(torch.int16)), (
                            f"wqb_out mismatch world={world} rails={rails} M={m}"
                        )

    print(
        "[PASS] 1-GPU sim: split ag_packed3 (2-tensor & 3-tensor) 0-bit-diff "
        "across world=2,4,8 rails=1,2 M=1,5,6,8,20"
    )

    # 2. CUDA graph capture + ping-pong replay for world=8, rails=2, M=6 (3-tensor)
    world, rails, rank, m = 8, 2, 3, 6
    send_buf, recv_buf, flag_buf, ctrl_buf, epoch, poison = _alloc_sim_region(
        world, rails, device
    )
    downs = [torch.randn((m, LATENT // world), dtype=torch.bfloat16, device=device) for _ in range(world)]
    gates = [torch.randn((m, NUM_EXPERTS // world), dtype=torch.float32, device=device) for _ in range(world)]
    wqbs = [torch.randn((m, WQB_OUT // world), dtype=torch.bfloat16, device=device) for _ in range(world)]
    down_packs = (LATENT // world * 2) // 16
    gate_packs = (NUM_EXPERTS // world * 4) // 16
    wqb_packs = (WQB_OUT // world * 2) // 16
    down_out = torch.empty((m, LATENT), dtype=torch.bfloat16, device=device)
    gate_out = torch.empty((m, NUM_EXPERTS), dtype=torch.float32, device=device)
    wqb_out = torch.empty((m, WQB_OUT), dtype=torch.bfloat16, device=device)

    # Pre-populate both ping-pong slots for replay seq=1 and seq=2
    _populate_peers_ag3(recv_buf, flag_buf, downs, gates, wqbs, rank, 1, rails)
    _populate_peers_ag3(recv_buf, flag_buf, downs, gates, wqbs, rank, 2, rails)

    cap_stream = torch.cuda.Stream(device=device)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(cap_stream):
        cap_ptr = ctypes.c_void_p(cap_stream.cuda_stream)
        with torch.cuda.graph(g, stream=cap_stream):
            for _ in range(2):
                rc1 = lib.roce_launch_ag_packed3_start(
                    cap_ptr,
                    downs[rank].data_ptr(),
                    gates[rank].data_ptr(),
                    wqbs[rank].data_ptr(),
                    m,
                    down_packs,
                    gate_packs,
                    wqb_packs,
                    send_buf.data_ptr(),
                    ctrl_buf.data_ptr(),
                    SLOT_BYTES,
                    epoch.data_ptr(),
                    poison.data_ptr(),
                )
                assert rc1 == 0
                _ = torch.mm(dummy_a, dummy_b)
                rc2 = lib.roce_launch_ag_packed3_finish(
                    world,
                    rails,
                    cap_ptr,
                    down_out.data_ptr(),
                    gate_out.data_ptr(),
                    wqb_out.data_ptr(),
                    m,
                    down_packs,
                    gate_packs,
                    wqb_packs,
                    rank,
                    recv_buf.data_ptr(),
                    flag_buf.data_ptr(),
                    send_buf.data_ptr(),
                    ctrl_buf.data_ptr(),
                    SLOT_BYTES,
                    FLAG_STRIDE,
                    epoch.data_ptr(),
                    poison.data_ptr(),
                    spin_limit,
                )
                assert rc2 == 0
    g.replay()
    torch.cuda.synchronize()
    assert int(epoch.item()) == 2
    assert int(poison.item()) == 0
    assert torch.equal(down_out.view(torch.int16), torch.cat(downs, dim=-1).view(torch.int16))
    assert torch.equal(gate_out.view(torch.int32), torch.cat(gates, dim=-1).view(torch.int32))
    assert torch.equal(wqb_out.view(torch.int16), torch.cat(wqbs, dim=-1).view(torch.int16))
    print("[PASS] 1-GPU sim: CUDA graph capture + 2-slot ping-pong replay 0-bit-diff")

    # 3. A1 Schedule diamond-DAG overlap (Part (a): ag_finish + topk + align on cur
    #    || GDP tail on side; Part (b): wr_finish on cur || w2 on side) with dynamic
    #    CUDA graph replays mutating inputs & padding masks -> 0 differing bits.
    from vllm.model_executor.layers.fused_moe.ml5_fast_moe_align import (
        ml5_fast_moe_align_block_size,
        warmup_ml5_fast_moe_align,
    )
    from vllm.models.mistral.mistral_large5.nvidia.moe import sigmoid_bias_topk

    warmup_ml5_fast_moe_align()
    world, rails, rank, m, top_k = 8, 2, 2, 6, 10
    send_buf, recv_buf, flag_buf, ctrl_buf, epoch, poison = _alloc_sim_region(
        world, rails, device
    )
    tail_c = torch.zeros((16,), dtype=torch.int32, device=device)
    stage_c = torch.zeros((16,), dtype=torch.int32, device=device)
    grid_x = 8
    flags = RoceWideResidual.encode_flags(
        has_extra_update=False,
        store_normed1=True,
        quantize1=False,
        read2=False,
        store_normed2=False,
        quantize2=False,
    )
    assert flags == 0x2 and RoceWideResidual.supports_flags_gather(flags), (
        f"Unexpected wide-residual finish flags=0x{flags:x}"
    )

    down_cols = LATENT // world
    gate_cols = NUM_EXPERTS // world
    down_packs = (down_cols * 2) // 16
    gate_packs = (gate_cols * 4) // 16
    wr_bytes = m * HIDDEN * 2

    # Static graph buffers mutated across dynamic replays
    downs_s = [
        torch.randn((m, down_cols), dtype=torch.bfloat16, device=device) * 0.2
        for _ in range(world)
    ]
    gates_s = [
        torch.randn((m, gate_cols), dtype=torch.float32, device=device) * 0.2
        for _ in range(world)
    ]
    peers_wr = [
        torch.randn((m, HIDDEN), dtype=torch.bfloat16, device=device) * 0.2
        for _ in range(world)
    ]
    x_qkv = torch.randn((m, HIDDEN), dtype=torch.bfloat16, device=device) * 0.2
    w_qkv_sim = torch.randn((1024, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
    w_gdp_tail = torch.randn((HIDDEN, 1024), dtype=torch.bfloat16, device=device) * 0.02
    w_w1_sim = torch.randn((896, LATENT), dtype=torch.bfloat16, device=device) * 0.02
    w_w2_sim = torch.randn((LATENT, 896), dtype=torch.bfloat16, device=device) * 0.02
    bias_s = torch.randn((NUM_EXPERTS,), dtype=torch.float32, device=device) * 0.1
    is_pad_s = torch.zeros((m,), dtype=torch.bool, device=device)
    streams_s = torch.randn((m, NUM_STREAMS * HIDDEN), dtype=torch.bfloat16, device=device) * 0.2
    w_l = torch.randn((NUM_STREAMS,), dtype=torch.float32, device=device)
    r_l = torch.randn((NUM_STREAMS,), dtype=torch.float32, device=device)
    rd_l = torch.randn((NUM_STREAMS,), dtype=torch.float32, device=device)
    g1 = torch.ones((HIDDEN,), dtype=torch.bfloat16, device=device)

    def _populate_wr_peers(seq_wr: int) -> None:
        slot = seq_wr & 1
        for p in range(world):
            if p == rank:
                continue
            raw = peers_wr[p].contiguous().view(torch.uint8).view(-1)
            recv_buf[p, slot, :wr_bytes].copy_(raw)
            for rail in range(rails):
                flag_buf[p, slot, rail, :4].view(torch.int32).fill_(seq_wr ^ wr_bytes)

    def _run_sim_serial(stream: torch.cuda.Stream):
        s_ptr = ctypes.c_void_p(stream.cuda_stream)
        rc = lib.roce_launch_ag_packed3_start(
            s_ptr,
            downs_s[rank].data_ptr(),
            gates_s[rank].data_ptr(),
            0,
            m,
            down_packs,
            gate_packs,
            0,
            send_buf.data_ptr(),
            ctrl_buf.data_ptr(),
            SLOT_BYTES,
            epoch.data_ptr(),
            poison.data_ptr(),
        )
        _assert_launch_ok(rc, "roce_launch_ag_packed3_start(serial)", m=m, slot_bytes=SLOT_BYTES)
        qkv = torch.nn.functional.linear(x_qkv, w_qkv_sim)
        mixer_out = torch.nn.functional.linear(qkv, w_gdp_tail)
        d_out = torch.empty((m, LATENT), dtype=torch.bfloat16, device=device)
        g_out = torch.empty((m, NUM_EXPERTS), dtype=torch.float32, device=device)
        rc = lib.roce_launch_ag_packed3_finish(
            world,
            rails,
            s_ptr,
            d_out.data_ptr(),
            g_out.data_ptr(),
            0,
            m,
            down_packs,
            gate_packs,
            0,
            rank,
            recv_buf.data_ptr(),
            flag_buf.data_ptr(),
            send_buf.data_ptr(),
            ctrl_buf.data_ptr(),
            SLOT_BYTES,
            FLAG_STRIDE,
            epoch.data_ptr(),
            poison.data_ptr(),
            spin_limit,
        )
        _assert_launch_ok(rc, "roce_launch_ag_packed3_finish(serial)", world=world, rails=rails, m=m)
        rc = lib.roce_launch_fused_wide_residual_start_vr(
            grid_x,
            s_ptr,
            peers_wr[rank].data_ptr(),
            m,
            send_buf.data_ptr(),
            ctrl_buf.data_ptr(),
            SLOT_BYTES,
            epoch.data_ptr(),
            stage_c.data_ptr(),
            poison.data_ptr(),
            0,
        )
        _assert_launch_ok(rc, "roce_launch_fused_wide_residual_start_vr(serial)", grid_x=grid_x, m=m)
        tk_w, tk_i = sigmoid_bias_topk(
            g_out, bias_s, top_k, 1.0, "logit", is_padding=is_pad_s
        )
        s_ids, e_ids, n_pad = ml5_fast_moe_align_block_size(tk_i, 16, NUM_EXPERTS)
        act = torch.nn.functional.linear(d_out, w_w1_sim)
        r_out = torch.nn.functional.linear(act, w_w2_sim)
        ns = torch.empty_like(streams_s)
        o1 = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=device)
        rc = lib.roce_launch_fused_wide_residual_finish_vr(
            world,
            rails,
            1,
            flags,
            grid_x,
            s_ptr,
            m,
            rank,
            recv_buf.data_ptr(),
            flag_buf.data_ptr(),
            send_buf.data_ptr(),
            ctrl_buf.data_ptr(),
            SLOT_BYTES,
            FLAG_STRIDE,
            epoch.data_ptr(),
            tail_c.data_ptr(),
            poison.data_ptr(),
            spin_limit,
            streams_s.data_ptr(),
            w_l.data_ptr(),
            r_l.data_ptr(),
            float(MAX_FORGET),
            rd_l.data_ptr(),
            g1.data_ptr(),
            float(RMS_EPS),
            ns.data_ptr(),
            o1.data_ptr(),
            0,
            0,
            0,
        )
        _assert_launch_ok(
            rc,
            "roce_launch_fused_wide_residual_finish_vr(serial)",
            world=world,
            rails=rails,
            flags=hex(flags),
            grid_x=grid_x,
            m=m,
            slot_bytes=SLOT_BYTES,
        )
        return mixer_out, d_out, g_out, tk_w, tk_i, n_pad, ns, o1, r_out

    # Capture A1 diamond-DAG CUDA graph: (a) cur: ag_finish+topk+align || side: gdp_tail;
    # (b) cur: wr_finish || side: w2.
    cap_stream = torch.cuda.Stream(device=device)
    side_stream = torch.cuda.Stream(device=device)
    ev_a_fork = torch.cuda.Event()
    ev_a_join = torch.cuda.Event()
    ev_b_fork = torch.cuda.Event()
    ev_b_join = torch.cuda.Event()

    # Warm up Triton topk & fast align eagerly before CUDA graph capture.
    _w_g = torch.zeros((m, NUM_EXPERTS), dtype=torch.float32, device=device)
    _, _w_ids = sigmoid_bias_topk(_w_g, bias_s, top_k, 1.0, "logit", is_padding=is_pad_s)
    _ = ml5_fast_moe_align_block_size(_w_ids, 16, NUM_EXPERTS)
    del _w_g, _w_ids

    # Pre-populate peer slots for capture/replay (seq=1 AG, seq=2 WR)
    _populate_peers_ag3(recv_buf, flag_buf, downs_s, gates_s, None, rank, 1, rails)
    _populate_wr_peers(2)
    torch.cuda.synchronize()
    g_a1 = torch.cuda.CUDAGraph()
    with torch.cuda.stream(cap_stream):
        s_ptr = ctypes.c_void_p(cap_stream.cuda_stream)
        with torch.cuda.graph(g_a1, stream=cap_stream):
            rc = lib.roce_launch_ag_packed3_start(
                s_ptr,
                downs_s[rank].data_ptr(),
                gates_s[rank].data_ptr(),
                0,
                m,
                down_packs,
                gate_packs,
                0,
                send_buf.data_ptr(),
                ctrl_buf.data_ptr(),
                SLOT_BYTES,
                epoch.data_ptr(),
                poison.data_ptr(),
            )
            _assert_launch_ok(rc, "roce_launch_ag_packed3_start(a1_graph)", m=m)
            qkv_a1 = torch.nn.functional.linear(x_qkv, w_qkv_sim)
            # Part (a): fork cur -> side; cur runs RoCE-first ag_finish+topk+align,
            # side runs GDP tail, join before wr_start.
            ev_a_fork.record(cap_stream)
            side_stream.wait_event(ev_a_fork)
            qkv_a1.record_stream(side_stream)

            d_out_a1 = torch.empty((m, LATENT), dtype=torch.bfloat16, device=device)
            g_out_a1 = torch.empty((m, NUM_EXPERTS), dtype=torch.float32, device=device)
            rc = lib.roce_launch_ag_packed3_finish(
                world,
                rails,
                s_ptr,
                d_out_a1.data_ptr(),
                g_out_a1.data_ptr(),
                0,
                m,
                down_packs,
                gate_packs,
                0,
                rank,
                recv_buf.data_ptr(),
                flag_buf.data_ptr(),
                send_buf.data_ptr(),
                ctrl_buf.data_ptr(),
                SLOT_BYTES,
                FLAG_STRIDE,
                epoch.data_ptr(),
                poison.data_ptr(),
                spin_limit,
            )
            _assert_launch_ok(rc, "roce_launch_ag_packed3_finish(a1_graph)", world=world, rails=rails, m=m)
            tk_w_a1, tk_i_a1 = sigmoid_bias_topk(
                g_out_a1, bias_s, top_k, 1.0, "logit", is_padding=is_pad_s
            )
            _s_a1, _e_a1, n_pad_a1 = ml5_fast_moe_align_block_size(
                tk_i_a1, 16, NUM_EXPERTS
            )
            with torch.cuda.stream(side_stream):
                mixer_a1 = torch.nn.functional.linear(qkv_a1, w_gdp_tail)
            ev_a_join.record(side_stream)
            cap_stream.wait_event(ev_a_join)
            mixer_a1.record_stream(cap_stream)

            # Part (b): wr_start + w1 on cur; fork cur -> side; cur runs RoCE-first
            # wr_finish, side runs w2, join before returning.
            rc = lib.roce_launch_fused_wide_residual_start_vr(
                grid_x,
                s_ptr,
                peers_wr[rank].data_ptr(),
                m,
                send_buf.data_ptr(),
                ctrl_buf.data_ptr(),
                SLOT_BYTES,
                epoch.data_ptr(),
                stage_c.data_ptr(),
                poison.data_ptr(),
                0,
            )
            _assert_launch_ok(rc, "roce_launch_fused_wide_residual_start_vr(a1_graph)", grid_x=grid_x, m=m)
            act_a1 = torch.nn.functional.linear(d_out_a1, w_w1_sim)
            ev_b_fork.record(cap_stream)
            side_stream.wait_event(ev_b_fork)
            act_a1.record_stream(side_stream)

            ns_a1 = torch.empty_like(streams_s)
            o1_a1 = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=device)
            rc = lib.roce_launch_fused_wide_residual_finish_vr(
                world,
                rails,
                1,
                flags,
                grid_x,
                s_ptr,
                m,
                rank,
                recv_buf.data_ptr(),
                flag_buf.data_ptr(),
                send_buf.data_ptr(),
                ctrl_buf.data_ptr(),
                SLOT_BYTES,
                FLAG_STRIDE,
                epoch.data_ptr(),
                tail_c.data_ptr(),
                poison.data_ptr(),
                spin_limit,
                streams_s.data_ptr(),
                w_l.data_ptr(),
                r_l.data_ptr(),
                float(MAX_FORGET),
                rd_l.data_ptr(),
                g1.data_ptr(),
                float(RMS_EPS),
                ns_a1.data_ptr(),
                o1_a1.data_ptr(),
                0,
                0,
                0,
            )
            _assert_launch_ok(
                rc,
                "roce_launch_fused_wide_residual_finish_vr(a1_graph)",
                world=world,
                rails=rails,
                flags=hex(flags),
                grid_x=grid_x,
                m=m,
                slot_bytes=SLOT_BYTES,
            )
            with torch.cuda.stream(side_stream):
                r_out_a1 = torch.nn.functional.linear(act_a1, w_w2_sim)
            ev_b_join.record(side_stream)
            cap_stream.wait_event(ev_b_join)
            r_out_a1.record_stream(cap_stream)

    # Dynamic replays with mutated inputs & varying padding masks (all valid,
    # 2 valid + 4 padding, 4 valid + 2 padding, all padding).
    pad_cases = [
        [False, False, False, False, False, False],
        [False, False, True, True, True, True],
        [False, False, False, False, True, True],
        [True, True, True, True, True, True],
    ]
    for step_idx, pad_mask in enumerate(pad_cases):
        torch.manual_seed(9000 + step_idx)
        for p in range(world):
            downs_s[p].normal_(0.0, 0.2)
            gates_s[p].normal_(0.0, 0.2)
            peers_wr[p].normal_(0.0, 0.2)
        x_qkv.normal_(0.0, 0.2)
        streams_s.normal_(0.0, 0.2)
        is_pad_s.copy_(torch.tensor(pad_mask, dtype=torch.bool, device=device))

        # Run A1 graph replay
        seq_ag = step_idx * 2 + 1
        seq_wr = step_idx * 2 + 2
        _populate_peers_ag3(
            recv_buf, flag_buf, downs_s, gates_s, None, rank, seq_ag, rails
        )
        _populate_wr_peers(seq_wr)
        g_a1.replay()
        torch.cuda.synchronize()
        assert int(epoch.item()) == seq_wr
        assert int(poison.item()) == 0
        got_tuple = (
            mixer_a1.clone(),
            d_out_a1.clone(),
            g_out_a1.clone(),
            tk_w_a1.clone(),
            tk_i_a1.clone(),
            n_pad_a1.clone(),
            ns_a1.clone(),
            o1_a1.clone(),
            r_out_a1.clone(),
        )

        # Reset sim epoch/flags and run serial reference with identical inputs
        epoch.zero_()
        flag_buf.zero_()
        ctrl_buf.zero_()
        _populate_peers_ag3(recv_buf, flag_buf, downs_s, gates_s, None, rank, 1, rails)
        _populate_wr_peers(2)
        with torch.cuda.stream(cap_stream):
            ref_tuple = _run_sim_serial(cap_stream)
        torch.cuda.synchronize()
        # Restore epoch to seq_wr for next graph replay
        epoch.fill_(seq_wr)

        names = (
            "mixer_out",
            "down_out",
            "gate_out",
            "topk_weights",
            "topk_ids",
            "num_tokens_post_pad",
            "new_streams",
            "out1",
            "routed_out",
        )
        for name, got_t, ref_t in zip(names, got_tuple, ref_tuple, strict=True):
            assert torch.equal(
                got_t.view(torch.uint8), ref_t.view(torch.uint8)
            ), f"1-GPU A1 replay step={step_idx} pad={pad_mask} {name} bit mismatch!"

    print(
        "[PASS] 1-GPU sim: A1 diamond-DAG overlap (Part (a) GDP + Part (b) w2) "
        "4 dynamic CUDA graph replays (incl. -1 padding rows) 0-bit-diff"
    )

    # 4. Real server-path `_A1ScheduleOverlap.run_gdp_ag_overlap` +
    #    `run_moe_wr_overlap` (exercising real `MoERunner`, real `FusedMoEKernel`,
    #    real `FusedMoEKernelModularImpl._allocate_buffers`, real
    #    `HummingIndexedExperts.run_w1_stage`/`run_w2_stage`, and real
    #    `CustomRoutingRouter`) on 1 GPU using the simulator RoCE finishes.
    from vllm.config import (
        CUDAGraphMode,
        CompilationConfig,
        DeviceConfig,
        LoadConfig,
        ParallelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.forward_context import set_forward_context
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(device)
    vllm_cfg_1g = VllmConfig.__new__(VllmConfig)
    vllm_cfg_1g.model_config = None
    vllm_cfg_1g.parallel_config = ParallelConfig(tensor_parallel_size=1)
    vllm_cfg_1g.device_config = DeviceConfig(device="cuda")
    vllm_cfg_1g.load_config = LoadConfig()
    vllm_cfg_1g.quant_config = None
    vllm_cfg_1g.cache_config = type("CC", (), {"block_size": 16})()
    vllm_cfg_1g.scheduler_config = type(
        "SC", (), {"max_num_batched_tokens": 2048, "max_num_seqs": 8}
    )()
    vllm_cfg_1g.compilation_config = CompilationConfig(custom_ops=["all"])

    with set_current_vllm_config(vllm_cfg_1g):
        gdp_attn_1g, runner_1g, ovl_1g, a1_key_1g = _build_real_a1_server_layer(
            device=device,
            bias=bias_s,
            w_gdp_out=w_gdp_tail,
            layer_name="model.layers.2.mlp.experts.sim1g",
        )

        # Warm up workspace manager & Humming cubins eagerly via real MoERunner
        with set_forward_context(
            {"test_gdp": object()},
            vllm_cfg_1g,
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
            is_padding=is_pad_s,
        ):
            _ = runner_1g(
                torch.zeros((m, LATENT), dtype=torch.bfloat16, device=device),
                torch.zeros((m, NUM_EXPERTS), dtype=torch.float32, device=device),
            )
        torch.cuda.synchronize()

        def _sim_ag_finish_op(down_sl, gate_sl, tp_sz, split_tok, dep):
            del down_sl, gate_sl, tp_sz, split_tok, dep
            cur_ptr = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
            d_o = torch.empty((m, LATENT), dtype=torch.bfloat16, device=device)
            g_o = torch.empty((m, NUM_EXPERTS), dtype=torch.float32, device=device)
            rc_f = lib.roce_launch_ag_packed3_finish(
                world,
                rails,
                cur_ptr,
                d_o.data_ptr(),
                g_o.data_ptr(),
                0,
                m,
                down_packs,
                gate_packs,
                0,
                rank,
                recv_buf.data_ptr(),
                flag_buf.data_ptr(),
                send_buf.data_ptr(),
                ctrl_buf.data_ptr(),
                SLOT_BYTES,
                FLAG_STRIDE,
                epoch.data_ptr(),
                poison.data_ptr(),
                spin_limit,
            )
            _assert_launch_ok(
                rc_f, "roce_launch_ag_packed3_finish(server_1gpu)", world=world, rails=rails, m=m
            )
            return d_o, g_o

        def _sim_wr_finish_op(
            st, upd, wl_, rl_, mf_, rdl_, nw_, eps_, sn_, q_, tok_, dep_
        ):
            del upd, tok_, dep_
            op_flags = RoceWideResidual.encode_flags(
                has_extra_update=False,
                store_normed1=bool(sn_),
                quantize1=bool(q_),
                read2=False,
                store_normed2=False,
                quantize2=False,
            )
            cur_ptr = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
            ns_o = torch.empty_like(st)
            o1_o = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=device)
            empty_q = torch.empty((0,), dtype=torch.uint8, device=device)
            rc_f = lib.roce_launch_fused_wide_residual_finish_vr(
                world,
                rails,
                1,
                op_flags,
                grid_x,
                cur_ptr,
                m,
                rank,
                recv_buf.data_ptr(),
                flag_buf.data_ptr(),
                send_buf.data_ptr(),
                ctrl_buf.data_ptr(),
                SLOT_BYTES,
                FLAG_STRIDE,
                epoch.data_ptr(),
                tail_c.data_ptr(),
                poison.data_ptr(),
                spin_limit,
                st.data_ptr(),
                wl_.data_ptr(),
                rl_.data_ptr(),
                float(mf_),
                rdl_.data_ptr(),
                nw_.data_ptr(),
                float(eps_),
                ns_o.data_ptr(),
                o1_o.data_ptr(),
                0,
                0,
                0,
            )
            _assert_launch_ok(
                rc_f,
                "roce_launch_fused_wide_residual_finish_vr(server_1gpu)",
                world=world,
                rails=rails,
                flags=hex(op_flags),
                grid_x=grid_x,
                m=m,
                slot_bytes=SLOT_BYTES,
            )
            return ns_o, o1_o, empty_q, empty_q

        # Redirect ONLY the two RoCE finish custom ops to 1-GPU sim kernels so
        # `ovl_1g.run_gdp_ag_overlap` & `ovl_1g.run_moe_wr_overlap` run 100%
        # unmodified real server code (`_allocate_buffers`, Humming w1/w2, etc.).
        import vllm.models.mistral.mistral_large5.nvidia.model as ml5_model

        orig_ops_vllm = ml5_model.torch.ops.vllm
        patched_ops = SimpleNamespace(
            mistral_large5_roce_ag_down_gate_finish=_sim_ag_finish_op,
            mistral_large5_roce_wide_residual_finish=_sim_wr_finish_op,
        )
        # Exercise real `run_gdp_ag_overlap` + `run_moe_wr_overlap` against
        # real `runner_1g` serial baseline across changing padding masks.
        saved_torch = ml5_model.torch
        proxy_torch = SimpleNamespace(
            **{
                k: getattr(saved_torch, k)
                for k in dir(saved_torch)
                if not k.startswith("__")
            }
        )
        proxy_torch.ops = SimpleNamespace(vllm=patched_ops)
        ml5_model.torch = proxy_torch
        try:
            sim_cases: list[tuple[str, list[bool], int | None]] = [
                (f"pad_{i}", pm, None) for i, pm in enumerate(pad_cases)
            ]
            forced_mb_1g = _forced_streamk_gt3_mblocks(m)
            if forced_mb_1g is not None:
                sim_cases.append((f"forced_mb{forced_mb_1g}", [False] * m, forced_mb_1g))

            for step_idx, (case_name, pad_mask, target_mb) in enumerate(sim_cases):
                torch.manual_seed(9500 + step_idx)
                for p in range(world):
                    downs_s[p].normal_(0.0, 0.2)
                    if target_mb is not None:
                        _fill_forced_mblocks_gate_slice(
                            gates_s[p],
                            rank=p,
                            world=world,
                            valid_m=sum(not x for x in pad_mask),
                            target_m_blocks=target_mb,
                        )
                    else:
                        gates_s[p].normal_(0.0, 0.2)
                    peers_wr[p].normal_(0.0, 0.2)
                x_qkv.normal_(0.0, 0.2)
                streams_s.normal_(0.0, 0.2)
                is_pad_s.copy_(torch.tensor(pad_mask, dtype=torch.bool, device=device))

                # Real A1 server path
                epoch.zero_()
                flag_buf.zero_()
                ctrl_buf.zero_()
                _populate_peers_ag3(
                    recv_buf, flag_buf, downs_s, gates_s, None, rank, 1, rails
                )
                _populate_wr_peers(2)
                with set_forward_context(
                    {"test_gdp": object()},
                    vllm_cfg_1g,
                    cudagraph_runtime_mode=CUDAGraphMode.FULL,
                    is_padding=is_pad_s,
                ):
                    cur_s = torch.cuda.current_stream(device)
                    s_ptr = ctypes.c_void_p(cur_s.cuda_stream)
                    _assert_launch_ok(
                        lib.roce_launch_ag_packed3_start(
                            s_ptr,
                            downs_s[rank].data_ptr(),
                            gates_s[rank].data_ptr(),
                            0,
                            m,
                            down_packs,
                            gate_packs,
                            0,
                            send_buf.data_ptr(),
                            ctrl_buf.data_ptr(),
                            SLOT_BYTES,
                            epoch.data_ptr(),
                            poison.data_ptr(),
                        ),
                        "roce_launch_ag_packed3_start(server_1gpu_ovl)",
                        m=m,
                    )
                    qkv_in = torch.nn.functional.linear(x_qkv, w_qkv_sim)
                    dummy_tok = torch.empty((1,), dtype=torch.int8, device=device)
                    mix_o, din_o, gin_o, tkw_o, tki_o = (
                        saved_torch.ops.vllm.mistral_large5_a1_gdp_ag_overlap(
                            qkv_in,
                            x_qkv,
                            downs_s[rank],
                            gates_s[rank],
                            dummy_tok,
                            world,
                            a1_key_1g,
                            HIDDEN,
                            NUM_EXPERTS,
                            TOPK,
                        )
                    )
                    assert ovl_1g._pending_pre_route is not None, (
                        "Part (a) fell back instead of populating _pending_pre_route!"
                    )
                    _assert_launch_ok(
                        lib.roce_launch_fused_wide_residual_start_vr(
                            grid_x,
                            s_ptr,
                            peers_wr[rank].data_ptr(),
                            m,
                            send_buf.data_ptr(),
                            ctrl_buf.data_ptr(),
                            SLOT_BYTES,
                            epoch.data_ptr(),
                            stage_c.data_ptr(),
                            poison.data_ptr(),
                            0,
                        ),
                        "roce_launch_fused_wide_residual_start_vr(server_1gpu_ovl)",
                        grid_x=grid_x,
                        m=m,
                    )
                    ns_o, o1_o, _, _, rout_o = (
                        saved_torch.ops.vllm.mistral_large5_a1_moe_wr_overlap(
                            streams_s,
                            peers_wr[rank],
                            w_l,
                            r_l,
                            MAX_FORGET,
                            rd_l,
                            g1,
                            RMS_EPS,
                            True,
                            False,
                            dummy_tok,
                            din_o,
                            gin_o,
                            tkw_o,
                            tki_o,
                            a1_key_1g,
                            True,
                        )
                    )
                torch.cuda.synchronize()

                # Serial reference using real `MoERunner` + real `HummingIndexedExperts`
                epoch.zero_()
                flag_buf.zero_()
                ctrl_buf.zero_()
                _populate_peers_ag3(
                    recv_buf, flag_buf, downs_s, gates_s, None, rank, 1, rails
                )
                _populate_wr_peers(2)
                with set_forward_context(
                    {"test_gdp": object()},
                    vllm_cfg_1g,
                    cudagraph_runtime_mode=CUDAGraphMode.FULL,
                    is_padding=is_pad_s,
                ):
                    cur_s = torch.cuda.current_stream(device)
                    s_ptr = ctypes.c_void_p(cur_s.cuda_stream)
                    _assert_launch_ok(
                        lib.roce_launch_ag_packed3_start(
                            s_ptr,
                            downs_s[rank].data_ptr(),
                            gates_s[rank].data_ptr(),
                            0,
                            m,
                            down_packs,
                            gate_packs,
                            0,
                            send_buf.data_ptr(),
                            ctrl_buf.data_ptr(),
                            SLOT_BYTES,
                            epoch.data_ptr(),
                            poison.data_ptr(),
                        ),
                        "roce_launch_ag_packed3_start(server_1gpu_ref)",
                        m=m,
                    )
                    qkv_r = torch.nn.functional.linear(x_qkv, w_qkv_sim)
                    mix_r = gdp_attn_1g.forward_after_wqkv_gate(qkv_r, x_qkv)
                    din_r, gin_r = _sim_ag_finish_op(
                        downs_s[rank], gates_s[rank], world, dummy_tok, mix_r
                    )
                    _assert_launch_ok(
                        lib.roce_launch_fused_wide_residual_start_vr(
                            grid_x,
                            s_ptr,
                            peers_wr[rank].data_ptr(),
                            m,
                            send_buf.data_ptr(),
                            ctrl_buf.data_ptr(),
                            SLOT_BYTES,
                            epoch.data_ptr(),
                            stage_c.data_ptr(),
                            poison.data_ptr(),
                            0,
                        ),
                        "roce_launch_fused_wide_residual_start_vr(server_1gpu_ref)",
                        grid_x=grid_x,
                        m=m,
                    )
                    rout_r = runner_1g(din_r, gin_r)
                    # Second serial call on the same inputs checks serial-vs-serial
                    # determinism (especially on forced `slice_count == 4` case!).
                    rout_r2 = runner_1g(din_r, gin_r)
                    ns_r, o1_r, _, _ = _sim_wr_finish_op(
                        streams_s,
                        peers_wr[rank],
                        w_l,
                        r_l,
                        MAX_FORGET,
                        rd_l,
                        g1,
                        RMS_EPS,
                        True,
                        False,
                        dummy_tok,
                        rout_r,
                    )
                torch.cuda.synchronize()

                # `moe_fused_mul_sum` leaves all-padding rows untouched in fresh
                # `new_empty` eager outputs, so compare valid rows for `routed_out`.
                valid_mask = ~is_pad_s
                for name, got_t, ref_t in (
                    ("mixer_out", mix_o, mix_r),
                    ("routed_in", din_o, din_r),
                    ("router_logits", gin_o, gin_r),
                    ("new_streams", ns_o, ns_r),
                    ("out1", o1_o, o1_r),
                    ("routed_out[valid]", rout_o[valid_mask], rout_r[valid_mask]),
                    ("routed_out_ser_noise[valid]", rout_r2[valid_mask], rout_r[valid_mask]),
                ):
                    assert torch.equal(
                        got_t.contiguous().view(torch.uint8),
                        ref_t.contiguous().view(torch.uint8),
                    ), (
                        f"1-GPU real server-path A1 mismatch case={case_name} "
                        f"pad={pad_mask} {name}"
                    )
        finally:
            ml5_model.torch = saved_torch
            del orig_ops_vllm

    print(
        "[PASS] 1-GPU sim: REAL server-path _A1ScheduleOverlap + MoERunner + "
        "FusedMoEKernelModularImpl._allocate_buffers + HummingIndexedExperts 0-bit-diff"
    )


def test_distributed_hw() -> None:
    import torch.distributed as dist

    from vllm.config import (
        CUDAGraphMode,
        CompilationConfig,
        DeviceConfig,
        LoadConfig,
        ParallelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed import (
        destroy_distributed_environment,
        destroy_model_parallel,
        get_tp_group,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.forward_context import set_forward_context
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
            hidden_size=HIDDEN, num_streams=NUM_STREAMS, has_mxfp8=True
        )
        assert ok, "RoceWideResidual did not initialize"
        op = _get_or_create_workspace(HIDDEN, NUM_STREAMS)
        assert isinstance(op, RoceWideResidual)
        tp_group = get_tp_group()
        roce_comm = tp_group.device_communicator.roce_ar_comm

        # Overlap compute surrogates matching live TP8 BF16 decode:
        #   - GDP (~190 us): 3x (2432 x 5632)
        #   - DSA qkv_proj (~63 us): 1x (2048 x 5632)
        #   - Humming MoE (~175 us): 3x (2432 x 5632)
        w_qkv = torch.randn((2048, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
        w_big = torch.randn((2432, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02

        if rank == 0:
            print(f"\n=== Live {world}-Rank Split AG + Split Mixer WR Overlap Test ===")
            print(
                f"{'Layer Surrogate':28s} {'M':>2s} | {'Serial us':>10s} {'Split us':>10s} "
                f"{'Saved us':>9s} | {'Bit Diffs':>10s}"
            )

        for m in (1, 5, 6, 8, 12, 18, 24):
            torch.manual_seed(2000 + rank * 31 + m)
            down_s = torch.randn((m, LATENT // world), dtype=torch.bfloat16, device=device) * 0.2
            gate_s = torch.randn((m, NUM_EXPERTS // world), dtype=torch.float32, device=device) * 0.2
            wqb_s = torch.randn((m, WQB_OUT // world), dtype=torch.bfloat16, device=device) * 0.2
            x_wr = torch.randn((m, HIDDEN), dtype=torch.bfloat16, device=device) * 0.2
            x_comp = torch.randn((m, HIDDEN), dtype=torch.bfloat16, device=device) * 0.2
            streams = torch.randn((m, NUM_STREAMS * HIDDEN), dtype=torch.bfloat16, device=device) * 0.2
            torch.manual_seed(888)
            w_l = torch.randn((NUM_STREAMS,), dtype=torch.float32, device=device)
            r_l = torch.randn((NUM_STREAMS,), dtype=torch.float32, device=device)
            rd_l = torch.randn((NUM_STREAMS,), dtype=torch.float32, device=device)
            g1 = torch.ones((HIDDEN,), dtype=torch.bfloat16, device=device)

            # Reference: fused mixer wide-residual + gather (serial baseline)
            ref_ns, ref_o1, _, _, ref_down, ref_gate = (
                torch.ops.vllm.mistral_large5_fused_allreduce_wide_write_read_rms_norm_gather(
                    streams, x_wr, w_l, r_l, MAX_FORGET,
                    rd_l, g1, RMS_EPS, True, False,
                    down_s, gate_s, world,
                )
            )
            ref_wqb = tp_group.all_gather(wqb_s, dim=-1)

            # 2-tensor split AG + split WR (GDP+MoE)
            ag2_tok = torch.ops.vllm.mistral_large5_roce_ag_down_gate_start(down_s, gate_s)
            dep_gdp = torch.nn.functional.linear(x_comp, w_big)
            got_down2, got_gate2 = torch.ops.vllm.mistral_large5_roce_ag_down_gate_finish(
                down_s, gate_s, world, ag2_tok, dep_gdp
            )
            wr_tok = torch.ops.vllm.mistral_large5_roce_wide_residual_start(x_wr)
            dep_moe = torch.nn.functional.linear(x_comp, w_big)
            got_ns2, got_o1_2, _, _ = torch.ops.vllm.mistral_large5_roce_wide_residual_finish(
                streams, x_wr, w_l, r_l, MAX_FORGET,
                rd_l, g1, RMS_EPS, True, False, wr_tok, dep_moe
            )
            torch.cuda.synchronize()
            gdp_diffs = int(
                (ref_down.view(torch.int16) != got_down2.view(torch.int16)).sum().item()
                + (ref_gate.view(torch.int32) != got_gate2.view(torch.int32)).sum().item()
                + (ref_ns.view(torch.int16) != got_ns2.view(torch.int16)).sum().item()
                + (ref_o1.view(torch.int16) != got_o1_2.view(torch.int16)).sum().item()
            )
            assert gdp_diffs == 0, f"rank={rank} M={m} GDP+MoE split diffs={gdp_diffs}"

            # 3-tensor split AG + split WR (DSA+MoE)
            ag3_tok = torch.ops.vllm.mistral_large5_roce_ag_down_gate_wqb_start(
                down_s, gate_s, wqb_s
            )
            dep_qkv = torch.nn.functional.linear(x_comp, w_qkv)
            got_down3, got_gate3, got_wqb3 = (
                torch.ops.vllm.mistral_large5_roce_ag_down_gate_wqb_finish(
                    down_s, gate_s, wqb_s, world, ag3_tok, dep_qkv
                )
            )
            wr_tok3 = torch.ops.vllm.mistral_large5_roce_wide_residual_start(x_wr)
            dep_moe3 = torch.nn.functional.linear(x_comp, w_big)
            got_ns3, got_o1_3, _, _ = torch.ops.vllm.mistral_large5_roce_wide_residual_finish(
                streams, x_wr, w_l, r_l, MAX_FORGET,
                rd_l, g1, RMS_EPS, True, False, wr_tok3, dep_moe3
            )
            torch.cuda.synchronize()
            dsa_diffs = int(
                (ref_down.view(torch.int16) != got_down3.view(torch.int16)).sum().item()
                + (ref_gate.view(torch.int32) != got_gate3.view(torch.int32)).sum().item()
                + (ref_wqb.view(torch.int16) != got_wqb3.view(torch.int16)).sum().item()
                + (ref_ns.view(torch.int16) != got_ns3.view(torch.int16)).sum().item()
                + (ref_o1.view(torch.int16) != got_o1_3.view(torch.int16)).sum().item()
            )
            assert dsa_diffs == 0, f"rank={rank} M={m} DSA+MoE split diffs={dsa_diffs}"

            if m not in (5, 6):
                continue

            cap_stream = torch.cuda.Stream(device=device)

            # Benchmark GDP+MoE (CUDA graph)
            g_gdp_ser = torch.cuda.CUDAGraph()
            with torch.cuda.stream(cap_stream), roce_comm.capture(cap_stream):
                with torch.cuda.graph(g_gdp_ser, stream=cap_stream):
                    for _ in range(3):
                        _ = torch.nn.functional.linear(x_comp, w_big)
                    _ = torch.ops.vllm.mistral_large5_fused_allreduce_wide_write_read_rms_norm_gather(
                        streams, x_wr, w_l, r_l, MAX_FORGET,
                        rd_l, g1, RMS_EPS, True, False,
                        down_s, gate_s, world,
                    )
                    for _ in range(3):
                        _ = torch.nn.functional.linear(x_comp, w_big)

            g_gdp_ovl = torch.cuda.CUDAGraph()
            with torch.cuda.stream(cap_stream), roce_comm.capture(cap_stream):
                with torch.cuda.graph(g_gdp_ovl, stream=cap_stream):
                    t_ag = torch.ops.vllm.mistral_large5_roce_ag_down_gate_start(down_s, gate_s)
                    for _ in range(3):
                        d_g = torch.nn.functional.linear(x_comp, w_big)
                    _ = torch.ops.vllm.mistral_large5_roce_ag_down_gate_finish(
                        down_s, gate_s, world, t_ag, d_g
                    )
                    t_wr = torch.ops.vllm.mistral_large5_roce_wide_residual_start(x_wr)
                    for _ in range(3):
                        d_m = torch.nn.functional.linear(x_comp, w_big)
                    _ = torch.ops.vllm.mistral_large5_roce_wide_residual_finish(
                        streams, x_wr, w_l, r_l, MAX_FORGET,
                        rd_l, g1, RMS_EPS, True, False, t_wr, d_m
                    )

            dist.barrier(group=tp_group.cpu_group)
            t_gser = _time_graph_us(g_gdp_ser)
            dist.barrier(group=tp_group.cpu_group)
            t_govl = _time_graph_us(g_gdp_ovl)
            if rank == 0:
                print(
                    f"{'GDP+MoE (2-AG + WR)':28s} {m:2d} | {t_gser:9.1f}u {t_govl:9.1f}u "
                    f"{t_gser - t_govl:+8.1f}u | {gdp_diffs:10d}"
                )

            # Benchmark DSA+MoE (CUDA graph)
            g_dsa_ser = torch.cuda.CUDAGraph()
            with torch.cuda.stream(cap_stream), roce_comm.capture(cap_stream):
                with torch.cuda.graph(g_dsa_ser, stream=cap_stream):
                    _ = torch.nn.functional.linear(x_comp, w_qkv)
                    _ = tp_group.all_gather(wqb_s, dim=-1)
                    _ = torch.nn.functional.linear(x_comp, w_big)
                    _ = torch.ops.vllm.mistral_large5_fused_allreduce_wide_write_read_rms_norm_gather(
                        streams, x_wr, w_l, r_l, MAX_FORGET,
                        rd_l, g1, RMS_EPS, True, False,
                        down_s, gate_s, world,
                    )
                    for _ in range(3):
                        _ = torch.nn.functional.linear(x_comp, w_big)

            g_dsa_ovl = torch.cuda.CUDAGraph()
            with torch.cuda.stream(cap_stream), roce_comm.capture(cap_stream):
                with torch.cuda.graph(g_dsa_ovl, stream=cap_stream):
                    t_ag3 = torch.ops.vllm.mistral_large5_roce_ag_down_gate_wqb_start(
                        down_s, gate_s, wqb_s
                    )
                    d_q = torch.nn.functional.linear(x_comp, w_qkv)
                    _ = torch.ops.vllm.mistral_large5_roce_ag_down_gate_wqb_finish(
                        down_s, gate_s, wqb_s, world, t_ag3, d_q
                    )
                    _ = torch.nn.functional.linear(x_comp, w_big)
                    t_wr3 = torch.ops.vllm.mistral_large5_roce_wide_residual_start(x_wr)
                    for _ in range(3):
                        d_m3 = torch.nn.functional.linear(x_comp, w_big)
                    _ = torch.ops.vllm.mistral_large5_roce_wide_residual_finish(
                        streams, x_wr, w_l, r_l, MAX_FORGET,
                        rd_l, g1, RMS_EPS, True, False, t_wr3, d_m3
                    )

            dist.barrier(group=tp_group.cpu_group)
            t_dser = _time_graph_us(g_dsa_ser)
            dist.barrier(group=tp_group.cpu_group)
            t_dovl = _time_graph_us(g_dsa_ovl)
            if rank == 0:
                print(
                    f"{'DSA+MoE (3-AG + WR)':28s} {m:2d} | {t_dser:9.1f}u {t_dovl:9.1f}u "
                    f"{t_dser - t_dovl:+8.1f}u | {dsa_diffs:10d}"
                )

        # === A1 Schedule (Astra rank 3): REAL SERVER CODE PATH ===
        # Runs `torch.ops.vllm.mistral_large5_a1_gdp_ag_overlap` ->
        # `_A1ScheduleOverlap.run_gdp_ag_overlap` AND
        # `torch.ops.vllm.mistral_large5_a1_moe_wr_overlap` ->
        # `_A1ScheduleOverlap.run_moe_wr_overlap` ->
        # `FusedMoEKernelModularImpl._allocate_buffers` ->
        # `HummingIndexedExperts.{run_w1_stage, record_w2_state_streams, run_w2_stage}`
        # against the real `MoERunner` serial baseline on 8 Sparks.
        from vllm.model_executor.layers.fused_moe.ml5_fast_moe_align import (
            warmup_ml5_fast_moe_align,
        )

        init_workspace_manager(device)
        warmup_ml5_fast_moe_align()

        # 1. Verify split reservation exclusivity on hardware (ag_packed3 & wide_residual)
        down_ex = torch.randn((6, LATENT // world), dtype=torch.bfloat16, device=device) * 0.2
        gate_ex = torch.randn((6, NUM_EXPERTS // world), dtype=torch.float32, device=device) * 0.2
        x_wr_ex = torch.randn((6, HIDDEN), dtype=torch.bfloat16, device=device) * 0.2
        streams_ex = torch.randn((6, NUM_STREAMS * HIDDEN), dtype=torch.bfloat16, device=device) * 0.2
        w_l_ex = torch.randn((NUM_STREAMS,), dtype=torch.float32, device=device)
        r_l_ex = torch.randn((NUM_STREAMS,), dtype=torch.float32, device=device)
        rd_l_ex = torch.randn((NUM_STREAMS,), dtype=torch.float32, device=device)
        g1_ex = torch.ones((HIDDEN,), dtype=torch.bfloat16, device=device)
        probe_ar = torch.randn((6, LATENT), dtype=torch.bfloat16, device=device) * 0.2

        ag_tok_ex = torch.ops.vllm.mistral_large5_roce_ag_down_gate_start(down_ex, gate_ex)
        assert op._split_in_flight == "ag_packed3" and op._rt._split_owner is op
        nested_blocked = False
        try:
            roce_comm.all_reduce(probe_ar)
        except RuntimeError as exc:
            nested_blocked = "reserved" in str(exc)
        assert nested_blocked, "Expected nested collective during split AG to raise"
        _ = torch.ops.vllm.mistral_large5_roce_ag_down_gate_finish(
            down_ex, gate_ex, world, ag_tok_ex, down_ex
        )
        assert op._split_in_flight is None and op._rt._split_owner is None

        wr_tok_ex = torch.ops.vllm.mistral_large5_roce_wide_residual_start(x_wr_ex)
        assert op._split_in_flight == "wide_residual" and op._rt._split_owner is op
        nested_blocked = False
        try:
            roce_comm.all_reduce(probe_ar)
        except RuntimeError as exc:
            nested_blocked = "reserved" in str(exc)
        assert nested_blocked, "Expected nested collective during split WR to raise"
        _ = torch.ops.vllm.mistral_large5_roce_wide_residual_finish(
            streams_ex, x_wr_ex, w_l_ex, r_l_ex, MAX_FORGET,
            rd_l_ex, g1_ex, RMS_EPS, True, False, wr_tok_ex, x_wr_ex
        )
        assert op._split_in_flight is None and op._rt._split_owner is None
        _ = roce_comm.all_reduce(probe_ar)
        torch.cuda.synchronize()
        dist.barrier(group=tp_group.cpu_group)
        if rank == 0:
            print("\n[PASS] Hardware split reservation exclusivity & release-before-next-collective verified")

        # 2. Build the REAL server-path Humming MoE + GDP + `_A1ScheduleOverlap` stack
        torch.manual_seed(777)
        bias_shared = torch.randn((NUM_EXPERTS,), dtype=torch.float32, device=device) * 0.1
        w_gdp_in = torch.randn((1024, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
        w_gdp_out = torch.randn((HIDDEN, 1024), dtype=torch.bfloat16, device=device) * 0.02
        gdp_attn, moe_runner, a1_ovl, a1_key = _build_real_a1_server_layer(
            device=device,
            bias=bias_shared,
            w_gdp_out=w_gdp_out,
            layer_name="model.layers.2.mlp.experts",
            seed=123 + rank,
        )

        # Warm up workspace manager high-water mark & Humming cubins eagerly at
        # max M=24 (matching vLLM's profile run before CUDA graph capture).
        a1_m_list = (1, 5, 6, 8, 12, 18, 24)
        max_a1_m = max(a1_m_list)
        _warm_pad = torch.zeros((max_a1_m,), dtype=torch.bool, device=device)
        with set_forward_context(
            {"test_gdp": object()},
            vllm_cfg,
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
            is_padding=_warm_pad,
        ):
            _ = moe_runner(
                torch.zeros((max_a1_m, LATENT), dtype=torch.bfloat16, device=device),
                torch.zeros((max_a1_m, NUM_EXPERTS), dtype=torch.float32, device=device),
            )
        torch.cuda.synchronize()
        del _warm_pad

        from vllm.models.mistral.mistral_large5.nvidia.model import (
            is_decode_a1_gdp_overlap_enabled,
            is_decode_a1_w2_overlap_enabled,
        )

        valid_rows_env = (
            os.environ.get("VLLM_ROCENANTE_WIDE_VALID_ROWS", "0").strip().lower()
            not in ("", "0", "false", "no", "off")
        )

        if rank == 0:
            print(
                f"\n=== Live {world}-Rank REAL Server-Path A1 Schedule + Ablations + "
                f"Serial-vs-Serial Noise Floor (M={list(a1_m_list)}) ==="
            )
            print(
                f"{'Layer Path / Mode':32s} {'M':>2s} | {'Serial-A1':>10s} {'Mode us':>10s} "
                f"{'Saved us':>9s} | {'Replays':>7s} {'MaxDiffB':>10s}"
            )

        saved_by_m: dict[int, dict[str, float]] = {}
        all_failures: list[str] = []

        for m in a1_m_list:
            cap_stream = torch.cuda.Stream(device=device)

            torch.manual_seed(4000 + rank * 37 + m)
            down_s = torch.randn((m, LATENT // world), dtype=torch.bfloat16, device=device) * 0.2
            gate_s = torch.randn((m, NUM_EXPERTS // world), dtype=torch.float32, device=device) * 0.2
            wqb_s = torch.randn((m, WQB_OUT // world), dtype=torch.bfloat16, device=device) * 0.2
            x_comp = torch.randn((m, HIDDEN), dtype=torch.bfloat16, device=device) * 0.2
            streams = torch.randn((m, NUM_STREAMS * HIDDEN), dtype=torch.bfloat16, device=device) * 0.2
            torch.manual_seed(777)
            is_pad = torch.zeros((m,), dtype=torch.bool, device=device)
            w_l = torch.randn((NUM_STREAMS,), dtype=torch.float32, device=device)
            r_l = torch.randn((NUM_STREAMS,), dtype=torch.float32, device=device)
            rd_l = torch.randn((NUM_STREAMS,), dtype=torch.float32, device=device)
            g1 = torch.ones((HIDDEN,), dtype=torch.bfloat16, device=device)

            # Warm up Humming, Triton topk, fast align, and latent AR eagerly
            # for this exact M BEFORE CUDA graph capture!
            with set_forward_context(
                {"test_gdp": object()},
                vllm_cfg,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                is_padding=is_pad,
            ):
                _ = moe_runner(
                    torch.zeros((m, LATENT), dtype=torch.bfloat16, device=device),
                    torch.zeros((m, NUM_EXPERTS), dtype=torch.float32, device=device),
                )
            _ = roce_comm.all_reduce(
                torch.zeros((m, LATENT), dtype=torch.bfloat16, device=device)
            )
            torch.cuda.synchronize()

            # Eager sanity check: confirm real server custom ops execute the
            # overlapped path (no silent fallback) and match serial bit-for-bit.
            a1_ovl.enable_gdp_overlap = True
            a1_ovl.enable_w2_overlap = True
            a1_ovl.clear_pending()
            with set_forward_context(
                {"test_gdp": object()},
                vllm_cfg,
                cudagraph_runtime_mode=CUDAGraphMode.FULL,
                is_padding=is_pad,
            ):
                t_ag_e = torch.ops.vllm.mistral_large5_roce_ag_down_gate_start(down_s, gate_s)
                qkv_e = torch.nn.functional.linear(x_comp, w_gdp_in)
                mix_e, d_e, g_e, tkw_e, tki_e = (
                    torch.ops.vllm.mistral_large5_a1_gdp_ag_overlap(
                        qkv_e,
                        x_comp,
                        down_s,
                        gate_s,
                        t_ag_e,
                        world,
                        a1_key,
                        HIDDEN,
                        NUM_EXPERTS,
                        TOPK,
                    )
                )
                assert a1_ovl._pending_pre_route is not None, (
                    f"rank={rank} M={m}: Part (a) fell back instead of overlapping!"
                )
                t_wr_e = torch.ops.vllm.mistral_large5_roce_wide_residual_start(mix_e)
                ns_e, o1_e, _, _, rout_e = (
                    torch.ops.vllm.mistral_large5_a1_moe_wr_overlap(
                        streams,
                        mix_e,
                        w_l,
                        r_l,
                        MAX_FORGET,
                        rd_l,
                        g1,
                        RMS_EPS,
                        True,
                        False,
                        t_wr_e,
                        d_e,
                        g_e,
                        tkw_e,
                        tki_e,
                        a1_key,
                        True,
                    )
                )
                assert a1_ovl._pending_pre_route is None
                lar_e = roce_comm.all_reduce(rout_e)
            torch.cuda.synchronize()

            with set_forward_context(
                {"test_gdp": object()},
                vllm_cfg,
                cudagraph_runtime_mode=CUDAGraphMode.FULL,
                is_padding=is_pad,
            ):
                t_ag_r = torch.ops.vllm.mistral_large5_roce_ag_down_gate_start(down_s, gate_s)
                qkv_r = torch.nn.functional.linear(x_comp, w_gdp_in)
                mix_r = gdp_attn.forward_after_wqkv_gate(qkv_r, x_comp)
                d_r, g_r = torch.ops.vllm.mistral_large5_roce_ag_down_gate_finish(
                    down_s, gate_s, world, t_ag_r, mix_r
                )
                t_wr_r = torch.ops.vllm.mistral_large5_roce_wide_residual_start(mix_r)
                rout_r = moe_runner(d_r, g_r)
                ns_r, o1_r, _, _ = torch.ops.vllm.mistral_large5_roce_wide_residual_finish(
                    streams,
                    mix_r,
                    w_l,
                    r_l,
                    MAX_FORGET,
                    rd_l,
                    g1,
                    RMS_EPS,
                    True,
                    False,
                    t_wr_r,
                    rout_r,
                )
                lar_r = roce_comm.all_reduce(rout_r)
            torch.cuda.synchronize()
            eager_diffs, eager_det = _diff_named_tensors(
                [
                    ("mix", mix_e, mix_r),
                    ("d", d_e, d_r),
                    ("g", g_e, g_r),
                    ("ns", ns_e, ns_r),
                    ("o1", o1_e, o1_r),
                    ("rout", rout_e, rout_r),
                    ("lar", lar_e, lar_r),
                ]
            )
            if eager_diffs != 0:
                all_failures.append(
                    f"rank={rank} M={m} eager_A1(a+b) diffs={eager_diffs}B [{', '.join(eager_det)}]"
                )

            # ---- Capture GDP+MoE graphs: Serial, A1 (a)+(b), A1 (a) only [W2=0], A1 (b) only [GDP=0] ----
            is_pad.zero_()
            torch.cuda.synchronize()
            g_gdp_a1_ser = torch.cuda.CUDAGraph()
            with (
                set_forward_context(
                    {"test_gdp": object()},
                    vllm_cfg,
                    cudagraph_runtime_mode=CUDAGraphMode.FULL,
                    is_padding=is_pad,
                ),
                torch.cuda.stream(cap_stream),
                roce_comm.capture(cap_stream),
            ):
                with torch.cuda.graph(g_gdp_a1_ser, stream=cap_stream):
                    t_ag = torch.ops.vllm.mistral_large5_roce_ag_down_gate_start(down_s, gate_s)
                    for _ in range(2):
                        _ = torch.nn.functional.linear(x_comp, w_big)
                    qkv_s = torch.nn.functional.linear(x_comp, w_gdp_in)
                    mix_ser = gdp_attn.forward_after_wqkv_gate(qkv_s, x_comp)
                    d_ser, g_ser = torch.ops.vllm.mistral_large5_roce_ag_down_gate_finish(
                        down_s, gate_s, world, t_ag, mix_ser
                    )
                    t_wr = torch.ops.vllm.mistral_large5_roce_wide_residual_start(mix_ser)
                    rout_ser = moe_runner(d_ser, g_ser)
                    ns_ser, o1_ser, _, _ = (
                        torch.ops.vllm.mistral_large5_roce_wide_residual_finish(
                            streams, mix_ser, w_l, r_l, MAX_FORGET,
                            rd_l, g1, RMS_EPS, True, False, t_wr, rout_ser
                        )
                    )
                    lar_ser = roce_comm.all_reduce(rout_ser)

            # Mode 1: Full A1 (a)+(b) (GDP_OVERLAP=1, W2_OVERLAP=1)
            with _env(
                {
                    "VLLM_MISTRAL5_DECODE_A1_SCHEDULE": "1",
                    "VLLM_MISTRAL5_DECODE_A1_GDP_OVERLAP": "1",
                    "VLLM_MISTRAL5_DECODE_A1_W2_OVERLAP": "1",
                }
            ):
                assert is_decode_a1_gdp_overlap_enabled() and is_decode_a1_w2_overlap_enabled()
                a1_ovl.enable_gdp_overlap = True
                a1_ovl.enable_w2_overlap = True
                a1_ovl.clear_pending()
                torch.cuda.synchronize()
                g_gdp_a1_ab = torch.cuda.CUDAGraph()
                with (
                    set_forward_context(
                        {"test_gdp": object()},
                        vllm_cfg,
                        cudagraph_runtime_mode=CUDAGraphMode.FULL,
                        is_padding=is_pad,
                    ),
                    torch.cuda.stream(cap_stream),
                    roce_comm.capture(cap_stream),
                ):
                    with torch.cuda.graph(g_gdp_a1_ab, stream=cap_stream):
                        t_ag = torch.ops.vllm.mistral_large5_roce_ag_down_gate_start(down_s, gate_s)
                        for _ in range(2):
                            _ = torch.nn.functional.linear(x_comp, w_big)
                        qkv_ab = torch.nn.functional.linear(x_comp, w_gdp_in)
                        mix_ab, d_ab, g_ab, tkw_ab, tki_ab = (
                            torch.ops.vllm.mistral_large5_a1_gdp_ag_overlap(
                                qkv_ab,
                                x_comp,
                                down_s,
                                gate_s,
                                t_ag,
                                world,
                                a1_key,
                                HIDDEN,
                                NUM_EXPERTS,
                                TOPK,
                            )
                        )
                        t_wr = torch.ops.vllm.mistral_large5_roce_wide_residual_start(mix_ab)
                        ns_ab, o1_ab, _, _, rout_ab = (
                            torch.ops.vllm.mistral_large5_a1_moe_wr_overlap(
                                streams,
                                mix_ab,
                                w_l,
                                r_l,
                                MAX_FORGET,
                                rd_l,
                                g1,
                                RMS_EPS,
                                True,
                                False,
                                t_wr,
                                d_ab,
                                g_ab,
                                tkw_ab,
                                tki_ab,
                                a1_key,
                                True,
                            )
                        )
                        lar_ab = roce_comm.all_reduce(rout_ab)
                assert a1_ovl._pending_pre_route is None

            # Mode 2: Part (a) alone (VLLM_MISTRAL5_DECODE_A1_W2_OVERLAP=0)
            with _env(
                {
                    "VLLM_MISTRAL5_DECODE_A1_SCHEDULE": "1",
                    "VLLM_MISTRAL5_DECODE_A1_GDP_OVERLAP": "1",
                    "VLLM_MISTRAL5_DECODE_A1_W2_OVERLAP": "0",
                }
            ):
                assert is_decode_a1_gdp_overlap_enabled() and not is_decode_a1_w2_overlap_enabled()
                a1_ovl.enable_gdp_overlap = True
                a1_ovl.enable_w2_overlap = False
                a1_ovl.clear_pending()
                torch.cuda.synchronize()
                g_gdp_a1_a = torch.cuda.CUDAGraph()
                with (
                    set_forward_context(
                        {"test_gdp": object()},
                        vllm_cfg,
                        cudagraph_runtime_mode=CUDAGraphMode.FULL,
                        is_padding=is_pad,
                    ),
                    torch.cuda.stream(cap_stream),
                    roce_comm.capture(cap_stream),
                ):
                    with torch.cuda.graph(g_gdp_a1_a, stream=cap_stream):
                        t_ag = torch.ops.vllm.mistral_large5_roce_ag_down_gate_start(down_s, gate_s)
                        for _ in range(2):
                            _ = torch.nn.functional.linear(x_comp, w_big)
                        qkv_a = torch.nn.functional.linear(x_comp, w_gdp_in)
                        mix_a, d_a, g_a, tkw_a, tki_a = (
                            torch.ops.vllm.mistral_large5_a1_gdp_ag_overlap(
                                qkv_a,
                                x_comp,
                                down_s,
                                gate_s,
                                t_ag,
                                world,
                                a1_key,
                                HIDDEN,
                                NUM_EXPERTS,
                                TOPK,
                            )
                        )
                        t_wr = torch.ops.vllm.mistral_large5_roce_wide_residual_start(mix_a)
                        ns_a, o1_a, _, _, rout_a = (
                            torch.ops.vllm.mistral_large5_a1_moe_wr_overlap(
                                streams,
                                mix_a,
                                w_l,
                                r_l,
                                MAX_FORGET,
                                rd_l,
                                g1,
                                RMS_EPS,
                                True,
                                False,
                                t_wr,
                                d_a,
                                g_a,
                                tkw_a,
                                tki_a,
                                a1_key,
                                False,
                            )
                        )
                        lar_a = roce_comm.all_reduce(rout_a)
                assert a1_ovl._pending_pre_route is None

            # Mode 3: Part (b) alone (VLLM_MISTRAL5_DECODE_A1_GDP_OVERLAP=0)
            with _env(
                {
                    "VLLM_MISTRAL5_DECODE_A1_SCHEDULE": "1",
                    "VLLM_MISTRAL5_DECODE_A1_GDP_OVERLAP": "0",
                    "VLLM_MISTRAL5_DECODE_A1_W2_OVERLAP": "1",
                }
            ):
                assert not is_decode_a1_gdp_overlap_enabled() and is_decode_a1_w2_overlap_enabled()
                a1_ovl.enable_gdp_overlap = False
                a1_ovl.enable_w2_overlap = True
                a1_ovl.clear_pending()
                torch.cuda.synchronize()
                g_gdp_a1_b = torch.cuda.CUDAGraph()
                with (
                    set_forward_context(
                        {"test_gdp": object()},
                        vllm_cfg,
                        cudagraph_runtime_mode=CUDAGraphMode.FULL,
                        is_padding=is_pad,
                    ),
                    torch.cuda.stream(cap_stream),
                    roce_comm.capture(cap_stream),
                ):
                    with torch.cuda.graph(g_gdp_a1_b, stream=cap_stream):
                        t_ag = torch.ops.vllm.mistral_large5_roce_ag_down_gate_start(down_s, gate_s)
                        for _ in range(2):
                            _ = torch.nn.functional.linear(x_comp, w_big)
                        qkv_b = torch.nn.functional.linear(x_comp, w_gdp_in)
                        mix_b = gdp_attn.forward_after_wqkv_gate(qkv_b, x_comp)
                        d_b, g_b = torch.ops.vllm.mistral_large5_roce_ag_down_gate_finish(
                            down_s, gate_s, world, t_ag, mix_b
                        )
                        t_wr = torch.ops.vllm.mistral_large5_roce_wide_residual_start(mix_b)
                        ns_b, o1_b, _, _, rout_b = (
                            torch.ops.vllm.mistral_large5_a1_moe_wr_overlap(
                                streams,
                                mix_b,
                                w_l,
                                r_l,
                                MAX_FORGET,
                                rd_l,
                                g1,
                                RMS_EPS,
                                True,
                                False,
                                t_wr,
                                d_b,
                                g_b,
                                None,
                                None,
                                a1_key,
                                True,
                            )
                        )
                        lar_b = roce_comm.all_reduce(rout_b)
                assert a1_ovl._pending_pre_route is None

            a1_ovl.enable_gdp_overlap = True
            a1_ovl.enable_w2_overlap = True

            # Dynamic replays mutating inputs & padding masks in place — plus
            # a deterministic forced `m_blocks % 12 == 3` (`slice_count == 4`)
            # stress case whenever M >= 5.
            dyn_cases: list[tuple[str, list[bool], int | None]] = [
                ("all_valid_0", [False] * m, None),
                ("half_pad", [i >= max(1, m // 2) for i in range(m)], None),
                ("one_valid", [i >= 1 for i in range(m)], None),
                ("all_valid_1", [False] * m, None),
            ]
            forced_mb = _forced_streamk_gt3_mblocks(m)
            if forced_mb is not None:
                dyn_cases.append((f"forced_mb{forced_mb}", [False] * m, forced_mb))

            gdp_mode_diffs = {"ser_ser": 0, "ab": 0, "a_only": 0, "b_only": 0}
            gdp_mode_notes: dict[str, list[str]] = {k: [] for k in gdp_mode_diffs}

            for r_idx, (case_name, pmask, target_mb) in enumerate(dyn_cases):
                torch.manual_seed(6000 + rank * 53 + m * 11 + r_idx)
                down_s.normal_(0.0, 0.2)
                if target_mb is not None:
                    _fill_forced_mblocks_gate_slice(
                        gate_s,
                        rank=rank,
                        world=world,
                        valid_m=sum(not p for p in pmask),
                        target_m_blocks=target_mb,
                    )
                else:
                    gate_s.normal_(0.0, 0.2)
                x_comp.normal_(0.0, 0.2)
                streams.normal_(0.0, 0.2)
                is_pad.copy_(torch.tensor(pmask, dtype=torch.bool, device=device))

                valid_sel = slice(None) if not valid_rows_env else (~is_pad)
                # 1. Serial run #1 (reference snapshot)
                dist.barrier(group=tp_group.cpu_group)
                g_gdp_a1_ser.replay()
                torch.cuda.synchronize()
                snap = (
                    mix_ser.clone(),
                    d_ser.clone(),
                    g_ser.clone(),
                    ns_ser[valid_sel].clone(),
                    o1_ser[valid_sel].clone(),
                    rout_ser.clone(),
                    lar_ser.clone(),
                )

                # 2. Serial run #2 (serial-vs-serial noise floor!)
                dist.barrier(group=tp_group.cpu_group)
                g_gdp_a1_ser.replay()
                torch.cuda.synchronize()
                cand_ser2 = (
                    mix_ser,
                    d_ser,
                    g_ser,
                    ns_ser[valid_sel],
                    o1_ser[valid_sel],
                    rout_ser,
                    lar_ser,
                )
                d_ss, det_ss = _diff_named_tensors(
                    list(zip(("mix", "d", "g", "ns", "o1", "rout", "lar"), snap, cand_ser2))
                )
                gdp_mode_diffs["ser_ser"] += d_ss
                if d_ss > 0:
                    gdp_mode_notes["ser_ser"].append(f"{case_name}({','.join(det_ss)})")

                # 3. Full A1 (a)+(b), Part (a) only [W2=0], Part (b) only [GDP=0]
                for mode_key, g_cand, cand_tup in (
                    (
                        "ab",
                        g_gdp_a1_ab,
                        (mix_ab, d_ab, g_ab, ns_ab[valid_sel], o1_ab[valid_sel], rout_ab, lar_ab),
                    ),
                    (
                        "a_only",
                        g_gdp_a1_a,
                        (mix_a, d_a, g_a, ns_a[valid_sel], o1_a[valid_sel], rout_a, lar_a),
                    ),
                    (
                        "b_only",
                        g_gdp_a1_b,
                        (mix_b, d_b, g_b, ns_b[valid_sel], o1_b[valid_sel], rout_b, lar_b),
                    ),
                ):
                    dist.barrier(group=tp_group.cpu_group)
                    g_cand.replay()
                    torch.cuda.synchronize()
                    d_m, det_m = _diff_named_tensors(
                        list(zip(("mix", "d", "g", "ns", "o1", "rout", "lar"), snap, cand_tup))
                    )
                    gdp_mode_diffs[mode_key] += d_m
                    if d_m > 0:
                        gdp_mode_notes[mode_key].append(f"{case_name}({','.join(det_m)})")

            # ---- DSA+MoE: Serial-A1 graph vs REAL server-path A1-Scheduled graph ((b) only) ----
            is_pad.zero_()
            torch.cuda.synchronize()
            g_dsa_a1_ser = torch.cuda.CUDAGraph()
            with (
                set_forward_context(
                    {"test_gdp": object()},
                    vllm_cfg,
                    cudagraph_runtime_mode=CUDAGraphMode.FULL,
                    is_padding=is_pad,
                ),
                torch.cuda.stream(cap_stream),
                roce_comm.capture(cap_stream),
            ):
                with torch.cuda.graph(g_dsa_a1_ser, stream=cap_stream):
                    t_ag3 = torch.ops.vllm.mistral_large5_roce_ag_down_gate_wqb_start(
                        down_s, gate_s, wqb_s
                    )
                    qkv_d = torch.nn.functional.linear(x_comp, w_qkv)
                    d_ds, g_ds, wqb_ds = (
                        torch.ops.vllm.mistral_large5_roce_ag_down_gate_wqb_finish(
                            down_s, gate_s, wqb_s, world, t_ag3, qkv_d
                        )
                    )
                    mix_ds = gdp_attn.forward_after_wqkv_gate(
                        torch.nn.functional.linear(x_comp, w_gdp_in), x_comp
                    )
                    t_wr3 = torch.ops.vllm.mistral_large5_roce_wide_residual_start(mix_ds)
                    rout_ds = moe_runner(d_ds, g_ds)
                    ns_ds, o1_ds, _, _ = (
                        torch.ops.vllm.mistral_large5_roce_wide_residual_finish(
                            streams, mix_ds, w_l, r_l, MAX_FORGET,
                            rd_l, g1, RMS_EPS, True, False, t_wr3, rout_ds
                        )
                    )
                    lar_ds = roce_comm.all_reduce(rout_ds)

            a1_ovl.clear_pending()
            torch.cuda.synchronize()
            g_dsa_a1_ovl = torch.cuda.CUDAGraph()
            with (
                set_forward_context(
                    {"test_gdp": object()},
                    vllm_cfg,
                    cudagraph_runtime_mode=CUDAGraphMode.FULL,
                    is_padding=is_pad,
                ),
                torch.cuda.stream(cap_stream),
                roce_comm.capture(cap_stream),
            ):
                with torch.cuda.graph(g_dsa_a1_ovl, stream=cap_stream):
                    t_ag3 = torch.ops.vllm.mistral_large5_roce_ag_down_gate_wqb_start(
                        down_s, gate_s, wqb_s
                    )
                    qkv_do = torch.nn.functional.linear(x_comp, w_qkv)
                    d_do, g_do, wqb_do = (
                        torch.ops.vllm.mistral_large5_roce_ag_down_gate_wqb_finish(
                            down_s, gate_s, wqb_s, world, t_ag3, qkv_do
                        )
                    )
                    mix_do = gdp_attn.forward_after_wqkv_gate(
                        torch.nn.functional.linear(x_comp, w_gdp_in), x_comp
                    )
                    t_wr3 = torch.ops.vllm.mistral_large5_roce_wide_residual_start(mix_do)
                    # REAL Part (b) server custom op with pre_topk_* = None (DSA path):
                    ns_do, o1_do, _, _, rout_do = (
                        torch.ops.vllm.mistral_large5_a1_moe_wr_overlap(
                            streams,
                            mix_do,
                            w_l,
                            r_l,
                            MAX_FORGET,
                            rd_l,
                            g1,
                            RMS_EPS,
                            True,
                            False,
                            t_wr3,
                            d_do,
                            g_do,
                            None,
                            None,
                            a1_key,
                            True,
                        )
                    )
                    lar_do = roce_comm.all_reduce(rout_do)

            dsa_mode_diffs = {"ser_ser": 0, "b_only": 0}
            dsa_mode_notes: dict[str, list[str]] = {k: [] for k in dsa_mode_diffs}
            for r_idx, (case_name, pmask, target_mb) in enumerate(dyn_cases):
                torch.manual_seed(7000 + rank * 59 + m * 13 + r_idx)
                down_s.normal_(0.0, 0.2)
                if target_mb is not None:
                    _fill_forced_mblocks_gate_slice(
                        gate_s,
                        rank=rank,
                        world=world,
                        valid_m=sum(not p for p in pmask),
                        target_m_blocks=target_mb,
                    )
                else:
                    gate_s.normal_(0.0, 0.2)
                wqb_s.normal_(0.0, 0.2)
                x_comp.normal_(0.0, 0.2)
                streams.normal_(0.0, 0.2)
                is_pad.copy_(torch.tensor(pmask, dtype=torch.bool, device=device))

                valid_sel = slice(None) if not valid_rows_env else (~is_pad)
                dist.barrier(group=tp_group.cpu_group)
                g_dsa_a1_ser.replay()
                torch.cuda.synchronize()
                dsa_snap = (
                    d_ds.clone(),
                    g_ds.clone(),
                    wqb_ds.clone(),
                    ns_ds[valid_sel].clone(),
                    o1_ds[valid_sel].clone(),
                    rout_ds.clone(),
                    lar_ds.clone(),
                )
                dist.barrier(group=tp_group.cpu_group)
                g_dsa_a1_ser.replay()
                torch.cuda.synchronize()
                d_dss, det_dss = _diff_named_tensors(
                    list(
                        zip(
                            ("d", "g", "wqb", "ns", "o1", "rout", "lar"),
                            dsa_snap,
                            (d_ds, g_ds, wqb_ds, ns_ds[valid_sel], o1_ds[valid_sel], rout_ds, lar_ds),
                        )
                    )
                )
                dsa_mode_diffs["ser_ser"] += d_dss
                if d_dss > 0:
                    dsa_mode_notes["ser_ser"].append(f"{case_name}({','.join(det_dss)})")

                dist.barrier(group=tp_group.cpu_group)
                g_dsa_a1_ovl.replay()
                torch.cuda.synchronize()
                d_db, det_db = _diff_named_tensors(
                    list(
                        zip(
                            ("d", "g", "wqb", "ns", "o1", "rout", "lar"),
                            dsa_snap,
                            (d_do, g_do, wqb_do, ns_do[valid_sel], o1_do[valid_sel], rout_do, lar_do),
                        )
                    )
                )
                dsa_mode_diffs["b_only"] += d_db
                if d_db > 0:
                    dsa_mode_notes["b_only"].append(f"{case_name}({','.join(det_db)})")

            # Gather per-rank diff counts & diagnostics across all ranks (no early assert!)
            local_report = {
                "rank": rank,
                "gdp_diffs": gdp_mode_diffs,
                "gdp_notes": gdp_mode_notes,
                "dsa_diffs": dsa_mode_diffs,
                "dsa_notes": dsa_mode_notes,
            }
            gathered_reports: list[dict[str, object]] = [None] * world  # type: ignore[list-item]
            dist.all_gather_object(gathered_reports, local_report, group=tp_group.cpu_group)

            for mode_key, label in (
                ("ser_ser", "GDP+MoE Serial vs Serial"),
                ("ab", "GDP+MoE A1 (a)+(b)"),
                ("a_only", "GDP+MoE A1 (a) [W2=0]"),
                ("b_only", "GDP+MoE A1 (b) [GDP=0]"),
            ):
                if gdp_mode_diffs[mode_key] != 0:
                    all_failures.append(
                        f"rank={rank} M={m} {label} diffs={gdp_mode_diffs[mode_key]}B "
                        f"[{' ; '.join(gdp_mode_notes[mode_key])}]"
                    )
            for mode_key, label in (
                ("ser_ser", "DSA+MoE Serial vs Serial"),
                ("b_only", "DSA+MoE A1 (b)"),
            ):
                if dsa_mode_diffs[mode_key] != 0:
                    all_failures.append(
                        f"rank={rank} M={m} {label} diffs={dsa_mode_diffs[mode_key]}B "
                        f"[{' ; '.join(dsa_mode_notes[mode_key])}]"
                    )

            # Steady-state interleaved timing across all modes (all rows valid)
            is_pad.zero_()
            timings = _time_graphs_interleaved_us(
                {
                    "gdp_ser": g_gdp_a1_ser,
                    "gdp_ab": g_gdp_a1_ab,
                    "gdp_a": g_gdp_a1_a,
                    "gdp_b": g_gdp_a1_b,
                    "dsa_ser": g_dsa_a1_ser,
                    "dsa_ovl": g_dsa_a1_ovl,
                },
                tp_group.cpu_group,
            )
            t_gdp_ser = timings["gdp_ser"]
            t_gdp_ab = timings["gdp_ab"]
            t_gdp_a = timings["gdp_a"]
            t_gdp_b = timings["gdp_b"]
            t_dsa_ser = timings["dsa_ser"]
            t_dsa_ovl = timings["dsa_ovl"]

            saved_by_m[m] = {
                "gdp_ab": t_gdp_ser - t_gdp_ab,
                "gdp_a": t_gdp_ser - t_gdp_a,
                "gdp_b": t_gdp_ser - t_gdp_b,
                "dsa_b": t_dsa_ser - t_dsa_ovl,
            }
            if rank == 0:
                n_rep = len(dyn_cases)
                rows_to_print = [
                    ("GDP+MoE Serial vs Serial", t_gdp_ser, t_gdp_ser, "gdp", "ser_ser"),
                    ("GDP+MoE A1 (a)+(b)", t_gdp_ser, t_gdp_ab, "gdp", "ab"),
                    ("GDP+MoE A1 (a) [W2=0]", t_gdp_ser, t_gdp_a, "gdp", "a_only"),
                    ("GDP+MoE A1 (b) [GDP=0]", t_gdp_ser, t_gdp_b, "gdp", "b_only"),
                    ("DSA+MoE Serial vs Serial", t_dsa_ser, t_dsa_ser, "dsa", "ser_ser"),
                    ("DSA+MoE A1 (b)", t_dsa_ser, t_dsa_ovl, "dsa", "b_only"),
                ]
                for lbl, t_base, t_mode, fam, mk_key in rows_to_print:
                    per_r = [
                        int(rep[f"{fam}_diffs"][mk_key])  # type: ignore[index]
                        for rep in gathered_reports
                    ]
                    max_d = max(per_r)
                    print(
                        f"{lbl:32s} {m:2d} | {t_base:9.1f}u {t_mode:9.1f}u "
                        f"{t_base - t_mode:+8.1f}u | {n_rep:7d} {max_d:10d}"
                    )
                    if max_d > 0:
                        for rep in gathered_reports:
                            rd = int(rep[f"{fam}_diffs"][mk_key])  # type: ignore[index]
                            if rd > 0:
                                notes = rep[f"{fam}_notes"][mk_key]  # type: ignore[index]
                                print(
                                    f"    [DIFF] rank={rep['rank']} M={m} {lbl}: "
                                    f"{rd}B :: {' ; '.join(notes)}"
                                )

            # Free CUDA graphs between M values to keep graph pool memory bounded.
            del (
                g_gdp_a1_ser,
                g_gdp_a1_ab,
                g_gdp_a1_a,
                g_gdp_a1_b,
                g_dsa_a1_ser,
                g_dsa_a1_ovl,
            )

        if rank == 0:
            print("")
            for m_proj in (5, 6, 8, 12, 18, 24):
                if m_proj in saved_by_m:
                    s = saved_by_m[m_proj]
                    proj_default = 24.0 * s["gdp_ab"]
                    proj_ab_all = 24.0 * s["gdp_ab"] + 12.0 * s["dsa_b"]
                    proj_a = 24.0 * s["gdp_a"]
                    proj_b = 24.0 * s["gdp_b"] + 12.0 * s["dsa_b"]
                    print(
                        f"Projected 36-MoE-layer saving at M={m_proj:2d}: "
                        f"default(GDP ab, DSA off)={proj_default:+7.1f} us, "
                        f"all(a)+(b)={proj_ab_all:+7.1f} us, "
                        f"(a)={proj_a:+7.1f} us, (b)={proj_b:+7.1f} us"
                    )

        all_rank_failures: list[list[str]] = [None] * world  # type: ignore[list-item]
        dist.all_gather_object(all_rank_failures, all_failures, group=tp_group.cpu_group)
        flat_failures = [msg for sub in all_rank_failures for msg in sub]
        dist.barrier(group=tp_group.cpu_group)
        if flat_failures:
            if rank == 0:
                print(
                    f"\n[FAIL] {len(flat_failures)} failure(s) collected across "
                    f"M={list(a1_m_list)} and all modes:"
                )
                for msg in flat_failures:
                    print(f"  - {msg}")
            destroy_model_parallel()
            destroy_distributed_environment()
            raise AssertionError(
                f"{len(flat_failures)} A1 exactness failure(s) across M={list(a1_m_list)}; "
                f"first={flat_failures[0]}"
            )
        if rank == 0:
            print("\nALL 8-RANK SPLIT AG + SPLIT MIXER WR + REAL SERVER-PATH A1 SCHEDULE TESTS PASSED!")
        destroy_model_parallel()
        destroy_distributed_environment()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate-1gpu", action="store_true")
    args = parser.parse_args()

    test_default_flag_off()
    if args.simulate_1gpu or int(os.environ.get("WORLD_SIZE", "1")) <= 1:
        if not torch.cuda.is_available():
            print("No CUDA GPU available; skipping GPU simulation.")
            return
        test_simulate_1gpu(torch.device("cuda", torch.cuda.current_device()))
        print("\nALL 1-GPU SPLIT AG + SPLIT MIXER WR OVERLAP TESTS PASSED!")
    else:
        test_distributed_hw()


if __name__ == "__main__":
    main()
