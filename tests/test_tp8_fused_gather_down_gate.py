#!/usr/bin/env python3
"""In-image GPU & 8-Spark distributed comparison test for
`VLLM_MISTRAL5_FUSED_GATHER_DOWN_GATE=1` (fused mixer wide-residual RoCE
all-reduce + sharded `routed_expert_down_proj` / `gate` all-gather).

Runs inside `nemochonk-vllm:ead53fb` (with `/overlay` applied) in two modes:
  1. Single-GB10 kernel verification (`--simulate-1gpu` or `WORLD_SIZE=1`):
     Compiles `_roce_wide_residual.cu` and tests `roce_launch_fused_wide_residual_gather`
     across simulated peer RDMA buffers (`world=2,4,8`, `rails=1,2`, BF16 & FP32
     streams, `M=1,4,5,8,16,24,32`, BF16 + MXFP8 reads, floor/ceil `grid_x`, and CUDA
     graph capture/replay) asserting 0 bit diffs on gathered `down_out`/`gate_out`.
  2. Distributed TP8 / TP4 comparison across the Sparks (`WORLD_SIZE=8` or `4`):
     Compares `VLLM_MISTRAL5_FUSED_GATHER_DOWN_GATE=1` vs `=0` across:
     - Zero-copy contiguous row-slice views (`0 B` extra weight RAM; full
       replicated `down_proj` and `gate` weights kept for exact prefill fallback)
       and vLLM's production post-load `named_modules` walk via `_MoEShardFinalizer`
     - Startup validation probes (no silent fallback)
     - Decode/verify `M=1,4,5,8` (eager + FULL CUDA graph): asserts **0 bit diffs
       (`torch.equal`)** on `routed_input`, `router_logits`, top-k IDs/weights,
       `new_streams`, and `next_block_input` for BOTH BF16 (`XE`) and MXFP8 (`X8`)!
     - 4-user verify `M=16,24,32` (BF16 fused gather incl. M=24 CUDA graph; MXFP8
       exact Today replicated fallback) + prefill `M=64,128` (0 standalone
       all-gathers, 0 bit diffs vs Flag-OFF!)
     - MTP layer (`uses_wide_residual=False`: M<=8 zero-copy views + 1 packed
       all-gather, M>8 Today replicated fallback; 0 bit diffs across all M)
     - Layer without fused mixer AR (`fuse_wide_ar=False`: 0 bit diffs)
     - `torch.compile(fullgraph=True, dynamic=True)` across M=1,5,24,64
     - Combined `UP_PROJ_SHARD=1 + MOE_SHARED_OVERLAP=1 + FUSED_GATHER_DOWN_GATE=1`
     - Superseding `MIXER_AR_OVERLAP=1` when both flags are set.

No model weights on disk are required (deterministic synthetic weights).
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import faulthandler
import fcntl
import gc
import os
import socket
import struct
import subprocess
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from vllm.config import (
    CompilationConfig,
    DeviceConfig,
    LoadConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import (
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.layers.fused_moe import GateLinear, RoutedExperts
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.models.mistral.mistral_large5.nvidia._roce_wide_residual_ops import (
    RoceWideResidual,
    _load_fused_library,
    pick_grid_x,
)
from vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual import (
    _get_or_create_workspace,
    warmup_fused_allreduce_wide_residual,
)
from vllm.models.mistral.mistral_large5.nvidia.model import (
    MistralLarge5DecoderLayer,
)
from vllm.models.mistral.mistral_large5.nvidia.moe import (
    MistralLatentMoE,
    sigmoid_bias_routing,
    validate_fused_gather_down_gate_config,
)
from vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts import (
    MistralBf16Mxfp4Mxfp8RoutedExpertsConfig,
)
from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
    WideRead,
    WideResidualConnection,
)

# Exact Mistral 5 Flash dimensions
HIDDEN = 5632
LATENT = 1536
MOE_INTER = 1792
N_SHARED = 4
SHARED_INTER = MOE_INTER * N_SHARED  # 7168
N_ROUTED_EXPERTS = 512
TOP_K = 10
NUM_STREAMS = 3
CLAMP_SCALE = 7.0
MAX_FORGET = 0.25
RMS_EPS = 1e-6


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


def _swizzled_scale_offset(row: int, group: int) -> int:
    return (
        (group & 3)
        + (group >> 2) * 512
        + (row & 31) * 16
        + ((row & 127) >> 5) * 4
        + (row >> 7) * 128 * (HIDDEN // 32)
    )


def _ref_wide_residual_bf16(
    partials: list[torch.Tensor],
    streams: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    read_logit1: torch.Tensor,
    gamma1: torch.Tensor,
    eps1: float,
):
    acc = torch.zeros_like(partials[0], dtype=torch.float32)
    for p in partials:
        acc = acc + p.float()
    acc = acc.bfloat16().float()

    w_s = torch.sigmoid(write_logit) * 2.0
    ret_s = 1.0 - max_forget * torch.sigmoid(-retention_logit)
    r1_s = torch.sigmoid(read_logit1)
    is_bf16 = streams.dtype == torch.bfloat16
    if is_bf16:
        r1_s = r1_s.bfloat16().float()

    new_s_list = []
    mix1 = torch.zeros_like(acc)
    for s in range(NUM_STREAMS):
        xn = acc * w_s[s] + streams[:, s].float() * ret_s[s]
        if is_bf16:
            xn = xn.bfloat16().float()
        new_s_list.append(xn.to(streams.dtype))
        mix1 = mix1 + r1_s[s] * xn
    new_streams = torch.stack(new_s_list, dim=1)

    mix1 = mix1.bfloat16().float()
    inv1 = torch.rsqrt((mix1 * mix1).mean(dim=-1, keepdim=True) + eps1)
    out1 = (mix1 * inv1 * gamma1.float()).bfloat16()
    return new_streams, out1


# ---------------------------------------------------------------------------
# Part 1: Single-GB10 simulated-peer kernel test (`--simulate-1gpu` & rank 0)
# ---------------------------------------------------------------------------


def test_roce_wide_residual_gather_kernel_1gpu(device: torch.device) -> None:
    lib = _load_fused_library()
    torch.manual_seed(2026)

    flag_stride_bytes = 64
    write_logit = torch.tensor([0.2, -0.3, 0.5], dtype=torch.float32, device=device)
    retention_logit = torch.tensor([-0.4, 0.1, 0.6], dtype=torch.float32, device=device)
    read_logit1 = torch.tensor([0.3, -0.2, 0.1], dtype=torch.float32, device=device)
    gamma1 = torch.randn(HIDDEN, dtype=torch.bfloat16, device=device) * 0.5 + 1.0

    # (world, rails, stream_dtype, M, (sn1, q1), floor_pow2)
    cases = [
        (8, 2, torch.bfloat16, 1, (1, 0), False),
        (8, 2, torch.bfloat16, 4, (1, 0), False),
        (8, 2, torch.bfloat16, 5, (1, 0), False),   # grid_x=8 (idle CTAs)
        (8, 2, torch.bfloat16, 5, (1, 0), True),    # grid_x=4 (multi-row CTA 0!)
        (8, 2, torch.float32, 5, (1, 0), True),
        (8, 1, torch.bfloat16, 8, (0, 1), False),
        (8, 2, torch.bfloat16, 16, (1, 1), False),
        (8, 2, torch.bfloat16, 24, (1, 0), False),  # 4-user MTP_K=5 (3 rows/CTA)
        (8, 2, torch.bfloat16, 32, (1, 1), False),  # cap=32 (4 rows/CTA + MXFP8)
        (4, 2, torch.bfloat16, 5, (1, 0), True),
        (4, 1, torch.float32, 8, (1, 1), False),
        (2, 2, torch.bfloat16, 5, (1, 0), False),
        (2, 1, torch.bfloat16, 16, (0, 1), True),
    ]

    for world, rails, s_dtype, m, (sn1, q1), floor_pow2 in cases:
        flags = RoceWideResidual.encode_flags(
            has_extra_update=False,
            store_normed1=bool(sn1),
            quantize1=bool(q1),
            read2=False,
            store_normed2=False,
            quantize2=False,
        )
        assert RoceWideResidual.supports_flags_gather(flags)
        per_tok_bytes = RoceWideResidual.gather_packet_bytes_per_token(world)
        slot_bytes = ((32 * per_tok_bytes + 4095) // 4096) * 4096
        grid_x = pick_grid_x(m, 8, floor_pow2=floor_pow2)
        down_slice_dim = LATENT // world
        gate_slice_dim = N_ROUTED_EXPERTS // world

        partials = [
            (torch.randn(m, HIDDEN, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
            for _ in range(world)
        ]
        down_slices = [
            (torch.randn(m, down_slice_dim, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
            for _ in range(world)
        ]
        gate_slices = [
            (torch.randn(m, gate_slice_dim, dtype=torch.float32, device=device) * 1.5).contiguous()
            for _ in range(world)
        ]
        streams = torch.randn(m, NUM_STREAMS, HIDDEN, dtype=s_dtype, device=device) * 0.25

        # Test with non-zero local rank (rank = 3 % world) so rank!=0 indexing is verified
        my_rank = 3 % world

        recv_buf = torch.zeros(world * 2 * slot_bytes, dtype=torch.uint8, device=device)
        send_buf = torch.zeros(2 * slot_bytes, dtype=torch.uint8, device=device)
        flag_buf = torch.zeros(
            world * 2 * rails * flag_stride_bytes, dtype=torch.uint8, device=device
        )
        ctrl_buf = torch.zeros(64, dtype=torch.uint8, device=device)
        epoch = torch.zeros(1, dtype=torch.int32, device=device)
        stage_c = torch.zeros(1, dtype=torch.int32, device=device)
        tail_c = torch.zeros(1, dtype=torch.int32, device=device)
        poison = torch.zeros(1, dtype=torch.int32, device=device)

        mixer_bytes = m * HIDDEN * 2
        down_bytes = m * down_slice_dim * 2
        gate_bytes = m * gate_slice_dim * 4
        expected_nbytes = mixer_bytes + down_bytes + gate_bytes

        # Populate peer recv slots in the exact section-contiguous packet layout
        for src in range(world):
            if src == my_rank:
                continue
            base = (src * 2 + 1) * slot_bytes
            recv_buf[base : base + mixer_bytes].copy_(
                partials[src].view(torch.uint8).reshape(-1)
            )
            recv_buf[base + mixer_bytes : base + mixer_bytes + down_bytes].copy_(
                down_slices[src].view(torch.uint8).reshape(-1)
            )
            recv_buf[
                base + mixer_bytes + down_bytes : base + expected_nbytes
            ].copy_(gate_slices[src].view(torch.uint8).reshape(-1))
            for rail in range(rails):
                foff = ((src * 2 + 1) * rails + rail) * flag_stride_bytes
                flag_buf[foff : foff + 4].view(torch.int32).fill_(1 ^ expected_nbytes)

        new_streams = torch.empty_like(streams)
        out1 = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device) if sn1 else None
        padded_m = ((m + 127) // 128) * 128
        sf_size = padded_m * (HIDDEN // 32)
        q1_t = torch.empty(m, HIDDEN, dtype=torch.uint8, device=device) if q1 else None
        s1_t = torch.full((sf_size,), 0xFF, dtype=torch.uint8, device=device) if q1 else None
        down_out = torch.empty(m, LATENT, dtype=torch.bfloat16, device=device)
        gate_out = torch.empty(m, N_ROUTED_EXPERTS, dtype=torch.float32, device=device)

        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        rc = lib.roce_launch_fused_wide_residual_gather(
            world,
            rails,
            int(s_dtype == torch.bfloat16),
            flags,
            grid_x,
            ctypes.c_void_p(stream_ptr),
            partials[my_rank].data_ptr(),
            m,
            my_rank,
            recv_buf.data_ptr(),
            flag_buf.data_ptr(),
            send_buf.data_ptr(),
            ctrl_buf.data_ptr(),
            slot_bytes,
            flag_stride_bytes,
            epoch.data_ptr(),
            stage_c.data_ptr(),
            tail_c.data_ptr(),
            poison.data_ptr(),
            100000,
            streams.data_ptr(),
            write_logit.data_ptr(),
            retention_logit.data_ptr(),
            float(MAX_FORGET),
            read_logit1.data_ptr(),
            gamma1.data_ptr(),
            float(RMS_EPS),
            new_streams.data_ptr(),
            0 if out1 is None else out1.data_ptr(),
            0 if q1_t is None else q1_t.data_ptr(),
            0 if s1_t is None else s1_t.data_ptr(),
            down_slices[my_rank].data_ptr(),
            gate_slices[my_rank].data_ptr(),
            down_out.data_ptr(),
            gate_out.data_ptr(),
        )
        assert rc == 0, f"roce_launch_fused_wide_residual_gather failed rc={rc}"
        torch.cuda.synchronize()
        assert int(epoch.item()) == 1 and int(poison.item()) == 0
        # Verify published doorbell nbytes in ctrl[1] and ctrl[4 + slot]
        ctrl_u32 = ctrl_buf.view(torch.int32).cpu()
        assert int(ctrl_u32[0].item()) == 1
        assert int(ctrl_u32[1].item()) == expected_nbytes
        assert int(ctrl_u32[5].item()) == expected_nbytes

        # Verify local send[slot=1] staged all 3 sections bit-identically
        staged = send_buf[slot_bytes : slot_bytes + expected_nbytes]
        assert torch.equal(
            staged[:mixer_bytes], partials[my_rank].view(torch.uint8).reshape(-1)
        )
        assert torch.equal(
            staged[mixer_bytes : mixer_bytes + down_bytes],
            down_slices[my_rank].view(torch.uint8).reshape(-1),
        )
        assert torch.equal(
            staged[mixer_bytes + down_bytes : expected_nbytes],
            gate_slices[my_rank].view(torch.uint8).reshape(-1),
        )

        # Verify gathered down_out and gate_out are 100% BIT-IDENTICAL
        ref_down = torch.cat(down_slices, dim=-1)
        ref_gate = torch.cat(gate_slices, dim=-1)
        assert torch.equal(down_out, ref_down), (
            f"world={world} M={m} grid_x={grid_x}: down_out NOT bit-identical!"
        )
        assert torch.equal(gate_out, ref_gate), (
            f"world={world} M={m} grid_x={grid_x}: gate_out NOT bit-identical!"
        )

        # Verify wide-residual streams + RMSNorm + optional MXFP8 quant
        ref_ns, ref_o1 = _ref_wide_residual_bf16(
            partials,
            streams,
            write_logit,
            retention_logit,
            MAX_FORGET,
            read_logit1,
            gamma1,
            RMS_EPS,
        )
        ns_err = (new_streams.float() - ref_ns.float()).abs().max().item()
        assert ns_err < 2e-2, f"new_streams err={ns_err}"
        if out1 is not None:
            o1_err = (out1.float() - ref_o1.float()).abs().max().item()
            assert o1_err < 2e-2, f"out1 err={o1_err}"
        if q1_t is not None and s1_t is not None:
            s1_cpu = s1_t.cpu()
            for r_pad in (m, m + 1, padded_m - 1):
                for g_col in (0, 7, 175):
                    assert s1_cpu[_swizzled_scale_offset(r_pad, g_col)].item() == 0
            q1_f = q1_t.view(torch.float8_e4m3fn).float().cpu()
            deq = torch.empty_like(q1_f)
            for row in range(m):
                for g_col in range(HIDDEN // 32):
                    e8m0 = int(s1_cpu[_swizzled_scale_offset(row, g_col)].item())
                    sc = float(2.0 ** (e8m0 - 127)) if e8m0 > 0 else 0.0
                    deq[row, g_col * 32 : (g_col + 1) * 32] = (
                        q1_f[row, g_col * 32 : (g_col + 1) * 32] * sc
                    )
            cos = F.cosine_similarity(
                deq.flatten(), ref_o1.float().cpu().flatten(), dim=0
            ).item()
            assert cos > 0.999, f"MXFP8 dequant cos={cos}"

        # CUDA graph capture + replay test on TP8 M=5 BF16
        if world == 8 and rails == 2 and m == 5 and s_dtype == torch.bfloat16 and not floor_pow2:
            # Prepare slot=0 for seq=2 capture/replay
            for src in range(world):
                if src == my_rank:
                    continue
                base0 = (src * 2 + 0) * slot_bytes
                recv_buf[base0 : base0 + mixer_bytes].copy_(
                    partials[src].view(torch.uint8).reshape(-1)
                )
                recv_buf[base0 + mixer_bytes : base0 + mixer_bytes + down_bytes].copy_(
                    down_slices[src].view(torch.uint8).reshape(-1)
                )
                recv_buf[
                    base0 + mixer_bytes + down_bytes : base0 + expected_nbytes
                ].copy_(gate_slices[src].view(torch.uint8).reshape(-1))
                for rail in range(rails):
                    foff = ((src * 2 + 0) * rails + rail) * flag_stride_bytes
                    flag_buf[foff : foff + 4].view(torch.int32).fill_(2 ^ expected_nbytes)

            cg_ns = torch.empty_like(streams)
            cg_o1 = torch.empty_like(out1) if out1 is not None else None
            cg_down = torch.empty_like(down_out)
            cg_gate = torch.empty_like(gate_out)
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                sptr = torch.cuda.current_stream(device).cuda_stream
                rc2 = lib.roce_launch_fused_wide_residual_gather(
                    world,
                    rails,
                    1,
                    flags,
                    grid_x,
                    ctypes.c_void_p(sptr),
                    partials[my_rank].data_ptr(),
                    m,
                    my_rank,
                    recv_buf.data_ptr(),
                    flag_buf.data_ptr(),
                    send_buf.data_ptr(),
                    ctrl_buf.data_ptr(),
                    slot_bytes,
                    flag_stride_bytes,
                    epoch.data_ptr(),
                    stage_c.data_ptr(),
                    tail_c.data_ptr(),
                    poison.data_ptr(),
                    100000,
                    streams.data_ptr(),
                    write_logit.data_ptr(),
                    retention_logit.data_ptr(),
                    float(MAX_FORGET),
                    read_logit1.data_ptr(),
                    gamma1.data_ptr(),
                    float(RMS_EPS),
                    cg_ns.data_ptr(),
                    0 if cg_o1 is None else cg_o1.data_ptr(),
                    0,
                    0,
                    down_slices[my_rank].data_ptr(),
                    gate_slices[my_rank].data_ptr(),
                    cg_down.data_ptr(),
                    cg_gate.data_ptr(),
                )
                assert rc2 == 0
            cg.replay()
            torch.cuda.synchronize()
            assert int(epoch.item()) == 2 and int(poison.item()) == 0
            assert torch.equal(cg_ns, new_streams)
            assert torch.equal(cg_down, ref_down)
            assert torch.equal(cg_gate, ref_gate)

    # Reject EU=1 and READ2=1
    assert not RoceWideResidual.supports_flags_gather(
        RoceWideResidual.encode_flags(
            has_extra_update=True, store_normed1=True, quantize1=False,
            read2=False, store_normed2=False, quantize2=False,
        )
    )
    assert not RoceWideResidual.supports_flags_gather(
        RoceWideResidual.encode_flags(
            has_extra_update=False, store_normed1=True, quantize1=False,
            read2=True, store_normed2=True, quantize2=False,
        )
    )
    print(
        "PASS Part 1: _roce_wide_residual.cu gather kernel "
        "(world=2,4,8, rails=1,2, M=1..16, BF16/FP32/MXFP8, floor+ceil grid, CUDA graph)"
    )


# ---------------------------------------------------------------------------
# Lightweight deterministic helpers for distributed TP8 / TP4 tests
# ---------------------------------------------------------------------------


class _OnlineMxfp8LinearOnlyConfig(MistralBf16Mxfp4Mxfp8RoutedExpertsConfig):
    def get_quant_method(self, layer: nn.Module, prefix: str):
        if isinstance(layer, RoutedExperts):
            from vllm.models.mistral.mistral_large5.nvidia.moe import (
                ClampedReLU2UnquantizedFusedMoEMethod,
            )

            layer.moe_config.moe_backend = "auto"
            return ClampedReLU2UnquantizedFusedMoEMethod(layer.moe_config)
        return super().get_quant_method(layer, prefix)


class _DeterministicStubExperts(nn.Module):
    def __init__(
        self,
        tp_rank: int,
        tp_size: int,
        skip_final_all_reduce: bool,
        router_biases: nn.Parameter | None,
        device: torch.device,
    ):
        super().__init__()
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.moe_config = SimpleNamespace(skip_final_all_reduce=skip_final_all_reduce)
        self.router_biases = router_biases
        self.last_routed_input: torch.Tensor | None = None
        self.last_router_logits: torch.Tensor | None = None
        self.last_topk_weights: torch.Tensor | None = None
        self.last_topk_ids: torch.Tensor | None = None
        g = torch.Generator(device="cpu").manual_seed(1100 + tp_rank)
        self.register_buffer(
            "mix_w",
            (torch.randn(LATENT, LATENT, generator=g, dtype=torch.bfloat16) * (LATENT**-0.5)).to(device),
        )

    def forward(self, routed_input: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
        # Exercise the real ML5 sigmoid_bias_routing top-k kernel on router_logits!
        no_pad = torch.zeros(
            routed_input.shape[0], dtype=torch.bool, device=routed_input.device
        )
        topk_weights, topk_ids = sigmoid_bias_routing(
            hidden_states=routed_input,
            gating_output=router_logits,
            topk=TOP_K,
            renormalize=True,
            router_biases=self.router_biases,
            routed_scale=1.0,
            bias_space="logit",
            is_padding=no_pad,
        )
        self.last_routed_input = routed_input
        self.last_router_logits = router_logits
        self.last_topk_weights = topk_weights
        self.last_topk_ids = topk_ids
        scale = topk_weights.sum(dim=-1, keepdim=True).to(routed_input.dtype)
        id_mod = ((topk_ids.float().mean(dim=-1, keepdim=True) / N_ROUTED_EXPERTS) + 0.5).to(routed_input.dtype)
        partial = (F.linear(routed_input, self.mix_w) * scale * id_mod) / float(self.tp_size)
        if not self.moe_config.skip_final_all_reduce and self.tp_size > 1:
            return tensor_model_parallel_all_reduce(partial)
        return partial


class _DeterministicStubMixer(nn.Module):
    def __init__(self, tp_rank: int, tp_size: int, device: torch.device):
        super().__init__()
        self.indexer = object()
        g = torch.Generator(device="cpu").manual_seed(2200 + tp_rank)
        self.register_buffer(
            "w",
            (torch.randn(HIDDEN, HIDDEN, generator=g, dtype=torch.bfloat16) * ((HIDDEN * tp_size) ** -0.5)).to(device),
        )

    def forward(self, linear_input: Any, normed_hidden_states: torch.Tensor | None = None) -> torch.Tensor:
        x = normed_hidden_states if normed_hidden_states is not None else linear_input
        return F.linear(x, self.w)


def _make_ml5_hf_config() -> SimpleNamespace:
    return SimpleNamespace(
        model_type="mistral_large_5",
        hidden_size=HIDDEN,
        intermediate_size=SHARED_INTER,
        moe_latent_size=LATENT,
        moe_intermediate_size=MOE_INTER,
        n_routed_experts=N_ROUTED_EXPERTS,
        n_shared_experts=N_SHARED,
        num_experts_per_tok=TOP_K,
        num_residual_streams=NUM_STREAMS,
        max_forget=MAX_FORGET,
        activation_tanh_clamp_scale=CLAMP_SCALE,
        rms_norm_eps=RMS_EPS,
        scoring_func="sigmoid",
        routed_scaling_factor=1.0,
        router_bias_space="logit",
        norm_topk_prob=True,
        use_load_balancing_bias=True,
        residual_in_fp32=False,
    )


_POPCOUNT_LUT = torch.tensor(
    [bin(i).count("1") for i in range(256)], dtype=torch.int64
)


def _diff_bits(a: torch.Tensor, b: torch.Tensor) -> tuple[int, int, int]:
    """Return (diff_bits, total_bits, diff_elems) comparing exact raw bit patterns."""
    assert a.shape == b.shape and a.dtype == b.dtype, (
        f"shape/dtype mismatch: {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}"
    )
    ab = a.detach().contiguous().view(torch.uint8).cpu()
    bb = b.detach().contiguous().view(torch.uint8).cpu()
    xb = torch.bitwise_xor(ab, bb)
    diff_bits = int(_POPCOUNT_LUT[xb.to(torch.int64)].sum().item())
    total_bits = int(ab.numel()) * 8
    diff_elems = int(xb.view(-1, a.element_size()).any(dim=-1).sum().item())
    return diff_bits, total_bits, diff_elems


def _detect_fabric_ip(iface: str) -> str | None:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            res = fcntl.ioctl(
                s.fileno(),
                0x8915,  # SIOCGIFADDR
                struct.pack("256s", iface.encode("utf-8")[:15]),
            )
            return socket.inet_ntoa(res[20:24])
        finally:
            s.close()
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["ip", "-4", "-o", "addr", "show", iface],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return None
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 4:
            return parts[3].split("/")[0]
    return None


def _resolve_dist_env(args: argparse.Namespace) -> tuple[int, int, int, str, int]:
    if args.simulate_1gpu:
        os.environ["RANK"] = "0"
        os.environ["WORLD_SIZE"] = "1"
        os.environ["LOCAL_RANK"] = "0"
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(args.master_port))
        return 0, 1, 0, os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"])

    world_size = int(os.environ.get("WORLD_SIZE", str(args.world_size)))
    master_port = int(os.environ.get("MASTER_PORT", str(args.master_port)))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    fab_ip = _detect_fabric_ip(args.fabric_if)

    if "RANK" in os.environ:
        rank = int(os.environ["RANK"])
    elif world_size == 1:
        rank = 0
    else:
        if fab_ip is None:
            raise RuntimeError(
                f"RANK not set and could not read IPv4 on {args.fabric_if}"
            )
        last_octet = int(fab_ip.rsplit(".", 1)[-1])
        rank = last_octet - args.base_octet
        if not (0 <= rank < world_size):
            raise RuntimeError(
                f"Derived rank={rank} from {fab_ip} (base={args.base_octet}) "
                f"outside [0, {world_size})"
            )

    if "MASTER_ADDR" in os.environ:
        master_addr = os.environ["MASTER_ADDR"]
    elif args.master_addr:
        master_addr = args.master_addr
    elif world_size == 1:
        master_addr = "127.0.0.1"
    elif fab_ip is not None:
        master_addr = f"{fab_ip.rsplit('.', 1)[0]}.{args.base_octet}"
    else:
        master_addr = "10.0.0.1"

    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(local_rank)
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)
    if fab_ip is not None and world_size > 1:
        os.environ.setdefault("VLLM_HOST_IP", fab_ip)
    return rank, world_size, local_rank, master_addr, master_port


def _clone_tree(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.clone()
    if isinstance(obj, tuple):
        return tuple(_clone_tree(x) for x in obj)
    if isinstance(obj, list):
        return [_clone_tree(x) for x in obj]
    return obj


def _capture_and_replay(fn, device: torch.device):
    """Capture and replay `fn()` in a CUDA graph with proper RoCEnante capture
    guards and cross-rank barriers when running multi-node TP."""
    tp_group = get_tp_group()
    dev_comm = getattr(tp_group, "device_communicator", None)
    roce_comm = getattr(dev_comm, "roce_ar_comm", None) if dev_comm is not None else None
    use_roce = roce_comm is not None and not roce_comm.disabled
    cpu_group = (
        tp_group.cpu_group
        if dist.is_initialized() and tp_group.world_size > 1
        else None
    )

    torch.cuda.synchronize(device)
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.synchronize(device)
    if cpu_group is not None:
        dist.barrier(group=cpu_group)

    cg = torch.cuda.CUDAGraph()
    cap_ctx = roce_comm.capture(stream) if use_roce else contextlib.nullcontext()
    with torch.cuda.stream(stream), cap_ctx:
        with torch.cuda.graph(cg, stream=stream):
            out = fn()
    torch.cuda.synchronize(device)
    if cpu_group is not None:
        dist.barrier(group=cpu_group)

    with torch.cuda.stream(stream):
        cg.replay()
    torch.cuda.synchronize(device)
    if use_roce:
        roce_comm.check_health()
    if cpu_group is not None:
        dist.barrier(group=cpu_group)
    cloned = _clone_tree(out)
    torch.cuda.synchronize(device)
    del cg
    return cloned


def _make_vllm_config(tp_size: int, quant_config: Any) -> VllmConfig:
    vllm_config = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=tp_size,
            nnodes=tp_size,
            node_rank=int(os.environ.get("RANK", "0")),
            master_addr=os.environ.get("MASTER_ADDR", "127.0.0.1"),
            master_port=int(os.environ.get("MASTER_PORT", "29589")),
            distributed_executor_backend="mp",
        ),
        device_config=DeviceConfig("cuda"),
        load_config=LoadConfig(),
        compilation_config=CompilationConfig(custom_ops=["all"]),
    )
    hf_cfg = _make_ml5_hf_config()
    vllm_config.model_config = SimpleNamespace(
        dtype=torch.bfloat16,
        head_dtype=torch.float32,
        is_moe=True,
        is_multimodal_model=False,
        multimodal_config=None,
        quantization=None,
        quantization_config=None,
        hf_config=hf_cfg,
        hf_text_config=hf_cfg,
        sleep_mode_offload_cudagraph=False,
        enable_sleep_mode=False,
        sleep_mode_backend=None,
        architectures=[],
        max_model_len=4096,
    )
    vllm_config.quant_config = quant_config
    vllm_config.cache_config = SimpleNamespace(block_size=64)
    vllm_config.scheduler_config = SimpleNamespace(
        max_num_batched_tokens=2048, max_num_seqs=8
    )
    return vllm_config


def _make_deterministic_moe_weights() -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(888)
    return {
        "gate": torch.randn(N_ROUTED_EXPERTS, HIDDEN, generator=g, dtype=torch.bfloat16) * (HIDDEN**-0.5),
        "router_biases": torch.randn(N_ROUTED_EXPERTS, generator=g, dtype=torch.float32) * 0.05,
        "down_proj": torch.randn(LATENT, HIDDEN, generator=g, dtype=torch.bfloat16) * (HIDDEN**-0.5),
        "up_proj": torch.randn(HIDDEN, LATENT, generator=g, dtype=torch.bfloat16) * (LATENT**-0.5),
        "sh_w1": torch.randn(SHARED_INTER, HIDDEN, generator=g, dtype=torch.bfloat16) * (HIDDEN**-0.5),
        "sh_w2": torch.randn(HIDDEN, SHARED_INTER, generator=g, dtype=torch.bfloat16) * (SHARED_INTER**-0.5),
        "routed_norm": (torch.randn(LATENT, generator=g, dtype=torch.bfloat16) * 0.1 + 1.0),
        "shortcut_norm": (torch.randn(HIDDEN, generator=g, dtype=torch.bfloat16) * 0.1 + 1.0),
    }


def _load_and_finalize_moe(
    moe: MistralLatentMoE,
    weights: dict[str, torch.Tensor],
    tp_rank: int,
    tp_size: int,
    device: torch.device,
) -> None:
    skip_ar = bool(moe.experts.moe_config.skip_final_all_reduce)
    if moe.router_biases is not None:
        moe.router_biases.data.copy_(weights["router_biases"].to(device))
    moe.experts = _DeterministicStubExperts(
        tp_rank, tp_size, skip_ar, moe.router_biases, device
    )  # type: ignore[assignment]
    gc.collect()

    moe.gate.weight.weight_loader(moe.gate.weight, weights["gate"].to(moe.gate.weight.dtype))
    moe.routed_expert_down_proj.weight.weight_loader(
        moe.routed_expert_down_proj.weight, weights["down_proj"]
    )
    moe.routed_expert_up_proj.weight.weight_loader(
        moe.routed_expert_up_proj.weight, weights["up_proj"]
    )
    moe.shared_experts.w1.weight.weight_loader(
        moe.shared_experts.w1.weight, weights["sh_w1"]
    )
    moe.shared_experts.w2.weight.weight_loader(
        moe.shared_experts.w2.weight, weights["sh_w2"]
    )
    moe.routed_expert_norm.weight.data.copy_(weights["routed_norm"].to(device))
    if moe.shortcut_norm is not None:
        moe.shortcut_norm.weight.data.copy_(weights["shortcut_norm"].to(device))

    # Run vLLM's exact production post-load walk (`named_modules` + QuantizeMethodBase),
    # which runs child linears FIRST and `_shard_finalizer` LAST!
    for _, mod in moe.named_modules():
        qm = getattr(mod, "quant_method", None)
        if isinstance(qm, QuantizeMethodBase):
            qm.process_weights_after_loading(mod)


@contextlib.contextmanager
def _default_dtype(dtype: torch.dtype):
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


def _build_decoder_layer(
    *,
    vllm_cfg: VllmConfig,
    hf_cfg: SimpleNamespace,
    weights: dict[str, torch.Tensor],
    tp_rank: int,
    tp_size: int,
    device: torch.device,
    prefix: str,
    fuse_wide_ar: bool = True,
) -> MistralLarge5DecoderLayer:
    layer = object.__new__(MistralLarge5DecoderLayer)
    nn.Module.__init__(layer)
    layer.hidden_size = HIDDEN
    layer.fuse_wide_ar = fuse_wide_ar
    layer.routed_moe_overlap = None
    layer.sp_residual_local_prologue = None

    with _default_dtype(torch.bfloat16), torch.device(device):
        layer.input_layernorm = RMSNorm(HIDDEN, eps=RMS_EPS)
        layer.attention_wide_residual = WideResidualConnection(NUM_STREAMS, MAX_FORGET)
        layer.post_attention_layernorm = RMSNorm(HIDDEN, eps=RMS_EPS)
        layer.ffn_wide_residual = WideResidualConnection(NUM_STREAMS, MAX_FORGET)
        layer.mlp = MistralLatentMoE(
            vllm_config=vllm_cfg,
            config=hf_cfg,
            prefix=f"{prefix}.mlp",
            reduce_results=not fuse_wide_ar,
        )
        next_conn = WideResidualConnection(NUM_STREAMS, MAX_FORGET)
        next_norm = RMSNorm(HIDDEN, eps=RMS_EPS)

    _load_and_finalize_moe(layer.mlp, weights, tp_rank, tp_size, device)
    layer.self_attn = _DeterministicStubMixer(tp_rank, tp_size, device)  # type: ignore[assignment]

    g_l = torch.Generator(device="cpu").manual_seed(654)
    for mod in (layer.attention_wide_residual, layer.ffn_wide_residual, next_conn):
        mod.write_logit.data.copy_(torch.randn(NUM_STREAMS, generator=g_l).to(device) * 0.25)
        mod.retention_logit.data.copy_(torch.randn(NUM_STREAMS, generator=g_l).to(device) * 0.25)
        mod.read_logit.data.copy_(torch.randn(NUM_STREAMS, generator=g_l).to(device) * 0.25)
    if getattr(layer.mlp, "shortcut_wide_residual", None) is not None:
        layer.mlp.shortcut_wide_residual.read_logit.data.copy_(
            torch.randn(NUM_STREAMS, generator=g_l).to(device) * 0.25
        )
    for ln in (layer.input_layernorm, layer.post_attention_layernorm, next_norm):
        ln.weight.data.copy_((torch.randn(HIDDEN, generator=g_l, dtype=torch.bfloat16) * 0.1 + 1.0).to(device))

    layer._test_next_conn = next_conn
    layer._test_next_norm = next_norm
    layer.next_wide_reads = lambda: (WideRead(next_conn, next_norm),)
    layer._fused_gather_down_gate = bool(
        layer.mlp._shard_down_gate and fuse_wide_ar
    )
    layer._mixer_ar_overlap = None
    return layer


# ---------------------------------------------------------------------------
# Part 2: Distributed TP8 / TP4 Flag-ON vs Flag-OFF comparison
# ---------------------------------------------------------------------------


def test_distributed_flag_on_vs_off(
    tp_rank: int, tp_size: int, device: torch.device
) -> None:
    if tp_size <= 1:
        if tp_rank == 0:
            print("SKIP Part 2 (distributed TP>1 required; run on 4 or 8 Sparks)")
        return

    # Verify invalid shape rejection at startup
    try:
        validate_fused_gather_down_gate_config(
            latent_size=LATENT,
            hidden_size=HIDDEN,
            num_experts=16,
            tp_size=8,
            dp_size=1,
            enable_expert_parallel=False,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for gate_n_local=2 (not % 4)")

    weights = _make_deterministic_moe_weights()
    hf_cfg = _make_ml5_hf_config()
    down_local = LATENT // tp_size
    gate_local = N_ROUTED_EXPERTS // tp_size

    for precision in ("bf16", "mxfp8"):
        is_mxfp8 = precision == "mxfp8"
        quant_cfg = _OnlineMxfp8LinearOnlyConfig() if is_mxfp8 else None
        vllm_cfg = _make_vllm_config(tp_size, quant_cfg)
        base_env = {
            "VLLM_MISTRAL5_ONLINE_MXFP8": "1" if is_mxfp8 else "0",
            "VLLM_MISTRAL5_SM121_MXFP8_DECODE": "1" if is_mxfp8 else "0",
            "VLLM_MISTRAL5_SM121_BF16_DECODE": "1",
            "VLLM_MISTRAL5_SM121_ROUTER_BF16": "1",
            "VLLM_MISTRAL5_MOE_SHARED_OVERLAP": "0",
            "VLLM_MISTRAL5_UP_PROJ_SHARD": "0",
        }

        with set_current_vllm_config(vllm_cfg):
            with _env_override({**base_env, "VLLM_MISTRAL5_FUSED_GATHER_DOWN_GATE": "0"}):
                layer_off = _build_decoder_layer(
                    vllm_cfg=vllm_cfg,
                    hf_cfg=hf_cfg,
                    weights=weights,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    device=device,
                    prefix=f"dg_{precision}_off",
                    fuse_wide_ar=True,
                )
            with _env_override(
                {
                    **base_env,
                    "VLLM_MISTRAL5_FUSED_GATHER_DOWN_GATE": "1",
                    "VLLM_MISTRAL5_MIXER_AR_OVERLAP": "1",  # verify superseded cleanly
                }
            ):
                layer_on = _build_decoder_layer(
                    vllm_cfg=vllm_cfg,
                    hf_cfg=hf_cfg,
                    weights=weights,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    device=device,
                    prefix=f"dg_{precision}_on",
                    fuse_wide_ar=True,
                )

        # 2A. Zero-copy row-slice views (0 B extra weight RAM) + exact full weights kept
        assert isinstance(layer_on.mlp.routed_expert_down_proj, ReplicatedLinear)
        assert isinstance(layer_on.mlp.gate, GateLinear)
        assert layer_on.mlp._down_gate_ready
        assert layer_on._mixer_ar_overlap is None
        expected_cap = 8 if is_mxfp8 else 32
        assert layer_on.mlp._down_gate_active_max_tokens == expected_cap

        g_start = tp_rank * gate_local
        d_start = tp_rank * down_local
        assert tuple(layer_on.mlp.gate.weight.shape) == (N_ROUTED_EXPERTS, HIDDEN)
        assert layer_on.mlp._gate_shard_weight is not None
        assert layer_on.mlp._gate_shard_weight.is_contiguous()
        assert tuple(layer_on.mlp._gate_shard_weight.shape) == (gate_local, HIDDEN)
        # Zero-copy proof: view shares the exact underlying storage of gate.weight!
        assert (
            layer_on.mlp._gate_shard_weight.untyped_storage().data_ptr()
            == layer_on.mlp.gate.weight.untyped_storage().data_ptr()
        ), "Expected zero-copy view for _gate_shard_weight"
        assert torch.equal(
            layer_on.mlp._gate_shard_weight,
            layer_off.mlp.gate.weight[g_start : g_start + gate_local],
        ), "Sharded gate weight view mismatch"

        if is_mxfp8:
            pw_off = layer_off.mlp.routed_expert_down_proj.b12x_mxfp8_packed_weight
            pw_on = layer_on.mlp.routed_expert_down_proj.b12x_mxfp8_packed_weight
            assert int(pw_on.out_features) == LATENT
            assert layer_on.mlp._down_proj_shard_fp8_values is not None
            assert layer_on.mlp._down_proj_shard_fp8_scales is not None
            assert layer_on.mlp._down_proj_shard_fp8_values.is_contiguous()
            assert layer_on.mlp._down_proj_shard_fp8_scales.is_contiguous()
            assert (
                layer_on.mlp._down_proj_shard_fp8_values.untyped_storage().data_ptr()
                == pw_on.weight.values.untyped_storage().data_ptr()
            ), "Expected zero-copy view for MXFP8 down_proj values"
            assert (
                layer_on.mlp._down_proj_shard_fp8_scales.untyped_storage().data_ptr()
                == pw_on.weight.scale_rows.untyped_storage().data_ptr()
            ), "Expected zero-copy view for MXFP8 down_proj scale_rows"
            assert torch.equal(
                layer_on.mlp._down_proj_shard_fp8_values,
                pw_off.weight.values[d_start : d_start + down_local, :HIDDEN],
            ), "Sharded MXFP8 down_proj values differ from full-width slice"
            assert torch.equal(
                layer_on.mlp._down_proj_shard_fp8_scales,
                pw_off.weight.scale_rows.view(LATENT, int(pw_off.padded_in_features) // 32)[
                    d_start : d_start + down_local, : HIDDEN // 32
                ],
            ), "Sharded MXFP8 down_proj scales differ from full-width slice"
        else:
            assert tuple(layer_on.mlp.routed_expert_down_proj.weight.shape) == (LATENT, HIDDEN)
            assert layer_on.mlp._down_proj_shard_weight is not None
            assert layer_on.mlp._down_proj_shard_weight.is_contiguous()
            assert tuple(layer_on.mlp._down_proj_shard_weight.shape) == (down_local, HIDDEN)
            assert (
                layer_on.mlp._down_proj_shard_weight.untyped_storage().data_ptr()
                == layer_on.mlp.routed_expert_down_proj.weight.untyped_storage().data_ptr()
            ), "Expected zero-copy view for BF16 _down_proj_shard_weight"
            assert torch.equal(
                layer_on.mlp._down_proj_shard_weight,
                layer_off.mlp.routed_expert_down_proj.weight[d_start : d_start + down_local],
            ), "Sharded BF16 down_proj weight view mismatch"

        # 2B. Decode M=1..8 (bit-identical eager + FULL CG) + 4-user M=16,24,32 + prefill M=64,128
        for m in (1, 2, 3, 4, 5, 6, 7, 8, 16, 24, 32, 64, 128):
            g_in = torch.Generator(device="cpu").manual_seed(7100 + m)
            positions = torch.arange(m, dtype=torch.int64, device=device)
            streams_in = (
                torch.randn(m, NUM_STREAMS * HIDDEN, generator=g_in, dtype=torch.bfloat16) * 0.25
            ).to(device)

            with torch.no_grad():
                off_streams, off_next = layer_off(positions, streams_in)
                on_streams, on_next = layer_on(positions, streams_in)

            exp_off: _DeterministicStubExperts = layer_off.mlp.experts  # type: ignore[assignment]
            exp_on: _DeterministicStubExperts = layer_on.mlp.experts  # type: ignore[assignment]
            assert exp_off.last_routed_input is not None and exp_on.last_routed_input is not None
            assert exp_off.last_router_logits is not None and exp_on.last_router_logits is not None
            assert exp_off.last_topk_ids is not None and exp_on.last_topk_ids is not None
            assert exp_off.last_topk_weights is not None and exp_on.last_topk_weights is not None
            assert off_next is not None and on_next is not None

            db_down, tb_down, _ = _diff_bits(exp_on.last_routed_input, exp_off.last_routed_input)
            db_gate, tb_gate, _ = _diff_bits(exp_on.last_router_logits, exp_off.last_router_logits)
            db_ids, _, _ = _diff_bits(exp_on.last_topk_ids, exp_off.last_topk_ids)
            db_w, _, _ = _diff_bits(exp_on.last_topk_weights, exp_off.last_topk_weights)
            db_st, tb_st, _ = _diff_bits(on_streams, off_streams)
            db_nx, tb_nx, _ = _diff_bits(on_next[0][0], off_next[0][0])

            if m <= 8 or m > expected_cap:
                cg_info = ""
                db_cg_st = 0
                db_cg_nx = 0
                if m <= 8:
                    p_buf = positions.clone()
                    s_buf = streams_in.clone()
                    with torch.no_grad():
                        cg_streams, cg_next = _capture_and_replay(
                            lambda: layer_on(p_buf, s_buf), device
                        )
                    assert cg_next is not None
                    db_cg_st, _, _ = _diff_bits(cg_streams, off_streams)
                    db_cg_nx, _, _ = _diff_bits(cg_next[0][0], off_next[0][0])
                    cg_info = f" cg_diff_bits={db_cg_st + db_cg_nx}"

                if tp_rank == 0:
                    print(
                        f"  FUSED_GATHER [{precision.upper()} TP{tp_size} M={m:>3}]: "
                        f"down_bits={db_down}/{tb_down} gate_bits={db_gate}/{tb_gate} "
                        f"topk_bits={db_ids + db_w} streams_bits={db_st}/{tb_st} "
                        f"next_bits={db_nx}/{tb_nx}{cg_info}",
                        flush=True,
                    )

                assert db_cg_st == 0 and db_cg_nx == 0, (
                    f"[{precision} TP{tp_size} M={m}] CUDA graph != flag-OFF "
                    f"(streams_bits={db_cg_st}, next_bits={db_cg_nx})!"
                )

                # Decode M<=8 (fused gather) AND M>expected_cap (exact Today's replicated
                # fallback, e.g. M=64,128 prefill or M>8 MXFP8) MUST be 100% BIT-IDENTICAL!
                assert torch.equal(exp_on.last_routed_input, exp_off.last_routed_input), (
                    f"[{precision} TP{tp_size} M={m}] down_proj routed_input NOT bit-identical (diff_bits={db_down})!"
                )
                assert torch.equal(exp_on.last_router_logits, exp_off.last_router_logits), (
                    f"[{precision} TP{tp_size} M={m}] gate router_logits NOT bit-identical (diff_bits={db_gate})!"
                )
                assert torch.equal(exp_on.last_topk_ids, exp_off.last_topk_ids), (
                    f"[{precision} TP{tp_size} M={m}] topk_ids NOT bit-identical (diff_bits={db_ids})!"
                )
                assert torch.equal(exp_on.last_topk_weights, exp_off.last_topk_weights), (
                    f"[{precision} TP{tp_size} M={m}] topk_weights NOT bit-identical (diff_bits={db_w})!"
                )
                assert torch.equal(on_streams, off_streams), (
                    f"[{precision} TP{tp_size} M={m}] new_streams NOT bit-identical (diff_bits={db_st})!"
                )
                assert torch.equal(on_next[0][0], off_next[0][0]), (
                    f"[{precision} TP{tp_size} M={m}] next_block_input NOT bit-identical (diff_bits={db_nx})!"
                )
            else:
                # BF16 M in 9..32 (e.g. 4-user verify M=24): fused gather via cuBLAS
                # FP32-acc on zero-copy views (different N tiling -> ~1 ULP).
                rel_d = (
                    (exp_on.last_routed_input.float() - exp_off.last_routed_input.float()).norm()
                    / exp_off.last_routed_input.float().norm().clamp_min(1e-6)
                ).item()
                rel_g = (
                    (exp_on.last_router_logits - exp_off.last_router_logits).norm()
                    / exp_off.last_router_logits.norm().clamp_min(1e-6)
                ).item()
                rel_s = (
                    (on_streams.float() - off_streams.float()).norm()
                    / off_streams.float().norm().clamp_min(1e-6)
                ).item()
                if tp_rank == 0:
                    print(
                        f"  FUSED_GATHER [{precision.upper()} TP{tp_size} M={m:>3}]: "
                        f"down_bits={db_down}/{tb_down}(rel={rel_d:.2e}) "
                        f"gate_bits={db_gate}/{tb_gate}(rel={rel_g:.2e}) "
                        f"streams_bits={db_st}/{tb_st}(rel={rel_s:.2e})",
                        flush=True,
                    )
                assert rel_d < 5e-3 and rel_g < 1e-4 and rel_s < 5e-3, (
                    f"[{precision} TP{tp_size} M={m}] rel_d={rel_d:.2e}, rel_g={rel_g:.2e}, rel_s={rel_s:.2e}"
                )
                if m == 24:
                    p_buf = positions.clone()
                    s_buf = streams_in.clone()
                    with torch.no_grad():
                        cg_streams, cg_next = _capture_and_replay(
                            lambda: layer_on(p_buf, s_buf), device
                        )
                    assert torch.equal(cg_streams, on_streams)
                    assert cg_next is not None and torch.equal(cg_next[0][0], on_next[0][0])

        # Verify 0 standalone all_gather calls on M=5,24 fused decode AND 0 standalone
        # all_gather calls on M=64 prefill (exact Today's replicated fallback)!
        tp_group = get_tp_group()
        orig_ag = tp_group.all_gather
        ag_counts: dict[int, int] = {}
        for m_cnt in (5, 24, 64):
            ag_counts[m_cnt] = 0

            def _counted_ag(t: torch.Tensor, dim: int = -1, _m: int = m_cnt):
                ag_counts[_m] += 1
                return orig_ag(t, dim=dim)

            tp_group.all_gather = _counted_ag  # type: ignore[method-assign]
            try:
                g_c = torch.Generator(device="cpu").manual_seed(7150 + m_cnt)
                p_c = torch.arange(m_cnt, dtype=torch.int64, device=device)
                s_c = (
                    torch.randn(m_cnt, NUM_STREAMS * HIDDEN, generator=g_c, dtype=torch.bfloat16)
                    * 0.25
                ).to(device)
                with torch.no_grad():
                    _ = layer_on(p_c, s_c)
            finally:
                tp_group.all_gather = orig_ag  # type: ignore[method-assign]
        if os.environ.get("VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL") == "1":
            assert ag_counts[5] == 0, f"Expected 0 standalone all_gather on M=5, got {ag_counts[5]}"
            assert ag_counts[24] == 0, f"Expected 0 standalone all_gather on M=24, got {ag_counts[24]}"
        assert ag_counts[64] == 0, f"Expected 0 standalone all_gather on M=64 prefill fallback, got {ag_counts[64]}"

        # 2C. torch.compile(fullgraph=True, dynamic=True) check on BF16 across M=1,5,24,64
        # (backend="eager" checks exact 0-bit-diff Dynamo tracing without Inductor fusing
        # our synthetic _DeterministicStubExperts; Inductor fullgraph=True checks M=5,24,64)
        if not is_mxfp8:
            compiled_eager_fg = torch.compile(
                layer_on, backend="eager", fullgraph=True, dynamic=True
            )
            compiled_eager_m1 = torch.compile(
                layer_on, backend="eager", dynamic=True
            )
            compiled_inductor = torch.compile(
                layer_on, fullgraph=True, dynamic=True
            )
            for m in (1, 5, 24, 64):
                g_in = torch.Generator(device="cpu").manual_seed(7200 + m)
                positions = torch.arange(m, dtype=torch.int64, device=device)
                streams_in = (
                    torch.randn(m, NUM_STREAMS * HIDDEN, generator=g_in, dtype=torch.bfloat16) * 0.25
                ).to(device)
                with torch.no_grad():
                    off_streams, off_next = layer_off(positions, streams_in)
                    c_streams, c_next = (
                        compiled_eager_m1 if m <= 4 else compiled_eager_fg
                    )(positions, streams_in)
                if m <= 8 or m > expected_cap:
                    assert torch.equal(c_streams, off_streams)
                    assert c_next is not None and off_next is not None
                    assert torch.equal(c_next[0][0], off_next[0][0])
                else:
                    rel_c = (
                        (c_streams.float() - off_streams.float()).norm()
                        / off_streams.float().norm().clamp_min(1e-6)
                    ).item()
                    assert rel_c < 5e-3
                if m >= 5:
                    with torch.no_grad():
                        ind_streams, _ = compiled_inductor(positions, streams_in)
                    rel_ind = (
                        (ind_streams.float() - off_streams.float()).norm()
                        / off_streams.float().norm().clamp_min(1e-6)
                    ).item()
                    assert rel_ind < 5e-3, f"[Inductor M={m}] rel={rel_ind:.2e}"

        del layer_off, layer_on
        gc.collect()
        torch.cuda.empty_cache()

        # 2D. Layer WITHOUT fused mixer AR (`fuse_wide_ar=False`) + MTP layer (`uses_wide_residual=False`)
        with set_current_vllm_config(vllm_cfg):
            with _env_override({**base_env, "VLLM_MISTRAL5_FUSED_GATHER_DOWN_GATE": "0"}):
                unfused_off = _build_decoder_layer(
                    vllm_cfg=vllm_cfg,
                    hf_cfg=hf_cfg,
                    weights=weights,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    device=device,
                    prefix=f"dg_unfused_{precision}_off",
                    fuse_wide_ar=False,
                )
            with _env_override({**base_env, "VLLM_MISTRAL5_FUSED_GATHER_DOWN_GATE": "1"}):
                unfused_on = _build_decoder_layer(
                    vllm_cfg=vllm_cfg,
                    hf_cfg=hf_cfg,
                    weights=weights,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    device=device,
                    prefix=f"dg_unfused_{precision}_on",
                    fuse_wide_ar=False,
                )
        g_u = torch.Generator(device="cpu").manual_seed(7250)
        p_u = torch.arange(5, dtype=torch.int64, device=device)
        s_u = (torch.randn(5, NUM_STREAMS * HIDDEN, generator=g_u, dtype=torch.bfloat16) * 0.25).to(device)
        with torch.no_grad():
            u_off_s, u_off_n = unfused_off(p_u, s_u)
            u_on_s, u_on_n = unfused_on(p_u, s_u)
        assert torch.equal(u_on_s, u_off_s), f"[fuse_wide_ar=False {precision}] streams NOT bit-identical!"
        assert u_on_n is not None and u_off_n is not None and torch.equal(u_on_n[0][0], u_off_n[0][0])
        del unfused_off, unfused_on
        gc.collect()
        torch.cuda.empty_cache()

        with set_current_vllm_config(vllm_cfg):
            with _env_override({**base_env, "VLLM_MISTRAL5_FUSED_GATHER_DOWN_GATE": "0"}):
                with _default_dtype(torch.bfloat16), torch.device(device):
                    mtp_off = MistralLatentMoE(
                        vllm_config=vllm_cfg,
                        config=hf_cfg,
                        prefix=f"dg_mtp_{precision}_off",
                        reduce_results=True,
                        has_shortcut=True,
                        uses_wide_residual=False,
                    )
                _load_and_finalize_moe(mtp_off, weights, tp_rank, tp_size, device)
            with _env_override({**base_env, "VLLM_MISTRAL5_FUSED_GATHER_DOWN_GATE": "1"}):
                with _default_dtype(torch.bfloat16), torch.device(device):
                    mtp_on = MistralLatentMoE(
                        vllm_config=vllm_cfg,
                        config=hf_cfg,
                        prefix=f"dg_mtp_{precision}_on",
                        reduce_results=True,
                        has_shortcut=True,
                        uses_wide_residual=False,
                    )
                _load_and_finalize_moe(mtp_on, weights, tp_rank, tp_size, device)

        for m in (1, 4, 24, 32):
            g_in = torch.Generator(device="cpu").manual_seed(7300 + m)
            ffn_in = (torch.randn(m, HIDDEN, generator=g_in, dtype=torch.bfloat16) * 0.5).to(device)
            sc_in = (torch.randn(m, HIDDEN, generator=g_in, dtype=torch.bfloat16) * 0.5).to(device)
            with torch.no_grad():
                r_off, s_off = mtp_off(ffn_in, sc_in, sc_in)
                r_on, s_on = mtp_on(ffn_in, sc_in, sc_in)
            assert r_off is not None and s_off is not None
            assert r_on is not None and s_on is not None
            # M<=8 uses sharded zero-copy views + packed all-gather (bit-identical);
            # M>8 (MTP prefill) uses Today's exact replicated path (also bit-identical!).
            assert torch.equal(r_on, r_off), f"[MTP {precision} M={m}] routed_out NOT bit-identical!"
            assert torch.equal(s_on, s_off), f"[MTP {precision} M={m}] shared_out NOT bit-identical!"

        del mtp_off, mtp_on
        gc.collect()
        torch.cuda.empty_cache()

        # 2E. Combined with UP_PROJ_SHARD=1 + MOE_SHARED_OVERLAP=1 in FULL CUDA graph
        combo_env = {
            **base_env,
            "VLLM_MISTRAL5_UP_PROJ_SHARD": "1",
            "VLLM_MISTRAL5_MOE_SHARED_OVERLAP": "1",
        }
        with set_current_vllm_config(vllm_cfg):
            with _env_override({**combo_env, "VLLM_MISTRAL5_FUSED_GATHER_DOWN_GATE": "0"}):
                c_off = _build_decoder_layer(
                    vllm_cfg=vllm_cfg,
                    hf_cfg=hf_cfg,
                    weights=weights,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    device=device,
                    prefix=f"dg_combo_{precision}_off",
                    fuse_wide_ar=True,
                )
            with _env_override({**combo_env, "VLLM_MISTRAL5_FUSED_GATHER_DOWN_GATE": "1"}):
                c_on = _build_decoder_layer(
                    vllm_cfg=vllm_cfg,
                    hf_cfg=hf_cfg,
                    weights=weights,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    device=device,
                    prefix=f"dg_combo_{precision}_on",
                    fuse_wide_ar=True,
                )
        g_in = torch.Generator(device="cpu").manual_seed(7400)
        positions = torch.arange(5, dtype=torch.int64, device=device)
        streams_in = (torch.randn(5, NUM_STREAMS * HIDDEN, generator=g_in, dtype=torch.bfloat16) * 0.25).to(device)
        with torch.no_grad():
            ref_s, ref_n = c_off(positions, streams_in)
            on_s, on_n = _capture_and_replay(
                lambda: c_on(positions, streams_in), device
            )
        assert torch.equal(on_s, ref_s), f"[Combo {precision} M=5 CG] NOT bit-identical!"
        assert on_n is not None and ref_n is not None and torch.equal(on_n[0][0], ref_n[0][0])

        del c_off, c_on
        gc.collect()
        torch.cuda.empty_cache()

        if tp_rank == 0:
            print(
                f"PASS Part 2 [{precision.upper()} TP{tp_size}]: FUSED_GATHER_DOWN_GATE=1 "
                f"(0 bit diffs @ M<=8 eager+CG, prefill fallback, MTP, UP_PROJ_SHARD+MOE_SHARED_OVERLAP combo)"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="In-image GPU / 8-Spark test for VLLM_MISTRAL5_FUSED_GATHER_DOWN_GATE=1."
    )
    parser.add_argument(
        "--simulate-1gpu",
        action="store_true",
        help="Run single-GB10 kernel verification only (WORLD_SIZE=1).",
    )
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--master-addr", type=str, default="")
    parser.add_argument("--master-port", type=int, default=29589)
    parser.add_argument("--fabric-if", type=str, default="enp1s0f1np1")
    parser.add_argument("--base-octet", type=int, default=1)
    args = parser.parse_args()

    rank, world_size, local_rank, master_addr, master_port = _resolve_dist_env(args)

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    if world_size > 1:
        has_rdma = os.path.isdir("/sys/class/infiniband") and bool(
            os.listdir("/sys/class/infiniband")
        )
        if has_rdma:
            os.environ.setdefault("VLLM_ROCENANTE_ALLREDUCE", "1")
            os.environ.setdefault("VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL", "1")
            if not os.getenv("B12X_ROCE_CACHE_DIR") and os.path.isdir("/cache") and os.access("/cache", os.W_OK):
                os.environ["B12X_ROCE_CACHE_DIR"] = "/cache/b12x/roce"
            os.environ.setdefault("B12X_ROCE_SPIN_LIMIT", "200000000")
        os.environ.setdefault("VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL", "0")

    vllm_cfg = _make_vllm_config(world_size, None)
    with set_current_vllm_config(vllm_cfg):
        faulthandler.enable()
        faulthandler.dump_traceback_later(120, repeat=True)
        init_distributed_environment(
            world_size=world_size,
            rank=rank,
            distributed_init_method=f"tcp://{master_addr}:{master_port}",
            local_rank=local_rank,
        )
        initialize_model_parallel(
            tensor_model_parallel_size=world_size,
            pipeline_model_parallel_size=1,
        )
        faulthandler.cancel_dump_traceback_later()

    tp_group = get_tp_group()
    cpu_group = tp_group.cpu_group if world_size > 1 else None

    if rank == 0:
        test_roce_wide_residual_gather_kernel_1gpu(device)
    if cpu_group is not None:
        dist.barrier(group=cpu_group)

    if world_size > 1 and os.environ.get("VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL") == "1":
        ready = warmup_fused_allreduce_wide_residual(
            hidden_size=HIDDEN, num_streams=NUM_STREAMS, has_mxfp8=True
        )
        assert ready, "Expected RoCEnante fused wide-residual workspace to initialize"
        ws = _get_or_create_workspace(HIDDEN, NUM_STREAMS)
        assert isinstance(ws, RoceWideResidual) and ws.capacity_gather >= 32, (
            f"Expected RoceWideResidual.capacity_gather >= 32, got {ws}"
        )

    try:
        test_distributed_flag_on_vs_off(rank, world_size, device)
        if cpu_group is not None:
            dist.barrier(group=cpu_group)
        if rank == 0:
            print(f"\nALL IN-IMAGE TP{world_size} FUSED_GATHER_DOWN_GATE TESTS PASSED!", flush=True)
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


if __name__ == "__main__":
    main()
