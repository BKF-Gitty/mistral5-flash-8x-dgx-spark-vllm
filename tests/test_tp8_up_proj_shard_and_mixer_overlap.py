#!/usr/bin/env python3
"""In-image GPU & 8-Spark distributed comparison test for:
  1. VLLM_MISTRAL5_UP_PROJ_SHARD=1 (sharded routed_expert_up_proj + FP32
     combined FFN wide-residual all-reduce)
  2. VLLM_MISTRAL5_MIXER_AR_OVERLAP=1 (RoCE-first overlap of mixer
     wide-residual all-reduce with MoE gate + routed_expert_down_proj)

Runs inside `nemochonk-vllm:ead53fb` (with `/overlay` applied) in two modes:
  - Distributed TP8 (or TP4) across the 8 Sparks (via `torchrun` or RANK/
    WORLD_SIZE/MASTER_ADDR/MASTER_PORT env vars), exercising real RoCEnante /
    NCCL collectives, CUDA graphs, BF16 (`XE`) and online MXFP8 (`X8`) paths,
    MTP layer, `VLLM_MISTRAL5_MOE_SHARED_OVERLAP=1`, prefill, and
    `torch.compile(fullgraph=True)`.
  - Single-GB10 mode (`WORLD_SIZE=1` or `--simulate-1gpu`): verifies the
    compiled `_roce_wide_residual.cu` FP32 kernel across simulated 4-rank and
    8-rank RDMA peer buffers plus single-GPU flag-ON/flag-OFF checks.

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
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear, RowParallelLinear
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
    _MIXER_AR_OVERLAP_REGISTRY,
    MistralLarge5DecoderLayer,
    _MixerArOverlap,
    _mixer_ar_overlap_max_tokens,
)
from vllm.models.mistral.mistral_large5.nvidia.moe import (
    MistralLatentMoE,
    _get_shared_overlap_stream,
    validate_up_proj_shard_config,
)
from vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts import (
    MistralBf16Mxfp4Mxfp8RoutedExpertsConfig,
)
from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
    WideRead,
    WideResidualConnection,
)

# Exact Mistral 5 Flash dimensions (K_up=192 @ TP8, 384 @ TP4; K_sh=896 @ TP8, 1792 @ TP4)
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


def _ref_wide_residual_fp32(
    partials_f32: list[torch.Tensor],
    streams: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    read_logit1: torch.Tensor,
    gamma1: torch.Tensor,
    eps1: float,
    read_logit2: torch.Tensor | None,
    gamma2: torch.Tensor | None,
    eps2: float,
):
    """Reference for UPDATE_FP32=true: sums FP32 partials in rank order with NO
    BF16 rounding before wide-residual write."""
    acc = torch.zeros_like(partials_f32[0], dtype=torch.float32)
    for p in partials_f32:
        acc = acc + p.float()

    w_s = torch.sigmoid(write_logit) * 2.0
    ret_s = 1.0 - max_forget * torch.sigmoid(-retention_logit)
    r1_s = torch.sigmoid(read_logit1)
    r2_s = torch.sigmoid(read_logit2) if read_logit2 is not None else None
    is_bf16 = streams.dtype == torch.bfloat16
    if is_bf16:
        r1_s = r1_s.bfloat16().float()
        if r2_s is not None:
            r2_s = r2_s.bfloat16().float()

    new_s_list = []
    mix1 = torch.zeros_like(acc)
    mix2 = torch.zeros_like(acc) if read_logit2 is not None else None
    for s in range(NUM_STREAMS):
        xn = acc * w_s[s] + streams[:, s].float() * ret_s[s]
        if is_bf16:
            xn = xn.bfloat16().float()
        new_s_list.append(xn.to(streams.dtype))
        mix1 = mix1 + r1_s[s] * xn
        if mix2 is not None and r2_s is not None:
            mix2 = mix2 + r2_s[s] * xn
    new_streams = torch.stack(new_s_list, dim=1)

    mix1 = mix1.bfloat16().float()
    inv1 = torch.rsqrt((mix1 * mix1).mean(dim=-1, keepdim=True) + eps1)
    out1 = (mix1 * inv1 * gamma1.float()).bfloat16()

    out2 = None
    if mix2 is not None and gamma2 is not None:
        mix2 = mix2.bfloat16().float()
        inv2 = torch.rsqrt((mix2 * mix2).mean(dim=-1, keepdim=True) + eps2)
        out2 = (mix2 * inv2 * gamma2.float()).bfloat16()
    return new_streams, out1, out2


# ---------------------------------------------------------------------------
# Part 1: Verify compiled `_roce_wide_residual.cu` FP32 entrypoint (rank 0)
# ---------------------------------------------------------------------------


def test_roce_wide_residual_fp32_kernel(device: torch.device) -> None:
    lib = _load_fused_library()
    torch.manual_seed(42)

    slot_bytes = 32 * HIDDEN * 4  # FP32 staging buffer (4 bytes/elem, up to M=32)
    flag_stride_bytes = 64
    write_logit = torch.tensor([0.2, -0.3, 0.5], dtype=torch.float32, device=device)
    retention_logit = torch.tensor([-0.4, 0.1, 0.6], dtype=torch.float32, device=device)
    read_logit1 = torch.tensor([0.3, -0.2, 0.1], dtype=torch.float32, device=device)
    read_logit2 = torch.tensor([-0.1, 0.4, -0.5], dtype=torch.float32, device=device)
    gamma1 = torch.randn(HIDDEN, dtype=torch.bfloat16, device=device) * 0.5 + 1.0
    gamma2 = torch.randn(HIDDEN, dtype=torch.bfloat16, device=device) * 0.5 + 1.0

    # All 8 EU=0 variants across world=4,8, rails=1,2, BF16 & FP32 streams, M=1..32
    cases = [
        (8, 2, torch.bfloat16, 1, (1, 0, 0, 0, 0)),
        (8, 2, torch.bfloat16, 5, (1, 0, 1, 1, 0)),
        (8, 2, torch.float32, 5, (1, 0, 1, 1, 0)),
        (8, 1, torch.bfloat16, 8, (0, 1, 0, 0, 0)),
        (8, 2, torch.bfloat16, 5, (1, 1, 0, 0, 0)),
        (8, 2, torch.bfloat16, 8, (0, 1, 1, 1, 0)),
        (8, 2, torch.bfloat16, 5, (1, 1, 1, 1, 0)),
        (8, 2, torch.bfloat16, 5, (0, 1, 1, 1, 1)),
        (8, 2, torch.bfloat16, 16, (1, 1, 1, 1, 1)),
        (8, 2, torch.bfloat16, 24, (1, 0, 1, 1, 0)),
        (8, 2, torch.bfloat16, 32, (1, 1, 1, 1, 1)),
        (4, 2, torch.bfloat16, 5, (1, 0, 1, 1, 0)),
        (4, 2, torch.float32, 8, (1, 1, 1, 1, 1)),
    ]

    for world, rails, s_dtype, m, (sn1, q1, r2, sn2, q2) in cases:
        flags = RoceWideResidual.encode_flags(
            has_extra_update=False,
            store_normed1=bool(sn1),
            quantize1=bool(q1),
            read2=bool(r2),
            store_normed2=bool(sn2),
            quantize2=bool(q2),
        )
        assert RoceWideResidual.supports_flags_fp32(flags)
        grid_x = pick_grid_x(m, 8)
        # Deliberately include strong opposite-sign FP32 partials to prove no BF16 pre-rounding
        base = torch.randn(m, HIDDEN, dtype=torch.float32, device=device) * 4.0
        partials = []
        for r in range(world):
            sign = 1.0 if r < world // 2 else -1.0
            noise = torch.randn(m, HIDDEN, dtype=torch.float32, device=device) * 0.15
            partials.append((sign * base + noise).contiguous())
        streams = torch.randn(m, NUM_STREAMS, HIDDEN, dtype=s_dtype, device=device) * 0.25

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

        nbytes = m * HIDDEN * 4
        for src in range(1, world):
            off = (src * 2 + 1) * slot_bytes
            recv_buf[off : off + nbytes].copy_(
                partials[src].view(torch.uint8).reshape(-1)
            )
            for rail in range(rails):
                foff = ((src * 2 + 1) * rails + rail) * flag_stride_bytes
                flag_buf[foff : foff + 4].view(torch.int32).fill_(1 ^ nbytes)

        new_streams = torch.empty_like(streams)
        out1 = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device) if sn1 else None
        out2 = (
            torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device)
            if (r2 and sn2)
            else None
        )
        padded_m = ((m + 127) // 128) * 128
        sf_size = padded_m * (HIDDEN // 32)
        q1_t = torch.empty(m, HIDDEN, dtype=torch.uint8, device=device) if q1 else None
        s1_t = torch.full((sf_size,), 0xFF, dtype=torch.uint8, device=device) if q1 else None
        q2_t = (
            torch.empty(m, HIDDEN, dtype=torch.uint8, device=device)
            if (r2 and q2)
            else None
        )
        s2_t = (
            torch.full((sf_size,), 0xFF, dtype=torch.uint8, device=device)
            if (r2 and q2)
            else None
        )

        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        rc = lib.roce_launch_fused_wide_residual_fp32(
            world,
            rails,
            int(s_dtype == torch.bfloat16),
            flags,
            grid_x,
            ctypes.c_void_p(stream_ptr),
            partials[0].data_ptr(),
            m,
            0,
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
            0,
            write_logit.data_ptr(),
            retention_logit.data_ptr(),
            float(MAX_FORGET),
            read_logit1.data_ptr(),
            gamma1.data_ptr(),
            float(RMS_EPS),
            0 if not r2 else read_logit2.data_ptr(),
            0 if not r2 else gamma2.data_ptr(),
            float(RMS_EPS if r2 else 0.0),
            new_streams.data_ptr(),
            0 if out1 is None else out1.data_ptr(),
            0 if q1_t is None else q1_t.data_ptr(),
            0 if s1_t is None else s1_t.data_ptr(),
            0 if out2 is None else out2.data_ptr(),
            0 if q2_t is None else q2_t.data_ptr(),
            0 if s2_t is None else s2_t.data_ptr(),
        )
        assert rc == 0, f"roce_launch_fused_wide_residual_fp32 failed rc={rc}"
        torch.cuda.synchronize()
        assert int(epoch.item()) == 1 and int(poison.item()) == 0

        ref_ns, ref_o1, ref_o2 = _ref_wide_residual_fp32(
            partials,
            streams,
            write_logit,
            retention_logit,
            MAX_FORGET,
            read_logit1,
            gamma1,
            RMS_EPS,
            read_logit2 if r2 else None,
            gamma2 if r2 else None,
            RMS_EPS,
        )
        ns_err = (new_streams.float() - ref_ns.float()).abs().max().item()
        tol = 1e-4 if s_dtype == torch.float32 else 2e-2
        assert ns_err < tol, f"FP32 wide-res new_streams err={ns_err} (tol={tol})"
        if out1 is not None:
            o1_err = (out1.float() - ref_o1.float()).abs().max().item()
            assert o1_err < 2e-2, f"out1 err={o1_err}"
        if out2 is not None and ref_o2 is not None:
            o2_err = (out2.float() - ref_o2.float()).abs().max().item()
            assert o2_err < 2e-2, f"out2 err={o2_err}"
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
            assert cos > 0.999, f"FP32 wide-res MXFP8 cos={cos}"

    # Verify EU=1 is rejected by the FP32 entrypoint
    bad_flags = RoceWideResidual.encode_flags(
        has_extra_update=True,
        store_normed1=True,
        quantize1=False,
        read2=False,
        store_normed2=False,
        quantize2=False,
    )
    assert not RoceWideResidual.supports_flags_fp32(bad_flags)
    print("PASS Part 1: _roce_wide_residual.cu FP32 entrypoint (world=4,8, rails=1,2, BF16+FP32+MXFP8)")


# ---------------------------------------------------------------------------
# Lightweight deterministic helpers for real-TP8 / real-TP4 MoE & Layer tests
# ---------------------------------------------------------------------------


class _OnlineMxfp8LinearOnlyConfig(MistralBf16Mxfp4Mxfp8RoutedExpertsConfig):
    """Applies real Mxfp8OnlineLinearMethod to all non-expert linears while
    leaving RoutedExperts unquantized (we attach a deterministic TP stub)."""

    def get_quant_method(self, layer: nn.Module, prefix: str):
        if isinstance(layer, RoutedExperts):
            from vllm.models.mistral.mistral_large5.nvidia.moe import (
                ClampedReLU2UnquantizedFusedMoEMethod,
            )

            layer.moe_config.moe_backend = "auto"
            return ClampedReLU2UnquantizedFusedMoEMethod(layer.moe_config)
        return super().get_quant_method(layer, prefix)


class _DeterministicStubExperts(nn.Module):
    """Deterministic per-rank TP-sharded routed expert substitute.

    Produces a deterministic BF16 `(M, LATENT)` partial that depends on both
    `routed_input` and `router_logits`, and honors `moe_config.skip_final_all_reduce`
    identically to `FusedMoEFactory` so both `MOE_SHARED_OVERLAP=0` and `=1`
    execute the exact production collective schedule without needing the 422B
    MXFP4 expert weights on disk.
    """

    def __init__(self, tp_rank: int, tp_size: int, skip_final_all_reduce: bool, device: torch.device):
        super().__init__()
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.moe_config = SimpleNamespace(skip_final_all_reduce=skip_final_all_reduce)
        g = torch.Generator(device="cpu").manual_seed(1000 + tp_rank)
        self.register_buffer(
            "mix_w",
            (torch.randn(LATENT, LATENT, generator=g, dtype=torch.bfloat16) * (LATENT**-0.5)).to(device),
        )
        self.register_buffer(
            "gate_proj",
            (torch.randn(LATENT, N_ROUTED_EXPERTS, generator=g, dtype=torch.bfloat16) * (N_ROUTED_EXPERTS**-0.5)).to(device),
        )

    def forward(self, routed_input: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(router_logits).to(routed_input.dtype)
        gate_scale = F.linear(probs, self.gate_proj) * 0.1 + 1.0
        partial = (F.linear(routed_input, self.mix_w) * gate_scale) / float(self.tp_size)
        if not self.moe_config.skip_final_all_reduce and self.tp_size > 1:
            return tensor_model_parallel_all_reduce(partial)
        return partial


class _DeterministicStubMixer(nn.Module):
    """Deterministic unreduced mixer partial producer for DecoderLayer tests."""

    def __init__(self, tp_rank: int, tp_size: int, device: torch.device):
        super().__init__()
        # Non-None indexer makes MistralLarge5DecoderLayer.input_reads() take
        # the clean BF16 WideRead(attention_wide_residual, input_layernorm) path.
        self.indexer = object()
        g = torch.Generator(device="cpu").manual_seed(2000 + tp_rank)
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
            master_port=int(os.environ.get("MASTER_PORT", "29588")),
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
    g = torch.Generator(device="cpu").manual_seed(777)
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
    # Replace heavy FusedMoEFactory with deterministic TP-sharded stub first to keep RAM tiny.
    skip_ar = bool(moe.experts.moe_config.skip_final_all_reduce)
    moe.experts = _DeterministicStubExperts(tp_rank, tp_size, skip_ar, device)  # type: ignore[assignment]
    gc.collect()

    # Load all real non-expert weights through vLLM's production weight_loader paths.
    moe.gate.weight.weight_loader(moe.gate.weight, weights["gate"].to(moe.gate.weight.dtype))
    if moe.router_biases is not None:
        moe.router_biases.data.copy_(weights["router_biases"].to(device))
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


def _dequant_b12x_packed(packed_weight: Any) -> torch.Tensor:
    """Dequantize b12x packed MXFP8 weight to FP32 for exact MXFP8 oracle comparison."""
    k = int(packed_weight.in_features)
    k_pad = int(packed_weight.padded_in_features)
    n = int(packed_weight.out_features)
    vals = packed_weight.weight.values[:n, :k].view(torch.float8_e4m3fn).float()
    scales_u8 = packed_weight.weight.scale_rows.view(torch.uint8).view(n, k_pad // 32)[:, : k // 32]  # (N, K//32) uint8 E8M0
    sc = torch.where(
        scales_u8 == 0,
        torch.zeros_like(scales_u8, dtype=torch.float32),
        (scales_u8.to(torch.int32) << 23).view(torch.float32),
    )
    return (vals.view(n, k // 32, 32) * sc.unsqueeze(-1)).view(n, k)


# ---------------------------------------------------------------------------
# Part 2: Item 1 (VLLM_MISTRAL5_UP_PROJ_SHARD=1) Flag-OFF vs Flag-ON
# ---------------------------------------------------------------------------


def test_up_proj_shard_flag_off_vs_on(
    tp_rank: int, tp_size: int, device: torch.device
) -> None:
    if tp_size <= 1:
        if tp_rank == 0:
            print("SKIP Part 2 (distributed TP>1 required; run on 4 or 8 Sparks)")
        return

    weights = _make_deterministic_moe_weights()
    hf_cfg = _make_ml5_hf_config()
    k_up_local = LATENT // tp_size
    k_sh_local = SHARED_INTER // tp_size

    # Startup validator check: unsupported K=48 (1536/32) must raise ValueError
    try:
        validate_up_proj_shard_config(
            latent_size=LATENT,
            hidden_size=HIDDEN,
            shared_intermediate_size=SHARED_INTER,
            tp_size=32,
            dp_size=1,
            enable_expert_parallel=False,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for unsupported K=48")

    for precision in ("bf16", "mxfp8"):
        is_mxfp8 = precision == "mxfp8"
        base_env = {
            "VLLM_MISTRAL5_ONLINE_MXFP8": "1" if is_mxfp8 else "0",
            "VLLM_MISTRAL5_SM121_MXFP8_DECODE": "1" if is_mxfp8 else "0",
            "VLLM_MISTRAL5_SM121_BF16_DECODE": "1",
            "VLLM_MISTRAL5_SM121_ROUTER_BF16": "1",
        }
        quant_cfg = _OnlineMxfp8LinearOnlyConfig() if is_mxfp8 else None
        vllm_cfg = _make_vllm_config(tp_size, quant_cfg)

        for shared_ovl in (0, 1):
            with set_current_vllm_config(vllm_cfg):
                with _env_override(
                    {
                        **base_env,
                        "VLLM_MISTRAL5_UP_PROJ_SHARD": "0",
                        "VLLM_MISTRAL5_MOE_SHARED_OVERLAP": str(shared_ovl),
                    }
                ):
                    with _default_dtype(torch.bfloat16), torch.device(device):
                        moe_off = MistralLatentMoE(
                            vllm_config=vllm_cfg,
                            config=hf_cfg,
                            prefix=f"test_{precision}_ovl{shared_ovl}_off",
                            reduce_results=False,
                        )
                    _load_and_finalize_moe(moe_off, weights, tp_rank, tp_size, device)

                with _env_override(
                    {
                        **base_env,
                        "VLLM_MISTRAL5_UP_PROJ_SHARD": "1",
                        "VLLM_MISTRAL5_MOE_SHARED_OVERLAP": str(shared_ovl),
                    }
                ):
                    with _default_dtype(torch.bfloat16), torch.device(device):
                        moe_on = MistralLatentMoE(
                            vllm_config=vllm_cfg,
                            config=hf_cfg,
                            prefix=f"test_{precision}_ovl{shared_ovl}_on",
                            reduce_results=False,
                        )
                    _load_and_finalize_moe(moe_on, weights, tp_rank, tp_size, device)

            # 2a. Full ReplicatedLinear weight kept + small contiguous shard buffer extracted
            assert isinstance(moe_on.routed_expert_up_proj, ReplicatedLinear)
            assert isinstance(moe_on.shared_experts.w2, RowParallelLinear)
            assert moe_on.shared_experts.w2.reduce_results == moe_off.shared_experts.w2.reduce_results
            assert moe_on._up_proj_shard_ready
            assert moe_on._up_proj_k_local == k_up_local
            assert moe_on.shared_experts.w2.input_size_per_partition == k_sh_local
            expected_cap = 8 if is_mxfp8 else 16
            assert moe_on._up_proj_shard_active_max_tokens == expected_cap

            start = tp_rank * k_up_local
            end = start + k_up_local
            if is_mxfp8:
                pw_off = moe_off.routed_expert_up_proj.b12x_mxfp8_packed_weight
                pw_on = moe_on.routed_expert_up_proj.b12x_mxfp8_packed_weight
                assert torch.equal(pw_on.weight.values, pw_off.weight.values)
                assert moe_on._up_proj_shard_fp8_values is not None
                assert moe_on._up_proj_shard_fp8_scales is not None
                assert moe_on._up_proj_shard_fp8_values.is_contiguous()
                assert moe_on._up_proj_shard_fp8_scales.is_contiguous()
                assert tuple(moe_on._up_proj_shard_fp8_values.shape) == (HIDDEN, k_up_local)
                assert tuple(moe_on._up_proj_shard_fp8_scales.shape) == (HIDDEN, k_up_local // 32)
                assert torch.equal(
                    moe_on._up_proj_shard_fp8_values,
                    pw_off.weight.values[:HIDDEN, start:end],
                ), "Sharded online MXFP8 weight values differ from full-width slice!"
                assert torch.equal(
                    moe_on._up_proj_shard_fp8_scales,
                    pw_off.weight.scale_rows.view(HIDDEN, int(pw_off.padded_in_features) // 32)[
                        :HIDDEN, start // 32 : end // 32
                    ],
                ), "Sharded online MXFP8 E8M0 scale_rows differ from full-width slice!"
            else:
                assert torch.equal(
                    moe_on.routed_expert_up_proj.weight,
                    moe_off.routed_expert_up_proj.weight,
                )
                assert moe_on._up_proj_shard_weight is not None
                assert moe_on._up_proj_shard_weight.is_contiguous()
                assert tuple(moe_on._up_proj_shard_weight.shape) == (HIDDEN, k_up_local)
                assert torch.equal(
                    moe_on._up_proj_shard_weight,
                    moe_off.routed_expert_up_proj.weight[:, start:end],
                ), "Sharded BF16 weight slice differs from full-width slice!"

            # 2b. Startup failure check: missing kernel support must raise RuntimeError
            if shared_ovl == 0:
                with _env_override({**base_env, "VLLM_MISTRAL5_UP_PROJ_SHARD": "1"}):
                    if is_mxfp8:
                        saved_flag = moe_on.routed_expert_up_proj._sm121_fast_mxfp8_decode
                        moe_on.routed_expert_up_proj._sm121_fast_mxfp8_decode = False
                        try:
                            moe_on.process_weights_after_loading()
                        except RuntimeError:
                            pass
                        else:
                            raise AssertionError(
                                "Expected RuntimeError when _sm121_fast_mxfp8_decode is False"
                            )
                        finally:
                            moe_on.routed_expert_up_proj._sm121_fast_mxfp8_decode = saved_flag
                    else:
                        saved_flag = moe_on.routed_expert_up_proj.quant_method._use_sm121_bf16_decode
                        moe_on.routed_expert_up_proj.quant_method._use_sm121_bf16_decode = False
                        try:
                            moe_on.process_weights_after_loading()
                        except RuntimeError:
                            pass
                        else:
                            raise AssertionError(
                                "Expected RuntimeError when _use_sm121_bf16_decode is False"
                            )
                        finally:
                            moe_on.routed_expert_up_proj.quant_method._use_sm121_bf16_decode = saved_flag

            # Shared wide-residual connection + next readouts (matches production target block)
            with set_current_vllm_config(vllm_cfg), _default_dtype(torch.bfloat16), torch.device(device):
                ffn_conn = WideResidualConnection(NUM_STREAMS, MAX_FORGET)
                next_attn_conn = WideResidualConnection(NUM_STREAMS, MAX_FORGET)
                next_norm = RMSNorm(HIDDEN, eps=RMS_EPS)
            g_conn = torch.Generator(device="cpu").manual_seed(321)
            ffn_conn.write_logit.data.copy_(torch.randn(NUM_STREAMS, generator=g_conn).to(device) * 0.3)
            ffn_conn.retention_logit.data.copy_(torch.randn(NUM_STREAMS, generator=g_conn).to(device) * 0.3)
            next_attn_conn.read_logit.data.copy_(torch.randn(NUM_STREAMS, generator=g_conn).to(device) * 0.3)
            next_norm.weight.data.copy_((torch.randn(HIDDEN, generator=g_conn, dtype=torch.bfloat16) * 0.1 + 1.0).to(device))
            next_reads = (WideRead(next_attn_conn, next_norm),)

            def _run_target_step(moe_mod: MistralLatentMoE, streams_in: torch.Tensor, ffn_in: torch.Tensor, sc_in: torch.Tensor):
                routed_out, shared_out = moe_mod(ffn_in, sc_in, sc_in)
                assert shared_out is not None
                return ffn_conn.write_and_read(
                    streams_in,
                    shared_out,
                    routed_out,
                    next_reads,
                    reduce_update=True,
                )

            # Verify zero extra collectives on prefill M=64 (beyond 32-token fused wide-res cap,
            # so both latent + FFN route through tp_group.all_reduce; also check dtype is BF16!).
            tp_group = get_tp_group()
            orig_ar = tp_group.all_reduce
            ar_counts = {"off": 0, "on": 0}
            ar_dtypes: dict[str, list[torch.dtype]] = {"off": [], "on": []}
            for tag, moe_mod in (("off", moe_off), ("on", moe_on)):
                def _counted_ar(t: torch.Tensor, _tag: str = tag):
                    ar_counts[_tag] += 1
                    ar_dtypes[_tag].append(t.dtype)
                    return orig_ar(t)
                tp_group.all_reduce = _counted_ar  # type: ignore[method-assign]
                try:
                    g_cnt = torch.Generator(device="cpu").manual_seed(8800)
                    s_c = (torch.randn(64, NUM_STREAMS * HIDDEN, generator=g_cnt, dtype=torch.bfloat16) * 0.25).to(device)
                    f_c = (torch.randn(64, HIDDEN, generator=g_cnt, dtype=torch.bfloat16) * 0.5).to(device)
                    sc_c = (torch.randn(64, HIDDEN, generator=g_cnt, dtype=torch.bfloat16) * 0.5).to(device)
                    with torch.no_grad():
                        _run_target_step(moe_mod, s_c, f_c, sc_c)
                finally:
                    tp_group.all_reduce = orig_ar  # type: ignore[method-assign]
            assert ar_counts["on"] == ar_counts["off"] == 2, (
                f"Expected identical collective count (2: latent + FFN), got {ar_counts}"
            )
            assert ar_dtypes["on"] == ar_dtypes["off"] == [torch.bfloat16, torch.bfloat16], (
                f"Expected BF16 all-reduce on M=64 prefill fallback, got {ar_dtypes}"
            )

            # 2c. Compare decode/verify (M=1..8, 16) + 4-user verify (M=20,24) + prefill (M=32,128)
            for m in (1, 2, 3, 4, 5, 6, 7, 8, 16, 20, 24, 32, 128):
                g_in = torch.Generator(device="cpu").manual_seed(9000 + m)
                streams_in = (torch.randn(m, NUM_STREAMS * HIDDEN, generator=g_in, dtype=torch.bfloat16) * 0.25).to(device)
                ffn_in = (torch.randn(m, HIDDEN, generator=g_in, dtype=torch.bfloat16) * 0.5).to(device)
                sc_in = (torch.randn(m, HIDDEN, generator=g_in, dtype=torch.bfloat16) * 0.5).to(device)

                with torch.no_grad():
                    off_streams, (off_read,) = _run_target_step(moe_off, streams_in, ffn_in, sc_in)
                    on_streams, (on_read,) = _run_target_step(moe_on, streams_in, ffn_in, sc_in)

                    db_cg = 0
                    # CUDA graph capture + replay on decode widths M <= 8
                    if m <= 8:
                        s_buf = streams_in.clone()
                        f_buf = ffn_in.clone()
                        sc_buf = sc_in.clone()
                        cg_streams, (cg_read,) = _capture_and_replay(
                            lambda: _run_target_step(moe_on, s_buf, f_buf, sc_buf),
                            device,
                        )
                        db_cg_st, _, _ = _diff_bits(cg_streams, on_streams)
                        db_cg_rd, _, _ = _diff_bits(cg_read[0], on_read[0])
                        db_cg = db_cg_st + db_cg_rd
                        assert torch.equal(cg_streams, on_streams), (
                            f"[{precision} ovl={shared_ovl} M={m}] CG streams != eager streams"
                        )
                        assert torch.equal(cg_read[0], on_read[0]), (
                            f"[{precision} ovl={shared_ovl} M={m}] CG read != eager read"
                        )

                db_st, tb_st, de_st = _diff_bits(on_streams, off_streams)
                db_rd, tb_rd, de_rd = _diff_bits(on_read[0], off_read[0])

                if m > expected_cap:
                    if tp_rank == 0:
                        print(
                            f"  UP_PROJ_SHARD [{precision.upper()} TP{tp_size} ovl={shared_ovl} M={m:>3} FALLBACK]: "
                            f"streams_bits={db_st}/{tb_st} read_bits={db_rd}/{tb_rd}",
                            flush=True,
                        )
                    # Above cap (M=20,24,32,128 BF16; M=16..128 MXFP8): MUST execute
                    # exact Today's replicated BF16 path -> 0 bit diffs vs Flag-OFF!
                    assert torch.equal(on_streams, off_streams), (
                        f"[{precision} ovl={shared_ovl} M={m}] fallback streams NOT bit-identical to Flag-OFF!"
                    )
                    assert torch.equal(on_read[0], off_read[0]), (
                        f"[{precision} ovl={shared_ovl} M={m}] fallback read NOT bit-identical to Flag-OFF!"
                    )
                    with torch.no_grad():
                        routed_on, shared_on = moe_on(ffn_in, sc_in, sc_in)
                        assert routed_on is not None and shared_on is not None
                        assert shared_on.dtype == torch.bfloat16
                    continue

                # Flag-ON vs Flag-OFF comparison on sharded FP32 path (M <= expected_cap)
                rel = (
                    (on_streams.float() - off_streams.float()).norm()
                    / off_streams.float().norm().clamp_min(1e-6)
                ).item()
                cos = F.cosine_similarity(
                    on_read[0].float().flatten(), off_read[0].float().flatten(), dim=0
                ).item()
                assert rel < 4e-3 and cos > 0.9999, (
                    f"[{precision} ovl={shared_ovl} M={m}] OFF vs ON mismatch: rel={rel:.6f}, cos={cos:.6f}"
                )

                # Check FP32 combined partial directly vs exact FP32 oracle
                with torch.no_grad():
                    routed_on, combined_partial_fp32 = moe_on(ffn_in, sc_in, sc_in)
                    assert routed_on is None and combined_partial_fp32 is not None
                    assert combined_partial_fp32.dtype == torch.float32
                    # Compare all-reduced FP32 combined update against exact FP32 oracle
                    on_full_fp32 = tensor_model_parallel_all_reduce(combined_partial_fp32.clone())
                    routed_off, shared_partial_off = moe_off(ffn_in, sc_in, sc_in)
                    assert routed_off is not None and shared_partial_off is not None
                    off_full_fp32 = (
                        tensor_model_parallel_all_reduce(shared_partial_off.clone()).float()
                        + routed_off.float()
                    )
                    # Build exact FP32 oracle using effective BF16 (or dequantized MXFP8) weights
                    r_in, r_log = moe_off.routed_prologue(sc_in, None)
                    r_lat = moe_off.experts(r_in, r_log)
                    if moe_off.experts.moe_config.skip_final_all_reduce:
                        r_lat = tensor_model_parallel_all_reduce(r_lat)
                    r_lat = moe_off.routed_expert_norm(r_lat)
                    sh_mid = moe_off.shared_experts.w1(ffn_in)[0]
                    sh_mid = torch.ops.vllm.mistral_large5_clamped_relu2(sh_mid, CLAMP_SCALE)
                    if is_mxfp8:
                        w_up_eff = _dequant_b12x_packed(moe_off.routed_expert_up_proj.b12x_mxfp8_packed_weight)
                        w_sh_eff = _dequant_b12x_packed(moe_off.shared_experts.w2.b12x_mxfp8_packed_weight)
                    else:
                        w_up_eff = moe_off.routed_expert_up_proj.weight.float()
                        w_sh_eff = moe_off.shared_experts.w2.weight.float()
                    oracle_sh_part = F.linear(sh_mid.float(), w_sh_eff)
                    oracle_sh = tensor_model_parallel_all_reduce(oracle_sh_part)
                    oracle_up = F.linear(r_lat.float(), w_up_eff)
                    oracle = oracle_sh + oracle_up
                    denom = oracle.norm().clamp_min(1e-6).item()
                    err_on = (on_full_fp32 - oracle).norm().item() / denom
                    err_off = (off_full_fp32 - oracle).norm().item() / denom
                    if tp_rank == 0:
                        print(
                            f"  UP_PROJ_SHARD [{precision.upper()} TP{tp_size} ovl={shared_ovl} M={m:>3}]: "
                            f"streams_bits={db_st}/{tb_st}(elems={de_st}) read_bits={db_rd}/{tb_rd}(elems={de_rd}) "
                            f"rel={rel:.2e} cos={cos:.6f} oracle_on={err_on:.2e} oracle_off={err_off:.2e}"
                            + (f" cg_vs_eager_bits={db_cg}" if m <= 8 else ""),
                            flush=True,
                        )
                    assert err_on < 1e-4, (
                        f"[{precision} ovl={shared_ovl} M={m}] Expected FP32-exact oracle err < 1e-4, got {err_on:.6e} (off={err_off:.6e})"
                    )

            del moe_off, moe_on
            gc.collect()
            torch.cuda.empty_cache()

        # 2d. MTP layer check (`uses_wide_residual=False, reduce_results=True`)
        with set_current_vllm_config(vllm_cfg):
            with _env_override({**base_env, "VLLM_MISTRAL5_UP_PROJ_SHARD": "0", "VLLM_MISTRAL5_MOE_SHARED_OVERLAP": "0"}):
                with _default_dtype(torch.bfloat16), torch.device(device):
                    mtp_off = MistralLatentMoE(
                        vllm_config=vllm_cfg,
                        config=hf_cfg,
                        prefix=f"test_mtp_{precision}_off",
                        reduce_results=True,
                        has_shortcut=True,
                        uses_wide_residual=False,
                    )
                _load_and_finalize_moe(mtp_off, weights, tp_rank, tp_size, device)
            with _env_override({**base_env, "VLLM_MISTRAL5_UP_PROJ_SHARD": "1", "VLLM_MISTRAL5_MOE_SHARED_OVERLAP": "0"}):
                with _default_dtype(torch.bfloat16), torch.device(device):
                    mtp_on = MistralLatentMoE(
                        vllm_config=vllm_cfg,
                        config=hf_cfg,
                        prefix=f"test_mtp_{precision}_on",
                        reduce_results=True,
                        has_shortcut=True,
                        uses_wide_residual=False,
                    )
                _load_and_finalize_moe(mtp_on, weights, tp_rank, tp_size, device)

        for m in (1, 4, 24, 32):
            g_in = torch.Generator(device="cpu").manual_seed(9500 + m)
            ffn_in = (torch.randn(m, HIDDEN, generator=g_in, dtype=torch.bfloat16) * 0.5).to(device)
            sc_in = (torch.randn(m, HIDDEN, generator=g_in, dtype=torch.bfloat16) * 0.5).to(device)
            with torch.no_grad():
                r_off, s_off = mtp_off(ffn_in, sc_in, sc_in)
                r_on, s_on = mtp_on(ffn_in, sc_in, sc_in)
                assert r_off is not None and s_off is not None
                if m > expected_cap:
                    # Above cap: exact Today's replicated BF16 path -> 0 bit diffs!
                    assert r_on is not None and s_on is not None
                    assert torch.equal(r_on, r_off) and torch.equal(s_on, s_off), (
                        f"[MTP {precision} M={m}] fallback NOT bit-identical to Flag-OFF!"
                    )
                    continue
                assert r_on is not None and s_on is None
                # Matches MistralLarge5MTPDecoderLayer.forward combine
                out_off = r_off + s_off
                out_on = r_on if s_on is None else r_on + s_on
                assert out_on.dtype == out_off.dtype == torch.bfloat16
                rel = ((out_on.float() - out_off.float()).norm() / out_off.float().norm().clamp_min(1e-6)).item()
                cos = F.cosine_similarity(out_on.float().flatten(), out_off.float().flatten(), dim=0).item()
                assert rel < 4e-3 and cos > 0.9999, f"[MTP {precision} M={m}] rel={rel}, cos={cos}"

        del mtp_off, mtp_on
        gc.collect()
        torch.cuda.empty_cache()

        if tp_rank == 0:
            print(
                f"PASS Part 2 [{precision.upper()} TP{tp_size}]: UP_PROJ_SHARD=1 "
                f"(K_up={k_up_local}, K_sh={k_sh_local}, load + startup-probe + "
                f"decode CG + prefill + MOE_SHARED_OVERLAP + MTP)"
            )


# ---------------------------------------------------------------------------
# Part 3: Item 2 (VLLM_MISTRAL5_MIXER_AR_OVERLAP=1) Bit-Identicality Test
# ---------------------------------------------------------------------------


def _build_decoder_layer_for_overlap_test(
    *,
    vllm_cfg: VllmConfig,
    hf_cfg: SimpleNamespace,
    weights: dict[str, torch.Tensor],
    tp_rank: int,
    tp_size: int,
    device: torch.device,
    prefix: str,
    enable_mixer_overlap: bool,
) -> MistralLarge5DecoderLayer:
    """Construct a MistralLarge5DecoderLayer with real WideResidualConnections,
    real MistralLatentMoE, real _MixerArOverlap, and deterministic stub mixer."""
    layer = object.__new__(MistralLarge5DecoderLayer)
    nn.Module.__init__(layer)
    layer.hidden_size = HIDDEN
    layer.fuse_wide_ar = True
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
            reduce_results=False,
        )
        next_conn = WideResidualConnection(NUM_STREAMS, MAX_FORGET)
        next_norm = RMSNorm(HIDDEN, eps=RMS_EPS)

    _load_and_finalize_moe(layer.mlp, weights, tp_rank, tp_size, device)
    layer.self_attn = _DeterministicStubMixer(tp_rank, tp_size, device)  # type: ignore[assignment]

    g_l = torch.Generator(device="cpu").manual_seed(456)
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

    layer._test_next_conn = next_conn  # keep alive
    layer._test_next_norm = next_norm
    layer.next_wide_reads = lambda: (WideRead(next_conn, next_norm),)

    layer._fused_gather_down_gate = False
    layer._mixer_ar_overlap = None
    if enable_mixer_overlap and tp_size > 1:
        max_toks = _mixer_ar_overlap_max_tokens()
        ovl_key = f"{prefix}.mixer_ar_overlap.{id(layer)}"
        layer._mixer_ar_overlap = _MixerArOverlap(
            mlp=layer.mlp,
            side_stream=_get_shared_overlap_stream(),
            max_tokens=max_toks,
            key=ovl_key,
        )
        _MIXER_AR_OVERLAP_REGISTRY[ovl_key] = layer._mixer_ar_overlap
    return layer


def test_mixer_ar_overlap_bit_identical(
    tp_rank: int, tp_size: int, device: torch.device
) -> None:
    if tp_size <= 1:
        if tp_rank == 0:
            print("SKIP Part 3 (distributed TP>1 required; run on 4 or 8 Sparks)")
        return

    weights = _make_deterministic_moe_weights()
    hf_cfg = _make_ml5_hf_config()

    combos = [
        ("bf16", 0, 0),
        ("bf16", 1, 0),
        ("bf16", 1, 1),
        ("mxfp8", 0, 0),
        ("mxfp8", 1, 1),
    ]
    for precision, shared_ovl, up_shard in combos:
        is_mxfp8 = precision == "mxfp8"
        quant_cfg = _OnlineMxfp8LinearOnlyConfig() if is_mxfp8 else None
        vllm_cfg = _make_vllm_config(tp_size, quant_cfg)
        env = {
            "VLLM_MISTRAL5_ONLINE_MXFP8": "1" if is_mxfp8 else "0",
            "VLLM_MISTRAL5_SM121_MXFP8_DECODE": "1" if is_mxfp8 else "0",
            "VLLM_MISTRAL5_SM121_BF16_DECODE": "1",
            "VLLM_MISTRAL5_SM121_ROUTER_BF16": "1",
            "VLLM_MISTRAL5_MOE_SHARED_OVERLAP": str(shared_ovl),
            "VLLM_MISTRAL5_UP_PROJ_SHARD": str(up_shard),
        }

        with set_current_vllm_config(vllm_cfg), _env_override(env):
            layer_off = _build_decoder_layer_for_overlap_test(
                vllm_cfg=vllm_cfg,
                hf_cfg=hf_cfg,
                weights=weights,
                tp_rank=tp_rank,
                tp_size=tp_size,
                device=device,
                prefix=f"ovl_{precision}_s{shared_ovl}_u{up_shard}_off",
                enable_mixer_overlap=False,
            )
            layer_on = _build_decoder_layer_for_overlap_test(
                vllm_cfg=vllm_cfg,
                hf_cfg=hf_cfg,
                weights=weights,
                tp_rank=tp_rank,
                tp_size=tp_size,
                device=device,
                prefix=f"ovl_{precision}_s{shared_ovl}_u{up_shard}_on",
                enable_mixer_overlap=True,
            )

        assert layer_on._mixer_ar_overlap is not None
        assert layer_on._mixer_ar_overlap.side_stream is _get_shared_overlap_stream()

        # Eager + FULL CUDA graph bit-identicality across decode M=1..8, 16..32 and prefill M=64
        for m in (1, 2, 3, 4, 5, 6, 7, 8, 16, 24, 32, 64):
            g_in = torch.Generator(device="cpu").manual_seed(5500 + m)
            positions = torch.arange(m, dtype=torch.int64, device=device)
            streams_in = (
                torch.randn(m, NUM_STREAMS * HIDDEN, generator=g_in, dtype=torch.bfloat16) * 0.25
            ).to(device)
            with torch.no_grad():
                off_streams, off_next = layer_off(positions, streams_in)
                on_streams, on_next = layer_on(positions, streams_in)
                assert off_next is not None and on_next is not None
                db_st, tb_st, _ = _diff_bits(on_streams, off_streams)
                db_nx, tb_nx, _ = _diff_bits(on_next[0][0], off_next[0][0])

                cg_info = ""
                if m <= 8:
                    p_buf = positions.clone()
                    s_buf = streams_in.clone()
                    cg_streams, cg_next = _capture_and_replay(
                        lambda: layer_on(p_buf, s_buf), device
                    )
                    assert cg_next is not None
                    db_cg_st, _, _ = _diff_bits(cg_streams, off_streams)
                    db_cg_nx, _, _ = _diff_bits(cg_next[0][0], off_next[0][0])
                    cg_info = f" cg_diff_bits={db_cg_st + db_cg_nx}"
                    assert torch.equal(cg_streams, off_streams), (
                        f"[{precision} s={shared_ovl} u={up_shard} M={m}] "
                        f"CUDA graph streams NOT bit-identical to flag-OFF (diff_bits={db_cg_st})!"
                    )
                    assert torch.equal(cg_next[0][0], off_next[0][0]), (
                        f"[{precision} s={shared_ovl} u={up_shard} M={m}] "
                        f"CUDA graph next_block_input NOT bit-identical to flag-OFF (diff_bits={db_cg_nx})!"
                    )

                if tp_rank == 0:
                    print(
                        f"  MIXER_AR_OVERLAP [{precision.upper()} TP{tp_size} s={shared_ovl} u={up_shard} M={m:>3}]: "
                        f"streams_bits={db_st}/{tb_st} next_bits={db_nx}/{tb_nx}{cg_info}",
                        flush=True,
                    )

                assert torch.equal(on_streams, off_streams), (
                    f"[{precision} s={shared_ovl} u={up_shard} M={m}] "
                    f"MIXER_AR_OVERLAP streams NOT bit-identical (diff_bits={db_st})!"
                )
                assert torch.equal(on_next[0][0], off_next[0][0]), (
                    f"[{precision} s={shared_ovl} u={up_shard} M={m}] "
                    f"MIXER_AR_OVERLAP next_block_input NOT bit-identical (diff_bits={db_nx})!"
                )

        # torch.compile(fullgraph=True, dynamic=True) check on bf16 s=0 u=0
        if precision == "bf16" and shared_ovl == 0 and up_shard == 0:
            compiled_eager_fg = torch.compile(
                layer_on, backend="eager", fullgraph=True, dynamic=True
            )
            compiled_eager_m1 = torch.compile(
                layer_on, backend="eager", dynamic=True
            )
            compiled_inductor = torch.compile(
                layer_on, fullgraph=True, dynamic=True
            )
            for m in (1, 5, 32):
                g_in = torch.Generator(device="cpu").manual_seed(6600 + m)
                positions = torch.arange(m, dtype=torch.int64, device=device)
                streams_in = (
                    torch.randn(m, NUM_STREAMS * HIDDEN, generator=g_in, dtype=torch.bfloat16) * 0.25
                ).to(device)
                with torch.no_grad():
                    off_streams, off_next = layer_off(positions, streams_in)
                    c_streams, c_next = (
                        compiled_eager_m1 if m <= 4 else compiled_eager_fg
                    )(positions, streams_in)
                    assert torch.equal(c_streams, off_streams), (
                        f"[torch.compile M={m}] streams NOT bit-identical!"
                    )
                    assert c_next is not None and off_next is not None
                    assert torch.equal(c_next[0][0], off_next[0][0])
                    if m >= 5:
                        ind_streams, _ = compiled_inductor(positions, streams_in)
                        rel_ind = (
                            (ind_streams.float() - off_streams.float()).norm()
                            / off_streams.float().norm().clamp_min(1e-6)
                        ).item()
                        assert rel_ind < 5e-3, f"[Inductor M={m}] rel={rel_ind:.2e}"

        del layer_off, layer_on
        gc.collect()
        torch.cuda.empty_cache()

        if tp_rank == 0:
            print(
                f"PASS Part 3 [{precision.upper()} TP{tp_size} shared_ovl={shared_ovl} "
                f"up_shard={up_shard}]: MIXER_AR_OVERLAP=1 bit-identical (0 bit diffs, eager + CG)"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="In-image GPU / 8-Spark test for UP_PROJ_SHARD and MIXER_AR_OVERLAP."
    )
    parser.add_argument(
        "--simulate-1gpu",
        action="store_true",
        help="Run single-GB10 kernel verification only (WORLD_SIZE=1).",
    )
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--master-addr", type=str, default="")
    parser.add_argument("--master-port", type=int, default=29588)
    parser.add_argument("--fabric-if", type=str, default="enp1s0f1np1")
    parser.add_argument("--base-octet", type=int, default=1)
    args = parser.parse_args()

    rank, world_size, local_rank, master_addr, master_port = _resolve_dist_env(args)

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    if world_size > 1:
        # Enable RoCEnante when RDMA devices exist unless user explicitly disabled it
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

    # Part 1 runs standalone simulated-peer CUDA kernel checks on rank 0
    if rank == 0:
        test_roce_wide_residual_fp32_kernel(device)
    if cpu_group is not None:
        dist.barrier(group=cpu_group)

    if world_size > 1 and os.environ.get("VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL") == "1":
        ready = warmup_fused_allreduce_wide_residual(
            hidden_size=HIDDEN, num_streams=NUM_STREAMS, has_mxfp8=True
        )
        assert ready, "Expected RoCEnante fused wide-residual workspace to initialize"
        ws = _get_or_create_workspace(HIDDEN, NUM_STREAMS)
        assert isinstance(ws, RoceWideResidual) and ws.capacity >= 32 and ws.capacity_fp32 >= 32, (
            f"Expected RoceWideResidual.capacity/capacity_fp32 >= 32, got {ws}"
        )

    try:
        test_up_proj_shard_flag_off_vs_on(rank, world_size, device)
        test_mixer_ar_overlap_bit_identical(rank, world_size, device)
        if cpu_group is not None:
            dist.barrier(group=cpu_group)
        if rank == 0:
            print(
                f"\nALL IN-IMAGE TP{world_size} UP_PROJ_SHARD + MIXER_AR_OVERLAP TESTS PASSED!",
                flush=True,
            )
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


if __name__ == "__main__":
    main()
