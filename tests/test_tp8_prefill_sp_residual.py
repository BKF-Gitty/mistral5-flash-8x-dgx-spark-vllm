#!/usr/bin/env python3
"""In-image GPU & 8-Spark distributed verification for
VLLM_MISTRAL5_PREFILL_SP_RESIDUAL=1.

Compares flag-OFF (replicated wide-residual + AllReduce) vs flag-ON (sharded
wide-residual + ReduceScatter/AllGather + packed MoE AG + local routing/down/up)
on exact ML5 Flash BF16 shapes (`H=5632, D=1536, E=512, topk=10, streams=3`)
for aligned (`M=8192`) and unaligned (`M=1594`, `M=3916`) chunk lengths.

Run on 8 Sparks via torchrun:
  torchrun --nnodes=8 --nproc_per_node=1 ... tests/test_tp8_prefill_sp_residual.py
Single-GPU smoke (--simulate-1gpu):
  python3 tests/test_tp8_prefill_sp_residual.py --simulate-1gpu
"""

from __future__ import annotations

import argparse
import os
import statistics
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--simulate-1gpu", action="store_true")
    p.add_argument("--tokens", type=str, default="1594,3916,8192")
    p.add_argument("--iters", type=int, default=5)
    return p.parse_args()


def _bench_ms(fn, warmup: int = 2, iters: int = 5) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(ts)


def main() -> None:
    args = _parse_args()
    if args.simulate_1gpu:
        rank, world = 0, 1
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29612")
    else:
        rank = int(os.environ.get("RANK", "0"))
        world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
        tensor_model_parallel_all_reduce,
    )
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.models.mistral.mistral_large5.nvidia.moe import sigmoid_bias_routing
    from vllm.models.mistral.mistral_large5.nvidia.prefill_sp_residual import (
        _gather_packed_topk,
        sp_all_gather_dim0,
        sp_reduce_scatter_dim0,
        sp_shard_dim0,
    )
    from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
        WideRead,
        WideResidualConnection,
        WideResidualReadout,
        wide_reads,
    )

    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=world,
            rank=rank,
            distributed_init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
            local_rank=0,
        )
        initialize_model_parallel(tensor_model_parallel_size=world)
        _run_body(
            args=args,
            rank=rank,
            world=world,
            device=device,
            RMSNorm=RMSNorm,
            sigmoid_bias_routing=sigmoid_bias_routing,
            _gather_packed_topk=_gather_packed_topk,
            sp_all_gather_dim0=sp_all_gather_dim0,
            sp_reduce_scatter_dim0=sp_reduce_scatter_dim0,
            sp_shard_dim0=sp_shard_dim0,
            WideRead=WideRead,
            WideResidualConnection=WideResidualConnection,
            WideResidualReadout=WideResidualReadout,
            wide_reads=wide_reads,
            tensor_model_parallel_all_reduce=tensor_model_parallel_all_reduce,
        )

    if dist.is_initialized():
        dist.destroy_process_group()


def _run_body(
    *,
    args,
    rank,
    world,
    device,
    RMSNorm,
    sigmoid_bias_routing,
    _gather_packed_topk,
    sp_all_gather_dim0,
    sp_reduce_scatter_dim0,
    sp_shard_dim0,
    WideRead,
    WideResidualConnection,
    WideResidualReadout,
    wide_reads,
    tensor_model_parallel_all_reduce,
) -> None:

    h, lat, n_exp, topk, n_streams = 5632, 1536, 512, 10, 3
    torch.manual_seed(42)
    conn_m = WideResidualConnection(n_streams, 0.25).to(device)
    conn_f = WideResidualConnection(n_streams, 0.25).to(device)
    ro_short = WideResidualReadout(n_streams).to(device)
    ro_out = WideResidualReadout(n_streams).to(device)
    for mod in (conn_m, conn_f, ro_short, ro_out):
        for p in mod.parameters():
            p.data.uniform_(-0.3, 0.3)

    norm_m = RMSNorm(h, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    norm_s = RMSNorm(h, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    norm_f = RMSNorm(h, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    norm_lat = RMSNorm(lat, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    norm_out = RMSNorm(h, eps=1e-6).to(device=device, dtype=torch.bfloat16)

    w_gate = torch.randn(n_exp, h, device=device, dtype=torch.bfloat16) * (h**-0.5)
    bias = torch.randn(n_exp, device=device, dtype=torch.float32) * 0.1
    w_down = torch.randn(lat, h, device=device, dtype=torch.bfloat16) * (h**-0.5)
    w_up = torch.randn(h, lat, device=device, dtype=torch.bfloat16) * (lat**-0.5)

    # Rank-specific weights for mixer/shared/expert partials
    torch.manual_seed(1000 + rank)
    w_mix_r = torch.randn(h, h // max(1, world), device=device, dtype=torch.bfloat16) * (h**-0.5)
    w_sh_r = torch.randn(h, h // max(1, world), device=device, dtype=torch.bfloat16) * (h**-0.5)
    w_exp_r = torch.randn(lat, lat, device=device, dtype=torch.bfloat16) * (lat**-0.5)

    for m in [int(x) for x in args.tokens.split(",") if x.strip()]:
        torch.manual_seed(777 + m)
        hidden = torch.randn(m, h, device=device, dtype=torch.bfloat16) * 0.2
        col_slice = slice(rank * (h // world), (rank + 1) * (h // world))

        def _run_replicated() -> torch.Tensor:
            streams = hidden.repeat(1, n_streams)
            _, ((m_in, _), (s_in, _)) = wide_reads(
                streams, (WideRead(conn_m, norm_m), WideRead(ro_short, norm_s))
            )
            mix_p = F.linear(m_in[:, col_slice], w_mix_r)
            mix_r = tensor_model_parallel_all_reduce(mix_p) if world > 1 else mix_p
            streams, ((f_in, _),) = conn_m.write_and_read(
                streams, mix_r, None, (WideRead(conn_f, norm_f),), reduce_update=False
            )
            sh_p = F.linear(f_in[:, col_slice], w_sh_r)
            sh_r = tensor_model_parallel_all_reduce(sh_p) if world > 1 else sh_p
            g_out = torch.mm(s_in, w_gate.T, out_dtype=torch.float32)
            tw, _ = sigmoid_bias_routing(
                s_in, g_out, topk, True, router_biases=bias, routed_scale=1.0, bias_space="logit"
            )
            down = F.linear(s_in, w_down)
            exp_p = F.linear(down, w_exp_r) * tw.mean(dim=-1, keepdim=True).to(torch.bfloat16)
            exp_r = tensor_model_parallel_all_reduce(exp_p) if world > 1 else exp_p
            up = F.linear(norm_lat(exp_r), w_up)
            _, ((out, _),) = conn_f.write_and_read(
                streams, sh_r, up, (WideRead(ro_out, norm_out),), reduce_update=False
            )
            return out

        def _run_sp() -> torch.Tensor:
            loc_h = sp_shard_dim0(hidden, rank, world)
            loc_streams = loc_h.repeat(1, n_streams)
            _, ((loc_m, _), (loc_s, _)) = wide_reads(
                loc_streams, (WideRead(conn_m, norm_m), WideRead(ro_short, norm_s))
            )
            loc_g = torch.mm(loc_s, w_gate.T, out_dtype=torch.float32)
            loc_tw, loc_ti = sigmoid_bias_routing(
                loc_s, loc_g, topk, True, router_biases=bias, routed_scale=1.0, bias_space="logit"
            )
            loc_down = F.linear(loc_s, w_down)
            tw, _ = _gather_packed_topk(loc_tw, loc_ti, m) if world > 1 else (loc_tw, loc_ti)
            packed = torch.cat((loc_m, loc_down), dim=-1)
            packed_full = sp_all_gather_dim0(packed, m) if world > 1 else packed
            m_in = packed_full[:, :h].contiguous()
            down = packed_full[:, h:].contiguous()
            mix_p = F.linear(m_in[:, col_slice], w_mix_r)
            loc_mix = sp_reduce_scatter_dim0(mix_p, m, world) if world > 1 else mix_p
            loc_streams, ((loc_f, _),) = conn_m.write_and_read(
                loc_streams, loc_mix, None, (WideRead(conn_f, norm_f),), reduce_update=False
            )
            f_in = sp_all_gather_dim0(loc_f, m) if world > 1 else loc_f
            sh_p = F.linear(f_in[:, col_slice], w_sh_r)
            loc_sh = sp_reduce_scatter_dim0(sh_p, m, world) if world > 1 else sh_p
            exp_p = F.linear(down, w_exp_r) * tw.mean(dim=-1, keepdim=True).to(torch.bfloat16)
            loc_exp = sp_reduce_scatter_dim0(exp_p, m, world) if world > 1 else exp_p
            loc_up = F.linear(norm_lat(loc_exp), w_up)
            _, ((loc_out, _),) = conn_f.write_and_read(
                loc_streams, loc_sh, loc_up, (WideRead(ro_out, norm_out),), reduce_update=False
            )
            return sp_all_gather_dim0(loc_out, m) if world > 1 else loc_out

        out_rep = _run_replicated()
        out_sp = _run_sp()
        diff = (out_rep.float() - out_sp.float()).abs()
        max_d = diff.max().item()
        rel_l2 = (diff.norm() / out_rep.float().norm().clamp_min(1e-8)).item()
        assert rel_l2 < 1e-2, f"M={m}: rel_l2={rel_l2} max_d={max_d}"

        t_rep = _bench_ms(_run_replicated, iters=args.iters)
        t_sp = _bench_ms(_run_sp, iters=args.iters)
        if rank == 0:
            print(
                f"PASS M={m:5d} (world={world}): rep={t_rep:6.2f}ms "
                f"sp={t_sp:6.2f}ms (save={t_rep - t_sp:+.2f}ms, {t_rep/max(t_sp,1e-6):.2f}x) "
                f"max_d={max_d:.3e} rel_l2={rel_l2:.3e}"
            )


if __name__ == "__main__":
    main()
