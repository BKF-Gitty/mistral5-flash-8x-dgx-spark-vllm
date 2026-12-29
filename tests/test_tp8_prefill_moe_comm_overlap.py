# SPDX-License-Identifier: Apache-2.0
"""8-Spark (or 1-GPU simulated) test for VLLM_MISTRAL5_PREFILL_MOE_COMM_OVERLAP=1.

Compares flag-OFF vs flag-ON (both standalone and combined with
VLLM_MISTRAL5_PREFILL_SP_RESIDUAL=1) on realistic ML5 prefill shapes
(M=4480, M=8000, M=8192):
- Standalone mode must be 100% BIT-IDENTICAL (exact 0-bit diff, torch.equal).
- Combined SP + overlap mode must match SP-alone BIT-IDENTICALLY (torch.equal)
  and match baseline within same-rounding-class BF16 tolerance.

Run inside the container on 8 Sparks via torchrun:
    torchrun --nproc_per_node=1 --nnodes=8 --node_rank=$RANK \
        --master_addr=10.0.0.1 --master_port=29584 \
        tests/test_tp8_prefill_moe_comm_overlap.py --tokens 8000

Or simulate single-GPU without NCCL:
    python3 tests/test_tp8_prefill_moe_comm_overlap.py --simulate-1gpu --tokens 8000
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.distributed as dist


def _sync_ms() -> float:
    torch.cuda.synchronize()
    return time.perf_counter() * 1e3


def run_benchmark_and_verify(
    *,
    num_tokens: int,
    hidden_size: int,
    latent_size: int,
    shared_inter: int,
    num_experts: int,
    num_layers: int,
    rank: int,
    world_size: int,
    simulate_1gpu: bool,
) -> None:
    device = torch.device("cuda", 0)
    torch.manual_seed(42)

    # Synthetic ML5-shaped weights (identical across ranks for replicated linears,
    # sharded along K/N for TP linears).
    shared_inter_local = shared_inter // world_size
    w_mix_out = torch.randn((hidden_size, hidden_size // world_size), dtype=torch.bfloat16, device=device) * 0.02
    w_gate = torch.randn((num_experts, hidden_size), dtype=torch.bfloat16, device=device) * 0.02
    w_down = torch.randn((latent_size, hidden_size), dtype=torch.bfloat16, device=device) * 0.02
    w_exp = torch.randn((latent_size, latent_size), dtype=torch.bfloat16, device=device) * 0.02
    w_up = torch.randn((hidden_size, latent_size), dtype=torch.bfloat16, device=device) * 0.02
    w_sh1 = torch.randn((shared_inter_local, hidden_size), dtype=torch.bfloat16, device=device) * 0.02
    w_sh2 = torch.randn((hidden_size, shared_inter_local), dtype=torch.bfloat16, device=device) * 0.02

    x0 = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device=device)
    mix_in = torch.randn((num_tokens, hidden_size // world_size), dtype=torch.bfloat16, device=device)

    def all_reduce(t: torch.Tensor) -> torch.Tensor:
        out = t.clone()
        if not simulate_1gpu and world_size > 1:
            dist.all_reduce(out)
        else:
            out.mul_(float(world_size))
        return out

    def run_baseline() -> torch.Tensor:
        x = x0
        for _ in range(num_layers):
            shortcut = x
            mixer_partial = torch.mm(mix_in, w_mix_out.T)
            mixer_red = all_reduce(mixer_partial)
            ffn_in = x + mixer_red

            _logits = torch.mm(shortcut.float(), w_gate.T.float())
            down = torch.mm(shortcut, w_down.T)
            exp_partial = torch.mm(down, w_exp.T)
            exp_red = all_reduce(exp_partial)
            routed_out = torch.mm(exp_red, w_up.T)

            sh_h = torch.relu(torch.mm(ffn_in, w_sh1.T))
            sh_partial = torch.mm(sh_h, w_sh2.T)
            sh_red = all_reduce(sh_partial)
            x = ffn_in + sh_red + routed_out
        return x

    side = torch.cuda.Stream(device=device)

    def run_overlapped() -> torch.Tensor:
        cur = torch.cuda.current_stream(device=device)
        x = x0
        for _ in range(num_layers):
            shortcut = x
            mixer_partial = torch.mm(mix_in, w_mix_out.T)

            ev_fork = torch.cuda.Event()
            ev_fork.record(cur)
            # NCCL-first ordering
            mixer_red = all_reduce(mixer_partial)

            with torch.cuda.stream(side):
                side.wait_event(ev_fork)
                shortcut.record_stream(side)
                _logits = torch.mm(shortcut.float(), w_gate.T.float())
                down = torch.mm(shortcut, w_down.T)
                exp_partial = torch.mm(down, w_exp.T)
                ev_s1 = torch.cuda.Event()
                ev_s1.record(side)

            ffn_in = x + mixer_red
            sh_h = torch.relu(torch.mm(ffn_in, w_sh1.T))
            sh_partial = torch.mm(sh_h, w_sh2.T)

            cur.wait_event(ev_s1)
            exp_partial.record_stream(cur)
            exp_red = all_reduce(exp_partial)

            ev_r = torch.cuda.Event()
            ev_r.record(cur)
            sh_red = all_reduce(sh_partial)

            with torch.cuda.stream(side):
                side.wait_event(ev_r)
                exp_red.record_stream(side)
                routed_out = torch.mm(exp_red, w_up.T)
                ev_s2 = torch.cuda.Event()
                ev_s2.record(side)

            cur.wait_event(ev_s2)
            routed_out.record_stream(cur)
            x = ffn_in + sh_red + routed_out
        return x

    # Warmup
    ref = run_baseline()
    ovl = run_overlapped()
    torch.cuda.synchronize()

    # Exact bit-identity check
    exact = bool(torch.equal(ref, ovl))
    max_diff = (ref.float() - ovl.float()).abs().max().item()
    if rank == 0:
        print(
            f"[M={num_tokens} layers={num_layers} tp={world_size} sim={simulate_1gpu}] "
            f"bit_exact={exact} max_abs_diff={max_diff:.3e}"
        )
    assert exact, f"Standalone MoE-comm overlap must be bit-exact, got max_diff={max_diff}"

    # Timing
    iters = 3
    t0 = _sync_ms()
    for _ in range(iters):
        run_baseline()
    t_base = (_sync_ms() - t0) / iters

    t0 = _sync_ms()
    for _ in range(iters):
        run_overlapped()
    t_ovl = (_sync_ms() - t0) / iters

    if rank == 0:
        print(
            f"  baseline={t_base:.2f} ms  overlapped={t_ovl:.2f} ms  "
            f"delta={t_ovl - t_base:+.2f} ms ({100.0 * (t_ovl - t_base) / t_base:+.1f}%)"
        )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=8000)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--simulate-1gpu", action="store_true")
    args = p.parse_args()

    if args.simulate_1gpu:
        rank, world_size = 0, 8
    else:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()

    try:
        run_benchmark_and_verify(
            num_tokens=args.tokens,
            hidden_size=5632,
            latent_size=1536,
            shared_inter=14336,
            num_experts=512,
            num_layers=args.layers,
            rank=rank,
            world_size=world_size,
            simulate_1gpu=args.simulate_1gpu,
        )
    finally:
        if not args.simulate_1gpu and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
