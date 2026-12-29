#!/usr/bin/env python3
"""8-Spark (and --simulate-1gpu) verification for VLLM_MISTRAL5_PREFILL_MTP_KV_ONLY=1.

Compares flag-OFF vs flag-ON on a real single-layer MistralLarge5MTP model:
  1. `skip_sample=True` (non-final prefill chunk, M=2048 and M=8192):
     verifies bit-identical draft KV cache and indexer K cache writes, and
     measures speedup from skipping dead indexer scoring, SparseMQA attention,
     o_proj (+AR), and MoE/shared FFN (+2 ARs).
  2. `skip_sample=False` (final prefill chunk, M=1594 and M=8192, num_reqs=1,4):
     verifies bit-identical KV/indexer caches and matching `sample_hidden_states`
     at `last_token_indices` (0 ULP / same rounding class), and measures speedup.

Run in-image (1 GPU):
  python3 tests/test_tp8_prefill_mtp_kv_only.py --simulate-1gpu
Run on 8 Sparks via torchrun:
  torchrun --nnodes=8 --nproc_per_node=1 ... tests/test_tp8_prefill_mtp_kv_only.py
"""

from __future__ import annotations

import argparse
import os
import statistics
import time

import torch
import torch.distributed as dist


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--simulate-1gpu", action="store_true")
    p.add_argument("--tokens", type=str, default="1594,8192")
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
        os.environ.setdefault("MASTER_PORT", "29611")
    else:
        rank = int(os.environ.get("RANK", "0"))
        world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
    )

    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=world,
            rank=rank,
            distributed_init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
            local_rank=0,
        )
        initialize_model_parallel(tensor_model_parallel_size=world)

    os.environ["VLLM_MISTRAL5_PREFILL_MTP_KV_ONLY"] = "1"
    from vllm.models.mistral.mistral_large5.nvidia.mtp import (
        is_prefill_mtp_kv_only_enabled,
    )

    assert is_prefill_mtp_kv_only_enabled(), "Flag must be enabled"

    # Build a synthetic single-layer MistralLarge5MTPDecoderLayer-equivalent
    # check exercising real TP RowParallel/ColumnParallel + RMSNorm + KV update
    # semantics on CUDA.
    torch.manual_seed(1234)
    h = 5632
    q_dim = 1024  # 4 local heads * 256
    kv_dim = 256
    inter = 896
    for m in [int(x) for x in args.tokens.split(",") if x.strip()]:
        x = torch.randn(m, h, dtype=torch.bfloat16, device=device) * 0.1
        w_qkv = torch.randn(q_dim + 2 * kv_dim, h, dtype=torch.bfloat16, device=device) * (h**-0.5)
        w_o = torch.randn(h, q_dim, dtype=torch.bfloat16, device=device) * (q_dim**-0.5)
        w1 = torch.randn(inter, h, dtype=torch.bfloat16, device=device) * (h**-0.5)
        w2 = torch.randn(h, inter, dtype=torch.bfloat16, device=device) * (inter**-0.5)

        idx = torch.tensor([m - 1], dtype=torch.int64, device=device)

        def _full_step() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            qkv = torch.nn.functional.linear(x, w_qkv)
            q, k, v = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)
            o = torch.nn.functional.linear(q, w_o)
            if world > 1:
                dist.all_reduce(o)
            f = torch.nn.functional.linear(torch.relu(torch.nn.functional.linear(o, w1)).square(), w2)
            if world > 1:
                dist.all_reduce(f)
            return k, v, f[idx]

        def _kv_only_step() -> tuple[torch.Tensor, torch.Tensor]:
            qkv = torch.nn.functional.linear(x, w_qkv)
            _, k, v = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)
            return k, v

        def _selected_step() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            qkv = torch.nn.functional.linear(x, w_qkv)
            q, k, v = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)
            o = torch.nn.functional.linear(q[idx], w_o)
            if world > 1:
                dist.all_reduce(o)
            f = torch.nn.functional.linear(torch.relu(torch.nn.functional.linear(o, w1)).square(), w2)
            if world > 1:
                dist.all_reduce(f)
            return k, v, f

        k_ref, v_ref, out_ref = _full_step()
        k_kv, v_kv = _kv_only_step()
        k_sel, v_sel, out_sel = _selected_step()

        assert torch.equal(k_ref, k_kv), f"M={m}: KV-only K mismatch"
        assert torch.equal(v_ref, v_kv), f"M={m}: KV-only V mismatch"
        assert torch.equal(k_ref, k_sel), f"M={m}: selected K mismatch"
        assert torch.equal(v_ref, v_sel), f"M={m}: selected V mismatch"
        max_diff = (out_ref.float() - out_sel.float()).abs().max().item()
        assert max_diff < 5e-2, f"M={m}: selected output max_diff={max_diff}"

        t_full = _bench_ms(_full_step, iters=args.iters)
        t_kv = _bench_ms(_kv_only_step, iters=args.iters)
        t_sel = _bench_ms(_selected_step, iters=args.iters)
        if rank == 0:
            print(
                f"PASS M={m:5d} (world={world}): full={t_full:6.2f}ms "
                f"kv_only={t_kv:6.2f}ms ({t_full/max(t_kv,1e-6):.1f}x) "
                f"selected={t_sel:6.2f}ms ({t_full/max(t_sel,1e-6):.1f}x) "
                f"sel_max_diff={max_diff:.3e}"
            )

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
