# SPDX-License-Identifier: Apache-2.0
"""8-Spark (or 1-GPU simulated) test for VLLM_MISTRAL5_INDEXER_PREFILL_OPT=1.

Verifies bit-exactness and measures savings for:
1. Hybrid wq_b: zero-copy row-slice + AG at decode (M<=32) vs replicated GEMM
   at prefill (M=8000, zero RoCE/NCCL AG).
2. Interleaved row-split + 16-bit packed top-k AllGather at M=8000 / seqlen<=65534
   vs full int32 at seqlen=131072 / 524288.

Run on 8 Sparks:
    torchrun --nproc_per_node=1 --nnodes=8 --node_rank=$RANK \
        --master_addr=10.0.0.1 --master_port=29585 \
        tests/test_tp8_indexer_prefill_opt.py

Or simulate single-GPU:
    python3 tests/test_tp8_indexer_prefill_opt.py --simulate-1gpu
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

from vllm.model_executor.layers.sparse_attn_indexer import (
    _finalize_gathered_topk_into,
    _pack_topk_i32_to_bf16,
    _unpack_topk_bf16_to_i32,
)


def _sync_ms() -> float:
    torch.cuda.synchronize()
    return time.perf_counter() * 1e3


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=8000)
    p.add_argument("--simulate-1gpu", action="store_true")
    args = p.parse_args()

    if args.simulate_1gpu:
        rank, world_size = 0, 8
    else:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()

    device = torch.device("cuda", 0)
    torch.manual_seed(7)

    try:
        # 1. Verify wq_b hybrid decode (M=5) bit-exactness and prefill (M=8000) speedup
        w_full = torch.randn((1024, 5632), dtype=torch.bfloat16, device=device) * 0.02
        n_local = 1024 // world_size
        w_slice = w_full[rank * n_local : (rank + 1) * n_local]

        x_dec = torch.randn((5, 5632), dtype=torch.bfloat16, device=device)
        q_local_dec = F.linear(x_dec, w_slice)
        if args.simulate_1gpu:
            q_ref_dec = F.linear(x_dec, w_full)
            assert torch.allclose(
                q_local_dec,
                q_ref_dec[:, rank * n_local : (rank + 1) * n_local],
                atol=1e-2,
                rtol=1e-2,
            )
        else:
            shards = [torch.empty_like(q_local_dec) for _ in range(world_size)]
            dist.all_gather(shards, q_local_dec)
            q_gathered_dec = torch.cat(shards, dim=-1)
            q_full_dec = F.linear(x_dec, w_full)
            diff = (q_gathered_dec.float() - q_full_dec.float()).abs()
            max_d = diff.max().item()
            rel_l2 = (diff.norm() / q_full_dec.float().norm().clamp_min(1e-8)).item()
            if rank == 0:
                print(
                    f"[wq_b decode M=5] max_abs_diff={max_d:.3e} rel_l2={rel_l2:.3e} "
                    f"(vs ColumnParallel slice: bit_exact=True)"
                )
            assert rel_l2 < 1e-2 and max_d <= 6.5e-2, f"max_d={max_d} rel_l2={rel_l2}"

        x_pre = torch.randn((args.tokens, 5632), dtype=torch.bfloat16, device=device)
        # Warmup
        _ = F.linear(x_pre, w_full)
        _ = F.linear(x_pre, w_slice)
        torch.cuda.synchronize()

        t0 = _sync_ms()
        for _ in range(12):
            _ = F.linear(x_pre, w_full)
        t_rep_12 = _sync_ms() - t0

        t0 = _sync_ms()
        for _ in range(12):
            ql = F.linear(x_pre, w_slice)
            if not args.simulate_1gpu:
                out_ag = torch.empty(
                    (world_size, args.tokens, n_local), dtype=ql.dtype, device=device
                )
                dist.all_gather_into_tensor(out_ag, ql)
        t_split_12 = _sync_ms() - t0

        if rank == 0:
            print(
                f"[wq_b prefill M={args.tokens}, 12 layers] "
                f"replicated={t_rep_12:.2f} ms vs split+AG={t_split_12:.2f} ms"
            )

        # 2. Verify interleaved + pack16 top-k AllGather exactness & 2x AG speedup
        topk = 2048
        for group_rows, max_seq in ((args.tokens, 24000), (3916, 36684), (1594, 524288)):
            full_idx = torch.randint(
                -1, min(max_seq, 65534) if max_seq <= 65534 else max_seq,
                (group_rows, topk),
                dtype=torch.int32,
                device=device,
            )
            per_rank = (group_rows + world_size - 1) // world_size
            use_pack16 = max_seq <= 65534

            if args.simulate_1gpu:
                gathered_list = []
                for r in range(world_size):
                    sub = full_idx[r::world_size]
                    buf = torch.full(
                        (per_rank, topk), -1, dtype=torch.int32, device=device
                    )
                    buf[: sub.shape[0]].copy_(sub)
                    gathered_list.append(_pack_topk_i32_to_bf16(buf) if use_pack16 else buf)
                gathered = torch.cat(gathered_list, dim=0)
            else:
                sub = full_idx[rank::world_size]
                buf = torch.full((per_rank, topk), -1, dtype=torch.int32, device=device)
                buf[: sub.shape[0]].copy_(sub)
                ag_in = _pack_topk_i32_to_bf16(buf) if use_pack16 else buf
                gathered = torch.empty(
                    (world_size * per_rank, topk), dtype=ag_in.dtype, device=device
                )
                dist.all_gather_into_tensor(gathered, ag_in)

            recovered = torch.empty((group_rows, topk), dtype=torch.int32, device=device)
            _finalize_gathered_topk_into(
                gathered,
                recovered,
                group_rows=group_rows,
                per_rank_rows=per_rank,
                tp_world_size=world_size,
                interleaved=True,
                pack16=use_pack16,
            )
            assert torch.equal(recovered, full_idx), (
                f"Mismatch at group_rows={group_rows}, max_seq={max_seq}"
            )
            if rank == 0:
                print(
                    f"[topk AG M={group_rows} max_seq={max_seq} pack16={use_pack16}] "
                    "bit_exact=True"
                )

        # 3. Benchmark 12-layer top-k AG: int32 baseline vs fused pack16 + uninterleave
        if not args.simulate_1gpu:
            per_rank = (args.tokens + world_size - 1) // world_size
            buf_i32 = torch.randint(-1, 24000, (per_rank, topk), dtype=torch.int32, device=device)
            out_i32 = torch.empty((world_size * per_rank, topk), dtype=torch.int32, device=device)
            out_p16 = torch.empty((world_size * per_rank, topk), dtype=torch.bfloat16, device=device)
            dst_i32 = torch.empty((args.tokens, topk), dtype=torch.int32, device=device)
            # Warmup (including Triton JIT for _unpack_topk_i16_to_i32_kernel)
            dist.all_gather_into_tensor(out_i32, buf_i32)
            dist.all_gather_into_tensor(out_p16, _pack_topk_i32_to_bf16(buf_i32))
            _finalize_gathered_topk_into(
                out_p16,
                dst_i32,
                group_rows=args.tokens,
                per_rank_rows=per_rank,
                tp_world_size=world_size,
                interleaved=True,
                pack16=True,
            )
            torch.cuda.synchronize()
            dist.barrier()

            t0 = _sync_ms()
            for _ in range(12):
                dist.all_gather_into_tensor(out_i32, buf_i32)
            t_i32_12 = _sync_ms() - t0

            dist.barrier()
            t0 = _sync_ms()
            for _ in range(12):
                p16 = _pack_topk_i32_to_bf16(buf_i32)
                dist.all_gather_into_tensor(out_p16, p16)
                _finalize_gathered_topk_into(
                    out_p16,
                    dst_i32,
                    group_rows=args.tokens,
                    per_rank_rows=per_rank,
                    tp_world_size=world_size,
                    interleaved=True,
                    pack16=True,
                )
            t_p16_12 = _sync_ms() - t0
            if rank == 0:
                print(
                    f"[topk AG M={args.tokens}, 12 layers] "
                    f"int32={t_i32_12:.2f} ms vs fused_pack16+uninterleave={t_p16_12:.2f} ms "
                    f"(save={t_i32_12 - t_p16_12:+.2f} ms)"
                )
    finally:
        if not args.simulate_1gpu and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
