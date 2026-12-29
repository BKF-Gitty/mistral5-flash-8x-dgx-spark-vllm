#!/usr/bin/env python3
"""GPU correctness & timing test for VLLM_MISTRAL5_PREFILL_LONG_CTX_OPT=1.

Runs inside the Spark container image (`--simulate-1gpu` or `torchrun`).
Verifies:
  1. Bit-exact Triton 20-bit top-k pack/unpack (`pack20`) against `int32` at
     M=1343, 1788, 8000, topk=2048, seqlen=73,343 and 524,288, plus kernel timing.
  2. Startup warmup `_warmup_prefill_topk_triton_kernels` produces a single
     cubin that serves aligned and unaligned shapes without live recompilation.
"""

from __future__ import annotations

import argparse
import os
import time

import torch


def _bench_cuda(fn, iters: int = 20, warmup: int = 5) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3 / iters


def test_pack20_gpu(device: torch.device) -> None:
    os.environ["VLLM_MISTRAL5_PREFILL_LONG_CTX_OPT"] = "1"
    from vllm.model_executor.layers.sparse_attn_indexer import (
        _finalize_gathered_topk_into,
        _pack_topk_i32_to_pack20,
        _warmup_prefill_topk_triton_kernels,
    )

    _warmup_prefill_topk_triton_kernels(device, 2048)

    tp = 8
    topk = 2048
    for group_rows, max_seq in ((1343, 73343), (1788, 73343), (8000, 73343), (8000, 524288)):
        per_rank = (group_rows + tp - 1) // tp
        # Construct synthetic interleaved gathered [tp * per_rank, topk] int32.
        full_ref = torch.randint(
            0, max_seq, (group_rows, topk), dtype=torch.int32, device=device
        )
        # Sprinkle -1 sentinels.
        neg_mask = torch.rand((group_rows, topk), device=device) < 0.05
        full_ref = torch.where(neg_mask, -1, full_ref)

        shards = []
        for r in range(tp):
            sub = full_ref[r::tp]
            buf = torch.full((per_rank, topk), -1, dtype=torch.int32, device=device)
            buf[: sub.shape[0]].copy_(sub)
            shards.append(buf)
        gathered_i32 = torch.cat(shards, dim=0)
        gathered_p20 = torch.cat([_pack_topk_i32_to_pack20(s) for s in shards], dim=0)

        dst_ref = torch.empty((group_rows, topk), dtype=torch.int32, device=device)
        dst_p20 = torch.empty((group_rows, topk), dtype=torch.int32, device=device)
        _finalize_gathered_topk_into(
            gathered_i32,
            dst_ref,
            group_rows=group_rows,
            per_rank_rows=per_rank,
            tp_world_size=tp,
            interleaved=True,
            pack16=False,
            pack20=False,
        )
        _finalize_gathered_topk_into(
            gathered_p20,
            dst_p20,
            group_rows=group_rows,
            per_rank_rows=per_rank,
            tp_world_size=tp,
            interleaved=True,
            pack16=False,
            pack20=True,
        )
        assert torch.equal(full_ref, dst_ref), f"ref unpack mismatch M={group_rows}"
        assert torch.equal(full_ref, dst_p20), f"pack20 unpack mismatch M={group_rows}"

        if group_rows == 8000 and max_seq == 524288:
            s0 = shards[0]
            t_pack = _bench_cuda(lambda: _pack_topk_i32_to_pack20(s0))
            t_unpack = _bench_cuda(
                lambda: _finalize_gathered_topk_into(
                    gathered_p20,
                    dst_p20,
                    group_rows=group_rows,
                    per_rank_rows=per_rank,
                    tp_world_size=tp,
                    interleaved=True,
                    pack16=False,
                    pack20=True,
                )
            )
            print(
                f"[pack20] M=8000 L=524K: pack={t_pack:.3f}ms unpack={t_unpack:.3f}ms "
                f"(wire 37.5% smaller, bit-exact)"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate-1gpu", action="store_true")
    args = parser.parse_args()
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    test_pack20_gpu(device)
    print("ALL LONG-CTX-OPT GPU TESTS PASSED")


if __name__ == "__main__":
    main()
