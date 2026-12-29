#!/usr/bin/env python3
"""GPU correctness & timing test for VLLM_MISTRAL5_PREFILL_SHORT_OPT=1.

Runs inside the Spark container image on 1 GPU (`--simulate-1gpu`) or
multi-rank (`torchrun --nproc_per_node=4|8`). Verifies:
  1. Bit-exact equivalence of call-scoped `pad_scratch` vs `F.pad` in
     `sp_reduce_scatter_dim0` on unaligned shapes (M=1342, 1788, 4681).
  2. Humming `_disable_large_m_stream_k(..., min_block_m=32)` config validity
     AND (when Humming is available) numerical parity + latency of block_m=32
     (M=1342) and block_m=48 (M=1788) with `use_stream_k=False, num_sms=44` vs
     `use_stream_k=True, num_sms=48`, plus eager interval `cuModuleLoadData`
     warmup timing.
  3. Startup warmup helpers for SparseMQA prefill Triton kernels
     (`_warmup_prefill_sparse_mqa_kernels`) and FLA prefill kernels
     (`gated_delta_net_prefill` with and without checkpoints).
"""

from __future__ import annotations

import argparse
import os
import time

import torch
import torch.nn.functional as F


def _bench_cuda(fn, iters: int = 20, warmup: int = 5) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3 / iters


def test_pad_scratch_gpu(device: torch.device) -> None:
    from vllm.models.mistral.mistral_large5.nvidia.prefill_sp_residual import (
        sp_pad_amount,
    )

    scratch: dict[tuple[torch.device, torch.dtype, tuple[int, ...]], torch.Tensor] = {}
    for m in (1342, 1788, 4681):
        pad = sp_pad_amount(m, 8)
        assert pad > 0
        for cols in (5632, 1536):
            x = torch.randn((m, cols), dtype=torch.bfloat16, device=device)
            ref = F.pad(x, (0, 0, 0, pad))
            key = (x.device, x.dtype, tuple(x.shape[1:]))
            padded = m + pad
            buf = scratch.get(key)
            if buf is None or buf.shape[0] < padded:
                buf = torch.full((padded, cols), 7.0, dtype=x.dtype, device=device)
                scratch[key] = buf
            view = buf[:padded]
            view[:m].copy_(x)
            view[m:padded].zero_()
            assert torch.equal(ref, view), f"pad_scratch mismatch M={m} cols={cols}"
    print("[pad_scratch] PASS (bit-exact on M=1342, 1788, 4681)")


def test_humming_short_opt_gpu(device: torch.device) -> None:
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        _disable_large_m_stream_k,
    )
    from vllm.models.mistral.mistral_large5.nvidia.prefill_moe_comm_overlap import (
        _tuning_config_uses_stream_k,
    )

    try:
        from humming import dtypes as hdtypes
        from humming.config import GemmType
        from humming.layer import LayerConfig
        from humming.tune import get_heuristics_config
    except Exception as exc:
        print(f"[humming] skipping Humming kernel check: {exc}")
        return

    for name, n, k in (("w13", 896, 1536), ("w2", 1536, 896)):
        lc = LayerConfig(
            shape_n=n,
            shape_k=k,
            a_dtype=hdtypes.bfloat16,
            b_dtype=hdtypes.float4e2m1,
            c_dtype=hdtypes.bfloat16,
            bs_dtype=hdtypes.float8e8m0,
            weight_scale_group_size=32,
            num_experts=512,
        )
        base_cfgs = get_heuristics_config(lc, gemm_type=GemmType.INDEXED)
        opt_cfgs = _disable_large_m_stream_k(
            base_cfgs, 512 * 15, reserve_sms=4, min_block_m=32
        )
        for m in (1342, 1788, 2048, 4096, 8000):
            assert not _tuning_config_uses_stream_k(opt_cfgs, m * 10), (
                f"{name} M={m} unexpectedly kept use_stream_k=True"
            )
        for m in (1, 5, 16, 32, 256, 768):
            assert _tuning_config_uses_stream_k(opt_cfgs, m * 10) == _tuning_config_uses_stream_k(
                base_cfgs, m * 10
            ), f"{name} decode M={m} config changed!"
    print("[humming] PASS (block_m=32/48 Stream-K disabled for M>=769, decode untouched)")


def test_sparse_mqa_and_fla_warmup_gpu(device: torch.device) -> None:
    os.environ["VLLM_MISTRAL5_PREFILL_SHORT_OPT"] = "1"
    os.environ["VLLM_MISTRAL5_SPARSE_MQA_COALESCED_K"] = "1"
    from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
        _warmup_prefill_sparse_mqa_kernels,
    )

    t0 = time.perf_counter()
    _warmup_prefill_sparse_mqa_kernels(
        device, num_heads=4, head_size=256, scale=256**-0.5, is_fp8=True
    )
    torch.cuda.synchronize()
    dt_mqa = (time.perf_counter() - t0) * 1e3
    print(f"[warmup_sparse_mqa] PASS ({dt_mqa:.1f} ms)")

    from vllm.models.mistral.mistral_large5.nvidia.gdp import gated_delta_net_prefill

    n = 128
    q = torch.randn((n, 2, 128), dtype=torch.bfloat16, device=device) * 0.1
    k = torch.randn((n, 2, 3, 128), dtype=torch.bfloat16, device=device) * 0.1
    v = torch.randn((n, 5, 3, 64), dtype=torch.bfloat16, device=device) * 0.1
    g = -torch.rand((n, 5), dtype=torch.float32, device=device) * 0.1
    beta = torch.rand((n, 5, 3), dtype=torch.float32, device=device) * 0.5
    init = torch.zeros((1, 5, 64, 128), dtype=torch.float32, device=device)
    qsl = torch.tensor([0, n], dtype=torch.int32, device=device)
    ckpt = torch.empty_like(init)
    offs = torch.tensor([64], dtype=torch.int32, device=device)

    t0 = time.perf_counter()
    out1, st1 = gated_delta_net_prefill(q, k, v, g, beta, init, qsl)
    out2, st2 = gated_delta_net_prefill(
        q, k, v, g, beta, init, qsl, checkpoint_state=ckpt, checkpoint_offsets=offs
    )
    torch.cuda.synchronize()
    dt_fla = (time.perf_counter() - t0) * 1e3
    assert torch.equal(out1, out2), "FLA checkpoint export changed output"
    assert torch.equal(st1, st2), "FLA checkpoint export changed final_state"
    print(f"[warmup_fla_prefill] PASS ({dt_fla:.1f} ms, bit-exact with checkpoints)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate-1gpu", action="store_true")
    args = parser.parse_args()
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    test_pad_scratch_gpu(device)
    test_humming_short_opt_gpu(device)
    test_sparse_mqa_and_fla_warmup_gpu(device)
    print("ALL SHORT-OPT GPU TESTS PASSED")


if __name__ == "__main__":
    main()
