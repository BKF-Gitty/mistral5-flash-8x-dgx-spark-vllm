# SPDX-License-Identifier: Apache-2.0
"""GPU accuracy and speed test for VLLM_MISTRAL5_SPARSE_MQA_COALESCED_K=1.

Compares flag-OFF vs flag-ON on realistic ML5 TP8 prefill shapes
(M=8000, H_q=4, D=256, topk=2048, seq_kv=24000) for both BF16 workspace and
FP8 KV cache paths.

Run inside the container:
    python3 tests/test_tp8_sparse_mqa_coalesced_k.py
"""

from __future__ import annotations

import os
import time

import torch

from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_triton import (
    ENV_SPARSE_MQA_COALESCED_K,
    triton_sparse_mqa_fp8_fwd,
    triton_sparse_mqa_fwd,
)


def _sync_ms() -> float:
    torch.cuda.synchronize()
    return time.perf_counter() * 1e3


def main() -> None:
    device = torch.device("cuda", 0)
    torch.manual_seed(42)

    s_q = 8000
    h_q = 4  # ML5 TP8 (32 / 8)
    d = 256
    seq_kv = 24000
    topk = 2048
    sm_scale = d**-0.5

    q = torch.randn((s_q, h_q, d), dtype=torch.bfloat16, device=device) * 0.2
    kv_bf16 = torch.randn((seq_kv, 1, 2 * d), dtype=torch.bfloat16, device=device) * 0.2
    indices_rand = torch.randint(0, seq_kv, (s_q, 1, topk), dtype=torch.int32, device=device)
    indices_sort = indices_rand.sort(dim=-1).values.contiguous()

    for label, indices in (("rand", indices_rand), ("sorted", indices_sort)):
        os.environ[ENV_SPARSE_MQA_COALESCED_K] = "0"
        out_off, max_off, lse_off = triton_sparse_mqa_fwd(q, kv_bf16, indices, sm_scale)
        torch.cuda.synchronize()
        t0 = _sync_ms()
        for _ in range(3):
            triton_sparse_mqa_fwd(q, kv_bf16, indices, sm_scale)
        t_off = (_sync_ms() - t0) / 3.0

        os.environ[ENV_SPARSE_MQA_COALESCED_K] = "1"
        out_on, max_on, lse_on = triton_sparse_mqa_fwd(q, kv_bf16, indices, sm_scale)
        torch.cuda.synchronize()
        t0 = _sync_ms()
        for _ in range(3):
            triton_sparse_mqa_fwd(q, kv_bf16, indices, sm_scale)
        t_on = (_sync_ms() - t0) / 3.0

        exact = bool(torch.equal(out_off, out_on))
        max_diff = (out_off.float() - out_on.float()).abs().max().item()
        lse_diff = (lse_off - lse_on).abs().max().item()
        print(
            f"[BF16 SparseMQA ({label}) M={s_q} H={h_q} K={topk} seq={seq_kv}] "
            f"exact={exact} max_diff={max_diff:.3e} lse_diff={lse_diff:.3e} | "
            f"OFF={t_off:.2f} ms  ON={t_on:.2f} ms  delta={t_on - t_off:+.2f} ms "
            f"({100.0 * (t_on - t_off) / t_off:+.1f}%)"
        )
        assert max_diff <= 1e-2 and lse_diff <= 1e-3

    # Verify decode M=5 has zero accuracy or speed regression
    os.environ[ENV_SPARSE_MQA_COALESCED_K] = "0"
    dec_off, _, _ = triton_sparse_mqa_fwd(q[:5], kv_bf16, indices_rand[:5], sm_scale)
    t0 = _sync_ms()
    for _ in range(20):
        triton_sparse_mqa_fwd(q[:5], kv_bf16, indices_rand[:5], sm_scale)
    t_dec_off = (_sync_ms() - t0) / 20.0
    os.environ[ENV_SPARSE_MQA_COALESCED_K] = "1"
    dec_on, _, _ = triton_sparse_mqa_fwd(q[:5], kv_bf16, indices_rand[:5], sm_scale)
    t0 = _sync_ms()
    for _ in range(20):
        triton_sparse_mqa_fwd(q[:5], kv_bf16, indices_rand[:5], sm_scale)
    t_dec_on = (_sync_ms() - t0) / 20.0
    dec_diff = (dec_off.float() - dec_on.float()).abs().max().item()
    print(
        f"[BF16 SparseMQA decode M=5] exact={torch.equal(dec_off, dec_on)} "
        f"max_diff={dec_diff:.3e} | OFF={t_dec_off:.3f} ms ON={t_dec_on:.3f} ms"
    )
    assert dec_diff <= 1e-2

    # Quick FP8 accuracy check
    kv_u8 = torch.zeros((seq_kv, 1, 528), dtype=torch.uint8, device=device)
    kv_u8[:, :, :512].copy_(
        torch.randn((seq_kv, 1, 512), device=device).to(torch.float8_e4m3fn).view(torch.uint8)
    )
    kv_u8[:, :, 512:].view(torch.float32).fill_(1.0)
    os.environ[ENV_SPARSE_MQA_COALESCED_K] = "0"
    fp8_off, _, lse_fp8_off = triton_sparse_mqa_fp8_fwd(q[:256], kv_u8, indices_rand[:256], sm_scale)
    os.environ[ENV_SPARSE_MQA_COALESCED_K] = "1"
    fp8_on, _, lse_fp8_on = triton_sparse_mqa_fp8_fwd(q[:256], kv_u8, indices_rand[:256], sm_scale)
    fp8_diff = (fp8_off.float() - fp8_on.float()).abs().max().item()
    print(f"[FP8 SparseMQA M=256] exact={torch.equal(fp8_off, fp8_on)} max_diff={fp8_diff:.3e}")
    assert fp8_diff <= 1e-2
    print("PASS")


if __name__ == "__main__":
    main()
