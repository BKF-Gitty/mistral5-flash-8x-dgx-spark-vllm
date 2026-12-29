#!/usr/bin/env python3
"""Verify opt-in VLLM_MISTRAL5_SM121_DECAY_BETA_GEMV dispatch & accuracy
for TP8 GDP w_decay_beta (20 x 5632 BF16) at M=1..16."""

from __future__ import annotations

import os
from types import SimpleNamespace

import torch

from vllm.models.mistral.mistral_large5.nvidia.gdp import MistralGDPAttention
from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_gemv import (
    warmup_sm121_bf16_gemv,
)


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    os.environ["VLLM_MISTRAL5_SM121_BF16_DECODE"] = "1"
    assert warmup_sm121_bf16_gemv()

    n, k = 20, 5632
    w = (torch.randn((n, k), device=device) * 0.02).to(torch.bfloat16).contiguous()

    called = {"gemv": 0, "ll": 0}

    class _FakeLinear:
        def __init__(self, weight: torch.Tensor) -> None:
            self.weight = weight
            self.quant_method = SimpleNamespace(_use_sm121_bf16_decode=True)

        def __call__(self, x: torch.Tensor):
            called["gemv"] += 1
            out = torch.ops.vllm.ml5_sm121_bf16_gemv(x, self.weight, False)
            return out, None

    dummy = SimpleNamespace(
        ll_bf16_decay_beta=True,
        _sm121_decay_beta_gemv=True,
        w_decay_beta=_FakeLinear(w),
        local_v_heads=5,
        num_householder=3,
        _use_fused_decode_prep=lambda: False,
    )

    for m in (1, 2, 5, 6, 8):
        x = (torch.randn((m, k), device=device) * 0.5).to(torch.bfloat16).contiguous()
        y = MistralGDPAttention._decay_beta(dummy, x)
        ref = torch.mm(x.float(), w.float().T).to(torch.bfloat16)
        max_abs = float((y.float() - ref.float()).abs().max().item())
        assert max_abs <= 1e-2, f"M={m}: max_abs={max_abs}"
    assert called["gemv"] == 5, f"Expected 5 SM121 GEMV calls, got {called}"

    # Verify M > 8 still takes ll_bf16 path (not sm121_bf16_gemv)
    x16 = (torch.randn((16, k), device=device) * 0.5).to(torch.bfloat16).contiguous()
    y16 = MistralGDPAttention._decay_beta(dummy, x16)
    ref16 = torch.mm(x16.float(), w.float().T).to(torch.bfloat16)
    assert y16.shape == (16, n) and float((y16.float() - ref16.float()).abs().max().item()) <= 2e-2
    assert called["gemv"] == 5, "M=16 should have taken ll_bf16, not SM121 GEMV!"
    print("PASS: GDP w_decay_beta SM121 GEMV dispatch & accuracy verified (M=1..8 & M=16).")


if __name__ == "__main__":
    main()
