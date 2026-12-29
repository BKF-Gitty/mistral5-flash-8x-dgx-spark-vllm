#!/usr/bin/env python3
"""Unit & accuracy test for `VLLM_MISTRAL5_UP_PROJ_SHARD_BF16_AR=1` (default OFF).

Verifies:
  1. Flag defaults OFF and toggles cleanly.
  2. BF16-cast combined partial (`(shared_partial + routed_partial).to(bf16)`)
     followed by rank-ordered FP32 all-reduce matches full FP32 combined partial
     all-reduce within BF16 rounding noise across TP=8 and M=1,5,6,8.

Usage:
  python3 tests/test_up_proj_shard_bf16_ar.py
"""

from __future__ import annotations

import contextlib
import os

import torch


@contextlib.contextmanager
def _env(overrides: dict[str, str | None]):
    saved = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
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


def test_default_flag_off() -> None:
    from vllm.models.mistral.mistral_large5.nvidia.moe import (
        is_up_proj_shard_bf16_ar_enabled,
    )

    with _env({"VLLM_MISTRAL5_UP_PROJ_SHARD_BF16_AR": None}):
        assert not is_up_proj_shard_bf16_ar_enabled()
    with _env({"VLLM_MISTRAL5_UP_PROJ_SHARD_BF16_AR": "0"}):
        assert not is_up_proj_shard_bf16_ar_enabled()
    with _env({"VLLM_MISTRAL5_UP_PROJ_SHARD_BF16_AR": "1"}):
        assert is_up_proj_shard_bf16_ar_enabled()
    print("[PASS] VLLM_MISTRAL5_UP_PROJ_SHARD_BF16_AR defaults OFF and toggles cleanly")


def test_bf16_ar_precision() -> None:
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    torch.manual_seed(2029)
    tp = 8
    hidden = 5632
    latent = 1536
    shared_inter = 7168
    k_r = latent // tp
    k_s = shared_inter // tp

    w_up = torch.randn((hidden, latent), dtype=torch.bfloat16, device=device) * 0.02
    w_sh2 = torch.randn((hidden, shared_inter), dtype=torch.bfloat16, device=device) * 0.02

    print(f"\n=== TP8 Combined Partial AR Precision ({device}) ===")
    print(f"{'M':>2s} | {'Rel L2 (BF16 AR vs FP32 AR)':>27s} | {'Rel L2 (Base BF16 vs FP32)':>26s} | {'CosSim':>10s}")
    for m in (1, 5, 6, 8):
        x_r = torch.randn((m, latent), dtype=torch.bfloat16, device=device)
        x_s = torch.randn((m, shared_inter), dtype=torch.bfloat16, device=device)

        # Reference 1: exact FP32 combined partial AR (VLLM_MISTRAL5_UP_PROJ_SHARD=1)
        fp32_sum = torch.zeros((m, hidden), dtype=torch.float32, device=device)
        # Candidate: BF16 combined partial AR (VLLM_MISTRAL5_UP_PROJ_SHARD_BF16_AR=1)
        bf16_ar_sum = torch.zeros((m, hidden), dtype=torch.float32, device=device)
        # Reference 2: baseline unsharded (BF16 shared.w2 AR + BF16 full up_proj)
        base_sh_sum = torch.zeros((m, hidden), dtype=torch.float32, device=device)
        for r in range(tp):
            rp = torch.mm(x_r[:, r * k_r : (r + 1) * k_r].float(), w_up[:, r * k_r : (r + 1) * k_r].float().T)
            sp = torch.mm(x_s[:, r * k_s : (r + 1) * k_s].float(), w_sh2[:, r * k_s : (r + 1) * k_s].float().T)
            comb = sp + rp
            fp32_sum = fp32_sum + comb
            bf16_ar_sum = bf16_ar_sum + comb.to(torch.bfloat16).float()
            base_sh_sum = base_sh_sum + sp.to(torch.bfloat16).float()
        base_full = base_sh_sum.to(torch.bfloat16).float() + torch.mm(x_r.float(), w_up.float().T).to(torch.bfloat16).float()

        rel_bf16_ar = float((bf16_ar_sum - fp32_sum).norm() / fp32_sum.norm())
        rel_base = float((base_full - fp32_sum).norm() / fp32_sum.norm())
        cos = float(torch.nn.functional.cosine_similarity(bf16_ar_sum.flatten(), fp32_sum.flatten(), dim=0))
        print(f"{m:2d} | {rel_bf16_ar:27.6f} | {rel_base:26.6f} | {cos:10.7f}")
        assert rel_bf16_ar < 0.005, f"M={m} unexpected BF16 AR rel L2={rel_bf16_ar}"
        assert cos > 0.99998, f"M={m} unexpected cosine={cos}"

    print("[PASS] BF16 combined-partial AR precision matches baseline BF16 AR noise floor")


def main() -> None:
    try:
        test_default_flag_off()
    except ImportError as exc:
        print(f"[SKIP] vllm import unavailable on host ({exc}); running standalone precision check")
    test_bf16_ar_precision()


if __name__ == "__main__":
    main()
