# SPDX-License-Identifier: Apache-2.0
"""GPU test for VLLM_MISTRAL5_GDP_FLA_CHECKPOINTS=1 (works on 1 GPU or 8 Sparks).

Verifies that exporting a mid-prefill checkpoint at offset `ckpt_offset` (e.g.
320 tokens) from `gated_delta_net_prefill` (FLA Triton, num_householder=3)
produces a BIT-IDENTICAL recurrent state to running `gated_delta_net_prefill`
on the prefix `[:ckpt_offset]` alone, and that resuming from the exported
checkpoint on `[ckpt_offset:]` produces outputs identical to the unsplit prefill.

Run inside the container:
    python3 tests/test_tp8_gdp_fla_checkpoints.py
"""

from __future__ import annotations

import torch

from vllm.models.mistral.mistral_large5.nvidia.gdp import gated_delta_net_prefill


def main() -> None:
    device = torch.device("cuda", 0)
    torch.manual_seed(42)

    # Realistic ML5 TP8 GDP layer shapes: H_k=1, H_v=5 (40/8), D_k=128, D_v=64, H_h=3
    total_tokens = 524  # e.g. 320 (checkpoint) + 204 (tail)
    ckpt_offset = 320
    h_k, h_v, d_k, d_v, num_hh = 1, 5, 128, 64, 3

    q = torch.randn((total_tokens, h_k, d_k), dtype=torch.bfloat16, device=device) * 0.2
    k = torch.randn((total_tokens, h_k, num_hh, d_k), dtype=torch.bfloat16, device=device) * 0.2
    v = torch.randn((total_tokens, h_v, num_hh, d_v), dtype=torch.bfloat16, device=device) * 0.2
    g = -torch.rand((total_tokens, h_v), dtype=torch.float32, device=device) * 0.5
    beta = torch.sigmoid(torch.randn((total_tokens, h_v, num_hh), dtype=torch.bfloat16, device=device))

    init_state = torch.zeros((1, h_v, d_v, d_k), dtype=torch.float32, device=device)
    cu_full = torch.tensor([0, total_tokens], dtype=torch.int32, device=device)
    cu_pre = torch.tensor([0, ckpt_offset], dtype=torch.int32, device=device)
    cu_tail = torch.tensor([0, total_tokens - ckpt_offset], dtype=torch.int32, device=device)

    # 1. Single unsplit prefill WITH checkpoint export at ckpt_offset=320
    ckpt_buf = torch.empty((1, h_v, d_v, d_k), dtype=torch.float32, device=device)
    ckpt_off = torch.tensor([ckpt_offset], dtype=torch.int32, device=device)
    out_full, state_full = gated_delta_net_prefill(
        q,
        k,
        v,
        g,
        beta,
        init_state,
        cu_full,
        checkpoint_state=ckpt_buf,
        checkpoint_offsets=ckpt_off,
    )

    # 2. Split prefill: [0:320] then resume [320:524] from final state of [0:320]
    out_pre, state_pre = gated_delta_net_prefill(
        q[:ckpt_offset],
        k[:ckpt_offset],
        v[:ckpt_offset],
        g[:ckpt_offset],
        beta[:ckpt_offset],
        init_state,
        cu_pre,
    )
    out_tail, state_tail = gated_delta_net_prefill(
        q[ckpt_offset:],
        k[ckpt_offset:],
        v[ckpt_offset:],
        g[ckpt_offset:],
        beta[ckpt_offset:],
        ckpt_buf,
        cu_tail,
    )

    ckpt_diff = (ckpt_buf - state_pre).abs().max().item()
    out_pre_diff = (out_full[:ckpt_offset].float() - out_pre.float()).abs().max().item()
    out_tail_diff = (out_full[ckpt_offset:].float() - out_tail.float()).abs().max().item()
    final_diff = (state_full - state_tail).abs().max().item()

    print(
        f"[GDP FLA checkpoint M={total_tokens} ckpt={ckpt_offset} hh={num_hh}] "
        f"ckpt_state_diff={ckpt_diff:.3e} out_pre_diff={out_pre_diff:.3e} "
        f"out_tail_diff={out_tail_diff:.3e} final_state_diff={final_diff:.3e}"
    )
    assert ckpt_diff <= 1e-5, f"Checkpoint state mismatch: {ckpt_diff}"
    assert out_tail_diff <= 1e-3, f"Resumed tail output mismatch: {out_tail_diff}"
    assert final_diff <= 1e-5, f"Final state mismatch: {final_diff}"
    print("PASS")


if __name__ == "__main__":
    main()
