#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Bit-equality & CUDA-graph capture/replay test for
VLLM_MISTRAL5_DRAFT_FIRST_STEP_LAST_ROW=1 (selected-row first draft step MTP).

Verifies against today's full-batch path (flag=0):
  1. Default OFF and toggle behavior of `is_draft_first_step_last_row_enabled()`
     and `MistralLarge5MTP.supports_first_step_last_row()`.
  2. Bit-exact 0-diff parity on BOTH outputs AND every single KV/indexer cache
     write across all acceptance depths (`last_token_indices = [0]..[5]` for
     `M=6, num_reqs=1`, and mixed rejections `[0, 7, 15, 23]` for `M=24,
     num_reqs=4`) on both MoE (with and without shortcut) and Dense MTP layers.
  3. Real `TargetDependentARSpeculator._prefill` FULL CUDA Graph capture &
     dynamic-index replay: captures once with `last_token_indices=[0]` (matching
     `SpeculatorCudaGraphManager.capture`), replays across all 6 acceptance
     positions `0..5` (and mutated hidden states / token IDs / positions) with
     0 differing bits on `draft_tokens`, `hidden_states`, `positions`,
     `sample_src_positions`, and all 6 KV + indexer cache rows, while proving
     `o_proj` and `mlp` only process `num_reqs` rows (1 instead of 6; 4 instead
     of 24).
  4. Safe bypass when `skip_sample=True`, `num_tokens == num_reqs`,
     `allow_first_step_last_row=False` (`is_profile=True`), `PIECEWISE` mode,
     or `num_hidden_layers > 1`.

Run inside the vLLM container on one Spark:
    PYTHONPATH=/overlay python3 /tests/test_draft_first_step_last_row.py
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

from vllm.config.compilation import CUDAGraphMode
from vllm.models.mistral.mistral_large5.nvidia.mtp import (
    ENV_DRAFT_FIRST_STEP_LAST_ROW,
    ENV_PREFILL_MTP_KV_ONLY,
    MistralLarge5MTP,
    MistralLarge5MTPDecoderLayer,
    MistralLarge5MTPModel,
    is_draft_first_step_last_row_enabled,
    suppress_draft_first_step_last_row,
)
from vllm.models.mistral.mistral_large5.nvidia.moe import MistralLatentMoE
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)


class _ExactRMSNorm(nn.Module):
    """Row-independent RMSNorm matching vLLM's in-place residual add contract."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.bfloat16))
        self.eps = eps

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is not None:
            residual.add_(x)
            h = residual
        else:
            h = x
        hf = h.float()
        rms = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (hf * rms).to(x.dtype) * self.weight
        if residual is not None:
            return out, residual
        return out


class _RowExactLinear(nn.Module):
    """Row-independent BF16 linear (exact per-row FP32 dot product, matching
    SM121 row-independent decode GEMV so M=1 vs M=6 has 0-bit rounding diff)."""

    def __init__(self, in_features: int, out_features: int, seed: int) -> None:
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(seed)
        w = (torch.randn((out_features, in_features), generator=g) * 0.04).to(
            torch.bfloat16
        )
        self.weight = nn.Parameter(w)
        self.seen_rows: list[int] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen_rows.append(int(x.shape[0]))
        # Per-row exact FP32 dot product via einsum/sum (independent of batch M).
        out_f32 = (x.float().unsqueeze(1) * self.weight.float().unsqueeze(0)).sum(dim=-1)
        return out_f32.to(x.dtype)


class _RecordingSelfAttn(nn.Module):
    """Mirrors `MistralSparseMQAAttention.forward(..., output_token_indices=...)`:
    writes ALL M rows into KV & indexer caches, runs causal self-attention over
    all M rows, slices `output_token_indices` before `o_proj`, and records row
    counts seen before/after slicing."""

    def __init__(self, hidden_size: int, v_size: int, seed: int) -> None:
        super().__init__()
        self.q_proj = _RowExactLinear(hidden_size, v_size, seed + 1)
        self.k_proj = _RowExactLinear(hidden_size, v_size, seed + 2)
        self.v_proj = _RowExactLinear(hidden_size, v_size, seed + 3)
        self.idx_k_proj = _RowExactLinear(hidden_size, 32, seed + 4)
        self.o_proj = _RowExactLinear(v_size, hidden_size, seed + 5)
        self.register_buffer(
            "kv_cache_k", torch.zeros((64, v_size), dtype=torch.bfloat16)
        )
        self.register_buffer(
            "kv_cache_v", torch.zeros((64, v_size), dtype=torch.bfloat16)
        )
        self.register_buffer(
            "indexer_k_cache", torch.zeros((64, 32), dtype=torch.bfloat16)
        )
        self.seen_attn_rows: list[int] = []
        self.seen_oproj_rows: list[int] = []

    def reset_caches(self) -> None:
        self.kv_cache_k.zero_()
        self.kv_cache_v.zero_()
        self.indexer_k_cache.zero_()

    def forward(
        self,
        hidden_states: torch.Tensor,
        normed_hidden_states: torch.Tensor | None = None,
        *,
        output_token_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del normed_hidden_states
        m = int(hidden_states.shape[0])
        self.seen_attn_rows.append(m)
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        ik = self.idx_k_proj(hidden_states)

        # Write ALL M rows to KV cache and indexer K cache (must be preserved!).
        self.kv_cache_k[:m].copy_(k)
        self.kv_cache_v[:m].copy_(v)
        self.indexer_k_cache[:m].copy_(ik)

        # Causal attention over all M rows (exact per-row FP32).
        scale = float(q.shape[-1]) ** -0.5
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale
        causal = torch.triu(
            torch.full((m, m), float("-inf"), device=q.device, dtype=torch.float32),
            diagonal=1,
        )
        probs = torch.softmax(scores + causal, dim=-1)
        attn_out = torch.matmul(probs, v.float()).to(hidden_states.dtype)

        if output_token_indices is not None:
            idx = (
                output_token_indices
                if output_token_indices.dtype == torch.int64
                else output_token_indices.long()
            )
            attn_out = attn_out.index_select(0, idx)

        self.seen_oproj_rows.append(int(attn_out.shape[0]))
        return self.o_proj(attn_out)


class _RecordingMockMoE(MistralLatentMoE):
    """Subclass of `MistralLatentMoE` so `isinstance(self.mlp, MistralLatentMoE)`
    exercises the exact MoE branch inside `MistralLarge5MTPDecoderLayer`."""

    def __init__(self, hidden_size: int, has_shortcut: bool, seed: int) -> None:
        nn.Module.__init__(self)
        self.shortcut_norm = _ExactRMSNorm(hidden_size) if has_shortcut else None
        self.routed_proj = _RowExactLinear(hidden_size, hidden_size, seed + 10)
        self.shared_proj = _RowExactLinear(hidden_size, hidden_size, seed + 11)
        self.seen_rows: list[int] = []

    def forward(  # type: ignore[override]
        self,
        ffn_input: torch.Tensor,
        routed_input: torch.Tensor,
        router_input: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del router_input
        self.seen_rows.append(int(ffn_input.shape[0]))
        routed = torch.relu(self.routed_proj(routed_input)).pow(2).clamp(max=7.0)
        shared = torch.relu(self.shared_proj(ffn_input)).pow(2).clamp(max=7.0)
        return routed, shared


class _RecordingMockDenseFFN(nn.Module):
    def __init__(self, hidden_size: int, seed: int) -> None:
        super().__init__()
        self.w1 = _RowExactLinear(hidden_size, hidden_size * 2, seed + 20)
        self.w2 = _RowExactLinear(hidden_size * 2, hidden_size, seed + 21)
        self.seen_rows: list[int] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen_rows.append(int(x.shape[0]))
        h = torch.relu(self.w1(x)).pow(2).clamp(max=7.0)
        return self.w2(h)


class _RowExactEagleLinear(nn.Module):
    def __init__(self, hidden_size: int, seed: int) -> None:
        super().__init__()
        self.proj = _RowExactLinear(hidden_size * 2, hidden_size, seed + 30)

    def forward(
        self, inputs_embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        return self.proj(torch.cat((inputs_embeds, hidden_states), dim=-1))


class _EagerMTPModel(MistralLarge5MTPModel):
    """Subclass inheriting real `MistralLarge5MTPModel.forward` and
    `forward_prefill_fast` while using standard `nn.Module.__call__` (bypassing
    `@support_torch_compile`'s wrapper state in unit tests)."""

    __call__ = nn.Module.__call__


def _build_mock_mtp(
    device: torch.device,
    *,
    hidden_size: int = 128,
    vocab_size: int = 256,
    is_moe: bool = True,
    has_shortcut: bool = True,
    num_layers: int = 1,
    seed: int = 42,
) -> MistralLarge5MTP:
    """Build a real `MistralLarge5MTP` / `MistralLarge5MTPModel` /
    `MistralLarge5MTPDecoderLayer` stack wired with deterministic row-exact
    submodules so M=1 vs M=6 exact bit-equality and CUDA graph capture are
    verified against the real `mtp.py` control flow."""
    layer_offset = 40
    cfg = SimpleNamespace(
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        vocab_size=vocab_size,
        rms_norm_eps=1e-6,
    )

    inner = nn.Module.__new__(_EagerMTPModel)
    nn.Module.__init__(inner)
    inner.config = cfg
    inner.layer_offset = layer_offset
    g = torch.Generator(device="cpu").manual_seed(seed)
    emb = nn.Embedding(vocab_size, hidden_size)
    emb.weight.data.copy_((torch.randn((vocab_size, hidden_size), generator=g) * 0.2).to(torch.bfloat16))
    inner.embed_tokens = emb
    inner.norm_e = _ExactRMSNorm(hidden_size)
    inner.norm_h = _ExactRMSNorm(hidden_size)
    inner.eagle_linear = _RowExactEagleLinear(hidden_size, seed)
    inner.norm = _ExactRMSNorm(hidden_size)

    layers: dict[str, nn.Module] = {}
    for i in range(num_layers):
        dec = nn.Module.__new__(MistralLarge5MTPDecoderLayer)
        nn.Module.__init__(dec)
        dec.input_layernorm = _ExactRMSNorm(hidden_size)
        dec.post_attention_layernorm = _ExactRMSNorm(hidden_size)
        dec.self_attn = _RecordingSelfAttn(hidden_size, hidden_size // 2, seed + i * 100)
        dec.has_shortcut = has_shortcut
        if is_moe:
            dec.mlp = _RecordingMockMoE(hidden_size, has_shortcut, seed + i * 100)
        else:
            dec.mlp = _RecordingMockDenseFFN(hidden_size, seed + i * 100)
        layers[str(layer_offset + i)] = dec
    inner.layers = nn.ModuleDict(layers)

    mtp = nn.Module.__new__(MistralLarge5MTP)
    nn.Module.__init__(mtp)
    mtp.config = cfg
    mtp.layer_offset = layer_offset
    mtp.model = inner
    mtp.to(device=device)
    return mtp


def _assert_bit_equal(a: torch.Tensor, b: torch.Tensor, label: str) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype, (label, a.shape, b.shape, a.dtype, b.dtype)
    if a.dtype == torch.bfloat16:
        diffs = int((a.view(torch.int16) != b.view(torch.int16)).sum().item())
    else:
        diffs = int((a != b).sum().item())
    assert diffs == 0, f"{label}: expected 0 differing bits, got {diffs}"


def test_section_1_flags_and_support(device: torch.device) -> None:
    prev = os.environ.pop(ENV_DRAFT_FIRST_STEP_LAST_ROW, None)
    try:
        assert not is_draft_first_step_last_row_enabled(), "Flag must default OFF"
        mtp_1 = _build_mock_mtp(device, num_layers=1)
        mtp_2 = _build_mock_mtp(device, num_layers=2)
        assert not mtp_1.supports_first_step_last_row()

        os.environ[ENV_DRAFT_FIRST_STEP_LAST_ROW] = "1"
        assert is_draft_first_step_last_row_enabled()
        assert mtp_1.supports_first_step_last_row()
        assert not mtp_2.supports_first_step_last_row(), "Multi-layer MTP must not enable"

        os.environ[ENV_DRAFT_FIRST_STEP_LAST_ROW] = "0"
        assert not mtp_1.supports_first_step_last_row()
    finally:
        if prev is None:
            os.environ.pop(ENV_DRAFT_FIRST_STEP_LAST_ROW, None)
        else:
            os.environ[ENV_DRAFT_FIRST_STEP_LAST_ROW] = prev
    print("PASS 1: Flag default-OFF, toggle, and 1-layer support checks verified")


def test_section_2_mtp_bit_exactness(device: torch.device) -> None:
    for cfg_name, is_moe, has_shortcut in [
        ("MoE+shortcut", True, True),
        ("MoE-no-shortcut", True, False),
        ("Dense", False, False),
    ]:
        mtp = _build_mock_mtp(
            device, is_moe=is_moe, has_shortcut=has_shortcut, seed=100
        )
        layer = mtp.model.layers[str(mtp.layer_offset)]

        # Case A: M=6, num_reqs=1 across ALL 6 acceptance depths 0..5
        g = torch.Generator(device="cpu").manual_seed(77)
        input_ids = torch.randint(0, 256, (6,), generator=g, dtype=torch.int64).to(device)
        positions = torch.arange(100, 106, dtype=torch.int64, device=device)
        hidden = (torch.randn((6, 128), generator=g) * 0.5).to(torch.bfloat16).to(device)

        layer.self_attn.reset_caches()
        full_out = mtp.forward(input_ids, positions, hidden)
        kv_k_ref = layer.self_attn.kv_cache_k[:6].clone()
        kv_v_ref = layer.self_attn.kv_cache_v[:6].clone()
        ik_ref = layer.self_attn.indexer_k_cache[:6].clone()

        for accept_idx in range(6):
            idx = torch.tensor([accept_idx], dtype=torch.int64, device=device)
            layer.self_attn.reset_caches()
            layer.self_attn.seen_attn_rows.clear()
            layer.self_attn.seen_oproj_rows.clear()
            layer.mlp.seen_rows.clear()

            sel_out = mtp.forward_prefill_fast(
                input_ids,
                positions,
                hidden,
                skip_sample=False,
                output_token_indices=idx,
            )
            assert sel_out is not None
            _assert_bit_equal(sel_out, full_out[idx], f"{cfg_name} M=6 idx={accept_idx} out")
            _assert_bit_equal(layer.self_attn.kv_cache_k[:6], kv_k_ref, f"{cfg_name} kv_k")
            _assert_bit_equal(layer.self_attn.kv_cache_v[:6], kv_v_ref, f"{cfg_name} kv_v")
            _assert_bit_equal(layer.self_attn.indexer_k_cache[:6], ik_ref, f"{cfg_name} idx_k")
            assert layer.self_attn.seen_attn_rows == [6]
            assert layer.self_attn.seen_oproj_rows == [1]
            assert layer.mlp.seen_rows == [1]

        # Case B: M=24, num_reqs=4 with mixed rejection depths
        input_ids24 = torch.randint(0, 256, (24,), generator=g, dtype=torch.int64).to(device)
        positions24 = torch.arange(200, 224, dtype=torch.int64, device=device)
        hidden24 = (torch.randn((24, 128), generator=g) * 0.5).to(torch.bfloat16).to(device)
        idx4 = torch.tensor([0, 7, 15, 23], dtype=torch.int64, device=device)

        layer.self_attn.reset_caches()
        full24 = mtp.forward(input_ids24, positions24, hidden24)
        kv_k_ref24 = layer.self_attn.kv_cache_k[:24].clone()
        kv_v_ref24 = layer.self_attn.kv_cache_v[:24].clone()
        ik_ref24 = layer.self_attn.indexer_k_cache[:24].clone()

        layer.self_attn.reset_caches()
        layer.self_attn.seen_attn_rows.clear()
        layer.self_attn.seen_oproj_rows.clear()
        layer.mlp.seen_rows.clear()
        sel24 = mtp.forward_prefill_fast(
            input_ids24,
            positions24,
            hidden24,
            skip_sample=False,
            output_token_indices=idx4,
        )
        assert sel24 is not None
        _assert_bit_equal(sel24, full24[idx4], f"{cfg_name} M=24 batch=4 out")
        _assert_bit_equal(layer.self_attn.kv_cache_k[:24], kv_k_ref24, f"{cfg_name} M=24 kv_k")
        _assert_bit_equal(layer.self_attn.kv_cache_v[:24], kv_v_ref24, f"{cfg_name} M=24 kv_v")
        _assert_bit_equal(layer.self_attn.indexer_k_cache[:24], ik_ref24, f"{cfg_name} M=24 idx_k")
        assert layer.self_attn.seen_attn_rows == [24]
        assert layer.self_attn.seen_oproj_rows == [4]
        assert layer.mlp.seen_rows == [4]

    print("PASS 2: Bit-exact 0-diff outputs + all KV/indexer cache writes verified (MoE+shortcut, MoE, Dense; M=6 & M=24)")


def _make_harness_speculator(
    mtp: MistralLarge5MTP,
    device: torch.device,
    *,
    max_num_reqs: int = 8,
    max_num_tokens: int = 48,
    hidden_size: int = 128,
) -> TargetDependentARSpeculator:
    """Create a minimal `TargetDependentARSpeculator` instance wired directly to
    `mtp` so we test the REAL `_prefill()` + `_run_prefill_fast()` code path."""
    from vllm.config import VllmConfig

    vllm_cfg = VllmConfig()

    harness = type("HarnessSpeculator", (TargetDependentARSpeculator,), {})
    harness.__abstractmethods__ = frozenset()  # the test wires the model itself
    spec = harness.__new__(harness)
    spec.vllm_config = vllm_cfg
    spec.device = device
    spec.model = mtp
    spec.pcp_manager = None
    spec.dp_size = 1
    spec.supports_mm_inputs = False
    spec.inputs_embeds = None
    spec.max_num_reqs = max_num_reqs
    spec.max_num_tokens = max_num_tokens
    spec.hidden_size = hidden_size
    spec.dtype = torch.bfloat16

    spec.input_buffers = SimpleNamespace(
        input_ids=torch.zeros((max_num_tokens,), dtype=torch.int64, device=device),
        positions=torch.zeros((max_num_tokens,), dtype=torch.int64, device=device),
    )
    spec.hidden_states = torch.zeros(
        (max_num_tokens, hidden_size), dtype=torch.bfloat16, device=device
    )
    spec.last_token_indices = torch.zeros(
        (max_num_reqs,), dtype=torch.int64, device=device
    )
    spec.sample_src_positions = torch.zeros(
        (max_num_reqs,), dtype=torch.int64, device=device
    )
    spec.idx_mapping = torch.arange(max_num_reqs, dtype=torch.int32, device=device)
    spec.temperature = torch.zeros((max_num_reqs,), dtype=torch.float32, device=device)
    spec.seeds = torch.zeros((max_num_reqs,), dtype=torch.int64, device=device)
    spec.current_draft_step = torch.tensor(0, dtype=torch.int64, device=device)
    spec.draft_tokens = torch.full((max_num_reqs, 5), -1, dtype=torch.int32, device=device)
    spec.draft_logits = None

    # Deterministic greedy sampler on GPU (CUDA-graph safe, zero host sync).
    g = torch.Generator(device="cpu").manual_seed(999)
    lm_w = (torch.randn((256, hidden_size), generator=g) * 0.1).to(torch.bfloat16).to(device)

    def _sample_draft(
        sample_hidden_states: torch.Tensor,
        sample_src_positions: torch.Tensor,
        idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        current_draft_step: torch.Tensor,
        draft_logits: Any,
    ) -> torch.Tensor:
        del sample_src_positions, idx_mapping, temperature, seeds, current_draft_step, draft_logits
        logits = (
            sample_hidden_states.float().unsqueeze(1) * lm_w.float().unsqueeze(0)
        ).sum(dim=-1)
        return logits.argmax(dim=-1).to(torch.int32)

    spec.sample_draft = _sample_draft  # type: ignore[method-assign]
    return spec


def test_section_3_speculator_prefill_and_cudagraph(device: torch.device) -> None:
    prev_lr = os.environ.get(ENV_DRAFT_FIRST_STEP_LAST_ROW)
    prev_p1 = os.environ.get(ENV_PREFILL_MTP_KV_ONLY)
    try:
        os.environ[ENV_PREFILL_MTP_KV_ONLY] = "0"
        mtp = _build_mock_mtp(device, is_moe=True, has_shortcut=True, seed=555)
        layer = mtp.model.layers[str(mtp.layer_offset)]
        spec = _make_harness_speculator(mtp, device)
        dummy_attn_meta = {"model.layers.40.self_attn": SimpleNamespace()}

        # 3a. Safe bypass checks when flag=1
        os.environ[ENV_DRAFT_FIRST_STEP_LAST_ROW] = "1"
        spec.input_buffers.input_ids[:6].copy_(torch.tensor([1, 2, 3, 4, 5, 6], device=device))
        spec.input_buffers.positions[:6].copy_(torch.arange(10, 16, device=device))
        spec.hidden_states[:6].normal_()
        spec.last_token_indices[:1].fill_(3)

        # skip_sample=True must bypass selected-row path and run full forward
        layer.mlp.seen_rows.clear()
        spec._prefill(
            num_reqs=1, num_tokens=6, attn_metadata=dummy_attn_meta,
            slot_mappings=None, num_tokens_across_dp=None,
            cudagraph_runtime_mode=CUDAGraphMode.NONE, skip_sample=True,
        )
        assert layer.mlp.seen_rows == [6], f"skip_sample should run full M=6, got {layer.mlp.seen_rows}"

        # allow_first_step_last_row=False (is_profile) must bypass
        layer.mlp.seen_rows.clear()
        spec._prefill(
            num_reqs=1, num_tokens=6, attn_metadata=dummy_attn_meta,
            slot_mappings=None, num_tokens_across_dp=None,
            cudagraph_runtime_mode=CUDAGraphMode.NONE, allow_first_step_last_row=False,
        )
        assert layer.mlp.seen_rows == [6], f"is_profile should run full M=6, got {layer.mlp.seen_rows}"

        # num_tokens == num_reqs (Q=1) must bypass (reset index into [0, 1))
        spec.last_token_indices[:1].fill_(0)
        layer.mlp.seen_rows.clear()
        spec._prefill(
            num_reqs=1, num_tokens=1, attn_metadata=dummy_attn_meta,
            slot_mappings=None, num_tokens_across_dp=None,
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
        )
        assert layer.mlp.seen_rows == [1]

        # 3b. FULL CUDA Graph capture with last_token_indices=[0], then replay
        #     with dynamic GPU updates last_token_indices = [0], [1], [2], [3], [4], [5]
        #     and compare bit-for-bit against flag=0 baseline!
        if device.type == "cuda":
            spec.last_token_indices.zero_()
            os.environ[ENV_DRAFT_FIRST_STEP_LAST_ROW] = "1"
            # Warmup (NONE mode — matches SpeculatorCudaGraphManager._warmup_for_capture)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    layer.self_attn.seen_oproj_rows.clear()
                    layer.mlp.seen_rows.clear()
                    spec._prefill(
                        num_reqs=1, num_tokens=6, attn_metadata=dummy_attn_meta,
                        slot_mappings=None, num_tokens_across_dp=None,
                        cudagraph_runtime_mode=CUDAGraphMode.NONE,
                    )
                    assert layer.self_attn.seen_oproj_rows == [1]
                    assert layer.mlp.seen_rows == [1]
            torch.cuda.current_stream().wait_stream(s)

            # Capture FULL CUDA graph
            layer.self_attn.seen_attn_rows.clear()
            layer.self_attn.seen_oproj_rows.clear()
            layer.mlp.seen_rows.clear()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                spec._prefill(
                    num_reqs=1, num_tokens=6, attn_metadata=dummy_attn_meta,
                    slot_mappings=None, num_tokens_across_dp=None,
                    cudagraph_runtime_mode=CUDAGraphMode.FULL,
                )
            assert layer.self_attn.seen_attn_rows == [6], "Must preserve all 6 attention/KV rows"
            assert layer.self_attn.seen_oproj_rows == [1], "Must slice to 1 row before o_proj"
            assert layer.mlp.seen_rows == [1], "Must slice to 1 row before mlp"

            # Replay across ALL 6 acceptance indices with fresh random inputs each time
            for trial, accept_idx in enumerate(range(6)):
                g = torch.Generator(device="cpu").manual_seed(3000 + trial)
                ids = torch.randint(0, 256, (6,), generator=g, dtype=torch.int64).to(device)
                pos = torch.arange(500 + trial * 10, 506 + trial * 10, dtype=torch.int64, device=device)
                hid = (torch.randn((6, 128), generator=g) * 0.5).to(torch.bfloat16).to(device)

                # Flag=0 eager reference (full 6-row path)
                os.environ[ENV_DRAFT_FIRST_STEP_LAST_ROW] = "0"
                spec.input_buffers.input_ids[:6].copy_(ids)
                spec.input_buffers.positions[:6].copy_(pos)
                spec.hidden_states[:6].copy_(hid)
                spec.last_token_indices[:1].fill_(accept_idx)
                spec.draft_tokens.fill_(-1)
                layer.self_attn.reset_caches()
                spec._prefill(
                    num_reqs=1, num_tokens=6, attn_metadata=dummy_attn_meta,
                    slot_mappings=None, num_tokens_across_dp=None,
                    cudagraph_runtime_mode=CUDAGraphMode.NONE,
                )
                torch.cuda.synchronize()
                ref_tok = spec.draft_tokens[:1, 0].clone()
                ref_hid = spec.hidden_states[:1].clone()
                ref_pos = spec.input_buffers.positions[:1].clone()
                ref_spos = spec.sample_src_positions[:1].clone()
                ref_kv_k = layer.self_attn.kv_cache_k[:6].clone()
                ref_kv_v = layer.self_attn.kv_cache_v[:6].clone()
                ref_ik = layer.self_attn.indexer_k_cache[:6].clone()

                # Flag=1 captured FULL CUDA graph replay with in-place last_token_indices update
                spec.input_buffers.input_ids[:6].copy_(ids)
                spec.input_buffers.positions[:6].copy_(pos)
                spec.hidden_states[:6].copy_(hid)
                spec.last_token_indices[:1].fill_(accept_idx)
                spec.draft_tokens.fill_(-1)
                layer.self_attn.reset_caches()
                graph.replay()
                torch.cuda.synchronize()

                _assert_bit_equal(spec.draft_tokens[:1, 0], ref_tok, f"CG replay idx={accept_idx} draft_token")
                _assert_bit_equal(spec.hidden_states[:1], ref_hid, f"CG replay idx={accept_idx} hidden_states")
                _assert_bit_equal(spec.input_buffers.positions[:1], ref_pos, f"CG replay idx={accept_idx} positions")
                _assert_bit_equal(spec.sample_src_positions[:1], ref_spos, f"CG replay idx={accept_idx} sample_src_pos")
                _assert_bit_equal(layer.self_attn.kv_cache_k[:6], ref_kv_k, f"CG replay idx={accept_idx} kv_k")
                _assert_bit_equal(layer.self_attn.kv_cache_v[:6], ref_kv_v, f"CG replay idx={accept_idx} kv_v")
                _assert_bit_equal(layer.self_attn.indexer_k_cache[:6], ref_ik, f"CG replay idx={accept_idx} idx_k")

            print("PASS 3: FULL CUDA Graph capture + 6 dynamic acceptance replays 0-bit exact vs flag=0")
        else:
            print("PASS 3: Bypass checks verified (CUDA unavailable; skipped CUDA Graph replay)")
    finally:
        if prev_lr is None:
            os.environ.pop(ENV_DRAFT_FIRST_STEP_LAST_ROW, None)
        else:
            os.environ[ENV_DRAFT_FIRST_STEP_LAST_ROW] = prev_lr
        if prev_p1 is None:
            os.environ.pop(ENV_PREFILL_MTP_KV_ONLY, None)
        else:
            os.environ[ENV_PREFILL_MTP_KV_ONLY] = prev_p1


def test_section_4_b12x_draft_plan_preparation_and_piecewise_warmup(
    device: torch.device,
) -> None:
    """Verify (a) PIECEWISE warmup suppresses selected-row slicing so warmup
    matches PIECEWISE capture, and (b) b12x_warmup prepares EVERY exact draft
    MXFP8 + NVFP4 shape used under FULL & PIECEWISE CUDA graph capture."""
    import copy
    import socket
    from contextlib import nullcontext

    from vllm.model_executor.warmup.b12x_warmup import (
        _collect_draft_capture_token_counts,
        b12x_warmup,
    )
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    prev_env = {
        k: os.environ.get(k)
        for k in (
            ENV_DRAFT_FIRST_STEP_LAST_ROW,
            ENV_PREFILL_MTP_KV_ONLY,
            "VLLM_MISTRAL5_DRAFT_ONLINE_MXFP8",
            "VLLM_MISTRAL5_ONLINE_MXFP8",
            "VLLM_MISTRAL5_SM121_MXFP8_DECODE",
            "VLLM_MISTRAL5_DRAFT_LM_HEAD_QUANT",
        )
    }
    try:
        # 4a. PIECEWISE warmup suppression check: with flag=1, normal NONE
        #     runs selected rows (M=4), while suppress_draft_first_step_last_row
        #     runs full tokens (M=24) matching PIECEWISE capture.
        os.environ[ENV_PREFILL_MTP_KV_ONLY] = "0"
        os.environ[ENV_DRAFT_FIRST_STEP_LAST_ROW] = "1"
        mtp = _build_mock_mtp(device, is_moe=True, has_shortcut=True, seed=777)
        layer = mtp.model.layers[str(mtp.layer_offset)]
        spec = _make_harness_speculator(mtp, device)
        dummy_attn_meta = {"model.layers.40.self_attn": SimpleNamespace()}

        spec.input_buffers.input_ids[:24].copy_(torch.arange(24, device=device) % 256)
        spec.input_buffers.positions[:24].copy_(torch.arange(100, 124, device=device))
        spec.hidden_states[:24].normal_()
        spec.last_token_indices[:4].copy_(torch.tensor([5, 11, 17, 23], device=device))

        layer.self_attn.seen_oproj_rows.clear()
        layer.mlp.seen_rows.clear()
        spec._prefill(
            num_reqs=4, num_tokens=24, attn_metadata=dummy_attn_meta,
            slot_mappings=None, num_tokens_across_dp=None,
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
        )
        assert layer.self_attn.seen_oproj_rows == [4] and layer.mlp.seen_rows == [4]

        layer.self_attn.seen_oproj_rows.clear()
        layer.mlp.seen_rows.clear()
        with suppress_draft_first_step_last_row():
            assert not is_draft_first_step_last_row_enabled()
            spec._prefill(
                num_reqs=4, num_tokens=24, attn_metadata=dummy_attn_meta,
                slot_mappings=None, num_tokens_across_dp=None,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
            )
        assert is_draft_first_step_last_row_enabled()
        assert layer.self_attn.seen_oproj_rows == [24] and layer.mlp.seen_rows == [24], (
            f"PIECEWISE warmup must exercise full 24 rows, got "
            f"o_proj={layer.self_attn.seen_oproj_rows}, mlp={layer.mlp.seen_rows}"
        )

        # 4b. Draft capture shape declaration check: every pre-slice num_tokens
        #     and post-slice num_reqs across prefill & decode CG managers must
        #     be collected by _collect_draft_capture_token_counts().
        prefill_descs = {
            CUDAGraphMode.PIECEWISE: [
                BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, nt, None)
                for nt in (512, 256, 64, 48, 32, 16, 8, 4, 2, 1)
            ],
            CUDAGraphMode.FULL: [
                BatchExecutionDescriptor(
                    CUDAGraphMode.FULL, n * q, n, uniform_token_count=q
                )
                for q in (5, 6)
                for n in (8, 4, 2, 1)
            ],
        }
        decode_descs = {
            CUDAGraphMode.FULL: [
                BatchExecutionDescriptor(
                    CUDAGraphMode.FULL, n, n, uniform_token_count=1
                )
                for n in (8, 4, 2, 1)
            ],
        }
        fake_spec = SimpleNamespace(
            prefill_cudagraph_manager=SimpleNamespace(
                _capture_descs=prefill_descs, max_num_reqs=8
            ),
            decode_cudagraph_manager=SimpleNamespace(
                _capture_descs=decode_descs, max_num_reqs=8
            ),
        )
        fake_worker = SimpleNamespace(
            scheduler_config=SimpleNamespace(
                max_num_seqs=8,
                max_num_batched_tokens=2048,
                max_num_scheduled_tokens=None,
            ),
            model_runner=SimpleNamespace(
                speculator=fake_spec, draft_context=nullcontext
            ),
            vllm_config=SimpleNamespace(
                get_draft_decode_cudagraph_request_sizes=lambda: [1, 2, 4, 8]
            ),
        )
        declared = _collect_draft_capture_token_counts(fake_worker, 2048)
        required_pre_slice = {5, 6, 10, 12, 20, 24, 40, 48, 64, 256, 512}
        required_post_slice = {1, 2, 3, 4, 5, 6, 7, 8}
        missing = (required_pre_slice | required_post_slice) - declared
        assert not missing, f"Draft capture shapes missing from b12x warmup: {sorted(missing)}"

        # 4c. Real SM12x b12x_warmup + zero-eager CUDA graph capture check for
        #     DRAFT_ONLINE_MXFP8=1 + DRAFT_LM_HEAD_QUANT=nvfp4 + SM121_MXFP8_DECODE unset.
        if device.type != "cuda":
            print("PASS 4: PIECEWISE warmup suppression + draft shape declarations verified (CPU)")
            return

        from vllm.config import (
            CompilationConfig,
            DeviceConfig,
            LoadConfig,
            ParallelConfig,
            VllmConfig,
            set_current_vllm_config,
        )
        from vllm.distributed import (
            init_distributed_environment,
            initialize_model_parallel,
            model_parallel_is_initialized,
        )
        from vllm.model_executor.layers.linear import ReplicatedLinear
        from vllm.model_executor.layers.quantization.online.lm_head import (
            quantized_lm_head_copy,
        )
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            ParallelLMHead,
        )
        from vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts import (
            MistralBf16Mxfp4Mxfp8RoutedExpertsConfig,
        )

        os.environ["VLLM_MISTRAL5_ONLINE_MXFP8"] = "0"
        os.environ["VLLM_MISTRAL5_DRAFT_ONLINE_MXFP8"] = "1"
        os.environ.pop("VLLM_MISTRAL5_SM121_MXFP8_DECODE", None)
        os.environ["VLLM_MISTRAL5_DRAFT_LM_HEAD_QUANT"] = "nvfp4"

        target_qcfg = MistralBf16Mxfp4Mxfp8RoutedExpertsConfig()
        draft_qcfg = copy.copy(target_qcfg)
        draft_qcfg._ml5_draft_online_mxfp8 = True  # type: ignore[attr-defined]

        vllm_cfg = VllmConfig.__new__(VllmConfig)
        vllm_cfg.model_config = SimpleNamespace(
            dtype=torch.bfloat16,
            head_dtype=torch.float32,
            is_moe=True,
            is_multimodal_model=False,
            multimodal_config=None,
            quantization_config=None,
        )
        vllm_cfg.parallel_config = ParallelConfig(tensor_parallel_size=1)
        vllm_cfg.device_config = DeviceConfig("cuda")
        vllm_cfg.load_config = LoadConfig()
        vllm_cfg.quant_config = draft_qcfg
        vllm_cfg.cache_config = SimpleNamespace(block_size=16)
        vllm_cfg.scheduler_config = SimpleNamespace(
            max_num_batched_tokens=2048,
            max_num_seqs=8,
            max_num_scheduled_tokens=None,
        )
        vllm_cfg.compilation_config = CompilationConfig(custom_ops=["all"])
        vllm_cfg.kernel_config = SimpleNamespace(
            linear_backend="auto", linear_backend_per_quant=None
        )
        vllm_cfg.get_draft_decode_cudagraph_request_sizes = lambda: [1, 2, 4, 8]

        if not model_parallel_is_initialized():
            os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
            if "MASTER_PORT" not in os.environ:
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    os.environ["MASTER_PORT"] = str(sock.getsockname()[1])
            with set_current_vllm_config(vllm_cfg):
                init_distributed_environment(
                    world_size=1, rank=0, distributed_init_method="env://", local_rank=0
                )
                initialize_model_parallel(
                    tensor_model_parallel_size=1, pipeline_model_parallel_size=1
                )

        # Build representative Mistral 5 Flash TP8 draft MXFP8 linears (both
        # fast_decode=True and fast_decode=False) + NVFP4 draft lm_head.
        draft_shapes = [
            ("eagle_linear", 1408, 5632, True),
            ("qkv_proj", 5632, 2304, True),
            ("o_proj", 1024, 5632, True),
            ("o_proj_b12x_fallback", 1024, 5632, False),
            ("routed_up_shard", 192, 5632, True),
            ("shared_w1", 5632, 896, True),
            ("shared_w2", 896, 5632, True),
        ]
        with set_current_vllm_config(vllm_cfg):
            draft_mod = nn.Module()
            draft_linears: list[tuple[str, nn.Module, int]] = []
            with torch.device(device):
                for name, k_in, n_out, keep_fast in draft_shapes:
                    lin = ReplicatedLinear(
                        k_in,
                        n_out,
                        bias=False,
                        quant_config=draft_qcfg,
                        prefix=f"model.layers.40.{name}",
                    )
                    w = (
                        torch.randn((n_out, k_in), dtype=torch.bfloat16, device="cpu")
                        * (k_in**-0.5)
                    )
                    lin.weight.weight_loader(lin.weight, w)
                    lin.quant_method.process_weights_after_loading(lin)
                    if not keep_fast:
                        lin._sm121_fast_mxfp8_decode = False
                    setattr(draft_mod, name, lin)
                    draft_linears.append((name, lin, k_in))

                target_head = ParallelLMHead(
                    12288,
                    5632,
                    params_dtype=torch.bfloat16,
                    quant_config=target_qcfg,
                    prefix="lm_head",
                )
                target_head.weight.data.normal_(0, 5632**-0.5)
                draft_mod.lm_head = quantized_lm_head_copy(target_head, "nvfp4")
                del target_head

            # Target model is BF16 (zero b12x providers), matching XE!
            target_mod = nn.Module()
            worker = SimpleNamespace(
                model_config=vllm_cfg.model_config,
                scheduler_config=vllm_cfg.scheduler_config,
                vllm_config=vllm_cfg,
                model_runner=SimpleNamespace(
                    speculator=fake_spec, draft_context=nullcontext
                ),
                get_model=lambda: target_mod,
                get_draft_model=lambda: draft_mod,
            )

            # Run REAL b12x_warmup (must prepare every draft MXFP8 + NVFP4 plan)
            b12x_warmup(worker, [1, 2, 4, 8, 16, 32, 64, 512])

            # Capture REAL CUDA graphs directly with ZERO intervening eager calls
            # at every single row count used by FULL & PIECEWISE draft graphs.
            cap_stream = torch.cuda.Stream()
            cap_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(cap_stream):
                for name, lin, k_in in draft_linears:
                    test_ms = (
                        (5, 6, 10, 12, 20, 24, 40, 48, 64, 512)
                        if name in ("eagle_linear", "qkv_proj")
                        else (1, 2, 3, 4, 5, 6, 7, 8, 64, 512)
                    )
                    for m_rows in test_ms:
                        x_in = torch.zeros(
                            (m_rows, k_in), dtype=torch.bfloat16, device=device
                        )
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, stream=cap_stream):
                            y_out, _ = lin(x_in)
                        g.replay()
                        assert y_out.shape[0] == m_rows
                        del g

                # Capture NVFP4 draft lm_head at every selected-row count 1..8
                for m_rows in range(1, 9):
                    x_h = torch.zeros(
                        (m_rows, 5632), dtype=torch.bfloat16, device=device
                    )
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=cap_stream):
                        y_h = draft_mod.lm_head.quant_method.apply(
                            draft_mod.lm_head, x_h
                        )
                    g.replay()
                    assert y_h.shape == (m_rows, 12288)
                    del g
            torch.cuda.current_stream().wait_stream(cap_stream)
            torch.cuda.synchronize()

        print(
            "PASS 4: b12x_warmup prepares all draft MXFP8 (fast & fallback) + "
            "NVFP4 lm_head plans for zero-eager FULL & PIECEWISE CUDA graph capture"
        )
    finally:
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")
    test_section_1_flags_and_support(device)
    test_section_2_mtp_bit_exactness(device)
    test_section_3_speculator_prefill_and_cudagraph(device)
    test_section_4_b12x_draft_plan_preparation_and_piecewise_warmup(device)
    print("\nALL DRAFT FIRST-STEP LAST-ROW TESTS PASSED!")


if __name__ == "__main__":
    main()
