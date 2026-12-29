#!/usr/bin/env python3
"""Verify VLLM_MISTRAL5_DRAFT_ONLINE_MXFP8=1 quantizes ONLY drafter linears
while leaving target linears, vision linears, and lm_head 100% untouched BF16.
"""
from __future__ import annotations

import copy
import os
from contextlib import contextmanager
from types import SimpleNamespace

import torch

from vllm.config import set_current_vllm_config

from vllm.model_executor.layers.linear import (
    LinearBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization.online.mxfp8 import (
    Mxfp8OnlineLinearMethod,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts import (
    MistralBf16Mxfp4Mxfp8RoutedExpertsConfig,
)
from vllm.models.mistral.mistral_large5.nvidia.sm121_fp8_decode import (
    is_sm121_fp8_decode_enabled,
)
from vllm.platforms import current_platform


@contextmanager
def _env(overrides: dict[str, str | None]):
    prev = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class _DummyLinear(LinearBase):
    def __init__(self):
        torch.nn.Module.__init__(self)

    def forward(self, x):
        return x


class _DummyLMHead(ParallelLMHead):
    def __init__(self):
        torch.nn.Module.__init__(self)


def main() -> None:
    dummy_cfg = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        kernel_config=SimpleNamespace(linear_backend="auto"),
    )
    with set_current_vllm_config(dummy_cfg):  # type: ignore[arg-type]
        _run_tests()


def _run_tests() -> None:
    target_qcfg = MistralBf16Mxfp4Mxfp8RoutedExpertsConfig(
        exclude_modules=["*gate*"],
    )
    draft_qcfg = copy.copy(target_qcfg)
    draft_qcfg._ml5_draft_online_mxfp8 = True  # type: ignore[attr-defined]

    lin = _DummyLinear()
    lm_head = _DummyLMHead()

    # 1. Default OFF: both target and draft stay UnquantizedLinearMethod (BF16).
    with _env(
        {
            "VLLM_MISTRAL5_ONLINE_MXFP8": None,
            "VLLM_MISTRAL5_DRAFT_ONLINE_MXFP8": None,
            "VLLM_MISTRAL5_SM121_MXFP8_DECODE": None,
        }
    ):
        assert isinstance(
            target_qcfg.get_quant_method(lin, "model.layers.0.self_attn.wqkv_gate"),
            UnquantizedLinearMethod,
        )
        assert isinstance(
            draft_qcfg.get_quant_method(lin, "model.layers.52.self_attn.qkv_proj"),
            UnquantizedLinearMethod,
        )
        assert not is_sm121_fp8_decode_enabled()

    # 2. DRAFT_ONLINE_MXFP8=1 (with ONLINE_MXFP8=0): ONLY draft text linears
    #    get Mxfp8OnlineLinearMethod; target, vision, excluded gate, and lm_head
    #    stay exact UnquantizedLinearMethod!
    with _env(
        {
            "VLLM_MISTRAL5_ONLINE_MXFP8": "0",
            "VLLM_MISTRAL5_DRAFT_ONLINE_MXFP8": "1",
            "VLLM_MISTRAL5_SM121_MXFP8_DECODE": "0",
        }
    ):
        assert isinstance(
            target_qcfg.get_quant_method(lin, "model.layers.0.self_attn.wqkv_gate"),
            UnquantizedLinearMethod,
        )
        assert isinstance(
            target_qcfg.get_quant_method(lin, "model.layers.0.mlp.shared_experts.w1"),
            UnquantizedLinearMethod,
        )
        assert isinstance(
            draft_qcfg.get_quant_method(lm_head, "lm_head"),
            UnquantizedLinearMethod,
        )
        assert isinstance(
            draft_qcfg.get_quant_method(lin, "model.layers.52.mlp.gate"),
            UnquantizedLinearMethod,
        )
        assert isinstance(
            draft_qcfg.get_quant_method(lin, "vision_tower.blocks.0.attn.qkv"),
            UnquantizedLinearMethod,
        )
        qm_draft = draft_qcfg.get_quant_method(
            lin, "model.layers.52.self_attn.qkv_proj"
        )
        if current_platform.is_cuda() and current_platform.has_device_capability(100):
            assert isinstance(qm_draft, Mxfp8OnlineLinearMethod), type(qm_draft)
            if current_platform.is_device_capability_family(120):
                assert is_sm121_fp8_decode_enabled()
        else:
            assert isinstance(qm_draft, UnquantizedLinearMethod)

    print("ALL DRAFT_ONLINE_MXFP8 ISOLATION TESTS PASSED!")


if __name__ == "__main__":
    main()
