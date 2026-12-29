#!/usr/bin/env python3
"""Tests for draft-only MXFP8 lm_head (VLLM_MISTRAL5_DRAFT_LM_HEAD_QUANT=mxfp8)
including FR-Spec 98,304 vocab and SM121 W8A16->FP32 reuse.

Runs CPU-only AST/logic/alignment checks on hosts without torch/CUDA, and full
in-image SM121 CUDA kernel + CUDA graph checks when run inside the vLLM image.
"""
from __future__ import annotations

import ast
import contextlib
import math
import os
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
EAGLE_CONFIG_PY = (
    REPO_ROOT / "overlay/vllm/v1/worker/gpu/spec_decode/eagle/config.py"
)
LM_HEAD_PY = (
    REPO_ROOT / "overlay/vllm/model_executor/layers/quantization/online/lm_head.py"
)
SM121_FP8_PY = (
    REPO_ROOT / "overlay/vllm/models/mistral/mistral_large5/nvidia/sm121_fp8_decode.py"
)
LOGITS_PROC_PY = (
    REPO_ROOT / "overlay/vllm/model_executor/layers/logits_processor.py"
)
FRSPEC_98K_BIN = (
    REPO_ROOT / "overlay/vllm/models/mistral/mistral_large5/nvidia/frspec_vocab_98304.bin"
)


@contextlib.contextmanager
def _env(updates: dict[str, str | None]):
    prev = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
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


def _load_is_sm121_fn(cuda_ok: bool = True, sm12x: bool = True):
    source = SM121_FP8_PY.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(SM121_FP8_PY))
    selected = [
        node
        for node in tree.body
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "is_sm121_fp8_decode_enabled"
        )
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_FALSY" for t in node.targets)
        )
    ]
    mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict[str, Any] = {
        "os": os,
        "current_platform": SimpleNamespace(
            is_cuda=lambda: cuda_ok,
            is_device_capability_family=lambda fam: sm12x and fam == 120,
        ),
    }
    exec(compile(mod, str(SM121_FP8_PY), "exec"), ns)
    return ns["is_sm121_fp8_decode_enabled"]


def _load_apply_options_fn():
    source = EAGLE_CONFIG_PY.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(EAGLE_CONFIG_PY))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "EagleSpeculatorConfig":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "apply_options":
                    fn_node = ast.FunctionDef(
                        name="apply_options",
                        args=ast.arguments(
                            posonlyargs=item.args.posonlyargs,
                            args=item.args.args[1:],
                            vararg=item.args.vararg,
                            kwonlyargs=item.args.kwonlyargs,
                            kw_defaults=item.args.kw_defaults,
                            kwarg=item.args.kwarg,
                            defaults=item.args.defaults,
                        ),
                        body=item.body,
                        decorator_list=[],
                        returns=item.returns,
                    )
                    mod = ast.Module(body=[fn_node], type_ignores=[])
                    ast.fix_missing_locations(mod)
                    ns: dict[str, Any] = {"os": os}
                    exec(compile(mod, str(EAGLE_CONFIG_PY), "exec"), ns)
                    return ns["apply_options"]
    raise AssertionError("EagleSpeculatorConfig.apply_options not found")


def test_cpu_config_routing_and_alignment() -> None:
    apply_options = _load_apply_options_fn()
    is_sm121_enabled = _load_is_sm121_fn(cuda_ok=True, sm12x=True)

    # 1. Default OFF: None / unset leaves draft_lm_head_quantization None & SM121 decode OFF.
    with _env(
        {
            "VLLM_MISTRAL5_DRAFT_LM_HEAD_QUANT": None,
            "VLLM_MISTRAL5_DRAFT_LOCAL_ARGMAX": None,
            "VLLM_MISTRAL5_DRAFT_ONLINE_MXFP8": None,
            "VLLM_MISTRAL5_SM121_MXFP8_DECODE": None,
            "VLLM_MISTRAL5_ONLINE_MXFP8": None,
        }
    ):
        spec = SimpleNamespace(
            draft_lm_head_quantization=None, use_local_argmax_reduction=False
        )
        apply_options(spec)
        assert spec.draft_lm_head_quantization is None
        assert not is_sm121_enabled()

    # 2. "fp8" remains rejected; "nvfp4" and "mxfp8" are both accepted; only "mxfp8"
    # enables SM121 MXFP8 decode standalone (on XE where SM121_MXFP8_DECODE=0).
    with _env(
        {
            "VLLM_MISTRAL5_SM121_MXFP8_DECODE": "0",
            "VLLM_MISTRAL5_DRAFT_ONLINE_MXFP8": "0",
            "VLLM_MISTRAL5_DRAFT_LOCAL_ARGMAX": "1",
        }
    ):
        with _env({"VLLM_MISTRAL5_DRAFT_LM_HEAD_QUANT": "fp8"}):
            spec = SimpleNamespace(
                draft_lm_head_quantization=None, use_local_argmax_reduction=False
            )
            apply_options(spec)
            assert spec.draft_lm_head_quantization is None
            assert spec.use_local_argmax_reduction is True
            assert not is_sm121_enabled()

        with _env({"VLLM_MISTRAL5_DRAFT_LM_HEAD_QUANT": "nvfp4"}):
            spec = SimpleNamespace(
                draft_lm_head_quantization=None, use_local_argmax_reduction=False
            )
            apply_options(spec)
            assert spec.draft_lm_head_quantization == "nvfp4"
            assert not is_sm121_enabled()

        with _env({"VLLM_MISTRAL5_DRAFT_LM_HEAD_QUANT": "mxfp8"}):
            spec = SimpleNamespace(
                draft_lm_head_quantization=None, use_local_argmax_reduction=False
            )
            apply_options(spec)
            assert spec.draft_lm_head_quantization == "mxfp8"
            assert is_sm121_enabled()

    # 3. Verify lm_head.py registers Mxfp8OnlineLinearMethod & logits_processor.py
    # routes packed MXFP8 lm_head directly with out_fp32=True (reusing b12x/SM121).
    lm_head_src = LM_HEAD_PY.read_text(encoding="utf-8")
    assert '"mxfp8": Mxfp8OnlineLinearMethod' in lm_head_src
    assert "reuse_packed_weight_storage" in lm_head_src
    lp_src = LOGITS_PROC_PY.read_text(encoding="utf-8")
    assert "b12x_mxfp8_packed_weight" in lp_src
    assert "_apply_b12x_mxfp8_packed_linear" in lp_src
    assert "out_fp32=True" in lp_src

    # 4. Verify frspec_vocab_98304.bin TP8 sharding & SM121 alignment (K=5632, N_local=12288).
    raw = FRSPEC_98K_BIN.read_bytes()
    ids = struct.unpack(f"<{len(raw) // 4}I", raw)
    assert len(ids) == 98304
    align = math.lcm(128, 16 * 8)
    assert len(ids) % align == 0
    n_local = len(ids) // 8
    assert n_local == 12288 and n_local % 128 == 0
    assert 5632 % 128 == 0
    print("PASS CPU checks: mxfp8/nvfp4/fp8 flags, SM121 reuse, FR-Spec 98K TP8 alignment")


def test_gpu_mxfp8_draft_lm_head() -> None:
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        print("SKIP GPU checks: torch not installed on this host")
        return

    if not torch.cuda.is_available():
        print("SKIP GPU checks: CUDA not available on this host")
        return

    from vllm.config import (
        CompilationConfig,
        DeviceConfig,
        LoadConfig,
        ParallelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.quantization.online.lm_head import (
        quantized_lm_head_copy,
        reduced_quantized_lm_head_copy,
        refresh_quantized_lm_heads,
    )
    from vllm.model_executor.layers.quantization.online.mxfp8 import (
        Mxfp8OnlineLinearMethod,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts import (
        MistralBf16Mxfp4Mxfp8RoutedExpertsConfig,
    )

    torch.manual_seed(0)
    torch.set_default_dtype(torch.bfloat16)
    device = torch.device("cuda")

    with _env(
        {
            "VLLM_MISTRAL5_ONLINE_MXFP8": "0",
            "VLLM_MISTRAL5_SM121_MXFP8_DECODE": "0",
            "VLLM_MISTRAL5_DRAFT_ONLINE_MXFP8": "0",
            "VLLM_MISTRAL5_DRAFT_LM_HEAD_QUANT": "mxfp8",
            "VLLM_MISTRAL5_GLUE_FUSION": "0",
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": "29597",
        }
    ):
        vllm_config = VllmConfig.__new__(VllmConfig)
        vllm_config.model_config = type(
            "MC",
            (),
            {
                "dtype": torch.bfloat16,
                "head_dtype": torch.float32,
                "is_moe": True,
                "is_multimodal_model": False,
                "multimodal_config": None,
                "quantization_config": None,
            },
        )()
        vllm_config.parallel_config = ParallelConfig(tensor_parallel_size=1)
        vllm_config.device_config = DeviceConfig("cuda")
        vllm_config.load_config = LoadConfig()
        vllm_config.quant_config = MistralBf16Mxfp4Mxfp8RoutedExpertsConfig()
        vllm_config.cache_config = type("CC", (), {"block_size": 16})()
        vllm_config.scheduler_config = type(
            "SC", (), {"max_num_batched_tokens": 2048, "max_num_seqs": 8}
        )()
        vllm_config.compilation_config = CompilationConfig(custom_ops=["all"])
        vllm_config.kernel_config = type(
            "KC", (), {"linear_backend": "auto", "linear_backend_per_quant": None}
        )()

        with set_current_vllm_config(vllm_config):
            if not torch.distributed.is_initialized():
                init_distributed_environment(
                    world_size=1,
                    rank=0,
                    distributed_init_method="env://",
                    local_rank=0,
                )
                initialize_model_parallel(
                    tensor_model_parallel_size=1, pipeline_model_parallel_size=1
                )

            # Target XE head stays UnquantizedLinearMethod (exact BF16).
            target_head = ParallelLMHead(
                131072,
                5632,
                params_dtype=torch.bfloat16,
                quant_config=vllm_config.quant_config,
                prefix="language_model.lm_head",
            ).to(device)
            assert isinstance(target_head.quant_method, UnquantizedLinearMethod)
            target_head.weight.data.normal_(0, 5632**-0.5)
            lp = LogitsProcessor(131072)

            # Full-vocab MXFP8 copy
            full_mxfp8 = quantized_lm_head_copy(target_head, "mxfp8")
            assert isinstance(full_mxfp8.quant_method, Mxfp8OnlineLinearMethod)
            assert hasattr(full_mxfp8, "b12x_mxfp8_packed_weight")
            assert getattr(full_mxfp8, "_sm121_fast_mxfp8_decode", False)

            x1 = torch.randn(1, 5632, device=device, dtype=torch.bfloat16)
            x4 = torch.randn(4, 5632, device=device, dtype=torch.bfloat16)
            x16 = torch.randn(16, 5632, device=device, dtype=torch.bfloat16)
            ref4 = lp(target_head, x4)
            out4 = lp(full_mxfp8, x4)
            out16 = lp(full_mxfp8, x16)
            assert out4.dtype == torch.float32 and out16.dtype == torch.float32
            cos = F.cosine_similarity(
                ref4.reshape(-1), out4.reshape(-1), dim=0
            ).item()
            assert cos > 0.999, f"Full MXFP8 draft lm_head cos={cos}"

            # FR-Spec 98,304 MXFP8 copy + CUDA graph replay + top_tokens_and_confidence
            sub_ids = torch.arange(0, 98304, dtype=torch.int64)
            fr_mxfp8 = reduced_quantized_lm_head_copy(
                target_head, "mxfp8", token_ids=sub_ids
            )
            assert isinstance(fr_mxfp8.quant_method, Mxfp8OnlineLinearMethod)
            assert getattr(fr_mxfp8, "_sm121_fast_mxfp8_decode", False)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                top_tok, top_prob = lp.get_top_tokens_and_confidence(fr_mxfp8, x1)
            g.replay()
            torch.cuda.synchronize()
            assert top_tok.shape == (1,) and top_prob.shape == (1,)
            assert 0 <= int(top_tok.item()) < 98304

            # Refresh test
            wrapper = torch.nn.Module()
            wrapper.lm_head = fr_mxfp8
            ptr_before = fr_mxfp8.b12x_mxfp8_packed_weight.weight.values.data_ptr()
            refresh_quantized_lm_heads(wrapper)
            assert fr_mxfp8.b12x_mxfp8_packed_weight.weight.values.data_ptr() == ptr_before
            print(f"PASS GPU checks: full cos={cos:.6f}, FR-Spec 98K MXFP8 CUDA graph + refresh OK")


if __name__ == "__main__":
    test_cpu_config_routing_and_alignment()
    test_gpu_mxfp8_draft_lm_head()
    print("\nALL DRAFT LM_HEAD MXFP8 TESTS PASSED!")
