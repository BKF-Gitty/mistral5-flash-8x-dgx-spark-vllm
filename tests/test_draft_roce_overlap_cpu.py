"""Pure-Python CPU unit tests for drafter split-RoCE overlap
(`VLLM_MISTRAL5_DRAFT_ROCE_OVERLAP=1`, default OFF).

Zero third-party dependencies (runs on bare Python 3.10+ without torch/numpy).

Exercises:
  1. Syntax & AST validation across `mtp.py`, `moe.py`, `indexer.py`,
     `sparse_mqa.py`, `all_reduce_wide_residual.py`,
     `_roce_wide_residual_ops.py`, `_roce_wide_residual.cu`, and
     `tests/test_tp8_draft_roce_overlap.py`.
  2. Real-source AST signature binding (`inspect.Signature.bind`) and attribute
     audit against `overlay/` and the container `image-src/` / `ref-fused-moe/`
     files for EVERY call and attribute introduced in:
       - `MistralLarge5MTPDecoderLayer.{__init__, _run_self_attn, forward_selected_tokens, forward}`
       - `MistralLatentMoE.{__init__, _run_shared_experts_w1_act, _run_shared_experts_w2_fp32, _run_shared_experts_w2_local, _forward_draft_roce_overlap, forward}`
       - `MistralLarge5Indexer.{can_compute_local_wqb_slice, compute_local_wqb_slice}`
       - `MistralSparseMQAAttention.can_split_wqb_with_qkv`
       - `RoceWideResidual.{ag_bf16_start, ag_bf16_finish}`
       - `all_reduce_wide_residual.{_roce_ag_bf16_start, _roce_ag_bf16_finish}`
     plus negative self-tests confirming bad kwargs / bogus attrs fail loudly,
     and an explicit check that NO replicated embedding weight copy is added.
  3. Default-OFF behavior of `VLLM_MISTRAL5_DRAFT_ROCE_OVERLAP` and
     `VLLM_MISTRAL5_DRAFT_ROCE_OVERLAP_MAX_TOKENS`.
  4. Runtime simulation of the REAL extracted `RoceWideResidual.ag_bf16_{start,finish}`
     (protocol, valid_rows pointer propagation, tag mismatch, stream check,
     shape validation, launch error retaining split lock).
  5. Runtime simulation of the REAL extracted methods from `indexer.py`,
     `sparse_mqa.py`, `mtp.py`, and `moe.py` on a TP=4 IEEE-754 bit-exact
     pure-Python tensor simulator verifying:
       - `wq_b` split AG (`ag_bf16_start/finish`) behind `qkv_proj` +
         `indexer.prepare_k_and_weights` on BOTH BF16 AND quantized
         (`Mxfp8OnlineLinearMethod`-like) `ColumnParallelLinear`,
       - `down+gate` split AG (`ag_down_gate_start/finish`) behind
         `shared_experts.w1 + clamped_relu2`,
       - `latent` split AR (`ar_bf16_start/finish`) behind `shared_experts.w2`,
       - Split-lock exclusivity (ZERO nested collectives),
       - `forward_selected_tokens` (`M=6 -> 1`, step 0 `FS=1`) AND `forward`
         (`M=1, 6, 8`, steps 1..4 / `FS=0`), `has_shortcut=False` & `True`,
         `UP_PROJ_SHARD=1` & `0`, `FUSED_GATHER_DOWN_GATE=1` & `0`,
       - `short_indexer` (`short` mode) skips `wq_b` split AG cleanly while
         keeping `down+gate` and `latent` overlap in `mlp`,
       - Prefill (`M > cap`) and `VLLM_BATCH_INVARIANT=1` fall back cleanly AND
         still all-reduce unreduced `self.experts(...)` output,
       - `forward_kv_cache_only` (`skip_sample=True`) issues ZERO RoCE calls,
       - Bit-exact IEEE-754 equivalence (`0` differing bits) vs serial path.
"""

from __future__ import annotations

import ast
import contextlib
import ctypes
import inspect
import math
import os
import random
import re
import struct
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ROOT / "overlay"
MTP_PY = OVERLAY / "vllm/models/mistral/mistral_large5/nvidia/mtp.py"
MOE_PY = OVERLAY / "vllm/models/mistral/mistral_large5/nvidia/moe.py"
INDEXER_PY = OVERLAY / "vllm/models/mistral/mistral_large5/nvidia/indexer.py"
SPARSE_MQA_PY = OVERLAY / "vllm/models/mistral/mistral_large5/nvidia/sparse_mqa.py"
AR_WR_PY = (
    OVERLAY / "vllm/models/mistral/mistral_large5/nvidia/all_reduce_wide_residual.py"
)
ROCE_OPS_PY = (
    OVERLAY / "vllm/models/mistral/mistral_large5/nvidia/_roce_wide_residual_ops.py"
)
ROCE_CU = OVERLAY / "vllm/models/mistral/mistral_large5/nvidia/_roce_wide_residual.cu"
LINEAR_PY = OVERLAY / "vllm/model_executor/layers/linear.py"
GPU_TEST_PY = ROOT / "tests/test_tp8_draft_roce_overlap.py"

_REF_BASE = Path("/tmp/mistral5-image-src")
_IMAGE_SRC = _REF_BASE / "image-src"
_MLP_REF_PY = _IMAGE_SRC / "vllm/models/mistral/mistral_large5/nvidia/mlp.py"
_MXFP8_REF_PY = _IMAGE_SRC / "vllm/model_executor/layers/quantization/online/mxfp8.py"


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


def _collect_class_def(path: Path, cls_name: str) -> ast.ClassDef:
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            return node
    raise AssertionError(f"Class {cls_name!r} not found in {path}")


def _collect_func_def(path: Path, func_name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            return node
    raise AssertionError(f"Function {func_name!r} not found in {path}")


def _collect_method_def(path: Path, cls_name: str, method_name: str) -> ast.FunctionDef:
    cls_node = _collect_class_def(path, cls_name)
    for node in cls_node.body:
        if isinstance(node, ast.FunctionDef) and node.name == method_name:
            return node
    raise AssertionError(f"Method {cls_name}.{method_name} not found in {path}")


def _ast_func_to_signature(
    fn: ast.FunctionDef, *, drop_self: bool = False
) -> inspect.Signature:
    args = fn.args
    params: list[inspect.Parameter] = []
    pos_all = list(args.posonlyargs) + list(args.args)
    n_pos_all = len(pos_all)
    n_pos_defaults = len(args.defaults)
    first_default = n_pos_all - n_pos_defaults

    for idx, arg in enumerate(pos_all):
        if drop_self and idx == 0 and arg.arg in ("self", "cls"):
            continue
        kind = (
            inspect.Parameter.POSITIONAL_ONLY
            if idx < len(args.posonlyargs)
            else inspect.Parameter.POSITIONAL_OR_KEYWORD
        )
        default = object() if idx >= first_default else inspect.Parameter.empty
        params.append(inspect.Parameter(arg.arg, kind, default=default))

    if args.vararg is not None:
        params.append(
            inspect.Parameter(args.vararg.arg, inspect.Parameter.VAR_POSITIONAL)
        )

    assert len(args.kwonlyargs) == len(args.kw_defaults)
    for arg, kw_def in zip(args.kwonlyargs, args.kw_defaults):
        default = object() if kw_def is not None else inspect.Parameter.empty
        params.append(
            inspect.Parameter(arg.arg, inspect.Parameter.KEYWORD_ONLY, default=default)
        )

    if args.kwarg is not None:
        params.append(
            inspect.Parameter(args.kwarg.arg, inspect.Parameter.VAR_KEYWORD)
        )
    return inspect.Signature(params)


def _extract_top_level(path: Path, names: set[str]) -> str:
    tree = ast.parse(path.read_text(), filename=str(path))
    chunks = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            chunks.append(ast.unparse(node))
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(t in names for t in targets):
                chunks.append(ast.unparse(node))
    return "\n\n".join(chunks)


def _extract_method(path: Path, cls_name: str, method_name: str) -> str:
    return ast.unparse(_collect_method_def(path, cls_name, method_name))


# Pure-Python IEEE-754 float32 / bfloat16 rounding helpers
def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _bf16(x: float) -> float:
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    # Round-to-nearest-even to upper 16 bits
    l = (bits >> 16) & 1
    bits = (bits + 0x7FFF + l) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


class _FakeTensor:
    """Minimal pure-Python 2D tensor with exact IEEE-754 BF16/FP32 storage."""

    def __init__(
        self,
        rows: list[list[float]],
        dtype: str = "bfloat16",
        *,
        is_cuda: bool = True,
        device: str = "cuda:0",
        ptr: int = 0x10000,
    ) -> None:
        cast = _bf16 if dtype == "bfloat16" else _f32
        self.rows: list[list[float]] = [[cast(v) for v in r] for r in rows]
        self.dtype = dtype
        self.is_cuda = is_cuda
        self.device = device
        self._ptr = ptr
        self._contiguous = True

    @property
    def ndim(self) -> int:
        return 2

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.rows), len(self.rows[0]) if self.rows else 0)

    def is_contiguous(self) -> bool:
        return self._contiguous

    def contiguous(self) -> "_FakeTensor":
        return self

    def data_ptr(self) -> int:
        return self._ptr

    def numel(self) -> int:
        r, c = self.shape
        return r * c

    def to(self, dtype: str) -> "_FakeTensor":
        return _FakeTensor(self.rows, dtype=dtype, is_cuda=self.is_cuda, device=self.device, ptr=self._ptr)

    def float(self) -> "_FakeTensor":
        return self.to("float32")

    def reshape(self, *shape: int) -> "_FakeTensor":
        r, c = self.shape
        if len(shape) == 2 and (shape[0] == -1 or shape[0] == r) and shape[1] == c:
            return self
        raise ValueError(f"Unsupported reshape {self.shape} -> {shape}")

    def view(self, *shape: int) -> "_FakeTensor":
        return self.reshape(*shape)

    def index_select(self, dim: int, idx: list[int]) -> "_FakeTensor":
        assert dim == 0
        return _FakeTensor(
            [list(self.rows[i]) for i in idx],
            dtype=self.dtype,
            is_cuda=self.is_cuda,
            device=self.device,
            ptr=self._ptr,
        )

    def add_(self, other: "_FakeTensor") -> "_FakeTensor":
        assert self.shape == other.shape
        cast = _bf16 if self.dtype == "bfloat16" else _f32
        self.rows = [
            [cast(a + b) for a, b in zip(ra, rb)]
            for ra, rb in zip(self.rows, other.rows)
        ]
        return self

    def __add__(self, other: "_FakeTensor") -> "_FakeTensor":
        assert self.shape == other.shape
        return _FakeTensor(
            [[a + b for a, b in zip(ra, rb)] for ra, rb in zip(self.rows, other.rows)],
            dtype=self.dtype,
            is_cuda=self.is_cuda,
            device=self.device,
        )

    def __getitem__(self, key: Any) -> "_FakeTensor":
        if isinstance(key, tuple) and len(key) == 2 and key[0] is Ellipsis:
            sl = key[1]
            return _FakeTensor(
                [r[sl] for r in self.rows],
                dtype=self.dtype,
                is_cuda=self.is_cuda,
                device=self.device,
            )
        if isinstance(key, slice):
            return _FakeTensor(
                self.rows[key],
                dtype=self.dtype,
                is_cuda=self.is_cuda,
                device=self.device,
            )
        raise TypeError(f"Unsupported slice key: {key!r}")


def _linear(x: _FakeTensor, w: _FakeTensor, bias: Any = None) -> _FakeTensor:
    # x: [M, K], w: [N, K] -> [M, N]
    out_rows: list[list[float]] = []
    for xr in x.rows:
        row: list[float] = []
        for wr in w.rows:
            acc = _f32(0.0)
            for a, b in zip(xr, wr):
                acc = _f32(acc + _f32(a * b))
            row.append(acc)
        out_rows.append(row)
    return _FakeTensor(out_rows, dtype=x.dtype, is_cuda=x.is_cuda, device=x.device)


def _cat_cols(ts: list[_FakeTensor]) -> _FakeTensor:
    m = ts[0].shape[0]
    rows: list[list[float]] = []
    for i in range(m):
        row: list[float] = []
        for t in ts:
            row.extend(t.rows[i])
        rows.append(row)
    return _FakeTensor(rows, dtype=ts[0].dtype, is_cuda=ts[0].is_cuda, device=ts[0].device)


def _diff_bits(a: _FakeTensor, b: _FakeTensor) -> int:
    assert a.shape == b.shape and a.dtype == b.dtype, (
        f"Mismatch {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}"
    )
    diffs = 0
    for ra, rb in zip(a.rows, b.rows):
        for va, vb in zip(ra, rb):
            if _f32_bits(va) != _f32_bits(vb):
                diffs += 1
    return diffs


def _rand_tensor(
    rng: random.Random, r: int, c: int, dtype: str = "bfloat16", scale: float = 0.1
) -> _FakeTensor:
    return _FakeTensor(
        [[rng.uniform(-scale, scale) for _ in range(c)] for _ in range(r)],
        dtype=dtype,
    )


def test_syntax_and_cu_guards() -> None:
    """All modified Python files parse cleanly, CUDA kernel supports 1-tensor
    `gate_packs == 0` AG cleanly, and NO 2.75 GiB embedding copy was added."""
    for p in (
        MTP_PY,
        MOE_PY,
        INDEXER_PY,
        SPARSE_MQA_PY,
        AR_WR_PY,
        ROCE_OPS_PY,
        GPU_TEST_PY,
    ):
        assert p.is_file(), f"Missing file: {p}"
        ast.parse(p.read_text(), filename=str(p))

    cu_src = ROCE_CU.read_text()
    assert "if (gate_packs > 0)" in cu_src, (
        "Expected dead-row zeroing guard `if (gate_packs > 0)` in _roce_wide_residual.cu"
    )
    assert "num_tokens <= 0 || down_packs <= 0 || gate_packs < 0 || wqb_packs < 0" in cu_src, (
        "Expected relaxed `gate_packs < 0` in roce_launch_ag_packed3_{start,finish}_vr"
    )
    assert "(gate_packs > 0 && gate_in_base == 0)" in cu_src
    assert "(gate_packs > 0 && gate_out_base == 0)" in cu_src
    assert "down_in_base == 0" in cu_src and "down_out_base == 0" in cu_src

    mtp_src = MTP_PY.read_text()
    assert "replicated_embed" not in mtp_src.lower()
    assert "embed_tokens.weight.clone" not in mtp_src
    assert "self.embed_tokens = VocabParallelEmbedding(" in mtp_src

    print("[PASS] Syntax, CUDA 1-tensor AG guards, and zero-embed-copy check")


def test_real_source_signature_and_attribute_audit() -> None:
    """Bind EVERY new/touched call against real overlay & image-src AST signatures."""
    sig_ag_start = _ast_func_to_signature(
        _collect_method_def(ROCE_OPS_PY, "RoceWideResidual", "ag_bf16_start"),
        drop_self=True,
    )
    sig_ag_start.bind(object())
    sig_ag_start.bind(object(), is_padding=None)

    sig_ag_finish = _ast_func_to_signature(
        _collect_method_def(ROCE_OPS_PY, "RoceWideResidual", "ag_bf16_finish"),
        drop_self=True,
    )
    sig_ag_finish.bind(object())

    for fn_name, args in (
        ("_roce_ag_bf16_start", (object(),)),
        ("_roce_ag_bf16_start_fake", (object(),)),
        ("_roce_ag_bf16_finish", (object(), 8, object(), object())),
        ("_roce_ag_bf16_finish_fake", (object(), 8, object(), object())),
        ("_roce_ag_down_gate_start", (object(), object())),
        ("_roce_ag_down_gate_finish", (object(), object(), 8, object(), object())),
        ("_roce_ar_bf16_start", (object(),)),
        ("_roce_ar_bf16_finish", (object(), object(), object())),
    ):
        sig = _ast_func_to_signature(_collect_func_def(AR_WR_PY, fn_name))
        sig.bind(*args)

    sig_can_wqb = _ast_func_to_signature(
        _collect_method_def(
            INDEXER_PY, "MistralLarge5Indexer", "can_compute_local_wqb_slice"
        ),
        drop_self=True,
    )
    sig_can_wqb.bind(object())
    sig_can_wqb.bind(object(), allow_quantized=True)

    sig_comp_wqb = _ast_func_to_signature(
        _collect_method_def(
            INDEXER_PY, "MistralLarge5Indexer", "compute_local_wqb_slice"
        ),
        drop_self=True,
    )
    sig_comp_wqb.bind(object())

    sig_split_wqb = _ast_func_to_signature(
        _collect_method_def(
            SPARSE_MQA_PY, "MistralSparseMQAAttention", "can_split_wqb_with_qkv"
        ),
        drop_self=True,
    )
    sig_split_wqb.bind(object())
    sig_split_wqb.bind(object(), allow_quantized=True)

    sig_fwd_after_qkv = _ast_func_to_signature(
        _collect_method_def(
            SPARSE_MQA_PY, "MistralSparseMQAAttention", "forward_after_qkv"
        ),
        drop_self=True,
    )
    sig_fwd_after_qkv.bind(
        object(),
        object(),
        precomputed_wqb_q=object(),
        precomputed_indexer_weights=object(),
        output_token_indices=object(),
    )

    sig_moe_init = _ast_func_to_signature(
        _collect_method_def(MOE_PY, "MistralLatentMoE", "__init__"),
        drop_self=True,
    )
    sig_moe_init.bind(
        vllm_config=object(),
        config=object(),
        prefix="model.layers.60.mlp",
        has_shortcut=False,
        uses_wide_residual=False,
        draft_roce_overlap=True,
        draft_roce_overlap_max_tokens=32,
    )
    sig_moe_init.bind(
        vllm_config=object(),
        config=object(),
        prefix="model.layers.5.mlp",
        reduce_results=False,
    )

    sig_moe_draft = _ast_func_to_signature(
        _collect_method_def(MOE_PY, "MistralLatentMoE", "_forward_draft_roce_overlap"),
        drop_self=True,
    )
    sig_moe_draft.bind(object(), object(), object())

    col_src = ast.unparse(_collect_class_def(LINEAR_PY, "ColumnParallelLinear"))
    for attr in ("gather_output", "tp_size", "output_size_per_partition"):
        assert f"self.{attr}" in col_src, f"Missing ColumnParallelLinear.{attr}"

    row_src = ast.unparse(_collect_class_def(LINEAR_PY, "RowParallelLinear"))
    for attr in (
        "input_is_parallel",
        "input_size_per_partition",
        "tp_rank",
        "tp_size",
        "skip_bias_add",
        "output_size",
        "reduce_results",
    ):
        assert f"self.{attr}" in row_src, f"Missing RowParallelLinear.{attr}"

    if _MLP_REF_PY.is_file():
        mlp_src = ast.unparse(_collect_class_def(_MLP_REF_PY, "ClampedReLU2FeedForward"))
        for attr in ("self.clamp_scale", "self.w1", "self.w2"):
            assert attr in mlp_src, f"Missing {attr} in image-src mlp.py"
    if _MXFP8_REF_PY.is_file():
        sig_mxfp8_apply = _ast_func_to_signature(
            _collect_method_def(_MXFP8_REF_PY, "Mxfp8OnlineLinearMethod", "apply"),
            drop_self=True,
        )
        sig_mxfp8_apply.bind(object(), object(), bias=None)

    # Negative self-tests: bogus kwargs MUST raise TypeError!
    for fn_name, sig, bad_args, bad_kwargs in (
        ("MistralLatentMoE.__init__", sig_moe_init, (), dict(vllm_config=1, config=1, prefix="x", bogus=1)),
        ("can_compute_local_wqb_slice", sig_can_wqb, (object(),), dict(allow_fp4=True)),
        ("ag_bf16_finish", sig_ag_finish, (object(), object()), {}),
    ):
        try:
            sig.bind(*bad_args, **bad_kwargs)
        except TypeError:
            pass
        else:
            raise AssertionError(f"Negative self-test failed for {fn_name}")

    # Verify GPU test obeys all 4 lessons from tp8-int 7ab3bf3 AND binds
    # every Humming/MoERunner call in GPU_TEST_PY against real image-src!
    gpu_src = GPU_TEST_PY.read_text()
    assert "from vllm.model_executor.layers.quantization.utils.humming.moe import" in gpu_src
    assert "from vllm.model_executor.layers.quantization.utils.humming.schema import" in gpu_src
    assert "FusedMoEParallelConfig.make_no_parallel()" in gpu_src
    assert re.search(r"\bn_\w+\s*=\s*_diff_bytes", gpu_src)
    assert "runner.run(" not in gpu_src, "MoERunner is callable via runner(x, logits), not .run()"

    _check_gpu_test_calls_against_image_src(GPU_TEST_PY)
    print("[PASS] Real-source AST signature & attribute audit (+ negative self-tests)")


def _check_gpu_test_calls_against_image_src(gpu_path: Path) -> None:
    """Bind every Humming / MoERunner / CustomRoutingRouter / FusedMoEKernel
    call in `gpu_path` against real `image-src` / `ref-fused-moe` AST defs."""
    ref_map: dict[str, tuple[Path, str | None, str]] = {
        "FusedMoEConfig": (
            _IMAGE_SRC / "vllm/model_executor/layers/fused_moe/config.py",
            "FusedMoEConfig",
            "__init__",
        ),
        "CustomRoutingRouter": (
            _IMAGE_SRC / "vllm/model_executor/layers/fused_moe/router/custom_routing_router.py",
            "CustomRoutingRouter",
            "__init__",
        ),
        "MoERunner": (
            _IMAGE_SRC / "vllm/model_executor/layers/fused_moe/runner/moe_runner.py",
            "MoERunner",
            "__init__",
        ),
        "HummingIndexedExperts": (
            OVERLAY / "vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py",
            "HummingIndexedExperts",
            "__init__",
        ),
        "stage_moe_weights_for_humming": (
            _IMAGE_SRC / "vllm/model_executor/layers/quantization/utils/humming/moe.py",
            None,
            "stage_moe_weights_for_humming",
        ),
        "convert_to_humming_moe_kernel_format": (
            _IMAGE_SRC / "vllm/model_executor/layers/quantization/utils/humming/moe.py",
            None,
            "convert_to_humming_moe_kernel_format",
        ),
        "get_humming_moe_quant_config": (
            _IMAGE_SRC / "vllm/model_executor/layers/quantization/utils/humming/moe.py",
            None,
            "get_humming_moe_quant_config",
        ),
        "humming_moe_input_schema": (
            _IMAGE_SRC / "vllm/model_executor/layers/quantization/utils/humming/schema.py",
            None,
            "humming_moe_input_schema",
        ),
    }
    sigs: dict[str, inspect.Signature] = {}
    for name, (src_p, cls_name, fn_name) in ref_map.items():
        if not src_p.is_file():
            continue
        if cls_name is not None:
            try:
                fn = _collect_method_def(src_p, cls_name, fn_name)
            except AssertionError:
                continue
            sigs[name] = _ast_func_to_signature(fn, drop_self=True)
        else:
            fn = _collect_func_def(src_p, fn_name)
            sigs[name] = _ast_func_to_signature(fn, drop_self=False)

    tree = ast.parse(gpu_path.read_text(), filename=str(gpu_path))
    bound_count = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        callee = (
            node.func.id
            if isinstance(node.func, ast.Name)
            else (node.func.attr if isinstance(node.func, ast.Attribute) else None)
        )
        if callee not in sigs:
            continue
        if any(isinstance(a, ast.Starred) for a in node.args) or any(
            kw.arg is None for kw in node.keywords
        ):
            continue
        pos = [object() for _ in node.args]
        kw = {k.arg: object() for k in node.keywords if k.arg is not None}
        sigs[callee].bind(*pos, **kw)
        bound_count += 1
    assert bound_count >= 5, f"Expected >=5 real-source GPU test bindings, got {bound_count}"

    # Verify the CG capture test in GPU_TEST_PY checks `epoch == seq` before
    # and after `with torch.cuda.graph(g_ag):` (capture does NOT advance epoch!)
    # and pre-warms local kernels before a `cpu_group` barrier prior to RoCE!
    gpu_text = gpu_path.read_text()
    assert "CUDA graph capture must not advance epoch" in gpu_text
    assert "for m_warm in sorted({c[2] for c in cases}):" in gpu_text


def test_flag_defaults_and_parsing() -> None:
    """Flag `VLLM_MISTRAL5_DRAFT_ROCE_OVERLAP` defaults OFF and parses cleanly."""
    src = _extract_top_level(
        MTP_PY,
        {
            "ENV_DRAFT_ROCE_OVERLAP",
            "ENV_DRAFT_ROCE_OVERLAP_MAX_TOKENS",
            "DEFAULT_DRAFT_ROCE_OVERLAP_MAX_TOKENS",
            "_MTP_KV_ONLY_FALSY",
            "is_draft_roce_overlap_enabled",
            "draft_roce_overlap_max_tokens",
        },
    )
    ns: dict[str, Any] = {"os": os}
    exec(src, ns)

    with _env(
        {
            "VLLM_MISTRAL5_DRAFT_ROCE_OVERLAP": None,
            "VLLM_MISTRAL5_DRAFT_ROCE_OVERLAP_MAX_TOKENS": None,
        }
    ):
        assert ns["is_draft_roce_overlap_enabled"]() is False
        assert ns["draft_roce_overlap_max_tokens"]() == 32

    for val in ("", "0", "false", "False", "no", "off", " OFF "):
        with _env({"VLLM_MISTRAL5_DRAFT_ROCE_OVERLAP": val}):
            assert ns["is_draft_roce_overlap_enabled"]() is False

    for val in ("1", "true", "yes", "on"):
        with _env({"VLLM_MISTRAL5_DRAFT_ROCE_OVERLAP": val}):
            assert ns["is_draft_roce_overlap_enabled"]() is True

    with _env({"VLLM_MISTRAL5_DRAFT_ROCE_OVERLAP_MAX_TOKENS": "16"}):
        assert ns["draft_roce_overlap_max_tokens"]() == 16
    with _env({"VLLM_MISTRAL5_DRAFT_ROCE_OVERLAP_MAX_TOKENS": "-5"}):
        assert ns["draft_roce_overlap_max_tokens"]() == 0

    print("[PASS] VLLM_MISTRAL5_DRAFT_ROCE_OVERLAP default OFF & env parsing")


def test_roce_ag_bf16_failstop_and_protocol() -> None:
    """Exercise REAL extracted `RoceWideResidual.{ag_bf16_start, ag_bf16_finish}`
    on a mock runtime verifying 1-tensor launch args, valid_rows pointer,
    fail-stop ownership retention, stream check, and tag mismatch rejection."""
    src_ops = "\n\n".join(
        [
            "_PACK_BYTES = 16",
            _extract_method(ROCE_OPS_PY, "RoceWideResidual", "_finish_split"),
            _extract_method(ROCE_OPS_PY, "RoceWideResidual", "ag_bf16_start"),
            _extract_method(ROCE_OPS_PY, "RoceWideResidual", "ag_bf16_finish"),
        ]
    )
    cls_code = "class _MockOp:\n" + "\n".join(
        f"    {line}" if line else "" for line in src_ops.splitlines()
    )

    class _FakeLock:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _FakeCudaDevice:
        def __init__(self, dev):
            self.dev = dev

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    cur_stream_id = [1001]
    lib_calls: list[tuple[str, tuple[Any, ...]]] = []
    next_rc = [0]

    class _FakeLib:
        def roce_launch_ag_packed3_start_vr(self, *args):
            lib_calls.append(("start", args))
            return next_rc[0]

        def roce_launch_ag_packed3_finish_vr(self, *args):
            lib_calls.append(("finish", args))
            return next_rc[0]

    class _FakeTorchCuda:
        @staticmethod
        def device(d):
            return _FakeCudaDevice(d)

        @staticmethod
        def is_current_stream_capturing():
            return False

        @staticmethod
        def current_stream(_d):
            return SimpleNamespace(cuda_stream=cur_stream_id[0])

    class _FakeTorch:
        bfloat16 = "bfloat16"
        Tensor = _FakeTensor
        cuda = _FakeTorchCuda

    class _FakeLogger:
        def info(self, *a, **kw):
            pass

    ns: dict[str, Any] = {
        "_PACK_BYTES": 16,
        "torch": _FakeTorch,
        "ctypes": ctypes,
        "contextmanager": contextlib.contextmanager,
        "logger": _FakeLogger(),
    }
    exec(cls_code, ns)
    _MockOp = ns["_MockOp"]

    class _FakeRT:
        def __init__(self):
            self.device = "cuda:0"
            self.world_size = 8
            self.rail_count = 2
            self.rank = 3
            self.max_size = 2 * 1024 * 1024
            self.spin_limit = 1000
            self._closed = False
            self._proxy = object()
            self._lock = _FakeLock()
            self._split_owner = None
            self._send_base = 0x10000
            self._recv_base = 0x20000
            self._flag_base = 0x30000
            self._ctrl_base = 0x40000
            self._slot_bytes = 2 * 1024 * 1024
            self._layout = SimpleNamespace(flag_stride=64)
            self._epoch_address = 0x50000
            self._poison_address = 0x60000
            self.health_checks = 0

        def _require_no_split(self):
            if self._split_owner is not None:
                raise RuntimeError("split already in flight")

        def check_health(self):
            self.health_checks += 1

        def _order_stream(self, capturing):
            pass

        def _mark_stream(self, capturing):
            pass

    def _make_op():
        rt = _FakeRT()
        op = _MockOp()
        op._rt = rt
        op._roce_comm = SimpleNamespace(disabled=False)
        op._lib = _FakeLib()
        op._announced_split_ag_bf16 = False
        op._split_in_flight = None
        op._split_stream_ptr = 0
        op._split_num_tokens = 0
        op._split_ag_packs = (0, 0, 0)
        op._split_is_padding_ptr = 0
        op._resolve_valid_rows_padding_ptr = (
            lambda m, pad: 0xDEAD00 if pad is not None else 0
        )
        return op, rt

    op, rt = _make_op()
    sl = _FakeTensor([[0.0] * 128 for _ in range(6)], dtype="bfloat16", ptr=0x80000)
    out = _FakeTensor([[0.0] * 1024 for _ in range(6)], dtype="bfloat16", ptr=0x90000)

    op.ag_bf16_start(sl, is_padding=object())
    assert rt._split_owner is op
    assert op._split_in_flight == "ag_bf16"
    assert op._split_ag_packs == (16, 0, 0)
    assert lib_calls[-1][0] == "start"
    start_args = lib_calls[-1][1]
    assert start_args[2] == 0 and start_args[3] == 0
    assert start_args[4] == 6
    assert start_args[5] == 16 and start_args[6] == 0 and start_args[7] == 0
    assert start_args[13] == 0xDEAD00

    # Concurrent second start MUST fail-stop
    try:
        op.ag_bf16_start(sl)
    except RuntimeError as e:
        assert "split already in flight" in str(e)
    else:
        raise AssertionError("Expected concurrent ag_bf16_start to fail-stop")

    op.ag_bf16_finish(out)
    assert rt._split_owner is None
    assert op._split_in_flight is None
    fin_args = lib_calls[-1][1]
    assert fin_args[4] == 0 and fin_args[5] == 0
    assert fin_args[7] == 16 and fin_args[8] == 0 and fin_args[9] == 0
    assert fin_args[20] == 0xDEAD00

    # Wrong tag rejected
    op2, rt2 = _make_op()
    op2._split_in_flight = "ag_packed3"
    rt2._split_owner = op2
    try:
        op2.ag_bf16_finish(out)
    except RuntimeError as e:
        assert "expected 'ag_bf16'" in str(e)
    else:
        raise AssertionError("Expected tag mismatch RuntimeError")

    # Wrong stream fails and retains split lock
    op3, rt3 = _make_op()
    cur_stream_id[0] = 2001
    op3.ag_bf16_start(sl)
    cur_stream_id[0] = 2002
    try:
        op3.ag_bf16_finish(out)
    except RuntimeError as e:
        assert "same CUDA stream" in str(e)
    else:
        raise AssertionError("Expected wrong stream RuntimeError")
    assert rt3._split_owner is op3

    # Shape mismatch fails and retains split lock
    op4, rt4 = _make_op()
    cur_stream_id[0] = 3001
    op4.ag_bf16_start(sl)
    bad_out = _FakeTensor([[0.0] * 512 for _ in range(6)], dtype="bfloat16", ptr=0x90000)
    try:
        op4.ag_bf16_finish(bad_out)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected shape mismatch ValueError")
    assert rt4._split_owner is op4

    # Launch rc != 0 fails and retains split lock
    op5, rt5 = _make_op()
    next_rc[0] = 0
    op5.ag_bf16_start(sl)
    next_rc[0] = -1
    try:
        op5.ag_bf16_finish(out)
    except RuntimeError as e:
        assert "rc=-1" in str(e)
    else:
        raise AssertionError("Expected rc=-1 RuntimeError")
    assert rt5._split_owner is op5
    next_rc[0] = 0

    print("[PASS] RoceWideResidual.ag_bf16_{start,finish} protocol & fail-stop checks")


def test_runtime_ordering_and_bit_exactness() -> None:
    """Execute REAL extracted methods from `indexer.py`, `sparse_mqa.py`,
    `mtp.py`, and `moe.py` on a TP=4 IEEE-754 bit-exact pure-Python harness."""
    TP = 4
    H = 32
    L = 32
    E = 16
    WQB_OUT = 32  # 8/rank -> 16B aligned
    SH_INTER = 16  # 4/rank
    N_HEADS = 4

    idx_code = "class _RealIndexer:\n" + "\n".join(
        f"    {line}" if line else ""
        for line in (
            _extract_method(INDEXER_PY, "MistralLarge5Indexer", "can_compute_local_wqb_slice")
            + "\n\n"
            + _extract_method(INDEXER_PY, "MistralLarge5Indexer", "compute_local_wqb_slice")
        ).splitlines()
    )
    mqa_code = "class _RealSparseMQA:\n" + "\n".join(
        f"    {line}" if line else ""
        for line in _extract_method(
            SPARSE_MQA_PY, "MistralSparseMQAAttention", "can_split_wqb_with_qkv"
        ).splitlines()
    )
    mtp_code = "class _RealMTPLayer:\n" + "\n".join(
        f"    {line}" if line else ""
        for line in (
            _extract_method(MTP_PY, "MistralLarge5MTPDecoderLayer", "_run_self_attn")
            + "\n\n"
            + _extract_method(MTP_PY, "MistralLarge5MTPDecoderLayer", "forward_selected_tokens")
            + "\n\n"
            + _extract_method(MTP_PY, "MistralLarge5MTPDecoderLayer", "forward")
            + "\n\n"
            + _extract_method(MTP_PY, "MistralLarge5MTPDecoderLayer", "forward_kv_cache_only")
        ).splitlines()
    )
    moe_code = "class _RealMoE:\n" + "\n".join(
        f"    {line}" if line else ""
        for line in (
            _extract_method(MOE_PY, "MistralLatentMoE", "_run_shared_experts_w1_act")
            + "\n\n"
            + _extract_method(MOE_PY, "MistralLatentMoE", "_run_shared_experts_w2_fp32")
            + "\n\n"
            + _extract_method(MOE_PY, "MistralLatentMoE", "_run_shared_experts_w2_local")
            + "\n\n"
            + _extract_method(MOE_PY, "MistralLatentMoE", "_run_shared_experts_fp32")
            + "\n\n"
            + _extract_method(MOE_PY, "MistralLatentMoE", "_forward_draft_roce_overlap")
            + "\n\n"
            + _extract_method(MOE_PY, "MistralLatentMoE", "forward")
        ).splitlines()
    )

    class _FakeUnquantized:
        _use_sm121_bf16_decode = False

        def apply(self, layer, x, bias=None):
            return _linear(x, layer.weight, bias)

    class _FakeMxfp8Method:
        def apply(self, layer, x, bias=None):
            w_q = _FakeTensor(
                [[_bf16(v * 0.99609375) for v in row] for row in layer.weight.rows],
                dtype="bfloat16",
            )
            return _linear(x, w_q, bias)

    class _FakeColLinear:
        def __init__(self, weight, quant_method, *, gather_output=True, tp_size=TP):
            self.weight = weight
            self.quant_method = quant_method
            self.bias = None
            self.skip_bias_add = False
            self.gather_output = gather_output
            self.tp_size = tp_size
            self.output_size_per_partition = weight.shape[0]

    class _FakeRepLinear:
        def __init__(self, weight, quant_method):
            self.weight = weight
            self.quant_method = quant_method

    class _FakeRowLinear:
        def __init__(self, weight, quant_method, *, reduce_results=True, tp_rank=0, tp_size=TP):
            self.weight = weight
            self.quant_method = quant_method
            self.bias = None
            self.skip_bias_add = False
            self.input_is_parallel = True
            self.input_size_per_partition = weight.shape[1]
            self.output_size = weight.shape[0]
            self.reduce_results = reduce_results
            self.tp_rank = tp_rank
            self.tp_size = tp_size

    class _FakeIdx:
        def __init__(self, vals: list[int]):
            self.vals = vals

        def long(self) -> list[int]:
            return self.vals

    def _clamped_relu2(x: _FakeTensor, scale: float) -> _FakeTensor:
        out_rows = []
        for row in x.rows:
            out_r = []
            for v in row:
                c = _f32(scale * math.tanh(_f32(v / scale)))
                r = c if c > 0.0 else 0.0
                out_r.append(_f32(r * r))
            out_rows.append(out_r)
        return _FakeTensor(out_rows, dtype=x.dtype, is_cuda=x.is_cuda)

    class _FakeF:
        @staticmethod
        def linear(x, w, bias=None):
            return _linear(x, w, bias)

    rng = random.Random(20261228)
    w_wqb_full = _rand_tensor(rng, WQB_OUT, H)
    w_qkv = _rand_tensor(rng, H, H)
    w_o_full = _rand_tensor(rng, H, H)
    w_down_full = _rand_tensor(rng, L, H)
    w_gate_full = _rand_tensor(rng, E, H)
    w_up_full = _rand_tensor(rng, H, L)
    w_sh_w1_full = _rand_tensor(rng, SH_INTER, H)
    w_sh_w2_full = _rand_tensor(rng, H, SH_INTER)
    w_exp_full = _rand_tensor(rng, L, L)

    fake_envs = SimpleNamespace(VLLM_BATCH_INVARIANT=False)
    capture_mode = ["full"]

    def _run_scenario(
        *,
        draft_overlap: bool,
        selected_rows: bool,
        M: int,
        short_mode: bool,
        quantized_wqb: bool,
        has_shortcut: bool,
        up_proj_shard: bool,
        shard_down_gate: bool,
        batch_invariant: bool = False,
        max_tokens: int = 32,
        kv_cache_only: bool = False,
    ) -> tuple[_FakeTensor | None, list[str]]:
        fake_envs.VLLM_BATCH_INVARIANT = batch_invariant
        capture_mode[0] = "short" if short_mode else "full"

        events: list[str] = []
        split_state: dict[str, Any] = {"in_flight": None}

        def _require_no_split(caller: str):
            if split_state["in_flight"] is not None:
                raise AssertionError(
                    f"Split-lock violation: {caller} while {split_state['in_flight']!r} in flight"
                )

        def _all_gather_wqb(local_slice: _FakeTensor, q_in: _FakeTensor) -> _FakeTensor:
            qm = _FakeMxfp8Method() if quantized_wqb else _FakeUnquantized()
            chunk = WQB_OUT // TP
            slices = []
            for r in range(TP):
                layer_r = _FakeColLinear(w_wqb_full[r * chunk : (r + 1) * chunk], qm)
                slices.append(qm.apply(layer_r, q_in, bias=None))
            assert _diff_bits(local_slice, slices[0]) == 0
            return _cat_cols(slices)

        def _all_gather_dg(
            router_in: _FakeTensor, down_slice: _FakeTensor, gate_slice: _FakeTensor
        ) -> tuple[_FakeTensor, _FakeTensor]:
            d_chunk = L // TP
            g_chunk = E // TP
            d_slices = [
                _linear(router_in, w_down_full[r * d_chunk : (r + 1) * d_chunk])
                for r in range(TP)
            ]
            g_slices = [
                _linear(
                    router_in.float(),
                    w_gate_full[r * g_chunk : (r + 1) * g_chunk].float(),
                )
                for r in range(TP)
            ]
            assert _diff_bits(down_slice, d_slices[0]) == 0
            assert _diff_bits(gate_slice, g_slices[0]) == 0
            return _cat_cols(d_slices), _cat_cols(g_slices)

        def _all_reduce_sum(t: _FakeTensor, tag: str) -> _FakeTensor:
            _require_no_split(f"all_reduce({tag})")
            events.append(f"tp_ar:{tag}")
            out_rows = []
            for row in t.rows:
                out_r = []
                for v in row:
                    acc = _f32(0.0)
                    for r in range(TP):
                        acc = _f32(acc + _f32(v * _f32(1.0 + 0.05 * r)))
                    out_r.append(acc)
                out_rows.append(out_r)
            return _FakeTensor(out_rows, dtype=t.dtype, is_cuda=t.is_cuda)

        last_q_in: list[_FakeTensor] = []
        last_router_in: list[_FakeTensor] = []

        class _FakeVllmOps:
            @staticmethod
            def mistral_large5_clamped_relu2(x, scale):
                events.append("shared_relu2")
                return _clamped_relu2(x, scale)

            @staticmethod
            def mistral_large5_roce_ag_bf16_start(wqb_slice):
                _require_no_split("ag_bf16_start")
                split_state["in_flight"] = "ag_bf16"
                events.append("ag_bf16_start")
                return _FakeTensor([[0.0]], dtype="bfloat16")

            @staticmethod
            def mistral_large5_roce_ag_bf16_finish(wqb_slice, tp_size, tok, dep):
                assert split_state["in_flight"] == "ag_bf16"
                split_state["in_flight"] = None
                events.append("ag_bf16_finish")
                return _all_gather_wqb(wqb_slice, last_q_in[-1])

            @staticmethod
            def mistral_large5_roce_ag_down_gate_start(down_slice, gate_slice):
                _require_no_split("ag_down_gate_start")
                split_state["in_flight"] = "ag_packed3"
                events.append("ag_dg_start")
                return _FakeTensor([[0.0]], dtype="bfloat16")

            @staticmethod
            def mistral_large5_roce_ag_down_gate_finish(
                down_slice, gate_slice, tp_size, tok, dep
            ):
                assert split_state["in_flight"] == "ag_packed3"
                split_state["in_flight"] = None
                events.append("ag_dg_finish")
                return _all_gather_dg(last_router_in[-1], down_slice, gate_slice)

            @staticmethod
            def mistral_large5_roce_ar_bf16_start(partial):
                _require_no_split("ar_bf16_start")
                split_state["in_flight"] = "ar_bf16"
                events.append("ar_lat_start")
                return _FakeTensor([[0.0]], dtype="bfloat16")

            @staticmethod
            def mistral_large5_roce_ar_bf16_finish(partial, tok, dep):
                assert split_state["in_flight"] == "ar_bf16"
                split_state["in_flight"] = None
                events.append("ar_lat_finish")
                out_rows = []
                for row in partial.rows:
                    out_r = []
                    for v in row:
                        acc = _f32(0.0)
                        for r in range(TP):
                            acc = _f32(acc + _f32(v * _f32(1.0 + 0.05 * r)))
                        out_r.append(acc)
                    out_rows.append(out_r)
                return _FakeTensor(out_rows, dtype=partial.dtype, is_cuda=partial.is_cuda)

        class _FakeTorchProxy:
            Tensor = _FakeTensor
            bfloat16 = "bfloat16"
            float32 = "float32"
            ops = SimpleNamespace(vllm=_FakeVllmOps)

        fake_ar_mod = types.ModuleType(
            "vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual"
        )

        def _gather_down_gate_packed(down_slice, gate_slice, tp_size):
            _require_no_split("gather_down_gate_packed")
            events.append("ag_dg_blocking")
            return _all_gather_dg(last_router_in[-1], down_slice, gate_slice)

        fake_ar_mod.gather_down_gate_packed = _gather_down_gate_packed  # type: ignore[attr-defined]
        pkg_chain = [
            "vllm",
            "vllm.models",
            "vllm.models.mistral",
            "vllm.models.mistral.mistral_large5",
            "vllm.models.mistral.mistral_large5.nvidia",
            fake_ar_mod.__name__,
        ]
        saved_mods = {k: sys.modules.get(k) for k in pkg_chain}
        prev_mod = None
        for idx_p, pkg_name in enumerate(pkg_chain):
            if idx_p == len(pkg_chain) - 1:
                mod = fake_ar_mod
            else:
                mod = types.ModuleType(pkg_name)
                mod.__path__ = []  # type: ignore[attr-defined]
            sys.modules[pkg_name] = mod
            if prev_mod is not None:
                setattr(prev_mod, pkg_name.rsplit(".", 1)[-1], mod)
            prev_mod = mod

        try:
            idx_ns: dict[str, Any] = {
                "torch": _FakeTorchProxy,
                "F": _FakeF,
                "envs": fake_envs,
                "ReplicatedLinear": _FakeRepLinear,
                "ColumnParallelLinear": _FakeColLinear,
                "UnquantizedLinearMethod": _FakeUnquantized,
                "get_key_split_capture_mode": lambda: capture_mode[0],
            }
            exec(idx_code, idx_ns)
            _RealIndexer = idx_ns["_RealIndexer"]

            mqa_ns: dict[str, Any] = {"torch": _FakeTorchProxy}
            exec(mqa_code, mqa_ns)
            _RealSparseMQA = mqa_ns["_RealSparseMQA"]

            moe_ns: dict[str, Any] = {
                "torch": _FakeTorchProxy,
                "F": _FakeF,
                "envs": fake_envs,
                "QuantizedActivation": type("_NeverQA", (), {}),
                "clamped_relu2": _clamped_relu2,
                "tensor_model_parallel_all_reduce": lambda x: _all_reduce_sum(x, "moe"),
                "_apply_row_parallel_fp32": lambda layer, x: (
                    events.append("shared_w2_fp32")
                    or _linear(x.float(), layer.weight.float())
                ),
                "local_router_logits": lambda g_, x_: x_,
            }
            exec(moe_code, moe_ns)
            _RealMoE = moe_ns["_RealMoE"]
            _RealMoE.__call__ = _RealMoE.forward  # type: ignore[method-assign]

            mtp_ns: dict[str, Any] = {
                "torch": _FakeTorchProxy,
                "envs": fake_envs,
                "MistralLatentMoE": _RealMoE,
            }
            exec(mtp_code, mtp_ns)
            _RealMTPLayer = mtp_ns["_RealMTPLayer"]

            # Wire Indexer
            idx_obj = _RealIndexer()
            idx_obj._short_decode = True
            idx_obj._wqb_split_max_tokens = 32
            idx_obj._wqb_hybrid_split = False
            idx_obj._wqb_row_split = True
            idx_obj.use_fused_fp8 = True
            qm_wqb = _FakeMxfp8Method() if quantized_wqb else _FakeUnquantized()
            idx_obj.wq_b = _FakeColLinear(w_wqb_full[: WQB_OUT // TP], qm_wqb)
            idx_obj._run_q_input_norm = lambda x: (
                last_q_in.append(
                    _FakeTensor([[_bf16(v * 0.95) for v in row] for row in x.rows], dtype="bfloat16")
                )
                or last_q_in[-1]
            )
            idx_obj.prepare_k_and_weights = lambda x: (
                events.append("prepare_k_and_weights")
                or _FakeTensor(
                    [[_bf16(v * 0.5) for v in row[:N_HEADS]] for row in x.rows],
                    dtype="bfloat16",
                )
            )

            def _idx_call(x, *, precomputed_q=None):
                if capture_mode[0] == "short":
                    events.append("indexer_short_fill")
                    return _FakeTensor([[0.0] * 4 for _ in range(x.shape[0])], dtype="bfloat16")
                if precomputed_q is None:
                    q_local = idx_obj.compute_local_wqb_slice(x)
                    _require_no_split("wqb_blocking_ag")
                    events.append("ag_wqb_blocking")
                    q = _all_gather_wqb(q_local, last_q_in[-1])
                else:
                    q = precomputed_q
                w = idx_obj.prepare_k_and_weights(x)
                events.append("indexer_score")
                return _FakeTensor(
                    [[_bf16(a + b) for a, b in zip(rq[:4], rw)] for rq, rw in zip(q.rows, w.rows)],
                    dtype="bfloat16",
                )

            def _idx_finish_pre_k(x, pre_w, *, precomputed_q=None):
                assert capture_mode[0] != "short" and precomputed_q is not None
                events.append("indexer_score")
                return _FakeTensor(
                    [[_bf16(a + b) for a, b in zip(rq[:4], rw)] for rq, rw in zip(precomputed_q.rows, pre_w.rows)],
                    dtype="bfloat16",
                )

            idx_obj.finish_with_precomputed_k = _idx_finish_pre_k

            # Wire SparseMQA
            mqa_obj = _RealSparseMQA()
            mqa_obj.indexer = idx_obj
            mqa_obj.qkv_proj = SimpleNamespace(gather_output=False)
            mqa_obj.can_precompute_indexer_k = lambda x: True

            def _qkv_only(x):
                events.append("qkv_proj")
                return _linear(x, w_qkv)

            def _after_qkv(
                qkv,
                x,
                *,
                precomputed_wqb_q=None,
                precomputed_indexer_weights=None,
                output_token_indices=None,
            ):
                if precomputed_indexer_weights is not None:
                    idx_out = idx_obj.finish_with_precomputed_k(
                        x, precomputed_indexer_weights, precomputed_q=precomputed_wqb_q
                    )
                else:
                    idx_out = _idx_call(x, precomputed_q=precomputed_wqb_q)
                events.append("attn")
                attn_out = _FakeTensor(
                    [[_bf16(v + ir[0]) for v in qr] for qr, ir in zip(qkv.rows, idx_out.rows)],
                    dtype="bfloat16",
                )
                if output_token_indices is not None:
                    attn_out = attn_out.index_select(0, output_token_indices)
                events.append("o_proj")
                o_local = _linear(attn_out, w_o_full)
                return _all_reduce_sum(o_local, "o_proj")

            mqa_obj.forward_qkv_only = _qkv_only
            mqa_obj.forward_after_qkv = _after_qkv
            mqa_obj.forward_kv_cache_only = lambda x: events.append("kv_cache_only")

            class _CallableMQA:
                def __getattr__(self, name):
                    return getattr(mqa_obj, name)

                def __call__(self, x, *, output_token_indices=None):
                    qkv = _qkv_only(x)
                    return _after_qkv(qkv, x, output_token_indices=output_token_indices)

            # Wire MoE
            moe_obj = _RealMoE()
            moe_obj._uses_wide_residual = False
            moe_obj._shard_down_gate = shard_down_gate
            moe_obj._down_gate_ready = True
            moe_obj._down_gate_tp_size = TP
            moe_obj._down_gate_active_max_tokens = 8
            moe_obj._up_proj_shard = up_proj_shard
            moe_obj._up_proj_shard_ready = True
            moe_obj._up_proj_shard_active_max_tokens = 16
            moe_obj._up_proj_shard_bf16_ar = False
            moe_obj._reduce_combined = True
            moe_obj._overlap_shared_with_ar = False
            moe_obj._draft_roce_overlap = bool(draft_overlap and not batch_invariant)
            moe_obj._draft_roce_overlap_max_tokens = max_tokens
            moe_obj._record_w2_sparsity = False
            moe_obj._prefix = "model.layers.60.mlp"
            moe_obj.shortcut_norm = lambda x: _FakeTensor(
                [[_bf16(v * 0.9) for v in row] for row in x.rows], dtype="bfloat16"
            )
            moe_obj.compute_local_down_gate = lambda r_in, d_in: (
                last_router_in.append(r_in)
                or events.append("down_gate_slice")
                or (
                    _linear(d_in, w_down_full[: L // TP]),
                    _linear(r_in.float(), w_gate_full[: E // TP].float()),
                )
            )
            moe_obj.gate = lambda x: (
                events.append("gate_rep") or (_linear(x.float(), w_gate_full.float()), None)
            )
            moe_obj.routed_expert_down_proj = lambda x: (
                events.append("down_rep") or (_linear(x, w_down_full), None)
            )

            def _experts(routed_in, router_logits):
                events.append("experts")
                base = _linear(routed_in, w_exp_full)
                out_rows = []
                for br, gr in zip(base.rows, router_logits.rows):
                    sc = _bf16(sum(gr) / len(gr))
                    out_rows.append([_bf16(v + sc) for v in br])
                out = _FakeTensor(out_rows, dtype="bfloat16")
                if not moe_obj._draft_roce_overlap:
                    out = _all_reduce_sum(out, "experts_internal")
                return out

            moe_obj.experts = _experts
            moe_obj.routed_expert_norm = lambda x: (
                events.append("routed_norm")
                or _FakeTensor([[_bf16(v * 0.98) for v in row] for row in x.rows], dtype="bfloat16")
            )
            moe_obj._run_up_proj_shard_fp32 = lambda x: (
                events.append("up_proj_shard")
                or _linear(x[..., : L // TP].float(), w_up_full[..., : L // TP].float())
            )
            moe_obj.routed_expert_up_proj = lambda x: (
                events.append("up_proj_rep") or (_linear(x, w_up_full), None)
            )
            w2_row = _FakeRowLinear(
                w_sh_w2_full[..., : SH_INTER // TP],
                _FakeUnquantized(),
                reduce_results=True,
                tp_rank=0,
                tp_size=TP,
            )

            class _SharedObj:
                clamp_scale = 7.0
                w1 = staticmethod(
                    lambda x: (
                        events.append("shared_w1")
                        or (_linear(x, w_sh_w1_full[: SH_INTER // TP]), None)
                    )
                )
                w2 = w2_row

                def __call__(self, x):
                    a = _clamped_relu2(_linear(x, w_sh_w1_full[: SH_INTER // TP]), 7.0)
                    events.append("shared_full")
                    loc = _linear(a, w2_row.weight)
                    return _all_reduce_sum(loc, "shared_w2")

            moe_obj.shared_experts = _SharedObj()

            layer = _RealMTPLayer()
            layer.has_shortcut = has_shortcut
            layer._draft_tp_size = TP
            layer._draft_roce_overlap = bool(draft_overlap and not batch_invariant)
            layer._draft_roce_overlap_max_tokens = max_tokens
            layer.self_attn = _CallableMQA()
            layer.mlp = moe_obj
            layer.input_layernorm = lambda x, r=None: (
                _FakeTensor([[_bf16(v * 0.97) for v in row] for row in x.rows], dtype="bfloat16")
                if r is None
                else (
                    _FakeTensor(
                        [[_bf16((a + b) * 0.97) for a, b in zip(rx, rr)] for rx, rr in zip(x.rows, r.rows)],
                        dtype="bfloat16",
                    ),
                    x + r,
                )
            )
            layer.post_attention_layernorm = lambda x, r: (
                _FakeTensor(
                    [[_bf16((a + b) * 0.96) for a, b in zip(rx, rr)] for rx, rr in zip(x.rows, r.rows)],
                    dtype="bfloat16",
                ),
                x + r,
            )

            in_rng = random.Random(1234 + M)
            h_in = _rand_tensor(in_rng, M, H, scale=0.2)
            if kv_cache_only:
                layer.forward_kv_cache_only(h_in, None)
                assert split_state["in_flight"] is None
                return None, events

            if selected_rows:
                out, res = layer.forward_selected_tokens(h_in, None, _FakeIdx([M - 1]))
            else:
                out, res = layer.forward(h_in, None)
            assert split_state["in_flight"] is None, "Split left open at end of layer!"
            return _cat_cols([out.float(), res.float()]), events
        finally:
            for pkg_name, orig_mod in saved_mods.items():
                if orig_mod is None:
                    sys.modules.pop(pkg_name, None)
                else:
                    sys.modules[pkg_name] = orig_mod

    configs = [
        dict(selected_rows=True, M=6, short_mode=False, quantized_wqb=True, has_shortcut=False, up_proj_shard=True, shard_down_gate=True),
        dict(selected_rows=True, M=6, short_mode=True, quantized_wqb=True, has_shortcut=False, up_proj_shard=True, shard_down_gate=True),
        dict(selected_rows=False, M=1, short_mode=False, quantized_wqb=True, has_shortcut=False, up_proj_shard=True, shard_down_gate=True),
        dict(selected_rows=False, M=1, short_mode=True, quantized_wqb=True, has_shortcut=False, up_proj_shard=True, shard_down_gate=True),
        dict(selected_rows=False, M=6, short_mode=False, quantized_wqb=False, has_shortcut=False, up_proj_shard=True, shard_down_gate=True),
        dict(selected_rows=False, M=8, short_mode=False, quantized_wqb=True, has_shortcut=False, up_proj_shard=True, shard_down_gate=True),
        dict(selected_rows=False, M=4, short_mode=False, quantized_wqb=True, has_shortcut=True, up_proj_shard=True, shard_down_gate=True),
        dict(selected_rows=False, M=4, short_mode=False, quantized_wqb=True, has_shortcut=False, up_proj_shard=False, shard_down_gate=True),
        dict(selected_rows=False, M=4, short_mode=False, quantized_wqb=True, has_shortcut=False, up_proj_shard=True, shard_down_gate=False),
        dict(selected_rows=False, M=40, short_mode=False, quantized_wqb=True, has_shortcut=False, up_proj_shard=True, shard_down_gate=True),
        dict(selected_rows=False, M=4, short_mode=False, quantized_wqb=True, has_shortcut=False, up_proj_shard=True, shard_down_gate=True, batch_invariant=True),
    ]

    for cfg in configs:
        ref, ref_ev = _run_scenario(draft_overlap=False, **cfg)
        got, got_ev = _run_scenario(draft_overlap=True, **cfg)
        assert ref is not None and got is not None
        n_diff = _diff_bits(ref, got)
        assert n_diff == 0, f"Bit diff ({n_diff} elems) for cfg={cfg}\nref_ev={ref_ev}\ngot_ev={got_ev}"

        is_active = (cfg["M"] <= 32) and not cfg.get("batch_invariant", False)
        if is_active:
            if not cfg["short_mode"]:
                i_s = got_ev.index("ag_bf16_start")
                i_q = got_ev.index("qkv_proj")
                i_k = got_ev.index("prepare_k_and_weights")
                i_f = got_ev.index("ag_bf16_finish")
                assert i_s < i_q < i_k < i_f, f"Bad wq_b order: {got_ev}"
                assert "ag_wqb_blocking" not in got_ev
            else:
                assert "ag_bf16_start" not in got_ev and "ag_bf16_finish" not in got_ev

            if cfg["shard_down_gate"]:
                i_s = got_ev.index("ag_dg_start")
                i_w1 = got_ev.index("shared_w1")
                i_r = got_ev.index("shared_relu2")
                i_f = got_ev.index("ag_dg_finish")
                assert i_s < i_w1 < i_r < i_f, f"Bad down+gate order: {got_ev}"
                assert "ag_dg_blocking" not in got_ev

            i_ls = got_ev.index("ar_lat_start")
            i_lf = got_ev.index("ar_lat_finish")
            assert i_ls < i_lf, f"Bad latent AR order: {got_ev}"
            if cfg["up_proj_shard"]:
                i_w2 = got_ev.index("shared_w2_fp32")
                assert i_ls < i_w2 < i_lf, f"shared_w2_fp32 not inside latent AR: {got_ev}"
        else:
            assert "ag_bf16_start" not in got_ev
            assert "ag_dg_start" not in got_ev
            assert "ar_lat_start" not in got_ev
            assert any(e.startswith("tp_ar:") for e in got_ev)

    _, kv_ev = _run_scenario(
        draft_overlap=True,
        selected_rows=False,
        M=64,
        short_mode=False,
        quantized_wqb=True,
        has_shortcut=False,
        up_proj_shard=True,
        shard_down_gate=True,
        kv_cache_only=True,
    )
    assert kv_ev == ["kv_cache_only"], f"Unexpected events in kv_cache_only: {kv_ev}"

    print(
        f"[PASS] Runtime ordering, split-lock exclusivity & 0-bit exactness "
        f"across {len(configs)} scenarios + kv_cache_only"
    )


def main() -> None:
    test_syntax_and_cu_guards()
    test_real_source_signature_and_attribute_audit()
    test_flag_defaults_and_parsing()
    test_roce_ag_bf16_failstop_and_protocol()
    test_runtime_ordering_and_bit_exactness()
    print("ALL DRAFT ROCE OVERLAP CPU TESTS PASSED")


if __name__ == "__main__":
    main()
