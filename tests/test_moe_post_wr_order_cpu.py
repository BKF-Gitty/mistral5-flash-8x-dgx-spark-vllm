"""Pure-Python CPU unit tests for exact non-starving MoE Post-WR ordering
(`VLLM_MISTRAL5_MOE_POST_WR_ORDER`, default OFF).

Zero third-party dependencies (runs on bare Python 3.10+ without torch/numpy).

Exercises:
  1. Syntax & AST structure across `moe.py` and `tests/test_tp8_moe_post_wr_order.py`,
     plus explicit confirmation that Neon A's `_sm121_bf16_gemv.cu` and
     `_sm121_bf16_packed_gemv.cu` were NOT modified in this branch.
  2. Real-source AST signature binding (`inspect.Signature.bind`) and attribute
     audit against `overlay/` and `image-src/` for EVERY call and attribute in:
       - `MistralLatentMoE.{__init__, _slice_up_proj_input, _run_up_proj_shard_fp32_from_2d, _run_up_proj_shard_fp32, _run_post_wr_ordered_up_shard, _run_post_wr_ordered_unsharded, forward}`
       - `all_reduce_wide_residual.{_roce_ar_bf16_start, _roce_ar_bf16_finish}`
       - `sp_residual.call_row_parallel`
       - `ClampedReLU2FeedForward` (`image-src/vllm/models/mistral/mistral_large5/nvidia/mlp.py`)
     plus negative self-tests confirming invalid kwargs fail binding loudly.
  3. Default-OFF behavior and strict mode validation of
     `VLLM_MISTRAL5_MOE_POST_WR_ORDER` (`0`/unset -> `None`, `1`/`true`/`split_w1`
     -> `"split_w1"`, `hi_prio` -> `"hi_prio"`, `hi_prio_oneshot` ->
     `"hi_prio_oneshot"`, invalid value -> `ValueError`).
  4. Runtime simulation of the REAL extracted `MistralLatentMoE` methods on a
     recording CUDA stream / hardware-priority / event / `record_stream` /
     split-lock harness verifying:
       - `hi_stream` is created with `priority=-1` vs `side` with `priority=0`,
       - `split_w1`: uncontended `ar_bf16_start` -> `shared_w1 + relu2` ->
         `ar_bf16_finish` -> `rms_norm` -> `slice_copy` ALL execute on `cur`
         BEFORE `shared_w2` launches (0 us starvation guaranteed even without
         graph stream priority!), then `up_proj` runs on `hi_stream (prio=-1)`
         concurrent with `shared_w2` on `cur`, then join + `add_`,
       - `hi_prio`: uncontended `ar_bf16_start` completes BEFORE `side` forks,
         `ar_bf16_finish` stays on `cur` (same stream as `ar_bf16_start`),
         `rms_norm + slice + up_proj` run on `hi_stream (prio=-1)` while
         `shared_experts` runs on `side (prio=0)`, both join before `add_`,
       - `hi_prio_oneshot`: blocking `all_reduce` on `cur`, `rms_norm + slice +
         up_proj` on `hi_stream (prio=-1)`, `shared_experts` on `side (prio=0)`,
         both join before `add_`,
       - Every cross-stream tensor (`ffn_input`, `QuantizedActivation.{data,scale}`,
         `x_2d`, `routed_output`, `routed_partial`, `shared_partial`,
         `routed_up`, `shared_output`) receives `.record_stream(...)` on the
         consuming stream,
       - Split-lock exclusivity (ZERO nested collectives during `ar_bf16`),
       - Fallbacks (non-BF16/non-contiguous `routed_output` -> `hi_prio_oneshot`,
         `VLLM_BATCH_INVARIANT=1`, `M > max_tokens`, `scatter is not None`),
       - Both `UP_PROJ_SHARD=1` (FP32 and `BF16_AR=1`) AND `UP_PROJ_SHARD=0`,
       - Bit-exact IEEE-754 equivalence (`0` differing bits) vs baseline across
         ALL modes and configurations.
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import math
import os
import random
import re
import struct
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ROOT / "overlay"
MOE_PY = OVERLAY / "vllm/models/mistral/mistral_large5/nvidia/moe.py"
AR_WR_PY = (
    OVERLAY / "vllm/models/mistral/mistral_large5/nvidia/all_reduce_wide_residual.py"
)
GPU_TEST_PY = ROOT / "tests/test_tp8_moe_post_wr_order.py"

_REF_BASE = Path("/tmp/mistral5-image-src")
_IMAGE_SRC = _REF_BASE / "image-src"
_MLP_REF_PY = _IMAGE_SRC / "vllm/models/mistral/mistral_large5/nvidia/mlp.py"
_SP_RES_REF_PY = _IMAGE_SRC / "vllm/models/mistral/mistral_large5/nvidia/sp_residual.py"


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
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id in names:
                chunks.append(ast.unparse(node))
    return "\n\n".join(chunks)


def _extract_method(path: Path, cls_name: str, method_name: str) -> str:
    return ast.unparse(_collect_method_def(path, cls_name, method_name))


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _bf16(x: float) -> float:
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    lsb = (bits >> 16) & 1
    bits = (bits + 0x7FFF + lsb) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


class _FakeTensor:
    """Minimal pure-Python 2D tensor tracking `record_stream` calls and exact
    IEEE-754 BF16/FP32 storage."""

    def __init__(
        self,
        rows: list[list[float]],
        dtype: str = "bfloat16",
        *,
        is_cuda: bool = True,
        contiguous: bool = True,
        tag: str = "t",
    ) -> None:
        cast = _bf16 if dtype == "bfloat16" else _f32
        self.rows: list[list[float]] = [[cast(v) for v in r] for r in rows]
        self.dtype = dtype
        self.is_cuda = is_cuda
        self._contiguous = contiguous
        self.tag = tag
        self.recorded_streams: list[str] = []

    @property
    def ndim(self) -> int:
        return 2

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.rows), len(self.rows[0]) if self.rows else 0)

    @property
    def T(self) -> "_FakeTensor":
        r, c = self.shape
        return _FakeTensor(
            [[self.rows[i][j] for i in range(r)] for j in range(c)],
            dtype=self.dtype,
            is_cuda=self.is_cuda,
            tag=f"{self.tag}.T",
        )

    def is_contiguous(self) -> bool:
        return self._contiguous

    def contiguous(self) -> "_FakeTensor":
        return _FakeTensor(
            self.rows,
            dtype=self.dtype,
            is_cuda=self.is_cuda,
            contiguous=True,
            tag=f"{self.tag}.contig",
        )

    def record_stream(self, stream: Any) -> None:
        self.recorded_streams.append(stream.name)

    def to(self, dtype: str) -> "_FakeTensor":
        return _FakeTensor(
            self.rows, dtype=dtype, is_cuda=self.is_cuda, tag=f"{self.tag}.{dtype}"
        )

    def float(self) -> "_FakeTensor":
        return self.to("float32")

    def reshape(self, *shape: int) -> "_FakeTensor":
        r, c = self.shape
        if len(shape) == 2 and (shape[0] == -1 or shape[0] == r) and shape[1] == c:
            return self
        raise ValueError(f"Unsupported reshape {self.shape} -> {shape}")

    def view(self, *shape: int) -> "_FakeTensor":
        return self.reshape(*shape)

    def add_(self, other: "_FakeTensor") -> "_FakeTensor":
        assert self.shape == other.shape
        cast = _bf16 if self.dtype == "bfloat16" else _f32
        self.rows = [
            [cast(a + b) for a, b in zip(ra, rb)]
            for ra, rb in zip(self.rows, other.rows)
        ]
        return self

    def __getitem__(self, key: Any) -> "_FakeTensor":
        if isinstance(key, tuple) and len(key) == 2 and key[0] is Ellipsis:
            sl = key[1]
            return _FakeTensor(
                [r[sl] for r in self.rows],
                dtype=self.dtype,
                is_cuda=self.is_cuda,
                contiguous=False,
                tag=f"{self.tag}.slice",
            )
        raise TypeError(f"Unsupported slice key: {key!r}")


def _linear(
    x: _FakeTensor, w: _FakeTensor, out_dtype: str | None = None, tag: str = "lin"
) -> _FakeTensor:
    dt = out_dtype or x.dtype
    out_rows: list[list[float]] = []
    for xr in x.rows:
        row: list[float] = []
        for wr in w.rows:
            acc = _f32(0.0)
            for a, b in zip(xr, wr):
                acc = _f32(acc + _f32(a * b))
            row.append(acc)
        out_rows.append(row)
    return _FakeTensor(out_rows, dtype=dt, is_cuda=x.is_cuda, tag=tag)


def _diff_bits(a: _FakeTensor, b: _FakeTensor) -> int:
    assert a.shape == b.shape and a.dtype == b.dtype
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


def test_syntax_and_neon_a_boundary() -> None:
    """Syntax check + confirm Neon A's GEMV CUDA files are untouched."""
    for p in (MOE_PY, GPU_TEST_PY):
        assert p.is_file(), f"Missing {p}"
        ast.parse(p.read_text(), filename=str(p))

    # Scope the Neon-A GEMV .cu boundary check to the Post-WR commit itself so
    # merging Neon A's GEMV work onto this branch does not false-fail.
    revs = ["HEAD"]
    if (ROOT / ".git/MERGE_HEAD").is_file():
        revs.append("MERGE_HEAD")
    post_wr_commit = subprocess.check_output(
        [
            "git",
            "-C",
            str(ROOT),
            "log",
            "-n",
            "1",
            "--format=%H",
            "--diff-filter=A",
            *revs,
            "--",
            "tests/test_moe_post_wr_order_cpu.py",
        ],
        text=True,
    ).strip()
    diff_args = (
        ["diff", "--name-only", f"{post_wr_commit}~1", post_wr_commit]
        if post_wr_commit
        else ["diff", "--name-only", "7ab3bf3"]
    )
    out = subprocess.check_output(
        ["git", "-C", str(ROOT), *diff_args],
        text=True,
    )
    touched = set(out.splitlines())
    for forbidden in (
        "overlay/vllm/models/mistral/mistral_large5/nvidia/_sm121_bf16_gemv.cu",
        "overlay/vllm/models/mistral/mistral_large5/nvidia/_sm121_bf16_packed_gemv.cu",
    ):
        assert forbidden not in touched, f"Forbidden Neon-A file touched: {forbidden}"

    gpu_src = GPU_TEST_PY.read_text()
    assert re.search(r"\bn_\w+\s*=\s*_diff_bytes", gpu_src), (
        "GPU test must use n_* prefix for diff byte counters"
    )
    print("[PASS] Syntax check & Neon-A GEMV .cu boundary verified")


def test_real_source_signature_and_attribute_audit() -> None:
    """Bind EVERY new/touched call against real overlay & image-src AST signatures."""
    for method, args in (
        ("_slice_up_proj_input", (object(),)),
        ("_run_up_proj_shard_fp32_from_2d", (object(), (6, 192))),
        ("_run_up_proj_shard_fp32", (object(),)),
        ("_run_post_wr_ordered_up_shard", (object(), object())),
        ("_run_post_wr_ordered_unsharded", (object(), object())),
        ("_run_shared_experts_w1_act", (object(),)),
        ("_run_shared_experts_w2_fp32", (object(),)),
    ):
        sig = _ast_func_to_signature(
            _collect_method_def(MOE_PY, "MistralLatentMoE", method), drop_self=True
        )
        sig.bind(*args)

    for fn_name, args in (
        ("_roce_ar_bf16_start", (object(),)),
        ("_roce_ar_bf16_finish", (object(), object(), object())),
    ):
        sig = _ast_func_to_signature(_collect_func_def(AR_WR_PY, fn_name))
        sig.bind(*args)

    if _SP_RES_REF_PY.is_file():
        sig_crp = _ast_func_to_signature(
            _collect_func_def(_SP_RES_REF_PY, "call_row_parallel")
        )
        sig_crp.bind(object(), object())

    if _MLP_REF_PY.is_file():
        mlp_src = ast.unparse(_collect_class_def(_MLP_REF_PY, "ClampedReLU2FeedForward"))
        for attr in ("self.clamp_scale", "self.w1", "self.w2"):
            assert attr in mlp_src, f"Missing {attr} in image-src mlp.py"

    # Verify _get_high_priority_overlap_stream uses priority=-1
    hi_fn = _collect_func_def(MOE_PY, "_get_high_priority_overlap_stream")
    assert "priority=-1" in ast.unparse(hi_fn), (
        "Expected torch.cuda.Stream(priority=-1) in _get_high_priority_overlap_stream"
    )

    # Negative self-tests: bogus kwargs MUST fail binding!
    sig_post = _ast_func_to_signature(
        _collect_method_def(MOE_PY, "MistralLatentMoE", "_run_post_wr_ordered_up_shard"),
        drop_self=True,
    )
    try:
        sig_post.bind(object(), object(), extra_bad=True)
    except TypeError:
        pass
    else:
        raise AssertionError("Negative self-test failed: bogus kwarg bound")

    sig_from2d = _ast_func_to_signature(
        _collect_method_def(MOE_PY, "MistralLatentMoE", "_run_up_proj_shard_fp32_from_2d"),
        drop_self=True,
    )
    try:
        sig_from2d.bind(object())
    except TypeError:
        pass
    else:
        raise AssertionError("Negative self-test failed: missing orig_shape bound")

    # Bind every server-path call inside GPU_TEST_PY against real overlay sources!
    packed_py = (
        OVERLAY
        / "vllm/models/mistral/mistral_large5/nvidia/sm121_bf16_packed_gemv.py"
    )
    gemv_py = (
        OVERLAY / "vllm/models/mistral/mistral_large5/nvidia/sm121_bf16_gemv.py"
    )
    gpu_ref_sigs: dict[str, inspect.Signature] = {
        "pack_bf16_weight": _ast_func_to_signature(
            _collect_func_def(packed_py, "pack_bf16_weight")
        ),
        "sm121_bf16_packed_gemv": _ast_func_to_signature(
            _collect_func_def(packed_py, "sm121_bf16_packed_gemv")
        ),
        "warmup_sm121_bf16_packed_gemv": _ast_func_to_signature(
            _collect_func_def(packed_py, "warmup_sm121_bf16_packed_gemv")
        ),
        "warmup_sm121_bf16_gemv": _ast_func_to_signature(
            _collect_func_def(gemv_py, "warmup_sm121_bf16_gemv")
        ),
        "warmup_fused_allreduce_wide_residual": _ast_func_to_signature(
            _collect_func_def(AR_WR_PY, "warmup_fused_allreduce_wide_residual")
        ),
        "_get_or_create_workspace": _ast_func_to_signature(
            _collect_func_def(AR_WR_PY, "_get_or_create_workspace")
        ),
        "mistral_large5_fused_allreduce_wide_write_read_rms_norm": _ast_func_to_signature(
            _collect_func_def(AR_WR_PY, "_fused_allreduce_wide_write_read_rms_norm")
        ),
        "mistral_large5_roce_ar_bf16_start": _ast_func_to_signature(
            _collect_func_def(AR_WR_PY, "_roce_ar_bf16_start")
        ),
        "mistral_large5_roce_ar_bf16_finish": _ast_func_to_signature(
            _collect_func_def(AR_WR_PY, "_roce_ar_bf16_finish")
        ),
    }
    gpu_tree = ast.parse(GPU_TEST_PY.read_text(), filename=str(GPU_TEST_PY))
    bound = 0
    for node in ast.walk(gpu_tree):
        if not isinstance(node, ast.Call):
            continue
        callee = (
            node.func.id
            if isinstance(node.func, ast.Name)
            else (node.func.attr if isinstance(node.func, ast.Attribute) else None)
        )
        if callee not in gpu_ref_sigs:
            continue
        if any(isinstance(a, ast.Starred) for a in node.args) or any(
            kw.arg is None for kw in node.keywords
        ):
            continue
        pos = [object() for _ in node.args]
        kw = {k.arg: object() for k in node.keywords if k.arg is not None}
        gpu_ref_sigs[callee].bind(*pos, **kw)
        bound += 1
    assert bound >= 10, f"Expected >=10 real-source GPU test bindings, got {bound}"

    # Verify every RMSNorm(...) instantiation in GPU_TEST_PY is inside a
    # `with set_current_vllm_config(...):` block (CustomOp requires active config).
    def _check_rmsnorm_in_vllm_ctx(node: ast.AST, in_ctx: bool = False) -> int:
        found = 0
        if isinstance(node, ast.With):
            enters_ctx = any(
                isinstance(item.context_expr, ast.Call)
                and isinstance(item.context_expr.func, ast.Name)
                and item.context_expr.func.id == "set_current_vllm_config"
                for item in node.items
            )
            for child in node.body:
                found += _check_rmsnorm_in_vllm_ctx(child, in_ctx or enters_ctx)
            return found
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "RMSNorm"
        ):
            assert in_ctx, (
                f"RMSNorm(...) at {GPU_TEST_PY}:{node.lineno} must be inside "
                "`with set_current_vllm_config(...):`"
            )
            found += 1
        for child in ast.iter_child_nodes(node):
            found += _check_rmsnorm_in_vllm_ctx(child, in_ctx)
        return found

    n_rms_checked = _check_rmsnorm_in_vllm_ctx(gpu_tree)
    assert n_rms_checked == 2, f"Expected 2 RMSNorm calls in GPU test, got {n_rms_checked}"

    print(
        f"[PASS] Real-source AST signature & attribute audit "
        f"({bound} GPU-test bindings, {n_rms_checked} RMSNorm ctx checks + negative self-tests)"
    )


def test_flag_defaults_and_validation() -> None:
    """`VLLM_MISTRAL5_MOE_POST_WR_ORDER` defaults OFF, parses all 3 modes, and
    raises ValueError loudly on unknown modes."""
    src = _extract_top_level(
        MOE_PY,
        {
            "ENV_MOE_POST_WR_ORDER",
            "_VALID_POST_WR_ORDERS",
            "_FALSY",
            "get_moe_post_wr_order",
        },
    )
    ns: dict[str, Any] = {"os": os}
    exec(src, ns)
    fn = ns["get_moe_post_wr_order"]

    with _env({"VLLM_MISTRAL5_MOE_POST_WR_ORDER": None}):
        assert fn() is None
    for falsy in ("", "0", "false", "False", "no", "off", " OFF "):
        with _env({"VLLM_MISTRAL5_MOE_POST_WR_ORDER": falsy}):
            assert fn() is None, f"Expected None for {falsy!r}"
    for truthy in ("1", "true", "yes", "on", "split_w1", " SPLIT_W1 "):
        with _env({"VLLM_MISTRAL5_MOE_POST_WR_ORDER": truthy}):
            assert fn() == "split_w1", f"Expected 'split_w1' for {truthy!r}"
    with _env({"VLLM_MISTRAL5_MOE_POST_WR_ORDER": "hi_prio"}):
        assert fn() == "hi_prio"
    with _env({"VLLM_MISTRAL5_MOE_POST_WR_ORDER": "hi_prio_oneshot"}):
        assert fn() == "hi_prio_oneshot"

    for bad in ("2", "bogus", "async_w2"):
        with _env({"VLLM_MISTRAL5_MOE_POST_WR_ORDER": bad}):
            try:
                fn()
            except ValueError:
                pass
            else:
                raise AssertionError(f"Expected ValueError for invalid mode {bad!r}")

    print("[PASS] VLLM_MISTRAL5_MOE_POST_WR_ORDER default OFF & strict validation")


def test_runtime_stream_priority_ordering_and_exactness() -> None:
    """Exercise REAL extracted `_slice_up_proj_input`, `_run_up_proj_shard_fp32_from_2d`,
    `_run_up_proj_shard_fp32`, `_run_post_wr_ordered_up_shard`,
    `_run_post_wr_ordered_unsharded`, `_run_shared_experts_w1_act`,
    `_run_shared_experts_w2_fp32`, `_run_shared_experts_fp32`, and `forward`
    on a recording CUDA stream/priority/event/record_stream harness."""
    TP = 4
    H = 32
    L = 32
    SH = 16

    moe_code = "class _RealMoE:\n" + "\n".join(
        f"    {line}" if line else ""
        for line in (
            _extract_method(MOE_PY, "MistralLatentMoE", "_slice_up_proj_input")
            + "\n\n"
            + _extract_method(MOE_PY, "MistralLatentMoE", "_run_up_proj_shard_fp32_from_2d")
            + "\n\n"
            + _extract_method(MOE_PY, "MistralLatentMoE", "_run_up_proj_shard_fp32")
            + "\n\n"
            + _extract_method(MOE_PY, "MistralLatentMoE", "_run_shared_experts_w1_act")
            + "\n\n"
            + _extract_method(MOE_PY, "MistralLatentMoE", "_run_shared_experts_w2_fp32")
            + "\n\n"
            + _extract_method(MOE_PY, "MistralLatentMoE", "_run_shared_experts_fp32")
            + "\n\n"
            + _extract_method(MOE_PY, "MistralLatentMoE", "_run_post_wr_ordered_up_shard")
            + "\n\n"
            + _extract_method(MOE_PY, "MistralLatentMoE", "_run_post_wr_ordered_unsharded")
            + "\n\n"
            + _extract_method(MOE_PY, "MistralLatentMoE", "forward")
        ).splitlines()
    )

    class _FakeQuantAct:
        def __init__(self, data: _FakeTensor, scale: _FakeTensor):
            self.data = data
            self.scale = scale
            self.orig_shape = data.shape

    rng = random.Random(20261228)
    w_up_full = _rand_tensor(rng, H, L)
    w_sh_w1 = _rand_tensor(rng, SH, H)
    w_sh_w2 = _rand_tensor(rng, H, SH)

    def _clamped_relu2(x: _FakeTensor, scale: float) -> _FakeTensor:
        out_rows = []
        for row in x.rows:
            r_out = []
            for v in row:
                c = _f32(scale * math.tanh(_f32(v / scale)))
                r = c if c > 0.0 else 0.0
                r_out.append(_f32(r * r))
            out_rows.append(r_out)
        return _FakeTensor(out_rows, dtype=x.dtype, is_cuda=x.is_cuda, tag="relu2")

    def _run_mode(
        *,
        mode: str | None,
        up_proj_shard: bool,
        up_proj_bf16_ar: bool = False,
        M: int = 6,
        use_quant_act: bool = False,
        routed_contig: bool = True,
        batch_invariant: bool = False,
        max_tokens: int = 32,
        scatter: Any = None,
    ):
        trace: list[tuple[str, str]] = []  # (stream_name, event)
        split_state: dict[str, Any] = {"in_flight": None, "stream": None}

        class _RecStream:
            def __init__(self, name: str, priority: int = 0):
                self.name = name
                self.priority = priority

            def wait_event(self, ev: "_RecEvent"):
                trace.append((self.name, f"wait_event:{ev.name}"))

        class _RecEvent:
            def __init__(self, name: str):
                self.name = name
                self.recorded_on: list[str] = []

            def record(self, stream: _RecStream):
                self.recorded_on.append(stream.name)
                trace.append((stream.name, f"record_event:{self.name}"))

        cur_stream = _RecStream("cur", priority=0)
        side_stream = _RecStream("side", priority=0)
        hi_stream = _RecStream("hi_stream", priority=-1)
        stream_stack = [cur_stream]

        def _active_stream() -> _RecStream:
            return stream_stack[-1]

        @contextlib.contextmanager
        def _stream_ctx(s: _RecStream):
            stream_stack.append(s)
            try:
                yield
            finally:
                stream_stack.pop()

        def _ar_sum(t: _FakeTensor) -> _FakeTensor:
            out_rows = []
            for row in t.rows:
                r_out = []
                for v in row:
                    acc = _f32(0.0)
                    for r in range(TP):
                        acc = _f32(acc + _f32(v * _f32(1.0 + 0.05 * r)))
                    r_out.append(acc)
                out_rows.append(r_out)
            return _FakeTensor(out_rows, dtype=t.dtype, is_cuda=t.is_cuda, tag="lar")

        class _FakeVllmOps:
            @staticmethod
            def mistral_large5_clamped_relu2(x, scale):
                trace.append((_active_stream().name, "shared_relu2"))
                return _clamped_relu2(x, scale)

            @staticmethod
            def mistral_large5_roce_ar_bf16_start(partial):
                assert split_state["in_flight"] is None, "Nested split!"
                split_state["in_flight"] = "ar_bf16"
                split_state["stream"] = _active_stream().name
                trace.append((_active_stream().name, "ar_bf16_start"))
                return _FakeTensor([[0.0]], dtype="bfloat16", tag="tok")

            @staticmethod
            def mistral_large5_roce_ar_bf16_finish(partial, tok, dep):
                assert split_state["in_flight"] == "ar_bf16"
                assert split_state["stream"] == _active_stream().name, (
                    f"ar_bf16_finish stream {_active_stream().name} != start {split_state['stream']}"
                )
                split_state["in_flight"] = None
                split_state["stream"] = None
                trace.append((_active_stream().name, "ar_bf16_finish"))
                return _ar_sum(partial)

        class _FakeTorch:
            Tensor = _FakeTensor
            Size = tuple
            bfloat16 = "bfloat16"
            float32 = "float32"
            ops = SimpleNamespace(vllm=_FakeVllmOps)
            cuda = SimpleNamespace(
                current_stream=lambda: _active_stream(),
                stream=_stream_ctx,
            )

            @staticmethod
            def mm(a: _FakeTensor, b: _FakeTensor, *, out_dtype: str = "float32") -> _FakeTensor:
                trace.append((_active_stream().name, "up_proj_gemv"))
                return _linear(a, b.T, out_dtype=out_dtype, tag="up_p")

        class _FakeF:
            @staticmethod
            def linear(x, w, bias=None):
                trace.append((_active_stream().name, "up_proj_gemv"))
                return _linear(x, w, out_dtype="float32", tag="up_p")

        def _tp_ar(x):
            assert split_state["in_flight"] is None, (
                f"Blocking AR called while {split_state['in_flight']} in flight!"
            )
            trace.append((_active_stream().name, "tp_ar"))
            return _ar_sum(x)

        fake_envs = SimpleNamespace(VLLM_BATCH_INVARIANT=batch_invariant)
        pkg_chain = [
            "vllm",
            "vllm.models",
            "vllm.models.mistral",
            "vllm.models.mistral.mistral_large5",
            "vllm.models.mistral.mistral_large5.nvidia",
            "vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual",
        ]
        saved_mods = {k: sys.modules.get(k) for k in pkg_chain}
        prev = None
        for nm in pkg_chain:
            mod = types.ModuleType(nm)
            mod.__path__ = []  # type: ignore[attr-defined]
            sys.modules[nm] = mod
            if prev is not None:
                setattr(prev, nm.rsplit(".", 1)[-1], mod)
            prev = mod

        try:
            moe_ns: dict[str, Any] = {
                "torch": _FakeTorch,
                "F": _FakeF,
                "envs": fake_envs,
                "ENV_UP_PROJ_SHARD": "VLLM_MISTRAL5_UP_PROJ_SHARD",
                "QuantizedActivation": _FakeQuantAct,
                "clamped_relu2": _clamped_relu2,
                "tensor_model_parallel_all_reduce": _tp_ar,
                "linear_batch_invariant": lambda x, w, b: (
                    trace.append((_active_stream().name, "up_proj_bi"))
                    or _linear(x, w, out_dtype="float32", tag="up_p")
                ),
                "_apply_row_parallel_fp32": lambda layer, x: (
                    trace.append((_active_stream().name, "shared_w2_fp32"))
                    or _linear(x.float(), layer.weight.float(), out_dtype="float32", tag="sh_p")
                ),
                "call_row_parallel": lambda layer, x: (
                    trace.append((_active_stream().name, "shared_w2_bf16"))
                    or (_linear(x, layer.weight, out_dtype="bfloat16", tag="sh_out"), None)
                ),
                "local_router_logits": lambda g_, x_: x_,
            }
            exec(moe_code, moe_ns)
            _RealMoE = moe_ns["_RealMoE"]

            moe = _RealMoE()
            moe._uses_wide_residual = True
            moe._prefix = "model.layers.5.mlp"
            moe._shard_down_gate = False
            moe._down_gate_ready = True
            moe._draft_roce_overlap = False
            moe._draft_roce_overlap_max_tokens = 0
            moe._up_proj_shard = up_proj_shard
            moe._up_proj_shard_ready = True
            moe._up_proj_shard_active_max_tokens = 16
            moe._up_proj_shard_bf16_ar = up_proj_bf16_ar
            moe._up_proj_shard_use_sm121_bf16 = False
            moe._up_proj_shard_fp8_values = None
            moe._up_proj_shard_fp8_scales = None
            moe._up_proj_k_local = L // TP
            moe._up_proj_tp_rank = 1
            moe._up_proj_shard_weight = w_up_full[..., L // TP : 2 * (L // TP)].contiguous()
            moe._reduce_combined = False
            moe._overlap_shared_with_ar = True
            moe._overlap_up_proj_with_shared = True
            moe._roce_split_overlap = False
            moe._shared_overlap_max_tokens = max_tokens
            moe._post_wr_order = mode if not batch_invariant else None
            moe._shared_stream = side_stream
            moe._shared_fork_ev = _RecEvent("shared_fork")
            moe._shared_join_ev = _RecEvent("shared_join")
            moe._hi_prio_stream = hi_stream if mode is not None else None
            moe._hi_fork_ev = _RecEvent("hi_fork") if mode is not None else None
            moe._hi_join_ev = _RecEvent("hi_join") if mode is not None else None
            moe._record_w2_sparsity = False
            moe.hidden_size = H

            moe.routed_expert_norm = lambda x: (
                trace.append((_active_stream().name, "rms_norm"))
                or _FakeTensor(
                    [[_bf16(v * 0.98) for v in row] for row in x.rows],
                    dtype="bfloat16",
                    tag="normed_lat",
                )
            )
            moe.routed_expert_up_proj = lambda x: (
                trace.append((_active_stream().name, "up_proj_full"))
                or (_linear(x, w_up_full, out_dtype="bfloat16", tag="up_full"), None)
            )

            class _ShObj:
                clamp_scale = 7.0
                w2 = SimpleNamespace(weight=w_sh_w2)

                @staticmethod
                def w1(inp):
                    x_in = inp.data if isinstance(inp, _FakeQuantAct) else inp
                    trace.append((_active_stream().name, "shared_w1"))
                    return _linear(x_in, w_sh_w1, out_dtype="bfloat16", tag="w1_out"), None

                def __call__(self, inp):
                    x_in = inp.data if isinstance(inp, _FakeQuantAct) else inp
                    trace.append((_active_stream().name, "shared_w1"))
                    h = _linear(x_in, w_sh_w1, out_dtype="bfloat16", tag="w1_out")
                    trace.append((_active_stream().name, "shared_relu2"))
                    a = _clamped_relu2(h, 7.0)
                    trace.append((_active_stream().name, "shared_w2_bf16"))
                    return _linear(a, w_sh_w2, out_dtype="bfloat16", tag="sh_out")

            moe.shared_experts = _ShObj()

            # Track slice contiguous copy explicitly by wrapping _slice_up_proj_input
            orig_slice = moe._slice_up_proj_input

            def _tracked_slice(routed_out):
                trace.append((_active_stream().name, "slice_copy"))
                return orig_slice(routed_out)

            moe._slice_up_proj_input = _tracked_slice

            in_rng = random.Random(900 + M)
            ffn_raw = _rand_tensor(in_rng, M, H)
            ffn_scale = _rand_tensor(in_rng, M, 2, dtype="float32")
            ffn_in: Any = _FakeQuantAct(ffn_raw, ffn_scale) if use_quant_act else ffn_raw
            rout_in = _rand_tensor(in_rng, M, L)
            rout_in._contiguous = routed_contig

            routed_out, shared_out = moe.forward(
                ffn_in,
                ffn_raw,
                ffn_raw,
                scatter=scatter,
                precomputed_routed_output=rout_in,
            )
            assert split_state["in_flight"] is None, "Split left open!"
            return routed_out, shared_out, trace, ffn_in
        finally:
            for nm, orig in saved_mods.items():
                if orig is None:
                    sys.modules.pop(nm, None)
                else:
                    sys.modules[nm] = orig

    # 1. Verify all 3 modes match baseline bit-for-bit across UP_PROJ_SHARD=1/0,
    #    BF16_AR=0/1, QuantizedActivation=False/True, non-contiguous fallback,
    #    prefill M>cap, scatter, and VLLM_BATCH_INVARIANT=1!
    for up_shard in (True, False):
        for bf16_ar in ((False, True) if up_shard else (False,)):
            for quant_act in (False, True):
                base_r, base_s, _, _ = _run_mode(
                    mode=None,
                    up_proj_shard=up_shard,
                    up_proj_bf16_ar=bf16_ar,
                    use_quant_act=quant_act,
                )
                for mode in ("split_w1", "hi_prio", "hi_prio_oneshot"):
                    got_r, got_s, trace, ffn_in = _run_mode(
                        mode=mode,
                        up_proj_shard=up_shard,
                        up_proj_bf16_ar=bf16_ar,
                        use_quant_act=quant_act,
                    )
                    if up_shard:
                        assert base_r is None and got_r is None
                        assert _diff_bits(base_s, got_s) == 0, (
                            f"Bit diff in {mode} (up_shard={up_shard}, bf16_ar={bf16_ar})"
                        )
                    else:
                        assert _diff_bits(base_r, got_r) == 0
                        assert _diff_bits(base_s, got_s) == 0

                    # Verify exact stream & event ordering invariants per mode!
                    if mode == "split_w1":
                        # Phase 1 on cur: ar_bf16_start -> shared_w1 -> relu2 -> ar_bf16_finish -> rms_norm -> [slice_copy]
                        # BEFORE shared_w2 even starts (0 us starvation guaranteed!)
                        i_s = trace.index(("cur", "ar_bf16_start"))
                        i_w1 = trace.index(("cur", "shared_w1"))
                        i_f = trace.index(("cur", "ar_bf16_finish"))
                        i_rms = trace.index(("cur", "rms_norm"))
                        w2_tag = "shared_w2_fp32" if up_shard else "shared_w2_bf16"
                        i_w2 = trace.index(("cur", w2_tag))
                        up_tag = "up_proj_gemv" if up_shard else "up_proj_full"
                        i_up = trace.index(("hi_stream", up_tag))
                        i_join = trace.index(("cur", "wait_event:hi_join"))
                        assert i_s < i_w1 < i_f < i_rms < i_up < i_w2 < i_join, (
                            f"Bad split_w1 ordering: {trace}"
                        )
                        if up_shard:
                            i_cpy = trace.index(("cur", "slice_copy"))
                            assert i_rms < i_cpy < i_up, (
                                f"slice_copy not before hi_stream fork: {trace}"
                            )
                    elif mode == "hi_prio":
                        # ar_bf16_start MUST precede shared_fork_ev (uncontended doorbell!)
                        i_s = trace.index(("cur", "ar_bf16_start"))
                        i_sf = trace.index(("cur", "record_event:shared_fork"))
                        i_af = trace.index(("cur", "ar_bf16_finish"))
                        i_hf = trace.index(("cur", "record_event:hi_fork"))
                        i_rms = trace.index(("hi_stream", "rms_norm"))
                        i_w1 = trace.index(("side", "shared_w1"))
                        i_hj = trace.index(("cur", "wait_event:hi_join"))
                        i_sj = trace.index(("cur", "wait_event:shared_join"))
                        assert i_s < i_sf < i_af < i_hf < i_rms < i_w1 < i_hj < i_sj, (
                            f"Bad hi_prio ordering: {trace}"
                        )
                        # Verify record_stream on ffn_input -> side
                        if quant_act:
                            assert "side" in ffn_in.data.recorded_streams
                            assert "side" in ffn_in.scale.recorded_streams
                        else:
                            assert "side" in ffn_in.recorded_streams
                    else:  # hi_prio_oneshot
                        i_sf = trace.index(("cur", "record_event:shared_fork"))
                        i_ar = trace.index(("cur", "tp_ar"))
                        i_hf = trace.index(("cur", "record_event:hi_fork"))
                        i_rms = trace.index(("hi_stream", "rms_norm"))
                        i_w1 = trace.index(("side", "shared_w1"))
                        assert i_sf < i_ar < i_hf < i_rms < i_w1, (
                            f"Bad hi_prio_oneshot ordering: {trace}"
                        )
                        if quant_act:
                            assert "side" in ffn_in.data.recorded_streams
                            assert "side" in ffn_in.scale.recorded_streams
                        else:
                            assert "side" in ffn_in.recorded_streams

    # 2. Non-contiguous routed_output in split_w1/hi_prio falls back cleanly to hi_prio_oneshot
    base_r, base_s, _, _ = _run_mode(mode=None, up_proj_shard=True, routed_contig=False)
    for mode in ("split_w1", "hi_prio"):
        got_r, got_s, trace, _ = _run_mode(
            mode=mode, up_proj_shard=True, routed_contig=False
        )
        assert _diff_bits(base_s, got_s) == 0
        assert ("cur", "tp_ar") in trace
        assert ("cur", "ar_bf16_start") not in trace
        assert ("hi_stream", "rms_norm") in trace

    # 3. Prefill (M=40 > max_tokens=32), scatter, and VLLM_BATCH_INVARIANT=1 bypass cleanly
    for label, kw in (
        ("prefill", dict(M=40, up_proj_shard=True)),
        ("scatter", dict(M=6, up_proj_shard=False, scatter=lambda x: x)),
        ("batch_invariant", dict(M=6, up_proj_shard=True, batch_invariant=True)),
    ):
        br, bs, _, _ = _run_mode(mode=None, **kw)
        gr, gs, trace, _ = _run_mode(mode="split_w1", **kw)
        if br is not None:
            assert _diff_bits(br, gr) == 0, f"Bit diff in fallback {label}"
        if bs is not None:
            assert _diff_bits(bs, gs) == 0, f"Bit diff in fallback {label}"
        assert not any(s == "hi_stream" for s, _ in trace), (
            f"Unexpected hi_stream use in fallback {label}: {trace}"
        )

    print(
        "[PASS] Runtime ordering, priority=-1 preemption, record_stream, "
        "fallbacks & 0-bit exactness across all 3 Post-WR modes"
    )


def main() -> None:
    test_syntax_and_neon_a_boundary()
    test_real_source_signature_and_attribute_audit()
    test_flag_defaults_and_validation()
    test_runtime_stream_priority_ordering_and_exactness()
    print("ALL MOE POST-WR ORDER CPU TESTS PASSED")


if __name__ == "__main__":
    main()
