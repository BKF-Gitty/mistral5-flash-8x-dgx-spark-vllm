"""Pure-Python CPU unit tests for Astra's rank-3 A1 decode schedule
(`VLLM_MISTRAL5_DECODE_A1_SCHEDULE=1`).

Exercises:
  1. Syntax & AST structure of all modified overlay and test files.
  2. Real-source AST signature-binding (`inspect.Signature.bind`) and attribute
     existence checks against the container image's `ref-fused-moe` / `image-src`
     and `overlay` files for EVERY call and attribute in `_A1ScheduleOverlap`,
     `MistralLarge5DecoderLayer`'s A1 hooks, `MistralGDPAttention`,
     `HummingIndexedExperts`, AND the GPU test harness — plus explicit negative
     self-tests confirming `in_dtype=` on `_allocate_buffers` and
     `moe_cfg.routed_scale_mode` would fail loudly before touching the cluster.
  3. Default-OFF behavior of `VLLM_MISTRAL5_DECODE_A1_SCHEDULE` and sub-flags
     `VLLM_MISTRAL5_DECODE_A1_GDP_OVERLAP` / `VLLM_MISTRAL5_DECODE_A1_W2_OVERLAP`.
  4. Runtime simulation of the REAL `_A1ScheduleOverlap` methods extracted from
     `model.py` and `HummingIndexedExperts.record_w2_state_streams` from
     `fused_humming_moe.py` against a recording CUDA stream/event/tensor harness
     whose `_allocate_buffers` enforces the exact 11-arg signature of
     `FusedMoEKernelModularImpl._allocate_buffers`.
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ROOT / "overlay"
MODEL_PY = OVERLAY / "vllm/models/mistral/mistral_large5/nvidia/model.py"
GDP_PY = OVERLAY / "vllm/models/mistral/mistral_large5/nvidia/gdp.py"
MOE_PY = OVERLAY / "vllm/models/mistral/mistral_large5/nvidia/moe.py"
WR_PY = OVERLAY / "vllm/models/mistral/mistral_large5/nvidia/wide_residual.py"
AR_WR_PY = OVERLAY / "vllm/models/mistral/mistral_large5/nvidia/all_reduce_wide_residual.py"
HUMMING_PY = (
    OVERLAY / "vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py"
)
GPU_TEST_PY = ROOT / "tests/test_tp8_decode_split_ag_mixer_overlap.py"

# Container image reference sources extracted from nemochonk-vllm:ead53fb
_REF_BASE = Path("/tmp/mistral5-image-src")
_REF_MODULAR_CANDIDATES = (
    _REF_BASE
    / "ref-fused-moe/vllm/model_executor/layers/fused_moe/modular_kernel.py",
    _REF_BASE
    / "image-src/vllm/model_executor/layers/fused_moe/modular_kernel.py",
)
_IMAGE_FUSED_MOE = _REF_BASE / "image-src/vllm/model_executor/layers/fused_moe"


def _find_modular_kernel_py() -> Path | None:
    for p in _REF_MODULAR_CANDIDATES:
        if p.is_file():
            return p
    return None


def _extract_top_level(path: Path, names: set[str]) -> str:
    tree = ast.parse(path.read_text())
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
    tree = ast.parse(path.read_text())
    cls_node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name
    )
    fn_node = next(
        n for n in cls_node.body if getattr(n, "name", "") == method_name
    )
    return ast.unparse(fn_node)


def _ast_func_to_signature(
    fn: ast.FunctionDef, *, drop_self: bool = False
) -> inspect.Signature:
    """Convert an AST `FunctionDef` into an exact `inspect.Signature`."""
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
        default = (
            object() if idx >= first_default else inspect.Parameter.empty
        )
        params.append(inspect.Parameter(arg.arg, kind, default=default))

    if args.vararg is not None:
        params.append(
            inspect.Parameter(args.vararg.arg, inspect.Parameter.VAR_POSITIONAL)
        )

    assert len(args.kwonlyargs) == len(args.kw_defaults)
    for arg, kw_def in zip(args.kwonlyargs, args.kw_defaults):
        default = object() if kw_def is not None else inspect.Parameter.empty
        params.append(
            inspect.Parameter(
                arg.arg, inspect.Parameter.KEYWORD_ONLY, default=default
            )
        )

    if args.kwarg is not None:
        params.append(
            inspect.Parameter(args.kwarg.arg, inspect.Parameter.VAR_KEYWORD)
        )

    return inspect.Signature(params)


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


def _collect_method_sig(
    sources: list[tuple[Path, str]], method_name: str
) -> inspect.Signature:
    """Resolve `method_name` along an explicit `(path, class_name)` MRO."""
    for path, cls_name in sources:
        cls_node = _collect_class_def(path, cls_name)
        for node in cls_node.body:
            if isinstance(node, ast.FunctionDef) and node.name == method_name:
                is_static = any(
                    isinstance(d, ast.Name) and d.id == "staticmethod"
                    for d in node.decorator_list
                )
                return _ast_func_to_signature(node, drop_self=not is_static)
    raise AssertionError(f"Method {method_name!r} not found in MRO {sources}")


def _collect_class_attrs(sources: list[tuple[Path, str]]) -> set[str]:
    """Collect all class fields, `@property`/methods, `self.<attr>` assignments,
    `register_buffer("<name>", ...)`, and `object.__setattr__(self, "<name>", ...)`
    across an explicit `(path, class_name)` MRO."""
    attrs: set[str] = set()
    for path, cls_name in sources:
        cls_node = _collect_class_def(path, cls_name)
        for stmt in cls_node.body:
            if isinstance(stmt, ast.FunctionDef):
                attrs.add(stmt.name)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(
                stmt.target, ast.Name
            ):
                attrs.add(stmt.target.id)
            elif isinstance(stmt, ast.Assign):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        attrs.add(tgt.id)
        for node in ast.walk(cls_node):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "self"
                and isinstance(node.ctx, ast.Store)
            ):
                attrs.add(node.attr)
            elif isinstance(node, ast.Call):
                if (
                    isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "self"
                    and node.func.attr in ("register_buffer", "register_parameter")
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    attrs.add(node.args[0].value)
                elif (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "__setattr__"
                    and len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant)
                    and isinstance(node.args[1].value, str)
                ):
                    attrs.add(node.args[1].value)
    return attrs


def _bind_ast_call(
    call: ast.Call, sig: inspect.Signature, label: str
) -> None:
    """Bind an AST `Call` node against `sig`, failing loudly on any bad arg/kwarg."""
    pos_args: list[Any] = []
    kw_args: dict[str, Any] = {}
    has_star = False
    has_dstar = False
    for a in call.args:
        if isinstance(a, ast.Starred):
            has_star = True
        else:
            pos_args.append(object())
    for kw in call.keywords:
        if kw.arg is None:
            has_dstar = True
        else:
            kw_args[kw.arg] = object()
    if has_star or has_dstar:
        # Still validate every explicit keyword name against signature params!
        accepts_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in sig.parameters.values()
        )
        if not accepts_varkw:
            valid_kw = {
                name
                for name, p in sig.parameters.items()
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                )
            }
            for k in kw_args:
                if k not in valid_kw:
                    raise AssertionError(
                        f"{label}: unexpected keyword argument {k!r} for {sig}"
                    )
        return
    try:
        sig.bind(*pos_args, **kw_args)
    except TypeError as exc:
        raise AssertionError(
            f"{label}: call `{ast.unparse(call)}` does not match signature "
            f"`{sig}`: {exc}"
        ) from exc


def _callee_dotted(expr: ast.expr) -> str | None:
    parts: list[str] = []
    cur = expr
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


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


def test_syntax_and_ast() -> None:
    for path in (MODEL_PY, GDP_PY, HUMMING_PY, GPU_TEST_PY):
        tree = ast.parse(path.read_text(), filename=str(path))
        assert tree is not None
    # Verify MistralGDPAttention defines forward_after_wqkv_gate and forward
    gdp_cls = _collect_class_def(GDP_PY, "MistralGDPAttention")
    gdp_methods = {
        n.name for n in gdp_cls.body if isinstance(n, ast.FunctionDef)
    }
    assert "forward_after_wqkv_gate" in gdp_methods
    assert "forward" in gdp_methods

    # Verify HummingIndexedExperts defines split w1/w2 hooks
    hum_cls = _collect_class_def(HUMMING_PY, "HummingIndexedExperts")
    hum_methods = {
        n.name for n in hum_cls.body if isinstance(n, ast.FunctionDef)
    }
    for req in (
        "_check_sm121_fast_paths",
        "needs_moe_align",
        "run_w1_stage",
        "record_w2_state_streams",
        "run_w2_stage",
        "apply",
    ):
        assert req in hum_methods, f"Missing {req} on HummingIndexedExperts"
    print("[PASS] Syntax & AST structure verified across all modified files")


def test_ast_signatures_and_attributes_against_real_sources() -> None:
    """Parse the real container source (`ref-fused-moe/.../modular_kernel.py`
    and `image-src/...`) + overlay files and bind EVERY call and attribute
    accessed in `_A1ScheduleOverlap`, the decoder-layer A1 branches, and the
    GPU test harness against the real definitions."""
    modular_py = _find_modular_kernel_py()
    assert modular_py is not None, (
        f"Real container modular_kernel.py not found in {_REF_MODULAR_CANDIDATES}"
    )
    config_py = _IMAGE_FUSED_MOE / "config.py"
    runner_py = _IMAGE_FUSED_MOE / "runner/moe_runner.py"
    routed_py = _IMAGE_FUSED_MOE / "routed_experts.py"
    method_base_py = _IMAGE_FUSED_MOE / "fused_moe_method_base.py"
    router_py = _IMAGE_FUSED_MOE / "router/fused_moe_router.py"
    base_router_py = _IMAGE_FUSED_MOE / "router/base_router.py"
    custom_router_py = _IMAGE_FUSED_MOE / "router/custom_routing_router.py"
    no_dp_ep_py = _IMAGE_FUSED_MOE / "prepare_finalize/no_dp_ep.py"
    for p in (
        config_py,
        runner_py,
        routed_py,
        method_base_py,
        router_py,
        base_router_py,
        custom_router_py,
        no_dp_ep_py,
    ):
        assert p.is_file(), f"Missing real reference source {p}"

    # MRO definitions from real container + overlay sources
    mro_moe_cfg = [(config_py, "FusedMoEConfig")]
    mro_runner = [(runner_py, "MoERunner")]
    mro_routed = [(routed_py, "RoutedExperts")]
    mro_qmethod = [(method_base_py, "FusedMoEMethodBase")]
    mro_kernel = [(modular_py, "FusedMoEKernel")]
    mro_kernel_impl = [(modular_py, "FusedMoEKernelModularImpl")]
    mro_prep_fin = [
        (no_dp_ep_py, "MoEPrepareAndFinalizeNoDPEPModular"),
        (modular_py, "FusedMoEPrepareAndFinalizeModular"),
        (modular_py, "FusedMoEPrepareAndFinalize"),
    ]
    mro_router = [
        (custom_router_py, "CustomRoutingRouter"),
        (base_router_py, "BaseRouter"),
        (router_py, "FusedMoERouter"),
    ]
    mro_humming = [
        (HUMMING_PY, "HummingIndexedExperts"),
        (HUMMING_PY, "HummingExpertsBase"),
        (modular_py, "FusedMoEExpertsModular"),
        (modular_py, "FusedMoEExperts"),
    ]
    mro_gdp = [(GDP_PY, "MistralGDPAttention")]
    mro_a1 = [(MODEL_PY, "_A1ScheduleOverlap")]

    # Real target signatures
    sigs: dict[str, inspect.Signature] = {
        "moe_kernel.impl._allocate_buffers": _collect_method_sig(
            mro_kernel_impl, "_allocate_buffers"
        ),
        "moe_kernel.prepare_finalize.supports_async": _collect_method_sig(
            mro_prep_fin, "supports_async"
        ),
        "moe_kernel.fused_experts.finalize_weight_and_reduce_impl": _collect_method_sig(
            mro_humming, "finalize_weight_and_reduce_impl"
        ),
        "runner.router.select_experts": _collect_method_sig(
            mro_router, "select_experts"
        ),
        "humming.needs_moe_align": _collect_method_sig(
            mro_humming, "needs_moe_align"
        ),
        "humming.output_hidden_dim": _collect_method_sig(
            mro_humming, "output_hidden_dim"
        ),
        "humming.prepare_humming_moe_kwargs": _collect_method_sig(
            mro_humming, "prepare_humming_moe_kwargs"
        ),
        "humming.moe_problem_size": _collect_method_sig(
            mro_humming, "moe_problem_size"
        ),
        "humming.run_w1_stage": _collect_method_sig(
            mro_humming, "run_w1_stage"
        ),
        "humming.record_w2_state_streams": _collect_method_sig(
            mro_humming, "record_w2_state_streams"
        ),
        "humming.run_w2_stage": _collect_method_sig(
            mro_humming, "run_w2_stage"
        ),
        "self.self_attn.forward_after_wqkv_gate": _collect_method_sig(
            mro_gdp, "forward_after_wqkv_gate"
        ),
        "self.mlp.experts": _collect_method_sig(mro_runner, "forward"),
        "torch.ops.vllm.mistral_large5_roce_ag_down_gate_finish": _ast_func_to_signature(
            _collect_func_def(AR_WR_PY, "_roce_ag_down_gate_finish")
        ),
        "torch.ops.vllm.mistral_large5_roce_wide_residual_finish": _ast_func_to_signature(
            _collect_func_def(AR_WR_PY, "_roce_wide_residual_finish")
        ),
        "torch.ops.vllm.mistral_large5_a1_gdp_ag_overlap": _ast_func_to_signature(
            _collect_func_def(MODEL_PY, "_mistral_large5_a1_gdp_ag_overlap")
        ),
        "torch.ops.vllm.mistral_large5_a1_moe_wr_overlap": _ast_func_to_signature(
            _collect_func_def(MODEL_PY, "_mistral_large5_a1_moe_wr_overlap")
        ),
        "_roce_wide_residual_finish_fake": _ast_func_to_signature(
            _collect_func_def(AR_WR_PY, "_roce_wide_residual_finish_fake")
        ),
        "_A1ScheduleOverlap": _collect_method_sig(mro_a1, "__init__"),
        "FusedMoEConfig": _collect_method_sig(mro_moe_cfg, "__init__")
        if any(
            isinstance(n, ast.FunctionDef) and n.name == "__init__"
            for n in _collect_class_def(config_py, "FusedMoEConfig").body
        )
        else None,  # dataclass: checked separately below
    }

    # Verify `_allocate_buffers` exact parameter names & order from ref-fused-moe
    alloc_params = list(sigs["moe_kernel.impl._allocate_buffers"].parameters)
    assert alloc_params == [
        "out_dtype",
        "device",
        "M_chunk",
        "M_full",
        "N",
        "K",
        "top_k",
        "global_num_experts",
        "local_num_experts",
        "expert_tokens_meta",
        "activation",
    ], f"Unexpected _allocate_buffers params in {modular_py}: {alloc_params}"

    # Negative self-test #1: calling _allocate_buffers with `in_dtype=` MUST fail
    try:
        sigs["moe_kernel.impl._allocate_buffers"].bind(
            in_dtype=None,
            device=None,
            M_chunk=1,
            M_full=1,
            N=896,
            K=1536,
            top_k=10,
            global_num_experts=512,
            local_num_experts=512,
            expert_tokens_meta=None,
            activation=None,
        )
    except TypeError:
        pass
    else:
        raise AssertionError("Expected in_dtype= on _allocate_buffers to fail bind()")

    # 1. Bind EVERY call inside `_A1ScheduleOverlap` and custom op wrappers
    model_tree = ast.parse(MODEL_PY.read_text(), filename=str(MODEL_PY))
    a1_cls = _collect_class_def(MODEL_PY, "_A1ScheduleOverlap")
    decoder_cls = _collect_class_def(MODEL_PY, "MistralLarge5DecoderLayer")

    bound_count: dict[str, int] = {}
    for scope_name, scope_node in (
        ("_A1ScheduleOverlap", a1_cls),
        ("MistralLarge5DecoderLayer", decoder_cls),
        ("model_module_wrappers", model_tree),
    ):
        for node in ast.walk(scope_node):
            if not isinstance(node, ast.Call):
                continue
            dotted = _callee_dotted(node.func)
            if dotted is None or dotted not in sigs or sigs[dotted] is None:
                continue
            _bind_ast_call(
                node,
                sigs[dotted],
                f"{scope_name}:{getattr(node, 'lineno', '?')} -> {dotted}",
            )
            bound_count[dotted] = bound_count.get(dotted, 0) + 1

    # Ensure every critical call site was actually found and bound!
    for must_bind in (
        "moe_kernel.impl._allocate_buffers",
        "moe_kernel.prepare_finalize.supports_async",
        "moe_kernel.fused_experts.finalize_weight_and_reduce_impl",
        "runner.router.select_experts",
        "humming.needs_moe_align",
        "humming.output_hidden_dim",
        "humming.prepare_humming_moe_kwargs",
        "humming.moe_problem_size",
        "humming.run_w1_stage",
        "humming.record_w2_state_streams",
        "humming.run_w2_stage",
        "self.self_attn.forward_after_wqkv_gate",
        "self.mlp.experts",
        "torch.ops.vllm.mistral_large5_roce_ag_down_gate_finish",
        "torch.ops.vllm.mistral_large5_roce_wide_residual_finish",
        "torch.ops.vllm.mistral_large5_a1_gdp_ag_overlap",
        "torch.ops.vllm.mistral_large5_a1_moe_wr_overlap",
        "_roce_wide_residual_finish_fake",
        "_A1ScheduleOverlap",
    ):
        assert bound_count.get(must_bind, 0) >= 1, (
            f"Expected at least one bound call to {must_bind!r}, got 0"
        )

    # 2. Verify EVERY attribute accessed on real MoE/GDP objects inside `_A1ScheduleOverlap`
    attrs_by_var: dict[str, set[str]] = {
        "moe_cfg": _collect_class_attrs(mro_moe_cfg),
        "runner": _collect_class_attrs(mro_runner),
        "routed_experts": _collect_class_attrs(mro_routed)
        | {
            # Installed dynamically by quantization weight loaders (Humming/MXFP4)
            "w13_weight",
            "w2_weight",
            "w13_weight_triton",
            "w2_weight_triton",
        },
        "quant_method": _collect_class_attrs(mro_qmethod),
        "moe_kernel": _collect_class_attrs(mro_kernel),
        "humming": _collect_class_attrs(mro_humming),
    }
    # Negative self-test #2: `routed_scale_mode` is on MoERunner, NOT FusedMoEConfig
    assert "routed_scale_mode" not in attrs_by_var["moe_cfg"], (
        "Negative self-test failed: routed_scale_mode should not be on FusedMoEConfig"
    )
    assert "routed_scale_mode" in attrs_by_var["runner"]

    checked_attrs: dict[str, set[str]] = {k: set() for k in attrs_by_var}
    for node in ast.walk(a1_cls):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            var = node.value.id
            if var in attrs_by_var:
                assert node.attr in attrs_by_var[var], (
                    f"_A1ScheduleOverlap:{node.lineno}: `{var}.{node.attr}` "
                    f"does not exist on real class (known: {sorted(attrs_by_var[var])[:15]}...)"
                )
                checked_attrs[var].add(node.attr)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Name)
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            var = node.args[0].id
            attr = node.args[1].value
            if var in attrs_by_var:
                assert attr in attrs_by_var[var], (
                    f"_A1ScheduleOverlap:{node.lineno}: `getattr({var}, {attr!r}, ...)` "
                    "does not exist on real class"
                )
                checked_attrs[var].add(attr)

    # Also verify `moe_kernel.impl.<attr>` and `self.self_attn.<attr>` in `_A1ScheduleOverlap`
    impl_attrs = _collect_class_attrs(mro_kernel_impl)
    gdp_attrs = _collect_class_attrs(mro_gdp)
    for node in ast.walk(a1_cls):
        if isinstance(node, ast.Attribute):
            dotted_val = _callee_dotted(node.value)
            if dotted_val == "moe_kernel.impl":
                assert node.attr in impl_attrs, (
                    f"_A1ScheduleOverlap:{node.lineno}: `moe_kernel.impl.{node.attr}` "
                    "not on FusedMoEKernelModularImpl"
                )
            elif dotted_val == "self.self_attn":
                assert node.attr in gdp_attrs, (
                    f"_A1ScheduleOverlap:{node.lineno}: `self.self_attn.{node.attr}` "
                    "not on MistralGDPAttention"
                )

    # 3. Verify `_mistral_large5_a1_*` real & fake signatures match identically
    for op_base in (
        "_mistral_large5_a1_gdp_ag_overlap",
        "_mistral_large5_a1_moe_wr_overlap",
    ):
        s_real = _ast_func_to_signature(_collect_func_def(MODEL_PY, op_base))
        s_fake = _ast_func_to_signature(
            _collect_func_def(MODEL_PY, f"{op_base}_fake")
        )
        assert list(s_real.parameters) == list(s_fake.parameters), (
            f"Signature mismatch between {op_base} and {op_base}_fake: "
            f"{list(s_real.parameters)} vs {list(s_fake.parameters)}"
        )

    # 4. Also bind calls made by the GPU test harness (`test_tp8_decode_split_ag_mixer_overlap.py`)
    humming_utils_py = (
        OVERLAY / "vllm/model_executor/layers/quantization/utils/humming/moe.py"
    )
    gpu_test_tree = ast.parse(GPU_TEST_PY.read_text(), filename=str(GPU_TEST_PY))
    test_sigs = {
        "torch.ops.vllm.mistral_large5_a1_gdp_ag_overlap": sigs[
            "torch.ops.vllm.mistral_large5_a1_gdp_ag_overlap"
        ],
        "torch.ops.vllm.mistral_large5_a1_moe_wr_overlap": sigs[
            "torch.ops.vllm.mistral_large5_a1_moe_wr_overlap"
        ],
        "torch.ops.vllm.mistral_large5_roce_ag_down_gate_finish": sigs[
            "torch.ops.vllm.mistral_large5_roce_ag_down_gate_finish"
        ],
        "torch.ops.vllm.mistral_large5_roce_wide_residual_finish": sigs[
            "torch.ops.vllm.mistral_large5_roce_wide_residual_finish"
        ],
        "_A1ScheduleOverlap": sigs["_A1ScheduleOverlap"],
        "MoERunner": _collect_method_sig(mro_runner, "__init__"),
        "CustomRoutingRouter": _collect_method_sig(mro_router, "__init__"),
        "mk.FusedMoEKernel": _collect_method_sig(mro_kernel, "__init__"),
        "self.moe_kernel.apply": _collect_method_sig(mro_kernel, "apply"),
        "HummingIndexedExperts": _collect_method_sig(mro_humming, "__init__"),
        "stage_moe_weights_for_humming": _ast_func_to_signature(
            _collect_func_def(humming_utils_py, "stage_moe_weights_for_humming")
        ),
        "convert_to_humming_moe_kernel_format": _ast_func_to_signature(
            _collect_func_def(humming_utils_py, "convert_to_humming_moe_kernel_format")
        ),
        "get_humming_moe_quant_config": _ast_func_to_signature(
            _collect_func_def(humming_utils_py, "get_humming_moe_quant_config")
        ),
    }
    # Also verify FusedMoEConfig(...) kwargs in GPU test against real dataclass fields
    moe_cfg_fields = _collect_class_attrs(mro_moe_cfg)
    gpu_bound: dict[str, int] = {}
    for node in ast.walk(gpu_test_tree):
        if not isinstance(node, ast.Call):
            continue
        dotted = _callee_dotted(node.func)
        if dotted == "FusedMoEConfig":
            for kw in node.keywords:
                assert kw.arg in moe_cfg_fields, (
                    f"gpu_test:{node.lineno}: unknown FusedMoEConfig field {kw.arg!r}"
                )
            gpu_bound["FusedMoEConfig"] = gpu_bound.get("FusedMoEConfig", 0) + 1
        elif dotted in test_sigs:
            _bind_ast_call(
                node,
                test_sigs[dotted],
                f"gpu_test:{getattr(node, 'lineno', '?')} -> {dotted}",
            )
            gpu_bound[dotted] = gpu_bound.get(dotted, 0) + 1
    for must_in_gpu_test in (
        "torch.ops.vllm.mistral_large5_a1_gdp_ag_overlap",
        "torch.ops.vllm.mistral_large5_a1_moe_wr_overlap",
        "_A1ScheduleOverlap",
        "MoERunner",
        "CustomRoutingRouter",
        "mk.FusedMoEKernel",
        "self.moe_kernel.apply",
        "HummingIndexedExperts",
        "FusedMoEConfig",
        "stage_moe_weights_for_humming",
        "convert_to_humming_moe_kernel_format",
        "get_humming_moe_quant_config",
    ):
        assert gpu_bound.get(must_in_gpu_test, 0) >= 1, (
            f"GPU test must exercise real server path `{must_in_gpu_test}` (found 0 calls)"
        )

    # 5. Verify `_ServerRoutedExperts` in GPU test provides every attribute read by
    #    `MoERunner.{forward, _forward_impl, _apply_quant_method}` and `_A1ScheduleOverlap`
    srv_re_cls = next(
        n
        for n in ast.walk(gpu_test_tree)
        if isinstance(n, ast.ClassDef) and n.name == "_ServerRoutedExperts"
    )
    srv_re_attrs: set[str] = set()
    for stmt in srv_re_cls.body:
        if isinstance(stmt, ast.FunctionDef):
            srv_re_attrs.add(stmt.name)
    for n in ast.walk(srv_re_cls):
        if (
            isinstance(n, ast.Attribute)
            and isinstance(n.value, ast.Name)
            and n.value.id == "self"
            and isinstance(n.ctx, ast.Store)
        ):
            srv_re_attrs.add(n.attr)
    for req_re_attr in (
        "moe_config",
        "params_dtype",
        "layer_name",
        "quant_method",
        "expert_map",
        "routing_sink",
        "apply_router_weight_on_input",
        "global_num_experts",
        "activation",
        "_ensure_moe_quant_config_init",
        "forward_modular",
    ):
        assert req_re_attr in srv_re_attrs, (
            f"_ServerRoutedExperts in GPU test missing {req_re_attr!r}"
        )

    # 6. Verify RoceWideResidual.encode_flags matches dispatch_flags_finish (SN1=1 -> 0x2,
    #    not 0x1 which is has_extra_update) and GPU test binds encode_flags cleanly.
    roce_ops_py = (
        OVERLAY / "vllm/models/mistral/mistral_large5/nvidia/_roce_wide_residual_ops.py"
    )
    encode_flags_src = _extract_method(roce_ops_py, "RoceWideResidual", "encode_flags")
    ef_ns: dict[str, Any] = {}
    exec("from __future__ import annotations\n" + encode_flags_src, ef_ns)
    ef_fn = ef_ns["encode_flags"]
    if isinstance(ef_fn, staticmethod):
        ef_fn = ef_fn.__func__
    assert (
        ef_fn(
            has_extra_update=False,
            store_normed1=True,
            quantize1=False,
            read2=False,
            store_normed2=False,
            quantize2=False,
        )
        == 0x2
    )
    ef_sig = _collect_method_sig([(roce_ops_py, "RoceWideResidual")], "encode_flags")
    ef_calls = 0
    for node in ast.walk(gpu_test_tree):
        if isinstance(node, ast.Call) and _callee_dotted(node.func) == "RoceWideResidual.encode_flags":
            _bind_ast_call(node, ef_sig, f"gpu_test:{node.lineno} -> RoceWideResidual.encode_flags")
            ef_calls += 1
    assert ef_calls >= 2, f"Expected RoceWideResidual.encode_flags in GPU test, got {ef_calls}"

    print(
        f"[PASS] Real-source AST signature binding & attribute audit passed "
        f"({sum(bound_count.values())} model calls, "
        f"{sum(len(v) for v in checked_attrs.values())} class attrs, "
        f"{sum(gpu_bound.values())} GPU-test server-path calls; ref={modular_py.parent.parent.parent.parent.parent.name})"
    )


def test_flags_default_off() -> None:
    src = _extract_top_level(
        MODEL_PY,
        {
            "ENV_DECODE_A1_SCHEDULE",
            "ENV_DECODE_A1_GDP_OVERLAP",
            "ENV_DECODE_A1_W2_OVERLAP",
            "ENV_DECODE_A1_DSA_W2_OVERLAP",
            "_MIXER_AR_OVERLAP_FALSY",
            "is_decode_a1_schedule_enabled",
            "is_decode_a1_gdp_overlap_enabled",
            "is_decode_a1_w2_overlap_enabled",
            "is_decode_a1_dsa_w2_overlap_enabled",
        },
    )
    ns: dict[str, Any] = {"os": os}
    exec("from __future__ import annotations\n" + src, ns)

    is_sched = ns["is_decode_a1_schedule_enabled"]
    is_gdp = ns["is_decode_a1_gdp_overlap_enabled"]
    is_w2 = ns["is_decode_a1_w2_overlap_enabled"]
    is_dsa_w2 = ns["is_decode_a1_dsa_w2_overlap_enabled"]

    with _env(
        {
            "VLLM_MISTRAL5_DECODE_A1_SCHEDULE": None,
            "VLLM_MISTRAL5_DECODE_A1_GDP_OVERLAP": None,
            "VLLM_MISTRAL5_DECODE_A1_W2_OVERLAP": None,
            "VLLM_MISTRAL5_DECODE_A1_DSA_W2_OVERLAP": None,
        }
    ):
        assert not is_sched()
        assert not is_gdp()
        assert not is_w2()
        assert not is_dsa_w2()

    for falsy in ("", "0", "false", "FALSE", "no", "off"):
        with _env(
            {
                "VLLM_MISTRAL5_DECODE_A1_SCHEDULE": falsy,
                "VLLM_MISTRAL5_DECODE_A1_GDP_OVERLAP": "1",
                "VLLM_MISTRAL5_DECODE_A1_W2_OVERLAP": "1",
                "VLLM_MISTRAL5_DECODE_A1_DSA_W2_OVERLAP": "1",
            }
        ):
            assert not is_sched()
            assert not is_gdp()
            assert not is_w2()
            assert not is_dsa_w2()

    with _env(
        {
            "VLLM_MISTRAL5_DECODE_A1_SCHEDULE": "1",
            "VLLM_MISTRAL5_DECODE_A1_GDP_OVERLAP": None,
            "VLLM_MISTRAL5_DECODE_A1_W2_OVERLAP": None,
            "VLLM_MISTRAL5_DECODE_A1_DSA_W2_OVERLAP": None,
        }
    ):
        assert is_sched()
        assert is_gdp()
        assert is_w2()
        # Part (b) stays OFF on DSA layers by default when A1_SCHEDULE=1.
        assert not is_dsa_w2()

    with _env(
        {
            "VLLM_MISTRAL5_DECODE_A1_SCHEDULE": "1",
            "VLLM_MISTRAL5_DECODE_A1_GDP_OVERLAP": None,
            "VLLM_MISTRAL5_DECODE_A1_W2_OVERLAP": None,
            "VLLM_MISTRAL5_DECODE_A1_DSA_W2_OVERLAP": "1",
        }
    ):
        assert is_dsa_w2()

    with _env(
        {
            "VLLM_MISTRAL5_DECODE_A1_SCHEDULE": "1",
            "VLLM_MISTRAL5_DECODE_A1_GDP_OVERLAP": "0",
            "VLLM_MISTRAL5_DECODE_A1_W2_OVERLAP": None,
            "VLLM_MISTRAL5_DECODE_A1_DSA_W2_OVERLAP": None,
        }
    ):
        assert is_sched()
        assert not is_gdp()
        assert is_w2()
        assert not is_dsa_w2()

    with _env(
        {
            "VLLM_MISTRAL5_DECODE_A1_SCHEDULE": "1",
            "VLLM_MISTRAL5_DECODE_A1_GDP_OVERLAP": None,
            "VLLM_MISTRAL5_DECODE_A1_W2_OVERLAP": "0",
            "VLLM_MISTRAL5_DECODE_A1_DSA_W2_OVERLAP": "1",
        }
    ):
        assert is_sched()
        assert is_gdp()
        assert not is_w2()
        assert not is_dsa_w2()

    # Verify MistralLarge5DecoderLayer.__init__ deterministically gates Part (b)
    # on layer type (`isinstance(self.self_attn, MistralGDPAttention)`).
    dec_init_src = _extract_method(MODEL_PY, "MistralLarge5DecoderLayer", "__init__")
    assert "is_gdp_layer = isinstance(self.self_attn, MistralGDPAttention)" in dec_init_src
    assert "is_gdp_layer or is_decode_a1_dsa_w2_overlap_enabled()" in dec_init_src

    print("[PASS] A1 schedule flag, DSA Part-(b) layer-type gate & sub-flags verified")


class _FakeTensor:
    _ptr_counter = 0x10000

    def __init__(
        self,
        name: str,
        shape: tuple[int, ...],
        dtype: str = "bf16",
        owner_stream: str = "cur",
        ptr: int | None = None,
    ) -> None:
        self.name = name
        self.shape = shape
        self.dtype = dtype
        self.device = "cuda:0"
        self.owner_stream = owner_stream
        self.recorded_streams: list[str] = []
        if ptr is None:
            _FakeTensor._ptr_counter += 0x1000
            ptr = _FakeTensor._ptr_counter
        self._ptr = ptr

    def data_ptr(self) -> int:
        return self._ptr

    def size(self, dim: int) -> int:
        return self.shape[dim]

    def record_stream(self, stream: "_FakeStream") -> None:
        self.recorded_streams.append(stream.name)
        stream.trace.append(("record_stream", self.name, stream.name))

    def new_empty(self, shape: tuple[int, ...], dtype: str | None = None) -> "_FakeTensor":
        cur_stream = _ACTIVE_STREAM["cur"]
        return _FakeTensor(
            f"empty({shape})",
            tuple(shape),
            dtype=dtype or self.dtype,
            owner_stream=cur_stream.name,
        )


class _FakeStream:
    def __init__(self, name: str, trace: list[tuple[Any, ...]]) -> None:
        self.name = name
        self.trace = trace

    def wait_event(self, ev: "_FakeEvent") -> None:
        self.trace.append(("wait_event", self.name, ev.name))


class _FakeEvent:
    _counter = 0

    def __init__(self, trace: list[tuple[Any, ...]]) -> None:
        _FakeEvent._counter += 1
        self.name = f"ev{_FakeEvent._counter}"
        self.trace = trace

    def record(self, stream: _FakeStream) -> None:
        self.trace.append(("record_event", self.name, stream.name))


_ACTIVE_STREAM: dict[str, _FakeStream] = {}


def _build_a1_harness():
    trace: list[tuple[Any, ...]] = []
    cur_stream = _FakeStream("cur", trace)
    side_stream = _FakeStream("side", trace)
    _ACTIVE_STREAM["cur"] = cur_stream

    class _FakeCuda:
        @staticmethod
        def Event() -> _FakeEvent:
            return _FakeEvent(trace)

        @staticmethod
        def current_stream(_device: Any = None) -> _FakeStream:
            return _ACTIVE_STREAM["cur"]

        @staticmethod
        @contextlib.contextmanager
        def stream(s: _FakeStream):
            prev = _ACTIVE_STREAM["cur"]
            _ACTIVE_STREAM["cur"] = s
            trace.append(("enter_stream", s.name))
            try:
                yield
            finally:
                trace.append(("exit_stream", s.name))
                _ACTIVE_STREAM["cur"] = prev

    split_state: dict[str, Any] = {
        "owner": None,
        "fail_ag_finish": False,
        "fail_wr_finish": False,
    }

    def _ag_finish(down_slice, gate_slice, tp_size, split_token, dep):
        s_name = _ACTIVE_STREAM["cur"].name
        trace.append(("ag_finish", s_name, dep.name, split_state["owner"]))
        assert s_name == "cur", f"ag_finish must run on cur, got {s_name}"
        if split_state["fail_ag_finish"]:
            raise RuntimeError("simulated ag_finish failure")
        assert split_state["owner"] == "ag_packed3", (
            f"Expected ag_packed3 split owner, got {split_state['owner']}"
        )
        split_state["owner"] = None
        m = down_slice.shape[0]
        return (
            _FakeTensor("routed_input", (m, 1536), "bf16", s_name),
            _FakeTensor("router_logits", (m, 512), "fp32", s_name),
        )

    def _wr_finish(
        streams,
        update,
        write_logit,
        retention_logit,
        max_forget,
        read_logit,
        norm_weight,
        eps,
        store_normed,
        quantize,
        split_token,
        dep,
    ):
        s_name = _ACTIVE_STREAM["cur"].name
        trace.append(("wr_finish", s_name, dep.name, split_state["owner"]))
        assert s_name == "cur", f"wr_finish must run on cur, got {s_name}"
        if split_state["fail_wr_finish"]:
            raise RuntimeError("simulated wr_finish failure")
        assert split_state["owner"] == "wide_residual", (
            f"Expected wide_residual split owner, got {split_state['owner']}"
        )
        split_state["owner"] = None
        m = streams.shape[0]
        return (
            _FakeTensor("new_streams", streams.shape, "bf16", s_name),
            _FakeTensor("out1", (m, 5632), "bf16", s_name),
            _FakeTensor("q1", (0,), "fp8", s_name),
            _FakeTensor("scales1", (0,), "uint8", s_name),
        )

    fake_torch = SimpleNamespace(
        Tensor=_FakeTensor,
        float32="fp32",
        int32="int32",
        bfloat16="bf16",
        cuda=_FakeCuda,
        ops=SimpleNamespace(
            vllm=SimpleNamespace(
                mistral_large5_roce_ag_down_gate_finish=_ag_finish,
                mistral_large5_roce_wide_residual_finish=_wr_finish,
            )
        ),
    )

    class _FakeCUDAGraphMode:
        NONE = "NONE"
        PIECEWISE = "PIECEWISE"
        FULL = "FULL"

    fwd_ctx_holder = {
        "available": True,
        "ctx": SimpleNamespace(
            attn_metadata={"layer": object()},
            cudagraph_runtime_mode=_FakeCUDAGraphMode.FULL,
        ),
    }

    class _FakeGDP:
        def __init__(self) -> None:
            self.o_proj = SimpleNamespace(reduce_results=False)

        def forward_after_wqkv_gate(
            self, qkv_gate, normed, *, direct_core: bool = False
        ):
            s_name = _ACTIVE_STREAM["cur"].name
            trace.append(("gdp_tail", s_name, direct_core, split_state["owner"]))
            return _FakeTensor("mixer_output", (qkv_gate.shape[0], 5632), "bf16", s_name)

    class _FakeHumming:
        def __init__(self) -> None:
            self.locks = _FakeTensor("humming_locks", (64,), "int32", "cur")
            self.align_needed = True
            self.w2_mode = "humming_w2"

        def needs_moe_align(self, **_kwargs) -> bool:
            trace.append(("needs_moe_align", _ACTIVE_STREAM["cur"].name, self.align_needed))
            return self.align_needed

        def output_hidden_dim(self, hidden_dim: int) -> int:
            return hidden_dim

        def moe_problem_size(self, a1, w1, w2, topk_ids):
            return 512, a1.shape[0], 896, 1536, topk_ids.shape[1]

        def prepare_humming_moe_kwargs(self, *, topk_ids, expert_map, expert_tokens_meta):
            s_name = _ACTIVE_STREAM["cur"].name
            trace.append(("prepare_align", s_name))
            s_ids = _FakeTensor("sorted_ids", (256,), "int32", s_name)
            e_ids = _FakeTensor("expert_ids", (16,), "int32", s_name)
            n_pad = _FakeTensor("num_tokens_padded", (1,), "int32", s_name)
            kw1 = {"sorted_ids": s_ids, "expert_ids": e_ids, "num_tokens_padded": n_pad}
            kw2 = {"sorted_ids": s_ids, "expert_ids": e_ids, "num_tokens_padded": n_pad}
            return kw1, kw2, None

        def run_w1_stage(
            self,
            *,
            hidden_states,
            w1,
            topk_ids,
            activation,
            expert_map,
            a1q_scale,
            workspace13,
            workspace2,
            expert_tokens_meta,
            output_dtype,
            output_hidden_dim,
            output_is_contiguous,
            precomputed_moe_kwargs=None,
        ):
            s_name = _ACTIVE_STREAM["cur"].name
            trace.append(
                (
                    "run_w1_stage",
                    s_name,
                    precomputed_moe_kwargs is not None,
                    split_state["owner"],
                )
            )
            assert s_name == "cur", f"w1 must run on cur, got {s_name}"
            if precomputed_moe_kwargs is None:
                kw1, kw2, _ = self.prepare_humming_moe_kwargs(
                    topk_ids=topk_ids, expert_map=None, expert_tokens_meta=None
                )
            else:
                kw1, kw2, _ = precomputed_moe_kwargs
            w2_in = _FakeTensor("w2_input", (topk_ids.shape[0] * 10, 896), "bf16", s_name)
            if self.w2_mode == "w2_zero_skip":
                return {
                    "mode": "w2_zero_skip",
                    "w2_input": w2_in,
                    "workspace13": workspace13,
                    "workspace2": workspace2,
                }
            return {
                "mode": "humming_w2",
                "w2_input": w2_in,
                "input_scale": None,
                "input_scale_2": None,
                "down_output": _FakeTensor("down_output", (60, 1536), "bf16", s_name),
                "hidden_dim": 1536,
                "moe_kwargs2": kw2,
                "workspace13": workspace13,
                "workspace2": workspace2,
                "valid_tokens": None,
            }

        def run_w2_stage(self, *, w2_state, output, w2, topk_weights, topk_ids, expert_map):
            s_name = _ACTIVE_STREAM["cur"].name
            trace.append(("run_w2_stage", s_name, w2_state["mode"], split_state["owner"]))

    # Attach the REAL `record_w2_state_streams` from `fused_humming_moe.py`!
    rec_src = _extract_method(HUMMING_PY, "HummingIndexedExperts", "record_w2_state_streams")
    rec_ns: dict[str, Any] = {"torch": fake_torch}
    exec("from __future__ import annotations\n" + rec_src, rec_ns)
    _FakeHumming.record_w2_state_streams = rec_ns["record_w2_state_streams"]

    class _FakeRouter:
        def select_experts(self, *, hidden_states, router_logits, topk_indices_dtype):
            s_name = _ACTIVE_STREAM["cur"].name
            trace.append(("select_experts", s_name))
            m = router_logits.shape[0]
            return (
                _FakeTensor("topk_weights", (m, 10), "fp32", s_name),
                _FakeTensor("topk_ids", (m, 10), "int32", s_name),
            )

    class _FakeKernelImpl:
        # Exact signature from `ref-fused-moe/.../modular_kernel.py:1311`
        def _allocate_buffers(
            self,
            out_dtype,
            device,
            M_chunk,
            M_full,
            N,
            K,
            top_k,
            global_num_experts,
            local_num_experts,
            expert_tokens_meta,
            activation,
        ):
            s_name = _ACTIVE_STREAM["cur"].name
            trace.append(("allocate_buffers", out_dtype, M_chunk, M_full, N, K, top_k))
            return (
                _FakeTensor("workspace13", (1024,), out_dtype, s_name),
                _FakeTensor("workspace2", (1024,), out_dtype, s_name),
                _FakeTensor("fused_out", (M_full, K), out_dtype, s_name),
                False,
            )

    humming = _FakeHumming()
    runner = SimpleNamespace(
        router=_FakeRouter(),
        moe_config=SimpleNamespace(hidden_dim=1536),
    )
    routed_experts = SimpleNamespace(
        global_num_experts=512,
        activation="clamped_relu2_no_mul",
    )
    quant_method = SimpleNamespace(topk_indices_dtype="int32")
    moe_kernel = SimpleNamespace(impl=_FakeKernelImpl())
    w1 = _FakeTensor("w1", (512, 96, 1792), "uint8", "cur")
    w2 = _FakeTensor("w2", (512, 56, 3072), "uint8", "cur")

    # Extract REAL `_A1ScheduleOverlap` class from `model.py`
    a1_src = _extract_top_level(MODEL_PY, {"_A1ScheduleOverlap"})
    ns: dict[str, Any] = {
        "torch": fake_torch,
        "MistralGDPAttention": _FakeGDP,
        "MistralSparseMQAAttention": object,
        "MistralLatentMoE": object,
        "CUDAGraphMode": _FakeCUDAGraphMode,
        "is_forward_context_available": lambda: fwd_ctx_holder["available"],
        "get_forward_context": lambda: fwd_ctx_holder["ctx"],
    }
    exec("from __future__ import annotations\n" + a1_src, ns)
    A1Cls = ns["_A1ScheduleOverlap"]

    gdp = _FakeGDP()
    mlp = SimpleNamespace(
        experts=lambda x, r: _FakeTensor("fallback_experts_out", x.shape, "bf16", "cur")
    )
    ovl = A1Cls(
        self_attn=gdp,
        mlp=mlp,
        side_stream=side_stream,
        max_tokens=32,
        top_k=10,
        key="layer.2.a1",
        enable_gdp_overlap=True,
        enable_w2_overlap=True,
    )
    ovl._humming_checked = True
    ovl._humming_ctx = (
        runner,
        routed_experts,
        quant_method,
        moe_kernel,
        humming,
        w1,
        w2,
    )
    return ovl, gdp, humming, cur_stream, side_stream, trace, split_state, fwd_ctx_holder, _FakeCUDAGraphMode


def test_a1_part_a_and_b_ordering_lifetimes_and_failstop() -> None:
    (
        ovl,
        _gdp,
        humming,
        cur_stream,
        side_stream,
        trace,
        split_state,
        fwd_ctx_holder,
        CGMode,
    ) = _build_a1_harness()

    m = 6
    qkv_gate = _FakeTensor("qkv_gate", (m, 2048), "bf16", "cur")
    normed = _FakeTensor("normed", (m, 5632), "bf16", "cur")
    down_slice = _FakeTensor("down_slice", (m, 192), "bf16", "cur")
    gate_slice = _FakeTensor("gate_slice", (m, 64), "fp32", "cur")
    ag_tok = _FakeTensor("ag_tok", (1,), "int8", "cur")

    # ---- Test 1: Full GDP+MoE Part (a) -> wr_start -> Part (b) (humming_w2) ----
    split_state["owner"] = "ag_packed3"
    mixer_out, routed_in, router_lg, tk_w, tk_i = ovl.run_gdp_ag_overlap(
        qkv_gate, normed, down_slice, gate_slice, ag_tok, 8
    )

    assert split_state["owner"] is None
    ops_a = [t[0] for t in trace]
    idx_fork_rec = ops_a.index("record_event")
    idx_fork_wait = ops_a.index("wait_event")
    idx_ag = ops_a.index("ag_finish")
    idx_topk = ops_a.index("select_experts")
    idx_align = ops_a.index("prepare_align")
    idx_tail = ops_a.index("gdp_tail")
    idx_join_rec = len(ops_a) - 1 - ops_a[::-1].index("record_event")
    idx_join_wait = len(ops_a) - 1 - ops_a[::-1].index("wait_event")

    assert idx_fork_rec < idx_fork_wait < idx_ag < idx_topk < idx_align < idx_tail
    assert idx_tail < idx_join_rec < idx_join_wait
    assert trace[idx_ag] == ("ag_finish", "cur", "qkv_gate", "ag_packed3")
    assert trace[idx_tail] == ("gdp_tail", "side", True, None)
    assert "side" in qkv_gate.recorded_streams
    assert "side" in normed.recorded_streams
    assert "cur" in mixer_out.recorded_streams
    assert mixer_out.owner_stream == "side"
    assert ovl._pending_pre_route is not None and ovl._pending_pre_route[1] is tk_i

    # Now run Part (b) with wide_residual active (also test re-wrapped tensor handle
    # sharing data_ptr/shape/dtype, simulating custom_op dispatcher boxing!).
    trace.clear()
    split_state["owner"] = "wide_residual"
    streams = _FakeTensor("streams", (m, 3 * 5632), "bf16", "cur")
    wr_tok = _FakeTensor("wr_tok", (1,), "int8", "cur")
    wl = _FakeTensor("wl", (3,), "fp32", "cur")
    rl = _FakeTensor("rl", (3,), "fp32", "cur")
    rdl = _FakeTensor("rdl", (3,), "fp32", "cur")
    nw = _FakeTensor("nw", (5632,), "bf16", "cur")
    tk_i_rewrapped = _FakeTensor("topk_ids", tk_i.shape, tk_i.dtype, "cur", ptr=tk_i.data_ptr())

    ns, o1, q1, sc1, routed_out = ovl.run_moe_wr_overlap(
        streams,
        mixer_out,
        wl,
        rl,
        0.25,
        rdl,
        nw,
        1e-6,
        True,
        False,
        wr_tok,
        routed_in,
        router_lg,
        tk_w,
        tk_i_rewrapped,
        True,
    )
    assert split_state["owner"] is None
    assert ovl._pending_pre_route is None

    ops_b = [t[0] for t in trace]
    assert "select_experts" not in ops_b
    assert "prepare_align" not in ops_b
    assert ("allocate_buffers", "bf16", m, m, 896, 1536, 10) in trace
    idx_w1 = ops_b.index("run_w1_stage")
    idx_wr = ops_b.index("wr_finish")
    idx_w2 = ops_b.index("run_w2_stage")
    idx_b_join_wait = len(ops_b) - 1 - ops_b[::-1].index("wait_event")
    assert idx_w1 < idx_wr < idx_w2 < idx_b_join_wait
    assert trace[idx_w1] == ("run_w1_stage", "cur", True, "wide_residual")
    assert trace[idx_wr] == ("wr_finish", "cur", "w2_input", "wide_residual")
    assert trace[idx_w2] == ("run_w2_stage", "side", "humming_w2", None)
    recorded_on_side = {
        t[1] for t in trace if t[0] == "record_stream" and t[2] == "side"
    }
    for req_buf in (
        "w2_input",
        "workspace13",
        "workspace2",
        "down_output",
        "sorted_ids",
        "expert_ids",
        "num_tokens_padded",
        "humming_locks",
        "topk_ids",
        "topk_weights",
    ):
        assert req_buf in recorded_on_side, f"Missing record_stream(side) on {req_buf}"
    assert "cur" in routed_out.recorded_streams
    assert routed_out.owner_stream == "side"
    assert _ACTIVE_STREAM["cur"] is cur_stream

    # ---- Test 2: DSA+MoE Part (b) alone (pre_topk_ids=None, w2_zero_skip) ----
    trace.clear()
    humming.w2_mode = "w2_zero_skip"
    split_state["owner"] = "wide_residual"
    _, _, _, _, routed_out2 = ovl.run_moe_wr_overlap(
        streams,
        mixer_out,
        wl,
        rl,
        0.25,
        rdl,
        nw,
        1e-6,
        True,
        False,
        wr_tok,
        routed_in,
        router_lg,
        None,
        None,
        True,
    )
    assert split_state["owner"] is None
    ops_dsa = [t[0] for t in trace]
    assert ops_dsa.index("select_experts") < ops_dsa.index("run_w1_stage")
    assert ops_dsa.index("run_w1_stage") < ops_dsa.index("wr_finish") < ops_dsa.index("run_w2_stage")
    assert ("run_w2_stage", "side", "w2_zero_skip", None) in trace
    assert "cur" in routed_out2.recorded_streams

    # ---- Test 3: Sub-flag ablation (Part (a) ON, Part (b) overlap_w2=False) ----
    trace.clear()
    split_state["owner"] = "ag_packed3"
    m_ab, ri_ab, rl_ab, tw_ab, ti_ab = ovl.run_gdp_ag_overlap(
        qkv_gate, normed, down_slice, gate_slice, ag_tok, 8
    )
    trace.clear()
    split_state["owner"] = "wide_residual"
    ovl.run_moe_wr_overlap(
        streams,
        m_ab,
        wl,
        rl,
        0.25,
        rdl,
        nw,
        1e-6,
        True,
        False,
        wr_tok,
        ri_ab,
        rl_ab,
        tw_ab,
        ti_ab,
        False,
    )
    ops_ab = [t[0] for t in trace]
    assert "select_experts" not in ops_ab
    assert "enter_stream" not in ops_ab
    assert ops_ab.index("run_w1_stage") < ops_ab.index("run_w2_stage") < ops_ab.index("wr_finish")

    # ---- Test 4: Skip align when needs_moe_align() is False ----
    trace.clear()
    humming.align_needed = False
    split_state["owner"] = "ag_packed3"
    ovl.run_gdp_ag_overlap(qkv_gate, normed, down_slice, gate_slice, ag_tok, 8)
    assert "prepare_align" not in [t[0] for t in trace]
    assert ovl._pending_pre_route is not None and ovl._pending_pre_route[2] is None
    humming.align_needed = True

    # ---- Test 5: PIECEWISE and warmup (attn_metadata=None) fall back serially ----
    for mode_case, meta_case in ((CGMode.PIECEWISE, {"l": 1}), (CGMode.NONE, None)):
        trace.clear()
        fwd_ctx_holder["ctx"] = SimpleNamespace(
            attn_metadata=meta_case, cudagraph_runtime_mode=mode_case
        )
        split_state["owner"] = "ag_packed3"
        ovl.run_gdp_ag_overlap(qkv_gate, normed, down_slice, gate_slice, ag_tok, 8)
        ops_fb = [t[0] for t in trace]
        assert "enter_stream" not in ops_fb
        assert ("gdp_tail", "cur", False, "ag_packed3") in trace
        assert ops_fb.index("gdp_tail") < ops_fb.index("ag_finish")
        assert ovl._pending_pre_route is None
    fwd_ctx_holder["ctx"] = SimpleNamespace(
        attn_metadata={"layer": object()}, cudagraph_runtime_mode=CGMode.FULL
    )

    # ---- Test 6: Fail-stop on RoCE finish error (side never runs, lock held) ----
    trace.clear()
    split_state["owner"] = "ag_packed3"
    split_state["fail_ag_finish"] = True
    raised = False
    try:
        ovl.run_gdp_ag_overlap(qkv_gate, normed, down_slice, gate_slice, ag_tok, 8)
    except RuntimeError as exc:
        raised = "simulated ag_finish failure" in str(exc)
    assert raised
    assert split_state["owner"] == "ag_packed3"
    assert "gdp_tail" not in [t[0] for t in trace]
    split_state["fail_ag_finish"] = False

    trace.clear()
    split_state["owner"] = "wide_residual"
    split_state["fail_wr_finish"] = True
    raised = False
    try:
        ovl.run_moe_wr_overlap(
            streams,
            mixer_out,
            wl,
            rl,
            0.25,
            rdl,
            nw,
            1e-6,
            True,
            False,
            wr_tok,
            routed_in,
            router_lg,
            None,
            None,
            True,
        )
    except RuntimeError as exc:
        raised = "simulated wr_finish failure" in str(exc)
    assert raised
    assert split_state["owner"] == "wide_residual"
    assert "run_w2_stage" not in [t[0] for t in trace]
    split_state["fail_wr_finish"] = False

    print(
        "[PASS] A1 schedule ordering (RoCE-first), exclusive split lock, "
        "join-before-next-collective, buffer lifetimes, fallbacks & fail-stop verified"
    )


def test_humming_indexed_bf16_streamk_determinism_guard() -> None:
    """Verify the Humming `gmem_writer.cuh` fix for M=8 (`slice_count > 3`)
    nondeterminism and the GPU test's forced-m_blocks helper."""
    import math

    gmem_writer_cuh = (
        OVERLAY / "humming/include/humming/epilogue/gmem_writer.cuh"
    )
    src = gmem_writer_cuh.read_text()
    assert "!(kIsIndexedGemm && std::is_same<ElementC, BFloat16>::value)" in src, (
        "gmem_writer.cuh must disable unordered BF16 atomicAdd for indexed MoE "
        "Stream-K (kIsIndexedGemm && BFloat16)"
    )

    # Confirm exact scheduler.cuh Stream-K arithmetic for ML5 TP8 w2
    # (N=1536, K=896, blk=(8,128,64), N_BLOCKS=12, K_BLOCKS=14, grid=144, stages=4):
    # m_blocks % 12 in {2, 3} -> slice_count == 4 > 3 (triggered on M=4/8/27-expert decode).
    def max_w2_slice_count(m_blocks: int) -> int:
        n_blocks, k_blocks, grid_x, num_stages = 12, 14, 144, 4
        mn = m_blocks * n_blocks
        sk_mn = mn
        if mn > grid_x:
            sk_mn = mn % grid_x
            if sk_mn and sk_mn * 10 <= grid_x:
                sk_mn += grid_x
        if sk_mn == 0:
            return 1
        tot_iters = math.ceil((sk_mn * k_blocks) / grid_x)
        tot_iters = max(tot_iters, math.ceil((k_blocks - 1) / 9))
        tot_iters = num_stages * math.ceil(tot_iters / num_stages)
        return math.ceil(k_blocks / tot_iters)

    assert max_w2_slice_count(10) <= 3  # M=1
    assert max_w2_slice_count(48) <= 3  # M=5
    assert max_w2_slice_count(57) <= 3  # M=6
    assert max_w2_slice_count(38) == 4  # M=8 half_pad (M_valid=4)
    assert max_w2_slice_count(39) == 4  # M=8 half_pad (M_valid=4)
    assert max_w2_slice_count(74) == 4  # M=8 all_valid
    assert max_w2_slice_count(75) == 4  # M=8 all_valid

    # Verify GPU test's forced-m_blocks helper selects exact target_m_blocks with mod 12 == 3
    helper_src = _extract_top_level(
        GPU_TEST_PY,
        {"NUM_EXPERTS", "TOPK", "_forced_streamk_gt3_mblocks"},
    )
    ns: dict[str, Any] = {}
    exec("from __future__ import annotations\n" + helper_src, ns)
    forced_fn = ns["_forced_streamk_gt3_mblocks"]
    assert forced_fn(1) is None
    for m_val in (5, 6, 8, 12, 18, 24):
        mb = forced_fn(m_val)
        assert mb is not None and mb % 12 == 3 and max_w2_slice_count(mb) == 4, (
            f"M={m_val}: unexpected forced m_blocks={mb}"
        )

    print(
        "[PASS] Humming indexed BF16 Stream-K determinism guard & slice_count==4 "
        "coverage verified"
    )


if __name__ == "__main__":
    test_syntax_and_ast()
    test_ast_signatures_and_attributes_against_real_sources()
    test_flags_default_off()
    test_a1_part_a_and_b_ordering_lifetimes_and_failstop()
    test_humming_indexed_bf16_streamk_determinism_guard()
    print("\nALL A1 SCHEDULE CPU TESTS PASSED!")
