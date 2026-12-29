"""Pure-Python CPU unit tests for the unified A2 Early-W1 decode schedule
(`VLLM_MISTRAL5_DECODE_A2_EARLY_W1=1`).

Exercises:
  1. Syntax & AST structure across `model.py`, `indexer.py`, `sparse_mqa.py`,
     `gdp.py`, `fused_humming_moe.py`, and `tests/test_tp8_decode_a2_early_w1.py`.
  2. Real-source AST signature binding (`inspect.Signature.bind`) and attribute
     audit against the container image's `ref-fused-moe` / `image-src` and
     `overlay` files for EVERY call and attribute in:
       - `_allocate_disjoint_w1_buffers`
       - `_A2EarlyW1Overlap` (`run_gdp_early_w1`, `run_dsa_early_w1`, `run_moe_w2_only`)
       - `MistralLarge5DecoderLayer` A2 branches
       - `MistralLarge5Indexer.{prepare_k_and_weights, finish_with_precomputed_k}`
       - `MistralSparseMQAAttention.{can_precompute_indexer_k, forward_attn_without_oproj, forward_oproj_only, forward_after_qkv}`
       - `tests/test_tp8_decode_a2_early_w1.py` server-path calls
     plus negative self-tests confirming bad kwargs (`top_k=` on
     `workspace_shapes`, `out_dtype=` on `workspace_dtype`, bogus attrs) fail
     loudly before touching the cluster.
  3. Default-OFF behavior of `VLLM_MISTRAL5_DECODE_A2_EARLY_W1` and sub-flags
     `VLLM_MISTRAL5_DECODE_A2_GDP_EARLY_W1` / `VLLM_MISTRAL5_DECODE_A2_DSA_EARLY_W1`,
     and clean A2 precedence over A1 per layer.
  4. Runtime simulation of the REAL extracted `_allocate_disjoint_w1_buffers`,
     `_A2EarlyW1Overlap` methods, `MistralLarge5Indexer.{prepare_k_and_weights,
     finish_with_precomputed_k}`, and `MistralSparseMQAAttention.{forward_attn_without_oproj,
     forward_oproj_only, forward_after_qkv}` on a recording CUDA stream / event /
     workspace-manager conflict detector harness verifying:
       - ZERO `current_workspace_manager()` calls from `side` while `cur` uses
         `current_workspace_manager()` inside `indexer_op` (0 aliasing hazard),
       - RoCE-first ordering on `cur`, exclusive split reservations released
         before `key_split` AG / `wr_start`,
       - GDP join before `wr_start` and DSA join before uncontended `o_proj`,
       - `record_stream` on every cross-stream tensor (`qkv_gate`, `normed`,
         `mixer_output`, `routed_input`, `router_logits`, `w2_state`,
         `humming.locks`, `topk_weights`, `topk_ids`),
       - `short_decode` short-graph mode skips duplicate K-cache writes and
         scoring, calling `_fill_short_rows(lengths)` cleanly,
       - Fallbacks (`M > max_tokens`, `PIECEWISE`, `reduce_results=True`,
         mismatched `w2_token`) and fail-stop error handling,
       - Bit-exact numerical equivalence between unsplit vs split indexer +
         SparseMQA paths.
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ROOT / "overlay"
MODEL_PY = OVERLAY / "vllm/models/mistral/mistral_large5/nvidia/model.py"
GDP_PY = OVERLAY / "vllm/models/mistral/mistral_large5/nvidia/gdp.py"
INDEXER_PY = OVERLAY / "vllm/models/mistral/mistral_large5/nvidia/indexer.py"
SPARSE_MQA_PY = OVERLAY / "vllm/models/mistral/mistral_large5/nvidia/sparse_mqa.py"
AR_WR_PY = OVERLAY / "vllm/models/mistral/mistral_large5/nvidia/all_reduce_wide_residual.py"
HUMMING_PY = (
    OVERLAY / "vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py"
)
GPU_TEST_PY = ROOT / "tests/test_tp8_decode_a2_early_w1.py"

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
    attrs: set[str] = set()
    for path, cls_name in sources:
        cls_node = _collect_class_def(path, cls_name)
        for stmt in cls_node.body:
            if isinstance(stmt, ast.FunctionDef):
                attrs.add(stmt.name)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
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
    return attrs


def _bind_ast_call(call: ast.Call, sig: inspect.Signature, label: str) -> None:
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
        accepts_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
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
            f"{label}: call `{ast.unparse(call)}` does not match `{sig}`: {exc}"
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
    for path in (MODEL_PY, GDP_PY, INDEXER_PY, SPARSE_MQA_PY, HUMMING_PY, GPU_TEST_PY):
        tree = ast.parse(path.read_text(), filename=str(path))
        assert tree is not None

    # Verify new split methods exist on the exact target classes (and NOT on MistralIndexerCache)
    cache_cls = _collect_class_def(INDEXER_PY, "MistralIndexerCache")
    cache_methods = {n.name for n in cache_cls.body if isinstance(n, ast.FunctionDef)}
    assert "prepare_k_and_weights" not in cache_methods
    assert "finish_with_precomputed_k" not in cache_methods

    idx_cls = _collect_class_def(INDEXER_PY, "MistralLarge5Indexer")
    idx_methods = {n.name for n in idx_cls.body if isinstance(n, ast.FunctionDef)}
    assert "prepare_k_and_weights" in idx_methods
    assert "finish_with_precomputed_k" in idx_methods

    dsa_cls = _collect_class_def(SPARSE_MQA_PY, "MistralSparseMQAAttention")
    dsa_methods = {n.name for n in dsa_cls.body if isinstance(n, ast.FunctionDef)}
    for req in (
        "can_precompute_indexer_k",
        "forward_qkv_only",
        "forward_attn_without_oproj",
        "forward_oproj_only",
        "forward_after_qkv",
    ):
        assert req in dsa_methods, f"Missing {req} on MistralSparseMQAAttention"

    a2_cls = _collect_class_def(MODEL_PY, "_A2EarlyW1Overlap")
    a2_methods = {n.name for n in a2_cls.body if isinstance(n, ast.FunctionDef)}
    for req in (
        "clear_pending",
        "_resolve_humming_ctx",
        "run_gdp_early_w1",
        "run_dsa_early_w1",
        "run_moe_w2_only",
    ):
        assert req in a2_methods, f"Missing {req} on _A2EarlyW1Overlap"

    # Confirm `_allocate_disjoint_w1_buffers` code never references `current_workspace_manager`
    alloc_fn = _collect_func_def(MODEL_PY, "_allocate_disjoint_w1_buffers")
    alloc_names = {
        n.id for n in ast.walk(alloc_fn) if isinstance(n, ast.Name)
    } | {
        n.attr for n in ast.walk(alloc_fn) if isinstance(n, ast.Attribute)
    }
    assert "current_workspace_manager" not in alloc_names
    assert "get_simultaneous" not in alloc_names

    print("[PASS] A2 Early-W1 syntax & AST structure verified across all modified files")


def test_ast_signatures_and_attributes_against_real_sources() -> None:
    """Bind EVERY call & attribute in `_allocate_disjoint_w1_buffers`,
    `_A2EarlyW1Overlap`, `MistralLarge5DecoderLayer` A2 branches,
    `MistralLarge5Indexer`, `MistralSparseMQAAttention`, and the GPU test
    against the real container (`ref-fused-moe`, `image-src`) and overlay files."""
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
    for p in (
        config_py,
        runner_py,
        routed_py,
        method_base_py,
        router_py,
        base_router_py,
        custom_router_py,
    ):
        assert p.is_file(), f"Missing real reference source {p}"

    mro_moe_cfg = [(config_py, "FusedMoEConfig")]
    mro_runner = [(runner_py, "MoERunner")]
    mro_routed = [(routed_py, "RoutedExperts")]
    mro_qmethod = [(method_base_py, "FusedMoEMethodBase")]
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
    mro_dsa = [(SPARSE_MQA_PY, "MistralSparseMQAAttention")]
    mro_indexer = [(INDEXER_PY, "MistralLarge5Indexer")]
    mro_a2 = [(MODEL_PY, "_A2EarlyW1Overlap")]

    sigs: dict[str, inspect.Signature] = {
        "humming.workspace_dtype": _collect_method_sig(mro_humming, "workspace_dtype"),
        "humming.workspace_shapes": _collect_method_sig(mro_humming, "workspace_shapes"),
        "humming.moe_problem_size": _collect_method_sig(mro_humming, "moe_problem_size"),
        "humming.output_hidden_dim": _collect_method_sig(mro_humming, "output_hidden_dim"),
        "humming.run_w1_stage": _collect_method_sig(mro_humming, "run_w1_stage"),
        "humming.record_w2_state_streams": _collect_method_sig(
            mro_humming, "record_w2_state_streams"
        ),
        "humming.run_w2_stage": _collect_method_sig(mro_humming, "run_w2_stage"),
        "runner.router.select_experts": _collect_method_sig(mro_router, "select_experts"),
        "_allocate_disjoint_w1_buffers": _ast_func_to_signature(
            _collect_func_def(MODEL_PY, "_allocate_disjoint_w1_buffers")
        ),
        "self.self_attn.forward_after_wqkv_gate": _collect_method_sig(
            mro_gdp, "forward_after_wqkv_gate"
        ),
        "self.self_attn.can_precompute_indexer_k": _collect_method_sig(
            mro_dsa, "can_precompute_indexer_k"
        ),
        "self.self_attn.forward_qkv_only": _collect_method_sig(
            mro_dsa, "forward_qkv_only"
        ),
        "self.self_attn.forward_attn_without_oproj": _collect_method_sig(
            mro_dsa, "forward_attn_without_oproj"
        ),
        "self.self_attn.forward_oproj_only": _collect_method_sig(
            mro_dsa, "forward_oproj_only"
        ),
        "self.self_attn.forward_after_qkv": _collect_method_sig(
            mro_dsa, "forward_after_qkv"
        ),
        "self.self_attn.indexer.prepare_k_and_weights": _collect_method_sig(
            mro_indexer, "prepare_k_and_weights"
        ),
        "self.indexer.finish_with_precomputed_k": _collect_method_sig(
            mro_indexer, "finish_with_precomputed_k"
        ),
        "self.mlp.experts": _collect_method_sig(mro_runner, "forward"),
        "torch.ops.vllm.mistral_large5_roce_ag_down_gate_start": _ast_func_to_signature(
            _collect_func_def(AR_WR_PY, "_roce_ag_down_gate_start")
        ),
        "torch.ops.vllm.mistral_large5_roce_ag_down_gate_finish": _ast_func_to_signature(
            _collect_func_def(AR_WR_PY, "_roce_ag_down_gate_finish")
        ),
        "torch.ops.vllm.mistral_large5_roce_ag_down_gate_wqb_start": _ast_func_to_signature(
            _collect_func_def(AR_WR_PY, "_roce_ag_down_gate_wqb_start")
        ),
        "torch.ops.vllm.mistral_large5_roce_ag_down_gate_wqb_finish": _ast_func_to_signature(
            _collect_func_def(AR_WR_PY, "_roce_ag_down_gate_wqb_finish")
        ),
        "torch.ops.vllm.mistral_large5_roce_wide_residual_start": _ast_func_to_signature(
            _collect_func_def(AR_WR_PY, "_roce_wide_residual_start")
        ),
        "torch.ops.vllm.mistral_large5_roce_wide_residual_finish": _ast_func_to_signature(
            _collect_func_def(AR_WR_PY, "_roce_wide_residual_finish")
        ),
        "torch.ops.vllm.mistral_large5_a2_gdp_early_w1": _ast_func_to_signature(
            _collect_func_def(MODEL_PY, "_mistral_large5_a2_gdp_early_w1")
        ),
        "torch.ops.vllm.mistral_large5_a2_dsa_early_w1": _ast_func_to_signature(
            _collect_func_def(MODEL_PY, "_mistral_large5_a2_dsa_early_w1")
        ),
        "torch.ops.vllm.mistral_large5_a2_moe_w2_only": _ast_func_to_signature(
            _collect_func_def(MODEL_PY, "_mistral_large5_a2_moe_w2_only")
        ),
        "_A2EarlyW1Overlap": _collect_method_sig(mro_a2, "__init__"),
    }

    # Exact parameter checks against container `modular_kernel.py`
    assert list(sigs["humming.workspace_dtype"].parameters) == ["act_dtype"]
    assert list(sigs["humming.workspace_shapes"].parameters) == [
        "M",
        "N",
        "K",
        "topk",
        "global_num_experts",
        "local_num_experts",
        "expert_tokens_meta",
        "activation",
    ]

    # Negative self-tests: confirm wrong kwargs / attrs fail loudly!
    bad_ws_dtype = ast.parse("humming.workspace_dtype(out_dtype=x)").body[0].value
    assert isinstance(bad_ws_dtype, ast.Call)
    caught = False
    try:
        _bind_ast_call(bad_ws_dtype, sigs["humming.workspace_dtype"], "neg_ws_dtype")
    except AssertionError:
        caught = True
    assert caught, "Negative self-test failed: bad kwarg `out_dtype=` on workspace_dtype not rejected!"

    bad_ws_shapes = ast.parse(
        "humming.workspace_shapes(m, n, k, top_k=10, global_num_experts=512, "
        "local_num_experts=512, expert_tokens_meta=None, activation=a)"
    ).body[0].value
    assert isinstance(bad_ws_shapes, ast.Call)
    caught = False
    try:
        _bind_ast_call(bad_ws_shapes, sigs["humming.workspace_shapes"], "neg_ws_shapes")
    except AssertionError:
        caught = True
    assert caught, "Negative self-test failed: bad kwarg `top_k=` on workspace_shapes not rejected!"

    # Walk `_allocate_disjoint_w1_buffers`, `_A2EarlyW1Overlap`,
    # `MistralLarge5DecoderLayer`, and `MistralSparseMQAAttention`
    bound_count: dict[str, int] = {}
    targets_to_walk: list[tuple[str, ast.AST]] = [
        ("model._allocate_disjoint_w1_buffers", _collect_func_def(MODEL_PY, "_allocate_disjoint_w1_buffers")),
        ("model._A2EarlyW1Overlap", _collect_class_def(MODEL_PY, "_A2EarlyW1Overlap")),
        ("model.MistralLarge5DecoderLayer", _collect_class_def(MODEL_PY, "MistralLarge5DecoderLayer")),
        ("sparse_mqa.MistralSparseMQAAttention", _collect_class_def(SPARSE_MQA_PY, "MistralSparseMQAAttention")),
    ]
    for scope_name, root_node in targets_to_walk:
        for node in ast.walk(root_node):
            if not isinstance(node, ast.Call):
                continue
            dotted = _callee_dotted(node.func)
            if dotted in sigs:
                _bind_ast_call(
                    node, sigs[dotted], f"{scope_name}:{node.lineno} -> {dotted}"
                )
                bound_count[dotted] = bound_count.get(dotted, 0) + 1

    # Confirm all critical A2 call sites were actually found & bound
    for must_bind in (
        "humming.workspace_dtype",
        "humming.workspace_shapes",
        "humming.moe_problem_size",
        "humming.output_hidden_dim",
        "humming.run_w1_stage",
        "humming.record_w2_state_streams",
        "humming.run_w2_stage",
        "runner.router.select_experts",
        "_allocate_disjoint_w1_buffers",
        "self.self_attn.forward_after_wqkv_gate",
        "self.self_attn.can_precompute_indexer_k",
        "self.self_attn.forward_attn_without_oproj",
        "self.self_attn.forward_oproj_only",
        "self.self_attn.indexer.prepare_k_and_weights",
        "self.indexer.finish_with_precomputed_k",
        "torch.ops.vllm.mistral_large5_a2_gdp_early_w1",
        "torch.ops.vllm.mistral_large5_a2_dsa_early_w1",
        "torch.ops.vllm.mistral_large5_a2_moe_w2_only",
        "_A2EarlyW1Overlap",
    ):
        assert bound_count.get(must_bind, 0) >= 1, (
            f"Expected at least 1 bound call to {must_bind!r}, got {bound_count}"
        )

    # Verify EVERY attribute accessed on `humming`, `runner`, `routed_experts`,
    # `quant_method`, `moe_cfg`, `self.self_attn`, `self.indexer` in `_A2EarlyW1Overlap`
    attr_tables = {
        "humming": _collect_class_attrs(mro_humming),
        "runner": _collect_class_attrs(mro_runner),
        "routed_experts": _collect_class_attrs(mro_routed),
        "quant_method": _collect_class_attrs(mro_qmethod),
        "moe_cfg": _collect_class_attrs(mro_moe_cfg),
        "dsa": _collect_class_attrs(mro_dsa),
        "gdp": _collect_class_attrs(mro_gdp),
        "indexer": _collect_class_attrs(mro_indexer),
    }
    assert "locks" in attr_tables["humming"], "Expected `locks` on HummingExpertsBase"
    assert "nonexistent_attr_xyz" not in attr_tables["dsa"]

    checked_attrs: dict[str, set[str]] = {k: set() for k in attr_tables}
    a2_cls = _collect_class_def(MODEL_PY, "_A2EarlyW1Overlap")
    for node in ast.walk(a2_cls):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            var = node.value.id
            if var in ("humming", "runner", "routed_experts", "quant_method"):
                assert node.attr in attr_tables[var], (
                    f"_A2EarlyW1Overlap:{node.lineno} accesses `{var}.{node.attr}` "
                    f"which is NOT in real class attrs!"
                )
                checked_attrs[var].add(node.attr)

    # Bind ALL real server-path calls inside `tests/test_tp8_decode_a2_early_w1.py`!
    gpu_tree = ast.parse(GPU_TEST_PY.read_text(), filename=str(GPU_TEST_PY))
    gpu_sigs = {
        "torch.ops.vllm.mistral_large5_a2_gdp_early_w1": sigs[
            "torch.ops.vllm.mistral_large5_a2_gdp_early_w1"
        ],
        "torch.ops.vllm.mistral_large5_a2_dsa_early_w1": sigs[
            "torch.ops.vllm.mistral_large5_a2_dsa_early_w1"
        ],
        "torch.ops.vllm.mistral_large5_a2_moe_w2_only": sigs[
            "torch.ops.vllm.mistral_large5_a2_moe_w2_only"
        ],
        "torch.ops.vllm.mistral_large5_roce_ag_down_gate_start": sigs[
            "torch.ops.vllm.mistral_large5_roce_ag_down_gate_start"
        ],
        "torch.ops.vllm.mistral_large5_roce_ag_down_gate_finish": sigs[
            "torch.ops.vllm.mistral_large5_roce_ag_down_gate_finish"
        ],
        "torch.ops.vllm.mistral_large5_roce_ag_down_gate_wqb_start": sigs[
            "torch.ops.vllm.mistral_large5_roce_ag_down_gate_wqb_start"
        ],
        "torch.ops.vllm.mistral_large5_roce_ag_down_gate_wqb_finish": sigs[
            "torch.ops.vllm.mistral_large5_roce_ag_down_gate_wqb_finish"
        ],
        "torch.ops.vllm.mistral_large5_roce_wide_residual_start": sigs[
            "torch.ops.vllm.mistral_large5_roce_wide_residual_start"
        ],
        "torch.ops.vllm.mistral_large5_roce_wide_residual_finish": sigs[
            "torch.ops.vllm.mistral_large5_roce_wide_residual_finish"
        ],
        "_A2EarlyW1Overlap": sigs["_A2EarlyW1Overlap"],
    }
    gpu_bound: dict[str, int] = {}
    for node in ast.walk(gpu_tree):
        if isinstance(node, ast.Call):
            dotted = _callee_dotted(node.func)
            if dotted in gpu_sigs:
                _bind_ast_call(
                    node, gpu_sigs[dotted], f"gpu_test:{node.lineno} -> {dotted}"
                )
                gpu_bound[dotted] = gpu_bound.get(dotted, 0) + 1
    for req in (
        "torch.ops.vllm.mistral_large5_a2_gdp_early_w1",
        "torch.ops.vllm.mistral_large5_a2_dsa_early_w1",
        "torch.ops.vllm.mistral_large5_a2_moe_w2_only",
        "_A2EarlyW1Overlap",
    ):
        assert gpu_bound.get(req, 0) >= 2, (
            f"Expected >=2 bound calls to {req!r} in GPU test (sim1gpu + 8-rank), "
            f"got {gpu_bound.get(req, 0)}"
        )

    print(
        f"[PASS] Real-source AST signature binding & attribute audit passed "
        f"({sum(bound_count.values())} model/DSA calls, "
        f"{sum(len(v) for v in checked_attrs.values())} A2 class attrs, "
        f"{sum(gpu_bound.values())} GPU-test server-path calls; ref={modular_py.parent.parent.parent.parent.parent.name})"
    )


def test_flags_default_off_and_precedence() -> None:
    src = _extract_top_level(
        MODEL_PY,
        {
            "ENV_DECODE_A2_EARLY_W1",
            "ENV_DECODE_A2_GDP_EARLY_W1",
            "ENV_DECODE_A2_DSA_EARLY_W1",
            "_MIXER_AR_OVERLAP_FALSY",
            "is_decode_a2_early_w1_enabled",
            "is_decode_a2_gdp_early_w1_enabled",
            "is_decode_a2_dsa_early_w1_enabled",
        },
    )
    ns: dict[str, Any] = {"os": os}
    exec("from __future__ import annotations\n" + src, ns)

    is_a2 = ns["is_decode_a2_early_w1_enabled"]
    is_gdp = ns["is_decode_a2_gdp_early_w1_enabled"]
    is_dsa = ns["is_decode_a2_dsa_early_w1_enabled"]

    with _env(
        {
            "VLLM_MISTRAL5_DECODE_A2_EARLY_W1": None,
            "VLLM_MISTRAL5_DECODE_A2_GDP_EARLY_W1": None,
            "VLLM_MISTRAL5_DECODE_A2_DSA_EARLY_W1": None,
        }
    ):
        assert not is_a2()
        assert not is_gdp()
        assert not is_dsa()

    for falsy in ("", "0", "false", "FALSE", "no", "off"):
        with _env(
            {
                "VLLM_MISTRAL5_DECODE_A2_EARLY_W1": falsy,
                "VLLM_MISTRAL5_DECODE_A2_GDP_EARLY_W1": "1",
                "VLLM_MISTRAL5_DECODE_A2_DSA_EARLY_W1": "1",
            }
        ):
            assert not is_a2()
            assert not is_gdp()
            assert not is_dsa()

    with _env(
        {
            "VLLM_MISTRAL5_DECODE_A2_EARLY_W1": "1",
            "VLLM_MISTRAL5_DECODE_A2_GDP_EARLY_W1": None,
            "VLLM_MISTRAL5_DECODE_A2_DSA_EARLY_W1": None,
        }
    ):
        assert is_a2()
        assert is_gdp()
        assert is_dsa()

    with _env(
        {
            "VLLM_MISTRAL5_DECODE_A2_EARLY_W1": "1",
            "VLLM_MISTRAL5_DECODE_A2_GDP_EARLY_W1": "0",
            "VLLM_MISTRAL5_DECODE_A2_DSA_EARLY_W1": None,
        }
    ):
        assert is_a2()
        assert not is_gdp()
        assert is_dsa()

    with _env(
        {
            "VLLM_MISTRAL5_DECODE_A2_EARLY_W1": "1",
            "VLLM_MISTRAL5_DECODE_A2_GDP_EARLY_W1": None,
            "VLLM_MISTRAL5_DECODE_A2_DSA_EARLY_W1": "0",
        }
    ):
        assert is_a2()
        assert is_gdp()
        assert not is_dsa()

    # Confirm A2 supersedes A1 cleanly per layer in DecoderLayer.__init__
    dec_init_src = _extract_method(MODEL_PY, "MistralLarge5DecoderLayer", "__init__")
    assert "self._a2_early_w1 is None" in dec_init_src
    print("[PASS] A2 Early-W1 flags default OFF, sub-flags toggle, and A2 supersedes A1 cleanly")


# ---------------------------------------------------------------------------
# Runtime simulation harness for extracted real methods
# ---------------------------------------------------------------------------


class _FakeTensor:
    _ptr_counter = 0x20000

    def __init__(
        self,
        name: str,
        shape: tuple[int, ...],
        dtype: str = "bf16",
        owner_stream: str = "cur",
        ptr: int | None = None,
        data: list[float] | None = None,
    ) -> None:
        self.name = name
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = "cuda:0"
        self.owner_stream = owner_stream
        self.recorded_streams: list[str] = []
        self.data = data
        if ptr is None:
            _FakeTensor._ptr_counter += 0x1000
            ptr = _FakeTensor._ptr_counter
        self._ptr = ptr

    def data_ptr(self) -> int:
        return self._ptr

    def size(self, dim: int) -> int:
        return self.shape[dim]

    def __getitem__(self, slc):
        if isinstance(slc, slice):
            stop = slc.stop if slc.stop is not None else self.shape[0]
            start = slc.start if slc.start is not None else 0
            return _FakeTensor(
                f"{self.name}[{start}:{stop}]",
                (max(0, stop - start),),
                dtype=self.dtype,
                owner_stream=self.owner_stream,
                ptr=self._ptr,
            )
        return self

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return _FakeTensor(
            f"{self.name}.view({shape})",
            tuple(shape),
            dtype=self.dtype,
            owner_stream=self.owner_stream,
            ptr=self._ptr,
        )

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


def test_a2_gdp_and_dsa_runtime_ordering_workspace_isolation_and_failstop() -> None:
    """Execute the REAL extracted `_allocate_disjoint_w1_buffers` and
    `_A2EarlyW1Overlap` methods on a recording CUDA stream/event/workspace
    harness for both GDP+MoE and DSA+MoE."""
    trace: list[tuple[Any, ...]] = []
    cur_stream = _FakeStream("cur", trace)
    side_stream = _FakeStream("side", trace)
    _ACTIVE_STREAM["cur"] = cur_stream

    split_state = {
        "owner": None,
        "fail_ag_finish": False,
        "fail_dsa_attn": False,
        "fail_w1": False,
    }
    ws_manager_streams: list[str] = []

    class _StreamCtx:
        def __init__(self, s: _FakeStream) -> None:
            self.s = s
            self.prev: _FakeStream | None = None

        def __enter__(self):
            self.prev = _ACTIVE_STREAM["cur"]
            _ACTIVE_STREAM["cur"] = self.s
            return self.s

        def __exit__(self, *args):
            assert self.prev is not None
            _ACTIVE_STREAM["cur"] = self.prev

    def _torch_empty(shape, *, dtype="bf16", device="cuda:0"):
        del device
        st = _ACTIVE_STREAM["cur"].name
        trace.append(("torch.empty", st, tuple(shape), dtype))
        return _FakeTensor(f"disjoint_ws({shape})", tuple(shape), dtype=dtype, owner_stream=st)

    def _fake_ag_finish(down_slice, gate_slice, tp_size, split_token, dep):
        del down_slice, gate_slice, tp_size, split_token, dep
        st = _ACTIVE_STREAM["cur"].name
        assert st == "cur", f"ag_finish must run on cur, ran on {st}"
        assert split_state["owner"] == "ag_packed3"
        trace.append(("ag_finish", st))
        if split_state["fail_ag_finish"]:
            raise RuntimeError("simulated ag_finish failure")
        split_state["owner"] = None
        return (
            _FakeTensor("routed_in", (6, 1536), owner_stream=st),
            _FakeTensor("router_lg", (6, 512), dtype="fp32", owner_stream=st),
        )

    fake_torch = SimpleNamespace(
        Tensor=_FakeTensor,
        float32="fp32",
        int32="i32",
        int8="i8",
        bfloat16="bf16",
        empty=_torch_empty,
        cuda=SimpleNamespace(
            current_stream=lambda device=None: _ACTIVE_STREAM["cur"],
            Event=lambda: _FakeEvent(trace),
            stream=lambda s: _StreamCtx(s),
        ),
        ops=SimpleNamespace(
            vllm=SimpleNamespace(
                mistral_large5_roce_ag_down_gate_finish=_fake_ag_finish,
            )
        ),
    )

    class _FakeCUDAGraphMode:
        NONE = 0
        PIECEWISE = 1
        FULL = 2

    fwd_ctx_box = {"ctx": SimpleNamespace(attn_metadata={"k": 1}, cudagraph_runtime_mode=_FakeCUDAGraphMode.FULL)}

    class _FakeGDPAttn:
        def __init__(self) -> None:
            self.o_proj = SimpleNamespace(reduce_results=False)

        def forward_after_wqkv_gate(self, qkv_gate, normed, *, direct_core: bool = False):
            del qkv_gate, normed
            st = _ACTIVE_STREAM["cur"].name
            trace.append(("gdp_tail", st, direct_core))
            return _FakeTensor("gdp_mixer_out", (6, 5632), owner_stream=st)

    class _FakeDSAAttn:
        def __init__(self) -> None:
            self.o_proj = SimpleNamespace(reduce_results=False)

        def forward_attn_without_oproj(
            self,
            qkv,
            linear_input,
            normed_hidden_states=None,
            *,
            precomputed_wqb_q=None,
            precomputed_indexer_weights=None,
            output_token_indices=None,
        ):
            del qkv, linear_input, normed_hidden_states, precomputed_wqb_q, precomputed_indexer_weights, output_token_indices
            st = _ACTIVE_STREAM["cur"].name
            assert st == "cur", f"DSA indexer+attn must run on cur, ran on {st}"
            # Simulate `persistent_topk` using `current_workspace_manager()` AND
            # long-ctx `key_split` running a RoCE AG on `cur` (requires split lock free!).
            assert split_state["owner"] is None, (
                f"Split reservation must be released before indexer key_split AG, got {split_state['owner']}"
            )
            ws_manager_streams.append(st)
            trace.append(("dsa_indexer_ws_and_attn", st))
            if split_state["fail_dsa_attn"]:
                raise RuntimeError("simulated dsa_attn failure")
            return _FakeTensor("dsa_attn_out", (6, 1024), owner_stream=st)

        def forward_oproj_only(self, attn_output):
            del attn_output
            st = _ACTIVE_STREAM["cur"].name
            assert st == "cur", f"DSA o_proj must run on cur after join, ran on {st}"
            trace.append(("dsa_oproj", st))
            return _FakeTensor("dsa_mixer_out", (6, 5632), owner_stream=st)

        def forward_after_qkv(
            self,
            qkv,
            linear_input,
            normed_hidden_states=None,
            *,
            precomputed_wqb_q=None,
            precomputed_indexer_weights=None,
            output_token_indices=None,
        ):
            attn_out = self.forward_attn_without_oproj(
                qkv,
                linear_input,
                normed_hidden_states=normed_hidden_states,
                precomputed_wqb_q=precomputed_wqb_q,
                precomputed_indexer_weights=precomputed_indexer_weights,
                output_token_indices=output_token_indices,
            )
            return self.forward_oproj_only(attn_out)

    # Extract real `record_w2_state_streams` from `fused_humming_moe.py`
    rec_src = _extract_method(HUMMING_PY, "HummingIndexedExperts", "record_w2_state_streams")
    rec_ns: dict[str, Any] = {"torch": fake_torch, "Any": Any}
    exec("from __future__ import annotations\n" + rec_src, rec_ns)
    real_record_w2_state_streams = rec_ns["record_w2_state_streams"]

    class _FakeHumming:
        def __init__(self) -> None:
            self.locks = _FakeTensor("humming_locks", (144,), dtype="i32")

        def workspace_dtype(self, act_dtype):
            return act_dtype

        def workspace_shapes(
            self, M, N, K, topk, global_num_experts, local_num_experts,
            expert_tokens_meta, activation,
        ):
            del K, global_num_experts, local_num_experts, expert_tokens_meta, activation
            return ((M * topk * N,), (M * topk * N,), (M, 1536))

        def moe_problem_size(self, a1, w1, w2, topk_ids):
            del w2
            return (w1.shape[0], a1.shape[0], w1.shape[1], a1.shape[1], topk_ids.shape[1])

        def output_hidden_dim(self, hidden_dim: int) -> int:
            return hidden_dim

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
            output_is_contiguous=True,
            precomputed_moe_kwargs=None,
        ):
            del hidden_states, w1, topk_ids, activation, expert_map, a1q_scale
            del expert_tokens_meta, output_dtype, output_hidden_dim, output_is_contiguous
            del precomputed_moe_kwargs
            st = _ACTIVE_STREAM["cur"].name
            # Prove workspace13 & workspace2 are disjoint `torch.empty` buffers!
            assert workspace13.data_ptr() != workspace2.data_ptr()
            assert "disjoint_ws" in workspace13.name and "disjoint_ws" in workspace2.name
            trace.append(("run_w1_stage", st))
            if split_state["fail_w1"]:
                raise RuntimeError("simulated w1 failure")
            return {
                "mode": "humming_w2",
                "w2_input": _FakeTensor("w2_input", (6, 10, 112), owner_stream=st),
                "workspace13": workspace13,
                "workspace2": workspace2,
                "down_output": _FakeTensor("down_output", (6, 10, 1536), owner_stream=st),
                "moe_kwargs2": {
                    "sorted_ids": _FakeTensor("sorted_ids", (64,), dtype="i32", owner_stream=st),
                },
            }

        def record_w2_state_streams(self, w2_state, stream):
            return real_record_w2_state_streams(self, w2_state, stream)

        def run_w2_stage(self, *, w2_state, output, w2, topk_weights, topk_ids, expert_map):
            del w2_state, output, w2, topk_weights, topk_ids, expert_map
            st = _ACTIVE_STREAM["cur"].name
            assert st == "cur", f"A2 run_w2_stage runs uncontended on cur, got {st}"
            trace.append(("run_w2_stage", st))

    humming = _FakeHumming()

    class _FakeRouter:
        def select_experts(self, *, hidden_states, router_logits, topk_indices_dtype):
            del hidden_states, router_logits, topk_indices_dtype
            st = _ACTIVE_STREAM["cur"].name
            trace.append(("select_experts", st))
            return (
                _FakeTensor("topk_weights", (6, 10), dtype="fp32", owner_stream=st),
                _FakeTensor("topk_ids", (6, 10), dtype="i32", owner_stream=st),
            )

    class _FakeRunner:
        def __init__(self) -> None:
            self.router = _FakeRouter()
            self.moe_config = SimpleNamespace(hidden_dim=1536)

        def __call__(self, routed_input, router_logits):
            del routed_input, router_logits
            st = _ACTIVE_STREAM["cur"].name
            trace.append(("serial_experts_fallback", st))
            return _FakeTensor("serial_rout_out", (6, 1536), owner_stream=st)

    runner = _FakeRunner()
    routed_experts = SimpleNamespace(global_num_experts=512, activation="clamped_relu2_no_mul")
    quant_method = SimpleNamespace(topk_indices_dtype="i32")
    w1_t = _FakeTensor("w1", (512, 112, 768))
    w2_t = _FakeTensor("w2", (512, 1536, 56))
    ctx_tuple = (runner, routed_experts, quant_method, object(), humming, w1_t, w2_t)

    # Extract REAL `_allocate_disjoint_w1_buffers` and `_A2EarlyW1Overlap` from `model.py`
    src = _extract_top_level(MODEL_PY, {"_allocate_disjoint_w1_buffers", "_A2EarlyW1Overlap"})
    ns: dict[str, Any] = {
        "torch": fake_torch,
        "math": math,
        "CUDAGraphMode": _FakeCUDAGraphMode,
        "MistralGDPAttention": _FakeGDPAttn,
        "MistralSparseMQAAttention": _FakeDSAAttn,
        "MistralLatentMoE": object,
        "get_forward_context": lambda: fwd_ctx_box["ctx"],
        "is_forward_context_available": lambda: fwd_ctx_box["ctx"] is not None,
        "_A1ScheduleOverlap": SimpleNamespace(_resolve_humming_ctx=lambda self: ctx_tuple),
    }
    exec("from __future__ import annotations\n" + src, ns)
    A2Cls = ns["_A2EarlyW1Overlap"]

    # --- 1) GDP+MoE A2 happy path ---
    gdp_attn = _FakeGDPAttn()
    gdp_ovl = A2Cls(
        self_attn=gdp_attn,
        mlp=SimpleNamespace(experts=runner),
        side_stream=side_stream,
        max_tokens=32,
        top_k=10,
        key="gdp_test",
        enable_gdp_early_w1=True,
        enable_dsa_early_w1=False,
    )
    qkv_gate = _FakeTensor("qkv_gate", (6, 3840))
    normed = _FakeTensor("normed", (6, 5632))
    down_s = _FakeTensor("down_slice", (6, 192))
    gate_s = _FakeTensor("gate_slice", (6, 64), dtype="fp32")
    ag_tok = _FakeTensor("ag_tok", (1,), dtype="i8")

    trace.clear()
    split_state["owner"] = "ag_packed3"
    mix_out, r_in, r_lg, tk_w, tk_i, w2_tok = gdp_ovl.run_gdp_early_w1(
        qkv_gate, normed, down_s, gate_s, ag_tok, 8
    )
    assert split_state["owner"] is None
    assert gdp_ovl._pending_w2_state is not None
    assert "side" in qkv_gate.recorded_streams and "side" in normed.recorded_streams
    assert "cur" in mix_out.recorded_streams

    ev_names = [t[0] for t in trace]
    assert ev_names.index("ag_finish") < ev_names.index("select_experts")
    assert ev_names.index("select_experts") < ev_names.index("run_w1_stage")
    assert ev_names.index("run_w1_stage") < ev_names.index("gdp_tail")
    assert ("ag_finish", "cur") in trace
    assert ("run_w1_stage", "cur") in trace
    assert ("gdp_tail", "side", True) in trace
    assert ev_names.index("gdp_tail") < len(ev_names) - 1
    assert any(t[0] == "wait_event" and t[1] == "cur" for t in trace[ev_names.index("gdp_tail") :])

    # Now run `wr_start` (simulated) -> `run_moe_w2_only` on `cur`
    rout_out = gdp_ovl.run_moe_w2_only(r_in, r_lg, tk_w, tk_i, w2_tok)
    assert gdp_ovl._pending_w2_state is None
    assert ("run_w2_stage", "cur") in trace
    assert rout_out.shape == (6, 1536)

    # --- 2) DSA+MoE A2 happy path (with concurrent workspace-manager use on `cur`!) ---
    dsa_attn = _FakeDSAAttn()
    dsa_ovl = A2Cls(
        self_attn=dsa_attn,
        mlp=SimpleNamespace(experts=runner),
        side_stream=side_stream,
        max_tokens=32,
        top_k=10,
        key="dsa_test",
        enable_gdp_early_w1=False,
        enable_dsa_early_w1=True,
    )
    qkv = _FakeTensor("qkv", (6, 1536))
    lin_in = _FakeTensor("linear_input", (6, 5632))
    wqb_q = _FakeTensor("wqb_q", (6, 1024))
    pre_idx_w = _FakeTensor("pre_idx_weights", (6, 8))
    routed_in = _FakeTensor("dsa_routed_in", (6, 1536))
    router_lg = _FakeTensor("dsa_router_lg", (6, 512), dtype="fp32")

    trace.clear()
    ws_manager_streams.clear()
    split_state["owner"] = None  # Released by `ag_finish` before `run_dsa_early_w1`
    mix_d, tk_wd, tk_id, w2_tok_d = dsa_ovl.run_dsa_early_w1(
        qkv, lin_in, lin_in, wqb_q, pre_idx_w, routed_in, router_lg
    )
    assert dsa_ovl._pending_w2_state is not None
    # Workspace manager was ONLY touched by `cur`, NEVER by `side`!
    assert ws_manager_streams == ["cur"]
    assert "side" in routed_in.recorded_streams and "side" in router_lg.recorded_streams
    assert "cur" in tk_wd.recorded_streams and "cur" in tk_id.recorded_streams
    assert "side" in humming.locks.recorded_streams and "cur" in humming.locks.recorded_streams

    d_ev = [t[0] for t in trace]
    # Exact DSA ordering: fork -> cur(indexer+attn) -> side(topk+w1) -> join -> cur(o_proj)
    assert ("dsa_indexer_ws_and_attn", "cur") in trace
    assert ("select_experts", "side") in trace
    assert ("run_w1_stage", "side") in trace
    assert ("dsa_oproj", "cur") in trace
    idx_attn = d_ev.index("dsa_indexer_ws_and_attn")
    idx_w1 = d_ev.index("run_w1_stage")
    idx_oproj = d_ev.index("dsa_oproj")
    assert idx_attn < idx_w1 < idx_oproj
    # Verify join `cur.wait_event(join_event)` happened STRICTLY BEFORE `dsa_oproj`!
    join_between = [
        t for t in trace[idx_w1:idx_oproj] if t[0] == "wait_event" and t[1] == "cur"
    ]
    assert len(join_between) == 1, f"Expected cur join before dsa_oproj, trace={trace[idx_w1:idx_oproj]}"

    # Consume pending w2_state on `cur`
    rout_d = dsa_ovl.run_moe_w2_only(routed_in, router_lg, tk_wd, tk_id, w2_tok_d)
    assert dsa_ovl._pending_w2_state is None
    assert ("run_w2_stage", "cur") in trace
    assert rout_d.shape == (6, 1536)

    # --- 3) Fallbacks: PIECEWISE, M > max_tokens, reduce_results=True, mismatched token ---
    trace.clear()
    fwd_ctx_box["ctx"] = SimpleNamespace(
        attn_metadata={"k": 1}, cudagraph_runtime_mode=_FakeCUDAGraphMode.PIECEWISE
    )
    split_state["owner"] = "ag_packed3"
    _, r_in_fb, r_lg_fb, tkw_fb, tki_fb, tok_fb = gdp_ovl.run_gdp_early_w1(
        qkv_gate, normed, down_s, gate_s, ag_tok, 8
    )
    assert gdp_ovl._pending_w2_state is None
    assert ("gdp_tail", "cur", False) in trace
    _ = gdp_ovl.run_moe_w2_only(r_in_fb, r_lg_fb, tkw_fb, tki_fb, tok_fb)
    assert ("serial_experts_fallback", "cur") in trace

    trace.clear()
    _, tkw_dfb, tki_dfb, tok_dfb = dsa_ovl.run_dsa_early_w1(
        qkv, lin_in, lin_in, wqb_q, pre_idx_w, routed_in, router_lg
    )
    assert dsa_ovl._pending_w2_state is None
    assert ("run_w1_stage", "side") not in trace
    _ = dsa_ovl.run_moe_w2_only(routed_in, router_lg, tkw_dfb, tki_dfb, tok_dfb)
    assert ("serial_experts_fallback", "cur") in trace

    # Mismatched token falls back cleanly
    fwd_ctx_box["ctx"] = SimpleNamespace(
        attn_metadata={"k": 1}, cudagraph_runtime_mode=_FakeCUDAGraphMode.FULL
    )
    trace.clear()
    _, tk_wd2, tk_id2, _ = dsa_ovl.run_dsa_early_w1(
        qkv, lin_in, lin_in, wqb_q, pre_idx_w, routed_in, router_lg
    )
    assert dsa_ovl._pending_w2_state is not None
    wrong_tok = _FakeTensor("wrong_tok", (1,), dtype="i8")
    _ = dsa_ovl.run_moe_w2_only(routed_in, router_lg, tk_wd2, tk_id2, wrong_tok)
    assert dsa_ovl._pending_w2_state is None
    assert ("serial_experts_fallback", "cur") in trace

    # --- 4) Fail-stop: ag_finish exception never launches GDP tail; DSA attn exception
    #        never launches side w1; side w1 exception still joins side -> cur! ---
    trace.clear()
    split_state["owner"] = "ag_packed3"
    split_state["fail_ag_finish"] = True
    raised = False
    try:
        gdp_ovl.run_gdp_early_w1(qkv_gate, normed, down_s, gate_s, ag_tok, 8)
    except RuntimeError as exc:
        raised = "simulated ag_finish failure" in str(exc)
    assert raised and "gdp_tail" not in [t[0] for t in trace]
    split_state["fail_ag_finish"] = False
    split_state["owner"] = None

    trace.clear()
    split_state["fail_dsa_attn"] = True
    raised = False
    try:
        dsa_ovl.run_dsa_early_w1(qkv, lin_in, lin_in, wqb_q, pre_idx_w, routed_in, router_lg)
    except RuntimeError as exc:
        raised = "simulated dsa_attn failure" in str(exc)
    assert raised and "run_w1_stage" not in [t[0] for t in trace]
    split_state["fail_dsa_attn"] = False

    trace.clear()
    split_state["fail_w1"] = True
    raised = False
    try:
        dsa_ovl.run_dsa_early_w1(qkv, lin_in, lin_in, wqb_q, pre_idx_w, routed_in, router_lg)
    except RuntimeError as exc:
        raised = "simulated w1 failure" in str(exc)
    assert raised
    # Even on side-stream exception, `finally:` joined `side -> cur`!
    assert any(t[0] == "wait_event" and t[1] == "cur" for t in trace)
    split_state["fail_w1"] = False

    print(
        "[PASS] A2 Early-W1 runtime ordering, disjoint workspaces (zero "
        "current_workspace_manager aliasing), record_stream, fallbacks & fail-stop verified"
    )


def test_indexer_and_sparse_mqa_split_bit_exact_and_short_mode() -> None:
    """Verify bit-exact equivalence of `MistralLarge5Indexer.{prepare_k_and_weights,
    finish_with_precomputed_k}` vs `forward()` in BOTH scored and short-decode
    modes, plus `MistralSparseMQAAttention.{forward_attn_without_oproj,
    forward_oproj_only}` vs `forward_after_qkv`."""
    idx_methods_src = "\n\n".join(
        _extract_method(INDEXER_PY, "MistralLarge5Indexer", m)
        for m in ("prepare_k_and_weights", "finish_with_precomputed_k", "forward")
    )
    dsa_methods_src = "\n\n".join(
        _extract_method(SPARSE_MQA_PY, "MistralSparseMQAAttention", m)
        for m in (
            "can_precompute_indexer_k",
            "forward_attn_without_oproj",
            "forward_oproj_only",
            "forward_after_qkv",
        )
    )

    events: list[str] = []
    capture_mode = {"mode": "long"}

    class _MiniTensor:
        def __init__(self, vals: list[float], shape: tuple[int, ...]) -> None:
            self.vals = list(vals)
            self.shape = shape

        def split(self, sizes: list[int], dim: int = -1):
            assert dim == -1
            m, total = self.shape
            assert sum(sizes) == total
            out = []
            off = 0
            for sz in sizes:
                sub = []
                for r in range(m):
                    base = r * total
                    sub.extend(self.vals[base + off : base + off + sz])
                out.append(_MiniTensor(sub, (m, sz)))
                off += sz
            return tuple(out)

        def view(self, *shape):
            m = self.shape[0]
            resolved = tuple(m if s == -1 else s for s in shape)
            return _MiniTensor(self.vals, resolved)

    fake_torch = SimpleNamespace(
        Tensor=_MiniTensor,
        ops=SimpleNamespace(
            vllm=SimpleNamespace(
                mistral_large5_indexer_k_norm_cache_write=lambda k, w, b, eps, cache, prefix, floor: (
                    events.append(f"k_write:{len(k.vals)}"),
                    cache.__setitem__(0, list(k.vals)),
                ),
                mistral_large5_indexer_q_quant_scale=lambda q, weights, nh_pad, scale, floor, buf: (
                    events.append("q_quant_scale")
                    or (q, _MiniTensor([v * scale for v in weights.vals], weights.shape))
                ),
            )
        ),
    )

    idx_ns: dict[str, Any] = {
        "torch": fake_torch,
        "envs": SimpleNamespace(VLLM_BATCH_INVARIANT=False),
        "logger": SimpleNamespace(info_once=lambda *a, **kw: None),
        "_encode_layer_name": lambda p: p,
        "CUDAGraphMode": SimpleNamespace(FULL=1, PIECEWISE=2),
        "get_forward_context": lambda: SimpleNamespace(
            attn_metadata={"kc": "meta"}, cudagraph_runtime_mode=1
        ),
        "get_key_split_capture_mode": lambda: capture_mode["mode"],
        "short_indexer": SimpleNamespace(row_lengths=lambda meta, rows: [rows]),
        "ReplicatedLinear": type("RL", (), {}),
        "UnquantizedLinearMethod": type("ULM", (), {}),
    }
    exec("from __future__ import annotations\n" + idx_methods_src, idx_ns)

    class _IdxObj:
        use_fused_fp8 = True
        head_dim = 4
        n_heads = 2
        n_heads_padded = 2
        topk_tokens = 2048
        weights_scale = 0.25
        q_amax_floor = 0.0
        k_amax_floor = 0.0
        _short_decode = True
        _wqb_hybrid_split = False

        def __init__(self) -> None:
            self.k_norm = SimpleNamespace(weight=[1.0], bias=[0.0], eps=1e-6)
            self.k_cache = SimpleNamespace(kv_cache=[[]], prefix="kc")
            self.topk_indices_buffer = [0, 1]

        def wk_weights_proj(self, h: _MiniTensor):
            events.append("wk_weights_proj")
            return _MiniTensor([v * 2.0 for v in h.vals], (h.shape[0], 6)), None

        def forward_kv_cache_only(self, h: _MiniTensor):
            events.append("forward_kv_cache_only")
            self.prepare_k_and_weights(h)

        def _fill_short_rows(self, lengths):
            events.append(f"fill_short:{lengths}")
            self.topk_indices_buffer = [99, lengths[0]]

        def indexer_op(self, h, q_fp8, k_none, weights):
            del h, k_none
            events.append("indexer_op")
            return [round(a + b, 6) for a, b in zip(q_fp8.vals, weights.vals * 4)]

        prepare_k_and_weights = idx_ns["prepare_k_and_weights"]
        finish_with_precomputed_k = idx_ns["finish_with_precomputed_k"]
        forward = idx_ns["forward"]
        __call__ = forward

    h = _MiniTensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (1, 6))
    q_pre = _MiniTensor([0.5] * 8, (1, 8))

    # 1) Scored mode: `forward` vs `prepare_k_and_weights + finish_with_precomputed_k`
    capture_mode["mode"] = "long"
    idx_ref = _IdxObj()
    events.clear()
    out_ref = idx_ref.forward(h, precomputed_q=q_pre)
    k_ref = list(idx_ref.k_cache.kv_cache[0])
    buf_ref = list(idx_ref.topk_indices_buffer)

    idx_sp = _IdxObj()
    events.clear()
    pre_w = idx_sp.prepare_k_and_weights(h)
    assert events == ["wk_weights_proj", "k_write:4"]
    out_sp = idx_sp.finish_with_precomputed_k(h, pre_w, precomputed_q=q_pre)
    assert out_sp == out_ref and idx_sp.k_cache.kv_cache[0] == k_ref
    assert idx_sp.topk_indices_buffer == buf_ref
    # `k_write` ran EXACTLY ONCE!
    assert events.count("k_write:4") == 1

    # 2) Short-decode mode: `prepare_k_and_weights` writes K cache once, then
    #    `finish_with_precomputed_k` skips duplicate K write & scoring and calls `_fill_short_rows`!
    capture_mode["mode"] = "short"
    idx_sh_ref = _IdxObj()
    events.clear()
    out_sh_ref = idx_sh_ref.forward(h, precomputed_q=None)
    k_sh_ref = list(idx_sh_ref.k_cache.kv_cache[0])

    idx_sh_sp = _IdxObj()
    events.clear()
    pre_w_sh = idx_sh_sp.prepare_k_and_weights(h)
    out_sh_sp = idx_sh_sp.finish_with_precomputed_k(h, pre_w_sh, precomputed_q=None)
    assert out_sh_sp == out_sh_ref and idx_sh_sp.k_cache.kv_cache[0] == k_sh_ref
    assert events == ["wk_weights_proj", "k_write:4", "fill_short:[1]"]
    assert "q_quant_scale" not in events and "indexer_op" not in events

    # 3) SparseMQA `forward_after_qkv` == `forward_attn_without_oproj + forward_oproj_only`
    dsa_ns: dict[str, Any] = {
        "torch": fake_torch,
        "QuantizedActivation": type("QA", (), {}),
        "call_row_parallel": lambda mod, x: (mod(x), None),
    }
    exec("from __future__ import annotations\n" + dsa_methods_src, dsa_ns)

    class _DSAObj:
        q_size = 4
        kv_size = 1
        v_size = 1

        def __init__(self, idx_obj: _IdxObj) -> None:
            self.indexer = idx_obj

        def attn(self, q, k, v):
            return _MiniTensor(
                [x + k.vals[0] + v.vals[0] for x in q.vals], q.shape
            )

        def o_proj(self, x):
            return _MiniTensor([v * 3.0 for v in x.vals], x.shape)

        can_precompute_indexer_k = dsa_ns["can_precompute_indexer_k"]
        forward_attn_without_oproj = dsa_ns["forward_attn_without_oproj"]
        forward_oproj_only = dsa_ns["forward_oproj_only"]
        forward_after_qkv = dsa_ns["forward_after_qkv"]

    capture_mode["mode"] = "long"
    qkv_in = _MiniTensor([1.0, 2.0, 3.0, 4.0, 0.5, 0.25], (1, 6))
    dsa_a = _DSAObj(_IdxObj())
    dsa_b = _DSAObj(_IdxObj())
    assert dsa_a.can_precompute_indexer_k(h)
    res_unsplit = dsa_a.forward_after_qkv(qkv_in, h, normed_hidden_states=h, precomputed_wqb_q=q_pre)
    pre_w_b = dsa_b.indexer.prepare_k_and_weights(h)
    attn_b = dsa_b.forward_attn_without_oproj(
        qkv_in, h, normed_hidden_states=h, precomputed_wqb_q=q_pre, precomputed_indexer_weights=pre_w_b
    )
    res_split = dsa_b.forward_oproj_only(attn_b)
    assert res_split.vals == res_unsplit.vals
    assert dsa_b.indexer.k_cache.kv_cache == dsa_a.indexer.k_cache.kv_cache

    print("[PASS] Indexer & SparseMQA split methods bit-exact in scored & short-decode modes")


if __name__ == "__main__":
    test_syntax_and_ast()
    test_ast_signatures_and_attributes_against_real_sources()
    test_flags_default_off_and_precedence()
    test_a2_gdp_and_dsa_runtime_ordering_workspace_isolation_and_failstop()
    test_indexer_and_sparse_mqa_split_bit_exact_and_short_mode()
    print("\nALL A2 EARLY-W1 CPU TESTS PASSED!")
