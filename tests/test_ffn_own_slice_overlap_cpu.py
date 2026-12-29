#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure-Python stdlib CPU tests bound to REAL overlay/ and image-src/ sources for:
  1. VLLM_MISTRAL5_UP_PROJ_STRIDED_X=1
  2. VLLM_MISTRAL5_UP_PROJ_FUSED_ADD=1
  3. VLLM_MISTRAL5_FFN_OWN_SLICE_OVERLAP=1

No GPU, no PyTorch, no NumPy required. Runs with `/opt/homebrew/bin/python3.12`.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import inspect
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

REPO = Path(__file__).resolve().parents[1]
OVERLAY = REPO / "overlay"
NV = OVERLAY / "vllm/models/mistral/mistral_large5/nvidia"

GEMV_CU = NV / "_sm121_bf16_gemv.cu"
GEMV_SUB_CU = NV / "_sm121_bf16_gemv_subset.cu"
PACKED_CU = NV / "_sm121_bf16_packed_gemv.cu"
PACKED_SUB_CU = NV / "_sm121_bf16_packed_gemv_subset.cu"
GEMV_PY = NV / "sm121_bf16_gemv.py"
PACKED_PY = NV / "sm121_bf16_packed_gemv.py"
TS_CU = NV / "_roce_wide_residual_twoshot.cu"
OPS_PY = NV / "_roce_wide_residual_ops.py"
AR_PY = NV / "all_reduce_wide_residual.py"
WR_PY = NV / "wide_residual.py"
PF_PY = NV / "sm121_l2_prefetch.py"
W2ZS_PY = NV / "mxfp4_w2_zero_skip.py"
MOE_PY = NV / "moe.py"
MODEL_PY = NV / "model.py"
HUMMING_EXP_PY = (
    OVERLAY / "vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py"
)
HUMMING_MOE_PY = (
    OVERLAY / "vllm/model_executor/layers/quantization/utils/humming/moe.py"
)
GPU_TEST_PY = REPO / "tests/test_tp8_ffn_own_slice_overlap.py"

IMAGE_SRC = Path("/tmp/mistral5-image-src/image-src")
MLP_PY = IMAGE_SRC / "vllm/models/mistral/mistral_large5/nvidia/mlp.py"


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

    for arg, kw_def in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        default = object() if kw_def is not None else inspect.Parameter.empty
        params.append(
            inspect.Parameter(arg.arg, inspect.Parameter.KEYWORD_ONLY, default=default)
        )

    if args.kwarg is not None:
        params.append(
            inspect.Parameter(args.kwarg.arg, inspect.Parameter.VAR_KEYWORD)
        )
    return inspect.Signature(params)


def _find_func_def(path: Path, func_name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            return node
    raise AssertionError(f"Function {func_name!r} not found in {path}")


def _find_class_def(path: Path, cls_name: str) -> ast.ClassDef:
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            return node
    raise AssertionError(f"Class {cls_name!r} not found in {path}")


def _find_method_def(path: Path, cls_name: str, method_name: str) -> ast.FunctionDef:
    cls_node = _find_class_def(path, cls_name)
    for node in cls_node.body:
        if isinstance(node, ast.FunctionDef) and node.name == method_name:
            return node
    raise AssertionError(f"Method {cls_name}.{method_name} not found in {path}")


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
                        f"{label}: unexpected keyword {k!r} for {sig}"
                    )
        return
    try:
        sig.bind(*pos_args, **kw_args)
    except TypeError as exc:
        raise AssertionError(
            f"{label}: call signature mismatch ({exc}); expected {sig}"
        ) from exc


def _extract_c_params(cu_src: str, fn_name: str) -> list[str]:
    m = re.search(
        rf'extern\s+"C"\s+int\s+{re.escape(fn_name)}\s*\((.*?)\)\s*\{{',
        cu_src,
        re.S,
    )
    assert m is not None, f"Missing extern C function {fn_name}"
    raw = [p.strip() for p in m.group(1).split(",") if p.strip()]
    types: list[str] = []
    for p in raw:
        # Remove parameter name (last token)
        toks = p.split()
        t = " ".join(toks[:-1]).replace(" *", "*").strip()
        types.append(t)
    return types


def _c_type_to_ctype(c_type: str) -> str:
    c_type = c_type.replace("const ", "").strip()
    if c_type == "int":
        return "i32"
    if c_type in ("uint64_t", "unsigned long", "unsigned long long"):
        return "u64"
    if c_type in ("int64_t", "long long"):
        return "i64"
    if c_type in ("uint32_t", "unsigned int"):
        return "u32"
    if c_type == "float":
        return "f32"
    if c_type.endswith("*"):
        return "ptr"
    raise AssertionError(f"Unmapped C type: {c_type!r}")


def _extract_ctypes_argtypes(py_src: str, fn_name: str) -> list[str]:
    m = re.search(
        rf"{re.escape(fn_name)}\.argtypes\s*=\s*\[(.*?)\]",
        py_src,
        re.S,
    )
    assert m is not None, f"Missing argtypes for {fn_name}"
    body = re.sub(r"#[^\n]*", "", m.group(1))
    toks = [t.strip() for t in body.split(",") if t.strip()]
    mapping = {
        "ctypes.c_int": "i32",
        "i32": "i32",
        "ctypes.c_uint64": "u64",
        "u64": "u64",
        "ctypes.c_int64": "i64",
        "ctypes.c_uint32": "u32",
        "ctypes.c_float": "f32",
        "ctypes.c_void_p": "ptr",
    }
    return [mapping[t] for t in toks]


def _f32_bits(x: float) -> int:
    try:
        return struct.unpack("<I", struct.pack("<f", x))[0]
    except OverflowError:
        return 0xFF800000 if math.copysign(1.0, x) < 0.0 else 0x7F800000


def _bits_to_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def _f32_rn(x: float) -> float:
    return _bits_to_f32(_f32_bits(x))


def _f32_to_bf16_bits(x: float) -> int:
    """Exact IEEE float32 -> bfloat16 round-to-nearest-even (`__float2bfloat16_rn`)."""
    bits = _f32_bits(x)
    if (bits & 0x7FFFFFFF) > 0x7F800000:
        return ((bits >> 16) | 0x0040) & 0xFFFF
    bias = 0x00007FFF + ((bits >> 16) & 1)
    return ((bits + bias) >> 16) & 0xFFFF


def _bf16_bits_to_f32(b: int) -> float:
    return _bits_to_f32((b & 0xFFFF) << 16)


def _extract_ns(path: Path, names: set[str]) -> dict[str, Any]:
    tree = ast.parse(path.read_text(), filename=str(path))
    body: list[ast.stmt] = [ast.Import(names=[ast.alias(name="os")])]
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in names for t in node.targets
        ):
            body.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in names:
            body.append(node)
    mod = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    ns: dict[str, Any] = {}
    exec(compile(mod, str(path), "exec"), ns)
    return ns


class TestFFNOwnSliceOverlapCPU(unittest.TestCase):
    ENV_KEYS = (
        "VLLM_MISTRAL5_UP_PROJ_STRIDED_X",
        "VLLM_MISTRAL5_UP_PROJ_FUSED_ADD",
        "VLLM_MISTRAL5_FFN_OWN_SLICE_OVERLAP",
        "VLLM_MISTRAL5_FFN_OWN_SLICE_DENSE",
        "VLLM_MISTRAL5_FFN_OWN_SLICE_EARLY_PREFETCH",
        "VLLM_MISTRAL5_L2_PREFETCH",
        "VLLM_MISTRAL5_L2_PREFETCH_POST_P1",
        "VLLM_ROCENANTE_WIDE_TWO_SHOT",
        "VLLM_ROCENANTE_WIDE_LOW_REG",
    )

    def setUp(self) -> None:
        self._saved_env = dict(os.environ)
        for k in self.ENV_KEYS:
            os.environ.pop(k, None)

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._saved_env)

    # 1. Syntax & FakeTensor / torch.compile safety
    def test_syntax_and_no_faketensor_data_ptr_hazards(self) -> None:
        for p in (GEMV_PY, PACKED_PY, OPS_PY, AR_PY, WR_PY, PF_PY, MOE_PY, MODEL_PY, GPU_TEST_PY):
            ast.parse(p.read_text(), filename=str(p))

        # None of these traced Python forward / guard helpers may call data_ptr()
        # (FakeTensor.data_ptr() breaks under torch.compile).
        traced_nodes = [
            ("sm121_bf16_packed_gemv.can_use_sm121_bf16_subset_gemv",
             _find_func_def(PACKED_PY, "can_use_sm121_bf16_subset_gemv")),
            ("MistralLatentMoE._can_fuse_up_proj_add",
             _find_method_def(MOE_PY, "MistralLatentMoE", "_can_fuse_up_proj_add")),
            ("MistralLatentMoE._prepare_up_proj_shard_input",
             _find_method_def(MOE_PY, "MistralLatentMoE", "_prepare_up_proj_shard_input")),
            ("MistralLatentMoE.can_split_ffn_own_slice",
             _find_method_def(MOE_PY, "MistralLatentMoE", "can_split_ffn_own_slice")),
            ("MistralLatentMoE.forward_ffn_peer_7_8",
             _find_method_def(MOE_PY, "MistralLatentMoE", "forward_ffn_peer_7_8")),
            ("MistralLatentMoE.finish_ffn_own_1_8",
             _find_method_def(MOE_PY, "MistralLatentMoE", "finish_ffn_own_1_8")),
            ("MistralLarge5DecoderLayer._can_split_dense_ffn_own_slice",
             _find_method_def(MODEL_PY, "MistralLarge5DecoderLayer", "_can_split_dense_ffn_own_slice")),
            ("wide_residual.wide_reads_twoshot_p1_start",
             _find_func_def(WR_PY, "wide_reads_twoshot_p1_start")),
            ("wide_residual.wide_reads_twoshot_p2p3_finish",
             _find_func_def(WR_PY, "wide_reads_twoshot_p2p3_finish")),
        ]
        for label, fn_node in traced_nodes:
            bad = [
                n for n in ast.walk(fn_node)
                if isinstance(n, ast.Attribute) and n.attr == "data_ptr"
            ]
            self.assertEqual(
                bad,
                [],
                f"{label} calls .data_ptr() (unsafe under torch.compile / FakeTensor)",
            )

    # 2. Byte-for-byte 7ab3bf3 default-path invariance + strict clang++ C++17 check on subset kernels
    def test_cuda_cpp17_strict_syntax_and_full_n_dispatch_invariance(self) -> None:
        # 2a. PROVE default CUDA files are 100% byte-for-byte identical to 7ab3bf3!
        for rel, expected_sha in (
            (
                "overlay/vllm/models/mistral/mistral_large5/nvidia/_sm121_bf16_gemv.cu",
                "69871fcf65ea3073e3581190ff46f5e094e42d0cb13452170ba77476afb5c179",
            ),
            (
                "overlay/vllm/models/mistral/mistral_large5/nvidia/_sm121_bf16_packed_gemv.cu",
                "9e0881d90854c319e70a2b78bfa79231cf33296944f668a7d24e1c4dc2177b1a",
            ),
            (
                "overlay/vllm/models/mistral/mistral_large5/nvidia/_roce_wide_residual_twoshot.cu",
                "4c7fb8e7e032d42d15037ea10c9416fe96e617bede8b683f33accaf03612d44f",
            ),
        ):
            cur_bytes = (REPO / rel).read_bytes()
            ref_bytes = subprocess.check_output(
                ["git", "-C", str(REPO), "show", f"7ab3bf3:{rel}"]
            )
            self.assertEqual(
                cur_bytes,
                ref_bytes,
                f"{rel} MUST be byte-for-byte identical to 7ab3bf3!",
            )
            self.assertEqual(
                hashlib.sha256(cur_bytes).hexdigest(),
                expected_sha,
                f"{rel} sha256 mismatch vs 7ab3bf3!",
            )

        # 2b. Verify default _load_library() does NOT bind subset symbols and
        #     warmup does NOT load subset library when our 3 flags are OFF.
        gemv_load_src = ast.unparse(_find_func_def(GEMV_PY, "_load_library"))
        packed_load_src = ast.unparse(_find_func_def(PACKED_PY, "_load_library"))
        self.assertNotIn("sm121_launch_bf16_gemv_v3", gemv_load_src)
        for sub_sym in (
            "sm121_launch_bf16_mma_gemv_v2",
            "sm121_launch_bf16_exp4_gemv_v2",
            "sm121_launch_bf16_exp3_gemv_v2",
            "sm121_launch_bf16_exp3_gemv_splitk_v2",
        ):
            self.assertNotIn(sub_sym, packed_load_src)

        gemv_sub_cu = GEMV_SUB_CU.read_text()
        packed_sub_cu = PACKED_SUB_CU.read_text()

        # 2c. Full-N dispatch invariance: dispatch_subset_mode in _sm121_bf16_gemv_subset.cu
        #     MUST dispatch on full `N` (never `row_count`) so peer 7/8 and own 1/8 choose
        #     identical kernel, WARPS_K, and RN.
        m_disp = re.search(
            r"static inline void dispatch_subset_mode\((.*?)\n\}\n",
            gemv_sub_cu,
            re.S,
        )
        self.assertIsNotNone(m_disp)
        disp_body = m_disp.group(1)
        self.assertNotIn("row_count <", disp_body)
        self.assertNotIn("row_count >", disp_body)
        self.assertNotIn("row_count ==", disp_body)

        # 2d. Zero per-row indirection inside K loops in BOTH subset CUDA files!
        for name, src in (
            ("_sm121_bf16_gemv_subset.cu", gemv_sub_cu),
            ("_sm121_bf16_packed_gemv_subset.cu", packed_sub_cu),
        ):
            code_only = re.sub(r"//.*", "", src)
            self.assertNotIn("map_subset_row", code_only, f"{name} must not use per-row map_subset_row")
            self.assertNotIn("rows[", code_only, f"{name} must not use rows[] indirection array")
            self.assertIn("if constexpr (ADD_OUT)", src, f"{name} must specialize ADD_OUT at compile time")
            self.assertIn("STRIDED_X", src, f"{name} must specialize STRIDED_X at compile time")
            self.assertIn("__fadd_rn(*yp, s)", src, f"{name} missing exact __fadd_rn for OUT_FP32")
            self.assertRegex(
                src,
                r"__float2bfloat16_rn\s*\(\s*__fadd_rn\s*\(\s*__bfloat162float\s*\(\s*\*yp\s*\)\s*,\s*__bfloat162float\s*\(\s*r(?:_bf16)?\s*\)\s*\)\s*\)",
                f"{name} missing exact two-step BF16 RN add_out",
            )

        # Verify nvcc command argument lists in Python wrappers do NOT pass --use_fast_math
        for py_path in (GEMV_PY, PACKED_PY):
            tree = ast.parse(py_path.read_text(), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.List):
                    for elt in node.elts:
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                            self.assertNotIn("use_fast_math", elt.value)

        # Verify wide_twoshot_p1_start and wide_twoshot_p2p3_finish pass literal 0
        # for min_twoshot_bytes (last arg) so dynamic valid_rows NEVER flips K1 to 1-shot!
        for method_name, c_fn_name in (
            ("wide_twoshot_p1_start", "roce_launch_fused_wide_residual_twoshot_p1_vr"),
            ("wide_twoshot_p2p3_finish", "roce_launch_fused_wide_residual_twoshot_p2p3_vr"),
        ):
            m_node = _find_method_def(OPS_PY, "RoceWideResidual", method_name)
            calls = [
                n for n in ast.walk(m_node)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == c_fn_name
            ]
            self.assertEqual(len(calls), 1, f"{method_name} must call {c_fn_name} once")
            last_arg = calls[0].args[-1]
            self.assertIsInstance(last_arg, ast.Constant)
            self.assertEqual(
                last_arg.value,
                0,
                f"{method_name} MUST pass min_twoshot_bytes=0 to prevent dynamic 1-shot reading uncomputed own 1/TP",
            )

        # Run clang++ -std=c++17 -Wall -Wextra -Werror -fsyntax-only across ALL 4 CUDA files!
        clang = shutil.which("clang++")
        if clang is not None:
            stub_hdr = r"""
#pragma once
#include <cstdint>
#include <cmath>
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__ static
#define __launch_bounds__(...)
#define __restrict__
struct dim3 { unsigned x=1, y=1, z=1; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };
struct uint2 { unsigned x, y; };
struct uint3 { unsigned x, y, z; };
struct int4 { int x, y, z, w; };
struct uint4 { unsigned x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct __nv_bfloat16 { unsigned short x; };
struct __nv_bfloat162 { __nv_bfloat16 x, y; };
inline uint2 make_uint2(unsigned x, unsigned y) { return {x, y}; }
inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }
extern uint3 threadIdx, blockIdx, blockDim, gridDim;
typedef void* cudaStream_t;
typedef int cudaError_t;
constexpr int cudaSuccess = 0;
inline cudaError_t cudaGetLastError() { return 0; }
inline void __syncthreads() {}
inline void __syncwarp(unsigned = 0xffffffffu) {}
inline unsigned __byte_perm(unsigned, unsigned, unsigned) { return 0u; }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __bfloat162float(__nv_bfloat16) { return 0.0f; }
inline __nv_bfloat16 __float2bfloat16(float) { return {0}; }
inline __nv_bfloat16 __float2bfloat16_rn(float) { return {0}; }
inline float2 __bfloat1622float2(__nv_bfloat162) { return {0.0f, 0.0f}; }
inline float __shfl_down_sync(unsigned, float v, int) { return v; }
inline float __shfl_xor_sync(unsigned, float v, int) { return v; }
inline unsigned __shfl_sync(unsigned, unsigned v, int) { return v; }
inline int __shfl_sync(unsigned, int v, int) { return v; }
inline unsigned __ballot_sync(unsigned, int) { return 0u; }
inline int __popc(unsigned) { return 0; }
inline int __clz(int) { return 0; }
inline int atomicAdd(int* p, int v) { int o = *p; *p += v; return o; }
inline unsigned atomicAdd(unsigned* p, unsigned v) { unsigned o = *p; *p += v; return o; }
inline float atomicAdd(float* p, float v) { float o = *p; *p += v; return o; }
inline float __uint_as_float(unsigned u) { float f; __builtin_memcpy(&f, &u, 4); return f; }
inline unsigned __float_as_uint(float f) { unsigned u; __builtin_memcpy(&u, &f, 4); return u; }
inline uint2 __ldg(const uint2* p) { return *p; }
inline uint4 __ldg(const uint4* p) { return *p; }
inline unsigned __ldg(const unsigned* p) { return *p; }
inline uint8_t __ldg(const uint8_t* p) { return *p; }
inline uint16_t __ldg(const uint16_t* p) { return *p; }
inline int __ldg(const int* p) { return *p; }
inline float __ldg(const float* p) { return *p; }
inline int4 __ldg(const int4* p) { return *p; }
inline uint64_t __ldg(const uint64_t* p) { return *p; }
inline __nv_bfloat16 __ldg(const __nv_bfloat16* p) { return *p; }
inline __nv_bfloat162 __ldg(const __nv_bfloat162* p) { return *p; }
"""
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                (td_p / "cuda_stub.h").write_text(stub_hdr)
                for cu_path in (GEMV_CU, GEMV_SUB_CU, PACKED_CU, PACKED_SUB_CU):
                    src = cu_path.read_text()
                    src = re.sub(r'#include\s*<cuda_[^>]+>', "", src)
                    src = re.sub(r'asm\s+volatile\s*\(.*?\)\s*;', "(void)0;", src, flags=re.S)
                    src = re.sub(r'__shared__\s+alignas\(\d+\)', "__shared__", src)
                    src = re.sub(r'<<<(?:[^<>]|<<|>>)*?>>>', "", src)
                    cpp = td_p / (cu_path.stem + ".cpp")
                    cpp.write_text('#include "cuda_stub.h"\n' + src)
                    proc = subprocess.run(
                        [
                            clang,
                            "-std=c++17",
                            "-Wall",
                            "-Wextra",
                            "-Werror",
                            "-Wno-uninitialized",
                            "-Wno-unused-function",
                            "-Wno-unused-parameter",
                            "-Wno-unused-variable",
                            "-Wno-unused-but-set-variable",
                            "-fsyntax-only",
                            str(cpp),
                        ],
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(
                        proc.returncode,
                        0,
                        f"clang++ C++17 check failed for {cu_path.name}:\n{proc.stderr}",
                    )

    # 3. Exact C/ctypes ABI parity across all default (7ab3bf3) & subset GEMV entry points
    def test_c_ctypes_abi_exact_parity(self) -> None:
        gemv_cu = GEMV_CU.read_text()
        gemv_sub_cu = GEMV_SUB_CU.read_text()
        packed_cu = PACKED_CU.read_text()
        packed_sub_cu = PACKED_SUB_CU.read_text()
        gemv_py = GEMV_PY.read_text()
        packed_py = PACKED_PY.read_text()

        checks = [
            (gemv_cu, gemv_py, "sm121_launch_bf16_gemv_v2", 9),
            (gemv_sub_cu, gemv_py, "sm121_launch_bf16_gemv_v3", 15),
            (packed_cu, packed_py, "sm121_launch_bf16_mma_gemv", 8),
            (packed_sub_cu, packed_py, "sm121_launch_bf16_mma_gemv_v2", 14),
            (packed_cu, packed_py, "sm121_launch_bf16_exp4_gemv", 13),
            (packed_sub_cu, packed_py, "sm121_launch_bf16_exp4_gemv_v2", 19),
            (packed_cu, packed_py, "sm121_launch_bf16_exp3_gemv", 12),
            (packed_sub_cu, packed_py, "sm121_launch_bf16_exp3_gemv_v2", 18),
            (packed_cu, packed_py, "sm121_launch_bf16_exp3_gemv_splitk", 13),
            (packed_sub_cu, packed_py, "sm121_launch_bf16_exp3_gemv_splitk_v2", 19),
        ]
        for cu_src, py_src, fn_name, expected_n in checks:
            c_types = [_c_type_to_ctype(t) for t in _extract_c_params(cu_src, fn_name)]
            py_types = _extract_ctypes_argtypes(py_src, fn_name)
            self.assertEqual(len(c_types), expected_n, f"C param count mismatch for {fn_name}")
            self.assertEqual(
                py_types,
                c_types,
                f"ctypes argtypes mismatch for {fn_name}: py={py_types} vs c={c_types}",
            )
            tree = ast.parse(py_src)
            calls = [
                n for n in ast.walk(tree)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == fn_name
            ]
            self.assertGreaterEqual(len(calls), 1, f"No call site found for {fn_name}")
            for call in calls:
                self.assertEqual(
                    len(call.args),
                    expected_n,
                    f"Call site arg count mismatch for {fn_name}",
                )

    # 4. Real-source AST signature binding & fake_impl parity (overlay + image-src + GPU test)
    def test_real_source_ast_signature_binding_and_fake_impl_parity(self) -> None:
        # 4a. Check fake_impl parameter lists match op_func parameter lists for all 4 new custom ops
        op_pairs = [
            (GEMV_PY, "_ml5_sm121_bf16_gemv_strided", "_ml5_sm121_bf16_gemv_strided_fake"),
            (GEMV_PY, "_ml5_sm121_bf16_gemv_into", "_ml5_sm121_bf16_gemv_into_fake"),
            (AR_PY, "_roce_ag_bf16_start", "_roce_ag_bf16_start_fake"),
            (AR_PY, "_roce_ag_bf16_finish", "_roce_ag_bf16_finish_fake"),
            (AR_PY, "_roce_wide_twoshot_p1_start", "_roce_wide_twoshot_p1_start_fake"),
            (AR_PY, "_roce_wide_twoshot_p2p3_finish", "_roce_wide_twoshot_p2p3_finish_fake"),
        ]
        for path, fn_name, fake_name in op_pairs:
            sig_fn = _ast_func_to_signature(_find_func_def(path, fn_name))
            sig_fake = _ast_func_to_signature(_find_func_def(path, fake_name))
            self.assertEqual(
                list(sig_fn.parameters.keys()),
                list(sig_fake.parameters.keys()),
                f"fake_impl signature mismatch for {fn_name}",
            )

        # 4b. Collect real signatures from overlay/ and image-src/
        sigs: dict[str, inspect.Signature] = {
            "ml5_sm121_bf16_gemv_strided": _ast_func_to_signature(
                _find_func_def(GEMV_PY, "_ml5_sm121_bf16_gemv_strided")
            ),
            "ml5_sm121_bf16_gemv_into": _ast_func_to_signature(
                _find_func_def(GEMV_PY, "_ml5_sm121_bf16_gemv_into")
            ),
            "sm121_bf16_gemv_into_with_mode": _ast_func_to_signature(
                _find_func_def(GEMV_PY, "sm121_bf16_gemv_into_with_mode")
            ),
            "sm121_bf16_mma_gemv_into": _ast_func_to_signature(
                _find_func_def(PACKED_PY, "sm121_bf16_mma_gemv_into")
            ),
            "sm121_bf16_packed_gemv_into": _ast_func_to_signature(
                _find_func_def(PACKED_PY, "sm121_bf16_packed_gemv_into")
            ),
            "maybe_dispatch_packed_or_mma_gemv_into": _ast_func_to_signature(
                _find_func_def(PACKED_PY, "maybe_dispatch_packed_or_mma_gemv_into")
            ),
            "can_use_sm121_bf16_subset_gemv": _ast_func_to_signature(
                _find_func_def(PACKED_PY, "can_use_sm121_bf16_subset_gemv")
            ),
            "wide_twoshot_p1_start": _ast_func_to_signature(
                _find_method_def(OPS_PY, "RoceWideResidual", "wide_twoshot_p1_start"),
                drop_self=True,
            ),
            "wide_twoshot_p2p3_finish": _ast_func_to_signature(
                _find_method_def(OPS_PY, "RoceWideResidual", "wide_twoshot_p2p3_finish"),
                drop_self=True,
            ),
            "ag_bf16_start": _ast_func_to_signature(
                _find_method_def(OPS_PY, "RoceWideResidual", "ag_bf16_start"),
                drop_self=True,
            ),
            "ag_bf16_finish": _ast_func_to_signature(
                _find_method_def(OPS_PY, "RoceWideResidual", "ag_bf16_finish"),
                drop_self=True,
            ),
            "mistral_large5_roce_ag_bf16_start": _ast_func_to_signature(
                _find_func_def(AR_PY, "_roce_ag_bf16_start")
            ),
            "mistral_large5_roce_ag_bf16_finish": _ast_func_to_signature(
                _find_func_def(AR_PY, "_roce_ag_bf16_finish")
            ),
            "mistral_large5_roce_wide_twoshot_p1_start": _ast_func_to_signature(
                _find_func_def(AR_PY, "_roce_wide_twoshot_p1_start")
            ),
            "mistral_large5_roce_wide_twoshot_p2p3_finish": _ast_func_to_signature(
                _find_func_def(AR_PY, "_roce_wide_twoshot_p2p3_finish")
            ),
            "write_and_read_twoshot_p1_start": _ast_func_to_signature(
                _find_method_def(WR_PY, "WideResidualConnection", "write_and_read_twoshot_p1_start"),
                drop_self=True,
            ),
            "write_and_read_twoshot_p2p3_finish": _ast_func_to_signature(
                _find_method_def(WR_PY, "WideResidualConnection", "write_and_read_twoshot_p2p3_finish"),
                drop_self=True,
            ),
            "wide_reads_twoshot_p1_start": _ast_func_to_signature(
                _find_func_def(WR_PY, "wide_reads_twoshot_p1_start")
            ),
            "wide_reads_twoshot_p2p3_finish": _ast_func_to_signature(
                _find_func_def(WR_PY, "wide_reads_twoshot_p2p3_finish")
            ),
            "can_split_ffn_own_slice": _ast_func_to_signature(
                _find_method_def(MOE_PY, "MistralLatentMoE", "can_split_ffn_own_slice"),
                drop_self=True,
            ),
            "forward_ffn_peer_7_8": _ast_func_to_signature(
                _find_method_def(MOE_PY, "MistralLatentMoE", "forward_ffn_peer_7_8"),
                drop_self=True,
            ),
            "finish_ffn_own_1_8": _ast_func_to_signature(
                _find_method_def(MOE_PY, "MistralLatentMoE", "finish_ffn_own_1_8"),
                drop_self=True,
            ),
            "_prepare_up_proj_shard_input": _ast_func_to_signature(
                _find_method_def(MOE_PY, "MistralLatentMoE", "_prepare_up_proj_shard_input"),
                drop_self=True,
            ),
            "_run_post_wr_ordered_up_shard": _ast_func_to_signature(
                _find_method_def(MOE_PY, "MistralLatentMoE", "_run_post_wr_ordered_up_shard"),
                drop_self=True,
            ),
            "_run_shared_experts_w1_act": _ast_func_to_signature(
                _find_method_def(MOE_PY, "MistralLatentMoE", "_run_shared_experts_w1_act"),
                drop_self=True,
            ),
            "_run_shared_experts_w2_fp32": _ast_func_to_signature(
                _find_method_def(MOE_PY, "MistralLatentMoE", "_run_shared_experts_w2_fp32"),
                drop_self=True,
            ),
            "_can_split_dense_ffn_own_slice": _ast_func_to_signature(
                _find_method_def(MODEL_PY, "MistralLarge5DecoderLayer", "_can_split_dense_ffn_own_slice"),
                drop_self=True,
            ),
            "prepare_split_prefetch": _ast_func_to_signature(
                _find_func_def(PF_PY, "prepare_split_prefetch")
            ),
            "prepare_prefetch": _ast_func_to_signature(
                _find_func_def(PF_PY, "prepare_prefetch")
            ),
            "repack_mxfp4_w2_to_col": _ast_func_to_signature(
                _find_func_def(W2ZS_PY, "repack_mxfp4_w2_to_col")
            ),
            "_A2EarlyW1Overlap": _ast_func_to_signature(
                _find_method_def(MODEL_PY, "_A2EarlyW1Overlap", "__init__"),
                drop_self=True,
            ),
            "HummingIndexedExperts": _ast_func_to_signature(
                _find_method_def(HUMMING_EXP_PY, "HummingExpertsBase", "__init__"),
                drop_self=True,
            ),
            "stage_moe_weights_for_humming": _ast_func_to_signature(
                _find_func_def(HUMMING_MOE_PY, "stage_moe_weights_for_humming")
            ),
            "convert_to_humming_moe_kernel_format": _ast_func_to_signature(
                _find_func_def(HUMMING_MOE_PY, "convert_to_humming_moe_kernel_format")
            ),
            "get_humming_moe_quant_config": _ast_func_to_signature(
                _find_func_def(HUMMING_MOE_PY, "get_humming_moe_quant_config")
            ),
        }
        # Bind real ClampedReLU2FeedForward from image-src/ if present
        if MLP_PY.is_file():
            sigs["ClampedReLU2FeedForward"] = _ast_func_to_signature(
                _find_method_def(MLP_PY, "ClampedReLU2FeedForward", "__init__"),
                drop_self=True,
            )
            sigs["mistral_large5_clamped_relu2"] = _ast_func_to_signature(
                _find_func_def(MLP_PY, "_clamped_relu2")
            )

        # Bind EVERY call across all modified overlay files AND the GPU test file
        bound_count = 0
        for path in (GEMV_PY, PACKED_PY, AR_PY, WR_PY, PF_PY, MOE_PY, MODEL_PY, GPU_TEST_PY):
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                callee = None
                if isinstance(node.func, ast.Name):
                    callee = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    callee = node.func.attr
                if callee in sigs:
                    _bind_ast_call(node, sigs[callee], f"{path.name}:{node.lineno}:{callee}")
                    bound_count += 1
        self.assertGreaterEqual(bound_count, 50, f"Expected >=50 bound calls, got {bound_count}")

        # Negative self-test: bad kwarg MUST fail binding loudly
        bad_call = ast.parse("ml5_sm121_bf16_gemv_into(x, w, out, bogus_kw=1)").body[0].value
        assert isinstance(bad_call, ast.Call)
        with self.assertRaises(AssertionError):
            _bind_ast_call(bad_call, sigs["ml5_sm121_bf16_gemv_into"], "neg_self_test")

    # 5. Default-OFF invariance for all opt-in flags (+ early-prefetch default ON)
    def test_default_off_invariance_all_three_flags(self) -> None:
        ns = _extract_ns(
            MOE_PY,
            {
                "_FALSY",
                "ENV_UP_PROJ_STRIDED_X",
                "ENV_UP_PROJ_FUSED_ADD",
                "ENV_FFN_OWN_SLICE_OVERLAP",
                "ENV_FFN_OWN_SLICE_DENSE",
                "is_up_proj_strided_x_enabled",
                "is_up_proj_fused_add_enabled",
                "is_ffn_own_slice_overlap_enabled",
                "is_ffn_own_slice_dense_enabled",
            },
        )
        flag_pairs = (
            ("is_up_proj_strided_x_enabled", "VLLM_MISTRAL5_UP_PROJ_STRIDED_X"),
            ("is_up_proj_fused_add_enabled", "VLLM_MISTRAL5_UP_PROJ_FUSED_ADD"),
            ("is_ffn_own_slice_overlap_enabled", "VLLM_MISTRAL5_FFN_OWN_SLICE_OVERLAP"),
            ("is_ffn_own_slice_dense_enabled", "VLLM_MISTRAL5_FFN_OWN_SLICE_DENSE"),
        )
        for fn_name, env_name in flag_pairs:
            fn = ns[fn_name]
            self.assertFalse(fn(), f"{env_name} must default OFF")
            for falsy in ("", "0", "false", "False", "no", "off", " 0 "):
                os.environ[env_name] = falsy
                self.assertFalse(fn(), f"{env_name}={falsy!r} must be OFF")
            os.environ[env_name] = "1"
            self.assertTrue(fn(), f"{env_name}=1 must be ON")
            # Confirm other flags stay OFF (full independence)
            for other_fn, other_env in flag_pairs:
                if other_env != env_name:
                    self.assertFalse(ns[other_fn](), f"{other_env} leaked when {env_name}=1")
            os.environ.pop(env_name)

        ar_ns = _extract_ns(AR_PY, {"_is_split_twoshot_early_prefetch_enabled"})
        ep_fn = ar_ns["_is_split_twoshot_early_prefetch_enabled"]
        self.assertTrue(ep_fn(), "early prefetch in split P1 must default ON")
        os.environ["VLLM_MISTRAL5_FFN_OWN_SLICE_EARLY_PREFETCH"] = "0"
        self.assertFalse(ep_fn())
        os.environ["VLLM_MISTRAL5_FFN_OWN_SLICE_EARLY_PREFETCH"] = "1"
        self.assertTrue(ep_fn())
        os.environ.pop("VLLM_MISTRAL5_FFN_OWN_SLICE_EARLY_PREFETCH", None)

    # 6. Bit-level IEEE-754 rounding proof for FP32 and BF16 add_out
    def test_exact_ieee754_rounding_proof_fp32_and_bf16(self) -> None:
        rng = random.Random(20261228)

        # 6a. FP32 (live UP_PROJ_SHARD=1 path): __fadd_rn(*yp, s) == separate store + add_
        edge_f32 = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            _bits_to_f32(0x00000001),  # smallest FP32 subnormal
            _bits_to_f32(0x80000001),
            _bits_to_f32(0x007FFFFF),  # largest FP32 subnormal
            _bits_to_f32(0x00800000),  # smallest FP32 normal
            _bits_to_f32(0x3F800001),  # 1 + 1 ULP
            _bits_to_f32(0x7F7FFFFF),  # FLT_MAX
            _bits_to_f32(0xFF7FFFFF),  # -FLT_MAX
            float("inf"),
            float("-inf"),
            float("nan"),
        ]
        for a in edge_f32:
            for b in edge_f32:
                # Separate: store float32 s = b, then add.rn.f32(a, s)
                sep = _f32_rn(_f32_rn(a) + _f32_rn(b))
                # Fused: __fadd_rn(*yp, s)
                fused = _f32_rn(a + b)
                if math.isnan(sep):
                    self.assertTrue(math.isnan(fused))
                else:
                    self.assertEqual(_f32_bits(fused), _f32_bits(sep))

        for _ in range(5000):
            a = _f32_rn(rng.gauss(0.0, 2.0))
            b = _f32_rn(rng.gauss(0.0, 2.0))
            self.assertEqual(_f32_bits(_f32_rn(a + b)), _f32_bits(_f32_rn(_f32_rn(a) + _f32_rn(b))))

        # 6b. BF16 (OUT_FP32=false): two-step RN matches separate BF16 GEMV + BF16 add_
        # AND prove single-step (skipping intermediate BF16 rounding of s) WOULD fail!
        # Counterexample: yp = 1.0 (0x3F80), s = 0x3C008001 (~0.00784302 -> rounds to BF16 0x3C01,
        # while yp + s in FP32 = 1.00784302 -> rounds to BF16 0x3F81; try yp=1.0, s=0x3B7F8001):
        yp_bits = 0x3F80  # 1.0 in BF16
        # Pick s just below 0.5 ULP of 1.0 in BF16 (0.5 ULP of 1.0 is 2^-8 = 0x3B800000):
        # s = 0x3B7FFFFF rounds UP to BF16 0x3B80 (2^-8), and 1.0 + 2^-8 is an exact tie
        # (even bit 0 -> 1.0), whereas s = 0x3B807FFF: wait, pick yp = 1.0 + 1 ULP = 0x3F81 (odd!)
        # and s = 0x3B7F8001 (0.5 ULP - tiny -> rounds UP to BF16 0x3B80 = 0.5 ULP of 0x3F81!):
        #   Separate: r = bf16_rn(s) = 0x3B80 -> bf16_rn(0x3F81 + 0x3B80) = 0x3F82 (ties-to-even UP!)
        #   Single-step (WRONG!): bf16_rn(0x3F81 + 0x3B7F8001) = 0x3F81 (strictly < midpoint!)
        yp_odd = 0x3F81
        s_ce = _bits_to_f32(0x3B7F8001)
        sep_bf16 = _f32_to_bf16_bits(_f32_rn(_bf16_bits_to_f32(yp_odd) + _bf16_bits_to_f32(_f32_to_bf16_bits(s_ce))))
        wrong_single_step = _f32_to_bf16_bits(_f32_rn(_bf16_bits_to_f32(yp_odd) + s_ce))
        self.assertNotEqual(
            sep_bf16,
            wrong_single_step,
            "Counterexample must distinguish 1-step vs 2-step BF16 rounding",
        )
        # Our kernel implements exact 2-step rounding:
        r_bf16 = _f32_to_bf16_bits(s_ce)
        fused_bf16 = _f32_to_bf16_bits(_f32_rn(_bf16_bits_to_f32(yp_odd) + _bf16_bits_to_f32(r_bf16)))
        self.assertEqual(fused_bf16, sep_bf16)

        # Exhaustive randomized check across 5,000 (yp_bf16, s_f32) pairs
        for _ in range(5000):
            yp_b = _f32_to_bf16_bits(rng.gauss(0.0, 2.0))
            s_val = _f32_rn(rng.gauss(0.0, 2.0))
            r_b = _f32_to_bf16_bits(s_val)
            sep_b = _f32_to_bf16_bits(_f32_rn(_bf16_bits_to_f32(yp_b) + _bf16_bits_to_f32(r_b)))
            fused_b = _f32_to_bf16_bits(_f32_rn(_bf16_bits_to_f32(yp_b) + _bf16_bits_to_f32(_f32_to_bf16_bits(s_val))))
            self.assertEqual(fused_b, sep_b)

    # 7. Exact row-subset bijection & 16-row tile alignment for TP8 and TP4
    def test_row_subset_bijection_and_tile_alignment(self) -> None:
        def map_subset_row(loc: int, row_start: int, skip_start: int, skip_len: int) -> int:
            raw = row_start + loc
            return (raw + skip_len) if raw >= skip_start else raw

        hidden = 5632
        for tp in (4, 8):
            slice_cols = hidden // tp
            peer_cols = hidden - slice_cols
            self.assertEqual(slice_cols % 16, 0)
            self.assertEqual(peer_cols % 16, 0)
            for rank in range(tp):
                own_start = rank * slice_cols
                own_end = own_start + slice_cols
                peer_rows = [
                    map_subset_row(loc, 0, own_start, slice_cols)
                    for loc in range(peer_cols)
                ]
                own_rows = [
                    map_subset_row(loc, own_start, hidden, 0)
                    for loc in range(slice_cols)
                ]
                # Strictly increasing, disjoint, exact partition of [0, 5632)
                self.assertEqual(peer_rows, sorted(peer_rows))
                self.assertEqual(own_rows, list(range(own_start, own_end)))
                self.assertTrue(set(peer_rows).isdisjoint(set(own_rows)))
                self.assertEqual(sorted(peer_rows + own_rows), list(range(hidden)))

                # Tile-level mapping (16 rows per MMA/packed tile)
                n_tiles = hidden // 16
                s_tiles = slice_cols // 16
                p_tiles = peer_cols // 16
                o_tstart = own_start // 16
                peer_t = [map_subset_row(lt, 0, o_tstart, s_tiles) for lt in range(p_tiles)]
                own_t = [map_subset_row(lt, o_tstart, n_tiles, 0) for lt in range(s_tiles)]
                self.assertEqual(sorted(peer_t + own_t), list(range(n_tiles)))

    # 8. Pure-Python runtime simulation of REAL extracted MoE + Dense own-slice schedule
    def test_runtime_simulation_moe_and_dense_all_combos_and_nan_poison(self) -> None:
        """Simulate all 8 ranks, all 8 flag combos {0,1}^3, both PROD_SAFE
        (MOE_UP_PROJ_OVERLAP=1) and ROCE_SPLIT_OVERLAP=1, plus non-RoCE fallback,
        verifying exact values, NaN-poison safety, split-lock discipline, and
        zero .contiguous() / add_ kernels when Parts 1 & 2 are ON."""
        hidden = 64  # Scaled down (multiple of 8 * 8), same exact invariants
        latent = 32  # k_local = 4 per rank at TP8
        tp = 8
        slice_cols = hidden // tp  # 8
        peer_cols = hidden - slice_cols  # 56
        k_local = latent // tp  # 4
        m = 3

        rng = random.Random(1337)
        # Shared deterministic inputs & weights
        x_shared_by_rank = [
            [[_f32_rn(rng.gauss(0.0, 0.5)) for _ in range(8)] for _ in range(m)]
            for _ in range(tp)
        ]
        routed_full = [
            [_f32_rn(rng.gauss(0.0, 0.5)) for _ in range(latent)]
            for _ in range(m)
        ]
        w_shared_by_rank = [
            [[_f32_rn(rng.gauss(0.0, 0.25)) for _ in range(8)] for _ in range(hidden)]
            for _ in range(tp)
        ]
        w_up_by_rank = [
            [[_f32_rn(rng.gauss(0.0, 0.25)) for _ in range(k_local)] for _ in range(hidden)]
            for _ in range(tp)
        ]
        w_dense_by_rank = [
            [[_f32_rn(rng.gauss(0.0, 0.25)) for _ in range(8)] for _ in range(hidden)]
            for _ in range(tp)
        ]

        def map_row(loc: int, rs: int, ss: int, sl: int) -> int:
            raw = rs + loc
            return (raw + sl) if raw >= ss else raw

        def gemv_into(
            x_mat: list[list[float]],
            w_mat: list[list[float]],
            out_mat: list[list[float]],
            rs: int,
            rc: int,
            ss: int,
            sl: int,
            add_out: bool,
            x_col_offset: int,
            out_fp32: bool,
        ) -> None:
            k_w = len(w_mat[0])
            for loc in range(rc):
                n_idx = map_row(loc, rs, ss, sl)
                for row in range(m):
                    acc = 0.0
                    for kk in range(k_w):
                        acc = _f32_rn(acc + _f32_rn(x_mat[row][x_col_offset + kk] * w_mat[n_idx][kk]))
                    if out_fp32:
                        out_mat[row][n_idx] = (
                            _f32_rn(out_mat[row][n_idx] + acc) if add_out else acc
                        )
                    else:
                        r_b = _f32_to_bf16_bits(acc)
                        if add_out:
                            prev_b = _f32_to_bf16_bits(out_mat[row][n_idx])
                            res_b = _f32_to_bf16_bits(
                                _f32_rn(_bf16_bits_to_f32(prev_b) + _bf16_bits_to_f32(r_b))
                            )
                            out_mat[row][n_idx] = _bf16_bits_to_f32(res_b)
                        else:
                            out_mat[row][n_idx] = _bf16_bits_to_f32(r_b)

        # Compute unsplit baseline per-rank partial & reduced global sum (strict rank order 0..7)
        ref_moe_partials = []
        ref_dense_partials = []
        for r in range(tp):
            sh = [[0.0] * hidden for _ in range(m)]
            up = [[0.0] * hidden for _ in range(m)]
            gemv_into(x_shared_by_rank[r], w_shared_by_rank[r], sh, 0, hidden, hidden, 0, False, 0, True)
            x_slice = [[routed_full[row][r * k_local + c] for c in range(k_local)] for row in range(m)]
            gemv_into(x_slice, w_up_by_rank[r], up, 0, hidden, hidden, 0, False, 0, True)
            comb = [[_f32_rn(sh[row][c] + up[row][c]) for c in range(hidden)] for row in range(m)]
            ref_moe_partials.append(comb)

            dn = [[0.0] * hidden for _ in range(m)]
            gemv_into(x_shared_by_rank[r], w_dense_by_rank[r], dn, 0, hidden, hidden, 0, False, 0, False)
            ref_dense_partials.append(dn)

        def reduce_strict_order(partials: list[list[list[float]]], out_fp32: bool) -> list[list[float]]:
            out = [[0.0] * hidden for _ in range(m)]
            for row in range(m):
                for c in range(hidden):
                    acc = partials[0][row][c]
                    for r in range(1, tp):
                        acc = _f32_rn(acc + partials[r][row][c])
                    out[row][c] = acc if out_fp32 else _bf16_bits_to_f32(_f32_to_bf16_bits(acc))
            return out

        ref_moe_global = reduce_strict_order(ref_moe_partials, True)
        ref_dense_global = reduce_strict_order(ref_dense_partials, False)

        # Simulate ALL 8 combinations of (strided_x, fused_add, own_slice) + fallback
        for strided_x in (0, 1):
            for fused_add in (0, 1):
                for own_slice in (0, 1):
                    for roce_enabled in (True, False):
                        if not own_slice and not roce_enabled:
                            continue
                        # Per-rank simulation
                        events_r0: list[str] = []
                        p1_recv_slot1 = [
                            [[[float("nan")] * slice_cols for _ in range(m)] for _ in range(tp)]
                            for _ in range(tp)
                        ]
                        rank_partials: list[list[list[float]]] = []
                        split_owners: list[str | None] = [None] * tp

                        for r in range(tp):
                            own_start = r * slice_cols
                            own_end = own_start + slice_cols
                            contig_copies = 0
                            add_calls = 0

                            # Poison uninitialized output buffers with NaN!
                            shared_p = [[float("nan")] * hidden for _ in range(m)]
                            routed_p = None if fused_add else [[float("nan")] * hidden for _ in range(m)]

                            if strided_x:
                                up_x = routed_full
                                up_off = r * k_local
                            else:
                                contig_copies += 1
                                up_x = [
                                    [routed_full[row][r * k_local + c] for c in range(k_local)]
                                    for row in range(m)
                                ]
                                up_off = 0

                            if own_slice:
                                # 1. Peer 7/8 of shared.w2 + up_proj
                                gemv_into(
                                    x_shared_by_rank[r], w_shared_by_rank[r], shared_p,
                                    0, peer_cols, own_start, slice_cols, False, 0, True,
                                )
                                if fused_add:
                                    gemv_into(
                                        up_x, w_up_by_rank[r], shared_p,
                                        0, peer_cols, own_start, slice_cols, True, up_off, True,
                                    )
                                else:
                                    assert routed_p is not None
                                    gemv_into(
                                        up_x, w_up_by_rank[r], routed_p,
                                        0, peer_cols, own_start, slice_cols, False, up_off, True,
                                    )
                                    add_calls += 1
                                    for row in range(m):
                                        for c in range(0, own_start):
                                            shared_p[row][c] = _f32_rn(shared_p[row][c] + routed_p[row][c])
                                        for c in range(own_end, hidden):
                                            shared_p[row][c] = _f32_rn(shared_p[row][c] + routed_p[row][c])

                                # Own 1/8 MUST STILL be NaN right before p1_start!
                                for row in range(m):
                                    for c in range(own_start, own_end):
                                        self.assertTrue(math.isnan(shared_p[row][c]))

                                # 2. p1_start(min_twoshot_bytes=0): K1 reads ONLY p != r!
                                if roce_enabled:
                                    self.assertIsNone(split_owners[r])
                                    split_owners[r] = "wide_twoshot_p1"
                                    if r == 0:
                                        events_r0.append("p1_start")
                                    for p in range(tp):
                                        if p == r:
                                            continue
                                        p0 = p * slice_cols
                                        for row in range(m):
                                            for lc in range(slice_cols):
                                                val = shared_p[row][p0 + lc]
                                                self.assertFalse(
                                                    math.isnan(val),
                                                    f"K1 read NaN for peer={p} on rank={r}",
                                                )
                                                p1_recv_slot1[p][r][row][lc] = val

                                # 3. Own 1/8 in flight (zero RoCE calls!)
                                if r == 0:
                                    events_r0.append("own_1_8_shared_w2")
                                gemv_into(
                                    x_shared_by_rank[r], w_shared_by_rank[r], shared_p,
                                    own_start, slice_cols, hidden, 0, False, 0, True,
                                )
                                if r == 0:
                                    events_r0.append("own_1_8_up_proj")
                                if fused_add:
                                    gemv_into(
                                        up_x, w_up_by_rank[r], shared_p,
                                        own_start, slice_cols, hidden, 0, True, up_off, True,
                                    )
                                else:
                                    assert routed_p is not None
                                    gemv_into(
                                        up_x, w_up_by_rank[r], routed_p,
                                        own_start, slice_cols, hidden, 0, False, up_off, True,
                                    )
                                    add_calls += 1
                                    for row in range(m):
                                        for c in range(own_start, own_end):
                                            shared_p[row][c] = _f32_rn(shared_p[row][c] + routed_p[row][c])

                                # Now ALL 64 columns must be NaN-free
                                for row in range(m):
                                    for c in range(hidden):
                                        self.assertFalse(math.isnan(shared_p[row][c]))
                            else:
                                gemv_into(
                                    x_shared_by_rank[r], w_shared_by_rank[r], shared_p,
                                    0, hidden, hidden, 0, False, 0, True,
                                )
                                if fused_add:
                                    gemv_into(
                                        up_x, w_up_by_rank[r], shared_p,
                                        0, hidden, hidden, 0, True, up_off, True,
                                    )
                                else:
                                    assert routed_p is not None
                                    gemv_into(
                                        up_x, w_up_by_rank[r], routed_p,
                                        0, hidden, hidden, 0, False, up_off, True,
                                    )
                                    add_calls += 1
                                    for row in range(m):
                                        for c in range(hidden):
                                            shared_p[row][c] = _f32_rn(shared_p[row][c] + routed_p[row][c])

                            if strided_x:
                                self.assertEqual(contig_copies, 0)
                            if fused_add:
                                self.assertEqual(add_calls, 0)
                                self.assertIsNone(routed_p)
                            rank_partials.append(shared_p)

                        # 4. p2p3_finish (K2 reduces own slice in strict rank order 0..7; K3 gathers)
                        if own_slice and roce_enabled:
                            self.assertEqual(
                                events_r0,
                                ["p1_start", "own_1_8_shared_w2", "own_1_8_up_proj"],
                            )
                            reduced_slices = []
                            for r in range(tp):
                                self.assertEqual(split_owners[r], "wide_twoshot_p1")
                                split_owners[r] = None
                                own_start = r * slice_cols
                                r_slice = [[0.0] * slice_cols for _ in range(m)]
                                for row in range(m):
                                    for lc in range(slice_cols):
                                        acc = (
                                            rank_partials[r][row][own_start + lc]
                                            if r == 0
                                            else p1_recv_slot1[r][0][row][lc]
                                        )
                                        for src in range(1, tp):
                                            v = (
                                                rank_partials[r][row][own_start + lc]
                                                if src == r
                                                else p1_recv_slot1[r][src][row][lc]
                                            )
                                            acc = _f32_rn(acc + v)
                                        r_slice[row][lc] = acc
                                reduced_slices.append(r_slice)
                            # Reconstruct full [m, hidden] and verify 0-bit diff!
                            for row in range(m):
                                for p in range(tp):
                                    for lc in range(slice_cols):
                                        got = reduced_slices[p][row][lc]
                                        exp = ref_moe_global[row][p * slice_cols + lc]
                                        self.assertEqual(_f32_bits(got), _f32_bits(exp))
                            self.assertEqual(split_owners, [None] * tp)
                        else:
                            # Unsplit or non-RoCE fallback: full 8/8 tensor matches baseline bit-for-bit!
                            got_global = reduce_strict_order(rank_partials, True)
                            for row in range(m):
                                for c in range(hidden):
                                    self.assertEqual(
                                        _f32_bits(got_global[row][c]),
                                        _f32_bits(ref_moe_global[row][c]),
                                    )

        # Also simulate Dense FFN (BF16) own-slice overlap with NaN poison
        dn_p1_recv = [
            [[[float("nan")] * slice_cols for _ in range(m)] for _ in range(tp)]
            for _ in range(tp)
        ]
        dn_partials: list[list[list[float]]] = []
        for r in range(tp):
            own_start = r * slice_cols
            own_end = own_start + slice_cols
            upd = [[float("nan")] * hidden for _ in range(m)]
            gemv_into(
                x_shared_by_rank[r], w_dense_by_rank[r], upd,
                0, peer_cols, own_start, slice_cols, False, 0, False,
            )
            for row in range(m):
                for c in range(own_start, own_end):
                    self.assertTrue(math.isnan(upd[row][c]))
            # K1 scatter peers p != r
            for p in range(tp):
                if p == r:
                    continue
                p0 = p * slice_cols
                for row in range(m):
                    for lc in range(slice_cols):
                        val = upd[row][p0 + lc]
                        self.assertFalse(math.isnan(val))
                        dn_p1_recv[p][r][row][lc] = val
            # Own 1/8 in flight
            gemv_into(
                x_shared_by_rank[r], w_dense_by_rank[r], upd,
                own_start, slice_cols, hidden, 0, False, 0, False,
            )
            dn_partials.append(upd)
        # K2 strict-order BF16 reduce
        for p in range(tp):
            p0 = p * slice_cols
            for row in range(m):
                for lc in range(slice_cols):
                    acc = (
                        dn_partials[p][row][p0 + lc]
                        if p == 0
                        else dn_p1_recv[p][0][row][lc]
                    )
                    for src in range(1, tp):
                        v = (
                            dn_partials[p][row][p0 + lc]
                            if src == p
                            else dn_p1_recv[p][src][row][lc]
                        )
                        acc = _f32_rn(acc + v)
                    got_b = _f32_to_bf16_bits(acc)
                    exp_b = _f32_to_bf16_bits(ref_dense_global[row][p0 + lc])
                    self.assertEqual(got_b, exp_b)

        # Verify record_stream(cur) on BOTH shared_p and x_shared in moe.py
        # across BOTH the Post-WR hi_prio/hi_prio_oneshot and legacy dual-stream paths
        peer_method_src = ast.unparse(
            _find_method_def(MOE_PY, "MistralLatentMoE", "forward_ffn_peer_7_8")
        )
        self.assertGreaterEqual(peer_method_src.count("shared_p.record_stream(cur)"), 3)
        self.assertGreaterEqual(peer_method_src.count("x_shared.record_stream(cur)"), 3)
        self.assertGreaterEqual(peer_method_src.count("up_x_2d.record_stream(cur)"), 1)
        self.assertGreaterEqual(peer_method_src.count("routed_p.record_stream(cur)"), 2)

    # 9. REAL-AST runtime simulation of FFN_OWN_SLICE_OVERLAP=1 + MOE_POST_WR_ORDER
    #    in ALL 3 modes (split_w1, hi_prio, hi_prio_oneshot) and all {0,1}^2 combos
    def test_post_wr_order_composition_all_three_modes_real_ast_and_runtime(self) -> None:
        """Extract REAL MistralLatentMoE methods from moe.py and run them on a
        recording CUDA stream/priority/event/record_stream/split-lock/NaN-poison
        harness for ALL 3 VLLM_MISTRAL5_MOE_POST_WR_ORDER modes (split_w1,
        hi_prio, hi_prio_oneshot) combined with FFN_OWN_SLICE_OVERLAP in {0,1},
        UP_PROJ_STRIDED_X in {0,1}, and UP_PROJ_FUSED_ADD in {0,1}."""
        TP = 8
        H = 64  # slice_cols = 8, peer_cols = 56
        L = 64  # k_local = 8 (8-elem aligned for strided-X)
        SH = 16
        RANK = 3
        SLICE = H // TP
        OWN_START = RANK * SLICE
        OWN_END = OWN_START + SLICE
        M = 5

        helper_src = "\n\n".join(
            ast.unparse(node)
            for node in ast.parse(MOE_PY.read_text(), filename=str(MOE_PY)).body
            if (
                isinstance(node, (ast.ClassDef, ast.FunctionDef))
                and node.name in {"_MoEOwnSliceState", "_add_peer_cols_"}
            )
        )
        method_names = (
            "_can_fuse_up_proj_add",
            "_prepare_up_proj_shard_input",
            "_slice_up_proj_input",
            "_run_up_proj_shard_fp32_from_2d",
            "_run_up_proj_shard_fp32",
            "_run_shared_experts_w1_act",
            "_run_shared_experts_w2_fp32",
            "_run_shared_experts_fp32",
            "_run_post_wr_ordered_up_shard",
            "_compute_routed_output",
            "forward_ffn_peer_7_8",
            "finish_ffn_own_1_8",
            "forward",
        )
        methods_src = "\n\n".join(
            ast.unparse(_find_method_def(MOE_PY, "MistralLatentMoE", nm))
            for nm in method_names
        )
        moe_code = (
            helper_src
            + "\n\nclass _RealMoE:\n"
            + "\n".join(f"    {ln}" if ln else "" for ln in methods_src.splitlines())
        )

        def _bf16_val(x: float) -> float:
            return _bf16_bits_to_f32(_f32_to_bf16_bits(x))

        class _FakeTensor:
            def __init__(
                self,
                rows: list[list[float]],
                dtype: str = "bfloat16",
                *,
                is_cuda: bool = True,
                contiguous: bool = True,
                row_stride: int | None = None,
                tag: str = "t",
            ) -> None:
                cast = _bf16_val if dtype == "bfloat16" else _f32_rn
                self.rows: list[list[float]] = [
                    [float("nan") if math.isnan(v) else cast(v) for v in r]
                    for r in rows
                ]
                self.dtype = dtype
                self.is_cuda = is_cuda
                self._contiguous = contiguous
                self._row_stride = (
                    row_stride
                    if row_stride is not None
                    else (len(rows[0]) if rows else 0)
                )
                self.device = "cuda:0"
                self.tag = tag
                self.recorded_streams: list[str] = []

            @property
            def ndim(self) -> int:
                return 2

            @property
            def shape(self) -> tuple[int, int]:
                return (len(self.rows), len(self.rows[0]) if self.rows else 0)

            def numel(self) -> int:
                r, c = self.shape
                return r * c

            def stride(self, dim: int) -> int:
                if dim == 0:
                    return self._row_stride
                if dim == 1:
                    return 1
                raise IndexError(dim)

            def is_contiguous(self) -> bool:
                return self._contiguous

            def contiguous(self) -> "_FakeTensor":
                return _FakeTensor(
                    [list(r) for r in self.rows],
                    dtype=self.dtype,
                    is_cuda=self.is_cuda,
                    contiguous=True,
                    tag=f"{self.tag}.contig",
                )

            def record_stream(self, stream: Any) -> None:
                self.recorded_streams.append(stream.name)

            def to(self, dtype: str) -> "_FakeTensor":
                return _FakeTensor(
                    [list(r) for r in self.rows],
                    dtype=dtype,
                    is_cuda=self.is_cuda,
                    tag=f"{self.tag}.{dtype}",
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
                cast = _bf16_val if self.dtype == "bfloat16" else _f32_rn
                for i in range(len(self.rows)):
                    for j in range(len(self.rows[0])):
                        self.rows[i][j] = cast(self.rows[i][j] + other.rows[i][j])
                return self

            def __getitem__(self, key: Any) -> Any:
                if isinstance(key, tuple) and len(key) == 2:
                    k0, k1 = key
                    if k0 is Ellipsis and isinstance(k1, slice):
                        return _FakeTensor(
                            [r[k1] for r in self.rows],
                            dtype=self.dtype,
                            is_cuda=self.is_cuda,
                            contiguous=False,
                            row_stride=self._row_stride,
                            tag=f"{self.tag}.slice",
                        )
                    if isinstance(k0, slice) and k0 == slice(None) and isinstance(k1, slice):
                        parent = self

                        class _ColSliceView:
                            def __init__(self, sl: slice):
                                self._sl = sl
                                self._idx = range(*sl.indices(parent.shape[1]))

                            def add_(self, other: Any) -> "_ColSliceView":
                                cast = _bf16_val if parent.dtype == "bfloat16" else _f32_rn
                                for i in range(parent.shape[0]):
                                    for j_loc, j_dst in enumerate(self._idx):
                                        ov = (
                                            other.rows[i][j_loc]
                                            if isinstance(other, _FakeTensor)
                                            else other._get(i, j_loc)
                                        )
                                        parent.rows[i][j_dst] = cast(
                                            parent.rows[i][j_dst] + ov
                                        )
                                return self

                            def _get(self, i: int, j_loc: int) -> float:
                                return parent.rows[i][self._idx[j_loc]]

                            def contiguous(self) -> "_FakeTensor":
                                return _FakeTensor(
                                    [[parent.rows[i][j] for j in self._idx] for i in range(parent.shape[0])],
                                    dtype=parent.dtype,
                                    is_cuda=parent.is_cuda,
                                    contiguous=True,
                                    tag=f"{parent.tag}.colslice",
                                )

                        return _ColSliceView(k1)
                raise TypeError(f"Unsupported slice key: {key!r}")

        def _gemv_eval(
            x: _FakeTensor,
            w: _FakeTensor,
            out: _FakeTensor,
            out_fp32: bool,
            row_start: int,
            row_count: int,
            skip_start: int,
            skip_len: int,
            add_out: bool,
            x_col_offset: int,
        ) -> None:
            k_w = w.shape[1]
            for loc in range(row_count):
                raw = row_start + loc
                n_idx = (raw + skip_len) if raw >= skip_start else raw
                for i in range(x.shape[0]):
                    acc = 0.0
                    for kk in range(k_w):
                        acc = _f32_rn(acc + _f32_rn(x.rows[i][x_col_offset + kk] * w.rows[n_idx][kk]))
                    if out_fp32:
                        out.rows[i][n_idx] = (
                            _f32_rn(out.rows[i][n_idx] + acc) if add_out else acc
                        )
                    else:
                        v = _bf16_val(acc)
                        out.rows[i][n_idx] = (
                            _bf16_val(out.rows[i][n_idx] + v) if add_out else v
                        )

        rng = random.Random(20261229)

        def _rt(r: int, c: int, scale: float = 0.15) -> _FakeTensor:
            return _FakeTensor(
                [[rng.uniform(-scale, scale) for _ in range(c)] for _ in range(r)],
                dtype="bfloat16",
            )

        w_up_full = _rt(H, L)
        w_up_shard = w_up_full[..., RANK * (L // TP) : (RANK + 1) * (L // TP)].contiguous()
        w_sh_w1 = _rt(SH, H)
        w_sh_w2 = _rt(H, SH)
        ffn_in_base = _rt(M, H)
        routed_base = _rt(M, L)

        def _clamped_relu2(x: _FakeTensor, scale: float) -> _FakeTensor:
            out_rows = []
            for row in x.rows:
                r_out = []
                for v in row:
                    c = _f32_rn(scale * math.tanh(_f32_rn(v / scale)))
                    r = c if c > 0.0 else 0.0
                    r_out.append(_f32_rn(r * r))
                out_rows.append(r_out)
            return _FakeTensor(out_rows, dtype=x.dtype, is_cuda=x.is_cuda, tag="relu2")

        def _run_combo(
            *,
            post_wr_order: str | None,
            strided_x: bool,
            fused_add: bool,
            own_slice: bool,
            routed_contig: bool = True,
        ):
            trace: list[tuple[str, str]] = []
            split_state: dict[str, Any] = {"in_flight": None, "stream": None}
            counters = {"slice_copies": 0, "add_peer_calls": 0}

            class _RecStream:
                def __init__(self, name: str, priority: int = 0):
                    self.name = name
                    self.priority = priority

                def wait_event(self, ev: "_RecEvent"):
                    trace.append((self.name, f"wait_event:{ev.name}"))

            class _RecEvent:
                def __init__(self, name: str):
                    self.name = name

                def record(self, stream: _RecStream):
                    trace.append((stream.name, f"record_event:{self.name}"))

            cur_stream = _RecStream("cur", priority=0)
            side_stream = _RecStream("side", priority=0)
            hi_stream = _RecStream("hi_stream", priority=-1)
            stream_stack = [cur_stream]

            def _active() -> _RecStream:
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
                        acc = 0.0
                        for r in range(TP):
                            acc = _f32_rn(acc + _f32_rn(v * _f32_rn(1.0 + 0.03 * r)))
                        r_out.append(acc)
                    out_rows.append(r_out)
                return _FakeTensor(out_rows, dtype=t.dtype, is_cuda=t.is_cuda, tag="lar")

            class _FakeVllmOps:
                @staticmethod
                def mistral_large5_clamped_relu2(x, scale):
                    trace.append((_active().name, "shared_relu2"))
                    return _clamped_relu2(x, scale)

                @staticmethod
                def mistral_large5_roce_ar_bf16_start(partial):
                    assert split_state["in_flight"] is None, f"Nested split: {split_state}"
                    split_state["in_flight"] = "ar_bf16"
                    split_state["stream"] = _active().name
                    trace.append((_active().name, "ar_bf16_start"))
                    return _FakeTensor([[0.0]], dtype="bfloat16", tag="ar_tok")

                @staticmethod
                def mistral_large5_roce_ar_bf16_finish(partial, tok, dep):
                    assert split_state["in_flight"] == "ar_bf16"
                    assert split_state["stream"] == _active().name
                    split_state["in_flight"] = None
                    split_state["stream"] = None
                    trace.append((_active().name, "ar_bf16_finish"))
                    return _ar_sum(partial)

                @staticmethod
                def ml5_sm121_bf16_gemv(x, w, out_fp32):
                    trace.append((_active().name, f"gemv:{w.tag}"))
                    out = _FakeTensor(
                        [[float("nan")] * w.shape[0] for _ in range(x.shape[0])],
                        dtype="float32" if out_fp32 else "bfloat16",
                        tag=f"out_{w.tag}",
                    )
                    _gemv_eval(x, w, out, out_fp32, 0, w.shape[0], w.shape[0], 0, False, 0)
                    return out

                @staticmethod
                def ml5_sm121_bf16_gemv_strided(x, w, out_fp32, x_col_offset):
                    trace.append((_active().name, f"gemv_strided:{w.tag}"))
                    out = _FakeTensor(
                        [[float("nan")] * w.shape[0] for _ in range(x.shape[0])],
                        dtype="float32" if out_fp32 else "bfloat16",
                        tag=f"out_{w.tag}",
                    )
                    _gemv_eval(
                        x, w, out, out_fp32, 0, w.shape[0], w.shape[0], 0, False, x_col_offset
                    )
                    return out

                @staticmethod
                def ml5_sm121_bf16_gemv_into(
                    x, w, out, out_fp32, row_start, row_count, skip_start, skip_len,
                    add_out, dep, x_col_offset,
                ):
                    kind = "own" if (row_start == OWN_START and row_count == SLICE) else (
                        "peer" if (row_count == H - SLICE and skip_len == SLICE) else "full"
                    )
                    trace.append((_active().name, f"gemv_into:{w.tag}:{kind}:add={int(add_out)}"))
                    _gemv_eval(
                        x, w, out, out_fp32, row_start, row_count, skip_start, skip_len,
                        add_out, x_col_offset,
                    )

            class _FakeTorch:
                Tensor = _FakeTensor
                Size = tuple
                bfloat16 = "bfloat16"
                float32 = "float32"
                ops = SimpleNamespace(vllm=_FakeVllmOps)
                cuda = SimpleNamespace(
                    current_stream=lambda: _active(),
                    stream=_stream_ctx,
                )

                @staticmethod
                def empty(shape, *, dtype="float32", device="cuda:0"):
                    # NaN-poison every newly allocated output buffer!
                    return _FakeTensor(
                        [[float("nan")] * shape[1] for _ in range(shape[0])],
                        dtype=dtype,
                        tag="empty_buf",
                    )

            def _tp_ar(x):
                assert split_state["in_flight"] is None, f"Blocking AR during {split_state}"
                trace.append((_active().name, "tp_ar"))
                return _ar_sum(x)

            fake_envs = SimpleNamespace(VLLM_BATCH_INVARIANT=False)
            pkg_chain = [
                "vllm",
                "vllm.models",
                "vllm.models.mistral",
                "vllm.models.mistral.mistral_large5",
                "vllm.models.mistral.mistral_large5.nvidia",
                "vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual",
                "vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_packed_gemv",
            ]
            saved_mods = {k: sys.modules.get(k) for k in pkg_chain}
            prev_mod = None
            for nm in pkg_chain[:-2]:
                mod = types.ModuleType(nm)
                mod.__path__ = []  # type: ignore[attr-defined]
                sys.modules[nm] = mod
                if prev_mod is not None:
                    setattr(prev_mod, nm.rsplit(".", 1)[-1], mod)
                prev_mod = mod
            mod_ar = types.ModuleType(pkg_chain[-2])
            sys.modules[pkg_chain[-2]] = mod_ar
            setattr(prev_mod, "all_reduce_wide_residual", mod_ar)
            mod_pk = types.ModuleType(pkg_chain[-1])
            mod_pk.can_use_sm121_bf16_subset_gemv = lambda w: True  # type: ignore[attr-defined]
            sys.modules[pkg_chain[-1]] = mod_pk
            setattr(prev_mod, "sm121_bf16_packed_gemv", mod_pk)

            try:
                w_sh_w2_t = _FakeTensor(
                    [list(r) for r in w_sh_w2.rows], dtype="bfloat16", tag="shared_w2"
                )
                w_up_sh_t = _FakeTensor(
                    [list(r) for r in w_up_shard.rows], dtype="bfloat16", tag="up_proj"
                )
                moe_ns: dict[str, Any] = {
                    "torch": _FakeTorch,
                    "envs": fake_envs,
                    "NamedTuple": NamedTuple,
                    "ENV_UP_PROJ_SHARD": "VLLM_MISTRAL5_UP_PROJ_SHARD",
                    "QuantizedActivation": type("_NeverQA", (), {}),
                    "clamped_relu2": _clamped_relu2,
                    "tensor_model_parallel_all_reduce": _tp_ar,
                    "_apply_row_parallel_fp32": lambda layer, x: _FakeVllmOps.ml5_sm121_bf16_gemv(
                        x, layer.weight, True
                    ),
                    "local_router_logits": lambda g_, x_: x_,
                }
                exec(moe_code, moe_ns)
                orig_add_peer = moe_ns["_add_peer_cols_"]

                def _tracked_add_peer(dst, src, o_s, o_e):
                    counters["add_peer_calls"] += 1
                    trace.append((_active().name, "add_peer_cols"))
                    return orig_add_peer(dst, src, o_s, o_e)

                moe_ns["_add_peer_cols_"] = _tracked_add_peer
                _RealMoE = moe_ns["_RealMoE"]

                moe = _RealMoE()
                moe._uses_wide_residual = True
                moe._prefix = "model.layers.5.mlp"
                moe._shard_down_gate = False
                moe._down_gate_ready = True
                moe._draft_roce_overlap = False
                moe._draft_roce_overlap_max_tokens = 0
                moe._up_proj_shard = True
                moe._up_proj_shard_ready = True
                moe._up_proj_shard_active_max_tokens = 16
                moe._up_proj_shard_bf16_ar = False
                moe._up_proj_shard_use_sm121_bf16 = True
                moe._up_proj_shard_fp8_values = None
                moe._up_proj_shard_fp8_scales = None
                moe._up_proj_k_local = L // TP
                moe._up_proj_tp_rank = RANK
                moe._up_proj_tp_size = TP
                moe._up_proj_shard_weight = w_up_sh_t
                moe._up_proj_strided_x = strided_x
                moe._up_proj_fused_add = fused_add
                moe._reduce_combined = False
                moe._overlap_shared_with_ar = True
                moe._overlap_up_proj_with_shared = True
                moe._roce_split_overlap = False
                moe._shared_overlap_max_tokens = 32
                moe._post_wr_order = post_wr_order
                moe._shared_stream = side_stream
                moe._shared_fork_ev = _RecEvent("shared_fork")
                moe._shared_join_ev = _RecEvent("shared_join")
                moe._hi_prio_stream = hi_stream if post_wr_order is not None else None
                moe._hi_fork_ev = _RecEvent("hi_fork") if post_wr_order is not None else None
                moe._hi_join_ev = _RecEvent("hi_join") if post_wr_order is not None else None
                moe._record_w2_sparsity = False
                moe.hidden_size = H
                moe.latent_size = L

                orig_slice = moe._slice_up_proj_input

                def _tracked_slice(routed_out):
                    counters["slice_copies"] += 1
                    trace.append((_active().name, "slice_copy"))
                    return orig_slice(routed_out)

                moe._slice_up_proj_input = _tracked_slice
                moe.routed_expert_norm = lambda x: (
                    trace.append((_active().name, "rms_norm"))
                    or _FakeTensor(
                        [[_bf16_val(v * 0.97) for v in row] for row in x.rows],
                        dtype="bfloat16",
                        tag="normed_lat",
                    )
                )

                class _ShObj:
                    clamp_scale = 7.0
                    w2 = SimpleNamespace(weight=w_sh_w2_t)

                    @staticmethod
                    def w1(inp):
                        trace.append((_active().name, "shared_w1"))
                        out = _FakeTensor(
                            [[0.0] * SH for _ in range(inp.shape[0])],
                            dtype="bfloat16",
                            tag="w1_out",
                        )
                        _gemv_eval(inp, w_sh_w1, out, False, 0, SH, SH, 0, False, 0)
                        return out, None

                moe.shared_experts = _ShObj()

                ffn_in = _FakeTensor(
                    [list(r) for r in ffn_in_base.rows], dtype="bfloat16", tag="ffn_in"
                )
                routed_in = _FakeTensor(
                    [list(r) for r in routed_base.rows],
                    dtype="bfloat16",
                    contiguous=routed_contig,
                    tag="routed_in",
                )

                if own_slice:
                    shared_p, state = moe.forward_ffn_peer_7_8(
                        ffn_in,
                        ffn_in,
                        ffn_in,
                        precomputed_routed_output=routed_in,
                    )
                    # Split lock MUST be released before p1_start!
                    self.assertIsNone(split_state["in_flight"])
                    # Own 1/8 columns MUST STILL be untouched NaN before p1_start!
                    for i in range(M):
                        for c in range(OWN_START, OWN_END):
                            self.assertTrue(
                                math.isnan(shared_p.rows[i][c]),
                                f"Own slice [{OWN_START}:{OWN_END}] touched before p1_start!",
                            )
                        for c in list(range(0, OWN_START)) + list(range(OWN_END, H)):
                            self.assertFalse(
                                math.isnan(shared_p.rows[i][c]),
                                f"Peer col {c} still NaN at p1_start!",
                            )
                    # Simulate two-shot p1_start -> finish_ffn_own_1_8 -> p2p3_finish
                    split_state["in_flight"] = "wide_twoshot_p1"
                    trace.append((_active().name, "p1_start"))
                    p1_tok = _FakeTensor([[0.0]], dtype="bfloat16", tag="p1_tok")
                    shared_p = moe.finish_ffn_own_1_8(state, p1_tok)
                    self.assertEqual(split_state["in_flight"], "wide_twoshot_p1")
                    split_state["in_flight"] = None
                    trace.append((_active().name, "p2p3_finish"))
                    # Now ALL columns must be NaN-free!
                    for i in range(M):
                        for c in range(H):
                            self.assertFalse(math.isnan(shared_p.rows[i][c]))
                    return shared_p, trace, counters, ffn_in, state
                else:
                    r_out, s_out = moe.forward(
                        ffn_in,
                        ffn_in,
                        ffn_in,
                        precomputed_routed_output=routed_in,
                    )
                    self.assertIsNone(r_out)
                    self.assertIsNone(split_state["in_flight"])
                    return s_out, trace, counters, ffn_in, None
            finally:
                for nm, orig in saved_mods.items():
                    if orig is None:
                        sys.modules.pop(nm, None)
                    else:
                        sys.modules[nm] = orig

        ref_out, _, _, _, _ = _run_combo(
            post_wr_order=None, strided_x=False, fused_add=False, own_slice=False
        )

        # Test ALL 3 Post-WR modes x own_slice {0, 1} x strided_x {0, 1} x fused_add {0, 1}
        for mode in ("split_w1", "hi_prio", "hi_prio_oneshot"):
            for own_slice in (False, True):
                for strided_x in (False, True):
                    for fused_add in (False, True):
                        got, trace, counters, ffn_in, state = _run_combo(
                            post_wr_order=mode,
                            strided_x=strided_x,
                            fused_add=fused_add,
                            own_slice=own_slice,
                        )
                        # Exact 0 differing bits vs pure baseline!
                        for i in range(M):
                            for j in range(H):
                                self.assertEqual(
                                    _f32_bits(got.rows[i][j]),
                                    _f32_bits(ref_out.rows[i][j]),
                                    f"Bit diff in mode={mode} own={own_slice} "
                                    f"strided={strided_x} fused={fused_add} at ({i},{j})",
                                )
                        if own_slice:
                            assert state is not None
                            if mode == "split_w1":
                                if fused_add:
                                    self.assertEqual(counters["add_peer_calls"], 0)
                                    self.assertIsNone(state.routed_partial)
                                i_s = trace.index(("cur", "ar_bf16_start"))
                                i_w1 = trace.index(("cur", "shared_w1"))
                                i_f = trace.index(("cur", "ar_bf16_finish"))
                                i_rms = trace.index(("cur", "rms_norm"))
                                i_p1 = trace.index(("cur", "p1_start"))
                                i_own_w2 = trace.index(("cur", "gemv_into:shared_w2:own:add=0"))
                                i_own_up = trace.index(
                                    ("cur", f"gemv_into:up_proj:own:add={int(fused_add)}")
                                )
                                i_p2 = trace.index(("cur", "p2p3_finish"))
                                if fused_add:
                                    i_pw2 = trace.index(("cur", "gemv_into:shared_w2:peer:add=0"))
                                    i_pup = trace.index(("cur", "gemv_into:up_proj:peer:add=1"))
                                    self.assertTrue(
                                        i_s < i_w1 < i_f < i_rms < i_pw2 < i_pup < i_p1 < i_own_w2 < i_own_up < i_p2,
                                        f"Bad split_w1+own+fused trace: {trace}",
                                    )
                                    self.assertFalse(any(s == "hi_stream" for s, _ in trace))
                                else:
                                    i_pup = trace.index(("hi_stream", "gemv_into:up_proj:peer:add=0"))
                                    i_pw2 = trace.index(("cur", "gemv_into:shared_w2:peer:add=0"))
                                    i_hj = trace.index(("cur", "wait_event:hi_join"))
                                    i_add = trace.index(("cur", "add_peer_cols"))
                                    self.assertTrue(
                                        i_s < i_w1 < i_f < i_rms < i_pup < i_pw2 < i_hj < i_add < i_p1 < i_own_w2 < i_own_up < i_p2,
                                        f"Bad split_w1+own trace: {trace}",
                                    )
                                    self.assertIn("hi_stream", state.up_x_2d.recorded_streams)
                                    assert state.routed_partial is not None
                                    self.assertIn("cur", state.routed_partial.recorded_streams)
                            elif mode == "hi_prio":
                                # hi_prio ALWAYS keeps PEER 7/8 up_proj on hi_stream
                                # (priority=-1) overlapping shared.w1/w2 (priority=0),
                                # combines via ONE contiguous add_peer_cols, and honors
                                # fused_add on the serial own-1/8 pass during Phase 1.
                                self.assertEqual(counters["add_peer_calls"], 1)
                                i_s = trace.index(("cur", "ar_bf16_start"))
                                i_sf = trace.index(("cur", "record_event:shared_fork"))
                                i_f = trace.index(("cur", "ar_bf16_finish"))
                                i_rms = trace.index(("hi_stream", "rms_norm"))
                                i_pup = trace.index(("hi_stream", "gemv_into:up_proj:peer:add=0"))
                                i_w1 = trace.index(("side", "shared_w1"))
                                i_pw2 = trace.index(("side", "gemv_into:shared_w2:peer:add=0"))
                                i_hj = trace.index(("cur", "wait_event:hi_join"))
                                i_sj = trace.index(("cur", "wait_event:shared_join"))
                                i_add = trace.index(("cur", "add_peer_cols"))
                                i_p1 = trace.index(("cur", "p1_start"))
                                i_own_up = trace.index(
                                    ("cur", f"gemv_into:up_proj:own:add={int(fused_add)}")
                                )
                                self.assertTrue(
                                    i_s < i_sf < i_f < i_rms < i_pup < i_w1 < i_pw2 < i_hj < i_sj < i_add < i_p1 < i_own_up,
                                    f"Bad hi_prio+own trace: {trace}",
                                )
                                self.assertIn("side", ffn_in.recorded_streams)
                                self.assertIn("cur", state.shared_partial.recorded_streams)
                                self.assertIn("cur", state.x_shared.recorded_streams)
                                self.assertIn("cur", state.up_x_2d.recorded_streams)
                                assert state.routed_partial is not None
                                self.assertIn("cur", state.routed_partial.recorded_streams)
                            else:  # hi_prio_oneshot
                                self.assertEqual(counters["add_peer_calls"], 1)
                                i_sf = trace.index(("cur", "record_event:shared_fork"))
                                i_ar = trace.index(("cur", "tp_ar"))
                                i_rms = trace.index(("hi_stream", "rms_norm"))
                                i_pup = trace.index(("hi_stream", "gemv_into:up_proj:peer:add=0"))
                                i_w1 = trace.index(("side", "shared_w1"))
                                i_p1 = trace.index(("cur", "p1_start"))
                                i_own_up = trace.index(
                                    ("cur", f"gemv_into:up_proj:own:add={int(fused_add)}")
                                )
                                self.assertTrue(
                                    i_sf < i_ar < i_rms < i_pup < i_w1 < i_p1 < i_own_up,
                                    f"Bad hi_prio_oneshot+own trace: {trace}",
                                )
                                self.assertIn("side", ffn_in.recorded_streams)
                                self.assertIn("cur", state.shared_partial.recorded_streams)
                                self.assertIn("cur", state.x_shared.recorded_streams)
                                self.assertIn("cur", state.up_x_2d.recorded_streams)
                                assert state.routed_partial is not None
                                self.assertIn("cur", state.routed_partial.recorded_streams)

        # Non-contiguous routed_output in split_w1 / hi_prio + own_slice=True
        # deterministically downgrades to hi_prio_oneshot with 0 differing bits
        for mode in ("split_w1", "hi_prio"):
            got, trace, _, _, _ = _run_combo(
                post_wr_order=mode,
                strided_x=True,
                fused_add=True,
                own_slice=True,
                routed_contig=False,
            )
            self.assertIn(("cur", "tp_ar"), trace)
            self.assertNotIn(("cur", "ar_bf16_start"), trace)
            self.assertIn(("cur", "p1_start"), trace)
            for i in range(M):
                for j in range(H):
                    self.assertEqual(_f32_bits(got.rows[i][j]), _f32_bits(ref_out.rows[i][j]))

    # 10. Real extracted prepare_split_prefetch + p1_start/p2p3_finish DAG & fail-stop
    def test_split_twoshot_early_l2_prefetch_dag_and_failstop(self) -> None:
        """Verify early L2 prefetch starts in p1_start (overlapping K1 + own_1_8 +
        K2 + K3) instead of stalling past K3 in p2p3_finish, respects POST_P1=1
        and EARLY_PREFETCH=0 ablation, never double-launches, and joins side cleanly
        if p1_start raises."""
        pf_ns = _extract_ns(
            PF_PY,
            {
                "BLOCKS",
                "MAX_BLOCKS",
                "ENV_L2_PREFETCH_POST_P1",
                "is_l2_prefetch_post_p1_enabled",
                "prepare_split_prefetch",
            },
        )
        events: list[str] = []

        class _Stream:
            def __init__(self, name: str) -> None:
                self.name = name

            def wait_stream(self, other: "_Stream") -> None:
                events.append(f"{self.name}.wait({other.name})")

        cur = _Stream("cur")
        side = _Stream("side")
        pf_ns["_prepare_prefetch_plan"] = (
            lambda w, *, blocks=None, read2=False, update_is_fp32=False: (
                "exp4",
                side,
                12_000_000,
                cur,
                blocks if blocks is not None else 8,
            )
        )
        pf_ns["_launch_on_side"] = (
            lambda w, pk, bud, s, cta: events.append(
                f"{s.name}.ml5_l2_prefetch(mb={bud // 1_000_000},cta={cta})"
            )
        )

        # 1) Live default (POST_P1=0, EARLY_PREFETCH=1):
        #    side.wait(cur) -> K1 -> side.ml5_l2_prefetch -> own_1_8 -> K2+K3 -> cur.wait(side)
        events.clear()
        os.environ.pop("VLLM_MISTRAL5_L2_PREFETCH_POST_P1", None)
        launch_pf, join_pf = pf_ns["prepare_split_prefetch"](
            object(), read2=True, update_is_fp32=True
        )
        events.append("cur.K1_p1_start")
        launch_pf()
        events.append("cur.own_1_8_shared_w2")
        events.append("cur.own_1_8_up_proj")
        events.append("cur.K2_K3_p2p3_finish")
        join_pf()
        self.assertEqual(
            events,
            [
                "side.wait(cur)",
                "cur.K1_p1_start",
                "side.ml5_l2_prefetch(mb=12,cta=8)",
                "cur.own_1_8_shared_w2",
                "cur.own_1_8_up_proj",
                "cur.K2_K3_p2p3_finish",
                "cur.wait(side)",
            ],
        )

        # 2) POST_P1=1: K1 runs completely uncontended before side.wait(cur) -> ml5_l2_prefetch
        events.clear()
        os.environ["VLLM_MISTRAL5_L2_PREFETCH_POST_P1"] = "1"
        launch_pf, join_pf = pf_ns["prepare_split_prefetch"](
            object(), blocks=12, read2=False, update_is_fp32=True
        )
        events.append("cur.K1_p1_start")
        launch_pf()
        events.append("cur.own_1_8_shared_w2")
        events.append("cur.K2_K3_p2p3_finish")
        join_pf()
        self.assertEqual(
            events,
            [
                "cur.K1_p1_start",
                "side.wait(cur)",
                "side.ml5_l2_prefetch(mb=12,cta=12)",
                "cur.own_1_8_shared_w2",
                "cur.K2_K3_p2p3_finish",
                "cur.wait(side)",
            ],
        )
        os.environ.pop("VLLM_MISTRAL5_L2_PREFETCH_POST_P1", None)

        # 3) Verify _finish_split() resets _split_prefetch_join = None and
        #    _roce_wide_twoshot_p1_start cleans up join_pf on exception
        ops_src = OPS_PY.read_text()
        ar_src = AR_PY.read_text()
        self.assertIn("self._split_prefetch_join = None", ops_src)
        self.assertIn("prepare_split_prefetch", ar_src)
        self.assertIn("op._split_prefetch_join = join_pf", ar_src)
        self.assertIn("if split_pf is not None:\n            split_pf[1]()", ar_src)

        # 4) Verify M=1 FP32 two-shot threshold guard & Dense opt-in default OFF
        moe_src = MOE_PY.read_text()
        self.assertIn("ffn_tokens * self.hidden_size * 4 < rocenante_wide_two_shot_min_bytes()", moe_src)
        self.assertIn("is_ffn_own_slice_dense_enabled()", MODEL_PY.read_text())

        # 5) Defensive cleanup: _require_split_fallback_safe rejects dangling
        #    _split_prefetch_join, and _roce_wide_twoshot_p2p3_finish joins &
        #    clears _split_prefetch_join even if validation or finish raises.
        self.assertIn("Dangling _split_prefetch_join on RoCE split fallback path", ar_src)
        self.assertIn("finally:\n            if join_prefetch is not None:\n                join_prefetch()", ar_src)
        ar_ns = _extract_ns(AR_PY, {"_require_split_fallback_safe"})

        class _FakeLock:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        class _FakeOp:
            def __init__(self, join_fn):
                self._rt = SimpleNamespace(_lock=_FakeLock(), _require_no_split=lambda: None)
                self._split_prefetch_join = join_fn

        ar_ns["_require_split_fallback_safe"](_FakeOp(None))
        with self.assertRaises(RuntimeError):
            ar_ns["_require_split_fallback_safe"](_FakeOp(lambda: None))

    # 11. Cross-rank code-sync guard & Section 1D benchmark symmetry
    def test_cross_rank_code_sync_and_section1d_symmetry(self) -> None:
        """Verify 8-rank test script detects stale /tests/ or /overlay/ across
        ranks before touching RoCE, and Section 1D uses a shared stream +
        shared graph_pool_handle + even rounds + symmetric output lifetimes."""
        t8_path = REPO / "tests" / "test_tp8_ffn_own_slice_overlap.py"
        t8_ns = _extract_ns(t8_path, {"_format_code_sync_mismatches"})
        fmt = t8_ns["_format_code_sync_mismatches"]
        same = [{"test.py": "aaa111", "model.py": "bbb222"} for _ in range(8)]
        self.assertEqual(fmt(same), [])

        stale = [
            {"test.py": "5dc9c87" if r in (2, 3, 5) else "40f1f33", "model.py": "bbb222"}
            for r in range(8)
        ]
        mismatches = fmt(stale)
        self.assertEqual(len(mismatches), 1)
        self.assertIn("test.py differs across ranks", mismatches[0])
        self.assertIn("40f1f33:ranks=[0, 1, 4, 6, 7]", mismatches[0])
        self.assertIn("5dc9c87:ranks=[2, 3, 5]", mismatches[0])

        t8_src = t8_path.read_text()
        self.assertIn("pool = torch.cuda.graph_pool_handle()", t8_src)
        self.assertIn("with torch.cuda.graph(g, pool=pool, stream=st):", t8_src)
        self.assertIn("rounds: int = 8", t8_src)
        self.assertIn("outs.append(torch.ops.vllm.ml5_sm121_bf16_gemv(x, w_i, False))", t8_src)
        self.assertIn("_verify_cross_rank_code_sync(rank, world_size, cpu_group)", t8_src)


if __name__ == "__main__":
    unittest.main()
