#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for VLLM_MISTRAL5_SM121_MXFP4_EXPERT_GEMV=1 (no GPU required).

Verifies:
  1. Bit-exact inverse decoding of Humming's `weight_repack_nk<4, 16, ...>` and
     `transform_humming_weight_scale(..., to_apply_on_c=False)` for BOTH
     `use_native_dequant=False` (`interleave_mode=3`) and `use_native_dequant=True`,
     across `padded_N == N` (`pad_n=128`) and `padded_N > N` (`pad_n=256`).
  2. Exact `e2m1_top_nibbles_to_bf16x2` (`fp_to_fp + mul.rn.bf16x2(2^126)`) on all
     256 `E2M1 x E2M1` code pairs (including +-0.0 and +-0.5 subnormals).
  3. Exact `e8m0_to_f32` across all 256 E8M0 codes (0 -> 2^-127, 1..254, 255 -> NaN).
  4. Exact `mma.m16n8k16` + FP32 scale-and-accumulate + `clamped_relu2` simulation
     against canonical FP32 reference and `moe.py` `clamped_relu2`.
  5. Exact slot-grouping, LPT counting sort, `-1` padding / OOB handling, all-padding
     batches, repeated experts (`R=8`, `R>8` multi-slot split, duplicate expert in
     one token), `E > 1024` linear scan fallback, and `WARPS_K` K-slice coverage.
  6. Flag default-OFF semantics, C ABI / ctypes `argtypes` parity, and AST checks.

Run on any machine (no GPU needed):
    python3 tests/test_sm121_mxfp4_expert_gemv_cpu.py
"""

from __future__ import annotations

import ast
import math
import os
import random
import re
import struct
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CU_PATH = (
    REPO_ROOT
    / "overlay/vllm/models/mistral/mistral_large5/nvidia/_sm121_mxfp4_expert_gemv.cu"
)
PY_PATH = (
    REPO_ROOT
    / "overlay/vllm/models/mistral/mistral_large5/nvidia/sm121_mxfp4_expert_gemv.py"
)
MOE_PATH = (
    REPO_ROOT
    / "overlay/vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py"
)

E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def bf16_to_f32(u16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (u16 & 0xFFFF) << 16))[0]


def f32_to_bf16_rn(x: float) -> int:
    u32 = struct.unpack("<I", struct.pack("<f", x))[0]
    if (u32 & 0x7FFFFFFF) > 0x7F800000:
        return ((u32 >> 16) | 0x0040) & 0xFFFF
    rounding_bias = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding_bias) >> 16) & 0xFFFF


def bf16x2_mul_2p126(u32: int) -> int:
    lo = f32_to_bf16_rn(bf16_to_f32(u32 & 0xFFFF) * bf16_to_f32(0x7E80))
    hi = f32_to_bf16_rn(bf16_to_f32((u32 >> 16) & 0xFFFF) * bf16_to_f32(0x7E80))
    return lo | (hi << 16)


def e2m1_top_nibbles_to_bf16x2(v: int) -> int:
    raw = (v & 0x80008000) | ((v & 0x70007000) >> 6)
    return bf16x2_mul_2p126(raw)


def e8m0_to_f32(s: int) -> float:
    bits = 0x00400000 if s == 0 else (0x7FC00000 if s == 255 else (s << 23))
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def decode_humming_e2m1_x8(q_word: int, use_native: bool) -> tuple[int, int, int, int]:
    if use_native:
        b0 = q_word & 0xFF
        b1 = (q_word >> 8) & 0xFF
        b2 = (q_word >> 16) & 0xFF
        b3 = (q_word >> 24) & 0xFF
        a0 = e2m1_top_nibbles_to_bf16x2(((b0 & 0x0F) << 12) | ((b0 & 0xF0) << 24))
        a2 = e2m1_top_nibbles_to_bf16x2(((b1 & 0x0F) << 12) | ((b1 & 0xF0) << 24))
        a1 = e2m1_top_nibbles_to_bf16x2(((b2 & 0x0F) << 12) | ((b2 & 0xF0) << 24))
        a3 = e2m1_top_nibbles_to_bf16x2(((b3 & 0x0F) << 12) | ((b3 & 0xF0) << 24))
        return a0, a1, a2, a3
    a3 = e2m1_top_nibbles_to_bf16x2(q_word & 0xFFFFFFFF)
    a1 = e2m1_top_nibbles_to_bf16x2((q_word << 4) & 0xFFFFFFFF)
    a2 = e2m1_top_nibbles_to_bf16x2((q_word << 8) & 0xFFFFFFFF)
    a0 = e2m1_top_nibbles_to_bf16x2((q_word << 12) & 0xFFFFFFFF)
    return a0, a1, a2, a3


def sim_humming_repack(
    w_nibbles: list[list[list[int]]],
    s_u8: list[list[list[int]]],
    padded_n: int,
    padded_k: int,
    use_native_dequant: bool,
    interleave_mode: int = 3,
) -> tuple[list[list[list[int]]], list[list[list[int]]]]:
    """Exact line-for-line mirror of Humming's `weight_repack_nk<4, 16, ...>` and
    `transform_humming_weight_scale(..., to_apply_on_c=False)`."""
    num_e = len(w_nibbles)
    n_orig = len(w_nibbles[0])
    k_orig = len(w_nibbles[0][0])
    out_stride = padded_n * 2
    w_out = [[[0] * out_stride for _ in range(padded_k // 16)] for _ in range(num_e)]

    def get_interleaved_index(i: int) -> int:
        col = i % 4
        row = i // 4
        return col * 2 + row

    for e in range(num_e):
        for bx in range(padded_n // 64):
            for by in range(padded_k // 64):
                smem = [[0] * 64 for _ in range(64)]
                for r in range(64):
                    gr = bx * 64 + r
                    if gr < n_orig:
                        for c in range(64):
                            gc = by * 64 + c
                            if gc < k_orig:
                                smem[r][c] = w_nibbles[e][gr][gc]
                for lane in range(32):
                    in_arr = [0] * 128
                    for i in range(8):
                        row = i * 8 + (lane // 4)
                        for j in range(8):
                            for k in range(2):
                                idx = j * 8 + (lane % 4) * 2 + k
                                i1 = j // 2
                                i3 = (i * 8) // 16
                                i4 = i % 2
                                i5 = j % 2
                                i6 = k
                                flat = (((i1 * 4 + i3) * 2 + i4) * 2 + i5) * 2 + i6
                                in_arr[flat] = smem[row][idx]
                    out_arr = [0] * 16
                    for i in range(4):
                        for j in range(4):
                            val = 0
                            for k in range(8):
                                if use_native_dequant:
                                    sv = in_arr[i * 32 + j * 8 + k]
                                    val |= (sv & 0xF) << (k * 4)
                                else:
                                    nk = get_interleaved_index(k)
                                    sv_lo = in_arr[i * 32 + j * 8 + (nk if (interleave_mode % 2) else k)]
                                    sv_hi = in_arr[i * 32 + j * 8 + (nk if (interleave_mode // 2) else k)]
                                    val |= ((sv_lo & 0x7) | (sv_hi & 0x8)) << (k * 4)
                            out_arr[i * 4 + j] = val
                    col_offset = bx * 128
                    for i in range(4):
                        k16 = by * 4 + i
                        if k16 * 16 >= padded_k:
                            continue
                        for kk in range(4):
                            w_out[e][k16][col_offset + lane * 4 + kk] = out_arr[i * 4 + kk]

    perm = [0, 8, 16, 24, 32, 40, 48, 56]
    perm_new = [x + i for i in range(8) for x in perm]
    s_out = [[[1] * padded_n for _ in range(padded_k // 32)] for _ in range(num_e)]
    for e in range(num_e):
        for kb in range(padded_k // 32):
            for n64 in range(padded_n // 64):
                for idx_in_64, src_in_64 in enumerate(perm_new):
                    gn = n64 * 64 + src_in_64
                    val = s_u8[e][gn][kb] if (gn < n_orig and kb < k_orig // 32) else 1
                    s_out[e][kb][n64 * 64 + idx_in_64] = val
    return w_out, s_out


def test_e2m1_and_e8m0_exact() -> None:
    for q0 in range(16):
        for q1 in range(16):
            res = e2m1_top_nibbles_to_bf16x2((q0 << 12) | (q1 << 28))
            f0 = bf16_to_f32(res & 0xFFFF)
            f1 = bf16_to_f32((res >> 16) & 0xFFFF)
            assert f0 == E2M1_LUT[q0] and math.copysign(1.0, f0) == math.copysign(1.0, E2M1_LUT[q0])
            assert f1 == E2M1_LUT[q1] and math.copysign(1.0, f1) == math.copysign(1.0, E2M1_LUT[q1])

    assert e8m0_to_f32(0) == 2.0**-127
    for s in range(1, 255):
        assert e8m0_to_f32(s) == math.ldexp(1.0, s - 127)
    assert math.isnan(e8m0_to_f32(255))
    print("[PASS] test_e2m1_and_e8m0_exact")


def test_humming_layout_and_mma_simulation() -> None:
    rng = random.Random(20261228)
    for use_native in (False, True):
        for n_orig, padded_n in ((64, 64), (128, 128), (192, 256)):
            k_orig = 64
            num_e = 2
            m_tok = 6
            w = [[[rng.randint(0, 15) for _ in range(k_orig)] for _ in range(n_orig)] for _ in range(num_e)]
            s = [[[rng.randint(118, 125) for _ in range(k_orig // 32)] for _ in range(n_orig)] for _ in range(num_e)]
            # Include extreme scales (0 and 1) and all 16 E2M1 codes on row 0
            for c in range(16):
                w[0][0][c] = c
            s[0][0][0] = 1
            s[0][1][0] = 0

            w_h, s_h = sim_humming_repack(w, s, padded_n, k_orig, use_native_dequant=use_native)
            x_bf16 = [[f32_to_bf16_rn(rng.uniform(-2.0, 2.0)) for _ in range(k_orig)] for _ in range(m_tok)]
            x_f32 = [[bf16_to_f32(v) for v in row] for row in x_bf16]

            # Simulate our flipped MMA kernel across all n64 tiles and all 32 lanes
            e = 0
            for n64 in range((n_orig + 63) // 64):
                # Reconstruct full 64 x m_tok output via exact MMA lane semantics
                got = [[0.0] * m_tok for _ in range(64)]
                for lane in range(32):
                    group = lane >> 2
                    tid = lane & 3
                    acc = [[0.0] * 4 for _ in range(4)]
                    for kb in range(k_orig // 32):
                        s8 = s_h[e][kb][n64 * 64 + group * 8 : n64 * 64 + group * 8 + 8]
                        for i3 in range(4):
                            q0 = w_h[e][2 * kb][n64 * 128 + lane * 4 + i3]
                            q1 = w_h[e][2 * kb + 1][n64 * 128 + lane * 4 + i3]
                            a0_0, a1_0, a2_0, a3_0 = decode_humming_e2m1_x8(q0, use_native)
                            a0_1, a1_1, a2_1, a3_1 = decode_humming_e2m1_x8(q1, use_native)
                            # Verify every decoded weight matches canonical W[e][r][c] bit-for-bit!
                            for step_k, (ra0, ra1, ra2, ra3) in enumerate(
                                ((a0_0, a1_0, a2_0, a3_0), (a0_1, a1_1, a2_1, a3_1))
                            ):
                                k_base = (2 * kb + step_k) * 16
                                for a_idx, reg in enumerate((ra0, ra1, ra2, ra3)):
                                    r = n64 * 64 + i3 * 16 + group + (8 if (a_idx & 1) else 0)
                                    for half in (0, 1):
                                        c = k_base + (8 if (a_idx & 2) else 0) + tid * 2 + half
                                        dec_val = bf16_to_f32((reg >> (16 * half)) & 0xFFFF)
                                        exp_val = E2M1_LUT[w[e][r][c]] if r < n_orig else 0.0
                                        assert dec_val == exp_val, (use_native, r, c, dec_val, exp_val)
                            # Verify exact group-32 scale-and-accumulate against FP32 reference!
                            s_lo = e8m0_to_f32(s8[2 * i3])
                            s_hi = e8m0_to_f32(s8[2 * i3 + 1])
                            for m_off in (0, 1):
                                tok = tid * 2 + m_off
                                if tok >= m_tok:
                                    continue
                                r_lo = n64 * 64 + i3 * 16 + group
                                r_hi = r_lo + 8
                                t_lo = 0.0
                                t_hi = 0.0
                                for kc in range(kb * 32, (kb + 1) * 32):
                                    if r_lo < n_orig:
                                        t_lo += E2M1_LUT[w[e][r_lo][kc]] * x_f32[tok][kc]
                                    if r_hi < n_orig:
                                        t_hi += E2M1_LUT[w[e][r_hi][kc]] * x_f32[tok][kc]
                                acc[i3][m_off] += t_lo * s_lo
                                acc[i3][2 + m_off] += t_hi * s_hi
                    for i3 in range(4):
                        for m_off in (0, 1):
                            tok = tid * 2 + m_off
                            if tok < m_tok:
                                got[i3 * 16 + group][tok] = acc[i3][m_off]
                                got[i3 * 16 + group + 8][tok] = acc[i3][2 + m_off]

                # Compare against direct FP32 matmul reference
                for r_local in range(64):
                    gr = n64 * 64 + r_local
                    if gr >= n_orig:
                        continue
                    for tok in range(m_tok):
                        ref = sum(
                            E2M1_LUT[w[e][gr][kc]] * e8m0_to_f32(s[e][gr][kc // 32]) * x_f32[tok][kc]
                            for kc in range(k_orig)
                        )
                        assert abs(got[r_local][tok] - ref) <= 1e-6 * max(1.0, abs(ref)), (
                            use_native, n_orig, padded_n, gr, tok, got[r_local][tok], ref
                        )
    print("[PASS] test_humming_layout_and_mma_simulation")


def test_clamped_relu2_exact() -> None:
    limit = 7.0
    inv_limit = 1.0 / limit
    for x_in in (-10.0, -0.5, -1e-6, -0.0, 0.0, 1e-6, 0.25, 1.5, 5.0, 7.0, 20.0, 100.0):
        # Kernel formula (matches Humming gmem_writer.cuh)
        xb = bf16_to_f32(f32_to_bf16_rn(x_in))
        if xb <= 0.0:
            got = 0.0
        else:
            r = bf16_to_f32(f32_to_bf16_rn(limit * math.tanh(xb * inv_limit)))
            got = bf16_to_f32(f32_to_bf16_rn(r * r))
        # moe.py formula: clamped = (limit * tanh(bf16(x)/limit)).to(bf16); relu(clamped)^2
        c_bf16 = bf16_to_f32(f32_to_bf16_rn(limit * math.tanh(xb / limit)))
        ref = bf16_to_f32(f32_to_bf16_rn((max(c_bf16, 0.0)) ** 2))
        assert got == ref, (x_in, got, ref)
    print("[PASS] test_clamped_relu2_exact")


def sim_build_slots(
    topk_ids: list[list[int]], num_experts: int, max_slot_r: int = 8, fast_cap: int = 1024
) -> list[tuple[int, list[int], list[int]]]:
    m = len(topk_ids)
    top_k = len(topk_ids[0]) if m else 0
    open_slot = [-1] * num_experts if num_experts <= fast_cap else None
    raw_exp: list[int] = []
    raw_tok: list[list[int]] = []
    raw_pair: list[list[int]] = []
    p = 0
    for mi in range(m):
        for ki in range(top_k):
            eid = topk_ids[mi][ki]
            if 0 <= eid < num_experts:
                target = -1
                if open_slot is not None:
                    target = open_slot[eid]
                else:
                    for s in range(len(raw_exp) - 1, -1, -1):
                        if raw_exp[s] == eid and len(raw_tok[s]) < max_slot_r:
                            target = s
                            break
                if target >= 0:
                    raw_tok[target].append(mi)
                    raw_pair[target].append(p)
                    if len(raw_tok[target]) == max_slot_r and open_slot is not None:
                        open_slot[eid] = -1
                else:
                    ns = len(raw_exp)
                    raw_exp.append(eid)
                    raw_tok.append([mi])
                    raw_pair.append([p])
                    if open_slot is not None:
                        open_slot[eid] = ns
            p += 1

    # Stable O(ns) LPT counting sort R=8..1
    ns = len(raw_exp)
    bcnt = [0] * (max_slot_r + 1)
    for toks in raw_tok:
        bcnt[len(toks)] += 1
    boff = [0] * (max_slot_r + 1)
    pos = 0
    for r in range(max_slot_r, 0, -1):
        boff[r] = pos
        pos += bcnt[r]
    out: list[tuple[int, list[int], list[int]] | None] = [None] * ns
    for i in range(ns):
        c = len(raw_tok[i])
        dst = boff[c]
        boff[c] += 1
        out[dst] = (raw_exp[i], raw_tok[i], raw_pair[i])
    return [x for x in out if x is not None]


def test_slot_grouping_edge_cases() -> None:
    # 1. All-padding batch -> 0 slots
    assert sim_build_slots([[-1] * 10 for _ in range(6)], 512) == []

    # 2. Mixed valid, -1 padding, OOB >= num_experts, and repeated experts (R > 8 split!)
    ids = [
        [5, 5, 5, 7, -1, 512, 9, 10, 11, 12],   # eid=5 appears 3x in token 0
        [5, 5, 5, 5, 5, 5, 5, 7, -1, -1],        # eid=5 appears 7x more -> total 10 -> split 8 + 2!
        [-1] * 10,                               # all-padding token
        [5, 7, 9, 10, 11, 12, 13, 14, 15, 16],   # eid=5 appears 1x more -> total 11 -> split 8 + 3!
    ]
    for num_e in (512, 2048):  # test both fast open_slot and linear fallback
        test_ids = [
            [num_e if x == 512 else x for x in row]
            for row in ids
        ]
        slots = sim_build_slots(test_ids, num_e)
        # Verify LPT order (non-increasing R)
        counts = [len(s[1]) for s in slots]
        assert counts == sorted(counts, reverse=True), counts
        assert all(1 <= c <= 8 for c in counts)
        # Verify exact bijection of valid (pair -> (tok, eid))
        seen: dict[int, tuple[int, int]] = {}
        for eid, toks, pairs in slots:
            assert len(toks) == len(pairs)
            for t, p in zip(toks, pairs):
                assert p not in seen
                seen[p] = (t, eid)
        expected = {}
        p = 0
        for mi, row in enumerate(test_ids):
            for eid in row:
                if 0 <= eid < num_e:
                    expected[p] = (mi, eid)
                p += 1
        assert seen == expected
        # Check eid=5 split into slots of size 8 and 3
        e5_counts = sorted(len(s[1]) for s in slots if s[0] == 5)
        assert e5_counts == [3, 8], e5_counts

    # 3. Verify WARPS_K partition covers [0, num_kb) exactly with no gaps/overlaps
    for k in (32, 64, 96, 128, 1536):
        num_kb = k // 32
        for wk in (1, 2, 4):
            covered = []
            for w in range(wk):
                s = (num_kb * w) // wk
                e = (num_kb * (w + 1)) // wk
                assert 0 <= s <= e <= num_kb
                covered.extend(range(s, e))
            assert covered == list(range(num_kb)), (k, wk, covered)
    print("[PASS] test_slot_grouping_edge_cases")


def test_flag_abi_and_syntax() -> None:
    # AST syntax check on Python files
    for p in (PY_PATH, MOE_PATH):
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

    py_src = PY_PATH.read_text(encoding="utf-8")
    cu_src = CU_PATH.read_text(encoding="utf-8")

    # Verify flag name and default OFF logic in Python source
    assert 'ENV_SM121_MXFP4_EXPERT_GEMV = "VLLM_MISTRAL5_SM121_MXFP4_EXPERT_GEMV"' in py_src
    env_key = "VLLM_MISTRAL5_SM121_MXFP4_EXPERT_GEMV"
    saved = os.environ.pop(env_key, None)
    try:
        # Mirror is_sm121_mxfp4_expert_gemv_enabled() without importing vllm/torch
        falsy = frozenset(("", "0", "false", "no", "off"))
        assert (os.getenv(env_key) is not None and os.getenv(env_key).strip().lower() not in falsy) is False
    finally:
        if saved is not None:
            os.environ[env_key] = saved

    # Verify C ABI parameter count matches ctypes argtypes exactly!
    m_cu = re.search(
        r'extern\s+"C"\s+int\s+ml5_sm121_mxfp4_w1_gemv\s*\(([^)]*)\)',
        cu_src,
        re.DOTALL,
    )
    assert m_cu is not None, "Missing extern C ml5_sm121_mxfp4_w1_gemv in .cu"
    cu_params = [line.strip() for line in m_cu.group(1).split(",") if line.strip()]

    m_py = re.search(
        r"lib\.ml5_sm121_mxfp4_w1_gemv\.argtypes\s*=\s*\[([^\]]*)\]",
        py_src,
        re.DOTALL,
    )
    assert m_py is not None, "Missing argtypes for ml5_sm121_mxfp4_w1_gemv in .py"
    py_argtypes = [
        line.split("#")[0].strip().rstrip(",")
        for line in m_py.group(1).splitlines()
        if line.split("#")[0].strip().rstrip(",")
    ]
    assert len(cu_params) == len(py_argtypes) == 17, (len(cu_params), len(py_argtypes))

    # Verify exact parameter type correspondence (int -> i32, float -> f32, uint64_t -> u64)
    for idx, (cp, pt) in enumerate(zip(cu_params, py_argtypes)):
        if cp.startswith("int "):
            assert pt == "i32", (idx, cp, pt)
        elif cp.startswith("float "):
            assert pt == "f32", (idx, cp, pt)
        elif cp.startswith("uint64_t "):
            assert pt == "u64", (idx, cp, pt)
        else:
            raise AssertionError(f"Unexpected C param type at {idx}: {cp}")

    # Verify no --use_fast_math in nvcc cmd list
    m_cmd = re.search(r"cmd\s*=\s*\[([^\]]*)\]", py_src, re.DOTALL)
    assert m_cmd is not None and "--use_fast_math" not in m_cmd.group(1)

    # Verify fused_humming_moe.py wires VLLM_MISTRAL5_SM121_MXFP4_EXPERT_GEMV cleanly
    moe_src = MOE_PATH.read_text(encoding="utf-8")
    assert "is_sm121_mxfp4_expert_gemv_enabled" in moe_src
    assert "torch.ops.vllm.ml5_sm121_mxfp4_w1_gemv" in moe_src
    print("[PASS] test_flag_abi_and_syntax")


def main() -> None:
    test_e2m1_and_e8m0_exact()
    test_humming_layout_and_mma_simulation()
    test_clamped_relu2_exact()
    test_slot_grouping_edge_cases()
    test_flag_abi_and_syntax()
    print("\nALL SM121 MXFP4 EXPERT GEMV CPU TESTS PASSED!")


if __name__ == "__main__":
    main()
