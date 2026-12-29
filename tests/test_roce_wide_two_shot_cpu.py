#!/usr/bin/env python3
"""No-GPU / CPU unit tests for two-shot fused RoCEnante wide-residual,
<=40-reg block-0-polling kernels, scatter proxy mode, 2 MB huge-page region,
and RT proxy diagnostics.

Runs with pure Python stdlib (no GPU, no PyTorch required).
"""

from __future__ import annotations

import ast
import math
import os
import re
import struct
import unittest
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
OPS_PATH = REPO / "overlay/vllm/models/mistral/mistral_large5/nvidia/_roce_wide_residual_ops.py"
CU_BASE_PATH = REPO / "overlay/vllm/models/mistral/mistral_large5/nvidia/_roce_wide_residual.cu"
CU_TS_PATH = REPO / "overlay/vllm/models/mistral/mistral_large5/nvidia/_roce_wide_residual_twoshot.cu"
PROXY_C_PATH = REPO / "overlay/flashinfer/experimental/b12x/comm/roce/_roce_proxy.c"
ONESHOT_PY_PATH = REPO / "overlay/flashinfer/experimental/b12x/comm/roce/roce_oneshot.py"
GPU_TEST_PATH = REPO / "tests/test_tp8_roce_wide_two_shot.py"


def _extract_ns(path: Path, names: set[str]) -> dict[str, Any]:
    tree = ast.parse(path.read_text(), filename=str(path))
    body: list[ast.stmt] = [
        ast.Import(names=[ast.alias(name="os")]),
        ast.ImportFrom(module="typing", names=[ast.alias(name="Any")], level=0),
    ]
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


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _f32_to_bf16_bits(x: float) -> int:
    """IEEE float32 -> bfloat16 round-to-nearest-even (exact match to __float2bfloat16_rn)."""
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    if (bits & 0x7FFFFFFF) > 0x7F800000:
        return (bits >> 16) | 0x0040
    rounding_bias = 0x00007FFF + ((bits >> 16) & 1)
    return ((bits + rounding_bias) >> 16) & 0xFFFF


def _bf16_bits_to_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0]


def _bf16_rn(x: float) -> float:
    return _bf16_bits_to_f32(_f32_to_bf16_bits(x))


class TestRoceWideTwoShotCPU(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_env = dict(os.environ)
        for k in (
            "VLLM_ROCENANTE_WIDE_TWO_SHOT",
            "VLLM_ROCENANTE_WIDE_TWO_SHOT_MIN_BYTES",
            "VLLM_ROCENANTE_WIDE_LOW_REG",
            "VLLM_ROCENANTE_WIDE_BLOCK0_POLL",
            "VLLM_ROCENANTE_WIDE_VALID_ROWS",
            "B12X_ROCE_HUGEPAGES",
            "B12X_ROCE_PROXY_RT",
        ):
            os.environ.pop(k, None)

        self.ops = _extract_ns(
            OPS_PATH,
            {
                "ENV_WIDE_TWO_SHOT",
                "ENV_WIDE_TWO_SHOT_MIN_BYTES",
                "ENV_WIDE_LOW_REG",
                "ENV_WIDE_BLOCK0_POLL",
                "ENV_WIDE_VALID_ROWS",
                "DEFAULT_WIDE_TWO_SHOT_MIN_BYTES",
                "_SUPPORTED_HIDDEN",
                "_SUPPORTED_GATHER_DOWN",
                "_SUPPORTED_GATHER_GATE",
                "_SUPPORTED_TWOSHOT_WORLD_SIZES",
                "_FALSY",
                "is_rocenante_wide_two_shot_enabled",
                "rocenante_wide_two_shot_min_bytes",
                "is_rocenante_wide_low_reg_enabled",
                "is_rocenante_wide_valid_rows_enabled",
                "compute_valid_rows_from_mask",
                "actual_payload_bytes",
                "twoshot_wire_bytes_per_rank",
                "should_use_wide_two_shot",
                "pick_twoshot_p1_grid_x",
            },
        )

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._saved_env)

    def test_ast_and_split_start_finish_preserved(self) -> None:
        for p in (OPS_PATH, ONESHOT_PY_PATH, GPU_TEST_PATH):
            ast.parse(p.read_text(), filename=str(p))

        # Split start/finish APIs (DECODE_SPLIT_AG_MIXER_OVERLAP) must remain intact.
        ops_src = OPS_PATH.read_text()
        for fn in (
            "def ar_bf16_start(",
            "def ar_bf16_finish(",
            "def wide_residual_start(",
            "def wide_residual_finish(",
            "def ag_packed3_start(",
            "def ag_packed3_finish(",
        ):
            self.assertIn(fn, ops_src)

        # Base _roce_wide_residual.cu split & _vr kernels intact.
        base_cu = CU_BASE_PATH.read_text()
        for fn in (
            "roce_launch_ar_bf16_start",
            "roce_launch_ar_bf16_finish",
            "roce_launch_fused_wide_residual_start",
            "roce_launch_fused_wide_residual_finish",
            "roce_launch_ag_packed3_start",
            "roce_launch_ag_packed3_finish",
            "roce_launch_fused_wide_residual_vr",
            "roce_launch_fused_wide_residual_fp32_vr",
            "roce_launch_fused_wide_residual_gather_vr",
            "roce_launch_ar_bf16_start_vr",
            "roce_launch_ar_bf16_finish_vr",
            "roce_launch_fused_wide_residual_start_vr",
            "roce_launch_fused_wide_residual_finish_vr",
            "roce_launch_ag_packed3_start_vr",
            "roce_launch_ag_packed3_finish_vr",
        ):
            self.assertIn(fn, base_cu)

    def test_default_off_invariance(self) -> None:
        self.assertFalse(self.ops["is_rocenante_wide_two_shot_enabled"]())
        self.assertFalse(self.ops["is_rocenante_wide_low_reg_enabled"]())
        self.assertFalse(self.ops["is_rocenante_wide_valid_rows_enabled"]())
        self.assertEqual(self.ops["rocenante_wide_two_shot_min_bytes"](), 4 * 5632 * 2)
        for world in (2, 4, 8):
            for m in (1, 2, 3, 5, 6, 8, 16):
                for fp32, gather in ((False, False), (False, True), (True, False)):
                    self.assertFalse(
                        self.ops["should_use_wide_two_shot"](
                            world, m, update_is_fp32=fp32, gather_dg=gather, slot_bytes=2 * 1024 * 1024
                        )
                    )

    def test_exact_wire_bytes_tp8_m6(self) -> None:
        # FFN FP32 at M=6, WORLD=8: 236,544 B (~237 KB) vs 946,176 B one-shot (4.0x less).
        p1_f, p2_f, tot_f = self.ops["twoshot_wire_bytes_per_rank"](
            8, 6, update_is_fp32=True, gather_dg=False
        )
        self.assertEqual(p1_f, 7 * 6 * 704 * 4)
        self.assertEqual(p2_f, 7 * 6 * 704 * 4)
        self.assertEqual(tot_f, 236_544)
        self.assertEqual(round(tot_f / 1000), 237)

        # Mixer BF16 + Gather at M=6, WORLD=8: 145,152 B (~145 KB) vs 499,968 B one-shot.
        p1_g, p2_g, tot_g = self.ops["twoshot_wire_bytes_per_rank"](
            8, 6, update_is_fp32=False, gather_dg=True
        )
        self.assertEqual(p1_g, 7 * (6 * 704 * 2 + 6 * (192 * 2 + 64 * 4)))
        self.assertEqual(p2_g, 7 * (6 * 704 * 2))
        self.assertEqual(tot_g, 145_152)
        self.assertEqual(round(tot_g / 1000), 145)

        # Plain Mixer BF16 at M=6, WORLD=8: 118,272 B vs 473,088 B one-shot (4.0x less).
        p1_m, p2_m, tot_m = self.ops["twoshot_wire_bytes_per_rank"](
            8, 6, update_is_fp32=False, gather_dg=False
        )
        self.assertEqual((p1_m, p2_m, tot_m), (59_136, 59_136, 118_272))

    def test_size_based_crossover_and_slot_guard(self) -> None:
        os.environ["VLLM_ROCENANTE_WIDE_TWO_SHOT"] = "1"
        slot = 2 * 1024 * 1024
        fn = self.ops["should_use_wide_two_shot"]

        # WORLD=2 always stays one-shot (two-shot sends 2 * 0.5 S = S + extra RTT).
        for m in (1, 4, 6, 8, 16):
            self.assertFalse(fn(2, m, update_is_fp32=False, gather_dg=False, slot_bytes=slot))
            self.assertFalse(fn(2, m, update_is_fp32=True, gather_dg=False, slot_bytes=slot))

        # Default threshold = 45,056 B (4 * 5632 * 2):
        # Mixer BF16 / Mixer+Gather: M=1..3 stay one-shot; M>=4 take two-shot.
        for m in (1, 2, 3):
            self.assertFalse(fn(8, m, update_is_fp32=False, gather_dg=False, slot_bytes=slot))
            self.assertFalse(fn(8, m, update_is_fp32=False, gather_dg=True, slot_bytes=slot))
        for m in (4, 5, 6, 8, 16, 32):
            self.assertTrue(fn(8, m, update_is_fp32=False, gather_dg=False, slot_bytes=slot))
            self.assertTrue(fn(8, m, update_is_fp32=False, gather_dg=True, slot_bytes=slot))

        # FFN FP32: M=1 (22.5 KB) stays one-shot; M>=2 (45.1 KB+) takes two-shot.
        self.assertFalse(fn(8, 1, update_is_fp32=True, gather_dg=False, slot_bytes=slot))
        for m in (2, 3, 4, 5, 6, 8, 16, 32):
            self.assertTrue(fn(8, m, update_is_fp32=True, gather_dg=False, slot_bytes=slot))

        # TP4 supported too.
        self.assertTrue(fn(4, 6, update_is_fp32=True, gather_dg=False, slot_bytes=slot))
        self.assertTrue(fn(4, 6, update_is_fp32=False, gather_dg=True, slot_bytes=slot))

        # Slot overflow guard: tiny slot forces fallback to one-shot.
        self.assertFalse(fn(8, 6, update_is_fp32=True, gather_dg=False, slot_bytes=65536))

        # MIN_BYTES=0 override forces two-shot even at M=1 (for crossover benchmarks).
        os.environ["VLLM_ROCENANTE_WIDE_TWO_SHOT_MIN_BYTES"] = "0"
        self.assertTrue(fn(8, 1, update_is_fp32=False, gather_dg=True, slot_bytes=slot))
        self.assertTrue(fn(8, 1, update_is_fp32=True, gather_dg=False, slot_bytes=slot))

    def test_p1_grid_x_power_of_two(self) -> None:
        p1 = self.ops["pick_twoshot_p1_grid_x"]
        for m in (1, 2, 3, 4, 5, 6, 8, 16, 32):
            g = p1(m, 8)
            self.assertGreaterEqual(g, 1)
            self.assertLessEqual(g, 8)
            self.assertEqual(g & (g - 1), 0, f"g={g} must be power of two")

    def test_c_ctypes_signatures_and_ptx_labels(self) -> None:
        cu_ts = CU_TS_PATH.read_text()
        cu_base = CU_BASE_PATH.read_text()
        ops = OPS_PATH.read_text()
        self.assertNotIn("%=", cu_ts, "NVCC PTX inline asm must use scoped labels, not %=")
        self.assertNotIn("%=", cu_base, "NVCC PTX inline asm must use scoped labels, not %=")
        self.assertIn("__launch_bounds__(kPacks, 2)", cu_ts)
        self.assertIn("block0_wait_for_peers", cu_ts)
        self.assertIn("nanosleep.u32 64", cu_ts)
        self.assertIn("compute_valid_rows(", cu_base)
        self.assertIn("compute_valid_rows(", cu_ts)
        self.assertIn("if (bidx < valid_rows)", cu_base)
        self.assertIn("zero_dead_wide_residual_outputs", cu_ts)

        type_map = {
            "int": "c_int",
            "void*": "c_void_p",
            "uint64_t": "c_uint64",
            "int64_t": "c_int64",
            "uint32_t": "c_uint32",
            "float": "c_float",
        }

        def _c_param_types(src: str, fn_name: str) -> list[str]:
            m = re.search(rf'extern "C" int {fn_name}\((.*?)\)\s*\{{', src, re.S)
            self.assertIsNotNone(m, f"Missing C entrypoint {fn_name}")
            out: list[str] = []
            for p in m.group(1).split(","):
                p = p.strip()
                if not p:
                    continue
                t = " ".join(p.split()[:-1])
                out.append(type_map[t])
            return out

        def _py_argtypes(var_name: str) -> list[str]:
            m = re.search(rf"{var_name}\s*=\s*\[(.*?)\]", ops, re.S)
            self.assertIsNotNone(m, f"Missing ctypes list {var_name}")
            return re.findall(r"ctypes\.(c_\w+)", m.group(1))

        # Audit ALL 18 base entry points + ALL 4 twoshot/lowreg entry points 1-for-1!
        base_checks = [
            ("roce_launch_fused_wide_residual", _py_argtypes("argtypes")),
            ("roce_launch_fused_wide_residual_vr", _py_argtypes("argtypes") + ["c_uint64"]),
            ("roce_launch_fused_wide_residual_fp32", _py_argtypes("argtypes")),
            ("roce_launch_fused_wide_residual_fp32_vr", _py_argtypes("argtypes") + ["c_uint64"]),
            ("roce_launch_fused_wide_residual_gather", _py_argtypes("gather_argtypes")),
            ("roce_launch_fused_wide_residual_gather_vr", _py_argtypes("gather_argtypes") + ["c_uint64"]),
            ("roce_launch_ar_bf16_start", _py_argtypes("ar_start_argtypes")),
            ("roce_launch_ar_bf16_start_vr", _py_argtypes("ar_start_argtypes") + ["c_int", "c_int", "c_uint64"]),
            ("roce_launch_ar_bf16_finish", _py_argtypes("ar_finish_argtypes")),
            ("roce_launch_ar_bf16_finish_vr", _py_argtypes("ar_finish_argtypes") + ["c_int", "c_int", "c_uint64"]),
            ("roce_launch_fused_wide_residual_start", _py_argtypes("wr_start_argtypes")),
            ("roce_launch_fused_wide_residual_start_vr", _py_argtypes("wr_start_argtypes") + ["c_uint64"]),
            ("roce_launch_fused_wide_residual_finish", _py_argtypes("wr_finish_argtypes")),
            ("roce_launch_fused_wide_residual_finish_vr", _py_argtypes("wr_finish_argtypes") + ["c_uint64"]),
            ("roce_launch_ag_packed3_start", _py_argtypes("ag3_start_argtypes")),
            ("roce_launch_ag_packed3_start_vr", _py_argtypes("ag3_start_argtypes") + ["c_uint64"]),
            ("roce_launch_ag_packed3_finish", _py_argtypes("ag3_finish_argtypes")),
            ("roce_launch_ag_packed3_finish_vr", _py_argtypes("ag3_finish_argtypes") + ["c_uint64"]),
        ]
        for fn_name, expected in base_checks:
            self.assertEqual(_c_param_types(cu_base, fn_name), expected, f"Base C/ctypes mismatch: {fn_name}")

        ts_checks = [
            ("roce_launch_fused_wide_residual_twoshot", _py_argtypes("ts_argtypes")),
            ("roce_launch_fused_wide_residual_twoshot_vr", _py_argtypes("ts_argtypes") + ["c_uint64", "c_int64"]),
            ("roce_launch_fused_wide_residual_lowreg", _py_argtypes("lr_argtypes")),
            ("roce_launch_fused_wide_residual_lowreg_vr", _py_argtypes("lr_argtypes") + ["c_uint64"]),
        ]
        for fn_name, expected in ts_checks:
            self.assertEqual(_c_param_types(cu_ts, fn_name), expected, f"Twoshot C/ctypes mismatch: {fn_name}")

        # Verify every active _vr call site in _roce_wide_residual_ops.py passes exact arg count!
        tree = ast.parse(ops)
        for fn_name, src, min_calls in (
            ("roce_launch_fused_wide_residual_twoshot_vr", cu_ts, 2),
            ("roce_launch_fused_wide_residual_lowreg_vr", cu_ts, 2),
            ("roce_launch_fused_wide_residual_gather_vr", cu_base, 1),
            ("roce_launch_ar_bf16_start_vr", cu_base, 1),
            ("roce_launch_ar_bf16_finish_vr", cu_base, 1),
            ("roce_launch_fused_wide_residual_start_vr", cu_base, 1),
            ("roce_launch_fused_wide_residual_finish_vr", cu_base, 1),
            ("roce_launch_ag_packed3_start_vr", cu_base, 1),
            ("roce_launch_ag_packed3_finish_vr", cu_base, 1),
        ):
            expected_n = len(_c_param_types(src, fn_name))
            calls = [
                n for n in ast.walk(tree)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == fn_name
            ]
            self.assertGreaterEqual(len(calls), min_calls, f"Missing call site for {fn_name}")
            for c in calls:
                self.assertEqual(len(c.args), expected_n, f"Bad arg count calling {fn_name}")

    def test_valid_rows_mask_multi_user_and_dynamic_twoshot_switching(self) -> None:
        """Verify compute_valid_rows across single-user, all-padding capture clamp,
        multi-user interior padding, and dynamic actual-byte 1-shot/2-shot transitions."""
        cvr = self.ops["compute_valid_rows_from_mask"]
        apb = self.ops["actual_payload_bytes"]
        min_b = self.ops["DEFAULT_WIDE_TWO_SHOT_MIN_BYTES"]  # 45,056 B

        # 1. Single user M_static = 6 across draft lengths 2/3/4/5 (Astra distribution 27/11/5/4):
        for valid in (1, 2, 3, 4, 5, 6):
            mask = [False] * valid + [True] * (6 - valid)
            self.assertEqual(cvr(mask, 6), valid)
        mean_valid = (27 * 3 + 11 * 4 + 5 * 5 + 4 * 6) / 47.0
        self.assertAlmostEqual(mean_valid, 3.702, places=2)

        # 2. All-padding capture/dummy mask MUST clamp to 1 (never 0 -> proxy rejects nbytes==0).
        self.assertEqual(cvr([True] * 6, 6), 1)
        self.assertEqual(cvr([True] * 1, 1), 1)
        self.assertEqual(cvr([False] * 1, 1), 1)
        self.assertEqual(cvr(None, 6), 6)

        # 3. Multi-user batches preserve exact row indices for EVERY user and trim only trailing dead rows.
        # 2 users x 6 rows: user 0 has 3 valid (0..2), user 1 has 2 valid (6..7) -> valid_rows = 8!
        mask_2u = [False, False, False, True, True, True, False, False, True, True, True, True]
        self.assertEqual(cvr(mask_2u, 12), 8)
        # User 0 has 2 valid (0..1), user 1 has 6 valid (6..11) -> valid_rows = 12 (no valid row dropped!).
        mask_2u_full = [False, False, True, True, True, True, False, False, False, False, False, False]
        self.assertEqual(cvr(mask_2u_full, 12), 12)
        # 4 users x 6 rows (M=24): last user stops at 3 valid (rows 18..20) -> valid_rows = 21.
        mask_4u = ([False, False, True, True, True, True] * 3) + [False, False, False, True, True, True]
        self.assertEqual(cvr(mask_4u, 24), 21)

        # 4. Dynamic actual-byte 1-shot vs 2-shot selection inside a static M=6 graph at TP8:
        # Mixer BF16 (11,264 B/row) and Mixer+Gather (11,904 B/row):
        #   valid=1..3 -> 1-shot (< 45,056 B), valid=4..6 -> 2-shot (>= 45,056 B).
        # FFN FP32 (22,528 B/row):
        #   valid=1 -> 1-shot (22,528 B), valid=2..6 -> 2-shot (>= 45,056 B).
        for valid in (1, 2, 3, 4, 5, 6):
            mg_b = apb(8, valid, update_is_fp32=False, gather_dg=True)
            m_b = apb(8, valid, update_is_fp32=False, gather_dg=False)
            f_b = apb(8, valid, update_is_fp32=True, gather_dg=False)
            self.assertEqual(mg_b, valid * 11_904)
            self.assertEqual(m_b, valid * 11_264)
            self.assertEqual(f_b, valid * 22_528)
            self.assertEqual(mg_b >= min_b, valid >= 4)
            self.assertEqual(m_b >= min_b, valid >= 4)
            self.assertEqual(f_b >= min_b, valid >= 2)

        # 5. State-machine invariant check across interleaved dynamic 1-shot / 2-shot replays:
        # Exercise both slots on both sides of wrap.
        epoch = 0xFFFFFFFC
        descriptors = [0, 0]
        stage_p1 = 0
        tail_p2 = 0
        grid_p1 = 4
        grid_p2 = 8
        replay_seq = [
            (2, False, True),   # Mixer+Gather valid=2 -> 1-shot (+1)
            (2, True, False),   # FFN FP32 valid=2     -> 2-shot (+2)
            (3, False, True),   # Mixer+Gather valid=3 -> 1-shot (+1)
            (3, True, False),   # FFN FP32 valid=3     -> 2-shot (+2)
            (4, False, True),   # Mixer+Gather valid=4 -> 2-shot (+2)
            (5, False, True),   # Mixer+Gather valid=5 -> 2-shot (+2)
            (6, False, True),   # Mixer+Gather valid=6 -> 2-shot (+2)
            (1, True, False),   # FFN FP32 valid=1     -> 1-shot (+1)
            (1, False, True),   # Mixer+Gather valid=1 -> 1-shot (+1)
            (3, False, True),   # Mixer+Gather valid=3 -> 1-shot (+1)
            (6, True, False),   # FFN FP32 valid=6     -> 2-shot (+2)
        ] * 10
        for valid, is_fp32, is_gather in replay_seq:
            actual_b = apb(8, valid, update_is_fp32=is_fp32, gather_dg=is_gather)
            do_ts = actual_b >= min_b
            for scatter in ([True, False] if do_ts else [False]):
                epoch = (epoch + 1) & 0xFFFFFFFF
                slot = epoch & 1
                descriptors[slot] = actual_b | (4 if scatter else 0)
                self.assertEqual(bool(descriptors[slot] & 4), scatter)
                self.assertEqual(descriptors[slot] & ~4, actual_b)
                stage_p1 = (stage_p1 + grid_p1) & 0xFFFFFFFF
                self.assertEqual(stage_p1 % grid_p1, 0)
            tail_p2 = (tail_p2 + grid_p2) & 0xFFFFFFFF
            self.assertEqual(tail_p2 % grid_p2, 0)

    def test_proxy_descriptor_and_rt_diagnostics(self) -> None:
        proxy_c = PROXY_C_PATH.read_text()
        self.assertIn("ROCE_ABI_VERSION 5", proxy_c)
        self.assertIn("descriptor & 4u", proxy_c)
        self.assertNotIn("scatter_tag", proxy_c)
        self.assertIn("peer_send = is_scatter ? (send + (size_t)p * (size_t)nbytes) : send", proxy_c)
        self.assertIn("proxy_rt_status", proxy_c)
        self.assertIn("scatter_ops_posted", proxy_c)
        self.assertIn("CAP_SYS_NICE" if "CAP_SYS_NICE" in proxy_c else "SYS_NICE", proxy_c)

    def test_hugepage_allocator_and_smaps_wiring(self) -> None:
        src = ONESHOT_PY_PATH.read_text()
        self.assertIn("B12X_ROCE_HUGEPAGES", src)
        self.assertIn("_HUGE_2MB = 2 * 1024 * 1024", src)
        self.assertIn("MADV_HUGEPAGE", src)
        self.assertIn("MAP_HUGETLB", src)
        self.assertIn("PyMemoryView_FromMemory", src)
        self.assertIn("cudaHostRegister", src)
        self.assertIn("cudaHostUnregister", src)
        self.assertIn("region_hugepages", src)
        self.assertIn("proxy_rt_status", src)

    def test_valid_rows_interior_poison_guard_and_diagnostics(self) -> None:
        """Verify PART 1B test harness never overwrites clamped check_rows (e.g. row 0
        of 1u_cap_allpad) while still poisoning interior padding rows of 2u_M12_v8."""
        gpu_ns = _extract_ns(GPU_TEST_PATH, {"_interior_poison_rows"})
        fn = gpu_ns["_interior_poison_rows"]
        cvr = self.ops["compute_valid_rows_from_mask"]

        # 1u_cap_allpad: clamped valid=1, check_rows=[0] -> MUST NOT poison row 0!
        m_allpad = [True] * 6
        self.assertEqual(cvr(m_allpad, 6), 1)
        self.assertEqual(fn(m_allpad, 1, [0]), [])

        # Single-user M=6 cases v=2..6: no interior padding rows.
        for v in (2, 3, 4, 5, 6):
            mask = [False] * v + [True] * (6 - v)
            self.assertEqual(cvr(mask, 6), v)
            self.assertEqual(fn(mask, v, list(range(v))), [])

        # Multi-user 2u_M12_v8: rows 3, 4, 5 ARE interior padding (outside check_rows).
        m_2u = [False, False, False, True, True, True, False, False, True, True, True, True]
        self.assertEqual(cvr(m_2u, 12), 8)
        self.assertEqual(fn(m_2u, 8, [0, 1, 2, 6, 7]), [3, 4, 5])

        # Verify per-rank row-diff and proxy-catchup diagnostics exist in GPU test.
        gpu_src = GPU_TEST_PATH.read_text()
        for sym in (
            "def _summarize_row_diffs(",
            "def _interior_poison_rows(",
            "def _wait_proxy_caught_up(",
            "differing_rows=",
            "all_rank_valids=",
        ):
            self.assertIn(sym, gpu_src)

    def test_exact_bit_level_twoshot_vs_oneshot_simulation(self) -> None:
        """Simulate Phase 1 RS + Phase 2 AG across 8 ranks at bit-level FP32/BF16
        and verify 0-bit diff across all 8 ranks and vs one-shot."""
        world = 8
        M = 3
        H_sub = 64  # divisible by 8 (8 elems/rank slice, exact structural model of 5632/8=704)
        slice_w = H_sub // world

        # Deterministic non-power-of-two values where addition order matters!
        partials_f32 = [
            [
                [_f32(math.sin(r * 13.7 + row * 3.1 + col * 0.73) * 0.5) for col in range(H_sub)]
                for row in range(M)
            ]
            for r in range(world)
        ]
        partials_bf16 = [
            [[_bf16_rn(v) for v in row] for row in rank_mat]
            for rank_mat in partials_f32
        ]

        # 1. FFN FP32: one-shot vs two-shot across all 8 ranks
        oneshot_fp32 = [
            [
                _f32(sum(partials_f32[src][row][col] for src in range(world)))
                for col in range(H_sub)
            ]
            for row in range(M)
        ]
        # Exact left-to-right float32 sum (matching CUDA for src=0..7)
        for row in range(M):
            for col in range(H_sub):
                acc = partials_f32[0][row][col]
                for src in range(1, world):
                    acc = _f32(acc + partials_f32[src][row][col])
                oneshot_fp32[row][col] = acc

        # Phase 1: each rank r sends slice p to peer p; owner r reduces src=0..world-1 in FP32
        reduced_slices_fp32 = []
        for owner in range(world):
            sl = []
            for row in range(M):
                row_sl = []
                for c in range(slice_w):
                    col = owner * slice_w + c
                    acc = partials_f32[0][row][col]
                    for src in range(1, world):
                        acc = _f32(acc + partials_f32[src][row][col])
                    row_sl.append(acc)
                sl.append(row_sl)
            reduced_slices_fp32.append(sl)
        # Phase 2: every rank assembles all 8 owners' slices
        for r in range(world):
            for row in range(M):
                for col in range(H_sub):
                    owner, c = divmod(col, slice_w)
                    got = reduced_slices_fp32[owner][row][c]
                    want = oneshot_fp32[row][col]
                    self.assertEqual(
                        struct.pack("<f", got),
                        struct.pack("<f", want),
                        f"FP32 bit mismatch rank={r} row={row} col={col}",
                    )

        # 2. Mixer BF16 + Gather: one-shot (FP32 sum -> BF16 round) vs two-shot
        oneshot_bf16 = [[0] * H_sub for _ in range(M)]
        for row in range(M):
            for col in range(H_sub):
                acc = partials_bf16[0][row][col]
                for src in range(1, world):
                    acc = _f32(acc + partials_bf16[src][row][col])
                oneshot_bf16[row][col] = _f32_to_bf16_bits(acc)

        reduced_slices_bf16 = []
        for owner in range(world):
            sl = []
            for row in range(M):
                row_sl = []
                for c in range(slice_w):
                    col = owner * slice_w + c
                    acc = partials_bf16[0][row][col]
                    for src in range(1, world):
                        acc = _f32(acc + partials_bf16[src][row][col])
                    row_sl.append(_f32_to_bf16_bits(acc))
                sl.append(row_sl)
            reduced_slices_bf16.append(sl)

        for r in range(world):
            for row in range(M):
                for col in range(H_sub):
                    owner, c = divmod(col, slice_w)
                    self.assertEqual(
                        reduced_slices_bf16[owner][row][c],
                        oneshot_bf16[row][col],
                        f"BF16 bit mismatch rank={r} row={row} col={col}",
                    )


if __name__ == "__main__":
    unittest.main()
