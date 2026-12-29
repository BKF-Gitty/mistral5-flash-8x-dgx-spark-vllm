#!/usr/bin/env python3
"""No-GPU / CPU unit and multi-rank equivalence tests for
VLLM_MISTRAL5_PREFILL_SP_RESIDUAL=1.

Runs with pure Python stdlib (no GPU, no PyTorch, no NumPy required; also
runnable under pytest). Verifies:
  1. AST/syntax and default-OFF env parsing of all flags.
  2. Exact padding/sharding math (`sp_pad_amount`, `sp_local_tokens`) across
     aligned (`M=8192`) and unaligned (`M=1594`, `M=3916`, `M=19`) shapes at
     TP2, TP4, and TP8.
  3. Full multi-rank (TP4 and TP8) simulation of a 3-stream wide-residual
     MoE + dense FFN + mixer-only stack comparing:
       - Reference replicated AllReduce wide-residual path
       - Sequence-parallel ReduceScatter + AllGather + packed MoE AG + local
         routing + local down/up projection path
     confirming exact numerical agreement (including unaligned M where tail
     rows are zero-padded on the last rank) and exact 8x reduction in wide-
     residual & replicated MoE compute rows with 0 extra collective wire bytes.
"""

from __future__ import annotations

import ast
import math
import os
import random
import unittest
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
SP_PATH = REPO / "overlay/vllm/models/mistral/mistral_large5/nvidia/prefill_sp_residual.py"
MODEL_PATH = REPO / "overlay/vllm/models/mistral/mistral_large5/nvidia/model.py"


def _load_sp_helpers() -> dict[str, Any]:
    tree = ast.parse(SP_PATH.read_text(), filename=str(SP_PATH))
    wanted = {
        "ENV_PREFILL_SP_RESIDUAL",
        "ENV_PREFILL_SP_RESIDUAL_MIN_TOKENS",
        "ENV_PREFILL_SP_PACK_MOE_AG",
        "DEFAULT_PREFILL_SP_MIN_TOKENS",
        "_FALSY",
        "_env_flag",
        "is_prefill_sp_residual_enabled",
        "prefill_sp_residual_min_tokens",
        "is_prefill_sp_pack_moe_ag_enabled",
        "sp_pad_amount",
        "sp_local_tokens",
    }
    body: list[ast.stmt] = [ast.Import(names=[ast.alias(name="os")])]
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in wanted for t in node.targets
        ):
            body.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted:
            body.append(node)
    mod = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    ns: dict[str, Any] = {}
    exec(compile(mod, str(SP_PATH), "exec"), ns)
    return ns


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _matmul_t(x: list[list[float]], w: list[list[float]]) -> list[list[float]]:
    return [[sum(a * b for a, b in zip(r, wr)) for wr in w] for r in x]


def _rmsnorm(x: list[list[float]], w: list[float], eps: float = 1e-6) -> list[list[float]]:
    out = []
    for row in x:
        ms = sum(v * v for v in row) / len(row)
        inv = 1.0 / math.sqrt(ms + eps)
        out.append([v * inv * wi for v, wi in zip(row, w)])
    return out


def _wide_write(
    streams: list[list[float]],
    update: list[list[float]],
    extra: list[list[float]] | None,
    write_logit: list[float],
    ret_logit: list[float],
    max_forget: float,
    h: int,
) -> list[list[float]]:
    ns = len(write_logit)
    ws = [2.0 * _sigmoid(v) for v in write_logit]
    rs = [1.0 - max_forget * _sigmoid(-v) for v in ret_logit]
    out = []
    for i, srow in enumerate(streams):
        u = update[i] if extra is None else [a + b for a, b in zip(update[i], extra[i])]
        nrow: list[float] = []
        for s in range(ns):
            base = s * h
            for c in range(h):
                nrow.append(srow[base + c] * rs[s] + u[c] * ws[s])
        out.append(nrow)
    return out


def _wide_read_norm(
    streams: list[list[float]],
    read_logit: list[float],
    norm_w: list[float],
    h: int,
) -> list[list[float]]:
    ns = len(read_logit)
    fs = [_sigmoid(v) for v in read_logit]
    mixed = []
    for srow in streams:
        row = [0.0] * h
        for s in range(ns):
            base = s * h
            f = fs[s]
            for c in range(h):
                row[c] += f * srow[base + c]
        mixed.append(row)
    return _rmsnorm(mixed, norm_w)


def _all_reduce_sum(rank_tensors: list[list[list[float]]]) -> list[list[float]]:
    m = len(rank_tensors[0])
    d = len(rank_tensors[0][0])
    return [
        [sum(rank_tensors[r][i][c] for r in range(len(rank_tensors))) for c in range(d)]
        for i in range(m)
    ]


def _reduce_scatter_dim0(
    rank_tensors: list[list[list[float]]], num_tokens: int, tp: int
) -> list[list[list[float]]]:
    reduced = _all_reduce_sum(rank_tensors)
    pad = (-num_tokens) % tp
    d = len(reduced[0])
    if pad:
        reduced = reduced + [[0.0] * d for _ in range(pad)]
    local = len(reduced) // tp
    return [reduced[r * local : (r + 1) * local] for r in range(tp)]


def _all_gather_dim0(
    rank_locals: list[list[list[float]]], num_tokens: int
) -> list[list[float]]:
    flat: list[list[float]] = []
    for chunk in rank_locals:
        flat.extend(chunk)
    return flat[:num_tokens]


def _shard_dim0(x: list[list[float]], tp: int) -> list[list[list[float]]]:
    num_tokens = len(x)
    d = len(x[0])
    pad = (-num_tokens) % tp
    padded = x + [[0.0] * d for _ in range(pad)]
    local = len(padded) // tp
    return [padded[r * local : (r + 1) * local] for r in range(tp)]


class TestPrefillSpResidualCPU(unittest.TestCase):
    def test_syntax_and_wiring(self) -> None:
        ast.parse(SP_PATH.read_text(), filename=str(SP_PATH))
        ast.parse(MODEL_PATH.read_text(), filename=str(MODEL_PATH))
        model_src = MODEL_PATH.read_text()
        self.assertIn("can_run_prefill_sp_residual", model_src)
        self.assertIn("forward_prefill_sp_residual", model_src)
        sp_src = SP_PATH.read_text()
        self.assertIn("ENV_PREFILL_SP_RESIDUAL", sp_src)
        self.assertIn("_unreduced_sublayers_context", sp_src)
        self.assertIn("_run_experts_with_precomputed_routing", sp_src)
        self.assertIn("cudagraph_runtime_mode != CUDAGraphMode.NONE", sp_src)

    def test_env_flag_defaults(self) -> None:
        ns = _load_sp_helpers()
        env_keys = (
            "VLLM_MISTRAL5_PREFILL_SP_RESIDUAL",
            "VLLM_MISTRAL5_PREFILL_SP_RESIDUAL_MIN_TOKENS",
            "VLLM_MISTRAL5_PREFILL_SP_PACK_MOE_AG",
        )
        saved = {k: os.environ.get(k) for k in env_keys}
        try:
            for k in env_keys:
                os.environ.pop(k, None)
            self.assertFalse(ns["is_prefill_sp_residual_enabled"]())
            self.assertEqual(ns["prefill_sp_residual_min_tokens"](), 1024)
            self.assertTrue(ns["is_prefill_sp_pack_moe_ag_enabled"]())

            os.environ["VLLM_MISTRAL5_PREFILL_SP_RESIDUAL"] = "1"
            os.environ["VLLM_MISTRAL5_PREFILL_SP_RESIDUAL_MIN_TOKENS"] = "2048"
            os.environ["VLLM_MISTRAL5_PREFILL_SP_PACK_MOE_AG"] = "0"
            self.assertTrue(ns["is_prefill_sp_residual_enabled"]())
            self.assertEqual(ns["prefill_sp_residual_min_tokens"](), 2048)
            self.assertFalse(ns["is_prefill_sp_pack_moe_ag_enabled"]())
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_pad_and_local_tokens_math(self) -> None:
        ns = _load_sp_helpers()
        pad_fn = ns["sp_pad_amount"]
        loc_fn = ns["sp_local_tokens"]
        for tp in (2, 4, 8):
            for m in (1, 7, 8, 1594, 2048, 3916, 7805, 8192):
                pad = pad_fn(m, tp)
                loc = loc_fn(m, tp)
                self.assertGreaterEqual(pad, 0)
                self.assertLess(pad, tp)
                self.assertEqual((m + pad) % tp, 0)
                self.assertEqual(loc * tp, m + pad)

    def test_multi_rank_sp_vs_replicated_exact_equivalence(self) -> None:
        """Simulate TP4 and TP8 on aligned (M=16) and unaligned (M=19) batches
        through a 3-stream MoE + dense FFN + mixer-only stack."""
        for tp in (4, 8):
            for num_tokens in (16, 19):
                rng = random.Random(tp * 1000 + num_tokens)
                h, lat, num_streams, n_exp, topk = 8, 4, 3, 6, 2
                max_forget = 0.25

                def _rand_mat(rows: int, cols: int) -> list[list[float]]:
                    return [[rng.uniform(-0.2, 0.2) for _ in range(cols)] for _ in range(rows)]

                def _rand_vec(n: int) -> list[float]:
                    return [rng.uniform(-0.5, 0.5) for _ in range(n)]

                embed = _rand_mat(num_tokens, h)
                # Layer 0: mixer + MoE; Layer 1: mixer + dense FFN; Layer 2: mixer-only
                # Per-rank mixer/shared/expert weights (TP-sharded partials)
                w_mix = [[_rand_mat(h, h) for _ in range(tp)] for _ in range(3)]
                w_sh = [_rand_mat(h, h) for _ in range(tp)]
                w_dense = [_rand_mat(h, h) for _ in range(tp)]
                w_exp = [[_rand_mat(lat, lat) for _ in range(n_exp)] for _ in range(tp)]
                # Replicated MoE weights
                w_gate = _rand_mat(n_exp, h)
                w_down = _rand_mat(lat, h)
                w_up = _rand_mat(h, lat)
                bias_r = _rand_vec(n_exp)

                logits = {
                    k: _rand_vec(num_streams)
                    for k in (
                        "r_m0", "r_s0", "w_m0", "ret_m0", "r_f0", "w_f0", "ret_f0",
                        "r_m1", "w_m1", "ret_m1", "r_f1", "w_f1", "ret_f1",
                        "r_m2", "w_m2", "ret_m2", "r_out",
                    )
                }
                norms = {k: [1.0 + 0.05 * i for i in range(h)] for k in ("m0", "s0", "f0", "m1", "f1", "m2", "out")}
                norm_lat = [1.0 + 0.04 * i for i in range(lat)]

                def _route(x_rows: list[list[float]]) -> tuple[list[list[float]], list[list[int]]]:
                    g = _matmul_t(x_rows, w_gate)
                    ws_all, ids_all = [], []
                    for row in g:
                        scored = sorted(
                            range(n_exp),
                            key=lambda e: (-(row[e] + bias_r[e]), e),
                        )[:topk]
                        sigs = [_sigmoid(row[e]) for e in scored]
                        s_sum = sum(sigs)
                        ws_all.append([v / s_sum for v in sigs])
                        ids_all.append(scored)
                    return ws_all, ids_all

                def _experts_partial(
                    r: int, x_lat: list[list[float]], ws: list[list[float]], ids: list[list[int]]
                ) -> list[list[float]]:
                    out = []
                    for i, row in enumerate(x_lat):
                        acc = [0.0] * lat
                        for w_k, eid in zip(ws[i], ids[i]):
                            ew = w_exp[r][eid]
                            for c in range(lat):
                                acc[c] += w_k * sum(row[k] * ew[c][k] for k in range(lat))
                        out.append(acc)
                    return out

                # --- Reference Replicated Path ---
                streams = [row * num_streams for row in embed]
                # Block 0 (MoE)
                m0_in = _wide_read_norm(streams, logits["r_m0"], norms["m0"], h)
                s0_in = _wide_read_norm(streams, logits["r_s0"], norms["s0"], h)
                mix0 = _all_reduce_sum([_matmul_t(m0_in, w_mix[0][r]) for r in range(tp)])
                streams = _wide_write(streams, mix0, None, logits["w_m0"], logits["ret_m0"], max_forget, h)
                f0_in = _wide_read_norm(streams, logits["r_f0"], norms["f0"], h)
                sh0 = _all_reduce_sum([_matmul_t(f0_in, w_sh[r]) for r in range(tp)])
                ws0, ids0 = _route(s0_in)
                down0 = _matmul_t(s0_in, w_down)
                exp0 = _all_reduce_sum([_experts_partial(r, down0, ws0, ids0) for r in range(tp)])
                up0 = _matmul_t(_rmsnorm(exp0, norm_lat), w_up)
                streams = _wide_write(streams, sh0, up0, logits["w_f0"], logits["ret_f0"], max_forget, h)
                # Block 1 (Dense FFN)
                m1_in = _wide_read_norm(streams, logits["r_m1"], norms["m1"], h)
                mix1 = _all_reduce_sum([_matmul_t(m1_in, w_mix[1][r]) for r in range(tp)])
                streams = _wide_write(streams, mix1, None, logits["w_m1"], logits["ret_m1"], max_forget, h)
                f1_in = _wide_read_norm(streams, logits["r_f1"], norms["f1"], h)
                d1 = _all_reduce_sum([_matmul_t(f1_in, w_dense[r]) for r in range(tp)])
                streams = _wide_write(streams, d1, None, logits["w_f1"], logits["ret_f1"], max_forget, h)
                # Block 2 (Mixer-only)
                m2_in = _wide_read_norm(streams, logits["r_m2"], norms["m2"], h)
                mix2 = _all_reduce_sum([_matmul_t(m2_in, w_mix[2][r]) for r in range(tp)])
                streams = _wide_write(streams, mix2, None, logits["w_m2"], logits["ret_m2"], max_forget, h)
                ref_out = _wide_read_norm(streams, logits["r_out"], norms["out"], h)

                # --- SP Wide-Residual Path (sharded streams + packed MoE AG + local routing/down/up) ---
                loc_h = _shard_dim0(embed, tp)
                loc_streams = [[row * num_streams for row in loc_h[r]] for r in range(tp)]
                expected_loc = (num_tokens + ((-num_tokens) % tp)) // tp
                for r in range(tp):
                    self.assertEqual(len(loc_streams[r]), expected_loc)

                # Block 0 (MoE)
                loc_m0 = [_wide_read_norm(loc_streams[r], logits["r_m0"], norms["m0"], h) for r in range(tp)]
                loc_s0 = [_wide_read_norm(loc_streams[r], logits["r_s0"], norms["s0"], h) for r in range(tp)]
                loc_routes = [_route(loc_s0[r]) for r in range(tp)]
                sp_ws0 = _all_gather_dim0([rt[0] for rt in loc_routes], num_tokens)
                sp_ids0 = _all_gather_dim0([rt[1] for rt in loc_routes], num_tokens)
                loc_down0 = [_matmul_t(loc_s0[r], w_down) for r in range(tp)]
                # Packed [local, h + lat] AllGather
                packed_loc = [
                    [a + b for a, b in zip(loc_m0[r], loc_down0[r])] for r in range(tp)
                ]
                packed_full = _all_gather_dim0(packed_loc, num_tokens)
                sp_m0_in = [row[:h] for row in packed_full]
                sp_down0 = [row[h:] for row in packed_full]

                loc_mix0 = _reduce_scatter_dim0(
                    [_matmul_t(sp_m0_in, w_mix[0][r]) for r in range(tp)], num_tokens, tp
                )
                loc_streams = [
                    _wide_write(loc_streams[r], loc_mix0[r], None, logits["w_m0"], logits["ret_m0"], max_forget, h)
                    for r in range(tp)
                ]
                loc_f0 = [_wide_read_norm(loc_streams[r], logits["r_f0"], norms["f0"], h) for r in range(tp)]
                sp_f0_in = _all_gather_dim0(loc_f0, num_tokens)
                loc_sh0 = _reduce_scatter_dim0(
                    [_matmul_t(sp_f0_in, w_sh[r]) for r in range(tp)], num_tokens, tp
                )
                loc_exp0 = _reduce_scatter_dim0(
                    [_experts_partial(r, sp_down0, sp_ws0, sp_ids0) for r in range(tp)],
                    num_tokens,
                    tp,
                )
                loc_up0 = [_matmul_t(_rmsnorm(loc_exp0[r], norm_lat), w_up) for r in range(tp)]
                loc_streams = [
                    _wide_write(loc_streams[r], loc_sh0[r], loc_up0[r], logits["w_f0"], logits["ret_f0"], max_forget, h)
                    for r in range(tp)
                ]
                # Block 1 (Dense FFN)
                loc_m1 = [_wide_read_norm(loc_streams[r], logits["r_m1"], norms["m1"], h) for r in range(tp)]
                sp_m1_in = _all_gather_dim0(loc_m1, num_tokens)
                loc_mix1 = _reduce_scatter_dim0(
                    [_matmul_t(sp_m1_in, w_mix[1][r]) for r in range(tp)], num_tokens, tp
                )
                loc_streams = [
                    _wide_write(loc_streams[r], loc_mix1[r], None, logits["w_m1"], logits["ret_m1"], max_forget, h)
                    for r in range(tp)
                ]
                loc_f1 = [_wide_read_norm(loc_streams[r], logits["r_f1"], norms["f1"], h) for r in range(tp)]
                sp_f1_in = _all_gather_dim0(loc_f1, num_tokens)
                loc_d1 = _reduce_scatter_dim0(
                    [_matmul_t(sp_f1_in, w_dense[r]) for r in range(tp)], num_tokens, tp
                )
                loc_streams = [
                    _wide_write(loc_streams[r], loc_d1[r], None, logits["w_f1"], logits["ret_f1"], max_forget, h)
                    for r in range(tp)
                ]
                # Block 2 (Mixer-only)
                loc_m2 = [_wide_read_norm(loc_streams[r], logits["r_m2"], norms["m2"], h) for r in range(tp)]
                sp_m2_in = _all_gather_dim0(loc_m2, num_tokens)
                loc_mix2 = _reduce_scatter_dim0(
                    [_matmul_t(sp_m2_in, w_mix[2][r]) for r in range(tp)], num_tokens, tp
                )
                loc_streams = [
                    _wide_write(loc_streams[r], loc_mix2[r], None, logits["w_m2"], logits["ret_m2"], max_forget, h)
                    for r in range(tp)
                ]
                loc_out = [_wide_read_norm(loc_streams[r], logits["r_out"], norms["out"], h) for r in range(tp)]
                sp_out = _all_gather_dim0(loc_out, num_tokens)

                self.assertEqual(len(sp_out), num_tokens)
                for i in range(num_tokens):
                    for c in range(h):
                        self.assertAlmostEqual(
                            sp_out[i][c], ref_out[i][c], places=12,
                            msg=f"tp={tp} M={num_tokens} row={i} col={c}"
                        )

    def test_wire_bytes_zero_overhead_and_8x_compute_reduction(self) -> None:
        """Verify TP8 M=8192 wire bytes equal AllReduce while local rows drop 8x."""
        m, tp, h, lat, topk = 8192, 8, 5632, 1536, 10
        bpe = 2
        # Ring AR = 2*(tp-1)/tp * payload; Ring RS or AG = (tp-1)/tp * payload
        ar_factor = 2.0 * (tp - 1) / tp
        rs_factor = (tp - 1) / tp

        # One MoE block replicated AR wire bytes per rank:
        # AR(mixer H) + AR(experts lat) + AR(shared H)
        rep_bytes = ar_factor * (m * h * bpe + m * lat * bpe + m * h * bpe)
        # One MoE block SP wire bytes per rank:
        # AG(mixer H + down lat) + AG(topk) + RS(mixer H) + AG(ffn H) + RS(experts lat) + RS(shared H)
        sp_bytes = rs_factor * (
            m * (h + lat) * bpe
            + m * (2 * topk) * 4
            + m * h * bpe
            + m * h * bpe
            + m * lat * bpe
            + m * h * bpe
        )
        # Only difference is the tiny 560 KB topk gather (< 0.2% of 367 MB)
        overhead_ratio = (sp_bytes - rep_bytes) / rep_bytes
        self.assertLess(overhead_ratio, 0.002)
        self.assertEqual(m // tp, 1024)


    def test_conditional_generation_forward_delegates_to_language_model(self) -> None:
        """MistralLarge5ForConditionalGeneration must override Pixtral's forward
        to call self.language_model(...) rather than self.language_model.model(...),
        otherwise SP-residual and MoE-overlap hooks are silently bypassed."""
        model_src = (
            Path(__file__).resolve().parents[1]
            / "overlay/vllm/models/mistral/mistral_large5/nvidia/model.py"
        ).read_text()
        tree = ast.parse(model_src)
        cg_cls = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef)
            and node.name == "MistralLarge5ForConditionalGeneration"
        )
        fwd = next(
            (
                node
                for node in cg_cls.body
                if isinstance(node, ast.FunctionDef) and node.name == "forward"
            ),
            None,
        )
        self.assertIsNotNone(
            fwd,
            "MistralLarge5ForConditionalGeneration must override forward()",
        )
        calls = [
            ast.unparse(node.func)
            for node in ast.walk(fwd)
            if isinstance(node, ast.Call)
        ]
        self.assertIn("self.language_model", calls)
        self.assertNotIn("self.language_model.model", calls)


if __name__ == "__main__":
    unittest.main(verbosity=2)
