#!/usr/bin/env python3
"""No-GPU tests for VLLM_MISTRAL5_DRAFT_LEAF and VLLM_MISTRAL5_DRAFT_CALIBRATION.

The real kernel sources run on the CPU: Triton through cpu_shim/triton_cpu.py, CUDA
through clang++ and cpu_shim/cuda_cpu.py. Every comparison is bit for bit against a
plain chain that contained the leaf's token. GPU arithmetic (fused multiply-adds, exp)
and CUDA graphs are covered in-image by test_draft_leaf.py.

    python3.12 tests/test_draft_leaf_cpu.py        # standard library + clang++ or g++
"""
from __future__ import annotations

import ast
import contextlib
import ctypes
import dataclasses
import importlib.util
import math
import os
import random
import struct
import subprocess
import sys
import textwrap
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "tests/cpu_shim"), str(REPO / "bench")]
import cuda_cpu  # noqa: E402
import draftreport as report  # noqa: E402
from triton_cpu import Buf, bf16, tl, triton  # noqa: E402

GPU = REPO / "overlay/vllm/v1/worker/gpu"
NVIDIA = REPO / "overlay/vllm/models/mistral/mistral_large5/nvidia"
K = 5
ROWS = K + 1


def _import(path):
    """Load an engine module with Triton replaced and heavy imports stubbed."""
    logger = types.SimpleNamespace(info=print, warning_once=print)
    stubs = {
        "torch": types.SimpleNamespace(Tensor=object, dtype=object),
        "numpy": types.SimpleNamespace(ndarray=object),
        "vllm": types.ModuleType("vllm"),
        "vllm.logger": types.SimpleNamespace(init_logger=lambda name: logger),
        "vllm.triton_utils": types.SimpleNamespace(tl=tl, triton=triton),
        "vllm.v1.worker.gpu.spec_decode": types.SimpleNamespace(
            stage_check=types.SimpleNamespace(ENABLED=False, note=lambda text: None)
        ),
    }
    saved = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    try:
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, old in saved.items():
            if old is None:
                del sys.modules[name]
            else:
                sys.modules[name] = old


leaf = _import(GPU / "spec_decode/draft_leaf.py")
calibration = _import(GPU / "spec_decode/draft_calibration.py")
ints = lambda *xs: Buf(xs, "int")  # noqa: E731
floats = lambda xs: Buf(xs, "f32")  # noqa: E731


@contextlib.contextmanager
def environment(**values):
    old = dict(os.environ)
    for name, value in values.items():
        os.environ.pop(name, None)
        if value is not None:
            os.environ[name] = value
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(old)


# ---- flags -----------------------------------------------------------------


def _speculator(**changes):
    base = dict(
        num_speculative_steps=K, syncfree_early_exit=True, dynamic_draft_min_k=2,
        use_local_argmax_reduction=True, hybrid_suffix_enabled=False,
    )
    return types.SimpleNamespace(**{**base, **changes})


def test_flags_default_off_and_startup_checks():
    for raw in (None, "", "0", "false", " Off "):
        with environment(VLLM_MISTRAL5_DRAFT_LEAF=raw, VLLM_MISTRAL5_DRAFT_CALIBRATION=raw):
            assert not leaf.is_draft_leaf_enabled()
            assert leaf.DraftLeaf.create(_speculator()) is None
            assert calibration.confidence_table("cuda") is None
    assert leaf.target_leaf_ctl("any", 6) is None
    with environment(VLLM_MISTRAL5_DRAFT_LEAF="1", VLLM_MISTRAL5_TARGET_GREEDY_LOCAL_ARGMAX="1"):
        for change in (
            {"syncfree_early_exit": False}, {"dynamic_draft_min_k": 0}, {"dynamic_draft_min_k": K},
            {"num_speculative_steps": 8}, {"use_local_argmax_reduction": False},
            {"grammar": None}, {"grammar": "x.fair_scheduler.MistralFairAsyncScheduler"},
        ):
            if "grammar" in change:  # a scheduler that cannot mask leaf rows
                os.environ["VLLM_MISTRAL5_DRAFT_LEAF_GRAMMAR"] = "1"
                change = {"vllm_config": types.SimpleNamespace(
                    scheduler_config=types.SimpleNamespace(scheduler_cls=change["grammar"]))}
            try:
                leaf.DraftLeaf.create(_speculator(**change))
            except ValueError as error:
                assert "VLLM_MISTRAL5_DRAFT_LEAF=1 needs" in str(error)
            else:
                raise AssertionError(f"started with {change}")
    # Copied drafts and leaves: `choose` sits in the branch that a copy skips, and the
    # copy is written after it, so a copying round has no leaf.
    source = (GPU / "spec_decode/autoregressive/speculator.py").read_text()
    for body in source.split("cg.begin_capture_to_if_node(self._hybrid_suffix_miss_step)")[1:]:
        assert body.index("draft_leaf.choose(") < body.index("_hybrid_suffix_apply_kernel[")
        assert "end_capture_to_conditional_node()" in body[body.index("draft_leaf.choose("):body.index("_hybrid_suffix_apply_kernel[")]
    # Every engine hook is behind a None check.
    source = (GPU / "model_runner.py").read_text().splitlines()
    for at, line in enumerate(source):
        if "self.draft_leaf." in line and "is not None" not in line:
            assert any("self.draft_leaf is not None" in x for x in source[at - 24 : at]), line


# ---- step 1: leaf choice and verify rule -----------------------------------


def test_second_choice_over_shards():
    rng = random.Random(1)
    tp, width, steps = 8, 40, K
    for case in range(12):
        values = [bf16(rng.gauss(0, 3)) for _ in range(tp * width)]
        if case % 3 == 0:  # winner and runner-up in one shard, and a tie for second
            values[43], values[45], values[250] = 20.0, 19.0, 19.0
        with_ids = case % 2 == 0
        ids = sorted(rng.sample(range(131072), tp * width)) if with_ids else list(range(tp * width))
        gathered = []
        for r in range(tp):
            part = values[r * width : (r + 1) * width]
            top = max(range(width), key=lambda c: (part[c], -c))
            quad = floats([part[top], ids[r * width + top], 0.5, 0.0])
            packed = floats([0.0] * 8)
            leaf._pack_local_second_kernel[(1,)](
                Buf(part, "bf16"), width, width, Buf(ids[r * width : (r + 1) * width], "int") if with_ids else None,
                r * width, quad, packed, HAS_IDS=with_ids, BLOCK=16,
            )
            assert packed.data[:4] == quad.data
            gathered += packed.data
        order = sorted(range(tp * width), key=lambda c: (-values[c], c))
        second_ids, second_probs = ints(*[-9] * steps), floats([0.0] * steps)
        leaf._select_second_kernel[(1,)](
            floats(gathered), ints(ids[order[0]]), floats([0.5]), ints(3), second_ids, second_probs,
            TP_SIZE=tp, K=steps,
        )
        assert second_ids.data == [-9, -9, -9, ids[order[1]], -9]
        expected = 0.5 * 2.718281828459045 ** (values[order[1]] - values[order[0]])
        assert abs(second_probs.data[3] - expected) < 1e-6


def test_fused_second_choice_bf16():
    _check_fused_second_choice(0)


def test_fused_second_choice_fp32():
    _check_fused_second_choice(1)


def _check_fused_second_choice(fp32):
    """VLLM_MISTRAL5_DRAFT_LEAF_FUSED=1: first choice, its probability, second choice and
    its probability have the bits of the separate kernels, for 1 to 4 rows."""
    library, rng = _gdp_library(), random.Random(15 + fp32)
    address, tp, width = ctypes.addressof, 8, 1500  # more than one round of 1024 threads x 1
    for case in range(fp32, 12, 2):
        rows = rng.randint(1, 4)
        values = [[bf16(rng.gauss(0, 2)) for _ in range(tp * width)] for _ in range(rows)]
        for row in values[: rows if case % 3 == 0 else 0]:  # ties, inside and across shards
            for at in rng.sample(range(tp * width), 4):
                row[at] = 9.0
        if case == 5:  # a shard with one finite entry, another without any
            values[0][:width] = [-math.inf] * width
            values[0][width : 2 * width] = [-math.inf] * 7 + [1.0] + [-math.inf] * (width - 8)
        subset = sorted(rng.sample(range(131072), tp * width)) if case % 3 else None
        old, new = [], []
        for r in range(tp):
            part = [x for row in values for x in row[r * width : (r + 1) * width]]
            logits = (ctypes.c_float * len(part))(*part) if fp32 else _bf16_array(part)
            ids = (ctypes.c_int64 * width)(*subset[r * width : (r + 1) * width]) if subset else None
            for wide, found in ((4, old), (8, new)):
                quads = (ctypes.c_float * (rows * wide))()
                assert library.sm121_launch_draft_local_max_lse_quad(
                    rows, width, fp32, address(logits), width, address(ids) if subset else 0, r * width,
                    address(quads), 0, 0, int(wide == 8), 0,
                ) == 0
                found.append(list(quads))
            packed = floats([0.0] * 8 * rows)
            leaf._pack_local_second_kernel[(rows,)](
                Buf(part, "bf16"), width, width, Buf(list(ids), "int") if subset else None, r * width,
                floats(old[-1]), packed, HAS_IDS=subset is not None, BLOCK=1024,
            )
            assert packed.data == new[-1], (case, r)
            for row in range(rows):
                order = sorted((-x, c) for c, x in enumerate(values[row][r * width : (r + 1) * width]) if x > -math.inf)
                want = [(subset[r * width + c] if subset else r * width + c, -x) for x, c in order[:2]]
                want += [(-1, -math.inf)] * (2 - len(want))
                assert (new[-1][row * 8 + 5], new[-1][row * 8 + 4]) == want[1], (case, r, row)
        results = []
        step = ctypes.c_int64(case % K)
        for wide, shards in ((4, old), (8, new)):
            gathered = [x for row in range(rows) for quads in shards for x in quads[row * wide : (row + 1) * wide]]
            gathered = (ctypes.c_float * len(gathered))(*gathered)
            tokens, probs = (ctypes.c_int64 * rows)(), (ctypes.c_float * rows)()
            ids = (ctypes.c_int64 * (rows * K))(*[-9] * rows * K)
            gaps, firsts = (ctypes.c_float * (rows * K))(), (ctypes.c_float * (rows * K))()
            second = (address(step), K, address(ids), address(gaps), address(firsts)) if wide == 8 else (0,) * 5
            assert library.sm121_launch_draft_post_ag_reduce(
                rows, tp, address(gathered), address(tokens), address(probs), *second, 0
            ) == 0
            results.append((list(tokens), list(probs)))
        assert results[0] == results[1]
        old_ids, old_probs = ints(*[-9] * rows * K), floats([0.0] * rows * K)
        leaf._select_second_kernel[(rows,)](
            floats(gathered), ints(*tokens), floats(probs), ints(step.value), old_ids, old_probs, TP_SIZE=tp, K=K,
        )
        new_probs = floats([0.5] * rows * K)
        leaf._choose_leaf_kernel[(rows,)](
            ints(*[1] * rows * K), K, ints(K), floats([0.5] * rows * K), K, ints(*ids), new_probs,
            ints(*[0] * 2 * rows), floats(gaps), floats(firsts), K=K, EARLY_EXIT=True, FROM_GAPS=True,
        )
        assert list(ids) == old_ids.data and new_probs.data == old_probs.data, case


def test_choice_matches_the_report_rule():
    rng = random.Random(2)
    replaced = 0
    for case in range(400):
        early_exit = case % 2 == 0
        k = rng.randint(1, K) if early_exit else K  # one length for all requests
        requests = rng.randint(1, 4)
        conf = [[rng.random() ** 0.3 for _ in range(K)] for _ in range(requests)]
        second = [[rng.random() * (1 - p) for p in row] for row in conf]
        chain = [100 + s if s < k else -1 for s in range(K)]
        drafts, proposed = ints(*chain * requests), ints(*[7] * 2 * requests)
        leaf._choose_leaf_kernel[(requests,)](
            drafts, K, ints(k if early_exit else 1), floats(sum(conf, [])), K,
            ints(*(200 + 10 * r + s for r in range(requests) for s in range(K))),
            floats(sum(second, [])), proposed, None, None, K=K, EARLY_EXIT=early_exit, FROM_GAPS=False,
        )
        for r in range(requests):
            row = {"d": chain[:k], "conf": conf[r], "second_p": second[r]}
            col = min(k, K - 1)
            (parent,) = report.likeliest_leaf(row, col)
            want, at = list(chain), [-1, -1]
            if k < K or math.prod(conf[r][:parent]) * second[r][parent] > math.prod(conf[r]):
                want[col], at = 200 + 10 * r + parent, [col, parent]
                replaced += k == K
            assert proposed.data[r * 2 : r * 2 + 2] == at
            assert drafts.data[r * K : (r + 1) * K] == want
            # The report replays the rule from a stats line of the same round.
            line = {"d": [d for d in want[:k] if d < 200], "leaf": {"k": k},
                    "t": [[100 + s, 200 + 10 * r + s, 300] for s in range(k)],
                    "p": [[conf[r][s], second[r][s], 0.0] for s in range(k)]}
            assert report.leaf_choice(line, K) == (
                None if at[0] < 0 else (col + 1, parent, 200 + 10 * r + parent)
            )
    assert replaced > 50


# ---- why a round has no leaf, and the log of it ----------------------------


class Array(list):
    """What the bookkeeping needs of numpy arrays and tensors."""

    def __getitem__(self, at):
        if isinstance(at, (list, tuple)):
            return Array(self[i] for i in at)
        got = list.__getitem__(self, at)
        return Array(got) if isinstance(at, slice) else got

    def __eq__(self, other):
        return Array(x == other for x in self) if isinstance(other, int) else list.__eq__(self, other)

    def __setitem__(self, at, value):
        for i in at if isinstance(at, (list, tuple)) else [at]:
            list.__setitem__(self, i, value)

    def tolist(self):
        return list(self)

    any = lambda self: any(self)  # noqa: E731
    all = lambda self: all(self)  # noqa: E731
    sum = lambda self: sum(self)  # noqa: E731


@contextlib.contextmanager
def _engine(greedy):
    modes = types.SimpleNamespace(FULL="FULL", PIECEWISE="PIECEWISE", NONE="NONE")
    stubs = {
        "vllm.config.compilation": types.SimpleNamespace(CUDAGraphMode=modes),
        "vllm.models.mistral.mistral_large5.nvidia.target_greedy_argmax": types.SimpleNamespace(
            can_use_target_greedy_local_argmax=lambda *a: (not greedy, None, None),
            why_not_target_greedy_local_argmax=lambda *a: greedy,
        ),
    }
    for name in list(stubs):
        parts = name.split(".")
        for n in range(1, len(parts)):
            stubs.setdefault(".".join(parts[:n]), types.ModuleType(parts[0]))
    saved = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    numpy, leaf.np = leaf.np, types.SimpleNamespace(empty=lambda n: Array([0] * n))
    try:
        yield
    finally:
        leaf.np = numpy
        for name, old in saved.items():
            if old is None:
                del sys.modules[name]
            else:
                sys.modules[name] = old


def _state(**fields):
    state = leaf.DraftLeaf.__new__(leaf.DraftLeaf)
    base = dict(
        num_steps=K, window=ROWS, leaf_layers=frozenset(("gdp", "indexer")), armed=0,
        recorded={(ROWS, None): {"gdp", "indexer"}, (2 * ROWS, None): {"gdp"}}, grammar=False,
        round_reasons=[], target_argmax=None, _offers={},
    )
    vars(state).update({**base, **fields})
    return state


def test_every_refusal_has_its_own_reason():
    def ask(requests=1, rows=None, drafts=K, greedy="", prefill=False, structured=False, mode="FULL", ubatches=1,
            grammar=False):
        with _engine(greedy):
            return _state(grammar=grammar)._refusal(
                None,
                types.SimpleNamespace(cg_mode=mode, num_reqs=requests, num_ubatches=ubatches,
                                      num_tokens=rows or requests * ROWS),
                types.SimpleNamespace(idx_mapping_np=Array(range(requests)), has_prefill=prefill,
                                      num_draft_tokens_np=drafts and Array([drafts] * requests)),
                types.SimpleNamespace(has_structured_output_requests=structured),
            )

    assert ask() == "" and ask(structured=True, grammar=True) == ""
    reasons = [
        ask(5), ask(prefill=True), ask(drafts=None), ask(drafts=K - 1), ask(structured=True), ask(mode="NONE"),
        ask(rows=8), ask(ubatches=2), ask(2), ask(3), ask(greedy="logprobs"),
    ]
    assert all(reasons) and len(set(reasons)) == len(reasons), reasons
    assert reasons[8] == "the 12-row verify graph has leaf kernels in 1 of 2 layers"
    assert reasons[9] == "the 18-row verify graph has leaf kernels in 0 of 2 layers"
    assert reasons[10] == "not greedy: logprobs"


def test_reasons_follow_the_slots():
    """Slot 0 never drafted, slot 1 has a leaf, slot 2 drafted under structured output."""
    unused, structured = "no drafts proposed yet", leaf._GRAMMAR_REASON
    state = _state(maybe_leaf=Array([False, True, False]), _slot_reason=[unused, "", structured])
    state._launch_arm = lambda *args: None
    runner = types.SimpleNamespace(req_states=types.SimpleNamespace(draft_tokens=None))
    refusal = "a request reads its prompt"
    state._refusal = lambda *args: refusal

    def arm(*slots):
        state.arm(runner, None, types.SimpleNamespace(idx_mapping_np=Array(slots)), None)
        state.armed, armed = 0, state.armed
        return armed, state.round_reasons

    assert arm(0, 1, 2) == (0, [unused, refusal, structured])
    assert arm(2, 1, 0) == (0, [structured, "leaf already used", unused])
    state.maybe_leaf[1], state._slot_reason[1], refusal = True, "", ""
    assert arm(0, 1) == (2, [unused, ""])


def test_round_log():
    chosen = [[3, 1], [4, 0], [-1, -1]]
    speculator = types.SimpleNamespace(_ee_actual_k=3, syncfree_max_reqs=4)
    state = _state(
        proposed=Array(chosen), second_ids=Array([[10, 11, 12, 13, 14]] * 3),
        second_probs=Array([[0.1, 0.2, 0.3, 0.4, 0.5]] * 3),
    )
    slots = [6, 2, 4]
    first = {"k": 3, "row": 4, "par": 1, "tok": 11, "prob": 0.2}
    second = {"k": 3, "row": 5, "par": 0, "tok": 10, "prob": 0.1}
    none = {"k": 3, "row": 0, "par": -1}
    argmax = Array(range(100, 100 + 3 * ROWS))
    inputs = Array(range(200, 200 + 4 * ROWS))
    starts = Array([0, ROWS, 2 * ROWS, 3 * ROWS])
    arg = [argmax[i * ROWS : (i + 1) * ROWS] for i in range(3)]
    # Verified: slot 2 hit, slot 4 had no leaf.
    state.note_offers(speculator, slots)
    state.armed, state.round_reasons, state.target_argmax = 3, ["", "", ""], argmax
    state.ctl = Array([[4, 1, 0, 2], [5, 0, 1, 1], [-1, -1, 0, 0], [-1, -1, 0, 0]])
    assert state.round_log(slots, inputs, starts) == [
        {**first, "in": 204, "hit": 0, "arg": arg[0]},
        {**second, "in": 200 + ROWS + 5, "hit": 1, "arg": arg[1]},
        {**none, "why": "the draft pass chose none", "arg": arg[2]},
    ]
    assert state._offers == {} and state.target_argmax is None
    # Not verified, and the round ended in another sampler. Slot 7 never drafted.
    state.note_offers(speculator, slots)
    state.armed, state.round_reasons = 0, ["x", "", "no drafts proposed yet"]
    assert state.round_log([6, 2, 7], inputs, starts) == [
        {**first, "why": "x"},
        {**second, "why": "taken out of the drafts"},
        {"row": 0, "par": -1, "why": "no drafts proposed yet"},
    ]
    # Too many requests for early exit: the counter on the GPU is stale, all K were drafted.
    speculator.syncfree_max_reqs = 2
    state.note_offers(speculator, slots)
    assert [state._offers[slot]["k"] for slot in slots] == [K] * 3


def test_only_whole_model_graphs_count_as_recorded():
    """A piecewise prompt graph as wide as a verify graph must not be mistaken for one."""
    mode = None
    context = types.SimpleNamespace(
        get_forward_context=lambda: types.SimpleNamespace(cudagraph_runtime_mode=mode, attn_metadata=mode)
    )
    cache = types.SimpleNamespace(get_key_split_capture_mode=lambda: None)
    checked = []
    state = _state(ctl=Array([[-1, -1, 0, 0]] * 4), recorded={}, check_slots=checked.append)
    names = ("vllm.forward_context", "vllm.models.kimi_k3", "vllm.models.kimi_k3.common",
             "vllm.models.kimi_k3.common.dsa_cache")
    leaf._TARGET = state
    leaf.torch.cuda = types.SimpleNamespace(is_current_stream_capturing=lambda: True)
    try:
        with _engine(""):
            sys.modules.update(zip(names, (context, types.ModuleType("k"), types.ModuleType("k"), cache)))
            for mode in ("PIECEWISE", "FULL", "FULL"):
                assert len(leaf.target_leaf_ctl("gdp", 4 * ROWS)) == 4
                assert state.recorded == ({} if mode == "PIECEWISE" else {(4 * ROWS, None): {"gdp"}})
        assert checked == ["FULL"]  # the row slots, once per recorded graph
    finally:
        leaf._TARGET = None
        for name in names:
            sys.modules.pop(name, None)


def test_arm_publishes_or_removes_the_leaf():
    for allowed, window, cell in ((True, 0, 77), (True, 2, 77), (False, 0, -1)):
        drafts = ints(1, 2, 3, 4, 5, 11, 12, 13, 77, -1)
        slots, control = ints(-1, -1, 3, 1), ints(*[-1, -1, 0, 0] * 3)
        leaf._arm_leaf_kernel[(1,)](drafts, K, slots, control, 1, window, ALLOWED=allowed)
        want = [-1, -1, 0, 0] * 3
        if allowed:
            want[window * 4 : window * 4 + 2] = [4, 1]
        assert control.data == want and drafts.data == [1, 2, 3, 4, 5, 11, 12, 13, cell, -1]
        assert slots.data[2] == -1  # used once
    drafts, control = ints(1, 2, 3, -1, -1), ints(-1, -1, 0, 0)
    leaf._arm_leaf_kernel[(1,)](drafts, K, ints(3, 1), control, 0, 0, ALLOWED=True)
    assert control.data == [-1, -1, 0, 0]  # the engine removed that draft meanwhile


def _verify(ctl, argmax, drafts):
    """(emitted tokens, ctl) of the leaf rule; `drafts` starts with the row-0 token. The
    request runs between one without drafts and one whose leaf hits."""
    control = ints(-1, -1, 0, 0, *ctl, 2, 0, 0, 0)
    sampled, count = ints(*[-1] * 3 * ROWS), ints(0, 0, 0)
    leaf._leaf_verify_kernel[(3,)](
        control, sampled, ROWS, count, ints(8, *argmax, 6, 0, 4), ints(3, *drafts, 9, 5, 6),
        ints(0, 1, 1 + ROWS, 4 + ROWS),
    )
    n = count.data[1]
    assert sampled.data == [
        8, *[-1] * K, *sampled.data[ROWS : ROWS + n], *[-1] * (ROWS - n), 6, 4, *[-1] * (K - 1)
    ]
    assert count.data == [1, n, 2] and control.data[8:] == [2, 0, 1, 1]
    return sampled.data[ROWS : ROWS + n], control.data[4:8]


def test_verify_the_trap():
    # The whole chain 1,2 is right and the target's next token, 9, equals the leaf in
    # row 3. But the leaf was computed after token 1, so its row says nothing here.
    argmax = [1, 2, 9, 5, 0, 0]
    drafts = [0, 1, 2, 9, -1, -1]
    assert _verify((3, 1, 0, 0), argmax, drafts)[0] == [1, 2, 9]
    # The stock rule, i.e. the same row taken for a chain token, emits a wrong 5.
    assert _verify((-1, -1, 0, 0), argmax, drafts)[0] == [1, 2, 9, 5]


def test_verify_emits_only_the_targets_own_text():
    """A toy target whose next token depends on the whole prefix."""
    rng = random.Random(3)

    def target(prefix):
        return random.Random(repr(prefix)).randrange(3)

    hits = plain = 0
    for _ in range(4000):
        prefix = [rng.randrange(3) for _ in range(6)]
        chain = []
        k = rng.randint(1, K)  # K - 1 with a leaf is also what is left of a full chain
        for _ in range(k):
            right = target(prefix + chain)
            chain.append(right if rng.random() < 0.7 else rng.randrange(3))
        argmax = [target(prefix + chain[:r]) for r in range(k + 1)] + [rng.randrange(3)] * (K - k)
        drafts = [prefix[-1], *chain] + [-1] * (K - k)
        ctl = (-1, -1, 0, 0)
        a = next((r for r in range(k) if chain[r] != argmax[r]), k)
        want = a + 1
        if k < K and rng.random() < 0.8:
            parent = rng.randrange(k)
            token = (chain[parent] + rng.choice((1, 2))) % 3
            ctl = (k + 1, parent, 0, 0)
            drafts[k + 1] = token
            argmax[k + 1] = target(prefix + chain[:parent] + [token])
            hit = a == parent and argmax[parent] == token
            want += hit
        got, control = _verify(ctl, argmax, drafts)
        text = []
        for _ in got:
            text.append(target(prefix + text))
        assert got == text and len(got) == want
        if ctl[0] >= 0:
            assert control == [ctl[0], ctl[1], int(hit), ctl[1] + 1]
            hits += hit
        else:
            plain += 1
            assert control[2] == 0
    assert hits > 200 and plain > 200


# ---- requests with a grammar: masks from the scheduler ---------------------


def _scheduler_module():
    path = NVIDIA / "draft_leaf_scheduler.py"
    names = ["vllm"] + ["vllm." + x for x in ("v1", "v1.worker", "v1.worker.gpu", "v1.worker.gpu.spec_decode")]
    saved = dict(sys.modules)
    sys.modules.update({name: types.ModuleType(name) for name in names})
    sys.modules["vllm.v1.worker.gpu.spec_decode.draft_leaf"] = leaf
    try:
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name in set(sys.modules) - set(saved):
            del sys.modules[name]
        sys.modules.update(saved)


@dataclasses.dataclass
class _GrammarOutput:
    structured_output_request_ids: list
    grammar_bitmask: object


class _Masks(list):
    """Rows of the stock scheduler's one shared mask buffer; `copy` copies the rows like numpy does."""

    def copy(self):
        return _Masks(set(row) for row in self)


class _StockScheduler:
    """The parts of vLLM's scheduler and grammar manager that make masks, on toy grammars: `grammar(path)` is the
    set of tokens allowed after `path`."""

    def __init__(self, requests, vocab):
        self.requests, self.everything = requests, set(range(vocab))  # id -> (grammar, text so far)
        self.buffer = _Masks(set() for _ in range(8 * ROWS))

    def update_draft_token_ids_in_output(self, new, scheduler_output):
        for req_id, drafts in zip(new.req_ids, new.draft_token_ids):
            assert min(drafts) >= -1, "a leaf code reached the stock scheduler"
            scheduler_output.scheduled_spec_decode_tokens[req_id] = drafts

    def get_grammar_bitmask(self, scheduler_output):
        ids = [x for x in scheduler_output.num_scheduled_tokens if self.requests[x][0] is not None]
        if not scheduler_output.has_structured_output_requests or not ids:
            return None
        for at, req_id in enumerate(ids):
            grammar, path = self.requests[req_id]
            path, valid = list(path), True
            for i, token in enumerate([*scheduler_output.scheduled_spec_decode_tokens[req_id], -1]):
                allowed = grammar(path)
                self.buffer[at * ROWS + i] = set(allowed if valid else self.everything)
                valid = valid and token in allowed
                path.append(token)
        return _GrammarOutput(ids, _Masks(self.buffer[: len(ids) * ROWS]))


def test_text_under_a_grammar_is_the_targets_own():
    """Whole rounds with 1-4 requests: draft, code for the scheduler, masks, masked argmax, leaf verdict. The text must
    be what masked greedy decoding gives token by token."""
    module, rng, vocab = _scheduler_module(), random.Random(5), 6

    class Scheduler(module._DraftLeafMasks, _StockScheduler):
        pass

    def grammar(path):  # what may follow depends on the last two tokens, and never is empty
        return {t for t in range(vocab) if (t + sum(path[-2:]) * 7 + len(path)) % 3} or {0}

    def target(path, allowed):
        noise = random.Random(repr(path))
        score = [noise.random() for _ in range(vocab)]
        return max(allowed, key=lambda t: score[t])

    hits = needed = 0
    for case in range(1500):
        count = rng.randint(1, 4)
        requests = {f"r{i}": (grammar if rng.random() < 0.8 else None, [rng.randrange(vocab) for _ in range(4)])
                    for i in range(count)}
        scheduler = Scheduler(requests, vocab)
        rules = {r: g or (lambda path: scheduler.everything) for r, (g, _) in requests.items()}
        rows, proposed, plan = [], [], []
        for r, (_, path) in requests.items():
            k = rng.randint(1, K - 1)
            chain = []
            for _ in range(k):
                right = target(path + chain, rules[r](path + chain))
                chain.append(right if rng.random() < 0.7 else rng.randrange(vocab))
            col = parent = token = -1
            if rng.random() < 0.8:
                col, parent = k, rng.randrange(k)
                right = target(path + chain[:parent], rules[r](path + chain[:parent]))
                token = right if rng.random() < 0.6 and right != chain[parent] else (chain[parent] + 1) % vocab
            rows.append(chain + ([token] if col >= 0 else []) + [-1] * (K - k - (col >= 0)))
            proposed += [col, parent]
            plan.append((chain, col + 1 if col >= 0 else -1, parent, token))
        coded = ints(*sum(rows, []))
        leaf._encode_leaf_kernel[(count,)](coded, K, ints(*proposed), RADIX=leaf.LEAF_CODE_RADIX)
        coded = [coded.data[i * K : (i + 1) * K] for i in range(count)]
        output = types.SimpleNamespace(
            has_structured_output_requests=True, num_scheduled_tokens=dict.fromkeys(requests, ROWS),
            scheduled_spec_decode_tokens={r: [-1] * K for r in requests},
        )
        ids = list(requests)
        scheduler.update_draft_token_ids_in_output(types.SimpleNamespace(req_ids=ids, draft_token_ids=coded), output)
        masks = scheduler.get_grammar_bitmask(output)
        assert scheduler._draft_leaves == {}  # never kept for a later round
        for i, r in enumerate(ids):
            path, (chain, row, parent, token) = requests[r][1], plan[i]
            paths = [path + chain[:j] for j in range(len(chain) + 1)]
            if row >= 0:
                paths.append(path + chain[:parent] + [token])
            argmax = []
            for j, before in enumerate(paths):
                allowed = scheduler.everything
                if requests[r][0]:
                    allowed = masks.grammar_bitmask[masks.structured_output_request_ids.index(r) * ROWS + j]
                argmax.append(target(before, allowed))
            argmax += [0] * (ROWS - len(argmax))
            got, control = _verify((row, parent, 0, 0), argmax, [path[-1], *rows[i]])
            text = []
            for _ in got:
                text.append(target(path + text, rules[r](path + text)))
            assert got == text, (case, r)
            hits += control[2]
            # Hits whose extra token the grammar changed: the target alone would have said something else.
            needed += control[2] and target(paths[-1], scheduler.everything) != got[-1]
    assert hits > 300 and needed > 50, (hits, needed)


def test_scheduler_choice_in_the_config():
    source = (REPO / "overlay/vllm/config/vllm.py").read_text()
    at = source.index('os.environ.get("VLLM_MISTRAL5_DRAFT_LEAF_GRAMMAR"')
    block = source[source.rindex("        if (\n", 0, at) : source.index("        self._normalize_piecewise_cudagraph_mode(", at)]
    code = compile(textwrap.dedent(block), "config", "exec")
    prefix = "vllm.models.mistral.mistral_large5.nvidia."
    fair, mine = prefix + "fair_scheduler.MistralFairAsyncScheduler", prefix + "draft_leaf_scheduler."
    module = _scheduler_module()
    for flag, is_async, before, after in (
        (None, True, None, None), ("0", True, fair, fair), ("1", False, None, None),
        ("1", True, None, mine + "DraftLeafAsyncScheduler"),
        ("1", True, fair, mine + "DraftLeafFairAsyncScheduler"),
        ("1", True, mine + "DraftLeafAsyncScheduler", mine + "DraftLeafAsyncScheduler"),
        ("1", True, "other.Scheduler", "other.Scheduler"),
    ):
        config = types.SimpleNamespace(async_scheduling=is_async, scheduler_cls=before)
        with environment(VLLM_MISTRAL5_DRAFT_LEAF_GRAMMAR=flag):
            exec(code, {"os": os, "self": types.SimpleNamespace(scheduler_config=config)})
        assert config.scheduler_cls == after
        if after and after.startswith(mine):
            assert hasattr(module, after.rsplit(".", 1)[1])


def test_disarm_and_draft_head_row():
    control, ids = ints(-1, -1, 0, 0, 3, 1, 0, 0), ints(*range(12))
    leaf._disarm_leaf_kernel[(2,)](control, ids, WINDOW=ROWS)
    assert control.data[::4] == [-1, -1] and ids.data == [*range(9), -1, 10, 11]
    for hits in ((0, 0), (0, 1), (1, 1)):
        hidden, ids = Buf([r * 10 + c for r in range(12) for c in range(7)], "bf16"), ints(*range(12))
        want, want_ids = list(hidden.data), list(range(12))
        leaf._move_leaf_row_kernel[(2, 2)](
            ints(4, 1, hits[0], 2, 5, 0, hits[1], 1), hidden, 7, 7, ids, WINDOW=ROWS, BLOCK=4
        )
        for hit, src, dst in ((hits[0], 4, 2), (hits[1], 11, 7)):
            if hit:
                want[dst * 7 : dst * 7 + 7] = want[src * 7 : src * 7 + 7]
                want_ids[dst] = src
        assert hidden.data == want and ids.data == want_ids


# ---- step 2: GDP convolution and recurrence --------------------------------


def _generic_conv_kernel():
    """vLLM's own `_causal_conv1d_update_kernel`, from the image or a copy of it."""
    tail = "model_executor/layers/mamba/ops/causal_conv1d.py"
    for root in (
        os.environ.get("VLLM_IMAGE_SRC", ""),
        str(Path.home() / "inference-jobs/mistral5-tp8-20261227/image-src/vllm"),
        "/usr/local/lib/python3.14/dist-packages/vllm",
    ):
        path = Path(root) / tail
        if root and path.is_file():
            tree = ast.parse(path.read_text())
            tree.body = [
                n for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == "_causal_conv1d_update_kernel"
            ]
            names = {"tl": tl, "triton": triton}
            exec(compile(tree, str(path), "exec"), names)
            return names["_causal_conv1d_update_kernel"]
    return None


SLOTS, COLS = 8, 3 + K


class Conv:
    """State [slots, dim, cols] (or [slots, cols, dim]) and weights of one layer."""

    def __init__(self, rng, dim, dim_first):
        self.dim = dim
        self.strides = (dim * COLS, COLS, 1) if dim_first else (dim * COLS, 1, dim)
        self.weight = Buf([rng.gauss(0, 1) for _ in range(dim * 4)], "bf16")
        self.state = [rng.gauss(0, 1) for _ in range(SLOTS * dim * COLS)]

    def run(self, kernel, state, rows, state_indices, accepted, ctl):
        """The update of a window of ROWS rows, then the leaf row; returns the output.
        Another request, with a leaf of its own in slot 7, runs in the window before."""
        x = Buf([v for row in [*rows[::-1], *rows] for v in row], "bf16")
        slots = ints(7, state_indices.data[0])
        kernel[(2, triton.cdiv(self.dim, 64))](
            x, self.weight, None, state, slots, ints(1, accepted), ints(0, ROWS, 2 * ROWS), x,
            2, self.dim, ROWS, COLS, SLOTS,
            0, 1, self.dim, 4, 1, *self.strides, 1, 0, 1, self.dim, 0,
            HAS_BIAS=False, KERNEL_WIDTH=4, SILU_ACTIVATION=True, IS_VARLEN=True,
            IS_SPEC_DECODING=True, NP2_STATELEN=8, HAS_NULL_BLOCK=True, BLOCK_N=64,
            PDL_SUPPORTED=False,
        )
        leaf._leaf_conv_row_kernel[(triton.cdiv(self.dim, 64), 2)](
            ints(3, 0, 0, 0, *ctl.data), slots, 1, state, self.weight, x, *self.strides, 4, 1,
            self.dim, self.dim, WINDOW=ROWS, BLOCK=64,
        )
        return [x.data[r * self.dim : (r + 1) * self.dim] for r in range(ROWS, 2 * ROWS)]


PAIRS = [(k, i) for k in range(1, K) for i in range(k)]  # chain length, parent row


def _windows(rng, k, i, make_row):
    """(rows with a leaf in row k+1, rows of the plain chain that has it in row i+1)."""
    chain = [make_row() for _ in range(k + 1)]
    token = make_row()
    with_leaf = chain + [token] + [make_row() for _ in range(ROWS - k - 2)]
    plain = chain[: i + 1] + [token] + [make_row() for _ in range(ROWS - i - 2)]
    return with_leaf, plain


def test_gdp_convolution():
    kernel = _generic_conv_kernel()
    if kernel is None:
        print("  (skipped: no copy of the image's causal_conv1d.py; set VLLM_IMAGE_SRC)")
        return
    rng = random.Random(4)
    for case, (k, i) in enumerate(PAIRS):
        conv = Conv(rng, 70, dim_first=case % 2 == 0)
        slots, accepted = ints(3, 1, 4, 2, 6, 5), rng.randint(1, ROWS)
        ours, theirs = _windows(rng, k, i, lambda: [rng.gauss(0, 1) for _ in range(conv.dim)])
        off = ints(-1, -1, 0, 0)
        a, b, c = (Buf(conv.state, "bf16") for _ in range(3))
        out = conv.run(kernel, a, ours, slots, accepted, ints(k + 1, i, 0, 0))
        plain = conv.run(kernel, b, theirs, slots, accepted, off)
        today = conv.run(kernel, c, ours, slots, accepted, off)
        assert out[k + 1] == plain[i + 1] and out[k + 1] != today[k + 1]
        assert out[: k + 1] == today[: k + 1] and out[k + 2 :] == today[k + 2 :]
        assert a.data == c.data


def test_fused_convolution():
    """VLLM_MISTRAL5_DRAFT_LEAF_FUSED=1: outputs and states of 1 to 4 windows, one of them
    perhaps padding, equal the update kernel followed by the leaf-row kernel."""
    kernel = _generic_conv_kernel()
    if kernel is None:
        print("  (skipped: no copy of the image's causal_conv1d.py; set VLLM_IMAGE_SRC)")
        return
    rng = random.Random(14)
    dim, block = 70, 64
    leaves = [(-1, -1), *((k + 1, i) for k, i in PAIRS), *((K, i) for i in range(K - 1))]
    for case in range(3 * len(leaves)):
        n = case % 4 + 1
        ctl = [leaves[case % len(leaves)], *(rng.choice(leaves) for _ in range(n - 1))]
        control = ints(*(x for pair in ctl for x in (*pair, 0, 0)))
        strides = (dim * COLS, COLS, 1) if case % 2 else (dim * COLS, 1, dim)
        index = [s for slot in rng.sample(range(1, SLOTS), n) for s in (slot, *[0] * (ROWS - 1))]
        if case % 5 == 4 and n > 1:
            index[(n - 1) * ROWS] = 0  # a padding window
        accepted = ints(*(rng.randint(1, ROWS) for _ in range(n)))
        starts = ints(*range(0, n * ROWS + 1, ROWS))
        weight = Buf([rng.gauss(0, 1) for _ in range(dim * 4)], "bf16")
        rows = [rng.gauss(0, 1) for _ in range(n * ROWS * dim)]
        first = [rng.gauss(0, 1) for _ in range(SLOTS * dim * COLS)]
        x, y, a, b = Buf(rows, "bf16"), Buf(rows, "bf16"), Buf(first, "bf16"), Buf(first, "bf16")
        kernel[(n, triton.cdiv(dim, block))](
            x, weight, None, a, ints(*index[::ROWS]), accepted, starts, x,
            n, dim, ROWS, COLS, SLOTS, 0, 1, dim, 4, 1, *strides, 1, 0, 1, dim, 0,
            HAS_BIAS=False, KERNEL_WIDTH=4, SILU_ACTIVATION=True, IS_VARLEN=True,
            IS_SPEC_DECODING=True, NP2_STATELEN=8, HAS_NULL_BLOCK=True, BLOCK_N=block,
            PDL_SUPPORTED=False,
        )
        leaf._leaf_conv_row_kernel[(triton.cdiv(dim, block), n)](
            control, ints(*index), ROWS, a, weight, x, *strides, 4, 1, dim, dim, WINDOW=ROWS, BLOCK=block,
        )
        leaf._leaf_conv_update_kernel[(triton.cdiv(dim, block), n)](
            control, y, weight, b, ints(*index), accepted, starts, dim, dim, 4, 1, *strides, ROWS, BLOCK=block,
        )
        assert x.data == y.data and a.data == b.data, (case, ctl)
        assert a.data != Buf(first, "bf16").data


_GDP = None
H, HV, NH, KD, VD = 1, 2, 3, 128, 64
DIM = H * KD * (1 + NH) + HV * NH * VD
STATE = HV * VD * KD


def _gdp_library():
    global _GDP
    if _GDP is None:
        _GDP = cuda_cpu.load(NVIDIA / "_sm121_glue_fusion.cu")
        fn = _GDP.sm121_launch_gdp_fused_decode
        i, q, p = ctypes.c_int, ctypes.c_int64, ctypes.c_uint64
        fn.argtypes = [i] * 5 + [p, q] * 3 + [p, p, i, ctypes.c_float, p, q, p, q, q, p, p, p, q, q, p, p]
        _GDP.sm121_launch_draft_local_max_lse_quad.argtypes = [i, i, i, p, q, p, q, p, p, p, i, p]
        _GDP.sm121_launch_draft_post_ag_reduce.argtypes = [i, i, p, p, p, p, i, p, p, p, p]
    return _GDP


def _bf16_array(values):
    return (ctypes.c_uint16 * len(values))(
        *(struct.unpack("I", struct.pack("f", bf16(v)))[0] >> 16 for v in values)
    )


class Gdp:
    def __init__(self, rng, bv):
        self.bv = bv
        self.a_log = (ctypes.c_float * HV)(*(rng.gauss(0, 0.5) for _ in range(HV)))
        self.dt = (ctypes.c_float * HV)(*(rng.gauss(0, 0.3) for _ in range(HV)))

    def run(self, state, rows, gates, slots, accepted, ctl=None):
        """One verify window per entry of `accepted` (or one, for a number); `state` is
        updated in place. Returns the rows' outputs."""
        accepted = accepted if isinstance(accepted, list) else [accepted]
        n = len(accepted)
        assert len(rows) == len(slots) == n * ROWS
        address = lambda array: ctypes.addressof(array) if array is not None else 0  # noqa: E731
        qkv = _bf16_array([v for row in rows for v in row])
        decay = _bf16_array([v for g in gates for v in g[:HV]])
        beta = _bf16_array([v for g in gates for v in g[HV:]])
        out = (ctypes.c_uint16 * (n * ROWS * HV * VD))()
        index = (ctypes.c_int32 * len(slots))(*slots)
        starts, count = (ctypes.c_int32 * (n + 1))(*range(0, n * ROWS + 1, ROWS)), (ctypes.c_int32 * n)(*accepted)
        control = (ctypes.c_int32 * (4 * n))(*ctl) if ctl else None
        status = _gdp_library().sm121_launch_gdp_fused_decode(
            n, H, HV, NH, self.bv, address(qkv), DIM, address(decay), HV, address(beta), HV * NH,
            address(self.a_log), address(self.dt), 1, -10.0, address(state), STATE, address(index),
            ROWS, 1, address(starts), address(count), address(out), HV * VD, VD, address(control), 0,
        )
        assert status == 0
        return [out[r * HV * VD : (r + 1) * HV * VD] for r in range(n * ROWS)]


def _gate(rng):
    return [rng.gauss(0, 0.5) for _ in range(HV * (1 + NH))]


def _new_state(rng, slots=SLOTS):
    return (ctypes.c_float * (slots * STATE))(*(rng.gauss(0, 0.2) for _ in range(slots * STATE)))


def _copy(array):
    return type(array).from_buffer_copy(array)


def _check_gdp_recurrence(bv, pairs):
    rng = random.Random(50 + bv)
    start = _new_state(rng)
    slots = [3, 1, 4, 2, 6, 5]
    for k, i in pairs:
        gdp = Gdp(rng, bv=bv)
        accepted = rng.randint(1, ROWS)
        ours, theirs = _windows(
            rng, k, i, lambda: ([rng.gauss(0, 0.3) for _ in range(DIM)], _gate(rng))
        )
        a, b, c, d = (_copy(start) for _ in range(4))
        out = gdp.run(a, *zip(*ours), slots, accepted, (k + 1, i, 0, 0))
        plain = gdp.run(b, *zip(*theirs), slots, accepted)
        today = gdp.run(c, *zip(*ours), slots, accepted)
        idle = gdp.run(d, *zip(*ours), slots, accepted, (-1, -1, 0, 0))
        at = lambda state, row: bytes(state)[slots[row] * STATE * 4 : (slots[row] + 1) * STATE * 4]  # noqa: E731
        assert out[k + 1] == plain[i + 1] and out[k + 1] != today[k + 1]
        assert at(a, k + 1) == at(b, i + 1)
        assert out[: k + 1] == today[: k + 1]
        assert all(at(a, r) == at(c, r) for r in range(k + 1))
        assert idle == today and bytes(c) == bytes(d)


# One test per tile size of the kernel, all ten (chain length, parent) pairs together.
def test_gdp_recurrence_bv1():
    _check_gdp_recurrence(1, PAIRS[0::4])


def test_gdp_recurrence_bv2():
    _check_gdp_recurrence(2, PAIRS[1::4])


def test_gdp_recurrence_bv4():
    _check_gdp_recurrence(4, PAIRS[2::4])


def test_gdp_recurrence_bv8():
    _check_gdp_recurrence(8, PAIRS[3::4])


def test_gdp_recurrence_two_requests():
    """Each request keeps to its own leaf: the same bits as when it runs alone."""
    rng = random.Random(60)
    gdp, start = Gdp(rng, bv=8), _new_state(rng, 13)
    rows = [[rng.gauss(0, 0.3) for _ in range(DIM)] for _ in range(2 * ROWS)]
    gates = [_gate(rng) for _ in range(2 * ROWS)]
    slots, accepted, ctl = [3, 1, 4, 2, 6, 5, 9, 12, 7, 8, 11, 10], [2, 5], [3, 1, 0, 0, 5, 0, 0, 0]
    both, alone = _copy(start), _copy(start)
    together = gdp.run(both, rows, gates, slots, accepted, ctl)
    apart = []
    for w in range(2):
        cut = slice(w * ROWS, (w + 1) * ROWS)
        apart += gdp.run(alone, rows[cut], gates[cut], slots[cut], accepted[w], ctl[w * 4 : w * 4 + 4])
    assert together == apart and bytes(both) == bytes(alone)


# ---- step 3: sparse indexer ------------------------------------------------


def _topk(scores, stride, lengths, topk):
    """What the engine's top-k returns: best first, -1 beyond the row's length."""
    out = []
    for r, n in enumerate(lengths):
        row = scores[r * stride : r * stride + n]
        best = sorted(range(n), key=lambda c: (-row[c], c))[:topk]
        out += best + [-1] * (topk - len(best))
    return out


def test_indexer_rows():
    rng = random.Random(6)
    for case, (k, i) in enumerate(PAIRS * 3):
        topk = 32
        before = (0, rng.randint(1, 20), rng.randint(40, 90))[case % 3]  # P
        width = before + ROWS + 4
        score = {}

        def run(keys, queries, ctl):
            """keys[p] and queries[r] name contents; equal names score equally. Another
            request with its own leaf comes first."""
            logits = [rng.gauss(0, 1) for _ in range(ROWS * width)]
            for q in queries:
                for p in range(width):
                    name = (q, keys[p] if p < len(keys) else ("free", p))
                    logits.append(score.setdefault(name, round(rng.gauss(0, 1), 1)))  # with ties
            logits, control = floats(logits), ints(3, 0, 0, 0, *ctl)
            lengths = ints(*range(1, 1 + ROWS), *(before + 1 + r for r in range(ROWS)))
            short = ints(*[0] * 2 * ROWS)
            leaf._leaf_topk_input_kernel[(2 * ROWS,)](control, logits, width, lengths, short, WINDOW=ROWS)
            assert short.data[:ROWS] == [1, 2, 3, 2, 5, 6]
            found = ints(*_topk(logits.data, width, short.data, topk))
            leaf._leaf_topk_output_kernel[(2, 2)](
                control, lengths, found, topk, topk, WINDOW=ROWS, BLOCK=16
            )
            return [found.data[r * topk : (r + 1) * topk] for r in range(ROWS, 2 * ROWS)]

        history = [("old", p) for p in range(before)]
        ours, theirs = _windows(rng, k, i, lambda: ("token", rng.random()))
        with_leaf, plain = history + ours, history + theirs
        got = run(with_leaf, ours, (k + 1, i, 0, 0))
        want = run(plain, theirs, (-1, -1, 0, 0))
        today = run(with_leaf, ours, (-1, -1, 0, 0))
        # The leaf row reads the same contents, in the same order, as in a plain chain.
        assert [with_leaf[p] if p >= 0 else None for p in got[k + 1]] == [
            plain[p] if p >= 0 else None for p in want[i + 1]
        ]
        assert got[: k + 1] == today[: k + 1] and got[k + 2 :] == today[k + 2 :]


def test_indexer_rows_with_key_split():
    """Long contexts: every rank scores its own positions only, and the ranks' best are
    merged by (score, lower position first), as the engine does."""
    rng = random.Random(10)
    world, group, topk = 4, 4, 16
    dropped = 0
    for case, (k, i) in enumerate(PAIRS * 4):
        before = (3, 30, 61, 200)[case % 4]  # P: also ranks with fewer positions than k
        width = (before + 2 * ROWS) // world + 2 * group
        history = [round(rng.gauss(0, 1), 1) for _ in range(before)]  # one query, with ties
        ours, theirs = _windows(rng, k, i, lambda: round(rng.gauss(0, 1), 1))
        other = [round(rng.gauss(0, 1), 1) for _ in range(before + ROWS)]

        def select(row_scores, ctl):
            """The merged top-k of all rows of two requests; the first has no leaf."""
            nonlocal dropped
            candidates = [[] for _ in range(2 * ROWS)]
            lengths = ints(*(before + 1 + r for r in range(ROWS)) , *(before + 1 + r for r in range(ROWS)))
            control = ints(-1, -1, 0, 0, *ctl)
            for rank in range(world):
                logits, local = [], []
                for r, n in enumerate(lengths.data):
                    mine = [p for p in range(n) if p // group % world == rank]
                    local.append(len(mine))
                    logits += [row_scores[r // ROWS][p] for p in mine] + [99.0] * (width - len(mine))
                logits = floats(logits)
                split = dict(WINDOW=ROWS, TP_RANK=rank, TP_WORLD=world, INTERLEAVE=group)
                leaf._leaf_split_hide_kernel[(2,)](control, logits, width, lengths, **split)
                found = ints(*_topk(logits.data, width, local, topk))
                before_drop = found.data.count(-1)
                leaf._leaf_split_drop_kernel[(2, 2)](control, lengths, found, topk, topk, BLOCK=8, **split)
                dropped += found.data.count(-1) - before_drop
                for r in range(2 * ROWS):
                    for c in found.data[r * topk : (r + 1) * topk]:
                        if c >= 0:
                            position = (c // group * world + rank) * group + c % group
                            candidates[r].append((-logits.data[r * width + c], position))
            return [[p for _, p in sorted(row)[:topk]] for row in candidates]

        got = select((other, history + ours), (k + 1, i, 0, 0))
        plain = select((other, history + theirs), (-1, -1, 0, 0))
        today = select((other, history + ours), (-1, -1, 0, 0))
        moved = [before + k + 1 if p == before + i + 1 else p for p in plain[ROWS + i + 1]]
        assert got[ROWS + k + 1] == moved, (before, k, i)
        assert got[: ROWS + k + 1] == today[: ROWS + k + 1] and got[ROWS + k + 2 :] == today[ROWS + k + 2 :]
    assert dropped > 20


# ---- step 4: the move ------------------------------------------------------


class Cells:
    """A fake `[shape]` tensor over a ctypes byte array, enough for the job builders."""

    def __init__(self, memory, itemsize, shape, strides, offset=0):
        self.memory, self.size, self.shape, self.strides, self.offset = (
            memory, itemsize, shape, strides, offset,
        )

    def element_size(self):
        return self.size

    def stride(self, axis):
        return self.strides[axis]

    def data_ptr(self):
        return ctypes.addressof(self.memory) + self.offset

    def numel(self):
        out = 1
        for n in self.shape:
            out *= n
        return out

    def is_contiguous(self):
        return True

    def __getitem__(self, index):
        assert index == 0
        return Cells(self.memory, self.size, self.shape[1:], self.strides[1:], self.offset)


def _launch_move(library, jobs, ctl, groups):
    """`ctl` and the row slots in `groups` hold one or more requests, ROWS rows each."""
    requests = len(ctl) // 4
    fields = [x for job, _ in jobs for x in job]
    chunks = [x for chunk in leaf.chunk_jobs(jobs) for x in chunk]
    table, blocks = (ctypes.c_int64 * len(fields))(*fields), (ctypes.c_int32 * len(chunks))(*chunks)
    control = (ctypes.c_int32 * len(ctl))(*ctl)
    library.draft_leaf_launch_move.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.c_uint64,
    ]
    status = library.draft_leaf_launch_move(
        ctypes.addressof(table), ctypes.addressof(blocks), len(chunks) // 4, ctypes.addressof(control),
        len(groups),
        (ctypes.c_uint64 * len(groups))(*(ctypes.addressof(g) for g in groups)),
        (ctypes.c_int * len(groups))(*(ctypes.sizeof(g._type_) * 17 for g in groups)),
        (ctypes.c_int64 * len(groups))(*(ctypes.sizeof(g._type_) * ROWS for g in groups)),
        requests, 0,
    )
    assert status == 0


def test_move_of_attention_and_indexer_rows():
    library = cuda_cpu.load(GPU / "spec_decode/_draft_leaf.cu")
    rng = random.Random(7)
    page, blocks, kv_row, key_row = 8, 7, 528, 132
    stride = page * (kv_row + key_row)  # both caches packed into one block, as vLLM does
    # Two requests; the first crosses into another block.
    row_slots = (ctypes.c_int64 * (2 * ROWS))(6, 7, 24, 25, 26, 27, *range(40, 46))
    for ctl in (
        (4, 1, 1, 2, -1, -1, 0, 0), (5, 0, 1, 1, 3, 1, 1, 2), (4, 1, 0, 2, 5, 3, 1, 4), (-1, -1, 0, 0) * 2,
    ):
        memory = (ctypes.c_uint8 * (blocks * stride)).from_buffer_copy(rng.randbytes(blocks * stride))
        before = bytes(memory)
        kv = Cells(memory, 1, (blocks, page, kv_row), (stride, kv_row, 1))
        keys = Cells(memory, 1, (blocks, page, key_row), (stride, key_row, 1), page * kv_row)
        jobs = leaf._kv_jobs(kv, 0) + leaf._indexer_jobs(keys, 0)
        _launch_move(library, jobs, ctl, [row_slots])
        want = bytearray(before)
        for w in range(2):
            row, _, hit, target = ctl[w * 4 : w * 4 + 4]
            for start, size in (
                (0, kv_row), (page * kv_row, 128), (page * (kv_row + 128), 4),
            ) if hit else ():
                at = lambda slot: slot // page * stride + start + slot % page * size  # noqa: E731
                src, dst = at(row_slots[w * ROWS + row]), at(row_slots[w * ROWS + target])
                want[dst : dst + size] = before[src : src + size]
        assert bytes(memory) == bytes(want), ctl


# The pool of this model on 8 ranks: a block row of 320 tokens holds, side by side, 13
# attention pages (320 * 528 bytes) and 13 * 5 indexer pages (64 * 132 bytes); the last
# layer of each kind is the draft's. Recurrent states take whole rows of the same pool.
POOL_BLOCKS, POOL_PAGE, POOL_LAYERS, STATE_GROUPS = 13547, 320, 13, 4
POOL_ROW = POOL_PAGE * POOL_LAYERS * (528 + 132)
INDEXER_PAGES = POOL_ROW // (64 * 132)  # per block row, 325


def _kv_slot(block, position):
    """As `block_tables.compute_slot_mappings`: what attention rows are written at."""
    return block * POOL_PAGE + position % POOL_PAGE


def _indexer_slot(block, position):
    """As `get_compressed_slot_mapping(compress_ratio=1)`: 64-token pages of the pool."""
    return (block * INDEXER_PAGES + position % POOL_PAGE // 64) * 64 + position % 64


class Rows(list):
    """Row slots of one layer kind; `data_ptr` tells shared from separate buffers."""

    dtype = "int"
    data_ptr = lambda self: id(self)  # noqa: E731
    stride = lambda self: (1,)  # noqa: E731
    reshape = lambda self, _: self  # noqa: E731
    tolist = lambda self: list(self)  # noqa: E731
    __getitem__ = lambda self, index: (  # noqa: E731
        Rows(list.__getitem__(self, index)) if isinstance(index, slice) else list.__getitem__(self, index)
    )


def _bind_pool(memory):
    """The real `bind_target` over all target layers of that pool. Returns the leaf, its
    jobs, and the byte spans (offset, size, slot -> offset) the layers write, by kind."""
    Gdp_ = type("MistralGDPAttention", (), {"cake_windows": None, "_use_sm121_gdp_fused_decode": True})
    Keys_ = type("MistralIndexerCache", (), {})
    Attention_, Impl_ = type("Attention", (), {}), type("SparseMQAImpl", (), {})
    layers, groups, spans = {}, [[]], {"kv": [], "indexer": [], "gdp": []}
    for n in range(POOL_LAYERS):
        kv_at, keys_at = n * POOL_PAGE * 528, POOL_LAYERS * POOL_PAGE * 528 + n * 5 * 64 * 132
        keys, kv = Keys_(), Attention_()
        keys.kv_cache = Cells(
            memory, 1, ((POOL_BLOCKS - 1) * INDEXER_PAGES + 5, 64, 132), (64 * 132, 132, 1), keys_at)
        kv.kv_cache = {(slice(None), 0): Cells(memory, 1, (POOL_BLOCKS, POOL_PAGE, 528), (POOL_ROW, 528, 1), kv_at)}
        kv.impl = Impl_()
        kv.is_draft_layer = keys.is_draft_layer = n == POOL_LAYERS - 1
        for name, layer in ((f"layers.{n}.indexer", keys), (f"layers.{n}.attn", kv)):
            layers[name] = layer
            groups[0].append(name)  # one cache group, the indexer first, as in the crash
        if n < POOL_LAYERS - 1:
            spans["kv"].append((528, lambda s, a=kv_at: a + s // 320 * POOL_ROW + s % 320 * 528))
            for size, start, step in ((128, 0, 128), (4, 64 * 128, 4)):
                spans["indexer"].append(
                    (size, lambda s, a=keys_at + start, step=step: a + s // 64 * 64 * 132 + s % 64 * step))
    for g in range(STATE_GROUPS):
        groups.append([])
        for n in range(10):
            layer, name, at = Gdp_(), f"gdp.{g}.{n}", n * 200000
            conv = Cells(memory, 2, (POOL_BLOCKS, DIM, COLS), (POOL_ROW // 2, COLS, 1), at)
            state = Cells(memory, 4, (POOL_BLOCKS, HV, VD, KD), (POOL_ROW // 4, VD * KD, KD, 1), at + 100000)
            assert 2 * DIM * COLS <= 100000 and 4 * HV * VD * KD <= 100000
            layer._conv_state_and_weight, layer.kv_cache = (lambda conv=conv: (conv, None)), (None, state)
            layer.is_draft_layer = False
            layers[name] = layer
            groups[-1].append(name)
            spans["gdp"].append((4 * HV * VD * KD, lambda s, a=at + 100000: a + s * POOL_ROW))
    stubs = {
        "vllm.model_executor.layers.attention": types.SimpleNamespace(Attention=Attention_),
        "vllm.models.mistral.mistral_large5.nvidia.gdp": types.SimpleNamespace(MistralGDPAttention=Gdp_),
        "vllm.models.mistral.mistral_large5.nvidia.indexer": types.SimpleNamespace(MistralIndexerCache=Keys_),
        "vllm.models.mistral.mistral_large5.nvidia.sparse_mqa": types.SimpleNamespace(SparseMQAImpl=Impl_),
    }
    for name in list(stubs):
        parts = name.split(".")
        for n in range(1, len(parts)):
            stubs.setdefault(".".join(parts[:n]), types.ModuleType(parts[0]))
    config = types.SimpleNamespace(kv_cache_groups=[types.SimpleNamespace(layer_names=g) for g in groups])
    this, jobs = _state(ctl=types.SimpleNamespace(device=None), _warm_up=lambda *a: None), []
    old = leaf.torch, leaf.chunk_jobs, leaf._load_library, {name: sys.modules.get(name) for name in stubs}
    leaf.torch = types.SimpleNamespace(tensor=lambda x, **_: types.SimpleNamespace(shape=(len(x),)), int64=0, int32=0)
    leaf.chunk_jobs, leaf._load_library = lambda found: jobs.extend(found) or [], lambda: None
    sys.modules.update(stubs)
    try:
        this.bind_target(layers, config, 0, None)
    finally:
        leaf.torch, leaf.chunk_jobs, leaf._load_library, saved = old
        leaf._TARGET = None
        for name, module in saved.items():
            sys.modules.pop(name) if module is None else sys.modules.update({name: module})
    return this, jobs, spans


def test_move_in_the_real_pool_layout():
    """Every layer's rows at the slots its own write path uses, up to the last block."""
    import mmap

    pool = mmap.mmap(-1, POOL_BLOCKS * POOL_ROW, flags=mmap.MAP_PRIVATE | mmap.MAP_ANON)  # 37 GB, unused ones free
    memory = (ctypes.c_uint8 * len(pool)).from_buffer(pool)
    library = cuda_cpu.load(GPU / "spec_decode/_draft_leaf.cu")
    this, jobs, spans = _bind_pool(memory)
    assert INDEXER_PAGES == 325 and len(jobs) == 12 * 3 + 40 * 2
    kinds = ["indexer", "kv", *["gdp"] * STATE_GROUPS]
    assert [len(m) for m in this._members] == [12, 12, 10, 10, 10, 10]
    assert this._limits[:2] == [((POOL_BLOCKS - 1) * INDEXER_PAGES + 5, 64), (POOL_BLOCKS, POOL_PAGE)]
    rng = random.Random(11)
    # The round that failed on the Sparks: these are the two slots its check printed.
    assert [_indexer_slot(395, 267 + r) for r in (3, 1)] == [8216270, 8216268]
    crash = [(395, 267 + r) for r in range(ROWS)]
    last = [(POOL_BLOCKS - 1, 314 + r) for r in range(ROWS)]  # the last tokens of the pool
    pages = [(10807, 61 + r) for r in range(ROWS)]  # over an edge of the indexer's pages
    split = [(12000, 318), (12000, 319), *((7, 320 + r) for r in range(4))]  # over two blocks
    low = [(20, 100 + r) for r in range(ROWS)]
    for case, (windows, ctl) in enumerate((
        ((crash, last), (3, 0, 1, 1, 5, 3, 1, 4)), ((pages, split), (5, 1, 1, 2, 4, 1, 1, 2)),
        ((low, crash), (4, 1, 1, 2, 3, 0, 0, 1)),
    )):
        states = [rng.sample(range(13000, POOL_BLOCKS - 1), 2 * ROWS) for _ in range(STATE_GROUPS)]
        slots = [
            Rows(_indexer_slot(*at) for window in windows for at in window),
            Rows(_kv_slot(*at) for window in windows for at in window),
            *map(Rows, states),
        ]
        metadata = {}
        for members, kind, rows in zip(this._members, kinds, slots):
            field = "spec_state_indices_tensor" if kind == "gdp" else "slot_mapping"
            metadata.update(dict.fromkeys(members, types.SimpleNamespace(**{field: rows})))
        this.check_slots(metadata)
        this.armed, this.ctl = 2, types.SimpleNamespace()
        this.ctl = type("Ctl", (), {"__getitem__": lambda self, _: Rows([ctl[:4], ctl[4:]])})()
        this.check_move(metadata)
        arrays = [
            ((ctypes.c_int32 if kind == "gdp" else ctypes.c_int64) * (2 * ROWS))(*rows)
            for kind, rows in zip(kinds, slots)
        ]
        kv_blocks = {block for window in windows for block, _ in window}
        used = kv_blocks | {s for group in states for s in group}
        for block in used:
            pool[block * POOL_ROW : (block + 1) * POOL_ROW] = rng.randbytes(POOL_ROW)
        before = {block: pool[block * POOL_ROW : (block + 1) * POOL_ROW] for block in used}

        def wanted():
            want = {block: bytearray(before[block]) for block in used}
            for w in range(2):
                row, _, hit, target = ctl[w * 4 : w * 4 + 4]
                for kind, rows in zip(kinds[:2], slots) if hit else ():
                    for size, at in spans[kind]:
                        src, dst = at(rows[w * ROWS + row]), at(rows[w * ROWS + target])
                        block, start = divmod(src, POOL_ROW)
                        value = before[block][start : start + size]
                        block, start = divmod(dst, POOL_ROW)
                        want[block][start : start + size] = value
            return want

        def same_blocks(want, blocks):
            return all(pool[b * POOL_ROW : (b + 1) * POOL_ROW] == want[b] for b in blocks)

        want = wanted()
        if windows[0] is low:
            # As it was: attention rows moved at the indexer's slots. No fault at this
            # low block, but the leaf's rows do not arrive.
            old = [([*job[:5], 0, *job[6:]], n) if job[5] == 1 else (job, n) for job, n in jobs]
            _launch_move(library, old, ctl, arrays)
            assert not same_blocks(want, kv_blocks), "the old grouping must fail here"
            for block in used:
                pool[block * POOL_ROW : (block + 1) * POOL_ROW] = before[block]
        _launch_move(library, jobs, ctl, arrays)
        # A job writes one row only, so a row in the wrong place is one missing here.
        assert same_blocks(want, kv_blocks), case
        for group in states:
            for w in range(2):
                row, _, hit, target = ctl[w * 4 : w * 4 + 4]
                for size, at in spans["gdp"]:
                    src, dst = at(group[w * ROWS + (row if hit else target)]), at(group[w * ROWS + target])
                    block, start = divmod(src, POOL_ROW)
                    assert pool[dst : dst + size] == before[block][start : start + size], case

    # At server start: one layer that writes at other slots than its group's move.
    metadata["layers.4.attn"] = types.SimpleNamespace(slot_mapping=slots[0])
    try:
        this.check_slots(metadata)
        raise AssertionError("must refuse to start")
    except RuntimeError as error:
        assert "layers.4.attn does not write at the row slots of layers.0.attn" in str(error)


def test_move_range_check():
    """VLLM_MISTRAL5_STAGE_CHECK=1 passes good slots and names each bad one."""
    class Rows(list):
        reshape = lambda self, _: self  # noqa: E731
        tolist = lambda self: list(self)  # noqa: E731
        __getitem__ = lambda self, index: Rows(list.__getitem__(self, index))  # noqa: E731

    notes, old = [], leaf.stage_check
    leaf.stage_check = types.SimpleNamespace(ENABLED=True, note=notes.append)
    try:
        for slot, ctl, bad in (
            (55, [4, 1, 1, 2], None), (56, [4, 1, 1, 2], "slot 56 of 56"),
            (56, [4, 1, 0, 2], None), (56, [5, 1, 1, 2], None),  # no hit; not moved
            (9, [6, 1, 1, 2], "row 6 of window 0"),
        ):
            kv, state = [40, 41, 42, 43, slot, 45], [3, 1, 4, 2, 6, 5]
            this = types.SimpleNamespace(
                armed=1, window=ROWS, ctl=Rows([ctl]),
                _groups=[("kv", False), ("gdp", True)], _limits=[(7, 8), (7, 1)],
            )
            metadata = {
                "kv": types.SimpleNamespace(slot_mapping=Rows(kv)),
                "gdp": types.SimpleNamespace(spec_state_indices_tensor=Rows(state)),
            }
            try:
                leaf.DraftLeaf.check_move(this, metadata)
                found = None
            except RuntimeError as error:
                found = str(error)
            assert (found is None) if bad is None else bad in found, (slot, ctl, found)
        assert len(notes) == 5 and "'gdp': [3, 1, 4, 2, 6, 5]" in notes[0]
    finally:
        leaf.stage_check = old


def test_stage_check_names_the_stage():
    logged, state = [], {"fault": False}

    def synchronize():
        state["calls"] = state.get("calls", 0) + 1
        if state["fault"]:
            raise RuntimeError("illegal memory access")

    def load(flag):
        with environment(VLLM_MISTRAL5_STAGE_CHECK=flag):
            module = _import(GPU / "spec_decode/stage_check.py")
        module.torch = types.SimpleNamespace(cuda=types.SimpleNamespace(synchronize=synchronize))
        module.logger = types.SimpleNamespace(error=lambda text, *args: logged.append(text % args))
        return module

    off = load("0")
    off.stage_done("anything")
    assert not off.ENABLED and "calls" not in state
    on = load("1")
    on.note("slots 1 2 3")
    on.stage_done("sampling")
    state["fault"] = True
    try:
        on.stage_done("leaf move")
        raise AssertionError("the fault must not be swallowed")
    except RuntimeError as error:
        assert "illegal" in str(error)
    assert "stage 'leaf move' (last good stage: 'sampling'). slots 1 2 3" in logged[0]


def test_round_after_a_hit_equals_a_plain_one():
    """Leaf round, move, next round: the same bits as a plain chain with that token."""
    kernel = _generic_conv_kernel()
    if kernel is None:
        print("  (skipped: no copy of the image's causal_conv1d.py)")
        return
    library = cuda_cpu.load(GPU / "spec_decode/_draft_leaf.cu")
    rng = random.Random(8)
    slots = [3, 1, 4, 2, 6, 5]
    start = _new_state(rng)
    for case, (k, i) in enumerate(((2, 0), (3, 2), (4, 1))):
        conv, gdp = Conv(rng, DIM, dim_first=case % 2 == 0), Gdp(rng, bv=2)
        make = lambda: ([rng.gauss(0, 0.5) for _ in range(DIM)], _gate(rng))  # noqa: E731
        ours, theirs = _windows(rng, k, i, make)
        following = [make() for _ in range(ROWS)]
        results = []
        for window, ctl in ((ours, (k + 1, i, 1, i + 1)), (theirs, (-1, -1, 0, 0))):
            inputs, recurrent = Buf(conv.state, "bf16"), _copy(start)
            rows, gates = zip(*window)
            rows = conv.run(kernel, inputs, rows, ints(*slots), 2, ints(*ctl))
            gdp.run(recurrent, rows, gates, slots, 2, ctl)
            memory = _bf16_array(inputs.data)
            jobs = leaf._state_jobs(
                Cells(memory, 2, (SLOTS, DIM, COLS), conv.strides),
                Cells(recurrent, 4, (SLOTS, HV, VD, KD), (STATE, VD * KD, KD, 1)),
                0,
            )
            _launch_move(library, jobs, ctl, [(ctypes.c_int32 * ROWS)(*slots)])
            inputs = Buf([struct.unpack("f", struct.pack("I", b << 16))[0] for b in memory], "bf16")
            rows, gates = zip(*following)
            rows = conv.run(kernel, inputs, rows, ints(*slots), i + 2, ints(-1, -1, 0, 0))
            results.append((rows, gdp.run(recurrent, rows, gates, slots, i + 2)))
        assert results[0] == results[1]


# ---- calibration -----------------------------------------------------------


def test_calibration_table_and_kernel():
    import draftcal

    assert calibration.EDGES == draftcal.EDGES and len(calibration.TABLE) == draftcal.CLASSES
    assert all(list(row) == sorted(row) and 0 < row[0] and row[-1] < 1 for row in calibration.TABLE)
    table = floats([x for row in (calibration.EDGES, *calibration.TABLE) for x in row])
    rng = random.Random(9)
    for step in range(K):
        conf = floats([0.0, 1.0, 0.2, 0.95, *(rng.random() for _ in range(40))])
        out = floats([0.0] * len(conf.data))
        calibration._calibrate_confidence_kernel[(len(conf.data),)](
            conf, ints(step), table, out, CLASSES=len(calibration.TABLE), BINS=len(calibration.EDGES)
        )
        want = floats([calibration.TABLE[min(step, 2)][draftcal.bin_of(p)] for p in conf.data])
        # Edges are float32 on the GPU: only 0.2 and 0.95 themselves could differ.
        assert out.data[:2] + out.data[4:] == want.data[:2] + want.data[4:]


def main():
    """All tests, one process each: the emulated kernels are slow."""
    names = [name for name in globals() if name.startswith("test_")]
    if len(sys.argv) > 1:
        for name in sys.argv[1:]:
            began = time.time()
            globals()[name]()
            print(f"PASS {name} ({time.time() - began:.0f} s)", flush=True)
        return
    running = [subprocess.Popen([sys.executable, __file__, name]) for name in names]
    failed = [name for name, process in zip(names, running) if process.wait() != 0]
    if failed:
        sys.exit(f"FAILED: {', '.join(failed)}")
    print("ALL CPU DRAFT-LEAF TESTS PASSED!")


if __name__ == "__main__":
    main()
