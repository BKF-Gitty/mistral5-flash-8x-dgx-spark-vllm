"""Exercise the real output publication boundary without importing CUDA/vLLM."""

import ast
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1] / "overlay"
ROCE = ROOT / "flashinfer/experimental/b12x/comm/roce"
GPU = ROOT / "vllm/v1/worker/gpu"


def method(path, cls, name):
    tree = ast.parse(path.read_text())
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    return ast.unparse(next(n for n in owner.body if getattr(n, "name", "") == name))


def test_async_output_exit_before_publish():
    # Poison only *at* event completion. An eager or pre-event check will miss it.
    code = "\n".join(
        [
            "from __future__ import annotations",
            "import os, types",
            method(ROCE / "roce_oneshot.py", "RoceOneshotAllReduce", "check_health"),
            method(GPU / "async_utils.py", "AsyncOutput", "get_output"),
            """
ctrl = [0] * 8
rt = types.SimpleNamespace(_ctrl_np=ctrl, _proxy=None, rank=2)
def synchronize():
    print("event", flush=True)
    if os.environ["INJECT"] == "event":
        raise RuntimeError("CUDA event failed")
    if os.environ["INJECT"] == "yes":
        ctrl[2], ctrl[3], ctrl[6], ctrl[7] = 1, 7, 1, 0
class Samples:
    def tolist(self):
        print("publish", flush=True)
        return [[17]]
out = types.SimpleNamespace(
    copy_event=types.SimpleNamespace(synchronize=synchronize),
    check_roce_health=lambda: check_health(rt),
    sampled_token_ids=Samples(), num_sampled_tokens_np=types.SimpleNamespace(tolist=lambda: [1]),
    model_runner_output=types.SimpleNamespace(), take_kv_transfer_results=None,
    num_drafted_tokens_per_req_np=None, sampling_mask_tensors=None, num_nans=None,
    logprobs_tensors=None, prompt_logprobs_dict={}, prompt_token_id_logprobs_dict={},
    pending_aux_output=None, _has_fault=None,
)
assert get_output(out).sampled_token_ids == [[17]]
""",
        ]
    )
    for inject in ("yes", "event", "no"):
        p = subprocess.run(
            [sys.executable, "-c", code],
            env=dict(os.environ, INJECT=inject),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if inject == "event":
            assert p.returncode == 1 and p.stdout == "event\n", p
            assert "FATAL RoCE" in p.stderr and "CUDA event failed" in p.stderr
        elif inject == "yes":
            assert p.returncode == 1 and p.stdout == "event\n", p
            assert "FATAL RoCE" in p.stderr and "sequence 0 " in p.stderr, p.stderr
        else:
            assert p.returncode == 0 and p.stdout == "event\npublish\n", p


def test_split_excludes_both_standalone_launchers_even_after_invalid_finish():
    from contextlib import contextmanager
    import threading
    from types import SimpleNamespace

    import pytest

    runtime = ROCE / "roce_oneshot.py"
    op = ROOT / "vllm/models/mistral/mistral_large5/nvidia/_roce_wide_residual_ops.py"
    namespace = {"contextmanager": contextmanager}
    exec(
        "from __future__ import annotations\n"
        + "\n".join(
            method(runtime, "RoceOneshotAllReduce", name)
            for name in (
                "_require_no_split",
                "_run_prepared_all_reduce",
                "_run_prepared_all_gather",
            )
        )
        + "\n"
        + method(op, "RoceWideResidual", "_finish_split"),
        namespace,
    )
    rt = SimpleNamespace(_lock=threading.Lock())
    rt._require_no_split = lambda: namespace["_require_no_split"](rt)
    owner = rt._split_owner = SimpleNamespace(_rt=rt, _split_in_flight="ar_bf16")
    with pytest.raises(ValueError):
        with namespace["_finish_split"](owner):
            raise ValueError("invalid finish")
    with pytest.raises(RuntimeError, match="does not own"):
        with namespace["_finish_split"](SimpleNamespace(_rt=rt)):
            pass
    for name in ("_run_prepared_all_reduce", "_run_prepared_all_gather"):
        with pytest.raises(RuntimeError, match="reserved"):
            namespace[name](rt, None, prepared=None)
    with namespace["_finish_split"](owner):
        pass
    rt._require_no_split()
    assert owner._split_in_flight is None


def test_wrapper_rejects_invalid_wide_finish_before_fallback():
    import threading
    from types import SimpleNamespace

    import pytest

    path = ROOT / "vllm/models/mistral/mistral_large5/nvidia/all_reduce_wide_residual.py"
    runtime = ROCE / "roce_oneshot.py"
    rt = SimpleNamespace(_lock=threading.Lock())
    op = SimpleNamespace(_rt=rt, _split_in_flight="wide_residual", _split_num_tokens=6)
    rt._split_owner = op
    namespace = {"_get_roce_split_op": lambda: op}
    functions = [
        ast.unparse(n)
        for n in ast.parse(path.read_text()).body
        if getattr(n, "name", "") in (
            "_require_split_fallback_safe",
            "_roce_wide_residual_finish",
        )
    ]
    exec(
        "from __future__ import annotations\n"
        + method(runtime, "RoceOneshotAllReduce", "_require_no_split")
        + "\n"
        + "\n".join(functions),
        namespace,
    )
    rt._require_no_split = lambda: namespace["_require_no_split"](rt)
    # Mismatch M=5 against a staged M=6. A fallthrough would try the
    # ordinary fused all-reduce at the same epoch.
    with pytest.raises(RuntimeError, match="reserved"):
        namespace["_roce_wide_residual_finish"](
            streams=SimpleNamespace(shape=(5, 3 * 5632)),
            weight=SimpleNamespace(shape=(5632,)),
            update=None,
            write_logit=None,
            retention_logit=None,
            max_forget=0.0,
            read_logit=None,
            eps=0.0,
            store_normed=True,
            quantize=False,
            split_token=None,
            dep=None,
        )
    assert rt._split_owner is op and op._split_in_flight == "wide_residual"
