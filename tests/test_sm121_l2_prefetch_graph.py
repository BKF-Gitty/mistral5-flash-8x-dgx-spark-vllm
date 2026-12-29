#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Test actual WR custom-op capture and GEMV dispatch. Default single GPU.
Use --tp8 on all ranks for the actual network exchange instead of a local copy.
"""

from __future__ import annotations

import argparse
import contextlib
import os
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm.models.mistral.mistral_large5.nvidia import (
    all_reduce_wide_residual as ar,
    sm121_bf16_packed_gemv as pack,
    sm121_l2_prefetch as pf,
)
from vllm.models.mistral.mistral_large5.nvidia._roce_wide_residual_ops import (
    RoceWideResidual,
)
from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
    WideRead,
    WideResidualConnection,
)

FLAG = "VLLM_MISTRAL5_L2_PREFETCH"
H = 5632


class LocalExchange(RoceWideResidual):
    """Exercise the same registered op and stream edges without a proxy."""

    def __init__(self):
        self.tp = 8
        self.capacity = self.capacity_fp32 = 32

    def run_into(self, *, partial, streams, outputs, **kwargs):
        new, first, _, _, second, _, _ = outputs
        new.copy_(streams)
        first.copy_(partial)
        if second is not None:
            second.copy_(streams[:, :H])


@contextlib.contextmanager
def exchange(tp8):
    if not tp8:
        with patch.object(ar, "_get_or_create_workspace", return_value=LocalExchange()):
            yield None
        return

    from test_tp8_roce_wide_two_shot import _make_vllm_config, _resolve_dist_env
    from vllm.config import set_current_vllm_config
    from vllm.distributed import parallel_state as ps

    os.environ.setdefault("VLLM_ROCENANTE_ALLREDUCE", "1")
    os.environ.setdefault("VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL", "1")
    os.environ.setdefault("VLLM_ROCENANTE_WIDE_TWO_SHOT", "1")
    os.environ.setdefault("B12X_ROCE_SPIN_LIMIT", "200000000")
    args = SimpleNamespace(
        world_size=8,
        master_addr="",
        master_port=29595,
        fabric_if="enp1s0f1np1",
        base_octet=1,
    )
    rank, world, addr, port = _resolve_dist_env(args)
    assert world == 8
    with set_current_vllm_config(_make_vllm_config(world, addr, port)):
        ps.init_distributed_environment(
            world_size=world,
            rank=rank,
            distributed_init_method=f"tcp://{addr}:{port}",
            local_rank=0,
        )
        ps.initialize_model_parallel(
            tensor_model_parallel_size=world, pipeline_model_parallel_size=1
        )
    try:
        assert isinstance(ar._get_or_create_workspace(H, 3), RoceWideResidual)
        yield ps.get_tp_group().device_communicator.roce_ar_comm
    finally:
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()


def ready(comm):
    torch.cuda.synchronize()
    if comm is not None:
        from vllm.distributed import get_tp_group

        torch.distributed.barrier(group=get_tp_group().cpu_group)


def check(comm, m, n, mode):
    os.environ[pack.ENV_SM121_BF16_LOSSLESS_PACK] = mode
    w = (torch.randn(n, H, device="cuda") * 0.02).bfloat16()
    expected = pack.maybe_pack_bf16_weight(w)
    expected_mode = {"auto": "exp4", "exp3": "exp3", "0": "plain"}[mode]
    assert (expected.mode if expected else "plain") == expected_mode
    streams = torch.randn(m, 3 * H, device="cuda", dtype=torch.bfloat16)
    # Real FFNs have two next reads and an FP32 partial. Dense mixers have one.
    two = n != 2816
    update = torch.randn(
        m, H, device="cuda", dtype=torch.float32 if two else torch.bfloat16
    )
    norm = SimpleNamespace(
        weight=torch.ones(H, device="cuda", dtype=torch.bfloat16), variance_epsilon=1e-6
    )
    connection = WideResidualConnection(3, 0.25).cuda()
    for param in connection.parameters():
        param.normal_(std=0.2)

    def body(enabled):
        reads = (WideRead(connection, norm, prefetch_weight=w if enabled else None),)
        if two:
            reads += (WideRead(connection, norm),)
        new, results = connection.write_and_read(
            streams, update, None, reads, reduce_update=True
        )
        x = results[0][1]
        y = torch.ops.vllm.ml5_sm121_bf16_gemv(x, w, False) if m <= 8 else x
        return new, *(r[1] for r in results), y

    launched = []

    def audit(weight, packed, budget, side):
        assert weight.data_ptr() == w.data_ptr() and packed is expected
        assert side.cuda_stream != torch.cuda.current_stream().cuda_stream
        launched.append(launch(weight, packed, budget, side))

    launch = pf.launch_prefix
    stream = torch.cuda.Stream()
    graphs = []
    with patch.object(pf, "launch_prefix", audit):
        # Warm the actual kernels and prove eager execution issues no hints.
        ready(comm)
        body(True)
        ready(comm)
        assert not launched
        for enabled in (False, True):
            os.environ[FLAG] = str(int(enabled))
            graph = torch.cuda.CUDAGraph()
            ctx = comm.capture(stream) if comm else contextlib.nullcontext()
            with torch.cuda.stream(stream), ctx, torch.cuda.graph(graph, stream=stream):
                outputs = body(enabled)
            graphs.append((graph, outputs))
            assert len(launched) == int(enabled and m <= 8)
    if m <= 8:
        assert 0 < launched[0] <= pf.l2_bytes(0) // 2
    ready(comm)
    with torch.cuda.stream(stream):
        for _ in range(4):
            update.add_(0.03125)
            for graph, _ in graphs:
                graph.replay()
            stream.synchronize()
            if comm is not None:
                comm.check_health()
            for off, on in zip(graphs[0][1], graphs[1][1], strict=True):
                assert torch.equal(off.view(torch.int16), on.view(torch.int16))
    print(f"M={m} N={n} {expected_mode} hints={launched} bit_diffs=0", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tp8", action="store_true")
    args = parser.parse_args()
    torch.cuda.set_device(0)
    torch.manual_seed(703)
    os.environ["VLLM_MISTRAL5_SM121_BF16_DECODE"] = "1"
    os.environ["VLLM_MISTRAL5_SM121_BF16_TP8_TUNE"] = "1"
    os.environ.pop(FLAG, None)
    assert not pf.prepare_prefetch()
    os.environ[FLAG] = "1"
    assert pf.prepare_prefetch()
    with exchange(args.tp8) as comm:
        for case in (
            (1, 3840, "0"),
            (5, 1536, "auto"),
            (6, 3840, "auto"),
            (8, 2816, "exp3"),
            (9, 2816, "exp3"),
        ):
            check(comm, *case)
    print("PASS L2 prefetch graph capture, fallback and bitwise replay")


if __name__ == "__main__":
    main()
