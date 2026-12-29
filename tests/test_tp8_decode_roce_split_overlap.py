#!/usr/bin/env python3
"""Single-GPU (`--simulate-1gpu`) & 8-Spark distributed exactness + latency test for
DECODE-only single-stream RoCEnante split-phase overlap:
  - VLLM_MISTRAL5_MOE_UP_PROJ_OVERLAP=1 (moe.py)
  - VLLM_MISTRAL5_ROCE_SPLIT_OVERLAP=1 (_roce_wide_residual.cu/ops + moe.py)
  - VLLM_MISTRAL5_MIXER_WR_SPLIT_OVERLAP=1 (_roce_wide_residual.cu/ops + model.py)

Usage inside `nemochonk-vllm:ead53fb` with `/overlay` applied:
  1. Single-GPU (1 Spark, no cluster):
       python3 /workspace/tests/test_tp8_decode_roce_split_overlap.py --simulate-1gpu
  2. Full 8-Spark RoCEnante hardware exactness + CUDA-graphed overlap latency:
       RANK=<r> WORLD_SIZE=8 MASTER_ADDR=10.0.0.1 MASTER_PORT=29589 \\
         VLLM_ROCENANTE_ALLREDUCE=1 VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL=1 \\
         python3 /workspace/tests/test_tp8_decode_roce_split_overlap.py
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import os
import sys

import torch

from vllm.models.mistral.mistral_large5.nvidia._roce_wide_residual_ops import (
    RoceWideResidual,
    _load_fused_library,
    pick_grid_x,
)

HIDDEN = 5632
LATENT = 1536
NUM_STREAMS = 3
MAX_FORGET = 0.25
RMS_EPS = 1e-6
FLAG_STRIDE = 64
SLOT_BYTES = 2 * 1024 * 1024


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


def _time_graph_us(graph: torch.cuda.CUDAGraph, warmup: int = 20, iters: int = 200) -> float:
    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        graph.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000.0 / iters


def test_default_flags_off() -> None:
    from vllm.models.mistral.mistral_large5.nvidia.model import (
        is_mixer_wr_split_overlap_enabled,
    )
    from vllm.models.mistral.mistral_large5.nvidia.moe import (
        is_moe_up_proj_overlap_enabled,
        is_roce_split_overlap_enabled,
    )

    with _env(
        {
            "VLLM_MISTRAL5_MOE_UP_PROJ_OVERLAP": None,
            "VLLM_MISTRAL5_ROCE_SPLIT_OVERLAP": None,
            "VLLM_MISTRAL5_MIXER_WR_SPLIT_OVERLAP": None,
        }
    ):
        assert not is_moe_up_proj_overlap_enabled()
        assert not is_roce_split_overlap_enabled()
        assert not is_mixer_wr_split_overlap_enabled()

    with _env(
        {
            "VLLM_MISTRAL5_MOE_UP_PROJ_OVERLAP": "1",
            "VLLM_MISTRAL5_ROCE_SPLIT_OVERLAP": "1",
            "VLLM_MISTRAL5_MIXER_WR_SPLIT_OVERLAP": "1",
        }
    ):
        assert is_moe_up_proj_overlap_enabled()
        assert is_roce_split_overlap_enabled()
        assert is_mixer_wr_split_overlap_enabled()

    print("[PASS] All 3 decode overlap flags default OFF and toggle cleanly")


def _alloc_sim_region(world: int, rails: int, device: torch.device):
    """Allocate simulated RoCEnante send/recv/flag/ctrl/counters on GPU."""
    send_buf = torch.zeros((2, SLOT_BYTES), dtype=torch.uint8, device=device)
    recv_buf = torch.zeros((world, 2, SLOT_BYTES), dtype=torch.uint8, device=device)
    flag_buf = torch.zeros((world, 2, rails, FLAG_STRIDE), dtype=torch.uint8, device=device)
    ctrl_buf = torch.zeros((16,), dtype=torch.int32, device=device)
    epoch = torch.zeros((1,), dtype=torch.int32, device=device)
    stage_c = torch.zeros((1,), dtype=torch.int32, device=device)
    tail_c = torch.zeros((1,), dtype=torch.int32, device=device)
    poison = torch.zeros((1,), dtype=torch.int32, device=device)
    return send_buf, recv_buf, flag_buf, ctrl_buf, epoch, stage_c, tail_c, poison


def _populate_peers(
    recv_buf: torch.Tensor,
    flag_buf: torch.Tensor,
    partials: list[torch.Tensor],
    rank: int,
    seq: int,
    rails: int,
) -> None:
    slot = seq & 1
    nbytes = partials[0].numel() * partials[0].element_size()
    for p, t in enumerate(partials):
        if p == rank:
            continue
        recv_buf[p, slot, :nbytes].copy_(t.contiguous().view(-1).view(torch.uint8))
        for rail in range(rails):
            flag_buf[p, slot, rail, :4].view(torch.int32).fill_(seq ^ nbytes)


def test_simulate_1gpu(device: torch.device) -> None:
    lib = _load_fused_library()
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
    spin_limit = 5_000_000

    # Dummy overlap compute workload (simulating shared_experts / humming)
    dummy_a = torch.randn((6, 5632), dtype=torch.bfloat16, device=device)
    dummy_b = torch.randn((5632, 896), dtype=torch.bfloat16, device=device)

    torch.manual_seed(2026)

    # 1. Test roce_launch_ar_bf16_start + overlap compute + roce_launch_ar_bf16_finish
    for world in (2, 4, 8):
        for rails in (1, 2):
            rank = world - 1
            (
                send_buf,
                recv_buf,
                flag_buf,
                ctrl_buf,
                epoch,
                stage_c,
                tail_c,
                poison,
            ) = _alloc_sim_region(world, rails, device)
            seq = 0
            for m in (1, 4, 5, 6, 8, 16, 32):
                seq += 1
                slot = seq & 1
                partials = [
                    torch.randn((m, LATENT), dtype=torch.bfloat16, device=device) * 0.5
                    for _ in range(world)
                ]
                ref = torch.zeros((m, LATENT), dtype=torch.float32, device=device)
                for p in partials:
                    ref = ref + p.float()
                ref_bf16 = ref.bfloat16()

                nbytes = m * LATENT * 2
                size_packs = nbytes // 16
                req = max(1, (size_packs + 1023) // 1024)
                grid_x = min(1 << (req - 1).bit_length(), 8)
                # Use dedicated counters per grid_x class (just like RoceOneshotAllReduce)
                sc = torch.zeros((1,), dtype=torch.int32, device=device)
                tc = torch.zeros((1,), dtype=torch.int32, device=device)

                rc = lib.roce_launch_ar_bf16_start(
                    grid_x,
                    stream_ptr,
                    partials[rank].data_ptr(),
                    size_packs,
                    send_buf.data_ptr(),
                    ctrl_buf.data_ptr(),
                    SLOT_BYTES,
                    epoch.data_ptr(),
                    sc.data_ptr(),
                    poison.data_ptr(),
                )
                assert rc == 0
                torch.cuda.synchronize()
                # Doorbell published, epoch NOT yet advanced!
                assert int(ctrl_buf[0].item()) == seq
                assert int(ctrl_buf[1].item()) == nbytes
                assert int(ctrl_buf[4 + slot].item()) == nbytes
                assert int(epoch.item()) == seq - 1

                # Simulate overlap GEMM + RDMA arrival from peers
                _ = torch.mm(dummy_a, dummy_b)
                _populate_peers(recv_buf, flag_buf, partials, rank, seq, rails)

                out = torch.empty_like(partials[rank])
                rc = lib.roce_launch_ar_bf16_finish(
                    world,
                    rails,
                    grid_x,
                    stream_ptr,
                    out.data_ptr(),
                    size_packs,
                    rank,
                    recv_buf.data_ptr(),
                    flag_buf.data_ptr(),
                    send_buf.data_ptr(),
                    ctrl_buf.data_ptr(),
                    SLOT_BYTES,
                    FLAG_STRIDE,
                    epoch.data_ptr(),
                    tc.data_ptr(),
                    poison.data_ptr(),
                    spin_limit,
                )
                assert rc == 0
                torch.cuda.synchronize()
                assert int(epoch.item()) == seq
                assert int(poison.item()) == 0
                assert torch.equal(out, ref_bf16), (
                    f"ar_bf16 mismatch world={world} rails={rails} M={m}: "
                    f"diff_bits={(out.view(torch.int16) != ref_bf16.view(torch.int16)).sum().item()}"
                )
    print(
        "[PASS] 1-GPU sim: split ar_bf16_start + overlap + ar_bf16_finish "
        "0-bit-diff vs FP32 rank-ordered sum across world=2,4,8 rails=1,2 M=1..32"
    )

    # 2. Test roce_launch_fused_wide_residual_start + overlap + finish vs blocking kernel (0 bit diffs!)
    for world in (2, 4, 8):
        for rails in (1, 2):
            rank = 0 if world == 2 else (world // 2)
            for streams_dtype in (torch.bfloat16, torch.float32):
                streams_is_bf16 = int(streams_dtype == torch.bfloat16)
                for sn1, q1 in ((1, 0), (0, 1), (1, 1)):
                    flags = (sn1 << 1) | (q1 << 2)
                    for m in (1, 5, 6, 8):
                        partials = [
                            torch.randn((m, HIDDEN), dtype=torch.bfloat16, device=device) * 0.2
                            for _ in range(world)
                        ]
                        streams = torch.randn(
                            (m, NUM_STREAMS * HIDDEN), dtype=streams_dtype, device=device
                        ) * 0.5
                        w_logit = torch.randn((NUM_STREAMS,), dtype=torch.float32, device=device)
                        ret_logit = torch.randn((NUM_STREAMS,), dtype=torch.float32, device=device)
                        r1_logit = torch.randn((NUM_STREAMS,), dtype=torch.float32, device=device)
                        gamma1 = torch.randn((HIDDEN,), dtype=torch.bfloat16, device=device) + 1.0

                        padded_rows = ((m + 127) // 128) * 128
                        scale_numel = padded_rows * (HIDDEN // 32)

                        # Blocking reference run
                        ref_ns = torch.empty_like(streams)
                        ref_o1 = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=device)
                        ref_q1 = torch.empty((m, HIDDEN), dtype=torch.float8_e4m3fn, device=device)
                        ref_s1 = torch.full((scale_numel,), 0xAA, dtype=torch.uint8, device=device)
                        sb, rb, fb, cb, ep, sc, tc, po = _alloc_sim_region(world, rails, device)
                        _populate_peers(rb, fb, partials, rank, 1, rails)
                        grid_x = pick_grid_x(m, 8, floor_pow2=False)
                        rc = lib.roce_launch_fused_wide_residual(
                            world, rails, streams_is_bf16, flags, grid_x, stream_ptr,
                            partials[rank].data_ptr(), m, rank,
                            rb.data_ptr(), fb.data_ptr(), sb.data_ptr(), cb.data_ptr(),
                            SLOT_BYTES, FLAG_STRIDE,
                            ep.data_ptr(), sc.data_ptr(), tc.data_ptr(), po.data_ptr(),
                            spin_limit,
                            streams.data_ptr(), 0,
                            w_logit.data_ptr(), ret_logit.data_ptr(), MAX_FORGET,
                            r1_logit.data_ptr(), gamma1.data_ptr(), RMS_EPS,
                            0, 0, 0.0,
                            ref_ns.data_ptr(),
                            ref_o1.data_ptr() if sn1 else 0,
                            ref_q1.data_ptr() if q1 else 0,
                            ref_s1.data_ptr() if q1 else 0,
                            0, 0, 0,
                        )
                        assert rc == 0

                        # Split-phase run: start -> overlap GEMM -> finish
                        got_ns = torch.empty_like(streams)
                        got_o1 = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=device)
                        got_q1 = torch.empty((m, HIDDEN), dtype=torch.float8_e4m3fn, device=device)
                        got_s1 = torch.full((scale_numel,), 0xAA, dtype=torch.uint8, device=device)
                        sb2, rb2, fb2, cb2, ep2, sc2, tc2, po2 = _alloc_sim_region(
                            world, rails, device
                        )
                        rc = lib.roce_launch_fused_wide_residual_start(
                            grid_x, stream_ptr,
                            partials[rank].data_ptr(), m,
                            sb2.data_ptr(), cb2.data_ptr(), SLOT_BYTES,
                            ep2.data_ptr(), sc2.data_ptr(), po2.data_ptr(),
                        )
                        assert rc == 0
                        torch.cuda.synchronize()
                        assert int(cb2[0].item()) == 1
                        assert int(cb2[1].item()) == m * HIDDEN * 2
                        assert int(ep2.item()) == 0  # not advanced yet!

                        _ = torch.mm(dummy_a, dummy_b)
                        _populate_peers(rb2, fb2, partials, rank, 1, rails)

                        rc = lib.roce_launch_fused_wide_residual_finish(
                            world, rails, streams_is_bf16, flags, grid_x, stream_ptr,
                            m, rank,
                            rb2.data_ptr(), fb2.data_ptr(), sb2.data_ptr(), cb2.data_ptr(),
                            SLOT_BYTES, FLAG_STRIDE,
                            ep2.data_ptr(), tc2.data_ptr(), po2.data_ptr(), spin_limit,
                            streams.data_ptr(),
                            w_logit.data_ptr(), ret_logit.data_ptr(), MAX_FORGET,
                            r1_logit.data_ptr(), gamma1.data_ptr(), RMS_EPS,
                            got_ns.data_ptr(),
                            got_o1.data_ptr() if sn1 else 0,
                            got_q1.data_ptr() if q1 else 0,
                            got_s1.data_ptr() if q1 else 0,
                        )
                        assert rc == 0
                        torch.cuda.synchronize()
                        assert int(ep2.item()) == 1
                        assert int(po2.item()) == 0
                        assert torch.equal(got_ns, ref_ns), (
                            f"new_streams bit diff world={world} rails={rails} "
                            f"dtype={streams_dtype} flags={flags} M={m}"
                        )
                        if sn1:
                            assert torch.equal(got_o1, ref_o1), (
                                f"out1 bit diff world={world} rails={rails} flags={flags} M={m}"
                            )
                        if q1:
                            assert torch.equal(
                                got_q1.view(torch.uint8), ref_q1.view(torch.uint8)
                            ), f"q1 bit diff world={world} flags={flags} M={m}"
                            assert torch.equal(got_s1, ref_s1), (
                                f"scale1 bit diff world={world} flags={flags} M={m}"
                            )

    print(
        "[PASS] 1-GPU sim: split wide_residual_start + overlap + finish "
        "0-bit-diff vs blocking roce_fused_wide_residual across world=2,4,8 "
        "rails=1,2 BF16/FP32 streams & BF16/MXFP8 reads!"
    )

    # 3. CUDA graph interleaving check (split_wr -> split_ar across 10 epochs in 1 graph!)
    world, rails, rank, m = 8, 2, 3, 6
    sb, rb, fb, cb, ep, sc_wr, tc_wr, po = _alloc_sim_region(world, rails, device)
    sc_ar = torch.zeros((1,), dtype=torch.int32, device=device)
    tc_ar = torch.zeros((1,), dtype=torch.int32, device=device)
    p_wr = [torch.randn((m, HIDDEN), dtype=torch.bfloat16, device=device) * 0.2 for _ in range(world)]
    p_ar = [torch.randn((m, LATENT), dtype=torch.bfloat16, device=device) * 0.2 for _ in range(world)]
    streams = torch.randn((m, NUM_STREAMS * HIDDEN), dtype=torch.bfloat16, device=device)
    w_logit = torch.zeros((NUM_STREAMS,), dtype=torch.float32, device=device)
    ret_logit = torch.zeros((NUM_STREAMS,), dtype=torch.float32, device=device)
    r1_logit = torch.zeros((NUM_STREAMS,), dtype=torch.float32, device=device)
    gamma1 = torch.ones((HIDDEN,), dtype=torch.bfloat16, device=device)
    ns_out = torch.empty_like(streams)
    o1_out = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=device)
    ar_out = torch.empty((m, LATENT), dtype=torch.bfloat16, device=device)
    wr_gx = pick_grid_x(m, 8, floor_pow2=False)  # 8
    ar_packs = (m * LATENT * 2) // 16
    ar_gx = min(1 << (max(1, (ar_packs + 1023) // 1024) - 1).bit_length(), 8)  # 2

    # Pre-capture graph with paired split_wr (epoch 1) + split_ar (epoch 2)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cur_ptr = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
        assert lib.roce_launch_fused_wide_residual_start(
            wr_gx, cur_ptr, p_wr[rank].data_ptr(), m,
            sb.data_ptr(), cb.data_ptr(), SLOT_BYTES,
            ep.data_ptr(), sc_wr.data_ptr(), po.data_ptr(),
        ) == 0
        _ = torch.mm(dummy_a, dummy_b)
        assert lib.roce_launch_fused_wide_residual_finish(
            world, rails, 1, (1 << 1), wr_gx, cur_ptr, m, rank,
            rb.data_ptr(), fb.data_ptr(), sb.data_ptr(), cb.data_ptr(),
            SLOT_BYTES, FLAG_STRIDE, ep.data_ptr(), tc_wr.data_ptr(), po.data_ptr(),
            spin_limit, streams.data_ptr(), w_logit.data_ptr(), ret_logit.data_ptr(),
            MAX_FORGET, r1_logit.data_ptr(), gamma1.data_ptr(), RMS_EPS,
            ns_out.data_ptr(), o1_out.data_ptr(), 0, 0,
        ) == 0
        assert lib.roce_launch_ar_bf16_start(
            ar_gx, cur_ptr, p_ar[rank].data_ptr(), ar_packs,
            sb.data_ptr(), cb.data_ptr(), SLOT_BYTES,
            ep.data_ptr(), sc_ar.data_ptr(), po.data_ptr(),
        ) == 0
        _ = torch.mm(dummy_a, dummy_b)
        assert lib.roce_launch_ar_bf16_finish(
            world, rails, ar_gx, cur_ptr, ar_out.data_ptr(), ar_packs, rank,
            rb.data_ptr(), fb.data_ptr(), sb.data_ptr(), cb.data_ptr(),
            SLOT_BYTES, FLAG_STRIDE, ep.data_ptr(), tc_ar.data_ptr(), po.data_ptr(),
            spin_limit,
        ) == 0

    # Replay 5 iterations (10 epochs) populating odd slot=1 for WR and even slot=0 for AR
    ref_ar = sum(p.float() for p in p_ar).bfloat16()
    for it in range(5):
        seq_wr = 2 * it + 1
        seq_ar = 2 * it + 2
        _populate_peers(rb, fb, p_wr, rank, seq_wr, rails)
        _populate_peers(rb, fb, p_ar, rank, seq_ar, rails)
        g.replay()
        torch.cuda.synchronize()
        assert int(ep.item()) == seq_ar
        assert int(po.item()) == 0
        assert torch.equal(ar_out, ref_ar)

    print(
        "[PASS] 1-GPU sim: CUDA graph interleaving split_wr + split_ar over 10 epochs verified"
    )


def test_distributed_hw() -> None:
    """8-Spark live RoCEnante hardware exactness & CUDA-graph overlap benchmark."""
    import torch.distributed as dist
    from vllm.config import (
        CompilationConfig,
        DeviceConfig,
        LoadConfig,
        ParallelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual import (
        _get_or_create_workspace,
        warmup_fused_allreduce_wide_residual,
    )

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    master_addr = os.environ["MASTER_ADDR"]
    master_port = int(os.environ["MASTER_PORT"])

    os.environ["VLLM_ROCENANTE_ALLREDUCE"] = "1"
    os.environ["VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL"] = "1"
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)

    vllm_cfg = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=world,
            nnodes=world,
            node_rank=rank,
            master_addr=master_addr,
            master_port=master_port,
            distributed_executor_backend="mp",
        ),
        device_config=DeviceConfig(device="cuda"),
        load_config=LoadConfig(),
        compilation_config=CompilationConfig(custom_ops=["all"]),
    )
    with set_current_vllm_config(vllm_cfg):
        init_distributed_environment(
            world_size=world,
            rank=rank,
            distributed_init_method=f"tcp://{master_addr}:{master_port}",
            local_rank=0,
            backend="nccl",
        )
        initialize_model_parallel(tensor_model_parallel_size=world)
        ok = warmup_fused_allreduce_wide_residual(
            hidden_size=HIDDEN, num_streams=NUM_STREAMS, has_mxfp8=True
        )
        assert ok, "RoceWideResidual did not initialize"
        op = _get_or_create_workspace(HIDDEN, NUM_STREAMS)
        assert isinstance(op, RoceWideResidual)
        tp_group = get_tp_group()
        roce_comm = tp_group.device_communicator.roce_ar_comm

        # Overlap compute surrogates sized to ML5 TP8 decode:
        #   - shared_experts (~80 us): 2 x (5632 x 896) GEMM/GEMV work
        #   - routed_moe (~220 us): ~5 x (5632 x 896) work
        w_shared = torch.randn((896, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
        w_moe = torch.randn((2816, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02

        if rank == 0:
            print(f"\n=== Live {world}-Rank RoCEnante Split-Phase Overlap Test ===")
            print(
                f"{'Op':28s} {'M':>2s} | {'Serial us':>10s} {'Split us':>10s} "
                f"{'Saved us':>9s} | {'Bit Diffs':>10s}"
            )

        for m in (1, 5, 6):
            torch.manual_seed(1000 + rank * 17 + m)
            x_ar = torch.randn((m, LATENT), dtype=torch.bfloat16, device=device) * 0.2
            x_wr = torch.randn((m, HIDDEN), dtype=torch.bfloat16, device=device) * 0.2
            x_comp = torch.randn((m, HIDDEN), dtype=torch.bfloat16, device=device) * 0.2
            streams = torch.randn((m, NUM_STREAMS * HIDDEN), dtype=torch.bfloat16, device=device) * 0.2
            torch.manual_seed(777)
            w_l = torch.randn((NUM_STREAMS,), dtype=torch.float32, device=device)
            r_l = torch.randn((NUM_STREAMS,), dtype=torch.float32, device=device)
            rd_l = torch.randn((NUM_STREAMS,), dtype=torch.float32, device=device)
            g1 = torch.ones((HIDDEN,), dtype=torch.bfloat16, device=device)

            # A. Latent AR (M x 1536 BF16) + shared_experts surrogate
            ref_ar = tensor_model_parallel_all_reduce(x_ar)
            tok = torch.ops.vllm.mistral_large5_roce_ar_bf16_start(x_ar)
            tmp_c = torch.nn.functional.linear(x_comp, w_shared)
            got_ar = torch.ops.vllm.mistral_large5_roce_ar_bf16_finish(x_ar, tok, tmp_c)
            torch.cuda.synchronize()
            ar_diffs = int((ref_ar.view(torch.int16) != got_ar.view(torch.int16)).sum().item())
            assert ar_diffs == 0, f"rank={rank} M={m} split AR bit diffs={ar_diffs}"

            cap_stream = torch.cuda.Stream(device=device)
            g_ser = torch.cuda.CUDAGraph()
            with torch.cuda.stream(cap_stream), roce_comm.capture(cap_stream):
                with torch.cuda.graph(g_ser, stream=cap_stream):
                    _ = tensor_model_parallel_all_reduce(x_ar)
                    _ = torch.nn.functional.linear(x_comp, w_shared)
                    _ = torch.nn.functional.linear(x_comp, w_shared)
            g_ovl = torch.cuda.CUDAGraph()
            with torch.cuda.stream(cap_stream), roce_comm.capture(cap_stream):
                with torch.cuda.graph(g_ovl, stream=cap_stream):
                    t_k = torch.ops.vllm.mistral_large5_roce_ar_bf16_start(x_ar)
                    c1 = torch.nn.functional.linear(x_comp, w_shared)
                    c2 = torch.nn.functional.linear(x_comp, w_shared)
                    _ = torch.ops.vllm.mistral_large5_roce_ar_bf16_finish(x_ar, t_k, c2)

            dist.barrier(group=tp_group.cpu_group)
            t_ser = _time_graph_us(g_ser)
            dist.barrier(group=tp_group.cpu_group)
            t_ovl = _time_graph_us(g_ovl)
            if rank == 0:
                print(
                    f"{'latent_ar + shared':28s} {m:2d} | {t_ser:9.1f}u {t_ovl:9.1f}u "
                    f"{t_ser - t_ovl:+8.1f}u | {ar_diffs:10d}"
                )

            # B. Mixer wide-residual (M x 5632 BF16) + routed_moe surrogate
            ref_ns, ref_o1, _, _, _, _, _ = (
                torch.ops.vllm.mistral_large5_fused_allreduce_wide_write_read_rms_norm(
                    streams, x_wr, None, w_l, r_l, MAX_FORGET,
                    rd_l, g1, RMS_EPS, True, False,
                    None, None, 0.0, False, False,
                )
            )
            wtok = torch.ops.vllm.mistral_large5_roce_wide_residual_start(x_wr)
            dep_m = torch.nn.functional.linear(x_comp, w_moe)
            got_ns, got_o1, _, _ = (
                torch.ops.vllm.mistral_large5_roce_wide_residual_finish(
                    streams, x_wr, w_l, r_l, MAX_FORGET,
                    rd_l, g1, RMS_EPS, True, False, wtok, dep_m
                )
            )
            torch.cuda.synchronize()
            wr_diffs = int(
                (ref_ns.view(torch.int16) != got_ns.view(torch.int16)).sum().item()
                + (ref_o1.view(torch.int16) != got_o1.view(torch.int16)).sum().item()
            )
            assert wr_diffs == 0, f"rank={rank} M={m} split WR bit diffs={wr_diffs}"

            g_wr_ser = torch.cuda.CUDAGraph()
            with torch.cuda.stream(cap_stream), roce_comm.capture(cap_stream):
                with torch.cuda.graph(g_wr_ser, stream=cap_stream):
                    _ = torch.ops.vllm.mistral_large5_fused_allreduce_wide_write_read_rms_norm(
                        streams, x_wr, None, w_l, r_l, MAX_FORGET,
                        rd_l, g1, RMS_EPS, True, False,
                        None, None, 0.0, False, False,
                    )
                    _ = torch.nn.functional.linear(x_comp, w_moe)
                    _ = torch.nn.functional.linear(x_comp, w_moe)
            g_wr_ovl = torch.cuda.CUDAGraph()
            with torch.cuda.stream(cap_stream), roce_comm.capture(cap_stream):
                with torch.cuda.graph(g_wr_ovl, stream=cap_stream):
                    tk = torch.ops.vllm.mistral_large5_roce_wide_residual_start(x_wr)
                    _ = torch.nn.functional.linear(x_comp, w_moe)
                    d2 = torch.nn.functional.linear(x_comp, w_moe)
                    _ = torch.ops.vllm.mistral_large5_roce_wide_residual_finish(
                        streams, x_wr, w_l, r_l, MAX_FORGET,
                        rd_l, g1, RMS_EPS, True, False, tk, d2
                    )

            dist.barrier(group=tp_group.cpu_group)
            t_wser = _time_graph_us(g_wr_ser)
            dist.barrier(group=tp_group.cpu_group)
            t_wovl = _time_graph_us(g_wr_ovl)
            if rank == 0:
                print(
                    f"{'mixer_wr + routed_moe':28s} {m:2d} | {t_wser:9.1f}u {t_wovl:9.1f}u "
                    f"{t_wser - t_wovl:+8.1f}u | {wr_diffs:10d}"
                )

        dist.barrier(group=tp_group.cpu_group)
        if rank == 0:
            print("\nALL 8-RANK ROCENANTE SPLIT-PHASE OVERLAP TESTS PASSED!")
        destroy_model_parallel()
        destroy_distributed_environment()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate-1gpu", action="store_true")
    args = parser.parse_args()

    test_default_flags_off()
    if args.simulate_1gpu or int(os.environ.get("WORLD_SIZE", "1")) <= 1:
        if not torch.cuda.is_available():
            print("No CUDA GPU available; skipping GPU simulation.")
            return
        test_simulate_1gpu(torch.device("cuda", torch.cuda.current_device()))
        print("\nALL 1-GPU ROCENANTE SPLIT-PHASE OVERLAP TESTS PASSED!")
    else:
        test_distributed_hw()


if __name__ == "__main__":
    main()
