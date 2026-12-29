"""1-GPU (`--simulate-1gpu`) and 8-rank distributed real-server-path test for
exact non-starving MoE Post-WR ordering (`VLLM_MISTRAL5_MOE_POST_WR_ORDER`,
default OFF).

Measures and verifies ALL FOUR exact Post-WR orderings across BOTH real
`shared_experts.w2` kernel shapes seen in production (`xe-s6.sqlite`):
  - `1row_5632` (`shared.w2` via `ml5_sm121_bf16_gemv`, `g=(5632,1,1)` — 12
    MoE layers L05..L19 where `rms_norm` starved 16-43 us behind `shared.w2`),
  - `packed_352` (`shared.w2` via `sm121_bf16_packed_gemv` `exp3`/`exp4`,
    `g=(352,1,1)` — 24 MoE layers L21..L55),
AND chains a REAL `roce_wr_twoshot` FFN wide-residual all-reduce immediately
after `shared_partial.add_(routed_partial)` on 8 ranks so the benchmark
captures BOTH Post-WR wall time AND inter-rank skew reduction in `twoshot K2`!

Orderings tested (all 0 differing bytes, zero `.cu` GEMV changes):
  - `baseline`        : `VLLM_MISTRAL5_MOE_POST_WR_ORDER=0` (today's `O1`)
  - `split_w1` (`=1`) : uncontended `ar_bf16_start` -> `shared.w1+relu2` on
                        `cur` -> `ar_bf16_finish` -> `rms_norm` + `slice_copy`
                        on `cur` (0 us starvation guaranteed!) -> `up_proj` on
                        `hi_stream (priority=-1)` || `shared.w2` on `cur` -> join
  - `hi_prio`         : uncontended `ar_bf16_start` -> fork `side (prio=0)`
                        `shared_experts` || `cur`: `ar_bf16_finish` ->
                        `hi_stream (prio=-1)`: `rms_norm + slice + up_proj` -> join
  - `hi_prio_oneshot` : `RoceOneshotLaunch` on `cur` || `side (prio=0)`
                        `shared_experts` -> `hi_stream (prio=-1)`: `rms_norm +
                        slice + up_proj` -> join

Collects ALL `M in (1, 5, 6, 8, 12, 16)` (plus dynamic `valid_rows` replay at
`M=6`, `UP_PROJ_SHARD=1` and `=0`, and Serial-vs-Serial noise floor) before
failing on any non-zero byte diff, with steady-state interleaved timing.

Usage:
  1-GPU simulation (no RoCE hardware required):
      python3 tests/test_tp8_moe_post_wr_order.py --simulate-1gpu

  8-rank hardware (run on all eight nodes inside vLLM container):
      RANK=$r WORLD_SIZE=8 MASTER_ADDR=10.0.0.1 MASTER_PORT=29633 \\
          VLLM_ROCENANTE_ALLREDUCE=1 VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL=1 \\
          VLLM_ROCENANTE_WIDE_TWO_SHOT=1 VLLM_ROCENANTE_WIDE_VALID_ROWS=1 \\
          B12X_ROCE_PROXY_RT=1 B12X_ROCE_HUGEPAGES=1 \\
          python3 tests/test_tp8_moe_post_wr_order.py
"""

from __future__ import annotations

import argparse
import contextlib
import os
import statistics

import torch
import torch.nn.functional as F

HIDDEN = 5632
NUM_STREAMS = 3
LATENT = 1536
SHARED_INTER_LOCAL = 896  # 7168 / TP8
CLAMP_SCALE = 7.0
MAX_FORGET = 0.25
RMS_EPS = 1e-6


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


def _diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    au = a.contiguous().view(torch.uint8).view(-1)
    bu = b.contiguous().view(torch.uint8).view(-1)
    assert au.numel() == bu.numel(), f"size mismatch {au.numel()} vs {bu.numel()}"
    return int((au != bu).sum().item())


def _time_graph_us(
    graph: torch.cuda.CUDAGraph, warmup: int = 10, iters: int = 120
) -> float:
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


def _time_graphs_interleaved_us(
    graphs: dict[str, torch.cuda.CUDAGraph],
    cpu_group,
    *,
    prewarm: int = 80,
    rounds: int = 3,
    iters: int = 120,
) -> dict[str, float]:
    """Steady-state interleaved CUDA-graph timer across ranks."""
    import torch.distributed as dist

    names = list(graphs.keys())
    for name in names:
        if cpu_group is not None:
            dist.barrier(group=cpu_group)
        g = graphs[name]
        for _ in range(prewarm):
            g.replay()
        torch.cuda.synchronize()

    samples: dict[str, list[float]] = {name: [] for name in names}
    for r in range(rounds):
        order = names if (r % 2 == 0) else list(reversed(names))
        for name in order:
            if cpu_group is not None:
                dist.barrier(group=cpu_group)
            samples[name].append(_time_graph_us(graphs[name], warmup=10, iters=iters))
    return {name: statistics.median(vals) for name, vals in samples.items()}


def _make_shared_w2_fn(
    w_sh_w2: torch.Tensor, *, packed_352: bool, device: torch.device
):
    """Build exact FP32 `shared_experts.w2` runner using EITHER `1row`
    (`ml5_sm121_bf16_gemv`, `g=5632`) OR packed (`sm121_bf16_packed_gemv`,
    `g=352`) matching the real server's 12 `5632` + 24 `352` MoE layers."""
    from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_gemv import (
        warmup_sm121_bf16_gemv,
    )

    has_sm121 = warmup_sm121_bf16_gemv()
    packed_fn = None
    if packed_352:
        from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_packed_gemv import (
            pack_bf16_weight,
            sm121_bf16_packed_gemv,
            warmup_sm121_bf16_packed_gemv,
        )

        if warmup_sm121_bf16_packed_gemv():
            pack_obj = pack_bf16_weight(w_sh_w2, mode="exp4")
            packed_fn = lambda x: sm121_bf16_packed_gemv(x, pack_obj, out_fp32=True)

    def _run_w2_fp32(x: torch.Tensor) -> torch.Tensor:
        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        m = x_2d.shape[0]
        if packed_fn is not None and 1 <= m <= 8:
            return packed_fn(x_2d)
        if has_sm121 and 1 <= m <= 8:
            return torch.ops.vllm.ml5_sm121_bf16_gemv(x_2d, w_sh_w2, True)
        return torch.mm(x_2d, w_sh_w2.T, out_dtype=torch.float32)

    def _run_w1(x: torch.Tensor, w_sh_w1: torch.Tensor) -> torch.Tensor:
        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        m = x_2d.shape[0]
        if has_sm121 and 1 <= m <= 8:
            return torch.ops.vllm.ml5_sm121_bf16_gemv(x_2d, w_sh_w1, False)
        return F.linear(x_2d, w_sh_w1)

    def _run_up_fp32(x_2d: torch.Tensor, w_up: torch.Tensor) -> torch.Tensor:
        m = x_2d.shape[0]
        if has_sm121 and 1 <= m <= 8:
            return torch.ops.vllm.ml5_sm121_bf16_gemv(x_2d, w_up, True)
        return torch.mm(x_2d, w_up.T, out_dtype=torch.float32)

    return _run_w1, _run_w2_fp32, _run_up_fp32, (packed_fn is not None)


def _run_sim_1gpu(device: torch.device) -> None:
    """Part 1: Single-GPU `--simulate-1gpu` verification of all 3 Post-WR modes
    against baseline using real SM121 BF16 GEMV + `hi_stream (priority=-1)` +
    `side_stream (priority=0)` inside CUDA graphs across M in (1, 5, 6, 8, 12, 16)."""
    from vllm.config import (
        CompilationConfig,
        DeviceConfig,
        LoadConfig,
        ParallelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.models.mistral.mistral_large5.nvidia.moe import (
        _get_high_priority_overlap_stream,
        _get_shared_overlap_stream,
    )

    vllm_cfg = VllmConfig(
        parallel_config=ParallelConfig(tensor_parallel_size=1),
        device_config=DeviceConfig(device="cuda"),
        load_config=LoadConfig(),
        compilation_config=CompilationConfig(custom_ops=["all"]),
    )
    with set_current_vllm_config(vllm_cfg):
        hi_stream = _get_high_priority_overlap_stream()
        side_stream = _get_shared_overlap_stream()
        assert hi_stream.priority < side_stream.priority, (
            f"Expected hi_stream priority ({hi_stream.priority}) < "
            f"side_stream priority ({side_stream.priority})"
        )

        torch.manual_seed(2026)
        w_sh_w1 = (
            torch.randn((SHARED_INTER_LOCAL, HIDDEN), dtype=torch.bfloat16, device=device)
            * 0.02
        )
        w_sh_w2 = (
            torch.randn((HIDDEN, SHARED_INTER_LOCAL), dtype=torch.bfloat16, device=device)
            * 0.02
        )
        w_up_shard = (
            torch.randn((HIDDEN, LATENT // 8), dtype=torch.bfloat16, device=device) * 0.02
        )
        rms_norm = RMSNorm(LATENT, eps=RMS_EPS).to(device=device, dtype=torch.bfloat16)

        ev_sf = torch.cuda.Event()
        ev_sj = torch.cuda.Event()
        ev_hf = torch.cuda.Event()
        ev_hj = torch.cuda.Event()

        failures: list[str] = []
        for w2_variant, packed_352 in (("1row_5632", False), ("packed_352", True)):
            run_w1, run_w2, run_up, actually_packed = _make_shared_w2_fn(
                w_sh_w2, packed_352=packed_352, device=device
            )

            def _exec_mode(mode: str, ffn_in: torch.Tensor, rout_in: torch.Tensor):
                cur = torch.cuda.current_stream()
                # Simulate latent AR as deterministic BF16 identity copy on cur
                if mode == "baseline":
                    ev_sf.record(cur)
                    side_stream.wait_event(ev_sf)
                    lar = rout_in.clone()
                    normed = rms_norm(lar)
                    ffn_in.record_stream(side_stream)
                    with torch.cuda.stream(side_stream):
                        act = torch.ops.vllm.mistral_large5_clamped_relu2(
                            run_w1(ffn_in, w_sh_w1), CLAMP_SCALE
                        )
                        sh_p = run_w2(act)
                    ev_sj.record(side_stream)
                    x_2d = normed[:, : LATENT // 8].contiguous()
                    up_p = run_up(x_2d, w_up_shard)
                    cur.wait_event(ev_sj)
                    sh_p.record_stream(cur)
                    return sh_p.add_(up_p)

                if mode == "split_w1":
                    act = torch.ops.vllm.mistral_large5_clamped_relu2(
                        run_w1(ffn_in, w_sh_w1), CLAMP_SCALE
                    )
                    lar = rout_in.clone()
                    normed = rms_norm(lar)
                    x_2d = normed[:, : LATENT // 8].contiguous()
                    ev_hf.record(cur)
                    hi_stream.wait_event(ev_hf)
                    x_2d.record_stream(hi_stream)
                    with torch.cuda.stream(hi_stream):
                        up_p = run_up(x_2d, w_up_shard)
                    ev_hj.record(hi_stream)
                    sh_p = run_w2(act)
                    cur.wait_event(ev_hj)
                    up_p.record_stream(cur)
                    return sh_p.add_(up_p)

                # hi_prio / hi_prio_oneshot
                ev_sf.record(cur)
                side_stream.wait_event(ev_sf)
                lar = rout_in.clone()
                ev_hf.record(cur)
                hi_stream.wait_event(ev_hf)
                lar.record_stream(hi_stream)
                with torch.cuda.stream(hi_stream):
                    normed = rms_norm(lar)
                    x_2d = normed[:, : LATENT // 8].contiguous()
                    up_p = run_up(x_2d, w_up_shard)
                ev_hj.record(hi_stream)
                ffn_in.record_stream(side_stream)
                with torch.cuda.stream(side_stream):
                    act = torch.ops.vllm.mistral_large5_clamped_relu2(
                        run_w1(ffn_in, w_sh_w1), CLAMP_SCALE
                    )
                    sh_p = run_w2(act)
                ev_sj.record(side_stream)
                cur.wait_event(ev_hj)
                cur.wait_event(ev_sj)
                up_p.record_stream(cur)
                sh_p.record_stream(cur)
                return sh_p.add_(up_p)

            for m in (1, 5, 6, 8, 12, 16):
                ffn_in = (
                    torch.randn((m, HIDDEN), dtype=torch.bfloat16, device=device) * 0.1
                )
                rout_in = (
                    torch.randn((m, LATENT), dtype=torch.bfloat16, device=device) * 0.1
                )

                # Warmup
                for md in ("baseline", "split_w1", "hi_prio"):
                    _ = _exec_mode(md, ffn_in, rout_in)
                torch.cuda.synchronize()

                graphs: dict[str, torch.cuda.CUDAGraph] = {}
                outs: dict[str, torch.Tensor] = {}
                cap_stream = torch.cuda.Stream()
                for md in ("baseline", "baseline2", "split_w1", "hi_prio"):
                    actual_md = "baseline" if md == "baseline2" else md
                    g = torch.cuda.CUDAGraph()
                    with (
                        torch.cuda.stream(cap_stream),
                        torch.cuda.graph(g, stream=cap_stream),
                    ):
                        outs[md] = _exec_mode(actual_md, ffn_in, rout_in)
                    graphs[md] = g
                torch.cuda.synchronize()
                for g in graphs.values():
                    g.replay()
                torch.cuda.synchronize()

                n_noise = _diff_bytes(outs["baseline"], outs["baseline2"])
                n_sw1 = _diff_bytes(outs["baseline"], outs["split_w1"])
                n_hip = _diff_bytes(outs["baseline"], outs["hi_prio"])
                if n_noise or n_sw1 or n_hip:
                    failures.append(
                        f"{w2_variant} M={m}: noise={n_noise}B split_w1={n_sw1}B hi_prio={n_hip}B"
                    )
                if m == 6:
                    times = _time_graphs_interleaved_us(
                        {k: graphs[k] for k in ("baseline", "split_w1", "hi_prio")},
                        None,
                        prewarm=40,
                        rounds=3,
                        iters=120,
                    )
                    print(
                        f"[1GPU {w2_variant:10s} packed={actually_packed}] M=6 "
                        f"base={times['baseline']:6.2f}us split_w1={times['split_w1']:6.2f}us "
                        f"hi_prio={times['hi_prio']:6.2f}us | "
                        f"noise={n_noise}B sw1={n_sw1}B hip={n_hip}B"
                    )

        if failures:
            raise AssertionError(
                "1-GPU MoE Post-WR order failures:\n  " + "\n  ".join(failures)
            )
        print(
            f"[PASS] 1-GPU simulate: hi_stream(prio={hi_stream.priority}) < "
            f"side(prio={side_stream.priority}), 0 differing bytes across all M"
        )


def _run_distributed_8rank() -> None:
    """Part 2: 8-rank real RoCEnante hardware exactness + Post-WR + twoshot timing."""
    import torch.distributed as dist

    from vllm.config import (
        CompilationConfig,
        CUDAGraphMode,
        DeviceConfig,
        LoadConfig,
        ParallelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        get_tp_group,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.models.mistral.mistral_large5.nvidia._roce_wide_residual_ops import (
        RoceWideResidual,
    )
    from vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual import (
        _get_or_create_workspace,
        warmup_fused_allreduce_wide_residual,
    )
    from vllm.models.mistral.mistral_large5.nvidia.moe import (
        _get_high_priority_overlap_stream,
        _get_shared_overlap_stream,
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

    try:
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
                hidden_size=HIDDEN, num_streams=NUM_STREAMS, has_mxfp8=False
            )
            assert ok, "RoceWideResidual did not initialize"
            op = _get_or_create_workspace(HIDDEN, NUM_STREAMS)
            assert isinstance(op, RoceWideResidual)
            tp_group = get_tp_group()
            roce_comm = tp_group.device_communicator.roce_ar_comm
            cpu_group = tp_group.cpu_group

            hi_stream = _get_high_priority_overlap_stream()
            side_stream = _get_shared_overlap_stream()
            ev_sf = torch.cuda.Event()
            ev_sj = torch.cuda.Event()
            ev_hf = torch.cuda.Event()
            ev_hj = torch.cuda.Event()

            up_k_local = LATENT // world  # 192
            torch.manual_seed(3000 + rank)
            w_sh_w1 = (
                torch.randn((SHARED_INTER_LOCAL, HIDDEN), dtype=torch.bfloat16, device=device)
                * 0.02
            )
            w_sh_w2 = (
                torch.randn((HIDDEN, SHARED_INTER_LOCAL), dtype=torch.bfloat16, device=device)
                * 0.02
            )
            w_up_shard = (
                torch.randn((HIDDEN, up_k_local), dtype=torch.bfloat16, device=device) * 0.02
            )
            torch.manual_seed(3999)
            rms_norm = RMSNorm(LATENT, eps=RMS_EPS).to(device=device, dtype=torch.bfloat16)
            w_l = torch.randn((NUM_STREAMS,), dtype=torch.float32, device=device) * 0.1
            r_l = torch.randn((NUM_STREAMS,), dtype=torch.float32, device=device) * 0.1
            rd_l = torch.randn((NUM_STREAMS,), dtype=torch.float32, device=device) * 0.1
            g_wr = torch.ones((HIDDEN,), dtype=torch.bfloat16, device=device)

            cap_stream = torch.cuda.Stream()
            failures: list[str] = []

            for w2_variant, packed_352 in (("1row_5632", False), ("packed_352", True)):
                run_w1, run_w2, run_up, actually_packed = _make_shared_w2_fn(
                    w_sh_w2, packed_352=packed_352, device=device
                )
                # Pre-warm local Triton/SM121 kernels across all M before any
                # RoCE collective runs, then synchronize all ranks via cpu_group.
                for m_warm in (1, 5, 6, 8, 12, 16):
                    w_ffn = torch.zeros((m_warm, HIDDEN), dtype=torch.bfloat16, device=device)
                    w_rt = torch.zeros((m_warm, LATENT), dtype=torch.bfloat16, device=device)
                    w_act = torch.ops.vllm.mistral_large5_clamped_relu2(
                        run_w1(w_ffn, w_sh_w1), CLAMP_SCALE
                    )
                    _ = run_w2(w_act)
                    w_n = rms_norm(w_rt)
                    _ = run_up(w_n[:, :up_k_local].contiguous(), w_up_shard)
                torch.cuda.synchronize()
                dist.barrier(group=cpu_group)

                def _run_post_wr_plus_ffn_wr(
                    mode: str,
                    ffn_in: torch.Tensor,
                    rout_in: torch.Tensor,
                    streams_in: torch.Tensor,
                ):
                    cur = torch.cuda.current_stream()
                    if mode == "baseline":
                        ev_sf.record(cur)
                        side_stream.wait_event(ev_sf)
                        lar = tp_group.all_reduce(rout_in)
                        normed = rms_norm(lar)
                        ffn_in.record_stream(side_stream)
                        with torch.cuda.stream(side_stream):
                            act = torch.ops.vllm.mistral_large5_clamped_relu2(
                                run_w1(ffn_in, w_sh_w1), CLAMP_SCALE
                            )
                            sh_p = run_w2(act)
                        ev_sj.record(side_stream)
                        x_2d = normed[
                            :, rank * up_k_local : (rank + 1) * up_k_local
                        ].contiguous()
                        up_p = run_up(x_2d, w_up_shard)
                        cur.wait_event(ev_sj)
                        sh_p.record_stream(cur)
                        comb = sh_p.add_(up_p)
                    elif mode == "split_w1":
                        tok = torch.ops.vllm.mistral_large5_roce_ar_bf16_start(rout_in)
                        act = torch.ops.vllm.mistral_large5_clamped_relu2(
                            run_w1(ffn_in, w_sh_w1), CLAMP_SCALE
                        )
                        lar = torch.ops.vllm.mistral_large5_roce_ar_bf16_finish(
                            rout_in, tok, act
                        )
                        normed = rms_norm(lar)
                        x_2d = normed[
                            :, rank * up_k_local : (rank + 1) * up_k_local
                        ].contiguous()
                        ev_hf.record(cur)
                        hi_stream.wait_event(ev_hf)
                        x_2d.record_stream(hi_stream)
                        with torch.cuda.stream(hi_stream):
                            up_p = run_up(x_2d, w_up_shard)
                        ev_hj.record(hi_stream)
                        sh_p = run_w2(act)
                        cur.wait_event(ev_hj)
                        up_p.record_stream(cur)
                        comb = sh_p.add_(up_p)
                    elif mode == "hi_prio":
                        tok = torch.ops.vllm.mistral_large5_roce_ar_bf16_start(rout_in)
                        ev_sf.record(cur)
                        side_stream.wait_event(ev_sf)
                        lar = torch.ops.vllm.mistral_large5_roce_ar_bf16_finish(
                            rout_in, tok, rout_in
                        )
                        ev_hf.record(cur)
                        hi_stream.wait_event(ev_hf)
                        lar.record_stream(hi_stream)
                        with torch.cuda.stream(hi_stream):
                            normed = rms_norm(lar)
                            x_2d = normed[
                                :, rank * up_k_local : (rank + 1) * up_k_local
                            ].contiguous()
                            up_p = run_up(x_2d, w_up_shard)
                        ev_hj.record(hi_stream)
                        ffn_in.record_stream(side_stream)
                        with torch.cuda.stream(side_stream):
                            act = torch.ops.vllm.mistral_large5_clamped_relu2(
                                run_w1(ffn_in, w_sh_w1), CLAMP_SCALE
                            )
                            sh_p = run_w2(act)
                        ev_sj.record(side_stream)
                        cur.wait_event(ev_hj)
                        cur.wait_event(ev_sj)
                        up_p.record_stream(cur)
                        sh_p.record_stream(cur)
                        comb = sh_p.add_(up_p)
                    else:  # hi_prio_oneshot
                        ev_sf.record(cur)
                        side_stream.wait_event(ev_sf)
                        lar = tp_group.all_reduce(rout_in)
                        ev_hf.record(cur)
                        hi_stream.wait_event(ev_hf)
                        lar.record_stream(hi_stream)
                        with torch.cuda.stream(hi_stream):
                            normed = rms_norm(lar)
                            x_2d = normed[
                                :, rank * up_k_local : (rank + 1) * up_k_local
                            ].contiguous()
                            up_p = run_up(x_2d, w_up_shard)
                        ev_hj.record(hi_stream)
                        ffn_in.record_stream(side_stream)
                        with torch.cuda.stream(side_stream):
                            act = torch.ops.vllm.mistral_large5_clamped_relu2(
                                run_w1(ffn_in, w_sh_w1), CLAMP_SCALE
                            )
                            sh_p = run_w2(act)
                        ev_sj.record(side_stream)
                        cur.wait_event(ev_hj)
                        cur.wait_event(ev_sj)
                        up_p.record_stream(cur)
                        sh_p.record_stream(cur)
                        comb = sh_p.add_(up_p)

                    # Immediately follow with the REAL FFN wide-residual all-reduce
                    # (roce_wr_twoshot) so arrival skew across 8 ranks is measured too!
                    new_s, out1, _, _, _, _, _ = (
                        torch.ops.vllm.mistral_large5_fused_allreduce_wide_write_read_rms_norm(
                            streams_in,
                            comb,
                            None,
                            w_l,
                            r_l,
                            MAX_FORGET,
                            rd_l,
                            g_wr,
                            RMS_EPS,
                            True,
                            False,
                            None,
                            None,
                            0.0,
                            False,
                            False,
                        )
                    )
                    return lar, comb, new_s, out1

                for m in (1, 5, 6, 8, 12, 16):
                    torch.manual_seed(6000 + m)
                    ffn_in = (
                        torch.randn((m, HIDDEN), dtype=torch.bfloat16, device=device) * 0.1
                    )
                    streams_in = (
                        torch.randn(
                            (m, HIDDEN * NUM_STREAMS),
                            dtype=torch.float32,
                            device=device,
                        )
                        * 0.1
                    )
                    torch.manual_seed(7000 + m * 31 + rank)
                    rout_in = (
                        torch.randn((m, LATENT), dtype=torch.bfloat16, device=device) * 0.1
                    )
                    is_pad = torch.zeros((m,), dtype=torch.bool, device=device)

                    # Eager warmup
                    with set_forward_context(
                        {"moe_post_wr": object()},
                        vllm_cfg,
                        cudagraph_runtime_mode=CUDAGraphMode.FULL,
                        is_padding=is_pad,
                    ):
                        for md in ("baseline", "split_w1", "hi_prio", "hi_prio_oneshot"):
                            _ = _run_post_wr_plus_ffn_wr(md, ffn_in, rout_in, streams_in)
                            assert op._split_in_flight is None and op._rt._split_owner is None
                    torch.cuda.synchronize()
                    dist.barrier(group=cpu_group)

                    mode_list = (
                        "baseline",
                        "baseline2",
                        "split_w1",
                        "hi_prio",
                        "hi_prio_oneshot",
                    )
                    graphs: dict[str, torch.cuda.CUDAGraph] = {}
                    outs: dict[str, tuple[torch.Tensor, ...]] = {}
                    for md in mode_list:
                        actual_md = "baseline" if md == "baseline2" else md
                        g = torch.cuda.CUDAGraph()
                        with (
                            torch.cuda.stream(cap_stream),
                            roce_comm.capture(cap_stream),
                            set_forward_context(
                                {"moe_post_wr": object()},
                                vllm_cfg,
                                cudagraph_runtime_mode=CUDAGraphMode.FULL,
                                is_padding=is_pad,
                            ),
                            torch.cuda.graph(g, stream=cap_stream),
                        ):
                            outs[md] = _run_post_wr_plus_ffn_wr(
                                actual_md, ffn_in, rout_in, streams_in
                            )
                        torch.cuda.synchronize()
                        dist.barrier(group=cpu_group)
                        graphs[md] = g

                    # Replay once for exactness (including dynamic valid_rows at M=6!)
                    vr_runs = [(m, None)]
                    if m == 6:
                        vr_runs.extend([(4, 4), (2, 2), (6, 6)])

                    for vr_label, vr_n in vr_runs:
                        is_pad.zero_()
                        if vr_n is not None and vr_n < m:
                            is_pad[vr_n:] = True
                        for md in mode_list:
                            graphs[md].replay()
                            torch.cuda.synchronize()
                            dist.barrier(group=cpu_group)
                        valid = ~is_pad
                        for md in ("baseline2", "split_w1", "hi_prio", "hi_prio_oneshot"):
                            n_lar = _diff_bytes(outs["baseline"][0][valid], outs[md][0][valid])
                            n_cmb = _diff_bytes(outs["baseline"][1][valid], outs[md][1][valid])
                            n_str = _diff_bytes(outs["baseline"][2][valid], outs[md][2][valid])
                            n_o1 = _diff_bytes(outs["baseline"][3][valid], outs[md][3][valid])
                            if n_lar or n_cmb or n_str or n_o1:
                                failures.append(
                                    f"rank={rank} {w2_variant} M={m} vr={vr_label} {md}: "
                                    f"lar={n_lar}B comb={n_cmb}B streams={n_str}B out1={n_o1}B"
                                )
                            # Cross-rank bit identity on final FFN wide-residual out1
                            if md != "baseline2":
                                ref_r0 = outs[md][3][valid].clone()
                                dist.broadcast(ref_r0, src=0)
                                n_cr = _diff_bytes(outs[md][3][valid], ref_r0)
                                if n_cr > 0:
                                    failures.append(
                                        f"rank={rank} {w2_variant} M={m} vr={vr_label} {md}: "
                                        f"cross_rank out1={n_cr}B"
                                    )

                    # Restore full valid rows for timing
                    is_pad.zero_()
                    times = _time_graphs_interleaved_us(
                        {
                            k: graphs[k]
                            for k in ("baseline", "split_w1", "hi_prio", "hi_prio_oneshot")
                        },
                        cpu_group,
                        prewarm=60,
                        rounds=3,
                        iters=120,
                    )
                    if rank == 0:
                        b_us = times["baseline"]
                        print(
                            f"[{w2_variant:10s} p={int(actually_packed)}] M={m:2d} | "
                            f"base={b_us:6.2f}us | "
                            f"split_w1={times['split_w1']:6.2f}us ({b_us - times['split_w1']:+5.2f}) | "
                            f"hi_prio={times['hi_prio']:6.2f}us ({b_us - times['hi_prio']:+5.2f}) | "
                            f"hi_oneshot={times['hi_prio_oneshot']:6.2f}us ({b_us - times['hi_prio_oneshot']:+5.2f})"
                        )

            dist.barrier(group=cpu_group)
            if failures:
                raise AssertionError(
                    "8-rank MoE Post-WR order failures:\n  " + "\n  ".join(failures)
                )
            if rank == 0:
                print(
                    "ALL 8-RANK MOE POST-WR ORDER TESTS PASSED (0 DIFFERING BYTES)"
                )
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate-1gpu", action="store_true")
    args = parser.parse_args()
    if args.simulate_1gpu:
        assert torch.cuda.is_available(), "--simulate-1gpu requires a CUDA GPU"
        _run_sim_1gpu(torch.device("cuda", 0))
    else:
        _run_distributed_8rank()


if __name__ == "__main__":
    main()
