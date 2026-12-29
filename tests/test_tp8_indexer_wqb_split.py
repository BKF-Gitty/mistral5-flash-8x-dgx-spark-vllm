#!/usr/bin/env python3
"""In-image 8-Spark (or TP4) bit-exactness and latency test for
`VLLM_MISTRAL5_INDEXER_WQB_ROW_SPLIT=1` (row-splitting DSA indexer `wq_b`
1024x5632 across TP ranks via `ColumnParallelLinear(gather_output=True)`).

Verifies for both BF16 (`XE`) and online MXFP8 (`X8`):
  - Weight loading and online MXFP8 packing produce exact row slices.
  - Decode `M=1..8` (eager + FULL CUDA graph): **0 differing bits (`torch.equal`)**
    between `VLLM_MISTRAL5_INDEXER_WQB_ROW_SPLIT=1` and `=0`, and identical
    outputs across all TP ranks.
  - Prefill / larger widths (`M=16, 32, 64`): reports differing bits and max abs
    diff vs replicated.
  - CUDA-graph latency (µs/call) of replicated `wq_b` vs row-split `wq_b`
    (GEMV + RoCEnante all-gather) for `M=1, 4, 5, 6, 8`.
"""
from __future__ import annotations

import argparse
import contextlib
import faulthandler
import fcntl
import gc
import os
import socket
import statistics
import struct
import subprocess
from dataclasses import MISSING, fields
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from vllm.config import (
    CompilationConfig,
    DeviceConfig,
    LoadConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import get_tp_group
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import ColumnParallelLinear, ReplicatedLinear
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.models.mistral.mistral_large5.nvidia.indexer import (
    build_indexer_wqb_linear,
)
from vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts import (
    MistralBf16Mxfp4Mxfp8RoutedExpertsConfig,
)

HIDDEN = 5632
INDEX_N_HEADS = 8
INDEX_HEAD_DIM = 128
WQB_OUT = INDEX_N_HEADS * INDEX_HEAD_DIM  # 1024

_POPCOUNT_LUT = torch.tensor(
    [bin(i).count("1") for i in range(256)], dtype=torch.int64
)


def _diff_bits(a: torch.Tensor, b: torch.Tensor) -> tuple[int, int, int]:
    assert a.shape == b.shape and a.dtype == b.dtype
    ab = a.detach().contiguous().view(torch.uint8).cpu()
    bb = b.detach().contiguous().view(torch.uint8).cpu()
    xb = torch.bitwise_xor(ab, bb)
    diff_bits = int(_POPCOUNT_LUT[xb.to(torch.int64)].sum().item())
    total_bits = int(ab.numel()) * 8
    diff_elems = int(xb.view(-1, a.element_size()).any(dim=-1).sum().item())
    return diff_bits, total_bits, diff_elems


@contextlib.contextmanager
def _env_override(updates: dict[str, str | None]):
    saved = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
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


class _OnlineMxfp8LinearOnlyConfig(MistralBf16Mxfp4Mxfp8RoutedExpertsConfig):
    def get_quant_method(self, layer: nn.Module, prefix: str):
        if isinstance(layer, RoutedExperts):
            return None
        return super().get_quant_method(layer, prefix)


def _detect_fabric_ip(iface: str) -> str | None:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            res = fcntl.ioctl(
                s.fileno(),
                0x8915,
                struct.pack("256s", iface.encode("utf-8")[:15]),
            )
            return socket.inet_ntoa(res[20:24])
        finally:
            s.close()
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["ip", "-4", "-o", "addr", "show", iface],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return None
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 4:
            return parts[3].split("/")[0]
    return None


def _resolve_dist_env(args: argparse.Namespace) -> tuple[int, int, int, str, int]:
    world_size = int(os.environ.get("WORLD_SIZE", str(args.world_size)))
    master_port = int(os.environ.get("MASTER_PORT", str(args.master_port)))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    fab_ip = _detect_fabric_ip(args.fabric_if)

    if "RANK" in os.environ:
        rank = int(os.environ["RANK"])
    elif world_size == 1:
        rank = 0
    else:
        assert fab_ip is not None, f"Could not read IPv4 on {args.fabric_if}"
        rank = int(fab_ip.rsplit(".", 1)[-1]) - args.base_octet
        assert 0 <= rank < world_size

    if "MASTER_ADDR" in os.environ:
        master_addr = os.environ["MASTER_ADDR"]
    elif args.master_addr:
        master_addr = args.master_addr
    elif world_size == 1:
        master_addr = "127.0.0.1"
    elif fab_ip is not None:
        master_addr = f"{fab_ip.rsplit('.', 1)[0]}.{args.base_octet}"
    else:
        master_addr = "10.0.0.1"

    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(local_rank)
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)
    if fab_ip is not None and world_size > 1:
        os.environ.setdefault("VLLM_HOST_IP", fab_ip)
    return rank, world_size, local_rank, master_addr, master_port


def _make_vllm_config(tp_size: int, quant_config: Any) -> VllmConfig:
    vllm_config = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=tp_size,
            nnodes=tp_size,
            node_rank=int(os.environ.get("RANK", "0")),
            master_addr=os.environ.get("MASTER_ADDR", "127.0.0.1"),
            master_port=int(os.environ.get("MASTER_PORT", "29591")),
            distributed_executor_backend="mp",
        ),
        device_config=DeviceConfig("cuda"),
        load_config=LoadConfig(),
        compilation_config=CompilationConfig(custom_ops=["all"]),
    )
    hf_cfg = SimpleNamespace(
        model_type="mistral_large_5",
        hidden_size=HIDDEN,
        index_n_heads=INDEX_N_HEADS,
        index_head_dim=INDEX_HEAD_DIM,
        index_topk=2048,
    )
    vllm_config.model_config = SimpleNamespace(
        dtype=torch.bfloat16,
        head_dtype=torch.float32,
        is_moe=False,
        is_multimodal_model=False,
        multimodal_config=None,
        quantization=None,
        quantization_config=None,
        hf_config=hf_cfg,
        hf_text_config=hf_cfg,
        sleep_mode_offload_cudagraph=False,
        enable_sleep_mode=False,
        sleep_mode_backend=None,
        architectures=[],
        max_model_len=4096,
    )
    vllm_config.quant_config = quant_config
    vllm_config.cache_config = SimpleNamespace(block_size=64)
    vllm_config.scheduler_config = SimpleNamespace(
        max_num_batched_tokens=2048, max_num_seqs=8
    )
    return vllm_config


def _build_wqb(
    vllm_cfg: VllmConfig, w_full: torch.Tensor, device: torch.device, prefix: str
) -> ReplicatedLinear | ColumnParallelLinear:
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with set_current_vllm_config(vllm_cfg), torch.device(device):
            mod, _ = build_indexer_wqb_linear(
                hidden_size=HIDDEN,
                n_heads=INDEX_N_HEADS,
                head_dim=INDEX_HEAD_DIM,
                vllm_config=vllm_cfg,
                prefix=prefix,
            )
    finally:
        torch.set_default_dtype(prev_dtype)
    mod.weight.weight_loader(mod.weight, w_full)
    qm = getattr(mod, "quant_method", None)
    if isinstance(qm, QuantizeMethodBase):
        qm.process_weights_after_loading(mod)
    return mod


def _bench_graph(
    fn, device: torch.device, iters: int = 200, warmup: int = 20
) -> tuple[torch.Tensor, float]:
    tp_group = get_tp_group()
    dev_comm = getattr(tp_group, "device_communicator", None)
    roce_comm = getattr(dev_comm, "roce_ar_comm", None) if dev_comm is not None else None
    use_roce = roce_comm is not None and not roce_comm.disabled
    cpu_group = (
        tp_group.cpu_group if dist.is_initialized() and tp_group.world_size > 1 else None
    )

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        for _ in range(5):
            fn()
    torch.cuda.synchronize(device)
    if cpu_group is not None:
        dist.barrier(group=cpu_group)

    cg = torch.cuda.CUDAGraph()
    cap_ctx = roce_comm.capture(stream) if use_roce else contextlib.nullcontext()
    with torch.cuda.stream(stream), cap_ctx:
        with torch.cuda.graph(cg, stream=stream):
            out = fn()
    torch.cuda.synchronize(device)
    if cpu_group is not None:
        dist.barrier(group=cpu_group)

    with torch.cuda.stream(stream):
        for _ in range(warmup):
            cg.replay()
    torch.cuda.synchronize(device)
    if cpu_group is not None:
        dist.barrier(group=cpu_group)

    ev_start = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev_end = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    with torch.cuda.stream(stream):
        for i in range(iters):
            ev_start[i].record(stream)
            cg.replay()
            ev_end[i].record(stream)
    torch.cuda.synchronize(device)
    if use_roce:
        roce_comm.check_health()
    if cpu_group is not None:
        dist.barrier(group=cpu_group)
    times_us = [ev_start[i].elapsed_time(ev_end[i]) * 1000.0 for i in range(iters)]
    del cg
    return out, statistics.median(times_us)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--master-addr", type=str, default="")
    parser.add_argument("--master-port", type=int, default=29591)
    parser.add_argument("--fabric-if", type=str, default="enp1s0f1np1")
    parser.add_argument("--base-octet", type=int, default=1)
    parser.add_argument("--iters", type=int, default=200)
    args = parser.parse_args()

    rank, world_size, local_rank, master_addr, master_port = _resolve_dist_env(args)
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    if world_size > 1:
        has_rdma = os.path.isdir("/sys/class/infiniband") and bool(
            os.listdir("/sys/class/infiniband")
        )
        if has_rdma:
            os.environ.setdefault("VLLM_ROCENANTE_ALLREDUCE", "1")
            if not os.getenv("B12X_ROCE_CACHE_DIR") and os.path.isdir("/cache") and os.access("/cache", os.W_OK):
                os.environ["B12X_ROCE_CACHE_DIR"] = "/cache/b12x/roce"
            os.environ.setdefault("B12X_ROCE_SPIN_LIMIT", "200000000")

    vllm_cfg = _make_vllm_config(world_size, None)
    with set_current_vllm_config(vllm_cfg):
        faulthandler.enable()
        faulthandler.dump_traceback_later(120, repeat=True)
        init_distributed_environment(
            world_size=world_size,
            rank=rank,
            distributed_init_method=f"tcp://{master_addr}:{master_port}",
            local_rank=local_rank,
        )
        initialize_model_parallel(
            tensor_model_parallel_size=world_size,
            pipeline_model_parallel_size=1,
        )
        faulthandler.cancel_dump_traceback_later()

    tp_group = get_tp_group()
    cpu_group = tp_group.cpu_group if world_size > 1 else None

    try:
        g_w = torch.Generator(device="cpu").manual_seed(4242)
        w_full = (
            torch.randn(WQB_OUT, HIDDEN, generator=g_w, dtype=torch.bfloat16)
            * (HIDDEN**-0.5)
        )

        for precision in ("bf16", "mxfp8"):
            is_mxfp8 = precision == "mxfp8"
            quant_cfg = _OnlineMxfp8LinearOnlyConfig() if is_mxfp8 else None
            cfg = _make_vllm_config(world_size, quant_cfg)
            base_env = {
                "VLLM_MISTRAL5_ONLINE_MXFP8": "1" if is_mxfp8 else "0",
                "VLLM_MISTRAL5_SM121_MXFP8_DECODE": "1" if is_mxfp8 else "0",
                "VLLM_MISTRAL5_SM121_BF16_DECODE": "1",
                # Default BF16 mode=0 keeps WK=11 on both N=1024 and N=128 -> 0 bit diffs!
                "VLLM_MISTRAL5_SM121_BF16_TP8_TUNE": "0",
            }
            with _env_override({**base_env, "VLLM_MISTRAL5_INDEXER_WQB_ROW_SPLIT": "0"}):
                wqb_off = _build_wqb(cfg, w_full, device, f"idx_{precision}_off")
            with _env_override({**base_env, "VLLM_MISTRAL5_INDEXER_WQB_ROW_SPLIT": "1"}):
                wqb_on = _build_wqb(cfg, w_full, device, f"idx_{precision}_on")

            assert isinstance(wqb_off, ReplicatedLinear)
            if world_size > 1:
                assert isinstance(wqb_on, ColumnParallelLinear)
                assert wqb_on.gather_output is True
                assert wqb_on.output_size_per_partition == WQB_OUT // world_size

            if rank == 0:
                print(
                    f"\n=== INDEXER wq_b ROW SPLIT [{precision.upper()} TP{world_size}] ===",
                    flush=True,
                )

            for m in (1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64):
                g_x = torch.Generator(device="cpu").manual_seed(9100 + m)
                x = (
                    torch.randn(m, HIDDEN, generator=g_x, dtype=torch.bfloat16) * 0.5
                ).to(device)
                with torch.no_grad():
                    y_off = wqb_off(x)[0]
                    y_on = wqb_on(x)[0]
                db, tb, de = _diff_bits(y_on, y_off)
                max_err = (y_on.float() - y_off.float()).abs().max().item()

                timing_str = ""
                if m in (1, 4, 5, 6, 8):
                    x_buf = x.clone()
                    with torch.no_grad():
                        cg_off, t_off = _bench_graph(
                            lambda: wqb_off(x_buf)[0], device, iters=args.iters
                        )
                        cg_on, t_on = _bench_graph(
                            lambda: wqb_on(x_buf)[0], device, iters=args.iters
                        )
                    db_cg, _, _ = _diff_bits(cg_on, cg_off)
                    assert db_cg == 0, (
                        f"[{precision} M={m}] CG wq_b diff_bits={db_cg}"
                    )
                    timing_str = (
                        f" | cg_diff_bits={db_cg} "
                        f"off={t_off:5.1f}us on={t_on:5.1f}us delta={t_on - t_off:+6.1f}us"
                    )

                if rank == 0:
                    print(
                        f"  M={m:>2}: eager_diff_bits={db}/{tb} (elems={de}) "
                        f"max_err={max_err:.2e}{timing_str}",
                        flush=True,
                    )
                if m <= 8:
                    assert db == 0, (
                        f"[{precision} TP{world_size} M={m}] expected 0 bit diffs, got {db}!"
                    )

            del wqb_off, wqb_on
            gc.collect()
            torch.cuda.empty_cache()

        if cpu_group is not None:
            dist.barrier(group=cpu_group)
        if rank == 0:
            print(f"\nALL TP{world_size} INDEXER wq_b ROW SPLIT TESTS PASSED!", flush=True)
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


if __name__ == "__main__":
    main()
