"""1-GPU (`--simulate-1gpu`) and 8-rank distributed real-server-path test for the
unified A2 Early-W1 decode schedule (`VLLM_MISTRAL5_DECODE_A2_EARLY_W1=1`).

Exercises the REAL server code path across all 36 MoE layers:
  - GDP+MoE (24 layers):
      `torch.ops.vllm.mistral_large5_roce_ag_down_gate_start`
      -> `wqkv_gate`
      -> `torch.ops.vllm.mistral_large5_a2_gdp_early_w1`
         (`_A2EarlyW1Overlap.run_gdp_early_w1`: cur runs `ag_finish + topk +
         align + humming.run_w1_stage` with disjoint non-workspace-manager
         buffers || side runs `MistralGDPAttention.forward_after_wqkv_gate`)
      -> `wr_start`
      -> `torch.ops.vllm.mistral_large5_a2_moe_w2_only`
         (`_A2EarlyW1Overlap.run_moe_w2_only` -> `humming.run_w2_stage`)
      -> `wr_finish` -> latent AR.
  - DSA+MoE (12 layers, BOTH scored 3-AG AND short-indexer 2-AG modes):
      `ag_start` (3-slice or 2-slice)
      -> `qkv_proj`
      -> `MistralLarge5Indexer.prepare_k_and_weights` (`wk_weights_proj` + K write)
      -> `ag_finish` (releases `rt._split_owner = None`)
      -> `torch.ops.vllm.mistral_large5_a2_dsa_early_w1`
         (`_A2EarlyW1Overlap.run_dsa_early_w1`: cur runs
         `MistralSparseMQAAttention.forward_attn_without_oproj` ->
         `MistralLarge5Indexer.finish_with_precomputed_k` [with concurrent
         `current_workspace_manager().get_simultaneous()` scribble check!] +
         attention || side runs `select_experts + humming.run_w1_stage` with
         disjoint `torch.empty` scratch -> join BEFORE uncontended
         `MistralSparseMQAAttention.forward_oproj_only`)
      -> `wr_start`
      -> `torch.ops.vllm.mistral_large5_a2_moe_w2_only`
      -> `wr_finish` -> latent AR.

Collects ALL `M in (1, 5, 6, 8, 12, 18, 24)` and ALL modes (including
Serial-vs-Serial noise floor and forced Stream-K `m_blocks % 12 == 3` cases)
before raising on any non-zero byte diff, and uses steady-state interleaved
CUDA-graph timing (`_time_graphs_interleaved_us`) so timings are bias-free.

Usage:
  1-GPU simulation (no RoCE hardware required):
      python3 tests/test_tp8_decode_a2_early_w1.py --simulate-1gpu

  8-rank hardware (run on all eight nodes inside vLLM container):
      RANK=$r WORLD_SIZE=8 MASTER_ADDR=10.0.0.1 MASTER_PORT=29621 \\
          VLLM_ROCENANTE_WIDE_VALID_ROWS=1 VLLM_MISTRAL5_MOE_W2_ZERO_SKIP=1 \\
          python3 tests/test_tp8_decode_a2_early_w1.py
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
from functools import partial
import os
import statistics
import sys
from types import SimpleNamespace

import torch

HIDDEN = 5632
NUM_STREAMS = 3
LATENT = 1536
NUM_EXPERTS = 512
TOPK = 10
MOE_INTER = 112  # 896 / TP8
CLAMP_SCALE = 7.0
WQB_OUT = 1024
INDEX_HEADS = 8
INDEX_HEAD_DIM = 128
INDEX_TOPK = 2048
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


def _forced_streamk_gt3_mblocks(m: int) -> int | None:
    """Return a target `m_blocks` with `m_blocks % 12 == 3` (`slice_count == 4`)
    reachable at batch size `m` (`top_k = 10`, `E = 512`)."""
    max_distinct = min(m * TOPK, NUM_EXPERTS)
    for cand in range(max_distinct, 14, -1):
        if cand % 12 == 3:
            return cand
    return None


def _make_gate_slices_for_mblocks(
    m: int,
    world: int,
    rank: int,
    target_m_blocks: int,
    bias: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Construct rank-local `gate_slice [m, E/world]` whose gathered logits
    activate exactly `target_m_blocks` distinct experts across the `m` rows."""
    assert TOPK <= target_m_blocks <= m * TOPK
    e_local = NUM_EXPERTS // world
    full_logits = torch.full(
        (m, NUM_EXPERTS), -20.0, dtype=torch.float32, device=device
    )
    next_e = 0
    for r in range(m):
        rem_rows = m - 1 - r
        rem_new = target_m_blocks - next_e
        take_new = max(0, min(TOPK, rem_new - rem_rows))
        if r == 0:
            take_new = min(TOPK, target_m_blocks)
        chosen: list[int] = []
        for _ in range(take_new):
            chosen.append(next_e)
            next_e += 1
        reuse = 0
        while len(chosen) < TOPK:
            if reuse not in chosen:
                chosen.append(reuse)
            reuse += 1
        for k_idx, eid in enumerate(chosen):
            full_logits[r, eid] = 12.0 - 0.1 * k_idx - float(bias[eid].item())
    start = rank * e_local
    return full_logits[:, start : start + e_local].contiguous()


def _diff_bytes(a: torch.Tensor, b: torch.Tensor) -> int:
    au = a.contiguous().view(torch.uint8).view(-1)
    bu = b.contiguous().view(torch.uint8).view(-1)
    assert au.numel() == bu.numel(), f"size mismatch {au.numel()} vs {bu.numel()}"
    return int((au != bu).sum().item())


def _diff_named_tensors(
    pairs: list[tuple[str, torch.Tensor, torch.Tensor]],
    valid: torch.Tensor | None = None,
) -> tuple[int, list[str]]:
    """`valid` limits `rout`/`lar` to rows that are not padding: Humming leaves
    padding rows untouched, so they hold stale memory in every mode."""
    total = 0
    details: list[str] = []
    for name, a, b in pairs:
        if valid is not None and name in ("rout", "lar"):
            a, b = a[valid], b[valid]
        d = _diff_bytes(a, b)
        total += d
        if d > 0:
            details.append(f"{name}={d}B")
    return total, details


def _time_graph_us(
    graph: torch.cuda.CUDAGraph, warmup: int = 10, iters: int = 100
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
    iters: int = 100,
) -> dict[str, float]:
    """Steady-state interleaved CUDA-graph timer across ranks (median of
    alternating rounds after full pre-warm, eliminating cold-start ramp bias)."""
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


def _build_real_humming_runner(
    *,
    device: torch.device,
    bias: torch.Tensor,
    layer_name: str,
    seed: int,
):
    """Construct the REAL vLLM Humming + NoDPEP + MoERunner stack."""
    import vllm.model_executor.layers.fused_moe.modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutedScaleMode,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingIndexedExperts,
    )
    from vllm.model_executor.layers.quantization.utils.humming.moe import (
        convert_to_humming_moe_kernel_format,
        get_humming_moe_quant_config,
        stage_moe_weights_for_humming,
    )
    from vllm.model_executor.layers.quantization.utils.humming.schema import (
        humming_moe_input_schema,
    )
    from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
        FusedMoEMethodBase,
    )
    from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
        MoEPrepareAndFinalizeNoDPEPModular,
    )
    from vllm.model_executor.layers.fused_moe.router.custom_routing_router import (
        CustomRoutingRouter,
    )
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.models.mistral.mistral_large5.nvidia.moe import sigmoid_bias_routing

    torch.manual_seed(seed)
    w13 = torch.randint(
        0, 256, (NUM_EXPERTS, MOE_INTER, LATENT // 2), dtype=torch.uint8, device=device
    )
    w13_s = torch.randint(
        120, 129, (NUM_EXPERTS, MOE_INTER, LATENT // 32), dtype=torch.uint8, device=device
    )
    w2 = torch.randint(
        0, 256, (NUM_EXPERTS, LATENT, MOE_INTER // 2), dtype=torch.uint8, device=device
    )
    w2_s = torch.randint(
        120, 129, (NUM_EXPERTS, LATENT, MOE_INTER // 32), dtype=torch.uint8, device=device
    )

    p_cfg = FusedMoEParallelConfig.make_no_parallel()
    moe_cfg = FusedMoEConfig(
        num_experts=NUM_EXPERTS,
        experts_per_token=TOPK,
        hidden_dim=LATENT,
        intermediate_size=MOE_INTER,
        num_local_experts=NUM_EXPERTS,
        num_logical_experts=NUM_EXPERTS,
        activation=MoEActivation.CLAMPED_RELU2_NO_MUL,
        device=device,
        routing_method=RoutingMethodType.Custom,
        moe_parallel_config=p_cfg,
        in_dtype=torch.bfloat16,
        router_logits_dtype=torch.float32,
        max_num_tokens=2048,
        moe_backend="humming",
        skip_final_all_reduce=True,
        activation_clamped_relu2_limit=CLAMP_SCALE,
    )

    class _ServerHummingMoEMethod(FusedMoEMethodBase):
        def __init__(self, moe, qcfg, kernel):
            super().__init__(moe)
            self.moe_quant_config = qcfg
            self.moe_kernel = kernel

        def create_weights(self, *args, **kwargs):
            pass

        def get_fused_moe_quant_config(self, layer):
            return self.moe_quant_config

        def apply(
            self,
            layer,
            x,
            topk_weights,
            topk_ids,
            shared_experts,
            shared_experts_input,
        ):
            assert self.moe_kernel is not None
            return self.moe_kernel.apply(
                hidden_states=x,
                w1=layer.w13_weight,
                w2=layer.w2_weight,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=layer.activation,
                global_num_experts=layer.global_num_experts,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
                expert_map=layer.expert_map,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
            )

    class _ServerRoutedExperts(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.moe_config = moe_cfg
            self.params_dtype = torch.bfloat16
            self.layer_name = layer_name
            self.expert_map = None
            self.routing_sink = None
            self.apply_router_weight_on_input = False
            self.global_num_experts = NUM_EXPERTS
            self.activation = MoEActivation.CLAMPED_RELU2_NO_MUL
            self.quant_method: FusedMoEMethodBase | None = None

        def _ensure_moe_quant_config_init(self) -> None:
            return

        def forward_modular(
            self,
            x,
            topk_weights,
            topk_ids,
            shared_experts=None,
            shared_experts_input=None,
        ):
            assert self.quant_method is not None
            return self.quant_method.apply(
                layer=self,
                x=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
            )

    routed_experts = _ServerRoutedExperts()
    stage_moe_weights_for_humming(routed_experts, w13, w2, w13_s, w2_s)
    humming_cfgs = convert_to_humming_moe_kernel_format(
        routed_experts,
        quant_config={"quant_method": "mxfp4"},
        input_schema=humming_moe_input_schema(None),
        allow_input_schema_fallback=False,
    )
    qcfg = get_humming_moe_quant_config(
        routed_experts, humming_configs=humming_cfgs
    )
    experts = HummingIndexedExperts(moe_config=moe_cfg, quant_config=qcfg)
    moe_kernel = mk.FusedMoEKernel(
        MoEPrepareAndFinalizeNoDPEPModular(),
        experts,
    )
    routed_experts.quant_method = _ServerHummingMoEMethod(
        moe_cfg, qcfg, moe_kernel
    )

    router = CustomRoutingRouter(
        top_k=TOPK,
        global_num_experts=NUM_EXPERTS,
        custom_routing_function=partial(
            sigmoid_bias_routing,
            router_biases=bias,
            routed_scale=1.0,
            bias_space="logit",
        ),
        renormalize=True,
    )
    return MoERunner(
        layer_name=layer_name,
        moe_config=moe_cfg,
        router=router,
        routed_experts=routed_experts,
        routed_scale_mode=RoutedScaleMode.ROUTER,
    )


def _build_real_a2_server_layers(
    *,
    device: torch.device,
    bias: torch.Tensor,
    layer_prefix: str,
    seed: int,
):
    """Build BOTH a real-path GDP+MoE `_A2EarlyW1Overlap` AND a real-path
    DSA+MoE `_A2EarlyW1Overlap` sharing the real `MoERunner` / Humming stack,
    using the REAL methods of `MistralGDPAttention`, `MistralSparseMQAAttention`,
    `MistralLarge5Indexer`, and `_A2EarlyW1Overlap`."""
    from vllm.models.mistral.mistral_large5.nvidia.gdp import MistralGDPAttention
    from vllm.models.mistral.mistral_large5.nvidia.indexer import (
        MistralLarge5Indexer,
    )
    from vllm.models.mistral.mistral_large5.nvidia.model import (
        _A2_EARLY_W1_REGISTRY,
        _A2EarlyW1Overlap,
    )
    from vllm.models.mistral.mistral_large5.nvidia.moe import (
        _get_shared_overlap_stream,
    )
    from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
        MistralSparseMQAAttention,
    )
    from vllm.v1.worker.workspace import current_workspace_manager

    runner = _build_real_humming_runner(
        device=device,
        bias=bias,
        layer_name=f"{layer_prefix}.mlp.experts",
        seed=seed,
    )

    torch.manual_seed(seed + 101)
    # GDP weights matching TP8 shapes: wqkv_gate (3840x5632), decay_beta (20x5632),
    # o_proj (5632x640)
    w_gdp_oproj = (
        torch.randn((HIDDEN, 640), dtype=torch.bfloat16, device=device) * 0.02
    )
    w_gdp_db = torch.randn((20, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02

    # DSA weights matching TP8 shapes: qkv_proj (1536x5632), wk_weights_proj
    # (136x5632), o_proj (5632x2048)
    w_dsa_qkv = torch.randn((1536, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
    w_dsa_kw = (
        torch.randn((INDEX_HEAD_DIM + INDEX_HEADS, HIDDEN), dtype=torch.bfloat16, device=device)
        * 0.02
    )
    w_dsa_oproj = (
        torch.randn((HIDDEN, 1024), dtype=torch.bfloat16, device=device) * 0.02
    )
    k_norm_w = torch.ones((INDEX_HEAD_DIM,), dtype=torch.bfloat16, device=device)
    k_norm_b = torch.zeros((INDEX_HEAD_DIM,), dtype=torch.bfloat16, device=device)

    class _ServerGDPAttn(MistralGDPAttention):
        """Realistic GDP tail (decay_beta + small low-BW recurrence ops + o_proj)
        invoked via `_A2EarlyW1Overlap.run_gdp_early_w1`."""

        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.o_proj = SimpleNamespace(reduce_results=False)
            self._w_db = w_gdp_db
            self._w_oproj = w_gdp_oproj

        def forward_after_wqkv_gate(
            self, qkv_gate, hidden_states, *, direct_core: bool = False
        ):
            del direct_core
            # Mirrors GDP tail latency profile: small decay_beta GEMV +
            # low-BW FP32 elementwise recurrence ops + o_proj (640 -> 5632).
            db = torch.nn.functional.linear(hidden_states, self._w_db)
            rec = qkv_gate[:, :640].float()
            gate = torch.sigmoid(db[:, :1].float())
            for _ in range(6):
                rec = rec * gate + 0.01
            return torch.nn.functional.linear(rec.to(torch.bfloat16), self._w_oproj)

    class _ServerIndexer(MistralLarge5Indexer):
        """Real `prepare_k_and_weights` and `finish_with_precomputed_k` with
        deterministic `current_workspace_manager()` scribble inside `indexer_op`
        to prove ZERO aliasing with side-stream Humming `w1`."""

        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.n_heads = INDEX_HEADS
            self.head_dim = INDEX_HEAD_DIM
            self.n_heads_padded = 32
            self.topk_tokens = INDEX_TOPK
            self.weights_scale = INDEX_HEAD_DIM**-0.5 * INDEX_HEADS**-0.5
            self.q_amax_floor = 0.0
            self.k_amax_floor = 0.0
            self.use_fused_fp8 = True
            self._short_decode = False
            self._short_mode = False
            self._wqb_hybrid_split = False
            self._w_kw = w_dsa_kw
            self.k_norm = SimpleNamespace(weight=k_norm_w, bias=k_norm_b, eps=RMS_EPS)
            self.k_cache = SimpleNamespace(
                kv_cache=torch.zeros((32, 132), dtype=torch.uint8, device=device),
                prefix=f"{layer_prefix}.self_attn.indexer.k_cache",
            )
            self.topk_indices_buffer = torch.zeros(
                (32, INDEX_TOPK), dtype=torch.int32, device=device
            )
            self._k_write_buf = torch.zeros(
                (32, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device
            )
            self._last_score_buf = torch.zeros(
                (32, INDEX_HEADS), dtype=torch.float32, device=device
            )
            self._ws_spec = ((2 * 1024 * 1024,), torch.uint8)
            # Reserve workspace manager high-water mark eagerly before capture.
            current_workspace_manager().get_simultaneous(self._ws_spec)

        def wk_weights_proj(self, hidden_states: torch.Tensor):
            return torch.nn.functional.linear(hidden_states, self._w_kw), None

        def prepare_k_and_weights(self, hidden_states: torch.Tensor) -> torch.Tensor:
            kw, _ = self.wk_weights_proj(hidden_states)
            k, weights = kw.split([self.head_dim, self.n_heads], dim=-1)
            m_cur = k.shape[0]
            # Deterministic normalized K cache write (bit-exact across serial & A2).
            kn = torch.nn.functional.layer_norm(
                k, (self.head_dim,), self.k_norm.weight, self.k_norm.bias, self.k_norm.eps
            )
            self._k_write_buf[:m_cur].copy_(kn)
            return weights

        def _run_indexer_scoring_and_ws_scribble(
            self, q: torch.Tensor, weights: torch.Tensor
        ) -> torch.Tensor:
            # Scribble into `current_workspace_manager()` while `side` runs
            # `humming.run_w1_stage`! If A2 accidentally shared the workspace
            # manager, Humming `w1` output would be corrupted immediately.
            (ws_buf,) = current_workspace_manager().get_simultaneous(self._ws_spec)
            # Also exercise a 3088-byte zeroing memset (mirroring `persistent_topk`)
            # plus a tiny latency-bound scoring kernel on `cur`.
            ws_buf[:3088].zero_()
            ws_buf[3088:6176].fill_(0xA5)
            m_cur = q.shape[0]
            s = (q.float().mean(dim=-1) * weights.float()) * self.weights_scale
            self._last_score_buf[:m_cur].copy_(s)
            idx_vals = (
                torch.arange(INDEX_TOPK, dtype=torch.int32, device=q.device)
                .unsqueeze(0)
                .expand(m_cur, -1)
            )
            self.topk_indices_buffer[:m_cur].copy_(idx_vals)
            return self.topk_indices_buffer[:m_cur]

        def finish_with_precomputed_k(
            self,
            hidden_states: torch.Tensor,
            precomputed_weights: torch.Tensor,
            *,
            precomputed_q: torch.Tensor | None = None,
        ) -> torch.Tensor:
            del hidden_states
            m_cur = precomputed_weights.shape[0]
            if self._short_decode and self._short_mode:
                self._last_score_buf[:m_cur].zero_()
                idx_vals = (
                    torch.arange(INDEX_TOPK, dtype=torch.int32, device=precomputed_weights.device)
                    .unsqueeze(0)
                    .expand(m_cur, -1)
                )
                self.topk_indices_buffer[:m_cur].copy_(idx_vals)
                return self.topk_indices_buffer[:m_cur]
            assert precomputed_q is not None
            q = precomputed_q.view(-1, self.n_heads, self.head_dim)
            return self._run_indexer_scoring_and_ws_scribble(q, precomputed_weights)

        def forward(
            self,
            hidden_states: torch.Tensor,
            *,
            precomputed_q: torch.Tensor | None = None,
        ) -> torch.Tensor:
            weights = self.prepare_k_and_weights(hidden_states)
            return self.finish_with_precomputed_k(
                hidden_states, weights, precomputed_q=precomputed_q
            )

    class _ServerDSAAttn(MistralSparseMQAAttention):
        """Subclasses real `MistralSparseMQAAttention`, exercising the REAL
        `can_precompute_indexer_k`, `forward_attn_without_oproj`,
        `forward_oproj_only`, and `forward_after_qkv` methods."""

        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.q_size = 1024
            self.kv_size = 256
            self.v_size = 256
            self.indexer = _ServerIndexer()
            self._w_qkv = w_dsa_qkv
            self._w_oproj = w_dsa_oproj
            self.o_proj = self._make_oproj()

        def _make_oproj(self):
            w_o = self._w_oproj

            class _OProj(torch.nn.Module):
                reduce_results = False

                def forward(self, x: torch.Tensor):
                    return torch.nn.functional.linear(x, w_o), None

            return _OProj()

        def forward_qkv_only(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.linear(hidden_states, self._w_qkv)

        def attn(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor):
            # Deterministic latency-bound SparseMQA surrogate depending on
            # `query`, `key`, `value`, AND `indexer._last_score_buf` + `_k_write_buf`
            # so any indexer ordering or cache write bug immediately shows up!
            m_cur = query.shape[0]
            k_part = self.indexer._k_write_buf[:m_cur]
            s_part = self.indexer._last_score_buf[:m_cur].mean(dim=-1, keepdim=True)
            k_scale = (key[:, :128].float() + k_part.float()).mean(dim=-1, keepdim=True)
            v_scale = value.float().mean(dim=-1, keepdim=True)
            gate = torch.sigmoid(s_part + 0.01 * (k_scale + v_scale))
            return (query.float() * gate).to(torch.bfloat16)

    gdp_attn = _ServerGDPAttn()
    dsa_attn = _ServerDSAAttn()
    mlp_stub = SimpleNamespace(experts=runner)
    side_stream = _get_shared_overlap_stream()

    gdp_key = f"{layer_prefix}.a2_gdp_server_test.{id(runner)}"
    gdp_ovl = _A2EarlyW1Overlap(
        self_attn=gdp_attn,
        mlp=mlp_stub,
        side_stream=side_stream,
        max_tokens=32,
        top_k=TOPK,
        key=gdp_key,
        enable_gdp_early_w1=True,
        enable_dsa_early_w1=False,
    )
    _A2_EARLY_W1_REGISTRY[gdp_key] = gdp_ovl

    dsa_key = f"{layer_prefix}.a2_dsa_server_test.{id(runner)}"
    dsa_ovl = _A2EarlyW1Overlap(
        self_attn=dsa_attn,
        mlp=mlp_stub,
        side_stream=side_stream,
        max_tokens=32,
        top_k=TOPK,
        key=dsa_key,
        enable_gdp_early_w1=False,
        enable_dsa_early_w1=True,
    )
    _A2_EARLY_W1_REGISTRY[dsa_key] = dsa_ovl

    assert gdp_ovl._resolve_humming_ctx() is not None, (
        "GDP _A2EarlyW1Overlap._resolve_humming_ctx() returned None on real Humming stack!"
    )
    assert dsa_ovl._resolve_humming_ctx() is not None, (
        "DSA _A2EarlyW1Overlap._resolve_humming_ctx() returned None on real Humming stack!"
    )
    return gdp_attn, dsa_attn, runner, gdp_ovl, gdp_key, dsa_ovl, dsa_key


def test_default_flags_off() -> None:
    from vllm.models.mistral.mistral_large5.nvidia.model import (
        is_decode_a2_dsa_early_w1_enabled,
        is_decode_a2_early_w1_enabled,
        is_decode_a2_gdp_early_w1_enabled,
    )

    with _env(
        {
            "VLLM_MISTRAL5_DECODE_A2_EARLY_W1": None,
            "VLLM_MISTRAL5_DECODE_A2_GDP_EARLY_W1": None,
            "VLLM_MISTRAL5_DECODE_A2_DSA_EARLY_W1": None,
        }
    ):
        assert not is_decode_a2_early_w1_enabled()
        assert not is_decode_a2_gdp_early_w1_enabled()
        assert not is_decode_a2_dsa_early_w1_enabled()
    with _env(
        {
            "VLLM_MISTRAL5_DECODE_A2_EARLY_W1": "1",
            "VLLM_MISTRAL5_DECODE_A2_GDP_EARLY_W1": None,
            "VLLM_MISTRAL5_DECODE_A2_DSA_EARLY_W1": None,
        }
    ):
        assert is_decode_a2_early_w1_enabled()
        assert is_decode_a2_gdp_early_w1_enabled()
        assert is_decode_a2_dsa_early_w1_enabled()
    with _env(
        {
            "VLLM_MISTRAL5_DECODE_A2_EARLY_W1": "1",
            "VLLM_MISTRAL5_DECODE_A2_GDP_EARLY_W1": "0",
            "VLLM_MISTRAL5_DECODE_A2_DSA_EARLY_W1": None,
        }
    ):
        assert not is_decode_a2_gdp_early_w1_enabled()
        assert is_decode_a2_dsa_early_w1_enabled()
    print("[PASS] VLLM_MISTRAL5_DECODE_A2_EARLY_W1 (+ sub-flags) default OFF and toggle cleanly")


def run_simulate_1gpu() -> None:
    """Single-GPU real-server-path test of A2 Early-W1 (GDP + DSA scored +
    DSA short-idx + workspace-manager scribble + dynamic CUDA graph replays)
    across M in (1, 5, 6, 8, 12, 18, 24) with zero RoCE hardware required."""
    from vllm.config import (
        CompilationConfig,
        CUDAGraphMode,
        DeviceConfig,
        LoadConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe.ml5_fast_moe_align import (
        warmup_ml5_fast_moe_align,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    assert torch.cuda.is_available(), "CUDA required for --simulate-1gpu"
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    init_workspace_manager(device)
    warmup_ml5_fast_moe_align()

    vllm_cfg = VllmConfig(
        device_config=DeviceConfig(device="cuda"),
        load_config=LoadConfig(),
        compilation_config=CompilationConfig(custom_ops=["all"]),
    )

    with set_current_vllm_config(vllm_cfg):
        torch.manual_seed(777)
        bias = torch.randn((NUM_EXPERTS,), dtype=torch.float32, device=device) * 0.1
        w_gdp_in = torch.randn((3840, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
        (
            gdp_attn,
            dsa_attn,
            moe_runner,
            gdp_ovl,
            gdp_key,
            dsa_ovl,
            dsa_key,
        ) = _build_real_a2_server_layers(
            device=device, bias=bias, layer_prefix="sim1gpu.layers.2", seed=123
        )

        m_list = (1, 5, 6, 8, 12, 18, 24)
        max_m = max(m_list)
        _warm_pad = torch.zeros((max_m,), dtype=torch.bool, device=device)
        with set_forward_context(
            {"sim_layer": object()},
            vllm_cfg,
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
            is_padding=_warm_pad,
        ):
            _ = moe_runner(
                torch.zeros((max_m, LATENT), dtype=torch.bfloat16, device=device),
                torch.zeros((max_m, NUM_EXPERTS), dtype=torch.float32, device=device),
            )
        torch.cuda.synchronize()
        del _warm_pad

        print(
            f"\n=== 1-GPU Real Server-Path A2 Early-W1 Test (M={list(m_list)}) ==="
        )
        print(
            f"{'Layer Path / Mode':36s} {'M':>2s} | {'Serial us':>10s} {'A2 us':>10s} "
            f"{'Saved us':>9s} | {'Replays':>7s} {'MaxDiffB':>10s}"
        )

        all_failures: list[str] = []
        for m in m_list:
            cap_stream = torch.cuda.Stream(device=device)
            torch.manual_seed(5000 + m)
            # TP=1 in 1-GPU sim: down_slice=[m, LATENT], gate_slice=[m, NUM_EXPERTS]
            down_s = torch.randn((m, LATENT), dtype=torch.bfloat16, device=device) * 0.2
            gate_s = torch.randn((m, NUM_EXPERTS), dtype=torch.float32, device=device) * 0.2
            wqb_q = torch.randn((m, WQB_OUT), dtype=torch.bfloat16, device=device) * 0.2
            x_comp = torch.randn((m, HIDDEN), dtype=torch.bfloat16, device=device) * 0.2
            is_pad = torch.zeros((m,), dtype=torch.bool, device=device)
            ag_tok = torch.zeros((1,), dtype=torch.int8, device=device)

            with set_forward_context(
                {"sim_layer": object()},
                vllm_cfg,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                is_padding=is_pad,
            ):
                _ = moe_runner(
                    torch.zeros((m, LATENT), dtype=torch.bfloat16, device=device),
                    torch.zeros((m, NUM_EXPERTS), dtype=torch.float32, device=device),
                )
            torch.cuda.synchronize()

            # Eager check: prove A2 actually populates `_pending_w2_state` (no silent fallback)
            with set_forward_context(
                {"sim_layer": object()},
                vllm_cfg,
                cudagraph_runtime_mode=CUDAGraphMode.FULL,
                is_padding=is_pad,
            ):
                qkv_e = torch.nn.functional.linear(x_comp, w_gdp_in)
                _, d_e, g_e, tkw_e, tki_e, w2t_e = (
                    torch.ops.vllm.mistral_large5_a2_gdp_early_w1(
                        qkv_e, x_comp, down_s, gate_s, ag_tok, 1, gdp_key,
                        HIDDEN, NUM_EXPERTS, TOPK,
                    )
                )
                assert gdp_ovl._pending_w2_state is not None, f"M={m}: GDP A2 fell back!"
                _ = torch.ops.vllm.mistral_large5_a2_moe_w2_only(
                    d_e, g_e, tkw_e, tki_e, w2t_e, gdp_key
                )
                assert gdp_ovl._pending_w2_state is None

                dsa_attn.indexer._short_decode = False
                dsa_attn.indexer._short_mode = False
                qkv_de = dsa_attn.forward_qkv_only(x_comp)
                pre_w_e = dsa_attn.indexer.prepare_k_and_weights(x_comp)
                _, tkw_de, tki_de, w2t_de = (
                    torch.ops.vllm.mistral_large5_a2_dsa_early_w1(
                        qkv_de, x_comp, x_comp, wqb_q, pre_w_e, down_s, gate_s,
                        dsa_key, HIDDEN, TOPK,
                    )
                )
                assert dsa_ovl._pending_w2_state is not None, f"M={m}: DSA A2 fell back!"
                _ = torch.ops.vllm.mistral_large5_a2_moe_w2_only(
                    down_s, gate_s, tkw_de, tki_de, w2t_de, dsa_key
                )
                assert dsa_ovl._pending_w2_state is None
            torch.cuda.synchronize()

            # Capture 5 FULL CUDA graphs: GDP ser, GDP A2, DSA scored ser,
            # DSA scored A2, DSA short-idx A2 (and DSA short-idx ser).
            g_gdp_ser = torch.cuda.CUDAGraph()
            with torch.cuda.stream(cap_stream), set_forward_context(
                {"sim_layer": object()},
                vllm_cfg,
                cudagraph_runtime_mode=CUDAGraphMode.FULL,
                is_padding=is_pad,
            ):
                with torch.cuda.graph(g_gdp_ser, stream=cap_stream):
                    qkv_gs = torch.nn.functional.linear(x_comp, w_gdp_in)
                    mix_gs = gdp_attn.forward_after_wqkv_gate(
                        qkv_gs, x_comp, direct_core=True
                    )
                    rout_gs = moe_runner(down_s, gate_s)

            g_gdp_a2 = torch.cuda.CUDAGraph()
            with torch.cuda.stream(cap_stream), set_forward_context(
                {"sim_layer": object()},
                vllm_cfg,
                cudagraph_runtime_mode=CUDAGraphMode.FULL,
                is_padding=is_pad,
            ):
                with torch.cuda.graph(g_gdp_a2, stream=cap_stream):
                    qkv_ga = torch.nn.functional.linear(x_comp, w_gdp_in)
                    mix_ga, d_ga, g_ga, tkw_ga, tki_ga, w2t_ga = (
                        torch.ops.vllm.mistral_large5_a2_gdp_early_w1(
                            qkv_ga, x_comp, down_s, gate_s, ag_tok, 1, gdp_key,
                            HIDDEN, NUM_EXPERTS, TOPK,
                        )
                    )
                    rout_ga = torch.ops.vllm.mistral_large5_a2_moe_w2_only(
                        d_ga, g_ga, tkw_ga, tki_ga, w2t_ga, gdp_key
                    )

            dsa_attn.indexer._short_decode = False
            dsa_attn.indexer._short_mode = False
            g_dsa_ser = torch.cuda.CUDAGraph()
            with torch.cuda.stream(cap_stream), set_forward_context(
                {"sim_layer": object()},
                vllm_cfg,
                cudagraph_runtime_mode=CUDAGraphMode.FULL,
                is_padding=is_pad,
            ):
                with torch.cuda.graph(g_dsa_ser, stream=cap_stream):
                    qkv_ds = dsa_attn.forward_qkv_only(x_comp)
                    mix_ds = dsa_attn.forward_after_qkv(
                        qkv_ds, x_comp, normed_hidden_states=x_comp, precomputed_wqb_q=wqb_q
                    )
                    rout_ds = moe_runner(down_s, gate_s)

            g_dsa_a2 = torch.cuda.CUDAGraph()
            with torch.cuda.stream(cap_stream), set_forward_context(
                {"sim_layer": object()},
                vllm_cfg,
                cudagraph_runtime_mode=CUDAGraphMode.FULL,
                is_padding=is_pad,
            ):
                with torch.cuda.graph(g_dsa_a2, stream=cap_stream):
                    qkv_da = dsa_attn.forward_qkv_only(x_comp)
                    pre_w_da = dsa_attn.indexer.prepare_k_and_weights(x_comp)
                    mix_da, tkw_da, tki_da, w2t_da = (
                        torch.ops.vllm.mistral_large5_a2_dsa_early_w1(
                            qkv_da, x_comp, x_comp, wqb_q, pre_w_da, down_s, gate_s,
                            dsa_key, HIDDEN, TOPK,
                        )
                    )
                    rout_da = torch.ops.vllm.mistral_large5_a2_moe_w2_only(
                        down_s, gate_s, tkw_da, tki_da, w2t_da, dsa_key
                    )

            dsa_attn.indexer._short_decode = True
            dsa_attn.indexer._short_mode = True
            g_dsa_sh_ser = torch.cuda.CUDAGraph()
            with torch.cuda.stream(cap_stream), set_forward_context(
                {"sim_layer": object()},
                vllm_cfg,
                cudagraph_runtime_mode=CUDAGraphMode.FULL,
                is_padding=is_pad,
            ):
                with torch.cuda.graph(g_dsa_sh_ser, stream=cap_stream):
                    qkv_shs = dsa_attn.forward_qkv_only(x_comp)
                    mix_shs = dsa_attn.forward_after_qkv(
                        qkv_shs, x_comp, normed_hidden_states=x_comp, precomputed_wqb_q=None
                    )
                    rout_shs = moe_runner(down_s, gate_s)

            g_dsa_sh_a2 = torch.cuda.CUDAGraph()
            with torch.cuda.stream(cap_stream), set_forward_context(
                {"sim_layer": object()},
                vllm_cfg,
                cudagraph_runtime_mode=CUDAGraphMode.FULL,
                is_padding=is_pad,
            ):
                with torch.cuda.graph(g_dsa_sh_a2, stream=cap_stream):
                    qkv_sha = dsa_attn.forward_qkv_only(x_comp)
                    pre_w_sha = dsa_attn.indexer.prepare_k_and_weights(x_comp)
                    mix_sha, tkw_sha, tki_sha, w2t_sha = (
                        torch.ops.vllm.mistral_large5_a2_dsa_early_w1(
                            qkv_sha, x_comp, x_comp, None, pre_w_sha, down_s, gate_s,
                            dsa_key, HIDDEN, TOPK,
                        )
                    )
                    rout_sha = torch.ops.vllm.mistral_large5_a2_moe_w2_only(
                        down_s, gate_s, tkw_sha, tki_sha, w2t_sha, dsa_key
                    )
            dsa_attn.indexer._short_decode = False
            dsa_attn.indexer._short_mode = False

            # Dynamic replay test matrix (mutating inputs + padding masks + forced Stream-K)
            dyn_cases: list[tuple[str, int, list[bool], int | None]] = [
                ("all_valid", 11, [False] * m, None),
                ("half_pad", 23, [i >= max(1, m // 2) for i in range(m)], None),
                ("single_valid", 37, [i >= 1 for i in range(m)], None),
                ("all_pad", 53, [True] * m, None),
            ]
            forced_mb = _forced_streamk_gt3_mblocks(m)
            if forced_mb is not None:
                dyn_cases.append((f"forced_mb{forced_mb}", 71, [False] * m, forced_mb))

            diffs: dict[str, int] = {
                "gdp_ser": 0,
                "gdp_a2": 0,
                "dsa_ser": 0,
                "dsa_a2": 0,
                "dsa_sh_a2": 0,
            }
            notes: dict[str, list[str]] = {k: [] for k in diffs}

            for cname, seed_off, pad_mask, mb_force in dyn_cases:
                torch.manual_seed(6000 + seed_off * 17 + m)
                down_s.copy_(torch.randn_like(down_s) * 0.2)
                if mb_force is not None:
                    gate_s.copy_(
                        _make_gate_slices_for_mblocks(m, 1, 0, mb_force, bias, device)
                    )
                else:
                    gate_s.copy_(torch.randn_like(gate_s) * 0.2)
                wqb_q.copy_(torch.randn_like(wqb_q) * 0.2)
                x_comp.copy_(torch.randn_like(x_comp) * 0.2)
                is_pad.copy_(torch.tensor(pad_mask, dtype=torch.bool, device=device))

                # GDP serial vs serial vs A2
                g_gdp_ser.replay()
                torch.cuda.synchronize()
                gs_snap = (mix_gs.clone(), rout_gs.clone())
                g_gdp_ser.replay()
                torch.cuda.synchronize()
                n_ss, det_ss = _diff_named_tensors(
                    [("mix", gs_snap[0], mix_gs), ("rout", gs_snap[1], rout_gs)],
                    valid=~is_pad,
                )
                diffs["gdp_ser"] += n_ss
                if n_ss:
                    notes["gdp_ser"].append(f"{cname}({','.join(det_ss)})")
                g_gdp_a2.replay()
                torch.cuda.synchronize()
                n_ga, det_ga = _diff_named_tensors(
                    [("mix", gs_snap[0], mix_ga), ("rout", gs_snap[1], rout_ga)],
                    valid=~is_pad,
                )
                diffs["gdp_a2"] += n_ga
                if n_ga:
                    notes["gdp_a2"].append(f"{cname}({','.join(det_ga)})")

                # DSA scored serial vs serial vs A2
                g_dsa_ser.replay()
                torch.cuda.synchronize()
                ds_snap = (mix_ds.clone(), rout_ds.clone())
                g_dsa_ser.replay()
                torch.cuda.synchronize()
                n_dss, det_dss = _diff_named_tensors(
                    [("mix", ds_snap[0], mix_ds), ("rout", ds_snap[1], rout_ds)],
                    valid=~is_pad,
                )
                diffs["dsa_ser"] += n_dss
                if n_dss:
                    notes["dsa_ser"].append(f"{cname}({','.join(det_dss)})")
                g_dsa_a2.replay()
                torch.cuda.synchronize()
                n_da, det_da = _diff_named_tensors(
                    [("mix", ds_snap[0], mix_da), ("rout", ds_snap[1], rout_da)],
                    valid=~is_pad,
                )
                diffs["dsa_a2"] += n_da
                if n_da:
                    notes["dsa_a2"].append(f"{cname}({','.join(det_da)})")

                # DSA short-indexer serial vs A2
                g_dsa_sh_ser.replay()
                torch.cuda.synchronize()
                shs_snap = (mix_shs.clone(), rout_shs.clone())
                g_dsa_sh_a2.replay()
                torch.cuda.synchronize()
                n_sha, det_sha = _diff_named_tensors(
                    [("mix", shs_snap[0], mix_sha), ("rout", shs_snap[1], rout_sha)],
                    valid=~is_pad,
                )
                diffs["dsa_sh_a2"] += n_sha
                if n_sha:
                    notes["dsa_sh_a2"].append(f"{cname}({','.join(det_sha)})")

            is_pad.zero_()
            timings = _time_graphs_interleaved_us(
                {
                    "gdp_ser": g_gdp_ser,
                    "gdp_a2": g_gdp_a2,
                    "dsa_ser": g_dsa_ser,
                    "dsa_a2": g_dsa_a2,
                    "dsa_sh_ser": g_dsa_sh_ser,
                    "dsa_sh_a2": g_dsa_sh_a2,
                },
                None,
                prewarm=40,
                rounds=3,
                iters=80,
            )
            n_rep = len(dyn_cases)
            for lbl, b_k, m_k, d_k in (
                ("GDP+MoE Serial vs Serial", "gdp_ser", "gdp_ser", "gdp_ser"),
                ("GDP+MoE A2 Early-W1", "gdp_ser", "gdp_a2", "gdp_a2"),
                ("DSA+MoE Serial vs Serial", "dsa_ser", "dsa_ser", "dsa_ser"),
                ("DSA+MoE A2 Early-W1 (scored)", "dsa_ser", "dsa_a2", "dsa_a2"),
                ("DSA+MoE A2 Early-W1 (short-idx)", "dsa_sh_ser", "dsa_sh_a2", "dsa_sh_a2"),
            ):
                tb, tm = timings[b_k], timings[m_k]
                print(
                    f"{lbl:36s} {m:2d} | {tb:9.1f}u {tm:9.1f}u {tb - tm:+8.1f}u | "
                    f"{n_rep:7d} {diffs[d_k]:10d}"
                )
                if diffs[d_k] != 0:
                    all_failures.append(
                        f"sim1gpu M={m} {lbl} diffs={diffs[d_k]}B [{' ; '.join(notes[d_k])}]"
                    )

            del g_gdp_ser, g_gdp_a2, g_dsa_ser, g_dsa_a2, g_dsa_sh_ser, g_dsa_sh_a2

        if all_failures:
            raise AssertionError(
                f"1-GPU A2 Early-W1 failures ({len(all_failures)}):\n"
                + "\n".join(f"  - {f}" for f in all_failures)
            )
        print("\n[PASS] 1-GPU real server-path A2 Early-W1 tests passed (0 differing bytes)!")


def run_distributed() -> None:
    """Full 8-rank real-server-path test of A2 Early-W1 across ALL
    `M in (1, 5, 6, 8, 12, 18, 24)` and ALL modes, collecting all results
    before failing and using steady-state interleaved timing."""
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
    from vllm.model_executor.layers.fused_moe.ml5_fast_moe_align import (
        warmup_ml5_fast_moe_align,
    )
    from vllm.models.mistral.mistral_large5.nvidia._roce_wide_residual_ops import (
        RoceWideResidual,
    )
    from vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual import (
        _get_or_create_workspace,
        warmup_fused_allreduce_wide_residual,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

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

        init_workspace_manager(device)
        warmup_ml5_fast_moe_align()

        torch.manual_seed(777)
        bias_shared = torch.randn((NUM_EXPERTS,), dtype=torch.float32, device=device) * 0.1
        w_gdp_in = torch.randn((3840, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02
        (
            gdp_attn,
            dsa_attn,
            moe_runner,
            gdp_ovl,
            gdp_key,
            dsa_ovl,
            dsa_key,
        ) = _build_real_a2_server_layers(
            device=device,
            bias=bias_shared,
            layer_prefix="model.layers.2",
            seed=123 + rank,
        )

        m_list = (1, 5, 6, 8, 12, 18, 24)
        max_m = max(m_list)
        _warm_pad = torch.zeros((max_m,), dtype=torch.bool, device=device)
        with set_forward_context(
            {"test_layer": object()},
            vllm_cfg,
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
            is_padding=_warm_pad,
        ):
            _ = moe_runner(
                torch.zeros((max_m, LATENT), dtype=torch.bfloat16, device=device),
                torch.zeros((max_m, NUM_EXPERTS), dtype=torch.float32, device=device),
            )
        torch.cuda.synchronize()
        del _warm_pad

        valid_rows_env = (
            os.environ.get("VLLM_ROCENANTE_WIDE_VALID_ROWS", "0").strip().lower()
            not in ("", "0", "false", "no", "off")
        )

        if rank == 0:
            print(
                f"\n=== Live {world}-Rank REAL Server-Path A2 Early-W1 Schedule + "
                f"Serial-vs-Serial Noise Floor (M={list(m_list)}) ==="
            )
            print(
                f"{'Layer Path / Mode':36s} {'M':>2s} | {'Serial us':>10s} {'A2 us':>10s} "
                f"{'Saved us':>9s} | {'Replays':>7s} {'MaxDiffB':>10s}"
            )

        saved_by_m: dict[int, dict[str, float]] = {}
        all_failures: list[str] = []

        for m in m_list:
            cap_stream = torch.cuda.Stream(device=device)
            torch.manual_seed(4000 + rank * 37 + m)
            down_s = torch.randn((m, LATENT // world), dtype=torch.bfloat16, device=device) * 0.2
            gate_s = torch.randn((m, NUM_EXPERTS // world), dtype=torch.float32, device=device) * 0.2
            wqb_s = torch.randn((m, WQB_OUT // world), dtype=torch.bfloat16, device=device) * 0.2
            x_comp = torch.randn((m, HIDDEN), dtype=torch.bfloat16, device=device) * 0.2
            streams = torch.randn((m, NUM_STREAMS * HIDDEN), dtype=torch.bfloat16, device=device) * 0.2
            torch.manual_seed(777)
            is_pad = torch.zeros((m,), dtype=torch.bool, device=device)
            w_l = torch.randn((NUM_STREAMS,), dtype=torch.float32, device=device)
            r_l = torch.randn((NUM_STREAMS,), dtype=torch.float32, device=device)
            rd_l = torch.randn((NUM_STREAMS,), dtype=torch.float32, device=device)
            g1 = torch.ones((HIDDEN,), dtype=torch.bfloat16, device=device)

            with set_forward_context(
                {"test_layer": object()},
                vllm_cfg,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                is_padding=is_pad,
            ):
                _ = moe_runner(
                    torch.zeros((m, LATENT), dtype=torch.bfloat16, device=device),
                    torch.zeros((m, NUM_EXPERTS), dtype=torch.float32, device=device),
                )
            _ = roce_comm.all_reduce(
                torch.zeros((m, LATENT), dtype=torch.bfloat16, device=device)
            )
            torch.cuda.synchronize()

            # Eager check: prove A2 overlaps (never silently falls back) and
            # releases split reservation before every next collective.
            with set_forward_context(
                {"test_layer": object()},
                vllm_cfg,
                cudagraph_runtime_mode=CUDAGraphMode.FULL,
                is_padding=is_pad,
            ):
                t_ag_e = torch.ops.vllm.mistral_large5_roce_ag_down_gate_start(down_s, gate_s)
                qkv_e = torch.nn.functional.linear(x_comp, w_gdp_in)
                mix_e, d_e, g_e, tkw_e, tki_e, w2t_e = (
                    torch.ops.vllm.mistral_large5_a2_gdp_early_w1(
                        qkv_e, x_comp, down_s, gate_s, t_ag_e, world, gdp_key,
                        HIDDEN, NUM_EXPERTS, TOPK,
                    )
                )
                assert op._split_in_flight is None and op._rt._split_owner is None
                assert gdp_ovl._pending_w2_state is not None, (
                    f"rank={rank} M={m}: GDP A2 fell back!"
                )
                t_wr_e = torch.ops.vllm.mistral_large5_roce_wide_residual_start(mix_e)
                rout_e = torch.ops.vllm.mistral_large5_a2_moe_w2_only(
                    d_e, g_e, tkw_e, tki_e, w2t_e, gdp_key
                )
                assert gdp_ovl._pending_w2_state is None
                _ = torch.ops.vllm.mistral_large5_roce_wide_residual_finish(
                    streams, mix_e, w_l, r_l, MAX_FORGET, rd_l, g1, RMS_EPS,
                    True, False, t_wr_e, rout_e,
                )
                assert op._split_in_flight is None and op._rt._split_owner is None
                _ = roce_comm.all_reduce(rout_e)

                dsa_attn.indexer._short_decode = False
                dsa_attn.indexer._short_mode = False
                t_ag3_e = torch.ops.vllm.mistral_large5_roce_ag_down_gate_wqb_start(
                    down_s, gate_s, wqb_s
                )
                qkv_de = dsa_attn.forward_qkv_only(x_comp)
                pre_w_e = dsa_attn.indexer.prepare_k_and_weights(x_comp)
                d_de, g_de, wqb_de = (
                    torch.ops.vllm.mistral_large5_roce_ag_down_gate_wqb_finish(
                        down_s, gate_s, wqb_s, world, t_ag3_e, pre_w_e
                    )
                )
                assert op._split_in_flight is None and op._rt._split_owner is None
                mix_de, tkw_de, tki_de, w2t_de = (
                    torch.ops.vllm.mistral_large5_a2_dsa_early_w1(
                        qkv_de, x_comp, x_comp, wqb_de, pre_w_e, d_de, g_de,
                        dsa_key, HIDDEN, TOPK,
                    )
                )
                assert dsa_ovl._pending_w2_state is not None, (
                    f"rank={rank} M={m}: DSA A2 fell back!"
                )
                t_wr_de = torch.ops.vllm.mistral_large5_roce_wide_residual_start(mix_de)
                rout_de = torch.ops.vllm.mistral_large5_a2_moe_w2_only(
                    d_de, g_de, tkw_de, tki_de, w2t_de, dsa_key
                )
                assert dsa_ovl._pending_w2_state is None
                _ = torch.ops.vllm.mistral_large5_roce_wide_residual_finish(
                    streams, mix_de, w_l, r_l, MAX_FORGET, rd_l, g1, RMS_EPS,
                    True, False, t_wr_de, rout_de,
                )
                assert op._split_in_flight is None and op._rt._split_owner is None
                _ = roce_comm.all_reduce(rout_de)
            torch.cuda.synchronize()
            dist.barrier(group=tp_group.cpu_group)

            # ---- Capture FULL CUDA graphs for ALL 6 paths ----
            # 1) GDP+MoE Serial baseline (SPLIT_AG_MIXER_OVERLAP=1 without A2)
            g_gdp_ser = torch.cuda.CUDAGraph()
            with (
                torch.cuda.stream(cap_stream),
                roce_comm.capture(cap_stream),
                set_forward_context(
                    {"test_layer": object()},
                    vllm_cfg,
                    cudagraph_runtime_mode=CUDAGraphMode.FULL,
                    is_padding=is_pad,
                ),
            ):
                with torch.cuda.graph(g_gdp_ser, stream=cap_stream):
                    t_ag = torch.ops.vllm.mistral_large5_roce_ag_down_gate_start(down_s, gate_s)
                    qkv_s = torch.nn.functional.linear(x_comp, w_gdp_in)
                    mix_gs = gdp_attn.forward_after_wqkv_gate(qkv_s, x_comp, direct_core=True)
                    d_gs, g_gs = torch.ops.vllm.mistral_large5_roce_ag_down_gate_finish(
                        down_s, gate_s, world, t_ag, mix_gs
                    )
                    t_wr = torch.ops.vllm.mistral_large5_roce_wide_residual_start(mix_gs)
                    rout_gs = moe_runner(d_gs, g_gs)
                    ns_gs, o1_gs, _, _ = (
                        torch.ops.vllm.mistral_large5_roce_wide_residual_finish(
                            streams, mix_gs, w_l, r_l, MAX_FORGET, rd_l, g1, RMS_EPS,
                            True, False, t_wr, rout_gs,
                        )
                    )
                    lar_gs = roce_comm.all_reduce(rout_gs)

            # 2) GDP+MoE A2 Early-W1
            g_gdp_a2 = torch.cuda.CUDAGraph()
            with (
                torch.cuda.stream(cap_stream),
                roce_comm.capture(cap_stream),
                set_forward_context(
                    {"test_layer": object()},
                    vllm_cfg,
                    cudagraph_runtime_mode=CUDAGraphMode.FULL,
                    is_padding=is_pad,
                ),
            ):
                with torch.cuda.graph(g_gdp_a2, stream=cap_stream):
                    t_ag = torch.ops.vllm.mistral_large5_roce_ag_down_gate_start(down_s, gate_s)
                    qkv_a = torch.nn.functional.linear(x_comp, w_gdp_in)
                    mix_ga, d_ga, g_ga, tkw_ga, tki_ga, w2t_ga = (
                        torch.ops.vllm.mistral_large5_a2_gdp_early_w1(
                            qkv_a, x_comp, down_s, gate_s, t_ag, world, gdp_key,
                            HIDDEN, NUM_EXPERTS, TOPK,
                        )
                    )
                    t_wr = torch.ops.vllm.mistral_large5_roce_wide_residual_start(mix_ga)
                    rout_ga = torch.ops.vllm.mistral_large5_a2_moe_w2_only(
                        d_ga, g_ga, tkw_ga, tki_ga, w2t_ga, gdp_key
                    )
                    ns_ga, o1_ga, _, _ = (
                        torch.ops.vllm.mistral_large5_roce_wide_residual_finish(
                            streams, mix_ga, w_l, r_l, MAX_FORGET, rd_l, g1, RMS_EPS,
                            True, False, t_wr, rout_ga,
                        )
                    )
                    lar_ga = roce_comm.all_reduce(rout_ga)

            # 3) DSA+MoE Serial baseline (scored 3-AG)
            dsa_attn.indexer._short_decode = False
            dsa_attn.indexer._short_mode = False
            g_dsa_ser = torch.cuda.CUDAGraph()
            with (
                torch.cuda.stream(cap_stream),
                roce_comm.capture(cap_stream),
                set_forward_context(
                    {"test_layer": object()},
                    vllm_cfg,
                    cudagraph_runtime_mode=CUDAGraphMode.FULL,
                    is_padding=is_pad,
                ),
            ):
                with torch.cuda.graph(g_dsa_ser, stream=cap_stream):
                    t_ag3 = torch.ops.vllm.mistral_large5_roce_ag_down_gate_wqb_start(
                        down_s, gate_s, wqb_s
                    )
                    qkv_ds = dsa_attn.forward_qkv_only(x_comp)
                    d_ds, g_ds, wqb_ds = (
                        torch.ops.vllm.mistral_large5_roce_ag_down_gate_wqb_finish(
                            down_s, gate_s, wqb_s, world, t_ag3, qkv_ds
                        )
                    )
                    mix_ds = dsa_attn.forward_after_qkv(
                        qkv_ds, x_comp, normed_hidden_states=x_comp, precomputed_wqb_q=wqb_ds
                    )
                    t_wr = torch.ops.vllm.mistral_large5_roce_wide_residual_start(mix_ds)
                    rout_ds = moe_runner(d_ds, g_ds)
                    ns_ds, o1_ds, _, _ = (
                        torch.ops.vllm.mistral_large5_roce_wide_residual_finish(
                            streams, mix_ds, w_l, r_l, MAX_FORGET, rd_l, g1, RMS_EPS,
                            True, False, t_wr, rout_ds,
                        )
                    )
                    lar_ds = roce_comm.all_reduce(rout_ds)

            # 4) DSA+MoE A2 Early-W1 (scored 3-AG)
            g_dsa_a2 = torch.cuda.CUDAGraph()
            with (
                torch.cuda.stream(cap_stream),
                roce_comm.capture(cap_stream),
                set_forward_context(
                    {"test_layer": object()},
                    vllm_cfg,
                    cudagraph_runtime_mode=CUDAGraphMode.FULL,
                    is_padding=is_pad,
                ),
            ):
                with torch.cuda.graph(g_dsa_a2, stream=cap_stream):
                    t_ag3 = torch.ops.vllm.mistral_large5_roce_ag_down_gate_wqb_start(
                        down_s, gate_s, wqb_s
                    )
                    qkv_da = dsa_attn.forward_qkv_only(x_comp)
                    pre_w_da = dsa_attn.indexer.prepare_k_and_weights(x_comp)
                    d_da, g_da, wqb_da = (
                        torch.ops.vllm.mistral_large5_roce_ag_down_gate_wqb_finish(
                            down_s, gate_s, wqb_s, world, t_ag3, pre_w_da
                        )
                    )
                    mix_da, tkw_da, tki_da, w2t_da = (
                        torch.ops.vllm.mistral_large5_a2_dsa_early_w1(
                            qkv_da, x_comp, x_comp, wqb_da, pre_w_da, d_da, g_da,
                            dsa_key, HIDDEN, TOPK,
                        )
                    )
                    t_wr = torch.ops.vllm.mistral_large5_roce_wide_residual_start(mix_da)
                    rout_da = torch.ops.vllm.mistral_large5_a2_moe_w2_only(
                        d_da, g_da, tkw_da, tki_da, w2t_da, dsa_key
                    )
                    ns_da, o1_da, _, _ = (
                        torch.ops.vllm.mistral_large5_roce_wide_residual_finish(
                            streams, mix_da, w_l, r_l, MAX_FORGET, rd_l, g1, RMS_EPS,
                            True, False, t_wr, rout_da,
                        )
                    )
                    lar_da = roce_comm.all_reduce(rout_da)

            # 5) DSA+MoE Serial baseline (short-indexer 2-AG)
            dsa_attn.indexer._short_decode = True
            dsa_attn.indexer._short_mode = True
            g_dsa_sh_ser = torch.cuda.CUDAGraph()
            with (
                torch.cuda.stream(cap_stream),
                roce_comm.capture(cap_stream),
                set_forward_context(
                    {"test_layer": object()},
                    vllm_cfg,
                    cudagraph_runtime_mode=CUDAGraphMode.FULL,
                    is_padding=is_pad,
                ),
            ):
                with torch.cuda.graph(g_dsa_sh_ser, stream=cap_stream):
                    t_ag2 = torch.ops.vllm.mistral_large5_roce_ag_down_gate_start(
                        down_s, gate_s
                    )
                    qkv_shs = dsa_attn.forward_qkv_only(x_comp)
                    d_shs, g_shs = (
                        torch.ops.vllm.mistral_large5_roce_ag_down_gate_finish(
                            down_s, gate_s, world, t_ag2, qkv_shs
                        )
                    )
                    mix_shs = dsa_attn.forward_after_qkv(
                        qkv_shs, x_comp, normed_hidden_states=x_comp, precomputed_wqb_q=None
                    )
                    t_wr = torch.ops.vllm.mistral_large5_roce_wide_residual_start(mix_shs)
                    rout_shs = moe_runner(d_shs, g_shs)
                    ns_shs, o1_shs, _, _ = (
                        torch.ops.vllm.mistral_large5_roce_wide_residual_finish(
                            streams, mix_shs, w_l, r_l, MAX_FORGET, rd_l, g1, RMS_EPS,
                            True, False, t_wr, rout_shs,
                        )
                    )
                    lar_shs = roce_comm.all_reduce(rout_shs)

            # 6) DSA+MoE A2 Early-W1 (short-indexer 2-AG)
            g_dsa_sh_a2 = torch.cuda.CUDAGraph()
            with (
                torch.cuda.stream(cap_stream),
                roce_comm.capture(cap_stream),
                set_forward_context(
                    {"test_layer": object()},
                    vllm_cfg,
                    cudagraph_runtime_mode=CUDAGraphMode.FULL,
                    is_padding=is_pad,
                ),
            ):
                with torch.cuda.graph(g_dsa_sh_a2, stream=cap_stream):
                    t_ag2 = torch.ops.vllm.mistral_large5_roce_ag_down_gate_start(
                        down_s, gate_s
                    )
                    qkv_sha = dsa_attn.forward_qkv_only(x_comp)
                    pre_w_sha = dsa_attn.indexer.prepare_k_and_weights(x_comp)
                    d_sha, g_sha = (
                        torch.ops.vllm.mistral_large5_roce_ag_down_gate_finish(
                            down_s, gate_s, world, t_ag2, pre_w_sha
                        )
                    )
                    mix_sha, tkw_sha, tki_sha, w2t_sha = (
                        torch.ops.vllm.mistral_large5_a2_dsa_early_w1(
                            qkv_sha, x_comp, x_comp, None, pre_w_sha, d_sha, g_sha,
                            dsa_key, HIDDEN, TOPK,
                        )
                    )
                    t_wr = torch.ops.vllm.mistral_large5_roce_wide_residual_start(mix_sha)
                    rout_sha = torch.ops.vllm.mistral_large5_a2_moe_w2_only(
                        d_sha, g_sha, tkw_sha, tki_sha, w2t_sha, dsa_key
                    )
                    ns_sha, o1_sha, _, _ = (
                        torch.ops.vllm.mistral_large5_roce_wide_residual_finish(
                            streams, mix_sha, w_l, r_l, MAX_FORGET, rd_l, g1, RMS_EPS,
                            True, False, t_wr, rout_sha,
                        )
                    )
                    lar_sha = roce_comm.all_reduce(rout_sha)
            dsa_attn.indexer._short_decode = False
            dsa_attn.indexer._short_mode = False

            # Dynamic replay test matrix
            dyn_cases: list[tuple[str, int, list[bool], int | None]] = [
                ("all_valid", 11, [False] * m, None),
                ("half_pad", 23, [i >= max(1, m // 2) for i in range(m)], None),
                ("single_valid", 37, [i >= 1 for i in range(m)], None),
                ("all_pad", 53, [True] * m, None),
            ]
            forced_mb = _forced_streamk_gt3_mblocks(m)
            if forced_mb is not None:
                dyn_cases.append((f"forced_mb{forced_mb}", 71, [False] * m, forced_mb))

            mode_diffs: dict[str, int] = {
                "gdp_ser": 0,
                "gdp_a2": 0,
                "dsa_ser": 0,
                "dsa_a2": 0,
                "dsa_sh_a2": 0,
            }
            mode_notes: dict[str, list[str]] = {k: [] for k in mode_diffs}

            for cname, seed_off, pad_mask, mb_force in dyn_cases:
                torch.manual_seed(6000 + rank * 19 + seed_off * 17 + m)
                down_s.copy_(torch.randn_like(down_s) * 0.2)
                if mb_force is not None:
                    gate_s.copy_(
                        _make_gate_slices_for_mblocks(
                            m, world, rank, mb_force, bias_shared, device
                        )
                    )
                else:
                    gate_s.copy_(torch.randn_like(gate_s) * 0.2)
                wqb_s.copy_(torch.randn_like(wqb_s) * 0.2)
                x_comp.copy_(torch.randn_like(x_comp) * 0.2)
                streams.copy_(torch.randn_like(streams) * 0.2)
                is_pad.copy_(torch.tensor(pad_mask, dtype=torch.bool, device=device))

                n_valid = sum(1 for p in pad_mask if not p)
                valid_sel = slice(0, max(1, n_valid)) if valid_rows_env else slice(0, m)

                # GDP: Serial-1 vs Serial-2 (noise floor) vs A2
                dist.barrier(group=tp_group.cpu_group)
                g_gdp_ser.replay()
                torch.cuda.synchronize()
                gs_snap = (
                    d_gs.clone(),
                    g_gs.clone(),
                    mix_gs.clone(),
                    ns_gs[valid_sel].clone(),
                    o1_gs[valid_sel].clone(),
                    rout_gs.clone(),
                    lar_gs.clone(),
                )
                dist.barrier(group=tp_group.cpu_group)
                g_gdp_ser.replay()
                torch.cuda.synchronize()
                n_ss, det_ss = _diff_named_tensors(
                    list(
                        zip(
                            ("d", "g", "mix", "ns", "o1", "rout", "lar"),
                            gs_snap,
                            (d_gs, g_gs, mix_gs, ns_gs[valid_sel], o1_gs[valid_sel], rout_gs, lar_gs),
                        )
                    ),
                    valid=~is_pad,
                )
                mode_diffs["gdp_ser"] += n_ss
                if n_ss:
                    mode_notes["gdp_ser"].append(f"{cname}({','.join(det_ss)})")

                dist.barrier(group=tp_group.cpu_group)
                g_gdp_a2.replay()
                torch.cuda.synchronize()
                n_ga, det_ga = _diff_named_tensors(
                    list(
                        zip(
                            ("d", "g", "mix", "ns", "o1", "rout", "lar"),
                            gs_snap,
                            (d_ga, g_ga, mix_ga, ns_ga[valid_sel], o1_ga[valid_sel], rout_ga, lar_ga),
                        )
                    ),
                    valid=~is_pad,
                )
                mode_diffs["gdp_a2"] += n_ga
                if n_ga:
                    mode_notes["gdp_a2"].append(f"{cname}({','.join(det_ga)})")

                # DSA scored: Serial-1 vs Serial-2 (noise floor) vs A2
                dist.barrier(group=tp_group.cpu_group)
                g_dsa_ser.replay()
                torch.cuda.synchronize()
                ds_snap = (
                    d_ds.clone(),
                    g_ds.clone(),
                    wqb_ds.clone(),
                    mix_ds.clone(),
                    ns_ds[valid_sel].clone(),
                    o1_ds[valid_sel].clone(),
                    rout_ds.clone(),
                    lar_ds.clone(),
                )
                dist.barrier(group=tp_group.cpu_group)
                g_dsa_ser.replay()
                torch.cuda.synchronize()
                n_dss, det_dss = _diff_named_tensors(
                    list(
                        zip(
                            ("d", "g", "wqb", "mix", "ns", "o1", "rout", "lar"),
                            ds_snap,
                            (d_ds, g_ds, wqb_ds, mix_ds, ns_ds[valid_sel], o1_ds[valid_sel], rout_ds, lar_ds),
                        )
                    ),
                    valid=~is_pad,
                )
                mode_diffs["dsa_ser"] += n_dss
                if n_dss:
                    mode_notes["dsa_ser"].append(f"{cname}({','.join(det_dss)})")

                dist.barrier(group=tp_group.cpu_group)
                g_dsa_a2.replay()
                torch.cuda.synchronize()
                n_da, det_da = _diff_named_tensors(
                    list(
                        zip(
                            ("d", "g", "wqb", "mix", "ns", "o1", "rout", "lar"),
                            ds_snap,
                            (d_da, g_da, wqb_da, mix_da, ns_da[valid_sel], o1_da[valid_sel], rout_da, lar_da),
                        )
                    ),
                    valid=~is_pad,
                )
                mode_diffs["dsa_a2"] += n_da
                if n_da:
                    mode_notes["dsa_a2"].append(f"{cname}({','.join(det_da)})")

                # DSA short-indexer (2-AG): Serial vs A2
                dist.barrier(group=tp_group.cpu_group)
                g_dsa_sh_ser.replay()
                torch.cuda.synchronize()
                shs_snap = (
                    d_shs.clone(),
                    g_shs.clone(),
                    mix_shs.clone(),
                    ns_shs[valid_sel].clone(),
                    o1_shs[valid_sel].clone(),
                    rout_shs.clone(),
                    lar_shs.clone(),
                )
                dist.barrier(group=tp_group.cpu_group)
                g_dsa_sh_a2.replay()
                torch.cuda.synchronize()
                n_sha, det_sha = _diff_named_tensors(
                    list(
                        zip(
                            ("d", "g", "mix", "ns", "o1", "rout", "lar"),
                            shs_snap,
                            (d_sha, g_sha, mix_sha, ns_sha[valid_sel], o1_sha[valid_sel], rout_sha, lar_sha),
                        )
                    ),
                    valid=~is_pad,
                )
                mode_diffs["dsa_sh_a2"] += n_sha
                if n_sha:
                    mode_notes["dsa_sh_a2"].append(f"{cname}({','.join(det_sha)})")

            local_report = {"rank": rank, "diffs": mode_diffs, "notes": mode_notes}
            gathered: list[dict[str, object]] = [None] * world  # type: ignore[list-item]
            dist.all_gather_object(gathered, local_report, group=tp_group.cpu_group)

            for mk_key, lbl in (
                ("gdp_ser", "GDP+MoE Serial vs Serial"),
                ("gdp_a2", "GDP+MoE A2 Early-W1"),
                ("dsa_ser", "DSA+MoE Serial vs Serial"),
                ("dsa_a2", "DSA+MoE A2 Early-W1 (scored 3-AG)"),
                ("dsa_sh_a2", "DSA+MoE A2 Early-W1 (short 2-AG)"),
            ):
                if mode_diffs[mk_key] != 0:
                    all_failures.append(
                        f"rank={rank} M={m} {lbl} diffs={mode_diffs[mk_key]}B "
                        f"[{' ; '.join(mode_notes[mk_key])}]"
                    )

            # Steady-state interleaved timing across all 6 graphs
            is_pad.zero_()
            timings = _time_graphs_interleaved_us(
                {
                    "gdp_ser": g_gdp_ser,
                    "gdp_a2": g_gdp_a2,
                    "dsa_ser": g_dsa_ser,
                    "dsa_a2": g_dsa_a2,
                    "dsa_sh_ser": g_dsa_sh_ser,
                    "dsa_sh_a2": g_dsa_sh_a2,
                },
                tp_group.cpu_group,
            )
            saved_by_m[m] = {
                "gdp_a2": timings["gdp_ser"] - timings["gdp_a2"],
                "dsa_a2": timings["dsa_ser"] - timings["dsa_a2"],
                "dsa_sh_a2": timings["dsa_sh_ser"] - timings["dsa_sh_a2"],
            }
            if rank == 0:
                n_rep = len(dyn_cases)
                for lbl, b_k, m_k, d_k in (
                    ("GDP+MoE Serial vs Serial", "gdp_ser", "gdp_ser", "gdp_ser"),
                    ("GDP+MoE A2 Early-W1", "gdp_ser", "gdp_a2", "gdp_a2"),
                    ("DSA+MoE Serial vs Serial", "dsa_ser", "dsa_ser", "dsa_ser"),
                    ("DSA+MoE A2 Early-W1 (scored 3-AG)", "dsa_ser", "dsa_a2", "dsa_a2"),
                    ("DSA+MoE A2 Early-W1 (short 2-AG)", "dsa_sh_ser", "dsa_sh_a2", "dsa_sh_a2"),
                ):
                    max_d = max(int(rep["diffs"][d_k]) for rep in gathered)  # type: ignore[index]
                    tb, tm = timings[b_k], timings[m_k]
                    print(
                        f"{lbl:36s} {m:2d} | {tb:9.1f}u {tm:9.1f}u {tb - tm:+8.1f}u | "
                        f"{n_rep:7d} {max_d:10d}"
                    )
                    if max_d > 0:
                        for rep in gathered:
                            rd = int(rep["diffs"][d_k])  # type: ignore[index]
                            if rd > 0:
                                n_list = rep["notes"][d_k]  # type: ignore[index]
                                print(
                                    f"    [DIFF] rank={rep['rank']} M={m} {lbl}: "
                                    f"{rd}B :: {' ; '.join(n_list)}"
                                )

            del g_gdp_ser, g_gdp_a2, g_dsa_ser, g_dsa_a2, g_dsa_sh_ser, g_dsa_sh_a2

        if rank == 0:
            print("")
            for m_proj in (5, 6, 8, 12, 18, 24):
                if m_proj in saved_by_m:
                    s = saved_by_m[m_proj]
                    proj_scored = 24.0 * s["gdp_a2"] + 12.0 * s["dsa_a2"]
                    proj_short = 24.0 * s["gdp_a2"] + 12.0 * s["dsa_sh_a2"]
                    print(
                        f"Projected 36-MoE-layer A2 saving at M={m_proj:2d}: "
                        f"scored={proj_scored:+7.1f} us "
                        f"(24*GDP={24.0*s['gdp_a2']:+6.1f}, 12*DSA={12.0*s['dsa_a2']:+6.1f}), "
                        f"short-idx={proj_short:+7.1f} us"
                    )

        all_rank_failures: list[list[str]] = [None] * world  # type: ignore[list-item]
        dist.all_gather_object(all_rank_failures, all_failures, group=tp_group.cpu_group)
        flat_failures = [msg for sub in all_rank_failures for msg in sub]
        dist.barrier(group=tp_group.cpu_group)
        if flat_failures:
            if rank == 0:
                print(
                    f"\n[FAIL] {len(flat_failures)} failure(s) collected across "
                    f"M={list(m_list)} and all modes:"
                )
                for msg in flat_failures:
                    print(f"  - {msg}")
            destroy_model_parallel()
            destroy_distributed_environment()
            raise AssertionError(
                f"A2 Early-W1 real server-path test had {len(flat_failures)} failure(s)"
            )

        if rank == 0:
            print("\nALL 8-RANK REAL SERVER-PATH A2 EARLY-W1 TESTS PASSED!")
        destroy_model_parallel()
        destroy_distributed_environment()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--simulate-1gpu",
        action="store_true",
        help="Run single-GPU real server-path simulation without RoCE cluster",
    )
    args = parser.parse_args()
    test_default_flags_off()
    if args.simulate_1gpu:
        run_simulate_1gpu()
    else:
        run_distributed()


if __name__ == "__main__":
    main()
