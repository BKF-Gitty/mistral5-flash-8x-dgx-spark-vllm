#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One GB10, overlaid server image, model directory mounted as for serving.

python3 tests/test_tp8_short_indexer_graph.py [path-to-model-config-directory]

No checkpoint tensors. Capture stock, then flag-on with BOTH full variants.
Replay the old PIECEWISE fill into scratch to expose bad rows on a fixed build.
Optional TP8 run uses RANK/WORLD_SIZE/MASTER_ADDR/MASTER_PORT, one GPU per node.
"""

import hashlib
import os
import sys

import numpy as np
import torch
from torch import nn

if __name__ == "__main__":
    os.environ.update(
        VLLM_USE_BREAKABLE_CUDAGRAPH="1",
        VLLM_MISTRAL5_INDEXER_SHORT_DECODE="1",
        VLLM_MISTRAL5_INDEXER_PREFILL_OPT="1",
        VLLM_MISTRAL5_PREFILL_SHORT_OPT="1",
        VLLM_MISTRAL5_INDEXER_KEY_SPLIT="1",
        VLLM_MISTRAL5_INDEXER_KEY_SPLIT_DUAL_CG="1",
        VLLM_MISTRAL5_INDEXER_KEY_SPLIT_BLOCK_INTERLEAVE="1",
        VLLM_MISTRAL5_GDP_FLA_CHECKPOINTS="1",
        VLLM_MISTRAL5_GLUE_FUSION="1",
    )

from vllm.config import CUDAGraphMode as Mode, set_current_vllm_config
from vllm.distributed import parallel_state as ps
from vllm.engine.arg_utils import EngineArgs
from vllm.forward_context import (
    BatchDescriptor,
    get_forward_context,
    set_forward_context,
)
from vllm.models.kimi_k3.common.dsa_cache import get_key_split_capture_mode
from vllm.models.mistral.mistral_large5.nvidia import short_indexer
from vllm.models.mistral.mistral_large5.nvidia.gdp import MistralGDPAttention
from vllm.models.mistral.mistral_large5.nvidia.model import MistralLarge5HybridState
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
    MistralSparseMQAAttention,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backends.utils import record_kv_cache_layout
from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder
from vllm.v1.core.kv_cache_planning import get_kv_cache_groups_from_builder
from vllm.v1.worker.gpu import attn_utils as au
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.workspace import init_workspace_manager

DEV = torch.device("cuda:0")
MODEL = "/models/NemoChonk-Flash-422B-A24B-Preview"
B, WIDTH = 8, 6


class Mixers(nn.Module, MistralLarge5HybridState):
    def __init__(self, cfg):
        super().__init__()
        text = cfg.model_config.hf_text_config
        rows = cfg.scheduler_config.max_num_batched_tokens
        self.keys = torch.empty(rows, text.index_topk, dtype=torch.int32)
        self.gdp = MistralGDPAttention(
            vllm_config=cfg, prefix="model.layers.0.self_attn"
        )
        self.dsa = MistralSparseMQAAttention(
            vllm_config=cfg,
            config=text,
            has_indexer=True,
            topk_indices_buffer=self.keys,
            prefix="model.layers.1.self_attn",
        )
        for name, p in self.named_parameters():
            if p.ndim == 1 and name.endswith("weight"):
                p.fill_(1)
            else:
                p.normal_(0, 0.012)
        self.x = torch.randn(24, text.hidden_size)
        self.gdp_out = torch.empty_like(self.x)
        self.before = torch.empty_like(self.keys[:24])
        self.shadow = torch.empty_like(self.before)
        self.seen = torch.empty(B, WIDTH + 2, dtype=torch.int32)
        self.dsa.indexer.indexer_op.register_forward_hook(self.after_score)
        self.head = torch.randn(128, text.hidden_size)

    def after_score(self, op, args, result):
        fc = get_forward_context()
        if fc.cudagraph_runtime_mode == Mode.PIECEWISE:
            n = args[0].shape[0]
            self.before[:n].copy_(self.keys[:n])
            self.shadow[:n].copy_(self.keys[:n])
            md = fc.attn_metadata[self.dsa.indexer.k_cache.prefix]
            lens = short_indexer.row_lengths(md, n)
            if self.dsa.indexer._short_decode and lens is not None:
                print(f"PW M={n} capture eligible for old fill")
                short_indexer.causal_indices(lens, self.shadow[:n], None)

    def forward(self, positions, **kwargs):
        n = positions.shape[0]
        fc = get_forward_context()
        if fc.cudagraph_runtime_mode == Mode.FULL:
            gdn = fc.attn_metadata[self.gdp.prefix]
            b = n // WIDTH
            self.seen[:b, :WIDTH].copy_(gdn.spec_state_indices_tensor[:b, :WIDTH])
            self.seen[:b, WIDTH].copy_(gdn.num_accepted_tokens[:b])
            self.seen[:b, -1].fill_(int(get_key_split_capture_mode() == "short"))
        x = self.x[:n]
        g = self.gdp(positions, x, x)
        self.gdp_out[:n].copy_(g)
        return self.dsa(x + g)


def digest(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy()).digest()


def exercise(cfg, model):
    cc = cfg.compilation_config
    current_platform.update_block_size_for_backend(cfg)
    builder = get_kv_cache_config_builder(cfg)
    groups = get_kv_cache_groups_from_builder(
        builder, cfg, au.get_kv_cache_layer_configs(cfg)
    )
    # Group pages come from one physical pool. GDP needs a slot per
    # speculative position. These short prompts fit in one attention block.
    spans = [WIDTH if model.gdp.prefix in g.kv_cache_specs else 1 for g in groups]
    kv = builder.get_kv_cache_config_from_groups(
        cfg, groups, num_blocks=1 + B * sum(spans)
    )
    cfg.cache_config.num_gpu_blocks = kv.num_blocks
    attn, _, sizes = au.init_attn_backend(kv, cfg, DEV)
    rows = cfg.scheduler_config.max_num_batched_tokens
    tables = BlockTables(
        [g.block_size for g in groups],
        B,
        rows,
        [g.block_table_width(cfg, cfg.model_config.max_model_len) for g in groups],
        DEV,
        slot_mapping_enabled=[g.uses_slot_mapping for g in groups],
        dcp_sharded=[g.dcp_sharded for g in groups],
    )
    au.init_kv_cache(
        cc.static_forward_context,
        kv,
        DEV,
        sizes,
        cfg,
        block_tables=tables,
        attn_groups=(g for row in attn for g in row),
    )
    idx = model.dsa.indexer
    assert idx._short_decode and model.dsa.attn.impl.is_fp8
    conv, ssm = model.gdp.kv_cache
    caches = dict(
        conv=conv, ssm=ssm, index_k=idx.k_cache.kv_cache, kv=model.dsa.attn.kv_cache
    )
    state = MambaHybridModelState(cfg, model, None, DEV)
    state.dummy_inputs_embeds = lambda n: None
    state.initialize_kv_cache(kv, tables)
    assert state.prefix_caching and state.num_speculative_tokens == WIDTH - 1
    buf = InputBuffers(B, rows, DEV)
    page = 1
    for i in range(B):
        blocks = []
        for span in spans:
            blocks.append(list(range(page, page + span)))
            page += span
        tables.append_block_ids(i, tuple(blocks), True)
    tables.apply_staged_writes()
    reference = {}
    failures = []

    def step(slots, width, prefill=False, force_regular=False):
        n, m = len(slots), len(slots) * width
        desc = manager.dispatch(n, m, None if prefill else width, 0)
        assert desc.cg_mode == (Mode.PIECEWISE if prefill else Mode.FULL), desc
        padded = desc.num_tokens
        b = InputBatch.make_dummy(n, m, buf, is_padding=False)
        b.idx_mapping_np[:] = slots
        b.idx_mapping.copy_(torch.from_numpy(b.idx_mapping_np))
        b.num_reqs_after_padding = nr = desc.num_reqs or n
        b.num_tokens_after_padding = padded
        b.query_start_loc = buf.query_start_loc[: nr + 1]
        b.query_start_loc_np = np.pad(
            b.query_start_loc_np, (0, nr - n), constant_values=m
        )
        b.seq_lens = buf.seq_lens[:nr]
        b.positions = buf.positions[:padded]
        b.is_padding = buf.is_padding[:padded]
        b.is_padding[m:].fill_(True)
        if prefill:
            b.has_prefill = True
            b.is_prefilling_np.fill(True)
            b.prefill_len_np.fill(width)
            b.decode_graph_eligible = False
        else:
            b.num_draft_tokens_per_req = np.full(n, width - 1, np.int32)
            b.num_draft_tokens = n * (width - 1)
        prefix = computed[slots]
        b.num_computed_tokens_np[:] = prefix
        lens = torch.from_numpy(np.pad(prefix + width, (0, nr - n)))
        b.seq_lens_cpu_upper_bound = lens
        b.seq_lens.copy_(lens)
        pos = (prefix[:, None] + np.arange(width)).reshape(-1)
        b.positions[:m].copy_(torch.from_numpy(pos))
        done = torch.from_numpy(computed).to(DEV)
        bt = tables.gather_block_tables(b.idx_mapping, nr, num_computed_tokens=done)
        sm = tables.compute_slot_mappings(
            b.idx_mapping, b.query_start_loc, b.positions, padded
        )
        state.preprocess_state(b, bt, kv, done)
        meta = state.prepare_attn(b, desc.cg_mode, bt, sm, attn, kv)
        model.keys[:padded].fill_(-9)
        model.seen.fill_(-9)
        model.before.fill_(-9)
        model.shadow.fill_(-9)
        if prefill:
            with set_forward_context(
                meta,
                cfg,
                num_tokens=padded,
                cudagraph_runtime_mode=desc.cg_mode,
                batch_descriptor=BatchDescriptor(num_tokens=padded),
                slot_mapping=au.build_slot_mappings_by_layer(sm, kv),
                is_padding=b.is_padding,
            ):
                h = manager.run_pw_graph(
                    model,
                    dict(
                        positions=b.positions,
                        input_ids=buf.input_ids[:padded],
                        inputs_embeds=None,
                        intermediate_tensors=None,
                    ),
                )
        else:
            assert (desc in manager.short_ctx_graphs) == enabled
            h = manager.run_fullgraph(
                desc, seq_lens_cpu_upper_bound=None if force_regular else lens
            )
        h = h[:m]
        label = f"{desc.cg_mode.name} M={m}/{padded} slots={slots} prefix={prefix.tolist()} regular={force_regular}"
        if prefill:
            if not torch.equal(model.before[:m], model.keys[:m]):
                failures.append(f"{label} overwritten after score")
            if enabled:
                before, shadow = (
                    t[:m].cpu().numpy() for t in (model.before, model.shadow)
                )
                bad = np.any(np.sort(before) != np.sort(shadow), axis=1)
                print(
                    f"{label} old fill changed sets in {bad.sum()}/{m} rows, "
                    f"live counts={(before >= 0).sum(1)} old counts={(shadow >= 0).sum(1)}",
                    flush=True,
                )
        else:
            gdn = meta[model.gdp.prefix]
            assert torch.equal(
                model.seen[:n, :WIDTH], gdn.spec_state_indices_tensor[:n, :WIDTH]
            ), label
            assert torch.equal(model.seen[:n, WIDTH], gdn.num_accepted_tokens[:n]), (
                label
            )
            assert (model.seen[:n, -1] == int(enabled and not force_regular)).all(), (
                label
            )
        assert torch.isfinite(h).all() and h.count_nonzero(), label
        got = model.keys[:m].cpu().numpy()
        for row, last in enumerate(pos):
            keys = np.sort(got[row][got[row] >= 0])
            if not np.array_equal(keys, np.arange(last + 1)):
                failures.append(
                    f"flag={enabled} {label} row={row} expected={last + 1} got={len(keys)} keys={keys[:32]}"
                )
                break
        values = dict(caches, gdp=model.gdp_out[:m], hidden=h, logits=h @ model.head.T)
        snap = {k: digest(v) for k, v in values.items()}
        if not enabled:
            reference[label] = snap
        else:
            expected = reference.pop(label)
            diff = [k for k in snap if snap[k] != expected[k]]
            if diff:
                failures.append(f"{label} changed={diff}")
        accepted = (
            np.arange(1, n + 1, dtype=np.int32) if not prefill else np.ones(n, np.int32)
        )
        computed[slots] += width if prefill else accepted
        state.postprocess_state(
            b.idx_mapping,
            torch.from_numpy(accepted).to(DEV),
            torch.from_numpy(computed).to(DEV),
        )

    managers = []
    for enabled in (False, True):
        os.environ[short_indexer.ENV_SHORT_INDEXER] = str(int(enabled))
        idx._short_decode = enabled
        manager = ModelCudaGraphManager(cfg, DEV, Mode.FULL_AND_PIECEWISE, {WIDTH: 4})
        assert manager.use_breakable_cg
        for cache in caches.values():
            cache.zero_()
        manager.capture(model, state, buf, None, tables, attn, kv)
        print(
            f"flag={enabled} full={len(manager.graphs)} short={len(manager.short_ctx_graphs)} split={len(manager.long_ctx_graphs)}"
        )
        if cfg.parallel_config.tensor_parallel_size > 1:
            assert manager.long_ctx_graphs
        # Warmups may write the null block. Check for additional GDP state
        # changes elsewhere before resetting the caches for live requests.
        for name, t in (("conv", conv), ("ssm", ssm)):
            if not enabled:
                reference[name] = digest(t[1:])
            elif digest(t[1:]) != reference.pop(name):
                failures.append(f"capture changed non-null {name} blocks")
        for cache in caches.values():
            cache.zero_()
        computed = np.zeros(B, np.int32)
        state._mamba_state_idx_gpu.fill_(-1)
        state.num_accepted_tokens_gpu.fill_(1)
        for slot, length in enumerate((14, 1, 8, 19, 5, 12, 16, 20)):
            step([slot], length, prefill=True)
            if slot == 0:
                step([0], WIDTH)
        step([2, 1], WIDTH)
        step([3, 0, 2], WIDTH, force_regular=True)
        step([2, 3, 0], WIDTH)
        step([1, 7, 4, 3], WIDTH)
        step([7, 1, 3, 4], WIDTH, force_regular=True)
        torch.cuda.synchronize()
        managers.append(manager)  # both share one graph pool: keep it in use
    for manager in managers:
        manager.release_graphs()
    assert not reference
    assert not failures, "\n" + "\n".join(failures)
    print(
        "PASS PIECEWISE prefill and FULL regular/short GDP+DSA, keys, state, caches, hidden and logits"
    )


@torch.inference_mode()
def main():
    torch.cuda.set_device(0)
    torch.manual_seed(71)
    world, rank = int(os.getenv("WORLD_SIZE", "1")), int(os.getenv("RANK", "0"))
    addr, port = (
        os.getenv("MASTER_ADDR", "127.0.0.1"),
        int(os.getenv("MASTER_PORT", "29873")),
    )
    cfg = EngineArgs(
        model=sys.argv[1] if len(sys.argv) > 1 else MODEL,
        tokenizer_mode="mistral",
        config_format="mistral",
        load_format="mistral",
        max_num_seqs=B,
        tensor_parallel_size=world,
        nnodes=world,
        node_rank=rank,
        master_addr=addr,
        master_port=port,
        distributed_executor_backend="mp",
        max_model_len=524288,
        speculative_config={"method": "mtp", "num_speculative_tokens": 5},
        enable_prefix_caching=True,
    ).create_engine_config()
    cfg.quant_config = None
    # The engine core resolves this once; the live server logs BLHNC.
    record_kv_cache_layout(cfg.cache_config, "BLHNC")
    cfg.kernel_config.enable_jit_warmup = False
    cc = cfg.compilation_config
    cc.prefill_cudagraph_capture_token_sizes = [1, 2, 3, 4, 5, 6, 8, 12, 16, 24]
    cc.decode_cudagraph_capture_request_sizes = [1, 2, 4]
    with set_current_vllm_config(cfg):
        ps.init_distributed_environment(
            world_size=world,
            rank=rank,
            distributed_init_method=f"tcp://{addr}:{port}",
            local_rank=0,
            backend="nccl",
        )
        ps.initialize_model_parallel(tensor_model_parallel_size=world)
        try:
            init_workspace_manager(DEV)
            torch.set_default_dtype(torch.bfloat16)
            with torch.device(DEV):
                model = Mixers(cfg)
            exercise(cfg, model)
        finally:
            ps.destroy_model_parallel()
            ps.destroy_distributed_environment()


if __name__ == "__main__":
    main()
