#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""TP8 stock vs short DSA, one GB10 per rank, no checkpoint.

Run from the same eight-rank harness as test_tp8_decode_split_ag_mixer_overlap.py.
Keep both that file and test_tp8_short_indexer.py in the same directory.
Use real decoder dispatch, indexer, FP8 attention, split gather, Humming runner
and both wide residuals. Supply synthetic weights, down/gate shards and pages.
The intervening draft graphs exercise input preparation, hidden-state handoff and
standalone collectives, without loading the draft model or running its sampler.
"""

import os
from types import SimpleNamespace as NS

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

if __name__ == "__main__":
    os.environ.update(
        VLLM_ROCENANTE_ALLREDUCE="1",
        VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL="1",
        VLLM_ROCENANTE_WIDE_VALID_ROWS="1",
        VLLM_ROCENANTE_WIDE_TWO_SHOT="1",
        VLLM_ROCENANTE_WIDE_TWO_SHOT_MIN_BYTES=str(4 * 5632 * 2),
        VLLM_MOE_SKIP_PADDING="1",
        VLLM_MISTRAL5_INDEXER_SHORT_DECODE="1",
        VLLM_MISTRAL5_INDEXER_WQB_ROW_SPLIT="1",
        VLLM_MISTRAL5_INDEXER_KEY_SPLIT_DUAL_CG="1",
        VLLM_MISTRAL5_DECODE_SPLIT_AG_MIXER_OVERLAP="1",
        VLLM_ML5_MOE_FAST_PROCESS_INPUT="1",
        VLLM_MISTRAL5_HUMMING_PAD_N_128="1",
    )

import test_tp8_decode_split_ag_mixer_overlap as a1
import test_tp8_short_indexer as single
from vllm.config import (
    CUDAGraphMode,
    CompilationConfig,
    DeviceConfig,
    LoadConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import parallel_state as ps
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe.ml5_fast_moe_align import (
    warmup_ml5_fast_moe_align,
)
from vllm.models.kimi_k3.common.dsa_cache import (
    get_key_split_capture_mode,
    key_split_capture_mode,
)
from vllm.models.mistral.mistral_large5.nvidia import (
    all_reduce_wide_residual as wr,
    indexer,
    model,
    sparse_mqa as mqa,
    wide_residual as wide,
)
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    prepare_prefill_inputs,
)

H, L, E, W, Q = a1.HIDDEN, a1.LATENT, a1.NUM_EXPERTS, 8, a1.WQB_OUT
K, D, HEADS = single.K, single.D, single.Q_HEADS
DEV, BF, BOUND = torch.device("cuda", 0), torch.bfloat16, 524288
FULL = CUDAGraphMode.FULL
MASK = 0xFFFFFFFF


@triton.jit
def _stamp(counters, ctrl_address, out):
    # Same directly mapped host control record the RoCE kernels write. Sample
    # it on-stream before another collective can overwrite the descriptor.
    ctrl = ctrl_address.to(tl.pointer_type(tl.int32))
    tl.store(out, tl.load(counters))
    tl.store(out + 1, tl.load(ctrl, volatile=True))
    tl.store(out + 2, tl.load(ctrl + 4, volatile=True))
    tl.store(out + 3, tl.load(ctrl + 5, volatile=True))


def rand(*shape, dtype=BF, scale=0.02):
    return torch.randn(*shape, dtype=dtype, device=DEV).mul_(scale)


def module(cls):
    result = cls.__new__(cls)
    nn.Module.__init__(result)
    return result


def make_indexer(case):
    i = module(indexer.MistralLarge5Indexer)
    i._short_decode = i.use_fused_fp8 = True
    i.head_dim, i.n_heads, i.n_heads_padded = single.DIM, single.HEADS, 32
    i.weights_scale = Q**-0.5
    i.q_amax_floor = i.k_amax_floor = 1e-10
    i.k_norm = nn.LayerNorm(i.head_dim, device=DEV, dtype=BF)
    i._use_fast_q_input_norm = i._wqb_row_split = False
    i._wqb_hybrid_split = True
    i._wqb_split_max_tokens = indexer.indexer_wqb_split_max_tokens()
    i._wqb_row_start = case.rank * (Q // W)
    i._wqb_row_end = i._wqb_row_start + Q // W
    i.q_input_norm = nn.LayerNorm(H, device=DEV, dtype=BF)
    # Real can_compute_local_wqb_slice / compute_local_wqb_slice with a BF16
    # ReplicatedLinear stand-in. Only its weight and quant method are consumed.
    i.wq_b = module(indexer.ReplicatedLinear)
    i.wq_b.quant_method = indexer.UnquantizedLinearMethod.__new__(
        indexer.UnquantizedLinearMethod
    )
    i.wq_b.weight = nn.Parameter(rand(Q, H), requires_grad=False)
    wk = rand(i.head_dim + i.n_heads, H)
    i.wk_weights_proj = lambda x: (F.linear(x, wk), None)
    i.topk_tokens = K
    i.topk_indices_buffer = torch.empty(case.m, K, device=DEV, dtype=torch.int32)
    i.k_cache = NS(prefix=single.NAME, kv_cache=case.index_k)

    def score(x, q, k, weights):
        return single.sparse.sparse_attn_indexer(
            x,
            single.NAME,
            case.index_k,
            q,
            None,
            k,
            weights,
            single.DIM,
            "ue8m0",
            K,
            single.DIM,
            BOUND,
            1024,
            i.topk_indices_buffer,
            skip_k_cache_insert=True,
            use_pcp=False,
            pcp_shard_decode_requests=False,
            dense_mha_metadata_layer_name="",
            skip_topk_buffer_clear=True,
        )

    i.indexer_op = score
    return i


class Attention(mqa.MistralSparseMQAAttention):
    def __init__(self, case, idx):
        nn.Module.__init__(self)
        self.case, self.indexer = case, idx
        self.q_size = HEADS * D
        self.kv_size = self.v_size = D
        wqkv = rand(self.q_size + 2 * D, H)
        wo = rand(H, self.q_size)
        self.qkv_proj = lambda x: (F.linear(x, wqkv), None)
        self.o_proj = lambda x: (F.linear(x, wo), None)

    def forward_qkv_only(self, hidden_states):
        c = self.case
        c.owner("ag_packed3")
        assert c.op._split_ag_packs == (
            L // W // 8,
            E // W // 4,
            0 if c.short else Q // W // 8,
        )
        return super().forward_qkv_only(hidden_states)

    def forward_after_qkv(self, qkv, *args, precomputed_wqb_q=None, **kwargs):
        c = self.case
        c.owner(None)
        c.stamp(0)
        assert (precomputed_wqb_q is None) == c.short
        if not c.short:
            c.save("wqb", precomputed_wqb_q)
        c.save("qkv", qkv)
        out = super().forward_after_qkv(
            qkv, *args, precomputed_wqb_q=precomputed_wqb_q, **kwargs
        )
        c.save("mixer", out)
        return out

    def attn(self, q, k, v):
        c = self.case
        c.attention.forward(self.indexer, torch.cat((q, k, v), dim=-1), c.kv_meta)
        c.save("attention", c.attention.output)
        return c.attention.output.flatten(1)


class MoE(model.MistralLatentMoE):
    def __init__(self, case, runner):
        nn.Module.__init__(self)
        self.case, self.runner = case, runner
        self._down_gate_ready = True
        self._down_gate_tp_size = W
        self._down_gate_active_max_tokens = 32
        self.shared_experts = NS(w1=None)
        self.up = rand(H, L, scale=0.002)

    def compute_local_down_gate(self, *args):
        c = self.case
        c.owner(None)
        return c.down[c.rank], c.gate[c.rank]

    def experts(self, down, gate):
        c = self.case
        c.owner("wide_residual")
        c.save("down", down)
        c.save("gate", gate)
        return self.runner(down, gate)

    def forward(self, norm, *args, precomputed_routed_output, **kwargs):
        c = self.case
        c.owner(None)
        c.stamp(1)
        c.save("ffn_norm", norm)
        c.save("experts", precomputed_routed_output)
        latent = c.comm.all_reduce(precomputed_routed_output)
        c.stamp(2)
        c.save("latent", latent)
        # Synthetic routed up-projection and shared branch feed the real
        # fused FFN write/read, including its per-replay one/two-shot choice.
        return F.linear(latent, self.up), norm * ((c.rank + 1) / 64)


class MixerResidual(wide.WideResidualConnection):
    def write_and_read_finish(self, *args):
        out = super().write_and_read_finish(*args)
        self.case.save("mixer_residual", out[0])
        return out


def make_layer(c, runner):
    layer = module(model.MistralLarge5DecoderLayer)
    layer.fuse_wide_ar = layer._fused_gather_down_gate = True
    layer._decode_split_ag_mixer_overlap = (
        model.is_decode_split_ag_mixer_overlap_enabled()
    )
    layer._mixer_wr_split_max_tokens = model._mixer_ar_overlap_max_tokens()
    layer.routed_moe_overlap = layer._a1_schedule_overlap = None
    layer.mlp = MoE(c, runner)
    layer.attention_wide_residual = MixerResidual(3, a1.MAX_FORGET).to(DEV)
    layer.attention_wide_residual.case = c
    layer.ffn_wide_residual = wide.WideResidualConnection(3, a1.MAX_FORGET).to(DEV)
    for connection in (layer.attention_wide_residual, layer.ffn_wide_residual):
        for p in connection.parameters():
            p.normal_()
    norm = NS(weight=torch.ones(H, device=DEV, dtype=BF), variance_epsilon=a1.RMS_EPS)
    layer.post_attention_layernorm = norm
    layer.next_wide_reads = lambda: (
        wide.WideRead(layer.attention_wide_residual, norm),
    )
    idx = make_indexer(c)
    torch.manual_seed(1040 + c.rank)
    layer.self_attn = Attention(c, idx)
    return layer


def ints(values):
    return torch.tensor(values, dtype=torch.int32, device=DEV)


class Case:
    def __init__(self, m, cfg, comm, op, runner, target_buf, draft_buf):
        self.m, self.b = m, m // 6
        self.cfg, self.comm, self.op = cfg, comm, op
        self.rt = comm.raw_runtime
        self.rank = self.rt.rank
        self.outputs = {}
        self.trace = torch.empty((6, 4), device=DEV, dtype=torch.int32)
        torch.manual_seed(710 + m)
        self.down = rand(W, m, L // W)
        self.gate = rand(W, m, E // W, dtype=torch.float32)
        self.streams = rand(m, 3 * H)
        self.x = rand(m, H)
        self.pad = torch.zeros(m, device=DEV, dtype=torch.bool)
        self.hidden = target_buf[:m]
        self.draft_hidden = draft_buf[:m]
        self.last = torch.empty(self.b, device=DEV, dtype=torch.int64)
        self.step = ints([0])
        self.rejected = ints([0] * self.b)
        self.accepted = ints([6] * self.b)
        self.batch = NS(
            num_reqs=self.b,
            input_ids=ints(range(m)),
            positions=ints(range(m)).long(),
            query_start_loc=ints(range(0, m + 1, 6)),
            seq_lens=ints([6] * self.b),
            idx_mapping=ints(list(reversed(range(self.b)))),
        )
        self.next_ids = ints(range(10001, 10001 + self.b))
        self.draft = NS(
            **{
                k: torch.empty_like(getattr(self.batch, k))
                for k in ("input_ids", "positions", "query_start_loc", "seq_lens")
            }
        )
        self.init_pages()
        self.layer = make_layer(self, runner)
        self.idx = self.layer.self_attn.indexer
        self.desc = single.cg.BatchExecutionDescriptor(FULL, m, self.b, 6)
        self.manager = single.cg.ModelCudaGraphManager.__new__(
            single.cg.ModelCudaGraphManager
        )
        self.manager.is_last_pp_rank = True
        self.manager.use_aux_hidden_state_outputs = False
        self.manager.hidden_states = target_buf
        self.manager.long_ctx_graphs = {}
        self.manager.graphs, self.manager.short_ctx_graphs = {}, {}
        self.drafts = {}
        self.inputs(0)

    def init_pages(self):
        # Seven manager blocks per request. Reverse the page order to expose
        # accidental logical/physical addressing and indexer-vs-KV slot reuse.
        b, m = self.b, self.m
        blocks = 7 * b
        self.index_k = torch.zeros(
            5 * blocks + 1, 64, 132, device=DEV, dtype=torch.uint8
        )
        self.lens = ints([6] * m).view(m, 1)
        self.req = ints([i // 6 for i in range(m)])
        ids = torch.arange(blocks, 0, -1, dtype=torch.int32, device=DEV).view(b, 7)
        self.pages = torch.zeros(m, BOUND // 64, device=DEV, dtype=torch.int32)
        pages = (ids.view(b, 7, 1) - 1) * 5 + ints([1, 2, 3, 4, 5])
        self.pages[:, :35].copy_(pages.reshape(b, -1).repeat_interleave(6, dim=0))
        self.meta = single.DeepseekV32IndexerMetadata(
            seq_lens=self.lens.view(-1),
            max_seq_len=BOUND,
            slot_mapping=torch.arange(m, device=DEV),
            num_decodes=m,
            num_decode_tokens=m,
            num_prefills=0,
            num_prefill_tokens=0,
            decode=single.DeepSeekV32IndexerDecodeMetadata(
                block_table=self.pages,
                seq_lens=self.lens,
                decode_lens=ints([1] * m),
                requires_padding=False,
                schedule_metadata=self.schedule().clone(),
            ),
            prefill=None,
        )
        # Populate history with nonzero finite projected K and KV. Give the
        # cache writer a temporary full-history slot map only during setup.
        slots = self.meta.slot_mapping
        self.meta.slot_mapping = torch.arange(64, (5 * blocks + 1) * 64, device=DEV)
        with set_forward_context({single.NAME: self.meta}, self.cfg):
            single.indexer._ml5_indexer_k_norm_cache_write(
                rand(blocks * 320, 128),
                torch.ones(128, device=DEV, dtype=BF),
                torch.zeros(128, device=DEV, dtype=BF),
                1e-5,
                self.index_k,
                single.NAME,
            )
        self.meta.slot_mapping = slots
        kv = torch.zeros(
            blocks + 1,
            single.KV_STRIDE,
            mqa.FP8_ROW_BYTES,
            device=DEV,
            dtype=torch.uint8,
        )
        mqa.write_fp8_rows(
            rand(blocks * 320, D),
            rand(blocks * 320, D),
            kv[:, :320],
            torch.arange(320, (blocks + 1) * 320, device=DEV),
        )
        self.attention = single.Attention(m, kv)
        table = torch.zeros(b, (BOUND + 319) // 320, device=DEV, dtype=torch.int32)
        table[:, :7].copy_(ids)
        self.kv_meta = mqa.SparseMQAMetadata(
            num_actual_tokens=m,
            block_table=table,
            slot_mapping=slots.clone(),
            token_to_req=self.req,
            num_fp8_tokens=m,
        )

    def schedule(self):
        return single.get_paged_mqa_logits_metadata(self.lens, 64, single.get_num_sms())

    def inputs(self, step):
        # Rank-identical source arrays give an independent oracle for every
        # peer's slice, including interior masked rows and a zero-filled tail.
        torch.manual_seed(17000 + self.m * 61 + step)
        for x in (self.down, self.gate, self.x, self.streams):
            x.normal_(0, 0.2)
        ends = (25, 321, 884, 2048, 27, 323, 887, 2047)
        live = [6 - (0, 3, 2, 1, 3, 0, 1, 2)[(step + 3 * j) % 8] for j in range(self.b)]
        self.rows = self.m - 6 + live[-1]
        self.accepted.copy_(ints([1 + (step + j) % n for j, n in enumerate(live)]))
        self.rejected.copy_(6 - self.accepted)
        self.pad.copy_((ints(range(self.m)) % 6) >= ints(live).repeat_interleave(6))
        self.batch.seq_lens.copy_(ints([ends[(step + j) % 8] for j in range(self.b)]))
        self.batch.input_ids.copy_(ints(range(self.m)) + 100 * step)
        self.lens[:, 0].copy_(
            self.batch.seq_lens.repeat_interleave(6) - 5 + ints(range(self.m)) % 6
        )
        p = self.lens[:, 0].long() - 1
        self.batch.positions.copy_(p)
        self.meta.slot_mapping.copy_(
            self.pages[torch.arange(self.m, device=DEV), p // 64].long() * 64 + p % 64
        )
        self.kv_meta.slot_mapping.copy_(
            self.kv_meta.block_table[self.req.long(), p // 320].long() * 320 + p % 320
        )
        self.meta.decode.schedule_metadata.copy_(self.schedule())

    def owner(self, kind):
        # This is Python launch/capture state. Device epochs below are checked
        # on every replay because the Python reservation does not run then.
        assert self.op._split_in_flight == kind
        assert self.rt._split_owner is (self.op if kind else None)
        if kind:
            assert self.op._split_is_padding_ptr == self.pad.data_ptr()

    def stamp(self, stage):
        _stamp[(1,)](
            self.rt._counters, self.rt._ctrl_base, self.trace[stage], num_warps=1
        )

    def save(self, name, x):
        if name not in self.outputs:
            assert not torch.cuda.is_current_stream_capturing()
            self.outputs[name] = torch.empty_like(x)
        self.outputs[name].copy_(x)

    def target(self):
        result, ((hidden, _),) = self.layer(
            self.batch.positions, self.streams, ((self.x, self.x), (self.x, self.x))
        )
        self.stamp(3)
        self.save("residual", result)
        self.hidden.copy_(hidden)

    def prepare(self):
        prepare_prefill_inputs(
            self.last,
            self.step,
            self.draft,
            self.batch,
            self.accepted,
            self.rejected,
            self.next_ids,
            self.next_ids,
            self.b,
        )
        self.draft_hidden.copy_(self.hidden)

    def draft_body(self, short):
        self.owner(None)
        sel = self.draft_hidden.index_select(0, self.last)
        self.save("selected", sel)
        if not short:
            shard = sel[:, self.rank * 128 : (self.rank + 1) * 128].contiguous()
            self.save("draft_ag", self.comm.all_gather(shard, dim=-1))
        self.stamp(4)
        self.save("draft_ar", self.comm.all_reduce(sel))
        self.stamp(5)

    def capture(self, pool, stream):
        for variant in ("stock", "scored", "short", "draft", "draft_short"):
            draft = variant.startswith("draft")
            self.short = variant.endswith("short")
            self.idx._short_decode = variant != "stock"
            mode = "short" if self.short else "replicated"
            graph = torch.cuda.CUDAGraph()

            def body():
                if draft:
                    self.draft_body(self.short)
                else:
                    self.target()

            with (
                key_split_capture_mode(mode),
                set_forward_context(
                    {single.NAME: self.meta},
                    self.cfg,
                    cudagraph_runtime_mode=FULL,
                    is_padding=self.pad,
                ),
            ):
                if draft:
                    self.prepare()
                body()
                self.owner(None)
                torch.cuda.synchronize()
                with (
                    torch.cuda.stream(stream),
                    self.comm.capture(stream),
                    torch.cuda.graph(graph, pool=pool, stream=stream),
                ):
                    body()
                self.owner(None)
            assert get_key_split_capture_mode() is None
            if draft:
                self.drafts[self.short] = graph
            elif self.short:
                self.manager.short_ctx_graphs[self.desc] = graph
            elif variant == "stock":
                self.stock = graph
            else:
                self.manager.graphs[self.desc] = graph

    def replay(self, kind, draft_short):
        # No synchronization or host inspection between any of the replays.
        # Both graph families use one output buffer. Poison tap destinations
        # so a missed store cannot pass by retaining the preceding result.
        self.trace.fill_(-1)
        for buf in (*self.outputs.values(), self.hidden, self.draft_hidden):
            buf.view(torch.uint8).fill_(0xA5)
        self.draft.input_ids.fill_(-1)
        self.draft.positions.fill_(-1)
        if kind == "stock":
            self.stock.replay()
        else:
            returned = self.manager.run_fullgraph(
                self.desc,
                seq_lens_cpu_upper_bound=torch.tensor([2048])
                if kind == "short"
                else None,
            )
            assert (
                returned.shape == self.hidden.shape
                and returned.data_ptr() == self.hidden.data_ptr()
            )
        self.prepare()
        before = self.hidden.clone()
        self.drafts[draft_short].replay()
        snap = dict(
            self.outputs,
            before=before,
            hidden=self.hidden,
            mtp=self.draft_hidden,
            indices=self.idx.topk_indices_buffer,
            last=self.last,
            pos=self.draft.positions,
            ids=self.draft.input_ids,
            lens=self.draft.seq_lens,
            trace=self.trace,
        )
        return {k: v.clone() for k, v in snap.items()}

    def oracle(self):
        expected = {}
        for key, x in (("down", self.down), ("gate", self.gate)):
            expected[key] = x.transpose(0, 1).reshape(self.m, -1).contiguous()
        q = self.idx.q_input_norm(self.x)
        expected["wqb"] = torch.cat(
            [F.linear(q, w) for w in self.idx.wq_b.weight.chunk(W, dim=0)], dim=1
        )
        for x in expected.values():
            x[self.rows :].zero_()
        last = self.batch.query_start_loc[1:].long() - self.rejected - 1
        ids = self.batch.input_ids.roll(-1)
        ids[last] = self.next_ids[self.batch.idx_mapping.long()]
        kept = torch.arange(self.m, device=DEV) <= last.repeat_interleave(6)
        expected.update(
            ids=ids.masked_fill(~kept, -1),
            pos=self.batch.positions.masked_fill(~kept, -1),
            last=last,
            lens=self.batch.seq_lens,
            indices=torch.arange(K, device=DEV, dtype=torch.int32)
            .expand(self.m, -1)
            .masked_fill(torch.arange(K, device=DEV) >= self.lens, -1),
        )
        return expected


def trace_expected(seq, slots, m, rows, short, draft_short):
    history = []

    def ring(nbytes):
        nonlocal seq
        seq = (seq + 1) & MASK
        slots[seq & 1] = nbytes

    def record():
        history.append([seq, seq, *slots])

    ring(rows * (2 * L + 4 * E + (0 if short else 2 * Q)) // W)
    record()
    ring(rows * H * 2)
    record()
    ring(m * L * 2)
    record()
    if rows >= 4:
        ring((rows * H * 2 // W) | 4)
        ring(rows * H * 2 // W)
    else:
        ring(rows * H * 2)
    record()
    if not draft_short:
        ring((m // 6) * 128 * 2)
    record()
    ring((m // 6) * H * 2)
    record()
    return seq, history


def run_case(c, step, group):
    c.inputs(step)
    expected = c.oracle()
    torch.cuda.synchronize()
    rt = c.rt
    rt.check_health()
    seq = int(rt._counters[0]) & MASK
    slots = [int(rt._ctrl_np[i]) & MASK for i in (4, 5)]
    # Alternate replay order and draft payload. Compare stock/stock too, to
    # distinguish intrinsic nondeterminism from changes introduced by SH.
    order = [
        ("stock", False),
        ("short", True),
        ("scored", False),
        ("short", False),
        ("stock", True),
    ]
    if step % 2:
        order.reverse()
    dist.barrier(group=group)
    results = [c.replay(kind, draft) for kind, draft in order]
    torch.cuda.synchronize()
    rt.check_health()
    c.owner(None)
    errors = []
    live = ~c.pad
    for (kind, draft), got in zip(order, results):
        label = f"rank={c.rank} M={c.m} step={step} {kind} draft_short={draft}"
        seq, trace = trace_expected(seq, slots, c.m, c.rows, kind == "short", draft)
        actual = (got["trace"].long() & MASK).tolist()
        for stage, (a, b) in enumerate(zip(actual, trace)):
            if a != b:
                errors.append(
                    f"{label} stage {stage}: epoch/ctrl/slots {a} expected {b}"
                )
                break

        def check(name, want, valid=False):
            value = got[name]
            if valid:
                value, want = value[live], want[live]
            diff = value.contiguous().view(torch.uint8) != want.contiguous().view(
                torch.uint8
            )
            if diff.any().item():
                errors.append(
                    f"{label} {name}: {diff.sum().item()} unequal bytes, first {diff.nonzero()[0].tolist()}"
                )

        for k, v in expected.items():
            if k != "wqb" or kind != "short":
                check(k, v)
        check("hidden", got["before"])
        check("mtp", got["before"])
        selected = got["before"].index_select(0, expected["last"])
        check("selected", selected)
        if not draft:
            check("draft_ag", selected[:, :Q])
        for k in (
            "qkv",
            "attention",
            "mixer",
            "mixer_residual",
            "ffn_norm",
            "experts",
            "latent",
            "residual",
            "hidden",
            "selected",
            "draft_ar",
        ):
            check(k, results[0][k], valid=got[k].shape[0] == c.m)
        if (
            not torch.isfinite(got["hidden"][live]).all().item()
            or not selected.any().item()
        ):
            errors.append(f"{label} nonfinite or empty result")
    end = [
        int(rt._counters[0]) & MASK,
        int(rt._ctrl_np[0]) & MASK,
        int(rt._ctrl_np[4]),
        int(rt._ctrl_np[5]),
    ]
    if (
        end != [seq, seq, *slots]
        or int(rt._counters[-1])
        or c.op._sync_words.any().item()
    ):
        errors.append(f"{label} final state {end}, expected {[seq, seq, *slots]}")
    failures = [None] * W
    dist.all_gather_object(failures, errors[:5], group=group)
    if any(failures):
        raise AssertionError(
            "\n".join(msg for rank_errors in failures for msg in rank_errors)
        )


def exercise(cfg, group):
    comm = group.device_communicator.roce_ar_comm
    assert comm is not None and not comm.disabled
    single.init_workspace_manager(DEV)
    warmup_ml5_fast_moe_align()
    assert wr.warmup_fused_allreduce_wide_residual(
        hidden_size=H, num_streams=3, has_mxfp8=True
    )
    op = wr._get_or_create_workspace(H, 3)
    assert isinstance(op, a1.RoceWideResidual) and op._rt is comm.raw_runtime
    op.prepare_twoshot()
    rank = op._rt.rank
    torch.manual_seed(777)
    _, runner, _, _ = a1._build_real_a1_server_layer(
        device=DEV,
        bias=rand(E, dtype=torch.float32, scale=0.1),
        w_gdp_out=rand(H, Q),
        layer_name="model.layers.2.mlp.experts",
        seed=123 + rank,
    )
    pool, stream = torch.cuda.graph_pool_handle(), torch.cuda.Stream(device=DEV)
    # Match ModelCudaGraphManager and TargetDependentARSpeculator: persistent
    # target and draft output addresses shared across the different widths.
    target_buf = torch.empty(24, H, device=DEV, dtype=BF)
    draft_buf = torch.empty_like(target_buf)
    cases = [Case(m, cfg, comm, op, runner, target_buf, draft_buf) for m in (24, 12, 6)]
    for c in cases:
        # Compile Humming for each width before any split epoch is in flight.
        with set_forward_context({single.NAME: c.meta}, cfg, is_padding=c.pad):
            runner(
                torch.zeros(c.m, L, device=DEV, dtype=BF),
                torch.zeros(c.m, E, device=DEV, dtype=torch.float32),
            )
    torch.cuda.synchronize()
    dist.barrier(group=group.cpu_group)
    for c in cases:
        if rank == 0:
            print(f"Capturing shared-pool target and draft graphs M={c.m}", flush=True)
        c.capture(pool, stream)
    for step in range(8):
        for c in cases if step % 2 else reversed(cases):
            run_case(c, step, group.cpu_group)
        if rank == 0:
            print(f"PASS step {step} M=6,12,24 stock/scored/short + draft", flush=True)
    if rank == 0:
        print(
            "PASS TP8: 120 target and 120 draft replays per rank, 0 unequal bytes, "
            "all device epochs and both slot descriptors matched"
        )


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    addr, port = os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"])
    assert world == W
    torch.cuda.set_device(0)
    cfg = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=world,
            nnodes=world,
            node_rank=rank,
            master_addr=addr,
            master_port=port,
            distributed_executor_backend="mp",
        ),
        device_config=DeviceConfig(device="cuda"),
        load_config=LoadConfig(),
        compilation_config=CompilationConfig(custom_ops=["all"]),
    )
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
            with torch.no_grad():
                exercise(cfg, ps.get_tp_group())
        finally:
            ps.destroy_model_parallel()
            ps.destroy_distributed_environment()


if __name__ == "__main__":
    main()
