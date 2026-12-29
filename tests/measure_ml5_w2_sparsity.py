#!/usr/bin/env python3
"""Exact activation zero-share counter & analyzer for Mistral 5 Flash w2 layers
(routed MoE w2, shared_experts w2, dense FFN w2, and MTP MoE w2) across
English prose, Arabic, and JSON workloads.

Modes:
  1. ``serve-driver`` (real 8-Spark live eager model):
       Start vLLM with ``VLLM_MISTRAL5_W2_SPARSITY_DIR=/tmp/w2_sparsity`` and
       ``--enforce-eager``, then run:
         python3 tests/measure_ml5_w2_sparsity.py --mode serve-driver \\
             --url http://10.0.0.1:8895 --sparsity-dir /tmp/w2_sparsity
  2. ``summarize`` (format any saved ``rank0_summary.json``):
       python3 tests/measure_ml5_w2_sparsity.py --mode summarize \\
           --sparsity-dir /tmp/w2_sparsity
  3. ``checkpoint`` (1-GPU real checkpoint weights + optional recorded activations):
       python3 tests/measure_ml5_w2_sparsity.py --mode checkpoint \\
           --checkpoint-dir /models/ml5 [--activations /path/to/acts.pt]
  4. ``self-test`` (local CPU/GPU unit test of the sparsity counter & report):
       python3 tests/measure_ml5_w2_sparsity.py --mode self-test
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OVERLAY_ROOT = REPO_ROOT / "overlay"
if str(OVERLAY_ROOT) not in sys.path:
    sys.path.insert(0, str(OVERLAY_ROOT))


def _load_domain_prompts() -> list[tuple[str, str]]:
    """Return (tag, prompt_text) for English prose, Arabic, and JSON extraction."""
    kl_dir = REPO_ROOT / "bench" / "kl-corpus"
    en_doc = (kl_dir / "en-finance-lease.txt").read_text()[:2400] if (kl_dir / "en-finance-lease.txt").is_file() else (
        "Commercial Lease Agreement for Unit 4B, Harbour Warehouse. Deposit: 73,400 EUR. "
        "Lease expires 30 June 2031. Arbitration seat: Geneva."
    )
    ar_doc = (kl_dir / "ar-finance-legal.txt").read_text()[:2400] if (kl_dir / "ar-finance-legal.txt").is_file() else (
        "عقد إيجار تجاري للمستودع رقم 4B بمبلغ تأمين 73400 يورو ينتهي في 30 يونيو 2031."
    )
    return [
        (
            "english",
            "Write a clear, detailed 250-word plain-English analysis of the economic "
            "and operational risks faced by a commercial tenant signing a five-year "
            "warehouse lease with fixed annual escalations and cross-border arbitration.",
        ),
        (
            "arabic",
            ar_doc
            + "\n\nاشرح باللغة العربية الفصحى أهم الالتزامات والمخاطر القانونية والمالية "
            "المترتبة على الطرفين في هذا النص في حوالي 220 كلمة.",
        ),
        (
            "json",
            en_doc
            + "\n\nExtract all key terms from this agreement as a single valid JSON object "
            "with fields: parties, property, deposit, rent_schedule, expiry_date, "
            "arbitration_seat, obligations (list), and risks (list). Output JSON only.",
        ),
    ]


def _send_chat_completion(
    base_url: str, model: str, prompt: str, max_tokens: int
) -> tuple[int, int]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": "low",
    }
    req = urllib.request.Request(
        url,
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    usage = data.get("usage", {})
    return int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))


def _layer_sort_key(layer_name: str) -> tuple[int, int, str]:
    m = re.search(r"layers\.(\d+)", layer_name)
    is_mtp = 1 if ("mtp" in layer_name.lower() or "draft" in layer_name.lower()) else 0
    idx = int(m.group(1)) if m else 9999
    return (is_mtp, idx, layer_name)


def print_sparsity_report(snapshot: dict) -> None:
    tags = snapshot.get("tags", {})
    if not tags:
        print("No sparsity records found.")
        return

    print(
        f"\n=== Mistral 5 Flash w2 Exact-Zero Sparsity Report "
        f"(rank={snapshot.get('rank', 0)}, max_M={snapshot.get('max_m', 8)}) ==="
    )

    for kind in ("routed_w2", "shared_w2", "dense_w2"):
        # Aggregate per-domain summary + per-layer matrix
        domain_names = [t for t in ("english", "arabic", "json") if t in tags] + [
            t for t in sorted(tags) if t not in ("english", "arabic", "json")
        ]
        layers_seen: dict[str, dict[str, dict]] = {}
        for dom in domain_names:
            for rec in tags[dom]:
                if rec["kind"] != kind:
                    continue
                layers_seen.setdefault(rec["layer"], {})[dom] = rec
        if not layers_seen:
            continue

        print(f"\n--- {kind.upper()} ({len(layers_seen)} layers) ---")
        hdr = f"{'Layer':<30}"
        for dom in domain_names:
            hdr += f" | {dom + ' 1-tok':>12} {dom + ' union':>12}"
            if kind == "routed_w2":
                hdr += f" {'kb32%':>6} {'uniqE':>5}"
        print(hdr)
        print("-" * len(hdr))

        totals = {
            dom: {
                "sz": 0,
                "se": 0,
                "uz": 0,
                "ue": 0,
                "kb_nz": 0,
                "kb_tot": 0,
                "ue_sum": 0,
                "calls": 0,
            }
            for dom in domain_names
        }
        for layer in sorted(layers_seen, key=_layer_sort_key):
            row = f"{layer:<30}"
            for dom in domain_names:
                rec = layers_seen[layer].get(dom)
                if rec is None:
                    row += f" | {'-':>12} {'-':>12}"
                    if kind == "routed_w2":
                        row += f" {'-':>6} {'-':>5}"
                    continue
                s_pct = 100.0 * rec["single_zero_frac"]
                u_pct = 100.0 * rec["union_zero_frac"]
                row += f" | {s_pct:11.2f}% {u_pct:11.2f}%"
                if kind == "routed_w2":
                    row += (
                        f" {100.0 * rec['nonempty_kb32_frac']:5.1f}%"
                        f" {rec['mean_distinct_experts']:5.1f}"
                    )
                t = totals[dom]
                t["sz"] += rec["single_zeros"]
                t["se"] += rec["single_elems"]
                t["uz"] += rec["union_zeros"]
                t["ue"] += rec["union_elems"]
                t["kb_nz"] += rec["nonempty_kb32"]
                t["kb_tot"] += rec["total_kb32"]
                t["ue_sum"] += rec["distinct_experts_sum"]
                t["calls"] += rec["calls"]
            print(row)

        print("-" * len(hdr))
        agg = f"{'OVERALL MEAN':<30}"
        for dom in domain_names:
            t = totals[dom]
            s_pct = 100.0 * t["sz"] / t["se"] if t["se"] else 0.0
            u_pct = 100.0 * t["uz"] / t["ue"] if t["ue"] else 0.0
            agg += f" | {s_pct:11.2f}% {u_pct:11.2f}%"
            if kind == "routed_w2":
                kb_pct = 100.0 * t["kb_nz"] / t["kb_tot"] if t["kb_tot"] else 0.0
                uniq_e = t["ue_sum"] / t["calls"] if t["calls"] else 0.0
                agg += f" {kb_pct:5.1f}% {uniq_e:5.1f}"
        print(agg)

        if kind == "routed_w2":
            # Project exact DRAM traffic ratio vs dense MXFP4 w2 (4.0 b/w nibbles + 0.25 b/w scales)
            for dom in domain_names:
                t = totals[dom]
                if not t["ue"]:
                    continue
                nz_u = 1.0 - t["uz"] / t["ue"]
                kb_nz = t["kb_nz"] / t["kb_tot"] if t["kb_tot"] else 1.0
                byte_ratio = (4.0 * nz_u + 0.25 * kb_nz) / 4.25
                print(
                    f"  [{dom}] union nonzero={100*nz_u:.1f}%, nonempty_kb32={100*kb_nz:.1f}% "
                    f"-> exact MXFP4 w2 byte ratio = {byte_ratio:.3f}x ({1.0/max(byte_ratio,1e-6):.2f}x less DRAM)"
                )


def run_serve_driver(args: argparse.Namespace) -> None:
    sdir = Path(args.sparsity_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    tag_file = sdir / "tag.txt"
    prompts = _load_domain_prompts()
    for tag, prompt in prompts:
        tag_file.write_text(tag + "\n")
        time.sleep(0.3)
        ptok, ctok = _send_chat_completion(args.url, args.model, prompt, args.max_tokens)
        print(f"Completed [{tag}]: prompt={ptok} tok, completion={ctok} tok")
    # Wait briefly for periodic flush or read latest rank0 summary
    time.sleep(0.5)
    summary_path = sdir / "rank0_summary.json"
    if not summary_path.is_file():
        print(
            f"Waiting for {summary_path}; if server hasn't flushed yet, send 1 more "
            "request or stop the server (atexit flushes automatically)."
        )
        return
    print_sparsity_report(json.loads(summary_path.read_text()))


def run_checkpoint_probe(args: argparse.Namespace) -> None:
    import torch
    from safetensors import safe_open
    from vllm.models.mistral.mistral_large5.nvidia.w2_sparsity_counter import (
        get_w2_sparsity_snapshot,
        record_dense_or_shared_w2_sparsity,
        record_routed_w2_sparsity,
        reset_w2_sparsity_counter,
    )

    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    ckpt = Path(args.checkpoint_dir)
    idx_path = ckpt / "consolidated.safetensors.index.json"
    assert idx_path.is_file(), f"Missing {idx_path}"
    weight_map = json.loads(idx_path.read_text())["weight_map"]

    def _load(key: str) -> torch.Tensor:
        with safe_open(str(ckpt / weight_map[key]), framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    def _clamped_relu2(x: torch.Tensor, limit: float = 10.0) -> torch.Tensor:
        c = (limit * torch.tanh(x.float() / limit)).to(x.dtype)
        return torch.relu(c).square()

    # Load optional recorded activations dict:
    #   {"english": {"layers.5.routed_in": Tensor[M, 1536], ...}, "arabic": ..., "json": ...}
    recorded = torch.load(args.activations, map_location="cpu") if args.activations else None

    with tempfile.TemporaryDirectory() as tmpd:
        reset_w2_sparsity_counter(out_dir=tmpd, max_m=8)
        layer_ids = [int(s) for s in args.layers.split(",") if s.strip()]
        domains = list(recorded.keys()) if recorded else ["english", "arabic", "json"]

        for d_idx, dom in enumerate(domains):
            g = torch.Generator(device=device).manual_seed(42 + d_idx)
            for lid in layer_ids:
                # 1. Dense FFN w1 -> clamped_relu2 -> dense_w2
                dw1_key = f"layers.{lid}.ffn.ffn.w1.weight"
                if dw1_key in weight_map:
                    w1 = _load(dw1_key)
                    w1_shard = w1[: w1.shape[0] // 8].to(device)
                    act_key = f"layers.{lid}.dense_in"
                    if recorded and act_key in recorded[dom]:
                        x = recorded[dom][act_key].to(device, dtype=torch.bfloat16)
                    else:
                        x = torch.randn((6, w1_shard.shape[1]), generator=g, device=device, dtype=torch.bfloat16)
                        x = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(torch.bfloat16)
                    h = _clamped_relu2(torch.nn.functional.linear(x, w1_shard))
                    record_dense_or_shared_w2_sparsity("dense_w2", f"layers.{lid}.mlp.w2", h, tag=dom)
                    del w1, w1_shard

                # 2. Shared experts w1 -> clamped_relu2 -> shared_w2
                sw1_key = f"layers.{lid}.shared_experts.w1.weight"
                if sw1_key in weight_map:
                    w1 = _load(sw1_key)
                    w1_shard = w1[: w1.shape[0] // 8].to(device)
                    act_key = f"layers.{lid}.shared_in"
                    if recorded and act_key in recorded[dom]:
                        x = recorded[dom][act_key].to(device, dtype=torch.bfloat16)
                    else:
                        x = torch.randn((6, w1_shard.shape[1]), generator=g, device=device, dtype=torch.bfloat16)
                        x = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(torch.bfloat16)
                    h = _clamped_relu2(torch.nn.functional.linear(x, w1_shard))
                    record_dense_or_shared_w2_sparsity("shared_w2", f"layers.{lid}.shared_experts.w2", h, tag=dom)
                    del w1, w1_shard

                # 3. Routed experts w1 (sample top-10 experts per token)
                rw1_key = f"layers.{lid}.experts.0.w1.weight"
                if rw1_key in weight_map:
                    m_tok, top_k = 6, 10
                    act_key = f"layers.{lid}.routed_in"
                    if recorded and act_key in recorded[dom]:
                        x_r = recorded[dom][act_key].to(device, dtype=torch.bfloat16)
                        m_tok = int(x_r.shape[0])
                    else:
                        x_r = torch.randn((m_tok, 1536), generator=g, device=device, dtype=torch.bfloat16)
                        x_r = x_r * torch.rsqrt(x_r.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(torch.bfloat16)
                    ids_key = f"layers.{lid}.topk_ids"
                    if recorded and ids_key in recorded[dom]:
                        topk_ids = recorded[dom][ids_key].to(device, dtype=torch.int32)
                    else:
                        # Realistic correlated routing (~27 distinct experts across 6 tokens)
                        pool = torch.randint(0, 512, (30,), generator=g, device=device, dtype=torch.int32)
                        topk_ids = torch.stack(
                            [pool[torch.randperm(30, generator=g, device=device)[:top_k]] for _ in range(m_tok)]
                        )
                    uniq_e = torch.unique(topk_ids).tolist()
                    e_w1 = {}
                    for eid in uniq_e:
                        ekey = f"layers.{lid}.experts.{eid}.w1.weight"
                        if ekey in weight_map:
                            tw = _load(ekey)
                            e_w1[eid] = tw[: tw.shape[0] // 8].to(device)
                    if e_w1:
                        k_inter = next(iter(e_w1.values())).shape[0]
                        acts = torch.zeros((m_tok * top_k, k_inter), dtype=torch.bfloat16, device=device)
                        for ti in range(m_tok):
                            for ki in range(top_k):
                                eid = int(topk_ids[ti, ki].item())
                                if eid in e_w1:
                                    acts[ti * top_k + ki] = _clamped_relu2(
                                        torch.nn.functional.linear(x_r[ti : ti + 1], e_w1[eid])
                                    ).squeeze(0)
                        record_routed_w2_sparsity(f"layers.{lid}.mlp.experts.w2", acts, topk_ids, tag=dom)
                    del e_w1
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        snap = get_w2_sparsity_snapshot()
        print_sparsity_report(snap)
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(snap, indent=2))
            print(f"\nSaved JSON report to {args.out_json}")


def run_self_test() -> None:
    import torch
    from vllm.models.mistral.mistral_large5.nvidia.w2_sparsity_counter import (
        flush_w2_sparsity_summary,
        get_w2_sparsity_snapshot,
        is_w2_sparsity_recording_enabled,
        record_dense_or_shared_w2_sparsity,
        record_routed_w2_sparsity,
        reset_w2_sparsity_counter,
    )

    reset_w2_sparsity_counter(out_dir=None)
    assert not is_w2_sparsity_recording_enabled()

    with tempfile.TemporaryDirectory() as tmpd:
        reset_w2_sparsity_counter(out_dir=tmpd, max_m=8)
        assert is_w2_sparsity_recording_enabled()

        # Construct exact known sparsity: M=2, top_k=2, K=64 (2 blocks of 32)
        # Expert 7 shared by both tokens: token 0 active on cols 0..7 (8/64), token 1 active on cols 4..11 (8/64)
        # -> union active on cols 0..11 (12/64 => 52/64 = 81.25% union zero, 1/2 nonempty kb32!)
        # Expert 9 only token 0 active on cols 0..15 (16/64 => 48/64 = 75% zero, 1/2 nonempty kb32)
        # Token 1 slot 1 is padding (-1) -> must be ignored!
        x = torch.zeros((4, 64), dtype=torch.bfloat16)
        x[0, 0:8] = 1.0    # (t0, e7)
        x[1, 0:16] = 2.0   # (t0, e9)
        x[2, 4:12] = 3.0   # (t1, e7)
        x[3, :] = 9.0      # padding slot (-1), ignored
        topk_ids = torch.tensor([[7, 9], [7, -1]], dtype=torch.int32)
        record_routed_w2_sparsity("layers.2.mlp.experts.w2", x, topk_ids, tag="english")

        # Shared w2: M=2, K=64, token 0 active 0..7, token 1 active 8..15 -> single 87.5%, union 75.0%
        xs = torch.zeros((2, 64), dtype=torch.bfloat16)
        xs[0, 0:8] = 1.0
        xs[1, 8:16] = 1.0
        record_dense_or_shared_w2_sparsity("shared_w2", "layers.2.shared_experts.w2", xs, tag="english")

        path = flush_w2_sparsity_summary()
        assert path is not None and path.is_file()
        snap = json.loads(path.read_text())
        recs = {r["kind"]: r for r in snap["tags"]["english"]}

        rr = recs["routed_w2"]
        # 3 valid pairs x 64 = 192 elems, nonzero = 8+16+8 = 32 -> zeros = 160/192 = 83.333%
        assert rr["single_zeros"] == 160 and rr["single_elems"] == 192
        # 2 unique experts (e7: 12 nz, e9: 16 nz) -> union nz = 28/128 -> zeros = 100/128 = 78.125%
        assert rr["union_zeros"] == 100 and rr["union_elems"] == 128
        # Both experts only active in kb=0, kb=1 empty -> 2/4 = 50% nonempty kb32
        assert rr["nonempty_kb32"] == 2 and rr["total_kb32"] == 4

        sr = recs["shared_w2"]
        assert sr["single_zeros"] == 112 and sr["single_elems"] == 128
        assert sr["union_zeros"] == 48 and sr["union_elems"] == 64

        print_sparsity_report(snap)
        reset_w2_sparsity_counter(out_dir=None)
    print("\n[PASS] w2_sparsity_counter self-test passed!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=("serve-driver", "summarize", "checkpoint", "self-test"),
        default="self-test",
    )
    ap.add_argument("--url", default="http://127.0.0.1:8895")
    ap.add_argument("--model", default="mistral-5-flash")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--sparsity-dir", default="/tmp/w2_sparsity")
    ap.add_argument("--checkpoint-dir", default="/models/ml5")
    ap.add_argument("--activations", default="")
    ap.add_argument("--layers", default="0,1,2,5,15,25,35,45,50,51")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    if args.mode == "self-test":
        run_self_test()
    elif args.mode == "summarize":
        p = Path(args.sparsity_dir) / "rank0_summary.json"
        print_sparsity_report(json.loads(p.read_text()))
    elif args.mode == "serve-driver":
        run_serve_driver(args)
    elif args.mode == "checkpoint":
        run_checkpoint_probe(args)


if __name__ == "__main__":
    main()
