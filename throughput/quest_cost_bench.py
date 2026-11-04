#!/usr/bin/env python
"""Per-layer cost of a Quest decode step, over windows and budgets.

The search needs an estimated tokens/s for every candidate. Measuring each one
end to end takes ~75 min on the 27B, so the cost of one Quest layer is measured
here in isolation -- the real `QuestState.decode`, captured in a CUDA graph, at
the model's shapes -- for every (window, budget) pair, averaged over the context
lengths a 128 -> 65,536 generation passes through. The table is calibrated
against one end-to-end measurement (all layers at window 256, budget 1024) by a
single additive per-layer constant, which absorbs what the microbenchmark
cannot see (vLLM's surrounding per-layer work).

    python throughput/quest_cost_bench.py --gpu 5 --batch 8 --heads 4 --group 6 \\
        --measured results/throughput/tp_27b_quest1024_v2.json \\
        --stock-fit results/fits/qwen3.5-27b_snap1024.json \\
        --out results/fits/qwen3.5-27b_quest.json
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import json
from pathlib import Path

import torch

from swa_bench import quest_attention as qa
from swa_bench import throughput_model as tm

VALUES = (256, 512, 1024, 2048, 4096)


def graph_time(f, reps=30) -> float:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            f()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        f()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(reps):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps       # ms


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--heads", type=int, default=4, help="KV heads")
    p.add_argument("--group", type=int, default=6, help="query heads per KV head")
    p.add_argument("--head-dim", type=int, default=256)
    p.add_argument("--values", type=int, nargs="+", default=list(VALUES),
                   help="windows and budgets to measure (tokens)")
    p.add_argument("--n-layers", type=int, default=16, help="full-attention layers in the model")
    p.add_argument("--model", required=True)
    p.add_argument("--block", type=int, default=16)
    p.add_argument("--page", type=int, default=16)
    p.add_argument("--sinks", type=int, default=256)
    p.add_argument("--refresh", type=int, default=0,
                   help="time the fused refresh path (quest_kernels.decode_refresh) at this "
                   "interval: cost = (one refresh step + (R-1) skipped steps) / R")
    p.add_argument("--measured-vector-budget", type=int, default=1024,
                   help="budget of the --measured all-layers-at-256 run")
    p.add_argument("--contexts", type=int, nargs="+",
                   default=[1024, 8192, 16384, 24576, 32768, 40960, 49152, 57344, 65408])
    p.add_argument("--measured", type=Path, default=None,
                   help="end-to-end run with every layer at window 256, budget 1024")
    p.add_argument("--offset-from", type=Path, default=None,
                   help="reuse the calibration offset of an existing table (vLLM's per-layer "
                   "work around the kernel does not depend on the page size)")
    p.add_argument("--stock-fit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    dev = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(dev)
    torch.manual_seed(0)

    b, h, g, d, bs = args.batch, args.heads, args.group, args.head_dim, args.block
    maxb = -(-(65536 + 64) // bs)
    nb = b * maxb + 1
    kv = torch.randn(nb, 2, bs, h, d, device=dev, dtype=torch.bfloat16)
    kc, vc = kv.unbind(1)
    bt = (torch.randperm(nb - 1, device=dev)[: b * maxb] + 1).view(b, maxb).to(torch.int32)
    q = torch.randn(b, h * g, d, device=dev, dtype=torch.bfloat16)
    st = qa.QuestState(kc, args.page, track=False)
    full = torch.full((b,), 65536, device=dev, dtype=torch.int32)
    for i in range(b):
        st.summarise(kc, bt[i:i + 1], full[i:i + 1], torch.tensor([0], device=dev), 65536 // args.page)

    table = {}
    if args.refresh:
        from swa_bench.quest_kernels import decode_refresh
    for w in args.values:
        for bud in args.values:
            ts = []
            for ctx in args.contexts:
                L = torch.full((b,), ctx, device=dev, dtype=torch.int32)
                if args.refresh:
                    st.sel = None
                    st.ensure_refresh_buffers(bud // args.page)
                    f = lambda: decode_refresh(st, q, kc, vc, bt, L, window=w, num_sinks=args.sinks,
                                               budget=bud, scale=d ** -0.5, refresh=args.refresh)
                    st.sel_last.fill_(-1)
                    t_ref = graph_time(lambda: (st.sel_last.fill_(-1), f()), reps=10)
                    t_non = graph_time(f)
                    ts.append((t_ref + (args.refresh - 1) * t_non) / args.refresh)
                else:
                    ts.append(graph_time(lambda: st.decode(q, kc, vc, bt, L, window=w, num_sinks=args.sinks,
                                                           budget=bud, scale=d ** -0.5)))
            table[f"{w},{bud}"] = sum(ts) / len(ts)
            print(f"window {w:>5} budget {bud:>5}: {table[f'{w},{bud}']:.3f} ms/layer-step "
                  f"(ctx {args.contexts[0]}..{args.contexts[-1]}: {ts[0]:.3f}..{ts[-1]:.3f})", flush=True)

    fit = tm.load_fit(args.stock_fit)
    n_layers = args.n_layers
    stock_s = tm.time_per_1m([tm.KMAX] * n_layers, fit)                 # s per 1M tokens
    full_layer = tm.layer_cost(tm.KMAX, fit)
    to_s = 1e6 / b / 1000.0                                              # ms/step -> s per 1M tokens
    if args.measured:
        row = next(r for r in json.loads(args.measured.read_text()) if r["num_cropped_layers"] == n_layers)
        measured_s = 1e6 / row["decode_tokens_per_s"]
        implied = full_layer - (stock_s - measured_s) / n_layers         # s/1M of one Quest layer
        offset = implied - table[f"256,{args.measured_vector_budget}"] * to_s
        calib = {"measured_tok_s_all16_w256_b1024": row["decode_tokens_per_s"],
                 "implied_layer_s_per_1m": implied, "offset_s_per_1m": offset}
    else:
        offset = json.loads(args.offset_from.read_text())["calibration"]["offset_s_per_1m"]
        calib = {"offset_s_per_1m": offset, "offset_from": str(args.offset_from)}
    cost = {k: v * to_s + offset for k, v in table.items()}
    out = {"model": args.model, "batch": b, "page": args.page, "sinks": args.sinks,
           "refresh": args.refresh, "fused": bool(args.refresh),
           "stock_s_per_1m": stock_s, "full_layer_s_per_1m": full_layer,
           "quest_layer_s_per_1m": cost, "micro_ms_per_step": table,
           "calibration": calib,
           "prompt_tokens": tm.PROMPT_TOKENS, "total_tokens": tm.TOTAL_TOKENS}
    args.out.write_text(json.dumps(out, indent=2))
    best = min(cost.values())
    print(f"stock {stock_s:.0f} s/1M; full layer {full_layer:.1f}; Quest layer {min(cost.values()):.1f}"
          f"..{max(cost.values()):.1f} (offset {offset:+.1f}); all-16 ceiling "
          f"{stock_s / (stock_s - n_layers * (full_layer - best)):.3f}x -> {args.out}")


if __name__ == "__main__":
    main()
