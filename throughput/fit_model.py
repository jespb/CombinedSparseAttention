#!/usr/bin/env python
"""Fit one model's throughput function from its own measurements.

Every model gets its own coefficients; see `swa_bench/throughput_model.py`,
"Per-model fits". Rows written by `benchmark_speed.py --windows` carry their
configuration in `encoding` + `window`. `--window-vector` rows store only the
largest window, so their vectors are passed explicitly as `path=k1,k2,...`.

    python throughput/fit_model.py --model Qwen/Qwen3.5-27B \\
        --fit results/throughput/tp_27b_b1024_{stock_w256,w512,...}.json \\
        --holdout results/throughput/tp_27b_b1024_holdout_a.json=8,10,12,16,... \\
        --out results/fits/qwen3.5-27b_snap1024.json
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import json
import math
from pathlib import Path

from swa_bench import encoding as enc
from swa_bench import throughput_model as tm


def rows_from(path: Path, vector: list[int] | None = None) -> list[tuple[list[int], float]]:
    out = []
    for row in json.loads(path.read_text()):
        if row["output_tokens"] + 128 != tm.TOTAL_TOKENS:
            raise SystemExit(f"{path}: not the {tm.TOTAL_TOKENS}-token generation profile")
        if row["num_cropped_layers"] == 0:
            genes = [enc.KMAX] * len(row["encoding"])
        elif vector is not None:
            genes = vector
        else:
            k = int(math.log2(row["window"]))
            genes = [enc.KMAX if bit == "1" else k for bit in row["encoding"]]
        out.append((genes, row["decode_tokens_per_s"]))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--snapkv-budget", type=int, default=0,
                   help="SnapKV budget the measurements were taken with; 0 "
                        "(the default) for a plain window/Quest fit")
    p.add_argument("--fit", type=Path, nargs="+", required=True)
    p.add_argument("--holdout", nargs="*", default=[], help="path=k1,k2,...")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    n_layers = len(enc.full_attention_layers(enc.load_layer_types(args.model)))
    # Duplicate stock rows (one per invocation) are averaged by least squares.
    fit_rows = [r for f in args.fit for r in rows_from(f)]
    held = []
    for spec in args.holdout:
        path, vec = spec.split("=")
        held += [r for r in rows_from(Path(path), [int(x) for x in vec.split(",")])
                 if any(k < enc.KMAX for k in r[0])]
    for genes, _ in fit_rows + held:
        if len(genes) != n_layers:
            raise SystemExit(f"{args.model} has {n_layers} full-attention layers, row has {len(genes)}")

    model = tm.fit(fit_rows, args.snapkv_budget)
    model.update(model=args.model, snapkv_budget=args.snapkv_budget,
                 sources=[str(f) for f in args.fit], holdout=args.holdout)

    def report(tag, rows):
        worst = 0.0
        for genes, tps in rows:
            err = tm.tokens_per_s(genes, model) / tps - 1
            worst = max(worst, abs(err))
            print(f"  {tag:<7} {'-'.join(map(str, genes)):<48} measured {tps:8.1f}  "
                  f"predicted {tm.tokens_per_s(genes, model):8.1f}  {err:+.2%}")
        return worst

    print(f"{args.model}, SnapKV budget {args.snapkv_budget}")
    print(f"  fixed {model['fixed']:.1f} s/1M   per_layer {model['per_layer']:.2f}   "
          f"beta_window {model['beta_window']:.6f}   beta_full {model['beta_full']:.6f}")
    model["worst_fit_error"] = report("fit", fit_rows)
    model["worst_holdout_error"] = report("holdout", held) if held else None
    breakeven = tm.cropped_breakeven_keys(model)
    alphabet = [k for k in range(8, enc.KMAX) if tm.layer_cost(k, model) < tm.layer_cost(enc.KMAX, model)]
    model.update(ceiling=tm.ceiling(n_layers, model),
                 breakeven_keys=breakeven, alphabet=alphabet + [enc.KMAX])
    print(f"  ceiling (every layer at 256) {model['ceiling']:.3f}x")
    print(f"  a cropped window pays off below {breakeven:,.0f} keys; "
          f"alphabet {[2**k for k in alphabet]} + full")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(model, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
