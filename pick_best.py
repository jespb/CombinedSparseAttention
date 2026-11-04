#!/usr/bin/env python
"""Choose which configurations go to the validation suite.

Reads a finished (or in-progress) NSGA-II trace and prints the recommended
vectors. Two are chosen, not one, and the reason is not hedging:

All three are taken from the **Pareto front of the acceptable set** -- points
that clear the accuracy floor and are non-dominated among those that do.
Filtering before computing the front matters: a rejected configuration can still
be non-dominated (nothing faster is more accurate), so a front built on the raw
population happily returns a model that is 8 points below stock.

  * **accuracy-best** -- highest score on the front. Recommend this if the
    question is "does cropping cost anything".
  * **speed-best** -- fastest on the front. This one tests the hypothesis
    hardest, and on a short-prompt benchmark it is the ONLY one that can: a
    layer attends to min(seq_len, W + prefix) keys, so a configuration whose
    narrowest window is 8192 computes exactly what the stock model computes on
    a 400-token MMLU prompt. Validating only the accuracy-best point would
    produce a table of identical numbers and prove nothing.
  * **balanced** -- the front point closest to the **utopia point**, the
    (best speedup, best accuracy) corner of the front, which is normally
    infeasible. Distance is Euclidean on objectives each rescaled to [0,1] over
    the front's own range; without that rescaling accuracy (0.64-0.71) would be
    swamped by speedup (1.00-1.21) or vice versa, depending on units.

    Utopia distance was chosen over the alternatives deliberately. A knee
    measure (max distance to the chord between extremes) is unstable on a front
    of five points and degenerates when the front is nearly flat -- here it
    picks the extreme. A weighted sum needs an exchange rate between seconds
    and accuracy points, which is exactly the arbitrary parameter this project
    has no basis to set. Utopia distance is parameter-free and generalises
    unchanged if a third objective is added.

Feasibility is the search's own floor (baseline - tolerance), read from the
trace so this script cannot disagree with the search about what passed.

    python pick_best.py
    python pick_best.py --trace <path> --json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from swa_bench import nsga2, throughput_model

def closest_to_utopia(rows: list[dict]) -> dict:
    """Front point nearest the (best speedup, best accuracy) corner.

    Both objectives are rescaled to [0, 1] over the front's own range before the
    distance is taken, so neither unit dominates. A front with a single distinct
    value on an axis contributes nothing on that axis rather than dividing by
    zero.
    """
    costs = [r["cost"] for r in rows]
    accs = [r["accuracy"] for r in rows]
    lo_c, hi_c = min(costs), max(costs)
    lo_a, hi_a = min(accs), max(accs)

    def distance(r: dict) -> float:
        # speed is 1 - normalised cost, so 1.0 is the cheapest point
        s = 1.0 if hi_c == lo_c else (hi_c - r["cost"]) / (hi_c - lo_c)
        a = 1.0 if hi_a == lo_a else (r["accuracy"] - lo_a) / (hi_a - lo_a)
        return math.hypot(1.0 - s, 1.0 - a)

    return min(rows, key=distance)


def load(trace_path: Path) -> tuple[list[dict], float | None]:
    raw = trace_path.read_text()
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError:
        doc, _ = json.JSONDecoder().raw_decode(raw)   # torn concurrent write
    best: dict[tuple, dict] = {}
    for e in doc.get("evaluations", []):
        key = tuple(e["genes"])
        if key not in best:
            best[key] = e
    return list(best.values()), doc.get("accuracy_floor")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", type=Path, required=True,
                    help="trace.json written by search_nsga2.py")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--prefix-tokens", type=int, default=256,
                    help="used only to report the narrowest attended key count")
    ap.add_argument("--snapkv-budget", type=int, default=0,
                   help="approach 4 budget, priced into the reported throughput "
                   "and added to the narrowest attended key count")
    ap.add_argument("--quest-fit", type=Path, default=None,
                    help="Quest search: report tok/s from the trace's own cost (s/1M)")
    ap.add_argument("--throughput-fit", type=Path, default=None,
                    help="the model's own fit; without it the 4B coefficients are used")
    args = ap.parse_args()
    fit = throughput_model.load_fit(args.throughput_fit) if args.throughput_fit else None

    rows, floor = load(args.trace)
    if not rows:
        raise SystemExit("no evaluations in the trace yet")

    # Configure nsga2's COST OBJECTIVE before any front is computed.
    #
    # pareto_front() below reads cost from nsga2's module-level cost function,
    # not from the trace -- only `.accuracy` is copied onto each Individual. With
    # the objective left at its default, that function is the built-in
    # coefficients, i.e. the 4B's, whatever model the trace is from. `--quest-fit`
    # was loaded further down and used ONLY for the printed tok/s, so the front
    # and the numbers beside it came from two different cost models.
    #
    # On Ornith that reported a dominated vector as accuracy-best: under this
    # model's own table 10-8-8-10-9-8-16-8-10-9-8-12-8-8-12 costs 1294.684 against
    # 9-8-8-8-8-8-16-8-9-9-8-8-8-8-16 at 1294.761, equal accuracy -- so the first
    # dominates, yet the second was reported. This file already carries a comment
    # about an earlier bug of the same shape that "reported a 1.15x speedup as
    # 0.74x"; same cause, different coefficient.
    #
    # Pair mode is inferred from the genome: `--quest-evolve-budget` makes it
    # 2*n_layers (n windows then n budgets), and set_pair_mode must be told the
    # budget alphabet before the cost function can read the budget half.
    _meta = json.loads(Path(args.trace).read_text()).get("full_attention_layers")
    if args.quest_fit and _meta:
        _n = len(_meta)
        _qf = throughput_model.load_quest_fit(args.quest_fit)
        if len(rows[0]["genes"]) == 2 * _n:
            _bexps = tuple(sorted({g for r in rows for g in r["genes"][_n:]}))
            nsga2.set_pair_mode(_n, _bexps,
                                canon=10 if 10 in _bexps else _bexps[-1])
            nsga2.select_cost("quest-pair", quest_fit=_qf)
            print(f"[pick] pair mode: {_n} windows + {_n} budgets, "
                  f"budget alphabet {_bexps}", flush=True)
        else:
            _gs = json.loads(Path(args.trace).read_text()).get(
                "generation_settings", {})
            _b = int(_gs.get("quest_budget") or 1024)
            nsga2.select_cost("quest", quest_fit=_qf, quest_budget=_b)
            print(f"[pick] window-only mode, budget {_b}", flush=True)

    def unmodified(genes) -> bool:
        """Every layer at full attention. With --quest-evolve-budget the genome is
        windows followed by budget exponents, and the budgets of uncropped layers are
        meaningless, so only the window half counts."""
        half = len(genes) // 2
        return all(g == 16 for g in genes) or (
            len(genes) % 2 == 0 and all(g == 16 for g in genes[:half])
            and all(g < 16 for g in genes[half:]))

    stock = next((r for r in rows if unmodified(r["genes"])), None)
    baseline = stock["accuracy"] if stock else None
    if floor is None and baseline is not None:
        floor = baseline - 0.03

    feasible = [r for r in rows if (r["feasible"] if "feasible" in r
                                    else (floor is None or r["accuracy"] >= floor))]
    if not feasible:
        raise SystemExit(
            f"nothing clears the {floor:.1%} floor among {len(rows)} evaluated "
            f"configurations; there is no configuration to validate"
        )

    # Among feasible points, the non-dominated set on (cost, accuracy).
    pop = []
    for r in feasible:
        ind = nsga2.Individual(r["genes"])
        ind.accuracy = r["accuracy"]
        pop.append(ind)
    nsga2.set_accuracy_floor(None)          # already filtered
    front = {tuple(i.genes) for i in nsga2.pareto_front(pop)}

    # the unmodified model is the reference, never a pick (on Gemma it won "accuracy")
    front_rows = [r for r in feasible if tuple(r["genes"]) in front and not unmodified(r["genes"])]
    if not front_rows:
        raise SystemExit("only the unmodified model is on the feasible front; nothing to pick")
    acc_best = max(front_rows, key=lambda r: (r["accuracy"], -r["cost"]))
    spd_best = min(front_rows, key=lambda r: (r["cost"], -r["accuracy"]))
    balanced = closest_to_utopia(front_rows)

    def line(tag: str, r: dict) -> str:
        genes = r["genes"]
        windows = [2 ** k for k in genes if k < 16]
        narrowest = (min(windows) + args.prefix_tokens
                     + args.snapkv_budget) if windows else None
        qf = throughput_model.load_quest_fit(args.quest_fit) if args.quest_fit else None
        tps = (1e6 / r["cost"]) if qf else (throughput_model.tokens_per_s(genes, fit) if fit else
               throughput_model.tokens_per_s(genes, throughput_model.PREFIX,
                                             args.snapkv_budget))
        # The stock reference must have THIS model's layer count. It was
        # hardcoded to 8 -- the 4B's -- which silently turned the 27B's 16-layer
        # configurations into a ratio against an 8-layer stock model and
        # reported a 1.15x speedup as 0.74x.
        speed = ((qf["stock_s_per_1m"] if qf else throughput_model.time_per_1m(
                     [16] * len(genes), fit or throughput_model.PREFIX)) / r["cost"])
        delta = "" if baseline is None else f"{(r['accuracy'] - baseline) * 100:+.0f}pp"
        return (f"{tag:<14} {'-'.join(map(str, genes)):<24} "
                f"{r['accuracy']:>6.1%} {delta:>6}  {tps:>7.1f} tok/s  "
                f"{speed:>5.2f}x  narrowest attended "
                f"{narrowest if narrowest else 'n/a'}")

    print(f"{len(rows)} configurations evaluated, {len(feasible)} feasible "
          f"(floor {floor:.1%}"
          + (f", baseline {baseline:.1%}" if baseline is not None else "") + ")")
    print(f"{len(front)} on the feasible Pareto front\n")
    print(line("accuracy-best", acc_best))
    print(line("balanced", balanced))
    print(line("speed-best", spd_best))
    picks = {tuple(acc_best["genes"]), tuple(balanced["genes"]), tuple(spd_best["genes"])}
    if len(picks) < 3:
        print(f"\n({len(picks)} distinct configuration(s); the front is too "
              f"short or too flat to separate all three roles)")

    print("\nfeasible front, cheapest first:")
    for r in sorted((r for r in feasible if tuple(r["genes"]) in front),
                    key=lambda r: r["cost"]):
        print("  " + line("", r).strip())

    if args.json:
        print("\n" + json.dumps({
            "floor": floor, "baseline": baseline,
            "accuracy_best": acc_best["genes"],
            "balanced": balanced["genes"],
            "speed_best": spd_best["genes"],
            "front": [list(g) for g in sorted(front)],
        }))


if __name__ == "__main__":
    main()
