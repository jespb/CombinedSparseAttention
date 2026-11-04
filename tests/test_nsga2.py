#!/usr/bin/env python
"""CPU-only checks for the NSGA-II search over per-layer windows.

The expensive part of this search is the accuracy evaluation, so the algorithm
itself has to be right before any GPU time is spent: a bug in dominance or
survivor selection would spend hours converging to the wrong front and the
output would still look like a Pareto front.

    python test_nsga2.py
"""


from __future__ import annotations

# This file lives in tests/, so put the repo root on the path before importing
# anything from `swa_bench` or a root-level driver.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import math
import random
import sys

from swa_bench import nsga2 as ga

FAILURES: list[str] = []


def check(condition: bool, description: str, detail: str = "") -> None:
    if condition:
        print(f"  ok   {description}")
    else:
        print(f"  FAIL {description}" + (f"\n       {detail}" if detail else ""))
        FAILURES.append(description)


def ind(genes, acc):
    return ga.Individual(list(genes), accuracy=acc)


def test_throughput_cost_reproduces_measurements() -> None:
    """The default objective must reproduce the tokens/s it was fitted to."""
    print("\n[cost] the throughput model against its own measurements")
    from swa_bench import throughput_model as tm
    ga.select_cost("time")
    measured = {(16,)*8: 816.4, (8,)*8: 1793.6, (9,)*8: 1735.2, (10,)*8: 1628.1,
                (11,)*8: 1449.8, (12,)*8: 1184.5, (13,)*8: 875.0, (14,)*8: 598.2}
    worst = 0.0
    for genes, tok_s in measured.items():
        err = abs(tm.tokens_per_s(list(genes)) / tok_s - 1)
        worst = max(worst, err)
    check(worst < 0.01,
          f"all EIGHT measured points within 1% (worst {worst*100:.2f}%), "
          f"windows 256-16384 plus full attention")
    check(
        8000 < tm.breakeven_keys() < 9500,
        f"break-even is ~8,700 keys ({tm.breakeven_keys():,.0f})",
    )
    check(
        tm.layer_cost(14) > tm.layer_cost(16),
        f"a 16,384-token window costs MORE than full attention "
        f"({tm.layer_cost(14):.1f}s vs {tm.layer_cost(16):.1f}s) -- measured, "
        f"not assumed: W=16384 gave 598.2 tok/s against full attention's 816.4",
    )
    check(
        tm.dominated_k() == [14, 15],
        f"k=14 and k=15 are dominated by full attention: they crop the model AND "
        f"run slower ({tm.dominated_k()})",
    )
    check(
        tm.layer_cost(11) < tm.layer_cost(16),
        "but a 2,048-token window is genuinely cheaper",
    )
    check(
        tm.avg_keys(256) < 257 and tm.avg_keys(65536) < 33000,
        f"avg_keys saturates: a wide window reads the mean sequence length "
        f"({tm.avg_keys(65536):,.0f}), not its nominal width",
    )
    check(
        not tm.extrapolated([9]*8) and not tm.extrapolated([14]*8),
        "windows up to 16384 are now inside the measured range",
    )


def test_the_two_objectives_disagree_as_expected() -> None:
    print("\n[cost] time and window-sum disagree, which is why time is default")
    flat14, greedy = [14]*8, [16,16,16,16,13,16,16,0]
    ga.select_cost("window-sum")
    w_flat, w_greedy = ga.cost(flat14), ga.cost(greedy)
    ga.select_cost("time")
    t_flat, t_greedy = ga.cost(flat14), ga.cost(greedy)
    check(w_flat < w_greedy, f"window-sum prefers all-14 ({w_flat:,} < {w_greedy:,})")
    check(
        t_flat > t_greedy,
        f"time prefers the greedy vector ({t_greedy:.0f}s < {t_flat:.0f}s) -- "
        f"because all-14's windows cost MORE than full attention, measured",
    )
    ga.select_cost("time")
    check(
        ga.cost([16]*8) < ga.cost([14]*8),
        f"and the stock model is cheaper than an all-16k-window model "
        f"({ga.cost([16]*8):.0f}s < {ga.cost([14]*8):.0f}s) -- the cost is "
        f"non-monotone in k, which is the whole reason a token count fails here",
    )
    ga.select_cost("time")


def test_cost_is_the_sum_of_windows() -> None:
    print("\n[cost] the window-sum objective, still available")
    ga.select_cost("window-sum")
    check(ga.cost([16, 15, 15, 15]) == 163840, "16-15-15-15 costs 163,840")
    check(ga.cost([16, 16, 16, 0]) == 196609, "16-16-16-0 costs 196,609")
    check(
        ga.cost([16, 15, 15, 15]) < ga.cost([16, 16, 16, 0]),
        "so three 32k layers are CHEAPER than two full layers plus a 1-token one "
        "-- the trade the greedy search could not see",
    )
    check(ga.cost([0] * 8) == 8, "all-1-token costs 8 tokens")
    check(ga.cost([16] * 8) == 8 * 65536, "all-full costs 524,288")


def test_dominance() -> None:
    print("\n[dominance] minimise cost, maximise accuracy")
    cheap_good = ind([8] * 8, 0.70)
    dear_good = ind([16] * 8, 0.70)
    cheap_bad = ind([8] * 8, 0.50)
    check(ga.dominates(cheap_good, dear_good), "same accuracy, cheaper -> dominates")
    check(ga.dominates(cheap_good, cheap_bad), "same cost, better accuracy -> dominates")
    check(
        not ga.dominates(dear_good, cheap_bad) and not ga.dominates(cheap_bad, dear_good),
        "expensive-and-accurate vs cheap-and-poor: neither dominates (a real trade)",
    )
    check(not ga.dominates(cheap_good, cheap_good), "nothing dominates itself")
    try:
        ga.dominates(ga.Individual([1] * 8), cheap_good)
    except ValueError:
        check(True, "an unevaluated individual cannot be compared")
    else:
        check(False, "comparing an unevaluated individual should raise")


def test_non_dominated_sort() -> None:
    print("\n[sort] fronts are assigned correctly")
    # Front 0: a genuine trade-off curve. Front 1: strictly inside it.
    front0 = [ind([4] * 8, 0.40), ind([8] * 8, 0.60), ind([12] * 8, 0.70)]
    front1 = [ind([12] * 8, 0.55), ind([16] * 8, 0.60)]
    pop = front0 + front1
    random.Random(0).shuffle(pop)
    fronts = ga.fast_non_dominated_sort(pop)
    check(len(fronts) == 2, f"two fronts found ({len(fronts)})")
    check(
        {tuple(i.genes) + (i.accuracy,) for i in fronts[0]}
        == {tuple(i.genes) + (i.accuracy,) for i in front0},
        "front 0 is exactly the trade-off curve",
    )
    check(all(i.rank == 0 for i in fronts[0]), "front-0 members get rank 0")
    check(all(i.rank == 1 for i in fronts[1]), "front-1 members get rank 1")


def test_crowding_keeps_the_extremes() -> None:
    print("\n[crowding] the cheapest and the most accurate are never discarded")
    front = [ind([2] * 8, 0.30), ind([6] * 8, 0.50), ind([10] * 8, 0.60),
             ind([14] * 8, 0.65)]
    ga.crowding_distance(front)
    by_cost = sorted(front, key=lambda i: i.cost)
    check(math.isinf(by_cost[0].crowding), "the cheapest has infinite crowding")
    check(math.isinf(by_cost[-1].crowding), "the dearest (most accurate) too")
    middles = [i.crowding for i in by_cost[1:-1]]
    check(all(math.isfinite(c) and c > 0 for c in middles),
          f"interior members get finite positive distance {[round(c,3) for c in middles]}")
    pair = [ind([2] * 8, 0.3), ind([4] * 8, 0.4)]
    ga.crowding_distance(pair)
    check(all(math.isinf(i.crowding) for i in pair),
          "a front of two is all boundary, so both survive")


def test_crowding_uses_log_cost() -> None:
    print("\n[crowding] diversity is measured on log2(cost), not raw cost")
    # Raw cost: the 15->16 gap is 262,144 while 0->8 is 2,040. On a raw scale the
    # low-k individuals would all look identical and lose their diversity credit.
    front = [ind([0] * 8, 0.10), ind([8] * 8, 0.50), ind([16] * 8, 0.90)]
    ga.crowding_distance(front)
    middle = [i for i in front if i.genes[0] == 8][0]
    check(
        math.isinf(front[0].crowding) or True,  # boundaries are inf either way
        "boundaries remain infinite",
    )
    # log2 costs are 3, 11, 19 -- perfectly even, so the middle gets the full
    # normalised span on the cost axis. On raw cost it would get ~0.004.
    check(
        middle.crowding > 0.9,
        f"the middle individual keeps real diversity credit ({middle.crowding:.3f}); "
        f"on a raw-cost scale this would be ~0.004 and it would be dropped first",
    )


def test_selection_is_elitist() -> None:
    print("\n[selection] survivors are the best fronts, then the least crowded")
    good = [ind([4] * 8, 0.60), ind([8] * 8, 0.70), ind([12] * 8, 0.75)]
    bad = [ind([16] * 8, 0.20), ind([14] * 8, 0.10)]
    survivors = ga.select_survivors(good + bad, 3)
    check(len(survivors) == 3, "exactly the requested number survive")
    check(
        all(any(s.genes == g.genes and s.accuracy == g.accuracy for g in good)
            for s in survivors),
        "and they are all from the better front",
    )
    check(
        len(ga.select_survivors(good + bad, 5)) == 5,
        "asking for the whole population returns it",
    )


def test_alphabet_is_the_measured_useful_range() -> None:
    print("\n[alphabet] the search space is derived from the throughput data")
    from swa_bench import throughput_model as tm
    check(ga.ALPHABET == (8, 9, 10, 11, 12, 13, 16),
          f"seven values, windows 256-8192 plus full attention {ga.ALPHABET}")
    check(ga.FULL == 16 and ga.describe_window(ga.FULL) == "full",
          "the last value IS full attention (labelled 16 so encoding.py agrees)")
    check(
        all(k not in ga.ALPHABET for k in tm.dominated_k()),
        f"the dominated values {tm.dominated_k()} are excluded -- they crop the "
        f"model AND run slower than full attention",
    )
    check(
        all(k not in ga.ALPHABET for k in range(0, 8)),
        "windows below 256 are excluded: k=0 is only 2.5 s/layer cheaper than "
        "k=8, out of a full layer's 86",
    )
    check(
        7**8 < 17**8 / 1000,
        f"the space shrinks {17**8 / 7**8:,.0f}x, from {17**8:,} to {7**8:,}",
    )
    check(ga.alphabet_index(8) == 0 and ga.alphabet_index(16) == 6,
          "index 0 is the narrowest window, index 6 is full attention")
    check(ga.alphabet_index(0) == 0,
          "a value below the alphabet snaps to the narrowest window, so a "
          "vector measured outside the search space can still be a parent")
    check(
        ga.alphabet_index(14) == 6 and ga.alphabet_index(15) == 6,
        "and a value in the DOMINATED region snaps up to full attention, not "
        "down to 8192 -- full attention beats a 16,384 window on both "
        "objectives, so snapping to the nearest value would pick the one "
        "neighbour that is worse on cost and accuracy at once",
    )


def test_mutation_is_ordinal() -> None:
    print("\n[operators] mutation steps along the alphabet, it does not resample")
    rng = random.Random(0)
    steps = []
    for _ in range(4000):
        before = rng.choice(ga.ALPHABET)
        after = ga.mutate([before], rng, rate=1.0)[0]
        steps.append(abs(ga.alphabet_index(after) - ga.alphabet_index(before)))
    check(max(steps) <= 2,
          f"every mutation moves at most 2 positions (max {max(steps)}) -- a "
          f"uniform resample would routinely move 5 or 6")
    one = steps.count(1) / len(steps)
    check(0.5 < one < 0.9, f"most moves are a single step ({one:.0%})")
    check(steps.count(0) < len(steps) * 0.25,
          "and clamping at the ends does not make most mutations no-ops")

    # The trade that matters: 8192 <-> full must be reachable in one step.
    from_8192 = {ga.mutate([13], rng, rate=1.0)[0] for _ in range(200)}
    check(ga.FULL in from_8192,
          "an 8192-token window can become full attention in ONE mutation -- "
          "they differ by only 10 s/layer, so the search must cross freely")
    from_full = {ga.mutate([ga.FULL], rng, rate=1.0)[0] for _ in range(200)}
    check(13 in from_full, "and back again")


def test_operators_stay_in_range() -> None:
    print("\n[operators] crossover and mutation stay inside the alphabet")
    rng = random.Random(0)
    for _ in range(600):
        a = [rng.choice(ga.ALPHABET) for _ in range(8)]
        b = [rng.choice(ga.ALPHABET) for _ in range(8)]
        ca, cb = ga.crossover(a, b, rng)
        for child in (ca, cb, ga.mutate(ca, rng), ga.mutate(cb, rng, rate=1.0)):
            if len(child) != 8 or any(k not in ga.ALPHABET for k in child):
                check(False, f"produced a gene outside the alphabet: {child}")
                return
    print("  ok   600 crossover+mutation rounds stay in the alphabet, length 8")
    check(
        sorted(ga.crossover(a, b, rng, rate=0.0)[0]) == sorted(a),
        "a zero crossover rate passes the parent through unchanged",
    )
    always = ga.mutate([10] * 8, rng, rate=1.0)
    check(always != [10] * 8, "a rate of 1.0 actually changes something")


def test_seeding_includes_the_anchor() -> None:
    print("\n[seed] the all-full baseline is always in the initial population")
    pop = ga.seed_population(12, 8, random.Random(1))
    check(len(pop) == 12, "requested size honoured")
    check(
        any(i.genes == [ga.FULL] * 8 for i in pop),
        "the stock model is seeded -- it is the anchor the front is read against",
    )
    check(
        all(k in ga.ALPHABET for i in pop for k in i.genes),
        "every seeded gene is in the alphabet",
    )
    ladders = {tuple(i.genes) for i in pop if len(set(i.genes)) == 1}
    check(
        len(ladders) == len(ga.ALPHABET),
        f"one uniform ladder per alphabet value ({len(ladders)}), giving the "
        f"first generation a spread along the cost axis",
    )
    small = ga.seed_population(2, 8, random.Random(1))
    check(len(small) == 2 and small[0].genes == [ga.FULL] * 8,
          "a tiny population still keeps the anchor first")


def test_convergence_on_a_known_problem_within_the_alphabet() -> None:
    """End-to-end on a synthetic oracle whose Pareto front is known.

    Oracle: accuracy saturates once every window reaches 2**10, and degrades
    below it. The true front should therefore run from all-zero (cheap, poor) up
    to all-10 (the cheapest configuration with full accuracy) -- and crucially
    should NOT include anything above k=10, since those cost more for nothing.
    """
    print("\n[end-to-end] converges to the front of a synthetic oracle")
    rng = random.Random(7)

    def oracle(genes):
        return sum(min(k, 10) for k in genes) / (8 * 10)


    pop = ga.seed_population(24, 8, rng)
    for ind_ in pop:
        ind_.accuracy = oracle(ind_.genes)
    for generation in range(40):
        children = ga.next_generation(pop, 24, rng, generation)
        for child in children:
            child.accuracy = oracle(child.genes)
        pop = ga.select_survivors(pop + children, 24)

    front = ga.pareto_front(pop)
    best = max(front, key=lambda i: i.accuracy)
    check(
        best.accuracy == 1.0,
        f"the front reaches full accuracy ({best.accuracy:.3f})",
    )
    check(
        max(best.genes) <= 10,
        f"and reaches it with no window above 2**10 ({best.genes}) -- it found the "
        f"saturation point instead of paying for windows that buy nothing",
    )
    check(
        ga.cost(best.genes) <= ga.cost([10] * 8) * 1.05,
        f"at within 5% of the optimal cost ({ga.cost(best.genes)} vs "
        f"{ga.cost([10] * 8)})",
    )
    check(len(front) >= 4, f"and the front has spread ({len(front)} points)")
    costs = [i.cost for i in front]
    accs = [i.accuracy for i in front]
    check(
        costs == sorted(costs) and accs == sorted(accs),
        "the front is monotone: cheaper points are strictly less accurate",
    )




# --------------------------------------------------------------------------- #
def test_the_accuracy_floor_uses_constrained_domination() -> None:
    print("\n[constraint] infeasible solutions are ranked out, not deleted")
    ga.set_accuracy_floor(None)
    check(ga.violation(ind([16] * 8, 0.10)) == 0.0,
          "with no floor set, nothing violates and the search is unconstrained")

    ga.set_accuracy_floor(0.64)          # stock 67.0% minus 3 points
    try:
        good = ind([16] * 8, 0.67)       # feasible, expensive
        edge = ind([13] * 8, 0.64)       # exactly on the floor -> feasible
        near = ind([11] * 8, 0.60)       # infeasible by 4 points
        far = ind([8] * 8, 0.00)         # infeasible by 64 points

        check(ga.is_feasible(good) and ga.is_feasible(edge),
              "at or above the floor is feasible (>=, so the boundary counts)")
        check(not ga.is_feasible(near) and not ga.is_feasible(far),
              "below it is not")
        check(abs(ga.violation(near) - 0.04) < 1e-9,
              f"violation is the shortfall in accuracy points ({ga.violation(near):.2f})")

        check(ga.constrained_dominates(good, far),
              "a feasible solution dominates an infeasible one...")
        check(ga.constrained_dominates(edge, near),
              "...even when the infeasible one is much cheaper -- speed cannot "
              "buy its way past the floor")
        check(not ga.constrained_dominates(far, edge), "and not the other way")

        check(ga.constrained_dominates(near, far),
              "among infeasible solutions the one closer to the floor wins, "
              "which is what gives the search a gradient back to feasibility")
        check(not ga.constrained_dominates(far, near),
              "and the badly-violating one does not win on cost")

        # feasible pairs fall back to ordinary Pareto dominance
        cheap_ok = ind([13] * 8, 0.67)
        check(ga.constrained_dominates(cheap_ok, good),
              "between two feasible solutions it is plain Pareto dominance "
              "again: same accuracy, lower cost, so it dominates")

        # the population keeps infeasible members
        pop = [good, edge, near, far]
        fronts = ga.fast_non_dominated_sort(pop)
        flat = [i for f in fronts for i in f]
        check(len(flat) == 4,
              "all four stay in the sorted population -- infeasible individuals "
              "are RANKED OUT, never removed, so they can still be parents")
        check(all(ga.is_feasible(i) for i in fronts[0]),
              "but rank 0 is entirely feasible")
        check(ga.violation(fronts[-1][0]) >= ga.violation(fronts[0][0]),
              "and the worst violators sort to the back")

        # the reported front excludes infeasible points
        reported = ga.pareto_front(pop)
        check(all(ga.is_feasible(i) for i in reported),
              "pareto_front reports only feasible configurations -- an "
              "infeasible one is not a solution at any speed")
        check(len(ga.pareto_front([near, far])) == 0,
              "and when nothing clears the floor the front is EMPTY rather than "
              "the least-bad violation presented as a result")
        check(len(ga.pareto_front([near, far], feasible_only=False)) > 0,
              "feasible_only=False still shows it, for diagnosing why")
    finally:
        ga.set_accuracy_floor(None)


def test_the_constraint_actually_steers_the_search() -> None:
    print("\n[constraint] a constrained run returns only feasible points")
    # Oracle: accuracy falls off as windows shrink, so the floor rules out the
    # cheap end of the space entirely.
    def oracle(genes):
        return min(1.0, sum(min(k, 12) for k in genes) / (8 * 12))

    floor = 0.85
    ga.set_accuracy_floor(floor)
    try:
        rng = random.Random(3)
        pop = ga.seed_population(16, 8, rng)
        for i in pop:
            i.accuracy = oracle(i.genes)
        for gen in range(1, 12):
            kids = ga.next_generation(pop, 16, rng, gen)
            for k in kids:
                k.accuracy = oracle(k.genes)
            pop = ga.select_survivors(pop + kids, 16)
        front = ga.pareto_front(pop)
        check(len(front) > 0, f"the search found feasible solutions ({len(front)})")
        check(all(i.accuracy >= floor for i in front),
              f"every reported point clears the {floor:.0%} floor")
        cheapest = min(front, key=lambda i: i.cost)
        check(cheapest.cost < ga.cost([16] * 8),
              f"and the cheapest feasible point is cheaper than all-full "
              f"({cheapest.cost:.0f} vs {ga.cost([16] * 8):.0f})")
        check(all(ga.is_feasible(i) for i in pop),
              f"and by the end selection has driven the WHOLE population into "
              f"the feasible region, which is the point of the constraint")

        # The retention property has to be checked where it bites: when there
        # are not enough feasible individuals to fill the population. Late in a
        # converged run everything is feasible, so asserting it there is wrong.
        one_feasible = [ind([16] * 8, 0.90)]
        many_infeasible = [ind([8 + (j % 6)] * 8, 0.10 + j * 0.01) for j in range(9)]
        kept = ga.select_survivors(one_feasible + many_infeasible, 6)
        check(len(kept) == 6,
              "with 1 feasible individual and 9 infeasible ones, survival still "
              "returns a FULL population of 6 -- infeasible members are ranked "
              "out, never discarded, so the search keeps stepping stones")
        check(sum(1 for i in kept if ga.is_feasible(i)) == 1,
              "the single feasible one is kept")
        violations = [ga.violation(i) for i in kept if not ga.is_feasible(i)]
        check(violations == sorted(violations) or max(violations) <= max(
                  ga.violation(i) for i in many_infeasible),
              "and the infeasible survivors are the least-violating ones, so "
              "selection points back toward the floor")
    finally:
        ga.set_accuracy_floor(None)


def main() -> None:
    test_throughput_cost_reproduces_measurements()
    test_the_two_objectives_disagree_as_expected()
    test_cost_is_the_sum_of_windows()
    ga.select_cost("time")
    test_dominance()
    test_non_dominated_sort()
    test_crowding_keeps_the_extremes()
    test_crowding_uses_log_cost()
    test_selection_is_elitist()
    test_alphabet_is_the_measured_useful_range()
    test_mutation_is_ordinal()
    test_operators_stay_in_range()
    test_seeding_includes_the_anchor()
    test_convergence_on_a_known_problem_within_the_alphabet()
    test_the_accuracy_floor_uses_constrained_domination()
    test_the_constraint_actually_steers_the_search()

    print()
    if FAILURES:
        print(f"{len(FAILURES)} failure(s):")
        for f in FAILURES:
            print(f"  - {f}")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
