"""NSGA-II over per-layer attention windows.

The phase-2 search optimised one layer at a time, backwards, against a single
accuracy constraint. That has two failures this replaces:

  * **It spends the budget badly.** It set layer 31 to a 1-token window first,
    because that was free in isolation, and a window of 1 saves almost nothing:
    cost `16-16-16-0` is 196,609 tokens while `16-15-15-15` is 163,840. A
    cheaper configuration was unreachable because the greedy step had already
    committed.
  * **It conditions every later decision on the earlier ones.** Layer 27 cropped
    alone costs *nothing* (+3.0%); cropped after layer 31 it costs 30 points.
    The greedy order measured the second number and concluded layer 27 needs
    full attention.

So: a population search over whole configurations, with two objectives.

    cost     = estimated seconds to generate 1M tokens                [minimise]
    accuracy = the task score of that configuration                   [maximise]

The cost objective is `throughput_model.time_per_1m`, fitted to measured
tokens/s. It replaces the earlier `sum of 2**k` (still available as
`window_sum`, and selectable, so older runs stay reproducible). The reason for
the change is that a token count misprices the space at both ends:

  * A **1-token** window looks 2048x cheaper than a 2048-token one. In seconds it
    is only 18.9 s/layer cheaper out of 85.8 -- almost all of the throughput win
    comes from cropping *at all*, not from cropping hard.
  * A **16,384-token** window looks 4x cheaper than full attention. It is
    actually *no cheaper*: the windowed kernel costs 3.5x more per key than the
    full-attention path, so the two break even at ~9,300 keys and a wider window
    is worse than not cropping. A token-count objective would happily spend the
    search in a region that cannot pay.

Nothing is held fixed and nothing is decided in sequence, so an interaction
between two layers is visible to the search as a property of the individual that
contains both.

**A note on scale.** Crowding distance is computed on `log2(cost)`. That
mattered for the `window_sum` objective, which spans five orders of magnitude
(8 to 524,288) and would otherwise have given every cheap configuration
negligible diversity credit. Under the time objective the range is only ~2.3x
(539 s to 1,225 s) and log versus linear is near-identical, so the choice is now
harmless rather than load-bearing. Pareto *dominance* is scale-invariant either
way, so the front itself never depended on this.

Pure Python: no torch, no model, no GPU. The expensive part -- turning an
individual into an accuracy -- is injected by the caller.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

# The search alphabet: seven ordinal steps, the last of which IS full attention.
#
# Derived from the throughput measurements rather than chosen. Below k=8 there is
# nothing left to save -- a 1-token window is only 2.5 s/layer cheaper than a
# 256-token one, out of a full layer's 86 s -- and k=14 (16,384) and k=15
# (32,768) are *strictly dominated*: they crop the model, so they can only cost
# accuracy, while also running SLOWER than full attention (measured: a uniform
# 16,384-token window gives 598 tok/s against full attention's 816). That leaves
# windows of 256-8192 plus full attention.
#
# 7**8 = 5.7M configurations against the old 17**8 = 6.9 billion: a 1,200x
# reduction obtained purely from the throughput data, with no accuracy
# information involved.
#
# Full attention is labelled **16**, not 14, deliberately. `encoding.py` maps
# `k < 16` to a `2**k` window and `k == 16` to "leave the layer alone", so a gene
# of 14 would silently mean a 16,384-token window -- precisely the configuration
# this alphabet exists to exclude. Keeping 16 also keeps run filenames and every
# cached result consistent. In ordinal terms it is simply the seventh step.
ALPHABET = (8, 9, 10, 11, 12, 13, 16)
FULL = ALPHABET[-1]
KMIN, KMAX = ALPHABET[0], ALPHABET[-1]
_INDEX = {k: i for i, k in enumerate(ALPHABET)}


def set_alphabet(ks: list[int]) -> None:
    """Replace the alphabet with a model's own, from its throughput fit.

    The default above is the 4B's; another model's break-even window differs.
    Must end in full attention (16) and is set once, before the search starts.
    """
    global ALPHABET, FULL, KMIN, KMAX, _INDEX
    ks = tuple(sorted(set(ks)))
    if ks[-1] != 16:
        raise ValueError(f"alphabet must end in full attention (16): {ks}")
    ALPHABET, FULL, KMIN, KMAX = ks, ks[-1], ks[0], ks[-1]
    _INDEX = {k: i for i, k in enumerate(ALPHABET)}


# Pair mode (Quest window + budget per layer): the genome is PAIR_N window genes
# followed by PAIR_N budget genes. Budget genes use BUDGET_ALPHABET; a full-
# attention layer's budget gene is meaningless and is pinned to CANON_BUDGET so
# equivalent configurations share one cache entry.
PAIR_N = 0
BUDGET_ALPHABET: tuple = ()
CANON_BUDGET = 10


def set_pair_mode(n_layers: int, budget_alphabet: tuple, canon: int = 10) -> None:
    global PAIR_N, BUDGET_ALPHABET, CANON_BUDGET
    PAIR_N, BUDGET_ALPHABET, CANON_BUDGET = n_layers, tuple(budget_alphabet), canon


def canonical(genes: list[int]) -> list[int]:
    if not PAIR_N:
        return list(genes)
    g = list(genes)
    for i in range(PAIR_N):
        if g[i] >= FULL:
            g[PAIR_N + i] = CANON_BUDGET
    return g


def windows_of(genes: list[int]) -> list[int]:
    return list(genes[:PAIR_N]) if PAIR_N else list(genes)


def stock_genes(n_layers: int) -> list[int]:
    return [FULL] * n_layers + ([CANON_BUDGET] * n_layers if PAIR_N else [])


def alphabet_for(position: int) -> tuple:
    return BUDGET_ALPHABET if PAIR_N and position >= PAIR_N else ALPHABET


def alphabet_index(k: int) -> int:
    """Position of `k` in the search alphabet, for ordinal moves.

    A value outside the alphabet is snapped, which is what lets a configuration
    measured outside the search space (an old result, an explicitly requested
    vector) still be used as a parent.

    Snapping is *not* to the nearest value. Anything at or above the dominated
    region (k >= 14, a window of 16,384 or wider) snaps **up** to full attention,
    because full attention dominates those windows on both objectives at once --
    it is faster *and* it cannot lose accuracy. Nearest-value snapping would send
    k=14 down to 8192, i.e. to the one neighbour that is worse on both. Below the
    alphabet there is no such asymmetry, so k < 8 snaps to the narrowest window.
    """
    if k in _INDEX:
        return _INDEX[k]
    if k >= ALPHABET[-2]:
        return len(ALPHABET) - 1
    return min(range(len(ALPHABET)), key=lambda i: abs(ALPHABET[i] - k))


def describe_window(k: int) -> str:
    return "full" if k >= FULL else str(2**k)


def window_sum(genes: list[int]) -> int:
    """Total attended window across all layers, in tokens: sum of 2**k.

    The original cost objective. Kept so runs made against it stay reproducible,
    and because it is the right measure if the question is about attended tokens
    rather than about time.
    """
    return sum(2**k for k in genes)


def estimated_time(genes: list[int]) -> float:
    """Estimated seconds to generate 1M tokens -- the default cost objective."""
    from swa_bench import throughput_model

    return throughput_model.time_per_1m(
        genes, _THROUGHPUT_MODEL or throughput_model.PLAIN, _EXTRA_KEYS
    )


# The active cost function, and the hardware model behind it. Module-level
# because one search uses one cost model throughout; the driver sets it once
# from a command-line flag and every Individual then agrees on what "cost"
# means. `select_cost` is the only way it should be changed.
COST = estimated_time
_THROUGHPUT_MODEL = None  # set by select_cost; None means throughput_model.PLAIN
# Keys every cropped layer reads beyond its window -- a SnapKV budget. 0 for
# plain SWA and for the retained-prefix arm, whose sinks are already absorbed
# into the PREFIX fit.
_EXTRA_KEYS = 0


def select_cost(kind: str = "time", *, prefix: bool = False,
                extra_keys: int = 0, fit: dict | None = None,
                quest_fit: dict | None = None, quest_budget: int = 0) -> None:
    """Choose the cost objective for this search.

    `kind="time"` uses the fitted throughput model (seconds per 1M tokens);
    `kind="window-sum"` uses the total attended tokens. `prefix` selects the
    arm of the throughput measurement -- the retained-prefix path costs about
    1.7% more, which is small but should not be silently wrong.

    `extra_keys` prices a SnapKV budget: every cropped layer reads that many
    keys on top of its window, so cropping one more layer costs the budget one
    more time. Without it the search treats placement as free and prefers
    configurations that crop everything.

    `fit` is a per-model fit from `throughput_model.load_fit`; it overrides
    `prefix`, and its budget is already priced, so `extra_keys` must be 0.
    """
    global COST, _THROUGHPUT_MODEL, _EXTRA_KEYS
    from swa_bench import throughput_model

    _EXTRA_KEYS = int(extra_keys)
    if kind == "quest-pair":
        from swa_bench import throughput_model as _tm

        COST = lambda genes: _tm.quest_time_per_1m(
            genes[:PAIR_N], [2 ** b for b in genes[PAIR_N:]], quest_fit)
        _THROUGHPUT_MODEL = None
        return
    if kind == "quest":
        # Quest (quest_attention.py): each cropped layer costs its measured
        # (window, budget) entry; full layers cost the stock layer.
        from swa_bench import throughput_model as _tm

        COST = lambda genes: _tm.quest_time_per_1m(genes, quest_budget, quest_fit)
        _THROUGHPUT_MODEL = None
        return
    if kind == "window-sum":
        COST = window_sum
        _THROUGHPUT_MODEL = None
        return
    if kind != "time":
        raise ValueError(f"unknown cost objective {kind!r}; use 'time' or 'window-sum'")
    if fit is not None:
        if extra_keys:
            raise ValueError("a per-model fit already prices the SnapKV budget")
        _THROUGHPUT_MODEL = fit
    else:
        _THROUGHPUT_MODEL = throughput_model.PREFIX if prefix else throughput_model.PLAIN
    COST = estimated_time


def cost(genes: list[int]) -> float:
    """The active cost of a configuration. Lower is better."""
    return COST(genes)


@dataclass
class Individual:
    genes: list[int]
    accuracy: float | None = None
    rank: int = 0
    crowding: float = 0.0
    # Free-form record of where this individual came from, for the trace.
    origin: str = ""
    metrics: dict = field(default_factory=dict)

    @property
    def cost(self) -> float:
        return cost(self.genes)

    @property
    def tokens_per_s(self) -> float:
        """Estimated throughput, for reporting.

        Prices the same `_EXTRA_KEYS` the cost objective does. Without that the
        reported tok/s disagreed with the cost column it was printed beside --
        an all-8192 candidate showed 567 tok/s next to a cost of 2,089 s/1M,
        which implies 479.
        """
        from swa_bench import throughput_model

        if COST is not window_sum and _THROUGHPUT_MODEL is None and COST is not estimated_time:
            return 1e6 / self.cost          # a time-valued cost (Quest)
        return throughput_model.tokens_per_s(
            self.genes, _THROUGHPUT_MODEL or throughput_model.PLAIN, _EXTRA_KEYS
        )

    @property
    def key(self) -> tuple:
        return tuple(self.genes)

    def __repr__(self) -> str:
        acc = "?" if self.accuracy is None else f"{self.accuracy:.3f}"
        return (f"<{'-'.join(map(str, self.genes))} "
                f"cost={self.cost:.1f} acc={acc}>")


# --------------------------------------------------------------------------- #
# The accuracy constraint.
#
# A configuration more than `tolerance` below the stock model's accuracy is not
# a solution at any speed, so it must not be reported on the front. The question
# is what to do with it *during* the search, and simply deleting it is the wrong
# answer here: on this task almost everything is infeasible, so a search that
# discards infeasible children spends most of its generations regenerating
# random vectors and never learns which direction leads back to feasibility.
#
# So: Deb's **constrained-domination** (the same paper as NSGA-II itself,
# Deb/Pratap/Agarwal/Meyarivan 2002). Infeasible individuals stay in the
# population but can never outrank a feasible one, and among themselves they are
# ordered by how badly they violate:
#
#   a constrained-dominates b  if   a feasible and b infeasible
#                              or   both infeasible and a violates less
#                              or   both feasible and a dominates b normally
#
# Two properties make this the right choice rather than just the conventional
# one. It needs no penalty coefficient to tune -- a penalty function would trade
# seconds against accuracy points on an arbitrary exchange rate. And the
# violation ordering gives the search a gradient through infeasible space: a
# child at 60% ranks above one at 40%, so selection pressure points back toward
# the feasible region instead of treating every failure as equally dead.
#
# `MIN_ACCURACY = None` disables the constraint, and every function below then
# reduces exactly to unconstrained NSGA-II.
MIN_ACCURACY: float | None = None


def set_accuracy_floor(value: float | None) -> None:
    """Set the hard accuracy floor. `None` disables the constraint."""
    global MIN_ACCURACY
    MIN_ACCURACY = value


# Multi-task objective: {task: floor}. When set, feasibility needs EVERY task
# at or above its own floor (so a loss on one task cannot hide behind the mean),
# and the violation is the summed shortfall. Scores live in
# `ind.metrics["task_scores"]`.
TASK_FLOORS: dict | None = None


def set_task_floors(floors: dict | None) -> None:
    global TASK_FLOORS
    TASK_FLOORS = floors


def violation(ind: Individual) -> float:
    """How far below the floor, in accuracy points. 0.0 means feasible."""
    if ind.accuracy is None:
        return 0.0
    if TASK_FLOORS is not None:
        scores = ind.metrics.get("task_scores", {})
        return sum(max(0.0, f - scores.get(t, 0.0)) for t, f in TASK_FLOORS.items())
    if MIN_ACCURACY is None:
        return 0.0
    return max(0.0, MIN_ACCURACY - ind.accuracy)


def is_feasible(ind: Individual) -> bool:
    return violation(ind) == 0.0


def constrained_dominates(a: Individual, b: Individual) -> bool:
    """Deb's constrained-domination. See the block comment above."""
    va, vb = violation(a), violation(b)
    if va == 0.0 and vb > 0.0:
        return True
    if va > 0.0 and vb == 0.0:
        return False
    if va > 0.0 and vb > 0.0:
        return va < vb
    return dominates(a, b)


def dominates(a: Individual, b: Individual) -> bool:
    """`a` dominates `b`: no worse on both objectives, strictly better on one.

    Minimising cost, maximising accuracy. This is the *unconstrained* relation;
    the search uses `constrained_dominates`, which falls back to this once both
    individuals are feasible.
    """
    if a.accuracy is None or b.accuracy is None:
        raise ValueError("cannot compare unevaluated individuals")
    better_cost = a.cost < b.cost
    better_acc = a.accuracy > b.accuracy
    worse_cost = a.cost > b.cost
    worse_acc = a.accuracy < b.accuracy
    return not (worse_cost or worse_acc) and (better_cost or better_acc)


def fast_non_dominated_sort(pop: list[Individual]) -> list[list[Individual]]:
    """Deb's fast non-dominated sort. Returns fronts, best first."""
    dominated_by: dict[int, list[int]] = {i: [] for i in range(len(pop))}
    domination_count = [0] * len(pop)
    fronts: list[list[int]] = [[]]

    for i in range(len(pop)):
        for j in range(len(pop)):
            if i == j:
                continue
            if constrained_dominates(pop[i], pop[j]):
                dominated_by[i].append(j)
            elif constrained_dominates(pop[j], pop[i]):
                domination_count[i] += 1
        if domination_count[i] == 0:
            fronts[0].append(i)

    current = 0
    while fronts[current]:
        nxt: list[int] = []
        for i in fronts[current]:
            for j in dominated_by[i]:
                domination_count[j] -= 1
                if domination_count[j] == 0:
                    nxt.append(j)
        current += 1
        fronts.append(nxt)
    fronts.pop()

    for rank, front in enumerate(fronts):
        for i in front:
            pop[i].rank = rank
    return [[pop[i] for i in front] for front in fronts]


def crowding_distance(front: list[Individual]) -> None:
    """Assign crowding distance in place, on (log2 cost, accuracy).

    Boundary individuals get infinite distance so the extremes of the front are
    never discarded -- that is what keeps both the cheapest and the most accurate
    configuration in the population.
    """
    for ind in front:
        ind.crowding = 0.0
    if len(front) <= 2:
        for ind in front:
            ind.crowding = math.inf
        return

    for getter in (lambda i: math.log2(i.cost), lambda i: i.accuracy):
        front.sort(key=getter)
        low, high = getter(front[0]), getter(front[-1])
        front[0].crowding = front[-1].crowding = math.inf
        span = high - low
        if span <= 0:
            continue
        for position in range(1, len(front) - 1):
            if front[position].crowding is math.inf:
                continue
            front[position].crowding += (
                getter(front[position + 1]) - getter(front[position - 1])
            ) / span


def crowded_compare(a: Individual, b: Individual) -> Individual:
    """Lower rank wins; within a rank, the less crowded one wins."""
    if a.rank != b.rank:
        return a if a.rank < b.rank else b
    return a if a.crowding > b.crowding else b


def tournament(pop: list[Individual], rng: random.Random) -> Individual:
    return crowded_compare(rng.choice(pop), rng.choice(pop))


def crossover(
    a: list[int], b: list[int], rng: random.Random, rate: float = 0.9
) -> tuple[list[int], list[int]]:
    """Uniform per-gene crossover.

    Uniform rather than one-point because a layer's window has no meaningful
    neighbour relation along the vector -- layer 15 and layer 19 are not
    adjacent in any sense the objectives care about, so preserving contiguous
    blocks buys nothing.
    """
    if rng.random() > rate:
        return list(a), list(b)
    child_a, child_b = [], []
    for gene_a, gene_b in zip(a, b):
        if rng.random() < 0.5:
            child_a.append(gene_a)
            child_b.append(gene_b)
        else:
            child_a.append(gene_b)
            child_b.append(gene_a)
    return child_a, child_b


def mutate(
    genes: list[int],
    rng: random.Random,
    rate: float | None = None,
    step_two: float = 0.25,
) -> list[int]:
    """Per-gene mutation: step one position along the alphabet, up or down.

    **Ordinal, not uniform.** A mutation moves a layer to an *adjacent* window
    size -- 1024 becomes 512 or 2048, and 8192 becomes 4096 or full attention --
    rather than resampling from the whole alphabet. Two reasons:

      * The objectives are smooth in this ordering. Cost is monotone across
        `ALPHABET[:-1]` and accuracy varies gradually with window size, so a
        neighbouring value is a small move in both objectives and the search can
        actually hill-climb. A uniform resample is a large random jump in both,
        which on the previous run meant most offspring were far off the front.
      * Full attention is one step from an 8192-token window, which is the trade
        that matters: those two differ by 10 s/layer, so the search should be able
        to cross between them freely.

    `step_two` gives a minority of mutations a two-position jump, so the operator
    can still cross a local dip without needing two generations to do it. There
    is no uniform-resample branch any more: with a 7-value alphabet the space is
    small enough that adjacency plus crossover explores it, and resampling was
    only ever there to escape a 17**8 space.
    """
    rate = 1.0 / len(genes) if rate is None else rate
    out = list(genes)
    for i in range(len(out)):
        if rng.random() >= rate:
            continue
        size = 2 if rng.random() < step_two else 1
        alpha = alphabet_for(i)
        if alpha is ALPHABET:
            index = alphabet_index(out[i]) + rng.choice((-size, size))
        else:
            index = alpha.index(out[i]) + rng.choice((-size, size))
        out[i] = alpha[max(0, min(len(alpha) - 1, index))]
    return canonical(out)


def seed_population(
    size: int,
    n_layers: int,
    rng: random.Random,
    extra: list[list[int]] | None = None,
) -> list[Individual]:
    """The starting population.

    The all-full individual is included deliberately: it is the accuracy anchor
    the front is measured against, and without it the search can converge to a
    front whose best accuracy is unknown relative to the stock model. A uniform
    ladder gives the front something to interpolate from on the first
    generation, and the rest is random so the search does not start biased
    toward uniform vectors -- which is the shape the greedy search was
    structurally unable to leave.

    `extra` injects known-good vectors right after the anchor. This is worth
    doing whenever a previous search or a hand-built configuration already beat
    the field: a good parent in generation 0 propagates through crossover
    immediately, whereas the search would otherwise have to rediscover it. Genes
    are snapped into the alphabet (`alphabet_index`), so a vector measured under
    the old 0..16 space can still be seeded -- it arrives as its nearest legal
    neighbour, upward for the dominated wide windows.
    """
    if PAIR_N:
        return _seed_pairs(size, n_layers, rng, extra)
    seeds = [Individual([FULL] * n_layers, origin="seed:all-full")]
    for genes in extra or []:
        if len(genes) != n_layers:
            raise ValueError(
                f"seed vector {genes} has {len(genes)} entries, expected {n_layers}"
            )
        snapped = [ALPHABET[alphabet_index(k)] for k in genes]
        tag = "-".join(map(str, snapped))
        origin = "seed:given" if snapped == list(genes) else "seed:given-snapped"
        seeds.append(Individual(snapped, origin=f"{origin}:{tag}"))
    # One uniform ladder per window in the alphabet, cheapest last. With only
    # seven values these are cheap to include and they give the first generation
    # a spread along the cost axis to interpolate from.
    for k in reversed(ALPHABET[:-1]):
        seeds.append(Individual([k] * n_layers, origin=f"seed:uniform-{2**k}"))
    seeds = seeds[:size]
    while len(seeds) < size:
        seeds.append(
            Individual(
                [rng.choice(ALPHABET) for _ in range(n_layers)], origin="seed:random"
            )
        )
    return seeds


def _seed_pairs(size: int, n_layers: int, rng: random.Random,
                extra: list[list[int]] | None) -> list[Individual]:
    """Pair mode: stock, given seeds (2*n genes), then random pairs."""
    seeds = [Individual(stock_genes(n_layers), origin="seed:all-full")]
    for genes in extra or []:
        if len(genes) != 2 * n_layers:
            raise ValueError(f"pair seed {genes} needs {2 * n_layers} entries")
        seeds.append(Individual(canonical(genes), origin="seed:given"))
    seeds = seeds[:size]
    while len(seeds) < size:
        g = [rng.choice(ALPHABET) for _ in range(n_layers)] + \
            [rng.choice(BUDGET_ALPHABET) for _ in range(n_layers)]
        seeds.append(Individual(canonical(g), origin="seed:random"))
    return seeds


def next_generation(
    pop: list[Individual], size: int, rng: random.Random, generation: int
) -> list[Individual]:
    """Offspring by tournament selection, crossover and mutation."""
    children: list[Individual] = []
    while len(children) < size:
        parent_a = tournament(pop, rng)
        parent_b = tournament(pop, rng)
        genes_a, genes_b = crossover(parent_a.genes, parent_b.genes, rng)
        for genes in (mutate(genes_a, rng), mutate(genes_b, rng)):
            if len(children) < size:
                children.append(Individual(genes, origin=f"gen{generation}"))
    return children


def select_survivors(pop: list[Individual], size: int) -> list[Individual]:
    """Elitist truncation: fill by front, then by crowding within the last one."""
    fronts = fast_non_dominated_sort(pop)
    survivors: list[Individual] = []
    for front in fronts:
        crowding_distance(front)
        if len(survivors) + len(front) <= size:
            survivors.extend(front)
            continue
        front.sort(key=lambda i: i.crowding, reverse=True)
        survivors.extend(front[: size - len(survivors)])
        break
    return survivors


def pareto_front(pop: list[Individual], feasible_only: bool = True) -> list[Individual]:
    """The non-dominated set, ordered cheapest first.

    With a floor set, this reports only **feasible** points by default: an
    infeasible configuration is not a solution at any speed, so it does not
    belong on a front someone might read a recommendation off. Under
    constrained domination rank 0 is already all-feasible whenever any feasible
    individual exists, so the filter only matters in the degenerate case where
    nothing in the population clears the floor -- and there the honest answer is
    an empty front, not the least-bad violation dressed up as a result.

    `feasible_only=False` gives the unconstrained front, which is what you want
    when diagnosing *why* the search is not finding anything.
    """
    evaluated = [i for i in pop if i.accuracy is not None]
    if feasible_only and (MIN_ACCURACY is not None or TASK_FLOORS is not None):
        evaluated = [i for i in evaluated if is_feasible(i)]
    if not evaluated:
        return []
    front = fast_non_dominated_sort(evaluated)[0]
    # Deduplicate by genome. A parent that survives selection alongside an
    # identical child puts the same configuration on the front twice, which is
    # not wrong for the algorithm but is wrong for anything that *reads* the
    # front: `pick_best` choosing fastest / most accurate / balanced from a
    # front with duplicates can return the same vector under two labels and
    # deliver two configurations where three were asked for.
    seen: set[tuple[int, ...]] = set()
    unique = []
    for ind in front:
        key = tuple(ind.genes)
        if key not in seen:
            seen.add(key)
            unique.append(ind)
    return sorted(unique, key=lambda i: i.cost)
