"""Estimating decode tokens/s from a per-layer window vector.

Fitted to measurements taken 2026-09-08 (see `throughput/README.md`): 16
sequences of 128 prompt tokens generating to 65,536 total, batch 16, one A100
80GB, all eight full-attention layers cropped uniformly, windows of 256 / 512 /
1024 / 2048 / 4096 / 8192 / 16384 plus the full-attention baseline. The raw data
is the JSON `throughput/benchmark_speed.py` writes.

## The model

Two facts do the work.

**A window does not read `W` keys, it reads `min(t, W)`** at generated position
`t`. Averaged over a run from 128 to 65,536 tokens that is `avg_keys(W)`, which
equals `W` for small windows and saturates at 32,832 (the mean sequence length)
for wide ones.

**The windowed kernel is ~3.8x more expensive per key than the full-attention
path.** FlashAttention's paged windowed path costs 0.0099 s per key per layer
per 1M tokens; the unwindowed path costs 0.0026. Full attention reads far more
keys but reads them much more efficiently.

    time_per_1M(config) = C + sum over layers of g(k)

    g(k)  = BETA_WINDOW * avg_keys(2**k)     for a cropped layer  (k < 16)
    g(16) = BETA_FULL   * avg_keys(inf)      for a full layer

Fitted over all seven windowed measurements the worst residual is **0.67%**.

## The consequence, which is measured and not extrapolated

A full-attention layer costs 86.4 s per 1M tokens. At the windowed path's price
per key that buys **~8,700 keys**. So a window wider than that is *slower than
not cropping at all* -- and this is confirmed directly:

    W = 16,384  ->  598.2 tok/s      (reads 14,364 keys on average)
    full        ->  816.4 tok/s      (reads 32,832 keys on average)

A 16k window is **27% slower** than full attention while attending to less than
half as much. An earlier version of this model capped a cropped layer's cost at
the full-attention cost, on the reasoning that a window can never be worse than
no window. That was wrong: the window is not free, and the cap predicted 816
tok/s where 598 was measured.

**Cost is therefore not monotone in `k`.** It rises to a maximum around k=15 and
then *drops* at k=16, because k=16 switches kernels. A search over `k` needs to
know that k=14 and k=15 are dominated by k=16 -- strictly worse on both
objectives -- which a token-count objective cannot express.

## Per-model fits

`PLAIN` and `PREFIX` are **Qwen3.5-4B only**. Every other model gets its own fit,
measured on that model and stored as JSON by `throughput/fit_model.py`;
load it with `load_fit`. Nothing carries over between models -- the 27B spends
~80% of a decode step outside attention, so the 4B coefficients misprice it.

A fitted model adds `per_layer`, a constant cost per cropped layer. Under SnapKV
that constant absorbs the budget (`beta_window * budget`, fixed for a fit) plus
the vote-and-gather overhead, so a search using such a fit must pass
`extra_keys=0` -- the budget is already priced.

## Scope

Tied to this benchmark's shape: decode only, 64k generation, batch 16, one GPU,
this model. `avg_keys` depends on the generation length, so the numbers do not
transfer unchanged to a different context length -- the *ratios* between
configurations are what the search needs and those are far more portable than
the absolute tokens/s.
"""

from __future__ import annotations

import json
from pathlib import Path

# The generation profile the model was measured on.
PROMPT_TOKENS = 128
TOTAL_TOKENS = 65_536

KMAX = 16
# Every window from 256 to 16384 was measured; nothing here is extrapolated
# except k values between the measured octaves, which the linear form covers.
FITTED_KEY_RANGE = (256, 16_384)

PLAIN = {
    "beta_window": 0.009893,  # s per key per layer per 1M tokens, windowed path
    "beta_full": 0.002632,    # s per key per layer per 1M tokens, full path
    "fixed": 533.6,           # s per 1M tokens not attributable to the windows
    "label": "plain SWA",
}
# The retained-prefix arm, refitted on its own seven windows (worst residual
# 0.70%). The mechanism -- a second attention call, the log-sum-exp
# merge, and a KV cache that is not shrunk -- costs a near-constant
# -1.3% of throughput across the whole range, which is why
# the coefficients differ from PLAIN only slightly.
PREFIX = {
    "beta_window": 0.009913,
    "beta_full": 0.002595,
    "fixed": 543.3,
    "label": "SWA + 128-token retained prefix",
}


def avg_keys(window: int) -> float:
    """Mean keys read per query over the generation, for a given window.

    At generated position `t` a window of `W` admits `min(t, W)` keys, so the
    mean over the run is not `W` -- it is below `W` for wide windows, because
    early in the generation there are not yet `W` tokens to attend to.
    """
    w = min(window, TOTAL_TOKENS)
    span = TOTAL_TOKENS - PROMPT_TOKENS
    if w >= TOTAL_TOKENS:
        return (PROMPT_TOKENS + TOTAL_TOKENS) / 2
    return ((w**2 - PROMPT_TOKENS**2) / 2 + w * (TOTAL_TOKENS - w)) / span


def layer_cost(k: int, model: dict = PLAIN, extra_keys: int = 0) -> float:
    """Seconds per 1M generated tokens attributable to one layer at window 2**k.

    Note this is **not monotone** in k: a full-attention layer (k=16) is cheaper
    than a 16384- or 32768-token window, because it uses a different and much
    more efficient kernel. That is measured, not assumed.

    `extra_keys` are keys a *cropped* layer reads on top of its window, and is
    how a SnapKV budget is priced: a cropped layer attends to its window plus
    the placed budget, so a configuration that crops more layers pays the budget
    more times. Leaving this at 0 for a SnapKV search would make the model
    over-reward aggressive cropping, because the budget would be free. A
    full-attention layer is unaffected -- nothing is placed there.
    """
    if k >= KMAX:
        return model["beta_full"] * avg_keys(TOTAL_TOKENS)
    return model.get("per_layer", 0.0) + model["beta_window"] * (avg_keys(2**k) + extra_keys)


def time_per_1m(genes: list[int], model: dict = PLAIN, extra_keys: int = 0) -> float:
    """Estimated seconds to generate 1M tokens for this configuration."""
    return model["fixed"] + sum(layer_cost(k, model, extra_keys) for k in genes)


def tokens_per_s(genes: list[int], model: dict = PLAIN, extra_keys: int = 0) -> float:
    """Estimated decode throughput, tokens/s."""
    return 1e6 / time_per_1m(genes, model, extra_keys)


def speedup(genes: list[int], model: dict = PLAIN, extra_keys: int = 0) -> float:
    """Estimated throughput relative to the all-full-attention model."""
    return (time_per_1m([KMAX] * len(genes), model)
            / time_per_1m(genes, model, extra_keys))


def breakeven_keys(model: dict = PLAIN) -> float:
    """The number of attended keys whose windowed cost equals a full layer's.

    Cropping a layer to a window that reads more keys than this is *slower* than
    leaving it at full attention.
    """
    return (model["beta_full"] * avg_keys(TOTAL_TOKENS)) / model["beta_window"]


def dominated_k(model: dict = PLAIN) -> list[int]:
    """The k values that are strictly worse than full attention on both counts.

    These crop the layer -- so they can only cost accuracy -- while also costing
    more time than not cropping. A search should never keep them.
    """
    full = layer_cost(KMAX, model)
    return [k for k in range(KMAX) if layer_cost(k, model) > full]


def cropped_breakeven_keys(model: dict) -> float:
    """Like `breakeven_keys`, but net of a fitted model's `per_layer` constant."""
    return ((model["beta_full"] * avg_keys(TOTAL_TOKENS) - model.get("per_layer", 0.0))
            / model["beta_window"])


def ceiling(n_layers: int, model: dict, k: int = 8) -> float:
    """Speedup with every layer cropped to 2**k -- the smallest window searched."""
    return time_per_1m([KMAX] * n_layers, model) / time_per_1m([k] * n_layers, model)


def load_fit(path: str | Path) -> dict:
    """A per-model fit written by `throughput/fit_model.py`."""
    fit = json.loads(Path(path).read_text())
    if (fit.get("prompt_tokens"), fit.get("total_tokens")) != (PROMPT_TOKENS, TOTAL_TOKENS):
        raise ValueError(f"{path} was fitted on a different generation profile")
    return fit


def fit(rows: list[tuple[list[int], float]], snapkv_budget: int = 0) -> dict:
    """Least-squares fit of one model's cost function.

    `rows` are (genes, measured decode tokens/s). Because n_cropped + n_full is
    the layer count, only three quantities are identifiable:

        time_per_1M = T_stock + sum over cropped layers of (d + beta_window * avg_keys(W))

    T_stock is the stock model's time, d the per-crop constant net of the full
    layer it replaces. Everything the search needs -- speedups, the break-even
    window, the ceiling -- depends only on these. To express them in the
    `fixed / per_layer / beta_full` form, the SnapKV budget is priced at the
    windowed per-key rate (per_layer = beta_window * budget); that choice moves
    cost between `fixed` and the layers but changes no prediction.
    Needs the stock model plus at least two distinct cropped windows.
    """
    import numpy as np

    n = len(rows[0][0])
    design, target = [], []
    for genes, tps in rows:
        cropped = [k for k in genes if k < KMAX]
        design.append([1.0, len(cropped), sum(avg_keys(2**k) for k in cropped)])
        target.append(1e6 / tps)
    a, t = np.array(design), np.array(target)
    if np.linalg.matrix_rank(a) < 3:
        raise ValueError("fit rows need the stock model and >= 2 cropped windows")
    t_stock, d, beta_window = (float(x) for x in np.linalg.lstsq(a, t, rcond=None)[0])
    per_layer = beta_window * snapkv_budget
    full_layer = per_layer - d
    return {"fixed": t_stock - n * full_layer, "per_layer": per_layer,
            "beta_window": beta_window, "beta_full": full_layer / avg_keys(TOTAL_TOKENS),
            "prompt_tokens": PROMPT_TOKENS, "total_tokens": TOTAL_TOKENS}


def extrapolated(genes: list[int]) -> bool:
    """Whether any layer's window falls outside the measured 256-16384 range."""
    low, high = FITTED_KEY_RANGE
    return any(k < KMAX and not (low <= 2**k <= high) for k in genes)


def describe(genes: list[int], model: dict = PLAIN) -> str:
    windows = ["full" if k >= KMAX else str(2**k) for k in genes]
    return (
        f"{'-'.join(map(str, genes))}: [{', '.join(windows)}] -> "
        f"{tokens_per_s(genes, model):.1f} tok/s ({speedup(genes, model):.2f}x)"
        + ("  [outside fitted range]" if extrapolated(genes) else "")
    )


# ---------------------------------------------------------------- Quest

def load_quest_fit(path: str | Path) -> dict:
    """A Quest cost table written by `throughput/quest_cost_bench.py`."""
    fit = json.loads(Path(path).read_text())
    if (fit.get("prompt_tokens"), fit.get("total_tokens")) != (PROMPT_TOKENS, TOTAL_TOKENS):
        raise ValueError(f"{path} was measured on a different generation profile")
    return fit


def quest_layer_cost(k: int, budget: int, qfit: dict) -> float:
    """s per 1M tokens of one layer: full attention at k=16, else Quest with
    window 2**k and this budget (measured grid, windows/budgets 256..4096)."""
    if k >= KMAX:
        return qfit["full_layer_s_per_1m"]
    return qfit["quest_layer_s_per_1m"][f"{2**k},{int(budget)}"]


def quest_time_per_1m(genes: list[int], budgets, qfit: dict) -> float:
    """Estimated s per 1M tokens. `budgets` is one value for every layer or a
    list, one per layer. Stock time minus each Quest layer's saving."""
    bl = budgets if isinstance(budgets, (list, tuple)) else [budgets] * len(genes)
    return qfit["stock_s_per_1m"] - sum(
        qfit["full_layer_s_per_1m"] - quest_layer_cost(k, b, qfit) for k, b in zip(genes, bl))
