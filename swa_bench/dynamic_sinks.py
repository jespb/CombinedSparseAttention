"""Choosing *where* to put attention sinks, from the model's own attention.

Approach 4 of the objectives: besides retaining the prompt prefix, keep sinks on
whichever parts of the sequence actually matter. The objectives leave the
criterion open ("I dont have a criteria on how to define whether a section of the
sequence is relevant"), so this module implements the criterion the literature
has converged on, and this docstring records why.

**The method is SnapKV's** (Li et al., NeurIPS 2024, arXiv:2404.14469), adapted
from "which keys to evict" to "where to put a sink":

  1. Take an *observation window* -- the last 16-64 queries of the prompt.
  2. Compute those queries' attention over the whole prefix.
  3. Sum across the observation queries to get one vote per key position.
  4. Max-pool the votes along position, so a high-scoring token pulls its
     neighbours in with it. SnapKV's reason: a token is rarely useful without
     its surrounding context, and pooling turns spiky votes into keepable spans.
  5. Keep the highest-scoring spans.

**Why detect once, at prefill, rather than re-detect every X tokens.** This is
the question the methodology section leaves open. SnapKV's central empirical
claim answers it: the attention allocation established during prefill stays
consistent across the tokens generated afterwards, which is exactly what makes a
prefill-time choice valid for the whole generation. It is also the only choice
that is *free*: re-detection needs the attention weights again, and those cost a
second attention pass over the context. For the task this project measures the
argument is even stronger -- with thinking disabled, BABILong answers are ~12
tokens, so there is almost no generation over which a prefill-time decision could
go stale. `redetect_interval` is left in the API for the long-generation case,
and `should_redetect` implements it, but the default is detect-once.

**Where this departs from SnapKV, and why.** SnapKV selects positions
*per attention head*. This project cannot: the sinks are realised as extra
`flash_attn_varlen_func` calls whose output is merged into the band's by
log-sum-exp (see `sink_attention.py`), and that path applies one set of key
ranges per *layer*, not per head. So head votes are reduced to a single per-layer
score (`head_reduce`), and selection is block-granular at vLLM's KV block size --
which on this model is 528 tokens, raised from the default so the attention page
is at least as large as the Mamba/GDN page. Block granularity is not a
concession: it is what lets a sink be expressed as a contiguous key range the
kernel can take, and it doubles as SnapKV's clustering.

Everything here is pure tensor arithmetic on scores that some caller obtained,
so it is testable without a GPU. Obtaining the votes from a live model is the
integration step and lives elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

# SnapKV's defaults, for the two knobs it names.
DEFAULT_OBSERVATION_WINDOW = 32
DEFAULT_POOL_KERNEL = 7


@dataclass(frozen=True)
class SinkPlan:
    """Which key ranges a layer should attend to besides its sliding window.

    `ranges` are half-open `[start, end)` token intervals, ascending and
    non-overlapping. `scores` is the block score behind each range, kept so a run
    can be explained afterwards rather than just trusted.
    """

    ranges: tuple[tuple[int, int], ...]
    scores: tuple[float, ...] = ()

    @property
    def num_tokens(self) -> int:
        return sum(end - start for start, end in self.ranges)

    def __bool__(self) -> bool:
        return bool(self.ranges)


def observation_votes(
    attention: torch.Tensor, observation_window: int = DEFAULT_OBSERVATION_WINDOW
) -> torch.Tensor:
    """One vote per key position, summed over the observation window's queries.

    `attention` is `[heads, queries, keys]` post-softmax weights for the prompt.
    Only the last `observation_window` queries vote, which is SnapKV's step 1-3:
    those are the queries whose attention pattern predicts what generation will
    need.
    """
    if attention.ndim != 3:
        raise ValueError(f"expected [heads, queries, keys], got {tuple(attention.shape)}")
    window = min(observation_window, attention.shape[1])
    return attention[:, -window:, :].sum(dim=1)


def pool_votes(votes: torch.Tensor, kernel: int = DEFAULT_POOL_KERNEL) -> torch.Tensor:
    """SnapKV's 1D max-pooling over positions, so votes become keepable spans.

    A kernel of 1 disables pooling. Even kernels are rounded up to odd so the
    window stays centred on the position it scores.
    """
    if kernel <= 1:
        return votes
    if kernel % 2 == 0:
        kernel += 1
    return torch.nn.functional.max_pool1d(
        votes.unsqueeze(0), kernel_size=kernel, stride=1, padding=kernel // 2
    ).squeeze(0)


def reduce_heads(votes: torch.Tensor, how: str = "normalised_sum") -> torch.Tensor:
    """Collapse per-head votes to one score per position.

    Necessary because the sink is applied per layer, not per head (see the module
    docstring). The default normalises each head's votes to sum to one before
    adding them, so a head that spreads its attention thinly over the whole
    context cannot outvote a head that points sharply at the answer. `sum` and
    `max` are provided for comparison: `max` keeps anything *some* head considers
    essential, which is the most conservative reading.
    """
    if how == "sum":
        return votes.sum(dim=0)
    if how == "max":
        return votes.max(dim=0).values
    if how == "normalised_sum":
        totals = votes.sum(dim=1, keepdim=True).clamp_min(torch.finfo(votes.dtype).tiny)
        return (votes / totals).sum(dim=0)
    raise ValueError(f"unknown head reduction {how!r}")


def block_scores(scores: torch.Tensor, block_size: int) -> torch.Tensor:
    """Aggregate per-position scores into per-block scores (max within a block).

    Max rather than mean: a block earns its place by containing something
    important, not by being uniformly warm. A 528-token block holding one
    critical fact would be averaged into the noise floor otherwise.
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    length = scores.shape[-1]
    blocks = (length + block_size - 1) // block_size
    padded = torch.full(
        (blocks * block_size,), float("-inf"), dtype=scores.dtype, device=scores.device
    )
    padded[:length] = scores
    return padded.view(blocks, block_size).max(dim=1).values


def select_sink_blocks(
    scores: torch.Tensor,
    budget_blocks: int,
    *,
    reserved: set[int] | None = None,
) -> list[int]:
    """The `budget_blocks` highest-scoring blocks, excluding `reserved`.

    `reserved` is what the layer can already see for free -- the blocks covered
    by its sliding window and by the retained prefix. Spending sink budget on
    those would buy nothing, so they are excluded rather than merely deprioritised.
    Ties break towards the earlier block, so the choice is deterministic.
    """
    if budget_blocks <= 0:
        return []
    reserved = reserved or set()
    candidates = [
        (index, float(score))
        for index, score in enumerate(scores.tolist())
        if index not in reserved and score != float("-inf")
    ]
    candidates.sort(key=lambda item: (-item[1], item[0]))
    return sorted(index for index, _ in candidates[:budget_blocks])


def blocks_to_ranges(
    blocks: list[int], block_size: int, sequence_length: int
) -> tuple[tuple[int, int], ...]:
    """Merge selected blocks into the fewest contiguous token ranges.

    Adjacent blocks become one range, because each range costs a separate
    attention call whose output has to be merged by log-sum-exp. Fewer, longer
    ranges is strictly cheaper for the same number of tokens.
    """
    if not blocks:
        return ()
    ranges: list[list[int]] = []
    for block in sorted(set(blocks)):
        start = block * block_size
        end = min((block + 1) * block_size, sequence_length)
        if end <= start:
            continue
        if ranges and ranges[-1][1] == start:
            ranges[-1][1] = end
        else:
            ranges.append([start, end])
    return tuple((start, end) for start, end in ranges)


def window_blocks(
    sequence_length: int, window: int, block_size: int, prefix_tokens: int = 0
) -> set[int]:
    """The blocks a layer already sees: its trailing window, plus the prefix.

    Computed against the *end* of the prompt, which is where the last query sits.
    """
    blocks: set[int] = set()
    if prefix_tokens > 0:
        last_prefix_block = (min(prefix_tokens, sequence_length) - 1) // block_size
        blocks.update(range(0, last_prefix_block + 1))
    if window > 0:
        first = max(0, sequence_length - window) // block_size
        last = max(0, sequence_length - 1) // block_size
        blocks.update(range(first, last + 1))
    return blocks


def plan_sinks(
    attention: torch.Tensor,
    *,
    sequence_length: int,
    window: int,
    block_size: int,
    budget_blocks: int,
    prefix_tokens: int = 0,
    observation_window: int = DEFAULT_OBSERVATION_WINDOW,
    pool_kernel: int = DEFAULT_POOL_KERNEL,
    head_reduce: str = "normalised_sum",
) -> SinkPlan:
    """The whole pipeline: attention weights in, key ranges out.

    Steps 1-5 of the module docstring, then the blocks the layer can already see
    are removed and what remains is merged into contiguous ranges.
    """
    votes = observation_votes(attention, observation_window)
    votes = pool_votes(votes, pool_kernel)
    scores = reduce_heads(votes, head_reduce)
    per_block = block_scores(scores, block_size)
    reserved = window_blocks(sequence_length, window, block_size, prefix_tokens)
    chosen = select_sink_blocks(per_block, budget_blocks, reserved=reserved)
    return SinkPlan(
        ranges=blocks_to_ranges(chosen, block_size, sequence_length),
        scores=tuple(float(per_block[index]) for index in chosen),
    )


def should_redetect(generated_tokens: int, redetect_interval: int) -> bool:
    """Whether to recompute the sink plan after `generated_tokens` tokens.

    `redetect_interval <= 0` means detect once and never revisit, which is the
    default and what SnapKV's consistency observation licenses. A positive
    interval is for the long-generation case the methodology asks about: each
    re-detection costs another attention pass over the retained context, so the
    interval trades that cost against how stale a prefill-time choice becomes.
    """
    if redetect_interval <= 0:
        return False
    return generated_tokens > 0 and generated_tokens % redetect_interval == 0
