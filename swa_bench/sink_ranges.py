"""Making an arbitrary set of KV blocks attendable in one FlashAttention call.

`sink_attention.py` retains a *prefix*: the sink call asks for keys `[0, s)`,
which FlashAttention expresses directly because `seqused_k` is per sequence and
the paged kernel reads the first `seqused_k` tokens of a sequence's blocks.

Approach 4 needs something the same trick cannot express: sinks on blocks
*somewhere in the middle* of the sequence, wherever the planner
(`dynamic_sinks.py`) found the relevant material. There is no FlashAttention
argument for "attend to blocks 7, 8 and 42".

But there does not need to be. The paged kernel does not read the KV cache by
absolute position -- it walks the **block table**, a per-sequence list of
physical block ids, and reads the first `seqused_k` tokens *of that walk*. So a
sink call over an arbitrary block set is obtained by handing the kernel a
*gathered* block table containing exactly the chosen blocks, with `seqused_k`
set to the number of tokens they hold. The kernel then sees a short, dense
sequence made only of the interesting blocks, and neither it nor the merge needs
to know the blocks were not contiguous.

Two properties this preserves, both of which matter:

  * **Positions are untouched.** The keys already carry RoPE applied at their
    original absolute positions, and gathering blocks does not change the cached
    tensors, so a distant sink keeps its true relative distance to the query.
    That is the H2O/SnapKV convention. It is *not* StreamingLLM's, which
    re-assigns positions inside the window; the difference is deliberate and
    worth stating in the paper, because re-assignment is what makes StreamingLLM
    a streaming method rather than a retrieval one.
  * **Disjointness by construction.** The planner is given the blocks the band
    already covers and excludes them (`dynamic_sinks.window_blocks`), so the two
    key sets do not overlap and the log-sum-exp merge cannot double-count a key.

This module is the index arithmetic only -- building the gathered table and the
matching `seqused_k`. It holds no CUDA calls, so it is testable on a CPU, which
is the point: an off-by-one here would present as an accuracy loss and be
misread as the window being too small.
"""

from __future__ import annotations

import torch


def gather_block_table(
    block_table: torch.Tensor,
    selections: list[list[int]],
    *,
    pad_value: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a block table containing only each sequence's selected blocks.

    `block_table` is vLLM's `[batch, max_blocks]` table of physical block ids.
    `selections[i]` lists the *logical* block indices (0-based within sequence
    `i`) that sequence `i` should attend to, ascending.

    Returns `(gathered, lengths)` where `gathered` is `[batch, max_selected]` of
    physical block ids and `lengths[i]` is how many blocks sequence `i`
    contributed. Rows are padded with `pad_value` beyond `lengths[i]`; the kernel
    never reads there because `seqused_k` stops it first.

    A sequence selecting nothing yields a zero length, which the caller must
    handle the same way `sink_attention` handles an empty prefix range -- ask for
    one token and mask the result to `-inf` -- because FlashAttention's paged
    kernel faults on an empty key range rather than returning zeros.
    """
    if block_table.ndim != 2:
        raise ValueError(
            f"block_table must be [batch, max_blocks], got {tuple(block_table.shape)}"
        )
    batch = block_table.shape[0]
    if len(selections) != batch:
        raise ValueError(
            f"got {len(selections)} selections for a batch of {batch}"
        )

    lengths = torch.tensor(
        [len(selection) for selection in selections],
        dtype=torch.int32,
        device=block_table.device,
    )
    width = max(1, int(lengths.max()) if batch else 1)
    gathered = torch.full(
        (batch, width), pad_value, dtype=block_table.dtype, device=block_table.device
    )
    for row, selection in enumerate(selections):
        if not selection:
            continue
        highest = max(selection)
        if highest >= block_table.shape[1]:
            raise IndexError(
                f"sequence {row} selected logical block {highest} but its block "
                f"table only has {block_table.shape[1]} entries"
            )
        index = torch.tensor(selection, dtype=torch.long, device=block_table.device)
        gathered[row, : len(selection)] = block_table[row].index_select(0, index)
    return gathered, lengths


def gathered_seqused(
    selections: list[list[int]],
    sequence_lengths: list[int],
    block_size: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    """How many tokens the gathered table exposes, per sequence.

    Every selected block is full except possibly the sequence's *last* one, which
    holds `sequence_length - last_block * block_size` tokens. Counting that block
    as full would let the kernel read slots that were never written.

    Because the gathered table is dense, the partial block only shortens the walk
    if it is the *final* entry of the selection; a partial block selected before
    other blocks would leave a hole. The planner never selects the final partial
    block as a sink unless it is also the last selected block (it is at the end of
    the sequence, which the window already covers), but this asserts rather than
    assumes it.
    """
    counts = []
    for selection, length in zip(selections, sequence_lengths):
        if not selection:
            counts.append(0)
            continue
        last_block = (length - 1) // block_size if length else 0
        tokens = 0
        for position, block in enumerate(sorted(selection)):
            if block < last_block:
                tokens += block_size
            elif block == last_block:
                partial = length - block * block_size
                if position != len(selection) - 1 and partial != block_size:
                    raise ValueError(
                        f"a partial final block ({block}, {partial} tokens) was "
                        f"selected before other blocks, which would leave a hole "
                        f"in the gathered walk"
                    )
                tokens += partial
            else:
                raise ValueError(
                    f"block {block} is past the end of a {length}-token sequence"
                )
        counts.append(tokens)
    return torch.tensor(counts, dtype=torch.int32, device=device)


def ranges_to_blocks(
    ranges: tuple[tuple[int, int], ...], block_size: int
) -> list[int]:
    """The logical block indices a set of token ranges covers.

    The inverse of `dynamic_sinks.blocks_to_ranges`: the planner reports ranges
    because they read well and describe the mask, while the kernel wants blocks.
    """
    blocks: set[int] = set()
    for start, end in ranges:
        if end <= start:
            continue
        blocks.update(range(start // block_size, (end - 1) // block_size + 1))
    return sorted(blocks)


# --------------------------------------------------------------------------- #
# The merge algebra, in a form that can be checked
# --------------------------------------------------------------------------- #
#
# Approach 4's mask is a union of three key sets, and FlashAttention can only be
# asked for one contiguous notion of "keys" at a time. So the output is assembled
# from three calls by log-sum-exp, the same algebra flash-decoding uses to combine
# KV splits and that `sink_attention.py` already uses for two calls:
#
#     out = sum_i out_i * exp(lse_i - m),   m = log sum_i exp(lse_i)
#
# where `out_i` is the attention output over key subset i alone and `lse_i` its
# log-sum-exp of scores. On the GPU this is vLLM's fused `merge_attn_states`
# kernel. The function below is the same arithmetic in plain PyTorch, which is
# what lets the equivalence be tested on a CPU against a dense masked attention.
#
# The merge is exact **only if the key subsets are disjoint**. An overlapping key
# is counted in two subsets, gets weight in both, and comes out with too much
# probability mass. Nothing in the arithmetic detects that, which is why
# disjointness is arranged by construction upstream (the band's blocks and the
# prefix's are excluded from the planner's candidates) rather than checked here.


def attend_subset(
    query: "torch.Tensor",
    keys: "torch.Tensor",
    values: "torch.Tensor",
    scale: float,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Attention of `query` over one key subset, with its log-sum-exp.

    Returns `(out, lse)` where `out` is `[queries, dim]` and `lse` is
    `[queries]`. An empty subset yields zeros and `-inf`, which is the identity
    for the merge below -- the same convention `sink_attention.py` enforces by
    masking an empty range's lse to `-inf`.
    """
    import torch

    if keys.shape[0] == 0:
        return (
            torch.zeros(query.shape[0], values.shape[-1], dtype=query.dtype),
            torch.full((query.shape[0],), float("-inf"), dtype=query.dtype),
        )
    scores = (query @ keys.transpose(-1, -2)) * scale
    lse = torch.logsumexp(scores, dim=-1)
    weights = torch.softmax(scores, dim=-1)
    return weights @ values, lse


def merge_by_lse(
    parts: list[tuple["torch.Tensor", "torch.Tensor"]],
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Combine per-subset `(out, lse)` pairs into the attention over their union.

    Exact when the subsets are disjoint. `merge_attn_states` merges two at a
    time and accepts an `output_lse`, so a three-way merge on the GPU is two
    chained calls; this reference does them all at once, which is equivalent.
    """
    import torch

    outs = torch.stack([out for out, _ in parts])          # [parts, queries, dim]
    lses = torch.stack([lse for _, lse in parts])          # [parts, queries]
    merged_lse = torch.logsumexp(lses, dim=0)              # [queries]
    # A query with no keys in any subset would give -inf - -inf; guard it so the
    # weights are zero rather than NaN.
    finite = torch.isfinite(merged_lse)
    weights = torch.where(
        finite.unsqueeze(0), torch.exp(lses - merged_lse.unsqueeze(0)), torch.zeros_like(lses)
    )
    return (outs * weights.unsqueeze(-1)).sum(dim=0), merged_lse
