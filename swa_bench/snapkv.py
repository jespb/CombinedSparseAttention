"""SnapKV votes computed from vLLM's paged KV cache, at prefill.

`dynamic_sinks.py` implements SnapKV's *selection* (observation window ->
per-position votes -> max-pool -> top-k blocks) but takes an attention matrix as
input. vLLM never produces one: FlashAttention fuses the softmax and returns only
the output and its log-sum-exp, so the weights the planner wants do not exist
anywhere in the forward pass.

This module manufactures them, for the observation window only. That is cheap
enough to be practical precisely because the window is small: SnapKV needs the
last ~32 queries' attention over the whole context, which is a 32 x N score
matrix rather than the N x N one FlashAttention refuses to build. At N = 64k and
32 query heads that is ~270 MB in fp32, so it is computed in key-chunks and
reduced as it goes, never materialised whole.

Reading the keys back out of the paged cache is the other half. vLLM stores K as
`[num_blocks, block_size, num_kv_heads, head_dim]` and gives each sequence a
block table of physical ids, so a sequence's keys are
`key_cache[block_table[i, :n_blocks]]` flattened and truncated to its length.

**Why this runs at prefill and not per step.** SnapKV's empirical claim is that
the attention allocation established during prefill holds for the tokens
generated afterwards. That is what makes a once-only choice valid, and it is the
only choice that is free: re-planning needs these scores again. With thinking
off the answers here are 12-96 tokens, so there is almost no generation over
which a prefill decision could go stale.

**Chunked prefill.** A 64k prompt arrives in chunks of `max_num_batched_tokens`.
Every chunk whose query span is longer than one token gets planned, and the plan
for the chunk with the largest sequence length wins -- which is the last one,
whose queries are the final tokens of the prompt. That is wasteful by a constant
factor and correct without needing vLLM to tell us which chunk is last.
"""

from __future__ import annotations

import torch

DEFAULT_OBSERVATION_WINDOW = 32
DEFAULT_POOL_KERNEL = 13


def sequence_keys(
    key_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    seq_len: int,
    block_size: int,
) -> torch.Tensor:
    """One sequence's keys, [seq_len, num_kv_heads, head_dim], from the paged cache."""
    n_blocks = (seq_len + block_size - 1) // block_size
    ids = block_table_row[:n_blocks].long()
    keys = key_cache.index_select(0, ids)              # [nb, bs, kvh, d]
    keys = keys.reshape(-1, keys.shape[-2], keys.shape[-1])
    return keys[:seq_len]


def observation_scores(
    queries: torch.Tensor,
    keys: torch.Tensor,
    scale: float,
    *,
    key_chunk: int = 8192,
) -> torch.Tensor:
    """Summed softmax attention of `queries` over `keys`, one score per key.

    `queries` is [obs, num_q_heads, d], `keys` is [n, num_kv_heads, d]; grouped
    query attention is handled by repeating each KV head across its group.
    Returns [num_q_heads, n].

    The softmax is taken over the *whole* key axis, so it is computed in two
    passes -- a streaming max and sum for the denominator, then the weights --
    rather than materialising [obs, heads, n] at once.
    """
    obs, qh, d = queries.shape
    n, kvh, _ = keys.shape
    group = qh // kvh
    q32 = queries.float()

    def scores_for(lo: int, hi: int) -> torch.Tensor:
        k = keys[lo:hi].float()                                   # [c, kvh, d]
        k = k.repeat_interleave(group, dim=1) if group > 1 else k  # [c, qh, d]
        # [obs, qh, c]
        return torch.einsum("oqd,cqd->oqc", q32, k) * scale

    # pass 1: running max and exp-sum per (obs, head)
    running_max = torch.full((obs, qh), float("-inf"), device=queries.device)
    for lo in range(0, n, key_chunk):
        running_max = torch.maximum(
            running_max, scores_for(lo, min(lo + key_chunk, n)).amax(dim=-1)
        )
    denom = torch.zeros((obs, qh), device=queries.device)
    for lo in range(0, n, key_chunk):
        hi = min(lo + key_chunk, n)
        denom += (scores_for(lo, hi) - running_max[..., None]).exp().sum(dim=-1)

    # pass 2: weights, summed over the observation queries
    votes = torch.zeros((qh, n), device=queries.device)
    for lo in range(0, n, key_chunk):
        hi = min(lo + key_chunk, n)
        w = (scores_for(lo, hi) - running_max[..., None]).exp() / denom[..., None]
        votes[:, lo:hi] = w.sum(dim=0)          # [obs,qh,c] -> [qh,c]
    return votes


def select_blocks(
    votes: torch.Tensor,
    seq_len: int,
    block_size: int,
    budget_tokens: int,
    reserved: set[int],
    *,
    pool_kernel: int = DEFAULT_POOL_KERNEL,
) -> list[int]:
    """SnapKV's pool-then-top-k, expressed in whole KV blocks.

    `reserved` are logical blocks the layer already sees (its trailing window),
    excluded so the budget is spent on material the window cannot reach.
    """
    per_pos = votes.sum(dim=0)                      # [n], summed over heads
    if pool_kernel > 1:
        per_pos = torch.nn.functional.max_pool1d(
            per_pos[None, None, :], kernel_size=pool_kernel,
            stride=1, padding=pool_kernel // 2,
        )[0, 0][:per_pos.shape[0]]
    n_blocks = (seq_len + block_size - 1) // block_size
    pad = n_blocks * block_size - per_pos.shape[0]
    if pad:
        per_pos = torch.nn.functional.pad(per_pos, (0, pad), value=float("-inf"))
    block_score = per_pos.view(n_blocks, block_size).amax(dim=1)
    if reserved:
        idx = torch.tensor(sorted(reserved), dtype=torch.long, device=block_score.device)
        idx = idx[idx < n_blocks]
        block_score.index_fill_(0, idx, float("-inf"))
    budget_blocks = max(0, budget_tokens // block_size)
    if budget_blocks == 0:
        return []
    k = min(budget_blocks, int((block_score > float("-inf")).sum()))
    if k <= 0:
        return []
    chosen = torch.topk(block_score, k).indices.tolist()
    return sorted(chosen)


def window_blocks(seq_len: int, window: int, block_size: int) -> set[int]:
    """Logical blocks the trailing window already covers."""
    first = max(0, seq_len - window)
    n_blocks = (seq_len + block_size - 1) // block_size
    return set(range(first // block_size, n_blocks))
