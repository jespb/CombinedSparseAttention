#!/usr/bin/env python
"""CPU checks for the SnapKV vote computation.

The votes are recomputed from the paged cache rather than read off an attention
matrix, so the thing to verify is that the streaming two-pass softmax equals a
plain one, and that block selection respects the budget and the reserved set.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import torch

from swa_bench import snapkv

FAILURES: list[str] = []


def check(c: bool, what: str, detail: str = "") -> None:
    print(f"  {'ok  ' if c else 'FAIL'} {what}" + (f"\n       {detail}" if not c and detail else ""))
    if not c:
        FAILURES.append(what)


def test_streaming_softmax_matches_reference() -> None:
    print("\n[votes] the chunked two-pass softmax equals a plain one")
    torch.manual_seed(0)
    obs, qh, kvh, d, n = 8, 8, 2, 16, 500
    q = torch.randn(obs, qh, d)
    k = torch.randn(n, kvh, d)
    scale = d ** -0.5

    got = snapkv.observation_scores(q, k, scale, key_chunk=64)   # forces chunking
    kk = k.repeat_interleave(qh // kvh, dim=1).float()
    ref_scores = torch.einsum("oqd,cqd->oqc", q.float(), kk) * scale
    ref = torch.softmax(ref_scores, dim=-1).sum(dim=0)           # [qh, n]

    err = (got - ref).abs().max().item()
    check(err < 1e-4, f"max abs error {err:.2e} across {qh}x{n} votes")
    check(got.shape == (qh, n), f"shape {tuple(got.shape)}")
    # each (obs,head) softmax sums to 1, so votes sum to obs per head
    check(abs(got.sum(dim=1).mean().item() - obs) < 1e-3,
          "votes per head sum to the number of observation queries")
    one = snapkv.observation_scores(q, k, scale, key_chunk=10**6)
    check((one - got).abs().max().item() < 1e-4,
          "and chunk size does not change the answer")


def test_sequence_keys_reads_the_paged_cache() -> None:
    print("\n[cache] keys are gathered through the block table, not by position")
    block_size, kvh, d = 16, 2, 8
    nblocks = 10
    cache = torch.arange(nblocks * block_size * kvh * d, dtype=torch.float32)
    cache = cache.view(nblocks, block_size, kvh, d)
    # sequence occupies physical blocks 7, 2, 5 in that logical order
    row = torch.tensor([7, 2, 5, 0, 0])
    seq_len = 40                                 # 3 blocks minus 8 tokens
    got = snapkv.sequence_keys(cache, row, seq_len, block_size)
    check(got.shape == (seq_len, kvh, d), f"shape {tuple(got.shape)}")
    expect = torch.cat([cache[7], cache[2], cache[5]]).reshape(-1, kvh, d)[:seq_len]
    check(torch.equal(got, expect), "contents follow the block table order")


def test_block_selection() -> None:
    print("\n[select] budget, reserved blocks and pooling")
    n, block_size = 512, 16
    votes = torch.zeros(1, n)
    votes[0, 100] = 10.0        # a spike in block 6
    votes[0, 300] = 5.0         # a smaller spike in block 18
    reserved = snapkv.window_blocks(n, window=128, block_size=block_size)
    check(reserved == set(range(24, 32)), f"window covers the last 8 blocks {sorted(reserved)[:3]}...")

    sel = snapkv.select_blocks(votes, n, block_size, budget_tokens=32,
                               reserved=reserved)
    check(len(sel) == 2, f"a 32-token budget buys 2 blocks of 16 ({len(sel)})")
    check(6 in sel, f"the strongest spike's block is chosen {sel}")
    check(all(b not in reserved for b in sel),
          "and no reserved (already-visible) block is spent on")

    sel0 = snapkv.select_blocks(votes, n, block_size, budget_tokens=0, reserved=reserved)
    check(sel0 == [], "a zero budget selects nothing")
    big = snapkv.select_blocks(votes, n, block_size, budget_tokens=10**6,
                               reserved=reserved)
    check(len(big) == 32 - len(reserved),
          f"an unlimited budget takes every non-reserved block ({len(big)})")
    check(sel == sorted(sel), "selections come back ascending, as gather expects")


def test_pooling_pulls_in_neighbours() -> None:
    print("\n[select] max-pooling makes a spike claim its neighbourhood")
    n, block_size = 256, 16
    votes = torch.zeros(1, n)
    votes[0, 63] = 1.0                      # last position of block 3
    reserved: set[int] = set()
    pooled = snapkv.select_blocks(votes, n, block_size, budget_tokens=32,
                                  reserved=reserved, pool_kernel=13)
    check(3 in pooled and 4 in pooled,
          f"the spike's block and its neighbour are both taken {pooled}")
    unpooled = snapkv.select_blocks(votes, n, block_size, budget_tokens=32,
                                    reserved=reserved, pool_kernel=1)
    check(3 in unpooled, f"without pooling only the spike's own block scores {unpooled}")


def main() -> None:
    test_streaming_softmax_matches_reference()
    test_sequence_keys_reads_the_paged_cache()
    test_block_selection()
    test_pooling_pulls_in_neighbours()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} failure(s):")
        for f in FAILURES:
            print("  -", f)
        _sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
