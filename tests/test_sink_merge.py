#!/usr/bin/env python
"""Validate the two-call log-sum-exp merge used by `swa_bench/sink_attention.py`.

The claim under test: FlashAttention band call + FlashAttention sink call, merged
with logaddexp, equals a reference softmax attention over the union mask

    keys(t) = [0, s) U [t-W+1, t]

for every query position t >= W + s (and equals the plain band elsewhere, which is
trivially true because that is exactly what the code returns there).

Run: python test_sink_merge.py
"""


from __future__ import annotations

# This file lives in tests/, so put the repo root on the path before importing
# anything from `swa_bench` or a root-level driver.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import torch
from vllm.v1.attention.ops.merge_attn_states import merge_attn_states
from vllm.vllm_flash_attn import flash_attn_varlen_func

DEVICE = "cuda"
DTYPE = torch.bfloat16


def reference_union_attention(q, k, v, window: int, num_sinks: int, scale: float):
    """Float32 reference: explicit mask, explicit softmax."""
    seq_len, num_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    repeat = num_heads // num_kv_heads
    k_full = k.repeat_interleave(repeat, dim=1).float()
    v_full = v.repeat_interleave(repeat, dim=1).float()

    positions = torch.arange(seq_len, device=q.device)
    query_pos = positions.view(-1, 1)
    key_pos = positions.view(1, -1)
    in_band = (key_pos <= query_pos) & (key_pos > query_pos - window)
    is_sink = (key_pos < num_sinks) & (key_pos <= query_pos)
    mask = in_band | is_sink

    logits = torch.einsum("qhd,khd->hqk", q.float(), k_full) * scale
    logits = logits.masked_fill(~mask.unsqueeze(0), float("-inf"))
    weights = torch.softmax(logits, dim=-1)
    return torch.einsum("hqk,khd->qhd", weights, v_full)


def merged_decode_step(k, v, q_t, position: int, window: int, num_sinks: int, scale: float):
    """One decode query at absolute `position`, exactly as sink_attention.py does it.

    Mirrors the production path: a single query, per-sequence `seqused_k`, and the
    disjoint-by-construction sink count clamp(t - W + 1, 0, s).
    """
    seq_len = position + 1
    cu_seqlens_q = torch.tensor([0, 1], device=DEVICE, dtype=torch.int32)

    out_band, lse_band = flash_attn_varlen_func(
        q=q_t,
        k=k[:seq_len],
        v=v[:seq_len],
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=torch.tensor([0, seq_len], device=DEVICE, dtype=torch.int32),
        max_seqlen_q=1,
        max_seqlen_k=seq_len,
        softmax_scale=scale,
        causal=True,
        window_size=[window - 1, 0],
        return_softmax_lse=True,
    )

    sink_count = max(0, min(num_sinks, seq_len - window))
    # Production never asks for an empty range -- the paged kernel faults on it --
    # so it asks for one key and then forces that column's lse to -inf. Mirror
    # that here, because the point of this test is that the trick is *exact*.
    empty = sink_count == 0
    out_sink, lse_sink = flash_attn_varlen_func(
        q=q_t,
        k=k[:max(sink_count, 1)],
        v=v[:max(sink_count, 1)],
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=torch.tensor(
            [0, sink_count + empty], device=DEVICE, dtype=torch.int32
        ),
        max_seqlen_q=1,
        max_seqlen_k=max(num_sinks, 1),
        softmax_scale=scale,
        causal=False,
        return_softmax_lse=True,
    )
    if empty:
        lse_sink.fill_(float("-inf"))

    # The merge is vLLM's fused kernel, called exactly as production calls it.
    out_sink.nan_to_num_()
    merged = torch.empty_like(out_band)
    merge_attn_states(merged, out_band, lse_band, out_sink, lse_sink)
    return merged[0].float(), out_band[0].float(), sink_count


def main() -> None:
    torch.manual_seed(0)
    seq_len, num_heads, num_kv_heads, head_dim = 512, 16, 4, 256
    window, num_sinks = 64, 4
    scale = head_dim**-0.5

    q = torch.randn(seq_len, num_heads, head_dim, device=DEVICE, dtype=DTYPE)
    k = torch.randn(seq_len, num_kv_heads, head_dim, device=DEVICE, dtype=DTYPE)
    v = torch.randn(seq_len, num_kv_heads, head_dim, device=DEVICE, dtype=DTYPE)

    reference = reference_union_attention(q, k, v, window, num_sinks, scale)
    tolerance = 5e-2  # bfloat16 inputs vs a float32 reference

    # Probe every regime boundary, not just the easy interior.
    probes = [
        0, 1, num_sinks, window - 2, window - 1,        # band still covers the sinks
        window, window + 1, window + num_sinks - 2,      # partial overlap: the hard case
        window + num_sinks - 1, window + num_sinks,      # fully disjoint
        200, 511,
    ]
    print(f"{'t':>5} {'regime':>16} {'sinks':>6} {'|merged-ref|':>13} {'|band-ref|':>11} {'ok':>4}")
    print("-" * 62)
    failures = 0
    nonvacuous = 0
    for position in probes:
        merged, band, sink_count = merged_decode_step(
            k, v, q[position : position + 1], position, window, num_sinks, scale
        )
        ref = reference[position]
        err_merged = (merged - ref).abs().max().item()
        err_band = (band - ref).abs().max().item()
        if position < window:
            regime = "band covers"
        elif position < window + num_sinks - 1:
            regime = "partial overlap"
        else:
            regime = "disjoint"
        ok = err_merged < tolerance
        failures += not ok
        # Non-vacuous means the sinks actually change the answer at this position:
        # the band alone is an order of magnitude further from the reference.
        nonvacuous += err_band > 20 * max(err_merged, 1e-6)
        print(
            f"{position:>5} {regime:>16} {sink_count:>6} {err_merged:>13.3e} "
            f"{err_band:>11.3e} {'PASS' if ok else 'FAIL':>4}"
        )

    print(
        f"\n{len(probes) - failures}/{len(probes)} positions match the union-mask "
        f"reference within {tolerance}"
    )
    print(
        f"{nonvacuous}/{len(probes)} positions where the band alone is *wrong*, "
        "i.e. where the sinks demonstrably matter"
    )
    if failures or nonvacuous == 0:
        raise SystemExit(1)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
