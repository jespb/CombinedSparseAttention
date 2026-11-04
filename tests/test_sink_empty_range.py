#!/usr/bin/env python
"""Does FlashAttention-2's paged kernel fault when `seqused_k` is 0?

This is the last untested ingredient of the sink call. `sink_attention.py` asks
for `seqused_k = clamp(seq_len - W, 0, s)`, which is **0 for every sequence that
has not yet passed the window** -- the common case, not an edge case. FA2's paged
path computes the index of the last KV block from `seqlen_k` and, in the versions
that do it before the empty-range guard, an empty range makes that index -1, i.e.
a read of `block_table[-1]`: an out-of-bounds load with a garbage block id, which
is exactly the illegal memory access the engine dies with.

The GPU tests written while that path was being built could not have caught
this: their sequences are all `WINDOW + 100` long or longer, so their sink
counts are all 4. The one that does have zero-length slots has them only as
CUDA-graph *padding* alongside real sequences, and only at batch 2.

Swept here, at the geometry the engine actually runs (528-token pages, 32-column
block table, ~3183-block pool):

  * the pattern of sink counts: all 4, all 0, alternating, one 0 among 4s, one 4
    among 0s -- so that "any zero at all" is distinguished from "all zero",
  * batch 2 / 32 / 128,
  * pure decode (max_seqlen_q = 1, which selects FA2's GQA-swapped fast path)
    versus a mixed batch with a prefill chunk (max_seqlen_q > 1, ordinary path).

Run with CUDA_LAUNCH_BLOCKING=1 so a fault is attributed to this kernel and not
to the next synchronising call.
"""


from __future__ import annotations

# This file lives in tests/, so put the repo root on the path before importing
# anything from `swa_bench` or a root-level driver.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import itertools

import torch
from vllm.vllm_flash_attn import flash_attn_varlen_func

DEVICE, DTYPE = "cuda", torch.bfloat16
# Two candidate geometries. 528 is the page size vLLM's startup log announces
# ("Setting attention block size to 528 tokens"); 16 with a 1056-column block
# table is what instrumenting the live engine actually measures for the attention
# group (see paper 3.6.4). The fault should be swept under both.
GEOMETRIES = {"528": (528, 32), "16": (16, 1056)}
NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM = 16, 4, 256
WINDOW, NUM_SINKS = 512, 4

# Names are space-free so that passing them on a command line cannot be mangled
# by a shell. `all1` is what the fix in sink_attention.py actually sends when every
# sequence is still inside its window: one key instead of none.
PATTERNS = {
    "all4": lambda i, n: NUM_SINKS,
    "all0": lambda i, n: 0,
    "all1": lambda i, n: 1,
    "alternating": lambda i, n: NUM_SINKS if i % 2 else 0,
    "one0-among-4s": lambda i, n: 0 if i == n // 2 else NUM_SINKS,
    "one4-among-0s": lambda i, n: NUM_SINKS if i == n // 2 else 0,
}


def run(batch: int, pattern, prefill_len: int, geometry: str = "528"):
    """One sink call, with sequence 0 carrying `prefill_len` query tokens."""
    block_size, blocks_per_seq = GEOMETRIES[geometry]
    query_lens = [1] * batch
    query_lens[0] = prefill_len

    cu_seqlens_q = torch.tensor(
        [0, *itertools.accumulate(query_lens)], device=DEVICE, dtype=torch.int32
    )
    sink_seqused = torch.tensor(
        [pattern(i, batch) for i in range(batch)], device=DEVICE, dtype=torch.int32
    )

    # A real pool is far too big to allocate here, so allocate a small one and
    # keep the block ids inside it -- the ids' *magnitude* was already exonerated
    # on the GPU; what matters here is the table's shape.
    num_blocks = 64
    kv_cache = torch.randn(
        num_blocks, 2, block_size, NUM_KV_HEADS, HEAD_DIM, device=DEVICE, dtype=DTYPE
    )
    key_cache, value_cache = kv_cache.unbind(1)
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    block_table = torch.randint(
        0, num_blocks, (batch, blocks_per_seq),
        device=DEVICE, dtype=torch.int32, generator=generator,
    )
    q = torch.randn(
        sum(query_lens), NUM_Q_HEADS, HEAD_DIM, device=DEVICE, dtype=DTYPE
    )
    one = torch.ones(1, device=DEVICE, dtype=torch.float32)
    descale = one.expand((batch, NUM_KV_HEADS))

    out, lse = flash_attn_varlen_func(
        q=q,
        k=key_cache,
        v=value_cache,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max(query_lens),
        seqused_k=sink_seqused,
        max_seqlen_k=NUM_SINKS,
        softmax_scale=HEAD_DIM**-0.5,
        causal=False,
        window_size=None,
        block_table=block_table,
        softcap=0,
        fa_version=2,
        k_descale=descale,
        v_descale=descale,
        return_softmax_lse=True,
    )
    torch.cuda.synchronize()
    nan_out = not torch.isfinite(out).all().item()
    # An empty range must report lse = +inf (which the merge maps to -inf); a
    # finite lse there would mean the kernel attended to keys we never asked for.
    empty = sink_seqused == 0
    lse_empty_ok = (
        bool(torch.isinf(lse[:, empty.nonzero().squeeze(-1)]).all())
        if empty.any() and prefill_len == 1
        else True
    )
    return nan_out, lse_empty_ok


def main() -> None:
    import argparse
    import subprocess
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    # One case per process: an illegal memory access poisons the CUDA context, so
    # everything after the first fault in a single process is meaningless.
    parser.add_argument("--case", nargs=3, metavar=("BATCH", "PREFILL", "PATTERN"))
    parser.add_argument("--batches", type=int, nargs="+", default=[2, 32, 64, 96, 128])
    parser.add_argument("--prefills", type=int, nargs="+", default=[1, 2, 16, 128, 700])
    parser.add_argument("--patterns", nargs="+", default=list(PATTERNS))
    parser.add_argument("--geometries", nargs="+", default=["528"], choices=list(GEOMETRIES))
    args = parser.parse_args()

    if args.case:
        batch, prefill_len, name = int(args.case[0]), int(args.case[1]), args.case[2]
        nan_out, lse_ok = run(batch, PATTERNS[name], prefill_len, args.geometries[0])
        print(f"PASS nan_out={nan_out} empty_lse_inf={lse_ok}")
        return

    print(f"{'page':>5} {'batch':>6} {'max_q':>6} {'sink pattern':>16}  result")
    print("-" * 70)
    faults = 0
    for geometry, batch, prefill_len, name in itertools.product(
        args.geometries, args.batches, args.prefills, args.patterns
    ):
        label = f"{geometry:>5} {batch:>6} {prefill_len:>6} {name:>16}"
        proc = subprocess.run(
            [
                sys.executable, __file__,
                "--case", str(batch), str(prefill_len), name,
                "--geometries", geometry,
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            print(f"{label}  {proc.stdout.strip().splitlines()[-1]}", flush=True)
        else:
            faults += 1
            reason = next(
                (
                    line
                    for line in proc.stderr.splitlines()
                    if "Error" in line or "error" in line
                ),
                "unknown",
            )
            print(f"{label}  FAULT  {reason.strip()[:70]}", flush=True)
    print(f"\n{faults} faulting combinations")


if __name__ == "__main__":
    main()
