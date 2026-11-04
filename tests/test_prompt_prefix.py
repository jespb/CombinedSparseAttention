"""Verify the key sets of prompt-sized-prefix attention, on CPU, exhaustively.

The prompt-prefix arm changes exactly one line of `sink_attention.forward`: the
per-sequence key count handed to the second FlashAttention call,

    sink_seqused = min(clamp(seq_len - W, 0, cap), prompt_len)

Everything downstream -- the paged call, the empty-range workaround, the
log-sum-exp merge -- is unchanged and is already covered against a float32
explicit-mask reference by the GPU tests that drove that path's development.
So the thing worth testing here is the *index arithmetic*, and that needs no GPU: for
every sequence length, window, prompt length and cap in a grid, we check that

  * the union of the two calls' key ranges is exactly the intended Lambda-shaped
    set  [0, min(prompt_len, cap))  U  [max(n-W, 0), n),
  * the two ranges are disjoint, since the merge would otherwise give shared keys
    double weight,
  * a query still inside its window gets *full* attention rather than a hole,
  * and no range extends past the sequence.

Run: python test_prompt_prefix.py
"""


from __future__ import annotations

# This file lives in tests/, so put the repo root on the path before importing
# anything from `swa_bench` or a root-level driver.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import itertools


def sink_seqused(seq_len: int, window: int, cap: int, prompt_len: int) -> int:
    """The formula under test, in scalar form (the tensor version is elementwise)."""
    return min(max(min(seq_len - window, cap), 0), prompt_len)


def intended(n: int, window: int, cap: int, prompt_len: int) -> set[int]:
    """Lambda-shaped attention: a global prefix over the question, plus a window."""
    return set(range(min(prompt_len, cap))) | set(range(max(n - window, 0), n))


def realised(n: int, window: int, cap: int, prompt_len: int) -> tuple[set, set]:
    """What the two FlashAttention calls actually read for the query at t = n-1."""
    band = set(range(max(n - window, 0), n))
    sinks = set(range(sink_seqused(n, window, cap, prompt_len)))
    return band, sinks


def main() -> int:
    lengths = [1, 2, 8, 87, 88, 89, 215, 511, 512, 513, 700, 1024, 1536, 4096, 8191]
    windows = [512, 1024, 1848]
    caps = [64, 256, 512]
    prompts = [1, 12, 88, 215, 256, 300, 512]

    failures = []
    checked = 0
    for n, window, cap, prompt_len in itertools.product(
        lengths, windows, caps, prompts
    ):
        if prompt_len > n:  # a sequence is never shorter than its own prompt
            continue
        checked += 1
        band, sinks = realised(n, window, cap, prompt_len)
        want = intended(n, window, cap, prompt_len)
        case = f"n={n} W={window} cap={cap} p={prompt_len}"

        if band | sinks != want:
            missing = sorted(want - (band | sinks))[:4]
            extra = sorted((band | sinks) - want)[:4]
            failures.append(f"{case}: wrong key set (missing {missing}, extra {extra})")
        if band & sinks:
            failures.append(f"{case}: ranges overlap at {sorted(band & sinks)[:4]}")
        if n <= window and band != set(range(n)):
            failures.append(f"{case}: inside the window but attention is not full")
        if (band | sinks) - set(range(n)):
            failures.append(f"{case}: reads keys past the end of the sequence")

    # The property that makes this arm worth running at all: once generation has
    # run past the window, a fixed 4-token prefix retains no question, while a
    # prompt-sized one retains all of it.
    n, window, prompt_len = 4000, 512, 88
    kept_4 = intended(n, window, 4, prompt_len) & set(range(prompt_len))
    kept_p = intended(n, window, 256, prompt_len) & set(range(prompt_len))
    if len(kept_4) != 4 or len(kept_p) != prompt_len:
        failures.append(
            f"question retention wrong: 4 sinks keep {len(kept_4)} of {prompt_len} "
            f"prompt tokens, prompt-sized prefix keeps {len(kept_p)}"
        )

    # The grid above tests a scalar transcription of the formula. Check the actual
    # tensor expression from `sink_attention.forward` against it, including the
    # CUDA-graph padding slots (seq_len 0 with a stale prompt length), which must
    # come out as 0 sink keys rather than dereferencing a garbage block table.
    import torch

    seq = torch.tensor([1, 88, 512, 513, 4000, 8191, 0, 0], dtype=torch.int32)
    plens = torch.tensor([1, 88, 88, 215, 88, 215, 999, 88], dtype=torch.int32)
    for w, c in itertools.product(windows, caps):
        got = torch.minimum(torch.clamp(seq - w, min=0, max=c), plens)
        want = torch.tensor(
            [sink_seqused(int(n), w, c, int(p)) for n, p in zip(seq, plens)],
            dtype=torch.int32,
        )
        if not torch.equal(got, want):
            failures.append(
                f"tensor form disagrees at W={w} cap={c}: "
                f"{got.tolist()} vs {want.tolist()}"
            )
        if int(got[-2]) != 0:
            failures.append(f"padding slot asks for {int(got[-2])} sink keys, want 0")

    print(f"[prefix] checked {checked} (n, W, cap, prompt_len) combinations")
    if failures:
        print(f"[prefix] FAIL: {len(failures)} problems")
        for line in failures[:20]:
            print("  " + line)
        return 1
    print("[prefix] all key sets exact, ranges disjoint, no out-of-range reads")
    print(
        f"[prefix] at n={n}, W={window}: 4 sinks retain {len(kept_4)}/{prompt_len} "
        f"question tokens, prompt-sized prefix retains {len(kept_p)}/{prompt_len}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
