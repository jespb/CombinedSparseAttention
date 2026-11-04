#!/usr/bin/env python
"""Smallest end-to-end exercise of the SWA+sinks path inside a real vLLM engine.

A full evaluation driver cannot be used to debug this path cheaply: it always evaluates
the baseline first, because the default window is derived from the baseline's mean
answer length. This script drives `swa_bench.engine.generate` directly with the
window and sink count fixed, so the only thing that runs is the patched attention.

It exists because the sinks arm of the GSM8K ladder died with
`CUDA error: an illegal memory access was encountered`, reported at the first
synchronising op after the two FlashAttention calls -- which, CUDA being
asynchronous, only bounds the fault to "somewhere in this decode step". Run with
CUDA_LAUNCH_BLOCKING=1 to make the reported line the actual faulting kernel.

Defaults are chosen to hit the conditions the earlier smoke test never reached:
enough concurrent sequences to force chunked prefill and mixed prefill/decode
batches, and enough generated tokens for sequences to pass the window so the sink
term stops being empty.
"""


from __future__ import annotations

# This file lives in tests/, so put the repo root on the path before importing
# anything from `swa_bench` or a root-level driver.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse

from swa_bench import encoding as enc
from swa_bench import gpus
from swa_bench.engine import GenerationSettings, build_prompt_texts, generate
from swa_bench.tasks import TASKS

DEFAULT_MODEL = "Qwen/Qwen3.5-4B"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--num-sinks", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--gpus", type=int, nargs="+", default=None)
    args = parser.parse_args()

    layer_types = enc.load_layer_types(args.model)
    full_layers = enc.full_attention_layers(layer_types)
    windows = {layer: args.window for layer in full_layers}

    task = TASKS["gsm8k"]()
    examples = task.load(task.default_split, args.limit)
    prompts = build_prompt_texts(
        args.model, [task.build_messages(e) for e in examples], True
    )

    settings = GenerationSettings(
        model=args.model,
        max_model_len=args.max_model_len,
        max_new_tokens=args.max_new_tokens,
        # Sampling, not greedy: greedy in thinking mode degenerates into
        # repetition loops (see paper 3.4a) and would not exercise long decodes.
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        presence_penalty=1.5,
        num_sinks=args.num_sinks,
        max_num_seqs=args.max_num_seqs,
        enforce_eager=args.enforce_eager,
    )

    gpu_ids = gpus.pick_free_gpus(1, args.gpus)
    print(
        f"[sink-repro] {len(prompts)} prompts on GPU {gpu_ids[0]}, "
        f"window={args.window}, sinks={args.num_sinks}, "
        f"max_num_seqs={args.max_num_seqs}, eager={args.enforce_eager}",
        flush=True,
    )

    result = generate(prompts, gpu_ids, windows, settings)

    lengths = [c.num_generated_tokens for c in result.completions]
    past_window = sum(1 for c in result.completions if c.num_generated_tokens >= args.window)
    print(
        f"\n[sink-repro] SURVIVED. {len(lengths)} completions in "
        f"{result.wall_time_s:.1f}s, generated tokens "
        f"min/mean/max = {min(lengths)}/{sum(lengths) / len(lengths):.0f}/{max(lengths)}"
    )
    print(
        f"[sink-repro] {past_window}/{len(lengths)} sequences generated at least "
        f"{args.window} tokens, i.e. actually left the window and used the sinks."
    )
    print("\n--- first completion, last 300 chars ---")
    print(result.completions[0].text[-300:])


if __name__ == "__main__":
    main()
