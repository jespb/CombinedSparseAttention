#!/usr/bin/env python
r"""Deploy one configuration in vLLM and generate text with it.

The smallest complete use of the library: crop every full-attention layer to a
uniform window, put Quest on top, build a normal vLLM `LLM`, and ask it a
question. Everything else in this repository is machinery for choosing the
numbers passed here.

    python examples/generate_with_quest.py --model /path/to/model
    python examples/generate_with_quest.py --model /path/to/model \
        --window 1024 --quest-budget 2048 --prompt "Why is the sky blue?"

The four calls that matter, in order:

    enc.full_attention_layers(...)   which layers can be cropped at all
    enc.vector_windows(...)          one window per cropped layer
    configure_quest(...)             page top-k on top of those windows
    apply_sliding_window_patch(...)  install both, before `LLM(...)`

They must all happen before the engine is built: the patch replaces the
attention class the model is constructed from, so it has no effect afterwards.

To serve the same configuration over an HTTP API instead of generating here,
see `serve_with_quest.py`.
"""

from __future__ import annotations

# This file lives in examples/, so put the repo root on the path before
# importing swa_bench -- the same thing the throughput/ scripts do.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import math


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="local path or Hugging Face id")
    p.add_argument("--window", type=int, default=256,
                   help="uniform sliding window, in tokens (default 256)")
    p.add_argument("--quest-budget", type=int, default=1024,
                   help="tokens page top-k retrieves per layer; 0 disables Quest")
    p.add_argument("--quest-page", type=int, default=16,
                   help="tokens per Quest page. Must divide, or be a "
                        "multiple of, vLLM's KV block size -- which a "
                        "hybrid model raises to match its recurrent "
                        "page size (528 on the reference model, so 32 "
                        "is refused and 16 is not)")
    p.add_argument("--quest-refresh", type=int, default=32,
                   help="decode steps between page re-selections; 1 = every step")
    p.add_argument("--sink-tokens", type=int, default=256,
                   help="leading tokens every cropped layer pins IN ADDITION to "
                        "its window (StreamingLLM attention sinks); 0 for a "
                        "plain sliding window")
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--attention-backend", default="TRITON_ATTN")
    p.add_argument("--prompt", action="append", default=None,
                   help="repeatable; two sanity questions are used if omitted")
    args = p.parse_args()

    from swa_bench import encoding as enc
    from swa_bench.engine import GenerationSettings, _export_patch_env
    from swa_bench.quest_attention import configure_quest
    from swa_bench.vllm_patch import apply_sliding_window_patch
    from vllm import LLM, SamplingParams

    # Hybrid models interleave full attention with a recurrent/linear path. Only
    # the full-attention layers have a KV cache to crop, so only those get a gene.
    full = enc.full_attention_layers(enc.load_layer_types(args.model))
    exponent = int(math.log2(args.window))
    vector = enc.validate_vector([exponent] * len(full), len(full))
    windows = enc.vector_windows(vector, full)

    # The configuration has to reach the process that BUILDS the model, and
    # that is not this one: vLLM runs its engine core in a process it spawns,
    # which starts from a clean import. So install it twice --
    #   here, for any path that does build in-process, and
    #   in SWA_BENCH_PATCH, which the spawned process reads back through
    #   vllm_plugin/ (vLLM's `vllm.general_plugins` hook).
    # Without the second, the engine serves a STOCK model and the output still
    # looks fine, which is the whole difficulty.
    if args.quest_budget:
        configure_quest(args.quest_budget, args.quest_page,
                        fused=True, refresh=args.quest_refresh)
    apply_sliding_window_patch(windows, args.sink_tokens, False)

    _export_patch_env(windows, GenerationSettings(
        model=args.model,
        num_sinks=args.sink_tokens,
        quest_budget=args.quest_budget,
        quest_page=args.quest_page,
        quest_fused=bool(args.quest_budget),
        quest_refresh=args.quest_refresh,
    ))
    print(f"cropped {len(windows)} of {len(full)} full-attention layers to "
          f"{sorted(set(windows.values()))}, Quest budget {args.quest_budget}, "
          f"pinned sinks {args.sink_tokens}", flush=True)
    print("expect one '[swa-plugin] ... patched N layers' line per engine "
          "process below; without it the model is running stock", flush=True)

    llm = LLM(model=args.model, max_model_len=args.max_model_len,
              gpu_memory_utilization=0.85,
              attention_config={"backend": args.attention_backend})

    prompts = args.prompt or [
        "A train leaves at 09:00 and arrives at 14:30. How long is the journey?",
        "What is the capital of Japan? Answer in one word.",
    ]
    for prompt in prompts:
        out = llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=64))
        print(f"\nQ: {prompt}")
        print(f"A: {out[0].outputs[0].text.strip()}", flush=True)


# vLLM spawns its engine core as a new process, which re-imports this module.
# Without the guard the patch is applied and the engine built twice, and startup
# fails. Any script of your own that builds an `LLM` needs the same guard.
if __name__ == "__main__":
    main()
