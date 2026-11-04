#!/usr/bin/env python
r"""Serve a model with one sparse-attention configuration, over vLLM's HTTP API.

Starts a normal vLLM OpenAI-compatible server whose attention layers carry your
configuration, so any other process can use it through the usual
`/v1/chat/completions` and `/v1/completions` endpoints -- the OpenAI client,
curl, LangChain, whatever you already have.

    # uniform: every full-attention layer at window 256 + Quest budget 1024
    python examples/serve_with_quest.py --model /path/to/model --port 8000

    # a configuration from pick_best.py, one exponent per full-attention layer
    python examples/serve_with_quest.py --model /path/to/model \
        --vector 8 8 8 16 8 8 10 8 --quest-budget 1024 --port 8000

    # any flag this script does not define is passed to `vllm serve` unchanged
    python examples/serve_with_quest.py --model /path/to/model \
        --tensor-parallel-size 4 --max-model-len 262144 --port 8000

Then, from any other process:

    curl http://localhost:8000/v1/chat/completions \
      -H 'Content-Type: application/json' \
      -d '{"model": "served", "messages": [{"role": "user",
           "content": "What is the capital of Japan?"}]}'

HOW THE CONFIGURATION REACHES THE MODEL
---------------------------------------
The patch replaces the attention class the model is *constructed* from, so it
has to be installed before the engine builds the model -- and the server does
not build the model in this process. vLLM runs its engine core, and each
tensor-parallel worker, in processes it **spawns**, which start from a clean
import and inherit no module state.

So the configuration travels two ways at once, which is what `swa_bench.engine`
does for the same reason:

  1. applied here, in this process, which covers any path that does build the
     model in-process;
  2. serialised into the `SWA_BENCH_PATCH` environment variable, which every
     spawned process inherits. `vllm_plugin/swa_bench_plugin.py` reads it back
     through vLLM's `vllm.general_plugins` hook, which runs inside every worker
     before the model is built.

For (2) to work the plugin has to be discoverable, so this script puts
`vllm_plugin/` on `PYTHONPATH` for the processes it spawns. Each worker prints
a `[swa-plugin] pid NNN: patched N layers` line as it installs the patch --
if you do not see one per engine process, the model is running STOCK and
nothing will tell you so except the throughput.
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
                   help="uniform sliding window in tokens, used for every "
                        "full-attention layer when --vector is not given")
    p.add_argument("--vector", type=int, nargs="+", default=None,
                   help="one exponent per full-attention layer: 2**k tokens, "
                        "16 meaning leave that layer at full attention")
    p.add_argument("--quest-budget", type=int, default=1024,
                   help="tokens page top-k retrieves per layer; 0 disables Quest")
    p.add_argument("--quest-page", type=int, default=16,
                   help="tokens per Quest page. Must divide, or be a "
                        "multiple of, vLLM's KV block size, which a "
                        "hybrid model raises to match its recurrent "
                        "page size")
    p.add_argument("--quest-refresh", type=int, default=32,
                   help="decode steps between page re-selections; 1 = every step")
    p.add_argument("--sink-tokens", type=int, default=256,
                   help="leading tokens every cropped layer pins IN ADDITION to "
                        "its window; 0 for a plain sliding window")
    p.add_argument("--attention-backend", default="TRITON_ATTN",
                   help="FlashInfer silently reorders KV metadata, which makes "
                        "Quest read the wrong pages; TRITON_ATTN is the safe "
                        "choice unless you have checked otherwise")
    # Unknown flags are not an error here: they belong to `vllm serve`, whose
    # argument surface moves between releases and which owns every server-side
    # option (--port, --host, --tensor-parallel-size, --api-key, ...).
    args, serve_args = p.parse_known_args()

    from swa_bench import encoding as enc
    from swa_bench.engine import GenerationSettings, _export_patch_env
    from swa_bench.quest_attention import configure_quest
    from swa_bench.vllm_patch import apply_sliding_window_patch

    # Only full-attention layers have a KV cache to crop; a hybrid model's
    # recurrent or linear layers are left alone.
    full = enc.full_attention_layers(enc.load_layer_types(args.model))
    if args.vector is not None:
        vector = enc.validate_vector(args.vector, len(full))
    else:
        vector = enc.validate_vector([int(math.log2(args.window))] * len(full),
                                     len(full))
    windows = enc.vector_windows(vector, full)

    settings = GenerationSettings(
        model=args.model,
        num_sinks=args.sink_tokens,
        quest_budget=args.quest_budget,
        quest_page=args.quest_page,
        quest_fused=bool(args.quest_budget),
        quest_refresh=args.quest_refresh,
    )

    # (1) this process
    if args.quest_budget:
        configure_quest(args.quest_budget, args.quest_page,
                        fused=True, refresh=args.quest_refresh)
    apply_sliding_window_patch(windows, args.sink_tokens, False)

    # (2) every process vLLM spawns from here on. This also puts vllm_plugin/
    # on PYTHONPATH and sys.path, which is how the spawned process finds the
    # entry point that reads the variable back.
    _export_patch_env(windows, settings)

    described = ", ".join(
        f"L{layer}:{size}" for layer, size in sorted(windows.items()))
    print(f"[serve] {len(windows)} of {len(full)} full-attention layers cropped "
          f"-- {described}", flush=True)
    print(f"[serve] Quest budget {args.quest_budget}, page {args.quest_page}, "
          f"refresh {args.quest_refresh}, pinned sinks {args.sink_tokens}",
          flush=True)

    if serve_args and serve_args[0] == "--":
        serve_args = serve_args[1:]
    if not any(a == "--attention-backend" or a.startswith("--attention-backend=")
               for a in serve_args):
        serve_args += ["--attention-backend", args.attention_backend]

    from vllm.entrypoints.cli.main import main as vllm_main

    _sys.argv = ["vllm", "serve", args.model, *serve_args]
    print(f"[serve] {' '.join(_sys.argv)}", flush=True)
    vllm_main()


# vLLM spawns its engine core as a new process, which re-imports this module.
# Without the guard the patch is applied and the server started twice.
if __name__ == "__main__":
    main()
