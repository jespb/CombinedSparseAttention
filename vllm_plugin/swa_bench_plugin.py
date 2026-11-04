"""Install the attention patch inside every vLLM process, including TP workers.

WHY THIS EXISTS
---------------
The patch works by swapping `vllm.model_executor.models.qwen3_next.Attention`
for a factory that injects a per-layer window. That swap is module state, so it
only reaches the process that *builds the model*.

At `tensor_parallel_size == 1` the engine is in-process and that is the same
process, which is why the 4B and 27B never needed this. At TP > 1 vLLM builds
the model in worker processes, and those workers are **spawned**, not forked:

    WARNING [system_utils.py:157] We must use the `spawn` multiprocessing start
    method. Overriding VLLM_WORKER_MULTIPROC_METHOD to 'spawn'.
    Reasons: CUDA is initialized

`_maybe_force_spawn()` overrides the start method whenever CUDA is already
initialised in the calling process -- which it is, because configuring the patch
imports torch and vLLM. Setting `VLLM_WORKER_MULTIPROC_METHOD=fork` is silently
discarded. A spawned worker re-imports a clean `qwen3_next` and the patch is
gone, so the model runs STOCK while the run is labelled as cropped.

So inheritance cannot be relied on, and the configuration has to travel by
something that survives spawn: an environment variable. `vllm.general_plugins`
is the supported hook -- `vllm/v1/worker/worker_base.py:245` calls
`load_general_plugins()` from `init_worker`, before the worker class is resolved
and before the model is built, in every process.

This module is registered through the sibling `*.dist-info/entry_points.txt`.
`importlib.metadata` finds that entry point whenever this directory is on
`PYTHONPATH`, which `swa_bench.engine` arranges for the processes it spawns.

CONTRACT
--------
`engine._worker` (and `benchmark_speed._worker`) serialise the patch settings
into `SWA_BENCH_PATCH` as JSON before calling `LLM(...)`. An absent or
empty-`windows` payload means "stock arm" and installs nothing.

Everything here must be idempotent: vLLM may load plugins in several processes,
and the parent applies the patch directly as well.
"""

from __future__ import annotations

import json
import os

ENV_VAR = "SWA_BENCH_PATCH"


def _as_int_keyed(mapping) -> dict[int, int]:
    """JSON object keys are strings; layer indices must be ints again."""
    return {int(k): int(v) for k, v in (mapping or {}).items()}


def install() -> None:
    raw = os.environ.get(ENV_VAR)
    if not raw:
        return
    try:
        cfg = json.loads(raw)
    except ValueError as exc:  # never take down the engine over a bad env var
        print(f"[swa-plugin] ignoring malformed {ENV_VAR}: {exc}", flush=True)
        return

    windows = _as_int_keyed(cfg.get("windows"))
    if not windows:
        return  # stock arm: nothing to crop

    # Order mirrors `engine._worker` exactly and is load-bearing:
    #   quest first  -- `apply_sliding_window_patch`'s factory consults
    #                   quest_attention when it builds each cropped layer;
    #   patch next   -- must precede LLM(), because the sink path allocates each
    #                   cropped layer's plan buffer during model construction;
    #   snapkv last  -- same reason, but it needs the layers to exist first.
    if cfg.get("quest_budget"):
        from swa_bench.quest_attention import configure_quest

        configure_quest(
            cfg["quest_budget"],
            cfg.get("quest_page", 16),
            per_layer=_as_int_keyed(cfg.get("quest_budget_map")),
            fused=cfg.get("quest_fused", False),
            refresh=cfg.get("quest_refresh", 0),
        )

    from swa_bench.vllm_patch import apply_sliding_window_patch

    apply_sliding_window_patch(
        windows,
        cfg.get("num_sinks", 0),
        cfg.get("prefix_from_prompt", False),
    )

    if cfg.get("snapkv_budget"):
        from swa_bench.sink_attention import configure_snapkv

        configure_snapkv(cfg["snapkv_budget"])

    print(
        f"[swa-plugin] pid {os.getpid()}: patched {len(windows)} layers "
        f"(sinks {cfg.get('num_sinks', 0)}, quest {cfg.get('quest_budget', 0)}, "
        f"snapkv {cfg.get('snapkv_budget', 0)})",
        flush=True,
    )
