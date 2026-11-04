#!/usr/bin/env python
"""Controlled throughput benchmark: does cropping attention actually go faster?

The accuracy eval cannot answer this, because there the model decides how many
tokens to emit -- and a cropped model rambles, so it emits more. Here every
configuration does *exactly* the same amount of token-level work:

  * prompts are synthetic and padded to an exact token count,
  * `min_tokens == max_tokens` with `ignore_eos`, so every request emits the
    same number of tokens,
  * the batch is fixed, and prefill is timed separately from decode.

The only thing that varies is the attention encoding and the window, so any
time difference is attributable to attention.

    python benchmark_speed.py
    python benchmark_speed.py --context-lengths 8192 65536 --batch 16
"""

from __future__ import annotations

# This file lives in throughput/, so put the repo root on the path: Python
# puts the *script's* directory on sys.path, not the working directory.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import json
import multiprocessing as mp
import os
import random
import statistics
import tempfile
import time
from pathlib import Path

from swa_bench import encoding as enc
from swa_bench import gpus

DEFAULT_MODEL = "Qwen/Qwen3.5-4B"


def _worker(
    gpu_id: int,
    model: str,
    windows: dict[int, int],
    context_length: int,
    output_tokens: int,
    batch: int,
    max_model_len: int,
    repeats: int,
    out_path: str,
    backend: str | None = None,
    num_sinks: int = 0,
    prefix_from_prompt: bool = False,
    snapkv_budget: int = 0,
    eager: bool = False,
    quest_budget: int = 0,
    quest_page: int = 16,
    quest_fused: bool = False,
    quest_refresh: int = 0,
    quest_per_layer: dict | None = None,
    tensor_parallel: int = 1,
) -> None:
    _gpus = [gpu_id] if isinstance(gpu_id, int) else list(gpu_id)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in _gpus)
    # vLLM forks its TP workers from this process; that fork is the only reason
    # the attention patch above reaches them. Pin it so a stray `spawn` cannot
    # silently produce stock numbers under a cropped label.
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "fork"
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    from swa_bench.vllm_patch import apply_sliding_window_patch

    if quest_budget:
        from swa_bench.quest_attention import configure_quest
        configure_quest(quest_budget, quest_page, fused=quest_fused, refresh=quest_refresh,
                        per_layer=quest_per_layer)
    apply_sliding_window_patch(windows, num_sinks, prefix_from_prompt)
    if snapkv_budget:
        from swa_bench.sink_attention import configure_snapkv
        configure_snapkv(snapkv_budget)

    # At TP>1 the model is built in SPAWNED workers, which start with clean
    # modules and lose everything configured above. Publish the settings so
    # `vllm_plugin/swa_bench_plugin.py` can reinstall them inside each worker.
    # See swa_bench.engine._export_patch_env for the full reasoning.
    from types import SimpleNamespace
    from swa_bench.engine import _export_patch_env
    _export_patch_env(windows, SimpleNamespace(
        num_sinks=num_sinks, prefix_from_prompt=prefix_from_prompt,
        snapkv_budget=snapkv_budget, quest_budget=quest_budget,
        quest_page=quest_page, quest_fused=quest_fused,
        quest_refresh=quest_refresh, quest_budget_map=quest_per_layer or {},
    ))

    # vLLM 0.24 dropped the VLLM_ATTENTION_BACKEND environment variable in favour
    # of this config field, so setting the old variable silently does nothing.
    extra = {"attention_config": {"backend": backend}} if backend else {}

    llm = LLM(
        model=model,
        tensor_parallel_size=tensor_parallel,
        max_model_len=max_model_len,
        gpu_memory_utilization=0.85,
        max_num_seqs=batch,
        language_model_only=True,
        disable_log_stats=True,
        enable_prefix_caching=False,
        # SnapKV now consumes its plan on the device (see `snapkv_store`), so it
        # captures like approach 3 and neither arm needs eager. `--eager` forces
        # both arms eager, which is how the pre-fix numbers were measured and the
        # only way to compare the two implementations on equal terms.
        enforce_eager=eager,
        **extra,
    )

    # Synthetic prompts of an exact length. Distinct random ids per request so no
    # request can benefit from a shared prefix.
    rng = random.Random(0)
    prompt_length = context_length - output_tokens
    prompts = [
        TokensPrompt(
            prompt_token_ids=[rng.randrange(1000, 100_000) for _ in range(prompt_length)]
        )
        for _ in range(batch)
    ]

    def run(max_tokens: int) -> float:
        params = SamplingParams(
            temperature=0.0,
            max_tokens=max_tokens,
            min_tokens=max_tokens,
            ignore_eos=True,
        )
        started = time.perf_counter()
        llm.generate(prompts, params, use_tqdm=False)
        return time.perf_counter() - started

    run(1)  # warm up kernels and cudagraphs at this shape

    # Repeat and take the median: a single decode phase is a few seconds long, so
    # one sample cannot distinguish a real attention saving from run-to-run jitter.
    prefill_samples = [run(1) for _ in range(repeats)]
    total_samples = [run(output_tokens) for _ in range(repeats)]

    prefill_s = statistics.median(prefill_samples)
    total_s = statistics.median(total_samples)
    decode_s = total_s - prefill_s
    Path(out_path).write_text(
        json.dumps(
            {
                "context_length": context_length,
                "output_tokens": output_tokens,
                "batch": batch,
                "repeats": repeats,
                "window": max(windows.values()) if windows else None,
                "num_cropped_layers": len(windows),
                "num_sinks": num_sinks,
                "snapkv_budget": snapkv_budget,
                "quest_budget": quest_budget,
                "quest_page": quest_page,
                "quest_fused": quest_fused,
                "quest_refresh": quest_refresh,
                "prefix_from_prompt": prefix_from_prompt,
                "backend": backend or "auto",
                "prefill_s": prefill_s,
                "total_s": total_s,
                "decode_s": decode_s,
                "prefill_samples": prefill_samples,
                "total_samples": total_samples,
                "prefill_tokens_per_s": batch * prompt_length / prefill_s,
                "decode_tokens_per_s": batch * output_tokens / decode_s,
            }
        )
    )


def measure(gpu_id: int, model: str, windows: dict[int, int], **kwargs) -> dict:
    context = mp.get_context("spawn")
    # the worker is a separate process, so it hands its result back through a
    # file; tempfile honours TMPDIR, which a cluster node may need it to
    out_path = (
        f"{tempfile.gettempdir()}/swa_speed_{os.getpid()}_{kwargs['context_length']}_{len(windows)}"
        f"_s{kwargs.get('num_sinks', 0)}_snap{kwargs.get('snapkv_budget', 0)}"
        f"_q{kwargs.get('quest_budget', 0)}"
        f"{'_eager' if kwargs.get('eager') else ''}.json"
    )
    process = context.Process(
        target=_worker, args=(gpu_id, model, windows), kwargs={**kwargs, "out_path": out_path}
    )
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"benchmark worker failed (exit {process.exitcode})")
    payload = json.loads(Path(out_path).read_text())
    os.unlink(out_path)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--context-lengths", type=int, nargs="+", default=[2048, 8192, 32768])
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--window-fraction", type=float, default=0.5)
    parser.add_argument(
        "--windows",
        type=int,
        nargs="+",
        default=None,
        help="absolute windows to sweep at every context length, instead of "
        "--window-fraction. A window >= the context length is semantically a "
        "no-op mask, which isolates SWA bookkeeping overhead from real masking.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="timed repetitions per phase; the median is reported",
    )
    parser.add_argument(
        "--crop-counts",
        type=int,
        nargs="+",
        default=None,
        help="how many of the full-attention layers to crop, sweeping the "
        "earliest k. Defaults to all of them. Combined with a no-op window this "
        "separates per-step, per-KV-cache-group bookkeeping (cost independent "
        "of k) from per-layer kernel cost (cost proportional to k).",
    )
    parser.add_argument("--gpus", type=int, nargs="+", default=None)
    parser.add_argument("--tensor-parallel", type=int, default=1,
                        help="GPUs per replica, for models that do not fit one device")
    parser.add_argument(
        "--backend",
        default=None,
        help="force a vLLM attention backend, e.g. TRITON_ATTN or FLASH_ATTN. "
        "Default lets vLLM choose (FLASH_ATTN on these A100s). The sliding-window "
        "decode tax was localised to FlashAttention-2's windowed paged kernel "
        "(section 3.3.7), so a backend that does not share that code path should "
        "not share the tax -- this flag is how that is tested.",
    )
    parser.add_argument(
        "--num-sinks",
        type=int,
        default=0,
        help="retain this many initial tokens in every cropped layer in addition "
        "to the window (Lambda-shaped attention, section 3.6.6). This is the "
        "configuration that wins on accuracy, and it costs a *second* attention "
        "call per cropped layer plus a log-sum-exp merge, so its throughput is not "
        "the plain-SWA throughput at the same window. Requires FLASH_ATTN: the "
        "merge path is implemented against FlashAttention's paged kernel.",
    )
    parser.add_argument(
        "--snapkv-budget",
        type=int,
        default=0,
        help="approach 4: tokens of SnapKV-placed sink budget.",
    )
    parser.add_argument("--quest-budget", type=int, default=0,
                        help="Quest query-aware page top-k budget in tokens (0 = off)")
    parser.add_argument("--quest-page", type=int, default=16)
    parser.add_argument("--quest-fused", action="store_true")
    parser.add_argument("--quest-refresh", type=int, default=0)
    parser.add_argument("--quest-budgets", type=int, nargs="+", default=None,
                        help="per-layer Quest budgets, one per full-attention layer")
    parser.add_argument(
        "--eager",
        action="store_true",
        help="force eager execution for BOTH arms. Only needed to reproduce the "
        "pre-fix SnapKV measurements; the current implementation captures.",
    )
    parser.add_argument(
        "--prefix-from-prompt",
        action="store_true",
        help="treat --num-sinks as a cap and retain min(prompt_len, --num-sinks) "
        "per request. With the synthetic fixed-length prompts used here every "
        "request has the same prompt length, so this differs from a fixed prefix "
        "only in the one extra elementwise minimum it costs.",
    )
    parser.add_argument(
        "--window-vector",
        type=int,
        nargs="+",
        default=None,
        help="measure ONE phase-2 candidate: an exponent per full-attention "
        "layer, window = 2**k, k=16 meaning the layer is left alone. Overrides "
        "--windows / --window-fraction / --crop-counts, which can only describe "
        "a uniform window over a prefix of the layers. The phase-2 search "
        "returns wildly non-uniform vectors (layer 31 tolerating a 1-token "
        "window while layer 27 loses 30 points at 256), and the paper's "
        "surrogate cost function -- fitted on uniform windows of 256-2048 -- "
        "cannot estimate those. This measures them instead of extrapolating.",
    )
    parser.add_argument(
        "--skip-baseline", action="store_true",
        help="do not measure the full-attention baseline in this invocation. The "
        "baseline takes ~22 min at a 64k generation and is identical in every "
        "invocation, so when the grid is split across GPUs it should be measured "
        "once rather than once per lane.",
    )
    parser.add_argument("--out", type=Path, default=Path("results/throughput/speed.json"))
    args = parser.parse_args()

    layer_types = enc.load_layer_types(args.model)
    full_layers = enc.full_attention_layers(layer_types)
    picked = gpus.pick_free_gpus(args.tensor_parallel, args.gpus)
    gpu_id = picked[0] if args.tensor_parallel == 1 else picked[:args.tensor_parallel]
    max_model_len = max(args.context_lengths) + 64

    vector = (
        enc.validate_vector(args.window_vector, len(full_layers))
        if args.window_vector is not None
        else None
    )
    if vector is not None:
        print(f"[speed] candidate {enc.describe_vector(vector, full_layers)}")

    rows = []
    for context_length in args.context_lengths:
        # Baseline first, then the cropped variant(s).
        variants = [] if args.skip_baseline else [
            (enc.baseline_encoding(len(full_layers)), {}, None)
        ]
        if vector is not None:
            # One candidate, its own window per layer. `window` is reported as
            # the largest retained window, which is what bounds the KV a cropped
            # layer has to keep.
            windows = enc.vector_windows(vector, full_layers)
            variants.append(
                (enc.vector_bits(vector), windows, max(windows.values(), default=None))
            )
        else:
            sweep = args.windows or [int(args.window_fraction * context_length)]
            crop_counts = args.crop_counts or [len(full_layers)]
            for window in sweep:
                for count in crop_counts:
                    cropped = full_layers[:count]
                    encoding_bits = "".join(
                        "0" if layer in cropped else "1" for layer in full_layers
                    )
                    variants.append(
                        (encoding_bits, {layer: window for layer in cropped}, window)
                    )
        for encoding_bits, windows, window in variants:
            print(f"[speed] L={context_length} encoding={encoding_bits} window={window or 'full'}")
            row = measure(
                gpu_id,
                args.model,
                windows,
                context_length=context_length,
                output_tokens=args.output_tokens,
                batch=args.batch,
                max_model_len=max_model_len,
                repeats=args.repeats,
                backend=args.backend,
                num_sinks=args.num_sinks,
                prefix_from_prompt=args.prefix_from_prompt,
                snapkv_budget=args.snapkv_budget,
                eager=args.eager,
                quest_budget=args.quest_budget,
                quest_page=args.quest_page,
                quest_fused=args.quest_fused,
                quest_refresh=args.quest_refresh,
                quest_per_layer=(dict(zip(full_layers, args.quest_budgets))
                                 if args.quest_budgets else None),
                tensor_parallel=args.tensor_parallel,
            )
            row["encoding"] = encoding_bits
            rows.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2))

    header = (
        f"{'context':>8} {'encoding':>10} {'window':>7} {'prefill s':>10} "
        f"{'prefill tok/s':>14} {'decode s':>9} {'decode tok/s':>13} {'spread':>7}"
    )
    print("\n" + header)
    print("-" * len(header))
    for row in rows:
        samples = row["total_samples"]
        spread = (max(samples) - min(samples)) / row["total_s"]
        print(
            f"{row['context_length']:>8} {row['encoding']:>10} "
            f"{str(row['window'] or 'full'):>7} {row['prefill_s']:>10.2f} "
            f"{row['prefill_tokens_per_s']:>14.0f} {row['decode_s']:>9.2f} "
            f"{row['decode_tokens_per_s']:>13.0f} {spread:>6.1%}"
        )
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
