#!/usr/bin/env python
"""Evaluate a window vector, and the stock model, across the benchmark suite.

This is the transfer test. `search_nsga2.py` finds a per-layer window vector
against one dataset (BABILong qa1 at 64k, 100 samples); the number it reports is
in-sample by construction. This driver runs that vector and the untouched model
side by side over whatever else the suite offers, so the claim being made is
about the model rather than about those 100 samples.

Both arms are always run, for every task: a benchmark's absolute score depends on
prompt format, truncation and metric, so the only meaningful quantity is the gap
to the stock model measured under exactly the same harness.

Per-task settings are taken from the task, not from the command line, because
they are part of the benchmark definition -- LongBench assigns each subtask its
own generation length (32-512 tokens), NIAH needs 32. `max_model_len` is then
sized from the *measured* longest rendered prompt plus that budget, so no prompt
is silently truncated and short tasks do not reserve KV for a 64k context they
never use.

Examples:
    # what the phase-2 winner does everywhere, against the stock model
    python run_final_eval.py --vector 16 16 16 16 16 16 12 10 \\
        --tasks longbench niah-depth babilong-suite gsm8k

    # just the stock model, to lay down the reference numbers first
    python run_final_eval.py --baseline-only --tasks longbench

    # what a uniform window does, for the comparison the literature reports
    python run_final_eval.py --vector 10 10 10 10 10 10 10 10 --tasks niah-depth
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from dataclasses import replace
from pathlib import Path

from swa_bench import benchmarks
from swa_bench import encoding as enc
from swa_bench import gpus, results
from swa_bench.engine import GenerationSettings
from swa_bench.evaluate import evaluate

DEFAULT_MODEL = "Qwen/Qwen3.5-4B"
# Enough headroom above the longest measured prompt that rounding never truncates.
PROMPT_HEADROOM = 512


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["longbench", "niah-depth", "babilong-suite", "gsm8k"],
        help="task names or suite aliases; see benchmarks.SUITE_ALIASES",
    )
    parser.add_argument(
        "--vector",
        type=int,
        nargs="+",
        default=None,
        help="the window vector to evaluate against the stock model",
    )
    parser.add_argument(
        "--trust-remote-code", action="store_true",
        help="let vLLM execute the model repository's own modelling code. "
        "Required by vendors whose architecture is not in transformers yet "
        "(Kimi-K2.6 fails to load without it). Off by default because it runs "
        "code from the model directory.",
    )
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="run only the stock model, laying down the reference numbers",
    )
    parser.add_argument(
        "--approach",
        type=int,
        choices=(2, 3, 4),
        default=2,
        help="which attention treatment the candidate arm uses. 2 = plain "
        "sliding window (vLLM's own window path, so the KV cache shrinks too). "
        "3 = the same plus the task's instruction prefix retained. 4 = 3 plus "
        "dynamically placed sinks. Approaches 3 and 4 keep the FULL KV cache -- "
        "vLLM's sliding-window manager would free block 0, which is the block "
        "the prefix lives in -- so they measure accuracy only, not memory.",
    )
    parser.add_argument(
        "--prefix-tokens",
        type=int,
        default=None,
        help="approach 3/4: leading tokens to retain. Default is measured per "
        "task as everything before the long context begins (182 on BABILong "
        "qa1: instruction, examples and format rule).",
    )
    parser.add_argument(
        "--sink-blocks",
        type=int,
        default=4,
        help="approach 4: how many KV blocks of dynamically placed sink to allow "
        "per cropped layer, on top of the window and the prefix.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, default=100, help="samples per task")
    parser.add_argument("--offset", type=int, default=0)

    parser.add_argument("--data-parallel", type=int, default=3)
    parser.add_argument(
        "--tensor-parallel", type=int, default=1,
        help="GPUs per replica. >1 for models that do not fit one device "
             "(Ornith-397B needs 4). Total GPUs used = data-parallel x this.")
    parser.add_argument(
        "--pipeline-parallel", type=int, default=1,
        help="pipeline stages per replica; GPUs per replica = tensor x pipeline.")
    parser.add_argument("--gpus", type=int, nargs="+", default=None)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="enable Qwen3.5's <think> block. Off by default: on a 64k haystack "
        "this model does not terminate its trace, so nothing gets scored -- see "
        "notes_phase2.md.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="override the per-task generation budget. Leave unset: the budget is "
        "part of the benchmark definition.",
    )
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument(
        "--attention-backend", default="",
        help="vLLM attention backend, e.g. FLASH_ATTN. Required for Quest and the sink paths, which read FlashAttention's impl surface and cache layout; vLLM picks FLASHINFER by default on sm100 and those wrappers break on it.")
    parser.add_argument(
        "--quest-budget", type=int, default=0,
        help="Quest query-aware page top-k budget in tokens (0 = off); keeps the full KV cache")
    parser.add_argument("--quest-page", type=int, default=16)
    parser.add_argument("--quest-budgets", type=int, nargs="+", default=None,
                        help="per-layer Quest budgets in tokens, one per full-attention layer "
                        "(overrides --quest-budget per layer; --quest-budget still enables Quest)")
    parser.add_argument("--quest-fused", action="store_true")
    parser.add_argument("--quest-refresh", type=int, default=0)
    parser.add_argument(
        "--snapkv-budget", type=int, default=0,
        help="approach 4: tokens of SnapKV-placed sink budget, spent on blocks "
             "the model's own attention voted for instead of the leading ones. "
             "0 keeps approach 3's fixed prefix. Implies --enforce-eager, since "
             "block selection is host-side Python that a captured CUDA graph "
             "cannot contain.")

    parser.add_argument("--results-dir", type=Path, default=Path("results_final"))
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="where the summary JSON lands (default: <results-dir>/final_eval.json)",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="log and skip a task that fails instead of stopping the sweep",
    )
    return parser.parse_args()


def prompt_token_lengths(model: str, prompts: list[str]) -> list[int]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    return [len(ids) for ids in tokenizer(prompts, add_special_tokens=False)["input_ids"]]


def _budget_fields(args, full_layers) -> dict:
    if not args.quest_budgets:
        return {}
    if len(args.quest_budgets) != len(full_layers):
        raise SystemExit(f"--quest-budgets needs {len(full_layers)} values")
    from swa_bench.quest_attention import budget_code
    code, bmap = budget_code(args.vector, args.quest_budgets, full_layers)
    return {"quest_budget_code": code, "quest_budget_map": bmap}


def main() -> None:
    args = parse_args()

    if args.vector is None and not args.baseline_only:
        raise SystemExit(
            "Give --vector (the configuration to test) or --baseline-only (just "
            "the stock model). With neither there is nothing to compare."
        )

    if args.approach == 4:
        raise SystemExit(
            "Approach 4 needs the sink planner wired into the attention path "
            "(swa_bench/sink_attention.py), which is not done yet. "
            "swa_bench/dynamic_sinks.py holds the planner and its tests; the "
            "integration is the remaining step. Use --approach 3 meanwhile."
        )

    task_names = benchmarks.expand_suite(args.tasks)
    try:
        layer_types = enc.load_layer_types(args.model)
    except RuntimeError:
        # A model with no `layer_types` is not a hybrid and has no croppable
        # full-attention set, so no CANDIDATE can be built for it. But a
        # stock-only run still makes sense as a reference number, and the
        # baseline arm crops nothing, so the layer map it needs is inert.
        #
        # Kimi-K2.6 is the case this exists for: 61 MLA layers, no
        # `layer_types`, 555 GB. Quest could not run on it even with a genome
        # -- MLA keeps a rank-512 compressed latent, not the per-head K/V pages
        # whose min/max bound Quest scores against (swa_bench/kv_layout.py).
        #
        # Narrow on purpose: ONLY under --baseline-only. Any other arm must
        # keep hitting the original error rather than silently reporting the
        # stock model under a candidate label.
        if not args.baseline_only:
            raise
        from transformers import AutoConfig as _AC
        _t = enc.text_config(_AC.from_pretrained(args.model, trust_remote_code=True))
        layer_types = [enc.FULL_ATTENTION] * int(_t.num_hidden_layers)
        print(f"[model] {args.model} has no `layer_types`: not a hybrid. "
              f"Assuming {len(layer_types)} uncroppable layers for the "
              f"stock-only run. No candidate arm is possible on this model.",
              flush=True)
    full_layers = enc.full_attention_layers(layer_types)
    baseline_vector = enc.baseline_vector(len(full_layers))
    vector = (
        enc.validate_vector(args.vector, len(full_layers))
        if args.vector is not None
        else None
    )

    print(f"[model] {args.model}: {len(full_layers)} full-attention at {full_layers}")
    print(f"[plan]  {len(task_names)} tasks x "
          f"{1 if vector is None else 2} arms, {args.limit} samples each")
    print(f"[plan]  approach {args.approach}"
          + ("  (plain sliding window; KV cache shrinks)" if args.approach == 2
             else "  (window + retained instruction prefix; FULL KV cache kept)"))
    print(f"[plan]  {', '.join(task_names)}")
    if vector is not None:
        print(f"[plan]  candidate {enc.describe_vector(vector, full_layers)}")

    gpu_ids = gpus.pick_free_gpus(args.data_parallel * args.tensor_parallel * args.pipeline_parallel, args.gpus)
    report_path = args.report or args.results_dir / "final_eval.json"
    report: dict = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": args.model,
        "approach": args.approach,
        "vector": vector,
        "baseline_vector": baseline_vector,
        "limit": args.limit,
        "offset": args.offset,
        "thinking": args.thinking,
        "tasks": {},
    }

    def flush() -> None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2))

    for position, name in enumerate(task_names, start=1):
        print(f"\n{'=' * 78}\n[task {position}/{len(task_names)}] {name}\n{'=' * 78}")
        try:
            task = benchmarks.get_benchmark_task(name)
            split = task.default_split
            examples = task.load(split, args.limit, args.offset)
            prompts = benchmarks.render_prompts(
                task, examples, args.model, args.thinking
            )
            lengths = prompt_token_lengths(args.model, prompts)

            # Approach 3 retains the task's own instruction block. Measured on
            # the rendered prompts rather than assumed, and taken as the maximum
            # over them so no example loses part of its instructions.
            prefix_tokens = 0
            if args.approach >= 3:
                prefix_tokens = args.prefix_tokens or (
                    benchmarks.measure_prefix_tokens(task, prompts, args.model) or 0
                )
                if not prefix_tokens:
                    print(
                        f"[task] SKIPPED for approach {args.approach}: no context "
                        f"boundary is identifiable, so 'keep the input in "
                        f"attention' has no meaning here (the whole prompt is "
                        f"the input)."
                    )
                    report["tasks"][name] = {
                        "error": "approach 3/4 undefined: no context boundary"
                    }
                    flush()
                    continue
                print(f"[task] retaining the first {prefix_tokens} tokens (approach "
                      f"{args.approach})")

            # The generation budget belongs to the benchmark, not to the caller.
            budget = args.max_new_tokens or getattr(task, "max_new_tokens", 256)

            # ---- can this benchmark tell the two arms apart at all? --------
            #
            # A cropped layer attends to min(seq_len, W + prefix) keys, so a
            # sequence no longer than W + prefix is covered COMPLETELY and the
            # cropped model computes exactly what the stock model computes --
            # identical, not merely similar. On a short-prompt benchmark that is
            # the normal case, and a row showing "no difference" then carries no
            # information about the window: it reports that the window was never
            # reached.
            #
            # So measure it instead of leaving a reader to assume. The narrowest
            # cropped layer sets the threshold, because that is the first layer
            # to start dropping keys.
            discriminating = None
            if vector is not None:
                windows = enc.vector_windows(vector, full_layers)
                if windows:
                    threshold = min(windows.values()) + prefix_tokens
                    # The sequence grows as the model generates, so the honest
                    # upper bound on what a layer sees is prompt + budget.
                    over_prompt = sum(1 for n in lengths if n > threshold)
                    over_total = sum(1 for n in lengths if n + budget > threshold)
                    discriminating = {
                        "narrowest_attended_keys": threshold,
                        "prompts_over_threshold": over_prompt,
                        "with_generation_over_threshold": over_total,
                        "n": len(lengths),
                        "fraction_affected": over_prompt / len(lengths),
                    }
                    if over_total == 0:
                        print(f"[task] NOT DISCRIMINATING: every sequence stays "
                              f"under {threshold:,} keys (narrowest cropped "
                              f"window {min(windows.values()):,} + prefix "
                              f"{prefix_tokens}), so the window never drops a "
                              f"key and the two arms compute the same FUNCTION. "
                              f"Not the same arithmetic, though: the prefix path "
                              f"always makes two attention calls and merges them "
                              f"by log-sum-exp, so a borderline token can still "
                              f"flip. Expect ~0 delta with a handful of examples "
                              f"changed; it is a no-regression check, not "
                              f"evidence about the window.")
                    elif over_prompt == 0:
                        print(f"[task] marginal: no prompt exceeds {threshold:,} "
                              f"keys, but {over_total}/{len(lengths)} would once "
                              f"the model has generated {budget} tokens")
                    else:
                        print(f"[task] discriminating: {over_prompt}/{len(lengths)} "
                              f"prompts ({over_prompt / len(lengths):.0%}) exceed "
                              f"{threshold:,} keys, so the window actually bites")
            max_model_len = max(lengths) + PROMPT_HEADROOM + budget
            print(
                f"[task] {len(examples)} examples | prompt tokens "
                f"min {min(lengths)} median {sorted(lengths)[len(lengths) // 2]} "
                f"max {max(lengths)} | budget {budget} | "
                f"max_model_len {max_model_len}"
            )

            settings = GenerationSettings(
                model=args.model,
                max_model_len=max_model_len,
                max_new_tokens=budget,
                temperature=args.temperature,
                seed=args.seed,
                enable_thinking=args.thinking,
                num_sinks=prefix_tokens,
                prefix_from_prompt=False,
                snapkv_budget=args.snapkv_budget,
                quest_budget=args.quest_budget,
                quest_page=args.quest_page,
                quest_fused=args.quest_fused,
                quest_refresh=args.quest_refresh,
                **_budget_fields(args, full_layers),
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_num_seqs=args.max_num_seqs,
                enforce_eager=args.enforce_eager,
                tensor_parallel_size=args.tensor_parallel,
                pipeline_parallel_size=args.pipeline_parallel,
                backend=args.attention_backend,
                trust_remote_code=args.trust_remote_code,
            )

            def run(exponents: list[int]) -> results.RunResult:
                return evaluate(
                    task=task,
                    examples=examples,
                    prompts=prompts,
                    exponents=exponents,
                    full_layers=full_layers,
                    layer_types=layer_types,
                    gpu_ids=gpu_ids,
                    settings=settings,
                    results_dir=args.results_dir,
                    split=split,
                    offset=args.offset,
                    force=args.force,
                )

            entry: dict = {
                "metric": getattr(task, "metric_name", "accuracy"),
                "budget": budget,
                "num_examples": len(examples),
                "prompt_tokens_max": max(lengths),
                "approach": args.approach,
                "prefix_tokens": prefix_tokens,
                # Whether this benchmark can distinguish the arms at all. Must
                # live in `entry`: `report["tasks"][name]` is overwritten with
                # `entry` at the end of the task, so anything written straight
                # into report["tasks"][name] earlier is silently discarded.
                "discriminating": discriminating,
            }
            # The stock-model arm is approach 1: no window, so no prefix and no
            # sinks either. `evaluate` drops them when nothing is cropped, but
            # being explicit keeps the reference run identical across approaches
            # and therefore shareable between them via the cache.
            baseline_settings = replace(settings, num_sinks=0, quest_budget=0,
                                        quest_fused=False, quest_refresh=0,
                                        quest_budget_code="", quest_budget_map={})
            baseline = evaluate(
                task=task, examples=examples, prompts=prompts,
                exponents=baseline_vector, full_layers=full_layers,
                layer_types=layer_types, gpu_ids=gpu_ids,
                settings=baseline_settings, results_dir=args.results_dir,
                split=split, offset=args.offset, force=args.force,
            )
            entry["baseline"] = baseline.metrics
            print(f"[task] stock model  score {baseline.metrics['mean_score']:.1%}")

            if vector is not None:
                candidate = run(vector)
                entry["candidate"] = candidate.metrics
                delta = (
                    candidate.metrics["mean_score"] - baseline.metrics["mean_score"]
                )
                entry["delta"] = delta
                # Both arms saw the same examples under greedy decoding, so the
                # paired interval is the one that describes the difference. The
                # per-arm intervals overlap heavily at these sample sizes and say
                # almost nothing about whether the window cost anything.
                paired = results.paired_score_delta(baseline, candidate)
                entry["paired"] = paired
                low, high = paired["ci95"]
                mark = "" if low <= 0 <= high else "  *"
                print(
                    f"[task] candidate    score "
                    f"{candidate.metrics['mean_score']:.1%}  ({delta:+.1%})"
                )
                print(
                    f"[task] paired delta {paired['delta']:+.1%} "
                    f"[{low:+.1%}, {high:+.1%}]  "
                    f"{paired['changed']}/{paired['n']} examples changed{mark}"
                )
            report["tasks"][name] = entry
        except Exception as error:  # noqa: BLE001 - one bad task must not sink the sweep
            print(f"[task] FAILED: {type(error).__name__}: {error}")
            traceback.print_exc()
            report["tasks"][name] = {"error": f"{type(error).__name__}: {error}"}
            if not args.keep_going:
                flush()
                raise
        flush()

    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    flush()
    print_report(report, full_layers)


def print_report(report: dict, full_layers: list[int]) -> None:
    rows = [(name, entry) for name, entry in report["tasks"].items()]
    ok = [(name, entry) for name, entry in rows if "baseline" in entry]
    width = max([len(name) for name, _ in rows] + [12])
    has_candidate = any("candidate" in entry for _, entry in ok)

    header = f"{'task':<{width}} {'metric':>18} {'stock':>8}"
    if has_candidate:
        header += f" {'candidate':>10} {'delta':>8}  {'paired 95% CI':>20}"
    print(f"\n{'=' * len(header)}\n{header}\n{'-' * len(header)}")
    for name, entry in ok:
        line = (
            f"{name:<{width}} {entry['metric']:>18} "
            f"{entry['baseline']['mean_score']:>7.1%}"
        )
        if "candidate" in entry:
            line += (
                f" {entry['candidate']['mean_score']:>9.1%} {entry['delta']:>+8.1%}"
            )
            paired = entry.get("paired")
            if paired:
                low, high = paired["ci95"]
                line += (f"  [{low:+.1%}, {high:+.1%}]"
                         + ("" if low <= 0 <= high else " *"))
        print(line)
    print("=" * len(header))

    if ok:
        stock = sum(e["baseline"]["mean_score"] for _, e in ok) / len(ok)
        print(f"{'MEAN':<{width}} {'':>18} {stock:>7.1%}", end="")
        if has_candidate:
            scored = [e for _, e in ok if "candidate" in e]
            cand = sum(e["candidate"]["mean_score"] for e in scored) / len(scored)
            print(f" {cand:>9.1%} {cand - stock:>+8.1%}")
        else:
            print()

    marked = any(
        entry.get("paired") and not (entry["paired"]["ci95"][0] <= 0
                                     <= entry["paired"]["ci95"][1])
        for _, entry in ok
    )
    if marked:
        print("* the paired interval excludes zero: a real difference, not noise.")

    # Rows a short-prompt benchmark cannot speak to. Called out explicitly,
    # because "+0.0%" there means "the window was never reached", not "cropping
    # is harmless" -- and the two read identically in a table.
    blind = [name for name, entry in ok
             if (entry.get("discriminating") or {}).get(
                 "with_generation_over_threshold") == 0]
    if blind:
        print(f"\nNOT DISCRIMINATING ({len(blind)}): "
              f"{', '.join(blind)}")
        print("  Every sequence in these tasks fits inside the narrowest cropped")
        print("  window plus its prefix, so both arms perform the SAME")
        print("  computation. A 0.0% delta is arithmetic, not evidence; treat")
        print("  these as a no-regression check only.")
    failed = [name for name, entry in rows if "error" in entry]
    if failed:
        print(f"\nfailed: {', '.join(failed)}")
    if report.get("vector"):
        print(f"\ncandidate = {enc.describe_vector(report['vector'], full_layers)}")


if __name__ == "__main__":
    main()
