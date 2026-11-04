#!/usr/bin/env python
"""Multi-objective search over per-layer attention windows, with NSGA-II.

Replaces an earlier greedy per-position bisection. Two objectives, no
constraint and no ordering:

    cost     = sum of the window sizes over all full-attention layers (sum 2**k)
    accuracy = the task score of the whole configuration

Why the greedy search needed replacing, in its own numbers. It set layer 31 to a
1-token window first, because that was free in isolation -- and a 1-token window
saves almost nothing, since `16-16-16-16-13-16-16-0` still costs 401,409 of the
stock model's 524,288 (a 23% saving for a configuration that fails held-out
validation). Meanwhile `16-15-15-15-15-15-15-15` costs 294,912. The greedy order
could not reach the cheaper region because its first, irrevocable step spent the
accuracy budget on the layer with the least cost to give. And every later
position was then measured *conditional* on that step: layer 27 cropped alone
costs nothing (+3.0%), but cropped after layer 31 it costs 30 points, and the
greedy search recorded the second number.

A population over whole configurations has neither problem. An interaction
between two layers is a property of an individual that contains both, and no
step is irrevocable.

**Parallelism.** A generation is embarrassingly parallel, so candidates are
evaluated one per GPU concurrently -- which is where the wall-clock saving comes
from, since a fresh vLLM engine per candidate costs ~90s of the ~2min step and
that cost is paid three times over in parallel rather than in series.

Examples:
    # the quick check: GSM8K, small population, few generations
    python search_nsga2.py --task gsm8k --limit 200 --population 12 --generations 6

    # resume: evaluations are cached on disk by configuration
    python search_nsga2.py --task gsm8k --limit 200 --population 12 --generations 12
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from swa_bench import benchmarks
from swa_bench import encoding as enc
from swa_bench import gpus, ledger as ledger_mod, nsga2, results
from swa_bench.engine import GenerationSettings
from swa_bench.evaluate import evaluate

# The model the built-in cost coefficients (throughput_model.PLAIN) were
# fitted to. Any other model needs its own --throughput-fit.
FITTED_MODEL = "Qwen/Qwen3.5-4B"


def free_mib(gpu: int) -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total",
         "--format=csv,noheader,nounits", "-i", str(gpu)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    used, total = (int(x) for x in out.split(","))
    return total - used


def wait_for_gpu(lane: list[int], need_mib: int, timeout: float = 300.0) -> None:
    """Block until every GPU in `lane` has `need_mib` free.

    A lane runs its candidates back to back, and vLLM's replica process does not
    always release its CUDA memory the instant it exits -- so the next engine can
    find the GPU still occupied and abort with "Free memory on device ... is less
    than desired GPU memory utilization". That is a race in the harness, not a
    real shortage, so the fix is to wait for the memory rather than to lower the
    reservation until it happens to fit.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        if all(free_mib(g) >= need_mib for g in lane):
            return
        time.sleep(2.0)
    shortfall = {g: free_mib(g) for g in lane}
    raise RuntimeError(
        f"GPUs {lane} still short of {need_mib} MiB after {timeout:.0f}s: {shortfall}"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--task", default="gsm8k")
    p.add_argument("--split", default=None)
    p.add_argument("--model", required=True)
    p.add_argument("--limit", type=int, default=200, help="samples per evaluation")
    p.add_argument("--offset", type=int, default=0)

    p.add_argument("--population", type=int, default=12)
    p.add_argument("--generations", type=int, default=6)
    p.add_argument("--seed", type=int, default=0, help="RNG seed for the search")
    p.add_argument(
        "--cost-objective", choices=("time", "window-sum"), default="time",
        help="'time' (default) minimises estimated seconds per 1M generated "
        "tokens, from the throughput model fitted to measured tokens/s. "
        "'window-sum' minimises the total attended tokens (sum of 2**k), the "
        "original objective, kept so earlier runs stay reproducible. They "
        "disagree: a token count says a 16,384-token window costs a quarter of "
        "full attention, while the measurement says it costs the same, because "
        "the windowed kernel is ~3.5x more expensive per key.",
    )
    p.add_argument("--quest-budget", type=int, default=0,
                   help="evaluate candidates with Quest attention (quest_attention.py) at "
                   "this budget; cropped layers' genes are the recent window")
    p.add_argument("--extra-task", action="append", default=[], metavar="TASK",
                   help="also score every candidate on TASK (same --limit/--offset, the "
                   "task's own generation budget). Accuracy = mean over tasks; feasible "
                   "only if EACH task is within --accuracy-tolerance of stock. Repeatable.")
    p.add_argument("--quest-page", type=int, default=16, help="Quest page size in tokens")
    p.add_argument("--quest-fused", action="store_true", help="fused Triton Quest decode")
    p.add_argument("--quest-refresh", type=int, default=0,
                   help="re-select Quest pages every N decode steps (implies fused kernels)")
    p.add_argument("--quest-window-exps", type=int, nargs="+", default=[8, 9, 10, 11, 12],
                   help="pair mode: allowed window exponents (full attention is always allowed)")
    p.add_argument("--quest-budget-exps", type=int, nargs="+", default=[8, 9, 10, 11, 12],
                   help="pair mode: allowed budget exponents")
    p.add_argument("--quest-evolve-budget", action="store_true",
                   help="pair mode: evolve each layer's Quest budget as well as its window, "
                   "both over 256..4096 (genome = 16 windows + 16 budgets)")
    p.add_argument("--quest-fit", type=Path, default=None,
                   help="Quest cost table (throughput/quest_cost_bench.py); required "
                   "with --quest-budget, and sets the alphabet to windows cheaper than full")
    p.add_argument(
        "--throughput-fit", type=Path, default=None,
        help="this model's own throughput fit (throughput/fit_model.py). "
        "Required for any model but Qwen3.5-4B: the built-in coefficients are "
        "the 4B's. Also sets the search alphabet from the fit's break-even.",
    )
    p.add_argument(
        "--crossover-rate", type=float, default=0.9,
        help="probability that a selected pair actually recombines",
    )
    p.add_argument(
        "--mutation-rate", type=float, default=None,
        help="per-gene mutation probability (default 1/n_layers)",
    )

    p.add_argument("--gpus", type=int, nargs="+", default=None)
    p.add_argument(
        "--gpus-per-eval", type=int, default=1,
        help="GPUs given to one evaluation. 1 means the population is evaluated "
        "one candidate per GPU concurrently, which is the point.",
    )
    p.add_argument(
        "--attention-backend", default="",
        help="vLLM attention backend, e.g. TRITON_ATTN. Empty lets vLLM choose, "
        "which on Ornith means FLASHINFER -- whose metadata splits the batch "
        "into prefill/decode sub-objects and is REORDERED, so Quest reads the "
        "wrong sequence's pages and returns plausible wrong accuracy rather "
        "than crashing: see the backend note in README. A search optimising against "
        "silently wrong scores is the phase-2b failure. Pin it.",
    )
    p.add_argument(
        "--tensor-parallel", type=int, default=1,
        help="GPUs per model replica. Must divide --gpus-per-eval. Ornith-397B "
        "is 378 GB and does not fit one 189 GB GB200, so it needs 4; leaving "
        "this at 1 makes the engine treat the lane's GPUs as independent "
        "replicas and each OOMs trying to load the whole model.",
    )
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--max-model-len", type=int, default=None,
                   help="default: measured longest prompt + budget + headroom")
    p.add_argument(
        "--max-num-seqs", type=int, default=256,
        help="concurrent sequences. GSM8K prompts are ~84 tokens, so a large "
        "batch costs almost no KV and the whole slice runs in one wave.",
    )
    p.add_argument(
        "--accuracy-tolerance", type=float, default=0.03,
        help="how far below the stock model a configuration may fall and still "
             "count as a solution, in accuracy POINTS (0.03 = 3 points, the "
             "project convention since phase 2). The floor is computed from the "
             "measured all-full baseline, so it adapts to the task. Anything "
             "below it can never reach the reported front, however fast it is. "
             "Set 0 to require no regression, or a huge value to disable.")
    p.add_argument(
        "--min-accuracy", type=float, default=None,
        help="absolute accuracy floor, overriding --accuracy-tolerance.")
    p.add_argument(
        "--ledger", type=Path, default=Path("configuration_ledger.json"),
        help="persistent record of every configuration ever evaluated. A "
             "candidate already in here is not re-run: it is served from the "
             "ledger for free. Keyed by the canonical run filename, so a hit "
             "means the same task, slice, vector, budget, thinking mode and "
             "num_sinks -- see swa_bench/ledger.py.")
    p.add_argument(
        "--no-ledger", action="store_true",
        help="ignore the ledger and re-measure everything on the GPU.")
    p.add_argument(
        "--seed-vector", action="append", default=[], metavar="V",
        help="inject a known-good configuration into generation 0, as "
             "dash- or space-joined exponents, e.g. 9-16-16-16-16-16-16-10. "
             "Repeatable. Genes outside the alphabet are snapped into it.")
    p.add_argument(
        "--gpu-memory-utilization", type=float, default=0.30,
        help="fraction of each GPU vLLM reserves. 0.30 (~24 GiB) is ample for a "
        "short-context task -- 8 GiB of weights plus a KV cache that is trivial "
        "at a 2.5k context -- and reserving less makes the lane-to-lane handover "
        "far less likely to race on memory that has not been freed yet.",
    )
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--no-thinking", action="store_true",
                   help="disable the <think> block. Leave it ON for a "
                        "short-prompt task: with an 84-token prompt the window "
                        "only bites on the GENERATION, so a task whose answer is "
                        "12 tokens long cannot discriminate between windows.")
    p.add_argument("--num-sinks", type=int, default=0,
                   help="retained leading tokens, applied to every candidate")
    p.add_argument("--snapkv-budget", type=int, default=0,
                   help="approach 4: tokens of SnapKV-placed budget per cropped "
                   "layer. Priced into the cost objective, so a configuration "
                   "that crops more layers pays the budget more times.")
    p.add_argument(
        "--prefix-from-prompt", action="store_true",
        help="approach 3: reinterpret --num-sinks as a CAP and retain "
        "min(prompt_len, cap) leading tokens per request, so what survives is "
        "the whole question rather than a fixed count. On GSM8K the prompt is "
        "51-161 tokens, so a cap of 256 keeps every question entirely in "
        "attention alongside the sliding window. Note this path retains the FULL "
        "KV cache -- vLLM's sliding-window manager would free block 0, which is "
        "where the prefix lives -- so it measures accuracy, not memory.",
    )

    p.add_argument(
        "--evaluate", nargs="+", default=None,
        help="evaluate these explicit configurations and stop, instead of "
        "searching. Each is dash-joined exponents, e.g. 16-15-14-13-12-11-10-9. "
        "Uses the same lanes and the same on-disk cache as a search, so anything "
        "measured here is reused by a later search for free.",
    )
    p.add_argument("--results-dir", type=Path, default=Path("results_nsga2"))
    p.add_argument("--trace", type=Path, default=None)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def parse_vector(spec: str) -> list[int]:
    """`9-16-16-16-16-16-16-10` or `9 16 16 ...` -> a list of exponents."""
    parts = spec.replace(",", " ").replace("-", " ").split()
    try:
        return [int(x) for x in parts]
    except ValueError:
        raise SystemExit(f"cannot parse window vector {spec!r}")


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    from swa_bench import throughput_model
    fit = None
    if args.quest_budget:
        if not args.quest_fit:
            raise SystemExit("--quest-budget needs --quest-fit")
        qfit = throughput_model.load_quest_fit(args.quest_fit)
        full = qfit["full_layer_s_per_1m"]
        if args.quest_evolve_budget:
            # every window is allowed: whether a (window, budget) pair beats full
            # attention depends on the budget, and the cost objective prices it
            nsga2.set_alphabet(sorted(args.quest_window_exps) + [enc.KMAX])
            nsga2.select_cost("quest-pair", quest_fit=qfit)
        else:
            alpha = [k for k in (8, 9, 10, 11, 12)
                     if throughput_model.quest_layer_cost(k, args.quest_budget, qfit) < full]
            nsga2.set_alphabet(alpha + [enc.KMAX])
            nsga2.select_cost("quest", quest_fit=qfit, quest_budget=args.quest_budget)
    elif args.throughput_fit:
        fit = throughput_model.load_fit(args.throughput_fit)
        if (fit["model"], fit["snapkv_budget"]) != (args.model, args.snapkv_budget):
            raise SystemExit(f"{args.throughput_fit} is for {fit['model']} at budget "
                             f"{fit['snapkv_budget']}, not {args.model} at {args.snapkv_budget}")
        nsga2.set_alphabet(fit["alphabet"])
    elif args.model != FITTED_MODEL and args.cost_objective == "time":
        raise SystemExit(f"{args.model} needs --throughput-fit; the built-in cost "
                         f"model is {FITTED_MODEL}'s")
    if not args.quest_budget:
        nsga2.select_cost(args.cost_objective, prefix=bool(args.num_sinks),
                          extra_keys=0 if fit else args.snapkv_budget, fit=fit)

    task = benchmarks.get_benchmark_task(args.task)
    task_name = getattr(task, "qualified_name", task.name)
    split = args.split or task.default_split

    layer_types = enc.load_layer_types(args.model)
    full_layers = enc.full_attention_layers(layer_types)
    n_layers = len(full_layers)
    if args.quest_evolve_budget:
        bexps = tuple(sorted(args.quest_budget_exps))
        nsga2.set_pair_mode(n_layers, bexps, canon=10 if 10 in bexps else bexps[-1])

    examples = task.load(split, args.limit, args.offset)
    thinking = not args.no_thinking
    prompts = benchmarks.render_prompts(task, examples, args.model, thinking)
    lengths = benchmarks.prompt_token_lengths(args.model, prompts) \
        if hasattr(benchmarks, "prompt_token_lengths") else None
    if lengths is None:
        from run_final_eval import prompt_token_lengths
        lengths = prompt_token_lengths(args.model, prompts)
    max_model_len = args.max_model_len or (max(lengths) + args.max_new_tokens + 256)

    gpu_ids = gpus.pick_free_gpus(
        max(args.gpus_per_eval, len(args.gpus) if args.gpus else 3), args.gpus
    )
    lanes = [
        gpu_ids[i : i + args.gpus_per_eval]
        for i in range(0, len(gpu_ids), args.gpus_per_eval)
    ]

    settings = GenerationSettings(
        model=args.model, max_model_len=max_model_len,
        max_new_tokens=args.max_new_tokens, temperature=args.temperature,
        seed=0, enable_thinking=thinking, num_sinks=args.num_sinks,
        prefix_from_prompt=args.prefix_from_prompt,
        snapkv_budget=args.snapkv_budget,
        quest_budget=args.quest_budget,
        quest_page=args.quest_page,
        quest_fused=args.quest_fused or bool(args.quest_refresh),
        quest_refresh=args.quest_refresh,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs, enforce_eager=False,
        backend=args.attention_backend,
        tensor_parallel_size=args.tensor_parallel,
    )

    from dataclasses import replace as _dc_replace
    extra = []   # (name, task, split, examples, prompts, settings)
    for spec in args.extra_task:
        t2 = benchmarks.get_benchmark_task(spec)
        sp2 = t2.default_split
        ex2 = t2.load(sp2, args.limit, args.offset)
        pr2 = benchmarks.render_prompts(t2, ex2, args.model, thinking)
        from run_final_eval import prompt_token_lengths as _ptl
        mnt = int(getattr(t2, "max_new_tokens", args.max_new_tokens))
        mml = max(_ptl(args.model, pr2)) + mnt + 256
        extra.append((getattr(t2, "qualified_name", t2.name), t2, sp2, ex2, pr2,
                      _dc_replace(settings, max_new_tokens=mnt, max_model_len=mml)))
        print(f"[task]   + {extra[-1][0]}/{sp2}: {len(ex2)} samples, budget {mnt}, "
              f"max_model_len {mml}")
    if extra and not args.no_ledger:
        print("[ledger] multi-task objective: ledger disabled (per-task result files "
              "on disk still make repeats free)")
        args.no_ledger = True

    print(f"[model]  {args.model}: {n_layers} full-attention layers at {full_layers}")
    print(f"[task]   {task_name}/{split}, {len(examples)} samples from {args.offset}")
    print(f"[task]   prompt tokens: min {min(lengths)} median "
          f"{sorted(lengths)[len(lengths)//2]} max {max(lengths)}; "
          f"budget {args.max_new_tokens}; max_model_len {max_model_len}")
    print(f"[search] NSGA-II, population {args.population}, "
          f"{args.generations} generations, seed {args.seed}")
    print(f"[search] alphabet: "
          f"{' < '.join(nsga2.describe_window(k) for k in nsga2.ALPHABET)}"
          f"  ({len(nsga2.ALPHABET)}**{n_layers} = "
          f"{len(nsga2.ALPHABET) ** n_layers:,} configurations)")
    print(f"[search] mutation steps +/-1 alphabet position (+/-2 sometimes), so a "
          f"child stays near its parent in cost")
    print(f"[search] {len(lanes)} evaluation lane(s): {lanes}")
    if args.cost_objective == "time":
        print(f"[search] objectives: minimise estimated s/1M tokens, maximise accuracy")
        print(f"[search] stock model: {nsga2.cost(nsga2.stock_genes(n_layers)):.1f} s/1M "
              f"= {1e6 / nsga2.cost(nsga2.stock_genes(n_layers)):.1f} tok/s")
        if not args.quest_budget:
            print(f"[search] a window wider than "
                  f"{throughput_model.cropped_breakeven_keys(fit or throughput_model.PREFIX):,.0f} keys is predicted to be "
                  f"SLOWER than full attention")
        else:
            print(f"[search] QUEST budget {args.quest_budget}: gene = recent window; "
                  f"windows at least as costly as full attention are excluded")
    else:
        print(f"[search] objectives: minimise sum of 2**k, maximise accuracy")
        print(f"[search] cost of the stock model = "
              f"{nsga2.cost(nsga2.stock_genes(n_layers)):,.0f} tokens")
    if args.num_sinks:
        kind = (f"min(prompt_len, {args.num_sinks}) per request"
                if args.prefix_from_prompt else f"{args.num_sinks} fixed")
        print(f"[search] APPROACH 3: retaining a prefix of {kind} in every "
              f"cropped layer, in addition to its window")
        print(f"[search] the prefix adds ~{args.num_sinks} tokens per cropped "
              f"layer to the true attended count; the cost objective below is "
              f"the window term only, as specified")

    if args.min_accuracy is not None:
        print(f"[constraint] accuracy floor {args.min_accuracy:.1%} (given "
              f"explicitly)")
    else:
        print(f"[constraint] accuracy floor = baseline - "
              f"{args.accuracy_tolerance:.1%}, set once the all-full baseline "
              f"is measured")
    print(f"[constraint] handled by Deb's constrained domination: an infeasible "
          f"candidate stays in the population as a stepping stone but can never "
          f"outrank a feasible one, and infeasible candidates are ordered by "
          f"how far below the floor they sit")

    trace_path = args.trace or args.results_dir / "nsga2_trace.json"
    trace: dict = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": args.model, "task": task_name, "split": split,
        "slice": {"offset": args.offset, "size": len(examples)},
        "full_attention_layers": full_layers,
        "population": args.population, "generations": args.generations,
        "seed": args.seed, "num_sinks": args.num_sinks,
        "cost_objective": args.cost_objective,
        "generation_settings": vars(settings),
        "evaluations": [], "generations_log": [],
    }

    # `flush` runs from every evaluation thread, and it both serialises `trace`
    # and renames a temp file into place. Both need the lock: json.dumps while
    # another thread appends to trace["evaluations"] can serialise an
    # inconsistent structure, and a temp path shared between threads means one
    # thread's rename deletes the file another is about to rename (which is
    # exactly how the first version of this died: FileNotFoundError on
    # os.replace).
    trace_lock = threading.Lock()

    def flush() -> None:
        # Atomic: write beside the target then rename. A plain write_text is
        # truncate-then-write, so a crash mid-flush leaves a corrupt trace and
        # a concurrent reader (progress.py) can see a torn file.
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        with trace_lock:
            tmp = trace_path.with_name(trace_path.name + f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(trace, indent=2))
            tmp.replace(trace_path)

    cache: dict[tuple, tuple[float, dict]] = {}

    # The persistent record. Loaded once; a hit means this exact configuration
    # -- same task, slice, vector, budget, thinking mode, num_sinks -- has
    # already been measured, so it costs no GPU time.
    book = ledger_mod.Ledger(args.ledger)
    if not args.no_ledger:
        book.load()
        print(f"[ledger] {args.ledger}: {book.summary()}")
        reusable = sum(
            1 for k in book.entries
            if k.startswith(f"{task_name}_{split}_n{len(examples)}"
                            + (f"_o{args.offset}" if args.offset else "") + "_k")
        )
        print(f"[ledger] {reusable} of them match this task/slice/settings "
              f"prefix and may be reused without a GPU")
    ledger_lock = threading.Lock()

    def settings_for(genes: list[int]):
        """Pair mode carries per-layer budgets in the settings; else unchanged."""
        if not nsga2.PAIR_N:
            return settings
        from dataclasses import replace as _replace
        from swa_bench.quest_attention import budget_code
        w, b = genes[:n_layers], genes[n_layers:]
        code, bmap = budget_code(w, [2 ** bk for bk in b], full_layers)
        return _replace(settings, quest_budget_code=code, quest_budget_map=bmap)

    def ledger_key(genes: list[int]) -> str:
        return ledger_mod.key_for(
            task=task, split=split, num_examples=len(examples),
            offset=args.offset, exponents=nsga2.windows_of(genes),
            settings=settings_for(genes),
        )

    # One engine at a time per lane, and only once its GPU is actually free.
    lane_locks = {tuple(lane): threading.Lock() for lane in lanes}
    need_mib = int(args.gpu_memory_utilization * 81920) + 2048

    def report_eval(individual: nsga2.Individual, note: str) -> None:
        """One line per measured configuration: windows, cost, throughput, accuracy."""
        windows = "-".join(nsga2.describe_window(k) for k in individual.genes)
        if nsga2.MIN_ACCURACY is None:
            verdict = ""
        elif nsga2.is_feasible(individual):
            verdict = "  PASS"
        else:
            verdict = f"  fail -{nsga2.violation(individual) * 100:.0f}pp"
        print(f"    {'-'.join(map(str, individual.genes)):<26} {windows:<40} "
              f"cost {individual.cost:>7,.0f}s/1M  "
              f"{individual.tokens_per_s:>7.1f} tok/s  "
              f"acc {individual.accuracy:>6.1%}{verdict:<12} ({note})", flush=True)

    def evaluate_one(individual: nsga2.Individual, lane: list[int]) -> None:
        started = time.time()

        # Free hit? Then no engine, no GPU, no wait.
        if not args.no_ledger:
            hit = book.get(ledger_key(individual.genes))
            if hit is not None:
                individual.accuracy = hit.score
                individual.metrics = dict(hit.metrics)
                cache[individual.key] = (hit.score, individual.metrics)
                trace["evaluations"].append({
                    "genes": individual.genes, "cost": individual.cost,
                    "accuracy": hit.score, "origin": individual.origin,
                    "metrics": individual.metrics, "elapsed_s": 0.0,
                    "from_ledger": True,
                })
                flush()
                report_eval(individual, "ledger")
                return

        with lane_locks[tuple(lane)]:
            wait_for_gpu(lane, need_mib)
            run = evaluate(
                task=task, examples=examples, prompts=prompts,
                exponents=nsga2.windows_of(individual.genes), full_layers=full_layers,
                layer_types=layer_types, gpu_ids=lane, settings=settings_for(individual.genes),
                results_dir=args.results_dir, split=split, offset=args.offset,
                force=args.force,
            )
        score = run.metrics.get("mean_score") or run.metrics["accuracy"]
        individual.metrics = {
            k: run.metrics[k] for k in
            ("accuracy", "mean_score", "num_truncated", "num_unparsed_answers",
             "mean_generated_tokens", "wall_time_s") if k in run.metrics
        }
        if extra:
            task_scores = {task_name: score}
            for name2, t2, sp2, ex2, pr2, st2 in extra:
                s2 = settings_for(individual.genes)
                s2 = _dc_replace(s2, max_new_tokens=st2.max_new_tokens,
                                 max_model_len=st2.max_model_len)
                with lane_locks[tuple(lane)]:
                    wait_for_gpu(lane, need_mib)
                    r2 = evaluate(task=t2, examples=ex2, prompts=pr2,
                                  exponents=nsga2.windows_of(individual.genes),
                                  full_layers=full_layers, layer_types=layer_types,
                                  gpu_ids=lane, settings=s2, results_dir=args.results_dir,
                                  split=sp2, offset=args.offset, force=args.force)
                task_scores[name2] = r2.metrics.get("mean_score") or r2.metrics["accuracy"]
            individual.metrics["task_scores"] = task_scores
            score = sum(task_scores.values()) / len(task_scores)
        individual.accuracy = score
        cache[individual.key] = (score, individual.metrics)
        trace["evaluations"].append({
            "genes": individual.genes, "cost": individual.cost,
            "accuracy": score, "origin": individual.origin,
            "metrics": individual.metrics, "elapsed_s": round(time.time() - started, 1),
            **({"feasible": nsga2.is_feasible(individual)} if nsga2.TASK_FLOORS else {}),
        })
        flush()
        if not args.no_ledger:
            with ledger_lock:
                book.put(ledger_key(individual.genes), ledger_mod.Entry(
                    genes=list(individual.genes),
                    accuracy=run.metrics["accuracy"],
                    score=score,
                    metrics=dict(individual.metrics),
                    task=task_name,
                    num_sinks=args.num_sinks,
                    prefix_from_prompt=args.prefix_from_prompt,
                    source=str(args.results_dir),
                ))
                book.save()
        report_eval(individual, f"{time.time() - started:.0f}s on GPU {lane}")

    def evaluate_population(pop: list[nsga2.Individual]) -> None:
        """Evaluate everything unevaluated, one candidate per lane, in parallel."""
        todo = []
        for ind in pop:
            if ind.accuracy is not None:
                continue
            if ind.key in cache:
                ind.accuracy, ind.metrics = cache[ind.key]
                continue
            todo.append(ind)
        # Deduplicate within the batch: identical genotypes need one run.
        unique: dict[tuple, nsga2.Individual] = {}
        for ind in todo:
            unique.setdefault(ind.key, ind)
        batch = list(unique.values())
        if batch:
            with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
                list(pool.map(
                    lambda pair: evaluate_one(pair[1], lanes[pair[0] % len(lanes)]),
                    enumerate(batch),
                ))
        for ind in todo:
            if ind.accuracy is None and ind.key in cache:
                ind.accuracy, ind.metrics = cache[ind.key]

    def report(pop: list[nsga2.Individual], label: str) -> None:
        front = nsga2.pareto_front(pop)
        if nsga2.MIN_ACCURACY is not None:
            n_ok = sum(1 for i in pop if nsga2.is_feasible(i))
            print(f"\n  {n_ok} of {len(pop)} in the population clear the "
                  f"{nsga2.MIN_ACCURACY:.1%} floor; the front below is "
                  f"feasible points only")
            if not front:
                best = max((i for i in pop if i.accuracy is not None),
                           key=lambda i: i.accuracy, default=None)
                if best is not None:
                    print(f"  NO feasible configuration yet. Closest: "
                          f"{'-'.join(map(str, best.genes))} at "
                          f"{best.accuracy:.1%}, "
                          f"{nsga2.violation(best) * 100:.0f}pp short.")
        stock = nsga2.cost(nsga2.stock_genes(n_layers))
        print(f"\n  Pareto front after {label} ({len(front)} points):")
        print(f"    {'configuration':<26} {'windows':<40} {'cost':>9} "
              f"{'vs stock':>9} {'est tok/s':>10} {'speedup':>8} {'accuracy':>9}")
        for ind in front:
            windows = "-".join(nsga2.describe_window(k) for k in ind.genes)
            print(f"    {'-'.join(map(str, ind.genes)):<26} {windows:<40} "
                  f"{ind.cost:>9,.1f} "
                  f"{ind.cost / stock:>8.1%} {ind.tokens_per_s:>10.1f} "
                  f"{stock / ind.cost:>7.2f}x {ind.accuracy:>9.1%}")
        trace["generations_log"].append({
            "label": label,
            "front": [{"genes": i.genes, "cost": i.cost, "accuracy": i.accuracy,
                       "est_tokens_per_s": i.tokens_per_s} for i in front],
            "population": [{"genes": i.genes, "cost": i.cost,
                            "accuracy": i.accuracy} for i in pop],
        })
        flush()

    # ------------------------------------------------- explicit configurations
    if args.evaluate:
        wanted = [
            nsga2.Individual(parse_vector(spec), origin="explicit")
            for spec in args.evaluate
        ]
        want_len = len(nsga2.stock_genes(n_layers))
        for ind in wanted:
            if len(ind.genes) != want_len:
                raise SystemExit(
                    f"{'-'.join(map(str, ind.genes))} has {len(ind.genes)} entries, "
                    f"expected {want_len}"
                )
            enc.validate_vector(nsga2.windows_of(ind.genes), n_layers)
        print(f"\n{'=' * 72}\nevaluating {len(wanted)} explicit configuration(s)"
              f"\n{'=' * 72}")
        evaluate_population(wanted)
        stock = nsga2.cost(nsga2.stock_genes(n_layers))
        print(f"\n{'configuration':<26} {'windows':<40} {'cost':>9} "
              f"{'est tok/s':>10} {'speedup':>8} {'accuracy':>9}")
        print("-" * 108)
        for ind in wanted:
            windows = "-".join(nsga2.describe_window(k) for k in ind.genes)
            print(f"{'-'.join(map(str, ind.genes)):<26} {windows:<40} "
                  f"{ind.cost:>9,.1f} {ind.tokens_per_s:>10.1f} "
                  f"{stock / ind.cost:>7.2f}x {ind.accuracy:>9.1%}")
        trace["explicit"] = [
            {"genes": i.genes, "cost": i.cost, "accuracy": i.accuracy,
             "est_tokens_per_s": i.tokens_per_s, "metrics": i.metrics}
            for i in wanted
        ]
        flush()
        return

    # ------------------------------------------------------------- generation 0
    print(f"\n{'=' * 72}\ngeneration 0: seeding\n{'=' * 72}")
    extra_seeds = [parse_vector(v) for v in args.seed_vector]
    if extra_seeds:
        for genes in extra_seeds:
            print(f"[search] seeding generation 0 with "
                  f"{'-'.join(map(str, genes))}")
    population = nsga2.seed_population(
        args.population, n_layers, rng, extra=extra_seeds
    )
    evaluate_population(population)

    # The floor is measured, not assumed. The all-full individual is always
    # seeded first, so its accuracy IS the baseline for this task and slice;
    # deriving the threshold from it is what makes the 3 points mean "3 points
    # worse than the stock model" rather than 3 points below some guess.
    if args.min_accuracy is not None:
        floor = args.min_accuracy
        origin = "given explicitly"
    else:
        baseline = next(
            (i.accuracy for i in population
             if all(k == enc.KMAX for k in nsga2.windows_of(i.genes)) and i.accuracy is not None),
            None,
        )
        if baseline is None:
            raise SystemExit(
                "the all-full baseline was not evaluated, so no accuracy floor "
                "can be derived; pass --min-accuracy to set one explicitly"
            )
        floor = baseline - args.accuracy_tolerance
        origin = (f"baseline {baseline:.1%} - {args.accuracy_tolerance:.1%}")
    if extra:
        stock_ind = next(i for i in population
                         if all(k == enc.KMAX for k in nsga2.windows_of(i.genes)))
        floors = {t: v - args.accuracy_tolerance
                  for t, v in stock_ind.metrics["task_scores"].items()}
        nsga2.set_task_floors(floors)
        trace["task_floors"] = floors
        print(f"[constraint] per-task floors: "
              + ", ".join(f"{t} {f:.1%}" for t, f in floors.items()))
        # evaluations flushed before the floors existed get their flag now
        for e in trace["evaluations"]:
            ts = e.get("metrics", {}).get("task_scores", {})
            e["feasible"] = all(ts.get(t, 0.0) >= f for t, f in floors.items())
    nsga2.set_accuracy_floor(floor)
    n_ok = sum(1 for i in population if nsga2.is_feasible(i))
    print(f"\n[constraint] accuracy floor = {floor:.1%} ({origin})")
    print(f"[constraint] {n_ok} of {len(population)} seeded configurations "
          f"clear it")
    trace["accuracy_floor"] = floor
    trace["accuracy_tolerance"] = args.accuracy_tolerance

    population = nsga2.select_survivors(population, args.population)
    report(population, "generation 0")

    # ------------------------------------------------------------- the main loop
    for generation in range(1, args.generations + 1):
        print(f"\n{'=' * 72}\ngeneration {generation}\n{'=' * 72}")
        children = nsga2.next_generation(population, args.population, rng, generation)
        evaluate_population(children)
        population = nsga2.select_survivors(population + children, args.population)
        report(population, f"generation {generation}")

    trace["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    flush()
    print(f"\n[done] {len(trace['evaluations'])} model evaluations, "
          f"trace in {trace_path}")


if __name__ == "__main__":
    main()
