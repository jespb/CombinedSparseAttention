#!/usr/bin/env python
"""Phase A: which full-attention layers are croppable, and to what window.

Each layer is cropped ALONE -- every other layer stays at full attention -- and
a bisection over the search alphabet finds the narrowest window that is
non-inferior to the stock model: the lower bound of the paired 95% interval on
the accuracy delta must stay above -margin. Both arms score the same examples
under greedy decoding (`results.paired_delta`). A layer whose every window fails
is critical.

The result is a marginal, not a configuration: per-layer costs do not compose
(on the 4B every layer passes at 256 alone and six together score 0%). Phase A
ranks layers and seeds Phase B's search; it builds nothing.

Layers are independent, so they run one per lane in parallel. Every evaluation
is cached by `evaluate`, so an interrupted run resumes where it stopped.

    python phase_a.py --model Qwen/Qwen3.5-27B --snapkv-budget 1024 \\
        --results-dir results_27b_phase_a --gpus 4 5 6
"""

from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from pathlib import Path

from swa_bench import benchmarks, results
from swa_bench import encoding as enc
from swa_bench.engine import GenerationSettings
from swa_bench.evaluate import evaluate
from search_nsga2 import wait_for_gpu

KMAX = enc.KMAX


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--task", default="sniah/3/65536")
    p.add_argument("--limit", type=int, default=300)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--margin", type=float, default=0.015,
                   help="non-inferiority margin on the paired CI lower bound")
    p.add_argument("--alphabet", type=int, nargs="+", default=[8, 9, 10, 11, 12, 13],
                   help="cropped exponents to bisect over; full attention is implied")
    p.add_argument("--throughput-fit", type=Path, default=None,
                   help="take the alphabet from this model's throughput fit instead")
    p.add_argument("--layers", type=int, nargs="+", default=None,
                   help="positions (0-based) among the full-attention layers; default all")
    p.add_argument("--num-sinks", type=int, default=256)
    p.add_argument("--snapkv-budget", type=int, default=0)
    # Quest (query-aware page top-k). Mutually exclusive with SnapKV, which is
    # superseded: SnapKV measured 0.911x on the 27B -- a slowdown -- from
    # per-step host syncs (DEFERRED_FIXES.md item 3).
    p.add_argument("--quest-budget", type=int, default=0,
                   help="tokens of selected pages, pinned included; 0 = off")
    p.add_argument("--quest-page", type=int, default=32)
    p.add_argument("--quest-fused", action="store_true")
    p.add_argument("--quest-refresh", type=int, default=0,
                   help="re-select every N decode steps; 1 = every step (lossless on the 27B)")
    p.add_argument("--attention-backend", default="",
                   help="vLLM attention backend, e.g. FLASH_ATTN (see run_final_eval)")
    p.add_argument("--tensor-parallel", type=int, default=1,
                   help="GPUs per replica, for models that do not fit one device")
    p.add_argument("--metric", choices=["auto", "binary", "graded"], default="auto",
                   help="`binary` pairs correct/incorrect (S-NIAH, BABILong); `graded` "
                        "pairs partial-credit scores (LongBench F1/ROUGE). `auto` picks "
                        "graded for longbench/* and binary otherwise. Using the binary "
                        "metric on a graded task throws away the partial credit the "
                        "benchmark is made of, so this is not cosmetic.")
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--thinking", action="store_true", help="default off, as in earlier Phase A runs")
    p.add_argument("--max-num-seqs", type=int, default=16)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--gpus", type=int, nargs="+", default=None,
                   help="one lane per GPU; omit under Slurm to use the whole allocation")
    p.add_argument("--late-gpus", type=int, nargs="*", default=[],
                   help="lanes that join once --after-pid has exited (GPUs busy elsewhere)")
    p.add_argument("--after-pid", type=int, default=None)
    p.add_argument("--results-dir", type=Path, required=True)
    args = p.parse_args()
    if args.late_gpus and args.after_pid is None:
        p.error("--late-gpus needs --after-pid")
    if args.quest_budget and args.snapkv_budget:
        p.error("--quest-budget and --snapkv-budget are exclusive")
    if args.metric == "auto":
        args.metric = "graded" if args.task.startswith("longbench/") else "binary"
    if args.gpus is None:
        # Under Slurm the allocation IS the lane set, and nvidia-smi polling for
        # "idle" devices is meaningless because nothing else can land on them.
        from swa_bench import gpus as _gpus
        args.gpus = [g.index for g in _gpus.query_gpus()]
        print(f"[phase-a] no --gpus given, using the whole allocation: {args.gpus}")
    if len(args.gpus) % args.tensor_parallel:
        p.error(f"--gpus ({len(args.gpus)}) must be a multiple of "
                f"--tensor-parallel ({args.tensor_parallel})")
    return args


def main() -> None:
    args = parse_args()
    alphabet = sorted(args.alphabet)
    if args.throughput_fit:
        alphabet = [k for k in json.loads(args.throughput_fit.read_text())["alphabet"] if k < KMAX]
    ladder = alphabet + [KMAX]           # ladder[-1] is stock: known good, never run

    task = benchmarks.get_benchmark_task(args.task)
    split = task.default_split
    layer_types = enc.load_layer_types(args.model)
    full_layers = enc.full_attention_layers(layer_types)
    n = len(full_layers)
    positions = args.layers if args.layers is not None else list(range(n))

    examples = task.load(split, args.limit, args.offset)
    thinking = args.thinking
    prompts = benchmarks.render_prompts(task, examples, args.model, thinking)
    from run_final_eval import prompt_token_lengths
    max_model_len = max(prompt_token_lengths(args.model, prompts)) + args.max_new_tokens + 256

    settings = GenerationSettings(
        model=args.model, max_model_len=max_model_len,
        max_new_tokens=args.max_new_tokens, temperature=0.0, seed=0,
        enable_thinking=thinking, num_sinks=args.num_sinks, prefix_from_prompt=False,
        snapkv_budget=args.snapkv_budget,
        quest_budget=args.quest_budget, quest_page=args.quest_page,
        quest_fused=args.quest_fused, quest_refresh=args.quest_refresh,
        tensor_parallel_size=args.tensor_parallel,
        backend=args.attention_backend,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs, enforce_eager=False,  # SnapKV captures, as in search_nsga2
    )
    args.results_dir.mkdir(parents=True, exist_ok=True)
    # Was hard-coded to the A100's 80 GB. Read the real device instead, or the
    # wait-for-free check is nonsense on a 189 GB GB200.
    from swa_bench import gpus as _gpus
    _total = min((g.memory_total_mib for g in _gpus.query_gpus()), default=80_000)
    need_mib = int(args.gpu_memory_utilization * _total) - 2_000

    def run(genes: list[int], lane: list[int], sink_settings=settings):
        wait_for_gpu(lane, need_mib, timeout=900)
        return evaluate(task=task, examples=examples, prompts=prompts, exponents=genes,
                        full_layers=full_layers, layer_types=layer_types, gpu_ids=lane,
                        settings=sink_settings, results_dir=args.results_dir,
                        split=split, offset=args.offset)

    # Stock arm: no window, so no sinks, no SnapKV and no Quest. Zeroing Quest
    # too is not cosmetic -- `quest_budget` is part of the run filename, so a
    # stock arm that kept it would collide in the cache with a cropped arm.
    from dataclasses import replace
    stock_settings = replace(settings, num_sinks=0, snapkv_budget=0, quest_budget=0)
    sparsity = (f"Quest {args.quest_budget} (page {args.quest_page}, "
                f"refresh {args.quest_refresh}{', fused' if args.quest_fused else ''})"
                if args.quest_budget else f"SnapKV {args.snapkv_budget}")
    # A graded task (LongBench F1/ROUGE) must be paired on its partial-credit
    # scores, not on a correct/incorrect flag it does not really have.
    graded = args.metric == "graded"
    SCORE_KEY = "mean_score" if graded else "accuracy"
    paired = results.paired_score_delta if graded else results.paired_delta

    print(f"[phase-a] {args.model}: {n} full-attention layers {full_layers}")
    print(f"[phase-a] {args.task} n={len(examples)}, {sparsity}, metric {args.metric}, "
          f"sinks {args.num_sinks}, margin -{args.margin:.1%}, ladder {[2**k for k in alphabet]} + full")
    baseline = run([KMAX] * n, args.gpus[:args.tensor_parallel], stock_settings)
    print(f"[phase-a] stock {SCORE_KEY} {baseline.metrics[SCORE_KEY]:.1%}")
    if graded and baseline.metrics[SCORE_KEY] <= 0.0:
        raise SystemExit(
            f"stock scores 0.0 on {args.task}: the metric is broken or the task "
            f"is not loading. A 0% baseline is a bug until proven otherwise -- "
            f"S-NIAH-3 once scored 0.0 for the stock model because a 32-token "
            f"budget truncated the UUID."
        )

    out_path = args.results_dir / "phase_a.json"
    report = {"model": args.model, "task": args.task, "n": len(examples),
              "snapkv_budget": args.snapkv_budget, "num_sinks": args.num_sinks,
              "quest_budget": args.quest_budget, "quest_page": args.quest_page,
              "quest_fused": args.quest_fused, "quest_refresh": args.quest_refresh,
              "tensor_parallel": args.tensor_parallel, "metric": args.metric,
              "margin": args.margin, "ladder": ladder,
              "stock_accuracy": baseline.metrics["accuracy"],
              "stock_mean_score": baseline.metrics["mean_score"],
              "stock_score": baseline.metrics[SCORE_KEY], "layers": {}}
    lock = threading.Lock()

    def bisect(pos: int, lane: list[int]) -> None:
        # Narrowest window first: when it passes -- the common case on a
        # saturated task -- it is the answer under the monotonicity the
        # bisection already assumes, and one evaluation replaces three.
        lo, hi, probes = 0, len(ladder) - 1, []
        first = True
        while lo < hi:
            mid = lo if first else (lo + hi) // 2
            first = False
            genes = [KMAX] * n
            genes[pos] = ladder[mid]
            cand = run(genes, lane)
            d = paired(baseline, cand)
            ok = d["ci95"][0] >= -args.margin
            probes.append({"k": ladder[mid], SCORE_KEY: cand.metrics[SCORE_KEY],
                           "delta": d["delta"], "ci95": d["ci95"],
                           "changed": d.get("discordant", d.get("changed")),
                           "accepted": ok})
            print(f"[phase-a] L{full_layers[pos]:<3} W={2**ladder[mid]:<5} "
                  f"{SCORE_KEY} {cand.metrics[SCORE_KEY]:.1%} delta {d['delta']:+.1%} "
                  f"CI [{d['ci95'][0]:+.1%}, {d['ci95'][1]:+.1%}] "
                  f"changed {d.get('discordant', d.get('changed'))} "
                  f"-> {'accept' if ok else 'reject'}", flush=True)
            if ok:
                hi = mid
            else:
                lo = mid + 1
        k = ladder[hi]
        with lock:
            report["layers"][str(full_layers[pos])] = {
                "position": pos, "min_k": k, "window": None if k == KMAX else 2**k,
                "critical": k == KMAX, "probes": probes}
            out_path.write_text(json.dumps(report, indent=2))

    todo: queue.Queue[int] = queue.Queue()
    for pos in positions:
        todo.put(pos)

    def worker(lane: list[int], late: bool = False) -> None:
        if late:
            # Wait for the owning process, not for free memory: a GPU is briefly
            # free between two of its runs, and taking it then would collide.
            while Path(f"/proc/{args.after_pid}").exists():
                time.sleep(60)
            if todo.empty():
                return
            print(f"[phase-a] GPUs {lane} join", flush=True)
        while True:
            try:
                pos = todo.get_nowait()
            except queue.Empty:
                return
            bisect(pos, lane)

    # A lane is `tensor_parallel` GPUs. At TP=1 that is the historical one lane
    # per GPU; at TP=4 on a 4-GPU node it is a single lane and the layers are
    # bisected sequentially, which is the only option when one model fills the
    # node. Parallelism then comes from running several Slurm jobs, not threads.
    tp = args.tensor_parallel
    lanes = [args.gpus[i:i + tp] for i in range(0, len(args.gpus) - len(args.gpus) % tp, tp)]
    late_lanes = [args.late_gpus[i:i + tp]
                  for i in range(0, len(args.late_gpus) - len(args.late_gpus) % tp, tp)]
    print(f"[phase-a] {len(lanes)} lane(s) of {tp} GPU(s): {lanes}")

    started = time.time()
    threads = ([threading.Thread(target=worker, args=(lane,)) for lane in lanes]
               + [threading.Thread(target=worker, args=(lane, True)) for lane in late_lanes])
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    print(f"\n[phase-a] done in {(time.time() - started) / 3600:.1f} h")
    for layer, r in sorted(report["layers"].items(), key=lambda x: int(x[0])):
        print(f"  L{layer:<3} {'CRITICAL (full)' if r['critical'] else r['window']}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
