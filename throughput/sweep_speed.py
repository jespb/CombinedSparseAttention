#!/usr/bin/env python
"""Throughput sweep: time to reach 4k, 8k, 16k, ... generated tokens, per batch size.

For each batch size B, one generation run: B synthetic 128-token prompts, greedy,
`ignore_eos`, every request emitting exactly L_max tokens. The engine is stepped by
hand and the wall-clock time t(L) is recorded when every request in the batch has
produced L tokens, for L = 4k, 8k, 16k, ... up to the cap (the model's context
length by default; the cap itself is always the last checkpoint). Then

    throughput(B, L) = B * L / t(L)          [generated tokens per second]

A curve stops at the largest checkpoint whose KV fits: B * (prompt + L) <= the KV
capacity vLLM reports after init. A preemption (vLLM evicts and recomputes a request
when the cache overflows) would corrupt the timing, so it is counted and the run
fails if one happens.

    python throughput/sweep_speed.py --batch-sizes 1 16 --cap 16384 \
        --window-vector 8 8 8 8 8 8 8 8 --num-sinks 256 --quest-budget 1024 \
        --quest-budgets 512 512 512 512 512 512 512 512 --quest-page 32 --quest-fused \
        --quest-refresh 32 --out results/sweep/best_speed.json
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

from swa_bench import encoding as enc

PROMPT_TOKENS = 128


def checkpoints(cap: int, first: int = 4096) -> list[int]:
    out, n = [], first
    while n < cap:
        out.append(n)
        n *= 2
    return out + [cap]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--batch-sizes", type=int, nargs="+", required=True)
    p.add_argument("--cap", type=int, default=None,
                   help="largest generated length; default = the model's context length")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--window-vector", type=int, nargs="+", default=None,
                   help="exponent per full-attention layer (16 = untouched); omit for stock")
    p.add_argument("--num-sinks", type=int, default=0)
    p.add_argument("--quest-budget", type=int, default=0)
    p.add_argument("--quest-budgets", type=int, nargs="+", default=None)
    p.add_argument("--quest-page", type=int, default=16)
    p.add_argument("--quest-fused", action="store_true")
    p.add_argument("--quest-refresh", type=int, default=0)
    p.add_argument("--label", default=None, help="name of the configuration in the output")
    p.add_argument("--kv-margin", type=float, default=0.9,
                   help="use only this fraction of the reported KV capacity: on hybrid models the "
                        "pool also holds recurrent state and rounds to blocks, so filling it "
                        "exactly still preempts")
    p.add_argument("--append", action="store_true",
                   help="merge into an existing --out, replacing only the batch sizes run now")
    p.add_argument("--backend", default="",
                   help="vLLM attention backend, e.g. TRITON_ATTN. REQUIRED on GB200: "
                        "head_dim 256 breaks FLASH_ATTN's SM100 kernel, and FLASHINFER "
                        "reorders the KV metadata so Quest reads the wrong pages and "
                        "returns plausible-but-wrong numbers with no error.")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    if args.tp == 1:  # an explicit CUDA_VISIBLE_DEVICES (e.g. a TP pair) wins over --gpu
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

    from transformers import AutoConfig
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.core.sched.scheduler import Scheduler

    # capture the KV capacity vLLM computes, and count preemptions
    capacity = {}
    _get_cap = kv_cache_utils.get_kv_cache_capacity

    def _capture(*a, **k):
        tokens, conc = _get_cap(*a, **k)
        capacity["tokens"] = tokens
        return tokens, conc
    kv_cache_utils.get_kv_cache_capacity = _capture

    preemptions = [0]
    _preempt = Scheduler._preempt_request

    def _count(self, *a, **k):
        preemptions[0] += 1
        return _preempt(self, *a, **k)
    Scheduler._preempt_request = _count

    hf = AutoConfig.from_pretrained(args.model)
    text_cfg = getattr(hf, "text_config", hf)
    model_max = text_cfg.max_position_embeddings
    cap = min(args.cap or model_max, model_max - PROMPT_TOKENS)

    windows, per_layer = {}, None
    if args.window_vector is not None:
        full_layers = enc.full_attention_layers(enc.load_layer_types(args.model))
        vector = enc.validate_vector(args.window_vector, len(full_layers))
        windows = enc.vector_windows(vector, full_layers)
        if args.quest_budget:
            from swa_bench.quest_attention import configure_quest
            per_layer = dict(zip(full_layers, args.quest_budgets)) if args.quest_budgets else None
            configure_quest(args.quest_budget, args.quest_page, fused=args.quest_fused,
                            refresh=args.quest_refresh, per_layer=per_layer)
        from swa_bench.vllm_patch import apply_sliding_window_patch
        apply_sliding_window_patch(windows, args.num_sinks, False)

    # TP workers are spawned once CUDA is up, so they cannot inherit the patch; the
    # swa_bench vLLM plugin (vllm_plugin/) reinstalls it from this in every worker.
    # The plugin imports swa_bench, so the repo root must be importable there too.
    # Spawned workers take the PARENT's sys.path (multiprocessing overrides the
    # child's own), so both the env var and this process's sys.path are set.
    root = _Path(__file__).resolve().parents[1]
    paths = [str(root / "vllm_plugin"), str(root)]
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, paths + [os.environ.get("PYTHONPATH")]))
    _sys.path[:0] = [p for p in paths if p not in _sys.path]
    os.environ["SWA_BENCH_PATCH"] = json.dumps({
        "windows": {str(k): int(v) for k, v in windows.items()},
        "num_sinks": args.num_sinks, "quest_budget": args.quest_budget,
        "quest_page": args.quest_page, "quest_fused": args.quest_fused,
        "quest_refresh": args.quest_refresh,
        "quest_budget_map": ({str(k): int(v) for k, v in per_layer.items()} if per_layer else {}),
    })

    # vLLM 0.24 dropped VLLM_ATTENTION_BACKEND in favour of this config field, so
    # exporting the old variable silently does nothing and you get the default.
    _extra = {"attention_config": {"backend": args.backend}} if args.backend else {}
    print(f"[sweep] attention backend: {args.backend or '(vLLM default)'}", flush=True)

    llm = LLM(model=args.model, tensor_parallel_size=args.tp,
              max_model_len=min(cap + PROMPT_TOKENS + 64, model_max),
              gpu_memory_utilization=args.gpu_memory_utilization,
              max_num_seqs=max(args.batch_sizes), language_model_only=True,
              disable_log_stats=True, enable_prefix_caching=False, **_extra)
    engine = llm.llm_engine
    # The patch must have landed on exactly the intended layers in every worker
    # (at TP>1 it is installed by the plugin, and a silent miss times stock).
    from swa_bench.engine import _rpc_cropped_layers
    for rank, got in enumerate(llm.collective_rpc(_rpc_cropped_layers)):
        got = {int(k): int(v) for k, v in got.items()}
        print(f"[sweep] worker {rank}: cropped layers {sorted(got.items())}", flush=True)
        if got != windows:
            raise SystemExit(f"worker {rank} cropped {sorted(got.items())}, expected {sorted(windows.items())}")
    kv_tokens = capacity.get("tokens")
    print(f"[sweep] {args.model} cap={cap} kv_capacity={kv_tokens} tokens", flush=True)

    old = []
    if args.append and args.out.exists():
        old = [r for r in json.loads(args.out.read_text())["rows"] if r["batch"] not in args.batch_sizes]

    def save(new_rows):
        rows_all = sorted(old + new_rows, key=lambda r: (r["batch"], r["tokens"]))
        result = {"model": args.model, "label": args.label, "prompt_tokens": PROMPT_TOKENS,
                  "cap": cap, "kv_capacity_tokens": kv_tokens, "window_vector": args.window_vector,
                  "num_sinks": args.num_sinks, "quest_budget": args.quest_budget,
                  "quest_budgets": args.quest_budgets, "quest_page": args.quest_page,
                  "quest_fused": args.quest_fused, "quest_refresh": args.quest_refresh,
                  "backend": args.backend, "tp": args.tp,
                  "rows": rows_all}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))
        with open(args.out.with_suffix(".csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["batch", "tokens", "seconds", "tokens_per_s"])
            w.writeheader()
            w.writerows(rows_all)

    rng = random.Random(0)
    rows, run_id = [], 0
    for B in sorted(args.batch_sizes):
        points = checkpoints(cap)
        if kv_tokens:
            points = [L for L in points if B * (PROMPT_TOKENS + L) <= args.kv_margin * kv_tokens]
        if not points:
            print(f"[sweep] B={B}: not even {checkpoints(cap)[0]} tokens fit, stopping", flush=True)
            break
        L_max = points[-1]
        prompts = [TokensPrompt(prompt_token_ids=[rng.randrange(1000, 100_000)
                                                 for _ in range(PROMPT_TOKENS)]) for _ in range(B)]

        def submit(n_tokens):
            nonlocal run_id
            params = SamplingParams(temperature=0.0, max_tokens=n_tokens, min_tokens=n_tokens,
                                    ignore_eos=True, output_kind=RequestOutputKind.DELTA)
            ids = []
            for pr in prompts:
                rid = f"r{run_id}"
                run_id += 1
                engine.add_request(rid, pr, params)
                ids.append(rid)
            return ids

        # warm-up at this batch shape (cudagraph replay, allocator)
        submit(64)
        while engine.has_unfinished_requests():
            engine.step()

        before = preemptions[0]
        counts = dict.fromkeys(submit(L_max), 0)
        t0 = time.perf_counter()
        times, k = {}, 0
        while engine.has_unfinished_requests():
            for out in engine.step():
                counts[out.request_id] += len(out.outputs[0].token_ids)
            if preemptions[0] != before:
                # a recomputed request invalidates every later checkpoint; keep the earlier ones
                print(f"[sweep] B={B}: preempted after {k} checkpoints -- stopping this batch size",
                      flush=True)
                engine.abort_request(list(counts))
                break
            done = min(counts.values())
            while k < len(points) and done >= points[k]:
                times[points[k]] = time.perf_counter() - t0
                print(f"[sweep] B={B:>4} L={points[k]:>8} t={times[points[k]]:9.2f}s  "
                      f"{B * points[k] / times[points[k]]:10.1f} tok/s", flush=True)
                k += 1
        for L in points[:k]:
            rows.append({"batch": B, "tokens": L, "seconds": times[L], "tokens_per_s": B * L / times[L]})
        save(rows)
        if preemptions[0] != before:
            break  # larger batches will not fit either

    save(rows)
    print(f"[sweep] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
