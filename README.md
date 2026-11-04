# Combined Sparse Attention

Find a per-layer sparse-attention configuration for a hybrid-attention model
that keeps its accuracy and decodes faster at long context.

Every full-attention layer gets its own **window** `W` (how many recent tokens it
attends to) and **Quest budget** `B` (how many additional tokens page-level
top-k selection retrieves). Layers may also be left at full attention. The
output is one `(W, B)` pair per full-attention layer.

You point the tools at a model and a set of benchmark tasks. You get back a
configuration — either searched for you with NSGA-II (**Route A**), or one you
specify by hand and want measured (**Route B**).

Quest changes decode only; prefill stays exact. Layers that are not
full-attention (the recurrent or linear path of a hybrid model) have no KV cache
to crop and are left alone.

---

## Install

```bash
pip install -r requirements.txt     # needs vLLM 0.24+ and a CUDA GPU
pip install -e .                    # makes `swa_bench` importable anywhere
```

The four LongBench scoring dependencies (`rouge`, `jieba`, `fuzzywuzzy`,
`python-Levenshtein`) are not optional if you intend to compare against
published LongBench numbers. Without them the scoring silently falls back and
produces numbers that do not match.

Run the pipeline scripts from the repository root; they put the root on
`sys.path` themselves, so no `PYTHONPATH` is needed.

> **Any script of yours that builds a vLLM `LLM` must put that work behind
> `if __name__ == "__main__":`.** vLLM spawns its engine core as a new process,
> which re-imports your module. Without the guard the attention patch is applied
> twice and startup fails. `examples/generate_with_quest.py` shows the shape.

## Point it at a model and data

The model is any local path or Hugging Face id that vLLM can load:

```bash
--model /path/to/your/model          # or: --model org/model-id
```

Benchmark data is pulled through `datasets`, so it lands wherever Hugging Face
is configured to put it. On a cluster you usually want that somewhere other than
`$HOME`:

```bash
export HF_HOME=/your/scratch/hf
export HF_DATASETS_CACHE=$HF_HOME/datasets
export HF_HUB_OFFLINE=1              # if the compute nodes have no network
```

Tasks are named individually or by suite alias (`swa_bench.benchmarks.SUITE_ALIASES`):
`longbench`, `babilong-suite`, `niah-depth`, `gsm8k`, or specific ones like
`babilong/qa1/64k`, `longbench/qasper`, `sniah/3/65536`.

`run_final_eval.py` takes a list via `--tasks`. `search_nsga2.py` takes one
`--task` plus any number of `--extra-task`, and a candidate is feasible only if
it clears the accuracy floor on *every* one of them.

---

## Route A — search for a configuration

### A1. Fit the cost model first (this is mandatory)

The search ranks thousands of candidates, so it cannot time them; it scores them
with a cost model. It **refuses to start on a model it has no fit for** rather
than silently ranking with another model's coefficients, so this step is a real
up-front cost — roughly an hour on a small model, not a footnote.

The fit requires one fixed generation profile: **128 prompt tokens generating to
65,536 total**. `fit_model.py` rejects measurements taken at any other length,
because the mean number of keys a window actually reads depends on the
generation length.

```bash
python throughput/benchmark_speed.py --model $MODEL \
    --context-lengths 65536 --output-tokens 65408 --batch 8 --repeats 1 \
    --windows 256 1024 4096 16384 --backend TRITON_ATTN --tensor-parallel 1 \
    --out results/throughput/tp.json

python throughput/fit_model.py --model $MODEL \
    --fit results/throughput/tp.json --out results/fits/model.json
```

The fit needs the stock baseline plus at least two distinct cropped windows to
be identifiable. It prints the coefficients, the break-even window, and the
resulting search alphabet.

### A2. Search

```bash
python search_nsga2.py \
    --model $MODEL \
    --task babilong/qa1/64k --extra-task longbench/qasper \
    --limit 100 \
    --population 20 --generations 10 \
    --throughput-fit results/fits/model.json \
    --attention-backend TRITON_ATTN \
    --trace results/trace.json
```

The search measures the unmodified model first and sets an accuracy floor below
it (`--margin`, default 3 points). Candidates below the floor are kept as
stepping stones but can never outrank a feasible one — Deb's constrained
domination. Each generation prints how many of the population clear the floor.

By default the population is evaluated concurrently, one candidate per GPU. On a
single-GPU machine pass `--gpus 0`, or it will fail with
`Need N free GPUs but only found 1`.

To search Quest budgets as well as windows, add `--quest-budget`, a Quest cost
table from `throughput/quest_cost_bench.py` via `--quest-fit`, and
`--quest-evolve-budget`. Without that last flag the budget is pinned and the
search can only narrow windows, which makes the cheapest configuration a
foregone conclusion.

### A3. Pick from the front

```bash
python pick_best.py --trace results/trace.json \
    --throughput-fit results/fits/model.json --json
```

It reports three points from the Pareto front of configurations that cleared the
floor — `accuracy_best`, `balanced`, `speed_best` — which are often not all
distinct.

**If it exits 1 saying `only the unmodified model is on the feasible front;
nothing to pick`, that is a real answer, not a crash.** It means no candidate
both cleared the floor and beat the baseline on cost. Give it a larger
population, more generations, or a wider accuracy margin.

---

## Route B — measure a configuration you already have

One exponent per full-attention layer: `2**k` tokens, `16` meaning leave that
layer at full attention.

```bash
python run_final_eval.py \
    --model $MODEL \
    --vector 8 8 8 16 8 8 10 8 \
    --quest-budget 1024 --quest-page 32 --quest-fused --quest-refresh 32 \
    --tasks longbench --limit 100
```

Run `--baseline-only` first to lay down the stock reference. Every candidate is
then reported as a paired difference against it, with a 95% confidence interval,
on the same examples under greedy decoding.

To deploy a configuration rather than score it, see
`examples/generate_with_quest.py` below.

---

## Throughput

`throughput/sweep_speed.py` measures end-to-end decode across context lengths and
batch sizes. This, not the cost model, is what you quote as a speedup — the cost
model exists to rank candidates cheaply, and its coefficients are fitted at one
profile.

```bash
python throughput/sweep_speed.py --model $MODEL \
    --context-lengths 32768 65536 131072 262144 --batches 1 4 16 \
    --out results/sweep/best_speed.json
python throughput/plot_throughput_sweep.py results/sweep/*.json
```

---

# Verifying your install

Four checks, smallest first. Together they exercise every path in the
repository. The commands below are the ones actually used to verify this code;
each is sized to finish quickly rather than to produce a publishable number.

Throughout, `$MODEL` is your model path. These were run against a 9B hybrid
model with 8 full-attention layers and `head_dim` 256, on one GPU.

## 1. The test suite — no GPU, no weights

```bash
python -m pytest tests/ -q
```

Expect **58 passed in a minute or two**. This needs the tokenizer and the
benchmark datasets (so, a network or a warm HF cache) but never the model
weights. Module-by-module detail is in [the test suite](#the-test-suite) below.

## 2. Measure decode throughput

The cheapest real GPU check — a short context and a small batch, so it finishes
in minutes instead of an hour:

```bash
python throughput/benchmark_speed.py --model $MODEL \
    --context-lengths 4096 --output-tokens 512 --batch 4 --repeats 1 \
    --windows 256 1024 4096 --backend TRITON_ATTN --tensor-parallel 1 \
    --out results/throughput/smoke.json
```

Expect a JSON file with one row per window plus the stock baseline, each
carrying `decode_tokens_per_s`. On the reference 9B this reported ~940 tok/s.

**A fit from this file will be rejected** by `fit_model.py` — deliberately. It
is not the 65,536-token profile. To produce a usable fit, run A1 above.

## 3. Deploy a configuration and generate text

Checks that the patch, Quest, and vLLM actually compose into a model that still
speaks:

```bash
python examples/generate_with_quest.py --model $MODEL \
    --window 256 --quest-budget 1024
```

Expect `cropped 8 of 8 full-attention layers to [256], Quest budget 1024` (your
layer count will differ), then two answers: step-by-step reasoning about the
train journey, cut off by the 64-token limit, and `Tokyo` for the capital.
Incoherent output here means the attention backend is wrong — see
[Things that will bite you](#things-that-will-bite-you) — not that the search
is broken.

## 4. Run a two-generation search

The whole of Route A, shrunk: 4 candidates, 2 generations, 10 samples per
evaluation.

```bash
# A1 — a real fit, at the required profile (this is the slow part, ~1h)
python throughput/benchmark_speed.py --model $MODEL \
    --context-lengths 65536 --output-tokens 65408 --batch 8 --repeats 1 \
    --windows 256 1024 4096 16384 --backend TRITON_ATTN --tensor-parallel 1 \
    --out results/throughput/tp.json
python throughput/fit_model.py --model $MODEL \
    --fit results/throughput/tp.json --out results/fits/model.json

# A2 — the search itself
python search_nsga2.py --model $MODEL --task gsm8k --limit 10 \
    --population 4 --generations 2 \
    --throughput-fit results/fits/model.json \
    --attention-backend TRITON_ATTN --tensor-parallel 1 --gpus 0 \
    --trace results/trace.json

# A3 — pick
python pick_best.py --trace results/trace.json \
    --throughput-fit results/fits/model.json
```

Expect the search to print the baseline's accuracy, the derived floor, and a
feasible count per generation, then write a trace listing every evaluation with
its genes, accuracy and cost.

**Expect `pick_best.py` to exit 1** with `only the unmodified model is on the
feasible front; nothing to pick`. With a population of 4 over 2 generations
that is the correct outcome, and the point of the check is that the refusal is
reached cleanly rather than that a configuration is returned.

---

# The test suite

`pytest tests/` collects 58 tests from these modules. Ten need nothing but a
CPU; the five that reach for a GPU are marked.

| module | what it protects |
|---|---|
| `test_encoding_and_scoring.py` | window encoding, run filenames, the BABILong metric. The bug it was written for was two arms producing *identical* numbers where they should differ, which survived a night of experiments unnoticed |
| `test_nsga2.py` | the search itself: domination, crowding distance, the constrained front, mutation inside the alphabet |
| `test_benchmarks.py` | prompt construction and scoring for LongBench, NIAH and the approach-3 prefix |
| `test_new_benchmarks.py` | the validation suite — multiple-choice tasks and RULER's S-NIAH trio |
| `test_quest_attention.py` | Quest's page min/max bounds and top-k selection, against a dense reference |
| `test_snapkv.py` | the SnapKV vote computation |
| `test_ledger.py` | that the result cache never serves one configuration's score for another's request |
| `test_prompt_prefix.py` | the key sets of prompt-sized-prefix attention, checked exhaustively over a grid |
| `test_kv_layout.py` | `split_kv_cache` returning the same keys and values from either cache layout |
| `test_final_eval_dryrun.py` | `run_final_eval.py` end to end with generation stubbed — per-task generation budgets, `max_model_len` sizing, report writing, the summary table |
| `test_sink_merge.py` *(GPU)* | the two-call log-sum-exp merge in `sink_attention.py` |
| `test_sink_empty_range.py` *(GPU)* | whether FlashAttention-2's paged kernel faults on a zero-length `seqused_k` |
| `test_quest_fused.py` *(GPU)* | the fused Quest decode kernel against the unfused path |
| `test_quest_refresh.py` *(GPU)* | refresh-interval Quest, where pages are re-selected every N steps |
| `test_sink_engine.py` *(GPU, script)* | smallest end-to-end run of SWA+sinks inside a real vLLM engine. Has no `test_` functions, so pytest collects nothing from it; run it directly with `python tests/test_sink_engine.py` |

Most of these modules were written to be run directly as well
(`python tests/test_nsga2.py`), in which case they print each check and exit
non-zero on failure. Under pytest, `tests/conftest.py` turns the same recorded
failures into test failures — without it a failed check only printed `FAIL ...`
and the test still passed.

---

## Things that will bite you

**Pick the attention backend deliberately.** With `head_dim` 256,
FlashAttention's SM100 kernel fails outright. FlashInfer is worse: it reorders
the KV metadata, so Quest reads the wrong pages and returns plausible, wrong
numbers with no error at all. Pass `--attention-backend TRITON_ATTN` unless you
have checked otherwise for your model.

**Below about 32k context, cropping is a slowdown.** The selection overhead is
not repaid when there is little to skip. The gain comes from the baseline's cost
growing with context while a cropped model's stays flat, so quoting a speedup
without the context length it was measured at is meaningless.

**A window wider than the break-even point is strictly worse than no window.**
The windowed kernel costs several times more per key than the full-attention
path, so a wide window crops the model *and* costs throughput. Cost is therefore
not monotone in the window size; `fit_model.py` prints where your model's
break-even falls. See `throughput/README.md`.

**Hold out what the search saw.** The search optimises against the tasks you
give it, on the samples you give it. Validate on different samples (`--offset`)
or you are reporting training accuracy.

**Heterogeneous windows are supported** by vLLM 0.24: several window sizes plus
full-attention layers build and run in one KV cache. The attention block size
may be raised to match a hybrid model's recurrent page size, so windows below it
cost accuracy without saving proportional memory.

**Thinking modes may not terminate** on long-context retrieval tasks: the model
finds the answer, then transcribes the haystack until it hits the token limit,
and never closes the thinking block. There is then no answer to score, and a
truncated ramble can collect credit for a word it happened to say.
`metrics.num_truncated` counts those — check it before trusting a number.

---

## Layout

| | |
|---|---|
| `swa_bench/` | the library: attention patches, benchmarks, metrics, search |
| `search_nsga2.py` | NSGA-II over per-layer windows and budgets |
| `pick_best.py` | choose from a finished or in-progress trace |
| `run_final_eval.py` | evaluate one configuration against the stock model |
| `phase_a.py` | per-layer criticality, to narrow the search space first |
| `throughput/` | cost-model fitting and decode-speed measurement |
| `examples/` | deploying one configuration in vLLM |
| `vllm_plugin/` | reinstalls the attention patch inside spawned TP workers |
| `tests/` | the test suite |

`vllm_plugin/` is required for any run with `--tensor-parallel > 1`. vLLM
*spawns* its workers rather than forking them, so a worker re-imports a clean
module and the attention patch is gone — the model would run stock while the run
was labelled as cropped. The plugin reinstalls it inside every worker process.
