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

If you already know the configuration you want — from `pick_best.py`, from a
paper, or just a uniform setting you want to check — this scores it against the
unmodified model on the same examples.

```bash
python run_final_eval.py \
    --model $MODEL \
    --vector 8 8 8 16 8 8 10 8 \
    --quest-budget 1024 --quest-page 16 --quest-fused --quest-refresh 32 \
    --attention-backend TRITON_ATTN \
    --tasks longbench --limit 100
```

### The configuration

| parameter | what it means |
|---|---|
| `--vector k k k ...` | **one exponent per full-attention layer**, in model order: that layer attends to the last `2**k` tokens. `16` means leave the layer at full attention. The example above crops eight layers to 256, 256, 256, full, 256, 256, 1024, 256. The length must equal the model's full-attention layer count, or it is refused |
| `--quest-budget N` | tokens that page-level top-k retrieves per layer, *in addition* to the window. `0` turns Quest off and leaves a plain sliding window |
| `--quest-page N` | tokens per page — selection granularity. Smaller pages select more precisely and cost more to score. It must divide, or be a multiple of, vLLM's KV block size; a hybrid model raises that block size to match its recurrent page size (528 on the reference model, so 16 works and 32 is refused outright) |
| `--quest-fused` | use the fused Triton decode kernel. Faster, and not bit-identical to the PyTorch path, so results carry their own tag |
| `--quest-refresh N` | re-select pages only every `N` decode steps instead of every step. `0` = every step. Implies `--quest-fused`, and turns prefix caching off |
| `--quest-budgets N N ...` | a per-layer budget instead of one global `--quest-budget`, one value per full-attention layer — what a pair-mode search produces |
| `--prefix-tokens N` | leading tokens every cropped layer pins in addition to its window (attention sinks). Measured per task when left unset |
| `--approach {2,3,4}` | `2` plain window, `3` window plus a retained prefix, `4` prefix placed by SnapKV |

### The evaluation

| parameter | what it means |
|---|---|
| `--tasks ...` | task names or suite aliases, several allowed |
| `--limit N` / `--offset N` | how many examples per task, and where to start. Use `--offset` to score on samples the search never saw |
| `--baseline-only` | run only the stock model. **Do this first**: every candidate is reported as a paired difference against that reference, with a 95% confidence interval, on the same examples under greedy decoding |
| `--attention-backend` | required for Quest and the sink paths, which read FlashAttention's impl surface and cache layout. vLLM picks FlashInfer by default on sm100, which silently reorders the KV metadata so Quest reads the wrong pages — pass `TRITON_ATTN` unless you have checked otherwise for your model |
| `--data-parallel N` | **defaults to 3**, i.e. three GPUs. Set it to `1` on a single-GPU machine, or pass `--gpus 0` |
| `--results-dir` / `--report` | where per-run files and the summary JSON go. Finished runs are cached there and reused |
| `--thinking` | enable the model's `<think>` block. Off by default: on a long haystack a thinking model may transcribe the context until it hits the token limit and never produce an answer. `metrics.num_truncated` counts those |

### Deploying it rather than scoring it

To *use* a configuration instead of measuring it, see
[Deploying a configuration](#deploying-a-configuration) below.
`examples/generate_with_quest.py` applies a uniform configuration — every
full-attention layer at the same window — and generates text with it, which is
also the quickest way to confirm a configuration still produces sane output:

```bash
python examples/generate_with_quest.py --model $MODEL \
    --window 256 --quest-budget 1024
```

---

## Deploying a configuration

`examples/serve_with_quest.py` starts a normal vLLM **OpenAI-compatible HTTP
server** whose attention layers carry your configuration. Any other process then
talks to it through the usual endpoints — the OpenAI client, curl, LangChain,
anything that speaks that API.

```bash
# uniform: every full-attention layer at window 256 with Quest budget 1024
python examples/serve_with_quest.py --model $MODEL \
    --port 8000 --served-model-name sparse

# a searched configuration, one exponent per full-attention layer
python examples/serve_with_quest.py --model $MODEL \
    --vector 8 8 8 16 8 8 10 8 --quest-budget 1024 \
    --port 8000 --served-model-name sparse
```

It takes the same configuration flags as `generate_with_quest.py`
(`--window` or `--vector`, `--quest-budget`, `--quest-page`, `--quest-refresh`,
`--sink-tokens`). **Every other flag is passed to `vllm serve` unchanged**, so
`--tensor-parallel-size`, `--max-model-len`, `--host`, `--api-key` and
`--served-model-name` work as they always do — the last of these is what the
`model` field in the requests below refers to.

From another process:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "sparse", "messages":
       [{"role": "user", "content": "What is the capital of Japan?"}]}'
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
print(client.chat.completions.create(
    model="sparse",
    messages=[{"role": "user", "content": "What is the capital of Japan?"}],
).choices[0].message.content)
```

**Check the startup log for one `[swa-plugin] pid NNN: patched N layers` line
per engine process.** The server does not build the model in the process you
launched: vLLM *spawns* its engine core and its tensor-parallel workers, and a
spawned process starts from a clean import with no module state. The
configuration therefore travels to them as JSON in the `SWA_BENCH_PATCH`
environment variable, which `vllm_plugin/` reads back through vLLM's
`vllm.general_plugins` hook. If those lines are missing, the model is serving
stock weights at full attention and nothing else will tell you.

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

Five checks, smallest first. Together they exercise every path in the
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

Expect, in order:

1. `cropped 8 of 8 full-attention layers to [256], ...` — your layer count will
   differ;
2. **one `[swa-plugin] pid NNN: patched 8 layers` line per engine process**;
3. two answers: step-by-step reasoning about the train journey, cut off by the
   64-token limit, and `Tokyo` for the capital.

Line 2 is the one that matters. vLLM builds the model in a process it *spawns*,
so a patch applied only in the launching process never reaches it — and a stock
model answers both questions perfectly well. Coherent output is evidence the
engine works, not that your configuration was applied.

## 4. Serve the model and call it from another process

```bash
python examples/serve_with_quest.py --model $MODEL \
    --window 256 --quest-budget 1024 --port 8000 --max-model-len 4096 \
    --served-model-name sparse
```

Wait for vLLM's `Application startup complete`, then from a *different* shell:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"sparse","messages":[{"role":"user",
       "content":"What is the capital of Japan? Answer in one word."}],
       "max_tokens":256,"temperature":0}'
```

Expect a well-formed `chat.completion` object whose `model` is `sparse`. Give
it a generous `max_tokens`: a thinking model spends the first tokens on its
reasoning preamble, so a small budget returns a `finish_reason` of `length` and
no answer — which says nothing about whether serving worked.

What actually tells you the configuration was applied is the server's own log:
one `[swa-plugin] pid NNN: patched N layers` line for the launching process and
one for the engine core. Without them you are serving the stock model at full
attention, and no API response can distinguish the two.

## 5. Run a two-generation search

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

## Layout

| | |
|---|---|
| `swa_bench/` | the library: attention patches, benchmarks, metrics, search |
| `search_nsga2.py` | NSGA-II over per-layer windows and budgets |
| `pick_best.py` | choose from a finished or in-progress trace |
| `run_final_eval.py` | evaluate one configuration against the stock model |
| `phase_a.py` | per-layer criticality, to narrow the search space first |
| `throughput/` | cost-model fitting and decode-speed measurement |
| `examples/generate_with_quest.py` | apply one configuration and generate text |
| `examples/serve_with_quest.py` | serve one configuration over the OpenAI HTTP API |
| `vllm_plugin/` | reinstalls the attention patch inside spawned TP workers |
| `tests/` | the test suite |

`vllm_plugin/` is what carries the configuration into processes vLLM spawns —
its engine core, and every tensor-parallel worker. A spawned process re-imports
a clean module, so an attention patch applied in the launching process is simply
gone there, and the model runs stock while the run is labelled as cropped. The
plugin reinstalls it from the `SWA_BENCH_PATCH` environment variable through
vLLM's `vllm.general_plugins` hook, which runs in every process before the model
is built.

You do not have to set anything up for this: `swa_bench.engine` puts
`vllm_plugin/` on `PYTHONPATH` and `sys.path` itself whenever it exports the
patch. What you should do is check for the `[swa-plugin]` lines, because
nothing else distinguishes a correctly configured run from a stock one.
