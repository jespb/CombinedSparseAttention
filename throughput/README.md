# Throughput — measuring decode speed and fitting the cost objective

The search ranks thousands of candidate configurations, so it cannot time them.
It scores them with a cost model (`swa_bench/throughput_model.py`) that must
first be **fitted to your model on your hardware**. Nothing carries over between
models: a 27B spends ~80% of a decode step outside attention, so a 4B's
coefficients misprice it badly.

| script | what it does |
|---|---|
| `benchmark_speed.py` | the driver — prefill/decode timings at one context length |
| `fit_model.py` | least-squares fit of one model's cost function from those timings |
| `quest_cost_bench.py` | the same for Quest, as a measured (window x budget) table |
| `sweep_speed.py` | end-to-end decode across context lengths and batch sizes |
| `plot_throughput_sweep.py` | one figure per `sweep_speed.py` output |

## The fit needs one fixed profile

`fit_model.py` rejects measurements that were not taken at **128 prompt tokens
generating to 65,536 total** (`throughput_model.PROMPT_TOKENS` /
`TOTAL_TOKENS`). The fitted coefficients are seconds per key per layer per 1M
generated tokens, and the mean number of keys a window actually reads depends on
the generation length — so a fit taken at a different length is not comparable
and is refused rather than silently rescaled.

Budget roughly an hour of GPU time on a small model. Four windows plus the
stock baseline is enough; the fit needs the baseline and at least two distinct
cropped windows to be identifiable.

## What the measurements showed, and why the search space has a hole in it

Qwen3.5-4B, one A100 80GB, batch 16, decode only:

| attended keys | tok/s | speedup vs full |
|---|---|---|
| 256 | 1793.6 | 2.16x |
| 1,024 | 1628.1 | 1.96x |
| 4,096 | 1184.5 | 1.43x |
| 8,192 | 875.0 | 1.06x |
| 16,384 | 598.2 | **0.73x** |
| full | 816.4 | 1.00x |

**A 16,384-token window is slower than no window at all.** The windowed kernel
costs ~3.8x more per key than the full-attention path, so above ~8,700 attended
keys a window is strictly dominated — it crops the model *and* costs throughput.
Cost is therefore not monotone in the window size, which is why `fit_model.py`
prints the break-even point and the resulting alphabet, and why the search jumps
from 8192 straight to full attention.

Note also how narrow the whole cost axis is: 2.17x end to end, of which uniform
1024 already reaches 1.96x. Cropping below 1024 buys the last 10% of what is
available, which is rarely worth any accuracy.
