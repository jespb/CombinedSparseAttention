#!/usr/bin/env python
"""Plot sweep_speed.py output: x = generated tokens (context length), y = tok/s,
one line per batch size. One PNG per input JSON, written next to it.

    python throughput/plot_throughput_sweep.py <sweep directory>/*.json
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(path: Path) -> Path:
    d = json.loads(path.read_text())
    by_batch = defaultdict(list)
    for r in d["rows"]:
        by_batch[r["batch"]].append((r["tokens"], r["tokens_per_s"]))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    cmap = plt.get_cmap("viridis", max(len(by_batch), 2))
    for i, (b, pts) in enumerate(sorted(by_batch.items())):
        pts.sort()
        ax.plot([x for x, _ in pts], [y for _, y in pts], marker="o", color=cmap(i), label=f"B={b}")
    ticks = sorted({r["tokens"] for r in d["rows"]})
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, [f"{round(t / 1024)}k" for t in ticks])
    ax.set_xlabel("generated tokens (context length)")
    ax.set_ylabel("throughput (tokens/s, all requests)")
    ax.set_title(f"{d['model']} -- {d.get('label') or 'stock'}")
    ax.grid(True, alpha=0.3)
    ax.legend(title="batch size")
    fig.tight_layout()
    out = path.with_suffix(".png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(plot(Path(arg)))
