"""A persistent record of every configuration ever evaluated.

The search revisits vectors constantly -- ordinal mutation is *designed* to
produce children near their parents, and elitist survival keeps good parents
around for many generations -- so most of a late generation is repeats. Before
this, a repeat was free only if the identical run file happened to sit in the
current `--results-dir`. Anything measured in an earlier session, under a
different output directory, or since moved, was re-run on the GPU at ~350s a
time.

The ledger makes that history usable: one JSON file mapping a configuration's
identity to its measured accuracy, harvested from every run file on disk and
appended to as new ones complete. A hit costs nothing and the search spends the
saved time on candidates it has never seen.

**The key is the canonical run filename**, from `results.vector_run_filename`.
That is deliberate, and it is the one design decision here that matters. The
filename already encodes everything that changes the number:

    task, split, slice size and offset, the whole window vector, thinking on or
    off, the decode mode, the generation budget, num_sinks, prefix_from_prompt

A cache keyed on anything less has already caused one silent failure in this
project: `vector_run_filename` once omitted `num_sinks`, so plain-SWA and
prefix+SWA runs of the same vector shared an entry. The symptom was not a wrong
number, it was an *identical* number across two arms that should have differed,
which is far harder to notice -- it cost a night of experiments. So: reuse that
function, never reconstruct the key by hand, and if a field is ever added to it
the ledger's keys change with it and old entries simply stop matching. Stale
entries are inert, never wrong.

    python -m swa_bench.ledger build                 # scan everything on disk
    python -m swa_bench.ledger show --task babilong  # what do we know
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from swa_bench import results

DEFAULT_PATH = Path("configuration_ledger.json")

# Run files that are not measurements of a candidate.
_SKIP_SUFFIXES = (".raw.json",)
_SKIP_NAMES = ("search_trace.json", "nsga2_trace.json", "heldout_front.json",
               "transfer.json", "all_cropped.json", "flat_family_prefix.json")


def key_for(*, task, split: str, num_examples: int, offset: int,
            exponents: list[int], settings) -> str:
    """The canonical identity of one measurement. See the module docstring.

    Delegates to `evaluate.run_filename` rather than rebuilding the string.
    An earlier version of this function reimplemented it and drifted: it emitted
    `..._n100_16.16...` where the real files are `..._n100_k16.16...`, because
    the vector tag's `k` prefix comes from `encoding.vector_tag`. The ledger
    then matched only entries it had written itself and missed all 279
    historical measurements -- a silent 0% hit rate, not an error. Do not
    reintroduce a second implementation. `num_sinks` and `prefix_from_prompt`
    are read from `settings` for the same reason: one source, no drift.
    """
    from swa_bench.evaluate import run_filename
    return run_filename(
        task=task, split=split, num_examples=num_examples, offset=offset,
        exponents=exponents, settings=settings,
    )


@dataclass
class Entry:
    genes: list[int]
    accuracy: float
    score: float
    metrics: dict = field(default_factory=dict)
    task: str = ""
    num_sinks: int = 0
    prefix_from_prompt: bool = False
    source: str = ""

    def as_json(self) -> dict:
        return {"genes": self.genes, "accuracy": self.accuracy,
                "score": self.score, "metrics": self.metrics, "task": self.task,
                "num_sinks": self.num_sinks,
                "prefix_from_prompt": self.prefix_from_prompt,
                "source": self.source}

    @classmethod
    def from_json(cls, d: dict) -> "Entry":
        return cls(genes=list(d["genes"]), accuracy=d["accuracy"],
                   score=d.get("score", d["accuracy"]),
                   metrics=d.get("metrics", {}), task=d.get("task", ""),
                   num_sinks=d.get("num_sinks", 0),
                   prefix_from_prompt=d.get("prefix_from_prompt", False),
                   source=d.get("source", ""))


class Ledger:
    """Load once, look up in memory, append as runs complete."""

    def __init__(self, path: Path = DEFAULT_PATH):
        self.path = Path(path)
        self.entries: dict[str, Entry] = {}
        self.hits = 0
        self.misses = 0
        self._added_this_session = 0

    # ------------------------------------------------------------------ io
    def load(self) -> "Ledger":
        if self.path.exists():
            raw = json.loads(self.path.read_text())
            self.entries = {k: Entry.from_json(v)
                            for k, v in raw.get("entries", {}).items()}
        return self

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "note": "Measured configurations, keyed by canonical run filename. "
                    "Built by swa_bench.ledger; see that module's docstring "
                    "before changing the key.",
            "count": len(self.entries),
            "entries": {k: e.as_json() for k, e in sorted(self.entries.items())},
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=1))
        tmp.replace(self.path)          # atomic: a crash never truncates it

    # --------------------------------------------------------------- access
    def get(self, key: str) -> Entry | None:
        entry = self.entries.get(key)
        if entry is None:
            self.misses += 1
        else:
            self.hits += 1
        return entry

    def put(self, key: str, entry: Entry) -> None:
        self.entries[key] = entry
        self._added_this_session += 1

    @property
    def added(self) -> int:
        return self._added_this_session

    def summary(self) -> str:
        by_task: dict[str, int] = {}
        for e in self.entries.values():
            by_task[e.task or "?"] = by_task.get(e.task or "?", 0) + 1
        parts = ", ".join(f"{t} {n}" for t, n in sorted(by_task.items()))
        return f"{len(self.entries)} configurations ({parts})"


# ------------------------------------------------------------------ scanning
def harvest(roots: list[Path]) -> tuple[dict[str, Entry], int]:
    """Every run file under `roots` as ledger entries. Returns (entries, skipped)."""
    entries: dict[str, Entry] = {}
    skipped = 0
    for root in roots:
        if not Path(root).exists():
            continue
        for path in sorted(Path(root).rglob("*.json")):
            name = path.name
            if name in _SKIP_NAMES or any(name.endswith(s) for s in _SKIP_SUFFIXES):
                continue
            try:
                doc = json.loads(path.read_text())
                meta, metrics = doc["metadata"], doc["metrics"]
                genes = meta["window_vector"]
                accuracy = metrics["accuracy"]
            except (json.JSONDecodeError, KeyError, TypeError, OSError):
                skipped += 1
                continue
            if genes is None:
                skipped += 1
                continue
            entries[name] = Entry(
                genes=list(genes),
                accuracy=accuracy,
                score=metrics.get("mean_score", accuracy),
                metrics={k: metrics[k] for k in
                         ("accuracy", "mean_score", "num_truncated",
                          "num_unparsed_answers", "mean_generated_tokens",
                          "wall_time_s") if k in metrics},
                task=meta.get("task", ""),
                num_sinks=meta.get("num_attention_sinks") or 0,
                prefix_from_prompt=bool(meta.get("prefix_from_prompt")),
                source=str(path),
            )
    return entries, skipped


def _main() -> None:
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="scan run files into the ledger")
    b.add_argument("--out", type=Path, default=DEFAULT_PATH)
    b.add_argument("--roots", type=Path, nargs="+", default=[Path(".")])
    s = sub.add_parser("show", help="what the ledger knows")
    s.add_argument("--ledger", type=Path, default=DEFAULT_PATH)
    s.add_argument("--task", default="")
    s.add_argument("--num-sinks", type=int, default=None)
    s.add_argument("--top", type=int, default=25)
    args = p.parse_args()

    if args.cmd == "build":
        found, skipped = harvest(args.roots)
        led = Ledger(args.out).load()
        before = len(led.entries)
        for k, e in found.items():
            led.entries.setdefault(k, e)      # never overwrite a newer entry
        led.save()
        print(f"scanned {', '.join(str(r) for r in args.roots)}: "
              f"{len(found)} run files ({skipped} non-run JSONs skipped)")
        print(f"ledger {args.out}: {before} -> {len(led.entries)} entries")
        print(f"  {led.summary()}")
    else:
        led = Ledger(args.ledger).load()
        rows = [(k, e) for k, e in led.entries.items()
                if args.task in e.task
                and (args.num_sinks is None or e.num_sinks == args.num_sinks)]
        rows.sort(key=lambda kv: -kv[1].score)
        print(f"{len(rows)} matching entries of {len(led.entries)}\n")
        print(f"{'configuration':<26} {'score':>7} {'sinks':>6}  task")
        for k, e in rows[:args.top]:
            print(f"{'-'.join(map(str, e.genes)):<26} {e.score:>6.1%} "
                  f"{e.num_sinks:>6}  {e.task}")


if __name__ == "__main__":
    _main()
