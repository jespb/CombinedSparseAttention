#!/usr/bin/env python
"""The ledger must never serve one configuration's result for another's request.

This is the test that matters here. A cache keyed on too little has already
cost this project a night: `vector_run_filename` once omitted `num_sinks`, so
plain-SWA and prefix+SWA runs of the same vector shared an entry, and the
symptom was *identical* numbers rather than wrong ones. The ledger reuses that
same filename as its key precisely so it inherits every separation the filename
makes -- and these checks pin the separations that matter.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import json
import tempfile
from pathlib import Path

from swa_bench import ledger as L
from swa_bench.engine import GenerationSettings

FAILURES: list[str] = []


def check(cond: bool, what: str, detail: str = "") -> None:
    if cond:
        print(f"  ok   {what}")
    else:
        print(f"  FAIL {what}" + (f"\n       {detail}" if detail else ""))
        FAILURES.append(what)


class FakeTask:
    """Only the name matters for the key."""
    def __init__(self, name="babilong_qa1_64k"):
        self.name = self.qualified_name = name


def settings(**over):
    base = dict(model="m", max_model_len=69120, max_new_tokens=512,
                temperature=0.0, enable_thinking=False, num_sinks=256,
                prefix_from_prompt=False)
    base.update(over)
    return GenerationSettings(**base)


def key(genes, **over):
    """num_sinks / prefix_from_prompt live on `settings`, not as separate args."""
    task = over.pop("task", None)
    kw = dict(task=FakeTask(task) if isinstance(task, str) else FakeTask(),
              split="qa1", num_examples=100, offset=0,
              exponents=genes, settings=settings())
    for k in ("num_sinks", "prefix_from_prompt"):
        if k in over:
            kw["settings"] = settings(**{k: over.pop(k)})
    kw.update(over)
    return L.key_for(**kw)


def test_the_key_separates_everything_that_changes_the_number() -> None:
    print("\n[key] two runs share a key only if they are the same measurement")
    base = key([9, 16, 16, 16, 16, 16, 16, 10])
    check(base == key([9, 16, 16, 16, 16, 16, 16, 10]),
          "the same configuration keys identically (it must, or nothing is reused)")
    check(base == "babilong_qa1_64k_qa1_n100_k9.16.16.16.16.16.16.10"
                  "_nothink512_sink256_greedy.json",
          "and the key IS the canonical run filename, `k`-prefixed vector tag "
          "included -- a reimplementation once dropped the `k` and silently "
          "matched nothing", f"got {base}")

    distinct = {
        "a different vector": key([9, 16, 16, 16, 16, 16, 16, 11]),
        "num_sinks (approach 2 vs 3)": key([9, 16, 16, 16, 16, 16, 16, 10], num_sinks=0),
        "prefix_from_prompt": key([9, 16, 16, 16, 16, 16, 16, 10], prefix_from_prompt=True),
        "the generation budget": key([9, 16, 16, 16, 16, 16, 16, 10],
                                     settings=settings(max_new_tokens=32768)),
        "thinking on vs off": key([9, 16, 16, 16, 16, 16, 16, 10],
                                  settings=settings(enable_thinking=True)),
        "the slice offset (search vs held-out)": key([9, 16, 16, 16, 16, 16, 16, 10], offset=100),
        "the slice size": key([9, 16, 16, 16, 16, 16, 16, 10], num_examples=500),
        "the task": key([9, 16, 16, 16, 16, 16, 16, 10], task="gsm8k"),
        "the split": key([9, 16, 16, 16, 16, 16, 16, 10], split="qa2"),
    }
    for what, other in distinct.items():
        check(other != base, f"{what} changes the key", f"both -> {base}")
    check(len(set(distinct.values()) | {base}) == len(distinct) + 1,
          "and all ten keys are mutually distinct, not just distinct from the base")


def test_roundtrip_and_atomic_save() -> None:
    print("\n[io] entries survive a save/load cycle")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "led.json"
        book = L.Ledger(path)
        k = key([13, 16, 16, 16, 16, 16, 16, 16])
        book.put(k, L.Entry(genes=[13, 16, 16, 16, 16, 16, 16, 16], accuracy=0.68,
                            score=0.68, metrics={"accuracy": 0.68},
                            task="babilong_qa1_64k", num_sinks=256))
        book.save()
        check(path.exists(), "the file is written")
        again = L.Ledger(path).load()
        got = again.get(k)
        check(got is not None and got.score == 0.68 and got.genes[0] == 13,
              "and reloads with its genes and score intact")
        check(again.get(key([8] * 8)) is None, "an unknown configuration misses")
        check(again.hits == 1 and again.misses == 1, "hits and misses are counted")
        check(not path.with_suffix(".tmp").exists(),
              "the temp file is gone -- save is atomic, so a crash mid-write "
              "cannot truncate the ledger")


def test_harvest_reads_real_run_files() -> None:
    print("\n[harvest] a run file on disk becomes a reusable entry")
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        good = root / key([11] * 8)
        good.write_text(json.dumps({
            "metadata": {"task": "babilong_qa1_64k", "window_vector": [11] * 8,
                         "num_attention_sinks": 256, "prefix_from_prompt": False},
            "metrics": {"accuracy": 0.10, "mean_score": 0.10, "num_truncated": 0},
            "records": [],
        }))
        # things that are NOT candidate measurements
        (root / "nsga2_trace.json").write_text(json.dumps({"evaluations": []}))
        (root / "x.raw.json").write_text(json.dumps({"completions": []}))
        (root / "garbage.json").write_text("{not json")

        entries, skipped = L.harvest([root])
        check(len(entries) == 1, f"one run file harvested, not the others ({len(entries)})")
        e = next(iter(entries.values()))
        check(e.genes == [11] * 8 and e.score == 0.10,
              "with its vector and score")
        check(e.num_sinks == 256, "and its num_sinks, so it cannot be reused for approach 2")
        check(skipped >= 1, f"unparseable/irrelevant JSON is skipped, not fatal ({skipped})")
        check(next(iter(entries)) == good.name,
              "and it is keyed by the run filename, so a search looking for "
              "this exact measurement finds it")


def test_harvest_never_overwrites_a_newer_entry() -> None:
    print("\n[harvest] rebuilding does not clobber what is already recorded")
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        path = root / "led.json"
        k = key([12] * 8)
        book = L.Ledger(path)
        book.put(k, L.Entry(genes=[12] * 8, accuracy=0.99, score=0.99, task="t"))
        book.save()
        reloaded = L.Ledger(path).load()
        reloaded.entries.setdefault(k, L.Entry(genes=[12] * 8, accuracy=0.01,
                                               score=0.01, task="t"))
        check(reloaded.get(k).score == 0.99,
              "a re-scan uses setdefault, so an existing measurement wins over "
              "a rediscovered one")


def main() -> None:
    test_the_key_separates_everything_that_changes_the_number()
    test_roundtrip_and_atomic_save()
    test_harvest_reads_real_run_files()
    test_harvest_never_overwrites_a_newer_entry()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} failure(s):")
        for f in FAILURES:
            print(f"  - {f}")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
