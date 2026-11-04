#!/usr/bin/env python
"""Exercise `run_final_eval.py` end to end with generation stubbed out.

The overnight queue runs this driver four times over ~6 hours and nothing else
has ever executed it. A bug in its argument handling, its per-task settings, its
report writing or its summary table would waste the whole night and be
discovered in the morning. So everything except the actual GPU work is run here:
task construction, prompt rendering, prefix measurement, `max_model_len` sizing,
the cache-key path, the report JSON and the printed table.

`evaluate` is replaced by a stub that fabricates metrics, so this needs no GPU
and no vLLM engine -- but it does need the tokenizer and the datasets.

    python test_final_eval_dryrun.py
"""


from __future__ import annotations

# This file lives in tests/, so put the repo root on the path before importing
# anything from `swa_bench` or a root-level driver.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import json
import sys
import tempfile
from pathlib import Path

import pytest

import run_final_eval
from swa_bench import results

FAILURES: list[str] = []
CALLS: list[dict] = []


def check(condition: bool, description: str, detail: str = "") -> None:
    if condition:
        print(f"  ok   {description}")
    else:
        print(f"  FAIL {description}" + (f"\n       {detail}" if detail else ""))
        FAILURES.append(description)


def fake_evaluate(**kwargs) -> results.RunResult:
    """Stand in for a GPU run, and record exactly what it was asked for."""
    exponents = kwargs["exponents"]
    cropped = sum(1 for k in exponents if k < 16)
    CALLS.append(
        {
            "task": getattr(kwargs["task"], "qualified_name", kwargs["task"].name),
            "exponents": list(exponents),
            "num_sinks": kwargs["settings"].num_sinks,
            "max_model_len": kwargs["settings"].max_model_len,
            "max_new_tokens": kwargs["settings"].max_new_tokens,
            "num_prompts": len(kwargs["prompts"]),
            "offset": kwargs["offset"],
            "split": kwargs["split"],
        }
    )
    # A cropped configuration scores a little lower, so the delta is non-trivial.
    score = 0.70 - 0.02 * cropped
    record = results.RunRecord(
        id="stub", question="q", reference="r", prediction="p", correct=True,
        num_prompt_tokens=10, num_generated_tokens=5, finish_reason="stop",
        output="o", score=score,
    )
    return results.RunResult(
        metadata={"stub": True},
        metrics=results.summarise([record], 1.0) | {"mean_score": score},
        records=[record],
    )


@pytest.fixture(autouse=True)
def stub_the_gpu_work():
    """Install what `main()` installs, for the pytest path.

    pytest calls the `test_*` functions directly and never runs `main()`, so
    without this every test below calls the real `evaluate` -- which builds a
    vLLM engine and runs the model. The whole point of this file is that it
    needs neither.
    """
    real_evaluate = run_final_eval.evaluate
    real_pick = run_final_eval.gpus.pick_free_gpus
    run_final_eval.evaluate = fake_evaluate
    run_final_eval.gpus.pick_free_gpus = lambda count, requested=None: [0]
    try:
        yield
    finally:
        run_final_eval.evaluate = real_evaluate
        run_final_eval.gpus.pick_free_gpus = real_pick


# `--model` is required by the driver, so every invocation here needs one. Only
# its tokenizer and config are read -- `evaluate` is stubbed, so no weights are
# ever loaded and no GPU is touched.
MODEL = "Qwen/Qwen3.5-4B"


def run_driver(argv: list[str]) -> None:
    CALLS.clear()
    original_argv = sys.argv
    sys.argv = ["run_final_eval.py", "--model", MODEL, *argv]
    try:
        run_final_eval.main()
    finally:
        sys.argv = original_argv


def test_both_arms_run_for_every_task() -> None:
    print("\n[dryrun] each task runs the stock model and the candidate")
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "report.json"
        run_driver([
            "--vector", "16", "16", "16", "16", "16", "16", "12", "10",
            "--tasks", "niah/4096/50", "gsm8k",
            "--limit", "4", "--results-dir", tmp, "--report", str(report),
        ])
        check(len(CALLS) == 4, f"2 tasks x 2 arms = 4 evaluations ({len(CALLS)})")
        baselines = [c for c in CALLS if all(k == 16 for k in c["exponents"])]
        check(len(baselines) == 2, "one stock-model arm per task")
        check(
            all(c["num_sinks"] == 0 for c in CALLS),
            "approach 2 (the default) retains no prefix",
        )
        payload = json.loads(report.read_text())
        check(set(payload["tasks"]) == {"niah/4096/50", "gsm8k"}, "both tasks reported")
        for name, entry in payload["tasks"].items():
            check("baseline" in entry and "candidate" in entry,
                  f"{name}: both arms in the report")
            check(
                entry["delta"] < 0,
                f"{name}: the cropped arm's delta is recorded ({entry['delta']:+.1%})",
            )


def test_per_task_generation_budget() -> None:
    print("\n[dryrun] the generation budget comes from the benchmark, not the CLI")
    with tempfile.TemporaryDirectory() as tmp:
        run_driver([
            "--baseline-only", "--tasks", "longbench/hotpotqa", "longbench/gov_report",
            "--limit", "2", "--results-dir", tmp,
            "--report", str(Path(tmp) / "r.json"),
        ])
        budgets = {c["task"]: c["max_new_tokens"] for c in CALLS}
        check(
            budgets.get("longbench_hotpotqa") == 32,
            f"hotpotqa gets upstream's 32 tokens ({budgets.get('longbench_hotpotqa')})",
        )
        check(
            budgets.get("longbench_gov_report") == 512,
            f"gov_report gets 512 ({budgets.get('longbench_gov_report')})",
        )
        for call in CALLS:
            check(
                call["max_model_len"] > call["max_new_tokens"],
                f"{call['task']}: max_model_len {call['max_model_len']} leaves room "
                f"above the {call['max_new_tokens']}-token budget",
            )

    with tempfile.TemporaryDirectory() as tmp:
        run_driver([
            "--baseline-only", "--tasks", "longbench/hotpotqa", "--limit", "2",
            "--max-new-tokens", "77", "--results-dir", tmp,
            "--report", str(Path(tmp) / "r.json"),
        ])
        check(
            CALLS[0]["max_new_tokens"] == 77,
            "an explicit --max-new-tokens overrides the benchmark's",
        )


def test_approach_three_retains_the_prefix() -> None:
    print("\n[dryrun] approach 3 retains a measured prefix, and only on the candidate")
    with tempfile.TemporaryDirectory() as tmp:
        run_driver([
            "--vector", "16", "16", "16", "16", "16", "16", "12", "10",
            "--approach", "3", "--tasks", "niah/4096/50",
            "--limit", "3", "--results-dir", tmp,
            "--report", str(Path(tmp) / "r.json"),
        ])
        candidate = [c for c in CALLS if any(k < 16 for k in c["exponents"])]
        stock = [c for c in CALLS if all(k == 16 for k in c["exponents"])]
        check(len(candidate) == 1 and len(stock) == 1, "one arm each")
        check(
            candidate[0]["num_sinks"] > 0,
            f"the candidate retains {candidate[0]['num_sinks']} leading tokens",
        )
        check(
            stock[0]["num_sinks"] == 0,
            "the stock arm retains none, so it is the same reference run as "
            "approach 2's and is shared through the cache",
        )

    print("\n[dryrun] approach 3 is skipped where it has no meaning")
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "r.json"
        run_driver([
            "--vector", "16", "16", "16", "16", "16", "16", "12", "10",
            "--approach", "3", "--tasks", "gsm8k",
            "--limit", "3", "--results-dir", tmp, "--report", str(report),
        ])
        payload = json.loads(report.read_text())
        check(
            "error" in payload["tasks"]["gsm8k"],
            "GSM8K has no context boundary, so it is recorded as skipped rather "
            "than silently run with a zero prefix",
        )
        check(not CALLS, "and no evaluation was launched for it")


def test_a_failing_task_does_not_sink_the_sweep() -> None:
    print("\n[dryrun] --keep-going isolates one bad task")
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "r.json"
        run_driver([
            "--baseline-only", "--tasks", "niah/4096/50", "longbench/nonexistent",
            "gsm8k", "--limit", "2", "--keep-going",
            "--results-dir", tmp, "--report", str(report),
        ])
        payload = json.loads(report.read_text())
        check(
            "error" in payload["tasks"]["longbench/nonexistent"],
            "the unknown subtask is recorded as an error",
        )
        check(
            "baseline" in payload["tasks"]["gsm8k"],
            "and the task AFTER it still ran -- which is what keeps the overnight "
            "queue from losing everything to one typo",
        )


def test_missing_arguments_are_refused() -> None:
    print("\n[dryrun] the driver refuses an ambiguous request")
    with tempfile.TemporaryDirectory() as tmp:
        try:
            run_driver(["--tasks", "gsm8k", "--limit", "2", "--results-dir", tmp])
        except SystemExit as error:
            check("vector" in str(error).lower(), f"refused: {str(error)[:60]}...")
        else:
            check(False, "neither --vector nor --baseline-only should be refused")
        try:
            run_driver([
                "--approach", "4", "--vector", "16", "16", "16", "16", "16", "16",
                "16", "12", "--tasks", "gsm8k", "--results-dir", tmp,
            ])
        except SystemExit as error:
            check("not done yet" in str(error), "approach 4 says it is not wired yet")
        else:
            check(False, "approach 4 should refuse until the planner is wired in")


def main() -> None:
    run_final_eval.evaluate = fake_evaluate
    run_final_eval.gpus.pick_free_gpus = lambda count, requested=None: [0]

    test_both_arms_run_for_every_task()
    test_per_task_generation_budget()
    test_approach_three_retains_the_prefix()
    test_a_failing_task_does_not_sink_the_sweep()
    test_missing_arguments_are_refused()

    print()
    if FAILURES:
        print(f"{len(FAILURES)} failure(s):")
        for failure in FAILURES:
            print(f"  - {failure}")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
