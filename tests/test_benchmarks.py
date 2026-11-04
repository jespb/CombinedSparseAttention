#!/usr/bin/env python
"""CPU-only checks for the evaluation suite (LongBench, NIAH, approach-3 prefix).

These decide what the transfer numbers mean, so the upstream-fidelity rules are
asserted rather than assumed: which subtasks skip the chat template, which are
scored on the first line only, and that graded partial credit survives the trip
onto a run record.

Needs network on first run (LongBench's data.zip, ~lazily cached by
huggingface_hub) and the model's tokenizer.

    python test_benchmarks.py
"""


from __future__ import annotations

# This file lives in tests/, so put the repo root on the path before importing
# anything from `swa_bench` or a root-level driver.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import sys

from swa_bench import benchmarks as bm
from swa_bench import longbench_config as lbc
from swa_bench.tasks import Example, Score

MODEL = "Qwen/Qwen3.5-4B"
FAILURES: list[str] = []


def check(condition: bool, description: str, detail: str = "") -> None:
    if condition:
        print(f"  ok   {description}")
    else:
        print(f"  FAIL {description}" + (f"\n       {detail}" if detail else ""))
        FAILURES.append(description)


def record_score(score: Score) -> float:
    """What `evaluate.py` writes to `RunRecord.score` for this Score."""
    return float(score.extra.get("score", float(score.correct)))


def test_upstream_rule_sets() -> None:
    print("\n[longbench] the upstream rule sets are exactly upstream's")
    check(
        bm.LongBench.NO_CHAT_TEMPLATE
        == {"trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"},
        "the six subtasks that skip the chat template",
    )
    check(
        bm.LongBench.FIRST_LINE_ONLY == {"trec", "triviaqa", "samsum", "lsht"},
        "the four subtasks scored on the first line only",
    )
    check(
        bm.LongBench.FIRST_LINE_ONLY < bm.LongBench.NO_CHAT_TEMPLATE,
        "first-line-only is a subset of no-chat-template, as upstream has it",
    )
    check(len(lbc.ENGLISH_SUBTASKS) == 16, f"16 English subtasks ({len(lbc.ENGLISH_SUBTASKS)})")
    check(
        all(name not in lbc.ENGLISH_SUBTASKS for name in
            ("multifieldqa_zh", "dureader", "vcsum", "lsht", "passage_retrieval_zh")),
        "the five Chinese subtasks are excluded",
    )
    check(
        set(lbc.ENGLISH_SUBTASKS) == {n for g in lbc.GROUPS.values() for n in g},
        "the reporting groups cover exactly the English subtasks",
    )
    for name in lbc.ENGLISH_SUBTASKS:
        task = bm.get_benchmark_task(f"longbench/{name}")
        if not hasattr(__import__("swa_bench.longbench_metrics", fromlist=["x"]),
                       task.metric_name):
            check(False, f"{name}: metric {task.metric_name} is missing")
            break
    else:
        print("  ok   every English subtask's assigned metric exists and imports")


def test_first_line_rule_actually_bites() -> None:
    print("\n[longbench] the first-line rule changes the score where it applies")
    reply = "Sports\nand then the model kept talking about Politics"
    example = Example(id="t", question="q", reference="Sports")
    example = bm.BenchExample(
        id="t", question="q", reference="Sports",
        answers=["Sports"], all_classes=["Sports", "Politics"],
    )
    trec = bm.get_benchmark_task("longbench/trec")
    triviaqa = bm.get_benchmark_task("longbench/triviaqa")
    check(
        trec.subtask in bm.LongBench.FIRST_LINE_ONLY,
        "trec is a first-line-only subtask",
    )
    check(
        record_score(trec.score(example, reply)) == 1.0,
        "trec scores the first line and ignores the trailing chatter",
        str(record_score(trec.score(example, reply))),
    )
    # hotpotqa is not in the set, so the whole reply is scored.
    hotpot = bm.get_benchmark_task("longbench/hotpotqa")
    check(
        hotpot.subtask not in bm.LongBench.FIRST_LINE_ONLY,
        "hotpotqa is not first-line-only, so its whole reply is scored",
    )


def test_graded_score_reaches_the_record() -> None:
    print("\n[longbench] partial credit survives onto the run record")
    example = bm.BenchExample(
        id="t", question="q", reference="the hallway | a hallway",
        answers=["the hallway", "a hallway"], all_classes=None,
    )
    task = bm.get_benchmark_task("longbench/hotpotqa")

    exact = task.score(example, "the hallway")
    check(record_score(exact) == 1.0, "an exact answer scores 1.0")
    check(exact.correct, "and counts as 'correct' for the exact-match rate")

    # Upstream's `normalize_answer` strips articles, so "hallway" and "the
    # hallway" are the same answer by design. Partial credit needs genuine
    # token overlap that is not total: extra tokens halve the F1.
    check(
        record_score(task.score(example, "hallway")) == 1.0,
        "an article is not a difference: 'hallway' == 'the hallway' upstream",
    )
    partial = task.score(example, "the hallway and the kitchen")
    value = record_score(partial)
    check(
        0.0 < value < 1.0, f"over-answering earns partial credit ({value:.3f})"
    )
    check(
        not partial.correct,
        "but is not 'correct': accuracy stays an exact-match rate for graded tasks",
    )

    none = task.score(example, "completely unrelated")
    check(record_score(none) == 0.0, "an unrelated answer scores 0.0")


def test_best_of_several_references() -> None:
    print("\n[longbench] the best reference wins, as upstream scores it")
    task = bm.get_benchmark_task("longbench/hotpotqa")
    example = bm.BenchExample(
        id="t", question="q", reference="Paris | London",
        answers=["Paris", "London"], all_classes=None,
    )
    check(record_score(task.score(example, "London")) == 1.0,
          "matching the second reference scores full credit")
    check(record_score(task.score(example, "Paris")) == 1.0,
          "matching the first does too")


def test_unfinished_thinking_scores_zero() -> None:
    print("\n[suite] an unfinished thinking trace is unanswered, everywhere")
    example = bm.BenchExample(
        id="t", question="q", reference="Paris", answers=["Paris"], all_classes=None,
    )
    task = bm.get_benchmark_task("longbench/hotpotqa")
    unfinished = task.score(example, "I should look for the capital... Paris maybe",
                            thinking=True)
    check(
        record_score(unfinished) == 0.0 and unfinished.prediction is None,
        "LongBench: no </think> under thinking -> no answer, not a lucky match",
    )
    niah = bm.get_benchmark_task("niah/4096/50")
    needle = Example(id="n", question="q", reference="1234567", context="")
    check(
        record_score(niah.score(needle, "hmm the number is 1234567", thinking=True))
        == 0.0,
        "NIAH: the same rule",
    )
    check(
        record_score(niah.score(needle, "the number is 1234567", thinking=False))
        == 1.0,
        "and with thinking off the reply is scored normally",
    )


def test_niah_is_deterministic_and_extracts() -> None:
    print("\n[niah] deterministic per index, and the answer is extracted")
    a = bm.get_benchmark_task("niah/4096/50").load(limit=5)
    b = bm.get_benchmark_task("niah/4096/50").load(limit=5)
    check(
        [e.reference for e in a] == [e.reference for e in b],
        "the same index yields the same needle on a rerun",
    )
    check(
        len({e.reference for e in a}) == 5,
        "five examples have five distinct magic numbers",
    )
    # A different depth is the same needle at a different position: the two arms
    # of a depth sweep must differ only in placement.
    c = bm.get_benchmark_task("niah/4096/10").load(limit=5)
    check(
        [e.reference for e in a] == [e.reference for e in c],
        "depth does not change the needle, only where it goes",
    )
    task = bm.get_benchmark_task("niah/4096/50")
    example = a[0]
    check(
        task.extract_prediction(f"The number is {example.reference}.")
        == example.reference,
        "the 7-digit number is pulled out of a sentence",
    )
    check(
        task.extract_prediction("I could not find any number") is None,
        "a reply with no number extracts None",
    )
    check(
        task.load(limit=2, offset=50)[0].id.endswith("-50"),
        "offset shifts which examples are generated",
    )


def test_string_match_all() -> None:
    print("\n[ruler] the graded retrieval metric")
    refs = ["X1A", "X2B", "X3C", "X4D"]
    check(bm.string_match_all("X1A X2B X3C X4D", refs) == 1.0, "all four found -> 1.0")
    check(bm.string_match_all("X1A X2B", refs) == 0.5, "two of four -> 0.5")
    check(bm.string_match_all("nothing here", refs) == 0.0, "none found -> 0.0")
    check(
        bm.string_match_all("x1a x2b x3c x4d", refs) == 1.0,
        "matching is case-insensitive",
    )
    check(bm.string_match_all("anything", []) == 0.0, "no references -> 0.0")


def test_variable_tracking_is_a_real_control() -> None:
    print("\n[ruler] variable tracking cannot be answered by a short window")
    task = bm.get_benchmark_task("vt/8192/4")
    examples = task.load(limit=3)
    example = examples[0]
    check(len(example.answers) == 4, f"4 hops -> 4 variable names ({len(example.answers)})")
    check(
        len(set(example.answers)) == 4, "the names are distinct, so the metric is honest"
    )
    check(
        str(example.row["value"]) in example.question,
        "the question asks for the chain's value",
    )
    other = bm.get_benchmark_task("vt/8192/4").load(limit=3)
    check(
        [e.answers for e in examples] == [e.answers for e in other],
        "generation is deterministic per index",
    )
    check(
        bm.get_benchmark_task("vt/8192/2").load(limit=1)[0].answers
        != example.answers,
        "a different hop count is a different task",
    )

    graded = task.score(example, " ".join(example.answers[:2]))
    check(
        record_score(graded) == 0.5 and not graded.correct,
        f"finding half the chain earns half credit ({record_score(graded)})",
    )
    full = task.score(example, " ".join(example.answers))
    check(
        record_score(full) == 1.0 and full.correct,
        "finding all of it is full credit and counts as correct",
    )
    try:
        bm.get_benchmark_task("vt/8192/0")
    except ValueError:
        check(True, "a zero-hop chain is rejected")
    else:
        check(False, "a zero-hop chain should be rejected")


def test_multikey_needle() -> None:
    print("\n[ruler] the multi-key needle has real distractors")
    task = bm.get_benchmark_task("niah-multikey/8192/50/4")
    example = task.load(limit=1)[0]
    check(len(example.row["keys"]) == 4, "four needles are planted")
    check(
        len(set(example.row["values"])) == 4,
        "with four distinct values, so a distractor is a wrong answer not a synonym",
    )
    check(
        example.reference == example.row["values"][0],
        "the queried key's value is the reference",
    )
    check(
        example.row["keys"][0] in example.question,
        "and the question names that key",
    )
    check(
        record_score(task.score(example, f"it is {example.reference}")) == 1.0,
        "answering with the queried needle's value is correct",
    )
    check(
        record_score(task.score(example, f"it is {example.row['values'][1]}")) == 0.0,
        "answering with a DISTRACTOR's value scores zero -- the point of the task",
    )
    try:
        bm.get_benchmark_task("niah-multikey/8192/50/0")
    except ValueError:
        check(True, "zero needles is rejected")
    else:
        check(False, "zero needles should be rejected")


def test_prefix_measurement() -> None:
    print("\n[approach 3] the retained prefix is measured, not assumed")
    task = bm.get_benchmark_task("niah/4096/50")
    examples = task.load(limit=2)
    prompts = bm.render_prompts(task, examples, MODEL, False)
    prefix = bm.measure_prefix_tokens(task, prompts, MODEL)
    check(
        prefix is not None and 10 < prefix < 100,
        f"NIAH's instruction block measures {prefix} tokens",
    )
    for prompt in prompts:
        offset = bm.context_offset(task, prompt)
        check(
            offset is not None and offset < len(prompt) // 2,
            "the context boundary sits near the start of the prompt, not the middle",
        )
        break
    check(
        bm.measure_prefix_tokens(bm.get_benchmark_task("gsm8k"), ["anything"], MODEL)
        is None,
        "a task with no long context has no defined prefix, so approach 3 is "
        "undefined there rather than silently zero",
    )


def test_suite_expansion() -> None:
    print("\n[suite] aliases expand, and expansion is idempotent and de-duped")
    once = bm.expand_suite(["longbench"])
    check(len(once) == 16, f"'longbench' expands to 16 tasks ({len(once)})")
    check(
        bm.expand_suite(["longbench", "longbench"]) == once,
        "a repeated alias does not duplicate tasks",
    )
    check(
        bm.expand_suite(["niah-depth"])
        == [f"niah/65536/{d}" for d in (0, 25, 50, 75, 100)],
        "the depth sweep expands in order",
    )
    check(
        bm.expand_suite(["gsm8k"]) == ["gsm8k"],
        "a concrete task name passes through untouched",
    )
    for name in bm.expand_suite(["longbench", "niah-depth", "niah-length"]):
        bm.get_benchmark_task(name)  # must not raise
    print("  ok   every task the aliases name can actually be constructed")


def main() -> None:
    test_upstream_rule_sets()
    test_first_line_rule_actually_bites()
    test_graded_score_reaches_the_record()
    test_best_of_several_references()
    test_unfinished_thinking_scores_zero()
    test_niah_is_deterministic_and_extracts()
    test_string_match_all()
    test_variable_tracking_is_a_real_control()
    test_multikey_needle()
    test_prefix_measurement()
    test_suite_expansion()

    print()
    if FAILURES:
        print(f"{len(FAILURES)} failure(s):")
        for failure in FAILURES:
            print(f"  - {failure}")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
