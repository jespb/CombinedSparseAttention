#!/usr/bin/env python
"""CPU checks for the validation suite: the MC tasks and RULER's S-NIAH trio.

These decide what the final numbers *mean*, so they run before the expensive
evaluation. Network is needed (the datasets download), but no GPU.

    python tests/test_new_benchmarks.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from swa_bench.benchmarks import (ARC, MMLU, NIAH, PIQA, HellaSwag, MultipleChoice,
                                  WinoGrande, expand_suite, get_benchmark_task)
from swa_bench.tasks import Example

FAILURES: list[str] = []


def check(cond: bool, what: str, detail: str = "") -> None:
    if cond:
        print(f"  ok   {what}")
    else:
        print(f"  FAIL {what}" + (f"\n       {detail}" if detail else ""))
        FAILURES.append(what)


def test_letter_parsing_is_robust() -> None:
    print("\n[mc] the reply parser handles the ways a model says 'B'")
    task = HellaSwag()
    gold = Example(id="x", question="q", reference="B")
    for reply, expect in [
        ("B", "B"),
        ("B.", "B"),
        ("(B)", "B"),
        ("**B**", "B"),
        (" B \n", "B"),
        ("Answer: B", "B"),
        ("The answer is B.", "B"),
        ("The correct option is (B).", "B"),
        ("B. is ripping level tiles off.", "B"),
        ("Option B", "B"),
        ("b", "B"),
    ]:
        got = task.extract_prediction(reply)
        if got != expect:
            check(False, f"parse {reply!r} -> {expect}", f"got {got}")
            return
    print("  ok   11 reply formats all parse to B")

    check(task.extract_prediction("") is None, "an empty reply is unparsed, not wrong")
    check(task.extract_prediction("I don't know.") is None,
          "and a reply with no letter is unparsed")
    # False positives are the dangerous direction: they invent an answer.
    for prose in ["a cage full of bedding", "i think none of these fit",
                  "It depends on the context.", "I don't know.",
                  "I am not sure which one is right."]:
        got = task.extract_prediction(prose)
        if got is not None:
            check(False, f"prose must not yield a letter: {prose!r}", f"got {got}")
            return
    print("  ok   the English words 'a', 'i' and 'I' are NOT read as options -- "
          "the parsed alphabet stops at E for exactly this reason")
    check(task.score(gold, "B").correct, "a matching letter scores correct")
    check(not task.score(gold, "C").correct, "a different letter does not")
    check(task.score(gold, "").extra["unparsed"] == 1.0,
          "unparsed replies are counted separately, so a formatting collapse "
          "cannot be mistaken for a knowledge failure")


def test_thinking_traces_are_not_scored_as_answers() -> None:
    print("\n[mc] an unfinished thinking trace is not mined for a letter")
    task = ARC("challenge")
    gold = Example(id="x", question="q", reference="B")
    unfinished = "Let me consider option B, it looks plausible because"
    check(not task.score(gold, unfinished, thinking=True).correct,
          "a trace that never closed </think> scores 0 even though it "
          "contains the gold letter -- otherwise the reasoning gets read as "
          "the reply")
    check(task.score(gold, "<think>hmm C no</think> B", thinking=True).correct,
          "a closed trace is scored on what follows it")


def test_the_gold_answers_are_right() -> None:
    print("\n[mc] gold letters line up with the datasets' own answer keys")
    wino = WinoGrande().load(limit=1)[0]
    check("_" in wino.question and wino.reference in "AB",
          f"winogrande: a blank and a binary gold ({wino.reference})")

    piqa = PIQA().load(limit=1)[0]
    check(piqa.question.count("\n") >= 2 and piqa.reference in "AB",
          f"piqa: two lettered solutions, binary gold ({piqa.reference})")

    arc = ARC("challenge").load(limit=1)[0]
    check(arc.reference in "ABCDE", f"arc: gold is a letter ({arc.reference})")
    check(f"{arc.reference}." in arc.question,
          "and that letter actually labels one of the rendered options")

    hs = HellaSwag().load(limit=1)[0]
    check(hs.reference in "ABCD", f"hellaswag: gold in A-D ({hs.reference})")


def test_mmlu_is_really_five_shot() -> None:
    print("\n[mmlu] the few-shot block is the standard construction")
    task = MMLU(5)
    ex = task.load(limit=2)[0]
    check(task.qualified_name == "mmlu_5shot",
          "the shot count is in the cache key, so 0-shot and 5-shot runs of the "
          "same vector cannot collide")
    check(ex.context.count("Answer:") == 5,
          f"exactly 5 exemplars, each with an answer "
          f"({ex.context.count('Answer:')})")
    check(ex.context.startswith("The following are multiple choice questions"),
          "with the harness's subject preamble")
    check(ex.question.rstrip().endswith("Answer:"),
          "and the test question ends on the answer cue, unanswered")
    check(ex.reference not in ex.question.split("Answer:")[-1],
          "the gold letter does not leak after the cue")
    zero = MMLU(0).load(limit=1)[0]
    check(zero.context.count("Answer:") == 0 and MMLU(0).qualified_name == "mmlu_0shot",
          "0-shot really has no exemplars, and keys differently")


def test_sniah_variants_differ_in_the_way_ruler_says() -> None:
    print("\n[s-niah] the trio differs by haystack and needle type")
    one = get_benchmark_task("sniah/1/65536")
    two = get_benchmark_task("sniah/2/65536")
    three = get_benchmark_task("sniah/3/65536")

    check((one.haystack, one.value) == ("noise", "number"),
          "S-NIAH-1: noise haystack, numeric needle")
    check((two.haystack, two.value) == ("essay", "number"),
          "S-NIAH-2: essay haystack, numeric needle")
    check((three.haystack, three.value) == ("essay", "uuid"),
          "S-NIAH-3: essay haystack, UUID needle")

    check(one.qualified_name == "niah_65536_d50",
          "S-NIAH-1 keeps the plain `niah` name, so the runs already measured "
          "under that name are cache hits rather than repeated GPU work")
    names = {one.qualified_name, two.qualified_name, three.qualified_name}
    check(len(names) == 3, f"and all three key distinctly {sorted(names)}")

    check(three.load(limit=1)[0].reference.count("-") == 4,
          "the UUID needle is a real UUID, so it cannot be guessed or "
          "approximated the way a 7-digit number sometimes can")
    check(one.load(limit=1)[0].reference.isdigit(), "variant 1's needle is numeric")

    uid = three.load(limit=1)[0].reference
    check(three.extract_prediction(f"The UUID is {uid}") == uid,
          "and the UUID parser recovers it from a sentence")
    check(three.extract_prediction("The UUID is 1234567") is None,
          "while a bare number is NOT accepted as a UUID answer")
    check(one.extract_prediction("nothing here") is None, "no false positives")


def test_the_uuid_budget_fits_a_uuid() -> None:
    """A generation budget too small to hold the answer scores 0% forever.

    This is a regression test for a measured failure, not a hypothetical: at
    the inherited 32-token budget the STOCK model scored 0.0% on S-NIAH-3 with
    100/100 unparsed, while every one of its generations began with the correct
    UUID. The reply is a sentence of preamble plus 36 characters of hex, and it
    simply did not fit. A benchmark that cannot be passed by the reference model
    measures the harness, not the model.
    """
    print("\n[s-niah-3] the budget is large enough for the answer to appear")
    from transformers import AutoTokenizer

    three = get_benchmark_task("sniah/3/65536")
    one = get_benchmark_task("sniah/1/65536")
    check(three.max_new_tokens > one.max_new_tokens,
          f"the UUID variant gets a bigger budget than the numeric one "
          f"({three.max_new_tokens} vs {one.max_new_tokens})")

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
    ex = three.load(limit=1)[0]
    # the shape the model actually produced, measured from a real run
    reply = (f"The special magic UUID for long-context mentioned in the text "
             f"is:\n\n**{ex.reference}**")
    used = len(tok(reply, add_special_tokens=False)["input_ids"])
    check(used <= three.max_new_tokens,
          f"a realistic full reply is {used} tokens, budget "
          f"{three.max_new_tokens}")
    check(used > one.max_new_tokens,
          f"and it would NOT have fitted the numeric budget of "
          f"{one.max_new_tokens} -- which is exactly what went wrong")
    check(three.extract_prediction(reply) == ex.reference,
          "the complete reply parses back to the gold UUID")
    truncated = reply[: len(reply) // 2]
    check(three.extract_prediction(truncated) is None,
          "and a truncated one parses to nothing -- so truncation shows up as "
          "unparsed, never as a wrong answer")


def test_the_suites_expand() -> None:
    print("\n[suite] the aliases name real tasks")
    short = expand_suite(["swa-paper-short"])
    check(short == ["mmlu/5", "arc/challenge", "arc/easy", "hellaswag", "piqa",
                    "winogrande"], f"swa-paper-short is the 6 reported tasks {short}")
    full = expand_suite(["validation-suite"])
    check(len(full) == 31, f"validation-suite expands to 31 tasks ({len(full)})")
    for name in full:
        try:
            get_benchmark_task(name)
        except Exception as exc:
            check(False, f"every suite member builds ({name})", repr(exc))
            return
    print(f"  ok   all {len(full)} members of validation-suite build")
    check(len({get_benchmark_task(n).qualified_name for n in full}) == len(full),
          "and every member has a distinct cache identity, so no two rows of "
          "the final table can share a result file")


def main() -> None:
    test_letter_parsing_is_robust()
    test_thinking_traces_are_not_scored_as_answers()
    test_the_gold_answers_are_right()
    test_mmlu_is_really_five_shot()
    test_sniah_variants_differ_in_the_way_ruler_says()
    test_the_uuid_budget_fits_a_uuid()
    test_the_suites_expand()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} failure(s):")
        for f in FAILURES:
            print(f"  - {f}")
        _sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
