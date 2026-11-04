#!/usr/bin/env python
"""CPU-only checks for the window encoding, run filenames and BABILong metric.

None of these need a GPU, and all of them decide what the expensive runs *mean*,
so they run before any search is launched.

`test_run_filenames_separate_measurements` is the regression test for a real
bug: `vector_run_filename` once omitted `num_sinks`, so a plain-SWA run and a
prefix+SWA run of the same vector collided in the cache. The symptom was not
wrong numbers, it was *identical* numbers across two arms that should differ --
which is why it survived a night of experiments before being noticed. Do not
drop this test.

    python test_encoding_and_scoring.py
"""


from __future__ import annotations

# This file lives in tests/, so put the repo root on the path before importing
# anything from `swa_bench` or a root-level driver.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import sys

from swa_bench import encoding as enc
from swa_bench.tasks import compare_answers, get_task, preprocess_output
from swa_bench import results

FAILURES: list[str] = []


def check(condition: bool, description: str, detail: str = "") -> None:
    if condition:
        print(f"  ok   {description}")
    else:
        print(f"  FAIL {description}" + (f"\n       {detail}" if detail else ""))
        FAILURES.append(description)



# --------------------------------------------------------------------------- #
def test_encoding_vector() -> None:
    print("\n[encoding] window vector -> per-layer windows")
    full = [3, 7, 11, 15, 19, 23, 27, 31]
    baseline = enc.baseline_vector(8)
    check(
        enc.vector_windows(baseline, full) == {},
        "the baseline vector crops nothing, so no layer is patched",
    )
    check(enc.vector_bits(baseline) == "11111111", "baseline bits are all ones")
    vector = [16, 16, 16, 16, 16, 16, 8, 13]
    check(
        enc.vector_windows(vector, full) == {27: 256, 31: 8192},
        "only the sub-KMAX entries appear, mapped to 2**k",
        str(enc.vector_windows(vector, full)),
    )
    check(enc.vector_bits(vector) == "11111100", "bits mark the cropped layers")
    check(
        enc.vector_tag(vector) == "k16.16.16.16.16.16.8.13",
        "the tag is the candidate's filename identity",
    )
    for bad in ([16] * 7, [16] * 9, [17] * 8, [-1] * 8):
        try:
            enc.validate_vector(bad, 8)
        except ValueError:
            pass
        else:
            check(False, f"{bad} should have been rejected")
    print("  ok   malformed vectors are rejected")


def test_run_filenames_separate_measurements() -> None:
    """Anything that changes the result has to change the cache key."""
    print("\n[results] the cache key distinguishes different measurements")
    from swa_bench import results

    def name(**kwargs):
        base = dict(
            task="babilong_qa1_64k",
            split="qa1",
            num_examples=100,
            offset=0,
            vector_tag="k16.16.16.16.16.16.16.16",
            thinking=True,
            decode="greedy",
            max_new_tokens=32768,
        )
        base.update(kwargs)
        return results.vector_run_filename(**base)

    check(
        name() != name(max_new_tokens=4096),
        "two generation budgets are two different runs -- on a task where the "
        "model does not stop on its own, the budget is the accuracy",
    )
    check(name() != name(offset=100), "the held-out slice cannot hit the search cache")
    check(
        name() != name(vector_tag="k16.16.16.16.16.16.16.13"),
        "two window vectors are two different runs",
    )
    check(name() != name(thinking=False), "thinking on/off are different runs")
    check(
        name() != name(num_sinks=182),
        "approach 2 and approach 3 are different runs -- omitting this served "
        "one approach's result for the other's request, and the symptom was an "
        "IDENTICAL number rather than a wrong one",
    )
    check(
        name(num_sinks=4) != name(num_sinks=182),
        "a 4-token StreamingLLM sink and a 182-token instruction prefix differ",
    )
    check(
        name(num_sinks=182) != name(num_sinks=182, prefix_from_prompt=True),
        "a fixed prefix and a per-prompt-capped one differ",
    )
    check(name() == name(), "and the same configuration is one cache entry")


# --------------------------------------------------------------------------- #
QA1 = get_task("babilong/qa1/64k")
THINK = "<think>Let me look. The hallway is mentioned. Maybe the kitchen.</think>"


def score(
    output: str,
    target: str = "hallway",
    question: str = "Where is John?",
    thinking: bool = True,
):
    from swa_bench.tasks import Example

    return QA1.score(
        Example(id="t", question=question, reference=target), output, thinking=thinking
    )


def test_babilong_scoring() -> None:
    print("\n[babilong] the official metric, and the thinking-model wrapper")

    good = score(f"{THINK} The most recent location of John is hallway.")
    check(good.correct, "a correctly formatted answer after a closed trace")
    check(good.prediction == "hallway", f"prediction is 'hallway' (got {good.prediction!r})")
    check(good.extra["lenient_correct"], "lenient metric agrees")

    wrong = score(f"{THINK} The most recent location of John is kitchen.")
    check(not wrong.correct, "a wrong label is wrong")
    check(wrong.prediction == "kitchen", "the wrong label is still recorded")
    check(
        not wrong.extra["lenient_correct"],
        "lenient metric does not see the gold label",
    )

    ambiguous = score(f"{THINK} John was in the kitchen, then the hallway.")
    check(
        not ambiguous.correct,
        "two labels in the answer is a miss, per upstream's 'only prediction' rule",
    )
    check(
        ambiguous.extra["lenient_correct"],
        "but the lenient metric does see the gold label -- this is the pair that "
        "separates a formatting failure from a retrieval failure",
    )

    # The reasoning trace must not be scored: this trace names the gold label
    # and the answer names a different one.
    trace_only = score(
        "<think>It must be the hallway.</think> The most recent location of John "
        "is kitchen."
    )
    check(not trace_only.correct, "a gold label inside <think> earns nothing")

    unfinished = score("Hmm, the hallway, or maybe the hallway again")
    check(
        not unfinished.correct and unfinished.prediction is None,
        "an unclosed trace scores as no answer, not as a lucky hit",
    )
    check(
        not unfinished.extra["lenient_correct"],
        "and the lenient metric does not rescue it either",
    )

    collapsed = score(f"{THINK} ????????? aaaaaaaaaaaa")
    check(
        collapsed.prediction is None and not collapsed.correct,
        "a collapsed generation names no label at all",
    )

    no_think = score("The most recent location of John is hallway.", thinking=False)
    check(no_think.correct, "with thinking off, the whole reply is the answer")

    first_sentence = score(
        f"{THINK} The most recent location of John is hallway. Earlier he was in "
        f"the kitchen."
    )
    check(
        first_sentence.correct,
        "upstream's first-sentence rule ignores labels after the first '.'",
    )


def test_unclosed_trace_needs_the_thinking_flag() -> None:
    """The generation carries no <think> tag, so the flag is the only evidence.

    Qwen3.5's chat template opens the trace in the prompt, which is how a
    truncated reasoning trace came to be scored as an answer in the first smoke
    run: it looks exactly like a plain reply. These are the two readings of one
    identical string.
    """
    print("\n[babilong] an unfinished trace is only detectable via the flag")
    trace = (
        "Thinking Process:\n\n1. Analyze the request. John moved to the hallway "
        "at some point, so the answer is probably hallway"
    )
    as_thinking = score(trace, thinking=True)
    check(
        as_thinking.prediction is None and not as_thinking.correct,
        "with thinking on, an unclosed trace is an unanswered question",
    )
    check(
        not as_thinking.extra["lenient_correct"],
        "and the lenient metric does not credit the gold label inside it either",
    )
    as_answer = score(trace, thinking=False)
    check(
        as_answer.extra["lenient_correct"],
        "the same string with thinking off is a reply, and is read as one",
    )

    closed = score(
        "Thinking Process: maybe kitchen</think>The most recent location of John "
        "is hallway.",
        thinking=True,
    )
    check(
        closed.correct,
        "a trace that closed before the limit is scored on what follows it",
    )


def test_question_labels_are_excluded() -> None:
    """Upstream's rule: a label named in the question can never be the target."""
    print("\n[babilong] labels mentioned in the question are excluded")
    qa5 = get_task("babilong/qa5/64k")
    check(
        compare_answers(
            target="milk",
            output="Fred gave the milk to Bill.",
            question="Who gave the milk to Bill?",
            task_labels=qa5.labels,
        )
        is False,
        "an answer that only echoes the question's labels is not a prediction",
    )
    check(
        compare_answers(
            target="fred",
            output="Fred.",
            question="Who gave the milk to Bill?",
            task_labels=qa5.labels,
        )
        is True,
        "the one label that is not in the question is the prediction",
    )


def test_preprocess_is_upstream() -> None:
    print("\n[babilong] preprocess_output is upstream's, quirk included")
    check(
        preprocess_output("HALLWAY. kitchen") == "hallway",
        "lowercased, first sentence only",
    )
    check(
        preprocess_output("hallway <example>kitchen</example>") == "hallway ",
        "generated examples are cut off",
    )
    check(
        preprocess_output("hallway Question: where") == "hallway question: where",
        "the upstream split('Question') never fires on lowercased text -- "
        "reproduced deliberately",
    )


# --------------------------------------------------------------------------- #


def test_snapkv_budget_separates_runs() -> None:
    """Approach 4 must not share a cache entry with approach 3.

    Same vector, same window, same key count -- only the *placement* of the
    retained keys differs. That is precisely the shape of failure this project
    has already paid for once (`num_sinks` omitted from the name), and it does
    not look like a bug: it looks like "SnapKV made no difference".
    """
    print("\n[filename] a SnapKV run keys differently from its approach-3 twin")
    base = dict(task="sniah3", split="synthetic", num_examples=300, offset=0,
                vector_tag="k11.16.16.8.16.16.16.8", thinking=False,
                decode="greedy", max_new_tokens=96, num_sinks=256)
    a3 = results.vector_run_filename(**base)
    a4 = results.vector_run_filename(**base, snapkv_budget=2048)
    check(a3 != a4, "the two differ", f"both are {a3}")
    check("snap2048" in a4 and "snap" not in a3,
          "and the budget is what distinguishes them")
    check(a4 != results.vector_run_filename(**base, snapkv_budget=4096),
          "two SnapKV budgets also differ from each other")
    check(a3 == results.vector_run_filename(**base, snapkv_budget=0),
          "budget 0 keeps the original name, so existing results stay valid")


def main() -> None:
    test_encoding_vector()
    test_run_filenames_separate_measurements()
    test_snapkv_budget_separates_runs()
    test_babilong_scoring()
    test_unclosed_trace_needs_the_thinking_flag()
    test_question_labels_are_excluded()
    test_preprocess_is_upstream()

    print()
    if FAILURES:
        print(f"{len(FAILURES)} failure(s):")
        for failure in FAILURES:
            print(f"  - {failure}")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
