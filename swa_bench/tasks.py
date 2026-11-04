"""Benchmark tasks.

To add a dataset, subclass `Task`, implement the three hooks, and register it in
`TASKS`. Nothing else in the pipeline needs to change.
"""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from swa_bench import babilong_prompts


@dataclass
class Example:
    id: str
    question: str
    reference: str  # gold answer, already normalised for comparison
    # Long-context tasks carry the haystack separately from the question: a
    # BABILong 64k context is ~250 kB, so it goes into the prompt but never into
    # a run record (100 records would otherwise weigh 25 MB per run file).
    context: str = ""


@dataclass
class Score:
    """The outcome of scoring one generation."""

    prediction: str | None
    correct: bool
    # Secondary metrics, merged into the run metrics as `mean_<key>`. Used to
    # tell a scoring failure apart from a real accuracy drop.
    extra: dict = field(default_factory=dict)


class Task(ABC):
    name: str
    default_split: str = "test"

    @property
    def qualified_name(self) -> str:
        """Identity used in run filenames and cache keys.

        Defaults to `name`. A task that is *parameterised* -- BABILong by
        subtask and length, NIAH by length and depth, MMLU by shot count --
        must override this so two of its configurations cannot share a cache
        entry. Getting that wrong does not produce a wrong number, it produces
        an identical one, which is much harder to notice.
        """
        return self.name

    @abstractmethod
    def load(
        self, split: str, limit: int | None = None, offset: int = 0
    ) -> list[Example]:
        """Return `limit` examples starting at `offset`.

        `offset` is what keeps the window search and its held-out validation on
        disjoint samples of the same split.
        """

    @abstractmethod
    def build_messages(self, example: Example) -> list[dict]:
        """Chat messages for one example (fed to the model's chat template)."""

    @abstractmethod
    def extract_prediction(self, output: str) -> str | None:
        """Pull the final answer out of a generation, or None if not found."""

    def is_correct(self, prediction: str | None, reference: str) -> bool:
        return prediction is not None and prediction == reference

    def score(self, example: Example, output: str, thinking: bool = False) -> Score:
        """Score one generation. Override when the metric needs the example.

        BABILong's official metric has to know which answer labels appear in the
        *question* (they can never be the target), which `is_correct` cannot see,
        and whether the run was a thinking run, which the generation itself does
        not reveal -- see `BABILong.answer_text`.
        """
        prediction = self.extract_prediction(output)
        return Score(prediction, self.is_correct(prediction, example.reference))


# --------------------------------------------------------------------------- #
# Helpers shared by maths-style tasks
# --------------------------------------------------------------------------- #

_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def strip_thinking(output: str) -> str:
    """Drop the `<think>...</think>` block; only the final answer is scored."""
    return output.rsplit("</think>", 1)[-1] if "</think>" in output else output


def last_boxed(text: str) -> str | None:
    r"""Content of the last \boxed{...}, brace-matched so nesting survives."""
    start = text.rfind(r"\boxed{")
    if start == -1:
        return None
    depth = 0
    for i in range(start + len(r"\boxed{") - 1, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + len(r"\boxed{") : i]
    return None


def normalise_number(text: str) -> str | None:
    """Canonical form of a numeric answer: '1,200.0' and '$1200' -> '1200'."""
    match = None
    for match in _NUMBER.finditer(text):  # keep the last number found
        pass
    if match is None:
        return None
    value = match.group().replace(",", "").rstrip(".")
    try:
        number = float(value)
    except ValueError:
        return None
    if not math.isfinite(number):
        # A hard-cropped model degenerates into digit runs ('9999...', 400 chars)
        # or things like '1e999', both of which float() rounds to inf. There is no
        # canonical form for that and it can never match a GSM8K reference, so it
        # counts as an unparseable answer rather than crashing the whole run.
        return None
    return str(int(number)) if number == int(number) else str(number)


# --------------------------------------------------------------------------- #
# GSM8K
# --------------------------------------------------------------------------- #

GSM8K_INSTRUCTION = (
    "Please reason step by step, and put your final numeric answer inside "
    r"\boxed{}."
)


class GSM8K(Task):
    name = "gsm8k"

    def load(
        self, split: str = "test", limit: int | None = None, offset: int = 0
    ) -> list[Example]:
        from datasets import load_dataset

        data = load_dataset("openai/gsm8k", "main", split=split)
        stop = len(data) if limit is None else min(offset + limit, len(data))
        data = data.select(range(offset, stop))

        examples = []
        for i, row in enumerate(data, start=offset):
            gold = normalise_number(row["answer"].split("####")[-1])
            examples.append(
                Example(id=f"{split}-{i}", question=row["question"], reference=gold)
            )
        return examples

    def build_messages(self, example: Example) -> list[dict]:
        return [
            {"role": "user", "content": f"{example.question}\n\n{GSM8K_INSTRUCTION}"}
        ]

    def extract_prediction(self, output: str) -> str | None:
        answer = strip_thinking(output)
        boxed = last_boxed(answer)
        # Fall back to the last number in the reply when the model ignores the
        # \boxed{} instruction (common once attention is cropped hard).
        return normalise_number(boxed if boxed is not None else answer)


# --------------------------------------------------------------------------- #
# BABILong
# --------------------------------------------------------------------------- #
#
# A bAbI reasoning task whose supporting facts are hidden inside a long
# PG19-derived haystack. One dataset config per context length, one split per
# sub-task, so `babilong/qa1/64k` is a (sub-task, length) pair.
#
# Scoring is the reference implementation's, reproduced in `compare_answers`
# below: the answer vocabulary of each sub-task is a closed set of labels, and a
# generation is correct when exactly one label survives filtering and it is the
# target. Two deliberate fidelity choices:
#
#   * `preprocess_output` is copied verbatim, including its `split('Question')`
#     on already-lowercased text (which therefore never fires). Reproducing
#     upstream's behaviour matters more here than fixing it, because the number
#     this produces is meant to sit next to published BABILong numbers.
#   * A thinking model has to be handled *before* upstream's "first sentence
#     only" rule, or the first sentence of the reasoning trace gets scored
#     instead of the answer. `strip_thinking` runs first.


def preprocess_output(output: str) -> str:
    """Verbatim from babilong/metrics.py."""
    output = output.lower()
    # take only the first sentence from output
    output = output.split('.')[0]
    # filter responses when model tries to generate examples
    output = output.split('<context>')[0]
    output = output.split('<example>')[0]
    output = output.split('Question')[0]
    return output


def compare_answers(
    target: str, output: str, question: str, task_labels: list[str]
) -> bool:
    """Verbatim from babilong/metrics.py."""
    output = preprocess_output(output)
    target = target.lower()
    task_labels = {label.lower() for label in task_labels}

    # extract labels that were mentioned in the question
    labels_in_question = {label for label in task_labels if label in question.lower()}
    # extract labels that were mentioned in the model output
    labels_in_output = {label for label in task_labels if label in output}
    # filter labels in the output to exclude mentioned in the question
    # mentions in questions are never targets
    labels_in_output = labels_in_output - labels_in_question

    # check if the target is the only prediction
    if ',' in target and len(target) > 3:
        # if target contains multiple subtargets in qa8
        subtargets = target.split(',')
        num_subtargets = len(subtargets)
        if all([t in labels_in_output for t in subtargets]) and len(labels_in_output) == num_subtargets:
            return True
    else:
        if target in labels_in_output and len(labels_in_output) == 1:
            return True

    return False


class BABILong(Task):
    """One (sub-task, context-length) point of BABILong.

    `RMT-team/babilong-1k-samples` carries 1000 samples per point for qa1-qa5 up
    to 128k, which is what lets the window search and its held-out validation
    read from disjoint slices of the same distribution.
    """

    name = "babilong"
    REPO = "RMT-team/babilong-1k-samples"
    LENGTHS = ("0k", "1k", "2k", "4k", "8k", "16k", "32k", "64k", "128k")

    def __init__(self, subtask: str = "qa1", length: str = "64k") -> None:
        if subtask not in babilong_prompts.DEFAULT_PROMPTS:
            raise KeyError(
                f"No prompt template for {subtask!r}; "
                f"have {sorted(babilong_prompts.DEFAULT_PROMPTS)}"
            )
        if length not in self.LENGTHS:
            raise KeyError(f"Unknown length {length!r}; have {list(self.LENGTHS)}")
        self.subtask = subtask
        self.length = length
        self.default_split = subtask
        self.labels = babilong_prompts.TASK_LABELS[subtask]
        self.prompt = babilong_prompts.DEFAULT_PROMPTS[subtask]

    @property
    def qualified_name(self) -> str:
        return f"{self.name}_{self.subtask}_{self.length}"

    def load(
        self, split: str | None = None, limit: int | None = None, offset: int = 0
    ) -> list[Example]:  # noqa: D102 - see Task.load
        from datasets import load_dataset

        split = split or self.subtask
        data = load_dataset(self.REPO, self.length, split=split)
        stop = len(data) if limit is None else min(offset + limit, len(data))
        if offset >= len(data):
            raise ValueError(
                f"offset {offset} is past the end of {self.REPO}/{self.length}/"
                f"{split} ({len(data)} samples)"
            )
        indices = range(offset, stop)

        return [
            Example(
                id=f"{split}-{self.length}-{i}",
                question=data[i]["question"].strip(),
                reference=data[i]["target"].strip(),
                context=data[i]["input"],
            )
            for i in indices
        ]

    def build_messages(self, example: Example) -> list[dict]:
        content = babilong_prompts.DEFAULT_TEMPLATE.format(
            instruction=self.prompt["instruction"],
            examples=self.prompt["examples"],
            post_prompt=self.prompt["post_prompt"],
            context=example.context,
            question=example.question,
        )
        return [{"role": "user", "content": content}]

    @staticmethod
    def answer_text(output: str, thinking: bool) -> str | None:
        """The answer part of a generation, or None if there is no answer yet.

        `thinking` has to be passed in because the generation cannot be asked.
        Qwen3.5's chat template opens the trace in the *prompt*: with
        `enable_thinking=True` the prompt ends `<think>\n`, and with it False the
        prompt ends with an already-closed empty block. Either way the generated
        text carries neither tag, so "is this a reasoning trace or an answer?"
        is not decidable from the text alone.

        With thinking on, the only evidence that an answer was reached is a
        `</think>` in the generation. A run that hits the token limit mid-trace
        has none, and there is no answer to score. That distinction matters:
        handing an unfinished trace to upstream's "first sentence only" rule
        scores the first sentence of the *reasoning*, so a cropped configuration
        that rambles until it is cut off would collect credit for happening to
        say "kitchen" while thinking. Those are unanswered, not correct.
        (`metrics.num_truncated` counts them.)
        """
        if "</think>" in output:
            return output.rsplit("</think>", 1)[-1]
        return None if thinking else output

    def extract_prediction(self, output: str, thinking: bool = False) -> str | None:
        """The labels the answer names, once the question's own labels are out.

        Returned as a string for the run record; `score` is what decides
        correctness. `None` means the model named no label at all, which is the
        signature of a generation that fell apart rather than a wrong answer.
        """
        answer = self.answer_text(output, thinking)
        if answer is None:
            return None
        answer = preprocess_output(answer)
        named = sorted(
            label.lower()
            for label in self.labels
            if label.lower() in answer
        )
        return ",".join(named) if named else None

    def score(self, example: Example, output: str, thinking: bool = False) -> Score:
        answer = self.answer_text(output, thinking)
        if answer is None:
            return Score(
                prediction=None, correct=False, extra={"lenient_correct": False}
            )
        correct = compare_answers(
            target=example.reference,
            output=answer,
            question=example.question,
            task_labels=self.labels,
        )
        # Lenient companion metric: is the gold label anywhere in the (thinking-
        # stripped) reply at all? A configuration that scores 0 on the official
        # metric but well here has a formatting problem, not a retrieval one --
        # worth distinguishing before blaming the attention window.
        lenient = example.reference.lower() in answer.lower()
        return Score(
            prediction=self.extract_prediction(output, thinking),
            correct=correct,
            extra={"lenient_correct": lenient},
        )


TASKS: dict[str, type[Task]] = {GSM8K.name: GSM8K}


def get_task(name: str) -> Task:
    """Build a task from its name.

    Parameterised tasks are addressed with slashes: `babilong/qa1/64k`. Bare
    `babilong` means the default point used by the window search, qa1 at 64k.
    """
    head, _, rest = name.partition("/")
    if head == BABILong.name:
        parts = [part for part in rest.split("/") if part]
        return BABILong(*parts)
    if head not in TASKS or rest:
        raise KeyError(
            f"Unknown task {name!r}. Available: {sorted(TASKS) + ['babilong/<qaN>/<len>']}"
        )
    return TASKS[head]()
