"""The benchmark suite the final configuration is evaluated on.

Phase 2 finds a per-layer window vector against one dataset (BABILong qa1 at
64k). This module is what tests whether that vector survives contact with
anything else, which is the only way to tell a real result from an overfit to
100 samples of one task.

What the literature evaluates, and what is here:

  * `LongBench` -- the benchmark every training-free KV-cache paper reports
    (H2O, SnapKV, PyramidKV, Ada-KV and their 2025 successors all use it).
    16 English subtasks, upstream prompts and upstream metrics.
  * `NIAH` -- single needle-in-a-haystack, RULER's S-NIAH-1 construction.
    Synthetic and self-contained, so it runs at *any* context length, including
    the 64k the window vector was tuned at, and it takes needle depth as a
    parameter. That makes it the one benchmark here that can answer directly
    what a window of 2**k costs at a given retrieval depth.
  * BABILong at other sub-tasks and lengths, and GSM8K -- already in `tasks.py`,
    reachable through `get_benchmark_task`.

`swa_bench.tasks` is deliberately untouched: these classes subclass its `Task`
and register separately, so the search running against `tasks.py` is not
disturbed by work on the evaluation suite.
"""

from __future__ import annotations

import hashlib
import random
import re
import itertools
import uuid
from dataclasses import dataclass, field

from swa_bench import longbench_config, longbench_metrics
from swa_bench.tasks import Example, Score, Task, get_task, strip_thinking



def chat_template(tokenizer, messages, **kwargs) -> str:
    """`tokenizer.apply_chat_template`, plus: for harmony-format models (gpt-oss) with
    thinking off, open the assistant turn in the `final` channel, so the model answers
    directly instead of spending the short answer budget on its `analysis` channel."""
    text = tokenizer.apply_chat_template(messages, **kwargs)
    if (not kwargs.get("enable_thinking", True) and kwargs.get("add_generation_prompt")
            and "<|channel|>" in (getattr(tokenizer, "chat_template", None) or "")):
        text += "<|channel|>final<|message|>"
    return text

@dataclass
class BenchExample(Example):
    """An `Example` that keeps the dataset row, for template-driven prompts.

    LongBench's prompt templates interpolate arbitrary fields of the row
    (`{context}`, `{input}`, and for some subtasks others), and its metrics need
    the full answer list and the class vocabulary, so the row travels with the
    example rather than being flattened into question/reference.
    """

    row: dict = field(default_factory=dict)
    answers: list = field(default_factory=list)
    all_classes: list | None = None


def render_prompts(
    task: Task, examples: list[Example], model: str, enable_thinking: bool
) -> list[str]:
    """Render examples to prompt strings, honouring the task's own convention.

    Most tasks are chat tasks and go through the model's chat template. A task
    that defines `render_prompt` renders itself instead -- which is what
    LongBench needs, because six of its subtasks are scored *without* a chat
    template and all of them need middle-truncation done in token space.
    """
    if not hasattr(task, "render_prompt"):
        from swa_bench.engine import build_prompt_texts

        return build_prompt_texts(
            model, [task.build_messages(e) for e in examples], enable_thinking
        )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    return [task.render_prompt(e, tokenizer, enable_thinking) for e in examples]


# --------------------------------------------------------------------------- #
# LongBench
# --------------------------------------------------------------------------- #


class LongBench(Task):
    """One LongBench subtask, run and scored the way upstream runs and scores it.

    Three upstream behaviours are reproduced exactly, because each one moves the
    score:

      * **Middle truncation.** An over-long prompt keeps its first
        `max_length // 2` and last `max_length // 2` tokens. Upstream's comment
        gives the reason: the instructions live at both ends.
      * **No chat template on six subtasks** (`trec`, `triviaqa`, `samsum`,
        `lsht`, `lcc`, `repobench-p`). They are few-shot or code-completion
        prompts, and upstream notes chat models score better without one.
      * **First line only** when scoring `trec`, `triviaqa`, `samsum`, `lsht`.

    The metric is whatever `longbench_config.METRIC` assigns, scored against
    every reference answer with the best taken -- also upstream's rule.
    """

    name = "longbench"
    REPO = "THUDM/LongBench"
    # Upstream: "chat models are better off without build prompts on these tasks"
    NO_CHAT_TEMPLATE = {"trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"}
    # Upstream `scorer`: these are scored on the first line of the reply only.
    FIRST_LINE_ONLY = {"trec", "triviaqa", "samsum", "lsht"}
    # The prompt budget published setups use for a 32k-context model.
    DEFAULT_MAX_LENGTH = 31500

    def __init__(self, subtask: str, max_length: int | None = None) -> None:
        if subtask not in longbench_config.PROMPTS:
            raise KeyError(
                f"Unknown LongBench subtask {subtask!r}; "
                f"have {longbench_config.ENGLISH_SUBTASKS}"
            )
        self.subtask = subtask
        self.max_length = max_length or self.DEFAULT_MAX_LENGTH
        self.template = longbench_config.PROMPTS[subtask]
        self.max_new_tokens = longbench_config.MAX_NEW_TOKENS[subtask]
        self.metric_name = longbench_config.METRIC[subtask]
        self.metric = getattr(longbench_metrics, self.metric_name)
        self.default_split = "test"

    @property
    def qualified_name(self) -> str:
        return f"{self.name}_{self.subtask}"

    def _rows(self) -> list[dict]:
        """The subtask's rows, read straight out of the official `data.zip`.

        Not via `load_dataset`: the LongBench repo ships a loading script, which
        `datasets` 5.x refuses to run ("Dataset scripts are no longer
        supported"). The zip is the same data the script would have unpacked, and
        reading it directly avoids depending on a third-party re-upload whose
        contents cannot be checked against upstream.
        """
        import json
        import zipfile

        from huggingface_hub import hf_hub_download

        archive = hf_hub_download(self.REPO, "data.zip", repo_type="dataset")
        with zipfile.ZipFile(archive) as bundle:
            with bundle.open(f"data/{self.subtask}.jsonl") as handle:
                return [json.loads(line) for line in handle]

    def load(
        self, split: str | None = None, limit: int | None = None, offset: int = 0
    ) -> list[Example]:
        data = self._rows()
        stop = len(data) if limit is None else min(offset + limit, len(data))
        if offset >= len(data):
            raise ValueError(
                f"offset {offset} is past the end of {self.REPO}/{self.subtask} "
                f"({len(data)} samples)"
            )

        examples = []
        for i in range(offset, stop):
            row = dict(data[i])
            answers = list(row.get("answers") or [])
            examples.append(
                BenchExample(
                    id=f"{self.subtask}-{i}",
                    question=row.get("input", ""),
                    # The record keeps a readable reference; scoring uses the list.
                    reference=" | ".join(answers),
                    row=row,
                    answers=answers,
                    all_classes=row.get("all_classes"),
                )
            )
        return examples

    def build_messages(self, example: Example) -> list[dict]:
        return [{"role": "user", "content": self.template.format(**example.row)}]

    def render_prompt(self, example: Example, tokenizer, enable_thinking: bool) -> str:
        prompt = self.template.format(**example.row)
        token_ids = tokenizer(prompt, truncation=False)["input_ids"]
        if len(token_ids) > self.max_length:
            half = self.max_length // 2
            prompt = tokenizer.decode(
                token_ids[:half], skip_special_tokens=True
            ) + tokenizer.decode(token_ids[-half:], skip_special_tokens=True)
        # LongBench runs its few-shot / code-completion subtasks as raw completions. A
        # harmony-format model (gpt-oss) given raw text starts reasoning in prose instead
        # of continuing the pattern, so it gets the chat template and the final channel.
        harmony = "<|channel|>" in (getattr(tokenizer, "chat_template", None) or "")
        if self.subtask in self.NO_CHAT_TEMPLATE and not harmony:
            return prompt
        return chat_template(tokenizer, 
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

    def extract_prediction(self, output: str) -> str | None:
        return output or None

    def score(self, example: Example, output: str, thinking: bool = False) -> Score:
        answer = strip_thinking(output)
        if thinking and "</think>" not in output:
            # No answer was reached; see BABILong.answer_text for the reasoning.
            return Score(prediction=None, correct=False, extra={"score": 0.0})
        if self.subtask in self.FIRST_LINE_ONLY:
            answer = answer.lstrip("\n").split("\n")[0]
        value = 0.0
        for reference in example.answers:
            value = max(
                value,
                self.metric(answer, reference, all_classes=example.all_classes),
            )
        return Score(
            prediction=answer.strip()[:500] or None,
            # Continuous metrics have no notion of "correct"; exact credit only.
            correct=value >= 1.0,
            extra={"score": value},
        )


# --------------------------------------------------------------------------- #
# Needle in a haystack (RULER S-NIAH-1)
# --------------------------------------------------------------------------- #

# RULER's noise haystack sentence and needle template, so the construction is a
# known one rather than an invention of this project.
NOISE_SENTENCE = "The quick brown fox jumps over the lazy dog. "
UUID_NEEDLE_TEMPLATE = "One of the special magic UUIDs for {key} is: {value}."
UUID_QUESTION = "What is the special magic UUID for {key} mentioned in the provided text?"

# RULER builds its S-NIAH-2/3 haystacks from Paul Graham's essays rather than
# repeated filler, and the distinction matters: a repeated sentence is trivially
# compressible, so a model can locate an anomalous needle in it without really
# retrieving. Real prose removes that shortcut.
_ESSAY_CACHE: dict[int, str] = {}


def _essay_corpus(min_tokens: int) -> str:
    """Paul Graham's essays, concatenated to comfortably exceed `min_tokens`."""
    if min_tokens in _ESSAY_CACHE:
        return _ESSAY_CACHE[min_tokens]
    from datasets import load_dataset

    rows = load_dataset("sgoel9/paul_graham_essays", split="train")
    # Deterministic order, so the haystack is identical across runs and arms.
    texts = [t.strip() for t in rows["text"] if t and len(t.strip()) > 500]
    need = min_tokens * 6            # ~4 chars/token, with generous headroom
    parts, size = [], 0
    for text in itertools.cycle(texts):
        parts.append(text)
        size += len(text) + 2
        if size >= need:
            break
    _ESSAY_CACHE[min_tokens] = "\n\n".join(parts)
    return _ESSAY_CACHE[min_tokens]
NEEDLE_TEMPLATE = "One of the special magic numbers for {key} is: {value}."
NIAH_QUESTION = "What is the special magic number for {key} mentioned in the provided text?"
NIAH_INSTRUCTION = (
    "Some special magic numbers are hidden within the following text. Make sure "
    "to memorize it. I will quiz you about the number afterwards."
)
NIAH_KEYS = [
    "long-context", "attention-window", "sliding-band", "sink-token",
    "kv-cache", "prefill-stage", "decode-step", "layer-index",
    "hidden-state", "token-budget", "context-length", "retrieval-depth",
]


class NIAH(Task):
    """Single needle in a haystack, at a chosen context length and depth.

    Synthetic and self-contained -- no dataset download -- which is what makes it
    the right instrument for this study: it runs at exactly the 64k the window
    vector was tuned at, and `depth` places the needle at a known fraction of
    the way through the context. A sliding window of `2**k` tokens can only see
    the last `2**k` of the prompt, so the depth at which accuracy collapses is a
    direct readout of the effective window, rather than something inferred from
    an aggregate score.

    Addressed as `niah/<tokens>/<depth-percent>`, e.g. `niah/65536/50`.
    """

    name = "niah"
    # A numeric needle is 7 digits; the model prefaces its reply with a sentence
    # ("The special magic number for <key> mentioned in the text is:\n\n**"),
    # which fits in 32 tokens along with the answer.
    #
    # A UUID does NOT fit. It is 36 characters of hex and hyphens, which the
    # tokenizer splits into ~20 pieces, and the same preamble comes first. At 32
    # tokens the reply is cut mid-UUID, the 8-4-4-4-12 pattern never matches, and
    # the task scores 0.0% with 100/100 unparsed -- for the STOCK model, which is
    # in fact retrieving the needle perfectly. Measured, not guessed: every
    # truncated generation began with the correct UUID prefix.
    _MAX_NEW_TOKENS = {"number": 32, "uuid": 96}

    @property
    def max_new_tokens(self) -> int:
        return self._MAX_NEW_TOKENS[self.value]

    def __init__(self, length: int | str = 65536, depth: int | str = 50,
                 haystack: str = "noise", value: str = "number") -> None:
        self.length = int(length)
        self.depth = int(depth)
        if not 0 <= self.depth <= 100:
            raise ValueError(f"depth must be a percentage in [0, 100], got {self.depth}")
        if haystack not in {"noise", "essay"}:
            raise ValueError(f"haystack must be noise or essay, got {haystack}")
        if value not in {"number", "uuid"}:
            raise ValueError(f"value must be number or uuid, got {value}")
        self.haystack = haystack
        self.value = value
        self.default_split = "synthetic"
        self._noise = None

    @property
    def qualified_name(self) -> str:
        base = f"{self.name}_{self.length}_d{self.depth}"
        # The default (noise haystack, numeric needle) keeps its original name so
        # that runs measured before these options existed stay cache hits.
        if (self.haystack, self.value) != ("noise", "number"):
            base += f"_{self.haystack}_{self.value}"
        return base

    def load(
        self, split: str | None = None, limit: int | None = None, offset: int = 0
    ) -> list[Example]:
        count = 100 if limit is None else limit
        examples = []
        for i in range(offset, offset + count):
            # Deterministic per index, so a rerun is the same test and two
            # configurations are compared on identical prompts.
            rng = random.Random(hashlib.sha256(f"niah-{i}".encode()).digest())
            key = NIAH_KEYS[i % len(NIAH_KEYS)]
            if self.value == "uuid":
                value = str(uuid.UUID(int=rng.getrandbits(128), version=4))
                needle = UUID_NEEDLE_TEMPLATE.format(key=key, value=value)
                question = UUID_QUESTION.format(key=key)
            else:
                value = str(rng.randrange(1_000_000, 10_000_000))
                needle = NEEDLE_TEMPLATE.format(key=key, value=value)
                question = NIAH_QUESTION.format(key=key)
            examples.append(
                Example(
                    id=f"niah-{self.length}-d{self.depth}-{i}",
                    question=question,
                    reference=value,
                    context=needle,
                )
            )
        return examples

    def _haystack_tokens(self, tokenizer) -> list[int]:
        """The noise haystack, tokenised once and reused for every example.

        Cached because tokenising ~64k tokens of filler per example dominates
        prompt construction for a 100-example run. One model per run, so the
        cache does not need to be keyed on the tokenizer.
        """
        if self._noise is None:
            if self.haystack == "essay":
                text = _essay_corpus(self.length)
            else:
                text = NOISE_SENTENCE * max(1, self.length // 8)
            self._noise = tokenizer(text, add_special_tokens=False)["input_ids"]
        return self._noise

    def build_messages(self, example: Example) -> list[dict]:
        raise NotImplementedError("NIAH renders itself; see render_prompt")

    def render_prompt(self, example: Example, tokenizer, enable_thinking: bool) -> str:
        """Place the needle `depth`% of the way through a noise haystack.

        The split is done in *token* space so that `--length` means tokens, and
        so the needle's position is the fraction of the context it claims to be.
        """
        noise = self._haystack_tokens(tokenizer)
        needle = tokenizer(example.context, add_special_tokens=False)["input_ids"]
        budget = max(0, self.length - len(needle))
        if len(noise) < budget:
            raise RuntimeError(
                f"noise haystack is {len(noise)} tokens, need {budget}"
            )
        cut = int(budget * self.depth / 100)
        body = tokenizer.decode(noise[:cut]) + example.context + tokenizer.decode(
            noise[cut:budget]
        )
        cue = ("The special magic UUID for this key is:" if self.value == "uuid"
               else "The special magic number for this key is:")
        content = f"{NIAH_INSTRUCTION}\n\n{body}\n\n{example.question} {cue}"
        return chat_template(tokenizer, 
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

    def extract_prediction(self, output: str) -> str | None:
        import re

        answer = strip_thinking(output)
        if self.value == "uuid":
            found = re.findall(
                r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
                r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
                answer,
            )
            return found[0].lower() if found else None
        numbers = re.findall(r"\d{6,8}", answer)
        return numbers[0] if numbers else None

    def score(self, example: Example, output: str, thinking: bool = False) -> Score:
        if thinking and "</think>" not in output:
            return Score(prediction=None, correct=False, extra={"score": 0.0})
        prediction = self.extract_prediction(output)
        correct = prediction == example.reference
        # Lenient: the number appears anywhere in the reply, in any position.
        lenient = example.reference in strip_thinking(output)
        return Score(
            prediction=prediction,
            correct=correct,
            extra={"score": float(correct), "lenient_correct": lenient},
        )




# --------------------------------------------------------------------------- #
# RULER: multi-key needle, and variable tracking
# --------------------------------------------------------------------------- #
#
# S-NIAH-1 above asks the model to find one fact in noise, which a sliding window
# can sometimes do by luck: if the needle happens to fall inside the window, a
# tiny window succeeds. These two tasks remove that luck, and they are the reason
# they are here rather than for completeness:
#
#   * **Multi-key needle** plants distractor needles with different keys. A model
#     that retains only a tail of the context sees some needle and must decide
#     whether it is *the* needle. Guessing is now wrong rather than lucky.
#   * **Variable tracking** hides a chain of assignments (`VAR X1 = 12345`,
#     `VAR X2 = X1`, ...) spread through the context and asks for every variable
#     holding a value. The links are deliberately far apart, so no window shorter
#     than their span can answer it however lucky it gets. It is the task that
#     tells "this layer's attention is unnecessary" apart from "this task does
#     not need long-range attention".
#
# Both use RULER's `string_match_all` metric: the fraction of reference strings
# present in the reply. That is graded, not boolean, so it reports partial
# retrieval instead of collapsing it to a failure.

VT_INSTRUCTION = (
    "Memorize and track the chain(s) of variable assignment hidden in the "
    "following text."
)
VT_QUESTION = (
    "Find all variables that are assigned the value {value} in the text above."
)


def string_match_all(prediction: str, references: list[str]) -> float:
    """RULER's metric: the fraction of the reference strings that appear."""
    if not references:
        return 0.0
    lowered = prediction.lower()
    found = sum(1 for reference in references if reference.lower() in lowered)
    return found / len(references)


class MultiKeyNIAH(NIAH):
    """S-NIAH with distractor needles, i.e. RULER's multi-key variant.

    Addressed as `niah-multikey/<tokens>/<depth>/<needles>`; the extra needles
    are spread evenly through the context and only the queried key is correct.
    """

    name = "niah-multikey"

    def __init__(
        self,
        length: int | str = 65536,
        depth: int | str = 50,
        needles: int | str = 4,
    ) -> None:
        super().__init__(length, depth)
        self.needles = int(needles)
        if self.needles < 1:
            raise ValueError("need at least one needle")

    @property
    def qualified_name(self) -> str:
        return f"{self.name}_{self.length}_d{self.depth}_n{self.needles}"

    def load(
        self, split: str | None = None, limit: int | None = None, offset: int = 0
    ) -> list[Example]:
        count = 100 if limit is None else limit
        examples = []
        for i in range(offset, offset + count):
            rng = random.Random(hashlib.sha256(f"niah-multikey-{i}".encode()).digest())
            keys = rng.sample(NIAH_KEYS, min(self.needles, len(NIAH_KEYS)))
            values = [str(rng.randrange(1_000_000, 10_000_000)) for _ in keys]
            # The queried needle is the one placed at `depth`; the rest distract.
            examples.append(
                BenchExample(
                    id=f"{self.qualified_name}-{i}",
                    question=NIAH_QUESTION.format(key=keys[0]),
                    reference=values[0],
                    answers=[values[0]],
                    row={"keys": keys, "values": values},
                )
            )
        return examples

    def render_prompt(self, example: Example, tokenizer, enable_thinking: bool) -> str:
        noise = self._haystack_tokens(tokenizer)
        keys = example.row["keys"]
        values = example.row["values"]
        needles = [
            NEEDLE_TEMPLATE.format(key=key, value=value)
            for key, value in zip(keys, values)
        ]
        needle_tokens = sum(
            len(tokenizer(text, add_special_tokens=False)["input_ids"])
            for text in needles
        )
        budget = max(0, self.length - needle_tokens)
        if len(noise) < budget:
            raise RuntimeError(f"noise haystack too short: {len(noise)} < {budget}")

        # The queried needle goes at `depth`; distractors are spread evenly so
        # that a tail-only view is as likely to meet a distractor as the answer.
        positions = [int(budget * self.depth / 100)]
        for index in range(1, len(needles)):
            positions.append(int(budget * index / (len(needles) + 1)))
        order = sorted(range(len(needles)), key=lambda j: positions[j])

        body, cursor = "", 0
        for j in order:
            cut = max(cursor, positions[j])
            body += tokenizer.decode(noise[cursor:cut]) + needles[j]
            cursor = cut
        body += tokenizer.decode(noise[cursor:budget])

        content = (
            f"{NIAH_INSTRUCTION}\n\n{body}\n\n{example.question} "
            f"The special magic number for this key is:"
        )
        return chat_template(tokenizer, 
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )


class VariableTracking(Task):
    """RULER's variable tracking: a chain of assignments spread through noise.

    Addressed as `vt/<tokens>/<hops>`. The chain is `VAR X1 = <value>` followed
    by `hops - 1` copies of the form `VAR Xn = Xn-1`, placed at evenly spaced
    positions so the chain spans the whole context. Answering needs every link,
    so a window shorter than the span between the first and last link cannot
    succeed by luck -- which is exactly what makes this the control for a task
    like BABILong qa1 that a tiny window appears to survive.
    """

    name = "vt"
    max_new_tokens = 64

    def __init__(self, length: int | str = 65536, hops: int | str = 4) -> None:
        self.length = int(length)
        self.hops = int(hops)
        if self.hops < 1:
            raise ValueError("need at least one assignment")
        self.default_split = "synthetic"
        self._noise = None

    @property
    def qualified_name(self) -> str:
        return f"{self.name}_{self.length}_h{self.hops}"

    def load(
        self, split: str | None = None, limit: int | None = None, offset: int = 0
    ) -> list[Example]:
        count = 100 if limit is None else limit
        examples = []
        for i in range(offset, offset + count):
            rng = random.Random(hashlib.sha256(f"vt-{i}".encode()).digest())
            value = str(rng.randrange(10_000, 100_000))
            names = [f"X{rng.randrange(100, 1000)}{chr(65 + j)}" for j in range(self.hops)]
            examples.append(
                BenchExample(
                    id=f"{self.qualified_name}-{i}",
                    question=VT_QUESTION.format(value=value),
                    reference=" ".join(names),
                    answers=names,
                    row={"value": value, "names": names},
                )
            )
        return examples

    def _haystack(self, tokenizer) -> list[int]:
        if self._noise is None:
            self._noise = tokenizer(
                NOISE_SENTENCE * max(1, self.length // 8), add_special_tokens=False
            )["input_ids"]
        return self._noise

    def build_messages(self, example: Example) -> list[dict]:
        raise NotImplementedError("VariableTracking renders itself; see render_prompt")

    def render_prompt(self, example: Example, tokenizer, enable_thinking: bool) -> str:
        noise = self._haystack(tokenizer)
        names = example.row["names"]
        value = example.row["value"]
        links = [f"VAR {names[0]} = {value}."] + [
            f"VAR {names[j]} = {names[j - 1]}." for j in range(1, len(names))
        ]
        link_tokens = sum(
            len(tokenizer(text, add_special_tokens=False)["input_ids"])
            for text in links
        )
        budget = max(0, self.length - link_tokens)
        if len(noise) < budget:
            raise RuntimeError(f"noise haystack too short: {len(noise)} < {budget}")

        # Evenly spaced across the whole context, so the chain's span is the
        # context: no short window can hold all of it.
        body, cursor = "", 0
        for index, link in enumerate(links):
            cut = min(budget, int(budget * (index + 1) / (len(links) + 1)))
            cut = max(cursor, cut)
            body += tokenizer.decode(noise[cursor:cut]) + " " + link + " "
            cursor = cut
        body += tokenizer.decode(noise[cursor:budget])

        content = (
            f"{VT_INSTRUCTION}\n\n{body}\n\n{example.question} "
            f"Answer with the variable names only, separated by spaces."
        )
        return chat_template(tokenizer, 
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

    def extract_prediction(self, output: str) -> str | None:
        answer = strip_thinking(output).strip()
        return answer[:200] or None

    def score(self, example: Example, output: str, thinking: bool = False) -> Score:
        if thinking and "</think>" not in output:
            return Score(prediction=None, correct=False, extra={"score": 0.0})
        answer = strip_thinking(output)
        value = string_match_all(answer, example.answers)
        return Score(
            prediction=self.extract_prediction(output),
            correct=value >= 1.0,
            extra={"score": value},
        )


# --------------------------------------------------------------------------- #
# Approach 3: how many leading tokens are "the input"
# --------------------------------------------------------------------------- #
#
# The objectives describe approach 3 as plain SWA but "always keeping the input in
# attention". On a task whose prompt *is* the long context that phrase needs
# pinning down, because retaining the whole input would leave nothing windowed.
#
# What is actually worth retaining is everything before the long context begins:
# the task instruction, the worked examples and the output-format rule. On
# BABILong qa1 that measures **183 tokens** -- and the question itself sits at the
# *end* of the prompt, so it is inside any sliding window already and needs no
# sink. 183 tokens is under one 528-token KV block, which makes approach 3 nearly
# free: one block per cropped layer.
#
# This is also what makes approach 3 more than "StreamingLLM with a tuned
# constant": the retained span is a semantic boundary the task defines, not a
# number someone picked.


def context_offset(task: Task, prompt: str) -> int | None:
    """Character offset in `prompt` where the long context starts, or None.

    Each task knows the literal that introduces its context, so the boundary is
    found in the rendered prompt rather than assumed to be at a fixed position.
    """
    marker = None
    if isinstance(task, LongBench):
        # The template's own text before the {context} placeholder.
        head = task.template.split("{context}")[0]
        marker = head[-60:] if len(head) > 60 else head
    elif isinstance(task, VariableTracking):
        marker = VT_INSTRUCTION
    elif isinstance(task, NIAH):  # covers MultiKeyNIAH, which subclasses it
        marker = NIAH_INSTRUCTION
    elif getattr(task, "name", None) == "babilong":
        marker = "<context>"
    if not marker:
        return None
    position = prompt.find(marker)
    return position + len(marker) if position >= 0 else None


def measure_prefix_tokens(
    task: Task, prompts: list[str], model: str, quantile: float = 1.0
) -> int | None:
    """Tokens preceding the long context, over `prompts`.

    Returns the `quantile` of the per-prompt boundary (default: the maximum, so
    every prompt's instruction block is fully retained). A task with no
    identifiable context boundary returns None, and approach 3 is not defined
    for it.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    counts = []
    for prompt in prompts:
        offset = context_offset(task, prompt)
        if offset is None:
            return None
        counts.append(len(tokenizer(prompt[:offset], add_special_tokens=False)["input_ids"]))
    if not counts:
        return None
    counts.sort()
    index = min(len(counts) - 1, int(quantile * (len(counts) - 1)))
    return counts[index]


# --------------------------------------------------------------------------- #
# Dispatch
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Short-context general-capability benchmarks
# --------------------------------------------------------------------------- #
#
# MMLU (5-shot), ARC-Challenge, ARC-Easy, HellaSwag, PIQA, WinoGrande: the suite
# reported by "sliding-window beats linear attention". They answer a different
# question from BABILong, and it is worth being precise about which.
#
# **These are a no-regression check, not a test of the hypothesis.** Every
# cropped layer attends to `min(prompt_len, W + prefix)` keys, so a prompt
# shorter than `W + prefix` is covered *completely* and the cropped model is
# mathematically identical to the stock one -- not similar, identical. The
# prompts here are ~100-300 tokens (~500-1500 for MMLU 5-shot) against a
# 1024-token window plus a 256-token prefix, so for most of this suite the two
# arms run the same computation and any difference is kernel noise.
#
# That makes the suite valuable for exactly one thing: confirming that the
# configuration does not damage general capability. It cannot provide evidence
# *for* the hypothesis, because it cannot tell the arms apart. `run_final_eval`
# reports, per benchmark, what fraction of prompts are long enough to be
# affected, so a reader can see which rows carry information.
#
# Scoring: the model is shown lettered options and replies with a letter. That
# is the instruct-model convention, not lm-eval-harness's per-option
# loglikelihood, so absolute numbers are not comparable to published tables.
# Both arms use the identical protocol and identical prompts, so the *paired
# difference* -- which is the measurement here -- is unaffected.

_LETTERS = "ABCDEFGHIJ"

# "B", "b", "B.", "(B)", "**B**", "Answer: B", "The answer is B."
#
# Two deliberate restrictions, both to avoid *inventing* an answer.
#
# The parsed alphabet stops at **E**. Every task in this suite has at most 5
# options (ARC), so A-E loses nothing -- and it excludes the one letter that is
# also a common English word when capitalised: "I". Without that bound,
# "I don't know." parses as option I and "It depends" does too.
#
# Case sensitivity is uneven. Patterns that *anchor* -- the whole reply is one
# letter, or a letter followed by punctuation at the start -- are
# case-insensitive, since "b" and "b)" are unambiguous. The loose patterns stay
# uppercase-only, because a lowercase `\ba\b` matches the English article: "a
# cage full of bedding" would otherwise score as option A. A missed lowercase
# answer costs one unparsed example; a false positive silently fabricates one.
_LETTER_PATTERNS = [
    # "Answer: B", "the correct option is (B)"
    re.compile(r"(?:answer|option|choice)\s*(?:is|:)?\s*\**\(?([A-Ea-e])\)?\b", re.I),
    # the entire reply is a letter: "B", "b", "**B**", "B."
    re.compile(r"^\s*\**\(?([A-Ea-e])\)?\**\s*\.?\s*$", re.S),
    # a letter then punctuation, at the start: "B.", "b)", "(B):"
    re.compile(r"^\s*\**\(?([A-Ea-e])\)?\s*[\.\):]", re.S),
    # a letter then whitespace, at the start -- uppercase only
    re.compile(r"^\s*\**\(?([A-E])\)?\s", re.S),
    # anywhere in the reply -- uppercase only
    re.compile(r"\b([A-E])\b"),
]


def _render_options(options: list[str]) -> str:
    return "\n".join(f"{_LETTERS[i]}. {opt}" for i, opt in enumerate(options))


class MultipleChoice(Task):
    """Lettered multiple choice, scored on the letter the model replies with.

    Subclasses only supply examples: `load` must set `question` to the rendered
    question-plus-options block, `reference` to the gold *letter*, and may put a
    few-shot preamble in `context` (which is deliberately kept out of run
    records, so a 5-shot MMLU run file stays small).
    """

    default_split = "test"
    max_new_tokens = 16
    instruction = (
        "Answer the following multiple choice question. "
        "Reply with the letter of the correct option and nothing else."
    )

    def build_messages(self, example: Example) -> list[dict]:
        body = f"{example.context}{example.question}"
        return [{"role": "user", "content": f"{self.instruction}\n\n{body}"}]

    def extract_prediction(self, output: str) -> str | None:
        answer = strip_thinking(output).strip()
        if not answer:
            return None
        for pattern in _LETTER_PATTERNS:
            match = pattern.search(answer)
            if match:
                return match.group(1).upper()
        return None

    def score(self, example: Example, output: str, thinking: bool = False) -> Score:
        # An unfinished thinking trace has no answer in it; scoring the trace
        # itself would read a letter out of the reasoning and call it a reply.
        if thinking and "</think>" not in output:
            return Score(prediction=None, correct=False,
                         extra={"score": 0.0, "unparsed": 1.0})
        prediction = self.extract_prediction(output)
        correct = prediction == example.reference
        return Score(
            prediction=prediction,
            correct=correct,
            extra={"score": float(correct),
                   "unparsed": float(prediction is None)},
        )


class MMLU(MultipleChoice):
    """MMLU, 5-shot, with the exemplars taken per-subject from the `dev` split.

    That split holds exactly 5 examples for each of the 57 subjects -- it exists
    for this purpose -- so "5-shot" here is the standard construction rather
    than 5 arbitrary questions. Addressed as `mmlu` or `mmlu/<shots>`.
    """

    name = "mmlu"

    def __init__(self, shots: int | str = 5) -> None:
        self.shots = int(shots)

    @property
    def qualified_name(self) -> str:
        return f"{self.name}_{self.shots}shot"

    def load(self, split: str | None = None, limit: int | None = None,
             offset: int = 0) -> list[Example]:
        from datasets import load_dataset

        split = split or "test"
        test = load_dataset("cais/mmlu", "all", split=split)
        shots_by_subject: dict[str, list[dict]] = {}
        if self.shots:
            for row in load_dataset("cais/mmlu", "all", split="dev"):
                shots_by_subject.setdefault(row["subject"], []).append(row)

        end = len(test) if limit is None else min(len(test), offset + limit)
        examples = []
        for i in range(offset, end):
            row = test[i]
            subject = row["subject"].replace("_", " ")
            preamble = (f"The following are multiple choice questions (with "
                        f"answers) about {subject}.\n\n")
            for shot in shots_by_subject.get(row["subject"], [])[: self.shots]:
                preamble += (f"{shot['question'].strip()}\n"
                             f"{_render_options(shot['choices'])}\n"
                             f"Answer: {_LETTERS[shot['answer']]}\n\n")
            examples.append(Example(
                id=f"mmlu-{split}-{i}",
                question=(f"{row['question'].strip()}\n"
                          f"{_render_options(row['choices'])}\nAnswer:"),
                reference=_LETTERS[row["answer"]],
                context=preamble,
            ))
        return examples


class ARC(MultipleChoice):
    """AI2 Reasoning Challenge. `arc/challenge` or `arc/easy`."""

    name = "arc"

    def __init__(self, subset: str = "challenge") -> None:
        key = subset.lower().replace("-", "_")
        if key not in {"challenge", "easy"}:
            raise ValueError(f"arc subset must be challenge or easy, got {subset}")
        self.subset = key

    @property
    def qualified_name(self) -> str:
        return f"{self.name}_{self.subset}"

    def load(self, split: str | None = None, limit: int | None = None,
             offset: int = 0) -> list[Example]:
        from datasets import load_dataset

        split = split or "test"
        config = "ARC-Challenge" if self.subset == "challenge" else "ARC-Easy"
        rows = load_dataset("allenai/ai2_arc", config, split=split)
        end = len(rows) if limit is None else min(len(rows), offset + limit)
        examples = []
        for i in range(offset, end):
            row = rows[i]
            options = row["choices"]["text"]
            labels = row["choices"]["label"]
            # ARC labels are sometimes "1".."4" rather than "A".."D"; the gold
            # answer is given as a label, so map through position.
            try:
                gold = labels.index(row["answerKey"])
            except ValueError:
                continue          # malformed row: no gold among the options
            examples.append(Example(
                id=f"arc-{self.subset}-{row['id']}",
                question=f"{row['question'].strip()}\n{_render_options(options)}\nAnswer:",
                reference=_LETTERS[gold],
            ))
        return examples


class HellaSwag(MultipleChoice):
    """HellaSwag: pick the ending that continues the context."""

    name = "hellaswag"
    default_split = "validation"
    instruction = ("Choose the most plausible continuation of the passage. "
                   "Reply with the letter of the correct option and nothing else.")

    def load(self, split: str | None = None, limit: int | None = None,
             offset: int = 0) -> list[Example]:
        from datasets import load_dataset

        split = split or self.default_split
        rows = load_dataset("Rowan/hellaswag", split=split)
        end = len(rows) if limit is None else min(len(rows), offset + limit)
        examples = []
        for i in range(offset, end):
            row = rows[i]
            if row["label"] == "":
                continue          # the test split is unlabelled
            context = f"{row['activity_label']}: {row['ctx'].strip()}"
            examples.append(Example(
                id=f"hellaswag-{split}-{row['ind']}",
                question=(f"{context}\n{_render_options(row['endings'])}\nAnswer:"),
                reference=_LETTERS[int(row["label"])],
            ))
        return examples


class PIQA(MultipleChoice):
    """Physical commonsense: which solution achieves the goal.

    Read from `baber/piqa`, a parquet mirror. The canonical `ybisk/piqa` repo is
    a loading script, which this `datasets` version refuses to execute.
    """

    name = "piqa"
    default_split = "validation"
    instruction = ("Choose the solution that better achieves the goal. "
                   "Reply with the letter of the correct option and nothing else.")

    def load(self, split: str | None = None, limit: int | None = None,
             offset: int = 0) -> list[Example]:
        from datasets import load_dataset

        split = split or self.default_split
        rows = load_dataset("baber/piqa", split=split)
        end = len(rows) if limit is None else min(len(rows), offset + limit)
        examples = []
        for i in range(offset, end):
            row = rows[i]
            examples.append(Example(
                id=f"piqa-{split}-{i}",
                question=(f"Goal: {row['goal'].strip()}\n"
                          f"{_render_options([row['sol1'].strip(), row['sol2'].strip()])}\n"
                          f"Answer:"),
                reference=_LETTERS[int(row["label"])],
            ))
        return examples


class WinoGrande(MultipleChoice):
    """Pronoun resolution: which option fills the blank.

    `winogrande_xl` is the split the reported numbers use.
    """

    name = "winogrande"
    default_split = "validation"
    instruction = ("Fill in the blank (_) in the sentence. Reply with the letter "
                   "of the correct option and nothing else.")

    def __init__(self, config: str = "winogrande_xl") -> None:
        self.config = config

    @property
    def qualified_name(self) -> str:
        return self.name

    def load(self, split: str | None = None, limit: int | None = None,
             offset: int = 0) -> list[Example]:
        from datasets import load_dataset

        split = split or self.default_split
        rows = load_dataset("allenai/winogrande", self.config, split=split)
        end = len(rows) if limit is None else min(len(rows), offset + limit)
        examples = []
        for i in range(offset, end):
            row = rows[i]
            if not row["answer"]:
                continue          # unlabelled
            options = [row["option1"].strip(), row["option2"].strip()]
            examples.append(Example(
                id=f"winogrande-{split}-{i}",
                question=(f"Sentence: {row['sentence'].strip()}\n"
                          f"{_render_options(options)}\nAnswer:"),
                # answer is "1" or "2"
                reference=_LETTERS[int(row["answer"]) - 1],
            ))
        return examples


SUITE_ALIASES = {
    # The suite reported by "sliding-window beats linear attention". Short
    # prompts: a no-regression check on general capability, NOT a test of the
    # long-context hypothesis -- see the block comment above MultipleChoice.
    "swa-paper-short": ["mmlu/5", "arc/challenge", "arc/easy", "hellaswag",
                        "piqa", "winogrande"],
    # RULER's single-needle trio at the length the vector was tuned at.
    "sniah": ["sniah/1/65536", "sniah/2/65536", "sniah/3/65536"],
    # Everything that can actually distinguish the arms, plus the no-regression
    # suite: what a final validation run should cover.
    "validation-suite": (
        ["sniah/1/65536", "sniah/2/65536", "sniah/3/65536"]
        + [f"babilong/qa{i}/64k" for i in range(1, 6)]
        + [f"longbench/{name}" for name in longbench_config.ENGLISH_SUBTASKS]
        + ["gsm8k", "mmlu/5", "arc/challenge", "arc/easy", "hellaswag",
           "piqa", "winogrande"]
    ),
    # LongBench's own groupings, plus the whole English set.
    "longbench": [f"longbench/{name}" for name in longbench_config.ENGLISH_SUBTASKS],
    **{
        f"longbench-{group.split()[0]}": [f"longbench/{name}" for name in names]
        for group, names in longbench_config.GROUPS.items()
    },
    # The BABILong family the closest training-free-SWA paper reports (qa1-qa5),
    # at the length the window vector was tuned at and two shorter controls.
    "babilong-suite": [
        f"babilong/qa{i}/{length}"
        for length in ("4k", "16k", "64k")
        for i in range(1, 6)
    ],
    # Needle depth sweep at the tuned length: the direct readout of the window.
    "niah-depth": [f"niah/65536/{depth}" for depth in (0, 25, 50, 75, 100)],
    # Needle at a fixed middle depth across lengths: where the window starts to bite.
    "niah-length": [f"niah/{length}/50" for length in (4096, 16384, 65536)],
    # RULER's harder synthetics at the tuned length. Variable tracking is the
    # control: its chain spans the whole context, so no short window can answer
    # it by luck, which is what distinguishes "this layer is unnecessary" from
    # "this task does not need long-range attention".
    "ruler-hard": [
        "niah-multikey/65536/50/4",
        "vt/65536/2",
        "vt/65536/4",
        "vt/65536/8",
    ],
}


def get_benchmark_task(name: str) -> Task:
    """Build any task in the suite, by name.

    `longbench/<subtask>`, `niah/<tokens>/<depth>`, or anything
    `swa_bench.tasks.get_task` knows (`gsm8k`, `babilong/<qaN>/<length>`).
    """
    head, _, rest = name.partition("/")
    parts = [part for part in rest.split("/") if part]
    if head == LongBench.name:
        return LongBench(*parts)
    if head == MultiKeyNIAH.name:
        return MultiKeyNIAH(*parts)
    if head == NIAH.name:
        return NIAH(*parts)
    if head == "sniah":
        # RULER's single-needle trio. Addressed sniah/<variant>[/<tokens>[/<depth>]].
        #   1  noise haystack, numeric needle   -- identical to niah/<len>/<depth>,
        #      deliberately, so runs already measured as  are cache hits
        #   2  essay haystack, numeric needle
        #   3  essay haystack, UUID needle      -- the hardest: a UUID is many
        #      tokens and cannot be guessed or approximated
        variant = parts[0] if parts else "1"
        rest = parts[1:]
        spec = {"1": ("noise", "number"),
                "2": ("essay", "number"),
                "3": ("essay", "uuid")}
        if variant not in spec:
            raise ValueError(f"sniah variant must be 1, 2 or 3, got {variant}")
        haystack, value = spec[variant]
        length = rest[0] if len(rest) > 0 else 65536
        depth = rest[1] if len(rest) > 1 else 50
        return NIAH(length, depth, haystack=haystack, value=value)
    if head == MMLU.name:
        return MMLU(*parts)
    if head == ARC.name:
        return ARC(*parts)
    if head == HellaSwag.name:
        return HellaSwag()
    if head == PIQA.name:
        return PIQA()
    if head == WinoGrande.name:
        return WinoGrande(*parts)
    if head == VariableTracking.name:
        return VariableTracking(*parts)
    return get_task(name)


def expand_suite(names: list[str]) -> list[str]:
    """Expand suite aliases into concrete task names, preserving order."""
    expanded: list[str] = []
    for name in names:
        for task in SUITE_ALIASES.get(name, [name]):
            if task not in expanded:
                expanded.append(task)
    return expanded
