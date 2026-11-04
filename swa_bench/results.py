"""Persisting one evaluation run per file, keyed by the attention encoding.

A run file is the cache: if the file for a given (task, split, size, encoding,
window, decoding mode) already exists we load it instead of re-running the model.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path


@dataclass
class RunRecord:
    id: str
    question: str
    reference: str | None
    prediction: str | None
    correct: bool
    num_prompt_tokens: int
    num_generated_tokens: int
    finish_reason: str
    output: str
    # Task-defined companion metric (BABILong: was the gold label anywhere in
    # the reply at all). Defaulted so run files written before it existed still
    # load. See tasks.Score.extra.
    lenient_correct: bool = False
    # The graded score for this example, in [0, 1]. Boolean tasks set it to
    # float(correct), so `mean_score` equals `accuracy` for them. Continuous
    # metrics (LongBench's F1 / ROUGE-L / edit similarity) put the real number
    # here, since a partial-credit metric cannot be expressed as `correct`.
    # `mean_score` is the headline for those tasks and `accuracy` degenerates to
    # an exact-match rate.
    score: float = 0.0


@dataclass
class RunResult:
    metadata: dict
    metrics: dict
    records: list[RunRecord] = field(default_factory=list)

    @property
    def generated_lengths(self) -> list[int]:
        return [record.num_generated_tokens for record in self.records]

    def to_json(self) -> dict:
        return {
            "metadata": self.metadata,
            "metrics": self.metrics,
            "records": [asdict(record) for record in self.records],
        }

    @classmethod
    def from_json(cls, payload: dict) -> "RunResult":
        return cls(
            metadata=payload["metadata"],
            metrics=payload["metrics"],
            records=[RunRecord(**record) for record in payload["records"]],
        )


def wilson_interval(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for an accuracy.

    The window search accepts a candidate on a 3-point margin measured over 100
    samples, where one sample is worth a point. The interval is what makes that
    margin's real width visible in the results instead of implied.
    """
    if total == 0:
        return (0.0, 0.0)
    p = correct / total
    denominator = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denominator
    spread = z * ((p * (1 - p) / total + z**2 / (4 * total**2)) ** 0.5) / denominator
    return (max(0.0, centre - spread), min(1.0, centre + spread))


def paired_delta(
    baseline: "RunResult", candidate: "RunResult", z: float = 1.96
) -> dict:
    """The accuracy difference between two runs, as a PAIRED comparison.

    Every accuracy in this project is reported with a Wilson interval, which is
    the right interval for one proportion but the wrong basis for comparing two
    of these runs. The two arms are evaluated on the *same* examples with greedy
    decoding, so the comparison is paired, and the pairing is worth a great deal:
    the examples both arms get right (or both get wrong) carry no information
    about the difference and should not contribute to its variance.

    Concretely, with n=100 an independent Wilson interval on each arm is about
    ±10 points, which makes the 3-point acceptance boundary finer than the
    measurement. The paired interval depends only on the *discordant* examples --
    those the two arms disagree on -- so when two configurations agree on most
    questions the difference is pinned down far more tightly than either
    accuracy is.

        delta = (c - b) / n
        se    = sqrt(b + c - (c - b)^2 / n) / n

    where `b` is the count of examples the baseline got right and the candidate
    got wrong, and `c` the reverse. This is the interval that belongs next to an
    accept/reject decision; `accuracy_ci95` still describes each arm on its own.

    Returns the delta, its interval, the discordant counts, and whether the
    difference is distinguishable from zero at all.
    """
    by_id = {record.id: record for record in baseline.records}
    pairs = [
        (by_id[record.id], record)
        for record in candidate.records
        if record.id in by_id
    ]
    n = len(pairs)
    if n == 0:
        return {"n": 0, "delta": 0.0, "ci95": [0.0, 0.0], "b": 0, "c": 0}

    b = sum(1 for base, cand in pairs if base.correct and not cand.correct)
    c = sum(1 for base, cand in pairs if not base.correct and cand.correct)
    delta = (c - b) / n
    variance = (b + c - (c - b) ** 2 / n) / n**2
    se = variance**0.5 if variance > 0 else 0.0
    low, high = delta - z * se, delta + z * se
    return {
        "n": n,
        "delta": delta,
        "ci95": [low, high],
        "se": se,
        "b": b,
        "c": c,
        "discordant": b + c,
        # Does the interval exclude "no difference"?
        "significant": low > 0 or high < 0,
    }


def paired_score_delta(
    baseline: "RunResult", candidate: "RunResult", z: float = 1.96
) -> dict:
    """Paired difference of *graded* scores between two runs.

    `paired_delta` compares booleans and is right for a task whose metric is
    correct/incorrect. LongBench's metrics award partial credit, so the paired
    quantity there is the mean of the per-example score differences, with the
    standard error of that mean:

        delta = mean(score_candidate - score_baseline)
        se    = stdev(differences) / sqrt(n)

    For a boolean task, where `score` is `float(correct)`, this reduces to the
    same thing `paired_delta` computes (up to the n versus n-1 in the variance),
    so it is safe to use for either -- but the discordant counts `paired_delta`
    reports are more legible on a boolean task, so both exist.

    Examples both arms score identically contribute a zero difference and so
    shrink the interval, which is the whole point of pairing: on a benchmark
    where a window changes only a handful of answers, the difference is pinned
    down much more tightly than either score is.
    """
    by_id = {record.id: record for record in baseline.records}
    differences = [
        record.score - by_id[record.id].score
        for record in candidate.records
        if record.id in by_id
    ]
    n = len(differences)
    if n == 0:
        return {"n": 0, "delta": 0.0, "ci95": [0.0, 0.0], "changed": 0}
    delta = statistics.fmean(differences)
    se = (statistics.stdev(differences) / n**0.5) if n > 1 else 0.0
    low, high = delta - z * se, delta + z * se
    return {
        "n": n,
        "delta": delta,
        "ci95": [low, high],
        "se": se,
        # How many examples the two arms scored differently at all.
        "changed": sum(1 for d in differences if d != 0),
        "significant": low > 0 or high < 0,
    }


def summarise(records: list[RunRecord], wall_time_s: float) -> dict:
    lengths = [record.num_generated_tokens for record in records]
    correct = sum(record.correct for record in records)
    truncated = sum(record.finish_reason == "length" for record in records)
    unparsed = sum(record.prediction is None for record in records)
    lenient = sum(record.lenient_correct for record in records)
    scores = [record.score for record in records]
    return {
        "num_examples": len(records),
        "num_correct": correct,
        "accuracy": correct / len(records) if records else 0.0,
        "accuracy_ci95": list(wilson_interval(correct, len(records))),
        "num_truncated": truncated,
        "num_unparsed_answers": unparsed,
        "num_lenient_correct": lenient,
        "lenient_accuracy": lenient / len(records) if records else 0.0,
        "mean_score": statistics.fmean(scores) if scores else 0.0,
        "mean_generated_tokens": statistics.fmean(lengths) if lengths else 0.0,
        "median_generated_tokens": statistics.median(lengths) if lengths else 0,
        "p95_generated_tokens": (
            sorted(lengths)[int(0.95 * (len(lengths) - 1))] if lengths else 0
        ),
        "max_generated_tokens": max(lengths, default=0),
        "wall_time_s": round(wall_time_s, 1),
    }


def decode_tag(settings) -> str:
    """Short label for the decoding parameters.

    Part of the filename so that runs which differ only in sampling never share
    (or silently reuse) a cache entry.
    """
    if settings.temperature == 0:
        return "greedy"
    return (
        f"t{settings.temperature:g}_p{settings.top_p:g}_k{settings.top_k}"
        f"_pp{settings.presence_penalty:g}_rp{settings.repetition_penalty:g}"
        f"_s{settings.seed}"
    )


def run_filename(
    task: str,
    split: str,
    num_examples: int,
    encoding: str,
    window: int | None,
    thinking: bool,
    decode: str,
    num_sinks: int = 0,
    schedule: str = "uniform",
    prefix_from_prompt: bool = False,
) -> str:
    """e.g. gsm8k_test_n1319_enc00000000_w613_think_greedy.json

    The sink count and the window schedule only appear when they are not the
    default, so filenames written before either existed still name the same
    configuration -- but a non-uniform schedule can never collide with the
    uniform run at the same mean window, which would silently return the wrong
    cached result.
    """
    window_part = "full" if window is None else f"w{window}"
    sink_part = f"_sink{num_sinks}" if num_sinks else ""
    if num_sinks and prefix_from_prompt:
        sink_part += "p"  # prefix capped at num_sinks, not fixed at it
    schedule_part = "" if schedule == "uniform" else f"_{schedule}"
    mode = "think" if thinking else "nothink"
    return (
        f"{task}_{split}_n{num_examples}_enc{encoding}"
        f"_{window_part}{schedule_part}{sink_part}_{mode}_{decode}.json"
    )


def vector_run_filename(
    task: str,
    split: str,
    num_examples: int,
    offset: int,
    vector_tag: str,
    thinking: bool,
    decode: str,
    max_new_tokens: int,
    num_sinks: int = 0,
    prefix_from_prompt: bool = False,
    snapkv_budget: int = 0,
    quest_budget: int = 0,
    quest_page: int = 16,
    quest_budget_code: str = "",
    quest_fused: bool = False,
    quest_refresh: int = 0,
    backend: str = "",
) -> str:
    """e.g. babilong_qa1_64k_qa1_n100_k16.16.16.16.16.16.16.13_think32768_greedy.json

    The whole window vector is in the name because it *is* the candidate's
    identity: the search revisits the same vector from different positions, and
    those repeats have to be cache hits rather than re-runs.

    Two other things are in the name because they change the result and would
    otherwise be served from the wrong cache entry:

    * `offset` -- present only when non-zero, so the search slice keeps its short
      name and can never collide with the held-out validation slice.
    * `max_new_tokens` -- on a task where the model does not terminate on its
      own, the generation budget *is* the accuracy. A 4096-token run and a
      32768-token run of the same vector are different measurements.
    * `num_sinks` -- approach 2 (no retained prefix), approach 3 (the task's
      instruction block) and RQ4's 4-token StreamingLLM sink are three different
      configurations of the same window vector. Omitting this silently served
      one approach's result for another's request, which is not a wrong number
      but an *identical* one -- the failure looks like "the prefix had no
      effect" rather than like a bug. Phase 1's `run_filename` had a `sink_part`
      for this reason; dropping it here was a regression.
    * `snapkv_budget` -- approach 4 spends the same budget on *chosen* blocks
      rather than the leading ones. Same vector, same window, same key count,
      different content. Without this in the name a SnapKV run and its approach-3
      twin share a cache entry and the comparison silently reads one number
      twice -- the identical-numbers failure again, in a new place.
    * `backend` -- the attention kernel. On sm80 vLLM only ever gave us
      FLASH_ATTN, so this never mattered; on sm100 it defaults to FLASHINFER,
      which has a different KV layout and different numerics. A stock run
      measured under one backend would otherwise be served to a request for the
      other, and the paired delta would be comparing KERNELS rather than
      attention configurations. Omitted from the name when empty, so every
      pre-existing A100 filename is unchanged and the 4B/27B ledger still hits.
    """
    slice_part = f"n{num_examples}" if not offset else f"o{offset}n{num_examples}"
    mode = ("think" if thinking else "nothink") + str(max_new_tokens)
    sink_part = ""
    if num_sinks:
        sink_part = f"_sink{num_sinks}" + ("p" if prefix_from_prompt else "")
    if snapkv_budget:
        sink_part += f"_snap{snapkv_budget}"
    if quest_budget_code:
        sink_part += f"_qv{quest_budget_code}p{quest_page}"
    elif quest_budget:
        sink_part += f"_quest{quest_budget}p{quest_page}"
    if quest_fused and (quest_budget or quest_budget_code):
        sink_part += "f"
    if quest_refresh and (quest_budget or quest_budget_code):
        sink_part += f"r{quest_refresh}"
    if backend:
        sink_part += "_" + backend.lower().replace("_", "")
    return f"{task}_{split}_{slice_part}_{vector_tag}_{mode}{sink_part}_{decode}.json"


def save_raw(completions, wall_time_s: float, path: Path) -> None:
    """Dump generations *before* scoring them.

    Scoring parses adversarial text: a heavily cropped model emits output no
    answer extractor was written for, and a 33-minute GSM8K generation has
    already been lost once to an `OverflowError` in `normalise_number`. This
    sidecar is deleted as soon as the scored file lands, so it only ever exists
    while there is something to lose.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "wall_time_s": wall_time_s,
        "completions": [
            {
                "text": c.text,
                "num_prompt_tokens": c.num_prompt_tokens,
                "num_generated_tokens": c.num_generated_tokens,
                "finish_reason": c.finish_reason,
            }
            for c in completions
        ],
    }
    path.write_text(json.dumps(payload))
    print(f"[results] raw generations safe in {path}")


def save(result: RunResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_json(), indent=2))
    print(f"[results] wrote {path}")


def load(path: Path) -> RunResult:
    print(f"[results] reusing cached run {path}")
    return RunResult.from_json(json.loads(path.read_text()))


def build_metadata(
    *,
    task: str,
    split: str,
    model: str,
    encoding: str,
    window: int | None,
    num_sinks: int,
    prefix_from_prompt: bool,
    layer_windows: dict[int, int],
    layer_types: list[str],
    full_attention_layers: list[int],
    gpu_ids: list[int],
    settings: dict,
    window_vector: list[int] | None = None,
    task_detail: dict | None = None,
) -> dict:
    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "task": task,
        "split": split,
        "model": model,
        "encoding": encoding,
        "sliding_window": window,
        "num_attention_sinks": num_sinks,
        "prefix_from_prompt": prefix_from_prompt,
        "window_vector": window_vector,
        "layer_windows": {str(k): v for k, v in sorted(layer_windows.items())},
        "num_layers": len(layer_types),
        "full_attention_layers": full_attention_layers,
        "gpu_ids": gpu_ids,
        "task_detail": task_detail or {},
        "generation_settings": settings,
    }
