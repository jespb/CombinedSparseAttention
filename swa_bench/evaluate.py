"""Evaluating one phase-2 candidate: a window vector -> an accuracy.

Split out of an earlier single-run driver because the window search calls it
~40 times in a row and needs three things that driver does not offer: an arbitrary per-layer
window vector, a sample `offset` (so the search slice and the held-out
validation slice are disjoint), and a cache keyed on the whole vector. That
cache is also the resume mechanism -- an interrupted search re-runs only the
candidates it never reached.
"""

from __future__ import annotations

import re

from pathlib import Path

from swa_bench import encoding as enc
from swa_bench import results
from swa_bench.engine import GenerationSettings, generate
from swa_bench.tasks import Example, Task



# Typographic characters some models (gpt-oss) emit where the references use ASCII:
# narrow/thin/no-break spaces or commas as digit-group separators ("1\u202f584\u202f710"),
# non-breaking hyphens ("long\u2011context"), curly quotes. Scored text only; the
# record keeps the raw output.
_TYPO = str.maketrans({"\u202f": " ", "\u2009": " ", "\u2007": " ", "\u00a0": " ",
                       "\u2010": "-", "\u2011": "-", "\u2018": "'", "\u2019": "'",
                       "\u201c": '"', "\u201d": '"'})
_DIGIT_GROUP = re.compile(r"(?<=\d)[ ,](?=\d{3}(?!\d))")


def normalize_output(text: str) -> str:
    return _DIGIT_GROUP.sub("", text.translate(_TYPO))

def run_filename(
    *,
    task: Task,
    split: str,
    num_examples: int,
    offset: int,
    exponents: list[int],
    settings: GenerationSettings,
) -> str:
    """The canonical identity of one measurement, as a filename.

    **The single source of truth for that identity.** `candidate_path` uses it
    to decide whether a run is already on disk, and `swa_bench.ledger` uses it
    as its key, so the two can never disagree about what counts as "the same
    measurement". Reimplementing this string anywhere else re-opens the cache
    collision that once made plain-SWA and prefix+SWA runs share a result.
    """
    name = getattr(task, "qualified_name", task.name)
    return results.vector_run_filename(
        name,
        split,
        num_examples,
        offset,
        enc.vector_tag(exponents),
        settings.enable_thinking,
        results.decode_tag(settings),
        settings.max_new_tokens,
        settings.num_sinks,
        settings.prefix_from_prompt,
        getattr(settings, "snapkv_budget", 0),
        getattr(settings, "quest_budget", 0),
        getattr(settings, "quest_page", 16),
        getattr(settings, "quest_budget_code", ""),
        getattr(settings, "quest_fused", False),
        getattr(settings, "quest_refresh", 0),
        getattr(settings, "backend", ""),
    )


def candidate_path(
    *,
    task: Task,
    split: str,
    num_examples: int,
    offset: int,
    exponents: list[int],
    settings: GenerationSettings,
    results_dir: Path,
) -> Path:
    return results_dir / run_filename(
        task=task, split=split, num_examples=num_examples, offset=offset,
        exponents=exponents, settings=settings,
    )


def evaluate(
    *,
    task: Task,
    examples: list[Example],
    prompts: list[str],
    exponents: list[int],
    full_layers: list[int],
    layer_types: list[str],
    gpu_ids: list[int],
    settings: GenerationSettings,
    results_dir: Path,
    split: str,
    offset: int = 0,
    force: bool = False,
) -> results.RunResult:
    """Run (or load from cache) the candidate `exponents`."""
    exponents = enc.validate_vector(exponents, len(full_layers))
    windows = enc.vector_windows(exponents, full_layers)

    path = candidate_path(
        task=task,
        split=split,
        num_examples=len(examples),
        offset=offset,
        exponents=exponents,
        settings=settings,
        results_dir=results_dir,
    )
    if path.exists() and not force:
        return results.load(path)

    print(f"\n[run] {enc.describe_vector(exponents, full_layers)}")
    generation = generate(prompts, gpu_ids, windows, settings)

    raw_path = path.with_suffix(".raw.json")
    results.save_raw(generation.completions, generation.wall_time_s, raw_path)

    records = []
    for example, completion in zip(examples, generation.completions):
        score = task.score(
            example, normalize_output(completion.text), thinking=settings.enable_thinking
        )
        records.append(
            results.RunRecord(
                id=example.id,
                question=example.question,
                reference=example.reference,
                prediction=score.prediction,
                correct=score.correct,
                num_prompt_tokens=completion.num_prompt_tokens,
                num_generated_tokens=completion.num_generated_tokens,
                finish_reason=completion.finish_reason,
                output=completion.text,
                lenient_correct=bool(score.extra.get("lenient_correct", False)),
                # Graded metrics report partial credit in `extra["score"]`;
                # boolean tasks have none, and their score *is* correctness.
                score=float(score.extra.get("score", float(score.correct))),
            )
        )

    result = results.RunResult(
        metadata=results.build_metadata(
            task=getattr(task, "qualified_name", task.name),
            split=split,
            model=settings.model,
            encoding=enc.vector_bits(exponents),
            window=None,
            num_sinks=settings.num_sinks,
            prefix_from_prompt=settings.prefix_from_prompt,
            layer_windows=windows,
            layer_types=layer_types,
            full_attention_layers=full_layers,
            gpu_ids=gpu_ids,
            settings=vars(settings),
            window_vector=exponents,
            task_detail={
                "offset": offset,
                "num_examples": len(examples),
                "subtask": getattr(task, "subtask", None),
                "length": getattr(task, "length", None),
            },
        ),
        metrics=results.summarise(records, generation.wall_time_s),
        records=records,
    )
    results.save(result, path)
    raw_path.unlink(missing_ok=True)
    return result
