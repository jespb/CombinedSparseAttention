"""Batched generation with vLLM, replicated across GPUs (data parallelism).

Each GPU gets its own single-GPU vLLM replica in a separate process and a shard
of the prompts; vLLM batches the whole shard internally, so all prompts of a
shard are in flight at once. We use one process per replica (rather than vLLM's
in-process `data_parallel_size`) because the sliding-window patch has to be
applied in whatever process builds the model.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class GenerationSettings:
    model: str = "Qwen/Qwen3.5-4B"
    max_model_len: int = 16384
    max_new_tokens: int = 8192
    # temperature == 0 means greedy decoding, which keeps the comparison between
    # two attention encodings deterministic.
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0
    seed: int = 0
    enable_thinking: bool = True
    # Number of initial tokens every cropped layer keeps in addition to its
    # window (StreamingLLM attention sinks). 0 = plain sliding window.
    num_sinks: int = 0
    # Approach 4: tokens of SnapKV-placed sink budget (0 = approach 3's fixed prefix)
    snapkv_budget: int = 0
    # Quest query-aware page top-k (quest_attention.py): budget in tokens, 0 = off.
    # Keeps the full KV cache; requires num_sinks > 0 (pinned leading tokens).
    quest_budget: int = 0
    quest_page: int = 16
    # Fused Triton Quest decode (quest_kernels); numerically not bit-identical
    # to the PyTorch path, so it carries its own filename tag.
    quest_fused: bool = False
    # Re-select Quest pages only every N decode steps (0 = every step). Implies
    # the fused kernels, and prefix caching off (selections are keyed by each
    # sequence's first KV block, which prefix caching would share).
    quest_refresh: int = 0
    # Per-layer Quest budgets (pair-mode search): layer index -> tokens, and a
    # compact code of the same, one digit per full-attention layer, that goes in
    # the result filename. Empty = every layer uses quest_budget.
    quest_budget_code: str = ""
    quest_budget_map: dict = field(default_factory=dict)
    # If set, `num_sinks` is a *cap*: each request retains min(prompt_len,
    # num_sinks) initial tokens instead of a fixed count. See prompt_lens.py.
    prefix_from_prompt: bool = False
    gpu_memory_utilization: float = 0.85
    max_num_seqs: int = 128
    enforce_eager: bool = False
    # GPUs per replica. 1 keeps the historical behaviour exactly: one replica
    # per GPU, prompts sharded across them (data parallelism). >1 groups the
    # available GPUs into replicas of this width and runs vLLM with
    # `tensor_parallel_size`, which is the only way to hold a model that does
    # not fit one device (Ornith-397B is 378 GB against a 189 GB GB200).
    #
    # The attention patch is installed in the process that calls LLM(); with
    # TP>1 vLLM builds the model in worker processes instead, so the patch only
    # survives because VLLM_WORKER_MULTIPROC_METHOD is `fork` (vLLM's default,
    # pinned explicitly in `_worker`). Under `spawn` the workers would re-import
    # a clean module and silently produce stock numbers, which is why the patch
    # is verified inside the workers rather than in this process.
    tensor_parallel_size: int = 1
    # Pipeline stages per replica. Each rank holds a contiguous slice of the
    # layers, so the patch is verified as the union over ranks. On PCIe-only
    # nodes PP moves activations once per stage boundary instead of two
    # all-reduces per layer, which is what makes it faster than TP for prefill.
    pipeline_parallel_size: int = 1
    # vLLM attention backend, e.g. "FLASH_ATTN". Empty = let vLLM choose.
    #
    # This is not a tuning knob, it is a correctness requirement for the Quest
    # and sink paths. Those wrap the backend's `impl.forward` and read
    # `impl.attn_type`, `.kv_cache_dtype`, `.scale`, `.sinks`, then unbind the
    # paged KV cache assuming FlashAttention's layout. vLLM 0.24 on sm80 only
    # ever gave us FLASH_ATTN, so the assumption was invisible.
    #
    # On sm100 vLLM defaults to FLASHINFER (HND cache layout, trtllm-gen decode),
    # whose impl has no `attn_type` at all -- the wrapper dies on the first
    # decode step. Papering over the attribute would be worse than the crash: the
    # cache unbind would then read a different layout and return numbers that
    # look plausible and are not. Pin the backend the kernels were verified
    # against until Quest is ported to FlashInfer deliberately.
    backend: str = ""
    # Some vendors ship a model whose config/modelling code is not in
    # transformers yet; vLLM then refuses to load it without this. The tokenizer
    # load at line ~113 already passes trust_remote_code=True, but the engine
    # did not, so such a model failed with
    #   ValueError: The repository ... contains custom code which must be
    #   executed to correctly load the model.
    # Kimi-K2.6 is the case this exists for. Off by default: it executes code
    # from the model directory, so it is opt-in per run.
    trust_remote_code: bool = False


@dataclass
class Completion:
    index: int
    text: str
    num_prompt_tokens: int
    num_generated_tokens: int
    finish_reason: str


@dataclass
class GenerationResult:
    completions: list[Completion] = field(default_factory=list)
    wall_time_s: float = 0.0


def build_prompt_texts(
    model: str, messages_per_example: list[list[dict]], enable_thinking: bool
) -> list[str]:
    """Render chat messages through the model's own chat template."""
    from transformers import AutoTokenizer

    from swa_bench.benchmarks import chat_template

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    return [
        chat_template(
            tokenizer,
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        for messages in messages_per_example
    ]


def _export_patch_env(windows: dict[int, int], settings) -> None:
    """Publish the patch settings so SPAWNED vLLM workers can reinstall them.

    At TP>1 vLLM builds the model in worker processes that are spawned, not
    forked (`_maybe_force_spawn` overrides the start method once CUDA is
    initialised, which configuring the patch itself causes). Module state does
    not survive that, so the configuration travels as JSON in an environment
    variable and `vllm_plugin/swa_bench_plugin.py` reapplies it inside each
    worker via vLLM's `vllm.general_plugins` hook.

    The plugin also has to be *discoverable*, which means `vllm_plugin/` on
    `PYTHONPATH` -- `importlib.metadata` finds the entry point through the
    sibling `.dist-info`. That used to be arranged by a cluster environment
    script, which meant that anywhere else the engine silently built a STOCK
    model while the run was labelled as cropped. It is done here instead, at the
    single point every path exporting the patch goes through.

    Always set, never conditionally: an empty `windows` is the stock arm and the
    plugin must see "crop nothing" rather than a stale value from an earlier run.
    """
    plugin_dir = str(Path(__file__).resolve().parent.parent / "vllm_plugin")
    existing = os.environ.get("PYTHONPATH", "")
    if plugin_dir not in existing.split(os.pathsep):
        os.environ["PYTHONPATH"] = (
            os.pathsep.join([plugin_dir, existing]) if existing else plugin_dir)
    # PYTHONPATH alone is not enough. `multiprocessing`'s spawn start method
    # sends the parent's `sys.path` to the child and installs it there, which
    # overrides what PYTHONPATH put in place -- so the directory has to be on
    # this process's `sys.path` as well, or the child never sees it.
    if plugin_dir not in sys.path:
        sys.path.insert(0, plugin_dir)

    os.environ["SWA_BENCH_PATCH"] = json.dumps({
        "windows": {str(k): int(v) for k, v in (windows or {}).items()},
        "num_sinks": getattr(settings, "num_sinks", 0),
        "prefix_from_prompt": getattr(settings, "prefix_from_prompt", False),
        "snapkv_budget": getattr(settings, "snapkv_budget", 0),
        "quest_budget": getattr(settings, "quest_budget", 0),
        "quest_page": getattr(settings, "quest_page", 16),
        "quest_fused": getattr(settings, "quest_fused", False),
        "quest_refresh": getattr(settings, "quest_refresh", 0),
        "quest_budget_map": {str(k): int(v)
                             for k, v in (getattr(settings, "quest_budget_map", {}) or {}).items()},
    })


def _rpc_cropped_layers(worker) -> dict:
    """Run inside each vLLM TP worker: report what the patch actually cropped.

    Module level so `collective_rpc` can reference it by import path. The
    argument is vLLM's Worker; we ignore it and read our own module state.
    """
    from swa_bench.vllm_patch import cropped_layers

    return cropped_layers()


def _rpc_quest_stats(worker) -> dict:
    """Run inside each vLLM TP worker: report what Quest actually selected.

    Same reason as `_rpc_cropped_layers`: at TP>1 attention runs in the workers,
    so `quest_attention._LAYERS` in THIS process is empty no matter how well the
    patch worked. Reading it locally reports `"layers": {}` for a perfectly good
    run -- which is exactly what job 158979 printed, making a working Quest
    indistinguishable from one that never executed.
    """
    from swa_bench.quest_attention import stats as quest_stats

    return quest_stats()


def _worker(
    gpu_id: int | list[int],
    shard: list[tuple[int, str]],
    windows: dict[int, int],
    settings_dict: dict,
    out_path: str,
) -> None:
    """Runs in a fresh process: one vLLM replica (1 or TP GPUs), one shard."""
    gpu_list = [gpu_id] if isinstance(gpu_id, int) else list(gpu_id)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpu_list)
    # vLLM forks its TP workers from this process, which is the only reason the
    # attention monkeypatch reaches them. `fork` is vLLM's default; pin it so a
    # stray `spawn` in the environment cannot silently un-patch the model.
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "fork"
    # Keep the engine in this process so the monkeypatch below actually applies.
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    # FlashInfer JIT-builds its top-p/top-k sampler at startup, which fails on
    # this host (nvcc 12.0 rejects the default g++ 13). vLLM's native sampler is
    # equivalent for our purposes; attention still uses prebuilt FlashAttention.
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

    from vllm import LLM, SamplingParams

    from swa_bench.vllm_patch import apply_sliding_window_patch

    settings = GenerationSettings(**settings_dict)
    if settings.quest_budget:
        if settings.snapkv_budget:
            raise ValueError("quest_budget and snapkv_budget are exclusive")
        from swa_bench.quest_attention import configure_quest

        configure_quest(settings.quest_budget, settings.quest_page,
                        per_layer=settings.quest_budget_map,
                        fused=getattr(settings, "quest_fused", False),
                        refresh=getattr(settings, "quest_refresh", 0))
    apply_sliding_window_patch(
        windows, settings.num_sinks, settings.prefix_from_prompt
    )
    # Must precede LLM(): `apply_sink_attention` allocates each cropped layer's
    # plan buffer during model construction, which is the last moment before
    # CUDA graph capture. Configuring afterwards would leave the layers with no
    # store at all.
    if getattr(settings, "snapkv_budget", 0):
        from swa_bench.sink_attention import configure_snapkv

        configure_snapkv(settings.snapkv_budget)

    # Everything above patched THIS process, which is enough only at TP=1. Hand
    # the same settings to the workers, which are spawned and start clean.
    _export_patch_env(windows, settings)

    llm = LLM(
        model=settings.model,
        trust_remote_code=getattr(settings, "trust_remote_code", False),
        tensor_parallel_size=settings.tensor_parallel_size,
        pipeline_parallel_size=getattr(settings, "pipeline_parallel_size", 1),
        max_model_len=settings.max_model_len,
        gpu_memory_utilization=settings.gpu_memory_utilization,
        max_num_seqs=settings.max_num_seqs,
        enforce_eager=settings.enforce_eager,
        seed=settings.seed,
        # Text-only benchmark: skip loading the vision tower.
        language_model_only=True,
        disable_log_stats=True,
        # vLLM 0.24 removed VLLM_ATTENTION_BACKEND; the backend is chosen here.
        **({"attention_config": {"backend": settings.backend}}
           if getattr(settings, "backend", "") else {}),
        **({"enable_prefix_caching": False} if getattr(settings, "quest_refresh", 0) else {}),
        # NOTE: SnapKV identifies a sequence by its first physical KV block id,
        # and every rendered prompt here shares its first 32 tokens (chat
        # template + task instruction), so prefix caching looks like it should
        # make those identities collide. Measured, it does not: with caching on,
        # 24 prompts still produce 24 distinct plan slots. The `live` count
        # printed after generation is the standing check -- if it ever collapses
        # well below the number of prompts, identity has collided and the plans
        # are being shared.
    )

    # A patch that silently failed to land would look like a spectacular accuracy
    # result, so refuse to produce numbers in that case.
    if windows:
        from swa_bench.vllm_patch import assert_layers_cropped

        pp = getattr(settings, "pipeline_parallel_size", 1)
        if settings.tensor_parallel_size * pp > 1:
            # The model was built in the TP workers, not here, so this process's
            # `_cropped_layers` is empty and the local assert would be a false
            # alarm. Ask every rank what it actually cropped instead: a rank that
            # lost the patch reports {} and we refuse to produce numbers.
            # Under PP a rank only owns its stage's layers, so the check is the
            # union over ranks.
            per_rank = llm.collective_rpc(_rpc_cropped_layers)
            if pp > 1:
                union = {int(k): int(v) for got in per_rank for k, v in got.items()}
                per_rank = [union]
            for rank, got in enumerate(per_rank):
                got = {int(k): int(v) for k, v in got.items()}
                if got != windows:
                    raise RuntimeError(
                        f"sliding-window patch did not land in TP rank {rank}: "
                        f"cropped {sorted(got.items())}, expected "
                        f"{sorted(windows.items())}. If every rank reports {{}}, "
                        f"the workers were spawned rather than forked and the "
                        f"monkeypatch did not carry."
                    )
            print(f"[engine] patch verified in {len(per_rank)} TP ranks", flush=True)
        else:
            assert_layers_cropped(windows)
    if settings.num_sinks > 0 and not settings.quest_budget:
        from swa_bench.sink_attention import assert_sink_layers_active

        assert_sink_layers_active(len(windows))
    if getattr(settings, "snapkv_budget", 0):
        # Planning still happens on the host, but only at prefill, which is never
        # captured. Decode reads the plan from a device buffer, so CUDA graphs
        # are fine here -- see `snapkv_store`.
        from swa_bench.sink_attention import assert_snapkv_stores, snapkv_stats

        assert_snapkv_stores(len(windows))
        print(f"[snapkv] {snapkv_stats()}", flush=True)

    sampling = SamplingParams(
        temperature=settings.temperature,
        top_p=settings.top_p if settings.temperature > 0 else 1.0,
        top_k=settings.top_k if settings.temperature > 0 else -1,
        presence_penalty=settings.presence_penalty,
        repetition_penalty=settings.repetition_penalty,
        max_tokens=settings.max_new_tokens,
        seed=settings.seed,
    )

    outputs = llm.generate([text for _, text in shard], sampling)

    if settings.quest_budget:
        import json as _json

        if settings.tensor_parallel_size * getattr(settings, "pipeline_parallel_size", 1) > 1:
            per_rank = quest_stats_per_rank = llm.collective_rpc(_rpc_quest_stats)
            for rank, got in enumerate(quest_stats_per_rank):
                n = len(got.get("layers", {}))
                print(f"[quest] rank {rank}: {n} layers active | "
                      f"{_json.dumps(got)}", flush=True)
            # Every rank reporting zero active layers means Quest never ran, and
            # the accuracy numbers are the stock model's under a Quest label.
            #
            # `windows` guards this exactly as it guards the sliding-window
            # assert above. The STOCK arm is run with quest_budget set but an
            # empty `windows` -- nothing is cropped, so Quest correctly attaches
            # to no layer and reports layers={}. Without this guard the baseline
            # of every search and every paired evaluation raises, which is what
            # killed NSGA-II job 162502 on its first candidate.
            if windows and all(not r.get("layers") for r in per_rank):
                raise RuntimeError(
                    "Quest was requested but no TP rank executed a Quest layer "
                    "(every rank reports layers={}). The config reached the "
                    "workers but the attention path did not: the numbers would "
                    "be the stock model's wearing a Quest filename."
                )
        else:
            from swa_bench.quest_attention import stats as quest_stats

            print(f"[quest] after generation: {_json.dumps(quest_stats())}",
                  flush=True)

    if getattr(settings, "snapkv_budget", 0):
        # `live` is the number of distinct sequence identities that ever held a
        # plan slot. If it collapses to 1 for a shard of many prompts, sequence
        # identity has collided and every sequence shared one plan.
        from swa_bench.sink_attention import snapkv_stats

        print(f"[snapkv] after generation: {snapkv_stats()}", flush=True)

    records = []
    for (index, _), output in zip(shard, outputs):
        best = output.outputs[0]
        records.append(
            asdict(
                Completion(
                    index=index,
                    text=best.text,
                    num_prompt_tokens=len(output.prompt_token_ids or []),
                    num_generated_tokens=len(best.token_ids),
                    finish_reason=best.finish_reason or "unknown",
                )
            )
        )

    Path(out_path).write_text(json.dumps(records))


def generate(
    prompts: list[str],
    gpu_ids: list[int],
    windows: dict[int, int],
    settings: GenerationSettings,
) -> GenerationResult:
    """Generate one completion per prompt, sharded round-robin over replicas.

    A replica is `settings.tensor_parallel_size` consecutive GPUs. At TP=1 that
    is one replica per GPU, exactly as before; at TP=4 on a 4-GPU node it is a
    single replica holding the whole model, and the prompts are not sharded at
    all. GPUs left over after grouping are not used, and we say so rather than
    silently running narrower than requested.
    """
    tp = max(1, getattr(settings, "tensor_parallel_size", 1)) * max(
        1, getattr(settings, "pipeline_parallel_size", 1))
    if len(gpu_ids) < tp:
        raise RuntimeError(
            f"tensor x pipeline parallel size {tp} needs {tp} GPUs, got {len(gpu_ids)}: {gpu_ids}"
        )
    groups = [gpu_ids[i : i + tp] for i in range(0, len(gpu_ids) - len(gpu_ids) % tp, tp)]
    if len(gpu_ids) % tp:
        print(
            f"[engine] {len(gpu_ids) % tp} GPU(s) unused: {len(gpu_ids)} is not a "
            f"multiple of tensor_parallel_size={tp}"
        )
    gpu_ids = groups if tp > 1 else [g[0] for g in groups]

    indexed = list(enumerate(prompts))
    shards = [indexed[rank :: len(gpu_ids)] for rank in range(len(gpu_ids))]

    context = mp.get_context("spawn")
    started = time.time()

    with tempfile.TemporaryDirectory(prefix="swa_bench_") as tmp:
        processes = []
        out_paths = []
        for rank, (gpu_id, shard) in enumerate(zip(gpu_ids, shards)):
            out_path = os.path.join(tmp, f"shard_{rank}.json")
            out_paths.append(out_path)
            process = context.Process(
                target=_worker,
                args=(gpu_id, shard, windows, asdict(settings), out_path),
                name=f"swa-replica-{rank}-gpu{gpu_id}".replace(" ", ""),
            )
            process.start()
            processes.append(process)
            label = gpu_id if isinstance(gpu_id, int) else (
                f"{gpu_id} (TP{settings.tensor_parallel_size} x PP{settings.pipeline_parallel_size})")
            print(
                f"[engine] replica {rank} -> GPU {label}, "
                f"{len(shard)} prompts (pid {process.pid})"
            )

        for process in processes:
            process.join()

        failed = [p for p in processes if p.exitcode != 0]
        if failed:
            raise RuntimeError(
                "vLLM replica(s) failed: "
                + ", ".join(f"{p.name} exit={p.exitcode}" for p in failed)
            )

        records: list[dict] = []
        for out_path in out_paths:
            records.extend(json.loads(Path(out_path).read_text()))

    completions = sorted(
        (Completion(**record) for record in records), key=lambda c: c.index
    )
    if len(completions) != len(prompts):
        raise RuntimeError(
            f"Expected {len(prompts)} completions, collected {len(completions)}"
        )
    return GenerationResult(completions=completions, wall_time_s=time.time() - started)
