"""Sliding window attention *with attention sinks*, training-free, inside vLLM.

Background. A plain sliding window makes every query attend to [t-W+1, t]. Once
the first few tokens of the sequence fall out of that span, decoder LLMs degrade
catastrophically, because those tokens act as *attention sinks*: a place to dump
probability mass that the softmax is forced to allocate somewhere. StreamingLLM
(Xiao et al., ICLR 2024) showed that retaining just ~4 initial tokens in addition
to the window restores performance with no training at all, and Jolicoeur-Martineau
et al. (arXiv:2608.28444) report that SWA(w, 4) matches or beats *post-trained*
linear-attention conversions.

The mask we want is therefore the union

    keys attended by query t  =  [0, s)  U  [t-W+1, t]

which FlashAttention cannot express in a single call: `window_size` gives the band
and nothing else. We build it exactly from two calls plus a log-sum-exp merge,
which is the same algebra flash-decoding uses to combine KV splits:

    out = out_band * exp(lse_band - m) + out_sink * exp(lse_sink - m)
    m   = logaddexp(lse_band, lse_sink)

The merge itself is vLLM's fused `merge_attn_states` kernel, the one cascade
attention uses to combine a shared prefix with per-request suffixes, so it costs
one kernel and allocates nothing.

The two key sets must be disjoint or the shared keys get double weight. Rather
than masking the merge after the fact, we make them disjoint *by construction*:
the sink call is asked for only the keys the band does not already cover,

    sink keys for a sequence at position t  =  [0, clamp(t - W + 1, 0, s))

which is expressible because FlashAttention's `seqused_k` is per sequence and,
during decode, one sequence carries exactly one query. Three regimes fall out
automatically and all are exact:

  * t < W       -> clamp gives 0 keys, which is correct: a band reaching back to
                   token 0 already covers the sinks, so they must not contribute
                   twice. FlashAttention's paged kernel faults outright on an
                   empty key range, so instead of asking for nothing we ask for
                   one key and force that column's log-sum-exp to -inf, giving it
                   weight exactly 0 in the merge. Bit-identical to the band alone.
  * W <= t < W+s -> clamp gives the 1..s-1 sink keys that have just fallen out of
                   the band. This is the regime a naive position mask gets wrong.
  * t >= W + s  -> all s sinks, fully disjoint from the band.

No position mask, no dynamic-shape tensor ops, and therefore safe to capture in a
full CUDA graph.

The one inexact case is a *prefill* chunk that straddles position W, because then
a single per-sequence `seqused_k` has to serve queries needing different numbers
of sinks. Such chunks are counted and warned about (`straddling_prefill_count`).
With GSM8K's ~100-token prompts and W >= 512 this never occurs.

Cost of the sink call: s keys per sequence (s = 4), against W keys for the band.
Negligible.

Two constraints worth stating plainly:

1.  The layer must keep a `FullAttentionSpec`, i.e. we must NOT pass
    `per_layer_sliding_window` to vLLM. Otherwise vLLM's sliding-window KV-cache
    manager frees the blocks that have left the window -- including block 0, which
    holds the sink tokens -- and the memory would be recycled by another request.
    Consequence: **this path measures accuracy, not memory savings.** Realising
    both at once needs sink awareness inside vLLM's KV-cache manager, which is a
    vLLM change, not a patch.
2.  We reimplement the fast path of `FlashAttentionImpl.forward` (decoder,
    non-cascade, unquantised KV, no decode-context-parallelism). Anything else
    falls back to the original implementation, so a configuration we do not
    handle silently becomes *full* attention rather than silently becoming wrong.
    `assert_sink_layers_active()` exists so that "silently full attention" cannot
    be mistaken for a result.
"""

from __future__ import annotations

import os

import torch

_active_layers: dict[str, tuple[int, int]] = {}

# Set SWA_SINK_DEBUG=1 to dump the arguments of every sink call. Only useful with
# CUDA_LAUNCH_BLOCKING=1, and slow, since it synchronises on every layer.
_DEBUG = os.environ.get("SWA_SINK_DEBUG") == "1"


def _describe_call(
    prefix, q, key_cache, cu_seqlens_q, seqused_k, sink_seqused, block_table, md
) -> None:
    """Print everything the sink FlashAttention call dereferences.

    Silent during CUDA graph capture: reading a device tensor from the host is
    illegal there ("Cannot copy between CPU and CUDA tensors during CUDA graph
    capture"), and the dummy runs that get captured are not the interesting
    calls anyway -- their KV cache is a temporary allocated by
    `profile_cudagraph_memory`, with a different geometry from the real pool.
    """
    if torch.cuda.is_current_stream_capturing():
        return
    batch = cu_seqlens_q.numel() - 1
    cu = cu_seqlens_q.tolist()
    query_lens = [cu[i + 1] - cu[i] for i in range(batch)]
    problems = []
    if cu[-1] != q.shape[0]:
        problems.append(f"cu_seqlens_q[-1]={cu[-1]} != q rows {q.shape[0]}")
    if min(query_lens) < 0:
        problems.append(f"negative query_len {min(query_lens)}")
    if block_table.shape[0] < batch:
        problems.append(f"block_table rows {block_table.shape[0]} < batch {batch}")
    if seqused_k.numel() < batch:
        problems.append(f"seq_lens {seqused_k.numel()} < batch {batch}")
    used = block_table[:batch, 0]
    if int(used.max()) >= key_cache.shape[0]:
        problems.append(
            f"block id {int(used.max())} >= pool blocks {key_cache.shape[0]}"
        )
    print(
        f"[sink-dbg] {prefix.split('.')[-3]} batch={batch} "
        f"tokens={q.shape[0]} max_q={md.max_query_len} max_k={md.max_seq_len} "
        f"qlens[min,max]=[{min(query_lens)},{max(query_lens)}] "
        f"seq_k[min,max]=[{int(seqused_k[:batch].min())},{int(seqused_k[:batch].max())}] "
        f"sink[min,max]=[{int(sink_seqused[:batch].min())},{int(sink_seqused[:batch].max())}] "
        f"nz_sink={int((sink_seqused[:batch] > 0).sum())} "
        f"bt={tuple(block_table.shape)} bt0[min,max]=[{int(used.min())},{int(used.max())}] "
        f"kv={tuple(key_cache.shape)} kstride={key_cache.stride()}"
        + ("  PROBLEMS: " + "; ".join(problems) if problems else ""),
        flush=True,
    )


# --------------------------------------------------------------------------- #
# Approach 4: SnapKV-placed sinks.
#
# Approach 3 keeps a *fixed* prefix -- the first `num_sinks` tokens. This keeps
# the same budget but spends it where the model's own attention says the useful
# material is. Phase B showed why that could matter: with a needle at token
# ~32,800, no trailing window of any affordable size reaches it, and every
# configuration that blinded more than three layers collapsed. A chosen set can
# reach it; a recency set cannot.
#
# `_SNAPKV` is None (approach 3) or a dict of the budget and the SnapKV
# hyper-parameters. `_PLANS` maps (layer prefix, sequence identity) to the
# logical blocks that layer should additionally attend to. Identity is the
# sequence's first physical block id, which is stable for its lifetime and
# unique among live sequences.
#
# **Planning is host work; consuming a plan is not.** Selection runs once per
# sequence at prefill, where a `.tolist()` costs nothing because prefill batches
# are never captured. Decode then only has to read the blocks that prefill chose,
# which `snapkv_store.PlanStore` keeps on the device and looks up by content, so
# a decode step is pure tensor work and a CUDA graph can capture it -- exactly as
# it captures approach 3.
#
# The earlier implementation rebuilt the gathered table in Python every step and
# therefore forced `enforce_eager`. That cost ~0.8 ms per cropped layer per step
# and turned a predicted 1.20x speedup into a measured 0.914x slowdown. See
# `snapkv_store` for why the lookup is keyed on the first physical block id
# rather than on the sequence's row in the batch.
#
# The smallest KV block vLLM will use. The per-layer plan buffer is sized in
# blocks and must be allocated before graph capture, when the real block size is
# not yet known; sizing it for the smallest possible block makes it large enough
# for any of them.
_MIN_BLOCK_SIZE = 16

_SNAPKV: dict | None = None
_STORES: dict[str, "object"] = {}


def configure_snapkv(
    budget_tokens: int | None,
    observation_window: int = 32,
    pool_kernel: int = 13,
    max_slots: int = 1024,
) -> None:
    """Turn SnapKV placement on (budget in tokens) or off (None).

    Must be called *before* the model is built: each cropped layer allocates its
    plan buffer in `apply_sink_attention`, which runs during construction and
    therefore before CUDA graph capture. Allocating later would put the buffer in
    the graph's private memory pool, where writes from outside the graph are not
    reliably visible.
    """
    global _SNAPKV
    _STORES.clear()
    _SNAPKV = (
        None if not budget_tokens
        else {"budget": int(budget_tokens),
              "observation_window": int(observation_window),
              "pool_kernel": int(pool_kernel),
              "max_slots": int(max_slots)}
    )


def snapkv_stats() -> dict:
    return {
        "enabled": _SNAPKV is not None,
        "config": _SNAPKV,
        "layers": len(_STORES),
        "plans": {k: v.stats() for k, v in _STORES.items()},
    }


def apply_sink_attention(
    layer,
    prefix: str,
    window: int,
    num_sinks: int,
    prefix_from_prompt: bool = False,
) -> None:
    """Rewire one already-constructed `Attention` layer to window+sink attention.

    With `prefix_from_prompt`, `num_sinks` stops being *the* prefix length and
    becomes a cap on it: each request retains `min(prompt_len, num_sinks)` initial
    tokens instead of a fixed count. See `swa_bench/prompt_lens.py` for why that is
    the principled form of the § 3.6.6 result, and for how prompt lengths reach
    this code.
    """
    # Import paths follow vLLM 0.24's own FlashAttention backend
    # (vllm/v1/attention/backends/flash_attn.py); there is no top-level
    # `vllm.attention` package in this version.
    from vllm.utils.torch_utils import (
        canonicalize_singleton_dim_strides,
        is_quantized_kv_cache,
    )
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.ops.merge_attn_states import merge_attn_states
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    from swa_bench.prompt_lens import prompt_lens

    impl = layer.impl
    original_forward = impl.forward

    # Allocated here, during model construction, because this runs before CUDA
    # graph capture. The width is in blocks and is sized for the smallest block
    # vLLM might choose; the forward slices it to the real budget once the KV
    # cache reveals the actual block size.
    if _SNAPKV is not None:
        from swa_bench.snapkv_store import PlanStore

        _STORES[prefix] = PlanStore(
            max_slots=_SNAPKV["max_slots"],
            max_blocks=max(1, _SNAPKV["budget"] // _MIN_BLOCK_SIZE),
            device=torch.device(f"cuda:{torch.cuda.current_device()}"),
        )

    def forward(
        attn_layer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:  # profiling run
            return output.fill_(0)

        unsupported = (
            attn_metadata.use_cascade
            or getattr(impl, "dcp_world_size", 1) > 1
            # FlashInferImpl has no `attn_type` (FlashAttentionImpl does).
            # Defaulting to DECODER is safe HERE and only here: Quest is
            # attached solely to layers the genome selected from
            # `layer_types == full_attention`, which are decoder layers by
            # construction. The guard exists to avoid wrapping encoder /
            # cross attention, which this model has none of on that list.
            or getattr(impl, "attn_type", AttentionType.DECODER) != AttentionType.DECODER
            or is_quantized_kv_cache(impl.kv_cache_dtype)
            or output_scale is not None
            or output_block_scale is not None
            # The band call below hardcodes `causal=True`; a per-sequence causal
            # tensor or a multimodal prefix mask would need a different mask.
            or getattr(attn_metadata, "causal", True) is not True
            or getattr(attn_metadata, "mm_prefix_range_tensor", None) is not None
            # Learned sink logits (gpt-oss `s_aux`) would double-count with ours.
            or getattr(impl, "sinks", None) is not None
        )
        if unsupported:
            # Full attention, loudly rather than wrongly. See module docstring.
            return original_forward(
                attn_layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )

        num_actual_tokens = attn_metadata.num_actual_tokens
        from swa_bench.kv_layout import split_kv_cache
        key_cache, value_cache = split_kv_cache(kv_cache)
        key_cache = canonicalize_singleton_dim_strides(key_cache)
        value_cache = canonicalize_singleton_dim_strides(value_cache)

        q = query[:num_actual_tokens]
        cu_seqlens_q = attn_metadata.query_start_loc
        seqused_k = attn_metadata.seq_lens
        block_table = attn_metadata.block_table

        descale_shape = (cu_seqlens_q.shape[0] - 1, impl.num_kv_heads)
        q_descale = (
            attn_layer._q_scale.expand(descale_shape)
            if impl.supports_quant_query_input
            else None
        )
        k_descale = attn_layer._k_scale.expand(descale_shape)
        v_descale = attn_layer._v_scale.expand(descale_shape)

        common = dict(
            q=q,
            k=key_cache,
            v=value_cache,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=attn_metadata.max_query_len,
            softmax_scale=impl.scale,
            alibi_slopes=impl.alibi_slopes,
            block_table=block_table,
            softcap=impl.logits_soft_cap,
            fa_version=impl.vllm_flash_attn_version,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            return_softmax_lse=True,
        )

        # FlashAttention-2 raises `NotImplementedError: FA2 does not support
        # num_splits > 1`, and vLLM asks for 32 whenever full CUDA graphs are
        # active on a decode step: `flash_attn.py` sets `max_num_splits =
        # attention_config.flash_attn_max_num_splits_for_cuda_graph` (default
        # 32) under `use_full_cuda_graph and num_actual_tokens <=
        # max_cudagraph_size`. This model runs `CUDAGraphMode.FULL_AND_PIECEWISE`
        # on sm80, where FA3 is unavailable, so passing the value through faults
        # every run that reaches this code -- which is every run with sinks.
        # A GPU test isolating this call is what found it.
        #
        # Clamping is behaviour-preserving: `num_splits` controls only
        # flash-decoding's split-K parallelism, and the log-sum-exp merge over
        # the splits is exact either way, so the attention output is identical.
        # It costs some decode parallelism, on a path that retains the full KV
        # cache and is therefore an accuracy-only measurement to begin with.
        # The clamp is deterministic, so a captured graph and its replay agree.
        # 0 means "let the kernel choose" and must pass through untouched.
        num_splits = attn_metadata.max_num_splits
        if num_splits > 1:
            num_splits = 1

        # (1) The band: exactly what plain SWA computes.
        out_band, lse_band = flash_attn_varlen_func(
            seqused_k=seqused_k,
            max_seqlen_k=attn_metadata.max_seq_len,
            causal=True,
            window_size=[window - 1, 0],
            scheduler_metadata=attn_metadata.scheduler_metadata,
            num_splits=num_splits,
            **common,
        )

        # (2a) SnapKV placement: plan at prefill, then attend to the chosen
        # blocks instead of the leading ones. Everything below -- the empty-range
        # guard, the merge -- is unchanged, because a gathered block table makes
        # the chosen blocks look to the kernel like a short dense sequence.
        gathered_table = None
        gathered_used = None
        snap_max_k = 0
        if _SNAPKV is not None:
            store = _STORES[prefix]
            block_size = key_cache.shape[1]
            budget_blocks = max(1, _SNAPKV["budget"] // block_size)
            if budget_blocks > store.max_blocks:
                raise RuntimeError(
                    f"KV block size {block_size} is smaller than the assumed "
                    f"minimum {_MIN_BLOCK_SIZE}; plan buffer holds "
                    f"{store.max_blocks} blocks but the budget needs "
                    f"{budget_blocks}"
                )
            snap_max_k = budget_blocks * block_size
            n_rows = block_table.shape[0]
            batch_n = cu_seqlens_q.numel() - 1

            # Whether a prefill chunk is present is *shape* metadata -- one query
            # per sequence means decode -- so this branch costs no synchronisation
            # and does not depend on any value in a device tensor. vLLM only
            # captures decode-only batches, so the host path below is never
            # inside a graph.
            if q.shape[0] != batch_n:
                from swa_bench import snapkv as _snap

                starts = cu_seqlens_q.tolist()
                lens = seqused_k.tolist()
                ids = block_table[:, 0].tolist()
                for i in range(batch_n):
                    q_lo, q_hi = starts[i], starts[i + 1]
                    seq_len = int(lens[i])
                    if q_hi - q_lo > 1 and seq_len > window:
                        # a prefill chunk: (re)plan. The last chunk has the
                        # largest seq_len and therefore wins, without vLLM
                        # telling us which.
                        obs = min(_SNAPKV["observation_window"], q_hi - q_lo)
                        keys_i = _snap.sequence_keys(
                            key_cache, block_table[i], seq_len, block_size
                        )
                        votes = _snap.observation_scores(
                            q[q_hi - obs:q_hi], keys_i, impl.scale
                        )
                        store.write(int(ids[i]), _snap.select_blocks(
                            votes, seq_len, block_size, _SNAPKV["budget"],
                            _snap.window_blocks(seq_len, window, block_size),
                            pool_kernel=_SNAPKV["pool_kernel"],
                        ))

            # Consuming the plan: device-only, static shapes, capturable.
            # A slot with no plan -- a CUDA-graph padding row, or a sequence
            # still inside its window -- comes back with length 0 and is handled
            # by the same empty-range guard approach 3 uses.
            first_block = block_table[:, 0].to(torch.int64)
            valid = seqused_k[:n_rows] > 0
            sel_blocks, sel_len = store.lookup(first_block, valid, budget_blocks)
            idx = sel_blocks.to(torch.int64).clamp_(0, block_table.shape[1] - 1)
            gathered_table = torch.gather(block_table, 1, idx)
            # every selected block is full except possibly the sequence's last,
            # which the window already reserves -- so tokens = blocks * size.
            gathered_used = (sel_len * block_size).to(seqused_k.dtype)

        # (2) The sinks the band has *lost*: keys [0, clamp(t-W+1, 0, s)).
        # A sequence of length n has its newest query at t = n-1, so
        # t - W + 1 = n - W. CUDA-graph padding entries (seq_len 0) clamp to 0 and
        # therefore never dereference a garbage block-table entry.
        sink_seqused = torch.clamp(seqused_k - window, min=0, max=num_sinks)
        if gathered_used is not None:
            sink_seqused = gathered_used

        # Per-request prefix: bound the retained prefix by this request's own
        # prompt length as well as by the cap. The elementwise minimum keeps the
        # three regimes above intact -- padding slots and sequences still inside
        # their window are already 0 here and `min` cannot raise them -- and it is
        # shape-static, so the CUDA graph story is unchanged.
        if prefix_from_prompt:
            sink_seqused = torch.minimum(
                sink_seqused,
                prompt_lens(sink_seqused.numel(), sink_seqused.device),
            )

        # FlashAttention-2's *paged* kernel cannot be asked for an empty key
        # range: with `seqused_k = 0` it reads out of bounds and the process dies
        # with an illegal memory access. `test_sink_empty_range.py` maps when --
        # a large batch containing a prefill chunk is enough -- and this is the
        # common case, not an edge case, because every sequence still inside its
        # window asks for zero sink keys.
        #
        # So ask for one key and then delete its contribution exactly, by forcing
        # that column's log-sum-exp to -inf: the merge gives it weight
        # exp(-inf - m) = 0. Cheaper and stricter than the alternative of skipping
        # the call, which would need a device-to-host sync of `sink_seqused.max()`
        # on every step and is illegal inside a CUDA graph.
        batch = cu_seqlens_q.numel() - 1
        empty = sink_seqused[:batch] == 0
        if _DEBUG:
            # With CUDA_LAUNCH_BLOCKING=1 the last line printed is the call that
            # faulted, which is the only way to see the arguments of a call that
            # only misbehaves inside the engine. Syncs on every call, so opt-in.
            _describe_call(
                prefix, q, key_cache, cu_seqlens_q, seqused_k, sink_seqused,
                block_table, attn_metadata,
            )
        sink_common = dict(common)
        if gathered_table is not None:
            sink_common["block_table"] = gathered_table
        out_sink, lse_sink = flash_attn_varlen_func(
            seqused_k=sink_seqused + empty,
            # A static bound, not a measured maximum. `int(sink_seqused.max())`
            # would synchronise and bake a value into a captured graph; the
            # budget's block count is an upper bound on any row and is constant
            # for the run, which is all the kernel needs for its launch config.
            max_seqlen_k=max(snap_max_k if gathered_used is not None
                             else num_sinks, 1),
            causal=False,
            window_size=None,
            **sink_common,
        )

        # `lse_sink` is (num_heads, total_query_tokens), so the per-sequence flag
        # has to be expanded to per token. During a pure decode step -- the only
        # kind vLLM captures in a full CUDA graph -- there is exactly one query per
        # sequence and the flag already has the right length, so no dynamic-shape
        # op is ever traced into a graph. Mixed prefill+decode steps run eagerly
        # (piecewise graphs exclude attention), where repeat_interleave is fine.
        if out_sink.shape[0] == batch:
            drop = empty
        else:
            drop = torch.repeat_interleave(empty, cu_seqlens_q.diff())
        lse_sink.masked_fill_(drop.unsqueeze(0), float("-inf"))

        # (3) Merge, with vLLM's own fused kernel -- the same one cascade
        # attention uses to combine a shared prefix with a per-request suffix.
        #
        # A -inf lse (the sequences whose band already covers the sinks, marked
        # above) is dropped exactly -- verified on the CUDA kernel actually
        # selected here, not just on the readable Triton one.
        #
        # What the kernel does *not* do is tolerate a NaN partial output: it
        # multiplies by a zero weight and NaN * 0 is still NaN. The one-key call
        # above should always return finite values, so this scrub is belt and
        # braces against FlashAttention leaving garbage in a row we are discarding
        # anyway. In place, one kernel, no allocation.
        out_sink.nan_to_num_()

        # Everything here is shape-static and allocation-free, which matters for
        # two reasons: it is safe to capture in a CUDA graph, and vLLM's memory
        # profiler never sees this code (the profiling run returns early above at
        # `attn_metadata is None`), so any transient we allocated would be
        # invisible to the KV-cache sizing and could push a real batch off the
        # end of the pool. The previous PyTorch merge allocated several float32
        # tensors the size of the activation -- 134 MB each for an 8192-token
        # prefill chunk, per cropped layer, per step.
        merge_attn_states(
            output[:num_actual_tokens],
            out_band,
            lse_band,
            out_sink,
            lse_sink,
        )
        return output

    impl.forward = forward
    _active_layers[prefix] = (window, num_sinks)
    kind = f"prefix = min(prompt_len, {num_sinks})" if prefix_from_prompt else (
        f"sinks = {num_sinks}"
    )
    print(f"[swa+sink] {prefix}: window = {window} tokens, {kind}", flush=True)


def active_layers() -> dict[str, tuple[int, int]]:
    return dict(_active_layers)


def assert_sink_layers_active(expected: int) -> None:
    """Fail loudly if the patch did not land on every intended layer.

    Without this, a refactor upstream turns the experiment into a silent
    full-attention rerun that looks like a spectacular accuracy result.
    """
    if len(_active_layers) != expected:
        raise RuntimeError(
            f"sink attention active on {len(_active_layers)} layers, expected "
            f"{expected}: {sorted(_active_layers)}"
        )


def assert_snapkv_stores(expected: int) -> None:
    """Fail loudly if plan buffers were not allocated for every cropped layer.

    They are allocated in `apply_sink_attention`, so `configure_snapkv` has to
    run *before* the model is built. Getting that order wrong used to surface as
    a `KeyError` inside the attention forward, several minutes into a run; this
    turns it into an immediate, legible failure.
    """
    if _SNAPKV is None:
        raise RuntimeError("snapkv budget requested but configure_snapkv never ran")
    if len(_STORES) != expected:
        raise RuntimeError(
            f"snapkv plan buffers on {len(_STORES)} layers, expected {expected}. "
            "configure_snapkv must be called before the model is constructed, "
            "because the buffers must exist before CUDA graph capture."
        )
