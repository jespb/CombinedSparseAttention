"""Turn selected full-attention layers into sliding window attention in vLLM.

No weights change: sliding window attention with window W simply means every
query attends to the last W key positions instead of all of them, i.e. we crop
the attention matrix to a band. vLLM's `Attention` layer already implements
this via its `per_layer_sliding_window` argument (it also shrinks that layer's
KV cache accordingly), but `Qwen3NextAttention` -- the attention block Qwen3.5
reuses for its `full_attention` layers -- never passes it.

So we swap the `Attention` symbol inside the `qwen3_next` module for a factory
that injects the window for the layers we want cropped. The layer index comes
from the module prefix vLLM builds while constructing the model
("...layers.3.self_attn.attn"), which is the same index used by `layer_types`.

This must run inside the process that builds the model, before `LLM(...)`.

Two mutually exclusive ways to crop a layer:

* `num_sinks == 0` -- plain sliding window, via vLLM's own
  `per_layer_sliding_window`. The layer gets a `SlidingWindowSpec`, so its KV
  cache shrinks too: this is the arm that measures *both* accuracy and memory.
* `num_sinks > 0` -- window + a retained prefix of `num_sinks` initial tokens,
  via `sink_attention.apply_sink_attention`. Here we must *not* pass
  `per_layer_sliding_window`, because vLLM's sliding-window KV manager would
  free block 0 -- the very tokens the prefix needs. See `sink_attention` for why
  that makes this arm an accuracy-only measurement. With `prefix_from_prompt`
  the retained prefix is `min(prompt_len, num_sinks)` per request rather than a
  fixed count, which is the training-free configuration that wins in § 3.6.6
  without the tuned constant (`prompt_lens.py`).
"""

from __future__ import annotations

_PATCH_MARKER = "_swa_bench_patched"

# Which layers the factory actually cropped, so a monkeypatch that stopped
# applying (upstream rename, model no longer reusing Qwen3NextAttention) fails
# loudly instead of silently reporting baseline numbers as SWA numbers.
_cropped_layers: dict[int, int] = {}


def cropped_layers() -> dict[int, int]:
    return dict(_cropped_layers)


def assert_layers_cropped(expected: dict[int, int]) -> None:
    """Fail unless exactly the intended layers got exactly the intended windows."""
    if _cropped_layers != expected:
        raise RuntimeError(
            "sliding-window patch did not land as intended: cropped "
            f"{sorted(_cropped_layers.items())}, expected {sorted(expected.items())}"
        )


def apply_sliding_window_patch(
    windows: dict[int, int],
    num_sinks: int = 0,
    prefix_from_prompt: bool = False,
) -> None:
    """Crop layer `i` to a window of `windows[i]` tokens. No-op if empty."""
    if not windows:
        return

    if prefix_from_prompt:
        # Must be installed before the model runner class is used, i.e. here.
        from swa_bench.prompt_lens import install

        install()

    import importlib

    from vllm.model_executor.models.utils import extract_layer_index

    from swa_bench.sink_attention import apply_sink_attention

    # Every model module whose full-attention layers we crop; each builds its layers
    # from a module-level `Attention` symbol. Gemma 4 passes `per_layer_sliding_window`
    # itself (None on its full-attention layers), which the injection below overrides.
    for name in ("qwen3_next", "gemma4", "gpt_oss"):
        module = importlib.import_module(f"vllm.model_executor.models.{name}")
        if not getattr(module.Attention, _PATCH_MARKER, False):
            module.Attention = _factory(module.Attention, windows, num_sinks, prefix_from_prompt,
                                        extract_layer_index, apply_sink_attention)


def _factory(original_attention, windows, num_sinks, prefix_from_prompt,
             extract_layer_index, apply_sink_attention):

    def attention_with_sliding_window(*args, prefix: str = "", **kwargs):
        window = windows.get(extract_layer_index(prefix))
        from swa_bench import quest_attention

        if window is not None and num_sinks == 0 and not quest_attention.enabled():
            kwargs["per_layer_sliding_window"] = window
            print(f"[swa] {prefix}: sliding window = {window} tokens", flush=True)
        layer = original_attention(*args, prefix=prefix, **kwargs)
        if window is not None:
            from swa_bench import quest_attention

            if quest_attention.enabled():
                quest_attention.apply_quest_attention(layer, prefix, window, num_sinks)
            elif num_sinks > 0:
                apply_sink_attention(
                    layer, prefix, window, num_sinks, prefix_from_prompt
                )
            _cropped_layers[extract_layer_index(prefix)] = window
        return layer

    setattr(attention_with_sliding_window, _PATCH_MARKER, True)
    return attention_with_sliding_window
