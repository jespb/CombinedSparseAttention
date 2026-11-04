"""The attention-layer encoding.

A model's attention configuration is described by one bit per *full-attention*
layer, ordered by layer index:

    '1' -> keep the layer as full (global) attention
    '0' -> replace it with sliding window attention

Qwen3.5-4B has 32 layers of which 8 are `full_attention` (the rest are Gated
DeltaNet linear-attention layers, which have no attention matrix to crop), so
its encoding is 8 bits wide: '11111111' is the stock model, '00000000' is the
all-sliding variant.
"""

from __future__ import annotations

from transformers import AutoConfig

FULL_ATTENTION = "full_attention"


def text_config(config) -> object:
    """Qwen3.5 is a VL model: the layer list lives under `text_config`."""
    return getattr(config, "text_config", config)


def load_layer_types(model: str) -> list[str]:
    """Read the per-layer attention types straight from the model config."""
    config = AutoConfig.from_pretrained(model, trust_remote_code=True)
    layer_types = getattr(text_config(config), "layer_types", None)
    if not layer_types:
        raise RuntimeError(
            f"{model} has no `layer_types` in its config, so there is no way to "
            f"tell which layers use full attention."
        )
    return list(layer_types)


def full_attention_layers(layer_types: list[str]) -> list[int]:
    """Indices of the layers that carry a full attention matrix."""
    return [i for i, kind in enumerate(layer_types) if kind == FULL_ATTENTION]


def baseline_encoding(n_bits: int) -> str:
    return "1" * n_bits


def all_sliding_encoding(n_bits: int) -> str:
    return "0" * n_bits


def validate_encoding(encoding: str, n_bits: int) -> str:
    encoding = encoding.strip()
    if len(encoding) != n_bits or set(encoding) - {"0", "1"}:
        raise ValueError(
            f"Encoding {encoding!r} must be exactly {n_bits} characters of '0'/'1' "
            f"(one bit per full-attention layer)."
        )
    return encoding


# How a single window budget is distributed over the cropped layers. All
# schedules are *budget-matched*: the mean window over cropped layers equals the
# requested `window`, so a schedule only changes the allocation, never the total.
# Motivated by 3.2 of the write-up: layer sensitivity is strongly non-uniform
# (cropping layers 3 and 7 costs 2.4 points, layer 11 alone costs 4.8), so a
# uniform window is very unlikely to be the best use of a fixed budget.
SCHEDULES = ("uniform", "graduated", "inverse")


def schedule_windows(count: int, window: int, schedule: str) -> list[int]:
    """`count` windows averaging `window`, ordered from earliest cropped layer.

    * uniform    -> every layer gets `window`
    * graduated  -> linearly increasing, from window/2 at the earliest cropped
                    layer to 3*window/2 at the latest: spend the budget where the
                    accuracy measurements say attention matters.
    * inverse    -> the same ramp reversed, as the control. If `graduated` beats
                    `uniform` it must be for the reason claimed, so the mirror
                    image has to be *worse*, not merely different.
    """
    if schedule not in SCHEDULES:
        raise ValueError(f"Unknown schedule {schedule!r}; pick one of {SCHEDULES}")
    if schedule == "uniform" or count == 1:
        return [window] * count
    # Fractions symmetric about 1.0, so the mean is exactly `window` before
    # rounding, whatever `count` is.
    step = 1.0 / (count - 1)
    fractions = [0.5 + i * step for i in range(count)]
    if schedule == "inverse":
        fractions.reverse()
    # At least one block of KV, or the layer degenerates into attending to itself.
    return [max(16, round(window * f)) for f in fractions]


def layer_windows(
    encoding: str,
    full_layers: list[int],
    window: int,
    schedule: str = "uniform",
) -> dict[int, int]:
    """Map layer index -> sliding window size, for the '0' bits only.

    Layers that stay full attention are absent from the mapping, which is how
    the vLLM patch knows to leave them alone.
    """
    validate_encoding(encoding, len(full_layers))
    cropped = [layer for bit, layer in zip(encoding, full_layers) if bit == "0"]
    return dict(zip(cropped, schedule_windows(len(cropped), window, schedule)))


def describe(
    encoding: str,
    full_layers: list[int],
    window: int | None,
    schedule: str = "uniform",
) -> str:
    swa = [layer for bit, layer in zip(encoding, full_layers) if bit == "0"]
    if not swa:
        return f"{encoding}: all {len(full_layers)} full-attention layers unchanged"
    if schedule == "uniform" or window is None:
        windows = f"window={window}"
    else:
        windows = (
            f"{schedule} windows="
            f"{schedule_windows(len(swa), window, schedule)} (mean {window})"
        )
    return (
        f"{encoding}: layers {swa} switched to sliding window attention "
        f"({windows}); layers "
        f"{[l for l in full_layers if l not in swa]} kept full"
    )


# --------------------------------------------------------------------------- #
# Phase 2: one window per full-attention layer
# --------------------------------------------------------------------------- #
#
# Phase 1 described a configuration as a bitmask plus a single window budget
# shared by every cropped layer. Phase 2 gives each layer its own window, so a
# candidate is a vector of exponents, one per full-attention layer, ordered by
# layer index:
#
#     [16, 16, 16, 16, 16, 16, 16, 13]  ->  layer 31 cropped to 2**13 tokens,
#                                           layers 3..27 left at full attention
#
# `KMAX` is the top of the ladder and means "full attention": the layer is left
# unpatched rather than given a 2**16 window. That is not a rounding decision --
# a 65536-token window under a 73728-token max_model_len is *not* full attention
# for the tail of a long generation, and it would also put the layer on vLLM's
# sliding-window KV path. The search never evaluates KMAX (it is the known-good
# upper bound of the bisection), so the two readings never have to agree.

KMAX = 16
KMIN = 0


def baseline_vector(n_layers: int) -> list[int]:
    """Full attention everywhere: the point the search starts from."""
    return [KMAX] * n_layers


def validate_vector(exponents, n_layers: int) -> list[int]:
    exponents = [int(k) for k in exponents]
    if len(exponents) != n_layers:
        raise ValueError(
            f"Window vector {exponents} must have exactly {n_layers} entries "
            f"(one per full-attention layer)."
        )
    out_of_range = [k for k in exponents if not KMIN <= k <= KMAX]
    if out_of_range:
        raise ValueError(
            f"Exponents {out_of_range} are outside [{KMIN}, {KMAX}]; an entry is "
            f"a power of two, so {KMAX} means a 2**{KMAX} window (full attention)."
        )
    return exponents


def vector_windows(exponents: list[int], full_layers: list[int]) -> dict[int, int]:
    """Map layer index -> window in tokens, for the cropped layers only.

    Layers at `KMAX` are absent, which is how `vllm_patch` knows to leave them
    alone -- the same convention as the phase-1 bitmask.
    """
    validate_vector(exponents, len(full_layers))
    return {
        layer: 2**k
        for layer, k in zip(full_layers, exponents)
        if k < KMAX
    }


def vector_bits(exponents: list[int]) -> str:
    """The phase-1 bitmask this vector corresponds to ('1' = untouched layer)."""
    return "".join("1" if k >= KMAX else "0" for k in exponents)


def vector_tag(exponents: list[int]) -> str:
    """Filename-safe identity of a candidate, e.g. 'k16.16.16.16.16.16.16.13'."""
    return "k" + ".".join(str(k) for k in exponents)


def describe_vector(exponents: list[int], full_layers: list[int]) -> str:
    windows = vector_windows(exponents, full_layers)
    if not windows:
        return (
            f"{vector_tag(exponents)}: all {len(full_layers)} full-attention "
            f"layers unchanged (baseline)"
        )
    cropped = ", ".join(f"L{layer}={window}" for layer, window in windows.items())
    untouched = [layer for layer in full_layers if layer not in windows]
    return (
        f"{vector_tag(exponents)}: {cropped}"
        + (f"; full at {untouched}" if untouched else "")
    )
