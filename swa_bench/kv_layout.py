"""Reading vLLM's paged KV cache, across the layouts vLLM has used.

Quest and the sink path both read the paged cache directly -- Quest to compute
each page's min/max bound, both to gather the selected keys and values. That
makes them dependent on a layout vLLM is free to change, and it did.

    vLLM 0.24 (A100 era, FlashAttention-2)
        (num_blocks, 2, block_size, num_kv_heads, head_size)
        K and V are separate along dim 1, so `kv_cache.unbind(1)` splits them.

    vLLM 0.27 (FlashAttentionBackend.get_kv_cache_shape)
        (num_blocks, num_kv_heads, block_size, 2 * head_size)
        "K and V are packed into the content dim: logical (B, H, N, 2*D)."
        dim 1 is now the head axis, so `unbind(1)` returns num_kv_heads
        tensors -- on Ornith at TP=4 that is ONE, and the caller dies with
        "not enough values to unpack (expected 2, got 1)".

Everything downstream -- `gather_tokens`, `QuestState`, and the Triton kernels,
which take strides explicitly and document "caches [nb, bs, H, d] (strided views
ok)" -- wants `[num_blocks, block_size, num_kv_heads, head_size]`. So this module
is the single place that knows the physical layout, and it returns views in that
logical shape. No copy: slicing the last dim and permuting are both views, and
the kernels read `.stride()` rather than assuming contiguity.

Getting this wrong does not raise. It silently reads the wrong bytes and returns
accuracy numbers that look plausible, which is the most expensive failure mode
this project has -- see the `num_sinks` and `snapkv_budget` cache-key incidents
in `results.run_filename`. Hence `assert_kv_layout_sane` and the equivalence
check in `tests/test_kv_layout.py`.
"""

from __future__ import annotations

import torch


def split_kv_cache(kv_cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (key_cache, value_cache), each a view shaped [nb, block_size, H, d]."""
    if kv_cache.ndim == 5:
        # (num_blocks, 2, block_size, H, d) -- K and V separate along dim 1.
        key_cache, value_cache = kv_cache.unbind(1)
        return key_cache, value_cache

    if kv_cache.ndim == 4:
        # (num_blocks, H, block_size, 2*d) -- K and V packed in the content dim.
        packed = kv_cache.shape[-1]
        if packed % 2:
            raise RuntimeError(
                f"KV cache last dim {packed} is odd, so it cannot be a packed "
                f"(K|V) pair; layout {tuple(kv_cache.shape)} is unrecognised."
            )
        d = packed // 2
        # Slice first, THEN permute: slicing the content dim keeps the head and
        # token axes intact, and permute only relabels them. Both are views.
        key_cache = kv_cache[..., :d].permute(0, 2, 1, 3)
        value_cache = kv_cache[..., d:].permute(0, 2, 1, 3)
        return key_cache, value_cache

    raise RuntimeError(
        f"unrecognised KV cache layout {tuple(kv_cache.shape)} "
        f"({kv_cache.ndim} dims); expected 5 (vLLM 0.24) or 4 (vLLM 0.27)."
    )


def assert_kv_layout_sane(key_cache: torch.Tensor, value_cache: torch.Tensor,
                          num_kv_heads: int, head_size: int, block_size: int,
                          where: str = "") -> None:
    """Fail loudly if the split did not produce what the kernels assume.

    A wrong layout produces no exception downstream, only wrong numbers, so this
    is checked once per layer at construction rather than trusted.
    """
    for name, cache in (("key", key_cache), ("value", value_cache)):
        if cache.ndim != 4:
            raise RuntimeError(f"{where}: {name}_cache is {cache.ndim}-D, expected 4")
        _, bs, h, d = cache.shape
        if (bs, h, d) != (block_size, num_kv_heads, head_size):
            raise RuntimeError(
                f"{where}: {name}_cache is [nb, {bs}, {h}, {d}] but the layer has "
                f"block_size={block_size}, num_kv_heads={num_kv_heads}, "
                f"head_size={head_size}. The KV layout changed under us; reading "
                f"it anyway would return plausible-looking wrong numbers."
            )
