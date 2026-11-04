"""Publish each in-flight request's *prompt length* to the attention layers.

Why this exists. The retained-prefix arm of § 3.6.6 wins because the prefix is
long enough to contain the question (256 tokens against GSM8K's 88-token mean),
and that 256 is the only tuned constant left in the winning configuration. It was
read off one dataset's prompt-length histogram, so it does not transfer: a task
with 2000-token prompts would need a different value, and a task with 20-token
prompts would waste keys on padding.

The principled version needs no constant at all. Every request already knows its
own prompt length, so a cropped layer can retain exactly `[0, prompt_len)` --
"attend to the question, and to the last W tokens of your own reasoning". That is
Lambda-shaped attention with the prefix set per request instead of globally.

The obstacle is purely plumbing: `sink_attention` runs inside the attention
layer, which sees `AttentionMetadata` (sequence lengths, block tables) and has no
notion of how much of a sequence was prompt. vLLM does track it, in
`InputBatch.num_prompt_tokens_cpu_tensor`, indexed by the same request slots the
attention metadata uses. So we copy that row to the device once per forward pass
and hand the attention layers a view of it.

Cost: one int32 H2D copy of `num_reqs` elements per step, from a pinned buffer,
i.e. ~512 bytes. It is issued on the same stream as the rest of the step, so the
value the attention layers read is always this step's.

CUDA-graph safety. The buffer is allocated once and only ever written in place,
so its address is stable and it can be baked into a captured graph. Slots beyond
`num_reqs` keep whatever a previous, larger batch left there; that is harmless
because such slots have `seq_len == 0` in the attention metadata, and the
consumer takes an elementwise minimum with a quantity that is already 0 there.
Nothing here allocates or synchronises, and the dummy runs used for capture and
for memory profiling never reach it.
"""

from __future__ import annotations

import torch

_buffer: torch.Tensor | None = None
_installed = False


def install() -> None:
    """Wrap `GPUModelRunner._prepare_inputs` so it publishes prompt lengths.

    `_prepare_inputs` is the right seam because it is the one method that runs
    exactly once per forward pass, after the request slots for that pass are
    final and before any attention layer executes.
    """
    global _installed
    if _installed:
        return

    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    original = GPUModelRunner._prepare_inputs

    def _prepare_inputs(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        global _buffer
        source = self.input_batch.num_prompt_tokens_cpu_tensor
        if _buffer is None:
            _buffer = torch.zeros(
                source.numel(), dtype=torch.int32, device=self.device
            )
        num_reqs = self.input_batch.num_reqs
        _buffer[:num_reqs].copy_(source[:num_reqs], non_blocking=True)
        return result

    GPUModelRunner._prepare_inputs = _prepare_inputs
    _installed = True
    print("[prefix] per-request prompt lengths published to attention layers",
          flush=True)


def prompt_lens(size: int, device: torch.device) -> torch.Tensor:
    """Prompt length per request slot, `size` entries, int32, on `device`.

    Returns zeros before the first real forward pass, which is exactly right for
    the profiling and CUDA-graph-capture runs that get there first: a prefix of
    length 0 is plain sliding window, so a dummy run cannot fault on this path.
    """
    global _buffer
    if _buffer is None:
        _buffer = torch.zeros(size, dtype=torch.int32, device=device)
    if _buffer.numel() < size:  # max_num_reqs grew; should not happen
        raise RuntimeError(
            f"prompt-length buffer holds {_buffer.numel()} slots, asked for {size}"
        )
    return _buffer[:size]


def installed() -> bool:
    return _installed
