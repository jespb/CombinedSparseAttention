"""Device-resident SnapKV plans, so consuming a plan costs no host work.

The first implementation of approach 4 kept plans in a Python dict and rebuilt
the gathered block table every decode step. That is why it forced
`enforce_eager`: a captured CUDA graph replays a fixed sequence of kernel
launches against fixed pointers, and none of `.tolist()`, a Python loop, or a
freshly allocated output tensor survives replay. Measured cost: ~0.8 ms per
cropped layer per decode step, which turned a predicted 1.20x into a measured
0.914x.

None of that host work is necessary. SnapKV plans **once, at prefill**, and the
chosen blocks do not move afterwards -- the prompt's KV blocks are already
allocated and the selection is not revisited. So the per-step job is only "read
a fixed set of block ids", which is exactly what approach 3 does with vLLM's own
block table, and it captures for the same reason.

**Lookup is by content, not by slot.** The obvious design -- a buffer indexed by
the sequence's row in the batch -- breaks because vLLM V1 compacts its batch when
requests finish, so a sequence's row index moves between steps. Approach 3 never
notices because it only ever reads buffers vLLM itself maintains. Rather than
mirror vLLM's compaction (which would mean patching the model runner), this
stores plans against the sequence's **first physical KV block id** and finds the
row with a device-side comparison. That id is stable for the sequence's lifetime
and unique among live sequences, and it is already what the host implementation
used for identity -- the only change is that the comparison happens on the GPU.

The lookup is `[batch, max_slots]` of int64 equality, a few hundred thousand
elements at most, then two `index_select`s. Shapes depend only on `max_slots`
and the budget, both fixed for a run, so a graph can capture it.
"""

from __future__ import annotations

import torch


class PlanStore:
    """One layer's SnapKV plans, resident on the device.

    `write` runs at prefill and may do host work freely -- prefill batches are
    never captured. `lookup` runs on every step and touches the host not at all.
    """

    def __init__(
        self,
        max_slots: int,
        max_blocks: int,
        device: torch.device,
    ) -> None:
        self.max_slots = int(max_slots)
        self.max_blocks = int(max_blocks)
        # -1 cannot collide with a physical block id, so an unwritten slot never
        # matches a live sequence.
        self.keys = torch.full(
            (self.max_slots,), -1, dtype=torch.int64, device=device
        )
        self.blocks = torch.zeros(
            (self.max_slots, self.max_blocks), dtype=torch.int32, device=device
        )
        self.lengths = torch.zeros(
            (self.max_slots,), dtype=torch.int32, device=device
        )
        # Host-side mirror of slot ownership. Kept so `write` never has to read
        # `keys` back off the device to find a free row.
        self._slot_of: dict[int, int] = {}
        self._key_at: dict[int, int] = {}
        self._next = 0
        self.writes = 0

    def write(self, key: int, logical_blocks: list[int]) -> None:
        """Record the blocks sequence `key` should additionally attend to.

        `logical_blocks` are 0-based indices into that sequence's own block
        table, ascending, as `snapkv.select_blocks` returns them.
        """
        key = int(key)
        slot = self._slot_of.get(key)
        if slot is None:
            slot = self._next % self.max_slots
            self._next += 1
            evicted = self._key_at.get(slot)
            if evicted is not None:
                self._slot_of.pop(evicted, None)
            self._key_at[slot] = key
            self._slot_of[key] = slot

        n = min(len(logical_blocks), self.max_blocks)
        row = torch.zeros(self.max_blocks, dtype=torch.int32)
        if n:
            row[:n] = torch.tensor(logical_blocks[:n], dtype=torch.int32)
        self.blocks[slot].copy_(row)
        self.lengths[slot] = n
        self.keys[slot] = key
        self.writes += 1

    def lookup(
        self,
        first_block: torch.Tensor,
        valid: torch.Tensor,
        width: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Plans for the sequences whose first physical block ids are given.

        `first_block` is `[n]` int64, `valid` is `[n]` bool (False for CUDA-graph
        padding slots and for sequences with no plan yet). Returns
        `(blocks[n, width] int32, lengths[n] int32)`, with length 0 wherever
        there is no plan -- which the caller's empty-range guard already handles.

        Pure device work, static shapes: capturable.
        """
        match = self.keys.unsqueeze(0).eq(first_block.unsqueeze(1))   # [n, slots]
        hit = match.any(dim=1) & valid
        # argmax over a float cast: bool argmax is not supported everywhere, and
        # row 0 is a harmless default because `hit` zeroes its length anyway.
        row = match.to(torch.float32).argmax(dim=1)
        blocks = self.blocks.index_select(0, row)[:, :width]
        lengths = self.lengths.index_select(0, row) * hit.to(torch.int32)
        return blocks, lengths

    def stats(self) -> dict:
        return {
            "slots": self.max_slots,
            "max_blocks": self.max_blocks,
            "live": len(self._slot_of),
            "writes": self.writes,
        }
