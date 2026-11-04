"""Remembering which sink plan belongs to which sequence, across decode steps.

Approach 4 plans its sinks once, at prefill (see `dynamic_sinks` for why), and
then every decode step has to find the plan again. That is harder than it sounds:
`FlashAttentionImpl.forward` is handed a batch of rows and no request ids. It
knows each row's sequence length and its block table, and nothing else about who
the row is.

The identity used here is **the first physical block id of the row's block
table**. vLLM allocates a sequence's KV blocks and keeps them for that
sequence's lifetime, so while a sequence lives, its first block id names it. The
id is reused after the sequence finishes, which would be a correctness problem if
a plan could outlive its sequence -- and the reason it cannot is the ordering of
vLLM's own pipeline: every sequence prefills before it decodes, and prefill
overwrites the entry. A row that inherits a recycled block id therefore always
gets its own plan written before anything reads one.

`prompt_len` is stored alongside as a cheap consistency check. A row whose
sequence is *shorter* than the prompt the plan was built for cannot be the same
sequence, and that mismatch is counted rather than silently used: `stats()`
reports it, and `assert_healthy` turns a nonzero count into a failure. Silently
attending to another request's key blocks would be a correctness bug that looked
like a small accuracy loss, which is the failure mode this whole module exists to
prevent.

No CUDA, no vLLM: bookkeeping only, so it is testable on a CPU.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field

from swa_bench.dynamic_sinks import SinkPlan
from swa_bench.sink_ranges import ranges_to_blocks

# How many sequences' plans to keep. The bound exists so a long-running engine
# cannot grow this dictionary without limit; it is far above any batch vLLM will
# schedule, so eviction only ever touches finished sequences.
DEFAULT_CAPACITY = 4096


@dataclass
class _Entry:
    plan: SinkPlan
    blocks: list[int]
    prompt_len: int


@dataclass
class PlanStore:
    """Sink plans keyed by a sequence's first physical KV block id."""

    block_size: int
    capacity: int = DEFAULT_CAPACITY
    _entries: OrderedDict = field(default_factory=OrderedDict, repr=False)
    hits: int = 0
    misses: int = 0
    stale: int = 0

    # ---------------------------------------------------------------- writing
    def record(self, identity: int, plan: SinkPlan, prompt_len: int) -> None:
        """Store the plan for the sequence whose first block id is `identity`.

        Called at prefill. Overwrites any previous entry under the same id,
        which is what makes block-id reuse safe.
        """
        blocks = ranges_to_blocks(plan.ranges, self.block_size)
        self._entries[identity] = _Entry(plan, blocks, prompt_len)
        self._entries.move_to_end(identity)
        while len(self._entries) > self.capacity:
            self._entries.popitem(last=False)

    def forget(self, identity: int) -> None:
        self._entries.pop(identity, None)

    def clear(self) -> None:
        self._entries.clear()
        self.hits = self.misses = self.stale = 0

    # ---------------------------------------------------------------- reading
    def selections_for(
        self, first_block_ids: list[int], seq_lens: list[int]
    ) -> list[list[int]]:
        """Per-row logical sink blocks, in batch-row order.

        A row with no plan, or with a plan that cannot belong to it, gets an
        empty selection -- which the kernel path handles as "no sink call for
        this sequence", exactly as a sequence still inside its window does.
        Never another row's plan.
        """
        selections: list[list[int]] = []
        for identity, seq_len in zip(first_block_ids, seq_lens):
            entry = self._entries.get(identity)
            if entry is None:
                self.misses += 1
                selections.append([])
                continue
            if seq_len < entry.prompt_len:
                # Shorter than the prompt the plan was built for: this cannot be
                # the same sequence, so the block id has been recycled and the
                # plan is stale.
                self.stale += 1
                selections.append([])
                continue
            self.hits += 1
            # A plan may name blocks past the end of a shorter-than-expected
            # sequence only if it is stale, which is handled above; clip anyway
            # so a malformed plan cannot index outside the block table.
            last_block = (seq_len - 1) // self.block_size if seq_len else -1
            selections.append([b for b in entry.blocks if b <= last_block])
        return selections

    def get(self, identity: int) -> SinkPlan | None:
        entry = self._entries.get(identity)
        return entry.plan if entry else None

    # ------------------------------------------------------------ diagnostics
    def __len__(self) -> int:
        return len(self._entries)

    def stats(self) -> dict:
        return {
            "tracked": len(self._entries),
            "hits": self.hits,
            "misses": self.misses,
            "stale": self.stale,
        }

    def assert_healthy(self) -> None:
        """Fail if any row ever had to be served a stale plan.

        A stale hit means a block id was reused while a plan for it was still
        stored, i.e. the assumption this module rests on does not hold on this
        vLLM build. Better to stop than to publish numbers produced by a layer
        attending to another request's context.
        """
        if self.stale:
            raise RuntimeError(
                f"sink plan store saw {self.stale} stale identities: a KV block "
                f"id was reused while a plan for it was still held, so keying "
                f"plans on the first block id is not safe on this build. "
                f"stats={self.stats()}"
            )
