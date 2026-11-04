"""Query-aware page top-k attention (Quest, Tang et al. 2024) for cropped layers.

SnapKV chooses the kept tokens once, at prefill, from the prompt's last 32
queries. On multi-fact tasks the facts a later step needs are not the ones the
question points at, and on the 27B that cost 7-11 pp held out. Quest re-chooses
at *every* decode step, per KV head, with the current query:

  1. The KV cache is split into pages of `page_size` tokens. Each page keeps the
     element-wise min and max of its keys (two vectors per page and KV head).
  2. A page's score is an upper bound on q.k over its keys:
         sum_d max(q_d * min_d, q_d * max_d) = q+ . max + q- . min
     taken as the max over the query heads that share the KV head (GQA).
  3. The top `budget // page_size` pages, plus the pinned leading pages
     (`num_sinks`) and the recent window, are gathered and attended to exactly,
     in one softmax -- no band/sink merge, and no FlashAttention windowed kernel
     (which costs ~5x more per key than the full path on these GPUs).

Scoring reads 2 vectors per page instead of 2 * page_size, so a step reads about
1/page_size of the full KV plus the budget. The full KV cache stays resident:
any page may be chosen later. This arm saves time, not memory.

Offload is *measured, not implemented*: every selection updates a per-(page, KV
head) last-used step, and hits are counted for several lifetimes (TTL). A page
is a hit under TTL X if it was selected within the last X decode steps of that
layer, which is what a GPU-resident cache with that eviction lifetime would have
held. `stats()` reports hit rates and the PCIe bytes a miss would cost.

Decode steps are static-shape and allocation-bounded, so they capture in a CUDA
graph. A batch containing a prefill chunk runs vLLM's own full attention (eager;
vLLM never captures those) and fills the page summaries for the prompt.
"""

from __future__ import annotations

import torch

_CONFIG: dict | None = None
_LAYERS: dict[str, "QuestState"] = {}
# Lifetimes, in decode steps of one layer, for which hit rates are counted.
TTLS = (16, 64, 256, 1024, 4096)


def configure_quest(budget_tokens: int | None, page_size: int = 16,
                    track_offload: bool = False, per_layer: dict | None = None,
                    fused: bool = False, refresh: int = 0) -> None:
    """Turn Quest selection on for every cropped layer (budget in tokens), or off.

    `track_offload` enables the per-page last-used bookkeeping behind the TTL
    hit rates. It costs ~0.3 ms per layer per step, so speed runs leave it off.
    """
    global _CONFIG
    _LAYERS.clear()
    _CONFIG = None if not budget_tokens else {
        "budget": int(budget_tokens), "page_size": int(page_size),
        "track_offload": bool(track_offload),
        "per_layer": {int(k): int(v) for k, v in (per_layer or {}).items()},
        # fused Triton decode (summarise + split-K paged attention); same
        # selection, 2.3-2.8x faster per layer-step, closer to fp32
        "fused": bool(fused),
        # re-select pages only every `refresh` decode steps per sequence (0 = every
        # step); window widened between refreshes (quest_kernels.decode_refresh)
        "refresh": int(refresh)}


def budget_char(budget: int) -> str:
    """One filename character per budget: '0'..'4' for 256..4096 (the original
    code, so earlier result names are unchanged), 'a'..'c' for 32..128."""
    import math
    e = int(math.log2(budget))
    return str(e - 8) if e >= 8 else "abc"[e - 5]


def budget_code(windows: list[int], budgets: list[int], full_layers: list[int]):
    """Per-layer budgets -> (filename code, {layer: tokens}). One character per
    full-attention layer: log2(budget) - 8, or 'x' where the layer stays full.
    The same encoding the pair-mode search writes, so results are shared."""
    code = "".join("x" if k >= 16 else budget_char(bud) for k, bud in zip(windows, budgets))
    bmap = {layer: int(bud) for layer, k, bud in zip(full_layers, windows, budgets) if k < 16}
    return code, bmap


def enabled() -> bool:
    return _CONFIG is not None


def stats() -> dict:
    return {"config": _CONFIG, "layers": {k: v.stats() for k, v in _LAYERS.items()}}


# ---------------------------------------------------------------- pure tensor core

def page_minmax(keys: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Min and max over the token axis, ignoring invalid tokens.

    `keys` is [..., page_size, H, d], `valid` broadcastable to [..., page_size, 1, 1].
    A page with no valid token gets (+inf, -inf), whose score is -inf-ish and is
    masked anyway.
    """
    big = torch.finfo(keys.dtype).max
    mn = torch.where(valid, keys, torch.full_like(keys, big)).amin(dim=-3)
    mx = torch.where(valid, keys, torch.full_like(keys, -big)).amax(dim=-3)
    return mn, mx


def page_scores(q: torch.Tensor, mn: torch.Tensor, mx: torch.Tensor, group: int) -> torch.Tensor:
    """Quest's upper bound, max over each KV head's query group.

    q: [B, Hq, d]; mn, mx: [H, B, P, d]  ->  [B, H, P] (float32). bf16 matmuls
    (fp32 accumulate): the scores only rank pages.
    """
    b, hq, d = q.shape
    h = hq // group
    qg = q.view(b, h, group, d).transpose(0, 1)             # [H, B, G, d]
    qp, qn = qg.clamp(min=0), qg.clamp(max=0)
    s = torch.matmul(qp, mx.transpose(-1, -2)) + torch.matmul(qn, mn.transpose(-1, -2))
    return s.float().amax(dim=2).transpose(0, 1)            # [B, H, P]


def gathered_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                       valid: torch.Tensor, scale: float, group: int) -> torch.Tensor:
    """Exact softmax attention of each query group over its own key set.

    q: [B, Hq, d]; k, v: [B, H, T, d]; valid: [B, H, T]  ->  [B, Hq, d].
    Logits and softmax in fp32, matmuls in the cache dtype.
    """
    b, hq, d = q.shape
    h = hq // group
    qg = q.view(b, h, group, d)
    s = torch.matmul(qg, k.transpose(-1, -2)).float() * scale   # [B, H, G, T]
    s = s.masked_fill(~valid.unsqueeze(2), float("-inf"))
    p = torch.softmax(s, dim=-1).nan_to_num_(0.0)   # all-invalid rows -> zeros
    out = torch.matmul(p.to(v.dtype), v)            # [B, H, G, d]
    return out.reshape(b, hq, d)


def select_positions(scores: torch.Tensor, seq_lens: torch.Tensor, *, page: int,
                     k_pages: int, window: int, sink_pages: int
                     ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Choose pages and build the token positions to attend to.

    scores: [B, H, P] for logical pages 0..P-1. Candidates are complete pages
    strictly before the window start (aligned down to a page boundary); the
    first `sink_pages` of them are pinned. Returns
      pos    [B, H, k_pages*page + window + page]  token positions (clamped >= 0)
      valid  same shape, bool
      pages  [B, H, k_pages]  chosen logical page ids (-1 where none)
      chosen [B, H, k_pages]  bool, a real selection (not padding)
    """
    b, h, p_max = scores.shape
    k_pages = min(k_pages, p_max)
    dev = scores.device
    n = seq_lens.to(torch.int64).view(b, 1, 1)
    win_start = ((n - window).clamp(min=0) // page) * page          # [B,1,1]
    pidx = torch.arange(p_max, device=dev).view(1, 1, p_max)
    candidate = (pidx + 1) * page <= win_start
    s = scores.masked_fill(~candidate, float("-inf"))
    s = torch.where(candidate & (pidx < sink_pages), torch.full_like(s, float("inf")), s)
    top_s, top_p = torch.topk(s, k_pages, dim=-1)                   # [B,H,k]
    chosen = top_s > float("-inf")
    offs = torch.arange(page, device=dev)
    sel_pos = (top_p.unsqueeze(-1) * page + offs).reshape(b, h, k_pages * page)
    sel_valid = chosen.unsqueeze(-1).expand(b, h, k_pages, page).reshape(b, h, -1)
    w_len = window + page
    w_pos = win_start + torch.arange(w_len, device=dev).view(1, 1, w_len)
    w_valid = (w_pos < n).expand(b, h, w_len)
    pos = torch.cat([sel_pos, w_pos.expand(b, h, w_len)], dim=-1)
    valid = torch.cat([sel_valid, w_valid], dim=-1)
    pages = torch.where(chosen, top_p, torch.full_like(top_p, -1))
    return pos.clamp(min=0), valid, pages, chosen


def select_pages(scores: torch.Tensor, seq_lens: torch.Tensor, *, page: int,
                 k_pages: int, window: int, sink_pages: int):
    """The page half of `select_positions`: chosen logical pages [B, H, k]
    (-1 where fewer candidates exist) and the chosen mask."""
    b, h, p_max = scores.shape
    k_pages = min(k_pages, p_max)
    n = seq_lens.to(torch.int64).view(b, 1, 1)
    win_start = ((n - window).clamp(min=0) // page) * page
    pidx = torch.arange(p_max, device=scores.device).view(1, 1, p_max)
    candidate = (pidx + 1) * page <= win_start
    s = scores.masked_fill(~candidate, float("-inf"))
    s = torch.where(candidate & (pidx < sink_pages), torch.full_like(s, float("inf")), s)
    top_s, top_p = torch.topk(s, k_pages, dim=-1)
    chosen = top_s > float("-inf")
    return torch.where(chosen, top_p, torch.full_like(top_p, -1)), chosen


def gather_tokens(cache: torch.Tensor, block_table: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """cache [num_blocks, block_size, H, d], pos [B, H, T] -> [B, H, T, d].

    One flat index_select over (block, offset, head) rows: several times faster
    than three-tensor advanced indexing.
    """
    nb, bs, h, d = cache.shape
    b, _, t = pos.shape
    blk = torch.gather(block_table.to(torch.int64), 1, (pos // bs).reshape(b, h * t)
                       .clamp(max=block_table.shape[1] - 1)).view(b, h, t)
    # vLLM's dummy/capture batches carry block ids that are not real blocks;
    # real rows are always in range, and dummy rows are masked downstream.
    blk = blk.clamp_(0, nb - 1)
    head = torch.arange(h, device=pos.device).view(1, h, 1)
    rows, row = _row_view(cache), _row_index(cache, blk, pos % bs, head)
    return rows.index_select(0, row.reshape(-1)).view(b, h, t, d)


def _row_view(cache: torch.Tensor) -> torch.Tensor:
    """cache [nb, bs, H, d] as [rows, d] over its storage. Works for vLLM's
    strided K/V views of the joint cache (K and V interleaved per block)."""
    s0, s1, s2, s3 = cache.stride()
    d = cache.shape[3]
    if s3 != 1 or s0 % d or s1 % d or s2 % d:
        raise ValueError(f"unsupported KV cache strides {cache.stride()}")
    last = (cache.shape[0] - 1) * s0 + (cache.shape[1] - 1) * s1 + (cache.shape[2] - 1) * s2
    return cache.as_strided((last // d + 1, d), (d, 1))


def _row_index(cache: torch.Tensor, blk, off, head) -> torch.Tensor:
    s0, s1, s2, _ = cache.stride()
    d = cache.shape[3]
    return (blk * s0 + off * s1 + head * s2) // d


def gather_tokens_flat(cache: torch.Tensor, block_table: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """cache [num_blocks, block_size, H, d], pos [B, ...] -> [B, ..., H, d] (all heads)."""
    bs = cache.shape[1]
    b = pos.shape[0]
    flat = pos.reshape(b, -1)
    blk = torch.gather(block_table.to(torch.int64), 1,
                       (flat // bs).clamp(0, block_table.shape[1] - 1)).clamp_(0, cache.shape[0] - 1)
    return cache[blk, flat % bs].view(*pos.shape, *cache.shape[2:])


# ---------------------------------------------------------------- per-layer state

class QuestState:
    """Page summaries and offload bookkeeping for one cropped layer.

    Summaries are stored head-major over *physical* pages, [H, num_blocks*ppb, d],
    so gathering a batch's pages yields [H, B, P, d] -- the matmul layout --
    without a permute copy.
    """

    def __init__(self, key_cache: torch.Tensor, page: int, track: bool = True):
        nb, bs, h, d = key_cache.shape
        # A page is either a slice of one KV block (ppb pages per block) or a run
        # of bpp whole blocks; in the second case its summary lives in the slot
        # of its FIRST block's physical id (the other blocks' slots stay unused).
        if bs % page == 0:
            ppb, bpp = bs // page, 1
        elif page % bs == 0:
            ppb, bpp = 1, page // bs
        else:
            raise ValueError(f"page {page} and KV block size {bs} must divide one another")
        self.page, self.ppb, self.bpp, self.h, self.nb = page, ppb, bpp, h, nb
        self.track = track
        dev, dt = key_cache.device, key_cache.dtype
        big = torch.finfo(dt).max
        self.mn = torch.full((h, nb * self.ppb, d), big, device=dev, dtype=dt)
        self.mx = torch.full((h, nb * self.ppb, d), -big, device=dev, dtype=dt)
        self.last_used = torch.full((nb * self.ppb, h), -(1 << 30), device=dev, dtype=torch.int64)
        self.step = torch.zeros((), device=dev, dtype=torch.int64)
        self.hits = torch.zeros(len(TTLS), device=dev, dtype=torch.int64)
        self.lookups = torch.zeros((), device=dev, dtype=torch.int64)
        self.ttl = torch.tensor(TTLS, device=dev, dtype=torch.int64).view(-1, 1, 1, 1)
        self.page_bytes = 2 * page * d * key_cache.element_size()   # K+V, one head

    def phys_pages(self, block_table: torch.Tensor, lp: torch.Tensor) -> torch.Tensor:
        """Logical page ids [B, ...] -> physical summary slots, same shape."""
        b = lp.shape[0]
        flat = lp.reshape(b, -1)
        col = (flat // self.ppb) * self.bpp
        blk = torch.gather(block_table.to(torch.int64), 1,
                           col.clamp(0, block_table.shape[1] - 1)).clamp_(0, self.nb - 1)
        return (blk * self.ppb + flat % self.ppb).view(lp.shape)

    def max_pages(self, block_table: torch.Tensor) -> int:
        return block_table.shape[1] * self.ppb // self.bpp

    def summarise(self, key_cache, block_table, seq_lens, first_page, n_pages) -> None:
        """Recompute summaries of logical pages [first_page, first_page+n_pages)."""
        b = block_table.shape[0]
        dev = key_cache.device
        n = seq_lens.to(torch.int64).view(b, 1)
        lp = first_page.view(b, 1) + torch.arange(n_pages, device=dev).view(1, n_pages)
        pos = lp.unsqueeze(-1) * self.page + torch.arange(self.page, device=dev)   # [B,n,page]
        keys = gather_tokens_flat(key_cache, block_table, pos)                     # [B,n,page,H,d]
        valid = (pos < n.unsqueeze(-1)).view(b, n_pages, self.page, 1, 1)
        mn, mx = page_minmax(keys, valid)                                          # [B,n,H,d]
        keep = ((lp * self.page < n) & (n > 0)).view(b, n_pages, 1, 1)
        pid = self.phys_pages(block_table, lp.clamp(min=0)).reshape(-1)            # [B*n]
        cur_mn, cur_mx = self.mn[:, pid], self.mx[:, pid]                          # [H,B*n,d]
        new_mn = torch.where(keep, mn, cur_mn.transpose(0, 1).view(b, n_pages, self.h, -1))
        new_mx = torch.where(keep, mx, cur_mx.transpose(0, 1).view(b, n_pages, self.h, -1))
        self.mn[:, pid] = new_mn.reshape(b * n_pages, self.h, -1).transpose(0, 1)
        self.mx[:, pid] = new_mx.reshape(b * n_pages, self.h, -1).transpose(0, 1)

    def decode(self, q, key_cache, value_cache, block_table, seq_lens, *,
               window: int, num_sinks: int, budget: int, scale: float) -> torch.Tensor:
        b, hq, d = q.shape
        group = hq // self.h
        n = seq_lens.to(torch.int64)
        # (1) the page holding the newest token may have just completed
        self.summarise(key_cache, block_table, seq_lens,
                       (n - 1).clamp(min=0) // self.page, 1)
        # (2) score every logical page of every sequence. On CUDA a fused kernel
        # reads summaries in place and skips pages past each sequence (fp32
        # accumulate); the PyTorch path is the reference and the CPU fallback.
        if q.is_cuda:
            from swa_bench.quest_kernels import page_scores_triton

            scores = page_scores_triton(q, self.mn, self.mx, block_table,
                                        seq_lens.to(torch.int32), self.page, self.ppb,
                                        bpp=self.bpp)
        else:
            p_max = self.max_pages(block_table)
            lp = torch.arange(p_max, device=q.device).view(1, p_max).expand(b, p_max)
            pid = self.phys_pages(block_table, lp)                                 # [B,P]
            scores = page_scores(q, self.mn[:, pid], self.mx[:, pid], group)       # [B,H,P]
        k_pages = max(1, budget // self.page)
        pos, valid, pages, chosen = select_positions(
            scores, seq_lens, page=self.page, k_pages=k_pages, window=window,
            sink_pages=-(-num_sinks // self.page))
        # (3) offload bookkeeping
        if self.track:
            self._account(block_table, pages, chosen)
        # (4) exact attention over the gathered set
        k = gather_tokens(key_cache, block_table, pos)
        v = gather_tokens(value_cache, block_table, pos)
        return gathered_attention(q, k, v, valid, scale, group)

    def decode_fused(self, q, key_cache, value_cache, block_table, seq_lens, *,
                     window: int, num_sinks: int, budget: int, scale: float) -> torch.Tensor:
        """`decode` with gather + attention fused into one Triton kernel that reads
        the selected pages and the window straight from the paged cache."""
        from swa_bench.quest_kernels import (page_scores_triton, sparse_attention_split,
                                             summarise_newest_triton)

        lens32 = seq_lens.to(torch.int32)
        summarise_newest_triton(key_cache, block_table, lens32, self.mn, self.mx,
                                self.page, self.ppb, self.bpp)
        scores = page_scores_triton(q, self.mn, self.mx, block_table, lens32,
                                    self.page, self.ppb, bpp=self.bpp)
        pages, chosen = select_pages(scores, seq_lens, page=self.page,
                                     k_pages=max(1, budget // self.page), window=window,
                                     sink_pages=-(-num_sinks // self.page))
        if self.track:
            self._account(block_table, pages, chosen)
        return sparse_attention_split(q, key_cache, value_cache, block_table, lens32,
                                      pages, self.page, window, scale,
                                      sinks=getattr(self, "sinks", None))

    def ensure_refresh_buffers(self, k_pages: int) -> None:
        """Per-sequence selection storage for refresh mode, keyed by the physical id
        of the sequence's first KV block (needs prefix caching off)."""
        if getattr(self, "sel", None) is None or self.sel.shape[2] != k_pages:
            dev = self.mn.device
            self.sel = torch.full((self.nb, self.h, k_pages), -1, device=dev, dtype=torch.int32)
            self.sel_last = torch.full((self.nb,), -1, device=dev, dtype=torch.int32)
            self.sel_ws = torch.zeros((self.nb,), device=dev, dtype=torch.int32)

    def forget(self, first_blocks: torch.Tensor) -> None:
        """Invalidate stored selections of sequences (at their prefill)."""
        if getattr(self, "sel_last", None) is not None:
            self.sel_last[first_blocks.to(torch.int64).clamp(0, self.nb - 1)] = -1

    def _account(self, block_table, pages, chosen) -> None:
        self.step += 1
        b, h, k = pages.shape
        phys = self.phys_pages(block_table, pages.clamp(min=0))
        head = torch.arange(h, device=pages.device).view(1, h, 1).expand(b, h, k)
        age = self.step - self.last_used[phys, head]
        self.hits += ((age.unsqueeze(0) <= self.ttl) & chosen.unsqueeze(0)).sum(dim=(1, 2, 3))
        self.lookups += chosen.sum()
        cur = self.last_used[phys, head]
        self.last_used[phys, head] = torch.where(chosen, self.step.expand_as(cur), cur)

    def stats(self) -> dict:
        look = int(self.lookups)
        step = int(self.step)
        resident = {t: int((self.last_used >= step - t).sum()) for t in TTLS}
        return {"decode_steps": step, "lookups": look,
                "hit_rate": {t: (int(x) / look if look else None) for t, x in zip(TTLS, self.hits)},
                "resident_pages_at_end": resident, "page_bytes_per_head": self.page_bytes}


def state_for(prefix: str, key_cache: torch.Tensor) -> QuestState:
    """The layer's state, (re)built whenever the KV cache tensor itself changes.

    vLLM can call a layer on a placeholder cache before the real one exists; a
    state sized from that would index the real cache wrongly.
    """
    st = _LAYERS.get(prefix)
    ident = (key_cache.data_ptr(), tuple(key_cache.shape), key_cache.stride())
    if st is None or st.ident != ident:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Quest state (re)built inside CUDA graph capture")
        st = _LAYERS[prefix] = QuestState(key_cache, _CONFIG["page_size"],
                                          _CONFIG.get("track_offload", False))
        st.ident = ident
        print(f"[quest] {prefix}: state for KV cache {tuple(key_cache.shape)}", flush=True)
    return st


# ---------------------------------------------------------------- vLLM wiring

def apply_quest_attention(layer, prefix: str, window: int, num_sinks: int) -> None:
    """Rewire one constructed vLLM `Attention` layer to Quest decode attention.

    Prefill chunks (and any batch that contains one) run vLLM's own full
    attention and fill the page summaries; pure decode batches -- the ones vLLM
    captures -- run `QuestState.decode`. `window` is the recent window, pinned;
    `num_sinks` leading tokens are pinned too.
    """
    from vllm.utils.torch_utils import is_quantized_kv_cache
    from vllm.v1.attention.backend import AttentionType

    from vllm.model_executor.models.utils import extract_layer_index

    impl = layer.impl
    original_forward = impl.forward
    page = _CONFIG["page_size"]
    budget = _CONFIG["per_layer"].get(extract_layer_index(prefix), _CONFIG["budget"])

    def forward(attn_layer, query, key, value, kv_cache, attn_metadata, output,
                output_scale=None, output_block_scale=None):
        if attn_metadata is None:  # profiling run
            return output.fill_(0)
        args = (attn_layer, query, key, value, kv_cache, attn_metadata, output,
                output_scale, output_block_scale)
        # FlashInferImpl has no `attn_type` (FlashAttentionImpl does).
        # Defaulting to DECODER is safe HERE and only here: Quest is
        # attached solely to layers the genome selected from
        # `layer_types == full_attention`, which are decoder layers by
        # construction. The guard exists to avoid wrapping encoder /
        # cross attention, which this model has none of on that list.
        if (attn_metadata.use_cascade or getattr(impl, "attn_type", AttentionType.DECODER) != AttentionType.DECODER
                or is_quantized_kv_cache(impl.kv_cache_dtype)
                or output_scale is not None or output_block_scale is not None):
            return original_forward(*args)
        sinks = getattr(impl, "sinks", None)
        if sinks is not None and not (_CONFIG.get("refresh") or _CONFIG.get("fused")):
            return original_forward(*args)  # learned sinks: only the fused/refresh paths add them

        n_act = attn_metadata.num_actual_tokens
        from swa_bench.kv_layout import split_kv_cache
        key_cache, value_cache = split_kv_cache(kv_cache)
        st = state_for(prefix, key_cache)
        st.sinks = sinks
        cu = attn_metadata.query_start_loc
        seq = attn_metadata.seq_lens
        batch = cu.numel() - 1
        bt = attn_metadata.block_table[:batch]

        if n_act != batch:
            # A prefill chunk is present: exact attention, then summarise every
            # page the chunk touched. Shape metadata, not device values, decides
            # this branch, and vLLM never captures such batches.
            res = original_forward(*args)
            starts, lens = cu.tolist(), seq[:batch].tolist()
            if _CONFIG.get("refresh"):
                pre = [i for i in range(batch) if starts[i + 1] - starts[i] > 1]
                if pre:
                    st.forget(bt[pre, 0])
            for i in range(batch):
                ql, n = starts[i + 1] - starts[i], int(lens[i])
                if n <= 0 or ql <= 0:
                    continue
                first, last = (n - ql) // page, (n - 1) // page
                st.summarise(key_cache, bt[i:i + 1], seq[i:i + 1],
                             torch.tensor([first], device=key_cache.device), last - first + 1)
            return res

        q = query[:n_act]
        if _CONFIG.get("refresh"):
            from swa_bench.quest_kernels import decode_refresh

            st.ensure_refresh_buffers(max(1, budget // page))
            out = decode_refresh(st, q, key_cache, value_cache, bt, seq[:batch], window=window,
                                 num_sinks=num_sinks, budget=budget, scale=impl.scale,
                                 refresh=_CONFIG["refresh"])
        else:
            step = st.decode_fused if _CONFIG.get("fused") else st.decode
            out = step(q, key_cache, value_cache, bt, seq[:batch], window=window,
                       num_sinks=num_sinks, budget=budget, scale=impl.scale)
        output[:n_act].copy_(out.view(output[:n_act].shape))
        return output

    impl.forward = forward
    print(f"[quest] {prefix}: budget {budget} tokens in pages of {page}, "
          f"window {window}, pinned sinks {num_sinks}", flush=True)
