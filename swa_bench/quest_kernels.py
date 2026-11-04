"""Triton kernel for Quest page scoring.

The PyTorch path gathers every page summary up to the maximum context length
into a new tensor, then matmuls it: ~3 passes over P_max summaries per layer per
step, most of them for pages the sequence does not have yet. This kernel reads
each summary once, in place through the block table, and a program whose pages
lie past the sequence's length exits immediately -- the length is read from the
device, so the launch shape stays static and CUDA-graph capture is unaffected.

    score[b, h, p] = max_g ( q+[b,h,g] . max[h, phys(b,p)] + q-[b,h,g] . min[h, phys(b,p)] )

Pages past the sequence get -inf.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _score_kernel(q_ptr, mn_ptr, mx_ptr, bt_ptr, len_ptr, out_ptr,
                  stride_qb, stride_qh, stride_mh, stride_mp, stride_bt, stride_ob, stride_oh,
                  G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr,
                  PAGE: tl.constexpr, PPB: tl.constexpr, BPP: tl.constexpr, NB: tl.constexpr,
                  MAXP: tl.constexpr, MAXB: tl.constexpr, BLOCK_P: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    pt = tl.program_id(2)
    n = tl.load(len_ptr + b)
    n_pages = (n + PAGE - 1) // PAGE
    p = pt * BLOCK_P + tl.arange(0, BLOCK_P)
    out = out_ptr + b * stride_ob + h * stride_oh + p
    in_range = p < MAXP
    if pt * BLOCK_P >= n_pages:
        tl.store(out, tl.full([BLOCK_P], float("-inf"), tl.float32), mask=in_range)
        return
    live = p < n_pages
    col = tl.minimum((p // PPB) * BPP, MAXB - 1)
    blk = tl.load(bt_ptr + b * stride_bt + col, mask=live, other=0)
    blk = tl.minimum(tl.maximum(blk, 0), NB - 1)
    phys = blk.to(tl.int64) * PPB + p % PPB
    g = tl.arange(0, GP)
    d = tl.arange(0, D)
    qv = tl.load(q_ptr + b * stride_qb + (h * G + g)[:, None] * stride_qh + d[None, :],
                 mask=(g < G)[:, None], other=0.0)                         # [GP, D]
    qp = tl.maximum(qv, 0.0).to(qv.dtype)
    qn = tl.minimum(qv, 0.0).to(qv.dtype)
    base = h * stride_mh + phys[:, None] * stride_mp + d[None, :]
    mx = tl.load(mx_ptr + base, mask=live[:, None], other=0.0)            # [BLOCK_P, D]
    mn = tl.load(mn_ptr + base, mask=live[:, None], other=0.0)
    s = tl.dot(qp, tl.trans(mx)) + tl.dot(qn, tl.trans(mn))                 # [GP, BLOCK_P] fp32
    s = tl.where((g < G)[:, None], s, float("-inf"))
    best = tl.max(s, axis=0)
    best = tl.where(live, best, float("-inf"))
    tl.store(out, best, mask=in_range)


def page_scores_triton(q: torch.Tensor, mn: torch.Tensor, mx: torch.Tensor,
                       block_table: torch.Tensor, seq_lens: torch.Tensor,
                       page: int, ppb: int, out: torch.Tensor | None = None,
                       block_p: int = 64, bpp: int = 1) -> torch.Tensor:
    """q [B, Hq, d]; mn, mx [H, nb*ppb, d] (physical pages) -> scores [B, H, maxb*ppb] fp32."""
    b, hq, d = q.shape
    h = mn.shape[0]
    group = hq // h
    maxb = block_table.shape[1]
    p_max = maxb * ppb // bpp
    if out is None:
        out = torch.empty(b, h, p_max, device=q.device, dtype=torch.float32)
    q = q.contiguous()
    grid = (b, h, triton.cdiv(p_max, block_p))
    _score_kernel[grid](
        q, mn, mx, block_table, seq_lens, out,
        q.stride(0), q.stride(1), mn.stride(0), mn.stride(1), block_table.stride(0),
        out.stride(0), out.stride(1),
        G=group, GP=max(16, triton.next_power_of_2(group)), D=d, PAGE=page, PPB=ppb, BPP=bpp,
        NB=mn.shape[1] // ppb, MAXP=p_max, MAXB=maxb, BLOCK_P=block_p,
    )
    return out


@triton.jit
def _sparse_attn_kernel(q_ptr, k_ptr, v_ptr, bt_ptr, len_ptr, sel_ptr, out_ptr,
                        stride_qb, stride_qh, stride_kb, stride_ko, stride_kh,
                        stride_vb, stride_vo, stride_vh, stride_bt,
                        stride_sb, stride_sh, stride_ob, stride_oh, scale,
                        G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr,
                        PAGE: tl.constexpr, BS: tl.constexpr, NB: tl.constexpr,
                        MAXB: tl.constexpr, KP: tl.constexpr, WIN: tl.constexpr):
    """One program per (sequence, KV head): exact attention of the G query heads
    over the selected pages plus the recent window (aligned down to a page),
    reading K/V straight from the paged cache with online softmax."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    n = tl.load(len_ptr + b)
    g = tl.arange(0, GP)
    d = tl.arange(0, D)
    t = tl.arange(0, PAGE)
    qv = tl.load(q_ptr + b * stride_qb + (h * G + g)[:, None] * stride_qh + d[None, :],
                 mask=(g < G)[:, None], other=0.0)
    m = tl.full([GP], float("-inf"), tl.float32)
    l = tl.zeros([GP], tl.float32)
    acc = tl.zeros([GP, D], tl.float32)
    win_start = (tl.maximum(n - WIN, 0) // PAGE) * PAGE
    n_win = (WIN + PAGE - 1) // PAGE + 1
    for i in range(KP + n_win):
        if i < KP:
            lp = tl.load(sel_ptr + b * stride_sb + h * stride_sh + i)
            start = lp * PAGE
            ok = lp >= 0
        else:
            start = win_start + (i - KP) * PAGE
            ok = start < n
        pos = start + t
        valid = ok & (pos < n) & (pos >= 0)
        col = tl.minimum(tl.maximum(pos // BS, 0), MAXB - 1)
        blk = tl.load(bt_ptr + b * stride_bt + col, mask=valid, other=0)
        blk = tl.minimum(tl.maximum(blk, 0), NB - 1).to(tl.int64)
        off = pos % BS
        kk = tl.load(k_ptr + blk[:, None] * stride_kb + off[:, None] * stride_ko
                     + h * stride_kh + d[None, :], mask=valid[:, None], other=0.0)
        s = tl.dot(qv, tl.trans(kk)) * scale                       # [GP, PAGE]
        s = tl.where(valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m - m_safe)
        p = tl.exp(s - m_safe[:, None])
        l = l * alpha + tl.sum(p, axis=1)
        vv = tl.load(v_ptr + blk[:, None] * stride_vb + off[:, None] * stride_vo
                     + h * stride_vh + d[None, :], mask=valid[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(vv.dtype), vv)
        m = m_new
    outv = acc / tl.where(l > 0, l, 1.0)[:, None]
    tl.store(out_ptr + b * stride_ob + (h * G + g)[:, None] * stride_oh + d[None, :],
             outv.to(out_ptr.dtype.element_ty), mask=(g < G)[:, None])


def sparse_attention_triton(q, key_cache, value_cache, block_table, seq_lens, pages,
                            page: int, window: int, scale: float) -> torch.Tensor:
    """q [B, Hq, d]; caches [nb, bs, H, d] (strided views ok); pages [B, H, k] logical
    page ids (-1 = none) -> out [B, Hq, d]. Selected pages are assumed disjoint
    from the window (select_pages guarantees it)."""
    b, hq, d = q.shape
    nb, bs, h, _ = key_cache.shape
    out = torch.empty_like(q)
    q = q.contiguous()
    pages = pages.to(torch.int32).contiguous()
    _sparse_attn_kernel[(b, h)](
        q, key_cache, value_cache, block_table, seq_lens, pages, out,
        q.stride(0), q.stride(1), key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        value_cache.stride(0), value_cache.stride(1), value_cache.stride(2), block_table.stride(0),
        pages.stride(0), pages.stride(1), out.stride(0), out.stride(1), scale,
        G=hq // h, GP=max(16, triton.next_power_of_2(hq // h)), D=d, PAGE=page, BS=bs, NB=nb,
        MAXB=block_table.shape[1], KP=pages.shape[2], WIN=window,
    )
    return out


@triton.jit
def _summarise_kernel(k_ptr, bt_ptr, len_ptr, mn_ptr, mx_ptr,
                      stride_kb, stride_ko, stride_kh, stride_bt, stride_mh, stride_mp,
                      D: tl.constexpr, PAGE: tl.constexpr, BS: tl.constexpr, NB: tl.constexpr,
                      MAXB: tl.constexpr, PPB: tl.constexpr, BPP: tl.constexpr):
    """Recompute the min/max summary of the page holding each sequence's newest
    token. One program per (sequence, KV head); padding rows (length 0) skip."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    n = tl.load(len_ptr + b)
    if n <= 0:
        return
    lp = (n - 1) // PAGE
    t = tl.arange(0, PAGE)
    d = tl.arange(0, D)
    pos = lp * PAGE + t
    valid = pos < n
    col = tl.minimum(pos // BS, MAXB - 1)
    blk = tl.load(bt_ptr + b * stride_bt + col, mask=valid, other=0)
    blk = tl.minimum(tl.maximum(blk, 0), NB - 1).to(tl.int64)
    kk = tl.load(k_ptr + blk[:, None] * stride_kb + (pos % BS)[:, None] * stride_ko
                 + h * stride_kh + d[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    mn = tl.min(tl.where(valid[:, None], kk, float("inf")), axis=0)
    mx = tl.max(tl.where(valid[:, None], kk, float("-inf")), axis=0)
    first = tl.load(bt_ptr + b * stride_bt + tl.minimum((lp // PPB) * BPP, MAXB - 1))
    first = tl.minimum(tl.maximum(first, 0), NB - 1).to(tl.int64)
    slot = first * PPB + lp % PPB
    base = h * stride_mh + slot * stride_mp + d
    tl.store(mn_ptr + base, mn.to(mn_ptr.dtype.element_ty))
    tl.store(mx_ptr + base, mx.to(mx_ptr.dtype.element_ty))


def summarise_newest_triton(key_cache, block_table, seq_lens, mn, mx, page, ppb, bpp):
    nb, bs, h, d = key_cache.shape
    _summarise_kernel[(block_table.shape[0], h)](
        key_cache, block_table, seq_lens, mn, mx,
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2), block_table.stride(0),
        mn.stride(0), mn.stride(1),
        D=d, PAGE=page, BS=bs, NB=nb, MAXB=block_table.shape[1], PPB=ppb, BPP=bpp,
    )


@triton.jit
def _sparse_attn_split_kernel(q_ptr, k_ptr, v_ptr, bt_ptr, len_ptr, sel_ptr,
                              m_ptr, l_ptr, acc_ptr,
                              stride_qb, stride_qh, stride_kb, stride_ko, stride_kh,
                              stride_vb, stride_vo, stride_vh, stride_bt,
                              stride_sb, stride_sh, scale,
                              G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr,
                              PAGE: tl.constexpr, BS: tl.constexpr, NB: tl.constexpr,
                              MAXB: tl.constexpr, KP: tl.constexpr, WIN: tl.constexpr,
                              SPLITS: tl.constexpr, PER: tl.constexpr):
    """Split-K version of _sparse_attn_kernel: program (b, h, s) handles chunks
    [s*PER, (s+1)*PER) of the (pages + window) sequence and writes its partial
    (max, sum, accumulator); `sparse_attention_split` merges them exactly."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    sp = tl.program_id(2)
    n = tl.load(len_ptr + b)
    g = tl.arange(0, GP)
    d = tl.arange(0, D)
    t = tl.arange(0, PAGE)
    qv = tl.load(q_ptr + b * stride_qb + (h * G + g)[:, None] * stride_qh + d[None, :],
                 mask=(g < G)[:, None], other=0.0)
    m = tl.full([GP], float("-inf"), tl.float32)
    l = tl.zeros([GP], tl.float32)
    acc = tl.zeros([GP, D], tl.float32)
    win_start = (tl.maximum(n - WIN, 0) // PAGE) * PAGE
    total = KP + (WIN + PAGE - 1) // PAGE + 1
    for j in range(PER):
        i = sp * PER + j
        if i < KP:
            lp = tl.load(sel_ptr + b * stride_sb + h * stride_sh + i)
            start = lp * PAGE
            ok = lp >= 0
        else:
            start = win_start + (i - KP) * PAGE
            ok = (start < n) & (i < total)
        pos = start + t
        valid = ok & (pos < n) & (pos >= 0)
        col = tl.minimum(tl.maximum(pos // BS, 0), MAXB - 1)
        blk = tl.load(bt_ptr + b * stride_bt + col, mask=valid, other=0)
        blk = tl.minimum(tl.maximum(blk, 0), NB - 1).to(tl.int64)
        off = pos % BS
        kk = tl.load(k_ptr + blk[:, None] * stride_kb + off[:, None] * stride_ko
                     + h * stride_kh + d[None, :], mask=valid[:, None], other=0.0)
        s = tl.dot(qv, tl.trans(kk)) * scale
        s = tl.where(valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m - m_safe)
        p = tl.exp(s - m_safe[:, None])
        l = l * alpha + tl.sum(p, axis=1)
        vv = tl.load(v_ptr + blk[:, None] * stride_vb + off[:, None] * stride_vo
                     + h * stride_vh + d[None, :], mask=valid[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(vv.dtype), vv)
        m = m_new
    row = (b * tl.num_programs(1) + h) * SPLITS + sp
    tl.store(m_ptr + row * GP + g, m)
    tl.store(l_ptr + row * GP + g, l)
    tl.store(acc_ptr + (row * GP + g)[:, None] * D + d[None, :], acc)


def _denominator(l, w, mx, sinks, h: int, g: int, gp: int) -> torch.Tensor:
    """Softmax denominator over the attended keys, plus the learned sink logit when
    the layer has one (gpt-oss): a sink is an extra key with logit `sinks[q_head]`
    (already in scaled units) and no value, so it only adds exp(sink - max) here."""
    lsum = (l * w).sum(2)
    if sinks is not None:
        sk = torch.full((h, gp), float("-inf"), device=l.device, dtype=torch.float32)
        sk[:, :g] = sinks.float().view(h, g)
        m0 = mx[:, :, 0, :]
        lsum = lsum + torch.exp(sk.unsqueeze(0) - torch.where(m0 == float("-inf"), sk.unsqueeze(0), m0))
    return lsum


def sparse_attention_split(q, key_cache, value_cache, block_table, seq_lens, pages,
                           page: int, window: int, scale: float, splits: int = 4,
                           sinks=None) -> torch.Tensor:
    """Same result as sparse_attention_triton, with the chunk loop split `splits`
    ways across programs (the 1-program-per-head grid leaves most SMs idle)."""
    b, hq, d = q.shape
    nb, bs, h, _ = key_cache.shape
    g = hq // h
    gp = max(16, triton.next_power_of_2(g))
    kp = pages.shape[2]
    total = kp + (window + page - 1) // page + 1
    per = triton.cdiv(total, splits)
    q = q.contiguous()
    pages = pages.to(torch.int32).contiguous()
    m = torch.empty(b, h, splits, gp, device=q.device, dtype=torch.float32)
    l = torch.empty_like(m)
    acc = torch.empty(b, h, splits, gp, d, device=q.device, dtype=torch.float32)
    _sparse_attn_split_kernel[(b, h, splits)](
        q, key_cache, value_cache, block_table, seq_lens, pages, m, l, acc,
        q.stride(0), q.stride(1), key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        value_cache.stride(0), value_cache.stride(1), value_cache.stride(2), block_table.stride(0),
        pages.stride(0), pages.stride(1), scale,
        G=g, GP=gp, D=d, PAGE=page, BS=bs, NB=nb, MAXB=block_table.shape[1], KP=kp,
        WIN=window, SPLITS=splits, PER=per,
    )
    mx = m.amax(dim=2, keepdim=True)
    w = torch.exp(m - torch.where(mx == float("-inf"), torch.zeros_like(mx), mx))  # [b,h,S,gp]
    lsum = _denominator(l, w, mx, sinks, h, g, gp)
    out = (acc * w.unsqueeze(-1)).sum(2) / torch.where(lsum > 0, lsum, torch.ones_like(lsum)).unsqueeze(-1)
    return out[:, :, :g].reshape(b, hq, d).to(q.dtype)


# ---------------------------------------------------------------- periodic refresh
#
# Refresh-interval Quest: page selection is recomputed only every REFRESH decode
# steps of each sequence, and stored per sequence (keyed by its first physical KV
# block, since vLLM reorders batch rows). Between refreshes the window is widened
# back to the window start of the last refresh, so a token that slides out of
# the recent window is never outside both the window and the selection.


@triton.jit
def _refresh_flag_kernel(bt_ptr, len_ptr, last_ptr, flag_ptr, ws_ptr, stride_bt,
                         REFRESH: tl.constexpr, WIN: tl.constexpr, PAGE: tl.constexpr,
                         NB: tl.constexpr):
    """Per row: refresh = no selection yet, or REFRESH steps since the last one.
    On refresh, record n and the new aligned window start for the sequence."""
    b = tl.program_id(0)
    n = tl.load(len_ptr + b)
    slot = tl.minimum(tl.maximum(tl.load(bt_ptr + b * stride_bt), 0), NB - 1)
    last = tl.load(last_ptr + slot)
    refresh = (n > 0) & ((last < 0) | (last > n) | (n - last >= REFRESH))
    tl.store(flag_ptr + b, refresh.to(tl.int32))
    if refresh:
        tl.store(last_ptr + slot, n)
        tl.store(ws_ptr + slot, (tl.maximum(n - WIN, 0) // PAGE) * PAGE)


@triton.jit
def _topk_pages_kernel(score_ptr, len_ptr, flag_ptr, bt_ptr, ws_ptr, sel_ptr,
                       stride_sb, stride_sh, stride_bt, stride_selb, stride_selh,
                       P: tl.constexpr, PB: tl.constexpr, K: tl.constexpr,
                       PAGE: tl.constexpr, SINK_PAGES: tl.constexpr, NB: tl.constexpr):
    """Top-K candidate pages for one (row, head), only on refresh rows. Candidates
    are complete pages before the sequence's recorded window start; the first
    SINK_PAGES candidates are pinned. Writes K logical page ids (-1 = none) into
    the sequence's selection slot."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    if tl.load(flag_ptr + b) == 0:
        return
    slot = tl.minimum(tl.maximum(tl.load(bt_ptr + b * stride_bt), 0), NB - 1).to(tl.int64)
    ws = tl.load(ws_ptr + slot)
    p = tl.arange(0, PB)
    s = tl.load(score_ptr + b * stride_sb + h * stride_sh + p, mask=p < P, other=float("-inf"))
    cand = (p < P) & ((p + 1) * PAGE <= ws)
    s = tl.where(cand, s, float("-inf"))
    s = tl.where(cand & (p < SINK_PAGES), float("inf"), s)
    out = sel_ptr + slot * stride_selb + h * stride_selh
    for i in range(K):
        best = tl.max(s, axis=0)
        idx = tl.min(tl.where(s == best, p, PB), axis=0)
        ok = best > float("-inf")
        tl.store(out + i, tl.where(ok, idx, -1))
        s = tl.where(p == idx, float("-inf"), s)


@triton.jit
def _summarise_on_complete_kernel(k_ptr, bt_ptr, len_ptr, mn_ptr, mx_ptr,
                                  stride_kb, stride_ko, stride_kh, stride_bt, stride_mh, stride_mp,
                                  D: tl.constexpr, PAGE: tl.constexpr, BS: tl.constexpr,
                                  NB: tl.constexpr, MAXB: tl.constexpr, PPB: tl.constexpr,
                                  BPP: tl.constexpr):
    """As _summarise_kernel, but only when the newest token completes its page:
    selection only ever considers complete pages, so nothing else is needed."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    n = tl.load(len_ptr + b)
    if (n <= 0) | (n % PAGE != 0):
        return
    lp = (n - 1) // PAGE
    t = tl.arange(0, PAGE)
    d = tl.arange(0, D)
    pos = lp * PAGE + t
    col = tl.minimum(pos // BS, MAXB - 1)
    blk = tl.load(bt_ptr + b * stride_bt + col)
    blk = tl.minimum(tl.maximum(blk, 0), NB - 1).to(tl.int64)
    kk = tl.load(k_ptr + blk[:, None] * stride_kb + (pos % BS)[:, None] * stride_ko
                 + h * stride_kh + d[None, :]).to(tl.float32)
    first = tl.load(bt_ptr + b * stride_bt + tl.minimum((lp // PPB) * BPP, MAXB - 1))
    first = tl.minimum(tl.maximum(first, 0), NB - 1).to(tl.int64)
    base = h * stride_mh + (first * PPB + lp % PPB) * stride_mp + d
    tl.store(mn_ptr + base, tl.min(kk, axis=0).to(mn_ptr.dtype.element_ty))
    tl.store(mx_ptr + base, tl.max(kk, axis=0).to(mx_ptr.dtype.element_ty))


@triton.jit
def _score_flagged_kernel(q_ptr, mn_ptr, mx_ptr, bt_ptr, len_ptr, flag_ptr, out_ptr,
                          stride_qb, stride_qh, stride_mh, stride_mp, stride_bt, stride_ob, stride_oh,
                          G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr,
                          PAGE: tl.constexpr, PPB: tl.constexpr, BPP: tl.constexpr, NB: tl.constexpr,
                          MAXP: tl.constexpr, MAXB: tl.constexpr, BLOCK_P: tl.constexpr):
    """_score_kernel, skipped entirely on rows that are not refreshing."""
    b = tl.program_id(0)
    if tl.load(flag_ptr + b) == 0:
        return
    h = tl.program_id(1)
    pt = tl.program_id(2)
    n = tl.load(len_ptr + b)
    n_pages = (n + PAGE - 1) // PAGE
    p = pt * BLOCK_P + tl.arange(0, BLOCK_P)
    out = out_ptr + b * stride_ob + h * stride_oh + p
    in_range = p < MAXP
    if pt * BLOCK_P >= n_pages:
        tl.store(out, tl.full([BLOCK_P], float("-inf"), tl.float32), mask=in_range)
        return
    live = p < n_pages
    col = tl.minimum((p // PPB) * BPP, MAXB - 1)
    blk = tl.load(bt_ptr + b * stride_bt + col, mask=live, other=0)
    blk = tl.minimum(tl.maximum(blk, 0), NB - 1)
    phys = blk.to(tl.int64) * PPB + p % PPB
    g = tl.arange(0, GP)
    d = tl.arange(0, D)
    qv = tl.load(q_ptr + b * stride_qb + (h * G + g)[:, None] * stride_qh + d[None, :],
                 mask=(g < G)[:, None], other=0.0)
    qp = tl.maximum(qv, 0.0).to(qv.dtype)
    qn = tl.minimum(qv, 0.0).to(qv.dtype)
    base = h * stride_mh + phys[:, None] * stride_mp + d[None, :]
    mx = tl.load(mx_ptr + base, mask=live[:, None], other=0.0)
    mn = tl.load(mn_ptr + base, mask=live[:, None], other=0.0)
    s = tl.dot(qp, tl.trans(mx)) + tl.dot(qn, tl.trans(mn))
    s = tl.where((g < G)[:, None], s, float("-inf"))
    best = tl.where(live, tl.max(s, axis=0), float("-inf"))
    tl.store(out, best, mask=in_range)


@triton.jit
def _sparse_attn_refresh_kernel(q_ptr, k_ptr, v_ptr, bt_ptr, len_ptr, sel_ptr, ws_ptr,
                                m_ptr, l_ptr, acc_ptr,
                                stride_qb, stride_qh, stride_kb, stride_ko, stride_kh,
                                stride_vb, stride_vo, stride_vh, stride_bt,
                                stride_selb, stride_selh, scale,
                                G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr,
                                PAGE: tl.constexpr, BS: tl.constexpr, NB: tl.constexpr,
                                MAXB: tl.constexpr, KP: tl.constexpr, WCH: tl.constexpr,
                                SPLITS: tl.constexpr, PER: tl.constexpr):
    """Split-K sparse attention reading the sequence's STORED selection and its
    stored window start (widened window: from the last refresh's start to n)."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    sp = tl.program_id(2)
    n = tl.load(len_ptr + b)
    slot = tl.minimum(tl.maximum(tl.load(bt_ptr + b * stride_bt), 0), NB - 1).to(tl.int64)
    win_start = tl.load(ws_ptr + slot)
    g = tl.arange(0, GP)
    d = tl.arange(0, D)
    t = tl.arange(0, PAGE)
    qv = tl.load(q_ptr + b * stride_qb + (h * G + g)[:, None] * stride_qh + d[None, :],
                 mask=(g < G)[:, None], other=0.0)
    m = tl.full([GP], float("-inf"), tl.float32)
    l = tl.zeros([GP], tl.float32)
    acc = tl.zeros([GP, D], tl.float32)
    total = KP + WCH
    for j in range(PER):
        i = sp * PER + j
        if i < KP:
            lp = tl.load(sel_ptr + slot * stride_selb + h * stride_selh + i)
            start = lp * PAGE
            ok = lp >= 0
        else:
            start = win_start + (i - KP) * PAGE
            ok = (start < n) & (i < total)
        pos = start + t
        valid = ok & (pos < n) & (pos >= 0) & (n > 0)
        col = tl.minimum(tl.maximum(pos // BS, 0), MAXB - 1)
        blk = tl.load(bt_ptr + b * stride_bt + col, mask=valid, other=0)
        blk = tl.minimum(tl.maximum(blk, 0), NB - 1).to(tl.int64)
        off = pos % BS
        kk = tl.load(k_ptr + blk[:, None] * stride_kb + off[:, None] * stride_ko
                     + h * stride_kh + d[None, :], mask=valid[:, None], other=0.0)
        s = tl.dot(qv, tl.trans(kk)) * scale
        s = tl.where(valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m - m_safe)
        p = tl.exp(s - m_safe[:, None])
        l = l * alpha + tl.sum(p, axis=1)
        vv = tl.load(v_ptr + blk[:, None] * stride_vb + off[:, None] * stride_vo
                     + h * stride_vh + d[None, :], mask=valid[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(vv.dtype), vv)
        m = m_new
    row = (b * tl.num_programs(1) + h) * SPLITS + sp
    tl.store(m_ptr + row * GP + g, m)
    tl.store(l_ptr + row * GP + g, l)
    tl.store(acc_ptr + (row * GP + g)[:, None] * D + d[None, :], acc)


def decode_refresh(st, q, key_cache, value_cache, block_table, seq_lens, *, window: int,
                   num_sinks: int, budget: int, scale: float, refresh: int, splits: int = 4):
    """Quest decode that re-selects pages only every `refresh` steps per sequence.
    `st` is a QuestState carrying sel/last/ws buffers (see ensure_refresh_buffers)."""
    b, hq, d = q.shape
    nb, bs, h, _ = key_cache.shape
    page, ppb, bpp = st.page, st.ppb, st.bpp
    lens = seq_lens.to(torch.int32)
    q = q.contiguous()
    k_pages = max(1, budget // page)
    maxb = block_table.shape[1]
    p_max = maxb * ppb // bpp
    _summarise_on_complete_kernel[(b, h)](
        key_cache, block_table, lens, st.mn, st.mx,
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2), block_table.stride(0),
        st.mn.stride(0), st.mn.stride(1),
        D=d, PAGE=page, BS=bs, NB=nb, MAXB=maxb, PPB=ppb, BPP=bpp)
    flag = torch.empty(b, device=q.device, dtype=torch.int32)
    _refresh_flag_kernel[(b,)](block_table, lens, st.sel_last, flag, st.sel_ws, block_table.stride(0),
                               REFRESH=refresh, WIN=window, PAGE=page, NB=nb)
    scores = torch.empty(b, h, p_max, device=q.device, dtype=torch.float32)
    gp = max(16, triton.next_power_of_2(hq // h))
    _score_flagged_kernel[(b, h, triton.cdiv(p_max, 64))](
        q, st.mn, st.mx, block_table, lens, flag, scores,
        q.stride(0), q.stride(1), st.mn.stride(0), st.mn.stride(1), block_table.stride(0),
        scores.stride(0), scores.stride(1),
        G=hq // h, GP=gp, D=d, PAGE=page, PPB=ppb, BPP=bpp, NB=st.mn.shape[1] // ppb,
        MAXP=p_max, MAXB=maxb, BLOCK_P=64)
    _topk_pages_kernel[(b, h)](
        scores, lens, flag, block_table, st.sel_ws, st.sel,
        scores.stride(0), scores.stride(1), block_table.stride(0), st.sel.stride(0), st.sel.stride(1),
        P=p_max, PB=triton.next_power_of_2(p_max), K=k_pages, PAGE=page,
        SINK_PAGES=-(-num_sinks // page), NB=nb)
    # Accounting. `_account` (quest_attention.QuestState) updates step/lookups on
    # the decode/decode_fused paths, but this function is a separate Triton
    # implementation and never called it -- so ANY run with --quest-refresh set
    # reported "decode_steps": 0, "lookups": 0 no matter how much work it did.
    # Job 159001 printed exactly that for all 15 layers in all 4 ranks, which
    # reads as "Quest never ran" and is indistinguishable from the real failure.
    #
    # Counted here from `st.sel`, the pages _topk_pages_kernel just chose: valid
    # entries are >= 0, padding is negative. Both are device-side accumulations
    # with no .item(), so no host sync is added to the decode loop.
    #
    # NOT reconstructed on this path: `hits`/`last_used`, which drive hit_rate
    # and resident_pages_at_end. Those stay zero/null here and mean "not
    # measured on the refresh path", not "nothing was resident".
    st.step += 1
    st.lookups += (st.sel >= 0).sum()

    wch = -(-(window + refresh + page) // page) + 1
    total = k_pages + wch
    per = triton.cdiv(total, splits)
    m = torch.empty(b, h, splits, gp, device=q.device, dtype=torch.float32)
    l = torch.empty_like(m)
    acc = torch.empty(b, h, splits, gp, d, device=q.device, dtype=torch.float32)
    _sparse_attn_refresh_kernel[(b, h, splits)](
        q, key_cache, value_cache, block_table, lens, st.sel, st.sel_ws, m, l, acc,
        q.stride(0), q.stride(1), key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        value_cache.stride(0), value_cache.stride(1), value_cache.stride(2), block_table.stride(0),
        st.sel.stride(0), st.sel.stride(1), scale,
        G=hq // h, GP=gp, D=d, PAGE=page, BS=bs, NB=nb, MAXB=maxb, KP=k_pages, WCH=wch,
        SPLITS=splits, PER=per)
    mx = m.amax(dim=2, keepdim=True)
    w = torch.exp(m - torch.where(mx == float("-inf"), torch.zeros_like(mx), mx))
    lsum = _denominator(l, w, mx, getattr(st, "sinks", None), h, hq // h, gp)
    out = (acc * w.unsqueeze(-1)).sum(2) / torch.where(lsum > 0, lsum, torch.ones_like(lsum)).unsqueeze(-1)
    return out[:, :, :hq // h].reshape(b, hq, d).to(q.dtype)
