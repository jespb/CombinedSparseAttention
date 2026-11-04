#!/usr/bin/env python
"""CPU checks for swa_bench/quest_attention.py.

    python tests/test_quest_attention.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import torch

from swa_bench import quest_attention as qa

FAILURES: list[str] = []


def check(ok: bool, what: str, detail: str = "") -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {what}" + ("" if ok else f"\n       {detail}"))
    if not ok:
        FAILURES.append(what)


def paged_setup(b=3, h=2, group=3, d=16, bs=32, page=8, seq_lens=(200, 97, 0), seed=0):
    """A shuffled paged cache holding b sequences, plus their contiguous copies."""
    g = torch.Generator().manual_seed(seed)
    max_blocks = -(-max(seq_lens) // bs) + 1
    nb = b * max_blocks + 1
    kc = torch.randn(nb, bs, h, d, generator=g)
    vc = torch.randn(nb, bs, h, d, generator=g)
    perm = torch.randperm(nb - 1, generator=g) + 1          # block 0 stays unused
    bt = perm[: b * max_blocks].view(b, max_blocks)
    q = torch.randn(b, h * group, d, generator=g)
    lens = torch.tensor(seq_lens)
    contig_k = [kc[bt[i]].reshape(-1, h, d)[: seq_lens[i]] for i in range(b)]
    contig_v = [vc[bt[i]].reshape(-1, h, d)[: seq_lens[i]] for i in range(b)]
    return q, kc, vc, bt, lens, contig_k, contig_v


def full_attention(q, k, v, group, scale):
    """q [Hq, d], k/v [n, H, d] -> [Hq, d]."""
    hq, d = q.shape
    if k.shape[0] == 0:
        return torch.zeros_like(q)
    kr = k.repeat_interleave(group, dim=1)          # [n, Hq, d]
    vr = v.repeat_interleave(group, dim=1)
    s = torch.einsum("hd,nhd->hn", q, kr) * scale
    return torch.einsum("hn,nhd->hd", torch.softmax(s, -1), vr)


def run(budget, window=16, num_sinks=8, **kw):
    q, kc, vc, bt, lens, ck, cv = paged_setup(**kw)
    page = kw.get("page", 8)
    st = qa.QuestState(kc, page)
    # prefill: summarise every page of every sequence
    for i in range(bt.shape[0]):
        n = int(lens[i])
        if n:
            st.summarise(kc, bt[i:i + 1], lens[i:i + 1], torch.tensor([0]), -(-n // page))
    out = st.decode(q, kc, vc, bt, lens, window=window, num_sinks=num_sinks,
                    budget=budget, scale=0.25)
    return q, out, ck, cv, st, bt, lens


def test_full_budget_is_exact():
    print("\n[exact] budget covering every page == full attention")
    group = 3
    q, out, ck, cv, *_ = run(budget=4096)
    worst = 0.0
    for i in range(q.shape[0]):
        ref = full_attention(q[i], ck[i], cv[i], group, 0.25)
        worst = max(worst, (out[i] - ref).abs().max().item())
    check(worst < 1e-4, f"max |quest - full| = {worst:.2e}")
    check(torch.all(out[2] == 0).item(), "empty sequence (padding row) gives zeros")


def test_upper_bound():
    print("\n[bound] page score >= max q.k over the page's keys (any head in group)")
    group, page = 3, 8
    q, kc, vc, bt, lens, ck, cv = paged_setup()
    st = qa.QuestState(kc, page)
    n = int(lens[0])
    st.summarise(kc, bt[0:1], lens[0:1], torch.tensor([0]), -(-n // page))
    p_max = st.max_pages(bt)
    pid = st.phys_pages(bt[0:1], torch.arange(p_max).view(1, -1))
    sc = qa.page_scores(q[0:1], st.mn[:, pid], st.mx[:, pid], group)[0]   # [H, P]
    ok = True
    for p in range(n // page):
        keys = ck[0][p * page:(p + 1) * page]                              # [page, H, d]
        for h in range(keys.shape[1]):
            qk = torch.einsum("gd,td->gt", q[0, h * group:(h + 1) * group], keys[:, h]).max()
            ok &= bool(sc[h, p] >= qk - 1e-4)
    check(ok, "bound holds on every complete page and head")


def test_selection_matches_bruteforce():
    print("\n[select] top-k pages == brute-force ranking of the bound")
    page, window, sinks, k_pages = 8, 16, 8, 4
    q, out, ck, cv, st, bt, lens = run(budget=k_pages * page, window=window, num_sinks=sinks)
    n = int(lens[0])
    p_max = st.max_pages(bt)
    pid = st.phys_pages(bt[0:1], torch.arange(p_max).view(1, -1))
    sc = qa.page_scores(q[0:1], st.mn[:, pid], st.mx[:, pid], 3)[0]
    win_start = ((n - window) // page) * page
    cand = list(range(win_start // page))
    pos, valid, pages, chosen = qa.select_positions(
        sc.unsqueeze(0), lens[0:1], page=page, k_pages=k_pages, window=window, sink_pages=1)
    for h in range(sc.shape[0]):
        rest = sorted(cand[1:], key=lambda p: -float(sc[h, p]))[: k_pages - 1]
        want = {0, *rest}
        got = set(pages[0, h].tolist())
        check(got == want, f"head {h}: pinned sink + top-{k_pages - 1} = {sorted(want)}",
              f"got {sorted(got)}")
    w = valid[0, 0, k_pages * page:]
    wpos = pos[0, 0, k_pages * page:][w]
    check(int(wpos.min()) == win_start and int(wpos.max()) == n - 1,
          f"window covers [{win_start}, {n - 1}] with no gap after the candidates")


def test_ttl_accounting():
    print("\n[offload] hit accounting")
    q, out, ck, cv, st, bt, lens = run(budget=32)
    s1 = st.stats()
    check(s1["lookups"] > 0 and s1["hit_rate"][16] == 0.0, "first step: all misses")
    q2, kc2, vc2, *_ = paged_setup()          # same seed: identical query and cache
    st.decode(q2, kc2, vc2, bt, lens, window=16, num_sinks=8, budget=32, scale=0.25)
    s2 = st.stats()
    # cumulative over two steps: all misses, then all hits
    check(abs(s2["hit_rate"][16] - 0.5) < 1e-9,
          f"same query again: second step all hits (cumulative {s2['hit_rate'][16]:.2f})")


def test_page_spanning_blocks():
    print("\n[page>block] 32-token pages over 16-token KV blocks")
    group = 3
    q, out, ck, cv, st, bt, lens = run(budget=4096, bs=16, page=32)
    worst = max((out[i] - full_attention(q[i], ck[i], cv[i], group, 0.25)).abs().max().item()
                for i in range(q.shape[0]))
    check(st.bpp == 2 and st.ppb == 1, "page = 2 blocks")
    check(worst < 1e-4, f"full budget exact: max |quest - full| = {worst:.2e}")
    n, page = int(lens[0]), 32
    pid = st.phys_pages(bt[0:1], torch.arange(st.max_pages(bt)).view(1, -1))
    sc = qa.page_scores(q[0:1], st.mn[:, pid], st.mx[:, pid], group)[0]
    ok = True
    for p in range(n // page):
        keys = ck[0][p * page:(p + 1) * page]
        for h in range(keys.shape[1]):
            qk = torch.einsum("gd,td->gt", q[0, h * group:(h + 1) * group], keys[:, h]).max()
            ok &= bool(sc[h, p] >= qk - 1e-4)
    check(ok, "bound holds over the whole 32-token page")


if __name__ == "__main__":
    test_page_spanning_blocks()
    test_full_budget_is_exact()
    test_upper_bound()
    test_selection_matches_bruteforce()
    test_ttl_accounting()
    print("\nall checks passed" if not FAILURES else f"\n{len(FAILURES)} FAILED: {FAILURES}")
    raise SystemExit(1 if FAILURES else 0)
