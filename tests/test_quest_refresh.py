#!/usr/bin/env python
"""GPU checks for refresh-interval Quest (quest_kernels.decode_refresh).

    CUDA_VISIBLE_DEVICES=4 python tests/test_quest_refresh.py
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import torch

from swa_bench import quest_attention as qa
from swa_bench.quest_kernels import decode_refresh, page_scores_triton

FAIL = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        FAIL.append(what)


def main():
    torch.manual_seed(0)
    dev = "cuda"
    B, H, G, d, bs, page, W, budget = 6, 4, 6, 128, 16, 32, 256, 512
    ctx = 8192
    maxb = -(-(ctx + 64) // bs)
    nb = B * maxb + 1
    kv = torch.randn(nb, 2, bs, H, d, device=dev, dtype=torch.bfloat16)
    kc, vc = kv.unbind(1)
    bt = (torch.randperm(nb - 1, device=dev)[: B * maxb] + 1).view(B, maxb).to(torch.int32)
    n0 = torch.tensor([5000, 3000, 700, 0, 6000, 4097], device=dev, dtype=torch.int32)
    scale = d ** -0.5
    for R in (1, 128):
        print(f"\n[refresh {R}]")
        ref_st = qa.QuestState(kc, page, track=False)
        st = qa.QuestState(kc, page, track=False)
        for s_ in (ref_st, st):
            for i in range(B):
                n = int(n0[i])
                if n:
                    s_.summarise(kc, bt[i:i + 1], n0[i:i + 1], torch.tensor([0], device=dev), -(-n // page))
        st.ensure_refresh_buffers(budget // page)
        saved = {}
        worst_same, worst_ref = 0.0, 0.0
        for step in range(300):
            L = torch.where(n0 > 0, n0 + step, n0)
            q = torch.randn(B, H * G, d, device=dev, dtype=torch.bfloat16)
            out = decode_refresh(st, q, kc, vc, bt, L, window=W, num_sinks=256, budget=budget,
                                 scale=scale, refresh=R).float()
            if R == 1:
                a = ref_st.decode_fused(q, kc, vc, bt, L, window=W, num_sinks=256, budget=budget,
                                        scale=scale).float()
                worst_same = max(worst_same, (a - out).abs().max().item())
                continue
            # reference: the selection made at the last refresh + window from its start
            if step % R == 0:
                ref_st.summarise(kc, bt, L, (L.long() - 1).clamp(min=0) // page, 1)
                sc = page_scores_triton(q, ref_st.mn, ref_st.mx, bt, L, page, ref_st.ppb, bpp=ref_st.bpp)
                pages, _ = qa.select_pages(sc, L, page=page, k_pages=budget // page, window=W,
                                           sink_pages=256 // page)
                ws = ((L.long() - W).clamp(min=0) // page) * page
                saved = {"pages": pages, "ws": ws}
            else:
                ref_st.summarise(kc, bt, L, (L.long() - 1).clamp(min=0) // page, 1)
            pages, ws = saved["pages"], saved["ws"]
            offs = torch.arange(page, device=dev)
            sel = (pages.clamp(min=0).unsqueeze(-1) * page + offs).reshape(B, H, -1)
            sel_ok = (pages >= 0).unsqueeze(-1).expand(-1, -1, -1, page).reshape(B, H, -1)
            wl = W + R + page
            wpos = ws.view(B, 1, 1) + torch.arange(wl, device=dev).view(1, 1, wl)
            wok = wpos < L.view(B, 1, 1).long()
            pos = torch.cat([sel, wpos.expand(B, H, wl)], -1)
            ok = torch.cat([sel_ok & (sel < L.view(B, 1, 1)), wok.expand(B, H, wl)], -1)
            ref = qa.gathered_attention(q.float(), qa.gather_tokens(kc, bt, pos.clamp(min=0)).float(),
                                        qa.gather_tokens(vc, bt, pos.clamp(min=0)).float(), ok, scale, G)
            live = L.bool()
            worst_ref = max(worst_ref, ((out - ref)[live].norm() / ref[live].norm()).item())
        if R == 1:
            check(worst_same < 2e-2, f"refresh=1 matches per-step fused (max abs {worst_same:.2e})")
        else:
            check(worst_ref < 5e-3, f"refresh={R} matches stored-selection reference over 300 steps "
                                    f"(worst rel err {worst_ref:.2e})")
    print("\nall checks passed" if not FAIL else f"\n{len(FAIL)} FAILED")
    raise SystemExit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
