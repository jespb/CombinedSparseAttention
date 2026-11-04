#!/usr/bin/env python
"""GPU checks for the fused Quest decode path (swa_bench/quest_kernels.py).

    CUDA_VISIBLE_DEVICES=4 python tests/test_quest_fused.py
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import torch

from swa_bench import quest_attention as qa
from swa_bench.quest_kernels import page_scores_triton, summarise_newest_triton

FAIL = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        FAIL.append(what)


def main():
    torch.manual_seed(0)
    dev = "cuda"
    B, H, G, d, bs, ctx = 8, 4, 6, 256, 16, 16384
    maxb = -(-(ctx + 64) // bs)
    nb = B * maxb + 1
    kv = torch.randn(nb, 2, bs, H, d, device=dev, dtype=torch.bfloat16)
    kc, vc = kv.unbind(1)
    bt = (torch.randperm(nb - 1, device=dev)[: B * maxb] + 1).view(B, maxb).to(torch.int32)
    q = torch.randn(B, H * G, d, device=dev, dtype=torch.bfloat16)
    L = torch.tensor([16000, 300, 17, 0, 4000, 16383, 1025, 12345], device=dev, dtype=torch.int32)
    for page in (16, 32):
        print(f"\n[page {page}]")
        st = qa.QuestState(kc, page, track=False)
        full = torch.full((B,), ctx, device=dev, dtype=torch.int32)
        for i in range(B):
            st.summarise(kc, bt[i:i + 1], full[i:i + 1], torch.tensor([0], device=dev), ctx // page)
        st2 = qa.QuestState(kc, page, track=False)
        st2.mn.copy_(st.mn); st2.mx.copy_(st.mx)
        st.summarise(kc, bt, L, (L.long() - 1).clamp(min=0) // page, 1)
        summarise_newest_triton(kc, bt, L, st2.mn, st2.mx, page, st2.ppb, st2.bpp)
        check(torch.equal(st.mn, st2.mn) and torch.equal(st.mx, st2.mx),
              "Triton newest-page summaries == PyTorch")
        for budget in (256, 1024):
            sc = page_scores_triton(q, st.mn, st.mx, bt, L, page, st.ppb, bpp=st.bpp)
            pos, valid, _, _ = qa.select_positions(sc, L, page=page, k_pages=budget // page,
                                                   window=256, sink_pages=256 // page)
            ref = qa.gathered_attention(q.float(), qa.gather_tokens(kc, bt, pos).float(),
                                        qa.gather_tokens(vc, bt, pos).float(), valid, d ** -0.5, G)
            out = st.decode_fused(q, kc, vc, bt, L, window=256, num_sinks=256,
                                  budget=budget, scale=d ** -0.5).float()
            live = L.bool()
            rel = ((out - ref)[live].norm() / ref[live].norm()).item()
            check(rel < 5e-3, f"budget {budget}: fused vs fp32 reference rel err {rel:.2e}")
            check(torch.all(out[~live] == 0).item(), f"budget {budget}: padding row is zero")
    print("\nall checks passed" if not FAIL else f"\n{len(FAIL)} FAILED")
    raise SystemExit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
