"""`split_kv_cache` must return the SAME keys and values from either layout.

The point is not that it runs. A wrong layout read raises nothing -- it returns
the wrong bytes, and the run reports a plausible accuracy. So each case here
builds a cache whose contents are known by construction, writes the SAME logical
(block, token, head, dim) values into both physical layouts, and demands the two
splits agree element-for-element.

    python tests/test_kv_layout.py        (CPU, no vLLM, no GPU)
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from swa_bench.kv_layout import assert_kv_layout_sane, split_kv_cache  # noqa: E402

NB, BS, H, D = 7, 16, 3, 8
failures = []


def check(name, cond):
    print(f"  {'ok  ' if cond else 'FAIL'}  {name}")
    if not cond:
        failures.append(name)


def build_reference():
    """Distinct value per (block, token, head, dim), and K != V everywhere."""
    k = torch.arange(NB * BS * H * D, dtype=torch.float32).reshape(NB, BS, H, D)
    v = -k - 1.0
    return k, v


def main():
    k_ref, v_ref = build_reference()

    print("vLLM 0.24 layout (num_blocks, 2, block_size, H, d):")
    legacy = torch.stack([k_ref, v_ref], dim=1)
    check("shape is 5-D as expected", legacy.shape == (NB, 2, BS, H, D))
    k_got, v_got = split_kv_cache(legacy)
    check("keys match reference", torch.equal(k_got, k_ref))
    check("values match reference", torch.equal(v_got, v_ref))

    print("\nvLLM 0.27 layout (num_blocks, H, block_size, 2*d):")
    # Physical: head axis before token axis, K and V concatenated on the content
    # dim. Build it from the SAME reference so any index mix-up shows up.
    packed = torch.cat([k_ref.permute(0, 2, 1, 3), v_ref.permute(0, 2, 1, 3)], dim=-1)
    check("shape is 4-D as expected", packed.shape == (NB, H, BS, 2 * D))
    k_got, v_got = split_kv_cache(packed)
    check("keys match reference", torch.equal(k_got, k_ref))
    check("values match reference", torch.equal(v_got, v_ref))
    check("logical shape is [nb, block_size, H, d]", k_got.shape == (NB, BS, H, D))
    check("no copy was made (K is a view)", k_got._base is not None)
    check("no copy was made (V is a view)", v_got._base is not None)

    print("\nthe two layouts agree with each other:")
    k_a, v_a = split_kv_cache(legacy)
    k_b, v_b = split_kv_cache(packed)
    check("keys identical across layouts", torch.equal(k_a, k_b))
    check("values identical across layouts", torch.equal(v_a, v_b))

    print("\nK and V are not confused for one another:")
    # The cheapest way to be wrong is to return V as K. Reference makes V = -K-1,
    # so an equal result here would mean exactly that bug.
    check("K differs from V", not torch.equal(k_b, v_b))
    check("V is the negative half, not the first half", torch.equal(v_b, -k_ref - 1.0))

    print("\nsanity guard:")
    assert_kv_layout_sane(k_b, v_b, num_kv_heads=H, head_size=D,
                          block_size=BS, where="test")
    check("accepts a correct layout", True)
    try:
        assert_kv_layout_sane(k_b, v_b, num_kv_heads=H + 1, head_size=D,
                              block_size=BS, where="test")
        check("rejects a wrong head count", False)
    except RuntimeError:
        check("rejects a wrong head count", True)

    print("\nunrecognised layouts are refused, not guessed at:")
    for bad, why in ((torch.zeros(NB, BS, H), "3-D"),
                     (torch.zeros(NB, H, BS, 2 * D + 1), "odd content dim")):
        try:
            split_kv_cache(bad)
            check(f"refuses {why}", False)
        except RuntimeError:
            check(f"refuses {why}", True)

    print(f"\n{'FAILED: ' + ', '.join(failures) if failures else 'all checks passed'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
