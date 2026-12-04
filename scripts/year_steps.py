"""How far the embedding moves as a 12-period year slides forward, read without the digging model's yes or no.

Reads data/sites/<name>/sliding_year_emb.npz (scripts/sliding_year.py). Movement is 1 - cosine on the 64 dims the
digging model uses; its gate opens between LO and HI. Printed as the median over the center 160 m and over the rest
of the inner square:
  vs published 2025: each sliding year against the published year, with the same probability.
  step k: each sliding year against our own year ending k periods earlier, with the digging model's probability
          with no gate (p).

Run: uv run python scripts/year_steps.py <name> [<name> ...]
"""
import sys

import numpy as np

from embed import deq
from score import CUT, HI, LO, B, W, unit

STEPS = (1, 3, 6)


def dig(before, after):
    """The digging model's probability with no gate, and the movement."""
    b, a = unit(before[..., :64]), unit(after[..., :64])
    x = np.concatenate([b, a, a * b, (a - b) ** 2], -1)
    return 1 / (1 + np.exp(-(x @ W + B))), 1 - (a * b).sum(-1)


def main():
    c = np.zeros((128, 128), bool)
    c[56:72, 56:72] = True
    rest = np.zeros((128, 128), bool)
    rest[32:-32, 32:-32] = True
    rest &= ~c
    print(f"gate opens from {LO:.3f} to {HI:.3f}; cut {CUT}")
    for name in sys.argv[1:]:
        d = np.load(f"data/sites/{name}/sliding_year_emb.npz")
        emb, pub, last = deq(d["emb"]), deq(d["pub"]), [str(x) for x in d["last"]]
        print(f"== {name}: movement, center / rest (median)")
        print(f"{'last period':<12} {'vs published, p':>25} " + " ".join(f"{'step ' + str(k) + ', p':>25}" for k in STEPS))
        for m, e in enumerate(emb):
            p, ch = dig(pub, e)
            row = f"{last[m]:<12}   {np.median(ch[c]):.3f}/{np.median(ch[rest]):.3f} p {np.median(p[c]):.2f}/{np.median(p[rest]):.2f}"
            for k in STEPS:
                if m < k:
                    row += f" {'-':>25}"
                    continue
                p, ch = dig(emb[m - k], e)
                row += f"   {np.median(ch[c]):.3f}/{np.median(ch[rest]):.3f} p {np.median(p[c]):.2f}/{np.median(p[rest]):.2f}"
            print(row)


if __name__ == "__main__":
    main()
