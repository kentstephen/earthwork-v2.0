"""The shipped digging model and v2 side by side on the squares on disk.

For each square: the share of inner pixels each model lights between the first and last published year, and from
the last published year to our own 2026 embedding. Then the four lidar squares: average precision, moved ground
found and unchanged ground lit (both models were taught with these sites, so this compares, it does not test).

Run: uv run python scripts/v2_check.py
"""
import json
import os

import numpy as np
from sklearn.metrics import average_precision_score

from embed import deq
from score import ours_of, unit

MODELS = {k: json.load(open(f"models/{f}.json")) for k, f in (("v1", "olmo_earthwork"), ("v2", "olmo_earthwork_v2"))}
SQUARES = ("suzhou", "kolwezi", "mobimbi", "xiongan-e", "xiongan-w", "farm-iowa", "farm-fresno",
           "truth-fishers-in-quiet", "truth-four-corners-fl-quiet", "truth-lakewood-ranch-fl-quiet",
           "truth-mountain-pass-ca-quiet")
LIDAR = ("fishers-in", "four-corners-fl", "lakewood-ranch-fl", "mountain-pass-ca")


def score(M, before, after):
    b, a = unit(before[..., :64]), unit(after[..., :64])
    p = 1 / (1 + np.exp(-(np.concatenate([b, a, a * b, (a - b) ** 2], -1) @ np.array(M["w"], np.float32) + M["b"])))
    lo, hi = M["bounds"]
    return p * np.clip((1 - (a * b).sum(-1) - lo) / (hi - lo), 0, 1)


def main():
    print(f"{'square':<32} {'pair':<28} {'v1 lit':>8} {'v2 lit':>8}")
    for name in SQUARES:
        if not os.path.exists(f"data/sites/{name}/2026p.npz"):
            continue
        d = np.load(f"data/sites/{name}/2026p.npz")
        pub = {int(k[4:]): deq(d[k]) for k in d.files if k.startswith("pub_")}
        years = sorted(pub)
        n = pub[years[0]].shape[0]
        inner = np.zeros((n, n), bool)
        inner[32:-32, 32:-32] = True
        pairs = [(f"published {years[0]} -> {years[-1]}", pub[years[0]], pub[years[-1]]),
                 (f"published {years[-1]} -> ours 2026", pub[years[-1]], ours_of(name, "2026p"))]
        for label, b, a in pairs:
            lit = [(score(M, b, a)[inner] > M["cut"]).mean() for M in MODELS.values()]
            print(f"{name:<32} {label:<28} {lit[0]:>8.1%} {lit[1]:>8.1%}")
    print(f"\n{'lidar square':<22} {'':<4} {'AP':>6} {'moved found':>12} {'unchanged lit':>14}")
    for site in LIDAR:
        t = np.load(f"data/sites/truth-{site}/truth.npz")
        y = t["y"]
        inner = np.zeros(y.shape, bool)
        inner[32:-32, 32:-32] = True
        for k, M in MODELS.items():
            s = score(M, deq(t["pub_b"]), deq(t["pub_a"]))
            m = inner & (y >= 0)
            print(f"{site:<22} {k:<4} {average_precision_score(y[m], s[m]):>6.3f} {(s[inner & (y == 1)] > M['cut']).mean():>12.1%} "
                  f"{(s[inner & (y == 0)] > M['cut']).mean():>14.2%}")


if __name__ == "__main__":
    main()
