"""Does a digging model that sees a pixel's neighborhood beat one that sees the pixel alone?

Uses the lidar squares on disk (a dug square and a quiet square at each of four US sites, published OlmoEarth
embeddings of the before and after year). Each site is scored by models taught on the other three. All models are
the same logistic recipe on [b, a, a*b, (a-b)^2] of unit 64-d vectors; they differ only in what they see:

  pixel         the pixel's own features
  smooth k      the pixel model's score averaged over k x k pixels
  hood k        the pixel's features plus the mean of the features over k x k pixels
  hood k+sd     the same plus the spread of plain change over k x k pixels

Reported per held-out site, on labeled pixels at least 320 m from the square's edge: average precision, and at the
cutoff that finds 80% of moved ground, the share of unchanged ground lit (all of it, and the part more than 100 m
from moved ground). The shipped model is listed for reference; it was fitted with at least three of these sites.

Run: uv run python scripts/neighborhood.py            the leave-one-site-out comparison
     uv run python scripts/neighborhood.py shipped    the shipped score averaged over k x k pixels
"""
import json
import resource
import time

import numpy as np
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from embed import deq
from score import score as shipped

SITES = ("fishers-in", "four-corners-fl", "lakewood-ranch-fl", "mountain-pass-ca")
N_POS, N_NEG = 6000, 30000  # per square, as the shipped model was taught
FIND = 0.8
RNG = np.random.default_rng(0)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def mean_k(x, k):
    return ndimage.uniform_filter(x, size=(k, k) + (1,) * (x.ndim - 2), mode="nearest")


def load(name):
    t = np.load(f"data/sites/truth-{name}/truth.npz")
    b, a = unit(deq(t["pub_b"])[..., :64]), unit(deq(t["pub_a"])[..., :64])
    f = np.concatenate([b, a, a * b, (a - b) ** 2], -1).astype(np.float32)
    y = t["y"]
    inner = np.zeros(y.shape, bool)
    inner[32:-32, 32:-32] = True
    far = ndimage.distance_transform_edt(y != 1) > 10  # more than 100 m from moved ground
    return {"f": f, "change": 1 - (a * b).sum(-1), "y": y, "inner": inner, "far": far,
            "ship": shipped(deq(t["pub_b"]), deq(t["pub_a"]))[0]}


def feats(sq, kind):
    """Feature planes [256, 256, n] for one model kind: 'pixel', 'hood3', 'hood5+sd' ..."""
    if kind == "pixel":
        return sq["f"]
    k = int(kind[4:].split("+")[0])
    out = [sq["f"], mean_k(sq["f"], k)]
    if kind.endswith("+sd"):
        m = mean_k(sq["change"], k)
        out.append(np.sqrt(np.maximum(mean_k(sq["change"] ** 2, k) - m ** 2, 0))[..., None])
    return np.concatenate(out, -1)


def sample(sq):
    y = sq["y"].ravel()
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    take = lambda ix, n: ix if len(ix) <= n else RNG.choice(ix, n, replace=False)
    return np.concatenate([take(pos, N_POS), take(neg, N_NEG)])


def report(label, s, y, m, far):
    """AP and, at the cutoff finding FIND of moved ground, unchanged ground lit (all, and far from moved)."""
    pos, neg = s[m & (y == 1)], s[m & (y == 0)]
    cut = np.quantile(pos, 1 - FIND)
    ap = average_precision_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])
    fneg = s[m & (y == 0) & far]
    print(f"  {label:<12} AP {ap:.3f}   unchanged lit {(neg > cut).mean():6.2%}   far unchanged lit "
          f"{(fneg > cut).mean() if len(fneg) else float('nan'):6.2%}")
    return ap, float((neg > cut).mean())


def main():
    t0 = time.time()
    sq = {n: load(n) for s in SITES for n in (s, s + "-quiet")}
    idx = {n: sample(q) for n, q in sq.items()}
    kinds = ("pixel", "hood3", "hood5", "hood9", "hood5+sd", "hood9+sd")
    rows = {}
    for held in SITES:
        train = [n for n in sq if not n.startswith(held)]
        test = (held, held + "-quiet")
        y = np.concatenate([sq[n]["y"].ravel() for n in test])
        m = np.concatenate([(sq[n]["inner"] & (sq[n]["y"] >= 0)).ravel() for n in test])
        far = np.concatenate([sq[n]["far"].ravel() for n in test])
        print(f"{held}: taught on {len(train)} squares; moved {int((y[m] == 1).sum())}, unchanged {int((y[m] == 0).sum())}")
        rows.setdefault("shipped", []).append(report("shipped", np.concatenate([sq[n]["ship"].ravel() for n in test]), y, m, far))
        for kind in kinds:
            X = np.concatenate([feats(sq[n], kind).reshape(-1, feats(sq[n], kind).shape[-1])[idx[n]] for n in train])
            yt = np.concatenate([sq[n]["y"].ravel()[idx[n]] for n in train])
            mu, sd = X.mean(0), X.std(0) + 1e-6
            lr = LogisticRegression(C=0.3, max_iter=3000, class_weight="balanced").fit((X - mu) / sd, yt)
            maps = [lr.predict_proba((feats(sq[n], kind).reshape(-1, X.shape[1]) - mu) / sd)[:, 1].reshape(256, 256) for n in test]
            rows.setdefault(kind, []).append(report(kind, np.concatenate([p.ravel() for p in maps]), y, m, far))
            if kind == "pixel":
                for k in (3, 5, 9):
                    s = np.concatenate([mean_k(p, k).ravel() for p in maps])
                    rows.setdefault(f"smooth{k}", []).append(report(f"smooth{k}", s, y, m, far))
    print(f"\nmean over the four held-out sites (find {FIND:.0%} of moved ground)")
    for k, v in rows.items():
        ap, lit = np.mean(v, 0)
        print(f"  {k:<12} AP {ap:.3f}   unchanged lit {lit:6.2%}")
    json.dump({k: v for k, v in rows.items()}, open("results/neighborhood.json", "w"))
    print(f"{time.time() - t0:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30:.1f} GB")




def shipped_smooth():
    """The shipped model's score averaged over k x k pixels: a neighborhood with nothing new to teach."""
    for held in SITES:
        sq = {n: load(n) for n in (held, held + "-quiet")}
        y = np.concatenate([q["y"].ravel() for q in sq.values()])
        m = np.concatenate([(q["inner"] & (q["y"] >= 0)).ravel() for q in sq.values()])
        far = np.concatenate([q["far"].ravel() for q in sq.values()])
        print(held)
        for k in (1, 3, 5, 9, 15):
            report(f"shipped k={k}", np.concatenate([mean_k(q["ship"], k).ravel() for q in sq.values()]), y, m, far)


if __name__ == "__main__":
    import sys
    shipped_smooth() if sys.argv[1:] == ["shipped"] else main()
