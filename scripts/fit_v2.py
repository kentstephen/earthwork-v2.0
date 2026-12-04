"""Candidates for a better digging model, compared on the whole-grid teaching set (scripts/teach_set.py).

Every site sits in one of four folds and is scored only by models taught without its fold. Candidates:

  lr_v1    the shipped recipe: logistic regression on [b, a, a*b, (a-b)^2]; building and mining sites teach moved
           and unchanged ground, burns and dunes teach unchanged, farms, marsh and storm only test
  lr_all   the same, with farms, marsh and storm also taught as ground nobody dug
  net1     a small network on the same per-pixel features, taught on every kind
  net5     the same network reading a 5 x 5 pixel neighborhood (two 3 x 3 layers)
  net9     reading a 9 x 9 pixel neighborhood (four 3 x 3 layers)

Reported as the first fit of this model was: average precision per held-out digging site, and, at the cutoff
that finds 60% of held-out moved ground (the mean over sites), the share of unchanged ground lit, by kind.

Run: uv run python scripts/fit_v2.py [candidate ...]
"""
import json
import os
import resource
import sys
import time

import numpy as np
import torch
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from torch import nn

from embed import deq
from teach_set import OUT, SITES

DIG = ("building", "mining")
V1_QUIET = ("burn", "dunes")
FOLDS = 4
N_POS, N_NEG = 6000, 30000
FIND = 0.6
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
RNG = np.random.default_rng(0)
NETS = {"net1": (1, 2), "net5": (3, 2), "net9": (3, 4)}  # kernel, layers
STEPS, BATCH, PATCH = 4000, 48, 48


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def load():
    """Every site on disk: unit before and after vectors (float16), labels, kind, fold."""
    D, count = {}, {}
    for name, kind, *_ in SITES:
        p = f"{OUT}/{name}.npz"
        if not os.path.exists(p):
            continue
        z = np.load(p)
        y = z["y"].copy()
        if kind not in DIG:  # lidar change here is not digging to learn from; only its unchanged ground counts
            y[y == 1] = -1
        group = "dig" if kind in DIG else kind
        D[name] = {"kind": kind, "y": y, "fold": count.get(group, 0) % FOLDS,
                   "b": unit(deq(z["pub_b"][..., :64])).astype(np.float16),
                   "a": unit(deq(z["pub_a"][..., :64])).astype(np.float16)}
        count[group] = count.get(group, 0) + 1
    return D


def feats(b, a):
    b, a = b.astype(np.float32), a.astype(np.float32)
    return np.concatenate([b, a, a * b, (a - b) ** 2], -1)


def rows(d):
    y = d["y"].ravel()
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    take = lambda ix, n: ix if len(ix) <= n else RNG.choice(ix, n, replace=False)
    ix = np.concatenate([take(pos, N_POS), take(neg, N_NEG)])
    return feats(d["b"].reshape(-1, 64)[ix], d["a"].reshape(-1, 64)[ix]), y[ix]


def fit_lr(D, train):
    X, y = zip(*(rows(D[n]) for n in train))
    X, y = np.concatenate(X), np.concatenate(y)
    m = LogisticRegression(C=0.3, max_iter=3000, class_weight="balanced").fit(X, y)
    w, b = m.coef_[0].astype(np.float32), float(m.intercept_[0])
    return lambda d: 1 / (1 + np.exp(-(feats(d["b"], d["a"]) @ w + b)))


class Net(nn.Module):
    def __init__(self, k, layers, mu, sd):
        super().__init__()
        self.register_buffer("mu", mu.view(1, -1, 1, 1))
        self.register_buffer("sd", sd.view(1, -1, 1, 1))
        seq, c = [nn.Conv2d(256, 64, 1), nn.ReLU()], 64
        for _ in range(layers):
            seq += [nn.Conv2d(c, 32, k, padding=k // 2), nn.ReLU()]
            c = 32
        self.seq = nn.Sequential(*seq, nn.Conv2d(c, 1, 1))

    def forward(self, b, a):  # [n, 64, h, w] each
        x = torch.cat([b, a, a * b, (a - b) ** 2], 1)
        return self.seq((x - self.mu) / self.sd)[:, 0]


def fit_net(D, train, kind, seed=0):
    k, layers = NETS[kind]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = np.concatenate([rows(D[n])[0] for n in train])
    net = Net(k, layers, torch.tensor(X.mean(0)), torch.tensor(X.std(0) + 1e-6)).to(DEV)
    del X
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=STEPS)
    moved = {n: np.argwhere(D[n]["y"] == 1) for n in train}
    labeled = {n: np.argwhere(D[n]["y"] >= 0) for n in train}
    train = [n for n in train if len(labeled[n])]
    h = PATCH // 2
    for step in range(STEPS):
        bs, as_, ys = [], [], []
        for _ in range(BATCH):
            n = train[rng.integers(len(train))]
            pool = moved[n] if len(moved[n]) and rng.random() < 0.5 else labeled[n]
            r, c = pool[rng.integers(len(pool))]
            size = D[n]["y"].shape[0]
            r, c = int(np.clip(r + rng.integers(-h, h), h, size - h)), int(np.clip(c + rng.integers(-h, h), h, size - h))
            s = (slice(r - h, r + h), slice(c - h, c + h))
            bs.append(D[n]["b"][s]), as_.append(D[n]["a"][s]), ys.append(D[n]["y"][s])
        b = torch.tensor(np.stack(bs).astype(np.float32)).permute(0, 3, 1, 2).to(DEV)
        a = torch.tensor(np.stack(as_).astype(np.float32)).permute(0, 3, 1, 2).to(DEV)
        y = torch.tensor(np.stack(ys)).to(DEV)
        loss = nn.functional.binary_cross_entropy_with_logits(net(b, a), (y == 1).float(), reduction="none")
        pos, neg = y == 1, y == 0  # moved and unchanged ground weigh the same in a batch (no masked indexing: slow on mps)
        loss = (loss * (pos * 0.5 / pos.sum().clamp(min=1) + neg * 0.5 / neg.sum().clamp(min=1))).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    net.eval()

    def score(d):
        with torch.no_grad():
            b = torch.tensor(d["b"].astype(np.float32)).permute(2, 0, 1)[None].to(DEV)
            a = torch.tensor(d["a"].astype(np.float32)).permute(2, 0, 1)[None].to(DEV)
            return torch.sigmoid(net(b, a))[0].cpu().numpy()
    return score


def summarize(label, S, D, out):
    """S: site -> score map. AP per digging site; unchanged ground lit by kind at the cutoff finding FIND of moved."""
    dig = [n for n in S if D[n]["kind"] in DIG and (D[n]["y"] == 1).any()]
    ap = {n: average_precision_score(D[n]["y"][D[n]["y"] >= 0], S[n][D[n]["y"] >= 0]) for n in dig}
    lo, hi = 0.0, 1.0
    for _ in range(40):  # the cutoff where the mean share of moved ground found is FIND
        cut = (lo + hi) / 2
        found = np.mean([(S[n][D[n]["y"] == 1] > cut).mean() for n in dig])
        lo, hi = (cut, hi) if found > FIND else (lo, cut)
    lit = {}
    for n in S:
        neg = S[n][D[n]["y"] == 0]
        if len(neg):
            lit.setdefault("dig" if D[n]["kind"] in DIG else D[n]["kind"], []).append(float((neg > cut).mean()))
    lit = {k: float(np.mean(v)) for k, v in sorted(lit.items())}
    found = {n: float((S[n][D[n]["y"] == 1] > cut).mean()) for n in dig}
    out[label] = {"ap": ap, "mean_ap": float(np.mean(list(ap.values()))), "cut": cut, "lit": lit, "found": found}
    print(f"{label:<14} mean AP {out[label]['mean_ap']:.3f}  cut {cut:.3f}  unchanged lit: "
          + "  ".join(f"{k} {v:.3f}" for k, v in lit.items()), flush=True)


def main():
    t0 = time.time()
    want = sys.argv[1:] or ["lr_v1", "lr_all", "net1", "net5", "net9"]
    D = load()
    print(f"{len(D)} sites loaded in {time.time() - t0:.0f} s; folds: "
          + "; ".join(f"{f}: " + " ".join(n for n in D if D[n]["fold"] == f) for f in range(FOLDS)), flush=True)
    out = {}
    for cand in want:
        t = time.time()
        S = {}
        for f in range(FOLDS):
            train = [n for n in D if D[n]["fold"] != f]
            if cand == "lr_v1":
                train = [n for n in train if D[n]["kind"] in DIG + V1_QUIET]
            fn = fit_lr(D, train) if cand.startswith("lr") else fit_net(D, train, cand)
            for n in D:
                if D[n]["fold"] == f:
                    S[n] = fn(D[n]).astype(np.float32)
        summarize(cand, S, D, out)
        summarize(cand + " avg3", {n: ndimage.uniform_filter(s, 3, mode="nearest") for n, s in S.items()}, D, out)
        np.savez_compressed(f"{OUT}/scores_{cand}.npz", **{n: s.astype(np.float16) for n, s in S.items()})
        print(f"   {cand}: {time.time() - t:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30:.1f} GB", flush=True)
    print("\naverage precision by held-out digging site")
    names = list(next(iter(out.values()))["ap"])
    print(f"{'':<20}" + "".join(f"{k:>14}" for k in out))
    for n in names:
        print(f"{n:<20}" + "".join(f"{out[k]['ap'][n]:>14.3f}" for k in out))
    print("\nshare of moved ground found at each candidate's cutoff, by held-out digging site")
    print(f"{'':<20}" + "".join(f"{k:>14}" for k in out))
    for n in names:
        print(f"{n:<20}" + "".join(f"{out[k]['found'][n]:>14.3f}" for k in out))
    prev = json.load(open("results/fit_v2.json")) if os.path.exists("results/fit_v2.json") else {}
    json.dump({**prev, **out}, open("results/fit_v2.json", "w"), indent=1)


if __name__ == "__main__":
    main()
