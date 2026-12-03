"""One snapshot read together with the square's own published history.

The translator (translate_looks.py) had to guess a full-year embedding from one month alone. Here the published
embedding of an earlier year is given as context, so the question becomes "does this snapshot still fit what this
ground was?". Four ways to answer it, all from embeddings already on disk (single looks from translate_looks.py
singles, published years from history.py):

  group knn    no training. Pixels that were alike in the published before-year are peers. A pixel whose snapshot
               has drifted from the mean snapshot of its peers (peers within 200 m left out) is called changed.
  group line   no training. Within the square, fit snapshot = line(published before-year), refit on the better
               half, and score each pixel by how badly it fits.
  head         a small network on [published before-year, snapshot] -> changed or not. The answers come from the
               yearly digging model on published pairs of years, and from same-year pairs (nothing changed).
  head + hist  the same with the square's earlier published years added: their mean, how much the pixel moved from
               year to year, and the highest yearly digging score it had before.

One region is held out at a time: the heads are fitted without it, and the cut of the two group scores is set on
same-year pairs of the other regions (1% lit there).

With LOOKS=win3 in the environment the snapshot is a window of three periods (translate_looks.py singles 3) in
place of one period, and the outputs carry that name (results/context_win3.csv).

Run: uv run python scripts/context_looks.py
"""
import csv
import os

import numpy as np
import torch

from embed import deq
from score import CUT, unit
from score import score as dig
from translate_looks import LOOKS, load, region_of, square_years

K, RADIUS = 30, 20          # peers per pixel; peers closer than this many pixels are left out
PER_CASE = 800              # pixels drawn from each training case
METHODS = ("group knn", "group line", "head", "head + hist")
rng = np.random.default_rng(0)
torch.manual_seed(0)
_ctx, _nbr = {}, {}


def context(s, yb):
    """Per pixel, from published years up to yb: the before-year, the mean of the last three, and three numbers."""
    key = (s["name"], yb)
    if key not in _ctx:
        ys = [y for y in sorted(s["hist"]) if y <= yb]
        u = {y: unit(deq(s["hist"][y])).reshape(-1, 64) for y in ys[-5:]}
        pairs = list(zip(ys[-5:], ys[-4:]))
        vol = np.mean([1 - (u[a] * u[b]).sum(1) for a, b in pairs], 0) if pairs else np.zeros(len(u[yb]), np.float32)
        past = np.max([dig(u[a], u[b])[0] for a, b in pairs], 0) if pairs else np.zeros(len(u[yb]), np.float32)
        extra = np.stack([vol * 10, past, np.full(len(vol), min(len(ys), 5) / 5)], 1).astype(np.float32)
        _ctx[key] = (u[yb], unit(np.mean([u[y] for y in ys[-3:]], 0)), extra)
    return _ctx[key]


def neighbors(s, yb):
    key = (s["name"], yb)
    if key not in _nbr:
        b, h = torch.from_numpy(context(s, yb)[0]), s["e"].shape[0]
        r, c = torch.arange(h * h) // h, torch.arange(h * h) % h
        out = []
        for i in range(0, h * h, 2048):
            sim = b[i:i + 2048] @ b.T
            near = ((r[i:i + 2048, None] - r[None]).abs() <= RADIUS) & ((c[i:i + 2048, None] - c[None]).abs() <= RADIUS)
            sim[near] = -2
            out.append(sim.topk(K).indices)
        _nbr[key] = torch.cat(out).numpy()
    return _nbr[key]


def cosd(a, b):
    return 1 - (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-9)


def group_knn(s, yb, snap):
    d = cosd(snap, snap[neighbors(s, yb)].mean(1))
    return d / max(np.quantile(d, .25), 1e-9)


def group_line(s, yb, snap):
    x = np.concatenate([context(s, yb)[0], np.ones((len(snap), 1), np.float32)], 1).astype(np.float64)
    keep = np.ones(len(x), bool)
    for _ in range(2):
        w = np.linalg.solve(x[keep].T @ x[keep] + 1e-4 * keep.sum() * np.eye(65), x[keep].T @ snap[keep])
        d = cosd(snap, (x @ w).astype(np.float32))
        keep = d <= np.median(d)
    return d / max(np.quantile(d, .25), 1e-9)


def features(s, yb, snap):
    b, hm, extra = context(s, yb)
    return np.concatenate([b * 8, snap * 11, hm * 8, extra], 1)  # the first 192 columns are the plain head's input


def cases_of(s):
    """(kind, before-year) pairs a square-year is scored on."""
    yr, hist = s["year"], s["hist"]
    prev = [y for y in sorted(hist) if y < yr]
    if s["ours"]:
        return [("since", prev[-1])]
    out = [("null", yr)] if yr in hist else []
    lid = s["years"][0] if s["y"] is not None and yr == s["years"][1] else None
    for yb in sorted({*prev[:1], *prev[-2:], *([yr - 4] if yr - 4 in prev else []), *([lid] if lid else [])}):
        out.append(("lidar" if yb == lid else "teacher", yb))
    return out


def auc(score, pos):
    if pos.sum() < 50 or (~pos).sum() < 50:
        return np.nan
    rank = np.empty(len(score))
    rank[np.argsort(score, kind="stable")] = np.arange(1, len(score) + 1)
    return float((rank[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def train(x, y):
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 256), torch.nn.ReLU(), torch.nn.Linear(256, 64),
                              torch.nn.ReLU(), torch.nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    x, y = torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))
    weight = torch.tensor(min(float((1 - y).sum() / max(y.sum(), 1)), 10.0))
    for _ in range(6):
        for idx in torch.randperm(len(x)).split(4096):
            opt.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(net(x[idx])[:, 0], y[idx], pos_weight=weight).backward()
            opt.step()
    return lambda v: torch.sigmoid(net(torch.from_numpy(v))[:, 0]).detach().numpy()


def main():
    squares = [load(n, t) for n, t in square_years() if os.path.exists(f"data/sites/{n}/{t}_{LOOKS}.npz")]
    for s in squares:
        z = np.load(f"data/sites/{s['name']}/history.npz")
        s["hist"] = {int(y): z["e"][:, :, k] for k, y in enumerate(z["years"])}
        for y in set(s["pub"]) & set(s["hist"]):
            assert (s["pub"][y][..., :64] == s["hist"][y]).all(), (s["name"], y)
        s["ref"] = None
        f = f"data/sites/{s['name']}/{s['tag']}_emb.npz"
        if s["ours"] and os.path.exists(f):  # the call our own full-year embedding gives, to compare the months with
            from score import ours_of
            r0, h = int(np.load(f"data/sites/{s['name']}/{s['tag']}_{LOOKS}.npz")["r0"]), s["e"].shape[0]
            full = ours_of(s["name"], s["tag"])[r0:r0 + h, r0:r0 + h]
            s["ref"] = float((dig(deq(s["hist"][max(y for y in s["hist"] if y < s["year"])]), full)[0] > CUT).mean())

    # every case once: group scores, features, the yearly model's answer
    cases, tx, ty, treg = [], [], [], []
    for s in squares:
        h = s["e"].shape[0]
        for kind, yb in cases_of(s):
            teach = None
            if kind in ("teacher", "lidar"):
                teach = (dig(deq(s["hist"][yb]), deq(s["hist"][s["year"]]))[0] > CUT).ravel()
            elif kind == "null":
                teach = np.zeros(h * h, bool)
            for i, p in enumerate(s["periods"]):
                if not s["ok"][i].all():
                    continue
                snap = unit(deq(s["e"][:, :, i])).reshape(-1, 128)
                c = dict(s=s, kind=kind, yb=yb, i=i, period=p, teach=teach, region=region_of(s["name"]),
                         knn=group_knn(s, yb, snap), line=group_line(s, yb, snap))
                cases.append(c)
                if teach is not None:
                    pick = rng.choice(h * h, PER_CASE, replace=False)
                    tx.append(features(s, yb, snap)[pick]); ty.append(teach[pick]); treg.append(np.full(PER_CASE, c["region"]))
    tx, ty, treg = np.concatenate(tx).astype(np.float32), np.concatenate(ty), np.concatenate(treg)
    regions = sorted(set(treg) | {c["region"] for c in cases})
    print(f"{len(squares)} square-years, {len(cases)} cases, {len(tx)} training pixels ({ty.mean():.1%} changed by the "
          f"yearly model), regions: {', '.join(regions)}", flush=True)

    rows, maps = [], {}
    for reg in regions:
        tr = treg != reg
        heads = {"head": train(tx[tr][:, :192], ty[tr]), "head + hist": train(tx[tr], ty[tr])}
        # cut of the two group scores: 1% of same-year pixels lit in the other regions
        cut = {"head": .5, "head + hist": .5}
        for m, k in (("group knn", "knn"), ("group line", "line")):
            pool = np.concatenate([rng.choice(c[k], 400) for c in cases if c["kind"] == "null" and c["region"] != reg])
            cut[m] = float(np.quantile(pool, .99))
        for c in (c for c in cases if c["region"] == reg):
            s, h = c["s"], c["s"]["e"].shape[0]
            f = features(s, c["yb"], unit(deq(s["e"][:, :, c["i"]])).reshape(-1, 128)).astype(np.float32)
            sc = {"group knn": c["knn"], "group line": c["line"], "head": heads["head"](f[:, :192]),
                  "head + hist": heads["head + hist"](f)}
            for m in METHODS:
                lit = sc[m] > cut[m]
                mid = lit.reshape(h, h)[h // 2 - 8:h // 2 + 8, h // 2 - 8:h // 2 + 8]
                r = dict(region=reg, square=s["name"], tag=s["tag"], kind=c["kind"], before=c["yb"], period=c["period"],
                         method=m, lit=lit.mean(), center=mid.mean(), ref=s["ref"])
                if c["kind"] in ("teacher", "lidar"):
                    r.update(teach_auc=auc(sc[m], c["teach"]), span=s["year"] - c["yb"])
                if c["kind"] == "lidar":
                    y = s["y"].ravel()
                    pos, neg = y == 1, y == 0
                    at5 = sc[m] > np.quantile(sc[m][neg], .95)
                    r.update(found=lit[pos].mean() if pos.any() else np.nan, quiet_lit=lit[neg].mean(),
                             auc=auc(sc[m][pos | neg], pos[pos | neg]), found_at5=at5[pos].mean() if pos.any() else np.nan,
                             moved_px=int(pos.sum()))
                rows.append(r)
                if s["name"] == "suzhou" and c["kind"] == "since":
                    maps[f"{m}|{c['period']}"] = (sc[m] / cut[m]).reshape(h, h).astype(np.float16)
        print(f"  {reg} done", flush=True)
    np.savez_compressed(f"data/sites/suzhou/context_maps{'' if LOOKS == 'singles' else '_' + LOOKS}.npz", **maps)
    keys = ["region", "square", "tag", "kind", "before", "period", "method", "lit", "center", "ref", "found", "quiet_lit",
            "auc", "found_at5", "moved_px", "teach_auc", "span"]
    with open(f"results/context_{'looks' if LOOKS == 'singles' else LOOKS}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)

    med = lambda rs, k: float(np.nanmedian([r.get(k, np.nan) for r in rs])) if rs else float("nan")
    sel = lambda **kw: [r for r in rows if all(r.get(k) == v for k, v in kw.items())]
    print("\nNOTHING CHANGED (snapshot against the published embedding of the same year; share lit, median of the "
          "months / worst month)")
    for sq in sorted({(r["square"], r["tag"]) for r in sel(kind="null")}):
        print(f"{sq[0].removeprefix('truth-') + ' ' + sq[1]:<30}" + "  ".join(
            f"{m}: {med(rs, 'lit'):4.0%}/{max(r['lit'] for r in rs):4.0%}"
            for m in METHODS for rs in [sel(kind="null", square=sq[0], tag=sq[1], method=m)]))
    print("\nLIDAR (one month of the after-year against the published before-year; median of the months)")
    for sq in sorted({r["square"] for r in sel(kind="lidar")}):
        for m in METHODS:
            rs = sel(kind="lidar", square=sq, method=m)
            print(f"{sq.removeprefix('truth-'):<24} {m:<12} found {med(rs, 'found'):5.1%}  unchanged lit {med(rs, 'quiet_lit'):5.1%} "
                  f"(worst {max(r['quiet_lit'] for r in rs):5.1%})  ranking {med(rs, 'auc'):.2f}  found at 5% false alarms "
                  f"{med(rs, 'found_at5'):5.1%}  moved px {rs[0]['moved_px']}")
    print("\nAGAINST THE YEARLY MODEL on published pairs (ranking, .5 = chance, 1 = same order; median of cases)")
    for name, test in (("1 year apart", lambda r: r["span"] == 1), ("2 to 4 years", lambda r: 2 <= r["span"] <= 4),
                       ("5 or more", lambda r: r["span"] >= 5)):
        rs = [r for r in rows if r["kind"] in ("teacher", "lidar") and test(r)]
        print(f"{name:<14}" + "  ".join(f"{m}: {med([r for r in rs if r['method'] == m], 'teach_auc'):.2f}" for m in METHODS)
              + f"   ({sum(1 for r in rs if r['method'] == METHODS[0] and not np.isnan(r['teach_auc']))} cases)")
    print("\nSINCE THE LATEST PUBLISHED YEAR (our own later year, month by month; share lit)")
    for sq in sorted({r["square"] for r in sel(kind="since")}):
        ref = sel(kind="since", square=sq)[0]["ref"]
        print(f"{sq.removeprefix('truth-')}" + (f"   [our full year: {ref:.0%} lit]" if ref is not None else ""))
        for m in METHODS:
            print(f"  {m:<12}" + " ".join(f"{r['period'][2:7]} {r['lit']:3.0%}" for r in sel(kind="since", square=sq, method=m)))
    print("== context done")


if __name__ == "__main__":
    main()
