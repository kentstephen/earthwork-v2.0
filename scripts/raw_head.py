"""A small network on raw pixels only: no embeddings on either side, and the model never runs.

For a square with raw imagery of two years on disk, the input per pixel is a window of W periods of the earlier
year and the same W periods of the later year: per band the median over the window (periods a sensor lacks are
left out), at the pixel and averaged over the 50 m around it, for both years and their difference. The answer to
learn is the yearly digging model's call for that pair of years (published embeddings, or our own full-year
embedding where the later year is not published). Lidar is used only to score.

One region is held out at a time. Run for W = 1, 3, 4 and 12 periods, with Sentinel-2 alone and with all three
sensors. Everything comes from files already on disk; CPU only.

Run: uv run python scripts/raw_head.py
Writes results/raw_head.csv.
"""
import csv
import json
import os

import numpy as np
import torch
from scipy.ndimage import uniform_filter

from context_looks import auc, train
from embed import deq
from score import CUT, ours_of
from score import score as dig
from translate_looks import EDGE, region_of, square_years

WINDOWS = (1, 3, 4, 12)
SETS = {"S2": ("s2",), "S2+S1+Landsat": ("s2", "s1", "landsat")}
SCALE = {"s2": lambda x: np.clip(x / 5000, 0, 2), "s1": lambda x: np.clip((x + 20) / 10, -2, 3),
         "landsat": lambda x: np.clip(x / 20000, 0, 2.5)}
NODATA = {"s2": 0, "s1": -32768, "landsat": 0}
PER_CASE = 800
rng = np.random.default_rng(0)
torch.manual_seed(0)


def raw(name, tag):
    d = dict(np.load(f"data/sites/{name}/{tag}.npz"))
    d.update(np.load(f"data/sites/{name}/{tag}_landsat_l1.npz"))
    out = {"periods": json.loads(str(d["meta"]))["periods"]}
    for k in NODATA:
        x = d[k].astype(np.float32)
        bad = (x == NODATA[k]).all(-1) | ~d[k + "_ok"][None, None, :]
        x = SCALE[k](x)
        x[bad] = np.nan
        out[k] = x
    return out


def side(r, keep, sensors):
    """[inner px, bands * 2]: median over the window per band, at the pixel and over 5 x 5 pixels. None if a sensor
    has no period in the window."""
    cols = []
    for k in sensors:
        with np.errstate(all="ignore"):
            m = np.nanmedian(r[k][:, :, keep], 2)
        if np.isnan(m).all():
            return None
        m = np.nan_to_num(m, nan=float(np.nanmedian(m)))
        cols += [m, uniform_filter(m, (5, 5, 1), mode="nearest")]
    x = np.concatenate(cols, -1)[EDGE:-EDGE, EDGE:-EDGE]
    return x.reshape(-1, x.shape[-1])


def pairs():
    """Every square with raw imagery of two years: name, before tag, after tag, the yearly model's call, lidar."""
    tags = {}
    for name, tag in square_years():
        tags.setdefault(name, []).append(tag)
    out = []
    for name, ts in sorted(tags.items()):
        ts.sort(key=lambda t: (int(t[:4]), t))
        cut = lambda a: a[EDGE:-EDGE, EDGE:-EDGE]
        truth = np.load(f"data/sites/{name}/truth.npz") if os.path.exists(f"data/sites/{name}/truth.npz") else None
        years = tuple(json.loads(str(truth["meta"]))["years"]) if truth is not None else None
        for tb, ta in zip(ts, ts[1:]):
            yb, ya = int(tb[:4]), int(ta[:4])
            y = None
            if years == (yb, ya) and ta.isdigit():
                teach, y = dig(deq(truth["pub_b"]), deq(truth["pub_a"]))[0], cut(truth["y"]).ravel()
            else:
                d = np.load(f"data/sites/{name}/{ta}.npz")
                if f"pub_{yb}" not in d.files:
                    continue
                if ta.isdigit() and f"pub_{ya}" in d.files:
                    after = deq(d[f"pub_{ya}"])
                elif os.path.exists(f"data/sites/{name}/{ta}_emb.npz"):
                    after = ours_of(name, ta)
                else:
                    continue
                teach = dig(deq(d[f"pub_{yb}"]), after)[0]
            out.append(dict(name=name, tb=tb, ta=ta, teach=(cut(teach) > CUT).ravel(), y=y, region=region_of(name),
                            b=raw(name, tb), a=raw(name, ta)))
    return out


def main():
    ps = pairs()
    print(f"{len(ps)} pairs of years: " + ", ".join(f"{p['name'].removeprefix('truth-')} {p['tb']}>{p['ta']}" for p in ps))
    regions = sorted({p["region"] for p in ps})
    rows = []
    for sname, sensors in SETS.items():
        for w in WINDOWS:
            cases = []
            for p in ps:
                for end in range(w - 1, 12):
                    keep = list(range(end - w + 1, end + 1))
                    b, a = side(p["b"], keep, sensors), side(p["a"], keep, sensors)
                    if b is not None and a is not None:
                        cases.append(dict(p=p, end=p["a"]["periods"][end], x=np.concatenate([b, a, a - b], 1)))
            for reg in regions:
                tx, ty = [], []
                for c in cases:
                    if c["p"]["region"] != reg:
                        pick = rng.choice(len(c["x"]), PER_CASE, replace=False)
                        tx.append(c["x"][pick]); ty.append(c["p"]["teach"][pick])
                tx = np.concatenate(tx).astype(np.float32)
                mu, sd = tx.mean(0), tx.std(0) + 1e-6
                head = train((tx - mu) / sd, np.concatenate(ty))
                for c in (c for c in cases if c["p"]["region"] == reg):
                    p = c["p"]
                    sc = head(((c["x"] - mu) / sd).astype(np.float32))
                    lit = sc > .5
                    h = int(len(lit) ** .5)
                    mid = lit.reshape(h, h)[h // 2 - 8:h // 2 + 8, h // 2 - 8:h // 2 + 8]
                    r = dict(sensors=sname, periods=w, region=reg, square=p["name"], before=p["tb"], after=p["ta"],
                             window_ends=c["end"], lit=lit.mean(), center=mid.mean(), yearly_lit=p["teach"].mean(),
                             teach_auc=auc(sc, p["teach"]))
                    if p["y"] is not None:
                        pos, neg = p["y"] == 1, p["y"] == 0
                        r.update(found=lit[pos].mean() if pos.any() else np.nan, quiet_lit=lit[neg].mean(),
                                 auc=auc(sc[pos | neg], pos[pos | neg]), moved_px=int(pos.sum()),
                                 yearly_found=p["teach"][pos].mean() if pos.any() else np.nan,
                                 yearly_quiet_lit=p["teach"][neg].mean())
                    rows.append(r)
            print(f"  {sname}, {w} periods done", flush=True)
    keys = ["sensors", "periods", "region", "square", "before", "after", "window_ends", "lit", "center", "yearly_lit",
            "teach_auc", "found", "quiet_lit", "auc", "moved_px", "yearly_found", "yearly_quiet_lit"]
    with open("results/raw_head.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, keys)
        wr.writeheader()
        wr.writerows(rows)

    med = lambda rs, k: float(np.nanmedian([r.get(k, np.nan) for r in rs]))
    for sname in SETS:
        print(f"\n===== {sname}")
        print("LIDAR (median over the windows of the year / worst window)")
        for sq in sorted({r["square"] for r in rows if "found" in r}):
            for w in WINDOWS:
                rs = [r for r in rows if r["sensors"] == sname and r["periods"] == w and r["square"] == sq and "found" in r]
                print(f"{sq.removeprefix('truth-'):<22} {w:>2} periods  found {med(rs, 'found'):5.1%}  unchanged lit "
                      f"{med(rs, 'quiet_lit'):5.1%} (worst {max(r['quiet_lit'] for r in rs):5.1%})  ranking {med(rs, 'auc'):.2f}"
                      f"   [yearly model: found {rs[0]['yearly_found']:5.1%}, unchanged lit {rs[0]['yearly_quiet_lit']:5.1%}]")
        print("ALL PAIRS (share lit by window; the yearly model's share in brackets; ranking against the yearly model)")
        for sq, tb, ta in sorted({(r["square"], r["before"], r["after"]) for r in rows}):
            for w in WINDOWS:
                rs = [r for r in rows if r["sensors"] == sname and r["periods"] == w and (r["square"], r["before"], r["after"]) == (sq, tb, ta)]
                if rs:
                    print(f"{sq.removeprefix('truth-'):<22} {tb}>{ta:<6} {w:>2} [{rs[0]['yearly_lit']:4.0%}] rank {med(rs, 'teach_auc'):.2f}  "
                          + " ".join(f"{r['window_ends'][5:7]}:{r['lit']:3.0%}" for r in rs))
        print("SUZHOU center 160 m by window")
        for w in WINDOWS:
            rs = [r for r in rows if r["sensors"] == sname and r["periods"] == w and r["square"] == "suzhou"]
            print(f"  {w:>2} periods  " + " ".join(f"{r['window_ends'][5:7]}:{r['center']:3.0%}" for r in rs))
    print("== raw head done")


if __name__ == "__main__":
    main()
