"""Published fingerprint as the before, raw pixels as the now: the model never runs.

The before side of a pixel is the published embedding of an earlier year (a free windowed read; the first 64
dimensions, the ones the digging model reads). The now side is raw imagery only: a window of W periods, per band
the median over the window, at the pixel and averaged over the 50 m around it (as in raw_head.py), plus the time of
year of the window as a sine and cosine, since no earlier raw imagery is there to cancel the season.

A small network reads the two and says changed or not. The answers to learn:
  pairs of years   the yearly digging model's call for that pair (published embeddings, or our own full-year
                   embedding where the later year is not published)
  same year        the fingerprint and the raw imagery of the same year: nothing changed, by construction

Four inputs are fitted the same way, so they can be read side by side:
  fingerprint + now   the test
  now only            control: how far the raw window gets with no before at all
  fingerprint only    control: how far "this kind of ground gets dug" gets with no new imagery
  raw + raw           raw_head.py's input (earlier-year raw window, later-year raw window, their difference)

One region is held out at a time. Lidar is used only to score. Everything comes from files already on disk; CPU
only. DRY=1 lists the cases and stops before any fitting.

Run: uv run python scripts/fingerprint_now.py
Writes results/fingerprint_now.csv.
"""
import csv
import datetime
import json
import os

import numpy as np
import torch

from context_looks import auc, train
from embed import deq
from raw_head import PER_CASE, SETS, raw, side
from score import CUT, ours_of, unit
from score import score as dig
from translate_looks import EDGE, region_of, square_years

WINDOWS = (1, 3, 4)
INPUTS = ("fingerprint + now", "now only", "fingerprint only", "raw + raw")
rng = np.random.default_rng(0)
torch.manual_seed(0)


def cut(a):
    return a[EDGE:-EDGE, EDGE:-EDGE]


def fingerprint(q):
    f = unit(deq(cut(q))[..., :64])
    return f.reshape(-1, 64).astype(np.float32)


def season(period):
    doy = datetime.date.fromisoformat(period[:10]).timetuple().tm_yday
    return np.array([np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)], np.float32)


def published(name, year):
    """Published embedding of a year for a square, from whichever file on disk holds it; None if none does."""
    tf = f"data/sites/{name}/truth.npz"
    if os.path.exists(tf):
        t = np.load(tf)
        years = json.loads(str(t["meta"]))["years"]
        if year in years:
            return t["pub_b" if year == years[0] else "pub_a"]
    for tag in sorted(t for n, t in square_years() if n == name):
        d = np.load(f"data/sites/{name}/{tag}.npz")
        if f"pub_{year}" in d.files:
            return d[f"pub_{year}"]
    return None


def pairs():
    """Pairs of years (as raw_head.py) and same-year pairs: fingerprint of the before year, raw of both sides."""
    tags = {}
    for name, tag in square_years():
        tags.setdefault(name, []).append(tag)
    out = []
    for name, ts in sorted(tags.items()):
        ts.sort(key=lambda t: (int(t[:4]), t))
        truth = np.load(f"data/sites/{name}/truth.npz") if os.path.exists(f"data/sites/{name}/truth.npz") else None
        years = tuple(json.loads(str(truth["meta"]))["years"]) if truth is not None else None
        rawof = {t: raw(name, t) for t in ts}
        base = dict(name=name, region=region_of(name))
        for t in ts:
            if t.isdigit() and (pub := published(name, int(t))) is not None:
                n = cut(pub[..., 0]).size
                out.append(dict(base, tb=t, ta=t, same=True, fp=fingerprint(pub), teach=np.zeros(n, bool), y=None,
                                b=rawof[t], a=rawof[t]))
        for tb, ta in zip(ts, ts[1:]):
            yb, ya = int(tb[:4]), int(ta[:4])
            pub_b = published(name, yb)
            if pub_b is None or yb == ya:
                continue
            y = None
            if years == (yb, ya) and ta.isdigit():
                after, y = deq(truth["pub_a"]), cut(truth["y"]).ravel()
            elif ta.isdigit() and (pa := published(name, ya)) is not None:
                after = deq(pa)
            elif os.path.exists(f"data/sites/{name}/{ta}_emb.npz"):
                after = ours_of(name, ta)
            else:
                continue
            teach = dig(deq(pub_b), after)[0]
            out.append(dict(base, tb=tb, ta=ta, same=False, fp=fingerprint(pub_b), teach=(cut(teach) > CUT).ravel(),
                            y=y, b=rawof[tb], a=rawof[ta]))
    return out


def build(p, keep, sensors, end):
    """The now side (and the earlier raw side for a pair of years) for one case; None when a sensor has nothing in
    the window. The four inputs are put together only when used, so the cases stay small in memory."""
    a = side(p["a"], keep, sensors)
    if a is None:
        return None
    b = None if p["same"] else side(p["b"], keep, sensors)
    return dict(p=p, end=end, a=a, b=b, has={"raw + raw"} if b is not None else set())


def x_of(c, inp, rows=slice(None)):
    a = c["a"][rows]
    s = np.tile(season(c["end"]), (len(a), 1))
    if inp == "fingerprint + now":
        return np.concatenate([c["p"]["fp"][rows], a, s], 1)
    if inp == "now only":
        return np.concatenate([a, s], 1)
    if inp == "fingerprint only":
        return c["p"]["fp"][rows]
    return np.concatenate([c["b"][rows], a, a - c["b"][rows]], 1)


def main():
    ps = pairs()
    label = lambda p: f"{p['name'].removeprefix('truth-')} {p['tb']}" + ("" if p["same"] else f">{p['ta']}")
    print(f"{sum(not p['same'] for p in ps)} pairs of years: " + ", ".join(label(p) for p in ps if not p["same"]))
    print(f"{sum(p['same'] for p in ps)} same-year pairs: " + ", ".join(label(p) for p in ps if p["same"]))
    regions = sorted({p["region"] for p in ps})
    print(f"{len(regions)} regions: " + ", ".join(regions))
    if os.environ.get("DRY"):
        c = build(ps[0], [0], SETS["S2"], ps[0]["a"]["periods"][0])
        print({k: x_of(c, k).shape for k in INPUTS[:3]})
        return
    rows = []
    for sname, sensors in SETS.items():
        for w in WINDOWS:
            cases = []
            for p in ps:
                for end in range(w - 1, 12):
                    c = build(p, list(range(end - w + 1, end + 1)), sensors, p["a"]["periods"][end])
                    if c is not None:
                        cases.append(c)
            for reg in regions:
                for inp in INPUTS:
                    tx, ty = [], []
                    for c in cases:
                        if c["p"]["region"] != reg and (inp != "raw + raw" or c["has"]):
                            pick = np.sort(rng.choice(len(c["a"]), PER_CASE, replace=False))
                            tx.append(x_of(c, inp, pick)); ty.append(c["p"]["teach"][pick])
                    tx = np.concatenate(tx).astype(np.float32)
                    mu, sd = tx.mean(0), tx.std(0) + 1e-6
                    head = train((tx - mu) / sd, np.concatenate(ty))
                    for c in (c for c in cases if c["p"]["region"] == reg and (inp != "raw + raw" or c["has"])):
                        p = c["p"]
                        sc = head(((x_of(c, inp) - mu) / sd).astype(np.float32))
                        lit = sc > .5
                        h = int(len(lit) ** .5)
                        mid = lit.reshape(h, h)[h // 2 - 8:h // 2 + 8, h // 2 - 8:h // 2 + 8]
                        r = dict(input=inp, sensors=sname, periods=w, region=reg, square=p["name"], before=p["tb"],
                                 after=p["ta"], same_year=p["same"], window_ends=c["end"], lit=lit.mean(),
                                 center=mid.mean(), yearly_lit=p["teach"].mean(), teach_auc=auc(sc, p["teach"]))
                        if p["y"] is not None:
                            pos, neg = p["y"] == 1, p["y"] == 0
                            r.update(found=lit[pos].mean() if pos.any() else np.nan, quiet_lit=lit[neg].mean(),
                                     auc=auc(sc[pos | neg], pos[pos | neg]), moved_px=int(pos.sum()),
                                     yearly_found=p["teach"][pos].mean() if pos.any() else np.nan,
                                     yearly_quiet_lit=p["teach"][neg].mean())
                        rows.append(r)
            print(f"  {sname}, {w} periods done", flush=True)
    keys = ["input", "sensors", "periods", "region", "square", "before", "after", "same_year", "window_ends", "lit",
            "center", "yearly_lit", "teach_auc", "found", "quiet_lit", "auc", "moved_px", "yearly_found",
            "yearly_quiet_lit"]
    with open("results/fingerprint_now.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, keys)
        wr.writeheader()
        wr.writerows(rows)

    med = lambda rs, k: float(np.nanmedian([r.get(k, np.nan) for r in rs]))
    sel = lambda **kw: [r for r in rows if all(r[k] == v for k, v in kw.items())]
    for sname in SETS:
        for w in WINDOWS:
            print(f"\n===== {sname}, {w} periods")
            print("LIDAR (median over the windows of the year / worst window)")
            for sq in sorted({r["square"] for r in rows if "found" in r}):
                for inp in INPUTS:
                    rs = [r for r in sel(sensors=sname, periods=w, square=sq, input=inp) if "found" in r]
                    if rs:
                        print(f"{sq.removeprefix('truth-'):<22} {inp:<18} found {med(rs, 'found'):5.1%}  unchanged lit "
                              f"{med(rs, 'quiet_lit'):5.1%} (worst {max(r['quiet_lit'] for r in rs):5.1%})  ranking "
                              f"{med(rs, 'auc'):.2f}   [yearly model: found {rs[0]['yearly_found']:5.1%}, unchanged lit "
                              f"{rs[0]['yearly_quiet_lit']:5.1%}]")
            print("SHARE LIT by window (the yearly model's share in brackets; same-year pairs should be 0)")
            for sq, tb, ta in sorted({(r["square"], r["before"], r["after"]) for r in rows}):
                for inp in INPUTS:
                    rs = sel(sensors=sname, periods=w, square=sq, before=tb, after=ta, input=inp)
                    if rs:
                        years = tb if tb == ta else f"{tb}>{ta}"
                        print(f"{sq.removeprefix('truth-'):<22} {years:<11} {inp:<18} [{rs[0]['yearly_lit']:4.0%}] "
                              + " ".join(f"{r['window_ends'][5:7]}:{r['lit']:3.0%}" for r in rs))
            print("SUZHOU center 160 m by window, 2025 > 2026p")
            for inp in INPUTS:
                rs = sel(sensors=sname, periods=w, square="suzhou", after="2026p", input=inp)
                print(f"  {inp:<18} " + " ".join(f"{r['window_ends'][5:7]}:{r['center']:3.0%}" for r in rs))
    print("== fingerprint now done")


if __name__ == "__main__":
    main()
