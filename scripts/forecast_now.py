"""Published fingerprint as a forecast: what should this ground look like now, and does it?

The published embedding of an earlier year says what the ground is. From it, a Sentinel-2 picture of the ground for
a given period is forecast, and the real picture is held against it. Three ways to measure the miss:
  bare soil        the bare soil index of the real picture minus that of the forecast
  greenness lost   the vegetation index (NDVI) of the forecast minus that of the real picture
  any miss         the mean absolute miss over the twelve bands
No digging labels are used anywhere; lidar and the yearly digging model only score the result.

Two forecasts, read side by side:
  learned   a small network: fingerprint + time of year -> the twelve Sentinel-2 bands. Taught on same-year cases
            (a year's fingerprint with that year's imagery), one region held out at a time, absolute-error loss so
            cloudy targets pull little.
  peers     no training. Pixels of the same square whose fingerprints were most alike are peers (those within
            200 m left out); the forecast for a pixel is the median of its peers in the same new picture. Weather,
            season and haze are shared with the peers and cancel.

A window of W periods takes the median of the per-period misses. The cut is the miss that 1% of pixels exceed in
the same-year cases of the other regions. Everything comes from files already on disk; CPU only.

Run: uv run python scripts/forecast_now.py
Writes results/forecast_now.csv.
"""
import csv

import numpy as np
import torch

from context_looks import auc
from fingerprint_now import cut, pairs, season

WINDOWS = (1, 3, 4)
METHODS = ("learned", "peers")
SIGNALS = ("bare soil", "greenness lost", "any miss")
K, RADIUS = 30, 20          # peers per pixel; peers closer than this many pixels are left out
PER_PERIOD = 400            # pixels drawn from each period of each teaching case
BLUE, RED, NIR, SWIR = 0, 2, 3, 8
rng = np.random.default_rng(0)
torch.manual_seed(0)


def bsi(x):
    """Bare soil index from [..., 12] Sentinel-2 bands: high on bare ground, low on vegetation and water."""
    up, down = x[..., SWIR] + x[..., RED], x[..., NIR] + x[..., BLUE]
    return (up - down) / np.maximum(up + down, 1e-6)


def ndvi(x):
    return (x[..., NIR] - x[..., RED]) / np.maximum(x[..., NIR] + x[..., RED], 1e-6)


def misses(obs, fc):
    """[px, 3] the three measures of the miss, in the order of SIGNALS."""
    return np.stack([bsi(obs) - bsi(fc), ndvi(fc) - ndvi(obs), np.abs(obs - fc).mean(-1)], -1)


def pictures(r):
    """[inner px, 12 periods, 12 bands] Sentinel-2 as raw_head.py scales it; missing is NaN."""
    x = cut(r["s2"])
    return x.reshape(-1, x.shape[2], x.shape[3])


def fit(x, y):
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 256), torch.nn.ReLU(), torch.nn.Linear(256, 128),
                              torch.nn.ReLU(), torch.nn.Linear(128, y.shape[1]))
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-5)
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    for _ in range(12):
        for idx in torch.randperm(len(x)).split(4096):
            opt.zero_grad()
            torch.nn.functional.l1_loss(net(x[idx]), y[idx]).backward()
            opt.step()
    return lambda v: net(torch.from_numpy(v)).detach().numpy()


def peers_of(fp):
    h = int(len(fp) ** .5)
    b = torch.from_numpy(fp)
    r, c = torch.arange(h * h) // h, torch.arange(h * h) % h
    out = []
    for i in range(0, h * h, 2048):
        sim = b[i:i + 2048] @ b.T
        near = ((r[i:i + 2048, None] - r[None]).abs() <= RADIUS) & ((c[i:i + 2048, None] - c[None]).abs() <= RADIUS)
        sim[near] = -2
        out.append(sim.topk(K).indices)
    return torch.cat(out).numpy()


def main():
    ps = pairs()
    for p in ps:
        p["pix"] = pictures(p["a"])
        p["miss"] = {}
    regions = sorted({p["region"] for p in ps})
    quality = []

    # learned forecast: one network per held-out region, taught on the same-year cases of the others
    for reg in regions:
        tx, ty = [], []
        for p in (p for p in ps if p["same"] and p["region"] != reg):
            for t, period in enumerate(p["a"]["periods"]):
                ok = np.flatnonzero(~np.isnan(p["pix"][:, t]).any(1))
                if len(ok) < PER_PERIOD:
                    continue
                pick = rng.choice(ok, PER_PERIOD, replace=False)
                tx.append(np.concatenate([p["fp"][pick], np.tile(season(period), (PER_PERIOD, 1))], 1))
                ty.append(p["pix"][pick, t])
        tx, ty = np.concatenate(tx).astype(np.float32), np.concatenate(ty).astype(np.float32)
        net = fit(tx, ty)
        by_month = lambda period: np.median(ty[np.abs(tx[:, 64:] - season(period)).sum(1) < .6], 0)
        for p in (p for p in ps if p["region"] == reg):
            miss = np.full(p["pix"].shape[:2] + (3,), np.nan, np.float32)
            for t, period in enumerate(p["a"]["periods"]):
                obs = p["pix"][:, t]
                if np.isnan(obs).all():
                    continue
                fc = net(np.concatenate([p["fp"], np.tile(season(period), (len(obs), 1))], 1).astype(np.float32))
                miss[:, t] = misses(obs, fc)
                if p["same"]:
                    quality.append((np.nanmedian(np.abs(obs - fc)), np.nanmedian(np.abs(obs - by_month(period)))))
            p["miss"]["learned"] = miss
        print(f"  learned forecast, {reg} held out, done", flush=True)
    q = np.array(quality)
    print(f"forecast error on unseen regions, same year (median, reflectance): learned {q[:, 0].mean() * .5:.3f}, "
          f"the month's usual picture with no fingerprint {q[:, 1].mean() * .5:.3f}")

    # peer forecast: no training
    for p in ps:
        nb = peers_of(p["fp"])
        miss = np.full(p["pix"].shape[:2] + (3,), np.nan, np.float32)
        for t in range(p["pix"].shape[1]):
            obs = p["pix"][:, t]
            if np.isnan(obs).all():
                continue
            with np.errstate(all="ignore"):
                miss[:, t] = misses(obs, np.nanmedian(obs[nb], 1))
        p["miss"]["peers"] = miss
    print("  peer forecast done", flush=True)

    rows = []
    for m, (g, sig) in ((m, gs) for m in METHODS for gs in enumerate(SIGNALS)):
        for w in WINDOWS:
            cases = []
            for p in ps:
                for end in range(w - 1, 12):
                    with np.errstate(all="ignore"):
                        s = np.nanmedian(p["miss"][m][:, end - w + 1:end + 1, g], 1)
                    if not np.isnan(s).all():
                        cases.append(dict(p=p, end=p["a"]["periods"][end], s=np.nan_to_num(s, nan=0.0)))
            for reg in regions:
                calm = np.concatenate([c["s"] for c in cases if c["p"]["same"] and c["p"]["region"] != reg])
                level = np.quantile(calm, .99)
                for c in (c for c in cases if c["p"]["region"] == reg):
                    p, sc = c["p"], c["s"]
                    lit = sc > level
                    h = int(len(lit) ** .5)
                    mid = lit.reshape(h, h)[h // 2 - 8:h // 2 + 8, h // 2 - 8:h // 2 + 8]
                    r = dict(forecast=m, signal=sig, periods=w, region=reg, square=p["name"], before=p["tb"], after=p["ta"],
                             same_year=p["same"], window_ends=c["end"], lit=lit.mean(), center=mid.mean(),
                             yearly_lit=p["teach"].mean(), teach_auc=auc(sc, p["teach"]))
                    if p["y"] is not None:
                        pos, neg = p["y"] == 1, p["y"] == 0
                        r.update(found=lit[pos].mean() if pos.any() else np.nan, quiet_lit=lit[neg].mean(),
                                 auc=auc(sc[pos | neg], pos[pos | neg]), moved_px=int(pos.sum()),
                                 yearly_found=p["teach"][pos].mean() if pos.any() else np.nan,
                                 yearly_quiet_lit=p["teach"][neg].mean())
                    rows.append(r)
    keys = ["forecast", "signal", "periods", "region", "square", "before", "after", "same_year", "window_ends", "lit", "center",
            "yearly_lit", "teach_auc", "found", "quiet_lit", "auc", "moved_px", "yearly_found", "yearly_quiet_lit"]
    with open("results/forecast_now.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, keys)
        wr.writeheader()
        wr.writerows(rows)

    med = lambda rs, k: float(np.nanmedian([r.get(k, np.nan) for r in rs]))
    sel = lambda **kw: [r for r in rows if all(r[k] == v for k, v in kw.items())]
    for sig in SIGNALS:
        for w in WINDOWS:
            print(f"\n===== {sig}, Sentinel-2, {w} periods")
            print("LIDAR (median over the windows of the year / worst window)")
            for sq in sorted({r["square"] for r in rows if "found" in r}):
                for m in METHODS:
                    rs = [r for r in sel(signal=sig, periods=w, square=sq, forecast=m) if "found" in r]
                    print(f"{sq.removeprefix('truth-'):<22} {m:<8} found {med(rs, 'found'):5.1%}  unchanged lit "
                          f"{med(rs, 'quiet_lit'):5.1%} (worst {max(r['quiet_lit'] for r in rs):5.1%})  ranking "
                          f"{med(rs, 'auc'):.2f}   [yearly model: found {rs[0]['yearly_found']:5.1%}, unchanged lit "
                          f"{rs[0]['yearly_quiet_lit']:5.1%}]")
            print("SHARE LIT by window (the yearly model's share in brackets; same-year pairs should be near 1%)")
            for sq, tb, ta in sorted({(r["square"], r["before"], r["after"]) for r in rows}):
                for m in METHODS:
                    rs = sel(signal=sig, periods=w, square=sq, before=tb, after=ta, forecast=m)
                    years = tb if tb == ta else f"{tb}>{ta}"
                    print(f"{sq.removeprefix('truth-'):<22} {years:<11} {m:<8} [{rs[0]['yearly_lit']:4.0%}] rank "
                          f"{med(rs, 'teach_auc'):.2f}  " + " ".join(f"{r['window_ends'][5:7]}:{r['lit']:3.0%}" for r in rs))
            print("SUZHOU center 160 m by window, 2025 > 2026p")
            for m in METHODS:
                rs = sel(signal=sig, periods=w, square="suzhou", after="2026p", forecast=m)
                print(f"  {m:<8} " + " ".join(f"{r['window_ends'][5:7]}:{r['center']:3.0%}" for r in rs))
    print("== forecast now done")


if __name__ == "__main__":
    main()
