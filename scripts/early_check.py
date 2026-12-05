"""Is what the early pair (ours 2015/16 -> ours 2016/17) lit digging? Greenness in the pictures before and after.
Run: uv run --with matplotlib python scripts/early_check.py   (CPU, about 3 GB)
Writes results/early_check_ashburn-box.png and data/sites/ashburn-box/early_check.npz."""
import datetime as dt, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage
from dig_months import MASKED
N = "data/sites/ashburn-box/"
first0 = np.load(N + "area_years.npz")["first"]
early_lit = np.load(N + "now_2017p.npz")["lit"]
late_lit = np.load(N + "now_2026p.npz")["lit"]
pub = first0 > 0
rel, days, pics = [], [], {}
ref_mask = None
for y in (2015, 2016, 2017):
    d = np.load(N + f"passes_{y}.npz")
    img = d["img"].astype(np.float32)
    ndvi = (img[..., 3] - img[..., 0]) / (img[..., 3] + img[..., 0] + 1e-6)
    ndvi[np.isin(d["scl"], MASKED)] = np.nan
    keep = d["snow"] < 0.05
    if ref_mask is None:
        ref_mask = ~pub & ~early_lit & (np.nanmedian(ndvi[keep], 0) > 0.6)
    ref = np.nanmedian(ndvi[:, ref_mask], 1)
    keep &= np.isfinite(ref)
    rel.append(np.clip(ndvi[keep] / np.maximum(ref[keep, None, None], 0.2), 0, 1.5))
    dd = [dt.date.fromisoformat(str(s)) for s, k in zip(d["dates"], keep) if k]
    days += dd
    s = [i for i, q in enumerate(d["dates"]) if 6 <= int(str(q)[5:7]) <= 10 and keep[i]]
    i = min(s, key=lambda i: np.median(img[i, ..., 2]))
    pics[y] = (np.clip(img[i, ..., :3] / 1e4 / 0.25, 0, 1) ** 0.8, str(d["dates"][i]))
rel = np.concatenate(rel); days = np.array(days)
A = (days >= dt.date(2015, 8, 1)) & (days < dt.date(2016, 8, 1))
B = (days >= dt.date(2016, 8, 1)) & (days < dt.date(2017, 8, 1))
print("clear passes: before year", A.sum(), "after year", B.sum())
with np.errstate(all="ignore"):
    a, b = np.nanmean(rel[A], 0), np.nanmean(rel[B], 0)
fall = a - b
cleared = ndimage.binary_opening((a >= 0.75) & (fall >= 0.3), np.ones((3, 3)))
flat = np.abs(fall) < 0.1
print(f"cleared by the pictures between the two years: {cleared.sum()} px ({cleared.mean():.1%})")
print(f"  lit by the early pair: {early_lit[cleared].mean():.1%};  on the published map (any year): {pub[cleared].mean():.1%}; either: {(pub|early_lit)[cleared].mean():.1%}")
print(f"ground with no change in greenness lit by the early pair: {early_lit[flat].mean():.2%} ({(early_lit&flat).sum()} px)")
e = early_lit
print(f"early-lit {e.sum()} px: fall>=.25 {np.mean(fall[e]>=.25):.0%}, fall .1 to .25 {np.mean((fall[e]>=.1)&(fall[e]<.25)):.0%}, flat {np.mean(flat[e]):.0%}, greener by >.1 {np.mean(fall[e]<=-.1):.0%}")
print(f"  of early-lit: already not green in the before year (a<.5): {np.mean(a[e]<.5):.0%}; of those, still not green after: {np.mean(b[e][a[e]<.5]<.5):.0%}")
dirt17 = ndimage.binary_opening((b < 0.4) & ~np.isnan(b), np.ones((3, 3)))
print(f"low green in the after year (dirt or built): {dirt17.mean():.1%} of box; lit by early pair {early_lit[dirt17].mean():.1%}")
lab, k = ndimage.label(e)
sz = ndimage.sum(e, lab, range(1, k + 1))
print(f"early-lit blobs: {k}; px in blobs of 50+ px: {sz[sz>=50].sum()/e.sum():.0%}; in blobs under 10 px: {sz[sz<10].sum()/e.sum():.0%}")
np.savez_compressed(N + "early_check.npz", a=a, b=b, cleared=cleared)
fig, ax = plt.subplots(1, 3, figsize=(24, 8.4))
ax[0].imshow(pics[2015][0]); ax[0].set_title("Sentinel-2, " + pics[2015][1])
ax[1].imshow(pics[2017][0]); ax[1].set_title("Sentinel-2, " + pics[2017][1])
ax[2].imshow(np.repeat((0.15 + 0.5 * pics[2017][0].mean(-1))[..., None], 3, -1))
for m, c in ((e & (fall >= .25), (0.13, 0.57, 0.55)), (e & (fall < .25) & (fall > -.1), (0.99, 0.91, 0.14)), (e & (fall <= -.1), (0.6, 0.75, 1.0))):
    L = np.zeros(m.shape + (4,), np.float32); L[m] = (*c, 0.9); ax[2].imshow(L, interpolation="nearest")
ax[2].set_title("lit by the early pair. teal: greenness fell. YELLOW: little change in greenness. light blue: got greener")
for x in ax: x.set_xticks([]); x.set_yticks([])
fig.tight_layout(); fig.savefig("results/early_check_ashburn-box.png", dpi=90)
