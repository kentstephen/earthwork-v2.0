"""One clear summer Sentinel-2 picture a year for a square, to check the year-by-year read (area_years.py) by eye.

For each published year the least cloudy scenes between June 15 and September 5 (crops still standing) are read as small windows (red,
green, blue, near infrared) and the one with the least cloud, cirrus and shadow over the square in its own scene mask is kept. A plain rule then gives each pixel the first
year its summer picture is no longer green (NDVI under BARE after a year at or above it), to set beside the first
year the digging model lights. The rule and its threshold are untuned.

Run: uv run --with matplotlib python scripts/year_pictures.py <name> [<name> ...]
Needs data/sites/<name>/area_years.npz. Writes data/sites/<name>/year_pictures.npz (about 1 MB) and
results/year_pictures_<name>.png.
"""
import datetime as dt
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rasterio.transform import Affine

import pick
from inputs import read_scene

BANDS = ["B04", "B03", "B02", "B08"]
BARE = 0.35   # summer NDVI under this counts as not green
TRIES = 8     # scene masks read per year before the clearest is kept


def pictures(name):
    out = f"data/sites/{name}/year_pictures.npz"
    if os.path.exists(out):
        z = np.load(out)
        return z["img"], [str(d) for d in z["dates"]]
    a = np.load(f"data/sites/{name}/area_years.npz")
    years, n = [int(y) for y in a["years"]], a["first"].shape[0]
    h = np.load(f"data/sites/{name}/history.npz")
    if "meta" in h.files:  # a square read by area_history.py carries its own grid
        r0, meta = 0, json.loads(str(h["meta"]))
    else:
        f = sorted(glob.glob(f"data/sites/{name}/*_singles.npz"))[0]
        r0 = int(np.load(f)["r0"])
        meta = json.loads(str(np.load(f.replace("_singles", ""))["meta"]))
    t = meta["transform"]
    transform = Affine(t[0], t[1], t[2] + t[0] * r0, t[3], t[4], t[5] + t[4] * r0)
    img, dates = [], []
    for y in years:
        found = pick.search("sentinel-2-l2a", meta["lon"], meta["lat"], dt.date(y, 6, 15), dt.date(y, 9, 6),
                            sortby=[{"field": "eo:cloud_cover", "direction": "asc"}])
        found = sorted(found, key=lambda s: s["properties"]["eo:cloud_cover"])[:TRIES]
        best = None
        for s in found:
            url = pick.ITEM.format("sentinel-2-l2a", s["id"])
            scl = read_scene(url, ["SCL"], meta["crs"], transform, n, 0)[0][..., 0]
            if (scl == 0).any():
                continue  # the scene does not cover the whole square
            bad = float(np.isin(np.rint(scl), (3, 8, 9, 10)).mean())  # shadow, cloud, cirrus in the scene's own mask
            if best is None or bad < best[0]:
                best = (bad, url)
        if best is not None:
            arr, props = read_scene(best[1], BANDS, meta["crs"], transform, n, 0)
            arr = arr.astype(np.float32)
            if float(props.get("s2:processing_baseline", "0")) >= 4.0:
                arr = np.where(arr == 0, 0, np.clip(arr, 1000, None) - 1000)
            best = (best[0], arr, props["datetime"][:10])
        if best is None:
            raise SystemExit(f"{name} {y}: no summer scene covers the square")
        print(f"   {y}: {best[2]}, cloud or shadow {best[0]:.1%}", flush=True)
        img.append(best[1].astype(np.uint16)); dates.append(best[2])
    np.savez_compressed(out, img=np.stack(img), dates=dates)
    return np.stack(img), dates


def run(name):
    print(f"== {name}")
    a = np.load(f"data/sites/{name}/area_years.npz")
    years, first = [int(y) for y in a["years"]], a["first"].astype(int)
    img, dates = pictures(name)
    f = img.astype(np.float32)
    ndvi = (f[..., 3] - f[..., 0]) / np.maximum(f[..., 3] + f[..., 0], 1)
    green = ndvi >= BARE
    drop = green[:-1] & ~green[1:]                      # green in the picture of one year, not in the next
    bare = np.where(drop.any(0), np.array(years[1:])[drop.argmax(0)], 0)
    lit, both = first > 0, (first > 0) & (bare > 0)
    print(f"   pixels lit in some year {lit.mean():.1%}; of those, the pictures show green ground lost {both.sum() / max(lit.sum(), 1):.1%}")
    print(f"   never lit: pictures show green ground lost on {(bare[~lit] > 0).mean():.1%}")
    d = (first - bare)[both]
    print("   first year lit minus first year not green: " + ", ".join(f"{k:+d}: {(d == k).mean():.0%}" for k in range(-3, 4))
          + f"; further off {(abs(d) > 3).mean():.0%}")
    print("   year   lit first then   of those, not green that year or the year before")
    for y in years[1:]:
        m = both & (first == y)
        if m.sum() >= 20:
            print(f"   {y}   {m.sum():10d} px   {np.isin(bare[m], (y - 1, y)).mean():6.0%}")

    fig, ax = plt.subplots(2, 6, figsize=(24, 8.4))
    ax = ax.ravel()
    for i, y in enumerate(years):
        ax[i].imshow(np.clip(f[i][..., :3] / 2500, 0, 1) ** 0.8)
        ax[i].set_title(f"{y} ({dates[i]})")
    cmap = plt.get_cmap("cividis", len(years) - 1).copy()
    cmap.set_bad("#e8e8e8")
    for k, (m, title) in enumerate(((first, "first year lit by the digging model"), (bare, "first year not green in the picture"))):
        im = ax[9 + k].imshow(np.ma.masked_equal(m, 0), cmap=cmap, vmin=years[1] - .5, vmax=years[-1] + .5, interpolation="nearest")
        ax[9 + k].set_title(title)
        plt.colorbar(im, ax=ax[9 + k], fraction=0.046, ticks=years[1:])
    ax[11].axis("off")
    for x in ax:
        x.set_xticks([]); x.set_yticks([])
    plt.tight_layout()
    plt.savefig(f"results/year_pictures_{name}.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
