"""NASA's OPERA disturbance maps (DIST-HLS, 30 m, from Sentinel-2 and Landsat) over our squares.

alerts: the newest DIST-ALERT-HLS file over a square. Share of the center 1.28 km with a confirmed alert, and the
        month each marked pixel was first disturbed (date layers count days from 2020-12-31). The alert file looks
        back about a year.
lidar:  the yearly DIST-ANN-HLS maps that fall inside the lidar interval, put on our 10 m grid (nearest pixel) and
        compared with the lidar labels. The maps start in 2023, so digging before that cannot be marked.

Needs EARTHDATA_TOKEN in the environment. Reads small windows only; nothing is saved.

Run: uv run --env-file .env --with earthaccess python scripts/opera_alerts.py alerts <name> [<name> ...]
     uv run --env-file .env --with earthaccess python scripts/opera_alerts.py lidar
"""
import datetime as dt
import glob
import json
import sys

import earthaccess
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform
from rasterio.windows import from_bounds

CONFIRMED = (3, 6, 7, 8)  # confirmed or finished, either strength
KINDS = ("VEG", "GEN")  # plant loss; any surface change
LIDAR = {"truth-fishers-in": (2023, [2023]), "truth-fishers-in-quiet": (2023, [2023]),
         "truth-four-corners-fl": (2024, [2023, 2024]), "truth-four-corners-fl-quiet": (2024, [2023, 2024])}


def site_meta(name):
    f = sorted(glob.glob(f"data/sites/{name}/20??.npz"))[-1]
    return json.loads(str(np.load(f, allow_pickle=True)["meta"]))


def alerts(name, half=640):
    m = site_meta(name)
    lat, lon = m["lat"], m["lon"]
    g = earthaccess.search_data(short_name="OPERA_L3_DIST-ALERT-HLS_V1", point=(lon, lat),
                                temporal=("2026-09-01", dt.date.today().isoformat()))
    last = max(g, key=lambda x: x["umm"]["TemporalExtent"]["RangeDateTime"]["BeginningDateTime"])
    links = {l.split("_")[-1][:-4]: l for l in last.data_links() if l.endswith(".tif")}
    print(f"== {name}: {last['umm']['GranuleUR']}")
    for k in KINDS:
        got = {}
        for layer in ("STATUS", "DATE"):
            with rasterio.open(earthaccess.open([links[f"{k}-DIST-{layer}"]])[0]) as r:
                xs, ys = transform("EPSG:4326", r.crs, [lon], [lat])
                w = from_bounds(xs[0] - half, ys[0] - half, xs[0] + half, ys[0] + half, r.transform)
                got[layer] = r.read(1, window=w.round_offsets().round_lengths())
        s, d = got["STATUS"], got["DATE"]
        conf = np.isin(s, CONFIRMED)
        q = s.shape[0] // 4
        print(f"  {k} confirmed {conf.mean():6.1%}   center half {conf[q:-q, q:-q].mean():6.1%}")
        months = {}
        for v in d[conf & (d > 0)]:
            mth = (dt.date(2020, 12, 31) + dt.timedelta(days=int(v))).strftime("%Y-%m")
            months[mth] = months.get(mth, 0) + 1
        print("    first marked:", "  ".join(f"{a} {b}" for a, b in sorted(months.items())))


def lidar():
    for name, (tag, years) in LIDAR.items():
        t = np.load(f"data/sites/{name}/truth.npz", allow_pickle=True)
        y, meta = t["y"], json.loads(str(t["meta"]))
        im = json.loads(str(np.load(f"data/sites/{name}/{tag}.npz", allow_pickle=True)["meta"]))
        tr = Affine(*im["transform"])
        g = earthaccess.search_data(short_name="OPERA_L3_DIST-ANN-HLS_V1", point=(meta["lon"], meta["lat"]),
                                    temporal=("2023-01-01", "2025-12-31"))
        marked = {k: np.zeros(y.shape, bool) for k in KINDS}
        for x in g:
            if int(x["umm"]["GranuleUR"].split("_")[4]) not in years:
                continue
            for l in x.data_links():
                for k in KINDS:
                    if l.endswith(f"{k}-DIST-STATUS.tif"):
                        with rasterio.open(earthaccess.open([l])[0]) as src, WarpedVRT(
                                src, crs=im["crs"], transform=tr, width=y.shape[1], height=y.shape[0],
                                resampling=Resampling.nearest) as v:
                            marked[k] |= np.isin(v.read(1), CONFIRMED)
        marked["either"] = marked["VEG"] | marked["GEN"]
        inner = np.zeros(y.shape, bool)
        inner[32:-32, 32:-32] = True
        mv, un = inner & (y == 1), inner & (y == 0)
        share = lambda a, b: f"{a / b:6.1%}" if b else "     -"
        print(f"== {name}: lidar {meta['flights'][0][:10]} to {meta['flights'][1][:10]}, maps of {years}; "
              f"inner pixels moved {mv.sum()}, unchanged {un.sum()}")
        for k, m in marked.items():
            hit = (m & mv).sum()
            print(f"  {k:6s} moved marked {share(hit, mv.sum())}   unchanged marked {share((m & un).sum(), un.sum())}   "
                  f"marked that is moved {share(hit, hit + (m & un).sum())}")


if __name__ == "__main__":
    earthaccess.login(strategy="environment")
    if sys.argv[1] == "lidar":
        lidar()
    else:
        for n in sys.argv[2:]:
            alerts(n)
