"""Every usable Sentinel-2 pass over a square, year by year, to date digging to the month by the pictures.

For each year the catalog is searched for every pass over the square's center. The scene's own mask (SCL) is read
first as one small window; a pass is kept when the scene covers the whole crop and cloud, cirrus and shadow are
under MAX_BAD of it. Kept passes are read as windows of red, green, blue, near infrared (10 m) and shortwave
infrared (20 m, resampled). One pass per day. Nothing is downloaded whole.

Run: uv run python scripts/all_passes.py <name> [row0 col0 size]     (a crop of the square in history.npz)
MORE_YEARS="2026" adds years past the published ones.
Needs data/sites/<name>/history.npz from area_history.py. Writes data/sites/<name>/passes_<year>.npz
(about 1 MB a pass at 320 px before compression); years already on disk are skipped.
"""
import datetime as dt
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from rasterio.transform import Affine

import pick
from inputs import read_scene

BANDS = ["B04", "B03", "B02", "B08", "B11"]
MAX_BAD = 0.2  # most cloud, cirrus and shadow over the crop for a pass to be kept
THREADS = 6


def one(item, crs, transform, n):
    """(date, id, bad share, snow share, [n, n, 5] uint16, [n, n] uint8 scene mask) for a kept pass, else None."""
    url = pick.ITEM.format("sentinel-2-l2a", item["id"])
    for k in range(3):
        try:
            scl = np.rint(read_scene(url, ["SCL"], crs, transform, n, 0)[0][..., 0])
            if (scl == 0).any():
                return None
            bad = float(np.isin(scl, (3, 8, 9, 10)).mean())
            if bad > MAX_BAD:
                return None
            arr, props = read_scene(url, BANDS, crs, transform, n, 0)
            arr = arr.astype(np.float32)
            if float(props.get("s2:processing_baseline", "0")) >= 4.0:
                arr = np.where(arr == 0, 0, np.clip(arr, 1000, None) - 1000)
            return props["datetime"][:10], item["id"], bad, float((scl == 11).mean()), arr.astype(np.uint16), scl.astype(np.uint8)
        except Exception as err:  # a dropped read: wait and try the pass again
            last = err
            time.sleep(3 + 5 * k)
    print(f"   gave up on {item['id']}: {last}", flush=True)
    return None


def main():
    name = sys.argv[1]
    h = np.load(f"data/sites/{name}/history.npz")
    meta, years = json.loads(str(h["meta"])), [int(y) for y in h["years"]]
    years += [int(y) for y in os.environ.get("MORE_YEARS", "").split()]  # years past the published ones, e.g. 2026
    r0, c0, n = (int(v) for v in sys.argv[2:5]) if len(sys.argv) > 4 else (0, 0, meta["size"])
    t = meta["transform"]
    transform = Affine(t[0], t[1], t[2] + t[0] * c0, t[3], t[4], t[5] + t[4] * r0)
    t0, total = time.time(), 0
    for y in years:
        out = f"data/sites/{name}/passes_{y}.npz"
        if os.path.exists(out):
            total += len(np.load(out)["dates"])
            continue
        items = {}
        for m in range(1, 13, 2):  # two months at a time keeps each search under the catalog's page size
            stop = dt.date(y + (m + 2 > 12), (m + 2 - 1) % 12 + 1, 1)
            for f in pick.search("sentinel-2-l2a", meta["lon"], meta["lat"], dt.date(y, m, 1), stop):
                items[f["id"]] = f
        with ThreadPoolExecutor(THREADS) as ex:
            got = [g for g in ex.map(lambda f: one(f, meta["crs"], transform, n), items.values()) if g]
        days = {}
        for g in sorted(got, key=lambda g: (g[0], g[2])):  # one pass a day, the clearer one
            days.setdefault(g[0], g)
        got = [days[d] for d in sorted(days)]
        np.savez_compressed(out, img=np.stack([g[4] for g in got]), dates=[g[0] for g in got], ids=[g[1] for g in got],
                            bad=[g[2] for g in got], snow=[g[3] for g in got], scl=np.stack([g[5] for g in got]), crop=[r0, c0, n], bands=BANDS)
        total += len(got)
        print(f"   {y}: {len(items)} passes in the catalog, {len(got)} kept, {os.path.getsize(out) / 1e6:.0f} MB, "
              f"{time.time() - t0:.0f} s so far", flush=True)
    size = sum(os.path.getsize(f"data/sites/{name}/passes_{y}.npz") for y in years) / 1e6
    print(f"== all passes done; {total} passes kept, {size:.0f} MB on disk, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
