"""Lidar ground truth for a square made by area_history.py: where 3DEP flew it twice, the difference of the two
1 m DEMs on the square's own 10 m grid.

Finds every 1 m DEM tile over the square, lists the 3DEP projects that cover it with their flight dates, and
differences the first and second project named (default: the earliest and the latest flown). A square that crosses
a tile edge is filled from each pair of tiles in turn. Labels as in lidar_truth.py: moved over 0.5 m, unchanged
under 0.1 m, the rest unlabeled.

Writes data/sites/<name>/lidar.npz: dz (mean height change, m), moved (share of a pixel's 2 m cells moved over
0.5 m), y (1 moved, 0 unchanged, -1 unlabeled), meta. Tiles are read as windows over the network, nothing is kept
on disk but the result. About 1 GB of memory.

Run: uv run python scripts/area_lidar.py <name> [first_project second_project]
"""
import json
import re
import resource
import sys
import time

import numpy as np
from pyproj import Transformer
from rasterio.transform import Affine
from scipy import ndimage

from lidar_truth import MOVED_M, STILL_M, TNM, _get, dem_change, flown


def tiles_over(bbox):
    """{project: [(url, bbox, meta url), ...]} for the 1 m DEM tiles meeting the box."""
    for _ in range(4):  # the catalog now and then answers with nothing
        items = _get(TNM, {"datasets": "Digital Elevation Model (DEM) 1 meter", "bbox": ",".join(map(str, bbox)),
                           "outputFormat": "JSON", "max": 200}).get("items") or []
        if items:
            break
        time.sleep(5)
    out = {}
    for i in items:
        b = i["boundingBox"]
        project = i["downloadURL"].split("/Projects/")[1].split("/")[0]
        out.setdefault(project, []).append((i["downloadURL"], (b["minX"], b["minY"], b["maxX"], b["maxY"]), i.get("metaUrl")))
    return out


def cell(url):
    """The tile's place in the 10 km grid, as written in its file name (x35y464)."""
    return re.search(r"x\d+y\d+", url.split("/")[-1]).group()


def main():
    name = sys.argv[1]
    t0 = time.time()
    m = json.loads(str(np.load(f"data/sites/{name}/history.npz")["meta"]))
    n, tr = m["size"], Affine(*m["transform"])
    xs, ys = zip(*(Transformer.from_crs(m["crs"], 4326, always_xy=True).transform(*(tr * p)) for p in ((0, 0), (n, 0), (0, n), (n, n))))
    found = tiles_over((min(xs), min(ys), max(xs), max(ys)))
    dates = {}
    for project, tiles in found.items():
        dates[project] = flown(tiles[0][2], tiles[0][1], project)
        print(f"{project}: {len(tiles)} tiles, flown {dates[project][0]} to {dates[project][1]}", flush=True)
    if len(found) < 2:
        raise SystemExit("fewer than two flights here")
    order = sorted(found, key=lambda p: dates[p][0])
    p1, p2 = sys.argv[2:4] if len(sys.argv) > 3 else (order[0], order[-1])
    print(f"differencing {p1} -> {p2}", flush=True)

    # 5 x 5 sample points in every 10 m pixel of the square
    sub = (np.arange(n)[:, None] + (np.arange(5) + 0.5) / 5).ravel()
    PX, PY = np.meshgrid(sub, sub)
    X, Y = tr * (PX, PY)
    v = np.full(X.shape, np.nan, np.float32)
    wet = np.zeros(X.shape, np.float32)
    second = {cell(u): u for u, _, _ in found[p2]}
    used = []
    for u1, _, _ in found[p1]:
        if cell(u1) not in second:
            continue
        t = time.time()
        dz, dtr, crs, water = dem_change(u1, second[cell(u1)])
        DX, DY = Transformer.from_crs(m["crs"], crs, always_xy=True).transform(X, Y)
        cc, rr = (~dtr) * (DX, DY)
        got = ndimage.map_coordinates(dz, [rr - 0.5, cc - 0.5], order=0, mode="constant", cval=np.nan)
        w = ndimage.map_coordinates(water.astype(np.float32), [rr - 0.5, cc - 0.5], order=0, mode="constant", cval=0)
        fill = np.isnan(v)
        v[fill], wet = got[fill], np.maximum(wet, w)
        used.append([u1, second[cell(u1)]])
        print(f"   tile {cell(u1)}: {time.time() - t:.0f} s, square covered {np.isfinite(v).mean():.0%}", flush=True)
        del dz, water, got, w
    v, wet = v.reshape(n, 5, n, 5), wet.reshape(n, 5, n, 5).mean((1, 3))
    with np.errstate(invalid="ignore"):
        mean, moved = np.nanmean(v, (1, 3)), np.nanmean(np.abs(v) > MOVED_M, (1, 3))
    ok = np.isfinite(mean)
    y = np.full(mean.shape, -1, np.int8)
    y[ok & (np.abs(mean) > MOVED_M)] = 1
    y[ok & (np.abs(mean) < STILL_M) & (moved < 0.05)] = 0
    y[(wet > 0.5) & (y != 1)] = 0
    meta = {"name": name, "projects": [p1, p2], "flights": [f"{dates[p][0]}..{dates[p][1]}" for p in (p1, p2)], "tiles": used,
            "all_projects": {p: f"{d[0]}..{d[1]}" for p, d in dates.items()}}
    out = f"data/sites/{name}/lidar.npz"
    np.savez_compressed(out, dz=mean.astype(np.float32), moved=moved.astype(np.float32), y=y, meta=json.dumps(meta))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    print(f"{name}: lidar on {ok.mean():.0%} of the square; moved {(y == 1).mean():.1%}, unchanged {(y == 0).mean():.1%}, "
          f"unlabeled {(y == -1).mean():.1%}; {time.time() - t0:.0f} s, peak {peak:.1f} GB")


if __name__ == "__main__":
    main()
