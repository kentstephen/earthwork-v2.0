"""Digging score against lidar: where 3DEP flew the same ground twice, the difference of the two 1 m DEMs says
where earth moved. Scores published before -> published after and published before -> OUR after against it.

Labels follow the recipe the model was fitted with: a 10 m pixel is moved when its mean |dz| is over 0.5 m,
unchanged when under 0.1 m with under 5% of its 2 m cells moved; water flat in both flights is unchanged.

Run: uv run python scripts/lidar_truth.py find <site>     picks a 2.56 km square with the most moved ground
     uv run python scripts/lidar_truth.py find <site> quiet   the square with the least (saved as <site>-quiet)
     (then inputs.py, landsat_l1.py and embed.py for the name and year it prints)
     uv run python scripts/lidar_truth.py score <site> [tag] [folder]
"""
import datetime
import json
import os
import sys
import time

import numpy as np
import rasterio
import requests
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import Affine, from_origin
from rasterio.windows import from_bounds
from scipy import ndimage
from sklearn.metrics import average_precision_score

TNM = "https://tnmaccess.nationalmap.gov/api/v1/products"
INDEX = "https://index.nationalmap.gov/arcgis/rest/services/3DEPElevationIndex/MapServer/8/query"
MOVED_M, STILL_M = 0.5, 0.1
SIZE = 256
# (kind, a point inside the site, first 3DEP project, second 3DEP project)
SITES = {
    "fishers-in": ("building", (-85.95, 39.98), "IN_Central_Hamilton_2017", "IN_HamiltonCounty_A25"),
    "lakewood-ranch-fl": ("building", (-82.40, 27.42), "FL_Peninsular_FDEM_2018", "FL_ManateeCounty_B25"),
    "four-corners-fl": ("mining", (-82.10, 27.65), "FL_Peninsular_FDEM_2018", "FL_ManateeCounty_B25"),
    "katy-tx": ("building", (-95.80, 29.79), "TX_CoastalRegion_2018", "TX_Houston_B24"),
    "mountain-pass-ca": ("mining", (-115.53, 35.48), "CA_MountainPass_2019", "CA_FEMAR9Southeast_D24"),
}
_norm = lambda t: "".join(ch for ch in t.lower() if ch.isalnum())


def _get(url, params, tries=4):
    for k in range(tries):
        try:
            return requests.get(url, params=params, timeout=90).json()
        except Exception:
            time.sleep(2 + 3 * k)
    return {}


def tile_for(lon, lat, project):
    """The 1 m DEM tile of the project holding the point: (url, bbox, ScienceBase item)."""
    for _ in range(4):  # the catalog now and then answers with nothing
        items = _get(TNM, {"datasets": "Digital Elevation Model (DEM) 1 meter", "bbox": f"{lon},{lat},{lon},{lat}",
                           "outputFormat": "JSON"}).get("items") or []
        if items:
            break
        time.sleep(5)
    key = _norm(project)
    for i in items:
        if key in _norm(i["downloadURL"]) or key in _norm(i["title"]):
            b = i["boundingBox"]
            return i["downloadURL"], (b["minX"], b["minY"], b["maxX"], b["maxY"]), i.get("metaUrl")
    raise SystemExit(f"no 1 m tile of {project} at the point; found {[i['title'] for i in items]}")


def flown(meta_url, bbox, project):
    """(start, end) dates the tile was flown: its ScienceBase item, else the 3DEP project index."""
    d = {x.get("type"): x.get("dateString") for x in _get(meta_url, {"format": "json"}).get("dates", [])} if meta_url else {}
    if d.get("Start") and d.get("End"):
        return datetime.date.fromisoformat(d["Start"][:10]), datetime.date.fromisoformat(d["End"][:10])
    f = _get(INDEX, dict(geometry=",".join(map(str, bbox)), geometryType="esriGeometryEnvelope", inSR=4326,
                         spatialRel="esriSpatialRelIntersects", outFields="project,collect_start,collect_end",
                         returnGeometry="false", f="json")).get("features", [])
    key = _norm(project)
    for x in f:
        a = x["attributes"]
        if _norm(a["project"]).startswith(key) or key.startswith(_norm(a["project"])):
            day = lambda ms: datetime.date.fromtimestamp(ms / 1000)
            return day(a["collect_start"]), day(a["collect_end"])
    raise SystemExit(f"no flight dates for {project}")


def years_of(first, second):
    """The embedding year before the first flight (its own year if it began in the second half) and the year at
    the second (the year before, if it ended in the first half)."""
    b = first[0].year if first[0].month >= 7 else first[0].year - 1
    a = second[1].year if second[1].month >= 7 else second[1].year - 1
    return max(2017, b), min(2025, a)


def dem_change(url_a, url_b):
    """Second DEM minus first at 2 m over where the tiles meet, the median removed (datum offset between flights),
    water handled as in the fitting recipe: (dz, transform, crs, water in both flights)."""
    with rasterio.open("/vsicurl/" + url_a) as sa, rasterio.open("/vsicurl/" + url_b) as sb:
        if sa.crs != sb.crs:
            raise SystemExit(f"the two tiles differ in crs: {sa.crs} and {sb.crs}")
        W, S = (np.ceil(max(u, v) / 2) * 2 for u, v in ((sa.bounds.left, sb.bounds.left), (sa.bounds.bottom, sb.bounds.bottom)))
        E, N = (np.floor(min(u, v) / 2) * 2 for u, v in ((sa.bounds.right, sb.bounds.right), (sa.bounds.top, sb.bounds.top)))
        w, h = int((E - W) / 2), int((N - S) / 2)

        def read(s):
            a = s.read(1, window=from_bounds(W, S, E, N, s.transform), out_shape=(h, w), resampling=Resampling.average).astype(np.float32)
            a[(a == s.nodata) | (a < -1000)] = np.nan
            return a
        a, b, crs = read(sa), read(sb), sa.crs
    dz = b - a
    dz -= np.nanmedian(dz)

    def flat(z):  # hydro-flattened water: a 5 x 5 spread under 1 mm
        ok = np.isfinite(z)
        f = np.where(ok, z.astype(np.float64) - np.nanmedian(z), 0.0)
        m = ndimage.uniform_filter(f, 5)
        full = ndimage.uniform_filter(ok.astype(np.float64), 5) > 0.999
        return ok & full & (np.sqrt(np.maximum(ndimage.uniform_filter(f * f, 5) - m * m, 0)) < 0.001)
    fa, fb = flat(a), flat(b)
    water = fa & fb & np.isfinite(dz)
    with np.errstate(invalid="ignore"):
        dz[water | (fa & ~fb & (dz < 0)) | (fb & ~fa & (dz > 0))] = np.nan
    return dz, from_origin(W, N, 2, 2), crs, water


def find(site, pick="most"):
    import inputs
    import provenance
    kind, (lon, lat), p1, p2 = SITES[site]
    (u1, bb, m1), (u2, _, m2) = tile_for(lon, lat, p1), tile_for(lon, lat, p2)
    d1, d2 = flown(m1, bb, p1), flown(m2, bb, p2)
    yb, ya = years_of(d1, d2)
    print(f"{site}: flights {d1[0]}..{d1[1]} and {d2[0]}..{d2[1]}; embedding years {yb} -> {ya}", flush=True)
    t = time.time()
    dz, tr, crs, water = dem_change(u1, u2)
    print(f"dz {dz.shape} at 2 m in {time.time() - t:.0f} s; data on {np.isfinite(dz).mean():.0%}, moved over 0.5 m on "
          f"{(np.abs(dz) > MOVED_M).mean():.1%}", flush=True)
    # the 2.56 km square with the most moved ground that has data nearly everywhere and sits in one published window
    k = SIZE * 5  # 2 m cells a side
    with np.errstate(invalid="ignore"):
        mv = ndimage.uniform_filter((np.abs(dz) > MOVED_M).astype(np.float32), k, mode="constant")
    full = ndimage.uniform_filter(np.isfinite(dz).astype(np.float32), k, mode="constant")
    h, w = dz.shape
    mv[full < 0.9] = -1
    mv[:k // 2 + 20], mv[-k // 2 - 20:], mv[:, :k // 2 + 20], mv[:, -k // 2 - 20:] = -1, -1, -1, -1
    if pick == "quiet":  # rank the other way round: the least moved ground first
        site += "-quiet"
        mv = np.where(mv < 0, -1, 1 - mv)
    inv = Transformer.from_crs(crs, 4326, always_xy=True)
    root = inputs.open_published()
    for _ in range(50):
        r, c = np.unravel_index(np.argmax(mv), mv.shape)
        if mv[r, c] < 0:
            raise SystemExit("no square with data everywhere inside one published window")
        clon, clat = inv.transform(*(tr * (c, r)))
        z, pcrs, row0, col0, ptr = inputs.grid_of(root, clat, clon, SIZE)
        corners = [ptr * p for p in ((0, 0), (SIZE, SIZE))]
        wins = {(int(x // 20480), int((9_502_720 - y) // 20480)) for x, y in corners}
        if len(wins) == 1:
            break
        mv[max(0, r - 100):r + 100, max(0, c - 100):c + 100] = -1  # crosses a window edge: look elsewhere
    years = [int(v) for v in z["time"][:]]
    pub = {y: np.moveaxis(z["embeddings"][years.index(y), :, row0:row0 + SIZE, col0:col0 + SIZE], 0, -1) for y in (yb, ya)}
    # lidar on the published 10 m grid: 5 x 5 samples a pixel
    sub = (np.arange(SIZE)[:, None] + (np.arange(5) + 0.5) / 5).ravel()
    PX, PY = np.meshgrid(sub, sub)
    X, Y = ptr * (PX, PY)
    DX, DY = Transformer.from_crs(pcrs, crs, always_xy=True).transform(X, Y)
    cc, rr = (~tr) * (DX, DY)
    v = ndimage.map_coordinates(dz, [rr - 0.5, cc - 0.5], order=0, mode="constant", cval=np.nan).reshape(SIZE, 5, SIZE, 5)
    wet = ndimage.map_coordinates(water.astype(np.float32), [rr - 0.5, cc - 0.5], order=0, mode="constant", cval=0)
    wet = wet.reshape(SIZE, 5, SIZE, 5).mean((1, 3))
    with np.errstate(invalid="ignore"):
        mean, moved = np.nanmean(v, (1, 3)), np.nanmean(np.abs(v) > MOVED_M, (1, 3))
    ok = np.isfinite(mean) & (pub[yb] != -128).all(-1) & (pub[ya] != -128).all(-1)
    y = np.full(mean.shape, -1, np.int8)
    y[ok & (np.abs(mean) > MOVED_M)] = 1
    y[ok & (np.abs(mean) < STILL_M) & (moved < 0.05)] = 0
    y[(wet > 0.5) & (y != 1) & (pub[yb] != -128).all(-1)] = 0
    name = "truth-" + site
    os.makedirs(f"data/sites/{name}", exist_ok=True)
    meta = {"site": site, "kind": kind, "lat": clat, "lon": clon, "years": [yb, ya], "row0": int(row0), "col0": int(col0),
            "flights": [f"{d1[0]}..{d1[1]}", f"{d2[0]}..{d2[1]}"], "tiles": [u1, u2]}
    np.savez_compressed(f"data/sites/{name}/truth.npz", meta=json.dumps(meta), y=y, dz=mean.astype(np.float32),
                        pub_b=pub[yb], pub_a=pub[ya])
    print(f"square at {clat:.5f} {clon:.5f}: moved {int((y == 1).sum())} px, unchanged {int((y == 0).sum())} px, "
          f"unlabeled {int((y == -1).sum())} px of {SIZE * SIZE}")
    print(f"next: scripts/inputs.py {name} {clat:.5f} {clon:.5f} {ya} {SIZE}")


def score(site, tag=None, name=None):
    """tag: our embedding to score (default the after year from provenance scenes; <year>p for our own picks).
    name: the folder holding it when it is not truth-<site> (a second recipe for the same square)."""
    from embed import deq
    from score import CUT, ours_of
    from score import score as dig
    t = np.load(f"data/sites/truth-{site}/truth.npz")
    name = name or "truth-" + site
    meta = json.loads(str(t["meta"]))
    yb, ya = meta["years"]
    tag = tag or str(ya)
    im = json.loads(str(np.load(f"data/sites/{name}/{tag}.npz")["meta"]))
    assert (im["row0"], im["col0"]) == (meta["row0"], meta["col0"]), "inputs were made on another square"
    y = t["y"]
    inner = np.zeros(y.shape, bool)
    inner[32:-32, 32:-32] = True
    before = deq(t["pub_b"])
    print(f"{site} ({meta['kind']}): lidar {meta['flights'][0]} and {meta['flights'][1]}, embeddings {yb} -> {ya}; inner "
          f"pixels moved {int((y[inner] == 1).sum())}, unchanged {int((y[inner] == 0).sum())}")
    out = {}
    for label, after in ((f"published {yb} -> published {ya}", deq(t["pub_a"])), (f"published {yb} -> ours {tag}", ours_of(name, tag))):
        s, _ = dig(before, after)
        m = inner & (y >= 0)
        out[label] = s
        ap = average_precision_score(y[m], s[m]) if (y[m] == 1).any() and (y[m] == 0).any() else float("nan")
        print(f"{label:<32} AP {ap:.3f}  moved found {(s[inner & (y == 1)] > CUT).mean():6.1%}  "
              f"unchanged lit {(s[inner & (y == 0)] > CUT).mean():6.2%} ({int((s[inner & (y == 0)] > CUT).sum())} px)  lit that is moved "
              f"{(y[m & (s > CUT)] == 1).mean() if (m & (s > CUT)).any() else float('nan'):6.1%}")
    a, b = out.values()
    print(f"the two score maps: r {np.corrcoef(a[inner], b[inner])[0, 1]:.3f}; same call at the cut on "
          f"{((a > CUT) == (b > CUT))[inner].mean():.1%} of inner pixels")
    np.savez_compressed(f"data/sites/{name}/truth_scores_{tag}.npz", published=a.astype(np.float16), ours=b.astype(np.float16), y=y)


if __name__ == "__main__":
    {"find": find, "score": score}[sys.argv[1]](*sys.argv[2:])
