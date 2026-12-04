"""Model inputs for a small square, built the way the published OlmoEarth v1.3 embeddings were: twelve 30-day
first-valid-pixel mosaics per sensor, from the scenes the provenance tables name, read as windows (nothing is
downloaded whole). Also reads the published embeddings for the same pixels.

Sentinel-2 L2A (harmonized DN) and Sentinel-1 RTC (decibels) come from Planetary Computer. Landsat is left out here.

Run: uv run python scripts/inputs.py <name> <lat> <lon> <year> [size_px] [end YYYY-MM-DD] [period_days]
With an end date the scenes are picked by pick.py (twelve 30-day periods ending there) instead of read from the
provenance tables, and the file is tagged <year>p. With period_days other than 30 the twelve periods are that long
and the tag is <year>d<period_days>. Writes data/sites/<name>/<tag>.npz (a few MB).
"""
import datetime as dt
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import planetary_computer
import rasterio
import requests
import zarr
from obstore.store import S3Store
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT

import pick
import provenance

S2_BANDS = ["B02", "B03", "B04", "B08", "B05", "B06", "B07", "B8A", "B11", "B12", "B01", "B09"]  # the model's order
S1_BANDS = ["vv", "vh"]
ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff",
           GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="1")


def open_published():
    zarr.config.set({"async.concurrency": 64, "array.sharding_coalesce_max_gap_bytes": 0})
    s3 = S3Store.from_url("s3://olmoearth/olmoearth-v1-3-embeddings/embeddings.zarr", endpoint="https://data.source.coop",
                          skip_signature=True)
    return zarr.open_group(zarr.storage.ObjectStore(s3, read_only=True), mode="r")


def grid_of(root, lat, lon, size):
    """The size x size block of the published 10 m grid centered on the point: zone group, crs, row0, col0, transform."""
    z = root[f"utm{int((lon + 180) // 6) + 1:02d}"]
    crs = z.attrs["proj:code"]
    x, y = Transformer.from_crs(4326, crs, always_xy=True).transform(lon, lat)
    a, _, c, _, e, f = z.attrs["spatial:transform"]
    col0, row0 = int((x - c) / a) - size // 2, int((y - f) / e) - size // 2
    return z, crs, row0, col0, Affine(a, 0, c + a * col0, 0, e, f + e * row0)


def read_window(href, crs, transform, size, nodata):
    with rasterio.Env(**ENV), rasterio.open(href) as src:
        with WarpedVRT(src, crs=crs, transform=transform, width=size, height=size, resampling=Resampling.bilinear,
                       src_nodata=nodata, nodata=nodata) as vrt:
            return vrt.read(1)


def read_scene(url, bands, crs, transform, size, nodata, lower=False):
    item = planetary_computer.sign(requests.get(url, timeout=60).json())
    hrefs = [item["assets"][b.lower() if lower else b]["href"] for b in bands]
    with ThreadPoolExecutor(len(bands)) as ex:
        arr = np.stack(list(ex.map(lambda h: read_window(h, crs, transform, size, nodata), hrefs)), -1)
    return arr, item["properties"]


def mosaics(sc, modality, bands, crs, transform, size, nodata, lower=False):
    """[size, size, 12, bands] first-valid-pixel mosaics, a present flag per period, and the scenes used."""
    rows = sc[sc.modality == modality]
    periods = sorted(sc.period_start.unique())
    out = np.full((size, size, len(periods), len(bands)), nodata, np.float32)
    present, used = np.zeros(len(periods), bool), []
    for t, p in enumerate(periods):
        filled = np.zeros((size, size), bool)
        for r in rows[rows.period_start == p].sort_values("mosaic_order").itertuples():
            if filled.all():
                break
            arr, props = read_scene(r.stac_item_url, bands, crs, transform, size, nodata, lower)
            arr = arr.astype(np.float32)
            if modality == "sentinel2_l2a" and float(props.get("s2:processing_baseline", "0")) >= 4.0:
                arr = np.where(arr == 0, 0, np.clip(arr, 1000, None) - 1000)  # the +1000 offset of baseline 04.00 on
            valid = (arr != nodata).any(-1) & ~filled
            out[valid, t] = arr[valid]
            filled |= valid
            used.append((modality, str(p)[:10], int(r.mosaic_order), r.scene_id, float(valid.mean())))
        present[t] = filled.all()  # the model takes missing data as whole timesteps only
        print(f"  {modality} {str(p)[:10]}: filled {filled.mean():.2f}", flush=True)
    return out, present, used


def main():
    name, lat, lon, year = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
    size = int(sys.argv[5]) if len(sys.argv) > 5 else 128
    end = dt.date.fromisoformat(sys.argv[6]) if len(sys.argv) > 6 else None
    days = int(sys.argv[7]) if len(sys.argv) > 7 else 30
    tag = (f"{year}p" if days == 30 else f"{year}d{days}") if end else str(year)
    t0 = time.time()
    root = open_published()
    z, crs, row0, col0, transform = grid_of(root, lat, lon, size)
    years = [int(v) for v in z["time"][:]]
    pub = {y: z["embeddings"][years.index(y), :, row0:row0 + size, col0:col0 + size] for y in years if y >= 2023}
    print(f"published {list(pub)} read in {time.time() - t0:.0f} s", flush=True)
    out = {f"pub_{y}": np.moveaxis(v, 0, -1) for y, v in pub.items()}
    meta = {"name": name, "lat": lat, "lon": lon, "year": year, "size": size, "crs": crs, "row0": row0, "col0": col0,
            "transform": list(transform)[:6]}
    if end:
        sc = pick.scenes(lon, lat, end, days)
        meta["end"], meta["days"] = str(end), days
    else:
        win, sc = provenance.scenes(provenance.connect(), lon, lat, year)
        meta["window"] = win.astype(str).to_dict("records")
    s2, s2_ok, u2 = mosaics(sc, "sentinel2_l2a", S2_BANDS, crs, transform, size, 0)
    s1, s1_ok, u1 = mosaics(sc, "sentinel1", S1_BANDS, crs, transform, size, -32768, lower=True)
    s1 = np.where(s1 == -32768, -32768, 10 * np.log10(np.clip(s1, 1e-6, None)))
    meta["scenes"] = u2 + u1
    meta["periods"] = [str(p)[:10] for p in sorted(sc.period_start.unique())]
    os.makedirs(f"data/sites/{name}", exist_ok=True)
    np.savez_compressed(f"data/sites/{name}/{tag}.npz", meta=json.dumps(meta), s2=s2.astype(np.uint16), s2_ok=s2_ok,
                        s1=s1.astype(np.float32), s1_ok=s1_ok, **out)
    print(f"done in {time.time() - t0:.0f} s; S2 periods {int(s2_ok.sum())}, S1 periods {int(s1_ok.sum())}")


if __name__ == "__main__":
    main()
