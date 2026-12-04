"""The model's Landsat input from the real Collection 2 Level-1 scenes the provenance names, read as small windows
from the requester-pays bucket s3://usgs-landsat (credentials come from the environment).

Run: uv run --env-file .env python scripts/landsat_l1.py <name> <tag>     (after inputs.py; tag 2025 or 2026p)
Writes data/sites/<name>/<tag>_landsat_l1.npz. Picked-scene tags search the USGS catalog (pick.landsat).
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT

import datetime as dt

import pick
import provenance

LS_BANDS = ["B8", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B9", "B10", "B11"]  # the model's order
ENV = dict(AWS_REQUEST_PAYER="requester", AWS_REGION="us-west-2", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
           CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".TIF", GDAL_HTTP_MAX_RETRY="3")
READS = [0]


def band_paths(url):
    for k in range(5):  # the USGS catalog now and then answers without the item
        item = requests.get(url, timeout=60).json()
        if "assets" in item:
            break
        if item.get("code") == "NotFound":  # some passes are missing from the catalog but are in the bucket
            sid = url.rsplit("/", 1)[1]
            print(f"  {sid} is not in the catalog; reading it by its bucket path", flush=True)
            base = f"/vsis3/usgs-landsat/collection02/level-1/standard/oli-tirs/{sid[17:21]}/{sid[10:13]}/{sid[13:16]}/{sid}/{sid}"
            return {b: f"{base}_{b}.TIF" for b in LS_BANDS}
        time.sleep(3 + 3 * k)
    href = next(a["alternate"]["s3"]["href"] for a in item["assets"].values() if a.get("alternate", {}).get("s3", {}).get("href", "").endswith("_B2.TIF"))
    return {b: href.replace("_B2.TIF", f"_{b}.TIF").replace("s3://", "/vsis3/") for b in LS_BANDS}


def read(path, crs, transform, size):
    READS[0] += 1
    with rasterio.Env(**ENV), rasterio.open(path) as src:
        with WarpedVRT(src, crs=crs, transform=transform, width=size, height=size, resampling=Resampling.bilinear,
                       src_nodata=0, nodata=0) as vrt:
            return vrt.read(1)


def main():
    name, tag = sys.argv[1], sys.argv[2]
    year = int(tag[:4])
    meta = json.loads(str(np.load(f"data/sites/{name}/{tag}.npz")["meta"]))
    size, crs, transform = meta["size"], meta["crs"], Affine(*meta["transform"])
    if "end" in meta:
        rows = pick.landsat(meta["lon"], meta["lat"], dt.date.fromisoformat(meta["end"]), meta.get("days", 30))
    else:
        _, sc = provenance.scenes(provenance.connect(), meta["lon"], meta["lat"], year)
        rows = sc[sc.modality == "landsat"]
    out = np.zeros((size, size, len(meta["periods"]), len(LS_BANDS)), np.float32)
    ok = np.zeros(len(meta["periods"]), bool)
    for t, p in enumerate(meta["periods"]):
        filled = np.zeros((size, size), bool)
        mine = rows[rows.period_start.astype(str).str[:10] == p] if len(rows) else rows
        for r in mine.sort_values("mosaic_order").itertuples() if len(mine) else []:
            if filled.all():
                break
            paths = band_paths(r.stac_item_url)
            with ThreadPoolExecutor(len(LS_BANDS)) as ex:
                arr = np.stack(list(ex.map(lambda b: read(paths[b], crs, transform, size), LS_BANDS)), -1).astype(np.float32)
            valid = (arr != 0).any(-1) & ~filled
            out[valid, t] = arr[valid]
            filled |= valid
        ok[t] = filled.all()
        if not filled.all():
            print(f"  {p}: filled {filled.mean():.2f}", flush=True)
    np.savez_compressed(f"data/sites/{name}/{tag}_landsat_l1.npz", landsat=out.astype(np.uint16), landsat_ok=ok)
    print("mean DN by band:", dict(zip(LS_BANDS, out[:, :, ok].reshape(-1, len(LS_BANDS)).mean(0).round().astype(int).tolist())))
    print(f"{READS[0]} band windows read; periods with Landsat {int(ok.sum())} of {len(ok)}")


if __name__ == "__main__":
    t = time.time()
    main()
    print(f"done in {time.time() - t:.0f} s")
