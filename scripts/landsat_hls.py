"""A stand-in for the model's Landsat input, made from HLS L30 on Planetary Computer (no credentials needed).

The model was trained on Landsat Collection 2 Level-1 digital numbers. HLS L30 is the same acquisitions as 30 m
surface reflectance, so each band is converted back to an approximate Level-1 number:
  reflective and cirrus: DN = (reflectance * cos(sun zenith) + 0.1) / 2e-5   (no atmosphere put back)
  pan (B8, not in HLS):  from the mean of green and red
  thermal: brightness temperature back to radiance with the TIRS constants, DN = (radiance - 0.1) / 3.342e-4
For each Landsat scene the provenance names, the HLS item of the same pass is read on the site's grid.

Run: uv run python scripts/landsat_hls.py <name> <year>     (after inputs.py)
Writes data/sites/<name>/<year>_landsat_hls.npz.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import planetary_computer
import requests
from rasterio.transform import Affine

import provenance
from inputs import read_window

LS_BANDS = ["B8", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B9", "B10", "B11"]  # the model's order
HLS = {"B1": "B01", "B2": "B02", "B3": "B03", "B4": "B04", "B5": "B05", "B6": "B06", "B7": "B07", "B9": "B09",
       "B10": "B10", "B11": "B11"}
TIRS = {"B10": (774.8853, 1321.0789), "B11": (480.8883, 1201.1442)}
SEARCH = "https://planetarycomputer.microsoft.com/api/stac/v1/search"


def hls_item(lon, lat, when):
    """The HLS L30 item over the point from the same pass as a Landsat scene collected at `when` (UTC)."""
    day = when.strftime("%Y-%m-%d")
    r = requests.post(SEARCH, json={"collections": ["hls2-l30"], "intersects": {"type": "Point", "coordinates": [lon, lat]},
                                    "datetime": f"{day}T00:00:00Z/{day}T23:59:59Z", "limit": 10}, timeout=60).json()
    f = r.get("features", [])
    return planetary_computer.sign(f[0]) if f else None


def l1_like(item, crs, transform, size):
    """[size, size, 11] approximate Level-1 numbers in the model's band order, and the valid mask."""
    keys = list(HLS.values()) + ["SZA"]
    with ThreadPoolExecutor(len(keys)) as ex:
        raw = dict(zip(keys, ex.map(lambda k: read_window(item["assets"][k]["href"], crs, transform, size,
                                                          -9999 if k != "SZA" else None).astype(np.float32), keys)))
    valid = raw["B04"] != -9999
    mu = np.cos(np.deg2rad(raw["SZA"] * 0.01))
    dn = {}
    for b, k in HLS.items():
        if b in TIRS:
            k1, k2 = TIRS[b]
            rad = k1 / (np.exp(k2 / np.clip(raw[k] * 0.01 + 273.15, 150, None)) - 1)
            dn[b] = (rad - 0.1) / 3.342e-4
        else:
            dn[b] = (raw[k] * 1e-4 * mu + 0.1) / 2e-5
    dn["B8"] = (dn["B3"] + dn["B4"]) / 2
    out = np.stack([np.clip(dn[b], 1, 65535) for b in LS_BANDS], -1)
    out[~valid] = 0
    return out, valid


def main():
    name, year = sys.argv[1], int(sys.argv[2])
    meta = json.loads(str(np.load(f"data/sites/{name}/{year}.npz")["meta"]))
    size, crs, transform = meta["size"], meta["crs"], Affine(*meta["transform"])
    _, sc = provenance.scenes(provenance.connect(), meta["lon"], meta["lat"], year)
    rows = sc[sc.modality == "landsat"]
    periods = meta["periods"]
    out = np.zeros((size, size, len(periods), len(LS_BANDS)), np.float32)
    ok, used = np.zeros(len(periods), bool), []
    for t, p in enumerate(periods):
        filled = np.zeros((size, size), bool)
        for r in rows[rows.period_start.astype(str).str[:10] == p].sort_values("mosaic_order").itertuples():
            if filled.all():
                break
            item = hls_item(meta["lon"], meta["lat"], pd.Timestamp(r.collected_at).tz_convert("UTC"))
            if item is None:
                used.append((p, r.scene_id, None, 0.0))
                continue
            arr, valid = l1_like(item, crs, transform, size)
            valid &= ~filled
            out[valid, t] = arr[valid]
            filled |= valid
            used.append((p, r.scene_id, item["id"], float(valid.mean())))
        ok[t] = filled.all()
        print(f"  {p}: {used[-1][1]} -> {used[-1][2]}, filled {filled.mean():.2f}", flush=True)
    np.savez_compressed(f"data/sites/{name}/{year}_landsat_hls.npz", landsat=out.astype(np.uint16), landsat_ok=ok,
                        used=json.dumps(used))
    mid = out[:, :, ok].reshape(-1, len(LS_BANDS)).mean(0)
    print("mean DN by band:", dict(zip(LS_BANDS, mid.round().astype(int).tolist())))


if __name__ == "__main__":
    t = time.time()
    main()
    print(f"done in {time.time() - t:.0f} s")
