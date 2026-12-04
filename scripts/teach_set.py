"""The teaching set for the digging model, as whole grids: every US repeat-lidar site, the full 10 km tile.

For each site: the difference of the two 3DEP 1 m DEMs over where their tiles meet, put on the published OlmoEarth
10 m grid (1000 x 1000 pixels), with the published embedding of the year before the first flight and the year at
the second. Labels as in lidar_truth.py: moved over 0.5 m, unchanged under 0.1 m, the rest unlabeled.

Kinds: building and mining hold dug ground; burn, dunes, farm, marsh and storm hold ground that changed and that
nobody dug.

Writes data/teach/<site>.npz: y int8, dz float16, pub_b and pub_a int8 [1000, 1000, 128], meta.
Run: uv run python scripts/teach_set.py [site ...]     (default: every site not yet on disk)
"""
import json
import os
import resource
import sys
import time

import numpy as np
from pyproj import Transformer
from scipy import ndimage

import inputs
from lidar_truth import MOVED_M, STILL_M, dem_change, flown, tile_for, years_of

SIZE = 1000
OUT = "data/teach"
# (name, kind, a point inside the site, first 3DEP project, second 3DEP project)
SITES = [
    ("new-albany-oh", "building", (-82.80, 40.05), "OH_Columbus_2019", "OH_Statewide_Phase3_2021"),
    ("katy-tx", "building", (-95.80, 29.79), "TX_CoastalRegion_2018", "TX_Houston_B24"),
    ("columbus-ne-oh", "building", (-82.70, 40.05), "OH_Columbus_2019", "OH_Statewide_Phase2_2020"),
    ("aurora-co", "building", (-104.70, 39.79), "CO_EasternColorado_2018", "CO_DRCOG_2020"),
    ("brighton-co", "building", (-104.707, 40.065), "CO_EasternColorado_2018", "CO_DRCOG_2020"),
    ("lakewood-ranch-fl", "building", (-82.40, 27.42), "FL_Peninsular_FDEM_2018", "FL_ManateeCounty_B25"),
    ("huntsville-al", "building", (-86.80, 34.69), "AL_NorthAL_2019", "AL_11County_B23"),
    ("fishers-in", "building", (-85.95, 39.98), "IN_Central_Hamilton_2017", "IN_HamiltonCounty_A25"),
    ("las-vegas-se-nv", "building", (-115.05, 36.00), "NV_Las_Vegas_Region_2016", "NV_ClarkCounty_B22"),
    ("las-vegas-nw-nv", "building", (-115.33, 36.28), "NV_Las_Vegas_Region_2016", "NV_ClarkCounty_B22"),
    ("lancaster-ca", "building", (-118.20, 34.75), "CA_LosAngeles_2016", "CA_LosAngeles_B23"),
    ("mountain-pass-ca", "mining", (-115.53, 35.48), "CA_MountainPass_2019", "CA_FEMAR9Southeast_D24"),
    ("four-corners-fl", "mining", (-82.10, 27.65), "FL_Peninsular_FDEM_2018", "FL_ManateeCounty_B25"),
    ("hibbing-mn", "mining", (-93.066, 47.448), "MN_LakeSuperior_2021", "MN_UpperMissRiver_B22"),
    ("mexico-beach-fl", "storm", (-85.394, 29.956), "FL_Lower_Choctawhatchee_2017", "FL_HurricaneMichael_2020"),
    ("white-sands-nm", "dunes", (-106.28, 32.81), "NM_SouthEast_2018", "NM_WhiteSandsNM_2020"),
    ("brazoria-tx", "marsh", (-95.25, 29.07), "TX_CoastalRegion_2018", "TX_Houston_B24"),
    ("anahuac-tx", "marsh", (-94.45, 29.62), "TX_CoastalRegion_2018", "TX_Houston_B24"),
    ("myakka-fl", "marsh", (-82.25, 27.30), "FL_Peninsular_FDEM_2018", "FL_ManateeCounty_B25"),
    ("cameron-peak-co", "burn", (-105.650, 40.604), "CO_DRCOG_2020", "CO_ArapahoRooseveltPikeNF_D23"),
    ("grizzly-flats-ca", "burn", (-120.416, 38.595), "CA_UpperSouthAmerican_Eldorado_2019", "CA_SierraNevada_B22"),
    ("arkansas-delta-ar", "farm", (-91.40, 34.60), "AR_NRCS_A3_2016", "AR_Eastern_D23"),
    ("fresno-farm-ca", "farm", (-120.20, 36.60), "CA_FEMAR9Fresno_2019", "CA_SanJoaquin_2021"),
    ("hamilton-farm-in", "farm", (-86.05, 40.15), "IN_Central_Hamilton_2017", "IN_HamiltonCounty_A25"),
    ("othello-pivots-wa", "farm", (-119.00, 46.85), "WA_ColumbiaValley_2018", "WA_NorthCentral_2021"),
    ("antelope-farm-ne", "farm", (-98.05, 42.20), "NE_Hat_White_Holt_2016", "NE_Northeast_Phase2_2020"),
    ("box-butte-farm-ne", "farm", (-102.95, 42.10), "NE_Hat_White_Sioux_2016", "NE_Statewide_D23"),
]


def build(root, name, kind, point, p1, p2):
    t = time.time()
    lon, lat = point
    (u1, bb, m1), (u2, _, m2) = tile_for(lon, lat, p1), tile_for(lon, lat, p2)
    d1, d2 = flown(m1, bb, p1), flown(m2, bb, p2)
    yb, ya = years_of(d1, d2)
    dz, tr, crs, water = dem_change(u1, u2)
    h, w = dz.shape
    clon, clat = Transformer.from_crs(crs, 4326, always_xy=True).transform(*(tr * (w / 2, h / 2)))
    z, pcrs, row0, col0, ptr = inputs.grid_of(root, clat, clon, SIZE)
    years = [int(v) for v in z["time"][:]]
    if yb not in years or ya not in years:
        raise RuntimeError(f"published years {years} lack {yb} or {ya}")
    pub = {y: np.moveaxis(z["embeddings"][years.index(y), :, row0:row0 + SIZE, col0:col0 + SIZE], 0, -1) for y in (yb, ya)}
    # lidar on the published 10 m grid: 5 x 5 samples a pixel
    sub = (np.arange(SIZE)[:, None] + (np.arange(5) + 0.5) / 5).ravel().astype(np.float32)
    mean = np.empty((SIZE, SIZE), np.float32)
    moved = np.empty((SIZE, SIZE), np.float32)
    wet = np.empty((SIZE, SIZE), np.float32)
    to_dem = Transformer.from_crs(pcrs, crs, always_xy=True)
    for r0 in range(0, SIZE, 100):  # in strips, to keep the sample grids small
        PX, PY = np.meshgrid(sub, sub[r0 * 5:(r0 + 100) * 5])
        X, Y = ptr * (PX.astype(np.float64), PY.astype(np.float64))
        cc, rr = (~tr) * to_dem.transform(X, Y)
        v = ndimage.map_coordinates(dz, [rr - 0.5, cc - 0.5], order=0, mode="constant", cval=np.nan).reshape(100, 5, SIZE, 5)
        wv = ndimage.map_coordinates(water.astype(np.float32), [rr - 0.5, cc - 0.5], order=0, mode="constant", cval=0)
        wet[r0:r0 + 100] = wv.reshape(100, 5, SIZE, 5).mean((1, 3))
        with np.errstate(invalid="ignore"), np.testing.suppress_warnings() as sup:
            sup.filter(RuntimeWarning)
            mean[r0:r0 + 100], moved[r0:r0 + 100] = np.nanmean(v, (1, 3)), np.nanmean(np.abs(v) > MOVED_M, (1, 3))
    have = (pub[yb] != -128).all(-1) & (pub[ya] != -128).all(-1)
    ok = np.isfinite(mean) & have
    y = np.full(mean.shape, -1, np.int8)
    y[ok & (np.abs(mean) > MOVED_M)] = 1
    y[ok & (np.abs(mean) < STILL_M) & (moved < 0.05)] = 0
    y[(wet > 0.5) & (y != 1) & have] = 0
    meta = {"site": name, "kind": kind, "lat": clat, "lon": clon, "years": [yb, ya], "row0": int(row0), "col0": int(col0),
            "crs": str(pcrs), "flights": [f"{d1[0]}..{d1[1]}", f"{d2[0]}..{d2[1]}"], "tiles": [u1, u2]}
    np.savez_compressed(f"{OUT}/{name}.npz", meta=json.dumps(meta), y=y, dz=mean.astype(np.float16),
                        pub_b=pub[yb], pub_a=pub[ya])
    print(f"{name:<20} {kind:<9} {yb} -> {ya}  moved {int((y == 1).sum()):>7}  unchanged {int((y == 0).sum()):>7}  "
          f"unlabeled {int((y == -1).sum()):>7}  embeddings on {have.mean():4.0%}  {time.time() - t:4.0f} s  "
          f"peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30:.1f} GB", flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    want = sys.argv[1:]
    root = inputs.open_published()
    for s in SITES:
        if (want and s[0] not in want) or (not want and os.path.exists(f"{OUT}/{s[0]}.npz")):
            continue
        try:
            build(root, *s)
        except (Exception, SystemExit) as e:
            print(f"{s[0]:<20} FAILED: {e}", flush=True)


if __name__ == "__main__":
    main()
