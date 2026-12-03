"""Scenes behind the published OlmoEarth v1.3 embedding at a point, from the dataset's provenance tables."""
import sys
import time

import duckdb
from pyproj import Transformer

PROV = "s3://olmoearth/olmoearth-v1-3-embeddings/provenance"


def connect():
    con = duckdb.connect()
    con.sql("INSTALL httpfs; LOAD httpfs;")
    # empty keys: Source Cooperative is read anonymously even when AWS credentials are in the environment
    con.sql("CREATE SECRET (TYPE s3, PROVIDER config, KEY_ID '', SECRET '', ENDPOINT 'data.source.coop', URL_STYLE 'path')")
    return con


def window_of(lon, lat):
    zone = int((lon + 180) // 6) + 1
    x, y = Transformer.from_crs("EPSG:4326", f"EPSG:{32600 + zone}", always_xy=True).transform(lon, lat)
    return zone, int(x // 20480), int((9_502_720 - y) // 20480), x, y


def scenes(con, lon, lat, year):
    zone, col, row, _, _ = window_of(lon, lat)
    win = con.execute(f"SELECT window_id, written, context_pixels, inference_crop_size, block FROM '{PROV}/windows/{year}.parquet' "
                      "WHERE zone = ? AND col = ? AND row = ?", [zone, col, row]).df()
    sc = con.execute(
        f"""SELECT w.modality, w.period_start, w.period_end, w.mosaic_order, w.scene_id, s.satellite, s.collected_at,
                   s.cloud_cover, s.data_provider, s.collection, s.vendor_id, s.stac_item_url
            FROM '{PROV}/window_scenes/{year}.parquet' AS w JOIN '{PROV}/scenes/{year}.parquet' AS s USING (scene_id)
            WHERE w.zone = ? AND w.col = ? AND w.row = ? ORDER BY w.modality, w.period_start, w.mosaic_order""",
        [zone, col, row]).df()
    return win, sc


if __name__ == "__main__":
    lat, lon, year = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
    t = time.time()
    win, sc = scenes(connect(), lon, lat, year)
    print(win.to_string(), f"\n{len(sc)} scene rows in {time.time() - t:.0f} s")
    print(sc.groupby("modality").agg(rows=("scene_id", "size"), periods=("period_start", "nunique"), max_order=("mosaic_order", "max")))
    for m in sc.modality.unique():
        r = sc[sc.modality == m].iloc[0]
        print(m, r.period_start, r.satellite, r.collected_at, r.data_provider, r.collection, "\n  ", r.vendor_id, "\n  ", r.stac_item_url)
    print(sc[sc.modality == "sentinel2_l2a"][["period_start", "mosaic_order", "collected_at", "cloud_cover"]].to_string())
