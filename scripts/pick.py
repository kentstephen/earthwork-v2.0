"""Pick scenes ourselves for years the provenance tables do not cover, the way the published run did: twelve
30-day periods ending at `end`, Sentinel-2 least cloudy first, Sentinel-1 IW VV+VH, from Planetary Computer.

Returns a table shaped like provenance.scenes() so inputs.py can use either.
"""
import datetime as dt

import pandas as pd
import requests

SEARCH = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
ITEM = "https://planetarycomputer.microsoft.com/api/stac/v1/collections/{}/items/{}"
PER_PERIOD = 4  # scenes kept per period; later ones only fill pixels the first left empty


def periods(end, n=12, days=30):
    """n periods of `days` ending the day before `end` (a date): [(start, end_exclusive)]."""
    return [(end - dt.timedelta(days=days * (n - i)), end - dt.timedelta(days=days * (n - i - 1))) for i in range(n)]


def search(collection, lon, lat, start, stop, query=None, sortby=None):
    body = {"collections": [collection], "intersects": {"type": "Point", "coordinates": [lon, lat]},
            "datetime": f"{start}T00:00:00Z/{stop - dt.timedelta(days=1)}T23:59:59Z", "limit": 100}
    if query:
        body["query"] = query
    if sortby:
        body["sortby"] = sortby
    return requests.post(SEARCH, json=body, timeout=60).json().get("features", [])


def scenes(lon, lat, end, days=30):
    rows = []
    for start, stop in periods(end, days=days):
        s2 = search("sentinel-2-l2a", lon, lat, start, stop, sortby=[{"field": "eo:cloud_cover", "direction": "asc"}])
        s2 = sorted(s2, key=lambda f: f["properties"]["eo:cloud_cover"])
        s1 = search("sentinel-1-rtc", lon, lat, start, stop,
                    query={"sar:instrument_mode": {"eq": "IW"}, "sar:polarizations": {"eq": ["VV", "VH"]}})
        s1 = sorted(s1, key=lambda f: f["properties"]["datetime"])
        for modality, coll, items in (("sentinel2_l2a", "sentinel-2-l2a", s2), ("sentinel1", "sentinel-1-rtc", s1)):
            for order, f in enumerate(items[:PER_PERIOD]):
                rows.append({"modality": modality, "period_start": pd.Timestamp(start), "period_end": pd.Timestamp(stop),
                             "mosaic_order": order, "scene_id": f["id"], "collected_at": f["properties"]["datetime"],
                             "cloud_cover": f["properties"].get("eo:cloud_cover"),
                             "stac_item_url": ITEM.format(coll, f["id"])})
    return pd.DataFrame(rows)


LANDSAT_SEARCH = "https://landsatlook.usgs.gov/stac-server/search"
LANDSAT_ITEM = "https://landsatlook.usgs.gov/stac-server/collections/landsat-c2l1/items/{}"


def landsat(lon, lat, end, days=30):
    """Landsat 8/9 Collection 2 Level-1 scenes over the point for the same periods, least cloudy first (T1 before RT)."""
    rows = []
    for start, stop in periods(end, days=days):
        body = {"collections": ["landsat-c2l1"], "intersects": {"type": "Point", "coordinates": [lon, lat]},
                "datetime": f"{start}T00:00:00Z/{stop - dt.timedelta(days=1)}T23:59:59Z", "limit": 100,
                "query": {"platform": {"in": ["LANDSAT_8", "LANDSAT_9"]}}}
        f = requests.post(LANDSAT_SEARCH, json=body, timeout=90).json().get("features", [])
        f = [x for x in f if x["id"].split("_")[1] == "L1TP" and x["id"][:2] == "LC"]
        f = sorted(f, key=lambda x: (x["id"].endswith("_RT"), x["properties"].get("eo:cloud_cover", 100)))
        for order, x in enumerate(f[:PER_PERIOD]):
            rows.append({"modality": "landsat", "period_start": pd.Timestamp(start), "period_end": pd.Timestamp(stop),
                         "mosaic_order": order, "scene_id": x["id"], "collected_at": x["properties"]["datetime"],
                         "cloud_cover": x["properties"].get("eo:cloud_cover"), "stac_item_url": LANDSAT_ITEM.format(x["id"])})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys

    import provenance
    lat, lon, year = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
    mine = scenes(lon, lat, dt.date(year + 1, 1, 1))
    _, pub = provenance.scenes(provenance.connect(), lon, lat, year)
    for m in ("sentinel2_l2a", "sentinel1"):
        a = mine[(mine.modality == m) & (mine.mosaic_order == 0)].set_index("period_start").collected_at.astype(str).str[:10]
        b = pub[(pub.modality == m) & (pub.mosaic_order == 0)].copy()
        b["d"] = pd.to_datetime(b.collected_at, utc=True).dt.strftime("%Y-%m-%d")
        b = b.set_index(pd.to_datetime(b.period_start)).d
        same = sum(a.get(k) == v for k, v in b.items())
        print(f"{m}: first scene same day in {same} of {len(b)} periods")
        for k, v in b.items():
            if a.get(k) != v:
                print(f"   {str(k)[:10]}: published {v}, picked {a.get(k)}")
