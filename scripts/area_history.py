"""Every published year of the OlmoEarth embedding for a new square, by its center point.

Reads the first 64 dimensions (the ones the digging model reads) of all published years as windows from
source.coop. Writes data/sites/<name>/history.npz with the grid of the square, for area_years.py and
year_pictures.py. A 5.12 km square is about 150 MB in memory and under 100 MB on disk.

Run: uv run python scripts/area_history.py <name> <lat> <lon> [size_px]
"""
import json
import os
import sys
import time

import numpy as np

from inputs import grid_of, open_published


def main():
    name, lat, lon = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    size = int(sys.argv[4]) if len(sys.argv) > 4 else 256
    t0 = time.time()
    z, crs, row0, col0, transform = grid_of(open_published(), lat, lon, size)
    years = [int(v) for v in z["time"][:]]
    e = np.moveaxis(z["embeddings"][:, :64, row0:row0 + size, col0:col0 + size], (0, 1), (2, 3))  # [size, size, years, 64]
    meta = {"name": name, "lat": lat, "lon": lon, "size": size, "crs": str(crs), "row0": int(row0), "col0": int(col0),
            "transform": list(transform)[:6]}
    os.makedirs(f"data/sites/{name}", exist_ok=True)
    out = f"data/sites/{name}/history.npz"
    np.savez_compressed(out, e=e, years=years, meta=json.dumps(meta))
    print(f"{name}: years {years[0]} to {years[-1]}, {size} px, embeddings on {(e != -128).all((2, 3)).mean():.0%}, "
          f"{os.path.getsize(out) / 1e6:.0f} MB, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
