"""Every published year of the OlmoEarth embedding for the squares that have single-look embeddings on disk.

The single-look tests use a square's own published history as context. inputs.py keeps only 2023 on; this reads
all published years for the cached part of each square (the first 64 dimensions, the ones the digging model reads)
as windows from source.coop. Writes data/sites/<name>/history.npz (2 to 21 MB a square).

Run: uv run python scripts/history.py
"""
import glob
import json
import os
import time

import numpy as np

from inputs import open_published


def main():
    root = open_published()
    total = 0
    for name in sorted({f.split("/")[2] for f in glob.glob("data/sites/*/*_singles.npz")}):
        out = f"data/sites/{name}/history.npz"
        if os.path.exists(out):
            continue
        f = sorted(glob.glob(f"data/sites/{name}/*_singles.npz"))[0]
        z1 = np.load(f)
        r0, n = int(z1["r0"]), z1["e"].shape[0]
        meta = json.loads(str(np.load(f.replace("_singles", ""))["meta"]))
        z = root[f"utm{int((meta['lon'] + 180) // 6) + 1:02d}"]
        years = [int(v) for v in z["time"][:]]
        r, c = meta["row0"] + r0, meta["col0"] + r0
        t0 = time.time()
        e = np.moveaxis(z["embeddings"][:, :64, r:r + n, c:c + n], (0, 1), (2, 3))  # [n, n, years, 64]
        np.savez_compressed(out, e=e, years=years)
        total += os.path.getsize(out)
        print(f"{name}: years {years[0]} to {years[-1]}, {n} px, {os.path.getsize(out) / 1e6:.1f} MB, {time.time() - t0:.0f} s",
              flush=True)
    print(f"== history done, {total / 1e6:.0f} MB written", flush=True)


if __name__ == "__main__":
    main()
