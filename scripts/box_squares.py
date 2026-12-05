"""The 1.28 km squares that tile a box made by area_history.py, for runs through the weights.

Prints one line per square: <name> <lat> <lon> <row> <col>, the point being the center of the square's pixel
(64, 64) so inputs.py snaps to exactly that block of the published grid.

Run: uv run python scripts/box_squares.py <name> [row_offset rows]
"""
import json
import sys

import numpy as np
from pyproj import Transformer


def squares(name, off=0, rows=None, size=128):
    meta = json.loads(str(np.load(f"data/sites/{name}/history.npz")["meta"]))
    a, b, x0, d, e, y0 = meta["transform"]
    to = Transformer.from_crs(meta["crs"], 4326, always_xy=True)
    out = []
    for i in range(rows if rows else (meta["size"] - off) // size):
        for j in range(meta["size"] // size):
            r, c = off + size * i, size * j
            lon, lat = to.transform(x0 + a * (c + size // 2 + 0.5), y0 + e * (r + size // 2 + 0.5))
            out.append((f"{name}-r{i}c{j}", lat, lon, r, c))
    return out


if __name__ == "__main__":
    off, rows = (int(v) for v in sys.argv[2:4]) if len(sys.argv) > 3 else (0, None)
    for s in squares(sys.argv[1], off, rows):
        print(f"{s[0]} {s[1]:.6f} {s[2]:.6f} {s[3]} {s[4]}")
