"""A map of when each block was dug: the year map's blocks, colored by the date ground work is first seen.

The where is the year map (area_years.py, blocks as in block_months.py). The when is results/dig_dates_<name>.csv:
for each block, the last clear Sentinel-2 pass with the ground plain and the first with ground work, read by eye
from the picture strips. Blocks where the pictures show no digging are outlined and left unfilled.

Run: uv run --with matplotlib python scripts/dig_date_map.py <name>
Writes results/dig_date_map_<name>.png. CPU, seconds, about 1 GB of memory.
"""
import csv
import datetime as dt
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from block_months import find_blocks, load

LINE = (0.2, 0.9, 1.0)


def main():
    name = sys.argv[1]
    img, dates, (r0, c0, n) = load(name)
    first = np.load(f"data/sites/{name}/area_years.npz")["first"][r0:r0 + n, c0:c0 + n]
    rows = {r["block"]: r for r in csv.DictReader(open(f"results/dig_dates_{name}.csv"))}
    day = lambda s: dt.date.fromisoformat(s)

    # backdrop: the latest pass near midsummer with the least blue (haze and cloud are bright in blue), in gray
    summer = [i for i, d in enumerate(dates) if d.year == dates[-1].year and 6 <= d.month <= 9]
    i = min(summer, key=lambda i: np.median(img[i, ..., 2]))
    gray = np.clip(img[i, ..., :3].astype(np.float32).mean(-1) / 1e4 / 0.28, 0, 1) ** 0.8
    back = np.repeat((0.25 + 0.6 * gray)[..., None], 3, -1)

    dug = [day(r["first_work"]) for r in rows.values() if r["first_work"]]
    lo, hi = mdates.date2num(dt.date(min(dug).year, 1, 1)), mdates.date2num(dt.date(max(dug).year, 12, 31))
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(figsize=(11, 10))
    ax.imshow(back, interpolation="nearest")
    for tag, yr, m in find_blocks(first):
        r = rows.get(tag)
        whole = ndimage.binary_dilation(m)
        cy, cx = ndimage.center_of_mass(whole)
        if r and r["first_work"]:
            d = day(r["first_work"])
            layer = np.zeros((n, n, 4), np.float32)
            layer[whole] = (*cmap((mdates.date2num(d) - lo) / (hi - lo))[:3], 0.85)
            ax.imshow(layer, interpolation="nearest")
            word = d.strftime("%b %Y") + ("" if r["sure"] == "yes" else " ?")
        else:
            ax.contour(whole, levels=[0.5], colors=[LINE], linewidths=1, linestyles="dotted")
            word = "no digging seen" + ("" if r and r["sure"] == "yes" else " ?")
        ax.text(cx, cy, f"{tag}\n{word}", fontsize=7.5, ha="center", va="center", color="black",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
    ax.set_xticks([]); ax.set_yticks([])
    ax.plot([n - 110, n - 10], [n - 12, n - 12], color="white", lw=2)
    ax.text(n - 60, n - 18, "1 km", color="white", ha="center", va="bottom", fontsize=9)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(lo, hi))
    cb = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.02, label="ground work first seen in a clear Sentinel-2 pass")
    cb.ax.yaxis.set_major_locator(mdates.YearLocator())
    cb.ax.yaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_title(f"{name}: when each block was dug. Blocks of 5 ha or more from the yearly embeddings, dated by eye from the "
                 f"pictures.\nA ? marks a less sure reading; dotted outlines lit on the year map with no digging in the pictures. "
                 f"Backdrop: Sentinel-2, {dates[i]}.", fontsize=9, loc="left")
    fig.savefig(f"results/dig_date_map_{name}.png", dpi=110, bbox_inches="tight")


if __name__ == "__main__":
    main()
