"""A square read year by year: the digging model on every pair of neighboring published years, 2017 to 2025.

For each pixel this gives the years in which it lights and the first of them. Where the square has lidar labels the
years are checked against them: ground the lidar says moved between its two flights should light in some year
between them, and unchanged ground should not. Reads data/sites/<name>/history.npz (scripts/history.py); nothing is
downloaded and the model weights are not run.

Run: uv run --with matplotlib python scripts/area_years.py <name> [<name> ...]
Writes data/sites/<name>/area_years.npz (a few hundred KB) and results/area_years_<name>.png.
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from embed import deq
from score import CUT, score


def run(name):
    h = np.load(f"data/sites/{name}/history.npz")
    e, years = deq(h["e"]), [int(y) for y in h["years"]]
    n = e.shape[0]
    step = np.stack([score(e[:, :, i - 1], e[:, :, i])[0] for i in range(1, len(years))], -1)  # neighbor years
    since = np.stack([score(e[:, :, 0], e[:, :, i])[0] for i in range(1, len(years))], -1)     # first year -> each
    lit = step > CUT
    first = np.where(lit.any(-1), np.array(years[1:])[lit.argmax(-1)], 0)
    np.savez_compressed(f"data/sites/{name}/area_years.npz", step=step.astype(np.float16), since=since.astype(np.float16),
                        first=first.astype(np.int16), years=years)

    y = None
    if os.path.exists(f"data/sites/{name}/truth.npz"):
        t = np.load(f"data/sites/{name}/truth.npz")
        r0 = int(np.load(sorted(glob.glob(f"data/sites/{name}/*_singles.npz"))[0])["r0"])
        y = t["y"][r0:r0 + n, r0:r0 + n]
        yb, ya = json.loads(str(t["meta"]))["years"]
    elif os.path.exists(f"data/sites/{name}/lidar.npz"):  # a square from area_history.py with area_lidar.py run on it
        import datetime
        from lidar_truth import years_of
        t = np.load(f"data/sites/{name}/lidar.npz")
        y = t["y"]
        yb, ya = years_of(*([datetime.date.fromisoformat(d) for d in f.split("..")] for f in json.loads(str(t["meta"]))["flights"]))
    print(f"== {name}: {n} x {n} px, published years {years[0]} to {years[-1]}, cut {CUT}")
    if y is not None:
        print(f"   lidar: {(y == 1).sum()} px moved, {(y == 0).sum()} unchanged, between embedding years {yb} and {ya}")
    print("   year   lit, from the year before" + ("   of moved   of unchanged" if y is not None else "")
          + "   lit, from " + str(years[0]))
    for i, yr in enumerate(years[1:]):
        row = f"   {yr}   {lit[..., i].mean():24.1%}"
        if y is not None:
            row += f"   {lit[..., i][y == 1].mean() if (y == 1).any() else float('nan'):8.1%}   {lit[..., i][y == 0].mean():12.1%}"
            row += "  *" if yb < yr <= ya else ""
        print(row + f"   {(since[..., i] > CUT).mean():10.1%}")
    print(f"   lit in any year: {lit.any(-1).mean():.1%} of the square; in two or more: {(lit.sum(-1) > 1).mean():.1%}")
    if y is not None:
        k = [i for i, yr in enumerate(years[1:]) if yb < yr <= ya]
        inside, whole = lit[..., k].any(-1), score(e[:, :, years.index(yb)], e[:, :, years.index(ya)])[0] > CUT
        for label, m in (("moved", y == 1), ("unchanged", y == 0)):
            if m.any():
                print(f"   {label:<9} lit in some starred year {inside[m].mean():6.1%};  lit by the one pair {yb} -> {ya} "
                      f"{whole[m].mean():6.1%}")
        m = (y == 1) & inside
        if m.any():
            f = np.where(lit[..., k], np.array(years[1:])[k], 9999).min(-1)[m]
            print("   moved ground, first year lit: " + ", ".join(f"{yr} {(f == yr).mean():.0%}" for yr in np.array(years[1:])[k]))

    cols = 3 if y is not None else 2
    fig, ax = plt.subplots(1, cols, figsize=(5.6 * cols, 5.6))
    shown = np.ma.masked_equal(first, 0)
    cmap = plt.get_cmap("cividis", len(years) - 1).copy()
    cmap.set_bad("#e8e8e8")
    im = ax[0].imshow(shown, cmap=cmap, vmin=years[1] - .5, vmax=years[-1] + .5, interpolation="nearest")
    ax[0].set_title(f"{name}: first year lit (gray: never)")
    plt.colorbar(im, ax=ax[0], fraction=0.046, ticks=years[1:])
    im = ax[1].imshow(lit.sum(-1), cmap="viridis", vmin=0, vmax=len(years) - 1, interpolation="nearest")
    ax[1].set_title("number of years lit")
    plt.colorbar(im, ax=ax[1], fraction=0.046)
    if y is not None:
        ax[2].imshow(np.where(y == 1, 1.0, np.where(y == 0, 0.0, 0.4)), cmap="cividis", vmin=0, vmax=1, interpolation="nearest")
        ax[2].set_title(f"lidar {yb} to {ya}: moved (yellow), unchanged (dark)")
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    plt.tight_layout()
    plt.savefig(f"results/area_years_{name}.png", dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
