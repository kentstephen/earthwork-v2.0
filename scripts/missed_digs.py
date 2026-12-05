"""Ground the pictures say was cleared between the first and last year, set against what the year map lit.

Cleared, by the pictures alone: relative greenness (as in dig_months.py) high over the first year of passes and
at least FALL lower over the last year. For that ground this prints how much the year map lit (neighbor years),
how much only the one long pair (first year -> last year) lights, how much a lower cut would add, and writes a
picture: found, missed, and lit without a fall in greenness.

Run: uv run --with matplotlib python scripts/missed_digs.py <name>
Reads area_years.npz and passes_<year>.npz (whole square). Writes results/missed_digs_<name>.png and
data/sites/<name>/missed_digs.npz. CPU, about a minute, about 3 GB of memory.
"""
import datetime as dt
import glob
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from dig_months import MASKED
from score import CUT

FALL = 0.3    # fall in relative greenness, first year to last, that counts as cleared
GREEN = 0.75  # relative greenness in the first year for ground that was vegetated


def main():
    name = sys.argv[1]
    a = np.load(f"data/sites/{name}/area_years.npz")
    step, since, first = a["step"].astype(np.float32), a["since"].astype(np.float32), a["first"]
    lit = first > 0
    files = sorted(glob.glob(f"data/sites/{name}/passes_*.npz"))
    mean, back = {}, None
    for f in (files[0], files[-1]):
        d = np.load(f)
        img = d["img"].astype(np.float32)
        ndvi = (img[..., 3] - img[..., 0]) / (img[..., 3] + img[..., 0] + 1e-6)
        ndvi[np.isin(d["scl"], MASKED)] = np.nan
        ndvi = ndvi[d["snow"] < 0.05]
        if f == files[0]:
            ref_mask = ~lit & (np.nanmedian(ndvi, 0) > 0.6)
        ref = np.nanmedian(ndvi[:, ref_mask], 1)
        mean[f] = np.nanmean(np.clip(ndvi / np.maximum(ref[:, None, None], 0.2), 0, 1.5), 0)
        summer = [i for i, s in enumerate(d["dates"]) if 6 <= int(str(s)[5:7]) <= 9]
        i = min(summer, key=lambda i: np.median(d["img"][i, ..., 2]))
        pic = np.clip(d["img"][i, ..., :3].astype(np.float32) / 1e4 / 0.25, 0, 1) ** 0.8
        back = (pic, str(d["dates"][i])) if back is None else back + (pic, str(d["dates"][i]))
    early, late = mean[files[0]], mean[files[-1]]
    cleared = (early >= GREEN) & (early - late >= FALL)
    cleared = ndimage.binary_opening(cleared, np.ones((3, 3)))  # drop single pixels and thin edges
    long_pair = since[..., -1] > CUT
    best = step.max(-1)
    n = cleared.sum()
    print(f"== {name}: cleared by the pictures ({files[0][-8:-4]} to {files[-1][-8:-4]}): {n} px, {cleared.mean():.1%} of the square")
    print(f"   lit by the year map (neighbor years):          {lit[cleared].mean():6.1%}")
    print(f"   not lit by it, lit by the one long pair:       {(~lit & long_pair)[cleared].mean():6.1%}")
    print(f"   lit by neither:                                {(~lit & ~long_pair)[cleared].mean():6.1%}")
    for c in (0.5, 0.45, 0.4, 0.35, 0.3):
        print(f"   with the cut at {c:.2f}: cleared ground lit {(best > c)[cleared].mean():6.1%}, "
              f"ground with no fall in greenness lit {(best > c)[~cleared & (np.abs(early - late) < 0.1)].mean():6.1%}")
    print(f"   year map pixels with no clearing in the pictures: {(lit & ~cleared).sum()} px "
          f"({(lit & ~cleared).sum() / lit.sum():.0%} of lit); of these, not green to begin with: "
          f"{(early[lit & ~cleared] < GREEN).mean():.0%}")
    np.savez_compressed(f"data/sites/{name}/missed_digs.npz", cleared=cleared, early=early, late=late)

    fig, ax = plt.subplots(1, 3, figsize=(21, 7.4))
    ax[0].imshow(back[0]); ax[0].set_title(f"Sentinel-2, {back[1]}")
    ax[1].imshow(back[2]); ax[1].set_title(f"Sentinel-2, {back[3]}")
    gray = np.repeat((0.15 + 0.5 * back[2].mean(-1))[..., None], 3, -1)
    ax[2].imshow(gray)
    for m, color in ((cleared & lit, (0.13, 0.57, 0.55)), (cleared & ~lit, (0.99, 0.91, 0.14)), (lit & ~cleared, (0.27, 0.0, 0.33))):
        layer = np.zeros(m.shape + (4,), np.float32)
        layer[m] = (*color, 0.85)
        ax[2].imshow(layer, interpolation="nearest")
    ax[2].set_title("teal: cleared and lit. YELLOW: cleared, NOT lit (missed). dark purple: lit, no clearing in the pictures")
    for x in ax:
        x.set_xticks([]); x.set_yticks([])
    fig.tight_layout()
    fig.savefig(f"results/missed_digs_{name}.png", dpi=100)


if __name__ == "__main__":
    main()
