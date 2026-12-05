"""The month the ground opens, block by block, from every clear Sentinel-2 pass.

A block is a connected patch of the year map (area_years.py) with one first-lit year. For each block and each pass
(all_passes.py) this takes the block's median greenness (NDVI), median brightness and how uneven the brightness is
inside the block (spread over median), and the same greenness for farmland that never lit.

These are crop fields, bare from harvest to planting every year, so bare ground alone does not date a start. Two
dates bracket it instead:
  last green    the last pass with the block as green as a growing field (NDVI over GREEN)
  first bare    the first pass, with the farmland around it green, where the block is not (NDVI under BARE) and
                does not green up in the 400 days after
Inside the bracket, the first pass where the block turns uneven (graded soil, pads and roads next to stubble) and
stays uneven is given as the likely start. That last rule is a guess to be judged against the pictures.

Run: uv run --with matplotlib python scripts/block_months.py <name> [<block> <from> <to>]
With a block and two dates (2019a 2019-07-01 2020-12-31) it only lays that block's pictures across those dates, in
results/block_strip_<name>_<block>_<from>_<to>.png, and leaves the other outputs alone.
Reads data/sites/<name>/area_years.npz, passes_<year>.npz, lidar.npz if there. Writes results/block_months_<name>.png
(the series), results/block_strip_<name>_<block>.png (pictures across each bracket), results/block_summers_<name>.png
(each block in one clear midsummer picture a year, with the lidar height change last) and block_months.json beside
the passes. CPU, seconds, about 1 GB of memory.
"""
import datetime as dt
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

MIN_PX = 500        # smallest block, 5 ha
GREEN, BARE = 0.55, 0.35
FIELDS_GREEN = 0.6  # farmland greenness that says it is the growing season
STRIP = 16          # pictures in a strip


def load(name):
    img, dates = [], []
    for f in sorted(glob.glob(f"data/sites/{name}/passes_*.npz")):
        d = np.load(f)
        keep = d["snow"] < 0.05
        img.append(d["img"][keep]); dates += [dt.date.fromisoformat(str(s)) for s in d["dates"][keep]]
        crop = [int(v) for v in d["crop"]]
    return np.concatenate(img), dates, crop


def find_blocks(first):
    """[(tag, year, mask)]: connected patches of one first-lit year, MIN_PX or more, shrunk by a pixel; the tag is the
    year and a letter, largest first."""
    blocks = []
    for yr in sorted(set(first[first > 0].tolist())):
        lab, k = ndimage.label(first == yr)
        for i in range(1, k + 1):
            m = ndimage.binary_erosion(lab == i)
            if (lab == i).sum() >= MIN_PX and m.sum() >= MIN_PX // 2:
                blocks.append((yr, m))
    blocks.sort(key=lambda b: (b[0], -b[1].sum()))
    return [(f"{yr}{'abcdefgh'[sum(1 for q in blocks[:b] if q[0] == yr)]}", yr, m) for b, (yr, m) in enumerate(blocks)]


def main():
    name = sys.argv[1]
    only = sys.argv[2] if len(sys.argv) > 2 else None
    span = [dt.date.fromisoformat(v).toordinal() for v in sys.argv[3:5]] if only else None
    img, dates, (r0, c0, n) = load(name)
    refl = img.astype(np.float32) / 1e4  # all_passes.py has already taken off the 2022 offset
    red, green, blue, nir = (refl[..., i] for i in range(4))
    ndvi = (nir - red) / (nir + red + 1e-6)
    bright = (red + green + blue) / 3
    first = np.load(f"data/sites/{name}/area_years.npz")["first"][r0:r0 + n, c0:c0 + n]
    fields = first == 0
    truth = None
    if os.path.exists(f"data/sites/{name}/lidar.npz"):
        lid = np.load(f"data/sites/{name}/lidar.npz")
        truth, dz = (lid[k][r0:r0 + n, c0:c0 + n] for k in ("y", "dz"))
        fields &= truth == 0
    f_ndvi = np.array([np.median(v[fields]) for v in ndvi])
    haze = np.array([np.median(v[fields]) for v in blue])  # a hazy or thinly clouded pass is bright in blue everywhere
    t = np.array([d.toordinal() for d in dates])

    blocks = find_blocks(first)
    print(f"== {name}: {len(dates)} passes without snow, {dates[0]} to {dates[-1]}; {len(blocks)} blocks of {MIN_PX} px or more")
    print("   block  map year      ha   last green   first bare   turns uneven   lidar moved, unchanged   center (row, col of the crop)")

    summers = []
    out, fig, ax = [], *plt.subplots(len(blocks), 1, figsize=(15, 2.5 * len(blocks)), squeeze=False)
    for b, (tag, yr, m) in enumerate(blocks):
        if only and tag != only:
            continue
        nd = np.array([np.median(v[m]) for v in ndvi])
        br = np.array([np.median(v[m]) for v in bright])
        un = np.array([np.std(v[m]) for v in bright]) / np.maximum(br, 1e-3)
        # no haze over the fields, and no cloud over the block: bright in blue in this pass only (a pale roof or bare
        # soil is bright in the passes around it too)
        bl = np.array([np.median(v[m]) for v in blue])
        near = ndimage.median_filter(bl, 5, mode="nearest")
        ok = (haze < 0.15) & ~((bl > 0.18) & (bl > 1.5 * near))
        season = ok & (f_ndvi > FIELDS_GREEN)
        # first bare: farmland green, block not, and the block does not green up at all in the 400 days after (a late
        # planted field, as in the wet spring of 2019, greens within weeks)
        bare = None
        for i in np.where(season & (nd < BARE))[0]:
            rest = ok & (t > t[i]) & (t <= t[i] + 400)
            if rest.any() and not (nd[rest] > BARE + 0.1).any():
                bare = i
                break
        green = max((i for i in np.where(ok & (nd > GREEN))[0] if bare is None or i < bare), default=None)
        # turns uneven: inside the bracket, first clear pass over twice the unevenness of the block as a field, held for
        # the next two clear passes too
        uneven = None
        if bare is not None and green is not None:
            base = np.median(un[ok & (t <= t[green])])
            inside = [i for i in np.where(ok)[0] if green < i <= bare]
            for j, i in enumerate(inside):
                if all(un[q] > 2 * base for q in inside[j:j + 3]):
                    uneven = i
                    break
        day = lambda i: str(dates[i]) if i is not None else "none"
        cy, cx = (int(v) for v in ndimage.center_of_mass(m))
        # the lidar's word on the block, over the whole patch (not the eroded one): share moved, share unchanged
        whole = ndimage.binary_dilation(m)
        lm, lu = ((truth[whole] == 1).mean(), (truth[whole] == 0).mean()) if truth is not None else (np.nan, np.nan)
        print(f"   {tag:<6} {yr}   {m.sum() / 100:8.1f}   {day(green):>10}   {day(bare):>10}   {day(uneven):>12}   "
              f"{lm:10.0%}, {lu:8.0%}   ({cy}, {cx})")
        out.append({"block": tag, "map_year": yr, "ha": m.sum() / 100, "last_green": day(green), "first_bare": day(bare),
                    "turns_uneven": day(uneven), "lidar_moved": round(float(lm), 3), "lidar_unchanged": round(float(lu), 3),
                    "center": [cy, cx]})

        a = ax[b, 0]
        x = [dates[i] for i in np.where(ok)[0]]
        a.plot(x, f_ndvi[ok], color="#b0b0b0", lw=1, label="farmland that never lit, greenness")
        a.plot(x, nd[ok], color="#1f5fbf", lw=1.3, marker="o", ms=2.5, label="block greenness")
        a.plot(x, np.clip(un[ok], 0, 1), color="#e08a00", lw=1, label="block unevenness")
        for i, style, word in ((green, ":", "last green"), (uneven, "-", "turns uneven"), (bare, "--", "first bare")):
            if i is not None:
                a.axvline(dates[i], color="black", ls=style, lw=1)
                a.text(dates[i], 1.02, f" {word} {dates[i]}", fontsize=7, rotation=20, va="bottom")
        a.axvspan(dt.date(yr - 1, 1, 1), dt.date(yr, 12, 31), color="#d9e6f5", zorder=0)
        a.set_ylim(-0.1, 1); a.set_xlim(dates[0], dates[-1])
        a.set_ylabel(f"{tag}\n{m.sum() / 100:.0f} ha", rotation=0, labelpad=28, va="center")
        if b == 0:
            a.legend(loc="upper left", ncol=3, fontsize=8, frameon=False)

        # pictures across the bracket, one row
        if bare is not None and green is not None:
            lo, hi = green, bare
        else:  # no bracket: the two summers the year map compared
            lo, hi = (int(np.searchsorted(t, dt.date(y, mth, 1).toordinal())) for y, mth in ((yr - 1, 6), (yr, 10)))
        idx = [i for i in np.where(ok)[0] if lo - 1 <= i <= hi + 1]
        if only:
            idx = [i for i in np.where(ok)[0] if span[0] <= t[i] <= span[1]]
        most = 3 * STRIP if only else STRIP
        if len(idx) > most:
            idx = [idx[int(round(v))] for v in np.linspace(0, len(idx) - 1, most)]
        ys, xs = np.where(m)
        pad = 12
        y0, y1, x0, x1 = max(ys.min() - pad, 0), min(ys.max() + pad, n), max(xs.min() - pad, 0), min(xs.max() + pad, n)
        edge = m[y0:y1, x0:x1] ^ ndimage.binary_erosion(m[y0:y1, x0:x1])
        summers.append((tag, ok, edge, (y0, y1, x0, x1)))
        cols = 8
        rows = -(-len(idx) // cols)
        sf, sa = plt.subplots(rows, cols, figsize=(2.3 * cols, 2.3 * rows * (y1 - y0) / (x1 - x0) + 0.5 * rows), squeeze=False)
        for q, s in enumerate(sa.ravel()):
            s.set_xticks([]); s.set_yticks([])
            if q >= len(idx):
                s.axis("off")
                continue
            i = idx[q]
            rgb = np.clip(refl[i, y0:y1, x0:x1, :3] / 0.28, 0, 1) ** 0.8
            rgb[edge] = (0.2, 0.9, 1.0)  # the block's outline, drawn once in a light blue
            s.imshow(rgb, interpolation="nearest")
            mark = " (last green)" if i == green else " (uneven)" if i == uneven else " (first bare)" if i == bare else ""
            s.set_title(f"{dates[i]}{mark}", fontsize=8)
        sf.suptitle(f"{name} block {tag}: first lit {yr} on the year map, {m.sum() / 100:.0f} ha", fontsize=10)
        sf.tight_layout()
        sf.savefig(f"results/block_strip_{name}_{tag}{'_' + '_'.join(sys.argv[3:5]) if only else ''}.png", dpi=80)
        plt.close(sf)
    if only:
        return
    fig.tight_layout()
    fig.savefig(f"results/block_months_{name}.png", dpi=80)
    # every block in one clear midsummer picture a year (the clear pass nearest August 5), lidar height change last
    years = sorted({d.year for d in dates})
    aug = lambda i: abs((dates[i] - dt.date(dates[i].year, 8, 5)).days)
    fig, ax = plt.subplots(len(summers), len(years) + (truth is not None), squeeze=False,
                           figsize=(1.7 * (len(years) + 1), 1.75 * len(summers)))
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    for r, (tag, ok, edge, (y0, y1, x0, x1)) in enumerate(summers):
        ax[r, 0].set_ylabel(tag, rotation=0, labelpad=18, va="center")
        for c, y in enumerate(years):
            near = [i for i in np.where(ok)[0] if dates[i].year == y and aug(i) < 40]
            if not near:
                continue
            i = min(near, key=aug)
            rgb = np.clip(refl[i, y0:y1, x0:x1, :3] / 0.28, 0, 1) ** 0.8
            rgb[edge] = (0.2, 0.9, 1.0)
            ax[r, c].imshow(rgb, interpolation="nearest", aspect="auto")
            ax[r, c].set_title(str(dates[i]), fontsize=7, pad=2)
        if truth is not None:
            im = ax[r, -1].imshow(np.abs(dz[y0:y1, x0:x1]), cmap="cividis", vmin=0, vmax=2, interpolation="nearest", aspect="auto")
            ax[r, -1].contour(edge, levels=[0.5], colors=[(0.2, 0.9, 1.0)], linewidths=0.6)
            ax[r, -1].set_title("lidar height change", fontsize=7, pad=2)
    fig.tight_layout()
    if truth is not None:
        fig.colorbar(im, ax=ax, fraction=0.012, pad=0.01, label="height change between the two flights, m (2 or more at the top)")
    fig.savefig(f"results/block_summers_{name}.png", dpi=80)
    json.dump(out, open(f"data/sites/{name}/block_months.json", "w"), indent=1)


if __name__ == "__main__":
    main()
