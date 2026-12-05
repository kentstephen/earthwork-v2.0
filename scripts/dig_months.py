"""The month the ground opens, pixel by pixel, for every pixel the year map lights.

The where and the year come from the published yearly embeddings (area_years.py: the first year a pixel lights).
The month comes from every clear Sentinel-2 pass (all_passes.py). For one pixel:
  1. greenness (NDVI) in each pass, with cloud, shadow, cirrus and snow taken out by the scene's own mask;
  2. divided by the greenness, in the same pass, of ground that never lit and stays green in summer, so the
     seasons cancel: a vegetated pixel sits near 1 all year, cleared ground near 0.3;
  3. over the passes of the lit year and the year before it, the pass where the mean of the year before the pass
     minus the mean of the year after it is largest. That pass's date is the dig date.
A pixel whose largest drop is under MIN_DROP (ground that was not green before, such as a parking lot built over)
gets no month and keeps only its year.

Run: uv run python scripts/dig_months.py <name>
Reads data/sites/<name>/area_years.npz, passes_<year>.npz, and now_<tag>.npz where box_now.py has scored a year
of our own past the published ones (its lit pixels join the map with that year). Writes data/sites/<name>/dig_months.npz:
  day [n, n] int32   the dig date as a day number (datetime.date.toordinal), 0 where the pixel never lit
  drop [n, n]        the size of the fall in relative greenness
  sure [n, n] bool   drop of MIN_DROP or more
  first [n, n]       the first-lit year, as in area_years.npz
CPU, about a minute, under 2 GB of memory (passes are read one year at a time, lit pixels only).
"""
import datetime as dt
import glob
import os
import sys

import numpy as np

MIN_DROP = 0.25   # smallest fall in relative greenness that counts as the ground opening
SPAN = 365        # days averaged on each side of a pass
MIN_LOOKS = 3     # fewest clear looks on each side
MASKED = (0, 1, 3, 9, 10, 11)  # scene mask classes left out: no data, defective, shadow, thick cloud, cirrus, snow


def series(name, first):
    """(relative greenness [T, P] with nan where masked, day numbers [T]) for the P lit pixels."""
    lit = first > 0
    rel, days, ref_mask = [], [], None
    files = sorted(glob.glob(f"data/sites/{name}/passes_*.npz"))
    # ground to compare with: never lit, and green in the clear passes of the first summer on disk
    for f in files:
        d = np.load(f)
        r0, c0, n = (int(v) for v in d["crop"])
        if (r0, c0, n) != (0, 0, first.shape[0]):
            raise SystemExit("dig_months.py needs passes over the whole square (all_passes.py with no crop)")
        img = d["img"].astype(np.float32)
        ndvi = (img[..., 3] - img[..., 0]) / (img[..., 3] + img[..., 0] + 1e-6)
        ok = ~np.isin(d["scl"], MASKED) if "scl" in d else np.ones(ndvi.shape, bool)
        ndvi[~ok] = np.nan
        dates = [dt.date.fromisoformat(str(s)) for s in d["dates"]]
        if ref_mask is None:
            summer = [i for i, q in enumerate(dates) if 6 <= q.month <= 8] or list(range(len(dates)))
            with np.errstate(all="ignore"):
                ref_mask = ~lit & (np.nanmedian(ndvi[summer], 0) > 0.7)
        with np.errstate(all="ignore"):
            ref = np.nanmedian(ndvi[:, ref_mask], 1)
        # a pass that is bright all over is cloud the scene mask missed (2025-10-14 at Ashburn is called bare soil)
        keep = np.isfinite(ref) & (d["snow"] < 0.05) & (np.median(img[..., 2], (1, 2)) < 2500)
        rel.append(np.clip(ndvi[keep][:, lit] / np.maximum(ref[keep, None], 0.2), 0, 1.5))
        days += [q.toordinal() for q, k in zip(dates, keep) if k]
    return np.concatenate(rel), np.array(days)


def date_pixels(name):
    first = np.load(f"data/sites/{name}/area_years.npz")["first"].copy()
    published = int(first[first > 0].min())  # the first year the published pairs can light
    ours_early = set()  # years of our own that come before the published ones: both sides of the pair are ours
    for f in sorted(glob.glob(f"data/sites/{name}/now_*.npz")):  # our own years outside the published ones (box_now.py)
        y = int(os.path.basename(f)[4:8])
        if y < published:
            ours_early.add(y)
        first[((first == 0) | (first > y)) & np.load(f)["lit"]] = y  # the earliest year a pixel lit is kept
    lit = first > 0
    rel, t = series(name, first)
    year = first[lit]
    seen = np.isfinite(rel)
    cs = np.concatenate([np.zeros((1, rel.shape[1])), np.cumsum(np.where(seen, rel, 0), 0)])
    cn = np.concatenate([np.zeros((1, rel.shape[1])), np.cumsum(seen, 0)])
    best = np.full(rel.shape[1], -np.inf)
    at = np.zeros(rel.shape[1], int)
    for k in range(1, len(t)):
        y = dt.date.fromordinal(int(t[k])).year
        cand = (year == y) | (year == y + 1)  # passes of the lit year and the year before it
        # an early pair of our own runs August to July twice over, so its before year starts two calendar years back
        cand |= (year == y + 2) & np.isin(year, list(ours_early))
        if not cand.any():
            continue
        i0, i1 = np.searchsorted(t, t[k] - SPAN), np.searchsorted(t, t[k] + SPAN)
        nb, na = cn[k] - cn[i0], cn[i1] - cn[k]
        with np.errstate(all="ignore"):
            fall = (cs[k] - cs[i0]) / nb - (cs[i1] - cs[k]) / na
        fall[~(cand & seen[k] & (nb >= MIN_LOOKS) & (na >= MIN_LOOKS))] = -np.inf
        better = fall > best
        best[better], at[better] = fall[better], k
    sure = best >= MIN_DROP
    n = first.shape[0]
    day, drop, ok = np.zeros((n, n), np.int32), np.zeros((n, n), np.float32), np.zeros((n, n), bool)
    # with no month, the pixel sits at the middle of its year
    day[lit] = np.where(sure, t[at], [dt.date(int(y), 7, 1).toordinal() for y in year])
    drop[lit], ok[lit] = np.where(np.isfinite(best), best, 0), sure
    np.savez_compressed(f"data/sites/{name}/dig_months.npz", day=day, drop=drop, sure=ok, first=first)
    print(f"== {name}: {len(t)} passes, {dt.date.fromordinal(int(t[0]))} to {dt.date.fromordinal(int(t[-1]))}; "
          f"{lit.sum()} lit pixels, a month for {sure.mean():.0%} of them")
    for y in sorted(set(year.tolist())):
        m = year == y
        months = np.bincount([dt.date.fromordinal(int(v)).month for v in t[at][m & sure]], minlength=13)[1:]
        in_year = np.mean([dt.date.fromordinal(int(v)).year == y for v in t[at][m & sure]]) if (m & sure).any() else 0
        print(f"   {y}: {m.sum():6d} px, month for {sure[m].mean():4.0%}, dated inside the map year {in_year:4.0%}, "
              f"by month {' '.join(f'{v:4d}' for v in months)}")
    return day, drop, ok, first


if __name__ == "__main__":
    date_pixels(sys.argv[1])
