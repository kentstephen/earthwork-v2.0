"""Where from the yearly embedding, when from the raw pictures.

Where: the pixels the yearly digging model lights between the published 2025 embedding and our own 2026 one
(scores.npz, written by score.py). When: each such pixel is followed through the 30-day Sentinel-2 mosaics of 2026
and compared with the same season of 2025. Its start is the first period where greenness (NDVI) sits DROP or more
below the year before in that period and in the next clear one. A period is skipped at a pixel when either year is
brighter than BRIGHT in blue there (cloud).

Prints, per period, the median NDVI of lit pixels in both years, and how many lit pixels start in each period; the
same count on pixels that are not lit shows how often the rule fires on ground the yearly model calls unchanged.

Run: uv run python scripts/when_series.py <name> [<name> ...]
"""
import json
import sys

import numpy as np
from olmoearth_pretrain.data.constants import Modality

from score import CUT

BANDS = list(Modality.SENTINEL2_L2A.band_order)
BLUE, RED, NIR = (BANDS.index(b) for b in ("B02", "B04", "B08"))
DROP, BRIGHT = 0.2, 2000


def ndvi(x):
    x = x.astype(np.float32)
    return (x[..., NIR] - x[..., RED]) / np.maximum(x[..., NIR] + x[..., RED], 1e-6)


def main():
    for name in sys.argv[1:]:
        b, a = (np.load(f"data/sites/{name}/{t}.npz") for t in ("2025", "2026p"))
        periods = json.loads(str(a["meta"]))["periods"]
        n = a["s2"].shape[0]
        s = np.load(f"data/sites/{name}/scores.npz")["published_2025_->_ours_2026p"].astype(np.float32)
        inner = np.zeros((n, n), bool)
        inner[32:-32, 32:-32] = True
        lit, rest = inner & (s > CUT), inner & (s <= CUT)
        # period j of 2026p (j from 1) is the season of period j - 1 of 2025
        js = list(range(1, 12))
        na, nb = ndvi(a["s2"][:, :, js]), ndvi(b["s2"][:, :, [j - 1 for j in js]])
        clear = ((a["s2"][:, :, js, BLUE] <= BRIGHT) & (b["s2"][:, :, [j - 1 for j in js], BLUE] <= BRIGHT)
                 & a["s2_ok"][js] & b["s2_ok"][[j - 1 for j in js]])
        low = (nb - na >= DROP) & clear
        start = np.full((n, n), -1)
        for i in range(n):
            for k in range(n):
                idx = np.flatnonzero(clear[i, k])
                for p, q in zip(idx, idx[1:]):
                    if low[i, k, p] and low[i, k, q]:
                        start[i, k] = p
                        break
        print(f"== {name}: {int(lit.sum())} lit pixels, {int(rest.sum())} not lit (inner square)")
        print(f"{'period':<11} {'NDVI 2025':>9} {'NDVI 2026':>9} {'clear':>6} {'lit start here':>15} {'not lit start here':>19}")
        with np.errstate(all="ignore"):
            for p, j in enumerate(js):
                m = lit & clear[:, :, p]
                med = lambda v: f"{np.median(v[:, :, p][m]):9.2f}" if m.any() else f"{'':>9}"
                print(f"{periods[j]:<11} {med(nb)} {med(na)} {clear[:, :, p][lit].mean() if lit.any() else 0:6.0%} "
                      f"{(start[lit] == p).mean() if lit.any() else 0:15.1%} {(start[rest] == p).mean():19.1%}")
        print(f"{'no start':<11} {'':>9} {'':>9} {'':>6} {(start[lit] == -1).mean() if lit.any() else 0:15.1%} "
              f"{(start[rest] == -1).mean():19.1%}")
        np.save(f"data/sites/{name}/when_start.npy", start.astype(np.int8))


if __name__ == "__main__":
    main()
