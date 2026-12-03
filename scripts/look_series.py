"""Can a series of single looks say WHEN ground was dug?

At a site with a published-scene year on disk (<before>) and our own later year (<after>, twelve 30-day periods),
every period is embedded on its own and the digging score is taken three ways for each period of the later year:
  same season  the period about a year earlier (season cancels)
  month before the period just before it (most direct for timing, season shifts)
  first look   the first period of the later year (a fixed start)
Only the sensors present on both sides of a pair are used. Prints the lit share of the inner square and of the
center 160 m, and saves the score maps to data/sites/<name>/look_series.npz.

Run: uv run python scripts/look_series.py <name> <before tag> <after tag>      e.g. suzhou 2025 2026p
"""
import datetime as dt
import json
import sys

import numpy as np
import torch
from olmoearth_pretrain.model_loader import load_model_from_path

import local_attention
from embed import deq, embed, quantize, sample_of
from score import CUT
from score import score as dig

USE = ("sentinel2_l2a", "sentinel1", "landsat")
SENSORS = ("s2", "s1", "landsat")


def main():
    name, tb, ta = sys.argv[1:4]
    dev = "mps"
    local_attention.install()
    enc = load_model_from_path("data/weights/olmoearth-v1_3-base").encoder.to(dev).eval()
    data = {}
    for tag in (tb, ta):
        d = dict(np.load(f"data/sites/{name}/{tag}.npz"))
        d.update(np.load(f"data/sites/{name}/{tag}_landsat_l1.npz"))
        data[tag] = d, json.loads(str(d["meta"]))["periods"]
    cache, peak = {}, 0.0

    def one(tag, i, both):
        """Embedding of one period from the sensors in `both`."""
        key = (tag, i, both)
        if key not in cache:
            d, periods = data[tag]
            sub = dict(d)
            for k in SENSORS:
                sub[k], sub[k + "_ok"] = d[k][:, :, [i]], d[k + "_ok"][[i]]
            use = tuple(u for u, k in zip(USE, SENSORS) if k in both)
            cache[key] = deq(quantize(embed(enc, sample_of(sub, [periods[i]], "start", dev, use))))
            nonlocal peak
            peak = max(peak, torch.mps.driver_allocated_memory() / 1e9)
            torch.mps.empty_cache()
        return cache[key]

    n = data[ta][0]["s2"].shape[0]
    inner = np.zeros((n, n), bool)
    inner[32:-32, 32:-32] = True
    c = slice(n // 2 - 8, n // 2 + 8)
    maps = {}

    def pair(kind, b, a):
        """b, a: (tag, period index). One printed cell and one saved map."""
        both = tuple(k for k in SENSORS if data[b[0]][0][k + "_ok"][b[1]] and data[a[0]][0][k + "_ok"][a[1]])
        if "s2" not in both:
            return f"{'no S2':>22}"
        s, _ = dig(one(*b, both), one(*a, both))
        maps[f"{kind}_{data[a[0]][1][a[1]]}"] = s.astype(np.float16)
        note = "" if len(both) == 3 else "*"
        return f"{data[b[0]][1][b[1]]} {(s[inner] > CUT).mean():5.0%} {(s[c, c] > CUT).mean():5.0%}{note}"

    pb, pa = data[tb][1], data[ta][1]
    days = [dt.date.fromisoformat(p) for p in pb]
    print(f"== {name}: single looks of {ta}; each cell: before-look date, inner lit, center lit (* = a sensor missing)")
    print(f"{'look':<11} {'same season':<23} {'month before':<23} {'first look':<23}", flush=True)
    for i, p in enumerate(pa):
        target = dt.date.fromisoformat(p) - dt.timedelta(days=365)
        j = min(range(len(days)), key=lambda k: abs((days[k] - target).days))
        season = pair("season", (tb, j), (ta, i)) if abs((days[j] - target).days) <= 15 else f"{'no look a year back':>22}"
        prev = pair("prev", (ta, i - 1), (ta, i)) if i else f"{'':>22}"
        first = pair("first", (ta, 0), (ta, i)) if i else f"{'':>22}"
        print(f"{p:<11} {season:<23} {prev:<23} {first:<23}", flush=True)
    # the two tags share a month when the later year starts where the earlier one ends: a no-change check
    j = min(range(len(days)), key=lambda k: abs((days[k] - dt.date.fromisoformat(pa[0])).days))
    if abs((days[j] - dt.date.fromisoformat(pa[0])).days) <= 15:
        print(f"same month made two ways ({pb[j]} from {tb}, {pa[0]} from {ta}): {pair('null', (tb, j), (ta, 0))}")
    np.savez_compressed(f"data/sites/{name}/look_series.npz", **maps)
    print(f"mps peak {peak:.1f} GB\n== series done", flush=True)


if __name__ == "__main__":
    main()
