"""Periods shorter than 30 days: does the per-period read still work?

The model was trained on twelve 30-day periods. Here it is handed twelve shorter ones (inputs.py with period_days,
tags like 2026d10) and the pooler reads them one at a time, as in month_read.py. Two things are printed:

1. A planted change with a known date, as in month_sharp.py, at this step: the center 320 m of one period (and then
   of that period and all later ones) replaced with the first period's imagery. Says whether a period is still
   resolved.
2. The real thing: each period of the later year against the same days of the earlier year, at the pixels the yearly
   digging model lights (from month_squeeze.npz) and at the rest. A period where the two years do not have the same
   sensors is marked, since the vectors then differ for that reason too.

Nothing is written to disk.

Run: uv run python scripts/month_fine.py <name> <earlier tag> <later tag>      e.g. suzhou 2025d10 2026d10
"""
import os
import sys
import time

import numpy as np
from olmoearth_pretrain.model_loader import load_model_from_path

import local_attention
import month_read as mr
from month_sharp import planted, read

AT = int(os.environ.get("AT", 6))


def main():
    name, tag_a, tag_b = sys.argv[1:4]
    local_attention.install()
    enc = load_model_from_path("data/weights/olmoearth-v1_3-base").encoder.to("mps").eval()
    core = np.zeros((128, 128), bool)
    core[56:72, 56:72] = True
    t0 = time.time()
    sub_a, per_a, _ = mr.load(name, tag_a)
    sub_b, per_b, _ = mr.load(name, tag_b)
    has = lambda s: ["".join(k[0] if s[k + "_ok"][p] else "." for k in ("s2", "s1", "landsat")) for p in range(12)]
    row = lambda label, vals: print(f"   {label:<16}" + " ".join(f"{v:>6}" for v in vals), flush=True)
    f3 = lambda v: f"{v:.3f}"

    ya, ma = read(enc, sub_a, per_a)
    print(f"== {name} {tag_a}: periods of {(np.datetime64(per_a[1]) - np.datetime64(per_a[0])).astype(int)} days")
    row("period", [p[5:] for p in per_a])
    row("sensors", has(sub_a))
    row("from the next", [f3(mr.dist(ma[p], ma[p + 1])[core].mean()) for p in range(11)])
    row("from the first", [f3(mr.dist(ma[p], ma[0])[core].mean()) for p in range(12)])
    for label, which in (("one period", [AT]), ("from then on", list(range(AT, 12)))):
        _, m1 = read(enc, planted(sub_a, which), per_a)
        print(f"   planted, {label}; {time.time() - t0:.0f} s")
        row("  planted", ["yes" if p in which else "" for p in range(12)])
        row("  in patch", [f3(mr.dist(ma[p], m1[p])[core].mean()) for p in range(12)])

    yb, mb = read(enc, sub_b, per_b)
    z = np.load(f"data/sites/{name}/month_squeeze.npz")
    lit, rest = z["lit"], z["inner"] & ~z["lit"]
    d = np.stack([mr.dist(ma[p], mb[p]) for p in range(12)])
    sa, sb = has(sub_a), has(sub_b)
    print(f"== {name} {tag_b} against {tag_a}, same days a year apart; lit {lit.sum()} pixels, rest {rest.sum()}")
    row("period", [p[5:] for p in per_b])
    row("sensors differ", ["yes" if a != b else "" for a, b in zip(sa, sb)])
    row("lit", [f3(np.median(d[p][lit])) for p in range(12)])
    row("rest", [f3(np.median(d[p][rest])) for p in range(12)])
    row("lit minus rest", [f"{np.median(d[p][lit]) - np.median(d[p][rest]):+.3f}" for p in range(12)])
    print(f"== month fine done; {time.time() - t0:.0f} s, mps peak {mr.PEAK[0]:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
