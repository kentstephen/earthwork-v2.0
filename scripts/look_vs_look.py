"""Can one look, or a few, find digging when the before side is made the same way?

few_looks.py scored a few-period after-embedding against a full-year published before-embedding, and one or two
periods lit every pixel: the two sides were not the same kind of embedding. Here both sides are made by us from the
same periods of their year (same count, same season): July of the before-year against July of the after-year, and
so on. Scored against the lidar labels. All three sensors.

Needs the inputs of both years on disk: data/sites/truth-<site>/<year>.npz and <year>_landsat_l1.npz.
Run: uv run python scripts/look_vs_look.py <site> [<site> ...]
"""
import json
import sys

import numpy as np
import torch
from olmoearth_pretrain.model_loader import load_model_from_path
from sklearn.metrics import average_precision_score

import local_attention
from embed import deq, embed, quantize, sample_of
from score import CUT
from score import score as dig

USE = ("sentinel2_l2a", "sentinel1", "landsat")
SENSORS = ("s2", "s1", "landsat")
# kept periods, counted from the first of the twelve; the same ones on both sides
VARIANTS = ([("all 12", list(range(12))), ("last 6", list(range(6, 12))), ("last 3", [9, 10, 11]),
             ("3 spread (3rd, 7th, 11th)", [2, 6, 10]), ("2 in summer (7th, 8th)", [6, 7])]
            + [(f"1 look, period {i + 1}", [i]) for i in range(12)])


def load(site, year):
    d = dict(np.load(f"data/sites/truth-{site}/{year}.npz"))
    d.update(np.load(f"data/sites/truth-{site}/{year}_landsat_l1.npz"))
    return d, json.loads(str(d["meta"]))["periods"]


def main():
    dev = "mps"
    local_attention.install()
    enc = load_model_from_path("data/weights/olmoearth-v1_3-base").encoder.to(dev).eval()
    peak = 0.0
    for site in sys.argv[1:]:
        t = np.load(f"data/sites/truth-{site}/truth.npz")
        yb, ya = json.loads(str(t["meta"]))["years"]
        sides = [load(site, yb), load(site, ya)]
        y = t["y"]
        inner = np.zeros(y.shape, bool)
        inner[32:-32, 32:-32] = True
        m = inner & (y >= 0)
        print(f"== {site}: {yb} -> {ya}; inner pixels moved {int((y[inner] == 1).sum())}, "
              f"unchanged {int((y[inner] == 0).sum())}", flush=True)
        for name, (d, _) in zip(("before", "after"), sides):
            print(f"   {name} periods with data: " + ", ".join(f"{k} {int(d[k + '_ok'].sum())}" for k in SENSORS))

        def line(label, before, after):
            s, _ = dig(before, after)
            ap = average_precision_score(y[m], s[m]) if (y[m] == 1).sum() > 50 else float("nan")
            lit = s > CUT
            print(f"{label:<44} AP {ap:.3f}  moved found {lit[inner & (y == 1)].mean():6.1%}  unchanged lit "
                  f"{lit[inner & (y == 0)].mean():6.2%} ({int(lit[inner & (y == 0)].sum())} px)  "
                  f"all lit {lit[inner].mean():6.1%}", flush=True)

        line("published full year, both sides", deq(t["pub_b"]), deq(t["pub_a"]))
        for label, keep in VARIANTS:
            # only the sensors that have data in these periods on both sides, so the two embeddings are the same kind
            both = [k for k in SENSORS if all(d[k + "_ok"][keep].any() for d, _ in sides)]
            dates = f" [{sides[0][1][keep[0]]} | {sides[1][1][keep[0]]}]"
            if "s2" not in both:
                print(f"{label + dates:<44} skipped, no Sentinel-2 on one side", flush=True)
                continue
            use = tuple(u for u, k in zip(USE, SENSORS) if k in both)
            embs = []
            for d, periods in sides:
                sub = dict(d)
                for k in SENSORS:
                    sub[k], sub[k + "_ok"] = d[k][:, :, keep], d[k + "_ok"][keep]
                embs.append(deq(quantize(embed(enc, sample_of(sub, [periods[i] for i in keep], "start", dev, use)))))
                peak = max(peak, torch.mps.driver_allocated_memory() / 1e9)
                torch.mps.empty_cache()
            line(label + dates + ("" if len(both) == 3 else " " + "+".join(both)), *embs)
        print(f"mps peak so far {peak:.1f} GB", flush=True)
    print("== all done", flush=True)


if __name__ == "__main__":
    main()
