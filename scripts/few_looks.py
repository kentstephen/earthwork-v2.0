"""Does the digging score survive when the after-embedding is made from a few looks instead of twelve months?

For a lidar square whose inputs are on disk, the after-year embedding is remade from a subset of the twelve 30-day
periods (all three sensors, time axis cut down to the kept periods) and scored against the lidar labels, with the
published before-year embedding as the before side.

Run: uv run python scripts/few_looks.py <site> [<site> ...]      (site as in data/sites/truth-<site>)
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
# kept periods, counted from the first of the twelve
VARIANTS = [("all 12 periods", list(range(12))), ("last 6", list(range(6, 12))), ("last 3", [9, 10, 11]),
            ("last 1 (latest)", [11]), ("1 in summer (7th)", [6]), ("2 in summer (7th, 8th)", [6, 7])]


def main():
    dev = "mps"
    local_attention.install()
    enc = load_model_from_path("data/weights/olmoearth-v1_3-base").encoder.to(dev).eval()
    for site in sys.argv[1:]:
        t = np.load(f"data/sites/truth-{site}/truth.npz")
        meta = json.loads(str(t["meta"]))
        tag = str(meta["years"][1])
        d = dict(np.load(f"data/sites/truth-{site}/{tag}.npz"))
        d.update(np.load(f"data/sites/truth-{site}/{tag}_landsat_l1.npz"))
        periods = json.loads(str(d["meta"]))["periods"]
        y = t["y"]
        inner = np.zeros(y.shape, bool)
        inner[32:-32, 32:-32] = True
        m = inner & (y >= 0)
        before = deq(t["pub_b"])
        print(f"== {site}: embeddings {meta['years'][0]} -> {tag}; inner pixels moved {int((y[inner] == 1).sum())}, "
              f"unchanged {int((y[inner] == 0).sum())}", flush=True)

        def line(label, after):
            s, _ = dig(before, after)
            ap = average_precision_score(y[m], s[m]) if (y[m] == 1).sum() > 50 else float("nan")
            lit = s > CUT
            print(f"{label:<26} AP {ap:.3f}  moved found {lit[inner & (y == 1)].mean():6.1%}  unchanged lit "
                  f"{lit[inner & (y == 0)].mean():6.2%} ({int(lit[inner & (y == 0)].sum())} px)  all lit {lit[inner].mean():6.1%}",
                  flush=True)

        line("published (official)", deq(t["pub_a"]))
        for label, keep in VARIANTS:
            sub = dict(d)
            for k in ("s2", "s1", "landsat"):
                sub[k], sub[k + "_ok"] = d[k][:, :, keep], d[k + "_ok"][keep]
            if not (sub["s2_ok"].any() and sub["s1_ok"].any() and sub["landsat_ok"].any()):
                print(f"{label:<26} a sensor has no data in these periods, skipped")
                continue
            e = embed(enc, sample_of(sub, [periods[i] for i in keep], "start", dev, USE))
            line(label + f" [{periods[keep[0]]}]", deq(quantize(e)))
            torch.mps.empty_cache()
        print(f"mps peak {torch.mps.driver_allocated_memory() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
