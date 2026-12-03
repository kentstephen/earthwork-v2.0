"""A short window of our own later year against the published full-year embedding of an earlier year.

window_series.py scores a short window against the same short window of an earlier year, both made here; with only
a few periods on each side one odd period on either side decides the result. Here only the after side is short:
a window of W 30-day periods (default 3) is stepped through our own later year and each window is scored against
the published embedding of the latest earlier year, which rests on a full year of all three sensors.

Prints the lit share of the inner square and of the center 160 m for each window, with our own full-year embedding
against the same published year as the line to compare with. Saves the score maps to
data/sites/<name>/window_vs_year_<W>.npz.

Run: uv run python scripts/window_vs_year.py <name> <after tag> [W]      e.g. suzhou 2026p 3
"""
import json
import os
import sys

import numpy as np
import torch
from olmoearth_pretrain.model_loader import load_model_from_path

import local_attention
from embed import deq, embed, quantize, sample_of
from score import CUT, ours_of
from score import score as dig

USE = ("sentinel2_l2a", "sentinel1", "landsat")
SENSORS = ("s2", "s1", "landsat")


def main():
    name, ta = sys.argv[1:3]
    w = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    dev = "mps"
    d = dict(np.load(f"data/sites/{name}/{ta}.npz"))
    d.update(np.load(f"data/sites/{name}/{ta}_landsat_l1.npz"))
    periods = json.loads(str(d["meta"]))["periods"]
    yb = max(int(k[4:]) for k in d if k.startswith("pub_") and int(k[4:]) < int(ta[:4]))
    before = deq(d[f"pub_{yb}"])
    n = d["s2"].shape[0]
    inner = np.zeros((n, n), bool)
    inner[32:-32, 32:-32] = True
    c = slice(n // 2 - 8, n // 2 + 8)
    lit = lambda s: f"{(s[inner] > CUT).mean():9.1%} {(s[c, c] > CUT).mean():10.0%}"

    print(f"== {name}: windows of {w} periods of {ta} against published {yb}")
    print(f"{'window ends':<12} {'inner lit':>9} {'center lit':>10}  sensors (periods with data)", flush=True)
    if os.path.exists(f"data/sites/{name}/{ta}_emb.npz"):
        print(f"{'full year':<12} {lit(dig(before, ours_of(name, ta))[0])}", flush=True)
    local_attention.install()
    enc = load_model_from_path("data/weights/olmoearth-v1_3-base").encoder.to(dev).eval()
    maps, peak = {}, 0.0
    for end in range(w - 1, len(periods)):
        keep = list(range(end - w + 1, end + 1))
        have = [k for k in SENSORS if d[k + "_ok"][keep].any()]
        if "s2" not in have:
            print(f"{periods[end]:<12} no Sentinel-2 in the window", flush=True)
            continue
        sub = dict(d)
        for k in SENSORS:
            sub[k], sub[k + "_ok"] = d[k][:, :, keep], d[k + "_ok"][keep]
        use = tuple(u for u, k in zip(USE, SENSORS) if k in have)
        s, _ = dig(before, deq(quantize(embed(enc, sample_of(sub, [periods[i] for i in keep], "start", dev, use)))))
        peak = max(peak, torch.mps.driver_allocated_memory() / 1e9)
        torch.mps.empty_cache()
        maps[periods[end]] = s.astype(np.float16)
        print(f"{periods[end]:<12} {lit(s)}  " + " ".join(f"{k} {int(d[k + '_ok'][keep].sum())}" for k in have), flush=True)
    np.savez_compressed(f"data/sites/{name}/window_vs_year_{w}.npz", **maps)
    print(f"mps peak {peak:.1f} GB\n== windows done", flush=True)


if __name__ == "__main__":
    main()
