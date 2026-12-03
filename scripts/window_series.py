"""A short window stepped through a year: when does the digging score switch on?

Single looks did not date digging (look_series.py), but a few periods against the same periods of an earlier year
work nearly as well as a full year (look_vs_look.py). Here a window of W 30-day periods (default 3) is stepped one
period at a time through our own later year. Each window is embedded and scored against the window of the same
season in an earlier year, made the same way from the same sensors.

Prints the lit share of the inner square and of the center 160 m for each window, and saves the score maps to
data/sites/<name>/window_series_<W>.npz.

With "match" as the last argument a sensor counts in a period only when both sides have it there, so the two
embeddings are made from the same sensors period by period (a sensor missing for one period on one side otherwise
lights the whole square). Those maps go to window_series_<W>_match.npz.

Run: uv run python scripts/window_series.py <name> <before tag> <after tag> [W] [match]      e.g. suzhou 2025 2026p 3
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


def season_gap(a, b):
    """Days between two dates with the year ignored."""
    d = abs(a.timetuple().tm_yday - b.timetuple().tm_yday)
    return min(d, 365 - d)


def main():
    name, tb, ta = sys.argv[1:4]
    w = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    match = sys.argv[5:] == ["match"]
    dev = "mps"
    local_attention.install()
    enc = load_model_from_path("data/weights/olmoearth-v1_3-base").encoder.to(dev).eval()
    data = {}
    for tag in (tb, ta):
        d = dict(np.load(f"data/sites/{name}/{tag}.npz"))
        d.update(np.load(f"data/sites/{name}/{tag}_landsat_l1.npz"))
        data[tag] = d, json.loads(str(d["meta"]))["periods"]
    (db, pb), (da, pa) = data[tb], data[ta]
    days_b = [dt.date.fromisoformat(p) for p in pb]
    n = da["s2"].shape[0]
    inner = np.zeros((n, n), bool)
    inner[32:-32, 32:-32] = True
    c = slice(n // 2 - 8, n // 2 + 8)
    maps, peak = {}, 0.0

    def window(d, periods, keep, use, ok):
        sub = dict(d)
        for k in SENSORS:
            sub[k], sub[k + "_ok"] = d[k][:, :, keep], ok[k]
        return deq(quantize(embed(enc, sample_of(sub, [periods[i] for i in keep], "start", dev, use))))

    print(f"== {name}: windows of {w} periods of {ta} against the same season of {tb}" + (", sensors matched" if match else ""))
    print(f"{'window ends':<12} {'against':<24} {'inner lit':>9} {'center lit':>10}  sensors", flush=True)
    for end in range(w - 1, len(pa)):
        keep_a = list(range(end - w + 1, end + 1))
        keep_b = [min(range(len(pb)), key=lambda k: season_gap(days_b[k], dt.date.fromisoformat(pa[i]))) for i in keep_a]
        gap = max(season_gap(days_b[j], dt.date.fromisoformat(pa[i])) for i, j in zip(keep_a, keep_b))
        if gap > 15 or keep_b != sorted(set(keep_b)):
            print(f"{pa[end]:<12} no matching window in {tb}", flush=True)
            continue
        # only the sensors with data in the window on both sides, so the two embeddings are the same kind
        ok_a, ok_b = ({k: d[k + "_ok"][keep] for k in SENSORS} for d, keep in ((da, keep_a), (db, keep_b)))
        if match:
            ok_a = ok_b = {k: ok_a[k] & ok_b[k] for k in SENSORS}
        both = [k for k in SENSORS if ok_a[k].any() and ok_b[k].any()]
        if "s2" not in both:
            print(f"{pa[end]:<12} no Sentinel-2 on one side", flush=True)
            continue
        use = tuple(u for u, k in zip(USE, SENSORS) if k in both)
        s, _ = dig(window(db, pb, keep_b, use, ok_b), window(da, pa, keep_a, use, ok_a))
        peak = max(peak, torch.mps.driver_allocated_memory() / 1e9)
        torch.mps.empty_cache()
        maps[pa[end]] = s.astype(np.float16)
        s2 = "periods per sensor " + " ".join(f"{int(ok_b[k].sum())}|{int(ok_a[k].sum())}" for k in both)
        print(f"{pa[end]:<12} {pb[keep_b[0]] + ' to ' + pb[keep_b[-1]]:<24} {(s[inner] > CUT).mean():9.1%} "
              f"{(s[c, c] > CUT).mean():10.0%}  {'+'.join(both)}, {s2}", flush=True)
    np.savez_compressed(f"data/sites/{name}/window_series_{w}{'_match' if match else ''}.npz", **maps)
    print(f"mps peak {peak:.1f} GB\n== windows done", flush=True)


if __name__ == "__main__":
    main()
