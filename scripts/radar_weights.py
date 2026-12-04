"""Radar through the weights: embeddings made from Sentinel-1 alone, ours against ours.

The published embeddings need Sentinel-2, Sentinel-1 and Landsat together, so a radar-only embedding cannot be held
against them. Here both sides are made by us from Sentinel-1 alone, from the same periods of an earlier and a later
year (same count, same season), and the two are compared. Radar has no cloud.

A period Sentinel-1 lacks on either side is left out of both sides. The score is how far the embedding moved
(1 - cosine over all 128 dimensions). The yearly digging model was fitted on three-sensor embeddings, so it is not
the judge here; its share lit is printed only for reference.

Scoring: on the two lidar squares, the ranking of moved over unchanged ground, and the share of moved ground found
at the cut that lights 5% of that square's unchanged ground. For the other squares the cut is the mean of the two
lidar squares' cuts for the same choice of periods.

Uses the one Sentinel-1 scene per period already on disk; no download. The two lidar squares run whole (2.56 km),
the others as their center 1.28 km.
Run: uv run python scripts/radar_weights.py            (SMOKE=1: one square, three choices of periods)
Writes results/radar_weights.csv.
"""
import csv
import json
import os
import time

import numpy as np
import torch
from olmoearth_pretrain.model_loader import load_model_from_path
from olmoearth_pretrain.nn.searchlight import SearchlightSettings

import local_attention
from context_looks import auc
from embed import sample_of
from score import CUT, unit
from score import score as dig

EDGE = 32
PAIRS = [("truth-fishers-in", "2017", "2023"), ("truth-four-corners-fl", "2018", "2024"),
         ("truth-fishers-in-quiet", "2017", "2023"), ("truth-fishers-in-quiet", "2023", "2026p"),
         ("truth-four-corners-fl-quiet", "2018", "2024"), ("truth-four-corners-fl-quiet", "2024", "2026p"),
         ("suzhou", "2025", "2026p"), ("farm-fresno", "2025", "2026p"), ("farm-iowa", "2025", "2026p"),
         ("kolwezi", "2025", "2026p")]
LIDAR = ("truth-fishers-in", "truth-four-corners-fl")
# kept periods, counted from the first of the twelve; the same ones on both sides
VARIANTS = ([("12", "all 12", list(range(12))), ("6", "last 6", list(range(6, 12)))]
            + [("4", f"periods {i + 1} to {i + 4}", list(range(i, i + 4))) for i in (0, 4, 8)]
            + [("3", f"periods {i + 1} to {i + 3}", list(range(i, i + 3))) for i in (0, 3, 6, 9)]
            + [("1", f"period {i + 1}", [i]) for i in (0, 3, 6, 9)])


def embed_s1(enc, sub, periods):
    """[H, W, 128] from Sentinel-1 alone. A square over 128 px runs as 128 px crops stepped 64 px, each pixel taken
    from the crop it sits deepest in (the package's own tiling reads its size from Sentinel-2)."""
    def run(d):
        with torch.no_grad():
            out = enc(sample_of(d, periods, "start", "mps", ("sentinel1",)), patch_size=2, input_res=10,
                      location_query_patch_size=1, searchlight=SearchlightSettings())
        return out["student_location_tokens"][0].float().cpu().numpy()

    n = sub["s1"].shape[0]
    if n <= 128:
        return run(sub)
    offs = list(range(0, n - 128 + 1, 64))
    lo = [0] + [o + 32 for o in offs[1:]]
    hi = lo[1:] + [n]
    out = None
    for i, r in enumerate(offs):
        for j, c in enumerate(offs):
            e = run(dict(s1=sub["s1"][r:r + 128, c:c + 128], s1_ok=sub["s1_ok"]))
            if out is None:
                out = np.zeros((n, n, e.shape[-1]), np.float32)
            out[lo[i]:hi[i], lo[j]:hi[j]] = e[lo[i] - r:hi[i] - r, lo[j] - c:hi[j] - c]
    return out


def load(name, tag):
    d = np.load(f"data/sites/{name}/{tag}.npz")
    s1 = d["s1"]
    if name not in LIDAR and s1.shape[0] > 128:  # the center 1.28 km is enough where no lidar scores the square
        o = (s1.shape[0] - 128) // 2
        s1 = s1[o:o + 128, o:o + 128]
    return dict(s1=s1, s1_ok=d["s1_ok"]), json.loads(str(d["meta"]))["periods"]


def cut(a):
    return a[EDGE:-EDGE, EDGE:-EDGE]


def main():
    smoke = bool(os.environ.get("SMOKE"))
    pairs = PAIRS[6:7] if smoke else PAIRS
    variants = [VARIANTS[0], VARIANTS[2], VARIANTS[-1]] if smoke else VARIANTS
    local_attention.install()
    enc = load_model_from_path("data/weights/olmoearth-v1_3-base").encoder.to("mps").eval()
    peak, t0, res = 0.0, time.time(), []
    for name, tb, ta in pairs:
        sides = [load(name, tb), load(name, ta)]
        truth = np.load(f"data/sites/{name}/truth.npz") if name in LIDAR else None
        y = cut(truth["y"]).ravel() if truth is not None else None
        print(f"== {name} {tb} > {ta}; Sentinel-1 periods with data: {int(sides[0][0]['s1_ok'].sum())} and "
              f"{int(sides[1][0]['s1_ok'].sum())}", flush=True)
        for length, label, keep in variants:
            keep = [i for i in keep if all(d["s1_ok"][i] for d, _ in sides)]
            if not keep:
                print(f"   {label}: skipped, no Sentinel-1 on one side", flush=True)
                continue
            embs = []
            for d, periods in sides:
                sub = dict(s1=d["s1"][:, :, keep], s1_ok=d["s1_ok"][keep])
                embs.append(embed_s1(enc, sub, [periods[i] for i in keep]))
                peak = max(peak, torch.mps.driver_allocated_memory() / 1e9)
                torch.mps.empty_cache()
            b, a = (unit(cut(e)).reshape(-1, e.shape[-1]) for e in embs)
            change = 1 - (a * b).sum(1)
            res.append(dict(square=name, before=tb, after=ta, length=length, periods=label, used=len(keep),
                            ends=sides[1][1][keep[-1]], change=change, y=y,
                            dig_lit=float((dig(cut(embs[0]), cut(embs[1]))[0] > CUT).mean())))
            print(f"   {label}: {len(keep)} periods, median change {np.median(change):.4f}; {time.time() - t0:.0f} s, "
                  f"mps peak {peak:.1f} GB", flush=True)

    # cuts from the lidar squares: the change 5% of a square's unchanged ground exceeds
    cuts = {}
    for r in res:
        if r["y"] is not None:
            r["cut"] = float(np.quantile(r["change"][r["y"] == 0], .95))
            cuts.setdefault(r["periods"], []).append(r["cut"])
    rows = []
    for r in res:
        c, h = r["change"], int(len(r["change"]) ** .5)
        row = dict(square=r["square"], before=r["before"], after=r["after"], length=r["length"], periods=r["periods"],
                   used=r["used"], window_ends=r["ends"], median_change=float(np.median(c)), digging_model_lit=r["dig_lit"])
        if r["y"] is not None:
            pos, neg = r["y"] == 1, r["y"] == 0
            row.update(ranking=auc(c[pos | neg], pos[pos | neg]), found_at_5pct=float((c[pos] > r["cut"]).mean()))
        elif r["periods"] in cuts:
            lit = c > np.mean(cuts[r["periods"]])
            row.update(lit=float(lit.mean()),
                       center=float(lit.reshape(h, h)[h // 2 - 8:h // 2 + 8, h // 2 - 8:h // 2 + 8].mean()))
        rows.append(row)
    keys = ["square", "before", "after", "length", "periods", "used", "window_ends", "median_change", "ranking",
            "found_at_5pct", "lit", "center", "digging_model_lit"]
    if not smoke:
        with open("results/radar_weights.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, keys)
            wr.writeheader()
            wr.writerows(rows)
    print("\nLIDAR: ranking of moved over unchanged, and moved found at 5% of unchanged lit")
    for r in (r for r in rows if "ranking" in r):
        print(f"{r['square'].removeprefix('truth-'):<18} {r['periods']:<18} ranking {r['ranking']:.2f}  found "
              f"{r['found_at_5pct']:5.1%}")
    print("\nOTHER SQUARES: share lit at the lidar squares' cut (center 160 m in brackets)")
    for r in (r for r in rows if "lit" in r):
        print(f"{r['square'].removeprefix('truth-'):<22} {r['before']}>{r['after']:<6} {r['periods']:<18} lit "
              f"{r['lit']:5.1%} [{r['center']:4.0%}]  window ends {r['window_ends'][:10]}")
    print(f"== radar weights done; {time.time() - t0:.0f} s, mps peak {peak:.1f} GB")


if __name__ == "__main__":
    main()
