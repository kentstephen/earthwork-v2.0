"""A full year of our own that slides forward one 30-day period at a time.

The 2025 inputs (periods starting 2025-01-06 to 2025-11-02) and the 2026p inputs (2025-12-06 to 2026-11-01) join into
23 periods in a row. Every run of 12 of them is a full year for the model, all three sensors. Each year is scored
with the digging model against the published 2025 embedding, and against our own year that ended STEP periods
earlier (the two share 12 - STEP periods, so what differs comes from the new ones).

Squares over 128 px are cut to their center 128 px. Prints the lit share of the inner square and of the center
160 m per year; saves the score maps to data/sites/<name>/sliding_year.npz and the embeddings (int8) to
data/sites/<name>/sliding_year_emb.npz.

Run: uv run python scripts/sliding_year.py <name> [<name> ...]        SMOKE=1 runs two years only
"""
import json
import os
import sys
import time

import numpy as np
import torch
from olmoearth_pretrain.model_loader import load_model_from_path

import local_attention
from embed import deq, embed, quantize, sample_of
from score import CUT
from score import score as dig

USE = ("sentinel2_l2a", "sentinel1", "landsat")
SENSORS = ("s2", "s1", "landsat")
STEP = 3


def joined(name):
    """The 23 periods in a row: arrays [128, 128, 23, C] per sensor, ok flags, period start dates, published 2025."""
    parts = []
    for tag in ("2025", "2026p"):
        d = dict(np.load(f"data/sites/{name}/{tag}.npz"))
        d.update(np.load(f"data/sites/{name}/{tag}_landsat_l1.npz"))
        parts.append(d)
    n = parts[0]["s2"].shape[0]
    c = slice(n // 2 - 64, n // 2 + 64)
    keep = [slice(0, 11), slice(0, 12)]  # the last 2025 period covers the same days as the first of 2026p
    out = {}
    for k in SENSORS:
        out[k] = np.concatenate([p[k][c, c, s] for p, s in zip(parts, keep)], 2)
        out[k + "_ok"] = np.concatenate([p[k + "_ok"][s] for p, s in zip(parts, keep)])
    periods = sum((json.loads(str(p["meta"]))["periods"][s] for p, s in zip(parts, keep)), [])
    return out, periods, deq(parts[0]["pub_2025"][c, c])


def main():
    names = sys.argv[1:]
    local_attention.install()
    enc = load_model_from_path("data/weights/olmoearth-v1_3-base").encoder.to("mps").eval()
    inner = np.zeros((128, 128), bool)
    inner[32:-32, 32:-32] = True
    c = slice(56, 72)
    lit = lambda s: f"{(s[inner] > CUT).mean():6.1%} [{(s[c, c] > CUT).mean():4.0%}]"
    t0, peak = time.time(), 0.0
    for name in names:
        d, periods, pub = joined(name)
        print(f"== {name}: 12-period years stepped through {periods[0]} to {periods[-1]}")
        print(f"{'last period':<12} {'vs published 2025':>18} {'vs ours ' + str(STEP) + ' earlier':>20}   periods with S2 S1 Landsat",
              flush=True)
        embs, maps, raw = [], {}, []
        for m in range(12 if not os.environ.get("SMOKE") else 2):
            keep = list(range(m, m + 12))
            sub = {}
            for k in SENSORS:
                sub[k], sub[k + "_ok"] = d[k][:, :, keep], d[k + "_ok"][keep]
            q = quantize(embed(enc, sample_of(sub, [periods[i] for i in keep], "start", "mps", USE)))
            raw.append(np.asarray(q))
            e = deq(q)
            peak = max(peak, torch.mps.driver_allocated_memory() / 1e9)
            torch.mps.empty_cache()
            embs.append(e)
            s = dig(pub, e)[0]
            maps[f"pub_{periods[keep[-1]]}"] = s.astype(np.float16)
            own = "-"
            if m >= STEP:
                so = dig(embs[m - STEP], e)[0]
                maps[f"own_{periods[keep[-1]]}"] = so.astype(np.float16)
                own = lit(so)
            print(f"{periods[keep[-1]]:<12} {lit(s):>18} {own:>20}   "
                  + " ".join(str(int(sub[k + "_ok"].sum())) for k in SENSORS) + f"   {time.time() - t0:.0f} s", flush=True)
        np.savez_compressed(f"data/sites/{name}/sliding_year.npz", **maps)
        np.savez_compressed(f"data/sites/{name}/sliding_year_emb.npz", emb=np.stack(raw), pub=quantize(pub),
                            last=np.array(periods[11:11 + len(raw)]))
    print(f"== sliding year done; {time.time() - t0:.0f} s, mps peak {peak:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
