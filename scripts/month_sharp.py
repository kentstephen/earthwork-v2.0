"""How sharp in time is a month read out of a full-year run? A planted change with a known date.

Takes a square's real 2025 inputs and plants a change in the center 320 m (32 px), in all three sensors, by copying
in the same pixels' imagery from the first period of the year (January, bare winter ground):
- "one period": only one period is replaced (an event that lasts 30 days and goes away);
- "from then on": that period and every later one are replaced (a change that starts and stays).
The model runs on the real year and on each planted year. Per period, the distance between the planted and the real
per-period vectors says where in the year the model puts the change. A sharp read moves the planted periods and
leaves the others still. Also printed: how far the yearly vector moves, and the same distances on ground outside
the patch (at least 320 m from it), which should not move at all.

Nothing is written to disk.

Run: uv run python scripts/month_sharp.py <name> [<name> ...]        AT=6 sets the planted period (default 6)
"""
import os
import sys
import time

import numpy as np
import torch
from olmoearth_pretrain.model_loader import load_model_from_path
from olmoearth_pretrain.nn import searchlight as sl

import local_attention
import month_read as mr
from embed import deq, embed, quantize, sample_of

AT = int(os.environ.get("AT", 6))


def read(enc, sub, periods):
    """Yearly vector [128, 128, 128] and per-period vectors [12, 128, 128, 128] for one set of inputs."""
    stock = sl.encoder_searchlight
    sl.encoder_searchlight = mr.searchlight_months
    try:
        year = embed(enc, sample_of(sub, periods, "start", "mps", mr.USE))
    finally:
        sl.encoder_searchlight = stock
    assert len(mr.MONTHS) == 12, f"periods with no sensor at all: {sorted(set(range(12)) - set(mr.MONTHS))}"
    months = np.stack([deq(quantize(mr.MONTHS[p].numpy())) for p in range(12)])
    mr.MONTHS.clear()
    mr.PEAK[0] = max(mr.PEAK[0], torch.mps.driver_allocated_memory() / 1e9)
    torch.mps.empty_cache()
    return deq(quantize(year)), months


def planted(sub, which):
    """A copy of the inputs with the center 32 px of the given periods replaced by period 0 of the same pixels."""
    out = {k: v.copy() for k, v in sub.items()}
    c = slice(48, 80)
    for k in mr.SENSORS:
        for p in which:
            out[k][c, c, p] = sub[k][c, c, 0]
    return out


def main():
    local_attention.install()
    enc = load_model_from_path("data/weights/olmoearth-v1_3-base").encoder.to("mps").eval()
    core = np.zeros((128, 128), bool)
    core[56:72, 56:72] = True  # the middle of the patch, 80 m from its edge
    far = np.ones((128, 128), bool)
    far[16:112, 16:112] = False  # at least 320 m from the patch
    t0 = time.time()
    for name in sys.argv[1:]:
        sub, periods, _ = mr.load(name, "2025")
        assert all(sub[k + "_ok"].all() for k in mr.SENSORS), "a sensor gap in this year; pick another square"
        y0, m0 = read(enc, sub, periods)
        season = mr.dist(m0[AT], m0[0])[core].mean()
        print(f"== {name}: change planted at period {AT} ({periods[AT]}); the real {periods[AT]} period sits "
              f"{season:.3f} from the real {periods[0]} one", flush=True)
        for label, which in (("one period", [AT]), ("from then on", list(range(AT, 12)))):
            y1, m1 = read(enc, planted(sub, which), periods)
            d = np.stack([mr.dist(m0[p], m1[p]) for p in range(12)])
            print(f"   {label}: yearly vector moves {mr.dist(y0, y1)[core].mean():.3f} in the patch, "
                  f"{mr.dist(y0, y1)[far].mean():.4f} far from it; {time.time() - t0:.0f} s")
            print("      period    " + " ".join(f"{p[5:]:>6}" for p in periods))
            print("      planted   " + " ".join(f"{'yes' if p in which else '':>6}" for p in range(12)))
            print("      in patch  " + " ".join(f"{d[p][core].mean():6.3f}" for p in range(12)))
            print("      far away  " + " ".join(f"{d[p][far].mean():6.3f}" for p in range(12)), flush=True)
    print(f"== month sharp done; {time.time() - t0:.0f} s, mps peak {mr.PEAK[0]:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
