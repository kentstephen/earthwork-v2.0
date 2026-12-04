"""How long must a window be before one period without a sensor stops mattering?
Clean windows ending at the sixth period, 3 to 6 periods long, with a gap put in by hand in the fifth period."""
import json
import sys
sys.path.insert(0, "scripts")
import numpy as np
import torch
from olmoearth_pretrain.model_loader import load_model_from_path
import local_attention
from embed import cos, deq, embed, quantize, sample_of
from score import CUT
from score import score as dig

USE = {"s2": "sentinel2_l2a", "s1": "sentinel1", "landsat": "landsat"}
local_attention.install()
enc = load_model_from_path("data/weights/olmoearth-v1_3-base").encoder.to("mps").eval()
peak = 0.0


def emb(d, periods, keep, gap=None):
    global peak
    sub = dict(d)
    for k in USE:
        ok = d[k + "_ok"][keep].copy()
        if gap == k:
            ok[keep.index(4)] = False
        sub[k], sub[k + "_ok"] = d[k][:, :, keep], ok
    e = deq(quantize(embed(enc, sample_of(sub, [periods[i] for i in keep], "start", "mps", tuple(USE.values())))))
    peak = max(peak, torch.mps.driver_allocated_memory() / 1e9)
    torch.mps.empty_cache()
    return e


print("columns: published same year -> window, inner lit | likeness of the gap window to the full one", flush=True)
for name, tag in (("suzhou", "2025"), ("xiongan-e", "2025"), ("mobimbi", "2025"), ("truth-fishers-in-quiet", "2023")):
    d = dict(np.load(f"data/sites/{name}/{tag}.npz"))
    d.update(np.load(f"data/sites/{name}/{tag}_landsat_l1.npz"))
    periods = json.loads(str(d["meta"]))["periods"]
    pub = deq(d[f"pub_{tag}"])
    inner = np.zeros(pub.shape[:2], bool)
    inner[32:-32, 32:-32] = True
    lit = lambda e: f"{(dig(pub, e)[0][inner] > CUT).mean():6.1%}"
    print(f"-- {name} {tag}, windows ending {periods[5]}")
    for w in (3, 4, 5, 6):
        keep = list(range(6 - w, 6))
        if not all(d[k + "_ok"][keep].all() for k in USE):
            print(f"{w} periods: a sensor is already missing, skipped", flush=True)
            continue
        full = emb(d, periods, keep)
        line = f"{w} periods: full {lit(full)}"
        for g in ("s1", "landsat"):
            e = emb(d, periods, keep, g)
            line += f" | {g} gap {lit(e)}, likeness {cos(full, e)[inner].mean():.3f}"
        print(line, flush=True)
print(f"mps peak {peak:.1f} GB\n== done", flush=True)
