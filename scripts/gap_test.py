"""What does one period without a sensor do to a three-period window, and which repair holds?
A: clean windows with a gap put in by hand. B: the real gap windows with two repairs."""
import datetime as dt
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
from window_series import season_gap

USE = {"s2": "sentinel2_l2a", "s1": "sentinel1", "landsat": "landsat"}
local_attention.install()
enc = load_model_from_path("data/weights/olmoearth-v1_3-base").encoder.to("mps").eval()


def load(name, tag):
    d = dict(np.load(f"data/sites/{name}/{tag}.npz"))
    d.update(np.load(f"data/sites/{name}/{tag}_landsat_l1.npz"))
    return d, json.loads(str(d["meta"]))["periods"]


def emb(d, periods, keep, gaps=(), drop=()):
    """Window of the periods in keep. gaps: (sensor, position in keep) marked missing. drop: sensors left out."""
    sub = dict(d)
    for k in USE:
        ok = d[k + "_ok"][keep].copy()
        for g, j in gaps:
            if g == k:
                ok[j] = False
        sub[k], sub[k + "_ok"] = d[k][:, :, keep], ok
    use = tuple(u for k, u in USE.items() if k not in drop and sub[k + "_ok"].any())
    e = deq(quantize(embed(enc, sample_of(sub, [periods[i] for i in keep], "start", "mps", use))))
    torch.mps.empty_cache()
    return e


def masks(n):
    inner = np.zeros((n, n), bool)
    inner[32:-32, 32:-32] = True
    return inner, slice(n // 2 - 8, n // 2 + 8)


def lit(b, a):
    s = dig(b, a)[0]
    inner, c = masks(s.shape[0])
    return f"{(s[inner] > CUT).mean():6.1%} /{(s[c, c] > CUT).mean():5.0%}"


print("== A: clean window, gap put in by hand. columns: likeness to the full window | full -> variant lit/center | "
      "published -> variant lit/center", flush=True)
for name, tag, keep in (("suzhou", "2025", [3, 4, 5]), ("xiongan-e", "2025", [3, 4, 5]),
                        ("truth-fishers-in-quiet", "2023", [3, 4, 5]), ("farm-iowa", "2026p", [4, 5, 6]),
                        ("mobimbi", "2025", [1, 2, 3])):
    d, periods = load(name, tag)
    assert all(d[k + "_ok"][keep].all() for k in USE), (name, tag)
    yb = max(int(k[4:]) for k in d if k.startswith("pub_") and int(k[4:]) <= int(tag[:4]))
    pub = deq(d[f"pub_{yb}"])
    inner, _ = masks(pub.shape[0])
    full = emb(d, periods, keep)
    print(f"-- {name} {tag}, periods {periods[keep[0]]} to {periods[keep[-1]]}, published {yb}")
    print(f"{'full window':<26} {'':>6}  {'':>13}  {lit(pub, full)}", flush=True)
    for label, kw in (("radar gap, middle", dict(gaps=[("s1", 1)])), ("radar gap, last", dict(gaps=[("s1", 2)])),
                      ("Landsat gap, middle", dict(gaps=[("landsat", 1)])), ("Sentinel-2 gap, middle", dict(gaps=[("s2", 1)])),
                      ("no radar at all", dict(drop=("s1",))), ("no Landsat at all", dict(drop=("landsat",))),
                      ("middle period dropped", None)):
        e = emb(d, periods, [keep[0], keep[2]]) if kw is None else emb(d, periods, keep, **kw)
        print(f"{label:<26} {cos(full, e)[inner].mean():6.3f}  {lit(full, e)}  {lit(pub, e)}", flush=True)
    print(f"mps peak {torch.mps.driver_allocated_memory() / 1e9:.1f} GB", flush=True)

print("\n== B: the real gap windows. columns: against published | against the same season of our earlier year", flush=True)
for name, tb, ta, sensor in (("suzhou", "2025", "2026p", "s1"), ("truth-fishers-in-quiet", "2023", "2026p", "s1"),
                             ("mobimbi", "2025", "2026p", "landsat")):
    (da, pa), (db, pb) = load(name, ta), load(name, tb)
    yb = max(int(k[4:]) for k in da if k.startswith("pub_") and int(k[4:]) < int(ta[:4]))
    pub = deq(da[f"pub_{yb}"])
    days_b = [dt.date.fromisoformat(p) for p in pb]
    g = int(np.flatnonzero(~da[sensor + "_ok"])[0])
    print(f"-- {name}: {sensor} missing in {pa[g]}; published {yb}; earlier year {tb}")
    for end in range(g, min(g + 3, len(pa))):
        ka = list(range(end - 2, end + 1))
        kb = [min(range(len(pb)), key=lambda k: season_gap(days_b[k], dt.date.fromisoformat(pa[i]))) for i in ka]
        j = ka.index(g)
        rows = (("as it was", ka, kb, {}, {}),
                ("gap matched", ka, kb, {}, dict(gaps=[(sensor, j)])),
                (f"no {sensor} in the window", ka, kb, dict(drop=(sensor,)), dict(drop=(sensor,))),
                ("gap period dropped", [i for i in ka if i != g], [k for n_, k in enumerate(kb) if n_ != j], {}, {}))
        for label, a_keep, b_keep, kwa, kwb in rows:
            ea = emb(da, pa, a_keep, **kwa)
            eb = emb(db, pb, b_keep, **kwb)
            print(f"{pa[end]}  {label:<24} {lit(pub, ea)}   {lit(eb, ea)}", flush=True)
    print(f"mps peak {torch.mps.driver_allocated_memory() / 1e9:.1f} GB", flush=True)
print("== gap test done", flush=True)
