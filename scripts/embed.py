"""Run OlmoEarth v1.3 Base on a site's inputs and compare with the published embedding of the same pixels.

Run: uv run python scripts/embed.py <name> <tag> [device]      (tag: 2025, or 2026p for picked scenes)
Writes data/sites/<name>/<tag>_emb.npz: our embedding per timestamp variant, float16 [size, size, 128].
"""
import datetime as dt
import json
import os
import sys
import time

import numpy as np
import torch
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.data.normalize import load_computed_config
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.model_loader import load_model_from_path
from olmoearth_pretrain.nn.searchlight import SearchlightSettings, embed_domain

import local_attention

NORM = load_computed_config()


def normalize(x, modality):
    """Raw bands [..., C] in the model's band order to the model's scale: (x - (mean - 2 std)) / (4 std)."""
    m = getattr(Modality, modality.upper())
    mean = np.array([NORM[modality][b]["mean"] for b in m.band_order], np.float32)
    std = np.array([NORM[modality][b]["std"] for b in m.band_order], np.float32)
    return (x.astype(np.float32) - (mean - 2 * std)) / (4 * std)


def timestamps(periods, how):
    """[1, T, 3] of (day, month from 0, year)."""
    if how == "legacy":  # rslearn's old default: the first of each month of 2024
        return torch.tensor([[[1, i, 2024] for i in range(len(periods))]])
    d = [dt.date.fromisoformat(p) + dt.timedelta(days={"start": 0, "mid": 15}[how]) for p in periods]
    return torch.tensor([[[x.day, x.month - 1, x.year] for x in d]])


def sample_of(d, periods, how, dev, use=("sentinel2_l2a", "sentinel1")):
    kw = {"timestamps": timestamps(periods, how).to(dev)}
    for modality, key in (("sentinel2_l2a", "s2"), ("sentinel1", "s1"), ("landsat", "landsat")):
        if modality not in use:
            continue
        m = getattr(Modality, modality.upper())
        x, ok = d[key], d[key + "_ok"]
        kw[modality] = torch.from_numpy(normalize(x, modality))[None].to(dev)
        mask = np.where(ok, MaskValue.ONLINE_ENCODER.value, MaskValue.MISSING.value)
        kw[modality + "_mask"] = torch.from_numpy(np.broadcast_to(
            mask[None, None, None, :, None], (1, *x.shape[:3], len(m.band_sets))).copy()).to(dev)
    return MaskedOlmoEarthSample(**kw)


def embed(enc, sample):
    """[H, W, 128]. Squares over 128 px run as 128 px crops sharing 32 px (the published run's overlap)."""
    with torch.no_grad():
        if sample.sentinel2_l2a.shape[1] > 128:
            return embed_domain(enc, sample, patch_size=2, location_query_patch_size=1, crop_px=128, overlap_px=32,
                                settings=SearchlightSettings()).float().cpu().numpy()
        out = enc(sample, patch_size=2, input_res=10, location_query_patch_size=1, searchlight=SearchlightSettings())
    return out["student_location_tokens"][0].float().cpu().numpy()


def quantize(x):
    return np.clip(np.round(np.sqrt(np.abs(x)) * np.sign(x) * 127.5), -127, 127).astype(np.int8)


def deq(q):
    v = q.astype(np.float32)
    return np.sign(v) * (np.abs(v) / 127.5) ** 2


def cos(a, b):
    return (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-9)


def report(label, ours, pub, edge=32):
    """Per-pixel agreement of our embedding (float) with the published one (int8), whole square and interior."""
    a, b = deq(quantize(ours)), deq(pub)
    ok = (pub != -128).all(-1)
    inner = np.zeros_like(ok)
    inner[edge:-edge, edge:-edge] = True
    c, c64 = cos(a, b), cos(a[..., :64], b[..., :64])
    same = (quantize(ours) == pub).mean(-1)
    err = np.abs(a - b).mean(-1) / np.abs(b).mean(-1)
    print(f"{label:<34} cos128 all {c[ok].mean():.4f}  inner {c[ok & inner].mean():.4f}  p05 inner "
          f"{np.percentile(c[ok & inner], 5):.4f} | cos64 inner {c64[ok & inner].mean():.4f} | bytes equal "
          f"{same[ok & inner].mean():.2f} | rel err {err[ok & inner].mean():.3f}", flush=True)
    return c


def main():
    name, tag = sys.argv[1], sys.argv[2]
    year = int(tag[:4])
    dev = sys.argv[3] if len(sys.argv) > 3 else "mps"
    d = dict(np.load(f"data/sites/{name}/{tag}.npz"))
    src = os.environ.get("LANDSAT", "l1")  # l1: real Level-1 windows; hls: the HLS stand-in
    ls = f"data/sites/{name}/{tag}_landsat_{src}.npz"
    if os.path.exists(ls):
        d.update(np.load(ls))
    meta = json.loads(str(d["meta"]))
    local_attention.install()
    enc = load_model_from_path("data/weights/olmoearth-v1_3-base").encoder.to(dev).eval()
    pub = d.get(f"pub_{year}")
    for y in (year - 1, year - 2):
        if pub is not None and f"pub_{y}" in d:
            report(f"published {y} vs published {year}", deq(d[f"pub_{y}"]), pub)
    out = {}
    runs = [("S2 only", "start", ("sentinel2_l2a",)), ("S2+S1", "start", ("sentinel2_l2a", "sentinel1"))]
    if "landsat" in d and os.environ.get("ONLY_FULL"):
        runs = []
    if "landsat" in d:
        runs += [(f"S2+S1+Landsat ({src})", "start", ("sentinel2_l2a", "sentinel1", "landsat")),
                 (f"S2+Landsat ({src})", "start", ("sentinel2_l2a", "landsat"))][:1 if os.environ.get("ONLY_FULL") == "1" else 2]
    for label, how, use in runs:
        t = time.time()
        e = embed(enc, sample_of(d, meta["periods"], how, dev, use))
        if pub is not None:
            report(label, e, pub)
        out[label] = e.astype(np.float16)
        print(f"   {label}: {time.time() - t:.0f} s, norm {np.linalg.norm(e, axis=-1).mean():.2f}; periods used S2 "
              f"{int(d['s2_ok'].sum())}, S1 {int(d['s1_ok'].sum())}", flush=True)
    np.savez_compressed(f"data/sites/{name}/{tag}_emb.npz", labels=json.dumps(list(out)), **{f"e{i}": v for i, v in enumerate(out.values())})
    if dev == "mps":
        print(f"mps peak {torch.mps.driver_allocated_memory() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
