"""Does OlmoEarth v1.3 Base load and run here? Synthetic input, stock 16 px forward and a Searchlight forward.

Run: uv run python scripts/smoke.py [size_px] [device]
"""
import resource
import sys
import time

import torch
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.model_loader import load_model_from_path
from olmoearth_pretrain.nn.searchlight import SearchlightSettings

size = int(sys.argv[1]) if len(sys.argv) > 1 else 16
dev = sys.argv[2] if len(sys.argv) > 2 else "cpu"
mode = sys.argv[3] if len(sys.argv) > 3 else "ref"  # ref | local | both
T = 12
t = time.time()
model = load_model_from_path("data/weights/olmoearth-v1_3-base")
enc = model.encoder.to(dev).eval()
print(f"loaded in {time.time() - t:.1f} s, encoder params {sum(p.numel() for p in enc.parameters()) / 1e6:.1f} M")
torch.manual_seed(0)
kw = {}
for m in (Modality.SENTINEL2_L2A, Modality.SENTINEL1, Modality.LANDSAT):
    nb, ng = len(m.band_order), len(m.band_sets)
    print(m.name, "bands", nb, "band sets", ng, [list(b.bands) for b in m.band_sets])
    kw[m.name] = torch.randn(1, size, size, T, nb, device=dev)
    kw[m.name + "_mask"] = torch.full((1, size, size, T, ng), MaskValue.ONLINE_ENCODER.value, device=dev)
kw["timestamps"] = torch.tensor([[[15, mo, 2025] for mo in range(T)]], device=dev)
sample = MaskedOlmoEarthSample(**kw)
with torch.no_grad():
    runs = [("stock", {})] if size == 16 else []
    runs += [(m, {"searchlight": SearchlightSettings()}) for m in (("ref", "local") if mode == "both" else (mode,))]
    for label, extra in runs:
        if label == "local":
            import local_attention
            local_attention.install()
        t = time.time()
        out = enc(sample, patch_size=2, input_res=10, location_query_patch_size=1, **extra)
        e = out["student_location_tokens"]
        print(f"{label}: {tuple(e.shape)} in {time.time() - t:.1f} s; norm {e.norm(dim=-1).mean():.3f}; keys {list(out.keys())}")
        if label in ("stock", "ref"):
            ref = e
        if label == "local" and mode == "both" or (label != "stock" and size == 16):
            print(f"max |{label} - previous|:", float((ref - e).abs().max()))
        if dev == "mps":
            print(f"  mps peak {torch.mps.driver_allocated_memory() / 1e9:.1f} GB")
print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB")
