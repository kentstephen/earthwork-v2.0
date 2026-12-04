"""Does the laptop attention agree with the package's reference when one sensor is missing for one period?
Synthetic input, 24 px, 3 periods, CPU."""
import sys
sys.path.insert(0, "scripts")
import torch
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.model_loader import load_model_from_path
from olmoearth_pretrain.nn import searchlight as sl
from olmoearth_pretrain.nn.searchlight import SearchlightSettings
import local_attention

size, T = 24, 3
enc = load_model_from_path("data/weights/olmoearth-v1_3-base").encoder.eval()
ref_na = sl._reference_na
for gap in (None, "SENTINEL1", "LANDSAT"):
    torch.manual_seed(0)
    kw = {}
    for m in (Modality.SENTINEL2_L2A, Modality.SENTINEL1, Modality.LANDSAT):
        nb, ng = len(m.band_order), len(m.band_sets)
        kw[m.name] = torch.randn(1, size, size, T, nb)
        mask = torch.full((1, size, size, T, ng), MaskValue.ONLINE_ENCODER.value)
        if m.name.upper() == gap:
            mask[:, :, :, 1] = MaskValue.MISSING.value
        kw[m.name + "_mask"] = mask
    kw["timestamps"] = torch.tensor([[[15, mo, 2025] for mo in range(T)]])
    out = []
    for na in (ref_na, local_attention.local_na):
        sl._reference_na = na
        with torch.no_grad():
            out.append(enc(MaskedOlmoEarthSample(**kw), patch_size=2, input_res=10, location_query_patch_size=1,
                           searchlight=SearchlightSettings())["student_location_tokens"])
    print(f"gap {gap}: max |reference - laptop| {float((out[0] - out[1]).abs().max()):.2e}, norm {float(out[0].norm(dim=-1).mean()):.2f}", flush=True)
