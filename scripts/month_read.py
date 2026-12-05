"""Months read one at a time out of a full-year run, kept only where the yearly digging model lights.

The model blends a year in its last step: a pooler reads every token of a cell's neighborhood (12 periods, three
sensors) into one vector per pixel. Here the encoder runs once on the full year as usual, then the pooler runs again
once per period, allowed to read only that period's tokens. Each read gives a vector of the same kind as the yearly
embedding (128 numbers per pixel), for one period.

What is kept on disk: the per-period vectors (int8) ONLY at pixels the yearly model lights between the published
2025 and our own 2026 embedding. The inner tokens and the per-period vectors of other pixels live in memory during
the run and are dropped. A size cap stops the write if that is ever not true.

Also written, for every pixel: a squeezed form of two bytes per period (distance from the same season of the year
before, and the digging score of that pair), in data/sites/<name>/month_squeeze.npz.

Checks printed per site:
- the all-periods read through this file's path against the stock path (must match, or nothing below means much);
- how far the per-period vectors sit from the yearly one and from each other (are the months separate at all);
- the same days read inside two different years (2025's last period and 2026p's first): what the year around a
  period does to its vector;
- per period of 2026, the distance from the same season of 2025, at lit pixels and at the rest.

Run: uv run python scripts/month_read.py <name> [<name> ...]
For two past years in place of 2025 and 2026p: MONTH_YEARS=2020,2021 (both made by inputs.py from the published
run's own scenes, so their periods line up one to one, and the yearly pair is ours against ours). To leave radar
out of both years where a square has none: MONTH_SENSORS=sentinel2_l2a,landsat.
"""
import os
import json
import sys
import time

import numpy as np
import torch
from einops import rearrange
from olmoearth_pretrain.datatypes import MaskValue
from olmoearth_pretrain.model_loader import load_model_from_path
from olmoearth_pretrain.nn import searchlight as sl
from olmoearth_pretrain.nn.searchlight import SearchlightSettings

import local_attention
from embed import deq, embed, quantize, sample_of
from score import CUT
from score import score as dig

USE = tuple(os.environ.get("MONTH_SENSORS", "sentinel2_l2a,sentinel1,landsat").split(","))
BEFORE, AFTER = os.environ.get("MONTH_YEARS", "2025,2026p").split(",")
SHIFT = 1 if AFTER.endswith("p") else 0  # a year ending Dec 1 starts one period before the calendar year
SENSORS = ("s2", "s1", "landsat")
CAP_MB = 20  # the most this script may write per site
PEAK = [0.0]  # GPU memory held at the end of a run, before the cache is emptied (GB)
MONTHS = {}  # filled by the patched forward: period index -> [H, W, 128] tensor


def _ids(encoder, tokens_only_dict, original_masks_dict, axis):
    """Per token, its index along one axis of [B, H, W, T, band sets] (3 = period), in the collapsed order."""
    names = sl.get_modalities_to_process(sl.return_modalities_from_dict(tokens_only_dict),
                                         encoder.supported_modality_names)
    ids = {}
    for name in names:
        t = tokens_only_dict[name]
        assert t.ndim == 6, f"{name}: expected [B, H, W, T, band sets, D], got {tuple(t.shape)}"
        view = [1] * 6
        view[axis] = t.shape[axis]
        ids[name] = torch.arange(t.shape[axis], device=t.device).view(view).expand(*t.shape[:-1], 1)
    ids.update(original_masks_dict)
    return encoder.collapse_and_combine_hwtc(ids)[0][0, :, 0]


@torch.no_grad()
def searchlight_months(encoder, settings, tokens, mask, positions, tokens_only_dict, original_masks_dict,
                       modalities_to_dims_dict, patch_size, input_res, location_query_patch_size):
    """The package's encoder_searchlight, with the pooler also run once per period. Same return value."""
    pooler = encoder.attention_pooler
    n_h, n_w = encoder._patch_grid_hw(tokens_only_dict)
    nc = settings.neighborhood_attention_size_px // patch_size
    device = tokens.device
    visible = (mask[0] == MaskValue.ONLINE_ENCODER.value).nonzero()[:, 0]
    cells = sl._cell_ids(encoder, tokens_only_dict, original_masks_dict, (n_h, n_w))
    counts = torch.bincount(cells[visible], minlength=n_h * n_w)
    k_tok = int(counts[0])
    assert k_tok > 0 and not bool((counts != k_tok).any())
    order = visible[torch.argsort(cells[visible], stable=True)]
    period = _ids(encoder, tokens_only_dict, original_masks_dict, 3)[order].view(n_h * n_w, k_tok)
    assert bool((period == period[:1]).all()), "cells disagree on which period each token belongs to"
    period = period[0]
    gsd_ratio = sl.CompositeEncodings.calculate_gsd_ratio(input_res, patch_size) * encoder.rope_coordinate_scale
    x, pos = tokens[:, order], positions[:, order]
    for blk in encoder.blocks:
        x = sl._block(blk, x, pos, (n_h, n_w, k_tok), nc, settings)
    x = encoder.norm(x)
    tokens_out = x.new_zeros(tokens.shape)
    tokens_out[:, order] = x

    s = location_query_patch_size or patch_size
    r = patch_size // s
    lqp = pooler.build_location_query_positions(1, (n_h * r, n_w * r), patch_size, gsd_ratio, device, s)
    q_pos = rearrange(lqp[0], "(h a w b) c -> 1 (h w a b) c", h=n_h, a=r, b=r)
    key_pos = pos[..., -2:]

    def pool(cols):
        """The pooler's read over the tokens in the given per-cell slots (cols) only."""
        pick = lambda t: t.view(1, n_h * n_w, k_tok, t.shape[-1])[:, :, cols].reshape(1, -1, t.shape[-1])
        q = pooler.learned_query.to(x.dtype).expand(1, n_h * n_w * r * r, -1)
        kp = pick(key_pos)
        for i, (read_blk, self_blk) in enumerate(zip(pooler.read_blocks, pooler.self_attn_blocks)):
            if pooler.per_depth_read_proj:
                norm, proj = pooler.input_norms[i], pooler.kv_projs[i]
            else:
                norm, proj = pooler.input_norm, pooler.kv_proj
            q = sl._block(read_blk, q, q_pos, (n_h, n_w, r * r), nc, settings,
                          keys=(pick(proj(norm(x))), kp, len(cols)))
            q = sl._block(self_blk, q, q_pos, (n_h, n_w, r * r), nc, settings)
        loc = rearrange(pooler.norm(q), "1 (h w a b) d -> 1 (h a) (w b) d", h=n_h, a=r, b=r)
        return loc, pooler.student(loc)

    MONTHS.clear()
    for p in period.unique().tolist():
        cols = (period == p).nonzero()[:, 0]
        MONTHS[p] = pool(cols)[1][0].float().cpu()
    loc, student = pool(torch.arange(k_tok, device=device))
    tokens_dict = encoder.split_and_expand_per_modality(tokens_out, modalities_to_dims_dict)
    tokens_dict.update(original_masks_dict)
    return tokens_dict, None, {"location_tokens": loc, "location_query_positions": lqp,
                               "student_location_tokens": student}


def load(name, tag):
    """Center 128 px inputs of one year, its period start dates, and the published 2025 embedding there."""
    d = dict(np.load(f"data/sites/{name}/{tag}.npz"))
    d.update(np.load(f"data/sites/{name}/{tag}_landsat_l1.npz"))
    n = d["s2"].shape[0]
    c = slice(n // 2 - 64, n // 2 + 64)
    sub = {}
    for k in SENSORS:
        sub[k], sub[k + "_ok"] = d[k][c, c], d[k + "_ok"]
    return sub, json.loads(str(d["meta"]))["periods"], deq(d["pub_2025"][c, c])


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def dist(a, b):
    return 1 - (unit(a) * unit(b)).sum(-1)


def run(enc, name, tag, check):
    """Yearly embedding [128, 128, 128] and per-period vectors {period index: [128, 128, 128]}, both as stored."""
    sub, periods, pub = load(name, tag)
    sample = sample_of(sub, periods, "start", "mps", USE)
    stock = sl.encoder_searchlight
    if check:
        ref = embed(enc, sample)
    sl.encoder_searchlight = searchlight_months
    try:
        year = embed(enc, sample)
    finally:
        sl.encoder_searchlight = stock
    if check:
        gap = np.abs(year - ref).max()
        print(f"   check, all-periods read here against the stock path: largest difference {gap:.1e} "
              f"(values run to {np.abs(ref).max():.2f})", flush=True)
        assert gap < 1e-3, "this file's path does not reproduce the stock embedding"
    months = {p: deq(quantize(m.numpy())) for p, m in MONTHS.items()}
    MONTHS.clear()
    PEAK[0] = max(PEAK[0], torch.mps.driver_allocated_memory() / 1e9)
    torch.mps.empty_cache()
    return deq(quantize(year)), months, periods, pub


def main():
    local_attention.install()
    enc = load_model_from_path("data/weights/olmoearth-v1_3-base").encoder.to("mps").eval()
    inner = np.zeros((128, 128), bool)
    inner[32:-32, 32:-32] = True
    t0 = time.time()
    for i, name in enumerate(sys.argv[1:]):
        print(f"== {name}", flush=True)
        y25, m25, p25, pub = run(enc, name, BEFORE, check=i == 0)
        y26, m26, p26, _ = run(enc, name, AFTER, check=False)
        lit = inner & (dig(pub if BEFORE == "2025" else y25, y26)[0] > CUT)
        rest = inner & ~lit
        print(f"   lit by the yearly model: {lit.sum()} of {inner.sum()} inner pixels ({lit.sum() / inner.sum():.1%}); "
              f"periods read: 2025 {len(m25)}, 2026p {len(m26)}; {time.time() - t0:.0f} s", flush=True)

        both = sorted(m25)
        far = np.mean([dist(m25[p], y25)[inner].mean() for p in both])
        apart = np.mean([dist(m25[a], m25[b])[inner].mean() for a in both for b in both if b - a == 6])
        near = np.mean([dist(m25[a], m25[b])[inner].mean() for a in both for b in both if b - a == 1])
        print(f"   2025, are the months separate: a period from the year's vector {far:.3f}; from the next period "
              f"{near:.3f}; from the one six periods on {apart:.3f}")
        if 11 in m25 and 0 in m26:
            print(f"   same days inside two years ({p25[11]} in 2025, {p26[0]} in 2026p): {dist(m25[11], m26[0])[inner].mean():.3f}"
                  f"   (the two yearly vectors: {dist(y25, y26)[inner].mean():.3f})")

        print(f"   {'2026 period':<12} {'against':<12} {'lit: distance':>14} {'rest: distance':>15} {'lit: dig':>9} {'rest: dig':>10}")
        sq_d, sq_s = (np.full((128, 128, 12), 255, np.uint8) for _ in range(2))  # 255 = period not read
        med = lambda v, m: f"{np.median(v[m]):.3f}" if m.any() else "    -"
        for p in range(SHIFT, 12):
            if p not in m26 or p - SHIFT not in m25:
                print(f"   {p26[p]:<12} (a sensor gap, not read)")
                continue
            d = dist(m25[p - SHIFT], m26[p])
            s = dig(m25[p - SHIFT], m26[p])[0]
            share = lambda m: f"{(s[m] > CUT).mean():.0%}" if m.any() else "-"
            sq_d[..., p], sq_s[..., p] = np.clip(d * 254, 0, 254).round(), np.clip(s * 254, 0, 254).round()
            print(f"   {p26[p]:<12} {p25[p - SHIFT]:<12} {med(d, lit):>14} {med(d, rest):>15} {share(lit):>9} {share(rest):>10}")

        # the squeezed form, for every pixel: two numbers a period (distance from the same season of 2025, and the
        # digging score of that pair), one byte each
        np.savez_compressed(f"data/sites/{name}/month_squeeze.npz", dist=sq_d, dig=sq_s, lit=lit, inner=inner,
                            periods26=np.array(p26))
        print(f"   squeezed, every pixel: 2 bytes x 12 periods = 24 bytes a pixel ({(sq_d.nbytes + sq_s.nbytes) / 1e6:.1f} MB)")
        rows, cols = np.nonzero(lit)
        keep = lambda m, n: np.stack([quantize(m[p][rows, cols]) if p in m else np.zeros((len(rows), 128), np.int8)
                                      for p in range(n)], 1)
        out = dict(rows=rows.astype(np.int16), cols=cols.astype(np.int16), m25=keep(m25, 12), m26=keep(m26, 12),
                   read25=np.array(sorted(m25)), read26=np.array(sorted(m26)), periods25=np.array(p25),
                   periods26=np.array(p26))
        mb = sum(v.nbytes for v in out.values()) / 1e6
        assert mb < CAP_MB, f"{mb:.0f} MB to write is over the {CAP_MB} MB cap; nothing written"
        np.savez_compressed(f"data/sites/{name}/month_read.npz", **out)
        print(f"   kept: {len(rows)} pixels x 24 periods x 128 int8 = {mb:.1f} MB before compression", flush=True)
    print(f"== month read done; {time.time() - t0:.0f} s, mps peak {PEAK[0]:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
