"""Searchlight attention that fits on a laptop.

The package's non-CUDA path is a dense masked attention over every token of the area, which grows with the square
of the area. Here each query cell gathers only the tokens of its own box of cells (the same box rule), so memory
grows with the area. Same result as the reference; install() swaps it in.
"""
import torch
import torch.nn.functional as F
from olmoearth_pretrain.nn import searchlight as sl

CHUNK_CELLS = 64  # query cells per attention call; about 1 GB of work at 12 heads and 72 tokens per cell


def local_na(q, k, v, neighborhood_cells):
    """q [h, w, Kq, H, D] over k, v [h, w, Kk, H, D]; each cell attends its neighborhood_cells box, shifted inward."""
    h, w, kq, heads, d = q.shape
    nc = neighborhood_cells
    dev = q.device
    off = torch.arange(nc, device=dev)
    rows = sl._box_start(torch.arange(h, device=dev), h, nc)[:, None] + off  # [h, nc]
    cols = sl._box_start(torch.arange(w, device=dev), w, nc)[:, None] + off  # [w, nc]
    idx = (rows[:, None, :, None] * w + cols[None, :, None, :]).reshape(h * w, nc * nc)
    qf, kf, vf = (x.reshape(h * w, x.shape[2], heads, d) for x in (q, k, v))
    out = []
    for s in range(0, h * w, CHUNK_CELLS):
        ix = idx[s : s + CHUNK_CELLS]
        c = ix.shape[0]
        kk = kf[ix].permute(0, 3, 1, 2, 4).reshape(c, heads, -1, d)
        vv = vf[ix].permute(0, 3, 1, 2, 4).reshape(c, heads, -1, d)
        o = F.scaled_dot_product_attention(qf[s : s + CHUNK_CELLS].permute(0, 2, 1, 3), kk, vv)
        out.append(o.permute(0, 2, 1, 3))
    return torch.cat(out).reshape(h, w, kq, heads, d)


def install():
    sl._reference_na = local_na
