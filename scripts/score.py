"""Digging score from two OlmoEarth embeddings, with the v2 model fitted on the US lidar sites (published embeddings).

Compares, at a site: published before -> published after, published before -> ours after, and published -> ours
for the SAME year (nothing changed, so anything lit there is the cost of making the embedding ourselves).

Run: uv run python scripts/score.py <name> <year>
"""
import json
import os
import sys

import numpy as np

from embed import deq, quantize

# v2 by default (farms, marsh and storm also taught as not digging); EARTHWORK_MODEL=olmo_earthwork for the first model
M = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models",
                                os.environ.get("EARTHWORK_MODEL", "olmo_earthwork_v2") + ".json")))
W, B, (LO, HI), CUT = np.array(M["w"], np.float32), M["b"], M["bounds"], M["cut"]


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def score(before, after):
    """Gated digging score per pixel from two float embeddings [..., >=64] (the first 64 dims are used)."""
    b, a = unit(before[..., :64]), unit(after[..., :64])
    x = np.concatenate([b, a, a * b, (a - b) ** 2], -1)
    p = 1 / (1 + np.exp(-(x @ W + B)))
    change = 1 - (a * b).sum(-1)
    return p * np.clip((change - LO) / (HI - LO), 0, 1), change


def ours_of(name, tag):
    """Our embedding with the most sensors: all three when Landsat was read, else Sentinel-2 + Sentinel-1."""
    e = np.load(f"data/sites/{name}/{tag}_emb.npz")
    labels = json.loads(str(e["labels"]))
    label = next((l for l in labels if l.startswith("S2+S1+Landsat")), "S2+S1")
    print(f"ours {tag}: {label}")
    return deq(quantize(e[f"e{labels.index(label)}"].astype(np.float32)))


def main():
    """score.py <name> <tag> [<tag> ...]: every pair of published year -> later embedding (published or ours)."""
    name, tags = sys.argv[1], sys.argv[2:]
    d = np.load(f"data/sites/{name}/{tags[0]}.npz")
    pub = {int(k[4:]): deq(d[k]) for k in d.files if k.startswith("pub_")}
    ours = {t: ours_of(name, t) for t in tags}
    n = next(iter(pub.values())).shape[0]
    inner = np.zeros((n, n), bool)
    inner[32:-32, 32:-32] = True
    c = slice(n // 2 - 8, n // 2 + 8)
    out = {}

    def line(label, before, after):
        s, ch = score(before, after)
        out[label] = s
        print(f"{label:<34} lit {(s[inner] > CUT).mean():6.1%}  mean score {s[inner].mean():.3f}  "
              f"center 160 m: lit {(s[c, c] > CUT).mean():5.0%}, score {s[c, c].mean():.2f}  change {ch[inner].mean():.3f}")

    years = sorted(pub)
    for a, b in zip(years, years[1:]):
        line(f"published {a} -> published {b}", pub[a], pub[b])
    line(f"published {years[0]} -> published {years[-1]}", pub[years[0]], pub[years[-1]])
    for t, e in ours.items():
        y = int(t[:4])
        if y in pub:
            line(f"published {y} -> ours {t} [null]", pub[y], e)
        for y0 in years:
            if y0 < y:
                line(f"published {y0} -> ours {t}", pub[y0], e)
    ts = list(ours)
    for a, b in zip(ts, ts[1:]):
        line(f"ours {a} -> ours {b}", ours[a], ours[b])
    np.savez_compressed(f"data/sites/{name}/scores.npz", **{k.replace(" ", "_"): v.astype(np.float16) for k, v in out.items()})


if __name__ == "__main__":
    main()
