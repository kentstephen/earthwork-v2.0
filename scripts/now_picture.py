"""Our own latest year at a square, set beside the pictures: where does the digging model light since the last
published year?

Reads what run_site.sh leaves in data/sites/<name>/ (2025 and 2026p inputs and embeddings). Scores the published
2025 against our own 2026 with and without radar, and our own 2025 against our own 2026, so a sensor present on one
side only cannot pass for change. Draws the midsummer mosaics of both years, the latest autumn mosaic, and the score
maps for the last published pair and for the new year.

Run first: scripts/run_site.sh <name> <lat> <lon> 128 <end>, then `uv run python scripts/embed.py <name> 2026p mps`
(without ONLY_FULL, so the no-radar embedding is there too).
Run: uv run --with matplotlib python scripts/now_picture.py <name>
Writes data/sites/<name>/scores_2026.npz and results/now_<name>.png. CPU, seconds.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from embed import deq, quantize
from inputs import S2_BANDS
from score import CUT, score

RGB = [S2_BANDS.index(b) for b in ("B04", "B03", "B02")]


def ours(name, tag, start):
    e = np.load(f"data/sites/{name}/{tag}_emb.npz")
    labels = json.loads(str(e["labels"]))
    i = next((k for k, l in enumerate(labels) if l.startswith(start)), None)
    return None if i is None else deq(quantize(e[f"e{i}"].astype(np.float32)))


def picture(name, tag, day_of_year):
    """The 30-day mosaic starting nearest a day of the year, and its start date."""
    d = np.load(f"data/sites/{name}/{tag}.npz")
    starts = json.loads(str(d["meta"]))["periods"]
    t = min(range(len(starts)), key=lambda i: abs(int(starts[i][5:7]) * 30 + int(starts[i][8:]) - day_of_year))
    return np.clip(d["s2"][:, :, t, RGB].astype(np.float32) / 1e4 / 0.28, 0, 1) ** 0.8, starts[t]


def main():
    name = sys.argv[1]
    d = np.load(f"data/sites/{name}/2026p.npz")
    meta = json.loads(str(d["meta"]))
    pub = {y: deq(d[f"pub_{y}"]) for y in (2024, 2025)}
    n = pub[2025].shape[0]
    inner = np.zeros((n, n), bool)
    inner[32:-32, 32:-32] = True
    pairs = {"published 2024 to published 2025": (pub[2024], pub[2025]),
             "published 2025 to our 2026, all sensors found": (pub[2025], ours(name, "2026p", "S2+S1+Landsat")),
             "published 2025 to our 2026, no radar": (pub[2025], ours(name, "2026p", "S2+Landsat")),
             "our 2025 to our 2026, no radar": (ours(name, "2025", "S2+S1+Landsat"), ours(name, "2026p", "S2+Landsat"))}
    maps = {}
    for label, (before, after) in pairs.items():
        if before is None or after is None:
            continue
        s = score(before, after)
        maps[label] = s[0] if isinstance(s, tuple) else s
        print(f"{label:<48} lit, inner square {(maps[label][inner] > CUT).mean():6.1%}   whole square {(maps[label] > CUT).mean():6.1%}")
    np.savez_compressed(f"data/sites/{name}/scores_2026.npz", labels=json.dumps(list(maps)), meta=d["meta"],
                        **{f"s{i}": v for i, v in enumerate(maps.values())})

    shots = [picture(name, "2025", 245), picture(name, "2026p", 245), picture(name, "2026p", 315)]
    show = ["published 2024 to published 2025", "published 2025 to our 2026, all sensors found"]
    fig, ax = plt.subplots(1, 5, figsize=(20, 4.4))
    for a, (im, start) in zip(ax, shots):
        a.imshow(im, interpolation="nearest")
        a.set_title(f"Sentinel-2, 30 days from {start}", fontsize=9)
    for a, label in zip(ax[3:], show):
        h = a.imshow(maps[label], cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        a.contour(maps[label] > CUT, levels=[0.5], colors="white", linewidths=0.6)
        a.plot([32, n - 32, n - 32, 32, 32], [32, 32, n - 32, n - 32, 32], color="white", lw=0.6, ls=":")
        a.set_title(f"digging score, {label}", fontsize=8)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.colorbar(h, ax=ax[3:], fraction=0.025, label=f"score (white line: over the cut, {CUT:.2f}; dots: inner square)")
    fig.suptitle(f"{name}, {n * 10 / 1000:.2f} km square: our own year ending {meta.get('end', '')} against the published 2025", fontsize=10)
    fig.savefig(f"results/now_{name}.png", dpi=90, bbox_inches="tight")


if __name__ == "__main__":
    main()
