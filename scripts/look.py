"""Side by side: Sentinel-2 true color from two input files and a score map. look.py <name> <tagA> <tagB> <score key> <out.png>"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

name, ta, tb, key, out = sys.argv[1:6]
fig, ax = plt.subplots(1, 3, figsize=(15, 5.4))
for a, tag in zip(ax, (ta, tb)):
    d = np.load(f"data/sites/{name}/{tag}.npz")
    periods = json.loads(str(d["meta"]))["periods"]
    t = len(periods) - 2
    rgb = d["s2"][:, :, t, [2, 1, 0]].astype(np.float32) / 3000
    a.imshow(np.clip(rgb, 0, 1) ** 0.8)
    a.set_title(f"Sentinel-2, {tag}, period from {periods[t]}")
s = np.load(f"data/sites/{name}/scores.npz")[key].astype(np.float32)
im = ax[2].imshow(s, cmap="viridis", vmin=0, vmax=1)
ax[2].set_title(key.replace("_", " ") + " (digging score)")
plt.colorbar(im, ax=ax[2], fraction=0.046)
for a in ax:
    a.set_xticks([]); a.set_yticks([])
plt.tight_layout()
plt.savefig(out, dpi=90)
