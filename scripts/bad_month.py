"""Per-period look at the inputs of a square-year: is one period cloud or empty? Prints brightness per period for
each sensor and saves a strip of true-color pictures. Run from the project root:
uv run --with matplotlib python scripts/bad_month.py <name> <tag> [<tag> ...]
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

name, tags = sys.argv[1], sys.argv[2:]
fig, axes = plt.subplots(len(tags), 12, figsize=(24, 2.2 * len(tags)), squeeze=False)
for r, tag in enumerate(tags):
    d = dict(np.load(f"data/sites/{name}/{tag}.npz"))
    d.update(np.load(f"data/sites/{name}/{tag}_landsat_l1.npz"))
    periods = json.loads(str(d["meta"]))["periods"]
    print(f"== {name} {tag}  s2 {d['s2'].shape} s1 {d['s1'].shape} landsat {d['landsat'].shape}")
    print("period      ok(s2 s1 L)  S2 blue med  S2 blue>2000  S2 zero  S1 vv med  L b1 med")
    for i, p in enumerate(periods):
        s2 = d["s2"][:, :, i].astype(np.float32)
        blue = s2[..., 0]
        print(f"{p}  {int(d['s2_ok'][i])} {int(d['s1_ok'][i])} {int(d['landsat_ok'][i])}      {np.median(blue):8.0f}   "
              f"{(blue > 2000).mean():10.0%}  {(s2 == 0).all(-1).mean():6.0%}  {np.median(d['s1'][:, :, i, 0]):8.1f}  "
              f"{np.median(d['landsat'][:, :, i, 0]):8.0f}")
        ax = axes[r, i]
        ax.imshow(np.clip(s2[..., [2, 1, 0]] / 3000, 0, 1))
        ax.set_title(f"{tag} {p[5:]}", fontsize=8)
        ax.axis("off")
fig.tight_layout()
fig.savefig(f"results/bad_month_{name}.png", dpi=70)
