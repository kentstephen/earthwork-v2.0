"""Write the v2 digging model: the shipped recipe, with farms, marsh and storm also taught as ground nobody dug.

Weights come from all 27 teaching sites (scripts/teach_set.py). The cutoff comes from the held-out fold scores of
scripts/fit_v2.py (data/teach/scores_lr_all.npz), gated on plain change with the shipped bounds, at the point that
finds 60% of held-out moved ground. Prints the gated held-out comparison of the shipped recipe and v2.

Writes models/olmo_earthwork_v2.json, same format as models/olmo_earthwork.json.
Run: uv run python scripts/export_v2.py     (after fit_v2.py lr_v1 lr_all)
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from fit_v2 import OUT, load, rows, summarize

V1 = json.load(open("models/olmo_earthwork.json"))
LO, HI = V1["bounds"]


def main():
    D = load()
    out = {}
    for cand in ("lr_v1", "lr_all"):
        z = np.load(f"{OUT}/scores_{cand}.npz")
        S = {}
        for n in z.files:
            change = 1 - (D[n]["a"].astype(np.float32) * D[n]["b"].astype(np.float32)).sum(-1)
            S[n] = z[n].astype(np.float32) * np.clip((change - LO) / (HI - LO), 0, 1)
        summarize(cand + " gated", S, D, out)
    X, y = zip(*(rows(D[n]) for n in D))
    m = LogisticRegression(C=0.3, max_iter=3000, class_weight="balanced").fit(np.concatenate(X), np.concatenate(y))
    json.dump({"w": [float(v) for v in m.coef_[0]], "b": float(m.intercept_[0]), "bounds": [LO, HI], "gated": True,
               "cut": out["lr_all gated"]["cut"], "taught": sorted({d["kind"] for d in D.values()}), "sites": len(D)},
              open("models/olmo_earthwork_v2.json", "w"))
    json.dump(out, open("results/export_v2.json", "w"), indent=1)
    print(f"wrote models/olmo_earthwork_v2.json: {len(D)} sites, cut {out['lr_all gated']['cut']:.3f} (shipped {V1['cut']:.3f})")


if __name__ == "__main__":
    main()
