"""Our own latest year over a box, stitched from its 1.28 km squares and scored against the last published year.

Each square in data/sites/<box>/squares.txt has our own embedding (run_box_embed.sh). This scores the published
last year (history.npz of the box) against ours, square by square, with the digging model, and lays the scores
into the box grid. Two sensor sets are scored: all three sensors, and Sentinel-2 + Landsat; the published year
used all three here, so the first is the one kept as lit.

Run: uv run python scripts/box_now.py <box> <tag>          (tag: 2026p)
     uv run python scripts/box_now.py <box> <tag> <before tag>     (ours against ours, for years before the
     published ones: 2017p 2016p scores our Aug 2015 to Jul 2016 against our Aug 2016 to Jul 2017. Radar hardly
     exists before late 2016, so here the set without radar is the one kept as lit.)
Writes data/sites/<box>/now_<tag>.npz: score [n, n] (nan where no square is done), score_no_radar, lit.
CPU, seconds, about 3 GB of memory.
"""
import json
import os
import sys

import numpy as np

from embed import deq, quantize
from score import CUT, score


def main():
    box, tag = sys.argv[1], sys.argv[2]
    before = sys.argv[3] if len(sys.argv) > 3 else None
    h = np.load(f"data/sites/{box}/history.npz")
    years = [int(y) for y in h["years"]]
    pub = deq(h["e"][:, :, -1])
    n = pub.shape[0]
    out = {"score": np.full((n, n), np.nan, np.float32), "score_no_radar": np.full((n, n), np.nan, np.float32)}
    done = 0
    for line in open(f"data/sites/{box}/squares.txt"):
        name, _, _, r, c = line.split()
        r, c = int(r), int(c)
        f = f"data/sites/{name}/{tag}_emb.npz"
        if not os.path.exists(f) or (before and not os.path.exists(f"data/sites/{name}/{before}_emb.npz")):
            continue
        e = np.load(f)
        e0 = np.load(f"data/sites/{name}/{before}_emb.npz") if before else None
        labels = json.loads(str(e["labels"]))
        for key, start in (("score", "S2+S1+Landsat"), ("score_no_radar", "S2+Landsat")):
            i = next(k for k, l in enumerate(labels) if l.startswith(start))
            ours = deq(quantize(e[f"e{i}"].astype(np.float32)))
            was = pub[r:r + 128, c:c + 128]
            if before:
                j = next(k for k, l in enumerate(json.loads(str(e0["labels"]))) if l.startswith(start))
                was = deq(quantize(e0[f"e{j}"].astype(np.float32)))
            out[key][r:r + 128, c:c + 128] = score(was, ours)[0]
        done += 1
    lit = out["score_no_radar" if before else "score"] > CUT
    seen = np.isfinite(out["score"])
    np.savez_compressed(f"data/sites/{box}/now_{tag}.npz", lit=lit, **out)
    edge = np.zeros((n, n), bool)
    for line in open(f"data/sites/{box}/squares.txt"):
        r, c = (int(v) for v in line.split()[3:5])
        edge[r:r + 128, c:c + 128] = True
        edge[r + 32:r + 96, c + 32:c + 96] = False
    print(f"== {box}: {'ours ' + before if before else 'published ' + str(years[-1])} -> ours {tag}, {done} squares done; lit {lit[seen].mean():.1%} of the ground covered "
          f"({lit.sum()} px; {'without' if before else 'with'} radar); without radar on our side {(out['score_no_radar'] > CUT)[seen].mean():.1%}; "
          f"lit in the middle of squares {lit[seen & ~edge].mean():.1%}, in the outer 320 m {lit[seen & edge].mean():.1%}")


if __name__ == "__main__":
    main()
