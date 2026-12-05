"""The month read (month_read.py) inside named blocks of an area's year map, period by period, beside ground the
year map never lights. Answers: does the per-period digging score switch on in the month the pictures give?

Run: uv run --with matplotlib python scripts/month_at_block.py <area> <square> <block> [<block> ...]
  <area>    the area with the year map (data/sites/<area>/area_years.npz, as cut by all_passes.py)
  <square>  the 1.28 km square month_read.py was run on (data/sites/<square>/month_squeeze.npz)
CPU, seconds.
"""
import glob
import json
import sys

import numpy as np

from block_months import find_blocks
from score import CUT


def main():
    area, square, tags = sys.argv[1], sys.argv[2], sys.argv[3:]
    a = json.loads(str(np.load(f"data/sites/{area}/history.npz")["meta"]))
    b = json.loads(str(np.load(glob.glob(f"data/sites/{square}/20??.npz")[0])["meta"]))
    r0, c0, n = (int(v) for v in np.load(glob.glob(f"data/sites/{area}/passes_*.npz")[0])["crop"])
    first = np.load(f"data/sites/{area}/area_years.npz")["first"]
    dr, dc = b["row0"] - a["row0"], b["col0"] - a["col0"]
    blocks = {t: m for t, _, m in find_blocks(first[r0:r0 + n, c0:c0 + n])}
    whole = np.zeros(first.shape, bool)
    whole[r0:r0 + n, c0:c0 + n] = np.any([blocks[t] for t in tags], 0)
    q = np.load(f"data/sites/{square}/month_squeeze.npz")
    block = whole[dr:dr + 128, dc:dc + 128] & q["inner"]
    never = (first == 0)[dr:dr + 128, dc:dc + 128] & q["inner"]
    print(f"== {square}: blocks {' '.join(tags)} ({block.sum()} px of the inner square), never lit ({never.sum()} px)")
    print(f"   {'period from':<12} {'block lit':>10} {'never-lit ground lit':>21} {'distance, block':>16} {'never lit':>10}")
    for p, start in enumerate(q["periods26"]):
        if q["dig"][0, 0, p] == 255:
            print(f"   {start:<12} (not read)")
            continue
        s, d = q["dig"][..., p] / 254, q["dist"][..., p] / 254
        print(f"   {start:<12} {(s[block] > CUT).mean():>10.0%} {(s[never] > CUT).mean():>21.0%} "
              f"{np.median(d[block]):>16.2f} {np.median(d[never]):>10.2f}")


if __name__ == "__main__":
    main()
