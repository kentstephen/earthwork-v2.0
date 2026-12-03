"""A translator from a one-month embedding to the full-year embedding the same ground would have.

The digging model reads full-year embeddings; a one-month embedding fed to it lights everything. The training
pairs are free: for a square and a year with a published embedding, each of the twelve periods embedded on its own
is the input and the published full-year embedding is the target. No labels are used.

Two steps:
  singles  embed every period on its own for every square-year on disk (GPU, light), cached as
           data/sites/<name>/<tag>_singles.npz (inner pixels only; int8)
  fit      fit the translators with one region held out at a time and score the held-out squares (CPU)

Translators, from simple to less simple (input: 128 dims of the single look; output: the 64 dims the digging
model uses):
  raw           no translation
  offset        one fixed shift for all months
  month offset  one shift per calendar month
  linear        one linear map for all months
  month linear  one linear map per calendar month

`singles W` embeds windows of W periods instead (each ending at a period, stored at that period's place), cached
as <tag>_win<W>.npz in the same layout. With the environment variable LOOKS=win<W> the readers here and in
context_looks.py take those files in place of the single looks.

Run: uv run python scripts/translate_looks.py singles [W]
     uv run python scripts/translate_looks.py fit
"""
import csv
import glob
import json
import os
import sys

import numpy as np

from embed import deq, quantize
from score import CUT
from score import score as dig

SENSORS = ("s2", "s1", "landsat")
USE = ("sentinel2_l2a", "sentinel1", "landsat")
EDGE = 32
LOOKS = os.environ.get("LOOKS", "singles")  # which cached short-look embeddings are read: singles, or win3
# squares embedded whole (9 crops per period); the rest use their center 128 px
WHOLE = {"truth-fishers-in", "truth-fishers-in-quiet", "truth-four-corners-fl", "truth-four-corners-fl-quiet"}
SKIP = {"xiongan", "truth-fishers-in-early"}  # crosses a tile edge; a duplicate of fishers-in
# squares that share ground or sit close together are held out together
REGION = {"four-corners-fl": "florida", "lakewood-ranch-fl": "florida", "xiongan-w": "xiongan", "xiongan-e": "xiongan"}
RIDGE = 1e-3
VARIANTS = ("raw", "offset", "month offset", "linear", "month linear")


def region_of(name):
    base = name.removeprefix("truth-").removesuffix("-quiet")
    return REGION.get(base, base)


def square_years():
    """(name, tag) for every input file on disk that has Landsat next to it."""
    out = []
    for f in sorted(glob.glob("data/sites/*/*_landsat_l1.npz")):
        name, tag = f.split("/")[2], os.path.basename(f)[:-len("_landsat_l1.npz")]
        if name not in SKIP and os.path.exists(f"data/sites/{name}/{tag}.npz") and tag != "2023p":
            out.append((name, tag))
    return out


def singles(w=1):
    import torch
    from olmoearth_pretrain.model_loader import load_model_from_path

    import local_attention
    from embed import embed, sample_of
    local_attention.install()
    enc = load_model_from_path("data/weights/olmoearth-v1_3-base").encoder.to("mps").eval()
    todo = square_years()
    todo.sort(key=lambda nt: nt[0] in WHOLE)  # the light ones first
    peak = 0.0
    kind = "singles" if w == 1 else f"win{w}"
    for name, tag in todo:
        out = f"data/sites/{name}/{tag}_{kind}.npz"
        if os.path.exists(out):
            continue
        d = dict(np.load(f"data/sites/{name}/{tag}.npz"))
        d.update(np.load(f"data/sites/{name}/{tag}_landsat_l1.npz"))
        periods = json.loads(str(d["meta"]))["periods"]
        n = d["s2"].shape[0]
        r0 = 0 if (n <= 128 or name in WHOLE) else (n - 128) // 2  # top-left of the part that is embedded
        size = n if r0 == 0 else 128
        e = np.zeros((size - 2 * EDGE, size - 2 * EDGE, len(periods), 128), np.int8)
        ok = np.zeros((len(periods), 3), bool)
        for i in range(w - 1, len(periods)):
            keep = list(range(i - w + 1, i + 1))
            # a window counts a sensor only when every one of its periods has it, so "all three" means no gaps
            ok[i] = [d[k + "_ok"][keep].all() for k in SENSORS]
            have = [bool(d[k + "_ok"][keep].any()) for k in SENSORS]
            if not have[0]:
                continue
            sub = dict(d)
            for k in SENSORS:
                sub[k], sub[k + "_ok"] = d[k][r0:r0 + size, r0:r0 + size, keep], d[k + "_ok"][keep]
            use = tuple(u for u, o in zip(USE, have) if o)
            e[:, :, i] = quantize(embed(enc, sample_of(sub, [periods[j] for j in keep], "start", "mps", use)))[EDGE:-EDGE, EDGE:-EDGE]
            peak = max(peak, torch.mps.driver_allocated_memory() / 1e9)
            torch.mps.empty_cache()
        np.savez_compressed(out, e=e, ok=ok, periods=json.dumps(periods), r0=r0 + EDGE)
        print(f"{name} {tag}: {e.shape[0]} px inner, periods with all three sensors {int(ok.all(1).sum())} of "
              f"{len(periods)}, mps peak so far {peak:.1f} GB", flush=True)
    print(f"== {kind} done", flush=True)


def load(name, tag):
    """Single-look embeddings and what goes with them, cut to the cached part of the square."""
    z = np.load(f"data/sites/{name}/{tag}_{LOOKS}.npz")
    r0, n = int(z["r0"]), z["e"].shape[0]
    cut = lambda a: a[r0:r0 + n, r0:r0 + n]
    d = np.load(f"data/sites/{name}/{tag}.npz")
    pub = {int(k[4:]): cut(d[k]) for k in d.files if k.startswith("pub_")}
    s = dict(name=name, tag=tag, e=z["e"], ok=z["ok"], periods=json.loads(str(z["periods"])), pub=pub, y=None,
             year=int(tag[:4]), ours=not tag.isdigit())
    tf = f"data/sites/{name}/truth.npz"
    if os.path.exists(tf):
        t = np.load(tf)
        yb, ya = json.loads(str(t["meta"]))["years"]
        pub[yb], pub[ya] = cut(t["pub_b"]), cut(t["pub_a"])
        s.update(y=cut(t["y"]), years=(yb, ya))
    return s


def month(p):
    return int(p[5:7]) - 1


def xy(s, i, target):
    """One period of one square as regression rows: [px, 129] with a ones column, and [px, 64]."""
    x = deq(s["e"][:, :, i]).reshape(-1, 128)
    return np.concatenate([x, np.ones((len(x), 1), np.float32)], 1).astype(np.float64), \
        deq(target)[..., :64].reshape(-1, 64).astype(np.float64)


def fit():
    squares = [load(n, t) for n, t in square_years() if os.path.exists(f"data/sites/{n}/{t}_singles.npz")]
    # normal equations per square-year and calendar month, only where a published embedding of that year exists
    acc = {}
    for k, s in enumerate(squares):
        if s["ours"] or s["year"] not in s["pub"]:
            continue
        for i, p in enumerate(s["periods"]):
            if s["ok"][i].all():
                x, y = xy(s, i, s["pub"][s["year"]])
                acc[k, i] = (x.T @ x, x.T @ y, month(p))
    regions = sorted({region_of(s["name"]) for s in squares})
    print(f"{len(squares)} square-years, {len({k for k, _ in acc})} with a published target, regions: {', '.join(regions)}")
    rows = []
    for reg in regions:
        A, B = np.zeros((13, 129, 129)), np.zeros((13, 129, 64))  # index 12 = all months together
        for (k, i), (a, b, m) in acc.items():
            if region_of(squares[k]["name"]) != reg:
                A[m] += a; B[m] += b; A[12] += a; B[12] += b
        n = A[:, 128, 128]
        lin = [np.linalg.solve(A[m] + RIDGE * n[m] * np.eye(129), B[m]) if n[m] else None for m in range(13)]
        # shift between the mean single look and the mean full-year embedding, first 64 dims
        off = [(B[m][128] - A[m][128, :64]) / n[m] if n[m] else None for m in range(13)]

        def translate(variant, x, m):
            if variant == "raw":
                return x[:, :64]
            if variant == "offset":
                return x[:, :64] + off[12]
            if variant == "month offset":
                return x[:, :64] + (off[m] if off[m] is not None else off[12])
            w = lin[12] if variant == "linear" or lin[m] is None else lin[m]
            return x @ w

        for s in (s for s in squares if region_of(s["name"]) == reg):
            h = s["e"].shape[0]
            # what each look is scored against: the published year itself (nothing changed, anything lit is a false
            # alarm), and for our own later year the latest published year; lidar squares also against the
            # before-year with labels
            pairs = []
            if s["year"] in s["pub"] and not s["ours"]:
                pairs.append(("same year", s["year"], None))
            if s["ours"]:
                pairs.append(("since", max(y for y in s["pub"] if y < s["year"]), None))
            if s["y"] is not None and s["year"] == s["years"][1] and not s["ours"]:
                pairs.append(("lidar", s["years"][0], s["y"]))
            for kind, yb, lab in pairs:
                before = deq(s["pub"][yb])
                for v in VARIANTS:
                    tr = {}
                    for i, p in enumerate(s["periods"]):
                        if not s["ok"][i].all():
                            continue
                        x, _ = xy(s, i, s["pub"][yb])
                        tr[i] = translate(v, x, month(p)).reshape(h, h, 64).astype(np.float32)
                    looks = [((p,), tr[i]) for i, p in enumerate(s["periods"]) if i in tr]
                    last3 = [i for i in sorted(tr)][-3:]
                    looks.append((("last 3 mean",), np.mean([tr[i] for i in last3], 0)))
                    for (p,), after in looks:
                        sc, _ = dig(before, after)
                        lit = sc > CUT
                        r = dict(region=reg, square=s["name"], tag=s["tag"], pair=kind, before=yb, variant=v, look=p,
                                 lit=lit.mean(), center=lit[h // 2 - 8:h // 2 + 8, h // 2 - 8:h // 2 + 8].mean())
                        if lab is not None:
                            r.update(found=lit[lab == 1].mean() if (lab == 1).any() else np.nan,
                                     quiet_lit=lit[lab == 0].mean(), moved_px=int((lab == 1).sum()))
                        rows.append(r)
                        if s["name"] == "suzhou" and kind == "since" and v == "month linear":
                            np.save(f"data/sites/suzhou/translated_{p.replace(' ', '_')}.npy", sc.astype(np.float16))
    os.makedirs("results", exist_ok=True)
    keys = ["region", "square", "tag", "pair", "before", "variant", "look", "lit", "center", "found", "quiet_lit", "moved_px"]
    with open("results/translate_looks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)

    single = [r for r in rows if r["look"] != "last 3 mean"]
    med = lambda rs, k: float(np.nanmedian([r[k] for r in rs])) if rs else float("nan")
    print("\nSAME YEAR (nothing changed; share of the square lit, median over the twelve single looks, then the worst)")
    for sq in sorted({(r["square"], r["tag"]) for r in single if r["pair"] == "same year"}):
        rs = [r for r in single if (r["square"], r["tag"]) == sq and r["pair"] == "same year"]
        print(f"{sq[0] + ' ' + sq[1]:<34}" + "  ".join(
            f"{v}: {med([r for r in rs if r['variant'] == v], 'lit'):4.0%}/{max(r['lit'] for r in rs if r['variant'] == v):4.0%}"
            for v in VARIANTS))
    print("\nLIDAR (single look of the after-year against the published before-year; median over the twelve looks)")
    for sq in sorted({r["square"] for r in single if r["pair"] == "lidar"}):
        for v in VARIANTS:
            rs = [r for r in single if r["square"] == sq and r["pair"] == "lidar" and r["variant"] == v]
            l3 = [r for r in rows if r["square"] == sq and r["pair"] == "lidar" and r["variant"] == v and r["look"] == "last 3 mean"]
            print(f"{sq:<30} {v:<13} moved found {med(rs, 'found'):5.1%}  quiet lit {med(rs, 'quiet_lit'):6.2%} "
                  f"(worst {max(r['quiet_lit'] for r in rs):6.2%})   last 3 mean: found {med(l3, 'found'):5.1%} quiet lit "
                  f"{med(l3, 'quiet_lit'):6.2%}   moved px {rs[0]['moved_px']}")
    print("\nSINCE THE LATEST PUBLISHED YEAR (our own later year, single looks, 'month linear'; share lit / center lit)")
    for sq in sorted({r["square"] for r in rows if r["pair"] == "since"}):
        rs = [r for r in rows if r["square"] == sq and r["pair"] == "since" and r["variant"] == "month linear"]
        print(f"{sq:<30} " + " ".join(f"{r['look'][2:7] if r['look'][0] == '2' else 'L3'} {r['lit']:3.0%}/{r['center']:3.0%}" for r in rs))
    print("== fit done")


if __name__ == "__main__":
    if sys.argv[1] == "singles":
        singles(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
    else:
        fit()
