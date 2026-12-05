"""Where the ground was dug and in which month, as a map: one 10 m pixel per square, colored by dig date.

The where and the year are the published yearly embeddings (scripts/area_years.py) and, before and after them, our
own runs of the weights (scripts/box_now.py). The month is read from every clear Sentinel-2 pass
(scripts/dig_months.py). Colors are viridis cut into one step per month, darkest at START, yellow at the latest month. Pixels with a year but no clear month are drawn fainter at the middle of their year.

Click anywhere on the map for three Sentinel-2 pictures of that spot: before the dig date, at it, and the most recent.
The pictures fill the window; X goes back to the map. A yellow bar sits under one picture at a time, left to right, and
stays under the last; under them, each date and the time between each pair.
The pictures are read from the passes on disk at the moment of the click (up to six years of passes stay in memory,
about 1.5 GB).

Run: uv run --with marimo --with lonboard --with geopandas --with matplotlib marimo edit dig_months_map.py
The map fills the window. F is the browser's full screen, Space swaps the dig colors for the color picture, B the
latest pass for the earliest. The cards take their look from the earlier earthwork maps.
"""
import marimo

app = marimo.App(width="full")


@app.cell
def _():
    import base64
    import datetime as dt
    import functools
    import glob
    import io
    import json
    import os
    import sys

    import anywidget
    import geopandas as gpd
    import marimo as mo
    import matplotlib
    import numpy as np
    import pyproj
    import shapely
    import traitlets
    from lonboard import BitmapLayer, Map, SolidPolygonLayer
    from lonboard.basemap import CartoStyle, MaplibreBasemap
    from lonboard.controls import NavigationControl, ScaleControl
    from PIL import Image, ImageDraw

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    import dig_months
    return (BitmapLayer, CartoStyle, Image, ImageDraw, Map, MaplibreBasemap, NavigationControl, ScaleControl,
            SolidPolygonLayer,
            anywidget, base64, dig_months, dt, functools, glob, gpd, io, json, matplotlib, mo, np, os, pyproj, shapely,
            traitlets)


@app.cell
def _():
    NAME = "ashburn-box"  # a square made by scripts/area_history.py, area_years.py and all_passes.py
    PLACE = "Ashburn, Virginia"  # how the legend names it
    START = (2015, 11)    # the darkest color: the first month the pictures can date a dig
    return NAME, PLACE, START


@app.cell
def _(NAME, dig_months, json, np, os):
    # the dig date of every lit pixel; made once, then read from disk
    _f = f"data/sites/{NAME}/dig_months.npz"
    if not os.path.exists(_f):
        dig_months.date_pixels(NAME)
    _d = np.load(_f)
    day, sure, first = _d["day"], _d["sure"], _d["first"]
    meta = json.loads(str(np.load(f"data/sites/{NAME}/history.npz")["meta"]))
    return day, first, meta, sure


@app.cell
def _(START, day, dt, matplotlib, np):
    # viridis cut into one step per month, from START to the latest dig month
    def month_of(v):
        d = dt.date.fromordinal(int(v))
        return (d.year - START[0]) * 12 + d.month - START[1]

    _last = month_of(day.max())
    STEPS = _last + 1
    RAMP = (matplotlib.colormaps["viridis"](np.linspace(0, 1, STEPS))[:, :3] * 255).round().astype(np.uint8)
    return RAMP, STEPS, month_of


@app.cell
def _(RAMP, STEPS, day, dt, first, gpd, meta, month_of, np, pyproj, shapely, sure):
    # one square per lit pixel, in longitude and latitude
    _r, _c = np.nonzero(day)
    _a, _b, _x0, _d, _e, _y0 = meta["transform"]
    _cx = np.stack([_c, _c + 1, _c + 1, _c, _c], 1)
    _cy = np.stack([_r, _r, _r + 1, _r + 1, _r], 1)
    _to = pyproj.Transformer.from_crs(meta["crs"], "EPSG:4326", always_xy=True)
    _lon, _lat = _to.transform(_x0 + _a * _cx + _b * _cy, _y0 + _d * _cx + _e * _cy)
    _dates = [dt.date.fromordinal(int(v)) for v in day[_r, _c]]
    _ok = sure[_r, _c]
    pixels = gpd.GeoDataFrame(
        # what the tooltip says on a hover: the dig date as near as it can be put, and how it was dated
        {"Dug": [d.strftime("%B %Y") if k else f"{d.year}, month not clear" for d, k in zip(_dates, _ok)],
         "Dated by": np.where(_ok, "Sentinel-2 passes, to the month", "the yearly embeddings, to the year")},
        geometry=shapely.polygons(np.stack([_lon, _lat], -1)), crs="EPSG:4326")
    steps = np.clip([month_of(v) for v in day[_r, _c]], 0, STEPS - 1)  # the color step (month) of every pixel
    known = _ok                                                        # its month is clear
    colors = np.concatenate([RAMP[steps], np.where(known, 205, 100)[:, None]], 1).astype(np.uint8)
    corners = [list(_to.transform(_x0 + _a * i + _b * j, _y0 + _d * i + _e * j))
               for i, j in ((0, meta["size"]), (0, 0), (meta["size"], 0), (meta["size"], meta["size"]))]
    return colors, corners, known, pixels, steps


@app.cell
def _(Image, NAME, base64, glob, io, np):
    # two backdrops, in color: the most recent and the first pass that cover the whole square clear. The map
    # draws either one in gray itself (both ends of the ramp read on gray).
    _files = sorted(glob.glob(f"data/sites/{NAME}/passes_*.npz"))

    def _url(arr):
        buf = io.BytesIO()
        Image.fromarray(arr).convert("RGB").save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    def _whole(files, order):
        """(picture, date) of the first pass in this order with no gap, no snow and no cloud.

        The scene mask flags white roofs as cloud in every pass, so it cannot tell a small cloud from a roof. A
        cloud is here today and gone tomorrow: the first five passes the mask lets through are set against their
        own pixel-by-pixel median, and the first with next to nothing brighter than that median is taken (the
        least such if none)."""
        got = []
        for f in files:
            d = np.load(f)
            # each array read once: every d["..."] on a compressed file unpacks that whole array again
            dates, img, scls, snow = d["dates"], d["img"], d["scl"], d["snow"]
            for i in order(range(len(dates))):
                scl = scls[i]
                if (snow[i] < 0.05 and not (scl == 0).any() and np.isin(scl, (1, 8, 9, 10)).mean() < 0.02
                        and np.median(img[i, ..., 2]) < 2500):
                    got.append((img[i, ..., :3].astype(np.float32), str(dates[i])))
            if len(got) >= 5:
                break
        if not got:
            raise SystemExit("no whole clear pass on disk")
        got = got[:5]
        usual = np.median([g[0][..., 2] for g in got], 0)
        extra = [(g[0][..., 2] > usual + 1500).mean() for g in got]  # 0.6% with one small cloud, 0.1% with none
        img, date = got[next((k for k, e in enumerate(extra) if e < 0.0015), int(np.argmin(extra)))]
        return np.clip(img / 1e4 / 0.28, 0, 1) ** 0.8, date

    _late, _early = _whole(_files[::-1], reversed), _whole(_files, iter)
    backdrops = {_k: (_url((255 * _rgb).astype(np.uint8)), f"the {_k} whole clear Sentinel-2 pass, {_date}")
                 for _k, (_rgb, _date) in (("latest", _late), ("earliest", _early))}
    return (backdrops,)


@app.cell
def _(Image, ImageDraw, NAME, base64, day, dt, first, functools, glob, io, meta, np, os, pyproj, sure):
    # before, during and after pictures for a clicked spot, read from the Sentinel-2 passes on disk
    CHIP_W, CHIP_H = 80, 120  # pixels across and down a picture (800 m by 1200 m): three of them, upright, fill a wide window
    ZOOM = 8     # each 10 m pixel is drawn this many screen pixels wide
    REACH = 4    # a click this many pixels from dug ground still counts as that ground
    CLOUDY = (0, 1, 3, 8, 9, 10, 11)  # scene mask classes that spoil a picture
    CLOUD = (0, 1, 8, 9, 10)  # the same without shadow and snow: low winter sun gets flagged as shadow over buildings
    _files = {int(os.path.basename(f)[7:11]): f for f in glob.glob(f"data/sites/{NAME}/passes_*.npz")}
    _to_xy = pyproj.Transformer.from_crs("EPSG:4326", meta["crs"], always_xy=True)
    _a, _b, _x0, _d, _e, _y0 = meta["transform"]

    @functools.lru_cache(maxsize=6)
    def _year(y):
        d = np.load(_files[y])
        days = [dt.date.fromisoformat(str(s)).toordinal() for s in d["dates"]]
        return days, d["img"][..., :3].copy(), d["scl"], d["snow"]

    def _pick(win, target, lo, hi):
        """The clear pass nearest to day `target` between days lo and hi, as (day, picture), or None.

        Clear is tried three ways, the first that finds a pass wins: under 3% of the picture flagged at all; under
        12% flagged as cloud; the least cloud-flagged pass if under 40% (white roofs are flagged as cloud in every
        pass, so a strict test alone leaves built-up spots with no picture)."""
        best, loose, least = None, None, None
        ty = dt.date.fromordinal(min(max(target, lo), hi)).year
        # the year of the target first, then outward; stop at the first year with a clear pass (one file read, not all)
        for y in sorted(range(dt.date.fromordinal(lo).year, dt.date.fromordinal(hi).year + 1), key=lambda y: abs(y - ty)):
            if y not in _files:
                continue
            if best is not None:
                break
            days, img, scl, snow = _year(y)
            for i, t in enumerate(days):
                if not lo <= t <= hi or snow[i] >= 0.05 or np.median(img[i][win][..., 2]) > 2500:
                    continue  # outside the window, snow, or bright all over (cloud the scene mask missed)
                cloud = np.isin(scl[i][win], CLOUD).mean()
                if np.isin(scl[i][win], CLOUDY).mean() <= 0.03:
                    if best is None or abs(t - target) < best[0]:
                        best = (abs(t - target), t, img[i][win])
                elif cloud <= 0.12:
                    if loose is None or abs(t - target) < loose[0]:
                        loose = (abs(t - target), t, img[i][win])
                elif cloud <= 0.4 and (least is None or cloud < least[0]):
                    least = (cloud, t, img[i][win])
        got = best or loose or least
        return got and got[1:]

    def _png(pic, mark):
        rgb = np.clip(pic[..., :3].astype(np.float32) / 1e4 / 0.28, 0, 1) ** 0.8
        im = Image.fromarray((255 * rgb).astype(np.uint8)).resize((CHIP_W * ZOOM, CHIP_H * ZOOM), Image.BICUBIC)
        x, y = (mark[1] + 0.5) * ZOOM, (mark[0] + 0.5) * ZOOM
        # the spot clicked: a thin ring in the yellow of the bar under the pictures
        over = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(over).ellipse([x - 28, y - 28, x + 28, y + 28], outline=(253, 231, 37, 255), width=2)
        im = Image.alpha_composite(im.convert("RGBA"), over).convert("RGB")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    def pictures(lon, lat):
        """The panel for a click: the dig date and three dated pictures. None when the click is off the square."""
        x, y = _to_xy.transform(lon, lat)
        c, r = np.linalg.solve([[_a, _b], [_d, _e]], [x - _x0, y - _y0])
        r, c, n = int(np.floor(r)), int(np.floor(c)), day.shape[0]
        if not (0 <= r < n and 0 <= c < n):
            return None
        if not day[r, c]:  # snap to dug ground a few pixels away
            rr, cc = np.nonzero(day[max(r - REACH, 0):r + REACH + 1, max(c - REACH, 0):c + REACH + 1])
            if len(rr):
                k = np.argmin((rr + max(r - REACH, 0) - r) ** 2 + (cc + max(c - REACH, 0) - c) ** 2)
                r, c = int(rr[k] + max(r - REACH, 0)), int(cc[k] + max(c - REACH, 0))
        r0, c0 = int(np.clip(r - CHIP_H // 2, 0, n - CHIP_H)), int(np.clip(c - CHIP_W // 2, 0, n - CHIP_W))
        win = (slice(r0, r0 + CHIP_H), slice(c0, c0 + CHIP_W))
        t0, t1 = dt.date(min(_files), 1, 1).toordinal(), dt.date(max(_files), 12, 31).toordinal()
        if day[r, c]:
            dug = int(day[r, c])
            when = dt.date.fromordinal(dug)
            big, sub = ((when.strftime("%b %Y"), "The ground here was dug") if sure[r, c] else
                        (str(int(first[r, c])), "Dug this year, month not clear (pictures from around midyear)"))
            asks = [("Before", dug - 90, dug - 420, dug - 45, t0), ("During", dug, dug, dug + 75, dug - 30),
                    ("Latest", t1, dug + 76, t1, dug + 76)]  # after: the most recent clear picture
        else:
            dug, big, sub = 0, "", "No digging on the map here"
            mid = (t0 + t1) // 2
            asks = [("First year", t0 + 200, t0, t0 + 365, t0), ("Midway", mid, mid - 200, mid + 200, t0),
                    ("Latest", t1, t1 - 365, t1, t0)]
        frames = []
        for label, target, lo, hi, wide_lo in asks:
            got = _pick(win, target, max(lo, t0), min(hi, t1)) if lo <= t1 else None
            if got is None and label != "During":  # nothing clear in the window: take the nearest clear pass at all
                got = _pick(win, target, max(min(wide_lo, lo), t0), t1 if label != "Before" else min(hi, t1))
            elif got is None:
                got = _pick(win, target, max(wide_lo, t0), min(hi + 75, t1))
            frames.append({"label": label, "date": dt.date.fromordinal(got[0]).strftime("%b %-d, %Y") if got else "",
                           "day": int(got[0]) if got else 0, "key": label == "During",
                           "src": _png(got[1], (r - r0, c - c0)) if got else ""})
        return {"big": big, "sub": sub, "frames": frames, "dug": dug, "sure": bool(sure[r, c]),
                "note": f"Sentinel-2, 10 m pixels, {CHIP_W * 10} m by {CHIP_H * 10} m."}
    return (pictures,)


@app.cell
def _(anywidget, traitlets):
    class Fit(anywidget.AnyWidget):
        """The cards over the map shown beside it in the same cell: legend, switches, the click pictures.

        The look is the earlier earthwork maps': see-through dark cards, Instrument Sans, keys on the buttons."""
        legend = traitlets.Unicode("{}").tag(sync=True)
        panel = traitlets.Unicode("").tag(sync=True)  # the pictures for the last click, as JSON
        which = traitlets.Unicode("latest").tag(sync=True)  # the backdrop pass: latest or earliest
        in_color = traitlets.Bool(False).tag(sync=True)  # the backdrop in color; gray otherwise
        shown = traitlets.Unicode("").tag(sync=True)  # what the backdrop is, for the legend
        _esm = r"""
        const FIT = "dm-fit-on";
        const HIDE = ["notebook-actions-dropdown", "cell-actions-button", "drag-button", "expand-output-button",
          "fullscreen-output-button", "chrome-sidebar", "chrome-footer", "chrome-controls-top-right",
          "chrome-controls-bottom-right"];
        const FONTS = "https://fonts.googleapis.com/css2?family=Instrument+Sans:wdth,wght@75..100,400..700&display=swap";
        const CHEV = "<svg width='14' height='14' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'><path d='M6 9l6 6 6-6'/></svg>";
        const MON = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(" ");
        const CSS = HIDE.map((t) => "html." + FIT + " [data-testid='" + t + "']").join(",") +
          ",html." + FIT + " div[class*='top-[25vh]']{display:none!important}html." + FIT + "{overflow:hidden}" + `
        .dm-pane{--glass:rgba(26,29,33,.92);--card:rgba(26,29,33,.8);--glass-hi:#23272c;--line:rgba(255,255,255,.12);--text:#e6e9ec;--muted:#9ba5af;--faint:rgba(255,255,255,.18);--cool:#56b4e9;--sel:rgba(255,255,255,.08);--on:#15181b;position:relative}
        .dm-pane.dm-fit{position:fixed!important;inset:0;z-index:9999;margin:0;padding:0;max-width:none;background:#0e0e0e;border:0!important;border-radius:0!important;outline:0!important;box-shadow:none!important}
        .dm-pane:focus,.dm-pane:focus-within,.dm-pane :not(button):focus,.dm-pane :not(button):focus-visible{outline:0!important}
        .dm-pane.dm-fit :is(marimo-anywidget,.maplibregl-map,.maplibregl-canvas){outline:0!important;box-shadow:none!important}
        .dm-ui{color:var(--text);font:14px/1.45 "Instrument Sans",ui-sans-serif,system-ui,sans-serif;font-variant-numeric:tabular-nums;-webkit-font-smoothing:antialiased}
        .dm-ui,.dm-ui *{box-sizing:border-box}
        .dm-ui button{font:inherit;color:inherit}
        .dm-ui button:focus-visible{outline:2px solid var(--cool);outline-offset:2px}
        .dm-ui kbd{font:10.5px/1 ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--muted);border:1px solid var(--line);border-radius:4px;padding:1px 4px}
        .dm-glass{background:var(--card);backdrop-filter:blur(18px) saturate(1.15);-webkit-backdrop-filter:blur(18px) saturate(1.15);border:1px solid var(--line);border-radius:10px;box-shadow:0 6px 22px rgba(0,0,0,.35)}
        /* the legend card, bottom left */
        .dm-card{position:absolute;left:12px;bottom:12px;z-index:10000;width:300px;max-width:calc(100% - 24px);padding:9px 12px 11px}
        .dm-hd{display:flex;align-items:center;gap:8px;cursor:pointer;user-select:none}
        .dm-hd .t{font-size:13px;font-weight:600;white-space:nowrap}
        .dm-hramp{flex:1;height:7px;min-width:40px;border-radius:3px;visibility:hidden}
        .dm-cb{flex:0 0 auto;border:0;background:none;color:var(--muted);cursor:pointer;width:24px;height:24px;border-radius:7px;display:inline-flex;align-items:center;justify-content:center;padding:0;margin-right:-5px}
        .dm-cb:hover{background:var(--sel);color:var(--text)}
        .dm-cb svg{transition:transform .15s}
        .dm-card.collapsed{width:auto;padding:5px 9px 5px 12px}
        .dm-card.collapsed .dm-cb svg{transform:rotate(-90deg)}
        .dm-card.collapsed .dm-body{display:none}
        .dm-card.collapsed .dm-hramp{visibility:visible;width:90px;flex:none}
        /* while the pictures are up the card keeps to its bars and switches, so it fits under them */
        .dm-card.tight .dm-more{display:none!important}
        .dm-yr{display:flex;align-items:flex-end;gap:12px;margin-top:10px}
        .dm-yr b{font-size:46px;line-height:.86;font-weight:600;letter-spacing:-.035em;font-stretch:88%;white-space:nowrap}
        .dm-yr span{font-size:12.5px;color:var(--muted);line-height:1.35;padding-bottom:1px}
        .dm-cap{display:flex;justify-content:space-between;font-size:11.5px;color:var(--muted);margin:13px 0 4px}
        .dm-cap em{font-style:normal;color:var(--text)}
        .dm-bars{display:block;width:100%;height:50px}
        .dm-bars rect{fill:rgb(230,233,236)}
        .dm-bars .f{fill-opacity:.22}
        .dm-bars .s{fill-opacity:.62}
        .dm-bars rect.hit{fill:var(--cool);fill-opacity:1}
        .dm-rampw{position:relative;margin-top:2px}
        .dm-ramp{display:flex;height:8px;border-radius:3px;overflow:hidden}
        .dm-ramp i{flex:1}
        .dm-at{position:absolute;top:-3px;bottom:-3px;min-width:3px;border-radius:2px;background:var(--cool);display:none}
        .dm-ticks{position:relative;height:15px;margin-top:3px;font-size:10.5px;color:var(--muted)}
        .dm-ticks span{position:absolute;top:0;transform:translateX(-50%)}
        .dm-ticks i{position:absolute;top:-3px;width:1px;height:3px;background:var(--faint)}
        .dm-sub{font-size:11.5px;line-height:1.4;color:var(--muted);margin:6px 0 0}
        .dm-rows{display:flex;flex-direction:column;gap:6px;margin-top:10px;padding-top:10px;border-top:1px solid var(--line)}
        .dm-row{display:flex;align-items:center;gap:8px}
        .dm-lab{font-size:12px;color:var(--muted);min-width:46px}
        .dm-seg{display:flex;gap:2px;padding:2px;border:1px solid var(--line);border-radius:9px;flex:1}
        .dm-seg button{flex:1;border:0;background:none;color:var(--muted);padding:2px 8px;border-radius:7px;cursor:pointer;font-size:12.5px;white-space:nowrap}
        .dm-seg button:hover{color:var(--text)}
        .dm-seg button.on{background:var(--text);color:var(--on)}
        .dm-row>kbd{min-width:42px;text-align:center}
        .dm-btn{height:28px;padding:0 10px;display:inline-flex;align-items:center;gap:6px;cursor:pointer;white-space:nowrap;border:1px solid var(--line);background:transparent;border-radius:8px;font-size:12.5px}
        .dm-btn:hover{border-color:rgba(255,255,255,.3);background:var(--sel)}
        .dm-btn.on{background:var(--text);color:var(--on);border-color:var(--text)}
        /* the pictures for a click fill the window, upright, side by side; X or the button goes back to the map */
        .dm-pics{position:absolute;inset:0;z-index:10001;display:none;flex-direction:column;padding:18px 20px 16px;border:0;border-radius:0;background:#121417}
        .dm-ph{display:flex;align-items:flex-end;justify-content:space-between;gap:16px;margin-bottom:14px}
        .dm-ph .dm-yr{margin-top:0}
        .dm-ph .dm-yr b{font-size:64px}
        .dm-ph .dm-yr span{font-size:16px;padding-bottom:3px}
        .dm-ph .dm-btn{height:36px;padding:0 14px;font-size:15px}
        .dm-ph .dm-btn kbd{font-size:12px}
        .dm-ph .dm-yr span em{font-style:normal;color:var(--text)}
        .dm-frames{position:relative;display:flex;gap:8px;flex:1;min-height:0}
        .dm-frames>*{flex:1;min-width:0;height:100%;border-radius:8px}
        .dm-frames img{display:block;width:100%;object-fit:cover}
        .dm-none{display:flex;align-items:center;justify-content:center;background:var(--glass-hi);color:var(--muted);font-size:16px;padding:8px;text-align:center}
        /* the guide: a bar (the ramp's yellow) under one picture at a time, the first, then the second, then the
           third, where it stays. Under it, each picture's label, and the time between two of them on a quiet line. */
        .dm-frames>.dm-box{position:absolute;top:auto;bottom:-13px;height:6px;flex:none;border-radius:3px;background:#fde725;pointer-events:none;transition:left .45s cubic-bezier(.4,0,.2,1)}
        .dm-guide{position:relative;display:flex;gap:8px;margin-top:26px;padding-top:38px}
        .dm-ln0{position:absolute;left:0;right:0;top:12px;height:2px;border-radius:1px;background:var(--faint)}
        .dm-stop{flex:1;min-width:0;text-align:center;font-size:19px;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;opacity:.5;transition:opacity .5s}
        .dm-stop.on{opacity:1}
        .dm-stop b{color:var(--text);font-weight:600;margin-right:9px}
        .dm-gap{position:absolute;top:0;height:26px;transform:translateX(-50%);padding:0 13px;border-radius:13px;background:#1b1e22;border:1px solid var(--line);font-size:14.5px;line-height:24px;color:var(--text);white-space:nowrap}
        /* reading: a running bar at the top and a note at the bottom */
        .dm-bar{position:absolute;left:0;right:0;top:0;height:3px;z-index:10002;overflow:hidden;pointer-events:none;opacity:0;transition:opacity .3s}
        .dm-bar.busy{opacity:1}
        .dm-bar i{position:absolute;top:0;height:3px;width:28%;background:linear-gradient(90deg,transparent,var(--text),transparent);animation:dm-run 1.2s ease-in-out infinite}
        @keyframes dm-run{0%{left:-28%}100%{left:100%}}
        .dm-msg{position:absolute;left:50%;transform:translateX(-50%);bottom:16px;z-index:10002;font-size:13px;color:var(--muted);padding:6px 11px;display:none;max-width:min(520px,calc(100% - 24px));background:var(--glass)}
        .dm-msg.err{color:#e69f00;user-select:text}
        @media (prefers-reduced-motion:reduce){.dm-box,.dm-stop{transition:none}.dm-bar i{animation:none;left:0;width:100%}}
        `;
        // the map's own controls live in the map widget's shadow root: the same glass there, and its
        // box-select button, not used here, hidden
        const MAP_CSS = `button[aria-label='Select BBox']{display:none!important}
        .maplibregl-ctrl-group{border:1px solid rgba(255,255,255,.12)!important;box-shadow:0 6px 22px rgba(0,0,0,.35)!important;border-radius:10px!important;background:rgba(26,29,33,.92)!important}
        .maplibregl-ctrl-group button+button{border-top-color:rgba(255,255,255,.12)!important}
        .maplibregl-ctrl button .maplibregl-ctrl-icon{filter:invert(1)}
        .maplibregl-ctrl-scale{background:rgba(26,29,33,.8)!important;color:#e6e9ec!important;border-color:#9ba5af!important;font:11px/1.4 "Instrument Sans",ui-sans-serif,system-ui,sans-serif!important}
        .maplibregl-ctrl-attrib{background:rgba(26,29,33,.8)!important;color:#9ba5af!important;font:11px/1.6 "Instrument Sans",ui-sans-serif,system-ui,sans-serif!important}
        .maplibregl-ctrl-attrib a{color:#9ba5af!important}
        .maplibregl-ctrl-attrib-button{filter:invert(1)}
        .lonboard-tooltip{background:#23272c!important;color:#e6e9ec!important;border:1px solid rgba(255,255,255,.12);border-radius:8px;padding:6px 10px!important;margin:10px 0 0 12px;box-shadow:0 4px 14px rgba(0,0,0,.35)!important;font:12.5px/1.45 "Instrument Sans",ui-sans-serif,system-ui,sans-serif;font-variant-numeric:tabular-nums;white-space:nowrap}
        .lonboard-tooltip *{background:transparent!important;border:0!important;color:#e6e9ec!important}
        .lonboard-tooltip table{border-spacing:0}
        .lonboard-tooltip td{padding:1px 0!important}
        .lonboard-tooltip td:first-child{color:#9ba5af!important;padding-right:12px!important}
        .lonboard-tooltip tr:first-child td:last-child{font-weight:600}`;
        const el_ = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html) e.innerHTML = html; return e; };
        // "5 months", "10 years 8 months": the time between two pictures
        const span = (days) => {
          if (days < 45) return days + (days === 1 ? " day" : " days");
          const m = Math.round(days / 30.44), y = Math.floor(m / 12), r = m % 12;
          const n = (v, w) => v + " " + w + (v === 1 ? "" : "s");
          return y ? n(y, "year") + (r ? " " + n(r, "month") : "") : n(m, "month");
        };
        function render({ model, el }) {
          const L = JSON.parse(model.get("legend"));
          if (!document.getElementById("dm-fit-font")) {
            const f = el_("link"); f.id = "dm-fit-font"; f.rel = "stylesheet"; f.href = FONTS; document.head.appendChild(f);
          }
          let css = document.getElementById("dm-fit-css");
          if (!css) { css = el_("style"); css.id = "dm-fit-css"; document.head.appendChild(css); }
          css.textContent = CSS;
          // the pane is the nearest element above this widget that also holds the map widget
          const host = el.getRootNode().host || el;
          let pane = host.parentElement;
          while (pane && pane.parentElement && pane.querySelectorAll("marimo-anywidget").length < 2) pane = pane.parentElement;
          pane.classList.add("dm-pane");

          // ---- the legend card: the area dug each month as bars over the color ramp, then the switches ----
          const N = L.ramp.length, W = 274, H = 50, bw = W / N;
          const top = Math.max(...L.sure.map((v, i) => v + L.faint[i]), 0.01);
          const monthOf = (i) => { const k = L.start[1] - 1 + i; return MON[k % 12] + " " + (L.start[0] + Math.floor(k / 12)); };
          let bars = "";
          for (let i = 0; i < N; i++) {
            const hf = H * L.faint[i] / top, hs = H * L.sure[i] / top, x = (i * bw).toFixed(2), w = (bw + 0.15).toFixed(2);
            const tip = "<title>" + monthOf(i) + ": " + L.sure[i].toFixed(1) + " ha dated to the month</title>";
            if (hf > 0.05) bars += "<rect class='f' data-i='" + i + "' x='" + x + "' y='" + (H - hf).toFixed(2) + "' width='" + w + "' height='" + hf.toFixed(2) + "'>" + tip + "</rect>";
            if (hs > 0.05) bars += "<rect class='s' data-i='" + i + "' x='" + x + "' y='" + (H - hf - hs).toFixed(2) + "' width='" + w + "' height='" + hs.toFixed(2) + "'>" + tip + "</rect>";
          }
          const ticks = L.years.map((y, k) => "<i style='left:" + (100 * y[1] / N) + "%'></i>" +
            (k % 2 === 0 ? "<span style='left:" + (100 * y[1] / N) + "%'>" + y[0] + "</span>" : "")).join("");
          const strip = L.ramp.map((c) => "<i style='background:" + c + "'></i>").join("");
          const card = el_("div", "dm-ui dm-card dm-glass",
            "<div class='dm-hd' title='fold or open this card'><span class='t'>" + L.title + "</span>" +
            "<i class='dm-hramp dm-ramp'>" + strip + "</i><button class='dm-cb'>" + CHEV + "</button></div>" +
            "<div class='dm-body'>" +
            "<div class='dm-yr'><b>" + L.total + "</b><span>hectares dug<br>" + L.place + "<br>" + L.span + "</span></div>" +
            "<div class='dm-cap'><span>Hectares dug each month</span><span>most: <em>" + L.peak + "</em></span></div>" +
            "<svg class='dm-bars' viewBox='0 0 " + W + " " + H + "' preserveAspectRatio='none'>" + bars + "</svg>" +
            "<div class='dm-rampw'><div class='dm-ramp'>" + strip + "</div><i class='dm-at'></i></div>" +
            "<div class='dm-ticks'>" + ticks + "</div>" +
            "<p class='dm-sub dm-more'>" + L.note + "</p>" +
            "<div class='dm-rows'>" +
            "<div class='dm-row'><span class='dm-lab'>Show</span><div class='dm-seg' data-k='s'><button data-v='0'>Dig dates</button>" +
            "<button data-v='1'>TCI</button></div><kbd>Space</kbd></div>" +
            "<div class='dm-row'><span class='dm-lab'>Pass</span><div class='dm-seg' data-k='b'><button data-v='latest'>Latest</button>" +
            "<button data-v='earliest'>Earliest</button></div><kbd>B</kbd></div>" +
            "<p class='dm-sub dm-more' data-k='shown' style='margin:0'></p>" +
            "<div class='dm-row dm-more' style='margin-top:2px'><button class='dm-btn' data-k='src'>Sources</button></div>" +
            "<p class='dm-sub dm-more' data-k='srcs' style='display:none'>" + L.sources + "</p>" +
            "</div></div>");
          pane.appendChild(card);
          const q = (k) => card.querySelector("[data-k='" + k + "']");
          // The card folds by a click on its head, and by itself while the pictures are up (it opens again as
          // it was when they are put away). Only a fold made with no pictures up is remembered.
          let folded = false, picsUp = false;
          try { folded = localStorage.getItem("dm-fold") === "1"; } catch (e) {}
          card.classList.toggle("collapsed", folded);
          card.querySelector(".dm-hd").onclick = () => {
            const on = card.classList.toggle("collapsed");
            if (picsUp) return;
            folded = on;
            try { localStorage.setItem("dm-fold", on ? "1" : "0"); } catch (e) {}
          };
          q("src").onclick = (e) => {
            const on = q("srcs").style.display === "none";
            q("srcs").style.display = on ? "block" : "none"; e.currentTarget.classList.toggle("on", on); e.currentTarget.blur();
          };
          // the month (or the year, when the month is not clear) of the spot clicked, lit in the bars and on the ramp
          const mark = (P) => {
            card.querySelectorAll(".dm-bars rect.hit").forEach((r) => r.classList.remove("hit"));
            const at = card.querySelector(".dm-at");
            if (!P || !P.steps) { at.style.display = "none"; return; }
            const [a, b] = P.steps;
            card.querySelectorAll(".dm-bars rect." + (P.sure ? "s" : "f")).forEach((r) => { const i = +r.dataset.i; if (i >= a && i <= b) r.classList.add("hit"); });
            at.style.cssText = "display:block;left:" + (100 * a / N) + "%;width:" + (100 * (b - a + 1) / N) + "%";
          };

          // ---- the pictures for the last click ----
          const pics = el_("div", "dm-ui dm-pics dm-glass");
          const bar = el_("div", "dm-bar", "<i></i>");
          const msg = el_("div", "dm-ui dm-msg dm-glass");
          pane.append(pics, bar, msg);
          const STEP = 1600;  // how long the bar rests under a picture, in ms
          let steps = [];
          const showPics = () => {
            const raw = model.get("panel");
            const P = raw ? JSON.parse(raw) : null;
            steps.forEach(clearTimeout); steps = [];
            bar.classList.toggle("busy", !!(P && P.loading));
            msg.classList.toggle("err", !!(P && P.error));
            msg.textContent = P && P.loading ? "Reading the Sentinel-2 passes for this spot" : P && P.error ? P.error : "";
            msg.style.display = msg.textContent ? "block" : "none";
            mark(P);
            const up = !!(P && P.frames);
            card.classList.toggle("tight", up);
            if (up !== picsUp) { picsUp = up; card.classList.toggle("collapsed", up || folded); }
            if (!P || !P.frames) { pics.style.display = "none"; pics.innerHTML = ""; return; }
            const n = P.frames.length;
            const frames = P.frames.map((f) => f.src ? "<img src='" + f.src + "' alt='" + f.label + ", " + f.date + "'>"
              : "<div class='dm-none'>No clear picture yet</div>").join("");
            // between two dated pictures, the time from one to the next, at the gap between them
            const at = (k) => "calc((100% + 8px) * " + (k + 0.5) + " / " + n + " - 4px)";
            let guide = "<i class='dm-ln0'></i>";
            P.frames.forEach((f, k) => {
              const g = P.frames[k + 1];
              if (g && f.day && g.day) guide += "<span class='dm-gap' style='left:" + at(k + 0.5) + "'>" + span(g.day - f.day) + " later</span>";
            });
            guide += P.frames.map((f) => "<div class='dm-stop'><b>" + f.label + "</b>" + (f.date || "no picture") + "</div>").join("");
            pics.innerHTML = "<div class='dm-ph'><div class='dm-yr'>" + (P.big ? "<b>" + P.big + "</b>" : "") +
              "<span><em>" + P.sub + "</em><br>" + P.note + "</span></div>" +
              "<button class='dm-btn' title='back to the map'>Back to the map <kbd>X</kbd></button></div>" +
              "<div class='dm-frames'>" + frames + "<i class='dm-box' style='width:calc((100% + 8px) / " + n + " - 8px)'></i></div><div class='dm-guide'>" + guide + "</div>";
            // the button (and X) empty the panel on the Python side too, so the next click on the map reads a new spot
            pics.querySelector("button").onclick = () => { model.set("panel", ""); model.save_changes(); };
            pics.style.display = "flex";
            // the bar: under the first picture, then one picture to the right every STEP, and it stays under the last
            const box = pics.querySelector(".dm-box"), stops = pics.querySelectorAll(".dm-stop");
            const go = (k) => {
              box.style.left = "calc((100% + 8px) * " + k + " / " + n + ")";
              stops.forEach((s, i) => s.classList.toggle("on", i === k));
            };
            go(0);
            for (let k = 1; k < n; k++) steps.push(setTimeout(() => go(k), STEP * k));
          };
          model.on("change:panel", showPics);
          showPics();
          const styleMap = () => pane.querySelectorAll("marimo-anywidget").forEach((w) => {
            if (!w.shadowRoot || w.shadowRoot.querySelector("#dm-map-css")) return;
            const st = el_("style"); st.id = "dm-map-css"; st.textContent = MAP_CSS;
            w.shadowRoot.appendChild(st);
          });
          styleMap();
          const styleTimer = setInterval(styleMap, 500);
          setTimeout(() => clearInterval(styleTimer), 20000);
          const resize = () => setTimeout(() => window.dispatchEvent(new Event("resize")), 40);
          const setFit = (on) => {
            pane.classList.toggle("dm-fit", on);
            document.documentElement.classList.toggle(FIT, on);
            resize();
          };
          const full = () => {
            if (document.fullscreenElement) document.exitFullscreen();
            else (pane.requestFullscreen || pane.webkitRequestFullscreen).call(pane);
          };
          // Two switches that do not touch each other. Space: the gray backdrop with the dig colors on it, or
          // the same pass in color with nothing on it. B: the latest whole pass or the earliest. The map itself
          // is redrawn on the Python side.
          const setColor = (on) => { model.set("in_color", on); model.save_changes(); };
          const setWhich = (v) => { model.set("which", v); model.save_changes(); };
          const showState = () => {
            q("shown").textContent = "Backdrop: " + model.get("shown") + ".";
            const color = model.get("in_color") ? "1" : "0", which = model.get("which");
            q("s").querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.v === color));
            q("b").querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.v === which));
          };
          model.on("change:which", showState); model.on("change:in_color", showState); model.on("change:shown", showState);
          showState();
          // blur after a click, or Space would press the focused button a second time
          q("s").querySelectorAll("button").forEach((b) => { b.onclick = () => { b.blur(); setColor(b.dataset.v === "1"); }; });
          q("b").querySelectorAll("button").forEach((b) => { b.onclick = () => { b.blur(); setWhich(b.dataset.v); }; });
          const onKey = (e) => {
            if (e.target && /INPUT|TEXTAREA/.test(e.target.tagName) || e.target.isContentEditable) return;
            if (e.metaKey || e.ctrlKey || e.altKey) return;
            if (e.key === "f" || e.key === "F") full();
            if (e.key === " ") { e.preventDefault(); setColor(!model.get("in_color")); }
            if (e.key === "b" || e.key === "B") setWhich(model.get("which") === "latest" ? "earliest" : "latest");
            if ((e.key === "x" || e.key === "X") && model.get("panel")) { model.set("panel", ""); model.save_changes(); }
          };
          const onFull = () => resize();  // F has no button on the card; the key still works
          window.addEventListener("keydown", onKey);
          document.addEventListener("fullscreenchange", onFull);
          setFit(true);
          return () => {
            window.removeEventListener("keydown", onKey);
            document.removeEventListener("fullscreenchange", onFull);
            document.documentElement.classList.remove(FIT);
            pane.classList.remove("dm-fit");
            clearInterval(styleTimer); steps.forEach(clearTimeout);
            card.remove(); pics.remove(); bar.remove(); msg.remove();
            model.off("change:panel", showPics);
            model.off("change:which", showState); model.off("change:in_color", showState); model.off("change:shown", showState);
          };
        }
        export default { render };
        """
    return (Fit,)


@app.cell
def _(BitmapLayer, CartoStyle, Fit, Map, MaplibreBasemap, NavigationControl, PLACE, RAMP, START, STEPS, ScaleControl,
      SolidPolygonLayer, backdrops, colors, corners, json, known, meta, mo, month_of, np, pictures, pixels, steps):
    # Three layers: the two backdrop pictures, both in the browser from the start, and the dig colors. B only
    # flips which picture is visible, so nothing is sent and the swap has no wait. Gray is the same picture
    # drawn without its color (a flag).
    # Each layer needs its own id for that. lonboard names a layer from its widget model's id, which marimo
    # does not give, so every picture layer would get the deck.gl id "undefined" and deck.gl, which tells
    # layers apart by id, would mix them up on every redraw (the picture flashes from one to the other on a
    # zoom). The map's script is read here and given a counter to fall back on where the model id is missing.
    _js = Map._esm.read_text() if hasattr(Map._esm, "read_text") else str(Map._esm)
    _id = "this.model.model_id"
    _own = '(this.model.model_id??(this.__dmId??=("dm-layer-"+(globalThis.__dmLayers=(globalThis.__dmLayers||0)+1))))'
    _view = "baseViewProps(){return{id:"
    _js = _js.replace(_id, _own).replace(_view + _own, _view + _id)  # layers only: the view keeps its id

    class _Map(Map):
        _esm = _js

    _GRAY = dict(desaturate=1.0, tint_color=[255, 255, 255])
    _COLOR = dict(desaturate=0.0, tint_color=[255, 255, 255])
    _pics = {_k: BitmapLayer(image=backdrops[_k][0], bounds=corners, visible=_k == "latest", **_GRAY)
             for _k in ("earliest", "latest")}
    _dug = SolidPolygonLayer.from_geopandas(pixels, get_fill_color=colors, pickable=True)
    _stack = [*_pics.values(), _dug]
    dig_map = _Map(_stack, basemap=MaplibreBasemap(mode="overlaid", style=CartoStyle.DarkMatter),
                  view_state={"longitude": meta["lon"], "latitude": meta["lat"], "zoom": 13.2}, height="100vh",
                  parameters={"depthCompare": "always"},  # layers draw in stack order, none fights another for the top
                  show_side_panel=False, show_tooltip=True,  # a hover says when; a click brings the pictures
                  # made here, not left to the default: the default controls are made once at import and a second
                  # browser session cannot find them. No full-screen control: F does that for the whole pane.
                  controls=(NavigationControl(), ScaleControl(position="bottom-right")))  # the legend has the bottom left
    # the legend's bars: hectares dug in each month (a pixel is 0.01 ha). Ground with a year but no clear month
    # is spread evenly over the months of its year and drawn fainter, as it is on the map.
    _mon = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    _name = lambda i: f"{_mon[(START[1] - 1 + i) % 12]} {START[0] + (START[1] - 1 + i) // 12}"
    _year = (START[1] - 1 + np.arange(STEPS)) // 12  # the year each step falls in, counted from START's
    _sure = np.bincount(steps[known], minlength=STEPS) * 0.01
    _by_year = np.bincount(_year[steps[~known]], minlength=_year.max() + 1) * 0.01
    _faint = _by_year[_year] / np.bincount(_year)[_year]
    _legend = {
        "title": "When the ground was dug", "place": PLACE, "start": list(START),
        "total": f"{_sure.sum() + _faint.sum():,.0f}", "span": f"{_name(0)} to {_name(STEPS - 1)}",
        "peak": f"{_sure.max():.0f} ha, {_name(int(_sure.argmax()))}",
        "sure": [round(float(v), 2) for v in _sure], "faint": [round(float(v), 2) for v in _faint],
        "ramp": ["#%02x%02x%02x" % tuple(int(v) for v in c) for c in RAMP],
        "years": [[y, 12 * (y - START[0]) - (START[1] - 1)] for y in range(START[0] + (START[1] > 1), START[0] + 1 + (STEPS + START[1] - 2) // 12)],
        "note": f"One color step per month. Fainter, on the map and in the bars: the {1 - known.mean():.0%} of dug ground "
                f"with a year but no clear month. Click the map for pictures before, during and after.",
        "sources": "Where: our own runs of the weights for Aug 2015 to Jul 2017 and for 2026, published yearly "
                   "embeddings for 2018 to 2025. Month: every clear Sentinel-2 pass. Pictures: Sentinel-2, 10 m.",
    }
    _fit = Fit(legend=json.dumps(_legend), shown=backdrops["latest"][1] + ", in gray")

    def _draw(*_):  # the picture in gray with the dig colors on it, or in color with nothing on it
        for _k, _v in (_COLOR if _fit.in_color else _GRAY).items():
            for _p in _pics.values():
                if getattr(_p, _k) != _v:
                    setattr(_p, _k, _v)
        for _k in sorted(_pics, key=lambda k: k != _fit.which):  # the wanted pass on first, then the other off
            if _pics[_k].visible != (_k == _fit.which):
                _pics[_k].visible = _k == _fit.which
        if _dug.visible == _fit.in_color:
            _dug.visible = not _fit.in_color
        _fit.shown = backdrops[_fit.which][1] + (", in color" if _fit.in_color else ", in gray")

    _fit.observe(_draw, names=["which", "in_color"])

    def _clicked(lonlat):
        if _fit.panel:  # the pictures are up: a click on the map below them puts them away
            _fit.panel = ""
            return
        _fit.panel = json.dumps({"loading": True})
        try:
            _p = pictures(*lonlat)
        except Exception as e:  # shown on the map, since a callback has nowhere else to report
            _p = {"error": f"Could not read the pictures: {e}"}
        if _p and _p.get("dug"):  # where the dig date sits on the legend: its month, or its whole year
            _s = int(np.clip(month_of(_p["dug"]), 0, STEPS - 1))
            _p["steps"] = [_s, _s] if _p["sure"] else [int(v) for v in np.nonzero(_year == _year[_s])[0][[0, -1]]]
        _fit.panel = json.dumps(_p) if _p else ""

    dig_map.on_click(_clicked)
    mo.vstack([_fit, dig_map], gap=0)
    return (dig_map,)


if __name__ == "__main__":
    app.run()
