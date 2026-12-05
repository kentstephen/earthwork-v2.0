"""Where the ground was dug and in which month, as a map: one 10 m pixel per square, colored by dig date.

The where and the year are the published yearly embeddings (scripts/area_years.py) and, before and after them, our
own runs of the weights (scripts/box_now.py). The month is read from every clear Sentinel-2 pass
(scripts/dig_months.py). Colors are viridis cut into one step per month, darkest at START, yellow at the latest month. Pixels with a year but no clear month are drawn fainter at the middle of their year.

Click anywhere on the map for three Sentinel-2 pictures of that spot: before the dig date, at it, and the most recent.
The pictures are read from the passes on disk at the moment of the click (up to six years of passes stay in memory,
about 1.5 GB).

Run: uv run --with marimo --with lonboard --with geopandas --with matplotlib marimo edit dig_months_map.py
The map fills the window. F is the browser's full screen.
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
    from lonboard import BitmapLayer, Map, ScatterplotLayer, SolidPolygonLayer
    from lonboard.basemap import CartoStyle, MaplibreBasemap
    from lonboard.controls import NavigationControl, ScaleControl
    from PIL import Image, ImageDraw

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    import dig_months
    return (BitmapLayer, CartoStyle, Image, ImageDraw, Map, MaplibreBasemap, NavigationControl, ScaleControl,
            ScatterplotLayer, SolidPolygonLayer,
            anywidget, base64, dig_months, dt, functools, glob, gpd, io, json, matplotlib, mo, np, os, pyproj, shapely,
            traitlets)


@app.cell
def _():
    NAME = "ashburn-box"  # a square made by scripts/area_history.py, area_years.py and all_passes.py
    START = (2015, 11)    # the darkest color: the first month the pictures can date a dig
    return NAME, START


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
        {"dug": [d.strftime("%b %Y") if k else f"{d.year}, month not clear" for d, k in zip(_dates, _ok)],
         "first lit in the yearly embeddings": first[_r, _c].astype(int)},
        geometry=shapely.polygons(np.stack([_lon, _lat], -1)), crs="EPSG:4326")
    _m = np.clip([month_of(v) for v in day[_r, _c]], 0, STEPS - 1)
    colors = np.concatenate([RAMP[_m], np.where(_ok, 205, 100)[:, None]], 1).astype(np.uint8)
    corners = [list(_to.transform(_x0 + _a * i + _b * j, _y0 + _d * i + _e * j))
               for i, j in ((0, meta["size"]), (0, 0), (meta["size"], 0), (meta["size"], meta["size"]))]
    return colors, corners, pixels


@app.cell
def _(Image, NAME, base64, glob, io, np):
    # four backdrops: the most recent and the first pass that cover the whole square clear, each in gray (both
    # ends of the ramp read on it) and in color.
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
            for i in order(range(len(d["dates"]))):
                scl = d["scl"][i]
                if (d["snow"][i] < 0.05 and not (scl == 0).any() and np.isin(scl, (1, 8, 9, 10)).mean() < 0.02
                        and np.median(d["img"][i, ..., 2]) < 2500):
                    got.append((d["img"][i, ..., :3].astype(np.float32), str(d["dates"][i])))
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
    backdrops = {}
    for _k, (_rgb, _date) in (("latest", _late), ("earliest", _early)):
        _what = f"the {_k} whole clear Sentinel-2 pass, {_date}"
        backdrops[_k, False] = (_url((255 * (0.2 + 0.6 * _rgb.mean(-1))).astype(np.uint8)), _what + ", in gray")
        backdrops[_k, True] = (_url((255 * _rgb).astype(np.uint8)), _what + ", in color")
    return (backdrops,)


@app.cell
def _(Image, ImageDraw, NAME, base64, day, dt, first, functools, glob, io, meta, np, os, pyproj, sure):
    # before, during and after pictures for a clicked spot, read from the Sentinel-2 passes on disk
    CHIP = 80    # pixels across a picture (800 m)
    ZOOM = 4     # each 10 m pixel is drawn this many screen pixels wide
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
        im = Image.fromarray((255 * rgb).astype(np.uint8)).resize((CHIP * ZOOM, CHIP * ZOOM), Image.BICUBIC)
        x, y = (mark[1] + 0.5) * ZOOM, (mark[0] + 0.5) * ZOOM
        ImageDraw.Draw(im).ellipse([x - 14, y - 14, x + 14, y + 14], outline=(0, 229, 255), width=2)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    def pictures(lon, lat):
        """The panel for a click: a title and three dated pictures. None when the click is off the square."""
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
        r0, c0 = int(np.clip(r - CHIP // 2, 0, n - CHIP)), int(np.clip(c - CHIP // 2, 0, n - CHIP))
        win = (slice(r0, r0 + CHIP), slice(c0, c0 + CHIP))
        t0, t1 = dt.date(min(_files), 1, 1).toordinal(), dt.date(max(_files), 12, 31).toordinal()
        if day[r, c]:
            dug = int(day[r, c])
            when = dt.date.fromordinal(dug)
            title = (f"Dug {when.strftime('%B %Y')}" if sure[r, c]
                     else f"Dug in {int(first[r, c])}, month not clear (pictures taken around midyear)")
            asks = [("Before", dug - 90, dug - 420, dug - 45, t0), ("During", dug, dug, dug + 75, dug - 30),
                    ("Latest", t1, dug + 76, t1, dug + 76)]  # after: the most recent clear picture
        else:
            title = "No digging on the map here"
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
                           "src": _png(got[1], (r - r0, c - c0)) if got else ""})
        return {"title": title, "frames": frames,
                "note": f"Sentinel-2, 10 m pixels, {CHIP * 10} m across. The ring is the spot clicked."}
    return (pictures,)


@app.cell
def _(anywidget, traitlets):
    class Fit(anywidget.AnyWidget):
        """Legend and the fit-to-window switch for the map shown beside it in the same cell."""
        legend = traitlets.Unicode("{}").tag(sync=True)
        panel = traitlets.Unicode("").tag(sync=True)  # the pictures for the last click, as JSON
        which = traitlets.Unicode("latest").tag(sync=True)  # the backdrop pass: latest or earliest
        in_color = traitlets.Bool(False).tag(sync=True)  # the backdrop in color; gray otherwise
        shown = traitlets.Unicode("").tag(sync=True)  # what the backdrop is, for the legend
        _esm = """
        const FIT = "dm-fit-on";
        const HIDE = ["notebook-actions-dropdown", "cell-actions-button", "drag-button", "expand-output-button",
          "fullscreen-output-button", "chrome-sidebar", "chrome-footer", "chrome-controls-top-right",
          "chrome-controls-bottom-right"];
        function render({ model, el }) {
          const L = JSON.parse(model.get("legend"));
          let css = document.getElementById("dm-fit-css");
          if (!css) {
            css = document.createElement("style"); css.id = "dm-fit-css";
            css.textContent = HIDE.map((t) => "html." + FIT + " [data-testid='" + t + "']").join(",") +
              ",html." + FIT + " div[class*='top-[25vh]']{display:none!important}html." + FIT + "{overflow:hidden}" +
              ".dm-pane{position:relative}.dm-pane.dm-fit{position:fixed!important;inset:0;z-index:9999;margin:0;" +
              "padding:0;max-width:none;background:#111}";
            document.head.appendChild(css);
          }
          // the pane is the nearest element above this widget that also holds the map widget
          const host = el.getRootNode().host || el;
          let pane = host.parentElement;
          while (pane && pane.parentElement && pane.querySelectorAll("marimo-anywidget").length < 2) pane = pane.parentElement;
          pane.classList.add("dm-pane");
          const box = document.createElement("div");
          box.style.cssText = "position:absolute;left:12px;bottom:12px;z-index:10000;background:rgba(20,20,24,.88);" +
            "color:#eee;font:12px/1.35 system-ui,sans-serif;padding:10px 12px;border-radius:6px;width:380px";
          const bar = L.ramp.map((c) => "<i style='flex:1;background:" + c + "'></i>").join("");
          const ticks = L.years.map((y) => "<span style='position:absolute;left:" + (100 * y[1] / L.ramp.length) +
            "%'>" + y[0] + "</span>").join("");
          box.innerHTML = "<div style='font-weight:600;margin-bottom:6px'>" + L.title + "</div>" +
            "<div style='display:flex;height:12px'>" + bar + "</div>" +
            "<div style='position:relative;height:16px;font-size:11px'>" + ticks + "</div>" +
            "<div style='color:#bbb;margin-top:4px'>" + L.note + "</div>" +
            "<div data-k='shown' style='color:#eee;margin-top:4px'></div>" +
            "<div style='margin-top:8px;display:flex;gap:6px;flex-wrap:wrap'>" +
            "<button data-k='s'>Space: color picture</button><button data-k='b'>B: earliest picture</button>" +
            "<button data-k='f'>F: full screen</button></div>";
          box.querySelectorAll("button").forEach((b) => { b.style.cssText =
            "background:#333;color:#eee;border:0;border-radius:4px;padding:3px 8px;font:11px system-ui;cursor:pointer"; });
          pane.appendChild(box);
          // the pictures for the last click: a strip across the top, as wide as the window
          const pics = document.createElement("div");
          pics.style.cssText = "position:absolute;left:0;right:0;top:0;z-index:10001;background:rgba(20,20,24,.94);" +
            "color:#eee;font:12px/1.35 system-ui,sans-serif;padding:8px 10px 10px;display:none;box-sizing:border-box";
          // the pictures are square; on a short window they are cut top and bottom so some map stays below them
          const TALL = "height:min(calc((100vw - 36px) / 3), 62vh)";
          pane.appendChild(pics);
          const showPics = () => {
            const raw = model.get("panel");
            if (!raw) { pics.style.display = "none"; return; }
            const P = JSON.parse(raw);
            const frames = (P.frames || []).map((f) => "<div style='flex:1;min-width:0'>" +
              "<div style='margin-bottom:3px'><b>" + f.label + "</b>" + (f.date ? " &middot; " + f.date : "") + "</div>" +
              (f.src ? "<img src='" + f.src + "' style='display:block;width:100%;" + TALL + ";object-fit:cover;border-radius:3px'>"
                     : "<div style='" + TALL + ";display:flex;align-items:center;justify-content:center;" +
                       "background:#2a2a30;color:#aaa;border-radius:3px;padding:8px;text-align:center'>No clear picture yet</div>") +
              "</div>").join("");
            pics.innerHTML = "<div style='display:flex;align-items:baseline;gap:12px;margin-bottom:6px'>" +
              "<div style='font-weight:600;font-size:13px;flex:1'>" + P.title + "</div>" +
              "<button style='background:#333;color:#eee;border:0;border-radius:4px;padding:2px 8px;" +
              "font:11px system-ui;cursor:pointer'>Clear</button></div>" +
              (frames ? "<div style='display:flex;gap:8px'>" + frames + "</div>" : "") +
              (P.note ? "<div style='color:#bbb;margin-top:6px'>" + P.note + "</div>" : "");
            // Clear empties the panel on the Python side too, which also takes the ring off the map
            pics.querySelector("button").onclick = () => { model.set("panel", ""); model.save_changes(); };
            pics.style.display = "block";
          };
          model.on("change:panel", showPics);
          showPics();
          // the map's own box-select button is not used here; it lives in the map widget's shadow root
          const hideBox = () => pane.querySelectorAll("marimo-anywidget").forEach((w) => {
            if (!w.shadowRoot || w.shadowRoot.querySelector("#dm-no-bbox")) return;
            const st = document.createElement("style"); st.id = "dm-no-bbox";
            st.textContent = "button[aria-label='Select BBox']{display:none!important}";
            w.shadowRoot.appendChild(st);
          });
          hideBox();
          const hideTimer = setInterval(hideBox, 500);
          setTimeout(() => clearInterval(hideTimer), 20000);
          const resize = () => setTimeout(() => window.dispatchEvent(new Event("resize")), 40);
          let fit = false;
          const setFit = (on) => {
            fit = on;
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
          const space = () => { model.set("in_color", !model.get("in_color")); model.save_changes(); };
          const flipB = () => { model.set("which", model.get("which") === "latest" ? "earliest" : "latest"); model.save_changes(); };
          const showState = () => {
            box.querySelector("[data-k='shown']").textContent = "Backdrop: " + model.get("shown") + ".";
            const on = "#5b6ee1", off = "#333";
            const color = model.get("in_color"), early = model.get("which") === "earliest";
            box.querySelector("[data-k='s']").style.background = color ? on : off;
            box.querySelector("[data-k='s']").textContent = color ? "Space: dig colors" : "Space: color picture";
            box.querySelector("[data-k='b']").style.background = early ? on : off;
            box.querySelector("[data-k='b']").textContent = early ? "B: latest picture" : "B: earliest picture";
          };
          model.on("change:which", showState); model.on("change:in_color", showState); model.on("change:shown", showState);
          showState();
          // blur after a click, or Space would press the focused button a second time
          box.querySelector("[data-k='s']").onclick = (e) => { e.currentTarget.blur(); space(); };
          box.querySelector("[data-k='b']").onclick = (e) => { e.currentTarget.blur(); flipB(); };
          const onKey = (e) => {
            if (e.target && /INPUT|TEXTAREA/.test(e.target.tagName) || e.target.isContentEditable) return;
            if (e.metaKey || e.ctrlKey || e.altKey) return;
            if (e.key === "f" || e.key === "F") full();
            if (e.key === " ") { e.preventDefault(); space(); }
            if (e.key === "b" || e.key === "B") flipB();
          };
          box.querySelector("[data-k='f']").onclick = full;
          window.addEventListener("keydown", onKey);
          document.addEventListener("fullscreenchange", resize);
          setFit(true);
          return () => {
            window.removeEventListener("keydown", onKey);
            document.removeEventListener("fullscreenchange", resize);
            document.documentElement.classList.remove(FIT);
            pane.classList.remove("dm-fit");
            box.remove();
            clearInterval(hideTimer);
            pics.remove();
            model.off("change:panel", showPics);
            model.off("change:which", showState); model.off("change:in_color", showState); model.off("change:shown", showState);
          };
        }
        export default { render };
        """
    return (Fit,)


@app.cell
def _(BitmapLayer, CartoStyle, Fit, Map, MaplibreBasemap, NAME, NavigationControl, RAMP, START, STEPS, ScaleControl,
      ScatterplotLayer,
      SolidPolygonLayer, backdrops, colors, corners, day, gpd, json, meta, mo, pictures, pixels,
      shapely, sure):
    # Every layer is on the map from the start and only a `visible` flag is flipped, so a swap is a redraw of
    # what the browser already holds (taking a layer off and putting it back sends its data again, and the dig
    # colors would arrive after the backdrop). The color pictures lie over the dig colors, so Space is one flag
    # on one layer and there is no in-between frame: gray latest, gray earliest, dig colors, color latest,
    # color earliest, ring.
    _under = {k: BitmapLayer(image=v[0], bounds=corners, visible=k == ("latest", False)) for k, v in backdrops.items()}
    _dug = SolidPolygonLayer.from_geopandas(pixels, get_fill_color=colors, pickable=True)
    _ring = []  # the ring at the spot clicked, while its pictures are up
    _stack = [_under["latest", False], _under["earliest", False], _dug, _under["latest", True], _under["earliest", True]]
    dig_map = Map(_stack, basemap=MaplibreBasemap(mode="overlaid", style=CartoStyle.DarkMatter),
                  view_state={"longitude": meta["lon"], "latitude": meta["lat"], "zoom": 13.2}, height="100vh",
                  show_side_panel=False,  # the pictures panel carries the dig date
                  # made here, not left to the default: the default controls are made once at import and a second
                  # browser session cannot find them. No full-screen control: F does that for the whole pane.
                  controls=(NavigationControl(), ScaleControl(position="bottom-right")))  # the legend has the bottom left
    _legend = {
        "title": f"{NAME}: when the ground was dug",
        "ramp": ["#%02x%02x%02x" % tuple(int(v) for v in c) for c in RAMP],
        "years": [[y, 12 * (y - START[0]) - (START[1] - 1)] for y in range(START[0] + (START[1] > 1), START[0] + 1 + (STEPS + START[1] - 2) // 12)],
        "note": f"One step per month, from {'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split()[START[1] - 1]} {START[0]}. Where: our own runs of the weights "
                f"for Aug 2015 to Jul 2017 and for 2026, published yearly embeddings for 2018 to 2025. Month: Sentinel-2 passes. Fainter pixels ({1 - sure[day > 0].mean():.0%}) have a year "
                f"but no clear month. "
                f"Click anywhere for pictures before, during and after; click Clear or the map below them to put them away.",
    }
    _fit = Fit(legend=json.dumps(_legend), shown=backdrops["latest", False][1])

    def _draw(*_):  # which pictures show; the dig colors stay on and a color picture covers them
        _k = (_fit.which, _fit.in_color)
        _early = _fit.which == "earliest"
        _want = {("earliest", False): _early, ("latest", True): _fit.in_color and not _early,
                 ("earliest", True): _fit.in_color and _early}
        for _j in sorted(_want, key=lambda j: not _want[j]):  # turn on before turning off, so nothing blinks through
            if _under[_j].visible != _want[_j]:
                _under[_j].visible = _want[_j]
        _fit.shown = backdrops[_k][1]

    _fit.observe(_draw, names=["which", "in_color"])

    def _clicked(lonlat):
        if _fit.panel:  # the pictures are up: a click on the map below them puts them away
            _fit.panel = ""
            return
        _fit.panel = json.dumps({"title": "Reading the pictures..."})
        try:
            _p = pictures(*lonlat)
        except Exception as e:  # shown in the panel, since a callback has nowhere else to report
            _p = {"title": f"Could not read the pictures: {e}"}
        _fit.panel = json.dumps(_p) if _p else ""
        if _p:  # a ring on the map at the spot clicked
            _spot = gpd.GeoDataFrame(geometry=[shapely.Point(*lonlat)], crs="EPSG:4326")
            _ring[:] = [ScatterplotLayer.from_geopandas(
                _spot, filled=False, stroked=True, get_line_color=[0, 229, 255], get_radius=60,
                line_width_min_pixels=2)]
            dig_map.layers = _stack + _ring

    def _cleared(change):
        if not change["new"]:  # no pictures, no ring
            _ring.clear()
            dig_map.layers = _stack

    _fit.observe(_cleared, names="panel")
    dig_map.on_click(_clicked)
    mo.vstack([_fit, dig_map], gap=0)
    return (dig_map,)


if __name__ == "__main__":
    app.run()
