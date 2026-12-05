"""Where the ground was dug and in which month, as a map: one 10 m pixel per square, colored by dig date.

The where and the year are the published yearly embeddings (scripts/area_years.py). The month is read from every
clear Sentinel-2 pass (scripts/dig_months.py). Colors are viridis cut into one step per month, darkest at January
2018, yellow at the latest month. Pixels with a year but no clear month are drawn fainter at the middle of their year.

Run: uv run --with marimo --with lonboard --with geopandas --with matplotlib marimo edit dig_months_map.py
The map opens filling the window. X or Esc goes back to the notebook, F is the browser's full screen.
"""
import marimo

app = marimo.App(width="full")


@app.cell
def _():
    import base64
    import datetime as dt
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
    from PIL import Image

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    import dig_months
    return (BitmapLayer, CartoStyle, Image, Map, MaplibreBasemap, SolidPolygonLayer, anywidget, base64, dig_months, dt,
            glob, gpd, io, json, matplotlib, mo, np, os, pyproj, shapely, traitlets)


@app.cell
def _():
    NAME = "ashburn"      # a square made by scripts/area_history.py, area_years.py and all_passes.py
    START = (2018, 1)     # the darkest color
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
    colors = np.concatenate([RAMP[_m], np.where(_ok, 235, 110)[:, None]], 1).astype(np.uint8)
    corners = [list(_to.transform(_x0 + _a * i + _b * j, _y0 + _d * i + _e * j))
               for i, j in ((0, meta["size"]), (0, 0), (meta["size"], 0), (meta["size"], meta["size"]))]
    return colors, corners, pixels


@app.cell
def _(Image, NAME, base64, glob, io, np):
    # backdrop: the least hazy summer pass of the latest year on disk, in gray so both ends of the ramp read on it
    _d = np.load(sorted(glob.glob(f"data/sites/{NAME}/passes_*.npz"))[-1])
    _summer = [i for i, s in enumerate(_d["dates"]) if 6 <= int(str(s)[5:7]) <= 9] or list(range(len(_d["dates"])))
    _i = min(_summer, key=lambda i: np.median(_d["img"][i, ..., 2]))
    _g = np.clip(_d["img"][_i, ..., :3].astype(np.float32).mean(-1) / 1e4 / 0.28, 0, 1) ** 0.8
    _buf = io.BytesIO()
    Image.fromarray((255 * (0.2 + 0.6 * _g)).astype(np.uint8)).convert("RGB").save(_buf, format="PNG")
    backdrop = "data:image/png;base64," + base64.b64encode(_buf.getvalue()).decode()
    backdrop_date = str(_d["dates"][_i])
    return backdrop, backdrop_date


@app.cell
def _(anywidget, traitlets):
    class Fit(anywidget.AnyWidget):
        """Legend and the fit-to-window switch for the map shown beside it in the same cell."""
        legend = traitlets.Unicode("{}").tag(sync=True)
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
          box.style.cssText = "position:absolute;left:12px;bottom:44px;z-index:10000;background:rgba(20,20,24,.88);" +
            "color:#eee;font:12px/1.35 system-ui,sans-serif;padding:10px 12px;border-radius:6px;width:380px";
          const bar = L.ramp.map((c) => "<i style='flex:1;background:" + c + "'></i>").join("");
          const ticks = L.years.map((y) => "<span style='position:absolute;left:" + (100 * y[1] / L.ramp.length) +
            "%'>" + y[0] + "</span>").join("");
          box.innerHTML = "<div style='font-weight:600;margin-bottom:6px'>" + L.title + "</div>" +
            "<div style='display:flex;height:12px'>" + bar + "</div>" +
            "<div style='position:relative;height:16px;font-size:11px'>" + ticks + "</div>" +
            "<div style='color:#bbb;margin-top:4px'>" + L.note + "</div>" +
            "<div style='margin-top:8px;display:flex;gap:6px'>" +
            "<button data-k='x'>X: notebook view</button><button data-k='f'>F: full screen</button></div>";
          box.querySelectorAll("button").forEach((b) => { b.style.cssText =
            "background:#333;color:#eee;border:0;border-radius:4px;padding:3px 8px;font:11px system-ui;cursor:pointer"; });
          pane.appendChild(box);
          const resize = () => setTimeout(() => window.dispatchEvent(new Event("resize")), 40);
          let fit = false;
          const setFit = (on) => {
            fit = on;
            pane.classList.toggle("dm-fit", on);
            document.documentElement.classList.toggle(FIT, on);
            box.querySelector("[data-k='x']").textContent = on ? "X: notebook view" : "X: fill the window";
            resize();
          };
          const full = () => {
            if (document.fullscreenElement) document.exitFullscreen();
            else (pane.requestFullscreen || pane.webkitRequestFullscreen).call(pane);
          };
          const onKey = (e) => {
            if (e.target && /INPUT|TEXTAREA/.test(e.target.tagName) || e.target.isContentEditable) return;
            if (e.metaKey || e.ctrlKey || e.altKey) return;
            if (e.key === "x" || e.key === "X") setFit(!fit);
            else if (e.key === "Escape" && fit && !document.fullscreenElement) setFit(false);
            else if (e.key === "f" || e.key === "F") full();
          };
          box.querySelector("[data-k='x']").onclick = () => setFit(!fit);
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
          };
        }
        export default { render };
        """
    return (Fit,)


@app.cell
def _(BitmapLayer, CartoStyle, Fit, Map, MaplibreBasemap, NAME, RAMP, START, STEPS, SolidPolygonLayer, backdrop,
      backdrop_date, colors, corners, day, json, meta, mo, pixels, sure):
    _layers = [
        BitmapLayer(image=backdrop, bounds=corners),
        SolidPolygonLayer.from_geopandas(pixels, get_fill_color=colors, pickable=True),
    ]
    dig_map = Map(_layers, basemap=MaplibreBasemap(mode="overlaid", style=CartoStyle.DarkMatter),
                  view_state={"longitude": meta["lon"], "latitude": meta["lat"], "zoom": 13.2}, height="100vh")
    _legend = {
        "title": f"{NAME}: when the ground was dug",
        "ramp": ["#%02x%02x%02x" % tuple(int(v) for v in c) for c in RAMP],
        "years": [[START[0] + k, 12 * k] for k in range((STEPS + 11) // 12)],
        "note": f"One step per month. Where: published yearly embeddings. Month: Sentinel-2 passes. Fainter pixels "
                f"({1 - sure[day > 0].mean():.0%}) have a year but no clear month. "
                f"Backdrop: Sentinel-2, {backdrop_date}.",
    }
    mo.vstack([Fit(legend=json.dumps(_legend)), dig_map], gap=0)
    return (dig_map,)


if __name__ == "__main__":
    app.run()
