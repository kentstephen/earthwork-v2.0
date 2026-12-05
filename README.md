# earthwork-v2.0

> **Experimental. Developed with Claude (Anthropic's Claude Code).** The code and findings here are research notes
> from a few small test sites, not a finished or validated product. Expect rough edges and treat every number as
> provisional.

Can open model weights extend a ground-disturbance ("earthwork") detector past the last year of published satellite
embeddings?

Published annual embeddings (AlphaEarth, TESSERA, OlmoEarth) stop at 2025. This project runs the open
[OlmoEarth v1.3 Base](https://huggingface.co/allenai/OlmoEarth-v1_3-Base) weights on a laptop to make embeddings for
later dates, checks that they match the published
[OlmoEarth v1.3 embeddings](https://source.coop/olmoearth/olmoearth-v1-3-embeddings) where both exist, and scores
digging, grading and building between a published year and a self-made later one.

## The core idea: keep more integers

The published embedding keeps one set of integers per pixel per year. Inside the model the twelve periods of the
year stay separate until the last step, which blends them into that one set. This project also runs the last step
once per period, with the same weights and no retraining, and keeps a small extra set of integers per period beside
the yearly one. The yearly integers say where something changed and in which year; the extra per-period integers
carry the seasons and the month; Sentinel-2 pictures check both. The scripts call this the month read
(`scripts/month_read.py`).

Results so far are in [FINDINGS.md](FINDINGS.md).

## What is here

| File | What it does |
|---|---|
| `scripts/provenance.py` | Looks up the exact scenes behind a published embedding window (the dataset's provenance tables). |
| `scripts/pick.py` | Picks scenes for dates the provenance tables do not cover: twelve 30-day periods ending on a given day. |
| `scripts/inputs.py` | Builds the model's Sentinel-2 and Sentinel-1 inputs for a small square from windowed remote reads, and reads the published embeddings for the same pixels. |
| `scripts/landsat_l1.py` | Adds the Landsat Collection 2 Level-1 input from the requester-pays `usgs-landsat` bucket (small windows). |
| `scripts/landsat_hls.py` | A free stand-in for Landsat made from HLS L30. It lowered agreement with the published embeddings; kept for the record. |
| `scripts/local_attention.py` | A memory-light version of the model's Searchlight attention so it runs without a CUDA GPU. |
| `scripts/embed.py` | Runs the model and compares the result with the published embedding. |
| `scripts/score.py` | Digging score between two embeddings, using `models/olmo_earthwork.json`. |
| `scripts/look.py` | Side-by-side picture: Sentinel-2 before, after, and the score map. |
| `scripts/run_site.sh` | One site end to end. |
| `scripts/month_read.py` | Reads the months out of a full-year run one period at a time, kept only where the yearly digging model lights. |
| `scripts/month_sharp.py` | Plants a change with a known date and shows which periods the model puts it in. |
| `scripts/month_fine.py` | The same read and check with periods shorter than 30 days. |
| `scripts/teach_set.py` | Rebuilds the digging model's teaching data as whole grids: 27 US repeat-lidar sites, 10 km each. |
| `scripts/fit_v2.py` | Compares candidate digging models on that set, each site scored by models taught without it. |
| `scripts/export_v2.py` | Writes `models/olmo_earthwork_v2.json`: the shipped recipe with farms, marsh and storm taught as not digging. |
| `scripts/v2_check.py` | The shipped model and v2 side by side on the squares on disk. |
| `scripts/area_years.py` | A square read year by year: v2 on every pair of neighboring published years, with the first year each pixel lights. |
| `scripts/year_pictures.py` | One clear summer Sentinel-2 picture a year for a square, to check the year-by-year read by eye. |
| `scripts/area_history.py` | Every published year of the embedding for a new square, by its center point. |
| `scripts/area_lidar.py` | Lidar height change on a square from `area_history.py`, where 3DEP flew it twice. |
| `scripts/all_passes.py` | Every usable Sentinel-2 pass over a square, year by year, to date digging to the month by the pictures. |
| `scripts/block_months.py` | The month the ground opens in each block of the year map, from the greenness of every clear pass, with picture strips (any block over any dates), one summer picture a year per block, and the lidar's share of each block. |
| `scripts/now_picture.py` | Our own latest year at a square against the published 2025, with and without radar, beside the Sentinel-2 mosaics of both years. |
| `scripts/dig_date_map.py` | A map of when each block was dug: the year map's blocks colored by the date ground work is first seen in the pictures. |
| `scripts/month_at_block.py` | The month read inside named blocks, period by period, beside ground the year map never lights. |
| `scripts/dig_months.py` | The month the ground opens for every pixel the year map lights, from the fall in greenness across all clear Sentinel-2 passes. |
| `dig_months_map.py` | marimo notebook: the dig month of every lit pixel on a lonboard map, viridis with one step per month, filling the window, from November 2015 to the latest pass. The legend is a card with the hectares dug each month as bars over the ramp. A hover over dug ground says when it was dug. A click fills the window with before, during and latest Sentinel-2 pictures of the spot, a yellow bar moving under them one at a time, and X goes back to the map; Space swaps the gray backdrop with the dig colors for the same pass in color, B goes back and forth between the latest and the earliest whole pass. |
| `scripts/early_check.py` | What our own 2015/16 against 2016/17 lit over the Ashburn box, set against the greenness in the pictures of the two years. |
| `scripts/missed_digs.py` | Ground the pictures show cleared, set against what the year map lit: what the map misses. |
| `scripts/box_squares.py`, `scripts/run_box_landsat.sh`, `scripts/run_box_embed.sh`, `scripts/box_now.py` | Our own latest year over a box: tile it with 1.28 km squares, read Landsat, run the model, score against the last published year and stitch. |
| `scripts/neighborhood.py` | A first neighborhood test on the lidar squares, and the shipped score averaged over a neighborhood. |
| `scripts/smoke.py` | Checks that the model loads and that the local attention matches the package's reference. |

`models/olmo_earthwork.json` is a logistic regression on `[before, after, before*after, (after-before)^2]` of unit
64-dimensional OlmoEarth vectors, fitted on repeat-lidar digging sites in the US, with a gate on plain change and a
cutoff of 0.64.

## Running it

Needs [uv](https://docs.astral.sh/uv/), Python 3.12 or newer, and about 20 GB of GPU or unified memory for a
1.28 km square with all three sensors. Developed on an Apple M3 Max (MPS).

```bash
uv sync

# the weights (about 785 MB) are not in this repo
uv run python -c "from huggingface_hub import hf_hub_download as d; [d('allenai/OlmoEarth-v1_3-Base', f, local_dir='data/weights/olmoearth-v1_3-base') for f in ('config.json', 'weights.pth')]"

uv run python scripts/smoke.py 24 cpu both        # local attention vs the reference
scripts/run_site.sh suzhou 31.3859 120.4283       # 2025 from published scenes, 2026 from picked scenes, scores
```

Landsat needs AWS credentials for the requester-pays bucket, in a `.env` file that is never committed:

```
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
AWS_REQUEST_PAYER=requester
```

One site-year is about 130 small window reads. Without credentials, `inputs.py` and `embed.py` still run on
Sentinel-2 and Sentinel-1 alone, with a looser match to the published embeddings.

Everything downloaded or cached lands in `data/`, which is gitignored.

## Builds on

Earlier projects this one draws its method, labels and comparisons from:

- [aef-earthwork](https://github.com/kentstephen/aef-earthwork): the original detector on AlphaEarth embeddings,
  taught by repeat-lidar elevation differences, and the abroad site list (Kolwezi, Mobimbi, Xiong'an).
- [aef-earthwork-web](https://github.com/kentstephen/aef-earthwork-web): the in-browser version.
- [aef-tessera-earthwork](https://github.com/kentstephen/aef-tessera-earthwork): AlphaEarth compared and combined
  with TESSERA, and the worldwide lidar sites.
- [aef-tessera-overture](https://github.com/kentstephen/aef-tessera-overture): where OlmoEarth v1.3 was fitted on the
  US lidar sites. `models/olmo_earthwork.json` comes from there.
- [aef-biomass](https://github.com/kentstephen/aef-biomass): land cover, canopy height and biomass heads on the same
  embeddings, and the finding that the detector cannot tell clearing from digging.
- [embeddings-wetlands-finder](https://github.com/kentstephen/embeddings-wetlands-finder): wetland and water heads
  with terrain features.

Outside code read to match the published recipe:

- [allenai/olmoearth_pretrain](https://github.com/allenai/olmoearth_pretrain): the model and its Searchlight
  inference (`olmoearth_pretrain/nn/searchlight.py`).
- [allenai/rslearn](https://github.com/allenai/rslearn): how the imagery is mosaicked and normalized for the model.

## Data and model credits

- OlmoEarth v1.3 Base weights and embeddings: Allen Institute for AI, under the OlmoEarth Artifact License. The
  `olmoearth_pretrain` package is pinned to a specific commit in `pyproject.toml`.
- Sentinel-2 L2A and Sentinel-1 RTC: Copernicus data, read from Microsoft Planetary Computer.
- Landsat Collection 2 Level-1: USGS.
- HLS L30: NASA, read from Microsoft Planetary Computer.
