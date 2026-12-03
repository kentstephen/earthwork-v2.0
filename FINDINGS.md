# Findings

Experimental notes, developed with Claude. Small test squares at a handful of sites; every number is provisional.
All times US Eastern. Last updated 2026-12-03.

## Summary

- The open OlmoEarth v1.3 Base weights run on a laptop (Apple M3 Max, MPS) and reproduce the published 2025
  embedding almost exactly when fed the same Sentinel-2, Sentinel-1 and Landsat scenes: cosine .9999, with 54 to 63%
  of the stored int8 values identical.
- A self-made 2026 embedding, scored against the published 2025 with the existing digging model, lit a site known to
  have been built on in 2026 (Suzhou W) and stayed at zero where nothing changed.
- Landsat matters for the match. HLS is not a substitute for it.
- Not shown yet: small or subtle digs, cloudy tropics, mines. Runs for Xiong'an, Kolwezi and Mobimbi were in
  progress when this was written.

## 1. Why OlmoEarth

On the US repeat-lidar digging sites (4 folds of held-out sites, from
[aef-tessera-overture](https://github.com/kentstephen/aef-tessera-overture)), the same logistic recipe on each
model's published embeddings gave:

| Model | Mean AP | Share of crop switches lit |
|---|---|---|
| AlphaEarth | .551 | .150 |
| TESSERA | .531 | .037 |
| OlmoEarth v1.3 | .617 | .009 |
| AlphaEarth + TESSERA | .571 | |
| All three | .603 | |

OlmoEarth also publishes which scenes fed every window (provenance tables), which makes an exact reproduction
testable.

## 2. Running the weights on a laptop

- The package's Searchlight inference has CUDA kernels and a dense CPU reference whose memory grows with the square
  of the area. `scripts/local_attention.py` gathers only each cell's 8 x 8 cell neighborhood instead. On a 24 px
  synthetic square it matches the reference to 1e-6; a 16 px square matches the stock forward to 1e-6.
- Settings as published: encoder patch size 2, one embedding per 10 m pixel, twelve 30-day periods.
- Cost on MPS for a 1.28 km (128 px) square:

| Inputs | Time | GPU memory |
|---|---|---|
| Sentinel-2 only | 6 to 7 s | |
| Sentinel-2 + Sentinel-1 | 14 to 16 s | about 11 GB |
| All three sensors | 24 to 47 s | 14 to 20 GB |

- Imagery for one site-year: about 80 to 90 s of windowed reads, a few MB kept on disk. Larger squares run as 128 px
  crops sharing 32 px.

## 3. Reproducing the published 2025 embedding

Goodyear, Arizona (33.541, -112.399), using the exact scenes the provenance tables name. Cosine with the published
2025 embedding, pixels at least 320 m from the square's edge:

| Inputs | Cosine | Worst 5% | int8 values identical |
|---|---|---|---|
| Sentinel-2 only | .957 | .941 | 3% |
| Sentinel-2 + Sentinel-1 | .978 | .964 | 5% |
| Sentinel-2 + Landsat Level-1 | .996 | .992 | 11% |
| Sentinel-2 + Sentinel-1 + Landsat Level-1 | .9999 | .9999 | 63% |
| Sentinel-2 + Sentinel-1 + HLS L30 in place of Landsat | .877 | .826 | 2% |

For scale, the published 2024 against the published 2025 at the same pixels is .949, and 2023 against 2025 is .894.

Suzhou W (31.386, 120.428) with all three sensors: .9999, 54% identical.

Notes:

- How the dates are passed to the model (dummy month starts or the real period dates) made no measurable difference
  (.9779 against .9774 with two sensors).
- Landsat adds more to the match than Sentinel-1 does.
- HLS L30 is surface reflectance with no pan band. Converted back to approximate Level-1 numbers it agrees with real
  Level-1 in most bands but not in the two blue bands (mean 9,258 against 12,481 in B1), and the embedding moved
  away from the published one. It cannot stand in for Landsat here.
- Real Landsat Level-1 is only on a requester-pays bucket. One site-year is about 130 window reads, well under a
  cent.

## 4. Does making the embedding ourselves create false digging?

Digging score (cutoff .64) between the published 2025 and our own 2025, where nothing changed:

| Site | Inputs | Lit |
|---|---|---|
| Goodyear | Sentinel-2 + Sentinel-1 | 0.0% |
| Suzhou W | Sentinel-2 + Sentinel-1 | 0.0% |
| Suzhou W | all three | 0.0% (mean change .000) |

With only two sensors, pairs that span real change agree with the published pairs but light somewhat more ground: at
Goodyear, published 2023 to published 2025 lit 20.3% and published 2023 to ours lit 24.9% (r .958, 80% overlap of
the lit area); for 2024 to 2025 it was 3.1% against 5.7% (r .915, 55% overlap). Sentinel-2 alone was clearly worse
(r .81 to .83).

## 5. Seeing past 2025: Suzhou W

Fields through 2025, a large factory complex by October 2026. Our 2026 is twelve 30-day periods ending
2026-12-01, with scenes picked by `scripts/pick.py` (one Sentinel-1 period missing).

| Pair (all three sensors for ours) | Lit | Center 160 m lit |
|---|---|---|
| Published 2023 to 2024 | 0.0% | 0% |
| Published 2024 to 2025 | 0.0% | 0% |
| Published 2023 to 2025 | 1.5% | 0% |
| Published 2025 to ours 2025 | 0.0% | 0% |
| Published 2025 to ours 2026 | 49.3% | 95% |
| Ours 2025 to ours 2026 | 49.7% | 95% |

With two sensors the 2025 to 2026 pair lit 79% as one solid block; with Landsat the map is tighter and follows
individual buildings and yards. The surrounding fields stay at zero in both.

![Suzhou W, late 2025, late 2026, and the digging score](results/suzhou_2025_2026.png)

The scene picker, checked at Goodyear 2025 against the published scene list, chose the same first Sentinel-2 scene
in 10 of 12 periods and the same Sentinel-1 scene in 12 of 12.

## 6. Open problems

- **Partly covered squares.** At Xiong'an (39.00, 115.95) a 2.56 km square crosses a Sentinel-2 swath edge: 79% of
  it has imagery in most periods. `inputs.py` treats a partly filled period as missing, which kept 3 of 12
  Sentinel-2 periods and gave a cosine of .976 with the published 2025. How the published run fed partly covered
  mosaics is not confirmed; filling with nodata instead of dropping the period is the first thing to try.
- **Accuracy for 2026 is not measured.** There is no elevation truth for it yet. The argument so far is that the
  embeddings equal the published ones, so accuracy measured against lidar on published years should carry over.
  Candidates for a direct check: repeat ICESat-2 passes into 2026, and lidar reflights flown in 2026.
- **Trailing year.** The 2026 embedding uses the twelve periods ending 2026-12-01, not a calendar year. Whether that
  shifts the embedding compared with a calendar-year one has not been tested.
- **Small digs, cloud, mines.** One large and obvious site is the only known 2026 change tested.
- **A lighter path.** Each square needs the full model and three sensors. Not tried: a small student model from raw
  imagery to the score, running the model only where a cheap screen fires, or coarser patch sizes.

## 7. Set aside

- A wetland or water filter built on the 15 m GEM-15 terrain model: wetlands are a small false positive for the
  AlphaEarth detector (about 4% of marsh lit), a water mask had already been tried without gain, and GEM-15's bare
  ground was poor on low flat land in an earlier test against 1 m lidar. Farm fields and cleared-but-not-dug land
  are the larger false positives.
- Translating one model's embedding space into another's (it failed in earlier work). Self-made embeddings are
  compared only with the same model's published years.
