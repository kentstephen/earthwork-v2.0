# Findings

Experimental notes, developed with Claude. Small test squares at a handful of sites; every number is provisional.
All times US Eastern. Last updated 2026-12-04.

## The core idea: keep more integers

The published embedding keeps one set of integers per pixel per year. Inside the model the twelve periods of that
year stay separate until the very last step, which blends them into the one yearly set. This project runs that last
step once per period as well, with the same weights and no retraining, and keeps a small extra set of integers for
each period next to the yearly one. Those extra integers are where the seasons and the month of a change live; the
yearly set alone cannot give them back. In the scripts and in the sections below this is called the month read
(`scripts/month_read.py`).

How the pieces fit:

| Question | Answered by | State |
|---|---|---|
| Where, and in which year | the yearly integers, published through 2025 and made by us after | works, checked against lidar and pictures |
| Which month | the extra per-period integers, each period compared with the same period a year earlier, read only where the yearly integers already show a change | exact on a planted change; on real digging right at one DeKalb block (Aug 2021) and wrong at one square (a field gone fallow in 2026) |
| The check on both | every clear Sentinel-2 pass, read by eye | dated every DeKalb block to within one to three weeks |

## Summary

- The open OlmoEarth v1.3 Base weights run on a laptop (Apple M3 Max, MPS) and reproduce the published 2025
  embedding almost exactly when fed the same Sentinel-2, Sentinel-1 and Landsat scenes: cosine .9999, with 54 to 63%
  of the stored int8 values identical.
- A self-made 2026 embedding, scored against the published 2025 with the existing digging model, lit a site known to
  have been built on in 2026 (Suzhou W) and stayed at zero where nothing changed.
- Landsat matters for the match. HLS is not a substitute for it.
- Against lidar at four US sites, the digging score from our own embedding is as good as the score from the
  published one (Fishers, Indiana: average precision .860 against .863). Picking our own scenes and ending the year
  a month early, as the 2026 runs do, cost nothing measurable at Fishers.
- At two African mines the 2026 maps light compact patches on ground that looks reworked, far less than at Suzhou W.
  At a third of the five sites (Xiong'an) our 2025 does not yet match the published one.
- False alarms against lidar sit almost entirely within 100 m of real digging (rims of dug areas, pads built on
  without a change in height).
- Quiet ground stays dark: on the least-moved square at each lidar site (suburb, pasture and wetland, desert) at most
  1.1% of unchanged ground is lit, and nothing is lit from the published 2025 to our own 2026. Iowa row crops stay
  dark too. Irrigated fields in Fresno County do not: whole parcels light, with the published embeddings as well.
- The month of a change is not in the yearly embedding. A few months of bare ground hardly move a year's vector; a
  12-month year stepped forward a period at a time lit Suzhou W only once buildings stood (section 7).
- The months are separate inside the model until its last step. Reading that step one period at a time gives a small
  vector per period from the same weights. A planted change comes back in its own 30-day period, and in its own
  10-day period when the model is given 10-day periods. On real imagery this dates a change at pixels the yearly
  model already lit and does not find one by itself; at 10 days the imagery, not the model, is the limit
  (section 7, last three parts).
- One area in depth, the DeKalb, Illinois data center campus: the yearly integers give 13 blocks, of which 9 hold
  real ground work in or within a year of the year given, 2 are real but misdated and 2 are false; the pictures
  date each real block to the month; our own 2026 lights the ground being graded this year; and the extra
  per-period integers switch on in August 2021 at a block the pictures show cleared on August 1 2021
  (section 7, "One area in depth").
- The digging model was retested on a rebuilt 27-site teaching set. A neighborhood model does not beat the per-pixel
  one, and no candidate beats the shipped recipe at ranking dug ground (mean AP .610 across held-out sites). Teaching
  farms and marsh as ground nobody dug cuts their false alarms (marsh 21.3% to 0.2%, farm 4.1% to 1.8%) at almost
  no cost, including at building sites on former fields (section 7, last part).
- Not shown yet: accuracy for 2026 itself, small or subtle digs.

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
| Kolwezi | all three | 0.0% (mean change .001) |
| Mobimbi | all three | 0.0% (mean change .013) |
| Xiong'an | all three, 3 of 12 Sentinel-2 periods | 0.0% (mean change .023) |

The null stays at zero even where the embedding match is looser (Mobimbi .987, Xiong'an .976; see section 6).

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

## 6. More sites: two mines and Xiong'an

2.56 km squares, all three sensors, 2025 from the published scene lists and 2026 from our own picks (periods ending
2026-12-01). Checked by eye against one Sentinel-2 frame per year; there is no elevation truth for 2026.

| Site | Ours 2025 vs published 2025 (cosine, int8 identical) | Published 2025 to ours 2026 lit | Largest published pair lit |
|---|---|---|---|
| Kolwezi, DR Congo (-10.74, 25.36) | .9990, 41% | 8.3% | 4.0% (2023 to 2025) |
| Mobimbi, Sierra Leone (7.745, -12.365) | .9866, 6% | 1.6% | 3.0% (2023 to 2025) |
| Xiong'an, China (39.00, 115.95) | .9755, 4% | 16.7% | 55.0% (2023 to 2025) |

- **Kolwezi.** Pairs ending at our 2025 equal the published pairs (2023 to 2025: 3.8% against 4.0%; 2024 to 2025:
  2.6% against 2.6%). Against 2026 the lit share grows with the span (2025: 8.3%, 2024: 12.5%, 2023: 22.6%). The
  brightest patch sits where pit benches in the 2025 frame are reworked pale ground in 2026; the unchanged parts of
  the mine stay dark.

![Kolwezi, late 2025, late 2026, and the digging score](results/kolwezi_2025_2026.png)

- **Mobimbi.** The lit share is no higher than between published years, so the number alone shows nothing. The two
  lit patches sit where smooth sand and pond in 2025 are broken, worked ground in 2026; forest stays dark, and the
  patches are not under the cloud in the 2026 frame. The looser 2025 match here (.9866, with every period present)
  is unexplained. Landsat was found for 11 of 12 periods in 2026.

![Mobimbi, late 2025, late 2026, and the digging score](results/mobimbi_2025_2026.png)

- **Xiong'an.** The lit area follows roads and building plots; lakes and fields stay dark. The 2025 side is not a
  fair reproduction yet (see section 8).

![Xiong'an, late 2025, late 2026, and the digging score](results/xiongan_2025_2026.png)

## 7. Against lidar

`scripts/lidar_truth.py` rebuilds the truth the model was fitted with: where 3DEP flew the same ground twice, the
difference of the two 1 m DEMs, a 10 m pixel counted as moved over 0.5 m and unchanged under 0.1 m. It takes the
2.56 km square with the most moved ground and scores the same before-year twice, once with the published after-year
and once with our own.

Fishers, Indiana (40.004, -85.996), flights March 2016 and February 2024, embeddings 2017 to 2023, 5,225 moved and
26,806 unchanged pixels at least 320 m from the edge:

| After-year embedding | Average precision | Moved ground found | Unchanged ground lit | Lit that is moved |
|---|---|---|---|---|
| Published 2023 | .863 | 84.7% | 5.0% | 76.9% |
| Ours 2023, Sentinel-2 + Sentinel-1 | .851 | 84.2% | 5.5% | 74.9% |
| Ours 2023, all three sensors | .860 | 87.0% | 6.1% | 73.5% |

- The published and three-sensor score maps correlate at .986 and make the same call on 97.8% of pixels.
- Our 2023 matches the published 2023 at cosine .978 only (the 2025 sites reach .999; the reason is not known), and
  the score still holds. The digging score tolerates that much mismatch here.
- Fishers is one of the sites the model was fitted on, so the precision values run high. The comparison between the
  two embeddings is fair, since both face the same labels.
- Two of the twelve 2023 Landsat scenes are missing from the USGS catalog but present in the bucket;
  `landsat_l1.py` reads those by path.

### Own scene picks and a year ending a month early

The 2026 runs cannot use the published scene list, and their twelve periods end on December 1. Both were tried on
Fishers 2023, where lidar exists. Same labels as above:

| After-year embedding | Cosine with published 2023 | Average precision | Moved ground found | Unchanged ground lit | Lit that is moved |
|---|---|---|---|---|---|
| Published 2023 | | .863 | 84.7% | 5.0% | 76.9% |
| Ours, published scene list | .9782 | .860 | 87.0% | 6.1% | 73.5% |
| Ours, own picks, periods ending 2024-01-01 | .9761 | .859 | 87.8% | 6.7% | 71.9% |
| Ours, own picks, periods ending 2023-12-01 | .9712 | .860 | 88.3% | 6.6% | 72.3% |

- Both own-pick runs had Landsat in 11 of 12 periods (none found for early January 2023).
- The embedding moves a little further from the published one at each step, and the score maps agree slightly less
  (same call on 97.8%, 97.3%, 97.1% of pixels). Average precision against lidar stays within .001.
- This tests the 2026 recipe on 2023 imagery at one site. It is not a measurement of 2026.

### Three more lidar sites

Published scene list, all three sensors, one 2.56 km square each:

| Site | Years | Moved share of labeled pixels | Cosine with published | Average precision, published / ours | Moved ground found | Unchanged ground lit | Same call |
|---|---|---|---|---|---|---|---|
| Four Corners, Florida (mine) | 2018 to 2024 | 76% | .9898 | .964 / .963 | 53.2% / 58.0% | 4.6% / 5.9% | 95.4% |
| Mountain Pass, California (mine) | 2019 to 2025 | 34% | .9815 | .741 / .764 | 38.2% / 47.3% | 9.8% / 11.2% | 95.1% |
| Lakewood Ranch, Florida (building) | 2018 to 2024 | 87% | .9855 | .959 / .959 | 94.5% / 95.5% | 26.1% / 28.1% | 97.9% |

- At all four sites the score from our embedding is as good as the score from the published one. Mountain Pass is
  the only gap over .005, in our favor; one site is not enough to call that an improvement.
- Our embedding consistently lights slightly more: a few points more moved ground and one to two points more
  unchanged ground.
- Average precision is not comparable across sites. Where most labeled pixels are moved (Four Corners, Lakewood
  Ranch) it is high whatever the embedding does. Lakewood Ranch has only 6,368 unchanged pixels in the square.
- The flights do not line up with the embedding years. At the Florida sites the first flight runs to January 2020
  and the second is three months past the end of 2024; at Mountain Pass the second flight spans April 2024 to
  September 2025. Ground moved in those gaps is mislabeled for both embeddings alike.
- Mountain Pass 2025 matches the published 2025 at .9815 only, so a 2025 run does not always reach .999. The cause
  is not known.
- Whether these three sites were among those the model was fitted on was not checked here.

### What the false alarms are

Pixels lit by the score from our embedding where lidar says the ground did not move, mapped at the four sites
(Fishers with our own scene picks):

| Site | False-alarm pixels | Within 30 m of moved ground | Within 100 m |
|---|---|---|---|
| Fishers | 1,791 | 52% | 95% |
| Four Corners | 267 | 64% | 99% |
| Mountain Pass | 1,328 | 55% | 93% |
| Lakewood Ranch | 1,203 | 92% | 100% |

- Most are the rim of real digging: the lit area runs a pixel or a few past the edge lidar draws.
- At Fishers some are lots and pads inside the construction zone: cleared, paved or built on with the ground height
  unchanged.
- At Mountain Pass one cluster sits on the rock piles beside the pit. Reworked rock with little height change, or
  digging after the lidar flight; not told apart.
- At Lakewood Ranch they are thin strips along streets and lot edges inside a regraded subdivision.
- None of these squares shows false alarms on farmland, forest or wetland away from work, but the squares were
  picked for digging and hold little such ground.

![Fishers: digging found, missed, and false alarms](results/fp_fishers-in.png)

![Mountain Pass: digging found, missed, and false alarms](results/fp_mountain-pass-ca.png)

In the pictures dark blue is digging found, light blue digging missed, yellow a false alarm.

Unchanged ground more than 100 m from any moved ground, share lit:

| Site | Pixels | Published | Ours |
|---|---|---|---|
| Fishers | 15,179 | 0.27% | 0.58% |
| Four Corners | 1,550 | 0.00% | 0.19% |
| Mountain Pass | 2,720 | 2.94% | 3.24% |
| Lakewood Ranch | 325 | 0.00% | 0.00% |

At Fishers none of the 4,983 unchanged pixels more than 300 m from moved ground is lit, by either embedding.

### Deliberately quiet squares

At each site, the 2.56 km square with the least moved ground (`lidar_truth.py find <site> quiet`,
`scripts/run_quiet.sh`), three sensors, inner pixels. The squares were chosen by lidar alone, not by land type.

| site | land in the square | moved px | unchanged px | unchanged lit, published | unchanged lit, ours |
|---|---|---|---|---|---|
| Fishers IN (2017 -> 2023) | suburb, woods, small airport | 99 | 34,733 | 0.92% (320 px) | 1.06% (367 px) |
| Four Corners FL (2018 -> 2024) | pasture, scrub, wetland ponds, one bare patch | 9 | 34,081 | 0.00% (0 px) | 0.00% (1 px) |
| Mountain Pass CA (2019 -> 2025) | bare desert, washes, hills | 5 | 34,309 | 0.00% (0 px) | 0.00% (0 px) |
| Lakewood Ranch FL (2018 -> 2024) | finished golf-course suburb with ponds | 117 | 32,498 | 0.82% (268 px) | 0.84% (274 px) |

Published and ours make the same call at the cut on 99.7 to 100% of pixels. With so little moved ground, AP and
"moved found" mean nothing on these squares; the unchanged-lit column is the result.

The same squares with our own 2026 (periods ending 2026-12-01), share of inner pixels lit:

| site | published 2024 -> published 2025 | published 2025 -> ours 2026 | published 2023 -> ours 2026 |
|---|---|---|---|
| Fishers IN | 0.3% | 0.0% | 1.2% |
| Four Corners FL | 0.0% | 0.0% | 0.0% |
| Mountain Pass CA | 0.0% | 0.0% | 0.0% |
| Lakewood Ranch FL | 0.0% | 0.0% | 0.0% |

Pictures: `results/quiet_<site>.png`. At Fishers the 2026 map has one bright patch at the bottom edge beside the
airport, outside the inner pixels, where the October 2026 image shows bare soil that the 2023 image does not; that
reading is by eye only. The Lakewood Ranch October 2026 image has a cloud in it and nothing lights there. One
Sentinel-1 period was empty in the Fishers 2026 inputs (11 of 12 used).

Not covered: the lidar says nothing about 2026 itself (flights end 2024 and 2025), and four squares is a small
sample. None of the four landed on cropland; that is the next part.

### Farmland

Two 2.56 km squares picked as cropland, with no lidar: row crops in central Iowa (42.60, -93.90) and irrigated
fields in west Fresno County, California (36.59, -120.20). All three sensors, 2025 from the published scene list,
2026 from our own picks. Share of inner pixels lit:

| pair | Iowa | Fresno |
|---|---|---|
| ours 2025 vs published 2025 (cosine, inner) | .9954 | .9885 |
| published 2025 -> ours 2025 (null) | 0.0% | 0.0% |
| published 2023 -> published 2024 | 0.0% | 12.2% |
| published 2024 -> published 2025 | 0.1% | 0.5% |
| published 2023 -> published 2025 | 0.0% | 14.7% |
| published 2023 -> ours 2025 | 0.0% | 15.3% |
| published 2025 -> ours 2026 | 0.0% | 1.7% |

- **Iowa stays dark.** Fields change crop and color between the years and nothing passes the cut. Two fields carry a
  faint score under it, and one small spot at a farmstead is bright.
- **Fresno lights in field-shaped blocks**, with the published embeddings as much as with ours, so this is the
  digging model and not the embedding recipe. Whole parcels pass the cut from 2023 to 2024, and more carry a middle
  score from 2025 to 2026. What happened in each parcel (orchard removal, replanting, fallowing, leveling) was not
  checked. The Sentinel-2 frame shown for late 2025 is mostly cloud; the embedding is built from twelve periods, so
  that one frame is not the cause on its own.
- One square of each kind: a first reading, not a rate.

![Iowa farmland, late 2025, late 2026, and the digging score](results/farm-iowa.png)

![Fresno farmland, late 2025, late 2026, and the digging score](results/farm-fresno.png)

### Fewer looks than a year

Can the after-embedding come from a few 30-day periods, or one, and not twelve? `scripts/few_looks.py` remakes the
after-year embedding from a subset of the twelve periods (the time axis is cut down to the kept periods) and scores
it against lidar with the published before-year, which is still a full-year embedding. All three sensors. Squares:
the two lidar squares with digging at Fishers IN and Four Corners FL, and the quiet square at each.

Unchanged ground lit (share of inner pixels lidar calls unchanged):

| after-embedding from | Fishers | Four Corners | Fishers quiet | Four Corners quiet |
|---|---|---|---|---|
| published | 5.0% | 4.6% | 0.9% | 0.0% |
| all 12 periods | 6.1% | 5.9% | 1.1% | 0.0% |
| last 6 (Jul to Dec) | 10.3% | 18.3% | 2.3% | 0.0% |
| last 3 (Oct to Dec) | 19.0% | 27.4% | 7.9% | 0.0% |
| last 1 (Dec) | 100% | 100% | 100% | 100% |
| 1 in summer (Jul) | 100% | 100% | 100% | 100% |
| 2 in summer (Jul, Aug) | 100% | 100% | 100% | 100% |

Moved ground found, and AP, at the two squares with digging:

| after-embedding from | Fishers found | Fishers AP | Four Corners found | Four Corners AP |
|---|---|---|---|---|
| published | 84.7% | .863 | 53.2% | .964 |
| all 12 periods | 87.0% | .860 | 58.0% | .963 |
| last 6 | 91.1% | .859 | 56.0% | .949 |
| last 3 | 93.6% | .841 | 72.2% | .961 |
| last 1 (Dec) | 100% | .681 | 100% | .954 |
| 1 in summer | 100% | .619 | 100% | .971 |
| 2 in summer | 100% | .621 | 100% | .973 |

- **The "all 12" line reproduces the earlier numbers** (Fishers .860, 87.0%, 6.1%), so the script scores the same
  way as the lidar check above.
- **One or two periods against a full-year embedding lights every pixel.** The model runs on one and two periods,
  but the embedding it gives is far enough from any full-year embedding that the whole square passes the cut, on
  quiet ground as much as on digging. A single look cannot be compared with a published year as is.
- **Six and three periods still work, with more false alarms.** Lit unchanged ground roughly doubles at six periods
  and triples or more at three, on the squares that have digging and at the Fishers quiet square. The Four Corners
  quiet square stays dark at six and three.
- **The ordering partly survives a single look.** At Four Corners AP stays at .95 to .97 with one or two periods:
  digging still scores higher than quiet ground, only everything sits above the cut of .64. At Fishers it falls to
  .62 to .68. So at Four Corners a different cut might recover a single look; at Fishers it would not get all the
  way back.
- Not separated: how many periods from which months. "Last 6" is also "July to December", and "last 3" is also
  "autumn only".

### Single looks in a series: can they date the digging?

A full-year embedding says that ground changed between two years, not when. `scripts/look_series.py` embeds each
30-day period of our own 2026 at Suzhou W on its own (1.28 km square) and scores it against the same period a year
earlier (season cancels) and against the period before it. Both sides are single looks made here, from the sensors
present on both. By eye, from the monthly Sentinel-2 frames: fields through February 2026, ground cleared by March,
buildings by May, a finished factory by September.

| 2026 look | by eye | lit vs same month 2025 | lit vs month before |
|---|---|---|---|
| Jan | fields | 60% | 51% |
| Feb | fields | 71% | 63% |
| Mar | cleared | 72% | 65% |
| Apr | cleared | 50% | 55% |
| May | building | 75% | 19% |
| Jun | cloud | 92% | 70% |
| Jul | building | 97% | 100% |
| Aug | cloud | 30% | 98% |
| Sep | factory | 85% | 39% |
| Oct | factory | 81% | 8% |
| Nov | factory | 63% | 32% |

- **It does not date the digging.** Half or more of the square is lit in January and February, when the frames
  still show fields, and nothing jumps between February and March when the ground was cleared. The lit area is in
  blotches that do not follow the site.
- December 2025 made two ways (published scene list and own picks) against itself: 0% lit.
- Two of the eleven looks are mostly cloud. A single look has no other period to fall back on.
- The digging model was fitted on full-year embeddings. A one-month embedding may be a different kind of input that
  it reads badly, which is separate from whether a one-month embedding holds the signal. One site, no quiet control.

![Suzhou W, single looks through 2026 and their scores](results/look_series_suzhou.png)

### Short window against the same short window

The few-looks test above compared a short after-embedding with a full-year before-embedding. Here both sides are
made the same way: `scripts/look_vs_look.py` embeds the same periods of the before-year (2017 at Fishers, 2018 at
Four Corners) and of the after-year, all three sensors, and scores the pair against lidar. Same four squares.

Unchanged ground lit:

| periods, both sides | Fishers | Four Corners | Fishers quiet | Four Corners quiet |
|---|---|---|---|---|
| published full year | 5.0% | 4.6% | 0.9% | 0.0% |
| all 12, ours | 4.7% | 4.8% | 0.9% | 0.0% |
| last 6 | 5.8% | 10.0% | 1.7% | 0.03% |
| last 3 | 7.6% | 32.1% | 2.8% | 0.01% |
| 3 spread (3rd, 7th, 11th) | 6.3% | 14.5% | 1.7% | 0.3% |
| 2 in summer | 25.0% | 86.6% | 18.5% | 75.0% |
| 1 period, lowest to highest of the 12 | 14.5 to 96.8% | 36.2 to 95.7% | 11.5 to 96.1% | 19.4 to 99.9% |

Moved ground found, and AP, at the two squares with digging:

| periods, both sides | Fishers found | Fishers AP | Four Corners found | Four Corners AP |
|---|---|---|---|---|
| published full year | 84.7% | .863 | 53.2% | .964 |
| all 12, ours | 85.0% | .864 | 52.6% | .964 |
| last 6 | 85.3% | .862 | 43.3% | .922 |
| last 3 | 86.0% | .847 | 61.6% | .940 |
| 3 spread | 87.4% | .859 | 53.1% | .944 |
| 2 in summer | 73.1% | .516 | 79.6% | .914 |
| 1 period, lowest to highest | 57.1 to 100% | .154 to .595 | 37.8 to 92.7% | .841 to .928 |

- **Both sides made here from all 12 periods match the published pair** on every square, so the script and the
  before-year inputs are sound.
- **Three or six periods against the same three or six work.** At Fishers, false alarms are 5.8% and 7.6%, against
  10.3% and 19.0% when the before side was a published full year. At Four Corners six periods improve (18.3% to
  10.0%) and the last three do not (27.4% to 32.1%). The quiet squares stay under 3%.
- **One period against the same period does not work.** No month keeps unchanged ground dark on all four squares;
  the cleanest single months still light 11 to 36%. Two summer periods fail as well.
- **At Four Corners the ordering survives a single period** (AP .84 to .93): digging scores above unchanged ground,
  only nearly everything is above the cut. At Fishers the ordering itself is lost (AP .15 to .60).
- The Four Corners square with digging has 4,525 unchanged pixels, so its false-alarm shares rest on little ground.
  Lidar says where ground moved between the flights, not in which month.

### A translator from one month to a full year

The digging model reads full-year embeddings. `scripts/translate_looks.py` fits a map from a one-month embedding to
the published full-year embedding of the same ground and year. The pairs need no labels: every square-year on disk
with a published embedding gives twelve. Five maps were tried (none, one shift, a shift per month, one linear map, a
linear map per month), each fitted with one region held out and scored on that region. 31 square-years, 20 with a
published target, 11 regions.

Same year, nothing changed (translated single month against the published embedding of the same year; anything lit
is a false alarm; median of the twelve months, held-out region):

| square | one shift | one linear map |
|---|---|---|
| Four Corners quiet (2018, 2024) | 70%, 62% | 3%, 2% |
| Lakewood Ranch, Lakewood Ranch quiet | 4%, 15% | 5%, 6% |
| Four Corners with digging (2018, 2024) | 83%, 74% | 61%, 53% |
| all 14 other square-years | 88 to 100% | 88 to 100% |

Against lidar (translated single month of the after-year against the published before-year, one linear map):

| square | moved found | unchanged lit | mean of last 3 months: found / unchanged lit |
|---|---|---|---|
| Four Corners | 81.2% | 19.1% (worst month 26.5%) | 85.4% / 17.0% |
| Four Corners quiet | none of 9 px | 2.8% (worst 21.6%) | none / 0.08% |
| Lakewood Ranch | 64.3% | 30.3% (worst 54.4%) | 63.9% / 29.9% |
| Fishers, Mountain Pass | 100% | 100% | 100% / 100% |

- **Outside Florida the translated month still lights the whole square**, with every map tried. At Suzhou W the
  2026 months are 97 to 100% lit from December 2025 on, including January and February when the ground was still
  fields, so it does not date the clearing.
- **In Florida it partly works**, with Florida held out of the fit: the quiet squares go nearly dark and Four
  Corners finds 81% of the moved ground from one month, with four times the false alarms of the full year.
- **How far a single month is from a full year.** Cosine on the 64 dimensions the digging model reads, median of
  the twelve months: an untranslated month against the published year .12 to .50; translated, region held out,
  .23 to .68; translated, region in the fit, .38 to .88. Two published years of the same ground are .84 to .97
  apart. So a linear map closes part of the gap and is still short of year-to-year agreement even on ground it
  was fitted on. With the region in the fit, Fishers falls from 100% lit to about 26% and Four Corners quiet to 0%.
- Not tested: a map that takes two or three months at once, a map that is not linear, more squares in the fit, and
  a digging model refitted on short-window embeddings in place of a translator.

### One snapshot read with the square's own published history

The translator had to guess a full year from one month alone. `scripts/context_looks.py` gives the published
embedding of an earlier year as context and asks whether the snapshot still fits it. `scripts/history.py` reads all
published years (2017 to 2025) for the cached squares (109 MB). Four methods, one region held out at a time:

- **group knn**, no training: pixels alike in the published before-year are peers (30 of them, none within 200 m);
  a pixel is scored by how far its snapshot sits from the mean snapshot of its peers.
- **group line**, no training: within the square, fit snapshot = line(published before-year) and score the misfit.
- **head**: a small network on [published before-year, snapshot]. Its answers are the yearly digging model's calls
  on published pairs of years, plus same-year pairs as "unchanged". 883,200 training pixels, 14.2% changed.
- **head + hist**: the same with the mean of the last three published years, the pixel's year-to-year movement and
  its highest earlier yearly digging score.

The two group scores are cut where 1% of same-year pixels are lit in the other regions; the heads at .5.

Nothing changed (snapshot against the published embedding of its own year; share lit, median of the months):

| squares | group knn | group line | head | head + hist |
|---|---|---|---|---|
| 16 of 20 square-years | 0 to 4% | 0 to 2% | 0 to 10% | 0 to 11% |
| Fresno fields | 1% | 2% | 92% | 58% |
| Xiong'an east, west | 0%, 0% | 0%, 1% | 43%, 63% | 4%, 21% |

Against lidar (one month of the after-year against the published before-year; median of the months). "Ranking" is
the chance that a moved pixel scores above an unchanged one (.5 is chance):

| square | method | moved found | unchanged lit | ranking | found at 5% false alarms |
|---|---|---|---|---|---|
| Fishers | group knn | 1.8% | 0.8% | .63 | 13.0% |
| Fishers | head | 2.0% | 0.3% | .48 | 14.8% |
| Four Corners | group knn | 2.5% | 4.2% | .42 | 3.5% |
| Four Corners | head | 21.4% | 2.0% | .73 | 29.0% |
| Four Corners | head + hist | 6.7% | 1.4% | .68 | 15.3% |
| Lakewood Ranch | head | 0.0% | 0.0% | .54 | 15.0% |
| Mountain Pass | head | 0.3% | 0.0% | .43 | 2.4% |

The published full year finds 84.7% at 5.0% false alarms at Fishers and 53.2% at 4.6% at Four Corners.

Agreement with the yearly model on published pairs (ranking, median of cases): head .83 for years one apart, .74
for two to four, .68 for five or more; group knn .59, .56, .52; group line about .5.

Suzhou W, 2026 months against published 2025, share lit (our full-year 2026 lights 49% of this part):

| method | Dec | Jan | Feb | Mar | Apr | May | Jun | Aug | Sep | Oct | Nov |
|---|---|---|---|---|---|---|---|---|---|---|---|
| head | 1% | 0% | 0% | 6% | 24% | 1% | 0% | 6% | 12% | 11% | 13% |
| head + hist | 0% | 0% | 0% | 5% | 24% | 2% | 0% | 3% | 3% | 3% | 4% |
| group knn | 0% | 0% | 0% | 1% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |

- **The false alarms are gone.** With the published before-year as context a single month no longer lights
  unchanged ground: the quiet lidar squares stay at 0 to 10% in every 2026 month, where the translated month lit
  nearly all of Fishers and Mountain Pass. The exceptions are the heads at Fresno and Xiong'an; the history features cut those without removing them.
- **So is most of the digging.** No method finds more than a fifth of the moved ground from one month. The two
  group scores rank moved against unchanged ground at about chance: ground dug together was alike before and is
  alike after, so the peers move with the pixel.
- **The head carries a partial signal.** It orders pixels like the yearly model for recent pairs (.83), finds 21%
  at Four Corners, and at Suzhou W is dark through February and lights in March and April, when the frames show
  the ground cleared. It then drops in May and June (June is cloud) and never nears the 49% of the full year.
- The history features lower false alarms in changeable places and lower the ranking on the lidar squares, where
  the before-year (2017 to 2019) has little or no history before it.
- Limits: the lidar pairs span six years while most training pairs span one to four; ten regions; the heads learn
  from the yearly model, so they inherit what it calls digging.

### A three-period window stepped through the year

One month is not needed to find a site: once a place is flagged it can be watched in imagery. So the window is set
at three periods, the shortest that worked against lidar, and `scripts/window_series.py` steps it one period at a
time through our own 2026. Each window is scored against the same three periods of an earlier year, both sides made
here from the same sensors.

Suzhou W, 2026 against 2025 (1.28 km square; by eye fields through February, cleared by March, building by May):

| window | inner square lit | center 160 m lit |
|---|---|---|
| Jan to Mar | 19.6% | 12% |
| Feb to Apr | 60.6% | 79% |
| Mar to May | 88.1% | 100% |
| Apr to Jun | 90.7% | 100% |
| May to Jul | 100.0% | 100% |
| Jun to Aug | 100.0% | 100% |
| Jul to Sep | 100.0% | 100% |
| Aug to Oct | 99.3% | 100% |
| Sep to Nov | 99.0% | 100% |

- **The score switches on where the clearing starts** and climbs as the windows fill with months after it. All
  three sensors and three Sentinel-2 looks on both sides in every window. MPS peak 4.9 GB.
- **From May on the whole square is lit**, fields around the site included, where the full-year 2026 embedding
  lights 49%. Whether that is false alarm is not known yet.
- There is no window that ends before the clearing: the 2025 inputs start in January, so the first window that has
  a match already holds March.

The same windows on squares where little or nothing changed (`scripts/run_windows.sh`, `results/run_windows.log`).
Inner square lit, 2026 against the same season of 2025 (Four Corners quiet against 2024, Fishers quiet against 2023).
The full-year 2026 embedding lights 0% at Iowa and the two quiet squares, 0 to 2% at Mobimbi, and about 3% at
Kolwezi, Xiong'an east and Fresno.

| window | Iowa | Four Corners quiet | Fishers quiet | Mobimbi | Kolwezi | Xiong'an east | Fresno |
|---|---|---|---|---|---|---|---|
| Jan to Mar | 6.3% | 0.4% | 1.6% | 0.9% | 8.4% | 4.8% | 25.5% |
| Feb to Apr | 3.4% | 0.4% | 3.7% | 2.0% | 15.5% | 5.3% | 25.4% |
| Mar to May | 2.5% | 0.7% | 100.0% | 5.5% | 7.2% | 5.1% | 22.7% |
| Apr to Jun | 2.6% | 0.4% | 100.0% | 13.6% | 11.9% | 12.0% | 20.3% |
| May to Jul | 1.5% | 0.1% | 100.0% | 100.0% | 17.2% | 14.1% | 16.9% |
| Jun to Aug | 2.0% | 0.3% | 3.3% | 100.0% | 23.7% | 29.2% | 23.7% |
| Jul to Sep | 1.2% | 0.5% | 2.2% | 100.0% | 29.2% | 19.7% | 16.0% |
| Aug to Oct | 3.4% | 0.7% | 2.1% | 7.2% | 54.7% | 12.5% | 23.2% |
| Sep to Nov | 2.6% | 0.1% | 2.0% | 20.3% | 19.5% | 2.4% | 26.2% |

- **Two squares stay dark all year**: Four Corners quiet under 1%, Iowa 1 to 6% with the center at 0%.
- **Two squares light completely for exactly three windows in a row** (Fishers quiet, Mobimbi) and are low
  otherwise. The cause is a sensor missing for one period on one side, not cloud: our 2026 inputs lack Sentinel-1
  in the period starting 2026-05-05 at Fishers quiet and Landsat in the period starting 2026-07-04 at Mobimbi, and
  the fully lit windows are exactly the three that hold that period. The other side has all three sensors there, so
  the two embeddings are not the same kind. Suzhou W has the same gap (no Sentinel-1 in the period starting
  2026-07-04), which accounts for its three 100.0% windows. Per-period sensor flags and brightness:
  `results/bad_month_<square>.png`.
- **Cloud alone does not do this.** Fishers 2023 has a period that is 68% bright cloud and Mobimbi 2025 three
  periods at 85 to 96%; the windows that hold them and no sensor gap stay at 2 to 20%.
- **Three squares run well above the full year**: Fresno 16 to 26% in every window (center lit in the first five),
  Kolwezi 7 to 55%, Xiong'an east 2 to 29%. Kolwezi is a working mine, so some of that may be real; none of the
  three was checked by eye.
- So the three-period window is not yet a detector on its own: it holds on two quiet squares, breaks on a single
  period at two, and gives several times the full-year false alarms on irrigated fields.
- MPS peak 4.9 to 11.2 GB.
### A three-period window against the published year

The windows above have a short window on both sides, so one odd period on either side decides the result. Here only
the after side is short: each three-period window of our 2026 is scored against the published 2025 embedding
(`scripts/window_vs_year.py`, `results/run_next.log` part 1). Inner square lit; the first row is our own full-year
2026 against the same published year.

| window | Iowa | Four Corners quiet | Fishers quiet | Mobimbi | Kolwezi | Xiong'an east | Fresno |
|---|---|---|---|---|---|---|---|
| full year | 0.0% | 0.0% | 0.0% | 1.6% | 8.3% | 3.4% | 1.7% |
| Dec to Feb | 6.6% | 0.2% | 1.1% | 2.7% | 81.3% | 4.4% | 35.7% |
| Jan to Mar | 10.3% | 0.0% | 1.2% | 4.0% | 71.0% | 5.4% | 34.5% |
| Feb to Apr | 3.7% | 0.0% | 2.6% | 4.4% | 54.3% | 3.7% | 21.2% |
| Mar to May | 1.7% | 0.0% | 100.0% | 21.1% | 11.7% | 4.2% | 22.2% |
| Apr to Jun | 2.7% | 2.1% | 100.0% | 34.2% | 11.7% | 14.6% | 16.5% |
| May to Jul | 1.9% | 1.5% | 100.0% | 100.0% | 20.3% | 22.6% | 19.4% |
| Jun to Aug | 0.3% | 3.5% | 2.5% | 100.0% | 60.8% | 68.0% | 18.9% |
| Jul to Sep | 0.5% | 6.3% | 0.7% | 100.0% | 47.3% | 58.1% | 13.6% |
| Aug to Oct | 0.6% | 1.1% | 1.7% | 33.8% | 22.8% | 55.8% | 12.5% |
| Sep to Nov | 0.9% | 0.4% | 2.9% | 53.6% | 21.5% | 17.8% | 14.6% |

Suzhou W (full year 49.3% of the inner square, 95% of the center):

| window | inner square lit | center 160 m lit |
|---|---|---|
| Dec to Feb | 24.3% | 1% |
| Jan to Mar | 59.1% | 82% |
| Feb to Apr | 77.0% | 100% |
| Mar to May | 91.4% | 100% |
| Apr to Jun | 97.3% | 100% |
| May to Jul, Jun to Aug, Jul to Sep | 100.0% | 100% |
| Aug to Oct | 99.7% | 100% |
| Sep to Nov | 99.2% | 100% |

- **Three squares stay quiet** outside the sensor-gap windows: Four Corners quiet 0 to 6%, Iowa 0 to 10% (highest
  in the winter windows), Fishers quiet 1 to 3%.
- **Four do not**: Mobimbi 3 to 54%, Kolwezi 12 to 81%, Xiong'an east 4 to 68%, Fresno 12 to 36%. Against the same
  window of an earlier year the same squares ran 1 to 20%, 7 to 55%, 2 to 29% and 16 to 26%. So the published year
  as the before side does not lower the false alarms of a three-period window; they come with the short window.
- **The sensor gap lights the same windows here.** The published side has every sensor, so nothing can be matched.
- **Suzhou W switches on at the clearing**: the center goes from 1% in the last window before March to 82% in the
  first that holds it. This is the first window that ends before the clearing; 24% of the surrounding square is
  already lit in it. The whole square is lit from May, as before.
- MPS peak 3.8 GB (1.28 km squares) and 8.0 GB (2.56 km).

Cloud explains part of the excess (`scripts/bad_month.py`, share of the square brighter than 2,000 in
Sentinel-2 blue per period). Xiong'an east: the period starting 2026-08-03 is 100% bright and the three windows that
hold it are the three highest (56 to 68%), but the two before it (15 and 23%) hold no bright period. Kolwezi: the
periods starting 2026-02-04 and 2026-03-06 are 100% and 94% bright and the windows that hold February are the
highest (54 to 81%), but Jun to Aug and Jul to Sep (61 and 47%) hold none. Fresno: December to February are 40 to
100% bright and those windows are the highest (about 35%); the clear ones still light 12 to 22%. Mobimbi: Aug to Oct
and Sep to Nov (34 and 54%) are clear apart from August.

### One period without a sensor

The same-window comparison again with a sensor counted in a period only when both sides have it
(`window_series.py ... match`, `results/run_next.log` part 2). The three windows that hold the gap:

| square | gap | as it was | sensors matched | windows next to them |
|---|---|---|---|---|
| Mobimbi | Landsat, one period | 100%, 100%, 100% | 8.6%, 2.7%, 9.1% | 6 to 14% |
| Fishers quiet | Sentinel-1, one period | 100%, 100%, 100% | 25.8%, 41.5%, 15.0% | 2 to 4% |
| Suzhou W | Sentinel-1, one period | 100%, 100%, 100% | 0.0%, 1.0%, 46.6% | 91 and 99% |

Matching repairs Mobimbi, half repairs Fishers quiet, and turns a finished factory site dark at Suzhou W. The
laptop attention is not the cause: with one sensor missing for one period it agrees with the package's reference
to 1e-6 (`scripts/gap_ref.py`, 24 px, synthetic input).

A gap put in by hand shows what happens (`scripts/gap_test.py`, `results/gap_test.log`). On five clean
three-period windows (Suzhou W 2025, Xiong'an east 2025, Fishers quiet 2023, Iowa 2026, Mobimbi 2025) every one of
these lit 100% of the square against the complete window and against the published year: Sentinel-1 missing in one
period, Landsat missing in one period, Sentinel-2 missing in one period, no Sentinel-1 at all, no Landsat at all,
and one period dropped. Cosine with the complete window: .21 to .54. Two repairs of the real gap windows, the
sensor left out of the whole window on both sides and the gap period dropped on both sides, gave 18 to 82% at
Fishers quiet, 12 to 45% at Mobimbi and 28 to 82% at Suzhou W, and 100% against the published year.

One more period removes the problem (`scripts/gap_len.py`, `results/gap_len.log`). Windows ending with the
period that starts in early June, scored against the published embedding of the same year, complete and with one
period lacking Sentinel-1:

| square | 3 periods | 3 with gap | 4 periods | 4 with gap | 6 periods | 6 with gap |
|---|---|---|---|---|---|---|
| Suzhou W 2025 | 12.0% | 100% | 2.3% | 2.8% | 0.8% | 1.0% |
| Xiong'an east 2025 | 0.2% | 100% | 0.0% | 0.0% | 0.0% | 0.0% |
| Mobimbi 2025 | 5.7% | 100% | 0.0% | 0.0% | 0.0% | 0.0% |
| Fishers quiet 2023 | 0.0% | 100% | 0.0% | 0.0% | 0.0% | 0.0% |

- **Three complete periods of all three sensors is the least the model works from, with no slack.** Anything
  removed moves the embedding as far as a single look does. With four periods a gap in Sentinel-1 or Landsat leaves
  the embedding at cosine .995 to 1.000 with the complete one.
- **Four periods also light less of unchanged ground** than three on the two squares where three lit anything.
- Why the step from four to three is a cliff is not known. The test has no digging site in it, so it does not show
  that four periods find digging as early as three.
- MPS peak 13.2 GB (six periods, 2.56 km).

### A four-period window against the published year

The three-period table again with one more period in each window (`scripts/run_w4.sh`, `results/run_w4.log`): each
four-period window of our 2026 scored against the published 2025 embedding. Inner square lit.

| window | Iowa | Four Corners quiet | Fishers quiet | Mobimbi | Kolwezi | Xiong'an east | Fresno |
|---|---|---|---|---|---|---|---|
| full year | 0.0% | 0.0% | 0.0% | 1.6% | 8.3% | 3.4% | 1.7% |
| Dec to Mar | 4.0% | 0.0% | 0.4% | 2.2% | 69.5% | 4.7% | 30.0% |
| Jan to Apr | 2.0% | 0.0% | 0.9% | 3.2% | 37.7% | 3.8% | 24.9% |
| Feb to May | 2.6% | 0.0% | 0.6% | 5.2% | 14.0% | 3.1% | 13.0% |
| Mar to Jun | 1.5% | 0.0% | 1.2% | 19.4% | 11.0% | 4.5% | 13.8% |
| Apr to Jul | 2.5% | 0.3% | 1.1% | 28.9% | 12.4% | 16.6% | 13.5% |
| May to Aug | 0.4% | 0.0% | 1.1% | 37.9% | 22.5% | 24.3% | 14.7% |
| Jun to Sep | 0.1% | 4.0% | 0.1% | 34.5% | 27.8% | 43.7% | 13.9% |
| Jul to Oct | 0.3% | 0.1% | 1.4% | 28.5% | 16.4% | 52.9% | 13.3% |
| Aug to Nov | 0.5% | 0.3% | 1.6% | 21.9% | 18.6% | 18.7% | 11.8% |

Windows with a sensor missing for one period: Fishers quiet Feb to May through May to Aug (Sentinel-1), Mobimbi Apr
to Jul through Jul to Oct (Landsat), Suzhou W Apr to Jul through Jul to Oct (Sentinel-1).

Suzhou W (full year 49.3% of the inner square, 95% of the center):

| window | inner square lit | center 160 m lit |
|---|---|---|
| Dec to Mar | 0.4% | 0% |
| Jan to Apr | 58.7% | 84% |
| Feb to May | 73.4% | 100% |
| Mar to Jun | 93.9% | 100% |
| Apr to Jul | 96.8% | 100% |
| May to Aug | 97.4% | 100% |
| Jun to Sep | 99.4% | 100% |
| Jul to Oct | 99.6% | 100% |
| Aug to Nov | 99.2% | 100% |

- **The sensor gap no longer lights the square.** Fishers quiet reads 0.6 to 1.2% in its four windows without
  Sentinel-1 in one period, where the three-period windows read 100%. At Mobimbi the gap windows (29 to 38%) sit
  between complete windows at 19 and 22%, so the gap is not what lifts them.
- **The quiet squares are a little quieter**: Iowa 0 to 4% (three periods: 0 to 10%), Four Corners quiet 0 to 4%
  (0 to 6%), Fishers quiet 0 to 2% (1 to 3% outside the gap windows).
- **The noisy squares stay noisy**: Mobimbi 2 to 38% (3 to 54% outside the gap windows), Kolwezi 11 to 70% (12 to
  81%), Xiong'an east 3 to 53% (4 to 68%), Fresno 12 to 30% (12 to 36%). All far above their full-year rows. The
  highest windows still hold the cloudy periods: February and March at Kolwezi, August at Xiong'an east, December
  to February at Fresno.
- **Suzhou W switches on one window later.** The first window that holds March (Dec to Mar) is dark, 0.4% of the
  square and 0% of the center, where the three-period Jan to Mar window lit 82% of the center. The next window
  (Jan to Apr) lights 84% of the center. Before the switch the surroundings are dark too (three periods: 24%
  already lit in Dec to Feb). The whole square still lights from June.
- MPS peak 5.1 GB (1.28 km squares) and 9.2 GB (2.56 km).

### A three-period window read with the published history

`context_looks.py` with `LOOKS=win3`: the same four methods as the single-month test above, with the snapshot a
three-period window (`results/run_next.log` part 3, `results/context_win3.csv`). Windows with a sensor gap are left
out. One region held out at a time.

Against lidar, median of the windows, one period beside three:

| square | method | moved found | unchanged lit | ranking | found at 5% false alarms |
|---|---|---|---|---|---|
| Fishers | head, one period | 2.0% | 0.3% | .48 | 14.8% |
| Fishers | head | 57.8% | 1.4% | .96 | 83.7% |
| Fishers | head + hist | 22.1% | 0.8% | .91 | 72.2% |
| Fishers | group line | 49.1% | 1.2% | .93 | 73.9% |
| Four Corners | head, one period | 21.4% | 2.0% | .73 | 29.0% |
| Four Corners | head | 30.7% | 1.7% | .73 | 38.2% |
| Four Corners | head + hist | 28.9% | 0.8% | .82 | 46.9% |
| Lakewood Ranch | head | 86.0% | 44.4% | .70 | 5.7% |
| Mountain Pass | head | 0.0% | 0.0% | .33 | 1.2% |

Agreement with the yearly model on published pairs (ranking): head .89 for years one apart, .91 for two to four,
.89 for five or more (.83, .74, .68 with one period).

Our 2026 windows against published 2025, share lit over the windows:

| square | head | head + hist |
|---|---|---|
| Fishers quiet, Four Corners quiet, Lakewood quiet, Mountain Pass quiet | 0% | 0% |
| Iowa | 0 to 1% | 0% |
| Mobimbi | 0 to 8% | 0 to 4% |
| Xiong'an east | 2 to 31% | 0 to 18% |
| Kolwezi | 23 to 53% | 0 to 14% |
| Xiong'an west | 22 to 61% | 16 to 43% |
| Fresno | 56 to 96% | 63 to 98% |

Suzhou W, head, by window: Dec to Feb 0%, Jan to Mar 2%, Feb to Apr 18%, Mar to May 76%, Apr to Jun 80%, Aug to
Oct 95%, Sep to Nov 96% (our full year lights 49% of this part; the three gap windows are left out).

- **With three periods the head keeps the digging.** At Fishers it finds 58% of the moved ground at 1.4% lit on
  unchanged ground, where one period found 2%; the published full year finds 84.7% at 5.0%.
- **Quiet ground stays dark**: 0% in every 2026 window on the four quiet lidar squares.
- **It fails where the yearly model fails or the place is unlike the rest**: Fresno, both Xiong'an squares and
  Kolwezi. The history features cut Kolwezi and Xiong'an east and cost half the digging found at Fishers.
- **Two lidar sites are poor**: nothing found at Mountain Pass, and 44% of unchanged ground lit at Lakewood Ranch.
  Both are scored on the center 1.28 km only.
- At Suzhou W the head is dark before the clearing and lit after it, about two windows later than the plain score,
  and it too ends with nearly the whole square lit.
- Limits as before: the heads learn from the yearly model; ten regions; one strong lidar site.

### A four-period window read with the published history

The same test with `LOOKS=win4` (`scripts/run_w4_history.sh`, `results/run_w4_history.log`,
`results/context_win4.csv`). Windows with a sensor gap are left out, which removes four of the nine 2026 windows at
Fishers quiet, Mobimbi and Suzhou W. The heads are fitted again on the four-period windows (915 cases, 1,021 with
three periods), one run each, so small differences between the two tables may be chance.

Against lidar, median of the windows, three periods beside four:

| square | method | periods | moved found | unchanged lit | ranking | found at 5% false alarms |
|---|---|---|---|---|---|---|
| Fishers | head | 3 | 57.8% | 1.4% | .96 | 83.7% |
| Fishers | head | 4 | 48.2% | 1.2% | .94 | 78.4% |
| Fishers | head + hist | 3 | 22.1% | 0.8% | .91 | 72.2% |
| Fishers | head + hist | 4 | 15.1% | 0.9% | .86 | 54.8% |
| Fishers | group line | 3 | 49.1% | 1.2% | .93 | 73.9% |
| Fishers | group line | 4 | 61.2% | 1.2% | .93 | 74.7% |
| Four Corners | head | 3 | 30.7% | 1.7% | .73 | 38.2% |
| Four Corners | head | 4 | 36.6% | 13.4% | .68 | 29.4% |
| Four Corners | head + hist | 3 | 28.9% | 0.8% | .82 | 46.9% |
| Four Corners | head + hist | 4 | 19.8% | 1.4% | .63 | 29.0% |
| Lakewood Ranch | head | 3 | 86.0% | 44.4% | .70 | 5.7% |
| Lakewood Ranch | head | 4 | 99.1% | 58.9% | .70 | 2.0% |
| Mountain Pass | head | 3 | 0.0% | 0.0% | .33 | 1.2% |
| Mountain Pass | head | 4 | 0.0% | 0.3% | .45 | 0.3% |

Agreement with the yearly model on published pairs (ranking): head .89 for years one apart, .92 for two to four,
.88 for five or more (.89, .91, .89 with three periods).

Our 2026 windows against published 2025, share lit over the windows, three periods beside four:

| square | head, 3 | head, 4 | head + hist, 3 | head + hist, 4 |
|---|---|---|---|---|
| the four quiet lidar squares | 0% | 0% | 0% | 0% |
| Iowa | 0 to 1% | 0 to 1% | 0% | 0 to 8% |
| Mobimbi | 0 to 8% | 0 to 10% | 0 to 4% | 0 to 1% |
| Xiong'an east | 2 to 31% | 4 to 42% | 0 to 18% | 0 to 7% |
| Kolwezi | 23 to 53% | 11 to 31% | 0 to 14% | 1 to 14% |
| Xiong'an west | 22 to 61% | 17 to 63% | 16 to 43% | 5 to 20% |
| Fresno | 56 to 96% | 58 to 94% | 63 to 98% | 56 to 96% |

Suzhou W, head, by window: Dec to Mar 0%, Jan to Apr 9%, Feb to May 51%, Mar to Jun 81%, Aug to Nov 94% (the four
gap windows are left out). By the month the window ends, three periods read 18% in April, 76% in May, 80% in June.

- **The fourth period does not improve the head.** At Fishers it finds less of the moved ground (48% against 58%)
  at the same lit share of unchanged ground. At Four Corners the lit share of unchanged ground rises from 1.7% to
  13.4%, and its quiet square has one window at 32%. Lakewood Ranch and Mountain Pass are as poor as before.
- **Quiet ground in 2026 stays dark**: 0% in every window on the four quiet lidar squares, as with three periods.
- **The history features help more on the unlike places**: Xiong'an west 5 to 20% (16 to 43% with three periods),
  Xiong'an east 0 to 7% (0 to 18%). Kolwezi is unchanged with them and lower without. Fresno is unchanged either
  way. They still cost digging: 15% found at Fishers.
- **At Suzhou W the head rises about a month later** than with three periods and reaches the same level by June.
- Limits as before: the heads learn from the yearly model; ten regions; one strong lidar site; one fit per window
  length.
- MPS peak 5.1 GB and 9.2 GB while embedding the windows.

### A four-period window that skips cloudy periods

The four-period table once more, with each window built from the latest four periods that are not cloudy
(`scripts/run_clear.sh`, `window_vs_year.py ... clear`, `results/run_clear.log`). A period counts as cloudy when
more than 20% of the square is brighter than 2000 in Sentinel-2 blue. Inner square lit, lowest to highest window:

| square | all periods | cloudy periods skipped | periods skipped |
|---|---|---|---|
| Iowa | 0 to 4% | 0 to 3% | Dec |
| Four Corners quiet | 0 to 4% | 0% | Jun, Aug, Sep |
| Fishers quiet | 0 to 2% | 0 to 2% | Dec, Feb |
| Mobimbi | 2 to 38% | 2 to 24% | Jul, Aug |
| Kolwezi | 11 to 70% | 6 to 28% | Feb, Mar |
| Xiong'an east | 3 to 53% | 3 to 29% | Aug |
| Fresno | 12 to 30% | 12 to 15% | Dec, Jan, Feb |

- **Skipping cloud takes off the peaks and leaves the floor.** The worst windows go: Kolwezi 70% and 38% (the
  windows that held February and March), Fresno 30% and 25%, Xiong'an east 44% and 53%, Mobimbi 29 to 38%. What is
  left is still far above the full year: Fresno 12 to 15% in every window (full year 1.7%), Mobimbi about 20% from
  the window ending June on (1.6%), Kolwezi 12 to 28% from July on (8.3%), Xiong'an east 17 to 29% in three late
  windows (3.4%).
- **Four Corners quiet reads 0.0% in every window.**
- **The brightness cut mistakes cleared ground for cloud.** At Suzhou W every period from June on counts as
  cloudy (21 to 100% of the square bright; the bare site itself is bright), so the window stops at February to May.
  The clearing is still found (center 0% in the window ending March, 84% in April, 100% from May), and nothing
  after May is read. A cloud screen for this use has to tell bright soil from cloud.
- MPS peak 9.2 GB (2.56 km squares), 5.1 GB (1.28 km).

### A small network on raw pixels, no embeddings

The lightest design on the list in section 8: nothing is embedded on either side and the model never runs
(`scripts/raw_head.py`, `results/raw_head.csv`, `results/raw_head.log`; CPU, 4 minutes, 7 GB). For a square with raw
imagery of two years on disk, each pixel is described by a window of the earlier year and the same window of the
later year: per band the median over the window's periods, at the pixel and averaged over 50 m, for both years and
their difference. A three-layer network learns the yearly digging model's call for that pair of years. Lidar is
used only to score. One region is held out at a time.

Only what was on disk went in: 15 pairs of years on 13 squares in 9 regions. Windows of 1, 3, 4 and 12 periods,
with Sentinel-2 alone and with all three sensors. No cloud screen.

Against lidar, Sentinel-2 alone, median over the windows of the year (worst window in brackets):

| square | periods | dug ground found | unchanged ground lit |
|---|---|---|---|
| Fishers | 1 | 42% | 9% (25%) |
| Fishers | 3 | 52% | 5% (21%) |
| Fishers | 4 | 53% | 5% (9%) |
| Fishers | 12 | 72% | 25% |
| Fishers | yearly model | 85% | 5% |
| Four Corners | 1 | 24% | 10% (39%) |
| Four Corners | 3 | 26% | 9% (48%) |
| Four Corners | 4 | 28% | 11% (54%) |
| Four Corners | 12 | 10% | 2% |
| Four Corners | yearly model | 53% | 5% |

Suzhou W, 2025 to 2026, center 160 m lit by the month the window ends (Sentinel-2 alone):

| periods | Dec | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0% | 3% | 2% | 58% | 88% | 99% | 100% | 94% | 14% | 85% | 94% | 100% |
| 3 | | | 3% | 63% | 77% | 92% | 100% | 98% | 18% | 60% | 64% | 91% |
| 4 | | | | 20% | 66% | 79% | 100% | 100% | 100% | 82% | 100% | 100% |

Ground where the yearly model lights little or nothing, share of the inner square lit, lowest to highest window
(Sentinel-2 alone, four periods; the yearly model's share in brackets):

| square | lit |
|---|---|
| Mountain Pass quiet [0%] | 0% |
| Lakewood Ranch quiet [0%] | 1 to 4% |
| Fishers quiet 2023 to 2026 [1%] | 0 to 1%, and 85% in the first window |
| Four Corners quiet 2024 to 2026 [0%] | 1 to 33% |
| Iowa [0%] | 0 to 36% |
| Xiong'an east [3%] | 4 to 42% |
| Xiong'an west [8%] | 6 to 34% |
| Kolwezi [8%] | 5 to 68% |
| Fresno [2%] | 13 to 56% |
| Mobimbi [2%] | 24 to 50% |

- **Raw pixels carry the Suzhou clearing, from one month.** A single period of Sentinel-2 against the same period a
  year before is dark through February and lights the center from March, the same month the three-period window of
  embeddings does. The August dip is a fully cloudy period (100% of the square bright).
- **It finds about half of what the yearly model finds at Fishers at the same false-alarm rate** (53% against 85%
  at 5%, four periods), and about half at Four Corners with twice the false alarms.
- **Quiet ground is not quiet.** Outside the desert and one Florida square, every square lights tens of percent in
  some window, the farms, mines and Xiong'an in most windows. That is worse than any embedding design above on the
  same squares. The first window at Fishers quiet holds two cloudy periods (97% and 83% bright).
- **More periods do not fix it.** Four periods are steadier than one on some squares and not on others; twelve
  periods are not better than four.
- **All three sensors are not better than Sentinel-2 alone**: steadier on Four Corners quiet (0 to 11% in the
  2018 to 2024 pair), worse in the windows ending March to May at Xiong'an (64 to 80%) and Iowa, and Mountain Pass quiet lights up to 47% on
  single periods.
- What limits the reading: 15 pairs of years is very little to learn from, so a weak result here says too few
  places before it says raw pixels cannot do it. The network sees one pixel and the 50 m around it and one median
  per band; no cloud screen, no shapes, no order of the periods. The answers it learned from are the yearly
  model's, so it cannot be better than that model on the ground the yearly model gets wrong.

### The published fingerprint as the before, raw pixels as the now

`scripts/fingerprint_now.py`, results in `results/fingerprint_now.csv`. The model never runs. Per pixel a small
network reads the published embedding of an earlier year (first 64 dimensions) and a window of raw imagery now
(per band the median over the window, at the pixel and over 5 x 5 pixels, plus the time of year), and says changed
or not. It learns from the 15 pairs of years on disk (answers from the yearly digging model) and from 20 same-year
cases (a year's fingerprint with that year's imagery: nothing changed). One region is held out at a time; lidar
only scores. Three other inputs are fitted the same way: the raw window alone, the fingerprint alone, and the raw
windows of both years (the input of the section above). CPU, 9 min, peak 8.4 GB.

Lidar squares, median over the windows of the year (yearly model: Fishers found 84.7% at 5.0%, Four Corners 53.2%
at 4.6%):

| input | sensors, periods | Fishers found | Fishers unchanged lit (worst) | Fishers ranking | Four Corners found | Four Corners unchanged lit |
|---|---|---|---|---|---|---|
| fingerprint + now | S2, 1 | 6.9% | 0.2% (0.8%) | .78 | 0.1% | 0.0% |
| fingerprint + now | S2, 4 | 23.3% | 0.5% (1.8%) | .84 | 3.2% | 0.4% |
| fingerprint + now | all three, 1 | 37.7% | 2.2% (4.9%) | .85 | 5.2% | 1.0% |
| fingerprint + now | all three, 4 | 51.7% | 2.0% (5.9%) | .87 | 3.8% | 0.2% |
| raw + raw | S2, 4 | 51.9% | 5.1% (12.1%) | .78 | 25.6% | 7.0% |
| raw + raw | all three, 4 | 55.9% | 4.4% (13.5%) | .80 | 21.8% | 5.0% |
| now only | S2, 4 | 11.5% | 1.7% (7.7%) | .56 | 3.9% | 5.3% |
| fingerprint only | S2, 4 | 0.0% | 0.0% | .55 | 0.8% | 0.0% |

Squares with little or no digging in 2026, share lit, median over the windows / worst window:

| input | sensors, periods | Iowa | Fresno | Kolwezi | Mobimbi | Xiong'an-e | Four Corners quiet | Fishers quiet | Mountain Pass quiet |
|---|---|---|---|---|---|---|---|---|---|
| fingerprint + now | S2, 4 | 2 / 12% | 0 / 5% | 0 / 0% | 2 / 5% | 3 / 5% | 0 / 0% | 0 / 1% | 0 / 0% |
| fingerprint + now | all three, 4 | 5 / 17% | 0 / 0% | 0 / 0% | 3 / 6% | 1 / 12% | 0 / 0% | 0 / 3% | 0 / 0% |
| fingerprint + now | S2, 1 | 0 / 3% | 0 / 0% | 0 / 0% | 3 / 4% | 14 / 20% | 0 / 0% | 0 / 0% | 0 / 0% |
| raw + raw | S2, 4 | 6 / 38% | 18 / 49% | 11 / 69% | 44 / 55% | 26 / 56% | 5 / 23% | 0 / 76% | 0 / 0% |
| now only | S2, 4 | 0 / 13% | 5 / 73% | 1 / 47% | 16 / 20% | 12 / 64% | 2 / 24% | 1 / 12% | 11 / 29% |

Suzhou W center, 2025 to 2026p, four periods, windows ending March to November: fingerprint + now with all three
sensors 4, 52, 34, 28, 29, 3, 6, 2, 2%; with Sentinel-2 alone 0% in every window; raw + raw (Sentinel-2) 18, 71,
84, 100, 100, 94, 72, 96, 98%.

- **Quiet ground is quiet with the fingerprint as the before.** Fresno, Kolwezi, Mobimbi and Xiong'an-e, which lit
  tens of percent in every short-window design before this one, light 0 to 5% in the median window. Iowa is the
  exception at 2 to 5% (worst window 12 to 17%).
- **It finds much less.** At Fishers half the moved ground with all three sensors and four periods (the yearly
  model 85%), a quarter with Sentinel-2 alone. At Four Corners almost none. At Suzhou the center lights 52% in the
  window ending April and fades; with Sentinel-2 alone it never lights.
- **The ranking at Fishers is .84 to .87**, above raw + raw (.78 to .80), so the order of the scores is better than
  the share found at the fixed cut of .5 suggests. A different cut was not tried.
- **Neither half works alone.** The raw window with no before lights quiet ground like raw + raw; the fingerprint
  alone lights nothing.
- The same-year cases taught the network that a fingerprint and imagery of the same year mean "nothing"; they are
  20 of the 35 teaching cases, which may be why it leans to "nothing". Ten regions is too few to say more.

### The published fingerprint as a forecast

`scripts/forecast_now.py`, results in `results/forecast_now.csv`. No digging labels anywhere. A Sentinel-2 picture
of each pixel for a period is forecast from the published embedding of an earlier year, and the real picture is
held against it. Two forecasts: a small network (fingerprint + time of year -> twelve bands, taught on the 20
same-year cases, one region held out), and peers (no training: the median, in the same new picture, of the 30
pixels of the square whose fingerprints were most alike, those within 200 m left out). Three measures of the miss:
bare soil index up, NDVI down, mean absolute miss over the bands. A window takes the median miss over its periods;
the cut is the miss 1% of pixels exceed in the same-year cases of the other regions. CPU, 4 min, peak 6.3 GB.

- **The learned forecast is barely better than no fingerprint on a region it has not seen**: median error .059
  reflectance, against .073 for the usual picture of that month in the other regions. Ten regions do not teach it
  what an unseen place looks like.
- **At the cut, almost nothing lights**, digging included. Fishers found 0 to 20%, Four Corners 0 to 13%, Suzhou
  center 0 to 7%, across forecasts, measures and window lengths. Quiet squares are near 0 to 3% (Four Corners quiet
  with the learned forecast up to 21% in late summer).
- **The ranking says a signal is there at Fishers**: mean absolute miss over four periods ranks the lidar-moved
  ground at .87 with peers and .83 with the learned forecast; NDVI down .62 and .81; bare soil index .55 and .49
  (chance). Four Corners: .50 to .76. So the cut, set by the largest misses elsewhere (cloud), is too high, and the
  bare soil index is the wrong measure: at Suzhou's center it barely moves while NDVI falls from about .6 to 0 and
  brightness doubles.
- **Peers cannot see Suzhou**: the whole square was cleared, so a pixel's peers were cleared with it. Peers would
  have to be drawn from a wider area than the square.

### Radar: a first look, and radar alone through the weights

Sentinel-1 passes over four squares, counted from the Planetary Computer `sentinel-1-rtc` catalog: Fishers 2 to 3 a
month in 2023 and 1 to 3 in the twelve months to December 2026 (one month with none), all one ascending track;
Four Corners 3 to 5 then 4 to 6, two ascending tracks; Suzhou W 3 to 5 in both spans (none in July 2026), two
ascending tracks; Kolwezi 2 to 3 (descending only) then 3 to 6 (one ascending and one descending track). The inputs
here keep one scene per period and do not fix the track, so at Kolwezi the two sides of a comparison may differ in
look direction; not checked.

Raw backscatter, the one scene per period on disk, absolute change in dB from the same period of the earlier year
(5 x 5 pixel mean): lidar-moved ground changes 3 to 4 dB at Fishers and Four Corners where the rest changes 2 to
2.5 dB; one period ranks moved over the rest at .62 to .83 at Fishers and .49 to .73 at Four Corners. Over the mean
of all twelve periods the rest falls to about 1 dB and moved ground stays near 2 dB (ranking .77 to .81 at Fishers,
.63 to .70 at Four Corners). At Suzhou W the center is no different from the rest from March to July, when optical
imagery shows the clearing, and changes 6 to 9 dB from September, when buildings stand. Fresno changes about 2 dB a
period, the level of unchanged ground elsewhere.

`scripts/radar_weights.py` makes embeddings from Sentinel-1 alone for the same periods of an earlier and a later
year and scores how far they moved against lidar (`results/radar_weights.csv`). The package's
tiling for squares over 128 px reads its size from Sentinel-2, so the script tiles by itself (128 px crops stepped
64 px; not checked against the package's tiling). The score is 1 minus the cosine of the two embeddings; no digging
model is fitted. 27 min on MPS, peak 7.8 GB.

Ranking of lidar-moved over unchanged ground, and moved ground found at the cut that lights 5% of unchanged ground:

| periods | Fishers ranking | Fishers found | Four Corners ranking | Four Corners found |
|---|---|---|---|---|
| all 12 | .95 | 79% | .75 | 37% |
| last 6 | .85 | 46% | .53 | 14% |
| 4 in a row (three windows) | .69 to .87 | 9 to 47% | .64 to .68 | 12 to 24% |
| 3 in a row (four windows) | .70 to .87 | 22 to 53% | .40 to .73 | 7 to 40% |
| 1 (periods 1, 4, 7, 10) | .81 to .92 | 44 to 74% | .56 to .76 | 26 to 37% |

- At Fishers the full year of radar alone ranks .95 and finds 79% (the yearly digging model on all three sensors
  finds 85% at the same 5%). Four Corners is much weaker.
- Windows of 3 and 4 periods are not as good as 12, and they are worse than a single period at both squares. Cause
  unknown; the three-period cliff seen with all sensors may be related.
- Other squares, share lit at the mean of the two lidar squares' cuts for the same periods (ground where little or
  nothing changed, except Suzhou W): Fishers quiet 0 to 2.4% in 24 of 26 rows (the other two 6% and 19%); Four Corners quiet 0 to 39%
  for 2018 to 2024 and 0 to 84% for 2024 to 2026; Iowa 0 to 40% (all 12: 21%) apart from one June period at 86%; Fresno 0 to 70%
  (all 12: 49%); Kolwezi 0 to 49% (all 12: 0%). The cut carries from Fishers to its quiet neighbor and not to
  farmland, Florida or the mine.
- Suzhou W, center 160 m: 0% for the windows ending February to May, 47% for the March period alone, 94% for June,
  100% from September; all 12 lights 85% of the whole square.

### Where from the yearly embedding, when from the pictures

`scripts/when_series.py`. The model keeps its full year and only says where; the date comes from the raw 30-day
Sentinel-2 mosaics at the pixels it lit (published 2025 to our 2026). A pixel's start is the first period where
NDVI sits .2 or more below the same season of 2025, in that period and the next clear one (blue over 2000 in either
year counts as cloud). Seconds on CPU, files on disk only.

| square | lit pixels | lit pixels given a start | when | pixels not lit given a start |
|---|---|---|---|---|
| Suzhou W | 2,020 | 91% | 34% in the period from Feb 4 (scene of Feb 21), 48% from Mar 6 (scene of Apr 2) | 95% |
| Kolwezi | 3,062 | 18% | 13% from Apr 5 | 1% |
| Fresno | 626 | 100% | 76% from Jun 4, 21% from Jul 4 | 37% |
| Iowa | 8 | 0% | | 1% |

- Suzhou W: 82% of the lit pixels are dated to the two periods where the clearing is seen by eye (fields through
  February, cleared by March). Median NDVI of the lit pixels: .35 in January in both years, .20 in February (.38 the
  year before), .06 in March (.50).
- The rule cannot stand in for the where step: it fires on 95% of the pixels the yearly model leaves dark at Suzhou
  (the surrounding fields lost their green too) and on 37% at Fresno (a field left fallow).
- Greenness cannot date bare ground: at Kolwezi NDVI is near .1 in both years and 82% of the lit pixels get no
  start. A brightness or radar series is untried there.
- One square with a known date. The rule and its two numbers were chosen once, before the run, and not tuned.

### A full year that slides forward a period at a time

`scripts/sliding_year.py`. The 2025 and 2026 inputs join into 23 periods in a row; each run of 12 is a full year
with all three sensors, scored against the published 2025 and against our own year ending three periods earlier.
Center 128 px of Suzhou W, Iowa, Fresno and Kolwezi; about 25 s a year, 20 min in all, MPS peak 13.8 GB.

Lit share of the inner square against the published 2025 (center 160 m in brackets), by the start date of the
year's last period:

| last period starts | Suzhou W | Iowa | Fresno | Kolwezi |
|---|---|---|---|---|
| 2025-12-06 to 2026-03-06 | 0.0% [0%] | 0.0% | 0.0% [0%] | 0.0% |
| 2026-04-05 | 0.0% [0%] | 0.0% | 0.3% [0%] | 0.0% |
| 2026-05-05 | 0.0% [0%] | 0.0% | 17.1% [83%] | 1.7% |
| 2026-06-04 | 0.0% [0%] | 0.0% | 30.1% [100%] | 3.6% |
| 2026-07-04 | 0.0% [0%] | 0.0% | 29.2% [100%] | 4.6% |
| 2026-08-03 | 0.0% [0%] | 0.0% | 22.6% [93%] | 4.7% |
| 2026-09-02 | 0.9% [0%] | 0.0% | 13.7% [57%] | 5.0% |
| 2026-10-02 | 23.8% [50%] | 0.0% | 5.1% [19%] | 3.3% |
| 2026-11-01 | 49.3% [95%] | 0.0% | 3.1% [0%] | 3.4% |

- Suzhou W was cleared by March 2026. The year first lights with the period starting October 2, seven periods
  later, and reaches the full-year figure (49.3%, center 95%) with the next one. A full year needs about half its
  periods to show the new state before the digging model fires, so the sliding year dates this site late and gains
  two to three months on a calendar-year embedding.
- Fresno, where nothing was dug: the years ending May to August light 17 to 30% and all of the center, then fade to
  3% by November. A year that ends mid-season is not quiet on irrigated fields. The Suzhou center is dark in those
  same months, so the two are not told apart by timing alone.
- Iowa stays at 0.0% in all twelve years. Kolwezi rises to 5% and stays there; its center is dark throughout.
- Against our own year ending three periods earlier, every year at every square lights 0.0%. At Suzhou W the
  highest score in that comparison is .61, under the .64 cut: three new periods move the embedding too little for
  the digging model, so the difference of two overlapping years does not isolate them.
- Suzhou W had no Sentinel-1 in the period starting 2026-07-04 (11 of 12 radar periods in the years that hold it).
- One site with a known date; three squares as controls.

`scripts/year_steps.py` reads the same sliding years without the digging model's yes or no (a second run kept the
embeddings; 21 min, MPS peak 15.4 GB). Movement is 1 - cosine on the 64 dims the digging model uses; its gate
opens between .069 and .169. Median over the center 160 m / over the rest of the inner square:

| last period starts | Suzhou W vs published | Suzhou W vs ours 3 earlier | Fresno vs published | Iowa vs published | Kolwezi vs published |
|---|---|---|---|---|---|
| 2026-03-06 | .014 / .010 | .013 / .009 | .067 / .060 | .025 / .021 | .010 / .010 |
| 2026-04-05 | .019 / .016 | .015 / .014 | .119 / .081 | .041 / .031 | .015 / .014 |
| 2026-06-04 | .031 / .033 | .016 / .017 | .190 / .108 | .225 / .175 | .018 / .019 |
| 2026-08-03 | .055 / .054 | .025 / .019 | .186 / .131 | .264 / .230 | .018 / .020 |
| 2026-09-02 | .087 / .077 | .052 / .029 | .184 / .142 | .268 / .237 | .020 / .022 |
| 2026-10-02 | .134 / .106 | .064 / .035 | .186 / .152 | .276 / .239 | .020 / .024 |
| 2026-11-01 | .166 / .130 | .066 / .044 | .180 / .162 | .273 / .239 | .022 / .027 |

- The spring clearing at Suzhou W hardly moves the yearly embedding. With four cleared periods in the year (ending
  June) the center has moved .031, the same as the ground around it, under half the gate's lower edge, and less than
  an Iowa field moves between two ordinary years (.225, which the digging model reads as nothing, probability .01).
- The center pulls away from its surroundings from the year ending with the September period, in every column;
  against our own year three periods earlier it reads .052 against .029, then .064 against .035. That is when
  buildings stand on the site (the radar first look saw the same months). What the yearly model finds here is the
  built site in the fall, not the cleared ground in the spring.
- The surroundings at Suzhou W lost their green in spring too, so center against rest is a weak contrast there;
  the low absolute movement is the firmer reading.
- Steps of 1 and 6 periods say the same as 3: no step separates the center before September.
- Fresno's center moves early (.119 by April, .190 by June) with the digging probability at .8, then the
  probability falls to .2 by November while the movement stays. Iowa moves most of all with the probability at 0.

### Disturbance alerts as the source of dates

`scripts/opera_alerts.py`. NASA's OPERA DIST-HLS maps are made from the same Sentinel-2 and Landsat scenes, at 30 m,
and carry a date of first disturbance per pixel, in one layer for plant loss and one for any surface change. No
model runs on our side; the files are free with an Earthdata token and are read in small windows. The alert file
looks back about a year; yearly maps exist for 2023, 2024 and 2025. A radar version (DIST-ALERT-S1) lists only 10
files over Suzhou W, from 2026-01-04 to 2026-02-28, and was not read.

The newest alert file (2026-11-30 to 2026-12-02), center 1.28 km of each square, confirmed alerts only:

| square | plant loss, marked | its center half | surface change, marked | months first marked (plant loss) |
|---|---|---|---|---|
| Suzhou W | 55.4% | 91.9% | 41.4% | Feb 283 px, Mar 265, Apr 231, May 64, Jul 168 |
| Iowa | 0.0% | 0.0% | 0.8% | |
| Kolwezi | 0.8% | 0.2% | 0.5% | |
| Fresno | 30.7% | 17.6% | 24.7% | Mar 42, Jun 293, Jul 210 |

- Suzhou W: the site is marked and dated to February through April 2026, where the clearing is seen by eye. In the
  center, a tenth of the marked pixels start by Feb 11, half by Mar 13, three quarters by Apr 26. The surface-change
  layer starts later (April and July).
- Fresno: about a third of the square is marked, in June and July, on fields where nothing was dug. The square sits
  where two tiles overlap and their records differ (30.7% in T10SGF, 36.7% in T11SKA). The yearly digging model
  lights 1.7% here from 2025 to our 2026.
- Kolwezi: almost nothing marked, where the yearly digging model lights 8.3% of the 2.56 km square. Not looked into.

Against lidar, using the yearly maps that fall inside the lidar interval, on our 10 m grid, inner pixels, either
layer confirmed:

| square | maps | moved ground marked | unchanged ground marked | marked that is moved |
|---|---|---|---|---|
| Fishers | 2023 | 22.3% | 2.7% | 61.8% |
| Fishers quiet | 2023 | (99 px) 0% | 0.3% | |
| Four Corners | 2023, 2024 | 17.0% | 8.6% | 92.1% |
| Four Corners quiet | 2023, 2024 | (9 px) 0% | 7.0% | |

- The lidar flights are 2016 to 2024 at Fishers and 2018 to 2025 at Four Corners, and the maps start in 2023, so
  most of the moved ground was dug before any map could mark it. The low share found says nothing about how well a
  dig is caught in its own year; when each lidar pixel was dug is not known.
- What the table does show: at Fishers 62% of what the 2023 map marks is moved ground (surface-change layer alone
  78%, plant-loss layer alone 55%), and quiet ground there stays empty. At Four Corners the plant-loss layer marks
  7% of a square where the ground did not move (pasture, scrub and wetland).
- One site with a known date. The maps say that plants or surface changed and when, not that ground was dug.

### Months read out of a full-year run

The yearly embedding is made in the model's last step: a pooler reads every token of a cell's neighborhood (twelve
periods, three sensors) into one vector per pixel. Until that step the periods are separate. `scripts/month_read.py`
runs the encoder once on the full year as usual, then runs the pooler again once per period, allowed to read only
that period's tokens. Each read gives a 128-number vector of the same kind as the yearly embedding, for one period.
The all-periods read through this path matches the stock path exactly (largest difference 0).

What is kept, per 1.28 km square, both years (the inner tokens are never written):

| Form | Size |
|---|---|
| Per-period vectors (int8) only at pixels the yearly model lights | 6.2 MB at Suzhou W (half the square lit), 0.4 MB at Fresno and Kolwezi |
| Squeezed, every pixel: distance from the same season a year earlier and the digging score of that pair, one byte each per period | 24 bytes a pixel, 0.4 MB |
| A start period only | 1 byte a pixel |

Cost: about 70 s a square for two years on MPS, 13.3 GB.

Are the periods separate? Mean cosine distance between per-period vectors, 2025, inner square:

| Square | From the next period | From the period six on | From the yearly vector |
|---|---|---|---|
| Suzhou W | .075 | .158 | .091 |
| Iowa row crops | .149 | .298 | .167 |
| Fresno | .114 | .252 | .144 |
| Kolwezi | .065 | .175 | .079 |

A period's vector is colored by the year around it. The same days read inside two different years (2025's last
period and the first period of the year ending 2026-12-01) sit .031 apart at Iowa, .056 at Kolwezi, .067 at Fresno
and .107 at Suzhou W.

Each 2026 period against the same season of 2025, median distance at pixels the yearly model lights and at the rest:

| 2026 period | Suzhou W lit | rest | Kolwezi lit | rest | Fresno lit | rest | Iowa (none lit) |
|---|---|---|---|---|---|---|---|
| 01-05 | .091 | .064 | .157 | .078 | .273 | .295 | .132 |
| 02-04 | .128 | .071 | .462 | .280 | .186 | .207 | .190 |
| 03-06 | .228 | .169 | .321 | .183 | .179 | .179 | .214 |
| 04-05 | .251 | .176 | .310 | .047 | .109 | .236 | .157 |
| 05-05 | .282 | .210 | .296 | .079 | .116 | .193 | .098 |
| 06-04 | .343 | .334 | .234 | .060 | .308 | .106 | .345 |
| 07-04 | .387 | .313 | .232 | .082 | .302 | .098 | .487 |
| 08-03 | .327 | .297 | .222 | .092 | .340 | .108 | .461 |
| 09-02 | .442 | .355 | .175 | .078 | .448 | .129 | .433 |
| 10-02 | .487 | .389 | .214 | .115 | .516 | .141 | .334 |
| 11-01 | .446 | .309 | .242 | .046 | .350 | .143 | .285 |

Unchanged ground moves a great deal from one year to the same season of the next (weather, cloud, crops), so the
distance alone does not find anything. The digging model applied to a pair of per-period vectors lights most of
every square in some period.

A start date from the squeezed form, run as a one-off (not in a script): a pixel starts at the first period where
its distance is more than .05 above the median of the square's unlit pixels, in that period and the next. The
threshold was not tuned.

| Square | Lit pixels given a start | Where the starts fall | Unlit pixels the rule also fires on |
|---|---|---|---|
| Suzhou W (cleared February to April) | 95% | 21% Jan, 22% Feb, 21% Mar, 15% Apr periods | 43% |
| Kolwezi | 100% | 72% Jan, 24% Feb | 19% |
| Fresno | 100% | 93% Jun | 61% |
| Iowa | none lit | | 53% |

Reading: the rule dates, it does not find. It means something only at pixels the yearly model already picked. At
Suzhou W the raw greenness rule of an earlier part was sharper (82% of lit pixels in two periods). At Kolwezi
greenness gave no date for 82% of lit pixels (bare ground); the per-period vectors date all of them, with nothing
to check the dates against. The lit Kolwezi pixels already differ in January, so that change may predate 2026.

### How sharp in time: a planted change

`scripts/month_sharp.py` takes a square's real 2025 inputs and replaces the center 320 m, in all three sensors, with
the same pixels' imagery from the first period (January), for one period (2025-07-05) or for that period and every
later one. Distance between the planted and the real per-period vectors, middle of the patch:

| | Jun | Jul (planted) | Aug | Other periods | Yearly vector |
|---|---|---|---|---|---|
| Iowa, one period | .050 | .611 | .028 | .016 to .049 | .153 |
| Kolwezi, one period | .026 | .122 | .016 | .005 to .016 | .011 |

Planted from July on: Iowa .084 to .244 in the periods before, then .635, .659, .776, .398, .345, .272; Kolwezi
.043 to .095 before, then .150, .203, .178, .142, .135, .086. Ground at least 320 m from the patch moved 0.000 in
every period.

A single 30-day period is resolved. A change that lasts leaks into the earlier periods of the same year, and the
step still falls at the right period. The planted change is blunt (hard-edged, every sensor, summer swapped for
winter); real changes are subtler.

### Periods of 10 days

`inputs.py` takes a period length; twelve 10-day periods ending 2026-05-05 and 2025-05-05 at Suzhou W (tags
`2026d10`, `2025d10`). `scripts/month_fine.py` reads them one at a time. Landsat is missing in 2 of 12 periods of
2026 and 1 of 2025, Sentinel-1 in 1 of 2025.

Planted change at the 10-day step (2025, period starting 03-06): one period, .189 at the planted period and .019 or
less elsewhere; from then on, .047 to .068 before and .180 to .249 after. The model keeps 10-day periods apart about
as cleanly as 30-day ones.

Real imagery, 2026 against the same days of 2025, median distance at lit pixels minus unlit:

| 01-05 | 01-15 | 01-25 | 02-04 | 02-14 | 02-24 | 03-06 | 03-16 | 03-26 | 04-05 | 04-15 | 04-25 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| +.051 | +.061 | +.051 | +.064 | +.085 | +.023 | +.113 | +.057 | +.076 | +.086 | +.095 | +.082 |

The gap is flat in January, rises in mid-February and peaks in early March; OPERA dated the clearing a tenth done by
February 11 and half by March 13. There is no crisp date. Unlit ground alone moves .074 to .389 between the two
years depending on the period (.389 in the period starting 02-24, both lit and unlit; not looked at, cloud is the
guess), which is larger than the signal. The limit at this step is the imagery, one pass per period, not the model.

The model reads twelve dated periods of one image per sensor, and a sensor can be empty in a period. Not tried:
periods placed on the clearest dates instead of fixed bins, radar alone in cloudy periods, more than twelve periods.

Sub-annual embeddings exist elsewhere: Google offers AlphaEarth at custom cadence (Custom Satellite Embeddings, down
to 5 days), and TerraTorch's OlmoEarth wrapper can stack per-timestep tokens instead of pooling them. A search did
not turn up the pooler read one period at a time after a full-year encode.

### A neighborhood instead of a pixel, and teaching more kinds of ground

Two questions about the digging model itself: does it do better when it sees the pixels around a pixel, and does it
do better when farms, marsh and storm ground are taught as ground nobody dug (the shipped model saw those only as
tests)?

First look, on the eight lidar squares on disk (`scripts/neighborhood.py`): the shipped model's score averaged over
a small neighborhood gains a little (average precision at Mountain Pass .687 to .728 at 50 m, Fishers .845 to .853,
Four Corners .928 to .937, Lakewood Ranch unchanged). It clears lit pixels far from any digging and does not reduce
the rim. Models taught fresh on three sites were too weak to compare, so the teaching set was rebuilt.

`scripts/teach_set.py` rebuilds the model's teaching data as whole grids: the 27 US repeat-lidar sites (11 building,
3 mining, 6 farm, 3 marsh, 2 burn, 1 dunes, 1 storm), each the full 10 km lidar tile on the published 10 m grid with
the published embeddings of its two years. About a minute a site, 6.2 GB in all, peak 2.4 GB.

`scripts/fit_v2.py` puts every site in one of four folds and scores it only with models taught without its fold.
At non-digging sites only the unchanged ground counts. Candidates: the shipped recipe (logistic regression on
`[b, a, a*b, (a-b)^2]`); the same with farms, marsh and storm taught as not digging; and a small network on the same
features reading 1 pixel, a 5 x 5 pixel neighborhood, or 9 x 9. Share of unchanged ground lit is at the cutoff that
finds 60% of held-out moved ground (the mean over sites).

| Candidate | Mean AP, 14 digging sites | Lit: digging sites | farm | marsh | storm | burn | dunes |
|---|---|---|---|---|---|---|---|
| Shipped recipe | .610 | 4.4% | 4.1% | 21.3% | 0.3% | 1.6% | 1.2% |
| Shipped recipe, all kinds taught | .603 | 3.3% | 1.8% | 0.2% | 0.4% | 4.3% | 10.6% |
| Network, 1 pixel | .555 | 4.0% | 1.0% | 1.6% | 8.6% | 1.2% | 0.0% |
| Network, 5 x 5 | .548 | 3.4% | 1.1% | 1.1% | 5.5% | 0.5% | 0.0% |
| Network, 9 x 9 | .538 | 4.4% | 0.8% | 1.6% | 4.2% | 0.8% | 0.0% |

- Nothing beats the shipped recipe at ranking dug ground. Its .610 here matches the .617 of the first fit, so the
  rebuilt teaching set behaves like the original.
- A neighborhood does not help. The networks rank 1 pixel, then 5 x 5, then 9 x 9. Averaging any candidate's score
  over 3 x 3 pixels moves mean AP by .00 to .015. Each published vector already reads a 160 m neighborhood inside
  the model.
- Teaching farms and marsh as not digging does what it says: marsh lit falls from 21.3% to 0.2% and farm from 4.1%
  to 1.8%, for .007 of mean AP. Burn and dunes get worse (there is one dunes site and two burns, so a held-out one
  has little or nothing like it left to learn from).
- Fields that become building sites are not lost by teaching farms. Share of moved ground found at the five
  building sites on former farmland, shipped recipe then all kinds taught: Fishers .772 and .703, New Albany .685
  and .668, Columbus .935 and .921, Aurora .711 and .753, Brighton .448 and .493. Mean .710 and .708. Fishers alone
  loses seven points.
- The networks are better at the mines that the logistic model does worst on (Hibbing .306 to .559 with 5 x 5,
  Mountain Pass .710 to .786) and worse at Midwest building sites (Aurora .726 to .411, New Albany .549 to .371).
- Sites differ far more than candidates do: AP runs from .2 (Brighton) to .84 (Las Vegas NW) under every candidate.

Limits: one seed and no tuning for the networks (4,000 steps each); the fold split is one draw; the Fresno farm
square of section 7 lies inside the Fresno teaching tile, so it is not an outside check for a model taught on farms.
The shipped `models/olmo_earthwork.json` is unchanged.

### The v2 model

`scripts/export_v2.py` writes `models/olmo_earthwork_v2.json`: the shipped recipe with farms, marsh and storm also
taught as ground nobody dug, weights from all 27 sites, the shipped gate on plain change, and a cutoff (.560) set on
the held-out fold scores where 60% of moved ground is found. Held out and gated, the shipped recipe and v2 rank dug
ground the same (mean AP .577 and .579); unchanged ground lit: marsh 7.2% and 0.5%, farm 6.3% and 3.9%, digging
sites 4.7% and 3.9%, storm 0.4% and 1.0%, burn 5.4% and 10.4%. Burns are the cost.

`scripts/v2_check.py` runs both models on the squares on disk. Share of inner pixels lit:

| Square | Pair | Shipped | v2 |
|---|---|---|---|
| Suzhou W | published 2025 to ours 2026 | 49.3% | 57.1% |
| Suzhou W | published 2023 to 2025 | 1.5% | 1.4% |
| Kolwezi | published 2025 to ours 2026 | 8.3% | 9.6% |
| Mobimbi | published 2025 to ours 2026 | 1.6% | 2.6% |
| Xiong'an E | published 2023 to 2025 | 52.8% | 42.0% |
| Xiong'an W | published 2023 to 2025 | 30.1% | 29.9% |
| Fresno irrigated fields | published 2023 to 2025 | 14.7% | 0.3% |
| Fresno irrigated fields | published 2025 to ours 2026 | 1.7% | 0.0% |
| Iowa row crops | both pairs | 0.0% | 0.0% |
| Four quiet lidar squares | published 2025 to ours 2026 | 0.0% | 0.0% |

- The known building site still lights, a little more. The irrigated fields that lit as whole parcels go dark.
- The Fresno square lies inside the Fresno teaching tile (other years), so that drop is expected and is not an
  outside test. No irrigated field away from the teaching sites has been checked.
- At the four lidar squares v2 finds more moved ground (Fishers 84.7% to 88.8%, Mountain Pass 38.2% to 44.1%) and
  lights more unchanged ground (Fishers 5.0% to 6.9%, Mountain Pass 9.9% to 11.2%), with average precision the
  same to .005. That is the lower cutoff, not a better ranking.
- `scripts/score.py` and the month read now load v2 (`EARTHWORK_MODEL=olmo_earthwork` gives the first model).

The month read rerun with v2 (same four squares, 275 s, 14.9 GB on MPS). Each 2026 period against the same season
of 2025, share of pixels the digging model calls dug, first model then v2:

| Square, pixels | First model | v2 |
|---|---|---|
| Fresno, whole square | 3% to 81%, over 14% in eight of eleven periods | 0% to 7% |
| Iowa, whole square | 13% in the February period, else 0% to 2% | 0% to 1% |
| Suzhou W, lit by the yearly model | 3%, 28%, then 98% to 100% from March | 6%, 34%, then 99% to 100% from March |
| Suzhou W, the rest | 2%, 4%, 59% in March, 98% to 100% from June | 1%, 2%, 58% in March, 98% to 100% from June |
| Kolwezi, lit by the yearly model | 49% in January, then 80% to 100% | 54% in January, then 88% to 100% |
| Kolwezi, the rest | 99% February, 60% March, else 1% to 15% | 100% February, 67% March, else 1% to 20% |

- Farmland no longer sets off the digging model in single periods. Fresno is inside a teaching tile; Iowa is not.
- The March switch at Suzhou W is unchanged, and so is the whole square lighting from June. That is not a farm
  mistake the new teaching reaches.
- Kolwezi's February and March are the cloudy periods found earlier; v2 does not change them.

### A square read year by year

`scripts/area_years.py` runs v2 on every pair of neighboring published years, 2017 to 2025, for a square whose
published history is on disk, and keeps for each pixel the years it lights and the first of them. No weights are run
and nothing is downloaded. At the lidar squares the years are checked against the labels: ground that moved between
the two flights should light in some year between them.

| Square | Moved ground lit in some year between the flights | Lit by the one pair spanning the flights | Unchanged ground, some year | Unchanged, the one pair |
|---|---|---|---|---|
| Fishers (building) | 80.2% | 88.8% | 3.0% | 6.9% |
| Four Corners (mine) | 25.5% | 57.4% | 3.2% | 5.7% |
| Mountain Pass (mine, center 640 m) | 30.2% | 17.6% | 1.9% | 8.6% |
| Lakewood Ranch (building, center 640 m) | 98.3% | 99.0% | 65.1% | 65.3% |
| Fishers quiet | 11 of 99 px | 42 of 99 px | 3.3% | 1.4% |
| Four Corners quiet | 0 of 9 px | 0 of 9 px | 0.0% | 0.0% |

First year lit, share of the moved ground that lights at all:

| Square | Years |
|---|---|
| Fishers | 2018 20%, 2019 2%, 2020 2%, 2021 58%, 2022 14%, 2023 5% |
| Four Corners | 2019 62%, 2020 11%, 2021 9%, 2022 7%, 2023 4%, 2024 6% |
| Mountain Pass | 2020 35%, 2021 62%, 2022 3% |
| Lakewood Ranch | 2019 83%, 2020 17% |

- At Fishers the years come out as whole blocks: each subdivision or lot carries one year, and the blocks follow
  the lidar outlines (`results/area_years_truth-fishers-in.png`). Nothing on hand says whether the years are right.
- Year steps find less than one long pair where the ground changes slowly (Four Corners 25.5% against 57.4%) and
  more where it is reworked and then settles (Mountain Pass). A step of one year is not always enough change.
- Quiet ground stays quiet year after year: Iowa and Fresno 0.0% in all eight pairs, Four Corners quiet 0.0%,
  Fishers quiet 0.0% to 1.7% a year, 3.5% over the eight years together. Counting any of eight years adds the false
  alarms of each.
- A long pair is not safe either. Suzhou W, still fields through 2025, lights 0.0% in seven of eight neighboring
  pairs (6.4% in 2020), but 2017 against each later year climbs from 0.0% to 45.2% by 2025. Slow drift over many
  years passes the gate.
- Fishers and Four Corners are teaching sites for v2, so the found shares run high. The year of first light is not
  something the model was taught.

### The years checked against a picture a year

`scripts/year_pictures.py` reads one clear mid-summer Sentinel-2 picture a year for a square (the scene with the
least cloud and shadow in its own mask, June 15 to September 5) and sets them beside the first-year map
(`results/year_pictures_truth-fishers-in.png`). By eye at Fishers, block by block:

| Block | Model's first year | The pictures |
|---|---|---|
| Large block, north | 2021 | Crop field through 2020 (bare in July 2019, green again in 2020); graded with roads cut in August 2021; buildings from 2022 |
| East edge | 2018 | Green in 2017; bare soil in July 2018; a building by 2019 |
| West of center | 2023, rim 2024 | Green through 2022; bare in July 2023; built by 2024 |
| Southwest corner | 2019 | Green in 2018; bare in July 2019 |

- All four blocks carry the year the ground was opened. The north field lying bare for a summer in 2019 did not
  light; the grading two years later did.
- A plain rule on the same pictures (first year summer NDVI falls under .35) agrees with the model's year on 52% of
  lit pixels at Fishers and is two years early on 25%, which is that 2019 bare field. The rule also fires on 40% of
  pixels the model never lights. It is a weaker judge than the eye and is kept only as a rough number.
- The rule is of no use on desert (Mountain Pass, nothing green to lose).

The other squares by eye (`results/year_pictures_<name>.png`):

| Square | Model's first year | The pictures | Reading |
|---|---|---|---|
| Lakewood Ranch | 2019 for most, 2020 in the east | Pasture through June 2019 with the first clearing at the ponds; the whole square graded by July 2020 | Work began between those two pictures. 2019 fits; one picture a year cannot settle it |
| Suzhou W, strip along the north edge | 2020 | No strip in August 2019; a cleared strip in August 2020 | Right. The one lit pair before 2026 is real ground work, not a false alarm |
| Four Corners | 2019 for the largest part | Settling ponds whose water, clay and plant cover shift every year | Cannot be judged by eye |
| Mountain Pass | 2020 and 2021 blocks | Bare rock and waste in every picture; tracks and tones shift | Cannot be judged by eye |

So the year can be checked by eye where digging replaces green ground (the three building squares), and not at the
two mines.

A longer step between the years, lit in any pair that many years apart inside the lidar years:

| Square | 1 year: moved, unchanged | 2 years | 3 years | 4 years |
|---|---|---|---|---|
| Fishers | 80.2%, 3.0% | 92.5%, 7.4% | 93.3%, 6.7% | 95.8%, 9.1% |
| Four Corners | 25.5%, 3.2% | 33.2%, 2.1% | 52.7%, 7.7% | 57.3%, 12.2% |
| Mountain Pass | 30.2%, 1.9% | 55.8%, 13.0% | 62.7%, 8.9% | 55.4%, 24.1% |
| Fresno fields (whole square, 2017 to 2025) | 0.0% | 0.2% | 2.7% | 14.4% |
| Suzhou W (whole square, 2017 to 2025) | 6.4% | 12.1% | 18.9% | 27.4% |
| Iowa, Four Corners quiet | 0.0% | 0.0% | 0.0% | 0.0% |

Longer steps find more of the slow digging at the mines and bring false alarms with them: the Fresno fields come
back at four years and Suzhou W farmland climbs with every added year. Two years is the mildest trade at Fishers;
no step length is clean at the mines.

### One area in depth: the DeKalb, Illinois data center campus

A 5.12 km square at 41.895, -88.745 (`scripts/area_history.py dekalb 41.895 -88.745 512`, then `area_years.py`).
Public record: ground broken in 2020 with two buildings, three more started in January 2022, open November 2023.
Share of the square lit in each pair of neighboring years: 2018 1.3%, 2019 2.4%, 2020 8.9%, 2021 7.2%, 2022 8.2%,
2023 to 2025 2.3% to 2.5%; 18.0% lit in some year. The map (`results/area_years_dekalb.png`) shows one connected
complex about 2.4 km across in the middle of the square, in blocks first lit in 2019, 2020, 2021, 2022 and 2023.
The blocks have not yet been checked against pictures.

`scripts/all_passes.py dekalb 90 110 320` pulls every Sentinel-2 pass over the 3.2 km crop holding the complex,
2017 to 2025, keeping those the scene's own mask calls under 20% cloud and shadow, to date each block to the month.
The pull kept 409 passes (23 in 2017, 41 to 60 in each later year), 340 MB on disk, in 561 s. The passes have not
been read yet.

Lidar: three 3DEP flights with 1 m tiles cover the square: spring 2017 (IL_4_County_QL1_LiDAR_2016_B16, only the
east quarter of the square), November 2017 to April 2018 (IL_LaSalle_B2_2017, all of it) and a project flown
November 2024 to March 2026 (IL_19County_D24, all of it; the dates are the whole project's, the day over DeKalb is
not known). `scripts/area_lidar.py dekalb IL_LaSalle_B2_2017 IL_19County_D24` differences the last two on the
square's grid (48 s, peak 2.7 GB): 8.5% of the square moved over 0.5 m, 81.8% unchanged, 9.6% unlabeled.
`area_years.py` now reads it. Of the moved ground 92.9% lights in some year (the single pair 2017 to 2025 lights
96.0%); of the unchanged ground 7.5% lights in some year (11.9% by the single pair). First year lit, on moved
ground: 2018 1%, 2019 19%, 2020 48%, 2021 6%, 2022 12%, 2023 10%, 2024 1%, 2025 3%. The lidar outline matches the
complex on the year map. DeKalb is not one of the 27 teaching sites, but the v2 model was fitted on Midwest building
sites like it. The lidar says that ground moved between the flights, not when: the years still need the pictures.

The month, block by block (`scripts/block_months.py dekalb`; 356 passes without snow; 13 blocks of 5 ha or more on
the year map; series in `results/block_months_dekalb.png`, pictures in `results/block_strip_dekalb_<block>.png`).
For each block the script gives the last pass it was as green as a growing field and the first pass, with the
farmland around it green, where it was not and stayed that way for 400 days. The start lies between the two, and
the pictures narrow it. Read by eye:

| Block | Year on the map | Bracket from greenness | Start seen in the pictures |
|---|---|---|---|
| 2020a, 63 ha | 2020 | Sep 26 2019 to Jul 14 2020 | plain bare field through Jun 12 2020, roads and pads on Jun 29 2020 |
| 2021a, 11 ha (and 2022c, same field) | 2021 | Jul 24 to Aug 6 2021 | standing crop Jul 24 2021, cleared Aug 1, graded Aug 6 |
| 2023a, 30 ha | 2023 | Oct 10 2022 to Jul 4 2023 | plain bare field through May 3 2023, pad and roads on May 23 2023 |
| 2019a, 53 ha | 2019 | Jul 15 to Aug 29 2019 | thin weedy field in July 2019 (the wet spring), dark worked ground Sep 13 and 23 2019, pad and haul roads on Sep 26 2019, roof on by Dec 22 2019; a second building beside it from Apr 2020 |
| 2022a, 22 ha | 2022 | Sep 25 2021 to Jul 9 2022 | standing crop Sep 27 2021, a new road and cleared pads on Nov 21 2021 (no clear pass in between) |

The year on the map is the year the pictures show for four of the five blocks, and the pictures give the start to
within one to three weeks (eight weeks at 2022a, where October 2021 has no clear pass). 2022a is the one miss: the
ground opened in autumn 2021 and the map says 2022. The 2020a date fits the public record (ground broken mid 2020).
2019a is a different building from the data center, a large roofed shed northwest of it: that is why it lights a
year before the campus start. An earlier note here called 2019a bare all of 2020; the wider strip
(`block_months.py dekalb 2019a 2019-06-01 2020-12-31`) shows a pale roof, not soil. The script's own guess at the
start inside the bracket (the block turning uneven) was two to three weeks late at 2020a and 2023a and absent or
wrong elsewhere: the pictures decide, not that rule. A winter start cannot be told from a bare field by greenness;
it shows only when pads and roads appear.

Seven more blocks, 80 ha together, stay green every later summer by their median greenness, which reads as "still
a field". Checked by eye in one clear midsummer picture a year and against the lidar
(`results/block_summers_dekalb.png`; the lidar columns are in the script's table):

| Block | Lidar moved, unchanged | What the pictures show | Verdict |
|---|---|---|---|
| 2020b, 38 ha | 38%, 30% | the ground around and between two buildings that stand by Aug 2020 and a third by 2022; lawns, basins and leftover field | real, year right; the green is grass and the field left over |
| 2020e, 6 ha | 44%, 38% | a pale graded patch from Aug 2020 on | real, year right |
| 2020d, 6 ha | 82%, 6% | crop through Sep 27 2021, worked ground and a new road Nov 21 2021, a pond dug Jun 2022 and full of water by Jul 29 2022 | real digging, map year a year and a half early |
| 2022b, 6 ha | 21%, 39% | a strip of field beside a building that goes up in 2022; the strip itself stays green | the edge of a real site |
| 2020c, 8 ha | 9%, 67% | a field through Oct 2024; pads inside it from Apr 2025 | nothing in 2020; ground opens spring 2025 |
| 2018a, 7 ha | 8%, 87% | a crop field every summer, beside a building already there in 2017 | false alarm |
| 2025a, 7 ha | 15%, 67% | a crop field every summer through Aug 2025 | false alarm, as far as the pictures go |

So "green every later summer" does not mean "not a building site": a block's median stays green when the block is
the lawn, basin or margin of a site, or a pond. Two of the seven (14 ha) are plain false alarms, one (8 ha) has
the wrong year by five, one has it wrong by a year and a half, and three are real ground work in or next to the
year given. Counting all 13 blocks: 9 hold real ground work in or within a year of the map's year (about 234 of
the 263 ha), 2 are real but dated wrong, 2 are false. These are one reading of small pictures by one reader, and
the 2022b and 2025a calls are the least sure.

Block 2020c shows a limit of the map itself: it keeps the FIRST year a pixel lights, so a false light in 2020
hides the true one in 2025. The 2024 to 2025 pair does light that ground (next part).

Our own 2026 at the south edge of the campus (`scripts/run_site.sh dekalb-south 41.8863 -88.7396 128 2026-12-01`,
a 1.28 km square centered on block 2020c; then `embed.py dekalb-south 2026p mps` and `scripts/now_picture.py
dekalb-south`; picture `results/now_dekalb-south.png`). About 3 minutes in all, 25 MB on disk, 264 small Landsat
window reads; peak 11.3 GB for one sensor set and 17.3 GB when `embed.py` runs all four sets in one go.

No radar here: the published run's scene list for 2025 has no Sentinel-1 at this square, and the catalog of
terrain-corrected Sentinel-1 holds none over it in 2023 or 2025 and one scene in 2026 (Nov 15). So the published
2025 and both of our years are Sentinel-2 plus Landsat. Our own 2025 matches the published 2025 at cosine .992
(inner square) and the null pair lights 0.0%.

| Pair | Lit, inner square | Lit, whole square |
|---|---|---|
| published 2023 to published 2024 | 0.1% | |
| published 2024 to published 2025 | 24.8% | 16.4% |
| published 2025 to our 2026, with the one radar period | 14.1% | 20.7% |
| published 2025 to our 2026, no radar | 14.6% | 20.9% |
| our 2025 to our 2026, no radar | 9.0% | 17.4% |

By eye against the 30-day Sentinel-2 mosaics: the 2024 to 2025 pair lights the pads and the road that appear in
spring 2025 (block 2020c and the ground east of it). The 2025 to 2026 pair lights the north half of the square,
which by October 2026 is one graded site with a long building footprint, and leaves the field to the south dark,
though that field changed crop and looks half fallow in 2026. It also lights a strip down the east edge and a
line along the south edge; both are in the outer 320 m of the square, where the model has less ground around
each pixel, and the east strip is a field in the pictures. The lone radar period changes nothing. So the 2026
read places this year's ground work on the right ground. It is one square, checked by eye by one reader; there is
no lidar after 2025 to count against.

The month read here (`scripts/month_read.py` with radar left out of both years, 55 s, peak 9.9 GB,
`results/month_read_dekalb-south.log`) does not date anything. Read one period at a time against the same season
of 2025, the digging model lights the ground the yearly pair leaves dark almost as often as the ground it lights:
January 88% of lit ground and 52% of the rest, September 100% and 94%, May 1% and 5%. At this square a single period cannot be read this way; the next two parts say why, and show a block
where it can.

The month read for a past year, at the block with the sharpest picture date (2021a and 2022c, one field: standing
crop Jul 24 2021, cleared Aug 1, graded Aug 6). A 1.28 km square on it, 2020 and 2021 both made by us from the
published run's own scenes, radar left out of both (the catalog has two radar periods in 2021 and none in 2020):
`inputs.py dekalb-2021 41.8943 -88.7354 <year> 128`, `landsat_l1.py`, then `MONTH_YEARS=2020,2021
MONTH_SENSORS=sentinel2_l2a,landsat month_read.py dekalb-2021` (55 s, peak 9.9 GB, 264 Landsat window reads) and
`scripts/month_at_block.py dekalb dekalb-2021 2021a 2022c`. Each 30-day period of 2021 is read against the same
period of 2020; share over the cut inside the block and on ground the year map never lights:

| Period from | Block | Never-lit ground |
|---|---|---|
| Jan 6 | 38% | 0% |
| Feb 5 | 32% | 3% |
| Mar 7 | 6% | 12% |
| Apr 6 | 9% | 6% |
| May 6 | 4% | 3% |
| Jun 5 | 4% | 3% |
| Jul 5 | 7% | 5% |
| Aug 4 | 99% | 6% |
| Sep 3 | 98% | 5% |
| Oct 3 | 100% | 100% |
| Nov 2 | 100% | 3% |
| Dec 2 | 100% | 9% |

The block switches on in the period starting Aug 4 2021 and stays on; the pictures put the clearing at Aug 1. So
here the weights give the same month as the pictures. Two flaws in the same table: October lights everything, the
never-lit ground included (cause not looked into), and a third of the block lights in January and February, six
months before anything happened.

The same per-block read on the 2026 square (`month_at_block.py dekalb dekalb-south 2020c`) shows why the first try
failed there: ground the year map never lights is quiet through May 2026 (0% to 14%) and then lights 24% in June,
60% in July and 99% to 100% in August and September. That is the field in the south of the square, which grew a
crop in 2025 and stands half fallow in 2026. A field changing use sets off the single-period read, though the
yearly pair leaves it dark. So the month read worked at one block and failed at one square: one for one, not yet a
rule either way. What it would take to trust it: more blocks with a picture date, and a way to tell a period that
lights everything (October 2021) from a real start, such as asking that the block stay lit in the periods after
while the never-lit ground around it does not.

Dates in one place: `results/dig_dates_dekalb.csv` (per block, the last clear pass with plain ground and the first
with ground work, read by eye; 2020b and 2020e start with 2019a on Sep 26 2019, 2022b is the least sure).
`scripts/dig_date_map.py dekalb` draws them: `results/dig_date_map_dekalb.png`, the blocks filled in viridis by
the date ground work is first seen, the two false alarms as dotted outlines. Only blocks of 5 ha or more are on it.

### A second area: Ashburn, Virginia, mapped by month

Ashburn is dense data center ground with no crop fields, so it has little of the seasonal noise of DeKalb. Two
squares: a first 5.12 km one (`ashburn`, center 39.02, -77.46) and then a box of 8.96 km (`ashburn-box`, center
39.0067755, -77.454495, 896 px, covering -77.504935, 38.974887 to -77.404055, 39.038664).

**The map.** `area_history.py` and `area_years.py` give the first-lit year from the published embeddings (5.12 km
square: 14.9% lit in some year, compact building-sized blocks; box: 10.0%). `all_passes.py` pulls every clear
Sentinel-2 pass (5.12 km square: 414 passes, 921 MB, 16 min; box, 2017 to 2026: 417 passes, 2.8 GB, 19 min) and
now saves each pass's scene mask. `dig_months.py` dates every lit pixel on its own: greenness divided by the
greenness of never-lit vegetated ground in the same pass, then the pass, within the lit year and the year before,
where the mean of the year before minus the mean of the year after is largest. In the 5.12 km square 82% of the
39,166 lit pixels get a month (a fall of .25 or more); 83 to 89% of those fall inside their map year for 2018 to
2020, 60 to 74% for 2021 to 2024, 48% for 2025 (no 2026 passes were on disk for that run). Pixels in one block
mostly land on the same month. No date has been checked against a picture strip yet. `dig_months_map.py` (marimo,
lonboard 0.17) draws one square per pixel in viridis cut into one step per month, over a gray Sentinel-2 backdrop,
filling the window.

**What the map misses** (`missed_digs.py`, 5.12 km square, `results/missed_digs_ashburn.png`). Ground green in
2017 and cleared by 2025, judged from the pictures alone: 230 ha, 94.7% lit by the year map; a lower cut adds 1 to
3 points. Ground already open dirt in summer 2017 (low greenness, red well above blue; a rough rule): 115 ha, 27%
on the map; the nine sites of 3 ha or more are 10 to 50% lit. The first pair of years is 2017 to 2018, so a site
already open in 2017 has no undisturbed year to be compared with. 44% of lit pixels show no fall in greenness, and
63% of those were not green to begin with (bare ground that got built on): a year, no month.

**Before 2017.** Planetary Computer over Ashburn: Sentinel-2 on 15 days from August to December 2015 (none mostly
clear in October) and 66 days in 2016 (every month); Sentinel-1 on 2 days in August to December 2015, 2 in January
to August 2016, 2 to 3 a month from September 2016; Landsat every month. A year from August 2015 can be run
through the weights without radar; its partner should be our own year over the same months, also without radar.
Not run.

**Our own 2026 over the box.** The box is tiled by 42 squares of 1.28 km (`box_squares.py`, rows from pixel 93);
each gets our own inputs to December 1 2026, Landsat Level-1 windows (`run_box_landsat.sh`, 132 reads a square,
12 of 12 periods), and the model (`run_box_embed.sh`, about 50 s and 13 to 15 GB a square for two sensor sets).
The published 2025 used all three sensors in all 12 periods here; ours has radar in 11 of 12. `box_now.py` scores
published 2025 against ours and stitches the squares. With the first 14 squares done, 1.1% of the ground lit, and
the outer 320 m of squares lit no more than their middles (1.0% against 1.4%), so the seams add no false alarms
there. With all 42 squares done: 1.2% lit (8,244 pixels), the same 1.2% with radar left out on our side, middles
of squares 0.9% and the outer 320 m 1.3%. Of those pixels 4,440 had not lit in any published year and join the
map as 2026; 77% of them get a month. Over the whole box 84,691 pixels are lit in some year and 80% get a month
(402 passes, January 2017 to December 3 2026). The share of dated pixels whose month falls inside the year the
map gives them is 57% for 2025 and 56% for 2026, the lowest of the nine years (2020 is 92%). The null check (ours
2025 against published 2025) is not done, and no dig month here has been checked against a picture strip.

**Pictures on a click.** In `dig_months_map.py` a click anywhere on the map shows three Sentinel-2 pictures of
that spot, 800 m across: the nearest clear pass 45 days to 14 months before the dig date, the first clear pass at
or after it, and the most recent clear pass. They are read from the passes on disk at the moment of the click
(about 4 s the first time). A click within 40 m of dug ground counts as that ground. The windows are choices made
here, not tested ones.

**The year before the published ones.** Started: our own August 2015 to July 2016 and August 2016 to July 2017
for all 42 squares (`run_box_inputs.sh`), to be scored against each other without radar (`box_now.py <box> 2017p
2016p`). Sentinel-2 fills all 12 periods of the first year, radar 4 of 12, and Landsat Level-1 is in the bucket
for all 12. `dig_months.py` keeps the earliest year a pixel lit, so these join the map as 2017. The earliest dig
year this was expected to give is August 2016 to July 2017, since Sentinel-2 begins in August 2015 and a dig
needs a year before it.

**Result.** Both years ran on all 42 squares with no errors (about 38 s and 12 to 15 GB a square). Ours 2015/16
against ours 2016/17, without radar on either side: 4.5% of the box lit (31,040 pixels), middles of squares 5.4%,
the outer 320 m 4.2%. Of those pixels 23,474 never lit in any published year, and 7,566 had lit in a later
published year and now take the early one. The map holds 107,999 lit pixels (84,691 before) and 85% get a month.

There is no null for ours against ours without radar here, so what lit was checked against the pictures
(`scripts/early_check.py`, `results/early_check_ashburn-box.png`), with relative greenness averaged over the
clear passes of each of the two years (17 and 22 passes):

- ground the pictures show cleared between the two years (green before, at least 0.3 lower after; 8,231
  pixels): 85.5% lit by the early pair. The published years had 31.7% of it. Either: 89.2%.
- ground with no change in greenness: 0.94% lit.
- of the lit pixels, 53% fell 0.25 or more in greenness, 24% fell 0.1 to 0.25, 19% hardly changed, 4% got
  greener. A third were already not green in the first year; in the pictures those are sites open in 2015 that
  were built on by 2017.
- 93% of lit pixels sit in connected patches of 50 pixels or more; 1% in patches under 10.

So the early pair lights digging, not noise, and it recovers most of the ground the map was missing before 2018.
Not caught: ground open in August 2015 that stayed open.

**Dates before August 2016.** The expectation above was too cautious. A dig partway through the first year still
lights the pair, and the pictures can date it, so `dig_months.py` now also takes the 2015 passes as candidate
dates for an early pair of our own. Dates for these pixels run from November 2015 to 2017, and about 18,500 of
the 27,500 that get a month fall before August 2016. Two sites clicked in the map: one dated April 2016 (brush
on November 16 2015, graded dirt on April 21 2016, a building now), one dated January 2016 (a field on September
14 2015, dirt on April 14 2016, houses now).

About 6,200 pixels are dated November 13 2015, the first pass with three clear looks before it. Two of those
sites were looked at first: one a real clearing between August and November 2015, the other woods in leaf in
August and bare in November, built on only later, which suggested leaf fall was being read as a dig. Measured
over all 6,246 pixels, that second kind is rare. Relative greenness (already set against never-lit green ground
pass by pass, which sits at 0.99 through that winter, woods and grass alike):

- 92% of them are open the next summer (under 0.5 over the clear passes of mid May to mid October 2016). Their
  median goes 0.99 in August and September 2015, 0.19 in November and December 2015, 0.18 in January and
  February 2016, 0.13 in summer 2016; 93% are already under 0.5 in November and December 2015.
- 3% (about 190 pixels) are green again in summer 2016, so their date is wrong; 5% sit in between.

So the November 2015 date holds for about nine in ten of these pixels, in the sense the pictures can give it:
green through September 14 2015, open by November 13 and open from then on. About 60 hectares opened in those
two months. The few that are green again the next summer are not yet taken off.

**A cloud the scene mask missed.** The pass of October 14 2025 is thick cloud over the whole box, and the scene
mask calls 80% of it bare soil. It dated 417 pixels and showed as an all-white picture in the click panel.
`dig_months.py` and the panel now leave out a pass or a chip whose blue band is bright all over (median above
2,500); it is the only such pass of 429. The 2025 and 2026 figures above move slightly with it gone (58% of
dated pixels fall inside the map year for both).

**Clear pictures in winter and over roofs.** The click panel asked for under 3% of a picture flagged by the
scene mask. The passes of November 2015 to February 2016 have 6 to 10% of the box flagged as cloud shadow (low
sun), and white roofs are flagged as cloud in every pass, so built-up spots dated in that winter showed no
picture. The panel now tries three tests in turn: under 3% flagged at all; under 12% flagged as cloud; the
least cloud-flagged pass if under 40%. Of 60 pixels dated November 2015, none is left without a before or a
during picture. The thresholds are choices made here.

**The map.** `dig_months_map.py` starts its ramp at November 2015. The pictures for a click fill the window, three
upright panels of 800 m by 1200 m; a yellow bar sits under the first, then the second, then the third, and X or the
button goes back to the map. The map draws one picture layer only (gray is the same picture without its color):
under marimo several picture layers share one layer id in the browser and flash from one to another. A hover over dug ground gives its dig date. The backdrop is the
latest whole clear pass (December 3 2026) in gray. The dig colors sit on the gray backdrop only: Space swaps
gray with the dig colors for the same pass in color with nothing on it, and back. B goes back and forth between
that pass and the earliest whole clear one (August 25 2015; the pass of August 5 has a small cloud), in whichever of the two is showing; the two keys do
not touch each other, and the colors are a little more see-through than before.

## 8. Open problems

- **Xiong'an does not reproduce.** The 2.56 km square crosses a Sentinel-2 tile edge (T50SLJ covers 79% of it,
  T50SMJ all of it), and in 9 of 12 periods the published scene list names only the partial tile. Dropping those
  periods gives cosine .9755 with the published 2025; keeping them with nodata in the gap gives .9785 (.9798 in the
  covered part, .9693 in the gap). Marking only the gap pixels missing is not possible: Searchlight needs whole
  timesteps. Pixels far from the gap do no better, so coverage is not the whole cause.
  The square's center is 522 m from the edge of its 20.48 km provenance window, so it also straddles two windows.
  Two 1.28 km squares, each inside one window, do not close the gap: 1.5 km west (39.00, 115.9327) reaches .9864 and
  1.5 km east (39.00, 115.9673) .9779. So neither the tile edge nor the window seam is the whole cause, and the
  cause is still unknown. The null test stays at 0.0% on both, so the looser match does not make false digging.
- **Accuracy for 2026 is not measured.** There is no elevation truth for it yet. The lidar check in section 7 covers
  a published year. Candidates for a direct check: repeat ICESat-2 passes into 2026, and lidar reflights flown in
  2026.
- **Trailing year and own scene picks.** The 2026 embedding uses the twelve periods ending 2026-12-01, not a calendar
  year, and scenes we picked. Neither cost anything measurable against lidar at Fishers (section 7); that is one site.
- **Match varies by site.** Cosine with the published embedding ranges from .9999 to .975 across sites and the
  reason is not known. The digging score has held up wherever lidar could check it.
- **Small digs.** The 2026 changes tested are one large site and two mines judged by eye.
- **A lighter path.** Each square needs the full model and three sensors. In order of distance from
  what has been run: (1) the head of section 7 on four-period windows, now run (section 7): no better than on
  three; (2) a small network that reads the published
  embedding of an earlier year and a few periods of raw Sentinel and Landsat pixels, so the model does not run on
  the new imagery at all, now run (section 7): quiet ground stays quiet and about half of what the yearly model
  finds is found at Fishers, little elsewhere; (3) raw pixels on both sides, no embeddings, run on the squares on disk
  (section 7): it sees the Suzhou W clearing from one month and lights far too much quiet ground; not run with more
  places to learn from; (4) a small network as a screen, with the full
  model run only where it fires. The answers to train on are free wherever published years exist: the yearly
  digging model on any two published years. A network taught that way inherits the yearly model's errors (the
  irrigated fields at Fresno) unless lidar or hand-marked places correct it, and nothing but a stepped window gives
  the month. Whether raw pixels carry enough without the full model is untested.
- **Short windows fail on some ground.** Irrigated fields, the two mines and Xiong'an light well above the full
  year in every short-window design tried. Leaving cloudy periods out removes the worst windows and not the rest
  (section 7).

- **Held-out sites are the gap.** Across held-out lidar sites the model's average precision is about .61, from .2
  to .84 by site, and neither a neighborhood nor a small network closes it. Untried: more and more varied teaching
  sites (the lidar sites abroad), the run of months as an input, a model that names the kind of change, and what
  the pixel was before (land cover) carried beside the score instead of used to dim it.

- **Months inside the year.** The per-period read (section 7) has one site with a known date. Unchanged ground
  moves as much between years as changed ground does, so it needs the yearly model to say where. Open: cloud
  screening of periods, comparing a period with its neighbors in the same year instead of with the year before,
  what the per-period vectors say about seasons on farmland, and a use other than digging.

## 9. Set aside

- A wetland or water filter built on the 15 m GEM-15 terrain model: wetlands are a small false positive for the
  AlphaEarth detector (about 4% of marsh lit), a water mask had already been tried without gain, and GEM-15's bare
  ground was poor on low flat land in an earlier test against 1 m lidar. Farm fields and cleared-but-not-dug land
  are the larger false positives.
- Translating one model's embedding space into another's (it failed in earlier work). Self-made embeddings are
  compared only with the same model's published years.
