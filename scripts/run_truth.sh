#!/bin/zsh
# Lidar checks, one after another: Fishers with our own scene picks (calendar periods, then periods ending a month
# early as the 2026 runs do), then the same check from provenance scenes at more sites.
cd "$(dirname "$0")/.."
embed() {  # <folder> <tag>
  uv run --env-file .env python scripts/landsat_l1.py $1 $2 | tail -4
  ONLY_FULL=1 uv run python scripts/embed.py $1 $2 mps 2>&1 | grep -E "^S2|^   S2|mps peak|Error|Traceback"
}
echo "== fishers-in, own picks, periods ending 2024-01-01"
uv run python scripts/inputs.py truth-fishers-in 40.00402 -85.99557 2023 256 2024-01-01 | grep -v "filled 1.00"
embed truth-fishers-in 2023p
uv run python scripts/lidar_truth.py score fishers-in 2023p 2>&1 | grep -E "published|score maps|lidar"
echo "== fishers-in, own picks, periods ending 2023-12-01"
uv run python scripts/inputs.py truth-fishers-in-early 40.00402 -85.99557 2023 256 2023-12-01 | grep -v "filled 1.00"
embed truth-fishers-in-early 2023p
uv run python scripts/lidar_truth.py score fishers-in 2023p truth-fishers-in-early 2>&1 | grep -E "published|score maps|lidar"
for site in "$@"; do
  echo "== $site, provenance scenes"
  uv run python scripts/lidar_truth.py find $site 2>&1 | grep -E "flights|dz|square|next|no "
  args=(${(z)"$(uv run python -c "
import json,numpy as np
m=json.loads(str(np.load('data/sites/truth-$site/truth.npz')['meta'])); print(m['lat'], m['lon'], m['years'][1])" 2>/dev/null)"})
  [[ ${#args} -eq 3 ]] || { echo "  $site: no square, skipped"; continue; }
  uv run python scripts/inputs.py truth-$site $args[1] $args[2] $args[3] 256 | grep -v "filled 1.00"
  embed truth-$site $args[3]
  uv run python scripts/lidar_truth.py score $site 2>&1 | grep -E "published|score maps|lidar"
done
echo "== all done"
