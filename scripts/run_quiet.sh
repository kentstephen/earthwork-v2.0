#!/bin/zsh
# False alarms on quiet ground, one run at a time. For each lidar site: the 2.56 km square with the LEAST moved
# ground, scored against lidar (published scene list), then our own 2026 for the same square (periods ending
# 2026-12-01) scored against the published 2025.
# run_quiet.sh <site> [<site> ...]   (steps whose output file already exists are not redone)
cd "$(dirname "$0")/.."
# Stop on its own well short of the machine's memory. The low mark must sit under the high one (torch's default
# low mark is 1.4, which it refuses next to a high mark of 0.8).
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
export PYTORCH_MPS_LOW_WATERMARK_RATIO=0.7
embed() {  # <folder> <tag>
  [[ -f data/sites/$1/$2.npz ]] || { echo "  $1 $2: no inputs, skipped"; return; }
  [[ -f data/sites/$1/$2_landsat_l1.npz ]] || uv run --env-file .env python scripts/landsat_l1.py $1 $2 | tail -2
  ONLY_FULL=1 uv run python scripts/embed.py $1 $2 mps 2>&1 | grep -E "^S2|^   S2|mps peak|Error|Traceback"
}
for site in "$@"; do
  q=$site-quiet
  echo "== $q, lidar years, published scene list"
  [[ -f data/sites/truth-$q/truth.npz ]] || uv run python scripts/lidar_truth.py find $site quiet 2>&1 | grep -E "flights|dz|square|no |Error|Traceback"
  args=(${(z)"$(uv run python -c "
import json,numpy as np
m=json.loads(str(np.load('data/sites/truth-$q/truth.npz')['meta'])); print(m['lat'], m['lon'], m['years'][1])" 2>/dev/null)"})
  [[ ${#args} -eq 3 ]] || { echo "  $q: no square, skipped"; continue; }
  [[ -f data/sites/truth-$q/$args[3].npz ]] || uv run python scripts/inputs.py truth-$q $args[1] $args[2] $args[3] 256 | grep -v "filled 1.00"
  embed truth-$q $args[3]
  uv run python scripts/lidar_truth.py score $q 2>&1 | grep -E "published|score maps|lidar"
  echo "== $q, our own 2026"
  [[ -f data/sites/truth-$q/2026p.npz ]] || uv run python scripts/inputs.py truth-$q $args[1] $args[2] 2026 256 2026-12-01 | grep -v "filled 1.00"
  embed truth-$q 2026p
  uv run python scripts/score.py truth-$q 2026p 2>&1 | grep -E "^published"
done
echo "== all done"
