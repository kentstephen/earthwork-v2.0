#!/bin/zsh
# Look against look: fetch the before-year inputs for each lidar square (the after-year is already on disk), then
# score same-period embeddings of the two years against lidar. One run at a time.
# run_looks.sh <site> [<site> ...]   (site as in data/sites/truth-<site>; existing input files are not redone)
cd "$(dirname "$0")/.."
# Stop on its own well short of the machine's memory; the low mark must sit under the high one.
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8
export PYTORCH_MPS_LOW_WATERMARK_RATIO=0.7
ready=()
for site in "$@"; do
  f=truth-$site
  args=(${(z)"$(uv run python -c "
import json,numpy as np
m=json.loads(str(np.load('data/sites/$f/truth.npz')['meta'])); print(m['lat'], m['lon'], m['years'][0])" 2>/dev/null)"})
  [[ ${#args} -eq 3 ]] || { echo "== $site: no truth.npz, skipped"; continue; }
  echo "== $site: inputs for the before-year $args[3]"
  [[ -f data/sites/$f/$args[3].npz ]] || uv run python scripts/inputs.py $f $args[1] $args[2] $args[3] 256 2>&1 | grep -E "filled 0|done in|Error|Traceback"
  [[ -f data/sites/$f/$args[3]_landsat_l1.npz ]] || uv run --env-file .env python scripts/landsat_l1.py $f $args[3] 2>&1 | tail -2
  [[ -f data/sites/$f/$args[3].npz && -f data/sites/$f/$args[3]_landsat_l1.npz ]] && ready+=($site) || echo "   $site: before-year inputs missing, left out"
done
[[ ${#ready} -gt 0 ]] && uv run python scripts/look_vs_look.py $ready 2>&1 | grep -v -i warn
echo "== batch done"
