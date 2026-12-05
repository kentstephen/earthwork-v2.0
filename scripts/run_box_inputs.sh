#!/bin/zsh
# Model inputs (Sentinel-2 and Sentinel-1 windows) for every square of a box, three at a time, own scene picks.
# run_box_inputs.sh <box> <year> <end YYYY-MM-DD>     writes data/sites/<square>/<year>p.npz; squares done are skipped
cd "$(dirname "$0")/.."
export BOX_YEAR=$2 BOX_END=$3
echo "== inputs for $1 ${2}p started $(date)"
xargs -P 3 -L 1 sh -c '
  if [ -f data/sites/$0/${BOX_YEAR}p.npz ]; then echo "$0: already there"
  else uv run python scripts/inputs.py $0 $1 $2 $BOX_YEAR 128 $BOX_END 2>&1 | grep -E "^done|Error|Traceback" | sed "s/^/$0: /"; fi' < data/sites/$1/squares.txt
echo "== inputs all done $(date)"
