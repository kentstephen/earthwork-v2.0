#!/bin/zsh
# Our own embedding for every square of a box, one at a time on the GPU; waits for each square's Landsat first.
# Two sensor sets a square: Sentinel-2 + Sentinel-1 + Landsat, and Sentinel-2 + Landsat.
# run_box_embed.sh <box> <tag>
cd "$(dirname "$0")/.."
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.7
echo "== embed for $1 $2 started $(date)"
for name in $(cut -d' ' -f1 data/sites/$1/squares.txt); do
  until [[ -f data/sites/$name/${2}_landsat_l1.npz ]]; do sleep 10; done
  [[ -f data/sites/$name/${2}_emb.npz ]] && continue
  ONLY_FULL=2 uv run python scripts/embed.py $name $2 mps 2>&1 | grep -E "^S2|^   S2|mps peak|Error|Traceback" | sed "s/^/$name: /"
done
echo "== embed all done $(date)"
