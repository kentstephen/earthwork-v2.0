#!/bin/zsh
# One site, start to finish: published-recipe 2025 and our own 2026 (periods ending END), all three sensors, scores.
# run_site.sh <name> <lat> <lon> [size_px] [END]
set -e
name=$1; lat=$2; lon=$3; size=${4:-128}; end=${5:-2026-12-01}
cd "$(dirname "$0")/.."
for spec in "2025:" "2026:$end"; do
  year=${spec%%:*}; e=${spec#*:}; tag=$year; [[ -n $e ]] && tag=${year}p
  [[ -f data/sites/$name/$tag.npz ]] || uv run python scripts/inputs.py $name $lat $lon $year $size $e | grep -v "filled 1.00"
  [[ -f data/sites/$name/${tag}_landsat_l1.npz ]] || uv run --env-file .env python scripts/landsat_l1.py $name $tag | tail -3
  ONLY_FULL=1 uv run python scripts/embed.py $name $tag mps 2>&1 | grep -E "^S2|^   S2|mps peak"
done
uv run python scripts/score.py $name 2025 2026p 2>&1 | grep -E "published|ours"
