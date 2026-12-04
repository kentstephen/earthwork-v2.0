#!/bin/zsh
# A window of the latest four periods that are not cloudy, against the published year before it, on the same squares
# as run_w4.sh. Cloud explained the worst windows on the noisy squares; this leaves the cloudy periods out.
cd "$(dirname "$0")/.."
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.7
W=${1:-4}
for name in farm-iowa mobimbi kolwezi xiongan-e farm-fresno truth-four-corners-fl-quiet truth-fishers-in-quiet suzhou; do
  uv run python scripts/window_vs_year.py $name 2026p $W clear 2>&1 | grep --line-buffered -v -i "warn\|Config"
done
echo "== batch done"
