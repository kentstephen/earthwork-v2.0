#!/bin/zsh
# Three checks of the three-period window, one run at a time. Log lines are printed as they come.
#  1. window against the published year before it, on the squares where little or nothing changed, then Suzhou W
#  2. window against the same window of an earlier year with the sensors matched period by period, on the three
#     squares where one period lacked a sensor on one side
#  3. window read together with the square's published history (context_looks.py with LOOKS=win3)
cd "$(dirname "$0")/.."
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.7
quiet() { grep --line-buffered -v -i "warn\|Config" }
echo "== part 1: window against the published year"
for name in farm-iowa mobimbi kolwezi xiongan-e farm-fresno truth-four-corners-fl-quiet truth-fishers-in-quiet suzhou; do
  uv run python scripts/window_vs_year.py $name 2026p 3 2>&1 | quiet
done
echo "== part 1 done"
echo "== part 2: same window of an earlier year, sensors matched"
for line in "truth-fishers-in-quiet 2023 2026p" "mobimbi 2025 2026p" "suzhou 2025 2026p"; do
  uv run python scripts/window_series.py ${=line} 3 match 2>&1 | quiet
done
echo "== part 2 done"
echo "== part 3: window with the published history"
uv run python scripts/translate_looks.py singles 3 2>&1 | quiet
LOOKS=win3 uv run python scripts/context_looks.py 2>&1 | quiet
echo "== batch done"
