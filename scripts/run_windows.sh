#!/bin/zsh
# Three-period windows stepped through our own 2026 on squares where little or nothing changed, one at a time.
# Each line: square, before tag, after tag. Log lines are printed as they come.
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.7
for line in "farm-iowa 2025 2026p" "mobimbi 2025 2026p" "kolwezi 2025 2026p" "xiongan-e 2025 2026p" "farm-fresno 2025 2026p" \
            "truth-four-corners-fl-quiet 2024 2026p" "truth-fishers-in-quiet 2023 2026p"; do
  uv run python scripts/window_series.py ${=line} 3 2>&1 | grep --line-buffered -v -i "warn\|Config"
done
echo "== batch done"
