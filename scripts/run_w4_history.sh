#!/bin/zsh
# The four-period window read with the square's published history: embed every four-period window of every
# square-year (cached as <tag>_win4.npz), then the same four methods as context_looks.py ran on three periods.
# Waits for run_w4.sh so only one run uses the GPU.
cd "$(dirname "$0")/.."
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.7
while pgrep -f "zsh scripts/run_w4.sh" > /dev/null; do sleep 15; done
quiet() { grep --line-buffered -v -i "warn\|Config" }
echo "== win4 start $(date)"
uv run python scripts/translate_looks.py singles 4 2>&1 | quiet
echo "== win4 done"
LOOKS=win4 uv run python scripts/context_looks.py 2>&1 | quiet
echo "== batch done $(date)"
