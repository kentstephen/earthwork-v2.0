#!/bin/zsh
# Landsat Level-1 windows for every square of a box, three at a time; waits for each square's inputs first.
# run_box_landsat.sh <box> <tag>     (reads the AWS keys from .env through uv; about 132 small paid reads a square)
# DRY=1 prints what would be read without reading anything.
cd "$(dirname "$0")/.."
export BOX_TAG=$2
echo "== landsat for $1 $2 started $(date)"
cut -d' ' -f1 data/sites/$1/squares.txt | xargs -P 3 -L 1 sh -c '
  until [ -f data/sites/$0/$BOX_TAG.npz ]; do sleep 10; done
  if [ -f data/sites/$0/${BOX_TAG}_landsat_l1.npz ]; then echo "$0: already there"
  elif [ -n "$DRY" ]; then echo "$0: would read"
  else uv run --env-file .env python scripts/landsat_l1.py $0 $BOX_TAG 2>&1 | grep -v -i "warn\|Config" | sed "s/^/$0: /"; echo "$0: landsat done"; fi'
echo "== landsat all done $(date)"
