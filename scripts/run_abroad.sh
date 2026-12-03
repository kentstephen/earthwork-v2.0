#!/bin/zsh
# Xiong'an, Kolwezi and Mobimbi at 2.56 km squares, one after another.
cd "$(dirname "$0")/.."
scripts/run_site.sh xiongan 39.00 115.95 256
scripts/run_site.sh kolwezi -10.74 25.36 256
scripts/run_site.sh mobimbi 7.745 -12.365 256
