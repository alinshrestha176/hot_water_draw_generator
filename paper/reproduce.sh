#!/usr/bin/env bash
# Reproduce every number and figure in Paper A (about 3 minutes on a laptop).
# Usage: bash paper/reproduce.sh [path/to/edwards/data] [results folder]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DATA="${1:-$HERE/../data/edwards}"
OUT="${2:-$HERE/../results}"
python "$HERE/validate.py"           --data "$DATA" --out "$OUT"   # Table 2, Figs 2-3, tests
python "$HERE/strata_sensitivity.py" --data "$DATA" --out "$OUT"   # Table 3
python "$HERE/tune_templates.py"     --data "$DATA" --out "$OUT"   # template settings
python "$HERE/tank_fleet.py"         --data "$DATA" --out "$OUT"   # Table 4, Fig 5
python "$HERE/figures.py"            --data "$DATA" --out "$OUT"   # all figures -> results/figures
echo "Done. Results in $OUT"
