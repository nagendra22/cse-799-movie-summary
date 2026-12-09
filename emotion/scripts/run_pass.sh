#!/bin/bash
# One full pass: baselines, then the GRU, on the first N movies (alphabetical order).
#
#   bash scripts/run_pass.sh 30 6      first 30 movies, 6 held-out movies at a time
#   bash scripts/run_pass.sh 59 4      all 59 movies, 4 at a time
#
# Results go to reports/run_<N>_movies/ and data/processed/run_<N>_movies/, so earlier
# results are never overwritten. Everything printed is also saved to log.txt there.
# The Mac is kept awake while this runs (closing the lid still puts it to sleep).
set -euo pipefail

N="${1:?number of movies, e.g. 30}"
WORKERS="${2:-4}"
cd "$(dirname "$0")/.."

WINDOWS=data/processed/windows_w30.npz
OUT="reports/run_${N}_movies"
PROCESSED="data/processed/run_${N}_movies"
mkdir -p "$OUT" "$PROCESSED"

MOVIES=()
while IFS= read -r name; do MOVIES+=("$name"); done < <(ls data/extracted | grep -v '\.partial$' | sort | head -n "$N")
if [ "${#MOVIES[@]}" -ne "$N" ]; then
    echo "asked for $N movies but only ${#MOVIES[@]} are extracted" >&2
    exit 1
fi

caffeinate -is -w $$ &

{
    echo "started $(date)  -  $N movies, $WORKERS workers"
    echo "== baselines =="
    .venv/bin/python -I scripts/run_baselines.py --windows "$WINDOWS" --out-dir "$OUT" \
        --processed-dir "$PROCESSED" --workers "$WORKERS" --movies "${MOVIES[@]}"
    echo "== GRU =="
    .venv/bin/python -I scripts/run_gru.py --windows "$WINDOWS" \
        --baseline-predictions "$PROCESSED/baselines_lomo_predictions.npz" --out-dir "$OUT" \
        --processed-dir "$PROCESSED" --workers "$WORKERS" --movies "${MOVIES[@]}"
    echo "finished $(date)"
} 2>&1 | tee "$OUT/log.txt"
