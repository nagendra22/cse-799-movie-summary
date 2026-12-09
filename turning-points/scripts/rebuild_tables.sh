#!/bin/bash
# Rebuild every table and figure under results/ from the saved model answers. No model is run.
#
#   bash scripts/rebuild_tables.sh
#
# Needs the TRIPOD and GraphTP data (scripts/download_data.sh) for the gold labels and scene counts.
# Not rebuilt here: results/memorisation/pageviews.csv, which tp.popularity fetches from Wikipedia.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY="${PYTHON:-python3}"
MODELS=("gemma4:31b" "qwen3.8:27b" "gpt-oss:120b")

echo "== position baselines"
"$PY" -m tp.baselines
for model in "${MODELS[@]}"; do
    echo "== zero-shot scores: $model"
    "$PY" -m tp.zero_shot --model "$model" --score-only
    echo "== title-only scores: $model"
    "$PY" -m tp.closed_book --model "$model" --score-only
done
echo "== results table and gold-position figure"
"$PY" -m tp.report
echo "== breakdowns"
"$PY" -m tp.analysis
echo "== memorisation checks"
"$PY" -m tp.memorisation
