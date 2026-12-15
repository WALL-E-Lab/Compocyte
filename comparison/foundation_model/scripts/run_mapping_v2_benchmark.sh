#!/usr/bin/env bash
# Mapping-v2 benchmark: rebuild crosswalks, rescore saved predictions, re-plot.
# No model inference. Embeddings/predictions are reused.
set -euo pipefail
cd "$(dirname "$0")/.."
VENV=.venv_scfm/bin/python
OUT=results_updated_mapping_v2

echo "=== 1/3 build mapping v2 ==="
$VENV scripts/build_mapping_v2.py

echo "=== 2/3 rescore saved predictions -> $OUT ==="
$VENV scripts/rescore_v2_from_saved_predictions.py

echo "=== 3/3 figures -> $OUT/figs ==="
$VENV scripts/plot_foundation_model_fig.py --metrics $OUT/metrics_per_dataset.tsv --out-dir $OUT/figs

echo "=== DONE ==="
ls -lh $OUT/metrics_per_dataset.tsv $OUT/metrics_aggregate.tsv $OUT/figs/
