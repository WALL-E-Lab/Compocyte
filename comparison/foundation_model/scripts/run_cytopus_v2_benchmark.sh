#!/usr/bin/env bash
# Four-method Cytopus-v2 benchmark from saved predictions (no re-inference).
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=.venv_scfm/bin/python
OUT=results_cytopus_v2

printf '%s\n' '=== 1/4 Build and validate Cytopus-v2 crosswalks ==='
$PYTHON scripts/build_cytopus_mappings.py

printf '%s\n' '=== 2/4 Rescore fair-11 saved predictions (mapping only) ==='
$PYTHON scripts/rescore_cytopus_v2.py --out-dir "$OUT"

printf '%s\n' '=== 3/4 Flat and hierarchical benchmark figures ==='
$PYTHON scripts/plot_foundation_model_fig.py \
  --metrics "$OUT/metrics_per_dataset.tsv" \
  --out-dir "$OUT/figs"

printf '%s\n' '=== 4/4 Mapping-coverage figure ==='
$PYTHON scripts/plot_cytopus_mapping_coverage.py --results-dir "$OUT"

printf '%s\n' '=== CYTOPUS-V2 PIPELINE COMPLETE ==='
ls -lh "$OUT"/metrics_*.tsv "$OUT"/mapping_coverage_*.tsv "$OUT"/figs/*
