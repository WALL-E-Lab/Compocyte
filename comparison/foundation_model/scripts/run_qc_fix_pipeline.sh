#!/usr/bin/env bash
# QC-fix pipeline: alias-remap → coverage report → CellTypist unfiltered rerun → v2 rescore → figs
set -euo pipefail
cd "$(dirname "$0")/.."
VENV=.venv_scfm/bin/python
OUT=results_qc_fix

echo "=== Step 1/5: Build HGNC alias-remap layer ==="
$VENV scripts/alias_remap_hgnc.py

echo "=== Step 2/5: Coverage re-report (post-alias) ==="
$VENV scripts/coverage_report_qcfix.py

echo "=== Step 3/5: CellTypist unfiltered rerun (Rabadam + Binvignat) ==="
$VENV scripts/run_celltypist_qcfix.py --datasets Rabadam Binvignat

echo "=== Step 4/5: v2 rescore (flat + hierarchical only) ==="
$VENV scripts/rescore_qcfix_v2.py

echo "=== Step 5/5: Figures (flat + hierarchical only) ==="
mkdir -p $OUT/figs
$VENV scripts/plot_foundation_model_fig.py \
  --metrics $OUT/metrics_per_dataset_qcfix.tsv \
  --out-dir $OUT/figs

echo "=== QC-FIX PIPELINE DONE ==="
ls -lh $OUT/
