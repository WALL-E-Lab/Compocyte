#!/usr/bin/env bash
# CPU resource benchmark — oelen_e1_500k, folds 3-4 only (5 methods).
#
# Fills the missing per-fold JSONs in results/cpu_5fold/folds/fold{3,4}/:
#   oelen_e1_500k_Compocyte_CPU.json
#   oelen_e1_500k_CellTypist.json
#   oelen_e1_500k_scANVI.json
#   oelen_e1_500k_treeArches.json
#   oelen_e1_500k_CHETAH.json
#
# Same training/inference commands and conda envs as run_benchmark_5fold.sh,
# but restricted to SUBSET=oelen_e1_500k, FOLDS=(3 4), and the 5 methods above.
# scPoli and transferData are intentionally excluded.
#
# No aggregation or figure generation here — run aggregate_5fold.py /
# generate_figure_5fold.py manually once all folds are complete.
#
# Usage:
#     cd comparison/resource_comparison
#     nohup ./run_benchmark_oelen_e1_500k_folds34.sh > benchmark_oelen_folds34.log 2>&1 &

set -euo pipefail

# ----------------------------- Configuration ---------------------------------
CONDA_BASE="${HOME}/miniconda3"

COMP_CPU_ENV="compo"        # Compocyte v2_cpu (CPU-only)
SOTA_ENV="scrna"            # scANVI / CellTypist / treeArches / CHETAH
RSCRIPT="Rscript"

SUBSETS=("oelen_e1_500k")
FOLDS=(3 4)

MIN_FREE_GB=20

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ----------------------------- Output layout ---------------------------------
BASE_OUT="${SCRIPT_DIR}/results/cpu_5fold"
FOLDS_DIR="${BASE_OUT}/folds"
mkdir -p "${BASE_OUT}" "${FOLDS_DIR}"

# ----------------------------- Helpers ---------------------------------------
source_conda() {
    if [ -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]; then
        # shellcheck source=/dev/null
        source "${CONDA_BASE}/etc/profile.d/conda.sh"
    else
        echo "ERROR: conda.sh not found at ${CONDA_BASE}/etc/profile.d/conda.sh" >&2
        exit 1
    fi
}

run_py() {
    local env="$1"
    shift
    source_conda
    conda run -n "$env" python "$@"
}

# ----------------------------- Space check -----------------------------------
FREE_GB=$(df -BG "$SCRIPT_DIR" | awk 'NR==2 {gsub(/G/,"",$4); print $4}')
if [ "$FREE_GB" -lt "$MIN_FREE_GB" ]; then
    echo "ERROR: only ${FREE_GB} GB free; need at least ${MIN_FREE_GB} GB." >&2
    exit 1
fi
echo "Free disk space: ${FREE_GB} GB"

# ----------------------------- Environment checks ----------------------------
echo ""
echo "===== Checking Python environments ====="
source_conda
for env in "$COMP_CPU_ENV" "$SOTA_ENV"; do
    if ! conda info --envs | awk '{print $1}' | grep -qx "$env"; then
        echo "ERROR: conda environment '$env' not found." >&2
        exit 1
    fi
done

conda run -n "$COMP_CPU_ENV" python -c "import Compocyte, torch" 2>/dev/null || {
    echo "ERROR: Compocyte/torch not available in $COMP_CPU_ENV" >&2
    exit 1
}

conda run -n "$SOTA_ENV" python - <<'PY' || { echo "ERROR: SOTA Python packages missing" >&2; exit 1; }
for pkg in ['scanpy','skmisc','scvi','celltypist','scarches','scHPL','networkx','sklearn','matplotlib','pandas','numpy']:
    __import__(pkg)
PY

echo ""
echo "===== Checking R packages ====="
"$RSCRIPT" --vanilla -e '
.libPaths(c("/home/ritwik24222/R/library", .libPaths()))
for (p in c("CHETAH","scuttle","scran","optparse","mclust","Seurat","Matrix","Rtsne","data.table","jsonlite")) {
  if (!requireNamespace(p, quietly=TRUE)) stop(paste(p, "not installed"))
}
cat("R packages OK\n")
' 2>/dev/null || {
    echo "ERROR: required R packages missing." >&2
    exit 1
}

# ----------------------------- Benchmark run ---------------------------------
echo ""
echo "===== Starting oelen_e1_500k folds 3-4 CPU benchmark (5 methods) ====="
START=$(date +%Y-%m-%d\ %H:%M:%S)
echo "Start time: $START"

for subset in "${SUBSETS[@]}"; do
    for fold in "${FOLDS[@]}"; do
        FOLD_OUT="${FOLDS_DIR}/fold${fold}"
        mkdir -p "$FOLD_OUT"

        echo ""
        echo "=== Subset: $subset | Fold: $fold ==="

        echo "  Compocyte v2_cpu ..."
        run_py "$COMP_CPU_ENV" train_compocyte_cpu.py --subset "$subset" --epochs 100 --fold "$fold" --out-dir "$FOLD_OUT" || true

        echo "  scANVI (CPU) ..."
        run_py "$SOTA_ENV" train_scanvi.py --subset "$subset" --epochs 100 --fold "$fold" --out-dir "$FOLD_OUT" || true

        echo "  CellTypist (CPU) ..."
        run_py "$SOTA_ENV" train_celltypist.py --subset "$subset" --fold "$fold" --out-dir "$FOLD_OUT" || true

        echo "  treeArches (CPU) ..."
        run_py "$SOTA_ENV" train_treearches.py --subset "$subset" --epochs 100 --fold "$fold" --out-dir "$FOLD_OUT" || true

        echo "  CHETAH ..."
        run_py "$SOTA_ENV" run_chetah.py --subset "$subset" --fold "$fold" --out-dir "$FOLD_OUT" || true
    done
done

END=$(date +%Y-%m-%d\ %H:%M:%S)
echo ""
echo "===== oelen_e1_500k folds 3-4 benchmark complete ====="
echo "Start: $START"
echo "End:   $END"
echo "Fold results:  $FOLDS_DIR"
echo "Expected new files per fold dir (fold3, fold4):"
echo "  oelen_e1_500k_Compocyte_CPU.json"
echo "  oelen_e1_500k_CellTypist.json"
echo "  oelen_e1_500k_scANVI.json"
echo "  oelen_e1_500k_treeArches.json"
echo "  oelen_e1_500k_CHETAH.json"
