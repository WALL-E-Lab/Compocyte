#!/usr/bin/env bash
# Resume-only 5-fold GPU resource benchmark.
#
# Loops the same 3 subsets x 5 folds x 5 methods as run_benchmark_5fold_gpu.sh
# but SKIPS any job whose per-fold JSON already exists:
#   results/gpu_5fold/folds/fold{k}/{subset}_{method}_fold{k}.json
# so the 38 completed jobs are never re-run.  Missing work at creation time:
# 37 jobs (zhang_250k fold2 treeArches/scPoli, fold3-4 all methods,
# oelen_e1_500k all folds/methods).
#
# Special handling:
#   FORCE_REGEN_CELLTYPIST=1  re-runs the 15 CellTypist jobs (existing 8
#     liu/zhang + 7 missing) with the instrumented train_celltypist_gpu.py
#     (solver_fit_s/prep_s/solver_hit_max_iter/n_classes/train_nnz evidence,
#     no misleading "epochs" field).  Seconds each; safe to always enable
#     after the CellTypist fix.
#   treeArches jobs pass --tree-timeout 5400 so a repeat of the 116h
#     zhang-fold2 dynamic-kNN hang falls back to static kNN instead of
#     blocking the sweep; the JSON records tree_mode/scvi_train_s/tree_train_s.
#
# Usage:
#     cd comparison/resource_comparison
#     FORCE_REGEN_CELLTYPIST=1 nohup ./run_benchmark_5fold_gpu_resume.sh > benchmark_5fold_gpu_resume.log 2>&1 &

set -euo pipefail

# ----------------------------- Configuration ---------------------------------
CONDA_BASE="${HOME}/miniconda3"

COMP_GPU_ENV="compo-gpu"
SOTA_ENV="scrna"
CELLTYPIST_ENV="ct-gpu"

SUBSETS=("liu_100k" "zhang_250k" "oelen_e1_500k")
FOLDS=(0 1 2 3 4)
N_FOLDS=5

# Set to 1 to delete + re-run existing CellTypist fold JSONs with the fixed
# instrumented script.  Default 1: they are seconds each and the old files
# carry the misleading "epochs":100 label.
FORCE_REGEN_CELLTYPIST="${FORCE_REGEN_CELLTYPIST:-1}"

# Per-job wall-clock caps (seconds, 0 = none).  treeArches has its own
# in-Python --tree-timeout fallback; this is an outer guard so a hang can
# never block the sweep for days again.
SCPOLI_TIMEOUT="${SCPOLI_TIMEOUT:-43200}"   # 12h (oelen query is ~7h)
TREE_TIMEOUT="${TREE_TIMEOUT:-21600}"       # 6h outer (inner fallback at 90min)
SCANVI_TIMEOUT="${SCANVI_TIMEOUT:-43200}"   # 12h
COMP_TIMEOUT="${COMP_TIMEOUT:-7200}"        # 2h
CELL_TIMEOUT="${CELL_TIMEOUT:-3600}"        # 1h (normally seconds)

MIN_FREE_GB=20

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

BASE_OUT="${SCRIPT_DIR}/results/gpu_5fold"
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

# run_timeout <seconds> <env> <script...> — 0 disables the timeout.
run_timeout() {
    local secs="$1"; shift
    local env="$1"; shift
    if [ "$secs" -gt 0 ] && command -v timeout >/dev/null 2>&1; then
        source_conda
        timeout "$secs" conda run -n "$env" python "$@"
        local rc=$?
        if [ $rc -eq 124 ]; then
            echo "TIMEOUT after ${secs}s: $*" >&2
        fi
        return $rc
    else
        run_py "$env" "$@"
    fi
}

method_file() {
    # Map display method name to write_json filename stem.
    case "$1" in
        "Compocyte (GPU)") echo "Compocyte_GPU" ;;
        "CellTypist") echo "CellTypist" ;;
        "scANVI") echo "scANVI" ;;
        "treeArches") echo "treeArches" ;;
        "scPoli") echo "scPoli" ;;
    esac
}

json_exists() {
    local subset="$1" method="$2" fold="$3"
    [ -f "${FOLDS_DIR}/fold${fold}/${subset}_$(method_file "$method")_fold${fold}.json" ]
}

# ----------------------------- Space check -----------------------------------
FREE_GB=$(df -BG "$SCRIPT_DIR" | awk 'NR==2 {gsub(/G/,"",$4); print $4}')
if [ "$FREE_GB" -lt "$MIN_FREE_GB" ]; then
    echo "ERROR: only ${FREE_GB} GB free; need at least ${MIN_FREE_GB} GB." >&2
    exit 1
fi
echo "Free disk space: ${FREE_GB} GB"
echo "FORCE_REGEN_CELLTYPIST=${FORCE_REGEN_CELLTYPIST}"

# ----------------------------- Environment checks ----------------------------
echo ""
echo "===== Checking Python environments ====="
source_conda
for env in "$COMP_GPU_ENV" "$SOTA_ENV" "$CELLTYPIST_ENV"; do
    if ! conda info --envs | awk '{print $1}' | grep -qx "$env"; then
        echo "ERROR: conda environment '$env' not found." >&2
        exit 1
    fi
done

conda run -n "$COMP_GPU_ENV" python -c "import Compocyte, torch; assert torch.cuda.is_available()" 2>/dev/null || {
    echo "ERROR: Compocyte/torch(CUDA) not available in $COMP_GPU_ENV" >&2
    exit 1
}

SOTA_CHECK=$(conda run -n "$SOTA_ENV" python -c "
for pkg in ['scanpy','skmisc','scvi','celltypist','scarches','scHPL','networkx','sklearn','matplotlib','pandas','numpy','torch']:
    __import__(pkg)
import torch
assert torch.cuda.is_available(), 'CUDA not available in scrna env'
print('OK')
" 2>&1) || true
if ! echo "$SOTA_CHECK" | grep -q "OK"; then
    echo "ERROR: SOTA Python packages missing or CUDA not available" >&2
    echo "$SOTA_CHECK" >&2
    exit 1
fi

echo ""
echo "===== Checking CellTypist GPU dependencies ====="
CT_CHECK=$(conda run -n "$CELLTYPIST_ENV" python -c "
import importlib.util
missing = [p for p in ('cuml', 'rapids_singlecell') if importlib.util.find_spec(p) is None]
if missing:
    raise ImportError(f'Missing CellTypist GPU packages: {missing}')
print('OK')
" 2>&1) || true
if echo "$CT_CHECK" | grep -q "OK"; then
    RUN_CELLTYPIST_GPU=1
else
    RUN_CELLTYPIST_GPU=0
    echo "WARNING: CellTypist GPU dependencies missing in $CELLTYPIST_ENV." >&2
fi

# ----------------------------- Resume run ------------------------------------
echo ""
echo "===== Resuming 5-fold GPU benchmark (skip-if-exists) ====="
START=$(date +%Y-%m-%d\ %H:%M:%S)
echo "Start time: $START"
DONE=0
SKIPPED=0
FAILED=0

for subset in "${SUBSETS[@]}"; do
    for fold in "${FOLDS[@]}"; do
        FOLD_OUT="${FOLDS_DIR}/fold${fold}"
        mkdir -p "$FOLD_OUT"

        echo ""
        echo "=== Subset: $subset | Fold: $fold ==="

        if json_exists "$subset" "Compocyte (GPU)" "$fold"; then
            echo "  Compocyte v2_gpu ... SKIP (exists)"
            SKIPPED=$((SKIPPED+1))
        else
            echo "  Compocyte v2_gpu ..."
            if run_timeout "$COMP_TIMEOUT" "$COMP_GPU_ENV" train_compocyte_gpu.py \
                --subset "$subset" --epochs 100 --fold "$fold" --out-dir "$FOLD_OUT"; then
                DONE=$((DONE+1))
            else
                echo "  Compocyte v2_gpu ... FAILED (continuing)" >&2
                FAILED=$((FAILED+1))
            fi
        fi

        if json_exists "$subset" "scANVI" "$fold"; then
            echo "  scANVI (GPU) ... SKIP (exists)"
            SKIPPED=$((SKIPPED+1))
        else
            echo "  scANVI (GPU) ..."
            if run_timeout "$SCANVI_TIMEOUT" "$SOTA_ENV" train_scanvi_gpu.py \
                --subset "$subset" --epochs 100 --fold "$fold" --out-dir "$FOLD_OUT"; then
                DONE=$((DONE+1))
            else
                echo "  scANVI (GPU) ... FAILED (continuing)" >&2
                FAILED=$((FAILED+1))
            fi
        fi

        if [ "$RUN_CELLTYPIST_GPU" -eq 1 ]; then
            if [ "$FORCE_REGEN_CELLTYPIST" = "1" ] || ! json_exists "$subset" "CellTypist" "$fold"; then
                if [ "$FORCE_REGEN_CELLTYPIST" = "1" ] && json_exists "$subset" "CellTypist" "$fold"; then
                    echo "  CellTypist (GPU) ... RE-RUN (forced regen)"
                else
                    echo "  CellTypist (GPU) ..."
                fi
                if run_timeout "$CELL_TIMEOUT" "$CELLTYPIST_ENV" train_celltypist_gpu.py \
                    --subset "$subset" --fold "$fold" --n-top-genes 5000 --out-dir "$FOLD_OUT"; then
                    DONE=$((DONE+1))
                else
                    echo "  CellTypist (GPU) ... FAILED (continuing)" >&2
                    FAILED=$((FAILED+1))
                fi
            else
                echo "  CellTypist (GPU) ... SKIP (exists)"
                SKIPPED=$((SKIPPED+1))
            fi
        fi

        if json_exists "$subset" "treeArches" "$fold"; then
            echo "  treeArches (GPU) ... SKIP (exists)"
            SKIPPED=$((SKIPPED+1))
        else
            echo "  treeArches (GPU) ..."
            if run_timeout "$TREE_TIMEOUT" "$SOTA_ENV" train_treearches_gpu.py \
                --subset "$subset" --epochs 100 --fold "$fold" --tree-timeout 5400 --out-dir "$FOLD_OUT"; then
                DONE=$((DONE+1))
            else
                echo "  treeArches (GPU) ... FAILED (continuing)" >&2
                FAILED=$((FAILED+1))
            fi
        fi

        if json_exists "$subset" "scPoli" "$fold"; then
            echo "  scPoli (GPU) ... SKIP (exists)"
            SKIPPED=$((SKIPPED+1))
        else
            echo "  scPoli (GPU) ..."
            if run_timeout "$SCPOLI_TIMEOUT" "$SOTA_ENV" train_scpoli_gpu.py \
                --subset "$subset" --epochs 100 --fold "$fold" --out-dir "$FOLD_OUT"; then
                DONE=$((DONE+1))
            else
                echo "  scPoli (GPU) ... FAILED (continuing)" >&2
                FAILED=$((FAILED+1))
            fi
        fi
    done
done

echo ""
echo "===== Jobs: ran=${DONE} skipped=${SKIPPED} failed=${FAILED} ====="

# ----------------------------- Aggregation & figures -------------------------
echo ""
echo "===== Aggregating 5-fold GPU results ====="
run_py "$SOTA_ENV" aggregate_5fold.py \
    --folds-dir "$FOLDS_DIR" \
    --out-dir "$BASE_OUT" \
    --n-folds "$N_FOLDS" || true

echo ""
echo "===== Generating 5-fold GPU figures ====="
run_py "$SOTA_ENV" generate_figure_5fold.py \
    --results-dir "$BASE_OUT" \
    --out-dir "${SCRIPT_DIR}/figs" || true

for fig in "${SCRIPT_DIR}/figs/compute_resource_benchmark_"*"_5fold."*; do
    [ -e "$fig" ] || continue
    case "$fig" in
        *_5fold_gpu.*) continue ;;
    esac
    gpu_fig="${fig/_5fold/_5fold_gpu}"
    mv "$fig" "$gpu_fig"
done

END=$(date +%Y-%m-%d\ %H:%M:%S)
echo ""
echo "===== 5-fold GPU resume complete ====="
echo "Start: $START"
echo "End:   $END"
echo "Fold results:  $FOLDS_DIR"
echo "Aggregated:    $BASE_OUT"
echo "Figures:       ${SCRIPT_DIR}/figs"
