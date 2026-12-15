#!/usr/bin/env bash
# Run Azimuth Pan-human native-classifier benchmarking on the 17 extended PBMC test datasets.
#
# This script follows the protocol in
#   comparison/foundation_model/docs/pretrained_outofbox_benchmark_implementation.md
# and writes predictions + flat/hierarchical metrics to the planned layout.
#
# Usage:
#   # Sequential run (fine level, primary analysis)
#   bash run_panhuman_azimuth_benchmark.sh
#
#   # Sensitivity: broad level + erythrocyte/platelet inclusion
#   LEVEL=both INCLUDE_ERY_PL=1 bash run_panhuman_azimuth_benchmark.sh
#
#   # HPC array job (one dataset per task)
#   sbatch --array=0-16 run_panhuman_azimuth_benchmark.sh
#
set -euo pipefail

# ---------------------------------------------------------------------------
# Configurable environment variables
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${BENCH_DIR}/../.." && pwd)"

# Where the 17 test h5ads live (relative paths in the manifest resolve here).
: "${TEST17_DIR:=${BENCH_DIR}/data/test17}"

# Manifest with dataset_id and h5ad_path columns.
: "${DATASET_MANIFEST:=${BENCH_DIR}/data/test17_datasets.csv}"

# Output layout (matches the implementation plan).
: "${OUT_DIR:=${BENCH_DIR}/predictions/panhuman_azimuth}"
: "${RESULTS_DIR:=${BENCH_DIR}/results}"
: "${MODELS_DIR:=${BENCH_DIR}/models}"

# Pan-human level to evaluate: fine | broad | both
: "${LEVEL:=fine}"

# Batch size for panhumanpy inference (CPU-friendly default).
: "${EVAL_BATCH_SIZE:=8192}"

# Set to 1 to include erythrocyte/platelet cells (sensitivity analysis).
: "${INCLUDE_ERY_PL:=0}"

# Set to 1 to skip datasets whose prediction files already exist.
: "${SKIP_EXISTING:=0}"

# Number of datasets to process. If unset, inferred from the manifest.
: "${N_DATASETS:=}"

# Python interpreter. Defaults to the scfm venv python if it exists.
: "${PYTHON:=${BENCH_DIR}/.venv_scfm/bin/python}"

# GPU-only benchmark policy: which GPU(s) TensorFlow may see.
: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES

# Set to 1 to install missing dependencies into a local venv.
: "${INSTALL_DEPS:=0}"

# HPC job-array support: if SLURM_ARRAY_TASK_ID is set, process that one dataset.
: "${SLURM_ARRAY_TASK_ID:=}"

export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

# ---------------------------------------------------------------------------
# Logging helper
# ---------------------------------------------------------------------------
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

# ---------------------------------------------------------------------------
# Dependency handling
# ---------------------------------------------------------------------------
check_python_deps() {
    local missing=()
    if ! ${PYTHON} -c "import scanpy" 2>/dev/null; then
        missing+=("scanpy")
    fi
    if ! ${PYTHON} -c "import panhumanpy" 2>/dev/null; then
        missing+=("panhumanpy==1.0.0")
    fi
    if [[ ${#missing[@]} -gt 0 ]]; then
        log "Missing Python dependencies: ${missing[*]}"
        if [[ "${INSTALL_DEPS}" == "1" ]]; then
            local venv_dir="${BENCH_DIR}/.venv_scfm"
            if [[ ! -d "${venv_dir}" ]]; then
                log "Creating local scfm venv: ${venv_dir}"
                # Use a Python 3.12 interpreter (required by panhumanpy's tensorflow==2.17 pin).
                if command -v /home/ritwik24222/miniconda3/envs/compo/bin/python &>/dev/null; then
                    /home/ritwik24222/miniconda3/envs/compo/bin/python -m venv "${venv_dir}"
                else
                    python3.12 -m venv "${venv_dir}" 2>/dev/null || python3 -m venv "${venv_dir}"
                fi
            fi
            PYTHON="${venv_dir}/bin/python"
            log "Installing dependencies into scfm venv..."
            ${PYTHON} -m pip install --upgrade pip
            ${PYTHON} -m pip install anndata==0.12.11 scanpy==1.12.1 scikit-learn==1.8.0 pandas numpy networkx requests scipy
            ${PYTHON} -m pip install panhumanpy==1.0.0 celltypist scimilarity==0.4.1 "pyarrow>=14,<16"
        else
            log "ERROR: required packages are missing. Install them or set INSTALL_DEPS=1."
            log "  See scripts/setup_scfm_env.sh for the full dependency list."
            exit 1
        fi
    fi
}

# ---------------------------------------------------------------------------
# CLI overrides (env vars still win if set)
# ---------------------------------------------------------------------------
parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --dataset-manifest)
                DATASET_MANIFEST="$2"; shift 2 ;;
            --level)
                LEVEL="$2"; shift 2 ;;
            --test17-dir)
                TEST17_DIR="$2"; shift 2 ;;
            --out-dir)
                OUT_DIR="$2"; shift 2 ;;
            --results-dir)
                RESULTS_DIR="$2"; shift 2 ;;
            --models-dir)
                MODELS_DIR="$2"; shift 2 ;;
            --eval-batch-size)
                EVAL_BATCH_SIZE="$2"; shift 2 ;;
            --include-ery-pl)
                INCLUDE_ERY_PL=1; shift ;;
            --skip-existing)
                SKIP_EXISTING=1; shift ;;
            --install-deps)
                INSTALL_DEPS=1; shift ;;
            -h|--help)
                cat <<'EOF'
Usage: bash run_panhuman_azimuth_benchmark.sh [OPTIONS]

Run Azimuth Pan-human on the extended PBMC test datasets.

Options:
  --dataset-manifest PATH   CSV with dataset_id and h5ad_path columns
  --level {fine,broad,both} Granularity level to evaluate
  --test17-dir PATH         Directory containing test h5ads
  --out-dir PATH            Prediction output directory
  --results-dir PATH        Metrics output directory
  --models-dir PATH         Model/cache directory
  --eval-batch-size N       Inference batch size
  --include-ery-pl          Include erythrocyte/platelet cells
  --skip-existing           Skip datasets with existing predictions
  --install-deps            Install missing dependencies into .venv_scfm

Environment variables for the same options are also honoured.
EOF
                exit 0 ;;
            *)
                log "WARNING: unknown argument $1"; shift ;;
        esac
    done
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
main() {
    parse_args "$@"

    log "Starting Azimuth Pan-human benchmark"
    log "  benchmark dir: ${BENCH_DIR}"
    log "  test17 dir:    ${TEST17_DIR}"
    log "  manifest:      ${DATASET_MANIFEST}"
    log "  level:         ${LEVEL}"
    log "  include ERY/PL: ${INCLUDE_ERY_PL}"
    log "  eval batch:    ${EVAL_BATCH_SIZE}"

    if [[ ! -f "${DATASET_MANIFEST}" ]]; then
        log "ERROR: dataset manifest not found: ${DATASET_MANIFEST}"
        exit 1
    fi

    mkdir -p "${OUT_DIR}" "${RESULTS_DIR}" "${MODELS_DIR}"

    check_python_deps

    # Build dataset list from manifest for HPC array mode.
    if [[ -z "${N_DATASETS}" ]]; then
        N_DATASETS=$(awk -F',' 'NR>1 {print $1}' "${DATASET_MANIFEST}" | wc -l)
    fi
    log "  datasets in manifest: ${N_DATASETS}"

    local extra_args=()
    if [[ "${INCLUDE_ERY_PL}" == "1" ]]; then
        extra_args+=("--include-ery-pl")
    fi
    if [[ "${SKIP_EXISTING}" == "1" ]]; then
        extra_args+=("--skip-existing")
    fi

    # ------------------------------------------------------------------
    # HPC array mode: one dataset per array task
    # ------------------------------------------------------------------
    if [[ -n "${SLURM_ARRAY_TASK_ID}" ]]; then
        if [[ "${SLURM_ARRAY_TASK_ID}" -ge "${N_DATASETS}" ]]; then
            log "SLURM_ARRAY_TASK_ID (${SLURM_ARRAY_TASK_ID}) >= N_DATASETS (${N_DATASETS}); nothing to do."
            exit 0
        fi
        dataset_id=$(awk -F',' -v idx="$((SLURM_ARRAY_TASK_ID + 1))" 'NR>1 && NR-1==idx {print $1}' "${DATASET_MANIFEST}")
        # h5ad path resolved by column NAME (manifests may carry trailing
        # provenance columns, so $NF is not reliable).
        h5ad_col=$(awk -F',' 'NR==1{for(i=1;i<=NF;i++) if($i=="h5ad_path"){print i; exit}}' "${DATASET_MANIFEST}")
        [[ -n "${h5ad_col}" ]] || { log "ERROR: manifest has no h5ad_path column"; exit 1; }
        h5ad_path=$(awk -F',' -v idx="$((SLURM_ARRAY_TASK_ID + 1))" -v c="${h5ad_col}" 'NR>1 && NR-1==idx {print $c}' "${DATASET_MANIFEST}")
        if [[ -z "${dataset_id}" ]]; then
            log "ERROR: could not resolve dataset for array task ${SLURM_ARRAY_TASK_ID}"
            exit 1
        fi
        # Resolve relative h5ad path against TEST17_DIR.
        if [[ ! "${h5ad_path}" = /* ]]; then
            h5ad_path="${TEST17_DIR}/${h5ad_path}"
        fi
        log "Array task ${SLURM_ARRAY_TASK_ID}: ${dataset_id} -> ${h5ad_path}"
        if [[ ${#extra_args[@]} -gt 0 ]]; then
            ${PYTHON} "${SCRIPT_DIR}/run_panhuman_azimuth.py" \
                --dataset-id "${dataset_id}" \
                --h5ad "${h5ad_path}" \
                --level "${LEVEL}" \
                --test17-dir "${TEST17_DIR}" \
                --out-dir "${OUT_DIR}" \
                --results-dir "${RESULTS_DIR}" \
                --models-dir "${MODELS_DIR}" \
                --eval-batch-size "${EVAL_BATCH_SIZE}" \
                "${extra_args[@]}"
        else
            ${PYTHON} "${SCRIPT_DIR}/run_panhuman_azimuth.py" \
                --dataset-id "${dataset_id}" \
                --h5ad "${h5ad_path}" \
                --level "${LEVEL}" \
                --test17-dir "${TEST17_DIR}" \
                --out-dir "${OUT_DIR}" \
                --results-dir "${RESULTS_DIR}" \
                --models-dir "${MODELS_DIR}" \
                --eval-batch-size "${EVAL_BATCH_SIZE}"
        fi
        return 0
    fi

    # ------------------------------------------------------------------
    # Sequential mode: run the whole manifest
    # ------------------------------------------------------------------
    log "Running sequential evaluation over the manifest..."
    if [[ ${#extra_args[@]} -gt 0 ]]; then
        ${PYTHON} "${SCRIPT_DIR}/run_panhuman_azimuth.py" \
            --dataset-manifest "${DATASET_MANIFEST}" \
            --level "${LEVEL}" \
            --test17-dir "${TEST17_DIR}" \
            --out-dir "${OUT_DIR}" \
            --results-dir "${RESULTS_DIR}" \
            --models-dir "${MODELS_DIR}" \
            --eval-batch-size "${EVAL_BATCH_SIZE}" \
            "${extra_args[@]}"
    else
        ${PYTHON} "${SCRIPT_DIR}/run_panhuman_azimuth.py" \
            --dataset-manifest "${DATASET_MANIFEST}" \
            --level "${LEVEL}" \
            --test17-dir "${TEST17_DIR}" \
            --out-dir "${OUT_DIR}" \
            --results-dir "${RESULTS_DIR}" \
            --models-dir "${MODELS_DIR}" \
            --eval-batch-size "${EVAL_BATCH_SIZE}"
    fi

    log "Benchmark complete. Outputs:"
    log "  predictions: ${OUT_DIR}"
    log "  metrics:     ${RESULTS_DIR}/metrics_per_dataset.tsv"
    log "  aggregate:   ${RESULTS_DIR}/metrics_aggregate.tsv"
}

main "$@"
