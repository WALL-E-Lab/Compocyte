#!/usr/bin/env bash
# Full fair-14 Azimuth PBMC (pbmcref) benchmark — classic reference-mapping baseline.
#
# Evaluates Seurat RunAzimuth(reference="pbmcref") (author defaults, same
# route as the Compocyte paper's benchmarks/R_based_methods/run_azimuth.R) on
# the 14-dataset fair set (17 PBMC_extended minus Yoshida / Tabula_Sapiens /
# Dominguez_Conde, excluded for SCimilarity training overlap). Scoring level
# is predicted.celltype.l2 (plan §3.3: apples-to-apples with Compocyte
# Fig. 4e — same reference, same L2 granularity), mapped to CL IDs via the
# frozen crosswalk mappings/azimuth_pbmc_L2_to_cl.csv (100%-coverage-gated
# against the installed reference vocabulary).
#
# CPU method (Seurat kNN/SCT transfer) — no GPU required.
#
# Outputs (per implementation plan §1 + §5):
#   predictions/azimuth_pbmcref/<dataset>_l2.parquet
#   predictions_raw/azimuth_pbmcref/<dataset>_predictions.tsv     (raw R output)
#   predictions_raw/azimuth_pbmcref/<dataset>_provenance.json     (versions/runtime)
#   results/metrics_per_dataset.tsv            (appends method=azimuth_pbmcref rows)
#   results/metrics_aggregate.tsv              (mean +/- 95% CI)
#   results/per_class_metrics/azimuth_pbmcref/<dataset>_l2_{flat,hierarchical}.tsv
#   results/confusion/azimuth_pbmcref/<dataset>_l2.tsv
#
# Usage:
#   # Full run (all 14 datasets, sequential)
#   bash scripts/run_azimuth_pbmcref_fair14.sh
#
#   # Resume after interruption (skips datasets whose parquet exists)
#   SKIP_EXISTING=1 bash scripts/run_azimuth_pbmcref_fair14.sh
#
#   # More Seurat workers (machine has 64 cores / 314 GB RAM)
#   THREADS=32 bash scripts/run_azimuth_pbmcref_fair14.sh
#
#   # HPC array job, one dataset per task
#   sbatch --array=0-13 scripts/run_azimuth_pbmcref_fair14.sh
#
# Requirements: .venv_scfm python (see setup_scfm_env.sh); R >= 4.4 with the
#   Azimuth/SeuratData stack (see setup_azimuth_r_env.sh); test h5ads in
#   data/test17/ (see download_test_datasets.py). pbmcref reference downloads
#   once (~75 MB) into R_LIBS_USER and is version-pinned in
#   models/azimuth/pbmcref_reference_provenance.json.
#
# IMPORTANT: run only ONE instance at a time on a machine (the script
#   enforces this with a lockdir; concurrent runs OOM-kill each other —
#   each 0.6M+ dataset needs 100+ GB during SCTransform).
#
set -euo pipefail

# ---------------------------------------------------------------------------
# Configurable environment
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${BENCH_DIR}/../.." && pwd)"

: "${TEST17_DIR:=${BENCH_DIR}/data/test17}"
: "${DATASET_MANIFEST:=${BENCH_DIR}/data/test14_datasets.csv}"
: "${OUT_DIR:=${BENCH_DIR}/predictions/azimuth_pbmcref}"
: "${RAW_DIR:=${BENCH_DIR}/predictions_raw/azimuth_pbmcref}"
: "${SCRATCH_DIR:=${BENCH_DIR}/data/mtx_scratch}"
: "${RESULTS_DIR:=${BENCH_DIR}/results}"
: "${MODELS_DIR:=${BENCH_DIR}/models}"
: "${CROSSWALK:=${BENCH_DIR}/mappings/azimuth_pbmc_L2_to_cl.csv}"
: "${REFERENCE:=pbmcref}"
: "${THREADS:=16}"              # future workers for Seurat transfer steps
: "${FUTURE_BACKEND:=multicore}" # fork+CoW; multisession PSOCK OOMs on large datasets
: "${CHUNK_SIZE:=100000}"        # cells per chunk when chunking is active
: "${CHUNK_CELLS:=300000}"       # auto-chunk if n_cells >= this
: "${CHUNK_NNZ:=3e8}"            # ... or if counts nnz >= this (SIGKILL-proof)
: "${CHUNKED:=0}"                # 1 = force chunked mapping for all datasets
: "${INCLUDE_ERY_PL:=0}"        # 1 = sensitivity: include erythrocyte/platelet GT
: "${MIN_CONFIDENCE:=}"         # optional confidence sensitivity (no author default)
: "${SKIP_EXISTING:=0}"
: "${KEEP_MTX:=0}"
: "${PYTHON:=${BENCH_DIR}/.venv_scfm/bin/python}"
: "${RSCRIPT:=Rscript}"
: "${R_LIBS_USER:=${HOME}/Rlib}"

export R_LIBS_USER
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

REF_LABELS="${MODELS_DIR}/azimuth/pbmcref_reference_labels.tsv"
REF_PROV="${MODELS_DIR}/azimuth/pbmcref_reference_provenance.json"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
fail() { echo "[FAIL] $*" >&2; exit 1; }

# ---------------------------------------------------------------------------
# CLI overrides (env vars still win if set)
# ---------------------------------------------------------------------------
parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --dataset-manifest) DATASET_MANIFEST="$2"; shift 2 ;;
            --test17-dir) TEST17_DIR="$2"; shift 2 ;;
            --out-dir) OUT_DIR="$2"; shift 2 ;;
            --raw-dir) RAW_DIR="$2"; shift 2 ;;
            --scratch-dir) SCRATCH_DIR="$2"; shift 2 ;;
            --results-dir) RESULTS_DIR="$2"; shift 2 ;;
            --models-dir) MODELS_DIR="$2"; shift 2 ;;
            --crosswalk) CROSSWALK="$2"; shift 2 ;;
            --reference) REFERENCE="$2"; shift 2 ;;
            --threads) THREADS="$2"; shift 2 ;;
            --future-backend) FUTURE_BACKEND="$2"; shift 2 ;;
            --chunk-size) CHUNK_SIZE="$2"; shift 2 ;;
            --chunk-cells) CHUNK_CELLS="$2"; shift 2 ;;
            --chunked) CHUNKED=1; shift ;;
            --include-ery-pl) INCLUDE_ERY_PL=1; shift ;;
            --min-confidence) MIN_CONFIDENCE="$2"; shift 2 ;;
            --skip-existing) SKIP_EXISTING=1; shift ;;
            --keep-mtx) KEEP_MTX=1; shift ;;
            -h|--help)
                sed -n '2,40p' "${BASH_SOURCE[0]}"; exit 0 ;;
            *) log "WARNING: unknown argument $1"; shift ;;
        esac
    done
}

# ---------------------------------------------------------------------------
# Preflight checks
# ---------------------------------------------------------------------------
preflight() {
    [[ -f "${DATASET_MANIFEST}" ]] || fail "manifest not found: ${DATASET_MANIFEST}"
    [[ -x "${PYTHON}" ]] || fail "scfm python missing: ${PYTHON} (run bash scripts/setup_scfm_env.sh)"
    command -v "${RSCRIPT}" &>/dev/null || fail "Rscript not found: ${RSCRIPT}"
    ${PYTHON} -c "import anndata, scipy, pandas, sklearn, networkx" \
        || fail "scfm python deps missing"
    "${RSCRIPT}" -e 'stopifnot(requireNamespace("Azimuth", quietly=TRUE), requireNamespace("SeuratData", quietly=TRUE))' \
        || fail "R stack missing (Azimuth/SeuratData). Run: bash scripts/setup_azimuth_r_env.sh"
    [[ -f "${CROSSWALK}" ]] || fail "crosswalk missing: ${CROSSWALK} (run build_azimuth_pbmc_crosswalk.py)"

    # pbmcref reference: download (once) + dump vocabulary + coverage gate.
    mkdir -p "${MODELS_DIR}/azimuth"
    if [[ ! -f "${REF_LABELS}" ]]; then
        log "dumping pbmcref reference labels (downloads reference once) ..."
        "${RSCRIPT}" "${SCRIPT_DIR}/run_azimuth_pbmcref.R" \
            --dump-reference-labels "${REF_LABELS}" \
            --provenance "${REF_PROV}" \
            --reference "${REFERENCE}" || fail "reference dump failed"
    fi
    ${PYTHON} "${SCRIPT_DIR}/build_azimuth_pbmc_crosswalk.py" \
        --check-labels "${REF_LABELS}" || fail "crosswalk coverage gate failed"

    # All 14 h5ads present.
    local missing=0
    while IFS=, read -r ds _; do
        [[ "${ds}" == "dataset_id" ]] && continue
        if [[ ! -f "${TEST17_DIR}/${ds}.h5ad" ]]; then
            log "[missing] ${TEST17_DIR}/${ds}.h5ad"; missing=1
        fi
    done < "${DATASET_MANIFEST}"
    [[ "${missing}" -eq 0 ]] || fail "Missing h5ads. Run: ${PYTHON} scripts/download_test_datasets.py --subset fair14"
    mkdir -p "${OUT_DIR}" "${RAW_DIR}" "${SCRATCH_DIR}" "${RESULTS_DIR}" "${MODELS_DIR}"

    # h5ad paths are resolved by column NAME (manifests carry trailing
    # provenance columns, so $NF is not the path). Fail fast if missing.
    H5AD_COL=$(awk -F',' 'NR==1{for(i=1;i<=NF;i++) if($i=="h5ad_path"){print i; exit}}' "${DATASET_MANIFEST}")
    [[ -n "${H5AD_COL}" ]] || fail "manifest has no h5ad_path column: ${DATASET_MANIFEST}"
    export H5AD_COL
}

# ---------------------------------------------------------------------------
# Run one dataset (export -> RunAzimuth -> crosswalk -> metrics)
# ---------------------------------------------------------------------------
run_one() {
    local dataset_id="$1" h5ad_path="$2"
    local args=(
        --dataset-id "${dataset_id}" --h5ad "${h5ad_path}"
        --test17-dir "${TEST17_DIR}"
        --out-dir "${OUT_DIR}" --raw-dir "${RAW_DIR}"
        --scratch-dir "${SCRATCH_DIR}" --results-dir "${RESULTS_DIR}"
        --models-dir "${MODELS_DIR}" --crosswalk "${CROSSWALK}"
        --reference "${REFERENCE}" --rscript "${RSCRIPT}"
        --threads "${THREADS}" --future-backend "${FUTURE_BACKEND}"
        --chunk-size "${CHUNK_SIZE}" --chunk-cells "${CHUNK_CELLS}"
    )
    [[ "${CHUNKED}" == "1" ]] && args+=(--chunked)
    [[ "${INCLUDE_ERY_PL}" == "1" ]] && args+=(--include-ery-pl)
    [[ -n "${MIN_CONFIDENCE}" ]] && args+=(--min-confidence "${MIN_CONFIDENCE}")
    [[ "${SKIP_EXISTING}" == "1" ]] && args+=(--skip-existing)
    [[ "${KEEP_MTX}" == "1" ]] && args+=(--keep-mtx)
    "${PYTHON}" "${SCRIPT_DIR}/run_azimuth_pbmcref.py" "${args[@]}"
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
main() {
    parse_args "$@"
    log "=== Azimuth PBMC (pbmcref) FAIR-14 benchmark (CPU, L2 scoring) ==="
    log "  manifest:  ${DATASET_MANIFEST}"
    log "  reference: ${REFERENCE}"
    log "  out:       ${OUT_DIR}"
    log "  raw:       ${RAW_DIR}"
    log "  results:   ${RESULTS_DIR}"
    log "  threads:   ${THREADS}  backend: ${FUTURE_BACKEND}  ery_pl: ${INCLUDE_ERY_PL}  skip_existing: ${SKIP_EXISTING}"
    log "  chunking:  size=${CHUNK_SIZE} cells>=${CHUNK_CELLS} nnz>=${CHUNK_NNZ} forced=${CHUNKED}"
    # Single-instance guard: two concurrent fair-14 runs on the same machine
    # OOM-killed each other (each giant needs 100+ GB; 2026-11-30 incident).
    # Skipped for HPC array tasks (scheduler-owned placement across nodes).
    LOCKDIR="${BENCH_DIR}/.azimuth_pbmcref.lock"
    if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
        if ! mkdir "${LOCKDIR}" 2>/dev/null; then
            fail "another azimuth_pbmcref fair-14 run holds ${LOCKDIR} (remove it only if no run is active)"
        fi
        trap 'rmdir "${LOCKDIR}" 2>/dev/null || true' EXIT
    fi
    preflight

    mapfile -t DATASETS < <(awk -F',' 'NR>1 {print $1}' "${DATASET_MANIFEST}")
    log "  datasets: ${#DATASETS[@]}"

    # -- HPC array mode: one dataset per task -------------------------------
    if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
        [[ "${SLURM_ARRAY_TASK_ID}" -lt "${#DATASETS[@]}" ]] \
            || { log "SLURM_ARRAY_TASK_ID out of range; nothing to do."; exit 0; }
        ds="${DATASETS[${SLURM_ARRAY_TASK_ID}]}"
        h5ad_row=$(awk -F',' -v d="${ds}" -v c="${H5AD_COL}" '$1==d {print $c}' "${DATASET_MANIFEST}")
        [[ "${h5ad_row}" = /* ]] || h5ad_row="${TEST17_DIR}/${h5ad_row}"
        log "Array task ${SLURM_ARRAY_TASK_ID}: ${ds}"
        run_one "${ds}" "${h5ad_row}"
        log "Done (array task)."
        exit 0
    fi

    # -- Sequential mode ------------------------------------------------------
    local t_start
    t_start=$(date +%s)
    for ds in "${DATASETS[@]}"; do
        h5ad_row=$(awk -F',' -v d="${ds}" -v c="${H5AD_COL}" '$1==d {print $c}' "${DATASET_MANIFEST}")
        [[ "${h5ad_row}" = /* ]] || h5ad_row="${TEST17_DIR}/${h5ad_row}"
        if [[ ! -f "${h5ad_row}" ]]; then
            log "[SKIP] missing h5ad for ${ds}: ${h5ad_row}"; continue
        fi
        run_one "${ds}" "${h5ad_row}" || log "[ERROR] ${ds} failed (continuing)"
        elapsed=$(( $(date +%s) - t_start ))
        log "[progress] elapsed ${elapsed}s"
    done

    # -- Aggregate + post-flight validation -----------------------------------
    "${PYTHON}" "${SCRIPT_DIR}/run_azimuth_pbmcref.py" --aggregate-only --results-dir "${RESULTS_DIR}"

    log "--- post-flight checks ---"
    "${PYTHON}" - <<PY
from pathlib import Path
import pandas as pd
out_dir, res_dir = Path("${OUT_DIR}"), Path("${RESULTS_DIR}")
datasets = [l.split(",")[0] for l in open("${DATASET_MANIFEST}").read().splitlines()[1:] if l.strip()]
need_pred = {"barcode","dataset","azimuth_level","azimuth_label","pred_cl_id",
             "pred_cl_label","confidence","qc_flag","predicted_l1","l1_confidence",
             "predicted_l3","l3_confidence","mapping_score","gt_status","true_cl_id","true_cl_label"}
n_missing = 0
for ds in datasets:
    p = out_dir / f"{ds}_l2.parquet"
    if not p.exists(): p = out_dir / f"{ds}_l2.tsv.gz"
    if not p.exists():
        print(f"[FAIL] missing {ds}/l2"); n_missing += 1; continue
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, sep="\t")
    assert need_pred - set(df.columns) == set(), f"{ds}/l2 schema"
    assert (df.qc_flag.isin(["ok","unassigned","unmapped"])).all(), f"{ds}/l2 qc_flag"
    print(f"[OK] {ds}/l2: {len(df)} cells")
m_path = res_dir / "metrics_per_dataset.tsv"
if not m_path.exists():
    raise SystemExit(
        f"[FAIL] {m_path} missing — no dataset produced metrics. "
        "Check the [SKIP]/[ERROR] lines above (usually a missing h5ad)."
    )
m = pd.read_csv(m_path, sep="\t")
m = m[m.method == "azimuth_pbmcref"]
assert set(m.dataset) >= set(datasets), f"metrics missing datasets: {set(datasets) - set(m.dataset)}"
assert set(m.level) == {"l2"}, "unexpected levels"
assert set(m.subset) >= {"primary"}, "metrics missing primary subset"
if "${MIN_CONFIDENCE}" not in ("", "None"):
    assert any(s.startswith("conf_ge_") for s in set(m.subset)), "confidence sensitivity rows missing"
print(f"[OK] metrics_per_dataset.tsv: {len(m)} azimuth_pbmcref rows")
print(m.groupby(["subset"])[["flat_accuracy","flat_macro_f1","hF1","hR","hP",
                              "n_unassigned","n_unmapped","runtime_s"]].mean(numeric_only=True).round(4).to_string())
assert n_missing == 0, f"{n_missing} prediction files missing"
print("=== FAIR-14 POST-FLIGHT CHECKS PASSED ===")
PY
    log "Benchmark complete: ${OUT_DIR} | ${RESULTS_DIR}/metrics_per_dataset.tsv + metrics_aggregate.tsv"
}

main "$@"
