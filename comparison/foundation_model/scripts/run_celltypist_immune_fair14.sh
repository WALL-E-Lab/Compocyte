#!/usr/bin/env bash
# Full fair-14 CellTypist Immune benchmark — GPU over-clustering.
#
# Evaluates the out-of-box CellTypist Immune models (paper setting:
# majority_voting=True, min_prop=0) on the 14-dataset fair set
# (17 PBMC_extended minus Yoshida / Tabula_Sapiens / Dominguez_Conde,
# excluded for SCimilarity training overlap) at BOTH granularities from a
# SINGLE shared over-clustering per dataset:
#
#   low  = Immune_All_Low.pkl  (98 types; primary — comparable to the
#                                paper's ~100-label CellTypist comparison)
#   high = Immune_All_High.pkl (32 types; sensitivity / coarse vocabulary)
#
# GPU NOTE: the logistic-regression scoring is CellTypist's SHIPPED sklearn
# model and always runs on CPU (out-of-box constraint — we never re-train).
# What the GPU accelerates is the majority-voting over-clustering
# (scale/PCA/kNN/Leiden via rapids-singlecell), which is the dominant cost
# on the 0.6M-1.3M-cell datasets. Two celltypist 1.7.1 bugs are patched at
# runtime inside run_celltypist_immune.py (cupy filter_genes; scipy COO
# clip) — both proven in comparison/resource_comparison/train_celltypist_gpu.py.
#
# If a single dataset ever OOMs the GPU (RTX A6000 48 GB), it is handled
# automatically: run_celltypist_immune.py retries the over-clustering fully
# on the CPU for that dataset and records it in the metrics `device`
# column.  Manual override for a full-CPU run:
#   USE_GPU=0 bash scripts/run_celltypist_immune_fair14.sh
#
# Outputs (per implementation plan §1 + §5):
#   predictions/celltypist_immune/<dataset>_{low,high}.parquet
#   results/metrics_per_dataset.tsv            (appends method=celltypist_immune rows)
#   results/metrics_aggregate.tsv              (mean +/- 95% CI per level)
#   results/per_class_metrics/celltypist_immune/<dataset>_<level>_{flat,hierarchical}.tsv
#   results/confusion/celltypist_immune/<dataset>_<level>.tsv
#
# Usage:
#   # Full run (all 14 datasets x both models, GPU)
#   bash scripts/run_celltypist_immune_fair14.sh
#
#   # Resume after interruption (skips finished dataset/level files)
#   SKIP_EXISTING=1 bash scripts/run_celltypist_immune_fair14.sh
#
#   # Smoke test: only the first N datasets of the manifest (small -> large)
#   FIRST_N=2 bash scripts/run_celltypist_immune_fair14.sh
#
#   # HPC array job, one dataset per task
#   sbatch --array=0-13 scripts/run_celltypist_immune_fair14.sh
#
#   # Long unattended run (recommended, mirrors the azimuth logs):
#   nohup bash scripts/run_celltypist_immune_fair14.sh > celltypist_immune.log 2>&1 &
#   tail -f celltypist_immune.log
#
# Requirements: ct-gpu conda env (RAPIDS 24.08 + rapids-singlecell +
#   celltypist==1.7.1; see comparison/resource_comparison/setup_celltypist_gpu_env.sh),
#   NVIDIA GPU visible, test h5ads in data/test17/ (download_test_datasets.py),
#   pinned pkls + crosswalk (downloaded/verified automatically below).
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
: "${OUT_DIR:=${BENCH_DIR}/predictions/celltypist_immune}"
: "${RESULTS_DIR:=${BENCH_DIR}/results}"
: "${MODELS_DIR:=${BENCH_DIR}/models}"
: "${CELLMODELS_DIR:=${MODELS_DIR}/celltypist}"
: "${CROSSWALK:=${BENCH_DIR}/mappings/celltypist_to_cl.csv}"
: "${LEVEL:=both}"            # both = low (primary) + high (sensitivity)
: "${USE_GPU:=1}"             # 0 = CPU over-clustering fallback
: "${INCLUDE_ERY_PL:=0}"      # 1 = sensitivity: include erythrocyte/platelet GT
: "${MIN_CONFIDENCE:=}"       # optional confidence sensitivity (no author default)
: "${SKIP_EXISTING:=0}"
: "${FIRST_N:=}"              # smoke: only first N manifest datasets
: "${PYTHON:=/home/ritwik24222/miniconda3/envs/ct-gpu/bin/python}"
: "${CUDA_VISIBLE_DEVICES:=0}"

export CUDA_VISIBLE_DEVICES
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

# Pinned CellTypist model artifacts (v2, date 2022-07-16,
# Domínguez-Conde et al. 2022, doi 10.1126/science.abl5197).
CELLTYPIST_MODEL_BASE_URL="https://celltypist.cog.sanger.ac.uk/models/Pan_Immune_CellTypist/v2"
LOW_PKL="Immune_All_Low.pkl"
HIGH_PKL="Immune_All_High.pkl"
LOW_PKL_SHA256="290874d35dac039d4c9218c343fde4aac1077709b72a331ce7266f6828c36502"
HIGH_PKL_SHA256="a715fec36c2c421f7c4e31cf4cb4bea883eedab7fd7b20a4b76f091c22660448"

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
            --results-dir) RESULTS_DIR="$2"; shift 2 ;;
            --models-dir) MODELS_DIR="$2"; shift 2 ;;
            --crosswalk) CROSSWALK="$2"; shift 2 ;;
            --level) LEVEL="$2"; shift 2 ;;
            --use-gpu) USE_GPU=1; shift ;;
            --no-use-gpu) USE_GPU=0; shift ;;
            --include-ery-pl) INCLUDE_ERY_PL=1; shift ;;
            --min-confidence) MIN_CONFIDENCE="$2"; shift 2 ;;
            --skip-existing) SKIP_EXISTING=1; shift ;;
            -h|--help)
                sed -n '2,55p' "${BASH_SOURCE[0]}"; exit 0 ;;
            *) log "WARNING: unknown argument $1"; shift ;;
        esac
    done
}

# ---------------------------------------------------------------------------
# Preflight checks
# ---------------------------------------------------------------------------
fetch_pinned_model() {
    local fname="$1" sha="$2"
    local path="${CELLMODELS_DIR}/${fname}"
    if [[ ! -f "${path}" ]]; then
        log "downloading pinned model ${fname} ..."
        mkdir -p "${CELLMODELS_DIR}"
        curl -fsSL --retry 3 -o "${path}" "${CELLTYPIST_MODEL_BASE_URL}/${fname}" \
            || fail "could not download ${CELLTYPIST_MODEL_BASE_URL}/${fname}"
    fi
    echo "${sha}  ${path}" | sha256sum -c - >/dev/null \
        || fail "sha256 mismatch for ${path} (expected ${sha})"
    log "pinned model OK: ${fname} (sha256 verified)"
}

preflight() {
    [[ -f "${DATASET_MANIFEST}" ]] || fail "manifest not found: ${DATASET_MANIFEST}"
    [[ -x "${PYTHON}" ]] || fail "ct-gpu python missing: ${PYTHON} (run comparison/resource_comparison/setup_celltypist_gpu_env.sh)"
    ${PYTHON} -c "import celltypist, scanpy, anndata, sklearn" \
        || fail "ct-gpu python deps missing (celltypist/scanpy)"
    [[ -f "${MODELS_DIR}/cl.obo" ]] || fail "pinned CL ontology missing: ${MODELS_DIR}/cl.obo"

    # GPU policy: over-clustering on the GPU (LR scoring is CPU by design).
    if [[ "${USE_GPU}" == "1" ]]; then
        command -v nvidia-smi &>/dev/null || fail "nvidia-smi not found (USE_GPU=1)"
        log "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tr '\n' ';')"
        ${PYTHON} -c "import rapids_singlecell, cupy" \
            || fail "rapids_singlecell/cupy not importable in ct-gpu env (USE_GPU=1)"
    else
        log "USE_GPU=0 -> CPU over-clustering"
    fi

    # Pinned models: download (once) + sha256-verify.
    fetch_pinned_model "${LOW_PKL}" "${LOW_PKL_SHA256}"
    fetch_pinned_model "${HIGH_PKL}" "${HIGH_PKL_SHA256}"

    # Crosswalk: rebuild + 100%-coverage gate against the pinned pkls
    # (idempotent; fails on vocabulary drift between pkls and crosswalk).
    ${PYTHON} "${SCRIPT_DIR}/build_celltypist_crosswalk.py" \
        || fail "celltypist crosswalk build/gate failed (run build_celltypist_crosswalk.py and inspect)"
    [[ -f "${CROSSWALK}" ]] || fail "crosswalk missing: ${CROSSWALK}"

    # All h5ads present (small -> large order in the manifest).
    local missing=0
    while IFS=, read -r ds _; do
        [[ "${ds}" == "dataset_id" ]] && continue
        if [[ ! -f "${TEST17_DIR}/${ds}.h5ad" ]]; then
            log "[missing] ${TEST17_DIR}/${ds}.h5ad"; missing=1
        fi
    done < "${DATASET_MANIFEST}"
    [[ "${missing}" -eq 0 ]] || fail "Missing h5ads. Run: python scripts/download_test_datasets.py --subset fair14"
    mkdir -p "${OUT_DIR}" "${RESULTS_DIR}"

    # h5ad paths are resolved by column NAME (manifests carry trailing
    # provenance columns, so $NF is not the path).
    H5AD_COL=$(awk -F',' 'NR==1{for(i=1;i<=NF;i++) if($i=="h5ad_path"){print i; exit}}' "${DATASET_MANIFEST}")
    [[ -n "${H5AD_COL}" ]] || fail "manifest has no h5ad_path column: ${DATASET_MANIFEST}"
    export H5AD_COL
}

# ---------------------------------------------------------------------------
# Run one dataset (query -> annotate -> crosswalk -> metrics)
# ---------------------------------------------------------------------------
run_one() {
    local dataset_id="$1" h5ad_path="$2"
    local args=(
        --dataset-id "${dataset_id}" --h5ad "${h5ad_path}"
        --level "${LEVEL}"
        --test17-dir "${TEST17_DIR}"
        --out-dir "${OUT_DIR}" --results-dir "${RESULTS_DIR}"
        --models-dir "${MODELS_DIR}" --crosswalk "${CROSSWALK}"
    )
    if [[ "${USE_GPU}" == "1" ]]; then
        args+=(--use-gpu)
    else
        args+=(--no-use-gpu)
    fi
    [[ "${INCLUDE_ERY_PL}" == "1" ]] && args+=(--include-ery-pl)
    [[ -n "${MIN_CONFIDENCE}" ]] && args+=(--min-confidence "${MIN_CONFIDENCE}")
    [[ "${SKIP_EXISTING}" == "1" ]] && args+=(--skip-existing)
    "${PYTHON}" "${SCRIPT_DIR}/run_celltypist_immune.py" "${args[@]}"
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
main() {
    parse_args "$@"
    log "=== CellTypist Immune FAIR-14 benchmark (GPU over-clustering, ${LEVEL}) ==="
    log "  manifest:  ${DATASET_MANIFEST}"
    log "  models:    ${LOW_PKL} (low=primary) + ${HIGH_PKL} (high=sensitivity)"
    log "  out:       ${OUT_DIR}"
    log "  results:   ${RESULTS_DIR}"
    log "  use_gpu:   ${USE_GPU}  ery_pl: ${INCLUDE_ERY_PL}  skip_existing: ${SKIP_EXISTING}  first_n: ${FIRST_N:--}"
    preflight

    mapfile -t DATASETS < <(awk -F',' 'NR>1 {print $1}' "${DATASET_MANIFEST}")
    if [[ -n "${FIRST_N}" ]]; then
        DATASETS=("${DATASETS[@]:0:${FIRST_N}}")
    fi
    log "  datasets:  ${#DATASETS[@]}"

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
    ${PYTHON} "${SCRIPT_DIR}/run_celltypist_immune.py" --aggregate-only \
        --results-dir "${RESULTS_DIR}"

    log "--- post-flight checks ---"
    ${PYTHON} - <<PY
from pathlib import Path
import pandas as pd
out_dir, res_dir = Path("${OUT_DIR}"), Path("${RESULTS_DIR}")
datasets = [l.split(",")[0] for l in open("${DATASET_MANIFEST}").read().splitlines()[1:] if l.strip()]
if "${FIRST_N}":
    datasets = datasets[:int("${FIRST_N}")]
levels = ["low", "high"] if "${LEVEL}" == "both" else ["${LEVEL}"]
need_pred = {"barcode","dataset","celltypist_model","majority_voting",
             "celltypist_label","pre_vote_label","pred_cl_id","pred_cl_label",
             "pre_vote_cl_id","confidence","qc_flag","over_clustering",
             "gt_status","true_cl_id","true_cl_label"}
n_missing = 0
for ds in datasets:
    for lv in levels:
        p = out_dir / f"{ds}_{lv}.parquet"
        if not p.exists(): p = out_dir / f"{ds}_{lv}.tsv.gz"
        if not p.exists():
            print(f"[FAIL] missing {ds}/{lv}"); n_missing += 1; continue
        df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, sep="\t")
        assert need_pred - set(df.columns) == set(), f"{ds}/{lv} schema"
        assert (df.qc_flag.isin(["ok","unassigned","unmapped"])).all(), f"{ds}/{lv} qc_flag"
        assert (df.majority_voting == True).all(), f"{ds}/{lv} majority_voting"
        print(f"[OK] {ds}/{lv}: {len(df)} cells")
m_path = res_dir / "metrics_per_dataset.tsv"
if not m_path.exists():
    raise SystemExit(
        f"[FAIL] {m_path} missing — no dataset produced metrics. "
        "Check the [ERROR] lines above (usually a missing h5ad)."
    )
m = pd.read_csv(m_path, sep="\t")
m = m[m.method == "celltypist_immune"]
assert set(m.dataset) >= set(datasets), f"metrics missing datasets: {set(datasets) - set(m.dataset)}"
assert set(m.level) >= set(levels), "metrics missing levels"
assert set(m.subset) >= {"primary"}, "metrics missing primary subset"
if "${MIN_CONFIDENCE}" not in ("", "None"):
    assert any(s.startswith("conf_ge_") for s in set(m.subset)), "confidence sensitivity rows missing"
if "${USE_GPU}" == "1":
    assert (m.device.str.contains("GPU").fillna(False)).all(), \
        f"non-GPU rows present: {sorted(set(m.device))}"
print(f"[OK] metrics_per_dataset.tsv: {len(m)} celltypist_immune rows")
print(m.groupby(["level","subset"])[["flat_accuracy","flat_macro_f1","hF1","hR","hP",
                                     "n_unassigned","n_unmapped","runtime_s"]].mean(numeric_only=True).round(4).to_string())
assert n_missing == 0, f"{n_missing} prediction files missing"
print("=== FAIR-14 POST-FLIGHT CHECKS PASSED ===")
PY
    log "Benchmark complete: ${OUT_DIR} | ${RESULTS_DIR}/metrics_per_dataset.tsv + metrics_aggregate.tsv"
}

main "$@"
