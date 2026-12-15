#!/usr/bin/env bash
# Full fair-14 Azimuth Pan-human benchmark — GPU only.
#
# Evaluates the Azimuth Pan-human native classifier on the 14-dataset fair
# set (17 PBMC_extended minus Yoshida / Tabula_Sapiens / Dominguez_Conde,
# which are excluded for SCimilarity training overlap) at ALL THREE native
# granularity levels (fine = primary, medium + broad = sensitivity) from a
# SINGLE GPU inference pass per dataset.
#
# Outputs (per implementation plan §1 + §5):
#   predictions/panhuman_azimuth/<dataset>_{fine,medium,broad}.parquet
#   results/metrics_per_dataset.tsv            (14 datasets x 3 levels)
#   results/metrics_aggregate.tsv              (mean +/- 95% CI per level)
#   results/per_class_metrics/panhuman_azimuth/<dataset>_<level>_{flat,hierarchical}.tsv
#   results/confusion/panhuman_azimuth/<dataset>_<level>.tsv
#
# Usage:
#   # Full run (all 14 datasets x 3 levels, GPU)
#   bash scripts/run_panhuman_azimuth_fair14.sh
#
#   # Resume after interruption (skips finished dataset/level files)
#   SKIP_EXISTING=1 bash scripts/run_panhuman_azimuth_fair14.sh
#
#   # HPC array job, one dataset per task (levels still all three)
#   sbatch --array=0-13 scripts/run_panhuman_azimuth_fair14.sh
#
# Requirements: .venv_scfm with tensorflow[and-cuda] (see setup_scfm_env.sh),
#   NVIDIA GPU visible, test h5ads in data/test17/ (see download_test_datasets.py).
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
: "${OUT_DIR:=${BENCH_DIR}/predictions/panhuman_azimuth}"
: "${RESULTS_DIR:=${BENCH_DIR}/results}"
: "${MODELS_DIR:=${BENCH_DIR}/models}"
: "${LEVEL:=both}"            # both = fine+medium+broad (single inference each)
: "${EVAL_BATCH_SIZE:=8192}"
: "${INCLUDE_ERY_PL:=0}"      # 1 = sensitivity: include erythrocyte/platelet
: "${MIN_CONFIDENCE:=0.75}"   # author-driven confidence sensitivity (paper filters < 0.75); empty to disable
: "${SKIP_EXISTING:=0}"
: "${PYTHON:=${BENCH_DIR}/.venv_scfm/bin/python}"
: "${CUDA_VISIBLE_DEVICES:=0}"

export CUDA_VISIBLE_DEVICES
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
fail() { echo "[FAIL] $*" >&2; exit 1; }

# ---------------------------------------------------------------------------
# CLI overrides (env vars still win if set)
# ---------------------------------------------------------------------------
parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --dataset-manifest) DATASET_MANIFEST="$2"; shift 2 ;;
            --level) LEVEL="$2"; shift 2 ;;
            --test17-dir) TEST17_DIR="$2"; shift 2 ;;
            --out-dir) OUT_DIR="$2"; shift 2 ;;
            --results-dir) RESULTS_DIR="$2"; shift 2 ;;
            --models-dir) MODELS_DIR="$2"; shift 2 ;;
            --eval-batch-size) EVAL_BATCH_SIZE="$2"; shift 2 ;;
            --include-ery-pl) INCLUDE_ERY_PL=1; shift ;;
            --min-confidence) MIN_CONFIDENCE="$2"; shift 2 ;;
            --no-min-confidence) MIN_CONFIDENCE=""; shift ;;
            --skip-existing) SKIP_EXISTING=1; shift ;;
            -h|--help)
                sed -n '2,30p' "${BASH_SOURCE[0]}"; exit 0 ;;
            *) log "WARNING: unknown argument $1"; shift ;;
        esac
    done
}

# ---------------------------------------------------------------------------
# Preflight checks
# ---------------------------------------------------------------------------
preflight() {
    [[ -f "${DATASET_MANIFEST}" ]] || fail "manifest not found: ${DATASET_MANIFEST}"
    [[ -x "${PYTHON}" ]] || fail "scfm python missing: ${PYTHON}"
    command -v nvidia-smi &>/dev/null || fail "nvidia-smi not found (GPU-only policy)"
    log "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tr '\n' ';')"
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" "${PYTHON}" - <<'PY' || exit 1
import tensorflow as tf
gpus = tf.config.list_physical_devices("GPU")
print("TF GPUs:", [g.name for g in gpus] or "NONE")
assert gpus, "No GPU visible to TensorFlow (GPU-only benchmark policy)"
PY
    # All 14 h5ads present (small -> large order).
    local missing=0
    while IFS=, read -r ds _; do
        [[ "${ds}" == "dataset_id" ]] && continue
        if [[ ! -f "${TEST17_DIR}/${ds}.h5ad" ]]; then
            log "[missing] ${TEST17_DIR}/${ds}.h5ad"; missing=1
        fi
    done < "${DATASET_MANIFEST}"
    [[ "${missing}" -eq 0 ]] || fail "Missing h5ads. Run: ${PYTHON} scripts/download_test_datasets.py --subset fair14"
    mkdir -p "${OUT_DIR}" "${RESULTS_DIR}" "${MODELS_DIR}"

    # h5ad paths are resolved by column NAME (manifests carry trailing
    # provenance columns, so $NF is not the path). Fail fast if missing.
    H5AD_COL=$(awk -F',' 'NR==1{for(i=1;i<=NF;i++) if($i=="h5ad_path"){print i; exit}}' "${DATASET_MANIFEST}")
    [[ -n "${H5AD_COL}" ]] || fail "manifest has no h5ad_path column: ${DATASET_MANIFEST}"
    export H5AD_COL
}

# ---------------------------------------------------------------------------
# Run one dataset (all requested levels, single inference pass)
# ---------------------------------------------------------------------------
run_one() {
    local dataset_id="$1" h5ad_path="$2"
    local args=(
        --dataset-id "${dataset_id}" --h5ad "${h5ad_path}"
        --level "${LEVEL}"
        --test17-dir "${TEST17_DIR}"
        --out-dir "${OUT_DIR}" --results-dir "${RESULTS_DIR}"
        --models-dir "${MODELS_DIR}"
        --eval-batch-size "${EVAL_BATCH_SIZE}"
    )
    [[ "${INCLUDE_ERY_PL}" == "1" ]] && args+=(--include-ery-pl)
    [[ -n "${MIN_CONFIDENCE}" ]] && args+=(--min-confidence "${MIN_CONFIDENCE}")
    [[ "${SKIP_EXISTING}" == "1" ]] && args+=(--skip-existing)
    "${PYTHON}" "${SCRIPT_DIR}/run_panhuman_azimuth.py" "${args[@]}"
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
main() {
    parse_args "$@"
    log "=== Azimuth Pan-human FAIR-14 benchmark (GPU-only, 3 levels) ==="
    log "  manifest:  ${DATASET_MANIFEST}"
    log "  level:     ${LEVEL}  (both = fine+medium+broad)"
    log "  out:       ${OUT_DIR}"
    log "  results:   ${RESULTS_DIR}"
    log "  batch:     ${EVAL_BATCH_SIZE}  ery_pl: ${INCLUDE_ERY_PL}  skip_existing: ${SKIP_EXISTING}"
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

    # -- Post-flight validation ------------------------------------------------
    log "--- post-flight checks ---"
    "${PYTHON}" - <<PY
from pathlib import Path
import pandas as pd
out_dir, res_dir = Path("${OUT_DIR}"), Path("${RESULTS_DIR}")
levels = ["fine", "medium", "broad"]
datasets = [l.split(",")[0] for l in open("${DATASET_MANIFEST}").read().splitlines()[1:] if l.strip()]
need_pred = {"barcode","dataset","azimuth_level","azimuth_label","pred_cl_id",
             "pred_cl_label","confidence","qc_flag","hierarchy_consistent",
             "full_hierarchical_labels","final_level_labels",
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
        assert (df.qc_flag.isin(["ok","unassigned","inconsistent","unmapped"])).all()
        print(f"[OK] {ds}/{lv}: {len(df)} cells")
m_path = res_dir / "metrics_per_dataset.tsv"
if not m_path.exists():
    raise SystemExit(
        f"[FAIL] {m_path} missing — no dataset produced metrics. "
        "Check the [SKIP]/[ERROR] lines above (usually a missing h5ad)."
    )
m = pd.read_csv(m_path, sep="\t")
assert set(m.dataset) >= set(datasets), "metrics missing datasets"
assert set(m.level) >= set(levels), "metrics missing levels"
assert set(m.subset) >= {"primary"}, "metrics missing primary subset"
if "${MIN_CONFIDENCE}" not in ("", "None"):
    assert any(s.startswith("conf_ge_") for s in set(m.subset)), "confidence sensitivity rows missing"
assert (m.device.str.contains("GPU").fillna(False)).all(), "non-GPU rows present"
print(f"[OK] metrics_per_dataset.tsv: {len(m)} rows, device=GPU only")
print(m.groupby(["level","subset"])[["flat_accuracy","hF1","hR","hP","n_lowconf_dropped"]].mean(numeric_only=True).round(4).to_string())
assert n_missing == 0, f"{n_missing} prediction files missing"
print("=== FAIR-14 POST-FLIGHT CHECKS PASSED ===")
PY
    log "Benchmark complete: ${OUT_DIR} | ${RESULTS_DIR}/metrics_per_dataset.tsv + metrics_aggregate.tsv"
}

main "$@"
