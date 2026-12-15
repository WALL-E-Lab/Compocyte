#!/usr/bin/env bash
# Dummy / smoke-test runner for Azimuth Pan-human — native classifier.
#
# Runs the Pan-human pipeline on ONLY the two smallest SCimilarity-clean
# test datasets (Wilk 44k + Lee 59k cells) to verify end-to-end that
# inference + CL mapping + flat/hierarchical metrics all work, before
# launching the full 17-dataset benchmark.
#
# Why Wilk + Lee (not the absolute smallest)?
#   Dominguez_Conde (27,620) and Tabula_Sapiens (50,115) are smaller but
#   flagged in the SCimilarity overlap audit (Tabula Sapiens = training-data
#   generation; Dominguez_Conde = ref 77, role TBD). Wilk + Lee are the two
#   smallest datasets with no known SCimilarity train/atlas flag.
#
# Usage:
#   bash scripts/run_panhuman_azimuth_dummy.sh
#   LEVEL=broad bash scripts/run_panhuman_azimuth_dummy.sh
#   SKIP_EXISTING=1 bash scripts/run_panhuman_azimuth_dummy.sh
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${BENCH_DIR}/../.." && pwd)"

: "${TEST17_DIR:=${BENCH_DIR}/data/test17}"
: "${DUMMY_MANIFEST:=${BENCH_DIR}/data/test17_dummy_manifest.csv}"
: "${OUT_DIR:=${BENCH_DIR}/predictions/panhuman_azimuth_dummy}"
: "${RESULTS_DIR:=${BENCH_DIR}/results_dummy}"
: "${MODELS_DIR:=${BENCH_DIR}/models}"
: "${LEVEL:=both}"
: "${EVAL_BATCH_SIZE:=8192}"
: "${INCLUDE_ERY_PL:=0}"
: "${MIN_CONFIDENCE:=0.75}"
: "${SKIP_EXISTING:=0}"
: "${PYTHON:=${BENCH_DIR}/.venv_scfm/bin/python}"
: "${CUDA_VISIBLE_DEVICES:=0}"

export CUDA_VISIBLE_DEVICES
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
fail() { echo "[FAIL] $*" >&2; exit 1; }

log "=== Azimuth Pan-human DUMMY smoke test ==="
log "  manifest:   ${DUMMY_MANIFEST}"
log "  test17 dir: ${TEST17_DIR}"
log "  out dir:    ${OUT_DIR}"
log "  results:    ${RESULTS_DIR}"
log "  level:      ${LEVEL}"
log "  min_conf:   ${MIN_CONFIDENCE:-off}"

# ---------------------------------------------------------------------------
# 0. Pre-flight checks
# ---------------------------------------------------------------------------
[[ -f "${DUMMY_MANIFEST}" ]] || fail "dummy manifest not found: ${DUMMY_MANIFEST}"
[[ -x "${PYTHON}" ]] || fail "scfm python not found: ${PYTHON} (run bash scripts/setup_scfm_env.sh)"
${PYTHON} -c "import scanpy, panhumanpy; print('deps OK')" \
  || fail "scfm deps missing (scanpy/panhumanpy). Run bash scripts/setup_scfm_env.sh"

# GPU-only policy: fail fast if no NVIDIA GPU is usable.
command -v nvidia-smi &>/dev/null || fail "nvidia-smi not found (GPU-only benchmark policy)"
log "nvidia-smi: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tr '\n' ';')"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" ${PYTHON} - <<'PY' || exit 1
import tensorflow as tf
gpus = tf.config.list_physical_devices("GPU")
print("TF GPUs:", [g.name for g in gpus] or "NONE")
assert gpus, "No GPU visible to TensorFlow (GPU-only benchmark policy)"
PY

mkdir -p "${OUT_DIR}" "${RESULTS_DIR}" "${MODELS_DIR}" "${TEST17_DIR}"

# Check the two h5ads exist; if not, point at the downloader (do NOT auto-download 10s of GB here).
missing=0
for ds in Wilk Lee; do
  if [[ ! -f "${TEST17_DIR}/${ds}.h5ad" ]]; then
    log "[missing] ${TEST17_DIR}/${ds}.h5ad"
    missing=1
  else
    log "[found] ${TEST17_DIR}/${ds}.h5ad ($(du -h "${TEST17_DIR}/${ds}.h5ad" | cut -f1))"
  fi
done
if [[ "${missing}" -eq 1 ]]; then
  fail "Missing dummy h5ads. Download first: ${PYTHON} scripts/download_test_datasets.py --subset dummy"
fi

# ---------------------------------------------------------------------------
# 1. Run the pipeline on the 2-dataset dummy manifest
# ---------------------------------------------------------------------------
extra_args=()
[[ "${INCLUDE_ERY_PL}" == "1" ]] && extra_args+=("--include-ery-pl")
[[ "${SKIP_EXISTING}" == "1" ]] && extra_args+=("--skip-existing")
[[ -n "${MIN_CONFIDENCE}" ]] && extra_args+=(--min-confidence "${MIN_CONFIDENCE}")

log "Running run_panhuman_azimuth.py on dummy manifest..."
if [[ ${#extra_args[@]} -gt 0 ]]; then
  "${PYTHON}" "${SCRIPT_DIR}/run_panhuman_azimuth.py" \
    --dataset-manifest "${DUMMY_MANIFEST}" \
    --level "${LEVEL}" \
    --test17-dir "${TEST17_DIR}" \
    --out-dir "${OUT_DIR}" \
    --results-dir "${RESULTS_DIR}" \
    --models-dir "${MODELS_DIR}" \
    --eval-batch-size "${EVAL_BATCH_SIZE}" \
    "${extra_args[@]}"
else
  "${PYTHON}" "${SCRIPT_DIR}/run_panhuman_azimuth.py" \
    --dataset-manifest "${DUMMY_MANIFEST}" \
    --level "${LEVEL}" \
    --test17-dir "${TEST17_DIR}" \
    --out-dir "${OUT_DIR}" \
    --results-dir "${RESULTS_DIR}" \
    --models-dir "${MODELS_DIR}" \
    --eval-batch-size "${EVAL_BATCH_SIZE}"
fi

# ---------------------------------------------------------------------------
# 2. Post-flight checks (the actual smoke test)
# ---------------------------------------------------------------------------
log "--- post-flight checks ---"
ok=1

# 2a. prediction tables exist and have the contract columns (both levels)
LEVELS_TO_CHECK="${LEVEL}"
if [[ "${LEVEL}" == "both" ]]; then LEVELS_TO_CHECK="fine medium broad"; fi
for lvl in ${LEVELS_TO_CHECK}; do
for ds in Wilk Lee; do
  f_parq="${OUT_DIR}/${ds}_${lvl}.parquet"
  f_tsv="${OUT_DIR}/${ds}_${lvl}.tsv.gz"
  if [[ -f "${f_parq}" ]]; then
    log "[OK] predictions: ${f_parq}"
  elif [[ -f "${f_tsv}" ]]; then
    log "[OK] predictions (tsv fallback): ${f_tsv}"
  else
    log "[FAIL] missing predictions for ${ds}/${lvl} (looked for ${f_parq} / ${f_tsv})"; ok=0
  fi
done
done

# 2b. metrics tables exist
[[ -f "${RESULTS_DIR}/metrics_per_dataset.tsv" ]] \
  && log "[OK] metrics_per_dataset.tsv" \
  || { log "[FAIL] missing metrics_per_dataset.tsv"; ok=0; }

# aggregate is only written when at least one dataset has non-NaN metrics
if [[ -f "${RESULTS_DIR}/metrics_aggregate.tsv" ]]; then
  log "[OK] metrics_aggregate.tsv"
else
  log "[WARN] no metrics_aggregate.tsv (expected if all-novel eval rows are empty)"
fi

# 2c. validate prediction schema + metric contract with a tiny python check
"${PYTHON}" - <<PY
import sys
from pathlib import Path
import pandas as pd

out_dir = Path("${OUT_DIR}")
results_dir = Path("${RESULTS_DIR}")
level = "${LEVEL}"
required_cols = {"barcode","dataset","azimuth_level","azimuth_label","pred_cl_id",
                 "pred_cl_label","confidence","qc_flag","hierarchy_consistent",
                 "full_hierarchical_labels","final_level_labels",
                 "gt_status","true_cl_id","true_cl_label"}
levels = ["fine", "medium", "broad"] if level == "both" else [level]
for lvl in levels:
  for ds in ["Wilk","Lee"]:
    p = out_dir / f"{ds}_{lvl}.parquet"
    if not p.exists():
        p = out_dir / f"{ds}_{lvl}.tsv.gz"
    df = pd.read_parquet(p) if p.suffix==".parquet" else pd.read_csv(p, sep="\\t")
    missing = required_cols - set(df.columns)
    assert not missing, f"{ds}/{lvl}: missing cols {missing}"
    print(f"[OK] {ds}/{lvl}: {len(df)} rows, qc_flag={{}}".format(df["qc_flag"].value_counts().to_dict()))
    assert (df["qc_flag"].isin(["ok","unassigned","inconsistent","unmapped"])).all(), f"{ds}/{lvl}: bad qc_flag"

m = pd.read_csv(results_dir/"metrics_per_dataset.tsv", sep="\\t")
need = {"method","dataset","level","subset","min_confidence","n_total","n_dropped_gt","n_unassigned","n_inconsistent","n_unmapped",
        "n_lowconf_dropped","n_evaluated","flat_accuracy","flat_macro_f1","flat_micro_f1",
        "hF1","macro_hF1","hR","hP","hierarchical_accuracy","cl_root","device","runtime_s"}
missing = need - set(m.columns)
assert not missing, f"metrics missing cols {missing}"
assert set(m["dataset"]) >= {"Wilk","Lee"}, f"metrics missing datasets: {set(m['dataset'])}"
assert (m["device"].str.contains("GPU").fillna(False)).all(), f"non-GPU run detected: {m['device'].unique()}"
assert set(m.subset) >= {"primary"}, "primary subset rows missing"
print("[OK] metrics_per_dataset.tsv schema + datasets + GPU device + subset OK")
print(m.to_string(index=False))
PY
[[ $? -eq 0 ]] || { log "[FAIL] schema validation failed"; ok=0; }

if [[ "${ok}" -eq 1 ]]; then
  log "=== DUMMY SMOKE TEST PASSED ==="
else
  fail "=== DUMMY SMOKE TEST FAILED (see [FAIL] lines above) ==="
fi
