#!/usr/bin/env bash
# Dummy / smoke-test runner for Azimuth PBMC (pbmcref) — classic reference-mapping baseline.
#
# Runs the full pbmcref pipeline (h5ad -> raw-counts mtx -> Seurat RunAzimuth
# -> L2->CL crosswalk -> flat/hierarchical metrics) on ONLY the two smallest
# SCimilarity-clean test datasets (Wilk 44k + Lee 59k cells) to verify
# end-to-end operation before launching the full 14-dataset benchmark.
# (Same dataset choice & rationale as run_panhuman_azimuth_dummy.sh.)
#
# Unlike Pan-human (TensorFlow, GPU-only), RunAzimuth is a CPU method
# (Seurat kNN/SCT transfer); no GPU is required.
#
# Usage:
#   bash scripts/run_azimuth_pbmcref_dummy.sh
#   THREADS=32 bash scripts/run_azimuth_pbmcref_dummy.sh
#   SKIP_EXISTING=1 bash scripts/run_azimuth_pbmcref_dummy.sh
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${BENCH_DIR}/../.." && pwd)"

: "${TEST17_DIR:=${BENCH_DIR}/data/test17}"
: "${DUMMY_MANIFEST:=${BENCH_DIR}/data/test17_dummy_manifest.csv}"
: "${OUT_DIR:=${BENCH_DIR}/predictions/azimuth_pbmcref_dummy}"
: "${RAW_DIR:=${BENCH_DIR}/predictions_raw/azimuth_pbmcref_dummy}"
: "${SCRATCH_DIR:=${BENCH_DIR}/data/mtx_scratch_dummy}"
: "${RESULTS_DIR:=${BENCH_DIR}/results_dummy_pbmcref}"
: "${MODELS_DIR:=${BENCH_DIR}/models}"
: "${CROSSWALK:=${BENCH_DIR}/mappings/azimuth_pbmc_L2_to_cl.csv}"
: "${REFERENCE:=pbmcref}"
: "${THREADS:=16}"
: "${FUTURE_BACKEND:=multicore}" # fork+CoW; multisession PSOCK OOMs on large datasets
: "${CHUNK_SIZE:=100000}"
: "${CHUNK_CELLS:=300000}"
: "${CHUNKED:=0}"
: "${INCLUDE_ERY_PL:=0}"
: "${MIN_CONFIDENCE:=}"          # no author-default threshold for pbmcref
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

log "=== Azimuth PBMC (pbmcref) DUMMY smoke test ==="
log "  manifest:   ${DUMMY_MANIFEST}"
log "  test17 dir: ${TEST17_DIR}"
log "  out dir:    ${OUT_DIR}"
log "  raw dir:    ${RAW_DIR}"
log "  results:    ${RESULTS_DIR}"
log "  reference:  ${REFERENCE}  threads: ${THREADS}  backend: ${FUTURE_BACKEND}  R_LIBS_USER: ${R_LIBS_USER}"

# ---------------------------------------------------------------------------
# 0. Pre-flight checks
# ---------------------------------------------------------------------------
[[ -f "${DUMMY_MANIFEST}" ]] || fail "dummy manifest not found: ${DUMMY_MANIFEST}"
[[ -x "${PYTHON}" ]] || fail "scfm python not found: ${PYTHON} (run bash scripts/setup_scfm_env.sh)"
command -v "${RSCRIPT}" &>/dev/null || fail "Rscript not found: ${RSCRIPT}"
${PYTHON} -c "import anndata, scipy, pandas, sklearn, networkx; print('py deps OK')" \
  || fail "scfm python deps missing"
"${RSCRIPT}" -e 'stopifnot(requireNamespace("Azimuth", quietly=TRUE), requireNamespace("SeuratData", quietly=TRUE)); cat("R deps OK: Azimuth", as.character(packageVersion("Azimuth")), "\n")' \
  || fail "R stack missing. Run: bash scripts/setup_azimuth_r_env.sh"

# pbmcref reference: download (once) + dump its annotation vocabulary, then
# enforce the crosswalk 100%-coverage gate (mapping-plan §4.4).
mkdir -p "${MODELS_DIR}/azimuth"
if [[ ! -f "${REF_LABELS}" ]]; then
  log "dumping pbmcref reference labels (downloads reference once, ~1-2 GB) ..."
  "${RSCRIPT}" "${SCRIPT_DIR}/run_azimuth_pbmcref.R" \
    --dump-reference-labels "${REF_LABELS}" \
    --provenance "${REF_PROV}" \
    --reference "${REFERENCE}" || fail "reference dump failed (see log above)"
fi
[[ -f "${CROSSWALK}" ]] || fail "crosswalk missing: ${CROSSWALK}"
log "crosswalk coverage gate ..."
${PYTHON} "${SCRIPT_DIR}/build_azimuth_pbmc_crosswalk.py" \
  --check-labels "${REF_LABELS}" || fail "crosswalk coverage gate failed"

# The two dummy h5ads must exist (do NOT auto-download 10s of GB here).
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
mkdir -p "${OUT_DIR}" "${RAW_DIR}" "${SCRATCH_DIR}" "${RESULTS_DIR}"

# ---------------------------------------------------------------------------
# 1. Run the pipeline on the 2-dataset dummy manifest
# ---------------------------------------------------------------------------
extra_args=()
[[ "${INCLUDE_ERY_PL}" == "1" ]] && extra_args+=("--include-ery-pl")
[[ "${SKIP_EXISTING}" == "1" ]] && extra_args+=("--skip-existing")
[[ "${KEEP_MTX}" == "1" ]] && extra_args+=("--keep-mtx")
[[ "${CHUNKED}" == "1" ]] && extra_args+=("--chunked")
[[ -n "${MIN_CONFIDENCE}" ]] && extra_args+=(--min-confidence "${MIN_CONFIDENCE}")

log "Running run_azimuth_pbmcref.py on dummy manifest (Wilk + Lee)..."
BENCHMARK_RAISE_ON_ERROR=1 "${PYTHON}" "${SCRIPT_DIR}/run_azimuth_pbmcref.py" \
  --dataset-manifest "${DUMMY_MANIFEST}" \
  --test17-dir "${TEST17_DIR}" \
  --out-dir "${OUT_DIR}" \
  --raw-dir "${RAW_DIR}" \
  --scratch-dir "${SCRATCH_DIR}" \
  --results-dir "${RESULTS_DIR}" \
  --models-dir "${MODELS_DIR}" \
  --crosswalk "${CROSSWALK}" \
  --reference "${REFERENCE}" \
  --rscript "${RSCRIPT}" \
  --threads "${THREADS}" \
  --future-backend "${FUTURE_BACKEND}" \
  --chunk-size "${CHUNK_SIZE}" \
  --chunk-cells "${CHUNK_CELLS}" \
  "${extra_args[@]}"

# ---------------------------------------------------------------------------
# 2. Post-flight checks (the actual smoke test)
# ---------------------------------------------------------------------------
log "--- post-flight checks ---"
ok=1

for ds in Wilk Lee; do
  f_parq="${OUT_DIR}/${ds}_l2.parquet"
  f_tsv="${OUT_DIR}/${ds}_l2.tsv.gz"
  if [[ -f "${f_parq}" ]]; then
    log "[OK] predictions: ${f_parq}"
  elif [[ -f "${f_tsv}" ]]; then
    log "[OK] predictions (tsv fallback): ${f_tsv}"
  else
    log "[FAIL] missing predictions for ${ds}/l2"; ok=0
  fi
  [[ -f "${RAW_DIR}/${ds}_predictions.tsv" ]] \
    && log "[OK] raw R predictions: ${RAW_DIR}/${ds}_predictions.tsv" \
    || { log "[FAIL] missing raw R predictions for ${ds}"; ok=0; }
done

[[ -f "${RESULTS_DIR}/metrics_per_dataset.tsv" ]] \
  && log "[OK] metrics_per_dataset.tsv" \
  || { log "[FAIL] missing metrics_per_dataset.tsv"; ok=0; }
if [[ -f "${RESULTS_DIR}/metrics_aggregate.tsv" ]]; then
  log "[OK] metrics_aggregate.tsv"
else
  log "[WARN] no metrics_aggregate.tsv (expected only if all eval rows empty)"
fi

# schema + metric contract validation
${PYTHON} - <<PY || ok=0
from pathlib import Path
import pandas as pd

out_dir = Path("${OUT_DIR}")
results_dir = Path("${RESULTS_DIR}")
required_cols = {"barcode","dataset","azimuth_level","azimuth_label","pred_cl_id",
                 "pred_cl_label","confidence","qc_flag","predicted_l1","l1_confidence",
                 "predicted_l3","l3_confidence","mapping_score","gt_status","true_cl_id","true_cl_label"}
for ds in ["Wilk","Lee"]:
    p = out_dir / f"{ds}_l2.parquet"
    if not p.exists():
        p = out_dir / f"{ds}_l2.tsv.gz"
    df = pd.read_parquet(p) if p.suffix==".parquet" else pd.read_csv(p, sep="\\t")
    missing = required_cols - set(df.columns)
    assert not missing, f"{ds}/l2: missing cols {missing}"
    assert (df["qc_flag"].isin(["ok","unassigned","unmapped"])).all(), f"{ds}/l2: bad qc_flag"
    assert (df.loc[df.qc_flag=="ok","pred_cl_id"].str.startswith("CL:")).all(), f"{ds}/l2: bad CL IDs"
    assert df["barcode"].is_unique, f"{ds}/l2: duplicate barcodes"
    ok_rows = df[df.qc_flag=="ok"]
    print(f"[OK] {ds}/l2: {len(df)} rows, qc_flag={df['qc_flag'].value_counts().to_dict()}")
    print(f"     top L2 labels: {df['azimuth_label'].value_counts().head(5).to_dict()}")
    print(f"     confidence: mean={ok_rows['confidence'].mean():.3f} min={ok_rows['confidence'].min():.3f}")

m = pd.read_csv(results_dir/"metrics_per_dataset.tsv", sep="\\t")
need = {"method","dataset","level","subset","min_confidence","n_total","n_dropped_gt","n_unassigned","n_inconsistent","n_unmapped",
        "n_lowconf_dropped","n_evaluated","flat_accuracy","flat_macro_f1","flat_micro_f1",
        "hF1","macro_hF1","hR","hP","hierarchical_accuracy","cl_root","device","runtime_s"}
missing = need - set(m.columns)
assert not missing, f"metrics missing cols {missing}"
assert set(m["dataset"]) >= {"Wilk","Lee"}, f"metrics missing datasets: {set(m['dataset'])}"
assert set(m["method"]) == {"azimuth_pbmcref"}, f"unexpected methods: {set(m['method'])}"
assert set(m["level"]) == {"l2"}, f"unexpected levels: {set(m['level'])}"
assert set(m["subset"]) >= {"primary"}, "primary subset rows missing"
assert m["n_evaluated"].min() > 0, "a dataset evaluated 0 cells"
assert (0 <= m["flat_accuracy"]).all() and (m["flat_accuracy"] <= 1).all(), "accuracy out of range"
print("[OK] metrics_per_dataset.tsv schema + datasets + ranges OK")
print(m[["dataset","subset","n_total","n_evaluated","n_unassigned","n_unmapped",
         "flat_accuracy","flat_macro_f1","hF1","hR","hP","runtime_s"]].to_string(index=False))
PY

if [[ "${ok}" -eq 1 ]]; then
  log "=== DUMMY SMOKE TEST PASSED ==="
else
  fail "=== DUMMY SMOKE TEST FAILED (see [FAIL] lines above) ==="
fi
