#!/usr/bin/env bash
# SCimilarity native benchmark — 11 unseen 10x datasets.
#
# Primary protocol: official SCimilarity v1.1 tutorial, unconstrained 203-label
# weighted 50-NN annotation against the bundled ~7.9M-cell TRAINING index.
# This is NOT the separate 23.4M-cell CellQuery/search atlas.
#
# The 11 datasets exclude:
#   - Stephenson + Perez: explicit SCimilarity training overlap;
#   - Wilk: Seq-Well cross-platform sensitivity, outside the strict 10x arm.
# van_der_Wijst is retained because the paper marks it as held-out test.
# Existing Azimuth/CellTypist outputs are never read or modified here.
#
# Outputs:
#   embeddings/scimilarity_native/<dataset>.npy
#   predictions/scimilarity_native/<dataset>_native.parquet
#   predictions_raw/scimilarity_native/<dataset>_{embed,native}_provenance.json
#   results/metrics_per_dataset.tsv            (method=scimilarity_native only)
#   results/metrics_aggregate.tsv
#   results/per_class_metrics/scimilarity_native/
#   results/confusion/scimilarity_native/
#
# Usage:
#   bash scripts/run_scimilarity_fair11.sh
#   SKIP_EXISTING=1 bash scripts/run_scimilarity_fair11.sh
#   SMOKE=1 bash scripts/run_scimilarity_fair11.sh   # Lee + Li, isolated outputs
#   nohup bash scripts/run_scimilarity_fair11.sh > scimilarity_native.log 2>&1 &
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${BENCH_DIR}/../.." && pwd)"

: "${TEST17_DIR:=${BENCH_DIR}/data/test17}"
: "${DATASET_MANIFEST:=${BENCH_DIR}/data/test11_datasets.csv}"
: "${OUT_DIR:=${BENCH_DIR}/predictions/scimilarity_native}"
: "${RAW_DIR:=${BENCH_DIR}/predictions_raw/scimilarity_native}"
: "${EMB_DIR:=${BENCH_DIR}/embeddings/scimilarity_native}"
: "${RESULTS_DIR:=${BENCH_DIR}/results}"
: "${MODELS_DIR:=${BENCH_DIR}/models}"
: "${MODEL_DIR:=${MODELS_DIR}/scimilarity/model_v1.1}"
: "${CROSSWALK:=${BENCH_DIR}/mappings/scsimilarity_clname_to_clid.csv}"
: "${LEVEL:=native}"
: "${STAGE:=all}"
: "${EMBED_BLOCK:=10000}"
: "${GPU_BATCH:=10000}"          # official get_embeddings buffer_size default
: "${KNN_BATCH:=50000}"
: "${KNN_K:=50}"
: "${KNN_EF:=100}"
: "${INCLUDE_ERY_PL:=0}"
: "${SKIP_EXISTING:=0}"
: "${SMOKE:=0}"
: "${FIRST_N:=}"
: "${PYTHON:=${BENCH_DIR}/.venv_scimilarity/bin/python}"
: "${CUDA_VISIBLE_DEVICES:=0}"

export CUDA_VISIBLE_DEVICES
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
fail() { echo "[FAIL] $*" >&2; exit 1; }

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --dataset-manifest) DATASET_MANIFEST="$2"; shift 2 ;;
            --test17-dir) TEST17_DIR="$2"; shift 2 ;;
            --out-dir) OUT_DIR="$2"; shift 2 ;;
            --raw-dir) RAW_DIR="$2"; shift 2 ;;
            --emb-dir) EMB_DIR="$2"; shift 2 ;;
            --results-dir) RESULTS_DIR="$2"; shift 2 ;;
            --models-dir) MODELS_DIR="$2"; shift 2 ;;
            --model-dir) MODEL_DIR="$2"; shift 2 ;;
            --crosswalk) CROSSWALK="$2"; shift 2 ;;
            --level) LEVEL="$2"; shift 2 ;;
            --stage) STAGE="$2"; shift 2 ;;
            --embed-block) EMBED_BLOCK="$2"; shift 2 ;;
            --gpu-batch) GPU_BATCH="$2"; shift 2 ;;
            --knn-batch) KNN_BATCH="$2"; shift 2 ;;
            --include-ery-pl) INCLUDE_ERY_PL=1; shift ;;
            --skip-existing) SKIP_EXISTING=1; shift ;;
            --smoke) SMOKE=1; shift ;;
            -h|--help) sed -n '2,30p' "${BASH_SOURCE[0]}"; exit 0 ;;
            *) fail "unknown argument: $1" ;;
        esac
    done
}

preflight() {
    [[ -f "${DATASET_MANIFEST}" ]] || fail "manifest not found: ${DATASET_MANIFEST}"
    [[ -x "${PYTHON}" ]] || fail "scimilarity python missing: ${PYTHON}; run setup_scimilarity_env.sh"
    [[ -f "${CROSSWALK}" ]] || fail "crosswalk missing: ${CROSSWALK}"
    [[ -f "${MODELS_DIR}/cl.obo" ]] || fail "pinned CL ontology missing"
    for file in encoder.ckpt gene_order.tsv layer_sizes.json label_ints.csv \
                annotation/labelled_kNN.bin annotation/reference_labels.tsv; do
        [[ -f "${MODEL_DIR}/${file}" ]] || fail "missing model artifact: ${MODEL_DIR}/${file}"
    done
    "${PYTHON}" -c "import anndata, scanpy, sklearn, pandas, numpy, networkx, scipy, pyarrow, hnswlib, torch, scimilarity" \
        || fail "SCimilarity environment dependency check failed"
    if [[ "${STAGE}" == "all" || "${STAGE}" == "embed" ]]; then
        command -v nvidia-smi &>/dev/null || fail "nvidia-smi not found"
        log "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tr '\n' ';')"
        CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" "${PYTHON}" - <<'PY' || exit 1
import torch
print("torch", torch.__version__, "CUDA available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "No CUDA device available to .venv_scimilarity"
x = torch.randn(512, 256, device="cuda")
_ = (x @ x.T).cpu()
print("GPU matmul smoke passed")
PY
        free_gb=$(free -g | awk '/^Mem:/{print $7}')
        log "host RAM available: ~${free_gb} GiB; annotation runs sequentially"
    fi
    avail_kb=$(df -k "${BENCH_DIR}" | awk 'NR==2{print $4}')
    log "disk available: $((avail_kb / 1024 / 1024)) GiB"
    [[ "${avail_kb}" -gt $((20 * 1024 * 1024)) ]] || fail "less than 20 GiB free"

    local missing=0
    while IFS=, read -r ds _; do
        [[ "${ds}" == "dataset_id" ]] && continue
        [[ -f "${TEST17_DIR}/${ds}.h5ad" ]] || { log "[missing] ${ds}.h5ad"; missing=1; }
    done < "${DATASET_MANIFEST}"
    [[ "${missing}" -eq 0 ]] || fail "one or more fair-11 h5ads are missing"
    mkdir -p "${OUT_DIR}" "${RAW_DIR}" "${EMB_DIR}" "${RESULTS_DIR}"

    H5AD_COL=$(awk -F',' 'NR==1{for(i=1;i<=NF;i++) if($i=="h5ad_path"){print i; exit}}' "${DATASET_MANIFEST}")
    [[ -n "${H5AD_COL}" ]] || fail "manifest has no h5ad_path column"
    export H5AD_COL
}

run_one() {
    local dataset_id="$1" h5ad_path="$2"
    local args=(
        --dataset-id "${dataset_id}" --h5ad "${h5ad_path}"
        --level "${LEVEL}" --stage "${STAGE}"
        --test17-dir "${TEST17_DIR}" --out-dir "${OUT_DIR}"
        --results-dir "${RESULTS_DIR}" --emb-dir "${EMB_DIR}" --raw-dir "${RAW_DIR}"
        --models-dir "${MODELS_DIR}" --model-dir "${MODEL_DIR}" --crosswalk "${CROSSWALK}"
        --embed-block "${EMBED_BLOCK}" --gpu-batch "${GPU_BATCH}"
        --knn-batch "${KNN_BATCH}" --k "${KNN_K}" --ef "${KNN_EF}"
    )
    [[ "${INCLUDE_ERY_PL}" == "1" ]] && args+=(--include-ery-pl)
    [[ "${SKIP_EXISTING}" == "1" ]] && args+=(--skip-existing)
    "${PYTHON}" "${SCRIPT_DIR}/run_scimilarity.py" "${args[@]}"
}

main() {
    parse_args "$@"
    if [[ "${SMOKE}" == "1" ]]; then
        : "${FIRST_N:=2}"
        OUT_DIR="${BENCH_DIR}/predictions/scimilarity_native_smoke"
        RAW_DIR="${BENCH_DIR}/predictions_raw/scimilarity_native_smoke"
        EMB_DIR="${BENCH_DIR}/embeddings/scimilarity_native_smoke"
        RESULTS_DIR="${BENCH_DIR}/results_scimilarity_smoke"
    fi
    log "=== SCimilarity native FAIR-11 benchmark (official weighted 50-NN) ==="
    log "manifest=${DATASET_MANIFEST}; level=${LEVEL}; stage=${STAGE}"
    log "embed_block=${EMBED_BLOCK}; buffer_size=${GPU_BATCH}; knn_batch=${KNN_BATCH}; k=${KNN_K}; ef=${KNN_EF}"
    log "out=${OUT_DIR}; results=${RESULTS_DIR}; smoke=${SMOKE}; first_n=${FIRST_N:--}"
    LOCKDIR="${BENCH_DIR}/.scimilarity.lock"
    if ! mkdir "${LOCKDIR}" 2>/dev/null; then
        fail "another SCimilarity run holds ${LOCKDIR}; remove only if no process is active"
    fi
    trap 'rmdir "${LOCKDIR}" 2>/dev/null || true' EXIT
    preflight

    mapfile -t DATASETS < <(awk -F',' 'NR>1 {print $1}' "${DATASET_MANIFEST}")
    [[ "${#DATASETS[@]}" -eq 11 || -n "${FIRST_N}" ]] || fail "fair-11 manifest must contain exactly 11 datasets"
    if [[ -n "${FIRST_N}" ]]; then
        DATASETS=("${DATASETS[@]:0:${FIRST_N}}")
    fi
    log "datasets (${#DATASETS[@]}): ${DATASETS[*]}"

    local started elapsed
    started=$(date +%s)
    for ds in "${DATASETS[@]}"; do
        h5ad_row=$(awk -F',' -v d="${ds}" -v c="${H5AD_COL}" '$1==d {print $c}' "${DATASET_MANIFEST}")
        [[ "${h5ad_row}" = /* ]] || h5ad_row="${TEST17_DIR}/${h5ad_row}"
        run_one "${ds}" "${h5ad_row}" || log "[ERROR] ${ds} failed (continuing)"
        elapsed=$(( $(date +%s) - started ))
        log "[progress] elapsed=${elapsed}s"
    done

    "${PYTHON}" "${SCRIPT_DIR}/run_scimilarity.py" --aggregate-only --results-dir "${RESULTS_DIR}"

    log "--- post-flight validation ---"
    export FIRST_N
    DATASET_MANIFEST="${DATASET_MANIFEST}" OUT_DIR="${OUT_DIR}" EMB_DIR="${EMB_DIR}" \
    RESULTS_DIR="${RESULTS_DIR}" LEVEL="${LEVEL}" "${PYTHON}" - <<'PY'
import os
from pathlib import Path
import numpy as np
import pandas as pd

out_dir = Path(os.environ["OUT_DIR"])
emb_dir = Path(os.environ["EMB_DIR"])
results_dir = Path(os.environ["RESULTS_DIR"])
datasets = [line.split(",")[0] for line in open(os.environ["DATASET_MANIFEST"]).read().splitlines()[1:] if line.strip()]
if os.environ.get("FIRST_N"):
    datasets = datasets[:int(os.environ["FIRST_N"])]
level = os.environ["LEVEL"]
levels = ["native", "native_immune"] if level == "both" else [level]
required = {
    "barcode", "dataset", "cell_index", "scimilarity_label", "pred_cl_id",
    "pred_cl_label", "confidence", "min_dist", "max_dist", "vs2nd_weighted",
    "nn1_idx", "nn1_dist", "nn1_label", "scimilarity_score", "qc_flag",
    "low_confidence", "outlier_score_lt_33", "gt_status", "true_cl_id", "true_cl_label",
}
missing = 0
for dataset in datasets:
    for lv in levels:
        path = out_dir / f"{dataset}_{lv}.parquet"
        if not path.exists():
            path = out_dir / f"{dataset}_{lv}.tsv.gz"
        if not path.exists():
            print(f"[FAIL] missing {dataset}/{lv}")
            missing += 1
            continue
        frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, sep="\t")
        assert not required - set(frame.columns), f"{dataset}/{lv}: schema mismatch"
        assert frame.qc_flag.isin(["ok", "unmapped"]).all(), f"{dataset}/{lv}: qc_flag"
        assert np.array_equal(frame.cell_index.to_numpy(), np.arange(len(frame))), f"{dataset}: cell order"
        embedding = np.load(emb_dir / f"{dataset}.npy", mmap_mode="r")
        assert embedding.shape == (len(frame), 128), f"{dataset}: embedding shape {embedding.shape}"
        print(f"[OK] {dataset}/{lv}: {len(frame)} cells; embeddings={embedding.shape}")
metrics_path = results_dir / "metrics_per_dataset.tsv"
assert metrics_path.exists(), f"missing {metrics_path}"
metrics = pd.read_csv(metrics_path, sep="\t")
metrics = metrics[metrics.method == "scimilarity_native"]
assert set(metrics.dataset) >= set(datasets), f"missing metric datasets: {set(datasets) - set(metrics.dataset)}"
assert set(metrics.level) >= set(levels), "missing metric levels"
assert "primary" in set(metrics.subset), "missing primary subset"
assert metrics.full_cl_hF1.notna().all(), "full-CL audit missing"
print(metrics.groupby(["level", "subset"])[["flat_accuracy", "flat_macro_f1", "hF1", "full_cl_hF1", "hR", "hP", "n_unmapped", "runtime_s"]].mean(numeric_only=True).round(4).to_string())
assert missing == 0, f"{missing} prediction files missing"
print("=== FAIR-11 POST-FLIGHT CHECKS PASSED ===")
PY
    log "Benchmark complete: ${OUT_DIR}; ${RESULTS_DIR}/metrics_per_dataset.tsv"
}

main "$@"
