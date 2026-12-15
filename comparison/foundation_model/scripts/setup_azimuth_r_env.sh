#!/usr/bin/env bash
# One-shot environment setup for the Azimuth PBMC (pbmcref) baseline.
#
#   bash scripts/setup_azimuth_r_env.sh
#
# Installs the R stack (Azimuth 0.5.1 + SeuratData + deps) into $R_LIBS_USER
# (default ~/Rlib; the system site-library is root-owned), pre-downloads the
# pbmcref reference (~75 MB, cached as pbmcref.SeuratData), and dumps the
# reference annotation vocabulary used by the crosswalk coverage gate:
#   models/azimuth/pbmcref_reference_labels.tsv
#   models/azimuth/pbmcref_reference_provenance.json
#
# Python side needs no new packages: the existing .venv_scfm (anndata/scipy/
# pandas/sklearn/networkx) is sufficient — RunAzimuth runs in R.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

: "${RSCRIPT:=Rscript}"
: "${R_LIBS_USER:=${HOME}/Rlib}"
export R_LIBS_USER

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

command -v "${RSCRIPT}" &>/dev/null || { echo "[FAIL] Rscript not found" >&2; exit 1; }
log "R: $(${RSCRIPT} --version | head -1)"
log "R_LIBS_USER=${R_LIBS_USER}"

log "installing R packages (idempotent) ..."
"${RSCRIPT}" "${SCRIPT_DIR}/install_azimuth_r_packages.R"

REF_LABELS="${BENCH_DIR}/models/azimuth/pbmcref_reference_labels.tsv"
REF_PROV="${BENCH_DIR}/models/azimuth/pbmcref_reference_provenance.json"
if [[ ! -f "${REF_LABELS}" ]]; then
  log "dumping pbmcref reference vocabulary ..."
  mkdir -p "${BENCH_DIR}/models/azimuth"
  "${RSCRIPT}" "${SCRIPT_DIR}/run_azimuth_pbmcref.R" \
    --dump-reference-labels "${REF_LABELS}" \
    --provenance "${REF_PROV}"
fi

if [[ -f "${BENCH_DIR}/mappings/azimuth_pbmc_L2_to_cl.csv" ]]; then
  log "crosswalk coverage gate ..."
  "${BENCH_DIR}/.venv_scfm/bin/python" "${SCRIPT_DIR}/build_azimuth_pbmc_crosswalk.py" \
    --check-labels "${REF_LABELS}"
fi

log "=== Azimuth PBMC R environment ready ==="
