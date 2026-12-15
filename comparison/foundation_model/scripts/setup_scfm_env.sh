#!/usr/bin/env bash
# Create the "scfm" Python environment for the pretrained-model benchmark.
#
# This environment is intended to host *all* out-of-box methods:
#   - Azimuth Pan-human (panhumanpy)
#   - SCimilarity (scimilarity)
#   - CellTypist Immune (celltypist)
#   - Azimuth PBMC / Seurat (R; installed separately)
#
# Python version note:
#   panhumanpy 1.0.0 pins tensorflow==2.17, which supports Python 3.9-3.12.
#   We therefore build the venv from a Python 3.12 interpreter when available.
#
# Usage:
#   bash scripts/setup_scfm_env.sh
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${BENCH_DIR}/.venv_scfm"

# ---------------------------------------------------------------------------
# Choose a Python 3.12 interpreter
# ---------------------------------------------------------------------------
find_python312() {
    for cmd in \
        /home/ritwik24222/miniconda3/envs/compo/bin/python \
        /home/ritwik24222/miniconda3/envs/scrna/bin/python \
        python3.12 \
        python3
    do
        if command -v "${cmd}" &>/dev/null; then
            local ver
            ver="$(${cmd} --version 2>&1 | awk '{print $2}')"
            if [[ "${ver}" == 3.12.* ]]; then
                echo "${cmd}"
                return 0
            fi
        fi
    done
    echo "ERROR: no Python 3.12 interpreter found. panhumanpy 1.0.0 requires Python 3.9-3.12." >&2
    return 1
}

PYTHON_BASE="$(find_python312)"
echo "Using base interpreter: ${PYTHON_BASE}"

# ---------------------------------------------------------------------------
# Create venv
# ---------------------------------------------------------------------------
if [[ -d "${VENV_DIR}" ]]; then
    echo "Existing scfm venv found at ${VENV_DIR}; reusing."
else
    echo "Creating scfm venv at ${VENV_DIR}..."
    "${PYTHON_BASE}" -m venv "${VENV_DIR}"
fi

PYTHON="${VENV_DIR}/bin/python"
"${PYTHON}" -m pip install --upgrade pip

# ---------------------------------------------------------------------------
# Core Python stack (kept aligned with pyproject.toml where possible)
# ---------------------------------------------------------------------------
echo "Installing core Python dependencies..."
"${PYTHON}" -m pip install \
    anndata==0.12.11 \
    scanpy==1.12.1 \
    scikit-learn==1.8.0 \
    pandas \
    numpy \
    networkx \
    requests \
    scipy

# ---------------------------------------------------------------------------
# Out-of-box pretrained-model packages
# ---------------------------------------------------------------------------
echo "Installing pretrained-model packages..."
"${PYTHON}" -m pip install \
    panhumanpy==1.0.0 \
    celltypist \
    scimilarity==0.4.1

# ---------------------------------------------------------------------------
# Parquet I/O (pin to a version compatible with tensorflow's numpy 1.26 pin)
# ---------------------------------------------------------------------------
echo "Installing pyarrow..."
"${PYTHON}" -m pip install "pyarrow>=14,<16"

# ---------------------------------------------------------------------------
# Verify
# ---------------------------------------------------------------------------
echo ""
echo "Verifying key imports..."
"${PYTHON}" - <<'PY'
import sys
mods = ["anndata", "scanpy", "sklearn", "pandas", "numpy", "networkx", "requests", "scipy", "pyarrow"]
for m in mods:
    __import__(m)
    print(f"  {m}: OK")
try:
    from panhumanpy import AzimuthNN
    print("  panhumanpy: OK")
except Exception as e:
    print(f"  panhumanpy: FAIL ({e})")
try:
    import celltypist
    print("  celltypist: OK")
except Exception as e:
    print(f"  celltypist: FAIL ({e})")
try:
    import scimilarity
    print("  scimilarity: OK")
except Exception as e:
    print(f"  scimilarity: FAIL ({e})")
PY

echo ""
echo "scfm environment ready at ${VENV_DIR}"
echo "Activate with: source ${VENV_DIR}/bin/activate"
