#!/usr/bin/env bash
# Dedicated SCimilarity Python environment (isolated from .venv_scfm).
#
# Why a separate env: the shared .venv_scfm currently cannot import torch
# (libtorch_cuda.so: undefined symbol: ncclCommResume from a cu12/cu13 NCCL
# file collision, plus a torch-cu13 build on a CUDA-12.0/driver-525 host).
# Repairing torch inside .venv_scfm risks breaking the completed Pan-human
# (tensorflow) benchmark, so SCimilarity gets its own venv:
#   comparison/foundation_model/.venv_scimilarity
#
# Torch choice: a CUDA-11.8 build (e.g. torch 2.4.1+cu118) works with the
# RTX A6000 (Ampere) on driver 525 / CUDA 12.0, whereas the current
# torch-2.15-cu13 build does not import. SCimilarity needs torch only for
# the encoder forward pass (hnswlib kNN itself is CPU).
#
# Usage:
#   bash scripts/setup_scimilarity_env.sh
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${BENCH_DIR}/.venv_scimilarity"

find_python312() {
    for cmd in \
        /home/ritwik24222/miniconda3/envs/compo/bin/python \
        /home/ritwik24222/miniconda3/envs/scrna/bin/python \
        python3.12 \
        python3
    do
        if command -v "${cmd}" &>/dev/null; then
            local ver
            ver="$("${cmd}" --version 2>&1 | awk '{print $2}')"
            if [[ "${ver}" == 3.12.* ]]; then
                echo "${cmd}"
                return 0
            fi
        fi
    done
    echo "ERROR: no Python 3.12 interpreter found." >&2
    return 1
}

PYTHON_BASE="$(find_python312)"
echo "Using base interpreter: ${PYTHON_BASE}"

if [[ ! -d "${VENV_DIR}" ]]; then
    echo "Creating scimilarity venv at ${VENV_DIR} ..."
    "${PYTHON_BASE}" -m venv "${VENV_DIR}"
else
    echo "Reusing existing venv at ${VENV_DIR}"
fi

PYTHON="${VENV_DIR}/bin/python"
"${PYTHON}" -m pip install --upgrade pip

echo "Installing core scientific stack (pinned for scimilarity==0.4.1) ..."
"${PYTHON}" -m pip install \
    "numpy==1.26.4" \
    "scipy==1.13.1" \
    "pandas>=2.0,<2.3" \
    "anndata==0.12.11" \
    "scanpy==1.11.5" \
    "scikit-learn==1.6.0" \
    "networkx==3.4.2" \
    "requests" \
    "tqdm" \
    "pyarrow==15.0.2" \
    "hnswlib==0.8.0" \
    "zarr==2.18.7"

echo "Installing driver-compatible torch (cu118) BEFORE scimilarity ..."
"${PYTHON}" -m pip install \
    "torch==2.4.1+cu118" \
    --index-url https://download.pytorch.org/whl/cu118

echo "Installing scimilarity and a torch-compatible Lightning stack ..."
# Pin Lightning so pip cannot silently replace cu118 with a newer CUDA build.
"${PYTHON}" -m pip install \
    "pytorch-lightning==2.4.0" \
    "torchmetrics==1.4.3" \
    "scimilarity==0.4.1"

echo ""
echo "Verifying key imports ..."
"${PYTHON}" - <<'PY'
import importlib
for m in ["anndata", "scanpy", "sklearn", "pandas", "numpy",
          "networkx", "scipy", "pyarrow", "hnswlib", "tqdm",
          "torch", "scimilarity"]:
    mod = importlib.import_module(m)
    ver = getattr(mod, "__version__", "?")
    print(f"  {m}: OK ({ver})")
PY

echo ""
echo "Verifying torch CUDA on the A6000 ..."
"${PYTHON}" - <<'PY'
import torch
print(f"  torch {torch.__version__}, cuda_available={torch.cuda.is_available()}")
assert torch.cuda.is_available(), (
    "torch CUDA not available in .venv_scimilarity. "
    "Check nvidia-smi / driver before running the embed stage.")
x = torch.randn(512, 256, device="cuda")
y = (x @ x.T).float().cpu()
print(f"  GPU matmul smoke test OK: {tuple(y.shape)}")
PY

echo ""
echo "Checking dependency integrity and freezing the environment ..."
"${PYTHON}" -m pip check
mkdir -p "${BENCH_DIR}/models/scimilarity"
"${PYTHON}" -m pip freeze > "${BENCH_DIR}/models/scimilarity/ENVIRONMENT.lock.txt"

echo ""
echo "scimilarity environment ready at ${VENV_DIR}"
echo "Activate with: source ${VENV_DIR}/bin/activate"
