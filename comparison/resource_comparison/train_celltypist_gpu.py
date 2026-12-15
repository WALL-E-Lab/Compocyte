#!/usr/bin/env python3
"""Benchmark GPU CellTypist training/inference time and memory.

Usage:
    python train_celltypist_gpu.py --subset oelen_e1_500k

CellTypist's GPU support relies on two RAPIDS packages:
  * `cuml`            - trains the logistic-regression classifier on the GPU
  * `rapids_singlecell` - runs the over-clustering step of majority voting on
                          the GPU (optional; without it CellTypist falls back
                          to scanpy's CPU neighbour graph, and only the
                          over-clustering is affected)

Fairness note (QN iterations vs epochs): ``max_iter`` counts cuml-QN
(L-BFGS) full-batch outer iterations on a convex single-layer softmax, NOT
mini-batch SGD epochs.  Each outer iteration performs >=1 full data pass
(gradient + line-search evals), so ``max_iter=100`` delivers >=100 full data
passes with no early stopping (``tol=0.0`` forces the full budget; the C++
solver emits ``max iterations reached``).  VAE methods report 100 mini-batch
epochs = tens of thousands of first-order steps.  Same 100-iteration budget
in each method's native API; wall-time differs because the algorithms differ.
Per-run evidence (``solver_fit_s``, ``solver_hit_max_iter``,
``train_nnz_per_cell``, ``n_classes``) is recorded in the JSON so the ~5s
timings are auditable instead of relying on the log file.


Both live in the dedicated `ct-gpu` conda environment, because the `scrna`
environment's scientific stack is pip-installed and its torch pins
nvidia-*-cu12==12.8 -- adding conda's RAPIDS packages there would downgrade
torch's CUDA libraries and break scANVI / scPoli / treeArches.
See `setup_celltypist_gpu_env.sh` for the exact creation commands.

Run this script with the `ct-gpu` environment, e.g.:
    conda run -n ct-gpu python train_celltypist_gpu.py --subset oelen_e1_500k
"""
import argparse
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import time

import celltypist
import importlib as _importlib
import numpy as np
import scanpy as sc

_ct_train_module = _importlib.import_module("celltypist.train")

from shared import PeakMemorySampler, load_subset, write_json

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results", "gpu")


def _patch_celltypist_gpu_overcluster():
    """Work around a celltypist 1.7.1 bug in the GPU majority-voting path.

    ``Classifier._construct_neighbor_graph`` moves the AnnData to the GPU and
    then calls *scanpy's* ``sc.pp.filter_genes`` on the GPU-backed object:

        if use_GPU:
            fsc.get.anndata_to_GPU(adata)     # X becomes a cupy array
        if 'highly_variable' not in adata.var:
            sc.pp.filter_genes(adata, min_cells=5)   # <-- scanpy on GPU data
            fsc.pp.highly_variable_genes(adata, n_top_genes=min([2500, adata.n_vars]))

    which raises::

        TypeError: Implicit conversion to a NumPy array is not allowed.
        Please use `.get()` to construct a NumPy array explicitly.

    The fix is to run the cheap gene filtering / HVG selection on the CPU
    *before* the GPU transfer, using exactly the same scanpy calls the CPU
    code path uses (so the CPU and GPU runs stay numerically comparable), and
    then let rapids-singlecell do the expensive part -- scaling, PCA, the KNN
    graph and Leiden -- on the GPU.
    """
    from celltypist.classifier import Classifier

    original = Classifier._construct_neighbor_graph

    def patched(adata, use_GPU=False):
        if (
            use_GPU
            and "highly_variable" not in adata.var
            and getattr(adata, "raw", None) is None
        ):
            sc.pp.filter_genes(adata, min_cells=5)
            sc.pp.highly_variable_genes(
                adata, n_top_genes=min([2500, adata.n_vars])
            )
        return original(adata, use_GPU)

    Classifier._construct_neighbor_graph = staticmethod(patched)


def _install_solver_timer():
    """Monkeypatch-timer around celltypist's cuml QN call (no numerical change).

    Returns a dict that will hold ``solver_fit_s`` after training.  Separates
    the actual GPU solve from in-window CPU prep (StandardScaler, clipping,
    H2D copy) so ``train_s = prep_s + solver_fit_s`` is auditable.
    """
    state = {"solver_fit_s": None}
    original = _ct_train_module._cuLRClassifier

    def timed(indata, labels, C, solver, max_iter, **kwargs):
        t0 = time.perf_counter()
        try:
            return original(indata, labels, C, solver, max_iter, **kwargs)
        finally:
            state["solver_fit_s"] = time.perf_counter() - t0

    _ct_train_module._cuLRClassifier = timed
    return state


@contextlib.contextmanager
def _capture_fd_stdio():
    """Capture C++ (spdlog) output at fd level.

    cuml's ``[W] L-BFGS: max iterations reached`` is emitted from C++ and is
    invisible to ``contextlib.redirect_stderr``; empirically it lands on fd 1
    (stdout), so both fd 1 and fd 2 are redirected to a temp file for the
    duration of the training call.
    """
    tmp = tempfile.TemporaryFile(mode="w+")
    try:
        stdout_fd = sys.stdout.fileno()
        stderr_fd = sys.stderr.fileno()
        saved_out = os.dup(stdout_fd)
        saved_err = os.dup(stderr_fd)
        try:
            os.dup2(tmp.fileno(), stdout_fd)
            os.dup2(tmp.fileno(), stderr_fd)
            yield tmp
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved_out, stdout_fd)
            os.dup2(saved_err, stderr_fd)
            os.close(saved_out)
            os.close(saved_err)
    finally:
        tmp.seek(0)


def _train_nnz(adata):
    """Return number of stored (non-zero) entries of the HVG-filtered matrix."""
    X = adata.X
    if hasattr(X, "indptr"):
        return int(X.indptr[-1])
    if hasattr(X, "nnz"):
        return int(X.nnz)
    return int(np.count_nonzero(X))


def _require_gpu_deps():
    """Check the RAPIDS packages CellTypist needs for GPU execution.

    ``cuml`` is mandatory: ``celltypist.train(..., use_GPU=True)`` returns
    None when it is missing, which would crash the run later on.

    ``rapids_singlecell`` is optional: it only accelerates the
    over-clustering step of majority voting.  Without it CellTypist falls back
    to scanpy's CPU neighbour graph, and the logistic-regression training is
    still performed on the GPU.
    """
    if importlib.util.find_spec("cuml") is None:
        raise RuntimeError(
            "CellTypist GPU benchmark requires the RAPIDS package 'cuml', "
            "which is not installed in this environment.\n"
            "Create the dedicated 'ct-gpu' environment, for example:\n"
            "    conda create -n ct-gpu -y -c rapidsai -c nvidia -c conda-forge "
            "cuml=24.08 cudf=24.08 cugraph=24.08 'cupy>=12.0' rmm=24.08 "
            "python=3.10 cuda-version=12.5 'nccl>=2.9.9,<3.0a0' "
            "'nvtx>=0.2.1,<0.3' scanpy=1.10.3 anndata=0.10.8 numpy=1.26.4 "
            "scipy=1.13.1 scikit-learn=1.6.1 natsort scikit-misc statsmodels "
            "scikit-image h5py loompy pyyaml requests tqdm matplotlib "
            "python-igraph leidenalg openpyxl click pip\n"
            "    conda run -n ct-gpu pip install --no-deps celltypist==1.7.1 "
            "rapids-singlecell==0.10.10"
        )
    if importlib.util.find_spec("rapids_singlecell") is None:
        print(
            "WARNING: 'rapids_singlecell' is not installed. The logistic "
            "regression will still be trained on the GPU, but the "
            "over-clustering used by majority voting falls back to CPU.",
            file=sys.stderr,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", required=True)
    ap.add_argument("--out-dir", default=RESULTS_DIR)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--fold", type=int, default=None,
                    help="5-fold CV fold index (0-4). Default: single random split.")
    ap.add_argument("--n-top-genes", type=int, default=5000,
                    help="Number of HVGs to retain (default 5000).")
    ap.add_argument("--max-iter", type=int, default=100,
                    help="cuml-QN outer iterations (full-batch passes, default 100).")
    ap.add_argument("--verbose-solver", action="store_true",
                    help="Diagnostic only: pass verbose=True to cuml to log "
                         "line-search counts. Off by default (changes log volume, "
                         "not numerics).")
    args = ap.parse_args()

    _require_gpu_deps()
    _patch_celltypist_gpu_overcluster()

    os.makedirs(args.out_dir, exist_ok=True)
    train, test = load_subset(args.subset, seed=args.seed, test_size=args.test_size, fold=args.fold)

    train.obs["label"] = train.obs["annotation"].astype(str)
    test.obs["label"] = test.obs["annotation"].astype(str)

    sc.pp.highly_variable_genes(train, inplace=True, flavor="seurat_v3", n_top_genes=args.n_top_genes)
    train = train[:, train.var["highly_variable"]].copy()
    # Same HVG set for the test split
    test = test[:, train.var_names].copy()

    sc.pp.normalize_total(train, target_sum=10000)
    sc.pp.log1p(train)
    sc.pp.normalize_total(test, target_sum=10000)
    sc.pp.log1p(test)

    # Training phase — pure-GPU logistic regression (cuml QN) on the full
    # HVG set.  feature_selection=False is required: with True, celltypist
    # runs a first sklearn SGD pass on CPU and only the second small-gene
    # pass on GPU.  max_iter counts QN outer iterations (>=1 full data pass
    # each); tol=0.0 disables QN tolerance convergence so the full budget
    # runs without early stopping.
    solver_state = _install_solver_timer()
    train_sampler = PeakMemorySampler(gpu=True)
    train_sampler.start()
    t0 = time.perf_counter()
    with _capture_fd_stdio() as err_cap:
        model = celltypist.train(
            train,
            labels="label",
            feature_selection=False,
            with_mean=False,
            use_GPU=True,
            max_iter=args.max_iter,
            tol=0.0,
            verbose=True if args.verbose_solver else False,
        )
    solver_log = err_cap.read()
    if model is None:
        raise RuntimeError("celltypist.train returned None; cuml may not be usable.")
    t1 = time.perf_counter()
    train_peak = train_sampler.stop()
    gpu_train_peak = train_sampler.gpu_peak_bytes

    train_s = t1 - t0
    solver_fit_s = solver_state["solver_fit_s"]
    prep_s = train_s - solver_fit_s if solver_fit_s is not None else None
    solver_hit_max_iter = "max iterations reached" in solver_log.lower()
    # Keep only the tail so the JSON stays small; full proof lives in nohup log.
    solver_log_excerpt = "\n".join(solver_log.strip().splitlines()[-4:])
    train_nnz = _train_nnz(train)
    n_classes = int(len(np.unique(train.obs["label"].values)))

    # Inference phase
    # celltypist 1.7.1 + scipy 1.13.1 produces a COO matrix from sparse arithmetic,
    # which does not support item assignment. Passing a dense AnnData works around this.
    test_dense = sc.AnnData(
        X=test.X.toarray() if hasattr(test.X, "toarray") else np.asarray(test.X),
        obs=test.obs.copy(),
        var=test.var.copy(),
    )
    inf_sampler = PeakMemorySampler(gpu=True)
    inf_sampler.start()
    t2 = time.perf_counter()
    predictions = celltypist.annotate(
        test_dense, model=model, majority_voting=True, use_GPU=True
    )
    t3 = time.perf_counter()
    inference_peak = inf_sampler.stop()
    gpu_inf_peak = inf_sampler.gpu_peak_bytes

    result = {
        "method": "CellTypist",
        "subset": args.subset,
        "fold": args.fold,
        "n_train": int(train.n_obs),
        "n_test": int(test.n_obs),
        "n_genes": int(train.n_vars),
        "n_top_genes": args.n_top_genes,
        "n_classes": n_classes,
        "train_nnz": train_nnz,
        "train_nnz_per_cell": float(train_nnz) / float(train.n_obs),
        "device_used": "cuda",
        "iteration_type": "qn_full_batch_outer_iterations",
        "max_iter": int(args.max_iter),
        "min_data_passes": int(args.max_iter),
        "budget_note": "max_iter counts cuml-QN full-batch outer iterations "
                       "(>=1 full data pass each), not mini-batch SGD epochs; "
                       "tol=0.0 forces the full budget with no early stopping.",
        "tol": 0.0,
        "feature_selection": False,
        "solver": "qn",
        "solver_fit_s": float(solver_fit_s) if solver_fit_s is not None else None,
        "prep_s": float(prep_s) if prep_s is not None else None,
        "solver_hit_max_iter": bool(solver_hit_max_iter),
        "solver_log_excerpt": solver_log_excerpt,
        "train_s": t1 - t0,
        "inference_s": t3 - t2,
        "rss_train_peak_bytes": int(train_peak),
        "rss_inference_peak_bytes": int(inference_peak),
        "rss_total_peak_bytes": int(max(train_peak, inference_peak)),
        "gpu_train_peak_bytes": int(gpu_train_peak),
        "gpu_inference_peak_bytes": int(gpu_inf_peak),
        "gpu_peak_bytes": int(max(gpu_train_peak, gpu_inf_peak)),
        "gpu_peak_mb": float(max(gpu_train_peak, gpu_inf_peak) / 1024 ** 2),
    }
    path = write_json(result, args.out_dir)
    print(json.dumps(result, indent=2))
    print("Saved:", path)


if __name__ == "__main__":
    sys.exit(main())
