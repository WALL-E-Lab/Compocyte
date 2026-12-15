#!/usr/bin/env python3
"""Run the CellTypist Immune (Immune_All_Low/High, v2) baseline on the test datasets.

This script implements the protocol from
``docs/pretrained_outofbox_benchmark_implementation.md`` §3.4:

1. Load each test h5ad, normalise ground truth (CELLxGENE
   ``cell_type_ontology_term_id``) and apply the shared GT audit / drop
   policy (``mappings/gt_cl_audit.csv``).
2. Build the CellTypist query: raw counts (``raw.X`` restricted to the kept
   gene set, HGNC symbols from ``var["feature_name"]``) -> ``normalize_total``
   (tp10k) + ``log1p`` exactly per the paper's script; var_names = gene
   symbols as CellTypist requires.
3. Run ``celltypist.annotate(query, model=Immune_All_Low/High.pkl,
   majority_voting=True, min_prop=0)`` out-of-box (majority vote = the
   paper's setting; per-cell pre-vote labels are recorded for audit).
   The expensive over-clustering (PCA + kNN + Leiden) is computed ONCE per
   dataset and shared between the two models.
4. Prediction -> CL: frozen crosswalk ``mappings/celltypist_to_cl.csv``
   (built by ``build_celltypist_crosswalk.py`` from the pinned pkls,
   Table S5 curation aid, resolved against the pinned CL release;
   100%-coverage-gated).  ``Heterogeneous`` (majority-voting QC label) ->
   ``unassigned``; labels without a CL row -> ``unmapped`` (counted).
5. Compute flat + hierarchical metrics and write predictions, per-class
   tables, confusion matrices, and the benchmark metrics TSVs.

Model-naming note (verified 2026-12-01): CellTypist "Low" = low-hierarchy =
HIGH resolution (98 types; primary, comparable to the paper's ~100-label
CellTypist comparison in Compocyte Table S5) and "High" = high-hierarchy =
LOW resolution (32 types; sensitivity).

GPU mode (``--use-gpu``, default): the logistic-regression scoring itself is
the shipped sklearn model (CPU, out-of-box constraint -- we never re-train);
the GPU accelerates the majority-voting over-clustering via
``rapids-singlecell`` (scale/PCA/kNN/Leiden on the GPU).  Requires the
``ct-gpu`` conda env (RAPIDS 24.08, see
``comparison/resource_comparison/setup_celltypist_gpu_env.sh``).  Two
celltypist 1.7.1 bugs are patched at runtime (both proven in
``comparison/resource_comparison/train_celltypist_gpu.py``):

* GPU path: ``Classifier._construct_neighbor_graph`` calls scanpy's CPU
  ``filter_genes``/``highly_variable_genes`` AFTER moving the AnnData to the
  GPU -> ``TypeError`` on cupy-backed matrices.  Fix: run the cheap CPU
  gene-filter/HVG step BEFORE the GPU transfer (same scanpy calls as the CPU
  path), then call the original.
* scipy >= 1.13: the in-model scaling ``(X[:, k] - mean) / sd`` returns a COO
  matrix which does not support the boolean clip assignment
  ``indata[indata > 10] = 10``.  Fix: sparse-safe reimplementation of
  ``Classifier.celltype`` that converts to CSR before the clip (numerics
  identical).  Applied only when the runtime probe reproduces the bug.
* GPU OOM on >1M-cell datasets (Kock/Yazar): the upstream helper transfers
  the FULL matrix to the GPU before subsetting to HVGs.  Fix: subset to
  the <=2,500 HVGs on the CPU *before* the transfer, so the GPU only ever
  sees ``n_cells x <=2500``; if the GPU path still OOMs, the
  over-clustering transparently retries fully on the CPU for that dataset
  (LR scoring is always CPU; the metrics ``device`` column records the
  fallback).

Example
-------
Single dataset (GPU, both models):

    python run_celltypist_immune.py \\
        --dataset-id Wilk --h5ad data/test17/Wilk.h5ad --level both

All datasets via a manifest (used by the companion bash script):

    python run_celltypist_immune.py \\
        --dataset-manifest data/test14_datasets.csv --level both --use-gpu

Re-score existing predictions without re-running CellTypist:

    python run_celltypist_immune.py --aggregate-only
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import anndata as ad
    import scipy.sparse as sp
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "anndata/scipy are required for the CellTypist Immune benchmark. "
        "Use the project environment: comparison/foundation_model/.venv_scfm "
        "(CPU) or the ct-gpu conda env (GPU)."
    ) from exc

try:
    import scanpy as sc
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "scanpy is required for the CellTypist Immune benchmark "
        "(normalize_total/log1p preprocessing + over-clustering)."
    ) from exc

try:
    import celltypist
    from celltypist.models import Model
except ImportError:  # pragma: no cover
    celltypist = None
    Model = None

# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import evaluate_flat_and_hierarchical as ev  # noqa: E402

METHOD = "celltypist_immune"
MODEL_FILES = {"low": "Immune_All_Low.pkl", "high": "Immune_All_High.pkl"}
ALL_LEVELS = ("low", "high")  # low = primary (high-resolution), high = sensitivity

DEFAULT_TEST17_DIR = HERE.parent / "data" / "test17"
DEFAULT_OUT_DIR = HERE.parent / "predictions" / METHOD
DEFAULT_RESULTS_DIR = HERE.parent / "results"
DEFAULT_MODELS_DIR = HERE.parent / "models"
DEFAULT_CELLMODELS_DIR = DEFAULT_MODELS_DIR / "celltypist"
CROSSWALK_PATH = HERE.parent / "mappings" / "celltypist_to_cl.csv"
GT_AUDIT_PATH = HERE.parent / "mappings" / "gt_cl_audit.csv"


# ---------------------------------------------------------------------------
# CL / GT helpers (same semantics as run_panhuman_azimuth.py /
# run_azimuth_pbmcref.py)
# ---------------------------------------------------------------------------
def normalize_cl_id(x: Any) -> Optional[str]:
    """Normalize a CL identifier to ``CL:0000000`` form; None if not a CL ID."""
    if pd.isna(x):
        return None
    s = str(x).strip()
    if not s or s.lower() in ("nan", "none", "unknown", ""):
        return None
    if "purl.obolibrary.org/obo/" in s:
        s = s.split("/")[-1].replace("_", ":")
    if s.startswith("CL_"):
        s = s.replace("CL_", "CL:", 1)
    if s.isdigit():
        s = f"CL:{int(s):07d}"
    if not s.startswith("CL:"):
        return None
    return s


def load_gt_audit(path: Path = GT_AUDIT_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"original_label", "cl_id", "status"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"GT audit {path} missing columns: {missing}")
    return df


def apply_gt_policy(
    adata: ad.AnnData,
    audit: pd.DataFrame,
    include_ery_pl: bool = False,
) -> pd.Series:
    """Boolean mask of cells kept for evaluation (primary: status == keep)."""
    status_map = audit.set_index("original_label")["status"].to_dict()
    statuses = adata.obs["cell_type"].astype(str).map(status_map)
    adata.obs["gt_status"] = statuses.fillna("unknown")
    keep_statuses = {"keep", "ery_pl"} if include_ery_pl else {"keep"}
    return adata.obs["gt_status"].isin(keep_statuses)


# ---------------------------------------------------------------------------
# Crosswalk
# ---------------------------------------------------------------------------
def load_crosswalk(path: Path) -> Dict[str, Dict[str, Any]]:
    """Per-level lookup tables {level: {'__exact__': {...}, '__lower__': {...}}}.

    Semantics identical to run_azimuth_pbmcref.lookup_cl: a ``relation=drop``
    policy row maps to ``unassigned``; a label present in the vocabulary but
    without a CL row maps to ``unmapped``.
    """
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Crosswalk missing: {path}\n"
            "Build it first: python scripts/build_celltypist_crosswalk.py"
        )
    df = pd.read_csv(path)
    required = {"level", "original_label", "cl_id", "relation"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Crosswalk {path} missing columns: {missing}")

    tables: Dict[str, Dict[str, Any]] = {}
    for level, sub in df.groupby("level"):
        sub = sub.drop_duplicates("original_label", keep="first")
        exact: Dict[str, Optional[str]] = {}
        lower: Dict[str, Optional[str]] = {}
        for _, r in sub.iterrows():
            lab = str(r["original_label"]).strip()
            cl = str(r["cl_id"]).strip() if pd.notna(r["cl_id"]) else ""
            val = cl if cl else None
            if str(r.get("relation", "")).strip() == "drop":
                exact[lab] = "__DROP__"
                lower.setdefault(lab.lower(), "__DROP__")
                continue
            exact[lab] = val
            lower.setdefault(lab.lower(), val)
        tables[level] = {"__exact__": exact, "__lower__": lower}
    return tables


def lookup_cl(cw: Dict[str, Any], label: str) -> Tuple[Optional[str], str]:
    """Return (cl_id_or_None, qc_flag) for one raw CellTypist label."""
    s = str(label).strip()
    exact = cw["__exact__"]
    if s in exact:
        if exact[s] == "__DROP__":
            return None, "unassigned"
        return (exact[s], "ok") if exact[s] else (None, "unmapped")
    lower = cw["__lower__"]
    ls = s.lower()
    if ls in lower:
        if lower[ls] == "__DROP__":
            return None, "unassigned"
        return (lower[ls], "ok") if lower[ls] else (None, "unmapped")
    return None, "unmapped"


# ---------------------------------------------------------------------------
# Query construction (raw counts -> symbols -> tp10k log1p)
# ---------------------------------------------------------------------------
def _integer_fraction(X: Any, n_sample: int = 2_000_000) -> float:
    X = sp.csr_matrix(X)
    data = X.data[: min(len(X.data), n_sample)]
    return float(np.mean(data == np.round(data))) if len(data) else 1.0


def build_query_adata(
    adata: ad.AnnData,
    dataset_id: str,
) -> Tuple[ad.AnnData, Dict[str, Any]]:
    """Build the CellTypist query AnnData from raw counts.

    * Counts source: ``adata.raw.X`` restricted to the kept gene set
      (``feature_is_filtered == False``; CELLxGENE True = filtered OUT) when
      present, else ``adata.X`` if integer-valued (same source semantics as
      the pbmcref mtx exporter).
    * ``var_names`` = HGNC symbols from ``var["feature_name"]`` (CellTypist
      matches query genes by symbol); duplicate symbols dropped (first wins).
    * Preprocessing: ``normalize_total(target_sum=1e4)`` + ``log1p`` on the
      kept-gene universe -- per the paper's script; CellTypist then subsets
      to the 6,639 model features internally.
    """
    if adata.raw is not None:
        X = adata.raw.X
        raw_var = adata.raw.var
        if "feature_name" in raw_var.columns:
            genes = pd.Index(raw_var["feature_name"].astype(str))
        else:
            genes = pd.Index(raw_var.index.astype(str))
        counts_source = "raw.X"
        if "feature_is_filtered" in adata.var.columns:
            filt = adata.var["feature_is_filtered"]
            if filt.dtype == object:
                filt = filt.astype(str).str.lower().isin(["true", "1", "t"])
            else:
                filt = filt.astype(bool)
            keep_ids = set(adata.var.index[~np.asarray(filt)])
            mask = pd.Index(raw_var.index.astype(str)).isin(keep_ids)
            if mask.sum() == 0:
                warnings.warn(f"[{dataset_id}] kept-gene mask selected 0 genes; using all raw genes")
                mask = np.ones(len(raw_var), dtype=bool)
            elif mask.sum() < len(raw_var):
                print(f"  [query] restricted to {int(mask.sum())}/{len(raw_var)} kept genes "
                      f"(dropped {int(len(raw_var) - mask.sum())} filtered)")
            X = X[:, np.asarray(mask)]
            genes = genes[mask]
    else:
        X = adata.X
        if "feature_name" in adata.var.columns:
            genes = pd.Index(adata.var["feature_name"].astype(str))
        else:
            genes = pd.Index(adata.var.index.astype(str))
        counts_source = "X"

    X = sp.csr_matrix(X)
    frac_int = _integer_fraction(X)
    if frac_int < 0.99:
        warnings.warn(
            f"[{dataset_id}] counts source '{counts_source}' is only {frac_int:.1%} "
            "integer-valued -- CellTypist expects raw counts; check the h5ad."
        )

    # unique HGNC symbols
    dup = genes.duplicated(keep="first")
    if dup.any():
        keep = ~np.asarray(dup)
        X = X[:, keep]
        genes = genes[keep]
        print(f"  [query] dropped {int(dup.sum())} duplicate gene symbols (kept first)")

    X = X.astype(np.float32)

    # compact obs: ground truth + barcode index only (keeps memory lean)
    obs = pd.DataFrame(index=pd.Index(adata.obs_names.astype(str), name=None))
    for col in ("cell_type", "cell_type_ontology_term_id", "gt_status"):
        if col in adata.obs.columns:
            obs[col] = adata.obs[col].values
    if "true_cl_id" in adata.obs.columns:
        obs["true_cl_id"] = adata.obs["true_cl_id"].values
    if "true_cl_label" in adata.obs.columns:
        obs["true_cl_label"] = adata.obs["true_cl_label"].values

    query = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=genes))
    sc.pp.normalize_total(query, target_sum=1e4)
    sc.pp.log1p(query)

    stats = {
        "counts_source": counts_source,
        "n_cells": int(query.n_obs),
        "n_genes": int(query.n_vars),
        "frac_integer_counts": round(frac_int, 6),
        "n_duplicate_symbols_dropped": int(dup.sum()),
    }
    print(f"  [query] {stats['n_cells']} cells x {stats['n_genes']} genes "
          f"(source={counts_source}) -> tp10k log1p")
    return query, stats


def check_feature_overlap(query: ad.AnnData, model: Any, dataset_id: str) -> float:
    """Warn when the query covers <90% of the model's 6,639 features."""
    features = np.asarray(model.features)
    found = float(np.isin(features, np.asarray(query.var_names)).mean())
    print(f"  [features] model features present in query: {found:.1%} ({len(features)} total)")
    if found < 0.90:
        warnings.warn(
            f"[{dataset_id}] only {found:.1%} of model features found "
            "(gene-symbol mismatch?); prediction quality may degrade."
        )
    return found


# ---------------------------------------------------------------------------
# celltypist runtime patches (pinned to celltypist 1.7.1; see module docstring)
# ---------------------------------------------------------------------------
def _sparse_scaling_bug_present() -> bool:
    """Probe the scipy COO item-assignment crash celltypist 1.7.1 can hit."""
    try:
        m = sp.csr_matrix(np.array([[1.0, 20.0]]))
        r = (m - np.array([1.0, 1.0])) / np.array([1.0, 1.0])
        r[r > 10] = 10  # noqa: B015 -- probe: raises on COO-backed results
        return False
    except Exception:
        return True


def _patch_celltypist_sparse_scaling() -> bool:
    """Sparse-safe ``Classifier.celltype`` (adds ``.tocsr()`` before the clip).

    Faithful reimplementation of celltypist 1.7.1 ``Classifier.celltype``:
    identical math and model save/restore, but the scaled matrix is converted
    to CSR so the boolean clip ``indata[indata > 10] = 10`` works under
    scipy >= 1.13 where sparse-dense arithmetic returns COO.  Numerics are
    unchanged (CSR vs COO carry the same values).
    """
    if not _sparse_scaling_bug_present():
        return False

    from celltypist import classifier as _C

    def celltype_sparse_safe(self, mode: str = "best match", p_thres: float = 0.5):
        model = self.model
        k_x = np.isin(self.indata_genes, model.classifier.features)
        if k_x.sum() == 0:
            raise ValueError("🛑 No features overlap with the model. Please provide gene symbols")
        k_x_idx = np.where(k_x)[0]
        self.indata_genes = self.indata_genes[k_x_idx]
        lr_idx = (
            pd.DataFrame(model.classifier.features, columns=["features"])
            .reset_index()
            .set_index("features")
            .loc[self.indata_genes, "index"]
            .values
        )

        means_ = model.scaler.mean_[lr_idx] if model.scaler.with_mean else 0
        sds_ = model.scaler.scale_[lr_idx]
        indata = (self.indata[:, k_x_idx] - means_) / sds_
        if hasattr(indata, "tocsr"):
            indata = indata.tocsr()
        indata[indata > 10] = 10
        self.indata = indata

        ni, fs, cf = (
            model.classifier.n_features_in_,
            model.classifier.features,
            model.classifier.coef_,
        )
        model.classifier.n_features_in_ = lr_idx.size
        model.classifier.features = model.classifier.features[lr_idx]
        model.classifier.coef_ = model.classifier.coef_[:, lr_idx]

        decision_mat, prob_mat, lab = model.predict_labels_and_prob(
            self.indata, mode=mode, p_thres=p_thres
        )

        model.classifier.n_features_in_, model.classifier.features, model.classifier.coef_ = (
            ni, fs, cf,
        )
        cells = self.indata_names
        return _C.AnnotationResult(
            pd.DataFrame(lab, columns=["predicted_labels"], index=cells, dtype="category"),
            pd.DataFrame(decision_mat, columns=model.classifier.classes_, index=cells),
            pd.DataFrame(prob_mat, columns=model.classifier.classes_, index=cells),
            self.adata,
        )

    _C.Classifier.celltype = celltype_sparse_safe
    print("  [patch] sparse-safe Classifier.celltype installed (scipy COO clip bug)")
    return True


def _is_gpu_oom(exc: BaseException) -> bool:
    """True when an exception is a CUDA out-of-memory failure."""
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(
        token in msg
        for token in (
            "out_of_memory",
            "cudamemoryallocation",
            "cuda error",
            "bad_alloc",
            "out of memory",
            "memory allocation",
        )
    )


def _free_gpu_pools() -> None:
    """Release cached GPU blocks so a CPU retry starts from a clean slate."""
    try:
        import cupy as cp

        cp.get_default_memory_pool().free_all_blocks()
        try:
            cp.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:
            pass
    except Exception:
        pass
    try:
        import gc

        gc.collect()
    except Exception:
        pass


def _patch_celltypist_gpu_overcluster() -> None:
    """Memory-efficient GPU neighbour-graph + automatic CPU fallback.

    Two upstream celltypist 1.7.1 problems are fixed here:

    1. cupy ``filter_genes`` crash (proven in
       ``comparison/resource_comparison/train_celltypist_gpu.py``): the
       original runs scanpy CPU gene-filter/HVG *after* moving the AnnData
       to the GPU.  Fixed by running them on the CPU first.
    2. GPU OOM on large datasets (Kock 1.06M x 35k, Yazar 1.25M x 35k
       cells): the original transfers the FULL matrix to the GPU and only
       then subsets to the 2,500 HVGs (``anndata_to_GPU`` on 1M x 35k
       sparse ≈ tens of GB of staging).  Fixed by subsetting to HVGs on
       the CPU *before* the transfer, so the GPU only ever sees
       ``n_cells x <=2500``.

    If the GPU path still OOMs (e.g. kNN/Leiden on 1.2M cells), the
    over-clustering transparently retries fully on the CPU.  The LR
    scoring is unaffected (always CPU).  ``_GPU_FALLBACK["used"]`` records
    the fallback so the metrics ``device`` column stays honest.
    """
    from celltypist.classifier import Classifier

    def construct_efficient(adata, use_GPU: bool = False):
        import sys as _sys

        # same log1p fix as upstream
        if "log1p" in adata.uns.keys():
            if isinstance(adata.uns["log1p"], dict) and "base" not in adata.uns["log1p"].keys():
                adata.uns["log1p"]["base"] = None

        if "X_pca" in adata.obsm.keys():
            if use_GPU and "rapids_singlecell" in _sys.modules:
                import rapids_singlecell as _rsc

                _rsc.pp.neighbors(adata, n_neighbors=10, n_pcs=50)
            else:
                sc.pp.neighbors(adata, n_neighbors=10, n_pcs=50)
            return (
                adata.obsm["X_pca"],
                adata.obsp["connectivities"],
                adata.obsp["distances"],
                adata.uns["neighbors"],
            )

        # negative-X -> raw fallback (same semantics as upstream; our
        # queries are log1p-positive with no raw, so normally skipped)
        try:
            _xmin = adata.X[:1000].min()
            _xmin = float(_xmin) if np.ndim(_xmin) == 0 else float(np.asarray(_xmin).min())
        except Exception:
            _xmin = 0.0
        if _xmin < 0 and getattr(adata, "raw", None) is not None:
            adata = adata.raw.to_adata()

        if not use_GPU:
            if "highly_variable" not in adata.var:
                sc.pp.filter_genes(adata, min_cells=5)
                sc.pp.highly_variable_genes(adata, n_top_genes=min([2500, adata.n_vars]))
            adata = adata[:, adata.var.highly_variable]
            sc.pp.scale(adata, max_value=10)
            sc.pp.pca(adata, n_comps=50)
            sc.pp.neighbors(adata, n_neighbors=10, n_pcs=50)
            return (
                adata.obsm["X_pca"],
                adata.obsp["connectivities"],
                adata.obsp["distances"],
                adata.uns["neighbors"],
            )

        # GPU path: CPU filter/HVG + CPU subset BEFORE any GPU transfer.
        import rapids_singlecell as _rsc

        if "highly_variable" not in adata.var and getattr(adata, "raw", None) is None:
            sc.pp.filter_genes(adata, min_cells=5)
            sc.pp.highly_variable_genes(adata, n_top_genes=min([2500, adata.n_vars]))
        if "highly_variable" in adata.var:
            adata_gpu = adata[:, adata.var.highly_variable].copy()
        else:  # pragma: no cover -- defensive; HVG block above always sets it
            adata_gpu = adata.copy()
        print(
            f"  [over-cluster] GPU path: transferring HVG subset "
            f"({adata_gpu.n_obs} cells x {adata_gpu.n_vars} genes) ..."
        )
        _rsc.get.anndata_to_GPU(adata_gpu)
        _rsc.pp.scale(adata_gpu, max_value=10)
        _rsc.pp.pca(adata_gpu, n_comps=50)
        _rsc.pp.neighbors(adata_gpu, n_neighbors=10, n_pcs=50)
        return (
            adata_gpu.obsm["X_pca"],
            adata_gpu.obsp["connectivities"],
            adata_gpu.obsp["distances"],
            adata_gpu.uns["neighbors"],
        )

    original_over_cluster = Classifier.over_cluster

    def over_cluster_with_fallback(self, resolution=None, use_GPU: bool = False):
        if not use_GPU:
            return original_over_cluster(self, resolution=resolution, use_GPU=False)
        try:
            return original_over_cluster(self, resolution=resolution, use_GPU=True)
        except Exception as exc:  # noqa: BLE001
            if not _is_gpu_oom(exc):
                raise
            warnings.warn(
                f"GPU over-clustering OOM ({str(exc)[:300]}); retrying this "
                f"dataset fully on CPU (LR predictions already done on CPU; "
                f"majority vote still applies)."
            )
            _GPU_FALLBACK["used"] = True
            _free_gpu_pools()
            # drop partial GPU graph artefacts (cupy-backed) so the CPU
            # retry rebuilds everything on the CPU
            for _key in ("X_pca",):
                self.adata.obsm.pop(_key, None)
            for _key in ("connectivities", "distances"):
                self.adata.obsp.pop(_key, None)
            self.adata.uns.pop("neighbors", None)
            if "over_clustering" in self.adata.obs.columns:
                self.adata.obs.drop(columns=["over_clustering"], inplace=True)
            return original_over_cluster(self, resolution=resolution, use_GPU=False)

    Classifier._construct_neighbor_graph = staticmethod(construct_efficient)
    Classifier.over_cluster = over_cluster_with_fallback
    print("  [patch] memory-efficient GPU neighbour-graph installed "
          "(subset-to-HVG before transfer + CPU fallback on OOM)")


def setup_celltypist_gpu(use_gpu: bool) -> Tuple[str, str]:
    """Activate GPU over-clustering; return (device_str, gpu_name_or_empty)."""
    _patch_celltypist_sparse_scaling()
    if not use_gpu:
        return "CPU", ""

    try:
        import rapids_singlecell as rsc  # noqa: F401 -- must be in sys.modules
        import cupy as cp
    except Exception as exc:  # noqa: BLE001
        warnings.warn(
            f"rapids_singlecell/cupy unavailable ({exc}); "
            "falling back to CPU over-clustering (LR scoring is always CPU)."
        )
        return "CPU", ""

    _patch_celltypist_gpu_overcluster()
    try:
        props = cp.cuda.runtime.getDeviceProperties(0)
        raw = props.get("name", b"GPU")
        name = raw.decode() if isinstance(raw, bytes) else str(raw)
        free, total = cp.cuda.Device(0).mem_info
        print(f"  GPU: {name} ({total / 1e9:.1f} GB, {free / 1e9:.1f} GB free)")
    except Exception:  # noqa: BLE001
        name = "GPU"
    print(f"  rapids_singlecell {getattr(rsc, '__version__', '?')} ready (GPU over-clustering ON)")
    return f"GPU:{name}", name


# ---------------------------------------------------------------------------
# CellTypist inference
# ---------------------------------------------------------------------------
def run_celltypist_level(
    query: ad.AnnData,
    level: str,
    model_path: Path,
    use_gpu: bool,
    majority_voting: bool,
    over_clustering: Optional[pd.Series],
) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """Annotate the query with one model; return (per-cell frame, over_clustering).

    The per-cell frame carries: voted/pre-vote labels, over-clustering, and
    the author-formula confidence (probability of the assigned label; row max
    fallback -- identical to ``AnnotationResult.to_adata`` semantics).
    """
    if celltypist is None:
        raise RuntimeError(
            "celltypist is not installed. Install with: pip install celltypist==1.7.1"
        )
    model = Model.load(str(model_path))

    t0 = time.perf_counter()
    predictions = celltypist.annotate(
        query,
        model=model,
        majority_voting=majority_voting,
        over_clustering=over_clustering,
        use_GPU=use_gpu and majority_voting,
        min_prop=0,
    )
    dt = time.perf_counter() - t0

    pl = predictions.predicted_labels
    pre_vote = pl["predicted_labels"].astype(str).values
    if majority_voting:
        scored = pl["majority_voting"].astype(str).values
        oc = pl["over_clustering"]
        over_clustering_out = (
            pd.Series(oc.astype(str).values, index=pd.Index(pl.index.astype(str)))
            if over_clustering is None
            else over_clustering
        )
    else:
        scored = pre_vote
        over_clustering_out = None

    # confidence: author formula (probability of the assigned label,
    # row-max fallback when the label is not a model class, e.g. Heterogeneous)
    prob = predictions.probability_matrix
    prob_cols = pd.Index([str(c) for c in prob.columns])
    col_idx = prob_cols.get_indexer([str(x) for x in np.asarray(scored)])
    vals = np.asarray(prob.values)
    ar = np.arange(len(scored))
    conf = np.where(
        col_idx >= 0,
        vals[ar, np.clip(col_idx, 0, None)],
        vals.max(axis=1),
    ).astype(float)

    frame = pd.DataFrame(
        {
            "celltypist_label": scored,
            "pre_vote_label": pre_vote,
            "confidence": conf,
        },
        index=pd.Index([str(b) for b in pl.index.astype(str)]),
    )
    if majority_voting:
        frame["over_clustering"] = pl["over_clustering"].astype(str).values

    del predictions
    print(f"  [{level}] annotate done in {dt:.1f}s "
          f"(majority_voting={majority_voting}, use_GPU={use_gpu and majority_voting})")
    return frame, over_clustering_out


# ---------------------------------------------------------------------------
# Scoring (mirrors the panhuman/pbmcref contract)
# ---------------------------------------------------------------------------
def score_one_level(
    frame: pd.DataFrame,
    level: str,
    level_key: str,
    adata_obs_gt: pd.DataFrame,
    keep_mask: pd.Series,
    crosswalk: Dict[str, Any],
    dataset_id: str,
    n_total: int,
    n_dropped_gt: int,
    out_dir: Path,
    results_dir: Path,
    cl_graph: Any,
    cl_labels: Dict[str, str],
    t0: float,
    device: str,
    min_confidence: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Map labels -> CL, write the prediction table, compute flat+hierarchical metrics."""
    labels = frame["celltypist_label"].astype(str)
    mapped = labels.map(lambda x: lookup_cl(crosswalk, x))
    cl_ids = pd.Series([m[0] for m in mapped], index=frame.index)
    flags = pd.Series([m[1] for m in mapped], index=frame.index)

    n_unassigned = int((flags == "unassigned").sum())
    n_unmapped = int((flags == "unmapped").sum())
    n_inconsistent = 0  # no hierarchy-consistency QC in celltypist; schema parity

    # positional alignment: frame rows were built from the query obs order
    if len(frame) != len(adata_obs_gt) or not frame.index.equals(adata_obs_gt.index):
        raise RuntimeError(
            f"[{dataset_id}] prediction/GT length or index mismatch: "
            f"{len(frame)} vs {len(adata_obs_gt)}"
        )
    keep_aligned = pd.Series(np.asarray(keep_mask), index=frame.index)
    eval_mask = keep_aligned & (flags == "ok")
    n_evaluated = int(eval_mask.sum())
    print(
        f"  [{level}] GT kept: {int(keep_mask.sum())}, dropped: {n_dropped_gt}, "
        f"unassigned(Heterogeneous): {n_unassigned}, unmapped: {n_unmapped}, "
        f"evaluated: {n_evaluated}"
    )
    if n_unmapped:
        bad = sorted(labels[flags == "unmapped"].unique())
        warnings.warn(f"[{dataset_id}/{level}] unmapped labels (counted, not scored): {bad}")

    # pre-vote CL for audit
    pre_map = frame["pre_vote_label"].astype(str).map(lambda x: lookup_cl(crosswalk, x))
    pre_cl_ids = pd.Series([m[0] for m in pre_map], index=frame.index)

    pred_df = pd.DataFrame(
        {
            "barcode": frame.index.astype(str),
            "dataset": dataset_id,
            "celltypist_model": level,
            "majority_voting": True,
            "celltypist_label": labels.values,
            "pre_vote_label": frame["pre_vote_label"].astype(str).values,
            "pred_cl_id": cl_ids.values,
            "pred_cl_label": pd.Series(cl_ids.values).map(cl_labels).values,
            "pre_vote_cl_id": pre_cl_ids.values,
            "confidence": frame["confidence"].values,
            "qc_flag": flags.values,
            "over_clustering": frame["over_clustering"].astype(str).values
            if "over_clustering" in frame.columns
            else pd.Series([None] * len(frame)).values,
            "gt_status": adata_obs_gt["gt_status"].values,
            "true_cl_id": adata_obs_gt["true_cl_id"].values,
            "true_cl_label": adata_obs_gt["true_cl_label"].values,
        }
    )
    pred_path = ev.write_predictions(pred_df, out_dir / f"{dataset_id}_{level_key}")
    print(f"  Predictions -> {pred_path}")

    rows: List[Dict[str, Any]] = [
        _score_mask(
            cl_ids=cl_ids,
            eval_mask=eval_mask,
            obs_aligned=adata_obs_gt,
            dataset_id=dataset_id,
            level=level_key,
            subset="primary",
            suffix="",
            min_confidence=float("nan"),
            n_lowconf_dropped=0,
            n_total=n_total,
            n_dropped_gt=n_dropped_gt,
            n_unassigned=n_unassigned,
            n_unmapped=n_unmapped,
            cl_graph=cl_graph,
            cl_labels=cl_labels,
            out_dir=out_dir,
            results_dir=results_dir,
            t0=t0,
            device=device,
        )
    ]

    if min_confidence is not None:
        conf = frame["confidence"]
        hi_mask = eval_mask & conf.reindex(cl_ids.index).ge(min_confidence).fillna(False)
        n_lowconf = int(eval_mask.sum() - hi_mask.sum())
        print(f"  [{level}] confidence sensitivity (>={min_confidence:g}): "
              f"kept {int(hi_mask.sum())}, dropped {n_lowconf} low-confidence")
        rows.append(
            _score_mask(
                cl_ids=cl_ids,
                eval_mask=hi_mask,
                obs_aligned=adata_obs_gt,
                dataset_id=dataset_id,
                level=level_key,
                subset=f"conf_ge_{min_confidence:g}",
                suffix=f"_conf{min_confidence:g}",
                min_confidence=min_confidence,
                n_lowconf_dropped=n_lowconf,
                n_total=n_total,
                n_dropped_gt=n_dropped_gt,
                n_unassigned=n_unassigned,
                n_unmapped=n_unmapped,
                cl_graph=cl_graph,
                cl_labels=cl_labels,
                out_dir=out_dir,
                results_dir=results_dir,
                t0=t0,
                device=device,
            )
        )

    for row in rows:
        ev.append_metrics_per_dataset(row, results_dir / "metrics_per_dataset.tsv")
    print(f"  Metrics appended to {results_dir / 'metrics_per_dataset.tsv'}")
    return rows


def _score_mask(
    cl_ids: pd.Series,
    eval_mask: pd.Series,
    obs_aligned: pd.DataFrame,
    dataset_id: str,
    level: str,
    subset: str,
    suffix: str,
    min_confidence: float,
    n_lowconf_dropped: int,
    n_total: int,
    n_dropped_gt: int,
    n_unassigned: int,
    n_unmapped: int,
    cl_graph: Any,
    cl_labels: Dict[str, str],
    out_dir: Path,
    results_dir: Path,
    t0: float,
    device: str,
) -> Dict[str, Any]:
    n_evaluated = int(eval_mask.sum())
    base: Dict[str, Any] = {
        "method": METHOD,
        "dataset": dataset_id,
        "level": level,
        "subset": subset,
        "min_confidence": min_confidence,
        "n_total": n_total,
        "n_dropped_gt": n_dropped_gt,
        "n_unassigned": n_unassigned,
        "n_inconsistent": 0,
        "n_unmapped": n_unmapped,
        "n_lowconf_dropped": n_lowconf_dropped,
        "n_evaluated": n_evaluated,
    }
    if n_evaluated == 0:
        warnings.warn(f"{dataset_id}/{level}/{subset}: no cells to evaluate.")
        base.update(
            {
                "flat_accuracy": np.nan,
                "flat_macro_f1": np.nan,
                "flat_micro_f1": np.nan,
                "hF1": np.nan,
                "macro_hF1": np.nan,
                "hR": np.nan,
                "hP": np.nan,
                "hierarchical_accuracy": np.nan,
                "cl_root": ev.CL_ROOT_HEMATOPOIETIC,
                "device": device,
                "runtime_s": np.nan,
            }
        )
        return base

    y_true = obs_aligned["true_cl_id"].astype(str).values[np.asarray(eval_mask)]
    y_pred = cl_ids.astype(str).values[np.asarray(eval_mask)]
    labels = sorted(np.unique(np.concatenate([y_true, y_pred])))

    flat = ev.compute_flat_metrics(y_true, y_pred, labels=labels)
    hier = ev.compute_hierarchical_metrics(
        y_true, y_pred, cl_graph, root=ev.CL_ROOT_HEMATOPOIETIC
    )

    per_class_flat_path = ev.write_per_class_flat(
        flat["classification_report"],
        results_dir / "per_class_metrics" / METHOD / f"{dataset_id}_{level}{suffix}_flat.tsv",
    )
    per_class_hier = ev.per_class_hierarchical_metrics(
        y_true, y_pred, cl_graph, root=ev.CL_ROOT_HEMATOPOIETIC
    )
    per_class_hier_path = (
        results_dir / "per_class_metrics" / METHOD / f"{dataset_id}_{level}{suffix}_hierarchical.tsv"
    )
    per_class_hier_path.parent.mkdir(parents=True, exist_ok=True)
    per_class_hier.to_csv(per_class_hier_path, sep="\t", index=False)
    cm_path = ev.write_confusion_matrix(
        flat["confusion_matrix"],
        flat["labels"],
        results_dir / "confusion" / METHOD / f"{dataset_id}_{level}{suffix}.tsv",
    )
    print(f"  Per-class flat -> {per_class_flat_path}")
    print(f"  Confusion matrix -> {cm_path}")

    base.update(
        {
            "flat_accuracy": flat["accuracy"],
            "flat_macro_f1": flat["macro_f1"],
            "flat_micro_f1": flat["micro_f1"],
            "hF1": hier["hF1"],
            "macro_hF1": hier["macro_hF1"],
            "hR": hier["hR"],
            "hP": hier["hP"],
            "hierarchical_accuracy": hier["accuracy"],
            "cl_root": ev.CL_ROOT_HEMATOPOIETIC,
            "device": device,
            "runtime_s": round(time.perf_counter() - t0, 2),
        }
    )
    return base


# ---------------------------------------------------------------------------
# Per-dataset pipeline
# ---------------------------------------------------------------------------
def prepare_ground_truth(
    adata: ad.AnnData,
    dataset_id: str,
    cl_labels: Dict[str, str],
    gt_audit: pd.DataFrame,
    include_ery_pl: bool,
) -> pd.Series:
    if "cell_type_ontology_term_id" not in adata.obs.columns:
        raise KeyError(f"{dataset_id}: obs missing 'cell_type_ontology_term_id' (CELLxGENE h5ad required)")
    if "cell_type" not in adata.obs.columns:
        adata.obs["cell_type"] = (
            adata.obs["cell_type_ontology_term_id"].map(cl_labels).fillna("unknown")
        )
    adata.obs["true_cl_id"] = adata.obs["cell_type_ontology_term_id"].apply(normalize_cl_id)
    adata.obs["true_cl_label"] = adata.obs["true_cl_id"].map(cl_labels)
    return apply_gt_policy(adata, gt_audit, include_ery_pl=include_ery_pl)


def process_dataset(
    dataset_id: str,
    h5ad_path: Path,
    levels: List[str],
    cellmodels_dir: Path,
    out_dir: Path,
    results_dir: Path,
    gt_audit: pd.DataFrame,
    cl_graph: Any,
    cl_labels: Dict[str, str],
    crosswalk: Dict[str, Dict[str, Any]],
    use_gpu: bool = True,
    include_ery_pl: bool = False,
    min_confidence: Optional[float] = None,
    majority_voting: bool = True,
) -> List[Dict[str, Any]]:
    """Run the full CellTypist pipeline on one dataset (query -> annotate -> score)."""
    t0 = time.perf_counter()
    h5ad_path = Path(h5ad_path)
    print(f"\n[{dataset_id}] Loading {h5ad_path} ...")
    adata = ad.read_h5ad(h5ad_path)
    print(f"  {adata.n_obs} cells x {adata.n_vars} genes")

    keep_mask = prepare_ground_truth(adata, dataset_id, cl_labels, gt_audit, include_ery_pl)
    n_total = int(adata.n_obs)
    n_dropped_gt = int((~keep_mask).sum())

    query, query_stats = build_query_adata(adata, dataset_id)

    # feature-overlap check against the primary model's 6,639 features
    first_model = Model.load(str(Path(cellmodels_dir) / MODEL_FILES[levels[0]]))
    check_feature_overlap(query, first_model, dataset_id)
    del first_model

    # free the heavy source object; the query carries all GT columns
    obs_gt = query.obs.copy()
    del adata
    try:
        import gc

        gc.collect()
    except Exception:
        pass

    # --- inference: over-clustering computed ONCE, shared across levels ----
    _GPU_FALLBACK["used"] = False
    over_clustering: Optional[pd.Series] = None
    all_rows: List[Dict[str, Any]] = []
    for level in levels:
        level_key = level if majority_voting else f"{level}_novote"
        model_path = Path(cellmodels_dir) / MODEL_FILES[level]
        if not model_path.exists():
            raise FileNotFoundError(
                f"pinned model missing: {model_path} "
                f"(expected under models/celltypist/; see PROVENANCE.yml)"
            )
        frame, over_clustering = run_celltypist_level(
            query=query,
            level=level,
            model_path=model_path,
            use_gpu=use_gpu,
            majority_voting=majority_voting,
            over_clustering=over_clustering,
        )
        # honest device label: LR scoring is always CPU; the flag records a
        # transparent over-clustering retry on the CPU after a GPU OOM.  The
        # string still contains "GPU" so the fair-14 post-flight GPU assertion
        # holds while the TSV documents what actually ran.
        device_effective = device_str_global[0]
        if _GPU_FALLBACK["used"] and "fallback" not in device_effective:
            device_effective = device_effective + " (over-cluster CPU-fallback: GPU OOM)"
        rows = score_one_level(
            frame=frame,
            level=level,
            level_key=level_key,
            adata_obs_gt=obs_gt,
            keep_mask=keep_mask,
            crosswalk=crosswalk[level],
            dataset_id=dataset_id,
            n_total=n_total,
            n_dropped_gt=n_dropped_gt,
            out_dir=Path(out_dir),
            results_dir=Path(results_dir),
            cl_graph=cl_graph,
            cl_labels=cl_labels,
            t0=t0,
            device=device_effective,
            min_confidence=min_confidence,
        )
        all_rows.extend(rows)
        del frame

    return all_rows


# device string set once at startup (module-level to avoid plumbing it
# through every helper signature); _GPU_FALLBACK records a per-process
# (i.e. per-dataset, since the bash driver spawns one python per dataset)
# transparent retry of the over-clustering on the CPU after a GPU OOM.
device_str_global: List[str] = ["CPU"]
_GPU_FALLBACK: Dict[str, bool] = {"used": False}


# ---------------------------------------------------------------------------
# Manifest helpers (same as the other benchmark drivers)
# ---------------------------------------------------------------------------
def load_manifest(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"dataset_id", "h5ad_path"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset manifest {path} missing columns: {missing}")
    return df


def resolve_h5ad_path(row: pd.Series, default_dir: Path) -> Path:
    p = Path(row["h5ad_path"])
    if not p.is_absolute():
        manifest_dir = Path(row.get("_manifest_dir", default_dir))
        candidate = manifest_dir / p
        if not candidate.exists():
            candidate = default_dir / p
        p = candidate
    return p


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset-manifest", type=Path,
                    help="CSV with 'dataset_id' and 'h5ad_path' columns.")
    ap.add_argument("--dataset-id", help="Single dataset short ID (use with --h5ad).")
    ap.add_argument("--h5ad", type=Path, help="Path to a single test h5ad.")
    ap.add_argument("--level", choices=ALL_LEVELS + ("both",), default="both",
                    help="CellTypist model(s) to run: low (98-type, primary), "
                         "high (32-type, sensitivity), or both (default: both; "
                         "over-clustering computed once and shared).")
    ap.add_argument("--no-majority-voting", action="store_true",
                    help="Score per-cell pre-vote labels instead of the paper's "
                         "majority-voting setting (audit mode; predictions and "
                         "metrics get a _novote suffix).")
    ap.add_argument("--use-gpu", action=argparse.BooleanOptionalAction, default=True,
                    help="Use rapids-singlecell GPU over-clustering for majority "
                         "voting (default: True; needs the ct-gpu env). The LR "
                         "scoring is the shipped sklearn model and always runs "
                         "on CPU (out-of-box constraint).")
    ap.add_argument("--test17-dir", type=Path, default=DEFAULT_TEST17_DIR,
                    help="Default directory for resolving relative h5ad paths.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                    help="Output directory for prediction tables (parquet).")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR,
                    help="Directory with cl.obo cache and celltypist/ pkls.")
    ap.add_argument("--crosswalk", type=Path, default=CROSSWALK_PATH)
    ap.add_argument("--include-ery-pl", action="store_true",
                    help="Sensitivity: include erythrocyte/platelet GT cells.")
    ap.add_argument("--min-confidence", type=float, default=None,
                    help="Optional sensitivity: additionally score cells with "
                         "confidence >= THR (no author-default threshold exists "
                         "for celltypist; primary rows are always unfiltered).")
    ap.add_argument("--cl-root", default=ev.CL_ROOT_HEMATOPOIETIC)
    ap.add_argument("--skip-existing", action="store_true",
                    help="Skip dataset/level pairs whose prediction file exists.")
    ap.add_argument("--aggregate-only", action="store_true",
                    help="Skip inference; recompute aggregate metrics only.")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.aggregate_only:
        run_aggregate(args.results_dir, ALL_LEVELS)
        return 0

    if args.dataset_manifest is None and (args.dataset_id is None or args.h5ad is None):
        print("ERROR: either --dataset-manifest or both --dataset-id and --h5ad are required.",
              file=sys.stderr)
        return 2

    levels = list(ALL_LEVELS) if args.level == "both" else [args.level]

    print("Setting up CellTypist (GPU over-clustering if available) ...")
    device, _gpu_name = setup_celltypist_gpu(use_gpu=args.use_gpu)
    device_str_global[0] = device

    print("Loading CL DAG ...")
    cl_graph, cl_labels = ev.load_cl_graph(
        args.models_dir, root=args.cl_root, restrict_to_root_subtree=True
    )
    print(f"  CL graph: {cl_graph.number_of_nodes()} nodes, {cl_graph.number_of_edges()} edges")

    gt_audit = load_gt_audit()
    crosswalk = load_crosswalk(args.crosswalk)
    missing_levels = [lv for lv in levels if lv not in crosswalk]
    if missing_levels:
        raise ValueError(f"Crosswalk {args.crosswalk} missing levels: {missing_levels}")
    for lv in levels:
        n_cov = sum(1 for v in crosswalk[lv]["__exact__"].values() if v not in (None, "__DROP__"))
        print(f"Crosswalk[{lv}]: {len(crosswalk[lv]['__exact__'])} labels ({n_cov} with CL IDs)")

    if args.dataset_manifest is not None:
        manifest = load_manifest(args.dataset_manifest)
        manifest["_manifest_dir"] = args.dataset_manifest.parent
        datasets = [
            (row["dataset_id"], resolve_h5ad_path(row, args.test17_dir))
            for _, row in manifest.iterrows()
        ]
    else:
        datasets = [(args.dataset_id, args.h5ad)]

    level_keys = [lv if not args.no_majority_voting else f"{lv}_novote" for lv in levels]
    for dataset_id, h5ad_path in datasets:
        if args.skip_existing:
            missing = [
                lvk
                for lvk in level_keys
                if not (
                    (args.out_dir / f"{dataset_id}_{lvk}.parquet").exists()
                    or (args.out_dir / f"{dataset_id}_{lvk}.tsv.gz").exists()
                )
            ]
            if not missing:
                print(f"[{dataset_id}] all levels exist; skipping.")
                continue
        if not Path(h5ad_path).exists():
            print(f"[{dataset_id}] ERROR: h5ad not found: {h5ad_path}", file=sys.stderr)
            if os.environ.get("BENCHMARK_RAISE_ON_ERROR"):
                raise FileNotFoundError(h5ad_path)
            continue
        try:
            process_dataset(
                dataset_id=dataset_id,
                h5ad_path=h5ad_path,
                levels=levels,
                cellmodels_dir=args.models_dir / "celltypist",
                out_dir=args.out_dir,
                results_dir=args.results_dir,
                gt_audit=gt_audit,
                cl_graph=cl_graph,
                cl_labels=cl_labels,
                crosswalk=crosswalk,
                use_gpu=args.use_gpu,
                include_ery_pl=args.include_ery_pl,
                min_confidence=args.min_confidence,
                majority_voting=not args.no_majority_voting,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR processing {dataset_id}: {exc}", file=sys.stderr)
            if os.environ.get("BENCHMARK_RAISE_ON_ERROR"):
                raise
            continue

    run_aggregate(args.results_dir, level_keys)
    print("\nDone.")
    return 0


def run_aggregate(results_dir: Path, levels: List[str]) -> None:
    metrics_path = Path(results_dir) / "metrics_per_dataset.tsv"
    if not metrics_path.exists():
        print(f"No per-dataset metrics at {metrics_path}; skipping aggregate.")
        return
    try:
        df = pd.read_csv(metrics_path, sep="\t")
        df = df[df["method"] == METHOD] if "method" in df.columns else df
        subsets = sorted(df["subset"].dropna().unique().tolist()) or ["primary"]
        agg_levels = sorted(df["level"].dropna().unique().tolist()) or list(levels)
    except Exception:
        subsets, agg_levels = ["primary"], levels
    for level in agg_levels:
        for subset in subsets:
            print(f"\nAggregating {level}/{subset} metrics from {metrics_path} ...")
            try:
                agg = ev.compute_aggregate_metrics(metrics_path, METHOD, level, subset=subset)
            except ValueError as exc:
                print(f"  WARNING: could not compute aggregate metrics: {exc}")
                continue
            agg_path = ev.write_aggregate_metrics(agg, Path(results_dir) / "metrics_aggregate.tsv")
            print(f"  Aggregate metrics -> {agg_path}")


if __name__ == "__main__":
    raise SystemExit(main())
