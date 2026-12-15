#!/usr/bin/env python3
"""Run the classic Azimuth PBMC reference (pbmcref) baseline on the test datasets.

This script implements the protocol from
``docs/pretrained_outofbox_benchmark_implementation.md`` §3.3:

1. Per dataset, export the h5ad **raw counts** (``raw.X`` restricted to the
   filtered gene set, HGNC symbols from ``var["feature_name"]``) as a 10x-style
   mtx triplet — Azimuth/RunAzimuth expects unnormalized counts with gene
   symbols and runs SCTransform internally.
2. Run Seurat ``RunAzimuth(reference="pbmcref", assay="refAssay")`` with author
   defaults via ``run_azimuth_pbmcref.R`` (same math as the Compocyte paper's
   ``benchmarks/R_based_methods/run_azimuth.R``; the query is first
   SCT-normalized with the pbmcref reference model exactly as the Azimuth app
   does, since Seurat>=5 no longer normalizes the query inside
   FindTransferAnchors); take ``predicted.celltype.l2`` as the primary label
   (``predicted.celltype.l1/l3`` kept for audit).
3. Prediction -> CL: frozen crosswalk ``mappings/azimuth_pbmc_L2_to_cl.csv``
   (built by ``build_azimuth_pbmc_crosswalk.py`` from the paper's
   ``azymuth_labels_to_unified_1.1_for_1.3.xlsx`` OBO column, re-pointed to
   CL IDs against the pinned CL release). ``Unknown`` -> QC-drop (flag
   ``unassigned``); labels without a CL row -> flagged ``unmapped`` (counted).
4. Apply the shared ground-truth audit / drop policy (``mappings/gt_cl_audit.csv``).
5. Compute flat + hierarchical metrics and write predictions, per-class tables,
   confusion matrices, and the benchmark metrics TSVs (apples-to-apples with
   Compocyte Fig. 4e: same reference, same L2 granularity).

Example
-------
Single dataset (export + R inference + scoring):

    python run_azimuth_pbmcref.py \
        --dataset-id Heimlich \
        --h5ad data/test17/Heimlich.h5ad

All datasets via a manifest (used by the companion bash scripts):

    python run_azimuth_pbmcref.py \
        --dataset-manifest data/test14_datasets.csv

Re-score existing R predictions without re-running R:

    python run_azimuth_pbmcref.py --dataset-id Heimlich \
        --h5ad data/test17/Heimlich.h5ad --skip-r

Aggregate after all per-dataset runs:

    python run_azimuth_pbmcref.py --aggregate-only
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import anndata as ad
    import scipy.io as sio
    import scipy.sparse as sp
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "anndata/scipy are required for the Azimuth PBMC benchmark. "
        "Use the project environment: comparison/foundation_model/.venv_scfm"
    ) from exc

# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import evaluate_flat_and_hierarchical as ev  # noqa: E402

METHOD = "azimuth_pbmcref"
LEVEL = "l2"  # primary (and only scored) granularity per plan §3.3

DEFAULT_TEST17_DIR = HERE.parent / "data" / "test17"
DEFAULT_OUT_DIR = HERE.parent / "predictions" / METHOD
DEFAULT_RAW_DIR = HERE.parent / "predictions_raw" / METHOD
DEFAULT_SCRATCH_DIR = HERE.parent / "data" / "mtx_scratch"
DEFAULT_RESULTS_DIR = HERE.parent / "results"
DEFAULT_MODELS_DIR = HERE.parent / "models"
CROSSWALK_PATH = HERE.parent / "mappings" / "azimuth_pbmc_L2_to_cl.csv"
GT_AUDIT_PATH = HERE.parent / "mappings" / "gt_cl_audit.csv"
R_SCRIPT = HERE / "run_azimuth_pbmcref.R"

UNKNOWN_LABEL = "Unknown"  # pbmcref QC label -> qc_flag "unassigned"


# ---------------------------------------------------------------------------
# CL / GT helpers (same semantics as run_panhuman_azimuth.py)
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
def load_crosswalk(path: Path = CROSSWALK_PATH) -> Dict[str, Optional[str]]:
    """label -> CL ID (None for explicit drop-policy rows), case-insensitive keys too."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Crosswalk missing: {path}\n"
            "Build it first: python scripts/build_azimuth_pbmc_crosswalk.py --skip-check"
        )
    df = pd.read_csv(path)
    df = df[df["level"] == LEVEL].drop_duplicates("original_label", keep="first")
    exact: Dict[str, Optional[str]] = {}
    lower: Dict[str, Optional[str]] = {}
    for _, r in df.iterrows():
        lab = str(r["original_label"]).strip()
        cl = str(r["cl_id"]).strip() if pd.notna(r["cl_id"]) else ""
        val = cl if cl else None
        exact[lab] = val
        lower.setdefault(lab.lower(), val)
    # merged lookup: exact wins, lowercase fallback (stored under lowercase keys)
    merged = dict(lower)
    merged.update({k: v for k, v in exact.items() if v is not None or k not in merged})
    for k, v in exact.items():
        merged.setdefault(k, v)
    return {"__exact__": exact, "__lower__": lower}  # type: ignore[dict-item]


def lookup_cl(cw: Dict[str, Any], label: str) -> Tuple[Optional[str], str]:
    """Return (cl_id_or_None, qc_flag) for one raw pbmcref L2 label."""
    s = str(label).strip()
    if s == UNKNOWN_LABEL:
        return None, "unassigned"
    exact = cw["__exact__"]
    if s in exact:
        cid = exact[s]
        return (cid, "ok") if cid else (None, "unmapped")
    lower = cw["__lower__"]
    if s.lower() in lower:
        cid = lower[s.lower()]
        return (cid, "ok") if cid else (None, "unmapped")
    return None, "unmapped"


# ---------------------------------------------------------------------------
# h5ad -> 10x-style mtx export (raw counts, HGNC symbols)
# ---------------------------------------------------------------------------
def export_counts_mtx(
    adata: ad.AnnData,
    dataset_id: str,
    mtx_dir: Path,
) -> Tuple[pd.Series, Dict[str, Any]]:
    """Write counts matrix.mtx/barcodes.tsv/features.tsv for R ReadMtx.

    Source of counts (Azimuth expects unnormalized):
    * ``adata.raw`` when present (CELLxGENE layout: raw.X = counts,
      X = log1p-normalized), restricted to the kept gene set
      (``var["feature_is_filtered"] == False``; CELLxGENE True = filtered out).
    * else ``adata.X`` if it is integer-valued (warn otherwise).

    Returns (barcode_map, stats) where barcode_map maps exported barcode ->
    original barcode (identity unless duplicates were uniquified).
    """
    mtx_dir = Path(mtx_dir)
    if mtx_dir.exists():
        shutil.rmtree(mtx_dir)
    mtx_dir.mkdir(parents=True, exist_ok=True)

    if adata.raw is not None:
        X = adata.raw.X
        var_index = pd.Index(adata.raw.var.index.astype(str))
        if "feature_name" in adata.raw.var.columns:
            genes = pd.Index(adata.raw.var["feature_name"].astype(str))
        else:
            genes = var_index
        # restrict raw (possibly unfiltered) genes to the kept gene set.
        # CELLxGENE semantics: feature_is_filtered=True means filtered OUT,
        # so kept genes are those with False.
        if "feature_is_filtered" in adata.var.columns:
            filt = adata.var["feature_is_filtered"]
            if filt.dtype == object:
                filt = filt.astype(str).str.lower().isin(["true", "1", "t"])
            else:
                filt = filt.astype(bool)
            keep_ids = set(adata.var.index[~np.asarray(filt)])
            mask = var_index.isin(keep_ids)
            if mask.sum() == 0:
                warnings.warn(f"[{dataset_id}] kept-gene mask selected 0 genes; using all raw genes")
                mask = np.ones(len(var_index), dtype=bool)
            elif mask.sum() < len(var_index):
                print(f"  [export] restricted to {int(mask.sum())}/{len(var_index)} kept genes "
                      f"(dropped {int(len(var_index) - mask.sum())} filtered)")
            X = X[:, mask]
            genes = genes[mask]
        counts_source = "raw.X"
    else:
        X = adata.X
        if "feature_name" in adata.var.columns:
            genes = pd.Index(adata.var["feature_name"].astype(str))
        else:
            genes = pd.Index(adata.var.index.astype(str))
        counts_source = "X"

    X = sp.csr_matrix(X)
    data = X.data
    sample = data[: min(len(data), 2_000_000)]
    frac_int = float(np.mean(sample == np.round(sample))) if len(sample) else 1.0
    if frac_int < 0.99:
        warnings.warn(
            f"[{dataset_id}] counts source '{counts_source}' is only {frac_int:.1%} "
            "integer-valued — Azimuth expects unnormalized counts; check the h5ad."
        )
    X.data = np.round(data).astype(np.int64)
    X.eliminate_zeros()

    # unique HGNC symbols (Azimuth/Seurat require unique row names)
    dup_mask = genes.duplicated(keep="first")
    n_dup = int(dup_mask.sum())
    if n_dup:
        keep = ~np.asarray(dup_mask)
        X = X[:, keep]
        genes = genes[keep]
        print(f"  [export] dropped {n_dup} duplicate gene symbols (kept first)")

    # unique barcodes
    barcodes = pd.Index(adata.obs.index.astype(str))
    barcode_map = pd.Series(barcodes, index=barcodes)
    if barcodes.duplicated().any():
        counts = barcodes.to_series().groupby(level=0).cumcount()
        uniq = np.where(counts.values == 0, barcodes.values, f"{barcodes.values}__{counts.values + 1}")
        barcode_map = pd.Series(barcodes.values, index=pd.Index(uniq))
        print(f"  [export] uniquified {int((counts.values > 0).sum())} duplicate barcodes")
        barcodes = pd.Index(uniq)

    # 10x-style matrix.mtx is genes (rows) x cells (cols); our X is cells x genes.
    sio.mmwrite(str(mtx_dir / "matrix.mtx"), X.T, field="integer")
    barcodes.to_series().to_csv(mtx_dir / "barcodes.tsv", sep="\t", index=False, header=False)
    pd.DataFrame({"gene": genes.values, "symbol": genes.values}).to_csv(
        mtx_dir / "features.tsv", sep="\t", index=False, header=False
    )
    stats = {
        "counts_source": counts_source,
        "n_cells": int(X.shape[0]),
        "n_genes": int(X.shape[1]),
        "nnz": int(X.nnz),
        "frac_integer_counts": round(frac_int, 6),
        "n_duplicate_symbols_dropped": n_dup,
    }
    print(f"  [export] {stats['n_cells']} cells x {stats['n_genes']} genes "
          f"({stats['nnz']:,} nnz, source={counts_source}) -> {mtx_dir}")
    if stats["n_genes"] < 3000:
        warnings.warn(
            f"[{dataset_id}] only {stats['n_genes']} genes exported (heavy "
            "feature_is_filtered restriction) — reference overlap and mapping "
            "quality may be reduced; review sensitivity before trusting scores."
        )
    return barcode_map, stats


# ---------------------------------------------------------------------------
# R orchestration
# ---------------------------------------------------------------------------
def run_r_inference(
    dataset_id: str,
    mtx_dir: Path,
    out_tsv: Path,
    provenance_json: Path,
    rscript: str = "Rscript",
    threads: int = 8,
    reference: str = "pbmcref",
    future_backend: str = "multicore",
    chunk_size: Optional[int] = None,
    chunk_cells: Optional[int] = None,
    chunked: bool = False,
) -> None:
    """Invoke run_azimuth_pbmcref.R (app-route SCT + author-default mapping).

    Chunking is auto-triggered inside the R script by dataset size (OOM is
    SIGKILL, uncatchable), so giants go chunked up front. Optional overrides
    let you force a chunk size / threshold / forced chunking for tuning.
    """
    if not R_SCRIPT.exists():
        raise FileNotFoundError(f"R script missing: {R_SCRIPT}")
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.setdefault("R_LIBS_USER", str(Path.home() / "Rlib"))
    cmd = [
        rscript, str(R_SCRIPT),
        "--mtx-dir", str(mtx_dir),
        "--out", str(out_tsv),
        "--dataset-id", dataset_id,
        "--threads", str(threads),
        "--future-backend", future_backend,
        "--reference", reference,
        "--provenance", str(provenance_json),
    ]
    if chunk_size is not None:
        cmd += ["--chunk-size", str(chunk_size)]
    if chunk_cells is not None:
        cmd += ["--chunk-cells", str(chunk_cells)]
    if chunked:
        cmd += ["--chunked"]
    print(f"  [R] {' '.join(cmd)}")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env)
    if proc.returncode != 0:
        raise RuntimeError(
            f"[{dataset_id}] RunAzimuth failed (exit {proc.returncode}); see R log above"
        )
    print(f"  [R] finished in {time.perf_counter() - t0:.1f}s")


def load_r_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    if "barcode" not in df.columns or "predicted.celltype.l2" not in df.columns:
        raise ValueError(f"{path} missing barcode/predicted.celltype.l2 columns")
    return df.set_index("barcode")


# ---------------------------------------------------------------------------
# Scoring (mirrors run_panhuman_azimuth.py contract)
# ---------------------------------------------------------------------------
def score_predictions(
    adata: ad.AnnData,
    preds: pd.DataFrame,
    barcode_map: pd.Series,
    dataset_id: str,
    crosswalk: Dict[str, Any],
    cl_graph: Any,
    cl_labels: Dict[str, str],
    keep_mask: pd.Series,
    n_total: int,
    n_dropped_gt: int,
    out_dir: Path,
    results_dir: Path,
    t0: float,
    device: str,
    min_confidence: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Map L2 -> CL, write prediction table, compute flat+hierarchical metrics."""
    # align R predictions to adata.obs order via the exported barcodes
    preds = preds.reindex(barcode_map.index)
    missing = int(preds["predicted.celltype.l2"].isna().sum())
    if missing:
        warnings.warn(f"[{dataset_id}] {missing} barcodes had no R prediction (NaN label)")

    labels = preds["predicted.celltype.l2"].astype(str)
    mapped = labels.map(lambda x: lookup_cl(crosswalk, x))
    cl_ids = pd.Series([m[0] for m in mapped], index=labels.index)
    flags = pd.Series([m[1] for m in mapped], index=labels.index)
    # unmapped due to barcode mismatch (NaN label) -> unassigned bucket
    flags = flags.mask(preds["predicted.celltype.l2"].isna(), "unassigned")

    n_unassigned = int((flags == "unassigned").sum())
    n_unmapped = int((flags == "unmapped").sum())
    n_inconsistent = 0  # pbmcref has no hierarchy-consistency QC; column kept for schema parity

    # keep_mask is indexed by original obs barcodes; exported barcodes may be
    # uniquified. barcode_map is positionally aligned with adata.obs by
    # construction, so align positionally (never label-based: obs index may
    # contain duplicates).
    obs_aligned = adata.obs
    keep_aligned = pd.Series(np.asarray(keep_mask), index=cl_ids.index)
    if len(keep_aligned) != len(obs_aligned):
        raise RuntimeError(
            f"[{dataset_id}] barcode/prediction length mismatch: "
            f"{len(keep_aligned)} vs {len(obs_aligned)}"
        )
    eval_mask = keep_aligned & (flags == "ok")
    n_evaluated = int(eval_mask.sum())
    print(
        f"  GT kept: {int(keep_mask.sum())}, dropped: {n_dropped_gt}, "
        f"unassigned(Unknown): {n_unassigned}, unmapped: {n_unmapped}, evaluated: {n_evaluated}"
    )
    if n_unmapped:
        bad = sorted(labels[flags == "unmapped"].unique())
        warnings.warn(f"[{dataset_id}] unmapped L2 labels (counted, not scored): {bad}")

    conf = pd.to_numeric(preds.get("predicted.celltype.l2.score"), errors="coerce")

    pred_df = pd.DataFrame(
        {
            "barcode": pd.Series(cl_ids.index).map(barcode_map).astype(str).values,
            "dataset": dataset_id,
            "azimuth_level": LEVEL,
            "azimuth_label": labels.values,
            "pred_cl_id": cl_ids.values,
            "pred_cl_label": cl_ids.map(cl_labels).values,
            "confidence": conf.values,
            "qc_flag": flags.values,
            "predicted_l1": preds.get("predicted.celltype.l1", pd.Series(index=preds.index, dtype=object)).values,
            "l1_confidence": pd.to_numeric(preds.get("predicted.celltype.l1.score"), errors="coerce").values,
            "predicted_l3": preds.get("predicted.celltype.l3", pd.Series(index=preds.index, dtype=object)).values,
            "l3_confidence": pd.to_numeric(preds.get("predicted.celltype.l3.score"), errors="coerce").values,
            "mapping_score": pd.to_numeric(preds.get("mapping.score"), errors="coerce").values,
            "gt_status": obs_aligned["gt_status"].values,
            "true_cl_id": obs_aligned["true_cl_id"].values,
            "true_cl_label": obs_aligned["true_cl_label"].values,
        }
    )
    pred_path = ev.write_predictions(pred_df, out_dir / f"{dataset_id}_{LEVEL}")
    print(f"  Predictions -> {pred_path}")

    rows: List[Dict[str, Any]] = [
        _score_mask(
            cl_ids=cl_ids, eval_mask=eval_mask, obs_aligned=obs_aligned,
            dataset_id=dataset_id, subset="primary", suffix="",
            min_confidence=float("nan"), n_lowconf_dropped=0,
            n_total=n_total, n_dropped_gt=n_dropped_gt,
            n_unassigned=n_unassigned, n_inconsistent=n_inconsistent, n_unmapped=n_unmapped,
            cl_graph=cl_graph, cl_labels=cl_labels,
            out_dir=out_dir, results_dir=results_dir, t0=t0, device=device,
        )
    ]
    if min_confidence is not None:
        hi_mask = eval_mask & conf.reindex(cl_ids.index).ge(min_confidence).fillna(False)
        n_lowconf = int(eval_mask.sum() - hi_mask.sum())
        print(f"  confidence sensitivity (>={min_confidence:g}): kept {int(hi_mask.sum())}, dropped {n_lowconf}")
        rows.append(
            _score_mask(
                cl_ids=cl_ids, eval_mask=hi_mask, obs_aligned=obs_aligned,
                dataset_id=dataset_id, subset=f"conf_ge_{min_confidence:g}", suffix=f"_conf{min_confidence:g}",
                min_confidence=min_confidence, n_lowconf_dropped=n_lowconf,
                n_total=n_total, n_dropped_gt=n_dropped_gt,
                n_unassigned=n_unassigned, n_inconsistent=n_inconsistent, n_unmapped=n_unmapped,
                cl_graph=cl_graph, cl_labels=cl_labels,
                out_dir=out_dir, results_dir=results_dir, t0=t0, device=device,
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
    subset: str,
    suffix: str,
    min_confidence: float,
    n_lowconf_dropped: int,
    n_total: int,
    n_dropped_gt: int,
    n_unassigned: int,
    n_inconsistent: int,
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
        "level": LEVEL,
        "subset": subset,
        "min_confidence": min_confidence,
        "n_total": n_total,
        "n_dropped_gt": n_dropped_gt,
        "n_unassigned": n_unassigned,
        "n_inconsistent": n_inconsistent,
        "n_unmapped": n_unmapped,
        "n_lowconf_dropped": n_lowconf_dropped,
        "n_evaluated": n_evaluated,
    }
    if n_evaluated == 0:
        warnings.warn(f"{dataset_id}/{LEVEL}/{subset}: no cells to evaluate.")
        base.update({
            "flat_accuracy": np.nan, "flat_macro_f1": np.nan, "flat_micro_f1": np.nan,
            "hF1": np.nan, "macro_hF1": np.nan, "hR": np.nan, "hP": np.nan,
            "hierarchical_accuracy": np.nan, "cl_root": ev.CL_ROOT_HEMATOPOIETIC,
            "device": device, "runtime_s": np.nan,
        })
        return base

    y_true = obs_aligned["true_cl_id"].astype(str).values[np.asarray(eval_mask)]
    y_pred = cl_ids.astype(str).values[np.asarray(eval_mask)]
    labels = sorted(np.unique(np.concatenate([y_true, y_pred])))

    flat = ev.compute_flat_metrics(y_true, y_pred, labels=labels)
    hier = ev.compute_hierarchical_metrics(y_true, y_pred, cl_graph, root=ev.CL_ROOT_HEMATOPOIETIC)

    per_class_flat_path = ev.write_per_class_flat(
        flat["classification_report"],
        results_dir / "per_class_metrics" / METHOD / f"{dataset_id}_{LEVEL}{suffix}_flat.tsv",
    )
    per_class_hier = ev.per_class_hierarchical_metrics(
        y_true, y_pred, cl_graph, root=ev.CL_ROOT_HEMATOPOIETIC
    )
    per_class_hier_path = (
        results_dir / "per_class_metrics" / METHOD / f"{dataset_id}_{LEVEL}{suffix}_hierarchical.tsv"
    )
    per_class_hier_path.parent.mkdir(parents=True, exist_ok=True)
    per_class_hier.to_csv(per_class_hier_path, sep="\t", index=False)
    cm_path = ev.write_confusion_matrix(
        flat["confusion_matrix"], flat["labels"],
        results_dir / "confusion" / METHOD / f"{dataset_id}_{LEVEL}{suffix}.tsv",
    )
    print(f"  Per-class flat -> {per_class_flat_path}")
    print(f"  Confusion matrix -> {cm_path}")

    base.update({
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
    })
    return base


# ---------------------------------------------------------------------------
# Per-dataset pipeline
# ---------------------------------------------------------------------------
def prepare_ground_truth(adata: ad.AnnData, dataset_id: str, cl_labels: Dict[str, str],
                         gt_audit: pd.DataFrame, include_ery_pl: bool):
    if "cell_type_ontology_term_id" not in adata.obs.columns:
        raise KeyError(f"{dataset_id}: obs missing 'cell_type_ontology_term_id' (CELLxGENE h5ad required)")
    if "cell_type" not in adata.obs.columns:
        adata.obs["cell_type"] = (
            adata.obs["cell_type_ontology_term_id"].map(cl_labels).fillna("unknown")
        )
    adata.obs["true_cl_id"] = adata.obs["cell_type_ontology_term_id"].apply(normalize_cl_id)
    adata.obs["true_cl_label"] = adata.obs["true_cl_id"].map(cl_labels)
    keep_mask = apply_gt_policy(adata, gt_audit, include_ery_pl=include_ery_pl)
    return keep_mask


def process_dataset(
    dataset_id: str,
    h5ad_path: Path,
    out_dir: Path,
    raw_dir: Path,
    scratch_dir: Path,
    results_dir: Path,
    gt_audit: pd.DataFrame,
    cl_graph: Any,
    cl_labels: Dict[str, str],
    crosswalk: Dict[str, Any],
    threads: int = 8,
    reference: str = "pbmcref",
    rscript: str = "Rscript",
    include_ery_pl: bool = False,
    min_confidence: Optional[float] = None,
    skip_r: bool = False,
    keep_mtx: bool = False,
    export_only: bool = False,
    future_backend: str = "multicore",
    chunk_size: Optional[int] = None,
    chunk_cells: Optional[int] = None,
    chunked: bool = False,
) -> List[Dict[str, Any]]:
    """Run the full pbmcref pipeline on one dataset (export -> R -> score)."""
    t0 = time.perf_counter()
    h5ad_path = Path(h5ad_path)
    print(f"\n[{dataset_id}] Loading {h5ad_path} ...")
    adata = ad.read_h5ad(h5ad_path)
    print(f"  {adata.n_obs} cells x {adata.n_vars} genes")

    keep_mask = prepare_ground_truth(adata, dataset_id, cl_labels, gt_audit, include_ery_pl)
    n_total = int(adata.n_obs)
    n_dropped_gt = int((~keep_mask).sum())

    mtx_dir = Path(scratch_dir) / dataset_id
    raw_tsv = Path(raw_dir) / f"{dataset_id}_predictions.tsv"
    raw_prov = Path(raw_dir) / f"{dataset_id}_provenance.json"

    barcode_map, export_stats = export_counts_mtx(adata, dataset_id, mtx_dir)
    if export_only:
        print(f"  [export-only] mtx at {mtx_dir}")
        return []

    if not skip_r:
        run_r_inference(
            dataset_id=dataset_id, mtx_dir=mtx_dir, out_tsv=raw_tsv,
            provenance_json=raw_prov, rscript=rscript, threads=threads, reference=reference,
            future_backend=future_backend, chunk_size=chunk_size,
            chunk_cells=chunk_cells, chunked=chunked,
        )
    elif not raw_tsv.exists():
        raise FileNotFoundError(f"--skip-r but no R predictions at {raw_tsv}")

    if not keep_mtx and mtx_dir.exists():
        shutil.rmtree(mtx_dir)
        print(f"  [cleanup] removed mtx scratch {mtx_dir}")

    preds = load_r_predictions(raw_tsv)
    if len(preds) != n_total:
        warnings.warn(
            f"[{dataset_id}] R returned {len(preds)} predictions for {n_total} cells"
        )

    # free the heavy matrix before scoring
    del adata.X
    try:
        adata.raw = None
    except Exception:
        pass

    rows = score_predictions(
        adata=adata, preds=preds, barcode_map=barcode_map, dataset_id=dataset_id,
        crosswalk=crosswalk, cl_graph=cl_graph, cl_labels=cl_labels, keep_mask=keep_mask,
        n_total=n_total, n_dropped_gt=n_dropped_gt,
        out_dir=out_dir, results_dir=results_dir, t0=t0, device=f"CPU(threads={threads})",
        min_confidence=min_confidence,
    )
    return rows


# ---------------------------------------------------------------------------
# Manifest helpers (same as run_panhuman_azimuth.py)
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
    ap.add_argument("--reference", default="pbmcref",
                    help="Azimuth reference name (default: pbmcref).")
    ap.add_argument("--future-backend", default="multicore",
                    choices=["multicore", "multisession", "sequential"],
                    help="future parallel backend for the R step (default: multicore "
                         "fork+CoW; multisession PSOCK workers OOM on large datasets).")
    ap.add_argument("--chunk-size", type=int, default=None,
                    help="cells per chunk when chunking is active (default in R: 100000).")
    ap.add_argument("--chunk-cells", type=int, default=None,
                    help="auto-chunk threshold on n_cells (default in R: 300000).")
    ap.add_argument("--chunked", action="store_true",
                    help="force chunked mapping even for small datasets.")
    ap.add_argument("--rscript", default=os.environ.get("RSCRIPT", "Rscript"),
                    help="Rscript binary (default: $RSCRIPT or 'Rscript').")
    ap.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 8),
                    help="future workers for Seurat (default: min(16, nproc)).")
    ap.add_argument("--test17-dir", type=Path, default=DEFAULT_TEST17_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                    help="Output directory for prediction tables (parquet).")
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR,
                    help="Directory for raw R prediction TSVs + per-dataset provenance.")
    ap.add_argument("--scratch-dir", type=Path, default=DEFAULT_SCRATCH_DIR,
                    help="Directory for temporary mtx exports (deleted after each dataset).")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR,
                    help="Directory with cl.obo cache.")
    ap.add_argument("--crosswalk", type=Path, default=CROSSWALK_PATH)
    ap.add_argument("--include-ery-pl", action="store_true",
                    help="Sensitivity: include erythrocyte/platelet GT cells.")
    ap.add_argument("--min-confidence", type=float, default=None,
                    help="Optional sensitivity: additionally score cells with "
                         "predicted.celltype.l2.score >= THR (no author-default "
                         "threshold exists for pbmcref; primary rows unfiltered).")
    ap.add_argument("--cl-root", default=ev.CL_ROOT_HEMATOPOIETIC)
    ap.add_argument("--skip-r", action="store_true",
                    help="Reuse existing R prediction TSV (no export / no R run).")
    ap.add_argument("--export-only", action="store_true",
                    help="Only export the mtx triplet (debug); no R, no scoring.")
    ap.add_argument("--keep-mtx", action="store_true",
                    help="Keep the mtx scratch export after the R step.")
    ap.add_argument("--skip-existing", action="store_true",
                    help="Skip datasets whose prediction parquet already exists.")
    ap.add_argument("--aggregate-only", action="store_true",
                    help="Skip inference; recompute aggregate metrics only.")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.aggregate_only:
        run_aggregate(args.results_dir)
        return 0

    if args.dataset_manifest is None and (args.dataset_id is None or args.h5ad is None):
        print("ERROR: either --dataset-manifest or both --dataset-id and --h5ad are required.",
              file=sys.stderr)
        return 2

    if shutil.which(args.rscript) is None and not Path(args.rscript).exists():
        print(f"ERROR: Rscript not found: {args.rscript}", file=sys.stderr)
        return 2

    print("Loading CL DAG ...")
    cl_graph, cl_labels = ev.load_cl_graph(
        args.models_dir, root=args.cl_root, restrict_to_root_subtree=True
    )
    print(f"  CL graph: {cl_graph.number_of_nodes()} nodes, {cl_graph.number_of_edges()} edges")

    gt_audit = load_gt_audit()
    crosswalk = load_crosswalk(args.crosswalk)
    n_cw = sum(1 for v in crosswalk["__exact__"].values() if v)
    print(f"Crosswalk: {len(crosswalk['__exact__'])} L2 labels ({n_cw} with CL IDs)")


    if args.dataset_manifest is not None:
        manifest = load_manifest(args.dataset_manifest)
        manifest["_manifest_dir"] = args.dataset_manifest.parent
        datasets = [
            (row["dataset_id"], resolve_h5ad_path(row, args.test17_dir))
            for _, row in manifest.iterrows()
        ]
    else:
        datasets = [(args.dataset_id, args.h5ad)]

    for dataset_id, h5ad_path in datasets:
        if args.skip_existing and (args.out_dir / f"{dataset_id}_{LEVEL}.parquet").exists():
            print(f"[{dataset_id}] predictions exist; skipping.")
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
                out_dir=args.out_dir,
                raw_dir=args.raw_dir,
                scratch_dir=args.scratch_dir,
                results_dir=args.results_dir,
                gt_audit=gt_audit,
                cl_graph=cl_graph,
                cl_labels=cl_labels,
                crosswalk=crosswalk,
                threads=args.threads,
                reference=args.reference,
                rscript=args.rscript,
                include_ery_pl=args.include_ery_pl,
                min_confidence=args.min_confidence,
                skip_r=args.skip_r,
                keep_mtx=args.keep_mtx,
                export_only=args.export_only,
                future_backend=args.future_backend,
                chunk_size=args.chunk_size,
                chunk_cells=args.chunk_cells,
                chunked=args.chunked,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR processing {dataset_id}: {exc}", file=sys.stderr)
            if os.environ.get("BENCHMARK_RAISE_ON_ERROR"):
                raise
            continue

    run_aggregate(args.results_dir)
    print("\nDone.")
    return 0


def run_aggregate(results_dir: Path) -> None:
    metrics_path = Path(results_dir) / "metrics_per_dataset.tsv"
    if not metrics_path.exists():
        print(f"No per-dataset metrics at {metrics_path}; skipping aggregate.")
        return
    try:
        df = pd.read_csv(metrics_path, sep="\t")
        df = df[df["method"] == METHOD] if "method" in df.columns else df
        subsets = sorted(df["subset"].dropna().unique().tolist()) or ["primary"]
    except Exception:
        subsets = ["primary"]
    for subset in subsets:
        print(f"\nAggregating {LEVEL}/{subset} metrics from {metrics_path} ...")
        try:
            agg = ev.compute_aggregate_metrics(metrics_path, METHOD, LEVEL, subset=subset)
        except ValueError as exc:
            print(f"  WARNING: could not compute aggregate metrics: {exc}")
            continue
        agg_path = ev.write_aggregate_metrics(agg, Path(results_dir) / "metrics_aggregate.tsv")
        print(f"  Aggregate metrics -> {agg_path}")


if __name__ == "__main__":
    raise SystemExit(main())
