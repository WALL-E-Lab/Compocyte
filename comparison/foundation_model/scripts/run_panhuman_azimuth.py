#!/usr/bin/env python3
"""Run the Azimuth Pan-human native classifier on the extended PBMC test datasets.

This script implements the protocol from
``docs/pretrained_outofbox_benchmark_implementation.md`` §3.2:

1. Load each test h5ad and ensure ``var["feature_name"]`` gene symbols.
2. Run ``panhumanpy.AzimuthNN`` (model ``v1``) out-of-the-box, GPU only.
3. Convert native ``azimuth_fine`` (primary) and/or ``azimuth_broad``
   (sensitivity) labels to CL IDs with the author's versioned mapper
   (``map_to_cell_ontology(..., include_cl_id=True)``); the frozen crosswalk
   ``mappings/panhuman_cl_crosswalk_v1.csv`` is a consistency audit.
4. Apply the shared ground-truth audit / drop policy.
5. Compute flat + hierarchical metrics and write predictions, per-class tables,
   confusion matrices, and the benchmark metrics TSVs.

Example
-------
Run on a single dataset:

    python run_panhuman_azimuth.py \\
        --dataset-id Heimlich \\
        --h5ad data/test17/Heimlich.h5ad \\
        --level fine

Run on all datasets via a manifest (used by the companion bash script):

    python run_panhuman_azimuth.py \\
        --dataset-manifest data/test17_datasets.csv \\
        --level fine

Aggregate after all per-dataset runs:

    python run_panhuman_azimuth.py --aggregate-only --level fine
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Optional heavy dependencies -- fail with a helpful message if missing.
# ---------------------------------------------------------------------------
try:
    import scanpy as sc
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "scanpy is required to run Azimuth Pan-human inference. "
        "Install the project environment: pip install -e '.[all]' "
        "or at minimum: pip install anndata==0.12.11 scanpy==1.12.1"
    ) from exc

try:
    from panhumanpy import AzimuthNN
except ImportError:  # pragma: no cover
    AzimuthNN = None

try:
    from panhumanpy.ANNotate_tools import map_to_cell_ontology as _live_map_fn
except ImportError:  # pragma: no cover
    _live_map_fn = None

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import evaluate_flat_and_hierarchical as ev  # noqa: E402

METHOD = "panhuman_azimuth"
DEFAULT_LEVELS = ("fine",)
# Native hierarchy levels, coarse -> specific. "both" (CLI) runs all three
# from a single inference pass: fine (primary) + medium/broad (sensitivity).
ALL_LEVELS = ("fine", "medium", "broad")

DEFAULT_TEST17_DIR = HERE.parent / "data" / "test17"
DEFAULT_OUT_DIR = HERE.parent / "predictions" / METHOD
DEFAULT_RESULTS_DIR = HERE.parent / "results"
DEFAULT_MODELS_DIR = HERE.parent / "models"
CROSSWALK_PATH = HERE.parent / "mappings" / "panhuman_cl_crosswalk_v1.csv"
GT_AUDIT_PATH = HERE.parent / "mappings" / "gt_cl_audit.csv"


# ---------------------------------------------------------------------------
# GPU setup (benchmark policy: GPU-only)
# ---------------------------------------------------------------------------
def setup_gpu(require_gpu: bool = True) -> List[str]:
    """Ensure TensorFlow sees a GPU; enable memory growth and log devices.

    The whole pretrained benchmark runs on GPU only. With
    ``require_gpu=True`` (default) this raises instead of silently falling
    back to CPU.
    """
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError(
            "tensorflow is required for Azimuth Pan-human inference."
        ) from exc

    gpus = tf.config.list_physical_devices("GPU")
    names = [g.name for g in gpus]
    print(f"  TensorFlow {tf.__version__}; GPU devices: {names or 'NONE'}")
    if require_gpu and not gpus:
        raise RuntimeError(
            "No GPU visible to TensorFlow (GPU-only benchmark policy). "
            "Check CUDA_VISIBLE_DEVICES / nvidia-smi and the "
            "tensorflow[and-cuda] install. Override with --allow-cpu."
        )
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:  # already initialized; ignore
            pass
    return names


# ---------------------------------------------------------------------------
# CL / ontology helpers
# ---------------------------------------------------------------------------
def normalize_cl_id(x: Any) -> Optional[str]:
    """Normalize a CL identifier to ``CL:0000000`` form.

    Accepts CURIEs, numeric strings, OBO URLs, pandas NA, etc.
    Returns ``None`` for missing / non-CL values.
    """
    if pd.isna(x):
        return None
    s = str(x).strip()
    if not s or s.lower() in ("nan", "none", "unknown", ""):
        return None
    # OBO URL -> CURIE
    if "purl.obolibrary.org/obo/" in s:
        tail = s.split("/")[-1]
        s = tail.replace("_", ":")
    if s.startswith("CL_"):
        s = s.replace("CL_", "CL:", 1)
    if s.isdigit():
        s = f"CL:{int(s):07d}"
    if not s.startswith("CL:"):
        return None
    return s


# ---------------------------------------------------------------------------
# Crosswalk helpers
# ---------------------------------------------------------------------------
def load_panhuman_crosswalk(path: Path = CROSSWALK_PATH) -> pd.DataFrame:
    """Load the frozen Pan-human -> CL crosswalk.

    The file contains one row per annotation label. The same label string can
    appear at different granularity levels in the native output; we keep the
    level-agnostic ``Annotation_Label -> CL_ID`` map plus the relation column
    for diagnostics.
    """
    df = pd.read_csv(path)
    required = {"Annotation_Label", "CL_ID", "CL_Label", "CL_Match"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Crosswalk {path} missing columns: {missing}")
    return df


def build_label_to_cl_map(crosswalk: pd.DataFrame) -> Dict[str, str]:
    """Mapping from Pan-human annotation label to CL ID."""
    # Remove duplicated labels if any; first wins (crosswalk is versioned).
    cw = crosswalk.drop_duplicates(subset=["Annotation_Label"], keep="first")
    return cw.set_index("Annotation_Label")["CL_ID"].astype(str).to_dict()


def map_azimuth_to_cl(
    labels: pd.Series,
    label_to_cl: Dict[str, str],
    live_cl_ids: Optional[pd.Series] = None,
    consistency: Optional[pd.Series] = None,
) -> Tuple[pd.Series, pd.Series]:
    """Map a series of azimuth labels to CL IDs and QC flags.

    Author-compliant mapping (panhumanpy ``map_to_cell_ontology`` semantics):

    * ``live_cl_ids`` — the ``{level}_CL_ID`` column produced by the author's
      own versioned mapper — is the authoritative CL source. ``label_to_cl``
      (frozen ``mappings/panhuman_cl_crosswalk_v1.csv``) is used only as a
      consistency audit (mismatches warn, live wins).
    * ``Unassigned`` (author QC label) → flag ``unassigned`` (QC-drop).
    * Boolean-``False`` labels (``full_consistent_hierarchy == False``:
      refinement produced no consistent hierarchy, e.g. frequent on Seq-Well
      Wilk) → flag ``inconsistent`` (QC-drop, counted separately from
      ``unmapped`` so crosswalk gaps stay interpretable).
    * Live ``unmapped`` → flag ``unmapped`` (counted, audited).

    Returns
    -------
    cl_ids : pd.Series
        CL ID or ``None`` for unassigned / inconsistent / unmapped.
    flags : pd.Series
        One of ``ok``, ``unassigned``, ``inconsistent``, ``unmapped``.
    """
    labels_str = labels.astype(str)
    lowered = labels_str.str.strip().str.lower()

    out = pd.Series(index=labels.index, dtype=object)
    flags = pd.Series(["ok"] * len(labels), index=labels.index)

    unassigned_mask = lowered == "unassigned"
    false_mask = lowered.isin(["false", "none", "nan"]) | labels.isna()
    if consistency is not None:
        try:
            false_mask = false_mask | (~consistency.astype(bool))
        except Exception:
            pass

    out[unassigned_mask | false_mask] = None
    flags[unassigned_mask] = "unassigned"
    flags[false_mask & ~unassigned_mask] = "inconsistent"

    rest = ~(unassigned_mask | false_mask)
    if live_cl_ids is not None:
        live = live_cl_ids.reindex(labels.index).astype(str)
        live_unmapped = live.str.strip().str.lower() == "unmapped"
        out[rest] = live[rest].mask(live_unmapped[rest], None)
        flags[rest] = np.where(live_unmapped[rest], "unmapped", "ok")
    else:
        mapped = labels[rest].map(label_to_cl)
        out[rest] = mapped
        flags[rest] = mapped.notna().map({True: "ok", False: "unmapped"})
    return out, flags


def audit_live_vs_frozen(
    labels: pd.Series,
    live_cl_ids: pd.Series,
    label_to_cl: Dict[str, str],
    dataset_id: str,
    level: str,
) -> None:
    """Warn if the live author map and the frozen crosswalk ever disagree."""
    check = labels.dropna().astype(str)
    check = check[~check.str.strip().str.lower().isin(["unassigned", "false", "none", "nan"])]
    check = check[~check.index.duplicated()]
    uniq = pd.Series(check.unique())
    n_mismatch = 0
    for lab in uniq:
        frozen = label_to_cl.get(lab)
        # live value for this label: first occurrence in the series
        idx = check[check == lab].index[0]
        lv = str(live_cl_ids.loc[idx]) if idx in live_cl_ids.index else "unmapped"
        if lv.lower() == "unmapped":
            continue  # crosswalk gaps are reported as unmapped, not mismatches
        if frozen is None or str(frozen) != lv:
            n_mismatch += 1
            if n_mismatch <= 10:
                warnings.warn(
                    f"[{dataset_id}/{level}] live-vs-frozen CL mismatch for "
                    f"{lab!r}: live={lv} frozen={frozen}"
                )
    if n_mismatch:
        warnings.warn(
            f"[{dataset_id}/{level}] {n_mismatch} live-vs-frozen mismatches "
            f"(live author map used for scoring)."
        )


# ---------------------------------------------------------------------------
# Data loading and GT audit
# ---------------------------------------------------------------------------
def ensure_feature_name(adata: sc.AnnData) -> None:
    """Guarantee that ``adata.var["feature_name"]`` contains gene symbols."""
    if "feature_name" in adata.var.columns:
        # Make sure there are no missing values; fall back to var_names if so.
        if adata.var["feature_name"].isna().any():
            adata.var["feature_name"] = adata.var["feature_name"].fillna(
                adata.var.index.astype(str)
            )
        return
    # No explicit feature_name column: use var index if it looks like symbols.
    adata.var["feature_name"] = adata.var.index.astype(str)


def load_gt_audit(path: Path = GT_AUDIT_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"original_label", "cl_id", "status"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"GT audit {path} missing columns: {missing}")
    return df


def apply_gt_policy(
    adata: sc.AnnData,
    audit: pd.DataFrame,
    include_ery_pl: bool = False,
) -> pd.Series:
    """Return boolean mask of cells kept for evaluation.

    The audit ``status`` column is ``keep | drop | ery_pl``. Primary analysis
    keeps only ``keep``; sensitivity includes ``ery_pl``.
    """
    status_map = audit.set_index("original_label")["status"].to_dict()
    statuses = adata.obs["cell_type"].astype(str).map(status_map)
    adata.obs["gt_status"] = statuses.fillna("unknown")

    keep_statuses = {"keep", "ery_pl"} if include_ery_pl else {"keep"}
    return adata.obs["gt_status"].isin(keep_statuses)


# ---------------------------------------------------------------------------
# Pan-human inference
# ---------------------------------------------------------------------------
def run_azimuth_inference(
    adata: sc.AnnData,
    eval_batch_size: int = 8192,
):
    """Run the Pan-human ``AzimuthNN`` pipeline once (all levels annotated).

    A single construction annotates ``azimuth_broad/medium/fine`` (plus
    ``final_level_labels``/``final_level_confidence`` and the hierarchy
    audit columns) in place on ``adata.obs``. Returns the fitted object so
    each level can then be mapped to CL without re-running inference.
    """
    if AzimuthNN is None:
        raise RuntimeError(
            "panhumanpy is not installed. Install with:\n"
            "    pip install panhumanpy==1.0.0\n"
            "or provide pre-computed azimuth predictions via --predictions-tsv."
        )

    nn = AzimuthNN(
        adata,
        feature_names_col="feature_name",
        eval_batch_size=eval_batch_size,
    )
    return nn


def map_level_to_cl(
    adata: sc.AnnData,
    nn,
    level: str,
    dataset_id: str = "?",
) -> Tuple[str, str, str]:
    """Map one native level (``azimuth_{level}``) to CL IDs (author map).

    Returns
    -------
    pred_col, cl_col, flag_col : str
        Column names added to ``adata.obs``.
    """
    pred_col = f"azimuth_{level}"
    cl_col = f"{pred_col}_cl_id"
    flag_col = f"{pred_col}_flag"
    score_col = f"{pred_col}_score"

    if pred_col not in adata.obs.columns:
        raise KeyError(
            f"{dataset_id}: expected native column '{pred_col}' missing. "
            f"Available: {[c for c in adata.obs.columns if c.startswith('azimuth')]}"
        )

    # Author-native outputs written in place by the pipeline.
    consistency = None
    if "full_consistent_hierarchy" in adata.obs.columns:
        consistency = adata.obs["full_consistent_hierarchy"]
    final_labels = adata.obs.get("final_level_labels")
    final_conf = adata.obs.get("final_level_confidence")

    # The native object annotates adata.obs in place. Try several likely score
    # column names; the author's calibrated confidence comes first.
    possible_scores = [
        "final_level_confidence",  # panhumanpy v1 calibrated confidence
        f"{pred_col}_score",
        f"{pred_col}_prob",
        f"{pred_col}_calibrated_prob",
        f"{pred_col}_max_prob",
    ]

    # Author's versioned CL map (live, from the installed package) is the
    # authoritative CL source per the panhumanpy docs
    # (AzimuthNN.map_to_cell_ontology / annotate -mcl ... -clid).
    live_cl_ids: Optional[pd.Series] = None
    try:
        nn.map_to_cell_ontology(pred_col, include_cl_id=True)
        live_col = f"{pred_col}_CL_ID"
        if live_col in nn.cells_meta.columns:
            live_cl_ids = nn.cells_meta[live_col]
            # cells_meta normally shares the query index; realign defensively.
            if not live_cl_ids.index.equals(adata.obs.index):
                if len(live_cl_ids) == len(adata.obs):
                    live_cl_ids = pd.Series(
                        live_cl_ids.values, index=adata.obs.index
                    )
        elif live_col in adata.obs.columns:
            live_cl_ids = adata.obs[live_col]
    except Exception as exc:  # noqa: BLE001
        warnings.warn(
            f"panhumanpy map_to_cell_ontology failed ({exc}); "
            "falling back to frozen crosswalk."
        )

    crosswalk = load_panhuman_crosswalk()
    label_to_cl = build_label_to_cl_map(crosswalk)
    if live_cl_ids is not None:
        audit_live_vs_frozen(
            adata.obs[pred_col], live_cl_ids, label_to_cl,
            getattr(adata, "uns", {}).get("dataset_id", "?"), level,
        )
    cl_ids, flags = map_azimuth_to_cl(
        adata.obs[pred_col], label_to_cl,
        live_cl_ids=live_cl_ids, consistency=consistency,
    )
    adata.obs[cl_col] = cl_ids
    adata.obs[flag_col] = flags

    # Confidence: prefer a shipped score column, else leave NaN.
    found_score = None
    for c in possible_scores:
        if c in adata.obs.columns:
            found_score = c
            break
    if found_score:
        adata.obs[score_col] = pd.to_numeric(adata.obs[found_score], errors="coerce")
    else:
        adata.obs[score_col] = np.nan

    return pred_col, cl_col, flag_col


def run_azimuth_nn(
    adata: sc.AnnData,
    level: str,
    eval_batch_size: int = 8192,
) -> Tuple[str, str, str]:
    """Run ``AzimuthNN`` inference and map one level to CL (legacy wrapper)."""
    nn = run_azimuth_inference(adata, eval_batch_size=eval_batch_size)
    return map_level_to_cl(adata, nn, level)


def attach_precomputed_predictions(
    adata: sc.AnnData,
    predictions_tsv: Path,
    level: str,
) -> Tuple[str, str, str]:
    """Attach azimuth predictions from a pre-computed TSV/Parquet file.

    Useful when ``panhumanpy`` must be run in a separate environment. The file
    must contain at least ``barcode`` and ``azimuth_{level}`` columns.
    """
    pred_col = f"azimuth_{level}"
    cl_col = f"{pred_col}_cl_id"
    flag_col = f"{pred_col}_flag"
    score_col = f"{pred_col}_score"

    if predictions_tsv.suffix == ".parquet":
        pred_df = pd.read_parquet(predictions_tsv)
    else:
        pred_df = pd.read_csv(predictions_tsv, sep="\t")

    if "barcode" not in pred_df.columns:
        raise ValueError("Pre-computed predictions must contain a 'barcode' column.")
    pred_df = pred_df.set_index("barcode")

    # Ensure adata.obs index matches the barcode index.
    adata.obs[pred_col] = pred_df.reindex(adata.obs.index)[pred_col].astype(str)
    if score_col in pred_df.columns:
        adata.obs[score_col] = pd.to_numeric(
            pred_df.reindex(adata.obs.index)[score_col], errors="coerce"
        )
    else:
        adata.obs[score_col] = np.nan

    crosswalk = load_panhuman_crosswalk()
    label_to_cl = build_label_to_cl_map(crosswalk)
    cl_ids, flags = map_azimuth_to_cl(adata.obs[pred_col], label_to_cl)
    adata.obs[cl_col] = cl_ids
    adata.obs[flag_col] = flags

    return pred_col, cl_col, flag_col


# ---------------------------------------------------------------------------
# Per-dataset processing
# ---------------------------------------------------------------------------
def process_dataset(
    dataset_id: str,
    h5ad_path: Path,
    level: str,
    out_dir: Path,
    results_dir: Path,
    models_dir: Path,
    gt_audit: pd.DataFrame,
    cl_graph: Any,
    cl_labels: Dict[str, str],
    eval_batch_size: int = 8192,
    include_ery_pl: bool = False,
    predictions_tsv: Optional[Path] = None,
    device: str = "CPU",
    min_confidence: Optional[float] = None,
) -> Dict[str, Any]:
    """Run Pan-human on one dataset and write all outputs (single level)."""
    rows = process_dataset_levels(
        dataset_id=dataset_id,
        h5ad_path=h5ad_path,
        levels=[level],
        out_dir=out_dir,
        results_dir=results_dir,
        models_dir=models_dir,
        gt_audit=gt_audit,
        cl_graph=cl_graph,
        cl_labels=cl_labels,
        eval_batch_size=eval_batch_size,
        include_ery_pl=include_ery_pl,
        predictions_tsv=predictions_tsv,
        device=device,
        min_confidence=min_confidence,
    )
    return rows[0]


def process_dataset_levels(
    dataset_id: str,
    h5ad_path: Path,
    levels: List[str],
    out_dir: Path,
    results_dir: Path,
    models_dir: Path,
    gt_audit: pd.DataFrame,
    cl_graph: Any,
    cl_labels: Dict[str, str],
    eval_batch_size: int = 8192,
    include_ery_pl: bool = False,
    predictions_tsv: Optional[Path] = None,
    device: str = "CPU",
    min_confidence: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Run Pan-human on one dataset for all requested levels.

    Inference (``AzimuthNN``) runs ONCE per dataset; each level is then
    mapped to CL (author live map + frozen audit) and scored independently.
    Returns one metrics row per level, in ``levels`` order.
    """
    out_dir, results_dir = Path(out_dir), Path(results_dir)
    h5ad_path = Path(h5ad_path)
    print(f"\n[{dataset_id}] Loading {h5ad_path} ...")
    t0 = time.perf_counter()
    adata = sc.read_h5ad(h5ad_path)
    print(f"  {adata.n_obs} cells x {adata.n_vars} genes loaded in {time.perf_counter() - t0:.1f}s")

    ensure_feature_name(adata)

    # Normalise ground truth.
    if "cell_type_ontology_term_id" not in adata.obs.columns:
        raise KeyError(
            f"{dataset_id}: obs is missing 'cell_type_ontology_term_id'. "
            "CELLxGENE-style h5ad required."
        )
    if "cell_type" not in adata.obs.columns:
        # Fallback: derive label from CL ID if possible, else fail.
        adata.obs["cell_type"] = adata.obs["cell_type_ontology_term_id"].map(
            cl_labels
        ).fillna("unknown")

    adata.obs["true_cl_id"] = adata.obs["cell_type_ontology_term_id"].apply(
        normalize_cl_id
    )
    adata.obs["true_cl_label"] = adata.obs["true_cl_id"].map(cl_labels)

    # Apply GT drop policy.
    keep_mask = apply_gt_policy(adata, gt_audit, include_ery_pl=include_ery_pl)
    n_total = int(adata.n_obs)
    n_dropped_gt = int((~keep_mask).sum())

    # Run Pan-human inference ONCE per dataset (all levels annotated in one
    # pass), or attach pre-computed predictions per level (cheap, no model).
    nn = None
    if predictions_tsv is None:
        t_inf = time.perf_counter()
        nn = run_azimuth_inference(adata, eval_batch_size=eval_batch_size)
        print(f"  inference ({adata.n_obs} cells) in {time.perf_counter() - t_inf:.1f}s")

    rows: List[Dict[str, Any]] = []
    for level in levels:
        if predictions_tsv is not None:
            pred_col, cl_col, flag_col = attach_precomputed_predictions(
                adata, predictions_tsv, level
            )
        else:
            pred_col, cl_col, flag_col = map_level_to_cl(
                adata, nn, level, dataset_id=dataset_id
            )
        rows.extend(
            score_one_level(
                adata=adata,
                dataset_id=dataset_id,
                level=level,
                pred_col=pred_col,
                cl_col=cl_col,
                flag_col=flag_col,
                keep_mask=keep_mask,
                n_total=n_total,
                n_dropped_gt=n_dropped_gt,
                out_dir=out_dir,
                results_dir=results_dir,
                cl_graph=cl_graph,
                cl_labels=cl_labels,
                t0=t0,
                device=device,
                min_confidence=min_confidence,
            )
        )
    return rows


def score_one_level(
    adata: sc.AnnData,
    dataset_id: str,
    level: str,
    pred_col: str,
    cl_col: str,
    flag_col: str,
    keep_mask: pd.Series,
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
    """Score one mapped level: predictions table + flat/hierarchical metrics.

    Primary row is always scored on all ``ok`` cells (true out-of-box).
    If ``min_confidence`` is set (author-driven threshold; the paper filters
    ``confidence < 0.75`` in all downstream analyses), a second sensitivity
    row is scored on the high-confidence subset only. Returns [primary] or
    [primary, sensitivity].
    """
    score_col = f"{pred_col}_score"
    n_unassigned = int((adata.obs[flag_col] == "unassigned").sum())
    n_inconsistent = int((adata.obs[flag_col] == "inconsistent").sum())
    n_unmapped = int((adata.obs[flag_col] == "unmapped").sum())

    # Evaluation mask: kept by GT policy AND has a valid CL prediction.
    valid_pred = adata.obs[flag_col] == "ok"
    eval_mask = keep_mask & valid_pred
    n_evaluated = int(eval_mask.sum())

    print(
        f"  GT kept: {int(keep_mask.sum())}, dropped: {n_dropped_gt}, "
        f"unassigned: {n_unassigned}, inconsistent: {n_inconsistent}, "
        f"unmapped: {n_unmapped}, evaluated: {n_evaluated}"
    )

    # ------------------------------------------------------------------
    # Write prediction table (one row per cell, including dropped cells).
    # ------------------------------------------------------------------
    def _col(name: str) -> Any:
        return adata.obs[name].values if name in adata.obs.columns else None

    pred_df = pd.DataFrame(
        {
            "barcode": adata.obs.index,
            "dataset": dataset_id,
            "azimuth_level": level,
            "azimuth_label": adata.obs[pred_col].values,
            "pred_cl_id": adata.obs[cl_col].values,
            "pred_cl_label": adata.obs[cl_col].map(cl_labels).values,
            "confidence": adata.obs[score_col].values,
            "qc_flag": adata.obs[flag_col].values,
            "hierarchy_consistent": _col("full_consistent_hierarchy"),
            "full_hierarchical_labels": _col("full_hierarchical_labels"),
            "final_level_labels": _col("final_level_labels"),
            "gt_status": adata.obs["gt_status"].values,
            "true_cl_id": adata.obs["true_cl_id"].values,
            "true_cl_label": adata.obs["true_cl_label"].values,
        }
    )
    pred_path = ev.write_predictions(pred_df, out_dir / f"{dataset_id}_{level}")
    print(f"  Predictions -> {pred_path}")

    # ------------------------------------------------------------------
    # Metrics on evaluated cells: primary (all ok) + optional author-driven
    # confidence sensitivity (conf >= min_confidence, paper uses 0.75).
    # ------------------------------------------------------------------
    rows: List[Dict[str, Any]] = [
        _score_mask(
            adata=adata,
            dataset_id=dataset_id,
            level=level,
            cl_col=cl_col,
            eval_mask=eval_mask,
            subset="primary",
            suffix="",
            min_confidence=float("nan"),
            n_lowconf_dropped=0,
            n_total=n_total,
            n_dropped_gt=n_dropped_gt,
            n_unassigned=n_unassigned,
            n_inconsistent=n_inconsistent,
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
        conf = pd.to_numeric(adata.obs[score_col], errors="coerce")
        hi_mask = eval_mask & conf.ge(min_confidence).fillna(False)
        n_lowconf = int(eval_mask.sum() - hi_mask.sum())
        print(
            f"  confidence sensitivity (>={min_confidence:g}): "
            f"kept {int(hi_mask.sum())}, dropped {n_lowconf} low-confidence"
        )
        rows.append(
            _score_mask(
                adata=adata,
                dataset_id=dataset_id,
                level=level,
                cl_col=cl_col,
                eval_mask=hi_mask,
                subset=f"conf_ge_{min_confidence:g}",
                suffix=f"_conf{min_confidence:g}",
                min_confidence=min_confidence,
                n_lowconf_dropped=n_lowconf,
                n_total=n_total,
                n_dropped_gt=n_dropped_gt,
                n_unassigned=n_unassigned,
                n_inconsistent=n_inconsistent,
                n_unmapped=n_unmapped,
                cl_graph=cl_graph,
                cl_labels=cl_labels,
                out_dir=out_dir,
                results_dir=results_dir,
                t0=t0,
                device=device,
            )
        )

    for metrics_row in rows:
        metrics_path = ev.append_metrics_per_dataset(
            metrics_row, results_dir / "metrics_per_dataset.tsv"
        )
        print(f"  Metrics appended to {metrics_path}")

    return rows


def _score_mask(
    adata: sc.AnnData,
    dataset_id: str,
    level: str,
    cl_col: str,
    eval_mask: pd.Series,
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
    """Score one (mask, subset) slice: metrics row + per-class/confusion files."""
    n_evaluated = int(np.asarray(eval_mask).sum())
    base: Dict[str, Any] = {
        "method": METHOD,
        "dataset": dataset_id,
        "level": level,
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

    y_true = adata.obs.loc[eval_mask, "true_cl_id"].astype(str).values
    y_pred = adata.obs.loc[eval_mask, cl_col].astype(str).values
    labels = sorted(np.unique(np.concatenate([y_true, y_pred])))

    flat = ev.compute_flat_metrics(y_true, y_pred, labels=labels)
    hier = ev.compute_hierarchical_metrics(
        y_true, y_pred, cl_graph, root=ev.CL_ROOT_HEMATOPOIETIC
    )

    # Per-class outputs (suffixed for sensitivity subsets).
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
# Manifest parsing
# ---------------------------------------------------------------------------
def load_manifest(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"dataset_id", "h5ad_path"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset manifest {path} missing columns: {missing}")
    return df


def resolve_h5ad_path(row: pd.Series, default_dir: Path) -> Path:
    """Resolve the h5ad path from the manifest, supporting relative paths."""
    p = Path(row["h5ad_path"])
    if not p.is_absolute():
        # If relative, interpret relative to the manifest directory first,
        # then relative to the default test17 directory.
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
    ap.add_argument(
        "--dataset-manifest",
        type=Path,
        help="CSV with 'dataset_id' and 'h5ad_path' columns. If omitted, "
        "--dataset-id and --h5ad must be provided.",
    )
    ap.add_argument(
        "--dataset-id",
        help="Single dataset short ID (use with --h5ad).",
    )
    ap.add_argument(
        "--h5ad",
        type=Path,
        help="Path to a single test h5ad (use with --dataset-id).",
    )
    ap.add_argument(
        "--level",
        choices=ALL_LEVELS + ("both",),
        default="fine",
        help="Pan-human level to evaluate (default: fine). "
        "'both' runs all three levels (fine+medium+broad) from a single "
        "inference pass per dataset.",
    )
    ap.add_argument(
        "--predictions-tsv",
        type=Path,
        help="Optional pre-computed azimuth predictions TSV/Parquet "
        "(skips running panhumanpy).",
    )
    ap.add_argument(
        "--test17-dir",
        type=Path,
        default=DEFAULT_TEST17_DIR,
        help="Default directory for resolving relative h5ad paths.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for prediction tables.",
    )
    ap.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Output directory for metrics TSVs.",
    )
    ap.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Directory where cl.obo and other model artifacts are cached.",
    )
    ap.add_argument(
        "--eval-batch-size",
        type=int,
        default=8192,
        help="Batch size for panhumanpy inference (default: 8192).",
    )
    ap.add_argument(
        "--include-ery-pl",
        action="store_true",
        help="Sensitivity mode: include erythrocyte/platelet cells in evaluation.",
    )
    ap.add_argument(
        "--min-confidence",
        type=float,
        default=None,
        help="Author-driven confidence sensitivity: additionally score the "
        "high-confidence subset (confidence >= THR; paper filters < 0.75). "
        "Primary rows are always unfiltered. E.g. --min-confidence 0.75.",
    )
    ap.add_argument(
        "--cl-root",
        default=ev.CL_ROOT_HEMATOPOIETIC,
        help="CL node used as the hierarchical-metric root (default: hematopoietic cell).",
    )
    ap.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Skip inference and compute aggregate metrics from existing per-dataset TSV.",
    )
    ap.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip datasets whose prediction file already exists.",
    )
    ap.add_argument(
        "--require-gpu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail if no GPU is visible to TensorFlow (default: True). "
        "Use --no-require-gpu / --allow-cpu to permit CPU fallback.",
    )
    ap.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Permit CPU fallback (overrides --require-gpu).",
    )
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.aggregate_only:
        return run_aggregate(args)

    require_gpu = args.require_gpu and not args.allow_cpu
    print("Setting up GPU (GPU-only benchmark policy) ...")
    device_names = setup_gpu(require_gpu=require_gpu)
    device_str = ";".join(device_names) if device_names else "CPU"

    # Validate inputs.
    if args.dataset_manifest is None and (args.dataset_id is None or args.h5ad is None):
        print(
            "ERROR: either --dataset-manifest or both --dataset-id and --h5ad are required.",
            file=sys.stderr,
        )
        return 2

    if args.level == "both":
        levels = list(ALL_LEVELS)
    else:
        levels = [args.level]

    # Load shared resources.
    print("Loading CL DAG ...")
    cl_graph, cl_labels = ev.load_cl_graph(
        args.models_dir, root=args.cl_root, restrict_to_root_subtree=True
    )
    print(f"  CL graph: {cl_graph.number_of_nodes()} nodes, {cl_graph.number_of_edges()} edges")

    gt_audit = load_gt_audit()

    # Build dataset list.
    if args.dataset_manifest is not None:
        manifest = load_manifest(args.dataset_manifest)
        manifest_dir = args.dataset_manifest.parent
        manifest["_manifest_dir"] = manifest_dir
        datasets = [
            (row["dataset_id"], resolve_h5ad_path(row, args.test17_dir))
            for _, row in manifest.iterrows()
        ]
    else:
        datasets = [(args.dataset_id, args.h5ad)]

    # Process each dataset (one inference pass) × all requested levels.
    all_rows: List[Dict[str, Any]] = []
    for dataset_id, h5ad_path in datasets:
        if args.skip_existing:
            missing = [
                lv
                for lv in levels
                if not (
                    (args.out_dir / f"{dataset_id}_{lv}.parquet").exists()
                    or (args.out_dir / f"{dataset_id}_{lv}.tsv.gz").exists()
                )
            ]
            if not missing:
                print(f"[{dataset_id}] all levels exist; skipping.")
                continue
            run_levels = missing
        else:
            run_levels = levels
        try:
            rows = process_dataset_levels(
                dataset_id=dataset_id,
                h5ad_path=h5ad_path,
                levels=run_levels,
                out_dir=args.out_dir,
                results_dir=args.results_dir,
                models_dir=args.models_dir,
                gt_audit=gt_audit,
                cl_graph=cl_graph,
                cl_labels=cl_labels,
                eval_batch_size=args.eval_batch_size,
                include_ery_pl=args.include_ery_pl,
                predictions_tsv=args.predictions_tsv,
                device=device_str,
                min_confidence=args.min_confidence,
            )
            all_rows.extend(rows)
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR processing {dataset_id}: {exc}", file=sys.stderr)
            if os.environ.get("BENCHMARK_RAISE_ON_ERROR"):
                raise
            continue

    # Aggregate.
    for level in levels:
        run_aggregate_for_level(args.results_dir, level)

    print("\nDone.")
    return 0


def run_aggregate(args: argparse.Namespace) -> int:
    levels = list(ALL_LEVELS) if args.level == "both" else [args.level]
    for level in levels:
        run_aggregate_for_level(args.results_dir, level)
    return 0


def run_aggregate_for_level(results_dir: Path, level: str) -> None:
    import pandas as pd

    metrics_path = results_dir / "metrics_per_dataset.tsv"
    if not metrics_path.exists():
        print(f"No per-dataset metrics found at {metrics_path}; skipping aggregate.")
        return
    try:
        _df = pd.read_csv(metrics_path, sep="\t")
        if "subset" in _df.columns:
            subsets = sorted(_df["subset"].dropna().unique().tolist())
        else:
            subsets = ["primary"]
    except Exception:
        subsets = ["primary"]
    if not subsets:
        subsets = ["primary"]
    for subset in subsets:
        print(f"\nAggregating {level}/{subset} metrics from {metrics_path} ...")
        try:
            agg = ev.compute_aggregate_metrics(metrics_path, METHOD, level, subset=subset)
        except ValueError as exc:
            print(f"  WARNING: could not compute aggregate metrics: {exc}")
            continue
        agg_path = ev.write_aggregate_metrics(agg, results_dir / "metrics_aggregate.tsv")
        print(f"  Aggregate metrics -> {agg_path}")


if __name__ == "__main__":
    raise SystemExit(main())
