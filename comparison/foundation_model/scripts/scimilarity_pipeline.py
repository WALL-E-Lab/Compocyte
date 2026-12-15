#!/usr/bin/env python3
"""Shared helpers for the author-faithful SCimilarity benchmark.

Heavy dependencies (torch, scimilarity, scanpy) are imported lazily so manifest
and crosswalk utilities remain usable without initializing the model runtime.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent

METHOD = "scimilarity_native"
LEVEL_NATIVE = "native"
LEVEL_IMMUNE = "native_immune"

DEFAULT_TEST17_DIR = BENCH / "data" / "test17"
DEFAULT_OUT_DIR = BENCH / "predictions" / METHOD
DEFAULT_RAW_DIR = BENCH / "predictions_raw" / METHOD
DEFAULT_EMB_DIR = BENCH / "embeddings" / METHOD
DEFAULT_RESULTS_DIR = BENCH / "results"
DEFAULT_MODELS_DIR = BENCH / "models"
DEFAULT_SCIMODEL_DIR = DEFAULT_MODELS_DIR / "scimilarity" / "model_v1.1"
CROSSWALK_PATH = BENCH / "mappings" / "scsimilarity_clname_to_clid.csv"
GT_AUDIT_PATH = BENCH / "mappings" / "gt_cl_audit.csv"

K_DEFAULT = 50
EF_DEFAULT = 100
BUFFER_SIZE_DEFAULT = 10000
LOWCONF_MIN_DIST = 0.05
PAPER_OUTLIER_SCORE = 33.0
PAPER_OUTLIER_MAX_DIST = 1.0 / PAPER_OUTLIER_SCORE
PROTOCOL_VERSION = "scimilarity-v1.1-tutorial-unconstrained-weighted-v2"

PRED_COLUMNS = [
    "barcode", "dataset", "cell_index",
    "scimilarity_label", "pred_cl_id", "pred_cl_label",
    "confidence", "min_dist", "max_dist", "vs2nd_weighted",
    "nn1_idx", "nn1_dist", "nn1_label", "scimilarity_score",
    "qc_flag", "low_confidence", "outlier_score_lt_33",
    "gt_status", "true_cl_id", "true_cl_label",
]


# ---------------------------------------------------------------------------
# Manifest / ontology / crosswalk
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


def normalize_cl_id(x: Any) -> Optional[str]:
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


def load_scimilarity_crosswalk(path: Path = CROSSWALK_PATH) -> Dict[str, Any]:
    """Return exact and lowercase CL-name maps; blank IDs mean unmapped."""
    df = pd.read_csv(path)
    required = {"original_label", "cl_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Crosswalk {path} missing columns: {missing}")
    exact: Dict[str, Optional[str]] = {}
    lower: Dict[str, Optional[str]] = {}
    for _, r in df.iterrows():
        lab = str(r["original_label"]).strip()
        cl = "" if pd.isna(r["cl_id"]) else str(r["cl_id"]).strip()
        val = cl if cl else None
        if lab not in exact:
            exact[lab] = val
        lower.setdefault(lab.lower(), val)
    return {"__exact__": exact, "__lower__": lower}


def lookup_cl(cw: Dict[str, Any], label: str) -> Tuple[Optional[str], str]:
    s = str(label).strip()
    if s in cw["__exact__"]:
        value = cw["__exact__"][s]
        return (value, "ok") if value else (None, "unmapped")
    value = cw["__lower__"].get(s.lower())
    if value:
        return value, "ok"
    return None, "unmapped"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(64 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    tmp.rename(path)


# ---------------------------------------------------------------------------
# Backed h5ad inspection and raw-count blocks
# ---------------------------------------------------------------------------
def inspect_h5ad(path: Path) -> Dict[str, Any]:
    """Inspect shapes, effective raw-count source, assay, and count validity."""
    import anndata as ad
    import scipy.sparse as ssp

    a = ad.read_h5ad(path, backed="r")
    try:
        n_obs, n_vars = int(a.n_obs), int(a.n_vars)
        has_raw = a.raw is not None
        source = "raw.X" if has_raw else "X"
        matrix = a.raw.X if has_raw else a.X
        block = ssp.csr_matrix(matrix[: min(256, n_obs)])
        data = block.data
        assay = None
        for col in ("assay", "assay_ontology_term_id"):
            if col in a.obs.columns:
                assay = str(a.obs[col].astype(str).unique()[:4].tolist())
                break
        info = {
            "n_obs": n_obs,
            "n_vars": n_vars,
            "has_raw": has_raw,
            "counts_source": source,
            "var_columns": list(a.var.columns),
            "raw_var_columns": list(a.raw.var.columns) if has_raw else [],
            "obs_columns": list(a.obs.columns),
            "assay": assay,
            "frac_integer": round(float(np.mean(data == np.rint(data))) if len(data) else 1.0, 6),
            "has_negative": bool((data < 0).any()) if len(data) else False,
        }
    finally:
        try:
            a.file.close()
        except Exception:  # noqa: BLE001
            pass
    return info


def read_obs_gt(path: Path) -> pd.DataFrame:
    """Read only the observation fields required for prediction and scoring."""
    import anndata as ad

    a = ad.read_h5ad(path, backed="r")
    try:
        columns = [c for c in ("cell_type", "cell_type_ontology_term_id") if c in a.obs.columns]
        if "cell_type_ontology_term_id" not in columns:
            raise KeyError(f"{path.name}: missing cell_type_ontology_term_id")
        obs = a.obs[columns].copy()
        obs.index = a.obs_names.astype(str)
    finally:
        try:
            a.file.close()
        except Exception:  # noqa: BLE001
            pass
    return obs


def get_gene_metadata(path: Path) -> Dict[str, Any]:
    """Return symbol metadata from the effective raw-count gene universe."""
    import anndata as ad

    a = ad.read_h5ad(path, backed="r")
    try:
        var = a.raw.var if a.raw is not None else a.var
        symbols = (var["feature_name"].astype(str).values
                   if "feature_name" in var.columns else var.index.astype(str).values)
    finally:
        try:
            a.file.close()
        except Exception:  # noqa: BLE001
            pass
    unique = np.array(list(dict.fromkeys(str(s) for s in symbols)))
    return {
        "symbols": symbols,
        "uniq": unique,
        "n_genes_in": int(len(symbols)),
        "n_genes_dedup": int(len(unique)),
        "n_duplicates": int(len(symbols) - len(unique)),
    }


def read_counts_block(path: Path, start: int, end: int) -> Tuple[Any, np.ndarray, List[str]]:
    """Read a backed cell block as sparse raw counts with HGNC symbols."""
    import anndata as ad
    import scipy.sparse as ssp

    a = ad.read_h5ad(path, backed="r")
    try:
        end = min(end, int(a.n_obs))
        view = a[start:end]
        barcodes = view.obs_names.astype(str).values.tolist()
        if a.raw is not None:
            matrix, var = view.raw.X, a.raw.var
        else:
            matrix, var = view.X, a.var
        symbols = (var["feature_name"].astype(str).values
                   if "feature_name" in var.columns else var.index.astype(str).values)
        counts = ssp.csr_matrix(matrix).astype(np.float32)
        if counts.nnz:
            sample = counts.data[: min(len(counts.data), 200000)]
            fraction = float(np.mean(sample == np.rint(sample)))
            if fraction < 0.99:
                raise RuntimeError(
                    f"{path.name}[{start}:{end}]: only {fraction:.1%} integer-valued "
                    "entries in the selected raw-count source."
                )
            if bool((sample < 0).any()):
                raise RuntimeError(f"{path.name}[{start}:{end}]: negative raw counts.")
        counts.sort_indices()
    finally:
        try:
            a.file.close()
        except Exception:  # noqa: BLE001
            pass
    return counts, np.asarray(symbols, dtype=str), barcodes


# ---------------------------------------------------------------------------
# Official SCimilarity preprocessing and encoder inference
# ---------------------------------------------------------------------------
def preprocess_block(counts_csr: Any, symbols: np.ndarray, barcodes: List[str],
                     gene_order: List[str]) -> Any:
    """Official symbol consolidation -> alignment -> tp10k log1p for one block."""
    import anndata as ad
    from scimilarity.utils import (
        align_dataset,
        consolidate_duplicate_symbols,
        lognorm_counts,
    )

    query = ad.AnnData(
        X=counts_csr,
        obs=pd.DataFrame(index=pd.Index([str(x) for x in barcodes])),
        var=pd.DataFrame(index=pd.Index(np.asarray(symbols, dtype=str))),
    )
    query.layers["counts"] = counts_csr.copy()
    query = consolidate_duplicate_symbols(query)
    query = align_dataset(query, list(gene_order))
    query = lognorm_counts(query)
    return query.X


def embed_block(counts_csr: Any, symbols: np.ndarray, barcodes: List[str],
                encoder: Any, gene_order: List[str],
                gpu_batch: int = BUFFER_SIZE_DEFAULT) -> np.ndarray:
    """Preprocess and encode one block, halving only the encoder batch on OOM."""
    normalized = preprocess_block(counts_csr, symbols, barcodes, gene_order)
    batch = int(gpu_batch)
    while True:
        try:
            # buffer_size=10000 is the official API default.
            return np.asarray(
                encoder.get_embeddings(normalized, buffer_size=batch), dtype=np.float32
            )
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or batch <= 1024:
                raise
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
            batch //= 2


# ---------------------------------------------------------------------------
# Metrics and full-CL audit
# ---------------------------------------------------------------------------
def score_predictions(y_true: np.ndarray, y_pred: np.ndarray,
                      cl_graph: Any, results_dir: Path, dataset_id: str,
                      level: str, suffix: str, base: Dict[str, Any], t0: float,
                      device: str, full_cl_graph: Any = None) -> Dict[str, Any]:
    """Score with the shared legacy contract plus non-mutating audit columns."""
    import time
    import evaluate_flat_and_hierarchical as ev

    row = dict(base)
    labels = sorted(np.unique(np.concatenate([y_true.astype(str), y_pred.astype(str)])))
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
    hier_path = (results_dir / "per_class_metrics" / METHOD
                 / f"{dataset_id}_{level}{suffix}_hierarchical.tsv")
    hier_path.parent.mkdir(parents=True, exist_ok=True)
    per_class_hier.to_csv(hier_path, sep="\t", index=False)
    cm_path = ev.write_confusion_matrix(
        flat["confusion_matrix"], flat["labels"],
        results_dir / "confusion" / METHOD / f"{dataset_id}_{level}{suffix}.tsv",
    )
    print(f"  Per-class flat -> {per_class_flat_path}")
    print(f"  Confusion matrix -> {cm_path}")
    row.update({
        "flat_accuracy": flat["accuracy"],
        "flat_macro_f1": flat["macro_f1"],
        "flat_micro_f1": flat["micro_f1"],
        "hF1": hier["hF1"],
        "macro_hF1": hier["macro_hF1"],
        "macro_hF1_perclass": float(per_class_hier["hF1"].mean()),
        "hR": hier["hR"],
        "hP": hier["hP"],
        "hierarchical_accuracy": hier["accuracy"],
        "cl_root": ev.CL_ROOT_HEMATOPOIETIC,
        "device": device,
        "runtime_s": round(time.perf_counter() - t0, 2),
    })
    if full_cl_graph is not None:
        full = ev.compute_hierarchical_metrics(
            y_true, y_pred, full_cl_graph, root=ev.CL_ROOT_CELL
        )
        row.update({
            "full_cl_hF1": full["hF1"],
            "full_cl_macro_hF1": full["macro_hF1"],
            "full_cl_hR": full["hR"],
            "full_cl_hP": full["hP"],
            "full_cl_hierarchical_accuracy": full["accuracy"],
        })
    return row
