#!/usr/bin/env python3
"""Step 3: CellTypist unfiltered-feature rerun for Rabadam + Binvignat.

Removes the `feature_is_filtered` restriction that the original driver applied,
builds the query from the FULL raw gene universe, applies the HGNC alias remap,
and runs Immune_All_Low with majority voting.

Outputs predictions to: predictions_qc_fix/celltypist_immune/<dataset>_low.parquet
"""
from __future__ import annotations
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import anndata as ad
    import scipy.sparse as sp
except ImportError as exc:
    raise ImportError(f"anndata/scipy required: {exc}") from exc

try:
    import scanpy as sc
except ImportError as exc:
    raise ImportError(f"scanpy required: {exc}") from exc

# scipy >= 1.13: csr_array lacks .getnnz which scanpy <= 1.12 expects.
# Patch it so celltypist's over_cluster (CPU path) works.
import scipy.sparse as _sp
if hasattr(_sp, 'csr_array') and not hasattr(_sp.csr_array, 'getnnz'):
    _sp.csr_array.getnnz = _sp.csr_array._getnnz

try:
    import celltypist
    from celltypist.models import Model
except ImportError:
    celltypist = None
    Model = None

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
sys.path.insert(0, str(HERE))
import evaluate_flat_and_hierarchical as ev  # noqa: E402

MAP = BENCH / "mappings"
MODELS = BENCH / "models"
OUT_PRED = BENCH / "predictions_qc_fix" / "celltypist_immune"
OUT_RESULTS = BENCH / "results_qc_fix"
CROSSWALK = MAP / "celltypist_to_cl_v2.csv"
GT_AUDIT = MAP / "gt_cl_audit_v2.csv"
ALIAS_MAP = MAP / "alias_remap_hgnc_v1.tsv"
MODEL_FILE = MODELS / "celltypist" / "Immune_All_Low.pkl"

FAIR11 = ["Lee", "Li", "Heimlich", "Rodriguez_Ubreva", "Rabadam",
          "Binvignat", "Ivanova", "van_der_Wijst", "Ahern", "Kock", "Yazar"]

# Datasets for the unfiltered rerun
UNFILTERED_DATASETS = ["Rabadam", "Binvignat"]


def clean(s: pd.Series) -> pd.Series:
    return s.astype(object).where(s.notna(), "").astype(str)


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


def load_alias_map() -> Dict[str, str]:
    if not ALIAS_MAP.exists():
        warnings.warn("Alias map not found; running without alias remap")
        return {}
    df = pd.read_csv(ALIAS_MAP, sep="\t")
    return dict(zip(df.old_symbol, df.new_symbol))


def load_crosswalk() -> Dict[str, Tuple[Optional[str], str]]:
    df = pd.read_csv(CROSSWALK)
    df = df[df.level == "low"].drop_duplicates("original_label", keep="first")
    out = {}
    for _, r in df.iterrows():
        lab = str(r["original_label"]).strip()
        cl = str(r["cl_id"]).strip() if pd.notna(r["cl_id"]) else ""
        rel = str(r.get("relation", "")).strip()
        if rel == "drop":
            out[lab] = (None, "unassigned")
        else:
            out[lab] = (cl if cl else None, "ok" if cl else "unmapped")
    return out


def load_gt_audit() -> pd.DataFrame:
    return pd.read_csv(GT_AUDIT)


def build_query_unfiltered(adata: ad.AnnData, alias_map: Dict[str, str]) -> Tuple[ad.AnnData, int]:
    """Build CellTypist query from FULL raw counts (no feature_is_filtered restriction).

    Applies HGNC alias remap to feature_name before creating var_names.
    Returns (query, n_alias_remaps).
    """
    # Source: raw.X (unfiltered gene universe)
    if adata.raw is not None:
        X = adata.raw.X
        var = adata.raw.var
    else:
        X = adata.X
        var = adata.var

    if "feature_name" in var.columns:
        symbols = pd.Index(var["feature_name"].astype(str))
    else:
        symbols = pd.Index(var.index.astype(str))

    # Apply alias remap
    n_alias = 0
    new_symbols = []
    for s in symbols:
        if s in alias_map:
            new_symbols.append(alias_map[s])
            n_alias += 1
        else:
            new_symbols.append(s)
    new_symbols = pd.Index(new_symbols)

    # Deduplicate (first wins, same as original driver)
    dup = new_symbols.duplicated(keep="first")
    if dup.any():
        keep = ~np.asarray(dup)
        X = X[:, keep]
        new_symbols = new_symbols[keep]
        print(f"  [query-unfiltered] dropped {int(dup.sum())} duplicate symbols")

    X = sp.csr_matrix(X)
    frac_int = float(np.mean(X.data[:min(len(X.data), 2_000_000)] == np.round(X.data[:min(len(X.data), 2_000_000)]))) if X.nnz else 1.0
    if frac_int < 0.99:
        warnings.warn(f"counts source only {frac_int:.1%} integer-valued")

    X = X.astype(np.float32)

    # Compact obs with GT columns
    obs = pd.DataFrame(index=pd.Index(adata.obs_names.astype(str)))
    for col in ("cell_type", "cell_type_ontology_term_id", "gt_status"):
        if col in adata.obs.columns:
            obs[col] = adata.obs[col].values

    # Apply GT audit
    audit = load_gt_audit()
    status_map = audit.set_index("original_label")["status"].to_dict()
    obs["gt_status"] = obs["cell_type"].astype(str).map(status_map).fillna("unknown")
    obs["true_cl_id"] = obs["cell_type_ontology_term_id"].apply(normalize_cl_id) \
        if "cell_type_ontology_term_id" in obs.columns else None

    query = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=new_symbols))
    sc.pp.normalize_total(query, target_sum=1e4)
    sc.pp.log1p(query)
    print(f"  [query-unfiltered] {query.n_obs} cells x {query.n_vars} genes "
          f"(alias remaps: {n_alias}) -> tp10k log1p")
    return query, n_alias


def run_celltypist(query: ad.AnnData, model_path: Path) -> pd.DataFrame:
    """Run CellTypist annotation with majority voting."""
    if celltypist is None:
        raise RuntimeError("celltypist not installed")
    model = Model.load(str(model_path))
    features = np.asarray(model.features)
    found = float(np.isin(features, np.asarray(query.var_names)).mean())
    print(f"  [features] model coverage: {found:.1%} ({len(features)} total)")

    t0 = time.perf_counter()
    predictions = celltypist.annotate(
        query, model=model, majority_voting=True,
        min_prop=0, use_GPU=False,
    )
    dt = time.perf_counter() - t0
    print(f"  [celltypist] annotate done in {dt:.1f}s")

    pl = predictions.predicted_labels
    scored = pl["majority_voting"].astype(str).values
    pre_vote = pl["predicted_labels"].astype(str).values
    conf_cols = pd.Index([str(c) for c in predictions.probability_matrix.columns])
    col_idx = conf_cols.get_indexer([str(x) for x in np.asarray(scored)])
    vals = np.asarray(predictions.probability_matrix.values)
    conf = np.where(col_idx >= 0,
                    vals[np.arange(len(scored)), np.clip(col_idx, 0, None)],
                    vals.max(axis=1)).astype(float)

    frame = pd.DataFrame({
        "celltypist_label": scored,
        "pre_vote_label": pre_vote,
        "confidence": conf,
    }, index=pd.Index([str(b) for b in pl.index.astype(str)]))
    if majority_voting if (majority_voting := True) else False:
        frame["over_clustering"] = pl["over_clustering"].astype(str).values
    return frame


def score_one_level(frame: pd.DataFrame, dataset_id: str,
                     crosswalk: Dict[str, Tuple[Optional[str], str]],
                     obs_gt: pd.DataFrame, keep_mask: pd.Series,
                     cl_graph, cl_labels: Dict[str, str],
                     alias_stats: int) -> pd.DataFrame:
    """Map labels -> CL v2, compute flat + hierarchical metrics."""
    labels = frame["celltypist_label"].astype(str)
    mapped = labels.map(lambda x: crosswalk.get(x, (None, "unmapped")))
    cl_ids = pd.Series([m[0] for m in mapped], index=frame.index)
    flags = pd.Series([m[1] for m in mapped], index=frame.index)

    n_unassigned = int((flags == "unassigned").sum())
    n_unmapped = int((flags == "unmapped").sum())

    keep_aligned = pd.Series(np.asarray(keep_mask), index=frame.index)
    eval_mask = (keep_aligned & (flags == "ok")).to_numpy()
    n_eval = int(eval_mask.sum())

    # GT columns from obs_gt (already positioned)
    true_ids = clean(obs_gt["true_cl_id"]).to_numpy()
    gt_status = clean(obs_gt["gt_status"]).to_numpy()
    # MAIT rescue
    true_clean = np.where(true_ids == "", "", true_ids)
    keep_arr = (gt_status == "keep") | ((gt_status == "unknown") & (true_clean == "CL:0000940"))
    eval_mask = (keep_arr & (flags == "ok").to_numpy())

    pred = clean(cl_ids).to_numpy()

    base = {
        "method": "celltypist_immune", "dataset": dataset_id,
        "level": "low_qcfix_unfiltered", "subset": "primary",
        "n_total": int(len(frame)), "n_evaluated": int(eval_mask.sum()),
        "n_unassigned": n_unassigned, "n_unmapped": n_unmapped,
        "n_alias_remaps": alias_stats,
        "device": "qc-fix-unfiltered",
    }
    if eval_mask.sum() == 0:
        base.update({"flat_accuracy": np.nan, "hF1": np.nan, "hP": np.nan, "hR": np.nan})
        return pd.DataFrame([base])

    yt = true_ids[eval_mask]
    yp = pred[eval_mask]
    flat_acc = float(np.mean(yt == yp))
    hier = ev.compute_hierarchical_metrics(yt, yp, cl_graph, root=ev.CL_ROOT_HEMATOPOIETIC)
    base.update({
        "flat_accuracy": flat_acc,
        "hF1": hier["hF1"], "hP": hier["hP"], "hR": hier["hR"],
        "cl_root": ev.CL_ROOT_HEMATOPOIETIC,
    })
    return pd.DataFrame([base])


def process_dataset(dataset_id: str, h5ad_path: Path, alias_map: Dict[str, str],
                     cl_graph, cl_labels: Dict[str, str]) -> pd.DataFrame:
    t0 = time.perf_counter()
    print(f"\n[{dataset_id}] Loading {h5ad_path} ...")
    adata = ad.read_h5ad(h5ad_path)
    print(f"  {adata.n_obs} cells x {adata.n_vars} genes")

    # GT setup
    audit = load_gt_audit()
    status_map = audit.set_index("original_label")["status"].to_dict()
    adata.obs["gt_status"] = adata.obs["cell_type"].astype(str).map(status_map).fillna("unknown")
    adata.obs["true_cl_id"] = adata.obs["cell_type_ontology_term_id"].apply(normalize_cl_id)
    keep_mask = adata.obs["gt_status"].isin({"keep"})
    # MAIT rescue
    true_arr = clean(adata.obs["true_cl_id"]).to_numpy()
    gt_arr = clean(adata.obs["gt_status"]).to_numpy()
    keep_mask_arr = (gt_arr == "keep") | ((gt_arr == "unknown") & (true_arr == "CL:0000940"))
    keep_mask = pd.Series(keep_mask_arr, index=adata.obs.index)

    # Build unfiltered query
    query, n_alias = build_query_unfiltered(adata, alias_map)
    obs_gt = query.obs.copy()

    # Free source
    del adata
    import gc; gc.collect()

    # Run CellTypist
    frame = run_celltypist(query, MODEL_FILE)
    del query; gc.collect()

    # Score
    crosswalk = load_crosswalk()
    metrics = score_one_level(frame, dataset_id, crosswalk, obs_gt,
                             keep_mask, cl_graph, cl_labels, n_alias)

    # Save predictions
    OUT_PRED.mkdir(parents=True, exist_ok=True)
    pred_cl_ids = frame["celltypist_label"].astype(str).map(
        lambda x: crosswalk.get(x, (None, "unmapped"))[0])
    pred_df = pd.DataFrame({
        "barcode": frame.index.astype(str),
        "dataset": dataset_id,
        "celltypist_model": "low_qcfix_unfiltered",
        "majority_voting": True,
        "celltypist_label": frame["celltypist_label"].astype(str).values,
        "pre_vote_label": frame["pre_vote_label"].astype(str).values,
        "pred_cl_id": pred_cl_ids.values,
        "confidence": frame["confidence"].values,
        "qc_flag": frame["celltypist_label"].astype(str).map(
            lambda x: crosswalk.get(x, (None, "unmapped"))[1]).values,
        "gt_status": obs_gt["gt_status"].values,
        "true_cl_id": obs_gt["true_cl_id"].values,
    })
    pred_path = ev.write_predictions(pred_df, OUT_PRED / f"{dataset_id}_low_qcfix")
    print(f"  Predictions -> {pred_path}")

    metrics["runtime_s"] = round(time.perf_counter() - t0, 2)
    print(f"  Metrics: acc={metrics['flat_accuracy'].iloc[0]:.4f} hF1={metrics['hF1'].iloc[0]:.4f}")
    return metrics


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=UNFILTERED_DATASETS)
    args = ap.parse_args()

    OUT_RESULTS.mkdir(parents=True, exist_ok=True)

    print("Loading CL DAG ...")
    cl_graph, cl_labels = ev.load_cl_graph(
        MODELS, root=ev.CL_ROOT_HEMATOPOIETIC, restrict_to_root_subtree=True
    )
    print(f"  CL graph: {cl_graph.number_of_nodes()} nodes")

    alias_map = load_alias_map()
    print(f"Alias map entries: {len(alias_map)}")

    all_metrics = []
    for ds in args.datasets:
        h5ad = BENCH / "data/test17" / f"{ds}.h5ad"
        if not h5ad.exists():
            print(f"SKIP: {h5ad} not found")
            continue
        metrics = process_dataset(ds, h5ad, alias_map, cl_graph, cl_labels)
        all_metrics.append(metrics)

    if all_metrics:
        df = pd.concat(all_metrics, ignore_index=True)
        df.to_csv(OUT_RESULTS / "celltypist_unfiltered_metrics.tsv", sep="\t", index=False)
        print(f"\nWrote {OUT_RESULTS / 'celltypist_unfiltered_metrics.tsv'}")
        print(df[["dataset", "flat_accuracy", "hF1", "hP", "hR", "n_evaluated", "n_alias_remaps"]].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
