#!/usr/bin/env python3
"""Author-faithful SCimilarity v1.1 native annotation benchmark.

Primary protocol (current official annotation tutorial):
  raw UMI counts -> official duplicate-symbol consolidation -> official
  ``align_dataset`` -> official tp10k ``lognorm_counts`` -> 128-d encoder ->
  unconstrained ``CellAnnotation.get_predictions_knn(..., weighting=True)``
  against the bundled ~7.9M-cell *training* annotation index.

The 23.4M-cell structure under ``cellsearch/`` is a separate cell-search atlas
and is NOT used by this annotation benchmark.

Author/default parameters used by the primary run:
  * encoder ``buffer_size=10000`` (halved only after CUDA OOM);
  * annotation ``k=50``, ``ef=100``, cosine HNSW;
  * unconstrained 203-label vocabulary with distance weighting, exactly as in
    the official tutorial (not the paper's historical 81-term safelist);
  * ``min_dist > 0.05`` is reported as low confidence, not filtered.

GPU is used only as the officially supported encoder device. Chunking changes
no per-cell operation; ``validate_scimilarity_protocol.py`` checks the chunked
implementation against the monolithic official path before the full run.

Examples:
    python run_scimilarity.py --dataset-id Lee --h5ad data/test17/Lee.h5ad
    python run_scimilarity.py --dataset-manifest data/test11_datasets.csv
    python run_scimilarity.py --aggregate-only
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import evaluate_flat_and_hierarchical as ev  # noqa: E402
import scimilarity_pipeline as pl  # noqa: E402

METHOD = pl.METHOD
ALL_LEVELS = (pl.LEVEL_NATIVE, pl.LEVEL_IMMUNE)

DEFAULT_TEST17_DIR = pl.DEFAULT_TEST17_DIR
DEFAULT_OUT_DIR = pl.DEFAULT_OUT_DIR
DEFAULT_RAW_DIR = pl.DEFAULT_RAW_DIR
DEFAULT_EMB_DIR = pl.DEFAULT_EMB_DIR
DEFAULT_RESULTS_DIR = pl.DEFAULT_RESULTS_DIR
DEFAULT_MODELS_DIR = pl.DEFAULT_MODELS_DIR
DEFAULT_SCIMODEL_DIR = pl.DEFAULT_SCIMODEL_DIR
CROSSWALK_PATH = pl.CROSSWALK_PATH
GT_AUDIT_PATH = pl.GT_AUDIT_PATH


def gpu_name() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    return "none"


def load_gene_order(model_dir: Path) -> List[str]:
    path = Path(model_dir) / "gene_order.tsv"
    with open(path) as fh:
        genes = [line.strip() for line in fh if line.strip()]
    if len(genes) != 28231:
        raise RuntimeError(f"Expected 28,231 model genes, found {len(genes)} in {path}")
    return genes


def check_model_files(model_dir: Path) -> None:
    required = ["encoder.ckpt", "gene_order.tsv", "layer_sizes.json", "label_ints.csv",
                "annotation/labelled_kNN.bin", "annotation/reference_labels.tsv"]
    missing = [name for name in required if not (Path(model_dir) / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"SCimilarity model incomplete at {model_dir}, missing {missing}. "
            "Run: python scripts/prepare_scimilarity_model.py"
        )


def immune_safelist(crosswalk_df: pd.DataFrame, cl_graph: Any,
                    root: str = ev.CL_ROOT_HEMATOPOIETIC) -> List[str]:
    """Custom sensitivity arm; this is not an official 81-term safelist."""
    import networkx as nx

    nodes = (nx.descendants(cl_graph, root) | {root}) if root in cl_graph else set(cl_graph.nodes)
    labels = []
    for _, row in crosswalk_df.iterrows():
        cl_id = "" if pd.isna(row["cl_id"]) else str(row["cl_id"]).strip()
        if cl_id and cl_id in nodes:
            labels.append(str(row["original_label"]).strip())
    if not labels:
        raise RuntimeError("Immune safelist is empty; check crosswalk and CL graph.")
    return sorted(set(labels))


# ---------------------------------------------------------------------------
# Stage A — resumable official embedding
# ---------------------------------------------------------------------------
def embed_dataset(dataset_id: str, h5ad_path: Path, model_dir: Path,
                  emb_dir: Path, raw_dir: Path, embed_block: int,
                  gpu_batch: int, skip_existing: bool) -> Dict[str, Any]:
    t0 = time.perf_counter()
    emb_dir, raw_dir = Path(emb_dir), Path(raw_dir)
    emb_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_npy = emb_dir / f"{dataset_id}.npy"
    progress_path = emb_dir / f"{dataset_id}.progress.json"
    tmp_npy = out_npy.with_suffix(".tmp.npy")

    info = pl.inspect_h5ad(h5ad_path)
    n_cells = int(info["n_obs"])
    print(f"[{dataset_id}] embed: {n_cells} cells; source={info['counts_source']}; "
          f"assay={info['assay']}")
    if info["has_negative"] or info["frac_integer"] < 0.99:
        raise RuntimeError(f"[{dataset_id}] selected matrix is not valid raw UMI counts: {info}")

    gene_order = load_gene_order(model_dir)
    genes = pl.get_gene_metadata(h5ad_path)
    overlap = int(np.isin(genes["uniq"], np.asarray(gene_order)).sum())
    print(f"[{dataset_id}] symbols={genes['n_genes_in']} (duplicates={genes['n_duplicates']}); "
          f"model overlap={overlap}/28231")
    if overlap < 5000:
        raise RuntimeError(f"[{dataset_id}] gene overlap {overlap} is below official threshold 5000.")

    use_gpu = gpu_name() != "none"
    print(f"[{dataset_id}] encoder device={'GPU:' + gpu_name() if use_gpu else 'CPU'}")
    from scimilarity import CellEmbedding

    encoder = CellEmbedding(model_path=str(model_dir), use_gpu=bool(use_gpu))
    latent = int(encoder.latent_dim)
    if latent != 128:
        raise RuntimeError(f"[{dataset_id}] expected latent_dim=128, got {latent}")
    if use_gpu:
        import torch
        torch.backends.cudnn.benchmark = False
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
        except Exception:  # noqa: BLE001
            pass

    stat = h5ad_path.stat()
    # Configuration fingerprint plus exact input identity for safe resume.
    fingerprint = json.dumps({
        "protocol": pl.PROTOCOL_VERSION,
        "dataset": dataset_id,
        "input": str(h5ad_path.resolve()),
        "input_size": stat.st_size,
        "input_mtime_ns": stat.st_mtime_ns,
        "n_cells": n_cells,
        "latent": latent,
        "gene_order_sha256": pl.sha256_file(Path(model_dir) / "gene_order.tsv"),
        "pipeline_sha256": pl.sha256_file(Path(__file__).with_name("scimilarity_pipeline.py")),
        "counts_source": info["counts_source"],
    }, sort_keys=True)

    if skip_existing and out_npy.exists() and progress_path.exists():
        try:
            progress = json.loads(progress_path.read_text())
            if progress.get("complete") and progress.get("fingerprint") == fingerprint:
                existing = np.load(out_npy, mmap_mode="r")
                if existing.shape == (n_cells, latent):
                    sample = np.asarray(existing[: min(n_cells, 5000)])
                    norms = np.linalg.norm(sample, axis=1)
                    if not np.isnan(sample).any() and np.allclose(norms, 1.0, atol=1e-4, rtol=1e-4):
                        print(f"[{dataset_id}] fingerprint-validated embeddings exist {existing.shape}; skipping.")
                        return {"embeddings": str(out_npy), "n_cells": n_cells, "skipped": True}
            print(f"[{dataset_id}] stale/invalid embeddings or fingerprint; recomputing.")
        except Exception as exc:  # noqa: BLE001
            print(f"[{dataset_id}] embedding validation failed ({exc}); recomputing.")

    completed = 0
    memmap = None
    if skip_existing and tmp_npy.exists() and progress_path.exists():
        try:
            progress = json.loads(progress_path.read_text())
            if progress.get("fingerprint") == fingerprint:
                candidate = int(progress.get("completed_through", 0))
                if 0 < candidate < n_cells:
                    memmap = np.load(tmp_npy, mmap_mode="r+")
                    if memmap.shape == (n_cells, latent):
                        completed = candidate
                        print(f"[{dataset_id}] resuming partial embeddings at cell {completed}/{n_cells}")
                    else:
                        memmap = None
        except Exception as exc:  # noqa: BLE001
            print(f"[{dataset_id}] invalid resume state ({exc}); starting from cell zero.")
            memmap = None
            completed = 0
    if memmap is None:
        tmp_npy.unlink(missing_ok=True)
        memmap = np.lib.format.open_memmap(
            tmp_npy, mode="w+", dtype=np.float32, shape=(n_cells, latent)
        )
        completed = 0

    for start in range(completed, n_cells, embed_block):
        end = min(start + embed_block, n_cells)
        counts, symbols, barcodes = pl.read_counts_block(h5ad_path, start, end)
        embedded = pl.embed_block(counts, symbols, barcodes, encoder, gene_order,
                                  gpu_batch=gpu_batch)
        memmap[start:end] = embedded
        memmap.flush()
        pl.write_json_atomic(progress_path, {
            "fingerprint": fingerprint,
            "dataset": dataset_id,
            "completed_through": end,
            "n_cells": n_cells,
            "latent_dim": latent,
            "counts_source": info["counts_source"],
            "gene_overlap": overlap,
            "complete": False,
        })
        del counts, embedded, barcodes
        gc.collect()
        if (start // embed_block) % 10 == 0:
            print(f"[{dataset_id}] embedded {end}/{n_cells}")

    del memmap
    gc.collect()
    check = np.load(tmp_npy, mmap_mode="r")
    if check.shape != (n_cells, latent):
        raise RuntimeError(f"[{dataset_id}] embedding shape {check.shape} != {(n_cells, latent)}")
    if bool(np.isnan(np.asarray(check[: min(n_cells, 5000)])).any()):
        raise RuntimeError(f"[{dataset_id}] NaN detected in embeddings.")
    norms = np.linalg.norm(np.asarray(check[: min(n_cells, 5000)]), axis=1)
    if not np.allclose(norms, 1.0, atol=1e-4, rtol=1e-4):
        raise RuntimeError(f"[{dataset_id}] embeddings are not unit-length normalized.")
    del check, norms
    tmp_npy.rename(out_npy)

    elapsed = time.perf_counter() - t0
    pl.write_json_atomic(progress_path, {
        "fingerprint": fingerprint, "dataset": dataset_id,
        "completed_through": n_cells, "n_cells": n_cells,
        "latent_dim": latent, "complete": True,
    })
    peak_gib = None
    if use_gpu:
        import torch
        peak_gib = float(torch.cuda.max_memory_allocated() / 1024**3)
        torch.cuda.reset_peak_memory_stats()
    result = {
        "dataset": dataset_id, "method": METHOD, "stage": "embed",
        "model_dir": str(model_dir), "embeddings": str(out_npy),
        "n_cells": n_cells, "latent_dim": latent,
        "counts_source": info["counts_source"], "assay": info["assay"],
        "n_duplicate_symbols": genes["n_duplicates"], "gene_overlap": overlap,
        "embed_block": embed_block, "buffer_size_requested": gpu_batch,
        "use_gpu": use_gpu, "gpu_name": gpu_name(),
        "peak_cuda_gib": peak_gib, "runtime_s": round(elapsed, 2),
        "protocol": pl.PROTOCOL_VERSION,
    }
    pl.write_json_atomic(raw_dir / f"{dataset_id}_embed_provenance.json", result)
    print(f"[{dataset_id}] embeddings -> {out_npy}; {elapsed:.1f}s; "
          f"peak CUDA={peak_gib if peak_gib is not None else 'CPU'}")
    del encoder
    gc.collect()
    return result


# ---------------------------------------------------------------------------
# Stage B — official bundled-reference annotation
# ---------------------------------------------------------------------------
def annotate_dataset(dataset_id: str, h5ad_path: Path, model_dir: Path,
                     emb_dir: Path, out_dir: Path, raw_dir: Path,
                     models_dir: Path, mode: str, k: int, ef: int,
                     knn_batch: int, skip_existing: bool) -> Dict[str, Any]:
    t0 = time.perf_counter()
    out_dir, raw_dir = Path(out_dir), Path(raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    level = pl.LEVEL_NATIVE if mode == "unconstrained" else pl.LEVEL_IMMUNE
    out_pred = out_dir / f"{dataset_id}_{level}.parquet"
    if skip_existing and (out_pred.exists() or (out_dir / f"{dataset_id}_{level}.tsv.gz").exists()):
        print(f"[{dataset_id}/{level}] predictions exist; skipping annotation.")
        return {"skipped": True, "level": level}

    emb_path = Path(emb_dir) / f"{dataset_id}.npy"
    if not emb_path.exists():
        raise FileNotFoundError(f"[{dataset_id}] missing embeddings: {emb_path}")
    embeddings = np.load(emb_path, mmap_mode="r")
    n_cells = int(embeddings.shape[0])
    print(f"[{dataset_id}/{level}] loading the bundled training annotation index ...")
    from scimilarity import CellAnnotation

    ca = CellAnnotation(model_path=str(model_dir), use_gpu=False)
    if ca.knn is None:
        raise RuntimeError("HNSW annotation index failed to load.")
    n_reference = len(ca.idx2label)
    if not 7_000_000 < n_reference < 9_000_000:
        raise RuntimeError(f"Unexpected annotation-reference size: {n_reference}")
    print(f"[{dataset_id}] annotation reference: {n_reference} training cells; "
          f"{len(ca.classes)} classes")
    if mode == "immune":
        graph, _ = ev.load_cl_graph(models_dir, root=ev.CL_ROOT_HEMATOPOIETIC)
        safe = immune_safelist(pd.read_csv(CROSSWALK_PATH), graph)
        ca.safelist_celltypes(safe)
        print(f"[{dataset_id}] custom immune safelist: {len(safe)} labels (sensitivity only)")

    parts: Dict[str, List[np.ndarray]] = {name: [] for name in (
        "pred", "min_dist", "max_dist", "vs2nd", "confidence", "nn1_idx", "nn1_dist"
    )}
    for start in range(0, n_cells, knn_batch):
        end = min(start + knn_batch, n_cells)
        block = np.asarray(embeddings[start:end])
        # Official implementation and tutorial weighting; k/ef are the API defaults.
        predictions, nn_idx, nn_dist, stats = ca.get_predictions_knn(
            block, k=int(k), ef=int(ef), weighting=True, disable_progress=True
        )
        parts["pred"].append(predictions.astype(str).values)
        parts["min_dist"].append(stats["min_dist"].to_numpy(dtype=np.float32))
        parts["max_dist"].append(stats["max_dist"].to_numpy(dtype=np.float32))
        parts["vs2nd"].append(stats["vs2nd_weighted"].to_numpy(dtype=np.float32))
        parts["confidence"].append(stats["vsAll_weighted"].to_numpy(dtype=np.float32))
        parts["nn1_idx"].append(np.asarray(nn_idx)[:, 0].astype(np.int64))
        parts["nn1_dist"].append(np.asarray(nn_dist)[:, 0].astype(np.float32))
        del predictions, nn_idx, nn_dist, stats, block
        gc.collect()
        if (start // knn_batch) % 5 == 0:
            print(f"[{dataset_id}/{level}] annotated {end}/{n_cells}")

    values = {name: np.concatenate(chunks) for name, chunks in parts.items()}
    pred = values["pred"]
    min_dist = values["min_dist"].astype(np.float32)
    score = np.full(n_cells, np.inf, dtype=np.float64)
    np.divide(1.0, min_dist, out=score, where=min_dist > 0)
    nn1_idx = values["nn1_idx"]
    nn1_label = np.array([ca.idx2label[int(i)] for i in nn1_idx])
    study_available = bool(ca.idx2study)

    obs = pl.read_obs_gt(h5ad_path)
    if len(obs) != n_cells:
        raise RuntimeError(f"[{dataset_id}] obs/embeddings mismatch: {len(obs)} vs {n_cells}")
    audit = pl.load_gt_audit()
    status_map = audit.set_index("original_label")["status"].to_dict()
    gt_status = (obs["cell_type"].astype(str).map(status_map).fillna("unknown").values
                 if "cell_type" in obs.columns else np.array(["unknown"] * n_cells))
    true_ids = [pl.normalize_cl_id(x) for x in obs["cell_type_ontology_term_id"].values]

    crosswalk = pl.load_scimilarity_crosswalk()
    mapped = [pl.lookup_cl(crosswalk, str(label)) for label in pred]
    cl_ids = np.array([x[0] if x[0] else None for x in mapped], dtype=object)
    flags = np.array([x[1] for x in mapped])

    # Full-CL labels avoid blank labels for valid non-hematopoietic predictions.
    _, cl_labels = ev.load_cl_graph(models_dir, root=ev.CL_ROOT_CELL,
                                    restrict_to_root_subtree=True)
    frame = pd.DataFrame({
        "barcode": obs.index.astype(str),
        "dataset": dataset_id,
        "cell_index": np.arange(n_cells, dtype=np.int64),
        "scimilarity_label": pred,
        "pred_cl_id": cl_ids,
        "pred_cl_label": [cl_labels.get(x, "") if x else "" for x in cl_ids],
        "confidence": values["confidence"].astype(float),
        "min_dist": min_dist.astype(float),
        "max_dist": values["max_dist"].astype(float),
        "vs2nd_weighted": values["vs2nd"].astype(float),
        "nn1_idx": nn1_idx,
        "nn1_dist": values["nn1_dist"].astype(float),
        "nn1_label": nn1_label,
        "scimilarity_score": score,
        "qc_flag": flags,
        "low_confidence": min_dist > pl.LOWCONF_MIN_DIST,
        "outlier_score_lt_33": score < pl.PAPER_OUTLIER_SCORE,
        "gt_status": gt_status,
        "true_cl_id": np.array([x if x else None for x in true_ids], dtype=object),
        "true_cl_label": [cl_labels.get(x, "") if x else "" for x in true_ids],
    })[pl.PRED_COLUMNS]
    pred_path = ev.write_predictions(frame, out_dir / f"{dataset_id}_{level}")
    print(f"[{dataset_id}/{level}] predictions -> {pred_path} ({len(frame)} cells)")

    provenance = {
        "dataset": dataset_id, "method": METHOD, "level": level, "mode": mode,
        "protocol": pl.PROTOCOL_VERSION, "model_dir": str(model_dir),
        "embeddings": str(emb_path), "annotation_reference": "training_index_not_23.4M_cellsearch",
        "n_reference_cells": n_reference, "n_classes": len(ca.classes),
        "k": int(k), "ef": int(ef), "weighting": True,
        "knn_batch": knn_batch, "n_cells": n_cells,
        "n_unmapped": int((frame.qc_flag == "unmapped").sum()),
        "n_lowconf": int(frame.low_confidence.sum()),
        "n_outlier_score_lt_33": int(frame.outlier_score_lt_33.sum()),
        "frac_nn1_zero": float((frame.nn1_dist < 1e-6).mean()),
        "reference_study_metadata_available": study_available,
        "runtime_s": round(time.perf_counter() - t0, 2),
    }
    pl.write_json_atomic(raw_dir / f"{dataset_id}_{level}_provenance.json", provenance)
    del ca
    gc.collect()
    return {"level": level, "pred_path": str(pred_path), "provenance": provenance}


# ---------------------------------------------------------------------------
# Stage C — shared metrics plus full-CL and QC audits
# ---------------------------------------------------------------------------
def evaluate_dataset(dataset_id: str, level: str, out_dir: Path,
                     results_dir: Path, cl_graph: Any, full_cl_graph: Any,
                     include_ery_pl: bool, t0: float, device: str) -> List[Dict[str, Any]]:
    out_dir, results_dir = Path(out_dir), Path(results_dir)
    path = out_dir / f"{dataset_id}_{level}.parquet"
    if not path.exists():
        path = out_dir / f"{dataset_id}_{level}.tsv.gz"
    if not path.exists():
        raise FileNotFoundError(f"[{dataset_id}/{level}] predictions missing: {path}")
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, sep="\t")

    def score_subset(keep_statuses: set, subset: str, suffix: str) -> Dict[str, Any]:
        keep = frame.gt_status.isin(keep_statuses).values
        evaluated = keep & (frame.qc_flag.values == "ok")
        n_eval = int(evaluated.sum())
        n_lowconf = int((frame.loc[evaluated, "min_dist"] > pl.LOWCONF_MIN_DIST).sum()) if n_eval else 0
        n_outlier = int(frame.loc[evaluated, "outlier_score_lt_33"].sum()) if n_eval else 0
        hema_nodes = set(cl_graph.nodes)
        n_nonhema = int((~frame.loc[evaluated, "pred_cl_id"].isin(hema_nodes)).sum()) if n_eval else 0
        print(f"[{dataset_id}/{level}/{subset}] kept={int(keep.sum())}, evaluated={n_eval}, "
              f"unmapped={int((frame.qc_flag == 'unmapped').sum())}, lowconf={n_lowconf}, "
              f"score<33={n_outlier}, non-hematopoietic predictions={n_nonhema}")
        base = {
            "method": METHOD, "dataset": dataset_id, "level": level, "subset": subset,
            "min_confidence": float("nan"), "n_total": int(len(frame)),
            "n_dropped_gt": int((~keep).sum()),
            "n_unassigned": int((frame.qc_flag == "unassigned").sum()),
            "n_inconsistent": 0,
            "n_unmapped": int((frame.qc_flag == "unmapped").sum()),
            "n_lowconf_dropped": 0, "n_lowconf": n_lowconf,
            "n_outlier_score_lt_33": n_outlier,
            "n_nonhematopoietic_pred": n_nonhema,
            "n_evaluated": n_eval,
        }
        if n_eval == 0:
            warnings.warn(f"{dataset_id}/{level}/{subset}: no cells to evaluate")
            base.update({key: np.nan for key in (
                "flat_accuracy", "flat_macro_f1", "flat_micro_f1", "hF1", "macro_hF1",
                "hR", "hP", "hierarchical_accuracy"
            )})
            base.update({"cl_root": ev.CL_ROOT_HEMATOPOIETIC, "device": device,
                         "runtime_s": round(time.perf_counter() - t0, 2)})
        else:
            y_true = frame.loc[evaluated, "true_cl_id"].astype(str).values
            y_pred = frame.loc[evaluated, "pred_cl_id"].astype(str).values
            base = pl.score_predictions(
                y_true, y_pred, cl_graph, results_dir, dataset_id, level,
                suffix, base, t0, device, full_cl_graph=full_cl_graph,
            )
        ev.append_metrics_per_dataset(base, results_dir / "metrics_per_dataset.tsv")
        return base

    rows = [score_subset({"keep"}, "primary", "")]
    if include_ery_pl:
        rows.append(score_subset({"keep", "ery_pl"}, "with_ery_pl", "_with_ery_pl"))
    return rows


# ---------------------------------------------------------------------------
# Driver / CLI
# ---------------------------------------------------------------------------
def process_dataset(dataset_id: str, h5ad_path: Path, modes: List[str],
                    model_dir: Path, emb_dir: Path, out_dir: Path, raw_dir: Path,
                    results_dir: Path, cl_graph: Any, full_cl_graph: Any,
                    models_dir: Path, embed_block: int, gpu_batch: int,
                    knn_batch: int, k: int, ef: int, include_ery_pl: bool,
                    skip_existing: bool, stages: List[str]) -> List[Dict[str, Any]]:
    t0 = time.perf_counter()
    rows: List[Dict[str, Any]] = []
    if "embed" in stages:
        embed_dataset(dataset_id, h5ad_path, model_dir, emb_dir, raw_dir,
                      embed_block, gpu_batch, skip_existing)
    if "annotate" in stages:
        for mode in modes:
            annotate_dataset(dataset_id, h5ad_path, model_dir, emb_dir, out_dir,
                             raw_dir, models_dir, mode, k, ef, knn_batch, skip_existing)
    if "evaluate" in stages:
        device = f"GPU:{gpu_name()}" if gpu_name() != "none" else "CPU"
        for mode in modes:
            level = pl.LEVEL_NATIVE if mode == "unconstrained" else pl.LEVEL_IMMUNE
            rows.extend(evaluate_dataset(dataset_id, level, out_dir, results_dir,
                                         cl_graph, full_cl_graph, include_ery_pl, t0, device))
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-manifest", type=Path)
    parser.add_argument("--dataset-id")
    parser.add_argument("--h5ad", type=Path)
    parser.add_argument("--level", choices=ALL_LEVELS + ("both",), default="native")
    parser.add_argument("--stage", choices=["embed", "annotate", "evaluate", "all"], default="all")
    parser.add_argument("--test17-dir", type=Path, default=DEFAULT_TEST17_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--emb-dir", type=Path, default=DEFAULT_EMB_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_SCIMODEL_DIR)
    parser.add_argument("--crosswalk", type=Path, default=CROSSWALK_PATH)
    parser.add_argument("--embed-block", type=int, default=10000)
    parser.add_argument("--gpu-batch", type=int, default=pl.BUFFER_SIZE_DEFAULT)
    parser.add_argument("--knn-batch", type=int, default=50000)
    parser.add_argument("--k", type=int, default=pl.K_DEFAULT)
    parser.add_argument("--ef", type=int, default=pl.EF_DEFAULT)
    parser.add_argument("--include-ery-pl", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--cl-root", default=ev.CL_ROOT_HEMATOPOIETIC)
    return parser


def run_aggregate(results_dir: Path) -> None:
    metrics_path = Path(results_dir) / "metrics_per_dataset.tsv"
    if not metrics_path.exists():
        print(f"No metrics at {metrics_path}; skipping aggregate.")
        return
    frame = pd.read_csv(metrics_path, sep="\t")
    frame = frame[frame.method == METHOD]
    for level in sorted(frame.level.dropna().unique()):
        for subset in sorted(frame.loc[frame.level == level, "subset"].dropna().unique()):
            try:
                aggregate = ev.compute_aggregate_metrics(
                    metrics_path, METHOD, level, subset=subset
                )
            except ValueError as exc:
                print(f"  aggregate skip {level}/{subset}: {exc}")
                continue
            ev.write_aggregate_metrics(aggregate, Path(results_dir) / "metrics_aggregate.tsv")
            print(f"  aggregate {level}/{subset}: {len(aggregate)} metrics")


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.aggregate_only:
        run_aggregate(args.results_dir)
        return 0
    if args.dataset_manifest is None and (args.dataset_id is None or args.h5ad is None):
        print("ERROR: --dataset-manifest or both --dataset-id and --h5ad required.", file=sys.stderr)
        return 2
    modes = (["unconstrained", "immune"] if args.level == "both"
             else ["unconstrained"] if args.level == "native" else ["immune"])
    stages = ["embed", "annotate", "evaluate"] if args.stage == "all" else [args.stage]
    check_model_files(args.model_dir)
    print(f"SCimilarity model: {args.model_dir}\nModes: {modes}; stages: {stages}")

    cl_graph, _ = ev.load_cl_graph(args.models_dir, root=args.cl_root,
                                   restrict_to_root_subtree=True)
    full_cl_graph, _ = ev.load_cl_graph(args.models_dir, root=ev.CL_ROOT_CELL,
                                        restrict_to_root_subtree=True)
    print(f"  hematopoietic graph: {cl_graph.number_of_nodes()} nodes; "
          f"full CL graph: {full_cl_graph.number_of_nodes()} nodes")
    crosswalk = pl.load_scimilarity_crosswalk(args.crosswalk)
    if len(crosswalk["__exact__"]) != 203:
        raise RuntimeError("Expected the frozen 203-label SCimilarity crosswalk.")

    if args.dataset_manifest is not None:
        manifest = pl.load_manifest(args.dataset_manifest)
        manifest["_manifest_dir"] = args.dataset_manifest.parent
        datasets = [(row["dataset_id"], pl.resolve_h5ad_path(row, args.test17_dir))
                    for _, row in manifest.iterrows()]
    else:
        datasets = [(args.dataset_id, Path(args.h5ad))]

    for dataset_id, h5ad_path in datasets:
        if not Path(h5ad_path).exists():
            print(f"[{dataset_id}] ERROR: missing h5ad: {h5ad_path}", file=sys.stderr)
            if os.environ.get("BENCHMARK_RAISE_ON_ERROR"):
                raise FileNotFoundError(h5ad_path)
            continue
        try:
            # Each stage handles its own artifacts. Evaluation always runs so a
            # crash after prediction cannot leave metrics permanently skipped.
            process_dataset(dataset_id, Path(h5ad_path), modes, args.model_dir,
                            args.emb_dir, args.out_dir, args.raw_dir, args.results_dir,
                            cl_graph, full_cl_graph, args.models_dir, args.embed_block,
                            args.gpu_batch, args.knn_batch, args.k, args.ef,
                            args.include_ery_pl, args.skip_existing, stages)
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR processing {dataset_id}: {exc}", file=sys.stderr)
            if os.environ.get("BENCHMARK_RAISE_ON_ERROR"):
                raise
            continue
    run_aggregate(args.results_dir)
    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
