#!/usr/bin/env python3
"""Shared evaluation utilities for the out-of-box pretrained-model benchmark.

This module implements the metric contract from
``docs/pretrained_outofbox_benchmark_implementation.md`` §1:

* Flat (non-hierarchical) metrics at CL-ID level.
* Hierarchical metrics on the CL ``is_a`` DAG using Compocyte's
  ``Hierarchical_Metric``.
* Prediction / per-class / confusion / aggregate I/O in the benchmark layout.

The CL ontology is downloaded once from the pinned OBO release and parsed into
a ``networkx.DiGraph`` so that the existing hierarchical-metric class can be
re-used unchanged.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import requests


# ---------------------------------------------------------------------------
# Ontology pins (matching mappings/PROVENANCE.yml)
# ---------------------------------------------------------------------------
CL_OBO_URL_PINNED = "http://purl.obolibrary.org/obo/cl/releases/2026-11-13/cl.obo"
CL_OBO_URL_LATEST = "http://purl.obolibrary.org/obo/cl.obo"
CL_ROOT_CELL = "CL:0000000"          # root of the full CL DAG = "cell"
CL_ROOT_HEMATOPOIETIC = "CL:0000988"  # reporting root = "hematopoietic cell"


# ---------------------------------------------------------------------------
# CL ontology loading
# ---------------------------------------------------------------------------
def download_cl_obo(cache_path: Path, url: str = CL_OBO_URL_PINNED) -> Path:
    """Download the CL OBO file and cache it locally.

    Falls back to the latest PURL if the pinned release is unavailable.
    """
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return cache_path

    for u in (url, CL_OBO_URL_LATEST):
        try:
            r = requests.get(u, timeout=600)
            r.raise_for_status()
            cache_path.write_bytes(r.content)
            return cache_path
        except requests.RequestException as exc:
            warnings.warn(f"Failed to download CL OBO from {u}: {exc}")
    raise RuntimeError(
        "Could not download CL OBO. Please provide a local cl.obo file or "
        "check network connectivity."
    )


def parse_cl_obo(path: Union[str, Path]) -> Tuple[Any, Dict[str, str]]:
    """Parse a CL OBO file into a ``networkx.DiGraph`` and label dict.

    Nodes are CL IDs (``CL:0000000``). Edges point parent -> child along
    ``is_a`` relationships, which is the direction required by
    ``networkx.shortest_path(root, node)`` and the upstream
    ``Hierarchical_Metric`` class. Obsolete terms are skipped.
    """
    import networkx as nx

    g = nx.DiGraph()
    labels: Dict[str, str] = {}

    current_id: Optional[str] = None
    current_name: Optional[str] = None
    current_is_obsolete = False
    parents: List[str] = []
    in_term = False

    def flush_term() -> None:
        if current_id is None or current_is_obsolete:
            return
        g.add_node(current_id)
        labels[current_id] = current_name or current_id
        for p in parents:
            g.add_edge(p, current_id)

    with open(path) as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if line == "[Term]":
                flush_term()
                current_id = None
                current_name = None
                current_is_obsolete = False
                parents = []
                in_term = True
            elif line == "":
                if in_term:
                    flush_term()
                in_term = False
            elif in_term:
                if line.startswith("id: "):
                    current_id = line[4:].strip()
                elif line.startswith("name: "):
                    current_name = line[6:].strip()
                elif line.startswith("is_a: "):
                    parts = line[6:].strip().split(" ! ")
                    parent_id = parts[0].strip().split(" {")[0].strip()
                    parents.append(parent_id)
                elif line.strip() == "is_obsolete: true":
                    current_is_obsolete = True

    if in_term:
        flush_term()

    return g, labels


def load_cl_graph(
    cache_dir: Union[str, Path],
    root: str = CL_ROOT_HEMATOPOIETIC,
    restrict_to_root_subtree: bool = True,
) -> Tuple[Any, Dict[str, str]]:
    """Load the CL DAG, optionally restricted to descendants of ``root``.

    Parameters
    ----------
    cache_dir
        Directory where ``cl.obo`` is cached.
    root
        Node used as the reporting root (default: hematopoietic cell).
    restrict_to_root_subtree
        If ``True`` (default), return only the subgraph induced by ``root`` and
        its descendants. This matches the plan's "hematopoietic subtree for
        reporting" rule.

    Returns
    -------
    graph, labels
    """
    import networkx as nx

    cache_dir = Path(cache_dir)
    obo_path = download_cl_obo(cache_dir / "cl.obo")
    g, labels = parse_cl_obo(obo_path)

    if restrict_to_root_subtree and root in g:
        descendants = nx.descendants(g, root) | {root}
        g = g.subgraph(descendants).copy()
    elif root not in g:
        warnings.warn(
            f"Root {root} not found in CL graph; using full graph. "
            "Hierarchical metrics may behave unexpectedly."
        )

    return g, labels


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------
def _coerce_labels(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Ensure labels are string arrays."""
    return np.asarray(y_true, dtype=str), np.asarray(y_pred, dtype=str)


def _load_hierarchical_metric_class() -> Any:
    """Load Compocyte's Hierarchical_Metric without importing the full package."""
    repo_root = Path(__file__).resolve().parents[3]
    tools_path = repo_root / "src" / "Compocyte" / "core" / "tools.py"
    spec = importlib.util.spec_from_file_location("compocyte_tools", tools_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load Compocyte tools from {tools_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["compocyte_tools"] = module
    spec.loader.exec_module(module)
    return module.Hierarchical_Metric


def compute_flat_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Optional[List[str]] = None,
    zero_division: float = 0.0,
) -> Dict[str, Any]:
    """Flat (non-hierarchical) metrics at CL-ID level."""
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
    )

    y_true, y_pred = _coerce_labels(y_true, y_pred)

    if labels is None:
        labels = sorted(np.unique(np.concatenate([y_true, y_pred])))

    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(
        f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=zero_division)
    )
    micro_f1 = float(
        f1_score(y_true, y_pred, average="micro", labels=labels, zero_division=zero_division)
    )
    report = classification_report(
        y_true, y_pred, labels=labels, zero_division=zero_division, output_dict=True
    )
    for k, v in report.items():
        if isinstance(v, dict) and "support" in v:
            v["support"] = int(v["support"])
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "classification_report": report,
        "confusion_matrix": cm,
        "labels": labels,
    }


def compute_hierarchical_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cl_graph: Any,
    root: str = CL_ROOT_HEMATOPOIETIC,
) -> Dict[str, float]:
    """Hierarchical metrics on the CL DAG."""
    Hierarchical_Metric = _load_hierarchical_metric_class()

    y_true, y_pred = _coerce_labels(y_true, y_pred)
    nodes = set(cl_graph.nodes)

    yt = np.array([t if t in nodes else root for t in y_true])
    yp = np.array([p if p in nodes else root for p in y_pred])

    hm = Hierarchical_Metric(yt, yp, cl_graph, root_node=root)
    hP = hm.hP()
    hR = hm.hR()
    hF1 = hm.hF(beta=1)
    macro_hF1 = hm.macro_hF(beta=1)
    accuracy = float(np.mean(yt == yp))

    return {
        "hP": float(hP),
        "hR": float(hR),
        "hF1": float(hF1),
        "macro_hF1": float(macro_hF1),
        "accuracy": float(accuracy),
    }


def _augmented_set(cl_graph: Any, root: str, node: str) -> set:
    """Ancestor set of ``node`` including itself."""
    import networkx as nx

    try:
        path = nx.shortest_path(cl_graph, source=root, target=node)
    except Exception:
        return {root}
    return set(path)


def per_class_hierarchical_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cl_graph: Any,
    root: str = CL_ROOT_HEMATOPOIETIC,
    beta: float = 1.0,
) -> pd.DataFrame:
    """Compute hierarchical P/R/F for each *true* label."""
    y_true, y_pred = _coerce_labels(y_true, y_pred)
    nodes = set(cl_graph.nodes)
    yt = np.array([t if t in nodes else root for t in y_true])
    yp = np.array([p if p in nodes else root for p in y_pred])

    rows = []
    for label in np.unique(yt):
        idx = np.where(yt == label)[0]
        if len(idx) == 0:
            continue
        exact_match = (yt[idx] == yp[idx]).astype(int)
        hp_vals = []
        hr_vals = []
        for i in idx:
            t_anc = _augmented_set(cl_graph, root, yt[i])
            p_anc = _augmented_set(cl_graph, root, yp[i])
            inter = len(t_anc & p_anc)
            hp_vals.append(inter / len(p_anc) if len(p_anc) else 0.0)
            hr_vals.append(inter / len(t_anc) if len(t_anc) else 0.0)
        hP = float(np.mean(hp_vals))
        hR = float(np.mean(hr_vals))
        if hP + hR == 0:
            hF = 0.0
        else:
            hF = (beta ** 2 + 1) * hP * hR / (beta ** 2 * hP + hR)
        rows.append(
            {
                "cl_id": label,
                "support": int(len(idx)),
                f"hF{int(beta) if beta == int(beta) else beta}": round(hF, 4),
                "hR": round(hR, 4),
                "hP": round(hP, 4),
                "exact_accuracy": round(float(np.mean(exact_match)), 4),
            }
        )
    return pd.DataFrame(rows).sort_values("support", ascending=False)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def write_predictions(
    df: pd.DataFrame, out_path: Path, prefer_parquet: bool = True
) -> Path:
    """Write a prediction table (Parquet preferred; TSV.gz fallback)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if prefer_parquet:
        try:
            parquet_path = out_path.with_suffix(".parquet")
            df.to_parquet(parquet_path, index=False)
            return parquet_path
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"Parquet write failed ({exc}); falling back to TSV.")

    tsv_path = out_path.with_suffix(".tsv.gz")
    df.to_csv(tsv_path, sep="\t", index=False, compression="gzip")
    return tsv_path


def write_per_class_flat(
    report: Dict[str, Any],
    out_path: Path,
) -> Path:
    """Write a tidy per-class flat-metric table from ``classification_report``."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, vals in report.items():
        if not isinstance(vals, dict) or label in ("accuracy", "macro avg", "weighted avg"):
            continue
        rows.append(
            {
                "cl_id": label,
                "precision": vals.get("precision"),
                "recall": vals.get("recall"),
                "f1_score": vals.get("f1-score"),
                "support": int(vals.get("support", 0)),
            }
        )
    df = pd.DataFrame(rows).sort_values("support", ascending=False)
    df.to_csv(out_path, sep="\t", index=False)
    return out_path


def write_confusion_matrix(
    cm: np.ndarray,
    labels: List[str],
    out_path: Path,
) -> Path:
    """Write a labelled confusion matrix as a TSV."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(cm, index=labels, columns=labels)
    df.index.name = "true_cl_id"
    df.to_csv(out_path, sep="\t")
    return out_path


def append_metrics_per_dataset(
    metrics_row: Dict[str, Any],
    out_path: Path,
) -> Path:
    """Append one row to ``metrics_per_dataset.tsv``; create if missing."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    row_df = pd.DataFrame([metrics_row])
    if "subset" not in row_df.columns:
        row_df["subset"] = "primary"
    _subset = row_df["subset"].iloc[0]
    if out_path.exists():
        existing = pd.read_csv(out_path, sep="\t")
        if "subset" not in existing.columns:
            existing["subset"] = "primary"
        existing = existing[
            ~(
                (existing["method"] == metrics_row["method"])
                & (existing["dataset"] == metrics_row["dataset"])
                & (existing["level"] == metrics_row["level"])
                & (existing["subset"] == _subset)
            )
        ]
        combined = pd.concat([existing, row_df], ignore_index=True)
    else:
        combined = row_df
    combined.to_csv(out_path, sep="\t", index=False, float_format="%.6g")
    return out_path


def compute_aggregate_metrics(
    metrics_path: Path,
    method: str,
    level: str,
    metric_cols: Optional[List[str]] = None,
    ci: float = 0.95,
    n_boot: int = 2000,
    seed: int = 42,
    subset: str = "primary",
) -> pd.DataFrame:
    """Mean ± 95% bootstrap CI across datasets (one metric subset)."""
    rng = np.random.default_rng(seed)

    df = pd.read_csv(metrics_path, sep="\t")
    df = df[(df["method"] == method) & (df["level"] == level)]
    if "subset" in df.columns:
        df = df[df["subset"] == subset]
    elif subset != "primary":
        raise ValueError(f"No subset column in {metrics_path}")
    if df.empty:
        raise ValueError(
            f"No rows for method={method}, level={level}, subset={subset} in {metrics_path}"
        )

    if metric_cols is None:
        metric_cols = [
            "flat_accuracy",
            "flat_macro_f1",
            "flat_micro_f1",
            "hF1",
            "macro_hF1",
            "hR",
            "hP",
            "hierarchical_accuracy",
        ]

    rows = []
    for col in metric_cols:
        if col not in df.columns:
            continue
        vals = df[col].dropna().astype(float).values
        n = len(vals)
        if n == 0:
            continue
        mean = float(np.mean(vals))
        if n > 1:
            boot_means = np.mean(
                rng.choice(vals, size=(n_boot, n), replace=True), axis=1
            )
            lower, upper = np.percentile(
                boot_means, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100]
            )
        else:
            lower = upper = mean
        rows.append(
            {
                "method": method,
                "level": level,
                "subset": subset,
                "metric": col,
                "n_datasets": n,
                "mean": mean,
                f"ci_{int(ci * 100)}_lower": float(lower),
                f"ci_{int(ci * 100)}_upper": float(upper),
            }
        )
    if not rows:
        raise ValueError(f"No non-missing metric values for method={method}, level={level}, subset={subset}")
    return pd.DataFrame(rows)


def write_aggregate_metrics(
    aggregate_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Write aggregate metrics, replacing existing rows for the same method/level/subset."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if "subset" not in aggregate_df.columns:
        aggregate_df = aggregate_df.copy()
        aggregate_df["subset"] = "primary"
    if out_path.exists():
        existing = pd.read_csv(out_path, sep="\t")
        if "subset" not in existing.columns:
            existing["subset"] = "primary"
        key_cols = ["method", "level", "subset", "metric"]
        existing = existing.merge(
            aggregate_df[key_cols],
            on=key_cols,
            how="left",
            indicator=True,
        )
        existing = existing[existing["_merge"] == "left_only"].drop(columns=["_merge"])
        combined = pd.concat([existing, aggregate_df], ignore_index=True)
    else:
        combined = aggregate_df
    combined.to_csv(out_path, sep="\t", index=False, float_format="%.6g")
    return out_path


# ---------------------------------------------------------------------------
# Convenience CLI for testing the evaluation helpers standalone
# ---------------------------------------------------------------------------
def _build_demo() -> Tuple[pd.DataFrame, Any, Dict[str, str]]:
    """Build a tiny demo dataset and CL subgraph for unit testing."""
    import networkx as nx

    g = nx.DiGraph()
    edges = [
        ("CL:0000000", "CL:0000988"),  # cell -> hematopoietic
        ("CL:0000988", "CL:0000236"),  # hematopoietic -> B cell
        ("CL:0000988", "CL:0000624"),  # hematopoietic -> CD4 T
        ("CL:0000988", "CL:0000625"),  # hematopoietic -> CD8 T
        ("CL:0000988", "CL:0000738"),  # hematopoietic -> leukocyte
        ("CL:0000738", "CL:0000236"),  # leukocyte -> B cell
        ("CL:0000738", "CL:0000624"),  # leukocyte -> CD4 T
        ("CL:0000738", "CL:0000625"),  # leukocyte -> CD8 T
    ]
    g.add_edges_from(edges)
    labels = {
        "CL:0000000": "cell",
        "CL:0000988": "hematopoietic cell",
        "CL:0000738": "leukocyte",
        "CL:0000236": "B cell",
        "CL:0000624": "CD4 T cell",
        "CL:0000625": "CD8 T cell",
    }
    y_true = ["CL:0000236", "CL:0000624", "CL:0000625", "CL:0000236"]
    y_pred = ["CL:0000236", "CL:0000625", "CL:0000625", "CL:0000624"]
    df = pd.DataFrame({"true": y_true, "pred": y_pred})
    return df, g, labels


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(
        description="Standalone smoke test for the evaluation helpers."
    )
    ap.add_argument("--cache-dir", default="./models/cl")
    args = ap.parse_args()

    print("Loading CL graph (hematopoietic subtree)...")
    g, labels = load_cl_graph(args.cache_dir, root=CL_ROOT_HEMATOPOIETIC)
    print(f"  nodes: {g.number_of_nodes()}, edges: {g.number_of_edges()}")

    df, demo_g, demo_labels = _build_demo()
    print("\nDemo flat metrics:")
    flat = compute_flat_metrics(df["true"], df["pred"])
    print(json.dumps({k: flat[k] for k in ("accuracy", "macro_f1", "micro_f1")}, indent=2))

    print("\nDemo hierarchical metrics:")
    hier = compute_hierarchical_metrics(
        df["true"], df["pred"], demo_g, root=CL_ROOT_HEMATOPOIETIC
    )
    print(json.dumps(hier, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
