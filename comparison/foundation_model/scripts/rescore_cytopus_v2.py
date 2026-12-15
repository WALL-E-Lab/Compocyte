#!/usr/bin/env python3
"""Rescore all four saved classifiers in the PBMC Cytopus ontology.

This is a mapping/evaluation-only run: no embeddings, model calls, or
re-inference.  The fair-11 comparison uses the reviewed CL-v2-derived Cytopus
crosswalks and the unfiltered QC-fixed CellTypist predictions for Rabadam and
Binvignat.  ERY/PL and Table S5 Remove ground-truth cells are excluded exactly
as in the Compocyte pretrained-model comparison; prediction-side Remove is
never used as a filter.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
sys.path.insert(0, str(HERE))

import cytopus_mapping as cm  # noqa: E402
import evaluate_flat_and_hierarchical as ev  # noqa: E402

PRED = BENCH / "predictions"
PRED_QC = BENCH / "predictions_qc_fix" / "celltypist_immune"
DEFAULT_OUT = BENCH / "results_cytopus_v2"
FAIR11 = [
    "Lee", "Li", "Heimlich", "Rodriguez_Ubreva", "Rabadam", "Binvignat",
    "Ivanova", "van_der_Wijst", "Ahern", "Kock", "Yazar",
]
MAIT_CL = "CL:0000940"
QC_FIX_DATASETS = {"Rabadam", "Binvignat"}

ARMS = [
    ("panhuman_azimuth", "fine", "azimuth_label", "panhuman_to_cytopus_v2.csv"),
    ("azimuth_pbmcref", "l2", "azimuth_label", "azimuth_pbmc_to_cytopus_v2.csv"),
    ("celltypist_immune", "low", "celltypist_label", "celltypist_to_cytopus_v2.csv"),
    ("scimilarity_native", "native", "scimilarity_label", "scimilarity_to_cytopus_v2.csv"),
]


def prediction_path(method: str, level: str, dataset: str) -> tuple[Path, str]:
    if method == "celltypist_immune" and dataset in QC_FIX_DATASETS:
        candidates = [
            PRED_QC / f"{dataset}_low_qcfix.parquet",
            PRED_QC / f"{dataset}_low_qcfix.tsv.gz",
        ]
        source_tag = "qc_fix_unfiltered"
    else:
        candidates = [
            PRED / method / f"{dataset}_{level}.parquet",
            PRED / method / f"{dataset}_{level}.tsv.gz",
        ]
        source_tag = "saved_primary"
    for path in candidates:
        if path.exists():
            return path, source_tag
    raise FileNotFoundError(f"No saved predictions for {method}/{level}/{dataset}: {candidates}")


def read_prediction(path: Path, rawcol: str) -> pd.DataFrame:
    columns = [rawcol, "qc_flag", "true_cl_id", "gt_status"]
    if path.suffix == ".parquet":
        return pd.read_parquet(path, columns=columns)
    return pd.read_csv(path, sep="\t", usecols=columns, keep_default_na=False)


def load_ground_truth_map() -> dict[str, str]:
    frame = cm.read_csv(cm.MAP / "ground_truth_cl_to_cytopus_v2.csv")
    frame = frame[(frame.cl_id != "") & (frame.cytopus != "") & (frame.cytopus != "Remove")]
    pairs = frame.groupby("cl_id").cytopus.nunique()
    if (pairs > 1).any():
        raise ValueError("Conflicting ground-truth CL -> Cytopus targets")
    return dict(zip(frame.cl_id.astype(str), frame.cytopus.astype(str)))


def hierarchical_tree_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    graph: nx.DiGraph,
    root: str = cm.CYTOPUS_ROOT,
) -> dict[str, float]:
    """Compocyte Hierarchical_Metric hP/hR/hF1 via cached label-pair counts.

    This is algebraically identical to the upstream implementation on a tree,
    including its over-specialization guard and inclusion of the root in each
    augmented path.  Counting label pairs rather than looping over every cell
    makes the million-cell datasets inexpensive to rescore.
    """

    yt, _ = ev._coerce_labels(y_true, y_pred)
    yp = np.asarray(y_pred, dtype=str)
    t_codes, t_labels = pd.factorize(yt)
    p_codes, p_labels = pd.factorize(yp)
    n_p = len(p_labels)
    pair_index = t_codes.astype(np.int64) * n_p + p_codes.astype(np.int64)
    pair_counts = np.bincount(pair_index, minlength=len(t_labels) * n_p)
    nonzero = np.flatnonzero(pair_counts)

    paths: dict[str, tuple[str, ...]] = {}

    def path(label: str) -> tuple[str, ...]:
        if label not in paths:
            if label not in graph:
                label = root
            paths[label] = tuple(nx.shortest_path(graph, source=root, target=label))
        return paths[label]

    numerator = 0
    pred_denominator = 0
    true_denominator = 0
    for flat_index in nonzero:
        count = int(pair_counts[flat_index])
        t_label = str(t_labels[flat_index // n_p])
        p_label = str(p_labels[flat_index % n_p])
        t_path = path(t_label)
        p_path = path(p_label)
        intersection = len(set(t_path).intersection(p_path))
        p_length = len(p_path)
        if intersection == len(t_path):
            p_length = intersection
        numerator += count * intersection
        pred_denominator += count * p_length
        true_denominator += count * len(t_path)

    h_p = numerator / pred_denominator if pred_denominator else 0.0
    h_r = numerator / true_denominator if true_denominator else 0.0
    h_f1 = 2 * h_p * h_r / (h_p + h_r) if h_p + h_r else 0.0
    return {
        "hP": float(h_p),
        "hR": float(h_r),
        "hF1": float(h_f1),
        # The pinned Compocyte implementation recomputes global hP/hR for each
        # class, so its macro_hF(1) equals hF(1).  Preserve that published
        # behavior for Fig.-4e comparability rather than silently changing it.
        "macro_hF1": float(h_f1),
        "accuracy": float(np.mean(yt == yp)),
    }


def empty_metrics() -> dict[str, float]:
    return {
        "flat_accuracy": np.nan,
        "flat_macro_f1": np.nan,
        "flat_micro_f1": np.nan,
        "hF1": np.nan,
        "macro_hF1": np.nan,
        "hR": np.nan,
        "hP": np.nan,
        "hierarchical_accuracy": np.nan,
    }


def score_one(
    method: str,
    level: str,
    rawcol: str,
    mapping: pd.DataFrame,
    gt_map: dict[str, str],
    graph: nx.DiGraph,
    dataset: str,
    out_dir: Path,
) -> tuple[dict, dict[str, dict[str, int]]]:
    src, source_tag = prediction_path(method, level, dataset)
    started = time.perf_counter()
    frame = read_prediction(src, rawcol)
    native = cm.clean(frame[rawcol])

    target_by_label = dict(zip(mapping.original_label, mapping.cytopus))
    status_by_label = dict(zip(mapping.original_label, mapping.mapping_status))
    source_by_label = dict(zip(mapping.original_label, mapping.mapping_source))
    pred = cm.clean(native.map(target_by_label).fillna(""))
    status = cm.clean(native.map(status_by_label).fillna("unmapped"))
    mapping_source = cm.clean(native.map(source_by_label).fillna("missing_native_row"))

    true_id = cm.clean(frame.true_cl_id)
    true_cytopus = cm.clean(true_id.map(gt_map).fillna(""))
    gt_status = cm.clean(frame.gt_status)
    gt_keep = (gt_status == "keep") | ((gt_status == "unknown") & (true_id == MAIT_CL))
    orig_qc = cm.clean(frame.qc_flag)

    model_qc_bad = orig_qc != "ok"
    mapping_bad = status.isin(["unmapped", "unassigned"]) | (pred == "")
    out_of_domain = status == "out_of_domain"
    evaluate = (gt_keep & ~model_qc_bad & ~mapping_bad).to_numpy()
    keep_np = gt_keep.to_numpy()
    qc_bad_np = model_qc_bad.to_numpy()
    map_bad_np = mapping_bad.to_numpy()
    out_np = out_of_domain.to_numpy()

    missing_truth = gt_keep & ~model_qc_bad & ~mapping_bad & (true_cytopus == "")
    if missing_truth.any():
        examples = sorted(set(true_id[missing_truth]))[:10]
        raise ValueError(f"{method}/{dataset}: evaluated GT without Cytopus target: {examples}")
    invalid_pred = sorted(set(pred[evaluate]) - set(graph.nodes))
    invalid_true = sorted(set(true_cytopus[evaluate]) - set(graph.nodes))
    if invalid_pred or invalid_true:
        raise ValueError(
            f"{method}/{dataset}: labels outside Cytopus graph: pred={invalid_pred}, true={invalid_true}"
        )

    eligible = int(keep_np.sum())
    qc_ok_eligible = int((keep_np & ~qc_bad_np).sum())
    n_eval = int(evaluate.sum())
    n_out = int((evaluate & out_np).sum())
    n_unmapped = int((keep_np & ~qc_bad_np & map_bad_np).sum())
    n_model_qc = int((keep_np & qc_bad_np).sum())
    n_unassigned = int((keep_np & (orig_qc == "unassigned").to_numpy()).sum())
    n_unassigned += int((keep_np & ~qc_bad_np & (status == "unassigned").to_numpy()).sum())
    n_inconsistent = int((keep_np & (orig_qc == "inconsistent").to_numpy()).sum())

    row = {
        "method": method,
        "dataset": dataset,
        "level": level,
        "subset": "primary",
        "ontology": "Cytopus_PBMC",
        "cytopus_root": cm.CYTOPUS_ROOT,
        "mapping_version": cm.MAPPING_VERSION,
        "prediction_source": source_tag,
        "prediction_file": str(src.relative_to(BENCH)),
        "n_total": int(len(frame)),
        "n_gt_eligible": eligible,
        "n_dropped_gt": int(len(frame) - eligible),
        "n_model_qc_excluded": n_model_qc,
        "n_unassigned": n_unassigned,
        "n_inconsistent": n_inconsistent,
        "n_unmapped": n_unmapped,
        "n_lowconf_dropped": 0,
        "n_out_of_domain_root": n_out,
        "n_evaluated": n_eval,
        "mapping_coverage": (n_eval / qc_ok_eligible) if qc_ok_eligible else np.nan,
        "biological_mapping_coverage": (
            (n_eval - n_out) / qc_ok_eligible if qc_ok_eligible else np.nan
        ),
        "evaluation_coverage": (n_eval / eligible) if eligible else np.nan,
        "min_confidence": np.nan,
        "device": "mapping-only-no-inference",
    }

    if n_eval:
        yt = true_cytopus.to_numpy()[evaluate]
        yp = pred.to_numpy()[evaluate]
        labels = sorted(np.unique(np.concatenate([yt, yp])))
        flat = ev.compute_flat_metrics(yt, yp, labels=labels)
        hier = hierarchical_tree_metrics(yt, yp, graph)
        row.update(
            {
                "flat_accuracy": flat["accuracy"],
                "flat_macro_f1": flat["macro_f1"],
                "flat_micro_f1": flat["micro_f1"],
                "hF1": hier["hF1"],
                "macro_hF1": hier["macro_hF1"],
                "hR": hier["hR"],
                "hP": hier["hP"],
                "hierarchical_accuracy": hier["accuracy"],
            }
        )
        ev.write_per_class_flat(
            flat["classification_report"],
            out_dir / "per_class_metrics" / method / f"{dataset}_{level}_flat.tsv",
        )
        cm_path = out_dir / "confusion" / method / f"{dataset}_{level}.tsv"
        cm_path.parent.mkdir(parents=True, exist_ok=True)
        confusion = pd.DataFrame(flat["confusion_matrix"], index=labels, columns=labels)
        confusion.index.name = "true_cytopus"
        confusion.to_csv(cm_path, sep="\t")
    else:
        row.update(empty_metrics())
    row["runtime_s"] = round(time.perf_counter() - started, 3)

    usage: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n_cells": 0, "n_evaluated": 0, "n_out_of_domain_root": 0}
    )
    total_counts = native.value_counts().to_dict()
    eval_counts = native[evaluate].value_counts().to_dict()
    out_counts = native[evaluate & out_np].value_counts().to_dict()
    for label, count in total_counts.items():
        usage[str(label)]["n_cells"] = int(count)
    for label, count in eval_counts.items():
        usage[str(label)]["n_evaluated"] = int(count)
    for label, count in out_counts.items():
        usage[str(label)]["n_out_of_domain_root"] = int(count)

    print(
        f"[{method}/{level}] {dataset}: eval={n_eval:,} unmapped={n_unmapped:,} "
        f"out-of-domain={n_out:,} acc={row['flat_accuracy']:.4f} hF1={row['hF1']:.4f}",
        flush=True,
    )
    return row, usage


def aggregate_coverage(metrics: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    count_columns = [
        "n_total", "n_gt_eligible", "n_dropped_gt", "n_model_qc_excluded",
        "n_unmapped", "n_out_of_domain_root", "n_evaluated",
    ]
    grouped = metrics.groupby(["method", "level"], as_index=False)[count_columns].sum()
    grouped["pct_model_qc_of_gt_eligible"] = (
        100 * grouped.n_model_qc_excluded / grouped.n_gt_eligible
    )
    grouped["pct_unmapped_of_gt_eligible"] = 100 * grouped.n_unmapped / grouped.n_gt_eligible
    grouped["pct_out_of_domain_of_gt_eligible"] = (
        100 * grouped.n_out_of_domain_root / grouped.n_gt_eligible
    )
    grouped["pct_mapped_of_gt_eligible"] = 100 * (
        grouped.n_evaluated - grouped.n_out_of_domain_root
    ) / grouped.n_gt_eligible
    grouped["mapping_coverage"] = (
        grouped.n_evaluated
        / (grouped.n_gt_eligible - grouped.n_model_qc_excluded)
    )
    grouped.to_csv(out_dir / "mapping_coverage_summary.tsv", sep="\t", index=False)
    return grouped


def paired_statistics(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    methods = [arm[0] for arm in ARMS]
    for metric in ("flat_accuracy", "flat_macro_f1", "hF1", "hP", "hR"):
        values = {}
        for method in methods:
            sub = metrics[metrics.method == method].set_index("dataset").loc[FAIR11]
            values[method] = sub[metric].to_numpy(dtype=float)
        means = {method: float(np.nanmean(value)) for method, value in values.items()}
        best = max(means, key=means.get)
        for method in methods:
            if method == best:
                continue
            try:
                result = wilcoxon(values[best], values[method], zero_method="wilcox")
                pvalue = float(result.pvalue)
            except ValueError:
                pvalue = np.nan
            rows.append(
                {
                    "metric": metric,
                    "best_method": best,
                    "comparison_method": method,
                    "best_mean": means[best],
                    "comparison_mean": means[method],
                    "wilcoxon_pvalue": pvalue,
                    "n_datasets": len(FAIR11),
                }
            )
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    graph = cm.load_cytopus_graph()
    gt_map = load_ground_truth_map()
    rows = []
    all_usage: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: {"n_cells": 0, "n_evaluated": 0, "n_out_of_domain_root": 0}
    )
    mapping_frames = {}
    for method, level, rawcol, filename in ARMS:
        mapping = cm.load_prediction_mapping(cm.MAP / filename)
        if not (mapping.method == method).all() or not (mapping.level == level).all():
            raise ValueError(f"Method/level mismatch in {filename}")
        mapping_frames[method] = mapping
        for dataset in FAIR11:
            row, usage = score_one(method, level, rawcol, mapping, gt_map, graph, dataset, out_dir)
            rows.append(row)
            for label, counts in usage.items():
                for key, value in counts.items():
                    all_usage[(method, label)][key] += value

    metrics = pd.DataFrame(rows)
    expected = {(method, dataset) for method, *_ in ARMS for dataset in FAIR11}
    observed = set(zip(metrics.method, metrics.dataset))
    if observed != expected or len(metrics) != 44:
        raise ValueError("Incomplete fair-11 four-method metric matrix")
    metrics.to_csv(out_dir / "metrics_per_dataset.tsv", sep="\t", index=False)

    coverage_columns = [
        "method", "dataset", "level", "subset", "prediction_source", "n_total",
        "n_gt_eligible", "n_dropped_gt", "n_model_qc_excluded", "n_unassigned",
        "n_inconsistent", "n_unmapped", "n_out_of_domain_root", "n_evaluated",
        "mapping_coverage", "biological_mapping_coverage", "evaluation_coverage",
    ]
    metrics[coverage_columns].to_csv(
        out_dir / "mapping_coverage_per_dataset.tsv", sep="\t", index=False
    )
    aggregate_coverage(metrics, out_dir)

    aggregates = []
    for method, level, _, _ in ARMS:
        aggregates.append(
            ev.compute_aggregate_metrics(
                out_dir / "metrics_per_dataset.tsv", method, level, subset="primary"
            )
        )
    pd.concat(aggregates, ignore_index=True).to_csv(
        out_dir / "metrics_aggregate.tsv", sep="\t", index=False
    )
    paired_statistics(metrics).to_csv(out_dir / "wilcoxon_vs_best.tsv", sep="\t", index=False)

    usage_rows = []
    for (method, label), counts in sorted(all_usage.items()):
        mapping = mapping_frames[method]
        hit = mapping[mapping.original_label == label]
        if len(hit) == 1:
            info = hit.iloc[0]
            target = info.cytopus
            status = info.mapping_status
            source = info.mapping_source
            cl_id = info.cl_id
        else:
            target = ""
            status = "unmapped"
            source = "missing_native_row"
            cl_id = ""
        usage_rows.append(
            {
                "method": method,
                "original_label": label,
                "cl_id": cl_id,
                "cytopus": target,
                "mapping_status": status,
                "mapping_source": source,
                **counts,
            }
        )
    usage = pd.DataFrame(usage_rows)
    usage["evaluation_fraction"] = usage.n_evaluated / usage.n_cells
    usage.to_csv(out_dir / "prediction_label_usage.tsv", sep="\t", index=False)

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mapping_version": cm.MAPPING_VERSION,
        "no_model_inference": True,
        "datasets": FAIR11,
        "n_metric_rows": len(metrics),
        "methods": [arm[0] for arm in ARMS],
        "qc_fix": {
            "method": "celltypist_immune",
            "datasets": sorted(QC_FIX_DATASETS),
            "source": "predictions_qc_fix/celltypist_immune/*_low_qcfix",
        },
        "ground_truth_policy": "Table S5 Remove and ERY/PL excluded; CL-v2 MAIT alias rescued",
        "prediction_remove_policy": "never drop predictions based on Table S5 Remove",
        "out_of_domain_policy": "retain at Blood root and report n_out_of_domain_root",
        "hierarchical_metric": "Compocyte Hierarchical_Metric-compatible pair-count implementation",
        "outputs": [
            "metrics_per_dataset.tsv", "metrics_aggregate.tsv",
            "mapping_coverage_per_dataset.tsv", "mapping_coverage_summary.tsv",
            "prediction_label_usage.tsv", "wilcoxon_vs_best.tsv",
            "per_class_metrics/", "confusion/",
        ],
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nWrote fair-11 Cytopus results to {out_dir}")
    print(metrics.groupby("method")[["flat_accuracy", "hF1", "hP", "hR"]].mean().round(4))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
