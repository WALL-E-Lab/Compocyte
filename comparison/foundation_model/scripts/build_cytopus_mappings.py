#!/usr/bin/env python3
"""Build and validate the four-method Cytopus-v2 prediction crosswalks.

Inputs are the frozen Compocyte Table S5 bridge, the reviewed CL-v2 maps, the
pinned CL OBO, and the Suco PBMC Cytopus hierarchy.  No predictions or models
are executed by this script.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import networkx as nx
import pandas as pd

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
sys.path.insert(0, str(HERE))

import evaluate_flat_and_hierarchical as ev  # noqa: E402
import cytopus_mapping as cm  # noqa: E402

OUT_FILES = {
    "azimuth_pbmcref": "azimuth_pbmc_to_cytopus_v2.csv",
    "celltypist_immune": "celltypist_to_cytopus_v2.csv",
    "panhuman_azimuth": "panhuman_to_cytopus_v2.csv",
    "scimilarity_native": "scimilarity_to_cytopus_v2.csv",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def freeze_hierarchy(graph: nx.DiGraph, path: Path) -> pd.DataFrame:
    depths = nx.single_source_shortest_path_length(graph, cm.CYTOPUS_ROOT)
    rows = [
        {"parent": parent, "child": child, "child_depth": depths[child]}
        for parent, child in graph.edges
    ]
    frame = pd.DataFrame(rows).sort_values(["child_depth", "parent", "child"])
    frame.to_csv(path, index=False)
    return frame


def build_ground_truth(bridge: pd.DataFrame, graph: nx.DiGraph) -> pd.DataFrame:
    audit = cm.read_csv(cm.MAP / "gt_cl_audit_v2.csv")
    published = bridge[bridge.mapping_type == "PBMC_extended_to_Cytopus"]
    by_cl = dict(zip(published.cl_id.astype(str), published.unified_cytopus.astype(str)))
    by_cl.pop("", None)
    rows = []
    for row in audit.to_dict(orient="records"):
        cl_id = str(row["cl_id"])
        target = str(row["tableS5_cytopus"])
        if cl_id and cl_id in by_cl and target != by_cl[cl_id]:
            raise ValueError(f"GT audit/Table S5 mismatch for {cl_id}: {target} vs {by_cl[cl_id]}")
        if target and target != "Remove" and target not in graph:
            raise ValueError(f"GT target absent from Cytopus graph: {target}")
        rows.append(
            {
                "method": "ground_truth",
                "original_label": row["original_label"],
                "cl_id": cl_id,
                "cl_label": row["cl_label"],
                "cytopus": target,
                "gt_status": row["status"],
                "mapping_source": "PBMC_extended_to_Cytopus",
                "note": row["note"],
                "mapping_version": cm.MAPPING_VERSION,
            }
        )
    out = pd.DataFrame(rows)
    # A CL ID can occur under a spelling alias (the v2 MAIT rescue), but its
    # Cytopus target and evaluation policy must be identical.
    check = out[out.cl_id != ""].groupby("cl_id").agg(
        n_targets=("cytopus", "nunique"), n_status=("gt_status", "nunique")
    )
    if (check.n_targets > 1).any() or (check.n_status > 1).any():
        raise ValueError("Conflicting ground-truth aliases in Cytopus mapping")
    return out


def build_cl_conflict_audit(
    bridge: pd.DataFrame,
    frames: dict[str, pd.DataFrame],
    resolver: cm.CytopusResolver,
) -> pd.DataFrame:
    """Expose depth/policy conflicts hidden by the three-in-one bridge."""

    pbmc = bridge[bridge.mapping_type == "PBMC_extended_to_Cytopus"]
    gt = dict(zip(pbmc.cl_id.astype(str), pbmc.unified_cytopus.astype(str)))
    native = {}
    for method, mapping_type in (
        ("celltypist_immune", "Celltypist_to_Cytopus"),
        ("azimuth_pbmcref", "Azimuth_to_Cytopus"),
    ):
        paper = cm.native_table_s5_map(bridge, mapping_type)
        for row in frames[method].to_dict(orient="records"):
            cl_id = str(row["cl_id"])
            label = str(row["original_label"])
            if cl_id and label in paper:
                native.setdefault(cl_id, {}).setdefault(method, set()).add(
                    f"{label}->{paper[label]}"
                )

    rows = []
    cl_ids = sorted((set(gt) | set(native)) - {""})
    for cl_id in cl_ids:
        native_values = native.get(cl_id, {})
        targets = {gt.get(cl_id, "")} - {""}
        for entries in native_values.values():
            targets |= {entry.rsplit("->", 1)[1] for entry in entries}
        if len(targets) <= 1:
            continue
        resolution = resolver.resolve_cl(cl_id)
        rows.append(
            {
                "cl_id": cl_id,
                "gt_tableS5": gt.get(cl_id, ""),
                "celltypist_tableS5": ";".join(
                    sorted(native_values.get("celltypist_immune", set()))
                ),
                "azimuth_tableS5": ";".join(
                    sorted(native_values.get("azimuth_pbmcref", set()))
                ),
                "distinct_tableS5_targets": ";".join(sorted(targets)),
                "cl_routed_prediction_target": resolution.cytopus,
                "prediction_mapping_source": resolution.mapping_source,
                "decision_note": resolution.note,
            }
        )
    return pd.DataFrame(rows)


def validate_method_frame(method: str, frame: pd.DataFrame, graph: nx.DiGraph) -> None:
    expected_rows = {
        "azimuth_pbmcref": 49,
        "celltypist_immune": 99,
        "panhuman_azimuth": 448,  # 446 shipped classes + Unassigned/False QC sentinels
        "scimilarity_native": 203,
    }[method]
    if len(frame) != expected_rows:
        raise ValueError(f"{method}: expected {expected_rows} rows, found {len(frame)}")
    if frame.original_label.duplicated().any():
        raise ValueError(f"{method}: duplicate native labels")
    invalid = frame[
        (frame.cytopus != "") & ~frame.cytopus.isin(graph.nodes)
    ][["original_label", "cytopus"]]
    if not invalid.empty:
        raise ValueError(f"{method}: targets outside Cytopus graph\n{invalid}")
    bad_status = frame[
        (frame.cytopus == "") & ~frame.mapping_status.isin(["unmapped", "unassigned"])
    ]
    if not bad_status.empty:
        raise ValueError(f"{method}: empty target without exclusion status")
    if (frame.mapping_version != cm.MAPPING_VERSION).any():
        raise ValueError(f"{method}: inconsistent mapping version")


def main() -> int:
    bridge = cm.load_bridge_and_validate()
    cytopus_graph = cm.load_cytopus_graph()
    cl_graph, cl_labels = ev.parse_cl_obo(cm.CL_OBO)
    resolver = cm.CytopusResolver(bridge, cl_graph, cytopus_graph)
    frames = cm.load_cl_v2_frames()

    edges = freeze_hierarchy(cytopus_graph, cm.MAP / "cytopus_pbmc_hierarchy_v2.csv")
    gt = build_ground_truth(bridge, cytopus_graph)
    gt.to_csv(cm.MAP / "ground_truth_cl_to_cytopus_v2.csv", index=False)

    outputs = {}
    for method, filename in OUT_FILES.items():
        mapped = cm.build_method_mapping(method, frames[method], bridge, resolver)
        validate_method_frame(method, mapped, cytopus_graph)
        mapped.to_csv(cm.MAP / filename, index=False)
        outputs[method] = mapped

    # Freeze the method-agnostic CL-routed map used by SCimilarity/Pan-human.
    cl_rows = {}
    for method in ("panhuman_azimuth", "scimilarity_native"):
        for row in frames[method].to_dict(orient="records"):
            cl_id = str(row["cl_id"])
            if not cl_id:
                continue
            canonical_label = cl_labels.get(cl_id, "")
            resolution = resolver.resolve_cl(cl_id, canonical_label)
            record = {
                "cl_id": cl_id,
                "cl_label": canonical_label or row["cl_label"],
                **resolution.as_dict(),
                "gt_tableS5_cytopus": resolver.gt_targets.get(cl_id, ""),
                "mapping_version": cm.MAPPING_VERSION,
            }
            if cl_id in cl_rows and cl_rows[cl_id] != record:
                raise ValueError(f"Non-deterministic CL resolution for {cl_id}")
            cl_rows[cl_id] = record
    pd.DataFrame(cl_rows.values()).sort_values("cl_id").to_csv(
        cm.MAP / "cl_to_cytopus_prediction_v2.csv", index=False
    )

    conflicts = build_cl_conflict_audit(bridge, frames, resolver)
    conflicts.to_csv(cm.MAP / "cl_cytopus_bridge_conflicts_v2.tsv", sep="\t", index=False)

    summary = pd.concat(outputs.values(), ignore_index=True)
    summary = (
        summary.groupby(
            ["method", "mapping_status", "mapping_source", "cytopus"], dropna=False
        )
        .size()
        .rename("n_native_labels")
        .reset_index()
        .sort_values(["method", "mapping_status", "mapping_source", "cytopus"])
    )
    summary.to_csv(cm.MAP / "cytopus_mapping_summary_v2.tsv", sep="\t", index=False)

    provenance = {
        "mapping_version": cm.MAPPING_VERSION,
        "no_model_inference": True,
        "table_s5": str(cm.TABLE_S5.relative_to(BENCH)),
        "table_s5_sha256": sha256(cm.TABLE_S5),
        "bridge": str(cm.BRIDGE.relative_to(BENCH)),
        "bridge_sha256": sha256(cm.BRIDGE),
        "cytopus_hierarchy_source": str(cm.HIERARCHY_PKL.relative_to(cm.REPO_ROOT)),
        "cytopus_hierarchy_sha256": sha256(cm.HIERARCHY_PKL),
        "cytopus_nodes": cytopus_graph.number_of_nodes(),
        "cytopus_edges": cytopus_graph.number_of_edges(),
        "cytopus_root": cm.CYTOPUS_ROOT,
        "cl_obo_sha256": sha256(cm.CL_OBO),
        "paperclip": {
            "compocyte": "bio_42381a727236",
            "cytopus_spectra": "PMC10958532",
            "scimilarity": "PMC11864978",
        },
        "ground_truth_rows": len(gt),
        "bridge_conflict_rows": len(conflicts),
        "method_rows": {method: len(frame) for method, frame in outputs.items()},
    }
    (cm.MAP / "cytopus_mapping_provenance_v2.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )

    print(f"Cytopus graph: {cytopus_graph.number_of_nodes()} nodes / {len(edges)} edges")
    print(f"Ground truth: {len(gt)} rows; bridge conflict audit: {len(conflicts)} rows")
    for method, frame in outputs.items():
        counts = frame.mapping_status.value_counts().to_dict()
        sources = frame.mapping_source.value_counts().to_dict()
        print(f"{method}: {len(frame)} rows; status={counts}; sources={sources}")
    print(f"Wrote {len(OUT_FILES) + 3} mapping tables plus audits to {cm.MAP}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
