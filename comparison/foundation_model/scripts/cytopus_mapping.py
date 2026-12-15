#!/usr/bin/env python3
"""Versioned CL/native-label to Cytopus mapping utilities.

The published Compocyte Table S5 contains three *different* crosswalks.  In
particular, its PBMC author-label crosswalk is a ground-truth harmonization,
not a universally valid CL -> prediction-label function.  This module keeps
those roles separate:

* Azimuth PBMC and CellTypist use their native Table S5 mappings, with the
  reviewed CL-v2 corrections carried over where they change granularity.
* SCimilarity and Pan-human Azimuth use CL-v2 IDs followed by a deterministic,
  ontology-guarded CL -> Cytopus resolver.
* Ground truth always uses the published PBMC_extended_to_Cytopus direction.

No fuzzy label matching and no model inference are performed here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import pickle
from pathlib import Path
from typing import Any, Iterable

import networkx as nx
import pandas as pd

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
REPO_ROOT = BENCH.parents[1]
MAP = BENCH / "mappings"
MODELS = BENCH / "models"
BRIDGE = MAP / "cl_cytopus_bridge.csv"
TABLE_S5 = MAP / "sources" / "compocyte_biorxiv_v2_suppl_media-7.csv"
HIERARCHY_PKL = REPO_ROOT / "comparison" / "data" / "suco_pbmc" / "hierarchy.pkl"
CL_OBO = MODELS / "cl.obo"
CYTOPUS_ROOT = "Blood"
CL_ROOT_HEMATOPOIETIC = "CL:0000988"
MAPPING_VERSION = "cytopus-v2-cl-v2-qc-fix"

METHOD_LEVELS = {
    "panhuman_azimuth": "fine",
    "azimuth_pbmcref": "l2",
    "celltypist_immune": "low",
    "scimilarity_native": "native",
}


@dataclass(frozen=True)
class Resolution:
    """One auditable mapping decision."""

    cytopus: str
    mapping_status: str
    mapping_relation: str
    mapping_source: str
    support_cl_id: str = ""
    ontology_distance: int | str = ""
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def clean(series: pd.Series) -> pd.Series:
    """Stringify without turning missing values into the literal 'nan'."""

    return series.astype(object).where(series.notna(), "").astype(str)


def read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    kwargs.setdefault("keep_default_na", False)
    return pd.read_csv(path, **kwargs)


def nested_hierarchy_to_graph(hierarchy: dict[str, Any]) -> nx.DiGraph:
    """Convert the Suco nested dictionary to a parent -> child DiGraph."""

    graph = nx.DiGraph()

    def visit(node: str, children: dict[str, Any]) -> None:
        graph.add_node(node)
        for child, grandchildren in children.items():
            graph.add_edge(node, child)
            visit(child, grandchildren)

    for root, children in hierarchy.items():
        visit(root, children)
    return graph


def load_cytopus_graph(path: Path = HIERARCHY_PKL) -> nx.DiGraph:
    with path.open("rb") as handle:
        hierarchy = pickle.load(handle)
    graph = nested_hierarchy_to_graph(hierarchy)
    if CYTOPUS_ROOT not in graph:
        raise ValueError(f"Cytopus root {CYTOPUS_ROOT!r} absent from {path}")
    if not nx.is_arborescence(graph):
        raise ValueError("The pinned PBMC Cytopus hierarchy is not a rooted tree")
    return graph


def load_bridge_and_validate() -> pd.DataFrame:
    """Load the local bridge and verify it against the frozen supplement."""

    bridge = read_csv(BRIDGE)
    source = read_csv(TABLE_S5)
    expected = ["mapping_type", "original_label", "cl_id", "unified_cytopus"]
    if bridge.columns.tolist() != expected:
        raise ValueError(f"Unexpected bridge schema: {bridge.columns.tolist()}")
    left = bridge[["mapping_type", "original_label", "unified_cytopus"]].copy()
    right = source.rename(
        columns={"author_labels": "original_label", "unified_ontogeny": "unified_cytopus"}
    )
    key = ["mapping_type", "original_label", "unified_cytopus"]
    left_counts = left.groupby(key).size().rename("bridge_n").reset_index()
    right_counts = right.groupby(key).size().rename("source_n").reset_index()
    check = left_counts.merge(right_counts, on=key, how="outer", indicator=True)
    if not (
        check["_merge"].eq("both").all()
        and check["bridge_n"].eq(check["source_n"]).all()
    ):
        raise ValueError("cl_cytopus_bridge.csv differs from frozen Table S5")
    counts = bridge.groupby("mapping_type").size().to_dict()
    required = {
        "PBMC_extended_to_Cytopus": 105,
        "Celltypist_to_Cytopus": 100,
        "Azimuth_to_Cytopus": 58,
    }
    if counts != required:
        raise ValueError(f"Unexpected Table S5 row counts: {counts}")
    for mapping_type in ("Celltypist_to_Cytopus", "Azimuth_to_Cytopus"):
        sub = bridge[bridge.mapping_type == mapping_type]
        conflicts = sub.groupby("original_label").unified_cytopus.nunique()
        if (conflicts > 1).any():
            raise ValueError(f"Conflicting native mappings in {mapping_type}")
    return bridge


def native_table_s5_map(bridge: pd.DataFrame, mapping_type: str) -> dict[str, str]:
    sub = bridge[bridge.mapping_type == mapping_type]
    return dict(zip(sub.original_label.astype(str), sub.unified_cytopus.astype(str)))


def load_cl_v2_frames() -> dict[str, pd.DataFrame]:
    """Load the reviewed CL-v2 maps in one common schema."""

    frames: dict[str, pd.DataFrame] = {}

    az = read_csv(MAP / "azimuth_pbmc_L2_to_cl_v2.csv")
    frames["azimuth_pbmcref"] = pd.DataFrame(
        {
            "original_label": az.original_label,
            "cl_id": az.cl_id,
            "cl_label": az.cl_label,
            "cl_relation": az.relation,
            "level": "l2",
        }
    )

    ct = read_csv(MAP / "celltypist_to_cl_v2.csv")
    ct = ct[ct.level == "low"].copy()
    frames["celltypist_immune"] = pd.DataFrame(
        {
            "original_label": ct.original_label,
            "cl_id": ct.cl_id,
            "cl_label": ct.cl_label,
            "cl_relation": ct.relation,
            "level": "low",
        }
    )

    sc = read_csv(MAP / "scsimilarity_clname_to_clid_v2.csv")
    frames["scimilarity_native"] = pd.DataFrame(
        {
            "original_label": sc.original_label,
            "cl_id": sc.cl_id,
            "cl_label": sc.cl_label,
            "cl_relation": sc.relation,
            "level": "native",
        }
    )

    pa = read_csv(MAP / "panhuman_cl_crosswalk_v1.csv")
    overrides = read_csv(MAP / "panhuman_cl_overrides_v2.csv")
    pa = pa.set_index("Annotation_Label", drop=False)
    for row in overrides.itertuples(index=False):
        if row.original_label not in pa.index:
            raise ValueError(f"Pan-human override label absent: {row.original_label}")
        pa.loc[row.original_label, "CL_ID"] = row.new_cl_id
        pa.loc[row.original_label, "CL_Label"] = row.new_cl_label
        pa.loc[row.original_label, "CL_Match"] = row.relation
    frames["panhuman_azimuth"] = pd.DataFrame(
        {
            "original_label": pa.Annotation_Label,
            "cl_id": pa.CL_ID,
            "cl_label": pa.CL_Label,
            "cl_relation": pa.CL_Match,
            "level": "fine",
        }
    ).reset_index(drop=True)

    for method, frame in frames.items():
        for column in ("original_label", "cl_id", "cl_label", "cl_relation"):
            frame[column] = clean(frame[column])
        if frame.original_label.duplicated().any():
            duplicates = frame.loc[frame.original_label.duplicated(False), "original_label"]
            raise ValueError(f"Duplicate {method} labels: {sorted(set(duplicates))}")
    return frames


# Reviewed corrections where the native Table S5 target conflicts with the
# semantics/granularity adopted in CL v2.  Published targets remain in a
# separate output column, so every departure is explicit and reversible.
NATIVE_TARGET_OVERRIDES: dict[tuple[str, str], tuple[str, str]] = {
    ("azimuth_pbmcref", "NK"): (
        "NK",
        "CL v2 maps generic NK to CL:0000623; do not over-specify CD56dim-NK",
    ),
    ("azimuth_pbmcref", "Plasma"): (
        "PB",
        "Mature plasma cell maps to the PB parent, not the more specific plasmablast state",
    ),
    **{
        ("azimuth_pbmcref", f"NK_{i}"): (
            "NK",
            "CL v2 maps the numbered NK subcluster to generic CL:0000623",
        )
        for i in range(1, 5)
    },
    ("celltypist_immune", "Tcm/Naive helper T cells"): (
        "CD4-T",
        "CL v2 treats the naive/TCM union at their CD4 common parent",
    ),
    ("celltypist_immune", "Tcm/Naive cytotoxic T cells"): (
        "CD8-T",
        "CL v2 treats the naive/TCM union at their CD8 common parent",
    ),
    ("celltypist_immune", "Tem/Effector helper T cells PD1+"): (
        "CD4-T",
        "Correct the Table S5 helper/CD8 typo; this is a helper T-cell label",
    ),
}

# CL-routed prediction overrides.  These resolve conflicts between Table S5
# directions and encode Cytopus nodes/states that cannot be inferred safely
# from an exact PBMC author-label join.  They are intentionally keyed by CL ID,
# never by fuzzy text similarity.
CL_TARGET_OVERRIDES: dict[str, tuple[str, str]] = {
    # More specific dendritic identity is supported by both native Table S5
    # method maps; PBMC author cDC is deliberately broader.
    "CL:0002399": ("cDC2", "CD1c+ conventional DC; native Azimuth/CellTypist maps support cDC2"),
    # Cytopus has an explicit myeloid common-progenitor node (CellTypist CMP).
    "CL:0000049": ("MCP", "Common myeloid progenitor corresponds to Cytopus MCP"),
    # PBMC ground-truth Remove is not a prediction-drop rule.  Macrophage
    # predictions remain scored at the broad myeloid parent, as in Table S5.
    "CL:0000235": ("M", "Macrophage prediction scored at broad Cytopus myeloid parent"),
    "CL:0000583": ("M", "Alveolar macrophage prediction scored at broad myeloid parent"),
    "CL:0000097": ("Blood", "Mast-cell prediction retained at root, not silently dropped"),
    # Explicit Cytopus parents/states needed beyond the 105 PBMC author terms.
    "CL:0000113": ("M", "Mononuclear phagocyte union maps to the broad myeloid parent"),
    "CL:0000442": ("Blood", "Follicular dendritic cells are stromal, not conventional/myeloid DCs"),
    "CL:0000453": ("DC", "Langerhans cell has no PBMC leaf; use broad DC, not cDC"),
    "CL:0000553": ("Blood", "Megakaryocyte progenitor remains at root, consistent with Table S5"),
    "CL:0000557": ("Blood", "Granulocyte-monocyte progenitor remains at root, consistent with Table S5"),
    "CL:0000738": ("leukocyte", "Exact Cytopus leukocyte parent"),
    "CL:0000763": ("M", "Exact broad myeloid Cytopus parent"),
    "CL:0000765": ("ERY", "Erythroblast belongs to the Cytopus erythroid branch"),
    "CL:0000834": ("neutro", "Committed neutrophil progenitor maps to the neutrophil branch"),
    "CL:0002010": ("DC", "Pre-conventional DC maps to broad DC, matching native Table S5"),
    "CL:0002397": ("i-mono", "CD14+CD16+ monocyte is the intermediate-monocyte phenotype"),
    "CL:0002677": ("Treg", "Naive regulatory T cell remains in the Treg branch"),
    "CL:0002678": ("Treg", "Memory regulatory T cell remains in the Treg branch"),
    "CL:0000038": ("ERY", "Erythroid progenitor belongs to the Cytopus erythroid branch"),
    "CL:0001058": ("p-DC", "Human plasmacytoid DC exact Cytopus branch"),
    "CL:4033071": ("NK_proliferating", "Cytopus encodes proliferation as an underscore state"),
    "CL:4033074": ("CD8-T", "Cycling CD8 T cell; no CD8-specific proliferating node in PBMC tree"),
    "CL:4033075": ("CD4-T", "Cycling CD4 T cell; no CD4-specific proliferating node in PBMC tree"),
    "CL:0017009": ("AS-DC", "AXL+SIGLEC6+ dendritic cell corresponds to AS-DC"),
}

# Mixed-lineage native labels have no single CL ancestor that captures their
# Cytopus state.  They are native-label overrides, not invented CL mappings.
CL_ROUTED_NATIVE_OVERRIDES: dict[tuple[str, str], tuple[str, str]] = {
    ("panhuman_azimuth", "Cycling T/NK cell"): (
        "TNK_proliferating",
        "Mixed T/NK cycling label maps to their shared Cytopus proliferating parent",
    ),
    ("panhuman_azimuth", "CD8aa+ T cell"): (
        "CD8-T",
        "Native CD8 identity is retained although the shipped CL crosswalk uses generic T cell",
    ),
    ("panhuman_azimuth", "CD16 monocyte"): (
        "nc-mono",
        "Native CD16 monocyte identity matches non-classical monocytes; shipped generic monocyte CL is under-specific",
    ),
}

OUT_OF_DOMAIN_CL_OVERRIDES = {"CL:0000097", "CL:0000442"}

NATIVE_UNASSIGNED = {
    ("azimuth_pbmcref", "Unknown"),
    ("celltypist_immune", "Heterogeneous"),
    ("panhuman_azimuth", "Unassigned"),
    ("panhuman_azimuth", "False"),
}


class CytopusResolver:
    """Ontology-guarded resolver for CL-routed prediction vocabularies."""

    def __init__(self, bridge: pd.DataFrame, cl_graph: nx.DiGraph, cytopus_graph: nx.DiGraph):
        self.cl_graph = cl_graph
        self.cytopus_graph = cytopus_graph
        pbmc = bridge[bridge.mapping_type == "PBMC_extended_to_Cytopus"]
        self.gt_targets = dict(zip(pbmc.cl_id.astype(str), pbmc.unified_cytopus.astype(str)))
        self.gt_targets.pop("", None)
        self.gt_labels = dict(zip(pbmc.cl_id.astype(str), pbmc.original_label.astype(str)))
        self.anchors = {
            cl_id: target
            for cl_id, target in self.gt_targets.items()
            if target and target != "Remove"
        }
        self.anchors.update({cl_id: value[0] for cl_id, value in CL_TARGET_OVERRIDES.items()})
        self.reverse_cl = cl_graph.reverse(copy=False)
        self.hematopoietic = {CL_ROOT_HEMATOPOIETIC}
        if CL_ROOT_HEMATOPOIETIC in cl_graph:
            self.hematopoietic |= nx.descendants(cl_graph, CL_ROOT_HEMATOPOIETIC)
        self.cytopus_depth = nx.single_source_shortest_path_length(cytopus_graph, CYTOPUS_ROOT)
        self.cytopus_ancestors = {
            node: nx.ancestors(cytopus_graph, node) | {node} for node in cytopus_graph
        }

    def _out_of_domain(self, cl_id: str, label: str, reason: str = "") -> Resolution:
        note = "Valid CL prediction outside the PBMC Cytopus subtree; retained at Blood root"
        if reason:
            note += f"; {reason}"
        return Resolution(
            cytopus=CYTOPUS_ROOT,
            mapping_status="out_of_domain",
            mapping_relation="out_of_domain_root",
            mapping_source="explicit_root_fallback",
            support_cl_id=cl_id,
            ontology_distance="",
            note=f"{note} ({label or cl_id})",
        )

    @staticmethod
    def _unmapped(note: str, status: str = "unmapped") -> Resolution:
        return Resolution("", status, status, "unmapped", note=note)

    def _consensus_target(self, targets: Iterable[str]) -> tuple[str, bool]:
        unique = sorted(set(targets))
        if len(unique) == 1:
            return unique[0], False
        # If all candidates lie on one Cytopus path, retain the most specific
        # target (e.g. p-DC over DC).  If they disagree across branches, fall
        # back to their deepest common ancestor instead of picking a winner.
        comparable = all(
            other in self.cytopus_ancestors[node] or node in self.cytopus_ancestors[other]
            for i, node in enumerate(unique)
            for other in unique[i + 1 :]
        )
        if comparable:
            return max(unique, key=lambda node: self.cytopus_depth[node]), False
        ancestor_sets = [self.cytopus_ancestors[target] for target in unique]
        common = set.intersection(*ancestor_sets)
        if not common:
            raise ValueError(f"No common Cytopus ancestor for {unique}")
        target = max(common, key=lambda node: self.cytopus_depth[node])
        return target, True

    def resolve_cl(self, cl_id: str, cl_label: str = "") -> Resolution:
        cl_id = str(cl_id or "").strip()
        cl_label = str(cl_label or "").strip()
        if not cl_id or cl_id.lower() in {"nan", "unmapped", "unknown"}:
            return self._unmapped(f"No valid CL-v2 identifier for {cl_label or 'native label'}")
        if cl_id not in self.cl_graph:
            return self._unmapped(f"CL identifier {cl_id} is absent/obsolete in pinned CL")

        if cl_id in CL_TARGET_OVERRIDES:
            target, note = CL_TARGET_OVERRIDES[cl_id]
            status = "out_of_domain" if cl_id in OUT_OF_DOMAIN_CL_OVERRIDES else "mapped"
            relation = "curated_root" if status == "out_of_domain" else "curated_equivalent"
            return Resolution(
                target,
                status,
                relation,
                "curated_cl_override",
                support_cl_id=cl_id,
                ontology_distance=0,
                note=note,
            )

        # Exact published PBMC mappings take precedence over the generic CL
        # domain test.  This matters for broad progenitor/stem-cell terms that
        # sit outside the hematopoietic is_a subtree yet map to Blood in S5.
        if cl_id in self.gt_targets:
            target = self.gt_targets[cl_id]
            if target == "Remove":
                return self._out_of_domain(
                    cl_id, cl_label, "Table S5 Remove applies to GT, not prediction filtering"
                )
            return Resolution(
                target,
                "mapped",
                "tableS5_exact",
                "tableS5_cl_exact",
                support_cl_id=cl_id,
                ontology_distance=0,
                note="Exact CL-ID match in PBMC_extended_to_Cytopus",
            )

        # Check domain before ancestor propagation: non-hematopoietic cells can
        # share generic 'cell'/'stem cell' ancestors but must never inherit an
        # immune Cytopus label from them.
        if cl_id not in self.hematopoietic:
            return self._out_of_domain(cl_id, cl_label)

        if cl_id in self.anchors:
            target = self.anchors[cl_id]
            return Resolution(
                target,
                "mapped",
                "curated_equivalent",
                "curated_cl_override",
                support_cl_id=cl_id,
                ontology_distance=0,
                note="Reviewed CL-to-Cytopus anchor",
            )

        distances = nx.single_source_shortest_path_length(self.reverse_cl, cl_id)
        candidates = [(distance, node) for node, distance in distances.items() if node in self.anchors]
        if not candidates:
            return Resolution(
                CYTOPUS_ROOT,
                "mapped",
                "hematopoietic_root",
                "cl_domain_root",
                support_cl_id=CL_ROOT_HEMATOPOIETIC,
                note="Hematopoietic term without a more specific safe Cytopus anchor",
            )
        minimum = min(distance for distance, _ in candidates)
        nearest = sorted(node for distance, node in candidates if distance == minimum)
        target, consensus = self._consensus_target(self.anchors[node] for node in nearest)
        support = ";".join(nearest)
        target_values = ";".join(sorted({self.anchors[node] for node in nearest}))
        return Resolution(
            target,
            "mapped",
            "ontology_ancestor_consensus" if consensus else "ontology_ancestor",
            "cl_is_a_ancestor",
            support_cl_id=support,
            ontology_distance=minimum,
            note=(
                f"Nearest mapped CL ancestor(s) at distance {minimum}: {support}; "
                f"candidate Cytopus target(s): {target_values}"
            ),
        )

    def resolve_native(
        self,
        method: str,
        original_label: str,
        cl_id: str,
        cl_label: str,
        paper_target: str = "",
    ) -> Resolution:
        key = (method, original_label)
        if key in NATIVE_UNASSIGNED:
            return self._unmapped("Model/native vocabulary unassigned policy", "unassigned")
        if key in CL_ROUTED_NATIVE_OVERRIDES:
            target, note = CL_ROUTED_NATIVE_OVERRIDES[key]
            return Resolution(
                target,
                "mapped",
                "native_state_equivalent",
                "curated_native_override",
                support_cl_id=cl_id,
                ontology_distance=0 if cl_id else "",
                note=note,
            )
        if key in NATIVE_TARGET_OVERRIDES:
            target, note = NATIVE_TARGET_OVERRIDES[key]
            return Resolution(
                target,
                "mapped",
                "native_v2_correction",
                "native_tableS5_plus_v2_override",
                support_cl_id=cl_id,
                ontology_distance=0 if cl_id else "",
                note=note,
            )
        if paper_target:
            if paper_target == "Remove":
                return self._out_of_domain(cl_id, cl_label, "native Table S5 target was Remove")
            # Preserve the published native target but do not mislabel a
            # non-hematopoietic prediction as biologically mapped merely
            # because Table S5 scores it at the Blood root.
            if paper_target == CYTOPUS_ROOT and cl_id:
                domain_check = self.resolve_cl(cl_id, cl_label)
                if domain_check.mapping_status == "out_of_domain":
                    return Resolution(
                        paper_target,
                        "out_of_domain",
                        "native_tableS5_root",
                        "native_tableS5_direct",
                        support_cl_id=cl_id,
                        ontology_distance=0,
                        note="Published Blood-root target retained; CL term is outside PBMC Cytopus domain",
                    )
            return Resolution(
                paper_target,
                "mapped",
                "native_tableS5",
                "native_tableS5_direct",
                support_cl_id=cl_id,
                ontology_distance=0 if cl_id else "",
                note="Published native-label to Cytopus Table S5 mapping",
            )
        return self.resolve_cl(cl_id, cl_label)


def build_method_mapping(
    method: str,
    frame: pd.DataFrame,
    bridge: pd.DataFrame,
    resolver: CytopusResolver,
) -> pd.DataFrame:
    """Build one complete native-vocabulary mapping table."""

    native_type = {
        "azimuth_pbmcref": "Azimuth_to_Cytopus",
        "celltypist_immune": "Celltypist_to_Cytopus",
    }
    native_map = (
        native_table_s5_map(bridge, native_type[method]) if method in native_type else {}
    )
    source_rows = frame.to_dict(orient="records")
    if method == "panhuman_azimuth":
        present = {str(row["original_label"]) for row in source_rows}
        for sentinel in ("Unassigned", "False"):
            if sentinel not in present:
                source_rows.append(
                    {
                        "original_label": sentinel,
                        "cl_id": "",
                        "cl_label": "",
                        "cl_relation": "qc_sentinel",
                        "level": "fine",
                    }
                )
    rows: list[dict[str, Any]] = []
    for source_row in source_rows:
        label = str(source_row["original_label"])
        cl_id = str(source_row["cl_id"])
        paper_target = native_map.get(label, "")
        resolution = resolver.resolve_native(
            method,
            label,
            cl_id,
            str(source_row["cl_label"]),
            paper_target=paper_target,
        )
        if resolution.cytopus and resolution.cytopus not in resolver.cytopus_graph:
            raise ValueError(f"Invalid Cytopus target {resolution.cytopus} for {method}/{label}")
        rows.append(
            {
                "method": method,
                "level": source_row["level"],
                "original_label": label,
                "cl_id": cl_id,
                "cl_label": source_row["cl_label"],
                "cl_relation": source_row["cl_relation"],
                **resolution.as_dict(),
                "paper_cytopus": paper_target,
                "gt_tableS5_cytopus": resolver.gt_targets.get(cl_id, ""),
                "mapping_version": MAPPING_VERSION,
            }
        )
    return pd.DataFrame(rows)


def load_prediction_mapping(path: Path) -> pd.DataFrame:
    frame = read_csv(path)
    required = {
        "method",
        "level",
        "original_label",
        "cytopus",
        "mapping_status",
        "mapping_version",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} missing columns {sorted(missing)}")
    if frame.original_label.duplicated().any():
        raise ValueError(f"Duplicate native labels in {path}")
    return frame
