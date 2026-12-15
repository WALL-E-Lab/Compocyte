"""Regression tests for the four-method Cytopus-v2 mapping pipeline."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import networkx as nx
import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "comparison" / "foundation_model" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import cytopus_mapping as cm  # noqa: E402
import evaluate_flat_and_hierarchical as ev  # noqa: E402
import rescore_cytopus_v2 as resc  # noqa: E402


@pytest.fixture(scope="module")
def resolver():
    bridge = cm.load_bridge_and_validate()
    cl_graph, _ = ev.parse_cl_obo(cm.CL_OBO)
    return cm.CytopusResolver(bridge, cl_graph, cm.load_cytopus_graph())


def test_frozen_bridge_is_verbatim_table_s5():
    bridge = cm.load_bridge_and_validate()
    assert len(bridge) == 263
    assert bridge.groupby("mapping_type").size().to_dict() == {
        "PBMC_extended_to_Cytopus": 105,
        "Celltypist_to_Cytopus": 100,
        "Azimuth_to_Cytopus": 58,
    }
    # Repeated L2/L3 labels are consistent; the bridge must not silently dedupe
    # the published source or treat all three sections as one mapping type.
    az = bridge[bridge.mapping_type == "Azimuth_to_Cytopus"]
    assert az.original_label.duplicated().sum() == 10
    assert (az.groupby("original_label").unified_cytopus.nunique() == 1).all()


def test_cytopus_hierarchy_is_rooted_tree():
    graph = cm.load_cytopus_graph()
    assert graph.number_of_nodes() == 86
    assert graph.number_of_edges() == 85
    assert nx.is_arborescence(graph)
    assert nx.shortest_path(graph, "Blood", "CD4-T-naive") == [
        "Blood", "leukocyte", "TNK", "T", "abT", "CD4-T", "CD4-T-naive"
    ]
    assert "NK_proliferating" in graph


@pytest.mark.parametrize(
    ("cl_id", "target"),
    [
        ("CL:0000895", "CD4-T-naive"),
        ("CL:0002399", "cDC2"),
        ("CL:0000623", "NK"),
        ("CL:0002677", "Treg"),
        ("CL:0002678", "Treg"),
        ("CL:0001058", "p-DC"),
        ("CL:0000765", "ERY"),
        ("CL:0000038", "ERY"),
        ("CL:0002397", "i-mono"),
        ("CL:4033071", "NK_proliferating"),
        ("CL:0000235", "M"),
        ("CL:0011026", "Blood"),
    ],
)
def test_cl_routed_semantic_targets(resolver, cl_id, target):
    result = resolver.resolve_cl(cl_id)
    assert result.cytopus == target
    assert result.mapping_status == "mapped"
    assert result.cytopus in resolver.cytopus_graph


@pytest.mark.parametrize("cl_id", ["CL:0000115", "CL:0000097", "CL:0000442"])
def test_out_of_domain_is_explicit_not_dropped(resolver, cl_id):
    result = resolver.resolve_cl(cl_id)
    assert result.cytopus == "Blood"
    assert result.mapping_status == "out_of_domain"
    assert result.mapping_relation in {"out_of_domain_root", "curated_root"}


def test_missing_cl_never_uses_fuzzy_text_match(resolver):
    result = resolver.resolve_cl("", "B cell")
    assert result.cytopus == ""
    assert result.mapping_status == "unmapped"


def test_native_v2_granularity_corrections(resolver):
    nk = resolver.resolve_native("azimuth_pbmcref", "NK", "CL:0000623", "natural killer cell", "CD56dim-NK")
    assert nk.cytopus == "NK"
    assert nk.mapping_source == "native_tableS5_plus_v2_override"
    union = resolver.resolve_native(
        "celltypist_immune", "Tcm/Naive helper T cells", "CL:0000624", "CD4 T", "CD4-TCM"
    )
    assert union.cytopus == "CD4-T"
    typo = resolver.resolve_native(
        "celltypist_immune", "Tem/Effector helper T cells PD1+", "CL:0001044", "CD4 T", "CD8-T"
    )
    assert typo.cytopus == "CD4-T"
    mast = resolver.resolve_native("celltypist_immune", "Mast cells", "CL:0000097", "mast cell", "Blood")
    assert mast.cytopus == "Blood"
    assert mast.mapping_status == "out_of_domain"
    hsc = resolver.resolve_native("celltypist_immune", "HSC/MPP", "CL:0008001", "hematopoietic precursor cell", "Blood")
    assert hsc.cytopus == "Blood"
    assert hsc.mapping_status == "mapped"
    cd16 = resolver.resolve_native("panhuman_azimuth", "CD16 monocyte", "CL:0000576", "monocyte")
    assert cd16.cytopus == "nc-mono"
    plasma = resolver.resolve_native("azimuth_pbmcref", "Plasma", "CL:0000786", "plasma cell", "plasma-blast")
    assert plasma.cytopus == "PB"
    plasmablast = resolver.resolve_native("azimuth_pbmcref", "Plasmablast", "CL:0000980", "plasmablast", "plasma-blast")
    assert plasmablast.cytopus == "plasma-blast"


def test_full_native_vocabularies_have_valid_decisions(resolver):
    bridge = cm.load_bridge_and_validate()
    frames = cm.load_cl_v2_frames()
    expected = {
        "azimuth_pbmcref": 49,
        "celltypist_immune": 99,
        "panhuman_azimuth": 448,
        "scimilarity_native": 203,
    }
    for method, source in frames.items():
        mapped = cm.build_method_mapping(method, source, bridge, resolver)
        assert len(mapped) == expected[method]
        assert not mapped.original_label.duplicated().any()
        assert set(mapped.mapping_status) <= {"mapped", "out_of_domain", "unmapped", "unassigned"}
        targets = mapped.loc[mapped.cytopus != "", "cytopus"]
        assert targets.isin(resolver.cytopus_graph).all()
        excluded = mapped[mapped.cytopus == ""]
        assert set(excluded.mapping_status) <= {"unmapped", "unassigned"}


def test_saved_fair11_results_are_complete_and_use_qc_fix():
    results = REPO / "comparison" / "foundation_model" / "results_cytopus_v2" / "metrics_per_dataset.tsv"
    if not results.exists():
        pytest.skip("Run scripts/run_cytopus_v2_benchmark.sh to generate integration outputs")
    frame = pd.read_csv(results, sep="\t")
    assert len(frame) == 44
    assert frame.method.nunique() == 4
    assert frame.dataset.nunique() == 11
    assert not frame.duplicated(["method", "dataset"]).any()
    assert (frame.mapping_coverage == 1.0).all()
    fixed = frame[
        (frame.method == "celltypist_immune")
        & frame.dataset.isin(["Rabadam", "Binvignat"])
    ]
    assert len(fixed) == 2
    assert (fixed.prediction_source == "qc_fix_unfiltered").all()
    other = frame[~((frame.method == "celltypist_immune") & frame.dataset.isin(["Rabadam", "Binvignat"]))]
    assert (other.prediction_source == "saved_primary").all()


def test_pair_count_metric_matches_compocyte(resolver):
    rng = np.random.default_rng(42)
    labels = np.array([
        "Blood", "leukocyte", "TNK", "T", "CD4-T", "CD4-T-naive",
        "CD8-T", "CD8-TCM", "NK", "NK_proliferating", "B", "B-memory",
        "M", "mono", "c-mono", "DC", "cDC2", "p-DC", "ERY", "PL",
    ])
    yt = rng.choice(labels, size=500)
    yp = rng.choice(labels, size=500)
    graph = resolver.cytopus_graph
    expected_cls = ev._load_hierarchical_metric_class()
    expected = expected_cls(yt, yp, graph, root_node="Blood")
    actual = resc.hierarchical_tree_metrics(yt, yp, graph)
    assert actual["hP"] == pytest.approx(expected.hP(), rel=1e-12)
    assert actual["hR"] == pytest.approx(expected.hR(), rel=1e-12)
    assert actual["hF1"] == pytest.approx(expected.hF(1), rel=1e-12)
    assert actual["macro_hF1"] == pytest.approx(expected.macro_hF(1), rel=1e-12)
    assert actual["accuracy"] == pytest.approx(np.mean(yt == yp))
