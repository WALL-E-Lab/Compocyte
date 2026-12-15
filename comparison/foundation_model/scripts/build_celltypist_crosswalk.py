#!/usr/bin/env python3
"""Build the frozen CellTypist Immune -> CL-ID crosswalk.

Implements ``docs/pretrained_outofbox_benchmark_implementation.md`` §3.4.2
(M3 artifact ``mappings/celltypist_to_cl.csv``):

* Vocabulary source: the LIVE ``Immune_All_Low.pkl`` (98 labels, primary per
  plan -- matches the paper's ~100-label CellTypist comparison) and
  ``Immune_All_High.pkl`` (32 labels, sensitivity) shipped pkls pinned under
  ``models/celltypist/`` (v2, date 2022-07-16, Domínguez-Conde et al. 2022,
  doi 10.1126/science.abl5197).  NOTE (verified 2026-12-01): CellTypist's
  naming is inverted relative to intuition -- "Low" = low-hierarchy =
  HIGH-resolution (98 types), "High" = high-hierarchy = low-resolution
  (32 types).  The implementation doc's "100 CellTypist labels" corresponds
  to the Low model.
* Semantics: Compocyte Table S5 ``Celltypist_to_Cytopus`` (bioRxiv v2
  supplementary ``media-7.csv``, frozen copy in ``mappings/sources/``) is the
  curation aid; CL targets are resolved against the PINNED CL release
  (``models/cl.obo``, 2026-11-13) via exact-label -> exact-synonym lookup
  (same SOP as ``build_azimuth_pbmc_crosswalk.py``, whose OBO parser is
  reused verbatim).  Non-exact matches carry the mapping-plan §4.3 relation
  vocabulary (exact | broad | narrow | drop) plus a note.
* Coverage gate: 100% of the live per-model vocabulary must have a row --
  the script exits non-zero on gaps (gate runs by default; no separate flag
  file needed because the vocabulary is read directly from the pinned pkls).
* ``Heterogeneous`` (CellTypist majority-voting QC label, emitted only when
  ``min_prop > 0``) gets an explicit policy row (``relation=drop``); the
  scoring driver treats it as ``qc_flag=unassigned``.

Usage
-----
    python build_celltypist_crosswalk.py              # build + coverage gate
    python build_celltypist_crosswalk.py --skip-check # rebuild only (debug)
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent

DEFAULT_OBO = BENCH / "models" / "cl.obo"
DEFAULT_LOW_PKL = BENCH / "models" / "celltypist" / "Immune_All_Low.pkl"
DEFAULT_HIGH_PKL = BENCH / "models" / "celltypist" / "Immune_All_High.pkl"
DEFAULT_TABLE_S5 = BENCH / "mappings" / "sources" / "compocyte_biorxiv_v2_suppl_media-7.csv"
DEFAULT_OUT = BENCH / "mappings" / "celltypist_to_cl.csv"

# Reuse the pinned-OBO parser from the azimuth crosswalk builder (identical
# exact-label -> exact-synonym resolution semantics, single implementation).
sys.path.insert(0, str(HERE))
from build_azimuth_pbmc_crosswalk import parse_obo_names, resolve_cl  # noqa: E402

METHOD = "celltypist_immune"
CURATOR = "compocyte-tableS5-recuration+agent"
DATE = "2026-12-01"

# ---------------------------------------------------------------------------
# Expert-curated label -> CL-term mapping (mapping-plan §4 SOP step 2-3).
#
# Every ``obo_name`` below was verified to resolve (exact label or exact
# synonym) against the pinned CL release 2026-11-13.  ``relation``:
#   exact  = CL term is the direct equivalent of the CellTypist label
#   broad  = CL target is an ancestor / coarser than the label
#   narrow = CL target is a descendant / finer than the label
# Table S5 (Celltypist_to_Cytopus) references are folded into the notes.
# Labels absent from this dict fall back to naive singularisation
# ("B cells" -> "B cell") and must then resolve exactly; anything still
# unresolved fails the coverage gate and is printed for curation.
# ---------------------------------------------------------------------------
EXPERT_MAP: Dict[str, Dict[str, str]] = {
    # --- B lineage ---------------------------------------------------------
    "Age-associated B cells": {
        "obo_name": "age-associated B cell", "relation": "exact",
        "note": "Table S5: B"},
    "B cells": {"obo_name": "B cell", "relation": "exact"},
    "B-cell lineage": {
        "obo_name": "B cell", "relation": "broad",
        "note": "lineage-level label; no CL term for B-cell lineage as a whole"},
    "Follicular B cells": {
        "obo_name": "B cell", "relation": "broad",
        "note": "no human follicular B-cell CL term (Table S5: B)"},
    "Germinal center B cells": {"obo_name": "germinal center B cell", "relation": "exact"},
    "Proliferative germinal center B cells": {
        "obo_name": "germinal center B cell", "relation": "broad",
        "note": "proliferating GC-B state mapped to parent GC-B cell (Table S5: B)"},
    "Memory B cells": {"obo_name": "memory B cell", "relation": "exact"},
    "Naive B cells": {"obo_name": "naive B cell", "relation": "exact"},
    "Transitional B cells": {
        "obo_name": "transitional B cell", "relation": "exact",
        "note": "CL:0000818 'transitional stage B cell' via exact synonym"},
    "Large pre-B cells": {
        "obo_name": "large pre-B cell", "relation": "exact",
        "note": "CL:0000957 'large pre-B-II cell' via exact synonym"},
    "Small pre-B cells": {
        "obo_name": "small pre-B cell", "relation": "exact",
        "note": "CL:0002053 'CD22-positive, CD38-low small pre-B cell' via exact synonym"},
    "Pro-B cells": {"obo_name": "pro-B cell", "relation": "exact"},
    "Pre-pro-B cells": {
        "obo_name": "hematopoietic precursor cell", "relation": "broad",
        "note": "no pre-pro-B CL term; earliest B commitment mapped to hematopoietic precursor cell (Table S5: Blood)"},
    "Plasma cells": {"obo_name": "plasma cell", "relation": "exact"},
    "Plasmablasts": {"obo_name": "plasmablast", "relation": "exact"},
    # --- T / NK / ILC ------------------------------------------------------
    "T cells": {"obo_name": "T cell", "relation": "exact"},
    "NK cells": {"obo_name": "natural killer cell", "relation": "exact"},
    "CD16+ NK cells": {
        "obo_name": "CD16-positive, CD56-dim natural killer cell, human", "relation": "narrow",
        "note": "CD16+ NK = dominant blood CD56-dim NK (Table S5: CD56dim-NK)"},
    "CD16- NK cells": {
        "obo_name": "CD16-negative, CD56-bright natural killer cell, human", "relation": "narrow",
        "note": "CD16- NK = CD56-bright NK (Table S5: CD56bright-NK)"},
    "Transitional NK": {
        "obo_name": "natural killer cell", "relation": "broad",
        "note": "transitional NK stage; no dedicated CL term (Table S5: NK)"},
    "NKT cells": {
        "obo_name": "mature NK T cell", "relation": "exact",
        "note": "GT-audit vocabulary; 'natural killer T cell' is not a CL label in the pinned release (Table S5: NKT)"},
    "ILC": {"obo_name": "innate lymphoid cell", "relation": "exact"},
    "ILC precursor": {
        "obo_name": "innate lymphoid cell", "relation": "broad",
        "note": "ILC progenitor stage mapped to parent ILC (Table S5: ILC)"},
    "ILC1": {"obo_name": "ILC1, human", "relation": "exact", "note": "GT-audit vocabulary"},
    "ILC2": {
        "obo_name": "ILC2, human", "relation": "exact",
        "note": "CL:0001081 'group 2 innate lymphoid cell, human' via exact synonym"},
    "ILC3": {
        "obo_name": "ILC3, human", "relation": "exact",
        "note": "CL:0001078 'group 3 innate lymphoid cell, human' via exact synonym"},
    "MAIT cells": {
        "obo_name": "mucosal invariant T cell", "relation": "exact",
        "note": "CL:0000940 'mucosal-associated invariant T cell' (same term as azimuth pbmcref crosswalk)"},
    "gamma-delta T cells": {"obo_name": "gamma-delta T cell", "relation": "exact"},
    "CRTAM+ gamma-delta T cells": {
        "obo_name": "gamma-delta T cell", "relation": "broad",
        "note": "CRTAM+ gdT subset; no dedicated CL term (Table S5: gdT)"},
    "CD8a/a": {
        "obo_name": "CD8-positive, alpha-beta T cell", "relation": "broad",
        "note": "CD8aa T cells; dominant blood meaning mapped to CD8+ ab T cell (Table S5: CD8-T); intraepithelial alternative CL:0000797 flagged for review"},
    "CD8a/b(entry)": {
        "obo_name": "CD8-positive, alpha-beta T cell", "relation": "broad",
        "note": "thymic 'entry' stage; no dedicated CL term (Table S5: CD8-T)"},
    "Regulatory T cells": {"obo_name": "regulatory T cell", "relation": "exact"},
    "Treg(diff)": {
        "obo_name": "regulatory T cell", "relation": "broad",
        "note": "differentiated Treg mapped to parent regulatory T cell (Table S5: Treg)"},
    "Follicular helper T cells": {
        "obo_name": "T follicular helper cell", "relation": "exact",
        "note": "CL:0002038; GT-audit vocabulary (Table S5: CD4-T)"},
    "Type 1 helper T cells": {
        "obo_name": "T-helper 1 cell", "relation": "exact",
        "note": "CL:0000545; GT-audit vocabulary (Table S5: CD4-T)"},
    "Type 17 helper T cells": {
        "obo_name": "T-helper 17 cell", "relation": "exact",
        "note": "CL:0000899; GT-audit vocabulary (Table S5: CD4-T)"},
    "Memory CD4+ cytotoxic T cells": {
        "obo_name": "CD4-positive, alpha-beta cytotoxic T cell", "relation": "exact",
        "note": "CL:0000934; memory CD4 CTL state (Table S5: CD4-T)"},
    "Tcm/Naive cytotoxic T cells": {
        "obo_name": "CD8-positive, alpha-beta memory T cell", "relation": "broad",
        "note": "TCM/naive CD8 union label; Table S5: CD8-TCM; naive alternative CL:0000900 flagged for review"},
    "Tcm/Naive helper T cells": {
        "obo_name": "CD4-positive, alpha-beta memory T cell", "relation": "broad",
        "note": "TCM/naive CD4 union label; Table S5: CD4-TCM; naive alternative CL:0000895 flagged for review"},
    "Tem/Effector helper T cells": {
        "obo_name": "effector CD4-positive, alpha-beta T cell", "relation": "broad",
        "note": "same target as azimuth pbmcref 'CD4 TEM' row (Table S5: CD4-TEM)"},
    "Tem/Effector helper T cells PD1+": {
        "obo_name": "effector CD4-positive, alpha-beta T cell", "relation": "broad",
        "note": "PD1+ variant; Table S5 maps this label to CD8-T -- CD4 semantics kept here, divergence flagged"},
    "Tem/Temra cytotoxic T cells": {
        "obo_name": "CD8-positive, alpha-beta memory T cell", "relation": "broad",
        "note": "memory-family CD8 label (Table S5: CD8-T)"},
    "Tem/Trm cytotoxic T cells": {
        "obo_name": "CD8-positive, alpha-beta memory T cell", "relation": "broad",
        "note": "memory-family CD8 label (Table S5: CD8-T)"},
    "Trm cytotoxic T cells": {
        "obo_name": "CD8-positive, alpha-beta memory T cell", "relation": "broad",
        "note": "no human CD8 Trm CL term in pinned release; mapped to CD8 memory parent (Table S5: CD8-T)"},
    "T(agonist)": {
        "obo_name": "T cell", "relation": "broad",
        "note": "agonist-selection stage; no dedicated CL term (Table S5: T)"},
    # --- Cycling -----------------------------------------------------------
    "Cycling cells": {
        "obo_name": "hematopoietic cell", "relation": "broad",
        "note": "lineage-agnostic proliferating label; sits at the hierarchical reporting root by design -- granularity diagnostics (mean CL depth) will surface it"},
    "Cycling B cells": {"obo_name": "cycling B cell", "relation": "exact", "note": "CL:4033068"},
    "Cycling T cells": {"obo_name": "cycling T cell", "relation": "exact", "note": "CL:4033069"},
    "Cycling NK cells": {"obo_name": "cycling natural killer cell", "relation": "exact", "note": "CL:4033071"},
    "Cycling DCs": {"obo_name": "cycling dendritic cell", "relation": "exact", "note": "CL:4033070"},
    "Cycling monocytes": {"obo_name": "cycling monocyte", "relation": "exact", "note": "CL:4033073"},
    "Cycling gamma-delta T cells": {"obo_name": "cycling gamma-delta T cell", "relation": "exact", "note": "CL:4033072"},
    # --- DC ----------------------------------------------------------------
    "DC": {"obo_name": "dendritic cell", "relation": "exact"},
    "DC precursor": {
        "obo_name": "dendritic cell", "relation": "broad",
        "note": "DC progenitor stage mapped to parent DC (Table S5: DC)"},
    "DC1": {
        "obo_name": "CD141-positive myeloid dendritic cell", "relation": "narrow",
        "note": "DC1 = cDC1 (Table S5: cDC1)"},
    "DC2": {
        "obo_name": "CD1c-positive myeloid dendritic cell", "relation": "narrow",
        "note": "DC2 = cDC2 (Table S5: cDC2)"},
    "DC3": {
        "obo_name": "dendritic cell", "relation": "broad",
        "note": "LAMP3+ inflammatory DC3; no dedicated CL term (Table S5: cDC3)"},
    "Migratory DCs": {"obo_name": "migratory dendritic cell", "relation": "exact", "note": "CL:4047054"},
    "Transitional DC": {
        "obo_name": "dendritic cell", "relation": "broad",
        "note": "no 'transitional dendritic cell' CL term (Table S5: DC)"},
    "pDC": {"obo_name": "plasmacytoid dendritic cell", "relation": "exact"},
    "pDC precursor": {
        "obo_name": "plasmacytoid dendritic cell", "relation": "broad",
        "note": "pDC progenitor stage mapped to parent pDC (Table S5: Blood)"},
    # --- Monocyte / macrophage / granulocyte -------------------------------
    "Monocytes": {"obo_name": "monocyte", "relation": "exact"},
    "Classical monocytes": {
        "obo_name": "classical monocyte", "relation": "exact",
        "note": "Table S5: c-mono; GT datasets also use 'CD14-positive, CD16-negative classical monocyte' CL:0002057"},
    "Non-classical monocytes": {
        "obo_name": "non-classical monocyte", "relation": "exact",
        "note": "Table S5: nc-mono; GT datasets also use 'CD14-low, CD16-positive monocyte' CL:0002396"},
    "Monocyte precursor": {
        "obo_name": "monocyte", "relation": "broad",
        "note": "monocyte progenitor stage mapped to parent monocyte (Table S5: mono)"},
    "Macrophages": {"obo_name": "macrophage", "relation": "exact"},
    "Alveolar macrophages": {"obo_name": "alveolar macrophage", "relation": "exact"},
    "Erythrophagocytic macrophages": {
        "obo_name": "macrophage", "relation": "broad",
        "note": "no erythrophagocytic macrophage CL term (Table S5: M)"},
    "Intermediate macrophages": {
        "obo_name": "macrophage", "relation": "broad",
        "note": "no dedicated CL term (Table S5: M)"},
    "Intestinal macrophages": {
        "obo_name": "macrophage", "relation": "broad",
        "note": "no intestinal macrophage CL term (Table S5: M)"},
    "Kidney-resident macrophages": {
        "obo_name": "macrophage", "relation": "broad",
        "note": "no kidney-resident macrophage CL term (Table S5: M)"},
    "Kupffer cells": {"obo_name": "Kupffer cell", "relation": "exact"},
    "Hofbauer cells": {
        "obo_name": "Hofbauer cell", "relation": "exact",
        "note": "CL:3000001, placental macrophage; rare off-target prediction in blood"},
    "Mono-mac": {
        "obo_name": "macrophage", "relation": "broad",
        "note": "monocyte-macrophage transitional label (Table S5: M)"},
    "MNP": {"obo_name": "mononuclear phagocyte", "relation": "exact", "note": "CL:0000113 (Table S5: Blood)"},
    "Granulocytes": {"obo_name": "granulocyte", "relation": "exact"},
    "Neutrophils": {"obo_name": "neutrophil", "relation": "exact"},
    "Neutrophil-myeloid progenitor": {
        "obo_name": "granulocyte-macrophage progenitor", "relation": "broad",
        "note": "neutrophil-committed progenitor mapped to GMP ancestor; no dedicated CL term (Table S5: Blood)"},
    "Myelocytes": {"obo_name": "myelocyte", "relation": "exact", "note": "CL:0002193 (Table S5: Blood)"},
    "Promyelocytes": {"obo_name": "promyelocyte", "relation": "exact", "note": "CL:0000836 (Table S5: Blood)"},
    "Mast cells": {"obo_name": "mast cell", "relation": "exact"},
    # --- Progenitors / erythroid / MK --------------------------------------
    "HSC/MPP": {
        "obo_name": "hematopoietic stem cell", "relation": "broad",
        "note": "HSC+MPP union label; alternative CL:0008001 hematopoietic precursor cell (Table S5: Blood)"},
    "CMP": {"obo_name": "common myeloid progenitor", "relation": "exact", "note": "GT-audit vocabulary (Table S5: MCP)"},
    "GMP": {
        "obo_name": "granulocyte-macrophage progenitor", "relation": "exact",
        "note": "resolves via exact synonym to CL:0000557 'granulocyte monocyte progenitor cell' (Table S5: Blood)"},
    "ELP": {"obo_name": "early lymphoid progenitor", "relation": "exact", "note": "CL:0000936 (Table S5: Blood)"},
    "ETP": {
        "obo_name": "pro-T cell", "relation": "narrow",
        "note": "ETP (early T progenitor) mapped to pro-T cell CL:0000827; no dedicated CL term (Table S5: Blood)"},
    "Early lymphoid/T lymphoid": {
        "obo_name": "early lymphoid progenitor", "relation": "exact",
        "note": "early lymphoid/T-lymphoid union label; nearest CL term (Table S5: TNK)"},
    "Double-negative thymocytes": {
        "obo_name": "double negative thymocyte", "relation": "exact",
        "note": "CL:0002489; GT-audit vocabulary (Table S5: T)"},
    "Double-positive thymocytes": {
        "obo_name": "double-positive, alpha-beta thymocyte", "relation": "narrow",
        "note": "DP thymocyte mapped to alpha-beta DP term CL:0000809 (GT-audit vocabulary); gamma-delta DP alternative not modelled (Table S5: T)"},
    "Megakaryocyte precursor": {
        "obo_name": "megakaryocyte progenitor cell", "relation": "exact",
        "note": "CL:0000553 (via CFU-Meg exact synonym)"},
    "Early MK": {
        "obo_name": "megakaryocyte progenitor cell", "relation": "narrow",
        "note": "early MK stage; may span MEP CL:0000050 (Table S5: PL)"},
    "MEMP": {
        "obo_name": "megakaryocyte-erythroid progenitor cell", "relation": "narrow",
        "note": "MEMP (MK+erythroid+mast) mapped to MEP CL:0000050; mast branch dropped (Table S5: Blood)"},
    "Megakaryocyte-erythroid-mast cell progenitor": {
        "obo_name": "megakaryocyte-erythroid progenitor cell", "relation": "narrow",
        "note": "High-model spelling variant of MEMP; same MEP target CL:0000050 (Table S5: Blood)"},
    "Megakaryocytes/platelets": {
        "obo_name": "megakaryocyte", "relation": "narrow",
        "note": "MK/platelet union label mapped to megakaryocyte CL:0000556 (GT ery_pl bucket); platelet alternative CL:0000233 flagged for review (Table S5: PL)"},
    "Erythrocytes": {"obo_name": "erythrocyte", "relation": "exact"},
    "Erythroid": {
        "obo_name": "erythroid lineage cell", "relation": "exact",
        "note": "CL:0000764; same term as azimuth pbmcref 'Eryth' row (Table S5: ERY)"},
    "Early erythroid": {
        "obo_name": "erythroid lineage cell", "relation": "broad",
        "note": "erythroid stage label mapped to lineage term (same target as pbmcref 'Eryth'; Table S5: ERY)"},
    "Mid erythroid": {
        "obo_name": "erythroid lineage cell", "relation": "broad",
        "note": "erythroid stage label mapped to lineage term (Table S5: ERY)"},
    "Late erythroid": {
        "obo_name": "erythroid lineage cell", "relation": "broad",
        "note": "erythroid stage label mapped to lineage term (Table S5: ERY)"},
    # --- Non-hematopoietic (kept as scored wrong predictions; the shared ---
    # --- evaluator coerces non-subtree CL IDs to the reporting root) --------
    "Endothelial cells": {
        "obo_name": "endothelial cell", "relation": "exact",
        "note": "non-hematopoietic; scored as a prediction, not QC-dropped"},
    "Epithelial cells": {
        "obo_name": "epithelial cell", "relation": "exact",
        "note": "non-hematopoietic; scored as a prediction, not QC-dropped"},
    "Fibroblasts": {
        "obo_name": "fibroblast", "relation": "exact",
        "note": "non-hematopoietic; scored as a prediction, not QC-dropped"},
}

# Majority-voting QC label (emitted only when min_prop > 0; default 0 in the
# paper's setting) -> explicit policy row so the gate passes and the scoring
# driver treats it as qc_flag=unassigned.
POLICY_ROWS = [
    {
        "original_label": "Heterogeneous",
        "expanded_label": "Heterogeneous (majority-voting QC label)",
        "obo_name": "",
        "cl_id": "",
        "cl_label": "",
        "relation": "drop",
        "match_type": "policy",
        "note": "celltypist majority-voting QC label (min_prop>0 only); scored as qc_flag=unassigned (counted, dropped)",
    },
]


# ---------------------------------------------------------------------------
# Live vocabulary from the pinned pkls (no celltypist import needed)
# ---------------------------------------------------------------------------
def load_pkl_vocabulary(path: Path) -> Tuple[List[str], Dict[str, str]]:
    """Return (sorted label list, model description dict) from a pinned pkl."""
    with open(path, "rb") as fh:
        obj = pickle.load(fh)
    desc = obj.get("description", {}) or {}
    classes = [str(c) for c in obj["Model"].classes_]
    return sorted(classes), desc


# ---------------------------------------------------------------------------
# Naive fallback resolution (plural -> singular)
# ---------------------------------------------------------------------------
def naive_singular(label: str) -> Optional[str]:
    s = label.strip()
    for suffix in (" cells", "s"):
        if s.lower().endswith(suffix) and len(s) > len(suffix):
            cand = s[: -len(suffix)] + suffix[-1] if suffix == " cells" else s[:-1]
            if suffix == " cells":
                cand = s[: -len("cells")] + "cell"
            return cand
    return None


# ---------------------------------------------------------------------------
# Crosswalk construction
# ---------------------------------------------------------------------------
def build_crosswalk(
    low_pkl: Path,
    high_pkl: Path,
    obo_path: Path,
    table_s5_path: Optional[Path],
) -> pd.DataFrame:
    id_to_name, name_to_id, syn_to_id = parse_obo_names(obo_path)
    print(f"CL OBO {obo_path.name}: {len(id_to_name)} non-obsolete CL terms")

    table_s5: Dict[str, str] = {}
    if table_s5_path and Path(table_s5_path).exists():
        s5 = pd.read_csv(table_s5_path)
        sub = s5[s5["mapping_type"] == "Celltypist_to_Cytopus"]
        table_s5 = dict(zip(sub["author_labels"].astype(str).str.strip(),
                            sub["unified_ontogeny"].astype(str).str.strip()))
        print(f"Table S5 Celltypist_to_Cytopus: {len(table_s5)} rows (curation aid)")
    else:
        print("[warn] Table S5 source not found; notes will lack Cytopus references")

    rows: List[Dict] = []
    unresolved: List[str] = []
    seen_per_level: Dict[str, set] = {}

    for level, pkl in (("low", low_pkl), ("high", high_pkl)):
        vocab, desc = load_pkl_vocabulary(pkl)
        print(f"\n[{level}] {pkl.name}: {len(vocab)} labels "
              f"(version {desc.get('version')}, date {str(desc.get('date'))[:10]}, "
              f"source {desc.get('source')})")
        seen = seen_per_level.setdefault(level, set())
        for label in vocab + [p["original_label"] for p in POLICY_ROWS]:
            if label in seen:
                continue
            seen.add(label)

            # policy rows pass through verbatim
            pol = next((p for p in POLICY_ROWS if p["original_label"] == label), None)
            if pol is not None:
                row = dict(pol)
                row["level"] = level
                row["expanded_label"] = row["expanded_label"]
                rows.append(_finalize_row(row))
                continue

            entry = EXPERT_MAP.get(label)
            obo_name, relation, note = None, None, ""
            if entry is not None:
                obo_name = entry["obo_name"]
                relation = entry["relation"]
                note = entry.get("note", "")
            else:
                cand = naive_singular(label)
                if cand is not None:
                    obo_name = cand
                    relation = "exact"
            if obo_name is None:
                unresolved.append(f"{level}:{label}")
                obo_name, relation = "", "unresolved"

            cl_id, cl_label, match_type = resolve_cl(obo_name, name_to_id, syn_to_id, id_to_name)
            if cl_id is None and relation not in ("drop", "unresolved"):
                unresolved.append(f"{level}:{label} (obo_name '{obo_name}' did not resolve)")
                relation = "unresolved"

            if label in table_s5 and "Table S5" not in note:
                note = (note + "; " if note else "") + f"Table S5: {table_s5[label]}"

            rows.append(
                _finalize_row(
                    {
                        "level": level,
                        "original_label": label,
                        "expanded_label": label,
                        "obo_name": obo_name,
                        "cl_id": cl_id or "",
                        "cl_label": cl_label or "",
                        "relation": relation,
                        "match_type": match_type,
                        "note": note,
                    }
                )
            )

    df = pd.DataFrame(rows)
    df.insert(0, "method", METHOD)
    df = df[
        ["method", "level", "original_label", "expanded_label", "obo_name",
         "cl_id", "cl_label", "relation", "match_type", "note", "curator", "date"]
    ].sort_values(["level", "original_label"]).reset_index(drop=True)

    bad = df[(df["relation"] == "unresolved")]
    if len(bad):
        print("\n[FAIL] unresolved labels (add rows to EXPERT_MAP):")
        print(bad[["level", "original_label", "obo_name"]].to_string(index=False))
    else:
        print(f"\nresolved: {len(df[df['cl_id'] != ''])} rows -> CL IDs; "
              f"match types: {df['match_type'].value_counts().to_dict()}; "
              f"relations: {df['relation'].value_counts().to_dict()}")
    return df


def _finalize_row(row: Dict) -> Dict:
    row.setdefault("level", "")
    row.setdefault("expanded_label", row.get("original_label", ""))
    row["curator"] = CURATOR
    row["date"] = DATE
    return row


# ---------------------------------------------------------------------------
# Coverage gate (runs against the live pkl vocabularies by construction)
# ---------------------------------------------------------------------------
def check_coverage(df: pd.DataFrame, low_pkl: Path, high_pkl: Path) -> bool:
    ok = True
    for level, pkl in (("low", low_pkl), ("high", high_pkl)):
        vocab, _ = load_pkl_vocabulary(pkl)
        have = set(df.loc[df["level"] == level, "original_label"])
        gaps = [x for x in vocab if x not in have]
        print(f"[gate] {level}: {len(vocab)} live labels, {len(vocab) - len(gaps)} covered")
        if gaps:
            ok = False
            print(f"[FAIL] live labels missing from crosswalk: {gaps}")
    if ok:
        print("[OK] 100% coverage gate passed for both models")
    return ok


# ---------------------------------------------------------------------------
# Subtree audit: mapped CL IDs inside the hematopoietic reporting subtree
# ---------------------------------------------------------------------------
def audit_subtree(df: pd.DataFrame, obo_path: Path, root: str = "CL:0000988") -> None:
    import networkx as nx

    import importlib.util
    spec = importlib.util.spec_from_file_location("_obo_parser_tmp", Path(__file__))
    # reuse parse_cl_obo from the shared evaluator instead (networkx graph)
    sys.path.insert(0, str(HERE))
    from evaluate_flat_and_hierarchical import parse_cl_obo  # noqa: E402

    g, _ = parse_cl_obo(obo_path)
    if root in g:
        subtree = nx.descendants(g, root) | {root}
    else:
        return
    outside = sorted(set(df.loc[df["cl_id"] != "", "cl_id"]) - subtree)
    if outside:
        sub = df[df["cl_id"].isin(outside)][["level", "original_label", "cl_id", "cl_label"]]
        print(f"\n[audit] {len(outside)} mapped CL IDs OUTSIDE the hematopoietic subtree "
              f"(evaluator coerces them to the root -- intended for non-hematopoietic labels):")
        print(sub.to_string(index=False))
    else:
        print("[audit] all mapped CL IDs are inside the hematopoietic subtree")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cl-obo", type=Path, default=DEFAULT_OBO)
    ap.add_argument("--low-pkl", type=Path, default=DEFAULT_LOW_PKL)
    ap.add_argument("--high-pkl", type=Path, default=DEFAULT_HIGH_PKL)
    ap.add_argument("--table-s5", type=Path, default=DEFAULT_TABLE_S5)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--skip-check", action="store_true", help="Write the crosswalk even if labels are unresolved (debug).")
    args = ap.parse_args(argv)

    for p in (args.cl_obo, args.low_pkl, args.high_pkl):
        if not Path(p).exists():
            print(f"[FAIL] required file missing: {p}", file=sys.stderr)
            return 2

    df = build_crosswalk(args.low_pkl, args.high_pkl, args.cl_obo, args.table_s5)

    unresolved = df["relation"] == "unresolved"
    if unresolved.any() and not args.skip_check:
        print("\n[FAIL] unresolved labels -- refusing to write. "
              "Curate them in EXPERT_MAP and re-run.")
        return 1

    if not check_coverage(df, args.low_pkl, args.high_pkl) and not args.skip_check:
        return 1

    audit_subtree(df, args.cl_obo)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nwrote {args.out} ({len(df)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
