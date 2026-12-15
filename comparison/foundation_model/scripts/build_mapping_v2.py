#!/usr/bin/env python3
"""Build mapping v2 files for the 4 SOTA methods + GT audit fix.

Inputs (v1, frozen): comparison/foundation_model/mappings/
Outputs (v2): same dir, *_v2.csv + gt_cl_audit_v2.csv + mapping_change_log_v2.tsv

Design: correct semantics, not accuracy inflation. Union labels get relation=union
with a documented common-parent scoring target. No model inference here.
"""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
MAP = BENCH / "mappings"
sys.path.insert(0, str(HERE))
import evaluate_flat_and_hierarchical as ev  # noqa: E402

CL_OBO = BENCH / "models" / "cl.obo"
DATE = "2026-12-08"
CURATOR = "mapping-v2-benchmark"

def cl_labels():
    g, labels = ev.parse_cl_obo(CL_OBO)
    return labels

LABELS = None

def lab(cid):
    return LABELS.get(cid, "")

# ---------------- Azimuth PBMC v2 ----------------
AZ_TARGET_OVERRIDES = {
    # label: (new_cl, new_relation, note)
    "CD4 TCM": ("CL:0000904", "exact", "v2: central-memory CD4 exact term exists in pinned CL; replaces generic memory parent"),
    "CD8 TCM": ("CL:0000907", "exact", "v2: central-memory CD8 exact term exists; replaces generic memory parent"),
    "CD4 TEM": ("CL:0000905", "exact", "v2: effector-memory CD4 exact term exists; replaces effector parent"),
    "CD8 TEM": ("CL:0000913", "exact", "v2: effector-memory CD8 exact term exists; replaces effector parent"),
    "CD8 TEM_4": ("CL:0000913", "broad", "v2: numbered subcluster to effector-memory CD8 parent"),
    "CD8 TEM_5": ("CL:0000913", "broad", "v2: numbered subcluster to effector-memory CD8 parent"),
    "CD8 TEM_6": ("CL:0000913", "broad", "v2: numbered subcluster to effector-memory CD8 parent"),
    "NK": ("CL:0000623", "exact", "v2: bulk NK to generic NK; prior CD16-dim narrow target over-specified"),
    "NK_1": ("CL:0000623", "broad", "v2: NK subcluster to generic NK parent"),
    "NK_2": ("CL:0000623", "broad", "v2: NK subcluster to generic NK parent"),
    "NK_3": ("CL:0000623", "broad", "v2: NK subcluster to generic NK parent"),
    "NK_4": ("CL:0000623", "broad", "v2: NK subcluster to generic NK parent"),
    "NK Proliferating": ("CL:4033071", "exact", "v2: cycling NK exact term"),
    "CD4 Proliferating": ("CL:4033075", "exact", "v2: cycling CD4 ab T exact term"),
    "CD8 Proliferating": ("CL:4033074", "exact", "v2: cycling CD8 ab T exact term"),
    "Treg Memory": ("CL:0002678", "exact", "v2: memory regulatory T exact term"),
    "Treg Naive": ("CL:0002677", "exact", "v2: naive regulatory T exact term"),
    "ASDC": ("CL:0017009", "exact", "v2: Axl+ dendritic cell human exact term"),
    "cDC2_1": ("CL:0002399", "broad", "v2: numbered subcluster; relation exact->broad"),
    "cDC2_2": ("CL:0002399", "broad", "v2: numbered subcluster; relation exact->broad"),
    "gdT_1": ("CL:0000798", "broad", "v2: numbered subcluster; relation exact->broad"),
    "gdT_2": ("CL:0000798", "broad", "v2: numbered subcluster; relation exact->broad"),
    "gdT_3": ("CL:0000798", "broad", "v2: numbered subcluster; relation exact->broad"),
    "gdT_4": ("CL:0000798", "broad", "v2: numbered subcluster; relation exact->broad"),
}

# ---------------- CellTypist v2 ----------------
CT_TARGET_OVERRIDES = {
    "Follicular B cells": ("CL:0000843", "exact", "v2: follicular B cell term exists; prior generic-B claim incorrect"),
    "Tcm/Naive helper T cells": ("CL:0000624", "union", "v2: union of naive CD4 CL:0000895 + central-memory CD4 CL:0000904; scored at common CD4 ab T parent"),
    "Tcm/Naive cytotoxic T cells": ("CL:0000625", "union", "v2: union of naive CD8 CL:0000900 + central-memory CD8 CL:0000907; scored at common CD8 ab T parent"),
    "Tem/Temra cytotoxic T cells": ("CL:0000909", "union", "v2: memory-family CD8 union; generic memory kept as scoring parent, not exact"),
    "Tem/Trm cytotoxic T cells": ("CL:0000909", "union", "v2: memory-family CD8 union; generic memory kept as scoring parent, not exact"),
    "Trm cytotoxic T cells": ("CL:0000909", "union", "v2: tissue-resident biology not in pinned CL for blood; union, scoring parent generic CD8 memory"),
    "HSC/MPP": ("CL:0008001", "union", "v2: HSC+MPP union; scored at hematopoietic precursor parent"),
    "Early lymphoid/T lymphoid": ("CL:0000936", "union", "v2: early-lymphoid/T union; nearest term kept as parent, not exact"),
    "MEMP": ("CL:0000050", "union", "v2: MK+erythroid+mast union; MEP kept as scoring parent"),
    "Megakaryocyte-erythroid-mast cell progenitor": ("CL:0000050", "union", "v2: spelling variant of MEMP; same union handling"),
    "Megakaryocytes/platelets": ("CL:0000556", "union", "v2: MK/platelet union; MK kept as scoring parent, platelet CL:0000233 alternate"),
    "Memory CD4+ cytotoxic T cells": ("CL:0000934", "broad", "v2: target drops memory qualifier; exact->broad"),
    "Pre-pro-B cells": ("CL:0002045", "exact", "v2: fraction A pre-pro B exact term"),
    "Mono-mac": ("CL:0000113", "broad", "v2: mononuclear phagocyte common parent instead of macrophage-only"),
}
CT_ALTERNATES = {
    "Tcm/Naive helper T cells": "CL:0000895|CL:0000904",
    "Tcm/Naive cytotoxic T cells": "CL:0000900|CL:0000907",
    "HSC/MPP": "CL:0000037|CL:0008001",
    "MEMP": "CL:0000050|CL:0000831",
    "Megakaryocyte-erythroid-mast cell progenitor": "CL:0000050|CL:0000831",
    "Megakaryocytes/platelets": "CL:0000556|CL:0000233",
}

# ---------------- Panhuman overrides v2 ----------------
PANHUMAN_OVERRIDES = [
    # (Annotation_Label, new CL, relation, evidence)
    ("CD14/CD16 monocyte", "CL:0002393", "exact", "v2: intermediate monocyte definition matches CD14+CD16+"),
    ("CXCL13 exhausted CD8 T cell", "CL:0020031", "exact", "v2: CD8 exhausted ab T exact term"),
    ("CD8 T cell", "CL:0000625", "exact", "v2: CD8 ab T; prior generic T-cell mapping under-specific"),
    ("GZMB CD8 T cell", "CL:0000794", "broad", "v2: cytotoxic CD8; memory-effector GZMB state generalized"),
    ("KLRB1 CD8 T cell", "CL:0000625", "broad", "v2: KLRB1 CD8 generalized to CD8 ab T parent"),
    ("Treg cell", "CL:0000815", "exact", "v2: generic regulatory T; prior CD4/CD25-specific target over-specified"),
]

def build_azimuth_v2(change_rows):
    df = pd.read_csv(MAP / "azimuth_pbmc_L2_to_cl.csv")
    for label, (new_cl, new_rel, note) in AZ_TARGET_OVERRIDES.items():
        m = df.original_label == label
        assert m.sum() == 1, f"azimuth label missing/ambiguous: {label}"
        old_cl = df.loc[m, "cl_id"].iloc[0]
        old_rel = df.loc[m, "relation"].iloc[0]
        df.loc[m, "cl_id"] = new_cl
        df.loc[m, "cl_label"] = lab(new_cl)
        df.loc[m, "obo_name"] = lab(new_cl)
        df.loc[m, "relation"] = new_rel
        df.loc[m, "match_type"] = "manual_definition"
        df.loc[m, "note"] = note
        df.loc[m, "curator"] = CURATOR
        df.loc[m, "date"] = DATE
        change_rows.append(("azimuth_pbmcref", "l2", label, old_cl, new_cl, f"{old_rel}->{new_rel}", note))
    df.to_csv(MAP / "azimuth_pbmc_L2_to_cl_v2.csv", index=False)
    return len(AZ_TARGET_OVERRIDES)

def build_celltypist_v2(change_rows):
    df = pd.read_csv(MAP / "celltypist_to_cl.csv")
    n = 0
    for label, (new_cl, new_rel, note) in CT_TARGET_OVERRIDES.items():
        m = df.original_label == label
        assert m.sum() >= 1, f"celltypist label missing: {label}"
        for idx in df[m].index:
            old_cl = df.loc[idx, "cl_id"]
            old_rel = df.loc[idx, "relation"]
            df.loc[idx, "cl_id"] = new_cl
            df.loc[idx, "cl_label"] = lab(new_cl)
            df.loc[idx, "obo_name"] = lab(new_cl)
            df.loc[idx, "relation"] = new_rel
            df.loc[idx, "match_type"] = "manual_definition"
            df.loc[idx, "note"] = note
            df.loc[idx, "curator"] = CURATOR
            df.loc[idx, "date"] = DATE
            if label in CT_ALTERNATES:
                df.loc[idx, "note"] = note + f" | alternates={CT_ALTERNATES[label]}"
            change_rows.append(("celltypist_immune", df.loc[idx, "level"], label, old_cl, new_cl, f"{old_rel}->{new_rel}", note))
            n += 1
    # ensure alternate column exists for audit
    if "alternate_cl_ids" not in df.columns:
        df["alternate_cl_ids"] = ""
    for label, alt in CT_ALTERNATES.items():
        df.loc[df.original_label == label, "alternate_cl_ids"] = alt
    df.to_csv(MAP / "celltypist_to_cl_v2.csv", index=False)
    return n

def build_panhuman_overrides(change_rows):
    v1 = pd.read_csv(MAP / "panhuman_cl_crosswalk_v1.csv")
    rows = []
    for label, new_cl, new_rel, note in PANHUMAN_OVERRIDES:
        m = v1[v1.Annotation_Label == label]
        assert len(m) == 1, f"panhuman label missing/ambiguous: {label}"
        old_cl = m.CL_ID.iloc[0]
        rows.append({
            "method": "panhuman_azimuth", "level": "fine",
            "original_label": label, "old_cl_id": old_cl, "new_cl_id": new_cl,
            "new_cl_label": lab(new_cl), "relation": new_rel,
            "match_type": "manual_definition", "evidence": note,
            "review_status": "approved", "confidence": "high",
            "curator": CURATOR, "date": DATE,
        })
        change_rows.append(("panhuman_azimuth", "fine", label, old_cl, new_cl, new_rel, note))
    out = pd.DataFrame(rows)
    out.to_csv(MAP / "panhuman_cl_overrides_v2.csv", index=False)
    return len(out)

def build_scimilarity_v2(change_rows):
    df = pd.read_csv(MAP / "scsimilarity_clname_to_clid.csv")
    # validate only; preserve mappings, add standard columns
    df["method"] = "scimilarity_native"
    df["level"] = "native"
    df["review_status"] = "approved"
    df.to_csv(MAP / "scsimilarity_clname_to_clid_v2.csv", index=False)
    return len(df)

def build_gt_audit_v2(change_rows):
    df = pd.read_csv(MAP / "gt_cl_audit.csv")
    alias = "mucosal-associated invariant T cell"
    if alias not in set(df.original_label):
        df = pd.concat([df, pd.DataFrame([{
            "method": "ground_truth", "original_label": alias,
            "cl_id": "CL:0000940", "cl_label": "mucosal-associated invariant T cell",
            "relation": "exact", "match_type": "exact_label",
            "tableS5_cytopus": "MAIT", "status": "keep",
            "note": "v2: alias of mucosal invariant T cell; rescues valid MAIT GT cells",
        }])], ignore_index=True)
        change_rows.append(("ground_truth", "-", alias, "", "CL:0000940", "new-row", "MAIT alias rescue"))
    df.to_csv(MAP / "gt_cl_audit_v2.csv", index=False)
    return 1

def main():
    global LABELS
    LABELS = cl_labels()
    change_rows = []
    n_az = build_azimuth_v2(change_rows)
    n_ct = build_celltypist_v2(change_rows)
    n_pa = build_panhuman_overrides(change_rows)
    n_sc = build_scimilarity_v2(change_rows)
    n_gt = build_gt_audit_v2(change_rows)
    log = pd.DataFrame(change_rows, columns=["method", "level", "label", "old_cl", "new_cl", "relation_change", "note"])
    log.to_csv(MAP / "mapping_change_log_v2.tsv", sep="\t", index=False)
    print(f"azimuth edits={n_az} celltypist edits={n_ct} panhuman overrides={n_pa} scimilarity rows={n_sc} gt fix={n_gt}")
    print(f"wrote v2 mappings + {MAP/'mapping_change_log_v2.tsv'}")

if __name__ == "__main__":
    main()
