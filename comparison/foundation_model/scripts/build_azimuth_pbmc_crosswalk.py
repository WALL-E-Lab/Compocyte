#!/usr/bin/env python3
"""Build the frozen Azimuth PBMC (pbmcref) L2-label -> CL-ID crosswalk.

Implements ``docs/pretrained_outofbox_benchmark_implementation.md`` §3.3.2
(M3 artifact ``mappings/azimuth_pbmc_L2_to_cl.csv``):

* Source of semantics: the Compocyte paper's own curation
  ``azymuth_labels_to_unified_1.1_for_1.3.xlsx`` (58 rows; frozen copy in
  ``mappings/sources/``). Its "OBO Ontology ID" column carries CL *term
  names*; per the plan we re-point those to CL *IDs* against the pinned
  CL release (exact label -> exact synonym check, SOP in
  ``celltype_mapping_plan.md`` §4) using the local ``models/cl.obo``.
* Coverage gate (mapping-plan §4.4): with ``--check-labels`` (TSV with
  columns ``level,label`` dumped from the installed pbmcref reference via
  ``run_azimuth_pbmcref.R --dump-reference-labels``), every L2 label the
  reference can emit must have a crosswalk row. Exits non-zero on gaps.
* ``Unknown`` (pbmcref QC label) gets an explicit policy row
  (``relation=drop``); the scoring driver treats it as ``unassigned``.

Usage
-----
    python build_azimuth_pbmc_crosswalk.py \
        --check-labels /tmp/pbmcref_reference_labels.tsv

    # rebuild only:
    python build_azimuth_pbmc_crosswalk.py --skip-check
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent

DEFAULT_XLSX = BENCH / "mappings" / "sources" / "azymuth_labels_to_unified_1.1_for_1.3.xlsx"
DEFAULT_OBO = BENCH / "models" / "cl.obo"
DEFAULT_OUT = BENCH / "mappings" / "azimuth_pbmc_L2_to_cl.csv"

METHOD = "azimuth_pbmcref"
CURATOR = "compocyte-xlsx-recuration+agent"
DATE = "2026-11-29"

# pbmcref emits "Unknown" for cells it cannot place; it is a QC label, not a
# cell type. Explicit policy row so the coverage gate passes without a CL ID.
POLICY_ROWS = [
    {
        "original_label": "Unknown",
        "expanded_label": "Unknown (pbmcref QC label)",
        "obo_name": "",
        "cl_id": "",
        "cl_label": "",
        "relation": "drop",
        "match_type": "policy",
        "note": "pbmcref QC label; scored as qc_flag=unassigned (counted, dropped)",
    },
]

# Semantic relation of each Azimuth label to the CL term chosen by the paper's
# curators (mapping-plan §4.3 vocabulary: exact | broad | narrow | drop).
# "broad"  = CL target is an ancestor / coarser than the method label.
# "narrow" = CL target is a descendant / finer than the method label.
# Everything not listed is an exact-equivalent curation by the paper authors.
RELATION_OVERRIDES: Dict[str, Tuple[str, str]] = {
    "B intermediate": ("broad", "intermediate B mapped to ancestor 'mature B cell' (curator choice)"),
    "CD4 TCM": ("broad", "central-memory CD4 T mapped to ancestor 'CD4+ ab memory T cell' (curator choice)"),
    "CD4 TEM": ("broad", "effector-memory CD4 T mapped to ancestor 'effector CD4+ ab T cell' (curator choice)"),
    "CD4 Proliferating": ("broad", "proliferating CD4 T mapped to ancestor 'activated CD4+ ab T cell' (curator choice)"),
    "CD8 Proliferating": ("broad", "proliferating CD8 T mapped to ancestor 'activated CD8+ ab T cell' (curator choice)"),
    "CD8 TCM": ("broad", "central-memory CD8 T mapped to ancestor 'CD8+ ab memory T cell' (curator choice)"),
    "CD8 TEM": ("broad", "effector-memory CD8 T mapped to ancestor 'effector CD8+ ab T cell' (curator choice)"),
    "CD8 TEM_4": ("broad", "effector-memory CD8 T mapped to ancestor 'effector CD8+ ab T cell' (curator choice)"),
    "CD8 TEM_5": ("broad", "effector-memory CD8 T mapped to ancestor 'effector CD8+ ab T cell' (curator choice)"),
    "CD8 TEM_6": ("broad", "effector-memory CD8 T mapped to ancestor 'effector CD8+ ab T cell' (curator choice)"),
    "NK": ("narrow", "bulk NK mapped to dominant blood subtype 'CD16+ CD56-dim NK, human' (curator choice)"),
    "NK_1": ("narrow", "pbmcref-v2 NK subcluster mapped to 'CD16+ CD56-dim NK, human' (curator choice)"),
    "NK_2": ("narrow", "pbmcref-v2 NK subcluster mapped to 'CD16+ CD56-dim NK, human' (curator choice)"),
    "NK_3": ("narrow", "pbmcref-v2 NK subcluster mapped to 'CD16+ CD56-dim NK, human' (curator choice)"),
    "NK_4": ("narrow", "pbmcref-v2 NK subcluster mapped to 'CD16+ CD56-dim NK, human' (curator choice)"),
    "NK Proliferating": ("broad", "proliferating NK mapped to ancestor 'natural killer cell' (curator choice)"),
    "ASDC": ("broad", "AXL+ DC mapped to ancestor 'dendritic cell' (curator choice)"),
    "Treg Memory": ("broad", "memory Treg mapped to ancestor 'regulatory T cell' (curator choice)"),
    "Treg Naive": ("broad", "naive Treg mapped to ancestor 'regulatory T cell' (curator choice)"),
    "dnT": ("narrow", "curator picked 'CD4- CD8- ab intraepithelial T cell'; non-epithelial alternative CL:0000809 flagged for review"),
    "dnT_1": ("narrow", "curator picked 'CD4- CD8- ab intraepithelial T cell'; non-epithelial alternative CL:0000809 flagged for review"),
    "dnT_2": ("narrow", "curator picked 'CD4- CD8- ab intraepithelial T cell'; non-epithelial alternative CL:0000809 flagged for review"),
}


# ---------------------------------------------------------------------------
# CL OBO parsing (names + synonyms against the pinned release)
# ---------------------------------------------------------------------------
def parse_obo_names(path: Path) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str]]:
    """Parse cl.obo into id->name, lowercase-name->id, lowercase-synonym->id.

    Obsolete terms are skipped. On collisions the first (lowest) CL ID wins
    for determinism; collisions are printed for audit.
    """
    id_to_name: Dict[str, str] = {}
    name_to_id: Dict[str, str] = {}
    syn_to_id: Dict[str, str] = {}

    cur_id: Optional[str] = None
    cur_name: Optional[str] = None
    obsolete = False
    synonyms: List[str] = []
    in_term = False

    def flush() -> None:
        if cur_id is None or obsolete or not cur_id.startswith("CL:"):
            return
        id_to_name[cur_id] = cur_name or cur_id
        key = (cur_name or cur_id).strip().lower()
        if key in name_to_id and name_to_id[key] != cur_id:
            print(f"  [warn] duplicate CL name {cur_name!r}: {name_to_id[key]} vs {cur_id}")
        else:
            name_to_id[key] = cur_id
        for s in synonyms:
            skey = s.strip().lower()
            if skey in name_to_id:
                continue  # a real name always beats a synonym
            if skey in syn_to_id and syn_to_id[skey] != cur_id:
                continue  # first wins; deterministic
            syn_to_id[skey] = cur_id

    with open(path) as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if line == "[Term]":
                flush()
                cur_id, cur_name, obsolete, synonyms, in_term = None, None, False, [], True
            elif line == "":
                if in_term:
                    flush()
                in_term = False
            elif in_term:
                if line.startswith("id: "):
                    cur_id = line[4:].strip()
                elif line.startswith("name: "):
                    cur_name = line[6:].strip()
                elif line.startswith("synonym: "):
                    # synonym: "xyz" EXACT|RELATED|... [xref]
                    part = line[9:].strip()
                    if part.startswith('"'):
                        end = part.find('"', 1)
                        if end > 0:
                            synonyms.append(part[1:end])
                elif line.strip() == "is_obsolete: true":
                    obsolete = True
    if in_term:
        flush()
    return id_to_name, name_to_id, syn_to_id


def resolve_cl(
    obo_name: str,
    name_to_id: Dict[str, str],
    syn_to_id: Dict[str, str],
    id_to_name: Dict[str, str],
) -> Tuple[Optional[str], Optional[str], str]:
    """Resolve a CL term *name* to (cl_id, canonical_label, match_type)."""
    key = obo_name.strip().lower()
    if not key:
        return None, None, "missing"
    if key in name_to_id:
        cid = name_to_id[key]
        return cid, id_to_name.get(cid, obo_name), "exact_label"
    if key in syn_to_id:
        cid = syn_to_id[key]
        return cid, id_to_name.get(cid, obo_name), "exact_synonym"
    return None, None, "unresolved"


# ---------------------------------------------------------------------------
# Crosswalk construction
# ---------------------------------------------------------------------------
def build_crosswalk(xlsx_path: Path, obo_path: Path) -> pd.DataFrame:
    src = pd.read_excel(xlsx_path)
    required = {"Label", "Expanded Label", "OBO Ontology ID"}
    missing = required - set(src.columns)
    if missing:
        raise ValueError(f"{xlsx_path} missing columns: {missing}")

    id_to_name, name_to_id, syn_to_id = parse_obo_names(obo_path)
    print(f"CL OBO {obo_path.name}: {len(id_to_name)} non-obsolete CL terms")

    rows: List[Dict] = []
    seen: Dict[str, str] = {}
    n_dup_consistent = 0
    for _, r in src.iterrows():
        label = str(r["Label"]).strip()
        obo = str(r["OBO Ontology ID"]).strip()
        cl_id, cl_label, match_type = resolve_cl(obo, name_to_id, syn_to_id, id_to_name)
        if label in seen:
            if seen[label] == (cl_id or ""):
                n_dup_consistent += 1
                continue  # duplicate row with identical target -> dedupe
            print(f"  [warn] duplicate label {label!r} with different CL target; first wins")
            continue
        seen[label] = cl_id or ""
        relation, note = RELATION_OVERRIDES.get(label, ("exact", ""))
        rows.append(
            {
                "original_label": label,
                "expanded_label": str(r["Expanded Label"]).strip(),
                "obo_name": obo,
                "cl_id": cl_id or "",
                "cl_label": cl_label or "",
                "relation": relation,
                "match_type": match_type,
                "note": note,
            }
        )

    for pr in POLICY_ROWS:
        if pr["original_label"] not in seen:
            rows.append(dict(pr))

    df = pd.DataFrame(rows)
    df.insert(0, "method", METHOD)
    df.insert(1, "level", "l2")
    df["curator"] = CURATOR
    df["date"] = DATE
    df = df[
        [
            "method", "level", "original_label", "expanded_label", "obo_name",
            "cl_id", "cl_label", "relation", "match_type", "note", "curator", "date",
        ]
    ].sort_values("original_label").reset_index(drop=True)

    print(f"source rows: {len(src)} (deduped consistent duplicates: {n_dup_consistent})")
    unresolved = df[(df["cl_id"] == "") & (df["relation"] != "drop")]
    if len(unresolved):
        print("[FAIL] unresolved OBO names (must resolve against pinned CL):")
        print(unresolved[["original_label", "obo_name", "match_type"]].to_string(index=False))
        sys.exit(1)
    print(f"resolved: {len(df[df['cl_id'] != ''])} labels -> CL IDs; "
          f"match types: {df['match_type'].value_counts().to_dict()}")
    return df


# ---------------------------------------------------------------------------
# Coverage gate against the actual pbmcref reference vocabulary
# ---------------------------------------------------------------------------
def check_coverage(df: pd.DataFrame, labels_tsv: Path) -> None:
    ref = pd.read_csv(labels_tsv, sep="\t")
    if not {"level", "label"} <= set(ref.columns):
        raise ValueError(f"{labels_tsv} must have columns level,label")
    have = set(df["original_label"])
    ok = True
    for lvl in sorted(ref["level"].unique()):
        labels = sorted(ref.loc[ref["level"] == lvl, "label"].unique())
        if lvl != "celltype.l2":
            print(f"[info] reference level {lvl}: {len(labels)} labels (not crosswalked; L2 is the scoring level per plan §3.3)")
            continue
        gaps = [x for x in labels if x not in have]
        print(f"[gate] reference {lvl}: {len(labels)} labels, {len(labels) - len(gaps)} covered")
        if gaps:
            ok = False
            print(f"[FAIL] reference labels missing from crosswalk: {gaps}")
    if not ok:
        sys.exit(1)
    print("[OK] 100% coverage gate passed for celltype.l2")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-xlsx", type=Path, default=DEFAULT_XLSX)
    ap.add_argument("--cl-obo", type=Path, default=DEFAULT_OBO)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument(
        "--check-labels", type=Path, default=None,
        help="TSV (level,label) dumped from the installed pbmcref reference; "
             "enforces the 100%-coverage gate.",
    )
    ap.add_argument("--skip-check", action="store_true", help="Build without coverage gate.")
    args = ap.parse_args(argv)

    if not args.source_xlsx.exists():
        print(f"[FAIL] source xlsx missing: {args.source_xlsx}", file=sys.stderr)
        return 2
    df = build_crosswalk(args.source_xlsx, args.cl_obo)
    if args.check_labels is not None and args.check_labels.exists():
        check_coverage(df, args.check_labels)
    elif not args.skip_check:
        print("[warn] no --check-labels file; coverage gate skipped "
              "(run run_azimuth_pbmcref.R --dump-reference-labels and re-run)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(df)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
