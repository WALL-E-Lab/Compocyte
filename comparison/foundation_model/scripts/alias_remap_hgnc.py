#!/usr/bin/env python3
"""Step 1: Build unambiguous HGNC alias-remap layer for the 4 SOTA panels.

Reads the HGNC complete set and produces:
  mappings/alias_remap_hgnc_v1.tsv  — old_symbol -> current_symbol (unambiguous only)

Only prev_symbol and alias_symbol entries that resolve to exactly ONE current
HGNC symbol are included. Ambiguous entries (many-to-many) are rejected.
"""
from __future__ import annotations
import sys
from pathlib import Path
from collections import defaultdict
import pandas as pd
import numpy as np
import pickle

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
MAP = BENCH / "mappings"
OUT = BENCH / "results_qc_fix"
HGNC_FILE = Path("/tmp/opencode/hgnc_complete_set.txt")
DATE = "2026-12-09"

def parts(x) -> list[str]:
    return [v.strip() for v in str(x).split("|") if v.strip()]

def load_panels():
    """Load the 4 model feature panels."""
    pan = (BENCH / ".venv_scfm/lib/python3.12/site-packages/panhumanpy/_tools/v1"
           / "inference_feature_panel/inference_feature_panel.txt").read_text().splitlines()
    with open(BENCH / "models/celltypist/Immune_All_Low.pkl", "rb") as f:
        ct = list(map(str, pickle.load(f)["Model"].features))
    sc = (BENCH / "models/scimilarity/model_v1.1/gene_order.tsv").read_text().splitlines()
    az_ref = Path("/tmp/opencode/pbmcref_reference_genes.txt")
    az = az_ref.read_text().splitlines() if az_ref.exists() else []
    return {"panhuman": pan, "celltypist": ct, "scimilarity": sc, "azimuth": az}

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not HGNC_FILE.exists():
        print(f"ERROR: HGNC file missing at {HGNC_FILE}", file=sys.stderr)
        return 1
    h = pd.read_csv(HGNC_FILE, sep="\t", dtype=str).fillna("")

    # Build reverse maps: old/prev/alias -> set of current symbols
    prev_to = defaultdict(set)
    alias_to = defaultdict(set)
    current = set(h["symbol"])
    locus = dict(zip(h["symbol"], h["locus_type"]))

    for _, r in h.iterrows():
        sym = r["symbol"]
        for x in parts(r["prev_symbol"]):
            prev_to[x].add(sym)
        for x in parts(r["alias_symbol"]):
            alias_to[x].add(sym)

    panels = load_panels()
    rows = []
    stats = {"total_aliases": 0, "ambiguous_rejected": 0, "applied": 0}

    for method, genes in panels.items():
        for g in sorted(set(genes)):
            # Skip if already a current symbol
            if g in current:
                continue
            targets = set()
            evidence = ""
            if g in prev_to and len(prev_to[g]) == 1:
                targets = prev_to[g]
                evidence = "prev_symbol"
            elif g in alias_to and len(alias_to[g]) == 1:
                targets = alias_to[g]
                evidence = "alias_symbol"
            elif g in prev_to or g in alias_to:
                # ambiguous: multiple targets or mixed
                all_targets = prev_to.get(g, set()) | alias_to.get(g, set())
                if len(all_targets) > 1:
                    stats["ambiguous_rejected"] += 1
                    continue
                if len(all_targets) == 1:
                    targets = all_targets
                    evidence = "prev+alias"
                else:
                    continue
            if not targets or len(targets) != 1:
                continue
            target = next(iter(targets))
            stats["total_aliases"] += 1
            stats["applied"] += 1
            rows.append({
                "method": method,
                "old_symbol": g,
                "new_symbol": target,
                "evidence": evidence,
                "hgnc_locus_type": locus.get(target, ""),
                "curator": "qc-fix-v1",
                "date": DATE,
            })

    df = pd.DataFrame(rows)
    df.to_csv(MAP / "alias_remap_hgnc_v1.tsv", sep="\t", index=False)
    df.to_csv(OUT / "alias_remap_hgnc_v1.tsv", sep="\t", index=False)
    print(f"Alias-remap rows: {len(df)} (ambiguous rejected: {stats['ambiguous_rejected']})")
    print(f"By method: {df.method.value_counts().to_dict()}")
    print(f"Wrote {MAP / 'alias_remap_hgnc_v1.tsv'}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
