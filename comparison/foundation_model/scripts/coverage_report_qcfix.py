#!/usr/bin/env python3
"""Step 2: Post-alias coverage re-report for the 4 SOTA panels × 11 datasets.

Reads the HGNC alias map (step 1), applies it to each dataset's feature
universe, and reports exact + alias-corrected coverage per method.
Writes: results_qc_fix/coverage_report_qcfix.tsv
"""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import anndata as ad
import pickle

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
MAP = BENCH / "mappings"
OUT = BENCH / "results_qc_fix"
DATE = "2026-12-09"
FAIR = ["Lee", "Li", "Heimlich", "Rodriguez_Ubreva", "Rabadam",
        "Binvignat", "Ivanova", "van_der_Wijst", "Ahern", "Kock", "Yazar"]

def load_panels():
    pan = (BENCH / ".venv_scfm/lib/python3.12/site-packages/panhumanpy/_tools/v1"
           / "inference_feature_panel/inference_feature_panel.txt").read_text().splitlines()
    with open(BENCH / "models/celltypist/Immune_All_Low.pkl", "rb") as f:
        ct = list(map(str, pickle.load(f)["Model"].features))
    sc = (BENCH / "models/scimilarity/model_v1.1/gene_order.tsv").read_text().splitlines()
    az = Path("/tmp/opencode/pbmcref_reference_genes.txt").read_text().splitlines()
    return {"panhuman": set(pan), "celltypist": set(ct),
            "scimilarity": set(sc), "azimuth": set(az)}

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    alias_df = pd.read_csv(MAP / "alias_remap_hgnc_v1.tsv", sep="\t")
    # Build: old -> new (global, method-agnostic)
    alias_map = dict(zip(alias_df.old_symbol, alias_df.new_symbol))
    panels = load_panels()
    # Expanded panel: model genes + their alias targets
    expanded = {}
    for m, genes in panels.items():
        exp = set(genes)
        for g in genes:
            if g in alias_map:
                exp.add(alias_map[g])
        expanded[m] = exp

    rows = []
    for ds in FAIR:
        a = ad.read_h5ad(BENCH / "data/test17" / f"{ds}.h5ad", backed="r")
        try:
            v = a.var.copy()
            rv = a.raw.var.copy() if a.raw is not None else v.copy()
            def syms(var):
                return set(var["feature_name"].astype(str) if "feature_name" in var
                          else var.index.astype(str))
            pan_s = syms(v)        # Pan-human uses adata.var only
            raw_s = syms(rv)       # others use raw.var
            # CellTypist/Azimuth use filtered raw + dedup-first
            filt_s = raw_s
            if "feature_is_filtered" in v.columns:
                filt = v["feature_is_filtered"]
                filt = filt.astype(str).str.lower().isin(["true", "1", "t"]) if filt.dtype == object else filt.astype(bool)
                keep_ids = set(v.index[~np.asarray(filt)])
                mask = pd.Index(rv.index.astype(str)).isin(keep_ids)
                filt_s = set(pd.Index(
                    (rv["feature_name"].astype(str) if "feature_name" in rv else rv.index.astype(str))
                )[mask])
            actual = {"panhuman": pan_s, "azimuth": filt_s,
                      "celltypist": filt_s, "scimilarity": raw_s}
            for m, panel in panels.items():
                act = actual[m]
                exact_present = len(panel & act)
                # Alias-corrected: check if any alias target is in the actual universe
                alias_present = sum(1 for g in panel if g in act or alias_map.get(g, g) in act)
                rows.append({
                    "dataset": ds, "method": m,
                    "panel_size": len(panel),
                    "exact_present": exact_present,
                    "exact_pct": 100 * exact_present / len(panel),
                    "alias_corrected_present": alias_present,
                    "alias_corrected_pct": 100 * alias_present / len(panel),
                    "gain_from_alias": alias_present - exact_present,
                })
        finally:
            a.file.close()
        print(f"finished {ds}", flush=True)

    R = pd.DataFrame(rows)
    R.to_csv(OUT / "coverage_report_qcfix.tsv", sep="\t", index=False)
    print(f"\nWrote {OUT / 'coverage_report_qcfix.tsv'}")
    print("\n=== EXACT vs ALIAS-CORRECTED COVERAGE (%) ===")
    for m in ["panhuman", "azimuth", "celltypist", "scimilarity"]:
        z = R[R.method == m].set_index("dataset").loc[FAIR]
        print(f"\n{m}:")
        print(z[["exact_pct", "alias_corrected_pct", "gain_from_alias"]].round(2).to_string())
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
