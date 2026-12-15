#!/usr/bin/env python3
"""Step 4: Rescore all methods with v2 mappings + unfiltered CellTypist predictions.

Combines:
  - Original saved predictions (Pan-human, Azimuth, SCimilarity, CellTypist)
  - Unfiltered CellTypist predictions for Rabadam + Binvignat (step 3)

Outputs flat_accuracy + hF1/hP/hR only (no per-class, no confusion, no extras).
Writes: results_qc_fix/metrics_per_dataset_qcfix.tsv
"""
from __future__ import annotations
import sys
import time
from pathlib import Path
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
sys.path.insert(0, str(HERE))
import evaluate_flat_and_hierarchical as ev  # noqa: E402

MAP = BENCH / "mappings"
PRED = BENCH / "predictions"
PRED_QC = BENCH / "predictions_qc_fix" / "celltypist_immune"
OUT = BENCH / "results_qc_fix"
MODELS = BENCH / "models"
MAIT_CL = "CL:0000940"

FAIR = ["Lee", "Li", "Heimlich", "Rodriguez_Ubreva", "Rabadam",
        "Binvignat", "Ivanova", "van_der_Wijst", "Ahern", "Kock", "Yazar"]

# (method, level, raw_label_col, pred_dir)
ARMS = [
    ("panhuman_azimuth", "fine", "azimuth_label", PRED / "panhuman_azimuth"),
    ("azimuth_pbmcref", "l2", "azimuth_label", PRED / "azimuth_pbmcref"),
    ("celltypist_immune", "low", "celltypist_label", PRED / "celltypist_immune"),
    ("scimilarity_native", "native", "scimilarity_label", PRED / "scimilarity_native"),
]

def clean(s: pd.Series) -> pd.Series:
    return s.astype(object).where(s.notna(), "").astype(str)

def load_v2_maps():
    """Load v2 crosswalks for all 4 methods."""
    az = pd.read_csv(MAP / "azimuth_pbmc_L2_to_cl_v2.csv")
    ct = pd.read_csv(MAP / "celltypist_to_cl_v2.csv")
    ct = ct[ct.level == "low"]
    sc = pd.read_csv(MAP / "scsimilarity_clname_to_clid_v2.csv")
    pa_v1 = pd.read_csv(MAP / "panhuman_cl_crosswalk_v1.csv")
    pa_ov = pd.read_csv(MAP / "panhuman_cl_overrides_v2.csv")
    pa_map = dict(zip(pa_v1.Annotation_Label, pa_v1.CL_ID))
    for _, r in pa_ov.iterrows():
        pa_map[str(r.original_label)] = str(r.new_cl_id)
    return {
        "panhuman_azimuth": pa_map,
        "azimuth_pbmcref": dict(zip(az.original_label.astype(str), az.cl_id.astype(str))),
        "celltypist_immune": dict(zip(ct.original_label.astype(str), ct.cl_id.astype(str))),
        "scimilarity_native": dict(zip(sc.original_label.astype(str), sc.cl_id.astype(str))),
    }

def score_one(method, level, rawcol, pred_dir, maps, cl_graph, ds, source_tag="primary"):
    """Score one dataset from saved predictions (or unfiltered QC predictions)."""
    # Try QC-fix predictions first for CellTypist unfiltered
    if "qcfix" in source_tag:
        src = PRED_QC / f"{ds}_low_qcfix.parquet"
        if not src.exists():
            src = PRED_QC / f"{ds}_low_qcfix.tsv.gz"
    else:
        src = pred_dir / f"{ds}_{level}.parquet"
        if not src.exists():
            src = pred_dir / f"{ds}_{level}.tsv.gz"
    if not src.exists():
        return None

    t0 = time.perf_counter()
    f = pd.read_parquet(src) if src.suffix == ".parquet" else pd.read_csv(src, sep="\t")

    native = clean(f[rawcol])
    vmap = maps[method]
    new_pred = clean(native.map(lambda x: vmap.get(str(x), "")))

    orig_qc = clean(f["qc_flag"])
    new_qc = pd.Series(np.where(new_pred == "", "unmapped", "ok"), index=f.index)
    mask_keep_orig = orig_qc == "ok"
    new_qc = pd.Series(np.where(mask_keep_orig, new_qc, orig_qc), index=f.index)

    true_id = clean(f["true_cl_id"])
    gt = clean(f["gt_status"])
    keep = (gt == "keep") | ((gt == "unknown") & (true_id == MAIT_CL))
    evmask = (keep & (new_qc == "ok")).to_numpy()
    n_eval = int(evmask.sum())

    base = {
        "method": method, "dataset": ds, "level": level,
        "subset": source_tag, "n_total": int(len(f)),
        "n_dropped_gt": int((~keep).sum()),
        "n_evaluated": n_eval,
    }
    if n_eval == 0:
        base.update({"flat_accuracy": np.nan, "hF1": np.nan,
                     "hP": np.nan, "hR": np.nan})
        return base

    yt = true_id.to_numpy()[evmask]
    yp = new_pred.to_numpy()[evmask]
    flat_acc = float(np.mean(yt == yp))
    hier = ev.compute_hierarchical_metrics(yt, yp, cl_graph, root=ev.CL_ROOT_HEMATOPOIETIC)
    base.update({
        "flat_accuracy": flat_acc,
        "hF1": hier["hF1"], "hP": hier["hP"], "hR": hier["hR"],
    })
    return base

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    maps = load_v2_maps()
    cl_graph, _ = ev.load_cl_graph(MODELS, root=ev.CL_ROOT_HEMATOPOIETIC,
                                   restrict_to_root_subtree=True)

    rows = []
    for method, level, rawcol, pred_dir in ARMS:
        for ds in FAIR:
            # For CellTypist on Rabadam/Binvignat: also add the unfiltered arm
            if method == "celltypist_immune" and ds in ("Rabadam", "Binvignat"):
                qcfix = score_one(method, level, rawcol, pred_dir, maps,
                                  cl_graph, ds, source_tag="primary_qcfix_unfiltered")
                if qcfix:
                    rows.append(qcfix)
                    print(f"[{method}/{level}/{ds}-qcfix] acc={qcfix['flat_accuracy']:.4f} hF1={qcfix['hF1']:.4f}", flush=True)
            # Always include the primary (original predictions) arm
            primary = score_one(method, level, rawcol, pred_dir, maps,
                                cl_graph, ds, source_tag="primary")
            if primary:
                rows.append(primary)
                print(f"[{method}/{level}/{ds}] acc={primary['flat_accuracy']:.4f} hF1={primary['hF1']:.4f}", flush=True)

    df = pd.DataFrame(rows)
    # Sort: primary first, then qcfix
    df["_sort"] = (df["subset"] != "primary").astype(int)
    df = df.sort_values(["method", "dataset", "_sort"]).drop(columns=["_sort"])
    df.to_csv(OUT / "metrics_per_dataset_qcfix.tsv", sep="\t", index=False)
    print(f"\nWrote {OUT / 'metrics_per_dataset_qcfix.tsv'} ({len(df)} rows)")

    # Summary: fair-11 means for primary + qcfix arms
    print("\n=== FAIR-11 SUMMARY (primary arm) ===")
    prim = df[(df.subset == "primary") & df.dataset.isin(FAIR)]
    for method, level, _, _ in ARMS:
        z = prim[(prim.method == method) & (prim.level == level)]
        if len(z) > 0:
            print(f"{method}: flat_acc={z.flat_accuracy.mean():.4f} "
                  f"hF1={z.hF1.mean():.4f} hP={z.hP.mean():.4f} hR={z.hR.mean():.4f}")

    # QC-fix comparison for Rabadam + Binvignat
    qcf = df[df.subset.str.contains("qcfix")]
    if len(qcf) > 0:
        print("\n=== QC-FIX UNFILTERED ARM (CellTypist) ===")
        print(qcf[["dataset", "flat_accuracy", "hF1", "hP", "hR", "n_evaluated"]].round(4).to_string(index=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
