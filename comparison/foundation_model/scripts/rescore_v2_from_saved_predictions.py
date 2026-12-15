#!/usr/bin/env python3
"""Rescore saved predictions with mapping v2 (no model re-inference).

Reads native labels from predictions/*/*.parquet, applies v2 crosswalks,
recomputes GT keep-mask with gt_audit_v2 (incl. MAIT rescue), and writes
fresh metrics to results_updated_mapping_v2/.

Covers primary subset for the 4 plotted arms:
  panhuman_azimuth/fine, azimuth_pbmcref/l2, celltypist_immune/low,
  scimilarity_native/native
Fair-11 + full-14 both scored; figs use fair-11 primary.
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
OUT = BENCH / "results_updated_mapping_v2"
MODELS = BENCH / "models"

ARMS = [
    ("panhuman_azimuth", "fine", "azimuth_label"),
    ("azimuth_pbmcref", "l2", "azimuth_label"),
    ("celltypist_immune", "low", "celltypist_label"),
    ("scimilarity_native", "native", "scimilarity_label"),
]
MAIT_CL = "CL:0000940"

def load_v2_maps():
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

def clean(s: pd.Series) -> pd.Series:
    return s.astype(object).where(s.notna(), "").astype(str)

def rescore_one(method, level, rawcol, maps, cl_graph, datasets):
    vmap = maps[method]
    rows = []
    for ds in datasets:
        src = PRED / method / f"{ds}_{level}.parquet"
        if not src.exists():
            print(f"SKIP missing {src}")
            continue
        t0 = time.perf_counter()
        f = pd.read_parquet(src)
        native = clean(f[rawcol])
        # new prediction: direct lookup; missing/empty -> unmapped
        new_pred = native.map(lambda x: vmap.get(str(x), ""))
        new_pred = clean(new_pred)
        # preserve original non-ok QC (unassigned/inconsistent) as excluded
        orig_qc = clean(f["qc_flag"])
        new_qc = pd.Series(np.where(new_pred == "", "unmapped", "ok"), index=f.index)
        # anything originally unassigned/inconsistent stays non-ok
        mask_keep_orig = orig_qc == "ok"
        new_qc = pd.Series(np.where(mask_keep_orig, new_qc, orig_qc), index=f.index)
        true_id = clean(f["true_cl_id"])
        gt = clean(f["gt_status"])
        # MAIT rescue: valid MAIT CL but gt unknown -> keep
        keep = (gt == "keep") | ((gt == "unknown") & (true_id == MAIT_CL))
        n_dropped = int((~keep).sum())
        evmask = (keep & (new_qc == "ok")).to_numpy()
        n_eval = int(evmask.sum())
        n_unmapped = int(((keep) & (new_qc == "unmapped")).sum())
        n_unassigned = int((new_qc == "unassigned").sum())
        n_inconsistent = int((new_qc == "inconsistent").sum())
        base = {
            "method": method, "dataset": ds, "level": level, "subset": "primary",
            "min_confidence": float("nan"), "n_total": int(len(f)),
            "n_dropped_gt": n_dropped, "n_unassigned": n_unassigned,
            "n_inconsistent": n_inconsistent, "n_unmapped": n_unmapped,
            "n_lowconf_dropped": 0, "n_evaluated": n_eval,
        }
        if n_eval == 0:
            base.update({"flat_accuracy": np.nan, "flat_macro_f1": np.nan,
                         "flat_micro_f1": np.nan, "hF1": np.nan, "macro_hF1": np.nan,
                         "hR": np.nan, "hP": np.nan, "hierarchical_accuracy": np.nan,
                         "cl_root": ev.CL_ROOT_HEMATOPOIETIC, "device": "rescore-v2",
                         "runtime_s": round(time.perf_counter() - t0, 2)})
        else:
            yt = true_id.to_numpy()[evmask]
            yp = new_pred.to_numpy()[evmask]
            labels = sorted(np.unique(np.concatenate([yt, yp])))
            flat = ev.compute_flat_metrics(yt, yp, labels=labels)
            hier = ev.compute_hierarchical_metrics(yt, yp, cl_graph, root=ev.CL_ROOT_HEMATOPOIETIC)
            base.update({
                "flat_accuracy": flat["accuracy"], "flat_macro_f1": flat["macro_f1"],
                "flat_micro_f1": flat["micro_f1"], "hF1": hier["hF1"],
                "macro_hF1": hier["macro_hF1"], "hR": hier["hR"], "hP": hier["hP"],
                "hierarchical_accuracy": hier["accuracy"],
                "cl_root": ev.CL_ROOT_HEMATOPOIETIC, "device": "rescore-v2",
                "runtime_s": round(time.perf_counter() - t0, 2),
            })
        rows.append(base)
        print(f"[{method}/{level}] {ds}: eval={n_eval} acc={base.get('flat_accuracy', float('nan')):.4f} hF1={base.get('hF1', float('nan')):.4f}", flush=True)
    return rows

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figs").mkdir(parents=True, exist_ok=True)
    maps = load_v2_maps()
    cl_graph, _ = ev.load_cl_graph(MODELS, root=ev.CL_ROOT_HEMATOPOIETIC,
                                   restrict_to_root_subtree=True)
    # datasets = union present across arms
    # datasets = union of saved prediction files for these levels
    ds_set = set()
    for method, level, _ in ARMS:
        for p in (PRED / method).glob(f"*_{level}.parquet"):
            ds_set.add(p.name[: -len(f"_{level}.parquet")])
    datasets = sorted(ds_set)
    print("datasets:", datasets)
    all_rows = []
    for method, level, rawcol in ARMS:
        all_rows.extend(rescore_one(method, level, rawcol, maps, cl_graph, datasets))
    df = pd.DataFrame(all_rows)
    # keep canonical column order where possible
    df.to_csv(OUT / "metrics_per_dataset.tsv", sep="\t", index=False)
    # aggregates per method/level/primary
    agg_parts = []
    for method, level, _ in ARMS:
        try:
            agg_parts.append(ev.compute_aggregate_metrics(OUT / "metrics_per_dataset.tsv", method, level, subset="primary"))
        except Exception as e:
            print(f"aggregate skip {method}/{level}: {e}")
    if agg_parts:
        pd.concat(agg_parts, ignore_index=True).to_csv(OUT / "metrics_aggregate.tsv", sep="\t", index=False)
    print(f"wrote {OUT/'metrics_per_dataset.tsv'} + {OUT/'metrics_aggregate.tsv'}")

if __name__ == "__main__":
    main()
