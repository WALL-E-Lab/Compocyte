# Implementation plan: out-of-box pretrained-model benchmarking on the 17 external PBMC datasets

**Status:** Plan v1 (2026-11-25) — execution copy; companion rationale in `zero_shot_celltype_classification_plan.md` and `celltype_mapping_plan.md`.
**Decision (collaborator meeting):** no explicit reference building. Benchmark only **out-of-box** models — those that label cells with no user-supplied reference. Rationale for methods text: reference construction is a separate, confounding step; the question of interest is performance of easy-to-use pretrained models.
**Benchmark set (4 methods):** SCimilarity (native/bundled), Azimuth Pan-human, Azimuth PBMC (`pbmcref`), CellTypist Immune (`Immune_All_High`). scGPT / UCE / scVI-hub are **out of scope** for execution (embedding-only; annotation requires a reference by construction).

---

## 1. Metric contract (binding for all methods × all datasets)

Store **both** families for every method × dataset pair (two independent experiments):

**Flat (non-hierarchical), at CL-ID level** — `sklearn.metrics`: `accuracy_score`, `f1_score(average='macro')`, `f1_score(average='micro')`, full `classification_report` (per-class F1/support), confusion matrix on CL IDs.

**Hierarchical, on the CL DAG** — `Hierarchical_Metric` from the Compocyte codebase (`src/Compocyte/core/tools.py`, `class Hierarchical_Metric`, ≈ lines 272–375; methods `hP()`, `hR()`, `hF(beta)`, `macro_hF(beta)`, `list_micro_metrics(beta)`; the "line 1219 and follows" GitHub reference is this same class in the upstream repo layout):
- Per dataset × method: `hF(1)`, `macro_hF(1)`, `hR()`, `hP()`, plus `accuracy = mean(true == pred)`.
- Implementation note: the class assumes a tree (`nx.shortest_path` from root for the augmented ancestor set). CL is a DAG, but `shortest_path` + ancestor-set intersection still works; the existing over-specialization guard in `calculate_intersects` (caps prediction depth at truth depth on full overlap) is kept as-is. Pin `cl.owl` (CL release 2026-11-13, OLS 2026-11-17) and build the DAG with `networkx`. Root for reporting: hematopoietic subtree; keep full-CL computation for audit.
- Statistics: per-dataset points + mean ± 95% CI; Wilcoxon signed-rank per metric for each method vs best rival (same as Compocyte Fig. 4e notebook cells 24–28). Use each method's predefined analysis set: the existing 14 for Azimuth/CellTypist, and the fair-11 unseen 10x set for SCimilarity; apply matching subsets when making final comparative figures.

**Output contract:** `results/metrics_per_dataset.tsv` (one row per method×dataset×metric-family), `results/metrics_aggregate.tsv`, per-dataset confusion matrices, Fig.-4e-style box/swarm plots (hF1/hR/hP + accuracy/macro-F1 panels), and a predictions table per method×dataset (`predictions/<method>/<dataset>.parquet`: barcode, raw_pred, cl_id, confidence, qc flags).

---

## 2. Test data (frozen)

The 17 `PBMC_extended` datasets from Compocyte Table S2 (6.89 M cells total; IDs/DOIs in `zero_shot_celltype_classification_plan.md` §2). Ground truth = CELLxGENE `cell_type_ontology_term_id` (CL IDs), audited in `mappings/gt_cl_audit.csv` (91 keep / 8 drop / 6 ery_pl). **Primary: drop + ery_pl excluded** (matches Fig. 4e); sensitivity: ery_pl included. Preprocessing is per-method official protocol (§3); store raw + processed copies side by side.

---

## 3. Per-method run protocol (out-of-box only, no custom reference)

### 3.1 SCimilarity v1.1 — native bundled training index (fair-11 primary)
1. Checkpoint: Zenodo 10685499 `model_v1.1.tar.gz` (30.3 GB); API `scimilarity==0.4.1`. Zenodo marks the checkpoint for API 0.2.0, so a small official-path compatibility check is required before full execution. Native annotation uses the bundled **~7.9 M-cell training index** (`annotation/labelled_kNN.bin`), **not** the separate 23.4 M-cell `cellsearch/` atlas. The 11.2 GB blood shard is not required.
2. Preprocessing follows the official annotation/training tutorials on every 10,000-cell block: raw UMI counts (`raw.X` when present, otherwise integer `X`) → HGNC symbols → official `consolidate_duplicate_symbols` → official `align_dataset` → official `lognorm_counts` (tp10k + log1p). Do not apply `feature_is_filtered`, HVG selection, batch correction, or model fine-tuning. Rodriguez is RNA-only.
3. Inference uses the official calls: encoder `get_embeddings` with default `buffer_size=10000`, then `CellAnnotation.get_predictions_knn(..., k=50, ef=100, weighting=True)`. GPU is only the supported encoder device; chunked execution is gated against the monolithic official path by `validate_scimilarity_protocol.py`.
4. **Primary = official tutorial unconstrained 203-label weighted annotation**, not the paper's historical 81-term safelist. The supplementary 81-term list has only 74 exact matches in this v1.1 vocabulary, so it cannot be applied verbatim. `native_immune` is an explicitly custom sensitivity arm, not an official default.
5. Prediction→CL: frozen `mappings/scsimilarity_clname_to_clid.csv` (203 rows; `native cell`, `animal cell` → unmapped and counted). QC: `min_dist > 0.05` = low-confidence, reported not filtered. The paper's separate score<33 outlier rule (approximately distance>1/33) is stored as `outlier_score_lt_33`, also not used for primary filtering.
6. **Fair-11 primary datasets:** Lee, Li, Heimlich, Rodriguez_Ubreva, Rabadam, Binvignat, Ivanova, van_der_Wijst, Ahern, Kock, Yazar (`data/test11_datasets.csv`). Stephenson and Perez are explicitly marked `train` in Supplementary Table 1 and are excluded from the unseen primary benchmark. Wilk is a separate Seq-Well cross-platform arm. van_der_Wijst is marked `test` and is retained. Previous Azimuth/CellTypist runs on 14 datasets remain untouched; exclusions are applied only during final comparative aggregation/figures.
7. Outputs add full-CL hierarchical metrics and QC audits because unconstrained predictions can be non-hematopoietic. The legacy hematopoietic-root metrics are preserved for comparison; they are not silently substituted for the full-CL audit.

### 3.2 Azimuth Pan-human — native classifier
1. `pip install panhumanpy==1.0.0`; `AzimuthNN(adata, feature_names_col="feature_name")`, model `v1` (weights auto-cache, Zenodo 20401417); CPU-capable, `eval_batch_size=8192`.
2. Prediction→CL: built-in versioned crosswalk via `map_to_cell_ontology("azimuth_fine", include_cl_id=True)` + same for `azimuth_broad`; frozen copy `mappings/panhuman_cl_crosswalk_v1.csv`. Primary = **fine→CL**; sensitivity = broad→CL. `Unassigned` → QC-drop (counted per dataset); `unmapped` → counted, audited for immune gaps.
3. Preprocessing: package-internal normalization check; pass through `feature_name` symbols.

### 3.3 Azimuth PBMC (`pbmcref`) — classic reference-mapping baseline
1. Same route as the Compocyte paper (`benchmarks/R_based_methods/run_azimuth.R`): Seurat `RunAzimuth(reference="pbmcref")`, take `predicted.celltype.l2`.
2. Prediction→CL: **new table required** — derive L2→CL from the existing `azymuth_labels_to_unified_1.1_for_1.3.xlsx` OBO column (58 rows), re-pointed from Cytopus to CL IDs and re-verified against pinned CL release (OLS exact/synonym check, same SOP as `celltype_mapping_plan.md` §4). Unmapped L2 → counted.
3. Purpose: apples-to-apples with Compocyte Fig. 4e (same reference, same L2 granularity), isolating what Pan-human gains over classic Azimuth.

### 3.4 CellTypist Immune — regression baseline (amended 2026-12-01; status: executed)
1. **Model naming verified against the live pinned pkls (v2, 2022-07-16):** CellTypist's naming is inverted relative to intuition — `Immune_All_Low.pkl` = low-hierarchy = **HIGH resolution (98 types; "the 100 CellTypist labels" of Table S5, primary per the paper's comparison)**; `Immune_All_High.pkl` = high-hierarchy = **LOW resolution (32 types; sensitivity, mirrors the Pan-human fine/broad split)**. Both are run per dataset: `celltypist.annotate(query, majority_voting=True, min_prop=0)` (majority vote = paper's setting; per-cell pre-vote label recorded for audit); the expensive over-clustering (PCA/kNN/Leiden) is computed **once per dataset and shared** between the two models. GPU mode (ct-gpu env, rapids-singlecell) accelerates the over-clustering; the LR scoring is the shipped sklearn model on CPU (out-of-box — never re-trained).
2. Preprocessing: raw-counts slice (`raw.X` restricted to the kept gene set) → `normalize_total` (tp10k) + `log1p`, `var_names` = HGNC symbols — per the paper's script / CellTypist's query contract.
3. Prediction→CL: `mappings/celltypist_to_cl.csv` (**built 2026-12-01**, 132 rows; live pkl vocabulary gated at 100% coverage, Table S5 `Celltypist_to_Cytopus` as curation aid, resolved against pinned CL 2026-11-13; schema identical to the Azimuth-L2 crosswalk; `Heterogeneous` → `unassigned` policy row). Scripts: `build_celltypist_crosswalk.py`, `run_celltypist_immune.py`, `run_celltypist_immune_fair14.sh`.
4. Collaborator-confirmed: Immune-All is the only CellTypist model in scope (no pan-human equivalent exists).

---

## 4. SCimilarity overlap audit (mandatory, interpretation-gating)

Native `CellAnnotation` uses the ~7.9 M-cell **training** index. The 412-study/23.4 M-cell atlas belongs to `CellQuery`; atlas membership is therefore audited separately and is not automatically native-annotation leakage.

**Exact supplementary-table findings (`PMC11864978`, MOESM3 sheet "a. Train and test studies"):**
- Yoshida, Tabula Sapiens, Domínguez Conde, **Stephenson, and Perez → train**.
- **van_der_Wijst → test** (full identifier `7d7cabfd-1d1f-40af-96b7-26a0825a306d`), retained as held-out.
- Wilk → absent from that table but Seq-Well, so cross-platform sensitivity only.

**Implementation (`scripts/overlap_audit_scimilarity.py`):**
1. Download MOESM3 and the small `tissue_atlas_datasets.xlsx` inventory.
2. Match normalized DOI and full CELLxGENE/collection identifiers only; no unsafe short-name/fuzzy matches.
3. Write `results/overlap_matrix_17xN.tsv` with independent `annotation_status`, `cellsearch_atlas_status`, `assay_scope`, and `benchmark_role` columns, plus `overlap_primary_unseen10x.txt` (exactly the fair-11).
4. Report the strict unseen 10x primary result, Wilk separately as cross-platform, and Stephenson/Perez only as training-overlap audits. Earlier model-specific results on all 14 are retained unchanged and subset only at final figure/aggregate time.

---

## 5. Execution order, outputs, layout

**M1** Download 17 h5ads + GT audit (reuse `gt_cl_audit.csv`; verify CL IDs current). **M2** Checkpoints + `PROVENANCE.yml` (scimilarity tarball, panhumanpy 1.0.0 + weights hash, CellTypist pkl version, Seurat+Azimuth versions). **M3** New crosswalks: `azimuth_pbmc_L2_to_cl.csv`, `celltypist_to_cl.csv` (OLS + review; 100%-coverage gate before scoring). **M4** Out-of-box predictions (existing three methods on their completed 14; SCimilarity only on the fair-11 via `run_scimilarity_fair11.sh`). **M5** Overlap audit (§4; runs parallel to M4 but gates interpretation). **M6** Metrics (flat + hierarchical, §1) + figures + methods paragraph. **M7** Report with mapping-audit + overlap appendices.

```
comparison/foundation_model/
├── predictions/{scimilarity_native,panhuman_azimuth,azimuth_pbmcref,celltypist_immune}/<dataset>[_{low,high}].parquet
├── mappings/{existing 8 files + azimuth_pbmc_L2_to_cl.csv + celltypist_to_cl.csv}
├── results/{metrics_per_dataset.tsv, metrics_aggregate.tsv, overlap_matrix_17xN.tsv, figs/}
└── scripts/{run_<method>.py, overlap_audit_scimilarity.py, evaluate_flat_and_hierarchical.py}
```

**Methods-text disclaimer (collaborator-approved framing):** "Reference construction is a separate modeling step that confounds embedding quality with curation; we benchmarked only models offering out-of-box labeling (SCimilarity bundled reference; Azimuth Pan-human/PBMC shipped references; CellTypist Immune-All). SCimilarity's bundled reference may contain test studies (see overlap audit); stratified results are reported."

## 6. Risks

| Risk | Mitigation |
|---|---|
| SCimilarity RAM/kNN crashes (64 GB+) | Official Docker image; shard per-dataset; hnswlib/numpy pins |
| New crosswalk gaps (CellTypist/Azimuth-L2 labels with no clean CL term) | OLS + expert review; `relation=narrow/broad` + note; 100%-coverage gate; unmapped counted |
| CL DAG vs tree-assuming `Hierarchical_Metric` | `shortest_path` works on DAG; validate on synthetic parent/child/cousin triples before M6 |
| Gene-ID mismatches | `feature_name` symbols everywhere; ≥95% var-overlap check per dataset |
| Non-10x subsets (SCimilarity 10x-only) | assay audit; drop + document incompatible subsets |

---

## 7. Executed Cytopus-v2 view (2026-12-10)

The four primary arms were additionally rescored in the native Compocyte/Cytopus tree using only saved predictions. This run incorporates the CL-v2 semantic corrections and uses the unfiltered QC-fixed CellTypist parquets for Rabadam and Binvignat; it performs no model inference. The three Table S5 mapping directions are kept separate, SCimilarity/Pan-human use an ontology-guarded CL→Cytopus resolver, and prediction-side `Remove` filtering is forbidden.

See [`cytopus_mapping_v2.md`](./cytopus_mapping_v2.md) for the mapping contract, conflict audit, output inventory, and reproduction command: `bash scripts/run_cytopus_v2_benchmark.sh`. Results are versioned separately under `results_cytopus_v2/` and do not overwrite the CL-space result generations.
