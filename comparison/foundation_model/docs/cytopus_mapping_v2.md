# Four-method Cytopus-v2 mapping and no-re-inference benchmark

**Status:** executed 2026-12-10  
**Mapping version:** `cytopus-v2-cl-v2-qc-fix`  
**Scope:** Pan-human Azimuth fine, Azimuth PBMC L2, CellTypist Immune low, and native SCimilarity on the fair-11 datasets.

## 1. Scientific basis

The implementation follows the mapping directions described by the papers and their supplements, rather than treating cell-type strings as interchangeable:

- **Compocyte/Suco/Cytopus 2:** Beltz et al., *Hierarchical classification of immune cell transcriptomes at population-scale*, DOI `10.64898/2026.05.30.728980`; Paperclip `bio_42381a727236`. The Methods state that external author annotations and the native CellTypist/Azimuth outputs were mapped to the unified ontology before hierarchical scoring. Table S5 is the frozen source used here.
- **Original Cytopus:** Kunes et al., *Supervised discovery of interpretable gene programs from single-cell data*, DOI `10.1038/s41587-023-01940-3`; Paperclip `PMC10958532`. Cytopus represents cell types as a NetworkX hierarchy and attaches marker-defined identities/processes to its nodes.
- **SCimilarity:** Heimberg et al., *A cell atlas foundation model for scalable search of similar human cells*, DOI `10.1038/s41586-024-08411-y`; Paperclip `PMC11864978`. Native annotation emits CL names, so saved labels can be mapped without rerunning the encoder or kNN classifier.
- **Original Compocyte benchmark implementation:** `WALL-E-Lab/Compocyte_reproducibility/benchmarks/260506_pretrained_figures/260506_figures.ipynb`. It maps native labels to Cytopus, removes GT `Remove` and ERY/PL cells, and evaluates with `Hierarchical_Metric(..., root_node="Blood")`.

The local Cytopus tree is `comparison/data/suco_pbmc/hierarchy.pkl`: **86 nodes, 85 edges, one rooted tree at `Blood`**. Cytopus state suffixes such as `_proliferating` are preserved where the native label supports them.

## 2. Why `cl_cytopus_bridge.csv` cannot be used as one join

The frozen bridge has 263 rows and was verified row-for-row against `sources/compocyte_biorxiv_v2_suppl_media-7.csv`:

| Section | Rows | Purpose |
|---|---:|---|
| `PBMC_extended_to_Cytopus` | 105 | Ground-truth author-label harmonization; 104 populated CL IDs plus `unknown` |
| `Celltypist_to_Cytopus` | 100 | Native CellTypist mapping; CL columns are blank in the source |
| `Azimuth_to_Cytopus` | 58 | Native Azimuth mapping; 48 unique labels and 10 consistent duplicates |

The sections are **different functions**, not a universal CL crosswalk. Joining all rows on `cl_id` would also collapse 159 blank IDs. Important granularity/policy conflicts include:

- `CL:0002399`: GT `cDC`; native Azimuth/CellTypist `cDC2`.
- `CL:0000049`: GT `Blood`; CellTypist CMP `MCP`.
- `CL:0000786`: GT/CellTypist `PB`; the older native Azimuth Plasma row `plasma-blast`.
- `CL:0000623`: generic `NK`; older Azimuth `CD56dim-NK`.
- `CL:0001044`: `CD4-T`, `CD4-TEM`, and an erroneous native helper-PD1+ `CD8-T` row.
- Macrophage/mast/endothelial/epithelial/fibroblast terms: GT `Remove` versus native prediction targets.

All 17 CL-level conflicts exposed after joining the reviewed CL-v2 tables are recorded in `mappings/cl_cytopus_bridge_conflicts_v2.tsv`. The original bridge is left unchanged.

## 3. Mapping architecture

```text
Azimuth PBMC / CellTypist native label
    → published native Table S5 target
    → explicit CL-v2/biological corrections
    → Cytopus

SCimilarity / Pan-human native label
    → reviewed CL-v2 ID
    → curated CL override OR exact PBMC CL anchor OR guarded CL is_a ancestor
    → Cytopus

true_cl_id
    → published PBMC_extended_to_Cytopus direction only
    → Cytopus ground truth
```

### 3.1 Native Azimuth and CellTypist

Published native targets are retained in `paper_cytopus`; the final decision and reason are stored separately. Corrections are limited and auditable:

- Azimuth `NK` and `NK_1`–`NK_4` → generic `NK`, following CL v2 rather than over-specifying CD56dim.
- Azimuth `Plasma` → `PB`; `Plasmablast` remains `plasma-blast` because mature plasma cells and plasmablasts are not interchangeable.
- CellTypist naive/TCM unions → their `CD4-T`/`CD8-T` common parents, matching CL-v2 union handling.
- CellTypist `Tem/Effector helper T cells PD1+` → `CD4-T`, correcting the Table S5 helper/CD8 typo.
- Native `Blood` targets are domain-checked. Endothelial, epithelial, fibroblast, and mast predictions retain the published root score but are marked `out_of_domain`; HSPC/progenitor targets remain biologically mapped.

### 3.2 Robust SCimilarity and Pan-human CL routing

`CytopusResolver` uses no fuzzy string matching:

1. Reject blank, unknown, absent, or obsolete CL IDs.
2. Apply reviewed CL-ID overrides for explicit Cytopus identities/states and Table S5 conflicts.
3. Use exact `PBMC_extended_to_Cytopus` CL anchors where appropriate.
4. Check the hematopoietic domain before ancestor propagation. Exact broad Table S5 progenitor/stem mappings are handled before this generic domain gate.
5. Otherwise use only the nearest mapped CL `is_a` ancestors. Comparable Cytopus candidates retain the most specific target; incompatible branches use their deepest common ancestor.
6. Keep a valid out-of-domain prediction at `Blood` with `mapping_status=out_of_domain`, rather than dropping it or claiming biological equivalence.

Reviewed cases include:

- GZMK/memory/effector CD8 terms → `CD8-T`.
- Erythroid progenitor/erythroblast → `ERY`, not `Blood`.
- Naive/memory regulatory T cells → `Treg`, not generic naive/memory T nodes.
- Human plasmacytoid DC → `p-DC`; Langerhans → broad `DC`.
- CD1c+ DC → `cDC2`; CD14+CD16+ monocyte → `i-mono`.
- Cycling NK → `NK_proliferating`; mixed cycling T/NK → `TNK_proliferating`.
- Pan-human `CD16 monocyte` → `nc-mono` despite the under-specific shipped generic-monocyte CL target.
- Pan-human `CD8aa+ T cell` → `CD8-T`.
- Macrophage predictions → broad `M`; GT `Remove` is never reused as a prediction filter.
- `native cell` and `animal cell` remain explicitly unmapped.

### 3.3 Ground truth and evaluation policy

- GT always follows the published PBMC author-label direction, including its coarser granularity.
- Table S5 `Remove` and ERY/PL cells are excluded from the primary analysis.
- The CL-v2 MAIT alias rescue (`CL:0000940`) is retained.
- Prediction-side `Remove` is **never** an exclusion rule; that would inflate performance by deleting mistakes.
- Out-of-domain→`Blood` is a scoring fallback, not a biological assertion. It is reported per dataset and can coincidentally match broad GT progenitor terms, so coverage must be interpreted with the scores.
- SCimilarity low-confidence flags remain reported, not filtered.
- CellTypist Rabadam and Binvignat use the already-generated unfiltered QC-fix parquets. No new QC inference is run.

The same CL ID can therefore intentionally remain coarse in GT but specific in a prediction (for example, GT `cDC` versus predicted `cDC2`). This preserves the published annotation granularity rather than inventing finer GT labels.

## 4. Generated mappings

Under `comparison/foundation_model/mappings/`:

| Artifact | Contents |
|---|---|
| `azimuth_pbmc_to_cytopus_v2.csv` | 49 rows: 48 mapped plus `Unknown` |
| `celltypist_to_cytopus_v2.csv` | 99 rows: mapped, out-of-domain, and `Heterogeneous` statuses |
| `panhuman_to_cytopus_v2.csv` | 446 shipped labels plus `Unassigned` and `False` QC sentinels |
| `scimilarity_to_cytopus_v2.csv` | Complete 203-label SCimilarity vocabulary |
| `cl_to_cytopus_prediction_v2.csv` | Method-agnostic CL-routed map for the union of SCimilarity/Pan-human valid CL IDs |
| `ground_truth_cl_to_cytopus_v2.csv` | 106 GT terms/aliases, including MAIT rescue |
| `cytopus_pbmc_hierarchy_v2.csv` | Frozen 85 parent→child edges |
| `cl_cytopus_bridge_conflicts_v2.tsv` | 17 cross-section CL conflicts |
| `cytopus_mapping_summary_v2.tsv` | Mapping status/source counts |
| `cytopus_mapping_provenance_v2.json` | Source hashes, graph counts, Paperclip IDs, and vocabulary counts |

Each method table records the native label, CL-v2 target, final Cytopus target, status, relation, source, supporting CL ancestor, ontology distance, published native target, GT target, and mapping version.

## 5. Results and figures

`results_cytopus_v2/` contains:

- `metrics_per_dataset.tsv`: 44 rows = 4 methods × 11 datasets.
- `metrics_aggregate.tsv`: means and bootstrap 95% CIs over fair-11 datasets.
- `wilcoxon_vs_best.tsv`: paired dataset-level tests.
- `mapping_coverage_per_dataset.tsv` and `mapping_coverage_summary.tsv`.
- `prediction_label_usage.tsv`: cell-weighted native-label mapping/evaluation audit.
- `per_class_metrics/` and `confusion/`: 44 tables each.
- `run_summary.json`: no-inference/QC/policy manifest.
- `figs/fig01_flat_accuracy.{pdf,_300dpi.png}`.
- `figs/fig02_hierarchical_hF1_hP_hR.{pdf,_300dpi.png}`.
- `figs/fig03_cytopus_mapping_coverage.{pdf,_300dpi.png}`.

### Final fair-11 means

| Method | Flat accuracy | Flat macro-F1 | hF1 | hP | hR |
|---|---:|---:|---:|---:|---:|
| Pan-human Azimuth | 0.513129 | 0.191749 | 0.933357 | 0.941970 | 0.925849 |
| Azimuth PBMC | 0.513812 | 0.234593 | 0.927655 | 0.929672 | 0.925807 |
| CellTypist Immune | 0.454088 | 0.221048 | 0.935331 | 0.954598 | 0.917513 |
| SCimilarity | 0.456582 | 0.171328 | 0.930407 | 0.953031 | 0.910599 |

Azimuth PBMC has the highest nominal flat accuracy, but the Pan-human comparison is essentially tied (paired Wilcoxon `p=0.9658`). CellTypist has the highest nominal hF1; its hF1 differences from the other methods are not significant. CellTypist hP exceeds Azimuth PBMC (`p=0.00293`), and Azimuth PBMC flat macro-F1 exceeds SCimilarity (`p=0.00977`); all other best-method comparisons in `wilcoxon_vs_best.tsv` have `p>0.05`.

All methods have post-QC mapping coverage 1.0. Of 4,405,287 GT-eligible cells per method, evaluated counts are 4,405,287 (Azimuth and CellTypist), 4,185,157 (Pan-human; 220,130 model-QC exclusions), and 4,400,760 (SCimilarity; 4,527 model-QC exclusions). Evaluated out-of-domain→Blood counts are 0, 5, 24, and 183, respectively.

The hierarchical implementation counts cached label pairs and is algebraically identical to Compocyte's tree `Hierarchical_Metric`, including its over-specialization guard. Its `macro_hF1` output intentionally preserves the pinned upstream behavior, which equals global hF1 rather than a genuine per-class macro average.

## 6. Reproduce without re-inference

```bash
cd comparison/foundation_model
bash scripts/run_cytopus_v2_benchmark.sh
```

The wrapper performs only mapping construction, saved-prediction rescoring, and plotting. Do **not** substitute `run_qc_fix_pipeline.sh` or `run_scimilarity_fair11.sh`; those contain inference steps.

Run validation from the repository root:

```bash
comparison/foundation_model/.venv_scfm/bin/python -m pytest -q \
  tests/test_cytopus_mapping.py tests/test_scimilarity_pipeline.py
```

The tests verify source fidelity, vocabulary coverage, semantic edge cases, out-of-domain handling, native corrections, tree structure, and numerical equality with Compocyte's hierarchical metric.
