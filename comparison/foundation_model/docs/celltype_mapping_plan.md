# Cell-type label mapping to the Cell Ontology (CL): why it decides fairness, and the per-method plan

**Project:** Compocyte-walle-lab / `comparison/foundation_model`
**Status:** Plan v1 (2026-11-18)
**Companion document:** [`zero_shot_celltype_classification_plan.md`](./zero_shot_celltype_classification_plan.md)  
**Executed Cytopus workflow (2026-12-10):** [`cytopus_mapping_v2.md`](./cytopus_mapping_v2.md)
**Evaluation ontology decision:** all ground-truth and predicted labels are harmonized to the **Cell Ontology (CL)** ([obofoundry.org/ontology/cl](https://obofoundry.org/ontology/cl.html)); CL IDs are the join key across methods; the CL `is_a` graph powers hierarchical metrics; a bridge to the Compocyte/Cytopus ontology is kept for Fig.-4e-comparable views.

---

## 1. Why mapping is the fairness-critical step (brief)

1. **No two methods speak the same label language.** In our benchmark the five foundation models emit labels from five different vocabularies: CL-name kNN votes (SCimilarity), free-text reference/corpus names transferred in embedding space (scGPT, UCE, scVI-hub), and a proprietary 381-type DISCO-adapted hierarchy (Pan-human Azimuth). Ground truth (CELLxGENE author labels) is a sixth vocabulary — CL terms, but at author-chosen granularity. Without a common target ontology, "accuracy" compares strings, not biology.
2. **Label fragmentation is a published, quantified problem.** The Pan-human Azimuth preprint (bioRxiv 2026.07.16.738997; verified full-text via Paperclip `bio_806c9ee36d45`) shows author labels for one biological state fragment across studies (e.g., five different CELLxGENE names harmonized to a single "Goblet cell"), and explicitly criticizes foundation-model annotations (scGPT, SCimilarity) as "neither internally consistent nor aligned" — it even documents SCimilarity over-transferring cardiac-muscle labels onto lung epithelium. Mapping (and reference safelisting) is the remedy.
3. **Granularity asymmetry biases every metric directionally.** A coarse vocabulary (e.g., "T cell") can never be *hierarchically precise*-wrong but is always *recall*-poor; a fine vocabulary is the opposite. We saw this inside the Compocyte paper itself: in Fig. 4e, CellTypist's hierarchical **precision** is significantly *higher* than Compocyte's while Compocyte wins hF1/hR — coarse/flat label sets buy precision by never committing to leaves. SCimilarity's own training had to exclude ancestor–descendant CL pairs from triplets for exactly this ambiguity. Only an ontology-aware mapping + hierarchical metrics make mixed-granularity methods comparable.
4. **Dropping is a mapping decision, too.** Non-immune, malignant, and `unknown` labels must be removed *identically for all methods* (the Compocyte paper's Table S5 encodes this as `Remove`); erythrocyte/platelet inclusion is a stated policy choice. Inconsistent drop rules silently reweight per-method scores.
5. **Reproducibility.** Ontologies, crosswalks and model label sets all version. Every mapping artifact must be pinned (CL release, crosswalk file version, model version) or results cannot be re-derived.

**Rule of thumb:** mapping burden is a function of *(method label source) vs (evaluation ontology)* — not of method family. Embedding models that transfer from a CL-labeled reference need **no** bespoke crosswalk; native classifiers with proprietary typologies need **one curated/versioned crosswalk each**; ground truth needs **one audit**, shared by everyone.

---

## 2. Mapping architecture

```
                 CELLxGENE author labels (CL names + CL IDs)      [ground truth]
                            │  audit only (§3.1)
                            ▼
   predictions ──per-method route (§3)──►  CL IDs  ──► flat + hierarchical (CL DAG) metrics
                            │
                            └──optional bridge──► Cytopus (Compocyte Table S5 inverse) ──► Fig.4e-comparable metrics
```

Three mapping sites:

| Site | What | Who needs it | Artifact |
|---|---|---|---|
| GT harmonization | author CL labels → validated CL IDs (+ drop policy) | all methods | `mappings/gt_cl_audit.csv` |
| Prediction harmonization | method vocabulary → CL IDs | per method (§3) | one crosswalk per distinct vocabulary |
| Comparability bridge | CL ↔ Cytopus | optional Fig.-4e view + Compocyte control | `mappings/cl_cytopus_bridge.csv` (from Compocyte Table S5) |

---

## 3. Per-method mapping plan

### 3.1 Ground truth (all 17 datasets) — audit, not curation
* CELLxGENE h5ads ship `cell_type` (CL label) **and** `cell_type_ontology_term_id` (CL ID) ⇒ GT→CL is native.
* Audit steps: (i) every term resolves to a **current, non-obsolete** CL ID in the pinned CL release (OLS4 API); (ii) cross-check the 105 distinct author labels against Compocyte Table S5 `PBMC_extended_to_Cytopus` (bioRxiv supplementary `media-7.csv`; local copy `/tmp/opencode/compocyte_suppl/unzipped/media-7.csv`) — that table is effectively a CL-name→Cytopus crosswalk and a second opinion on semantics; (iii) policy: labels mapping to `Remove` in Table S5 (malignant cell, unknown, endothelial/epithelial/fibroblast, macrophage/mast cell in the PBMC context) → drop cells; ERY/PL → primary excluded, sensitivity included.
* Output: `mappings/gt_cl_audit.csv` (`dataset, author_label, cl_id, cl_label, status[keep|drop|ery_pl], tableS5_cytopus, note`).

### 3.2 scGPT (Mode A: kNN from common CL reference)
* Predictions inherit the reference vocabulary = **CL IDs** ⇒ **no crosswalk needed**.
* Contingency: if any scGPT-native label head/token vocabulary is ever used (not planned), a census-vocabulary→CL crosswalk must be curated first (out of scope; document as forbidden route).

### 3.3 UCE (Mode A: kNN/centroid from common CL reference)
* Same as scGPT: predictions = CL IDs ⇒ **no crosswalk**.
* Contingency (deprioritized): UCE's IMA centroid route uses >1,000 free-text author names ⇒ would require curating `mappings/uce_ima_to_cl.csv`; rejected as primary because IMA names are unharmonized and IMA likely contains test datasets.

### 3.4 SCimilarity
* Native reference classes (`ca.classes`) are **CL term names** (verified from the official annotation tutorial: e.g. "CD14-positive monocyte", "CD16-positive, CD56-dim natural killer cell, human", "naive thymus-derived CD4-positive, alpha-beta T cell") ⇒ mapping = deterministic **CL-name → CL-ID resolution**.
* Build `mappings/scsimilarity_clname_to_clid.csv` automatically from the pinned CL release (exact label match, then exact synonym, then manual review of leftovers); validate 100% coverage of `ca.classes` used (full reference or safelist).
* If the safelist mode is used, the safelist itself is a CL-name subset ⇒ same table applies.

### 3.5 Pan-human Azimuth — use the shipped, versioned crosswalk
* Native output: `azimuth_broad / azimuth_medium / azimuth_fine` over the DISCO-adapted 8-level typology (381 fine types); preprint states a **systematic one-to-one mapping from every tree node/leaf to CL** was built within HuBMAP.
* panhumanpy ships this crosswalk, versioned with the model: `AzimuthNN.map_to_cell_ontology(src_col, include_cl_id=True)` (or CLI `-mcl azimuth_broad azimuth_fine -clid`) adds `{col}_CL` and `{col}_CL_ID`; unmapped → `'unmapped'` + one warning listing offending labels. Provenance: Aleix Puig-Barbe, doi [10.48539/HBM727.TLKL.237](https://doi.org/10.48539/HBM727.TLKL.237).
* Plan: (i) run mapping on both `azimuth_fine` (primary) and `azimuth_broad` (sensitivity); (ii) **freeze a local copy** of the crosswalk extracted from the installed package into `mappings/panhuman_cl_crosswalk_v1.csv` (so scoring never depends on package state); (iii) audit: fraction `unmapped` on PBMC predictions, and immune-subset coverage (fine-level immune types are where gaps would hurt); (iv) treat `Unassigned` (QC label) as drop, reported per dataset.

### 3.6 scVI-hub census SCVI
* Reference labels = census `cell_type_ontology_term_id` = **CL IDs, native** ⇒ **no crosswalk** (same GT-style audit applies to the reference vocabulary: obsolete/`unknown` IDs excluded from reference).

### 3.7 Compocyte control (optional) — bridge, not re-map
* Compocyte predicts Cytopus labels natively. Score it in Cytopus space and bridge **GT CL → Cytopus** using Compocyte Table S5 forward direction (105 CL names → Cytopus); the inverse (Cytopus→CL) is set-valued (many CL names collapse to one Cytopus node) and is used only for the optional CL-space view, with many-to-one conflicts resolved to the Cytopus node's designated representative or to its CL ancestor — document per row.

---

## 4. Crosswalk construction SOP (for any vocabulary that needs curation)

1. **Enumerate** observed labels (run predictions once on a 100 k-cell pilot per dataset; union across datasets).
2. **Auto-resolve** to CL: OLS4/EBI API exact label → exact synonym → fuzzy (Levenshtein/embedding) candidate list; record match type.
3. **Expert review** of non-exact matches using marker biology (Cytopus marker tables: Compocyte Table S1/S11; azymuth xlsx marker column as precedent); assign relation type: `exact` | `broad` (target = CL ancestor) | `narrow` (target = CL descendant, flagged) | `drop` (non-immune/malignant/unknown) | `split` (one label → context-dependent; avoid by mapping to common ancestor).
4. **Consistency checks** (gate before scoring): 100% of observed labels have a row (else explicit `drop/unmapped` policy row); every CL target exists & non-obsolete in pinned release; no label mapped both to a node and its descendant across rows (SCimilarity ancestor–descendant ambiguity rule); inter-curator agreement on a 10% sample.
5. **Version & freeze**: CSV + `PROVENANCE.yml` (CL release, curator, date, model version); scoring scripts read only frozen files.

Crosswalk schema: `method, original_label, cl_id, cl_label, relation, match_type, note, curator, date`.

---

## 5. Artifact inventory (`comparison/foundation_model/mappings/`)

| File | Content | Status |
|---|---|---|
| `gt_cl_audit.csv` | 17-dataset author labels → CL IDs + drop policy + Table S5 cross-ref | to build (M1) |
| `reference_cl_vocabulary.csv` | CL terms present in common reference (+ per-term cell caps) | to build (M3) |
| `scsimilarity_clname_to_clid.csv` | SCimilarity `ca.classes` CL names → CL IDs | auto + review (M3) |
| `panhuman_cl_crosswalk_v1.csv` | frozen copy of panhumanpy built-in crosswalk (broad+fine → CL label/ID) | extract from package (M5) |
| `cl_cytopus_bridge.csv` | CL name ↔ Cytopus (Compocyte Table S5, both directions, conflict flags) | from Table S5 (M3) |
| `uce_ima_to_cl.csv` | IMA free-text names → CL | only if IMA route activated |
| `PROVENANCE.yml` | CL release pin, census version, crosswalk versions, model versions | living |

Existing public sources to reuse (verified during inspection): Compocyte **Table S5** (bioRxiv v2 supplementary `media-7.csv`: `PBMC_extended_to_Cytopus` 105 rows, `Celltypist_to_Cytopus` 100, `Azimuth_to_Cytopus` 58) and the GitHub mirrors `WALL-E-Lab/Compocyte_reproducibility/benchmarks/260506_pretrained_figures/{celltypist_map.xlsx, azymuth_labels_to_unified_1.1_for_1.3.xlsx}` (the Azimuth file additionally carries OBO/CL term names + markers — useful as join keys and review aid).

---

## 6. Granularity, metrics and reporting policy

* **Headline metrics:** hierarchical F1/recall on the CL DAG + flat macro-F1 at CL-ID level, per dataset, Wilcoxon across datasets.
* **Precision caveat:** hierarchical precision favors coarse vocabularies (Compocyte Fig. 4e precedent); always publish per-method **mean CL depth** and label-count of the effective vocabulary next to hP.
* **Sensitivity analyses:** (i) collapse all predictions+GT to CL ancestors at fixed depth (level-matched comparison); (ii) ERY/PL included; (iii) Pan-human `azimuth_broad` vs `azimuth_fine`; (iv) SCimilarity native-reference vs common-reference mode.
* **Drops reported, never silent:** per dataset and method: n cells dropped by GT policy, n `unmapped`/`Unassigned`, n low-confidence (distance thresholds).

## 7. Versioning pins

* CL release: pick current OBO `cl.owl` release date and pin (record in `PROVENANCE.yml`).
* CELLxGENE census version for reference: `2023-12-15` (matches scVI hub model) unless a newer common freeze is chosen — pin once.
* Model versions: scGPT whole-human checkpoint hash; UCE 33-layer figshare file; SCimilarity model v1.1 (Zenodo 10685499) + API v0.4.1; panhumanpy 1.0.0 / model v1 (Zenodo 20401417) + crosswalk doi 10.48539/HBM727.TLKL.237; scVI hub S3 path `models/scvi/2024-02-12/homo_sapiens`.
* Crosswalk files: semantic-versioned; scoring scripts fail on missing pin.

---

## 8. Bottom line

* **Ground truth:** CL-native (CELLxGENE IDs) → audit + drop policy only.
* **scGPT / UCE / scVI-hub (common-CL-reference mode):** predictions CL-native → **no crosswalks**.
* **SCimilarity:** CL names → CL IDs (auto-resolved table).
* **Pan-human Azimuth:** proprietary typology → **use its shipped, versioned HuBMAP crosswalk** (freeze locally, audit unmapped).
* **Compocyte control:** Cytopus ↔ CL bridge from Compocyte Table S5.
* Everything else (drop rules, granularity diagnostics, hierarchical scoring on the CL DAG, version pins) is shared infrastructure that makes the five-way zero-shot comparison biologically meaningful and reproducible.
