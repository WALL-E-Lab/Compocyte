# Zero-shot cell-type classification of the 17 external PBMC datasets with 5 single-cell foundation models

**Project:** Compocyte-walle-lab / `comparison/foundation_model`
**Status:** Plan v1.1 (2026-11-22; v1.1 adds §5: reference-dataset rationale)
**Companion document:** [`celltype_mapping_plan.md`](./celltype_mapping_plan.md) (why and how every label vocabulary is harmonized to the Cell Ontology)
**Benchmark inspiration:** Beltz et al. 2026, *Hierarchical classification of immune cell transcriptomes at population-scale*, bioRxiv [10.64898/2026.05.30.728980](https://doi.org/10.64898/2026.05.30.728980) v2, Fig. 4e (pretrained-model comparison on external PBMC data) and Methods ("Extended PBMC resource", "Population scale model compilation and external benchmarking").

---

## 1. Goal and design principles

Score **five pretrained single-cell foundation models (scFMs)** on **cell-type classification of the 17-dataset "extended PBMC resource"** (the external test set of the Compocyte paper, Table S2 `data_type = PBMC_extended`) in a **strictly zero-shot / no-fine-tuning regime**, with all predictions and ground truth harmonized to the **Cell Ontology (CL)** so that comparisons are fair (see companion mapping doc).

Design principles:

1. **Zero-shot only.** No model weights are updated, no classifier head is trained on the 17 test datasets, and no test-set labels are used to build any reference. Embedding models annotate by **label transfer from an external, CL-labeled reference** embedded in the *same* model space; native classifiers (Pan-human Azimuth) run their shipped inference pipeline unchanged.
2. **One evaluation ontology: CL.** Ground truth = CELLxGENE `cell_type_ontology_term_id` (CL IDs, native in the metadata). Predictions are converted to CL IDs per method (companion doc). Hierarchical metrics are computed on the CL `is_a` graph; a bridge to the Compocyte/Cytopus ontology is kept for Fig.-4e-comparable views.
3. **A common external reference for all embedding-based models.** Reference = CELLxGENE census/Discover **PBMC cells with CL labels, excluding all 17 test datasets** (prevents trivial label leakage through the reference). Each model embeds this reference once; kNN vote transfer in model embedding space yields CL predictions.
4. **Disclose training-corpus overlap.** Every scFM here was pretrained on CELLxGENE-derived corpora that *contain some of the 17 test datasets*. Overlap is unavoidable and must be quantified (Section 7) and reported as a per-method seen/unseen stratification — this is a known, published caveat of zero-shot scFM benchmarking (Kedzierska et al. 2025, *Genome Biol* 26:101, PMC12007350; Gaballa et al. 2026, bioRxiv 10.64898/2026.08.03.739553).
5. **Reproducibility.** Pin: CL release, census version, model checkpoint hashes/versions, crosswalk file versions, kNN hyper-parameters, seeds.

---

## 2. Test data: the 17 external PBMC datasets

Source of truth: Compocyte paper **Table S2** (`PBMC_extended` rows; retrieved via Europe PMC supplementary zip for PMC13252358, file `media-4.csv`). Original data: **CZ CELLxGENE Discover** (the paper's snapshot: 2024-09-21; we re-resolve collection/dataset IDs at download time). Each CELLxGENE h5ad carries author `cell_type` (CL label) **and** `cell_type_ontology_term_id` (CL ID) → ground truth needs no curation, only audit (companion doc §3.1).

| # | Dataset (Suco-style ID) | Condition | DOI | cells | samples | patients |
|---|---|---|---|---:|---:|---:|
| 1 | PBMC-X-CH-…-Heimlich | healthy | 10.1182/bloodadvances.2023011445 | 66,985 | 26 | 24 |
| 2 | PBMC-X-COVID19_influenza-…-Lee | COVID-19, influenza | 10.1126/sciimmunol.abd1554 | 59,572 | 20 | 17 |
| 3 | PBMC-X-COVID19_influenza-…-Ahern | COVID-19, influenza, sepsis | 10.1016/j.cell.2022.01.012 | 836,148 | 140 | 124 |
| 4 | PBMC-X-COVID19-…-Wilk | COVID-19, healthy | 10.1038/s41591-020-0944-y | 44,721 | 13 | 13 |
| 5 | PBMC-X-COVID19-…-Stephenson | COVID-19, healthy | 10.1038/s41591-021-01329-2 | 647,366 | 143 | 120 |
| 6 | PBMC-X-COVID19-…-van_der_Wijst | COVID-19, healthy | 10.1126/scitranslmed.abh2624 | 600,929 | 179 | 80 |
| 7 | PBMC-X-COVID19-…-Yoshida | COVID-19, healthy | 10.1038/s41586-021-04345-x | 422,220 | 80 | 75 |
| 8 | PBMC-X-COVID19-…-Ivanova (CirculatingImmuneCells) | COVID-19, healthy | 10.1016/j.isci.2023.108572 | 195,632 | 45 | 14 |
| 9 | PBMC-X-CVID-…-Rodriguez_Ubreva (ActivatedPBMCs, CITE-seq) | CVID, healthy | 10.1038/s41467-022-29450-x | 95,064 | 54 | 18 |
| 10 | PBMC-X-JDM-…-Rabadam | juvenile dermatomyositis, healthy | 10.1172/jci.insight.176963 | 105,827 | 27 | 20 |
| 11 | PBMC-X-KIRC-…-Li | RCC | 10.1016/j.ccell.2022.11.001 | 60,084 | 12 | 12 |
| 12 | PBMC-X-normal-…-Dominguez_Conde (Global) | healthy | 10.1126/science.abl5197 | 27,620 | 6 | 6 |
| 13 | PBMC-X-normal-…-Tabula_Sapiens_Consortium (Blood) | healthy | 10.1126/science.abl4896 | 50,115 | 6 | 6 |
| 14 | PBMC-X-normal-…-Yazar | healthy | 10.1126/science.abf304 | 1,248,980 | 981 | 981 |
| 15 | PBMC-X-normal-…-Kock | healthy | 10.1016/j.cell.2025.02.017 | 1,058,909 | 508 | 508 |
| 16 | PBMC-X-RA-…-Binvignat | RA, healthy | 10.1172/jci.insight.178499 | 108,717 | 38 | 36 |
| 17 | PBMC-X-SLE-…-Perez | SLE, healthy | 10.1126/science.abf1970 | 1,263,676 | 274 | 261 |
| | **Total** | | | **6,892,565** | | |

Notes:

* The Compocyte paper scored only **11 of these 17** in Fig. 4e (its Results text says 12, Methods say 11 — an internal inconsistency we verified against the authors' notebook `Compocyte_reproducibility/benchmarks/260506_pretrained_figures/260506_figures.ipynb`). We use **all 17**; the six not scored by the paper (Ahern, Stephenson, Wijst, Yazar, Kock, Perez) are simply the largest cohorts.
* Preprocessing **differs per model** and follows each model's official protocol (Section 4). Store raw counts + per-model processed copies side by side.
* Cell-level QC policy (applied identically to all methods): drop cells whose author CL label is `unknown`/non-CL or non-hematopoietic (epithelial, endothelial, fibroblast, malignant) — mirrors the paper's `Remove` mappings in Table S5. **ERY and PL: primary analysis excludes** (matches Fig. 4e), sensitivity analysis includes. Document both.

---

## 3. Models, checkpoints and native outputs

| Model | Package / repo | Checkpoint (verified) | Trained on | Native output | Zero-shot annotation route |
|---|---|---|---|---|---|
| **scGPT (human)** | `pip install scgpt`; [bowang-lab/scGPT](https://github.com/bowang-lab/scGPT) | **whole-human**: Google-Drive folder `1oWh_-ZRdhtoGQ2Fw24HP41FgLoomVo-y` (`gdown --folder`; `args.json`, `best_model.pt`, `vocab.json`, ~198 MB); mirrors: HF `wanglab/scGPT-human`, `perturblab/scgpt-human` | 33 M normal human cells (CELLxGENE census) | 512-d cell embedding (`scgpt.tasks.embed_data`); **no label head** | Embed CL reference + query → kNN vote in scGPT space (official pattern: `tutorials/Tutorial_Reference_Mapping.ipynb`, faiss) |
| **UCE** | [snap-stanford/UCE](https://github.com/snap-stanford/UCE); `eval_single_anndata.py` | 4-layer auto-downloads; **33-layer (paper model)**: [figshare 24320806, file 43423236](https://figshare.com/articles/dataset/Universal_Cell_Embedding_Model_Files/24320806?file=43423236) + `--nlayers 33` | 36 M cells, 8 species, fully self-supervised | `obsm["X_uce"]` embedding; **no labels** | kNN / nearest-centroid / sklearn `LogisticRegression` (defaults) on `X_uce` from CL reference (author-recommended, GitHub issue #7) |
| **SCimilarity** | `pip install scimilarity` (v0.4.1); [Genentech/scimilarity](https://github.com/Genentech/scimilarity); [docs](https://genentech.github.io/scimilarity/) | **Zenodo [10685499](https://zenodo.org/records/10685499)** `model_v1.1.tar.gz` (30.3 GB: weights + reference embeddings + kNN graph); reference atlas **Zenodo [10895214](https://zenodo.org/records/10895214)** (43.7 GB; `blood.h5ad.xz` 11.2 GB) | 7.9 M cells / 56 studies, **CL-triplet metric learning** (203 CL terms) | Embedding + bundled 23.4 M-cell kNN reference whose classes are **CL term names** | (A) primary: kNN vs *our* CL reference embedded by SCimilarity; (B) secondary/native: `CellAnnotation.get_predictions_knn(k=50, weighting=True)` vs bundled reference (overlap disclosed) |
| **Pan-human Azimuth** | `pip install panhumanpy` (v1.0.0 "Orion"); [satijalab/panhumanpy](https://github.com/satijalab/panhumanpy); [docs](https://satijalab.org/pan_human_azimuth/) | Weights **Zenodo [10.5281/zenodo.20401417](https://zenodo.org/records/20401417)**, auto-cached to `~/.cache/panhumanpy/`; model `v1`; preprint bioRxiv [2026.07.16.738997](https://doi.org/10.64898/2026.07.16.738997) | 27.04 M cells / 23 tissues (6 Azimuth + 21 DISCO refs, 123 CELLxGENE, GTEx, 215 HuBMAP), supervised | Hierarchical NN labels, **8 levels, 381 fine types** (DISCO-adapted typology) + calibrated confidence + `Unassigned` QC label | **Native classifier** — run as shipped; convert via its **built-in versioned CL crosswalk** (`map_to_cell_ontology(..., include_cl_id=True)`, provenance [10.48539/HBM727.TLKL.237](https://doi.org/10.48539/HBM727.TLKL.237)) |
| **scVI-hub CELLxGENE census SCVI** | `scvi-tools` 1.3.x; [tutorial](https://docs.scvi-tools.org/en/1.3.3/tutorials/notebooks/hub/cellxgene_census_model.html) | S3: `s3_bucket="cellxgene-contrib-public"`, `s3_path="models/scvi/2024-02-12/homo_sapiens/modelhub"` via `HubModel.pull_from_s3(..., pull_anndata=False, config=UNSIGNED)`; SCVI, 8,000 genes, n_latent=50, 6,006 batches, **34.5 M census cells, n_labels=1 (unsupervised)**; census version `2023-12-15` | CELLxGENE census (unsupervised VAE) | 50-d latent (`get_latent_representation()`); **no labels** | kNN in scVI latent space vs CL-labeled census reference (census obs carry `cell_type` + `cell_type_ontology_term_id` = CL IDs natively) |
| *(control, optional)* **Compocyte pretrained PBMC** | `Compocyte.pretrained.pbmc_pretrained()` | Zenodo [19708295](https://zenodo.org/records/19708295) (`Compocyte_default_PBMC_1.0.tar.gz`; already local: `comparison/data/pretrained_pbmc/PBMC_pretrained_1.1_full/`) | Suco PBMC v1.3 (12 datasets; **disjoint from the 17**) | Native hierarchical Cytopus labels | Native; bridge Cytopus↔CL via Compocyte Table S5 (companion doc §3.6) |

Checkpoint handling: store under `comparison/foundation_model/models/<model>/` with a `PROVENANCE.yml` (URL, md5/sha, version, download date). Verify scGPT `vocab.json` gene-id scheme and UCE gene-symbol requirement (`var_names` = symbols, counts in `.X`) before embedding.

---

## 4. Per-model zero-shot protocol (fixed hyper-parameters)

### 4.0 Common CL reference (Mode A reference)

* Build once: CELLxGENE census (pin version; `2023-12-15` to match the scVI hub model, or latest — decide and pin) → filter `tissue` ∈ blood/PMBC, `is_primary_data == True`, **exclude the 17 test dataset IDs**, keep rows with valid CL `cell_type_ontology_term_id`; cap per-CL-term cell counts (e.g., ≤50 k/term) to keep kNN votes balanced; target ≈0.5–2 M reference cells.
* Embed the reference **with each model** (same preprocessing as queries) and build one kNN index per model space (faiss / hnswlib / sklearn).
* Rationale: identical label source and identical transfer rule for scGPT, UCE, SCimilarity, scVI ⇒ differences reflect embedding quality, not reference choice.

### 4.1 scGPT (whole-human)

1. Per official quickstart: `sc.pp.highly_variable_genes(..., n_top_genes=3000, flavor="seurat_v3")` on counts; `scgpt.tasks.embed_data(adata_hvg, model_dir, gene_col="feature_name", batch_size=64)` → 512-d embeddings.
2. kNN (k=50, distance-weighted vote, cosine on L2-normalized embeddings) vs scGPT-embedded CL reference → CL ID per query cell.
3. Record mean neighbour distance per cell as confidence; report fraction above per-model threshold.

### 4.2 UCE

1. `python eval_single_anndata.py --adata_path <h5ad, counts, symbol var_names> --dir <work> --species human --model_loc <33L weights> --nlayers 33 --batch_size 25` (80 GB GPU) → `obsm["X_uce"]`. Use the 33-layer paper model as primary (4-layer embeddings are **not compatible**; never mix).
2. Transfer: kNN (k=50, weighted) in `X_uce` vs UCE-embedded CL reference; secondary: nearest class-centroid (UCE paper style).

### 4.3 SCimilarity

1. `align_dataset(adata, ca.gene_order)` + `lognorm_counts` (tp10k) exactly as docs; 10x-Chromium-only caveat: verify chemistry metadata of all 17 (all are 10x; Rodriguez is 10x CITE-seq — use RNA modality).
2. Primary (fair): `ca.get_embeddings()` on reference + queries; kNN k=50 `weighting=True` vs **our** CL reference embedded by SCimilarity.
3. Secondary (native): bundled reference kNN (`CellAnnotation(model_path="/models/model_v1.1")`, `get_predictions_knn(..., weighting=True)`), optionally `ca.safelist_celltypes(<immune CL names>)`; QC with `min_dist` (triplet margin 0.05: flag `min_dist > 0.05` as low-confidence). Native classes are CL names → resolve to CL IDs (companion doc §3.4).
4. Resource: ≥64 GB RAM; blood reference shard 11.2 GB if native mode used.

### 4.4 Pan-human Azimuth

1. `pip install panhumanpy`; `AzimuthNN(adata, feature_names_col="feature_name")` (or CLI `annotate in.h5ad -fn feature_name -mcl azimuth_broad azimuth_fine -clid`); model v1; CPU-capable.
2. Outputs: `azimuth_broad/medium/fine` + calibrated probabilities + `Unassigned`. Apply built-in crosswalk: `map_to_cell_ontology("azimuth_fine", include_cl_id=True)` and same for `azimuth_broad`.
3. Primary evaluation label: **`azimuth_fine`→CL**; sensitivity: `azimuth_broad`→CL. Audit `unmapped` fraction on PBMC (companion doc §3.5).

### 4.5 scVI-hub census SCVI

1. `HubModel.pull_from_s3(...)`; `model.load_model(adata=<minified setup adata with the model's 8,000 genes>)`; then `scvi.model.SCVI.load_query_data(query_adata[:, model_8000_genes], census_model)`; `get_latent_representation()`.
2. Reference: census PBMC cells (minus the 17) embedded with the same model; kNN k=50 weighted in latent space; labels = census `cell_type_ontology_term_id` (CL IDs, native).
3. Note `encode_covariates=False` ⇒ new batches inferred without retraining (zero-shot valid).

### 4.6 Fixed transfer hyper-parameters (all Mode A models)

k = 50; distance-weighted majority vote; ties → deeper-distance discard then random with fixed seed; per-cell confidence = weighted vote fraction + mean neighbour distance; optional secondary: cluster-consensus (Leiden on model embedding, cluster-majority label) reported separately (never mixed into primary).

---

## 5. Reference datasets: why they are indispensable, and bundled vs common references

### 5.1 Why embedding models cannot annotate without a reference

An embedding foundation model (scGPT, UCE, SCimilarity, scVI-hub) outputs **positions, not names**: a 512-d / 128-d / 50-d vector per cell. The pipeline therefore splits into two stages with different reference requirements:

* **Inference (embedding) — no reference needed.** Loading the checkpoint and running forward passes needs only the query h5ad. Geometry is produced with zero labels involved, so M4 (embed everything) is unblocked and reference-independent.
* **Annotation (vectors → cell-type names) — reference mandatory.** A vector cannot be "right" about a B cell; it only sits somewhere. The reference is the **dictionary that gives vectors names**: each reference cell carries a known CL ID, is embedded in the *same* model space, and query cells inherit the CL IDs of their k nearest reference neighbours (k=50, distance-weighted vote). Without this step there is no `pred` column and accuracy/hF1 are undefined.

There are only three ways to avoid an external reference, and each breaks this benchmark:

| Alternative | What it measures | Why rejected |
|---|---|---|
| Train a probe/head on labeled data | Supervised accuracy | Trains on labels → no longer zero-shot; measures probe data, not foundation quality (Kedzierska et al. 2025's central warning) |
| Cluster + hand-annotate via markers | Clustering quality (ARI/NMI) | Manual, unscalable across 6.9 M cells × 5 models; human judgment becomes the method |
| Each model brings its own reference | Native-system accuracy | Confounds embedding quality with reference curation (the Pan-human Azimuth preprint's "label fragmentation" critique of scGPT/SCimilarity labels) |

Fixing **one shared reference, one rule, one tissue scope** is therefore the benchmark's control variable: with labels, rule, and scope fixed, any performance delta is attributable to **embedding geometry only**. It also makes "zero-shot" auditable rather than asserted — the claim reduces to a checkable set difference (reference ∩ test sets = ∅, §8).

### 5.2 Bundled (model-shipped) references vs our common reference — what we use

| Model | Ships a reference? | Label language | Role in our benchmark |
|---|---|---|---|
| **SCimilarity** | ✅ Model tarball (Zenodo 10685499) holds weights + 23.4 M-cell reference embeddings + prebuilt kNN graph; atlas h5ads (Zenodo 10895214; `blood.h5ad.xz` 11.2 GB) | CL term names (resolved in `mappings/scsimilarity_clname_to_clid.csv`) | **Secondary arm**: native `get_predictions_knn` vs bundled reference, overlap disclosed |
| **scVI-hub** | ✅ Implicit: minified `adata_minified.h5ad` carries census `cell_type_ontology_term_id` | CL IDs, native | Native-mode secondary possible; primary stays on common reference |
| **UCE** | ⚠️ IMA (36 M cells, >1,000 author-named types), downloadable | Free-text author names, unharmonized | Native use requires curating `uce_ima_to_cl.csv` (~1,000 rows); deprioritized unless IMA arm is activated |
| **scGPT** | ⚠️ Infrastructure only: faiss reference-mapping tutorial, **you supply the reference** | Whatever the reference speaks | Converges to the common-reference design — no free lunch |
| **Pan-human Azimuth** | ✅ Baked into weights (27 M-cell supervised corpus) + versioned crosswalk | Via shipped crosswalk (`panhuman_cl_crosswalk_v1.csv`) | **Native-only**: cannot take our reference; the native-classifier baseline |

**Decision (unchanged): primary = common CL reference (§4.0) for all four transfer models; native/bundled references run only as secondary arms with per-arm overlap audits.** The two arms answer different questions — common-reference = "which geometry is best?" (the foundation-model claim); native-reference = "which shipped system annotates best out of the box?" (the user-facing claim). Both are publishable; mixing them into one number is neither. Rationale for the common reference over any bundled one: CL-native (zero translation bias), multi-study/multi-donor (vs single-study `pbmcref`), tissue-matched blood→blood (avoids pan-body over-transfer, e.g. SCimilarity cardiac-muscle-on-lung labels documented in the Azimuth preprint), versioned and excludable by `dataset_id`.

---

## 6. Evaluation

* **Ground truth:** CL IDs from CELLxGENE metadata, audited (companion doc §3.1); drop-policy §2.
* **Flat metrics (CL):** accuracy, macro-F1, per-class F1/support at CL-ID level.
* **Hierarchical metrics (CL DAG):** hP, hR, hF1 (F1 at threshold 1), macro-hF1 on the CL `is_a` graph (download pinned `cl.owl` from OBO/OLS; build DAG with `networkx`; ancestor-set formulation identical in spirit to Compocyte's `Hierarchical_Metric`, generalized from tree to DAG). Root = `CL:0000556 (cell)` restricted to hematopoietic subtree for reporting.
* **Fig.-4e-comparable view:** bridge CL→Cytopus using the inverse of Compocyte Table S5 `PBMC_extended_to_Cytopus` (105 CL names) and re-score on the Cytopus tree with root `Blood` (allows direct visual comparison to the published figure and to a Compocyte control run).
* **Statistics:** per-dataset points + mean±95% CI; Wilcoxon signed-rank across the 17 datasets for each model vs best rival; stratify by training-overlap seen/unseen (Section 8).
* **Fairness diagnostics:** mean CL depth of predictions per method (granularity asymmetry), fraction `unmapped`/`Unassigned`, fraction low-confidence (distance thresholds), runtime & memory per model.
* Outputs: `results/metrics_per_dataset.tsv`, `results/metrics_aggregate.tsv`, confusion matrices (CL-level, hierarchically ordered), Fig-4e-style box/swarm plots.

---

## 7. Compute & storage budget (estimates)

| Item | Size / requirement |
|---|---|
| Test data (17 h5ad, counts) | ≈60–80 GB on disk |
| Common CL reference (census PBMC subset) | ≈5–15 GB |
| scGPT checkpoint | 198 MB; embedding 6.9 M cells ≈ GPU-hours (A100-class), batch 64 |
| UCE 33-layer weights | ≈2.6 GB (650 M params); batch 25 / 80 GB GPU; embedding is the slowest step |
| SCimilarity model tarball + (optional) blood reference | 30.3 GB + 11.2 GB; **≥64 GB RAM** for kNN |
| panhumanpy weights | auto-download (Zenodo 20401417); CPU inference ≈ linear, ~1 M cells/h-class on laptop-class CPU (per preprint Fig. 2F) |
| scVI hub model + minified setup adata | <1 GB; latent inference CPU/GPU fine |
| Embeddings (5 models × ~8.6 M cells incl. reference) | ≈50–150 GB (float32, 32–512 d) |

Strategy: embed reference once per model; shard query datasets (per-dataset jobs); keep a job table (`scripts/jobs.tsv`) with statuses.

---

## 8. Training-corpus / reference overlap matrix (mandatory disclosure)

Resolve each of the 17 datasets to CELLxGENE `dataset_id` / census `dataset_id`, then test membership in:

| Model | Corpus to check |
|---|---|
| scGPT whole-human | CELLxGENE census freeze used for pretraining (33 M normal cells) |
| UCE | CELLxGENE-derived 36 M-cell corpus |
| SCimilarity | 56 training studies **and** 412-study reference atlas (`tissue_atlas_datasets.xlsx` in Zenodo 10895214 lists every study) |
| scVI census SCVI | census 2023-12-15 (all primary cells) |
| Pan-human Azimuth | 123 CELLxGENE datasets + Azimuth/DISCO/HuBMAP/GTEx corpora (`satijalab/pha-training-data` lists them) |
| Compocyte (control) | Suco PBMC v1.3 — **disjoint by construction** |

Report a 17×6 boolean matrix + per-method performance split by seen/unseen. Expected: most pre-2023 datasets (Yoshida, Stephenson, Wijst, Lee, Wilk, Perez, Yazar, Tabula Sapiens, …) are "seen" by census-trained models; 2024–2025 additions (Heimlich, Kock, Binvignat, Rabadam, Ivanova…) largely "unseen". This mirrors the leakage discussion in Kedzierska et al. 2025 and is the single most important interpretive caveat of the benchmark.

---

## 9. Directory layout & milestones

```
comparison/foundation_model/
├── docs/                      # this file + celltype_mapping_plan.md
├── scripts/                   # download/, embed/, predict/, evaluate/, overlap_matrix/
├── data/
│   ├── test17/                # raw + per-model processed h5ad
│   └── reference_cl/          # common CL reference (census subset) + index per model
├── models/                    # checkpoints + PROVENANCE.yml per model
├── mappings/                  # crosswalks (see companion doc §5)
├── embeddings/                # per model: reference + 17 datasets
├── predictions/               # per model per dataset: CL ID + confidence columns
└── results/                   # metrics tsv, figures, overlap matrix
```

Milestones:
**M1** download 17 datasets + GT audit (CL IDs vs Table S5 105-term list) · **M2** checkpoints + provenance · **M3** common CL reference + CL name→ID resolution tables · **M4** embeddings (reference + queries, 5 models) · **M5** predictions (kNN transfer; panhuman native) · **M6** metrics + figures + overlap matrix · **M7** report (incl. mapping audit appendix).

---

## 10. Risks & mitigations

| Risk | Mitigation |
|---|---|
| SCimilarity RAM/kNN crashes | Docker image `ghcr.io/genentech/scimilarity:latest`; pin hnswlib/numpy per docs |
| Gene-ID mismatches (ENSEMBL vs symbols) | scGPT `gene_col="feature_name"`; UCE symbol var_names; scVI fixed 8,000-gene panel — validate var overlap ≥95% per dataset |
| Non-10x chemistry subsets | verify assay metadata; SCimilarity restricted to 10x (drop incompatible subsets, document) |
| Reference contains test cells | build reference with explicit exclusion list; assert empty intersection by dataset_id |
| Coarse-vocabulary methods win hierarchical precision (seen in Compocyte Fig. 4e: CellTypist hP > Compocyte) | report hF1/hR as headline; publish per-method CL-depth distributions |
| Version drift (CL, census, models) | pin + PROVENANCE.yml + crosswalk versioning (companion doc §6) |

## 11. Key references

* Compocyte/Suco paper: bioRxiv 10.64898/2026.05.30.728980 v2 (Fig. 4e; Table S2/S5); reproducibility code `WALL-E-Lab/Compocyte_reproducibility` (`benchmarks/260506_pretrained_figures/`).
* SCimilarity: Heimberg et al., *Nature* 638:1085–1094 (2025), doi 10.1038/s41586-024-08411-y; docs + Zenodo 10685499 / 10895214.
* UCE: Rosen et al., bioRxiv 10.1101/2023.11.28.568918; github snap-stanford/UCE; figshare 24320806.
* scGPT: Cui et al., *Nat Methods* 21:1470–1480 (2024); github bowang-lab/scGPT.
* Pan-human Azimuth: Sarkar et al., bioRxiv 2026.07.16.738997 (verified full-text via Paperclip `bio_806c9ee36d45`); panhumanpy docs; crosswalk doi 10.48539/HBM727.TLKL.237.
* scVI-hub census models: Boyeau et al., bioRxiv 10.1101/2024.03.01.582887; scvi-tools 1.3.3 tutorial `hub/cellxgene_census_model`.
* Zero-shot scFM caveats: Kedzierska et al., *Genome Biol* 26:101 (2025), PMC12007350; Gaballa et al., bioRxiv 10.64898/2026.08.03.739553.
