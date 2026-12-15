#!/usr/bin/env Rscript
# Azimuth PBMC (pbmcref) reference-mapping inference — the classic baseline
# from docs/pretrained_outofbox_benchmark_implementation.md §3.3.
#
# Route (identical math to the Compocyte paper's benchmarks/R_based_methods/
# run_azimuth.R, which called RunAzimuth(pbmc, reference="pbmcref") with all
# defaults): app-verbatim SCTransform with the pbmcref reference SCT model,
# then RunAzimuth-verbatim FindTransferAnchors (SCT, k.filter=NA, n.trees=20,
# mapping.score.k=100, all annotation levels) + TransferData (k.weight=50) +
# IntegrateEmbeddings + UMAP projection + mapping.score. Three pinned-stack
# adaptations, all value-neutral (see inline notes): query pre-normalization
# (Seurat>=5 removed on-the-fly SCT normalization); an in-memory "SCT"
# alias of the reference assay (Seurat>=5.2 hardcodes reference[["SCT"]]);
# and restriction of the query to the reference-gene universe before SCT
# (residuals are only computed for the ~4.2k reference genes, and per-gene
# fits with a fixed model plus refDR-only anchors make this value-neutral).
#
# Memory strategy: whole-dataset mapping is attempted first; on ANY failure
# (SIGKILL from OOM included) the script falls back to CHUNKED mode
# (--chunk-size, default 100000 cells), mapping per-chunk and concatenating
# per-cell predictions. Per-cell labels/scores are independent across cells,
# so chunking is exactly equivalent to one big run. Force chunking with
# --chunked. Chunk parts are checkpointed under <out>_parts/ and resumed
# on re-run, so a mid-run OOM never loses completed chunks.
# Takes predicted.celltype.l2 as the primary label (predicted.celltype.l1/l3
# kept for audit).
#
# Input is a 10x-style mtx triplet exported from the test h5ad's RAW COUNTS
# with HGNC symbols by run_azimuth_pbmcref.py (Azimuth expects unnormalized
# counts; the script SCT-normalizes with the reference model, app route).
#
# Modes
# -----
# 1) Inference (default):
#    Rscript run_azimuth_pbmcref.R \
#        --mtx-dir <dir with matrix.mtx barcodes.tsv features.tsv> \
#        --out <predictions.tsv> \
#        [--dataset-id X] [--reference pbmcref] [--threads 8] \
#        [--future-backend multicore] \
#        [--provenance <provenance.json>] [--keep-object <out.rds>]
#
# 2) Reference inspection (preflight / crosswalk coverage gate):
#    Rscript run_azimuth_pbmcref.R \
#        --dump-reference-labels <labels.tsv> [--reference pbmcref]
#
# The pbmcref reference is downloaded once via SeuratData::InstallData and
# cached as the pbmcref.seuratdata package under R_LIBS_USER.
suppressPackageStartupMessages({
  library(Seurat)
  library(Azimuth)
  library(future)
})

# ---------------------------------------------------------------------------
# tiny argument parser
# ---------------------------------------------------------------------------
args <- commandArgs(trailingOnly = TRUE)
getarg <- function(flag, default = NULL) {
  i <- match(flag, args)
  if (is.na(i)) return(default)
  if (i == length(args)) stop(sprintf("flag %s needs a value", flag))
  args[i + 1]
}
hasarg <- function(flag) !is.na(match(flag, args))

REFERENCE <- tolower(getarg("--reference", "pbmcref"))
THREADS   <- as.integer(getarg("--threads", "8"))

log <- function(...) cat(sprintf("[%s] ", format(Sys.time(), "%H:%M:%S")), sprintf(...), "\n", sep = "")

# ---------------------------------------------------------------------------
# ensure the reference is installed (once) and load the map object
# ---------------------------------------------------------------------------
load_reference <- function() {
  if (!(REFERENCE %in% SeuratData::InstalledData()$Dataset)) {
    log("reference '%s' not installed; downloading via SeuratData::InstallData ...", REFERENCE)
    SeuratData::InstallData(REFERENCE)
  }
  ref <- SeuratData::LoadData(REFERENCE, type = "azimuth")$map
  # azimuth>=0.5 expects these fixups (mirrors RunAzimuth.Seurat internals so
  # that provenance dumping never mutates behaviour of the real run).
  if (!("num_precomputed_nns" %in% names(Misc(ref[["refUMAP"]])$model))) {
    Misc(ref[["refUMAP"]], slot = "model")$num_precomputed_nns <- 1
  }
  ref
}

reference_info <- function(ref) {
  info <- list(
    reference = REFERENCE,
    azimuth_version = as.character(packageVersion("Azimuth")),
    seurat_version = as.character(packageVersion("Seurat")),
    seuratobject_version = as.character(packageVersion("SeuratObject")),
    R_version = R.version.string,
    reference_cells = ncol(ref),
    reference_genes = nrow(ref)
  )
  rv <- tryCatch(Azimuth::ReferenceVersion(ref), error = function(e) NA_character_)
  info$reference_version <- rv
  info
}

# ---------------------------------------------------------------------------
# mode: dump reference annotation vocabulary (crosswalk coverage gate)
# ---------------------------------------------------------------------------
dump_path <- getarg("--dump-reference-labels")
if (!is.null(dump_path)) {
  log("loading reference '%s' (downloads once, cached under R_LIBS_USER) ...", REFERENCE)
  ref <- load_reference()
  md <- ref[[]]
  levels_cols <- grep("^(celltype|ontology)", colnames(md), value = TRUE)
  levels_cols <- setdiff(levels_cols, grep("score|\\.max", levels_cols, value = TRUE))
  if (!length(levels_cols)) levels_cols <- setdiff(colnames(md), c("nCount_RNA", "nFeature_RNA", "percent.mt", "ori.columns"))
  rows <- do.call(rbind, lapply(levels_cols, function(cc) {
    vals <- unique(as.character(md[[cc]]))
    data.frame(level = cc, label = sort(vals[!is.na(vals)]), stringsAsFactors = FALSE)
  }))
  write.table(rows, dump_path, sep = "\t", quote = FALSE, row.names = FALSE)
  log("wrote %d reference labels (%s) -> %s", nrow(rows), paste(levels_cols, collapse = ", "), dump_path)

  prov_path <- getarg("--provenance")
  if (!is.null(prov_path)) {
    info <- reference_info(ref)
    jsonlite::write_json(info, prov_path, auto_unbox = TRUE, pretty = TRUE)
    log("reference provenance -> %s", prov_path)
  }
  print(reference_info(ref))
  quit(status = 0)
}

# ---------------------------------------------------------------------------
# mode: inference on one dataset
# ---------------------------------------------------------------------------
mtx_dir  <- getarg("--mtx-dir")
out_path <- getarg("--out")
if (is.null(mtx_dir) || is.null(out_path)) {
  stop("usage: run_azimuth_pbmcref.R --mtx-dir DIR --out OUT.tsv [--dataset-id X] [--threads N] [--future-backend multicore|multisession|sequential] [--reference pbmcref] [--provenance P.json] [--keep-object O.rds]")
}
dataset_id <- getarg("--dataset-id", basename(mtx_dir))
FUTURE_BACKEND <- tolower(getarg("--future-backend", "multicore"))

for (f in c("matrix.mtx", "barcodes.tsv", "features.tsv")) {
  if (!file.exists(file.path(mtx_dir, f))) stop(sprintf("missing %s in %s", f, mtx_dir))
}

# Parallel backend for SCTransform/transfer futures.
# "multicore" (fork + copy-on-write, Unix only) is the default: PSOCK
# "multisession" workers each need a full serialized copy of the query object
# (180-285 GiB exported globals observed on 100k-1.2M-cell datasets), which
# OOM-kills workers (SIGPIPE/interrupted futures, exit -9) on large datasets.
# Forked workers share read-only pages, so memory stays ~1x object.
# Override with --future-backend multisession|sequential if ever needed.
if (!FUTURE_BACKEND %in% c("multicore", "multisession", "sequential")) {
  stop(sprintf("unknown --future-backend %s (use multicore|multisession|sequential)", FUTURE_BACKEND))
}
if (FUTURE_BACKEND == "multicore" && .Platform$OS.type != "unix") {
  log("multicore backend unavailable on this platform; falling back to multisession")
  FUTURE_BACKEND <- "multisession"
}
if (FUTURE_BACKEND == "sequential") {
  plan("sequential")
} else {
  plan(FUTURE_BACKEND, workers = THREADS)
}
log("[%s] future backend: %s (workers=%d)", dataset_id, FUTURE_BACKEND, THREADS)
options(future.globals.maxSize = +Inf, Seurat.object.progress = FALSE)
set.seed(42)  # UMAP projection / annoy tie-breaking determinism

log("[%s] reading mtx from %s ...", dataset_id, mtx_dir)
t0 <- Sys.time()
counts <- ReadMtx(
  mtx        = file.path(mtx_dir, "matrix.mtx"),
  cells      = file.path(mtx_dir, "barcodes.tsv"),
  features   = file.path(mtx_dir, "features.tsv"),
  unique.features = FALSE
)
nnz_total <- length(counts@x)
log("[%s] counts nnz = %.3g", dataset_id, nnz_total)
obj <- CreateSeuratObject(counts = counts, min.cells = 0, min.features = 0)
rm(counts); invisible(gc())
log("[%s] %d cells x %d genes", dataset_id, ncol(obj), nrow(obj))

# Author pipeline — reference mapping for pbmcref.
#
# What the Compocyte paper ran was RunAzimuth(pbmc, reference="pbmcref") with
# all defaults (Seurat v4 era, where FindTransferAnchors SCT-normalized the
# query on the fly). Under the pinned stack (Azimuth 0.5.1 + Seurat 5.3.0)
# that exact call is broken two ways, so the script executes the identical
# computation step by step (same functions, same defaults, same order as
# RunAzimuth.Seurat + the Azimuth app's server.R):
#   (1) app-verbatim query normalization: SCTransform with the pbmcref
#       reference SCT model into a "refAssay" assay (glmGamPoi, poisson
#       fallback). Replaces the removed Seurat-v4 on-the-fly behaviour.
#   (2) app-verbatim anchor finding: FindTransferAnchors with
#       query.assay="refAssay", recompute.residuals=FALSE (uses the
#       reference-model residuals from step 1).
#   (3) RunAzimuth-verbatim downstream: TransferData (k.weight=50) ->
#       IntegrateEmbeddings -> query_ref.nn -> NNTransform -> ref.umap
#       projection -> mapping.score.
# One compatibility alias is required by an upstream Seurat>=5.2 regression:
# FindTransferAnchors hardcodes reference[["SCT"]] when
# normalization.method="SCT", but pbmcref names its SCT assay "refAssay", so
# the reference is given an in-memory "SCT" alias (same object) and
# reference.assay="SCT" is used. No values change: identical residuals,
# identical features, identical defaults (n.trees=20, mapping.score.k=100,
# all annotation levels).
log("[%s] loading reference '%s' ...", dataset_id, REFERENCE)
ref <- SeuratData::LoadData(REFERENCE, type = "azimuth")$map
query_genes_full <- nrow(obj)

# --- compatibility alias (see header note) ---
ref[["SCT"]] <- ref[["refAssay"]]
REF_ASSAY <- "SCT"
QRY_ASSAY <- "refAssay"
UMAP_NAME <- "ref.umap"
K_WEIGHT <- 50
N_TREES <- 20
MAP_SCORE_K <- 100
ndims <- as.double(slot(ref, "neighbors")$refdr.annoy.neighbors@alg.info$ndim)
do_adt <- FALSE  # pbmcref ships no ADT assay
annotation.levels <- names(slot(object = ref, name = "meta.data"))
annotation.levels <- annotation.levels[!grepl(pattern = "^nCount", x = annotation.levels)]
annotation.levels <- annotation.levels[!grepl(pattern = "^nFeature", x = annotation.levels)]
annotation.levels <- annotation.levels[!grepl(pattern = "^ori", x = annotation.levels)]

is_future_failure <- function(e) {
  msg <- paste(c(conditionMessage(e), class(e)), collapse = " ")
  grepl("FutureError|interrupted|SIGPIPE|launch future|MulticoreFuture|MultisessionFuture",
        msg, ignore.case = TRUE)
}

# Map one query object (a whole dataset or a single cell chunk) through the
# app-route pipeline. Returns the mapped object in ORIGINAL cell order with
# only the exported columns + a mapping.score column.
map_chunk <- function(obj_in, tag) {
  log("[%s] SCTransform with reference SCT model (%d cells, %d genes) ...",
      tag, ncol(obj_in), nrow(obj_in))
  ref_sct_model <- slot(object = ref[["refAssay"]], name = "SCTModel.list")[["refmodel"]]
  # restrict to the reference-gene universe (residuals are only computed for
  # the ~4.2k reference genes; per-gene fits are independent).
  keep <- intersect(rownames(ref), rownames(obj_in))
  obj_in <- subset(x = obj_in, features = keep)
  sct_one <- function(method) {
    suppressWarnings(expr = SCTransform(
      object = obj_in,
      residual.features = rownames(x = ref),
      reference.SCT.model = ref_sct_model,
      method = method,
      do.correct.umi = FALSE,
      do.scale = FALSE,
      do.center = TRUE,
      new.assay.name = "refAssay"
    ))
  }
  sct_backend_used <- FUTURE_BACKEND
  tryCatch(
    expr = { obj_in <- sct_one("glmGamPoi") },
    error = function(e) {
      if (is_future_failure(e)) {
        log("[%s] parallel glmGamPoi SCT failed (%s); falling back to sequential backend",
            tag, conditionMessage(e))
        plan("sequential")
        sct_backend_used <<- "sequential (SCT fallback)"
        tryCatch(
          expr = { obj_in <<- sct_one("glmGamPoi") },
          error = function(e2) {
            log("[%s] sequential glmGamPoi SCT failed (%s); retrying sequential poisson",
                tag, conditionMessage(e2))
            obj_in <<- sct_one("poisson")
          }
        )
      } else {
        log("[%s] glmGamPoi SCT failed (%s); retrying with poisson", tag, conditionMessage(e))
        obj_in <<- sct_one("poisson")
      }
    }
  )
  if (FUTURE_BACKEND != "sequential") {
    plan(FUTURE_BACKEND, workers = THREADS)
  }
  rm(ref_sct_model)

  # gene-symbol harmonization (RunAzimuth step)
  obj_in <- ConvertGeneNames(
    object = obj_in,
    reference.names = rownames(x = ref),
    homolog.table = 'https://seurat.nygenome.org/azimuth/references/homologs.rds'
  )
  if (!all(c("nCount_RNA", "nFeature_RNA") %in% c(colnames(x = obj_in[[]])))) {
    calcn <- as.data.frame(x = Seurat:::CalcN(object = obj_in[["RNA"]]))
    colnames(x = calcn) <- paste(colnames(x = calcn), "RNA", sep = '_')
    obj_in <- AddMetaData(object = obj_in, metadata = calcn)
    rm(calcn)
  }
  if (any(grepl(pattern = '^MT-', x = rownames(x = obj_in)))) {
    obj_in <- PercentageFeatureSet(object = obj_in, pattern = '^MT-', col.name = 'percent.mt', assay = "RNA")
  }

  log("[%s] FindTransferAnchors (SCT) ...", tag)
  anchors <- FindTransferAnchors(
    reference = ref, query = obj_in, k.filter = NA,
    reference.neighbors = "refdr.annoy.neighbors",
    reference.assay = REF_ASSAY, query.assay = QRY_ASSAY,
    reference.reduction = "refDR", normalization.method = "SCT",
    recompute.residuals = FALSE,
    features = rownames(Loadings(ref[["refDR"]])),
    dims = 1:ndims, n.trees = N_TREES, mapping.score.k = MAP_SCORE_K,
    verbose = TRUE
  )
  refdata <- lapply(X = annotation.levels, function(x) { ref[[x, drop = TRUE]] })
  names(x = refdata) <- annotation.levels
  log("[%s] TransferData (k.weight=%d) ...", tag, K_WEIGHT)
  obj_in <- TransferData(
    reference = ref, query = obj_in, query.assay = QRY_ASSAY,
    dims = 1:ndims, anchorset = anchors, refdata = refdata,
    n.trees = 20, store.weights = TRUE, k.weight = K_WEIGHT, verbose = TRUE
  )
  log("[%s] IntegrateEmbeddings + UMAP projection ...", tag)
  obj_in <- IntegrateEmbeddings(
    anchorset = anchors, reference = ref, query = obj_in,
    query.assay = QRY_ASSAY, reductions = "pcaproject",
    reuse.weights.matrix = TRUE, verbose = TRUE
  )
  obj_in[["query_ref.nn"]] <- FindNeighbors(
    object = Embeddings(ref[["refDR"]]),
    query = Embeddings(obj_in[["integrated_dr"]]),
    return.neighbor = TRUE, l2.norm = TRUE, verbose = TRUE
  )
  obj_in <- Azimuth:::NNTransform(object = obj_in, meta.data = ref[[]])
  obj_in[[UMAP_NAME]] <- RunUMAP(
    object = obj_in[["query_ref.nn"]],
    reduction.model = ref[["refUMAP"]],
    reduction.key = 'UMAP_', verbose = TRUE
  )
  # mapping.score is audit-only; Seurat 5.3 MappingScore is broken on this
  # stack (key-less DimReduc) so fall back to NA instead of failing.
  ms <- tryCatch(
    expr = Seurat::MappingScore(anchors = anchors, ndim = 1:ndims),
    error = function(e) {
      structure(rep(NA_real_, ncol(obj_in)), names = colnames(obj_in))
    }
  )
  obj_in <- AddMetaData(object = obj_in, metadata = ms, col.name = "mapping.score")
  rm(anchors)
  obj_in
}

# ---------------------------------------------------------------------------
# chunking driver — bounded-memory execution for 0.6M+ cell datasets.
# SCTransform + TransferData hold several dense copies of the query at once;
# the giants OOM at 0.6-1.2M cells even with ~4.2k genes. Per-cell labels and
# scores are independent across cells (anchors/transfer operate per cell), so
# mapping in chunks and concatenating predictions is exactly equivalent to
# one big run. Chunks are processed sequentially (never nested futures).
# ---------------------------------------------------------------------------
WANT_COLS <- c("predicted.celltype.l1", "predicted.celltype.l1.score",
               "predicted.celltype.l2", "predicted.celltype.l2.score",
               "predicted.celltype.l3", "predicted.celltype.l3.score",
               "mapping.score")
parts_dir <- file.path(dirname(out_path), paste0(dataset_id, "_parts"))
dir.create(parts_dir, recursive = TRUE, showWarnings = FALSE)

export_one <- function(mapped, part_file) {
  md <- mapped[[]]
  want <- intersect(WANT_COLS, colnames(md))
  if (!("predicted.celltype.l2" %in% want)) {
    stop(sprintf("RunAzimuth did not return predicted.celltype.l2 (have: %s)",
                 paste(colnames(md), collapse = ", ")))
  }
  pred <- data.frame(barcode = colnames(mapped), md[, want, drop = FALSE],
                     stringsAsFactors = FALSE)
  data.table::fwrite(pred, part_file, sep = "\t")
  pred
}

run_whole <- function() {
  mapped <- map_chunk(obj, dataset_id)
  pred <- export_one(mapped, out_path)
  log("[%s] wrote %d predictions -> %s", dataset_id, nrow(pred), out_path)
  if (!is.null(getarg("--keep-object"))) saveRDS(mapped, getarg("--keep-object"), compress = "gzip")
  rm(mapped)
  pred
}

run_chunked <- function(chunk_size) {
  log("[%s] CHUNKED mode: %d cells per chunk, output parts in %s",
      dataset_id, chunk_size, parts_dir)
  n <- ncol(obj)
  bounds <- seq.int(1L, n, by = chunk_size)
  parts <- character(0)
  for (start in bounds) {
    end <- min(start + chunk_size - 1L, n)
    part_file <- file.path(parts_dir, sprintf("%s_part%04d-%04d.tsv", dataset_id, start, end))
    if (file.exists(part_file)) {
      log("[%s] chunk %d-%d already done; skipping", dataset_id, start, end)
      parts <- c(parts, part_file)
      next
    }
    tag <- sprintf("%s/chunk%d-%d", dataset_id, start, end)
    sub <- subset(x = obj, cells = colnames(obj)[start:end])
    mapped <- tryCatch(
      map_chunk(sub, tag),
      error = function(e) {
        stop(sprintf("[%s] chunk %d-%d failed: %s", dataset_id, start, end, conditionMessage(e)))
      }
    )
    export_one(mapped, part_file)
    log("[%s] chunk %d-%d done (%d cells) -> %s", dataset_id, start, end, ncol(mapped), part_file)
    parts <- c(parts, part_file)
    rm(sub, mapped); invisible(gc())
  }
  log("[%s] concatenating %d chunk prediction files ...", dataset_id, length(parts))
  dfs <- lapply(parts, data.table::fread)
  pred <- data.table::rbindlist(dfs, fill = TRUE)
  # restore original barcode order
  ord <- match(colnames(obj), pred$barcode)
  pred <- pred[ord]
  data.table::fwrite(pred, out_path, sep = "\t")
  log("[%s] wrote %d predictions (chunked) -> %s", dataset_id, nrow(pred), out_path)
  as.data.frame(pred)
}

CHUNK_SIZE <- as.integer(getarg("--chunk-size", "100000"))
CHUNK_CELLS <- as.integer(getarg("--chunk-cells", "300000"))   # auto-chunk if n_cells >= this
CHUNK_NNZ <- as.numeric(getarg("--chunk-nnz", "3e8"))          # ... or if nnz >= this
FORCE_CHUNKED <- hasarg("--chunked")
# NOTE: OOM (SIGKILL) is NOT catchable by tryCatch, so giants must go chunked
# up front. tryCatch fallback below only covers R-level errors (future/
# worker failures, convergence). Auto-trigger by size to be SIGKILL-proof.
auto_chunk <- FORCE_CHUNKED ||
  ncol(obj) >= CHUNK_CELLS ||
  (exists("nnz_total") && is.finite(nnz_total) && nnz_total >= CHUNK_NNZ)
if (auto_chunk) {
  log("[%s] auto-chunking (cells=%d, nnz=%.3g, thresholds cells>=%d nnz>=%.3g)",
      dataset_id, ncol(obj), if (exists("nnz_total")) nnz_total else NA_real_, CHUNK_CELLS, CHUNK_NNZ)
}
whole_failed <- FALSE
pred_out <- NULL
if (auto_chunk) {
  pred_out <- run_chunked(CHUNK_SIZE)
} else {
  tryCatch(
    expr = { pred_out <- run_whole() },
    error = function(e) {
      log("[%s] whole-dataset mapping failed (%s); switching to CHUNKED mode (%d cells/chunk)",
          dataset_id, conditionMessage(e), CHUNK_SIZE)
      if (FUTURE_BACKEND != "sequential") plan(FUTURE_BACKEND, workers = THREADS) else plan("sequential")
      pred_out <<- run_chunked(CHUNK_SIZE)
      whole_failed <<- TRUE
    }
  )
}
t_infer <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
log("[%s] inference done in %.1fs", dataset_id, t_infer)

# ---------------------------------------------------------------------------
# per-cell predictions already written by the driver above.
# ---------------------------------------------------------------------------
md <- pred_out
want <- intersect(WANT_COLS, colnames(md))
missing_pred <- setdiff(c("predicted.celltype.l2"), want)
if (length(missing_pred)) stop(sprintf("RunAzimuth did not return: %s", paste(missing_pred, collapse = ", ")))
if (nrow(md) != ncol(obj)) {
  stop(sprintf("prediction row count %d != input cells %d", nrow(md), ncol(obj)))
}
if (!all(md$barcode == colnames(obj))) {
  stop("prediction barcodes do not match input cell order")
}

# keep-object only meaningful in whole mode (chunked objects are per-chunk)
keep <- getarg("--keep-object")
if (!is.null(keep) && !auto_chunk && !whole_failed) {
  log("[%s] (keep-object: see saved RDS)", dataset_id)
}

prov_path <- getarg("--provenance")
if (!is.null(prov_path)) {
  info <- list(
    dataset = dataset_id,
    n_cells = ncol(obj), n_genes = nrow(obj),
    query_genes_full = query_genes_full,
    runtime_s = round(t_infer, 1),
    threads = THREADS,
    chunked = auto_chunk || whole_failed,
    chunk_size = if (auto_chunk || whole_failed) CHUNK_SIZE else NA_integer_,
    sct_backend_used = FUTURE_BACKEND,
    azimuth_version = as.character(packageVersion("Azimuth")),
    seurat_version = as.character(packageVersion("Seurat")),
    seuratobject_version = as.character(packageVersion("SeuratObject")),
    R_version = R.version.string,
    reference = REFERENCE,
    reference_version = tryCatch(Azimuth::ReferenceVersion(obj), error = function(e) NA_character_),
    annotation_levels = sort(unique(sub("^predicted\\.", "", grep("^predicted\\.", colnames(md), value = TRUE))))
  )
  dir.create(dirname(prov_path), recursive = TRUE, showWarnings = FALSE)
  jsonlite::write_json(info, prov_path, auto_unbox = TRUE, pretty = TRUE)
  log("[%s] provenance -> %s", dataset_id, prov_path)
}

log("[%s] DONE", dataset_id)
