#!/usr/bin/env Rscript
# Installer for the Azimuth PBMC (pbmcref) R stack (idempotent).
#
# Installs into $R_LIBS_USER (default ~/Rlib) — the system site-library may
# not be writable. Versions verified on this benchmark: R 4.5.1, Seurat 5.3.0,
# Azimuth 0.5.1, SeuratObject 5.2.0 (recorded in
# models/azimuth/pbmcref_reference_provenance.json after the reference dump).
#
# Usage:  R_LIBS_USER=~/Rlib Rscript scripts/install_azimuth_r_packages.R
options(Ncpus = 8, timeout = 7200)
LIB <- Sys.getenv("R_LIBS_USER")
if (!nzchar(LIB)) LIB <- path.expand("~/Rlib")
dir.create(LIB, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(LIB, .libPaths()))
ip <- rownames(installed.packages())
need <- function(p) !(p %in% ip)
REPO <- "https://cloud.r-project.org"

# 1) CRAN imports of the Azimuth package (v0.5.1 DESCRIPTION)
cran <- c("hdf5r", "rsvd", "ggpointdensity", "googlesheets4", "shinyBS",
          "shinydashboard", "shinyjs")
cran <- cran[sapply(cran, need)]
if (length(cran)) install.packages(cran, lib = LIB, repos = REPO, Ncpus = 8)

# 2) Bioconductor imports (glmGamPoi is Bioc-only for R >= 4.5; Signac needs
#    Rsamtools + sparseMatrixStats)
bioc <- c("glmGamPoi", "rhdf5", "Rsamtools", "sparseMatrixStats", "TFBSTools",
          "JASPAR2020", "BSgenome.Hsapiens.UCSC.hg38", "EnsDb.Hsapiens.v86")
if (any(sapply(bioc, need))) {
  if (need("BiocManager")) install.packages("BiocManager", lib = LIB, repos = REPO)
  todo <- bioc[sapply(bioc, need)]
  BiocManager::install(todo, lib = LIB, update = FALSE, ask = FALSE, Ncpus = 8)
}

# 3) CRAN packages depending on the above
if (need("Signac")) install.packages("Signac", lib = LIB, repos = REPO, Ncpus = 8)

# 4) GitHub: presto, SeuratData (reference distribution), SeuratDisk (h5seurat
#    I/O), Azimuth itself. dependencies=FALSE: the CRAN/Bioc import closure is
#    already satisfied above and remotes must not pull stale duplicates.
gh <- c("immunogenomics/presto", "satijalab/seurat-data",
        "mojaveazure/seurat-disk", "satijalab/azimuth")
for (repo in gh) {
  pkg <- basename(repo)
  pkgname <- switch(pkg, "seurat-disk" = "SeuratDisk", "seurat-data" = "SeuratData",
                    "azimuth" = "Azimuth", pkg)
  if (!requireNamespace(pkgname, quietly = TRUE)) {
    remotes::install_github(repo, lib = LIB, upgrade = "never", dependencies = FALSE)
  }
}

cat("\n== verify ==\n")
ok <- TRUE
for (p in c("hdf5r", "rhdf5", "glmGamPoi", "Signac", "SeuratDisk", "SeuratData",
            "presto", "Azimuth")) {
  have <- requireNamespace(p, quietly = TRUE)
  ok <- ok && have
  cat(sprintf("%-12s %s\n", p, have))
}
if (!ok) quit(status = 1)
suppressPackageStartupMessages(library(Azimuth))
cat("Azimuth", as.character(packageVersion("Azimuth")),
    "| Seurat", as.character(packageVersion("Seurat")),
    "| RunAzimuth exported:", exists("RunAzimuth"), "\n")

# 5) Pre-download the pbmcref reference (cached as pbmcref.SeuratData under
#    R_LIBS_USER; ~75 MB) so benchmark runs never depend on the download.
if (!("pbmcref" %in% SeuratData::InstalledData()$Dataset)) {
  SeuratData::InstallData("pbmcref")
}
cat("pbmcref reference installed:", "pbmcref" %in% SeuratData::InstalledData()$Dataset, "\n")
