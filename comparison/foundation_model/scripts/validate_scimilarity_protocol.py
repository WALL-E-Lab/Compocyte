#!/usr/bin/env python3
"""Numerical gate for the chunked SCimilarity benchmark.

Checks, on a small real 10x dataset:
  1. chunked official preprocessing == monolithic official preprocessing;
  2. chunked encoder inference == monolithic encoder inference;
  3. GPU embeddings ~= CPU embeddings (when CUDA is available);
  4. chunked official get_predictions_knn(weighting=True) == one full call.

No custom voting or preprocessing implementation is used as the reference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
import scimilarity_pipeline as pl  # noqa: E402


def sparse_equal(a, b, atol=1e-6) -> bool:
    a, b = sp.csr_matrix(a), sp.csr_matrix(b)
    if a.shape != b.shape:
        return False
    if a.nnz != b.nnz:
        return False
    if not (np.array_equal(a.indptr, b.indptr) and np.array_equal(a.indices, b.indices)):
        return False
    return bool(np.allclose(a.data, b.data, atol=atol, rtol=1e-5))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", type=Path,
                        default=pl.DEFAULT_TEST17_DIR / "Lee.h5ad")
    parser.add_argument("--model-dir", type=Path, default=pl.DEFAULT_SCIMODEL_DIR)
    parser.add_argument("--n-cells", type=int, default=1024)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--out", type=Path,
                        default=pl.DEFAULT_RAW_DIR / "protocol_validation.json")
    args = parser.parse_args(argv)

    from scimilarity import CellAnnotation, CellEmbedding

    gene_order = [line.strip() for line in open(args.model_dir / "gene_order.tsv") if line.strip()]
    assert len(gene_order) == 28231
    n = min(args.n_cells, pl.inspect_h5ad(args.h5ad)["n_obs"])

    print(f"[validation] reading {n} cells from {args.h5ad.name}")
    counts, symbols, barcodes = pl.read_counts_block(args.h5ad, 0, n)

    print("[validation] official monolithic preprocessing + CPU embedding")
    normalized_full = pl.preprocess_block(counts, symbols, barcodes, gene_order)
    encoder_cpu = CellEmbedding(model_path=str(args.model_dir), use_gpu=False)
    embedding_full = encoder_cpu.get_embeddings(normalized_full)  # default buffer_size

    print(f"[validation] official chunked route ({args.chunk_size}-cell blocks)")
    embedding_chunks, normalized_chunks = [], []
    for start in range(0, n, args.chunk_size):
        end = min(start + args.chunk_size, n)
        xc, sc, bc = pl.read_counts_block(args.h5ad, start, end)
        normalized = pl.preprocess_block(xc, sc, bc, gene_order)
        normalized_chunks.append(normalized)
        embedding_chunks.append(encoder_cpu.get_embeddings(normalized))
    normalized_chunked = sp.vstack(normalized_chunks, format="csr")
    assert sparse_equal(normalized_full, normalized_chunked), "Normalized matrices differ"
    embedding_chunked = np.vstack(embedding_chunks)
    np.testing.assert_allclose(embedding_chunked, embedding_full, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(np.linalg.norm(embedding_chunked, axis=1), 1.0,
                               atol=1e-5, rtol=1e-5)
    max_chunk_error = float(np.max(np.abs(embedding_chunked - embedding_full)))
    print(f"  chunk-vs-monolithic max abs error: {max_chunk_error:.3g}")

    gpu_error = None
    try:
        import torch
        if torch.cuda.is_available():
            print("[validation] CPU-vs-GPU encoder check")
            encoder_gpu = CellEmbedding(model_path=str(args.model_dir), use_gpu=True)
            embedding_gpu = encoder_gpu.get_embeddings(normalized_full)
            gpu_error = float(np.max(np.abs(embedding_gpu - embedding_full)))
            np.testing.assert_allclose(embedding_gpu, embedding_full, atol=2e-4, rtol=2e-4)
            print(f"  CPU-vs-GPU max abs error: {gpu_error:.3g}")
            del encoder_gpu
    except ImportError:
        print("  torch unavailable; GPU check skipped")

    print("[validation] official full vs chunked weighted 50-NN annotation")
    ca = CellAnnotation(model_path=str(args.model_dir), use_gpu=False)
    full_pred, _, _, full_stats = ca.get_predictions_knn(
        embedding_full, weighting=True, disable_progress=True
    )
    chunk_preds, chunk_stats = [], []
    for start in range(0, n, args.chunk_size):
        end = min(start + args.chunk_size, n)
        pred, _, _, stats = ca.get_predictions_knn(
            embedding_full[start:end], weighting=True, disable_progress=True
        )
        chunk_preds.append(pred.astype(str).values)
        chunk_stats.append(stats)
    chunked_pred = np.concatenate(chunk_preds)
    chunked_stats = pd.concat(chunk_stats, ignore_index=True)
    assert np.array_equal(full_pred.astype(str).values, chunked_pred), "Prediction labels differ"
    for column in ("min_dist", "max_dist", "vs2nd_weighted", "vsAll_weighted"):
        np.testing.assert_allclose(full_stats[column].to_numpy(),
                                   chunked_stats[column].to_numpy(), atol=1e-6, rtol=1e-6)

    result = {
        "status": "PASS",
        "dataset": args.h5ad.stem,
        "n_cells": n,
        "chunk_size": args.chunk_size,
        "max_chunk_embedding_abs_error": max_chunk_error,
        "max_cpu_gpu_embedding_abs_error": gpu_error,
        "n_reference_cells": len(ca.idx2label),
        "n_classes": len(ca.classes),
        "reference_study_metadata_available": bool(ca.idx2study),
        "protocol": pl.PROTOCOL_VERSION,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print("=== SCIMILARITY PROTOCOL VALIDATION PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
