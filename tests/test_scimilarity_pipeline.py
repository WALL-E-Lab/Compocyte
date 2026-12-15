"""Lightweight contract tests for the SCimilarity fair-11 benchmark."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

BENCH = Path(__file__).resolve().parents[1] / "comparison" / "foundation_model"
sys.path.insert(0, str(BENCH / "scripts"))

import scimilarity_pipeline as pl  # noqa: E402


EXPECTED_FAIR11 = [
    "Lee", "Li", "Heimlich", "Rodriguez_Ubreva", "Rabadam", "Binvignat",
    "Ivanova", "van_der_Wijst", "Ahern", "Kock", "Yazar",
]


def test_fair11_manifest_exact_and_ordered():
    manifest = pl.load_manifest(BENCH / "data" / "test11_datasets.csv")
    assert manifest.dataset_id.tolist() == EXPECTED_FAIR11
    assert len(manifest) == 11
    assert not {"Wilk", "Stephenson", "Perez"} & set(manifest.dataset_id)
    assert "van_der_Wijst" in set(manifest.dataset_id)
    for row in manifest.itertuples(index=False):
        assert (BENCH / "data" / "test17" / row.h5ad_path).exists()


def test_stratification_preserves_other_methods_14_but_flags_roles():
    frame = pd.read_csv(BENCH / "data" / "test14_scimilarity_stratification.csv")
    assert len(frame) == 14
    roles = frame.set_index("dataset_id").benchmark_role.to_dict()
    assert roles["Stephenson"] == "training_overlap_audit_only"
    assert roles["Perez"] == "training_overlap_audit_only"
    assert roles["Wilk"] == "crossplatform_sensitivity"
    assert roles["van_der_Wijst"] == "primary_unseen_10x"
    primary = [x for x in EXPECTED_FAIR11 if roles[x] == "primary_unseen_10x"]
    assert primary == EXPECTED_FAIR11


def test_crosswalk_all_reference_labels_and_unmapped_policy():
    crosswalk = pl.load_scimilarity_crosswalk()
    assert len(crosswalk["__exact__"]) == 203
    assert pl.lookup_cl(crosswalk, "B cell") == ("CL:0000236", "ok")
    assert pl.lookup_cl(crosswalk, "animal cell") == (None, "unmapped")
    assert pl.lookup_cl(crosswalk, "native cell") == (None, "unmapped")
    assert pl.lookup_cl(crosswalk, "not-a-real-label") == (None, "unmapped")


def test_real_raw_count_block_has_expected_shape_and_symbols():
    path = BENCH / "data" / "test17" / "Lee.h5ad"
    counts, symbols, barcodes = pl.read_counts_block(path, 0, 16)
    assert counts.shape == (16, len(symbols))
    assert len(barcodes) == 16
    assert counts.nnz > 0
    assert np.all(counts.data >= 0)
    assert np.allclose(counts.data, np.rint(counts.data))


def test_default_constants_match_official_api_and_tutorial():
    assert pl.BUFFER_SIZE_DEFAULT == 10000
    assert pl.K_DEFAULT == 50
    assert pl.EF_DEFAULT == 100
    assert pl.LOWCONF_MIN_DIST == 0.05
    assert np.isclose(pl.PAPER_OUTLIER_MAX_DIST, 1 / 33)
