#!/usr/bin/env python3
"""Download CELLxGENE test h5ads for the out-of-box benchmark.

Default (dummy/smoke-test) mode downloads only the two smallest
SCimilarity-clean datasets:

  - Wilk (44,721 cells, DOI 10.1038/s41591-020-0944-y)
      collection a72afd53-ab92-4511-88da-252fb0e26b9a
      dataset    456e8b9b-f872-488b-871d-94534090a865
  - Lee (59,572 cells, DOI 10.1126/sciimmunol.abd1554)
      collection 4f889ffc-d4bc-4748-905b-8eb9db47a2ed
      dataset    b0a99b60-7480-4b5c-93c5-11020c36adb2

Why these two (and not the absolute two smallest)?
  Sorted PBMC_extended sizes: Dominguez_Conde 27,620 < Wilk 44,721 <
  Tabula_Sapiens 50,115 < Lee 59,572 < Li 60,084 < ...
  Per implementation plan §4 (overlap audit):
    - Tabula_Sapiens was used for SCimilarity training-data generation
      -> IN TRAINING, must exclude from a clean smoke test.
    - Dominguez_Conde is cited as SCimilarity ref 77 with role TBD
      (training vs atlas vs comparison unknown) -> exclude to stay clean.
    - Yoshida (422k) is confirmed IN TRAINING -> excluded anyway.
  Hence Wilk + Lee are the two smallest datasets with no known
  SCimilarity training/atlas flag. They are also both 10x-compatible
  (Wilk = Seq-Well, Lee = 10x 3' v3) and small enough for a fast
  Azimuth Pan-human smoke test.

Usage:
  python scripts/download_test_datasets.py --subset dummy    # Wilk + Lee only
  python scripts/download_test_datasets.py --subset fair14   # 14-dataset fair set
  python scripts/download_test_datasets.py --subset fair14 --force  # re-download
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import requests
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
BENCH_DIR = HERE.parent
DEFAULT_OUT_DIR = BENCH_DIR / "data" / "test17"

CELLXGENE_DATASETS_BASE = "https://datasets.cellxgene.cziscience.com"

# dataset_id -> metadata. cell counts from Table S2 / CELLxGENE.
# NOTE: CELLxGENE h5ad asset URLs use the *dataset_version_id*, not the
# dataset_id (stale dataset_id.h5ad links return 403). We therefore resolve
# the current asset URL via the Discover curation API at download time.
#
# FAIR-14 POLICY (2026-11-28): Yoshida (IN TRAINING), Tabula Sapiens
# (training-data generation) and Dominguez_Conde (ref-77 role TBD) are
# excluded from this benchmarking stage. The remaining 14 datasets are the
# fair comparison set. Two special cases:
#   - Ivanova: collection holds 5 datasets; 242c6e7f (189,902 cells) is the
#     closest to Table S2 (195,632); verified post-download via samples==45.
#   - Li: no standalone PBMC h5ad; PBMC cells are subsetted from the 270,855
#     multi-tissue h5ad (tissue == blood) into Li.h5ad (~60k cells).
DATASETS = {
    "Wilk": {
        "doi": "10.1038/s41591-020-0944-y",
        "cells": 44721,
        "collection_id": "a72afd53-ab92-4511-88da-252fb0e26b9a",
        "dataset_id": "456e8b9b-f872-488b-871d-94534090a865",
        "filename": "Wilk.h5ad",
        "scimilarity_flag": "absent (no train/atlas flag)",
    },
    "Lee": {
        "doi": "10.1126/sciimmunol.abd1554",
        "cells": 59572,
        "collection_id": "4f889ffc-d4bc-4748-905b-8eb9db47a2ed",
        "dataset_id": "de2c780c-1747-40bd-9ccf-9588ec186cee",
        "filename": "Lee.h5ad",
        "scimilarity_flag": "absent (no train/atlas flag)",
    },
    "Heimlich": {
        "doi": "10.1182/bloodadvances.2023011445",
        "cells": 66985,
        "collection_id": "0aab20b3-c30c-4606-bd2e-d20dae739c45",
        "dataset_id": "19e46756-9100-4e01-8b0e-23b557558a4c",
        "filename": "Heimlich.h5ad",
        "scimilarity_flag": "absent (no train/atlas flag)",
    },
    "Ahern": {
        "doi": "10.1016/j.cell.2022.01.012",
        "cells": 836148,
        "collection_id": "8f126edf-5405-4731-8374-b5ce11f53e82",
        "dataset_id": "ebc2e1ff-c8f9-466a-acf4-9d291afaf8b3",
        "filename": "Ahern.h5ad",
        "scimilarity_flag": "absent (no train/atlas flag)",
    },
    "Stephenson": {
        "doi": "10.1038/s41591-021-01329-2",
        "cells": 647366,
        "collection_id": "ddfad306-714d-4cc0-9985-d9072820c530",
        "dataset_id": "c7775e88-49bf-4ba2-a03b-93f00447c958",
        "filename": "Stephenson.h5ad",
        "scimilarity_flag": "absent (no train/atlas flag)",
    },
    "van_der_Wijst": {
        "doi": "10.1126/scitranslmed.abh2624",
        "cells": 600929,
        "collection_id": "7d7cabfd-1d1f-40af-96b7-26a0825a306d",
        "dataset_id": "01ad3cd7-3929-4654-84c0-6db05bd5fd59",
        "filename": "van_der_Wijst.h5ad",
        "scimilarity_flag": "absent (cited, NOT in core train table)",
    },
    "Ivanova": {
        "doi": "10.1016/j.isci.2023.108572",
        "cells": 195632,
        "collection_id": "ecb739c5-fe0d-4b48-81c6-217c4d64eec4",
        "dataset_id": "242c6e7f-9016-4048-af70-d631f5eea188",
        "filename": "Ivanova.h5ad",
        "scimilarity_flag": "absent (no train/atlas flag)",
        "note": "closest CELLxGENE split (189,902 cells); verify 45 samples post-download",
    },
    "Rodriguez_Ubreva": {
        "doi": "10.1038/s41467-022-29450-x",
        "cells": 95064,
        "collection_id": "bf325905-5e8e-42e3-933d-9a9053e9af80",
        "dataset_id": "3c75a463-6a87-4132-83a8-c3002624394d",
        "filename": "Rodriguez_Ubreva.h5ad",
        "scimilarity_flag": "absent (no train/atlas flag)",
        "note": "10x CITE-seq ActivatedPBMCs; use RNA modality only",
    },
    "Rabadam": {
        "doi": "10.1172/jci.insight.176963",
        "cells": 105827,
        "collection_id": "c672834e-c3e3-49cb-81a5-4c844be4a975",
        "dataset_id": "a199ca73-035d-44e2-9893-4c493151db21",
        "filename": "Rabadam.h5ad",
        "scimilarity_flag": "absent (no train/atlas flag)",
    },
    "Li": {
        "doi": "10.1016/j.ccell.2022.11.001",
        "cells": 60084,
        "collection_id": "f7cecffa-00b4-4560-a29a-8ad626b8ee08",
        "dataset_id": "5af90777-6760-4003-9dba-8f945fec6fdf",
        "filename": "Li.h5ad",
        "scimilarity_flag": "absent (no train/atlas flag)",
        "note": "blood subset of 270,855-cell multi-tissue h5ad (see subset_blood)",
        "subset_blood": True,
    },
    "Yazar": {
        "doi": "10.1126/science.abf304",
        "cells": 1248980,
        "collection_id": "dde06e0f-ab3b-46be-96a2-a8082383c4a1",
        "dataset_id": "3faad104-2ab8-4434-816d-474d8d2641db",
        "filename": "Yazar.h5ad",
        "scimilarity_flag": "absent (no train/atlas flag)",
    },
    "Kock": {
        "doi": "10.1016/j.cell.2025.02.017",
        "cells": 1058909,
        "collection_id": "ced320a1-29f3-47c1-a735-513c7084d508",
        "dataset_id": "b0e547f0-462b-4f81-b31b-5b0a5d96f537",
        "filename": "Kock.h5ad",
        "scimilarity_flag": "absent (no train/atlas flag)",
    },
    "Binvignat": {
        "doi": "10.1172/jci.insight.178499",
        "cells": 108717,
        "collection_id": "e1a9ca56-f2ee-435d-980a-4f49ab7a952b",
        "dataset_id": "d18736c3-6292-4379-919a-d6d973204c87",
        "filename": "Binvignat.h5ad",
        "scimilarity_flag": "absent (no train/atlas flag)",
    },
    "Perez": {
        "doi": "10.1126/science.abf1970",
        "cells": 1263676,
        "collection_id": "436154da-bcf1-4130-9c8b-120ff9a888f2",
        "dataset_id": "218acb0f-9f2f-4f76-b90b-15a4b7c7f629",
        "filename": "Perez.h5ad",
        "scimilarity_flag": "absent (no train/atlas flag)",
    },
}

DUMMY_SUBSET = ["Wilk", "Lee"]

# Fair-14 evaluation order: small → large (fail fast on small sets).
FAIR14_SUBSET = [
    "Wilk", "Lee", "Li", "Heimlich", "Rodriguez_Ubreva", "Rabadam",
    "Binvignat", "Ivanova", "van_der_Wijst", "Stephenson", "Ahern",
    "Kock", "Yazar", "Perez",
]

CURATION_API = "https://api.cellxgene.cziscience.com/curation/v1/collections"


def resolve_asset_url(collection_id: str, dataset_id: str) -> tuple[str, int, str]:
    """Resolve the current H5AD asset URL via the CELLxGENE Discover API.

    Returns (asset_url, filesize, dataset_version_id).
    """
    r = requests.get(f"{CURATION_API}/{collection_id}", timeout=120)
    r.raise_for_status()
    for ds in r.json().get("datasets", []):
        if ds.get("dataset_id") == dataset_id:
            for a in ds.get("assets", []):
                if a.get("filetype") == "H5AD" and a.get("url"):
                    return a["url"], int(a.get("filesize", 0)), ds.get("dataset_version_id", "")
    raise RuntimeError(f"No H5AD asset found for dataset {dataset_id} in collection {collection_id}")


def download_one(name: str, out_dir: Path, force: bool = False) -> Path:
    meta = DATASETS[name]
    out_path = out_dir / meta["filename"]
    if out_path.exists() and not force:
        print(f"[{name}] exists, skipping: {out_path} ({out_path.stat().st_size / 1e9:.2f} GB)")
        if meta.get("subset_blood"):
            verify_blood_subset(out_path, meta["cells"])
        return out_path
    url, filesize, version_id = resolve_asset_url(meta["collection_id"], meta["dataset_id"])
    out_dir.mkdir(parents=True, exist_ok=True)
    if meta.get("subset_blood"):
        tmp_path = out_dir / (meta["filename"] + ".full_tmp.h5ad")
        print(f"[{name}] downloading full multi-tissue h5ad {url}")
        print(f"  dataset_version_id={version_id}, filesize={filesize / 1e9:.2f} GB")
        print(f"  -> tmp {tmp_path} (blood subset saved to {out_path})")
        _fetch(url, tmp_path, name)
        subset_blood(tmp_path, out_path, meta["cells"])
        tmp_path.unlink(missing_ok=True)
        return out_path
    print(f"[{name}] downloading {url}")
    print(f"  dataset_version_id={version_id}, filesize={filesize / 1e9:.2f} GB")
    print(f"  -> {out_path}  (expected ~{meta['cells']:,} cells)")
    _fetch(url, out_path, name)
    print(f"[{name}] done: {out_path.stat().st_size / 1e9:.2f} GB")
    return out_path


def _fetch(url: str, out_path: Path, name: str) -> None:
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(out_path, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=name
        ) as bar:
            for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))


def subset_blood(full_path: Path, out_path: Path, expected: int) -> None:
    """Subset the Li multi-tissue h5ad to blood (PBMC) cells.

    Table S2 Li (60,084 cells, 12 samples/patients) = the peripheral-blood
    samples of the RCC study. Blood is identified via ``tissue`` /
    ``tissue_ontology_term_id`` (UBERON:0000178 blood).
    """
    import anndata as ad

    print(f"  subsetting blood cells from {full_path} ...")
    adata = ad.read_h5ad(full_path)
    n_full = adata.n_obs
    mask = None
    if "tissue_ontology_term_id" in adata.obs.columns:
        mask = adata.obs["tissue_ontology_term_id"].astype(str).str.contains(
            "UBERON:0000178", na=False
        )
    if mask is None or int(mask.sum()) == 0:
        if "tissue" in adata.obs.columns:
            mask = adata.obs["tissue"].astype(str).str.lower().isin(
                ["blood", "peripheral blood"]
            )
    if mask is None or int(mask.sum()) == 0:
        raise RuntimeError(
            "Could not identify blood cells in Li h5ad "
            f"(obs columns: {list(adata.obs.columns)[:20]})"
        )
    print(f"  tissue breakdown:\n{adata.obs['tissue'].value_counts().to_string()}")
    sub = adata[mask].copy()
    print(f"  blood subset: {sub.n_obs:,} / {n_full:,} cells (Table S2: {expected:,})")
    if abs(sub.n_obs - expected) / expected > 0.15:
        print(
            f"  WARNING: blood count differs >15% from Table S2 ({expected:,}); "
            "inspect before benchmarking."
        )
    sub.write_h5ad(out_path)
    print(f"  wrote {out_path} ({out_path.stat().st_size / 1e9:.2f} GB)")


def verify_blood_subset(path: Path, expected: int) -> None:
    try:
        import anndata as ad

        adata = ad.read_h5ad(path, backed="r")
        print(f"  Li.h5ad present: {adata.n_obs:,} cells (Table S2: {expected:,})")
    except ImportError:
        pass


def verify_h5ad(path: Path) -> None:
    """Lightweight sanity check: open with h5py/anndata, report obs/var."""
    try:
        import anndata as ad
    except ImportError:
        print("  (anndata not installed, skipping verification)")
        return
    adata = ad.read_h5ad(path, backed="r")
    print(f"  verified: n_obs={adata.n_obs:,}, n_vars={adata.n_vars:,}")
    print(f"  obs columns: {list(adata.obs.columns)[:12]}")
    has_gt = "cell_type_ontology_term_id" in adata.obs.columns
    has_sym = "feature_name" in (adata.var.columns if hasattr(adata.var, "columns") else [])
    print(f"  has cell_type_ontology_term_id: {has_gt}")
    print(f"  has var feature_name: {has_sym}")
    if not has_gt:
        print("  WARNING: missing GT column 'cell_type_ontology_term_id'", file=sys.stderr)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--subset",
        choices=["dummy", "fair14", "all"],
        default="dummy",
        help="dummy = Wilk+Lee smoke test; fair14 = 14-dataset benchmark set "
        "(excludes Yoshida/Tabula_Sapiens/Dominguez_Conde); "
        "all = fair14 (alias; full 17 out of scope at this stage).",
    )
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args(argv)

    names = (
        DUMMY_SUBSET
        if args.subset == "dummy"
        else FAIR14_SUBSET
    )
    print(f"Downloading subset={args.subset}: {names} -> {args.out_dir}")
    for name in names:
        path = download_one(name, args.out_dir, force=args.force)
        if not args.no_verify:
            verify_h5ad(path)
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
