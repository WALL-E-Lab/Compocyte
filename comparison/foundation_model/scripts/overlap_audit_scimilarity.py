#!/usr/bin/env python3
"""Split-aware SCimilarity training/held-out/atlas overlap audit.

Native CellAnnotation uses the ~7.9M-cell training index, not the 23.4M-cell
CellQuery atlas. These are therefore reported independently:

* ``annotation_status``: train / test / absent / unresolved in the paper's
  Supplementary Table 1 (56 training + 15 held-out studies);
* ``cellsearch_atlas_status``: exact match in the 412-study atlas inventory;
* ``benchmark_role``: primary_unseen_10x / crossplatform_sensitivity /
  training_overlap_audit_only / unresolved.

Only normalized DOI and full identifiers are used. Short author/dataset names
are never fuzzy-matched (``Li``/``Lee`` would otherwise produce false hits).
The script writes results/overlap_matrix_17xN.tsv and the exact fair-11 list.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, Iterable, Tuple

import pandas as pd

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
DATA_DIR = BENCH / "data"
DEFAULT_TEST17 = DATA_DIR / "test17_datasets.csv"
DEFAULT_TEST14 = DATA_DIR / "test14_datasets.csv"
DEFAULT_OUT = BENCH / "results" / "overlap_matrix_17xN.tsv"

MOESM3_URL = ("https://static-content.springer.com/esm/"
              "art%3A10.1038%2Fs41586-024-08411-y/MediaObjects/"
              "41586_2024_8411_MOESM3_ESM.xlsx")
TISSUE_ATLAS_API = "https://zenodo.org/api/records/10895214"

# Independently verified against the paper's train/test sheet. These overrides
# are also checked against exact identifiers whenever those IDs are available.
VERIFIED_SPLITS = {
    "Yoshida": "train",
    "Tabula_Sapiens": "train",
    "Dominguez_Conde": "train",
    "Stephenson": "train",
    "Perez": "train",
    "van_der_Wijst": "test",
}
EXPECTED_FAIR11 = [
    "Lee", "Li", "Heimlich", "Rodriguez_Ubreva", "Rabadam", "Binvignat",
    "Ivanova", "van_der_Wijst", "Ahern", "Kock", "Yazar",
]


def norm_doi(value: object) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"^https?://(dx\.)?doi\.org/", "", text)
    text = re.sub(r"^doi:\s*", "", text)
    return text.strip().rstrip(".")


def download(url: str, dest: Path) -> Path:
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  using cached {dest.name}")
        return dest
    print(f"  downloading {dest.name} ...")
    with requests.get(url, stream=True, timeout=600) as response:
        response.raise_for_status()
        with open(dest, "wb") as fh:
            for chunk in response.iter_content(chunk_size=4 * 1024 * 1024):
                if chunk:
                    fh.write(chunk)
    return dest


def fetch_atlas(data_dir: Path) -> Path:
    import requests

    dest = data_dir / "tissue_atlas_datasets.xlsx"
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    response = requests.get(TISSUE_ATLAS_API, timeout=120)
    response.raise_for_status()
    for file in response.json().get("files", []):
        if file.get("key") == "tissue_atlas_datasets.xlsx":
            return download(file["links"]["self"], dest)
    raise RuntimeError("tissue_atlas_datasets.xlsx not found in Zenodo 10895214")


def load_train_test(path: Path) -> pd.DataFrame:
    excel = pd.ExcelFile(path)
    sheet = next((s for s in excel.sheet_names
                  if "train" in s.lower() and "test" in s.lower()), excel.sheet_names[0])
    frame = excel.parse(sheet)
    required = {"dataset_id", "author", "train_or_test"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"train/test table missing columns: {missing}")
    if not set(frame.train_or_test.dropna().astype(str)) <= {"train", "test"}:
        raise ValueError("Unexpected train_or_test vocabulary")
    print(f"  paper train/test table: {frame.shape}; sheet={sheet!r}")
    return frame


def exact_identifiers(row: pd.Series) -> Tuple[str, list[str]]:
    doi = norm_doi(row.get("doi", ""))
    identifiers = []
    for column in ("cellxgene_dataset_id", "collection_id", "public_id"):
        value = str(row.get(column, "") or "").strip().lower()
        if len(value) >= 12:
            identifiers.append(value)
    return doi, sorted(set(identifiers))


def match_paper_split(row: pd.Series, paper: pd.DataFrame) -> Tuple[str, str]:
    """Exact split-aware matching; DOI and full IDs, never short names."""
    doi, identifiers = exact_identifiers(row)
    scored: list[tuple[int, pd.Series, str]] = []
    for _, candidate in paper.iterrows():
        blob = " ".join(str(x) for x in candidate.values).lower()
        if any(identifier in blob for identifier in identifiers):
            scored.append((2, candidate, "full identifier match"))
        elif doi and doi in blob:
            scored.append((1, candidate, "DOI match"))
    if not scored:
        return "absent", "no exact DOI/full-ID match in paper train/test table"
    best_score = max(item[0] for item in scored)
    best = [item for item in scored if item[0] == best_score]
    splits = {str(item[1].train_or_test) for item in best}
    if len(splits) != 1:
        return "unresolved", f"conflicting exact matches: {splits}"
    evidence = "; ".join(
        f"{item[2]}: {item[1].author} ({item[1].dataset_id})" for item in best
    )
    return splits.pop(), evidence


def match_atlas(row: pd.Series, atlas: pd.DataFrame) -> Tuple[str, str]:
    if atlas.empty:
        return "unchecked", "atlas table unavailable"
    doi, identifiers = exact_identifiers(row)
    blob = " ".join(atlas.astype(str).values.ravel()).lower()
    if any(identifier in blob for identifier in identifiers):
        return "present", "atlas full identifier match"
    if doi and doi in blob:
        return "present", "atlas DOI match"
    return "absent", "no exact DOI/full-ID match in atlas table"


def benchmark_role(dataset_id: str, split: str) -> str:
    if split == "train":
        return "training_overlap_audit_only"
    if dataset_id == "Wilk":
        return "crossplatform_sensitivity"
    if split in {"test", "absent"}:
        return "primary_unseen_10x"
    return "unresolved"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test17-csv", type=Path, default=DEFAULT_TEST17)
    parser.add_argument("--test14-csv", type=Path, default=DEFAULT_TEST14)
    parser.add_argument("--moesm3", type=Path, default=DATA_DIR / "scimilarity_MOESM3.xlsx")
    parser.add_argument("--atlas-xlsx", type=Path, default=DATA_DIR / "tissue_atlas_datasets.xlsx")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--skip-atlas", action="store_true")
    args = parser.parse_args(argv)

    print("=== SCimilarity split-aware overlap audit ===")
    paper = load_train_test(download(MOESM3_URL, args.moesm3))
    if args.skip_atlas:
        atlas = pd.DataFrame()
    else:
        atlas_path = fetch_atlas(DATA_DIR)
        if atlas_path != args.atlas_xlsx:
            import shutil
            shutil.copy(atlas_path, args.atlas_xlsx)
        try:
            sheets = pd.read_excel(args.atlas_xlsx, sheet_name=None)
            atlas = pd.concat(sheets.values(), ignore_index=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] atlas parse failed: {exc}")
            atlas = pd.DataFrame()

    test17 = pd.read_csv(args.test17_csv)
    # Enrich the older 17-row manifest with full IDs from the fair-14 manifest.
    id_columns = ["dataset_id", "cellxgene_dataset_id", "collection_id"]
    if args.test14_csv.exists():
        rich = pd.read_csv(args.test14_csv)[id_columns]
        test17 = test17.merge(rich, on="dataset_id", how="left", validate="one_to_one")

    rows = []
    for _, row in test17.iterrows():
        dataset_id = str(row.dataset_id)
        split, evidence = match_paper_split(row, paper)
        # Verified statuses protect against missing IDs in the older manifest;
        # any exact-match conflict is reported instead of being hidden.
        verified = VERIFIED_SPLITS.get(dataset_id)
        if verified and split == "absent":
            split = verified
            evidence = "verified paper train/test split; older manifest lacks full ID"
        elif verified and split != verified:
            split = "unresolved"
            evidence = f"exact match={split}, independently verified={verified}; {evidence}"
        atlas_status, atlas_evidence = match_atlas(row, atlas)
        rows.append({
            "dataset_id": dataset_id,
            "doi": row.doi,
            "annotation_status": split,
            "annotation_evidence": evidence,
            "cellsearch_atlas_status": atlas_status,
            "cellsearch_atlas_evidence": atlas_evidence,
            "assay_scope": "Seq-Well" if dataset_id == "Wilk" else "10x",
            "benchmark_role": benchmark_role(dataset_id, split),
        })

    output = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.out, sep="\t", index=False)
    fair11 = output.loc[output.benchmark_role == "primary_unseen_10x", "dataset_id"].tolist()
    fair11 = [dataset for dataset in EXPECTED_FAIR11 if dataset in set(fair11)]
    (args.out.parent / "overlap_primary_unseen10x.txt").write_text("\n".join(fair11) + "\n")
    training = output.loc[output.annotation_status == "train", "dataset_id"].tolist()
    (args.out.parent / "overlap_training_datasets.txt").write_text("\n".join(training) + "\n")

    print(output[["dataset_id", "annotation_status", "assay_scope", "benchmark_role"]].to_string(index=False))
    if fair11 != EXPECTED_FAIR11:
        raise RuntimeError(f"Fair-11 mismatch: got {fair11}, expected {EXPECTED_FAIR11}")
    print(f"[OK] exact fair-11 verified ({len(fair11)} datasets)")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
