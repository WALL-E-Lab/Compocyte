#!/usr/bin/env python3
"""Download, verify, and unpack the SCimilarity v1.1 foundation-model tarball.

Protocol reference: docs/pretrained_outofbox_benchmark_implementation.md §3.1
(model v1.1, Zenodo 10685499, ``model_v1.1.tar.gz``, 30.3 GB; API 0.4.1).

What this script does
---------------------
1. Checks free disk (archive 30.3 GB + extraction + headroom).
2. Downloads ``model_v1.1.tar.gz`` with resume/retry to ``models/scimilarity/``.
3. Verifies the official MD5 (``546251b7c435f3b1dbe38e2e420ad57f``) and records
   a local SHA-256.
4. Extracts atomically (temp dir + rename) and verifies the files the
   benchmark actually needs: ``encoder.ckpt``, ``gene_order.tsv``,
   ``layer_sizes.json``, ``label_ints.csv``,
   ``annotation/labelled_kNN.bin``, ``annotation/reference_labels.tsv``.
5. Coverage-gates the frozen crosswalk
   (``mappings/scsimilarity_clname_to_clid.csv``) against the live reference
   vocabulary from ``reference_labels.tsv`` -- no torch / no index load.
6. Writes ``models/scimilarity/PROVENANCE.yml``.

The 11.2 GB blood shard (Zenodo 10895214) is NOT needed for native bundled
annotation and is intentionally not downloaded here.

Usage:
    python scripts/prepare_scimilarity_model.py
    python scripts/prepare_scimilarity_model.py --check-only
    python scripts/prepare_scimilarity_model.py --force
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent

DEFAULT_MODELS_DIR = BENCH / "models" / "scimilarity"
DEFAULT_CROSSWALK = BENCH / "mappings" / "scsimilarity_clname_to_clid.csv"

ZENODO_API = "https://zenodo.org/api/records/10685499"
ARCHIVE_NAME = "model_v1.1.tar.gz"
ARCHIVE_SIZE = 30310810843  # bytes, from the Zenodo record
ARCHIVE_MD5 = "546251b7c435f3b1dbe38e2e420ad57f"
MODEL_DIRNAME = "model_v1.1"

REQUIRED_FILES = [
    "encoder.ckpt",
    "gene_order.tsv",
    "layer_sizes.json",
    "label_ints.csv",
    "annotation/labelled_kNN.bin",
    "annotation/reference_labels.tsv",
]

# Archive + extraction + validation headroom: 30.3 GB archive, an extracted
# tree of comparable size, plus temp/rename slack on a 99%-full filesystem.
REQUIRED_FREE_BYTES = 130 * 1024**3


def resolve_archive_url() -> str:
    """Resolve the tarball URL via the Zenodo API (pinned record)."""
    import requests

    r = requests.get(ZENODO_API, timeout=120)
    r.raise_for_status()
    for f in r.json().get("files", []):
        if f.get("key") == ARCHIVE_NAME:
            return f["links"]["self"]
    # Fallback to the stable records URL.
    return f"https://zenodo.org/records/10685499/files/{ARCHIVE_NAME}?download=1"


def check_disk(path: Path, archive_present: bool) -> None:
    path.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(path).free
    need = REQUIRED_FREE_BYTES
    if archive_present:
        need -= ARCHIVE_SIZE
    print(f"  disk free: {free / 1024**3:.1f} GiB (need ~{need / 1024**3:.0f} GiB headroom)")
    if free < need:
        raise RuntimeError(
            f"Insufficient disk under {path}: {free / 1024**3:.1f} GiB free, "
            f"need ~{need / 1024**3:.0f} GiB for the SCimilarity model. "
            "Free space before re-running."
        )


def download_archive(url: str, dest: Path) -> Path:
    """Stream-download with resume + retry; returns the final archive path."""
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".partial")
    target = partial if not dest.exists() else None
    if dest.exists() and dest.stat().st_size == ARCHIVE_SIZE:
        print(f"  archive present ({dest.stat().st_size / 1024**3:.1f} GiB); skipping download")
        return dest

    start = partial.stat().st_size if partial.exists() else 0
    if start:
        print(f"  resuming partial download at {start / 1024**3:.2f} GiB")
    headers = {"Range": f"bytes={start}-"} if start else {}
    for attempt in range(1, 4):
        try:
            with requests.get(url, stream=True, timeout=600, headers=headers) as r:
                if start and r.status_code == 416:
                    break  # already complete
                r.raise_for_status()
                total = ARCHIVE_SIZE
                mode = "ab" if start and r.status_code == 206 else "wb"
                done = start if mode == "ab" else 0
                t0 = time.time()
                with open(partial, mode) as fh:
                    for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        done += len(chunk)
                        if done % (1024 * 1024 * 1024) < 8 * 1024 * 1024:
                            el = time.time() - t0
                            print(f"    {done / 1024**3:.1f}/{total / 1024**3:.1f} GiB "
                                  f"({done / total:.0%}, {done / 1e6 / max(el, 1e-6):.0f} MB/s)")
            break
        except Exception as exc:  # noqa: BLE001
            print(f"  download attempt {attempt} failed: {exc}")
            if attempt == 3:
                raise
            time.sleep(10)
            start = partial.stat().st_size if partial.exists() else 0
            headers = {"Range": f"bytes={start}-"} if start else {}
    partial.rename(dest)
    return dest


def verify_md5(path: Path) -> None:
    print(f"  verifying MD5 ({ARCHIVE_MD5}) ...")
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(64 * 1024 * 1024), b""):
            h.update(chunk)
    got = h.hexdigest()
    print(f"  md5: {got}")
    if got != ARCHIVE_MD5:
        raise RuntimeError(f"MD5 mismatch for {path}: got {got}, expected {ARCHIVE_MD5}")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(64 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_atomically(archive: Path, model_dir: Path) -> Path:
    """Extract into a temp dir and atomically rename to <models>/model_v1.1."""
    dest = model_dir / MODEL_DIRNAME
    if dest.exists() and all((dest / f).exists() for f in REQUIRED_FILES):
        print(f"  extracted model present: {dest}; skipping extraction")
        return dest
    # Guard against path traversal in the tarball.
    with tarfile.open(archive, "r:gz") as tf:
        members = tf.getmembers()
        for m in members:
            p = (Path("/tmp") / m.name).resolve()
            if ".." in m.name.split("/"):
                raise RuntimeError(f"Unsafe tar member: {m.name}")
        tmp = Path(tempfile.mkdtemp(prefix="scimodel_", dir=str(model_dir)))
        print(f"  extracting {len(members)} members -> {tmp} ...")
        tf.extractall(tmp)
        # Normalise: tarball root may be model_v1.1/ or flat files.
        candidates = [tmp / MODEL_DIRNAME]
        if not candidates[0].exists():
            # Find the dir holding encoder.ckpt.
            found = [p.parent for p in tmp.rglob("encoder.ckpt")]
            if not found:
                raise RuntimeError("encoder.ckpt not found after extraction")
            candidates = [found[0]]
        src = candidates[0]
        if dest.exists():
            print(f"  removing stale {dest} ...")
            shutil.rmtree(dest)
        src.rename(dest)
        # Clean any other temp extraction debris.
        for child in tmp.iterdir():
            if child != dest and child.exists():
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
        try:
            tmp.rmdir()
        except OSError:
            pass
    missing = [f for f in REQUIRED_FILES if not (dest / f).exists()]
    if missing:
        raise RuntimeError(f"Extracted model missing files: {missing}")
    print(f"  model ready: {dest}")
    for f in REQUIRED_FILES:
        sz = (dest / f).stat().st_size
        print(f"    {f}: {sz / 1024**2:.1f} MiB")
    return dest


def coverage_gate(model_dir: Path, crosswalk: Path) -> None:
    """100%-coverage gate: live reference labels vs frozen crosswalk."""
    import pandas as pd

    ref_labels = model_dir / "annotation" / "reference_labels.tsv"
    live: set[str] = set()
    with open(ref_labels) as fh:
        for line in fh:
            tok = line.rstrip("\n").split("\t")
            if tok and tok[0]:
                live.add(tok[0].strip())
    print(f"  live bundled reference classes: {len(live)}")
    cw = pd.read_csv(crosswalk)
    have = set(cw["original_label"].astype(str).str.strip())
    gaps = sorted(live - have)
    print(f"  crosswalk rows: {len(cw)}; uncovered live labels: {len(gaps)}")
    if gaps:
        print("  [FAIL] live labels missing from crosswalk:")
        for g in gaps[:20]:
            print(f"    - {g}")
        raise RuntimeError(
            f"{len(gaps)} live SCimilarity labels lack crosswalk rows; "
            "curate mappings/scsimilarity_clname_to_clid.csv first."
        )
    n_unmapped = int((cw["cl_id"].isna() | (cw["cl_id"].astype(str) == "")).sum())
    print(f"  [OK] coverage gate passed ({n_unmapped} explicit unmapped rows)")


def write_provenance(model_dir: Path, archive: Path, sha256: str, url: str) -> Path:
    import datetime

    prov = model_dir / "PROVENANCE.yml"
    inv = "\n".join(f"  - {f}" for f in REQUIRED_FILES)
    prov.write_text(
        "scimilarity_native_model:\n"
        f"  version: v1.1\n"
        f"  zenodo_record: 10685499\n"
        f"  archive: {ARCHIVE_NAME}\n"
        f"  archive_bytes: {ARCHIVE_SIZE}\n"
        f"  archive_md5_official: {ARCHIVE_MD5}\n"
        f"  archive_sha256_local: {sha256}\n"
        f"  download_url: {url}\n"
        f"  download_date: {datetime.date.today().isoformat()}\n"
        f"  api_pin: scimilarity==0.4.1\n"
        f"  model_dir: {MODEL_DIRNAME}\n"
        "  required_files:\n"
        f"{inv}\n"
    )
    print(f"  provenance -> {prov}")
    return prov


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    ap.add_argument("--crosswalk", type=Path, default=DEFAULT_CROSSWALK)
    ap.add_argument("--check-only", action="store_true",
                    help="Verify an existing download/extraction; do not download.")
    ap.add_argument("--force", action="store_true",
                    help="Re-download even if the archive exists.")
    args = ap.parse_args(argv)

    archive = args.models_dir / ARCHIVE_NAME
    print("=== SCimilarity v1.1 model preparation ===")
    print(f"  models dir: {args.models_dir}")
    check_disk(args.models_dir, archive_present=archive.exists())

    if args.check_only:
        if not archive.exists():
            print(f"[FAIL] archive missing: {archive}", file=sys.stderr)
            return 2
        verify_md5(archive)
        dest = args.models_dir / MODEL_DIRNAME
        missing = [f for f in REQUIRED_FILES if not (dest / f).exists()]
        if missing:
            print(f"[FAIL] extracted model missing: {missing}", file=sys.stderr)
            return 2
        coverage_gate(dest, args.crosswalk)
        print("=== CHECK-ONLY PASSED ===")
        return 0

    url = resolve_archive_url()
    print(f"  archive URL: {url}")
    if args.force and archive.exists():
        archive.unlink()
    download_archive(url, archive)
    verify_md5(archive)
    sha = sha256_of(archive)
    print(f"  sha256: {sha}")
    dest = extract_atomically(archive, args.models_dir)
    coverage_gate(dest, args.crosswalk)
    write_provenance(args.models_dir, archive, sha, url)
    print("=== MODEL PREPARATION COMPLETE ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
