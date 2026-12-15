#!/usr/bin/env python3
"""Plot cell- and vocabulary-level coverage for the Cytopus-v2 mappings."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
sys.path.insert(0, str(HERE))
import cytopus_mapping as cm  # noqa: E402

ARMS = [
    ("panhuman_azimuth", "Pan-human Azimuth", "panhuman_to_cytopus_v2.csv"),
    ("azimuth_pbmcref", "Azimuth PBMC", "azimuth_pbmc_to_cytopus_v2.csv"),
    ("celltypist_immune", "CellTypist Immune", "celltypist_to_cytopus_v2.csv"),
    ("scimilarity_native", "SCimilarity", "scimilarity_to_cytopus_v2.csv"),
]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=BENCH / "results_cytopus_v2")
    args = parser.parse_args(argv)
    results = args.results_dir
    out_dir = results / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)
    coverage = pd.read_csv(results / "mapping_coverage_summary.tsv", sep="\t").set_index("method")

    methods = [arm[0] for arm in ARMS]
    labels = [arm[1] for arm in ARMS]
    x = np.arange(len(methods))
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.8), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.23, top=0.74, wspace=0.28)

    ax = axes[0]
    categories = [
        ("Biologically mapped + evaluated", "pct_mapped_of_gt_eligible", "#2ca02c"),
        ("Out-of-domain → Blood", "pct_out_of_domain_of_gt_eligible", "#ffbf00"),
        ("Unmapped", "pct_unmapped_of_gt_eligible", "#d62728"),
        ("Model/QC excluded", "pct_model_qc_of_gt_eligible", "#7f7f7f"),
    ]
    bottom = np.zeros(len(methods))
    for label, column, color in categories:
        values = coverage.loc[methods, column].to_numpy(dtype=float)
        ax.bar(x, values, bottom=bottom, width=0.72, label=label, color=color, edgecolor="white", linewidth=0.4)
        bottom += values
    ax.set_ylim(0, 100)
    ax.set_ylabel("Ground-truth-eligible cells (%)")
    ax.set_title("A  Cell-level evaluation coverage", loc="left", fontsize=11)

    vocab_counts = []
    for method, _, filename in ARMS:
        frame = cm.read_csv(cm.MAP / filename)
        counts = frame.mapping_status.value_counts()
        vocab_counts.append(
            [
                int(counts.get("mapped", 0)),
                int(counts.get("out_of_domain", 0)),
                int(counts.get("unmapped", 0) + counts.get("unassigned", 0)),
            ]
        )
    values = np.asarray(vocab_counts, dtype=float)
    percentages = 100 * values / values.sum(axis=1, keepdims=True)
    ax = axes[1]
    bottom = np.zeros(len(methods))
    for i, (label, color) in enumerate(
        [("Mapped", "#2ca02c"), ("Out-of-domain → Blood", "#ffbf00"), ("Unmapped/unassigned", "#d62728")]
    ):
        ax.bar(x, percentages[:, i], bottom=bottom, width=0.72, label=label, color=color, edgecolor="white", linewidth=0.4)
        for j, value in enumerate(percentages[:, i]):
            if value >= 8:
                ax.text(j, bottom[j] + value / 2, f"{values[j, i]:.0f}", ha="center", va="center", fontsize=8)
        bottom += percentages[:, i]
    ax.set_ylim(0, 100)
    ax.set_ylabel("Native vocabulary labels (%)")
    ax.set_title("B  Full-vocabulary mapping status", loc="left", fontsize=11)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=22, ha="right")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dddddd", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
    fig.suptitle("Cytopus-v2 mapping audit (fair-11)", fontsize=13, y=0.98)
    fig.legend(
        handles=[
            Patch(facecolor="#2ca02c", label="Mapped / evaluated"),
            Patch(facecolor="#ffbf00", label="Out-of-domain → Blood"),
            Patch(facecolor="#d62728", label="Unmapped / unassigned"),
            Patch(facecolor="#7f7f7f", label="Model / QC excluded"),
        ],
        frameon=False,
        fontsize=9,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=4,
    )

    stem = out_dir / "fig03_cytopus_mapping_coverage"
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_name(stem.name + "_300dpi.png"), dpi=300)
    plt.close(fig)
    print(f"wrote {stem.with_suffix('.pdf')} + {stem.with_name(stem.name + '_300dpi.png')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
