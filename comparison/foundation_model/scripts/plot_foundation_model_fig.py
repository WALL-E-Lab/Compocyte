#!/usr/bin/env python3
"""Foundation-model benchmark figures replicating Compocyte Fig. 4E panel e.

Two figures over the 11 unseen 10x PBMC datasets (fair-11):
  1. flat accuracy (single accuracy group)
  2. hierarchical metrics, grouped left-to-right as hF1, hP, hR
     (user-specified order; each paired with its correct sublabel)

Layout follows the demo panel ("pretrained model performance"): per-dataset
swarm dots per method dodged within each metric group, black mean +/- 95% CI
error bars, per-group Wilcoxon signed-rank brackets of every method versus
that metric's best rival (paired by dataset), "Score" y-axis, legend at right,
panel letter "e". Means/CIs reuse the exact bootstrap routine from
``evaluate_flat_and_hierarchical.compute_aggregate_metrics`` (2000 resamples,
seed 42). p-value style follows the demo: ``p<0.001``, ``p>0.05``, else
``p=0.xxx``.

Method levels (all ``subset=primary``):
  panhuman_azimuth/fine, azimuth_pbmcref/l2, celltypist_immune/low,
  scimilarity_native/native.

Outputs (PDF + 300 dpi PNG):
  results/figs/fig01_flat_accuracy.{pdf,_300dpi.png}
  results/figs/fig02_hierarchical_hF1_hP_hR.{pdf,_300dpi.png}

Usage:
    python scripts/plot_foundation_model_fig.py
    python scripts/plot_foundation_model_fig.py --out-dir results/figs
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import evaluate_flat_and_hierarchical as ev  # noqa: E402

BENCH = HERE.parent
DEFAULT_METRICS = BENCH / "results" / "metrics_per_dataset.tsv"
DEFAULT_OUT = BENCH / "results" / "figs"

FAIR11 = [
    "Lee", "Li", "Heimlich", "Rodriguez_Ubreva", "Rabadam", "Binvignat",
    "Ivanova", "van_der_Wijst", "Ahern", "Kock", "Yazar",
]

METHODS = [
    ("panhuman_azimuth", "fine", "Pan-human Azimuth", "#1f77b4"),
    ("azimuth_pbmcref", "l2", "Azimuth PBMC", "#e377c2"),
    ("celltypist_immune", "low", "CellTypist Immune", "#2ca02c"),
    ("scimilarity_native", "native", "SCimilarity", "#ff7f0e"),
]

# Metric groups: (column, code label, sublabel). Hierarchical order hF1, hP,
# hR is user-specified, each with its correct sublabel.
HIER_GROUPS = [
    ("hF1", "hF1", "hierarchical F1"),
    ("hP", "hP", "hierarchical precision"),
    ("hR", "hR", "hierarchical recall"),
]
FLAT_GROUPS = [
    ("flat_accuracy", "accuracy", "flat accuracy"),
]

# seaborn dodge geometry for 4 hues (total width 0.8).
OFFSETS = [-0.3, -0.1, 0.1, 0.3]

matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.linewidth": 1.0,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
})


def load_fair11(metrics_path: Path) -> pd.DataFrame:
    """Per-dataset primary rows for the 4 methods x fair-11 datasets."""
    frame = pd.read_csv(metrics_path, sep="\t")
    frame = frame[frame.subset == "primary"]
    rows = []
    for method, level, label, _ in METHODS:
        sub = frame[(frame.method == method) & (frame.level == level)]
        missing = [d for d in FAIR11 if d not in set(sub.dataset)]
        if missing:
            raise RuntimeError(f"{method}/{level}: missing fair-11 datasets {missing}")
        sub = sub[sub.dataset.isin(FAIR11)].copy()
        sub["method_label"] = label
        rows.append(sub)
    out = pd.concat(rows, ignore_index=True)
    out["dataset"] = pd.Categorical(out.dataset, categories=FAIR11, ordered=True)
    return out.sort_values(["method", "dataset"]).reset_index(drop=True)


def mean_ci(frame: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Mean +/- 95% CI via the shared bootstrap routine (same seed/resamples)."""
    with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False) as tmp:
        frame.to_csv(tmp.name, sep="\t", index=False)
        tmp_path = Path(tmp.name)
    try:
        parts = []
        for method, level, _, _ in METHODS:
            agg = ev.compute_aggregate_metrics(tmp_path, method, level, subset="primary")
            parts.append(agg[agg.metric == metric].copy())
    finally:
        tmp_path.unlink(missing_ok=True)
    return pd.concat(parts, ignore_index=True)


def wilcoxon_vs_best(values: dict[str, np.ndarray]) -> tuple[str, dict[str, float]]:
    """Two-sided paired Wilcoxon of every method vs the best-mean rival."""
    means = {m: float(np.mean(v)) for m, v in values.items()}
    best = max(means, key=means.get)
    pvals: dict[str, float] = {}
    for method, vals in values.items():
        if method == best:
            continue
        try:
            res = wilcoxon(values[best], vals, zero_method="wilcox",
                           alternative="two-sided")
            pvals[method] = float(res.pvalue)
        except ValueError:
            pvals[method] = float("nan")
    return best, pvals


def format_p(p: float) -> str:
    if np.isnan(p):
        return "p=n.a."
    if p < 0.001:
        return "p<0.001"
    if p >= 0.05:
        return "p>0.05"
    return f"p={p:.3f}"


def make_grouped_figure(frame: pd.DataFrame,
                        groups: list[tuple[str, str, str]],
                        ylim: tuple[float, float],
                        yticks: list[float],
                        bracket_ys: list[float],
                        code_label_y_data: float | None,
                        figsize: tuple[float, float],
                        out_stem: Path) -> None:
    """Swarm + mean/CI + per-group Wilcoxon brackets; save PDF + 300 dpi PNG."""
    order = [m for m, _, _, _ in METHODS]
    labels = {m: lab for m, _, lab, _ in METHODS}
    colors = {m: col for m, _, _, col in METHODS}
    group_cols = [g[0] for g in groups]

    plot_df = frame[["dataset", "method"] + group_cols].melt(
        id_vars=["dataset", "method"], var_name="metric", value_name="score")
    plot_df["metric"] = pd.Categorical(plot_df.metric, categories=group_cols, ordered=True)

    stats: dict[tuple[str, str], pd.Series] = {}
    for metric in group_cols:
        for _, row in mean_ci(frame, metric).iterrows():
            stats[(metric, row.method)] = row

    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(right=0.80, top=0.80, bottom=0.20)
    sns.swarmplot(data=plot_df, x="metric", y="score", hue="method",
                  order=group_cols, hue_order=order, palette=colors,
                  size=3.5, alpha=0.9, ax=ax, legend=False, zorder=2, dodge=True)
    for gi in range(len(groups)):
        for mi, method in enumerate(order):
            x = gi + OFFSETS[mi]
            row = stats[(group_cols[gi], method)]
            ax.errorbar(x, row["mean"],
                        yerr=[[row["mean"] - row["ci_95_lower"]],
                              [row["ci_95_upper"] - row["mean"]]],
                        color="black", ecolor="black", elinewidth=1.4,
                        capsize=5, capthick=1.4, marker="_", ms=12, mew=1.4, zorder=5)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_xlabel("")
    ax.set_ylabel("Score", fontsize=12)
    # Code labels above the axis line, sublabels below it (demo layout).
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([""] * len(groups))
    for gi, (_, code, sublabel) in enumerate(groups):
        if code_label_y_data is None:
            ax.text(gi, 0.015, code,
                    transform=matplotlib.transforms.blended_transform_factory(
                        ax.transData, ax.transAxes),
                    ha="center", va="bottom", fontsize=11)
        else:
            ax.text(gi, code_label_y_data, code,
                    ha="center", va="bottom", fontsize=11)
        ax.text(gi, -0.060, sublabel, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=10)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    # Brackets at fixed heights (demo style); k=0 nearest-to-best at bottom.
    for gi, (metric, _, _) in enumerate(groups):
        values = {m: frame.loc[frame.method == m, metric].to_numpy(dtype=float)
                  for m in order}
        best, pvals = wilcoxon_vs_best(values)
        others = [m for m in order if m != best]
        others.sort(key=lambda m: abs(order.index(m) - order.index(best)))
        for k, method in enumerate(others):
            yy = bracket_ys[k]
            x1, x2 = sorted([gi + OFFSETS[order.index(best)],
                             gi + OFFSETS[order.index(method)]])
            ax.plot([x1, x1, x2, x2], [yy - 0.004, yy, yy, yy - 0.004],
                    color="black", lw=1.0, clip_on=False)
            ax.text((x1 + x2) / 2, yy + 0.001, format_p(pvals[method]),
                    ha="center", va="bottom", fontsize=8.5, zorder=6,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.35, "alpha": 0.85})
        means_line = "  |  ".join(
            f"{labels[m]}: {stats[(metric, m)]['mean']:.3f} "
            f"[{stats[(metric, m)]['ci_95_lower']:.3f}-{stats[(metric, m)]['ci_95_upper']:.3f}]"
            for m in order)
        print(f"[{metric}] best={labels[best]}; {means_line}")
        for method, p in pvals.items():
            print(f"[{metric}] Wilcoxon {labels[best]} vs {labels[method]}: {format_p(p)}")

    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=colors[m], edgecolor="none", label=labels[m])
                       for m in order],
              frameon=False, fontsize=10, loc="center left",
              bbox_to_anchor=(1.02, 0.5))
    ax.text(-0.03, 1.06, "e", transform=ax.transAxes, fontsize=14, va="top", ha="right")
    ax.set_title("pretrained model performance", fontsize=13, pad=24)

    fig.savefig(out_stem.with_suffix(".pdf"), format="pdf")
    fig.savefig(out_stem.with_name(out_stem.name + "_300dpi.png"), format="png", dpi=300)
    plt.close(fig)
    print(f"wrote {out_stem.with_suffix('.pdf')} + {out_stem.with_name(out_stem.name + '_300dpi.png')}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    frame = load_fair11(args.metrics)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Preserve the original 0–0.8 layout where possible, but never clip a
    # dataset whose mapped accuracy exceeds 0.8 (e.g. Cytopus Azimuth/Yazar).
    flat_max = float(frame.flat_accuracy.max())
    flat_top = max(0.80, min(1.0, float(np.ceil((flat_max + 0.04) * 20) / 20)))
    flat_scale = flat_top / 0.80
    flat_ticks = np.arange(0.0, flat_top + 0.001, 0.2).tolist()
    make_grouped_figure(frame, FLAT_GROUPS, ylim=(0.0, flat_top),
                        yticks=flat_ticks,
                        bracket_ys=[0.665 * flat_scale, 0.693 * flat_scale, 0.721 * flat_scale],
                        code_label_y_data=flat_top - 0.025,
                        figsize=(10.6, 5.2), out_stem=args.out_dir / "fig01_flat_accuracy")
    make_grouped_figure(frame, HIER_GROUPS, ylim=(0.5, 1.0),
                        yticks=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                        bracket_ys=[0.960, 0.978, 0.996],
                        code_label_y_data=None,
                        figsize=(11.0, 5.4), out_stem=args.out_dir / "fig02_hierarchical_hF1_hP_hR")
    print("=== FIGURES COMPLETE ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
