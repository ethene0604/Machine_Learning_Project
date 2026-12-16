"""Black-and-white report figures generated only from saved source tables."""
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".cache/matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import FEATURES, FIGURES, METRICS, PROCESSED, read_csv

NAMES = ["Fresh", "Milk", "Grocery", "Frozen", "Cleaning\n& paper", "Deli"]
MARKERS = ["o", "^", "s", "D", "P", "X"]
INK = "#202020"


def canvas(rows, cols, size, **kwargs):
    return plt.subplots(rows, cols, figsize=size, layout="constrained", **kwargs)


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=.12,
                metadata={"Software": "Matplotlib"})
    plt.close(fig)


def spend():
    split = read_csv(PROCESSED / "split.csv")
    x = read_csv(PROCESSED / "spending.csv").set_index("row_id")
    train = x.loc[split.loc[split.fold > 0, "row_id"], FEATURES]
    fig, axes = canvas(1, 2, (10, 3.6))
    for ax, data, title, unit in zip(axes, [train, np.log1p(train)],
                                     ["Annual purchases", "Log-transformed purchases"],
                                     ["Amount (m.u.)", "ln(1 + amount in m.u.)"]):
        ax.boxplot(data.to_numpy(), tick_labels=NAMES, widths=.55, patch_artist=True,
                   boxprops={"facecolor": ".86"}, medianprops={"color": "black"},
                   flierprops={"markersize": 3, "alpha": .6})
        ax.set(title=title, ylabel=unit)
        ax.grid(axis="y", color=".9")
        ax.set_axisbelow(True)
    axes[0].yaxis.set_major_formatter("{x:,.0f}")
    save(fig, "F01_spend")


def clusters(scores):
    points = read_csv(METRICS / "display.csv")
    fig, axes = canvas(1, 3, (11, 4.7), sharex=True, sharey=True)
    for ax, row in zip(axes, scores.itertuples()):
        for label in range(row.k):
            part = points[points[row.model] == label]
            ax.scatter(part.PC1, part.PC2, s=29, edgecolors=INK,
                       facecolors="white" if label % 2 else INK, linewidths=.85,
                       marker=MARKERS[label], label=f"{label}  (n={len(part)})")
        ax.set(title=f"{row.model}   /   k = {row.k}", xlabel=f"PC1 ({points.evr1.iloc[0]:.1%})")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=3, frameon=False,
                  fontsize=8, handletextpad=.2, columnspacing=.75)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(color=".92")
        ax.set_axisbelow(True)
    axes[0].set_ylabel(f"PC2 ({points.evr2.iloc[0]:.1%})")
    save(fig, "F02_clusters")


def metrics(scores):
    fig, axes = canvas(1, 3, (10, 3.2))
    for ax, col, title in zip(axes, ["S", "CH", "DB"],
                              ["Silhouette  ↑", "Calinski–Harabasz  ↑", "Davies–Bouldin  ↓"]):
        ax.scatter(scores.model, scores[col], s=42, color=INK)
        for name, value in zip(scores.model, scores[col]):
            if np.isfinite(value):
                ax.annotate(f"{value:.3f}", (name, value), xytext=(0, 9),
                            textcoords="offset points", ha="center")
        ax.set_title(title)
        ax.margins(x=.24, y=.30)
        ax.grid(axis="y", color=".9")
        ax.set_axisbelow(True)
    save(fig, "F03_metrics")


def heatmap():
    table = read_csv(METRICS / "profiles.csv")
    values = table[[c + "_median" for c in FEATURES]]
    ranges = values.max() - values.min()
    shades = (values - values.min()) / ranges.replace(0, 1)
    shades.loc[table.n > 0, ranges == 0] = .5
    fig, ax = canvas(1, 1, (8.3, 1.25 + .45 * len(table)))
    ax.imshow(shades, cmap="Greys", vmin=-.1, vmax=1.15, aspect="auto")
    ax.set_xticks(range(6), NAMES)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(table)), [f"{r.model}   /   {r.cluster}     (n={r.n})"
                                     for r in table.itertuples()])
    ax.tick_params(length=0, pad=7)
    for i, row in enumerate(values.to_numpy()):
        if not table.n.iloc[i]:
            ax.text(2.5, i, "No samples", ha="center", va="center")
            continue
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:,.1f}".removesuffix(".0"), ha="center", va="center",
                    color="white" if shades.iloc[i, j] > .56 else INK)
    for i in np.flatnonzero(table.cluster == 0)[1:]:
        ax.axhline(i - .5, lw=2.5, color="white")
    ax.set_xlabel("Median annual purchases (m.u.)     /     Darker = higher within each column",
                  labelpad=10)
    save(fig, "F04_profiles")


def pca_pairs():
    e5 = read_csv(METRICS / "e5.csv")
    fig, ax = canvas(1, 1, (6.8, 3.7))
    for row in e5.itertuples():
        ax.plot([row.fold - .08, row.fold + .08], [row.S_6d, row.S], color=".5", lw=1.4)
    ax.scatter(e5.fold - .08, e5.S_6d, s=49, color=INK, label="6D input", zorder=3)
    ax.scatter(e5.fold + .08, e5.S, marker="s", s=47, edgecolor=INK,
               facecolor="white", label="2D PCA input", zorder=3)
    ax.set(xticks=e5.fold, xlabel="Validation fold", ylabel="Silhouette in 6D", xlim=(.5, 5.5))
    ax.grid(axis="y", color=".9")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=2, frameon=False)
    save(fig, "F08_pca")


def k_curve():
    table = read_csv(METRICS / "cv_summary.csv")
    table = table[table.model.str.startswith("km")].sort_values("k")
    fig, ax = canvas(1, 1, (6.8, 3.7))
    ax.errorbar(table.k, table.S_mean, yerr=table.S_std, color=INK, marker="o",
                capsize=5, label="5-fold mean ± population SD")
    valid = table[np.isfinite(table.S_mean)]
    if len(valid):
        best = valid.sort_values(["S_mean", "k"], ascending=[False, True]).iloc[0]
        ax.scatter([best.k], [best.S_mean], marker="s", facecolors="white",
                   edgecolors=INK, s=100, zorder=4, label=f"Selected k = {int(best.k)}")
    ax.set(xticks=table.k, xlabel="Number of clusters k", ylabel="Validation silhouette in 6D")
    ax.grid(axis="y", color=".9")
    ax.legend(frameon=False)
    save(fig, "F05_k")


def delta_pairs():
    table = read_csv(METRICS / "e3.csv")
    fig, axes = canvas(1, 3, (10, 3.5))
    titles = {"S": "Silhouette  ↑", "CH": "Calinski–Harabasz  ↑", "DB": "Davies–Bouldin  ↓"}
    for ax, row in zip(axes, table.itertuples()):
        ax.plot([0, 1], [row.before, row.after], color=".5", lw=1.3)
        ax.scatter([0], [row.before], color=INK, s=45, zorder=3)
        ax.scatter([1], [row.after], facecolors="white", edgecolors=INK, marker="s", s=45, zorder=3)
        for i, value in enumerate([row.before, row.after]):
            ax.annotate(f"{value:.4f}", (i, value), xytext=(0, 9),
                        textcoords="offset points", ha="center")
        ax.set(xticks=[0, 1], xticklabels=["km3 (k=3)", f"km_best (k={row.after_k})"],
               title=f"{titles[row.metric]}\nΔ (after − before) = {row.delta:+.4f}")
        ax.margins(x=.30, y=.40)
        ax.grid(axis="y", color=".9")
    save(fig, "F06_delta")


def init_pairs():
    table = read_csv(METRICS / "e4.csv")
    fig, ax = canvas(1, 1, (7.5, 4))
    for seed, group in table.groupby("seed"):
        pair = group.set_index("n_init")
        ax.plot([seed - .08, seed + .08], pair.loc[[1, 20], "ARI_reference"], color=".65", lw=1)
    for n_init, offset, marker, face in [(1, -.08, "o", INK), (20, .08, "s", "white")]:
        group = table[table.n_init == n_init]
        ax.scatter(group.seed + offset, group.ARI_reference, marker=marker, s=49,
                   facecolors=face, edgecolors=INK, label=f"n_init = {n_init}", zorder=3)
    ax.set(xticks=range(10), xlabel="Random seed (paired points offset ±0.08)",
           ylabel="ARI relative to seed 42 / n_init 20", xlim=(-.5, 9.5))
    ax.grid(axis="y", color=".9")
    ax.legend(frameon=False, loc="lower left")
    save(fig, "F07_init")


def render():
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlepad": 11,
                         "axes.titleweight": "bold", "axes.labelpad": 6})
    scores = read_csv(METRICS / "test.csv")
    spend()
    clusters(scores)
    metrics(scores)
    heatmap()
    k_curve()
    delta_pairs()
    init_pairs()
    pca_pairs()
