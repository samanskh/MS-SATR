"""Render the fixed MiniImageNet episode exported by the Experiment 01 runner."""

import json
from textwrap import fill

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import numpy as np


def save_prototype_movement(queries, anchors, prototypes, query_classes, class_names, output, metadata):
    """Fit PCA to the query features and project both sets of prototypes on the same axes."""
    queries = queries.astype(np.float64)
    center = queries.mean(axis=0)
    centered = queries - center
    _, singular_values, axes = np.linalg.svd(centered, full_matrices=False)
    components = axes[:2].T
    explained = singular_values[:2] ** 2 / np.sum(singular_values**2)
    query_xy = centered @ components
    anchor_xy = (anchors - center) @ components
    prototype_xy = (prototypes - center) @ components

    plt.rcParams.update({
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(4.65, 3.55))
    fig.subplots_adjust(left=0.15, right=0.97, bottom=0.34, top=0.84)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_axisbelow(True)
    ax.grid(color="#E5E7EB", linewidth=0.6)
    ax.margins(0.13)

    colors = ("#0072B2", "#B65416", "#008667", "#8A4F93", "#876600")
    class_handles = []
    for index, (name, color) in enumerate(zip(class_names, colors)):
        points = query_xy[query_classes == index]
        ax.scatter(*points.T, s=14, color=color, alpha=0.55, linewidths=0, zorder=2)
        start, end = anchor_xy[index], prototype_xy[index]
        ax.add_patch(FancyArrowPatch(
            start, end, arrowstyle="-|>", color=color, linewidth=1.05,
            mutation_scale=10, shrinkA=4, shrinkB=4, zorder=3,
        ))
        ax.scatter(*start, s=40, marker="D", facecolor="white", edgecolor=color,
                   linewidths=1.15, zorder=4)
        ax.scatter(*end, s=34, marker="D", facecolor=color, edgecolor="white",
                   linewidths=0.55, zorder=5)
        class_handles.append(Line2D(
            [], [], marker="o", linestyle="none", color=color, markersize=4,
            label=fill(name.replace("_", " "), width=20, break_long_words=False),
        ))

    ax.set_xlabel(f"PC 1 ({explained[0]:.1%})")
    ax.set_ylabel(f"PC 2 ({explained[1]:.1%})")
    marker_handles = [
        Line2D([], [], marker="o", linestyle="none", color="#435361",
               markersize=3.5, label="Query"),
        Line2D([], [], marker="D", linestyle="none", markerfacecolor="white",
               color="#435361", markersize=5, label="Semantic anchor"),
        Line2D([], [], marker="D", linestyle="none", color="#435361",
               markersize=5, label="Refined prototype"),
    ]
    fig.legend(handles=marker_handles, loc="upper center", ncol=3, frameon=False,
               fontsize=8, columnspacing=1.0, handletextpad=0.4)
    fig.legend(handles=class_handles, loc="lower center", ncol=3, frameon=False,
               fontsize=8, columnspacing=0.8, handletextpad=0.35)

    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "satr-prototype-movement.pdf", bbox_inches="tight")
    fig.savefig(output / "satr-prototype-movement.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    metadata = {
        **metadata,
        "pca_query_variance_ratio": explained.tolist(),
        "prototype_displacement_in_original_space": np.linalg.norm(prototypes - anchors, axis=1).tolist(),
    }
    (output / "episode.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
