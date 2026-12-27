"""Visualization plots for Task 03 color histogram and Bhattacharyya analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sspiano.color.bhattacharyya import bhattacharyya_distance


def plot_histogram_examples(
    brand_to_hist: Dict[str, np.ndarray],
    brands: Sequence[str],
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
) -> None:
    """Plot mean 2D histograms (H-S or S-V) for each of the six brands."""
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    axes_flat = axes.flatten()
    for idx, brand in enumerate(brands):
        ax = axes_flat[idx]
        hist = brand_to_hist.get(brand)
        if hist is None:
            ax.axis("off")
            continue
        # Transpose so x-axis matches second dimension (S or V) and y-axis matches first (H or S)
        im = ax.imshow(hist.T, origin="lower", aspect="auto", cmap="inferno")
        ax.set_title(brand, fontsize=10)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(title, fontsize=12, y=0.99)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_distance_heatmap(
    inter_df: pd.DataFrame,
    intra_df: pd.DataFrame,
    brands: Sequence[str],
    title: str,
    output_path: Path,
) -> None:
    """Plot a 6x6 symmetric Bhattacharyya distance heatmap (diagonal = intra-class mean)."""
    n = len(brands)
    mat = np.zeros((n, n), dtype=np.float64)
    idx_map = {b: i for i, b in enumerate(brands)}

    for _, row in intra_df.iterrows():
        b = str(row["brand"])
        if b in idx_map and pd.notna(row["mean_distance"]):
            i = idx_map[b]
            mat[i, i] = float(row["mean_distance"])

    for _, row in inter_df.iterrows():
        ba = str(row["brand_a"])
        bb = str(row["brand_b"])
        if ba in idx_map and bb in idx_map and pd.notna(row["mean_distance"]):
            i, j = idx_map[ba], idx_map[bb]
            val = float(row["mean_distance"])
            mat[i, j] = val
            mat[j, i] = val

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(mat, cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(brands, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(brands, fontsize=9)
    for i in range(n):
        for j in range(n):
            ax.text(
                j,
                i,
                f"{mat[i, j]:.3f}",
                ha="center",
                va="center",
                color="white" if mat[i, j] < 0.6 else "black",
                fontsize=8,
            )
    fig.colorbar(im, ax=ax, label="Mean Bhattacharyya Distance")
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_intra_vs_inter_distribution(
    samples: Sequence[dict],
    hist_key: str,
    brands: Sequence[str],
    title: str,
    output_path: Path,
) -> None:
    """Plot overlapping histograms of intra-class vs. inter-class Bhattacharyya distances."""
    intra_vals: List[float] = []
    inter_vals: List[float] = []
    n = len(samples)
    for i in range(n):
        for j in range(i + 1, n):
            d = bhattacharyya_distance(samples[i][hist_key], samples[j][hist_key])
            if samples[i]["brand"] == samples[j]["brand"]:
                intra_vals.append(d)
            else:
                inter_vals.append(d)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bins = np.linspace(0.0, 1.0, 26)
    if intra_vals:
        ax.hist(
            intra_vals,
            bins=bins,
            density=True,
            alpha=0.55,
            label=f"Intra-class (n={len(intra_vals)}, mean={np.mean(intra_vals):.3f})",
            color="#2b8cbe",
        )
    if inter_vals:
        ax.hist(
            inter_vals,
            bins=bins,
            density=True,
            alpha=0.55,
            label=f"Inter-class (n={len(inter_vals)}, mean={np.mean(inter_vals):.3f})",
            color="#e34a33",
        )
    ax.set_xlabel("Bhattacharyya Distance")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_hs_vs_sv_comparison(
    summary_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot bar comparison of Intra-class vs Inter-class mean distances for H-S and S-V."""
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [f"{r['data_group']}\n({r['hist_mode']})" for _, r in summary_df.iterrows()]
    x = np.arange(len(labels))
    width = 0.35

    ax.bar(x - width / 2, summary_df["intra_mean"], width, label="Intra-class Mean", color="#2b8cbe")
    ax.bar(x + width / 2, summary_df["inter_mean"], width, label="Inter-class Mean", color="#e34a33")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Mean Bhattacharyya Distance")
    ax.set_ylim(0, 1.05)
    ax.set_title("H-S vs S-V Color Separation Across Data Groups")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
