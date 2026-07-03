"""Publication-quality figures for segregation simulation outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from segregation_sim.models import EMPTY, SegregationModel, SimulationHistory

# Accessible, print-friendly palette
GROUP_CMAP = ListedColormap(["#4C78A8", "#F58518", "#FFFFFF"])
RENT_CMAP = "viridis"
SCHOOL_CMAP = "cividis"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)


def plot_city_map(
    model: SegregationModel,
    output_path: Path,
    title: str | None = None,
) -> None:
    """Spatial map of group composition."""
    display = model.group_grid.copy().astype(float)
    display[display == EMPTY] = 2.0

    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    im = ax.imshow(display, cmap=GROUP_CMAP, vmin=0, vmax=2, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title or model.name.replace("_", " ").title())
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, ticks=[0.25, 0.75, 1.75])
    cbar.ax.set_yticklabels(["Group A", "Group B", "Vacant"])
    fig.savefig(output_path)
    plt.close(fig)


def plot_rent_surface(model: SegregationModel, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    im = ax.imshow(model.rent_grid, cmap=RENT_CMAP, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Rent surface")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Rent index")
    fig.savefig(output_path)
    plt.close(fig)


def plot_time_series(history: SimulationHistory, output_path: Path, title: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6.5))

    axes[0, 0].plot(history.steps, history.dissimilarity, color="#4C78A8", lw=2)
    axes[0, 0].set_xlabel("Step")
    axes[0, 0].set_ylabel("Dissimilarity index $D$")
    axes[0, 0].set_ylim(0, 1)

    axes[0, 1].plot(history.steps, history.entropy, color="#54A24B", lw=2)
    axes[0, 1].set_xlabel("Step")
    axes[0, 1].set_ylabel("Entropy index $H$")
    axes[0, 1].set_ylim(0, 1)

    axes[1, 0].plot(
        history.steps,
        history.isolation_group0,
        label="Group A",
        color="#4C78A8",
        lw=2,
    )
    axes[1, 0].plot(
        history.steps,
        history.isolation_group1,
        label="Group B",
        color="#F58518",
        lw=2,
    )
    axes[1, 0].set_xlabel("Step")
    axes[1, 0].set_ylabel("Isolation index $P^*$")
    axes[1, 0].legend(frameon=False)
    axes[1, 0].set_ylim(0, 1)

    axes[1, 1].plot(history.steps, history.avg_satisfaction, color="#B279A2", lw=2)
    axes[1, 1].set_xlabel("Step")
    axes[1, 1].set_ylabel("Mean satisfaction")
    axes[1, 1].set_ylim(0, 1)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_tolerance_sweep(df: pd.DataFrame, output_path: Path) -> None:
    """Threshold sensitivity figure for Schelling-style models."""
    summary = (
        df.groupby("tolerance")["dissimilarity"]
        .agg(["mean", "std"])
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.errorbar(
        summary["tolerance"],
        summary["mean"],
        yerr=summary["std"],
        fmt="o-",
        color="#2C5F7A",
        ecolor="#8EB4C8",
        capsize=3,
        lw=1.8,
        markersize=5,
        markerfacecolor="white",
        markeredgewidth=1.5,
    )
    ax.axvline(0.5, color="#666666", ls="--", lw=1, label=r"$\tau=0.5$: accept even split")
    ax.axhline(0.6, color="#B85450", ls=":", lw=1, alpha=0.7, label="Often-cited high $D$ (0.6)")
    ax.set_xlabel(r"Tolerance threshold $\tau$")
    ax.set_ylabel("Final dissimilarity index $D$")
    ax.set_title("Mild preferences and emergent segregation")
    ax.set_xlim(0, 0.55)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    fig.savefig(output_path)
    plt.close(fig)


def plot_model_comparison(df: pd.DataFrame, output_path: Path) -> None:
    metrics = ["dissimilarity", "entropy", "gini_income", "poverty_concentration"]
    labels = [
        "Dissimilarity $D$",
        "Entropy $E$",
        "Income Gini",
        "Poverty concentration",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.0))
    axes = axes.ravel()

    for ax, metric, label in zip(axes, metrics, labels):
        grouped = df.groupby("model")[metric].mean().reset_index()
        x = np.arange(len(grouped))
        ax.bar(
            x,
            grouped[metric],
            color="#4E79A7",
            edgecolor="#2F4F4F",
            linewidth=0.6,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(
            [m.replace("_", "\n") for m in grouped["model"]],
            rotation=0,
            fontsize=8,
        )
        ax.set_ylabel(label)
        ymax = grouped[metric].max()
        ax.set_ylim(0, max(1.0, ymax * 1.15) if metric != "gini_income" else max(0.45, ymax * 1.15))

    fig.suptitle("Model comparison across mechanisms (seed 42)")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_policy_comparison(df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    grouped = (
        df.groupby("policy")[["dissimilarity", "entropy", "poverty_concentration"]]
        .mean()
        .reset_index()
    )
    x = np.arange(len(grouped))
    width = 0.25
    ax.bar(x - width, grouped["dissimilarity"], width, label="Dissimilarity", color="#4C78A8")
    ax.bar(x, grouped["entropy"], width, label="Entropy", color="#54A24B")
    ax.bar(
        x + width,
        grouped["poverty_concentration"],
        width,
        label="Poverty concentration",
        color="#F58518",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(grouped["policy"].str.replace("_", " "))
    ax.set_ylabel("Index value")
    ax.set_title("Policy interventions in the housing-price model")
    ax.legend(frameon=False)
    ax.set_ylim(0, 1)
    fig.savefig(output_path)
    plt.close(fig)


def plot_phase_diagram(
    tolerance_grid: np.ndarray,
    empty_grid: np.ndarray,
    metric_grid: np.ndarray,
    output_path: Path,
) -> None:
    """Two-parameter phase diagram (tolerance x vacancy)."""
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    im = ax.imshow(
        metric_grid,
        origin="lower",
        aspect="auto",
        cmap="magma",
        extent=[
            tolerance_grid.min(),
            tolerance_grid.max(),
            empty_grid.min(),
            empty_grid.max(),
        ],
    )
    ax.set_xlabel(r"Tolerance $\tau$")
    ax.set_ylabel("Vacancy rate")
    ax.set_title("Segregation phase diagram (dissimilarity $D$)")
    fig.colorbar(im, ax=ax, label="Final $D$")
    fig.savefig(output_path)
    plt.close(fig)
