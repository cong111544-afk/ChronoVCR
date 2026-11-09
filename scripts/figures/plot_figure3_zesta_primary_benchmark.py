#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FIGDIR = ROOT / "figures" / "manuscript"

DATA = Path(__file__).resolve().parents[2] / "results" / "figure_source_data" / "figure3" / "FIGURE3_ZESTA_PRIMARY_BENCHMARK_DATA.tsv"
SUMMARY = Path(__file__).resolve().parents[2] / "results" / "figure_source_data" / "figure3" / "FIGURE3_ZESTA_PRIMARY_BENCHMARK_SUMMARY.tsv"

PNG = FIGDIR / "Figure3_ZESTA_primary_benchmark.png"
PDF = FIGDIR / "Figure3_ZESTA_primary_benchmark.pdf"
SVG = FIGDIR / "Figure3_ZESTA_primary_benchmark.svg"


FOLDS = (
    "zf5",
    "zf10",
    "zf12",
    "zf18",
)

METRICS = (
    "gene_sliced_w1",
    "gene_rbf_mmd2",
    "gene_centroid_rmse",
    "spatial_rigid_sliced_w1",
    "spatial_rigid_chamfer",
    "spatial_rigid_sinkhorn_divergence_rmse",
    "spatial_radial_w1",
)

LABELS = {
    "gene_sliced_w1": "Gene SW1",
    "gene_rbf_mmd2": "Gene MMD²",
    "gene_centroid_rmse": "Gene centroid",
    "spatial_rigid_sliced_w1": "Spatial SW1",
    "spatial_rigid_chamfer": "Chamfer",
    "spatial_rigid_sinkhorn_divergence_rmse": "Sinkhorn",
    "spatial_radial_w1": "Radial W1",
}

COLOR_LIMIT = 30.0


def require(path: Path) -> None:

    if not path.is_file():
        raise FileNotFoundError(path)

    if path.stat().st_size <= 0:
        raise RuntimeError(f"Empty input: {path}")


def load_inputs():

    require(DATA)
    require(SUMMARY)

    data = pd.read_csv(
        DATA,
        sep="\t",
    )

    summary = pd.read_csv(
        SUMMARY,
        sep="\t",
    )

    required_data = {
        "fold",
        "metric",
        "fold_improvement_percent",
    }

    required_summary = {
        "metric",
        "metric_label",
        "mean_improvement_percent",
        "folds_improved",
        "folds_total",
        "exact_one_sided_sign_p",
        "bh_q_value",
    }

    missing = required_data - set(data.columns)

    if missing:
        raise RuntimeError(f"Missing fold-data columns: {sorted(missing)}")

    missing = required_summary - set(summary.columns)

    if missing:
        raise RuntimeError(f"Missing summary columns: {sorted(missing)}")

    if len(data) != 28:
        raise RuntimeError(f"Expected 28 fold × metric rows; found {len(data)}")

    if len(summary) != 7:
        raise RuntimeError(f"Expected 7 metric summary rows; found {len(summary)}")

    if set(data["fold"]) != set(FOLDS):
        raise RuntimeError("Unexpected ZESTA fold set.")

    if set(data["metric"]) != set(METRICS):
        raise RuntimeError("Unexpected ZESTA metric set.")

    if set(summary["metric"]) != set(METRICS):
        raise RuntimeError("Unexpected summary metric set.")

    if data.duplicated(["fold", "metric"]).any():
        raise RuntimeError("Duplicate fold × metric rows.")

    return data, summary


def panel_title(
    axis,
    letter: str,
    title: str,
) -> None:

    axis.set_title(
        f"{letter}  {title}",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        pad=9,
    )


def draw_a(axis) -> None:

    stage_names = (
        "zf3",
        "zf5",
        "zf10",
        "zf12",
        "zf18",
        "zf24",
    )

    stage_times = (
        "3.3",
        "5.25",
        "10",
        "12",
        "18",
        "24",
    )

    x = np.arange(len(stage_names))

    axis.plot(
        x,
        np.zeros_like(x),
        linewidth=1.5,
    )

    axis.scatter(
        x,
        np.zeros_like(x),
        s=42,
        zorder=3,
    )

    held_out = {
        "zf5",
        "zf10",
        "zf12",
        "zf18",
    }

    for position, name, time in zip(
        x,
        stage_names,
        stage_times,
    ):

        if name in held_out:
            axis.scatter(
                [position],
                [0],
                s=120,
                facecolors="white",
                edgecolors="black",
                linewidths=1.4,
                zorder=4,
            )

        axis.text(
            position,
            -0.16,
            f"{name}\n{time} hpf",
            ha="center",
            va="top",
            fontsize=8.0,
        )

    axis.text(
        2.5,
        0.33,
        "Four internal held-out interpolation stages",
        ha="center",
        va="center",
        fontsize=9.3,
        fontweight="bold",
    )

    axis.text(
        2.5,
        0.20,
        "open circles = held-out targets",
        ha="center",
        va="center",
        fontsize=7.8,
    )

    axis.set_xlim(
        -0.45,
        5.45,
    )

    axis.set_ylim(
        -0.43,
        0.48,
    )

    axis.axis("off")

    panel_title(
        axis,
        "A",
        "ZESTA leave-one-time-point-out design",
    )


def draw_b(
    axis,
    data: pd.DataFrame,
) -> None:

    matrix = (
        data.pivot(
            index="fold",
            columns="metric",
            values="fold_improvement_percent",
        )
        .loc[
            list(FOLDS),
            list(METRICS),
        ]
        .to_numpy(dtype=float)
    )

    norm = TwoSlopeNorm(
        vmin=-COLOR_LIMIT,
        vcenter=0.0,
        vmax=COLOR_LIMIT,
    )

    image = axis.imshow(
        matrix,
        cmap="RdBu_r",
        norm=norm,
        aspect="auto",
    )

    axis.set_xticks(
        np.arange(len(METRICS)),
        [LABELS[m] for m in METRICS],
        rotation=38,
        ha="right",
        fontsize=8.0,
    )

    axis.set_yticks(
        np.arange(len(FOLDS)),
        FOLDS,
        fontsize=8.5,
    )

    for row in range(matrix.shape[0]):

        for column in range(matrix.shape[1]):

            value = float(matrix[row, column])

            axis.text(
                column,
                row,
                f"{value:+.1f}",
                ha="center",
                va="center",
                fontsize=7.0,
                color=("white" if abs(value) >= 17.0 else "black"),
            )

    axis.axvline(
        2.5,
        color="black",
        linewidth=1.1,
    )

    panel_title(
        axis,
        "B",
        "Fold-level TC improvement (%)",
    )

    colorbar = plt.colorbar(
        image,
        ax=axis,
        fraction=0.040,
        pad=0.025,
    )

    colorbar.set_ticks([-30, -15, 0, 15, 30])

    colorbar.set_label(
        "TC improvement (%)\npositive = lower error",
        fontsize=8.0,
    )

    colorbar.ax.tick_params(
        labelsize=7.3,
    )


def draw_c(
    axis,
    data: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:

    ordered = summary.set_index("metric").loc[list(METRICS)]

    y = np.arange(len(METRICS))

    means = ordered["mean_improvement_percent"].to_numpy(dtype=float)

    axis.barh(
        y,
        means,
        height=0.52,
        alpha=0.82,
    )

    for position, metric in enumerate(METRICS):

        values = data.loc[
            data["metric"].eq(metric),
            "fold_improvement_percent",
        ].to_numpy(dtype=float)

        offsets = np.linspace(
            -0.14,
            0.14,
            len(values),
        )

        axis.scatter(
            values,
            position + offsets,
            s=20,
            facecolors="white",
            edgecolors="black",
            linewidths=0.8,
            zorder=4,
        )

    axis.axvline(
        0.0,
        color="black",
        linewidth=1.0,
    )

    axis.set_yticks(
        y,
        [LABELS[m] for m in METRICS],
        fontsize=8.5,
    )

    axis.invert_yaxis()

    axis.set_xlabel(
        "TC improvement over Original (%)",
        fontsize=9,
    )

    axis.grid(
        axis="x",
        alpha=0.23,
    )

    panel_title(
        axis,
        "C",
        "Macro effect with held-out fold values",
    )


def draw_d(
    axis,
    summary: pd.DataFrame,
) -> None:

    ordered = summary.set_index("metric").loc[list(METRICS)]

    y = np.arange(len(METRICS))

    counts = ordered["folds_improved"].to_numpy(dtype=float)

    axis.barh(
        y,
        counts,
        height=0.52,
        alpha=0.82,
    )

    axis.set_xlim(
        0,
        5.15,
    )

    axis.set_xticks([0, 1, 2, 3, 4])

    axis.set_yticks(
        y,
        [LABELS[m] for m in METRICS],
        fontsize=8.5,
    )

    axis.invert_yaxis()

    axis.set_xlabel(
        "Held-out folds improved (of 4)",
        fontsize=9,
    )

    for position, metric in enumerate(METRICS):

        row = ordered.loc[metric]

        axis.text(
            counts[position] + 0.08,
            position,
            (
                f"p={float(row['exact_one_sided_sign_p']):.3f}, "
                f"q={float(row['bh_q_value']):.3f}"
            ),
            va="center",
            fontsize=7.1,
        )

    axis.grid(
        axis="x",
        alpha=0.23,
    )

    panel_title(
        axis,
        "D",
        "Directional consistency",
    )


def validate_titles(
    figure,
    axes,
) -> None:

    figure.canvas.draw()

    renderer = figure.canvas.get_renderer()

    row1 = [
        axes[0].title.get_window_extent(renderer=renderer),
        axes[1].title.get_window_extent(renderer=renderer),
    ]

    row2 = [
        axes[2].title.get_window_extent(renderer=renderer),
        axes[3].title.get_window_extent(renderer=renderer),
    ]

    for label, boxes in (
        ("top", row1),
        ("bottom", row2),
    ):

        if boxes[0].overlaps(boxes[1]):
            raise RuntimeError(f"{label} row panel titles overlap.")

    print("TITLE_BOUNDING_BOX_OVERLAP_CHECK=PASS")


def main() -> int:

    print("=" * 128)
    print("ChronoVCR — FIGURE 3 PUBLICATION POLISH")
    print("=" * 128)

    data, summary = load_inputs()

    print("FROZEN_FIGURE3_INPUTS=PASS")

    print(f"FOLD_METRIC_ROWS={len(data)}")

    print(f"SUMMARY_ROWS={len(summary)}")

    figure = plt.figure(figsize=(14.0, 9.6))

    grid = figure.add_gridspec(
        2,
        2,
        height_ratios=(0.82, 1.18),
        width_ratios=(1.08, 1.0),
        hspace=0.48,
        wspace=0.48,
    )

    axes = [
        figure.add_subplot(grid[0, 0]),
        figure.add_subplot(grid[0, 1]),
        figure.add_subplot(grid[1, 0]),
        figure.add_subplot(grid[1, 1]),
    ]

    draw_a(axes[0])

    draw_b(
        axes[1],
        data,
    )

    draw_c(
        axes[2],
        data,
        summary,
    )

    draw_d(
        axes[3],
        summary,
    )

    figure.subplots_adjust(
        left=0.075,
        right=0.975,
        top=0.885,
        bottom=0.115,
        wspace=0.48,
        hspace=0.48,
    )

    figure.suptitle(
        ("ZESTA held-out benchmark reveals " "spatially concentrated ChronoVCR gains"),
        fontsize=14.0,
        fontweight="bold",
        y=0.965,
    )

    figure.text(
        0.5,
        0.025,
        (
            "Positive values indicate lower held-out error for ChronoVCR. "
            "Fold-level points are independent held-out stages; "
            "computational seeds are nested replicates and are not "
            "treated as biological samples."
        ),
        ha="center",
        va="bottom",
        fontsize=8.0,
    )

    validate_titles(
        figure,
        axes,
    )

    FIGDIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        PNG,
        dpi=600,
        bbox_inches="tight",
    )

    figure.savefig(
        PDF,
        bbox_inches="tight",
    )

    figure.savefig(
        SVG,
        bbox_inches="tight",
    )

    plt.close(figure)

    for path in (
        PNG,
        PDF,
        SVG,
    ):

        require(path)

        print(f"PASS: {path}")

    print()
    print("PUBLICATION VISUAL CONTRACT")
    print("-" * 128)

    print("Positive TC improvement uses the same warm-color convention " "as Figure 4.")

    print("Fold heatmap uses a fixed -30% to +30% scale.")

    print("Gene and spatial metrics remain visibly separated.")

    print("Fold-level points remain the independent held-out units.")

    print("No scientific metric was recomputed.")

    print("No model was trained.")

    print("No prediction was regenerated.")

    print("No source result was modified.")

    print("No backup was created.")

    print()
    print("FIGURE3_PUBLICATION_POLISH_STATUS=PASS")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
