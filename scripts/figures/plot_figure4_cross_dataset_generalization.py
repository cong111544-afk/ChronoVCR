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

DATASET_DATA = Path(__file__).resolve().parents[2] / "results" / "figure_source_data" / "figure4" / "FIGURE4_CROSS_DATASET_GENERALIZATION_DATA.tsv"

STAGE_DATA = Path(__file__).resolve().parents[2] / "results" / "figure_source_data" / "figure4" / "FIGURE4_STAGE_LEVEL_BOUNDARY_DATA.tsv"

RADIAL_DATA = Path(__file__).resolve().parents[2] / "results" / "figure_source_data" / "figure4" / "FIGURE4_RADIAL_W1_DATA.tsv"

PNG = FIGDIR / "Figure4_cross_dataset_generalization.png"

PDF = FIGDIR / "Figure4_cross_dataset_generalization.pdf"

SVG = FIGDIR / "Figure4_cross_dataset_generalization.svg"


DATASETS = (
    "ZESTA",
    "Human",
    "ARTISTA",
)

STAGES = (
    "Human W08",
    "Human W09",
    "ARTISTA 5DPI",
    "ARTISTA 10DPI",
    "ARTISTA 15DPI",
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


COLOR_LIMIT = 20.0


def require(
    path: Path,
) -> None:

    if not path.is_file():
        raise FileNotFoundError(path)

    if path.stat().st_size <= 0:
        raise RuntimeError(f"Empty input: {path}")


def display_value(
    value: float,
) -> str:

    if abs(value) < 0.05:
        value = 0.0

    return f"{value:+.1f}"


def load_inputs():

    for path in (
        DATASET_DATA,
        STAGE_DATA,
        RADIAL_DATA,
    ):
        require(path)

    dataset = pd.read_csv(
        DATASET_DATA,
        sep="\t",
    )

    stage = pd.read_csv(
        STAGE_DATA,
        sep="\t",
    )

    radial = pd.read_csv(
        RADIAL_DATA,
        sep="\t",
    )

    if len(dataset) != 21:
        raise RuntimeError(f"Expected 21 dataset rows; found {len(dataset)}")

    if len(stage) != 35:
        raise RuntimeError(f"Expected 35 stage rows; found {len(stage)}")

    if len(radial) != 3:
        raise RuntimeError(f"Expected 3 radial rows; found {len(radial)}")

    return dataset, stage, radial


def draw_heatmap(
    axis,
    matrix: np.ndarray,
    row_labels,
    title: str,
    separator_y: float | None = None,
):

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
        [LABELS[metric] for metric in METRICS],
        rotation=38,
        ha="right",
        fontsize=8.2,
    )

    axis.set_yticks(
        np.arange(len(row_labels)),
        row_labels,
        fontsize=8.8,
    )

    for row in range(matrix.shape[0]):

        for column in range(matrix.shape[1]):

            value = float(
                matrix[
                    row,
                    column,
                ]
            )

            axis.text(
                column,
                row,
                display_value(value),
                ha="center",
                va="center",
                fontsize=7.4,
                color=("white" if abs(value) >= 11.5 else "black"),
            )

    axis.axvline(
        2.5,
        color="black",
        linewidth=1.1,
    )

    if separator_y is not None:

        axis.axhline(
            separator_y,
            color="black",
            linewidth=1.1,
        )

    axis.set_title(
        title,
        loc="left",
        fontsize=11.2,
        fontweight="bold",
        pad=8,
    )

    colorbar = plt.colorbar(
        image,
        ax=axis,
        fraction=0.028,
        pad=0.018,
    )

    colorbar.set_ticks(
        [
            -20,
            -10,
            0,
            10,
            20,
        ]
    )

    colorbar.set_label(
        "TC improvement (%)\npositive = lower error",
        fontsize=8.2,
    )

    colorbar.ax.tick_params(
        labelsize=7.5,
    )


def panel_a(
    axis,
    dataset: pd.DataFrame,
):

    matrix = (
        dataset.pivot(
            index="dataset",
            columns="metric",
            values="macro_mean_fold_improvement_percent",
        )
        .loc[
            list(DATASETS),
            list(METRICS),
        ]
        .to_numpy(dtype=float)
    )

    draw_heatmap(
        axis,
        matrix,
        DATASETS,
        "A  Dataset-level formal effects",
    )


def panel_b(
    axis,
    stage: pd.DataFrame,
):

    matrix = (
        stage.pivot(
            index="stage_label",
            columns="metric",
            values="fold_improvement_percent",
        )
        .loc[
            list(STAGES),
            list(METRICS),
        ]
        .to_numpy(dtype=float)
    )

    draw_heatmap(
        axis,
        matrix,
        STAGES,
        "B  Stage-specific generalization boundary",
        separator_y=1.5,
    )

    for tick in axis.get_yticklabels():

        if tick.get_text() in (
            "Human W09",
            "ARTISTA 15DPI",
        ):
            tick.set_fontweight("bold")


def panel_c(
    axis,
    radial: pd.DataFrame,
):

    radial = radial.set_index("dataset").loc[list(DATASETS)].reset_index()

    values = radial["macro_mean_fold_improvement_percent"].to_numpy(dtype=float)

    positions = np.arange(len(values))

    bars = axis.bar(
        positions,
        values,
        width=0.58,
        alpha=0.82,
    )

    mean_value = float(values.mean())

    maximum = float(values.max())

    upper = max(
        21.0,
        maximum * 1.18,
    )

    axis.set_ylim(
        0.0,
        upper,
    )

    axis.axhline(
        mean_value,
        color="black",
        linestyle="--",
        linewidth=1.2,
    )

    axis.set_xticks(
        positions,
        radial["dataset"].tolist(),
        fontsize=9,
    )

    axis.set_ylabel(
        "Radial W1 improvement (%)",
        fontsize=9,
    )

    axis.set_title(
        "C  Cross-dataset radial morphology signal",
        loc="left",
        fontsize=11.2,
        fontweight="bold",
        pad=8,
    )

    axis.grid(
        axis="y",
        linewidth=0.5,
        alpha=0.25,
    )

    for bar, value in zip(
        bars,
        values,
    ):

        axis.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + 0.45,
            f"{value:+.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    axis.text(
        0.97,
        0.92,
        (f"Equal-weight mean = {mean_value:+.2f}%\n" "Datasets improved = 3/3"),
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=8.4,
    )


def main() -> int:

    print("=" * 128)
    print("ChronoVCR — FIGURE 4 PUBLICATION POLISH")
    print("=" * 128)

    dataset, stage, radial = load_inputs()

    print("FROZEN_PLOT_INPUTS=PASS")
    print(f"DATASET_ROWS={len(dataset)}")
    print(f"STAGE_ROWS={len(stage)}")
    print(f"RADIAL_ROWS={len(radial)}")

    figure = plt.figure(
        figsize=(
            12.8,
            9.25,
        )
    )

    grid = figure.add_gridspec(
        2,
        2,
        height_ratios=(
            1.08,
            0.92,
        ),
        width_ratios=(
            1.42,
            0.88,
        ),
        hspace=0.47,
        wspace=0.39,
    )

    axis_a = figure.add_subplot(grid[0, :])

    axis_b = figure.add_subplot(grid[1, 0])

    axis_c = figure.add_subplot(grid[1, 1])

    panel_a(
        axis_a,
        dataset,
    )

    panel_b(
        axis_b,
        stage,
    )

    panel_c(
        axis_c,
        radial,
    )

    figure.suptitle(
        (
            "Cross-dataset generalization reveals "
            "modality- and stage-dependent ChronoVCR effects"
        ),
        fontsize=14.2,
        fontweight="bold",
        y=0.985,
    )

    figure.text(
        0.5,
        0.010,
        (
            "Positive values indicate lower held-out error for ChronoVCR. "
            "Dataset-level effects summarize independent held-out folds; "
            "computational seeds are nested replicates and are not pooled "
            "as biological samples."
        ),
        ha="center",
        va="bottom",
        fontsize=8.1,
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

    print("A and B use the same fixed -20% to +20% color scale.")

    print("Rounded near-zero values are displayed as 0.0 rather than -0.0.")

    print(
        "Human W09 and ARTISTA 15DPI are emphasized only as "
        "stage-level boundary rows; numerical values are unchanged."
    )

    print("Panel C includes additional headroom above the ZESTA bar.")

    print("No scientific quantity was recomputed.")

    print("No model was trained.")

    print("No source result was modified.")

    print("No backup was created.")

    print()
    print("FIGURE4_PUBLICATION_POLISH_STATUS=PASS")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
