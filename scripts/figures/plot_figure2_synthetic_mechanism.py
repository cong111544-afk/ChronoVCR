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
EXP = ROOT / "results" / "synthetic" / "figure2_frozen"
FIGDIR = ROOT / "figures" / "manuscript"

ACCURACY = Path(__file__).resolve().parents[2] / "results" / "figure_source_data" / "figure2" / "FIGURE2_SYNTHETIC_ACCURACY_FREEZE.tsv"
MECHANISM = Path(__file__).resolve().parents[2] / "results" / "figure_source_data" / "figure2" / "FIGURE2_SYNTHETIC_MECHANISM_FREEZE.tsv"

PNG = FIGDIR / "Figure2_synthetic_mechanism.png"
PDF = FIGDIR / "Figure2_synthetic_mechanism.pdf"
SVG = FIGDIR / "Figure2_synthetic_mechanism.svg"


RMSE_COLUMNS = {
    ("Velocity", "Spatial"): "spatial_velocity_rmse_reduction_vs_baseline_pct",
    ("Velocity", "Gene"): "gene_velocity_rmse_reduction_vs_baseline_pct",
    ("Velocity", "State"): "state_velocity_rmse_reduction_vs_baseline_pct",
    ("Trajectory", "Spatial"): "spatial_trajectory_rmse_reduction_vs_baseline_pct",
    ("Trajectory", "Gene"): "gene_trajectory_rmse_reduction_vs_baseline_pct",
    ("Trajectory", "State"): "state_trajectory_rmse_reduction_vs_baseline_pct",
    ("Endpoint", "Spatial"): "endpoint_spatial_rmse_reduction_vs_baseline_pct",
    ("Endpoint", "Gene"): "endpoint_gene_rmse_reduction_vs_baseline_pct",
    ("Endpoint", "State"): "endpoint_state_rmse_reduction_vs_baseline_pct",
}

SPATIAL_COLUMNS = {
    "Velocity": "spatial_velocity_rmse_mean",
    "Trajectory": "spatial_trajectory_rmse_mean",
    "Endpoint": "endpoint_spatial_rmse_mean",
}


def require(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)

    if path.stat().st_size <= 0:
        raise RuntimeError(f"Empty file: {path}")


def one_model(
    table: pd.DataFrame,
    model: str,
) -> pd.Series:
    subset = table.loc[table["model"].eq(model)]

    if len(subset) != 1:
        raise RuntimeError(
            f"{model}: expected exactly one row; " f"found {len(subset)}"
        )

    return subset.iloc[0]


def load_inputs():
    require(ACCURACY)
    require(MECHANISM)

    accuracy = pd.read_csv(
        ACCURACY,
        sep="\t",
    )

    mechanism = pd.read_csv(
        MECHANISM,
        sep="\t",
    )

    if set(accuracy["model"]) != {
        "baseline",
        "tc",
    }:
        raise RuntimeError("Unexpected ground-truth model set.")

    if set(mechanism["model"]) != {
        "baseline",
        "tc",
        "no_alignment",
        "no_growth",
        "naive_consistency",
    }:
        raise RuntimeError("Unexpected mechanism model set.")

    if not accuracy["n_seeds"].astype(int).eq(3).all():
        raise RuntimeError("Ground-truth n_seeds contract failed.")

    if not mechanism["n_seeds"].astype(int).eq(3).all():
        raise RuntimeError("Mechanism n_seeds contract failed.")

    return accuracy, mechanism


def panel_title(
    axis,
    letter: str,
    title: str,
):
    return axis.set_title(
        f"{letter}  {title}",
        loc="left",
        fontsize=10.4,
        fontweight="bold",
        pad=9,
    )


def draw_a(
    axis,
    mechanism: pd.DataFrame,
):
    tc = one_model(
        mechanism,
        "tc",
    )

    values = np.asarray(
        [
            float(tc["tc_reduction_vs_baseline_mean_pct"]),
            float(tc["direction_reduction_vs_baseline_mean_pct"]),
            float(tc["speed_reduction_vs_baseline_mean_pct"]),
        ],
        dtype=float,
    )

    labels = (
        "TC\ndiagnostic",
        "Direction\nchange",
        "Speed\nchange",
    )

    x = np.arange(3)

    bars = axis.bar(
        x,
        values,
        width=0.58,
    )

    axis.set_xticks(
        x,
        labels,
        fontsize=8.5,
    )

    axis.set_ylabel(
        "Reduction vs baseline (%)",
        fontsize=9,
    )

    axis.set_ylim(
        0.0,
        100.0,
    )

    axis.grid(
        axis="y",
        alpha=0.22,
    )

    for bar, value in zip(
        bars,
        values,
    ):
        axis.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + 1.8,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    return panel_title(
        axis,
        "A",
        "TC suppresses trajectory instability",
    )


def draw_b(
    axis,
    accuracy: pd.DataFrame,
):
    tc = one_model(
        accuracy,
        "tc",
    )

    levels = (
        "Velocity",
        "Trajectory",
        "Endpoint",
    )

    domains = (
        "Spatial",
        "Gene",
        "State",
    )

    matrix = np.asarray(
        [
            [
                float(
                    tc[
                        RMSE_COLUMNS[
                            (
                                level,
                                domain,
                            )
                        ]
                    ]
                )
                for domain in domains
            ]
            for level in levels
        ],
        dtype=float,
    )

    limit = 1.25

    if np.max(np.abs(matrix)) > limit:
        raise RuntimeError(
            "Frozen RMSE effect exceeds Figure 2 " "heatmap color contract."
        )

    image = axis.imshow(
        matrix,
        cmap="RdBu_r",
        norm=TwoSlopeNorm(
            vmin=-limit,
            vcenter=0.0,
            vmax=limit,
        ),
        aspect="auto",
    )

    axis.set_xticks(
        np.arange(3),
        domains,
        fontsize=8.8,
    )

    axis.set_yticks(
        np.arange(3),
        levels,
        fontsize=8.8,
    )

    for row in range(3):
        for column in range(3):
            value = float(
                matrix[
                    row,
                    column,
                ]
            )

            axis.text(
                column,
                row,
                f"{value:+.2f}%",
                ha="center",
                va="center",
                fontsize=8.2,
            )

    colorbar = plt.colorbar(
        image,
        ax=axis,
        fraction=0.046,
        pad=0.032,
    )

    colorbar.set_ticks(
        [
            -1.0,
            -0.5,
            0.0,
            0.5,
            1.0,
        ]
    )

    colorbar.set_label(
        "RMSE reduction (%)\npositive = lower error",
        fontsize=8.0,
    )

    colorbar.ax.tick_params(
        labelsize=7.2,
    )

    return panel_title(
        axis,
        "B",
        "Ground-truth accuracy shows a spatial-gene trade-off",
    )


def draw_c(
    axis,
    accuracy: pd.DataFrame,
):
    baseline = one_model(
        accuracy,
        "baseline",
    )

    tc = one_model(
        accuracy,
        "tc",
    )

    levels = (
        "Velocity",
        "Trajectory",
        "Endpoint",
    )

    baseline_values = np.asarray(
        [float(baseline[SPATIAL_COLUMNS[level]]) for level in levels],
        dtype=float,
    )

    tc_values = np.asarray(
        [float(tc[SPATIAL_COLUMNS[level]]) for level in levels],
        dtype=float,
    )

    x = np.arange(len(levels))

    width = 0.34

    baseline_bars = axis.bar(
        x - width / 2.0,
        baseline_values,
        width=width,
        label="Baseline",
    )

    tc_bars = axis.bar(
        x + width / 2.0,
        tc_values,
        width=width,
        label="TC",
    )

    axis.set_xticks(
        x,
        levels,
        fontsize=8.7,
    )

    axis.set_ylabel(
        "Spatial ground-truth RMSE",
        fontsize=9,
    )

    axis.set_ylim(
        0.0,
        0.39,
    )

    axis.grid(
        axis="y",
        alpha=0.22,
    )

    axis.legend(
        loc="upper center",
        frameon=False,
        ncol=2,
        fontsize=8.0,
    )

    for bars, values in (
        (
            baseline_bars,
            baseline_values,
        ),
        (
            tc_bars,
            tc_values,
        ),
    ):
        for bar, value in zip(
            bars,
            values,
        ):
            axis.text(
                bar.get_x() + bar.get_width() / 2.0,
                value + 0.006,
                f"{value:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=90,
            )

    for position, (
        base,
        current,
    ) in enumerate(
        zip(
            baseline_values,
            tc_values,
        )
    ):
        axis.text(
            position,
            0.018,
            f"Δ={current-base:+.4f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
        )

    return panel_title(
        axis,
        "C",
        "Absolute spatial RMSE decreases modestly",
    )


def draw_d(
    axis,
    mechanism: pd.DataFrame,
):
    models = (
        "tc",
        "no_alignment",
        "naive_consistency",
        "no_growth",
    )

    display = {
        "tc": "TC",
        "no_alignment": "No alignment",
        "naive_consistency": "Naive",
        "no_growth": "No growth",
    }

    offsets = {
        "tc": (-24, 22),
        "no_alignment": (28, -25),
        "naive_consistency": (8, 11),
        "no_growth": (-10, 13),
    }

    align = {
        "tc": "center",
        "no_alignment": "center",
        "naive_consistency": "left",
        "no_growth": "right",
    }

    annotations = []

    for model in models:
        row = one_model(
            mechanism,
            model,
        )

        x = float(row["match_change_vs_baseline_mean_pct"])

        y = float(row["tc_reduction_vs_baseline_mean_pct"])

        direction = float(row["direction_reduction_vs_baseline_mean_pct"])

        speed = float(row["speed_reduction_vs_baseline_mean_pct"])

        axis.scatter(
            x,
            y,
            s=58,
            zorder=3,
        )

        annotation = axis.annotate(
            (f"{display[model]}\n" f"dir {direction:.1f}% | " f"speed {speed:.1f}%"),
            xy=(
                x,
                y,
            ),
            xytext=offsets[model],
            textcoords="offset points",
            ha=align[model],
            va="center",
            fontsize=7.4,
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.86,
                "pad": 1.2,
            },
        )

        annotations.append(annotation)

    axis.set_xlabel(
        "Match change vs baseline (%)\nlower is better",
        fontsize=8.8,
    )

    axis.set_ylabel(
        "Trajectory-diagnostic reduction (%)\nhigher is smoother",
        fontsize=8.8,
    )

    axis.set_xlim(
        -0.35,
        6.15,
    )

    axis.set_ylim(
        72.0,
        95.5,
    )

    axis.grid(
        alpha=0.22,
    )

    title = panel_title(
        axis,
        "D",
        "Ablations reveal the smoothness-fit trade-off",
    )

    return (
        title,
        annotations,
    )


def validate_layout(
    figure,
    title_artists,
    annotation_artists,
):
    figure.canvas.draw()

    renderer = figure.canvas.get_renderer()

    title_boxes = [
        artist.get_window_extent(renderer=renderer) for artist in title_artists
    ]

    for first, second in (
        (
            title_boxes[0],
            title_boxes[1],
        ),
        (
            title_boxes[2],
            title_boxes[3],
        ),
    ):
        if first.overlaps(second):
            raise RuntimeError("Adjacent Figure 2 panel titles overlap.")

    annotation_boxes = [
        artist.get_window_extent(renderer=renderer) for artist in annotation_artists
    ]

    for index in range(len(annotation_boxes)):
        for other in range(index + 1, len(annotation_boxes)):
            if annotation_boxes[index].overlaps(annotation_boxes[other]):
                raise RuntimeError("Panel D ablation annotations overlap.")

    print("TITLE_BOUNDING_BOX_OVERLAP_CHECK=PASS")

    print("ABLATION_ANNOTATION_OVERLAP_CHECK=PASS")


def main() -> int:
    FIGDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 132)
    print("ChronoVCR — FIGURE 2 PUBLICATION POLISH")
    print("=" * 132)

    accuracy, mechanism = load_inputs()

    print("FROZEN_SYNTHETIC_INPUTS=PASS")

    tc_accuracy = one_model(
        accuracy,
        "tc",
    )

    tc_mechanism = one_model(
        mechanism,
        "tc",
    )

    print()
    print("PRIMARY FROZEN VALUES")
    print("-" * 132)

    print(
        "tc_diagnostic_reduction_pct="
        f"{float(tc_mechanism['tc_reduction_vs_baseline_mean_pct']):.6f}"
    )

    print(
        "direction_reduction_pct="
        f"{float(tc_mechanism['direction_reduction_vs_baseline_mean_pct']):.6f}"
    )

    print(
        "speed_reduction_pct="
        f"{float(tc_mechanism['speed_reduction_vs_baseline_mean_pct']):.6f}"
    )

    print(
        "mechanism_match_change_pct="
        f"{float(tc_mechanism['match_change_vs_baseline_mean_pct']):.6f}"
    )

    for (
        level,
        domain,
    ), column in RMSE_COLUMNS.items():
        print(
            f"{level}_{domain}_rmse_reduction_pct=" f"{float(tc_accuracy[column]):.6f}"
        )

    print()
    print("ABLATION FROZEN VALUES")
    print("-" * 132)

    for model in (
        "tc",
        "no_alignment",
        "naive_consistency",
        "no_growth",
    ):
        row = one_model(
            mechanism,
            model,
        )

        print(
            (
                f"{model}: "
                f"match_change_pct="
                f"{float(row['match_change_vs_baseline_mean_pct']):.6f}; "
                f"diag_reduction_pct="
                f"{float(row['tc_reduction_vs_baseline_mean_pct']):.6f}; "
                f"direction_reduction_pct="
                f"{float(row['direction_reduction_vs_baseline_mean_pct']):.6f}; "
                f"speed_reduction_pct="
                f"{float(row['speed_reduction_vs_baseline_mean_pct']):.6f}"
            )
        )

    figure = plt.figure(
        figsize=(
            14.2,
            9.7,
        )
    )

    grid = figure.add_gridspec(
        2,
        2,
        hspace=0.51,
        wspace=0.46,
    )

    axes = [
        figure.add_subplot(grid[0, 0]),
        figure.add_subplot(grid[0, 1]),
        figure.add_subplot(grid[1, 0]),
        figure.add_subplot(grid[1, 1]),
    ]

    title_a = draw_a(
        axes[0],
        mechanism,
    )

    title_b = draw_b(
        axes[1],
        accuracy,
    )

    title_c = draw_c(
        axes[2],
        accuracy,
    )

    title_d, annotations = draw_d(
        axes[3],
        mechanism,
    )

    figure.subplots_adjust(
        left=0.075,
        right=0.97,
        top=0.87,
        bottom=0.11,
        wspace=0.46,
        hspace=0.51,
    )

    figure.suptitle(
        (
            "Synthetic ground truth confirms the intended "
            "trajectory-consistency mechanism"
        ),
        fontsize=14.0,
        fontweight="bold",
        y=0.965,
    )

    figure.text(
        0.5,
        0.025,
        (
            "Mechanism and ground-truth panels use separate frozen "
            "synthetic experiment contracts and are compared only "
            "within their respective sources. Three random seeds "
            "support each model; seeds are computational replicates."
        ),
        ha="center",
        va="bottom",
        fontsize=7.9,
    )

    validate_layout(
        figure,
        [
            title_a,
            title_b,
            title_c,
            title_d,
        ],
        annotations,
    )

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
    print("FIGURE 2 FINAL CLAIM CONTRACT")
    print("-" * 132)

    print("TC strongly suppresses trajectory instability.")

    print(
        "Ground-truth accuracy shows modest spatial improvement "
        "and modest gene/state trade-offs."
    )

    print(
        "Absolute spatial RMSE values are shown from zero so that "
        "small improvements are not visually exaggerated."
    )

    print(
        "The ablation panel compares trajectory smoothness against "
        "within-contract match degradation."
    )

    print(
        "Same-trajectory TC is not interpreted as equivalent " "to naive consistency."
    )

    print("No universal accuracy superiority is claimed.")

    print("No statistical significance is inferred from " "three computational seeds.")

    print()
    print("No synthetic model was trained.")

    print("No metric was recomputed.")

    print("No frozen source result was modified.")

    print("No backup was created.")

    print()
    print("FIGURE2_PUBLICATION_POLISH_STATUS=PASS")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
