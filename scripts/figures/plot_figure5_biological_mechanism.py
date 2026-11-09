#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

FIGDIR = ROOT / "figures" / "manuscript"

DATA = Path(__file__).resolve().parents[2] / "results" / "figure_source_data" / "figure5" / "FIGURE5_BIOLOGICAL_MECHANISM_DATA.tsv"

PNG = FIGDIR / "Figure5_biological_mechanism.png"

PDF = FIGDIR / "Figure5_biological_mechanism.pdf"

SVG = FIGDIR / "Figure5_biological_mechanism.svg"

ARTISTA_STAGES = (
    "5DPI",
    "10DPI",
    "15DPI",
)

HUMAN_STAGES = (
    "W08",
    "W09",
)


def require(
    path: Path,
) -> None:

    if not path.is_file():
        raise FileNotFoundError(path)

    if path.stat().st_size <= 0:
        raise RuntimeError(f"Empty file: {path}")


def load_data() -> pd.DataFrame:

    require(DATA)

    data = pd.read_csv(
        DATA,
        sep="\t",
    )

    required = {
        "panel",
        "dataset",
        "stage",
        "program",
        "metric",
        "value",
        "lower",
        "median",
        "upper",
    }

    missing = required - set(data.columns)

    if missing:
        raise RuntimeError(
            "Missing Figure 5 data columns: " + ", ".join(sorted(missing))
        )

    if len(data) != 15:
        raise RuntimeError(f"Expected 15 frozen rows, found {len(data)}")

    if set(data["panel"]) != set("ABCDEF"):
        raise RuntimeError("Unexpected Figure 5 panel set.")

    if not np.isfinite(data["value"].to_numpy(dtype=float)).all():
        raise RuntimeError("Non-finite primary Figure 5 values.")

    return data


def panel_rows(
    data: pd.DataFrame,
    panel: str,
    stages,
) -> pd.DataFrame:

    subset = data.loc[data["panel"].eq(panel)].set_index("stage").loc[list(stages)]

    return subset


def set_panel_title(
    axis,
    letter: str,
    title: str,
) -> None:

    axis.set_title(
        f"{letter}  {title}",
        loc="left",
        fontsize=10.3,
        fontweight="bold",
        pad=10,
        linespacing=1.08,
    )


def bold_boundary_tick(
    axis,
    label: str,
) -> None:

    for tick in axis.get_xticklabels():

        if tick.get_text() == label:
            tick.set_fontweight("bold")


def annotate_values(
    axis,
    bars,
    values,
    digits=3,
) -> None:

    maximum = float(np.max(values))

    offset = max(
        0.006,
        maximum * 0.040,
    )

    for bar, value in zip(
        bars,
        values,
    ):

        axis.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + offset,
            f"{value:.{digits}f}",
            ha="center",
            va="bottom",
            fontsize=8.1,
        )


def draw_a(
    axis,
    data,
) -> None:

    subset = panel_rows(
        data,
        "A",
        ARTISTA_STAGES,
    )

    values = subset["value"].to_numpy(dtype=float)

    x = np.arange(len(values))

    axis.plot(
        x,
        values,
        marker="o",
        linewidth=1.8,
    )

    axis.set_xticks(
        x,
        ARTISTA_STAGES,
    )

    bold_boundary_tick(
        axis,
        "15DPI",
    )

    axis.set_ylabel(
        "Section-balanced TV",
        fontsize=9,
    )

    axis.set_ylim(
        0.0,
        max(
            0.238,
            values.max() * 1.16,
        ),
    )

    for position, value in zip(
        x,
        values,
    ):

        axis.text(
            position,
            value + 0.007,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.1,
        )

    set_panel_title(
        axis,
        "A",
        "ARTISTA cell-state\nnonlinearity",
    )

    axis.grid(
        axis="y",
        alpha=0.22,
    )


def draw_b(
    axis,
    data,
) -> None:

    subset = panel_rows(
        data,
        "B",
        ARTISTA_STAGES,
    )

    values = subset["value"].to_numpy(dtype=float)

    x = np.arange(len(values))

    bars = axis.bar(
        x,
        values,
        width=0.58,
    )

    axis.set_xticks(
        x,
        ARTISTA_STAGES,
    )

    bold_boundary_tick(
        axis,
        "15DPI",
    )

    axis.set_ylabel(
        "Program RMS z-deviation",
        fontsize=9,
    )

    axis.set_ylim(
        0.0,
        values.max() * 1.30,
    )

    annotate_values(
        axis,
        bars,
        values,
    )

    axis.text(
        0.98,
        0.95,
        "NES  KRT18  S100A10  NPTX1",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=7.3,
    )

    set_panel_title(
        axis,
        "B",
        "ARTISTA reactive EGC/rIPC\nprogram",
    )

    axis.grid(
        axis="y",
        alpha=0.22,
    )


def draw_c(
    axis,
    data,
) -> None:

    subset = panel_rows(
        data,
        "C",
        ARTISTA_STAGES,
    )

    y = np.arange(len(ARTISTA_STAGES))

    baseline = subset["value"].to_numpy(dtype=float)

    lower = subset["lower"].to_numpy(dtype=float)

    upper = subset["upper"].to_numpy(dtype=float)

    median = subset["median"].to_numpy(dtype=float)

    for position in y:

        axis.hlines(
            position,
            lower[position],
            upper[position],
            linewidth=4.2,
        )

        axis.scatter(
            median[position],
            position,
            marker="|",
            s=120,
            linewidths=2.0,
            zorder=3,
        )

        axis.scatter(
            baseline[position],
            position,
            s=34,
            facecolors="white",
            edgecolors="black",
            linewidths=0.9,
            zorder=4,
        )

    axis.set_yticks(
        y,
        ARTISTA_STAGES,
    )

    for tick in axis.get_yticklabels():

        if tick.get_text() == "15DPI":
            tick.set_fontweight("bold")

    axis.invert_yaxis()

    axis.set_xlabel(
        "LOO program RMS z-deviation",
        fontsize=9,
    )

    axis.set_xlim(
        0.035,
        0.445,
    )

    axis.text(
        0.98,
        0.95,
        ("line = LOO min-max\n" "mark = median\n" "circle = baseline"),
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=7.3,
    )

    set_panel_title(
        axis,
        "C",
        "ARTISTA section\nrobustness",
    )

    axis.grid(
        axis="x",
        alpha=0.22,
    )


def draw_d(
    axis,
    data,
) -> None:

    subset = panel_rows(
        data,
        "D",
        HUMAN_STAGES,
    )

    values = subset["value"].to_numpy(dtype=float)

    x = np.arange(len(values))

    bars = axis.bar(
        x,
        values,
        width=0.58,
    )

    axis.set_xticks(
        x,
        HUMAN_STAGES,
    )

    bold_boundary_tick(
        axis,
        "W09",
    )

    axis.set_ylabel(
        "Normalized transcriptional\nnonlinearity",
        fontsize=9,
    )

    axis.set_ylim(
        0.0,
        values.max() * 1.24,
    )

    annotate_values(
        axis,
        bars,
        values,
    )

    set_panel_title(
        axis,
        "D",
        "Human transcriptional-state\nnonlinearity",
    )

    axis.grid(
        axis="y",
        alpha=0.22,
    )


def draw_e(
    axis,
    data,
) -> None:

    subset = panel_rows(
        data,
        "E",
        HUMAN_STAGES,
    )

    values = subset["value"].to_numpy(dtype=float)

    x = np.arange(len(values))

    bars = axis.bar(
        x,
        values,
        width=0.58,
    )

    axis.set_xticks(
        x,
        HUMAN_STAGES,
    )

    bold_boundary_tick(
        axis,
        "W09",
    )

    axis.set_ylabel(
        "Astrocyte program\nRMS z-deviation",
        fontsize=9,
    )

    axis.set_ylim(
        0.0,
        values.max() * 1.30,
    )

    annotate_values(
        axis,
        bars,
        values,
    )

    axis.text(
        0.98,
        0.95,
        "GFAP  MSX1",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=7.5,
    )

    set_panel_title(
        axis,
        "E",
        "Human astrocyte-associated\nprogram",
    )

    axis.grid(
        axis="y",
        alpha=0.22,
    )


def draw_f(
    axis,
    data,
) -> None:

    subset = panel_rows(
        data,
        "F",
        HUMAN_STAGES,
    )

    y = np.arange(len(HUMAN_STAGES))

    baseline = subset["value"].to_numpy(dtype=float)

    lower = subset["lower"].to_numpy(dtype=float)

    upper = subset["upper"].to_numpy(dtype=float)

    for position in y:

        axis.hlines(
            position,
            lower[position],
            upper[position],
            linewidth=5.0,
        )

        axis.scatter(
            baseline[position],
            position,
            s=36,
            facecolors="white",
            edgecolors="black",
            linewidths=0.9,
            zorder=3,
        )

    axis.set_yticks(
        y,
        HUMAN_STAGES,
    )

    for tick in axis.get_yticklabels():

        if tick.get_text() == "W09":
            tick.set_fontweight("bold")

    axis.invert_yaxis()

    axis.set_xlabel(
        "LOO astrocyte program RMS",
        fontsize=9,
    )

    axis.set_xlim(
        0.0,
        max(
            0.235,
            upper.max() * 1.07,
        ),
    )

    axis.text(
        0.98,
        0.95,
        (
            f"W08 max = {upper[0]:.3f}\n"
            f"W09 min = {lower[1]:.3f}\n"
            "LOO ranges do not overlap"
        ),
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=7.3,
    )

    set_panel_title(
        axis,
        "F",
        "Human astrocyte section\nrobustness",
    )

    axis.grid(
        axis="x",
        alpha=0.22,
    )


def validate_title_layout(
    figure,
    axes,
) -> None:

    figure.canvas.draw()

    renderer = figure.canvas.get_renderer()

    top_titles = [
        axes[index].title.get_window_extent(renderer=renderer)
        for index in (
            0,
            1,
            2,
        )
    ]

    bottom_titles = [
        axes[index].title.get_window_extent(renderer=renderer)
        for index in (
            3,
            4,
            5,
        )
    ]

    for label, boxes in (
        (
            "top",
            top_titles,
        ),
        (
            "bottom",
            bottom_titles,
        ),
    ):

        for left, right in zip(
            boxes[:-1],
            boxes[1:],
        ):

            if left.overlaps(right):

                raise RuntimeError(f"{label} row panel titles overlap.")

    print("TITLE_BOUNDING_BOX_OVERLAP_CHECK=PASS")


def main() -> int:

    print("=" * 128)
    print("ChronoVCR — FIGURE 5 PUBLICATION POLISH")
    print("=" * 128)

    data = load_data()

    print("FROZEN_FIGURE5_DATA=PASS")

    print(f"FIGURE5_DATA_ROWS={len(data)}")

    figure = plt.figure(
        figsize=(
            14.8,
            10.2,
        )
    )

    grid = figure.add_gridspec(
        2,
        3,
        hspace=0.56,
        wspace=0.50,
    )

    axes = [
        figure.add_subplot(grid[row, column]) for row in range(2) for column in range(3)
    ]

    draw_a(
        axes[0],
        data,
    )

    draw_b(
        axes[1],
        data,
    )

    draw_c(
        axes[2],
        data,
    )

    draw_d(
        axes[3],
        data,
    )

    draw_e(
        axes[4],
        data,
    )

    draw_f(
        axes[5],
        data,
    )

    figure.subplots_adjust(
        left=0.070,
        right=0.985,
        top=0.865,
        bottom=0.115,
        wspace=0.50,
        hspace=0.56,
    )

    figure.suptitle(
        (
            "Biological state-transition nonlinearity "
            "marks ChronoVCR generalization boundaries"
        ),
        fontsize=14.2,
        fontweight="bold",
        y=0.965,
    )

    figure.text(
        0.5,
        0.025,
        (
            "Higher nonlinearity denotes greater departure from simple "
            "neighboring-stage temporal interpolation. "
            "LOO analyses remove one biological section at a time. "
            "These post-hoc diagnostics support a state-transition "
            "compatibility mechanism but do not establish TF-target "
            "regulation, cell-abundance changes, or causality."
        ),
        ha="center",
        va="bottom",
        fontsize=8.0,
    )

    validate_title_layout(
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

    print("Long panel titles are explicitly wrapped to two lines.")

    print("Column spacing is increased to prevent title collisions.")

    print("A renderer-level title bounding-box overlap check must pass.")

    print(
        "15DPI and W09 are emphasized only as frozen " "generalization-boundary stages."
    )

    print(
        "All plotted numerical values are read from the frozen " "Figure 5 data table."
    )

    print("No scientific metric was recomputed.")

    print("No model was trained.")

    print("No prediction was regenerated.")

    print("No source result was modified.")

    print("No backup was created.")

    print()
    print("FIGURE5_PUBLICATION_POLISH_STATUS=PASS")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
