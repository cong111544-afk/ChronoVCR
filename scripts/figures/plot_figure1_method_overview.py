#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import (
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    PathPatch,
)
from matplotlib.path import Path as MplPath
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

FIGDIR = ROOT / "figures" / "manuscript"

PNG = FIGDIR / "Figure1_ChronoVCR_method_overview.png"

PDF = FIGDIR / "Figure1_ChronoVCR_method_overview.pdf"

SVG = FIGDIR / "Figure1_ChronoVCR_method_overview.svg"


def require_output(
    path: Path,
) -> None:

    if not path.is_file():
        raise RuntimeError(f"Missing output: {path}")

    if path.stat().st_size <= 0:
        raise RuntimeError(f"Empty output: {path}")


def set_panel_title(
    axis,
    letter: str,
    title: str,
):
    return axis.set_title(
        f"{letter}  {title}",
        loc="left",
        fontsize=10.2,
        fontweight="bold",
        pad=10,
        linespacing=1.10,
    )


def add_arrow(
    axis,
    start,
    end,
    linewidth=1.25,
    mutation_scale=12,
) -> None:

    axis.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=mutation_scale,
            linewidth=linewidth,
            color="black",
        )
    )


def add_box(
    axis,
    x,
    y,
    width,
    height,
    text,
    fontsize=8.6,
) -> None:

    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=("round,pad=0.015," "rounding_size=0.018"),
        facecolor="white",
        edgecolor="black",
        linewidth=1.0,
    )

    axis.add_patch(patch)

    axis.text(
        x + width / 2.0,
        y + height / 2.0,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
    )


def add_tissue(
    axis,
    center,
    width,
    height,
    label,
    seed,
) -> None:

    rng = np.random.default_rng(seed)

    axis.add_patch(
        Ellipse(
            center,
            width,
            height,
            facecolor="none",
            edgecolor="black",
            linewidth=1.15,
        )
    )

    markers = (
        "o",
        "s",
        "^",
    )

    for index in range(30):

        angle = rng.uniform(
            0.0,
            2.0 * np.pi,
        )

        radius = np.sqrt(
            rng.uniform(
                0.0,
                1.0,
            )
        )

        x = center[0] + width * 0.45 * radius * np.cos(angle)

        y = center[1] + height * 0.45 * radius * np.sin(angle)

        axis.scatter(
            x,
            y,
            s=11,
            marker=markers[index % len(markers)],
            alpha=0.78,
            linewidths=0.0,
        )

    axis.text(
        center[0],
        center[1] - height * 0.64,
        label,
        ha="center",
        va="top",
        fontsize=8.1,
        fontweight="bold",
    )


def add_bezier(
    axis,
    vertices,
    linewidth=2.0,
) -> None:

    path = MplPath(
        vertices,
        [
            MplPath.MOVETO,
            MplPath.CURVE4,
            MplPath.CURVE4,
            MplPath.CURVE4,
        ],
    )

    axis.add_patch(
        PathPatch(
            path,
            fill=False,
            linewidth=linewidth,
            edgecolor="black",
        )
    )


def panel_a(
    axis,
):
    axis.set_xlim(
        0.0,
        1.0,
    )

    axis.set_ylim(
        0.0,
        1.0,
    )

    axis.axis("off")

    title = set_panel_title(
        axis,
        "A",
        "Serial spatial transcriptomes\nand the interpolation problem",
    )

    centers = (
        (0.17, 0.57),
        (0.50, 0.57),
        (0.83, 0.57),
    )

    labels = (
        r"$t_0$ observed",
        r"$t_*$ held out",
        r"$t_1$ observed",
    )

    for index, (
        center,
        label,
    ) in enumerate(
        zip(
            centers,
            labels,
        )
    ):
        add_tissue(
            axis,
            center,
            width=0.22,
            height=0.34,
            label=label,
            seed=20260827 + index,
        )

    add_arrow(
        axis,
        (0.29, 0.57),
        (0.39, 0.57),
    )

    add_arrow(
        axis,
        (0.61, 0.57),
        (0.72, 0.57),
    )

    axis.text(
        0.50,
        0.83,
        "Serial snapshots",
        ha="center",
        va="center",
        fontsize=9.0,
        fontweight="bold",
    )

    axis.text(
        0.50,
        0.17,
        ("Reconstruct the unobserved intermediate " "cell-state distribution"),
        ha="center",
        va="center",
        fontsize=8.5,
    )

    axis.text(
        0.50,
        0.09,
        "space + transcription + mass change",
        ha="center",
        va="center",
        fontsize=8.0,
    )

    return title


def panel_b(
    axis,
):
    axis.set_xlim(
        0.0,
        1.0,
    )

    axis.set_ylim(
        0.0,
        1.0,
    )

    axis.axis("off")

    title = set_panel_title(
        axis,
        "B",
        "Joint spatial-transcriptional state\nand continuous dynamics",
    )

    add_box(
        axis,
        0.04,
        0.62,
        0.20,
        0.15,
        "Spatial state\n$x$ : 2D",
    )

    add_box(
        axis,
        0.04,
        0.29,
        0.20,
        0.15,
        "Gene state\n$q$ : PCA40",
    )

    add_box(
        axis,
        0.36,
        0.44,
        0.24,
        0.19,
        (r"$z=(x,q)$" "\n" r"$2+40=42$ dimensions"),
        fontsize=9.1,
    )

    add_arrow(
        axis,
        (0.24, 0.695),
        (0.36, 0.565),
    )

    add_arrow(
        axis,
        (0.24, 0.365),
        (0.36, 0.505),
    )

    add_box(
        axis,
        0.72,
        0.66,
        0.21,
        0.13,
        (r"$v_\theta(z,t)$" "\nspatial velocity"),
        fontsize=8.2,
    )

    add_box(
        axis,
        0.72,
        0.44,
        0.21,
        0.13,
        (r"$p_\theta(z,t)$" "\ntranscriptional velocity"),
        fontsize=8.0,
    )

    add_box(
        axis,
        0.72,
        0.22,
        0.21,
        0.13,
        (r"$g_\theta(z,t)$" "\ngrowth / mass"),
        fontsize=8.2,
    )

    add_arrow(
        axis,
        (0.60, 0.575),
        (0.72, 0.725),
    )

    add_arrow(
        axis,
        (0.60, 0.535),
        (0.72, 0.505),
    )

    add_arrow(
        axis,
        (0.60, 0.485),
        (0.72, 0.285),
    )

    axis.text(
        0.48,
        0.27,
        r"$\frac{dz}{dt}=F_\theta(z,t)$",
        ha="center",
        va="center",
        fontsize=11.2,
    )

    axis.text(
        0.48,
        0.13,
        (
            "Baseline transport learns dynamics that "
            "match observed temporal distributions"
        ),
        ha="center",
        va="center",
        fontsize=8.0,
    )

    return title


def panel_c(
    axis,
):
    axis.set_xlim(
        0.0,
        1.0,
    )

    axis.set_ylim(
        0.0,
        1.0,
    )

    axis.axis("off")

    title = set_panel_title(
        axis,
        "C",
        "Same-trajectory velocity change\nis penalized along predicted paths",
    )

    axis.text(
        0.21,
        0.82,
        "Unregularized velocity field",
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
    )

    axis.text(
        0.21,
        0.75,
        "larger local velocity change",
        ha="center",
        va="center",
        fontsize=7.5,
    )

    add_bezier(
        axis,
        [
            (0.06, 0.59),
            (0.12, 0.82),
            (0.23, 0.36),
            (0.36, 0.61),
        ],
    )

    for point in (
        (0.06, 0.59),
        (0.22, 0.53),
        (0.36, 0.61),
    ):
        axis.add_patch(
            Circle(
                point,
                radius=0.013,
                facecolor="white",
                edgecolor="black",
                linewidth=0.9,
            )
        )

    add_arrow(
        axis,
        (0.405, 0.60),
        (0.515, 0.60),
        linewidth=1.5,
    )

    axis.text(
        0.46,
        0.665,
        "ChronoVCR",
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
    )

    axis.text(
        0.73,
        0.82,
        "Trajectory-regularized field",
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
    )

    axis.text(
        0.73,
        0.75,
        "smaller local velocity change",
        ha="center",
        va="center",
        fontsize=7.5,
    )

    add_bezier(
        axis,
        [
            (0.57, 0.60),
            (0.66, 0.68),
            (0.78, 0.68),
            (0.91, 0.60),
        ],
    )

    for point in (
        (0.57, 0.60),
        (0.75, 0.66),
        (0.91, 0.60),
    ):
        axis.add_patch(
            Circle(
                point,
                radius=0.013,
                facecolor="white",
                edgecolor="black",
                linewidth=0.9,
            )
        )

    axis.text(
        0.50,
        0.44,
        (
            r"$\hat z_1="
            r"\operatorname{RK2}(F_\theta,z_0,t_0,t_1)$"
        ),
        ha="center",
        va="center",
        fontsize=9.7,
    )

    axis.text(
        0.50,
        0.34,
        (
            r"$A="
            r"\frac{F_\theta(\hat z_1,t_1)-F_\theta(z_0,t_0)}"
            r"{|t_1-t_0|}$"
        ),
        ha="center",
        va="center",
        fontsize=9.7,
    )

    axis.text(
        0.50,
        0.24,
        (
            r"$\mathcal{L}_{\mathrm{chrono}}"
            r"=\mathbb{E}\left["
            r"\|A_x\|_2^2"
            r"+\alpha_{\mathrm{gene}}\|A_q\|_2^2"
            r"\right]$"
        ),
        ha="center",
        va="center",
        fontsize=9.4,
    )

    axis.text(
        0.50,
        0.15,
        (
            r"$\mathcal{L}"
            r"=\lambda_{\mathrm{match}}\mathcal{L}_{\mathrm{match}}"
            r"+\mathcal{L}_{\mathrm{WFR}}"
            r"+\lambda_{\mathrm{chrono}}\mathcal{L}_{\mathrm{chrono}}$"
        ),
        ha="center",
        va="center",
        fontsize=9.0,
    )

    axis.text(
        0.50,
        0.065,
        (
            "The penalty acts on state velocity; "
            "growth $g$ is not directly regularized"
        ),
        ha="center",
        va="center",
        fontsize=7.5,
    )

    return title


def validate_title_layout(
    figure,
    title_artists,
) -> None:

    figure.canvas.draw()

    renderer = figure.canvas.get_renderer()

    boxes = [artist.get_window_extent(renderer=renderer) for artist in title_artists]

    for index in range(len(boxes) - 1):

        if boxes[index].overlaps(boxes[index + 1]):

            raise RuntimeError("Adjacent Figure 1 panel titles overlap.")

    figure_box = figure.bbox

    for index, box in enumerate(
        boxes,
        start=1,
    ):

        if (
            box.x0 < figure_box.x0
            or box.x1 > figure_box.x1
            or box.y0 < figure_box.y0
            or box.y1 > figure_box.y1
        ):

            raise RuntimeError(f"Panel {index} title extends outside figure bounds.")

    print("LEFT_TITLE_BOUNDING_BOX_OVERLAP_CHECK=PASS")


def main() -> int:

    FIGDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 132)
    print("ChronoVCR — FIGURE 1 PUBLICATION POLISH")
    print("=" * 132)

    figure = plt.figure(
        figsize=(
            17.2,
            6.0,
        )
    )

    grid = figure.add_gridspec(
        1,
        3,
        width_ratios=(
            1.02,
            1.10,
            1.18,
        ),
        wspace=0.30,
    )

    axes = [
        figure.add_subplot(
            grid[
                0,
                index,
            ]
        )
        for index in range(3)
    ]

    titles = [
        panel_a(axes[0]),
        panel_b(axes[1]),
        panel_c(axes[2]),
    ]

    figure.subplots_adjust(
        left=0.035,
        right=0.985,
        top=0.78,
        bottom=0.08,
        wspace=0.30,
    )

    figure.suptitle(
        (
            "ChronoVCR adds trajectory-consistency regularization "
            "to continuous spatiotemporal transport"
        ),
        fontsize=14.0,
        fontweight="bold",
        y=0.955,
    )

    validate_title_layout(
        figure,
        titles,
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

        require_output(path)

        print(f"PASS: {path}")

    print()
    print("PUBLICATION VISUAL CONTRACT")
    print("-" * 132)

    print("Panel titles are shortened and explicitly wrapped.")

    print(
        "The validation uses the actual left-title Text artists "
        "returned by set_title(loc='left')."
    )

    print("Adjacent left-title bounding boxes must not overlap.")

    print(
        "Panel B spacing is expanded around the 42D state "
        "and the three learned dynamics."
    )

    print()
    print("FIGURE 1 SCIENTIFIC CONTRACT")
    print("-" * 132)

    print("A: serial spatial-transcriptomic interpolation.")

    print(
        "B: z=(x,q) contains 2D space and PCA40 transcription; "
        "the model learns v_theta, p_theta, and growth g_theta."
    )

    print(
        "C: ChronoVCR penalizes RK2 finite-difference velocity change "
        "along the same predicted state trajectory."
    )

    print("The regularizer is an inductive bias, not a physical law.")

    print("Growth g is not directly included in the ChronoVCR term.")

    print("No scientific metric was recomputed.")

    print("No model was trained.")

    print("No prediction was regenerated.")

    print("No source result was modified.")

    print("No backup was created.")

    print()
    print("FIGURE1_PUBLICATION_POLISH_STATUS=PASS")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
