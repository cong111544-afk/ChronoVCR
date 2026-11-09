from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


RUN_DIR = Path(
    "tc_results/"
    "synthetic_ground_truth_v2_irregular_isolation_ablation"
)

RUNS_FILE = RUN_DIR / "synthetic_v2_runs.csv"
FIG_DIR = RUN_DIR / "figures"

FIG_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


MODEL_ORDER = [
    "tc",
    "spatial_tc",
    "isolated_spatial_tc",
]

MODEL_LABELS = {
    "tc": "Full TC",
    "spatial_tc": "Spatial TC",
    "isolated_spatial_tc": "Isolated spatial TC",
}

MODEL_COLORS = {
    "tc": "#4C78A8",
    "spatial_tc": "#F58518",
    "isolated_spatial_tc": "#54A24B",
}


METRICS_A = [
    ("spatial_velocity_rmse", "Spatial velocity"),
    ("spatial_trajectory_rmse", "Spatial trajectory"),
    ("endpoint_spatial_rmse", "Spatial endpoint"),
    ("gene_velocity_rmse", "Gene velocity"),
    ("gene_trajectory_rmse", "Gene trajectory"),
    ("state_velocity_rmse", "Joint-state velocity"),
    ("state_trajectory_rmse", "Joint-state trajectory"),
    ("endpoint_state_rmse", "Joint-state endpoint"),
]

METRICS_B = [
    ("gene_velocity_rmse", "Gene velocity"),
    ("gene_trajectory_rmse", "Gene trajectory"),
    ("state_velocity_rmse", "Joint-state velocity"),
    ("state_trajectory_rmse", "Joint-state trajectory"),
    ("endpoint_gene_rmse", "Gene endpoint"),
    ("endpoint_state_rmse", "Joint-state endpoint"),
]


mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
    }
)


def load_results():
    if not RUNS_FILE.exists():
        raise FileNotFoundError(
            f"Missing result file: {RUNS_FILE}"
        )

    df = pd.read_csv(RUNS_FILE)

    expected_models = {
        "baseline",
        "tc",
        "spatial_tc",
        "isolated_spatial_tc",
    }

    expected_seeds = {
        701,
        702,
        703,
    }

    if set(df["model"]) != expected_models:
        raise RuntimeError(
            f"Unexpected models: {sorted(df['model'].unique())}"
        )

    if set(df["seed"]) != expected_seeds:
        raise RuntimeError(
            f"Unexpected seeds: {sorted(df['seed'].unique())}"
        )

    if len(df) != 12:
        raise RuntimeError(
            f"Expected 12 runs, found {len(df)}."
        )

    return df


def model_table(df, model):
    return (
        df.loc[df["model"] == model]
        .set_index("seed")
        .sort_index()
    )


def improvement_vs_baseline(
    baseline,
    method,
    metric,
):
    return (
        (baseline[metric] - method[metric])
        / baseline[metric]
        * 100.0
    )


def isolation_gain(
    spatial,
    isolated,
    metric,
):
    return (
        (spatial[metric] - isolated[metric])
        / spatial[metric]
        * 100.0
    )


def style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(
        axis="x",
        linewidth=0.45,
        alpha=0.22,
        zorder=0,
    )


def panel_a(
    ax,
    baseline,
    models,
):
    y = np.arange(len(METRICS_A))

    offsets = {
        "tc": -0.22,
        "spatial_tc": 0.00,
        "isolated_spatial_tc": 0.22,
    }

    for model_name in MODEL_ORDER:
        table = models[model_name]
        means = []
        sds = []

        for metric, _ in METRICS_A:
            values = improvement_vs_baseline(
                baseline,
                table,
                metric,
            )

            means.append(values.mean())
            sds.append(values.std(ddof=1))

        means = np.asarray(means)
        sds = np.asarray(sds)

        yy = y + offsets[model_name]

        ax.errorbar(
            means,
            yy,
            xerr=sds,
            fmt="o",
            markersize=4.3,
            markeredgewidth=0.6,
            capsize=2.0,
            linewidth=0.9,
            color=MODEL_COLORS[model_name],
            label=MODEL_LABELS[model_name],
            zorder=4,
        )

        for i, (metric, _) in enumerate(METRICS_A):
            seed_values = improvement_vs_baseline(
                baseline,
                table,
                metric,
            ).to_numpy()

            ax.scatter(
                seed_values,
                np.full(
                    seed_values.shape,
                    yy[i],
                ),
                s=9,
                alpha=0.30,
                color=MODEL_COLORS[model_name],
                linewidths=0,
                zorder=3,
            )

    ax.axvline(
        0.0,
        linewidth=0.9,
        color="0.25",
        zorder=1,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(
        [label for _, label in METRICS_A]
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Improvement relative to baseline (%)"
    )

    ax.set_title(
        "Ground-truth recovery under irregular sampling",
        loc="left",
        pad=7,
    )

    ax.legend(
        frameon=False,
        loc="lower right",
        handletextpad=0.5,
    )

    style_axis(ax)


def panel_b(
    ax,
    spatial,
    isolated,
):
    y = np.arange(len(METRICS_B))

    for i, (metric, label) in enumerate(METRICS_B):
        values = isolation_gain(
            spatial,
            isolated,
            metric,
        )

        for seed, value in values.items():
            ax.scatter(
                value,
                i,
                s=24,
                facecolor=MODEL_COLORS[
                    "isolated_spatial_tc"
                ],
                edgecolor="white",
                linewidth=0.5,
                alpha=0.70,
                zorder=3,
            )

        mean_value = values.mean()

        ax.scatter(
            mean_value,
            i,
            marker="D",
            s=34,
            facecolor="black",
            edgecolor="white",
            linewidth=0.6,
            zorder=5,
        )

    ax.axvline(
        0.0,
        linewidth=0.9,
        color="0.25",
        zorder=1,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(
        [label for _, label in METRICS_B]
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Gain from gradient isolation (%)"
    )

    ax.set_title(
        "Direct effect of blocking cross-modal gradients",
        loc="left",
        pad=7,
    )

    style_axis(ax)


def panel_c(
    ax,
    baseline,
    models,
):
    for model_name in MODEL_ORDER:
        table = models[model_name]

        spatial_gain = improvement_vs_baseline(
            baseline,
            table,
            "spatial_trajectory_rmse",
        )

        state_gain = improvement_vs_baseline(
            baseline,
            table,
            "state_trajectory_rmse",
        )

        ax.scatter(
            spatial_gain,
            state_gain,
            s=22,
            alpha=0.28,
            color=MODEL_COLORS[model_name],
            linewidths=0,
            zorder=2,
        )

        x_mean = spatial_gain.mean()
        y_mean = state_gain.mean()

        ax.scatter(
            x_mean,
            y_mean,
            s=62,
            color=MODEL_COLORS[model_name],
            edgecolor="white",
            linewidth=0.8,
            zorder=4,
        )

        ax.annotate(
            MODEL_LABELS[model_name],
            xy=(x_mean, y_mean),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=7.2,
        )

    ax.scatter(
        0.0,
        0.0,
        marker="X",
        s=46,
        color="0.25",
        zorder=5,
    )

    ax.annotate(
        "Baseline",
        xy=(0.0, 0.0),
        xytext=(5, 4),
        textcoords="offset points",
        fontsize=7.2,
    )

    ax.axhline(
        0.0,
        linewidth=0.8,
        color="0.35",
        zorder=0,
    )

    ax.axvline(
        0.0,
        linewidth=0.8,
        color="0.35",
        zorder=0,
    )

    ax.set_xlabel(
        "Spatial trajectory improvement (%)"
    )

    ax.set_ylabel(
        "Joint-state trajectory improvement (%)"
    )

    ax.set_title(
        "Spatial-state recovery trade-off",
        loc="left",
        pad=7,
    )

    ax.grid(
        linewidth=0.45,
        alpha=0.20,
        zorder=0,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def write_source_data(
    baseline,
    models,
    spatial,
    isolated,
):
    rows = []

    for model_name in MODEL_ORDER:
        table = models[model_name]

        for metric, label in METRICS_A:
            values = improvement_vs_baseline(
                baseline,
                table,
                metric,
            )

            for seed, value in values.items():
                rows.append(
                    {
                        "panel": "A",
                        "method": model_name,
                        "seed": seed,
                        "metric": metric,
                        "metric_label": label,
                        "value": value,
                        "value_definition":
                            "percent improvement vs baseline",
                    }
                )

    for metric, label in METRICS_B:
        values = isolation_gain(
            spatial,
            isolated,
            metric,
        )

        for seed, value in values.items():
            rows.append(
                {
                    "panel": "B",
                    "method":
                        "isolated_spatial_tc_vs_spatial_tc",
                    "seed": seed,
                    "metric": metric,
                    "metric_label": label,
                    "value": value,
                    "value_definition":
                        "percent improvement from gradient isolation",
                }
            )

    source = pd.DataFrame(rows)

    source.to_csv(
        FIG_DIR / "Fig_isolation_ablation_source_data.tsv",
        sep="\t",
        index=False,
    )


def main():
    df = load_results()

    baseline = model_table(
        df,
        "baseline",
    )

    models = {
        model_name: model_table(
            df,
            model_name,
        )
        for model_name in MODEL_ORDER
    }

    spatial = models["spatial_tc"]
    isolated = models["isolated_spatial_tc"]

    fig = plt.figure(
        figsize=(7.15, 6.15),
        constrained_layout=False,
    )

    gs = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.55, 1.0],
        height_ratios=[1.0, 1.0],
        left=0.11,
        right=0.98,
        bottom=0.10,
        top=0.95,
        wspace=0.46,
        hspace=0.48,
    )

    ax_a = fig.add_subplot(
        gs[:, 0]
    )

    ax_b = fig.add_subplot(
        gs[0, 1]
    )

    ax_c = fig.add_subplot(
        gs[1, 1]
    )

    panel_a(
        ax_a,
        baseline,
        models,
    )

    panel_b(
        ax_b,
        spatial,
        isolated,
    )

    panel_c(
        ax_c,
        baseline,
        models,
    )

    for label, ax in zip(
        ["A", "B", "C"],
        [ax_a, ax_b, ax_c],
    ):
        ax.text(
            -0.15,
            1.055,
            label,
            transform=ax.transAxes,
            fontsize=11,
            fontweight="bold",
            va="top",
            ha="left",
        )

    pdf_file = (
        FIG_DIR /
        "Fig_isolation_ablation.pdf"
    )

    svg_file = (
        FIG_DIR /
        "Fig_isolation_ablation.svg"
    )

    png_file = (
        FIG_DIR /
        "Fig_isolation_ablation_preview.png"
    )

    fig.savefig(
        pdf_file,
        format="pdf",
        bbox_inches="tight",
        metadata={
            "Title":
                "ChronoVCR cross-modal gradient isolation ablation",
            "Creator":
                "matplotlib",
        },
    )

    fig.savefig(
        svg_file,
        format="svg",
        bbox_inches="tight",
    )

    fig.savefig(
        png_file,
        dpi=600,
        bbox_inches="tight",
    )

    plt.close(fig)

    write_source_data(
        baseline,
        models,
        spatial,
        isolated,
    )

    print("Figure written:")
    print(" ", pdf_file)
    print(" ", svg_file)
    print(" ", png_file)

    print()
    print(
        "Vector PDF:",
        pdf_file.exists(),
    )

    print(
        "Source data:",
        (
            FIG_DIR /
            "Fig_isolation_ablation_source_data.tsv"
        ).exists(),
    )

    print()
    print(
        "ISOLATION ABLATION FIGURE: PASS"
    )


if __name__ == "__main__":
    main()
