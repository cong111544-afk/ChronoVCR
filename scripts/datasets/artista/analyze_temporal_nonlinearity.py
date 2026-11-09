#!/usr/bin/env python3
"""Relate ARTISTA temporal nonlinearity to matched ChronoVCR effects.

The script rebuilds seed-paired effects from the held-out metric table. Random
seeds are treated as nested computational replicates; the three held-out stages
are the independent evaluation units. The resulting analysis is descriptive
and does not report a p-value from three stages.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


STAGES = ("5DPI", "10DPI", "15DPI")
METHODS = ("original_stvcr", "tc_stvcr")
SEEDS = (7, 42, 99, 123, 2026)

METRICS = (
    "gene_sliced_w1",
    "gene_rbf_mmd2",
    "gene_centroid_rmse",
    "spatial_rigid_sliced_w1",
    "spatial_rigid_chamfer",
    "spatial_rigid_sinkhorn_divergence_rmse",
    "spatial_radial_w1",
)

GENE_METRICS = (
    "gene_sliced_w1",
    "gene_rbf_mmd2",
    "gene_centroid_rmse",
)

METRIC_LABELS = {
    "gene_sliced_w1": "Gene SW1",
    "gene_rbf_mmd2": "Gene MMD²",
    "gene_centroid_rmse": "Gene centroid RMSE",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rebuild ARTISTA seed-paired effects and compare gene-domain "
            "performance with observed temporal nonlinearity."
        )
    )
    parser.add_argument("--heldout-metrics", type=Path, required=True)
    parser.add_argument("--fold-effects", type=Path, required=True)
    parser.add_argument("--nonlinearity", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_columns(
    frame: pd.DataFrame,
    columns: set[str],
    label: str,
) -> None:
    missing = columns.difference(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing columns: {', '.join(sorted(missing))}")


def load_inputs(args: argparse.Namespace) -> tuple[pd.DataFrame, ...]:
    input_paths = (args.heldout_metrics, args.fold_effects, args.nonlinearity)
    missing = [str(path) for path in input_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing input files: " + ", ".join(missing))

    heldout = pd.read_csv(args.heldout_metrics, sep="\t")
    fold_effects = pd.read_csv(args.fold_effects, sep="\t")
    nonlinearity = pd.read_csv(args.nonlinearity, sep="\t")

    require_columns(
        heldout,
        {"fold", "method", "seed", "n_prediction", "n_truth", *METRICS},
        "held-out metric table",
    )
    require_columns(
        fold_effects,
        {
            "fold",
            "metric",
            "fold_improvement_percent",
            "seed_pairs_improved",
            "seed_pairs_total",
        },
        "fold-effect table",
    )
    require_columns(
        nonlinearity,
        {
            "target_stage",
            "annotation_total_variation",
            "annotation_jensen_shannon_bits",
        },
        "nonlinearity table",
    )
    return heldout, fold_effects, nonlinearity


def validate_run_grid(heldout: pd.DataFrame) -> None:
    expected = {
        (stage, method, seed)
        for stage in STAGES
        for method in METHODS
        for seed in SEEDS
    }
    observed = set(
        heldout[["fold", "method", "seed"]].itertuples(index=False, name=None)
    )
    if observed != expected:
        raise ValueError(
            f"Incomplete run grid; missing={sorted(expected - observed)}; "
            f"extra={sorted(observed - expected)}"
        )
    if heldout.duplicated(["fold", "method", "seed"]).any():
        raise ValueError("Duplicate fold/method/seed rows")
    if len(heldout) != 30:
        raise ValueError(f"Expected 30 held-out rows; found {len(heldout)}")


def rebuild_paired_effects(heldout: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for stage in STAGES:
        stage_data = heldout.loc[heldout["fold"].eq(stage)].set_index(
            ["method", "seed"]
        )
        for seed in SEEDS:
            for metric in METRICS:
                original = float(stage_data.loc[("original_stvcr", seed), metric])
                tc_value = float(stage_data.loc[("tc_stvcr", seed), metric])
                if not np.isfinite(original) or not np.isfinite(tc_value):
                    raise ValueError(f"Non-finite value at {stage}/{seed}/{metric}")
                if original <= 0.0 or tc_value <= 0.0:
                    raise ValueError(f"Non-positive error at {stage}/{seed}/{metric}")
                improvement = 100.0 * (original - tc_value) / original
                rows.append(
                    {
                        "fold": stage,
                        "seed": seed,
                        "metric": metric,
                        "original": original,
                        "tc": tc_value,
                        "improvement_percent": improvement,
                        "tc_better": bool(tc_value < original),
                    }
                )
    result = pd.DataFrame(rows)
    if len(result) != 105:
        raise ValueError(f"Expected 105 paired effects; found {len(result)}")
    return result


def summarize_effects(
    paired: pd.DataFrame,
    stored_fold_effects: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for stage in STAGES:
        for metric in METRICS:
            block = paired.loc[
                paired["fold"].eq(stage) & paired["metric"].eq(metric)
            ].sort_values("seed")
            if len(block) != 5:
                raise ValueError(f"{stage}/{metric}: expected five seed pairs")

            original_mean = float(block["original"].mean())
            tc_mean = float(block["tc"].mean())
            fold_improvement = 100.0 * (original_mean - tc_mean) / original_mean
            effects = block["improvement_percent"].to_numpy(dtype=float)
            improved_count = int((effects > 0.0).sum())

            stored = stored_fold_effects.loc[
                stored_fold_effects["fold"].eq(stage)
                & stored_fold_effects["metric"].eq(metric)
            ]
            if len(stored) != 1:
                raise ValueError(f"{stage}/{metric}: stored fold row is not unique")
            stored = stored.iloc[0]
            if not np.isclose(
                fold_improvement,
                float(stored["fold_improvement_percent"]),
                rtol=1e-10,
                atol=1e-10,
            ):
                raise ValueError(f"{stage}/{metric}: fold improvement mismatch")
            if improved_count != int(stored["seed_pairs_improved"]):
                raise ValueError(f"{stage}/{metric}: seed count mismatch")

            rows.append(
                {
                    "fold": stage,
                    "metric": metric,
                    "domain": "gene" if metric.startswith("gene_") else "spatial",
                    "seed_pairs_improved": improved_count,
                    "seed_pairs_total": 5,
                    "all_five_seeds_improved": improved_count == 5,
                    "majority_seeds_improved": improved_count >= 3,
                    "mean_seed_pair_improvement_percent": float(effects.mean()),
                    "median_seed_pair_improvement_percent": float(np.median(effects)),
                    "seed_pair_sd_percent": float(effects.std(ddof=1)),
                    "min_seed_improvement_percent": float(effects.min()),
                    "max_seed_improvement_percent": float(effects.max()),
                    "fold_improvement_percent": fold_improvement,
                    "fold_tc_better": fold_improvement > 0.0,
                }
            )
    return pd.DataFrame(rows)


def summarize_stage_trends(summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for metric in METRICS:
        block = summary.loc[summary["metric"].eq(metric)].set_index("fold").reindex(STAGES)
        effects = block["fold_improvement_percent"].to_numpy(dtype=float)
        seed_counts = block["seed_pairs_improved"].to_numpy(dtype=int)
        rows.append(
            {
                "metric": metric,
                "domain": "gene" if metric.startswith("gene_") else "spatial",
                "improvement_5DPI": effects[0],
                "improvement_10DPI": effects[1],
                "improvement_15DPI": effects[2],
                "strictly_decreasing_fold_benefit": bool(
                    effects[0] > effects[1] > effects[2]
                ),
                "seed_pairs_improved_5DPI": int(seed_counts[0]),
                "seed_pairs_improved_10DPI": int(seed_counts[1]),
                "seed_pairs_improved_15DPI": int(seed_counts[2]),
            }
        )
    return pd.DataFrame(rows)


def build_alignment_table(
    summary: pd.DataFrame,
    nonlinearity: pd.DataFrame,
) -> pd.DataFrame:
    stage_nonlinearity = (
        nonlinearity.loc[nonlinearity["target_stage"].isin(STAGES)]
        .set_index("target_stage")
        .reindex(STAGES)
    )
    if stage_nonlinearity[
        ["annotation_total_variation", "annotation_jensen_shannon_bits"]
    ].isna().any().any():
        raise ValueError("Missing nonlinearity values for one or more target stages")

    total_variation = stage_nonlinearity["annotation_total_variation"].to_numpy()
    jensen_shannon = stage_nonlinearity["annotation_jensen_shannon_bits"].to_numpy()
    if not (total_variation[0] < total_variation[1] < total_variation[2]):
        raise ValueError("Annotation total variation is not strictly increasing")
    if not (jensen_shannon[0] < jensen_shannon[1] < jensen_shannon[2]):
        raise ValueError("Annotation Jensen-Shannon divergence is not strictly increasing")

    rows: list[dict[str, object]] = []
    for stage in STAGES:
        for metric in GENE_METRICS:
            effect = summary.loc[
                summary["fold"].eq(stage) & summary["metric"].eq(metric)
            ]
            if len(effect) != 1:
                raise ValueError(f"{stage}/{metric}: summary row is not unique")
            effect = effect.iloc[0]
            rows.append(
                {
                    "stage": stage,
                    "metric": metric,
                    "metric_label": METRIC_LABELS[metric],
                    "annotation_total_variation": float(
                        stage_nonlinearity.loc[stage, "annotation_total_variation"]
                    ),
                    "annotation_jensen_shannon_bits": float(
                        stage_nonlinearity.loc[
                            stage, "annotation_jensen_shannon_bits"
                        ]
                    ),
                    "tc_fold_improvement_percent": float(
                        effect["fold_improvement_percent"]
                    ),
                    "seed_pairs_improved": int(effect["seed_pairs_improved"]),
                    "seed_pairs_total": int(effect["seed_pairs_total"]),
                    "min_seed_improvement_percent": float(
                        effect["min_seed_improvement_percent"]
                    ),
                    "max_seed_improvement_percent": float(
                        effect["max_seed_improvement_percent"]
                    ),
                    "independent_unit": "held-out stage",
                    "seed_role": "nested computational replicate",
                    "claim_level": "descriptive stage-level alignment",
                }
            )

    alignment = pd.DataFrame(rows)
    for metric in GENE_METRICS:
        effects = (
            alignment.loc[alignment["metric"].eq(metric)]
            .set_index("stage")
            .reindex(STAGES)["tc_fold_improvement_percent"]
            .to_numpy()
        )
        if not (effects[0] > effects[1] > effects[2]):
            raise ValueError(f"{metric}: benefit is not strictly decreasing")
    return alignment


def draw_figure(
    alignment: pd.DataFrame,
    paired: pd.DataFrame,
    output_stem: Path,
    dpi: int,
) -> None:
    stage_x = {"5DPI": 0, "10DPI": 1, "15DPI": 2}
    metric_offsets = {
        "gene_sliced_w1": -0.12,
        "gene_rbf_mmd2": 0.0,
        "gene_centroid_rmse": 0.12,
    }
    markers = {
        "gene_sliced_w1": "o",
        "gene_rbf_mmd2": "s",
        "gene_centroid_rmse": "^",
    }
    colors = dict(zip(GENE_METRICS, ("#2878B5", "#F17619", "#2B9A3E")))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), constrained_layout=True)

    stage_table = alignment.drop_duplicates("stage").set_index("stage").reindex(STAGES)
    axes[0].plot(
        np.arange(len(STAGES)),
        stage_table["annotation_total_variation"].to_numpy(),
        marker="o",
        linewidth=2,
        color="#2878B5",
    )
    axes[0].set_xticks(range(3), ("5 DPI", "10 DPI", "15 DPI"))
    axes[0].set_ylabel("Annotation nonlinearity\n(total variation)")
    axes[0].set_title("Observed ARTISTA temporal nonlinearity")

    for metric in GENE_METRICS:
        metric_alignment = (
            alignment.loc[alignment["metric"].eq(metric)]
            .set_index("stage")
            .reindex(STAGES)
        )
        line_x = np.asarray(
            [stage_x[stage] + metric_offsets[metric] for stage in STAGES]
        )
        axes[1].plot(
            line_x,
            metric_alignment["tc_fold_improvement_percent"].to_numpy(),
            marker=markers[metric],
            linewidth=1.8,
            color=colors[metric],
            label=METRIC_LABELS[metric],
            zorder=3,
        )
        for stage in STAGES:
            values = paired.loc[
                paired["metric"].eq(metric) & paired["fold"].eq(stage),
                "improvement_percent",
            ].sort_values().to_numpy()
            jitter = np.linspace(-0.025, 0.025, len(values))
            point_x = stage_x[stage] + metric_offsets[metric] + jitter
            axes[1].scatter(
                point_x,
                values,
                s=23,
                marker=markers[metric],
                facecolors="none",
                edgecolors=colors[metric],
                linewidths=0.8,
                zorder=2,
            )

    axes[1].axhline(0.0, color="#888888", linestyle="--", linewidth=0.9)
    axes[1].set_xticks(range(3), ("5 DPI", "10 DPI", "15 DPI"))
    axes[1].set_ylabel("ChronoVCR improvement over original stVCR (%)")
    axes[1].set_title("Five-seed gene-domain robustness")
    axes[1].legend(frameon=False, fontsize=8)

    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)

    fig.savefig(output_stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    heldout, stored_fold_effects, nonlinearity = load_inputs(args)
    validate_run_grid(heldout)
    paired = rebuild_paired_effects(heldout)
    summary = summarize_effects(paired, stored_fold_effects)
    trends = summarize_stage_trends(summary)
    alignment = build_alignment_table(summary, nonlinearity)

    paired.to_csv(args.output_dir / "per_seed_effects.tsv", sep="\t", index=False)
    summary.to_csv(args.output_dir / "five_seed_summary.tsv", sep="\t", index=False)
    trends.to_csv(args.output_dir / "stage_trends.tsv", sep="\t", index=False)
    alignment.to_csv(args.output_dir / "algorithm_biology_alignment.tsv", sep="\t", index=False)
    draw_figure(
        alignment,
        paired,
        args.output_dir / "temporal_nonlinearity_robustness",
        args.dpi,
    )

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "formal_runs": 30,
        "matched_seed_pairs_per_stage_and_metric": 5,
        "independent_evaluation_units": ["5DPI", "10DPI", "15DPI"],
        "random_seed_role": "nested computational replicate",
        "inferential_p_value_reported": False,
        "causal_over_regularization_claimed": False,
        "model_training_performed": False,
        "input_sha256": {
            "heldout_metrics": sha256(args.heldout_metrics),
            "fold_effects": sha256(args.fold_effects),
            "nonlinearity": sha256(args.nonlinearity),
        },
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Validated {len(heldout)} formal runs and {len(paired)} paired effects")
    print(alignment.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
