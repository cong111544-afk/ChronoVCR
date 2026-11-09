#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from chronovcr.paths import run_root


INPUT = (
    run_root()
    / "zesta_genuine_100ep_20260821"
    / "final_400ep_heldout_metrics.tsv"
)

OUTPUT_ROOT = INPUT.parent

PAIR_OUTPUT = (
    OUTPUT_ROOT
    / "final_400ep_heldout_paired_effects.tsv"
)

FOLD_OUTPUT = (
    OUTPUT_ROOT
    / "final_400ep_heldout_fold_summary.tsv"
)

MACRO_OUTPUT = (
    OUTPUT_ROOT
    / "final_400ep_heldout_macro_summary.tsv"
)


FOLDS = ("zf5", "zf10", "zf12", "zf18")
SEEDS = (42, 123, 2026, 7, 99)

METRICS = (
    "gene_sliced_w1",
    "gene_rbf_mmd2",
    "gene_centroid_rmse",
    "spatial_rigid_sliced_w1",
    "spatial_rigid_chamfer",
    "spatial_rigid_sinkhorn_divergence_rmse",
    "spatial_radial_w1",
)


def validate(table: pd.DataFrame) -> None:

    required = {
        "fold",
        "seed",
        "method_dir",
        *METRICS,
    }

    missing = required.difference(table.columns)

    if missing:
        raise RuntimeError(
            f"Missing required columns: {sorted(missing)}"
        )

    if len(table) != 40:
        raise RuntimeError(
            f"Expected 40 rows, found {len(table)}"
        )

    if set(table["fold"]) != set(FOLDS):
        raise RuntimeError(
            "Unexpected fold set."
        )

    if set(table["seed"]) != set(SEEDS):
        raise RuntimeError(
            "Unexpected seed set."
        )

    if set(table["method_dir"]) != {
        "baseline",
        "tc_stvcr",
    }:
        raise RuntimeError(
            "Unexpected method set."
        )

    values = table[list(METRICS)].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(values).all():
        raise RuntimeError(
            "NaN/Inf detected in formal metrics."
        )

    if np.any(values < 0.0):
        raise RuntimeError(
            "Negative distance detected."
        )

    for fold in FOLDS:
        for seed in SEEDS:

            subset = table[
                (table["fold"] == fold)
                &
                (table["seed"] == seed)
            ]

            if len(subset) != 2:
                raise RuntimeError(
                    f"Incomplete pair: {fold}/seed_{seed}"
                )

            if set(subset["method_dir"]) != {
                "baseline",
                "tc_stvcr",
            }:
                raise RuntimeError(
                    f"Invalid method pair: {fold}/seed_{seed}"
                )


def build_pairs(table: pd.DataFrame) -> pd.DataFrame:

    rows = []

    for fold in FOLDS:
        for seed in SEEDS:

            subset = table[
                (table["fold"] == fold)
                &
                (table["seed"] == seed)
            ]

            baseline = subset[
                subset["method_dir"] == "baseline"
            ].iloc[0]

            tc = subset[
                subset["method_dir"] == "tc_stvcr"
            ].iloc[0]

            row = {
                "fold": fold,
                "seed": seed,
            }

            for metric in METRICS:

                b = float(baseline[metric])
                t = float(tc[metric])

                if b <= 0.0:
                    raise RuntimeError(
                        f"{fold}/seed_{seed}/{metric}: "
                        "baseline metric must be positive."
                    )

                row[f"{metric}_baseline"] = b
                row[f"{metric}_tc_stvcr"] = t

                row[f"{metric}_delta"] = (
                    t - b
                )

                row[f"{metric}_improvement_pct"] = (
                    100.0 * (b - t) / b
                )

                row[f"{metric}_tc_better"] = (
                    t < b
                )

            rows.append(row)

    return pd.DataFrame(rows)


def build_fold_summary(
    pairs: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    for fold in FOLDS:

        subset = pairs[
            pairs["fold"] == fold
        ]

        for metric in METRICS:

            improvements = subset[
                f"{metric}_improvement_pct"
            ].to_numpy(dtype=np.float64)

            baseline = subset[
                f"{metric}_baseline"
            ].to_numpy(dtype=np.float64)

            tc = subset[
                f"{metric}_tc_stvcr"
            ].to_numpy(dtype=np.float64)

            rows.append(
                {
                    "fold": fold,
                    "metric": metric,

                    "baseline_mean":
                        float(np.mean(baseline)),

                    "baseline_sd":
                        float(
                            np.std(
                                baseline,
                                ddof=1,
                            )
                        ),

                    "tc_stvcr_mean":
                        float(np.mean(tc)),

                    "tc_stvcr_sd":
                        float(
                            np.std(
                                tc,
                                ddof=1,
                            )
                        ),

                    "paired_improvement_mean_pct":
                        float(
                            np.mean(improvements)
                        ),

                    "paired_improvement_median_pct":
                        float(
                            np.median(improvements)
                        ),

                    "paired_improvement_sd_pct":
                        float(
                            np.std(
                                improvements,
                                ddof=1,
                            )
                        ),

                    "tc_wins_of_5":
                        int(
                            np.sum(
                                improvements > 0.0
                            )
                        ),

                    "tc_losses_of_5":
                        int(
                            np.sum(
                                improvements < 0.0
                            )
                        ),
                }
            )

    return pd.DataFrame(rows)


def build_macro_summary(
    fold_summary: pd.DataFrame,
    pairs: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    for metric in METRICS:

        fold_effects = fold_summary[
            fold_summary["metric"] == metric
        ]["paired_improvement_mean_pct"].to_numpy(
            dtype=np.float64
        )

        pair_effects = pairs[
            f"{metric}_improvement_pct"
        ].to_numpy(
            dtype=np.float64
        )

        rows.append(
            {
                "metric": metric,

                "macro_fold_mean_improvement_pct":
                    float(
                        np.mean(fold_effects)
                    ),

                "macro_fold_median_improvement_pct":
                    float(
                        np.median(fold_effects)
                    ),

                "between_fold_sd_pct":
                    float(
                        np.std(
                            fold_effects,
                            ddof=1,
                        )
                    ),

                "folds_improved_of_4":
                    int(
                        np.sum(
                            fold_effects > 0.0
                        )
                    ),

                "paired_runs_improved_of_20":
                    int(
                        np.sum(
                            pair_effects > 0.0
                        )
                    ),

                "paired_runs_worsened_of_20":
                    int(
                        np.sum(
                            pair_effects < 0.0
                        )
                    ),

                "min_pair_improvement_pct":
                    float(
                        np.min(pair_effects)
                    ),

                "max_pair_improvement_pct":
                    float(
                        np.max(pair_effects)
                    ),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:

    table = pd.read_csv(
        INPUT,
        sep="\t",
    )

    validate(table)

    pairs = build_pairs(table)

    fold_summary = build_fold_summary(
        pairs
    )

    macro_summary = build_macro_summary(
        fold_summary,
        pairs,
    )

    pairs.to_csv(
        PAIR_OUTPUT,
        sep="\t",
        index=False,
    )

    fold_summary.to_csv(
        FOLD_OUTPUT,
        sep="\t",
        index=False,
    )

    macro_summary.to_csv(
        MACRO_OUTPUT,
        sep="\t",
        index=False,
    )

    print("=" * 108)
    print("ChronoVCR FINAL ZESTA HELD-OUT SUMMARY")
    print("=" * 108)

    print()
    print("MACRO SUMMARY")
    print()

    print(
        macro_summary.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.3f}"
            ),
        )
    )

    print()
    print("FOLD-LEVEL MEAN IMPROVEMENT (%)")
    print()

    display = (
        fold_summary.pivot(
            index="fold",
            columns="metric",
            values="paired_improvement_mean_pct",
        )
        .loc[list(FOLDS), list(METRICS)]
    )

    print(
        display.to_string(
            float_format=lambda value: (
                f"{value:+.3f}"
            )
        )
    )

    print()
    print(
        "Positive values = ChronoVCR better."
    )

    print(
        "Seed replicates are summarized within fold; "
        "they are not treated as independent biological replicates."
    )

    print()
    print("Saved:")
    print(PAIR_OUTPUT)
    print(FOLD_OUTPUT)
    print(MACRO_OUTPUT)


if __name__ == "__main__":
    main()
