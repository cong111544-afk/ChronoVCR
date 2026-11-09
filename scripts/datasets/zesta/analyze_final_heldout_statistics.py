#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from chronovcr.paths import run_root


INPUT = (
    run_root()
    / "zesta_genuine_100ep_20260821"
    / "final_400ep_heldout_metrics.tsv"
)

OUTPUT_ROOT = INPUT.parent

FOLD_OUTPUT = (
    OUTPUT_ROOT
    / "final_400ep_heldout_fold_effects_for_statistics.tsv"
)

SUMMARY_OUTPUT = (
    OUTPUT_ROOT
    / "final_400ep_heldout_hierarchical_statistics.tsv"
)


FOLDS = (
    "zf5",
    "zf10",
    "zf12",
    "zf18",
)

SEEDS = (
    42,
    123,
    2026,
    7,
    99,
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

BOOTSTRAP_REPLICATES = 50000
BOOTSTRAP_SEED = 20260823


def validate(table: pd.DataFrame) -> None:

    required = {
        "fold",
        "seed",
        "method_dir",
        *METRICS,
    }

    missing = required.difference(
        table.columns
    )

    if missing:
        raise RuntimeError(
            f"Missing columns: {sorted(missing)}"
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

    values = table[
        list(METRICS)
    ].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(values).all():
        raise RuntimeError(
            "NaN/Inf detected in held-out metrics."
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
                    f"Incomplete matched pair: "
                    f"{fold}/seed_{seed}"
                )

            if set(
                subset["method_dir"]
            ) != {
                "baseline",
                "tc_stvcr",
            }:
                raise RuntimeError(
                    f"Invalid methods: "
                    f"{fold}/seed_{seed}"
                )


def build_pair_effects(
    table: pd.DataFrame,
) -> dict[str, dict[str, np.ndarray]]:

    effects = {
        metric: {}
        for metric in METRICS
    }

    for metric in METRICS:

        for fold in FOLDS:

            fold_effects = []

            for seed in SEEDS:

                subset = table[
                    (table["fold"] == fold)
                    &
                    (table["seed"] == seed)
                ]

                baseline = float(
                    subset.loc[
                        subset["method_dir"]
                        == "baseline",
                        metric,
                    ].iloc[0]
                )

                tc = float(
                    subset.loc[
                        subset["method_dir"]
                        == "tc_stvcr",
                        metric,
                    ].iloc[0]
                )

                if baseline <= 0.0:
                    raise RuntimeError(
                        f"{fold}/seed_{seed}/"
                        f"{metric}: baseline <= 0"
                    )

                improvement = (
                    100.0
                    * (baseline - tc)
                    / baseline
                )

                fold_effects.append(
                    improvement
                )

            effects[metric][fold] = (
                np.asarray(
                    fold_effects,
                    dtype=np.float64,
                )
            )

    return effects


def hierarchical_bootstrap(
    fold_seed_effects: dict[str, np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:

    folds = list(FOLDS)

    bootstrap = np.empty(
        BOOTSTRAP_REPLICATES,
        dtype=np.float64,
    )

    for replicate in range(
        BOOTSTRAP_REPLICATES
    ):

        sampled_fold_indices = rng.integers(
            0,
            len(folds),
            size=len(folds),
        )

        sampled_fold_means = []

        for fold_index in sampled_fold_indices:

            fold = folds[
                fold_index
            ]

            seed_effects = (
                fold_seed_effects[
                    fold
                ]
            )

            sampled_seed_indices = rng.integers(
                0,
                len(seed_effects),
                size=len(seed_effects),
            )

            sampled_fold_means.append(
                float(
                    np.mean(
                        seed_effects[
                            sampled_seed_indices
                        ]
                    )
                )
            )

        bootstrap[replicate] = float(
            np.mean(
                sampled_fold_means
            )
        )

    return bootstrap


def bh_adjust(
    p_values: np.ndarray,
) -> np.ndarray:

    p_values = np.asarray(
        p_values,
        dtype=np.float64,
    )

    order = np.argsort(
        p_values
    )

    ranked = p_values[
        order
    ]

    m = len(p_values)

    adjusted = (
        ranked
        * m
        / np.arange(
            1,
            m + 1,
        )
    )

    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    adjusted = np.minimum(
        adjusted,
        1.0,
    )

    result = np.empty_like(
        adjusted
    )

    result[
        order
    ] = adjusted

    return result


def main() -> None:

    table = pd.read_csv(
        INPUT,
        sep="\t",
    )

    validate(table)

    effects = build_pair_effects(
        table
    )

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )

    fold_rows = []
    summary_rows = []

    for metric in METRICS:

        fold_means = np.asarray(
            [
                np.mean(
                    effects[metric][fold]
                )
                for fold in FOLDS
            ],
            dtype=np.float64,
        )

        for fold, value in zip(
            FOLDS,
            fold_means,
        ):
            fold_rows.append(
                {
                    "metric": metric,
                    "fold": fold,
                    "mean_improvement_pct":
                        float(value),
                    "tc_better":
                        bool(value > 0.0),
                }
            )

        bootstrap = hierarchical_bootstrap(
            effects[metric],
            rng,
        )

        ci_low, ci_high = np.quantile(
            bootstrap,
            [0.025, 0.975],
        )

        leave_one_fold_out = []

        for index in range(
            len(FOLDS)
        ):
            retained = np.delete(
                fold_means,
                index,
            )

            leave_one_fold_out.append(
                float(
                    np.mean(retained)
                )
            )

        nonzero = fold_means[
            fold_means != 0.0
        ]

        n_nonzero = len(
            nonzero
        )

        n_positive = int(
            np.sum(
                nonzero > 0.0
            )
        )

        if n_nonzero == 0:
            sign_p = 1.0
        else:
            sign_p = float(
                binomtest(
                    n_positive,
                    n_nonzero,
                    p=0.5,
                    alternative="greater",
                ).pvalue
            )

        all_pair_effects = np.concatenate(
            [
                effects[metric][fold]
                for fold in FOLDS
            ]
        )

        summary_rows.append(
            {
                "metric": metric,

                "macro_fold_mean_improvement_pct":
                    float(
                        np.mean(
                            fold_means
                        )
                    ),

                "macro_fold_median_improvement_pct":
                    float(
                        np.median(
                            fold_means
                        )
                    ),

                "between_fold_sd_pct":
                    float(
                        np.std(
                            fold_means,
                            ddof=1,
                        )
                    ),

                "folds_improved_of_4":
                    int(
                        np.sum(
                            fold_means > 0.0
                        )
                    ),

                "paired_seed_runs_improved_of_20":
                    int(
                        np.sum(
                            all_pair_effects > 0.0
                        )
                    ),

                "hierarchical_bootstrap_ci_low_pct":
                    float(ci_low),

                "hierarchical_bootstrap_ci_high_pct":
                    float(ci_high),

                "leave_one_fold_out_min_pct":
                    float(
                        np.min(
                            leave_one_fold_out
                        )
                    ),

                "leave_one_fold_out_max_pct":
                    float(
                        np.max(
                            leave_one_fold_out
                        )
                    ),

                "exact_fold_sign_test_p_one_sided":
                    sign_p,
            }
        )

    fold_table = pd.DataFrame(
        fold_rows
    )

    summary = pd.DataFrame(
        summary_rows
    )

    summary[
        "bh_fdr_q_across_7_metrics"
    ] = bh_adjust(
        summary[
            "exact_fold_sign_test_p_one_sided"
        ].to_numpy(
            dtype=np.float64
        )
    )

    fold_table.to_csv(
        FOLD_OUTPUT,
        sep="\t",
        index=False,
    )

    summary.to_csv(
        SUMMARY_OUTPUT,
        sep="\t",
        index=False,
    )

    print("=" * 124)
    print(
        "ChronoVCR FINAL HIERARCHICAL "
        "HELD-OUT STATISTICS"
    )
    print("=" * 124)

    print()
    print(
        summary.to_string(
            index=False,
            float_format=lambda x: (
                f"{x:.6f}"
            ),
        )
    )

    print()
    print(
        "Interpretation:"
    )
    print(
        "  Positive improvement = "
        "ChronoVCR lower error / better reconstruction."
    )
    print(
        "  Fold is the primary independent level."
    )
    print(
        "  Five seeds are nested computational replicates."
    )
    print(
        "  Hierarchical bootstrap CI is descriptive "
        "because only four independent folds are available."
    )
    print(
        "  With four folds, the smallest possible "
        "one-sided exact sign-test P for 4/4 wins is 0.0625."
    )
    print(
        "  Do not interpret seed-level N=20 as "
        "20 biological replicates."
    )

    print()
    print("Saved:")
    print(FOLD_OUTPUT)
    print(SUMMARY_OUTPUT)


if __name__ == "__main__":
    main()
