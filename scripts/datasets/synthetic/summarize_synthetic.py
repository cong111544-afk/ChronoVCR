from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


RUN_FILE = Path(
    "tc_results/synthetic_ground_truth_v2/"
    "synthetic_v2_runs.csv"
)

OUTPUT_FILE = Path(
    "tc_results/synthetic_ground_truth_v2/"
    "synthetic_v2_paired_comparison.csv"
)


LOWER_IS_BETTER = (
    "match_mean",
    "spatial_velocity_rmse",
    "gene_velocity_rmse",
    "state_velocity_rmse",
    "spatial_trajectory_rmse",
    "gene_trajectory_rmse",
    "state_trajectory_rmse",
    "endpoint_spatial_rmse",
    "endpoint_gene_rmse",
    "endpoint_state_rmse",
)


HIGHER_IS_BETTER = (
    "spatial_velocity_cosine",
    "state_velocity_cosine",
)


def load_runs() -> pd.DataFrame:
    if not RUN_FILE.exists():
        raise FileNotFoundError(
            f"Result file not found: {RUN_FILE}"
        )

    runs = pd.read_csv(
        RUN_FILE
    )

    required = {
        "seed",
        "model",
        *LOWER_IS_BETTER,
        *HIGHER_IS_BETTER,
    }

    missing = (
        required
        - set(runs.columns)
    )

    if missing:
        raise ValueError(
            "Missing columns: "
            + ", ".join(
                sorted(missing)
            )
        )

    return runs


def paired_table(
    runs: pd.DataFrame,
) -> pd.DataFrame:
    baseline = (
        runs.loc[
            runs["model"] == "baseline"
        ]
        .set_index("seed")
        .sort_index()
    )

    tc = (
        runs.loc[
            runs["model"] == "tc"
        ]
        .set_index("seed")
        .sort_index()
    )

    if not baseline.index.equals(
        tc.index
    ):
        raise ValueError(
            "Baseline and TC seeds do not match."
        )

    records = []

    for metric in LOWER_IS_BETTER:
        base_values = baseline[
            metric
        ].to_numpy(
            dtype=float
        )

        tc_values = tc[
            metric
        ].to_numpy(
            dtype=float
        )

        delta = (
            tc_values
            - base_values
        )

        relative = (
            delta
            /
            base_values
            *
            100.0
        )

        records.append(
            {
                "metric":
                    metric,

                "direction":
                    "lower_is_better",

                "baseline_mean":
                    np.mean(
                        base_values
                    ),

                "tc_mean":
                    np.mean(
                        tc_values
                    ),

                "mean_delta":
                    np.mean(
                        delta
                    ),

                "mean_relative_change_pct":
                    np.mean(
                        relative
                    ),

                "tc_better_seeds":
                    int(
                        np.sum(
                            tc_values
                            <
                            base_values
                        )
                    ),

                "tc_worse_seeds":
                    int(
                        np.sum(
                            tc_values
                            >
                            base_values
                        )
                    ),

                "n_seeds":
                    len(
                        base_values
                    ),
            }
        )

    for metric in HIGHER_IS_BETTER:
        base_values = baseline[
            metric
        ].to_numpy(
            dtype=float
        )

        tc_values = tc[
            metric
        ].to_numpy(
            dtype=float
        )

        delta = (
            tc_values
            - base_values
        )

        records.append(
            {
                "metric":
                    metric,

                "direction":
                    "higher_is_better",

                "baseline_mean":
                    np.mean(
                        base_values
                    ),

                "tc_mean":
                    np.mean(
                        tc_values
                    ),

                "mean_delta":
                    np.mean(
                        delta
                    ),

                "mean_relative_change_pct":
                    np.nan,

                "tc_better_seeds":
                    int(
                        np.sum(
                            tc_values
                            >
                            base_values
                        )
                    ),

                "tc_worse_seeds":
                    int(
                        np.sum(
                            tc_values
                            <
                            base_values
                        )
                    ),

                "n_seeds":
                    len(
                        base_values
                    ),
            }
        )

    return pd.DataFrame(
        records
    )


def main():
    runs = load_runs()

    comparison = paired_table(
        runs
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print()
    print(
        "Synthetic V2 paired comparison"
    )

    print(
        "=" * 104
    )

    columns = [
        "metric",
        "baseline_mean",
        "tc_mean",
        "mean_delta",
        "mean_relative_change_pct",
        "tc_better_seeds",
        "tc_worse_seeds",
    ]

    print(
        comparison[
            columns
        ].to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.6g}"
            ),
        )
    )

    print()
    print(
        "Saved:",
        OUTPUT_FILE
    )


if __name__ == "__main__":
    main()