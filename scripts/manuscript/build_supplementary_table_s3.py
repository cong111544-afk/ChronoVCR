#!/usr/bin/env python3
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

SOURCE = (
    ROOT
    / "experiments"
    / "figure2_synthetic"
)

ACCURACY = (
    SOURCE
    / "FIGURE2_SYNTHETIC_ACCURACY_FREEZE.tsv"
)

MECHANISM = (
    SOURCE
    / "FIGURE2_SYNTHETIC_MECHANISM_FREEZE.tsv"
)

OUTDIR = (
    ROOT
    / "tables"
    / "supplementary"
)

S3A = (
    OUTDIR
    / "SUPPLEMENTARY_TABLE_S3A_SYNTHETIC_GROUND_TRUTH.tsv"
)

S3B = (
    OUTDIR
    / "SUPPLEMENTARY_TABLE_S3B_SYNTHETIC_ABLATION.tsv"
)

MD = (
    OUTDIR
    / "SUPPLEMENTARY_TABLE_S3_SYNTHETIC_VALIDATION.md"
)


GROUND_TRUTH_METRICS = (
    (
        "Velocity",
        "Spatial",
        "spatial_velocity_rmse_mean",
        "spatial_velocity_rmse_sd",
        "spatial_velocity_rmse_reduction_vs_baseline_pct",
    ),
    (
        "Velocity",
        "Gene",
        "gene_velocity_rmse_mean",
        "gene_velocity_rmse_sd",
        "gene_velocity_rmse_reduction_vs_baseline_pct",
    ),
    (
        "Velocity",
        "State",
        "state_velocity_rmse_mean",
        "state_velocity_rmse_sd",
        "state_velocity_rmse_reduction_vs_baseline_pct",
    ),
    (
        "Trajectory",
        "Spatial",
        "spatial_trajectory_rmse_mean",
        "spatial_trajectory_rmse_sd",
        "spatial_trajectory_rmse_reduction_vs_baseline_pct",
    ),
    (
        "Trajectory",
        "Gene",
        "gene_trajectory_rmse_mean",
        "gene_trajectory_rmse_sd",
        "gene_trajectory_rmse_reduction_vs_baseline_pct",
    ),
    (
        "Trajectory",
        "State",
        "state_trajectory_rmse_mean",
        "state_trajectory_rmse_sd",
        "state_trajectory_rmse_reduction_vs_baseline_pct",
    ),
    (
        "Endpoint",
        "Spatial",
        "endpoint_spatial_rmse_mean",
        "endpoint_spatial_rmse_sd",
        "endpoint_spatial_rmse_reduction_vs_baseline_pct",
    ),
    (
        "Endpoint",
        "Gene",
        "endpoint_gene_rmse_mean",
        "endpoint_gene_rmse_sd",
        "endpoint_gene_rmse_reduction_vs_baseline_pct",
    ),
    (
        "Endpoint",
        "State",
        "endpoint_state_rmse_mean",
        "endpoint_state_rmse_sd",
        "endpoint_state_rmse_reduction_vs_baseline_pct",
    ),
)


ABLATION_MODELS = (
    "baseline",
    "tc",
    "no_alignment",
    "naive_consistency",
    "no_growth",
)

MODEL_LABELS = {
    "baseline":
        "Baseline",
    "tc":
        "TC",
    "no_alignment":
        "No alignment",
    "naive_consistency":
        "Naive consistency",
    "no_growth":
        "No growth",
}


def require_file(
    path: Path,
) -> None:

    if not path.is_file():
        raise FileNotFoundError(path)

    if path.stat().st_size <= 0:
        raise RuntimeError(
            f"Empty source file: {path}"
        )


def require_columns(
    table: pd.DataFrame,
    columns,
    label: str,
) -> None:

    missing = (
        set(columns)
        - set(table.columns)
    )

    if missing:
        raise RuntimeError(
            f"{label}: missing columns: "
            + ", ".join(
                sorted(missing)
            )
        )


def one_model(
    table: pd.DataFrame,
    model: str,
) -> pd.Series:

    subset = table.loc[
        table["model"].astype(str).eq(model)
    ]

    if len(subset) != 1:
        raise RuntimeError(
            f"{model}: expected exactly one row; "
            f"found {len(subset)}"
        )

    return subset.iloc[0]


def load_inputs():

    require_file(ACCURACY)
    require_file(MECHANISM)

    accuracy = pd.read_csv(
        ACCURACY,
        sep="\t",
    )

    mechanism = pd.read_csv(
        MECHANISM,
        sep="\t",
    )

    if set(
        accuracy["model"].astype(str)
    ) != {
        "baseline",
        "tc",
    }:
        raise RuntimeError(
            "Unexpected ground-truth model set."
        )

    if set(
        mechanism["model"].astype(str)
    ) != set(
        ABLATION_MODELS
    ):
        raise RuntimeError(
            "Unexpected ablation model set."
        )

    if not (
        accuracy["n_seeds"]
        .astype(int)
        .eq(3)
        .all()
    ):
        raise RuntimeError(
            "Ground-truth source must contain "
            "three computational seeds per model."
        )

    if not (
        mechanism["n_seeds"]
        .astype(int)
        .eq(3)
        .all()
    ):
        raise RuntimeError(
            "Mechanism source must contain "
            "three computational seeds per model."
        )

    return accuracy, mechanism


def build_ground_truth(
    accuracy: pd.DataFrame,
) -> pd.DataFrame:

    baseline = one_model(
        accuracy,
        "baseline",
    )

    tc = one_model(
        accuracy,
        "tc",
    )

    rows = []

    for (
        level,
        modality,
        mean_col,
        sd_col,
        effect_col,
    ) in GROUND_TRUTH_METRICS:

        require_columns(
            accuracy,
            (
                mean_col,
                sd_col,
                effect_col,
            ),
            f"{level}/{modality}",
        )

        rows.append(
            {
                "Evaluation_level":
                    level,

                "Modality":
                    modality,

                "Metric":
                    "RMSE",

                "Baseline_mean":
                    float(
                        baseline[
                            mean_col
                        ]
                    ),

                "Baseline_SD":
                    float(
                        baseline[
                            sd_col
                        ]
                    ),

                "TC_mean":
                    float(
                        tc[
                            mean_col
                        ]
                    ),

                "TC_SD":
                    float(
                        tc[
                            sd_col
                        ]
                    ),

                "TC_improvement_percent":
                    float(
                        tc[
                            effect_col
                        ]
                    ),

                "Seeds_per_model":
                    int(
                        tc[
                            "n_seeds"
                        ]
                    ),
            }
        )

    output = pd.DataFrame(
        rows
    )

    if len(output) != 9:
        raise RuntimeError(
            "Ground-truth S3A must contain nine rows."
        )

    numeric = output.select_dtypes(
        include=[
            np.number
        ]
    )

    if not np.isfinite(
        numeric.to_numpy(
            dtype=float
        )
    ).all():
        raise RuntimeError(
            "Non-finite value in S3A."
        )

    return output


def build_ablation(
    mechanism: pd.DataFrame,
) -> pd.DataFrame:

    required = (
        "match_mean",
        "match_sd_between_seeds",
        "match_change_vs_baseline_mean_pct",
        "wfr_mean",
        "wfr_change_vs_baseline_mean_pct",
        "diag_tc_mean",
        "diag_tc_sd_between_seeds",
        "tc_reduction_vs_baseline_mean_pct",
        "direction_mean",
        "direction_reduction_vs_baseline_mean_pct",
        "speed_mean",
        "speed_reduction_vs_baseline_mean_pct",
    )

    require_columns(
        mechanism,
        required,
        "mechanism",
    )

    rows = []

    for model in ABLATION_MODELS:

        row = one_model(
            mechanism,
            model,
        )

        rows.append(
            {
                "Model":
                    MODEL_LABELS[
                        model
                    ],

                "Model_key":
                    model,

                "Match_mean":
                    float(
                        row[
                            "match_mean"
                        ]
                    ),

                "Match_SD":
                    float(
                        row[
                            "match_sd_between_seeds"
                        ]
                    ),

                "Match_change_percent":
                    float(
                        row[
                            "match_change_vs_baseline_mean_pct"
                        ]
                    ),

                "WFR_mean":
                    float(
                        row[
                            "wfr_mean"
                        ]
                    ),

                "WFR_change_percent":
                    float(
                        row[
                            "wfr_change_vs_baseline_mean_pct"
                        ]
                    ),

                "Trajectory_diagnostic_mean":
                    float(
                        row[
                            "diag_tc_mean"
                        ]
                    ),

                "Trajectory_diagnostic_SD":
                    float(
                        row[
                            "diag_tc_sd_between_seeds"
                        ]
                    ),

                "Trajectory_diagnostic_reduction_percent":
                    float(
                        row[
                            "tc_reduction_vs_baseline_mean_pct"
                        ]
                    ),

                "Direction_change_mean":
                    float(
                        row[
                            "direction_mean"
                        ]
                    ),

                "Direction_reduction_percent":
                    float(
                        row[
                            "direction_reduction_vs_baseline_mean_pct"
                        ]
                    ),

                "Speed_change_mean":
                    float(
                        row[
                            "speed_mean"
                        ]
                    ),

                "Speed_reduction_percent":
                    float(
                        row[
                            "speed_reduction_vs_baseline_mean_pct"
                        ]
                    ),

                "Seeds_per_model":
                    int(
                        row[
                            "n_seeds"
                        ]
                    ),
            }
        )

    output = pd.DataFrame(
        rows
    )

    if len(output) != 5:
        raise RuntimeError(
            "Mechanism S3B must contain five rows."
        )

    numeric = output.select_dtypes(
        include=[
            np.number
        ]
    )

    if not np.isfinite(
        numeric.to_numpy(
            dtype=float
        )
    ).all():
        raise RuntimeError(
            "Non-finite value in S3B."
        )

    return output


def write_markdown(
    ground_truth: pd.DataFrame,
    ablation: pd.DataFrame,
) -> None:

    lines = [
        (
            "Supplementary Table S3. "
            "Synthetic ground-truth validation and mechanism ablations."
        ),
        "",
        (
            "S3A and S3B arise from separate frozen synthetic "
            "experiment contracts. Absolute raw metrics must therefore "
            "be compared only within each section."
        ),
        "",
        "### S3A. Synthetic ground-truth accuracy",
        "",
        (
            "Positive TC improvement indicates lower RMSE for ChronoVCR."
        ),
        "",
    ]

    columns_a = list(
        ground_truth.columns
    )

    lines.append(
        "| "
        + " | ".join(
            columns_a
        )
        + " |"
    )

    lines.append(
        "| "
        + " | ".join(
            ["---"] * len(columns_a)
        )
        + " |"
    )

    for _, row in ground_truth.iterrows():

        values = []

        for column in columns_a:

            value = row[
                column
            ]

            if column in {
                "Baseline_mean",
                "Baseline_SD",
                "TC_mean",
                "TC_SD",
            }:
                values.append(
                    f"{float(value):.6f}"
                )

            elif column == "TC_improvement_percent":
                values.append(
                    f"{float(value):+.3f}%"
                )

            else:
                values.append(
                    str(value)
                )

        lines.append(
            "| "
            + " | ".join(
                values
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "### S3B. Trajectory-mechanism ablation",
            "",
            (
                "For match and WFR change, lower values are preferable. "
                "For diagnostic, direction and speed reduction, "
                "higher percentages indicate stronger suppression "
                "of trajectory variation."
            ),
            "",
        ]
    )

    columns_b = list(
        ablation.columns
    )

    lines.append(
        "| "
        + " | ".join(
            columns_b
        )
        + " |"
    )

    lines.append(
        "| "
        + " | ".join(
            ["---"] * len(columns_b)
        )
        + " |"
    )

    for _, row in ablation.iterrows():

        values = []

        for column in columns_b:

            value = row[
                column
            ]

            if column.endswith(
                "_percent"
            ):
                values.append(
                    f"{float(value):+.3f}%"
                )

            elif column in {
                "Match_mean",
                "Match_SD",
                "WFR_mean",
                "Trajectory_diagnostic_mean",
                "Trajectory_diagnostic_SD",
                "Direction_change_mean",
                "Speed_change_mean",
            }:
                values.append(
                    f"{float(value):.6f}"
                )

            else:
                values.append(
                    str(value)
                )

        lines.append(
            "| "
            + " | ".join(
                values
            )
            + " |"
        )

    lines.extend(
        [
            "",
            (
                "Three seeds are computational replicates; "
                "no statistical significance is inferred from n=3 seeds."
            ),
        ]
    )

    MD.write_text(
        "\n".join(
            lines
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> int:

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 132)
    print(
        "ChronoVCR — SUPPLEMENTARY TABLE S3 "
        "SYNTHETIC VALIDATION"
    )
    print("=" * 132)

    accuracy, mechanism = load_inputs()

    print(
        "FROZEN_SYNTHETIC_INPUTS=PASS"
    )

    print(
        "GROUND_TRUTH_MODELS="
        + ",".join(
            accuracy[
                "model"
            ].astype(str)
        )
    )

    print(
        "MECHANISM_MODELS="
        + ",".join(
            mechanism[
                "model"
            ].astype(str)
        )
    )

    ground_truth = build_ground_truth(
        accuracy
    )

    ablation = build_ablation(
        mechanism
    )

    ground_truth.to_csv(
        S3A,
        sep="\t",
        index=False,
    )

    ablation.to_csv(
        S3B,
        sep="\t",
        index=False,
    )

    write_markdown(
        ground_truth,
        ablation,
    )

    print()
    print("=" * 132)
    print("S3A — SYNTHETIC GROUND TRUTH")
    print("=" * 132)

    print(
        ground_truth.to_string(
            index=False
        )
    )

    print()
    print("=" * 132)
    print("S3B — MECHANISM ABLATIONS")
    print("=" * 132)

    print(
        ablation.to_string(
            index=False
        )
    )

    print()
    print("=" * 132)
    print("SUPPLEMENTARY TABLE S3 CONTRACT")
    print("=" * 132)

    print(
        "PASS: S3A contains 3 evaluation levels × "
        "3 modalities = 9 ground-truth rows"
    )

    print(
        "PASS: S3B contains baseline plus "
        "four mechanism variants = 5 rows"
    )

    print(
        "PASS: every model uses three computational seeds"
    )

    print(
        "PASS: S3A and S3B remain explicitly separated "
        "as different frozen experiment contracts"
    )

    print(
        "PASS: raw match values are not compared across "
        "the two synthetic contracts"
    )

    print(
        "PASS: no significance is inferred from computational seeds"
    )

    print()
    print(
        f"S3A={S3A}"
    )

    print(
        f"S3B={S3B}"
    )

    print(
        f"MARKDOWN={MD}"
    )

    print()
    print(
        "No synthetic model was trained."
    )

    print(
        "No metric was recomputed."
    )

    print(
        "No frozen source result was modified."
    )

    print(
        "No backup was created."
    )

    print()
    print(
        "SUPPLEMENTARY_TABLE_S3_STATUS=PASS"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
