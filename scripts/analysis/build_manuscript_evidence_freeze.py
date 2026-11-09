#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

EXP = (
    ROOT
    / "experiments"
    / "cross_dataset_evidence"
)

CROSS = (
    EXP
    / "CROSS_DATASET_FORMAL_DATASET_SUMMARY.tsv"
)

OVERVIEW = (
    EXP
    / "CROSS_DATASET_FORMAL_METRIC_OVERVIEW.tsv"
)

ARTISTA_NONLINEARITY = (
    EXP
    / "ARTISTA_ANNOTATION_INTERPOLATION_NONLINEARITY.tsv"
)

ARTISTA_BALANCED = (
    EXP
    / "ARTISTA_SECTION_BALANCED_NONLINEARITY.tsv"
)

ARTISTA_ALIGNMENT = (
    EXP
    / "ARTISTA_NONLINEARITY_PERFORMANCE_METRIC_TABLE.tsv"
)

HUMAN_NONLINEARITY = (
    EXP
    / "HUMAN_GENE_TEMPORAL_NONLINEARITY.tsv"
)

HUMAN_BALANCED = (
    EXP
    / "HUMAN_SECTION_BALANCED_GENE_NONLINEARITY.tsv"
)

OUTPUT = (
    EXP
    / "MANUSCRIPT_EVIDENCE_FREEZE.tsv"
)


def require(path: Path) -> None:

    if not path.is_file():
        raise FileNotFoundError(path)


def finite(value: float) -> float:

    value = float(value)

    if not np.isfinite(value):
        raise RuntimeError(
            f"Non-finite evidence value: {value}"
        )

    return value


def main() -> int:

    sources = (
        CROSS,
        OVERVIEW,
        ARTISTA_NONLINEARITY,
        ARTISTA_BALANCED,
        ARTISTA_ALIGNMENT,
        HUMAN_NONLINEARITY,
        HUMAN_BALANCED,
    )

    print("=" * 132)
    print("ChronoVCR — MANUSCRIPT EVIDENCE FREEZE")
    print("=" * 132)
    print()

    for path in sources:

        require(path)

        print(
            f"PASS: {path}"
        )

    formal = pd.read_csv(
        CROSS,
        sep="\t",
    )

    overview = pd.read_csv(
        OVERVIEW,
        sep="\t",
    )

    artista_nonlin = pd.read_csv(
        ARTISTA_NONLINEARITY,
        sep="\t",
    )

    artista_balanced = pd.read_csv(
        ARTISTA_BALANCED,
        sep="\t",
    )

    artista_alignment = pd.read_csv(
        ARTISTA_ALIGNMENT,
        sep="\t",
    )

    human_nonlin = pd.read_csv(
        HUMAN_NONLINEARITY,
        sep="\t",
    )

    human_balanced = pd.read_csv(
        HUMAN_BALANCED,
        sep="\t",
    )

    rows = []

    for _, row in formal.iterrows():

        rows.append(
            {
                "evidence_group":
                    "formal_heldout_performance",

                "dataset":
                    str(
                        row["dataset"]
                    ),

                "unit":
                    "held-out fold",

                "metric":
                    str(
                        row["metric"]
                    ),

                "value":
                    finite(
                        row[
                            "macro_mean_fold_improvement_percent"
                        ]
                    ),

                "value_unit":
                    "percent TC improvement; positive=TC lower/better",

                "replication":
                    (
                        f"{int(row['folds_improved'])}/"
                        f"{int(row['folds_total'])} folds improved"
                    ),

                "inferential_status":
                    (
                        f"one-sided exact sign p="
                        f"{float(row['exact_one_sided_sign_p']):.6g}; "
                        f"BH q={float(row['bh_q_value']):.6g}"
                    ),

                "allowed_interpretation":
                    (
                        "Dataset-level directional held-out performance effect."
                    ),

                "prohibited_interpretation":
                    (
                        "Do not treat computational seeds as independent "
                        "biological replicates; do not claim significance "
                        "when q>=0.05."
                    ),
            }
        )

    radial = overview.loc[
        overview[
            "metric"
        ].eq(
            "spatial_radial_w1"
        )
    ].iloc[0]

    rows.append(
        {
            "evidence_group":
                "cross_dataset_pattern",

            "dataset":
                "ZESTA+Human+ARTISTA",

            "unit":
                "dataset",

            "metric":
                "spatial_radial_w1",

            "value":
                finite(
                    radial[
                        "equal_weight_dataset_mean_improvement_percent"
                    ]
                ),

            "value_unit":
                "equal-weight descriptive mean percent improvement",

            "replication":
                (
                    f"{int(radial['datasets_improved'])}/"
                    f"{int(radial['datasets_total'])} datasets improved"
                ),

            "inferential_status":
                "descriptive only; no pooled p-value",

            "allowed_interpretation":
                (
                    "Radial spatial morphology is the most consistent "
                    "cross-dataset positive signal."
                ),

            "prohibited_interpretation":
                (
                    "Do not claim pooled statistical significance or "
                    "universal improvement."
                ),
        }
    )

    for _, row in artista_nonlin.iterrows():

        rows.append(
            {
                "evidence_group":
                    "ARTISTA_biological_nonlinearity",

                "dataset":
                    "ARTISTA",

                "unit":
                    "held-out stage",

                "metric":
                    "annotation_total_variation",

                "value":
                    finite(
                        row[
                            "annotation_total_variation"
                        ]
                    ),

                "value_unit":
                    str(
                        row[
                            "target_stage"
                        ]
                    ),

                "replication":
                    "spot-pooled annotation composition",

                "inferential_status":
                    "descriptive",

                "allowed_interpretation":
                    (
                        "Higher value means stronger deviation from "
                        "time-weighted neighboring-stage composition."
                    ),

                "prohibited_interpretation":
                    (
                        "Does not prove that composition turnover causes "
                        "ChronoVCR performance changes."
                    ),
            }
        )

    for _, row in artista_balanced.iterrows():

        rows.append(
            {
                "evidence_group":
                    "ARTISTA_section_balanced_sensitivity",

                "dataset":
                    "ARTISTA",

                "unit":
                    "section-balanced held-out stage",

                "metric":
                    "annotation_total_variation",

                "value":
                    finite(
                        row[
                            "section_balanced_total_variation"
                        ]
                    ),

                "value_unit":
                    str(
                        row[
                            "target_stage"
                        ]
                    ),

                "replication":
                    "each section has equal total weight",

                "inferential_status":
                    "sensitivity analysis",

                "allowed_interpretation":
                    (
                        "Late-stage nonlinearity ordering persists after "
                        "equalizing section contributions."
                    ),

                "prohibited_interpretation":
                    (
                        "Do not describe this as a new model benchmark "
                        "or causal test."
                    ),
            }
        )

    strict_count = int(
        artista_alignment[
            "strictly_decreasing_tc_benefit_5_to_10_to_15"
        ].sum()
    )

    negative_count = int(
        (
            artista_alignment[
                "spearman_rho_vs_annotation_tv"
            ]
            < 0.0
        ).sum()
    )

    rows.append(
        {
            "evidence_group":
                "ARTISTA_mechanism_alignment",

            "dataset":
                "ARTISTA",

            "unit":
                "7 formal metrics across 3 held-out stages",

            "metric":
                "nonlinearity_vs_TC_benefit",

            "value":
                float(
                    strict_count
                ),

            "value_unit":
                f"{strict_count}/7 metrics strictly decreasing",

            "replication":
                f"{negative_count}/7 metrics have negative rank association",

            "inferential_status":
                "descriptive; n=3 stages; no correlation p-value",

            "allowed_interpretation":
                (
                    "Supports compatibility between trajectory smoothness "
                    "and biological stage nonlinearity."
                ),

            "prohibited_interpretation":
                (
                    "Does not establish causality."
                ),
        }
    )

    human = human_nonlin.set_index(
        "fold"
    )

    rows.append(
        {
            "evidence_group":
                "Human_transcriptional_nonlinearity",

            "dataset":
                "Human",

            "unit":
                "held-out stage",

            "metric":
                "normalized_sliced_w1_nonlinearity_W09_vs_W08",

            "value":
                finite(
                    100.0
                    * (
                        human.loc[
                            "W09",
                            "normalized_sliced_w1_nonlinearity",
                        ]
                        -
                        human.loc[
                            "W08",
                            "normalized_sliced_w1_nonlinearity",
                        ]
                    )
                    /
                    human.loc[
                        "W08",
                        "normalized_sliced_w1_nonlinearity",
                    ]
                ),

            "value_unit":
                "percent higher at W09",

            "replication":
                "spot-pooled 40D transcriptional state",

            "inferential_status":
                "descriptive; n=2 held-out stages",

            "allowed_interpretation":
                (
                    "W09 is less compatible with simple temporal "
                    "interpolation than W08 after endpoint normalization."
                ),

            "prohibited_interpretation":
                (
                    "No inferential correlation or causal claim."
                ),
        }
    )

    human_bal = human_balanced.set_index(
        "fold"
    )

    rows.append(
        {
            "evidence_group":
                "Human_section_balanced_sensitivity",

            "dataset":
                "Human",

            "unit":
                "section-balanced held-out stage",

            "metric":
                "normalized_sliced_w1_nonlinearity_W09_vs_W08",

            "value":
                finite(
                    100.0
                    * (
                        human_bal.loc[
                            "W09",
                            "section_balanced_normalized_sliced_w1",
                        ]
                        -
                        human_bal.loc[
                            "W08",
                            "section_balanced_normalized_sliced_w1",
                        ]
                    )
                    /
                    human_bal.loc[
                        "W08",
                        "section_balanced_normalized_sliced_w1",
                    ]
                ),

            "value_unit":
                "percent higher at W09",

            "replication":
                "each section receives equal total probability mass",

            "inferential_status":
                "sensitivity analysis; n=2 held-out stages",

            "allowed_interpretation":
                (
                    "The greater W09 relative transcriptional nonlinearity "
                    "is robust to unequal section spot counts."
                ),

            "prohibited_interpretation":
                (
                    "Does not prove that nonlinearity caused W09 "
                    "ChronoVCR degradation."
                ),
        }
    )

    result = pd.DataFrame(
        rows
    )

    if result.empty:
        raise RuntimeError(
            "Evidence freeze table is empty."
        )

    result.to_csv(
        OUTPUT,
        sep="\t",
        index=False,
    )

    print()
    print("=" * 132)
    print("FROZEN MANUSCRIPT EVIDENCE")
    print("=" * 132)

    print(
        result.to_string(
            index=False
        )
    )

    print()
    print("EVIDENCE CONTRACT")
    print("-" * 132)

    print(
        "Formal held-out performance remains the primary model evidence."
    )

    print(
        "Biological nonlinearity analyses are post-hoc mechanism diagnostics."
    )

    print(
        "Computational seeds are nested replicates, not independent biological samples."
    )

    print(
        "No pooled inferential test is performed across heterogeneous datasets."
    )

    print(
        "No causal claim is permitted from the nonlinearity-performance alignment."
    )

    print()
    print(
        f"OUTPUT={OUTPUT}"
    )

    print()
    print(
        "No model was trained."
    )
    print(
        "No prediction was regenerated."
    )
    print(
        "No held-out benchmark metric was recomputed."
    )
    print(
        "No source result was modified."
    )
    print(
        "No backup was created."
    )

    print()
    print(
        "MANUSCRIPT_EVIDENCE_FREEZE_STATUS=PASS"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
