#!/usr/bin/env python3

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

EXP = (
    ROOT
    / "experiments"
    / "cross_dataset_evidence"
)

NONLINEARITY = (
    EXP
    / "ARTISTA_ANNOTATION_INTERPOLATION_NONLINEARITY.tsv"
)

STAGE_SUMMARY = (
    EXP
    / "ARTISTA_ANNOTATION_STAGE_SUMMARY.tsv"
)

SECTION_TABLE = (
    EXP
    / "ARTISTA_ANNOTATION_SECTION_HETEROGENEITY.tsv"
)

FOLD_EFFECTS = (
    EXP
    / "CROSS_DATASET_FORMAL_FOLD_EFFECTS.tsv"
)

STAGE_OUTPUT = (
    EXP
    / "ARTISTA_NONLINEARITY_PERFORMANCE_STAGE_TABLE.tsv"
)

METRIC_OUTPUT = (
    EXP
    / "ARTISTA_NONLINEARITY_PERFORMANCE_METRIC_TABLE.tsv"
)


STAGES = (
    "5DPI",
    "10DPI",
    "15DPI",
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


def spearman_rho(
    x: np.ndarray,
    y: np.ndarray,
) -> float:

    x = np.asarray(
        x,
        dtype=np.float64,
    )

    y = np.asarray(
        y,
        dtype=np.float64,
    )

    if (
        x.size != y.size
        or x.size < 2
    ):
        raise ValueError(
            "Spearman correlation requires matched vectors."
        )

    x_rank = (
        pd.Series(
            x
        )
        .rank(
            method="average"
        )
        .to_numpy(
            dtype=np.float64
        )
    )

    y_rank = (
        pd.Series(
            y
        )
        .rank(
            method="average"
        )
        .to_numpy(
            dtype=np.float64
        )
    )

    rho = np.corrcoef(
        x_rank,
        y_rank,
    )[
        0,
        1
    ]

    if not math.isfinite(
        float(
            rho
        )
    ):
        raise RuntimeError(
            "Non-finite Spearman correlation."
        )

    return float(
        rho
    )


def load_stage_table() -> pd.DataFrame:

    nonlinear = pd.read_csv(
        NONLINEARITY,
        sep="\t",
    )

    stage = pd.read_csv(
        STAGE_SUMMARY,
        sep="\t",
    )

    section = pd.read_csv(
        SECTION_TABLE,
        sep="\t",
    )

    effects = pd.read_csv(
        FOLD_EFFECTS,
        sep="\t",
    )

    nonlinear = nonlinear.loc[
        nonlinear[
            "target_stage"
        ].isin(
            STAGES
        )
    ].copy()

    if set(
        nonlinear[
            "target_stage"
        ]
    ) != set(
        STAGES
    ):
        raise RuntimeError(
            "ARTISTA nonlinearity table does not contain all three held-out stages."
        )

    stage = stage.loc[
        stage[
            "stage"
        ].isin(
            STAGES
        ),
        [
            "stage",
            "n_obs",
            "n_sections",
            "n_annotation_classes",
            "annotation_entropy_bits",
            "annotation_effective_classes",
            "inj_fraction",
            "dorsal_fraction",
        ],
    ].copy()

    section = section.loc[
        section[
            "stage"
        ].isin(
            STAGES
        ),
        [
            "stage",
            "mean_pairwise_annotation_js_bits",
            "max_pairwise_annotation_js_bits",
        ],
    ].copy()

    effects = effects.loc[
        effects[
            "dataset"
        ].eq(
            "ARTISTA"
        )
        &
        effects[
            "fold"
        ].isin(
            STAGES
        )
    ].copy()

    expected_rows = (
        len(
            STAGES
        )
        * len(
            METRICS
        )
    )

    if len(
        effects
    ) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} ARTISTA fold-effect rows, found {len(effects)}."
        )

    pivot = effects.pivot(
        index="fold",
        columns="metric",
        values="fold_improvement_percent",
    )

    missing_metrics = (
        set(
            METRICS
        )
        - set(
            pivot.columns
        )
    )

    if missing_metrics:
        raise RuntimeError(
            "Missing ARTISTA formal metrics: "
            + ", ".join(
                sorted(
                    missing_metrics
                )
            )
        )

    pivot = (
        pivot
        .loc[
            list(
                STAGES
            ),
            list(
                METRICS
            ),
        ]
        .reset_index()
        .rename(
            columns={
                "fold":
                    "stage"
            }
        )
    )

    table = (
        nonlinear.rename(
            columns={
                "target_stage":
                    "stage"
            }
        )
        .merge(
            stage,
            on="stage",
            how="inner",
            validate="one_to_one",
        )
        .merge(
            section,
            on="stage",
            how="inner",
            validate="one_to_one",
        )
        .merge(
            pivot,
            on="stage",
            how="inner",
            validate="one_to_one",
        )
    )

    table[
        "stage"
    ] = pd.Categorical(
        table[
            "stage"
        ],
        categories=list(
            STAGES
        ),
        ordered=True,
    )

    table = (
        table
        .sort_values(
            "stage"
        )
        .reset_index(
            drop=True
        )
    )

    numeric = table.select_dtypes(
        include=[
            np.number
        ]
    ).to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(
        numeric
    ).all():
        raise RuntimeError(
            "Non-finite value detected in stage-level mechanism table."
        )

    return table


def build_metric_table(
    stage_table: pd.DataFrame,
) -> pd.DataFrame:

    tv = stage_table[
        "annotation_total_variation"
    ].to_numpy(
        dtype=np.float64
    )

    js = stage_table[
        "annotation_jensen_shannon_bits"
    ].to_numpy(
        dtype=np.float64
    )

    rows = []

    for metric in METRICS:

        effect = stage_table[
            metric
        ].to_numpy(
            dtype=np.float64
        )

        strictly_decreasing = bool(
            effect[0]
            > effect[1]
            > effect[2]
        )

        rows.append(
            {
                "metric":
                    metric,

                "domain":
                    (
                        "gene"
                        if metric.startswith(
                            "gene_"
                        )
                        else "spatial"
                    ),

                "tc_improvement_5DPI_percent":
                    float(
                        effect[0]
                    ),

                "tc_improvement_10DPI_percent":
                    float(
                        effect[1]
                    ),

                "tc_improvement_15DPI_percent":
                    float(
                        effect[2]
                    ),

                "spearman_rho_vs_annotation_tv":
                    spearman_rho(
                        tv,
                        effect,
                    ),

                "spearman_rho_vs_annotation_js":
                    spearman_rho(
                        js,
                        effect,
                    ),

                "strictly_decreasing_tc_benefit_5_to_10_to_15":
                    strictly_decreasing,

                "tc_better_at_5DPI":
                    bool(
                        effect[0]
                        > 0.0
                    ),

                "tc_better_at_10DPI":
                    bool(
                        effect[1]
                        > 0.0
                    ),

                "tc_better_at_15DPI":
                    bool(
                        effect[2]
                        > 0.0
                    ),
            }
        )

    return pd.DataFrame(
        rows
    )


def main() -> int:

    print(
        "=" * 132
    )

    print(
        "ChronoVCR — ARTISTA NONLINEARITY / PERFORMANCE ALIGNMENT"
    )

    print(
        "=" * 132
    )

    for path in (
        NONLINEARITY,
        STAGE_SUMMARY,
        SECTION_TABLE,
        FOLD_EFFECTS,
    ):

        if not path.is_file():
            raise FileNotFoundError(
                path
            )

        print(
            f"PASS: {path}"
        )

    print()

    stage_table = load_stage_table()

    metric_table = build_metric_table(
        stage_table
    )

    stage_table.to_csv(
        STAGE_OUTPUT,
        sep="\t",
        index=False,
    )

    metric_table.to_csv(
        METRIC_OUTPUT,
        sep="\t",
        index=False,
    )

    print(
        "=" * 132
    )

    print(
        "STAGE-LEVEL ALIGNMENT"
    )

    print(
        "=" * 132
    )

    columns = [
        "stage",
        "annotation_total_variation",
        "annotation_jensen_shannon_bits",
        "annotation_entropy_bits",
        "annotation_effective_classes",
        "mean_pairwise_annotation_js_bits",
        *METRICS,
    ]

    print(
        stage_table[
            columns
        ].to_string(
            index=False
        )
    )

    print()

    print(
        "=" * 132
    )

    print(
        "METRIC-LEVEL DESCRIPTIVE ASSOCIATION"
    )

    print(
        "=" * 132
    )

    print(
        metric_table.to_string(
            index=False
        )
    )

    strict_count = int(
        metric_table[
            "strictly_decreasing_tc_benefit_5_to_10_to_15"
        ].sum()
    )

    negative_rho_count = int(
        (
            metric_table[
                "spearman_rho_vs_annotation_tv"
            ]
            < 0.0
        ).sum()
    )

    print()
    print(
        f"metrics_with_strictly_decreasing_TC_benefit={strict_count}/{len(METRICS)}"
    )

    print(
        f"metrics_with_negative_rank_association_vs_annotation_TV="
        f"{negative_rho_count}/{len(METRICS)}"
    )

    print()

    print(
        "INTERPRETATION CONTRACT"
    )

    print(
        "-" * 132
    )

    print(
        "The independent stage count is n=3."
    )

    print(
        "Spearman rho values are descriptive rank associations only."
    )

    print(
        "No correlation p-value is calculated because n=3 is insufficient "
        "for meaningful inferential correlation analysis."
    )

    print(
        "A negative rho means larger annotation nonlinearity coincides with "
        "smaller ChronoVCR improvement."
    )

    print(
        "This alignment supports a compatibility hypothesis between trajectory "
        "smoothness and biological stage nonlinearity; it does not establish causality."
    )

    print(
        "All model-performance effects are frozen fold-level estimates from the "
        "formal held-out evaluation."
    )

    print()

    print(
        f"STAGE_OUTPUT={STAGE_OUTPUT}"
    )

    print(
        f"METRIC_OUTPUT={METRIC_OUTPUT}"
    )

    print()

    print(
        "No model was trained."
    )

    print(
        "No prediction was regenerated."
    )

    print(
        "No held-out metric was recomputed."
    )

    print(
        "No source result was modified."
    )

    print(
        "No backup was created."
    )

    print()

    print(
        "ARTISTA_NONLINEARITY_PERFORMANCE_ALIGNMENT_STATUS=PASS"
    )

    return 0


if __name__ == "__main__":

    raise SystemExit(
        main()
    )
