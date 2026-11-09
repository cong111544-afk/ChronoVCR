#!/usr/bin/env python3

from __future__ import annotations

import math
from itertools import combinations
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

DATA = (
    ROOT
    / "data"
    / "ARTISTA_external_validation"
    / "loto"
    / "holdout_10DPI"
)

TRAIN = DATA / "artista_loto.h5ad"
TEST = DATA / "artista_loto_test.h5ad"

OUTDIR = (
    ROOT
    / "experiments"
    / "cross_dataset_evidence"
)

STAGE_TABLE = (
    OUTDIR
    / "ARTISTA_ANNOTATION_STAGE_SUMMARY.tsv"
)

COMPOSITION_TABLE = (
    OUTDIR
    / "ARTISTA_ANNOTATION_COMPOSITION.tsv"
)

INTERPOLATION_TABLE = (
    OUTDIR
    / "ARTISTA_ANNOTATION_INTERPOLATION_NONLINEARITY.tsv"
)

RESIDUAL_TABLE = (
    OUTDIR
    / "ARTISTA_ANNOTATION_INTERPOLATION_RESIDUALS.tsv"
)

SECTION_TABLE = (
    OUTDIR
    / "ARTISTA_ANNOTATION_SECTION_HETEROGENEITY.tsv"
)


STAGES = (
    "2DPI",
    "5DPI",
    "10DPI",
    "15DPI",
    "20DPI",
)

PROTOCOLS = {
    "5DPI": (
        "2DPI",
        "10DPI",
        0.375,
    ),
    "10DPI": (
        "5DPI",
        "15DPI",
        0.500,
    ),
    "15DPI": (
        "10DPI",
        "20DPI",
        0.500,
    ),
}


def probability_vector(
    values: pd.Series,
    categories: tuple[str, ...],
) -> np.ndarray:

    counts = (
        values
        .astype("string")
        .value_counts()
    )

    vector = np.asarray(
        [
            float(
                counts.get(
                    category,
                    0,
                )
            )
            for category in categories
        ],
        dtype=np.float64,
    )

    total = float(
        vector.sum()
    )

    if total <= 0.0:
        raise RuntimeError(
            "Cannot construct an empty probability distribution."
        )

    return vector / total


def total_variation(
    p: np.ndarray,
    q: np.ndarray,
) -> float:

    return float(
        0.5
        * np.abs(
            p - q
        ).sum()
    )


def kl_divergence(
    p: np.ndarray,
    q: np.ndarray,
) -> float:

    mask = p > 0.0

    return float(
        np.sum(
            p[mask]
            * np.log2(
                p[mask]
                / q[mask]
            )
        )
    )


def jensen_shannon(
    p: np.ndarray,
    q: np.ndarray,
) -> float:

    midpoint = (
        0.5
        * (
            p + q
        )
    )

    return float(
        0.5
        * kl_divergence(
            p,
            midpoint,
        )
        +
        0.5
        * kl_divergence(
            q,
            midpoint,
        )
    )


def shannon_entropy(
    p: np.ndarray,
) -> float:

    mask = p > 0.0

    return float(
        -np.sum(
            p[mask]
            * np.log2(
                p[mask]
            )
        )
    )


def load_metadata() -> pd.DataFrame:

    required = (
        "stage",
        "Annotation",
        "inj_uninj",
        "D_V",
        "section_id",
    )

    frames = []

    for path, expected_split in (
        (
            TRAIN,
            "train",
        ),
        (
            TEST,
            "test",
        ),
    ):

        if not path.is_file():
            raise FileNotFoundError(
                path
            )

        data = ad.read_h5ad(
            path,
            backed="r",
        )

        try:

            missing = [
                column
                for column in required
                if column not in data.obs.columns
            ]

            if missing:
                raise RuntimeError(
                    f"{path.name}: missing required columns: "
                    + ", ".join(
                        missing
                    )
                )

            columns = list(
                required
            )

            if "inj_M_L" in data.obs.columns:
                columns.append(
                    "inj_M_L"
                )

            frame = data.obs.loc[
                :,
                columns,
            ].copy()

            frame[
                "source_split"
            ] = expected_split

            frames.append(
                frame
            )

        finally:

            data.file.close()

    frame = pd.concat(
        frames,
        axis=0,
        ignore_index=True,
    )

    observed_stages = set(
        frame[
            "stage"
        ].astype(
            str
        )
    )

    if observed_stages != set(
        STAGES
    ):
        raise RuntimeError(
            "Unexpected ARTISTA stage set: "
            + ", ".join(
                sorted(
                    observed_stages
                )
            )
        )

    return frame


def build_stage_summary(
    frame: pd.DataFrame,
    categories: tuple[str, ...],
) -> pd.DataFrame:

    rows = []

    for stage in STAGES:

        subset = frame.loc[
            frame[
                "stage"
            ].astype(
                str
            ).eq(
                stage
            )
        ]

        annotation = subset[
            "Annotation"
        ].astype(
            "string"
        )

        p = probability_vector(
            annotation,
            categories,
        )

        missing_inj_ml = (
            float(
                subset[
                    "inj_M_L"
                ].isna().mean()
            )
            if "inj_M_L" in subset.columns
            else float(
                "nan"
            )
        )

        rows.append(
            {
                "stage":
                    stage,

                "n_obs":
                    int(
                        len(
                            subset
                        )
                    ),

                "n_sections":
                    int(
                        subset[
                            "section_id"
                        ].nunique()
                    ),

                "n_annotation_classes":
                    int(
                        annotation.nunique()
                    ),

                "annotation_entropy_bits":
                    shannon_entropy(
                        p
                    ),

                "annotation_effective_classes":
                    float(
                        2.0
                        ** shannon_entropy(
                            p
                        )
                    ),

                "inj_fraction":
                    float(
                        subset[
                            "inj_uninj"
                        ]
                        .astype(
                            "string"
                        )
                        .eq(
                            "inj"
                        )
                        .mean()
                    ),

                "dorsal_fraction":
                    float(
                        subset[
                            "D_V"
                        ]
                        .astype(
                            "string"
                        )
                        .eq(
                            "D"
                        )
                        .mean()
                    ),

                "inj_M_L_missing_fraction":
                    missing_inj_ml,
            }
        )

    return pd.DataFrame(
        rows
    )


def build_composition(
    frame: pd.DataFrame,
    categories: tuple[str, ...],
) -> pd.DataFrame:

    rows = []

    for stage in STAGES:

        subset = frame.loc[
            frame[
                "stage"
            ].astype(
                str
            ).eq(
                stage
            )
        ]

        counts = (
            subset[
                "Annotation"
            ]
            .astype(
                "string"
            )
            .value_counts()
        )

        denominator = float(
            len(
                subset
            )
        )

        for category in categories:

            count = int(
                counts.get(
                    category,
                    0,
                )
            )

            rows.append(
                {
                    "stage":
                        stage,

                    "annotation":
                        category,

                    "count":
                        count,

                    "fraction":
                        float(
                            count
                            / denominator
                        ),
                }
            )

    return pd.DataFrame(
        rows
    )


def stage_probability(
    composition: pd.DataFrame,
    stage: str,
    categories: tuple[str, ...],
) -> np.ndarray:

    subset = (
        composition.loc[
            composition[
                "stage"
            ].eq(
                stage
            )
        ]
        .set_index(
            "annotation"
        )
    )

    vector = np.asarray(
        [
            float(
                subset.loc[
                    category,
                    "fraction",
                ]
            )
            for category in categories
        ],
        dtype=np.float64,
    )

    if not math.isclose(
        float(
            vector.sum()
        ),
        1.0,
        rel_tol=0.0,
        abs_tol=1e-10,
    ):
        raise RuntimeError(
            f"{stage}: annotation composition does not sum to one."
        )

    return vector


def build_interpolation_analysis(
    composition: pd.DataFrame,
    categories: tuple[str, ...],
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:

    summaries = []
    residual_rows = []

    for target, (
        previous_stage,
        next_stage,
        alpha,
    ) in PROTOCOLS.items():

        previous = stage_probability(
            composition,
            previous_stage,
            categories,
        )

        observed = stage_probability(
            composition,
            target,
            categories,
        )

        future = stage_probability(
            composition,
            next_stage,
            categories,
        )

        expected = (
            (1.0 - alpha)
            * previous
            +
            alpha
            * future
        )

        tv = total_variation(
            observed,
            expected,
        )

        js = jensen_shannon(
            observed,
            expected,
        )

        residual = (
            observed
            - expected
        )

        summaries.append(
            {
                "target_stage":
                    target,

                "previous_stage":
                    previous_stage,

                "next_stage":
                    next_stage,

                "alpha":
                    float(
                        alpha
                    ),

                "annotation_total_variation":
                    tv,

                "annotation_jensen_shannon_bits":
                    js,

                "max_absolute_annotation_residual":
                    float(
                        np.max(
                            np.abs(
                                residual
                            )
                        )
                    ),

                "sum_absolute_annotation_residual":
                    float(
                        np.abs(
                            residual
                        ).sum()
                    ),
            }
        )

        for index, category in enumerate(
            categories
        ):

            residual_rows.append(
                {
                    "target_stage":
                        target,

                    "annotation":
                        category,

                    "observed_fraction":
                        float(
                            observed[index]
                        ),

                    "linear_expected_fraction":
                        float(
                            expected[index]
                        ),

                    "residual_fraction":
                        float(
                            residual[index]
                        ),

                    "residual_percentage_points":
                        float(
                            100.0
                            * residual[index]
                        ),

                    "absolute_residual_percentage_points":
                        float(
                            100.0
                            * abs(
                                residual[index]
                            )
                        ),
                }
            )

    summary = pd.DataFrame(
        summaries
    )

    residuals = pd.DataFrame(
        residual_rows
    )

    return (
        summary,
        residuals,
    )


def build_section_heterogeneity(
    frame: pd.DataFrame,
    categories: tuple[str, ...],
) -> pd.DataFrame:

    rows = []

    for stage in STAGES:

        subset = frame.loc[
            frame[
                "stage"
            ].astype(
                str
            ).eq(
                stage
            )
        ]

        section_vectors = {}

        for section_id, section in subset.groupby(
            "section_id",
            observed=True,
        ):

            section_vectors[
                str(
                    section_id
                )
            ] = probability_vector(
                section[
                    "Annotation"
                ],
                categories,
            )

        pairwise = []

        for (
            section_a,
            vector_a,
        ), (
            section_b,
            vector_b,
        ) in combinations(
            section_vectors.items(),
            2,
        ):

            pairwise.append(
                {
                    "section_a":
                        section_a,

                    "section_b":
                        section_b,

                    "js":
                        jensen_shannon(
                            vector_a,
                            vector_b,
                        ),
                }
            )

        values = np.asarray(
            [
                item[
                    "js"
                ]
                for item in pairwise
            ],
            dtype=np.float64,
        )

        rows.append(
            {
                "stage":
                    stage,

                "n_sections":
                    len(
                        section_vectors
                    ),

                "section_pairs":
                    len(
                        pairwise
                    ),

                "mean_pairwise_annotation_js_bits":
                    (
                        float(
                            values.mean()
                        )
                        if values.size
                        else float(
                            "nan"
                        )
                    ),

                "max_pairwise_annotation_js_bits":
                    (
                        float(
                            values.max()
                        )
                        if values.size
                        else float(
                            "nan"
                        )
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
        "ChronoVCR — ARTISTA ANNOTATION DYNAMICS"
    )

    print(
        "=" * 132
    )

    print(
        f"TRAIN={TRAIN}"
    )

    print(
        f"TEST={TEST}"
    )

    print()

    frame = load_metadata()

    print(
        f"TOTAL_OBSERVATIONS={len(frame)}"
    )

    print(
        "STAGE_COUNTS"
    )

    print(
        frame[
            "stage"
        ]
        .astype(
            "string"
        )
        .value_counts()
        .reindex(
            STAGES
        )
        .to_string()
    )

    categories = tuple(
        sorted(
            frame[
                "Annotation"
            ]
            .astype(
                "string"
            )
            .dropna()
            .unique()
            .tolist()
        )
    )

    print()
    print(
        f"ANNOTATION_CLASSES_UNION={len(categories)}"
    )

    stage_summary = build_stage_summary(
        frame,
        categories,
    )

    composition = build_composition(
        frame,
        categories,
    )

    interpolation, residuals = (
        build_interpolation_analysis(
            composition,
            categories,
        )
    )

    section_heterogeneity = (
        build_section_heterogeneity(
            frame,
            categories,
        )
    )

    stage_summary.to_csv(
        STAGE_TABLE,
        sep="\t",
        index=False,
    )

    composition.to_csv(
        COMPOSITION_TABLE,
        sep="\t",
        index=False,
    )

    interpolation.to_csv(
        INTERPOLATION_TABLE,
        sep="\t",
        index=False,
    )

    residuals.to_csv(
        RESIDUAL_TABLE,
        sep="\t",
        index=False,
    )

    section_heterogeneity.to_csv(
        SECTION_TABLE,
        sep="\t",
        index=False,
    )

    print()
    print(
        "=" * 132
    )

    print(
        "STAGE BIOLOGICAL COMPLEXITY"
    )

    print(
        "=" * 132
    )

    print(
        stage_summary.to_string(
            index=False
        )
    )

    print()
    print(
        "=" * 132
    )

    print(
        "HELD-OUT COMPOSITION NONLINEARITY"
    )

    print(
        "=" * 132
    )

    print(
        interpolation.to_string(
            index=False
        )
    )

    print()
    print(
        "=" * 132
    )

    print(
        "TOP ANNOTATION RESIDUALS"
    )

    print(
        "=" * 132
    )

    for target in PROTOCOLS:

        subset = (
            residuals.loc[
                residuals[
                    "target_stage"
                ].eq(
                    target
                )
            ]
            .sort_values(
                "absolute_residual_percentage_points",
                ascending=False,
            )
            .head(
                12
            )
        )

        print()
        print(
            target
        )

        print(
            subset[
                [
                    "annotation",
                    "observed_fraction",
                    "linear_expected_fraction",
                    "residual_percentage_points",
                ]
            ].to_string(
                index=False
            )
        )

    print()
    print(
        "=" * 132
    )

    print(
        "WITHIN-STAGE SECTION HETEROGENEITY"
    )

    print(
        "=" * 132
    )

    print(
        section_heterogeneity.to_string(
            index=False
        )
    )

    print()

    print(
        "INTERPRETATION CONTRACT"
    )

    print(
        "-" * 132
    )

    print(
        "This analysis is descriptive biology, not an additional model benchmark."
    )

    print(
        "Higher total variation or Jensen-Shannon divergence means the observed "
        "target annotation composition deviates more strongly from linear temporal interpolation."
    )

    print(
        "Such deviation can support a nonlinear-stage hypothesis but does not prove "
        "that annotation turnover causes ChronoVCR performance changes."
    )

    print(
        "Annotation is the primary biological label."
    )

    print(
        "inj_uninj and D_V are descriptive covariates."
    )

    print(
        "inj_M_L is reported only for missingness and is not used for primary "
        "15DPI inference."
    )

    print()

    print(
        f"STAGE_TABLE={STAGE_TABLE}"
    )

    print(
        f"COMPOSITION_TABLE={COMPOSITION_TABLE}"
    )

    print(
        f"INTERPOLATION_TABLE={INTERPOLATION_TABLE}"
    )

    print(
        f"RESIDUAL_TABLE={RESIDUAL_TABLE}"
    )

    print(
        f"SECTION_TABLE={SECTION_TABLE}"
    )

    print()

    print(
        "No model was trained."
    )

    print(
        "No prediction was regenerated."
    )

    print(
        "No held-out performance metric was recomputed."
    )

    print(
        "No H5AD file was modified."
    )

    print(
        "No backup was created."
    )

    print()

    print(
        "ARTISTA_ANNOTATION_DYNAMICS_STATUS=PASS"
    )

    return 0


if __name__ == "__main__":

    raise SystemExit(
        main()
    )
