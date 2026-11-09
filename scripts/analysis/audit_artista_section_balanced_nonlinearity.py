#!/usr/bin/env python3

from __future__ import annotations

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

OUTPUT = (
    OUTDIR
    / "ARTISTA_SECTION_BALANCED_NONLINEARITY.tsv"
)

SENSITIVITY = (
    OUTDIR
    / "ARTISTA_SECTION_BALANCED_LOO_SENSITIVITY.tsv"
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


def load_metadata() -> pd.DataFrame:

    frames = []

    for path in (
        TRAIN,
        TEST,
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

            required = (
                "stage",
                "section_id",
                "Annotation",
            )

            missing = [
                column
                for column in required
                if column not in data.obs.columns
            ]

            if missing:
                raise RuntimeError(
                    f"{path.name}: missing columns: "
                    + ", ".join(
                        missing
                    )
                )

            frame = data.obs.loc[
                :,
                list(
                    required
                ),
            ].copy()

            frames.append(
                frame
            )

        finally:

            data.file.close()

    frame = pd.concat(
        frames,
        ignore_index=True,
    )

    if set(
        frame[
            "stage"
        ].astype(
            str
        )
    ) != set(
        STAGES
    ):
        raise RuntimeError(
            "Unexpected stage set."
        )

    return frame


def distribution(
    values: pd.Series,
    categories: tuple[str, ...],
) -> np.ndarray:

    counts = (
        values
        .astype(
            "string"
        )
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
            "Empty annotation distribution."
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


def kl_bits(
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


def js_bits(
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
        * kl_bits(
            p,
            midpoint,
        )
        +
        0.5
        * kl_bits(
            q,
            midpoint,
        )
    )


def build_section_vectors(
    frame: pd.DataFrame,
    categories: tuple[str, ...],
) -> dict[
    str,
    dict[
        str,
        np.ndarray
    ]
]:

    result = {}

    for stage in STAGES:

        stage_frame = frame.loc[
            frame[
                "stage"
            ].astype(
                str
            ).eq(
                stage
            )
        ]

        sections = {}

        for section_id, section in stage_frame.groupby(
            "section_id",
            observed=True,
        ):

            sections[
                str(
                    section_id
                )
            ] = distribution(
                section[
                    "Annotation"
                ],
                categories,
            )

        if not sections:
            raise RuntimeError(
                f"{stage}: no sections found."
            )

        result[
            stage
        ] = sections

    return result


def pooled_stage_vector(
    frame: pd.DataFrame,
    stage: str,
    categories: tuple[str, ...],
) -> np.ndarray:

    subset = frame.loc[
        frame[
            "stage"
        ].astype(
            str
        ).eq(
            stage
        )
    ]

    return distribution(
        subset[
            "Annotation"
        ],
        categories,
    )


def balanced_stage_vector(
    section_vectors: dict[
        str,
        dict[
            str,
            np.ndarray
        ]
    ],
    stage: str,
    excluded_section: str | None = None,
) -> np.ndarray:

    vectors = []

    for section_id, vector in section_vectors[
        stage
    ].items():

        if (
            excluded_section is not None
            and section_id == excluded_section
        ):
            continue

        vectors.append(
            vector
        )

    if not vectors:
        raise RuntimeError(
            f"{stage}: no sections remain."
        )

    result = np.mean(
        np.stack(
            vectors,
            axis=0,
        ),
        axis=0,
    )

    result = (
        result
        / result.sum()
    )

    return result


def heldout_nonlinearity(
    stage_vectors: dict[
        str,
        np.ndarray
    ]
) -> pd.DataFrame:

    rows = []

    for target, (
        previous_stage,
        next_stage,
        alpha,
    ) in PROTOCOLS.items():

        observed = stage_vectors[
            target
        ]

        expected = (
            (1.0 - alpha)
            * stage_vectors[
                previous_stage
            ]
            +
            alpha
            * stage_vectors[
                next_stage
            ]
        )

        rows.append(
            {
                "target_stage":
                    target,

                "previous_stage":
                    previous_stage,

                "next_stage":
                    next_stage,

                "alpha":
                    alpha,

                "annotation_total_variation":
                    total_variation(
                        observed,
                        expected,
                    ),

                "annotation_jensen_shannon_bits":
                    js_bits(
                        observed,
                        expected,
                    ),

                "max_absolute_annotation_residual":
                    float(
                        np.max(
                            np.abs(
                                observed
                                - expected
                            )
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
        "ChronoVCR — ARTISTA SECTION-BALANCED NONLINEARITY AUDIT"
    )

    print(
        "=" * 132
    )

    frame = load_metadata()

    print(
        f"TOTAL_OBSERVATIONS={len(frame)}"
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

    print(
        f"ANNOTATION_CLASSES={len(categories)}"
    )

    section_vectors = build_section_vectors(
        frame,
        categories,
    )

    print()

    print(
        "SECTION COUNTS"
    )

    for stage in STAGES:

        print(
            f"{stage}="
            f"{len(section_vectors[stage])}"
        )

    pooled_vectors = {
        stage:
            pooled_stage_vector(
                frame,
                stage,
                categories,
            )
        for stage in STAGES
    }

    balanced_vectors = {
        stage:
            balanced_stage_vector(
                section_vectors,
                stage,
            )
        for stage in STAGES
    }

    pooled = heldout_nonlinearity(
        pooled_vectors
    ).rename(
        columns={
            "annotation_total_variation":
                "pooled_total_variation",

            "annotation_jensen_shannon_bits":
                "pooled_jensen_shannon_bits",

            "max_absolute_annotation_residual":
                "pooled_max_absolute_residual",
        }
    )

    balanced = heldout_nonlinearity(
        balanced_vectors
    ).rename(
        columns={
            "annotation_total_variation":
                "section_balanced_total_variation",

            "annotation_jensen_shannon_bits":
                "section_balanced_jensen_shannon_bits",

            "max_absolute_annotation_residual":
                "section_balanced_max_absolute_residual",
        }
    )

    comparison = pooled.merge(
        balanced,
        on=[
            "target_stage",
            "previous_stage",
            "next_stage",
            "alpha",
        ],
        how="inner",
        validate="one_to_one",
    )

    comparison[
        "tv_balanced_minus_pooled"
    ] = (
        comparison[
            "section_balanced_total_variation"
        ]
        -
        comparison[
            "pooled_total_variation"
        ]
    )

    comparison[
        "js_balanced_minus_pooled"
    ] = (
        comparison[
            "section_balanced_jensen_shannon_bits"
        ]
        -
        comparison[
            "pooled_jensen_shannon_bits"
        ]
    )

    comparison.to_csv(
        OUTPUT,
        sep="\t",
        index=False,
    )

    print()
    print(
        "=" * 132
    )

    print(
        "POOLED vs SECTION-BALANCED NONLINEARITY"
    )

    print(
        "=" * 132
    )

    print(
        comparison.to_string(
            index=False
        )
    )

    sensitivity_rows = []

    for target in PROTOCOLS:

        relevant_stages = {
            target,
            PROTOCOLS[
                target
            ][0],
            PROTOCOLS[
                target
            ][1],
        }

        relevant_sections = []

        for stage in relevant_stages:

            for section_id in section_vectors[
                stage
            ]:

                relevant_sections.append(
                    (
                        stage,
                        section_id,
                    )
                )

        for excluded_stage, excluded_section in relevant_sections:

            stage_vectors = {}

            valid = True

            for stage in STAGES:

                exclusion = (
                    excluded_section
                    if stage == excluded_stage
                    else None
                )

                if (
                    exclusion is not None
                    and len(
                        section_vectors[
                            stage
                        ]
                    ) <= 1
                ):
                    valid = False
                    break

                stage_vectors[
                    stage
                ] = balanced_stage_vector(
                    section_vectors,
                    stage,
                    exclusion,
                )

            if not valid:
                continue

            values = heldout_nonlinearity(
                stage_vectors
            )

            row = values.loc[
                values[
                    "target_stage"
                ].eq(
                    target
                )
            ].iloc[
                0
            ]

            sensitivity_rows.append(
                {
                    "target_stage":
                        target,

                    "excluded_stage":
                        excluded_stage,

                    "excluded_section":
                        excluded_section,

                    "total_variation":
                        float(
                            row[
                                "annotation_total_variation"
                            ]
                        ),

                    "jensen_shannon_bits":
                        float(
                            row[
                                "annotation_jensen_shannon_bits"
                            ]
                        ),
                }
            )

    sensitivity = pd.DataFrame(
        sensitivity_rows
    )

    sensitivity.to_csv(
        SENSITIVITY,
        sep="\t",
        index=False,
    )

    print()
    print(
        "=" * 132
    )

    print(
        "LEAVE-ONE-SECTION-OUT SENSITIVITY"
    )

    print(
        "=" * 132
    )

    summary = (
        sensitivity
        .groupby(
            "target_stage",
            sort=False,
        )
        .agg(
            tv_min=(
                "total_variation",
                "min",
            ),
            tv_median=(
                "total_variation",
                "median",
            ),
            tv_max=(
                "total_variation",
                "max",
            ),
            js_min=(
                "jensen_shannon_bits",
                "min",
            ),
            js_median=(
                "jensen_shannon_bits",
                "median",
            ),
            js_max=(
                "jensen_shannon_bits",
                "max",
            ),
            n_sensitivity_runs=(
                "total_variation",
                "size",
            ),
        )
        .reset_index()
    )

    print(
        summary.to_string(
            index=False
        )
    )

    balanced_order = (
        comparison
        .set_index(
            "target_stage"
        )
        .loc[
            list(
                PROTOCOLS
            ),
            "section_balanced_total_variation",
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    monotonic_tv = bool(
        balanced_order[
            0
        ]
        <
        balanced_order[
            1
        ]
        <
        balanced_order[
            2
        ]
    )

    balanced_js = (
        comparison
        .set_index(
            "target_stage"
        )
        .loc[
            list(
                PROTOCOLS
            ),
            "section_balanced_jensen_shannon_bits",
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    monotonic_js = bool(
        balanced_js[
            0
        ]
        <
        balanced_js[
            1
        ]
        <
        balanced_js[
            2
        ]
    )

    print()
    print(
        f"section_balanced_TV_strictly_increases_5_to_10_to_15="
        f"{monotonic_tv}"
    )

    print(
        f"section_balanced_JS_strictly_increases_5_to_10_to_15="
        f"{monotonic_js}"
    )

    print()

    print(
        "INTERPRETATION CONTRACT"
    )

    print(
        "-" * 132
    )

    print(
        "Spot-pooled composition weights sections by their spot counts."
    )

    print(
        "Section-balanced composition gives every biological section equal weight."
    )

    print(
        "Leave-one-section-out analysis tests whether a single section drives "
        "the stage-level nonlinearity estimate."
    )

    print(
        "This is a sensitivity analysis, not a new model benchmark."
    )

    print()

    print(
        f"OUTPUT={OUTPUT}"
    )

    print(
        f"SENSITIVITY={SENSITIVITY}"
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
        "ARTISTA_SECTION_BALANCED_NONLINEARITY_STATUS=PASS"
    )

    return 0


if __name__ == "__main__":

    raise SystemExit(
        main()
    )
