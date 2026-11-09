#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from chronovcr.paths import data_root, run_root


DATA_ROOT = data_root() / "GSE219122" / "loto"

OUTDIR = run_root() / "cross_dataset_evidence"

DETAIL = OUTDIR / "HUMAN_GENE_PROGRAM_LOO_DETAIL.tsv"
SUMMARY = OUTDIR / "HUMAN_GENE_PROGRAM_LOO_SUMMARY.tsv"
COMPARISON = OUTDIR / "HUMAN_GENE_PROGRAM_LOO_COMPARISON.tsv"

REFERENCE_PROGRAM = (
    OUTDIR
    / "HUMAN_GENE_PROGRAM_NONLINEARITY.tsv"
)

REFERENCE_GENE = (
    OUTDIR
    / "HUMAN_GENE_PROGRAM_TEMPORAL_RESIDUALS.tsv"
)

PROTOCOLS = {
    "W08": ("W05", "W09", 0.75),
    "W09": ("W08", "W12", 0.25),
}

PROGRAMS = {
    "NPC_proliferation": (
        "ASCL1",
        "SOX2",
        "MKI67",
        "TOP2A",
    ),
    "neuronal": (
        "EBF1",
        "ISL1",
    ),
    "astrocyte": (
        "MSX1",
        "GFAP",
    ),
    "ependymal": (
        "FOXJ1",
        "RFX4",
    ),
    "oligodendroglial": (
        "OLIG1",
        "OLIG2",
        "HES6",
        "MBP",
    ),
    "patterning": (
        "HES1",
        "SHH",
        "GLI3",
    ),
}

ALL_GENES = tuple(
    dict.fromkeys(
        gene
        for genes in PROGRAMS.values()
        for gene in genes
    )
)

EPS = 1e-10
MATCH_ATOL = 1e-8


def resolve_fold(
    fold: str,
) -> tuple[Path, Path]:

    directory = (
        DATA_ROOT
        / f"holdout_{fold}"
    )

    test = (
        directory
        / "spinal_loto_test.h5ad"
    )

    train = (
        directory
        / "spinal_loto.h5ad"
    )

    if not test.is_file():
        raise FileNotFoundError(test)

    if train.is_file():
        return train, test

    candidates = sorted(
        path
        for path in directory.glob("*.h5ad")
        if "_test" not in path.name
    )

    if len(candidates) != 1:
        raise RuntimeError(
            f"{fold}: expected exactly one training H5AD, "
            f"found {[str(path) for path in candidates]}"
        )

    return candidates[0], test


def gene_columns(
    var_names,
) -> list[int]:

    lookup: dict[str, list[int]] = {}

    for index, name in enumerate(
        map(str, var_names)
    ):
        lookup.setdefault(
            name.upper(),
            [],
        ).append(index)

    columns = []

    for gene in ALL_GENES:
        matches = lookup.get(
            gene.upper(),
            [],
        )

        if len(matches) != 1:
            raise RuntimeError(
                f"{gene}: expected one exact match, "
                f"found {matches}"
            )

        columns.append(
            int(matches[0])
        )

    return columns


def dense(matrix) -> np.ndarray:
    if sparse.issparse(matrix):
        matrix = matrix.toarray()

    result = np.asarray(
        matrix,
        dtype=np.float64,
    )

    if result.ndim == 1:
        result = result[:, None]

    return result


def read_selected(
    path: Path,
) -> tuple[pd.DataFrame, np.ndarray]:

    if not path.is_file():
        raise FileNotFoundError(path)

    data = ad.read_h5ad(
        path,
        backed="r",
    )

    try:
        required = [
            "stage",
            "section_id",
            "time_tc",
        ]

        missing = [
            column
            for column in required
            if column not in data.obs.columns
        ]

        if missing:
            raise RuntimeError(
                f"{path.name}: missing obs columns {missing}"
            )

        columns = gene_columns(
            data.var_names
        )

        obs = data.obs.loc[
            :,
            required,
        ].copy()

        matrix = dense(
            data[:, columns].X
        )

    finally:
        data.file.close()

    expected = (
        len(obs),
        len(ALL_GENES),
    )

    if matrix.shape != expected:
        raise RuntimeError(
            f"{path.name}: expected shape "
            f"{expected}, found {matrix.shape}"
        )

    if not np.isfinite(matrix).all():
        raise RuntimeError(
            f"{path.name}: non-finite expression"
        )

    return obs, matrix


def stage_subset(
    obs: pd.DataFrame,
    matrix: np.ndarray,
    stage: str,
) -> tuple[pd.DataFrame, np.ndarray]:

    mask = (
        obs["stage"]
        .astype(str)
        .eq(stage)
        .to_numpy()
    )

    result_obs = (
        obs.loc[mask]
        .reset_index(drop=True)
    )

    result_matrix = matrix[mask]

    if result_obs.empty:
        raise RuntimeError(
            f"No observations for {stage}"
        )

    return result_obs, result_matrix


def stage_time(
    obs: pd.DataFrame,
    stage: str,
) -> float:

    values = (
        obs.loc[
            obs["stage"]
            .astype(str)
            .eq(stage),
            "time_tc",
        ]
        .astype(float)
        .unique()
    )

    if len(values) != 1:
        raise RuntimeError(
            f"{stage}: expected one time_tc, "
            f"found {values}"
        )

    return float(values[0])


def drop_section(
    obs: pd.DataFrame,
    matrix: np.ndarray,
    section_id: str | None,
) -> tuple[pd.DataFrame, np.ndarray]:

    if section_id is None:
        return (
            obs.reset_index(drop=True),
            matrix,
        )

    keep = (
        ~obs["section_id"]
        .astype(str)
        .eq(section_id)
        .to_numpy()
    )

    result_obs = (
        obs.loc[keep]
        .reset_index(drop=True)
    )

    result_matrix = matrix[keep]

    if result_obs.empty:
        raise RuntimeError(
            f"Removing {section_id} removed all observations"
        )

    return result_obs, result_matrix


def section_weights(
    obs: pd.DataFrame,
) -> np.ndarray:

    section = (
        obs["section_id"]
        .astype(str)
    )

    section_ids = sorted(
        section.unique()
    )

    if not section_ids:
        raise RuntimeError(
            "No sections available"
        )

    weights = np.zeros(
        len(obs),
        dtype=np.float64,
    )

    for section_id in section_ids:
        mask = (
            section
            .eq(section_id)
            .to_numpy()
        )

        count = int(mask.sum())

        if count <= 0:
            raise RuntimeError(
                f"Empty section {section_id}"
            )

        weights[mask] = (
            1.0
            / len(section_ids)
            / count
        )

    if not np.isclose(
        weights.sum(),
        1.0,
        rtol=0.0,
        atol=1e-12,
    ):
        raise RuntimeError(
            "Section weights do not sum to one"
        )

    return weights


def weighted_mean(
    matrix: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:

    return np.average(
        matrix,
        axis=0,
        weights=weights,
    )


def weighted_mean_sd(
    matrix: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:

    mean = weighted_mean(
        matrix,
        weights,
    )

    variance = np.average(
        (matrix - mean) ** 2,
        axis=0,
        weights=weights,
    )

    return mean, np.sqrt(variance)


def calculate(
    previous_obs: pd.DataFrame,
    previous_x: np.ndarray,
    target_obs: pd.DataFrame,
    target_x: np.ndarray,
    future_obs: pd.DataFrame,
    future_x: np.ndarray,
    alpha: float,
) -> tuple[
    dict[str, float],
    dict[str, float],
]:

    w_previous = section_weights(
        previous_obs
    )

    w_target = section_weights(
        target_obs
    )

    w_future = section_weights(
        future_obs
    )

    endpoint_x = np.vstack(
        [
            previous_x,
            future_x,
        ]
    )

    endpoint_weights = np.concatenate(
        [
            0.5 * w_previous,
            0.5 * w_future,
        ]
    )

    endpoint_mean, endpoint_sd = weighted_mean_sd(
        endpoint_x,
        endpoint_weights,
    )

    if np.any(endpoint_sd <= EPS):
        bad = [
            ALL_GENES[index]
            for index, value in enumerate(
                endpoint_sd
            )
            if value <= EPS
        ]

        raise RuntimeError(
            f"Endpoint variance collapsed for {bad}"
        )

    previous_mean = weighted_mean(
        previous_x,
        w_previous,
    )

    target_mean = weighted_mean(
        target_x,
        w_target,
    )

    future_mean = weighted_mean(
        future_x,
        w_future,
    )

    previous_z = (
        previous_mean
        - endpoint_mean
    ) / endpoint_sd

    target_z = (
        target_mean
        - endpoint_mean
    ) / endpoint_sd

    future_z = (
        future_mean
        - endpoint_mean
    ) / endpoint_sd

    expected_z = (
        (1.0 - alpha)
        * previous_z
        +
        alpha
        * future_z
    )

    residual = (
        target_z
        - expected_z
    )

    gene_position = {
        gene:
            index
        for index, gene in enumerate(
            ALL_GENES
        )
    }

    program_rms = {}

    for program, genes in PROGRAMS.items():
        indices = np.asarray(
            [
                gene_position[gene]
                for gene in genes
            ],
            dtype=int,
        )

        values = residual[indices]

        program_rms[program] = float(
            np.sqrt(
                np.mean(
                    values ** 2
                )
            )
        )

    gene_residual = {
        gene:
            float(
                residual[
                    gene_position[gene]
                ]
            )
        for gene in ALL_GENES
    }

    return program_rms, gene_residual


def analyze_fold(
    fold: str,
) -> list[dict]:

    previous, future, alpha = PROTOCOLS[
        fold
    ]

    train_path, test_path = resolve_fold(
        fold
    )

    train_obs, train_x = read_selected(
        train_path
    )

    test_obs, test_x = read_selected(
        test_path
    )

    if fold in set(
        train_obs["stage"].astype(str)
    ):
        raise RuntimeError(
            f"{fold}: target leakage"
        )

    if set(
        test_obs["stage"].astype(str)
    ) != {fold}:
        raise RuntimeError(
            f"{fold}: unexpected test stages"
        )

    alpha_from_time = (
        stage_time(test_obs, fold)
        - stage_time(train_obs, previous)
    ) / (
        stage_time(train_obs, future)
        - stage_time(train_obs, previous)
    )

    if not np.isclose(
        alpha_from_time,
        alpha,
        rtol=0.0,
        atol=1e-8,
    ):
        raise RuntimeError(
            f"{fold}: alpha mismatch; "
            f"protocol={alpha}, "
            f"time_tc={alpha_from_time}"
        )

    stage_data = {
        previous:
            stage_subset(
                train_obs,
                train_x,
                previous,
            ),

        fold:
            stage_subset(
                test_obs,
                test_x,
                fold,
            ),

        future:
            stage_subset(
                train_obs,
                train_x,
                future,
            ),
    }

    exclusions: list[
        tuple[
            str | None,
            str | None,
        ]
    ] = [
        (
            None,
            None,
        )
    ]

    for stage in (
        previous,
        fold,
        future,
    ):
        section_ids = sorted(
            stage_data[
                stage
            ][0][
                "section_id"
            ]
            .astype(str)
            .unique()
        )

        for section_id in section_ids:
            exclusions.append(
                (
                    stage,
                    section_id,
                )
            )

    rows = []

    for (
        excluded_stage,
        excluded_section,
    ) in exclusions:

        current = {}

        for stage in (
            previous,
            fold,
            future,
        ):
            obs, matrix = stage_data[
                stage
            ]

            section_to_drop = (
                excluded_section
                if stage == excluded_stage
                else None
            )

            current[
                stage
            ] = drop_section(
                obs,
                matrix,
                section_to_drop,
            )

        program_rms, gene_residual = calculate(
            current[previous][0],
            current[previous][1],
            current[fold][0],
            current[fold][1],
            current[future][0],
            current[future][1],
            alpha,
        )

        row = {
            "fold":
                fold,

            "previous_stage":
                previous,

            "future_stage":
                future,

            "excluded_stage":
                (
                    excluded_stage
                    if excluded_stage is not None
                    else "NONE"
                ),

            "excluded_section":
                (
                    excluded_section
                    if excluded_section is not None
                    else "NONE"
                ),

            "is_baseline":
                excluded_stage is None,
        }

        for program, value in program_rms.items():
            row[
                f"{program}_rms_z"
            ] = value

        for gene, value in gene_residual.items():
            row[
                f"{gene}_residual_z"
            ] = value

        rows.append(row)

    return rows


def validate_baseline(
    detail: pd.DataFrame,
) -> None:

    if not REFERENCE_PROGRAM.is_file():
        raise FileNotFoundError(
            REFERENCE_PROGRAM
        )

    if not REFERENCE_GENE.is_file():
        raise FileNotFoundError(
            REFERENCE_GENE
        )

    reference_program = pd.read_csv(
        REFERENCE_PROGRAM,
        sep="\t",
    )

    reference_gene = pd.read_csv(
        REFERENCE_GENE,
        sep="\t",
    )

    baseline = detail.loc[
        detail[
            "is_baseline"
        ]
    ]

    if len(baseline) != 2:
        raise RuntimeError(
            f"Expected 2 baseline rows, "
            f"found {len(baseline)}"
        )

    for fold in (
        "W08",
        "W09",
    ):

        baseline_row = baseline.loc[
            baseline[
                "fold"
            ].eq(fold)
        ].iloc[0]

        for program in PROGRAMS:

            observed = float(
                baseline_row[
                    f"{program}_rms_z"
                ]
            )

            expected = float(
                reference_program.loc[
                    (
                        reference_program[
                            "fold"
                        ].eq(fold)
                    )
                    &
                    (
                        reference_program[
                            "program"
                        ].eq(program)
                    ),
                    "program_rms_z",
                ].iloc[0]
            )

            if not np.isclose(
                observed,
                expected,
                rtol=0.0,
                atol=MATCH_ATOL,
            ):
                raise RuntimeError(
                    f"{fold}/{program}: baseline RMS mismatch; "
                    f"LOO={observed}, reference={expected}"
                )

        for gene in ALL_GENES:

            observed = float(
                baseline_row[
                    f"{gene}_residual_z"
                ]
            )

            expected = float(
                reference_gene.loc[
                    (
                        reference_gene[
                            "fold"
                        ].eq(fold)
                    )
                    &
                    (
                        reference_gene[
                            "gene"
                        ].eq(gene)
                    ),
                    "residual_z",
                ].iloc[0]
            )

            if not np.isclose(
                observed,
                expected,
                rtol=0.0,
                atol=MATCH_ATOL,
            ):
                raise RuntimeError(
                    f"{fold}/{gene}: baseline residual mismatch; "
                    f"LOO={observed}, reference={expected}"
                )


def build_summary(
    detail: pd.DataFrame,
) -> pd.DataFrame:

    loo = detail.loc[
        ~detail[
            "is_baseline"
        ]
    ]

    rows = []

    for fold in (
        "W08",
        "W09",
    ):

        fold_loo = loo.loc[
            loo[
                "fold"
            ].eq(fold)
        ]

        baseline = detail.loc[
            (
                detail[
                    "fold"
                ].eq(fold)
            )
            &
            (
                detail[
                    "is_baseline"
                ]
            )
        ].iloc[0]

        for program in PROGRAMS:

            values = fold_loo[
                f"{program}_rms_z"
            ]

            rows.append(
                {
                    "fold":
                        fold,

                    "program":
                        program,

                    "baseline_rms_z":
                        float(
                            baseline[
                                f"{program}_rms_z"
                            ]
                        ),

                    "loo_rms_min":
                        float(
                            values.min()
                        ),

                    "loo_rms_median":
                        float(
                            values.median()
                        ),

                    "loo_rms_max":
                        float(
                            values.max()
                        ),

                    "n_loo_runs":
                        int(
                            len(values)
                        ),
                }
            )

    return pd.DataFrame(rows)


def build_comparison(
    summary: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    for program in PROGRAMS:

        subset = (
            summary.loc[
                summary[
                    "program"
                ].eq(program)
            ]
            .set_index(
                "fold"
            )
        )

        w08_min = float(
            subset.loc[
                "W08",
                "loo_rms_min",
            ]
        )

        w08_max = float(
            subset.loc[
                "W08",
                "loo_rms_max",
            ]
        )

        w09_min = float(
            subset.loc[
                "W09",
                "loo_rms_min",
            ]
        )

        w09_max = float(
            subset.loc[
                "W09",
                "loo_rms_max",
            ]
        )

        rows.append(
            {
                "program":
                    program,

                "W08_loo_min":
                    w08_min,

                "W08_loo_max":
                    w08_max,

                "W09_loo_min":
                    w09_min,

                "W09_loo_max":
                    w09_max,

                "W09_min_exceeds_W08_max":
                    bool(
                        w09_min
                        > w08_max
                    ),

                "W08_min_exceeds_W09_max":
                    bool(
                        w08_min
                        > w09_max
                    ),
            }
        )

    return pd.DataFrame(rows)


def main() -> int:

    print(
        "=" * 132
    )

    print(
        "ChronoVCR — HUMAN GENE-PROGRAM "
        "LEAVE-ONE-SECTION-OUT SENSITIVITY"
    )

    print(
        "=" * 132
    )

    print(
        "Primary quantity: section-balanced program RMS z-deviation"
    )

    print(
        "Sensitivity: remove one section from previous, "
        "target, or future stage"
    )

    print()

    rows = []

    for fold in (
        "W08",
        "W09",
    ):
        rows.extend(
            analyze_fold(fold)
        )

    detail = pd.DataFrame(
        rows
    )

    validate_baseline(
        detail
    )

    summary = build_summary(
        detail
    )

    comparison = build_comparison(
        summary
    )

    detail.to_csv(
        DETAIL,
        sep="\t",
        index=False,
    )

    summary.to_csv(
        SUMMARY,
        sep="\t",
        index=False,
    )

    comparison.to_csv(
        COMPARISON,
        sep="\t",
        index=False,
    )

    print(
        "BASELINE_REFERENCE_MATCH=PASS"
    )

    print()

    print(
        "LOO PROGRAM SUMMARY"
    )

    print(
        "-" * 132
    )

    print(
        summary.to_string(
            index=False
        )
    )

    print()

    print(
        "W09 vs W08 ROBUSTNESS"
    )

    print(
        "-" * 132
    )

    print(
        comparison.to_string(
            index=False
        )
    )

    indexed = comparison.set_index(
        "program"
    )

    print()

    print(
        "MECHANISM CONTRACT"
    )

    print(
        "-" * 132
    )

    for program in (
        "neuronal",
        "astrocyte",
    ):

        robust = bool(
            indexed.loc[
                program,
                "W09_min_exceeds_W08_max",
            ]
        )

        print(
            f"{program}_W09_min_exceeds_W08_max="
            f"{robust}"
        )

    w09_loo = detail.loc[
        (
            detail[
                "fold"
            ].eq(
                "W09"
            )
        )
        &
        (
            ~detail[
                "is_baseline"
            ]
        )
    ]

    for gene in (
        "EBF1",
        "ISL1",
        "GFAP",
        "MSX1",
    ):

        values = w09_loo[
            f"{gene}_residual_z"
        ]

        positive_fraction = float(
            (
                values
                > 0.0
            ).mean()
        )

        negative_fraction = float(
            (
                values
                < 0.0
            ).mean()
        )

        print(
            f"W09_{gene}_positive_fraction="
            f"{positive_fraction:.6f}"
        )

        print(
            f"W09_{gene}_negative_fraction="
            f"{negative_fraction:.6f}"
        )

    print()

    print(
        "INTERPRETATION CONTRACT"
    )

    print(
        "-" * 132
    )

    print(
        "This analysis tests whether a single section drives "
        "the Human gene-program nonlinearity result."
    )

    print(
        "Program RMS z-deviation remains the primary quantity."
    )

    print(
        "The analysis is descriptive and post-hoc."
    )

    print(
        "No differential-expression significance, TF-target "
        "regulation, correlation p-value, or causality is inferred."
    )

    print()

    print(
        f"DETAIL={DETAIL}"
    )

    print(
        f"SUMMARY={SUMMARY}"
    )

    print(
        f"COMPARISON={COMPARISON}"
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
        "No H5AD file was modified."
    )

    print(
        "No backup was created."
    )

    print()

    print(
        "HUMAN_GENE_PROGRAM_LOO_SENSITIVITY_STATUS=PASS"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
