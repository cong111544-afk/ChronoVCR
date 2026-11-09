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

PROGRAM_TABLE = (
    OUTDIR
    / "HUMAN_GENE_PROGRAM_NONLINEARITY.tsv"
)

GENE_TABLE = (
    OUTDIR
    / "HUMAN_GENE_PROGRAM_TEMPORAL_RESIDUALS.tsv"
)


PROTOCOLS = {
    "W08": (
        "W05",
        "W09",
        0.75,
    ),
    "W09": (
        "W08",
        "W12",
        0.25,
    ),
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
        for program in PROGRAMS.values()
        for gene in program
    )
)

EPS = 1e-10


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
        raise FileNotFoundError(
            test
        )

    if train.is_file():
        return train, test

    candidates = sorted(
        path
        for path in directory.glob(
            "*.h5ad"
        )
        if "_test" not in path.name
    )

    if len(candidates) != 1:
        raise RuntimeError(
            f"{fold}: unable to resolve exactly one training H5AD; "
            f"found {[str(path) for path in candidates]}"
        )

    return (
        candidates[0],
        test,
    )


def resolve_columns(
    var_names,
) -> list[int]:

    lookup = {}

    for index, name in enumerate(
        map(
            str,
            var_names,
        )
    ):
        lookup.setdefault(
            name.upper(),
            []
        ).append(
            index
        )

    result = []

    for gene in ALL_GENES:

        matches = lookup.get(
            gene.upper(),
            []
        )

        if len(matches) != 1:
            raise RuntimeError(
                f"{gene}: expected one exact model-space match, "
                f"found {matches}"
            )

        result.append(
            int(matches[0])
        )

    return result


def dense(
    matrix,
) -> np.ndarray:

    if sparse.issparse(
        matrix
    ):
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
) -> tuple[
    pd.DataFrame,
    np.ndarray,
]:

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

        columns = resolve_columns(
            data.var_names
        )

        obs = data.obs.loc[
            :,
            required,
        ].copy()

        matrix = dense(
            data[
                :,
                columns,
            ].X
        )

    finally:

        data.file.close()

    expected = (
        len(obs),
        len(ALL_GENES),
    )

    if matrix.shape != expected:
        raise RuntimeError(
            f"{path.name}: expected {expected}, found {matrix.shape}"
        )

    if not np.isfinite(
        matrix
    ).all():
        raise RuntimeError(
            f"{path.name}: non-finite selected expression"
        )

    return (
        obs,
        matrix,
    )


def stage_subset(
    obs: pd.DataFrame,
    matrix: np.ndarray,
    stage: str,
):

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

    return (
        result_obs,
        result_matrix,
    )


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
            f"{stage}: expected one time_tc, found {values}"
        )

    return float(
        values[0]
    )


def section_weights(
    obs: pd.DataFrame,
) -> np.ndarray:

    section = (
        obs["section_id"]
        .astype(str)
    )

    sections = sorted(
        section.unique()
    )

    if not sections:
        raise RuntimeError(
            "No sections"
        )

    weights = np.zeros(
        len(obs),
        dtype=np.float64,
    )

    for section_id in sections:

        mask = (
            section
            .eq(section_id)
            .to_numpy()
        )

        count = int(
            mask.sum()
        )

        weights[mask] = (
            1.0
            / len(sections)
            / count
        )

    if not np.isclose(
        weights.sum(),
        1.0,
        atol=1e-12,
        rtol=0.0,
    ):
        raise RuntimeError(
            "Section weights do not sum to one"
        )

    return weights


def weighted_mean(
    matrix,
    weights,
):
    return np.average(
        matrix,
        axis=0,
        weights=weights,
    )


def weighted_mean_sd(
    matrix,
    weights,
):
    mean = weighted_mean(
        matrix,
        weights,
    )

    variance = np.average(
        (
            matrix
            - mean
        )
        ** 2,
        axis=0,
        weights=weights,
    )

    return (
        mean,
        np.sqrt(
            variance
        ),
    )


def analyze_fold(
    fold: str,
):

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
        train_obs[
            "stage"
        ].astype(str)
    ):
        raise RuntimeError(
            f"{fold}: target leakage into train"
        )

    if set(
        test_obs[
            "stage"
        ].astype(str)
    ) != {
        fold
    }:
        raise RuntimeError(
            f"{fold}: unexpected test stage set"
        )

    alpha_from_time = (
        (
            stage_time(
                test_obs,
                fold,
            )
            -
            stage_time(
                train_obs,
                previous,
            )
        )
        /
        (
            stage_time(
                train_obs,
                future,
            )
            -
            stage_time(
                train_obs,
                previous,
            )
        )
    )

    if not np.isclose(
        alpha_from_time,
        alpha,
        atol=1e-8,
        rtol=0.0,
    ):
        raise RuntimeError(
            f"{fold}: alpha mismatch; "
            f"protocol={alpha}, time_tc={alpha_from_time}"
        )

    previous_obs, previous_x = stage_subset(
        train_obs,
        train_x,
        previous,
    )

    future_obs, future_x = stage_subset(
        train_obs,
        train_x,
        future,
    )

    target_obs, target_x = stage_subset(
        test_obs,
        test_x,
        fold,
    )

    w_previous = section_weights(
        previous_obs
    )

    w_future = section_weights(
        future_obs
    )

    w_target = section_weights(
        target_obs
    )

    endpoint_matrix = np.vstack(
        [
            previous_x,
            future_x,
        ]
    )

    endpoint_weights = np.concatenate(
        [
            0.5
            * w_previous,

            0.5
            * w_future,
        ]
    )

    endpoint_mean, endpoint_sd = weighted_mean_sd(
        endpoint_matrix,
        endpoint_weights,
    )

    if np.any(
        endpoint_sd <= EPS
    ):
        bad = [
            ALL_GENES[index]
            for index, value in enumerate(
                endpoint_sd
            )
            if value <= EPS
        ]

        raise RuntimeError(
            f"{fold}: zero endpoint variance for {bad}"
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

    program_rows = []
    gene_rows = []

    for program, genes in PROGRAMS.items():

        indices = np.asarray(
            [
                gene_position[
                    gene
                ]
                for gene in genes
            ],
            dtype=int,
        )

        program_residual = residual[
            indices
        ]

        endpoint_span = (
            future_z[
                indices
            ]
            -
            previous_z[
                indices
            ]
        )

        rms = float(
            np.sqrt(
                np.mean(
                    program_residual
                    ** 2
                )
            )
        )

        mean_abs = float(
            np.mean(
                np.abs(
                    program_residual
                )
            )
        )

        endpoint_rms = float(
            np.sqrt(
                np.mean(
                    endpoint_span
                    ** 2
                )
            )
        )

        normalized = (
            float(
                rms
                / endpoint_rms
            )
            if endpoint_rms > EPS
            else np.nan
        )

        dominant_local = int(
            np.argmax(
                np.abs(
                    program_residual
                )
            )
        )

        program_rows.append(
            {
                "fold":
                    fold,

                "previous_stage":
                    previous,

                "future_stage":
                    future,

                "alpha":
                    alpha,

                "program":
                    program,

                "n_markers":
                    len(
                        genes
                    ),

                "program_rms_z":
                    rms,

                "program_mean_abs_z":
                    mean_abs,

                "endpoint_span_rms_z":
                    endpoint_rms,

                "normalized_program_nonlinearity":
                    normalized,

                "dominant_residual_gene":
                    genes[
                        dominant_local
                    ],

                "previous_sections":
                    int(
                        previous_obs[
                            "section_id"
                        ].nunique()
                    ),

                "target_sections":
                    int(
                        target_obs[
                            "section_id"
                        ].nunique()
                    ),

                "future_sections":
                    int(
                        future_obs[
                            "section_id"
                        ].nunique()
                    ),
            }
        )

        for gene in genes:

            index = gene_position[
                gene
            ]

            gene_rows.append(
                {
                    "fold":
                        fold,

                    "program":
                        program,

                    "gene":
                        gene,

                    "previous_mean_z":
                        float(
                            previous_z[
                                index
                            ]
                        ),

                    "target_mean_z":
                        float(
                            target_z[
                                index
                            ]
                        ),

                    "future_mean_z":
                        float(
                            future_z[
                                index
                            ]
                        ),

                    "linear_expected_mean_z":
                        float(
                            expected_z[
                                index
                            ]
                        ),

                    "residual_z":
                        float(
                            residual[
                                index
                            ]
                        ),

                    "absolute_residual_z":
                        float(
                            abs(
                                residual[
                                    index
                                ]
                            )
                        ),
                }
            )

    return (
        program_rows,
        gene_rows,
    )


def main() -> int:

    print(
        "=" * 132
    )

    print(
        "ChronoVCR — HUMAN GENE-PROGRAM TEMPORAL NONLINEARITY"
    )

    print(
        "=" * 132
    )

    print(
        "Scaling: neighboring training endpoints only"
    )

    print(
        "Aggregation: each section receives equal total weight"
    )

    print(
        "Target stage is excluded from scaling"
    )

    print()

    program_rows = []
    gene_rows = []

    for fold in (
        "W08",
        "W09",
    ):

        fold_programs, fold_genes = analyze_fold(
            fold
        )

        program_rows.extend(
            fold_programs
        )

        gene_rows.extend(
            fold_genes
        )

    programs = pd.DataFrame(
        program_rows
    )

    genes = pd.DataFrame(
        gene_rows
    )

    programs.to_csv(
        PROGRAM_TABLE,
        sep="\t",
        index=False,
    )

    genes.to_csv(
        GENE_TABLE,
        sep="\t",
        index=False,
    )

    print(
        "PROGRAM RESULTS"
    )

    print(
        "-" * 132
    )

    print(
        programs.to_string(
            index=False
        )
    )

    print()

    print(
        "W09 vs W08 PROGRAM COMPARISON"
    )

    print(
        "-" * 132
    )

    for program in PROGRAMS:

        subset = (
            programs.loc[
                programs[
                    "program"
                ].eq(
                    program
                )
            ]
            .set_index(
                "fold"
            )
        )

        w08 = float(
            subset.loc[
                "W08",
                "program_rms_z",
            ]
        )

        w09 = float(
            subset.loc[
                "W09",
                "program_rms_z",
            ]
        )

        relative = (
            100.0
            * (
                w09
                - w08
            )
            / w08
        )

        print()

        print(
            program
        )

        print(
            f"  W08_program_rms_z={w08:.6f}"
        )

        print(
            f"  W09_program_rms_z={w09:.6f}"
        )

        print(
            f"  W09_vs_W08_percent={relative:.6f}"
        )

        print(
            "  W09_more_nonlinear="
            f"{w09 > w08}"
        )

    print()

    print(
        "GENE-LEVEL RESIDUALS"
    )

    print(
        "-" * 132
    )

    for fold in (
        "W08",
        "W09",
    ):

        print()
        print(
            fold
        )

        subset = (
            genes.loc[
                genes[
                    "fold"
                ].eq(
                    fold
                )
            ]
            .sort_values(
                "absolute_residual_z",
                ascending=False,
            )
        )

        print(
            subset[
                [
                    "program",
                    "gene",
                    "previous_mean_z",
                    "target_mean_z",
                    "future_mean_z",
                    "linear_expected_mean_z",
                    "residual_z",
                    "absolute_residual_z",
                ]
            ].to_string(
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
        "Program RMS z-deviation is the primary cross-fold descriptive quantity."
    )

    print(
        "Each gene is standardized using only the two neighboring training stages."
    )

    print(
        "Every section receives equal total probability mass."
    )

    print(
        "Higher program RMS means the held-out developmental program is less well represented by simple time-linear interpolation."
    )

    print(
        "Only markers shared by both Human formal folds are used."
    )

    print(
        "No differential-expression significance, TF-target regulation, correlation p-value, or causal inference is claimed."
    )

    print()

    print(
        f"PROGRAM_TABLE={PROGRAM_TABLE}"
    )

    print(
        f"GENE_TABLE={GENE_TABLE}"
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
        "HUMAN_GENE_PROGRAM_NONLINEARITY_STATUS=PASS"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
