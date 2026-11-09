#!/usr/bin/env python3
from __future__ import annotations

import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


ROOT = Path(__file__).resolve().parents[2]
LOTO = ROOT / "data" / "ARTISTA_external_validation" / "loto"
OUTDIR = ROOT / "experiments" / "cross_dataset_evidence"

DETAIL = OUTDIR / "ARTISTA_GENE_PROGRAM_LOO_DETAIL.tsv"
SUMMARY = OUTDIR / "ARTISTA_GENE_PROGRAM_LOO_SUMMARY.tsv"

REFERENCE_PROGRAM = OUTDIR / "ARTISTA_GENE_PROGRAM_NONLINEARITY.tsv"
REFERENCE_GENE = OUTDIR / "ARTISTA_GENE_TEMPORAL_RESIDUALS.tsv"

PROTOCOLS = {
    "5DPI": ("2DPI", "10DPI", 0.375),
    "10DPI": ("5DPI", "15DPI", 0.500),
    "15DPI": ("10DPI", "20DPI", 0.500),
}

REACTIVE_GENES = (
    "NES",
    "KRT18",
    "S100A10",
    "NPTX1",
)

ALL_GENES = REACTIVE_GENES + ("CCND1",)

EPS = 1e-10
MATCH_ATOL = 1e-8


def tokens(name: str) -> set[str]:
    text = str(name).upper()
    result = set(
        re.findall(
            r"[A-Z0-9][A-Z0-9._-]*",
            text,
        )
    )
    result.add(text)
    return result


def gene_columns(var_names) -> list[int]:
    lookup: dict[str, list[int]] = {}

    for index, name in enumerate(map(str, var_names)):
        for token in tokens(name):
            lookup.setdefault(token, []).append(index)

    columns: list[int] = []

    for gene in ALL_GENES:
        matches = lookup.get(gene, [])

        if len(matches) != 1:
            raise RuntimeError(
                f"{gene}: expected exactly one model-space match, "
                f"found {matches}"
            )

        columns.append(int(matches[0]))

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
            data[
                :,
                columns,
            ].X
        )

    finally:
        data.file.close()

    expected_shape = (
        len(obs),
        len(ALL_GENES),
    )

    if matrix.shape != expected_shape:
        raise RuntimeError(
            f"{path.name}: expected matrix shape "
            f"{expected_shape}, found {matrix.shape}"
        )

    if not np.isfinite(matrix).all():
        raise RuntimeError(
            f"{path.name}: non-finite expression values"
        )

    return obs, matrix


def subset_stage(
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

    stage_obs = (
        obs.loc[mask]
        .reset_index(drop=True)
    )

    stage_matrix = matrix[mask]

    if stage_obs.empty:
        raise RuntimeError(
            f"No observations found for stage {stage}"
        )

    return stage_obs, stage_matrix


def stage_time(
    obs: pd.DataFrame,
    stage: str,
) -> float:

    values = (
        obs.loc[
            obs["stage"].astype(str).eq(stage),
            "time_tc",
        ]
        .astype(float)
        .unique()
    )

    if len(values) != 1:
        raise RuntimeError(
            f"{stage}: expected one time_tc value, "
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
            f"Excluding section {section_id} "
            f"removed all observations"
        )

    return result_obs, result_matrix


def section_weights(
    obs: pd.DataFrame,
) -> np.ndarray:

    section = obs["section_id"].astype(str)
    section_ids = sorted(section.unique())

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
                f"Section {section_id} is empty"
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
            "Section-balanced weights do not sum to one"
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


def diagnostic(
    previous_obs: pd.DataFrame,
    previous_x: np.ndarray,
    target_obs: pd.DataFrame,
    target_x: np.ndarray,
    future_obs: pd.DataFrame,
    future_x: np.ndarray,
    alpha: float,
) -> tuple[
    float,
    float,
    float,
    np.ndarray,
]:

    previous_weights = section_weights(
        previous_obs
    )

    target_weights = section_weights(
        target_obs
    )

    future_weights = section_weights(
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
            0.5 * previous_weights,
            0.5 * future_weights,
        ]
    )

    endpoint_mean, endpoint_sd = weighted_mean_sd(
        endpoint_x,
        endpoint_weights,
    )

    if np.any(endpoint_sd <= EPS):
        bad_genes = [
            ALL_GENES[index]
            for index, value in enumerate(endpoint_sd)
            if value <= EPS
        ]

        raise RuntimeError(
            f"Endpoint variance collapsed for genes "
            f"{bad_genes}"
        )

    previous_mean = weighted_mean(
        previous_x,
        previous_weights,
    )

    target_mean = weighted_mean(
        target_x,
        target_weights,
    )

    future_mean = weighted_mean(
        future_x,
        future_weights,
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

    reactive = residual[
        :len(REACTIVE_GENES)
    ]

    reactive_rms = float(
        np.sqrt(
            np.mean(
                reactive ** 2
            )
        )
    )

    reactive_mean_abs = float(
        np.mean(
            np.abs(
                reactive
            )
        )
    )

    ccnd1_residual = float(
        residual[-1]
    )

    return (
        reactive_rms,
        reactive_mean_abs,
        ccnd1_residual,
        residual,
    )


def analyze_target(
    target: str,
) -> list[dict]:

    previous, future, alpha = PROTOCOLS[
        target
    ]

    folder = (
        LOTO
        / f"holdout_{target}"
    )

    train_obs, train_x = read_selected(
        folder
        / "artista_loto.h5ad"
    )

    test_obs, test_x = read_selected(
        folder
        / "artista_loto_test.h5ad"
    )

    if target in set(
        train_obs["stage"].astype(str)
    ):
        raise RuntimeError(
            f"{target}: held-out target appears "
            f"in training data"
        )

    test_stages = set(
        test_obs["stage"].astype(str)
    )

    if test_stages != {target}:
        raise RuntimeError(
            f"{target}: unexpected stages "
            f"in test data: {sorted(test_stages)}"
        )

    alpha_from_time = (
        stage_time(test_obs, target)
        -
        stage_time(train_obs, previous)
    ) / (
        stage_time(train_obs, future)
        -
        stage_time(train_obs, previous)
    )

    if not np.isclose(
        alpha_from_time,
        alpha,
        rtol=0.0,
        atol=1e-8,
    ):
        raise RuntimeError(
            f"{target}: alpha mismatch; "
            f"protocol={alpha}, "
            f"time_tc={alpha_from_time}"
        )

    stage_data = {
        previous:
            subset_stage(
                train_obs,
                train_x,
                previous,
            ),

        target:
            subset_stage(
                test_obs,
                test_x,
                target,
            ),

        future:
            subset_stage(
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
        target,
        future,
    ):
        stage_obs = stage_data[
            stage
        ][0]

        section_ids = sorted(
            stage_obs[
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
            target,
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

        (
            reactive_rms,
            reactive_mean_abs,
            ccnd1_residual,
            residual,
        ) = diagnostic(
            current[previous][0],
            current[previous][1],
            current[target][0],
            current[target][1],
            current[future][0],
            current[future][1],
            alpha,
        )

        row = {
            "target_stage":
                target,

            "previous_stage":
                previous,

            "future_stage":
                future,

            "alpha":
                alpha,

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

            "previous_sections_remaining":
                int(
                    current[
                        previous
                    ][0][
                        "section_id"
                    ].nunique()
                ),

            "target_sections_remaining":
                int(
                    current[
                        target
                    ][0][
                        "section_id"
                    ].nunique()
                ),

            "future_sections_remaining":
                int(
                    current[
                        future
                    ][0][
                        "section_id"
                    ].nunique()
                ),

            "reactive_program_rms_z":
                reactive_rms,

            "reactive_program_mean_abs_z":
                reactive_mean_abs,

            "ccnd1_residual_z":
                ccnd1_residual,
        }

        for index, gene in enumerate(
            ALL_GENES
        ):
            row[
                f"{gene}_residual_z"
            ] = float(
                residual[index]
            )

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

    program_reference = pd.read_csv(
        REFERENCE_PROGRAM,
        sep="\t",
    )

    gene_reference = pd.read_csv(
        REFERENCE_GENE,
        sep="\t",
    )

    baseline = detail.loc[
        detail["is_baseline"]
    ]

    if len(baseline) != 3:
        raise RuntimeError(
            f"Expected 3 baseline rows, "
            f"found {len(baseline)}"
        )

    for target in PROTOCOLS:

        observed_rms = float(
            baseline.loc[
                baseline[
                    "target_stage"
                ].eq(target),
                "reactive_program_rms_z",
            ].iloc[0]
        )

        expected_rms = float(
            program_reference.loc[
                (
                    program_reference[
                        "target_stage"
                    ].eq(target)
                )
                &
                (
                    program_reference[
                        "program"
                    ].eq(
                        "reactive_EGC_rIPC"
                    )
                ),
                "target_deviation_rms_z",
            ].iloc[0]
        )

        if not np.isclose(
            observed_rms,
            expected_rms,
            rtol=0.0,
            atol=MATCH_ATOL,
        ):
            raise RuntimeError(
                f"{target}: reactive baseline mismatch; "
                f"LOO={observed_rms}, "
                f"reference={expected_rms}"
            )

        observed_ccnd1 = float(
            baseline.loc[
                baseline[
                    "target_stage"
                ].eq(target),
                "ccnd1_residual_z",
            ].iloc[0]
        )

        expected_ccnd1 = float(
            gene_reference.loc[
                (
                    gene_reference[
                        "target_stage"
                    ].eq(target)
                )
                &
                (
                    gene_reference[
                        "gene"
                    ].eq(
                        "CCND1"
                    )
                ),
                "residual_z",
            ].iloc[0]
        )

        if not np.isclose(
            observed_ccnd1,
            expected_ccnd1,
            rtol=0.0,
            atol=MATCH_ATOL,
        ):
            raise RuntimeError(
                f"{target}: CCND1 baseline mismatch; "
                f"LOO={observed_ccnd1}, "
                f"reference={expected_ccnd1}"
            )


def build_summary(
    detail: pd.DataFrame,
) -> pd.DataFrame:

    loo = detail.loc[
        ~detail["is_baseline"]
    ]

    rows = []

    for target in PROTOCOLS:

        subset = loo.loc[
            loo[
                "target_stage"
            ].eq(target)
        ]

        baseline = detail.loc[
            (
                detail[
                    "target_stage"
                ].eq(target)
            )
            &
            (
                detail[
                    "is_baseline"
                ]
            )
        ].iloc[0]

        row = {
            "target_stage":
                target,

            "baseline_reactive_rms_z":
                float(
                    baseline[
                        "reactive_program_rms_z"
                    ]
                ),

            "loo_reactive_rms_min":
                float(
                    subset[
                        "reactive_program_rms_z"
                    ].min()
                ),

            "loo_reactive_rms_median":
                float(
                    subset[
                        "reactive_program_rms_z"
                    ].median()
                ),

            "loo_reactive_rms_max":
                float(
                    subset[
                        "reactive_program_rms_z"
                    ].max()
                ),

            "baseline_ccnd1_residual_z":
                float(
                    baseline[
                        "ccnd1_residual_z"
                    ]
                ),

            "loo_ccnd1_residual_min":
                float(
                    subset[
                        "ccnd1_residual_z"
                    ].min()
                ),

            "loo_ccnd1_residual_median":
                float(
                    subset[
                        "ccnd1_residual_z"
                    ].median()
                ),

            "loo_ccnd1_residual_max":
                float(
                    subset[
                        "ccnd1_residual_z"
                    ].max()
                ),

            "n_loo_runs":
                int(
                    len(subset)
                ),
        }

        for gene in REACTIVE_GENES:
            values = subset[
                f"{gene}_residual_z"
            ]

            row[
                f"{gene}_positive_fraction"
            ] = float(
                (
                    values
                    > 0.0
                ).mean()
            )

        rows.append(row)

    return pd.DataFrame(rows)


def main() -> int:

    print(
        "=" * 132
    )

    print(
        "ChronoVCR — ARTISTA GENE-PROGRAM "
        "LEAVE-ONE-SECTION-OUT SENSITIVITY"
    )

    print(
        "=" * 132
    )

    print(
        "Scaling: neighboring training endpoints only"
    )

    print(
        "Stage aggregation: section-balanced"
    )

    print(
        "Sensitivity: remove one section from "
        "previous, target, or future stage"
    )

    print()

    rows = []

    for target in (
        "5DPI",
        "10DPI",
        "15DPI",
    ):
        rows.extend(
            analyze_target(target)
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

    print(
        "BASELINE_REFERENCE_MATCH=PASS"
    )

    print()

    print(
        "LEAVE-ONE-SECTION-OUT SUMMARY"
    )

    print(
        "-" * 132
    )

    print(
        summary.to_string(
            index=False
        )
    )

    indexed = summary.set_index(
        "target_stage"
    )

    fifteen_min = float(
        indexed.loc[
            "15DPI",
            "loo_reactive_rms_min",
        ]
    )

    five_max = float(
        indexed.loc[
            "5DPI",
            "loo_reactive_rms_max",
        ]
    )

    ten_max = float(
        indexed.loc[
            "10DPI",
            "loo_reactive_rms_max",
        ]
    )

    print()

    print(
        "ROBUSTNESS CONTRACT"
    )

    print(
        "-" * 132
    )

    print(
        f"15DPI_reactive_LOO_min="
        f"{fifteen_min:.6f}"
    )

    print(
        f"5DPI_reactive_LOO_max="
        f"{five_max:.6f}"
    )

    print(
        f"10DPI_reactive_LOO_max="
        f"{ten_max:.6f}"
    )

    print(
        "15DPI_reactive_min_exceeds_5DPI_max="
        f"{fifteen_min > five_max}"
    )

    print(
        "15DPI_reactive_min_exceeds_10DPI_max="
        f"{fifteen_min > ten_max}"
    )

    fifteen = detail.loc[
        (
            detail[
                "target_stage"
            ].eq(
                "15DPI"
            )
        )
        &
        (
            ~detail[
                "is_baseline"
            ]
        )
    ]

    for gene in REACTIVE_GENES:

        positive_all = bool(
            (
                fifteen[
                    f"{gene}_residual_z"
                ]
                > 0.0
            ).all()
        )

        print(
            f"15DPI_{gene}_positive_in_all_LOO="
            f"{positive_all}"
        )

    ccnd1_positive_all = bool(
        (
            fifteen[
                "ccnd1_residual_z"
            ]
            > 0.0
        ).all()
    )

    print(
        "15DPI_CCND1_positive_in_all_LOO="
        f"{ccnd1_positive_all}"
    )

    print()

    print(
        "INTERPRETATION CONTRACT"
    )

    print(
        "-" * 132
    )

    print(
        "Primary quantities are reactive-program RMS "
        "z-deviation and raw standardized CCND1 residual."
    )

    print(
        "The unstable CCND1 residual/endpoint-span ratio "
        "is intentionally excluded."
    )

    print(
        "Positive 15DPI residuals mean expression lies above "
        "the time-linear expectation defined by 10DPI and 20DPI."
    )

    print(
        "No differential-expression significance, TF-target "
        "regulation, or causal inference is claimed."
    )

    print()

    print(
        f"DETAIL={DETAIL}"
    )

    print(
        f"SUMMARY={SUMMARY}"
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
        "ARTISTA_GENE_PROGRAM_LOO_SENSITIVITY_STATUS=PASS"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
