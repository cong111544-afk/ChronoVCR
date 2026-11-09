#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from chronovcr.paths import data_root, run_root


DATA_ROOT = data_root() / "GSE219122" / "loto"

OUTPUT = (
    run_root()
    / "cross_dataset_evidence"
    / "HUMAN_GENE_TEMPORAL_NONLINEARITY.tsv"
)


PROTOCOLS = {
    "W08": {
        "previous": "W05",
        "future": "W09",
        "alpha": 0.75,
    },
    "W09": {
        "previous": "W08",
        "future": "W12",
        "alpha": 0.25,
    },
}

N_PROJECTIONS = 256
RANDOM_SEED = 20260822


def resolve_files(
    fold: str,
) -> tuple[Path, Path]:

    folder = (
        DATA_ROOT
        / f"holdout_{fold}"
    )

    if not folder.is_dir():
        raise FileNotFoundError(
            folder
        )

    preferred_train = (
        folder
        / "spinal_loto.h5ad"
    )

    test = (
        folder
        / "spinal_loto_test.h5ad"
    )

    if not test.is_file():
        raise FileNotFoundError(
            test
        )

    if preferred_train.is_file():
        return (
            preferred_train,
            test,
        )

    candidates = sorted(
        path
        for path in folder.glob(
            "*.h5ad"
        )
        if (
            path != test
            and "_test" not in path.name
        )
    )

    if len(
        candidates
    ) != 1:
        raise RuntimeError(
            f"{fold}: could not resolve one training H5AD; "
            f"candidates={[str(path) for path in candidates]}"
        )

    return (
        candidates[0],
        test,
    )


def read_gene_state(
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

        if "stage" not in data.obs.columns:
            raise RuntimeError(
                f"{path}: obs['stage'] is missing."
            )

        if "time_tc" not in data.obs.columns:
            raise RuntimeError(
                f"{path}: obs['time_tc'] is missing."
            )

        if "X_gene_tc" not in data.obsm:
            raise RuntimeError(
                f"{path}: obsm['X_gene_tc'] is missing."
            )

        obs = data.obs.loc[
            :,
            [
                "stage",
                "time_tc",
            ],
        ].copy()

        gene = np.asarray(
            data.obsm[
                "X_gene_tc"
            ],
            dtype=np.float64,
        )

    finally:

        data.file.close()

    if gene.ndim != 2:
        raise RuntimeError(
            f"{path}: X_gene_tc is not two-dimensional."
        )

    if gene.shape[
        0
    ] != len(
        obs
    ):
        raise RuntimeError(
            f"{path}: obs/gene row mismatch."
        )

    if gene.shape[
        1
    ] != 40:
        raise RuntimeError(
            f"{path}: expected gene dimension 40, found {gene.shape[1]}."
        )

    if not np.isfinite(
        gene
    ).all():
        raise RuntimeError(
            f"{path}: non-finite gene state."
        )

    return (
        obs,
        gene,
    )


def stage_matrix(
    obs: pd.DataFrame,
    gene: np.ndarray,
    stage: str,
) -> np.ndarray:

    mask = (
        obs[
            "stage"
        ]
        .astype(
            str
        )
        .eq(
            stage
        )
        .to_numpy()
    )

    result = gene[
        mask
    ]

    if result.shape[
        0
    ] == 0:
        raise RuntimeError(
            f"No observations found for stage {stage}."
        )

    return result


def stage_time(
    obs: pd.DataFrame,
    stage: str,
) -> float:

    mask = (
        obs[
            "stage"
        ]
        .astype(
            str
        )
        .eq(
            stage
        )
    )

    values = (
        obs.loc[
            mask,
            "time_tc",
        ]
        .astype(
            float
        )
        .unique()
    )

    if len(
        values
    ) != 1:
        raise RuntimeError(
            f"{stage}: expected one time_tc value, found {values}."
        )

    return float(
        values[0]
    )


def random_directions(
    dimension: int,
) -> np.ndarray:

    generator = np.random.default_rng(
        RANDOM_SEED
    )

    directions = generator.normal(
        size=(
            N_PROJECTIONS,
            dimension,
        )
    )

    norms = np.linalg.norm(
        directions,
        axis=1,
        keepdims=True,
    )

    if np.any(
        norms <= 0.0
    ):
        raise RuntimeError(
            "Zero projection direction generated."
        )

    return (
        directions
        / norms
    )


def sliced_w1(
    first: np.ndarray,
    second: np.ndarray,
    *,
    first_weights: np.ndarray | None = None,
    second_weights: np.ndarray | None = None,
) -> float:

    directions = random_directions(
        first.shape[
            1
        ]
    )

    distances = np.empty(
        N_PROJECTIONS,
        dtype=np.float64,
    )

    for index, direction in enumerate(
        directions
    ):

        first_projection = (
            first
            @ direction
        )

        second_projection = (
            second
            @ direction
        )

        distances[
            index
        ] = wasserstein_distance(
            first_projection,
            second_projection,
            u_weights=first_weights,
            v_weights=second_weights,
        )

    return float(
        distances.mean()
    )


def centroid_rmse(
    first_mean: np.ndarray,
    second_mean: np.ndarray,
) -> float:

    return float(
        np.sqrt(
            np.mean(
                (
                    first_mean
                    - second_mean
                )
                ** 2
            )
        )
    )


def analyze_fold(
    fold: str,
) -> dict:

    protocol = PROTOCOLS[
        fold
    ]

    previous_stage = str(
        protocol[
            "previous"
        ]
    )

    future_stage = str(
        protocol[
            "future"
        ]
    )

    alpha = float(
        protocol[
            "alpha"
        ]
    )

    train_path, test_path = resolve_files(
        fold
    )

    train_obs, train_gene = read_gene_state(
        train_path
    )

    test_obs, test_gene = read_gene_state(
        test_path
    )

    train_stages = set(
        train_obs[
            "stage"
        ].astype(
            str
        )
    )

    test_stages = set(
        test_obs[
            "stage"
        ].astype(
            str
        )
    )

    if fold in train_stages:
        raise RuntimeError(
            f"{fold}: held-out target is present in training data."
        )

    if test_stages != {
        fold
    }:
        raise RuntimeError(
            f"{fold}: unexpected test stage set {sorted(test_stages)}."
        )

    previous = stage_matrix(
        train_obs,
        train_gene,
        previous_stage,
    )

    future = stage_matrix(
        train_obs,
        train_gene,
        future_stage,
    )

    target = test_gene

    previous_time = stage_time(
        train_obs,
        previous_stage,
    )

    future_time = stage_time(
        train_obs,
        future_stage,
    )

    target_time = stage_time(
        test_obs,
        fold,
    )

    observed_alpha = (
        (
            target_time
            - previous_time
        )
        /
        (
            future_time
            - previous_time
        )
    )

    if not np.isclose(
        observed_alpha,
        alpha,
        rtol=0.0,
        atol=1e-8,
    ):
        raise RuntimeError(
            f"{fold}: alpha mismatch: configured={alpha}, "
            f"from time_tc={observed_alpha}."
        )

    mixture = np.concatenate(
        [
            previous,
            future,
        ],
        axis=0,
    )

    mixture_weights = np.concatenate(
        [
            np.full(
                previous.shape[
                    0
                ],
                (1.0 - alpha)
                / previous.shape[
                    0
                ],
                dtype=np.float64,
            ),
            np.full(
                future.shape[
                    0
                ],
                alpha
                / future.shape[
                    0
                ],
                dtype=np.float64,
            ),
        ]
    )

    if not np.isclose(
        mixture_weights.sum(),
        1.0,
        rtol=0.0,
        atol=1e-12,
    ):
        raise RuntimeError(
            f"{fold}: mixture weights do not sum to one."
        )

    target_to_mixture_sw1 = sliced_w1(
        target,
        mixture,
        second_weights=mixture_weights,
    )

    endpoint_sw1 = sliced_w1(
        previous,
        future,
    )

    if endpoint_sw1 <= 0.0:
        raise RuntimeError(
            f"{fold}: non-positive endpoint SW1."
        )

    previous_mean = previous.mean(
        axis=0
    )

    future_mean = future.mean(
        axis=0
    )

    target_mean = target.mean(
        axis=0
    )

    linear_mean = (
        (1.0 - alpha)
        * previous_mean
        +
        alpha
        * future_mean
    )

    centroid_deviation = centroid_rmse(
        target_mean,
        linear_mean,
    )

    endpoint_centroid_span = centroid_rmse(
        previous_mean,
        future_mean,
    )

    if endpoint_centroid_span <= 0.0:
        raise RuntimeError(
            f"{fold}: non-positive endpoint centroid span."
        )

    return {
        "fold":
            fold,

        "previous_stage":
            previous_stage,

        "future_stage":
            future_stage,

        "alpha":
            alpha,

        "n_previous":
            int(
                previous.shape[
                    0
                ]
            ),

        "n_target":
            int(
                target.shape[
                    0
                ]
            ),

        "n_future":
            int(
                future.shape[
                    0
                ]
            ),

        "gene_dimension":
            int(
                target.shape[
                    1
                ]
            ),

        "target_to_linear_mixture_sliced_w1":
            target_to_mixture_sw1,

        "previous_to_future_sliced_w1":
            endpoint_sw1,

        "normalized_sliced_w1_nonlinearity":
            float(
                target_to_mixture_sw1
                / endpoint_sw1
            ),

        "target_to_linear_centroid_rmse":
            centroid_deviation,

        "previous_to_future_centroid_rmse":
            endpoint_centroid_span,

        "normalized_centroid_nonlinearity":
            float(
                centroid_deviation
                / endpoint_centroid_span
            ),

        "train_file":
            str(
                train_path
            ),

        "test_file":
            str(
                test_path
            ),
    }


def main() -> int:

    print(
        "=" * 124
    )

    print(
        "ChronoVCR — HUMAN TRANSCRIPTIONAL-STATE TEMPORAL NONLINEARITY"
    )

    print(
        "=" * 124
    )

    print(
        f"gene_projections={N_PROJECTIONS}"
    )

    print(
        f"projection_seed={RANDOM_SEED}"
    )

    print()

    rows = [
        analyze_fold(
            fold
        )
        for fold in (
            "W08",
            "W09",
        )
    ]

    result = pd.DataFrame(
        rows
    )

    result.to_csv(
        OUTPUT,
        sep="\t",
        index=False,
    )

    print(
        "FOLD RESULTS"
    )

    print(
        "-" * 124
    )

    print(
        result[
            [
                "fold",
                "previous_stage",
                "future_stage",
                "alpha",
                "n_previous",
                "n_target",
                "n_future",
                "target_to_linear_mixture_sliced_w1",
                "previous_to_future_sliced_w1",
                "normalized_sliced_w1_nonlinearity",
                "target_to_linear_centroid_rmse",
                "previous_to_future_centroid_rmse",
                "normalized_centroid_nonlinearity",
            ]
        ].to_string(
            index=False
        )
    )

    indexed = result.set_index(
        "fold"
    )

    for metric in (
        "target_to_linear_mixture_sliced_w1",
        "normalized_sliced_w1_nonlinearity",
        "target_to_linear_centroid_rmse",
        "normalized_centroid_nonlinearity",
    ):

        w08 = float(
            indexed.loc[
                "W08",
                metric,
            ]
        )

        w09 = float(
            indexed.loc[
                "W09",
                metric,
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
            f"{metric}:"
        )

        print(
            f"  W08={w08:.12g}"
        )

        print(
            f"  W09={w09:.12g}"
        )

        print(
            f"  W09_vs_W08_percent={relative:.6f}"
        )

    print()

    print(
        "INTERPRETATION CONTRACT"
    )

    print(
        "-" * 124
    )

    print(
        "This is a post-hoc descriptive diagnostic, not a new benchmark "
        "and not a hyperparameter-selection criterion."
    )

    print(
        "The temporal reference is a time-weighted mixture of the two "
        "neighboring observed training stages."
    )

    print(
        "Higher target-to-mixture deviation indicates that the held-out "
        "transcriptional state is less well described by simple temporal interpolation."
    )

    print(
        "The two Human folds are not sufficient for inferential correlation analysis."
    )

    print(
        "No p-value is calculated."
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
        "HUMAN_GENE_TEMPORAL_NONLINEARITY_STATUS=PASS"
    )

    return 0


if __name__ == "__main__":

    raise SystemExit(
        main()
    )
