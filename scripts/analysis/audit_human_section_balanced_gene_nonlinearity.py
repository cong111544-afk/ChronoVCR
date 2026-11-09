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
    / "HUMAN_SECTION_BALANCED_GENE_NONLINEARITY.tsv"
)

PROTOCOLS = {
    "W08": ("W05", "W09", 0.75),
    "W09": ("W08", "W12", 0.25),
}

N_PROJECTIONS = 256
RANDOM_SEED = 20260822


def resolve_fold(fold: str) -> tuple[Path, Path]:

    directory = DATA_ROOT / f"holdout_{fold}"

    test = directory / "spinal_loto_test.h5ad"
    train = directory / "spinal_loto.h5ad"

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
            f"{fold}: expected one training H5AD, "
            f"found {[str(path) for path in candidates]}"
        )

    return candidates[0], test


def read_state(path: Path) -> tuple[pd.DataFrame, np.ndarray]:

    data = ad.read_h5ad(path, backed="r")

    try:

        required_obs = (
            "stage",
            "time_tc",
            "section_id",
        )

        missing = [
            key
            for key in required_obs
            if key not in data.obs.columns
        ]

        if missing:
            raise RuntimeError(
                f"{path}: missing obs columns {missing}"
            )

        if "X_gene_tc" not in data.obsm:
            raise RuntimeError(
                f"{path}: X_gene_tc is missing"
            )

        obs = data.obs.loc[
            :,
            list(required_obs),
        ].copy()

        gene = np.asarray(
            data.obsm["X_gene_tc"],
            dtype=np.float64,
        )

    finally:

        data.file.close()

    if gene.shape != (len(obs), 40):
        raise RuntimeError(
            f"{path}: unexpected X_gene_tc shape {gene.shape}"
        )

    if not np.isfinite(gene).all():
        raise RuntimeError(
            f"{path}: non-finite X_gene_tc"
        )

    return obs, gene


def stage_subset(
    obs: pd.DataFrame,
    gene: np.ndarray,
    stage: str,
) -> tuple[pd.DataFrame, np.ndarray]:

    mask = (
        obs["stage"]
        .astype(str)
        .eq(stage)
        .to_numpy()
    )

    stage_obs = obs.loc[
        mask
    ].reset_index(
        drop=True
    )

    stage_gene = gene[
        mask
    ]

    if len(stage_obs) == 0:
        raise RuntimeError(
            f"No observations for {stage}"
        )

    return stage_obs, stage_gene


def balanced_weights(
    obs: pd.DataFrame,
) -> np.ndarray:

    section = obs[
        "section_id"
    ].astype(str)

    sections = sorted(
        section.unique()
    )

    n_sections = len(
        sections
    )

    if n_sections == 0:
        raise RuntimeError(
            "No sections found"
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

        if count <= 0:
            raise RuntimeError(
                f"Empty section {section_id}"
            )

        weights[
            mask
        ] = (
            1.0
            / n_sections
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


def projection_directions() -> np.ndarray:

    generator = np.random.default_rng(
        RANDOM_SEED
    )

    directions = generator.normal(
        size=(
            N_PROJECTIONS,
            40,
        )
    )

    directions /= np.linalg.norm(
        directions,
        axis=1,
        keepdims=True,
    )

    return directions


DIRECTIONS = projection_directions()


def sliced_w1(
    first: np.ndarray,
    second: np.ndarray,
    first_weights: np.ndarray,
    second_weights: np.ndarray,
) -> float:

    values = np.empty(
        N_PROJECTIONS,
        dtype=np.float64,
    )

    for index, direction in enumerate(
        DIRECTIONS
    ):

        values[index] = wasserstein_distance(
            first @ direction,
            second @ direction,
            u_weights=first_weights,
            v_weights=second_weights,
        )

    return float(
        values.mean()
    )


def centroid_rmse(
    first: np.ndarray,
    second: np.ndarray,
) -> float:

    return float(
        np.sqrt(
            np.mean(
                (
                    first - second
                )
                ** 2
            )
        )
    )


def analyze(fold: str) -> dict:

    previous_stage, future_stage, alpha = PROTOCOLS[
        fold
    ]

    train_path, test_path = resolve_fold(
        fold
    )

    train_obs, train_gene = read_state(
        train_path
    )

    test_obs, test_gene = read_state(
        test_path
    )

    previous_obs, previous = stage_subset(
        train_obs,
        train_gene,
        previous_stage,
    )

    future_obs, future = stage_subset(
        train_obs,
        train_gene,
        future_stage,
    )

    target_obs, target = stage_subset(
        test_obs,
        test_gene,
        fold,
    )

    previous_weights = balanced_weights(
        previous_obs
    )

    future_weights = balanced_weights(
        future_obs
    )

    target_weights = balanced_weights(
        target_obs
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
            (1.0 - alpha)
            * previous_weights,
            alpha
            * future_weights,
        ]
    )

    target_to_mixture = sliced_w1(
        target,
        mixture,
        target_weights,
        mixture_weights,
    )

    endpoint_distance = sliced_w1(
        previous,
        future,
        previous_weights,
        future_weights,
    )

    previous_mean = weighted_mean(
        previous,
        previous_weights,
    )

    future_mean = weighted_mean(
        future,
        future_weights,
    )

    target_mean = weighted_mean(
        target,
        target_weights,
    )

    expected_mean = (
        (1.0 - alpha)
        * previous_mean
        +
        alpha
        * future_mean
    )

    target_centroid = centroid_rmse(
        target_mean,
        expected_mean,
    )

    endpoint_centroid = centroid_rmse(
        previous_mean,
        future_mean,
    )

    if (
        endpoint_distance <= 0.0
        or endpoint_centroid <= 0.0
    ):
        raise RuntimeError(
            f"{fold}: non-positive normalization span"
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

        "section_balanced_target_to_mixture_sliced_w1":
            target_to_mixture,

        "section_balanced_endpoint_sliced_w1":
            endpoint_distance,

        "section_balanced_normalized_sliced_w1":
            float(
                target_to_mixture
                / endpoint_distance
            ),

        "section_balanced_target_centroid_rmse":
            target_centroid,

        "section_balanced_endpoint_centroid_rmse":
            endpoint_centroid,

        "section_balanced_normalized_centroid":
            float(
                target_centroid
                / endpoint_centroid
            ),
    }


def main() -> int:

    print(
        "=" * 124
    )

    print(
        "ChronoVCR — HUMAN SECTION-BALANCED TRANSCRIPTIONAL NONLINEARITY"
    )

    print(
        "=" * 124
    )

    print(
        f"projections={N_PROJECTIONS}"
    )

    print(
        f"projection_seed={RANDOM_SEED}"
    )

    rows = [
        analyze("W08"),
        analyze("W09"),
    ]

    table = pd.DataFrame(
        rows
    )

    table.to_csv(
        OUTPUT,
        sep="\t",
        index=False,
    )

    print()
    print(
        "SECTION-BALANCED RESULTS"
    )

    print(
        "-" * 124
    )

    print(
        table.to_string(
            index=False
        )
    )

    indexed = table.set_index(
        "fold"
    )

    for metric in (
        "section_balanced_normalized_sliced_w1",
        "section_balanced_normalized_centroid",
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
                w09 - w08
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

    sw1_support = bool(
        indexed.loc[
            "W09",
            "section_balanced_normalized_sliced_w1",
        ]
        >
        indexed.loc[
            "W08",
            "section_balanced_normalized_sliced_w1",
        ]
    )

    centroid_support = bool(
        indexed.loc[
            "W09",
            "section_balanced_normalized_centroid",
        ]
        >
        indexed.loc[
            "W08",
            "section_balanced_normalized_centroid",
        ]
    )

    print()
    print(
        f"W09_more_nonlinear_than_W08_by_section_balanced_SW1={sw1_support}"
    )

    print(
        f"W09_more_nonlinear_than_W08_by_section_balanced_centroid="
        f"{centroid_support}"
    )

    print()
    print(
        "INTERPRETATION CONTRACT"
    )
    print(
        "-" * 124
    )

    print(
        "Each section receives equal total probability mass within its stage."
    )

    print(
        "This tests whether unequal spot counts across sections drive the "
        "Human temporal-nonlinearity result."
    )

    print(
        "The analysis is descriptive and post-hoc."
    )

    print(
        "No inferential p-value is calculated because there are only two "
        "Human held-out stages."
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
        "No H5AD file was modified."
    )
    print(
        "No backup was created."
    )

    print()
    print(
        "HUMAN_SECTION_BALANCED_GENE_NONLINEARITY_STATUS=PASS"
    )

    return 0


if __name__ == "__main__":

    raise SystemExit(
        main()
    )
