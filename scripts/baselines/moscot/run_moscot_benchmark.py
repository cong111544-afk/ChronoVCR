from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import anndata as ad
import jax
import moscot
import numpy as np
import pandas as pd
import psutil

from moscot.problems.spatiotemporal import SpatioTemporalProblem


INPUT_FILE = Path(
    "data/benchmark/GSE184510_section_benchmark.h5ad"
)

OUTPUT_ROOT = Path(
    "tc_results/external_benchmark/moscot"
)

ALPHA = 0.5
EPSILON = 0.05

RANK = -1
BATCH_SIZE = 256

MAX_ITERATIONS = 100
THRESHOLD = 1e-3

LINEAR_MAX_ITERATIONS = 1000
LINEAR_THRESHOLD = 1e-3

MIN_AVAILABLE_RAM_GB = 6.0


STALE_OUTPUTS = (
    "transport_matrix.npy",
    "source_ids.csv",
    "target_ids.csv",
    "source_mapping.csv",
    "cluster_transition_mass.csv",
    "cluster_transition_row_normalized.csv",
    "summary.csv",
    "config.json",
)


def peak_rss_mb() -> float:
    return (
        resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss
        / 1024.0
    )


def available_ram_gb() -> float:
    return (
        psutil.virtual_memory().available
        / 1024.0**3
    )


def check_memory() -> None:
    available = available_ram_gb()

    print(
        "Available RAM:",
        f"{available:.2f} GB",
    )

    if available < MIN_AVAILABLE_RAM_GB:
        raise RuntimeError(
            f"Available RAM is only {available:.2f} GB; "
            f"at least {MIN_AVAILABLE_RAM_GB:.1f} GB "
            "is required for this full-rank run."
        )


def clear_stale_outputs(
    run_dir: Path,
) -> None:
    """
    Remove only outputs from an interrupted run.
    The input H5AD and previous benchmark pairs are untouched.
    """

    removed = []

    for name in STALE_OUTPUTS:
        path = run_dir / name

        if path.exists():
            path.unlink()
            removed.append(name)

    if removed:
        print(
            "Removed stale outputs:",
            ", ".join(removed),
        )


def load_pair(
    source_section: int,
    target_section: int,
):
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            INPUT_FILE
        )

    source = ad.read_h5ad(
        INPUT_FILE,
        backed="r",
    )

    try:
        section_order = np.asarray(
            source.obs["section_order"],
            dtype=np.int64,
        )

        source_idx = np.flatnonzero(
            section_order == source_section
        )

        target_idx = np.flatnonzero(
            section_order == target_section
        )

        if source_idx.size == 0:
            raise ValueError(
                f"Section {source_section} contains no spots."
            )

        if target_idx.size == 0:
            raise ValueError(
                f"Section {target_section} contains no spots."
            )

        selected = np.concatenate(
            (
                source_idx,
                target_idx,
            )
        )

        obs = (
            source.obs.iloc[selected][
                [
                    "section_order",
                    "benchmark_time",
                    "clusters",
                ]
            ]
            .copy()
        )

        obs["section_order"] = (
            obs["section_order"]
            .astype(np.int64)
        )

        pca_all = np.asarray(
            source.obsm["X_pca"],
            dtype=np.float32,
        )

        spatial_all = np.asarray(
            source.obsm["spatial"],
            dtype=np.float32,
        )

        pca = pca_all[
            selected
        ].copy()

        spatial = spatial_all[
            selected
        ].copy()

        obs_names = np.asarray(
            source.obs_names[selected],
            dtype=str,
        )

    finally:
        source.file.close()

    n_source = int(
        source_idx.size
    )

    n_target = int(
        target_idx.size
    )

    if pca.shape != (
        n_source + n_target,
        40,
    ):
        raise ValueError(
            f"Unexpected PCA shape: {pca.shape}"
        )

    if spatial.shape != (
        n_source + n_target,
        2,
    ):
        raise ValueError(
            f"Unexpected spatial shape: {spatial.shape}"
        )

    if not np.isfinite(pca).all():
        raise FloatingPointError(
            "Non-finite values detected in PCA40."
        )

    if not np.isfinite(spatial).all():
        raise FloatingPointError(
            "Non-finite values detected in spatial coordinates."
        )

    adata = ad.AnnData(
        X=np.zeros(
            (
                n_source + n_target,
                1,
            ),
            dtype=np.float32,
        ),
        obs=obs,
    )

    adata.obs_names = obs_names

    adata.var_names = [
        "BENCHMARK_PLACEHOLDER"
    ]

    adata.obsm["X_pca"] = pca
    adata.obsm["spatial"] = spatial

    return (
        adata,
        n_source,
        n_target,
    )


def aggregate_cluster_transition(
    coupling: np.ndarray,
    source_labels,
    target_labels,
):
    source_labels = np.asarray(
        source_labels
    )

    target_labels = np.asarray(
        target_labels
    )

    labels = np.unique(
        np.concatenate(
            (
                source_labels,
                target_labels,
            )
        )
    )

    transition = np.zeros(
        (
            len(labels),
            len(labels),
        ),
        dtype=np.float64,
    )

    label_to_index = {
        label: i
        for i, label in enumerate(labels)
    }

    for source_label in labels:
        source_mask = np.flatnonzero(
            source_labels == source_label
        )

        if source_mask.size == 0:
            continue

        for target_label in labels:
            target_mask = np.flatnonzero(
                target_labels == target_label
            )

            if target_mask.size == 0:
                continue

            transition[
                label_to_index[source_label],
                label_to_index[target_label],
            ] = coupling[
                np.ix_(
                    source_mask,
                    target_mask,
                )
            ].sum()

    row_mass = transition.sum(
        axis=1,
        keepdims=True,
    )

    normalized = np.divide(
        transition,
        row_mass,
        out=np.zeros_like(
            transition
        ),
        where=row_mass > 0,
    )

    raw_df = pd.DataFrame(
        transition,
        index=labels,
        columns=labels,
    )

    normalized_df = pd.DataFrame(
        normalized,
        index=labels,
        columns=labels,
    )

    raw_df.index.name = "source_cluster"
    raw_df.columns.name = "target_cluster"

    normalized_df.index.name = "source_cluster"
    normalized_df.columns.name = "target_cluster"

    return (
        raw_df,
        normalized_df,
    )


def build_spot_tables(
    adata,
    n_source: int,
):
    source_obs = adata.obs.iloc[
        :n_source
    ].copy()

    target_obs = adata.obs.iloc[
        n_source:
    ].copy()

    source_spatial = np.asarray(
        adata.obsm["spatial"][
            :n_source
        ],
        dtype=np.float32,
    )

    target_spatial = np.asarray(
        adata.obsm["spatial"][
            n_source:
        ],
        dtype=np.float32,
    )

    source_table = pd.DataFrame(
        {
            "spot_id":
                source_obs.index.astype(str),

            "cluster":
                source_obs["clusters"].to_numpy(),

            "x":
                source_spatial[:, 0],

            "y":
                source_spatial[:, 1],
        }
    )

    target_table = pd.DataFrame(
        {
            "spot_id":
                target_obs.index.astype(str),

            "cluster":
                target_obs["clusters"].to_numpy(),

            "x":
                target_spatial[:, 0],

            "y":
                target_spatial[:, 1],
        }
    )

    return (
        source_obs,
        target_obs,
        source_spatial,
        target_spatial,
        source_table,
        target_table,
    )


def compute_source_mapping(
    coupling: np.ndarray,
    source_obs,
    target_obs,
    source_spatial: np.ndarray,
    target_spatial: np.ndarray,
):
    row_mass = coupling.sum(
        axis=1
    )

    probabilities = np.divide(
        coupling,
        row_mass[:, None],
        out=np.zeros_like(
            coupling,
            dtype=np.float64,
        ),
        where=row_mass[:, None] > 0,
    )

    mapped_spatial = (
        probabilities
        @ target_spatial
    )

    displacement = np.linalg.norm(
        mapped_spatial
        - source_spatial,
        axis=1,
    )

    entropy = -np.sum(
        np.where(
            probabilities > 0,
            probabilities
            * np.log(
                np.clip(
                    probabilities,
                    1e-30,
                    None,
                )
            ),
            0.0,
        ),
        axis=1,
    )

    top_target = np.argmax(
        probabilities,
        axis=1,
    )

    top_probability = probabilities[
        np.arange(
            len(top_target)
        ),
        top_target,
    ]

    target_ids = (
        target_obs.index
        .astype(str)
        .to_numpy()
    )

    target_clusters = (
        target_obs["clusters"]
        .to_numpy()
    )

    return pd.DataFrame(
        {
            "source_id":
                source_obs.index.astype(str),

            "source_cluster":
                source_obs["clusters"].to_numpy(),

            "source_x":
                source_spatial[:, 0],

            "source_y":
                source_spatial[:, 1],

            "mapped_x":
                mapped_spatial[:, 0],

            "mapped_y":
                mapped_spatial[:, 1],

            "mapped_displacement":
                displacement,

            "transport_entropy":
                entropy,

            "top_target_id":
                target_ids[top_target],

            "top_target_cluster":
                target_clusters[top_target],

            "top_target_probability":
                top_probability,

            "row_mass":
                row_mass,
        }
    )


def run_pair(
    source_section: int,
    target_section: int,
) -> None:
    if target_section != (
        source_section + 1
    ):
        raise ValueError(
            "Only adjacent ordered sections are supported."
        )

    run_dir = (
        OUTPUT_ROOT
        / f"section_{source_section}_to_{target_section}"
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    clear_stale_outputs(
        run_dir
    )

    print("=" * 84)

    print(
        f"moscot full-rank FGW benchmark: "
        f"section {source_section} -> {target_section}"
    )

    print("=" * 84)

    print(
        "moscot:",
        moscot.__version__,
    )

    print(
        "JAX:",
        jax.__version__,
    )

    print(
        "JAX devices:",
        jax.devices(),
    )

    print(
        "alpha:",
        ALPHA,
    )

    print(
        "epsilon:",
        EPSILON,
    )

    print(
        "rank:",
        RANK,
    )

    print(
        "batch_size:",
        BATCH_SIZE,
    )

    print()

    check_memory()

    load_start = (
        time.perf_counter()
    )

    (
        adata,
        n_source,
        n_target,
    ) = load_pair(
        source_section,
        target_section,
    )

    load_seconds = (
        time.perf_counter()
        - load_start
    )

    print()

    print(
        "Source spots:",
        n_source,
    )

    print(
        "Target spots:",
        n_target,
    )

    print(
        "PCA:",
        adata.obsm["X_pca"].shape,
    )

    print(
        "Spatial:",
        adata.obsm["spatial"].shape,
    )

    print(
        "Load time:",
        f"{load_seconds:.3f} s",
    )

    print(
        "RSS after load:",
        f"{peak_rss_mb():.1f} MB",
    )

    print()

    print(
        "[1/3] Preparing FGW problem ..."
    )

    prepare_start = (
        time.perf_counter()
    )

    problem = (
        SpatioTemporalProblem(
            adata
        )
        .prepare(
            time_key=
                "section_order",

            spatial_key=
                "spatial",

            joint_attr=
                "X_pca",

            normalize_spatial=
                True,

            policy=
                "sequential",

            cost=
                "sq_euclidean",
        )
    )

    prepare_seconds = (
        time.perf_counter()
        - prepare_start
    )

    expected_key = (
        source_section,
        target_section,
    )

    keys = list(
        problem.problems.keys()
    )

    print(
        "Prepared problems:",
        keys,
    )

    if keys != [
        expected_key
    ]:
        raise RuntimeError(
            f"Unexpected moscot subproblems: {keys}"
        )

    print(
        "Prepare time:",
        f"{prepare_seconds:.3f} s",
    )

    print(
        "RSS after prepare:",
        f"{peak_rss_mb():.1f} MB",
    )

    print()

    print(
        "[2/3] Solving full-rank FGW ..."
    )

    solve_start = (
        time.perf_counter()
    )

    problem.solve(
        alpha=
            ALPHA,

        epsilon=
            EPSILON,

        tau_a=
            1.0,

        tau_b=
            1.0,

        rank=
            RANK,

        scale_cost=
            "mean",

        batch_size=
            BATCH_SIZE,

        max_iterations=
            MAX_ITERATIONS,

        threshold=
            THRESHOLD,

        linear_solver_kwargs={
            "max_iterations":
                LINEAR_MAX_ITERATIONS,

            "threshold":
                LINEAR_THRESHOLD,
        },

        jit=
            True,

        device=
            "cpu",
    )

    solve_seconds = (
        time.perf_counter()
        - solve_start
    )

    if (
        expected_key
        not in problem.solutions
    ):
        raise RuntimeError(
            "moscot did not store an OT solution."
        )

    solution = problem.solutions[
        expected_key
    ]

    converged = bool(
        solution.converged
    )

    cost = float(
        np.asarray(
            solution.cost
        )
    )

    print()

    print(
        "Solution shape:",
        solution.shape,
    )

    print(
        "Low rank:",
        solution.is_low_rank,
    )

    print(
        "Converged:",
        converged,
    )

    print(
        "Cost:",
        cost,
    )

    print(
        "Solve time:",
        f"{solve_seconds:.3f} s",
    )

    print(
        "RSS after solve:",
        f"{peak_rss_mb():.1f} MB",
    )

    if not converged:
        raise RuntimeError(
            "Full-rank FGW solver did not converge."
        )

    print()

    print(
        "[3/3] Materializing and saving transport ..."
    )

    coupling = np.asarray(
        solution.transport_matrix,
        dtype=np.float32,
    )

    expected_shape = (
        n_source,
        n_target,
    )

    if coupling.shape != expected_shape:
        raise ValueError(
            f"Unexpected transport matrix shape: "
            f"{coupling.shape}; "
            f"expected {expected_shape}."
        )

    if not np.isfinite(
        coupling
    ).all():
        raise FloatingPointError(
            "Transport matrix contains non-finite values."
        )

    min_coupling = float(
        coupling.min()
    )

    if min_coupling < -1e-7:
        raise ValueError(
            f"Negative transport mass detected: "
            f"{min_coupling}"
        )

    coupling = np.maximum(
        coupling,
        0.0,
    )

    (
        source_obs,
        target_obs,
        source_spatial,
        target_spatial,
        source_table,
        target_table,
    ) = build_spot_tables(
        adata,
        n_source,
    )

    (
        transition_mass,
        transition_normalized,
    ) = aggregate_cluster_transition(
        coupling,
        source_obs["clusters"],
        target_obs["clusters"],
    )

    source_mapping = compute_source_mapping(
        coupling,
        source_obs,
        target_obs,
        source_spatial,
        target_spatial,
    )

    row_mass = coupling.sum(
        axis=1
    )

    column_mass = coupling.sum(
        axis=0
    )

    np.save(
        run_dir
        / "transport_matrix.npy",
        coupling,
    )

    source_table.to_csv(
        run_dir
        / "source_ids.csv",
        index=False,
    )

    target_table.to_csv(
        run_dir
        / "target_ids.csv",
        index=False,
    )

    source_mapping.to_csv(
        run_dir
        / "source_mapping.csv",
        index=False,
    )

    transition_mass.to_csv(
        run_dir
        / "cluster_transition_mass.csv"
    )

    transition_normalized.to_csv(
        run_dir
        / "cluster_transition_row_normalized.csv"
    )

    summary = {
        "source_section":
            source_section,

        "target_section":
            target_section,

        "n_source":
            n_source,

        "n_target":
            n_target,

        "alpha":
            ALPHA,

        "epsilon":
            EPSILON,

        "rank":
            RANK,

        "batch_size":
            BATCH_SIZE,

        "converged":
            converged,

        "cost":
            cost,

        "transport_mass":
            float(
                coupling.sum()
            ),

        "row_mass_mean":
            float(
                row_mass.mean()
            ),

        "row_mass_min":
            float(
                row_mass.min()
            ),

        "row_mass_max":
            float(
                row_mass.max()
            ),

        "column_mass_mean":
            float(
                column_mass.mean()
            ),

        "column_mass_min":
            float(
                column_mass.min()
            ),

        "column_mass_max":
            float(
                column_mass.max()
            ),

        "mean_displacement":
            float(
                source_mapping[
                    "mapped_displacement"
                ].mean()
            ),

        "median_displacement":
            float(
                source_mapping[
                    "mapped_displacement"
                ].median()
            ),

        "mean_transport_entropy":
            float(
                source_mapping[
                    "transport_entropy"
                ].mean()
            ),

        "median_transport_entropy":
            float(
                source_mapping[
                    "transport_entropy"
                ].median()
            ),

        "mean_top_target_probability":
            float(
                source_mapping[
                    "top_target_probability"
                ].mean()
            ),

        "load_seconds":
            load_seconds,

        "prepare_seconds":
            prepare_seconds,

        "solve_seconds":
            solve_seconds,

        "peak_rss_mb":
            peak_rss_mb(),
    }

    pd.DataFrame(
        [summary]
    ).to_csv(
        run_dir
        / "summary.csv",
        index=False,
    )

    with open(
        run_dir
        / "config.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            summary,
            handle,
            indent=2,
        )

    print()

    print(
        "Transport matrix:",
        coupling.shape,
    )

    print(
        "Transport mass:",
        f"{summary['transport_mass']:.8f}",
    )

    print(
        "Row mass range:",
        f"{summary['row_mass_min']:.8g}",
        "to",
        f"{summary['row_mass_max']:.8g}",
    )

    print(
        "Column mass range:",
        f"{summary['column_mass_min']:.8g}",
        "to",
        f"{summary['column_mass_max']:.8g}",
    )

    print(
        "Mean displacement:",
        f"{summary['mean_displacement']:.6f}",
    )

    print(
        "Mean transport entropy:",
        f"{summary['mean_transport_entropy']:.6f}",
    )

    print(
        "Mean top-target probability:",
        f"{summary['mean_top_target_probability']:.6f}",
    )

    print(
        "Peak RSS:",
        f"{summary['peak_rss_mb']:.1f} MB",
    )

    print()

    print("=" * 84)

    print(
        "MOSCOT SECTION BENCHMARK: PASS"
    )

    print("=" * 84)

    print(
        "Results:",
        run_dir,
    )

    del coupling
    del solution
    del problem
    del adata

    gc.collect()


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run full-rank moscot FGW "
            "for one adjacent ordered-section pair."
        )
    )

    parser.add_argument(
        "--source",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--target",
        type=int,
        required=True,
    )

    return parser.parse_args()


def main():
    args = parse_args()

    run_pair(
        source_section=args.source,
        target_section=args.target,
    )


if __name__ == "__main__":
    main()