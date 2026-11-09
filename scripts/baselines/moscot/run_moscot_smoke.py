from __future__ import annotations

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

from moscot.problems.spatiotemporal import SpatioTemporalProblem


INPUT_FILE = Path(
    "data/benchmark/GSE184510_section_benchmark.h5ad"
)

OUTPUT_DIR = Path(
    "tc_results/external_benchmark/moscot_smoke_fullrank"
)

SOURCE_SECTION = 0
TARGET_SECTION = 1

N_SAMPLE = 512
RANDOM_SEED = 20260812

ALPHA = 0.5
EPSILON = 0.05

RANK = -1

MAX_ITERATIONS = 100
THRESHOLD = 1e-3

LINEAR_MAX_ITERATIONS = 1000
LINEAR_THRESHOLD = 1e-3


def peak_rss_mb() -> float:
    return (
        resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss
        / 1024.0
    )


def load_subset():
    source = ad.read_h5ad(
        INPUT_FILE,
        backed="r",
    )

    try:
        section = np.asarray(
            source.obs["section_order"],
            dtype=np.int64,
        )

        source_idx = np.flatnonzero(
            section == SOURCE_SECTION
        )

        target_idx = np.flatnonzero(
            section == TARGET_SECTION
        )

        rng = np.random.default_rng(
            RANDOM_SEED
        )

        source_sample = np.sort(
            rng.choice(
                source_idx,
                size=N_SAMPLE,
                replace=False,
            )
        )

        target_sample = np.sort(
            rng.choice(
                target_idx,
                size=N_SAMPLE,
                replace=False,
            )
        )

        selected = np.concatenate(
            [
                source_sample,
                target_sample,
            ]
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

        pca = np.asarray(
            source.obsm["X_pca"],
            dtype=np.float32,
        )[selected].copy()

        spatial = np.asarray(
            source.obsm["spatial"],
            dtype=np.float32,
        )[selected].copy()

        source_total = len(
            source_idx
        )

        target_total = len(
            target_idx
        )

    finally:
        source.file.close()

    if pca.shape != (
        2 * N_SAMPLE,
        40,
    ):
        raise ValueError(
            f"Unexpected PCA shape: {pca.shape}"
        )

    if spatial.shape != (
        2 * N_SAMPLE,
        2,
    ):
        raise ValueError(
            f"Unexpected spatial shape: {spatial.shape}"
        )

    if not np.isfinite(
        pca
    ).all():
        raise FloatingPointError(
            "Non-finite PCA values."
        )

    if not np.isfinite(
        spatial
    ).all():
        raise FloatingPointError(
            "Non-finite spatial values."
        )

    adata = ad.AnnData(
        X=np.zeros(
            (
                2 * N_SAMPLE,
                1,
            ),
            dtype=np.float32,
        ),
        obs=obs,
    )

    adata.var_names = [
        "TC_PLACEHOLDER"
    ]

    adata.obsm["X_pca"] = pca
    adata.obsm["spatial"] = spatial

    return (
        adata,
        source_total,
        target_total,
    )


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            INPUT_FILE
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 80)
    print(
        "moscot section 0 -> 1 "
        "full-rank reference smoke test"
    )
    print("=" * 80)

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
        "outer max_iterations:",
        MAX_ITERATIONS,
    )

    print(
        "linear max_iterations:",
        LINEAR_MAX_ITERATIONS,
    )

    print()

    load_start = time.perf_counter()

    (
        adata,
        source_total,
        target_total,
    ) = load_subset()

    load_seconds = (
        time.perf_counter()
        - load_start
    )

    print(
        "Full section sizes:"
    )

    print(
        f"  {SOURCE_SECTION}: "
        f"{source_total}"
    )

    print(
        f"  {TARGET_SECTION}: "
        f"{target_total}"
    )

    print(
        "Subset:",
        adata.shape,
    )

    print(
        "PCA:",
        adata.obsm[
            "X_pca"
        ].shape,
    )

    print(
        "Spatial:",
        adata.obsm[
            "spatial"
        ].shape,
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
        "[1/2] Preparing "
        "SpatioTemporalProblem ..."
    )

    prepare_start = (
        time.perf_counter()
    )

    problem = (
        SpatioTemporalProblem(
            adata
        )
        .prepare(
            time_key="section_order",
            spatial_key="spatial",
            joint_attr="X_pca",
            normalize_spatial=True,
            policy="sequential",
            cost="sq_euclidean",
        )
    )

    prepare_seconds = (
        time.perf_counter()
        - prepare_start
    )

    expected_key = (
        SOURCE_SECTION,
        TARGET_SECTION,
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
            f"Unexpected problems: {keys}"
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
        "[2/2] Solving "
        "full-rank FGW ..."
    )

    solve_start = (
        time.perf_counter()
    )

    problem.solve(
        alpha=ALPHA,
        epsilon=EPSILON,

        tau_a=1.0,
        tau_b=1.0,

        rank=RANK,

        scale_cost="mean",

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

        jit=True,
        device="cpu",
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
            "No solution was stored."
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

    peak_memory = (
        peak_rss_mb()
    )

    print()
    print(
        "Solution key:",
        expected_key,
    )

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
        "Peak RSS:",
        f"{peak_memory:.1f} MB",
    )

    result = {
        "source_section":
            SOURCE_SECTION,

        "target_section":
            TARGET_SECTION,

        "source_total":
            source_total,

        "target_total":
            target_total,

        "sample_per_section":
            N_SAMPLE,

        "alpha":
            ALPHA,

        "epsilon":
            EPSILON,

        "rank":
            RANK,

        "outer_max_iterations":
            MAX_ITERATIONS,

        "linear_max_iterations":
            LINEAR_MAX_ITERATIONS,

        "threshold":
            THRESHOLD,

        "converged":
            converged,

        "cost":
            cost,

        "load_seconds":
            load_seconds,

        "prepare_seconds":
            prepare_seconds,

        "solve_seconds":
            solve_seconds,

        "peak_rss_mb":
            peak_memory,
    }

    pd.DataFrame(
        [result]
    ).to_csv(
        OUTPUT_DIR
        / "fullrank_smoke_summary.csv",
        index=False,
    )

    with open(
        OUTPUT_DIR
        / "fullrank_smoke_config.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            result,
            handle,
            indent=2,
        )

    print()

    if not converged:
        print("=" * 80)
        print(
            "MOSCOT FULL-RANK "
            "REFERENCE: FAIL"
        )
        print("=" * 80)

        raise RuntimeError(
            "Full-rank FGW solver "
            "did not converge."
        )

    print("=" * 80)
    print(
        "MOSCOT FULL-RANK "
        "REFERENCE: PASS"
    )
    print("=" * 80)

    del problem
    del adata

    gc.collect()


if __name__ == "__main__":
    main()