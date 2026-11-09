from __future__ import annotations

import gc
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


INPUT_FILE = Path(
    "data/merged_data.h5ad"
)

OUTPUT_FILE = Path(
    "data/benchmark/GSE184510_section_benchmark.h5ad"
)

N_PCS = 40


def require_fields(adata):
    required_obs = {
        "time_input",
        "cell_type",
        "clusters",
    }

    required_obsm = {
        "X_pca",
        "spatial",
    }

    missing_obs = (
        required_obs
        - set(adata.obs.columns)
    )

    missing_obsm = (
        required_obsm
        - set(adata.obsm.keys())
    )

    if missing_obs:
        raise KeyError(
            "Missing obs fields: "
            + ", ".join(
                sorted(missing_obs)
            )
        )

    if missing_obsm:
        raise KeyError(
            "Missing obsm fields: "
            + ", ".join(
                sorted(missing_obsm)
            )
        )


def validate_order(values):
    values = np.asarray(
        values
    )

    unique = np.sort(
        np.unique(values)
    )

    expected = np.arange(
        len(unique)
    )

    if not np.array_equal(
        unique,
        expected,
    ):
        raise ValueError(
            "time_input is not a contiguous "
            "0-based section ordering."
        )

    return unique


def read_sparse_matrix(dataset, name):
    print(
        f"Reading {name} ..."
    )

    if sparse.issparse(
        dataset
    ):
        matrix = dataset.copy()

    elif hasattr(
        dataset,
        "to_memory",
    ):
        matrix = dataset.to_memory()

    else:
        matrix = dataset[:]

    if not sparse.issparse(
        matrix
    ):
        matrix = sparse.csr_matrix(
            matrix
        )

    matrix = matrix.tocsr().astype(
        np.float32,
        copy=False,
    )

    print(
        f"  shape={matrix.shape}"
    )

    print(
        f"  nnz={matrix.nnz:,}"
    )

    return matrix


def build_obs(adata):
    obs = adata.obs.copy()

    obs["section_order"] = (
        obs["time_input"]
        .astype(
            np.int16
        )
    )

    obs["benchmark_time"] = (
        obs["section_order"]
        .astype(
            np.float32
        )
    )

    obs["benchmark_time"] /= float(
        obs["benchmark_time"].max()
    )

    return obs


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            INPUT_FILE
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "Preparing GSE184510 "
        "ordered-section benchmark"
    )

    source = ad.read_h5ad(
        INPUT_FILE,
        backed="r",
    )

    try:
        require_fields(
            source
        )

        section_values = validate_order(
            source.obs[
                "time_input"
            ]
        )

        print(
            "Sections:",
            section_values.tolist(),
        )

        print(
            "Observations:",
            source.n_obs,
        )

        print(
            "Genes:",
            source.n_vars,
        )

        x = read_sparse_matrix(
            source.X,
            "normalized expression X",
        )

        if "raw_count" not in source.layers:
            raise KeyError(
                "raw_count layer not found."
            )

        counts = read_sparse_matrix(
            source.layers[
                "raw_count"
            ],
            "raw counts",
        )

        pca = np.asarray(
            source.obsm[
                "X_pca"
            ][
                :,
                :N_PCS
            ],
            dtype=np.float32,
        )

        spatial = np.asarray(
            source.obsm[
                "spatial"
            ],
            dtype=np.float32,
        )

        if pca.shape != (
            source.n_obs,
            N_PCS,
        ):
            raise ValueError(
                f"Unexpected PCA shape: "
                f"{pca.shape}"
            )

        if spatial.shape != (
            source.n_obs,
            2,
        ):
            raise ValueError(
                f"Unexpected spatial shape: "
                f"{spatial.shape}"
            )

        if not np.all(
            np.isfinite(
                pca
            )
        ):
            raise FloatingPointError(
                "Non-finite values in PCA."
            )

        if not np.all(
            np.isfinite(
                spatial
            )
        ):
            raise FloatingPointError(
                "Non-finite values in spatial coordinates."
            )

        obs = build_obs(
            source
        )

        var = source.var.copy()

        benchmark = ad.AnnData(
            X=x,
            obs=obs,
            var=var,
        )

        benchmark.layers[
            "counts"
        ] = counts

        benchmark.obsm[
            "X_pca"
        ] = pca

        benchmark.obsm[
            "spatial"
        ] = spatial

        benchmark.uns[
            "benchmark_info"
        ] = {
            "dataset":
                "GSE184510",

            "ordering":
                "serial_section_order",

            "biological_time":
                False,

            "n_sections":
                int(
                    len(
                        section_values
                    )
                ),

            "pca_components":
                int(
                    N_PCS
                ),

            "note":
                (
                    "section_order is an ordered "
                    "serial-section coordinate and "
                    "must not be interpreted as "
                    "biological sampling time."
                ),
        }

        benchmark.write_h5ad(
            OUTPUT_FILE,
            compression="gzip",
        )

        print()
        print(
            "Saved:",
            OUTPUT_FILE
        )

        print(
            "Output shape:",
            benchmark.shape
        )

        print(
            "PCA shape:",
            benchmark.obsm[
                "X_pca"
            ].shape
        )

        print(
            "Spatial shape:",
            benchmark.obsm[
                "spatial"
            ].shape
        )

        print(
            "Counts shape:",
            benchmark.layers[
                "counts"
            ].shape
        )

        print(
            "section_order:",
            sorted(
                benchmark.obs[
                    "section_order"
                ].unique()
            ),
        )

        del benchmark
        del x
        del counts

        gc.collect()

    finally:
        source.file.close()


if __name__ == "__main__":
    main()