from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
from scipy import sparse


BENCHMARK_FILE = Path(
    "data/benchmark/GSE184510_section_benchmark.h5ad"
)

EXPECTED_SHAPE = (
    21696,
    22117,
)

EXPECTED_PCA_SHAPE = (
    21696,
    40,
)

EXPECTED_SPATIAL_SHAPE = (
    21696,
    2,
)

EXPECTED_SECTION_ORDER = np.arange(
    8,
    dtype=np.int64,
)

COUNT_SAMPLE_ROWS = 256
RANDOM_SEED = 20260812


def inspect_disk_layout(
    path: Path,
) -> None:
    print()
    print("HDF5 layout")

    with h5py.File(
        path,
        "r",
    ) as handle:
        if "layers" not in handle:
            raise KeyError(
                "H5AD does not contain /layers."
            )

        disk_layers = list(
            handle["layers"].keys()
        )

        print(
            "  /layers:",
            disk_layers,
        )

        if disk_layers != [
            "counts"
        ]:
            raise ValueError(
                "Unexpected on-disk layers: "
                f"{disk_layers}"
            )

        required_groups = (
            "X",
            "obs",
            "var",
            "obsm",
            "layers",
            "uns",
        )

        missing = [
            key
            for key in required_groups
            if key not in handle
        ]

        if missing:
            raise KeyError(
                "Missing HDF5 groups: "
                + ", ".join(
                    missing
                )
            )

    print(
        "  disk layer QC: PASS"
    )


def matrix_shape(
    matrix,
):
    shape = getattr(
        matrix,
        "shape",
        None,
    )

    if shape is None:
        return None

    return tuple(
        shape
    )


def sample_nonzero_values(
    matrix,
    n_rows: int,
    seed: int,
):
    rng = np.random.default_rng(
        seed
    )

    rows = rng.choice(
        matrix.shape[0],
        size=min(
            n_rows,
            matrix.shape[0],
        ),
        replace=False,
    )

    rows = np.sort(
        rows
    )

    block = matrix[
        rows,
        :
    ]

    if hasattr(
        block,
        "to_memory",
    ):
        block = block.to_memory()

    if sparse.issparse(
        block
    ):
        values = block.data

    else:
        values = np.asarray(
            block
        ).ravel()

        values = values[
            values != 0
        ]

    return np.asarray(
        values,
        dtype=np.float64,
    )


def validate_counts(
    counts,
) -> None:
    values = sample_nonzero_values(
        counts,
        COUNT_SAMPLE_ROWS,
        RANDOM_SEED,
    )

    if values.size == 0:
        raise ValueError(
            "No non-zero count values "
            "were found in sampled rows."
        )

    finite = np.all(
        np.isfinite(
            values
        )
    )

    nonnegative = np.all(
        values >= 0
    )

    integer_like = np.isclose(
        values,
        np.round(
            values
        ),
        atol=1e-6,
    )

    integer_fraction = float(
        np.mean(
            integer_like
        )
    )

    print()
    print("Counts QC")

    print(
        "  sampled non-zero values:",
        values.size,
    )

    print(
        "  finite:",
        finite,
    )

    print(
        "  nonnegative:",
        nonnegative,
    )

    print(
        "  integer-like fraction:",
        f"{integer_fraction:.6f}",
    )

    print(
        "  sampled min:",
        float(
            np.min(
                values
            )
        ),
    )

    print(
        "  sampled max:",
        float(
            np.max(
                values
            )
        ),
    )

    if not finite:
        raise FloatingPointError(
            "Non-finite values found "
            "in counts."
        )

    if not nonnegative:
        raise ValueError(
            "Negative values found "
            "in counts."
        )

    if integer_fraction < 0.999:
        raise ValueError(
            "counts layer is not "
            "sufficiently integer-like."
        )

    print(
        "  count-like QC: PASS"
    )


def validate_layers(
    adata,
) -> None:
    keys = list(
        adata.layers.keys()
    )

    print()
    print("AnnData layer API")

    print(
        "  raw keys:",
        [
            repr(key)
            for key in keys
        ],
    )

    if "counts" not in keys:
        raise KeyError(
            "counts layer is missing."
        )

    allowed = {
        None,
        "counts",
    }

    unexpected = [
        key
        for key in keys
        if key not in allowed
    ]

    if unexpected:
        raise ValueError(
            "Unexpected AnnData layer keys: "
            + ", ".join(
                repr(key)
                for key in unexpected
            )
        )

    if None in keys:
        x_alias = adata.layers[
            None
        ]

        if matrix_shape(
            x_alias
        ) != EXPECTED_SHAPE:
            raise ValueError(
                "layers[None] does not "
                "match X dimensions."
            )

        print(
            "  None key:",
            "expected X alias",
        )

        print(
            "  layers[None] shape:",
            matrix_shape(
                x_alias
            ),
        )

    print(
        "  counts shape:",
        matrix_shape(
            adata.layers[
                "counts"
            ]
        ),
    )

    print(
        "  layer API QC: PASS"
    )


def validate_obsm(
    adata,
) -> None:
    print()
    print("Embeddings / spatial coordinates")

    required = (
        "X_pca",
        "spatial",
    )

    for key in required:
        if key not in adata.obsm:
            raise KeyError(
                f"Missing obsm field: "
                f"{key}"
            )

    pca_shape = matrix_shape(
        adata.obsm[
            "X_pca"
        ]
    )

    spatial_shape = matrix_shape(
        adata.obsm[
            "spatial"
        ]
    )

    print(
        "  X_pca:",
        pca_shape,
    )

    print(
        "  spatial:",
        spatial_shape,
    )

    if pca_shape != EXPECTED_PCA_SHAPE:
        raise ValueError(
            "Unexpected X_pca shape: "
            f"{pca_shape}"
        )

    if spatial_shape != EXPECTED_SPATIAL_SHAPE:
        raise ValueError(
            "Unexpected spatial shape: "
            f"{spatial_shape}"
        )

    pca_sample = np.asarray(
        adata.obsm[
            "X_pca"
        ][
            :1000,
            :
        ],
        dtype=np.float32,
    )

    spatial_sample = np.asarray(
        adata.obsm[
            "spatial"
        ][
            :1000,
            :
        ],
        dtype=np.float32,
    )

    if not np.all(
        np.isfinite(
            pca_sample
        )
    ):
        raise FloatingPointError(
            "Non-finite values in X_pca."
        )

    if not np.all(
        np.isfinite(
            spatial_sample
        )
    ):
        raise FloatingPointError(
            "Non-finite values in spatial."
        )

    print(
        "  finite-value QC: PASS"
    )


def validate_obs(
    adata,
) -> None:
    required = (
        "section_order",
        "benchmark_time",
        "cell_type",
        "clusters",
    )

    print()
    print("Observation metadata")

    missing = [
        key
        for key in required
        if key not in adata.obs.columns
    ]

    if missing:
        raise KeyError(
            "Missing obs columns: "
            + ", ".join(
                missing
            )
        )

    section_order = np.sort(
        np.asarray(
            adata.obs[
                "section_order"
            ].unique(),
            dtype=np.int64,
        )
    )

    benchmark_time = np.sort(
        np.asarray(
            adata.obs[
                "benchmark_time"
            ].unique(),
            dtype=np.float64,
        )
    )

    print(
        "  section_order:",
        section_order.tolist(),
    )

    print(
        "  benchmark_time:",
        np.round(
            benchmark_time,
            6,
        ).tolist(),
    )

    print(
        "  cell types:",
        int(
            adata.obs[
                "cell_type"
            ].nunique()
        ),
    )

    print(
        "  clusters:",
        int(
            adata.obs[
                "clusters"
            ].nunique()
        ),
    )

    if not np.array_equal(
        section_order,
        EXPECTED_SECTION_ORDER,
    ):
        raise ValueError(
            "Unexpected section ordering."
        )

    expected_time = (
        EXPECTED_SECTION_ORDER
        /
        EXPECTED_SECTION_ORDER.max()
    )

    if not np.allclose(
        benchmark_time,
        expected_time,
        atol=1e-6,
    ):
        raise ValueError(
            "benchmark_time is inconsistent "
            "with section_order."
        )

    print(
        "  ordering QC: PASS"
    )


def validate_metadata(
    adata,
) -> None:
    print()
    print("Benchmark metadata")

    if (
        "benchmark_info"
        not in adata.uns
    ):
        raise KeyError(
            "benchmark_info is missing."
        )

    info = adata.uns[
        "benchmark_info"
    ]

    for key in sorted(
        info.keys()
    ):
        print(
            f"  {key}: "
            f"{info[key]}"
        )

    if bool(
        info[
            "biological_time"
        ]
    ):
        raise ValueError(
            "GSE184510 section order "
            "must not be labelled "
            "as biological time."
        )

    if str(
        info[
            "ordering"
        ]
    ) != "serial_section_order":
        raise ValueError(
            "Unexpected ordering annotation."
        )

    print(
        "  semantic metadata QC: PASS"
    )


def validate_anndata(
    path: Path,
) -> None:
    print()
    print("AnnData backed-mode verification")

    adata = ad.read_h5ad(
        path,
        backed="r",
    )

    try:
        print(
            "  shape:",
            adata.shape,
        )

        print(
            "  X shape:",
            matrix_shape(
                adata.X
            ),
        )

        print(
            "  X dtype:",
            str(
                adata.X.dtype
            ),
        )

        print(
            "  X storage:",
            type(
                adata.X
            ).__name__,
        )

        if adata.shape != EXPECTED_SHAPE:
            raise ValueError(
                "Unexpected AnnData shape."
            )

        if matrix_shape(
            adata.X
        ) != EXPECTED_SHAPE:
            raise ValueError(
                "Unexpected X shape."
            )

        validate_layers(
            adata
        )

        counts = adata.layers[
            "counts"
        ]

        if matrix_shape(
            counts
        ) != EXPECTED_SHAPE:
            raise ValueError(
                "Unexpected counts shape."
            )

        validate_counts(
            counts
        )

        validate_obsm(
            adata
        )

        validate_obs(
            adata
        )

        validate_metadata(
            adata
        )

    finally:
        adata.file.close()


def main():
    if not BENCHMARK_FILE.exists():
        raise FileNotFoundError(
            BENCHMARK_FILE
        )

    print(
        "GSE184510 external benchmark verification"
    )

    print(
        "=" * 76
    )

    print(
        "File:",
        BENCHMARK_FILE
    )

    print(
        "File size:",
        f"{BENCHMARK_FILE.stat().st_size / 1024**2:.2f} MB"
    )

    print(
        "anndata version:",
        version(
            "anndata"
        ),
    )

    inspect_disk_layout(
        BENCHMARK_FILE
    )

    validate_anndata(
        BENCHMARK_FILE
    )

    print()
    print(
        "=" * 76
    )

    print(
        "BENCHMARK FILE: PASS"
    )

    print(
        "Disk structure, counts, PCA40, "
        "spatial coordinates and section "
        "metadata are ready for external benchmarking."
    )


if __name__ == "__main__":
    main()