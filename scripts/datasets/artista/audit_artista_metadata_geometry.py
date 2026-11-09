#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

FILES = (
    ("2DPI", "2DPI_1.h5ad"),
    ("2DPI", "2DPI_2.h5ad"),
    ("2DPI", "2DPI_3.h5ad"),
    ("5DPI", "5DPI_1.h5ad"),
    ("5DPI", "5DPI_2.h5ad"),
    ("5DPI", "5DPI_3.h5ad"),
    ("10DPI", "10DPI_1.h5ad"),
    ("10DPI", "10DPI_2.h5ad"),
    ("10DPI", "10DPI_3.h5ad"),
    ("15DPI", "15DPI_1.h5ad"),
    ("15DPI", "15DPI_2.h5ad"),
    ("15DPI", "15DPI_3.h5ad"),
    ("15DPI", "15DPI_4.h5ad"),
    ("20DPI", "20DPI_1.h5ad"),
    ("20DPI", "20DPI_2.h5ad"),
    ("20DPI", "20DPI_3.h5ad"),
)


METADATA_COLUMNS = (
    "Batch",
    "inj_uninj",
    "D_V",
    "inj_M_L",
    "Annotation",
    "seurat_clusters",
    "spatial_leiden_e30_s8",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Read-only ARTISTA section metadata and " "spatial-geometry audit."
        )
    )

    parser.add_argument(
        "--input-dir",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
    )

    return parser.parse_args()


def categorical_summary(series):
    values = series.astype("string").fillna("<NA>")

    counts = values.value_counts(dropna=False)

    return [
        (
            str(label),
            int(count),
            float(count / len(values)),
        )
        for label, count in counts.items()
    ]


def pca_geometry(coords):
    center = coords.mean(axis=0)

    centered = coords - center

    covariance = (
        centered.T
        @ centered
        / max(
            len(centered) - 1,
            1,
        )
    )

    eigvals, eigvecs = np.linalg.eigh(covariance)

    order = np.argsort(eigvals)[::-1]

    eigvals = eigvals[order]

    eigvecs = eigvecs[
        :,
        order,
    ]

    major = eigvecs[
        :,
        0,
    ]

    angle = float(
        np.degrees(
            np.arctan2(
                major[1],
                major[0],
            )
        )
    )

    if angle > 90.0:
        angle -= 180.0

    if angle <= -90.0:
        angle += 180.0

    major_sd = float(
        np.sqrt(
            max(
                eigvals[0],
                0.0,
            )
        )
    )

    minor_sd = float(
        np.sqrt(
            max(
                eigvals[1],
                0.0,
            )
        )
    )

    aspect = major_sd / minor_sd if minor_sd > 0 else np.inf

    return {
        "center_x": float(center[0]),
        "center_y": float(center[1]),
        "major_sd": major_sd,
        "minor_sd": minor_sd,
        "pca_aspect_ratio": float(aspect),
        "major_axis_angle_deg": angle,
    }


def nearest_neighbor_geometry(coords):
    tree = cKDTree(coords)

    distances, _ = tree.query(
        coords,
        k=2,
        workers=1,
    )

    nn = distances[:, 1]

    finite = nn[np.isfinite(nn)]

    return {
        "nn_min": float(np.min(finite)),
        "nn_p10": float(
            np.quantile(
                finite,
                0.10,
            )
        ),
        "nn_median": float(np.median(finite)),
        "nn_p90": float(
            np.quantile(
                finite,
                0.90,
            )
        ),
        "nn_max": float(np.max(finite)),
    }


def robust_extent(coords):
    q01 = np.quantile(
        coords,
        0.01,
        axis=0,
    )

    q99 = np.quantile(
        coords,
        0.99,
        axis=0,
    )

    extent = q99 - q01

    return {
        "x_q01": float(q01[0]),
        "x_q99": float(q99[0]),
        "y_q01": float(q01[1]),
        "y_q99": float(q99[1]),
        "robust_x_span": float(extent[0]),
        "robust_y_span": float(extent[1]),
    }


def count_sample_qc(adata):
    layer = adata.layers["counts"]

    n = adata.n_obs

    sample_n = min(
        n,
        1024,
    )

    indices = np.unique(
        np.linspace(
            0,
            n - 1,
            num=sample_n,
            dtype=np.int64,
        )
    )

    matrix = layer[indices, :]

    if hasattr(
        matrix,
        "toarray",
    ):
        totals = np.asarray(matrix.sum(axis=1)).reshape(-1)

        detected = np.asarray((matrix > 0).sum(axis=1)).reshape(-1)

    else:
        dense = np.asarray(matrix)

        totals = dense.sum(axis=1)

        detected = (dense > 0).sum(axis=1)

    return {
        "count_sample_n": int(len(indices)),
        "counts_per_obs_median": float(np.median(totals)),
        "counts_per_obs_p10": float(
            np.quantile(
                totals,
                0.10,
            )
        ),
        "counts_per_obs_p90": float(
            np.quantile(
                totals,
                0.90,
            )
        ),
        "genes_per_obs_median": float(np.median(detected)),
        "genes_per_obs_p10": float(
            np.quantile(
                detected,
                0.10,
            )
        ),
        "genes_per_obs_p90": float(
            np.quantile(
                detected,
                0.90,
            )
        ),
    }


def main():
    args = parse_args()

    input_dir = args.input_dir.resolve()

    output_dir = args.output_dir.resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    section_rows = []
    metadata_rows = []

    print("=" * 110)
    print("ARTISTA METADATA AND SPATIAL GEOMETRY AUDIT")
    print("=" * 110)
    print(f"INPUT_DIR={input_dir}")
    print(f"N_EXPECTED_FILES={len(FILES)}")

    for stage, filename in FILES:
        path = input_dir / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        print()
        print("-" * 110)
        print(f"FILE={filename}")
        print(f"STAGE={stage}")

        adata = ad.read_h5ad(
            path,
            backed="r",
        )

        coords = np.asarray(
            adata.obsm["spatial"],
            dtype=np.float64,
        )

        if coords.ndim != 2 or coords.shape[1] < 2:
            raise RuntimeError(f"{filename}: invalid spatial matrix.")

        coords = coords[
            :,
            :2,
        ]

        if not np.isfinite(coords).all():
            raise RuntimeError(f"{filename}: non-finite coordinates.")

        x_span = float(np.ptp(coords[:, 0]))

        y_span = float(np.ptp(coords[:, 1]))

        geometry = {
            **pca_geometry(coords),
            **nearest_neighbor_geometry(coords),
            **robust_extent(coords),
        }

        count_qc = count_sample_qc(adata)

        present_metadata = []

        for column in METADATA_COLUMNS:
            if column not in adata.obs.columns:
                continue

            present_metadata.append(column)

            summary = categorical_summary(adata.obs[column])

            print()
            print(f"METADATA={column}")

            for (
                value,
                count,
                fraction,
            ) in summary:
                print(f"  {value}: " f"n={count}, " f"fraction={fraction:.6f}")

                metadata_rows.append(
                    {
                        "file": filename,
                        "stage": stage,
                        "column": column,
                        "value": value,
                        "n": count,
                        "fraction": fraction,
                    }
                )

        batch_unique = (
            adata.obs["Batch"].astype("string").dropna().unique().tolist()
            if "Batch" in adata.obs.columns
            else []
        )

        inj_unique = (
            adata.obs["inj_uninj"].astype("string").dropna().unique().tolist()
            if "inj_uninj" in adata.obs.columns
            else []
        )

        print()
        print(f"N_OBS={adata.n_obs}")
        print(f"N_VARS={adata.n_vars}")
        print(f"X_SPAN={x_span:.6f}")
        print(f"Y_SPAN={y_span:.6f}")
        print("ROBUST_X_SPAN=" f"{geometry['robust_x_span']:.6f}")
        print("ROBUST_Y_SPAN=" f"{geometry['robust_y_span']:.6f}")
        print("PCA_ASPECT_RATIO=" f"{geometry['pca_aspect_ratio']:.6f}")
        print("MAJOR_AXIS_ANGLE_DEG=" f"{geometry['major_axis_angle_deg']:.6f}")
        print("NN_MEDIAN=" f"{geometry['nn_median']:.6f}")
        print("COUNTS_PER_OBS_MEDIAN=" f"{count_qc['counts_per_obs_median']:.3f}")
        print("GENES_PER_OBS_MEDIAN=" f"{count_qc['genes_per_obs_median']:.3f}")
        print("BATCH_VALUES=" + "|".join(str(x) for x in batch_unique))
        print("INJ_UNINJ_VALUES=" + "|".join(str(x) for x in inj_unique))

        section_rows.append(
            {
                "file": filename,
                "stage": stage,
                "n_obs": int(adata.n_obs),
                "n_vars": int(adata.n_vars),
                "x_span": x_span,
                "y_span": y_span,
                "metadata_columns": ";".join(present_metadata),
                "batch_n_unique": len(batch_unique),
                "batch_values": "|".join(str(x) for x in batch_unique),
                "inj_uninj_n_unique": len(inj_unique),
                "inj_uninj_values": "|".join(str(x) for x in inj_unique),
                **geometry,
                **count_qc,
            }
        )

        try:
            adata.file.close()
        except Exception:
            pass

        del adata
        del coords

        gc.collect()

    sections = pd.DataFrame(section_rows)

    metadata = pd.DataFrame(metadata_rows)

    stage_geometry = (
        sections.groupby(
            "stage",
            sort=False,
        )
        .agg(
            n_sections=(
                "file",
                "size",
            ),
            total_obs=(
                "n_obs",
                "sum",
            ),
            median_x_span=(
                "x_span",
                "median",
            ),
            median_y_span=(
                "y_span",
                "median",
            ),
            median_nn=(
                "nn_median",
                "median",
            ),
            median_aspect=(
                "pca_aspect_ratio",
                "median",
            ),
            median_counts_per_obs=(
                "counts_per_obs_median",
                "median",
            ),
            median_genes_per_obs=(
                "genes_per_obs_median",
                "median",
            ),
        )
        .reset_index()
    )

    sections_path = output_dir / "artista_section_geometry_qc.tsv"

    metadata_path = output_dir / "artista_metadata_values.tsv"

    stage_path = output_dir / "artista_stage_geometry_qc.tsv"

    sections.to_csv(
        sections_path,
        sep="\t",
        index=False,
    )

    metadata.to_csv(
        metadata_path,
        sep="\t",
        index=False,
    )

    stage_geometry.to_csv(
        stage_path,
        sep="\t",
        index=False,
    )

    print()
    print("=" * 110)
    print("SECTION GEOMETRY SUMMARY")
    print("=" * 110)

    display_columns = [
        "file",
        "stage",
        "n_obs",
        "x_span",
        "y_span",
        "robust_x_span",
        "robust_y_span",
        "pca_aspect_ratio",
        "major_axis_angle_deg",
        "nn_median",
        "counts_per_obs_median",
        "genes_per_obs_median",
        "batch_values",
        "inj_uninj_values",
    ]

    print(sections[display_columns].to_string(index=False))

    print()
    print("=" * 110)
    print("STAGE GEOMETRY SUMMARY")
    print("=" * 110)

    print(stage_geometry.to_string(index=False))

    print()
    print("=" * 110)
    print("AUDIT CONTRACT")
    print("=" * 110)
    print("No source H5AD was modified.")
    print(
        "No normalization, HVG selection, PCA, "
        "spatial scaling, or model fitting was performed."
    )
    print(
        "This audit only characterizes section identity, "
        "metadata, count depth, and spatial geometry."
    )

    print()
    print(f"SECTION_TABLE={sections_path}")
    print(f"METADATA_TABLE={metadata_path}")
    print(f"STAGE_TABLE={stage_path}")
    print("ARTISTA_METADATA_GEOMETRY_AUDIT_STATUS=PASS")


if __name__ == "__main__":
    main()
