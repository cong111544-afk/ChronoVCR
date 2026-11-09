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


OBS_COLUMNS = (
    "Batch",
    "inj_uninj",
    "D_V",
    "inj_M_L",
    "Annotation",
    "seurat_clusters",
    "spatial_leiden_e30_s8",
)


GAP_MULTIPLIER = 20.0
MAX_TAIL_FRACTION = 0.001
MAX_TAIL_N = 10


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Read-only audit of extreme spatial-tail points " "in ARTISTA sections."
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


def nearest_neighbor_statistics(coords):
    tree = cKDTree(coords)

    distances, _ = tree.query(
        coords,
        k=2,
        workers=1,
    )

    nn = distances[:, 1]

    median = float(np.median(nn[np.isfinite(nn)]))

    return tree, median


def largest_axis_gap(values):
    order = np.argsort(values)

    ordered = values[order]

    gaps = np.diff(ordered)

    index = int(np.argmax(gaps))

    left_n = index + 1
    right_n = len(values) - left_n

    left_indices = order[:left_n]

    right_indices = order[left_n:]

    if left_n <= right_n:
        tail_side = "low"
        tail_indices = left_indices
        core_indices = right_indices
    else:
        tail_side = "high"
        tail_indices = right_indices
        core_indices = left_indices

    return {
        "gap": float(gaps[index]),
        "tail_side": tail_side,
        "tail_indices": np.asarray(
            tail_indices,
            dtype=np.int64,
        ),
        "core_indices": np.asarray(
            core_indices,
            dtype=np.int64,
        ),
        "tail_n": int(len(tail_indices)),
    }


def row_count_qc(
    counts,
    index,
):
    row = counts[index, :]

    if hasattr(
        row,
        "toarray",
    ):
        values = np.asarray(row.toarray()).reshape(-1)

    else:
        values = np.asarray(row).reshape(-1)

    return {
        "total_counts": float(values.sum()),
        "detected_genes": int(np.sum(values > 0)),
    }


def safe_obs_value(
    adata,
    row_index,
    column,
):
    if column not in adata.obs.columns:
        return None

    value = adata.obs.iloc[row_index][column]

    if pd.isna(value):
        return None

    return str(value)


def main():
    args = parse_args()

    input_dir = args.input_dir.resolve()

    output_dir = args.output_dir.resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    section_rows = []
    point_rows = []

    print("=" * 110)
    print("ARTISTA EXTREME SPATIAL POINT AUDIT")
    print("=" * 110)

    print(f"GAP_MULTIPLIER={GAP_MULTIPLIER}")

    print(f"MAX_TAIL_FRACTION={MAX_TAIL_FRACTION}")

    print(f"MAX_TAIL_N={MAX_TAIL_N}")

    print()

    for stage, filename in FILES:

        path = input_dir / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        adata = ad.read_h5ad(path)

        coords = np.asarray(
            adata.obsm["spatial"],
            dtype=np.float64,
        )[:, :2]

        if not np.isfinite(coords).all():
            raise RuntimeError(f"{filename}: non-finite coordinates.")

        tree, nn_median = nearest_neighbor_statistics(coords)

        axis_results = {
            "x": largest_axis_gap(coords[:, 0]),
            "y": largest_axis_gap(coords[:, 1]),
        }

        print("-" * 110)
        print(f"FILE={filename}")
        print(f"STAGE={stage}")
        print(f"N_OBS={adata.n_obs}")
        print(f"NN_MEDIAN={nn_median:.6f}")

        for axis, result in axis_results.items():

            gap_ratio = result["gap"] / nn_median if nn_median > 0 else np.inf

            tail_fraction = result["tail_n"] / adata.n_obs

            candidate = bool(
                gap_ratio >= GAP_MULTIPLIER
                and result["tail_n"] <= MAX_TAIL_N
                and tail_fraction <= MAX_TAIL_FRACTION
            )

            print(f"{axis.upper()}_LARGEST_GAP=" f"{result['gap']:.6f}")

            print(f"{axis.upper()}_GAP_OVER_NN=" f"{gap_ratio:.6f}")

            print(f"{axis.upper()}_TAIL_N=" f"{result['tail_n']}")

            print(f"{axis.upper()}_TAIL_FRACTION=" f"{tail_fraction:.8f}")

            print(f"{axis.upper()}_EXTREME_CANDIDATE=" f"{candidate}")

            section_rows.append(
                {
                    "file": filename,
                    "stage": stage,
                    "axis": axis,
                    "n_obs": int(adata.n_obs),
                    "nn_median": nn_median,
                    "largest_gap": result["gap"],
                    "gap_over_nn": float(gap_ratio),
                    "tail_side": result["tail_side"],
                    "tail_n": result["tail_n"],
                    "tail_fraction": float(tail_fraction),
                    "extreme_candidate": candidate,
                }
            )

            if not candidate:
                continue

            core_indices = result["core_indices"]

            core_tree = cKDTree(coords[core_indices])

            tail_indices = result["tail_indices"]

            for row_index in tail_indices:

                point = coords[row_index]

                core_distance, core_local = core_tree.query(
                    point,
                    k=1,
                    workers=1,
                )

                core_row_index = int(core_indices[int(core_local)])

                all_distances, all_neighbors = tree.query(
                    point,
                    k=min(
                        6,
                        adata.n_obs,
                    ),
                    workers=1,
                )

                all_distances = np.atleast_1d(all_distances)

                all_neighbors = np.atleast_1d(all_neighbors)

                nonself = [
                    (
                        float(distance),
                        int(neighbor),
                    )
                    for distance, neighbor in zip(
                        all_distances,
                        all_neighbors,
                    )
                    if int(neighbor) != row_index
                ]

                nearest_distance = nonself[0][0] if nonself else np.nan

                fifth_distance = (
                    nonself[4][0]
                    if len(nonself) >= 5
                    else (nonself[-1][0] if nonself else np.nan)
                )

                count_qc = row_count_qc(
                    adata.layers["counts"],
                    row_index,
                )

                record = {
                    "file": filename,
                    "stage": stage,
                    "axis": axis,
                    "tail_side": result["tail_side"],
                    "obs_index": int(row_index),
                    "obs_name": str(adata.obs_names[row_index]),
                    "x": float(point[0]),
                    "y": float(point[1]),
                    "distance_to_nearest_point": float(nearest_distance),
                    "distance_to_fifth_neighbor": float(fifth_distance),
                    "distance_to_nearest_core": float(core_distance),
                    "nearest_core_obs_name": str(adata.obs_names[core_row_index]),
                    **count_qc,
                }

                for column in OBS_COLUMNS:
                    record[column] = safe_obs_value(
                        adata,
                        row_index,
                        column,
                    )

                point_rows.append(record)

                print()
                print("EXTREME_POINT")

                print(f"  obs_name=" f"{record['obs_name']}")

                print(f"  xy=" f"{record['x']:.6f}," f"{record['y']:.6f}")

                print(
                    "  nearest_point_distance="
                    f"{record['distance_to_nearest_point']:.6f}"
                )

                print(
                    "  fifth_neighbor_distance="
                    f"{record['distance_to_fifth_neighbor']:.6f}"
                )

                print(
                    "  nearest_core_distance="
                    f"{record['distance_to_nearest_core']:.6f}"
                )

                print("  total_counts=" f"{record['total_counts']:.3f}")

                print("  detected_genes=" f"{record['detected_genes']}")

                for column in OBS_COLUMNS:
                    print(f"  {column}=" f"{record[column]}")

        print()

        del tree
        del coords
        del adata

        gc.collect()

    sections = pd.DataFrame(section_rows)

    points = pd.DataFrame(point_rows)

    section_path = output_dir / "artista_extreme_gap_audit.tsv"

    point_path = output_dir / "artista_extreme_point_details.tsv"

    sections.to_csv(
        section_path,
        sep="\t",
        index=False,
    )

    points.to_csv(
        point_path,
        sep="\t",
        index=False,
    )

    candidates = sections.loc[sections["extreme_candidate"]]

    print("=" * 110)
    print("EXTREME GAP SUMMARY")
    print("=" * 110)

    if len(candidates) == 0:

        print("No section met the frozen extreme-tail criterion.")

    else:

        print(candidates.to_string(index=False))

    print()
    print(f"N_EXTREME_GAPS={len(candidates)}")

    print(f"N_EXTREME_POINTS={len(points)}")

    print()
    print("=" * 110)
    print("AUDIT CONTRACT")
    print("=" * 110)

    print("No point was removed.")

    print("No source H5AD was modified.")

    print(
        "Extreme candidate rule was fixed before "
        "any Original-vs-TC ARTISTA result was observed."
    )

    print(
        "Candidate rule: axis gap >= 20 x median nearest-neighbor "
        "distance, tail <= 10 observations, and tail <= 0.1% "
        "of the section."
    )

    print()
    print(f"GAP_TABLE={section_path}")

    print(f"POINT_TABLE={point_path}")

    print("ARTISTA_EXTREME_POINT_AUDIT_STATUS=PASS")


if __name__ == "__main__":
    main()
