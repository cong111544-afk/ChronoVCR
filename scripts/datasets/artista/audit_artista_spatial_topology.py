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


def parse_args():
    parser = argparse.ArgumentParser(
        description=("Read-only topology audit of ARTISTA spatial coordinates.")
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


class UnionFind:
    def __init__(self, n):
        self.parent = np.arange(
            n,
            dtype=np.int64,
        )

        self.size = np.ones(
            n,
            dtype=np.int64,
        )

    def find(self, x):
        parent = self.parent

        while parent[x] != x:
            parent[x] = parent[parent[x]]

            x = parent[x]

        return x

    def union(self, a, b):
        ra = self.find(int(a))

        rb = self.find(int(b))

        if ra == rb:
            return

        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra

        self.parent[rb] = ra

        self.size[ra] += self.size[rb]


def nearest_neighbor_scale(coords):
    tree = cKDTree(coords)

    distances, _ = tree.query(
        coords,
        k=2,
        workers=1,
    )

    nn = distances[:, 1]

    nn = nn[np.isfinite(nn)]

    return (
        tree,
        float(np.median(nn)),
        nn,
    )


def connected_components(
    tree,
    coords,
    radius,
):
    pairs = tree.query_pairs(
        radius,
        output_type="ndarray",
    )

    uf = UnionFind(len(coords))

    for a, b in pairs:
        uf.union(
            a,
            b,
        )

    roots = np.fromiter(
        (uf.find(i) for i in range(len(coords))),
        dtype=np.int64,
        count=len(coords),
    )

    _, counts = np.unique(
        roots,
        return_counts=True,
    )

    counts = np.sort(counts)[::-1]

    return counts


def axis_gap(values):
    ordered = np.sort(np.unique(values.astype(np.float64)))

    if len(ordered) < 2:
        return {
            "largest_gap": 0.0,
            "gap_left_n": len(values),
            "gap_right_n": 0,
            "gap_location": np.nan,
        }

    gaps = np.diff(ordered)

    index = int(np.argmax(gaps))

    left_value = ordered[index]

    right_value = ordered[index + 1]

    threshold = (left_value + right_value) / 2.0

    left_n = int(np.sum(values <= threshold))

    right_n = int(np.sum(values > threshold))

    return {
        "largest_gap": float(gaps[index]),
        "gap_left_n": left_n,
        "gap_right_n": right_n,
        "gap_location": float(threshold),
    }


def robust_span(coords):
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

    return (
        q01,
        q99,
        q99 - q01,
    )


def label_geometry(
    coords,
    labels,
):
    rows = []

    for label in sorted(np.unique(labels)):
        mask = labels == label

        points = coords[mask]

        center = points.mean(axis=0)

        q01, q99, span = robust_span(points)

        rows.append(
            {
                "label": str(label),
                "n": int(mask.sum()),
                "fraction": float(mask.mean()),
                "center_x": float(center[0]),
                "center_y": float(center[1]),
                "robust_x_span": float(span[0]),
                "robust_y_span": float(span[1]),
            }
        )

    return rows


def nearest_label_agreement(
    tree,
    labels,
):
    distances, indices = tree.query(
        tree.data,
        k=2,
        workers=1,
    )

    nearest = indices[:, 1]

    agreement = labels == labels[nearest]

    return float(agreement.mean())


def main():
    args = parse_args()

    input_dir = args.input_dir.resolve()

    output_dir = args.output_dir.resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    topology_rows = []
    label_rows = []

    print("=" * 110)
    print("ARTISTA SPATIAL TOPOLOGY AUDIT")
    print("=" * 110)

    for stage, filename in FILES:
        path = input_dir / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        adata = ad.read_h5ad(
            path,
            backed="r",
        )

        coords = np.asarray(
            adata.obsm["spatial"],
            dtype=np.float64,
        )[:, :2]

        if not np.isfinite(coords).all():
            raise RuntimeError(f"{filename}: non-finite spatial coordinates.")

        tree, nn_median, nn = nearest_neighbor_scale(coords)

        radius = 2.5 * nn_median

        components = connected_components(
            tree,
            coords,
            radius,
        )

        largest_component = int(components[0])

        second_component = int(components[1]) if len(components) > 1 else 0

        q01, q99, robust = robust_span(coords)

        raw_x_span = float(np.ptp(coords[:, 0]))

        raw_y_span = float(np.ptp(coords[:, 1]))

        x_ratio = raw_x_span / robust[0] if robust[0] > 0 else np.inf

        y_ratio = raw_y_span / robust[1] if robust[1] > 0 else np.inf

        x_gap = axis_gap(coords[:, 0])

        y_gap = axis_gap(coords[:, 1])

        injury_agreement = np.nan
        injury_centroid_distance = np.nan

        if "inj_uninj" in adata.obs.columns:
            labels = (
                adata.obs["inj_uninj"]
                .astype("string")
                .fillna("<NA>")
                .to_numpy(dtype=str)
            )

            injury_agreement = nearest_label_agreement(
                tree,
                labels,
            )

            injury_groups = label_geometry(
                coords,
                labels,
            )

            centers = {}

            for row in injury_groups:
                row["file"] = filename

                row["stage"] = stage

                row["metadata"] = "inj_uninj"

                label_rows.append(row)

                centers[row["label"]] = np.asarray(
                    [
                        row["center_x"],
                        row["center_y"],
                    ],
                    dtype=np.float64,
                )

            if "inj" in centers and "uninj" in centers:
                injury_centroid_distance = float(
                    np.linalg.norm(centers["inj"] - centers["uninj"])
                )

        if "D_V" in adata.obs.columns:
            labels = (
                adata.obs["D_V"].astype("string").fillna("<NA>").to_numpy(dtype=str)
            )

            for row in label_geometry(
                coords,
                labels,
            ):
                row["file"] = filename

                row["stage"] = stage

                row["metadata"] = "D_V"

                label_rows.append(row)

        flag_raw_span = bool(x_ratio > 1.5 or y_ratio > 1.5)

        flag_component = bool(largest_component / len(coords) < 0.98)

        topology_rows.append(
            {
                "file": filename,
                "stage": stage,
                "n_obs": int(len(coords)),
                "nn_median": nn_median,
                "graph_radius": radius,
                "n_components": int(len(components)),
                "largest_component_n": largest_component,
                "largest_component_fraction": float(largest_component / len(coords)),
                "second_component_n": second_component,
                "raw_x_span": raw_x_span,
                "robust_x_span": float(robust[0]),
                "raw_to_robust_x_ratio": float(x_ratio),
                "raw_y_span": raw_y_span,
                "robust_y_span": float(robust[1]),
                "raw_to_robust_y_ratio": float(y_ratio),
                "largest_x_gap": x_gap["largest_gap"],
                "x_gap_left_n": x_gap["gap_left_n"],
                "x_gap_right_n": x_gap["gap_right_n"],
                "largest_y_gap": y_gap["largest_gap"],
                "y_gap_lower_n": y_gap["gap_left_n"],
                "y_gap_upper_n": y_gap["gap_right_n"],
                "injury_nearest_neighbor_agreement": injury_agreement,
                "injury_centroid_distance": injury_centroid_distance,
                "raw_span_flag": flag_raw_span,
                "component_flag": flag_component,
            }
        )

        print()
        print("-" * 110)
        print(f"FILE={filename}")
        print(f"STAGE={stage}")
        print(f"N_OBS={len(coords)}")
        print(f"NN_MEDIAN={nn_median:.6f}")
        print(f"GRAPH_RADIUS={radius:.6f}")
        print("N_COMPONENTS=" f"{len(components)}")
        print(
            "LARGEST_COMPONENT="
            f"{largest_component}/{len(coords)} "
            f"({largest_component / len(coords):.6f})"
        )
        print(f"SECOND_COMPONENT_N={second_component}")
        print("RAW_TO_ROBUST_X_RATIO=" f"{x_ratio:.6f}")
        print("RAW_TO_ROBUST_Y_RATIO=" f"{y_ratio:.6f}")
        print("LARGEST_X_GAP=" f"{x_gap['largest_gap']:.6f}")
        print("X_GAP_PARTITION=" f"{x_gap['gap_left_n']}|" f"{x_gap['gap_right_n']}")
        print("INJURY_NN_AGREEMENT=" f"{injury_agreement:.6f}")
        print("INJURY_CENTROID_DISTANCE=" f"{injury_centroid_distance:.6f}")
        print(f"RAW_SPAN_FLAG={flag_raw_span}")
        print(f"COMPONENT_FLAG={flag_component}")

        try:
            adata.file.close()
        except Exception:
            pass

        del adata
        del coords
        del tree

        gc.collect()

    topology = pd.DataFrame(topology_rows)

    labels = pd.DataFrame(label_rows)

    topology_path = output_dir / "artista_spatial_topology_qc.tsv"

    labels_path = output_dir / "artista_spatial_label_geometry.tsv"

    topology.to_csv(
        topology_path,
        sep="\t",
        index=False,
    )

    labels.to_csv(
        labels_path,
        sep="\t",
        index=False,
    )

    print()
    print("=" * 110)
    print("TOPOLOGY SUMMARY")
    print("=" * 110)

    display = [
        "file",
        "stage",
        "nn_median",
        "n_components",
        "largest_component_fraction",
        "second_component_n",
        "raw_to_robust_x_ratio",
        "largest_x_gap",
        "x_gap_left_n",
        "x_gap_right_n",
        "injury_nearest_neighbor_agreement",
        "injury_centroid_distance",
        "raw_span_flag",
        "component_flag",
    ]

    print(topology[display].to_string(index=False))

    print()
    print("=" * 110)
    print("AUDIT CONTRACT")
    print("=" * 110)

    print("No spatial points were removed.")

    print("No H5AD file was modified.")

    print(
        "No normalization, PCA, scaling, "
        "LOTO construction, or model fitting was performed."
    )

    print()
    print(f"TOPOLOGY_TABLE={topology_path}")
    print(f"LABEL_TABLE={labels_path}")

    print("ARTISTA_SPATIAL_TOPOLOGY_AUDIT_STATUS=PASS")


if __name__ == "__main__":
    main()
