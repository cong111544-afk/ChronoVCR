#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd

EXPECTED_FILES = {
    "2DPI": [
        "2DPI_1.h5ad",
        "2DPI_2.h5ad",
        "2DPI_3.h5ad",
    ],
    "5DPI": [
        "5DPI_1.h5ad",
        "5DPI_2.h5ad",
        "5DPI_3.h5ad",
    ],
    "10DPI": [
        "10DPI_1.h5ad",
        "10DPI_2.h5ad",
        "10DPI_3.h5ad",
    ],
    "15DPI": [
        "15DPI_1.h5ad",
        "15DPI_2.h5ad",
        "15DPI_3.h5ad",
        "15DPI_4.h5ad",
    ],
    "20DPI": [
        "20DPI_1.h5ad",
        "20DPI_2.h5ad",
        "20DPI_3.h5ad",
    ],
}


COUNT_LAYER_PRIORITY = (
    "raw_count",
    "raw_counts",
    "counts",
    "count",
)


SPATIAL_KEY_PRIORITY = (
    "spatial",
    "X_spatial",
    "spatial_coord",
    "spatial_coords",
    "coordinates",
    "coords",
)


OBS_COORDINATE_PAIRS = (
    ("x", "y"),
    ("x_coord", "y_coord"),
    ("xcoord", "ycoord"),
    ("spatial_x", "spatial_y"),
    ("array_col", "array_row"),
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Read-only structural and numerical audit of " "ARTISTA source H5AD files."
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


def decode_attr(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")

    return str(value)


def evenly_spaced_indices(size, limit):
    if size <= 0:
        return np.asarray([], dtype=np.int64)

    n = min(size, limit)

    return np.unique(
        np.linspace(
            0,
            size - 1,
            num=n,
            dtype=np.int64,
        )
    )


def sample_1d_dataset(dataset, limit=50000):
    n = int(dataset.shape[0])

    if n == 0:
        return np.asarray([], dtype=np.float64)

    idx = evenly_spaced_indices(
        n,
        limit,
    )

    return np.asarray(
        dataset[idx],
        dtype=np.float64,
    ).reshape(-1)


def sample_dense_matrix(dataset):
    if len(dataset.shape) != 2:
        return np.asarray([], dtype=np.float64)

    nr = min(
        int(dataset.shape[0]),
        128,
    )

    nc = min(
        int(dataset.shape[1]),
        1024,
    )

    if nr == 0 or nc == 0:
        return np.asarray([], dtype=np.float64)

    block = np.asarray(
        dataset[:nr, :nc],
        dtype=np.float64,
    )

    return block.reshape(-1)


def numeric_profile(values):
    values = np.asarray(
        values,
        dtype=np.float64,
    ).reshape(-1)

    if values.size == 0:
        return {
            "sample_n": 0,
            "finite_fraction": np.nan,
            "negative_fraction": np.nan,
            "integer_like_fraction": np.nan,
            "min": np.nan,
            "max": np.nan,
            "mean": np.nan,
            "count_like": False,
        }

    finite_mask = np.isfinite(values)

    finite_fraction = float(finite_mask.mean())

    finite_values = values[finite_mask]

    if finite_values.size == 0:
        return {
            "sample_n": int(values.size),
            "finite_fraction": finite_fraction,
            "negative_fraction": np.nan,
            "integer_like_fraction": np.nan,
            "min": np.nan,
            "max": np.nan,
            "mean": np.nan,
            "count_like": False,
        }

    nonzero = finite_values[finite_values != 0]

    values_for_shape = nonzero if nonzero.size > 0 else finite_values

    negative_fraction = float(np.mean(values_for_shape < 0))

    integer_distance = np.abs(values_for_shape - np.rint(values_for_shape))

    integer_like_fraction = float(np.mean(integer_distance <= 1e-6))

    count_like = bool(
        finite_fraction == 1.0
        and negative_fraction == 0.0
        and integer_like_fraction >= 0.995
    )

    return {
        "sample_n": int(values_for_shape.size),
        "finite_fraction": finite_fraction,
        "negative_fraction": negative_fraction,
        "integer_like_fraction": integer_like_fraction,
        "min": float(np.min(values_for_shape)),
        "max": float(np.max(values_for_shape)),
        "mean": float(np.mean(values_for_shape)),
        "count_like": count_like,
    }


def inspect_matrix_node(
    handle,
    path,
):
    if path not in handle:
        return None

    node = handle[path]

    result = {
        "path": path,
        "encoding": None,
        "shape": None,
    }

    values = np.asarray(
        [],
        dtype=np.float64,
    )

    if isinstance(
        node,
        h5py.Dataset,
    ):
        result["encoding"] = "dense"
        result["shape"] = tuple(int(x) for x in node.shape)

        values = sample_dense_matrix(node)

    elif isinstance(
        node,
        h5py.Group,
    ):
        encoding = decode_attr(
            node.attrs.get(
                "encoding-type",
                "group",
            )
        )

        result["encoding"] = encoding

        shape_attr = node.attrs.get(
            "shape",
            None,
        )

        if shape_attr is not None:
            result["shape"] = tuple(int(x) for x in shape_attr)

        if "data" in node:
            values = sample_1d_dataset(node["data"])

    profile = numeric_profile(values)

    result.update(profile)

    return result


def matrix_candidates(
    handle,
):
    candidates = []

    if "layers" in handle:
        layer_names = list(handle["layers"].keys())

        lower_to_name = {str(name).lower(): str(name) for name in layer_names}

        used = set()

        for preferred in COUNT_LAYER_PRIORITY:
            if preferred in lower_to_name:
                name = lower_to_name[preferred]

                path = f"layers/{name}"

                info = inspect_matrix_node(
                    handle,
                    path,
                )

                if info is not None:
                    info["priority"] = 0
                    candidates.append(info)
                    used.add(name)

        for name in layer_names:
            name = str(name)

            if name in used:
                continue

            info = inspect_matrix_node(
                handle,
                f"layers/{name}",
            )

            if info is not None:
                info["priority"] = 3
                candidates.append(info)

    raw_info = inspect_matrix_node(
        handle,
        "raw/X",
    )

    if raw_info is not None:
        raw_info["priority"] = 1
        candidates.append(raw_info)

    x_info = inspect_matrix_node(
        handle,
        "X",
    )

    if x_info is not None:
        x_info["priority"] = 2
        candidates.append(x_info)

    return candidates


def choose_expression_source(
    candidates,
):
    if not candidates:
        return None

    count_like = [item for item in candidates if item["count_like"]]

    if count_like:
        return sorted(
            count_like,
            key=lambda item: (
                item["priority"],
                item["path"],
            ),
        )[0]

    return sorted(
        candidates,
        key=lambda item: (
            item["priority"],
            item["path"],
        ),
    )[0]


def select_spatial_coordinates(
    adata,
):
    keys = [str(key) for key in adata.obsm.keys()]

    lower_map = {key.lower(): key for key in keys}

    ordered = []

    for candidate in SPATIAL_KEY_PRIORITY:
        match = lower_map.get(candidate.lower())

        if match is not None:
            ordered.append(match)

    for key in keys:
        low = key.lower()

        if "spatial" in low or "coord" in low or "position" in low:
            if key not in ordered:
                ordered.append(key)

    for key in ordered:
        try:
            matrix = np.asarray(adata.obsm[key])

            if (
                matrix.ndim == 2
                and matrix.shape[1] >= 2
                and matrix.shape[0] == adata.n_obs
            ):
                return (
                    f"obsm:{key}",
                    np.asarray(
                        matrix[:, :2],
                        dtype=np.float64,
                    ),
                )

        except Exception:
            continue

    obs_lower = {str(column).lower(): str(column) for column in adata.obs.columns}

    for x_name, y_name in OBS_COORDINATE_PAIRS:
        x_col = obs_lower.get(x_name.lower())

        y_col = obs_lower.get(y_name.lower())

        if x_col is None or y_col is None:
            continue

        try:
            coords = np.column_stack(
                [
                    pd.to_numeric(
                        adata.obs[x_col],
                        errors="coerce",
                    ),
                    pd.to_numeric(
                        adata.obs[y_col],
                        errors="coerce",
                    ),
                ]
            ).astype(np.float64)

            return (
                f"obs:{x_col},{y_col}",
                coords,
            )

        except Exception:
            continue

    return (
        None,
        None,
    )


def coordinate_profile(
    coords,
):
    if coords is None:
        return {
            "spatial_finite": False,
            "spatial_unique_n": 0,
            "spatial_unique_fraction": np.nan,
            "spatial_x_min": np.nan,
            "spatial_x_max": np.nan,
            "spatial_y_min": np.nan,
            "spatial_y_max": np.nan,
            "spatial_x_span": np.nan,
            "spatial_y_span": np.nan,
        }

    finite = np.isfinite(coords).all(axis=1)

    finite_all = bool(finite.all())

    finite_coords = coords[finite]

    if finite_coords.shape[0] == 0:
        return {
            "spatial_finite": False,
            "spatial_unique_n": 0,
            "spatial_unique_fraction": 0.0,
            "spatial_x_min": np.nan,
            "spatial_x_max": np.nan,
            "spatial_y_min": np.nan,
            "spatial_y_max": np.nan,
            "spatial_x_span": np.nan,
            "spatial_y_span": np.nan,
        }

    unique_n = int(
        np.unique(
            finite_coords,
            axis=0,
        ).shape[0]
    )

    x_min = float(np.min(finite_coords[:, 0]))

    x_max = float(np.max(finite_coords[:, 0]))

    y_min = float(np.min(finite_coords[:, 1]))

    y_max = float(np.max(finite_coords[:, 1]))

    return {
        "spatial_finite": finite_all,
        "spatial_unique_n": unique_n,
        "spatial_unique_fraction": float(unique_n / finite_coords.shape[0]),
        "spatial_x_min": x_min,
        "spatial_x_max": x_max,
        "spatial_y_min": y_min,
        "spatial_y_max": y_max,
        "spatial_x_span": x_max - x_min,
        "spatial_y_span": y_max - y_min,
    }


def compact_columns(
    columns,
    max_n=30,
):
    names = [str(column) for column in columns]

    if len(names) <= max_n:
        return ";".join(names)

    return ";".join(names[:max_n]) + f";...(+{len(names) - max_n})"


def expected_manifest():
    manifest = {}

    for stage, files in EXPECTED_FILES.items():
        for filename in files:
            manifest[filename] = stage

    return manifest


def main():
    args = parse_args()

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = expected_manifest()

    expected_names = set(manifest)

    discovered = sorted(path.name for path in input_dir.glob("*.h5ad"))

    discovered_names = set(discovered)

    missing = sorted(expected_names - discovered_names)

    unexpected = sorted(discovered_names - expected_names)

    print("=" * 100)
    print("ARTISTA SOURCE H5AD AUDIT")
    print("=" * 100)
    print(f"INPUT_DIR={input_dir}")
    print(f"OUTPUT_DIR={output_dir}")
    print(f"EXPECTED_FILES={len(expected_names)}")
    print(f"DISCOVERED_H5AD={len(discovered_names)}")
    print(f"MISSING_FILES={len(missing)}")
    print(f"UNEXPECTED_H5AD={len(unexpected)}")

    if missing:
        print("MISSING=" + ",".join(missing))

    if unexpected:
        print("UNEXPECTED=" + ",".join(unexpected))

    if missing:
        raise RuntimeError("Expected ARTISTA source files are missing.")

    rows = []
    gene_sets = {}
    gene_orders = {}

    reference_genes = None
    reference_name = None

    for filename in sorted(
        expected_names,
        key=lambda name: (
            int(
                manifest[name].replace(
                    "DPI",
                    "",
                )
            ),
            name,
        ),
    ):
        path = input_dir / filename

        stage = manifest[filename]

        print()
        print("-" * 100)
        print(f"FILE={filename}")
        print(f"STAGE={stage}")
        print(f"SIZE_MB={path.stat().st_size / 1024**2:.3f}")

        adata = ad.read_h5ad(
            path,
            backed="r",
        )

        genes = np.asarray(adata.var_names.astype(str))

        gene_set = set(genes.tolist())

        gene_sets[filename] = gene_set

        gene_orders[filename] = genes

        if reference_genes is None:
            reference_genes = genes
            reference_name = filename

        gene_order_match = bool(
            np.array_equal(
                genes,
                reference_genes,
            )
        )

        common_with_reference = int(len(gene_set & set(reference_genes.tolist())))

        spatial_source, coords = select_spatial_coordinates(adata)

        spatial_stats = coordinate_profile(coords)

        with h5py.File(
            path,
            "r",
        ) as handle:
            candidates = matrix_candidates(handle)

            preferred = choose_expression_source(candidates)

            x_info = next(
                (item for item in candidates if item["path"] == "X"),
                None,
            )

            raw_info = next(
                (item for item in candidates if item["path"] == "raw/X"),
                None,
            )

            layer_names = []

            if "layers" in handle:
                layer_names = sorted(str(name) for name in handle["layers"].keys())

        notes = []

        if not adata.obs_names.is_unique:
            notes.append("duplicate_obs_names")

        if not adata.var_names.is_unique:
            notes.append("duplicate_var_names")

        if spatial_source is None:
            notes.append("spatial_coordinates_not_found")

        if not spatial_stats["spatial_finite"]:
            notes.append("nonfinite_spatial_coordinates")

        if preferred is None:
            notes.append("expression_matrix_not_found")

        elif not preferred["count_like"]:
            notes.append("no_count_like_expression_confirmed")

        fatal = bool(
            not adata.obs_names.is_unique
            or not adata.var_names.is_unique
            or spatial_source is None
            or not spatial_stats["spatial_finite"]
            or adata.n_obs <= 0
            or adata.n_vars <= 0
        )

        caution = bool(
            preferred is None or (preferred is not None and not preferred["count_like"])
        )

        if fatal:
            status = "FAIL"
        elif caution:
            status = "CAUTION"
        else:
            status = "PASS"

        print(f"SHAPE={adata.n_obs} x {adata.n_vars}")
        print(f"OBS_NAMES_UNIQUE={adata.obs_names.is_unique}")
        print(f"VAR_NAMES_UNIQUE={adata.var_names.is_unique}")
        print(f"GENE_ORDER_MATCH_REFERENCE={gene_order_match}")
        print(f"COMMON_GENES_WITH_REFERENCE={common_with_reference}")
        print(f"OBSM_KEYS={list(adata.obsm.keys())}")
        print(f"SPATIAL_SOURCE={spatial_source}")
        print(f"SPATIAL_FINITE={spatial_stats['spatial_finite']}")
        print(
            "SPATIAL_UNIQUE_FRACTION=" f"{spatial_stats['spatial_unique_fraction']:.8f}"
        )
        print(
            "SPATIAL_SPAN="
            f"x:{spatial_stats['spatial_x_span']:.6g}, "
            f"y:{spatial_stats['spatial_y_span']:.6g}"
        )
        print(f"LAYERS={layer_names}")

        if x_info is not None:
            print(
                "X="
                f"{x_info['encoding']}; "
                f"count_like={x_info['count_like']}; "
                f"integer_like={x_info['integer_like_fraction']:.6f}; "
                f"min={x_info['min']:.6g}; "
                f"max={x_info['max']:.6g}"
            )

        if raw_info is not None:
            print(
                "RAW_X="
                f"{raw_info['encoding']}; "
                f"count_like={raw_info['count_like']}; "
                f"integer_like={raw_info['integer_like_fraction']:.6f}; "
                f"min={raw_info['min']:.6g}; "
                f"max={raw_info['max']:.6g}"
            )
        else:
            print("RAW_X=ABSENT")

        if preferred is not None:
            print("PREFERRED_EXPRESSION_SOURCE=" f"{preferred['path']}")
            print("PREFERRED_SOURCE_COUNT_LIKE=" f"{preferred['count_like']}")
        else:
            print("PREFERRED_EXPRESSION_SOURCE=NONE")

        print(f"OBS_COLUMNS={compact_columns(adata.obs.columns)}")
        print(f"FILE_STATUS={status}")

        if notes:
            print("NOTES=" + ";".join(notes))

        rows.append(
            {
                "file": filename,
                "stage": stage,
                "file_mb": (path.stat().st_size / 1024**2),
                "n_obs": int(adata.n_obs),
                "n_vars": int(adata.n_vars),
                "obs_names_unique": bool(adata.obs_names.is_unique),
                "var_names_unique": bool(adata.var_names.is_unique),
                "gene_order_matches_reference": gene_order_match,
                "common_genes_with_reference": common_with_reference,
                "n_obs_columns": int(len(adata.obs.columns)),
                "n_var_columns": int(len(adata.var.columns)),
                "obsm_keys": ";".join(str(key) for key in adata.obsm.keys()),
                "spatial_source": spatial_source,
                **spatial_stats,
                "layers": ";".join(layer_names),
                "X_encoding": (None if x_info is None else x_info["encoding"]),
                "X_count_like": (
                    False if x_info is None else bool(x_info["count_like"])
                ),
                "raw_X_present": bool(raw_info is not None),
                "raw_X_count_like": (
                    False if raw_info is None else bool(raw_info["count_like"])
                ),
                "preferred_expression_source": (
                    None if preferred is None else preferred["path"]
                ),
                "preferred_source_count_like": (
                    False if preferred is None else bool(preferred["count_like"])
                ),
                "status": status,
                "notes": ";".join(notes),
            }
        )

        try:
            adata.file.close()
        except Exception:
            pass

        del adata
        del coords

        gc.collect()

    table = pd.DataFrame(rows)

    common_genes = set.intersection(*gene_sets.values())

    same_gene_order_n = int(table["gene_order_matches_reference"].sum())

    stage_summary = (
        table.groupby(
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
            min_obs=(
                "n_obs",
                "min",
            ),
            max_obs=(
                "n_obs",
                "max",
            ),
            n_vars_min=(
                "n_vars",
                "min",
            ),
            n_vars_max=(
                "n_vars",
                "max",
            ),
            spatial_pass=(
                "spatial_finite",
                "sum",
            ),
            count_like_sources=(
                "preferred_source_count_like",
                "sum",
            ),
        )
        .reset_index()
    )

    status_counts = table["status"].value_counts().to_dict()

    detail_path = output_dir / "artista_source_qc.tsv"

    stage_path = output_dir / "artista_stage_qc.tsv"

    table.to_csv(
        detail_path,
        sep="\t",
        index=False,
    )

    stage_summary.to_csv(
        stage_path,
        sep="\t",
        index=False,
    )

    print()
    print("=" * 100)
    print("GLOBAL ARTISTA SOURCE SUMMARY")
    print("=" * 100)

    print(f"REFERENCE_FILE={reference_name}")
    print(f"N_FILES={len(table)}")
    print(f"TOTAL_OBS={int(table['n_obs'].sum())}")
    print(
        "N_VARS_RANGE="
        f"{int(table['n_vars'].min())}"
        "-"
        f"{int(table['n_vars'].max())}"
    )
    print("COMMON_GENES_ALL_FILES=" f"{len(common_genes)}")
    print("EXACT_GENE_ORDER_MATCH=" f"{same_gene_order_n}/{len(table)}")
    print("FINITE_SPATIAL=" f"{int(table['spatial_finite'].sum())}/{len(table)}")
    print(
        "COUNT_LIKE_EXPRESSION_SOURCE="
        f"{int(table['preferred_source_count_like'].sum())}/{len(table)}"
    )
    print(f"STATUS_COUNTS={status_counts}")

    print()
    print("STAGE SUMMARY")
    print(stage_summary.to_string(index=False))

    print()
    print("=" * 100)
    print("INTERPRETATION CONTRACT")
    print("=" * 100)

    print(
        "PASS means structural requirements are satisfied "
        "and a count-like expression source was identified."
    )

    print(
        "CAUTION means the H5AD is structurally usable, "
        "but no count-like expression source was confirmed."
    )

    print(
        "FAIL means a structural requirement such as "
        "finite spatial coordinates or unique identifiers failed."
    )

    print("No source H5AD was modified.")

    print()
    print(f"DETAIL_TABLE={detail_path}")
    print(f"STAGE_TABLE={stage_path}")

    if (
        len(common_genes) == 0
        or status_counts.get(
            "FAIL",
            0,
        )
        > 0
    ):
        print("ARTISTA_SOURCE_QC_STATUS=FAIL")
        raise SystemExit(2)

    if (
        status_counts.get(
            "CAUTION",
            0,
        )
        > 0
    ):
        print("ARTISTA_SOURCE_QC_STATUS=CAUTION")
    else:
        print("ARTISTA_SOURCE_QC_STATUS=PASS")


if __name__ == "__main__":
    main()
