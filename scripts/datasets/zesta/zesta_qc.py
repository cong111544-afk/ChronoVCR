from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


LOGGER = logging.getLogger("zesta_qc")

TIME_TOKENS = ("time", "stage", "age", "hpf", "day", "dpi")
SAMPLE_TOKENS = (
    "sample",
    "slice",
    "section",
    "embryo",
    "replicate",
    "batch",
    "library",
)
SPATIAL_KEYS = ("spatial", "X_spatial", "X_spatial_input")

TIME_COLUMN_PRIORITY = (
    "time",
    "time_point",
    "timepoint",
    "stage",
    "age",
    "hpf",
    "day",
    "dpi",
)

SAMPLE_COLUMN_PRIORITY = (
    "sample_id",
    "sample",
    "embryo_id",
    "embryo",
    "section_id",
    "section",
    "slice_id",
    "slice",
    "library_id",
    "library",
    "replicate",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only structural and matrix QC for the ZESTA AnnData file."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-rows", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260815)
    return parser.parse_args()


def configure_logging(log_file: Path) -> None:
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)

    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    LOGGER.addHandler(stream_handler)
    LOGGER.addHandler(file_handler)


def json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    return str(value)


def column_role(column: str) -> str:
    name = column.lower()
    if any(token in name for token in TIME_TOKENS):
        return "time_candidate"
    if any(token in name for token in SAMPLE_TOKENS):
        return "sample_candidate"
    return "other"


def select_metadata_column(
    columns: pd.Index,
    candidates: list[str],
    priority: tuple[str, ...],
) -> str | None:
    lookup = {str(column).lower(): str(column) for column in columns}

    for preferred in priority:
        if preferred.lower() in lookup:
            return lookup[preferred.lower()]

    if len(candidates) == 1:
        return candidates[0]

    return None


def summarize_obs(obs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    column_rows: list[dict[str, Any]] = []
    level_rows: list[dict[str, Any]] = []

    for column in obs.columns:
        series = obs[column]
        role = column_role(str(column))
        non_missing = int(series.notna().sum())
        n_unique = int(series.nunique(dropna=True))

        row: dict[str, Any] = {
            "column": str(column),
            "dtype": str(series.dtype),
            "role": role,
            "n_obs": int(len(series)),
            "n_non_missing": non_missing,
            "n_missing": int(len(series) - non_missing),
            "n_unique": n_unique,
        }

        if pd.api.types.is_numeric_dtype(series):
            numeric = pd.to_numeric(series, errors="coerce")
            finite = numeric[np.isfinite(numeric)]
            if len(finite):
                row.update(
                    {
                        "minimum": float(finite.min()),
                        "median": float(finite.median()),
                        "maximum": float(finite.max()),
                    }
                )

        column_rows.append(row)

        if n_unique <= 200 or role != "other":
            counts = series.astype("string").fillna("<NA>").value_counts(dropna=False)
            for level, count in counts.head(200).items():
                level_rows.append(
                    {
                        "column": str(column),
                        "role": role,
                        "level": str(level),
                        "count": int(count),
                        "fraction": float(count / len(series)),
                    }
                )

    return pd.DataFrame(column_rows), pd.DataFrame(level_rows)


def materialize_slice(matrix: Any, row_index: np.ndarray) -> Any:
    block = matrix[row_index, :]
    if hasattr(block, "to_memory"):
        block = block.to_memory()
    return block


def summarize_matrix(
    name: str,
    matrix: Any,
    row_index: np.ndarray,
) -> dict[str, Any]:
    block = materialize_slice(matrix, row_index)
    n_values = int(block.shape[0] * block.shape[1])

    if sparse.issparse(block):
        values = np.asarray(block.data)
        n_nonzero = int(block.nnz)
        storage = sparse.csr_matrix(block).getformat()
    else:
        array = np.asarray(block)
        values = array.reshape(-1)
        n_nonzero = int(np.count_nonzero(array))
        storage = "dense"

    finite_values = values[np.isfinite(values)]
    nonzero_values = finite_values[finite_values != 0]

    if len(nonzero_values):
        integer_fraction = float(
            np.mean(np.isclose(nonzero_values, np.rint(nonzero_values), atol=1e-6))
        )
        minimum = float(nonzero_values.min())
        median = float(np.median(nonzero_values))
        maximum = float(nonzero_values.max())
    else:
        integer_fraction = float("nan")
        minimum = float("nan")
        median = float("nan")
        maximum = float("nan")

    return {
        "matrix": name,
        "shape": f"{matrix.shape[0]}x{matrix.shape[1]}",
        "dtype": str(getattr(matrix, "dtype", getattr(block, "dtype", "unknown"))),
        "sampled_rows": int(len(row_index)),
        "sample_storage": storage,
        "sample_nonzero_fraction": float(n_nonzero / n_values),
        "sample_finite_fraction": float(len(finite_values) / max(len(values), 1)),
        "sample_integer_fraction_nonzero": integer_fraction,
        "sample_nonzero_minimum": minimum,
        "sample_nonzero_median": median,
        "sample_nonzero_maximum": maximum,
        "sample_has_negative": bool(len(finite_values) and finite_values.min() < 0),
    }


def summarize_obsm(adata: ad.AnnData) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for key in adata.obsm.keys():
        value = adata.obsm[key]
        rows.append(
            {
                "key": str(key),
                "shape": "x".join(str(size) for size in value.shape),
                "dtype": str(getattr(value, "dtype", "unknown")),
                "spatial_candidate": bool(
                    key in SPATIAL_KEYS or "spatial" in str(key).lower()
                ),
            }
        )
    return pd.DataFrame(rows)


def summarize_spatial(adata: ad.AnnData) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for key in adata.obsm.keys():
        if key not in SPATIAL_KEYS and "spatial" not in str(key).lower():
            continue

        coordinates = np.asarray(adata.obsm[key])
        if coordinates.ndim != 2:
            continue

        for axis in range(coordinates.shape[1]):
            values = coordinates[:, axis]
            finite = values[np.isfinite(values)]
            rows.append(
                {
                    "key": str(key),
                    "axis": axis,
                    "n_values": int(len(values)),
                    "n_finite": int(len(finite)),
                    "n_unique": int(np.unique(finite).size),
                    "minimum": float(finite.min()) if len(finite) else float("nan"),
                    "median": float(np.median(finite)) if len(finite) else float("nan"),
                    "maximum": float(finite.max()) if len(finite) else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def parse_numeric_time(value: Any) -> float:
    match = re.search(r"[-+]?(?:\d+\.?\d*|\.\d+)", str(value))
    if match is None:
        return float("nan")
    return float(match.group(0))


def summarize_time_slice(
    obs: pd.DataFrame,
    time_column: str | None,
    sample_column: str | None,
) -> pd.DataFrame:
    if time_column is None or sample_column is None:
        return pd.DataFrame()

    frame = obs.copy()
    frame["time_label"] = frame[time_column].astype("string")
    frame["time_hpf"] = frame["time_label"].map(parse_numeric_time)
    frame["sample_label"] = frame[sample_column].astype("string")

    rows: list[dict[str, Any]] = []
    grouped = frame.groupby(
        ["time_hpf", "time_label", "sample_label"],
        observed=True,
        sort=True,
    )

    for (time_hpf, time_label, sample_label), group in grouped:
        row: dict[str, Any] = {
            "time_hpf": float(time_hpf),
            "time_label": str(time_label),
            "time_column": time_column,
            "sample_column": sample_column,
            "sample_label": str(sample_label),
            "sample_id": f"{time_label}_{sample_column}_{sample_label}",
            "n_obs": int(len(group)),
        }

        for column in ("nCount_RNA", "nFeature_RNA"):
            if column in group:
                values = pd.to_numeric(group[column], errors="coerce")
                row[f"{column}_median"] = float(values.median())
                row[f"{column}_q05"] = float(values.quantile(0.05))
                row[f"{column}_q95"] = float(values.quantile(0.95))

        for column in ("spatial_x", "spatial_y"):
            if column in group:
                values = pd.to_numeric(group[column], errors="coerce")
                row[f"{column}_min"] = float(values.min())
                row[f"{column}_max"] = float(values.max())
                row[f"{column}_span"] = float(values.max() - values.min())

        if {"spatial_x", "spatial_y"}.issubset(group.columns):
            n_unique_coordinates = int(
                group[["spatial_x", "spatial_y"]].drop_duplicates().shape[0]
            )
            row["n_unique_coordinates"] = n_unique_coordinates
            row["duplicate_coordinate_fraction"] = float(
                1.0 - n_unique_coordinates / len(group)
            )

        for column in ("bin_annotation", "layer_annotation", "seurat_clusters"):
            if column in group:
                row[f"n_{column}"] = int(group[column].nunique(dropna=True))

        rows.append(row)

    return (
        pd.DataFrame(rows)
        .sort_values(["time_hpf", "sample_label"])
        .reset_index(drop=True)
    )


def validate_counts(adata: ad.AnnData, row_index: np.ndarray) -> dict[str, Any]:
    if "counts" not in adata.layers:
        return {"counts_layer_present": False}

    counts = materialize_slice(adata.layers["counts"], row_index)
    if not sparse.issparse(counts):
        counts = sparse.csr_matrix(np.asarray(counts))
    else:
        counts = sparse.csr_matrix(counts)

    observed_library_size = np.asarray(counts.sum(axis=1)).reshape(-1)
    observed_features = counts.getnnz(axis=1)
    result: dict[str, Any] = {"counts_layer_present": True}

    if "nCount_RNA" in adata.obs:
        reported = pd.to_numeric(
            adata.obs.iloc[row_index]["nCount_RNA"], errors="coerce"
        ).to_numpy()
        result["nCount_RNA_max_abs_difference"] = float(
            np.nanmax(np.abs(observed_library_size - reported))
        )

    if "nFeature_RNA" in adata.obs:
        reported = pd.to_numeric(
            adata.obs.iloc[row_index]["nFeature_RNA"], errors="coerce"
        ).to_numpy()
        result["nFeature_RNA_max_abs_difference"] = float(
            np.nanmax(np.abs(observed_features - reported))
        )

    expression = materialize_slice(adata.X, row_index)
    if not sparse.issparse(expression):
        expression = sparse.csr_matrix(np.asarray(expression))
    else:
        expression = sparse.csr_matrix(expression)

    normalized = counts.multiply(10000.0 / np.maximum(observed_library_size, 1.0)[:, None])
    normalized.data = np.log1p(normalized.data)
    difference = expression - normalized
    result["X_log1p_10000_max_abs_difference"] = float(
        np.max(np.abs(difference.data)) if difference.nnz else 0.0
    )
    return result


def main() -> None:
    args = parse_args()
    input_file = args.input.resolve()
    output_dir = args.output_dir.resolve()

    if not input_file.is_file():
        raise FileNotFoundError(input_file)
    if args.sample_rows < 1:
        raise ValueError("--sample-rows must be positive")

    output_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(output_dir / "zesta_qc.log")

    LOGGER.info("Input: %s", input_file)
    LOGGER.info("File size: %.2f MiB", input_file.stat().st_size / 2**20)

    adata = ad.read_h5ad(input_file, backed="r")
    LOGGER.info("AnnData: %d observations x %d variables", adata.n_obs, adata.n_vars)

    rng = np.random.default_rng(args.seed)
    n_sample = min(args.sample_rows, adata.n_obs)
    row_index = np.sort(rng.choice(adata.n_obs, size=n_sample, replace=False))

    obs_columns, obs_levels = summarize_obs(adata.obs)
    obsm_summary = summarize_obsm(adata)
    spatial_summary = summarize_spatial(adata)

    time_candidates = obs_columns.loc[
        obs_columns["role"] == "time_candidate", "column"
    ].tolist()
    sample_candidates = obs_columns.loc[
        obs_columns["role"] == "sample_candidate", "column"
    ].tolist()

    time_column = select_metadata_column(
        adata.obs.columns,
        time_candidates,
        TIME_COLUMN_PRIORITY,
    )
    sample_column = select_metadata_column(
        adata.obs.columns,
        sample_candidates,
        SAMPLE_COLUMN_PRIORITY,
    )

    time_slice_summary = summarize_time_slice(
        adata.obs,
        time_column=time_column,
        sample_column=sample_column,
    )
    count_validation = validate_counts(adata, row_index)

    matrix_rows = [summarize_matrix("X", adata.X, row_index)]
    for layer_name in adata.layers.keys():
        matrix_rows.append(
            summarize_matrix(f"layer:{layer_name}", adata.layers[layer_name], row_index)
        )
    if adata.raw is not None:
        matrix_rows.append(summarize_matrix("raw:X", adata.raw.X, row_index))
    matrix_summary = pd.DataFrame(matrix_rows)

    obs_columns.to_csv(output_dir / "zesta_obs_columns.tsv", sep="\t", index=False)
    obs_levels.to_csv(output_dir / "zesta_obs_levels.tsv", sep="\t", index=False)
    obsm_summary.to_csv(output_dir / "zesta_obsm.tsv", sep="\t", index=False)
    spatial_summary.to_csv(output_dir / "zesta_spatial.tsv", sep="\t", index=False)
    time_slice_summary.to_csv(
        output_dir / "zesta_time_slice.tsv", sep="\t", index=False
    )
    matrix_summary.to_csv(output_dir / "zesta_matrices.tsv", sep="\t", index=False)

    report = {
        "input_file": str(input_file),
        "input_size_bytes": int(input_file.stat().st_size),
        "n_obs": int(adata.n_obs),
        "n_vars": int(adata.n_vars),
        "obs_names_unique": bool(adata.obs_names.is_unique),
        "var_names_unique": bool(adata.var_names.is_unique),
        "var_name_examples": [str(value) for value in adata.var_names[:20]],
        "obs_columns": [str(column) for column in adata.obs.columns],
        "var_columns": [str(column) for column in adata.var.columns],
        "layers": [str(key) for key in adata.layers.keys()],
        "obsm": [str(key) for key in adata.obsm.keys()],
        "obsp": [str(key) for key in adata.obsp.keys()],
        "varm": [str(key) for key in adata.varm.keys()],
        "uns": [str(key) for key in adata.uns.keys()],
        "raw_present": adata.raw is not None,
        "sampled_row_seed": int(args.seed),
        "sampled_rows": int(n_sample),
        "time_candidates": time_candidates,
        "sample_candidates": sample_candidates,
        "selected_time_column": time_column,
        "selected_sample_column": sample_column,
        "matrix_summary": matrix_summary.to_dict(orient="records"),
        "count_validation": count_validation,
        "n_time_slice_groups": int(len(time_slice_summary)),
    }

    with (output_dir / "zesta_qc.json").open("w", encoding="utf-8") as handle:
        json.dump(json_value(report), handle, indent=2, ensure_ascii=False)

    LOGGER.info("Observation columns: %s", ", ".join(report["obs_columns"]))
    LOGGER.info("Time candidates: %s", report["time_candidates"] or "none")
    LOGGER.info("Sample candidates: %s", report["sample_candidates"] or "none")
    LOGGER.info("Selected time column: %s", time_column or "none")
    LOGGER.info("Selected sample column: %s", sample_column or "none")
    LOGGER.info("Layers: %s", report["layers"] or "none")
    LOGGER.info("obsm keys: %s", report["obsm"] or "none")
    LOGGER.info("raw present: %s", report["raw_present"])
    LOGGER.info("Time-slice groups: %d", report["n_time_slice_groups"])
    LOGGER.info("Count validation: %s", count_validation)
    LOGGER.info("QC tables written to %s", output_dir)

    adata.file.close()


if __name__ == "__main__":
    main()
