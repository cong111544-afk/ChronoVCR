#!/usr/bin/env python3
"""Audit whether ZESTA serial sections support a physical 3-D embedding."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


STAGES = (
    ("zf3", 3.3),
    ("zf5", 5.25),
    ("zf10", 10.0),
    ("zf12", 12.0),
    ("zf18", 18.0),
    ("zf24", 24.0),
)

DNB_PITCH_UM = 0.715
SECTION_THICKNESS_UM = 15.0
EXPECTED_BIN_SIZE_DNB = 15


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Check section order and Stereo-seq grid geometry before "
            "constructing ZESTA serial-section 3-D coordinates."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/ZESTA"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/ZESTA/qc_geometry"),
    )
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def integer_grid_step(values: np.ndarray) -> int:
    unique = np.unique(np.rint(values).astype(np.int64))
    differences = np.diff(unique)
    differences = differences[differences > 0]
    if differences.size == 0:
        return 0
    return int(np.gcd.reduce(differences))


def principal_geometry(coordinates: np.ndarray) -> tuple[float, float]:
    centered = coordinates - coordinates.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered / max(1, centered.shape[0] - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    principal_axis = eigenvectors[:, order[0]]
    angle = float(
        np.degrees(np.arctan2(principal_axis[1], principal_axis[0])) % 180.0
    )
    aspect_ratio = float(
        np.sqrt(eigenvalues[0] / max(eigenvalues[1], 1e-12))
    )
    return angle, aspect_ratio


def angular_difference_degrees(left: float, right: float) -> float:
    difference = abs(left - right) % 180.0
    return float(min(difference, 180.0 - difference))


def inspect_stage(
    data_dir: Path,
    stage: str,
    time_hpf: float,
) -> tuple[list[dict], dict, list[dict]]:
    path = data_dir / f"{stage}_stereoseq.h5ad"
    logging.info("Inspecting %s", path)
    adata = ad.read_h5ad(path, backed="r")
    try:
        required = ("slice", "spatial_x", "spatial_y")
        missing = [column for column in required if column not in adata.obs]
        if missing:
            raise KeyError(f"Missing columns in {path.name}: {missing}")
        obs = adata.obs.loc[:, required].copy()
    finally:
        adata.file.close()

    numeric_slice = pd.to_numeric(obs["slice"], errors="coerce")
    if numeric_slice.isna().any():
        raise ValueError(f"Non-numeric slice labels in {path.name}")
    obs["slice_numeric"] = numeric_slice.astype(int)

    section_rows = []
    for section, frame in obs.groupby("slice_numeric", sort=True):
        coordinates = frame.loc[:, ["spatial_x", "spatial_y"]].to_numpy(
            dtype=np.float64
        )
        x_step = integer_grid_step(coordinates[:, 0])
        y_step = integer_grid_step(coordinates[:, 1])
        angle, aspect_ratio = principal_geometry(coordinates)
        x_span = float(np.ptp(coordinates[:, 0]))
        y_span = float(np.ptp(coordinates[:, 1]))
        section_rows.append(
            {
                "stage": stage,
                "time_hpf": time_hpf,
                "slice": int(section),
                "n_obs": int(frame.shape[0]),
                "x_grid_step_dnb": x_step,
                "y_grid_step_dnb": y_step,
                "x_grid_step_um": x_step * DNB_PITCH_UM,
                "y_grid_step_um": y_step * DNB_PITCH_UM,
                "x_span_dnb": x_span,
                "y_span_dnb": y_span,
                "x_span_um": x_span * DNB_PITCH_UM,
                "y_span_um": y_span * DNB_PITCH_UM,
                "centroid_x_dnb": float(coordinates[:, 0].mean()),
                "centroid_y_dnb": float(coordinates[:, 1].mean()),
                "principal_axis_degrees": angle,
                "aspect_ratio": aspect_ratio,
            }
        )

    sections = [row["slice"] for row in section_rows]
    expected_sections = list(range(min(sections), max(sections) + 1))
    x_steps = sorted({row["x_grid_step_dnb"] for row in section_rows})
    y_steps = sorted({row["y_grid_step_dnb"] for row in section_rows})
    stage_row = {
        "stage": stage,
        "time_hpf": time_hpf,
        "n_obs": int(obs.shape[0]),
        "n_sections": len(sections),
        "slice_min": min(sections),
        "slice_max": max(sections),
        "slice_labels_contiguous": sections == expected_sections,
        "x_grid_steps_dnb": ";".join(map(str, x_steps)),
        "y_grid_steps_dnb": ";".join(map(str, y_steps)),
        "bin15_grid_confirmed": (
            x_steps == [EXPECTED_BIN_SIZE_DNB]
            and y_steps == [EXPECTED_BIN_SIZE_DNB]
        ),
        "serial_z_span_um": (max(sections) - min(sections))
        * SECTION_THICKNESS_UM,
    }

    adjacent_rows = []
    for left, right in zip(section_rows[:-1], section_rows[1:]):
        adjacent_rows.append(
            {
                "stage": stage,
                "time_hpf": time_hpf,
                "slice_1": left["slice"],
                "slice_2": right["slice"],
                "orientation_difference_degrees": (
                    angular_difference_degrees(
                        left["principal_axis_degrees"],
                        right["principal_axis_degrees"],
                    )
                ),
                "absolute_log_spot_ratio": float(
                    abs(np.log(right["n_obs"] / left["n_obs"]))
                ),
                "absolute_log_aspect_ratio": float(
                    abs(np.log(right["aspect_ratio"] / left["aspect_ratio"]))
                ),
            }
        )
    return section_rows, stage_row, adjacent_rows


def main() -> int:
    args = parse_args()
    configure_logging()
    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    section_rows = []
    stage_rows = []
    adjacent_rows = []
    for stage, time_hpf in STAGES:
        sections, stage_summary, adjacent = inspect_stage(
            data_dir,
            stage,
            time_hpf,
        )
        section_rows.extend(sections)
        stage_rows.append(stage_summary)
        adjacent_rows.extend(adjacent)

    section_table = pd.DataFrame(section_rows)
    stage_table = pd.DataFrame(stage_rows)
    adjacent_table = pd.DataFrame(adjacent_rows)
    section_table.to_csv(
        output_dir / "zesta_section_geometry.tsv",
        sep="\t",
        index=False,
    )
    stage_table.to_csv(
        output_dir / "zesta_stage_geometry.tsv",
        sep="\t",
        index=False,
    )
    adjacent_table.to_csv(
        output_dir / "zesta_adjacent_section_geometry.tsv",
        sep="\t",
        index=False,
    )

    summary = {
        "n_stages": len(stage_rows),
        "n_sections": len(section_rows),
        "all_slice_labels_contiguous": bool(
            stage_table["slice_labels_contiguous"].all()
        ),
        "all_stages_confirm_bin15_grid": bool(
            stage_table["bin15_grid_confirmed"].all()
        ),
        "dnb_pitch_um": DNB_PITCH_UM,
        "section_thickness_um": SECTION_THICKNESS_UM,
        "xy_bin_spacing_um": EXPECTED_BIN_SIZE_DNB * DNB_PITCH_UM,
        "median_adjacent_orientation_difference_degrees": float(
            adjacent_table["orientation_difference_degrees"].median()
        ),
        "q95_adjacent_orientation_difference_degrees": float(
            adjacent_table["orientation_difference_degrees"].quantile(0.95)
        ),
        "median_adjacent_absolute_log_spot_ratio": float(
            adjacent_table["absolute_log_spot_ratio"].median()
        ),
        "q95_adjacent_absolute_log_spot_ratio": float(
            adjacent_table["absolute_log_spot_ratio"].quantile(0.95)
        ),
        "interpretation": (
            "A 3-D embedding is numerically supported only if slice labels "
            "are contiguous and the observed x/y grid is consistently bin15. "
            "Orientation continuity remains a separate anatomical QC."
        ),
    }
    with (output_dir / "zesta_geometry.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
