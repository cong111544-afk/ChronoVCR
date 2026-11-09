#!/usr/bin/env python3
"""Create anatomical QC montages for one ZESTA serial-section stage."""

from __future__ import annotations

import argparse
import logging
import math
import re
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


DNB_PITCH_UM = 0.715
VALID_STAGES = ("zf3", "zf5", "zf10", "zf12", "zf18", "zf24")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot all serial sections from one ZESTA stage before 3-D "
            "registration or model training."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Stage-specific ZESTA H5AD file.",
    )
    parser.add_argument(
        "--stage",
        choices=VALID_STAGES,
        required=True,
        help="Stage label used in output filenames.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/ZESTA/qc_geometry/figures"),
    )
    parser.add_argument(
        "--annotation-key",
        default="bin_annotation",
        help="Observation column used to colour spots.",
    )
    parser.add_argument("--n-columns", type=int, default=5)
    parser.add_argument("--point-size", type=float, default=2.0)
    parser.add_argument("--dpi", type=int, default=240)
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def numeric_slice(values: pd.Series) -> pd.Series:
    parsed = pd.to_numeric(values, errors="coerce")
    if parsed.isna().any():
        examples = values.loc[parsed.isna()].astype(str).unique()[:5]
        raise ValueError(
            "The slice column contains non-numeric labels: "
            + ", ".join(examples)
        )
    return parsed.astype(np.int64)


def read_observations(
    path: Path,
    annotation_key: str,
) -> pd.DataFrame:
    adata = ad.read_h5ad(path, backed="r")
    try:
        required = ["slice", "spatial_x", "spatial_y", annotation_key]
        missing = [column for column in required if column not in adata.obs]
        if missing:
            raise KeyError(f"Missing observation columns: {missing}")

        optional_candidates = [
            "colors",
            "orig.ident",
            "time_point",
            "layer_annotation",
        ]
        optional = [
            column
            for column in optional_candidates
            if column in adata.obs and column not in required
        ]
        obs = adata.obs.loc[:, required + optional].copy()
        obs.insert(0, "obs_id", adata.obs_names.astype(str))
    finally:
        adata.file.close()

    obs["slice_numeric"] = numeric_slice(obs["slice"])
    obs["annotation"] = obs[annotation_key].astype(str).fillna("unassigned")
    obs["spatial_x"] = pd.to_numeric(obs["spatial_x"], errors="raise")
    obs["spatial_y"] = pd.to_numeric(obs["spatial_y"], errors="raise")

    centered_frames = []
    for section, frame in obs.groupby("slice_numeric", sort=True):
        section_frame = frame.copy()
        section_frame["x_centered_um"] = (
            section_frame["spatial_x"] - section_frame["spatial_x"].mean()
        ) * DNB_PITCH_UM
        section_frame["y_centered_um"] = (
            section_frame["spatial_y"] - section_frame["spatial_y"].mean()
        ) * DNB_PITCH_UM
        centered_frames.append(section_frame)

    result = pd.concat(centered_frames, axis=0, ignore_index=True)
    result["slice_numeric"] = result["slice_numeric"].astype(np.int64)
    return result


def valid_colour(value: object) -> bool:
    if pd.isna(value):
        return False
    try:
        return bool(mcolors.is_color_like(str(value)))
    except ValueError:
        return False


def annotation_colours(obs: pd.DataFrame) -> dict[str, str]:
    labels = sorted(obs["annotation"].unique(), key=natural_sort_key)
    colours: dict[str, str] = {}

    if "colors" in obs:
        for label in labels:
            candidates = obs.loc[obs["annotation"] == label, "colors"]
            candidates = candidates.loc[candidates.map(valid_colour)].astype(str)
            if not candidates.empty:
                colours[label] = candidates.value_counts().index[0]

    missing = [label for label in labels if label not in colours]
    if missing:
        palette = plt.get_cmap("turbo", max(len(missing), 2))
        for index, label in enumerate(missing):
            colours[label] = mcolors.to_hex(palette(index))
    return colours


def natural_sort_key(value: object) -> tuple:
    parts = re.split(r"(\d+)", str(value))
    return tuple(int(part) if part.isdigit() else part.lower() for part in parts)


def common_axis_limit(obs: pd.DataFrame) -> float:
    absolute = np.concatenate(
        [
            np.abs(obs["x_centered_um"].to_numpy(dtype=np.float64)),
            np.abs(obs["y_centered_um"].to_numpy(dtype=np.float64)),
        ]
    )
    limit = float(np.quantile(absolute, 0.999))
    return max(50.0, math.ceil(limit / 50.0) * 50.0)


def make_montage(
    obs: pd.DataFrame,
    stage: str,
    output_dir: Path,
    annotation_key: str,
    n_columns: int,
    point_size: float,
    dpi: int,
    colour_by_annotation: bool,
) -> tuple[Path, Path]:
    sections = sorted(obs["slice_numeric"].unique())
    n_rows = math.ceil(len(sections) / n_columns)
    figure, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(3.15 * n_columns, 3.05 * n_rows),
        squeeze=False,
    )
    axis_limit = common_axis_limit(obs)
    colour_map = annotation_colours(obs)

    for axis, section in zip(axes.flat, sections):
        frame = obs.loc[obs["slice_numeric"] == section]
        if colour_by_annotation:
            point_colours = frame["annotation"].map(colour_map)
        else:
            point_colours = "#202020"

        axis.scatter(
            frame["x_centered_um"],
            frame["y_centered_um"],
            c=point_colours,
            s=point_size,
            linewidths=0,
            alpha=0.90,
            rasterized=True,
        )
        axis.axhline(0.0, color="#d7d7d7", linewidth=0.35, zorder=0)
        axis.axvline(0.0, color="#d7d7d7", linewidth=0.35, zorder=0)
        axis.set_xlim(-axis_limit, axis_limit)
        axis.set_ylim(axis_limit, -axis_limit)
        axis.set_aspect("equal", adjustable="box")
        axis.set_title(f"slice {section}  |  n={frame.shape[0]:,}", fontsize=8)
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_color("#bdbdbd")
            spine.set_linewidth(0.5)

    for axis in axes.flat[len(sections) :]:
        axis.axis("off")

    mode = "annotation" if colour_by_annotation else "shape"
    figure.suptitle(
        f"ZESTA {stage}: serial sections in recorded x/y orientation ({mode})",
        fontsize=13,
        y=0.995,
    )

    if colour_by_annotation:
        handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markerfacecolor=colour_map[label],
                markeredgewidth=0,
                markersize=5,
                label=label,
            )
            for label in sorted(colour_map, key=natural_sort_key)
        ]
        figure.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.004),
            ncol=min(8, max(1, len(handles))),
            frameon=False,
            fontsize=7,
        )
        bottom_margin = 0.075 + 0.020 * max(0, math.ceil(len(handles) / 8) - 1)
    else:
        bottom_margin = 0.025

    figure.subplots_adjust(
        left=0.025,
        right=0.985,
        top=0.955,
        bottom=bottom_margin,
        wspace=0.08,
        hspace=0.20,
    )
    stem = f"zesta_{stage}_serial_sections_{mode}"
    png_path = output_dir / f"{stem}.png"
    pdf_path = output_dir / f"{stem}.pdf"
    figure.savefig(png_path, dpi=dpi, facecolor="white")
    figure.savefig(pdf_path, dpi=dpi, facecolor="white")
    plt.close(figure)
    return png_path, pdf_path


def write_source_data(
    obs: pd.DataFrame,
    stage: str,
    output_dir: Path,
) -> Path:
    columns = [
        "obs_id",
        "slice_numeric",
        "spatial_x",
        "spatial_y",
        "x_centered_um",
        "y_centered_um",
        "annotation",
    ]
    path = output_dir / f"zesta_{stage}_serial_sections_source.tsv.gz"
    obs.loc[:, columns].to_csv(
        path,
        sep="\t",
        index=False,
        compression="gzip",
    )
    return path


def write_section_summary(
    obs: pd.DataFrame,
    stage: str,
    output_dir: Path,
) -> Path:
    rows = []
    metadata_columns = [
        column
        for column in ("orig.ident", "time_point", "layer_annotation")
        if column in obs
    ]
    for section, frame in obs.groupby("slice_numeric", sort=True):
        row = {
            "stage": stage,
            "slice": int(section),
            "n_obs": int(frame.shape[0]),
            "n_annotations": int(frame["annotation"].nunique()),
            "x_span_um": float(frame["x_centered_um"].max() - frame["x_centered_um"].min()),
            "y_span_um": float(frame["y_centered_um"].max() - frame["y_centered_um"].min()),
        }
        for column in metadata_columns:
            values = sorted(frame[column].astype(str).unique(), key=natural_sort_key)
            row[column] = ";".join(values)
        rows.append(row)

    path = output_dir / f"zesta_{stage}_serial_sections_summary.tsv"
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)
    return path


def main() -> int:
    args = parse_args()
    configure_logging()
    input_path = args.input.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if args.n_columns < 1:
        raise ValueError("--n-columns must be positive")
    if args.point_size <= 0:
        raise ValueError("--point-size must be positive")

    logging.info("Reading observation metadata: %s", input_path)
    obs = read_observations(input_path, args.annotation_key)
    n_sections = obs["slice_numeric"].nunique()
    logging.info(
        "%s: %d observations, %d serial sections, %d annotations",
        args.stage,
        obs.shape[0],
        n_sections,
        obs["annotation"].nunique(),
    )

    outputs = []
    outputs.extend(
        make_montage(
            obs=obs,
            stage=args.stage,
            output_dir=output_dir,
            annotation_key=args.annotation_key,
            n_columns=args.n_columns,
            point_size=args.point_size,
            dpi=args.dpi,
            colour_by_annotation=True,
        )
    )
    outputs.extend(
        make_montage(
            obs=obs,
            stage=args.stage,
            output_dir=output_dir,
            annotation_key=args.annotation_key,
            n_columns=args.n_columns,
            point_size=args.point_size,
            dpi=args.dpi,
            colour_by_annotation=False,
        )
    )
    outputs.append(write_source_data(obs, args.stage, output_dir))
    outputs.append(write_section_summary(obs, args.stage, output_dir))

    for path in outputs:
        logging.info("Wrote %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
