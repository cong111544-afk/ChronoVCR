#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_GAP_ROWS = 32
EXPECTED_EXTREME_GAPS = 3
EXPECTED_UNIQUE_EXCLUSIONS = 5

EXPECTED_EXCLUSIONS = {
    ("10DPI_1.h5ad", "CELL.91013"),
    ("10DPI_1.h5ad", "CELL.95213"),
    ("20DPI_2.h5ad", "CELL.20800"),
    ("20DPI_2.h5ad", "CELL.2822"),
    ("20DPI_2.h5ad", "CELL.21076"),
}

FOLDS = (
    {
        "fold": "holdout_5DPI",
        "previous_stage": "2DPI",
        "target_stage": "5DPI",
        "future_stage": "10DPI",
        "previous_time": 2.0,
        "target_time": 5.0,
        "future_time": 10.0,
    },
    {
        "fold": "holdout_10DPI",
        "previous_stage": "5DPI",
        "target_stage": "10DPI",
        "future_stage": "15DPI",
        "previous_time": 5.0,
        "target_time": 10.0,
        "future_time": 15.0,
    },
    {
        "fold": "holdout_15DPI",
        "previous_stage": "10DPI",
        "target_stage": "15DPI",
        "future_stage": "20DPI",
        "previous_time": 10.0,
        "target_time": 15.0,
        "future_time": 20.0,
    },
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Freeze ARTISTA formal QC and LOTO protocol."
    )

    parser.add_argument(
        "--qc-dir",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
    )

    return parser.parse_args()


def as_bool(series):
    if series.dtype == bool:
        return series

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map(
            {
                "true": True,
                "false": False,
            }
        )
    )


def aggregate_exclusions(
    points: pd.DataFrame,
    gaps: pd.DataFrame,
):
    points = points.copy()

    keys = [
        "file",
        "obs_name",
    ]

    axes = (
        points.groupby(
            keys,
            sort=True,
        )["axis"]
        .apply(lambda values: ";".join(sorted(set(values.astype(str)))))
        .rename("candidate_axes")
    )

    deduplicated = (
        points.sort_values(keys + ["axis"])
        .drop_duplicates(
            subset=keys,
            keep="first",
        )
        .set_index(keys)
    )

    deduplicated["candidate_axes"] = axes

    deduplicated = deduplicated.reset_index()

    nn_map = gaps.groupby("file")["nn_median"].first().to_dict()

    deduplicated["nearest_distance_over_nn"] = [
        float(distance) / float(nn_map[file_name])
        for file_name, distance in zip(
            deduplicated["file"],
            deduplicated["distance_to_nearest_point"],
        )
    ]

    deduplicated["qc_keep"] = False

    deduplicated["exclusion_reason"] = "frozen_extreme_spatial_tail"

    return deduplicated


def build_fold_table():
    rows = []

    for specification in FOLDS:
        row = dict(specification)

        alpha = (row["target_time"] - row["previous_time"]) / (
            row["future_time"] - row["previous_time"]
        )

        row["alpha"] = float(alpha)

        row["forward_fraction"] = float(1.0 - alpha)

        row["backward_fraction"] = float(alpha)

        row["protocol_status"] = "FROZEN"

        rows.append(row)

    return pd.DataFrame(rows)


def main():
    args = parse_args()

    qc_dir = args.qc_dir.resolve()

    output_dir = args.output_dir.resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    gap_path = qc_dir / "artista_extreme_gap_audit.tsv"

    point_path = qc_dir / "artista_extreme_point_details.tsv"

    gaps = pd.read_csv(
        gap_path,
        sep="\t",
    )

    points = pd.read_csv(
        point_path,
        sep="\t",
    )

    if len(gaps) != EXPECTED_GAP_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_GAP_ROWS} " f"axis-audit rows; found {len(gaps)}."
        )

    gaps["extreme_candidate"] = as_bool(gaps["extreme_candidate"])

    candidate_gaps = gaps.loc[gaps["extreme_candidate"]].copy()

    if len(candidate_gaps) != EXPECTED_EXTREME_GAPS:
        raise RuntimeError(
            f"Expected {EXPECTED_EXTREME_GAPS} "
            "extreme axis gaps; "
            f"found {len(candidate_gaps)}."
        )

    contract_ok = (
        (candidate_gaps["gap_over_nn"] >= 20.0)
        & (candidate_gaps["tail_n"] <= 10)
        & (candidate_gaps["tail_fraction"] <= 0.001)
    )

    if not bool(contract_ok.all()):
        raise RuntimeError(
            "At least one candidate does not " "satisfy the frozen QC rule."
        )

    exclusions = aggregate_exclusions(
        points,
        gaps,
    )

    observed = set(
        zip(
            exclusions["file"],
            exclusions["obs_name"],
        )
    )

    if len(observed) != EXPECTED_UNIQUE_EXCLUSIONS:
        raise RuntimeError(
            f"Expected {EXPECTED_UNIQUE_EXCLUSIONS} "
            "unique excluded observations; "
            f"found {len(observed)}."
        )

    if observed != EXPECTED_EXCLUSIONS:
        missing = sorted(EXPECTED_EXCLUSIONS - observed)

        unexpected = sorted(observed - EXPECTED_EXCLUSIONS)

        raise RuntimeError(
            "Frozen exclusion identity mismatch. "
            f"Missing={missing}; "
            f"unexpected={unexpected}"
        )

    fold_table = build_fold_table()

    exclusion_path = output_dir / "artista_frozen_spatial_qc_exclusions.tsv"

    fold_path = output_dir / "artista_frozen_loto_protocol.tsv"

    protocol_path = output_dir / "artista_formal_protocol.json"

    exclusion_columns = [
        "file",
        "stage",
        "obs_name",
        "obs_index",
        "candidate_axes",
        "x",
        "y",
        "distance_to_nearest_point",
        "distance_to_nearest_core",
        "nearest_distance_over_nn",
        "total_counts",
        "detected_genes",
        "Batch",
        "inj_uninj",
        "D_V",
        "inj_M_L",
        "Annotation",
        "qc_keep",
        "exclusion_reason",
    ]

    exclusions[exclusion_columns].to_csv(
        exclusion_path,
        sep="\t",
        index=False,
    )

    fold_table.to_csv(
        fold_path,
        sep="\t",
        index=False,
    )

    protocol = {
        "dataset": "ARTISTA",
        "analysis_role": ("parent_benchmark_incremental_validation"),
        "formal_stages": [
            "2DPI",
            "5DPI",
            "10DPI",
            "15DPI",
            "20DPI",
        ],
        "heldout_stages": [
            "5DPI",
            "10DPI",
            "15DPI",
        ],
        "expression_source": "layers/counts",
        "source_h5ad_policy": ("read_only"),
        "spatial_qc": {
            "rule": (
                "axis_gap_over_median_nn >= 20 "
                "AND tail_n <= 10 "
                "AND tail_fraction <= 0.001"
            ),
            "unique_excluded_observations": int(len(exclusions)),
            "source_files_modified": False,
        },
        "preprocessing_policy": {
            "gene_alignment": "intersection_by_gene_identifier",
            "hvg": "train_only",
            "n_hvg": 2000,
            "pca": "train_only",
            "n_pca": 40,
            "spatial_centering": "section_wise",
            "spatial_scaling": "single_train_fitted_isotropic_scale",
            "reflection": False,
        },
        "model_policy": {
            "original_stvcr": "frozen_parent_baseline",
            "tc_stvcr": "frozen_existing_TC_protocol",
            "hyperparameter_retuning_on_ARTISTA": False,
        },
        "loto_folds": fold_table.to_dict(orient="records"),
    }

    with protocol_path.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            protocol,
            handle,
            indent=2,
        )

        handle.write("\n")

    total_obs_reference = 150228

    exclusion_fraction = len(exclusions) / total_obs_reference

    print("=" * 100)
    print("ARTISTA FORMAL PROTOCOL FREEZE")
    print("=" * 100)

    print(f"AXIS_AUDIT_ROWS={len(gaps)}")

    print(f"EXTREME_AXIS_GAPS={len(candidate_gaps)}")

    print(f"UNIQUE_QC_EXCLUSIONS={len(exclusions)}")

    print("EXCLUSION_FRACTION_OF_150228=" f"{exclusion_fraction:.10f}")

    print("EXCLUSION_PERCENT_OF_150228=" f"{100.0 * exclusion_fraction:.6f}%")

    print()
    print("FROZEN EXCLUSIONS")

    print(
        exclusions[
            [
                "file",
                "obs_name",
                "candidate_axes",
                "distance_to_nearest_point",
                "nearest_distance_over_nn",
                "Annotation",
            ]
        ].to_string(
            index=False,
        )
    )

    print()
    print("FROZEN LOTO FOLDS")

    print(
        fold_table.to_string(
            index=False,
        )
    )

    print()
    print("=" * 100)
    print("FORMAL CONTRACT")
    print("=" * 100)

    print("Source H5AD files remain unchanged.")

    print(
        "Five unique observations are excluded "
        "only through the frozen spatial-topology rule."
    )

    print(
        "Expression values and cell annotations were "
        "not used to define the exclusion rule."
    )

    print(
        "HVG, PCA, gene scaling, and spatial scaling "
        "remain train-only within each LOTO fold."
    )

    print(
        "No ARTISTA Original-vs-TC result has been "
        "used to choose QC or LOTO parameters."
    )

    print(
        "No ARTISTA-specific TC hyperparameter tuning "
        "is permitted after this freeze."
    )

    print()
    print(f"EXCLUSION_MANIFEST={exclusion_path}")

    print(f"LOTO_PROTOCOL={fold_path}")

    print(f"FORMAL_PROTOCOL={protocol_path}")

    print()
    print("ARTISTA_FORMAL_PROTOCOL_FREEZE_STATUS=PASS")


if __name__ == "__main__":
    main()
