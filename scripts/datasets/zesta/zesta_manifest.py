#!/usr/bin/env python3
"""Build a reproducible manifest for the six processed ZESTA datasets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import anndata as ad


STAGES = (
    ("zf3", 3.3),
    ("zf5", 5.25),
    ("zf10", 10.0),
    ("zf12", 12.0),
    ("zf18", 18.0),
    ("zf24", 24.0),
)

TIME_COLUMNS = (
    "time",
    "time_point",
    "timepoint",
    "stage",
    "age",
    "hpf",
)

SAMPLE_COLUMNS = (
    "embryo_id",
    "embryo",
    "section_id",
    "section",
    "slice_id",
    "slice",
    "sample_id",
    "sample",
)

MANIFEST_FIELDS = (
    "stage",
    "biological_time_hpf",
    "internal_time_column",
    "internal_time_labels",
    "section_column",
    "n_sections",
    "n_obs",
    "n_vars",
    "file_size_bytes",
    "sha256",
    "counts_layer_present",
    "obs_names_unique",
    "var_names_unique",
    "nCount_RNA_max_abs_difference",
    "nFeature_RNA_max_abs_difference",
    "X_log1p_10000_max_abs_difference",
    "file",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize the six per-time-point ZESTA H5AD files and "
            "record their shared gene universe."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/ZESTA"),
        help="Directory containing zf*_stereoseq.h5ad files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/ZESTA/qc_summary"),
        help="Directory for manifest and gene-overlap tables.",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Build a development manifest from the files currently present.",
    )
    parser.add_argument(
        "--skip-sha256",
        action="store_true",
        help="Skip file hashing during a development check.",
    )
    return parser.parse_args()


def select_column(columns, priorities: tuple[str, ...]) -> str | None:
    column_set = set(columns)
    return next((name for name in priorities if name in column_set), None)


def sorted_labels(values) -> list[str]:
    return sorted({str(value) for value in values if str(value) != "nan"})


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def read_qc(data_dir: Path, stage: str) -> dict:
    path = data_dir / f"qc_{stage}" / "zesta_qc.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing QC report: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def inspect_stage(
    data_dir: Path,
    stage: str,
    biological_time_hpf: float,
    calculate_sha256: bool,
) -> tuple[dict, set[str]]:
    path = data_dir / f"{stage}_stereoseq.h5ad"
    if not path.is_file():
        raise FileNotFoundError(f"Missing ZESTA file: {path}")

    qc = read_qc(data_dir, stage)
    validation = qc.get("count_validation", {})
    adata = ad.read_h5ad(path, backed="r")
    try:
        time_column = select_column(adata.obs.columns, TIME_COLUMNS)
        section_column = select_column(adata.obs.columns, SAMPLE_COLUMNS)
        if time_column is None:
            raise ValueError(f"No time column found in {path.name}")
        if section_column is None:
            raise ValueError(f"No section column found in {path.name}")

        time_labels = sorted_labels(adata.obs[time_column])
        section_labels = sorted_labels(adata.obs[section_column])
        if len(time_labels) != 1:
            raise ValueError(
                f"Expected one internal time label in {path.name}; "
                f"found {time_labels}"
            )

        genes = set(map(str, adata.var_names))
        record = {
            "stage": stage,
            "biological_time_hpf": biological_time_hpf,
            "internal_time_column": time_column,
            "internal_time_labels": ";".join(time_labels),
            "section_column": section_column,
            "n_sections": len(section_labels),
            "n_obs": int(adata.n_obs),
            "n_vars": int(adata.n_vars),
            "file_size_bytes": path.stat().st_size,
            "sha256": (
                sha256_file(path) if calculate_sha256 else "not_calculated"
            ),
            "counts_layer_present": "counts" in adata.layers,
            "obs_names_unique": bool(adata.obs_names.is_unique),
            "var_names_unique": bool(adata.var_names.is_unique),
            "nCount_RNA_max_abs_difference": validation.get(
                "nCount_RNA_max_abs_difference"
            ),
            "nFeature_RNA_max_abs_difference": validation.get(
                "nFeature_RNA_max_abs_difference"
            ),
            "X_log1p_10000_max_abs_difference": validation.get(
                "X_log1p_10000_max_abs_difference"
            ),
            "file": str(path.resolve()),
        }
    finally:
        adata.file.close()

    if not record["counts_layer_present"]:
        raise ValueError(f"counts layer is absent from {path.name}")
    if not record["obs_names_unique"] or not record["var_names_unique"]:
        raise ValueError(f"Non-unique observation or gene names in {path.name}")

    return record, genes


def write_tsv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    available = []
    missing = []
    for stage, time_hpf in STAGES:
        path = data_dir / f"{stage}_stereoseq.h5ad"
        if path.is_file():
            available.append((stage, time_hpf))
        else:
            missing.append(path.name)

    if missing and not args.allow_incomplete:
        print(
            "Missing required ZESTA files: " + ", ".join(missing),
            file=sys.stderr,
        )
        return 2

    records: list[dict] = []
    genes_by_stage: dict[str, set[str]] = {}
    for stage, time_hpf in available:
        record, genes = inspect_stage(
            data_dir=data_dir,
            stage=stage,
            biological_time_hpf=time_hpf,
            calculate_sha256=not args.skip_sha256,
        )
        records.append(record)
        genes_by_stage[stage] = genes

    common_genes = set.intersection(*genes_by_stage.values())
    manifest_path = output_dir / "zesta_dataset_manifest.tsv"
    write_tsv(manifest_path, records, MANIFEST_FIELDS)

    overlap_rows = []
    stage_names = list(genes_by_stage)
    for left_index, left in enumerate(stage_names):
        for right in stage_names[left_index + 1 :]:
            intersection = genes_by_stage[left] & genes_by_stage[right]
            union = genes_by_stage[left] | genes_by_stage[right]
            overlap_rows.append(
                {
                    "stage_1": left,
                    "stage_2": right,
                    "n_genes_stage_1": len(genes_by_stage[left]),
                    "n_genes_stage_2": len(genes_by_stage[right]),
                    "n_intersection": len(intersection),
                    "jaccard": len(intersection) / len(union),
                }
            )

    write_tsv(
        output_dir / "zesta_gene_overlap.tsv",
        overlap_rows,
        (
            "stage_1",
            "stage_2",
            "n_genes_stage_1",
            "n_genes_stage_2",
            "n_intersection",
            "jaccard",
        ),
    )

    with (output_dir / "zesta_common_genes.txt").open(
        "w", encoding="utf-8"
    ) as handle:
        for gene in sorted(common_genes):
            handle.write(f"{gene}\n")

    summary = {
        "status": "complete" if not missing else "incomplete",
        "stages_present": stage_names,
        "missing_files": missing,
        "n_files": len(records),
        "total_observations": sum(row["n_obs"] for row in records),
        "total_serial_sections": sum(row["n_sections"] for row in records),
        "reference_section_count": 91,
        "section_count_matches_reference": (
            not missing
            and sum(row["n_sections"] for row in records) == 91
        ),
        "n_common_genes": len(common_genes),
        "biological_time_hpf": {
            stage: time_hpf for stage, time_hpf in STAGES
        },
        "time_note": (
            "Use biological_time_hpf for modeling. Internal labels 3hpf "
            "and 5hpf are rounded dataset labels for 3.3 and 5.25 hpf."
        ),
        "replication_note": (
            "Sections are serial sections nested within one embryo at each "
            "stage and are not independent biological replicates."
        ),
        "combined_file_note": (
            "spatial_sixtime_slice_stereoseq.h5ad contains one representative "
            "section per stage and is reserved for smoke testing."
        ),
    }
    with (output_dir / "zesta_manifest.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(f"Manifest: {manifest_path}")
    print(f"Files: {summary['n_files']}")
    print(f"Observations: {summary['total_observations']}")
    print(f"Serial sections: {summary['total_serial_sections']}")
    print(f"Common genes: {summary['n_common_genes']}")
    if missing:
        print("Development manifest; missing: " + ", ".join(missing))
    elif not summary["section_count_matches_reference"]:
        print(
            "WARNING: processed section count differs from the reference count "
            "of 91.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
