#!/usr/bin/env python3
"""Summarize leakage-free ZESTA interpolation benchmarks across held-out stages."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd


METHOD_PATHS = {
    "stVCR_unidirectional": "stvcr_baseline/seed_{seed}/evaluation/metrics.tsv",
    "snapshot_mixture": "snapshot_mixture/deterministic/evaluation/metrics.tsv",
    "stVCR_bidirectional": "stvcr_bidirectional/seed_{seed}/evaluation/metrics.tsv",
    "OT_barycentric": "ot_barycentric/seed_{seed}/evaluation/metrics.tsv",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate common-evaluator metrics across completed ZESTA LOTO "
            "interpolation folds. This program performs descriptive comparisons "
            "only; it does not treat spots as biological replicates."
        )
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("tc_results/zesta_loto"),
    )
    parser.add_argument(
        "--folds",
        nargs="+",
        default=("zf5", "zf10", "zf12"),
    )
    parser.add_argument("--seed", type=int, default=20260815)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("tc_results/zesta_loto/interpolation_summary"),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace known summary outputs in place; no backup is created.",
    )
    return parser.parse_args()


def prepare_output_directory(path: Path, force: bool) -> None:
    path.mkdir(parents=True, exist_ok=True)
    names = (
        "metrics_long.tsv",
        "fold_method_summary.tsv",
        "cross_fold_summary.tsv",
        "bidirectional_comparisons.tsv",
        "summary.json",
        "summary.log",
    )
    existing = [path / name for name in names if (path / name).exists()]
    if existing and not force:
        raise FileExistsError(f"Summary outputs exist in {path}; use --force.")
    if force:
        for item in existing:
            item.unlink()


def configure_logging(output_dir: Path) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=(
            logging.StreamHandler(),
            logging.FileHandler(output_dir / "summary.log", mode="w", encoding="utf-8"),
        ),
        force=True,
    )


def read_metrics(path: Path, fold: str, method: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {fold}/{method} metrics: {path}")
    table = pd.read_csv(path, sep="\t")
    required = {
        "domain",
        "metric",
        "lower_is_better",
        "source_persistence",
        "prediction",
        "improvement_vs_source_percent",
    }
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}.")
    if table["metric"].duplicated().any():
        raise ValueError(f"{path} contains duplicate metric names.")
    if table.shape[0] != 8:
        raise ValueError(f"Expected eight common metrics in {path}, found {table.shape[0]}.")
    if not table["lower_is_better"].astype(bool).all():
        raise ValueError(f"All current common metrics must be lower-is-better: {path}")
    numeric = table[
        ["source_persistence", "prediction", "improvement_vs_source_percent"]
    ].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError(f"Non-finite metric values in {path}.")
    return pd.DataFrame(
        {
            "fold": fold,
            "method": method,
            "domain": table["domain"].astype(str),
            "metric": table["metric"].astype(str),
            "source_persistence": table["source_persistence"].astype(float),
            "value": table["prediction"].astype(float),
            "improvement_vs_source_percent": table[
                "improvement_vs_source_percent"
            ].astype(float),
        }
    )


def validate_common_evaluator(long_table: pd.DataFrame) -> None:
    expected_metrics = None
    for (fold, method), group in long_table.groupby(["fold", "method"], sort=False):
        metrics = tuple(group["metric"])
        if expected_metrics is None:
            expected_metrics = metrics
        elif metrics != expected_metrics:
            raise ValueError(f"Metric order differs for {fold}/{method}.")

    for (fold, metric), group in long_table.groupby(["fold", "metric"]):
        source = group["source_persistence"].to_numpy(dtype=float)
        if not np.allclose(source, source[0], rtol=1e-9, atol=1e-10):
            raise ValueError(
                f"Source-persistence values differ across methods for {fold}/{metric}."
            )


def fold_method_summary(long_table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (fold, method), group in long_table.groupby(["fold", "method"], sort=False):
        gene = group.loc[group["domain"] == "gene", "improvement_vs_source_percent"]
        spatial = group.loc[
            group["domain"] == "spatial", "improvement_vs_source_percent"
        ]
        rows.append(
            {
                "fold": fold,
                "method": method,
                "metrics_improved_vs_source": int(
                    (group["improvement_vs_source_percent"] > 0).sum()
                ),
                "metrics_total": int(group.shape[0]),
                "mean_gene_improvement_vs_source_percent": float(gene.mean()),
                "mean_spatial_improvement_vs_source_percent": float(spatial.mean()),
                "gene_sliced_w1_improvement_vs_source_percent": float(
                    group.loc[
                        group["metric"] == "gene_sliced_w1",
                        "improvement_vs_source_percent",
                    ].iloc[0]
                ),
                "spatial_sliced_w1_improvement_vs_source_percent": float(
                    group.loc[
                        group["metric"] == "spatial_sliced_w1_normalized",
                        "improvement_vs_source_percent",
                    ].iloc[0]
                ),
            }
        )
    return pd.DataFrame(rows)


def cross_fold_summary(long_table: pd.DataFrame) -> pd.DataFrame:
    return (
        long_table.groupby(["method", "domain", "metric"], sort=False)
        .agg(
            n_folds=("fold", "nunique"),
            mean_value=("value", "mean"),
            mean_improvement_vs_source_percent=(
                "improvement_vs_source_percent",
                "mean",
            ),
            median_improvement_vs_source_percent=(
                "improvement_vs_source_percent",
                "median",
            ),
            folds_improved_vs_source=(
                "improvement_vs_source_percent",
                lambda values: int((values > 0).sum()),
            ),
        )
        .reset_index()
    )


def bidirectional_comparisons(long_table: pd.DataFrame) -> pd.DataFrame:
    indexed = long_table.set_index(["fold", "method", "metric"])
    rows = []
    for fold in long_table["fold"].drop_duplicates():
        for comparator in ("snapshot_mixture", "OT_barycentric"):
            metrics = long_table.loc[
                (long_table["fold"] == fold)
                & (long_table["method"] == "stVCR_bidirectional"),
                ["domain", "metric"],
            ]
            for row in metrics.itertuples(index=False):
                bidirectional = float(
                    indexed.loc[(fold, "stVCR_bidirectional", row.metric), "value"]
                )
                reference = float(indexed.loc[(fold, comparator, row.metric), "value"])
                rows.append(
                    {
                        "fold": fold,
                        "domain": row.domain,
                        "metric": row.metric,
                        "comparator": comparator,
                        "comparator_value": reference,
                        "stVCR_bidirectional_value": bidirectional,
                        "stVCR_bidirectional_improvement_percent": (
                            100.0 * (reference - bidirectional) / reference
                        ),
                    }
                )
    return pd.DataFrame(rows)


def json_ready(value):
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def main() -> int:
    args = parse_args()
    results_root = args.results_root.resolve()
    output_dir = args.output_dir.resolve()
    if not results_root.is_dir():
        raise FileNotFoundError(results_root)
    if len(set(args.folds)) != len(args.folds):
        raise ValueError("--folds contains duplicate stages.")
    prepare_output_directory(output_dir, args.force)
    configure_logging(output_dir)

    tables = []
    for fold in args.folds:
        fold_root = results_root / f"holdout_{fold}"
        for method, relative in METHOD_PATHS.items():
            path = fold_root / relative.format(seed=args.seed)
            logging.info("Reading %s / %s", fold, method)
            tables.append(read_metrics(path, fold, method))
    long_table = pd.concat(tables, ignore_index=True)
    validate_common_evaluator(long_table)

    fold_summary = fold_method_summary(long_table)
    across_folds = cross_fold_summary(long_table)
    comparisons = bidirectional_comparisons(long_table)
    long_table.to_csv(output_dir / "metrics_long.tsv", sep="\t", index=False)
    fold_summary.to_csv(
        output_dir / "fold_method_summary.tsv", sep="\t", index=False
    )
    across_folds.to_csv(
        output_dir / "cross_fold_summary.tsv", sep="\t", index=False
    )
    comparisons.to_csv(
        output_dir / "bidirectional_comparisons.tsv", sep="\t", index=False
    )

    gene_sw1 = comparisons.loc[
        (comparisons["comparator"] == "snapshot_mixture")
        & (comparisons["metric"] == "gene_sliced_w1")
    ]
    spatial_sw1 = comparisons.loc[
        (comparisons["comparator"] == "snapshot_mixture")
        & (comparisons["metric"] == "spatial_sliced_w1_normalized")
    ]
    summary = {
        "folds": list(args.folds),
        "methods": list(METHOD_PATHS),
        "n_common_metrics": 8,
        "descriptive_only": True,
        "spots_treated_as_biological_replicates": False,
        "biological_replication_claim_allowed": False,
        "bidirectional_vs_snapshot": {
            "gene_sliced_w1_by_fold_percent": dict(
                zip(
                    gene_sw1["fold"],
                    gene_sw1["stVCR_bidirectional_improvement_percent"],
                )
            ),
            "gene_sliced_w1_mean_percent": float(
                gene_sw1["stVCR_bidirectional_improvement_percent"].mean()
            ),
            "spatial_sliced_w1_by_fold_percent": dict(
                zip(
                    spatial_sw1["fold"],
                    spatial_sw1["stVCR_bidirectional_improvement_percent"],
                )
            ),
            "spatial_sliced_w1_mean_percent": float(
                spatial_sw1["stVCR_bidirectional_improvement_percent"].mean()
            ),
        },
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(json_ready(summary), handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    logging.info(
        "Summarized %d folds, %d methods and %d common metrics",
        len(args.folds), len(METHOD_PATHS), 8,
    )
    logging.info(
        "Bidirectional vs snapshot gene SW1: mean=%+.2f%%, folds=%s",
        summary["bidirectional_vs_snapshot"]["gene_sliced_w1_mean_percent"],
        summary["bidirectional_vs_snapshot"]["gene_sliced_w1_by_fold_percent"],
    )
    logging.info(
        "Bidirectional vs snapshot spatial SW1: mean=%+.2f%%, folds=%s",
        summary["bidirectional_vs_snapshot"]["spatial_sliced_w1_mean_percent"],
        summary["bidirectional_vs_snapshot"]["spatial_sliced_w1_by_fold_percent"],
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        logging.exception("ZESTA interpolation summary failed")
        raise
