#!/usr/bin/env python3
"""Validate and summarize the two-fold GSE219120 held-out experiment."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

FOLDS = ("W08", "W09")
METHODS = {
    "original_stvcr": ("original_stVCR_bidirectional", "none", 0.0),
    "tc_stvcr": ("ChronoVCR_bidirectional", "trajectory", 5.0),
}
METRICS = (
    "gene_sliced_w1",
    "gene_rbf_mmd2",
    "gene_centroid_rmse",
    "spatial_rigid_sliced_w1",
    "spatial_rigid_chamfer",
    "spatial_rigid_sinkhorn_divergence_rmse",
    "spatial_radial_w1",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate matched original-stVCR/ChronoVCR evaluations while "
            "treating held-out gestational week, not seed, as the unit."
        )
    )
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/spinal/gse219120_formal"),
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=(7, 42, 99, 123, 2026),
    )
    parser.add_argument("--checkpoint-epoch", type=int, default=399)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def exact_sign_flip_pvalue(effects: np.ndarray) -> float:
    effects = np.asarray(effects, dtype=np.float64)
    observed = abs(float(effects.mean()))
    values = [
        abs(float(np.mean(effects * np.asarray(signs))))
        for signs in itertools.product((-1.0, 1.0), repeat=effects.size)
    ]
    return float(np.mean(np.asarray(values) >= observed - 1e-15))


def read_runs(
    root: Path,
    seeds: list[int],
    checkpoint_epoch: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    manifest: list[dict[str, object]] = []
    settings_by_fold: dict[str, dict[str, object]] = {}

    for fold in FOLDS:
        expected_counts: tuple[int, int] | None = None
        for method_dir, identity in METHODS.items():
            method_name, regularizer, lambda_tc = identity
            for seed in seeds:
                path = (
                    root
                    / f"holdout_{fold}"
                    / method_dir
                    / f"seed_{seed}"
                    / "evaluation.json"
                )
                if not path.is_file():
                    raise FileNotFoundError(path)
                with path.open("r", encoding="utf-8") as handle:
                    payload = json.load(handle)
                if payload.get("schema_version") != 2:
                    raise ValueError(f"Unsupported schema in {path}.")
                if payload.get("target_stage") != fold:
                    raise ValueError(f"Target-stage mismatch in {path}.")
                if payload.get("method") != method_name:
                    raise ValueError(f"Method identity mismatch in {path}.")
                if payload.get("regularizer") != regularizer:
                    raise ValueError(f"Regularizer identity mismatch in {path}.")
                if not np.isclose(float(payload.get("lambda_tc")), lambda_tc):
                    raise ValueError(f"TC weight mismatch in {path}.")
                if int(payload.get("checkpoint_epoch")) != checkpoint_epoch:
                    raise ValueError(f"Checkpoint mismatch in {path}.")

                counts = (int(payload["n_prediction"]), int(payload["n_truth"]))
                if expected_counts is None:
                    expected_counts = counts
                elif counts != expected_counts:
                    raise ValueError(f"Prediction/truth counts differ within {fold}.")
                metrics = payload.get("metrics")
                if not isinstance(metrics, dict):
                    raise ValueError(f"Metrics are missing in {path}.")
                for metric in METRICS:
                    value = float(metrics[metric])
                    if not np.isfinite(value) or value < 0.0:
                        raise ValueError(f"Invalid {metric} in {path}.")
                    rows.append(
                        {
                            "fold": fold,
                            "method": method_dir,
                            "seed": seed,
                            "metric": metric,
                            "value": value,
                        }
                    )

                evaluation = payload.get("evaluation")
                if not isinstance(evaluation, dict):
                    raise ValueError(f"Evaluation settings are missing in {path}.")
                settings = {
                    key: evaluation.get(key)
                    for key in (
                        "gene_projections",
                        "spatial_projections",
                        "gene_rbf_sigma2",
                        "spatial_reference_scale2",
                        "sinkhorn_sample",
                        "sinkhorn_reg_fraction",
                        "evaluation_seed",
                        "prediction_weights_used",
                        "truth_weights",
                        "spatial_alignment",
                    )
                }
                if fold not in settings_by_fold:
                    settings_by_fold[fold] = settings
                elif settings_by_fold[fold] != settings:
                    raise ValueError(f"Evaluator settings differ within {fold}.")
                relative = path.relative_to(root).as_posix()
                manifest.append(
                    {
                        "fold": fold,
                        "method": method_dir,
                        "seed": seed,
                        "source_file": relative,
                        "sha256": sha256(path),
                        "checkpoint_epoch": checkpoint_epoch,
                        "n_prediction": counts[0],
                        "n_truth": counts[1],
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(manifest)


def summarize(
    runs: pd.DataFrame,
    seeds: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fold_rows: list[dict[str, object]] = []
    paired_rows: list[dict[str, object]] = []
    for fold in FOLDS:
        for metric in METRICS:
            subset = runs.loc[(runs["fold"] == fold) & (runs["metric"] == metric)]
            pivot = subset.pivot(index="seed", columns="method", values="value")
            pivot = pivot.loc[seeds, list(METHODS)]
            baseline = pivot["original_stvcr"].to_numpy(dtype=np.float64)
            tc = pivot["tc_stvcr"].to_numpy(dtype=np.float64)
            effects = 100.0 * (baseline - tc) / baseline
            fold_rows.append(
                {
                    "fold": fold,
                    "metric": metric,
                    "n_seeds": len(seeds),
                    "original_mean": float(baseline.mean()),
                    "original_seed_sd": float(baseline.std(ddof=1)),
                    "tc_mean": float(tc.mean()),
                    "tc_seed_sd": float(tc.std(ddof=1)),
                    "mean_tc_improvement_pct": float(effects.mean()),
                    "tc_better_seeds": int(np.sum(effects > 0.0)),
                }
            )
            for seed, original, candidate, effect in zip(seeds, baseline, tc, effects):
                paired_rows.append(
                    {
                        "fold": fold,
                        "seed": seed,
                        "metric": metric,
                        "original": original,
                        "tc": candidate,
                        "tc_improvement_pct": effect,
                    }
                )
    fold_table = pd.DataFrame(fold_rows)
    cross_rows = []
    for metric in METRICS:
        effects = fold_table.loc[
            fold_table["metric"] == metric,
            "mean_tc_improvement_pct",
        ].to_numpy(dtype=np.float64)
        cross_rows.append(
            {
                "metric": metric,
                "n_independent_folds": len(FOLDS),
                "mean_fold_improvement_pct": float(effects.mean()),
                "min_fold_improvement_pct": float(effects.min()),
                "max_fold_improvement_pct": float(effects.max()),
                "folds_improved": int(np.sum(effects > 0.0)),
                "exact_two_sided_sign_flip_p": exact_sign_flip_pvalue(effects),
            }
        )
    return pd.DataFrame(paired_rows), fold_table, pd.DataFrame(cross_rows)


def atomic_table(table: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    table.to_csv(temporary, sep="\t", index=False)
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    seeds = list(dict.fromkeys(args.seeds))
    if len(seeds) < 2:
        raise ValueError("At least two matched seeds are required.")
    input_root = args.input_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = (
        output_dir / "evaluation_manifest.tsv",
        output_dir / "run_metrics.tsv",
        output_dir / "paired_seed_metrics.tsv",
        output_dir / "fold_summary.tsv",
        output_dir / "cross_fold_summary.tsv",
    )
    if not args.force and any(path.exists() for path in outputs):
        raise FileExistsError(f"Outputs already exist in {output_dir}; use --force.")
    runs, manifest = read_runs(input_root, seeds, args.checkpoint_epoch)
    paired, fold_table, cross = summarize(runs, seeds)
    atomic_table(manifest, outputs[0])
    atomic_table(runs, outputs[1])
    atomic_table(paired, outputs[2])
    atomic_table(fold_table, outputs[3])
    atomic_table(cross, outputs[4])
    print(cross.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
