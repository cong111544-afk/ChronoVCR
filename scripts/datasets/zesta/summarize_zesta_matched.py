#!/usr/bin/env python3
"""Summarize matched ZESTA held-out evaluations at the fold level.

The biological unit in this experiment is the held-out developmental stage.
Random seeds are paired technical replicates nested within a stage; they are
never treated as independent biological observations.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


FOLDS = ("zf5", "zf10", "zf12", "zf18")
METHODS = ("baseline", "tc_stvcr")


@dataclass(frozen=True)
class MethodSpec:
    reported_name: str
    regularizer: str
    lambda_tc: float


@dataclass(frozen=True)
class MetricSpec:
    domain: str
    role: str
    lower_is_better: bool | None
    plain_language: str


METHOD_SPECS = {
    "baseline": MethodSpec("original_stVCR_bidirectional", "none", 0.0),
    "tc_stvcr": MethodSpec("ChronoVCR_bidirectional", "trajectory", 5.0),
}

METRIC_SPECS = {
    "gene_sliced_w1": MetricSpec(
        "transcriptome",
        "reported endpoint",
        True,
        "Average one-dimensional Wasserstein distance across gene-state projections.",
    ),
    "gene_rbf_mmd2": MetricSpec(
        "transcriptome",
        "sensitivity endpoint",
        True,
        "Kernel discrepancy between predicted and observed gene-state distributions.",
    ),
    "gene_centroid_rmse": MetricSpec(
        "transcriptome",
        "sensitivity endpoint",
        True,
        "Distance between the predicted and observed mean gene states.",
    ),
    "spatial_rigid_sliced_w1": MetricSpec(
        "space",
        "reported endpoint",
        True,
        "Spatial Wasserstein distance after translation and rotation, without scaling.",
    ),
    "spatial_rigid_chamfer": MetricSpec(
        "space",
        "sensitivity endpoint",
        True,
        "Symmetric nearest-neighbour distance after rigid alignment.",
    ),
    "spatial_rigid_sinkhorn_divergence_rmse": MetricSpec(
        "space",
        "sensitivity endpoint",
        True,
        "Debiased entropic transport discrepancy after rigid alignment.",
    ),
    "spatial_radial_w1": MetricSpec(
        "space",
        "sensitivity endpoint",
        True,
        "Wasserstein distance between radial tissue profiles.",
    ),
    "forward_predicted_relative_mass": MetricSpec(
        "mass",
        "diagnostic only",
        None,
        "Model-predicted forward relative mass; no direct biological truth is available.",
    ),
    "backward_predicted_relative_mass": MetricSpec(
        "mass",
        "diagnostic only",
        None,
        "Model-predicted backward relative mass; no direct biological truth is available.",
    ),
    "forward_count_ratio_proxy": MetricSpec(
        "mass",
        "diagnostic only",
        None,
        "Observed spot-count ratio used only as a rough forward mass proxy.",
    ),
    "backward_count_ratio_proxy": MetricSpec(
        "mass",
        "diagnostic only",
        None,
        "Observed spot-count ratio used only as a rough backward mass proxy.",
    ),
    "forward_mass_log_error_proxy": MetricSpec(
        "mass",
        "diagnostic only",
        True,
        "Absolute log difference from the forward spot-count proxy.",
    ),
    "backward_mass_log_error_proxy": MetricSpec(
        "mass",
        "diagnostic only",
        True,
        "Absolute log difference from the backward spot-count proxy.",
    ),
    "mean_mass_log_error_proxy": MetricSpec(
        "mass",
        "diagnostic only",
        True,
        "Mean forward/backward log error against spot-count proxies.",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate and aggregate matched baseline/ChronoVCR JSON evaluations. "
            "Seeds are nested within held-out developmental stages."
        )
    )
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/zesta/final_400ep_matched"),
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=(7, 42, 99, 123, 2026),
    )
    parser.add_argument("--expected-checkpoint-epoch", type=int, default=399)
    parser.add_argument("--bootstrap-replicates", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20260822)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def prepare_output(path: Path, force: bool) -> None:
    path.mkdir(parents=True, exist_ok=True)
    names = (
        "evaluation_manifest.tsv",
        "run_metrics.tsv",
        "fold_metrics.tsv",
        "paired_summary.tsv",
        "diagnostic_summary.tsv",
        "metric_catalog.tsv",
        "statistics.json",
    )
    existing = [path / name for name in names if (path / name).exists()]
    if existing and not force:
        raise FileExistsError(
            f"Output already exists in {path}; use --force to replace known tables."
        )
    if force:
        for item in existing:
            item.unlink()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_source(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def validate_evaluation_settings(
    evaluation: dict[str, object],
    path: Path,
) -> dict[str, object]:
    required = (
        "gene_projections",
        "spatial_projections",
        "gene_rbf_sigma2",
        "gene_rbf_sigma2_source",
        "spatial_reference_scale2",
        "sinkhorn_sample",
        "sinkhorn_reg_fraction",
        "evaluation_seed",
        "prediction_weights_used",
        "truth_weights",
        "spatial_alignment",
        "mass_metric_status",
    )
    missing = [name for name in required if name not in evaluation]
    if missing:
        raise KeyError(f"{path} is missing evaluation fields {missing}.")
    if evaluation["gene_rbf_sigma2_source"] != "held-out truth only":
        raise ValueError(f"Unexpected gene metric scale source in {path}.")
    if evaluation["prediction_weights_used"] is not True:
        raise ValueError(f"Prediction weights were not used in {path}.")
    if evaluation["truth_weights"] != "uniform":
        raise ValueError(f"Unexpected truth weights in {path}.")
    if evaluation["spatial_alignment"] != "translation + rotation only; no scaling":
        raise ValueError(f"Spatial scaling was changed in {path}.")
    return {name: evaluation[name] for name in required}


def read_runs(
    root: Path,
    seeds: list[int],
    expected_checkpoint_epoch: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    manifests: list[dict[str, object]] = []
    settings_by_fold: dict[str, dict[str, object]] = {}

    for fold in FOLDS:
        expected_counts: tuple[int, int] | None = None
        for method in METHODS:
            spec = METHOD_SPECS[method]
            for seed in seeds:
                path = root / fold / method / f"seed_{seed}" / "metrics.json"
                if not path.is_file():
                    raise FileNotFoundError(path)
                with path.open("r", encoding="utf-8") as handle:
                    payload = json.load(handle)

                if payload.get("schema_version") != 2:
                    raise ValueError(f"Unsupported schema in {path}.")
                if payload.get("target_stage") != fold:
                    raise ValueError(f"Target-stage mismatch in {path}.")
                if payload.get("method") != spec.reported_name:
                    raise ValueError(f"Method provenance mismatch in {path}.")
                if payload.get("regularizer") != spec.regularizer:
                    raise ValueError(f"Regularizer provenance mismatch in {path}.")
                if not np.isclose(float(payload.get("lambda_tc")), spec.lambda_tc):
                    raise ValueError(f"TC weight provenance mismatch in {path}.")
                if int(payload.get("checkpoint_epoch")) != expected_checkpoint_epoch:
                    raise ValueError(f"Checkpoint epoch mismatch in {path}.")

                counts = (int(payload["n_prediction"]), int(payload["n_truth"]))
                if min(counts) <= 0:
                    raise ValueError(f"Non-positive sample count in {path}.")
                if expected_counts is None:
                    expected_counts = counts
                elif counts != expected_counts:
                    raise ValueError(f"Prediction/truth counts differ within {fold}.")

                metrics = payload.get("metrics")
                if not isinstance(metrics, dict) or set(metrics) != set(METRIC_SPECS):
                    raise ValueError(f"Metric set differs in {path}.")
                values = np.asarray(list(metrics.values()), dtype=np.float64)
                if not np.isfinite(values).all():
                    raise ValueError(f"Non-finite metric in {path}.")

                settings = validate_evaluation_settings(payload.get("evaluation", {}), path)
                comparable = {
                    key: value
                    for key, value in settings.items()
                    if key not in {"gene_rbf_sigma2", "spatial_reference_scale2"}
                }
                fold_scales = {
                    "gene_rbf_sigma2": settings["gene_rbf_sigma2"],
                    "spatial_reference_scale2": settings["spatial_reference_scale2"],
                }
                fold_settings = {**comparable, **fold_scales}
                if fold not in settings_by_fold:
                    settings_by_fold[fold] = fold_settings
                elif settings_by_fold[fold] != fold_settings:
                    raise ValueError(f"Evaluation settings differ within {fold}: {path}.")

                source = relative_source(path, root)
                manifests.append(
                    {
                        "fold": fold,
                        "method": method,
                        "seed": seed,
                        "source_file": source,
                        "sha256": sha256(path),
                        "schema_version": 2,
                        "reported_method": spec.reported_name,
                        "regularizer": spec.regularizer,
                        "lambda_tc": spec.lambda_tc,
                        "checkpoint_epoch": expected_checkpoint_epoch,
                        "n_prediction": counts[0],
                        "n_truth": counts[1],
                    }
                )
                for metric, value in metrics.items():
                    metric_spec = METRIC_SPECS[metric]
                    rows.append(
                        {
                            "fold": fold,
                            "method": method,
                            "seed": seed,
                            "metric": metric,
                            "domain": metric_spec.domain,
                            "role": metric_spec.role,
                            "lower_is_better": metric_spec.lower_is_better,
                            "value": float(value),
                            "source_file": source,
                        }
                    )

    expected_files = len(FOLDS) * len(METHODS) * len(seeds)
    if len(manifests) != expected_files:
        raise RuntimeError(f"Expected {expected_files} evaluations, found {len(manifests)}.")
    return pd.DataFrame(rows), pd.DataFrame(manifests)


def exact_sign_flip_pvalue(effects: np.ndarray) -> float:
    """Two-sided exact paired randomization test over independent folds."""
    effects = np.asarray(effects, dtype=np.float64)
    if effects.ndim != 1 or effects.size == 0 or not np.isfinite(effects).all():
        raise ValueError("Effects must be a finite one-dimensional array.")
    observed = abs(float(effects.mean()))
    permuted = [
        abs(float(np.mean(effects * np.asarray(signs))))
        for signs in itertools.product((-1.0, 1.0), repeat=effects.size)
    ]
    return float(np.mean(np.asarray(permuted) >= observed - 1e-15))


def holm_adjust(pvalues: np.ndarray) -> np.ndarray:
    pvalues = np.asarray(pvalues, dtype=np.float64)
    order = np.argsort(pvalues)
    adjusted = np.empty_like(pvalues)
    running = 0.0
    count = pvalues.size
    for rank, index in enumerate(order):
        running = max(running, (count - rank) * float(pvalues[index]))
        adjusted[index] = min(running, 1.0)
    return adjusted


def hierarchical_bootstrap(
    metric_runs: pd.DataFrame,
    seeds: list[int],
    replicates: int,
    generator: np.random.Generator,
) -> np.ndarray:
    """Resample stages, then matched baseline/TC seed pairs within a stage."""
    paired_by_fold: list[np.ndarray] = []
    for fold in FOLDS:
        subset = metric_runs.loc[metric_runs["fold"] == fold]
        pivot = subset.pivot(index="seed", columns="method", values="value")
        pivot = pivot.loc[seeds, list(METHODS)]
        if pivot.isna().any().any():
            raise ValueError(f"Incomplete paired runs for {fold}.")
        paired_by_fold.append(pivot.to_numpy(dtype=np.float64))

    samples = np.empty(replicates, dtype=np.float64)
    n_folds = len(paired_by_fold)
    n_seeds = len(seeds)
    for replicate in range(replicates):
        selected_folds = generator.integers(0, n_folds, size=n_folds)
        fold_effects = []
        for fold_index in selected_folds:
            paired = paired_by_fold[int(fold_index)]
            selected_seeds = generator.integers(0, n_seeds, size=n_seeds)
            baseline, tc = paired[selected_seeds].mean(axis=0)
            fold_effects.append(100.0 * (baseline - tc) / baseline)
        samples[replicate] = float(np.mean(fold_effects))
    return samples


def summarize(
    runs: pd.DataFrame,
    seeds: list[int],
    replicates: int,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fold_table = (
        runs.groupby(
            ["fold", "method", "metric", "domain", "role"],
            as_index=False,
            dropna=False,
        )["value"]
        .agg(seed_mean="mean", seed_sd="std")
    )
    predictive = runs.loc[runs["role"] != "diagnostic only"].copy()
    predictive_fold = fold_table.loc[fold_table["role"] != "diagnostic only"]
    generator = np.random.default_rng(random_seed)
    rows: list[dict[str, object]] = []

    for metric in METRIC_SPECS:
        spec = METRIC_SPECS[metric]
        if spec.role == "diagnostic only":
            continue
        metric_fold = predictive_fold.loc[predictive_fold["metric"] == metric]
        pivot = metric_fold.pivot(index="fold", columns="method", values="seed_mean")
        pivot = pivot.loc[list(FOLDS), list(METHODS)]
        baseline = pivot["baseline"].to_numpy(dtype=np.float64)
        tc = pivot["tc_stvcr"].to_numpy(dtype=np.float64)
        relative = 100.0 * (baseline - tc) / baseline
        bootstrap = hierarchical_bootstrap(
            predictive.loc[predictive["metric"] == metric],
            seeds,
            replicates,
            generator,
        )
        rows.append(
            {
                "metric": metric,
                "domain": spec.domain,
                "role": spec.role,
                "n_independent_folds": len(FOLDS),
                "seeds_per_fold": len(seeds),
                "baseline_fold_mean": float(baseline.mean()),
                "tc_fold_mean": float(tc.mean()),
                "mean_improvement_percent": float(relative.mean()),
                "median_improvement_percent": float(np.median(relative)),
                "folds_improved": int(np.sum(relative > 0.0)),
                "min_fold_improvement_percent": float(relative.min()),
                "max_fold_improvement_percent": float(relative.max()),
                "hierarchical_bootstrap_ci_low": float(np.quantile(bootstrap, 0.025)),
                "hierarchical_bootstrap_ci_high": float(np.quantile(bootstrap, 0.975)),
                "exact_fold_sign_flip_p": exact_sign_flip_pvalue(relative),
            }
        )

    paired = pd.DataFrame(rows)
    paired["holm_adjusted_p"] = holm_adjust(
        paired["exact_fold_sign_flip_p"].to_numpy(dtype=np.float64)
    )
    diagnostics = fold_table.loc[fold_table["role"] == "diagnostic only"].copy()
    return fold_table, paired, diagnostics


def metric_catalog() -> pd.DataFrame:
    rows = []
    for metric, spec in METRIC_SPECS.items():
        rows.append(
            {
                "metric": metric,
                "domain": spec.domain,
                "role": spec.role,
                "lower_is_better": spec.lower_is_better,
                "plain_language": spec.plain_language,
            }
        )
    return pd.DataFrame(rows)


def atomic_json(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    if args.bootstrap_replicates <= 0:
        raise ValueError("--bootstrap-replicates must be positive.")
    seeds = list(dict.fromkeys(args.seeds))
    if len(seeds) < 2:
        raise ValueError("At least two matched seeds are required.")

    input_root = args.input_root.resolve()
    output_dir = args.output_dir.resolve()
    prepare_output(output_dir, args.force)
    runs, manifest = read_runs(
        input_root,
        seeds,
        args.expected_checkpoint_epoch,
    )
    fold_table, paired, diagnostics = summarize(
        runs,
        seeds,
        args.bootstrap_replicates,
        args.seed,
    )

    manifest.to_csv(output_dir / "evaluation_manifest.tsv", sep="\t", index=False)
    runs.to_csv(output_dir / "run_metrics.tsv", sep="\t", index=False)
    fold_table.to_csv(output_dir / "fold_metrics.tsv", sep="\t", index=False)
    paired.to_csv(output_dir / "paired_summary.tsv", sep="\t", index=False)
    diagnostics.to_csv(output_dir / "diagnostic_summary.tsv", sep="\t", index=False)
    metric_catalog().to_csv(output_dir / "metric_catalog.tsv", sep="\t", index=False)

    atomic_json(
        output_dir / "statistics.json",
        {
            "schema_version": 1,
            "input_layout": "fold/method/seed_<seed>/metrics.json",
            "evaluation_files_validated": int(len(manifest)),
            "primary_independent_unit": "held-out developmental stage",
            "technical_replicate": "matched random seed nested within stage",
            "folds": list(FOLDS),
            "methods": list(METHODS),
            "seeds": seeds,
            "expected_checkpoint_epoch": args.expected_checkpoint_epoch,
            "bootstrap_replicates": args.bootstrap_replicates,
            "multiplicity_adjustment": "Holm across seven predictive endpoints",
            "mass_metrics": "descriptive diagnostics only; no biological mass ground truth",
            "warning": (
                "With four independent folds, the smallest attainable two-sided "
                "exact sign-flip P value is 0.125. Fold effects and uncertainty "
                "intervals are more informative than thresholded significance."
            ),
        },
    )
    print(paired.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
