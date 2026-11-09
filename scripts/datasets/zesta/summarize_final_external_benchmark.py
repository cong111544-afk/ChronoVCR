#!/usr/bin/env python3
"""Validate and summarize the final ZESTA moscot comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

FOLDS = ("zf5", "zf10", "zf12", "zf18")
METRICS = (
    "gene_sliced_w1",
    "gene_rbf_mmd2",
    "gene_centroid_rmse",
    "spatial_rigid_sliced_w1",
    "spatial_rigid_chamfer",
    "spatial_rigid_sinkhorn_divergence_rmse",
    "spatial_radial_w1",
)
METHODS = ("baseline", "tc_stvcr")
EVALUATION_FIELDS = (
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
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare fold-level original stVCR and ChronoVCR estimates with "
            "one deterministic moscot result per held-out ZESTA stage."
        )
    )
    parser.add_argument(
        "--neural-fold-metrics",
        type=Path,
        default=Path("results/zesta/final_400ep_matched/fold_metrics.tsv"),
    )
    parser.add_argument(
        "--neural-raw-root",
        type=Path,
        default=Path("results/zesta/final_400ep_matched/raw_metrics"),
    )
    parser.add_argument(
        "--moscot-root",
        type=Path,
        default=Path("results/zesta/external_moscot/raw"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/zesta/external_moscot"),
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return payload


def equal_setting(left: object, right: object) -> bool:
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return bool(np.isclose(float(left), float(right), rtol=1e-12, atol=1e-12))
    return left == right


def validate_shared_evaluator(
    fold: str,
    moscot: dict[str, object],
    neural: dict[str, object],
) -> None:
    moscot_settings = moscot.get("evaluation")
    neural_settings = neural.get("evaluation")
    if not isinstance(moscot_settings, dict) or not isinstance(neural_settings, dict):
        raise ValueError(f"{fold}: missing evaluator settings.")
    for field in EVALUATION_FIELDS:
        if field not in moscot_settings or field not in neural_settings:
            raise KeyError(f"{fold}: evaluator setting {field!r} is missing.")
        if not equal_setting(moscot_settings[field], neural_settings[field]):
            raise ValueError(f"{fold}: evaluator setting {field!r} differs by method.")


def load_moscot(
    fold: str,
    moscot_root: Path,
    neural_raw_root: Path,
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    metrics_path = moscot_root / fold / "metrics.json"
    summary_path = moscot_root / fold / "prediction_summary.json"
    metrics = load_json(metrics_path)
    summary = load_json(summary_path)
    neural_reference = load_json(
        neural_raw_root / fold / "baseline" / "seed_42" / "metrics.json"
    )

    if metrics.get("schema_version") != 2:
        raise ValueError(f"{fold}: unsupported moscot metric schema.")
    if metrics.get("target_stage") != fold:
        raise ValueError(f"{fold}: target-stage mismatch.")
    if metrics.get("method") != "moscot_spatiotemporal_barycentric":
        raise ValueError(f"{fold}: unexpected external method identity.")
    if metrics.get("checkpoint_epoch") != -1:
        raise ValueError(f"{fold}: non-neural method must use checkpoint_epoch=-1.")
    if summary.get("method") != metrics.get("method"):
        raise ValueError(f"{fold}: moscot summary/metric identity mismatch.")
    if summary.get("leakage") != {
        "test_expression_used": False,
        "test_spatial_coordinates_used": False,
        "test_distribution_used": False,
    }:
        raise ValueError(f"{fold}: moscot leakage audit failed.")

    solver = summary.get("moscot")
    if not isinstance(solver, dict) or not isinstance(solver.get("solve_kwargs"), dict):
        raise ValueError(f"{fold}: missing moscot solver provenance.")
    solve_kwargs = solver["solve_kwargs"]
    if int(solve_kwargs.get("rank", -1)) != 50:
        raise ValueError(f"{fold}: moscot rank is not 50.")
    if not np.isclose(float(solve_kwargs.get("epsilon", np.nan)), 0.0):
        raise ValueError(f"{fold}: moscot epsilon is not zero.")
    if solve_kwargs.get("device") != "cpu":
        raise ValueError(f"{fold}: moscot device differs from the frozen protocol.")

    values = metrics.get("metrics")
    if not isinstance(values, dict):
        raise ValueError(f"{fold}: metrics object is missing.")
    for metric in METRICS:
        value = float(values[metric])
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"{fold}: invalid {metric}={value}.")
    validate_shared_evaluator(fold, metrics, neural_reference)

    provenance = {
        "fold": fold,
        "metrics_file": metrics_path.relative_to(moscot_root).as_posix(),
        "metrics_sha256": sha256(metrics_path),
        "summary_file": summary_path.relative_to(moscot_root).as_posix(),
        "summary_sha256": sha256(summary_path),
        "moscot_version": solver.get("version"),
        "ott_jax_version": solver.get("ott_jax_version"),
        "solve_elapsed_seconds": solver.get("solve_elapsed_seconds"),
        "coupling_total_mass": solver.get("coupling_total_mass"),
    }
    return metrics, summary, provenance


def read_neural(path: Path) -> pd.DataFrame:
    table = pd.read_csv(path, sep="\t")
    required = {"fold", "method", "metric", "seed_mean", "seed_sd"}
    missing = required.difference(table.columns)
    if missing:
        raise KeyError(f"{path} is missing columns {sorted(missing)}.")
    subset = table.loc[
        table["fold"].isin(FOLDS)
        & table["method"].isin(METHODS)
        & table["metric"].isin(METRICS)
    ].copy()
    expected = len(FOLDS) * len(METHODS) * len(METRICS)
    if len(subset) != expected:
        raise ValueError(f"Expected {expected} neural fold rows, found {len(subset)}.")
    if subset.duplicated(["fold", "method", "metric"]).any():
        raise ValueError("Neural fold table contains duplicate method/metric rows.")
    return subset


def improvement(reference: float, candidate: float) -> float:
    if reference <= 0.0:
        raise ValueError("Reference distance must be positive.")
    return 100.0 * (reference - candidate) / reference


def build_tables(
    neural: pd.DataFrame,
    moscot_metrics: dict[str, dict[str, object]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    for fold in FOLDS:
        for metric in METRICS:
            values: dict[str, tuple[float, float]] = {}
            for method in METHODS:
                row = neural.loc[
                    (neural["fold"] == fold)
                    & (neural["method"] == method)
                    & (neural["metric"] == metric)
                ].iloc[0]
                values[method] = (float(row.seed_mean), float(row.seed_sd))
            baseline, baseline_sd = values["baseline"]
            tc, tc_sd = values["tc_stvcr"]
            moscot = float(moscot_metrics[fold]["metrics"][metric])
            rows.append(
                {
                    "fold": fold,
                    "metric": metric,
                    "original_stVCR_mean": baseline,
                    "original_stVCR_seed_sd": baseline_sd,
                    "ChronoVCR_mean": tc,
                    "ChronoVCR_seed_sd": tc_sd,
                    "moscot_deterministic": moscot,
                    "TC_vs_original_pct": improvement(baseline, tc),
                    "TC_vs_moscot_pct": improvement(moscot, tc),
                    "original_vs_moscot_pct": improvement(moscot, baseline),
                    "best_method": min(
                        (
                            ("original_stVCR", baseline),
                            ("ChronoVCR", tc),
                            ("moscot", moscot),
                        ),
                        key=lambda item: item[1],
                    )[0],
                }
            )
    by_fold = pd.DataFrame(rows)
    macro_rows = []
    for metric in METRICS:
        subset = by_fold.loc[by_fold["metric"] == metric]
        tc_parent = subset["TC_vs_original_pct"].to_numpy(dtype=np.float64)
        tc_external = subset["TC_vs_moscot_pct"].to_numpy(dtype=np.float64)
        parent_external = subset["original_vs_moscot_pct"].to_numpy(dtype=np.float64)
        macro_rows.append(
            {
                "metric": metric,
                "TC_vs_original_macro_pct": float(tc_parent.mean()),
                "TC_better_original_folds": int(np.sum(tc_parent > 0.0)),
                "TC_vs_moscot_macro_pct": float(tc_external.mean()),
                "TC_vs_moscot_median_pct": float(np.median(tc_external)),
                "TC_better_moscot_folds": int(np.sum(tc_external > 0.0)),
                "original_vs_moscot_macro_pct": float(parent_external.mean()),
                "original_better_moscot_folds": int(np.sum(parent_external > 0.0)),
            }
        )
    return by_fold, pd.DataFrame(macro_rows)


def atomic_table(table: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    table.to_csv(temporary, sep="\t", index=False)
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    neural_path = args.neural_fold_metrics.resolve()
    neural_raw_root = args.neural_raw_root.resolve()
    moscot_root = args.moscot_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = (
        output_dir / "comparison_by_fold.tsv",
        output_dir / "macro_summary.tsv",
        output_dir / "external_manifest.tsv",
    )
    if not args.force and any(path.exists() for path in outputs):
        raise FileExistsError(f"Outputs already exist in {output_dir}; use --force.")

    neural = read_neural(neural_path)
    moscot_metrics: dict[str, dict[str, object]] = {}
    provenance = []
    for fold in FOLDS:
        metrics, _, manifest_row = load_moscot(fold, moscot_root, neural_raw_root)
        moscot_metrics[fold] = metrics
        provenance.append(manifest_row)
    by_fold, macro = build_tables(neural, moscot_metrics)
    atomic_table(by_fold, outputs[0])
    atomic_table(macro, outputs[1])
    atomic_table(pd.DataFrame(provenance), outputs[2])
    print(macro.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
