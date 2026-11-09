#!/usr/bin/env python3
"""Summarize paired ARTISTA LOTO runs at the held-out-stage level."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

FOLDS = ("5DPI", "10DPI", "15DPI")
METHODS = ("original_stvcr", "tc_stvcr")
SEEDS = (7, 42, 99, 123, 2026)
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
    repo = Path(__file__).resolve().parents[2]
    default_dir = repo / "experiments" / "artista_external_validation" / "evaluation"
    parser = argparse.ArgumentParser(
        description=(
            "Compute fold-level ARTISTA effects. Held-out stages are independent "
            "units; random seeds remain nested computational replicates."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=default_dir / "ARTISTA_FORMAL_HELDOUT_METRICS.tsv",
    )
    parser.add_argument(
        "--fold-effects",
        type=Path,
        default=default_dir / "ARTISTA_FORMAL_FOLD_LEVEL_EFFECTS.tsv",
    )
    parser.add_argument(
        "--statistics",
        type=Path,
        default=default_dir / "ARTISTA_FORMAL_FOLD_LEVEL_STATISTICS.tsv",
    )
    return parser.parse_args()


def exact_one_sided_sign_p(improved: int, total: int) -> float:
    """Return P[X >= improved] for X ~ Binomial(total, 0.5)."""
    return sum(math.comb(total, k) for k in range(improved, total + 1)) / 2**total


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    ranked = p_values[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result = np.empty_like(adjusted)
    result[order] = np.clip(adjusted, 0.0, 1.0)
    return result


def validate_input(frame: pd.DataFrame) -> None:
    required = {"fold", "method", "seed", "n_prediction", "n_truth", *METRICS}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")

    expected = {
        (fold, method, seed) for fold in FOLDS for method in METHODS for seed in SEEDS
    }
    observed = set(frame[["fold", "method", "seed"]].itertuples(index=False, name=None))
    if observed != expected:
        absent = sorted(expected.difference(observed))
        extra = sorted(observed.difference(expected))
        raise ValueError(f"Incomplete run grid; absent={absent}, extra={extra}")
    if frame.duplicated(["fold", "method", "seed"]).any():
        raise ValueError("Duplicate fold/method/seed rows")

    numeric = frame[["n_prediction", "n_truth", *METRICS]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (numeric <= 0).any():
        raise ValueError("Counts and error metrics must be finite and positive")
    for fold, group in frame.groupby("fold", sort=False):
        if group["n_prediction"].nunique() != 1 or group["n_truth"].nunique() != 1:
            raise ValueError(f"Prediction/truth counts differ within {fold}")


def build_fold_effects(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for fold in FOLDS:
        fold_data = frame.loc[frame["fold"] == fold].set_index(["method", "seed"])
        for metric in METRICS:
            original = (
                fold_data.loc["original_stvcr", metric].reindex(SEEDS).to_numpy(float)
            )
            tc = fold_data.loc["tc_stvcr", metric].reindex(SEEDS).to_numpy(float)
            paired = 100.0 * (original - tc) / original
            original_mean = float(original.mean())
            tc_mean = float(tc.mean())
            rows.append(
                {
                    "fold": fold,
                    "metric": metric,
                    "original_seed_mean": original_mean,
                    "original_seed_sd": float(original.std(ddof=1)),
                    "tc_seed_mean": tc_mean,
                    "tc_seed_sd": float(tc.std(ddof=1)),
                    "fold_improvement_percent": 100.0
                    * (original_mean - tc_mean)
                    / original_mean,
                    "mean_seed_pair_improvement_percent": float(paired.mean()),
                    "seed_pair_sd_percent": float(paired.std(ddof=1)),
                    "seed_pairs_improved": int((paired > 0).sum()),
                    "seed_pairs_total": len(SEEDS),
                    "fold_tc_better": bool(tc_mean < original_mean),
                }
            )
    return pd.DataFrame(rows)


def build_statistics(fold_effects: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for metric in METRICS:
        effects = (
            fold_effects.loc[fold_effects["metric"] == metric]
            .set_index("fold")["fold_improvement_percent"]
            .reindex(FOLDS)
        )
        values = effects.to_numpy(float)
        improved = int((values > 0).sum())
        row: dict[str, object] = {
            "metric": metric,
            "n_independent_folds": len(FOLDS),
            "macro_mean_fold_improvement_percent": float(values.mean()),
            "median_fold_improvement_percent": float(np.median(values)),
            "min_fold_improvement_percent": float(values.min()),
            "max_fold_improvement_percent": float(values.max()),
            "folds_improved": improved,
            "folds_total": len(FOLDS),
            "exact_one_sided_sign_p": exact_one_sided_sign_p(improved, len(FOLDS)),
        }
        row.update(
            {
                f"holdout_{fold}_improvement_percent": float(effects.loc[fold])
                for fold in FOLDS
            }
        )
        rows.append(row)

    result = pd.DataFrame(rows)
    result["bh_q_value"] = benjamini_hochberg(
        result["exact_one_sided_sign_p"].to_numpy(float)
    )
    return result


def main() -> int:
    args = parse_args()
    frame = pd.read_csv(args.input, sep="\t")
    validate_input(frame)
    fold_effects = build_fold_effects(frame)
    statistics = build_statistics(fold_effects)

    args.fold_effects.parent.mkdir(parents=True, exist_ok=True)
    args.statistics.parent.mkdir(parents=True, exist_ok=True)
    fold_effects.to_csv(args.fold_effects, sep="\t", index=False)
    statistics.to_csv(args.statistics, sep="\t", index=False)

    print("ARTISTA formal statistical audit: PASS")
    print(f"Runs: {len(frame)}; independent held-out stages: {len(FOLDS)}")
    print("Seeds are nested computational replicates, not biological samples.")
    print(statistics.to_string(index=False))
    print(f"Fold effects: {args.fold_effects.resolve()}")
    print(f"Statistics: {args.statistics.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
