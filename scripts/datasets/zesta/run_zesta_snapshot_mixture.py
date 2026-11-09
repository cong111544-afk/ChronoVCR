#!/usr/bin/env python3
"""Generate a time-weighted two-sided snapshot mixture for ZESTA LOTO."""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from run_zesta_ot_barycentric import (
    GENE_KEY,
    SPATIAL_KEY,
    align_future_to_source,
    inverse_gene_expression,
    matrix,
    uniform_weights,
    validate_fold,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Construct a deterministic negative control by mixing the two "
            "observed snapshots bracketing a held-out time. The states are "
            "not transported by OT and are not integrated through a vector field."
        )
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=Path("data/ZESTA/loto/holdout_zf10/zesta_loto.h5ad"),
    )
    parser.add_argument(
        "--test",
        type=Path,
        default=Path("data/ZESTA/loto/holdout_zf10/zesta_loto_test.h5ad"),
    )
    parser.add_argument(
        "--preprocess-model",
        type=Path,
        default=Path("data/ZESTA/loto/holdout_zf10/preprocess_model.npz"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "tc_results/zesta_loto/holdout_zf10/snapshot_mixture/deterministic"
        ),
    )
    parser.add_argument("--rotation-grid", type=int, default=72)
    parser.add_argument("--alignment-iterations", type=int, default=12)
    parser.add_argument("--sinkhorn-reg", type=float, default=0.05)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace known outputs in place; no backup is created.",
    )
    return parser.parse_args()


def prepare_output_directory(path: Path, force: bool) -> None:
    path.mkdir(parents=True, exist_ok=True)
    outputs = ("run_summary.json", "run.log")
    existing = [path / name for name in outputs if (path / name).exists()]
    existing.extend(path.glob("prediction_*.h5ad"))
    existing = list(dict.fromkeys(existing))
    if existing and not force:
        raise FileExistsError(f"Outputs already exist in {path}; use --force.")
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
            logging.FileHandler(output_dir / "run.log", mode="w", encoding="utf-8"),
        ),
        force=True,
    )


def atomic_write_h5ad(adata: ad.AnnData, path: Path) -> None:
    partial = path.with_name(f"{path.stem}.partial{path.suffix}")
    if partial.exists():
        partial.unlink()
    adata.write_h5ad(partial, compression="gzip")
    os.replace(partial, path)


def write_prediction(
    path: Path,
    train: ad.AnnData,
    fold: dict[str, object],
    source_ids: np.ndarray,
    future_ids: np.ndarray,
    gene_tc: np.ndarray,
    spatial_tc: np.ndarray,
    inverse: dict[str, np.ndarray],
    alignment: dict[str, object],
) -> None:
    alpha = float(fold["alpha"])
    source_weights = (1.0 - alpha) * uniform_weights(source_ids.size)
    future_weights = alpha * uniform_weights(future_ids.size)
    weights = np.concatenate((source_weights, future_weights)).astype(np.float32)
    source_obs_id = np.concatenate((source_ids, future_ids))
    component = np.repeat(
        ("preceding_snapshot", "following_snapshot"),
        (source_ids.size, future_ids.size),
    )
    source_stage = np.repeat(
        (fold["source_stage"], fold["future_stage"]),
        (source_ids.size, future_ids.size),
    )
    source_time = np.repeat(
        (fold["source_time"], fold["future_time"]),
        (source_ids.size, future_ids.size),
    )
    obs = pd.DataFrame(
        {
            "source_obs_id": source_obs_id,
            "mixture_component": component,
            "source_stage": source_stage,
            "source_time_tc": source_time,
            "target_stage": str(fold["target_stage"]),
            "target_time_tc": float(fold["target_time"]),
            "prediction_weight": weights,
        },
        index=pd.Index(
            [f"mix_{fold['target_stage']}_{i:06d}" for i in range(weights.size)],
            name="prediction_id",
        ),
    )
    output = ad.AnnData(
        X=inverse["log_expression_clipped"],
        obs=obs,
        var=train.var.copy(),
    )
    output.layers["pca_reconstruction_unclipped"] = inverse["log_expression"]
    output.obsm[GENE_KEY] = gene_tc.astype(np.float32)
    output.obsm["X_pca"] = inverse["pca_scores"]
    output.obsm[SPATIAL_KEY] = spatial_tc.astype(np.float32)
    output.obsm["X_spatial_predicted_um"] = (
        spatial_tc * float(inverse["spatial_scale"])
    ).astype(np.float32)
    output.uns["prediction"] = {
        "method": "two_sided_snapshot_mixture",
        "source_stage": str(fold["source_stage"]),
        "source_time_tc": float(fold["source_time"]),
        "future_stage": str(fold["future_stage"]),
        "future_time_tc": float(fold["future_time"]),
        "target_stage": str(fold["target_stage"]),
        "target_time_tc": float(fold["target_time"]),
        "time_alpha": alpha,
        "source_mixture_fraction": 1.0 - alpha,
        "future_mixture_fraction": alpha,
        "state_operation": "identity_no_transport_no_vector_field",
        "future_to_source_alignment": "rigid_training_snapshots_only",
        "alignment_rotation_degrees": float(alignment["rotation_degrees"]),
        "alignment_translation": np.asarray(alignment["translation"]).tolist(),
        "test_expression_used": False,
        "test_spatial_coordinates_used": False,
        "test_distribution_used": False,
        "spatial_frame": "source_snapshot_frame",
    }
    output.uns["tc_scaler"] = dict(train.uns["tc_scaler"])
    atomic_write_h5ad(output, path)


def main() -> int:
    args = parse_args()
    train_path = args.train.resolve()
    test_path = args.test.resolve()
    preprocess_path = args.preprocess_model.resolve()
    for path in (train_path, test_path, preprocess_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.rotation_grid < 4:
        raise ValueError("--rotation-grid must be at least four.")
    if args.alignment_iterations <= 0:
        raise ValueError("--alignment-iterations must be positive.")
    if args.sinkhorn_reg <= 0:
        raise ValueError("--sinkhorn-reg must be positive.")

    output_dir = args.output_dir.resolve()
    prepare_output_directory(output_dir, args.force)
    configure_logging(output_dir)
    started = time.perf_counter()

    logging.info("Reading leakage-free training fold and held-out metadata")
    train = ad.read_h5ad(train_path)
    test = ad.read_h5ad(test_path)
    fold = validate_fold(train, test)
    logging.info(
        "Identity mixture: %s (%.6f, %.4f) + %s (%.6f, %.4f) -> %s",
        fold["source_stage"], fold["source_time"], 1.0 - fold["alpha"],
        fold["future_stage"], fold["future_time"], fold["alpha"],
        fold["target_stage"],
    )

    source_gene = matrix(train, GENE_KEY)[fold["source_mask"]]
    future_gene = matrix(train, GENE_KEY)[fold["future_mask"]]
    source_spatial = matrix(train, SPATIAL_KEY)[fold["source_mask"]]
    future_spatial = matrix(train, SPATIAL_KEY)[fold["future_mask"]]
    source_ids = train.obs_names[fold["source_mask"]].astype(str).to_numpy()
    future_ids = train.obs_names[fold["future_mask"]].astype(str).to_numpy()

    logging.info("Rigidly aligning the following snapshot using training data only")
    alignment = align_future_to_source(
        future=future_spatial,
        source=source_spatial,
        future_weights=uniform_weights(future_spatial.shape[0]),
        source_weights=uniform_weights(source_spatial.shape[0]),
        rotation_grid=args.rotation_grid,
        iterations=args.alignment_iterations,
        regularization=args.sinkhorn_reg,
    )
    gene_tc = np.concatenate((source_gene, future_gene), axis=0).astype(np.float32)
    spatial_tc = np.concatenate(
        (source_spatial, np.asarray(alignment["aligned"])), axis=0
    ).astype(np.float32)
    inverse = inverse_gene_expression(
        gene_tc,
        preprocess_path,
        train.var_names.astype(str).tolist(),
    )
    prediction_path = output_dir / f"prediction_{fold['target_stage']}.h5ad"
    write_prediction(
        prediction_path, train, fold, source_ids, future_ids,
        gene_tc, spatial_tc, inverse, alignment,
    )
    elapsed = time.perf_counter() - started
    summary = {
        "method": "two_sided_snapshot_mixture",
        "source_stage": fold["source_stage"],
        "future_stage": fold["future_stage"],
        "target_stage": fold["target_stage"],
        "time_alpha": fold["alpha"],
        "n_source": int(source_ids.size),
        "n_future": int(future_ids.size),
        "n_prediction": int(source_ids.size + future_ids.size),
        "state_operation": "identity_no_transport_no_vector_field",
        "alignment_rotation_degrees": float(alignment["rotation_degrees"]),
        "alignment_translation": np.asarray(alignment["translation"]).tolist(),
        "elapsed_seconds": elapsed,
        "prediction_h5ad": str(prediction_path),
        "test_distribution_used": False,
    }
    temporary = output_dir / "run_summary.partial.json"
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, output_dir / "run_summary.json")
    logging.info(
        "Snapshot mixture complete: particles=%d+%d, elapsed=%.2fs, output=%s",
        source_ids.size, future_ids.size, elapsed, prediction_path,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        logging.exception("ZESTA snapshot-mixture baseline failed")
        raise
