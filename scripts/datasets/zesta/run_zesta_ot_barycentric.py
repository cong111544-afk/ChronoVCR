#!/usr/bin/env python3
"""Generate a simple pairwise-OT interpolation for a ZESTA LOTO fold."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
from pathlib import Path

import anndata as ad
import numpy as np
import ot
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


GENE_KEY = "X_gene_tc"
SPATIAL_KEY = "X_spatial_tc"
TIME_KEY = "time_tc"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Predict a held-out ZESTA time point by entropic pairwise-OT "
            "barycentric interpolation between its observed neighbours."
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
        default=Path(
            "data/ZESTA/loto/holdout_zf10/preprocess_model.npz"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "tc_results/zesta_loto/holdout_zf10/"
            "ot_barycentric/seed_20260815"
        ),
    )
    parser.add_argument(
        "--gene-cost-weight",
        type=float,
        default=0.02,
        help="Gene-state contribution to the joint OT ground cost.",
    )
    parser.add_argument("--sinkhorn-reg", type=float, default=0.05)
    parser.add_argument("--rotation-grid", type=int, default=72)
    parser.add_argument("--alignment-iterations", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260815)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace known outputs in place; no backup is created.",
    )
    return parser.parse_args()


def configure_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                output_dir / "run.log", mode="w", encoding="utf-8"
            ),
        ],
        force=True,
    )


def prepare_output_directory(path: Path, force: bool) -> None:
    path.mkdir(parents=True, exist_ok=True)
    known = (
        path / "run_summary.json",
        path / "run.log",
    )
    existing = [item for item in known if item.exists()]
    existing.extend(path.glob("prediction_*.h5ad"))
    existing = list(dict.fromkeys(existing))
    if existing and not force:
        raise FileExistsError(
            f"OT baseline outputs already exist in {path}; use --force."
        )
    if force:
        for item in existing:
            item.unlink()


def matrix(adata: ad.AnnData, key: str) -> np.ndarray:
    if key not in adata.obsm:
        raise KeyError(f"Missing obsm[{key!r}].")
    values = np.asarray(adata.obsm[key], dtype=np.float64)
    if values.shape[0] != adata.n_obs or not np.isfinite(values).all():
        raise ValueError(f"Invalid obsm[{key!r}] matrix.")
    return values


def uniform_weights(size: int) -> np.ndarray:
    if size <= 0:
        raise ValueError("Cannot construct weights for an empty snapshot.")
    return np.full(size, 1.0 / size, dtype=np.float64)


def validate_fold(train: ad.AnnData, test: ad.AnnData) -> dict[str, object]:
    if set(train.obs["split"].astype(str)) != {"train"}:
        raise ValueError("Training H5AD is not training-only.")
    if set(test.obs["split"].astype(str)) != {"test"}:
        raise ValueError("Test H5AD is not evaluation-only.")
    if train.var_names.astype(str).tolist() != test.var_names.astype(str).tolist():
        raise ValueError("Training and test HVG order differs.")

    train_times = np.sort(train.obs[TIME_KEY].astype(float).unique())
    target_times = np.sort(test.obs[TIME_KEY].astype(float).unique())
    if target_times.size != 1:
        raise ValueError("Test H5AD must contain one held-out time.")
    target_time = float(target_times[0])
    earlier = train_times[train_times < target_time]
    later = train_times[train_times > target_time]
    if earlier.size == 0 or later.size == 0:
        raise ValueError("Pairwise interpolation requires bracketing snapshots.")
    source_time = float(earlier[-1])
    future_time = float(later[0])
    alpha = (target_time - source_time) / (future_time - source_time)
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"Invalid interpolation fraction {alpha}.")

    source_mask = np.isclose(train.obs[TIME_KEY].to_numpy(float), source_time)
    future_mask = np.isclose(train.obs[TIME_KEY].to_numpy(float), future_time)
    source_stages = set(train.obs.loc[source_mask, "stage"].astype(str))
    future_stages = set(train.obs.loc[future_mask, "stage"].astype(str))
    target_stages = set(test.obs["stage"].astype(str))
    if len(source_stages) != 1 or len(future_stages) != 1 or len(target_stages) != 1:
        raise ValueError("Each interpolation time must map to one stage.")

    training_metadata = train.uns.get("zesta_loto", {})
    if training_metadata.get("file_role") != "model_training":
        raise ValueError("Input fold is not marked as model_training.")
    if bool(training_metadata.get("all_91_sections_used", True)):
        raise ValueError("This baseline requires the representative-section fold.")

    return {
        "source_mask": source_mask,
        "future_mask": future_mask,
        "source_stage": next(iter(source_stages)),
        "future_stage": next(iter(future_stages)),
        "target_stage": next(iter(target_stages)),
        "source_time": source_time,
        "future_time": future_time,
        "target_time": target_time,
        "alpha": float(alpha),
    }


def rotation_matrix(angle: float) -> np.ndarray:
    cosine = math.cos(angle)
    sine = math.sin(angle)
    return np.asarray([[cosine, -sine], [sine, cosine]], dtype=np.float64)


def weighted_center(points: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return weights @ points


def rms_radius(points: np.ndarray, weights: np.ndarray) -> float:
    centered = points - weighted_center(points, weights)
    return float(np.sqrt(np.sum(weights * np.sum(np.square(centered), axis=1))))


def symmetric_chamfer(
    left: np.ndarray,
    right: np.ndarray,
    left_weights: np.ndarray,
    right_weights: np.ndarray,
) -> float:
    left_distance = cKDTree(right).query(left, k=1)[0]
    right_distance = cKDTree(left).query(right, k=1)[0]
    return float(
        0.5
        * (
            np.sum(left_weights * left_distance)
            + np.sum(right_weights * right_distance)
        )
    )


def align_future_to_source(
    future: np.ndarray,
    source: np.ndarray,
    future_weights: np.ndarray,
    source_weights: np.ndarray,
    rotation_grid: int,
    iterations: int,
    regularization: float,
) -> dict[str, object]:
    future_center = weighted_center(future, future_weights)
    source_center = weighted_center(source, source_weights)
    future_centered = future - future_center
    source_centered = source - source_center
    source_radius = rms_radius(source, source_weights)
    if source_radius <= 1e-10:
        raise ValueError("Source spatial distribution has zero radius.")

    best_rotation = None
    best_score = np.inf
    for angle in np.linspace(0.0, 2.0 * np.pi, rotation_grid, endpoint=False):
        candidate_rotation = rotation_matrix(float(angle))
        candidate = future_centered @ candidate_rotation
        score = symmetric_chamfer(
            candidate, source_centered, future_weights, source_weights
        )
        if score < best_score:
            best_score = score
            best_rotation = candidate_rotation

    rotation = best_rotation
    previous_change = np.inf
    for _ in range(iterations):
        transformed = future_centered @ rotation
        cost = cdist(transformed, source_centered, metric="sqeuclidean")
        cost /= source_radius * source_radius
        coupling = ot.sinkhorn(
            future_weights,
            source_weights,
            cost,
            regularization,
            numItermax=2000,
            stopThr=1e-8,
        )
        if not np.isfinite(coupling).all():
            raise FloatingPointError("Spatial alignment coupling is non-finite.")
        cross_covariance = future_centered.T @ coupling @ source_centered
        left, _, right_t = np.linalg.svd(cross_covariance)
        updated = left @ right_t
        if np.linalg.det(updated) < 0:
            left[:, -1] *= -1
            updated = left @ right_t
        change = float(np.linalg.norm(updated - rotation))
        rotation = updated
        if change < 1e-8 or abs(previous_change - change) < 1e-10:
            break
        previous_change = change

    translation = source_center - future_center @ rotation
    aligned = future @ rotation + translation
    angle_degrees = float(
        math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
    )
    return {
        "aligned": aligned,
        "rotation": rotation,
        "translation": translation,
        "rotation_degrees": angle_degrees,
        "initial_grid_chamfer": best_score,
    }


def joint_ot_coupling(
    source_gene: np.ndarray,
    source_spatial: np.ndarray,
    future_gene: np.ndarray,
    future_spatial: np.ndarray,
    source_weights: np.ndarray,
    future_weights: np.ndarray,
    gene_cost_weight: float,
    regularization: float,
) -> tuple[np.ndarray, dict[str, float]]:
    if not 0.0 <= gene_cost_weight <= 1.0:
        raise ValueError("--gene-cost-weight must be between zero and one.")
    spatial_cost = cdist(source_spatial, future_spatial, metric="sqeuclidean")
    gene_cost = cdist(source_gene, future_gene, metric="sqeuclidean")
    joint_cost = (
        (1.0 - gene_cost_weight) * spatial_cost
        + gene_cost_weight * gene_cost
    )
    positive = joint_cost[joint_cost > 0]
    if positive.size == 0:
        raise ValueError("Joint OT ground cost is identically zero.")
    cost_scale = float(np.median(positive))
    normalized_cost = joint_cost / cost_scale
    coupling = ot.sinkhorn(
        source_weights,
        future_weights,
        normalized_cost,
        regularization,
        numItermax=3000,
        stopThr=1e-9,
    )
    if not np.isfinite(coupling).all():
        raise FloatingPointError("Joint OT coupling is non-finite.")
    row_error = float(np.max(np.abs(coupling.sum(axis=1) - source_weights)))
    column_error = float(np.max(np.abs(coupling.sum(axis=0) - future_weights)))
    if max(row_error, column_error) > 1e-5:
        raise RuntimeError(
            "Sinkhorn marginal error is too large: "
            f"rows={row_error:.3e}, columns={column_error:.3e}."
        )
    diagnostics = {
        "cost_scale": cost_scale,
        "transport_cost_normalized": float(np.sum(coupling * normalized_cost)),
        "maximum_row_marginal_error": row_error,
        "maximum_column_marginal_error": column_error,
    }
    return coupling, diagnostics


def barycentric_interpolation(
    source: np.ndarray,
    future: np.ndarray,
    source_weights: np.ndarray,
    coupling: np.ndarray,
    alpha: float,
) -> np.ndarray:
    mapped_future = coupling @ future
    mapped_future /= source_weights[:, None]
    interpolated = (1.0 - alpha) * source + alpha * mapped_future
    if not np.isfinite(interpolated).all():
        raise FloatingPointError("Barycentric interpolation is non-finite.")
    return interpolated.astype(np.float32)


def inverse_gene_expression(
    gene_tc: np.ndarray,
    preprocess_model_path: Path,
    expected_hvgs: list[str],
) -> dict[str, np.ndarray]:
    with np.load(preprocess_model_path, allow_pickle=False) as fitted:
        hvg_names = fitted["hvg_names"].astype(str).tolist()
        pca_mean = fitted["pca_mean"].astype(np.float32)
        pca_components = fitted["pca_components"].astype(np.float32)
        gene_center = fitted["gene_center"].astype(np.float32)
        gene_scale = float(fitted["gene_scale"])
        spatial_scale = float(fitted["spatial_scale"])
    if hvg_names != expected_hvgs:
        raise ValueError("Preprocessing model HVGs do not match training H5AD.")
    pca_scores = gene_tc * gene_scale + gene_center
    reconstructed = (pca_scores @ pca_components + pca_mean).astype(np.float32)
    return {
        "pca_scores": pca_scores.astype(np.float32),
        "log_expression": reconstructed,
        "log_expression_clipped": np.maximum(reconstructed, 0.0).astype(np.float32),
        "spatial_scale": np.asarray(spatial_scale, dtype=np.float32),
    }


def write_prediction(
    path: Path,
    train: ad.AnnData,
    fold: dict[str, object],
    source_ids: np.ndarray,
    gene_tc: np.ndarray,
    spatial_tc: np.ndarray,
    inverse: dict[str, np.ndarray],
    alignment: dict[str, object],
    diagnostics: dict[str, float],
    args: argparse.Namespace,
) -> None:
    weights = uniform_weights(source_ids.size).astype(np.float32)
    obs = pd.DataFrame(
        {
            "source_obs_id": source_ids,
            "source_stage": fold["source_stage"],
            "future_stage": fold["future_stage"],
            "target_stage": fold["target_stage"],
            "source_time_tc": fold["source_time"],
            "future_time_tc": fold["future_time"],
            "target_time_tc": fold["target_time"],
            "prediction_weight": weights,
        },
        index=pd.Index(
            [
                f"ot_pred_{fold['target_stage']}_{index:06d}"
                for index in range(source_ids.size)
            ],
            name="prediction_id",
        ),
    )
    output = ad.AnnData(
        X=inverse["log_expression_clipped"],
        obs=obs,
        var=train.var.copy(),
    )
    output.layers["pca_reconstruction_unclipped"] = inverse["log_expression"]
    output.obsm["X_gene_tc"] = gene_tc
    output.obsm["X_pca"] = inverse["pca_scores"]
    output.obsm["X_spatial_tc"] = spatial_tc
    output.obsm["X_spatial_predicted_um"] = (
        spatial_tc * float(inverse["spatial_scale"])
    ).astype(np.float32)
    output.uns["prediction"] = {
        "method": "pairwise_OT_barycentric",
        "source_stage": fold["source_stage"],
        "future_stage": fold["future_stage"],
        "target_stage": fold["target_stage"],
        "source_time_tc": fold["source_time"],
        "future_time_tc": fold["future_time"],
        "target_time_tc": fold["target_time"],
        "interpolation_fraction": fold["alpha"],
        "gene_cost_weight": args.gene_cost_weight,
        "spatial_cost_weight": 1.0 - args.gene_cost_weight,
        "sinkhorn_regularization": args.sinkhorn_reg,
        "future_to_source_alignment_rotation_degrees": alignment[
            "rotation_degrees"
        ],
        "future_to_source_alignment_translation": np.asarray(
            alignment["translation"]
        ).astype(float).tolist(),
        "transport_diagnostics": diagnostics,
        "test_expression_used": False,
        "test_spatial_coordinates_used": False,
        "test_annotations_used": False,
        "spatial_frame": "source_snapshot_frame",
    }
    output.uns["tc_scaler"] = dict(train.uns["tc_scaler"])

    partial = path.with_name(f"{path.stem}.partial{path.suffix}")
    if partial.exists():
        partial.unlink()
    output.write_h5ad(partial, compression="gzip")
    os.replace(partial, path)


def main() -> int:
    args = parse_args()
    train_path = args.train.resolve()
    test_path = args.test.resolve()
    preprocess_model_path = args.preprocess_model.resolve()
    output_dir = args.output_dir.resolve()
    for path in (train_path, test_path, preprocess_model_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.sinkhorn_reg <= 0:
        raise ValueError("--sinkhorn-reg must be positive.")
    if args.rotation_grid < 4 or args.alignment_iterations <= 0:
        raise ValueError("Invalid spatial alignment parameters.")

    prepare_output_directory(output_dir, args.force)
    configure_logging(output_dir)
    start = time.perf_counter()
    logging.info("Reading leakage-free training fold")
    train = ad.read_h5ad(train_path)
    logging.info("Reading test metadata only")
    test = ad.read_h5ad(test_path)
    fold = validate_fold(train, test)
    logging.info(
        "Interpolation: %s (%.6f) -> %s (%.6f) -> %s (%.6f), alpha=%.6f",
        fold["source_stage"],
        fold["source_time"],
        fold["target_stage"],
        fold["target_time"],
        fold["future_stage"],
        fold["future_time"],
        fold["alpha"],
    )

    source_gene = matrix(train, GENE_KEY)[fold["source_mask"]]
    future_gene = matrix(train, GENE_KEY)[fold["future_mask"]]
    source_spatial = matrix(train, SPATIAL_KEY)[fold["source_mask"]]
    future_spatial = matrix(train, SPATIAL_KEY)[fold["future_mask"]]
    source_ids = train.obs_names[fold["source_mask"]].astype(str).to_numpy()
    source_weights = uniform_weights(source_gene.shape[0])
    future_weights = uniform_weights(future_gene.shape[0])

    logging.info(
        "Aligning future section to source using training snapshots only"
    )
    alignment = align_future_to_source(
        future=future_spatial,
        source=source_spatial,
        future_weights=future_weights,
        source_weights=source_weights,
        rotation_grid=args.rotation_grid,
        iterations=args.alignment_iterations,
        regularization=args.sinkhorn_reg,
    )
    aligned_future_spatial = np.asarray(alignment["aligned"], dtype=np.float64)

    logging.info(
        "Solving joint OT: source=%d, future=%d, gene weight=%.3f",
        source_gene.shape[0],
        future_gene.shape[0],
        args.gene_cost_weight,
    )
    coupling, diagnostics = joint_ot_coupling(
        source_gene,
        source_spatial,
        future_gene,
        aligned_future_spatial,
        source_weights,
        future_weights,
        args.gene_cost_weight,
        args.sinkhorn_reg,
    )
    predicted_gene = barycentric_interpolation(
        source_gene,
        future_gene,
        source_weights,
        coupling,
        fold["alpha"],
    )
    predicted_spatial = barycentric_interpolation(
        source_spatial,
        aligned_future_spatial,
        source_weights,
        coupling,
        fold["alpha"],
    )
    inverse = inverse_gene_expression(
        predicted_gene,
        preprocess_model_path,
        train.var_names.astype(str).tolist(),
    )

    prediction_path = output_dir / f"prediction_{fold['target_stage']}.h5ad"
    write_prediction(
        prediction_path,
        train,
        fold,
        source_ids,
        predicted_gene,
        predicted_spatial,
        inverse,
        alignment,
        diagnostics,
        args,
    )
    elapsed = time.perf_counter() - start
    summary = {
        "method": "pairwise_OT_barycentric",
        "source_stage": fold["source_stage"],
        "future_stage": fold["future_stage"],
        "target_stage": fold["target_stage"],
        "interpolation_fraction": fold["alpha"],
        "n_source": int(source_gene.shape[0]),
        "n_future": int(future_gene.shape[0]),
        "n_prediction": int(predicted_gene.shape[0]),
        "gene_cost_weight": args.gene_cost_weight,
        "sinkhorn_regularization": args.sinkhorn_reg,
        "alignment_rotation_degrees": alignment["rotation_degrees"],
        "alignment_translation": np.asarray(alignment["translation"]).tolist(),
        "transport_diagnostics": diagnostics,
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
        "OT baseline complete: prediction=%s, elapsed=%.1fs",
        prediction_path,
        elapsed,
    )
    logging.info(
        "Marginal residuals: rows=%.3e columns=%.3e",
        diagnostics["maximum_row_marginal_error"],
        diagnostics["maximum_column_marginal_error"],
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        logging.exception("ZESTA pairwise-OT baseline failed")
        raise
