#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import ot
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from scipy.stats import wasserstein_distance

GENE_KEY = "X_gene_tc"
SPATIAL_KEY = "X_spatial_tc"
WEIGHT_KEY = "prediction_weight"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Formal held-out ZESTA evaluator with shared truth-defined "
            "metric scales across methods and seeds."
        )
    )

    parser.add_argument("--prediction", required=True, type=Path)
    parser.add_argument("--truth", required=True, type=Path)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)

    parser.add_argument("--seed", type=int, default=20260822)
    parser.add_argument("--gene-projections", type=int, default=256)
    parser.add_argument("--spatial-projections", type=int, default=360)

    parser.add_argument(
        "--reference-scale-sample",
        type=int,
        default=1024,
    )

    parser.add_argument(
        "--mmd-block-size",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--sinkhorn-sample",
        type=int,
        default=2048,
    )

    parser.add_argument(
        "--sinkhorn-reg-fraction",
        type=float,
        default=0.05,
    )

    parser.add_argument(
        "--icp-starts",
        type=int,
        default=24,
    )

    parser.add_argument(
        "--icp-iterations",
        type=int,
        default=20,
    )

    return parser.parse_args()


def normalize_weights(weights):
    weights = np.asarray(weights, dtype=np.float64)

    if weights.ndim != 1:
        raise ValueError("Weights must be one-dimensional.")

    if not np.isfinite(weights).all():
        raise ValueError("Weights contain NaN/Inf.")

    if np.any(weights < 0.0):
        raise ValueError("Weights contain negative values.")

    total = float(weights.sum())

    if total <= 0.0:
        raise ValueError("Weights sum to zero.")

    return weights / total


def validate_run_provenance(
    prediction,
    summary,
    prediction_path,
):
    """Require the prediction object and sidecar summary to identify one run."""
    metadata = prediction.uns.get("prediction")

    if not isinstance(metadata, dict):
        raise ValueError(f"{prediction_path} has no prediction provenance metadata.")

    fold = summary.get("fold")

    if not isinstance(fold, dict):
        raise ValueError("Prediction summary has no fold metadata.")

    expected = {
        "method": summary.get("method"),
        "regularizer": summary.get("regularizer"),
        "lambda_tc": summary.get("lambda_tc"),
        "target_stage": fold.get("target_stage"),
    }

    observed = {
        "method": metadata.get("method"),
        "regularizer": metadata.get("regularizer"),
        "lambda_tc": metadata.get("lambda_tc"),
        "target_stage": metadata.get("target_stage"),
    }

    for key in ("method", "regularizer", "target_stage"):
        if observed[key] != expected[key]:
            raise ValueError(
                f"Prediction provenance mismatch for {key}: "
                f"H5AD={observed[key]!r}, summary={expected[key]!r}."
            )

    try:
        lambda_matches = np.isclose(
            float(observed["lambda_tc"]),
            float(expected["lambda_tc"]),
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Prediction provenance contains an invalid lambda_tc."
        ) from error

    if not lambda_matches:
        raise ValueError(
            "Prediction provenance mismatch for lambda_tc: "
            f"H5AD={observed['lambda_tc']!r}, "
            f"summary={expected['lambda_tc']!r}."
        )

    leakage = summary.get("leakage")

    if not isinstance(leakage, dict):
        raise ValueError("Prediction summary has no leakage audit.")

    summary_flags = (
        leakage.get("test_expression_used"),
        leakage.get("test_spatial_coordinates_used"),
        leakage.get("test_distribution_used"),
    )

    object_flags = (
        metadata.get("test_expression_used_for_training"),
        metadata.get("test_spatial_coordinates_used_for_training"),
        metadata.get("test_distribution_used_for_prediction"),
    )

    if summary_flags != (False, False, False):
        raise ValueError("Prediction summary does not pass the leakage audit.")

    if object_flags != (False, False, False):
        raise ValueError("Prediction H5AD does not pass the leakage audit.")

    checkpoint_epoch = summary.get("checkpoint_epoch")
    method = str(summary.get("method", ""))

    non_neural_methods = {
        "moscot_spatiotemporal_barycentric",
    }

    if method in non_neural_methods:
        if checkpoint_epoch != -1:
            raise ValueError(
                "Non-neural external baseline must use "
                "checkpoint_epoch=-1 to denote not applicable."
            )
    else:
        if not isinstance(checkpoint_epoch, int) or checkpoint_epoch < 0:
            raise ValueError("Prediction summary contains an invalid checkpoint epoch.")


def load_data(prediction_path, truth_path):
    prediction = ad.read_h5ad(prediction_path)
    truth = ad.read_h5ad(truth_path)

    for obj, label in (
        (prediction, "prediction"),
        (truth, "truth"),
    ):
        for key in (GENE_KEY, SPATIAL_KEY):
            if key not in obj.obsm:
                raise KeyError(f"{label} is missing obsm[{key!r}]")

    if WEIGHT_KEY not in prediction.obs:
        raise KeyError(f"prediction is missing obs[{WEIGHT_KEY!r}]")

    gene_pred = np.asarray(
        prediction.obsm[GENE_KEY],
        dtype=np.float64,
    )

    gene_true = np.asarray(
        truth.obsm[GENE_KEY],
        dtype=np.float64,
    )

    spatial_pred = np.asarray(
        prediction.obsm[SPATIAL_KEY],
        dtype=np.float64,
    )

    spatial_true = np.asarray(
        truth.obsm[SPATIAL_KEY],
        dtype=np.float64,
    )

    weight_pred = normalize_weights(
        prediction.obs[WEIGHT_KEY].to_numpy(dtype=np.float64)
    )

    weight_true = np.full(
        truth.n_obs,
        1.0 / truth.n_obs,
        dtype=np.float64,
    )

    for array in (
        gene_pred,
        gene_true,
        spatial_pred,
        spatial_true,
    ):
        if not np.isfinite(array).all():
            raise FloatingPointError("Prediction or truth contains NaN/Inf.")

    if gene_pred.shape[1] != gene_true.shape[1]:
        raise ValueError("Prediction and truth gene dimensions differ.")

    if spatial_pred.shape[1] != 2:
        raise ValueError("Formal ZESTA evaluation expects 2-D prediction space.")

    if spatial_true.shape[1] != 2:
        raise ValueError("Formal ZESTA evaluation expects 2-D truth space.")

    return {
        "prediction": prediction,
        "truth": truth,
        "gene_pred": gene_pred,
        "gene_true": gene_true,
        "spatial_pred": spatial_pred,
        "spatial_true": spatial_true,
        "weight_pred": weight_pred,
        "weight_true": weight_true,
    }


def gene_directions(dim, n, seed):
    rng = np.random.default_rng(seed)

    directions = rng.normal(size=(n, dim))

    directions /= np.linalg.norm(
        directions,
        axis=1,
        keepdims=True,
    )

    return directions


def spatial_directions(n):
    angles = np.linspace(
        0.0,
        np.pi,
        n,
        endpoint=False,
    )

    return np.column_stack(
        (
            np.cos(angles),
            np.sin(angles),
        )
    )


def sliced_wasserstein(
    x,
    y,
    wx,
    wy,
    directions,
):
    values = []

    for direction in directions:
        values.append(
            wasserstein_distance(
                x @ direction,
                y @ direction,
                u_weights=wx,
                v_weights=wy,
            )
        )

    return float(np.mean(values))


def squared_distances(x, y):
    x2 = np.sum(
        x * x,
        axis=1,
    )[:, None]

    y2 = np.sum(
        y * y,
        axis=1,
    )[None, :]

    return np.maximum(
        x2 + y2 - 2.0 * (x @ y.T),
        0.0,
    )


def truth_reference_scale2(
    truth,
    sample_size,
    seed,
):
    rng = np.random.default_rng(seed)

    n = min(
        len(truth),
        sample_size,
    )

    index = rng.choice(
        len(truth),
        size=n,
        replace=False,
    )

    distances = pdist(
        truth[index],
        metric="sqeuclidean",
    )

    positive = distances[distances > 0.0]

    if positive.size == 0:
        raise RuntimeError("Unable to estimate truth reference scale.")

    return float(np.median(positive))


def weighted_kernel_mean(
    x,
    y,
    wx,
    wy,
    sigma2,
    block_size,
):
    total = 0.0

    for i0 in range(0, len(x), block_size):
        i1 = min(
            i0 + block_size,
            len(x),
        )

        xb = x[i0:i1]
        wb = wx[i0:i1]

        for j0 in range(0, len(y), block_size):
            j1 = min(
                j0 + block_size,
                len(y),
            )

            yb = y[j0:j1]
            vb = wy[j0:j1]

            d2 = squared_distances(
                xb,
                yb,
            )

            kernel = np.exp(-d2 / (2.0 * sigma2))

            total += float(wb @ kernel @ vb)

    return total


def weighted_rbf_mmd2(
    x,
    y,
    wx,
    wy,
    sigma2,
    block_size,
):
    xx = weighted_kernel_mean(
        x,
        x,
        wx,
        wx,
        sigma2,
        block_size,
    )

    yy = weighted_kernel_mean(
        y,
        y,
        wy,
        wy,
        sigma2,
        block_size,
    )

    xy = weighted_kernel_mean(
        x,
        y,
        wx,
        wy,
        sigma2,
        block_size,
    )

    return float(
        max(
            xx + yy - 2.0 * xy,
            0.0,
        )
    )


def weighted_centroid_rmse(
    x,
    y,
    wx,
    wy,
):
    mx = np.sum(
        wx[:, None] * x,
        axis=0,
    )

    my = np.sum(
        wy[:, None] * y,
        axis=0,
    )

    return float(np.sqrt(np.mean((mx - my) ** 2)))


def rotation_matrix(theta):
    c = np.cos(theta)
    s = np.sin(theta)

    return np.asarray(
        [
            [c, -s],
            [s, c],
        ],
        dtype=np.float64,
    )


def kabsch_rotation(
    source,
    matched_target,
    weights,
):
    covariance = source.T @ (weights[:, None] * matched_target)

    u, _, vt = np.linalg.svd(
        covariance,
        full_matrices=False,
    )

    rotation = u @ vt

    if np.linalg.det(rotation) < 0.0:
        u[:, -1] *= -1.0
        rotation = u @ vt

    return rotation


def symmetric_chamfer(
    pred,
    truth,
    wp,
    wt,
):
    tree_truth = cKDTree(truth)
    tree_pred = cKDTree(pred)

    d_pred, _ = tree_truth.query(
        pred,
        k=1,
    )

    d_truth, _ = tree_pred.query(
        truth,
        k=1,
    )

    return float(0.5 * (np.sum(wp * d_pred) + np.sum(wt * d_truth)))


def rigid_icp_align(
    pred,
    truth,
    wp,
    wt,
    starts,
    iterations,
):
    pred_center = np.sum(
        wp[:, None] * pred,
        axis=0,
    )

    truth_center = np.sum(
        wt[:, None] * truth,
        axis=0,
    )

    p0 = pred - pred_center
    q0 = truth - truth_center

    tree_truth = cKDTree(q0)

    best_score = np.inf
    best_pred = None
    best_rotation = None

    angles = np.linspace(
        0.0,
        2.0 * np.pi,
        starts,
        endpoint=False,
    )

    for theta in angles:
        rotation = rotation_matrix(theta)

        for _ in range(iterations):
            current = p0 @ rotation

            _, nearest = tree_truth.query(
                current,
                k=1,
            )

            matched = q0[nearest]

            new_rotation = kabsch_rotation(
                p0,
                matched,
                wp,
            )

            if np.linalg.norm(new_rotation - rotation) < 1e-10:
                rotation = new_rotation
                break

            rotation = new_rotation

        current = p0 @ rotation

        score = symmetric_chamfer(
            current,
            q0,
            wp,
            wt,
        )

        if score < best_score:
            best_score = score
            best_pred = current
            best_rotation = rotation

    if best_pred is None:
        raise RuntimeError("Rigid alignment failed.")

    return (
        best_pred,
        q0,
        best_rotation,
        best_score,
    )


def radial_wasserstein(
    pred,
    truth,
    wp,
    wt,
):
    return float(
        wasserstein_distance(
            np.linalg.norm(
                pred,
                axis=1,
            ),
            np.linalg.norm(
                truth,
                axis=1,
            ),
            u_weights=wp,
            v_weights=wt,
        )
    )


def sample_measure(
    x,
    weights,
    n,
    rng,
):
    if len(x) <= n:
        return (
            x,
            normalize_weights(weights),
        )

    index = rng.choice(
        len(x),
        size=n,
        replace=True,
        p=normalize_weights(weights),
    )

    sampled = x[index]

    sampled_weights = np.full(
        n,
        1.0 / n,
        dtype=np.float64,
    )

    return (
        sampled,
        sampled_weights,
    )


def sinkhorn_cost(
    x,
    y,
    wx,
    wy,
    reg,
):
    cost = squared_distances(
        x,
        y,
    )

    value = ot.sinkhorn2(
        wx,
        wy,
        cost,
        reg=reg,
        method="sinkhorn_log",
        numItermax=3000,
        stopThr=1e-8,
    )

    return float(np.asarray(value))


def sinkhorn_divergence_rmse(
    pred,
    truth,
    wp,
    wt,
    sample_size,
    reg,
    seed,
):
    rng_pred = np.random.default_rng(seed)

    rng_truth = np.random.default_rng(seed + 1)

    xp, ap = sample_measure(
        pred,
        wp,
        sample_size,
        rng_pred,
    )

    yt, bt = sample_measure(
        truth,
        wt,
        sample_size,
        rng_truth,
    )

    cross = sinkhorn_cost(
        xp,
        yt,
        ap,
        bt,
        reg,
    )

    self_pred = sinkhorn_cost(
        xp,
        xp,
        ap,
        ap,
        reg,
    )

    self_truth = sinkhorn_cost(
        yt,
        yt,
        bt,
        bt,
        reg,
    )

    divergence = cross - 0.5 * self_pred - 0.5 * self_truth

    return (
        float(
            np.sqrt(
                max(
                    divergence,
                    0.0,
                )
            )
        ),
        float(cross),
        float(self_pred),
        float(self_truth),
    )


def mass_diagnostics(
    summary,
    n_truth,
):
    forward = summary["forward"]
    backward = summary["backward"]

    forward_truth_ratio = n_truth / float(forward["n_particles"])

    backward_truth_ratio = n_truth / float(backward["n_particles"])

    forward_pred = float(forward["relative_mass"])

    backward_pred = float(backward["relative_mass"])

    forward_error = abs(np.log(forward_pred / forward_truth_ratio))

    backward_error = abs(np.log(backward_pred / backward_truth_ratio))

    return {
        "forward_predicted_relative_mass": forward_pred,
        "backward_predicted_relative_mass": backward_pred,
        "forward_count_ratio_proxy": float(forward_truth_ratio),
        "backward_count_ratio_proxy": float(backward_truth_ratio),
        "forward_mass_log_error_proxy": float(forward_error),
        "backward_mass_log_error_proxy": float(backward_error),
        "mean_mass_log_error_proxy": float(0.5 * (forward_error + backward_error)),
    }


def main():
    args = parse_args()

    data = load_data(
        args.prediction,
        args.truth,
    )

    with args.summary.open(
        "r",
        encoding="utf-8",
    ) as handle:
        summary = json.load(handle)

    validate_run_provenance(
        data["prediction"],
        summary,
        args.prediction,
    )

    gene_pred = data["gene_pred"]
    gene_true = data["gene_true"]

    spatial_pred = data["spatial_pred"]
    spatial_true = data["spatial_true"]

    wp = data["weight_pred"]
    wt = data["weight_true"]

    # --------------------------------------------------------
    # Shared metric scales are determined from held-out truth
    # only. Therefore every method and seed within the same fold
    # is evaluated with exactly the same metric parameters.
    # --------------------------------------------------------

    gene_sigma2 = truth_reference_scale2(
        gene_true,
        args.reference_scale_sample,
        args.seed + 100,
    )

    spatial_scale2 = truth_reference_scale2(
        spatial_true,
        args.reference_scale_sample,
        args.seed + 200,
    )

    sinkhorn_reg = args.sinkhorn_reg_fraction * spatial_scale2

    gene_proj = gene_directions(
        gene_pred.shape[1],
        args.gene_projections,
        args.seed,
    )

    gene_sw1 = sliced_wasserstein(
        gene_pred,
        gene_true,
        wp,
        wt,
        gene_proj,
    )

    gene_mmd2 = weighted_rbf_mmd2(
        gene_pred,
        gene_true,
        wp,
        wt,
        gene_sigma2,
        args.mmd_block_size,
    )

    gene_centroid = weighted_centroid_rmse(
        gene_pred,
        gene_true,
        wp,
        wt,
    )

    (
        spatial_pred_aligned,
        spatial_true_centered,
        rotation,
        spatial_chamfer,
    ) = rigid_icp_align(
        spatial_pred,
        spatial_true,
        wp,
        wt,
        args.icp_starts,
        args.icp_iterations,
    )

    spatial_proj = spatial_directions(args.spatial_projections)

    spatial_sw1 = sliced_wasserstein(
        spatial_pred_aligned,
        spatial_true_centered,
        wp,
        wt,
        spatial_proj,
    )

    spatial_radial = radial_wasserstein(
        spatial_pred_aligned,
        spatial_true_centered,
        wp,
        wt,
    )

    (
        spatial_sinkhorn_div,
        sinkhorn_cross,
        sinkhorn_self_pred,
        sinkhorn_self_truth,
    ) = sinkhorn_divergence_rmse(
        spatial_pred_aligned,
        spatial_true_centered,
        wp,
        wt,
        args.sinkhorn_sample,
        sinkhorn_reg,
        args.seed + 300,
    )

    mass = mass_diagnostics(
        summary,
        data["truth"].n_obs,
    )

    result = {
        "schema_version": 2,
        "method": summary["method"],
        "regularizer": summary["regularizer"],
        "lambda_tc": float(summary["lambda_tc"]),
        "checkpoint_epoch": int(summary["checkpoint_epoch"]),
        "target_stage": summary["fold"]["target_stage"],
        "n_prediction": int(data["prediction"].n_obs),
        "n_truth": int(data["truth"].n_obs),
        "metrics": {
            "gene_sliced_w1": gene_sw1,
            "gene_rbf_mmd2": gene_mmd2,
            "gene_centroid_rmse": gene_centroid,
            "spatial_rigid_sliced_w1": spatial_sw1,
            "spatial_rigid_chamfer": spatial_chamfer,
            "spatial_rigid_sinkhorn_divergence_rmse": spatial_sinkhorn_div,
            "spatial_radial_w1": spatial_radial,
            **mass,
        },
        "evaluation": {
            "gene_projections": args.gene_projections,
            "spatial_projections": args.spatial_projections,
            "gene_rbf_sigma2": gene_sigma2,
            "gene_rbf_sigma2_source": "held-out truth only",
            "spatial_reference_scale2": spatial_scale2,
            "sinkhorn_sample": args.sinkhorn_sample,
            "sinkhorn_reg_fraction": args.sinkhorn_reg_fraction,
            "sinkhorn_regularization": sinkhorn_reg,
            "sinkhorn_cross_cost": sinkhorn_cross,
            "sinkhorn_self_prediction_cost": sinkhorn_self_pred,
            "sinkhorn_self_truth_cost": sinkhorn_self_truth,
            "icp_rotation_matrix": rotation.tolist(),
            "evaluation_seed": args.seed,
            "prediction_weights_used": True,
            "truth_weights": "uniform",
            "spatial_alignment": "translation + rotation only; no scaling",
            "mass_metric_status": (
                "diagnostic count-ratio proxy; " "not biological mass ground truth"
            ),
        },
    }

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.output.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            result,
            handle,
            indent=2,
            ensure_ascii=False,
        )
        handle.write("\n")

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
