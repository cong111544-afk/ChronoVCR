#!/usr/bin/env python3
"""Generate a two-sided stVCR interpolation from a fitted ZESTA LOTO model."""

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
import torch
from torchdiffeq import odeint

from chronovcr.model import RigidTransformation2D, TCDynamicModel
from chronovcr.training import TCConfig, WFRWrapper


GENE_KEY = "X_gene_tc"
SPATIAL_KEY = "X_spatial_tc"
TIME_KEY = "time_tc"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Interpolate a held-out ZESTA stage by integrating the same fitted "
            "stVCR field forward from the preceding stage and backward from the "
            "following stage. No held-out expression or coordinates are used."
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
        "--checkpoint",
        type=Path,
        default=Path(
            "tc_results/zesta_loto/holdout_zf10/stvcr_baseline/"
            "seed_20260815/checkpoint_final.pt"
        ),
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
            "tc_results/zesta_loto/holdout_zf10/stvcr_bidirectional/"
            "seed_20260815"
        ),
    )
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace known outputs in place; no backup is created.",
    )
    return parser.parse_args()


def prepare_output_directory(path: Path, force: bool) -> None:
    path.mkdir(parents=True, exist_ok=True)
    outputs = ("prediction_summary.json", "run.log")
    existing = [path / name for name in outputs if (path / name).exists()]
    existing.extend(path.glob("prediction_*.h5ad"))
    existing = list(dict.fromkeys(existing))
    if existing and not force:
        raise FileExistsError(f"Outputs already exist in {path}; use --force to replace them.")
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


def choose_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_checkpoint(path: Path, device: torch.device) -> dict[str, object]:
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    required = {"config", "model_state_dict", "rigid_state_dict"}
    missing = required.difference(checkpoint)
    if missing:
        raise KeyError(f"Checkpoint is missing {sorted(missing)}.")
    return checkpoint


def validate_fold(train: ad.AnnData, test: ad.AnnData) -> dict[str, object]:
    if set(train.obs["split"].astype(str)) != {"train"}:
        raise ValueError("Training H5AD is not training-only.")
    if set(test.obs["split"].astype(str)) != {"test"}:
        raise ValueError("Held-out H5AD is not test-only.")
    if train.var_names.astype(str).tolist() != test.var_names.astype(str).tolist():
        raise ValueError("Training and held-out HVG order differs.")

    target_stages = set(test.obs["stage"].astype(str))
    if len(target_stages) != 1:
        raise ValueError(f"Held-out H5AD contains stages {sorted(target_stages)}.")
    target_stage = next(iter(target_stages))
    if target_stage in set(train.obs["stage"].astype(str)):
        raise ValueError(f"Held-out stage {target_stage} occurs in training data.")

    train_times = np.sort(train.obs[TIME_KEY].astype(float).unique())
    target_times = test.obs[TIME_KEY].astype(float).unique()
    if target_times.size != 1:
        raise ValueError("Held-out H5AD must contain exactly one numerical time.")
    target_time = float(target_times[0])
    preceding = train_times[train_times < target_time]
    following = train_times[train_times > target_time]
    if preceding.size == 0 or following.size == 0:
        raise ValueError("Bidirectional interpolation requires a bracketed held-out time.")
    source_time = float(preceding[-1])
    future_time = float(following[0])
    alpha = (target_time - source_time) / (future_time - source_time)

    def stage_at(time_value: float) -> str:
        mask = np.isclose(train.obs[TIME_KEY].to_numpy(dtype=float), time_value)
        values = set(train.obs.loc[mask, "stage"].astype(str))
        if len(values) != 1:
            raise ValueError(f"Time {time_value} maps to stages {sorted(values)}.")
        return next(iter(values))

    gene_dim = int(train.obsm[GENE_KEY].shape[1])
    spatial_dim = int(train.obsm[SPATIAL_KEY].shape[1])
    if spatial_dim != 2:
        raise ValueError("This inference program requires two-dimensional coordinates.")
    return {
        "target_stage": target_stage,
        "target_time": target_time,
        "source_stage": stage_at(source_time),
        "source_time": source_time,
        "future_stage": stage_at(future_time),
        "future_time": future_time,
        "alpha": float(alpha),
        "train_times": train_times,
        "gene_dim": gene_dim,
        "spatial_dim": spatial_dim,
    }


def checkpoint_identity(
    config: TCConfig,
) -> tuple[str, str]:
    """
    Return the biological-method identity encoded by a checkpoint.

    The predictor accepts only the two method configurations used in the
    matched ZESTA experiments:

      original stVCR:
          reg_type == "none" and lambda_tc == 0

      ChronoVCR:
          reg_type == "trajectory" and lambda_tc > 0

    Invalid or ambiguous combinations are rejected rather than silently
    relabelled.
    """
    reg_type = str(config.reg_type)
    lambda_tc = float(config.lambda_tc)

    if reg_type == "none":
        if not np.isclose(lambda_tc, 0.0):
            raise ValueError(
                "Invalid original-stVCR checkpoint: "
                "reg_type='none' requires lambda_tc=0."
            )

        return (
            "original_stVCR_bidirectional",
            "none",
        )

    if reg_type == "trajectory":
        if lambda_tc <= 0.0:
            raise ValueError(
                "Invalid ChronoVCR checkpoint: "
                "reg_type='trajectory' requires lambda_tc>0."
            )

        return (
            "ChronoVCR_bidirectional",
            "trajectory",
        )

    raise ValueError(
        "Unsupported checkpoint configuration for the formal "
        "ZESTA comparison: "
        f"reg_type={reg_type!r}, lambda_tc={lambda_tc}."
    )


def restore_model(
    checkpoint: dict[str, object],
    fold: dict[str, object],
    device: torch.device,
) -> tuple[TCDynamicModel, RigidTransformation2D, TCConfig]:
    config = TCConfig(**checkpoint["config"])
    checkpoint_identity(config)
    model = TCDynamicModel(
        gene_dim=int(fold["gene_dim"]),
        spatial_dim=int(fold["spatial_dim"]),
        hidden_dim=config.hidden_dim,
        n_hidden=config.n_hidden,
        activation=config.activation,
        use_gene=True,
        use_spatial=True,
    ).to(device)
    rigid = RigidTransformation2D(len(fold["train_times"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    rigid.load_state_dict(checkpoint["rigid_state_dict"], strict=True)
    model.eval()
    rigid.eval()
    return model, rigid, config


def integrate_component(
    model: TCDynamicModel,
    rigid: RigidTransformation2D,
    config: TCConfig,
    train: ad.AnnData,
    start_time: float,
    target_time: float,
    train_times: np.ndarray,
) -> dict[str, object]:
    mask = np.isclose(train.obs[TIME_KEY].to_numpy(dtype=float), start_time)
    time_index = int(np.flatnonzero(np.isclose(train_times, start_time))[0])
    device = next(model.parameters()).device
    spatial = torch.as_tensor(
        np.asarray(train.obsm[SPATIAL_KEY][mask], dtype=np.float32), device=device
    )
    gene = torch.as_tensor(
        np.asarray(train.obsm[GENE_KEY][mask], dtype=np.float32), device=device
    )
    if config.use_alignment and time_index > 0:
        spatial = rigid(spatial, time_index)
    initial = torch.cat((spatial, gene), dim=1)
    log_weight = torch.zeros((initial.shape[0], 1), dtype=initial.dtype, device=device)
    action = torch.zeros_like(log_weight)
    times = torch.as_tensor([start_time, target_time], dtype=initial.dtype, device=device)
    options: dict[str, object] = {}
    if config.ode_method.lower() in {"rk4", "euler", "midpoint"}:
        options["options"] = {"step_size": config.rk4_step_size}
    rhs = WFRWrapper(
        model=model,
        spatial_dim=int(initial.shape[1] - gene.shape[1]),
        alpha_exp=config.alpha_exp,
        alpha_gro=config.alpha_gro,
        use_growth=config.use_growth,
    )
    with torch.no_grad():
        state_path, weight_path, action_path = odeint(
            rhs,
            (initial, log_weight, action),
            times,
            method=config.ode_method,
            rtol=config.rtol,
            atol=config.atol,
            **options,
        )
    state = state_path[-1].detach().cpu().numpy().astype(np.float32)
    raw_weight = np.exp(
        weight_path[-1].detach().cpu().numpy().reshape(-1).astype(np.float64)
    )
    if not np.isfinite(state).all() or not np.isfinite(raw_weight).all():
        raise FloatingPointError("ODE integration produced non-finite values.")
    return {
        "state": state,
        "raw_weight": raw_weight.astype(np.float32),
        "weight": (raw_weight / raw_weight.sum()).astype(np.float32),
        "source_obs_id": train.obs_names[mask].astype(str).to_numpy(),
        "relative_mass": float(raw_weight.mean()),
        "action_mean": float(action_path[-1].mean().detach().cpu()),
    }


def inverse_transform(
    state: np.ndarray,
    train: ad.AnnData,
    preprocess_path: Path,
    spatial_dim: int,
) -> dict[str, np.ndarray]:
    with np.load(preprocess_path, allow_pickle=False) as fitted:
        if fitted["hvg_names"].astype(str).tolist() != train.var_names.astype(str).tolist():
            raise ValueError("Preprocessing model HVGs do not match the training H5AD.")
        pca_mean = fitted["pca_mean"].astype(np.float32)
        pca_components = fitted["pca_components"].astype(np.float32)
        gene_center = fitted["gene_center"].astype(np.float32)
        gene_scale = float(fitted["gene_scale"])
        spatial_scale = float(fitted["spatial_scale"])
    spatial_tc = state[:, :spatial_dim]
    gene_tc = state[:, spatial_dim:]
    pca_scores = gene_tc * gene_scale + gene_center
    log_expression = (pca_scores @ pca_components + pca_mean).astype(np.float32)
    return {
        "spatial_tc": spatial_tc,
        "gene_tc": gene_tc,
        "pca_scores": pca_scores.astype(np.float32),
        "log_expression": log_expression,
        "spatial_um": (spatial_tc * spatial_scale).astype(np.float32),
    }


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
    forward: dict[str, object],
    backward: dict[str, object],
    transformed: dict[str, np.ndarray],
    config: TCConfig,
    checkpoint_path: Path,
) -> None:
    method, regularizer = checkpoint_identity(config)

    alpha = float(fold["alpha"])
    forward_fraction = 1.0 - alpha
    backward_fraction = alpha
    forward_count = len(forward["source_obs_id"])
    backward_count = len(backward["source_obs_id"])
    weights = np.concatenate(
        (
            forward_fraction * np.asarray(forward["weight"], dtype=np.float64),
            backward_fraction * np.asarray(backward["weight"], dtype=np.float64),
        )
    )
    weights /= weights.sum()
    raw_weights = np.concatenate((forward["raw_weight"], backward["raw_weight"]))
    source_ids = np.concatenate((forward["source_obs_id"], backward["source_obs_id"]))
    directions = np.repeat(("forward", "backward"), (forward_count, backward_count))
    source_stages = np.repeat(
        (fold["source_stage"], fold["future_stage"]), (forward_count, backward_count)
    )
    source_times = np.repeat(
        (fold["source_time"], fold["future_time"]), (forward_count, backward_count)
    )
    obs = pd.DataFrame(
        {
            "source_obs_id": source_ids,
            "source_stage": source_stages,
            "source_time_tc": source_times,
            "inference_direction": directions,
            "target_stage": str(fold["target_stage"]),
            "target_time_tc": float(fold["target_time"]),
            "growth_weight_raw": raw_weights,
            "prediction_weight": weights.astype(np.float32),
        },
        index=pd.Index(
            [f"bidir_{fold['target_stage']}_{i:06d}" for i in range(weights.size)],
            name="prediction_id",
        ),
    )
    output = ad.AnnData(
        X=np.maximum(transformed["log_expression"], 0.0),
        obs=obs,
        var=train.var.copy(),
    )
    output.layers["pca_reconstruction_unclipped"] = transformed["log_expression"]
    output.obsm[GENE_KEY] = transformed["gene_tc"]
    output.obsm["X_pca"] = transformed["pca_scores"]
    output.obsm[SPATIAL_KEY] = transformed["spatial_tc"]
    output.obsm["X_spatial_predicted_um"] = transformed["spatial_um"]
    output.uns["prediction"] = {
        "method": method,
        "regularizer": regularizer,
        "lambda_tc": float(config.lambda_tc),
        "source_stage": str(fold["source_stage"]),
        "source_time_tc": float(fold["source_time"]),
        "future_stage": str(fold["future_stage"]),
        "future_time_tc": float(fold["future_time"]),
        "target_stage": str(fold["target_stage"]),
        "target_time_tc": float(fold["target_time"]),
        "time_alpha": alpha,
        "forward_mixture_fraction": forward_fraction,
        "backward_mixture_fraction": backward_fraction,
        "direction": "two_sided_forward_backward_distribution_mixture",
        "growth_enabled": bool(config.use_growth),
        "alignment_enabled": bool(config.use_alignment),
        "checkpoint": str(checkpoint_path),
        "test_expression_used_for_training": False,
        "test_spatial_coordinates_used_for_training": False,
        "test_distribution_used_for_prediction": False,
        "spatial_frame": "learned_training_reference_frame",
    }
    output.uns["tc_scaler"] = dict(train.uns["tc_scaler"])
    atomic_write_h5ad(output, path)


def main() -> int:
    args = parse_args()
    paths = {
        "train": args.train.resolve(),
        "test": args.test.resolve(),
        "checkpoint": args.checkpoint.resolve(),
        "preprocess": args.preprocess_model.resolve(),
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    output_dir = args.output_dir.resolve()
    prepare_output_directory(output_dir, args.force)
    configure_logging(output_dir)
    if args.cpu_threads <= 0:
        raise ValueError("--cpu-threads must be positive.")
    torch.set_num_threads(args.cpu_threads)
    device = choose_device(args.device)

    logging.info("Reading leakage-free training fold and held-out metadata")
    train = ad.read_h5ad(paths["train"])
    test = ad.read_h5ad(paths["test"])
    fold = validate_fold(train, test)
    logging.info(
        "Interpolation: %s (%.6f) -> %s (%.6f) <- %s (%.6f), alpha=%.6f",
        fold["source_stage"], fold["source_time"], fold["target_stage"],
        fold["target_time"], fold["future_stage"], fold["future_time"], fold["alpha"],
    )

    checkpoint = load_checkpoint(paths["checkpoint"], device)
    model, rigid, config = restore_model(checkpoint, fold, device)
    method, regularizer = checkpoint_identity(config)

    started = time.perf_counter()
    forward = integrate_component(
        model, rigid, config, train, float(fold["source_time"]),
        float(fold["target_time"]), np.asarray(fold["train_times"]),
    )
    backward = integrate_component(
        model, rigid, config, train, float(fold["future_time"]),
        float(fold["target_time"]), np.asarray(fold["train_times"]),
    )
    states = np.concatenate((forward["state"], backward["state"]), axis=0)
    transformed = inverse_transform(
        states, train, paths["preprocess"], int(fold["spatial_dim"])
    )
    prediction_path = output_dir / f"prediction_{fold['target_stage']}.h5ad"
    write_prediction(
        prediction_path, train, fold, forward, backward, transformed, config,
        paths["checkpoint"],
    )
    elapsed = time.perf_counter() - started
    alpha = float(fold["alpha"])
    final_weights = np.concatenate(
        ((1.0 - alpha) * forward["weight"], alpha * backward["weight"])
    )
    summary = {
        "method": method,
        "regularizer": regularizer,
        "lambda_tc": float(config.lambda_tc),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "device": str(device),
        "elapsed_seconds": elapsed,
        "fold": {
            key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in fold.items()
        },
        "forward": {
            "n_particles": len(forward["source_obs_id"]),
            "relative_mass": forward["relative_mass"],
            "action_mean": forward["action_mean"],
        },
        "backward": {
            "n_particles": len(backward["source_obs_id"]),
            "relative_mass": backward["relative_mass"],
            "action_mean": backward["action_mean"],
        },
        "mixture": {
            "forward_fraction": 1.0 - alpha,
            "backward_fraction": alpha,
            "effective_sample_size": float(1.0 / np.square(final_weights).sum()),
        },
        "leakage": {
            "test_expression_used": False,
            "test_spatial_coordinates_used": False,
            "test_distribution_used": False,
        },
    }
    with (output_dir / "prediction_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    logging.info(
        "Bidirectional prediction complete: particles=%d+%d, elapsed=%.2fs, output=%s",
        len(forward["source_obs_id"]), len(backward["source_obs_id"]), elapsed,
        prediction_path,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        logging.exception("ZESTA bidirectional stVCR inference failed")
        raise
