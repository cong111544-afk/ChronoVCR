#!/usr/bin/env python3
"""Train matched stVCR or ChronoVCR on a leakage-free ZESTA LOTO fold."""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from dataclasses import asdict
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
from torchdiffeq import odeint

from chronovcr.training import TCConfig, WFRWrapper, train_tc_stvcr

GENE_KEY = "X_gene_tc"
SPATIAL_KEY = "X_spatial_tc"
TIME_KEY = "time_tc"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit stVCR or ChronoVCR using only the training file of a ZESTA "
            "leave-one-time-point-out fold."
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
            "tc_results/zesta_loto/holdout_zf10/" "matched/trajectory/seed_20260815"
        ),
    )
    parser.add_argument(
        "--reg-type",
        required=True,
        choices=("none", "trajectory", "jvp", "isolated_spatial", "naive"),
        help=(
            "Regularizer to train. Use 'none' for matched original stVCR and "
            "'trajectory' for the primary ChronoVCR model."
        ),
    )
    parser.add_argument(
        "--lambda-tc",
        type=float,
        default=None,
        help="TC coefficient; defaults to 0 for none and 5 otherwise.",
    )
    parser.add_argument(
        "--tc-mode",
        choices=("both", "spatial", "gene"),
        default="both",
    )
    parser.add_argument("--tc-samples", type=int, default=24)
    parser.add_argument("--tc-pairs-per-epoch", type=int, default=2)
    parser.add_argument("--tc-warmup-epochs", type=int, default=5)
    parser.add_argument("--tc-ramp-epochs", type=int, default=10)
    parser.add_argument(
        "--alpha-exp",
        type=float,
        default=0.02,
        help=(
            "Relative transcriptional-state weight in the "
            "trajectory-level temporal penalty; default: 0.02."
        ),
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument(
        "--save-every",
        type=int,
        default=0,
        help=(
            "Save intermediate training checkpoints every N completed "
            "epochs; 0 disables intermediate checkpoints."
        ),
    )
    parser.add_argument("--num-samples", type=int, default=48)
    parser.add_argument("--seed", type=int, default=20260815)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--print-every", type=int, default=10)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument(
        "--no-growth",
        action="store_true",
        help="Disable the WFR growth field; not used for the primary baseline.",
    )
    parser.add_argument(
        "--no-alignment",
        action="store_true",
        help="Disable learned rigid alignment; not used for the primary baseline.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace known outputs in the run directory; no backup is created.",
    )
    return parser.parse_args()


def configure_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    handlers = [
        logging.StreamHandler(),
        logging.FileHandler(
            output_dir / "run.log",
            mode="w",
            encoding="utf-8",
        ),
    ]
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )


def prepare_output_directory(path: Path, force: bool) -> None:
    path.mkdir(parents=True, exist_ok=True)
    known_files = (
        "checkpoint_final.pt",
        "config.json",
        "history.csv",
        "prediction_zf10.h5ad",
        "run.log",
        "run_summary.json",
    )
    existing = [path / name for name in known_files if (path / name).exists()]
    existing.extend(sorted(path.glob("checkpoint_epoch_*.pt")))
    existing.extend(sorted(path.glob("prediction_*.h5ad")))
    existing = list(dict.fromkeys(existing))
    if existing and not force:
        names = ", ".join(item.name for item in existing[:6])
        raise FileExistsError(
            f"Run outputs already exist in {path}: {names}. "
            "Use --force to replace this run in place."
        )
    if force:
        for item in existing:
            if item.is_file():
                item.unlink()


def require_obsm(adata: ad.AnnData, key: str, columns: int) -> None:
    if key not in adata.obsm:
        raise KeyError(f"Missing obsm[{key!r}].")
    if adata.obsm[key].shape != (adata.n_obs, columns):
        raise ValueError(
            f"obsm[{key!r}] has shape {adata.obsm[key].shape}; "
            f"expected ({adata.n_obs}, {columns})."
        )
    values = np.asarray(adata.obsm[key], dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"obsm[{key!r}] contains non-finite values.")


def unique_string_values(frame: pd.DataFrame, column: str) -> set[str]:
    if column not in frame:
        raise KeyError(f"Missing observation column {column!r}.")
    return set(frame[column].astype(str))


def validate_fold(
    train: ad.AnnData,
    test: ad.AnnData,
) -> dict[str, object]:
    train_split = unique_string_values(train.obs, "split")
    test_split = unique_string_values(test.obs, "split")
    if train_split != {"train"}:
        raise ValueError(f"Training file has split values {train_split}.")
    if test_split != {"test"}:
        raise ValueError(f"Test file has split values {test_split}.")

    train_stages = unique_string_values(train.obs, "stage")
    test_stages = unique_string_values(test.obs, "stage")
    if len(test_stages) != 1:
        raise ValueError(f"Test file contains stages {sorted(test_stages)}.")
    target_stage = next(iter(test_stages))
    if target_stage in train_stages:
        raise ValueError(f"Held-out stage {target_stage} occurs in training data.")

    if train.var_names.astype(str).tolist() != test.var_names.astype(str).tolist():
        raise ValueError("Training and test HVG order differs.")
    if train.n_vars != 2000:
        raise ValueError(f"Expected 2,000 HVGs, found {train.n_vars:,}.")

    gene_dim = int(train.obsm[GENE_KEY].shape[1])
    spatial_dim = int(train.obsm[SPATIAL_KEY].shape[1])
    require_obsm(train, GENE_KEY, gene_dim)
    require_obsm(test, GENE_KEY, gene_dim)
    require_obsm(train, SPATIAL_KEY, spatial_dim)
    require_obsm(test, SPATIAL_KEY, spatial_dim)
    if spatial_dim != 2:
        raise ValueError(f"Expected 2-D coordinates, found {spatial_dim} dimensions.")

    if TIME_KEY not in train.obs or TIME_KEY not in test.obs:
        raise KeyError(f"Both files must contain obs[{TIME_KEY!r}].")
    train_times = np.sort(train.obs[TIME_KEY].astype(float).unique())
    test_times = np.sort(test.obs[TIME_KEY].astype(float).unique())
    if train_times.size < 2:
        raise ValueError(
            f"Training file contains only {train_times.size} time point(s); "
            "at least two observed training times are required."
        )
    if test_times.size != 1:
        raise ValueError(f"Test file contains {test_times.size} time points.")
    target_time = float(test_times[0])
    earlier = train_times[train_times < target_time]
    later = train_times[train_times > target_time]
    if earlier.size == 0 or later.size == 0:
        raise ValueError(
            "The requested first baseline is interpolation, but the held-out "
            "time is not bracketed by observed training times."
        )
    source_time = float(earlier[-1])
    next_time = float(later[0])

    source_mask = np.isclose(train.obs[TIME_KEY].to_numpy(dtype=float), source_time)
    source_stages = set(train.obs.loc[source_mask, "stage"].astype(str))
    if len(source_stages) != 1:
        raise ValueError(
            f"Source time {source_time} maps to stages {sorted(source_stages)}."
        )

    zesta_metadata = train.uns.get("zesta_loto")
    generic_metadata = train.uns.get("loto_protocol")

    if zesta_metadata is not None:
        metadata = zesta_metadata
        if bool(metadata.get("all_91_sections_used", True)):
            raise ValueError("ZESTA training requires the representative-section fold.")
        protocol_namespace = "zesta_loto"

    elif generic_metadata is not None:
        metadata = generic_metadata

        if bool(
            metadata.get(
                "training_file_contains_holdout",
                True,
            )
        ):
            raise ValueError(
                "Generic LOTO training metadata does not certify "
                "that the held-out stage is absent from training."
            )

        protocol_namespace = "loto_protocol"

    else:
        raise KeyError(
            "Training H5AD is missing recognized LOTO provenance "
            "metadata: expected uns['zesta_loto'] or "
            "uns['loto_protocol']."
        )

    if metadata.get("file_role") != "model_training":
        raise ValueError("Training H5AD is not marked as model_training.")
    required_scaler_keys = {
        "gene_center",
        "gene_global_scale",
        "spatial_center",
        "spatial_scale",
        "time_original_min",
        "time_original_span",
    }
    scaler = train.uns.get("tc_scaler", {})
    missing_scaler_keys = sorted(required_scaler_keys.difference(scaler))
    if missing_scaler_keys:
        raise KeyError(f"Training H5AD tc_scaler is missing {missing_scaler_keys}.")

    return {
        "target_stage": target_stage,
        "target_time": target_time,
        "source_stage": next(iter(source_stages)),
        "source_time": source_time,
        "next_observed_time": next_time,
        "train_stages": sorted(train_stages),
        "train_times": train_times.tolist(),
        "gene_dim": gene_dim,
        "spatial_dim": spatial_dim,
    }


def resolve_device(requested: str) -> str | None:
    if requested == "auto":
        return None
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is unavailable.")
    return requested


def make_config(args: argparse.Namespace) -> TCConfig:
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive.")

    if args.save_every < 0:
        raise ValueError("--save-every cannot be negative.")
    if args.num_samples <= 1:
        raise ValueError("--num-samples must exceed one.")
    if args.cpu_threads <= 0:
        raise ValueError("--cpu-threads must be positive.")
    if args.tc_samples <= 1:
        raise ValueError("--tc-samples must exceed one.")
    if args.tc_pairs_per_epoch <= 0:
        raise ValueError("--tc-pairs-per-epoch must be positive.")
    if args.tc_warmup_epochs < 0 or args.tc_ramp_epochs < 0:
        raise ValueError("TC warmup and ramp epochs cannot be negative.")


    if args.alpha_exp <= 0:
        raise ValueError("--alpha-exp must be positive.")
    lambda_tc = (
        (0.0 if args.reg_type == "none" else 5.0)
        if args.lambda_tc is None
        else float(args.lambda_tc)
    )
    if args.reg_type == "none" and lambda_tc != 0.0:
        raise ValueError("--reg-type none requires --lambda-tc 0.")
    if args.reg_type != "none" and lambda_tc <= 0.0:
        raise ValueError("A TC regularizer requires --lambda-tc > 0.")
    return TCConfig(
        n_epochs=args.epochs,
        num_samples=args.num_samples,
        seed=args.seed,
        cpu_threads=args.cpu_threads,
        print_every=max(1, args.print_every),
        save_every=args.save_every,
        reg_type=args.reg_type,
        lambda_tc=lambda_tc,
        tc_mode=args.tc_mode,
        tc_samples=args.tc_samples,
        tc_pairs_per_epoch=args.tc_pairs_per_epoch,
        tc_warmup_epochs=args.tc_warmup_epochs,
        tc_ramp_epochs=args.tc_ramp_epochs,
        alpha_exp=float(args.alpha_exp),
        use_growth=not args.no_growth,
        use_alignment=not args.no_alignment,
        gene_key=GENE_KEY,
        spatial_key=SPATIAL_KEY,
        time_key=TIME_KEY,
    )


def method_identity(config: TCConfig) -> tuple[str, str]:
    """Return provenance labels that cannot silently relabel TC as baseline."""
    if config.reg_type == "none":
        if config.lambda_tc != 0.0:
            raise ValueError("Unregularized metadata requested with nonzero lambda_tc.")
        return "original_stVCR", "none"
    if config.lambda_tc <= 0.0:
        raise ValueError("TC metadata requested with non-positive lambda_tc.")
    return "ChronoVCR", config.reg_type


def integrate_prediction(
    model: torch.nn.Module,
    rigid: torch.nn.Module,
    train: ad.AnnData,
    fold: dict[str, object],
    config: TCConfig,
) -> dict[str, np.ndarray | float | int]:
    device = next(model.parameters()).device
    train_times = np.asarray(fold["train_times"], dtype=np.float32)
    source_time = float(fold["source_time"])
    target_time = float(fold["target_time"])
    source_index = int(np.flatnonzero(np.isclose(train_times, source_time))[0])
    source_mask = np.isclose(
        train.obs[TIME_KEY].to_numpy(dtype=np.float32),
        source_time,
    )

    spatial = torch.as_tensor(
        np.asarray(train.obsm[SPATIAL_KEY][source_mask], dtype=np.float32),
        device=device,
    )
    gene = torch.as_tensor(
        np.asarray(train.obsm[GENE_KEY][source_mask], dtype=np.float32),
        device=device,
    )
    if config.use_alignment and source_index > 0:
        spatial = rigid(spatial, source_index)
    initial_state = torch.cat((spatial, gene), dim=1)
    initial_log_weight = torch.zeros(
        (initial_state.shape[0], 1),
        dtype=initial_state.dtype,
        device=device,
    )
    initial_action = torch.zeros_like(initial_log_weight)
    integration_times = torch.as_tensor(
        [source_time, target_time],
        dtype=initial_state.dtype,
        device=device,
    )

    options: dict[str, object] = {}
    if config.ode_method.lower() in {"rk4", "euler", "midpoint"}:
        options["options"] = {"step_size": config.rk4_step_size}
    rhs = WFRWrapper(
        model=model,
        spatial_dim=int(fold["spatial_dim"]),
        alpha_exp=config.alpha_exp,
        alpha_gro=config.alpha_gro,
        use_growth=config.use_growth,
    )
    model.eval()
    rigid.eval()
    with torch.no_grad():
        states, log_weights, actions = odeint(
            rhs,
            (initial_state, initial_log_weight, initial_action),
            integration_times,
            method=config.ode_method,
            rtol=config.rtol,
            atol=config.atol,
            **options,
        )

    predicted = states[-1].detach().cpu().numpy().astype(np.float32)
    log_weight = log_weights[-1].detach().cpu().numpy().ravel()
    raw_weight = np.exp(log_weight.astype(np.float64))
    if not np.isfinite(predicted).all() or not np.isfinite(raw_weight).all():
        raise FloatingPointError("Prediction contains non-finite values.")
    if np.any(raw_weight <= 0) or raw_weight.sum() <= 0:
        raise FloatingPointError("Prediction produced invalid growth weights.")
    normalized_weight = raw_weight / raw_weight.sum()

    source_obs_names = train.obs_names[source_mask].astype(str).to_numpy()
    return {
        "state": predicted,
        "raw_weight": raw_weight.astype(np.float32),
        "normalized_weight": normalized_weight.astype(np.float32),
        "source_obs_names": source_obs_names,
        "source_index": source_index,
        "action_mean": float(actions[-1].mean().detach().cpu()),
        "relative_mass": float(raw_weight.mean()),
    }


def inverse_prediction(
    predicted_state: np.ndarray,
    train: ad.AnnData,
    preprocess_model_path: Path,
    spatial_dim: int,
) -> dict[str, np.ndarray]:
    if not preprocess_model_path.is_file():
        raise FileNotFoundError(preprocess_model_path)
    with np.load(preprocess_model_path, allow_pickle=False) as fitted:
        hvg_names = fitted["hvg_names"].astype(str).tolist()
        pca_mean = fitted["pca_mean"].astype(np.float32)
        pca_components = fitted["pca_components"].astype(np.float32)
        gene_center = fitted["gene_center"].astype(np.float32)
        gene_scale = float(fitted["gene_scale"])
        spatial_scale = float(fitted["spatial_scale"])

    if hvg_names != train.var_names.astype(str).tolist():
        raise ValueError("Preprocessing model HVGs do not match training H5AD.")
    gene_tc = predicted_state[:, spatial_dim:]
    spatial_tc = predicted_state[:, :spatial_dim]
    pca_scores = gene_tc * gene_scale + gene_center
    reconstructed = pca_scores @ pca_components + pca_mean
    reconstructed = reconstructed.astype(np.float32)
    reconstructed_clipped = np.maximum(reconstructed, 0.0).astype(np.float32)
    spatial_um = (spatial_tc * spatial_scale).astype(np.float32)
    if not all(
        np.isfinite(array).all() for array in (pca_scores, reconstructed, spatial_um)
    ):
        raise FloatingPointError("Inverse-transformed prediction is non-finite.")
    return {
        "gene_tc": gene_tc,
        "spatial_tc": spatial_tc,
        "pca_scores": pca_scores,
        "log_expression": reconstructed,
        "log_expression_clipped": reconstructed_clipped,
        "spatial_um": spatial_um,
    }


def write_prediction(
    path: Path,
    train: ad.AnnData,
    fold: dict[str, object],
    prediction: dict[str, np.ndarray | float | int],
    inverse: dict[str, np.ndarray],
    config: TCConfig,
) -> None:
    method, regularizer = method_identity(config)
    n_prediction = inverse["gene_tc"].shape[0]
    obs = pd.DataFrame(
        {
            "source_obs_id": prediction["source_obs_names"],
            "source_stage": str(fold["source_stage"]),
            "source_time_tc": float(fold["source_time"]),
            "target_stage": str(fold["target_stage"]),
            "target_time_tc": float(fold["target_time"]),
            "prediction_weight_raw": prediction["raw_weight"],
            "prediction_weight": prediction["normalized_weight"],
        },
        index=pd.Index(
            [
                f"pred_{fold['target_stage']}_{index:06d}"
                for index in range(n_prediction)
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
    output.obsm["X_gene_tc"] = inverse["gene_tc"]
    output.obsm["X_pca"] = inverse["pca_scores"]
    output.obsm["X_spatial_tc"] = inverse["spatial_tc"]
    output.obsm["X_spatial_predicted_um"] = inverse["spatial_um"]
    output.uns["prediction"] = {
        "metadata_schema_version": 1,
        "method": method,
        "regularizer": regularizer,
        "lambda_tc": float(config.lambda_tc),
        "tc_mode": str(config.tc_mode),
        "source_stage": str(fold["source_stage"]),
        "source_time_tc": float(fold["source_time"]),
        "target_stage": str(fold["target_stage"]),
        "target_time_tc": float(fold["target_time"]),
        "next_observed_time_tc": float(fold["next_observed_time"]),
        "direction": "forward_from_nearest_observed_predecessor",
        "n_source_observations": int(n_prediction),
        "relative_predicted_mass": float(prediction["relative_mass"]),
        "action_mean": float(prediction["action_mean"]),
        "growth_enabled": bool(config.use_growth),
        "alignment_enabled": bool(config.use_alignment),
        "test_expression_used_for_training": False,
        "test_spatial_coordinates_used_for_training": False,
        "test_distribution_used_for_prediction": False,
        "spatial_frame": "learned_training_reference_frame",
    }
    output.uns["tc_scaler"] = dict(train.uns["tc_scaler"])

    partial = path.with_name(f"{path.stem}.partial{path.suffix}")
    if partial.exists():
        partial.unlink()
    output.write_h5ad(partial, compression="gzip")
    os.replace(partial, path)


def write_summary(
    path: Path,
    args: argparse.Namespace,
    fold: dict[str, object],
    config: TCConfig,
    history: pd.DataFrame,
    prediction: dict[str, np.ndarray | float | int],
    model: torch.nn.Module,
    elapsed_seconds: float,
    n_training_observations: int,
    n_heldout_observations: int,
) -> None:
    final_row = history.iloc[-1].to_dict()
    method, regularizer = method_identity(config)
    summary = {
        "metadata_schema_version": 1,
        "method": method,
        "regularizer": regularizer,
        "seed": args.seed,
        "device": str(next(model.parameters()).device),
        "elapsed_seconds": elapsed_seconds,
        "n_model_parameters": int(
            sum(parameter.numel() for parameter in model.parameters())
        ),
        "n_epochs": int(config.n_epochs),
        "n_training_observations": int(n_training_observations),
        "n_heldout_observations": int(n_heldout_observations),
        "fold": fold,
        "final_training_metrics": {
            key: float(value) for key, value in final_row.items() if key != "epoch"
        },
        "prediction": {
            "n_particles": int(len(prediction["raw_weight"])),
            "relative_mass": float(prediction["relative_mass"]),
            "action_mean": float(prediction["action_mean"]),
            "effective_sample_size": float(
                1.0
                / np.square(
                    np.asarray(prediction["normalized_weight"], dtype=np.float64)
                ).sum()
            ),
        },
        "config": asdict(config),
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def main() -> int:
    args = parse_args()
    train_path = args.train.resolve()
    test_path = args.test.resolve()
    preprocess_model_path = args.preprocess_model.resolve()
    output_dir = args.output_dir.resolve()

    for path in (train_path, test_path, preprocess_model_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    prepare_output_directory(output_dir, args.force)
    configure_logging(output_dir)

    logging.info("Loading training fold: %s", train_path)
    train = ad.read_h5ad(train_path)
    logging.info("Loading held-out target for metadata validation: %s", test_path)
    test = ad.read_h5ad(test_path)
    fold = validate_fold(train, test)
    logging.info(
        "Leakage check passed: train stages=%s; held out=%s",
        ",".join(fold["train_stages"]),
        fold["target_stage"],
    )
    logging.info(
        "Prediction interval: %s (t=%.6f) -> %s (t=%.6f), bracketed by %.6f",
        fold["source_stage"],
        fold["source_time"],
        fold["target_stage"],
        fold["target_time"],
        fold["next_observed_time"],
    )

    config = make_config(args)
    requested_device = resolve_device(args.device)
    start = time.perf_counter()
    model, rigid, history = train_tc_stvcr(
        adata=train,
        output_dir=output_dir,
        config=config,
        device=requested_device,
    )
    elapsed = time.perf_counter() - start

    prediction = integrate_prediction(
        model=model,
        rigid=rigid,
        train=train,
        fold=fold,
        config=config,
    )
    inverse = inverse_prediction(
        predicted_state=np.asarray(prediction["state"], dtype=np.float32),
        train=train,
        preprocess_model_path=preprocess_model_path,
        spatial_dim=int(fold["spatial_dim"]),
    )
    prediction_path = output_dir / f"prediction_{fold['target_stage']}.h5ad"
    write_prediction(
        path=prediction_path,
        train=train,
        fold=fold,
        prediction=prediction,
        inverse=inverse,
        config=config,
    )

    # Add the actual count only after training; it is descriptive metadata.
    summary_path = output_dir / "run_summary.json"
    write_summary(
        path=summary_path,
        args=args,
        fold=fold,
        config=config,
        history=history,
        prediction=prediction,
        model=model,
        elapsed_seconds=elapsed,
        n_training_observations=train.n_obs,
        n_heldout_observations=test.n_obs,
    )
    with summary_path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)

    logging.info(
        "%s complete: epochs=%d, elapsed=%.1fs, prediction=%s",
        summary["method"],
        config.n_epochs,
        elapsed,
        prediction_path,
    )
    logging.info(
        "Prediction particles=%d, relative mass=%.4f, ESS=%.1f",
        len(prediction["raw_weight"]),
        prediction["relative_mass"],
        summary["prediction"]["effective_sample_size"],
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        logging.exception("ZESTA matched stVCR/ChronoVCR run failed")
        raise
