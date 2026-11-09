#!/usr/bin/env python3
"""Prepare leakage-free 2-D ZESTA leave-one-time-point-out folds.

The input is the official combined H5AD containing one representative sagittal
section at each developmental stage.  Training and held-out observations are
written to separate files so the held-out stage cannot be passed accidentally
to the model-fitting routine.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.decomposition import PCA


STAGES = (
    ("zf3", 3.3),
    ("zf5", 5.25),
    ("zf10", 10.0),
    ("zf12", 12.0),
    ("zf18", 18.0),
    ("zf24", 24.0),
)
STAGE_ORDER = tuple(stage for stage, _ in STAGES)
STAGE_TO_TIME = dict(STAGES)
INTERPOLATION_STAGES = frozenset(("zf5", "zf10", "zf12", "zf18"))

COUNTS_LAYER = "counts"
TIME_COLUMN = "time"
SECTION_COLUMN = "slice"
SPATIAL_COLUMNS = ("spatial_x", "spatial_y")
DNB_PITCH_UM = 0.715
EXPECTED_OBSERVATIONS = 13_166


@dataclass
class Snapshot:
    stage: str
    time_hpf: float
    section: str
    counts: sparse.csr_matrix
    log_expression: sparse.csr_matrix
    obs: pd.DataFrame
    spatial_centered_um: np.ndarray
    spatial_center_dnb: np.ndarray

    @property
    def n_obs(self) -> int:
        return int(self.obs.shape[0])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a leakage-free ZESTA LOTO fold from one official "
            "representative 2-D section per developmental stage."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/ZESTA/spatial_sixtime_slice_stereoseq.h5ad"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/ZESTA/loto"),
    )
    holdout_group = parser.add_mutually_exclusive_group(required=True)
    holdout_group.add_argument("--holdout", choices=STAGE_ORDER)
    holdout_group.add_argument("--all-folds", action="store_true")
    parser.add_argument("--n-hvg", type=int, default=2000)
    parser.add_argument("--n-components", type=int, default=40)
    parser.add_argument(
        "--max-fit-per-stage",
        type=int,
        default=10_000,
        help=(
            "Maximum observations per training stage for the "
            "stage-balanced PCA and scaler fit."
        ),
    )
    parser.add_argument("--target-sum", type=float, default=10_000.0)
    parser.add_argument("--seed", type=int, default=20260815)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace the existing fold in place. No backup is created.",
    )
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def to_csr(matrix) -> sparse.csr_matrix:
    if hasattr(matrix, "to_memory"):
        matrix = matrix.to_memory()
    if sparse.issparse(matrix):
        result = matrix.tocsr().astype(np.float32)
    else:
        result = sparse.csr_matrix(np.asarray(matrix, dtype=np.float32))
    result.eliminate_zeros()
    return result


def parse_time_hpf(value: object) -> float:
    match = re.search(r"[-+]?\d*\.?\d+", str(value))
    if match is None:
        raise ValueError(f"Cannot parse developmental time from {value!r}")
    return float(match.group(0))


def stage_from_time(time_hpf: float, tolerance: float = 1e-6) -> str:
    differences = {
        stage: abs(time_hpf - expected)
        for stage, expected in STAGES
    }
    stage = min(differences, key=differences.get)
    if differences[stage] > tolerance:
        raise ValueError(
            f"Unexpected developmental time {time_hpf}; expected "
            f"{[time for _, time in STAGES]}"
        )
    return stage


def normalize_log1p(
    counts: sparse.csr_matrix,
    target_sum: float,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    library_size = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
    if np.any(library_size <= 0) or not np.isfinite(library_size).all():
        raise ValueError("Counts contain an empty or non-finite observation.")

    scale = (target_sum / library_size).astype(np.float32)
    expression = sparse.diags(scale).dot(counts).tocsr()
    expression.data = np.log1p(expression.data).astype(np.float32)
    expression.eliminate_zeros()
    return expression, library_size


def load_snapshots(
    path: Path,
    target_sum: float,
) -> tuple[dict[str, Snapshot], list[str]]:
    logging.info("Reading %s", path)
    adata = ad.read_h5ad(path, backed="r")
    try:
        if COUNTS_LAYER not in adata.layers:
            raise KeyError(f"Missing layer {COUNTS_LAYER!r} in {path.name}")
        required_obs = [
            TIME_COLUMN,
            SECTION_COLUMN,
            *SPATIAL_COLUMNS,
            "nCount_RNA",
            "nFeature_RNA",
        ]
        missing = [column for column in required_obs if column not in adata.obs]
        if missing:
            raise KeyError(f"Missing observation columns: {missing}")
        if not adata.obs_names.is_unique:
            raise ValueError("Observation names are not unique.")
        if not adata.var_names.is_unique:
            raise ValueError("Gene names are not unique.")

        obs = adata.obs.copy()
        genes = adata.var_names.astype(str).tolist()
        counts = to_csr(adata.layers[COUNTS_LAYER])
    finally:
        adata.file.close()

    if obs.shape[0] != EXPECTED_OBSERVATIONS:
        raise ValueError(
            f"Combined ZESTA file contains {obs.shape[0]:,} observations; "
            f"expected {EXPECTED_OBSERVATIONS:,}."
        )
    if counts.shape != (obs.shape[0], len(genes)):
        raise ValueError("Counts shape is inconsistent with obs/var metadata.")

    log_expression, library_size = normalize_log1p(counts, target_sum)
    recorded_library_size = pd.to_numeric(
        obs["nCount_RNA"], errors="raise"
    ).to_numpy(dtype=np.float64)
    maximum_difference = float(
        np.max(np.abs(library_size - recorded_library_size))
    )
    if maximum_difference > 1e-5:
        raise ValueError(
            "Counts do not reproduce nCount_RNA; maximum absolute "
            f"difference is {maximum_difference}."
        )

    parsed_times = obs[TIME_COLUMN].map(parse_time_hpf).to_numpy(np.float64)
    stages = np.asarray([stage_from_time(value) for value in parsed_times])
    obs["stage"] = stages
    obs["biological_time_hpf"] = [STAGE_TO_TIME[stage] for stage in stages]

    snapshots: dict[str, Snapshot] = {}
    for stage in STAGE_ORDER:
        row_index = np.flatnonzero(stages == stage)
        if row_index.size == 0:
            raise ValueError(f"No observations found for {stage}.")
        stage_obs = obs.iloc[row_index].copy()
        sections = stage_obs[SECTION_COLUMN].astype(str).unique()
        if sections.size != 1:
            raise ValueError(
                f"{stage} contains {sections.size} sections in the combined "
                "file; exactly one representative section is required."
            )

        coordinates_dnb = stage_obs.loc[:, SPATIAL_COLUMNS].to_numpy(
            dtype=np.float64
        )
        center_dnb = coordinates_dnb.mean(axis=0)
        centered_um = (
            (coordinates_dnb - center_dnb) * DNB_PITCH_UM
        ).astype(np.float32)
        if not np.isfinite(centered_um).all():
            raise ValueError(f"Non-finite spatial coordinates in {stage}.")

        original_names = stage_obs.index.astype(str)
        stage_obs.insert(0, "original_obs_name", original_names)
        stage_obs.index = pd.Index(
            [f"{stage}:{name}" for name in original_names],
            name="obs_id",
        )
        stage_obs["stage"] = stage
        stage_obs["biological_time_hpf"] = STAGE_TO_TIME[stage]
        stage_obs["sample_id"] = f"{stage}_slice_{sections[0]}"

        snapshots[stage] = Snapshot(
            stage=stage,
            time_hpf=STAGE_TO_TIME[stage],
            section=str(sections[0]),
            counts=counts[row_index],
            log_expression=log_expression[row_index],
            obs=stage_obs,
            spatial_centered_um=centered_um,
            spatial_center_dnb=center_dnb,
        )
        logging.info(
            "%s: %.2f hpf, section %s, %d observations",
            stage,
            STAGE_TO_TIME[stage],
            sections[0],
            row_index.size,
        )

    if sum(snapshot.n_obs for snapshot in snapshots.values()) != obs.shape[0]:
        raise RuntimeError("Stage partition does not cover every observation.")
    return snapshots, genes


def balanced_fit_indices(
    snapshots: dict[str, Snapshot],
    train_stages: list[str],
    maximum_per_stage: int,
    seed: int,
) -> tuple[dict[str, np.ndarray], int]:
    if maximum_per_stage <= 0:
        raise ValueError("--max-fit-per-stage must be positive.")
    fit_per_stage = min(
        maximum_per_stage,
        min(snapshots[stage].n_obs for stage in train_stages),
    )
    selected: dict[str, np.ndarray] = {}
    for offset, stage in enumerate(train_stages):
        generator = np.random.default_rng(seed + 1009 * offset)
        selected[stage] = np.sort(
            generator.choice(
                snapshots[stage].n_obs,
                size=fit_per_stage,
                replace=False,
            )
        )
    return selected, fit_per_stage


def fit_hvgs(
    snapshots: dict[str, Snapshot],
    train_stages: list[str],
    genes: list[str],
    n_hvg: int,
) -> tuple[np.ndarray, list[str]]:
    if n_hvg <= 0 or n_hvg > len(genes):
        raise ValueError(
            f"--n-hvg must be between 1 and {len(genes):,}."
        )

    expression = sparse.vstack(
        [snapshots[stage].log_expression for stage in train_stages],
        format="csr",
    )
    batch = np.concatenate(
        [
            np.repeat(stage, snapshots[stage].n_obs)
            for stage in train_stages
        ]
    )
    fit_data = ad.AnnData(
        X=expression,
        obs=pd.DataFrame(
            {"stage": batch},
            index=[f"fit_{index}" for index in range(expression.shape[0])],
        ),
    )
    fit_data.var_names = pd.Index(genes)

    logging.info(
        "Selecting %d HVGs from %d training observations only",
        n_hvg,
        expression.shape[0],
    )
    sc.pp.highly_variable_genes(
        fit_data,
        n_top_genes=n_hvg,
        flavor="cell_ranger",
        batch_key="stage",
        subset=False,
        inplace=True,
    )
    mask = fit_data.var["highly_variable"].to_numpy(dtype=bool)
    hvg_index = np.flatnonzero(mask)
    if hvg_index.size != n_hvg:
        rank = fit_data.var["highly_variable_rank"].to_numpy(dtype=float)
        rank = np.where(np.isfinite(rank), rank, np.inf)
        hvg_index = np.argsort(rank, kind="stable")[:n_hvg]
    hvg_index = np.sort(hvg_index.astype(np.int64))
    hvg_names = [genes[index] for index in hvg_index]
    if len(set(hvg_names)) != n_hvg:
        raise RuntimeError("HVG selection produced duplicate genes.")
    return hvg_index, hvg_names


def fit_pca(
    snapshots: dict[str, Snapshot],
    train_stages: list[str],
    selected: dict[str, np.ndarray],
    hvg_index: np.ndarray,
    n_components: int,
    seed: int,
) -> PCA:
    n_fit = sum(selected[stage].size for stage in train_stages)
    if n_components <= 0:
        raise ValueError("--n-components must be positive.")
    if n_components >= min(n_fit, hvg_index.size):
        raise ValueError(
            "--n-components must be smaller than both the number of "
            "balanced fit observations and the number of HVGs."
        )

    fit_expression = sparse.vstack(
        [
            snapshots[stage].log_expression[selected[stage]][:, hvg_index]
            for stage in train_stages
        ],
        format="csr",
    )
    dense = fit_expression.toarray().astype(np.float32, copy=False)
    logging.info(
        "Fitting %d-component PCA to stage-balanced matrix %s",
        n_components,
        dense.shape,
    )
    pca = PCA(
        n_components=n_components,
        svd_solver="randomized",
        random_state=seed,
    )
    pca.fit(dense)
    return pca


def transform_pca(
    expression: sparse.csr_matrix,
    hvg_index: np.ndarray,
    pca: PCA,
) -> np.ndarray:
    scores = expression[:, hvg_index].dot(pca.components_.T)
    scores = np.asarray(scores, dtype=np.float32)
    scores -= pca.mean_.dot(pca.components_.T).astype(np.float32)
    if not np.isfinite(scores).all():
        raise ValueError("PCA transform produced non-finite scores.")
    return scores


def fit_vector_scaler(arrays: list[np.ndarray]) -> tuple[np.ndarray, float]:
    matrix = np.concatenate(arrays, axis=0).astype(np.float64, copy=False)
    center = matrix.mean(axis=0)
    scale = float(np.sqrt(np.mean(np.square(matrix - center))))
    if not np.isfinite(scale) or scale <= 1e-8:
        raise ValueError(f"Invalid gene-state scale: {scale}")
    return center.astype(np.float32), scale


def fit_isotropic_scale(arrays: list[np.ndarray]) -> float:
    matrix = np.concatenate(arrays, axis=0).astype(np.float64, copy=False)
    scale = float(np.sqrt(np.mean(np.square(matrix))))
    if not np.isfinite(scale) or scale <= 1e-8:
        raise ValueError(f"Invalid spatial scale: {scale}")
    return scale


def make_output(
    included_stages: list[str],
    split: str,
    holdout: str,
    snapshots: dict[str, Snapshot],
    hvg_index: np.ndarray,
    hvg_names: list[str],
    pca_scores: dict[str, np.ndarray],
    pca: PCA,
    gene_center: np.ndarray,
    gene_scale: float,
    spatial_scale: float,
    fit_per_stage: int,
    args: argparse.Namespace,
) -> ad.AnnData:
    time_min = STAGES[0][1]
    time_max = STAGES[-1][1]
    time_span = time_max - time_min
    fold_type = (
        "interpolation" if holdout in INTERPOLATION_STAGES else "extrapolation"
    )

    obs_blocks = []
    expression_blocks = []
    count_blocks = []
    pca_blocks = []
    gene_blocks = []
    spatial_um_blocks = []
    spatial_tc_blocks = []

    for stage in included_stages:
        snapshot = snapshots[stage]
        stage_obs = snapshot.obs.copy()
        stage_obs["split"] = split
        stage_obs["fold"] = f"holdout_{holdout}"
        stage_obs["fold_type"] = fold_type
        stage_obs["time_input"] = snapshot.time_hpf
        stage_obs["time_tc"] = (snapshot.time_hpf - time_min) / time_span
        stage_obs["is_evaluation_only"] = split == "test"
        obs_blocks.append(stage_obs)

        expression_blocks.append(snapshot.log_expression[:, hvg_index])
        count_blocks.append(snapshot.counts[:, hvg_index])
        pca_blocks.append(pca_scores[stage])
        gene_blocks.append(
            ((pca_scores[stage] - gene_center) / gene_scale).astype(np.float32)
        )
        spatial_um_blocks.append(snapshot.spatial_centered_um)
        spatial_tc_blocks.append(
            (snapshot.spatial_centered_um / spatial_scale).astype(np.float32)
        )

    obs = pd.concat(obs_blocks, axis=0)
    var = pd.DataFrame(index=pd.Index(hvg_names, name="gene"))
    var["original_gene_index"] = hvg_index
    var["highly_variable"] = True

    output = ad.AnnData(
        X=sparse.vstack(expression_blocks, format="csr"),
        obs=obs,
        var=var,
    )
    output.layers["counts"] = sparse.vstack(count_blocks, format="csr")
    output.obsm["X_pca"] = np.concatenate(pca_blocks, axis=0)
    output.obsm["X_gene_tc"] = np.concatenate(gene_blocks, axis=0)
    output.obsm["X_spatial_um_centered"] = np.concatenate(
        spatial_um_blocks, axis=0
    )
    output.obsm["X_spatial_tc"] = np.concatenate(spatial_tc_blocks, axis=0)

    output.uns["zesta_loto"] = {
        "held_out_stage": holdout,
        "held_out_time_hpf": STAGE_TO_TIME[holdout],
        "fold_type": fold_type,
        "file_role": "model_training" if split == "train" else "evaluation_only",
        "included_stages": included_stages,
        "included_times_hpf": [STAGE_TO_TIME[stage] for stage in included_stages],
        "spatial_sampling": (
            "one_official_representative_sagittal_section_per_stage"
        ),
        "all_91_sections_used": False,
        "biological_replicates_per_stage": 1,
        "n_hvg": len(hvg_names),
        "hvg_method": "cell_ranger_training_stages_only_with_stage_batch",
        "pca_fit": "training_only_stage_balanced_without_replacement",
        "fit_observations_per_training_stage": fit_per_stage,
        "target_sum": args.target_sum,
        "seed": args.seed,
        "test_expression_used_for_fitting": False,
        "test_spatial_coordinates_used_for_scaling": False,
        "test_annotations_used_for_fitting": False,
    }
    output.uns["tc_scaler"] = {
        "source_gene_key": "training_only_log1p_HVG_PCA",
        "source_spatial_key": "X_spatial_um_centered",
        "source_time_key": "biological_time_hpf",
        "n_gene_components": int(pca.n_components_),
        "gene_scaling_method": "training_only_center_plus_global_scalar",
        "gene_center": gene_center.astype(float).tolist(),
        "gene_global_scale": float(gene_scale),
        "spatial_scaling_method": (
            "per_stage_center_then_training_only_global_isotropic_scalar"
        ),
        "spatial_center": [0.0, 0.0],
        "spatial_scale": float(spatial_scale),
        "dnb_pitch_um": DNB_PITCH_UM,
        "time_scaling_method": "fixed_dataset_range_linear",
        "time_original_min": time_min,
        "time_original_max": time_max,
        "time_original_span": time_span,
        "time_original_values": [time for _, time in STAGES],
        "time_scaled_values": [
            (time - time_min) / time_span for _, time in STAGES
        ],
        "pca_explained_variance_ratio_sum": float(
            pca.explained_variance_ratio_.sum()
        ),
    }
    return output


def write_h5ad_atomic(
    adata: ad.AnnData,
    path: Path,
    force: bool,
) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"Output exists: {path}; rerun with --force.")
    partial = path.with_name(f"{path.stem}.partial{path.suffix}")
    if partial.exists():
        partial.unlink()
    logging.info("Writing %s", path)
    adata.write_h5ad(partial, compression="gzip")
    os.replace(partial, path)


def validate_output(
    path: Path,
    expected_stages: set[str],
    expected_split: str,
    n_components: int,
    hvg_names: list[str],
) -> None:
    output = ad.read_h5ad(path, backed="r")
    try:
        observed_stages = set(output.obs["stage"].astype(str))
        observed_splits = set(output.obs["split"].astype(str))
        if observed_stages != expected_stages:
            raise ValueError(
                f"{path.name}: stages {sorted(observed_stages)} do not match "
                f"{sorted(expected_stages)}."
            )
        if observed_splits != {expected_split}:
            raise ValueError(
                f"{path.name}: unexpected split values {observed_splits}."
            )
        if output.var_names.astype(str).tolist() != hvg_names:
            raise ValueError(f"{path.name}: HVG order changed during writing.")
        for key in ("X_pca", "X_gene_tc"):
            if key not in output.obsm:
                raise KeyError(f"{path.name}: missing obsm[{key!r}].")
            if output.obsm[key].shape != (output.n_obs, n_components):
                raise ValueError(
                    f"{path.name}: invalid {key} shape {output.obsm[key].shape}."
                )
        for key in ("X_spatial_um_centered", "X_spatial_tc"):
            if key not in output.obsm:
                raise KeyError(f"{path.name}: missing obsm[{key!r}].")
            if output.obsm[key].shape != (output.n_obs, 2):
                raise ValueError(
                    f"{path.name}: invalid {key} shape {output.obsm[key].shape}."
                )
        if not np.isfinite(output.obs["time_tc"].to_numpy(float)).all():
            raise ValueError(f"{path.name}: non-finite normalized time.")
    finally:
        output.file.close()


def stage_qc_table(
    holdout: str,
    snapshots: dict[str, Snapshot],
    pca_scores: dict[str, np.ndarray],
    gene_center: np.ndarray,
    gene_scale: float,
    spatial_scale: float,
) -> pd.DataFrame:
    time_min = STAGES[0][1]
    time_span = STAGES[-1][1] - time_min
    rows = []
    for stage in STAGE_ORDER:
        snapshot = snapshots[stage]
        gene_tc = (pca_scores[stage] - gene_center) / gene_scale
        spatial_tc = snapshot.spatial_centered_um / spatial_scale
        rows.append(
            {
                "stage": stage,
                "split": "test" if stage == holdout else "train",
                "time_hpf": snapshot.time_hpf,
                "time_tc": (snapshot.time_hpf - time_min) / time_span,
                "representative_slice": snapshot.section,
                "n_obs": snapshot.n_obs,
                "spatial_center_x_dnb": snapshot.spatial_center_dnb[0],
                "spatial_center_y_dnb": snapshot.spatial_center_dnb[1],
                "spatial_radius_rms_um": float(
                    np.sqrt(np.mean(np.square(snapshot.spatial_centered_um)))
                ),
                "gene_tc_mean": float(gene_tc.mean()),
                "gene_tc_std": float(gene_tc.std()),
                "spatial_tc_mean": float(spatial_tc.mean()),
                "spatial_tc_std": float(spatial_tc.std()),
            }
        )
    return pd.DataFrame(rows)


def prepare_fold(
    holdout: str,
    snapshots: dict[str, Snapshot],
    genes: list[str],
    output_root: Path,
    args: argparse.Namespace,
) -> None:
    train_stages = [stage for stage in STAGE_ORDER if stage != holdout]
    selected, fit_per_stage = balanced_fit_indices(
        snapshots,
        train_stages,
        args.max_fit_per_stage,
        args.seed,
    )
    hvg_index, hvg_names = fit_hvgs(
        snapshots,
        train_stages,
        genes,
        args.n_hvg,
    )
    pca = fit_pca(
        snapshots,
        train_stages,
        selected,
        hvg_index,
        args.n_components,
        args.seed,
    )
    pca_scores = {
        stage: transform_pca(
            snapshots[stage].log_expression,
            hvg_index,
            pca,
        )
        for stage in STAGE_ORDER
    }
    gene_center, gene_scale = fit_vector_scaler(
        [pca_scores[stage][selected[stage]] for stage in train_stages]
    )
    spatial_scale = fit_isotropic_scale(
        [
            snapshots[stage].spatial_centered_um[selected[stage]]
            for stage in train_stages
        ]
    )

    train_output = make_output(
        included_stages=train_stages,
        split="train",
        holdout=holdout,
        snapshots=snapshots,
        hvg_index=hvg_index,
        hvg_names=hvg_names,
        pca_scores=pca_scores,
        pca=pca,
        gene_center=gene_center,
        gene_scale=gene_scale,
        spatial_scale=spatial_scale,
        fit_per_stage=fit_per_stage,
        args=args,
    )
    test_output = make_output(
        included_stages=[holdout],
        split="test",
        holdout=holdout,
        snapshots=snapshots,
        hvg_index=hvg_index,
        hvg_names=hvg_names,
        pca_scores=pca_scores,
        pca=pca,
        gene_center=gene_center,
        gene_scale=gene_scale,
        spatial_scale=spatial_scale,
        fit_per_stage=fit_per_stage,
        args=args,
    )

    fold_dir = output_root / f"holdout_{holdout}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    train_path = fold_dir / "zesta_loto.h5ad"
    test_path = fold_dir / "zesta_loto_test.h5ad"
    write_h5ad_atomic(train_output, train_path, args.force)
    write_h5ad_atomic(test_output, test_path, args.force)

    validate_output(
        train_path,
        set(train_stages),
        "train",
        args.n_components,
        hvg_names,
    )
    validate_output(
        test_path,
        {holdout},
        "test",
        args.n_components,
        hvg_names,
    )

    (fold_dir / "hvg_genes.txt").write_text(
        "".join(f"{gene}\n" for gene in hvg_names),
        encoding="utf-8",
    )
    np.savez_compressed(
        fold_dir / "preprocess_model.npz",
        hvg_index=hvg_index,
        hvg_names=np.asarray(hvg_names),
        pca_mean=pca.mean_.astype(np.float32),
        pca_components=pca.components_.astype(np.float32),
        pca_explained_variance=pca.explained_variance_.astype(np.float32),
        pca_explained_variance_ratio=(
            pca.explained_variance_ratio_.astype(np.float32)
        ),
        gene_center=gene_center,
        gene_scale=np.asarray(gene_scale, dtype=np.float32),
        spatial_scale=np.asarray(spatial_scale, dtype=np.float32),
        dnb_pitch_um=np.asarray(DNB_PITCH_UM, dtype=np.float32),
        time_min=np.asarray(STAGES[0][1], dtype=np.float64),
        time_max=np.asarray(STAGES[-1][1], dtype=np.float64),
    )

    qc = stage_qc_table(
        holdout,
        snapshots,
        pca_scores,
        gene_center,
        gene_scale,
        spatial_scale,
    )
    qc.to_csv(fold_dir / "stage_qc.tsv", sep="\t", index=False)

    metadata = {
        "input_h5ad": str(args.input.resolve()),
        "train_h5ad": str(train_path.resolve()),
        "test_h5ad": str(test_path.resolve()),
        "held_out_stage": holdout,
        "held_out_time_hpf": STAGE_TO_TIME[holdout],
        "fold_type": (
            "interpolation"
            if holdout in INTERPOLATION_STAGES
            else "extrapolation"
        ),
        "train_stages": train_stages,
        "train_times_hpf": [STAGE_TO_TIME[stage] for stage in train_stages],
        "n_train_observations": int(train_output.n_obs),
        "n_test_observations": int(test_output.n_obs),
        "n_input_genes": len(genes),
        "n_hvg": len(hvg_names),
        "n_components": args.n_components,
        "fit_observations_per_training_stage": fit_per_stage,
        "pca_explained_variance_ratio_sum": float(
            pca.explained_variance_ratio_.sum()
        ),
        "gene_scale": gene_scale,
        "spatial_scale_um": spatial_scale,
        "representative_sections": {
            stage: snapshots[stage].section for stage in STAGE_ORDER
        },
        "training_file_contains_holdout": False,
        "test_information_used_for_fitting": False,
        "all_91_sections_used": False,
        "biological_replication_claim_allowed": False,
    }
    with (fold_dir / "preprocess.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    logging.info(
        "Prepared holdout %s: train=%d, test=%d, PCA variance=%.4f",
        holdout,
        train_output.n_obs,
        test_output.n_obs,
        metadata["pca_explained_variance_ratio_sum"],
    )


def main() -> int:
    args = parse_args()
    configure_logging()
    input_path = args.input.resolve()
    output_root = args.output_dir.resolve()

    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if args.target_sum <= 0:
        raise ValueError("--target-sum must be positive.")
    if args.n_hvg <= args.n_components:
        raise ValueError("--n-hvg must be greater than --n-components.")

    snapshots, genes = load_snapshots(input_path, args.target_sum)
    holdouts = list(STAGE_ORDER) if args.all_folds else [args.holdout]
    output_root.mkdir(parents=True, exist_ok=True)
    for holdout in holdouts:
        prepare_fold(
            holdout,
            snapshots,
            genes,
            output_root,
            args,
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        logging.exception("ZESTA representative-section LOTO preparation failed")
        raise
