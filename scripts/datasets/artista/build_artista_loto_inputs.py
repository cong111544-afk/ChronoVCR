#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from scripts.datasets.zesta import prepare_zesta_loto as zprep

STAGES = (
    ("2DPI", 2.0),
    ("5DPI", 5.0),
    ("10DPI", 10.0),
    ("15DPI", 15.0),
    ("20DPI", 20.0),
)

STAGE_ORDER = tuple(stage for stage, _ in STAGES)
STAGE_TO_TIME = dict(STAGES)

FILES = {
    "2DPI": (
        "2DPI_1.h5ad",
        "2DPI_2.h5ad",
        "2DPI_3.h5ad",
    ),
    "5DPI": (
        "5DPI_1.h5ad",
        "5DPI_2.h5ad",
        "5DPI_3.h5ad",
    ),
    "10DPI": (
        "10DPI_1.h5ad",
        "10DPI_2.h5ad",
        "10DPI_3.h5ad",
    ),
    "15DPI": (
        "15DPI_1.h5ad",
        "15DPI_2.h5ad",
        "15DPI_3.h5ad",
        "15DPI_4.h5ad",
    ),
    "20DPI": (
        "20DPI_1.h5ad",
        "20DPI_2.h5ad",
        "20DPI_3.h5ad",
    ),
}

HOLDOUTS = (
    "5DPI",
    "10DPI",
    "15DPI",
)

N_HVG = 2000
N_COMPONENTS = 40
TARGET_SUM = 1.0e4
MAX_FIT_PER_STAGE = 2000
SEED = 20260815

EXPECTED_SOURCE_OBS = 150228
EXPECTED_COMMON_GENES = 17656

EXPECTED_RETAINED = {
    "2DPI": 24598,
    "5DPI": 24656,
    "10DPI": 29040,
    "15DPI": 39103,
    "20DPI": 32826,
}

EXPECTED_EXCLUSIONS = {
    ("10DPI_1.h5ad", "CELL.91013"),
    ("10DPI_1.h5ad", "CELL.95213"),
    ("20DPI_2.h5ad", "CELL.20800"),
    ("20DPI_2.h5ad", "CELL.21076"),
    ("20DPI_2.h5ad", "CELL.2822"),
}

KEEP_OBS = (
    "Batch",
    "inj_uninj",
    "D_V",
    "inj_M_L",
    "Annotation",
    "seurat_clusters",
    "spatial_leiden_e30_s8",
)


@dataclass
class Snapshot:
    stage: str
    time_dpi: float
    log_expression: sparse.csr_matrix
    spatial_centered: np.ndarray
    obs: pd.DataFrame
    n_raw: int
    n_excluded: int
    n_sections: int

    @property
    def n_obs(self) -> int:
        return int(self.log_expression.shape[0])


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build frozen ARTISTA three-fold LOTO inputs."
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--exclusion-manifest",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--formal-protocol",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--force",
        action="store_true",
    )
    return parser.parse_args()


def validate_protocol(path: Path):
    protocol = json.loads(path.read_text(encoding="utf-8"))

    if protocol.get("dataset") != "ARTISTA":
        raise RuntimeError("Frozen protocol dataset is not ARTISTA.")

    if protocol.get("formal_stages") != list(STAGE_ORDER):
        raise RuntimeError("Frozen ARTISTA stage order differs.")

    if protocol.get("heldout_stages") != list(HOLDOUTS):
        raise RuntimeError("Frozen ARTISTA held-out stages differ.")

    if protocol.get("expression_source") != "layers/counts":
        raise RuntimeError("Frozen expression source must be layers/counts.")

    policy = protocol.get(
        "preprocessing_policy",
        {},
    )

    required = {
        "gene_alignment": "intersection_by_gene_identifier",
        "hvg": "train_only",
        "n_hvg": N_HVG,
        "pca": "train_only",
        "n_pca": N_COMPONENTS,
        "spatial_centering": "section_wise",
        "spatial_scaling": "single_train_fitted_isotropic_scale",
        "reflection": False,
    }

    for key, value in required.items():
        if policy.get(key) != value:
            raise RuntimeError(
                "Frozen preprocessing mismatch: " f"{key}={policy.get(key)!r}"
            )

    if (
        protocol.get("model_policy", {}).get("hyperparameter_retuning_on_ARTISTA")
        is not False
    ):
        raise RuntimeError("ARTISTA-specific TC retuning is not permitted.")


def load_exclusions(path: Path):
    table = pd.read_csv(
        path,
        sep="\t",
        dtype=str,
    )

    if not {
        "file",
        "obs_name",
    }.issubset(table.columns):
        raise RuntimeError("Exclusion manifest must contain file and obs_name.")

    observed = set(
        zip(
            table["file"],
            table["obs_name"],
        )
    )

    if observed != EXPECTED_EXCLUSIONS:
        raise RuntimeError("Frozen exclusion identities differ: " f"{sorted(observed)}")

    result = {}

    for file_name, obs_name in observed:
        result.setdefault(
            file_name,
            set(),
        ).add(obs_name)

    return result


def get_source_paths(input_dir: Path):
    paths = [
        input_dir / file_name for stage in STAGE_ORDER for file_name in FILES[stage]
    ]

    missing = [str(path) for path in paths if not path.is_file()]

    if missing:
        raise FileNotFoundError("Missing source H5AD: " + ", ".join(missing))

    return paths


def determine_common_genes(paths):
    common = None
    total_obs = 0

    for path in paths:
        data = ad.read_h5ad(
            path,
            backed="r",
        )

        try:
            if not data.var_names.is_unique:
                raise RuntimeError(f"{path.name}: duplicate genes.")

            genes = set(data.var_names.astype(str))

            common = genes if common is None else common.intersection(genes)

            total_obs += int(data.n_obs)

        finally:
            data.file.close()

    if total_obs != EXPECTED_SOURCE_OBS:
        raise RuntimeError(
            "Source observation count changed: " f"{total_obs} != {EXPECTED_SOURCE_OBS}"
        )

    genes = sorted(common or [])

    if len(genes) != EXPECTED_COMMON_GENES:
        raise RuntimeError(
            "Common gene count changed: " f"{len(genes)} != {EXPECTED_COMMON_GENES}"
        )

    return genes


def as_csr(matrix):
    if sparse.issparse(matrix):
        return matrix.tocsr()

    return sparse.csr_matrix(np.asarray(matrix))


def normalize_log1p(counts):
    totals = np.asarray(counts.sum(axis=1)).reshape(-1)

    if not np.isfinite(totals).all() or np.any(totals <= 0):
        raise RuntimeError("Invalid library sizes after common-gene alignment.")

    factors = (TARGET_SUM / totals).astype(np.float32)

    logged = counts.multiply(factors[:, None]).tocsr()

    logged.data = np.log1p(logged.data).astype(np.float32)

    return logged


def read_section(
    path: Path,
    stage: str,
    genes,
    excluded,
):
    data = ad.read_h5ad(path)

    try:
        if "counts" not in data.layers:
            raise RuntimeError(f"{path.name}: layers['counts'] is missing.")

        if "spatial" not in data.obsm:
            raise RuntimeError(f"{path.name}: obsm['spatial'] is missing.")

        if not data.obs_names.is_unique:
            raise RuntimeError(f"{path.name}: duplicate observation names.")

        names = np.asarray(data.obs_names.astype(str))

        drop = np.isin(
            names,
            list(excluded),
        )

        found = set(names[drop].tolist())

        if found != excluded:
            raise RuntimeError(
                f"{path.name}: frozen exclusions not found: "
                f"{sorted(excluded - found)}"
            )

        rows = np.flatnonzero(~drop)

        columns = pd.Index(data.var_names.astype(str)).get_indexer(genes)

        if np.any(columns < 0):
            raise RuntimeError(f"{path.name}: aligned gene set is incomplete.")

        counts = as_csr(data.layers["counts"][rows, :])

        counts = counts[:, columns].astype(np.float32).tocsr()

        if counts.data.size:
            if not np.isfinite(counts.data).all() or float(counts.data.min()) < 0:
                raise RuntimeError(f"{path.name}: invalid count values.")

        coords = np.asarray(
            data.obsm["spatial"],
            dtype=np.float64,
        )[
            rows,
            :2,
        ]

        if not np.isfinite(coords).all():
            raise RuntimeError(f"{path.name}: invalid spatial coordinates.")

        centered = (coords - coords.mean(axis=0)).astype(np.float32)

        source_obs = data.obs.iloc[rows]

        obs = pd.DataFrame(
            index=pd.Index(
                names[rows],
                name="source_obs_name",
            )
        )

        for column in KEEP_OBS:
            if column in source_obs.columns:
                obs[column] = (
                    source_obs[column]
                    .astype("string")
                    .fillna("NA")
                    .astype(str)
                    .to_numpy()
                )

        if "Batch" in source_obs.columns:
            batches = source_obs["Batch"].astype("string").dropna().unique().tolist()
        else:
            batches = []

        obs["source_file"] = path.name
        obs["source_obs_name"] = names[rows]

        obs["section_id"] = str(batches[0]) if len(batches) == 1 else path.stem

        obs["stage"] = stage

        obs["time_dpi"] = float(STAGE_TO_TIME[stage])

        obs.index = pd.Index(
            [f"{path.stem}::{name}" for name in names[rows]],
            name="observation_id",
        )

        return (
            counts,
            centered,
            obs,
            int(data.n_obs),
            int(drop.sum()),
        )

    finally:
        del data


def load_stage(
    input_dir: Path,
    stage: str,
    genes,
    exclusions,
):
    log_blocks = []
    spatial_blocks = []
    obs_blocks = []

    n_raw = 0
    n_excluded = 0

    for file_name in FILES[stage]:
        (
            counts,
            spatial_xy,
            obs,
            raw_n,
            excluded_n,
        ) = read_section(
            input_dir / file_name,
            stage,
            genes,
            exclusions.get(
                file_name,
                set(),
            ),
        )

        log_blocks.append(normalize_log1p(counts))

        spatial_blocks.append(spatial_xy)

        obs_blocks.append(obs)

        n_raw += raw_n
        n_excluded += excluded_n

        del counts
        gc.collect()

    log_expression = sparse.vstack(
        log_blocks,
        format="csr",
    ).astype(np.float32)

    spatial_centered = np.concatenate(
        spatial_blocks,
        axis=0,
    ).astype(np.float32)

    obs = pd.concat(
        obs_blocks,
        axis=0,
        sort=False,
    )

    if len(obs) != EXPECTED_RETAINED[stage]:
        raise RuntimeError(
            f"{stage}: retained observations "
            f"{len(obs)} != {EXPECTED_RETAINED[stage]}"
        )

    if log_expression.shape[0] != len(obs) or spatial_centered.shape[0] != len(obs):
        raise RuntimeError(f"{stage}: row alignment failed.")

    if not obs.index.is_unique:
        raise RuntimeError(f"{stage}: duplicate global observation IDs.")

    return Snapshot(
        stage=stage,
        time_dpi=float(STAGE_TO_TIME[stage]),
        log_expression=log_expression,
        spatial_centered=spatial_centered,
        obs=obs,
        n_raw=n_raw,
        n_excluded=n_excluded,
        n_sections=len(FILES[stage]),
    )


def load_hvg_counts(
    input_dir: Path,
    stage: str,
    hvg_names,
    exclusions,
):
    blocks = []

    for file_name in FILES[stage]:
        (
            counts,
            _,
            _,
            _,
            _,
        ) = read_section(
            input_dir / file_name,
            stage,
            hvg_names,
            exclusions.get(
                file_name,
                set(),
            ),
        )

        blocks.append(counts)

    matrix = sparse.vstack(
        blocks,
        format="csr",
    ).astype(np.float32)

    expected_shape = (
        EXPECTED_RETAINED[stage],
        N_HVG,
    )

    if matrix.shape != expected_shape:
        raise RuntimeError(
            f"{stage}: unexpected HVG count shape "
            f"{matrix.shape} != {expected_shape}"
        )

    return matrix


def build_output(
    stages,
    split,
    holdout,
    snapshots,
    hvg_index,
    hvg_names,
    pca_scores,
    counts_hvg,
    pca,
    gene_center,
    gene_scale,
    spatial_scale,
    fit_per_stage,
):
    time_min = float(STAGES[0][1])

    time_max = float(STAGES[-1][1])

    time_span = time_max - time_min

    obs_blocks = []
    x_blocks = []
    count_blocks = []

    pca_blocks = []
    gene_blocks = []

    spatial_blocks = []
    spatial_tc_blocks = []

    for stage in stages:
        snapshot = snapshots[stage]

        obs = snapshot.obs.copy()

        obs["split"] = split
        obs["fold"] = f"holdout_{holdout}"
        obs["fold_type"] = "interpolation"

        obs["time_input"] = snapshot.time_dpi

        obs["time_tc"] = (snapshot.time_dpi - time_min) / time_span

        obs["is_evaluation_only"] = split == "test"

        score = pca_scores[stage]

        obs_blocks.append(obs)

        x_blocks.append(
            snapshot.log_expression[
                :,
                hvg_index,
            ]
        )

        count_blocks.append(counts_hvg[stage])

        pca_blocks.append(score.astype(np.float32))

        gene_blocks.append(((score - gene_center) / gene_scale).astype(np.float32))

        spatial_blocks.append(snapshot.spatial_centered)

        spatial_tc_blocks.append(
            (snapshot.spatial_centered / spatial_scale).astype(np.float32)
        )

    obs = pd.concat(
        obs_blocks,
        axis=0,
        sort=False,
    )

    var = pd.DataFrame(
        index=pd.Index(
            hvg_names,
            name="gene",
        )
    )

    var["common_gene_index"] = np.asarray(
        hvg_index,
        dtype=np.int64,
    )

    var["highly_variable"] = True

    output = ad.AnnData(
        X=sparse.vstack(
            x_blocks,
            format="csr",
        ).astype(np.float32),
        obs=obs,
        var=var,
    )

    counts = sparse.vstack(
        count_blocks,
        format="csr",
    ).astype(np.float32)

    x_pca = np.concatenate(
        pca_blocks,
        axis=0,
    )

    x_gene_tc = np.concatenate(
        gene_blocks,
        axis=0,
    )

    x_spatial = np.concatenate(
        spatial_blocks,
        axis=0,
    )

    x_spatial_tc = np.concatenate(
        spatial_tc_blocks,
        axis=0,
    )

    output.layers["counts"] = counts

    output.layers["raw_count"] = counts.copy()

    output.obsm["X_pca"] = x_pca

    output.obsm["X_gene_input"] = x_pca.copy()

    output.obsm["X_gene_tc"] = x_gene_tc

    output.obsm["X_spatial_source_centered"] = x_spatial

    output.obsm["X_spatial_input"] = x_spatial_tc.copy()

    output.obsm["X_spatial_tc"] = x_spatial_tc

    holdout_index = STAGE_ORDER.index(holdout)
    previous_stage = STAGE_ORDER[holdout_index - 1]
    next_stage = STAGE_ORDER[holdout_index + 1]
    previous_time = STAGE_TO_TIME[previous_stage]
    next_time = STAGE_TO_TIME[next_stage]
    interpolation_alpha = (STAGE_TO_TIME[holdout] - previous_time) / (
        next_time - previous_time
    )

    output.uns["loto_protocol"] = {
        "dataset": "ARTISTA_axolotl_brain_regeneration",
        "analysis_role": "parent_benchmark_incremental_validation",
        "held_out_stage": holdout,
        "held_out_time_dpi": float(STAGE_TO_TIME[holdout]),
        "fold_type": "interpolation",
        "file_role": ("model_training" if split == "train" else "evaluation_only"),
        "training_file_contains_holdout": False,
        "previous_stage": previous_stage,
        "next_stage": next_stage,
        "interpolation_alpha": float(interpolation_alpha),
        "included_stages": list(stages),
        "included_times_dpi": [float(STAGE_TO_TIME[stage]) for stage in stages],
        "source_expression": "layers/counts",
        "gene_alignment": "intersection_by_gene_identifier",
        "normalization_basis": "17656_common_genes",
        "n_hvg": int(len(hvg_names)),
        "hvg_method": "cell_ranger_training_stages_only_with_stage_batch",
        "pca_fit": "training_only_stage_balanced_without_replacement",
        "fit_observations_per_training_stage": int(fit_per_stage),
        "spatial_sampling": (
            "all_downloaded_sections_per_stage_"
            "frozen_extreme_point_exclusion_"
            "sectionwise_centered_no_rotation_no_reflection"
        ),
        "spatial_coordinate_unit": "source_coordinate_units",
        "target_sum": float(TARGET_SUM),
        "seed": int(SEED),
        "test_expression_used_for_fitting": False,
        "test_spatial_coordinates_used_for_scaling": False,
        "test_annotations_used_for_fitting": False,
    }

    output.uns["tc_scaler"] = {
        "source_gene_key": "training_only_log1p_HVG_PCA",
        "source_spatial_key": "sectionwise_centered_source_coordinates",
        "source_time_key": "biological_time_DPI",
        "n_gene_components": int(pca.n_components_),
        "gene_scaling_method": "training_only_center_plus_global_scalar",
        "gene_center": gene_center.astype(float).tolist(),
        "gene_global_scale": float(gene_scale),
        "spatial_scaling_method": (
            "sectionwise_center_then_" "training_only_global_isotropic_scalar"
        ),
        "spatial_center": [
            0.0,
            0.0,
        ],
        "spatial_scale": float(spatial_scale),
        "spatial_coordinate_unit": "source_coordinate_units",
        "time_scaling_method": "fixed_dataset_range_linear",
        "time_original_min": time_min,
        "time_original_max": time_max,
        "time_original_span": time_span,
        "time_original_values": [float(time) for _, time in STAGES],
        "time_scaled_values": [
            float((time - time_min) / time_span) for _, time in STAGES
        ],
        "pca_explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
    }

    return output


def atomic_write(
    data,
    path: Path,
    force: bool,
):
    if path.exists() and not force:
        raise FileExistsError(path)

    partial = path.with_name(f"{path.stem}.partial{path.suffix}")

    partial.unlink(missing_ok=True)

    data.write_h5ad(
        partial,
        compression="gzip",
    )

    os.replace(
        partial,
        path,
    )


def validate_loto_protocol(
    protocol: dict[str, object],
    split: str,
    stages: list[str],
    holdout: str,
) -> None:
    expected_role = "model_training" if split == "train" else "evaluation_only"
    if protocol.get("file_role") != expected_role:
        raise RuntimeError(f"LOTO file_role must be {expected_role!r}.")
    if protocol.get("held_out_stage") != holdout:
        raise RuntimeError("LOTO held-out stage does not match the fold.")
    if bool(protocol.get("training_file_contains_holdout", True)):
        raise RuntimeError("LOTO provenance does not certify a training-only fold.")
    if split == "train" and holdout in stages:
        raise RuntimeError("Held-out stage occurs in the training-stage list.")
    if split == "test" and set(stages) != {holdout}:
        raise RuntimeError("Evaluation file must contain only the held-out stage.")

    holdout_index = STAGE_ORDER.index(holdout)
    expected_previous = STAGE_ORDER[holdout_index - 1]
    expected_next = STAGE_ORDER[holdout_index + 1]
    expected_alpha = (STAGE_TO_TIME[holdout] - STAGE_TO_TIME[expected_previous]) / (
        STAGE_TO_TIME[expected_next] - STAGE_TO_TIME[expected_previous]
    )
    if protocol.get("previous_stage") != expected_previous:
        raise RuntimeError("LOTO previous-stage provenance is incorrect.")
    if protocol.get("next_stage") != expected_next:
        raise RuntimeError("LOTO next-stage provenance is incorrect.")
    if not np.isclose(
        float(protocol.get("interpolation_alpha", np.nan)), expected_alpha
    ):
        raise RuntimeError("LOTO interpolation weight is incorrect.")


def validate_output(
    path: Path,
    split: str,
    stages: list[str],
    holdout: str,
    hvg_names: list[str],
) -> None:
    data = ad.read_h5ad(
        path,
        backed="r",
    )

    try:
        if set(data.obs["split"].astype(str)) != {split}:
            raise RuntimeError(f"{path.name}: split mismatch.")

        if set(data.obs["stage"].astype(str)) != set(stages):
            raise RuntimeError(f"{path.name}: stage mismatch.")

        if data.var_names.astype(str).tolist() != hvg_names:
            raise RuntimeError(f"{path.name}: HVG order changed.")

        expected = {
            "X_pca": (
                data.n_obs,
                N_COMPONENTS,
            ),
            "X_gene_input": (
                data.n_obs,
                N_COMPONENTS,
            ),
            "X_gene_tc": (
                data.n_obs,
                N_COMPONENTS,
            ),
            "X_spatial_input": (
                data.n_obs,
                2,
            ),
            "X_spatial_tc": (
                data.n_obs,
                2,
            ),
        }

        for key, shape in expected.items():
            if key not in data.obsm or data.obsm[key].shape != shape:
                raise RuntimeError(f"{path.name}: invalid obsm[{key!r}].")

        if not np.isfinite(data.obs["time_tc"].to_numpy(dtype=float)).all():
            raise RuntimeError(f"{path.name}: non-finite time_tc.")

        protocol = data.uns.get("loto_protocol")
        if not isinstance(protocol, dict):
            raise RuntimeError(f"{path.name}: missing loto_protocol metadata.")
        validate_loto_protocol(protocol, split, list(stages), holdout)

        required_scaler = {
            "gene_center",
            "gene_global_scale",
            "spatial_center",
            "spatial_scale",
            "time_original_min",
            "time_original_span",
        }

        missing = required_scaler.difference(
            data.uns.get(
                "tc_scaler",
                {},
            )
        )

        if missing:
            raise RuntimeError(
                f"{path.name}: missing tc_scaler keys " f"{sorted(missing)}"
            )

    finally:
        data.file.close()


def prepare_fold(
    holdout,
    snapshots,
    genes,
    input_dir,
    exclusions,
    output_root,
    force,
):
    train_stages = [stage for stage in STAGE_ORDER if stage != holdout]

    selected, fit_per_stage = zprep.balanced_fit_indices(
        snapshots,
        train_stages,
        MAX_FIT_PER_STAGE,
        SEED,
    )

    hvg_index, hvg_names = zprep.fit_hvgs(
        snapshots,
        train_stages,
        genes,
        N_HVG,
    )

    pca = zprep.fit_pca(
        snapshots,
        train_stages,
        selected,
        hvg_index,
        N_COMPONENTS,
        SEED,
    )

    pca_scores = {
        stage: zprep.transform_pca(
            snapshots[stage].log_expression,
            hvg_index,
            pca,
        )
        for stage in STAGE_ORDER
    }

    gene_center, gene_scale = zprep.fit_vector_scaler(
        [pca_scores[stage][selected[stage]] for stage in train_stages]
    )

    spatial_scale = zprep.fit_isotropic_scale(
        [snapshots[stage].spatial_centered[selected[stage]] for stage in train_stages]
    )

    selected_gene = np.concatenate(
        [pca_scores[stage][selected[stage]] for stage in train_stages],
        axis=0,
    )

    selected_spatial = np.concatenate(
        [snapshots[stage].spatial_centered[selected[stage]] for stage in train_stages],
        axis=0,
    )

    gene_fit_rms = float(
        np.sqrt(np.mean(np.square((selected_gene - gene_center) / gene_scale)))
    )

    spatial_fit_rms = float(
        np.sqrt(np.mean(np.square(selected_spatial / spatial_scale)))
    )

    if not np.isclose(
        gene_fit_rms,
        1.0,
        atol=1e-5,
    ):
        raise RuntimeError(f"{holdout}: gene fit RMS={gene_fit_rms}")

    if not np.isclose(
        spatial_fit_rms,
        1.0,
        atol=1e-5,
    ):
        raise RuntimeError(f"{holdout}: spatial fit RMS={spatial_fit_rms}")

    counts_hvg = {
        stage: load_hvg_counts(
            input_dir,
            stage,
            hvg_names,
            exclusions,
        )
        for stage in STAGE_ORDER
    }

    train = build_output(
        train_stages,
        "train",
        holdout,
        snapshots,
        hvg_index,
        hvg_names,
        pca_scores,
        counts_hvg,
        pca,
        gene_center,
        gene_scale,
        spatial_scale,
        fit_per_stage,
    )

    test = build_output(
        [holdout],
        "test",
        holdout,
        snapshots,
        hvg_index,
        hvg_names,
        pca_scores,
        counts_hvg,
        pca,
        gene_center,
        gene_scale,
        spatial_scale,
        fit_per_stage,
    )

    fold_dir = output_root / f"holdout_{holdout}"

    fold_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_path = fold_dir / "artista_loto.h5ad"

    test_path = fold_dir / "artista_loto_test.h5ad"

    atomic_write(
        train,
        train_path,
        force,
    )

    atomic_write(
        test,
        test_path,
        force,
    )

    validate_output(
        train_path,
        "train",
        train_stages,
        holdout,
        hvg_names,
    )

    validate_output(
        test_path,
        "test",
        [holdout],
        holdout,
        hvg_names,
    )

    (fold_dir / "hvg_genes.txt").write_text(
        "".join(f"{gene}\n" for gene in hvg_names),
        encoding="utf-8",
    )

    np.savez_compressed(
        fold_dir / "preprocess_model.npz",
        hvg_index=np.asarray(
            hvg_index,
            dtype=np.int64,
        ),
        hvg_names=np.asarray(hvg_names),
        pca_mean=pca.mean_.astype(np.float32),
        pca_components=pca.components_.astype(np.float32),
        pca_explained_variance=(pca.explained_variance_.astype(np.float32)),
        pca_explained_variance_ratio=(pca.explained_variance_ratio_.astype(np.float32)),
        gene_center=gene_center.astype(np.float32),
        gene_scale=np.asarray(
            gene_scale,
            dtype=np.float32,
        ),
        spatial_scale=np.asarray(
            spatial_scale,
            dtype=np.float32,
        ),
        time_min=np.asarray(
            STAGES[0][1],
            dtype=np.float64,
        ),
        time_max=np.asarray(
            STAGES[-1][1],
            dtype=np.float64,
        ),
    )

    stage_qc = []

    for stage in STAGE_ORDER:
        gene_tc = (pca_scores[stage] - gene_center) / gene_scale

        spatial_tc = snapshots[stage].spatial_centered / spatial_scale

        stage_qc.append(
            {
                "stage": stage,
                "role": ("test" if stage == holdout else "train"),
                "time_input_dpi": float(STAGE_TO_TIME[stage]),
                "time_tc": float((STAGE_TO_TIME[stage] - 2.0) / 18.0),
                "n_sections": snapshots[stage].n_sections,
                "n_obs": snapshots[stage].n_obs,
                "n_frozen_exclusions": snapshots[stage].n_excluded,
                "gene_tc_mean": float(gene_tc.mean()),
                "gene_tc_std": float(gene_tc.std()),
                "spatial_tc_mean": float(spatial_tc.mean()),
                "spatial_tc_std": float(spatial_tc.std()),
            }
        )

    pd.DataFrame(stage_qc).to_csv(
        fold_dir / "stage_qc.tsv",
        sep="\t",
        index=False,
    )

    metadata = {
        "dataset": "ARTISTA_axolotl_brain_regeneration",
        "analysis_role": "parent_benchmark_incremental_validation",
        "heldout_stage": holdout,
        "train_stages": train_stages,
        "n_train": int(train.n_obs),
        "n_test": int(test.n_obs),
        "n_source_observations": EXPECTED_SOURCE_OBS,
        "n_observations_after_qc": int(sum(EXPECTED_RETAINED.values())),
        "n_frozen_spatial_exclusions": len(EXPECTED_EXCLUSIONS),
        "n_common_genes": len(genes),
        "n_hvg": len(hvg_names),
        "n_components": N_COMPONENTS,
        "target_sum": TARGET_SUM,
        "fit_per_stage": int(fit_per_stage),
        "pca_explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
        "gene_scale": float(gene_scale),
        "spatial_scale_source_units": float(spatial_scale),
        "gene_fit_rms": gene_fit_rms,
        "spatial_fit_rms": spatial_fit_rms,
        "normalization_basis": "17656_common_genes",
        "spatial_orientation_policy": "sectionwise_center_no_rotation_no_reflection",
        "test_information_used_for_fitting": False,
        "artista_specific_tc_hyperparameter_tuning": False,
        "seed": SEED,
    }

    (fold_dir / "preprocess.json").write_text(
        json.dumps(
            metadata,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    result = {
        "fold": f"holdout_{holdout}",
        "n_train": int(train.n_obs),
        "n_test": int(test.n_obs),
        "fit_per_stage": int(fit_per_stage),
        "n_hvg": len(hvg_names),
        "pca_variance_ratio": float(pca.explained_variance_ratio_.sum()),
        "gene_scale": float(gene_scale),
        "spatial_scale": float(spatial_scale),
        "gene_fit_rms": gene_fit_rms,
        "spatial_fit_rms": spatial_fit_rms,
        "status": "PASS",
    }

    del train
    del test
    del counts_hvg
    del pca_scores

    gc.collect()

    return result


def main():
    args = parse_args()

    input_dir = args.input_dir.resolve()

    output_root = args.output_dir.resolve()

    required_helpers = (
        "balanced_fit_indices",
        "fit_hvgs",
        "fit_pca",
        "transform_pca",
        "fit_vector_scaler",
        "fit_isotropic_scale",
    )

    for helper in required_helpers:
        if not hasattr(
            zprep,
            helper,
        ):
            raise RuntimeError(f"Missing formal ZESTA helper: {helper}")

    validate_protocol(args.formal_protocol.resolve())

    exclusions = load_exclusions(args.exclusion_manifest.resolve())

    paths = get_source_paths(input_dir)

    genes = determine_common_genes(paths)

    print("=" * 96)

    print("ARTISTA FORMAL THREE-FOLD LOTO PREPROCESSING")

    print("=" * 96)

    print(f"source files          : {len(paths)}")

    print(f"source observations   : {EXPECTED_SOURCE_OBS}")

    print(f"frozen exclusions     : {len(EXPECTED_EXCLUSIONS)}")

    print("observations after QC : " f"{sum(EXPECTED_RETAINED.values())}")

    print(f"common genes          : {len(genes)}")

    print(f"HVG / PCA             : {N_HVG} / {N_COMPONENTS}")

    print(f"target sum            : {TARGET_SUM:.0f}")

    print(f"seed                  : {SEED}")

    snapshots = {}

    for stage in STAGE_ORDER:
        print()
        print(f"Loading {stage} ...")

        snapshots[stage] = load_stage(
            input_dir,
            stage,
            genes,
            exclusions,
        )

        snapshot = snapshots[stage]

        print(
            f"retained={snapshot.n_obs:,}  "
            f"excluded={snapshot.n_excluded}  "
            f"sections={snapshot.n_sections}"
        )

        gc.collect()

    retained_total = sum(snapshot.n_obs for snapshot in snapshots.values())

    expected_total = sum(EXPECTED_RETAINED.values())

    if retained_total != expected_total:
        raise RuntimeError(
            "Global retained observation count mismatch: "
            f"{retained_total} != {expected_total}"
        )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    (output_root / "common_genes.txt").write_text(
        "".join(f"{gene}\n" for gene in genes),
        encoding="utf-8",
    )

    results = []

    for holdout in HOLDOUTS:
        print()
        print("-" * 96)

        print(f"Preparing holdout {holdout}")

        print("-" * 96)

        result = prepare_fold(
            holdout,
            snapshots,
            genes,
            input_dir,
            exclusions,
            output_root,
            args.force,
        )

        results.append(result)

        print(f"train spots        : {result['n_train']}")

        print(f"test spots         : {result['n_test']}")

        print(f"fit/stage          : {result['fit_per_stage']}")

        print(f"HVG                : {result['n_hvg']}")

        print("PCA40 variance     : " f"{100.0 * result['pca_variance_ratio']:.3f}%")

        print("gene global scale  : " f"{result['gene_scale']:.9f}")

        print("spatial scale      : " f"{result['spatial_scale']:.9f}")

        print("gene fit RMS       : " f"{result['gene_fit_rms']:.9f}")

        print("spatial fit RMS    : " f"{result['spatial_fit_rms']:.9f}")

        print("STATUS             : PASS")

    summary = pd.DataFrame(results)

    summary_path = output_root / "artista_loto_build_summary.tsv"

    summary.to_csv(
        summary_path,
        sep="\t",
        index=False,
    )

    print()
    print("=" * 96)

    print("FINAL PREPROCESSING AUDIT")

    print("=" * 96)

    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.8g}",
        )
    )

    print()
    print("PASS: source H5AD files were not modified.")

    print("PASS: frozen five-point spatial QC was applied.")

    print("PASS: 17,656 common genes were aligned by identifier.")

    print("PASS: formal ZESTA HVG/PCA/scaler helpers were reused.")

    print("PASS: HVG/PCA/scalers were fitted from training stages only.")

    print("PASS: gene scaling uses one training-global scalar.")

    print("PASS: spatial scaling uses one training-global isotropic scalar.")

    print("PASS: no rotation, reflection, or per-section scaling was applied.")

    print("PASS: all three strict interpolation folds were constructed.")

    print(f"SUMMARY={summary_path}")

    print("ARTISTA_FORMAL_LOTO_BUILD_STATUS=PASS")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
