#!/usr/bin/env python3

from __future__ import annotations

import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


ROOT = Path(__file__).resolve().parents[2]
LOTO = ROOT / "data" / "ARTISTA_external_validation" / "loto"
OUTDIR = ROOT / "experiments" / "cross_dataset_evidence"

PROGRAM_TABLE = OUTDIR / "ARTISTA_GENE_PROGRAM_NONLINEARITY.tsv"
GENE_TABLE = OUTDIR / "ARTISTA_GENE_TEMPORAL_RESIDUALS.tsv"

PROTOCOLS = {
    "5DPI": ("2DPI", "10DPI", 0.375),
    "10DPI": ("5DPI", "15DPI", 0.500),
    "15DPI": ("10DPI", "20DPI", 0.500),
}

PROGRAMS = {
    "reactive_EGC_rIPC": ("NES", "KRT18", "S100A10", "NPTX1"),
    "proliferation": ("CCND1",),
}

EPS = 1e-10


def gene_tokens(name: str) -> set[str]:
    text = str(name).upper()
    tokens = set(re.findall(r"[A-Z0-9][A-Z0-9._-]*", text))
    tokens.add(text)
    return tokens


def gene_index(var_names) -> dict[str, list[int]]:
    index: dict[str, list[int]] = {}
    for i, name in enumerate(map(str, var_names)):
        for token in gene_tokens(name):
            index.setdefault(token, []).append(i)
    return index


def resolve_gene_columns(var_names, genes: tuple[str, ...]) -> dict[str, int]:
    index = gene_index(var_names)
    result: dict[str, int] = {}

    for gene in genes:
        matches = index.get(gene.upper(), [])
        if len(matches) != 1:
            raise RuntimeError(
                f"{gene}: expected one model-space match, found {matches}"
            )
        result[gene] = int(matches[0])

    return result


def dense(matrix) -> np.ndarray:
    if sparse.issparse(matrix):
        matrix = matrix.toarray()
    array = np.asarray(matrix, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    return array


def read_selected(path: Path, genes: tuple[str, ...]):
    if not path.is_file():
        raise FileNotFoundError(path)

    data = ad.read_h5ad(path, backed="r")

    try:
        required = ("stage", "section_id", "time_tc")
        missing = [c for c in required if c not in data.obs.columns]
        if missing:
            raise RuntimeError(f"{path.name}: missing obs columns {missing}")

        columns = resolve_gene_columns(data.var_names, genes)

        ordered_indices = [columns[g] for g in genes]
        x = dense(data[:, ordered_indices].X)

        obs = data.obs.loc[:, list(required)].copy()
        matched_names = [str(data.var_names[i]) for i in ordered_indices]

    finally:
        data.file.close()

    if x.shape != (len(obs), len(genes)):
        raise RuntimeError(f"{path.name}: unexpected selected matrix shape {x.shape}")

    if not np.isfinite(x).all():
        raise RuntimeError(f"{path.name}: non-finite expression values")

    return obs, x, matched_names


def stage_subset(obs, x, stage):
    mask = obs["stage"].astype(str).eq(stage).to_numpy()

    stage_obs = obs.loc[mask].reset_index(drop=True)
    stage_x = x[mask]

    if len(stage_obs) == 0:
        raise RuntimeError(f"No observations for stage {stage}")

    return stage_obs, stage_x


def section_balanced_weights(obs: pd.DataFrame) -> np.ndarray:
    section_ids = obs["section_id"].astype(str)
    sections = sorted(section_ids.unique())

    if not sections:
        raise RuntimeError("No sections available")

    weights = np.zeros(len(obs), dtype=np.float64)

    for section in sections:
        mask = section_ids.eq(section).to_numpy()
        n = int(mask.sum())
        if n == 0:
            raise RuntimeError(f"Empty section {section}")
        weights[mask] = 1.0 / len(sections) / n

    if not np.isclose(weights.sum(), 1.0, atol=1e-12, rtol=0.0):
        raise RuntimeError("Section-balanced weights do not sum to one")

    return weights


def weighted_mean(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.average(x, axis=0, weights=w)


def weighted_mean_sd(x: np.ndarray, w: np.ndarray):
    mean = weighted_mean(x, w)
    var = np.average((x - mean) ** 2, axis=0, weights=w)
    return mean, np.sqrt(var)


def stage_time(obs: pd.DataFrame, stage: str) -> float:
    values = (
        obs.loc[obs["stage"].astype(str).eq(stage), "time_tc"]
        .astype(float)
        .unique()
    )
    if len(values) != 1:
        raise RuntimeError(f"{stage}: expected one time_tc, found {values}")
    return float(values[0])


def analyze_fold(target: str):
    previous, future, alpha = PROTOCOLS[target]
    folder = LOTO / f"holdout_{target}"
    train_path = folder / "artista_loto.h5ad"
    test_path = folder / "artista_loto_test.h5ad"

    all_genes = tuple(dict.fromkeys(
        gene for genes in PROGRAMS.values() for gene in genes
    ))

    train_obs, train_x, train_names = read_selected(train_path, all_genes)
    test_obs, test_x, test_names = read_selected(test_path, all_genes)

    if train_names != test_names:
        raise RuntimeError(f"{target}: train/test selected gene identities differ")

    if target in set(train_obs["stage"].astype(str)):
        raise RuntimeError(f"{target}: target stage is present in training data")

    if set(test_obs["stage"].astype(str)) != {target}:
        raise RuntimeError(f"{target}: test file contains unexpected stages")

    observed_alpha = (
        (stage_time(test_obs, target) - stage_time(train_obs, previous))
        / (stage_time(train_obs, future) - stage_time(train_obs, previous))
    )

    if not np.isclose(observed_alpha, alpha, atol=1e-8, rtol=0.0):
        raise RuntimeError(
            f"{target}: alpha mismatch; protocol={alpha}, time_tc={observed_alpha}"
        )

    prev_obs, prev_x = stage_subset(train_obs, train_x, previous)
    fut_obs, fut_x = stage_subset(train_obs, train_x, future)
    tar_obs, tar_x = stage_subset(test_obs, test_x, target)

    w_prev = section_balanced_weights(prev_obs)
    w_fut = section_balanced_weights(fut_obs)
    w_tar = section_balanced_weights(tar_obs)

    endpoint_x = np.vstack([prev_x, fut_x])
    endpoint_w = np.concatenate([0.5 * w_prev, 0.5 * w_fut])

    endpoint_mean, endpoint_sd = weighted_mean_sd(endpoint_x, endpoint_w)

    if np.any(endpoint_sd <= EPS):
        bad = [
            all_genes[i]
            for i, value in enumerate(endpoint_sd)
            if value <= EPS
        ]
        raise RuntimeError(
            f"{target}: zero endpoint variance for genes {bad}"
        )

    prev_mean_x = weighted_mean(prev_x, w_prev)
    tar_mean_x = weighted_mean(tar_x, w_tar)
    fut_mean_x = weighted_mean(fut_x, w_fut)

    prev_z = (prev_mean_x - endpoint_mean) / endpoint_sd
    tar_z = (tar_mean_x - endpoint_mean) / endpoint_sd
    fut_z = (fut_mean_x - endpoint_mean) / endpoint_sd

    expected_z = (1.0 - alpha) * prev_z + alpha * fut_z
    residual_z = tar_z - expected_z

    expected_x = (1.0 - alpha) * prev_mean_x + alpha * fut_mean_x
    residual_x = tar_mean_x - expected_x

    gene_pos = {gene: i for i, gene in enumerate(all_genes)}

    gene_rows = []
    program_rows = []

    for program, genes in PROGRAMS.items():
        indices = np.asarray([gene_pos[g] for g in genes], dtype=int)

        program_residual = residual_z[indices]
        program_endpoint_span = fut_z[indices] - prev_z[indices]

        rms_residual = float(np.sqrt(np.mean(program_residual ** 2)))
        mean_abs_residual = float(np.mean(np.abs(program_residual)))
        max_abs_residual = float(np.max(np.abs(program_residual)))

        endpoint_span_rms = float(
            np.sqrt(np.mean(program_endpoint_span ** 2))
        )

        normalized = (
            float(rms_residual / endpoint_span_rms)
            if endpoint_span_rms > EPS
            else np.nan
        )

        dominant_local = int(np.argmax(np.abs(program_residual)))
        dominant_gene = genes[dominant_local]

        program_rows.append({
            "target_stage": target,
            "previous_stage": previous,
            "future_stage": future,
            "alpha": alpha,
            "program": program,
            "n_markers": len(genes),
            "target_deviation_rms_z": rms_residual,
            "target_deviation_mean_abs_z": mean_abs_residual,
            "target_deviation_max_abs_z": max_abs_residual,
            "endpoint_span_rms_z": endpoint_span_rms,
            "normalized_program_nonlinearity": normalized,
            "dominant_residual_gene": dominant_gene,
            "previous_sections": int(prev_obs["section_id"].nunique()),
            "target_sections": int(tar_obs["section_id"].nunique()),
            "future_sections": int(fut_obs["section_id"].nunique()),
        })

        for gene in genes:
            i = gene_pos[gene]

            gene_rows.append({
                "target_stage": target,
                "previous_stage": previous,
                "future_stage": future,
                "alpha": alpha,
                "program": program,
                "gene": gene,
                "matched_var_name": train_names[i],
                "previous_mean_X": float(prev_mean_x[i]),
                "target_mean_X": float(tar_mean_x[i]),
                "future_mean_X": float(fut_mean_x[i]),
                "linear_expected_mean_X": float(expected_x[i]),
                "raw_residual_X": float(residual_x[i]),
                "previous_mean_z": float(prev_z[i]),
                "target_mean_z": float(tar_z[i]),
                "future_mean_z": float(fut_z[i]),
                "linear_expected_mean_z": float(expected_z[i]),
                "residual_z": float(residual_z[i]),
                "absolute_residual_z": float(abs(residual_z[i])),
            })

    return program_rows, gene_rows


def main() -> int:
    print("=" * 132)
    print("ChronoVCR — ARTISTA GENE-PROGRAM TEMPORAL NONLINEARITY")
    print("=" * 132)
    print("Expression source: frozen formal .X")
    print("Gene scaling: previous+future endpoint data only")
    print("Stage means: section-balanced")
    print("Target stage is excluded from gene scaling")
    print()

    program_rows = []
    gene_rows = []

    for target in ("5DPI", "10DPI", "15DPI"):
        p_rows, g_rows = analyze_fold(target)
        program_rows.extend(p_rows)
        gene_rows.extend(g_rows)

    programs = pd.DataFrame(program_rows)
    genes = pd.DataFrame(gene_rows)

    programs.to_csv(PROGRAM_TABLE, sep="\t", index=False)
    genes.to_csv(GENE_TABLE, sep="\t", index=False)

    print("=" * 132)
    print("PROGRAM-LEVEL NONLINEARITY")
    print("=" * 132)
    print(programs.to_string(index=False))

    print()
    print("=" * 132)
    print("GENE-LEVEL TEMPORAL RESIDUALS")
    print("=" * 132)

    for target in ("5DPI", "10DPI", "15DPI"):
        print()
        print(target)
        subset = (
            genes.loc[genes["target_stage"].eq(target)]
            .sort_values("absolute_residual_z", ascending=False)
        )
        print(
            subset[
                [
                    "program",
                    "gene",
                    "previous_mean_z",
                    "target_mean_z",
                    "future_mean_z",
                    "linear_expected_mean_z",
                    "residual_z",
                    "absolute_residual_z",
                ]
            ].to_string(index=False)
        )

    print()
    print("=" * 132)
    print("PROGRAM ORDERING")
    print("=" * 132)

    for program in PROGRAMS:
        subset = (
            programs.loc[programs["program"].eq(program)]
            .set_index("target_stage")
            .loc[["5DPI", "10DPI", "15DPI"]]
        )

        raw_values = subset["target_deviation_rms_z"].to_numpy(float)
        norm_values = subset["normalized_program_nonlinearity"].to_numpy(float)

        raw_increasing = bool(raw_values[0] < raw_values[1] < raw_values[2])
        norm_increasing = bool(
            np.isfinite(norm_values).all()
            and norm_values[0] < norm_values[1] < norm_values[2]
        )

        print()
        print(program)
        print(
            "  target_deviation_rms_z="
            + ", ".join(
                f"{stage}:{value:.6f}"
                for stage, value in zip(
                    ("5DPI", "10DPI", "15DPI"),
                    raw_values,
                )
            )
        )
        print(
            "  normalized_program_nonlinearity="
            + ", ".join(
                f"{stage}:{value:.6f}"
                for stage, value in zip(
                    ("5DPI", "10DPI", "15DPI"),
                    norm_values,
                )
            )
        )
        print(
            f"  raw_deviation_strictly_increases_5_to_10_to_15="
            f"{raw_increasing}"
        )
        print(
            f"  normalized_nonlinearity_strictly_increases_5_to_10_to_15="
            f"{norm_increasing}"
        )

    print()
    print("INTERPRETATION CONTRACT")
    print("-" * 132)
    print(
        "This is a post-hoc gene-program diagnostic in the frozen formal model expression space."
    )
    print(
        "Each gene is standardized using only the two neighboring training endpoints."
    )
    print(
        "Each biological section receives equal total weight within its stage."
    )
    print(
        "Higher program deviation means the held-out gene program is less well described by time-linear interpolation of neighboring stages."
    )
    print(
        "This analysis does not infer TF-target regulation, differential-expression significance, or causality."
    )
    print(
        "Fold-specific processed expression values must not be compared as raw fold-to-fold fold-change measurements."
    )

    print()
    print(f"PROGRAM_TABLE={PROGRAM_TABLE}")
    print(f"GENE_TABLE={GENE_TABLE}")

    print()
    print("No model was trained.")
    print("No prediction was regenerated.")
    print("No held-out benchmark metric was recomputed.")
    print("No H5AD file was modified.")
    print("No backup was created.")

    print()
    print("ARTISTA_GENE_PROGRAM_NONLINEARITY_STATUS=PASS")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
