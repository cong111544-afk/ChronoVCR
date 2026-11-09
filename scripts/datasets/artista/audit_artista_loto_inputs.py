#!/usr/bin/env python3
"""Audit completed ARTISTA LOTO inputs against the training and predictor APIs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from scripts.datasets.zesta import (
    predict_zesta_loto_bidirectional as predictor,
    run_zesta_loto as trainer,
)

FOLDS = {
    "holdout_5DPI": {
        "previous": "2DPI",
        "target": "5DPI",
        "future": "10DPI",
        "alpha": 0.375,
        "n_train": 125_567,
        "n_test": 24_656,
    },
    "holdout_10DPI": {
        "previous": "5DPI",
        "target": "10DPI",
        "future": "15DPI",
        "alpha": 0.5,
        "n_train": 121_183,
        "n_test": 29_040,
    },
    "holdout_15DPI": {
        "previous": "10DPI",
        "target": "15DPI",
        "future": "20DPI",
        "alpha": 0.5,
        "n_train": 111_120,
        "n_test": 39_103,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify ARTISTA fold contents, leakage certificates, preprocessing "
            "artifacts and compatibility with the real trainer and predictor."
        )
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("data/ARTISTA_external_validation/loto"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/artista/loto_input_audit"),
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_false(protocol: dict[str, object], key: str, fold: str) -> None:
    if protocol.get(key) is not False:
        raise ValueError(f"{fold}: provenance field {key!r} is not false.")


def audit_fold(root: Path, fold: str, expected: dict[str, object]) -> dict[str, object]:
    fold_dir = root / fold
    paths = {
        "train": fold_dir / "artista_loto.h5ad",
        "test": fold_dir / "artista_loto_test.h5ad",
        "preprocess": fold_dir / "preprocess_model.npz",
        "hvg": fold_dir / "hvg_genes.txt",
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    train = ad.read_h5ad(paths["train"], backed="r")
    test = ad.read_h5ad(paths["test"], backed="r")
    try:
        target = str(expected["target"])
        train_stages = sorted(set(train.obs["stage"].astype(str)))
        test_stages = sorted(set(test.obs["stage"].astype(str)))
        if target in train_stages:
            raise ValueError(f"{fold}: held-out stage occurs in training observations.")
        if test_stages != [target]:
            raise ValueError(
                f"{fold}: test stages are {test_stages}, expected {[target]}."
            )
        if train.n_obs != int(expected["n_train"]):
            raise ValueError(f"{fold}: unexpected training observation count.")
        if test.n_obs != int(expected["n_test"]):
            raise ValueError(f"{fold}: unexpected test observation count.")
        if train.n_vars != 2_000 or test.n_vars != 2_000:
            raise ValueError(f"{fold}: formal inputs must contain 2,000 HVGs.")

        protocol = train.uns.get("loto_protocol")
        if not isinstance(protocol, dict):
            raise TypeError(f"{fold}: training H5AD lacks loto_protocol metadata.")
        if protocol.get("file_role") != "model_training":
            raise ValueError(f"{fold}: training H5AD has the wrong file role.")
        if protocol.get("held_out_stage") != target:
            raise ValueError(f"{fold}: held-out-stage provenance is inconsistent.")
        require_false(protocol, "training_file_contains_holdout", fold)
        require_false(protocol, "test_expression_used_for_fitting", fold)
        require_false(protocol, "test_spatial_coordinates_used_for_scaling", fold)
        require_false(protocol, "test_annotations_used_for_fitting", fold)

        trainer_fold = trainer.validate_fold(train, test)
        predictor_fold = predictor.validate_fold(train, test)
        if trainer_fold["target_stage"] != target:
            raise ValueError(f"{fold}: trainer resolved the wrong target stage.")
        if predictor_fold["target_stage"] != target:
            raise ValueError(f"{fold}: predictor resolved the wrong target stage.")
        if predictor_fold["source_stage"] != expected["previous"]:
            raise ValueError(f"{fold}: predictor resolved the wrong preceding stage.")
        if predictor_fold["future_stage"] != expected["future"]:
            raise ValueError(f"{fold}: predictor resolved the wrong following stage.")
        if not np.isclose(float(predictor_fold["alpha"]), float(expected["alpha"])):
            raise ValueError(f"{fold}: predictor interpolation weight is incorrect.")
        if not np.isclose(
            float(trainer_fold["next_observed_time"]),
            float(predictor_fold["future_time"]),
        ):
            raise ValueError(f"{fold}: trainer and predictor brackets differ.")

        with np.load(paths["preprocess"], allow_pickle=False) as model:
            required = {
                "hvg_names",
                "pca_mean",
                "pca_components",
                "gene_center",
                "gene_scale",
                "spatial_scale",
            }
            missing = sorted(required.difference(model.files))
            if missing:
                raise KeyError(f"{fold}: preprocessing model lacks {missing}.")
            hvg_names = model["hvg_names"].astype(str).tolist()
            if hvg_names != train.var_names.astype(str).tolist():
                raise ValueError(f"{fold}: preprocessing HVGs differ from H5AD.")
            if model["pca_components"].shape != (40, 2_000):
                raise ValueError(f"{fold}: PCA component matrix has the wrong shape.")

        text_hvgs = paths["hvg"].read_text(encoding="utf-8").splitlines()
        if text_hvgs != train.var_names.astype(str).tolist():
            raise ValueError(f"{fold}: hvg_genes.txt differs from H5AD.")

        return {
            "fold": fold,
            "status": "PASS",
            "target_stage": target,
            "previous_stage": predictor_fold["source_stage"],
            "future_stage": predictor_fold["future_stage"],
            "interpolation_alpha": float(predictor_fold["alpha"]),
            "n_train": int(train.n_obs),
            "n_test": int(test.n_obs),
            "n_hvg": int(train.n_vars),
            "training_file_contains_holdout": False,
            "trainer_validation": "PASS",
            "predictor_validation": "PASS",
            "train_h5ad_sha256": sha256(paths["train"]),
            "test_h5ad_sha256": sha256(paths["test"]),
            "preprocess_sha256": sha256(paths["preprocess"]),
        }
    finally:
        train.file.close()
        test.file.close()


def atomic_table(table: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    table.to_csv(temporary, sep="\t", index=False)
    os.replace(temporary, path)


def atomic_json(payload: dict[str, object], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    input_root = args.input_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    table_path = output_dir / "artista_loto_input_audit.tsv"
    json_path = output_dir / "artista_loto_input_audit.json"
    if not args.force and (table_path.exists() or json_path.exists()):
        raise FileExistsError(f"Audit outputs exist in {output_dir}; use --force.")

    rows = [audit_fold(input_root, fold, expected) for fold, expected in FOLDS.items()]
    table = pd.DataFrame(rows)
    payload = {
        "schema_version": 1,
        "dataset": "ARTISTA",
        "status": "PASS",
        "n_folds": len(rows),
        "all_targets_absent_from_training": True,
        "trainer_validation": "PASS",
        "bidirectional_predictor_validation": "PASS",
        "folds": rows,
    }
    atomic_table(table, table_path)
    atomic_json(payload, json_path)
    print(table.to_string(index=False))
    print("ARTISTA_LOTO_INPUT_AUDIT_STATUS=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
