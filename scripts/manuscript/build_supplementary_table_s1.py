#!/usr/bin/env python3
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

EVIDENCE = (
    ROOT
    / "experiments"
    / "cross_dataset_evidence"
)

FOLDS = (
    EVIDENCE
    / "CROSS_DATASET_FORMAL_FOLD_EFFECTS.tsv"
)

SUMMARY = (
    EVIDENCE
    / "CROSS_DATASET_FORMAL_DATASET_SUMMARY.tsv"
)

OUTDIR = (
    ROOT
    / "tables"
    / "supplementary"
)

TSV = (
    OUTDIR
    / "SUPPLEMENTARY_TABLE_S1_FOLD_LEVEL_BENCHMARK.tsv"
)

MD = (
    OUTDIR
    / "SUPPLEMENTARY_TABLE_S1_FOLD_LEVEL_BENCHMARK.md"
)


DATASET_ORDER = {
    "ZESTA": 0,
    "Human": 1,
    "ARTISTA": 2,
}

FOLD_ORDER = {
    ("ZESTA", "zf5"): 0,
    ("ZESTA", "zf10"): 1,
    ("ZESTA", "zf12"): 2,
    ("ZESTA", "zf18"): 3,

    ("Human", "W08"): 0,
    ("Human", "W09"): 1,

    ("ARTISTA", "5DPI"): 0,
    ("ARTISTA", "10DPI"): 1,
    ("ARTISTA", "15DPI"): 2,
}

METRIC_ORDER = {
    "gene_sliced_w1": 0,
    "gene_rbf_mmd2": 1,
    "gene_centroid_rmse": 2,
    "spatial_rigid_sliced_w1": 3,
    "spatial_rigid_chamfer": 4,
    "spatial_rigid_sinkhorn_divergence_rmse": 5,
    "spatial_radial_w1": 6,
}

METRIC_LABELS = {
    "gene_sliced_w1": "Gene SW1",
    "gene_rbf_mmd2": "Gene MMD²",
    "gene_centroid_rmse": "Gene centroid RMSE",
    "spatial_rigid_sliced_w1": "Spatial SW1",
    "spatial_rigid_chamfer": "Chamfer",
    "spatial_rigid_sinkhorn_divergence_rmse":
        "Sinkhorn divergence RMSE",
    "spatial_radial_w1": "Radial W1",
}


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)

    if path.stat().st_size <= 0:
        raise RuntimeError(
            f"Empty source file: {path}"
        )


def load_inputs():
    require_file(FOLDS)
    require_file(SUMMARY)

    folds = pd.read_csv(
        FOLDS,
        sep="\t",
    )

    summary = pd.read_csv(
        SUMMARY,
        sep="\t",
    )

    fold_required = {
        "dataset",
        "fold",
        "metric",
        "fold_improvement_percent",
    }

    summary_required = {
        "dataset",
        "metric",
        "macro_mean_fold_improvement_percent",
        "folds_improved",
        "folds_total",
        "exact_one_sided_sign_p",
        "bh_q_value",
    }

    missing = fold_required - set(
        folds.columns
    )

    if missing:
        raise RuntimeError(
            "Fold table missing columns: "
            + ", ".join(sorted(missing))
        )

    missing = summary_required - set(
        summary.columns
    )

    if missing:
        raise RuntimeError(
            "Summary table missing columns: "
            + ", ".join(sorted(missing))
        )

    if len(folds) != 63:
        raise RuntimeError(
            f"Expected 63 fold-level rows; "
            f"found {len(folds)}"
        )

    if len(summary) != 21:
        raise RuntimeError(
            f"Expected 21 dataset-summary rows; "
            f"found {len(summary)}"
        )

    expected_folds = set(
        FOLD_ORDER.keys()
    )

    observed_folds = set(
        zip(
            folds["dataset"],
            folds["fold"],
        )
    )

    if observed_folds != expected_folds:
        raise RuntimeError(
            "Observed held-out fold set does not "
            "match the frozen manuscript contract."
        )

    if set(folds["metric"]) != set(
        METRIC_ORDER
    ):
        raise RuntimeError(
            "Unexpected fold-level metric set."
        )

    if folds.duplicated(
        [
            "dataset",
            "fold",
            "metric",
        ]
    ).any():
        raise RuntimeError(
            "Duplicate dataset × fold × metric rows."
        )

    values = folds[
        "fold_improvement_percent"
    ].to_numpy(
        dtype=float
    )

    if not np.isfinite(values).all():
        raise RuntimeError(
            "Non-finite fold improvement values."
        )

    return folds, summary


def validate_summary_contract(
    folds: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:

    summary_index = summary.set_index(
        [
            "dataset",
            "metric",
        ]
    )

    for (
        dataset,
        metric,
    ), group in folds.groupby(
        [
            "dataset",
            "metric",
        ],
        sort=False,
    ):

        values = group[
            "fold_improvement_percent"
        ].to_numpy(
            dtype=float
        )

        observed_mean = float(
            values.mean()
        )

        observed_improved = int(
            (
                values > 0.0
            ).sum()
        )

        expected = summary_index.loc[
            (
                dataset,
                metric,
            )
        ]

        frozen_mean = float(
            expected[
                "macro_mean_fold_improvement_percent"
            ]
        )

        frozen_improved = int(
            expected[
                "folds_improved"
            ]
        )

        frozen_total = int(
            expected[
                "folds_total"
            ]
        )

        if not np.isclose(
            observed_mean,
            frozen_mean,
            rtol=0.0,
            atol=1e-8,
        ):
            raise RuntimeError(
                f"{dataset}/{metric}: "
                "fold mean does not match frozen summary."
            )

        if observed_improved != frozen_improved:
            raise RuntimeError(
                f"{dataset}/{metric}: "
                "fold-direction count mismatch."
            )

        if len(values) != frozen_total:
            raise RuntimeError(
                f"{dataset}/{metric}: "
                "fold count mismatch."
            )

    print(
        "FOLD_TO_DATASET_SUMMARY_MATCH=PASS"
    )


def build_table(
    folds: pd.DataFrame,
    summary: pd.DataFrame,
) -> pd.DataFrame:

    summary_small = summary[
        [
            "dataset",
            "metric",
            "macro_mean_fold_improvement_percent",
            "folds_improved",
            "folds_total",
            "exact_one_sided_sign_p",
            "bh_q_value",
        ]
    ].copy()

    table = folds[
        [
            "dataset",
            "fold",
            "metric",
            "fold_improvement_percent",
        ]
    ].merge(
        summary_small,
        on=[
            "dataset",
            "metric",
        ],
        how="left",
        validate="many_to_one",
    )

    table["Metric"] = table[
        "metric"
    ].map(
        METRIC_LABELS
    )

    table["dataset_order"] = table[
        "dataset"
    ].map(
        DATASET_ORDER
    )

    table["fold_order"] = [
        FOLD_ORDER[
            (
                dataset,
                fold,
            )
        ]
        for dataset, fold in zip(
            table["dataset"],
            table["fold"],
        )
    ]

    table["metric_order"] = table[
        "metric"
    ].map(
        METRIC_ORDER
    )

    table = table.sort_values(
        [
            "dataset_order",
            "fold_order",
            "metric_order",
        ]
    )

    output = pd.DataFrame(
        {
            "Dataset":
                table["dataset"],

            "Held-out_stage":
                table["fold"],

            "Metric":
                table["Metric"],

            "TC_improvement_percent":
                table[
                    "fold_improvement_percent"
                ].round(6),

            "Dataset_macro_mean_percent":
                table[
                    "macro_mean_fold_improvement_percent"
                ].round(6),

            "Folds_improved":
                table[
                    "folds_improved"
                ].astype(int),

            "Folds_total":
                table[
                    "folds_total"
                ].astype(int),

            "Exact_one_sided_sign_p":
                table[
                    "exact_one_sided_sign_p"
                ].round(6),

            "BH_q":
                table[
                    "bh_q_value"
                ].round(6),
        }
    )

    return output.reset_index(
        drop=True
    )


def write_markdown(
    table: pd.DataFrame,
) -> None:

    lines = [
        (
            "Supplementary Table S1. "
            "Fold-level held-out benchmark effects."
        ),
        "",
        (
            "Positive TC improvement indicates lower held-out "
            "error for ChronoVCR relative to Original stVCR. "
            "Held-out stages are the independent evaluation units; "
            "computational seeds are nested replicates."
        ),
        "",
    ]

    columns = list(
        table.columns
    )

    lines.append(
        "| "
        + " | ".join(columns)
        + " |"
    )

    lines.append(
        "| "
        + " | ".join(
            ["---"] * len(columns)
        )
        + " |"
    )

    for _, row in table.iterrows():

        values = []

        for column in columns:

            value = row[column]

            if column in {
                "TC_improvement_percent",
                "Dataset_macro_mean_percent",
            }:
                values.append(
                    f"{float(value):+.2f}%"
                )

            elif column in {
                "Exact_one_sided_sign_p",
                "BH_q",
            }:
                values.append(
                    f"{float(value):.4f}"
                )

            else:
                values.append(
                    str(value)
                )

        lines.append(
            "| "
            + " | ".join(values)
            + " |"
        )

    lines.extend(
        [
            "",
            (
                "No statistical significance is claimed; "
                "dataset-level exact sign tests use held-out folds, "
                "not computational seeds, as independent units."
            ),
        ]
    )

    MD.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> int:

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 132)
    print(
        "ChronoVCR — SUPPLEMENTARY TABLE S1"
    )
    print("=" * 132)

    folds, summary = load_inputs()

    print(
        "FROZEN_FOLD_INPUT=PASS"
    )
    print(
        f"FOLD_ROWS={len(folds)}"
    )
    print(
        f"SUMMARY_ROWS={len(summary)}"
    )
    print(
        f"INDEPENDENT_HELDOUT_STAGES={folds[['dataset','fold']].drop_duplicates().shape[0]}"
    )

    validate_summary_contract(
        folds,
        summary,
    )

    table = build_table(
        folds,
        summary,
    )

    if len(table) != 63:
        raise RuntimeError(
            "Supplementary Table S1 must contain "
            "exactly 63 rows."
        )

    table.to_csv(
        TSV,
        sep="\t",
        index=False,
    )

    write_markdown(
        table
    )

    print()
    print("=" * 132)
    print("SUPPLEMENTARY TABLE S1 CONTENT")
    print("=" * 132)

    print(
        table.to_string(
            index=False
        )
    )

    print()
    print("=" * 132)
    print("SUPPLEMENTARY CONTRACT")
    print("=" * 132)

    print(
        "PASS: 9 independent held-out stages × "
        "7 frozen metrics = 63 rows"
    )

    print(
        "PASS: all fold means reproduce "
        "the frozen dataset-level summary"
    )

    print(
        "PASS: fold directional counts reproduce "
        "the frozen dataset-level summary"
    )

    print(
        "PASS: computational seeds are not treated "
        "as independent biological replicates"
    )

    print(
        "PASS: no new inferential test is performed"
    )

    print()
    print(f"TSV={TSV}")
    print(f"MARKDOWN={MD}")

    print()
    print(
        "No model was trained."
    )
    print(
        "No held-out metric was recomputed."
    )
    print(
        "No frozen source result was modified."
    )
    print(
        "No backup was created."
    )

    print()
    print(
        "SUPPLEMENTARY_TABLE_S1_STATUS=PASS"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
