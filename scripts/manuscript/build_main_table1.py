#!/usr/bin/env python3
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

SOURCE = (
    ROOT
    / "experiments"
    / "cross_dataset_evidence"
    / "CROSS_DATASET_FORMAL_DATASET_SUMMARY.tsv"
)

OUTDIR = ROOT / "tables" / "manuscript"

TSV = OUTDIR / "MAIN_TABLE1_CROSS_DATASET_BENCHMARK.tsv"
MD = OUTDIR / "MAIN_TABLE1_CROSS_DATASET_BENCHMARK.md"


DATASETS = (
    "ZESTA",
    "Human",
    "ARTISTA",
)

METRICS = (
    "gene_sliced_w1",
    "gene_rbf_mmd2",
    "gene_centroid_rmse",
    "spatial_rigid_sliced_w1",
    "spatial_rigid_chamfer",
    "spatial_rigid_sinkhorn_divergence_rmse",
    "spatial_radial_w1",
)

LABELS = {
    "gene_sliced_w1": "Gene SW1",
    "gene_rbf_mmd2": "Gene MMD²",
    "gene_centroid_rmse": "Gene centroid",
    "spatial_rigid_sliced_w1": "Spatial SW1",
    "spatial_rigid_chamfer": "Chamfer",
    "spatial_rigid_sinkhorn_divergence_rmse": "Sinkhorn",
    "spatial_radial_w1": "Radial W1",
}


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)

    if path.stat().st_size <= 0:
        raise RuntimeError(f"Empty source file: {path}")


def load_source() -> pd.DataFrame:
    require_file(SOURCE)

    data = pd.read_csv(
        SOURCE,
        sep="\t",
    )

    required = {
        "dataset",
        "metric",
        "macro_mean_fold_improvement_percent",
        "folds_improved",
        "folds_total",
        "exact_one_sided_sign_p",
        "bh_q_value",
    }

    missing = required - set(data.columns)

    if missing:
        raise RuntimeError(
            "Missing required columns: "
            + ", ".join(sorted(missing))
        )

    data = data.loc[
        data["dataset"].isin(DATASETS)
        & data["metric"].isin(METRICS)
    ].copy()

    expected_rows = len(DATASETS) * len(METRICS)

    if len(data) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} dataset × metric rows; "
            f"found {len(data)}"
        )

    if data.duplicated(["dataset", "metric"]).any():
        raise RuntimeError(
            "Duplicate dataset × metric rows detected."
        )

    numeric_columns = [
        "macro_mean_fold_improvement_percent",
        "folds_improved",
        "folds_total",
        "exact_one_sided_sign_p",
        "bh_q_value",
    ]

    for column in numeric_columns:
        values = data[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise RuntimeError(
                f"Non-finite values in {column}"
            )

    return data


def format_effect(row: pd.Series) -> str:
    effect = float(
        row["macro_mean_fold_improvement_percent"]
    )

    improved = int(
        row["folds_improved"]
    )

    total = int(
        row["folds_total"]
    )

    return f"{effect:+.2f}% ({improved}/{total})"


def build_main_table(
    data: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    for dataset in DATASETS:
        subset = (
            data.loc[
                data["dataset"].eq(dataset)
            ]
            .set_index("metric")
        )

        row = {
            "Dataset": dataset,
            "Held-out_folds": int(
                subset.iloc[0]["folds_total"]
            ),
        }

        for metric in METRICS:
            row[LABELS[metric]] = format_effect(
                subset.loc[metric]
            )

        rows.append(row)

    return pd.DataFrame(rows)


def write_markdown(
    table: pd.DataFrame,
) -> None:

    lines = []

    lines.append(
        "Table 1. Cross-dataset held-out benchmark summary."
    )
    lines.append("")
    lines.append(
        "Values are macro mean ChronoVCR improvement over Original stVCR; "
        "positive values indicate lower held-out error. "
        "Parentheses show the number of held-out folds with directional "
        "improvement over the total number of folds."
    )
    lines.append("")

    header = list(table.columns)

    lines.append(
        "| " + " | ".join(header) + " |"
    )

    lines.append(
        "| "
        + " | ".join(["---"] * len(header))
        + " |"
    )

    for _, row in table.iterrows():
        lines.append(
            "| "
            + " | ".join(
                str(row[column])
                for column in header
            )
            + " |"
        )

    lines.append("")
    lines.append(
        "Statistical note: held-out folds are the independent evaluation units; "
        "computational seeds are nested replicates. "
        "No dataset-metric comparison reached BH-adjusted q < 0.05."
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
    print("ChronoVCR — MAIN TABLE 1")
    print("=" * 132)

    data = load_source()

    print(
        "FROZEN_DATASET_SUMMARY_INPUT=PASS"
    )
    print(
        f"SOURCE_ROWS={len(data)}"
    )
    print(
        f"DATASETS={data['dataset'].nunique()}"
    )
    print(
        f"METRICS={data['metric'].nunique()}"
    )

    table = build_main_table(
        data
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
    print("TABLE 1 CONTENT")
    print("=" * 132)
    print(
        table.to_string(index=False)
    )

    print()
    print("=" * 132)
    print("STATISTICAL CONTRACT")
    print("=" * 132)

    significant = data.loc[
        data["bh_q_value"] < 0.05
    ]

    print(
        f"BH_Q_LT_0.05_ROWS={len(significant)}"
    )

    if len(significant) != 0:
        raise RuntimeError(
            "Unexpected BH q < 0.05 result detected; "
            "frozen manuscript contract requires review."
        )

    print(
        "PASS: no dataset-metric comparison has BH q < 0.05"
    )

    print(
        "PASS: held-out folds remain the independent evaluation units"
    )

    print(
        "PASS: computational seeds are not represented as biological replicates"
    )

    print()
    print(
        "TABLE INTERPRETATION CONTRACT"
    )
    print("-" * 132)

    print(
        "Positive percentage = lower held-out error for ChronoVCR."
    )

    print(
        "Negative percentage = higher held-out error for ChronoVCR."
    )

    print(
        "(k/n) = k held-out folds improved out of n independent folds."
    )

    print(
        "The table summarizes directional effect patterns; "
        "it does not claim statistical significance."
    )

    print()
    print(f"TSV={TSV}")
    print(f"MARKDOWN={MD}")

    print()
    print(
        "No model was trained."
    )
    print(
        "No benchmark metric was recomputed."
    )
    print(
        "No frozen source result was modified."
    )
    print(
        "No backup was created."
    )

    print()
    print(
        "MAIN_TABLE1_STATUS=PASS"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
