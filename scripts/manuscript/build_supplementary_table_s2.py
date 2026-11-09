#!/usr/bin/env python3
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

EVIDENCE = (
    ROOT
    / "experiments"
    / "cross_dataset_evidence"
)

RUNS = (
    EVIDENCE
    / "CROSS_DATASET_FORMAL_RUN_METRICS.tsv"
)

FOLDS = (
    EVIDENCE
    / "CROSS_DATASET_FORMAL_FOLD_EFFECTS.tsv"
)

OUTDIR = (
    ROOT
    / "tables"
    / "supplementary"
)

TSV = (
    OUTDIR
    / "SUPPLEMENTARY_TABLE_S2_FORMAL_RUN_CONTRACT.tsv"
)

MD = (
    OUTDIR
    / "SUPPLEMENTARY_TABLE_S2_FORMAL_RUN_CONTRACT.md"
)


EXPECTED_FOLDS = {
    "ZESTA": (
        "zf5",
        "zf10",
        "zf12",
        "zf18",
    ),
    "Human": (
        "W08",
        "W09",
    ),
    "ARTISTA": (
        "5DPI",
        "10DPI",
        "15DPI",
    ),
}

EXPECTED_RUN_ROWS = {
    "ZESTA": 40,
    "Human": 20,
    "ARTISTA": 30,
}

EXPECTED_SEEDS_PER_ARM = 5
EXPECTED_ARMS = 2


def require_file(
    path: Path,
) -> None:

    if not path.is_file():
        raise FileNotFoundError(path)

    if path.stat().st_size <= 0:
        raise RuntimeError(
            f"Empty source file: {path}"
        )


def find_column(
    table: pd.DataFrame,
    candidates,
    label: str,
) -> str:

    lower_lookup = {
        str(column).lower():
            column
        for column in table.columns
    }

    for candidate in candidates:

        key = candidate.lower()

        if key in lower_lookup:
            return str(
                lower_lookup[key]
            )

    raise RuntimeError(
        f"Could not identify {label} column. "
        f"Available columns: "
        + ", ".join(
            map(
                str,
                table.columns,
            )
        )
    )


def load_inputs():

    require_file(RUNS)
    require_file(FOLDS)

    runs = pd.read_csv(
        RUNS,
        sep="\t",
    )

    folds = pd.read_csv(
        FOLDS,
        sep="\t",
    )

    if len(runs) != 90:
        raise RuntimeError(
            f"Expected 90 formal run rows; "
            f"found {len(runs)}"
        )

    if len(folds) != 63:
        raise RuntimeError(
            f"Expected 63 fold-effect rows; "
            f"found {len(folds)}"
        )

    return runs, folds


def resolve_schema(
    runs: pd.DataFrame,
):

    dataset_col = find_column(
        runs,
        (
            "dataset",
            "dataset_name",
        ),
        "dataset",
    )

    fold_col = find_column(
        runs,
        (
            "fold",
            "heldout_stage",
            "held_out_stage",
            "target_stage",
        ),
        "held-out fold",
    )

    model_col = find_column(
        runs,
        (
            "model",
            "method",
            "arm",
            "variant",
        ),
        "model/method",
    )

    seed_col = find_column(
        runs,
        (
            "seed",
            "random_seed",
        ),
        "seed",
    )

    return (
        dataset_col,
        fold_col,
        model_col,
        seed_col,
    )


def validate_fold_set(
    runs: pd.DataFrame,
    dataset_col: str,
    fold_col: str,
    folds: pd.DataFrame,
) -> None:

    run_pairs = set(
        zip(
            runs[
                dataset_col
            ].astype(str),
            runs[
                fold_col
            ].astype(str),
        )
    )

    expected_pairs = {
        (
            dataset,
            fold,
        )
        for dataset, fold_list
        in EXPECTED_FOLDS.items()
        for fold in fold_list
    }

    if run_pairs != expected_pairs:

        raise RuntimeError(
            "Formal run fold set does not match "
            "the frozen manuscript contract."
        )

    fold_pairs = set(
        zip(
            folds[
                "dataset"
            ].astype(str),
            folds[
                "fold"
            ].astype(str),
        )
    )

    if fold_pairs != expected_pairs:

        raise RuntimeError(
            "Fold-effect table and formal-run table "
            "do not contain the same held-out folds."
        )

    print(
        "RUN_TO_FOLD_EFFECT_STAGE_SET_MATCH=PASS"
    )


def build_table(
    runs: pd.DataFrame,
    dataset_col: str,
    fold_col: str,
    model_col: str,
    seed_col: str,
) -> pd.DataFrame:

    rows = []

    global_arms = sorted(
        runs[
            model_col
        ]
        .astype(str)
        .unique()
        .tolist()
    )

    if len(global_arms) != EXPECTED_ARMS:

        raise RuntimeError(
            f"Expected exactly {EXPECTED_ARMS} formal arms; "
            f"found {global_arms}"
        )

    for dataset, expected_folds in EXPECTED_FOLDS.items():

        subset = runs.loc[
            runs[
                dataset_col
            ].astype(str).eq(
                dataset
            )
        ].copy()

        expected_rows = (
            EXPECTED_RUN_ROWS[
                dataset
            ]
        )

        if len(subset) != expected_rows:

            raise RuntimeError(
                f"{dataset}: expected {expected_rows} runs; "
                f"found {len(subset)}"
            )

        observed_folds = tuple(
            sorted(
                subset[
                    fold_col
                ]
                .astype(str)
                .unique()
                .tolist(),
                key=lambda value:
                    list(
                        expected_folds
                    ).index(
                        value
                    ),
            )
        )

        if observed_folds != expected_folds:

            raise RuntimeError(
                f"{dataset}: unexpected fold order/set: "
                f"{observed_folds}"
            )

        arms = sorted(
            subset[
                model_col
            ]
            .astype(str)
            .unique()
            .tolist()
        )

        if arms != global_arms:

            raise RuntimeError(
                f"{dataset}: method arms differ from "
                "the global formal contract."
            )

        seed_sets = []

        for fold in expected_folds:

            fold_subset = subset.loc[
                subset[
                    fold_col
                ].astype(str).eq(
                    fold
                )
            ]

            if len(
                fold_subset
            ) != (
                EXPECTED_ARMS
                * EXPECTED_SEEDS_PER_ARM
            ):

                raise RuntimeError(
                    f"{dataset}/{fold}: expected "
                    f"{EXPECTED_ARMS * EXPECTED_SEEDS_PER_ARM} "
                    f"formal runs; found {len(fold_subset)}"
                )

            arm_seed_sets = []

            for arm in arms:

                arm_subset = fold_subset.loc[
                    fold_subset[
                        model_col
                    ].astype(str).eq(
                        arm
                    )
                ]

                seeds = tuple(
                    sorted(
                        arm_subset[
                            seed_col
                        ]
                        .astype(str)
                        .unique()
                        .tolist()
                    )
                )

                if len(
                    seeds
                ) != EXPECTED_SEEDS_PER_ARM:

                    raise RuntimeError(
                        f"{dataset}/{fold}/{arm}: expected "
                        f"{EXPECTED_SEEDS_PER_ARM} unique seeds; "
                        f"found {len(seeds)}"
                    )

                if len(
                    arm_subset
                ) != EXPECTED_SEEDS_PER_ARM:

                    raise RuntimeError(
                        f"{dataset}/{fold}/{arm}: duplicate "
                        "or repeated seed rows detected."
                    )

                arm_seed_sets.append(
                    seeds
                )

            if len(
                set(
                    arm_seed_sets
                )
            ) != 1:

                raise RuntimeError(
                    f"{dataset}/{fold}: method arms do not "
                    "share the same seed set."
                )

            seed_sets.append(
                arm_seed_sets[
                    0
                ]
            )

        if len(
            set(
                seed_sets
            )
        ) != 1:

            raise RuntimeError(
                f"{dataset}: held-out folds do not "
                "share the same five-seed contract."
            )

        shared_seeds = (
            seed_sets[
                0
            ]
        )

        rows.append(
            {
                "Dataset":
                    dataset,

                "Held_out_stages":
                    "; ".join(
                        expected_folds
                    ),

                "Independent_heldout_folds":
                    len(
                        expected_folds
                    ),

                "Formal_arms":
                    "; ".join(
                        arms
                    ),

                "Seeds_per_arm_per_fold":
                    EXPECTED_SEEDS_PER_ARM,

                "Seed_set":
                    "; ".join(
                        shared_seeds
                    ),

                "Runs_per_fold":
                    (
                        EXPECTED_ARMS
                        * EXPECTED_SEEDS_PER_ARM
                    ),

                "Formal_run_rows":
                    len(
                        subset
                    ),

                "Independent_evaluation_unit":
                    "held-out stage",

                "Seed_role":
                    "nested computational replicate",
            }
        )

    table = pd.DataFrame(
        rows
    )

    if table[
        "Formal_run_rows"
    ].sum() != 90:

        raise RuntimeError(
            "Dataset formal-run counts do not sum to 90."
        )

    return table


def write_markdown(
    table: pd.DataFrame,
) -> None:

    lines = [
        (
            "Supplementary Table S2. "
            "Formal held-out benchmark run contract."
        ),
        "",
        (
            "Each held-out stage is an independent evaluation unit. "
            "The two formal method arms are evaluated using the same "
            "five computational seeds within every fold. Seeds are "
            "nested computational replicates and are not treated as "
            "independent biological samples."
        ),
        "",
    ]

    columns = list(
        table.columns
    )

    lines.append(
        "| "
        + " | ".join(
            columns
        )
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

        lines.append(
            "| "
            + " | ".join(
                str(
                    row[
                        column
                    ]
                )
                for column in columns
            )
            + " |"
        )

    lines.extend(
        [
            "",
            (
                "Total formal run rows: 90 "
                "(ZESTA 40; Human 20; ARTISTA 30)."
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
        "ChronoVCR — SUPPLEMENTARY TABLE S2 "
        "FORMAL RUN CONTRACT"
    )
    print("=" * 132)

    runs, folds = load_inputs()

    print(
        "FROZEN_RUN_METRICS_INPUT=PASS"
    )

    print(
        f"FORMAL_RUN_ROWS={len(runs)}"
    )

    print(
        f"FOLD_EFFECT_ROWS={len(folds)}"
    )

    (
        dataset_col,
        fold_col,
        model_col,
        seed_col,
    ) = resolve_schema(
        runs
    )

    print()
    print(
        "RESOLVED RUN TABLE SCHEMA"
    )
    print("-" * 132)

    print(
        f"dataset_column={dataset_col}"
    )

    print(
        f"fold_column={fold_col}"
    )

    print(
        f"model_column={model_col}"
    )

    print(
        f"seed_column={seed_col}"
    )

    validate_fold_set(
        runs,
        dataset_col,
        fold_col,
        folds,
    )

    table = build_table(
        runs,
        dataset_col,
        fold_col,
        model_col,
        seed_col,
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
    print(
        "SUPPLEMENTARY TABLE S2 CONTENT"
    )
    print("=" * 132)

    print(
        table.to_string(
            index=False
        )
    )

    print()
    print("=" * 132)
    print(
        "FORMAL RUN CONTRACT"
    )
    print("=" * 132)

    print(
        "PASS: ZESTA = 4 folds × "
        "2 arms × 5 seeds = 40 runs"
    )

    print(
        "PASS: Human = 2 folds × "
        "2 arms × 5 seeds = 20 runs"
    )

    print(
        "PASS: ARTISTA = 3 folds × "
        "2 arms × 5 seeds = 30 runs"
    )

    print(
        "PASS: total formal runs = 90"
    )

    print(
        "PASS: both formal arms share the same "
        "five-seed set within every held-out fold"
    )

    print(
        "PASS: held-out stages remain the "
        "independent evaluation units"
    )

    print(
        "PASS: seeds remain nested computational replicates"
    )

    print()
    print(
        f"TSV={TSV}"
    )

    print(
        f"MARKDOWN={MD}"
    )

    print()
    print(
        "No model was trained."
    )

    print(
        "No prediction was regenerated."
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
        "SUPPLEMENTARY_TABLE_S2_STATUS=PASS"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
