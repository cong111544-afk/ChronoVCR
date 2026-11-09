#!/usr/bin/env python3
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

OUTDIR = (
    ROOT
    / "experiments"
    / "figure2_synthetic"
)

OUTPUT = (
    OUTDIR
    / "FIGURE2_SYNTHETIC_SOURCE_CANDIDATES.tsv"
)


TEXT_EXTENSIONS = {
    ".tsv",
    ".csv",
    ".json",
    ".log",
    ".txt",
}

SKIP_PARTS = {
    ".git",
    "__pycache__",
    "figures",
    "figure2_synthetic",
}

PATH_TERMS = (
    "synthetic",
    "ground_truth",
    "ground-truth",
    "benchmark",
)

METRIC_TERMS = (
    "diag_tc",
    "tc_diag",
    "direction_change",
    "speed_change",
    "match_mean",
    "match_loss",
    "spatial_v_rmse",
    "gene_v_rmse",
    "state_v_rmse",
    "spatial_traj_rmse",
    "gene_traj_rmse",
    "state_traj_rmse",
    "endpoint_spatial_rmse",
    "endpoint_gene_rmse",
    "endpoint_state_rmse",
    "velocity_cosine",
    "spatial_velocity_cosine",
)


def skipped(
    path: Path,
) -> bool:

    relative = path.relative_to(
        ROOT
    )

    return any(
        part in SKIP_PARTS
        for part in relative.parts
    )


def path_relevant(
    path: Path,
) -> bool:

    text = str(
        path.relative_to(ROOT)
    ).lower()

    return any(
        term in text
        for term in PATH_TERMS
    )


def safe_text(
    path: Path,
) -> str:

    if path.stat().st_size > 20_000_000:
        return ""

    try:
        return path.read_text(
            encoding="utf-8",
            errors="replace",
        )
    except Exception:
        return ""


def metric_hits(
    text: str,
) -> list[str]:

    lower = text.lower()

    return [
        metric
        for metric in METRIC_TERMS
        if metric.lower() in lower
    ]


def inspect_table(
    path: Path,
) -> tuple[
    int | None,
    int | None,
    str,
]:

    try:
        if path.suffix.lower() == ".tsv":
            table = pd.read_csv(
                path,
                sep="\t",
                nrows=50,
            )

        elif path.suffix.lower() == ".csv":
            table = pd.read_csv(
                path,
                nrows=50,
            )

        else:
            return None, None, ""

    except Exception:
        return None, None, ""

    return (
        int(len(table)),
        int(len(table.columns)),
        ";".join(
            map(
                str,
                table.columns,
            )
        ),
    )


def inspect_json(
    path: Path,
) -> str:

    if path.suffix.lower() != ".json":
        return ""

    try:
        with path.open(
            "r",
            encoding="utf-8",
        ) as handle:

            payload = json.load(
                handle
            )

    except Exception:
        return ""

    if isinstance(
        payload,
        dict,
    ):
        return ";".join(
            map(
                str,
                payload.keys(),
            )
        )

    return type(
        payload
    ).__name__


def candidate_score(
    path: Path,
    hits: list[str],
    columns: str,
    json_keys: str,
) -> int:

    name = path.name.lower()
    relative = str(
        path.relative_to(ROOT)
    ).lower()

    score = 0

    if "synthetic" in relative:
        score += 5

    if "summary" in name:
        score += 4

    if "benchmark" in name:
        score += 4

    if "formal" in relative or "formal" in name:
        score += 3

    if "final" in name or "frozen" in name:
        score += 3

    if "aggregate" in name or "metrics" in name:
        score += 2

    score += min(
        len(hits),
        10,
    )

    searchable_schema = (
        columns.lower()
        + " "
        + json_keys.lower()
    )

    for metric in METRIC_TERMS:
        if metric.lower() in searchable_schema:
            score += 1

    return score


def main() -> int:

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 132)
    print("ChronoVCR — FIGURE 2 SYNTHETIC SOURCE AUDIT")
    print("=" * 132)

    print(
        f"ROOT={ROOT}"
    )

    candidates = []

    for path in ROOT.rglob("*"):

        if not path.is_file():
            continue

        if skipped(path):
            continue

        suffix = path.suffix.lower()

        if suffix not in TEXT_EXTENSIONS:
            continue

        relevant_by_path = path_relevant(
            path
        )

        text = safe_text(
            path
        )

        hits = metric_hits(
            text
        )

        if (
            not relevant_by_path
            and not hits
        ):
            continue

        preview_rows, n_columns, columns = inspect_table(
            path
        )

        json_keys = inspect_json(
            path
        )

        score = candidate_score(
            path,
            hits,
            columns,
            json_keys,
        )

        candidates.append(
            {
                "score":
                    score,

                "path":
                    str(path),

                "relative_path":
                    str(
                        path.relative_to(ROOT)
                    ),

                "extension":
                    suffix,

                "size_bytes":
                    int(
                        path.stat().st_size
                    ),

                "path_mentions_synthetic":
                    bool(
                        "synthetic"
                        in str(
                            path.relative_to(ROOT)
                        ).lower()
                    ),

                "metric_hit_count":
                    len(hits),

                "metric_hits":
                    ";".join(
                        hits
                    ),

                "preview_rows":
                    preview_rows,

                "n_columns":
                    n_columns,

                "columns":
                    columns,

                "json_top_level_keys":
                    json_keys,
            }
        )

    if not candidates:
        raise RuntimeError(
            "No synthetic-result candidate files were found."
        )

    table = (
        pd.DataFrame(
            candidates
        )
        .sort_values(
            [
                "score",
                "metric_hit_count",
                "relative_path",
            ],
            ascending=[
                False,
                False,
                True,
            ],
        )
        .reset_index(
            drop=True
        )
    )

    table.to_csv(
        OUTPUT,
        sep="\t",
        index=False,
    )

    print()
    print(
        f"CANDIDATE_COUNT={len(table)}"
    )

    print()
    print("=" * 132)
    print("TOP SYNTHETIC SOURCE CANDIDATES")
    print("=" * 132)

    display = table.head(
        30
    )

    for rank, row in display.iterrows():

        print()
        print(
            f"[{rank + 1}] score={int(row['score'])}"
        )

        print(
            f"path={row['relative_path']}"
        )

        print(
            f"size_bytes={int(row['size_bytes'])}"
        )

        print(
            f"metric_hits={row['metric_hits']}"
        )

        if pd.notna(
            row[
                "n_columns"
            ]
        ):

            print(
                f"n_columns={int(row['n_columns'])}"
            )

        if str(
            row[
                "columns"
            ]
        ).strip():

            print(
                f"columns={row['columns']}"
            )

        if str(
            row[
                "json_top_level_keys"
            ]
        ).strip():

            print(
                "json_top_level_keys="
                f"{row['json_top_level_keys']}"
            )

    print()
    print("=" * 132)
    print("FIGURE 2 SOURCE CONTRACT")
    print("=" * 132)

    print(
        "This audit only inventories existing synthetic-result files."
    )

    print(
        "No candidate is automatically declared authoritative."
    )

    print(
        "No synthetic benchmark is rerun."
    )

    print(
        "No metric is recomputed."
    )

    print(
        "No old result is overwritten."
    )

    print(
        "The next step is to identify one frozen source before plotting Figure 2."
    )

    print()
    print(
        f"OUTPUT={OUTPUT}"
    )

    print()
    print(
        "FIGURE2_SYNTHETIC_SOURCE_AUDIT_STATUS=PASS"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
