#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path

import anndata as ad
import pandas as pd
from chronovcr.paths import data_root, run_root


ROOT = Path(__file__).resolve().parents[2]

DATA = data_root()

OUTDIR = (
    run_root()
    / "cross_dataset_evidence"
)

OUTPUT = (
    OUTDIR
    / "CROSS_DATASET_BIOLOGICAL_ANNOTATION_COLUMNS.tsv"
)


FILES = (
    (
        "ZESTA",
        "zf5",
        DATA
        / "ZESTA"
        / "loto"
        / "holdout_zf5"
        / "zesta_loto_test.h5ad",
    ),
    (
        "ZESTA",
        "zf10",
        DATA
        / "ZESTA"
        / "loto"
        / "holdout_zf10"
        / "zesta_loto_test.h5ad",
    ),
    (
        "ZESTA",
        "zf12",
        DATA
        / "ZESTA"
        / "loto"
        / "holdout_zf12"
        / "zesta_loto_test.h5ad",
    ),
    (
        "ZESTA",
        "zf18",
        DATA
        / "ZESTA"
        / "loto"
        / "holdout_zf18"
        / "zesta_loto_test.h5ad",
    ),
    (
        "Human",
        "W08",
        DATA
        / "GSE219122"
        / "loto"
        / "holdout_W08"
        / "spinal_loto_test.h5ad",
    ),
    (
        "Human",
        "W09",
        DATA
        / "GSE219122"
        / "loto"
        / "holdout_W09"
        / "spinal_loto_test.h5ad",
    ),
    (
        "ARTISTA",
        "5DPI",
        ROOT
        / "data"
        / "ARTISTA_external_validation"
        / "loto"
        / "holdout_5DPI"
        / "artista_loto_test.h5ad",
    ),
    (
        "ARTISTA",
        "10DPI",
        ROOT
        / "data"
        / "ARTISTA_external_validation"
        / "loto"
        / "holdout_10DPI"
        / "artista_loto_test.h5ad",
    ),
    (
        "ARTISTA",
        "15DPI",
        ROOT
        / "data"
        / "ARTISTA_external_validation"
        / "loto"
        / "holdout_15DPI"
        / "artista_loto_test.h5ad",
    ),
)


BIOLOGICAL_TERMS = (
    "cell",
    "type",
    "cluster",
    "annotation",
    "lineage",
    "state",
    "region",
    "tissue",
    "organ",
    "inj",
    "uninj",
    "class",
    "identity",
    "compartment",
    "layer",
)


def is_candidate(
    column: str,
    unique_count: int,
) -> bool:

    name = column.lower()

    if any(
        term in name
        for term in BIOLOGICAL_TERMS
    ):
        return True

    return (
        2
        <= unique_count
        <= 50
    )


def compact_counts(
    series: pd.Series,
    limit: int = 25,
) -> str:

    counts = (
        series
        .astype("string")
        .fillna("<NA>")
        .value_counts(
            dropna=False
        )
    )

    parts = []

    for value, count in counts.iloc[
        :limit
    ].items():

        clean = str(
            value
        ).replace(
            "\t",
            " ",
        ).replace(
            "\n",
            " ",
        )

        parts.append(
            f"{clean}:{int(count)}"
        )

    if len(
        counts
    ) > limit:
        parts.append(
            f"...({len(counts) - limit} more)"
        )

    return "; ".join(
        parts
    )


def main() -> int:

    rows = []

    print(
        "=" * 132
    )

    print(
        "ChronoVCR — CROSS-DATASET BIOLOGICAL ANNOTATION AUDIT"
    )

    print(
        "=" * 132
    )

    print()

    for dataset, fold, path in FILES:

        print(
            "=" * 132
        )

        print(
            f"{dataset} | {fold}"
        )

        print(
            "=" * 132
        )

        print(
            f"FILE={path}"
        )

        if not path.is_file():
            raise FileNotFoundError(
                path
            )

        data = ad.read_h5ad(
            path,
            backed="r",
        )

        try:

            print(
                f"n_obs={data.n_obs}"
            )

            print(
                f"n_vars={data.n_vars}"
            )

            print(
                f"obs_columns={len(data.obs.columns)}"
            )

            print()

            print(
                "OBS COLUMN AUDIT"
            )

            print(
                "-" * 132
            )

            for column in data.obs.columns:

                series = data.obs[
                    column
                ]

                unique_count = int(
                    series.nunique(
                        dropna=False
                    )
                )

                candidate = is_candidate(
                    str(
                        column
                    ),
                    unique_count,
                )

                rows.append(
                    {
                        "dataset":
                            dataset,

                        "fold":
                            fold,

                        "column":
                            str(
                                column
                            ),

                        "dtype":
                            str(
                                series.dtype
                            ),

                        "unique_values":
                            unique_count,

                        "biological_candidate":
                            bool(
                                candidate
                            ),
                    }
                )

                print(
                    f"{column}\t"
                    f"dtype={series.dtype}\t"
                    f"n_unique={unique_count}\t"
                    f"candidate={candidate}"
                )

                if (
                    candidate
                    and unique_count
                    <= 100
                ):

                    print(
                        "  values: "
                        + compact_counts(
                            series
                        )
                    )

            print()

            print(
                "OBSM"
            )

            print(
                "-" * 132
            )

            for key in data.obsm.keys():

                value = data.obsm[
                    key
                ]

                print(
                    f"{key}: shape={value.shape}"
                )

            print()

            print(
                "VAR SUMMARY"
            )

            print(
                "-" * 132
            )

            print(
                f"first_20_genes="
                f"{data.var_names[:20].astype(str).tolist()}"
            )

            print()

        finally:

            if getattr(
                data,
                "file",
                None,
            ) is not None:

                data.file.close()

    table = pd.DataFrame(
        rows
    )

    table.to_csv(
        OUTPUT,
        sep="\t",
        index=False,
    )

    candidate_table = table.loc[
        table[
            "biological_candidate"
        ]
    ]

    print(
        "=" * 132
    )

    print(
        "CANDIDATE BIOLOGICAL ANNOTATION SUMMARY"
    )

    print(
        "=" * 132
    )

    if candidate_table.empty:

        print(
            "No candidate biological annotation columns detected."
        )

    else:

        print(
            candidate_table.to_string(
                index=False
            )
        )

    print()

    print(
        f"OUTPUT={OUTPUT}"
    )

    print()

    print(
        "No H5AD file was modified."
    )

    print(
        "No expression matrix was recomputed."
    )

    print(
        "No model or prediction was run."
    )

    print(
        "No backup was created."
    )

    print()

    print(
        "CROSS_DATASET_BIOLOGICAL_ANNOTATION_AUDIT_STATUS=PASS"
    )

    return 0


if __name__ == "__main__":

    raise SystemExit(
        main()
    )
