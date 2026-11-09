#!/usr/bin/env python3

from __future__ import annotations

import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from chronovcr.paths import data_root, run_root


ROOT = Path(__file__).resolve().parents[2]

DATA = data_root()

OUTDIR = (
    run_root()
    / "cross_dataset_evidence"
)

GENE_TABLE = (
    OUTDIR
    / "LINEAGE_GENE_SIGNAL_REPRESENTATION_AUDIT.tsv"
)

FILE_TABLE = (
    OUTDIR
    / "LINEAGE_EXPRESSION_MATRIX_AUDIT.tsv"
)


FILES = {
    "ARTISTA_5DPI":
        ROOT
        / "data"
        / "ARTISTA_external_validation"
        / "loto"
        / "holdout_5DPI"
        / "artista_loto_test.h5ad",

    "ARTISTA_10DPI":
        ROOT
        / "data"
        / "ARTISTA_external_validation"
        / "loto"
        / "holdout_10DPI"
        / "artista_loto_test.h5ad",

    "ARTISTA_15DPI":
        ROOT
        / "data"
        / "ARTISTA_external_validation"
        / "loto"
        / "holdout_15DPI"
        / "artista_loto_test.h5ad",

    "Human_W08":
        DATA
        / "GSE219122"
        / "loto"
        / "holdout_W08"
        / "spinal_loto_test.h5ad",

    "Human_W09":
        DATA
        / "GSE219122"
        / "loto"
        / "holdout_W09"
        / "spinal_loto_test.h5ad",
}


PROGRAMS = {
    "ARTISTA_reactive_EGC_rIPC": (
        "NES",
        "KRT18",
        "S100A10",
        "NPTX1",
    ),

    "ARTISTA_proliferation": (
        "CCND1",
    ),

    "Human_NPC_proliferation": (
        "ASCL1",
        "SOX2",
        "MKI67",
        "TOP2A",
    ),

    "Human_neuronal_shared": (
        "EBF1",
        "ISL1",
    ),

    "Human_astrocyte": (
        "MSX1",
        "GFAP",
    ),

    "Human_ependymal": (
        "FOXJ1",
        "RFX4",
    ),

    "Human_oligodendroglial": (
        "OLIG1",
        "OLIG2",
        "HES6",
        "MBP",
    ),

    "Human_patterning": (
        "HES1",
        "SHH",
        "GLI3",
    ),
}


def gene_tokens(name: str) -> set[str]:

    text = str(name).upper()

    tokens = set(
        re.findall(
            r"[A-Z0-9][A-Z0-9._-]*",
            text,
        )
    )

    tokens.add(
        text
    )

    return tokens


def gene_index(var_names) -> dict[str, list[int]]:

    result: dict[
        str,
        list[int]
    ] = {}

    for index, name in enumerate(
        map(
            str,
            var_names,
        )
    ):

        for token in gene_tokens(
            name
        ):

            result.setdefault(
                token,
                []
            ).append(
                index
            )

    return result


def matrix_to_dense(matrix) -> np.ndarray:

    if sparse.issparse(
        matrix
    ):
        matrix = matrix.toarray()

    array = np.asarray(
        matrix,
        dtype=np.float64,
    )

    if array.ndim == 1:
        array = array[
            :,
            None
        ]

    return array


def selected_gene_values(
    data: ad.AnnData,
    indices: list[int],
) -> np.ndarray:

    values = data[
        :,
        indices,
    ].X

    return matrix_to_dense(
        values
    )


def relevant_programs(
    dataset: str,
):

    prefix = (
        "ARTISTA"
        if dataset.startswith(
            "ARTISTA"
        )
        else "Human"
    )

    return {
        program:
            genes
        for program, genes in PROGRAMS.items()
        if program.startswith(
            prefix
        )
    }


def main() -> int:

    print(
        "=" * 136
    )
    print(
        "ChronoVCR — LINEAGE GENE SIGNAL REPRESENTATION AUDIT"
    )
    print(
        "=" * 136
    )

    gene_rows = []
    file_rows = []

    for dataset, path in FILES.items():

        print()
        print(
            "=" * 136
        )
        print(
            dataset
        )
        print(
            "=" * 136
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

            index = gene_index(
                data.var_names
            )

            layer_names = sorted(
                map(
                    str,
                    data.layers.keys(),
                )
            )

            raw_present = (
                data.raw is not None
            )

            x_type = type(
                data.X
            ).__name__

            x_dtype = str(
                getattr(
                    data.X,
                    "dtype",
                    "unknown",
                )
            )

            file_rows.append(
                {
                    "dataset":
                        dataset,

                    "n_obs":
                        int(
                            data.n_obs
                        ),

                    "n_vars":
                        int(
                            data.n_vars
                        ),

                    "x_type":
                        x_type,

                    "x_dtype":
                        x_dtype,

                    "raw_present":
                        bool(
                            raw_present
                        ),

                    "layers":
                        "; ".join(
                            layer_names
                        ),

                    "var_columns":
                        "; ".join(
                            map(
                                str,
                                data.var.columns
                            )
                        ),
                }
            )

            print(
                f"n_obs={data.n_obs}"
            )
            print(
                f"n_vars={data.n_vars}"
            )
            print(
                f"X_type={x_type}"
            )
            print(
                f"X_dtype={x_dtype}"
            )
            print(
                f"raw_present={raw_present}"
            )
            print(
                f"layers={layer_names}"
            )
            print(
                f"var_columns={list(data.var.columns)}"
            )

            for program, genes in relevant_programs(
                dataset
            ).items():

                print()
                print(
                    program
                )

                usable = 0

                for gene in genes:

                    matches = index.get(
                        gene.upper(),
                        [],
                    )

                    if len(
                        matches
                    ) != 1:
                        gene_rows.append(
                            {
                                "dataset":
                                    dataset,

                                "program":
                                    program,

                                "gene":
                                    gene,

                                "status":
                                    (
                                        "missing"
                                        if len(
                                            matches
                                        ) == 0
                                        else "ambiguous"
                                    ),

                                "matched_var_name":
                                    "",

                                "mean":
                                    np.nan,

                                "sd":
                                    np.nan,

                                "min":
                                    np.nan,

                                "max":
                                    np.nan,

                                "nonzero_fraction":
                                    np.nan,

                                "finite":
                                    False,

                                "nonconstant":
                                    False,
                            }
                        )

                        print(
                            f"  {gene:<10} "
                            f"status="
                            f"{'missing' if not matches else 'ambiguous'} "
                            f"matches={matches}"
                        )

                        continue

                    column = int(
                        matches[0]
                    )

                    values = selected_gene_values(
                        data,
                        [
                            column
                        ],
                    )[
                        :,
                        0
                    ]

                    finite_mask = np.isfinite(
                        values
                    )

                    finite_ok = bool(
                        finite_mask.all()
                    )

                    if not finite_ok:
                        raise RuntimeError(
                            f"{dataset}/{gene}: non-finite expression values."
                        )

                    mean = float(
                        values.mean()
                    )

                    sd = float(
                        values.std(
                            ddof=0
                        )
                    )

                    minimum = float(
                        values.min()
                    )

                    maximum = float(
                        values.max()
                    )

                    nonzero_fraction = float(
                        np.mean(
                            values != 0.0
                        )
                    )

                    nonconstant = bool(
                        sd > 0.0
                    )

                    if nonconstant:
                        usable += 1

                    matched_name = str(
                        data.var_names[
                            column
                        ]
                    )

                    gene_rows.append(
                        {
                            "dataset":
                                dataset,

                            "program":
                                program,

                            "gene":
                                gene,

                            "status":
                                "present",

                            "matched_var_name":
                                matched_name,

                            "mean":
                                mean,

                            "sd":
                                sd,

                            "min":
                                minimum,

                            "max":
                                maximum,

                            "nonzero_fraction":
                                nonzero_fraction,

                            "finite":
                                finite_ok,

                            "nonconstant":
                                nonconstant,
                        }
                    )

                    print(
                        f"  {gene:<10} "
                        f"mean={mean:.6g} "
                        f"sd={sd:.6g} "
                        f"min={minimum:.6g} "
                        f"max={maximum:.6g} "
                        f"nonzero={nonzero_fraction:.4f} "
                        f"nonconstant={nonconstant}"
                    )

                print(
                    f"  USABLE_MARKERS="
                    f"{usable}/{len(genes)}"
                )

        finally:

            data.file.close()

    gene_table = pd.DataFrame(
        gene_rows
    )

    file_table = pd.DataFrame(
        file_rows
    )

    gene_table.to_csv(
        GENE_TABLE,
        sep="\t",
        index=False,
    )

    file_table.to_csv(
        FILE_TABLE,
        sep="\t",
        index=False,
    )

    print()
    print(
        "=" * 136
    )
    print(
        "PROGRAM SIGNAL SUMMARY"
    )
    print(
        "=" * 136
    )

    summary = (
        gene_table
        .groupby(
            [
                "dataset",
                "program",
            ],
            sort=False,
        )
        .agg(
            markers_total=(
                "gene",
                "size",
            ),
            markers_present=(
                "status",
                lambda values:
                    int(
                        (
                            values
                            == "present"
                        ).sum()
                    ),
            ),
            markers_nonconstant=(
                "nonconstant",
                "sum",
            ),
        )
        .reset_index()
    )

    summary[
        "signal_coverage_fraction"
    ] = (
        summary[
            "markers_nonconstant"
        ]
        /
        summary[
            "markers_total"
        ]
    )

    print(
        summary.to_string(
            index=False
        )
    )

    print()
    print(
        "INTERPRETATION CONTRACT"
    )
    print(
        "-" * 136
    )

    print(
        "This audit establishes whether selected lineage markers carry "
        "finite, non-constant signal in the frozen formal expression matrix."
    )

    print(
        "It does not test differential expression, temporal trajectory "
        "recovery, gene regulation, or causal activity."
    )

    print(
        "Fold-specific absence from the 2000-gene space must not be "
        "interpreted as biological absence."
    )

    print(
        "Only stable shared markers with usable signal should enter "
        "subsequent cross-stage program analysis."
    )

    print()
    print(
        f"GENE_TABLE={GENE_TABLE}"
    )
    print(
        f"FILE_TABLE={FILE_TABLE}"
    )

    print()
    print(
        "No model was trained."
    )
    print(
        "No prediction was regenerated."
    )
    print(
        "No expression value was changed."
    )
    print(
        "No H5AD file was modified."
    )
    print(
        "No backup was created."
    )

    print()
    print(
        "LINEAGE_GENE_SIGNAL_REPRESENTATION_AUDIT_STATUS=PASS"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
