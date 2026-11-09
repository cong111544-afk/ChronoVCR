#!/usr/bin/env python3

from __future__ import annotations

import re
from pathlib import Path

import anndata as ad
import pandas as pd
from chronovcr.paths import data_root, run_root


ROOT = Path(__file__).resolve().parents[2]

DATA = data_root()

OUTPUT = (
    run_root()
    / "cross_dataset_evidence"
    / "LINEAGE_GENE_AVAILABILITY_AUDIT.tsv"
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


GENE_SETS = {
    "ARTISTA_EGC_stem_glial": (
        "SOX2",
        "GFAP",
        "VIM",
        "FABP7",
        "SLC1A3",
    ),

    "ARTISTA_reactive_EGC_rIPC": (
        "NES",
        "KRT18",
        "S100A10",
        "ANKRD1",
        "STMN4",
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

    "Human_neuronal_lineage": (
        "EBF1",
        "PAX2",
        "ISL1",
        "SLC5A7",
    ),

    "Human_astrocyte_lineage": (
        "MSX1",
        "GFAP",
    ),

    "Human_ependymal_lineage": (
        "FOXJ1",
        "RFX4",
    ),

    "Human_oligodendroglial_lineage": (
        "OLIG1",
        "OLIG2",
        "HES6",
        "MBP",
    ),

    "Human_patterning": (
        "HES1",
        "SHH",
        "GLI1",
        "GLI3",
    ),
}


def aliases(name: str) -> set[str]:

    raw = str(name).upper()

    tokens = re.findall(
        r"[A-Z0-9][A-Z0-9._-]*",
        raw,
    )

    result = {
        raw
    }

    for token in tokens:
        result.add(
            token
        )

    return result


def build_index(
    var_names,
) -> dict[str, list[str]]:

    index: dict[
        str,
        list[str]
    ] = {}

    for original in map(
        str,
        var_names,
    ):

        for token in aliases(
            original
        ):

            index.setdefault(
                token,
                []
            ).append(
                original
            )

    return index


def main() -> int:

    print(
        "=" * 132
    )

    print(
        "ChronoVCR — LINEAGE GENE AVAILABILITY AUDIT"
    )

    print(
        "=" * 132
    )

    rows = []

    for dataset, path in FILES.items():

        print()
        print(
            "=" * 132
        )
        print(
            dataset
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

            index = build_index(
                data.var_names
            )

            print(
                f"n_model_genes={data.n_vars}"
            )

            relevant_prefix = (
                "ARTISTA"
                if dataset.startswith(
                    "ARTISTA"
                )
                else "Human"
            )

            for program, genes in GENE_SETS.items():

                if not program.startswith(
                    relevant_prefix
                ):
                    continue

                print()
                print(
                    program
                )

                present_count = 0

                for gene in genes:

                    matches = index.get(
                        gene.upper(),
                        [],
                    )

                    present = bool(
                        matches
                    )

                    if present:
                        present_count += 1

                    rows.append(
                        {
                            "dataset":
                                dataset,

                            "program":
                                program,

                            "gene":
                                gene,

                            "present_in_model_gene_space":
                                present,

                            "matched_var_names":
                                "; ".join(
                                    matches
                                ),
                        }
                    )

                    print(
                        f"  {gene:<10} "
                        f"present={present} "
                        f"matches={matches}"
                    )

                print(
                    f"  PROGRAM_COVERAGE="
                    f"{present_count}/{len(genes)}"
                )

        finally:

            data.file.close()

    result = pd.DataFrame(
        rows
    )

    result.to_csv(
        OUTPUT,
        sep="\t",
        index=False,
    )

    print()
    print(
        "=" * 132
    )

    print(
        "PROGRAM COVERAGE SUMMARY"
    )

    print(
        "=" * 132
    )

    summary = (
        result
        .groupby(
            [
                "dataset",
                "program",
            ],
            sort=False,
        )
        .agg(
            genes_present=(
                "present_in_model_gene_space",
                "sum",
            ),
            genes_total=(
                "gene",
                "size",
            ),
        )
        .reset_index()
    )

    summary[
        "coverage_fraction"
    ] = (
        summary[
            "genes_present"
        ]
        /
        summary[
            "genes_total"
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
        "-" * 132
    )

    print(
        "Presence means that a marker gene is represented in the "
        "2000-gene formal model space."
    )

    print(
        "Presence alone does not show differential expression, trajectory "
        "recovery, regulation, or causal activity."
    )

    print(
        "Only genes present in the frozen model gene space are eligible "
        "for subsequent gene-program interpretation."
    )

    print()
    print(
        f"OUTPUT={OUTPUT}"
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
        "LINEAGE_GENE_AVAILABILITY_AUDIT_STATUS=PASS"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
