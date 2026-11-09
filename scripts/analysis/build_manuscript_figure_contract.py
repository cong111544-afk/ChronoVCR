#!/usr/bin/env python3
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

EXP = (
    ROOT
    / "experiments"
    / "cross_dataset_evidence"
)

OUTPUT = (
    EXP
    / "MANUSCRIPT_FIGURE_DATA_CONTRACT.tsv"
)


SOURCES = {
    "cross_dataset":
        EXP
        / "CROSS_DATASET_FORMAL_FOLD_EFFECTS.tsv",

    "overview":
        EXP
        / "CROSS_DATASET_FORMAL_METRIC_OVERVIEW.tsv",

    "mechanism":
        EXP
        / "FINAL_BIOLOGICAL_MECHANISM_EVIDENCE.tsv",

    "artista_program":
        EXP
        / "ARTISTA_GENE_PROGRAM_NONLINEARITY.tsv",

    "artista_loo":
        EXP
        / "ARTISTA_GENE_PROGRAM_LOO_SUMMARY.tsv",

    "human_program":
        EXP
        / "HUMAN_GENE_PROGRAM_NONLINEARITY.tsv",

    "human_loo":
        EXP
        / "HUMAN_GENE_PROGRAM_LOO_COMPARISON.tsv",
}


def main() -> int:

    print("=" * 128)
    print("ChronoVCR — MANUSCRIPT FIGURE DATA CONTRACT")
    print("=" * 128)
    print()

    for label, path in SOURCES.items():
        if not path.is_file():
            raise FileNotFoundError(path)

        print(
            f"PASS: {label}: {path}"
        )

    rows = [
        {
            "figure":
                "Figure 1",

            "panel":
                "A-C",

            "purpose":
                "Method overview and TC formulation",

            "source":
                "model equations / frozen method specification",

            "primary_quantity":
                "trajectory-consistency regularization",

            "main_claim":
                (
                    "TC regularizes material acceleration "
                    "along learned trajectories."
                ),

            "claim_level":
                "method",

            "prohibited_claim":
                "Do not describe TC as a physical law.",
        },

        {
            "figure":
                "Figure 2",

            "panel":
                "A-D",

            "purpose":
                "Synthetic mechanism validation",

            "source":
                "frozen synthetic benchmark",

            "primary_quantity":
                (
                    "TC diagnostic / direction change / "
                    "speed change / reconstruction accuracy"
                ),

            "main_claim":
                (
                    "TC acts on the intended trajectory "
                    "smoothness mechanism without universal "
                    "accuracy improvement."
                ),

            "claim_level":
                "mechanism",

            "prohibited_claim":
                "Do not claim universal synthetic superiority.",
        },

        {
            "figure":
                "Figure 3",

            "panel":
                "A-D",

            "purpose":
                "ZESTA primary held-out benchmark",

            "source":
                str(
                    SOURCES[
                        "cross_dataset"
                    ]
                ),

            "primary_quantity":
                (
                    "fold-level TC improvement across "
                    "seven frozen metrics"
                ),

            "main_claim":
                (
                    "TC consistently improves several "
                    "global spatial morphology metrics "
                    "across ZESTA held-out stages."
                ),

            "claim_level":
                "primary benchmark",

            "prohibited_claim":
                (
                    "Do not claim statistical significance "
                    "when BH q >= 0.05."
                ),
        },

        {
            "figure":
                "Figure 4",

            "panel":
                "A-C",

            "purpose":
                "Cross-dataset generalization and failure boundary",

            "source":
                str(
                    SOURCES[
                        "overview"
                    ]
                ),

            "primary_quantity":
                (
                    "ZESTA / Human / ARTISTA "
                    "dataset-level formal effects"
                ),

            "main_claim":
                (
                    "TC effects are modality- and "
                    "stage-dependent rather than universally positive."
                ),

            "claim_level":
                "cross-dataset",

            "prohibited_claim":
                (
                    "Do not pool heterogeneous folds "
                    "as independent biological replicates."
                ),
        },

        {
            "figure":
                "Figure 5",

            "panel":
                "A",

            "purpose":
                "ARTISTA cell-state nonlinearity",

            "source":
                str(
                    SOURCES[
                        "mechanism"
                    ]
                ),

            "primary_quantity":
                (
                    "section-balanced annotation total variation "
                    "at 5/10/15 DPI"
                ),

            "main_claim":
                (
                    "Late regeneration shows stronger departure "
                    "from simple temporal interpolation."
                ),

            "claim_level":
                "biological mechanism supporting",

            "prohibited_claim":
                "No causal interpretation.",
        },

        {
            "figure":
                "Figure 5",

            "panel":
                "B",

            "purpose":
                "ARTISTA reactive EGC/rIPC program",

            "source":
                str(
                    SOURCES[
                        "artista_program"
                    ]
                ),

            "primary_quantity":
                (
                    "reactive EGC/rIPC program RMS z-deviation "
                    "at 5/10/15 DPI"
                ),

            "main_claim":
                (
                    "15DPI shows a marked transient "
                    "regenerative gene-program excursion."
                ),

            "claim_level":
                "biological mechanism strong",

            "prohibited_claim":
                "Do not infer TF-target regulation.",
        },

        {
            "figure":
                "Figure 5",

            "panel":
                "C",

            "purpose":
                "ARTISTA section robustness",

            "source":
                str(
                    SOURCES[
                        "artista_loo"
                    ]
                ),

            "primary_quantity":
                "leave-one-section-out RMS range",

            "main_claim":
                (
                    "The 15DPI reactive-program excursion "
                    "is not driven by a single section."
                ),

            "claim_level":
                "robustness",

            "prohibited_claim":
                "Do not call LOO runs independent replicates.",
        },

        {
            "figure":
                "Figure 5",

            "panel":
                "D",

            "purpose":
                "Human transcriptional-state nonlinearity",

            "source":
                str(
                    SOURCES[
                        "mechanism"
                    ]
                ),

            "primary_quantity":
                (
                    "section-balanced normalized 40D "
                    "transcriptional nonlinearity"
                ),

            "main_claim":
                (
                    "W09 is less compatible with simple "
                    "temporal interpolation than W08."
                ),

            "claim_level":
                "biological mechanism supporting",

            "prohibited_claim":
                "No inferential correlation.",
        },

        {
            "figure":
                "Figure 5",

            "panel":
                "E",

            "purpose":
                "Human astrocyte-associated program",

            "source":
                str(
                    SOURCES[
                        "human_program"
                    ]
                ),

            "primary_quantity":
                "astrocyte program RMS z-deviation",

            "main_claim":
                (
                    "W09 shows a strong astrocyte-associated "
                    "transcriptional deviation."
                ),

            "claim_level":
                "biological mechanism strong",

            "prohibited_claim":
                (
                    "Do not infer astrocyte abundance "
                    "or causal astrogenesis delay."
                ),
        },

        {
            "figure":
                "Figure 5",

            "panel":
                "F",

            "purpose":
                "Human astrocyte LOO robustness",

            "source":
                str(
                    SOURCES[
                        "human_loo"
                    ]
                ),

            "primary_quantity":
                "W09 LOO min versus W08 LOO max",

            "main_claim":
                (
                    "The W09 astrocyte-associated deviation "
                    "is robust to removal of any single section."
                ),

            "claim_level":
                "biological mechanism strong",

            "prohibited_claim":
                "No causal or cell-count interpretation.",
        },
    ]

    table = pd.DataFrame(rows)

    table.to_csv(
        OUTPUT,
        sep="\t",
        index=False,
    )

    print()
    print(
        table.to_string(
            index=False
        )
    )

    print()
    print(
        f"FIGURE_CONTRACT_ROWS={len(table)}"
    )

    print(
        f"OUTPUT={OUTPUT}"
    )

    print()
    print(
        "No scientific metric was recomputed."
    )
    print(
        "No model was trained."
    )
    print(
        "No source result was modified."
    )
    print(
        "No backup was created."
    )

    print()
    print(
        "MANUSCRIPT_FIGURE_DATA_CONTRACT_STATUS=PASS"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
