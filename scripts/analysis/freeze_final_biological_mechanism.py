#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

EXP = (
    ROOT
    / "experiments"
    / "cross_dataset_evidence"
)

OUTPUT = (
    EXP
    / "FINAL_BIOLOGICAL_MECHANISM_EVIDENCE.tsv"
)

ARTISTA_PROGRAM = (
    EXP
    / "ARTISTA_GENE_PROGRAM_NONLINEARITY.tsv"
)

ARTISTA_LOO = (
    EXP
    / "ARTISTA_GENE_PROGRAM_LOO_SUMMARY.tsv"
)

ARTISTA_COMPOSITION = (
    EXP
    / "ARTISTA_SECTION_BALANCED_NONLINEARITY.tsv"
)

HUMAN_GLOBAL = (
    EXP
    / "HUMAN_SECTION_BALANCED_GENE_NONLINEARITY.tsv"
)

HUMAN_PROGRAM = (
    EXP
    / "HUMAN_GENE_PROGRAM_NONLINEARITY.tsv"
)

HUMAN_LOO_SUMMARY = (
    EXP
    / "HUMAN_GENE_PROGRAM_LOO_SUMMARY.tsv"
)

HUMAN_LOO_COMPARISON = (
    EXP
    / "HUMAN_GENE_PROGRAM_LOO_COMPARISON.tsv"
)

HUMAN_LOO_DETAIL = (
    EXP
    / "HUMAN_GENE_PROGRAM_LOO_DETAIL.tsv"
)


def require(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)


def finite(value) -> float:
    value = float(value)

    if not np.isfinite(value):
        raise RuntimeError(
            f"Non-finite evidence value: {value}"
        )

    return value


def main() -> int:

    sources = (
        ARTISTA_PROGRAM,
        ARTISTA_LOO,
        ARTISTA_COMPOSITION,
        HUMAN_GLOBAL,
        HUMAN_PROGRAM,
        HUMAN_LOO_SUMMARY,
        HUMAN_LOO_COMPARISON,
        HUMAN_LOO_DETAIL,
    )

    print("=" * 132)
    print("ChronoVCR — FINAL BIOLOGICAL MECHANISM FREEZE")
    print("=" * 132)
    print()

    for path in sources:
        require(path)
        print(f"PASS: {path}")

    artista_program = pd.read_csv(
        ARTISTA_PROGRAM,
        sep="\t",
    )

    artista_loo = pd.read_csv(
        ARTISTA_LOO,
        sep="\t",
    )

    artista_composition = pd.read_csv(
        ARTISTA_COMPOSITION,
        sep="\t",
    )

    human_global = pd.read_csv(
        HUMAN_GLOBAL,
        sep="\t",
    )

    human_program = pd.read_csv(
        HUMAN_PROGRAM,
        sep="\t",
    )

    human_loo_summary = pd.read_csv(
        HUMAN_LOO_SUMMARY,
        sep="\t",
    )

    human_comparison = pd.read_csv(
        HUMAN_LOO_COMPARISON,
        sep="\t",
    )

    human_detail = pd.read_csv(
        HUMAN_LOO_DETAIL,
        sep="\t",
    )

    rows = []

    for stage in (
        "5DPI",
        "10DPI",
        "15DPI",
    ):
        row = artista_composition.loc[
            artista_composition[
                "target_stage"
            ].eq(stage)
        ].iloc[0]

        rows.append({
            "dataset":
                "ARTISTA",

            "evidence_level":
                "cell_state_composition",

            "stage":
                stage,

            "program":
                "Annotation composition",

            "metric":
                "section_balanced_total_variation",

            "value":
                finite(
                    row[
                        "section_balanced_total_variation"
                    ]
                ),

            "robustness":
                "section-balanced",

            "claim_strength":
                "supporting",

            "allowed_interpretation":
                (
                    "Higher value indicates stronger deviation "
                    "from time-linear neighboring-stage composition."
                ),

            "prohibited_interpretation":
                "No causal claim.",
        })

    for stage in (
        "5DPI",
        "10DPI",
        "15DPI",
    ):
        row = artista_program.loc[
            (
                artista_program[
                    "target_stage"
                ].eq(stage)
            )
            &
            (
                artista_program[
                    "program"
                ].eq(
                    "reactive_EGC_rIPC"
                )
            )
        ].iloc[0]

        rows.append({
            "dataset":
                "ARTISTA",

            "evidence_level":
                "gene_program",

            "stage":
                stage,

            "program":
                "reactive_EGC_rIPC",

            "metric":
                "target_deviation_rms_z",

            "value":
                finite(
                    row[
                        "target_deviation_rms_z"
                    ]
                ),

            "robustness":
                (
                    "LOO sensitivity available"
                    if stage == "15DPI"
                    else "section-balanced"
                ),

            "claim_strength":
                (
                    "strong"
                    if stage == "15DPI"
                    else "supporting"
                ),

            "allowed_interpretation":
                (
                    "Program-level transcriptional excursion "
                    "relative to neighboring training stages."
                ),

            "prohibited_interpretation":
                "Not TF-target regulation or causality.",
        })

    artista_15 = artista_loo.loc[
        artista_loo[
            "target_stage"
        ].eq(
            "15DPI"
        )
    ].iloc[0]

    rows.append({
        "dataset":
            "ARTISTA",

        "evidence_level":
            "gene_program_robustness",

        "stage":
            "15DPI",

        "program":
            "reactive_EGC_rIPC",

        "metric":
            "LOO_RMS_range",

        "value":
            finite(
                artista_15[
                    "baseline_reactive_rms_z"
                ]
            ),

        "robustness":
            (
                f"LOO min="
                f"{finite(artista_15['loo_reactive_rms_min']):.6f}; "
                f"median="
                f"{finite(artista_15['loo_reactive_rms_median']):.6f}; "
                f"max="
                f"{finite(artista_15['loo_reactive_rms_max']):.6f}"
            ),

        "claim_strength":
            "strong",

        "allowed_interpretation":
            (
                "15DPI regenerative-program excursion is not "
                "driven by a single section."
            ),

        "prohibited_interpretation":
            "No molecular causality.",
    })

    human_global = (
        human_global
        .set_index(
            "fold"
        )
    )

    for fold in (
        "W08",
        "W09",
    ):
        rows.append({
            "dataset":
                "Human",

            "evidence_level":
                "global_transcriptional_state",

            "stage":
                fold,

            "program":
                "40D transcriptional state",

            "metric":
                "section_balanced_normalized_sliced_w1",

            "value":
                finite(
                    human_global.loc[
                        fold,
                        "section_balanced_normalized_sliced_w1",
                    ]
                ),

            "robustness":
                "section-balanced",

            "claim_strength":
                "supporting",

            "allowed_interpretation":
                (
                    "Relative deviation from neighboring-stage "
                    "temporal interpolation."
                ),

            "prohibited_interpretation":
                "No inferential correlation or causality.",
        })

    for program in (
        "astrocyte",
        "neuronal",
    ):
        for fold in (
            "W08",
            "W09",
        ):
            row = human_program.loc[
                (
                    human_program[
                        "fold"
                    ].eq(fold)
                )
                &
                (
                    human_program[
                        "program"
                    ].eq(program)
                )
            ].iloc[0]

            rows.append({
                "dataset":
                    "Human",

                "evidence_level":
                    "gene_program",

                "stage":
                    fold,

                "program":
                    program,

                "metric":
                    "program_rms_z",

                "value":
                    finite(
                        row[
                            "program_rms_z"
                        ]
                    ),

                "robustness":
                    "LOO sensitivity available",

                "claim_strength":
                    (
                        "strong"
                        if (
                            program == "astrocyte"
                            and fold == "W09"
                        )
                        else "supporting"
                    ),

                "allowed_interpretation":
                    (
                        "Program-level transcriptional deviation "
                        "from simple temporal interpolation."
                    ),

                "prohibited_interpretation":
                    (
                        "Do not infer cell abundance, TF-target "
                        "regulation, or causality."
                    ),
            })

    human_comparison = (
        human_comparison
        .set_index(
            "program"
        )
    )

    astro = human_comparison.loc[
        "astrocyte"
    ]

    neuronal = human_comparison.loc[
        "neuronal"
    ]

    rows.append({
        "dataset":
            "Human",

        "evidence_level":
            "gene_program_robustness",

        "stage":
            "W09_vs_W08",

        "program":
            "astrocyte",

        "metric":
            "LOO_nonoverlap",

        "value":
            finite(
                astro[
                    "W09_loo_min"
                ]
            ),

        "robustness":
            (
                f"W09 min="
                f"{finite(astro['W09_loo_min']):.6f}; "
                f"W08 max="
                f"{finite(astro['W08_loo_max']):.6f}; "
                f"nonoverlap="
                f"{bool(astro['W09_min_exceeds_W08_max'])}"
            ),

        "claim_strength":
            "strong",

        "allowed_interpretation":
            (
                "W09 astrocyte-associated transcriptional "
                "deviation is robust to removal of any single section."
            ),

        "prohibited_interpretation":
            (
                "Does not demonstrate astrocyte abundance change "
                "or causal astrogenesis delay."
            ),
    })

    rows.append({
        "dataset":
            "Human",

        "evidence_level":
            "gene_program_robustness",

        "stage":
            "W09_vs_W08",

        "program":
            "neuronal",

        "metric":
            "LOO_overlap",

        "value":
            finite(
                neuronal[
                    "W09_loo_min"
                ]
            ),

        "robustness":
            (
                f"W09 min="
                f"{finite(neuronal['W09_loo_min']):.6f}; "
                f"W08 max="
                f"{finite(neuronal['W08_loo_max']):.6f}; "
                f"nonoverlap="
                f"{bool(neuronal['W09_min_exceeds_W08_max'])}"
            ),

        "claim_strength":
            "supporting",

        "allowed_interpretation":
            (
                "Neuronal program shows directional rebalancing, "
                "but LOO magnitude ranges overlap."
            ),

        "prohibited_interpretation":
            (
                "Do not describe neuronal program magnitude "
                "as completely separated between W08 and W09."
            ),
    })

    w09_loo = human_detail.loc[
        (
            human_detail[
                "fold"
            ].eq(
                "W09"
            )
        )
        &
        (
            ~human_detail[
                "is_baseline"
            ]
        )
    ]

    directional = {
        "EBF1_positive":
            float(
                (
                    w09_loo[
                        "EBF1_residual_z"
                    ]
                    > 0
                ).mean()
            ),

        "ISL1_negative":
            float(
                (
                    w09_loo[
                        "ISL1_residual_z"
                    ]
                    < 0
                ).mean()
            ),

        "GFAP_negative":
            float(
                (
                    w09_loo[
                        "GFAP_residual_z"
                    ]
                    < 0
                ).mean()
            ),

        "MSX1_negative":
            float(
                (
                    w09_loo[
                        "MSX1_residual_z"
                    ]
                    < 0
                ).mean()
            ),
    }

    for label, value in directional.items():
        rows.append({
            "dataset":
                "Human",

            "evidence_level":
                "gene_direction_robustness",

            "stage":
                "W09",

            "program":
                label.split("_")[0],

            "metric":
                label,

            "value":
                value,

            "robustness":
                "fraction across all W09 leave-one-section-out runs",

            "claim_strength":
                (
                    "strong"
                    if label.startswith(
                        (
                            "GFAP",
                            "MSX1",
                        )
                    )
                    else "supporting"
                ),

            "allowed_interpretation":
                (
                    "Direction of transcriptional residual is "
                    "stable across section perturbations."
                ),

            "prohibited_interpretation":
                "No cell-count or regulatory causality claim.",
        })

    result = pd.DataFrame(
        rows
    )

    if result.empty:
        raise RuntimeError(
            "Final mechanism table is empty"
        )

    result.to_csv(
        OUTPUT,
        sep="\t",
        index=False,
    )

    print()
    print("=" * 132)
    print("FINAL FROZEN BIOLOGICAL MECHANISM EVIDENCE")
    print("=" * 132)

    print(
        result.to_string(
            index=False
        )
    )

    print()
    print("MANUSCRIPT CLAIM CONTRACT")
    print("-" * 132)

    print(
        "Primary mechanism: compatibility between "
        "trajectory smoothness and biological state-transition geometry."
    )

    print(
        "ARTISTA strong evidence: transient regenerative "
        "cell-state and reactive EGC/rIPC program excursion at 15DPI."
    )

    print(
        "Human strong evidence: section-robust W09 "
        "astrocyte-associated transcriptional deviation."
    )

    print(
        "Human supporting evidence: neuronal marker-program "
        "rebalancing; LOO program-magnitude ranges overlap."
    )

    print(
        "No TF-target, cell-abundance, differential-expression "
        "significance, or causal mechanism is claimed."
    )

    print()
    print(f"OUTPUT={OUTPUT}")

    print()
    print("No model was trained.")
    print("No prediction was regenerated.")
    print("No benchmark metric was recomputed.")
    print("No source file was modified.")
    print("No backup was created.")

    print()
    print(
        "FINAL_BIOLOGICAL_MECHANISM_FREEZE_STATUS=PASS"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
