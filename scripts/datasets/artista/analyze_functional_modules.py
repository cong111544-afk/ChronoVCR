#!/usr/bin/env python3
"""Section-level ARTISTA module analysis for the reaEGC transition.

The analysis is descriptive by design. It treats Stereo-seq sections as the
sampling units, reports no inferential p-values, and does not assume that
sections are independent biological replicates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SECTION_PATTERN = re.compile(r"^(2|5|10|15|20)DPI_\d+$")

MODULE_FAMILIES = {
    "GERMLINE_MEIOSIS_PIRNA": {
        "MEIOSIS_REPRODUCTION",
        "PIRNA_TRANSPOSON_CHROMATIN",
        "OTHER",
    },
    "IMMUNE_MICROBIAL_RESPONSE": {
        "IMMUNE_MICROBIAL_RESPONSE",
    },
}

MODULE_LABELS = {
    "GERMLINE_MEIOSIS_PIRNA": "Germline/meiosis-like\n+ piRNA-associated",
    "IMMUNE_MICROBIAL_RESPONSE": "Immune/microbial-response\nassociated",
}

ANALYSIS_SETS = ("ALL_MAPPED_SYMBOLS", "SINGLE_AMEX_ONLY")

EXPECTED_SYMBOLS = {
    ("GERMLINE_MEIOSIS_PIRNA", "ALL_MAPPED_SYMBOLS"): 65,
    ("GERMLINE_MEIOSIS_PIRNA", "SINGLE_AMEX_ONLY"): 55,
    ("IMMUNE_MICROBIAL_RESPONSE", "ALL_MAPPED_SYMBOLS"): 41,
    ("IMMUNE_MICROBIAL_RESPONSE", "SINGLE_AMEX_ONLY"): 32,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recompute section-level ARTISTA functional-module activity "
            "from pseudobulk counts and a frozen gene-provenance table."
        )
    )
    parser.add_argument("--counts", type=Path, required=True)
    parser.add_argument("--gene-provenance", type=Path, required=True)
    parser.add_argument("--symbol-summary", type=Path, required=True)
    parser.add_argument("--term-membership", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_columns(
    table: pd.DataFrame,
    columns: set[str],
    table_name: str,
) -> None:
    missing = columns.difference(table.columns)
    if missing:
        raise ValueError(
            f"{table_name} is missing required columns: "
            + ", ".join(sorted(missing))
        )


def section_sort_key(section: str) -> tuple[int, int]:
    stage, replicate = section.replace("DPI_", " ").split()
    return int(stage), int(replicate)


def load_inputs(args: argparse.Namespace) -> tuple[pd.DataFrame, ...]:
    paths = (
        args.counts,
        args.gene_provenance,
        args.symbol_summary,
        args.term_membership,
    )
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing input files: " + ", ".join(missing))

    counts = pd.read_csv(args.counts, sep="\t", compression="infer")
    provenance = pd.read_csv(
        args.gene_provenance,
        sep="\t",
        compression="infer",
        dtype=str,
    )
    symbols = pd.read_csv(args.symbol_summary, sep="\t", dtype=str)
    membership = pd.read_csv(args.term_membership, sep="\t", dtype=str)

    require_columns(counts, {"gene_id"}, "count matrix")
    require_columns(
        provenance,
        {"gene_id", "preferred_hgnc_candidate_symbol"},
        "gene-provenance table",
    )
    require_columns(
        symbols,
        {"hgnc_symbol", "mapping_policy"},
        "symbol summary",
    )
    require_columns(
        membership,
        {"hgnc_symbol", "term_family"},
        "term-membership table",
    )

    counts["gene_id"] = counts["gene_id"].astype(str)
    if counts["gene_id"].duplicated().any():
        raise ValueError("Count matrix contains duplicate gene identifiers")

    return counts, provenance, symbols, membership


def select_sections(counts: pd.DataFrame) -> tuple[list[str], list[str]]:
    sections = sorted(
        [str(column) for column in counts if SECTION_PATTERN.fullmatch(str(column))],
        key=section_sort_key,
    )
    early = [section for section in sections if section.startswith("10DPI_")]
    late = [section for section in sections if section.startswith("15DPI_")]
    if len(sections) != 16 or len(early) != 3 or len(late) != 4:
        raise ValueError(
            "Expected 16 sections in total, including three 10DPI and four "
            f"15DPI sections; found {len(sections)}, {len(early)}, and {len(late)}"
        )
    return early, late


def define_modules(
    symbols: pd.DataFrame,
    membership: pd.DataFrame,
) -> dict[tuple[str, str], set[str]]:
    driver_symbols = set(symbols["hgnc_symbol"].astype(str))
    if len(driver_symbols) != 106:
        raise ValueError(f"Expected 106 driver symbols; found {len(driver_symbols)}")

    single_amex = set(
        symbols.loc[
            symbols["mapping_policy"].eq("SINGLE_AMEX_SINGLE_HGNC"),
            "hgnc_symbol",
        ].astype(str)
    )

    definitions: dict[tuple[str, str], set[str]] = {}
    for module, families in MODULE_FAMILIES.items():
        selected = set(
            membership.loc[
                membership["term_family"].isin(families),
                "hgnc_symbol",
            ].astype(str)
        ).intersection(driver_symbols)
        definitions[(module, "ALL_MAPPED_SYMBOLS")] = selected
        definitions[(module, "SINGLE_AMEX_ONLY")] = selected.intersection(single_amex)

    for key, expected in EXPECTED_SYMBOLS.items():
        observed = len(definitions[key])
        if observed != expected:
            raise ValueError(f"{key}: expected {expected} symbols; found {observed}")

    overlap = definitions[("GERMLINE_MEIOSIS_PIRNA", "ALL_MAPPED_SYMBOLS")].intersection(
        definitions[("IMMUNE_MICROBIAL_RESPONSE", "ALL_MAPPED_SYMBOLS")]
    )
    if overlap:
        raise ValueError("Functional modules overlap: " + ", ".join(sorted(overlap)))

    return definitions


def build_symbol_matrix(
    logcpm: pd.DataFrame,
    provenance: pd.DataFrame,
    selected_symbols: set[str],
) -> pd.DataFrame:
    mapping = (
        provenance.loc[
            provenance["preferred_hgnc_candidate_symbol"].isin(selected_symbols),
            ["gene_id", "preferred_hgnc_candidate_symbol"],
        ]
        .drop_duplicates()
        .copy()
    )
    recovered = set(mapping["preferred_hgnc_candidate_symbol"].astype(str))
    missing_symbols = selected_symbols.difference(recovered)
    if missing_symbols:
        raise ValueError(
            "Module symbols missing from gene-provenance table: "
            + ", ".join(sorted(missing_symbols))
        )

    missing_genes = set(mapping["gene_id"].astype(str)).difference(logcpm.index)
    if missing_genes:
        raise ValueError(
            f"{len(missing_genes)} mapped genes are absent from the count matrix"
        )

    rows: list[dict[str, object]] = []
    for symbol, group in mapping.groupby(
        "preferred_hgnc_candidate_symbol",
        sort=True,
    ):
        gene_ids = group["gene_id"].astype(str).tolist()
        expression = logcpm.loc[gene_ids].median(axis=0)
        row: dict[str, object] = {
            "hgnc_symbol": symbol,
            "amex_gene_rows": len(gene_ids),
        }
        row.update(expression.to_dict())
        rows.append(row)

    result = pd.DataFrame(rows).set_index("hgnc_symbol")
    if result.index.duplicated().any():
        raise ValueError("Duplicate symbols remain after AMEX paralog collapse")
    return result


def score_module(
    expression: pd.DataFrame,
    sections: list[str],
) -> tuple[pd.Series, int, int]:
    values = expression.loc[:, sections].astype(float)
    means = values.mean(axis=1)
    standard_deviations = values.std(axis=1, ddof=0)
    variable = standard_deviations.gt(0)
    if not variable.any():
        raise ValueError("All module genes are constant across target sections")
    z_scores = values.loc[variable].sub(means.loc[variable], axis=0)
    z_scores = z_scores.div(standard_deviations.loc[variable], axis=0)
    return z_scores.mean(axis=0), int(variable.sum()), int((~variable).sum())


def summarize_symbols(
    module: str,
    analysis_set: str,
    expression: pd.DataFrame,
    early: list[str],
    late: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for symbol, values in expression.iterrows():
        early_values = values.loc[early].to_numpy(dtype=float)
        late_values = values.loc[late].to_numpy(dtype=float)
        differences = np.asarray(
            [late_value - early_value for early_value in early_values for late_value in late_values]
        )
        rows.append(
            {
                "module": module,
                "analysis_set": analysis_set,
                "hgnc_symbol": symbol,
                "amex_gene_rows": int(values["amex_gene_rows"]),
                "median_log2CPM_10DPI": float(np.median(early_values)),
                "median_log2CPM_15DPI": float(np.median(late_values)),
                "delta_median_log2CPM_15_minus_10": float(
                    np.median(late_values) - np.median(early_values)
                ),
                "pairwise_15_lower_count": int(np.sum(differences < 0)),
                "pairwise_comparisons": int(len(differences)),
                "pairwise_15_lower_fraction": float(np.mean(differences < 0)),
            }
        )
    return pd.DataFrame(rows)


def compute_activity(
    counts: pd.DataFrame,
    provenance: pd.DataFrame,
    definitions: dict[tuple[str, str], set[str]],
    early: list[str],
    late: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    target_sections = early + late
    numeric = counts.set_index("gene_id").loc[:, target_sections].apply(
        pd.to_numeric,
        errors="raise",
    )
    library_sizes = numeric.sum(axis=0)
    if library_sizes.le(0).any():
        failed = library_sizes.index[library_sizes.le(0)].tolist()
        raise ValueError("Target sections with zero library size: " + ", ".join(failed))

    logcpm = np.log2(numeric.div(library_sizes, axis=1) * 1_000_000.0 + 1.0)
    section_rows: list[dict[str, object]] = []
    symbol_tables: list[pd.DataFrame] = []

    for module in MODULE_FAMILIES:
        for analysis_set in ANALYSIS_SETS:
            expression = build_symbol_matrix(
                logcpm,
                provenance,
                definitions[(module, analysis_set)],
            )
            scores, variable_count, constant_count = score_module(
                expression,
                target_sections,
            )
            for section in target_sections:
                section_rows.append(
                    {
                        "module": module,
                        "analysis_set": analysis_set,
                        "section": section,
                        "stage": "10DPI" if section in early else "15DPI",
                        "module_z_score": float(scores.loc[section]),
                        "hgnc_symbols": len(expression),
                        "variable_symbols": variable_count,
                        "constant_symbols": constant_count,
                    }
                )
            symbol_tables.append(
                summarize_symbols(module, analysis_set, expression, early, late)
            )

    return pd.DataFrame(section_rows), pd.concat(symbol_tables, ignore_index=True)


def summarize_modules(
    section_scores: pd.DataFrame,
    symbol_scores: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for module in MODULE_FAMILIES:
        for analysis_set in ANALYSIS_SETS:
            sections = section_scores.loc[
                section_scores["module"].eq(module)
                & section_scores["analysis_set"].eq(analysis_set)
            ]
            symbols = symbol_scores.loc[
                symbol_scores["module"].eq(module)
                & symbol_scores["analysis_set"].eq(analysis_set)
            ]
            early = sections.loc[sections["stage"].eq("10DPI"), "module_z_score"].to_numpy()
            late = sections.loc[sections["stage"].eq("15DPI"), "module_z_score"].to_numpy()
            pairwise = np.asarray(
                [late_value < early_value for early_value in early for late_value in late],
                dtype=bool,
            )
            rows.append(
                {
                    "module": module,
                    "analysis_set": analysis_set,
                    "hgnc_symbols": len(symbols),
                    "median_module_score_10DPI": float(np.median(early)),
                    "median_module_score_15DPI": float(np.median(late)),
                    "delta_15_minus_10": float(np.median(late) - np.median(early)),
                    "minimum_10DPI_score": float(np.min(early)),
                    "maximum_15DPI_score": float(np.max(late)),
                    "section_separation_margin": float(np.min(early) - np.max(late)),
                    "all_15DPI_scores_below_all_10DPI": bool(pairwise.all()),
                    "cross_section_lower_count": int(pairwise.sum()),
                    "cross_section_comparisons": int(len(pairwise)),
                    "symbols_negative_stage_median": int(
                        symbols["delta_median_log2CPM_15_minus_10"].lt(0).sum()
                    ),
                    "symbols_pairwise_ge_075": int(
                        symbols["pairwise_15_lower_fraction"].ge(0.75).sum()
                    ),
                    "symbols_pairwise_eq_1": int(
                        np.isclose(symbols["pairwise_15_lower_fraction"], 1.0).sum()
                    ),
                }
            )
    return pd.DataFrame(rows)


def draw_figure(
    section_scores: pd.DataFrame,
    summary: pd.DataFrame,
    analysis_set: str,
    output_stem: Path,
    dpi: int,
) -> None:
    colors = {"10DPI": "#2C7FB8", "15DPI": "#F8760D"}
    markers = {"10DPI": "o", "15DPI": "s"}
    offsets = {
        "10DPI": np.asarray([-0.035, 0.0, 0.035]),
        "15DPI": np.asarray([-0.045, -0.015, 0.015, 0.045]),
    }

    fig, ax = plt.subplots(figsize=(8.6, 5.6), constrained_layout=True)
    for module_index, module in enumerate(MODULE_FAMILIES):
        subset = section_scores.loc[
            section_scores["module"].eq(module)
            & section_scores["analysis_set"].eq(analysis_set)
        ]
        module_summary = summary.loc[
            summary["module"].eq(module)
            & summary["analysis_set"].eq(analysis_set)
        ].iloc[0]
        for stage, center in (("10DPI", module_index - 0.12), ("15DPI", module_index + 0.12)):
            values = subset.loc[subset["stage"].eq(stage), "module_z_score"].to_numpy()
            ax.scatter(
                center + offsets[stage],
                values,
                s=65,
                marker=markers[stage],
                color=colors[stage],
                edgecolor="black",
                linewidth=0.6,
                label=stage if module_index == 0 else None,
                zorder=3,
            )
            ax.hlines(
                np.median(values),
                center - 0.07,
                center + 0.07,
                color=colors[stage],
                linewidth=2.2,
                zorder=2,
            )
        ax.text(
            module_index,
            -1.08,
            (
                f"n={int(module_summary['hgnc_symbols'])} symbols; "
                f"{int(module_summary['cross_section_lower_count'])}/"
                f"{int(module_summary['cross_section_comparisons'])} comparisons"
            ),
            ha="center",
            va="top",
            fontsize=8.5,
        )

    ax.axhline(0.0, color="#888888", linestyle="--", linewidth=1.0)
    ax.set_xticks(range(len(MODULE_FAMILIES)))
    ax.set_xticklabels([MODULE_LABELS[module] for module in MODULE_FAMILIES])
    ax.set_ylabel("Relative module score\n(mean gene-wise z-score)")
    ax.set_title("reaEGC module activity, 10 DPI versus 15 DPI")
    ax.set_ylim(-1.22, 1.58)
    ax.legend(frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)

    fig.savefig(output_stem.with_suffix(".png"), dpi=dpi)
    fig.savefig(output_stem.with_suffix(".pdf"))
    plt.close(fig)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    counts, provenance, symbols, membership = load_inputs(args)
    early, late = select_sections(counts)
    definitions = define_modules(symbols, membership)
    section_scores, symbol_scores = compute_activity(
        counts,
        provenance,
        definitions,
        early,
        late,
    )
    summary = summarize_modules(section_scores, symbol_scores)

    section_file = args.output_dir / "section_module_scores.tsv"
    symbol_file = args.output_dir / "symbol_expression_summary.tsv"
    summary_file = args.output_dir / "module_summary.tsv"
    section_scores.to_csv(section_file, sep="\t", index=False)
    symbol_scores.to_csv(symbol_file, sep="\t", index=False)
    summary.to_csv(summary_file, sep="\t", index=False)

    draw_figure(
        section_scores,
        summary,
        "ALL_MAPPED_SYMBOLS",
        args.output_dir / "module_activity",
        args.dpi,
    )
    draw_figure(
        section_scores,
        summary,
        "SINGLE_AMEX_ONLY",
        args.output_dir / "module_activity_single_amex",
        args.dpi,
    )

    input_paths = {
        "counts": args.counts,
        "gene_provenance": args.gene_provenance,
        "symbol_summary": args.symbol_summary,
        "term_membership": args.term_membership,
    }
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "analysis_unit": "Stereo-seq section",
        "target_state": "reaEGC",
        "comparison": "15DPI versus 10DPI",
        "normalization": "section library-size CPM followed by log2(CPM + 1)",
        "module_score": "mean gene-wise z-score across seven target sections",
        "paralog_collapse": "median log2(CPM + 1) within HGNC-compatible symbol",
        "inferential_p_values_computed": False,
        "independent_biological_replicates_claimed": False,
        "input_sha256": {name: sha256(path) for name, path in input_paths.items()},
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Wrote {summary_file}")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
