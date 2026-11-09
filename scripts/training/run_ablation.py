from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch

from chronovcr.preprocessing import prepare_tc_inputs
from chronovcr.regularizers import trajectory_consistency_loss
from chronovcr.training import (
    TCConfig,
    build_time_slices,
    sample_aligned,
    train_tc_stvcr,
)


INPUT_FILE = Path(
    "data/compact/merged_tc_pca40.h5ad"
)

OUTPUT_ROOT = Path(
    "tc_results/pca40/ablation"
)

SEEDS = (
    404,
    505,
    606,
)

LAMBDA_TC = 5.0

N_EPOCHS = 100
TAIL_EPOCHS = 20

NUM_SAMPLES = 48

TC_SAMPLES = 24
TC_PAIRS_PER_EPOCH = 2
TC_WARMUP_EPOCHS = 5
TC_RAMP_EPOCHS = 10

DIAGNOSTIC_SAMPLES = 256
DIAGNOSTIC_REPEATS = 3
DIAGNOSTIC_SEED = 12001

DEVICE = torch.device("cpu")


@dataclass(frozen=True)
class Variant:
    name: str
    reg_type: str
    lambda_tc: float
    use_alignment: bool
    use_growth: bool


VARIANTS = (
    Variant(
        name="baseline",
        reg_type="none",
        lambda_tc=0.0,
        use_alignment=True,
        use_growth=True,
    ),
    Variant(
        name="tc",
        reg_type="trajectory",
        lambda_tc=LAMBDA_TC,
        use_alignment=True,
        use_growth=True,
    ),
    Variant(
        name="no_alignment",
        reg_type="trajectory",
        lambda_tc=LAMBDA_TC,
        use_alignment=False,
        use_growth=True,
    ),
    Variant(
        name="no_growth",
        reg_type="trajectory",
        lambda_tc=LAMBDA_TC,
        use_alignment=True,
        use_growth=False,
    ),
    Variant(
        name="naive_consistency",
        reg_type="naive",
        lambda_tc=LAMBDA_TC,
        use_alignment=True,
        use_growth=True,
    ),
)


def load_data():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    adata = ad.read_h5ad(
        INPUT_FILE
    )

    adata = prepare_tc_inputs(
        adata,
        gene_key="X_pca",
        spatial_key="X_spatial_input",
        time_key="time_input",
        n_gene_components=40,
    )

    return adata


def make_config(
    seed: int,
    variant: Variant,
) -> TCConfig:
    return TCConfig(
        learning_rate=1e-3,
        learning_rate_rigid=1e-4,
        weight_decay=1e-5,

        n_epochs=N_EPOCHS,
        num_samples=NUM_SAMPLES,

        hidden_dim=64,
        n_hidden=4,
        activation="silu",

        lambda_match=1.0,

        alpha_exp=0.02,
        alpha_gro=0.0002,

        kappa_exp=0.02,
        kappa_gro=0.1,

        use_growth=variant.use_growth,
        use_alignment=variant.use_alignment,

        lambda_tc=variant.lambda_tc,
        reg_type=variant.reg_type,
        tc_mode="both",

        tc_samples=TC_SAMPLES,
        tc_pairs_per_epoch=TC_PAIRS_PER_EPOCH,

        tc_warmup_epochs=TC_WARMUP_EPOCHS,
        tc_ramp_epochs=TC_RAMP_EPOCHS,

        ode_method="dopri5",
        rtol=1e-3,
        atol=1e-5,

        grad_clip=5.0,

        cpu_threads=2,
        seed=seed,

        save_every=0,
        print_every=10,
    )


def make_generator(
    seed: int,
) -> torch.Generator:
    generator = torch.Generator(
        device="cpu"
    )

    generator.manual_seed(
        int(seed)
    )

    return generator


def evaluate_trajectory_consistency(
    model,
    rigid,
    adata,
    config: TCConfig,
) -> pd.DataFrame:
    """
    Evaluate every trained model with the same trajectory-consistency
    diagnostic, irrespective of the loss used during training.
    """

    slices, unique_time = build_time_slices(
        adata,
        config.gene_key,
        config.spatial_key,
        config.time_key,
        DEVICE,
    )

    time_tensor = torch.as_tensor(
        unique_time,
        dtype=torch.float32,
        device=DEVICE,
    )

    spatial_dim = int(
        adata.obsm[
            config.spatial_key
        ].shape[1]
    )

    model.eval()
    rigid.eval()

    records = []

    with torch.no_grad():
        for repeat in range(
            DIAGNOSTIC_REPEATS
        ):
            for interval in range(
                len(slices) - 1
            ):
                generator = make_generator(
                    DIAGNOSTIC_SEED
                    + repeat * 1000
                    + interval
                )

                z0 = sample_aligned(
                    slices[interval],
                    DIAGNOSTIC_SAMPLES,
                    rigid,
                    interval,
                    spatial_dim,
                    config.use_alignment,
                    generator=generator,
                )

                result = trajectory_consistency_loss(
                    model=model,
                    z0=z0,
                    t0=time_tensor[interval],
                    t1=time_tensor[
                        interval + 1
                    ],
                    spatial_dim=spatial_dim,
                    alpha_gene=config.alpha_exp,
                    mode="both",
                )

                gene_raw = float(
                    result["gene"].cpu()
                )

                records.append(
                    {
                        "repeat": repeat,
                        "interval": interval,
                        "time_start": float(
                            time_tensor[
                                interval
                            ].cpu()
                        ),
                        "time_end": float(
                            time_tensor[
                                interval + 1
                            ].cpu()
                        ),
                        "tc_total": float(
                            result["loss"].cpu()
                        ),
                        "tc_spatial": float(
                            result["spatial"].cpu()
                        ),
                        "tc_gene_raw": gene_raw,
                        "tc_gene_weighted": (
                            config.alpha_exp
                            * gene_raw
                        ),
                        "direction_change": float(
                            result[
                                "direction_change"
                            ].cpu()
                        ),
                        "speed_change": float(
                            result[
                                "speed_change"
                            ].cpu()
                        ),
                    }
                )

    diagnostic = pd.DataFrame(
        records
    )

    numeric = diagnostic.select_dtypes(
        include=[np.number]
    ).to_numpy()

    if not np.all(
        np.isfinite(numeric)
    ):
        raise FloatingPointError(
            "Non-finite value found in "
            "trajectory diagnostic."
        )

    return diagnostic


def summarize_run(
    history: pd.DataFrame,
    diagnostic: pd.DataFrame,
    seed: int,
    variant: Variant,
    wall_seconds: float,
) -> dict:
    tail_n = min(
        TAIL_EPOCHS,
        len(history),
    )

    tail = history.tail(
        tail_n
    )

    summary = {
        "seed": seed,
        "model": variant.name,
        "lambda_tc": variant.lambda_tc,
        "reg_type": variant.reg_type,
        "use_alignment": variant.use_alignment,
        "use_growth": variant.use_growth,
        "tail_epochs": tail_n,

        "match_mean": float(
            tail["loss_match"].mean()
        ),
        "match_sd": float(
            tail["loss_match"].std(
                ddof=1
            )
        ),

        "wfr_mean": float(
            tail["loss_wfr"].mean()
        ),
        "wfr_sd": float(
            tail["loss_wfr"].std(
                ddof=1
            )
        ),

        "base_loss_mean": float(
            tail["loss_base"].mean()
        ),
        "total_loss_mean": float(
            tail["loss_total"].mean()
        ),

        "tc_train_mean": float(
            tail["loss_tc"].mean()
        ),
        "weighted_tc_mean": float(
            tail[
                "loss_tc_weighted"
            ].mean()
        ),
        "tc_base_ratio_mean": float(
            tail[
                "tc_fraction_of_base"
            ].mean()
        ),

        "diag_tc_mean": float(
            diagnostic[
                "tc_total"
            ].mean()
        ),
        "diag_tc_sd": float(
            diagnostic[
                "tc_total"
            ].std(
                ddof=1
            )
        ),

        "diag_spatial_mean": float(
            diagnostic[
                "tc_spatial"
            ].mean()
        ),
        "diag_gene_raw_mean": float(
            diagnostic[
                "tc_gene_raw"
            ].mean()
        ),
        "diag_gene_weighted_mean": float(
            diagnostic[
                "tc_gene_weighted"
            ].mean()
        ),

        "direction_mean": float(
            diagnostic[
                "direction_change"
            ].mean()
        ),
        "speed_mean": float(
            diagnostic[
                "speed_change"
            ].mean()
        ),

        "grad_norm_mean": float(
            tail[
                "grad_norm"
            ].mean()
        ),
        "grad_norm_max": float(
            tail[
                "grad_norm"
            ].max()
        ),

        "epoch_seconds_median": float(
            history[
                "epoch_seconds"
            ].median()
        ),
        "epoch_seconds_mean": float(
            history[
                "epoch_seconds"
            ].mean()
        ),

        "peak_rss_mb": float(
            history[
                "rss_mb"
            ].max()
        ),

        "wall_seconds": float(
            wall_seconds
        ),

        "final_match": float(
            history[
                "loss_match"
            ].iloc[-1]
        ),
        "final_wfr": float(
            history[
                "loss_wfr"
            ].iloc[-1]
        ),
        "final_tc_train": float(
            history[
                "loss_tc"
            ].iloc[-1]
        ),
    }

    values = np.asarray(
        [
            summary["match_mean"],
            summary["wfr_mean"],
            summary["diag_tc_mean"],
            summary["direction_mean"],
            summary["speed_mean"],
            summary["grad_norm_mean"],
        ],
        dtype=np.float64,
    )

    if not np.all(
        np.isfinite(values)
    ):
        raise FloatingPointError(
            f"Non-finite summary metric: "
            f"seed={seed}, "
            f"model={variant.name}"
        )

    return summary


def run_one(
    seed: int,
    variant: Variant,
) -> dict:
    run_dir = (
        OUTPUT_ROOT
        / f"seed_{seed}"
        / variant.name
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("=" * 78)
    print(
        f"seed={seed} | "
        f"model={variant.name}"
    )
    print("=" * 78)

    adata = load_data()

    config = make_config(
        seed,
        variant,
    )

    start = time.perf_counter()

    model, rigid, history = train_tc_stvcr(
        adata=adata,
        output_dir=run_dir,
        config=config,
        device=DEVICE,
    )

    wall_seconds = (
        time.perf_counter()
        - start
    )

    diagnostic = (
        evaluate_trajectory_consistency(
            model=model,
            rigid=rigid,
            adata=adata,
            config=config,
        )
    )

    diagnostic.to_csv(
        run_dir
        / "tc_diagnostic.csv",
        index=False,
    )

    result = summarize_run(
        history=history,
        diagnostic=diagnostic,
        seed=seed,
        variant=variant,
        wall_seconds=wall_seconds,
    )

    print()
    print(
        f"match : "
        f"{result['match_mean']:.6f}"
    )
    print(
        f"WFR  : "
        f"{result['wfr_mean']:.6f}"
    )
    print(
        f"TC   : "
        f"{result['diag_tc_mean']:.6e}"
    )
    print(
        f"dir  : "
        f"{result['direction_mean']:.6e}"
    )
    print(
        f"speed: "
        f"{result['speed_mean']:.6e}"
    )
    print(
        f"RAM  : "
        f"{result['peak_rss_mb']:.1f} MB"
    )

    del model
    del rigid
    del history
    del diagnostic
    del adata

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def add_paired_references(
    runs: pd.DataFrame,
) -> pd.DataFrame:
    """
    Use the seed-matched baseline and full TC model as references.
    """

    baseline = (
        runs.loc[
            runs["model"] == "baseline",
            [
                "seed",
                "match_mean",
                "wfr_mean",
                "diag_tc_mean",
                "direction_mean",
                "speed_mean",
            ],
        ]
        .rename(
            columns={
                "match_mean":
                    "baseline_match",

                "wfr_mean":
                    "baseline_wfr",

                "diag_tc_mean":
                    "baseline_tc",

                "direction_mean":
                    "baseline_direction",

                "speed_mean":
                    "baseline_speed",
            }
        )
    )

    full_tc = (
        runs.loc[
            runs["model"] == "tc",
            [
                "seed",
                "match_mean",
                "wfr_mean",
                "diag_tc_mean",
                "direction_mean",
                "speed_mean",
            ],
        ]
        .rename(
            columns={
                "match_mean":
                    "full_tc_match",

                "wfr_mean":
                    "full_tc_wfr",

                "diag_tc_mean":
                    "full_tc_diag",

                "direction_mean":
                    "full_tc_direction",

                "speed_mean":
                    "full_tc_speed",
            }
        )
    )

    if baseline["seed"].nunique() != len(
        SEEDS
    ):
        raise RuntimeError(
            "Missing baseline result "
            "for one or more seeds."
        )

    if full_tc["seed"].nunique() != len(
        SEEDS
    ):
        raise RuntimeError(
            "Missing full TC result "
            "for one or more seeds."
        )

    runs = runs.merge(
        baseline,
        on="seed",
        how="left",
        validate="many_to_one",
    )

    runs = runs.merge(
        full_tc,
        on="seed",
        how="left",
        validate="many_to_one",
    )

    runs[
        "match_change_vs_baseline_pct"
    ] = (
        (
            runs["match_mean"]
            - runs["baseline_match"]
        )
        /
        runs["baseline_match"]
        *
        100.0
    )

    runs[
        "wfr_change_vs_baseline_pct"
    ] = (
        (
            runs["wfr_mean"]
            - runs["baseline_wfr"]
        )
        /
        runs["baseline_wfr"]
        *
        100.0
    )

    runs[
        "tc_reduction_vs_baseline_pct"
    ] = (
        1.0
        -
        runs["diag_tc_mean"]
        /
        runs["baseline_tc"]
    ) * 100.0

    runs[
        "direction_reduction_vs_baseline_pct"
    ] = (
        1.0
        -
        runs["direction_mean"]
        /
        runs["baseline_direction"]
    ) * 100.0

    runs[
        "speed_reduction_vs_baseline_pct"
    ] = (
        1.0
        -
        runs["speed_mean"]
        /
        runs["baseline_speed"]
    ) * 100.0

    runs[
        "match_change_vs_tc_pct"
    ] = (
        (
            runs["match_mean"]
            - runs["full_tc_match"]
        )
        /
        runs["full_tc_match"]
        *
        100.0
    )

    runs[
        "wfr_change_vs_tc_pct"
    ] = (
        (
            runs["wfr_mean"]
            - runs["full_tc_wfr"]
        )
        /
        runs["full_tc_wfr"]
        *
        100.0
    )

    runs[
        "diag_tc_change_vs_tc_pct"
    ] = (
        (
            runs["diag_tc_mean"]
            - runs["full_tc_diag"]
        )
        /
        runs["full_tc_diag"]
        *
        100.0
    )

    runs[
        "direction_change_vs_tc_pct"
    ] = (
        (
            runs["direction_mean"]
            - runs["full_tc_direction"]
        )
        /
        runs["full_tc_direction"]
        *
        100.0
    )

    runs[
        "speed_change_vs_tc_pct"
    ] = (
        (
            runs["speed_mean"]
            - runs["full_tc_speed"]
        )
        /
        runs["full_tc_speed"]
        *
        100.0
    )

    return runs


def aggregate_runs(
    runs: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    model_order = [
        variant.name
        for variant in VARIANTS
    ]

    for model_name in model_order:
        group = runs.loc[
            runs["model"]
            == model_name
        ]

        if len(group) != len(
            SEEDS
        ):
            raise RuntimeError(
                f"{model_name}: expected "
                f"{len(SEEDS)} runs, "
                f"found {len(group)}."
            )

        rows.append(
            {
                "model":
                    model_name,

                "n_seeds":
                    len(group),

                "match_mean":
                    group[
                        "match_mean"
                    ].mean(),

                "match_sd_between_seeds":
                    group[
                        "match_mean"
                    ].std(
                        ddof=1
                    ),

                "match_change_vs_baseline_mean_pct":
                    group[
                        "match_change_vs_baseline_pct"
                    ].mean(),

                "match_change_vs_baseline_max_pct":
                    group[
                        "match_change_vs_baseline_pct"
                    ].max(),

                "match_change_vs_tc_mean_pct":
                    group[
                        "match_change_vs_tc_pct"
                    ].mean(),

                "wfr_mean":
                    group[
                        "wfr_mean"
                    ].mean(),

                "wfr_sd_between_seeds":
                    group[
                        "wfr_mean"
                    ].std(
                        ddof=1
                    ),

                "wfr_change_vs_baseline_mean_pct":
                    group[
                        "wfr_change_vs_baseline_pct"
                    ].mean(),

                "wfr_change_vs_tc_mean_pct":
                    group[
                        "wfr_change_vs_tc_pct"
                    ].mean(),

                "diag_tc_mean":
                    group[
                        "diag_tc_mean"
                    ].mean(),

                "diag_tc_sd_between_seeds":
                    group[
                        "diag_tc_mean"
                    ].std(
                        ddof=1
                    ),

                "tc_reduction_vs_baseline_mean_pct":
                    group[
                        "tc_reduction_vs_baseline_pct"
                    ].mean(),

                "tc_reduction_vs_baseline_min_pct":
                    group[
                        "tc_reduction_vs_baseline_pct"
                    ].min(),

                "diag_tc_change_vs_tc_mean_pct":
                    group[
                        "diag_tc_change_vs_tc_pct"
                    ].mean(),

                "direction_mean":
                    group[
                        "direction_mean"
                    ].mean(),

                "direction_reduction_vs_baseline_mean_pct":
                    group[
                        "direction_reduction_vs_baseline_pct"
                    ].mean(),

                "direction_change_vs_tc_mean_pct":
                    group[
                        "direction_change_vs_tc_pct"
                    ].mean(),

                "speed_mean":
                    group[
                        "speed_mean"
                    ].mean(),

                "speed_reduction_vs_baseline_mean_pct":
                    group[
                        "speed_reduction_vs_baseline_pct"
                    ].mean(),

                "speed_change_vs_tc_mean_pct":
                    group[
                        "speed_change_vs_tc_pct"
                    ].mean(),

                "tc_train_mean":
                    group[
                        "tc_train_mean"
                    ].mean(),

                "weighted_tc_mean":
                    group[
                        "weighted_tc_mean"
                    ].mean(),

                "tc_base_ratio_mean":
                    group[
                        "tc_base_ratio_mean"
                    ].mean(),

                "grad_norm_mean":
                    group[
                        "grad_norm_mean"
                    ].mean(),

                "grad_norm_max":
                    group[
                        "grad_norm_max"
                    ].max(),

                "epoch_seconds_median":
                    group[
                        "epoch_seconds_median"
                    ].median(),

                "wall_seconds_mean":
                    group[
                        "wall_seconds"
                    ].mean(),

                "peak_rss_mb":
                    group[
                        "peak_rss_mb"
                    ].max(),
            }
        )

    return pd.DataFrame(
        rows
    )


def main():
    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 84)
    print("ChronoVCR formal ablation")
    print("=" * 84)

    print(
        "Input:",
        INPUT_FILE
    )
    print(
        "Seeds:",
        SEEDS
    )
    print(
        "Epochs:",
        N_EPOCHS
    )
    print(
        "lambda_TC:",
        LAMBDA_TC
    )
    print(
        "Models:",
        tuple(
            variant.name
            for variant in VARIANTS
        )
    )

    records = []

    total_start = (
        time.perf_counter()
    )

    for seed in SEEDS:
        for variant in VARIANTS:
            records.append(
                run_one(
                    seed=seed,
                    variant=variant,
                )
            )

    total_wall_seconds = (
        time.perf_counter()
        - total_start
    )

    runs = pd.DataFrame(
        records
    )

    expected_runs = (
        len(SEEDS)
        * len(VARIANTS)
    )

    if len(runs) != expected_runs:
        raise RuntimeError(
            f"Expected {expected_runs} runs, "
            f"but obtained {len(runs)}."
        )

    runs = add_paired_references(
        runs
    )

    runs_file = (
        OUTPUT_ROOT
        / "ablation_runs.csv"
    )

    runs.to_csv(
        runs_file,
        index=False,
    )

    summary = aggregate_runs(
        runs
    )

    summary_file = (
        OUTPUT_ROOT
        / "ablation_summary.csv"
    )

    summary.to_csv(
        summary_file,
        index=False,
    )

    print()
    print("=" * 100)
    print("ABLATION SUMMARY")
    print("=" * 100)

    display_columns = [
        "model",
        "n_seeds",

        "match_mean",
        "match_change_vs_baseline_mean_pct",

        "wfr_mean",

        "diag_tc_mean",
        "tc_reduction_vs_baseline_mean_pct",

        "direction_reduction_vs_baseline_mean_pct",
        "speed_reduction_vs_baseline_mean_pct",

        "match_change_vs_tc_mean_pct",
        "diag_tc_change_vs_tc_mean_pct",

        "grad_norm_mean",
        "epoch_seconds_median",
        "peak_rss_mb",
    ]

    print(
        summary[
            display_columns
        ].to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.6g}"
            ),
        )
    )

    print()
    print(
        f"Total ablation wall time: "
        f"{total_wall_seconds:.2f} s"
    )

    print(
        "Per-run results:",
        runs_file
    )

    print(
        "Summary:",
        summary_file
    )


if __name__ == "__main__":
    main()
