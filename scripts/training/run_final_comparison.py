from __future__ import annotations

import gc
import time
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
    "tc_results/pca40/final_comparison"
)

SEEDS = (101, 202, 303)

LAMBDA_TC = 100.0

N_EPOCHS = 100
NUM_SAMPLES = 48

TC_SAMPLES = 24
TC_PAIRS_PER_EPOCH = 2

TC_WARMUP = 5
TC_RAMP = 10

TAIL_EPOCHS = 20

DIAGNOSTIC_SAMPLES = 256
DIAGNOSTIC_REPEATS = 3
DIAGNOSTIC_SEED = 9001

DEVICE = torch.device("cpu")


def load_data():
    adata = ad.read_h5ad(INPUT_FILE)

    return prepare_tc_inputs(
        adata,
        gene_key="X_pca",
        spatial_key="X_spatial_input",
        time_key="time_input",
        n_gene_components=40,
    )


def make_config(
    seed: int,
    use_tc: bool,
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

        use_growth=True,
        use_alignment=True,

        lambda_tc=(
            LAMBDA_TC
            if use_tc
            else 0.0
        ),

        reg_type=(
            "trajectory"
            if use_tc
            else "none"
        ),

        tc_mode="both",

        tc_samples=TC_SAMPLES,
        tc_pairs_per_epoch=TC_PAIRS_PER_EPOCH,

        tc_warmup_epochs=TC_WARMUP,
        tc_ramp_epochs=TC_RAMP,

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


def evaluate_tc(
    model,
    rigid,
    adata,
    config,
) -> pd.DataFrame:

    slices, unique_time = build_time_slices(
        adata,
        config.gene_key,
        config.spatial_key,
        config.time_key,
        DEVICE,
    )

    times = torch.as_tensor(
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

            generator = make_generator(
                DIAGNOSTIC_SEED
                + repeat
            )

            for interval in range(
                len(slices) - 1
            ):

                z0 = sample_aligned(
                    slices[interval],
                    DIAGNOSTIC_SAMPLES,
                    rigid,
                    interval,
                    spatial_dim,
                    config.use_alignment,
                    generator=generator,
                )

                result = (
                    trajectory_consistency_loss(
                        model=model,
                        z0=z0,
                        t0=times[interval],
                        t1=times[
                            interval + 1
                        ],
                        spatial_dim=spatial_dim,
                        alpha_gene=
                            config.alpha_exp,
                        mode="both",
                    )
                )

                records.append(
                    {
                        "repeat":
                            repeat,

                        "interval":
                            interval,

                        "tc_total":
                            float(
                                result[
                                    "loss"
                                ].cpu()
                            ),

                        "tc_spatial":
                            float(
                                result[
                                    "spatial"
                                ].cpu()
                            ),

                        "tc_gene_raw":
                            float(
                                result[
                                    "gene"
                                ].cpu()
                            ),

                        "direction_change":
                            float(
                                result[
                                    "direction_change"
                                ].cpu()
                            ),

                        "speed_change":
                            float(
                                result[
                                    "speed_change"
                                ].cpu()
                            ),
                    }
                )

    return pd.DataFrame(
        records
    )


def summarize_run(
    history: pd.DataFrame,
    diagnostic: pd.DataFrame,
    seed: int,
    model_name: str,
    wall_seconds: float,
) -> dict:

    tail = history.tail(
        min(
            TAIL_EPOCHS,
            len(history),
        )
    )

    return {
        "seed":
            seed,

        "model":
            model_name,

        "lambda_tc":
            (
                LAMBDA_TC
                if model_name == "tc"
                else 0.0
            ),

        "match_mean":
            float(
                tail[
                    "loss_match"
                ].mean()
            ),

        "match_sd":
            float(
                tail[
                    "loss_match"
                ].std(
                    ddof=1
                )
            ),

        "wfr_mean":
            float(
                tail[
                    "loss_wfr"
                ].mean()
            ),

        "wfr_sd":
            float(
                tail[
                    "loss_wfr"
                ].std(
                    ddof=1
                )
            ),

        "diag_tc_mean":
            float(
                diagnostic[
                    "tc_total"
                ].mean()
            ),

        "diag_tc_sd":
            float(
                diagnostic[
                    "tc_total"
                ].std(
                    ddof=1
                )
            ),

        "diag_spatial_mean":
            float(
                diagnostic[
                    "tc_spatial"
                ].mean()
            ),

        "diag_gene_mean":
            float(
                diagnostic[
                    "tc_gene_raw"
                ].mean()
            ),

        "direction_mean":
            float(
                diagnostic[
                    "direction_change"
                ].mean()
            ),

        "speed_mean":
            float(
                diagnostic[
                    "speed_change"
                ].mean()
            ),

        "grad_norm_mean":
            float(
                tail[
                    "grad_norm"
                ].mean()
            ),

        "grad_norm_max":
            float(
                tail[
                    "grad_norm"
                ].max()
            ),

        "epoch_seconds_median":
            float(
                history[
                    "epoch_seconds"
                ].median()
            ),

        "peak_rss_mb":
            float(
                history[
                    "rss_mb"
                ].max()
            ),

        "wall_seconds":
            float(
                wall_seconds
            ),
    }


def run_one(
    seed: int,
    use_tc: bool,
) -> dict:

    model_name = (
        "tc"
        if use_tc
        else "baseline"
    )

    run_dir = (
        OUTPUT_ROOT
        / f"seed_{seed}"
        / model_name
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print(
        f"seed={seed}  model={model_name}"
    )

    adata = load_data()

    config = make_config(
        seed=seed,
        use_tc=use_tc,
    )

    start = time.perf_counter()

    model, rigid, history = (
        train_tc_stvcr(
            adata=adata,
            output_dir=run_dir,
            config=config,
            device=DEVICE,
        )
    )

    wall_seconds = (
        time.perf_counter()
        -
        start
    )

    diagnostic = evaluate_tc(
        model,
        rigid,
        adata,
        config,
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
        model_name=model_name,
        wall_seconds=wall_seconds,
    )

    print(
        f"match={result['match_mean']:.4f}  "
        f"TC={result['diag_tc_mean']:.3e}  "
        f"WFR={result['wfr_mean']:.4f}"
    )

    del model
    del rigid
    del history
    del diagnostic
    del adata

    gc.collect()

    return result


def compare_with_baseline(
    runs: pd.DataFrame,
) -> pd.DataFrame:

    baseline = (
        runs.loc[
            runs["model"] == "baseline",
            [
                "seed",
                "match_mean",
                "diag_tc_mean",
                "direction_mean",
                "speed_mean",
            ],
        ]
        .rename(
            columns={
                "match_mean":
                    "baseline_match",

                "diag_tc_mean":
                    "baseline_tc",

                "direction_mean":
                    "baseline_direction",

                "speed_mean":
                    "baseline_speed",
            }
        )
    )

    runs = runs.merge(
        baseline,
        on="seed",
        how="left",
        validate="many_to_one",
    )

    runs[
        "match_change_pct"
    ] = (
        (
            runs[
                "match_mean"
            ]
            -
            runs[
                "baseline_match"
            ]
        )
        /
        runs[
            "baseline_match"
        ]
        *
        100.0
    )

    runs[
        "tc_reduction_pct"
    ] = (
        1.0
        -
        runs[
            "diag_tc_mean"
        ]
        /
        runs[
            "baseline_tc"
        ]
    ) * 100.0

    runs[
        "direction_reduction_pct"
    ] = (
        1.0
        -
        runs[
            "direction_mean"
        ]
        /
        runs[
            "baseline_direction"
        ]
    ) * 100.0

    runs[
        "speed_reduction_pct"
    ] = (
        1.0
        -
        runs[
            "speed_mean"
        ]
        /
        runs[
            "baseline_speed"
        ]
    ) * 100.0

    baseline_rows = (
        runs["model"]
        == "baseline"
    )

    runs.loc[
        baseline_rows,
        [
            "match_change_pct",
            "tc_reduction_pct",
            "direction_reduction_pct",
            "speed_reduction_pct",
        ],
    ] = 0.0

    return runs


def aggregate(
    runs: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    for model_name, group in runs.groupby(
        "model",
        sort=False,
    ):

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

                "match_change_mean_pct":
                    group[
                        "match_change_pct"
                    ].mean(),

                "match_change_max_pct":
                    group[
                        "match_change_pct"
                    ].max(),

                "wfr_mean":
                    group[
                        "wfr_mean"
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

                "tc_reduction_mean_pct":
                    group[
                        "tc_reduction_pct"
                    ].mean(),

                "tc_reduction_min_pct":
                    group[
                        "tc_reduction_pct"
                    ].min(),

                "direction_reduction_mean_pct":
                    group[
                        "direction_reduction_pct"
                    ].mean(),

                "speed_reduction_mean_pct":
                    group[
                        "speed_reduction_pct"
                    ].mean(),

                "grad_norm_mean":
                    group[
                        "grad_norm_mean"
                    ].mean(),

                "epoch_seconds_median":
                    group[
                        "epoch_seconds_median"
                    ].median(),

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

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            INPUT_FILE
        )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "ChronoVCR final comparison"
    )

    print(
        "Seeds:",
        SEEDS
    )

    print(
        "lambda_TC:",
        LAMBDA_TC
    )

    print(
        "Epochs:",
        N_EPOCHS
    )

    records = []

    for seed in SEEDS:

        records.append(
            run_one(
                seed=seed,
                use_tc=False,
            )
        )

        records.append(
            run_one(
                seed=seed,
                use_tc=True,
            )
        )

    runs = pd.DataFrame(
        records
    )

    runs = compare_with_baseline(
        runs
    )

    runs_file = (
        OUTPUT_ROOT
        / "final_runs.csv"
    )

    runs.to_csv(
        runs_file,
        index=False,
    )

    summary = aggregate(
        runs
    )

    summary_file = (
        OUTPUT_ROOT
        / "final_summary.csv"
    )

    summary.to_csv(
        summary_file,
        index=False,
    )

    print()
    print("=" * 78)
    print("FINAL SUMMARY")
    print("=" * 78)

    columns = [
        "model",
        "n_seeds",
        "match_mean",
        "match_change_mean_pct",
        "match_change_max_pct",
        "wfr_mean",
        "diag_tc_mean",
        "tc_reduction_mean_pct",
        "tc_reduction_min_pct",
        "direction_reduction_mean_pct",
        "speed_reduction_mean_pct",
        "grad_norm_mean",
        "epoch_seconds_median",
        "peak_rss_mb",
    ]

    print(
        summary[
            columns
        ].to_string(
            index=False,
            float_format=lambda x: (
                f"{x:.6g}"
            ),
        )
    )

    tc_row = summary.loc[
        summary[
            "model"
        ] == "tc"
    ].iloc[0]

    passes = (
        tc_row[
            "match_change_mean_pct"
        ] <= 0.5
        and
        tc_row[
            "match_change_max_pct"
        ] <= 1.0
        and
        tc_row[
            "tc_reduction_mean_pct"
        ] >= 90.0
        and
        tc_row[
            "tc_reduction_min_pct"
        ] >= 80.0
    )

    print()

    if passes:
        print(
            "FINAL CONFIRMATION: PASS"
        )

        print(
            "lambda_TC=100 retained."
        )

    else:
        print(
            "FINAL CONFIRMATION: FAIL"
        )

        print(
            "Do not alter lambda automatically; "
            "inspect the seed-level results first."
        )

    print()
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
