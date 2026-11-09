from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from chronovcr.preprocessing import prepare_tc_inputs
from chronovcr.training import TCConfig, train_tc_stvcr


INPUT = Path(
    "data/compact/merged_tc_pca40.h5ad"
)

OUTPUT_ROOT = Path(
    "tc_results/pca40/rng_validation"
)


def prepare_data():
    adata = ad.read_h5ad(INPUT)

    return prepare_tc_inputs(
        adata,
        gene_key="X_pca",
        spatial_key="X_spatial_input",
        time_key="time_input",
        n_gene_components=40,
    )


def make_config(
    reg_type: str,
    lambda_tc: float,
) -> TCConfig:
    return TCConfig(
        n_epochs=5,
        num_samples=32,
        hidden_dim=64,
        n_hidden=4,
        activation="silu",
        learning_rate=1e-3,
        learning_rate_rigid=1e-4,
        reg_type=reg_type,
        lambda_tc=lambda_tc,
        tc_mode="both",
        tc_samples=16,
        tc_pairs_per_epoch=1,
        tc_warmup_epochs=0,
        tc_ramp_epochs=1,
        cpu_threads=2,
        grad_clip=5.0,
        save_every=0,
        print_every=1,
        seed=42,
    )


def run_model(
    name: str,
    config: TCConfig,
) -> pd.DataFrame:
    print()
    print("=" * 68)
    print(name)
    print("=" * 68)

    adata = prepare_data()

    _, _, history = train_tc_stvcr(
        adata=adata,
        output_dir=OUTPUT_ROOT / name,
        config=config,
        device="cpu",
    )

    return history


def main():
    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    baseline = run_model(
        "baseline",
        make_config(
            reg_type="none",
            lambda_tc=0.0,
        ),
    )

    # TC is evaluated, but this weight is far below float32 update scale.
    # The two runs should therefore have the same base objective if
    # stochastic sampling is correctly isolated.
    tc_control = run_model(
        "tc_rng_control",
        make_config(
            reg_type="trajectory",
            lambda_tc=1e-12,
        ),
    )

    comparison = pd.DataFrame(
        {
            "epoch": baseline["epoch"].to_numpy(),
            "baseline_match":
                baseline["loss_match"].to_numpy(),
            "tc_match":
                tc_control["loss_match"].to_numpy(),
            "baseline_wfr":
                baseline["loss_wfr"].to_numpy(),
            "tc_wfr":
                tc_control["loss_wfr"].to_numpy(),
            "baseline_base":
                baseline["loss_base"].to_numpy(),
            "tc_base":
                tc_control["loss_base"].to_numpy(),
            "tc_raw":
                tc_control["loss_tc"].to_numpy(),
        }
    )

    comparison["diff_match"] = np.abs(
        comparison["baseline_match"]
        - comparison["tc_match"]
    )

    comparison["diff_wfr"] = np.abs(
        comparison["baseline_wfr"]
        - comparison["tc_wfr"]
    )

    comparison["diff_base"] = np.abs(
        comparison["baseline_base"]
        - comparison["tc_base"]
    )

    output_file = (
        OUTPUT_ROOT
        / "rng_comparison.csv"
    )

    comparison.to_csv(
        output_file,
        index=False,
    )

    print()
    print("=" * 68)
    print("RNG ISOLATION CHECK")
    print("=" * 68)

    print(
        comparison[
            [
                "epoch",
                "baseline_match",
                "tc_match",
                "diff_match",
                "baseline_wfr",
                "tc_wfr",
                "diff_wfr",
                "diff_base",
                "tc_raw",
            ]
        ].to_string(
            index=False
        )
    )

    max_match = float(
        comparison["diff_match"].max()
    )

    max_wfr = float(
        comparison["diff_wfr"].max()
    )

    max_base = float(
        comparison["diff_base"].max()
    )

    print()
    print(
        f"max |Δ match| = {max_match:.9e}"
    )
    print(
        f"max |Δ WFR|   = {max_wfr:.9e}"
    )
    print(
        f"max |Δ base|  = {max_base:.9e}"
    )

    tolerance = 1e-6

    passed = (
        max_match <= tolerance
        and max_wfr <= tolerance
        and max_base <= tolerance
    )

    print()

    if passed:
        print("RNG ISOLATION: PASS")
        print(
            "Baseline and TC use the same stochastic "
            "sampling sequence for the base objective."
        )
    else:
        print("RNG ISOLATION: FAIL")
        print(
            "Do not start the TC lambda screen until "
            "the source of this discrepancy is resolved."
        )

    print()
    print(
        "Result table:",
        output_file,
    )


if __name__ == "__main__":
    main()
