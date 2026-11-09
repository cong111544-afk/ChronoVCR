import argparse
from pathlib import Path

import anndata as ad

from chronovcr.preprocessing import (
    prepare_tc_inputs,
    print_input_qc,
)

from chronovcr.training import (
    TCConfig,
    train_tc_stvcr,
)


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Minimal smoke test for "
            "baseline or ChronoVCR."
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Input compact h5ad file",
    )

    parser.add_argument(
        "--outdir",
        default="tc_results/smoke",
        help="Output directory",
    )

    parser.add_argument(
        "--mode",
        choices=[
            "baseline",
            "tc",
        ],
        default="baseline",
        help=(
            "baseline = original objective; "
            "tc = trajectory-consistency regularization"
        ),
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
    )

    parser.add_argument("--gene-key", default="X_pca")
    parser.add_argument("--spatial-key", default="X_spatial_input")
    parser.add_argument("--time-key", default="time_input")
    parser.add_argument("--n-gene-components", type=int, default=40)
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lambda-tc", type=float, default=1e-3)

    parser.add_argument(
        "--device",
        default="cpu",
    )

    args = parser.parse_args()

    # ----------------------------------------------------------
    # 1. Read compact data
    # ----------------------------------------------------------

    print(
        "\n========================================"
    )

    print(
        "ChronoVCR SMOKE TEST"
    )

    print(
        "========================================"
    )

    print(
        "Input :",
        args.input
    )

    print(
        "Mode  :",
        args.mode
    )

    print(
        "Epochs:",
        args.epochs
    )

    print(
        "Device:",
        args.device
    )

    print(
        "\n[1/4] Reading AnnData..."
    )

    adata = ad.read_h5ad(
        args.input
    )

    print(
        "AnnData:",
        adata
    )

    # ----------------------------------------------------------
    # 2. TC preprocessing
    # ----------------------------------------------------------

    print(
        "\n[2/4] Preparing ChronoVCR inputs..."
    )

    adata = prepare_tc_inputs(
        adata=adata,

        gene_key=args.gene_key,

        spatial_key=args.spatial_key,

        time_key=args.time_key,

        n_gene_components=args.n_gene_components,
    )

    print_input_qc(
        adata
    )

    # ----------------------------------------------------------
    # 3. Configure extremely small smoke model
    # ----------------------------------------------------------

    print(
        "\n[3/4] Building smoke-test configuration..."
    )

    if args.mode == "baseline":

        reg_type = "none"
        lambda_tc = 0.0

    else:

        reg_type = "trajectory"
        lambda_tc = args.lambda_tc

    config = TCConfig(

        # -----------------------------------
        # Extremely short test
        # -----------------------------------

        n_epochs=args.epochs,

        # Very small OT sample size.
        num_samples=args.num_samples,

        # Small network for CPU testing.
        hidden_dim=64,
        n_hidden=4,

        activation="silu",

        # -----------------------------------
        # TC regularization
        # -----------------------------------

        reg_type=reg_type,

        lambda_tc=lambda_tc,

        tc_mode="both",

        tc_samples=16,

        tc_pairs_per_epoch=1,

        # For TC smoke test we intentionally
        # activate the regularizer immediately.
        tc_warmup_epochs=(
            0
            if args.mode == "tc"
            else 5
        ),

        tc_ramp_epochs=1,

        # -----------------------------------
        # Resource control
        # -----------------------------------

        cpu_threads=args.cpu_threads,

        save_every=0,

        print_every=1,

        seed=args.seed,
    )

    run_dir = (
        Path(args.outdir)
        /
        args.mode
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print(
        "Output:",
        run_dir
    )

    print(
        "reg_type:",
        config.reg_type
    )

    print(
        "lambda_tc:",
        config.lambda_tc
    )

    print(
        "num_samples:",
        config.num_samples
    )

    print(
        "tc_samples:",
        config.tc_samples
    )

    # ----------------------------------------------------------
    # 4. Training
    # ----------------------------------------------------------

    print(
        "\n[4/4] Starting training..."
    )

    model, rigid, history = train_tc_stvcr(

        adata=adata,

        output_dir=run_dir,

        config=config,

        device=args.device,
    )

    print(
        "\n========================================"
    )

    print(
        "SMOKE TEST FINISHED SUCCESSFULLY"
    )

    print(
        "========================================"
    )

    print(
        "Mode:",
        args.mode
    )

    print(
        "Output:",
        run_dir.resolve()
    )

    print(
        "\nFinal history:"
    )

    print(
        history.tail()
    )


if __name__ == "__main__":

    main()
