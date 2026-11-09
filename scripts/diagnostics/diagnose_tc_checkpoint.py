import argparse
import json
import random

import anndata as ad
import numpy as np
import torch

from chronovcr.preprocessing import prepare_tc_inputs

from chronovcr.model import (
    TCDynamicModel,
    RigidTransformation2D,
    RigidTransformation3D,
)

from chronovcr.training import (
    TCConfig,
    build_time_slices,
    sample_aligned,
    configure_runtime,
)

from chronovcr.regularizers import (
    trajectory_consistency_loss,
)


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True
    )

    parser.add_argument(
        "--checkpoint",
        required=True
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=256
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3
    )

    parser.add_argument(
        "--device",
        default="cpu"
    )

    args = parser.parse_args()

    device = torch.device(
        args.device
    )

    # ------------------------------------------------------
    # 1. Load compact data
    # ------------------------------------------------------

    print(
        "\n======================================"
    )
    print(
        "TC DIAGNOSTIC FROM TRAINED CHECKPOINT"
    )
    print(
        "======================================"
    )

    adata = ad.read_h5ad(
        args.input
    )

    adata = prepare_tc_inputs(
        adata,
        gene_key="X_pca",
        spatial_key="X_spatial_input",
        time_key="time_input",
        n_gene_components=40,
    )

    # ------------------------------------------------------
    # 2. Load checkpoint
    # ------------------------------------------------------

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
    )

    cfg = TCConfig(
        **checkpoint["config"]
    )

    configure_runtime(
        cfg.cpu_threads,
        low_priority=True
    )

    set_seed(2026)

    # ------------------------------------------------------
    # 3. Build data slices
    # ------------------------------------------------------

    slices, unique_times = build_time_slices(
        adata,
        cfg.gene_key,
        cfg.spatial_key,
        cfg.time_key,
        device,
    )

    spatial_dim = int(
        adata.obsm[
            cfg.spatial_key
        ].shape[1]
    )

    gene_dim = int(
        adata.obsm[
            cfg.gene_key
        ].shape[1]
    )

    # ------------------------------------------------------
    # 4. Rebuild model
    # ------------------------------------------------------

    model = TCDynamicModel(
        gene_dim=gene_dim,
        spatial_dim=spatial_dim,
        hidden_dim=cfg.hidden_dim,
        n_hidden=cfg.n_hidden,
        activation=cfg.activation,
        use_gene=True,
        use_spatial=True,
    ).to(device)

    if spatial_dim == 2:

        rigid = RigidTransformation2D(
            len(slices)
        ).to(device)

    elif spatial_dim == 3:

        rigid = RigidTransformation3D(
            len(slices)
        ).to(device)

    else:

        raise ValueError(
            "Only 2D/3D spatial coordinates supported."
        )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    rigid.load_state_dict(
        checkpoint[
            "rigid_state_dict"
        ]
    )

    model.eval()
    rigid.eval()

    # ------------------------------------------------------
    # 5. TC diagnostic
    # ------------------------------------------------------

    results = []

    with torch.no_grad():

        for repeat in range(
            args.repeats
        ):

            set_seed(
                2026 + repeat
            )

            for i in range(
                len(slices) - 1
            ):

                z0 = sample_aligned(
                    slices[i],
                    args.samples,
                    rigid,
                    i,
                    spatial_dim,
                    cfg.use_alignment,
                )

                out = trajectory_consistency_loss(
                    model=model,
                    z0=z0,
                    t0=unique_times[i],
                    t1=unique_times[i + 1],
                    spatial_dim=spatial_dim,
                    alpha_gene=cfg.alpha_exp,
                    mode="both",
                )

                row = {
                    "repeat":
                        repeat,

                    "interval":
                        f"{i}->{i+1}",

                    "tc_total":
                        float(
                            out["loss"].cpu()
                        ),

                    "tc_spatial":
                        float(
                            out["spatial"].cpu()
                        ),

                    "tc_gene_raw":
                        float(
                            out["gene"].cpu()
                        ),

                    "tc_gene_weighted":
                        float(
                            cfg.alpha_exp
                            *
                            out["gene"].cpu()
                        ),

                    "direction_change":
                        float(
                            out[
                                "direction_change"
                            ].cpu()
                        ),

                    "speed_change":
                        float(
                            out[
                                "speed_change"
                            ].cpu()
                        ),
                }

                results.append(
                    row
                )

                print(
                    f"repeat={repeat} "
                    f"interval={i}->{i+1} "
                    f"TC={row['tc_total']:.6e} "
                    f"spa={row['tc_spatial']:.6e} "
                    f"gene={row['tc_gene_raw']:.6e} "
                    f"dir={row['direction_change']:.6e} "
                    f"speed={row['speed_change']:.6e}"
                )

    # ------------------------------------------------------
    # 6. Summary
    # ------------------------------------------------------

    tc_total = np.array(
        [
            x["tc_total"]
            for x in results
        ]
    )

    tc_spatial = np.array(
        [
            x["tc_spatial"]
            for x in results
        ]
    )

    tc_gene = np.array(
        [
            x["tc_gene_raw"]
            for x in results
        ]
    )

    direction = np.array(
        [
            x["direction_change"]
            for x in results
        ]
    )

    speed = np.array(
        [
            x["speed_change"]
            for x in results
        ]
    )

    print(
        "\n======================================"
    )
    print(
        "SUMMARY"
    )
    print(
        "======================================"
    )

    print(
        "TC total mean:",
        tc_total.mean()
    )

    print(
        "TC total SD:",
        tc_total.std()
    )

    print(
        "TC spatial mean:",
        tc_spatial.mean()
    )

    print(
        "TC gene raw mean:",
        tc_gene.mean()
    )

    print(
        "TC gene weighted mean:",
        cfg.alpha_exp
        *
        tc_gene.mean()
    )

    print(
        "Direction change mean:",
        direction.mean()
    )

    print(
        "Speed change mean:",
        speed.mean()
    )

    print(
        "\nalpha_exp:",
        cfg.alpha_exp
    )

    print(
        "samples per interval:",
        args.samples
    )

    print(
        "repeats:",
        args.repeats
    )


if __name__ == "__main__":

    main()
