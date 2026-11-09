import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import torch
import ot as pot
from torchdiffeq import odeint

from chronovcr.model import (
    TCDynamicModel,
    RigidTransformation2D,
    RigidTransformation3D,
)
from chronovcr.regularizers import trajectory_consistency_loss
from chronovcr.training import (
    TCConfig,
    build_time_slices,
    sample_aligned,
    configure_runtime,
    set_seed,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="prepared_tc_input.h5ad")
    p.add_argument("--run", required=True, help="run directory")
    p.add_argument("--n-eval", type=int, default=64)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    run_dir = Path(args.run)
    ckpt = torch.load(
        run_dir / "checkpoint_final.pt",
        map_location=args.device,
    )
    cfg = TCConfig(**ckpt["config"])

    configure_runtime(cfg.cpu_threads, low_priority=True)
    set_seed(2026)

    device = torch.device(args.device)
    adata = ad.read_h5ad(args.input)

    slices, unique_times = build_time_slices(
        adata, cfg.gene_key, cfg.spatial_key, cfg.time_key, device
    )
    spatial_dim = adata.obsm[cfg.spatial_key].shape[1]
    gene_dim = adata.obsm[cfg.gene_key].shape[1]

    model = TCDynamicModel(
        gene_dim=gene_dim,
        spatial_dim=spatial_dim,
        hidden_dim=cfg.hidden_dim,
        n_hidden=cfg.n_hidden,
        activation=cfg.activation,
    ).to(device)

    if spatial_dim == 2:
        rigid = RigidTransformation2D(len(slices)).to(device)
    else:
        rigid = RigidTransformation3D(len(slices)).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    rigid.load_state_dict(ckpt["rigid_state_dict"])
    model.eval()
    rigid.eval()

    acc_spa, acc_gene, dir_change, speed_change, local_ot = [], [], [], [], []

    for i in range(len(slices) - 1):
        z0 = sample_aligned(
            slices[i], args.n_eval, rigid, i, spatial_dim, cfg.use_alignment
        )
        z1_obs = sample_aligned(
            slices[i + 1], args.n_eval, rigid, i + 1, spatial_dim, cfg.use_alignment
        )
        t0 = torch.tensor(unique_times[i], dtype=torch.float32, device=device)
        t1 = torch.tensor(unique_times[i + 1], dtype=torch.float32, device=device)

        out = trajectory_consistency_loss(
            model, z0, t0, t1, spatial_dim, cfg.alpha_exp, mode="both"
        )
        acc_spa.append(float(out["spatial"].detach().cpu()))
        acc_gene.append(float(out["gene"].detach().cpu()))
        dir_change.append(float(out["direction_change"].detach().cpu()))
        speed_change.append(float(out["speed_change"].detach().cpu()))

        # One-interval ODE prediction; no growth weighting here.
        logw0 = torch.zeros(z0.shape[0], 1, device=device)
        with torch.no_grad():
            z_path, _ = odeint(
                model,
                (z0, logw0),
                torch.stack([t0, t1]),
                method=cfg.ode_method,
                rtol=cfg.rtol,
                atol=cfg.atol,
                **(
                    {"options": {"step_size": cfg.rk4_step_size}}
                    if cfg.ode_method in {"rk4", "euler", "midpoint"}
                    else {}
                ),
            )
        z1_pred = z_path[-1]

        m_spa = pot.dist(
            z1_pred[:, :spatial_dim], z1_obs[:, :spatial_dim]
        )
        m_gene = pot.dist(
            z1_pred[:, spatial_dim:], z1_obs[:, spatial_dim:]
        )
        m = cfg.kappa_exp * m_gene + (1 - cfg.kappa_exp) * m_spa
        a = torch.ones(z1_pred.shape[0], device=device) / z1_pred.shape[0]
        b = torch.ones(z1_obs.shape[0], device=device) / z1_obs.shape[0]
        local_ot.append(float(pot.emd2(a, b, m).detach().cpu()))

    metrics = {
        "mean_local_ot": float(np.mean(local_ot)),
        "mean_acc_spatial": float(np.mean(acc_spa)),
        "mean_acc_gene": float(np.mean(acc_gene)),
        "mean_direction_change": float(np.mean(dir_change)),
        "mean_speed_change": float(np.mean(speed_change)),
        "n_eval": int(args.n_eval),
    }

    with open(run_dir / "eval_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
