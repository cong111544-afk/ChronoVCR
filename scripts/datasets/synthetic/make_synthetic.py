import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="synthetic_tc_stvcr.h5ad")
    p.add_argument("--n-per-time", type=int, default=300)
    p.add_argument("--n-time", type=int, default=8)
    p.add_argument("--noise", type=float, default=0.08)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)

    all_spa, all_gene, all_time, all_id = [], [], [], []
    n = args.n_per_time

    # Latent identities are hidden from training and only provide ground truth.
    base_angle = rng.uniform(0, 2 * np.pi, n)
    base_radius = rng.normal(1.0, 0.08, n)
    gene0 = rng.normal(0, 0.5, (n, 10))

    for k in range(args.n_time):
        t = k / (args.n_time - 1)

        # Smooth rotating + expanding spatial dynamics.
        angle = base_angle + 0.9 * t + 0.15 * np.sin(np.pi * t)
        radius = base_radius * (1.0 + 0.25 * t)

        x = radius * np.cos(angle) + 0.45 * t
        y = radius * np.sin(angle) + 0.15 * np.sin(2 * np.pi * t)
        spa = np.column_stack([x, y])

        # Smooth 10-D gene latent trajectory.
        drift = np.array(
            [
                np.sin(np.pi * t),
                np.cos(np.pi * t),
                t,
                t**2,
                np.sin(2 * np.pi * t),
                np.cos(2 * np.pi * t),
                0.5 * t,
                -0.5 * t,
                np.sqrt(t + 1e-4),
                np.exp(-t),
            ]
        )
        gene = gene0 + 0.6 * drift[None, :]

        spa = spa + rng.normal(0, args.noise, spa.shape)
        gene = gene + rng.normal(0, args.noise, gene.shape)

        all_spa.append(spa.astype(np.float32))
        all_gene.append(gene.astype(np.float32))
        all_time.extend([k] * n)
        all_id.extend(np.arange(n))

    spa = np.vstack(all_spa)
    gene = np.vstack(all_gene)

    obs = pd.DataFrame(
        {
            "time_input": np.asarray(all_time, dtype=int),
            "trajectory_id_hidden": np.asarray(all_id, dtype=int),
        }
    )
    obs.index = [f"spot_{i}" for i in range(len(obs))]

    # X is a placeholder because ChronoVCR reads obsm.
    adata = ad.AnnData(
        X=np.zeros((len(obs), 1), dtype=np.float32),
        obs=obs,
    )
    adata.obsm["X_spatial_input"] = spa
    adata.obsm["X_gene_input"] = gene

    out = Path(args.output)
    adata.write_h5ad(out, compression="gzip")
    print("Wrote:", out)


if __name__ == "__main__":
    main()
