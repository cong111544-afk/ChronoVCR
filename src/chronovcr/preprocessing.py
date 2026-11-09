import numpy as np


def _finite_or_fail(name, x):
    """Raise an informative error if an array contains NaN or Inf."""
    x = np.asarray(x)

    if not np.isfinite(x).all():
        n_bad = int(x.size - np.isfinite(x).sum())
        raise ValueError(f"{name} contains {n_bad} NaN/Inf values.")


def _normalize_numeric_time(time, name="time_input", eps=1e-6):
    """
    Linearly normalize numeric observation time to [0, 1].

    Sampling intervals are preserved. For example,

        5, 8, 9, 12

    becomes

        0, 3/7, 4/7, 1

    rather than four equally spaced ordinal values.

    Time must already be numeric. Labels such as W05, E12.5 or D7
    should be converted to their numerical biological time before this
    function is called.
    """
    raw = np.asarray(time)

    if raw.ndim != 1:
        raise ValueError(
            f"{name} must be one-dimensional, got shape {raw.shape}."
        )

    if not np.issubdtype(raw.dtype, np.number):
        raise TypeError(
            f"{name} must contain numeric biological or experimental time; "
            "categorical labels are not accepted."
        )

    raw = raw.astype(np.float64, copy=False)

    _finite_or_fail(name, raw)

    unique_time = np.unique(raw)

    if unique_time.size < 2:
        raise ValueError(
            "At least two distinct observation times are required."
        )

    time_min = float(unique_time[0])
    time_max = float(unique_time[-1])
    time_span = time_max - time_min

    if not np.isfinite(time_span) or time_span < eps:
        raise ValueError(
            f"Invalid time range: min={time_min}, max={time_max}."
        )

    scaled = ((raw - time_min) / time_span).astype(np.float32)

    _finite_or_fail("normalized time", scaled)

    scaled_unique = (
        (unique_time - time_min) / time_span
    ).astype(np.float64)

    time_map = {
        np.format_float_positional(float(t), trim="-"): float(ts)
        for t, ts in zip(unique_time, scaled_unique)
    }

    metadata = {
        "time_scaling_method": "numeric_linear_minmax",
        "time_original_min": time_min,
        "time_original_max": time_max,
        "time_original_span": float(time_span),
        "time_original_values": unique_time.astype(float).tolist(),
        "time_scaled_values": scaled_unique.astype(float).tolist(),
        "time_map": time_map,
    }

    return scaled, metadata


def prepare_tc_inputs(
    adata,
    gene_key="X_pca",
    spatial_key="X_spatial_input",
    time_key="time_input",
    out_gene_key="X_gene_tc",
    out_spatial_key="X_spatial_tc",
    out_time_key="time_tc",
    n_gene_components=40,
    eps=1e-6,
):
    """
    Prepare numerical inputs for ChronoVCR.

    Transcriptomic representation
    -----------------------------
    The first `n_gene_components` principal components are retained.
    Each PC is centered by its own mean, after which the entire selected
    PCA matrix is divided by one common RMS scalar. This preserves the
    relative variance hierarchy among principal components.

    Spatial representation
    ----------------------
    Spatial coordinates are centered and divided by one common isotropic
    scalar. Angles and aspect ratios are therefore preserved.

    Time representation
    -------------------
    `adata.obs[time_key]` must contain numeric biological or experimental
    time. Time is normalized linearly:

        t_scaled = (t - t_min) / (t_max - t_min)

    Unequal sampling intervals therefore remain unequal.
    """
    if gene_key not in adata.obsm:
        raise KeyError(f"adata.obsm['{gene_key}'] not found")

    if spatial_key not in adata.obsm:
        raise KeyError(f"adata.obsm['{spatial_key}'] not found")

    if time_key not in adata.obs:
        raise KeyError(f"adata.obs['{time_key}'] not found")

    gene_all = np.asarray(
        adata.obsm[gene_key],
        dtype=np.float32,
    )

    spatial = np.asarray(
        adata.obsm[spatial_key],
        dtype=np.float32,
    )

    time_raw = np.asarray(
        adata.obs[time_key]
    )

    if gene_all.ndim != 2:
        raise ValueError(
            f"{gene_key} must be a 2D matrix, got {gene_all.shape}."
        )

    if spatial.ndim != 2:
        raise ValueError(
            f"{spatial_key} must be a 2D matrix, got {spatial.shape}."
        )

    if (
        gene_all.shape[0] != spatial.shape[0]
        or gene_all.shape[0] != len(time_raw)
    ):
        raise ValueError(
            "Gene, spatial and time inputs contain different "
            "numbers of observations."
        )

    if gene_all.shape[1] < n_gene_components:
        raise ValueError(
            f"{gene_key} contains {gene_all.shape[1]} dimensions, "
            f"but {n_gene_components} are required."
        )

    gene = gene_all[:, :n_gene_components].copy()

    _finite_or_fail(gene_key, gene)
    _finite_or_fail(spatial_key, spatial)

    # Transcriptomic scaling:
    # per-PC centering followed by one global scalar.
    gene_center = gene.mean(axis=0)
    gene_centered = gene - gene_center

    gene_scale = float(
        np.sqrt(
            np.mean(
                gene_centered.astype(np.float64) ** 2
            )
        )
    )

    if not np.isfinite(gene_scale) or gene_scale < eps:
        gene_scale = 1.0

    gene_scaled = (
        gene_centered / gene_scale
    ).astype(np.float32)

    _finite_or_fail(
        out_gene_key,
        gene_scaled,
    )

    # Spatial scaling:
    # one scalar shared by both spatial axes.
    spatial_center = spatial.mean(axis=0)
    spatial_centered = spatial - spatial_center

    spatial_scale = float(
        np.sqrt(
            np.mean(
                spatial_centered.astype(np.float64) ** 2
            )
        )
    )

    if not np.isfinite(spatial_scale) or spatial_scale < eps:
        spatial_scale = 1.0

    spatial_scaled = (
        spatial_centered / spatial_scale
    ).astype(np.float32)

    _finite_or_fail(
        out_spatial_key,
        spatial_scaled,
    )

    # Real numeric time:
    # preserve actual sampling intervals.
    time_scaled, time_metadata = _normalize_numeric_time(
        time_raw,
        name=time_key,
        eps=eps,
    )

    adata.obsm[out_gene_key] = gene_scaled
    adata.obsm[out_spatial_key] = spatial_scaled
    adata.obs[out_time_key] = time_scaled

    raw_pc_std = gene.std(axis=0)
    scaled_pc_std = gene_scaled.std(axis=0)
    raw_pc_var = gene.var(axis=0)

    adata.uns["tc_scaler"] = {
        "source_gene_key": gene_key,
        "source_spatial_key": spatial_key,
        "source_time_key": time_key,

        "n_gene_components": int(n_gene_components),
        "gene_component_range": f"PC1-PC{n_gene_components}",

        "gene_scaling_method": "per_PC_center_plus_global_scalar",
        "gene_center": gene_center.astype(float).tolist(),
        "gene_global_scale": float(gene_scale),

        "gene_raw_pc_std": raw_pc_std.astype(float).tolist(),
        "gene_scaled_pc_std": scaled_pc_std.astype(float).tolist(),
        "gene_raw_pc_variance": raw_pc_var.astype(float).tolist(),

        "spatial_scaling_method": "isotropic_global_scalar",
        "spatial_center": spatial_center.astype(float).tolist(),
        "spatial_scale": float(spatial_scale),

        **time_metadata,
    }

    return adata


def inverse_spatial(adata, x_scaled):
    """Transform scaled spatial coordinates back to original coordinates."""
    scaler = adata.uns["tc_scaler"]

    center = np.asarray(
        scaler["spatial_center"],
        dtype=np.float32,
    )

    scale = float(
        scaler["spatial_scale"]
    )

    return (
        np.asarray(x_scaled, dtype=np.float32)
        * scale
        + center
    )


def inverse_gene_pca(adata, q_scaled):
    """
    Transform scaled ChronoVCR transcriptomic states back to the original
    selected PCA-score scale.

    This reconstructs PCA scores, not the original gene-expression matrix.
    """
    scaler = adata.uns["tc_scaler"]

    center = np.asarray(
        scaler["gene_center"],
        dtype=np.float32,
    )

    scale = float(
        scaler["gene_global_scale"]
    )

    return (
        np.asarray(q_scaled, dtype=np.float32)
        * scale
        + center
    )


def inverse_time(adata, time_scaled):
    """Transform normalized time back to the original time units."""
    scaler = adata.uns["tc_scaler"]

    time_min = float(
        scaler["time_original_min"]
    )

    time_span = float(
        scaler["time_original_span"]
    )

    return (
        np.asarray(time_scaled, dtype=np.float64)
        * time_span
        + time_min
    )


def print_input_qc(
    adata,
    gene_key="X_gene_tc",
    spatial_key="X_spatial_tc",
    time_key="time_tc",
):
    """Print numerical QC for final ChronoVCR inputs."""
    gene = np.asarray(
        adata.obsm[gene_key],
        dtype=np.float32,
    )

    spatial = np.asarray(
        adata.obsm[spatial_key],
        dtype=np.float32,
    )

    time = np.asarray(
        adata.obs[time_key],
        dtype=np.float64,
    )

    print("=== ChronoVCR input QC ===")
    print("n_obs:", adata.n_obs)

    print("gene shape:", gene.shape)
    print(
        "gene global mean/std:",
        float(gene.mean()),
        float(gene.std()),
    )
    print(
        "gene NaN count:",
        int(np.isnan(gene).sum()),
    )
    print(
        "gene Inf count:",
        int(np.isinf(gene).sum()),
    )

    gene_pc_std = gene.std(axis=0)
    gene_pc_var = gene.var(axis=0)

    print(
        "gene PC std first 10:",
        gene_pc_std[:10],
    )
    print(
        "gene PC std last 10:",
        gene_pc_std[-10:],
    )
    print(
        "gene PC std min/max:",
        float(gene_pc_std.min()),
        float(gene_pc_std.max()),
    )
    print(
        "zero-variance PCs:",
        int(np.sum(gene_pc_std < 1e-8)),
    )
    print(
        "total selected-PC variance:",
        float(gene_pc_var.sum()),
    )

    print("spatial shape:", spatial.shape)
    print(
        "spatial mean/std:",
        spatial.mean(axis=0),
        spatial.std(axis=0),
    )
    print(
        "spatial NaN count:",
        int(np.isnan(spatial).sum()),
    )
    print(
        "spatial Inf count:",
        int(np.isinf(spatial).sum()),
    )

    unique_time = np.unique(time)

    print(
        "time points:",
        unique_time,
    )

    print("=== QC by ordered section/time ===")

    for t in unique_time:
        idx = time == t

        print(
            f"time={t:.6f} "
            f"n={int(idx.sum())} "
            f"spa_mean={spatial[idx].mean(axis=0)} "
            f"gene_abs_mean={np.abs(gene[idx]).mean():.4f} "
            f"gene_std={gene[idx].std():.4f}"
        )

    if "tc_scaler" not in adata.uns:
        return

    scaler = adata.uns["tc_scaler"]

    print("=== TC scaling metadata ===")
    print(
        "source gene key:",
        scaler.get("source_gene_key"),
    )
    print(
        "n gene components:",
        scaler.get("n_gene_components"),
    )
    print(
        "gene scaling:",
        scaler.get("gene_scaling_method"),
    )
    print(
        "gene global scale:",
        scaler.get("gene_global_scale"),
    )
    print(
        "spatial scaling:",
        scaler.get("spatial_scaling_method"),
    )
    print(
        "spatial scale:",
        scaler.get("spatial_scale"),
    )

    print(
        "time scaling:",
        scaler.get("time_scaling_method"),
    )
    print(
        "original time values:",
        scaler.get("time_original_values"),
    )
    print(
        "normalized time values:",
        scaler.get("time_scaled_values"),
    )
    print(
        "time map:",
        scaler.get("time_map"),
    )
