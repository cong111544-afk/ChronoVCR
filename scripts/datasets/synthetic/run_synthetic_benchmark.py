from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch

from chronovcr.training import TCConfig, train_tc_stvcr


OUTPUT_ROOT = Path(
    "tc_results/synthetic_ground_truth_v2_irregular_isolation_ablation"
)

DATA_SEED = 20260812

MODEL_SEEDS = (
    701,
    702,
    703,
)

N_TRAIN_PARTICLES = 1600
N_TEST_PARTICLES = 400
N_OBS_PER_TIME = 900

N_TIMEPOINTS = 8

TIME_GRID_MODE = "irregular"

IRREGULAR_TIMES = np.array(
    [
        0.00,
        0.04,
        0.11,
        0.23,
        0.40,
        0.61,
        0.79,
        1.00,
    ],
    dtype=np.float64,
)

SPATIAL_DIM = 2
GENE_DIM = 40

SPATIAL_NOISE = 0.10
GENE_NOISE = 0.08

N_EPOCHS = 100
TAIL_EPOCHS = 20

LAMBDA_TC = 5.0

NUM_SAMPLES = 48
TC_SAMPLES = 24
TC_PAIRS_PER_EPOCH = 2

TC_WARMUP = 5
TC_RAMP = 10

DEVICE = torch.device("cpu")


GENE_DECAY = np.linspace(
    0.18,
    0.52,
    GENE_DIM,
    dtype=np.float64,
)

GENE_PHASE = np.linspace(
    0.0,
    2.0 * np.pi,
    GENE_DIM,
    endpoint=False,
    dtype=np.float64,
)


@dataclass(frozen=True)
class Variant:
    name: str
    reg_type: str
    lambda_tc: float
    tc_mode: str = "both"


VARIANTS = (
    Variant(
        name="baseline",
        reg_type="none",
        lambda_tc=0.0,
        tc_mode="both",
    ),
    Variant(
        name="tc",
        reg_type="trajectory",
        lambda_tc=LAMBDA_TC,
        tc_mode="both",
    ),
    Variant(
        name="spatial_tc",
        reg_type="trajectory",
        lambda_tc=LAMBDA_TC,
        tc_mode="spatial",
    ),
    Variant(
        name="isolated_spatial_tc",
        reg_type="isolated_spatial",
        lambda_tc=LAMBDA_TC,
        tc_mode="spatial",
    ),
)

@dataclass
class Scaler:
    spatial_center: np.ndarray
    spatial_scale: float
    gene_center: np.ndarray
    gene_scale: float


def ground_truth_velocity(
    t: float,
    state: np.ndarray,
) -> np.ndarray:
    state = np.asarray(
        state,
        dtype=np.float64,
    )

    velocity = np.zeros_like(
        state
    )

    x = state[:, 0]
    y = state[:, 1]
    q = state[:, 2:]

    velocity[:, 0] = (
        0.38
        - 0.34 * y
        + 0.20 * np.sin(
            2.0 * np.pi * t
        )
        + 0.055 * q[:, 0]
        - 0.025 * q[:, 2]
    )

    velocity[:, 1] = (
        0.08
        + 0.30 * x
        + 0.18 * np.cos(
            2.0 * np.pi * t
        )
        - 0.045 * q[:, 1]
        + 0.020 * q[:, 3]
    )

    dq = (
        -GENE_DECAY[None, :]
        * q
    )

    dq[:, 1:] += (
        0.060
        * q[:, :-1]
    )

    dq[:, :-1] += (
        0.025
        * q[:, 1:]
    )

    forcing = (
        0.075
        * np.sin(
            2.0 * np.pi * t
            + GENE_PHASE
        )
    )

    dq += forcing[None, :]

    dq[:, 0] += (
        0.12 * x
        - 0.04 * y
    )

    dq[:, 1] += (
        -0.10 * y
        + 0.03 * x
    )

    dq[:, 2] += (
        0.07 * x
        + 0.04 * y
    )

    dq[:, 3] += (
        -0.06 * x
        + 0.08 * y
    )

    dq[:, 4] += (
        0.035 * x * y
    )

    dq[:, 5] += (
        0.040
        * np.sin(
            np.pi * t
        )
        * x
    )

    velocity[:, 2:] = dq

    return velocity


def rk4_truth(
    initial_state: np.ndarray,
    t0: float,
    t1: float,
    max_step: float = 0.005,
) -> np.ndarray:
    state = np.asarray(
        initial_state,
        dtype=np.float64,
    ).copy()

    interval = float(
        t1 - t0
    )

    n_steps = max(
        1,
        int(
            np.ceil(
                abs(interval)
                / max_step
            )
        ),
    )

    step = interval / n_steps
    t = float(t0)

    for _ in range(n_steps):
        k1 = ground_truth_velocity(
            t,
            state,
        )

        k2 = ground_truth_velocity(
            t + 0.5 * step,
            state + 0.5 * step * k1,
        )

        k3 = ground_truth_velocity(
            t + 0.5 * step,
            state + 0.5 * step * k2,
        )

        k4 = ground_truth_velocity(
            t + step,
            state + step * k3,
        )

        state += (
            step
            * (
                k1
                + 2.0 * k2
                + 2.0 * k3
                + k4
            )
            / 6.0
        )

        t += step

    return state


def initial_states(
    n_particles: int,
    rng: np.random.Generator,
) -> np.ndarray:
    population = rng.integers(
        0,
        3,
        size=n_particles,
    )

    spatial_centres = np.asarray(
        [
            [-0.75, -0.30],
            [0.20, 0.60],
            [0.70, -0.10],
        ],
        dtype=np.float64,
    )

    spatial = (
        spatial_centres[
            population
        ]
        + rng.normal(
            0.0,
            0.23,
            size=(
                n_particles,
                SPATIAL_DIM,
            ),
        )
    )

    phase = np.linspace(
        0.0,
        2.0 * np.pi,
        GENE_DIM,
        endpoint=False,
    )

    gene_centres = np.stack(
        [
            0.40
            * np.sin(
                phase
            ),
            0.40
            * np.cos(
                phase + 0.35
            ),
            0.35
            * np.sin(
                2.0 * phase + 0.80
            ),
        ],
        axis=0,
    )

    gene = (
        gene_centres[
            population
        ]
        + rng.normal(
            0.0,
            0.32,
            size=(
                n_particles,
                GENE_DIM,
            ),
        )
    )

    return np.concatenate(
        (
            spatial,
            gene,
        ),
        axis=1,
    )


def simulate(
    initial_state: np.ndarray,
    times: np.ndarray,
) -> np.ndarray:
    trajectory = np.zeros(
        (
            initial_state.shape[0],
            len(times),
            initial_state.shape[1],
        ),
        dtype=np.float64,
    )

    trajectory[:, 0, :] = (
        initial_state
    )

    current = initial_state.copy()

    for i in range(
        len(times) - 1
    ):
        current = rk4_truth(
            current,
            times[i],
            times[i + 1],
        )

        trajectory[
            :,
            i + 1,
            :
        ] = current

    return trajectory


def make_observations(
    trajectory: np.ndarray,
    times: np.ndarray,
    rng: np.random.Generator,
):
    spatial_blocks = []
    gene_blocks = []
    time_blocks = []
    source_blocks = []

    n_particles = (
        trajectory.shape[0]
    )

    for time_index, t in enumerate(
        times
    ):
        selected = rng.choice(
            n_particles,
            size=N_OBS_PER_TIME,
            replace=False,
        )

        state = trajectory[
            selected,
            time_index,
            :
        ]

        spatial = (
            state[
                :,
                :SPATIAL_DIM
            ]
            + rng.normal(
                0.0,
                SPATIAL_NOISE,
                size=(
                    N_OBS_PER_TIME,
                    SPATIAL_DIM,
                ),
            )
        )

        gene = (
            state[
                :,
                SPATIAL_DIM:
            ]
            + rng.normal(
                0.0,
                GENE_NOISE,
                size=(
                    N_OBS_PER_TIME,
                    GENE_DIM,
                ),
            )
        )

        spatial_blocks.append(
            spatial
        )

        gene_blocks.append(
            gene
        )

        time_blocks.append(
            np.full(
                N_OBS_PER_TIME,
                t,
                dtype=np.float64,
            )
        )

        source_blocks.append(
            selected
        )

    return {
        "spatial":
            np.concatenate(
                spatial_blocks,
                axis=0,
            ),

        "gene":
            np.concatenate(
                gene_blocks,
                axis=0,
            ),

        "time":
            np.concatenate(
                time_blocks
            ),

        "source":
            np.concatenate(
                source_blocks
            ),
    }


def fit_scaler(
    observations,
) -> Scaler:
    spatial = observations[
        "spatial"
    ]

    gene = observations[
        "gene"
    ]

    spatial_center = spatial.mean(
        axis=0
    )

    spatial_centered = (
        spatial
        - spatial_center
    )

    spatial_scale = float(
        np.sqrt(
            np.mean(
                spatial_centered ** 2
            )
        )
    )

    gene_center = gene.mean(
        axis=0
    )

    gene_centered = (
        gene
        - gene_center
    )

    gene_scale = float(
        np.sqrt(
            np.mean(
                gene_centered ** 2
            )
        )
    )

    return Scaler(
        spatial_center=
            spatial_center,

        spatial_scale=
            spatial_scale,

        gene_center=
            gene_center,

        gene_scale=
            gene_scale,
    )


def scale_state(
    state: np.ndarray,
    scaler: Scaler,
) -> np.ndarray:
    output = np.asarray(
        state,
        dtype=np.float64,
    ).copy()

    output[
        ...,
        :SPATIAL_DIM
    ] = (
        output[
            ...,
            :SPATIAL_DIM
        ]
        - scaler.spatial_center
    ) / scaler.spatial_scale

    output[
        ...,
        SPATIAL_DIM:
    ] = (
        output[
            ...,
            SPATIAL_DIM:
        ]
        - scaler.gene_center
    ) / scaler.gene_scale

    return output


def scale_velocity(
    velocity: np.ndarray,
    scaler: Scaler,
) -> np.ndarray:
    output = np.asarray(
        velocity,
        dtype=np.float64,
    ).copy()

    output[
        ...,
        :SPATIAL_DIM
    ] /= scaler.spatial_scale

    output[
        ...,
        SPATIAL_DIM:
    ] /= scaler.gene_scale

    return output


def build_anndata(
    observations,
    scaler,
):
    spatial = (
        observations[
            "spatial"
        ]
        - scaler.spatial_center
    ) / scaler.spatial_scale

    gene = (
        observations[
            "gene"
        ]
        - scaler.gene_center
    ) / scaler.gene_scale

    obs = pd.DataFrame(
        {
            "time_tc":
                observations[
                    "time"
                ].astype(
                    np.float32
                ),

            "source_particle":
                observations[
                    "source"
                ].astype(
                    np.int32
                ),
        }
    )

    obs.index = [
        f"obs_{i:06d}"
        for i in range(
            len(obs)
        )
    ]

    adata = ad.AnnData(
        X=np.zeros(
            (
                len(obs),
                1,
            ),
            dtype=np.float32,
        ),
        obs=obs,
    )

    adata.obsm[
        "X_spatial_tc"
    ] = spatial.astype(
        np.float32
    )

    adata.obsm[
        "X_gene_tc"
    ] = gene.astype(
        np.float32
    )

    return adata


def generate_dataset():
    rng = np.random.default_rng(
        DATA_SEED
    )

    if TIME_GRID_MODE == "regular":
        times = np.linspace(
            0.0,
            1.0,
            N_TIMEPOINTS,
            dtype=np.float64,
        )

    elif TIME_GRID_MODE == "irregular":
        times = IRREGULAR_TIMES.copy()

    else:
        raise ValueError(
            "TIME_GRID_MODE must be 'regular' or 'irregular'."
        )

    if times.shape != (N_TIMEPOINTS,):
        raise ValueError(
            "Time grid length does not match N_TIMEPOINTS."
        )

    if not np.all(np.diff(times) > 0.0):
        raise ValueError(
            "Time grid must be strictly increasing."
        )

    if not np.isclose(times[0], 0.0):
        raise ValueError(
            "Synthetic time grid must start at 0."
        )

    if not np.isclose(times[-1], 1.0):
        raise ValueError(
            "Synthetic time grid must end at 1."
        )

    train_initial = initial_states(
        N_TRAIN_PARTICLES,
        rng,
    )

    test_initial = initial_states(
        N_TEST_PARTICLES,
        rng,
    )

    train_truth_raw = simulate(
        train_initial,
        times,
    )

    test_truth_raw = simulate(
        test_initial,
        times,
    )

    observations = make_observations(
        train_truth_raw,
        times,
        rng,
    )

    scaler = fit_scaler(
        observations
    )

    adata = build_anndata(
        observations,
        scaler,
    )

    test_truth_scaled = scale_state(
        test_truth_raw,
        scaler,
    )

    return (
        adata,
        times,
        train_truth_raw,
        test_truth_raw,
        test_truth_scaled,
        scaler,
    )


def make_config(
    seed: int,
    variant: Variant,
):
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

        use_growth=False,
        use_alignment=False,

        lambda_tc=
            variant.lambda_tc,

        reg_type=
            variant.reg_type,

        tc_mode=variant.tc_mode,
        tc_samples=
            TC_SAMPLES,

        tc_pairs_per_epoch=
            TC_PAIRS_PER_EPOCH,

        tc_warmup_epochs=
            TC_WARMUP,

        tc_ramp_epochs=
            TC_RAMP,

        ode_method="dopri5",
        rtol=1e-3,
        atol=1e-5,

        grad_clip=5.0,

        cpu_threads=2,
        seed=seed,

        save_every=0,
        print_every=10,

        gene_key="X_gene_tc",
        spatial_key=
            "X_spatial_tc",
        time_key="time_tc",
    )


@torch.no_grad()
def predicted_velocity(
    model,
    t: float,
    state: torch.Tensor,
):
    time_tensor = torch.as_tensor(
        t,
        dtype=state.dtype,
        device=state.device,
    )

    log_weight = torch.zeros(
        (
            state.shape[0],
            1,
        ),
        dtype=state.dtype,
        device=state.device,
    )

    velocity, _ = model(
        time_tensor,
        (
            state,
            log_weight,
        ),
    )

    return velocity


@torch.no_grad()
def integrate_model(
    model,
    initial_state,
    t0,
    t1,
    max_step=0.01,
):
    state = initial_state.clone()

    interval = float(
        t1 - t0
    )

    n_steps = max(
        1,
        int(
            np.ceil(
                abs(interval)
                / max_step
            )
        ),
    )

    step = interval / n_steps
    t = float(t0)

    for _ in range(n_steps):
        k1 = predicted_velocity(
            model,
            t,
            state,
        )

        k2 = predicted_velocity(
            model,
            t + 0.5 * step,
            state + 0.5 * step * k1,
        )

        k3 = predicted_velocity(
            model,
            t + 0.5 * step,
            state + 0.5 * step * k2,
        )

        k4 = predicted_velocity(
            model,
            t + step,
            state + step * k3,
        )

        state = (
            state
            + step
            * (
                k1
                + 2.0 * k2
                + 2.0 * k3
                + k4
            )
            / 6.0
        )

        t += step

    return state


def rmse(
    prediction,
    truth,
):
    return float(
        np.sqrt(
            np.mean(
                (
                    prediction
                    - truth
                ) ** 2
            )
        )
    )


def cosine_mean(
    prediction,
    truth,
):
    numerator = np.sum(
        prediction * truth,
        axis=-1,
    )

    denominator = (
        np.linalg.norm(
            prediction,
            axis=-1,
        )
        *
        np.linalg.norm(
            truth,
            axis=-1,
        )
    )

    valid = denominator > 1e-12

    return float(
        np.mean(
            numerator[valid]
            /
            denominator[valid]
        )
    )


def evaluate_velocity(
    model,
    times,
    test_truth_raw,
    test_truth_scaled,
    scaler,
):
    predicted = []
    truth = []

    model.eval()

    for time_index, t in enumerate(
        times
    ):
        state = torch.as_tensor(
            test_truth_scaled[
                :,
                time_index,
                :
            ],
            dtype=torch.float32,
            device=DEVICE,
        )

        velocity_pred = (
            predicted_velocity(
                model,
                float(t),
                state,
            )
            .cpu()
            .numpy()
        )

        velocity_raw = (
            ground_truth_velocity(
                float(t),
                test_truth_raw[
                    :,
                    time_index,
                    :
                ],
            )
        )

        velocity_true = scale_velocity(
            velocity_raw,
            scaler,
        )

        predicted.append(
            velocity_pred
        )

        truth.append(
            velocity_true
        )

    predicted = np.concatenate(
        predicted,
        axis=0,
    )

    truth = np.concatenate(
        truth,
        axis=0,
    )

    return {
        "spatial_velocity_rmse":
            rmse(
                predicted[
                    :,
                    :SPATIAL_DIM
                ],
                truth[
                    :,
                    :SPATIAL_DIM
                ],
            ),

        "gene_velocity_rmse":
            rmse(
                predicted[
                    :,
                    SPATIAL_DIM:
                ],
                truth[
                    :,
                    SPATIAL_DIM:
                ],
            ),

        "state_velocity_rmse":
            rmse(
                predicted,
                truth,
            ),

        "spatial_velocity_cosine":
            cosine_mean(
                predicted[
                    :,
                    :SPATIAL_DIM
                ],
                truth[
                    :,
                    :SPATIAL_DIM
                ],
            ),

        "state_velocity_cosine":
            cosine_mean(
                predicted,
                truth,
            ),
    }


def evaluate_trajectory(
    model,
    times,
    test_truth_scaled,
):
    initial_state = torch.as_tensor(
        test_truth_scaled[
            :,
            0,
            :
        ],
        dtype=torch.float32,
        device=DEVICE,
    )

    predicted = [
        initial_state
        .cpu()
        .numpy()
    ]

    current = initial_state

    model.eval()

    for i in range(
        len(times) - 1
    ):
        current = integrate_model(
            model,
            current,
            float(
                times[i]
            ),
            float(
                times[i + 1]
            ),
        )

        predicted.append(
            current
            .cpu()
            .numpy()
        )

    predicted = np.stack(
        predicted,
        axis=1,
    )

    pred_eval = predicted[
        :,
        1:,
        :
    ]

    truth_eval = (
        test_truth_scaled[
            :,
            1:,
            :
        ]
    )

    endpoint_pred = (
        predicted[
            :,
            -1,
            :
        ]
    )

    endpoint_true = (
        test_truth_scaled[
            :,
            -1,
            :
        ]
    )

    return {
        "spatial_trajectory_rmse":
            rmse(
                pred_eval[
                    :,
                    :,
                    :SPATIAL_DIM
                ],
                truth_eval[
                    :,
                    :,
                    :SPATIAL_DIM
                ],
            ),

        "gene_trajectory_rmse":
            rmse(
                pred_eval[
                    :,
                    :,
                    SPATIAL_DIM:
                ],
                truth_eval[
                    :,
                    :,
                    SPATIAL_DIM:
                ],
            ),

        "state_trajectory_rmse":
            rmse(
                pred_eval,
                truth_eval,
            ),

        "endpoint_spatial_rmse":
            rmse(
                endpoint_pred[
                    :,
                    :SPATIAL_DIM
                ],
                endpoint_true[
                    :,
                    :SPATIAL_DIM
                ],
            ),

        "endpoint_gene_rmse":
            rmse(
                endpoint_pred[
                    :,
                    SPATIAL_DIM:
                ],
                endpoint_true[
                    :,
                    SPATIAL_DIM:
                ],
            ),

        "endpoint_state_rmse":
            rmse(
                endpoint_pred,
                endpoint_true,
            ),
    }


def summarize_training(
    history,
):
    tail = history.tail(
        min(
            TAIL_EPOCHS,
            len(history),
        )
    )

    return {
        "match_mean":
            float(
                tail[
                    "loss_match"
                ].mean()
            ),

        "wfr_mean":
            float(
                tail[
                    "loss_wfr"
                ].mean()
            ),

        "tc_base_ratio_mean":
            float(
                tail[
                    "tc_fraction_of_base"
                ].mean()
            ),

        "grad_norm_mean":
            float(
                tail[
                    "grad_norm"
                ].mean()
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
    }


def run_one(
    adata,
    times,
    test_truth_raw,
    test_truth_scaled,
    scaler,
    seed,
    variant,
):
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
    print(
        f"seed={seed} "
        f"model={variant.name}"
    )

    config = make_config(
        seed,
        variant,
    )

    start = time.perf_counter()

    model, rigid, history = (
        train_tc_stvcr(
            adata=adata.copy(),
            output_dir=run_dir,
            config=config,
            device=DEVICE,
        )
    )

    wall_seconds = (
        time.perf_counter()
        - start
    )

    result = {
        "seed":
            seed,

        "model":
            variant.name,

        **summarize_training(
            history
        ),

        **evaluate_velocity(
            model,
            times,
            test_truth_raw,
            test_truth_scaled,
            scaler,
        ),

        **evaluate_trajectory(
            model,
            times,
            test_truth_scaled,
        ),

        "wall_seconds":
            wall_seconds,
    }

    print(
        f"match="
        f"{result['match_mean']:.4f} "
        f"spa_vel_rmse="
        f"{result['spatial_velocity_rmse']:.5f} "
        f"spa_cos="
        f"{result['spatial_velocity_cosine']:.5f} "
        f"spa_traj_rmse="
        f"{result['spatial_trajectory_rmse']:.5f}"
    )

    del model
    del rigid
    del history

    gc.collect()

    return result


def aggregate(
    runs,
):
    metrics = [
        "match_mean",
        "wfr_mean",

        "spatial_velocity_rmse",
        "gene_velocity_rmse",
        "state_velocity_rmse",

        "spatial_velocity_cosine",
        "state_velocity_cosine",

        "spatial_trajectory_rmse",
        "gene_trajectory_rmse",
        "state_trajectory_rmse",

        "endpoint_spatial_rmse",
        "endpoint_gene_rmse",
        "endpoint_state_rmse",

        "tc_base_ratio_mean",
        "epoch_seconds_median",
        "peak_rss_mb",
    ]

    rows = []

    for model_name in (
        "baseline",
        "tc",
    ):
        group = runs.loc[
            runs["model"]
            == model_name
        ]

        row = {
            "model":
                model_name,

            "n_seeds":
                len(group),
        }

        for metric in metrics:
            row[
                f"{metric}_mean"
            ] = float(
                group[
                    metric
                ].mean()
            )

            row[
                f"{metric}_sd"
            ] = float(
                group[
                    metric
                ].std(
                    ddof=1
                )
            )

        rows.append(
            row
        )

    summary = pd.DataFrame(
        rows
    )

    baseline = summary.loc[
        summary["model"]
        == "baseline"
    ].iloc[0]

    error_metrics = (
        "spatial_velocity_rmse",
        "gene_velocity_rmse",
        "state_velocity_rmse",
        "spatial_trajectory_rmse",
        "gene_trajectory_rmse",
        "state_trajectory_rmse",
        "endpoint_spatial_rmse",
        "endpoint_gene_rmse",
        "endpoint_state_rmse",
    )

    tc_index = (
        summary["model"]
        == "tc"
    )

    for metric in error_metrics:
        baseline_value = float(
            baseline[
                f"{metric}_mean"
            ]
        )

        column = (
            f"{metric}_reduction_"
            f"vs_baseline_pct"
        )

        summary[column] = 0.0

        summary.loc[
            tc_index,
            column,
        ] = (
            1.0
            -
            summary.loc[
                tc_index,
                f"{metric}_mean"
            ]
            /
            baseline_value
        ) * 100.0

    baseline_spatial_cosine = float(
        baseline[
            "spatial_velocity_cosine_mean"
        ]
    )

    summary[
        "spatial_velocity_cosine_gain"
    ] = 0.0

    summary.loc[
        tc_index,
        "spatial_velocity_cosine_gain",
    ] = (
        summary.loc[
            tc_index,
            "spatial_velocity_cosine_mean",
        ]
        -
        baseline_spatial_cosine
    )

    baseline_match = float(
        baseline[
            "match_mean_mean"
        ]
    )

    summary[
        "match_change_vs_baseline_pct"
    ] = 0.0

    summary.loc[
        tc_index,
        "match_change_vs_baseline_pct",
    ] = (
        (
            summary.loc[
                tc_index,
                "match_mean_mean",
            ]
            -
            baseline_match
        )
        /
        baseline_match
        *
        100.0
    )

    return summary


def save_dataset(
    adata,
    times,
    train_truth_raw,
    test_truth_raw,
    test_truth_scaled,
    scaler,
):
    data_dir = (
        OUTPUT_ROOT
        / "data"
    )

    data_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    adata.write_h5ad(
        data_dir
        / "synthetic_v2_train.h5ad"
    )

    np.savez_compressed(
        data_dir
        / "synthetic_v2_truth.npz",

        times=times,

        train_truth_raw=
            train_truth_raw.astype(
                np.float32
            ),

        test_truth_raw=
            test_truth_raw.astype(
                np.float32
            ),

        test_truth_scaled=
            test_truth_scaled.astype(
                np.float32
            ),
    )

    metadata = {
        "data_seed":
            DATA_SEED,

        "n_train_particles":
            N_TRAIN_PARTICLES,

        "n_test_particles":
            N_TEST_PARTICLES,

        "n_observations_per_time":
            N_OBS_PER_TIME,

        "n_timepoints":
            N_TIMEPOINTS,

        "spatial_dim":
            SPATIAL_DIM,

        "gene_dim":
            GENE_DIM,

        "spatial_noise":
            SPATIAL_NOISE,

        "gene_noise":
            GENE_NOISE,

        "spatial_scale":
            scaler.spatial_scale,

        "gene_scale":
            scaler.gene_scale,
    }

    with open(
        data_dir
        / "metadata.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            metadata,
            handle,
            indent=2,
        )


def main():
    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "ChronoVCR synthetic ground-truth benchmark V2"
    )

    print(
        "State dimension:",
        SPATIAL_DIM + GENE_DIM
    )

    print(
        "Model seeds:",
        MODEL_SEEDS
    )

    print(
        "lambda_TC:",
        LAMBDA_TC
    )

    (
        adata,
        times,
        train_truth_raw,
        test_truth_raw,
        test_truth_scaled,
        scaler,
    ) = generate_dataset()

    save_dataset(
        adata,
        times,
        train_truth_raw,
        test_truth_raw,
        test_truth_scaled,
        scaler,
    )

    print(
        "Training observations:",
        adata.n_obs
    )

    records = []

    for seed in MODEL_SEEDS:
        for variant in VARIANTS:
            records.append(
                run_one(
                    adata,
                    times,
                    test_truth_raw,
                    test_truth_scaled,
                    scaler,
                    seed,
                    variant,
                )
            )

    runs = pd.DataFrame(
        records
    )

    runs_file = (
        OUTPUT_ROOT
        / "synthetic_v2_runs.csv"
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
        / "synthetic_v2_summary.csv"
    )

    summary.to_csv(
        summary_file,
        index=False,
    )

    print()
    print("=" * 100)
    print(
        "SYNTHETIC V2 SUMMARY"
    )
    print("=" * 100)

    columns = [
        "model",

        "match_mean_mean",

        "spatial_velocity_rmse_mean",
        "spatial_velocity_rmse_reduction_vs_baseline_pct",

        "spatial_velocity_cosine_mean",
        "spatial_velocity_cosine_gain",

        "spatial_trajectory_rmse_mean",
        "spatial_trajectory_rmse_reduction_vs_baseline_pct",

        "endpoint_spatial_rmse_mean",
        "endpoint_spatial_rmse_reduction_vs_baseline_pct",

        "gene_trajectory_rmse_mean",
        "gene_trajectory_rmse_reduction_vs_baseline_pct",

        "match_change_vs_baseline_pct",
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

    print()
    print(
        "Runs:",
        runs_file
    )

    print(
        "Summary:",
        summary_file
    )


if __name__ == "__main__":
    main()
