from __future__ import annotations

import copy
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import ot
import pandas as pd
import torch
import torch.nn as nn
from torchdiffeq import odeint

from .model import (
    RigidTransformation2D,
    RigidTransformation3D,
    TCDynamicModel,
)
from .preprocessing import inverse_spatial
from .regularizers import (
    block_isolated_spatial_loss,
    material_acceleration_loss,
    naive_random_velocity_loss,
    trajectory_consistency_loss,
)



@dataclass
class TCConfig:
    # Optimisation
    learning_rate: float = 1e-3
    learning_rate_rigid: float = 1e-4
    weight_decay: float = 1e-5

    # Training
    n_epochs: int = 100
    num_samples: int = 48

    # Neural vector field
    hidden_dim: int = 64
    n_hidden: int = 4
    activation: str = "silu"

    # stVCR objective
    lambda_match: float = 1.0

    alpha_exp: float = 0.02
    alpha_gro: float = 0.0002

    kappa_exp: float = 0.02
    kappa_gro: float = 0.1

    use_growth: bool = True
    use_alignment: bool = True

    # Trajectory consistency
    lambda_tc: float = 5.0

    reg_type: str = "trajectory"
    tc_mode: str = "both"

    tc_samples: int = 24
    tc_pairs_per_epoch: int = 2

    tc_warmup_epochs: int = 5
    tc_ramp_epochs: int = 10

    # ODE integration
    ode_method: str = "dopri5"
    rtol: float = 1e-3
    atol: float = 1e-5

    rk4_step_size: float = 0.1

    # Numerical and runtime control
    grad_clip: float = 5.0

    cpu_threads: int = 2
    seed: int = 42

    save_every: int = 0
    print_every: int = 10

    # Processed AnnData fields
    gene_key: str = "X_gene_tc"
    spatial_key: str = "X_spatial_tc"
    time_key: str = "time_tc"


def configure_runtime(
    cpu_threads: int = 2,
    low_priority: bool = True,
) -> None:
    cpu_threads = max(
        1,
        int(cpu_threads),
    )

    os.environ["OMP_NUM_THREADS"] = str(
        cpu_threads
    )
    os.environ["MKL_NUM_THREADS"] = str(
        cpu_threads
    )
    os.environ["OPENBLAS_NUM_THREADS"] = str(
        cpu_threads
    )

    torch.set_num_threads(
        cpu_threads
    )

    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    if low_priority and os.name == "nt":
        try:
            import psutil

            psutil.Process().nice(
                psutil.BELOW_NORMAL_PRIORITY_CLASS
            )
        except Exception:
            pass


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rss_mb() -> float:
    try:
        import psutil

        return (
            psutil.Process()
            .memory_info()
            .rss
            / (1024 ** 2)
        )
    except Exception:
        return float("nan")


def _make_generator(
    seed: int,
    device: torch.device,
) -> torch.Generator:
    if device.type == "cuda":
        generator = torch.Generator(
            device=device
        )
    else:
        generator = torch.Generator(
            device="cpu"
        )

    generator.manual_seed(
        int(seed)
    )

    return generator


def _base_seed(
    master_seed: int,
    epoch: int,
) -> int:
    return int(
        master_seed * 1_000_003
        + epoch * 10_007
        + 17
    )


def _tc_seed(
    master_seed: int,
    epoch: int,
) -> int:
    return int(
        master_seed * 2_000_003
        + epoch * 20_011
        + 31
    )


def _tc_interval_seed(
    master_seed: int,
    epoch: int,
) -> int:
    return int(
        master_seed * 3_000_017
        + epoch * 30_013
        + 43
    )


def build_time_slices(
    adata,
    gene_key: str,
    spatial_key: str,
    time_key: str,
    device: torch.device,
) -> Tuple[List[torch.Tensor], np.ndarray]:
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
        dtype=np.float32,
    )

    if gene.shape[0] != spatial.shape[0]:
        raise ValueError(
            "Gene and spatial matrices have "
            "different numbers of observations."
        )

    if gene.shape[0] != time.shape[0]:
        raise ValueError(
            "State matrices and time vector "
            "have different numbers of observations."
        )

    if not np.all(
        np.isfinite(gene)
    ):
        raise ValueError(
            f"Non-finite values found in {gene_key}."
        )

    if not np.all(
        np.isfinite(spatial)
    ):
        raise ValueError(
            f"Non-finite values found in {spatial_key}."
        )

    if not np.all(
        np.isfinite(time)
    ):
        raise ValueError(
            f"Non-finite values found in {time_key}."
        )

    unique_time = np.sort(
        np.unique(time)
    ).astype(
        np.float32
    )

    if len(unique_time) < 2:
        raise ValueError(
            "At least two ordered snapshots are required."
        )

    slices: List[torch.Tensor] = []

    for t in unique_time:
        idx = np.isclose(
            time,
            t,
        )

        state = np.concatenate(
            (
                spatial[idx],
                gene[idx],
            ),
            axis=1,
        ).astype(
            np.float32,
            copy=False,
        )

        slices.append(
            torch.from_numpy(
                state
            ).to(
                device
            )
        )

    return (
        slices,
        unique_time,
    )


def sample_aligned(
    slice_tensor: torch.Tensor,
    n: int,
    rigid: nn.Module,
    time_index: int,
    spatial_dim: int,
    use_alignment: bool = True,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    n_total = int(
        slice_tensor.shape[0]
    )

    if n_total < 1:
        raise ValueError(
            f"Empty snapshot at time index "
            f"{time_index}."
        )

    n = min(
        int(n),
        n_total,
    )

    if n < 1:
        raise ValueError(
            "Sample size must be positive."
        )

    idx = torch.randint(
        low=0,
        high=n_total,
        size=(n,),
        generator=generator,
        device=slice_tensor.device,
    )

    z = slice_tensor[idx]

    spatial = z[
        :,
        :spatial_dim
    ]

    gene = z[
        :,
        spatial_dim:
    ]

    if (
        use_alignment
        and time_index > 0
    ):
        spatial = rigid(
            spatial,
            time_index,
        )

    return torch.cat(
        (
            spatial,
            gene,
        ),
        dim=1,
    )


class WFRWrapper(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        spatial_dim: int,
        alpha_exp: float,
        alpha_gro: float,
        use_growth: bool,
    ):
        super().__init__()

        self.model = model
        self.spatial_dim = int(
            spatial_dim
        )
        self.alpha_exp = float(
            alpha_exp
        )
        self.alpha_gro = float(
            alpha_gro
        )
        self.use_growth = bool(
            use_growth
        )

    def forward(
        self,
        t,
        state,
    ):
        z, log_w, action = state

        dz_dt, growth = self.model(
            t,
            (
                z,
                log_w,
            ),
        )

        v_spatial = dz_dt[
            :,
            :self.spatial_dim
        ]

        v_gene = dz_dt[
            :,
            self.spatial_dim:
        ]

        energy = torch.sum(
            v_spatial.square(),
            dim=1,
        )

        if v_gene.shape[1] > 0:
            energy = (
                energy
                + self.alpha_exp
                * torch.sum(
                    v_gene.square(),
                    dim=1,
                )
            )

        if self.use_growth:
            dlog_w = growth

            energy = (
                energy
                + self.alpha_gro
                * torch.sum(
                    growth.square(),
                    dim=1,
                )
            )

            d_action = (
                energy[:, None]
                * torch.exp(log_w)
            )

        else:
            # True no-growth ablation:
            # mass remains constant along the trajectory.
            dlog_w = torch.zeros_like(
                growth
            )

            d_action = energy[:, None]

        return (
            dz_dt,
            dlog_w,
            d_action,
        )


def _solve_ode(
    rhs: nn.Module,
    initial_state,
    times: torch.Tensor,
    cfg: TCConfig,
):
    kwargs = {
        "method":
            cfg.ode_method,

        "rtol":
            cfg.rtol,

        "atol":
            cfg.atol,
    }

    if cfg.ode_method.lower() in {
        "rk4",
        "euler",
        "midpoint",
    }:
        kwargs["options"] = {
            "step_size":
                cfg.rk4_step_size
        }

    return odeint(
        rhs,
        initial_state,
        times,
        **kwargs,
    )


def _transport_cost(
    z_pred: torch.Tensor,
    z_obs: torch.Tensor,
    spatial_dim: int,
    kappa_exp: float,
) -> torch.Tensor:
    spatial_cost = ot.dist(
        z_pred[
            :,
            :spatial_dim
        ],
        z_obs[
            :,
            :spatial_dim
        ],
    )

    gene_cost = ot.dist(
        z_pred[
            :,
            spatial_dim:
        ],
        z_obs[
            :,
            spatial_dim:
        ],
    )

    return (
        (1.0 - float(kappa_exp))
        * spatial_cost
        +
        float(kappa_exp)
        * gene_cost
    )


def _ot_loss(
    weight_pred: torch.Tensor,
    z_pred: torch.Tensor,
    z_obs: torch.Tensor,
    spatial_dim: int,
    kappa_exp: float,
) -> torch.Tensor:
    cost = _transport_cost(
        z_pred,
        z_obs,
        spatial_dim,
        kappa_exp,
    )

    weight_pred = torch.clamp(
        weight_pred,
        min=1e-12,
    )

    a = (
        weight_pred
        /
        torch.clamp(
            weight_pred.sum(),
            min=1e-12,
        )
    )

    b = torch.full(
        (
            z_obs.shape[0],
        ),
        fill_value=(
            1.0
            /
            z_obs.shape[0]
        ),
        dtype=z_obs.dtype,
        device=z_obs.device,
    )

    return ot.emd2(
        a,
        b,
        cost,
    )


def _mass_penalty(
    weight_pred: torch.Tensor,
    target_ratio: float,
    kappa_gro: float,
) -> torch.Tensor:
    target_ratio = max(
        float(target_ratio),
        1e-8,
    )

    return (
        torch.abs(
            weight_pred.mean()
            - target_ratio
        )
        /
        target_ratio
        *
        float(kappa_gro)
    )


def _prediction_loss(
    weight_pred: torch.Tensor,
    z_pred: torch.Tensor,
    z_obs: torch.Tensor,
    spatial_dim: int,
    target_ratio: float,
    cfg: TCConfig,
) -> torch.Tensor:
    loss = _ot_loss(
        weight_pred=weight_pred,
        z_pred=z_pred,
        z_obs=z_obs,
        spatial_dim=spatial_dim,
        kappa_exp=cfg.kappa_exp,
    )

    if cfg.use_growth:
        loss = (
            loss
            + _mass_penalty(
                weight_pred,
                target_ratio,
                cfg.kappa_gro,
            )
        )

    return loss


def _tc_weight(
    epoch: int,
    cfg: TCConfig,
) -> float:
    if (
        cfg.reg_type == "none"
        or cfg.lambda_tc <= 0
    ):
        return 0.0

    if epoch < cfg.tc_warmup_epochs:
        return 0.0

    if cfg.tc_ramp_epochs <= 0:
        return float(
            cfg.lambda_tc
        )

    progress = (
        epoch
        - cfg.tc_warmup_epochs
        + 1
    ) / cfg.tc_ramp_epochs

    progress = min(
        1.0,
        max(
            0.0,
            progress,
        ),
    )

    return (
        float(cfg.lambda_tc)
        * progress
    )


def save_checkpoint(
    path: Path,
    model: nn.Module,
    rigid: nn.Module,
    cfg: TCConfig,
    epoch: int,
) -> None:
    torch.save(
        {
            "epoch":
                int(epoch),

            "config":
                asdict(cfg),

            "model_state_dict":
                model.state_dict(),

            "rigid_state_dict":
                rigid.state_dict(),
        },
        path,
    )


def _compute_tc_loss(
    model,
    rigid,
    slices,
    integral_time,
    spatial_dim,
    cfg,
    epoch,
    device,
):
    zero = torch.zeros(
        (),
        dtype=slices[0].dtype,
        device=device,
    )

    tc_weight = _tc_weight(
        epoch,
        cfg,
    )

    if (
        tc_weight <= 0
        or cfg.reg_type == "none"
    ):
        return {
            "loss":
                zero,

            "spatial":
                zero,

            "gene":
                zero,

            "direction":
                zero,

            "speed":
                zero,

            "weight":
                0.0,
        }

    n_time = len(slices)

    tc_generator = _make_generator(
        _tc_seed(
            cfg.seed,
            epoch,
        ),
        device,
    )

    interval_rng = random.Random(
        _tc_interval_seed(
            cfg.seed,
            epoch,
        )
    )

    losses = []
    spatial_losses = []
    gene_losses = []
    direction_changes = []
    speed_changes = []

    n_pairs = max(
        1,
        int(
            cfg.tc_pairs_per_epoch
        ),
    )

    for _ in range(n_pairs):
        i = interval_rng.randint(
            0,
            n_time - 2,
        )

        z_i = sample_aligned(
            slices[i],
            cfg.tc_samples,
            rigid,
            i,
            spatial_dim,
            cfg.use_alignment,
            generator=tc_generator,
        )

        if cfg.reg_type == "trajectory":
            result = (
                trajectory_consistency_loss(
                    model=model,
                    z0=z_i,
                    t0=integral_time[i],
                    t1=integral_time[
                        i + 1
                    ],
                    spatial_dim=spatial_dim,
                    alpha_gene=
                        cfg.alpha_exp,
                    mode=cfg.tc_mode,
                )
            )

        elif cfg.reg_type == "jvp":
            result = (
                material_acceleration_loss(
                    model=model,
                    z0=z_i,
                    t0=integral_time[i],
                    t1=integral_time[i + 1],
                    spatial_dim=spatial_dim,
                    alpha_gene=cfg.alpha_exp,
                    mode=cfg.tc_mode,
                )
            )

        elif cfg.reg_type == "isolated_spatial":

            result = block_isolated_spatial_loss(

                model=model,

                z0=z_i,

                t0=integral_time[i],

                t1=integral_time[i + 1],

                spatial_dim=spatial_dim,

            )


        elif cfg.reg_type == "naive":
            z_next = sample_aligned(
                slices[i + 1],
                cfg.tc_samples,
                rigid,
                i + 1,
                spatial_dim,
                cfg.use_alignment,
                generator=tc_generator,
            )

            result = (
                naive_random_velocity_loss(
                    model=model,
                    z_i=z_i,
                    z_ip1=z_next,
                    t_i=integral_time[i],
                    t_ip1=integral_time[
                        i + 1
                    ],
                    spatial_dim=spatial_dim,
                    alpha_gene=
                        cfg.alpha_exp,
                )
            )

            result[
                "direction_change"
            ] = torch.zeros_like(
                result["loss"]
            )

            result[
                "speed_change"
            ] = torch.zeros_like(
                result["loss"]
            )

        else:
            raise ValueError(
                "reg_type must be one of: "
                "'trajectory', 'jvp', 'isolated_spatial', 'naive', 'none'."
            )

        losses.append(
            result["loss"]
        )

        spatial_losses.append(
            result["spatial"]
        )

        gene_losses.append(
            result["gene"]
        )

        direction_changes.append(
            result[
                "direction_change"
            ]
        )

        speed_changes.append(
            result[
                "speed_change"
            ]
        )

    return {
        "loss":
            torch.stack(
                losses
            ).mean(),

        "spatial":
            torch.stack(
                spatial_losses
            ).mean(),

        "gene":
            torch.stack(
                gene_losses
            ).mean(),

        "direction":
            torch.stack(
                direction_changes
            ).mean(),

        "speed":
            torch.stack(
                speed_changes
            ).mean(),

        "weight":
            float(
                tc_weight
            ),
    }


def train_tc_stvcr(
    adata,
    output_dir,
    config=None,
    device=None,
):
    cfg = (
        copy.deepcopy(config)
        if config is not None
        else TCConfig()
    )

    if isinstance(
        cfg,
        dict,
    ):
        cfg = TCConfig(
            **cfg
        )

    configure_runtime(
        cfg.cpu_threads,
        low_priority=True,
    )

    set_seed(
        cfg.seed
    )

    if device is None:
        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
    else:
        device = torch.device(
            device
        )

    output_dir = Path(
        output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        output_dir / "config.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            asdict(cfg),
            handle,
            indent=2,
            ensure_ascii=False,
        )

    slices, unique_time = build_time_slices(
        adata,
        cfg.gene_key,
        cfg.spatial_key,
        cfg.time_key,
        device,
    )

    integral_time = torch.as_tensor(
        unique_time,
        dtype=torch.float32,
        device=device,
    )

    n_time = len(
        slices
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

    cell_number = np.asarray(
        [
            x.shape[0]
            for x in slices
        ],
        dtype=np.float64,
    )

    model = TCDynamicModel(
        gene_dim=gene_dim,
        spatial_dim=spatial_dim,
        hidden_dim=cfg.hidden_dim,
        n_hidden=cfg.n_hidden,
        activation=cfg.activation,
        use_gene=True,
        use_spatial=True,
    ).to(
        device
    )

    if spatial_dim == 2:
        rigid = RigidTransformation2D(
            n_time
        ).to(
            device
        )

    elif spatial_dim == 3:
        rigid = RigidTransformation3D(
            n_time
        ).to(
            device
        )

    else:
        raise ValueError(
            "Only 2-D or 3-D spatial "
            "coordinates are supported."
        )

    optimizer = torch.optim.Adam(
        [
            {
                "params":
                    model.parameters(),

                "lr":
                    cfg.learning_rate,
            },
            {
                "params":
                    rigid.parameters(),

                "lr":
                    cfg.learning_rate_rigid,
            },
        ],
        weight_decay=
            cfg.weight_decay,
    )

    rhs = WFRWrapper(
        model=model,
        spatial_dim=spatial_dim,
        alpha_exp=cfg.alpha_exp,
        alpha_gro=cfg.alpha_gro,
        use_growth=cfg.use_growth,
    )

    history = []

    for epoch in range(
        cfg.n_epochs
    ):
        epoch_start = (
            time.perf_counter()
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        # Base OT/WFR sampling uses its own deterministic stream.
        # TC sampling never advances this generator.
        base_generator = _make_generator(
            _base_seed(
                cfg.seed,
                epoch,
            ),
            device,
        )

        z0 = sample_aligned(
            slices[0],
            cfg.num_samples,
            rigid,
            0,
            spatial_dim,
            cfg.use_alignment,
            generator=base_generator,
        )

        logw0 = torch.zeros(
            (
                z0.shape[0],
                1,
            ),
            dtype=z0.dtype,
            device=device,
        )

        action0 = torch.zeros_like(
            logw0
        )

        (
            z_forward,
            logw_forward,
            action_forward,
        ) = _solve_ode(
            rhs,
            (
                z0,
                logw0,
                action0,
            ),
            integral_time,
            cfg,
        )

        z_last = sample_aligned(
            slices[-1],
            cfg.num_samples,
            rigid,
            n_time - 1,
            spatial_dim,
            cfg.use_alignment,
            generator=base_generator,
        )

        logw_last = torch.zeros(
            (
                z_last.shape[0],
                1,
            ),
            dtype=z_last.dtype,
            device=device,
        )

        action_last = torch.zeros_like(
            logw_last
        )

        reverse_time = torch.flip(
            integral_time,
            dims=(0,),
        )

        (
            z_backward,
            logw_backward,
            action_backward,
        ) = _solve_ode(
            rhs,
            (
                z_last,
                logw_last,
                action_last,
            ),
            reverse_time,
            cfg,
        )

        match_loss = torch.zeros(
            (),
            dtype=z0.dtype,
            device=device,
        )

        for i in range(
            n_time
        ):
            z_obs = sample_aligned(
                slices[i],
                cfg.num_samples,
                rigid,
                i,
                spatial_dim,
                cfg.use_alignment,
                generator=base_generator,
            )

            if i == 0:
                z_pred = z_backward[-1]

                w_pred = torch.exp(
                    logw_backward[-1]
                ).reshape(
                    -1
                )

                target_ratio = (
                    cell_number[i]
                    /
                    cell_number[-1]
                )

                match_loss = (
                    match_loss
                    + _prediction_loss(
                        weight_pred=w_pred,
                        z_pred=z_pred,
                        z_obs=z_obs,
                        spatial_dim=
                            spatial_dim,
                        target_ratio=
                            target_ratio,
                        cfg=cfg,
                    )
                )

                continue

            if i == n_time - 1:
                z_pred = z_forward[i]

                w_pred = torch.exp(
                    logw_forward[i]
                ).reshape(
                    -1
                )

                target_ratio = (
                    cell_number[i]
                    /
                    cell_number[0]
                )

                match_loss = (
                    match_loss
                    + _prediction_loss(
                        weight_pred=w_pred,
                        z_pred=z_pred,
                        z_obs=z_obs,
                        spatial_dim=
                            spatial_dim,
                        target_ratio=
                            target_ratio,
                        cfg=cfg,
                    )
                )

                continue

            z_pred_forward = (
                z_forward[i]
            )

            w_pred_forward = torch.exp(
                logw_forward[i]
            ).reshape(
                -1
            )

            target_forward = (
                cell_number[i]
                /
                cell_number[0]
            )

            loss_forward = (
                _prediction_loss(
                    weight_pred=
                        w_pred_forward,

                    z_pred=
                        z_pred_forward,

                    z_obs=
                        z_obs,

                    spatial_dim=
                        spatial_dim,

                    target_ratio=
                        target_forward,

                    cfg=
                        cfg,
                )
            )

            backward_index = (
                -(i + 1)
            )

            z_pred_backward = (
                z_backward[
                    backward_index
                ]
            )

            w_pred_backward = torch.exp(
                logw_backward[
                    backward_index
                ]
            ).reshape(
                -1
            )

            target_backward = (
                cell_number[i]
                /
                cell_number[-1]
            )

            loss_backward = (
                _prediction_loss(
                    weight_pred=
                        w_pred_backward,

                    z_pred=
                        z_pred_backward,

                    z_obs=
                        z_obs,

                    spatial_dim=
                        spatial_dim,

                    target_ratio=
                        target_backward,

                    cfg=
                        cfg,
                )
            )

            match_loss = (
                match_loss
                + loss_forward
                + loss_backward
            )

        # Backward integration runs on decreasing time,
        # therefore its accumulated action has opposite sign.
        wfr_loss = (
            action_forward[-1].mean()
            -
            action_backward[-1].mean()
        )

        tc = _compute_tc_loss(
            model=model,
            rigid=rigid,
            slices=slices,
            integral_time=
                integral_time,
            spatial_dim=
                spatial_dim,
            cfg=cfg,
            epoch=epoch,
            device=device,
        )

        base_loss = (
            cfg.lambda_match
            * match_loss
            +
            wfr_loss
        )

        weighted_tc = (
            tc["weight"]
            * tc["loss"]
        )

        total_loss = (
            base_loss
            + weighted_tc
        )

        if not torch.isfinite(
            total_loss
        ):
            raise FloatingPointError(
                f"Non-finite loss at "
                f"epoch {epoch}."
            )

        total_loss.backward()

        grad_norm = (
            torch.nn.utils.clip_grad_norm_(
                list(
                    model.parameters()
                )
                +
                list(
                    rigid.parameters()
                ),
                max_norm=
                    cfg.grad_clip,
            )
        )

        optimizer.step()

        elapsed = (
            time.perf_counter()
            - epoch_start
        )

        base_value = float(
            base_loss
            .detach()
            .cpu()
        )

        weighted_tc_value = float(
            weighted_tc
            .detach()
            .cpu()
        )

        if abs(
            base_value
        ) > 1e-12:
            tc_fraction = (
                weighted_tc_value
                /
                base_value
            )
        else:
            tc_fraction = float(
                "nan"
            )

        row = {
            "epoch":
                int(epoch),

            "loss_total":
                float(
                    total_loss
                    .detach()
                    .cpu()
                ),

            "loss_base":
                base_value,

            "loss_match":
                float(
                    match_loss
                    .detach()
                    .cpu()
                ),

            "loss_wfr":
                float(
                    wfr_loss
                    .detach()
                    .cpu()
                ),

            "loss_tc":
                float(
                    tc["loss"]
                    .detach()
                    .cpu()
                ),

            "loss_tc_spatial":
                float(
                    tc["spatial"]
                    .detach()
                    .cpu()
                ),

            "loss_tc_gene":
                float(
                    tc["gene"]
                    .detach()
                    .cpu()
                ),

            "tc_direction_change":
                float(
                    tc["direction"]
                    .detach()
                    .cpu()
                ),

            "tc_speed_change":
                float(
                    tc["speed"]
                    .detach()
                    .cpu()
                ),

            "lambda_tc_effective":
                float(
                    tc["weight"]
                ),

            "loss_tc_weighted":
                weighted_tc_value,

            "tc_fraction_of_base":
                float(
                    tc_fraction
                ),

            "grad_norm":
                float(
                    torch.as_tensor(
                        grad_norm
                    )
                    .detach()
                    .cpu()
                ),

            "epoch_seconds":
                float(
                    elapsed
                ),

            "rss_mb":
                float(
                    _rss_mb()
                ),
        }

        numeric_values = np.asarray(
            [
                row[
                    "loss_total"
                ],
                row[
                    "loss_base"
                ],
                row[
                    "loss_match"
                ],
                row[
                    "loss_wfr"
                ],
                row[
                    "loss_tc"
                ],
                row[
                    "grad_norm"
                ],
            ],
            dtype=np.float64,
        )

        if not np.all(
            np.isfinite(
                numeric_values
            )
        ):
            raise FloatingPointError(
                f"Non-finite training metric "
                f"at epoch {epoch}."
            )

        history.append(
            row
        )

        pd.DataFrame(
            history
        ).to_csv(
            output_dir
            / "history.csv",
            index=False,
        )

        if (
            epoch
            % cfg.print_every
            == 0
            or
            epoch
            == cfg.n_epochs - 1
        ):
            print(
                f"[epoch {epoch:04d}] "
                f"total="
                f"{row['loss_total']:.6g} "
                f"match="
                f"{row['loss_match']:.6g} "
                f"wfr="
                f"{row['loss_wfr']:.6g} "
                f"tc="
                f"{row['loss_tc']:.3e} "
                f"weighted_tc="
                f"{row['loss_tc_weighted']:.3e} "
                f"tc/base="
                f"{row['tc_fraction_of_base']:.3e} "
                f"grad="
                f"{row['grad_norm']:.3f} "
                f"time="
                f"{elapsed:.3f}s "
                f"rss="
                f"{row['rss_mb']:.0f}MB"
            )

        completed_epochs = epoch + 1

        if (
            cfg.save_every > 0
            and completed_epochs % cfg.save_every == 0
        ):
            save_checkpoint(
                output_dir
                /
                f"checkpoint_epoch_"
                f"{completed_epochs}.pt",
                model,
                rigid,
                cfg,
                epoch,
            )

    save_checkpoint(
        output_dir
        / "checkpoint_final.pt",
        model,
        rigid,
        cfg,
        cfg.n_epochs - 1,
    )

    aligned_scaled = np.zeros_like(
        np.asarray(
            adata.obsm[
                cfg.spatial_key
            ],
            dtype=np.float32,
        )
    )

    obs_time = np.asarray(
        adata.obs[
            cfg.time_key
        ],
        dtype=np.float32,
    )

    model.eval()
    rigid.eval()

    with torch.no_grad():
        for i, t in enumerate(
            unique_time
        ):
            idx = np.isclose(
                obs_time,
                t,
            )

            spatial = torch.as_tensor(
                np.asarray(
                    adata.obsm[
                        cfg.spatial_key
                    ][idx],
                    dtype=np.float32,
                ),
                dtype=torch.float32,
                device=device,
            )

            if (
                cfg.use_alignment
                and i > 0
            ):
                spatial = rigid(
                    spatial,
                    i,
                )

            aligned_scaled[idx] = (
                spatial
                .detach()
                .cpu()
                .numpy()
            )

    adata.obsm[
        "X_spatial_tc_aligned"
    ] = aligned_scaled

    if "tc_scaler" in adata.uns:
        adata.obsm[
            "X_spatial_aligned"
        ] = inverse_spatial(
            adata,
            aligned_scaled,
        )

    history_df = pd.DataFrame(
        history
    )

    history_df.to_csv(
        output_dir
        / "history.csv",
        index=False,
    )

    return (
        model,
        rigid,
        history_df,
    )
