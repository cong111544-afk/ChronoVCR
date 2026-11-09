from typing import Dict

import torch
import torch.nn.functional as F
from torch.func import jvp


def _as_time_tensor(t, reference: torch.Tensor) -> torch.Tensor:
    """Return time on the same device and dtype as the state tensor."""
    return torch.as_tensor(
        t,
        dtype=reference.dtype,
        device=reference.device,
    )


def _validate_mode(mode: str) -> str:
    mode = mode.lower()

    if mode not in {"both", "spatial", "gene"}:
        raise ValueError(
            "mode must be one of: 'both', 'spatial', 'gene'"
        )

    return mode


def _acceleration_loss(
    model,
    acceleration: torch.Tensor,
    spatial_dim: int,
    alpha_gene: float,
    mode: str,
):
    """
    Compute spatial and transcriptomic acceleration penalties from one
    joint state-space acceleration tensor.
    """
    mode = _validate_mode(mode)
    zero = acceleration.new_zeros(())

    if model.use_spatial and model.use_gene:
        acc_spatial = acceleration[:, :spatial_dim]
        acc_gene = acceleration[:, spatial_dim:]

        loss_spatial = torch.mean(
            torch.sum(acc_spatial.square(), dim=1)
        )

        loss_gene = torch.mean(
            torch.sum(acc_gene.square(), dim=1)
        )

        if mode == "both":
            loss = loss_spatial + float(alpha_gene) * loss_gene
        elif mode == "spatial":
            loss = loss_spatial
        else:
            loss = float(alpha_gene) * loss_gene

        return loss, loss_spatial, loss_gene

    if model.use_spatial:
        loss_spatial = torch.mean(
            torch.sum(acceleration.square(), dim=1)
        )
        return loss_spatial, loss_spatial, zero

    loss_gene = torch.mean(
        torch.sum(acceleration.square(), dim=1)
    )

    return (
        float(alpha_gene) * loss_gene,
        zero,
        loss_gene,
    )


def rk2_state_step(model, z0, t0, t1):
    """
    One explicit-midpoint RK2 state step.

    This is the trajectory construction used by the existing finite-
    difference TC regularizer. No adaptive ODE solve is performed.
    """
    t0 = _as_time_tensor(t0, z0)
    t1 = _as_time_tensor(t1, z0)
    dt = t1 - t0

    v0 = model.compute_velocity(t0, z0)

    t_mid = t0 + 0.5 * dt
    z_mid = z0 + 0.5 * dt * v0

    v_mid = model.compute_velocity(t_mid, z_mid)
    z1_hat = z0 + dt * v_mid

    return z1_hat, v0


def rk2_midpoint_state(model, z0, t0, t1):
    """
    Construct a local midpoint on the model-predicted trajectory.

    In JVP-TC, RK2 is used only to locate the evaluation state.
    Acceleration itself is obtained by automatic differentiation.
    """
    t0 = _as_time_tensor(t0, z0)
    t1 = _as_time_tensor(t1, z0)
    dt = t1 - t0

    v0 = model.compute_velocity(t0, z0)

    t_mid = t0 + 0.5 * dt
    z_mid = z0 + 0.5 * dt * v0

    return z_mid, t_mid


def material_acceleration_jvp(model, z, t):
    """
    Evaluate material acceleration for dz/dt = f(t, z).

    The material derivative is

        a(t,z) = partial_t f(t,z) + J_z f(t,z) f(t,z).

    It is obtained as a single Jacobian-vector product of f along the
    joint tangent direction (1, f).
    """
    t = _as_time_tensor(t, z)

    velocity = model.compute_velocity(t, z)

    def velocity_field(time, state):
        return model.compute_velocity(time, state)

    _, acceleration = jvp(
        velocity_field,
        (t, z),
        (
            torch.ones_like(t),
            velocity,
        ),
    )

    return velocity, acceleration


def trajectory_consistency_loss(
    model,
    z0,
    t0,
    t1,
    spatial_dim: int,
    alpha_gene: float = 0.02,
    mode: str = "both",
    eps: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """
    Existing RK2 trajectory-consistency regularizer.

    Velocity is evaluated at the start of an interval and at the
    RK2-predicted endpoint of the same trajectory. Acceleration is
    approximated by a finite difference over the interval.
    """
    mode = _validate_mode(mode)

    t0 = _as_time_tensor(t0, z0)
    t1 = _as_time_tensor(t1, z0)

    dt_abs = torch.clamp(
        torch.abs(t1 - t0),
        min=eps,
    )

    z1_hat, v0 = rk2_state_step(
        model,
        z0,
        t0,
        t1,
    )

    v1 = model.compute_velocity(
        t1,
        z1_hat,
    )

    acceleration = (v1 - v0) / dt_abs

    loss, loss_spatial, loss_gene = _acceleration_loss(
        model=model,
        acceleration=acceleration,
        spatial_dim=spatial_dim,
        alpha_gene=alpha_gene,
        mode=mode,
    )

    with torch.no_grad():
        speed0 = torch.linalg.vector_norm(v0, dim=1)
        speed1 = torch.linalg.vector_norm(v1, dim=1)

        speed_change = torch.mean(
            torch.abs(speed1 - speed0)
        )

        direction_change = torch.mean(
            1.0
            - F.cosine_similarity(
                v0,
                v1,
                dim=1,
                eps=eps,
            )
        )

    return {
        "loss": loss,
        "spatial": loss_spatial,
        "gene": loss_gene,
        "speed_change": speed_change,
        "direction_change": direction_change,
    }


def material_acceleration_loss(
    model,
    z0,
    t0,
    t1,
    spatial_dim: int,
    alpha_gene: float = 0.02,
    mode: str = "both",
    eps: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """
    JVP material-acceleration regularizer.

    A midpoint is first placed on the model-predicted trajectory. The
    local material acceleration at that state is then evaluated directly
    by automatic differentiation rather than by a finite difference.
    """
    mode = _validate_mode(mode)

    t0 = _as_time_tensor(t0, z0)
    t1 = _as_time_tensor(t1, z0)

    dt = torch.abs(t1 - t0)

    if dt.numel() != 1:
        raise ValueError(
            "material_acceleration_loss expects scalar interval times."
        )

    if dt.detach().item() < eps:
        raise ValueError(
            "material_acceleration_loss requires two distinct times."
        )

    z_mid, t_mid = rk2_midpoint_state(
        model,
        z0,
        t0,
        t1,
    )

    _, acceleration = material_acceleration_jvp(
        model,
        z_mid,
        t_mid,
    )

    loss, loss_spatial, loss_gene = _acceleration_loss(
        model=model,
        acceleration=acceleration,
        spatial_dim=spatial_dim,
        alpha_gene=alpha_gene,
        mode=mode,
    )

    # Endpoint quantities are diagnostics only. They use the same
    # definition as RK2-TC so the reported speed/direction changes are
    # directly comparable between regularizers.
    with torch.no_grad():
        z1_hat, v0 = rk2_state_step(
            model,
            z0,
            t0,
            t1,
        )

        v1 = model.compute_velocity(
            t1,
            z1_hat,
        )

        speed0 = torch.linalg.vector_norm(v0, dim=1)
        speed1 = torch.linalg.vector_norm(v1, dim=1)

        speed_change = torch.mean(
            torch.abs(speed1 - speed0)
        )

        direction_change = torch.mean(
            1.0
            - F.cosine_similarity(
                v0,
                v1,
                dim=1,
                eps=eps,
            )
        )

    return {
        "loss": loss,
        "spatial": loss_spatial,
        "gene": loss_gene,
        "speed_change": speed_change,
        "direction_change": direction_change,
    }



def block_isolated_spatial_loss(
    model,
    z0,
    t0,
    t1,
    spatial_dim: int,
    eps: float = 1e-6,
):
    """
    Spatial trajectory-consistency regularizer with blocked gene-network
    gradient propagation.

    The forward trajectory remains joint in spatial and transcriptional
    state. Gene-state predictions therefore still condition the spatial
    velocity field numerically. However, predicted gene-state updates are
    detached before they enter subsequent spatial-velocity evaluations.

    This preserves the multimodal forward state while preventing the
    spatial regularizer from directly optimizing the gene-velocity network.

    State:
        z = [x, q]

    Required gradient structure:
        dL_spatial / dtheta_spatial != 0
        dL_spatial / dtheta_gene     = 0
        dL_spatial / dtheta_growth   = 0
    """
    if not model.use_spatial:
        raise ValueError(
            "block_isolated_spatial_loss requires spatial dynamics."
        )

    t0 = _as_time_tensor(t0, z0)
    t1 = _as_time_tensor(t1, z0)

    dt = t1 - t0
    dt_abs = torch.abs(dt)

    if dt.numel() != 1:
        raise ValueError(
            "block_isolated_spatial_loss expects scalar interval times."
        )

    if dt_abs.detach().item() < eps:
        raise ValueError(
            "block_isolated_spatial_loss requires two distinct times."
        )

    t_mid = t0 + 0.5 * dt

    x0 = z0[:, :spatial_dim]

    if model.use_gene:
        q0 = z0[:, spatial_dim:]
    else:
        q0 = None

    # Initial joint velocity.
    v0 = model.compute_velocity(
        t0,
        z0,
    )

    vx0 = v0[:, :spatial_dim]

    if model.use_gene:
        vq0 = v0[:, spatial_dim:]

        # Preserve the predicted transcriptional midpoint numerically,
        # but stop the spatial loss from propagating through vq0.
        q_mid = (
            q0
            + 0.5 * dt * vq0
        ).detach()

    x_mid = (
        x0
        + 0.5 * dt * vx0
    )

    if model.use_gene:
        z_mid = torch.cat(
            [
                x_mid,
                q_mid,
            ],
            dim=1,
        )
    else:
        z_mid = x_mid

    # Midpoint joint velocity.
    v_mid = model.compute_velocity(
        t_mid,
        z_mid,
    )

    vx_mid = v_mid[:, :spatial_dim]

    x1 = (
        x0
        + dt * vx_mid
    )

    if model.use_gene:
        vq_mid = v_mid[:, spatial_dim:]

        # Again retain the predicted gene state in the forward calculation
        # while blocking its parameter-gradient path.
        q1 = (
            q0
            + dt * vq_mid
        ).detach()

        z1 = torch.cat(
            [
                x1,
                q1,
            ],
            dim=1,
        )
    else:
        z1 = x1

    # Terminal spatial velocity.
    v1 = model.compute_velocity(
        t1,
        z1,
    )

    vx1 = v1[:, :spatial_dim]

    acc_spatial = (
        vx1 - vx0
    ) / torch.clamp(
        dt_abs,
        min=eps,
    )

    loss_spatial = torch.mean(
        torch.sum(
            acc_spatial.square(),
            dim=1,
        )
    )

    zero = loss_spatial.new_zeros(())

    with torch.no_grad():
        speed0 = torch.linalg.vector_norm(
            vx0,
            dim=1,
        )

        speed1 = torch.linalg.vector_norm(
            vx1,
            dim=1,
        )

        speed_change = torch.mean(
            torch.abs(
                speed1 - speed0
            )
        )

        direction_change = torch.mean(
            1.0
            - F.cosine_similarity(
                vx0,
                vx1,
                dim=1,
                eps=eps,
            )
        )

    return {
        "loss": loss_spatial,
        "spatial": loss_spatial,
        "gene": zero,
        "speed_change": speed_change,
        "direction_change": direction_change,
    }

def naive_random_velocity_loss(
    model,
    z_i,
    z_ip1,
    t_i,
    t_ip1,
    spatial_dim: int,
    alpha_gene: float = 0.02,
):
    """
    Negative-control regularizer.

    Independent observations from adjacent snapshots are compared
    row-by-row. This is retained only as a mechanism-control ablation.
    """
    v0 = model.compute_velocity(t_i, z_i)
    v1 = model.compute_velocity(t_ip1, z_ip1)

    n = min(v0.shape[0], v1.shape[0])
    dv = v1[:n] - v0[:n]

    if model.use_spatial and model.use_gene:
        loss_spatial = torch.mean(
            torch.sum(
                dv[:, :spatial_dim].square(),
                dim=1,
            )
        )

        loss_gene = torch.mean(
            torch.sum(
                dv[:, spatial_dim:].square(),
                dim=1,
            )
        )

        loss = loss_spatial + float(alpha_gene) * loss_gene

    elif model.use_spatial:
        loss_spatial = torch.mean(
            torch.sum(dv.square(), dim=1)
        )

        loss_gene = dv.new_zeros(())
        loss = loss_spatial

    else:
        loss_spatial = dv.new_zeros(())

        loss_gene = torch.mean(
            torch.sum(dv.square(), dim=1)
        )

        loss = float(alpha_gene) * loss_gene

    return {
        "loss": loss,
        "spatial": loss_spatial,
        "gene": loss_gene,
    }
