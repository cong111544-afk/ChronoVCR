import torch
import torch.nn as nn


def _activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "tanh":
        return nn.Tanh()
    if name == "relu":
        return nn.ReLU()
    if name == "elu":
        return nn.ELU()
    if name in {"leakyrelu", "leaky_relu"}:
        return nn.LeakyReLU(0.01)
    if name in {"silu", "swish"}:
        return nn.SiLU()
    raise ValueError(f"Unsupported activation: {name}")


def _expand_time(t, x: torch.Tensor) -> torch.Tensor:
    """
    Return a [batch, 1] time tensor on the same device/dtype as x.
    Avoids torch.tensor(t) copies and the warnings in the original code.
    """
    t = torch.as_tensor(t, dtype=x.dtype, device=x.device)
    if t.ndim == 0:
        return t.reshape(1, 1).expand(x.shape[0], 1)
    t = t.reshape(-1, 1)
    if t.shape[0] == 1:
        return t.expand(x.shape[0], 1)
    if t.shape[0] != x.shape[0]:
        raise ValueError(f"time batch {t.shape[0]} != state batch {x.shape[0]}")
    return t


class TimeMLP(nn.Module):
    def __init__(
        self,
        state_dim: int,
        out_dim: int,
        hidden_dim: int = 64,
        n_hidden: int = 4,
        activation: str = "silu",
    ):
        super().__init__()
        layers = []
        in_dim = state_dim + 1
        for _ in range(n_hidden):
            layers += [nn.Linear(in_dim, hidden_dim), _activation(activation)]
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, t, x):
        t_col = _expand_time(t, x)
        return self.net(torch.cat([t_col, x], dim=1))


class TCDynamicModel(nn.Module):
    """
    stVCR-style neural ODE vector field.

    State z = [x, q]
      x: spatial coordinates, dimension spatial_dim
      q: gene-expression latent vector, dimension gene_dim

    Outputs:
      dz/dt = [v_spatial, v_gene]
      dlog_w/dt = growth rate
    """
    def __init__(
        self,
        gene_dim: int,
        spatial_dim: int = 2,
        hidden_dim: int = 64,
        n_hidden: int = 4,
        activation: str = "silu",
        use_gene: bool = True,
        use_spatial: bool = True,
    ):
        super().__init__()
        if not use_gene and not use_spatial:
            raise ValueError("At least one of use_gene/use_spatial must be True.")

        self.gene_dim = int(gene_dim)
        self.spatial_dim = int(spatial_dim)
        self.use_gene = bool(use_gene)
        self.use_spatial = bool(use_spatial)

        state_dim = (
            (self.spatial_dim if self.use_spatial else 0)
            + (self.gene_dim if self.use_gene else 0)
        )

        if self.use_spatial:
            self.spatial_velocity_net = TimeMLP(
                state_dim, self.spatial_dim, hidden_dim, n_hidden, activation
            )
        if self.use_gene:
            self.gene_velocity_net = TimeMLP(
                state_dim, self.gene_dim, hidden_dim, n_hidden, activation
            )

        self.growth_rate_net = TimeMLP(
            state_dim, 1, hidden_dim, max(2, min(n_hidden, 3)), activation
        )

    def compute_velocity(self, t, z):
        parts = []
        if self.use_spatial:
            parts.append(self.spatial_velocity_net(t, z))
        if self.use_gene:
            parts.append(self.gene_velocity_net(t, z))
        return torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]

    def forward(self, t, states):
        z = states[0]
        dz_dt = self.compute_velocity(t, z)
        dlog_w_dt = self.growth_rate_net(t, z).reshape(z.shape[0], 1)
        return dz_dt, dlog_w_dt


class RigidTransformation2D(nn.Module):
    def __init__(self, num_time_points: int):
        super().__init__()
        self.translation = nn.Parameter(
            torch.zeros(num_time_points - 1, 2, dtype=torch.float32)
        )
        self.rotation_angle = nn.Parameter(
            torch.zeros(num_time_points - 1, dtype=torch.float32)
        )

    def get_rot_matrix(self, idx: int):
        theta = self.rotation_angle[idx]
        c, s = torch.cos(theta), torch.sin(theta)
        return torch.stack([c, -s, s, c]).reshape(2, 2)

    def forward(self, x, time_index: int):
        if time_index == 0:
            return x
        idx = time_index - 1
        x = x - self.translation[idx]
        return (self.get_rot_matrix(idx) @ x.T).T


class RigidTransformation3D(nn.Module):
    def __init__(self, num_time_points: int):
        super().__init__()
        self.translation = nn.Parameter(
            torch.zeros(num_time_points - 1, 3, dtype=torch.float32)
        )
        self.rotation_angle = nn.Parameter(
            torch.zeros(num_time_points - 1, 3, dtype=torch.float32)
        )

    def get_rot_matrix(self, idx: int):
        alpha, beta, gamma = self.rotation_angle[idx]
        one = torch.ones((), device=alpha.device, dtype=alpha.dtype)
        zero = torch.zeros((), device=alpha.device, dtype=alpha.dtype)

        ca, sa = torch.cos(alpha), torch.sin(alpha)
        cb, sb = torch.cos(beta), torch.sin(beta)
        cg, sg = torch.cos(gamma), torch.sin(gamma)

        ra = torch.stack([
            one, zero, zero,
            zero, ca, -sa,
            zero, sa, ca
        ]).reshape(3, 3)

        rb = torch.stack([
            cb, zero, -sb,
            zero, one, zero,
            sb, zero, cb
        ]).reshape(3, 3)

        rg = torch.stack([
            cg, -sg, zero,
            sg, cg, zero,
            zero, zero, one
        ]).reshape(3, 3)

        return ra @ rb @ rg

    def forward(self, x, time_index: int):
        if time_index == 0:
            return x
        idx = time_index - 1
        x = x - self.translation[idx]
        return (self.get_rot_matrix(idx) @ x.T).T
