"""Five linear layers with ReLU and per-point time conditioning."""

import torch
from torch import nn


def _point_timesteps(t, z):
    """Canonicalize time without accidentally broadcasting across points."""
    if z.ndim != 3:
        raise ValueError("z must have shape (B, N, D)")
    t = torch.as_tensor(t, device=z.device, dtype=z.dtype)
    if t.ndim == 1 and t.shape[0] == z.shape[0]:
        return t[:, None].expand(-1, z.shape[1])
    if t.ndim == 2 and tuple(t.shape) == tuple(z.shape[:2]):
        return t
    raise ValueError("t must have shape (B,) or (B, N), matching z")


class Model(nn.Module):
    """The default toy MLP. Older saved models carry their own layer settings."""

    def __init__(self, D: int, hidden_dim: int = 256, hidden_layers: int = 4, activation="relu"):
        super().__init__()
        self.D = D
        self.hidden_dim = hidden_dim
        activation_type = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}[activation]
        layers = []
        width = D + 1
        for _ in range(hidden_layers):
            layers.extend((nn.Linear(width, hidden_dim), activation_type()))
            width = hidden_dim
        layers.append(nn.Linear(width, D))
        self.net = nn.Sequential(*layers)

    def forward(self, z, t):
        # z: (B, N, D); t: (B,) or (B, N).
        t_points = _point_timesteps(t, z)
        ip_t = torch.cat([z, t_points[..., None]], dim=-1)
        return self.net(ip_t)
