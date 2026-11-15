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

# 5-linear-layer MLP (four hidden layers) with ReLU activations, input dimension D+1 (to incorporate time t), and output dimension D.)
# Hidden width is 256; each model predicts in its ambient dimension D.
class Model(nn.Module):
    def __init__(self,D: int, hidden_dim: int = 256):
        super().__init__()
        self.D = D
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(D + 1, hidden_dim), nn.ReLU(), # To incorporate time t, we concatenate it to the input x, hence D+1
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, D), # Output --> D dimensional data (what we map back)
        )

    def forward(self, z, t):
        # z: (B, N, D); t: (B,) or (B, N).
        t_points = _point_timesteps(t, z)
        ip_t = torch.cat([z, t_points[..., None]], dim=-1)
        return self.net(ip_t)
