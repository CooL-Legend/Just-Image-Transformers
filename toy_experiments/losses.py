"""Logit-normal times and a shared velocity-space loss for all prediction targets."""

import torch
import torch.nn.functional as F

from .config import eps
from .model import _point_timesteps


def sample_t(batch_size: int, mu: float = -0.8, sigma: float = 0.8, device: str = "cpu"):
    s = mu + sigma * torch.randn(batch_size, device=device)
    return torch.sigmoid(s)


def _prediction_to_velocity(out, z, t, pred_type, denominator_eps=eps):
    t_points = _point_timesteps(t, z)[..., None]
    if pred_type == "x-pred":
        return (out - z) / (1 - t_points).clamp_min(denominator_eps)
    if pred_type == "eps-pred":
        return (z - out) / t_points.clamp_min(denominator_eps)
    if pred_type == "v-pred":
        return out
    raise ValueError("pred_type must be one of {'x-pred','eps-pred','v-pred'}")


def compute_v_loss(model: torch.nn.Module, x: torch.Tensor, noise: torch.Tensor,
                   t: torch.Tensor, pred_type: str = "x-pred"):
    """Shared velocity-space MSE for training and validation."""
    t_points = _point_timesteps(t, x)
    z_t = t_points[..., None] * x + (1 - t_points[..., None]) * noise
    v_target = x - noise
    out = model(z_t, t_points)
    v_pred = _prediction_to_velocity(out, z_t, t_points, pred_type)
    return F.mse_loss(v_pred, v_target)
