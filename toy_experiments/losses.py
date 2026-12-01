"""Truncated logit-normal time sampling and shared velocity/x0 conversions."""

import torch
import torch.nn.functional as F

from .config import eps
from .model import _point_timesteps


def sample_t(
    batch_size: int,
    mu: float = -0.8,
    sigma: float = 0.8,
    device: str = "cpu",
    *,
    t_min: float = 0.05,
    t_max: float = 0.95,
    mode: str = "reject",
    generator=None,
):
    """Sample t = sigmoid(N(mu, sigma^2)) restricted to [t_min, t_max]."""
    if batch_size < 0:
        raise ValueError("batch_size must be non-negative")
    if batch_size == 0:
        return torch.empty(0, device=device, dtype=torch.float32)
    if mode == "unbounded":
        s = mu + sigma * torch.randn(batch_size, device=device, generator=generator)
        return torch.sigmoid(s)
    if not 0.0 < t_min < t_max < 1.0:
        raise ValueError("Require 0 < t_min < t_max < 1")
    if mode == "clamp":
        s = mu + sigma * torch.randn(batch_size, device=device, generator=generator)
        return torch.sigmoid(s).clamp(t_min, t_max)
    if mode != "reject":
        raise ValueError("mode must be 'reject', 'clamp', or 'unbounded'")

    accepted = []
    collected = 0
    while collected < batch_size:
        needed = batch_size - collected
        draw_n = needed if collected == 0 else max(64, int(needed * 1.15) + 16)
        s = mu + sigma * torch.randn(draw_n, device=device, generator=generator)
        cand = torch.sigmoid(s)
        valid = cand[(cand >= t_min) & (cand <= t_max)]
        if valid.numel() > 0:
            accepted.append(valid)
            collected += valid.numel()
    return torch.cat(accepted)[:batch_size]


def _prediction_to_velocity(out, z, t, pred_type, denominator_eps=eps):
    t_points = _point_timesteps(t, z)[..., None]
    if pred_type == "x-pred":
        return (out - z) / (1 - t_points).clamp_min(denominator_eps)
    if pred_type == "eps-pred":
        return (z - out) / t_points.clamp_min(denominator_eps)
    if pred_type == "v-pred":
        return out
    raise ValueError("pred_type must be one of {'x-pred','eps-pred','v-pred'}")


def _prediction_to_x0(out, z, t, pred_type, denominator_eps=eps):
    t_points = _point_timesteps(t, z)[..., None]
    if pred_type == "x-pred":
        return out
    if pred_type == "v-pred":
        return z + (1 - t_points) * out
    if pred_type == "eps-pred":
        return (z - (1 - t_points) * out) / t_points.clamp_min(denominator_eps)
    raise ValueError("pred_type must be one of {'x-pred','eps-pred','v-pred'}")


def compute_v_loss(
    model: torch.nn.Module,
    x: torch.Tensor,
    noise: torch.Tensor,
    t: torch.Tensor,
    pred_type: str = "x-pred",
    denominator_eps: float = eps,
):
    """Shared velocity-space MSE for training and validation."""
    t_points = _point_timesteps(t, x)
    z_t = t_points[..., None] * x + (1 - t_points[..., None]) * noise
    v_target = x - noise
    out = model(z_t, t_points)
    v_pred = _prediction_to_velocity(out, z_t, t_points, pred_type, denominator_eps=denominator_eps)
    return F.mse_loss(v_pred, v_target)
