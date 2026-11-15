"""Fixed orthogonal projections and unnormalized noisy spiral data."""

import math

import torch

from .config import SEED, SweepConfig


def make_projection(D: int, d: int, device="cpu"):
    """Fixed column-orthogonal P in R^{D x d}, independent of call order."""
    if not 1 <= d <= D:
        raise ValueError("Require 1 <= d <= D")
    projection_generator = torch.Generator(device="cpu").manual_seed(SEED + D)
    g = torch.randn((D, d), generator=projection_generator, device="cpu")
    P, _ = torch.linalg.qr(g, mode="reduced")
    return P.to(device)

def sample_underlying_data(batch_size: int, d: int = 2, turns: float | None = None,
                           noise_std: float = 0.01, device: str = "cpu", config=None):
    """Draw (batch_size, config.num_points, 2) noisy spiral points."""
    if d != 2:
        raise NotImplementedError(f"only d=2 is implemented, got d={d}")
    config = config or SweepConfig()
    turns = config.turns if turns is None else turns
    t = torch.rand(batch_size, config.num_points, device=device) ** 0.5
    theta = 2 * math.pi * turns * t
    r = 2.0 * t
    nx = torch.randn(batch_size, config.num_points, device=device) * noise_std
    ny = torch.randn(batch_size, config.num_points, device=device) * noise_std
    x = r * torch.cos(theta) + nx
    y = r * torch.sin(theta) + ny
    return config.spiral_sign * torch.stack([x, y], dim=-1)



def sample_observations(batch_size: int, P: torch.Tensor, device: str = "cpu", config=None):
    x = sample_underlying_data(batch_size, d=P.shape[1], device=device, config=config)
    return x, x @ P.to(device).T

# Preserve the original spiral scale: no normalization or centering.
# Author clarification: https://github.com/LTH14/JiT/issues/9#issuecomment-3552759869
