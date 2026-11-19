"""Fixed orthogonal projections and synthetic 2D target distributions."""

import math

import torch

from .config import SEED, SweepConfig


def make_projection(D: int, d: int, device="cpu"):
    """Fixed column-orthogonal P in R^{D x d}, independent of call order."""
    if not 1 <= d <= D:
        raise ValueError("Require 1 <= d <= D")
    projection_generator = torch.Generator(device="cpu").manual_seed(SEED + D)
    g = torch.randn((D, d), generator=projection_generator, device="cpu", dtype=torch.float32)
    P, _ = torch.linalg.qr(g, mode="reduced")
    return P.to(device)

def sample_underlying_data(batch_size: int, d: int = 2, turns: float | None = None,
                           noise_std: float | None = None, device: str = "cpu", config=None,
                           *, generator=None):
    """Draw unnormalized points of shape (batch_size, config.num_points, 2)."""
    if d != 2:
        raise NotImplementedError(f"only d=2 is implemented, got d={d}")
    config = config or SweepConfig()
    shape = (batch_size, config.num_points)
    if config.distribution == "normal":
        noise = torch.randn(*shape, 2, device=device, generator=generator)
        return noise * noise.new_tensor(config.std) + noise.new_tensor(config.mean)
    if config.distribution == "mixture":
        component = torch.randint(config.components, shape, device=device, generator=generator)
        angle = 2 * math.pi * component.float() / config.components
        centers = config.radius * torch.stack((angle.cos(), angle.sin()), dim=-1)
        noise = torch.randn(*shape, 2, device=device, generator=generator)
        return centers + config.component_std * noise
    if config.distribution != "spiral":
        raise ValueError(f"Unknown distribution {config.distribution!r}")
    turns = config.turns if turns is None else turns
    noise_std = config.noise_std if noise_std is None else noise_std
    t = torch.rand(shape, device=device, generator=generator) ** 0.5
    theta = 2 * math.pi * turns * t
    r = config.radius * t
    nx = torch.randn(shape, device=device, generator=generator) * noise_std
    ny = torch.randn(shape, device=device, generator=generator) * noise_std
    x = r * torch.cos(theta) + nx
    y = r * torch.sin(theta) + ny
    return config.spiral_sign * torch.stack([x, y], dim=-1)


def sample_observations(batch_size: int, P: torch.Tensor, device: str = "cpu", config=None):
    x = sample_underlying_data(batch_size, d=P.shape[1], device=device, config=config)
    return x, x @ P.to(device).T
