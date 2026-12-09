"""Fixed nested orthogonal projections, population signal normalization, and synthetic targets."""

import math

import torch

from .config import SEED, SweepConfig
from .runtime import stream_seed


def make_projection(
    D: int,
    d: int,
    device="cpu",
    *,
    seed: int = SEED,
    nested: bool = False,
    per_seed: bool = False,
):
    """Column-orthogonal P in R^{D x d}.

    When nested=True, builds a single deterministic D x D orthogonal matrix Q
    and returns its leading d columns Q[:, :d]. When per_seed=True, Q depends on
    (seed, D); otherwise it uses the legacy SEED + D projection seed.
    """
    if not 1 <= d <= D:
        raise ValueError("Require 1 <= d <= D")
    proj_seed = stream_seed(seed, "projection", D) if per_seed else (SEED + D)
    projection_generator = torch.Generator(device="cpu").manual_seed(proj_seed)
    cols = D if nested else d
    g = torch.randn((D, cols), generator=projection_generator, device="cpu", dtype=torch.float32)
    Q, R = torch.linalg.qr(g, mode="reduced")
    if nested:
        signs = torch.where(torch.diag(R) >= 0, 1.0, -1.0)
        Q = Q * signs
    return Q[:, :d].contiguous().to(device)


def population_second_moment(config) -> float:
    """Analytical E[||x_raw||_2^2] in feature coordinates prior to scaling."""
    dist = config.distribution
    if dist == "fourier":
        return 1.0
    if dist == "spiral":
        return 0.5 * (config.radius ** 2) + 2.0 * (config.noise_std ** 2)
    if dist == "normal":
        return (
            config.mean[0] ** 2
            + config.mean[1] ** 2
            + config.std[0] ** 2
            + config.std[1] ** 2
        )
    if dist == "mixture":
        return (config.radius ** 2) + 2.0 * (config.component_std ** 2)
    if dist == "swiss_roll":
        T = config.turns
        r0 = config.swiss_roll_inner_radius
        g = config.swiss_roll_radial_growth_per_turn
        a, b = config.swiss_roll_flat_range
        roll_e2 = r0 ** 2 + r0 * g * T + (g ** 2) * (T ** 2) / 3.0
        flat_e2 = (config.intrinsic_dim - 1) * (a ** 2 + a * b + b ** 2) / 3.0
        noise_e2 = (config.intrinsic_dim + 1) * (config.noise_std ** 2)
        return roll_e2 + flat_e2 + noise_e2
    raise ValueError(f"Unknown distribution {dist!r}")


def signal_scale(config, D: int) -> float:
    """Population-level normalization factor enforcing E[||x||_2^2] = D (or target_signal_energy)."""
    if config.signal_normalization == "none":
        return 1.0
    if config.signal_normalization == "fixed_energy":
        return math.sqrt(config.target_signal_energy / population_second_moment(config))
    if config.signal_normalization != "unit_average_variance":
        raise ValueError(f"Unknown signal_normalization {config.signal_normalization!r}")
    return math.sqrt(D / population_second_moment(config))


def _sample_raw_features(
    shape: tuple,
    d: int = 2,
    turns: float | None = None,
    noise_std: float | None = None,
    device: str = "cpu",
    config=None,
    *,
    generator=None,
):
    config = config or SweepConfig()
    if config.distribution == "fourier":
        latent_dim = config.fourier_latent_dim
        if latent_dim == 1:
            u = 2 * math.pi * torch.rand(shape, device=device, generator=generator)
            return fourier_features(u, config.harmonics)
        u = 2 * math.pi * torch.rand((*shape, latent_dim), device=device, generator=generator)
        return fourier_features(
            u,
            config.harmonics,
            latent_dim=latent_dim,
            grouping=config.fourier_grouping,
        )
    if config.distribution == "swiss_roll":
        turns = config.turns if turns is None else turns
        noise_std = config.noise_std if noise_std is None else noise_std
        u = turns * torch.rand(shape, device=device, generator=generator)
        low, high = config.swiss_roll_flat_range
        v = low + (high - low) * torch.rand(
            *shape, config.intrinsic_dim - 1, device=device, generator=generator
        )
        features = generalized_swiss_roll(
            u, v, start_angle=config.swiss_roll_start_angle,
            inner_radius=config.swiss_roll_inner_radius,
            radial_growth_per_turn=config.swiss_roll_radial_growth_per_turn,
        )
        if noise_std > 0:
            features += noise_std * torch.randn(features.shape, device=device, generator=generator)
        return features
    if d != 2:
        raise NotImplementedError(f"only d=2 is implemented, got d={d}")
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
    if noise_std > 0:
        nx = torch.randn(shape, device=device, generator=generator) * noise_std
        ny = torch.randn(shape, device=device, generator=generator) * noise_std
    else:
        nx = torch.zeros(shape, device=device)
        ny = torch.zeros(shape, device=device)
    x = r * torch.cos(theta) + nx
    y = r * torch.sin(theta) + ny
    return config.spiral_sign * torch.stack([x, y], dim=-1)


def sample_underlying_data(
    num_samples: int,
    d: int = 2,
    turns: float | None = None,
    noise_std: float | None = None,
    device: str = "cpu",
    config=None,
    *,
    D: int | None = None,
    generator=None,
):
    """Draw target points in feature coordinates (scaled when signal_normalization is active)."""
    config = config or SweepConfig()
    if config.pipeline_version == 1:
        shape = (num_samples, config.num_points)
    else:
        shape = (num_samples,)
    features = _sample_raw_features(
        shape, d=d, turns=turns, noise_std=noise_std, device=device, config=config, generator=generator
    )
    if config.signal_normalization != "none":
        ambient_dim = D if D is not None else config.dimensions[0]
        features = features * signal_scale(config, ambient_dim)
    return features


def sample_observations(num_samples: int, P: torch.Tensor, device: str = "cpu", config=None, *, generator=None):
    """Sample feature coordinates and embed them into ambient space via P."""
    features = sample_underlying_data(
        num_samples, d=P.shape[1], device=device, config=config, D=P.shape[0], generator=generator
    )
    return features, features @ P.to(device).T


def fourier_group_indices(K: int, latent_dim: int = 1, grouping: str = "contiguous", *, device="cpu"):
    """Assign each harmonic k in 0..K-1 to one of latent_dim independent latent variables."""
    if type(K) is not int or K < 1:
        raise ValueError("K must be a positive integer")
    if type(latent_dim) is not int or not 1 <= latent_dim <= K:
        raise ValueError("latent_dim must be an integer in [1, K]")
    idx = torch.arange(K, device=device)
    if grouping == "contiguous":
        return (idx * latent_dim) // K
    if grouping == "interleaved":
        return idx % latent_dim
    raise ValueError(f"Unknown Fourier grouping {grouping!r}")


def fourier_features(u, K, *, latent_dim: int | None = None, grouping: str = "contiguous"):
    """Interleaved cosine/sine coordinates, with unit Euclidean norm across 1 or d latents."""
    if type(K) is not int or K < 1:
        raise ValueError("K must be a positive integer")
    frequencies = torch.arange(1, K + 1, device=u.device, dtype=u.dtype)
    if latent_dim is None:
        angles = u[..., None] * frequencies
    else:
        if u.ndim < 1 or u.shape[-1] != latent_dim:
            raise ValueError(f"Expected trailing latent axis of size {latent_dim}, got shape {tuple(u.shape)}")
        group_idx = fourier_group_indices(K, latent_dim, grouping, device=u.device)
        angles = u[..., group_idx] * frequencies
    return torch.stack((angles.cos(), angles.sin()), dim=-1).flatten(start_dim=-2) / math.sqrt(K)


def generalized_swiss_roll(u, v, *, start_angle, inner_radius, radial_growth_per_turn):
    """Map roll positions (...,) and flat coordinates (..., d-1) into (..., d+1)."""
    angle = start_angle + 2 * math.pi * u
    radius = inner_radius + radial_growth_per_turn * u
    rolled = radius[..., None] * torch.stack((angle.cos(), angle.sin()), dim=-1)
    return torch.cat((rolled, v), dim=-1)
