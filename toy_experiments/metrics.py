"""Sliced Wasserstein distance and ambient off-plane residuals."""

import math

import torch


@torch.no_grad()
def sliced_wasserstein_1(samples, reference, num_directions=128):
    """Mean 1D Wasserstein-1 over fixed unit directions in feature coordinates."""
    # Transfer first: MPS cannot cast directly into a float64 CPU destination.
    samples = torch.as_tensor(samples).detach().cpu().to(dtype=torch.float64)
    reference = torch.as_tensor(reference).detach().cpu().to(dtype=torch.float64)
    if samples.ndim != 2 or samples.shape[1] < 1 or samples.shape != reference.shape or (len(samples) == 0):
        raise ValueError('Use nonempty, equally sized (N, d) samples and reference')
    if not torch.isfinite(samples).all() or not torch.isfinite(reference).all():
        raise FloatingPointError('Distribution metrics require finite samples')
    if not isinstance(num_directions, int) or num_directions < 1:
        raise ValueError('num_directions must be positive')
    if samples.shape[1] == 2:
        angles = torch.arange(num_directions, dtype=torch.float64) * (math.pi / num_directions)
        directions = torch.stack((angles.cos(), angles.sin()), dim=0)
    else:
        generator = torch.Generator().manual_seed(42)
        directions = torch.randn(samples.shape[1], num_directions, generator=generator, dtype=torch.float64)
        directions /= directions.norm(dim=0, keepdim=True)
    a = (samples @ directions).sort(dim=0).values
    b = (reference @ directions).sort(dim=0).values
    return (a - b).abs().mean().item()

@torch.no_grad()
def off_plane_rms(samples_D, P):
    """RMS Euclidean distance to the embedded plane, without dimension normalization."""
    z = samples_D.detach().cpu().to(dtype=torch.float64)
    projection = P.detach().cpu().to(dtype=torch.float64)
    if z.ndim != 2 or projection.ndim != 2 or z.shape[1] != projection.shape[0] or (len(z) == 0):
        raise ValueError('Require samples (N, D) and projection (D, d)')
    if not torch.isfinite(z).all() or not torch.isfinite(projection).all():
        raise FloatingPointError('Off-plane metric requires finite inputs')
    residual = z - z @ projection @ projection.T
    return residual.square().sum(dim=-1).mean().sqrt().item()
