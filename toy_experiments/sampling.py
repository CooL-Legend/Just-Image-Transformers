"""Heun integration with a final Euler step and projection to the intrinsic plane."""

import torch

from .config import T_START
from .losses import _prediction_to_velocity
from .model import _point_timesteps


@torch.no_grad()
def velocity_from_model(model: torch.nn.Module, z: torch.Tensor, t: torch.Tensor,
                        pred_type: str = "x-pred", device: str = "cpu"):
    model.eval()
    t_points = _point_timesteps(t, z)
    return _prediction_to_velocity(model(z, t_points), z, t_points, pred_type)


@torch.no_grad()
def sample_heun(model: torch.nn.Module, D: int, num_steps: int = 50,
                pred_type: str = "x-pred", device: str = "cpu", t_start: float = T_START,
                generator=None, initial_noise=None, num_points=5000):
    """49 Heun updates + final Euler by default; returns (num_points, D).

    All targets share the same grid. Gaussian initialization at t_start=0.001
    approximates the true interpolant distribution there; it is not an exact
    t=0 initialization. No model evaluation occurs at t=0 or t=1.
    The final Euler update avoids the x-pred singularity at t=1, following
    https://github.com/LTH14/JiT/blob/main/denoiser.py .
    A supplied generator must be a CPU torch.Generator.
    """
    if not isinstance(num_steps, int) or isinstance(num_steps, bool) or num_steps < 1:
        raise ValueError("num_steps must be a positive integer")
    if not 0 < t_start < 1:
        raise ValueError("t_start must be strictly between 0 and 1")
    if pred_type not in ("x-pred", "eps-pred", "v-pred"):
        raise ValueError("Unknown pred_type")
    model.eval()
    dtype = next(model.parameters()).dtype
    if initial_noise is None:
        z = torch.randn(1, num_points, D, generator=generator, device="cpu", dtype=dtype).to(device)
    else:
        if tuple(initial_noise.shape) != (1, num_points, D):
            raise ValueError("initial_noise must have shape (1, num_points, D)")
        z = initial_noise.detach().to(device=device, dtype=dtype).clone()
    times = torch.linspace(t_start, 1.0, num_steps + 1, device=device, dtype=dtype)
    for i in range(num_steps):
        t = times[i].expand(z.shape[0])
        dt = times[i + 1] - times[i]
        k1 = velocity_from_model(model, z, t, pred_type, device=device)
        z_euler = z + dt * k1
        if i == num_steps - 1:
            z = z_euler  # Do not query the network at t=1.
        else:
            t_next = times[i + 1].expand(z.shape[0])
            k2 = velocity_from_model(model, z_euler, t_next, pred_type, device=device)
            z = z + 0.5 * dt * (k1 + k2)
        if not torch.isfinite(z).all():
            raise FloatingPointError(f"Non-finite samples for {pred_type} at ODE step {i + 1}")
    return z[0]


@torch.no_grad()
def project_back_to_2d(samples_D, P):
    return samples_D @ P.to(device=samples_D.device, dtype=samples_D.dtype)
