"""Heun integration with a final Euler step and projection to intrinsic coordinates."""

import torch

from .config import T_START, eps, projected_samples_key
from .data import make_projection
from .losses import _prediction_to_velocity
from .model import Model, _point_timesteps


@torch.no_grad()
def velocity_from_model(
    model: torch.nn.Module,
    z: torch.Tensor,
    t: torch.Tensor,
    pred_type: str = "x-pred",
    device: str = "cpu",
    denominator_eps: float = eps,
    *,
    chunk_size: int | None = None,
):
    model.eval()
    if chunk_size is None or z.shape[0] <= chunk_size:
        t_points = _point_timesteps(t, z)
        return _prediction_to_velocity(model(z, t_points), z, t_points, pred_type, denominator_eps)
    outputs = []
    t_tensor = torch.as_tensor(t, device=z.device, dtype=z.dtype)
    for start in range(0, z.shape[0], chunk_size):
        stop = min(start + chunk_size, z.shape[0])
        zb = z[start:stop]
        tb = t_tensor if t_tensor.ndim == 0 or t_tensor.shape[0] == 1 else t_tensor[start:stop]
        t_points = _point_timesteps(tb, zb)
        outputs.append(_prediction_to_velocity(model(zb, t_points), zb, t_points, pred_type, denominator_eps))
    return torch.cat(outputs, dim=0)


@torch.no_grad()
def sample_heun(
    model: torch.nn.Module,
    D: int,
    num_steps: int = 50,
    pred_type: str = "x-pred",
    device: str = "cpu",
    t_start: float = 0.0,
    generator=None,
    initial_noise=None,
    num_samples: int = 10000,
    denominator_eps: float = 0.05,
    chunk_size: int | None = None,
    *,
    num_points: int | None = None,
):
    """Integrate dz/dt = v from t_start to 1.0 using (num_steps - 1) Heun + 1 final Euler step."""
    if num_points is not None:
        num_samples = num_points
    if not isinstance(num_steps, int) or isinstance(num_steps, bool) or num_steps < 1:
        raise ValueError("num_steps must be a positive integer")
    if type(num_samples) is not int or num_samples < 1:
        raise ValueError("num_samples must be a positive integer")
    if not 0.0 <= t_start < 1.0:
        raise ValueError("t_start must satisfy 0.0 <= t_start < 1.0")
    if pred_type not in ("x-pred", "eps-pred", "v-pred"):
        raise ValueError("Unknown pred_type")
    model.eval()
    dtype = next(model.parameters()).dtype
    if initial_noise is None:
        gen_device = generator.device.type if generator is not None else "cpu"
        z = torch.randn(num_samples, D, generator=generator, device=gen_device, dtype=dtype).to(device)
    else:
        if initial_noise.ndim == 3 and initial_noise.shape[0] == 1:
            initial_noise = initial_noise[0]
        if tuple(initial_noise.shape) != (num_samples, D):
            raise ValueError(f"initial_noise must have shape ({num_samples}, {D}) or (1, {num_samples}, {D})")
        z = initial_noise.detach().to(device=device, dtype=dtype).clone()

    times = torch.linspace(t_start, 1.0, num_steps + 1, device=device, dtype=dtype)
    for i in range(num_steps):
        t = times[i]
        dt = times[i + 1] - times[i]
        k1 = velocity_from_model(model, z, t, pred_type, device, denominator_eps, chunk_size=chunk_size)
        z_euler = z + dt * k1
        if i == num_steps - 1:
            z = z_euler  # Final Euler step avoids querying the network at t=1.
        else:
            t_next = times[i + 1]
            k2 = velocity_from_model(model, z_euler, t_next, pred_type, device, denominator_eps, chunk_size=chunk_size)
            z = z + 0.5 * dt * (k1 + k2)
        if not torch.isfinite(z).all():
            raise FloatingPointError(f"Non-finite samples for {pred_type} at ODE step {i + 1}")
    return z


@torch.no_grad()
def project_back_to_2d(samples_D, P):
    return samples_D @ P.to(device=samples_D.device, dtype=samples_D.dtype)


def resample_saved(path, prediction, *, seed, num_points=None, num_samples=None, num_steps=None, device="cpu"):
    """Sample from a v1/v2 grouped result.pt or an earlier standalone model.pt without training."""
    # Older grouped results store the PyTorch version as this str subclass.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        saved = torch.load(path, map_location="cpu", weights_only=True)
    D = saved["D"]
    settings = saved["settings"]
    if "records" in saved:
        weights = saved["records"][prediction]["model_state_dict"]
        projection = saved.get("projection")
        if projection is None:
            projection = make_projection(D, 2)
        if settings.get("pipeline_version", 1) >= 2:
            model_settings = dict(settings["model"])
            t_start = settings["sampling_t_start"]
            denominator_eps = settings["sampling_denominator_eps"]
            default_samples = settings["generated_samples"]
            default_steps = settings["sampling_steps"]
        else:
            model_settings = dict(
                hidden_init="pytorch_default", output_init="pytorch_default", bias_init="pytorch_default"
            )
            t_start = settings.get("t_start", T_START)
            denominator_eps = settings.get("denominator_eps", eps)
            default_samples = settings["num_points"]
            default_steps = settings["sampling_steps"]
    else:
        if prediction != saved["prediction"]:
            raise ValueError(f"This standalone model was trained for {saved['prediction']}")
        weights = saved["model_state_dict"]
        model_settings = dict(
            settings["model"],
            hidden_init="pytorch_default",
            output_init="pytorch_default",
            bias_init="pytorch_default",
        )
        projection = saved["projection"]
        t_start = settings["sampling"]["t_start"]
        denominator_eps = settings["training"]["denominator_eps"]
        default_samples = 5000
        default_steps = 50

    sample_count = num_samples if num_samples is not None else (num_points if num_points is not None else default_samples)
    steps = num_steps if num_steps is not None else default_steps
    if model_settings.get("skip_mode") in ("neg_inv_1mt", "target_optimal_t"):
        model_settings.setdefault("skip_denominator_eps", denominator_eps)
    with torch.device("meta"):
        model = Model(D, **model_settings)
    model.load_state_dict(weights, assign=True)
    ambient = sample_heun(
        model.to(device), D, steps, prediction, device, t_start,
        generator=torch.Generator(device="cpu").manual_seed(seed),
        num_samples=sample_count, denominator_eps=denominator_eps,
    ).cpu()
    coordinates = project_back_to_2d(ambient, projection)
    key = projected_samples_key(settings.get("distribution"))
    return dict(samples_D=ambient, **{key: coordinates})
