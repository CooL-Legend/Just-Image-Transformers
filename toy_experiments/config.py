"""Explicit experiment settings and checkpoint compatibility signatures."""

import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .runtime import configure_fp32, get_device


PROJECT_ROOT = Path(__file__).resolve().parents[1]
D_LIST = [2, 4, 8, 16, 128, 256, 512]
PRED_TYPES = ["x-pred", "eps-pred", "v-pred"]
SEEDS = [42, 43, 44, 45, 46]
SEED = 42
T_START = 0.001
eps = 1e-5
clip = 0.05
GRAD_CLIP_ENABLED = False
beta1, beta2 = 0.9, 0.95


@dataclass(frozen=True)
class SweepConfig:
    """Scientific and execution settings for a toy experiment."""

    dimensions: tuple = tuple(D_LIST)
    seeds: tuple = tuple(SEEDS)
    steps: int = 5000
    num_points: int = 5000
    batch_size: int = 16
    lr: float = 2e-4
    weight_decay: float = 0.0
    log_every: int = 100
    checkpoint_every: int = 250
    sampling_steps: int = 50
    device: str = field(default_factory=get_device)
    output_dir: str = str(PROJECT_ROOT / "results" / "dimension_sweep")
    turns: float = 1.5
    spiral_sign: float = -1.0
    benchmark_warmup: int = 5
    benchmark_steps: int = 10
    benchmark_repeats: int = 3
    try_compile: bool = False
    prefer_fused_adam: bool = False
    distribution: str = "spiral"
    radius: float = 2.0
    noise_std: float = 0.01
    mean: tuple = (0.0, 0.0)
    std: tuple = (1.0, 1.0)
    components: int = 8
    component_std: float = 0.12
    harmonics: int = 8
    intrinsic_dim: int = 2
    swiss_roll_start_angle: float = 1.5 * math.pi
    swiss_roll_inner_radius: float = 1.5 * math.pi
    swiss_roll_radial_growth_per_turn: float = 2 * math.pi
    swiss_roll_flat_range: tuple = (0.0, 21.0)


def experiment_preset(name="quick_spiral"):
    """Return an editable SweepConfig, with a distinct results folder for each preset."""
    quick = dict(dimensions=(2, 16), seeds=(SEED,), steps=200, batch_size=1,
                 num_points=512, log_every=25, checkpoint_every=50,
                 benchmark_warmup=1, benchmark_steps=2, benchmark_repeats=1)
    presets = {
        "quick_spiral": quick,
        "spiral_baseline": dict(dimensions=(16,), seeds=(SEED,)),
        "spiral_extended": dict(dimensions=(16,), seeds=(SEED,), num_points=10000,
                                turns=2.5, spiral_sign=1.0),
        "figure_2": dict(dimensions=(2, 8, 16, 512), seeds=(SEED,)),
        "dimension_sweep": {},
        "normal": dict(quick, distribution="normal"),
        "ring_mixture": dict(quick, distribution="mixture"),
    }
    if name not in presets:
        raise ValueError(f"Unknown preset {name!r}. Choose from {', '.join(presets)}.")
    return SweepConfig(output_dir=str(PROJECT_ROOT / "results" / name), **presets[name])


def validate_config(config):
    for key in ("steps", "num_points", "batch_size", "log_every", "checkpoint_every",
                "sampling_steps", "benchmark_steps", "benchmark_repeats"):
        value = getattr(config, key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config.benchmark_warmup < 0:
        raise ValueError("benchmark_warmup cannot be negative")
    for name, values, minimum in (("dimensions", config.dimensions, 2), ("seeds", config.seeds, 0)):
        if not values or len(set(values)) != len(values):
            raise ValueError(f"{name} must be nonempty and unique")
        if any(isinstance(v, bool) or not isinstance(v, int) or v < minimum for v in values):
            raise ValueError(f"Invalid {name}")
    if not math.isfinite(config.lr) or config.lr <= 0 or config.weight_decay < 0:
        raise ValueError("Invalid optimizer settings")
    if config.distribution not in ("spiral", "normal", "mixture", "fourier", "swiss_roll"):
        raise ValueError("distribution must be spiral, normal, mixture, fourier, or swiss_roll")
    if config.distribution == "fourier":
        if type(config.harmonics) is not int or config.harmonics < 1:
            raise ValueError("harmonics must be a positive integer")
        if any(D < 2 * config.harmonics for D in config.dimensions):
            raise ValueError("Fourier embeddings require D >= 2*harmonics")
    if config.distribution in ("spiral", "mixture") and not (0 < config.radius < math.inf):
        raise ValueError("radius must be positive and finite")
    if config.distribution == "spiral":
        if not (0 < config.turns < math.inf and 0 <= config.noise_std < math.inf
                and config.spiral_sign in (-1.0, 1.0)):
            raise ValueError("Invalid spiral settings")
    elif config.distribution == "normal":
        if (len(config.mean) != 2 or len(config.std) != 2
                or not all(math.isfinite(value) for value in config.mean)
                or not all(0 < value < math.inf for value in config.std)):
            raise ValueError("Use two finite means and two positive finite standard deviations")
    elif config.distribution == "mixture" and (type(config.components) is not int or config.components < 1
          or not (0 < config.component_std < math.inf)):
        raise ValueError("Use a positive component count and positive finite component_std")
    elif config.distribution == "swiss_roll":
        if type(config.intrinsic_dim) is not int or config.intrinsic_dim < 1:
            raise ValueError("Swiss-roll intrinsic dimension d must be a positive integer")
        if min(config.dimensions) < feature_dimension(config):
            raise ValueError("Swiss-roll embeddings require D >= d + 1")
        if not (0 < config.turns < math.inf and 0 <= config.noise_std < math.inf
                and math.isfinite(config.swiss_roll_start_angle)
                and 0 <= config.swiss_roll_inner_radius < math.inf
                and 0 < config.swiss_roll_radial_growth_per_turn < math.inf):
            raise ValueError("Invalid Swiss-roll geometry or noise settings")
        bounds = config.swiss_roll_flat_range
        if len(bounds) != 2 or not (-math.inf < bounds[0] < bounds[1] < math.inf):
            raise ValueError("Use two increasing finite bounds for Swiss-roll flat coordinates")
    kind = config.device.split(":")[0]
    if kind not in ("cpu", "cuda", "mps"):
        raise ValueError("device must be cpu, mps, or cuda[:index]")
    if kind == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if kind == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable")


def apply_config(config):
    """Validate explicit settings and configure precision without mutating data globals."""
    validate_config(config)
    configure_fp32()


def scientific_settings(config):
    # The original v2 spiral manifests omitted the fixed radius and noise level.
    intrinsic_dim = 2
    if config.distribution == "spiral":
        data = dict(version=2, turns=config.turns, spiral_sign=config.spiral_sign)
        if (config.radius, config.noise_std) != (2.0, 0.01):
            data.update(version=3, distribution="spiral", radius=config.radius, noise_std=config.noise_std)
    elif config.distribution == "normal":
        data = dict(version=3, distribution="normal", mean=config.mean, std=config.std)
    elif config.distribution == "fourier":
        intrinsic_dim = 1
        data = dict(version=4, distribution="fourier", harmonics=config.harmonics,
                    dimensions_linear=2 * config.harmonics, normalization="1/sqrt(K)")
    elif config.distribution == "swiss_roll":
        intrinsic_dim = config.intrinsic_dim
        data = dict(version=5, distribution="swiss_roll", turns=config.turns,
                    start_angle=config.swiss_roll_start_angle, inner_radius=config.swiss_roll_inner_radius,
                    radial_growth_per_turn=config.swiss_roll_radial_growth_per_turn,
                    flat_range=config.swiss_roll_flat_range, noise_std=config.noise_std,
                    dimensions_linear=feature_dimension(config), projection_basis="nested")
    else:
        data = dict(version=3, distribution="mixture", components=config.components,
                    radius=config.radius, component_std=config.component_std)
    return dict(**data, model="5-linear-relu-width256", projection_seed=42,
                dimensions_intrinsic=intrinsic_dim, dtype="float32-ieee", prediction_types=PRED_TYPES,
                steps=config.steps, num_points=config.num_points, batch_size=config.batch_size,
                lr=config.lr, weight_decay=config.weight_decay, betas=[0.9, 0.95],
                denominator_eps=1e-5, grad_clip=False, sampling_steps=config.sampling_steps,
                t_start=0.001, torch_version=torch.__version__, device_type=config.device.split(":")[0])

def signature(config):
    return hashlib.sha256(json.dumps(scientific_settings(config), sort_keys=True).encode()).hexdigest()

def hardware_info(config):
    info = dict(torch=torch.__version__, cuda=torch.version.cuda, device=config.device,
                precision="IEEE FP32", python=sys.version.split()[0])
    if config.device.startswith("cuda"):
        props = torch.cuda.get_device_properties(config.device)
        info.update(gpu=props.name, gpu_memory_bytes=props.total_memory,
                    capability=list(torch.cuda.get_device_capability(config.device)))
    return info


def feature_dimension(config):
    if config.distribution == "fourier":
        return 2 * config.harmonics
    if config.distribution == "swiss_roll":
        return config.intrinsic_dim + 1
    return 2


def projected_samples_key(distribution):
    return "samples_features" if distribution in ("fourier", "swiss_roll") else "samples_2d"


def quality_metric(config):
    return "sliced_W1_features" if projected_samples_key(config.distribution) == "samples_features" else "sliced_W1_2d"
