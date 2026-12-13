"""Explicit experiment settings, standardized v2 configuration, and checkpoint signatures."""

import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .runtime import configure_fp32, get_device


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PIPELINE_VERSION = 2
D_LIST = [2, 4, 8, 16, 128, 256, 512]
E0_DIMENSIONS = (2, 8, 16, 64, 128, 256, 512)
E1_HARMONICS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
E2_INTRINSIC_DIMS = (1, 2, 4, 8, 16, 32, 64)
E3A_HARMONICS = (1, 64, 128, 256)
E3A_WIDTHS = (128, 256, 512, 1024)
E3B_INTRINSIC_DIMS = (1, 8, 64)
E3B_WIDTHS = (128, 256, 512, 1024)
E3C_DIMENSIONS = (128, 256, 512)
E3C_RATIOS = (0.5, 1.0, 2.0, 4.0)
E3C_HARMONICS = 8
E3_CONVERGENCE_MILESTONES = (5000, 10000, 20000, 30000, 40000)
E4A_GRID_SIZES = (2048, 4096, 8192)
E4A_DEFAULT_GRID_SIZE = 8192
E4A_SOLVER_VERSION = "e4a-bayes-v1"
FOURIER_GROUPINGS = ("contiguous", "interleaved")
PRED_TYPES = ["x-pred", "eps-pred", "v-pred"]
STANDARD_PRED_TYPES = ("x-pred", "v-pred", "eps-pred")
E1_PRED_TYPES = ("x-pred", "v-pred")
SKIP_MODES = ("none", "identity", "learned_t", "neg_inv_1mt", "target_optimal_t")
E2_SKIP_MODES = ("none", "identity")
E2_TIME_SKIP_MODES = ("learned_t", "target_optimal_t")
TARGET_OPTIMAL_SKIP_SIGNS = {"x-pred": 0.0, "v-pred": -1.0, "eps-pred": 1.0}
SEEDS = [42, 43, 44, 45, 46]
SEED = 42
T_START = 0.001
eps = 1e-5
clip = 0.05
GRAD_CLIP_ENABLED = False
beta1, beta2 = 0.9, 0.95
DEFAULT_MILESTONE_STEPS = (5000, 10000, 20000)
DEFAULT_DENOISING_TIMES = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95)


@dataclass(frozen=True)
class SweepConfig:
    """Scientific and execution settings for a toy experiment."""

    pipeline_version: int = PIPELINE_VERSION
    dimensions: tuple = (512,)
    prediction_types: tuple = STANDARD_PRED_TYPES
    seeds: tuple = tuple(SEEDS)
    steps: int = 20000
    batch_size: int = 512
    val_samples: int = 10000
    test_samples: int = 10000
    generated_samples: int = 10000
    eval_batch_size: int = 1024
    num_points: int = 5000  # Used only when pipeline_version == 1.
    hidden_dim: int = 256
    hidden_layers: int = 4
    activation: str = "relu"
    hidden_init: str = "kaiming_uniform"
    output_init: str = "xavier_uniform"
    bias_init: str = "zeros"
    skip_mode: str = "none"
    skip_hidden_dim: int = 32
    skip_init: str = "identity"
    lr: float = 2e-4
    betas: tuple = (beta1, beta2)
    weight_decay: float = 0.0
    time_mu: float = -0.8
    time_sigma: float = 0.8
    t_min: float = 0.05
    t_max: float = 0.95
    t_range_mode: str = "reject"
    signal_normalization: str = "unit_average_variance"
    target_signal_energy: float = 512.0
    nested_projection: bool = True
    per_seed_projection: bool = True
    log_every: int = 500
    checkpoint_every: int = 2000
    milestone_steps: tuple = DEFAULT_MILESTONE_STEPS
    evaluate_milestones: bool = True
    sampling_steps: int = 50
    sampling_t_start: float = 0.0
    sampling_denominator_eps: float = 0.05
    denoising_eval_times: tuple = DEFAULT_DENOISING_TIMES
    log_grad_norms: bool = False
    device: str = field(default_factory=get_device)
    output_dir: str = str(PROJECT_ROOT / "results" / "standardized_e0")
    turns: float = 1.5
    spiral_sign: float = -1.0
    benchmark_warmup: int = 5
    benchmark_steps: int = 10
    benchmark_repeats: int = 3
    try_compile: bool = False
    prefer_fused_adam: bool = False
    distribution: str = "spiral"
    radius: float = 2.0
    noise_std: float = 0.0
    mean: tuple = (0.0, 0.0)
    std: tuple = (1.0, 1.0)
    components: int = 8
    component_std: float = 0.12
    harmonics: int = 8
    fourier_latent_dim: int = 1
    fourier_grouping: str = "contiguous"
    intrinsic_dim: int = 2
    swiss_roll_start_angle: float = 1.5 * math.pi
    swiss_roll_inner_radius: float = 1.5 * math.pi
    swiss_roll_radial_growth_per_turn: float = 2 * math.pi
    swiss_roll_flat_range: tuple = (0.0, 21.0)


def _legacy_v1_base(**overrides):
    base = dict(
        pipeline_version=1,
        dimensions=tuple(D_LIST),
        prediction_types=tuple(PRED_TYPES),
        seeds=tuple(SEEDS),
        steps=5000,
        num_points=5000,
        batch_size=16,
        val_samples=80000,
        test_samples=5000,
        generated_samples=5000,
        eval_batch_size=1024,
        hidden_init="pytorch_default",
        output_init="pytorch_default",
        bias_init="pytorch_default",
        t_range_mode="unbounded",
        signal_normalization="none",
        nested_projection=False,
        per_seed_projection=False,
        log_every=100,
        checkpoint_every=250,
        milestone_steps=(),
        evaluate_milestones=False,
        sampling_t_start=T_START,
        sampling_denominator_eps=eps,
        noise_std=0.01,
    )
    base.update(overrides)
    return base


def experiment_preset(name="e0_spiral"):
    """Return an editable SweepConfig, with a distinct results folder for each preset."""
    quick_v1 = _legacy_v1_base(
        dimensions=(2, 16), seeds=(SEED,), steps=200, batch_size=1, num_points=512,
        val_samples=512, test_samples=512, generated_samples=512,
        log_every=25, checkpoint_every=50, benchmark_warmup=1, benchmark_steps=2, benchmark_repeats=1,
    )
    quick_smoke = dict(
        dimensions=(16,), seeds=(SEED,), steps=100, batch_size=64,
        val_samples=512, test_samples=512, generated_samples=512, eval_batch_size=256,
        log_every=50, checkpoint_every=100, milestone_steps=(50, 100), evaluate_milestones=True,
        benchmark_warmup=1, benchmark_steps=2, benchmark_repeats=1,
    )
    presets = {
        "e0_spiral": dict(dimensions=E0_DIMENSIONS, distribution="spiral", prediction_types=STANDARD_PRED_TYPES),
        "e0_pilot": dict(dimensions=(2, 256, 512), seeds=(SEED,), distribution="spiral", prediction_types=STANDARD_PRED_TYPES),
        "e1_fourier": dict(dimensions=(512,), distribution="fourier", harmonics=8, prediction_types=E1_PRED_TYPES),
        "e1_pilot": dict(dimensions=(512,), seeds=(SEED,), distribution="fourier", harmonics=8, prediction_types=E1_PRED_TYPES),
        "e2_intrinsic_dim": dict(
            dimensions=(512,),
            distribution="fourier",
            harmonics=64,
            fourier_latent_dim=1,
            fourier_grouping="contiguous",
            prediction_types=E1_PRED_TYPES,
        ),
        "e2_residual": dict(dimensions=(512,), distribution="spiral", prediction_types=STANDARD_PRED_TYPES, skip_mode="identity"),
        "e2_pilot": dict(dimensions=(512,), seeds=(SEED,), distribution="spiral", prediction_types=STANDARD_PRED_TYPES, skip_mode="identity"),
        "e3a_rank_width": dict(
            dimensions=(512,),
            distribution="fourier",
            harmonics=64,
            fourier_latent_dim=1,
            hidden_dim=256,
            prediction_types=E1_PRED_TYPES,
        ),
        "e3b_intrinsic_width": dict(
            dimensions=(512,),
            distribution="fourier",
            harmonics=64,
            fourier_latent_dim=8,
            fourier_grouping="contiguous",
            hidden_dim=256,
            prediction_types=E1_PRED_TYPES,
        ),
        "e3c_capacity_ratio": dict(
            dimensions=(512,),
            distribution="fourier",
            harmonics=E3C_HARMONICS,
            fourier_latent_dim=1,
            hidden_dim=256,
            prediction_types=E1_PRED_TYPES,
        ),
        "quick_smoke": quick_smoke,
        "swiss_roll": dict(dimensions=(512,), distribution="swiss_roll", prediction_types=STANDARD_PRED_TYPES),
        "normal": dict(dimensions=(512,), distribution="normal"),
        "ring_mixture": dict(dimensions=(512,), distribution="mixture"),
        "quick_spiral": quick_v1,
        "spiral_baseline": _legacy_v1_base(dimensions=(16,), seeds=(SEED,)),
        "spiral_extended": _legacy_v1_base(dimensions=(16,), seeds=(SEED,), num_points=10000,
                                           val_samples=160000, test_samples=10000, generated_samples=10000,
                                           turns=2.5, spiral_sign=1.0),
        "figure_2": _legacy_v1_base(dimensions=(2, 8, 16, 512), seeds=(SEED,)),
        "dimension_sweep": _legacy_v1_base(),
    }
    if name not in presets:
        raise ValueError(f"Unknown preset {name!r}. Choose from {', '.join(presets)}.")
    return SweepConfig(output_dir=str(PROJECT_ROOT / "results" / name), **presets[name])


def _is_pos_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def width_for_ratio(D: int, ratio: float) -> int:
    """Compute integer network width h from ambient dimension D and target ratio D / h."""
    if not _is_pos_int(D):
        raise ValueError(f"Ambient dimension D must be a positive integer, got {D!r}")
    if isinstance(ratio, bool) or not math.isfinite(ratio) or ratio <= 0.0:
        raise ValueError(f"Capacity ratio D/h must be positive and finite, got {ratio!r}")
    width_float = D / float(ratio)
    width = int(round(width_float))
    if width < 1 or not math.isclose(width_float, float(width), rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"D={D} divided by ratio={ratio} must yield an exact positive integer width")
    return width


def _validate_distribution(config):
    dist = config.distribution
    if dist not in ("spiral", "normal", "mixture", "fourier", "swiss_roll"):
        raise ValueError("distribution must be spiral, normal, mixture, fourier, or swiss_roll")
    if dist == "fourier":
        if not _is_pos_int(config.harmonics):
            raise ValueError("harmonics must be a positive integer")
        if not _is_pos_int(config.fourier_latent_dim) or config.fourier_latent_dim > config.harmonics:
            raise ValueError("fourier_latent_dim must be an integer in [1, harmonics]")
        if config.fourier_grouping not in FOURIER_GROUPINGS:
            raise ValueError(f"fourier_grouping must be one of {FOURIER_GROUPINGS}")
        if any(D < 2 * config.harmonics for D in config.dimensions):
            raise ValueError("Fourier embeddings require D >= 2*harmonics")
    if dist in ("spiral", "mixture") and not (0 < config.radius < math.inf):
        raise ValueError("radius must be positive and finite")
    if dist == "spiral":
        if not (0 < config.turns < math.inf and 0 <= config.noise_std < math.inf
                and config.spiral_sign in (-1.0, 1.0)):
            raise ValueError("Invalid spiral settings")
    elif dist == "normal":
        if (len(config.mean) != 2 or len(config.std) != 2
                or not all(math.isfinite(value) for value in config.mean)
                or not all(0 < value < math.inf for value in config.std)):
            raise ValueError("Use two finite means and two positive finite standard deviations")
    elif dist == "mixture":
        if not _is_pos_int(config.components) or not (0 < config.component_std < math.inf):
            raise ValueError("Use a positive component count and positive finite component_std")
    elif dist == "swiss_roll":
        if not _is_pos_int(config.intrinsic_dim):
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


def validate_config(config):
    if config.pipeline_version not in (1, 2):
        raise ValueError("pipeline_version must be 1 or 2")
    int_keys = ("steps", "batch_size", "val_samples", "test_samples", "generated_samples",
                "eval_batch_size", "hidden_dim", "hidden_layers", "log_every",
                "checkpoint_every", "sampling_steps", "benchmark_steps", "benchmark_repeats")
    if config.pipeline_version == 1:
        int_keys = (*int_keys, "num_points")
    for key in int_keys:
        if not _is_pos_int(getattr(config, key)):
            raise ValueError(f"{key} must be a positive integer")
    if config.benchmark_warmup < 0:
        raise ValueError("benchmark_warmup cannot be negative")
    for name, values, minimum in (("dimensions", config.dimensions, 2), ("seeds", config.seeds, 0)):
        if not values or len(set(values)) != len(values):
            raise ValueError(f"{name} must be nonempty and unique")
        if any(isinstance(v, bool) or not isinstance(v, int) or v < minimum for v in values):
            raise ValueError(f"Invalid {name}")
    if (not config.prediction_types or len(set(config.prediction_types)) != len(config.prediction_types)
            or any(p not in PRED_TYPES for p in config.prediction_types)):
        raise ValueError("prediction_types must be a nonempty unique subset of PRED_TYPES")
    if any(not _is_pos_int(m) for m in config.milestone_steps) or len(set(config.milestone_steps)) != len(config.milestone_steps):
        raise ValueError("milestone_steps must contain unique positive integers")
    if not math.isfinite(config.lr) or config.lr <= 0 or config.weight_decay < 0:
        raise ValueError("Invalid optimizer settings")
    if len(config.betas) != 2 or not all(0.0 < b < 1.0 for b in config.betas):
        raise ValueError("betas must contain two floats strictly in (0, 1)")
    if config.activation not in ("relu", "gelu", "silu"):
        raise ValueError("activation must be relu, gelu, or silu")
    if config.hidden_init not in ("kaiming_uniform", "pytorch_default"):
        raise ValueError("Invalid hidden_init")
    if config.output_init not in ("xavier_uniform", "kaiming_uniform", "pytorch_default"):
        raise ValueError("Invalid output_init")
    if config.bias_init not in ("zeros", "pytorch_default"):
        raise ValueError("Invalid bias_init")
    if config.skip_mode not in SKIP_MODES:
        raise ValueError(f"skip_mode must be one of {SKIP_MODES}")
    if not _is_pos_int(config.skip_hidden_dim):
        raise ValueError("skip_hidden_dim must be a positive integer")
    if config.skip_init not in ("identity", "zeros"):
        raise ValueError("skip_init must be 'identity' or 'zeros'")
    if not math.isfinite(config.time_mu) or not (0.0 < config.time_sigma < math.inf):
        raise ValueError("Invalid logit-normal time parameters")
    if not (0.0 < config.t_min < config.t_max < 1.0):
        raise ValueError("Require 0 < t_min < t_max < 1")
    if config.t_range_mode not in ("reject", "clamp", "unbounded"):
        raise ValueError("t_range_mode must be reject, clamp, or unbounded")
    if config.signal_normalization not in ("unit_average_variance", "none", "fixed_energy"):
        raise ValueError("signal_normalization must be unit_average_variance, fixed_energy, or none")
    if config.signal_normalization == "fixed_energy":
        if (
            isinstance(config.target_signal_energy, bool)
            or not math.isfinite(config.target_signal_energy)
            or config.target_signal_energy <= 0.0
        ):
            raise ValueError("target_signal_energy must be positive and finite when signal_normalization='fixed_energy'")
    if not (0.0 <= config.sampling_t_start < 1.0) or not (0.0 < config.sampling_denominator_eps < 1.0):
        raise ValueError("Invalid sampler boundary parameters")
    if any(not (0.0 < t < 1.0) for t in config.denoising_eval_times):
        raise ValueError("denoising_eval_times must lie strictly inside (0, 1)")
    _validate_distribution(config)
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


def _distribution_settings(config):
    intrinsic_dim = 2
    if config.distribution == "spiral":
        intrinsic_dim = 1 if (config.pipeline_version >= 2 and config.noise_std == 0.0) else 2
        data = dict(version=2, turns=config.turns, spiral_sign=config.spiral_sign)
        if config.pipeline_version >= 2 or (config.radius, config.noise_std) != (2.0, 0.01):
            data.update(version=3, distribution="spiral", radius=config.radius, noise_std=config.noise_std)
    elif config.distribution == "normal":
        data = dict(version=3, distribution="normal", mean=list(config.mean), std=list(config.std))
    elif config.distribution == "fourier":
        intrinsic_dim = config.fourier_latent_dim
        data = dict(
            version=4,
            distribution="fourier",
            harmonics=config.harmonics,
            dimensions_linear=2 * config.harmonics,
            normalization="1/sqrt(K)",
        )
        if config.fourier_latent_dim > 1:
            data["fourier_grouping"] = config.fourier_grouping
    elif config.distribution == "swiss_roll":
        intrinsic_dim = config.intrinsic_dim
        data = dict(version=5, distribution="swiss_roll", turns=config.turns,
                    start_angle=config.swiss_roll_start_angle, inner_radius=config.swiss_roll_inner_radius,
                    radial_growth_per_turn=config.swiss_roll_radial_growth_per_turn,
                    flat_range=list(config.swiss_roll_flat_range), noise_std=config.noise_std,
                    dimensions_linear=feature_dimension(config), projection_basis="nested")
    else:
        data = dict(version=3, distribution="mixture", components=config.components,
                    radius=config.radius, component_std=config.component_std)
    return data, intrinsic_dim


def scientific_settings(config):
    data, intrinsic_dim = _distribution_settings(config)
    if config.pipeline_version == 1:
        # Preserve original v1 settings schema and checkpoint signature compatibility.
        if config.distribution == "normal":
            data["mean"], data["std"] = config.mean, config.std
        elif config.distribution == "swiss_roll":
            data["flat_range"] = config.swiss_roll_flat_range
        return dict(**data, model="5-linear-relu-width256", projection_seed=42,
                    dimensions_intrinsic=intrinsic_dim, dtype="float32-ieee", prediction_types=PRED_TYPES,
                    steps=config.steps, num_points=config.num_points, batch_size=config.batch_size,
                    lr=config.lr, weight_decay=config.weight_decay, betas=[0.9, 0.95],
                    denominator_eps=1e-5, grad_clip=False, sampling_steps=config.sampling_steps,
                    t_start=0.001, torch_version=torch.__version__, device_type=config.device.split(":")[0])

    # v2 intentionally omits `steps` from the compatibility signature so constant-LR runs
    # can resume seamlessly from 20k to 40k steps as a convergence control.
    model_settings = dict(
        hidden_dim=config.hidden_dim,
        hidden_layers=config.hidden_layers,
        activation=config.activation,
        hidden_init=config.hidden_init,
        output_init=config.output_init,
        bias_init=config.bias_init,
    )
    if config.skip_mode != "none":
        # Omit default skip settings so baseline E0/E1 checkpoint signatures remain unchanged.
        model_settings["skip_mode"] = config.skip_mode
        if config.skip_mode == "learned_t":
            model_settings["skip_hidden_dim"] = config.skip_hidden_dim
            model_settings["skip_init"] = config.skip_init
    settings = dict(
        pipeline_version=config.pipeline_version,
        **data,
        dimensions_intrinsic=intrinsic_dim,
        signal_normalization=config.signal_normalization,
        nested_projection=config.nested_projection,
        per_seed_projection=config.per_seed_projection,
        model=model_settings,
        dtype="float32-ieee",
        prediction_types=list(config.prediction_types),
        batch_size=config.batch_size,
        val_samples=config.val_samples,
        test_samples=config.test_samples,
        generated_samples=config.generated_samples,
        lr=config.lr,
        weight_decay=config.weight_decay,
        betas=list(config.betas),
        grad_clip=False,
        time_mu=config.time_mu,
        time_sigma=config.time_sigma,
        t_min=config.t_min,
        t_max=config.t_max,
        t_range_mode=config.t_range_mode,
        sampling_steps=config.sampling_steps,
        sampling_t_start=config.sampling_t_start,
        sampling_denominator_eps=config.sampling_denominator_eps,
        denoising_eval_times=list(config.denoising_eval_times),
        torch_version=torch.__version__,
        device_type=config.device.split(":")[0],
    )
    if config.signal_normalization == "fixed_energy":
        settings["target_signal_energy"] = float(config.target_signal_energy)
    return settings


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
