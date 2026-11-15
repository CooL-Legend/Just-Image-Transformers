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
    """Scientific and execution settings for a named spiral experiment."""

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
    if not math.isfinite(config.turns) or config.turns <= 0 or config.spiral_sign not in (-1.0, 1.0):
        raise ValueError("Invalid spiral settings")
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
    return dict(version=2, turns=config.turns, spiral_sign=config.spiral_sign, model="5-linear-relu-width256", projection_seed=42,
                dimensions_intrinsic=2, dtype="float32-ieee", prediction_types=PRED_TYPES,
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
