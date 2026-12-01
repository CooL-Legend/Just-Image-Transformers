"""Staged runner and notebook helpers for standardized E0 (Spiral) and E1 (Fourier) experiments."""

import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .config import E0_DIMENSIONS, E1_HARMONICS, PROJECT_ROOT, SEED, SEEDS, experiment_preset, validate_config
from .sweep import run_sweep


def build_e0_config(
    *,
    dimensions=E0_DIMENSIONS,
    seeds=tuple(SEEDS),
    steps: int = 20000,
    output_dir: Path | str | None = None,
    **overrides,
):
    """Build a standardized v2 E0 (Spiral) configuration."""
    base = experiment_preset("e0_spiral")
    folder = Path(output_dir) if output_dir is not None else PROJECT_ROOT / "results" / "e0_spiral"
    config = replace(
        base,
        dimensions=tuple(dimensions),
        seeds=tuple(seeds),
        steps=steps,
        output_dir=str(folder),
        **overrides,
    )
    validate_config(config)
    return config


def build_e1_configs(
    *,
    harmonics=E1_HARMONICS,
    seeds=tuple(SEEDS),
    steps: int = 20000,
    output_root: Path | str | None = None,
    **overrides,
):
    """Build per-K standardized v2 E1 (Fourier) configurations sharing one output root."""
    base = experiment_preset("e1_fourier")
    root = Path(output_root) if output_root is not None else PROJECT_ROOT / "results" / "e1_fourier"
    configs = {}
    for k in harmonics:
        cfg = replace(
            base,
            harmonics=int(k),
            seeds=tuple(seeds),
            steps=steps,
            output_dir=str(root / f"K_{k}"),
            **overrides,
        )
        validate_config(cfg)
        configs[int(k)] = cfg
    return configs


def _write_csv_atomic(path: Path, frame: pd.DataFrame):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        temp = Path(temp_dir) / path.name
        frame.to_csv(temp, index=False)
        temp.replace(path)


def run_e1_sweep(configs: dict, output_root: Path | str):
    """Run all configured K experiments sequentially and export unified E1 CSV tables."""
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    buckets = {
        "quality": [],
        "summary": [],
        "balanced_summary": [],
        "per_timestep": [],
        "singular_values": [],
        "milestones": [],
        "coverage": [],
    }
    outputs = {}
    exit_code = 0
    for k, config in configs.items():
        print(f"\nE1 Fourier: K={k} (2K={2 * k}), D={config.dimensions[0]}, steps={config.steps}")
        output = run_sweep(config)
        outputs[k] = output
        for name in buckets:
            frame = output[name].copy()
            if not frame.empty or name in ("quality", "coverage"):
                frame.insert(0, "K", k)
                frame.insert(1, "linear_dim", 2 * k)
                buckets[name].append(frame)
        if not output["coverage"]["status"].eq("complete").all():
            exit_code = 130
            break

    aggregated = {}
    for name, frames in buckets.items():
        combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        aggregated[name] = combined
        _write_csv_atomic(root / f"sweep_{name}.csv", combined)
    return dict(outputs=outputs, exit_code=exit_code, **aggregated)


def describe_config(config):
    """Print a concise summary of a v2 standardized SweepConfig."""
    pts = config.batch_size if config.pipeline_version >= 2 else config.batch_size * config.num_points
    print(
        f"{config.distribution} on {config.device} · v{config.pipeline_version} · "
        f"D={config.dimensions} · targets={config.prediction_types} · seeds={config.seeds}"
    )
    print(
        f"{config.steps:,} steps · batch_size={pts:,} · val={config.val_samples:,} · "
        f"test={config.test_samples:,} · t=[{config.t_min}, {config.t_max}] ({config.t_range_mode})"
    )
    print(f"output: {config.output_dir}")


def stage_configs(
    stage: str,
    *,
    output_root: Path | str | None = None,
    device: str | None = None,
    steps: int | None = None,
    seeds=None,
):
    """Return E0 and/or E1 configs matching the staged verification and experiment table."""
    root = Path(output_root) if output_root is not None else PROJECT_ROOT / "results"
    common = {}
    if device is not None:
        common["device"] = device

    if stage == "smoke":
        s = tuple(seeds) if seeds is not None else (SEED,)
        n_steps = 100 if steps is None else steps
        smoke_kw = dict(
            val_samples=512,
            test_samples=512,
            generated_samples=512,
            eval_batch_size=256,
            log_every=50,
            checkpoint_every=100,
            milestone_steps=(50, 100) if n_steps == 100 else (),
            benchmark_warmup=1,
            benchmark_steps=2,
            benchmark_repeats=1,
            **common,
        )
        return dict(
            e0=build_e0_config(
                dimensions=(2, 512), seeds=s, steps=n_steps, output_dir=root / "smoke_e0", **smoke_kw
            ),
            e1=build_e1_configs(
                harmonics=(1, 8, 256), seeds=s, steps=n_steps, output_root=root / "smoke_e1", **smoke_kw
            ),
            e1_root=root / "smoke_e1",
        )
    if stage == "e0_pilot":
        return dict(
            e0=build_e0_config(
                dimensions=(2, 256, 512),
                seeds=tuple(seeds) if seeds is not None else (SEED,),
                steps=20000 if steps is None else steps,
                output_dir=root / "e0_pilot",
                **common,
            )
        )
    if stage == "e1_pilot":
        e1_root = root / "e1_pilot"
        return dict(
            e1=build_e1_configs(
                harmonics=(1, 64, 128, 256),
                seeds=tuple(seeds) if seeds is not None else (SEED,),
                steps=20000 if steps is None else steps,
                output_root=e1_root,
                **common,
            ),
            e1_root=e1_root,
        )
    if stage == "convergence":
        s = tuple(seeds) if seeds is not None else (SEED,)
        n_steps = 40000 if steps is None else steps
        conv_kw = dict(milestone_steps=(5000, 10000, 20000, 40000), **common)
        e1_root = root / "e1_convergence"
        return dict(
            e0=build_e0_config(
                dimensions=(512,), seeds=s, steps=n_steps, output_dir=root / "e0_convergence", **conv_kw
            ),
            e1=build_e1_configs(
                harmonics=(64, 256), seeds=s, steps=n_steps, output_root=e1_root, **conv_kw
            ),
            e1_root=e1_root,
        )
    if stage == "e0":
        return dict(
            e0=build_e0_config(
                dimensions=E0_DIMENSIONS,
                seeds=tuple(seeds) if seeds is not None else tuple(SEEDS),
                steps=20000 if steps is None else steps,
                output_dir=root / "e0_spiral",
                **common,
            )
        )
    if stage == "e1":
        e1_root = root / "e1_fourier"
        return dict(
            e1=build_e1_configs(
                harmonics=E1_HARMONICS,
                seeds=tuple(seeds) if seeds is not None else tuple(SEEDS),
                steps=20000 if steps is None else steps,
                output_root=e1_root,
                **common,
            ),
            e1_root=e1_root,
        )
    raise ValueError(f"Unknown stage {stage!r}")


def run_stage(stage: str, **kwargs):
    """Execute any configured stage (smoke, e0_pilot, e1_pilot, convergence, e0, e1)."""
    bundle = stage_configs(stage, **kwargs)
    results = {}
    if "e0" in bundle:
        results["e0"] = run_sweep(bundle["e0"])
    if "e1" in bundle:
        results["e1"] = run_e1_sweep(bundle["e1"], bundle["e1_root"])
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--stage",
        choices=("smoke", "e0_pilot", "e1_pilot", "convergence", "e0", "e1"),
        default="smoke",
        help="Experiment stage to run or resume",
    )
    parser.add_argument("--steps", type=int, help="Optional override for training steps (e.g. 40000)")
    parser.add_argument("--seeds", type=int, nargs="+", help="Optional override for random seeds")
    parser.add_argument("--device", help="Device override (cpu, mps, cuda)")
    parser.add_argument("--output-root", type=Path, help="Base results folder")
    args = parser.parse_args(argv)

    run_stage(
        args.stage,
        output_root=args.output_root,
        device=args.device,
        steps=args.steps,
        seeds=args.seeds,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
