"""Staged runner and notebook helpers for standardized E0 (Spiral) and E1 (Fourier) experiments."""

import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .checkpoints import IncompatibleCheckpoint, load_milestone_results, load_results, read_json
from .config import (
    E0_DIMENSIONS,
    E1_HARMONICS,
    E2_INTRINSIC_DIMS,
    E2_SKIP_MODES,
    E2_TIME_SKIP_MODES,
    PROJECT_ROOT,
    SEED,
    SEEDS,
    apply_config,
    experiment_preset,
    signature,
    validate_config,
)
from .plotting import save_e1_sample_figure
from .reporting import build_reports, paired_prediction_gaps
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


def build_e2_configs(
    *,
    skip_modes=E2_SKIP_MODES,
    dimensions=(512,),
    seeds=tuple(SEEDS),
    steps: int = 20000,
    output_root: Path | str | None = None,
    **overrides,
):
    """Build per-skip-mode standardized v2 E2 (Residual) configurations sharing one output root."""
    base = experiment_preset("e2_residual")
    root = Path(output_root) if output_root is not None else PROJECT_ROOT / "results" / "e2_residual"
    configs = {}
    for mode in skip_modes:
        cfg = replace(
            base,
            skip_mode=str(mode),
            dimensions=tuple(dimensions),
            seeds=tuple(seeds),
            steps=steps,
            output_dir=str(root / f"skip_{mode}"),
            **overrides,
        )
        validate_config(cfg)
        configs[str(mode)] = cfg
    return configs


def build_e2_intrinsic_configs(
    *,
    intrinsic_dims=E2_INTRINSIC_DIMS,
    harmonics: int = 64,
    dimensions=(512,),
    seeds=tuple(SEEDS),
    steps: int = 20000,
    fourier_grouping: str = "contiguous",
    output_root: Path | str | None = None,
    **overrides,
):
    """Build per-intrinsic-dimension d standardized v2 Fourier configurations sharing one root."""
    base = experiment_preset("e2_intrinsic_dim")
    root = Path(output_root) if output_root is not None else PROJECT_ROOT / "results" / "e2_intrinsic_dim"
    configs = {}
    for d in intrinsic_dims:
        cfg = replace(
            base,
            harmonics=int(harmonics),
            fourier_latent_dim=int(d),
            fourier_grouping=str(fourier_grouping),
            dimensions=tuple(dimensions),
            seeds=tuple(seeds),
            steps=steps,
            output_dir=str(root / f"d_{d}"),
            **overrides,
        )
        validate_config(cfg)
        configs[int(d)] = cfg
    return configs


_VARIANT_TABLES = (
    "quality",
    "summary",
    "balanced_summary",
    "per_timestep",
    "singular_values",
    "milestones",
    "coverage",
)


def extend_e2_configs(
    configs: dict,
    *,
    skip_modes=E2_TIME_SKIP_MODES,
    output_root: Path | str | None = None,
    **overrides,
):
    """Derive matched E2 time-dependent skip configs inheriting settings from existing E2 configs."""
    if not configs:
        raise ValueError("configs must not be empty")
    template = next(iter(configs.values()))
    root = Path(output_root) if output_root is not None else Path(template.output_dir).parent
    extended = {}
    for mode in skip_modes:
        cfg = replace(
            template,
            skip_mode=str(mode),
            output_dir=str(root / f"skip_{mode}"),
            **overrides,
        )
        validate_config(cfg)
        extended[str(mode)] = cfg
    return extended


def _write_csv_atomic(path: Path, frame: pd.DataFrame):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        temp = Path(temp_dir) / path.name
        frame.to_csv(temp, index=False)
        temp.replace(path)


def _run_variant_sweep(
    configs: dict,
    output_root: Path | str,
    *,
    banner_fn,
    insert_cols_fn,
    extra_tables=(),
    csv_prefix: str = "sweep",
    run_fn=run_sweep,
):
    """Run all variant configs sequentially and export unified sweep CSV tables."""
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    table_names = (*_VARIANT_TABLES, *extra_tables)
    buckets = {name: [] for name in table_names}
    outputs = {}
    exit_code = 0
    for key, config in configs.items():
        print(banner_fn(key, config))
        output = run_fn(config)
        outputs[key] = output
        for name in buckets:
            frame = output[name].copy()
            if not frame.empty or name in ("quality", "coverage"):
                insert_cols_fn(frame, key, config)
                buckets[name].append(frame)
        if not output["coverage"]["status"].eq("complete").all():
            exit_code = 130
            break

    aggregated = {}
    for name, frames in buckets.items():
        combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        aggregated[name] = combined
        _write_csv_atomic(root / f"{csv_prefix}_{name}.csv", combined)
    return dict(outputs=outputs, exit_code=exit_code, **aggregated)


def run_e1_sweep(configs: dict, output_root: Path | str):
    """Export the E1 sweep tables and a Fourier sample comparison for each completed K."""
    def insert_k(frame, k, _config):
        frame.insert(0, "K", k)
        frame.insert(1, "linear_dim", 2 * k)

    sweep = _run_variant_sweep(
        configs,
        output_root,
        banner_fn=lambda k, cfg: f"\nE1 Fourier: K={k} (2K={2 * k}), D={cfg.dimensions[0]}, steps={cfg.steps}",
        insert_cols_fn=insert_k,
    )
    figures = {}
    for k, output in sweep["outputs"].items():
        path = save_e1_sample_figure(configs[k], output["results"], Path(output_root) / "figures")
        if path is not None:
            figures[k] = path
    sweep["sample_figures"] = figures
    return sweep


def _load_reusable_e1_sweep(cfg, *, e1_source_dir: Path | str | None = None):
    """Load matching completed d=1 E1 Fourier runs read-only without mutating the source directory."""
    source = (
        Path(e1_source_dir)
        if e1_source_dir is not None
        else PROJECT_ROOT / "results" / "e1_fourier" / f"K_{cfg.harmonics}"
    )
    if not (source / "experiment.json").is_file():
        return None
    manifest = read_json(source / "experiment.json")
    if not manifest or manifest.get("signature") != signature(cfg):
        return None
    source_cfg = replace(cfg, output_dir=str(source))
    apply_config(source_cfg)
    try:
        results = load_results(source_cfg)
        milestones = load_milestone_results(source_cfg)
    except (IncompatibleCheckpoint, RuntimeError, OSError):
        return None
    expected = [(s, D, p) for s in source_cfg.seeds for D in source_cfg.dimensions for p in source_cfg.prediction_types]
    if not all(key in results for key in expected):
        return None
    tables, _ = build_reports(source_cfg, results, milestone_results=milestones)
    return dict(
        results=results,
        status="Reused completed E1 baseline",
        elapsed_seconds=0.0,
        reused_from=source,
        **tables,
    )


def run_e2_intrinsic_sweep(
    configs: dict,
    output_root: Path | str,
    *,
    e1_source_dir: Path | str | None = None,
    reuse_e1: bool = True,
):
    """Run E2 intrinsic-dimension configs sequentially, reusing matching d=1 E1 runs when complete."""
    reused_sources = {}

    def run_variant(cfg):
        if reuse_e1 and cfg.fourier_latent_dim == 1:
            reused = _load_reusable_e1_sweep(cfg, e1_source_dir=e1_source_dir)
            if reused is not None:
                src_dir = reused.pop("reused_from")
                reused_sources[cfg.fourier_latent_dim] = src_dir
                print(f"Reusing completed E1 baseline ({len(reused['results'])} runs) read-only from {src_dir}")
                return reused
        return run_sweep(cfg)

    def insert_d(frame, d, cfg):
        frame.insert(0, "d", d)
        frame.insert(1, "linear_dim", 2 * cfg.harmonics)

    sweep = _run_variant_sweep(
        configs,
        output_root,
        banner_fn=lambda d, cfg: (
            f"\nE2 Intrinsic Dim: d={d}, K={cfg.harmonics} (r={2 * cfg.harmonics}), "
            f"D={cfg.dimensions[0]}, grouping={cfg.fourier_grouping}, steps={cfg.steps}"
        ),
        insert_cols_fn=insert_d,
        run_fn=run_variant,
    )
    paired_gaps = paired_prediction_gaps(sweep["quality"])
    _write_csv_atomic(Path(output_root) / "sweep_paired_gaps.csv", paired_gaps)
    sweep["paired_gaps"] = paired_gaps
    sweep["reused_sources"] = reused_sources
    return sweep


def run_e2_sweep(configs: dict, output_root: Path | str, *, csv_prefix: str = "sweep"):
    """Run all configured skip-mode experiments sequentially and export unified E2 CSV tables."""
    return _run_variant_sweep(
        configs,
        output_root,
        banner_fn=lambda mode, cfg: f"\nE2 Residual: skip_mode={mode}, D={cfg.dimensions}, steps={cfg.steps}",
        insert_cols_fn=lambda frame, mode, _cfg: frame.insert(0, "skip_mode", mode),
        extra_tables=("histories",),
        csv_prefix=csv_prefix,
    )


def combine_e2_outputs(*sweeps, output_root: Path | str | None = None, csv_prefix: str = "combined"):
    """Merge multiple E2 sweep outputs into unified combined tables and export CSVs."""
    if not sweeps:
        raise ValueError("Pass at least one E2 sweep result to combine")
    outputs = {}
    exit_code = 0
    for sweep in sweeps:
        outputs.update(sweep.get("outputs", {}))
        if sweep.get("exit_code", 0) != 0 and exit_code == 0:
            exit_code = sweep["exit_code"]

    table_names = (*_VARIANT_TABLES, "histories")
    root = Path(output_root) if output_root is not None else None
    if root is not None:
        root.mkdir(parents=True, exist_ok=True)
    aggregated = {}
    for name in table_names:
        frames = [sweep[name].copy() for sweep in sweeps if name in sweep]
        non_empty = [frame for frame in frames if not frame.empty]
        if non_empty:
            combined = pd.concat(non_empty, ignore_index=True)
        elif frames:
            combined = frames[0].copy()
        else:
            combined = pd.DataFrame()
        if name == "per_timestep" and "skip_mode" in combined.columns and "skip_coeff" in combined.columns:
            combined.loc[combined["skip_coeff"].isna() & (combined["skip_mode"] == "none"), "skip_coeff"] = 0.0
            combined.loc[combined["skip_coeff"].isna() & (combined["skip_mode"] == "identity"), "skip_coeff"] = 1.0
        aggregated[name] = combined
        if root is not None:
            _write_csv_atomic(root / f"{csv_prefix}_{name}.csv", combined)
    return dict(outputs=outputs, exit_code=exit_code, **aggregated)


def describe_config(config):
    """Print a concise summary of a v2 standardized SweepConfig."""
    pts = config.batch_size if config.pipeline_version >= 2 else config.batch_size * config.num_points
    skip_note = f" · skip={config.skip_mode}" if config.skip_mode != "none" else ""
    print(
        f"{config.distribution} on {config.device} · v{config.pipeline_version} · "
        f"D={config.dimensions} · targets={config.prediction_types} · seeds={config.seeds}{skip_note}"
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
    """Return E0, E1, and/or E2 configs matching the staged verification and experiment table."""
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
            e2=build_e2_configs(
                skip_modes=E2_SKIP_MODES, dimensions=(512,), seeds=s, steps=n_steps, output_root=root / "smoke_e2", **smoke_kw
            ),
            e2_root=root / "smoke_e2",
            e2_intrinsic=build_e2_intrinsic_configs(
                intrinsic_dims=(1, 4, 64),
                harmonics=64,
                dimensions=(512,),
                seeds=s,
                steps=n_steps,
                output_root=root / "smoke_e2_intrinsic",
                **smoke_kw,
            ),
            e2_intrinsic_root=root / "smoke_e2_intrinsic",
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
    if stage == "e2_pilot":
        e2_root = root / "e2_pilot"
        return dict(
            e2=build_e2_configs(
                skip_modes=E2_SKIP_MODES,
                dimensions=(512,),
                seeds=tuple(seeds) if seeds is not None else (SEED,),
                steps=20000 if steps is None else steps,
                output_root=e2_root,
                **common,
            ),
            e2_root=e2_root,
        )
    if stage == "e2_intrinsic_pilot":
        e2i_root = root / "e2_intrinsic_pilot"
        return dict(
            e2_intrinsic=build_e2_intrinsic_configs(
                intrinsic_dims=(1, 8, 64),
                harmonics=64,
                dimensions=(512,),
                seeds=tuple(seeds) if seeds is not None else (SEED,),
                steps=20000 if steps is None else steps,
                output_root=e2i_root,
                **common,
            ),
            e2_intrinsic_root=e2i_root,
        )
    if stage == "e2_intrinsic_convergence":
        e2i_root = root / "e2_intrinsic_convergence"
        return dict(
            e2_intrinsic=build_e2_intrinsic_configs(
                intrinsic_dims=(1, 64),
                harmonics=64,
                dimensions=(512,),
                seeds=tuple(seeds) if seeds is not None else (SEED,),
                steps=40000 if steps is None else steps,
                milestone_steps=(5000, 10000, 20000, 40000),
                output_root=e2i_root,
                **common,
            ),
            e2_intrinsic_root=e2i_root,
        )
    if stage == "convergence":
        s = tuple(seeds) if seeds is not None else (SEED,)
        n_steps = 40000 if steps is None else steps
        conv_kw = dict(milestone_steps=(5000, 10000, 20000, 40000), **common)
        e1_root = root / "e1_convergence"
        e2i_root = root / "e2_intrinsic_convergence"
        return dict(
            e0=build_e0_config(
                dimensions=(512,), seeds=s, steps=n_steps, output_dir=root / "e0_convergence", **conv_kw
            ),
            e1=build_e1_configs(
                harmonics=(64, 256), seeds=s, steps=n_steps, output_root=e1_root, **conv_kw
            ),
            e1_root=e1_root,
            e2_intrinsic=build_e2_intrinsic_configs(
                intrinsic_dims=(1, 64), harmonics=64, dimensions=(512,), seeds=s, steps=n_steps,
                output_root=e2i_root, **conv_kw,
            ),
            e2_intrinsic_root=e2i_root,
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
    if stage == "e2":
        e2_root = root / "e2_residual"
        return dict(
            e2=build_e2_configs(
                skip_modes=E2_SKIP_MODES,
                dimensions=(512,),
                seeds=tuple(seeds) if seeds is not None else tuple(SEEDS),
                steps=20000 if steps is None else steps,
                output_root=e2_root,
                **common,
            ),
            e2_root=e2_root,
        )
    if stage == "e2_intrinsic":
        e2i_root = root / "e2_intrinsic_dim"
        return dict(
            e2_intrinsic=build_e2_intrinsic_configs(
                intrinsic_dims=E2_INTRINSIC_DIMS,
                harmonics=64,
                dimensions=(512,),
                seeds=tuple(seeds) if seeds is not None else tuple(SEEDS),
                steps=20000 if steps is None else steps,
                output_root=e2i_root,
                **common,
            ),
            e2_intrinsic_root=e2i_root,
        )
    raise ValueError(f"Unknown stage {stage!r}")


def run_stage(stage: str, **kwargs):
    """Execute any configured stage across E0, E1, E2-residual, and E2-intrinsic sweeps."""
    bundle = stage_configs(stage, **kwargs)
    results = {}
    if "e0" in bundle:
        results["e0"] = run_sweep(bundle["e0"])
    if "e1" in bundle:
        results["e1"] = run_e1_sweep(bundle["e1"], bundle["e1_root"])
    if "e2" in bundle:
        results["e2"] = run_e2_sweep(bundle["e2"], bundle["e2_root"])
    if "e2_intrinsic" in bundle:
        results["e2_intrinsic"] = run_e2_intrinsic_sweep(
            bundle["e2_intrinsic"], bundle["e2_intrinsic_root"]
        )
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--stage",
        choices=(
            "smoke",
            "e0_pilot",
            "e1_pilot",
            "e2_pilot",
            "e2_intrinsic_pilot",
            "convergence",
            "e2_intrinsic_convergence",
            "e0",
            "e1",
            "e2",
            "e2_intrinsic",
        ),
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
