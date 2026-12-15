"""Staged runner and notebook helpers for standardized E0–E3 experiments."""

import argparse
import os
import shutil
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import torch

from .bayes import (
    BayesSolverSettings,
    build_e4a_datasets,
    detect_bayes_runtime,
    evaluate_models_against_bayes,
    run_e4a_bayes_benchmark,
)
from .checkpoints import (
    IncompatibleCheckpoint,
    atomic_json,
    group_dir,
    load_artifact,
    load_milestone_results,
    load_results,
    prepare_output,
    read_json,
    validate_artifact,
)
from .config import (
    E0_DIMENSIONS,
    E1_HARMONICS,
    E2_INTRINSIC_DIMS,
    E2_SKIP_MODES,
    E2_TIME_SKIP_MODES,
    E3_CONVERGENCE_MILESTONES,
    E3A_HARMONICS,
    E3A_WIDTHS,
    E3B_INTRINSIC_DIMS,
    E3B_WIDTHS,
    E3C_DIMENSIONS,
    E3C_HARMONICS,
    E3C_RATIOS,
    PROJECT_ROOT,
    SEED,
    SEEDS,
    apply_config,
    experiment_preset,
    signature,
    validate_config,
    width_for_ratio,
)
from .plotting import plot_e4_bayes_summary, save_e1_sample_figure, save_e2_intrinsic_sample_figure
from .reporting import (
    build_reports,
    paired_factor_penalties,
    paired_prediction_gaps,
    paired_seed_gaps,
    width_rescue_contrasts,
)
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


def build_e3a_configs(
    *,
    harmonics=E3A_HARMONICS,
    widths=E3A_WIDTHS,
    dimensions=(512,),
    seeds=tuple(SEEDS),
    steps: int = 20000,
    output_root: Path | str | None = None,
    **overrides,
):
    """Build (K, hidden_dim) configs for E3A (linear rank vs. network width)."""
    base = experiment_preset("e3a_rank_width")
    root = Path(output_root) if output_root is not None else PROJECT_ROOT / "results" / "e3a_rank_width"
    configs = {}
    for k in harmonics:
        for h in widths:
            cfg = replace(
                base,
                harmonics=int(k),
                hidden_dim=int(h),
                fourier_latent_dim=1,
                dimensions=tuple(dimensions),
                seeds=tuple(seeds),
                steps=steps,
                output_dir=str(root / f"K_{int(k)}_h_{int(h)}"),
                **overrides,
            )
            validate_config(cfg)
            configs[(int(k), int(h))] = cfg
    return configs


def build_e3b_configs(
    *,
    intrinsic_dims=E3B_INTRINSIC_DIMS,
    widths=E3B_WIDTHS,
    harmonics: int = 64,
    dimensions=(512,),
    fourier_grouping: str = "contiguous",
    seeds=tuple(SEEDS),
    steps: int = 20000,
    output_root: Path | str | None = None,
    **overrides,
):
    """Build (d, hidden_dim) configs for E3B (intrinsic dimension vs. network width)."""
    base = experiment_preset("e3b_intrinsic_width")
    root = Path(output_root) if output_root is not None else PROJECT_ROOT / "results" / "e3b_intrinsic_width"
    configs = {}
    for d in intrinsic_dims:
        for h in widths:
            cfg = replace(
                base,
                harmonics=int(harmonics),
                fourier_latent_dim=int(d),
                fourier_grouping=str(fourier_grouping),
                hidden_dim=int(h),
                dimensions=tuple(dimensions),
                seeds=tuple(seeds),
                steps=steps,
                output_dir=str(root / f"d_{int(d)}_h_{int(h)}"),
                **overrides,
            )
            validate_config(cfg)
            configs[(int(d), int(h))] = cfg
    return configs


def build_e3c_configs(
    *,
    dimensions=E3C_DIMENSIONS,
    ratios=E3C_RATIOS,
    harmonics: int = E3C_HARMONICS,
    signal_normalization: str = "unit_average_variance",
    target_signal_energy: float = 512.0,
    seeds=tuple(SEEDS),
    steps: int = 20000,
    output_root: Path | str | None = None,
    **overrides,
):
    """Build (D, D/h) configs for E3C (ambient-to-capacity ratio)."""
    base = experiment_preset("e3c_capacity_ratio")
    default_name = "e3c_capacity_ratio_fixed_energy" if signal_normalization == "fixed_energy" else "e3c_capacity_ratio"
    root = Path(output_root) if output_root is not None else PROJECT_ROOT / "results" / default_name
    configs = {}
    for D in dimensions:
        for ratio in ratios:
            h = width_for_ratio(int(D), float(ratio))
            cfg = replace(
                base,
                harmonics=int(harmonics),
                fourier_latent_dim=1,
                dimensions=(int(D),),
                hidden_dim=int(h),
                signal_normalization=str(signal_normalization),
                target_signal_energy=float(target_signal_energy),
                seeds=tuple(seeds),
                steps=steps,
                output_dir=str(root / f"D_{int(D)}_h_{int(h)}"),
                **overrides,
            )
            validate_config(cfg)
            configs[(int(D), float(ratio))] = cfg
    return configs


def build_e3_convergence_configs(
    *,
    e3a_pairs=((128, 256), (128, 1024), (256, 256), (256, 1024)),
    e3b_pairs=((64, 256), (64, 1024)),
    e3b_harmonics: int = 64,
    dimensions=(512,),
    seeds=(SEED,),
    steps: int = 40000,
    milestone_steps=E3_CONVERGENCE_MILESTONES,
    output_root: Path | str | None = None,
    **overrides,
):
    """Build the 12 representative high-complexity E3A/E3B convergence configs (20k -> 40k)."""
    root = Path(output_root) if output_root is not None else PROJECT_ROOT / "results" / "e3_convergence"
    e3a_base = experiment_preset("e3a_rank_width")
    e3b_base = experiment_preset("e3b_intrinsic_width")
    configs = {}
    for k, h in e3a_pairs:
        cfg = replace(
            e3a_base,
            harmonics=int(k),
            hidden_dim=int(h),
            fourier_latent_dim=1,
            dimensions=tuple(dimensions),
            seeds=tuple(seeds),
            steps=steps,
            milestone_steps=tuple(milestone_steps),
            output_dir=str(root / f"e3a_K_{int(k)}_h_{int(h)}"),
            **overrides,
        )
        validate_config(cfg)
        configs[("e3a", int(k), int(h))] = cfg
    for d, h in e3b_pairs:
        cfg = replace(
            e3b_base,
            harmonics=int(e3b_harmonics),
            fourier_latent_dim=int(d),
            hidden_dim=int(h),
            dimensions=tuple(dimensions),
            seeds=tuple(seeds),
            steps=steps,
            milestone_steps=tuple(milestone_steps),
            output_dir=str(root / f"e3b_d_{int(d)}_h_{int(h)}"),
            **overrides,
        )
        validate_config(cfg)
        configs[("e3b", int(d), int(h))] = cfg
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


def _load_reusable_sweep(cfg, candidate_dirs, *, label: str = "baseline"):
    """Load matching completed runs read-only when strict checkpoint signatures match."""
    target_sig = signature(cfg)
    cur_dev = cfg.device.split(":")[0]
    seen = set()
    for raw_dir in candidate_dirs:
        if raw_dir is None:
            continue
        source = Path(raw_dir)
        if source in seen:
            continue
        seen.add(source)
        manifest_path = source / "experiment.json"
        if not manifest_path.is_file():
            continue
        manifest = read_json(manifest_path)
        if not manifest:
            continue
        if manifest.get("signature") != target_sig:
            src_dev = manifest.get("settings", {}).get("device_type")
            if src_dev != cur_dev:
                print(
                    f"Skipping {label} at {source}: signature mismatch "
                    f"(source device_type={src_dev!r} != current {cur_dev!r})"
                )
            continue
        source_cfg = replace(cfg, output_dir=str(source))
        apply_config(source_cfg)
        try:
            results = load_results(source_cfg)
            milestones = load_milestone_results(source_cfg)
        except (IncompatibleCheckpoint, RuntimeError, OSError):
            continue
        expected = [
            (s, D, p)
            for s in source_cfg.seeds
            for D in source_cfg.dimensions
            for p in source_cfg.prediction_types
        ]
        if not all(key in results for key in expected):
            continue
        tables, _ = build_reports(source_cfg, results, milestone_results=milestones)
        return dict(
            results=results,
            status=f"Reused completed {label}",
            elapsed_seconds=0.0,
            reused_from=source,
            **tables,
        )
    return None


def _load_reusable_e1_sweep(cfg, *, e1_source_dir: Path | str | None = None):
    """Load matching completed d=1 E1 Fourier runs read-only without mutating the source directory."""
    source = (
        Path(e1_source_dir)
        if e1_source_dir is not None
        else PROJECT_ROOT / "results" / "e1_fourier" / f"K_{cfg.harmonics}"
    )
    return _load_reusable_sweep(cfg, [source], label="E1 baseline")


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
    figures = {}
    for d_val, output in sweep["outputs"].items():
        path = save_e2_intrinsic_sample_figure(configs[d_val], output["results"], Path(output_root) / "samples")
        if path is not None:
            figures[d_val] = path
    sweep["sample_figures"] = figures
    return sweep


def _local_completed_count(cfg) -> int:
    manifest_path = Path(cfg.output_dir) / "experiment.json"
    if not manifest_path.is_file():
        return 0
    try:
        apply_config(cfg)
        return len(load_results(cfg))
    except (IncompatibleCheckpoint, RuntimeError, OSError):
        return 0


def _run_e3_variant_sweep(
    configs: dict,
    output_root: Path | str,
    *,
    name: str,
    banner_fn,
    insert_cols_fn,
    candidates_fn,
    gap_group_cols: tuple,
    reuse: bool = True,
    interaction_factor: str | None = None,
    interaction_bounds: tuple | None = None,
    interaction_group_cols: tuple = ("h", "D"),
):
    """Shared E3 runner supporting strict read-only reuse, reuse accounting, 95% CIs, and interactions."""
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    reused_sources = {}
    stats_counter = {
        "total_runs": sum(len(c.seeds) * len(c.dimensions) * len(c.prediction_types) for c in configs.values()),
        "reused_external_runs": 0,
        "local_skipped_runs": 0,
        "newly_trained_runs": 0,
    }
    key_by_dir = {str(cfg.output_dir): key for key, cfg in configs.items()}

    def run_variant(cfg):
        key = key_by_dir[str(cfg.output_dir)]
        expected = len(cfg.seeds) * len(cfg.dimensions) * len(cfg.prediction_types)
        local_done = _local_completed_count(cfg)
        if local_done == expected:
            stats_counter["local_skipped_runs"] += expected
            return run_sweep(cfg)
        if reuse and local_done == 0:
            reused = _load_reusable_sweep(cfg, candidates_fn(key, cfg), label=f"{name} baseline")
            if reused is not None:
                src_dir = reused.pop("reused_from")
                reused_sources[str(key)] = str(src_dir)
                stats_counter["reused_external_runs"] += len(reused["results"])
                print(
                    f"Reusing compatible {name} baseline ({len(reused['results'])} runs) "
                    f"read-only from {src_dir}"
                )
                return reused
        out = run_sweep(cfg)
        stats_counter["local_skipped_runs"] += local_done
        stats_counter["newly_trained_runs"] += max(0, len(out["results"]) - local_done)
        return out

    sweep = _run_variant_sweep(
        configs,
        output_root,
        banner_fn=banner_fn,
        insert_cols_fn=insert_cols_fn,
        extra_tables=("histories", "groups"),
        run_fn=run_variant,
    )
    paired_seed = paired_seed_gaps(sweep["quality"], group_cols=gap_group_cols)
    paired_gaps = paired_prediction_gaps(sweep["quality"], group_cols=gap_group_cols)
    _write_csv_atomic(root / "sweep_paired_seed_gaps.csv", paired_seed)
    _write_csv_atomic(root / "sweep_paired_gaps.csv", paired_gaps)
    sweep["paired_seed_gaps"] = paired_seed
    sweep["paired_gaps"] = paired_gaps

    if interaction_factor is not None and interaction_bounds is not None:
        lo_val, hi_val = interaction_bounds
        inter_seed, inter_summary = paired_factor_penalties(
            sweep["quality"],
            factor_col=interaction_factor,
            low_value=lo_val,
            high_value=hi_val,
            group_cols=interaction_group_cols,
        )
        contrasts = width_rescue_contrasts(inter_seed)
        _write_csv_atomic(root / "sweep_interaction_seed_penalties.csv", inter_seed)
        _write_csv_atomic(root / "sweep_interaction_penalties.csv", inter_summary)
        _write_csv_atomic(root / "sweep_interaction_contrasts.csv", contrasts)
        sweep["interaction_seed_penalties"] = inter_seed
        sweep["interaction_penalties"] = inter_summary
        sweep["interaction_contrasts"] = contrasts

    reuse_summary = dict(stats_counter, reused_sources=reused_sources)
    atomic_json(root / "reuse_summary.json", reuse_summary)
    sweep["reused_sources"] = reused_sources
    sweep["reuse_summary"] = reuse_summary
    print(
        f"{name} reuse summary: reused {stats_counter['reused_external_runs']}/{stats_counter['total_runs']} "
        f"external runs, {stats_counter['local_skipped_runs']} local skipped, "
        f"{stats_counter['newly_trained_runs']} newly trained."
    )
    return sweep


def run_e3a_sweep(
    configs: dict,
    output_root: Path | str,
    *,
    e1_root: Path | str | None = None,
    e2_root: Path | str | None = None,
    reuse: bool = True,
):
    """Run E3A (K vs. width h), reusing compatible h=256 runs from E1/E2."""
    e1_base = Path(e1_root) if e1_root is not None else PROJECT_ROOT / "results" / "e1_fourier"
    e2_base = Path(e2_root) if e2_root is not None else PROJECT_ROOT / "results" / "e2_intrinsic_dim"
    ks = sorted({k for k, _ in configs})
    bounds = (1 if 1 in ks else ks[0], 256 if 256 in ks else ks[-1]) if len(ks) >= 2 else None

    def candidates(key, cfg):
        k, h = key
        if h != 256:
            return []
        cands = [e1_base / f"K_{k}"]
        if k == 64:
            cands.append(e2_base / "d_1")
        return cands

    def insert_cols(frame, key, cfg):
        k, h = key
        r = 2 * k
        frame.insert(0, "K", k)
        frame.insert(1, "linear_dim", r)
        frame.insert(2, "h", h)
        if "D" in frame.columns:
            frame.insert(3, "D_over_h", frame["D"] / float(h))
        frame.insert(3 if "D" not in frame.columns else 4, "r_over_h", r / float(h))

    return _run_e3_variant_sweep(
        configs,
        output_root,
        name="E3A",
        banner_fn=lambda key, cfg: (
            f"\nE3A Rank x Width: K={key[0]} (r={2 * key[0]}), h={key[1]}, "
            f"D={cfg.dimensions[0]}, steps={cfg.steps}"
        ),
        insert_cols_fn=insert_cols,
        candidates_fn=candidates,
        gap_group_cols=("K", "linear_dim", "h", "r_over_h", "D_over_h", "D"),
        reuse=reuse,
        interaction_factor="K",
        interaction_bounds=bounds,
        interaction_group_cols=("h", "D"),
    )


def run_e3b_sweep(
    configs: dict,
    output_root: Path | str,
    *,
    e1_root: Path | str | None = None,
    e2_root: Path | str | None = None,
    e3a_root: Path | str | None = None,
    reuse: bool = True,
):
    """Run E3B (d vs. width h), reusing compatible h=256 runs from E2 and d=1 runs from E3A."""
    e1_base = Path(e1_root) if e1_root is not None else PROJECT_ROOT / "results" / "e1_fourier"
    e2_base = Path(e2_root) if e2_root is not None else PROJECT_ROOT / "results" / "e2_intrinsic_dim"
    e3a_base = Path(e3a_root) if e3a_root is not None else PROJECT_ROOT / "results" / "e3a_rank_width"
    ds = sorted({d for d, _ in configs})
    bounds = (1 if 1 in ds else ds[0], 64 if 64 in ds else ds[-1]) if len(ds) >= 2 else None

    def candidates(key, cfg):
        d, h = key
        cands = []
        if d == 1:
            cands.append(e3a_base / f"K_{cfg.harmonics}_h_{h}")
        if h == 256:
            cands.append(e2_base / f"d_{d}")
            if d == 1:
                cands.append(e1_base / f"K_{cfg.harmonics}")
        return cands

    def insert_cols(frame, key, cfg):
        d, h = key
        r = 2 * cfg.harmonics
        frame.insert(0, "d", d)
        frame.insert(1, "h", h)
        frame.insert(2, "K", cfg.harmonics)
        frame.insert(3, "linear_dim", r)
        frame.insert(4, "r_over_h", r / float(h))
        if "D" in frame.columns:
            frame.insert(5, "D_over_h", frame["D"] / float(h))

    return _run_e3_variant_sweep(
        configs,
        output_root,
        name="E3B",
        banner_fn=lambda key, cfg: (
            f"\nE3B Intrinsic Dim x Width: d={key[0]}, h={key[1]}, K={cfg.harmonics} "
            f"(r={2 * cfg.harmonics}), D={cfg.dimensions[0]}, steps={cfg.steps}"
        ),
        insert_cols_fn=insert_cols,
        candidates_fn=candidates,
        gap_group_cols=("d", "h", "K", "linear_dim", "r_over_h", "D_over_h", "D"),
        reuse=reuse,
        interaction_factor="d",
        interaction_bounds=bounds,
        interaction_group_cols=("h", "D"),
    )


def run_e3c_sweep(
    configs: dict,
    output_root: Path | str,
    *,
    e1_root: Path | str | None = None,
    reuse: bool = True,
):
    """Run E3C (ambient D vs. capacity ratio D/h), reusing compatible (D=512, h=256) E1 runs."""
    e1_base = Path(e1_root) if e1_root is not None else PROJECT_ROOT / "results" / "e1_fourier"

    def candidates(key, cfg):
        D, _ratio = key
        if D == 512 and cfg.hidden_dim == 256 and cfg.fourier_latent_dim == 1 and cfg.signal_normalization == "unit_average_variance":
            return [e1_base / f"K_{cfg.harmonics}"]
        return []

    def insert_cols(frame, key, cfg):
        D, ratio = key
        frame.insert(0, "D_over_h", ratio)
        frame.insert(1, "h", cfg.hidden_dim)
        frame.insert(2, "K", cfg.harmonics)
        frame.insert(3, "linear_dim", 2 * cfg.harmonics)
        frame.insert(4, "signal_normalization", cfg.signal_normalization)
        frame.insert(5, "target_signal_energy", cfg.target_signal_energy if cfg.signal_normalization == "fixed_energy" else float(D))

    return _run_e3_variant_sweep(
        configs,
        output_root,
        name="E3C",
        banner_fn=lambda key, cfg: (
            f"\nE3C Capacity Ratio: D={key[0]}, D/h={key[1]:g} (h={cfg.hidden_dim}), "
            f"K={cfg.harmonics}, norm={cfg.signal_normalization}, steps={cfg.steps}"
        ),
        insert_cols_fn=insert_cols,
        candidates_fn=candidates,
        gap_group_cols=("D", "D_over_h", "h", "K", "linear_dim", "signal_normalization", "target_signal_energy"),
        reuse=reuse,
    )


def _atomic_copy_file(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dst.parent) as temp_dir:
        tmp = Path(temp_dir) / dst.name
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)


def _seed_convergence_from_baseline(
    conv_cfg,
    candidate_source_dirs,
    *,
    resume_from_step: int = 20000,
):
    """Copy compatible baseline checkpoint + prior milestones read-only into conv_cfg so training resumes."""
    target_sig = signature(conv_cfg)
    cur_dev = conv_cfg.device.split(":")[0]
    status_by_group = {}
    for seed in conv_cfg.seeds:
        for D in conv_cfg.dimensions:
            dest_group = group_dir(conv_cfg, D, seed)
            existing_result = load_artifact(conv_cfg, D, seed, "result", quiet=True)
            if existing_result is not None and existing_result["step"] >= conv_cfg.steps:
                status_by_group[(seed, D)] = dict(status="already_complete", source=str(dest_group))
                continue
            existing_ckpt = load_artifact(conv_cfg, D, seed, "checkpoint", quiet=True)
            if existing_ckpt is not None and existing_ckpt["step"] >= resume_from_step:
                status_by_group[(seed, D)] = dict(
                    status=f"existing_checkpoint_step_{existing_ckpt['step']}",
                    source=str(dest_group),
                )
                continue

            seeded = False
            for raw_dir in candidate_source_dirs:
                if raw_dir is None:
                    continue
                src_dir = Path(raw_dir)
                manifest_path = src_dir / "experiment.json"
                if not manifest_path.is_file():
                    continue
                manifest = read_json(manifest_path)
                if not manifest or manifest.get("signature") != target_sig:
                    if manifest:
                        src_dev = manifest.get("settings", {}).get("device_type")
                        if src_dev != cur_dev:
                            print(
                                f"Skipping convergence seed source {src_dir}: "
                                f"device_type {src_dev!r} != {cur_dev!r}"
                            )
                    continue
                src_group = src_dir / f"seed_{seed}" / f"dimension_{D}"
                milestone_ckpt = src_group / "milestones" / f"checkpoint_step_{resume_from_step:06d}.pt"
                latest_ckpt = src_group / "checkpoint.pt"
                chosen_ckpt = milestone_ckpt if milestone_ckpt.is_file() else latest_ckpt
                if not chosen_ckpt.is_file():
                    continue
                try:
                    payload = torch.load(chosen_ckpt, map_location="cpu", weights_only=False)
                    validate_artifact(payload, conv_cfg, D, seed, "checkpoint")
                except (IncompatibleCheckpoint, RuntimeError, OSError):
                    continue
                if payload["step"] != resume_from_step:
                    continue
                _atomic_copy_file(chosen_ckpt, dest_group / "checkpoint.pt")
                src_milestones = src_group / "milestones"
                if src_milestones.is_dir():
                    for res_path in sorted(src_milestones.glob("result_step_*.pt")):
                        try:
                            res_payload = torch.load(res_path, map_location="cpu", weights_only=False)
                            validate_artifact(res_payload, conv_cfg, D, seed, "result")
                        except (IncompatibleCheckpoint, RuntimeError, OSError):
                            continue
                        if res_payload["step"] <= resume_from_step:
                            _atomic_copy_file(res_path, dest_group / "milestones" / res_path.name)
                status_by_group[(seed, D)] = dict(
                    status=f"resumed_from_step_{resume_from_step}",
                    source=str(src_group),
                )
                seeded = True
                break
            if not seeded:
                status_by_group[(seed, D)] = dict(status="trained_from_step_0", source=None)
    return status_by_group


def run_e3_convergence_sweep(
    configs: dict,
    output_root: Path | str,
    *,
    e1_root: Path | str | None = None,
    e2_root: Path | str | None = None,
    e3a_root: Path | str | None = None,
    e3b_root: Path | str | None = None,
    resume_from_step: int = 20000,
):
    """Resume representative high-complexity E3A/E3B runs from 20k to 40k (evaluating 30k & 40k)."""
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    e1_base = Path(e1_root) if e1_root is not None else PROJECT_ROOT / "results" / "e1_fourier"
    e2_base = Path(e2_root) if e2_root is not None else PROJECT_ROOT / "results" / "e2_intrinsic_dim"
    e3a_base = Path(e3a_root) if e3a_root is not None else PROJECT_ROOT / "results" / "e3a_rank_width"
    e3b_base = Path(e3b_root) if e3b_root is not None else PROJECT_ROOT / "results" / "e3b_intrinsic_width"
    resume_log = {}
    key_by_dir = {str(cfg.output_dir): key for key, cfg in configs.items()}

    def run_variant(cfg):
        key = key_by_dir[str(cfg.output_dir)]
        exp, val, h = key
        if exp == "e3a":
            cands = [e3a_base / f"K_{val}_h_{h}"]
            if h == 256:
                cands.append(e1_base / f"K_{val}")
                if val == 64:
                    cands.append(e2_base / "d_1")
        else:
            cands = [e3b_base / f"d_{val}_h_{h}"]
            if h == 256:
                cands.append(e2_base / f"d_{val}")
            if val == 1:
                cands.append(e3a_base / f"K_{cfg.harmonics}_h_{h}")
        status_map = _seed_convergence_from_baseline(cfg, cands, resume_from_step=resume_from_step)
        resume_log[str(key)] = {f"seed_{s}_D_{D}": info for (s, D), info in status_map.items()}
        for (s, D), info in status_map.items():
            print(f"Convergence {key} seed={s} D={D}: {info['status']} ({info['source'] or 'fresh'})")
        return run_sweep(cfg)

    def insert_cols(frame, key, cfg):
        exp, val, h = key
        frame.insert(0, "experiment", exp)
        frame.insert(1, "K", cfg.harmonics)
        frame.insert(2, "d", cfg.fourier_latent_dim)
        frame.insert(3, "linear_dim", 2 * cfg.harmonics)
        frame.insert(4, "h", h)
        frame.insert(5, "condition", f"{exp}: K={cfg.harmonics}, d={cfg.fourier_latent_dim}, h={h}")

    sweep = _run_variant_sweep(
        configs,
        output_root,
        banner_fn=lambda key, cfg: (
            f"\nE3 Convergence ({key[0].upper()}): K={cfg.harmonics}, d={cfg.fourier_latent_dim}, "
            f"h={cfg.hidden_dim}, steps={cfg.steps}, milestones={cfg.milestone_steps}"
        ),
        insert_cols_fn=insert_cols,
        extra_tables=("histories", "groups"),
        run_fn=run_variant,
    )
    atomic_json(root / "convergence_sources.json", resume_log)
    sweep["resume_sources"] = resume_log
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
    if stage == "e3_smoke":
        s = tuple(seeds) if seeds is not None else (SEED,)
        n_steps = 20 if steps is None else steps
        half = max(1, n_steps // 2)
        smoke_kw = dict(
            val_samples=256,
            test_samples=256,
            generated_samples=256,
            eval_batch_size=128,
            log_every=half,
            checkpoint_every=n_steps,
            milestone_steps=(half, n_steps) if n_steps > 1 else (n_steps,),
            sampling_steps=4,
            denoising_eval_times=(0.2, 0.8),
            benchmark_warmup=0,
            benchmark_steps=1,
            benchmark_repeats=1,
            **common,
        )
        conv_steps = n_steps * 2
        conv_milestones = tuple(sorted({half, n_steps, n_steps + max(1, (conv_steps - n_steps) // 2), conv_steps}))
        conv_kw = dict(
            val_samples=256,
            test_samples=256,
            generated_samples=256,
            eval_batch_size=128,
            log_every=half,
            checkpoint_every=conv_steps,
            sampling_steps=4,
            denoising_eval_times=(0.2, 0.8),
            benchmark_warmup=0,
            benchmark_steps=1,
            benchmark_repeats=1,
            **common,
        )
        return dict(
            e3a=build_e3a_configs(
                harmonics=(1, 64), widths=(64, 128), seeds=s, steps=n_steps, output_root=root / "smoke_e3a", **smoke_kw
            ),
            e3a_root=root / "smoke_e3a",
            e3b=build_e3b_configs(
                intrinsic_dims=(1, 8), widths=(64, 128), harmonics=64, seeds=s, steps=n_steps,
                output_root=root / "smoke_e3b", **smoke_kw,
            ),
            e3b_root=root / "smoke_e3b",
            e3c=build_e3c_configs(
                dimensions=(128, 256), ratios=(1.0, 2.0), harmonics=8, seeds=s, steps=n_steps,
                output_root=root / "smoke_e3c", **smoke_kw,
            ),
            e3c_root=root / "smoke_e3c",
            e3c_fixed_energy=build_e3c_configs(
                dimensions=(128, 256), ratios=(1.0, 2.0), harmonics=8,
                signal_normalization="fixed_energy", target_signal_energy=512.0,
                seeds=s, steps=n_steps, output_root=root / "smoke_e3c_fixed_energy", **smoke_kw,
            ),
            e3c_fixed_energy_root=root / "smoke_e3c_fixed_energy",
            e3_convergence=build_e3_convergence_configs(
                e3a_pairs=((64, 128),),
                e3b_pairs=((8, 128),),
                seeds=s,
                steps=conv_steps,
                milestone_steps=conv_milestones,
                output_root=root / "smoke_e3_convergence",
                **conv_kw,
            ),
            e3_convergence_root=root / "smoke_e3_convergence",
            e1_root=root / "smoke_e1",
            e2_root=root / "smoke_e2_intrinsic",
            convergence_resume_step=n_steps,
        )
    if stage == "e3a_pilot":
        e3a_root = root / "e3a_pilot"
        return dict(
            e3a=build_e3a_configs(
                harmonics=E3A_HARMONICS,
                widths=E3A_WIDTHS,
                seeds=tuple(seeds) if seeds is not None else (SEED,),
                steps=20000 if steps is None else steps,
                output_root=e3a_root,
                **common,
            ),
            e3a_root=e3a_root,
        )
    if stage == "e3b_pilot":
        e3b_root = root / "e3b_pilot"
        return dict(
            e3b=build_e3b_configs(
                intrinsic_dims=E3B_INTRINSIC_DIMS,
                widths=E3B_WIDTHS,
                seeds=tuple(seeds) if seeds is not None else (SEED,),
                steps=20000 if steps is None else steps,
                output_root=e3b_root,
                **common,
            ),
            e3b_root=e3b_root,
        )
    if stage == "e3c_pilot":
        e3c_root = root / "e3c_pilot"
        e3c_fe_root = root / "e3c_pilot_fixed_energy"
        s = tuple(seeds) if seeds is not None else (SEED,)
        n_steps = 20000 if steps is None else steps
        return dict(
            e3c=build_e3c_configs(
                dimensions=E3C_DIMENSIONS, ratios=E3C_RATIOS, seeds=s, steps=n_steps, output_root=e3c_root, **common
            ),
            e3c_root=e3c_root,
            e3c_fixed_energy=build_e3c_configs(
                dimensions=E3C_DIMENSIONS, ratios=E3C_RATIOS, signal_normalization="fixed_energy",
                target_signal_energy=512.0, seeds=s, steps=n_steps, output_root=e3c_fe_root, **common,
            ),
            e3c_fixed_energy_root=e3c_fe_root,
        )
    if stage == "e3a":
        e3a_root = root / "e3a_rank_width"
        return dict(
            e3a=build_e3a_configs(
                harmonics=E3A_HARMONICS,
                widths=E3A_WIDTHS,
                seeds=tuple(seeds) if seeds is not None else tuple(SEEDS),
                steps=20000 if steps is None else steps,
                output_root=e3a_root,
                **common,
            ),
            e3a_root=e3a_root,
        )
    if stage == "e3b":
        e3b_root = root / "e3b_intrinsic_width"
        return dict(
            e3b=build_e3b_configs(
                intrinsic_dims=E3B_INTRINSIC_DIMS,
                widths=E3B_WIDTHS,
                seeds=tuple(seeds) if seeds is not None else tuple(SEEDS),
                steps=20000 if steps is None else steps,
                output_root=e3b_root,
                **common,
            ),
            e3b_root=e3b_root,
        )
    if stage == "e3":
        s = tuple(seeds) if seeds is not None else tuple(SEEDS)
        n_steps = 20000 if steps is None else steps
        e3a_root = root / "e3a_rank_width"
        e3b_root = root / "e3b_intrinsic_width"
        return dict(
            e3a=build_e3a_configs(
                harmonics=E3A_HARMONICS, widths=E3A_WIDTHS, seeds=s, steps=n_steps, output_root=e3a_root, **common
            ),
            e3a_root=e3a_root,
            e3b=build_e3b_configs(
                intrinsic_dims=E3B_INTRINSIC_DIMS, widths=E3B_WIDTHS, seeds=s, steps=n_steps, output_root=e3b_root, **common
            ),
            e3b_root=e3b_root,
        )
    if stage == "e3c":
        e3c_root = root / "e3c_capacity_ratio"
        return dict(
            e3c=build_e3c_configs(
                dimensions=E3C_DIMENSIONS,
                ratios=E3C_RATIOS,
                seeds=tuple(seeds) if seeds is not None else tuple(SEEDS),
                steps=20000 if steps is None else steps,
                output_root=e3c_root,
                **common,
            ),
            e3c_root=e3c_root,
        )
    if stage == "e3c_fixed_energy":
        e3c_fe_root = root / "e3c_capacity_ratio_fixed_energy"
        return dict(
            e3c_fixed_energy=build_e3c_configs(
                dimensions=E3C_DIMENSIONS,
                ratios=E3C_RATIOS,
                signal_normalization="fixed_energy",
                target_signal_energy=512.0,
                seeds=tuple(seeds) if seeds is not None else tuple(SEEDS),
                steps=20000 if steps is None else steps,
                output_root=e3c_fe_root,
                **common,
            ),
            e3c_fixed_energy_root=e3c_fe_root,
        )
    if stage == "e3_convergence":
        conv_root = root / "e3_convergence"
        return dict(
            e3_convergence=build_e3_convergence_configs(
                seeds=tuple(seeds) if seeds is not None else (SEED,),
                steps=40000 if steps is None else steps,
                milestone_steps=E3_CONVERGENCE_MILESTONES,
                output_root=conv_root,
                **common,
            ),
            e3_convergence_root=conv_root,
            e1_root=root / "e1_fourier",
            e2_root=root / "e2_intrinsic_dim",
            e3a_root=root / "e3a_rank_width",
            e3b_root=root / "e3b_intrinsic_width",
            convergence_resume_step=20000,
        )
    if stage in ("e4a_smoke", "e4a_pilot", "e4a_e2", "e4a_e1", "e4a"):
        if stage == "e4a_smoke":
            e4_root = root / "smoke_e4_bayes"
            s = tuple(seeds) if seeds is not None else (SEED,)
            datasets = build_e4a_datasets(
                scope="all",
                harmonics=(1, 16),
                intrinsic_dims=(1, 8),
                e2_harmonics=16,
                dimensions=(64,),
                seeds=s,
                test_samples=64,
                denoising_eval_times=(0.2, 0.8),
                output_root=e4_root,
            )
            solver = BayesSolverSettings(coarse_grid=2048, grid_sizes=(512, 1024, 2048), chunk_size=64)
        elif stage == "e4a_pilot":
            e4_root = root / "e4_bayes_pilot"
            s = tuple(seeds) if seeds is not None else (SEED,)
            datasets = build_e4a_datasets(
                scope="all",
                seeds=s,
                test_samples=1000,
                output_root=e4_root,
            )
            solver = BayesSolverSettings()
        else:
            e4_root = root / "e4_bayes"
            scope = "e2" if stage == "e4a_e2" else ("e1" if stage == "e4a_e1" else "all")
            s = tuple(seeds) if seeds is not None else tuple(SEEDS)
            datasets = build_e4a_datasets(scope=scope, seeds=s, test_samples=10000, output_root=e4_root)
            solver = BayesSolverSettings()
        return dict(
            e4a_datasets=datasets,
            e4a_root=e4_root,
            e4a_solver=solver,
            results_base=root,
            device=device,
        )
    raise ValueError(f"Unknown stage {stage!r}")


def run_stage(stage: str, **kwargs):
    """Execute any configured stage across E0–E4A sweeps."""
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
    if "e3a" in bundle:
        results["e3a"] = run_e3a_sweep(
            bundle["e3a"],
            bundle["e3a_root"],
            e1_root=bundle.get("e1_root"),
            e2_root=bundle.get("e2_root"),
        )
    if "e3b" in bundle:
        results["e3b"] = run_e3b_sweep(
            bundle["e3b"],
            bundle["e3b_root"],
            e1_root=bundle.get("e1_root"),
            e2_root=bundle.get("e2_root"),
            e3a_root=bundle.get("e3a_root"),
        )
    if "e3c" in bundle:
        results["e3c"] = run_e3c_sweep(
            bundle["e3c"],
            bundle["e3c_root"],
            e1_root=bundle.get("e1_root"),
        )
    if "e3c_fixed_energy" in bundle:
        results["e3c_fixed_energy"] = run_e3c_sweep(
            bundle["e3c_fixed_energy"], bundle["e3c_fixed_energy_root"], reuse=False
        )
    if "e3_convergence" in bundle:
        results["e3_convergence"] = run_e3_convergence_sweep(
            bundle["e3_convergence"],
            bundle["e3_convergence_root"],
            e1_root=bundle.get("e1_root"),
            e2_root=bundle.get("e2_root"),
            e3a_root=bundle.get("e3a_root"),
            e3b_root=bundle.get("e3b_root"),
            resume_from_step=bundle.get("convergence_resume_step", 20000),
        )
    if "e4a_datasets" in bundle:
        rt = detect_bayes_runtime(device=bundle.get("device"))
        print(
            f"E4A runtime: os={rt['os_sys']} platform={rt['platform']} "
            f"device={rt['device']} coarse_dtype={rt['coarse_dtype']}"
        )
        for name, present in rt["available_model_roots"].items():
            print(f"  Model folder {name}: {'found' if present else 'absent locally (skipped)'}")
        bayes_out = run_e4a_bayes_benchmark(
            bundle["e4a_datasets"],
            output_root=bundle["e4a_root"],
            device=rt["device"],
            solver=bundle["e4a_solver"],
        )
        comp_out = evaluate_models_against_bayes(
            bayes_out,
            results_base=bundle.get("results_base"),
            device=rt["device"],
            solver=bundle["e4a_solver"],
        )
        figs = plot_e4_bayes_summary(
            bayes_out, comp_out, save_dir=Path(bundle["e4a_root"]) / "figures", show=False
        )
        results["e4a"] = dict(bayes=bayes_out, comparison=comp_out, figures=figs, runtime=rt)
    return results


def main(argv=None):
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--stage",
        choices=(
            "smoke",
            "e3_smoke",
            "e0_pilot",
            "e1_pilot",
            "e2_pilot",
            "e2_intrinsic_pilot",
            "e3a_pilot",
            "e3b_pilot",
            "e3c_pilot",
            "convergence",
            "e2_intrinsic_convergence",
            "e3_convergence",
            "e0",
            "e1",
            "e2",
            "e2_intrinsic",
            "e3",
            "e3a",
            "e3b",
            "e3c",
            "e3c_fixed_energy",
            "e4a_smoke",
            "e4a_pilot",
            "e4a_e2",
            "e4a_e1",
            "e4a",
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
