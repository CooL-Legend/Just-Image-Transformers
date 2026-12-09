"""Quality, denoising, spectral, milestone, coverage, and multi-seed CSV exports."""

import os
from pathlib import Path

import pandas as pd

from .checkpoints import atomic_json, load_artifact
from .config import quality_metric

DEFAULT_PAIRED_METRICS = (
    "heldout_velocity_mse",
    "converted_x_nmse",
    "sliced_W1_features",
    "in_subspace_mse",
    "gen_normalized_orthogonal_residual_energy",
)


def paired_seed_gaps(
    quality_df: pd.DataFrame,
    group_cols=("d", "D"),
    *,
    metrics=DEFAULT_PAIRED_METRICS,
):
    """Compute per-seed paired differences (v-x = x-pred advantage, x-v) and ratios across targets."""
    active_groups = [col for col in group_cols if col in quality_df.columns]
    present = [m for m in metrics if m in quality_df.columns]
    columns = ["seed", *active_groups]
    for m in present:
        columns.extend([f"{m}_x_pred", f"{m}_v_pred", f"{m}_v_minus_x", f"{m}_x_minus_v", f"{m}_v_over_x"])
    if quality_df.empty or not present or "prediction" not in quality_df.columns:
        return pd.DataFrame(columns=columns)

    key_cols = ["seed", *active_groups]
    x_df = quality_df[quality_df["prediction"] == "x-pred"].set_index(key_cols)
    v_df = quality_df[quality_df["prediction"] == "v-pred"].set_index(key_cols)
    common = x_df.index.intersection(v_df.index)
    if len(common) == 0:
        return pd.DataFrame(columns=columns)

    x_sub = x_df.loc[common]
    v_sub = v_df.loc[common]
    out = x_sub[[]].reset_index()
    for m in present:
        x_val = pd.to_numeric(x_sub[m], errors="coerce").to_numpy()
        v_val = pd.to_numeric(v_sub[m], errors="coerce").to_numpy()
        out[f"{m}_x_pred"] = x_val
        out[f"{m}_v_pred"] = v_val
        out[f"{m}_v_minus_x"] = v_val - x_val
        out[f"{m}_x_minus_v"] = x_val - v_val
        out[f"{m}_v_over_x"] = v_val / pd.Series(x_val).clip(lower=1e-12).to_numpy()
    return out.sort_values([*active_groups, "seed"]).reset_index(drop=True)


def paired_prediction_gaps(
    quality_df: pd.DataFrame,
    group_cols=("d", "D"),
    *,
    metrics=DEFAULT_PAIRED_METRICS,
):
    """Aggregate per-seed paired x-vs-v gaps (positive v_minus_x indicates x-pred advantage)."""
    per_seed = paired_seed_gaps(quality_df, group_cols=group_cols, metrics=metrics)
    active_groups = [col for col in group_cols if col in quality_df.columns]
    present = [m for m in metrics if m in quality_df.columns]
    stat_cols = [
        f"{m}_{suffix}"
        for m in present
        for suffix in ("x_pred", "v_pred", "v_minus_x", "x_minus_v", "v_over_x")
    ]
    columns = [*active_groups, "seed_count"]
    for col in stat_cols:
        columns.extend([f"{col}_mean", f"{col}_std"])
    if per_seed.empty:
        return pd.DataFrame(columns=columns)

    aggs = {"seed_count": ("seed", "nunique")}
    for col in stat_cols:
        aggs[f"{col}_mean"] = (col, "mean")
        aggs[f"{col}_std"] = (col, "std")
    return (
        per_seed.groupby(active_groups, as_index=False)
        .agg(**aggs)
        .sort_values(active_groups)
        .reset_index(drop=True)
    )


def aggregate_quality(frame, metric="sliced_W1_2d"):
    base_metrics = [
        metric,
        "off_plane_RMS",
        "gen_orthogonal_residual_energy",
        "gen_normalized_orthogonal_residual_energy",
        "gen_orthogonal_energy_frac",
        "gen_in_subspace_energy",
        "gen_subspace_energy_ratio",
        "heldout_velocity_mse",
        "converted_x_mse",
        "converted_x_nmse",
        "in_subspace_mse",
        "in_subspace_mse_per_coord",
        "denoise_orthogonal_residual_energy",
        "denoise_normalized_orthogonal_residual_energy",
        "sv_max",
        "sv_min",
        "sv_median",
        "effective_rank",
        "in_subspace_sv_max",
        "perp_sv_max",
        "in_subspace_weight_energy_frac",
        "mean_theoretical_v_mse_bound",
        "mean_theoretical_x_nmse_bound",
    ]
    present = [m for m in base_metrics if m in frame.columns]
    columns = ["D", "prediction", "seed_count"]
    for m in present:
        columns.extend([f"{m}_mean", f"{m}_std"])
    if "real_vs_real_W1" in frame.columns:
        columns.append("real_vs_real_W1_mean")
    if frame.empty:
        return pd.DataFrame(columns=columns)
    aggs = {"seed_count": ("seed", "nunique")}
    for m in present:
        aggs[f"{m}_mean"] = (m, "mean")
        aggs[f"{m}_std"] = (m, "std")
    if "real_vs_real_W1" in frame.columns:
        aggs["real_vs_real_W1_mean"] = ("real_vs_real_W1", "mean")
    return frame.groupby(["D", "prediction"], as_index=False).agg(**aggs)


def _metric_rows_from_records(results):
    quality_rows, group_rows, history_rows, per_t_rows, sv_rows = [], {}, [], [], []
    for (seed, D, pred), record in sorted(results.items()):
        quality_rows.append(dict(seed=seed, D=D, prediction=pred, steps=record["step"], **record["metrics"]))
        group_rows[(seed, D)] = record["group"]
        for kind in ("train", "val", "grad_norm"):
            for step, value in record["histories"].get(kind, []):
                history_rows.append(dict(seed=seed, D=D, prediction=pred, kind=kind, step=step, loss=value))
        for row in record.get("per_timestep", []):
            per_t_rows.append(dict(seed=seed, D=D, prediction=pred, steps=record["step"], **row))
        spectrum = record.get("singular_values")
        if spectrum:
            sv = spectrum.get("singular_values", [])
            sv_in = spectrum.get("in_subspace_singular_values", [])
            sv_perp = spectrum.get("orthogonal_singular_values", [])
            for idx, val in enumerate(sv):
                sv_rows.append(
                    dict(
                        seed=seed,
                        D=D,
                        prediction=pred,
                        steps=record["step"],
                        index=idx,
                        singular_value=val,
                        in_subspace_sv=sv_in[idx] if idx < len(sv_in) else None,
                        orthogonal_sv=sv_perp[idx] if idx < len(sv_perp) else None,
                    )
                )
    return quality_rows, group_rows, history_rows, per_t_rows, sv_rows


def build_reports(config, results, milestone_results=None):
    """Build quality, summary, history, spectral, coverage, and milestone DataFrames in memory."""
    quality_rows, group_rows, history_rows, per_t_rows, sv_rows = _metric_rows_from_records(results)
    metric = quality_metric(config)

    default_quality_cols = ["seed", "D", "prediction", "steps", metric, "off_plane_RMS", "real_vs_real_W1"]
    quality = (
        pd.DataFrame(quality_rows)
        if quality_rows
        else pd.DataFrame(columns=default_quality_cols)
    )
    groups = pd.DataFrame(
        list(group_rows.values()),
        columns=["seed", "D", "elapsed_seconds", "peak_gpu_mb", "mode", "compiled", "microbatch", "fused", "device"],
    )

    coverage_rows = []
    for seed in config.seeds:
        for D in config.dimensions:
            checkpoint = None
            if not all((seed, D, p) in results for p in config.prediction_types):
                checkpoint = load_artifact(config, D, seed, quiet=True)
            for pred in config.prediction_types:
                complete = (seed, D, pred) in results
                step = config.steps if complete else (checkpoint["step"] if checkpoint else 0)
                coverage_rows.append(
                    dict(
                        seed=seed,
                        D=D,
                        prediction=pred,
                        step=step,
                        status="complete" if complete else "partial" if step else "pending",
                    )
                )
                if checkpoint:
                    for kind in ("train", "val", "grad_norm"):
                        for history_step, value in checkpoint["histories"][pred].get(kind, []):
                            history_rows.append(
                                dict(seed=seed, D=D, prediction=pred, kind=kind, step=history_step, loss=value)
                            )

    milestone_rows = []
    for payload in milestone_results or []:
        for pred, record in sorted(payload["records"].items()):
            milestone_rows.append(
                dict(
                    seed=payload["seed"],
                    D=payload["D"],
                    prediction=pred,
                    steps=payload["step"],
                    **record["metrics"],
                )
            )
    milestones = pd.DataFrame(milestone_rows) if milestone_rows else pd.DataFrame(columns=default_quality_cols)

    coverage = pd.DataFrame(coverage_rows)
    full_seeds = [
        seed
        for seed in config.seeds
        if all((seed, D, p) in results for D in config.dimensions for p in config.prediction_types)
    ]
    summary = aggregate_quality(quality, metric)
    balanced_summary = aggregate_quality(quality[quality["seed"].isin(full_seeds)], metric)
    histories = pd.DataFrame(history_rows, columns=["seed", "D", "prediction", "kind", "step", "loss"])
    per_timestep = pd.DataFrame(per_t_rows)
    singular_values = pd.DataFrame(sv_rows)

    tables = dict(
        quality=quality,
        summary=summary,
        balanced_summary=balanced_summary,
        groups=groups,
        coverage=coverage,
        histories=histories,
        per_timestep=per_timestep,
        singular_values=singular_values,
        milestones=milestones,
    )
    return tables, full_seeds


def export_reports(config, results, milestone_results=None):
    root = Path(config.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    tables, full_seeds = build_reports(config, results, milestone_results=milestone_results)
    for name, table in tables.items():
        temp = root / f"{name}.tmp.csv"
        table.to_csv(temp, index=False)
        os.replace(temp, root / f"{name}.csv")
    atomic_json(
        root / "coverage_summary.json",
        dict(
            complete_seeds=full_seeds,
            completed_jobs=len(results),
            requested_jobs=len(config.seeds) * len(config.dimensions) * len(config.prediction_types),
        ),
    )
    return tables
