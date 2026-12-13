"""Quality, denoising, spectral, milestone, coverage, CI, and interaction CSV exports."""

import math
import os
from pathlib import Path

import pandas as pd
from scipy import stats

from .checkpoints import atomic_json, load_artifact
from .config import quality_metric
from .metrics import state_dict_parameter_count

DEFAULT_PAIRED_METRICS = (
    "heldout_velocity_mse",
    "converted_x_nmse",
    "sliced_W1_features",
    "in_subspace_mse",
    "gen_normalized_orthogonal_residual_energy",
    "effective_rank",
    "fourier_nearest_manifold_nmse",
    "fourier_radial_mae",
    "fourier_phase_error",
    "fourier_phase_consistency",
    "fourier_valid_phase_fraction",
)

DEFAULT_INTERACTION_METRICS = (
    "heldout_velocity_mse",
    "converted_x_nmse",
    "fourier_nearest_manifold_nmse",
    "sliced_W1_features",
    "gen_normalized_orthogonal_residual_energy",
)


def _series_ci95_stats(series: pd.Series) -> dict:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    n = len(clean)
    if n == 0:
        return dict(mean=math.nan, std=math.nan, ci95_half=math.nan, ci95_low=math.nan, ci95_high=math.nan)
    mean = float(clean.mean())
    if n < 2:
        return dict(mean=mean, std=math.nan, ci95_half=math.nan, ci95_low=math.nan, ci95_high=math.nan)
    std = float(clean.std(ddof=1))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    half = t_crit * std / math.sqrt(n)
    return dict(mean=mean, std=std, ci95_half=half, ci95_low=mean - half, ci95_high=mean + half)


def _aggregate_stat_columns(df: pd.DataFrame, group_cols: list[str], stat_cols: list[str], *, extra_aggs=None) -> pd.DataFrame:
    rows = []
    for keys, sub in df.groupby(group_cols, sort=True, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row["seed_count"] = int(sub["seed"].nunique())
        for col in stat_cols:
            st = _series_ci95_stats(sub[col])
            row[f"{col}_mean"] = st["mean"]
            row[f"{col}_std"] = st["std"]
            row[f"{col}_ci95_half"] = st["ci95_half"]
            row[f"{col}_ci95_low"] = st["ci95_low"]
            row[f"{col}_ci95_high"] = st["ci95_high"]
        if extra_aggs:
            for name, col_name in extra_aggs.items():
                if col_name in sub.columns:
                    clean = pd.to_numeric(sub[col_name], errors="coerce").dropna()
                    row[name] = float(clean.mean()) if len(clean) else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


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
    """Aggregate per-seed paired x-vs-v gaps with mean, std, and Student's t 95% CIs."""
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
        columns.extend([f"{col}_mean", f"{col}_std", f"{col}_ci95_half", f"{col}_ci95_low", f"{col}_ci95_high"])
    if per_seed.empty:
        return pd.DataFrame(columns=columns)
    return _aggregate_stat_columns(per_seed, active_groups, stat_cols).sort_values(active_groups).reset_index(drop=True)


def paired_factor_penalties(
    quality_df: pd.DataFrame,
    *,
    factor_col: str,
    low_value,
    high_value,
    group_cols=("h", "D"),
    metrics=DEFAULT_INTERACTION_METRICS,
):
    """Compute paired per-seed complexity penalties G(h) = L(high, h) - L(low, h) per prediction target."""
    active_groups = [col for col in group_cols if col in quality_df.columns]
    present = [m for m in metrics if m in quality_df.columns]
    per_seed_cols = ["seed", "prediction", *active_groups, f"{factor_col}_low", f"{factor_col}_high"]
    stat_cols = []
    for m in present:
        per_seed_cols.extend([f"{m}_low", f"{m}_high", f"{m}_penalty", f"{m}_ratio"])
        stat_cols.extend([f"{m}_low", f"{m}_high", f"{m}_penalty", f"{m}_ratio"])

    summary_cols = ["prediction", *active_groups, f"{factor_col}_low", f"{factor_col}_high", "seed_count"]
    for col in stat_cols:
        summary_cols.extend([f"{col}_mean", f"{col}_std", f"{col}_ci95_half", f"{col}_ci95_low", f"{col}_ci95_high"])

    if quality_df.empty or not present or factor_col not in quality_df.columns:
        return pd.DataFrame(columns=per_seed_cols), pd.DataFrame(columns=summary_cols)

    key_cols = ["seed", "prediction", *active_groups]
    low_df = quality_df[quality_df[factor_col] == low_value].set_index(key_cols)
    high_df = quality_df[quality_df[factor_col] == high_value].set_index(key_cols)
    common = low_df.index.intersection(high_df.index)
    if len(common) == 0:
        return pd.DataFrame(columns=per_seed_cols), pd.DataFrame(columns=summary_cols)

    low_sub = low_df.loc[common]
    high_sub = high_df.loc[common]
    per_seed = low_sub[[]].reset_index()
    per_seed[f"{factor_col}_low"] = low_value
    per_seed[f"{factor_col}_high"] = high_value
    for m in present:
        lo_val = pd.to_numeric(low_sub[m], errors="coerce").to_numpy()
        hi_val = pd.to_numeric(high_sub[m], errors="coerce").to_numpy()
        per_seed[f"{m}_low"] = lo_val
        per_seed[f"{m}_high"] = hi_val
        per_seed[f"{m}_penalty"] = hi_val - lo_val
        per_seed[f"{m}_ratio"] = hi_val / pd.Series(lo_val).clip(lower=1e-12).to_numpy()
    per_seed = per_seed.sort_values(["prediction", *active_groups, "seed"]).reset_index(drop=True)

    summary = _aggregate_stat_columns(
        per_seed, ["prediction", *active_groups], stat_cols
    )
    summary.insert(len(["prediction", *active_groups]), f"{factor_col}_low", low_value)
    summary.insert(len(["prediction", *active_groups]) + 1, f"{factor_col}_high", high_value)
    summary = summary.sort_values(["prediction", *active_groups]).reset_index(drop=True)
    return per_seed, summary


def width_rescue_contrasts(
    per_seed_penalties: pd.DataFrame,
    *,
    width_col: str = "h",
    narrow_width: int | None = None,
    wide_width: int | None = None,
    metrics=DEFAULT_INTERACTION_METRICS,
) -> pd.DataFrame:
    """Measure paired change in penalty G(h_wide) - G(h_narrow) across network widths."""
    present = [m for m in metrics if f"{m}_penalty" in per_seed_penalties.columns]
    cols = ["prediction", "narrow_width", "wide_width", "seed_count"]
    for m in present:
        cols.extend(
            [
                f"{m}_penalty_narrow_mean",
                f"{m}_penalty_wide_mean",
                f"{m}_rescue_delta_mean",
                f"{m}_rescue_delta_std",
                f"{m}_rescue_delta_ci95_half",
                f"{m}_rescue_delta_ci95_low",
                f"{m}_rescue_delta_ci95_high",
                f"{m}_wide_over_narrow_mean",
            ]
        )
    if per_seed_penalties.empty or not present or width_col not in per_seed_penalties.columns:
        return pd.DataFrame(columns=cols)
    widths = sorted(pd.to_numeric(per_seed_penalties[width_col], errors="coerce").dropna().unique())
    if len(widths) < 2:
        return pd.DataFrame(columns=cols)
    w_narrow = int(widths[0]) if narrow_width is None else int(narrow_width)
    w_wide = int(widths[-1]) if wide_width is None else int(wide_width)

    narrow_df = per_seed_penalties[per_seed_penalties[width_col] == w_narrow].set_index(["seed", "prediction"])
    wide_df = per_seed_penalties[per_seed_penalties[width_col] == w_wide].set_index(["seed", "prediction"])
    common = narrow_df.index.intersection(wide_df.index)
    if len(common) == 0:
        return pd.DataFrame(columns=cols)

    paired = narrow_df.loc[common][[]].reset_index()
    paired["narrow_width"] = w_narrow
    paired["wide_width"] = w_wide
    for m in present:
        g_narrow = pd.to_numeric(narrow_df.loc[common, f"{m}_penalty"], errors="coerce").to_numpy()
        g_wide = pd.to_numeric(wide_df.loc[common, f"{m}_penalty"], errors="coerce").to_numpy()
        paired[f"{m}_narrow"] = g_narrow
        paired[f"{m}_wide"] = g_wide
        paired[f"{m}_delta"] = g_wide - g_narrow
        paired[f"{m}_ratio"] = g_wide / pd.Series(g_narrow).where(pd.Series(g_narrow).abs() > 1e-12, math.nan).to_numpy()

    rows = []
    for pred, sub in paired.groupby("prediction", sort=True):
        row = {"prediction": pred, "narrow_width": w_narrow, "wide_width": w_wide, "seed_count": int(sub["seed"].nunique())}
        for m in present:
            st = _series_ci95_stats(sub[f"{m}_delta"])
            row[f"{m}_penalty_narrow_mean"] = float(pd.to_numeric(sub[f"{m}_narrow"], errors="coerce").mean())
            row[f"{m}_penalty_wide_mean"] = float(pd.to_numeric(sub[f"{m}_wide"], errors="coerce").mean())
            row[f"{m}_rescue_delta_mean"] = st["mean"]
            row[f"{m}_rescue_delta_std"] = st["std"]
            row[f"{m}_rescue_delta_ci95_half"] = st["ci95_half"]
            row[f"{m}_rescue_delta_ci95_low"] = st["ci95_low"]
            row[f"{m}_rescue_delta_ci95_high"] = st["ci95_high"]
            ratio_clean = pd.to_numeric(sub[f"{m}_ratio"], errors="coerce").dropna()
            row[f"{m}_wide_over_narrow_mean"] = float(ratio_clean.mean()) if len(ratio_clean) else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_metrics_frame(df: pd.DataFrame, group_cols: list[str], metric_cols: list[str]) -> pd.DataFrame:
    """Aggregate arbitrary metric columns across seeds with mean, std, and Student's t 95% CIs."""
    active_groups = [col for col in group_cols if col in df.columns]
    present = [col for col in metric_cols if col in df.columns]
    columns = [*active_groups, "seed_count"]
    for col in present:
        columns.extend([f"{col}_mean", f"{col}_std", f"{col}_ci95_half", f"{col}_ci95_low", f"{col}_ci95_high"])
    if df.empty or not active_groups or not present:
        return pd.DataFrame(columns=columns)
    return _aggregate_stat_columns(df, active_groups, present).sort_values(active_groups).reset_index(drop=True)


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
        "fourier_mean_normalized_radius",
        "fourier_radial_mae",
        "fourier_radial_rmse",
        "fourier_phase_error",
        "fourier_phase_consistency",
        "fourier_valid_phase_fraction",
        "fourier_in_subspace_nearest_manifold_nmse",
        "fourier_nearest_manifold_nmse",
        "parameter_count",
        "elapsed_seconds",
        "train_elapsed_seconds",
    ]
    present = [m for m in base_metrics if m in frame.columns]
    columns = ["D", "prediction", "seed_count"]
    for m in present:
        columns.extend([f"{m}_mean", f"{m}_std", f"{m}_ci95_half", f"{m}_ci95_low", f"{m}_ci95_high"])
    if "real_vs_real_W1" in frame.columns:
        columns.append("real_vs_real_W1_mean")
    if frame.empty:
        return pd.DataFrame(columns=columns)
    extra = {"real_vs_real_W1_mean": "real_vs_real_W1"} if "real_vs_real_W1" in frame.columns else None
    return _aggregate_stat_columns(frame, ["D", "prediction"], present, extra_aggs=extra)


def _metric_rows_from_records(results):
    quality_rows, group_rows, history_rows, per_t_rows, sv_rows = [], {}, [], [], []
    for (seed, D, pred), record in sorted(results.items()):
        group = record["group"]
        train_sec = group.get("train_elapsed_seconds")
        param_count = record["metrics"].get("parameter_count")
        if param_count is None and "model_state_dict" in record:
            param_count = state_dict_parameter_count(record["model_state_dict"])
        row = dict(
            seed=seed,
            D=D,
            prediction=pred,
            steps=record["step"],
            **record["metrics"],
        )
        if param_count is not None:
            row["parameter_count"] = param_count
        row["elapsed_seconds"] = group.get("elapsed_seconds", math.nan)
        row["train_elapsed_seconds"] = float(train_sec) if train_sec is not None else math.nan
        quality_rows.append(row)
        group_rows[(seed, D)] = dict(
            group,
            train_elapsed_seconds=(float(train_sec) if train_sec is not None else math.nan),
        )
        for kind in ("train", "val", "grad_norm"):
            for step, value in record["histories"].get(kind, []):
                history_rows.append(dict(seed=seed, D=D, prediction=pred, kind=kind, step=step, loss=value))
        for pt_row in record.get("per_timestep", []):
            per_t_rows.append(dict(seed=seed, D=D, prediction=pred, steps=record["step"], **pt_row))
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
        columns=[
            "seed",
            "D",
            "elapsed_seconds",
            "train_elapsed_seconds",
            "peak_gpu_mb",
            "mode",
            "compiled",
            "microbatch",
            "fused",
            "device",
        ],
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
