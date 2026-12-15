"""Sample grids, loss curves, and E0/E1 standardized comparison plots."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd
import torch

from .checkpoints import load_artifact, prepare_output
from .config import SEED, TARGET_OPTIMAL_SKIP_SIGNS, apply_config, projected_samples_key
from .data import fourier_features, fourier_group_indices, sample_underlying_data, signal_scale
from .runtime import make_generator, stream_seed
from .sampling import resample_saved

_PREDICTION_ORDER = ("x-pred", "v-pred", "eps-pred")
_PREDICTION_STYLES = {
    "x-pred": {"color": "#1f77b4", "marker": "o", "label": "x-pred"},
    "v-pred": {"color": "#ff7f0e", "marker": "s", "label": "v-pred"},
    "eps-pred": {"color": "#2ca02c", "marker": "^", "label": "eps-pred"},
}
_FALLBACK_COLORS = ("#9467bd", "#8c564b", "#e377c2", "#7f7f7f")
_FALLBACK_MARKERS = ("D", "v", "P", "X")


def _ordered_predictions(present):
    present_set = set(present)
    ordered = [pred for pred in _PREDICTION_ORDER if pred in present_set]
    extras = sorted(pred for pred in present_set if pred not in _PREDICTION_ORDER)
    return ordered + extras


def _prediction_style(pred, fallback_idx=0):
    if pred in _PREDICTION_STYLES:
        return _PREDICTION_STYLES[pred]
    return {
        "color": _FALLBACK_COLORS[fallback_idx % len(_FALLBACK_COLORS)],
        "marker": _FALLBACK_MARKERS[fallback_idx % len(_FALLBACK_MARKERS)],
        "label": pred,
    }


def _safe_log_yerr(y, yerr):
    if yerr is None:
        return None
    y_arr = np.asarray(y, dtype=np.float64)
    err_arr = np.nan_to_num(np.asarray(yerr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if np.all(err_arr == 0.0):
        return None
    if np.all((y_arr - err_arr) > 0.0):
        return err_arr
    # Prevent log-scale error bars from reaching zero or negative y values on single-seed/noisy runs.
    lower = np.minimum(err_arr, 0.999 * np.maximum(y_arr, 0.0))
    return np.vstack((lower, err_arr))


def _plot_log_series(ax, x, y, yerr=None, *, pred, fallback_idx=0, log_y=True, capsize=3.0, **kwargs):
    style = _prediction_style(pred, fallback_idx)
    err = _safe_log_yerr(y, yerr) if log_y else yerr
    params = dict(
        color=style["color"],
        marker=style["marker"],
        markersize=5.5,
        linewidth=1.8,
        capsize=capsize,
        elinewidth=1.0,
        label=style["label"],
    )
    params.update(kwargs)
    return ax.errorbar(x, y, yerr=err, **params)


def _set_log_dimension_ticks(ax, dimensions):
    ticks = sorted({int(d) for d in dimensions})
    ax.set_xscale("log")
    if ticks:
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(d) for d in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())


def _add_bottleneck_vline(ax, xs, hidden_dim, *, label=None):
    if hidden_dim is not None and xs and min(xs) <= hidden_dim <= max(xs):
        ax.axvline(hidden_dim, color="0.45", linestyle="--", linewidth=1.1, label=label)


def _save_and_show(fig, save_path, *, dpi=140, show: bool = True):
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def _spiral_bounds(true_points):
    lower, upper = true_points.min(axis=0), true_points.max(axis=0)
    padding = 0.15 * (upper - lower).clip(min=1e-4)
    return lower - padding, upper + padding


def _scatter_spiral_panel(ax, points, *, color, lower=None, upper=None, view="target", show_outside=False):
    ax.scatter(points[:, 0], points[:, 1], s=3, color=color, alpha=0.6)
    ax.set_aspect("equal", adjustable="box")
    if show_outside and view == "target" and lower is not None and upper is not None:
        outside = int(((points < lower) | (points > upper)).any(axis=1).sum())
        ax.text(
            0.03,
            0.97,
            f"{outside:,}/{len(points):,} outside view",
            transform=ax.transAxes,
            va="top",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="0.82", alpha=0.9),
        )


def _reference_data(config, D=None):
    generator = torch.Generator(device="cpu").manual_seed(SEED + 100000)
    if config.pipeline_version == 1:
        return sample_underlying_data(1, device="cpu", config=config, generator=generator)[0].numpy()
    ambient_dim = config.dimensions[0] if D is None else D
    n = min(config.test_samples, 5000)
    return sample_underlying_data(n, device="cpu", config=config, D=ambient_dim, generator=generator).numpy()


def plot_target(config, save_dir=None):
    """Preview the target distribution projected onto its leading 2 feature coordinates."""
    folder = Path(save_dir) if save_dir is not None else prepare_output(config) / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    points = _reference_data(config)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.scatter(points[:, 0], points[:, 1], s=3, alpha=0.65)
    ax.set(title=f"Target data · {config.distribution}", aspect="equal", xlabel="coord 1", ylabel="coord 2")
    fig.tight_layout()
    fig.savefig(folder / "target_data.png", dpi=140)
    plt.show()
    plt.close(fig)


def plot_sweep(results, config, seed=42, save_dir=None, *, view="target"):
    """Plot generated samples and train/val loss curves across dimensions and prediction targets."""
    apply_config(config)
    if view not in ("target", "all"):
        raise ValueError("view must be 'target' or 'all'")
    pred_types = tuple(config.prediction_types)
    sample_key = projected_samples_key(config.distribution)
    save_dir = Path(save_dir) if save_dir is not None else Path(config.output_dir) / "figures"
    save_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        len(config.dimensions),
        1 + len(pred_types),
        squeeze=False,
        sharex="row",
        sharey="row",
        figsize=(3 * (1 + len(pred_types)), 2.6 * len(config.dimensions)),
    )
    for row, D in enumerate(config.dimensions):
        true = _reference_data(config, D=D)[:, :2]
        lower, upper = _spiral_bounds(true)
        _scatter_spiral_panel(axes[row, 0], true, color="#f5a623", lower=lower, upper=upper, view=view)
        axes[row, 0].set_ylabel(f"D={D}")
        for col, pred in enumerate(pred_types, 1):
            record = results.get((seed, D, pred))
            if record:
                samples = record[sample_key].numpy()[:, :2]
                _scatter_spiral_panel(
                    axes[row, col], samples, color="#1f77b4", lower=lower, upper=upper, view=view, show_outside=True
                )
            else:
                axes[row, col].set_aspect("equal", adjustable="box")
                axes[row, col].text(
                    0.5, 0.5, "pending / partial", transform=axes[row, col].transAxes,
                    ha="center", va="center", color="gray",
                )
        if view == "target":
            axes[row, 0].set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]))
    for ax, label in zip(axes[0], ["ground truth", *pred_types]):
        ax.set_title(label)
    fig.suptitle(f"Generated samples — seed {seed}", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))
    suffix = "_all" if view == "all" else ""
    _save_and_show(fig, save_dir / f"samples_seed_{seed}{suffix}.png", dpi=140)

    fig, axes = plt.subplots(
        len(config.dimensions), 2, squeeze=False, figsize=(11, 2.4 * len(config.dimensions))
    )
    for row, D in enumerate(config.dimensions):
        checkpoint = None
        if not all((seed, D, p) in results for p in pred_types):
            checkpoint = load_artifact(config, D, seed, quiet=True)
        for idx_p, pred in enumerate(pred_types):
            record = results.get((seed, D, pred))
            histories = record["histories"] if record else checkpoint["histories"][pred] if checkpoint else {}
            color = _prediction_style(pred, idx_p)["color"]
            for col, kind in enumerate(("train", "val")):
                values = histories.get(kind, [])
                if values:
                    steps, losses = zip(*values)
                    axes[row, col].plot(steps, losses, color=color, label=pred)
        for col, kind in enumerate(("train", "val")):
            ax = axes[row, col]
            ax.set_title(f"D={D} · {kind}")
            ax.set_xlabel("optimizer update")
            ax.set_ylabel("velocity MSE")
            if ax.lines:
                ax.set_yscale("log")
                ax.legend(fontsize=8)
            else:
                ax.text(0.5, 0.5, "pending", transform=ax.transAxes, ha="center")
            ax.grid(alpha=0.25)
    fig.tight_layout()
    _save_and_show(fig, save_dir / f"losses_seed_{seed}.png", dpi=140)


def _plot_scaling_grid(
    summary_df,
    x_col,
    x_label,
    panels,
    *,
    save_path=None,
    vline=None,
    ncols=4,
    exact_x_ticks=False,
):
    """Plot a multi-panel metric grid against x_col across prediction targets."""
    available = [panel for panel in panels if panel["col"] in summary_df.columns]
    if not available:
        return None
    nrows = (len(available) + ncols - 1) // ncols
    cols_used = min(ncols, len(available))
    fig, axes = plt.subplots(
        nrows, cols_used, figsize=(4.3 * cols_used, 3.5 * nrows), squeeze=False, layout="constrained"
    )
    flat_axes = axes.ravel()
    preds = _ordered_predictions(summary_df["prediction"].unique())
    for idx, (ax, panel) in enumerate(zip(flat_axes, available)):
        col = panel["col"]
        std_col = col.replace("_mean", "_std")
        y_values = []
        is_log = panel.get("yscale") == "log"
        for idx_p, pred in enumerate(preds):
            ordered = summary_df[summary_df["prediction"] == pred].sort_values(x_col)
            if ordered.empty:
                continue
            y = ordered[col]
            y_values.append(y)
            yerr = ordered[std_col] if (std_col in ordered.columns and ordered[std_col].notna().any()) else None
            _plot_log_series(
                ax,
                ordered[x_col],
                y,
                yerr=yerr,
                pred=pred,
                fallback_idx=idx_p,
                log_y=is_log,
                markersize=4.5,
                linewidth=1.5,
            )
        if vline is not None:
            ax.axvline(vline["x"], color="0.5", linestyle="--", linewidth=1, label=vline["label"] if idx == 0 else None)
        ref_fn = panel.get("ref_fn")
        if ref_fn is not None:
            xs = sorted(summary_df[x_col].unique())
            ax.plot(xs, [ref_fn(x) for x in xs], color="0.4", linestyle=":", linewidth=1.2, label=panel.get("ref_label"))
        ax.set(xscale="log", xlabel=x_label, ylabel=panel["ylabel"], title=panel["title"])
        if exact_x_ticks:
            _set_log_dimension_ticks(ax, summary_df[x_col].unique())
        if is_log:
            all_y = torch.as_tensor([v for s in y_values for v in s.tolist()], dtype=torch.float64)
            if (all_y > 0).any():
                ax.set_yscale("log")
        if "ylim" in panel:
            ax.set_ylim(*panel["ylim"])
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    for unused in flat_axes[len(available):]:
        unused.remove()
    _save_and_show(fig, save_path, dpi=140)
    return fig


def plot_e0_summary(summary_df, save_dir=None, *, hidden_dim=256, d_lin=2):
    """Plot E0 sample, denoising, residual, and weight-spectrum metrics vs ambient dimension D."""
    if summary_df.empty:
        return None
    df = summary_df.copy()
    _ensure_normalized_ortho_energy(df, df["D"])
    panels = [
        dict(col="sliced_W1_2d_mean", title="Sliced W1 (2D) vs. D", ylabel="Sliced W1 (2D)", yscale="log"),
        dict(col="heldout_velocity_mse_mean", title="Held-out velocity MSE vs. D", ylabel="Velocity MSE", yscale="log"),
        dict(col="converted_x_nmse_mean", title="Converted x-space NMSE vs. D", ylabel="x-space NMSE", yscale="log"),
        dict(
            col="gen_normalized_orthogonal_residual_energy_mean",
            title="Normalized orthogonal residual energy vs. D",
            ylabel=r"$\mathbb{E}\|(I - PP^\top)\hat x\|^2 / D$",
            yscale="log",
        ),
        dict(col="in_subspace_mse_mean", title="In-subspace MSE (denoising) vs. D", ylabel="In-subspace MSE", yscale="log"),
        dict(
            col="gen_orthogonal_residual_energy_mean",
            title="Orthogonal residual energy (raw) vs. D",
            ylabel=r"$\mathbb{E}\|(I - PP^\top)\hat x\|^2$",
            yscale="log",
        ),
        dict(
            col="effective_rank_mean",
            title="Effective output rank vs. D",
            ylabel="Effective rank",
            ref_fn=lambda D: min(D, hidden_dim),
            ref_label=f"min(D, h={hidden_dim})",
        ),
        dict(
            col="in_subspace_weight_energy_frac_mean",
            title="In-subspace weight energy fraction vs. D",
            ylabel=r"$\|P^\top W_{out}\|_F^2 / \|W_{out}\|_F^2$",
            ylim=(-0.03, 1.05),
            ref_fn=lambda D: min(1.0, d_lin / D),
            ref_label=f"isotropic ({d_lin}/D)",
        ),
    ]
    save_path = Path(save_dir) / "e0_dimension_scaling.png" if save_dir is not None else None
    return _plot_scaling_grid(df, "D", "Ambient dimension D", panels, save_path=save_path)


def final_validation_losses(histories_df):
    """Extract final validation velocity MSE per (seed, D, prediction) and aggregate across seeds."""
    cols = ["D", "prediction", "seed_count", "step_min", "step_max", "val_loss_mean", "val_loss_std"]
    if histories_df is None or histories_df.empty:
        return pd.DataFrame(columns=cols)
    val = histories_df[histories_df["kind"] == "val"]
    if val.empty:
        return pd.DataFrame(columns=cols)
    final_rows = (
        val.sort_values("step")
        .groupby(["seed", "D", "prediction"], as_index=False)
        .last()
    )
    return final_rows.groupby(["D", "prediction"], as_index=False).agg(
        seed_count=("seed", "nunique"),
        step_min=("step", "min"),
        step_max=("step", "max"),
        val_loss_mean=("loss", "mean"),
        val_loss_std=("loss", "std"),
    )


def plot_e0_spiral_grid(
    results,
    config,
    *,
    seed=42,
    dimensions=(2, 16, 64, 512),
    save_dir=None,
    filename="figure_1_generated_spirals.png",
    view="target",
):
    """Plot Figure 1: qualitative spiral reproduction across key ambient dimensions D."""
    apply_config(config)
    if view not in ("target", "all"):
        raise ValueError("view must be 'target' or 'all'")
    dims = [D for D in dimensions if D in config.dimensions] or list(config.dimensions)
    if not dims:
        return None
    pred_types = tuple(_ordered_predictions(config.prediction_types))
    sample_key = projected_samples_key(config.distribution)
    fig_dir = Path(save_dir) if save_dir is not None else Path(config.output_dir) / "figures"

    fig, axes = plt.subplots(
        1 + len(pred_types),
        len(dims),
        squeeze=False,
        sharex="col",
        sharey="col",
        figsize=(3.1 * len(dims), 2.85 * (1 + len(pred_types))),
        layout="constrained",
    )
    for col, D in enumerate(dims):
        true = _reference_data(config, D=D)[:, :2]
        lower, upper = _spiral_bounds(true)
        _scatter_spiral_panel(axes[0, col], true, color="#f5a623", lower=lower, upper=upper, view=view)
        axes[0, col].set_title(f"D = {D}", fontsize=11)
        for row, pred in enumerate(pred_types, 1):
            record = results.get((seed, D, pred))
            if record:
                samples = record[sample_key].numpy()[:, :2]
                _scatter_spiral_panel(
                    axes[row, col],
                    samples,
                    color="#1f77b4",
                    lower=lower,
                    upper=upper,
                    view=view,
                    show_outside=True,
                )
            else:
                axes[row, col].set_aspect("equal", adjustable="box")
                axes[row, col].text(
                    0.5, 0.5, "pending / partial", transform=axes[row, col].transAxes,
                    ha="center", va="center", color="gray",
                )
        # Set shared column bounds after all rows are plotted so autoscaling cannot override target limits.
        if view == "target":
            axes[0, col].set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]))

    for row, label in enumerate(["Ground truth", *pred_types]):
        axes[row, 0].set_ylabel(label, fontsize=11)
    fig.suptitle(f"Generated spiral samples across ambient dimension D (seed {seed})", fontsize=12)
    _save_and_show(fig, fig_dir / filename if fig_dir is not None else None, dpi=200)
    return fig


def plot_e0_val_velocity_mse(
    histories_df,
    *,
    save_dir=None,
    filename="figure_2_val_velocity_mse.png",
    hidden_dim=256,
):
    """Plot Figure 2: final validation velocity MSE vs. ambient dimension D."""
    summary = final_validation_losses(histories_df)
    if summary.empty:
        return None
    xs = sorted(summary["D"].unique())
    fig, ax = plt.subplots(figsize=(6.4, 4.4), layout="constrained")
    for idx_p, pred in enumerate(_ordered_predictions(summary["prediction"].unique())):
        ordered = summary[summary["prediction"] == pred].sort_values("D")
        if ordered.empty:
            continue
        _plot_log_series(
            ax,
            ordered["D"],
            ordered["val_loss_mean"],
            yerr=ordered["val_loss_std"],
            pred=pred,
            fallback_idx=idx_p,
            log_y=True,
        )
    _add_bottleneck_vline(ax, xs, hidden_dim, label=f"hidden width h = {hidden_dim}")
    _set_log_dimension_ticks(ax, xs)
    if (summary["val_loss_mean"] > 0).any():
        ax.set_yscale("log")
    step_min, step_max = int(summary["step_min"].min()), int(summary["step_max"].max())
    step_note = f"step {step_max:,}" if step_min == step_max else f"steps {step_min:,}–{step_max:,}"
    ax.set(
        xlabel="Ambient dimension D",
        ylabel="Validation velocity MSE",
        title=f"Validation velocity MSE vs. D ({step_note})",
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)
    save_path = Path(save_dir) / filename if save_dir is not None else None
    _save_and_show(fig, save_path, dpi=200)
    return fig


def plot_e0_clean_nmse_vs_timestep(
    per_t_df,
    *,
    dimensions=None,
    save_dir=None,
    filename="figure_3_clean_nmse_vs_timestep.png",
):
    """Plot Figure 3: clean x-space NMSE vs. timestep across ambient dimensions D."""
    if per_t_df is None or per_t_df.empty or "converted_x_nmse" not in per_t_df.columns:
        return None
    grouped = per_t_df.groupby(["D", "prediction", "t"], as_index=False)["converted_x_nmse"].agg(
        mean="mean",
        std="std",
        seed_count="count",
    )
    available_dims = sorted(grouped["D"].unique())
    dims = [d for d in (dimensions or available_dims) if d in available_dims]
    if not dims:
        return None

    ncols = min(4, len(dims))
    nrows = math.ceil(len(dims) / ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(3.55 * ncols, 3.35 * nrows),
        squeeze=False,
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    flat_axes = axes.ravel()
    preds = _ordered_predictions(grouped["prediction"].unique())
    has_positive = (grouped["mean"] > 0).any()

    for idx, (ax, D) in enumerate(zip(flat_axes, dims)):
        sub = grouped[grouped["D"] == D]
        for idx_p, pred in enumerate(preds):
            curve = sub[sub["prediction"] == pred].sort_values("t")
            if curve.empty:
                continue
            _plot_log_series(
                ax,
                curve["t"],
                curve["mean"],
                yerr=curve["std"],
                pred=pred,
                fallback_idx=idx_p,
                log_y=has_positive,
                capsize=2.5,
                elinewidth=0.9,
                markersize=4.5,
            )
        ax.axhline(1.0, color="0.5", linestyle=":", linewidth=1.0, label="Trivial zero pred (NMSE = 1)")
        if has_positive:
            ax.set_yscale("log")
        ax.set(xlim=(0.0, 1.0), title=f"D = {int(D)}")
        ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
        if idx // ncols == nrows - 1:
            ax.set_xlabel("Timestep t")
        if idx % ncols == 0:
            ax.set_ylabel("Clean x-space NMSE")
        ax.grid(alpha=0.25)

    handles, labels = flat_axes[0].get_legend_handles_labels()
    if len(flat_axes) > len(dims):
        for unused in flat_axes[len(dims):]:
            unused.axis("off")
        seeds = int(grouped["seed_count"].max())
        legend_title = f"Prediction target ({seeds} seeds, mean ± std)" if seeds > 1 else "Prediction target"
        flat_axes[len(dims)].legend(
            handles,
            labels,
            loc="center",
            fontsize=9,
            title=legend_title,
            title_fontsize=9,
            frameon=True,
        )
    else:
        fig.legend(handles, labels, loc="outside lower center", ncol=min(4, len(labels)), fontsize=9)

    fig.suptitle("Clean x-space NMSE vs. timestep across ambient dimension D", fontsize=12)
    save_path = Path(save_dir) / filename if save_dir is not None else None
    _save_and_show(fig, save_path, dpi=200)
    return fig


def _plot_metric_vs_d(ax, df, mean_col, preds):
    std_col = mean_col.replace("_mean", "_std")
    for idx_p, pred in enumerate(preds):
        ordered = df[df["prediction"] == pred].sort_values("D")
        if ordered.empty:
            continue
        _plot_log_series(
            ax,
            ordered["D"],
            ordered[mean_col],
            yerr=ordered[std_col] if std_col in ordered.columns else None,
            pred=pred,
            fallback_idx=idx_p,
            log_y=True,
        )


def _plot_wasserstein_panel(ax, summary_df, preds, hidden_dim):
    xs_all = sorted(summary_df["D"].unique())
    _plot_metric_vs_d(ax, summary_df, "sliced_W1_2d_mean", preds)
    if "real_vs_real_W1_mean" in summary_df.columns:
        baseline = summary_df.groupby("D", as_index=False)["real_vs_real_W1_mean"].mean().sort_values("D")
        ax.plot(
            baseline["D"],
            baseline["real_vs_real_W1_mean"],
            color="0.25",
            linestyle="-.",
            linewidth=1.4,
            label="Real vs. real baseline",
        )
    _add_bottleneck_vline(ax, xs_all, hidden_dim, label=f"hidden width h = {hidden_dim}")
    _set_log_dimension_ticks(ax, xs_all)
    if (summary_df["sliced_W1_2d_mean"] > 0).any():
        ax.set_yscale("log")
    ax.set(
        xlabel="Ambient dimension D",
        ylabel="Projected Sliced W1 (2D)",
        title="(a) Projected Wasserstein-1 (2D) vs. D",
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper left")


def _plot_off_subspace_panel(ax, summary_df, preds, hidden_dim, d_lin):
    has_low_dim = bool((summary_df["D"] <= d_lin).any())
    ortho_df = summary_df[summary_df["D"] > d_lin]
    if ortho_df.empty:
        ortho_df = summary_df
        has_low_dim = False
    xs_ortho = sorted(ortho_df["D"].unique())
    _plot_metric_vs_d(ax, ortho_df, "off_plane_RMS_mean", preds)
    if (summary_df["D"] > d_lin).any() and xs_ortho:
        ax.plot(
            xs_ortho,
            [math.sqrt(d) for d in xs_ortho],
            color="0.35",
            linestyle=":",
            linewidth=1.4,
            label=r"Signal RMS norm ($\sqrt{D}$)",
        )
    _add_bottleneck_vline(ax, xs_ortho, hidden_dim, label=f"hidden width h = {hidden_dim}")
    _set_log_dimension_ticks(ax, xs_ortho)
    if (ortho_df["off_plane_RMS_mean"] > 0).any():
        ax.set_yscale("log")
    ax.set(
        xlabel="Ambient dimension D",
        ylabel=r"Off-subspace RMS $\sqrt{\mathbb{E}\|(I - PP^\top)\hat x\|^2}$",
        title="(b) Off-subspace RMS vs. D",
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper left")
    if has_low_dim:
        d2_rms = float(summary_df.loc[summary_df["D"] <= d_lin, "off_plane_RMS_mean"].max())
        ax.text(
            0.97,
            0.04,
            f"D = {d_lin} omitted (0 orthogonal dims;\nFP32 roundoff RMS ≈ {d2_rms:.1e})",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="0.82", alpha=0.92),
        )


def plot_e0_generation_metrics(
    summary_df,
    *,
    save_dir=None,
    filename="figure_4_wasserstein_and_off_subspace_rms.png",
    hidden_dim=256,
    d_lin=2,
):
    """Plot Figure 4: projected Wasserstein-1 (2D) and off-subspace RMS vs. ambient dimension D."""
    if summary_df is None or summary_df.empty:
        return None
    if "sliced_W1_2d_mean" not in summary_df.columns or "off_plane_RMS_mean" not in summary_df.columns:
        return None

    preds = _ordered_predictions(summary_df["prediction"].unique())
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.8, 4.6), layout="constrained")
    _plot_wasserstein_panel(ax0, summary_df, preds, hidden_dim)
    _plot_off_subspace_panel(ax1, summary_df, preds, hidden_dim, d_lin)
    fig.suptitle("Generation failure and its off-subspace explanation vs. D", fontsize=12)
    save_path = Path(save_dir) / filename if save_dir is not None else None
    _save_and_show(fig, save_path, dpi=200)
    return fig


def plot_e0_report_figures(output, config, *, seed=None, save_dir=None, view="target"):
    """Generate and save E0 report Figures 1–4 from sweep outputs."""
    target_seed = config.seeds[0] if seed is None else seed
    fig_dir = Path(save_dir) if save_dir is not None else Path(config.output_dir) / "figures"
    return {
        "figure_1": plot_e0_spiral_grid(output["results"], config, seed=target_seed, save_dir=fig_dir, view=view),
        "figure_2": plot_e0_val_velocity_mse(
            output.get("histories"), save_dir=fig_dir, hidden_dim=config.hidden_dim
        ),
        "figure_3": plot_e0_clean_nmse_vs_timestep(output.get("per_timestep"), save_dir=fig_dir),
        "figure_4": plot_e0_generation_metrics(
            output.get("summary"), save_dir=fig_dir, hidden_dim=config.hidden_dim
        ),
    }


def _e1_sample_pairs(config, D, seed, v_features, x_features):
    """Select matching generated rows and return displayed Fourier pairs in units of the true radius."""
    K = config.harmonics
    if v_features.ndim != 2 or v_features.shape != x_features.shape or v_features.shape[1] != 2 * K:
        raise ValueError(f"Expected paired v-pred and x-pred samples with shape (N, {2 * K})")
    total = len(v_features)
    if not total:
        raise ValueError("No generated Fourier samples to plot")
    harmonics = np.rint(np.linspace(1, K, min(K, 4))).astype(int)
    count = min(total, 700)
    row_rng = make_generator(stream_seed(seed, "e1_plot_rows", D))
    rows = torch.randperm(total, generator=row_rng)[:count]
    phase_rng = make_generator(stream_seed(seed, "e1_plot_truth", D))
    phase = 2 * torch.pi * torch.rand(count, dtype=torch.float64, generator=phase_rng)
    scale = signal_scale(config, D)
    features = {
        "Ground truth": fourier_features(phase, K) * scale,
        "v-pred": v_features[rows],
        "x-pred": x_features[rows],
    }
    radius = scale / math.sqrt(K)
    pairs = {
        name: values.detach().cpu().reshape(count, K, 2)[:, harmonics - 1].double().numpy() / radius
        for name, values in features.items()
    }
    return harmonics, pairs


def _e1_phase_residual(first_pair, harmonic_pair, harmonic):
    """Return the first phase and wrapped phase residual for pairs with identifiable angles."""
    valid = (np.linalg.norm(first_pair, axis=1) >= 0.1) & (np.linalg.norm(harmonic_pair, axis=1) >= 0.1)
    theta_1 = np.arctan2(first_pair[valid, 1], first_pair[valid, 0])
    theta_h = np.arctan2(harmonic_pair[valid, 1], harmonic_pair[valid, 0])
    residual = (theta_h - harmonic * theta_1 + np.pi) % (2 * np.pi) - np.pi
    return theta_1, residual


def save_e1_sample_figure(config, results, save_dir):
    """Save one harmonic and phase comparison for the first configured seed and dimension."""
    seed, D = config.seeds[0], config.dimensions[0]
    if any((seed, D, pred) not in results for pred in ("v-pred", "x-pred")):
        return None
    harmonics, samples = _e1_sample_pairs(
        config, D, seed,
        results[seed, D, "v-pred"]["samples_features"],
        results[seed, D, "x-pred"]["samples_features"],
    )
    count = len(samples["Ground truth"])
    colors = {"Ground truth": "#237364", **{p: _prediction_style(p)["color"] for p in ("v-pred", "x-pred")}}
    multiple = len(harmonics) > 1
    fig = Figure(figsize=(14 if multiple else 7.2, 1.95 * len(harmonics) + 1.45), layout="constrained")
    fig.suptitle(f"Fourier samples (K={config.harmonics}, D={D}, seed {seed}, n={count})",
                 fontsize=14, weight="bold")
    sections = fig.subfigures(1, 2 if multiple else 1, squeeze=False, wspace=0.04)[0]
    circles = sections[0].subplots(len(harmonics), 3, sharex=True, sharey=True, squeeze=False)
    sections[0].suptitle("Harmonic projections", fontsize=12)
    sections[0].supxlabel("Cosine and sine coordinates in units of the true radius", fontsize=10)
    if multiple:
        phase_axes = sections[1].subplots(len(harmonics) - 1, 3, sharex=True, sharey=True, squeeze=False)
        sections[1].suptitle("Phase coupling   ·   wrapped residual θₕ − hθ₁", fontsize=12)
        sections[1].supxlabel("First-harmonic phase θ₁ (rad)   ·   omit pairs with either radius < 0.1", fontsize=10)
    angle = np.linspace(0, 2 * np.pi, 257)
    circle = np.stack((np.cos(angle), np.sin(angle)))
    for col, (name, pairs) in enumerate(samples.items()):
        dots = dict(s=6, color=colors[name], alpha=0.55, linewidths=0, zorder=2)
        circles[0, col].set_title(name, color=colors[name], fontsize=11)
        if multiple:
            phase_axes[0, col].set_title(name, color=colors[name], fontsize=11)
        for row, harmonic in enumerate(harmonics):
            pair = pairs[:, row]
            ax = circles[row, col]
            ax.plot(*circle, lw=1, color="0.22", zorder=1)
            ax.scatter(*pair.T, **dots)
            ax.set(aspect="equal", xlim=(-1.4, 1.4), ylim=(-1.4, 1.4), xticks=(-1, 0, 1), yticks=(-1, 0, 1))
            if col == 0:
                ax.set_ylabel(f"h = {harmonic}")
            outside = (np.abs(pair) > 1.4).any(axis=1).sum()
            if outside:
                ax.text(0.03, 0.96, f"{outside} outside", transform=ax.transAxes, va="top", fontsize=8,
                        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1))
            if row == 0:
                continue
            ax = phase_axes[row - 1, col]
            phase, residual = _e1_phase_residual(pairs[:, 0], pair, harmonic)
            ax.axhline(0, lw=1, color="0.22", zorder=1)
            ax.scatter(phase, residual, **dots)
            ticks = [-np.pi, 0, np.pi]
            ax.set(xticks=ticks, yticks=ticks, xticklabels=["−π", "0", "π"], yticklabels=["−π", "0", "π"],
                   xlim=(-np.pi, np.pi), ylim=(-np.pi, np.pi))
            if col == 0:
                ax.set_ylabel(f"h = {harmonic}\nresidual (rad)")
            ax.text(0.03, 0.96, f"{count - len(phase)} omitted", transform=ax.transAxes, va="top", fontsize=8,
                    bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1))
    path = Path(save_dir) / f"e1_samples_K_{config.harmonics}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        temp_path = Path(tmp) / path.name
        fig.savefig(temp_path, dpi=145)
        temp_path.replace(path)
    return path


def _select_e2_harmonics(K: int, latent_dim: int, grouping: str = "contiguous", max_rows: int = 4):
    """Select up to max_rows harmonics highlighting both within-group coupling and cross-group independence."""
    group_idx = fourier_group_indices(int(K), int(latent_dim), grouping).tolist()
    if latent_dim == 1 or latent_dim == K or K <= max_rows:
        harmonics = np.rint(np.linspace(1, K, min(K, max_rows))).astype(int).tolist()
    else:
        g0 = group_idx[0]
        same_group = [h for h in range(1, K + 1) if group_idx[h - 1] == g0]
        chosen = [1]
        if len(same_group) > 1:
            chosen.append(same_group[-1])
        other_groups = sorted({g for g in group_idx if g != g0})
        remaining_slots = max_rows - len(chosen)
        if remaining_slots > 0 and other_groups:
            if remaining_slots == 1:
                chosen.append(K)
            else:
                pick_idx = np.rint(np.linspace(0, len(other_groups) - 1, min(remaining_slots, len(other_groups)))).astype(int)
                picked_groups = list(dict.fromkeys(other_groups[i] for i in pick_idx))
                for i, g in enumerate(picked_groups):
                    members = [h for h in range(1, K + 1) if group_idx[h - 1] == g]
                    chosen.append(members[-1] if i == len(picked_groups) - 1 else members[0])
        harmonics = sorted(set(chosen))[:max_rows]
    groups = [int(group_idx[h - 1]) + 1 for h in harmonics]
    return np.asarray(harmonics, dtype=int), groups


def _e2_intrinsic_sample_pairs(config, D, seed, v_features, x_features):
    """Select matching generated E2 rows and ground truth across independent latent groups."""
    K = int(config.harmonics)
    d = int(config.fourier_latent_dim)
    grouping = str(config.fourier_grouping)
    if v_features.ndim != 2 or v_features.shape != x_features.shape or v_features.shape[1] != 2 * K:
        raise ValueError(f"Expected paired v-pred and x-pred samples with shape (N, {2 * K})")
    total = len(v_features)
    if not total:
        raise ValueError("No generated Fourier samples to plot")
    harmonics, groups = _select_e2_harmonics(K, d, grouping=grouping)
    count = min(total, 700)
    row_rng = make_generator(stream_seed(seed, "e2i_plot_rows", D, d))
    rows = torch.randperm(total, generator=row_rng)[:count]
    phase_rng = make_generator(stream_seed(seed, "e2i_plot_truth", D, d))
    scale = signal_scale(config, D)
    if d == 1:
        phases = 2 * torch.pi * torch.rand(count, dtype=torch.float64, generator=phase_rng)
        truth = fourier_features(phases, K) * scale
    else:
        phases = 2 * torch.pi * torch.rand((count, d), dtype=torch.float64, generator=phase_rng)
        truth = fourier_features(phases, K, latent_dim=d, grouping=grouping) * scale
    features = {
        "Ground truth": truth,
        "v-pred": v_features[rows],
        "x-pred": x_features[rows],
    }
    radius = scale / math.sqrt(K)
    pairs = {
        name: values.detach().cpu().reshape(count, K, 2)[:, harmonics - 1].double().numpy() / radius
        for name, values in features.items()
    }
    return harmonics, groups, pairs


def save_e2_intrinsic_sample_figure(config, results, save_dir, *, seed=None, D=None):
    """Save E2 intrinsic-dimension harmonic projection and phase coupling visualization."""
    seed = config.seeds[0] if seed is None else int(seed)
    D = config.dimensions[0] if D is None else int(D)
    if any((seed, D, pred) not in results for pred in ("v-pred", "x-pred")):
        return None
    harmonics, groups, samples = _e2_intrinsic_sample_pairs(
        config,
        D,
        seed,
        results[seed, D, "v-pred"]["samples_features"],
        results[seed, D, "x-pred"]["samples_features"],
    )
    K = int(config.harmonics)
    d = int(config.fourier_latent_dim)
    grouping = str(config.fourier_grouping)
    count = len(samples["Ground truth"])
    colors = {"Ground truth": "#237364", **{p: _prediction_style(p)["color"] for p in ("v-pred", "x-pred")}}
    multiple = len(harmonics) > 1
    fig = Figure(figsize=(14.4 if multiple else 7.2, 1.95 * len(harmonics) + 1.55), layout="constrained")
    fig.suptitle(
        f"E2 Fourier samples (d={d}, K={K}, D={D}, {grouping}, seed {seed}, n={count})",
        fontsize=14,
        weight="bold",
    )
    sections = fig.subfigures(1, 2 if multiple else 1, squeeze=False, wspace=0.04)[0]
    circles = sections[0].subplots(len(harmonics), 3, sharex=True, sharey=True, squeeze=False)
    sections[0].suptitle("Harmonic projections", fontsize=12)
    sections[0].supxlabel("Cosine and sine coordinates in units of the true radius", fontsize=10)
    if multiple:
        phase_axes = sections[1].subplots(len(harmonics) - 1, 3, sharex=True, sharey=True, squeeze=False)
        sections[1].suptitle("Phase coupling vs. h = 1   ·   wrapped residual θₕ − hθ₁", fontsize=12)
        sections[1].supxlabel("First-harmonic phase θ₁ (rad)   ·   omit pairs with either radius < 0.1", fontsize=10)
    angle = np.linspace(0, 2 * np.pi, 257)
    circle = np.stack((np.cos(angle), np.sin(angle)))
    base_group = groups[0]
    for col, (name, pairs) in enumerate(samples.items()):
        dots = dict(s=6, color=colors[name], alpha=0.55, linewidths=0, zorder=2)
        circles[0, col].set_title(name, color=colors[name], fontsize=11)
        if multiple:
            phase_axes[0, col].set_title(name, color=colors[name], fontsize=11)
        for row, (harmonic, grp) in enumerate(zip(harmonics, groups)):
            pair = pairs[:, row]
            ax = circles[row, col]
            ax.plot(*circle, lw=1, color="0.22", zorder=1)
            ax.scatter(*pair.T, **dots)
            ax.set(aspect="equal", xlim=(-1.4, 1.4), ylim=(-1.4, 1.4), xticks=(-1, 0, 1), yticks=(-1, 0, 1))
            if col == 0:
                ax.set_ylabel(f"h = {harmonic}" if d == 1 else f"h = {harmonic}\n(group {grp})")
            outside = int((np.abs(pair) > 1.4).any(axis=1).sum())
            if outside:
                ax.text(
                    0.03,
                    0.96,
                    f"{outside} outside",
                    transform=ax.transAxes,
                    va="top",
                    fontsize=8,
                    bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1),
                )
            if row == 0:
                continue
            ax = phase_axes[row - 1, col]
            phase, residual = _e1_phase_residual(pairs[:, 0], pair, harmonic)
            same_grp = grp == base_group
            if same_grp:
                ax.axhline(0, lw=1, color="0.22", zorder=1)
            else:
                ax.axhline(0, lw=0.8, ls="--", color="0.65", zorder=1)
            ax.scatter(phase, residual, **dots)
            ticks = [-np.pi, 0, np.pi]
            ax.set(
                xticks=ticks,
                yticks=ticks,
                xticklabels=["−π", "0", "π"],
                yticklabels=["−π", "0", "π"],
                xlim=(-np.pi, np.pi),
                ylim=(-np.pi, np.pi),
            )
            if col == 0:
                relation = "same grp" if same_grp else "indep. grp"
                ax.set_ylabel(f"h = {harmonic}\n({relation})")
            ax.text(
                0.03,
                0.96,
                f"{count - len(phase)} omitted",
                transform=ax.transAxes,
                va="top",
                fontsize=8,
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1),
            )
    path = Path(save_dir) / f"e2_samples_d_{d}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        temp_path = Path(tmp) / path.name
        fig.savefig(temp_path, dpi=145)
        temp_path.replace(path)
    return path


def generate_e2_intrinsic_sample_figures(
    results_root: Path | str,
    *,
    save_dir: Path | str | None = None,
    e1_source_dir: Path | str | None = None,
    seed: int | None = None,
):
    """Generate E2 intrinsic-dimension sample figures directly from saved result.pt files (cross-backend)."""
    from dataclasses import replace as dc_replace
    from .config import experiment_preset

    root = Path(results_root)
    out_dir = Path(save_dir) if save_dir is not None else root / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    figures = {}

    candidate_dirs = sorted(
        (p for p in root.glob("d_*") if p.is_dir() and p.name[2:].isdigit()),
        key=lambda p: int(p.name[2:]),
    )
    inferred_K = None
    for variant_dir in candidate_dirs:
        d_val = int(variant_dir.name[2:])
        result_files = sorted(
            p for p in variant_dir.rglob("result.pt") if "milestones" not in p.parts
        )
        if not result_files:
            continue
        chosen_file = None
        if seed is not None:
            for rf in result_files:
                if f"seed_{int(seed)}" in rf.parts:
                    chosen_file = rf
                    break
        if chosen_file is None:
            chosen_file = result_files[0]
        payload = torch.load(chosen_file, map_location="cpu", weights_only=False)
        try:
            settings = payload["settings"]
            D = int(payload["D"])
            s = int(payload["seed"])
            K = int(settings["harmonics"])
            inferred_K = K
            grouping = str(settings.get("fourier_grouping", "contiguous"))
            cfg = dc_replace(
                experiment_preset("e2_intrinsic_dim"),
                harmonics=K,
                fourier_latent_dim=d_val,
                fourier_grouping=grouping,
                dimensions=(D,),
                seeds=(s,),
                signal_normalization=str(settings.get("signal_normalization", "unit_average_variance")),
                device="cpu",
            )
            results = {(s, D, pred): rec for pred, rec in payload["records"].items()}
            path = save_e2_intrinsic_sample_figure(cfg, results, out_dir, seed=s, D=D)
            if path is not None:
                figures[d_val] = path
        finally:
            del payload

    # If d=1 was reused read-only from E1 (no local d_1 folder), pull it from e1_source_dir when available.
    if 1 not in figures:
        K_lookup = inferred_K or 64
        e1_dir = Path(e1_source_dir) if e1_source_dir is not None else root.parent / "e1_fourier" / f"K_{K_lookup}"
        if e1_dir.is_dir():
            result_files = sorted(
                p for p in e1_dir.rglob("result.pt") if "milestones" not in p.parts
            )
            chosen_file = None
            if seed is not None:
                for rf in result_files:
                    if f"seed_{int(seed)}" in rf.parts:
                        chosen_file = rf
                        break
            if chosen_file is None and result_files:
                chosen_file = result_files[0]
            if chosen_file is not None:
                payload = torch.load(chosen_file, map_location="cpu", weights_only=False)
                try:
                    settings = payload["settings"]
                    D = int(payload["D"])
                    s = int(payload["seed"])
                    K = int(settings["harmonics"])
                    cfg = dc_replace(
                        experiment_preset("e2_intrinsic_dim"),
                        harmonics=K,
                        fourier_latent_dim=1,
                        fourier_grouping="contiguous",
                        dimensions=(D,),
                        seeds=(s,),
                        signal_normalization=str(settings.get("signal_normalization", "unit_average_variance")),
                        device="cpu",
                    )
                    results = {(s, D, pred): rec for pred, rec in payload["records"].items()}
                    path = save_e2_intrinsic_sample_figure(cfg, results, out_dir, seed=s, D=D)
                    if path is not None:
                        figures[1] = path
                finally:
                    del payload

    return dict(sorted(figures.items()))


def plot_e1_summary(summary_df, per_t_df=None, save_dir=None, *, D=512, hidden_dim=256):
    """Plot E1 sample, denoising, residual, and weight-spectrum metrics vs harmonic count K."""
    if summary_df.empty:
        return None
    df = summary_df.copy()
    _ensure_normalized_ortho_energy(df, D)
    panels = [
        dict(col="sliced_W1_features_mean", title="Sliced W1 (features) vs. K", ylabel="Sliced W1", yscale="log"),
        dict(col="heldout_velocity_mse_mean", title="Held-out velocity MSE vs. K", ylabel="Velocity MSE", yscale="log"),
        dict(col="converted_x_nmse_mean", title="Converted x-space NMSE vs. K", ylabel="x-space NMSE", yscale="log"),
        dict(
            col="gen_normalized_orthogonal_residual_energy_mean",
            title="Normalized orthogonal residual energy vs. K",
            ylabel=r"$\mathbb{E}\|(I - PP^\top)\hat x\|^2 / D$",
            yscale="log",
        ),
        dict(col="in_subspace_mse_mean", title="In-subspace MSE (denoising) vs. K", ylabel="In-subspace MSE", yscale="log"),
        dict(
            col="gen_orthogonal_residual_energy_mean",
            title="Orthogonal residual energy (raw) vs. K",
            ylabel=r"$\mathbb{E}\|(I - PP^\top)\hat x\|^2$",
            yscale="log",
        ),
        dict(
            col="effective_rank_mean",
            title="Effective output rank vs. K",
            ylabel="Effective rank",
            ref_fn=lambda K: min(D, hidden_dim),
            ref_label=f"bottleneck h={hidden_dim}",
        ),
        dict(
            col="in_subspace_weight_energy_frac_mean",
            title="In-subspace weight energy fraction vs. K",
            ylabel=r"$\|P^\top W_{out}\|_F^2 / \|W_{out}\|_F^2$",
            ylim=(-0.03, 1.05),
            ref_fn=lambda K: min(1.0, (2.0 * K) / D),
            ref_label="isotropic (2K/D)",
        ),
    ]
    save_path = Path(save_dir) / "e1_harmonic_scaling.png" if save_dir is not None else None
    fig = _plot_scaling_grid(
        df,
        "K",
        "Harmonics K",
        panels,
        save_path=save_path,
        vline=dict(x=hidden_dim / 2.0, label=f"2K = h = {hidden_dim}"),
    )

    if per_t_df is not None and not per_t_df.empty and "K" in per_t_df.columns:
        ks = sorted(per_t_df["K"].unique())
        show_ks = ks if len(ks) <= 4 else [ks[0], ks[len(ks) // 2], ks[-1]]
        fig2, axes2 = plt.subplots(1, len(show_ks), figsize=(4.5 * len(show_ks), 3.4), squeeze=False, layout="constrained")
        for ax, k in zip(axes2[0], show_ks):
            sub = per_t_df[per_t_df["K"] == k]
            grouped = sub.groupby(["prediction", "t"], as_index=False)[["converted_x_nmse", "theoretical_x_nmse_bound"]].mean()
            for pred, g in grouped.groupby("prediction"):
                g = g.sort_values("t")
                ax.plot(g["t"], g["converted_x_nmse"], marker="o", label=pred)
                ax.plot(g["t"], g["theoretical_x_nmse_bound"], linestyle="--", alpha=0.7, label=f"{pred} rank-h bound")
            ax.set(yscale="log", xlabel="t", ylabel="x-space NMSE", title=f"K={k} (2K={2*k})")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7)
        if save_dir is not None:
            fig2.savefig(Path(save_dir) / "e1_per_timestep_nmse.png", dpi=140, bbox_inches="tight")
        plt.show()
        plt.close(fig2)
    return fig


def _include_zero_in_ylim(ax):
    lo, hi = ax.get_ylim()
    span = max(hi - lo, 1e-6)
    ax.set_ylim(min(lo, -0.05 * span), max(hi, 0.05 * span))


def plot_e2_intrinsic_summary(
    summary_df,
    paired_gaps_df=None,
    per_t_df=None,
    save_dir=None,
    *,
    D=512,
    harmonics=64,
    hidden_dim=256,
):
    """Plot Velocity MSE, Clean NMSE, paired (v - x) gaps, scaling diagnostics, and per-t NMSE vs d."""
    if summary_df is None or summary_df.empty or "d" not in summary_df.columns:
        return None
    df = summary_df.copy()
    _ensure_normalized_ortho_energy(df, D)
    d_ticks = sorted(df["d"].unique())
    preds = _ordered_predictions(df["prediction"].unique())

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), layout="constrained")
    top_specs = [
        (axes[0, 0], "heldout_velocity_mse_mean", "Held-out Velocity MSE vs. intrinsic dim d", "Held-out Velocity MSE"),
        (axes[0, 1], "converted_x_nmse_mean", "Clean-data x-space NMSE vs. intrinsic dim d", "Clean-data x-space NMSE"),
    ]
    for ax, col, title, ylabel in top_specs:
        std_col = col.replace("_mean", "_std")
        y_vals = []
        for idx_p, pred in enumerate(preds):
            ordered = df[df["prediction"] == pred].sort_values("d")
            if ordered.empty or col not in ordered.columns:
                continue
            y_vals.append(ordered[col])
            yerr = ordered[std_col] if (std_col in ordered.columns and ordered[std_col].notna().any()) else None
            _plot_log_series(ax, ordered["d"], ordered[col], yerr=yerr, pred=pred, fallback_idx=idx_p)
        _set_log_dimension_ticks(ax, d_ticks)
        if y_vals and any((s > 0).any() for s in y_vals):
            ax.set_yscale("log")
        ax.set(xlabel="Intrinsic dimension d", ylabel=ylabel, title=title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5)

    gap_specs = [
        (
            axes[1, 0],
            "heldout_velocity_mse_v_minus_x_mean",
            "Paired Velocity MSE gap (positive = x-pred advantage)",
            r"$\mathrm{MSE}_v - \mathrm{MSE}_x$",
        ),
        (
            axes[1, 1],
            "converted_x_nmse_v_minus_x_mean",
            "Paired Clean-data NMSE gap (positive = x-pred advantage)",
            r"$\mathrm{NMSE}_v - \mathrm{NMSE}_x$",
        ),
    ]
    for ax, col, title, ylabel in gap_specs:
        std_col = col.replace("_mean", "_std")
        if paired_gaps_df is not None and not paired_gaps_df.empty and col in paired_gaps_df.columns:
            ordered = paired_gaps_df.sort_values("d")
            yerr = (
                np.nan_to_num(ordered[std_col].to_numpy(dtype=np.float64), nan=0.0)
                if std_col in ordered.columns
                else None
            )
            if yerr is not None and np.all(yerr == 0.0):
                yerr = None
            ax.errorbar(
                ordered["d"],
                ordered[col],
                yerr=yerr,
                color="#9467bd",
                marker="D",
                markersize=5.5,
                linewidth=1.9,
                capsize=3.0,
                elinewidth=1.0,
                label="Paired gap (v − x)",
            )
            ax.axhline(0.0, color="0.35", linestyle="--", linewidth=1.2, label="Parity (v = x)")
            _include_zero_in_ylim(ax)
        else:
            ax.text(0.5, 0.5, "Paired x-pred and v-pred needed", transform=ax.transAxes, ha="center", va="center", color="0.45")
        _set_log_dimension_ticks(ax, d_ticks)
        ax.set(xlabel="Intrinsic dimension d", ylabel=ylabel, title=title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5)

    fig.suptitle(
        f"E2 Intrinsic Dimension Sweep · K={harmonics}, r={2 * harmonics}, D={D}, h={hidden_dim}",
        fontsize=12.5,
    )
    _save_and_show(fig, Path(save_dir) / "e2_intrinsic_primary_gaps.png" if save_dir is not None else None, dpi=180)

    panels = [
        dict(col="sliced_W1_features_mean", title="Sliced W1 (features) vs. d", ylabel="Sliced W1", yscale="log"),
        dict(col="heldout_velocity_mse_mean", title="Held-out velocity MSE vs. d", ylabel="Velocity MSE", yscale="log"),
        dict(col="converted_x_nmse_mean", title="Converted x-space NMSE vs. d", ylabel="x-space NMSE", yscale="log"),
        dict(
            col="gen_normalized_orthogonal_residual_energy_mean",
            title="Normalized orthogonal residual energy vs. d",
            ylabel=r"$\mathbb{E}\|(I - PP^\top)\hat x\|^2 / D$",
            yscale="log",
        ),
        dict(col="in_subspace_mse_mean", title="In-subspace MSE (denoising) vs. d", ylabel="In-subspace MSE", yscale="log"),
        dict(
            col="gen_orthogonal_residual_energy_mean",
            title="Orthogonal residual energy (raw) vs. d",
            ylabel=r"$\mathbb{E}\|(I - PP^\top)\hat x\|^2$",
            yscale="log",
        ),
        dict(
            col="effective_rank_mean",
            title="Effective output rank vs. d",
            ylabel="Effective rank",
            ref_fn=lambda _d: min(D, hidden_dim),
            ref_label=f"bottleneck h={hidden_dim}",
        ),
        dict(
            col="in_subspace_weight_energy_frac_mean",
            title="In-subspace weight energy fraction vs. d",
            ylabel=r"$\|P^\top W_{out}\|_F^2 / \|W_{out}\|_F^2$",
            ylim=(-0.03, 1.05),
            ref_fn=lambda _d: min(1.0, (2.0 * harmonics) / D),
            ref_label=f"isotropic ({2 * harmonics}/{D})",
        ),
    ]
    _plot_scaling_grid(
        df,
        "d",
        "Intrinsic dimension d",
        panels,
        save_path=Path(save_dir) / "e2_intrinsic_scaling.png" if save_dir is not None else None,
        exact_x_ticks=True,
    )

    if per_t_df is not None and not per_t_df.empty and "d" in per_t_df.columns:
        ds = sorted(per_t_df["d"].unique())
        show_ds = ds if len(ds) <= 4 else [ds[0], ds[len(ds) // 2], ds[-1]]
        fig2, axes2 = plt.subplots(
            1, len(show_ds), figsize=(4.5 * len(show_ds), 3.4), squeeze=False, sharex=True, sharey=True, layout="constrained"
        )
        for idx_a, (ax, d_val) in enumerate(zip(axes2[0], show_ds)):
            sub = per_t_df[per_t_df["d"] == d_val]
            grouped = sub.groupby(["prediction", "t"], as_index=False)[["converted_x_nmse", "theoretical_x_nmse_bound"]].mean()
            for idx_p, pred in enumerate(_ordered_predictions(grouped["prediction"].unique())):
                g = grouped[grouped["prediction"] == pred].sort_values("t")
                style = _prediction_style(pred, idx_p)
                ax.plot(g["t"], g["converted_x_nmse"], color=style["color"], marker=style["marker"], markersize=4.5, label=pred)
                ax.plot(
                    g["t"],
                    g["theoretical_x_nmse_bound"],
                    color=style["color"],
                    linestyle="--",
                    alpha=0.65,
                    label=f"{pred} rank-h bound",
                )
            ax.set(yscale="log", xlabel="t", title=f"d={int(d_val)} (K={harmonics}, r={2 * harmonics})")
            if idx_a == 0:
                ax.set_ylabel("x-space NMSE")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7)
        _save_and_show(
            fig2, Path(save_dir) / "e2_intrinsic_per_timestep_nmse.png" if save_dir is not None else None, dpi=140
        )
    return fig


def _ensure_normalized_ortho_energy(df, denom):
    scale = denom if isinstance(denom, pd.Series) else float(denom)
    if "gen_normalized_orthogonal_residual_energy_mean" not in df.columns and "gen_orthogonal_residual_energy_mean" in df.columns:
        df["gen_normalized_orthogonal_residual_energy_mean"] = df["gen_orthogonal_residual_energy_mean"] / scale
    if "gen_normalized_orthogonal_residual_energy_std" not in df.columns and "gen_orthogonal_residual_energy_std" in df.columns:
        df["gen_normalized_orthogonal_residual_energy_std"] = df["gen_orthogonal_residual_energy_std"] / scale


_E2_TICK_LABELS = {
    "none": "none",
    "identity": "identity",
    "learned_t": "learned_t",
    "target_optimal_t": "target_\noptimal_t",
}


def _plot_e2_per_timestep(per_t_df, save_dir=None, *, filename_prefix="e2"):
    modes = list(dict.fromkeys(per_t_df["skip_mode"]))
    grouped = per_t_df.groupby(["skip_mode", "prediction", "t"], as_index=False)["converted_x_nmse"].agg(
        mean="mean",
        std="std",
    )
    preds = _ordered_predictions(grouped["prediction"].unique())
    has_positive = (grouped["mean"] > 0).any()
    panel_w = min(4.4, 16.5 / max(len(modes), 1)) if len(modes) > 2 else 4.4
    fig, axes = plt.subplots(
        1,
        len(modes),
        figsize=(panel_w * len(modes), 3.6),
        squeeze=False,
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    for idx, (ax, mode) in enumerate(zip(axes[0], modes)):
        sub = grouped[grouped["skip_mode"] == mode]
        for idx_p, pred in enumerate(preds):
            curve = sub[sub["prediction"] == pred].sort_values("t")
            if curve.empty:
                continue
            _plot_log_series(
                ax,
                curve["t"],
                curve["mean"],
                yerr=curve["std"],
                pred=pred,
                fallback_idx=idx_p,
                log_y=has_positive,
                capsize=2.5,
                elinewidth=0.9,
                markersize=4.5,
            )
        ax.axhline(1.0, color="0.5", linestyle=":", linewidth=1.0, label="Trivial zero pred (NMSE = 1)")
        if has_positive:
            ax.set_yscale("log")
        ax.set(xlim=(0.0, 1.0), xlabel="Timestep t", title=f"skip_mode = {mode}")
        ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
        if idx == 0:
            ax.set_ylabel("Clean x-space NMSE")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5)
    fig.suptitle("E2 Residual Ablation · Clean x-space NMSE vs. timestep", fontsize=12)
    save_path = Path(save_dir) / f"{filename_prefix}_per_timestep_nmse.png" if save_dir is not None else None
    _save_and_show(fig, save_path, dpi=180)
    return fig


def plot_e2_summary(
    summary_df,
    per_t_df=None,
    save_dir=None,
    *,
    D=512,
    hidden_dim=256,
    d_lin=2,
    filename_prefix="e2",
):
    """Plot E2 residual ablation metrics across skip_mode variants and per-timestep NMSE."""
    if summary_df is None or summary_df.empty or "skip_mode" not in summary_df.columns:
        return None
    df = summary_df.copy()
    if "D" in df.columns and (df["D"] == D).any():
        df = df[df["D"] == D].copy()
    active_D = int(df["D"].iloc[0]) if "D" in df.columns else int(D)
    _ensure_normalized_ortho_energy(df, active_D)

    modes = list(dict.fromkeys(df["skip_mode"]))
    x_map = {mode: idx for idx, mode in enumerate(modes)}
    preds = _ordered_predictions(df["prediction"].unique())
    panels = [
        dict(col="sliced_W1_2d_mean", title="Sliced W1 (2D) vs. skip", ylabel="Sliced W1 (2D)", yscale="log", baseline="real_vs_real_W1_mean", baseline_label="Real vs. real"),
        dict(col="off_plane_RMS_mean", title="Off-subspace RMS vs. skip", ylabel="Off-subspace RMS", yscale="log", hline=math.sqrt(active_D), hline_label=r"Signal norm ($\sqrt{D}$)"),
        dict(col="heldout_velocity_mse_mean", title="Held-out velocity MSE vs. skip", ylabel="Velocity MSE", yscale="log"),
        dict(col="converted_x_nmse_mean", title="Converted x-space NMSE vs. skip", ylabel="x-space NMSE", yscale="log"),
        dict(col="in_subspace_mse_mean", title="In-subspace MSE (denoising)", ylabel="In-subspace MSE", yscale="log"),
        dict(
            col="gen_normalized_orthogonal_residual_energy_mean",
            title="Norm. orthogonal residual energy",
            ylabel=r"$\mathbb{E}\|(I - PP^\top)\hat x\|^2 / D$",
            yscale="log",
        ),
        dict(
            col="effective_rank_mean",
            title="Effective output rank (W_out)",
            ylabel="Effective rank",
            hline=float(min(active_D, hidden_dim)),
            hline_label=f"bottleneck h={hidden_dim}",
        ),
        dict(
            col="in_subspace_weight_energy_frac_mean",
            title="In-subspace weight energy frac.",
            ylabel=r"$\|P^\top W_{out}\|_F^2 / \|W_{out}\|_F^2$",
            ylim=(-0.03, 1.05),
            hline=min(1.0, d_lin / float(active_D)),
            hline_label=f"isotropic ({d_lin}/{active_D})",
        ),
    ]
    available = [p for p in panels if p["col"] in df.columns]
    if not available:
        return None
    ncols = min(4, len(available))
    nrows = math.ceil(len(available) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.5 * nrows), squeeze=False, layout="constrained")
    flat_axes = axes.ravel()
    tick_labels = [_E2_TICK_LABELS.get(mode, mode) for mode in modes]
    for ax, panel in zip(flat_axes, available):
        col = panel["col"]
        std_col = col.replace("_mean", "_std")
        is_log = panel.get("yscale") == "log"
        y_values = []
        for idx_p, pred in enumerate(preds):
            sub = df[df["prediction"] == pred].copy()
            if sub.empty:
                continue
            sub["_x"] = sub["skip_mode"].map(x_map)
            sub = sub.sort_values("_x")
            y = sub[col]
            y_values.append(y)
            yerr = sub[std_col] if (std_col in sub.columns and sub[std_col].notna().any()) else None
            _plot_log_series(ax, sub["_x"], y, yerr=yerr, pred=pred, fallback_idx=idx_p, log_y=is_log, markersize=5.5, linewidth=1.7)
        if "baseline" in panel and panel["baseline"] in df.columns:
            base_val = float(df[panel["baseline"]].mean())
            ax.axhline(base_val, color="0.3", linestyle="-.", linewidth=1.2, label=panel["baseline_label"])
        if "hline" in panel:
            ax.axhline(panel["hline"], color="0.4", linestyle=":", linewidth=1.2, label=panel["hline_label"])
        ax.set_xticks(range(len(modes)))
        ax.set_xticklabels(tick_labels)
        if len(modes) > 2:
            ax.tick_params(axis="x", labelsize=8.5)
        ax.set_xlim(-0.4 if len(modes) > 1 else -0.5, len(modes) - 0.6 if len(modes) > 1 else 0.5)
        ax.set(xlabel="Skip mode", ylabel=panel["ylabel"], title=panel["title"])
        if is_log and any((s > 0).any() for s in y_values):
            ax.set_yscale("log")
        if "ylim" in panel:
            ax.set_ylim(*panel["ylim"])
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5)
    for unused in flat_axes[len(available):]:
        unused.remove()
    fig.suptitle(f"E2 Residual Ablation · D = {active_D}", fontsize=12)
    _save_and_show(fig, Path(save_dir) / f"{filename_prefix}_skip_comparison.png" if save_dir is not None else None, dpi=180)

    if per_t_df is not None and not per_t_df.empty and "skip_mode" in per_t_df.columns:
        sub_t = per_t_df[per_t_df["D"] == active_D] if "D" in per_t_df.columns and (per_t_df["D"] == active_D).any() else per_t_df
        _plot_e2_per_timestep(sub_t, save_dir=save_dir, filename_prefix=filename_prefix)
    return fig


def plot_e2_skip_coefficients(
    per_t_df,
    save_dir=None,
    *,
    D=512,
    denominator_eps=0.05,
    filename="e2_learned_skip_coeffs.png",
):
    """Compare learned c(t) against theoretical ideal perpendicular skip weights across targets."""
    if per_t_df is None or per_t_df.empty or "skip_mode" not in per_t_df.columns or "skip_coeff" not in per_t_df.columns:
        return None
    df = per_t_df.copy()
    if "D" in df.columns and (df["D"] == D).any():
        df = df[df["D"] == D].copy()
    active_D = int(df["D"].iloc[0]) if "D" in df.columns else int(D)
    preds = _ordered_predictions(df["prediction"].unique())
    t_vals = df["t"].to_numpy(dtype=np.float64)
    t_grid = np.linspace(min(0.05, float(t_vals.min())), max(0.95, float(t_vals.max())), 181)

    ideal_titles = {
        "x-pred": r"x-pred (ideal $c^*(t) = 0$)",
        "v-pred": r"v-pred (ideal $c^*(t) = -1/(1-t)$)",
        "eps-pred": r"eps-pred (ideal $c^*(t) = +1/(1-t)$)",
    }
    fig, axes = plt.subplots(
        1,
        len(preds),
        figsize=(4.4 * len(preds), 3.6),
        squeeze=False,
        sharex=True,
        layout="constrained",
    )
    for idx, (ax, pred) in enumerate(zip(axes[0], preds)):
        style = _prediction_style(pred, idx)
        sub = df[df["prediction"] == pred]
        sign = TARGET_OPTIMAL_SKIP_SIGNS.get(pred)
        if sign is not None:
            ideal_curve = sign / np.maximum(1.0 - t_grid, denominator_eps)
            ax.plot(t_grid, ideal_curve, color="0.2", linestyle="--", linewidth=1.6, label=r"Ideal $c^*(t)$")
        ax.axhline(1.0, color="0.55", linestyle=":", linewidth=1.1, label=r"Identity ($c = 1$)")

        learned = sub[(sub["skip_mode"] == "learned_t") & sub["skip_coeff"].notna()]
        if not learned.empty:
            agg = learned.groupby("t", as_index=False)["skip_coeff"].agg(mean="mean", std="std").sort_values("t")
            yerr = np.nan_to_num(agg["std"].to_numpy(dtype=np.float64), nan=0.0)
            has_err = np.any(yerr > 0.0)
            if has_err:
                ax.errorbar(
                    agg["t"],
                    agg["mean"],
                    yerr=yerr,
                    color=style["color"],
                    marker=style["marker"],
                    linewidth=1.8,
                    markersize=4.5,
                    capsize=2.5,
                    label=r"Learned $c_\phi(t)$",
                )
            else:
                ax.plot(
                    agg["t"],
                    agg["mean"],
                    color=style["color"],
                    marker=style["marker"],
                    linewidth=1.8,
                    markersize=4.5,
                    label=r"Learned $c_\phi(t)$",
                )

        fixed = sub[(sub["skip_mode"] == "target_optimal_t") & sub["skip_coeff"].notna()]
        if not fixed.empty:
            agg_fixed = fixed.groupby("t", as_index=False)["skip_coeff"].mean().sort_values("t")
            ax.plot(
                agg_fixed["t"],
                agg_fixed["skip_coeff"],
                linestyle="none",
                marker="o",
                mfc="none",
                mec="black",
                markersize=6.0,
                label="target_optimal_t",
            )

        ax.set(xlim=(0.0, 1.0), xlabel="Timestep t", title=ideal_titles.get(pred, pred))
        ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
        if idx == 0:
            ax.set_ylabel(r"Skip coefficient $c(t)$")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5)

    fig.suptitle(f"E2 Time-Dependent Skip Coefficient c(t) · D = {active_D}", fontsize=12)
    _save_and_show(fig, Path(save_dir) / filename if save_dir is not None else None, dpi=180)
    return fig


def plot_e2_samples(outputs, configs, *, seed=None, D=None, save_dir=None, view="target", filename_prefix="e2"):
    """Plot 2D projected samples across E2 skip modes and prediction targets."""
    if view not in ("target", "all"):
        raise ValueError("view must be 'target' or 'all'")
    modes = list(configs.keys())
    if not modes:
        return None
    first_cfg = configs[modes[0]]
    apply_config(first_cfg)
    target_seed = first_cfg.seeds[0] if seed is None else seed
    target_D = first_cfg.dimensions[-1] if D is None else D
    pred_types = tuple(_ordered_predictions(first_cfg.prediction_types))
    sample_key = projected_samples_key(first_cfg.distribution)
    true = _reference_data(first_cfg, D=target_D)[:, :2]
    lower, upper = _spiral_bounds(true)

    fig, axes = plt.subplots(
        len(modes),
        1 + len(pred_types),
        squeeze=False,
        sharex="row",
        sharey="row",
        figsize=(3.1 * (1 + len(pred_types)), 2.85 * len(modes)),
        layout="constrained",
    )
    for row, mode in enumerate(modes):
        _scatter_spiral_panel(axes[row, 0], true, color="#f5a623", lower=lower, upper=upper, view=view)
        axes[row, 0].set_ylabel(f"skip = {mode}", fontsize=10.5)
        mode_results = outputs.get(mode, {}).get("results", {})
        for col, pred in enumerate(pred_types, 1):
            record = mode_results.get((target_seed, target_D, pred))
            if record:
                samples = record[sample_key].numpy()[:, :2]
                _scatter_spiral_panel(
                    axes[row, col], samples, color="#1f77b4", lower=lower, upper=upper, view=view, show_outside=True
                )
            else:
                axes[row, col].set_aspect("equal", adjustable="box")
                axes[row, col].text(
                    0.5, 0.5, "pending / partial", transform=axes[row, col].transAxes,
                    ha="center", va="center", color="gray",
                )
        if view == "target":
            axes[row, 0].set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]))
    for ax, label in zip(axes[0], ["Ground truth", *pred_types]):
        ax.set_title(label, fontsize=11)
    fig.suptitle(f"E2 Generated samples · D = {target_D}, seed {target_seed}", fontsize=12)
    _save_and_show(fig, Path(save_dir) / f"{filename_prefix}_samples_comparison.png" if save_dir is not None else None, dpi=180)
    return fig


def plot_convergence_milestones(milestones_df, save_dir=None):
    """Plot milestone progression (e.g. 5k, 10k, 20k, 40k) for convergence verification."""
    if milestones_df.empty:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), layout="constrained")
    for ax, (col, label) in zip(axes, (("heldout_velocity_mse", "Held-out velocity MSE"), ("converted_x_nmse", "Converted x-space NMSE"))):
        if col not in milestones_df.columns:
            continue
        grouped = milestones_df.groupby(["prediction", "steps"], as_index=False)[col].mean()
        for pred, g in grouped.groupby("prediction"):
            g = g.sort_values("steps")
            ax.plot(g["steps"], g[col], marker="o", label=pred)
        ax.set(yscale="log", xlabel="Optimizer updates", ylabel=label, title=f"Convergence · {label}")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "convergence_milestones.png", dpi=140, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    return fig


def resample_and_plot(
    model_file,
    prediction,
    *,
    sample_seed,
    num_samples,
    num_steps,
    device="cpu",
):
    """Reload a saved model, draw fresh Heun samples, save artifacts, and plot leading 2D coords."""
    model_file = Path(model_file)
    if not model_file.is_file():
        print(f"Choose a completed model file or run training first. Looking for {model_file}")
        return None
    draws = resample_saved(
        model_file,
        prediction,
        seed=sample_seed,
        num_samples=num_samples,
        num_steps=num_steps,
        device=device,
    )
    folder = (
        model_file.parent
        / "resampling"
        / prediction
        / f"seed_{sample_seed}_n{num_samples}_steps{num_steps}"
    )
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(dict(**draws, seed=sample_seed, prediction=prediction, num_steps=num_steps), folder / "samples.pt")
    key = "samples_features" if "samples_features" in draws else "samples_2d"
    points = draws[key][:, :2]
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.scatter(points[:, 0], points[:, 1], s=3, alpha=0.6)
    ax.set(title=f"Fresh samples · {prediction}", aspect="equal")
    fig.tight_layout()
    fig.savefig(folder / "samples.png", dpi=140)
    plt.show()
    plt.close(fig)
    print(folder)
    return folder, draws


def _extract_ci_or_std(df: pd.DataFrame, mean_col: str):
    """Prefer 95% CI half-width when finite across >= 2 seeds, else fall back to std."""
    ci_col = mean_col.replace("_mean", "_ci95_half")
    std_col = mean_col.replace("_mean", "_std")
    for col, label in ((ci_col, "mean ± 95% CI"), (std_col, "mean ± std")):
        if col in df.columns:
            arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            if np.isfinite(arr).any():
                return np.nan_to_num(arr, nan=0.0), label
    return None, "mean"


def _set_exact_numeric_ticks(ax, values, *, log_x: bool = True, fmt=None):
    ticks = sorted({float(v) for v in values if pd.notna(v)})
    if log_x:
        ax.set_xscale("log")
    if ticks:
        ax.set_xticks(ticks)
        if fmt is None:
            labels = [str(int(v)) if float(v).is_integer() else f"{v:g}" for v in ticks]
        else:
            labels = [fmt(v) for v in ticks]
        ax.set_xticklabels(labels)
    ax.xaxis.set_minor_formatter(NullFormatter())


def _plot_e3_metric_grid(
    summary_df: pd.DataFrame,
    *,
    x_col: str,
    x_label: str,
    facet_col: str,
    facet_label_fn,
    row_specs: list[dict],
    title: str,
    save_path: Path | None = None,
    D: int = 512,
    r_fn=None,
):
    """Plot rows=metrics x cols=facets with x-pred vs v-pred across x_col."""
    if summary_df is None or summary_df.empty or facet_col not in summary_df.columns or x_col not in summary_df.columns:
        return None
    available_rows = [spec for spec in row_specs if spec["col"] in summary_df.columns]
    if not available_rows:
        return None
    facets = sorted(summary_df[facet_col].dropna().unique())
    if not facets:
        return None
    preds = _ordered_predictions(summary_df["prediction"].unique())
    nrows, ncols = len(available_rows), len(facets)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(3.9 * ncols, 3.0 * nrows), squeeze=False, sharex=True, layout="constrained"
    )
    err_note = "mean"
    xs_all = sorted(summary_df[x_col].dropna().unique())

    for col_idx, fval in enumerate(facets):
        sub = summary_df[summary_df[facet_col] == fval]
        for row_idx, spec in enumerate(available_rows):
            ax = axes[row_idx, col_idx]
            mcol = spec["col"]
            is_log = spec.get("yscale") == "log"
            y_vals = []
            for idx_p, pred in enumerate(preds):
                ordered = sub[(sub["prediction"] == pred) & sub[mcol].notna()].sort_values(x_col)
                if ordered.empty:
                    continue
                y = pd.to_numeric(ordered[mcol], errors="coerce")
                yerr, note = _extract_ci_or_std(ordered, mcol)
                if note != "mean":
                    err_note = note
                y_vals.append(y)
                _plot_log_series(
                    ax,
                    ordered[x_col],
                    y,
                    yerr=yerr,
                    pred=pred,
                    fallback_idx=idx_p,
                    log_y=is_log,
                    markersize=4.5,
                    linewidth=1.7,
                )
            if not y_vals:
                ax.text(0.5, 0.5, "N/A", transform=ax.transAxes, ha="center", va="center", color="0.45")
            if "hline" in spec:
                ax.axhline(spec["hline"], color="0.45", linestyle=":", linewidth=1.1, label=spec.get("hline_label"))
            if "ref_fn" in spec:
                ref_ys = [spec["ref_fn"](x, fval) for x in xs_all]
                ax.plot(xs_all, ref_ys, color="0.4", linestyle=":", linewidth=1.2, label=spec.get("ref_label"))
            if r_fn is not None and x_col == "h":
                r_val = r_fn(fval)
                if xs_all and min(xs_all) <= r_val <= max(xs_all):
                    ax.axvline(r_val, color="0.35", linestyle="--", linewidth=1.0, label=f"h = r ({int(r_val)})")
                if xs_all and min(xs_all) <= D <= max(xs_all) and D != r_val:
                    ax.axvline(D, color="0.65", linestyle="-.", linewidth=1.0, label=f"h = D ({D})")
            _set_exact_numeric_ticks(ax, xs_all, log_x=True)
            if is_log and y_vals and any((s > 0).any() for s in y_vals):
                ax.set_yscale("log")
            if "ylim" in spec:
                ax.set_ylim(*spec["ylim"])
            if row_idx == 0:
                ax.set_title(facet_label_fn(fval), fontsize=10.5)
            if col_idx == 0:
                ax.set_ylabel(spec["ylabel"], fontsize=9.5)
            if row_idx == nrows - 1:
                ax.set_xlabel(x_label, fontsize=9.5)
            ax.grid(alpha=0.25)
            if row_idx == 0 and col_idx == ncols - 1 or ("ref_fn" in spec and col_idx == ncols - 1) or (r_fn is not None and row_idx == 0):
                handles, labels = ax.get_legend_handles_labels()
                if handles:
                    ax.legend(fontsize=7.2, loc="best")
    fig.suptitle(f"{title} ({err_note})", fontsize=12)
    _save_and_show(fig, save_path, dpi=180)
    return fig


def plot_e3_paired_gaps(
    paired_gaps_df: pd.DataFrame,
    *,
    x_col: str,
    x_label: str,
    series_col: str,
    series_label_fn,
    title: str,
    save_path: Path | None = None,
):
    """Plot paired (v-MSE - x-MSE) and (v-NMSE - x-NMSE) gaps with 95% CIs across x_col."""
    if paired_gaps_df is None or paired_gaps_df.empty or x_col not in paired_gaps_df.columns:
        return None
    specs = [
        ("heldout_velocity_mse_v_minus_x_mean", "Velocity MSE gap (v − x)", r"$\mathrm{MSE}_v - \mathrm{MSE}_x$ (positive = x-pred better)"),
        ("converted_x_nmse_v_minus_x_mean", "Clean-data NMSE gap (v − x)", r"$\mathrm{NMSE}_v - \mathrm{NMSE}_x$ (positive = x-pred better)"),
    ]
    available = [(col, ttl, ylab) for col, ttl, ylab in specs if col in paired_gaps_df.columns]
    if not available:
        return None
    series_vals = sorted(paired_gaps_df[series_col].dropna().unique())
    palette = ("#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728", "#8c564b")
    markers = ("o", "s", "^", "D", "v", "P")
    fig, axes = plt.subplots(1, len(available), figsize=(5.8 * len(available), 4.3), squeeze=False, layout="constrained")
    err_note = "mean"
    xs_all = sorted(paired_gaps_df[x_col].dropna().unique())

    for ax, (col, sub_title, ylabel) in zip(axes[0], available):
        for idx, sval in enumerate(series_vals):
            ordered = paired_gaps_df[(paired_gaps_df[series_col] == sval) & paired_gaps_df[col].notna()].sort_values(x_col)
            if ordered.empty:
                continue
            yerr, note = _extract_ci_or_std(ordered, col)
            if note != "mean":
                err_note = note
            ax.errorbar(
                ordered[x_col],
                ordered[col],
                yerr=yerr,
                color=palette[idx % len(palette)],
                marker=markers[idx % len(markers)],
                markersize=5.0,
                linewidth=1.8,
                capsize=3.0,
                elinewidth=1.0,
                label=series_label_fn(sval),
            )
        ax.axhline(0.0, color="0.3", linestyle="--", linewidth=1.2, label="Parity (v = x)")
        _include_zero_in_ylim(ax)
        _set_exact_numeric_ticks(ax, xs_all, log_x=True)
        ax.set(xlabel=x_label, ylabel=ylabel, title=sub_title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(f"{title} ({err_note})", fontsize=12)
    _save_and_show(fig, save_path, dpi=180)
    return fig


def plot_e3_interaction_penalties(
    interaction_df: pd.DataFrame,
    *,
    factor_col: str,
    title: str,
    save_path: Path | None = None,
):
    """Plot complexity penalties G(h) = L(high, h) - L(low, h) for x-pred and v-pred vs. width h."""
    if interaction_df is None or interaction_df.empty or "h" not in interaction_df.columns:
        return None
    specs = [
        ("heldout_velocity_mse_penalty_mean", "Velocity MSE penalty G(h)", r"$\Delta \mathrm{MSE} = \mathcal{L}(\mathrm{high}, h) - \mathcal{L}(\mathrm{low}, h)$"),
        ("converted_x_nmse_penalty_mean", "Clean-data NMSE penalty G(h)", r"$\Delta \mathrm{NMSE} = \mathcal{L}(\mathrm{high}, h) - \mathcal{L}(\mathrm{low}, h)$"),
    ]
    available = [(c, t, y) for c, t, y in specs if c in interaction_df.columns]
    if not available:
        return None
    preds = _ordered_predictions(interaction_df["prediction"].unique())
    xs_all = sorted(interaction_df["h"].dropna().unique())
    lo_val = interaction_df[f"{factor_col}_low"].iloc[0] if f"{factor_col}_low" in interaction_df.columns else "low"
    hi_val = interaction_df[f"{factor_col}_high"].iloc[0] if f"{factor_col}_high" in interaction_df.columns else "high"
    err_note = "mean"

    fig, axes = plt.subplots(1, len(available), figsize=(5.8 * len(available), 4.2), squeeze=False, layout="constrained")
    for ax, (col, sub_title, ylabel) in zip(axes[0], available):
        for idx_p, pred in enumerate(preds):
            ordered = interaction_df[(interaction_df["prediction"] == pred) & interaction_df[col].notna()].sort_values("h")
            if ordered.empty:
                continue
            yerr, note = _extract_ci_or_std(ordered, col)
            if note != "mean":
                err_note = note
            _plot_log_series(ax, ordered["h"], ordered[col], yerr=yerr, pred=pred, fallback_idx=idx_p, log_y=False)
        ax.axhline(0.0, color="0.35", linestyle="--", linewidth=1.1, label="Zero penalty")
        _include_zero_in_ylim(ax)
        _set_exact_numeric_ticks(ax, xs_all, log_x=True)
        ax.set(xlabel="Network width h", ylabel=ylabel, title=f"{sub_title} ({factor_col}: {hi_val} − {lo_val})")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5)
    fig.suptitle(f"{title} ({err_note})", fontsize=12)
    _save_and_show(fig, save_path, dpi=180)
    return fig


def _annotate_heatmap(ax, matrix: np.ndarray, *, norm, cmap, fmt: str):
    cmap_obj = plt.get_cmap(cmap).with_extremes(bad="#efefef")
    masked = np.ma.masked_invalid(matrix)
    im = ax.imshow(masked, aspect="auto", cmap=cmap_obj, norm=norm)
    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            val = matrix[r, c]
            if np.isfinite(val):
                rgba = cmap_obj(norm(val))
                lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                txt_color = "white" if lum < 0.48 else "black"
                ax.text(c, r, format(val, fmt), ha="center", va="center", color=txt_color, fontsize=8.5)
            else:
                ax.text(c, r, "—", ha="center", va="center", color="0.45", fontsize=8.5)
    return im


def plot_e3_heatmaps(
    paired_gaps_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    *,
    row_col: str,
    col_col: str,
    row_label: str,
    col_label: str,
    title: str,
    save_path: Path | None = None,
):
    """Plot 2x2 heatmaps over (row_col, col_col): x-pred MSE, v-pred MSE, v-x MSE gap, v-x NMSE gap."""
    if summary_df is None or summary_df.empty or row_col not in summary_df.columns or col_col not in summary_df.columns:
        return None
    row_vals = sorted(summary_df[row_col].dropna().unique())
    col_vals = sorted(summary_df[col_col].dropna().unique())
    if not row_vals or not col_vals:
        return None

    def _pivot_grid(df, val_col):
        if df is None or df.empty or val_col not in df.columns:
            return np.full((len(row_vals), len(col_vals)), np.nan, dtype=np.float64)
        piv = df.pivot_table(index=row_col, columns=col_col, values=val_col, aggfunc="mean")
        piv = piv.reindex(index=row_vals, columns=col_vals)
        return piv.to_numpy(dtype=np.float64)

    x_sub = summary_df[summary_df["prediction"] == "x-pred"]
    v_sub = summary_df[summary_df["prediction"] == "v-pred"]
    grid_x = _pivot_grid(x_sub, "heldout_velocity_mse_mean")
    grid_v = _pivot_grid(v_sub, "heldout_velocity_mse_mean")
    grid_v_gap = _pivot_grid(paired_gaps_df, "heldout_velocity_mse_v_minus_x_mean")
    grid_nmse_gap = _pivot_grid(paired_gaps_df, "converted_x_nmse_v_minus_x_mean")

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.2), layout="constrained")
    pos_vals = np.concatenate([grid_x[np.isfinite(grid_x)], grid_v[np.isfinite(grid_v)]])
    if pos_vals.size and (pos_vals > 0).all() and pos_vals.min() < pos_vals.max():
        mse_norm = LogNorm(vmin=float(pos_vals.min()), vmax=float(pos_vals.max()))
    else:
        lo = float(np.nanmin(pos_vals)) if pos_vals.size else 0.0
        hi = float(np.nanmax(pos_vals)) if pos_vals.size else 1.0
        mse_norm = plt.Normalize(vmin=lo, vmax=max(hi, lo + 1e-6))

    panels = [
        (axes[0, 0], grid_x, mse_norm, "viridis", ".3f", "x-pred Velocity MSE"),
        (axes[0, 1], grid_v, mse_norm, "viridis", ".3f", "v-pred Velocity MSE"),
    ]
    for ax, grid, gap_title in (
        (axes[1, 0], grid_v_gap, "Paired Velocity MSE Gap (v − x; + = x-pred better)"),
        (axes[1, 1], grid_nmse_gap, "Paired Clean NMSE Gap (v − x; + = x-pred better)"),
    ):
        finite = grid[np.isfinite(grid)]
        max_abs = max(float(np.max(np.abs(finite))) if finite.size else 1.0, 1e-6)
        gap_norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)
        panels.append((ax, grid, gap_norm, "RdBu", "+.3f", gap_title))

    r_labels = [str(int(v)) if float(v).is_integer() else f"{v:g}" for v in row_vals]
    c_labels = [str(int(v)) if float(v).is_integer() else f"{v:g}" for v in col_vals]
    for ax, mat, norm, cmap, fmt, sub_title in panels:
        im = _annotate_heatmap(ax, mat, norm=norm, cmap=cmap, fmt=fmt)
        ax.set_xticks(range(len(col_vals)))
        ax.set_xticklabels(c_labels)
        ax.set_yticks(range(len(row_vals)))
        ax.set_yticklabels(r_labels)
        ax.set(xlabel=col_label, ylabel=row_label, title=sub_title)
        fig.colorbar(im, ax=ax, shrink=0.88)

    fig.suptitle(title, fontsize=12.5)
    _save_and_show(fig, save_path, dpi=180)
    return fig


def plot_e3_singular_spectra(
    sv_df: pd.DataFrame,
    *,
    series_col: str,
    series_label_fn,
    title: str,
    r_fn=None,
    save_path: Path | None = None,
):
    """Plot log-scale output weight singular value spectra across widths h and targets."""
    if sv_df is None or sv_df.empty or series_col not in sv_df.columns or "h" not in sv_df.columns:
        return None
    series_vals = sorted(sv_df[series_col].dropna().unique())
    widths = sorted(sv_df["h"].dropna().unique())
    if not series_vals or not widths:
        return None
    preds = _ordered_predictions(sv_df["prediction"].unique())
    palette = ("#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b")
    styles = {"x-pred": "-", "v-pred": "--", "eps-pred": ":"}

    fig, axes = plt.subplots(
        1, len(series_vals), figsize=(4.2 * len(series_vals), 3.8), squeeze=False, sharey=True, layout="constrained"
    )
    for col_idx, (ax, sval) in enumerate(zip(axes[0], series_vals)):
        sub = sv_df[sv_df[series_col] == sval]
        grouped = sub.groupby(["h", "prediction", "index"], as_index=False)["singular_value"].mean()
        has_pos = (grouped["singular_value"] > 0).any()
        for w_idx, h in enumerate(widths):
            for pred in preds:
                curve = grouped[(grouped["h"] == h) & (grouped["prediction"] == pred)].sort_values("index")
                if curve.empty:
                    continue
                ax.plot(
                    curve["index"] + 1,
                    curve["singular_value"],
                    color=palette[w_idx % len(palette)],
                    linestyle=styles.get(pred, "-"),
                    linewidth=1.4,
                    alpha=0.9,
                    label=f"h={int(h)} · {pred}",
                )
        if r_fn is not None:
            r_val = r_fn(sval)
            ax.axvline(r_val, color="0.35", linestyle=":", linewidth=1.1, label=f"r = {int(r_val)}")
        if has_pos:
            ax.set_yscale("log")
        ax.set(xlabel="Singular value index", title=series_label_fn(sval))
        if col_idx == 0:
            ax.set_ylabel(r"Singular value $\sigma_i(W_{\mathrm{out}})$")
        ax.grid(alpha=0.25)
        if col_idx == len(series_vals) - 1:
            ax.legend(fontsize=6.8, ncol=1, loc="best")
    fig.suptitle(title, fontsize=12)
    _save_and_show(fig, save_path, dpi=180)
    return fig


def plot_e3_convergence(
    histories_df: pd.DataFrame,
    milestones_df: pd.DataFrame,
    *,
    condition_fn,
    title: str,
    save_path: Path | None = None,
):
    """Plot validation velocity MSE histories and milestone clean-data NMSE across conditions."""
    has_hist = histories_df is not None and not histories_df.empty and (histories_df["kind"] == "val").any()
    has_ms = milestones_df is not None and not milestones_df.empty and "converted_x_nmse" in milestones_df.columns
    if not has_hist and not has_ms:
        return None

    source_df = histories_df[histories_df["kind"] == "val"].copy() if has_hist else milestones_df.copy()
    source_df["_cond"] = condition_fn(source_df)
    conditions = list(dict.fromkeys(source_df["_cond"]))
    if not conditions:
        return None
    preds = _ordered_predictions(source_df["prediction"].unique())
    nrows = (1 if has_hist else 0) + (1 if has_ms else 0)
    ncols = len(conditions)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(3.6 * ncols, 3.1 * nrows), squeeze=False, layout="constrained"
    )
    ms_copy = milestones_df.copy() if has_ms else pd.DataFrame()
    if has_ms:
        ms_copy["_cond"] = condition_fn(ms_copy)

    for col_idx, cond in enumerate(conditions):
        row_cursor = 0
        if has_hist:
            ax = axes[row_cursor, col_idx]
            sub = source_df[source_df["_cond"] == cond]
            agg = sub.groupby(["prediction", "step"], as_index=False)["loss"].mean()
            for idx_p, pred in enumerate(preds):
                curve = agg[agg["prediction"] == pred].sort_values("step")
                if not curve.empty:
                    style = _prediction_style(pred, idx_p)
                    ax.plot(curve["step"], curve["loss"], color=style["color"], linewidth=1.6, label=pred)
            if (agg["loss"] > 0).any():
                ax.set_yscale("log")
            ax.set(title=str(cond), xlabel="Optimizer step")
            if col_idx == 0:
                ax.set_ylabel("Validation velocity MSE")
            ax.grid(alpha=0.25)
            if col_idx == ncols - 1:
                ax.legend(fontsize=7.5)
            row_cursor += 1
        if has_ms:
            ax = axes[row_cursor, col_idx]
            sub_m = ms_copy[ms_copy["_cond"] == cond]
            agg_m = sub_m.groupby(["prediction", "steps"], as_index=False)["converted_x_nmse"].mean()
            for idx_p, pred in enumerate(preds):
                curve = agg_m[agg_m["prediction"] == pred].sort_values("steps")
                if not curve.empty:
                    style = _prediction_style(pred, idx_p)
                    ax.plot(curve["steps"], curve["converted_x_nmse"], color=style["color"], marker=style["marker"], markersize=4.5, linewidth=1.6, label=pred)
            if not agg_m.empty and (agg_m["converted_x_nmse"] > 0).any():
                ax.set_yscale("log")
            ax.set(xlabel="Milestone step")
            if not has_hist:
                ax.set_title(str(cond))
            if col_idx == 0:
                ax.set_ylabel("Clean x-space NMSE")
            ax.grid(alpha=0.25)
            if not has_hist and col_idx == ncols - 1:
                ax.legend(fontsize=7.5)
    fig.suptitle(title, fontsize=12)
    _save_and_show(fig, save_path, dpi=180)
    return fig


def plot_e3a_summary(output: dict, save_dir: Path | str | None = None):
    """Generate all E3A (linear rank r=2K vs. network width h) figures."""
    summary_df = output.get("summary")
    paired_df = output.get("paired_gaps")
    inter_df = output.get("interaction_penalties")
    sv_df = output.get("singular_values")
    hist_df = output.get("histories")
    ms_df = output.get("milestones")
    fig_dir = Path(save_dir) if save_dir is not None else None
    if summary_df is None or summary_df.empty:
        return {}
    D = int(summary_df["D"].iloc[0]) if "D" in summary_df.columns else 512

    figs = {}
    figs["velocity_and_nmse"] = _plot_e3_metric_grid(
        summary_df,
        x_col="h",
        x_label="Network width h",
        facet_col="K",
        facet_label_fn=lambda k: f"K = {int(k)} (r = {2 * int(k)})",
        row_specs=[
            dict(col="heldout_velocity_mse_mean", ylabel="Held-out Velocity MSE", yscale="log"),
            dict(col="converted_x_nmse_mean", ylabel="Clean-data NMSE", yscale="log", hline=1.0, hline_label="NMSE = 1"),
        ],
        title=f"E3A · Velocity MSE & Clean NMSE vs. width h (D = {D}, d = 1)",
        save_path=(fig_dir / "e3a_velocity_and_nmse_vs_width.png") if fig_dir else None,
        D=D,
        r_fn=lambda k: 2 * int(k),
    )
    figs["prediction_gaps"] = plot_e3_paired_gaps(
        paired_df,
        x_col="h",
        x_label="Network width h",
        series_col="K",
        series_label_fn=lambda k: f"K={int(k)} (r={2 * int(k)})",
        title=f"E3A · Paired Prediction Gap vs. width h (D = {D}, d = 1)",
        save_path=(fig_dir / "e3a_prediction_gap_vs_width.png") if fig_dir else None,
    )
    figs["interaction_penalty"] = plot_e3_interaction_penalties(
        inter_df,
        factor_col="K",
        title="E3A · High-rank penalty G_r(h) vs. width h",
        save_path=(fig_dir / "e3a_interaction_penalty.png") if fig_dir else None,
    )
    figs["heatmaps"] = plot_e3_heatmaps(
        paired_df,
        summary_df,
        row_col="linear_dim",
        col_col="h",
        row_label="Linear rank r = 2K",
        col_label="Network width h",
        title=f"E3A · Performance & Gap Heatmaps over (r, h) (D = {D}, d = 1)",
        save_path=(fig_dir / "e3a_heatmaps_r_h.png") if fig_dir else None,
    )
    figs["capacity_diagnostics"] = _plot_e3_metric_grid(
        summary_df,
        x_col="h",
        x_label="Network width h",
        facet_col="K",
        facet_label_fn=lambda k: f"K = {int(k)} (r = {2 * int(k)})",
        row_specs=[
            dict(col="gen_normalized_orthogonal_residual_energy_mean", ylabel=r"Norm. ortho energy $/D$", yscale="log"),
            dict(col="fourier_nearest_manifold_nmse_mean", ylabel="Nearest-manifold NMSE", yscale="log"),
            dict(
                col="effective_rank_mean",
                ylabel="Effective rank",
                ref_fn=lambda h, _k: min(D, float(h)),
                ref_label=f"min(D={D}, h)",
            ),
            dict(
                col="in_subspace_weight_energy_frac_mean",
                ylabel="In-subspace weight frac",
                ylim=(-0.03, 1.05),
                ref_fn=lambda _h, k: min(1.0, (2.0 * float(k)) / D),
                ref_label="isotropic r/D",
            ),
        ],
        title=f"E3A · Orthogonal Residual, Nearest-Manifold NMSE & Spectral Capacity (D = {D})",
        save_path=(fig_dir / "e3a_capacity_diagnostics.png") if fig_dir else None,
        D=D,
        r_fn=lambda k: 2 * int(k),
    )
    figs["fourier_diagnostics"] = _plot_e3_metric_grid(
        summary_df,
        x_col="h",
        x_label="Network width h",
        facet_col="K",
        facet_label_fn=lambda k: f"K = {int(k)} (r = {2 * int(k)})",
        row_specs=[
            dict(col="sliced_W1_features_mean", ylabel="Sliced W1 (features)", yscale="log"),
            dict(col="fourier_radial_mae_mean", ylabel="Fourier radial MAE", yscale="log"),
            dict(col="fourier_phase_consistency_mean", ylabel="Phase consistency", ylim=(-0.1, 1.08), hline=1.0, hline_label="Perfect (1.0)"),
            dict(col="fourier_valid_phase_fraction_mean", ylabel="Phase coverage", ylim=(-0.03, 1.05)),
        ],
        title=f"E3A · Fourier Geometry Diagnostics vs. width h (D = {D})",
        save_path=(fig_dir / "e3a_fourier_diagnostics.png") if fig_dir else None,
        D=D,
    )
    figs["singular_spectra"] = plot_e3_singular_spectra(
        sv_df,
        series_col="K",
        series_label_fn=lambda k: f"K = {int(k)} (r = {2 * int(k)})",
        title=f"E3A · Output Weight Singular Value Spectrum (D = {D})",
        r_fn=lambda k: 2 * int(k),
        save_path=(fig_dir / "e3a_singular_value_spectra.png") if fig_dir else None,
    )
    figs["convergence"] = plot_e3_convergence(
        hist_df,
        ms_df,
        condition_fn=lambda df: df.apply(lambda row: f"K={int(row['K'])}, h={int(row['h'])}", axis=1),
        title="E3A · Convergence Curves across (K, h)",
        save_path=(fig_dir / "e3a_convergence_curves.png") if fig_dir else None,
    )
    return figs


def plot_e3b_summary(output: dict, save_dir: Path | str | None = None):
    """Generate all E3B (intrinsic dimension d vs. network width h) figures."""
    summary_df = output.get("summary")
    paired_df = output.get("paired_gaps")
    inter_df = output.get("interaction_penalties")
    sv_df = output.get("singular_values")
    hist_df = output.get("histories")
    ms_df = output.get("milestones")
    fig_dir = Path(save_dir) if save_dir is not None else None
    if summary_df is None or summary_df.empty:
        return {}
    D = int(summary_df["D"].iloc[0]) if "D" in summary_df.columns else 512
    K = int(summary_df["K"].iloc[0]) if "K" in summary_df.columns else 64

    figs = {}
    figs["velocity_and_nmse"] = _plot_e3_metric_grid(
        summary_df,
        x_col="h",
        x_label="Network width h",
        facet_col="d",
        facet_label_fn=lambda d: f"d = {int(d)} (K = {K}, r = {2 * K})",
        row_specs=[
            dict(col="heldout_velocity_mse_mean", ylabel="Held-out Velocity MSE", yscale="log"),
            dict(col="converted_x_nmse_mean", ylabel="Clean-data NMSE", yscale="log", hline=1.0, hline_label="NMSE = 1"),
        ],
        title=f"E3B · Velocity MSE & Clean NMSE vs. width h (D = {D}, K = {K}, r = {2 * K})",
        save_path=(fig_dir / "e3b_velocity_and_nmse_vs_width.png") if fig_dir else None,
        D=D,
        r_fn=lambda _d: 2 * K,
    )
    figs["prediction_gaps"] = plot_e3_paired_gaps(
        paired_df,
        x_col="h",
        x_label="Network width h",
        series_col="d",
        series_label_fn=lambda d: f"d = {int(d)}",
        title=f"E3B · Paired Prediction Gap vs. width h (D = {D}, K = {K}, r = {2 * K})",
        save_path=(fig_dir / "e3b_prediction_gap_vs_width.png") if fig_dir else None,
    )
    figs["interaction_penalty"] = plot_e3_interaction_penalties(
        inter_df,
        factor_col="d",
        title="E3B · Intrinsic-dimension penalty G_d(h) vs. width h",
        save_path=(fig_dir / "e3b_interaction_penalty.png") if fig_dir else None,
    )
    figs["heatmaps"] = plot_e3_heatmaps(
        paired_df,
        summary_df,
        row_col="d",
        col_col="h",
        row_label="Intrinsic dimension d",
        col_label="Network width h",
        title=f"E3B · Performance & Gap Heatmaps over (d, h) (D = {D}, K = {K}, r = {2 * K})",
        save_path=(fig_dir / "e3b_heatmaps_d_h.png") if fig_dir else None,
    )
    figs["capacity_diagnostics"] = _plot_e3_metric_grid(
        summary_df,
        x_col="h",
        x_label="Network width h",
        facet_col="d",
        facet_label_fn=lambda d: f"d = {int(d)}",
        row_specs=[
            dict(col="gen_normalized_orthogonal_residual_energy_mean", ylabel=r"Norm. ortho energy $/D$", yscale="log"),
            dict(col="fourier_nearest_manifold_nmse_mean", ylabel="Nearest-manifold NMSE", yscale="log"),
            dict(
                col="effective_rank_mean",
                ylabel="Effective rank",
                ref_fn=lambda h, _d: min(D, float(h)),
                ref_label=f"min(D={D}, h)",
            ),
            dict(
                col="in_subspace_weight_energy_frac_mean",
                ylabel="In-subspace weight frac",
                ylim=(-0.03, 1.05),
                ref_fn=lambda _h, _d: min(1.0, (2.0 * K) / D),
                ref_label=f"isotropic ({2 * K}/{D})",
            ),
        ],
        title=f"E3B · Orthogonal Residual, Nearest-Manifold NMSE & Spectral Capacity (D = {D}, K = {K})",
        save_path=(fig_dir / "e3b_capacity_diagnostics.png") if fig_dir else None,
        D=D,
        r_fn=lambda _d: 2 * K,
    )
    figs["fourier_diagnostics"] = _plot_e3_metric_grid(
        summary_df,
        x_col="h",
        x_label="Network width h",
        facet_col="d",
        facet_label_fn=lambda d: f"d = {int(d)}",
        row_specs=[
            dict(col="sliced_W1_features_mean", ylabel="Sliced W1 (features)", yscale="log"),
            dict(col="fourier_radial_mae_mean", ylabel="Fourier radial MAE", yscale="log"),
            dict(col="fourier_phase_consistency_mean", ylabel="Phase consistency", ylim=(-0.1, 1.08), hline=1.0, hline_label="Perfect (1.0)"),
            dict(col="fourier_valid_phase_fraction_mean", ylabel="Phase coverage", ylim=(-0.03, 1.05)),
        ],
        title=f"E3B · Fourier Geometry Diagnostics vs. width h (D = {D}, K = {K})",
        save_path=(fig_dir / "e3b_fourier_diagnostics.png") if fig_dir else None,
        D=D,
    )
    figs["singular_spectra"] = plot_e3_singular_spectra(
        sv_df,
        series_col="d",
        series_label_fn=lambda d: f"d = {int(d)}",
        title=f"E3B · Output Weight Singular Value Spectrum (D = {D}, K = {K})",
        r_fn=lambda _d: 2 * K,
        save_path=(fig_dir / "e3b_singular_value_spectra.png") if fig_dir else None,
    )
    figs["convergence"] = plot_e3_convergence(
        hist_df,
        ms_df,
        condition_fn=lambda df: df.apply(lambda row: f"d={int(row['d'])}, h={int(row['h'])}", axis=1),
        title="E3B · Convergence Curves across (d, h)",
        save_path=(fig_dir / "e3b_convergence_curves.png") if fig_dir else None,
    )
    return figs


def _plot_e3c_overlap_panel(ax, df: pd.DataFrame, col: str, title: str, ylabel: str, *, log_y: bool = False):
    dims = sorted(df["D"].dropna().unique())
    palette = ("#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd")
    markers = ("o", "s", "^", "D")
    xs_all = sorted(df["D_over_h"].dropna().unique())
    for idx, D_val in enumerate(dims):
        sub = df[(df["D"] == D_val) & df[col].notna()].sort_values("D_over_h")
        if sub.empty:
            continue
        yerr, _ = _extract_ci_or_std(sub, col)
        ax.errorbar(
            sub["D_over_h"],
            sub[col],
            yerr=yerr,
            color=palette[idx % len(palette)],
            marker=markers[idx % len(markers)],
            markersize=5.0,
            linewidth=1.8,
            capsize=3.0,
            elinewidth=1.0,
            label=f"D = {int(D_val)}",
        )
    if log_y and (df[col].dropna() > 0).any():
        ax.set_yscale("log")
    else:
        ax.axhline(0.0, color="0.3", linestyle="--", linewidth=1.1)
        _include_zero_in_ylim(ax)
    _set_exact_numeric_ticks(ax, xs_all, log_x=True)
    ax.set(xlabel="Ambient-to-width ratio D / h", ylabel=ylabel, title=title)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)


def plot_e3c_summary(output: dict, *, fixed_energy_output: dict | None = None, save_dir: Path | str | None = None):
    """Generate E3C capacity-ratio (D/h) overlap plots and normalization control comparisons."""
    summary_df = output.get("summary")
    paired_df = output.get("paired_gaps")
    sv_df = output.get("singular_values")
    fig_dir = Path(save_dir) if save_dir is not None else None
    if summary_df is None or summary_df.empty:
        return {}
    K = int(summary_df["K"].iloc[0]) if "K" in summary_df.columns else 8

    figs = {}
    if paired_df is not None and not paired_df.empty:
        fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.2), layout="constrained")
        _plot_e3c_overlap_panel(
            axes[0, 0], paired_df, "heldout_velocity_mse_v_minus_x_mean",
            "Paired Velocity MSE gap (v − x) vs. D/h", r"$\mathrm{MSE}_v - \mathrm{MSE}_x$",
        )
        _plot_e3c_overlap_panel(
            axes[0, 1], paired_df, "converted_x_nmse_v_minus_x_mean",
            "Paired Clean-data NMSE gap (v − x) vs. D/h", r"$\mathrm{NMSE}_v - \mathrm{NMSE}_x$",
        )
        _plot_e3c_overlap_panel(
            axes[1, 0], paired_df, "heldout_velocity_mse_x_pred_mean",
            "x-pred Velocity MSE vs. D/h", "x-pred Velocity MSE", log_y=True,
        )
        _plot_e3c_overlap_panel(
            axes[1, 1], paired_df, "heldout_velocity_mse_v_pred_mean",
            "v-pred Velocity MSE vs. D/h", "v-pred Velocity MSE", log_y=True,
        )
        fig.suptitle(f"E3C · Capacity Ratio Scaling vs. D/h (K = {K}, r = {2 * K}, d = 1)", fontsize=12.5)
        _save_and_show(fig, (fig_dir / "e3c_ratio_scaling.png") if fig_dir else None, dpi=180)
        figs["ratio_scaling"] = fig

    figs["diagnostics"] = _plot_e3_metric_grid(
        summary_df,
        x_col="D_over_h",
        x_label="Capacity ratio D / h",
        facet_col="D",
        facet_label_fn=lambda d_val: f"D = {int(d_val)} (K = {K}, r = {2 * K})",
        row_specs=[
            dict(col="heldout_velocity_mse_mean", ylabel="Held-out Velocity MSE", yscale="log"),
            dict(col="converted_x_nmse_mean", ylabel="Clean-data NMSE", yscale="log"),
            dict(col="gen_normalized_orthogonal_residual_energy_mean", ylabel=r"Norm. ortho energy $/D$", yscale="log"),
            dict(col="fourier_nearest_manifold_nmse_mean", ylabel="Nearest-manifold NMSE", yscale="log"),
            dict(col="effective_rank_mean", ylabel="Effective rank"),
        ],
        title=f"E3C · Metrics vs. D/h across ambient dimensions (K = {K})",
        save_path=(fig_dir / "e3c_diagnostics_vs_ratio.png") if fig_dir else None,
    )
    figs["singular_spectra"] = plot_e3_singular_spectra(
        sv_df,
        series_col="D",
        series_label_fn=lambda d_val: f"D = {int(d_val)}",
        title=f"E3C · Output Weight Singular Value Spectrum (K = {K}, r = {2 * K})",
        r_fn=lambda _d: 2 * K,
        save_path=(fig_dir / "e3c_singular_value_spectra.png") if fig_dir else None,
    )

    if fixed_energy_output is not None and fixed_energy_output.get("paired_gaps") is not None and not fixed_energy_output["paired_gaps"].empty and paired_df is not None and not paired_df.empty:
        fe_gaps = fixed_energy_output["paired_gaps"]
        fig_c, axes_c = plt.subplots(2, 2, figsize=(11.4, 8.2), layout="constrained")
        _plot_e3c_overlap_panel(
            axes_c[0, 0], paired_df, "heldout_velocity_mse_v_minus_x_mean",
            "Unit Avg Variance (E||x||²=D) · Velocity Gap", r"$\mathrm{MSE}_v - \mathrm{MSE}_x$",
        )
        _plot_e3c_overlap_panel(
            axes_c[0, 1], fe_gaps, "heldout_velocity_mse_v_minus_x_mean",
            "Fixed Signal Energy (E||x||²=512) · Velocity Gap", r"$\mathrm{MSE}_v - \mathrm{MSE}_x$",
        )
        _plot_e3c_overlap_panel(
            axes_c[1, 0], paired_df, "converted_x_nmse_v_minus_x_mean",
            "Unit Avg Variance (E||x||²=D) · Clean NMSE Gap", r"$\mathrm{NMSE}_v - \mathrm{NMSE}_x$",
        )
        _plot_e3c_overlap_panel(
            axes_c[1, 1], fe_gaps, "converted_x_nmse_v_minus_x_mean",
            "Fixed Signal Energy (E||x||²=512) · Clean NMSE Gap", r"$\mathrm{NMSE}_v - \mathrm{NMSE}_x$",
        )
        fig_c.suptitle("E3C · Signal Normalization Control (Unit Variance vs. Fixed Energy = 512)", fontsize=12.5)
        _save_and_show(fig_c, (fig_dir / "e3c_normalization_comparison.png") if fig_dir else None, dpi=180)
        figs["normalization_comparison"] = fig_c
    return figs


def plot_e3_convergence_summary(output: dict, save_dir: Path | str | None = None):
    """Plot 20k -> 40k extended convergence curves across high-complexity E3 endpoints."""
    fig_dir = Path(save_dir) if save_dir is not None else None
    hist_df = output.get("histories")
    ms_df = output.get("milestones")
    return plot_e3_convergence(
        hist_df,
        ms_df,
        condition_fn=lambda df: df["condition"] if "condition" in df.columns else df.apply(lambda r: f"K={int(r['K'])}, d={int(r['d'])}, h={int(r['h'])}", axis=1),
        title="E3 · Extended 40k Convergence Verification (5k, 10k, 20k, 30k, 40k)",
        save_path=(fig_dir / "e3_convergence_40k.png") if fig_dir else None,
    )


def _plot_e4_sweep_comparison(
    bayes_sub: pd.DataFrame,
    model_sub: pd.DataFrame | None,
    *,
    x_col: str,
    x_label: str,
    title: str,
    save_path: Path | None = None,
    show: bool = True,
):
    """Plot Bayes optimum vs available E1-E3 models (MSE, NMSE, Excess MSE E_theta, Irreducible Share)."""
    if bayes_sub is None or bayes_sub.empty or x_col not in bayes_sub.columns:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), layout="constrained")
    xs_all = sorted(bayes_sub[x_col].dropna().unique())
    ordered_bayes = bayes_sub.sort_values(x_col)

    series_palette = (
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#17becf",
    )
    model_groups = []
    if model_sub is not None and not model_sub.empty:
        for (exp, h, pred), gdf in model_sub.groupby(["source_experiment", "h", "prediction"], sort=True):
            model_groups.append((f"{exp} h={int(h)} {pred}", gdf.sort_values(x_col)))

    # Panel (0,0): Velocity MSE + Bayes floor; (0,1): Clean NMSE + Bayes floor.
    top_specs = [
        (axes[0, 0], "bayes_velocity_mse_mean", "model_velocity_mse_mean", "Held-out Velocity MSE vs. Bayes Optimum", "Velocity MSE"),
        (axes[0, 1], "bayes_x_nmse_mean", "model_x_nmse_mean", "Clean-Data NMSE vs. Bayes Optimum", "Clean-data x-NMSE"),
    ]
    for ax, b_col, m_col, sub_ttl, ylab in top_specs:
        b_err, _ = _extract_ci_or_std(ordered_bayes, b_col)
        ax.errorbar(
            ordered_bayes[x_col],
            ordered_bayes[b_col],
            yerr=b_err,
            color="#111111",
            linestyle="--",
            marker="*",
            markersize=7.0,
            linewidth=2.1,
            capsize=3.0,
            zorder=10,
            label="Bayes optimum (irreducible floor)",
        )
        for idx, (label, gdf) in enumerate(model_groups):
            if m_col not in gdf.columns or gdf[m_col].isna().all():
                continue
            m_err, _ = _extract_ci_or_std(gdf, m_col)
            style = _prediction_style(label.split()[-1], idx)
            ax.errorbar(
                gdf[x_col],
                gdf[m_col],
                yerr=m_err,
                color=series_palette[idx % len(series_palette)],
                marker=style["marker"],
                markersize=4.5,
                linewidth=1.5,
                capsize=2.5,
                alpha=0.9,
                label=label,
            )
        if (ordered_bayes[b_col] > 0).any():
            ax.set_yscale("log")
        _set_exact_numeric_ticks(ax, xs_all, log_x=True)
        ax.set(xlabel=x_label, ylabel=ylab, title=sub_ttl)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.2, loc="best")

    # Panel (1,0): Excess velocity MSE E_theta = E[||v_theta - v_Bayes||^2] / D; (1,1): Bayes-explained share.
    bot_specs = [
        (axes[1, 0], "excess_velocity_mse_mean", r"Matched Excess Error $\mathcal{E}_\theta = \frac{1}{D}\mathbb{E}\|\hat v_\theta - \hat v_{\mathrm{Bayes}}\|^2$", r"Excess Velocity MSE $\mathcal{E}_\theta$", True),
        (axes[1, 1], "bayes_explained_fraction_mean", r"Bayes Share ($\mathrm{MSE}_{\mathrm{Bayes}} / \mathrm{MSE}_\theta$)", "Irreducible Fraction", False),
    ]
    for ax, col, sub_ttl, ylab, is_log in bot_specs:
        plotted = False
        for idx, (label, gdf) in enumerate(model_groups):
            if col not in gdf.columns or gdf[col].isna().all():
                continue
            yerr, _ = _extract_ci_or_std(gdf, col)
            style = _prediction_style(label.split()[-1], idx)
            ax.errorbar(
                gdf[x_col],
                gdf[col],
                yerr=yerr,
                color=series_palette[idx % len(series_palette)],
                marker=style["marker"],
                markersize=4.5,
                linewidth=1.6,
                capsize=2.5,
                label=label,
            )
            plotted = True
        if not plotted:
            ax.text(0.5, 0.5, "No matched local models found\n(run on host with E1/E2/E3 checkpoints)", transform=ax.transAxes, ha="center", va="center", color="0.45", fontsize=9)
        elif is_log and any((gdf[col].dropna() > 0).any() for _, gdf in model_groups if col in gdf.columns):
            ax.set_yscale("log")
        elif not is_log:
            ax.axhline(1.0, color="#111111", linestyle="--", linewidth=1.1, label="Bayes-limited (1.0)")
            ax.set_ylim(-0.05, 1.08)
        _set_exact_numeric_ticks(ax, xs_all, log_x=True)
        ax.set(xlabel=x_label, ylabel=ylab, title=sub_ttl)
        ax.grid(alpha=0.25)
        if plotted:
            ax.legend(fontsize=7.2, loc="best")

    fig.suptitle(title, fontsize=12.5)
    _save_and_show(fig, save_path, dpi=180, show=show)
    return fig


def plot_e4_per_timestep(
    bayes_per_t: pd.DataFrame,
    model_per_t: pd.DataFrame | None = None,
    *,
    save_path: Path | None = None,
    show: bool = True,
):
    """Plot timestep-wise Bayes velocity MSE and clean NMSE across E2 (d) and E1 (K) sweeps."""
    if bayes_per_t is None or bayes_per_t.empty:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), layout="constrained")
    palette = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#17becf")

    panels = [
        (axes[0, 0], bayes_per_t[bayes_per_t["in_e2"]], "d", "bayes_velocity_mse_mean", "E2 Sweep (K=64) · Bayes Velocity MSE(t)", "Velocity MSE", lambda v: f"d={int(v)}"),
        (axes[0, 1], bayes_per_t[bayes_per_t["in_e2"]], "d", "bayes_x_nmse_mean", "E2 Sweep (K=64) · Bayes Clean NMSE(t)", "Clean-data x-NMSE", lambda v: f"d={int(v)}"),
        (axes[1, 0], bayes_per_t[bayes_per_t["in_e1"]], "K", "bayes_velocity_mse_mean", "E1 Sweep (d=1) · Bayes Velocity MSE(t)", "Velocity MSE", lambda v: f"K={int(v)}"),
        (axes[1, 1], bayes_per_t[bayes_per_t["in_e1"]], "K", "bayes_x_nmse_mean", "E1 Sweep (d=1) · Bayes Clean NMSE(t)", "Clean-data x-NMSE", lambda v: f"K={int(v)}"),
    ]
    for ax, sub, col_var, m_col, ttl, ylab, lbl_fn in panels:
        if sub.empty:
            ax.text(0.5, 0.5, "N/A", transform=ax.transAxes, ha="center", va="center", color="0.45")
            ax.set(title=ttl, xlabel="t", ylabel=ylab)
            continue
        vals = sorted(sub[col_var].dropna().unique())
        show_vals = vals if len(vals) <= 5 else [vals[0], vals[len(vals) // 2], vals[-1]]
        for idx, val in enumerate(show_vals):
            ordered = sub[sub[col_var] == val].sort_values("t")
            ax.plot(
                ordered["t"],
                ordered[m_col],
                color=palette[idx % len(palette)],
                marker="o",
                markersize=4.5,
                linewidth=1.8,
                label=f"Bayes {lbl_fn(val)}",
            )
            if model_per_t is not None and not model_per_t.empty:
                ref_k = int(bayes_per_t[bayes_per_t["in_e2"]]["K"].iloc[0]) if not bayes_per_t[bayes_per_t["in_e2"]].empty else 64
                ref_d = int(bayes_per_t[bayes_per_t["in_e1"]]["d"].iloc[0]) if not bayes_per_t[bayes_per_t["in_e1"]].empty else 1
                m_filter = (
                    (model_per_t["d"] == val) & (model_per_t["K"] == ref_k)
                    if col_var == "d"
                    else (model_per_t["K"] == val) & (model_per_t["d"] == ref_d)
                )
                m_sub = model_per_t[m_filter]
                if not m_sub.empty:
                    m_x = m_sub[m_sub["prediction"] == "x-pred"].sort_values("t")
                    mod_col = m_col.replace("bayes_", "model_")
                    if not m_x.empty and mod_col in m_x.columns:
                        # Prefer narrowest/default h=256 if multiple widths exist.
                        if "h" in m_x.columns and (m_x["h"] == 256).any():
                            m_x = m_x[m_x["h"] == 256]
                        ax.plot(
                            m_x["t"],
                            m_x[mod_col],
                            color=palette[idx % len(palette)],
                            linestyle=":",
                            alpha=0.75,
                            linewidth=1.4,
                            label=f"x-pred {lbl_fn(val)}",
                        )
        if (sub[m_col] > 0).any():
            ax.set_yscale("log")
        ax.set(xlabel="Timestep t", ylabel=ylab, title=ttl)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.2, ncol=2)

    fig.suptitle("E4A · Timestep-wise Bayes-Optimal Denoising Bounds", fontsize=12.5)
    _save_and_show(fig, save_path, dpi=180, show=show)
    return fig


def plot_e4_grid_convergence(grid_conv_summary: pd.DataFrame, *, save_path: Path | None = None, show: bool = True):
    """Plot uniform grid convergence (2048/4096/8192 vs adaptive) across conditions and timesteps."""
    if grid_conv_summary is None or grid_conv_summary.empty:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), layout="constrained")
    palette = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd")

    # Left: random_t MSE across uniform grid sizes (plus adaptive star).
    rand_sub = grid_conv_summary[grid_conv_summary["scope"] == "random_t"]
    ax0 = axes[0]
    if not rand_sub.empty:
        keys = sorted({(int(r["K"]), int(r["d"])) for _, r in rand_sub.iterrows()})
        show_keys = keys if len(keys) <= 5 else [keys[0], keys[len(keys) // 2], keys[-1]]
        for idx, (k_val, d_val) in enumerate(show_keys):
            sub = rand_sub[(rand_sub["K"] == k_val) & (rand_sub["d"] == d_val)]
            unif = sub[sub["grid_label"] != "adaptive"].sort_values("grid_size")
            adap = sub[sub["grid_label"] == "adaptive"]
            col = palette[idx % len(palette)]
            if not unif.empty:
                ax0.plot(
                    unif["grid_size"],
                    unif["bayes_velocity_mse_mean"],
                    color=col,
                    marker="o",
                    linewidth=1.8,
                    label=f"K={k_val}, d={d_val}",
                )
            if not adap.empty and not unif.empty:
                ax0.axhline(
                    float(adap["bayes_velocity_mse_mean"].iloc[0]),
                    color=col,
                    linestyle="--",
                    alpha=0.65,
                    linewidth=1.2,
                )
        ax0.set_xscale("log")
        if (rand_sub["bayes_velocity_mse_mean"] > 0).any():
            ax0.set_yscale("log")
        ax0.set(xlabel="Uniform periodic grid resolution M", ylabel="Bayes Velocity MSE", title="Uniform Grid Convergence (dashed = adaptive limit)")
        ax0.grid(alpha=0.25)
        ax0.legend(fontsize=8)

    # Right: max relative discretization error vs t across grid sizes.
    ft_sub = grid_conv_summary[grid_conv_summary["scope"] == "fixed_t"]
    ax1 = axes[1]
    if not ft_sub.empty:
        worst_by_grid = ft_sub.groupby(["grid_label", "grid_size", "t"], as_index=False)["rel_diff_vs_adaptive_v_mse_mean"].max()
        for idx, (g_lbl, g_df) in enumerate(worst_by_grid.groupby("grid_label", sort=False)):
            ordered = g_df.sort_values("t")
            ax1.plot(
                ordered["t"],
                ordered["rel_diff_vs_adaptive_v_mse_mean"].clip(lower=1e-10),
                color=palette[idx % len(palette)],
                marker="s",
                markersize=4.0,
                linewidth=1.7,
                label=f"Uniform M={g_lbl}",
            )
        ax1.axhline(1e-3, color="0.4", linestyle=":", linewidth=1.2, label="0.1% tolerance")
        ax1.set_yscale("log")
        ax1.set(xlabel="Timestep t", ylabel="Max relative MSE error vs. adaptive", title="Discretization Error vs. SNR (worst across K, d)")
        ax1.grid(alpha=0.25)
        ax1.legend(fontsize=8)

    fig.suptitle("E4A · Numerical Quadrature Convergence Verification", fontsize=12)
    _save_and_show(fig, save_path, dpi=180, show=show)
    return fig


def plot_e4_excess_vs_width(model_summary: pd.DataFrame, *, save_path: Path | None = None, show: bool = True):
    """Plot E_theta = E[||v_theta - v_Bayes||^2]/D and total MSE vs network width h (Scenario A vs B)."""
    if model_summary is None or model_summary.empty or "h" not in model_summary.columns:
        return None
    if model_summary["h"].nunique() < 2:
        return None
    # Prefer E3B intrinsic-dimension sweep across widths, falling back to any multi-width sweep.
    multi_k_e3b = model_summary[
        model_summary["source_experiment"].isin(("e3b", "e2_intrinsic"))
    ] if "source_experiment" in model_summary.columns else model_summary
    if not multi_k_e3b.empty and multi_k_e3b["h"].nunique() >= 2:
        target_k = int(multi_k_e3b["K"].mode().iloc[0])
        e3b = multi_k_e3b[multi_k_e3b["K"] == target_k]
        facet_col = "d"
    else:
        target_k = int(model_summary["K"].mode().iloc[0])
        e3b = model_summary[model_summary["K"] == target_k]
        facet_col = "d" if e3b["d"].nunique() >= 2 else "K"
        if facet_col == "K":
            e3b = model_summary
    if e3b.empty or e3b["h"].nunique() < 2:
        return None
    facets = sorted(e3b[facet_col].dropna().unique())
    preds = _ordered_predictions(e3b["prediction"].unique())
    fig, axes = plt.subplots(2, len(facets), figsize=(4.2 * len(facets), 6.4), squeeze=False, sharex=True, layout="constrained")
    hs = sorted(e3b["h"].dropna().unique())
    for col_i, fval in enumerate(facets):
        sub = e3b[e3b[facet_col] == fval]
        ax_top, ax_bot = axes[0, col_i], axes[1, col_i]
        b_floor = float(sub["bayes_velocity_mse_mean"].mean())
        ax_top.axhline(b_floor, color="#111111", linestyle="--", linewidth=1.5, label="Bayes floor")
        for idx_p, pred in enumerate(preds):
            ordered = sub[sub["prediction"] == pred].sort_values("h")
            if ordered.empty:
                continue
            yerr_m, _ = _extract_ci_or_std(ordered, "model_velocity_mse_mean")
            _plot_log_series(ax_top, ordered["h"], ordered["model_velocity_mse_mean"], yerr=yerr_m, pred=pred, fallback_idx=idx_p)
            yerr_e, _ = _extract_ci_or_std(ordered, "excess_velocity_mse_mean")
            _plot_log_series(ax_bot, ordered["h"], ordered["excess_velocity_mse_mean"], yerr=yerr_e, pred=pred, fallback_idx=idx_p)
        ax_top.set_title(f"{facet_col}={int(fval)}")
        for ax in (ax_top, ax_bot):
            _set_exact_numeric_ticks(ax, hs, log_x=True)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7.5)
        if col_i == 0:
            ax_top.set_ylabel("Total Velocity MSE")
            ax_bot.set_ylabel(r"Excess MSE $\mathcal{E}_\theta$")
        ax_bot.set_xlabel("Network width h")
    fig.suptitle(r"E4A Scenario Test · Total Error & Excess Error $\mathcal{E}_\theta$ vs. Width h", fontsize=12)
    _save_and_show(fig, save_path, dpi=180, show=show)
    return fig


def plot_e4_bayes_summary(
    bayes_output: dict, comp_output: dict | None = None, save_dir: Path | str | None = None, *, show: bool = True
) -> dict:
    """Generate and save all E4A Bayes benchmark and model-comparison plots."""
    fig_dir = Path(save_dir) if save_dir is not None else Path(bayes_output["output_root"]) / "figures"
    bayes_sum = bayes_output.get("bayes_summary")
    bayes_pt = bayes_output.get("bayes_per_timestep_summary")
    grid_sum = bayes_output.get("bayes_grid_convergence_summary")
    model_sum = comp_output.get("model_comparison_summary") if comp_output else None
    model_pt = comp_output.get("model_comparison_per_t_summary") if comp_output else None

    figs = {}
    if bayes_sum is not None and not bayes_sum.empty:
        e2_b = bayes_sum[bayes_sum["in_e2"]]
        if not e2_b.empty:
            e2_k = int(e2_b["K"].iloc[0])
            e2_d = int(e2_b["D"].iloc[0])
            e2_n = int(e2_b["test_samples"].iloc[0]) if "test_samples" in e2_b.columns else None
            n_note = f", N = {e2_n}" if e2_n is not None else ""
            e2_m = model_sum[model_sum["K"] == e2_k] if (model_sum is not None and not model_sum.empty) else None
            figs["e2_vs_bayes"] = _plot_e4_sweep_comparison(
                e2_b,
                e2_m,
                x_col="d",
                x_label="Intrinsic dimension d",
                title=f"E4A Priority 1 · Intrinsic Dimension Scaling vs. Bayes Floor (K = {e2_k}, D = {e2_d}{n_note})",
                save_path=fig_dir / "e4a_e2_intrinsic_dim_vs_bayes.png",
                show=show,
            )
        e1_b = bayes_sum[bayes_sum["in_e1"]]
        if not e1_b.empty:
            e1_dim = int(e1_b["d"].iloc[0])
            e1_d = int(e1_b["D"].iloc[0])
            e1_n = int(e1_b["test_samples"].iloc[0]) if "test_samples" in e1_b.columns else None
            n_note = f", N = {e1_n}" if e1_n is not None else ""
            e1_m = model_sum[model_sum["d"] == e1_dim] if (model_sum is not None and not model_sum.empty) else None
            figs["e1_vs_bayes"] = _plot_e4_sweep_comparison(
                e1_b,
                e1_m,
                x_col="K",
                x_label="Fourier harmonics K (linear rank r = 2K)",
                title=f"E4A Priority 2 · Linear Rank Scaling vs. Bayes Floor (d = {e1_dim}, D = {e1_d}{n_note})",
                save_path=fig_dir / "e4a_e1_rank_vs_bayes.png",
                show=show,
            )
    figs["per_timestep"] = plot_e4_per_timestep(
        bayes_pt, model_pt, save_path=fig_dir / "e4a_per_timestep_bayes.png", show=show
    )
    figs["grid_convergence"] = plot_e4_grid_convergence(
        grid_sum, save_path=fig_dir / "e4a_grid_convergence.png", show=show
    )
    if model_sum is not None and not model_sum.empty:
        excess_fig = plot_e4_excess_vs_width(model_sum, save_path=fig_dir / "e4a_excess_vs_width.png", show=show)
        if excess_fig is not None:
            figs["excess_vs_width"] = excess_fig
    return figs
