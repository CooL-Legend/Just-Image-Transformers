"""Sample grids, loss curves, and E0/E1 standardized comparison plots."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd
import torch

from .checkpoints import load_artifact, prepare_output
from .config import SEED, TARGET_OPTIMAL_SKIP_SIGNS, apply_config, projected_samples_key
from .data import fourier_features, sample_underlying_data, signal_scale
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


def _save_and_show(fig, save_path, *, dpi=140):
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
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
