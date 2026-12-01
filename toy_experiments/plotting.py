"""Sample grids, loss curves, and E0/E1 standardized comparison plots."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch

from .checkpoints import load_artifact, prepare_output
from .config import SEED, apply_config, projected_samples_key
from .data import sample_underlying_data
from .sampling import resample_saved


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
        lower, upper = true.min(axis=0), true.max(axis=0)
        padding = 0.15 * (upper - lower).clip(min=1e-4)
        lower, upper = lower - padding, upper + padding
        axes[row, 0].scatter(true[:, 0], true[:, 1], s=3, color="#f5a623", alpha=0.65)
        axes[row, 0].set_ylabel(f"D={D}")
        for col, pred in enumerate(pred_types, 1):
            record = results.get((seed, D, pred))
            if record:
                samples = record[sample_key].numpy()[:, :2]
                axes[row, col].scatter(samples[:, 0], samples[:, 1], s=3, color="#1f77b4", alpha=0.6)
                if view == "target":
                    outside = ((samples < lower) | (samples > upper)).any(axis=1).sum()
                    axes[row, col].text(
                        0.02,
                        0.98,
                        f"{outside}/{len(samples)} outside view",
                        transform=axes[row, col].transAxes,
                        va="top",
                        fontsize=8,
                    )
            else:
                axes[row, col].text(
                    0.5, 0.5, "pending / partial", transform=axes[row, col].transAxes,
                    ha="center", va="center", color="gray",
                )
        for ax in axes[row]:
            ax.set_aspect("equal")
        if view == "target":
            axes[row, 0].set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]))
    for ax, label in zip(axes[0], ["ground truth", *pred_types]):
        ax.set_title(label)
    fig.suptitle(f"Generated samples — seed {seed}", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))
    suffix = "_all" if view == "all" else ""
    fig.savefig(save_dir / f"samples_seed_{seed}{suffix}.png", dpi=140, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    fig, axes = plt.subplots(
        len(config.dimensions), 2, squeeze=False, figsize=(11, 2.4 * len(config.dimensions))
    )
    for row, D in enumerate(config.dimensions):
        checkpoint = None
        if not all((seed, D, p) in results for p in pred_types):
            checkpoint = load_artifact(config, D, seed, quiet=True)
        for pred in pred_types:
            record = results.get((seed, D, pred))
            histories = record["histories"] if record else checkpoint["histories"][pred] if checkpoint else {}
            for col, kind in enumerate(("train", "val")):
                values = histories.get(kind, [])
                if values:
                    steps, losses = zip(*values)
                    axes[row, col].plot(steps, losses, label=pred)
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
    fig.savefig(save_dir / f"losses_seed_{seed}.png", dpi=140, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_e0_summary(summary_df, save_dir=None):
    """Plot E0 metrics vs ambient dimension D across prediction targets."""
    if summary_df.empty:
        return None
    metrics = [
        ("sliced_W1_2d_mean", "Sliced W1 (2D)"),
        ("converted_x_nmse_mean", "Converted x-space NMSE"),
        ("gen_orthogonal_residual_energy_mean", "Orthogonal Residual Energy"),
    ]
    available = [(col, label) for col, label in metrics if col in summary_df.columns]
    if not available:
        return None
    fig, axes = plt.subplots(1, len(available), figsize=(4.8 * len(available), 3.6), layout="constrained")
    if len(available) == 1:
        axes = [axes]
    for ax, (col, label) in zip(axes, available):
        std_col = col.replace("_mean", "_std")
        for pred, group in summary_df.groupby("prediction"):
            ordered = group.sort_values("D")
            yerr = ordered[std_col] if std_col in ordered.columns else None
            ax.errorbar(ordered["D"], ordered[col], yerr=yerr, marker="o", capsize=3, label=pred)
        ax.set(xscale="log", yscale="log", xlabel="Ambient dimension D", ylabel=label, title=label)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "e0_dimension_scaling.png", dpi=140, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    return fig


def plot_e1_summary(summary_df, per_t_df=None, save_dir=None):
    """Plot E1 metrics vs harmonic count K (and optional per-timestep breakdown)."""
    if summary_df.empty:
        return None
    metrics = [
        ("sliced_W1_features_mean", "Sliced W1 (features)"),
        ("converted_x_nmse_mean", "Converted x-space NMSE"),
        ("in_subspace_mse_mean", "In-subspace MSE"),
        ("gen_orthogonal_residual_energy_mean", "Orthogonal Residual Energy"),
    ]
    available = [(col, label) for col, label in metrics if col in summary_df.columns]
    fig, axes = plt.subplots(1, len(available), figsize=(4.4 * len(available), 3.6), layout="constrained")
    if len(available) == 1:
        axes = [axes]
    for ax, (col, label) in zip(axes, available):
        std_col = col.replace("_mean", "_std")
        for pred, group in summary_df.groupby("prediction"):
            ordered = group.sort_values("K")
            yerr = ordered[std_col] if std_col in ordered.columns else None
            ax.errorbar(ordered["K"], ordered[col], yerr=yerr, marker="o", capsize=3, label=pred)
        ax.axvline(128, color="0.5", linestyle="--", linewidth=1, label="2K = h = 256" if col == available[0][0] else None)
        ax.set(xscale="log", yscale="log", xlabel="Harmonics K", ylabel=label, title=label)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "e1_harmonic_scaling.png", dpi=140, bbox_inches="tight")
    plt.show()
    plt.close(fig)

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
