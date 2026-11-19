"""Sample grids and loss curves saved under each named experiment."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch

from .checkpoints import load_artifact, prepare_output
from .config import PRED_TYPES, SEED, apply_config
from .data import sample_underlying_data


def _reference_data(config):
    generator = torch.Generator(device="cpu").manual_seed(SEED + 100000)
    return sample_underlying_data(1, device="cpu", config=config, generator=generator)[0].numpy()


def plot_target(config):
    """Preview the same held-out target distribution used in the sample grid."""
    folder = prepare_output(config) / "figures"
    folder.mkdir(exist_ok=True)
    points = _reference_data(config)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.scatter(points[:, 0], points[:, 1], s=3, alpha=.65)
    ax.set(title=f"Target data · {config.distribution}", aspect="equal", xlabel="x", ylabel="y")
    fig.tight_layout()
    fig.savefig(folder / "target_data.png", dpi=140)
    plt.show()
    plt.close(fig)


def plot_sweep(results, config, seed=42, save_dir=None, *, view="target"):
    """Use common axis limits per row. The target view counts cropped samples."""
    apply_config(config)
    if view not in ("target", "all"):
        raise ValueError("view must be 'target' or 'all'")
    true = _reference_data(config)
    lower, upper = true.min(axis=0), true.max(axis=0)
    padding = .15 * (upper - lower).clip(min=1e-4)
    lower, upper = lower - padding, upper + padding
    save_dir = Path(save_dir) if save_dir is not None else Path(config.output_dir) / "figures"
    save_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(config.dimensions), 4, squeeze=False, sharex="row", sharey="row",
                             figsize=(12, 2.6 * len(config.dimensions)))
    for row, D in enumerate(config.dimensions):
        axes[row, 0].scatter(true[:, 0], true[:, 1], s=3, color="#f5a623", alpha=.65)
        axes[row, 0].set_ylabel(f"D={D}")
        for col, pred in enumerate(PRED_TYPES, 1):
            record = results.get((seed, D, pred))
            if record:
                samples = record["samples_2d"].numpy()
                axes[row, col].scatter(samples[:, 0], samples[:, 1], s=3, color="#1f77b4", alpha=.6)
                if view == "target":
                    outside = ((samples < lower) | (samples > upper)).any(axis=1).sum()
                    axes[row, col].text(.02, .98, f"{outside}/{len(samples)} outside view",
                                        transform=axes[row, col].transAxes, va="top", fontsize=8)
            else:
                axes[row, col].text(.5, .5, "pending / partial", transform=axes[row, col].transAxes,
                                    ha="center", va="center", color="gray")
        for ax in axes[row]:
            ax.set_aspect("equal")
        if view == "target":
            axes[row, 0].set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]))
    for ax, label in zip(axes[0], ["ground truth", *PRED_TYPES]):
        ax.set_title(label)
    fig.suptitle(f"Generated samples — seed {seed}", y=.995)
    fig.tight_layout(rect=(0, 0, 1, 1 - .45 / fig.get_figheight()))
    suffix = "_all" if view == "all" else ""
    fig.savefig(save_dir / f"samples_seed_{seed}{suffix}.png", dpi=140, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    fig, axes = plt.subplots(len(config.dimensions), 2, squeeze=False,
                             figsize=(11, 2.4 * len(config.dimensions)))
    for row, D in enumerate(config.dimensions):
        checkpoint = None
        if not all((seed, D, p) in results for p in PRED_TYPES):
            checkpoint = load_artifact(config, D, seed, quiet=True)
        for pred in PRED_TYPES:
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
                ax.text(.5, .5, "pending", transform=ax.transAxes, ha="center")
            ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(save_dir / f"losses_seed_{seed}.png", dpi=140, bbox_inches="tight")
    plt.show()
    plt.close(fig)
