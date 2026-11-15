"""Sample grids and loss curves saved under each named experiment."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch

from .checkpoints import load_artifact
from .config import PRED_TYPES, SEED, apply_config
from .data import sample_underlying_data
from .runtime import preserved_rng


def plot_sweep(results, config, seed=42, save_dir=None):
    apply_config(config)
    with preserved_rng():
        torch.random.default_generator.manual_seed(SEED + 100000)
        true = sample_underlying_data(1, device="cpu", config=config)[0].numpy()
    if save_dir is None:
        save_dir = Path(config.output_dir) / "figures"
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(config.dimensions), 4, squeeze=False,
                             figsize=(12, 2.6 * len(config.dimensions)))
    for row, D in enumerate(config.dimensions):
        axes[row, 0].scatter(true[:, 0], true[:, 1], s=3, color="#f5a623", alpha=.65)
        axes[row, 0].set_ylabel(f"D={D}")
        for col, pred in enumerate(PRED_TYPES, 1):
            record = results.get((seed, D, pred))
            if record:
                samples = record["samples_2d"].numpy()
                axes[row, col].scatter(samples[:, 0], samples[:, 1], s=3, color="#1f77b4", alpha=.6)
            else:
                axes[row, col].text(.5, .5, "pending / partial", transform=axes[row, col].transAxes,
                                    ha="center", va="center", color="gray")
        for ax in axes[row]:
            ax.set(xlim=(-2, 2.5), ylim=(-2, 2), aspect="equal")
    for ax, label in zip(axes[0], ["ground truth", *PRED_TYPES]):
        ax.set_title(label)
    fig.suptitle(f"Generated samples — seed {seed}", y=.995)
    fig.tight_layout(rect=(0, 0, 1, 1 - .45 / fig.get_figheight()))
    if save_dir:
        fig.savefig(save_dir / f"samples_seed_{seed}.png", dpi=140, bbox_inches="tight")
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
    if save_dir:
        fig.savefig(save_dir / f"losses_seed_{seed}.png", dpi=140, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_legacy_results(output, config):
    """Save sample and loss figures from the early pointwise/batched algorithms."""
    folder = Path(config.output_dir) / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    reference = output["reference"].detach().cpu().numpy()
    fig, axes = plt.subplots(len(config.dimensions), 4, squeeze=False,
                             figsize=(12, 3 * len(config.dimensions)))
    for row, D in enumerate(config.dimensions):
        axes[row, 0].scatter(reference[:, 0], reference[:, 1], s=3, alpha=.6)
        axes[row, 0].set_ylabel(f"D={D}")
        for col, pred in enumerate(PRED_TYPES, 1):
            points = output["results"][D][pred].detach().cpu().numpy()
            axes[row, col].scatter(points[:, 0], points[:, 1], s=3, alpha=.6)
        for ax in axes[row]:
            ax.set(xlim=(-2.5, 2.5), ylim=(-2.5, 2.5), aspect="equal")
    for ax, title in zip(axes[0], ("ground truth", *PRED_TYPES)):
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(folder / "samples.png", dpi=140)
    plt.show()
    plt.close(fig)

    fig, axes = plt.subplots(len(config.dimensions), 2, squeeze=False,
                             figsize=(11, 3 * len(config.dimensions)))
    for row, D in enumerate(config.dimensions):
        for pred in PRED_TYPES:
            for col, history in enumerate(output["histories"][(D, pred)]):
                if history:
                    steps, losses = zip(*history)
                    axes[row, col].plot(steps, losses, label=pred)
        for col, kind in enumerate(("train", "validation")):
            axes[row, col].set(title=f"D={D} · {kind}", xlabel="optimizer step", ylabel="velocity MSE", yscale="log")
            axes[row, col].legend()
    fig.tight_layout()
    fig.savefig(folder / "losses.png", dpi=140)
    plt.show()
    plt.close(fig)
