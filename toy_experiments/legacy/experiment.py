"""Run the early notebook algorithms and save their artifacts in named folders."""

from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd
import torch

from ..checkpoints import atomic_json, read_json
from ..config import PRED_TYPES, PROJECT_ROOT
from ..runtime import get_device, seed_all
from . import batched, pointwise


@dataclass(frozen=True)
class LegacyConfig:
    variant: str = "pointwise"
    dimensions: tuple = (2, 8, 16, 256, 512)
    steps: int = 10000
    batch_size: int = 2000
    num_points: int = 10000
    lr: float = 1e-3
    weight_decay: float = 0.0
    log_every: int = 50
    seed: int = 42
    device: str = field(default_factory=get_device)
    output_dir: str = str(PROJECT_ROOT / "results" / "legacy_pointwise")


def run_legacy(config):
    """Preserve each variant's training equations; export each completed model immediately."""
    if config.variant not in ("pointwise", "batched", "gaussian"):
        raise ValueError("variant must be pointwise, batched, or gaussian")
    if min(config.steps, config.batch_size, config.num_points, config.log_every) < 1:
        raise ValueError("steps, batch_size, num_points, and log_every must be positive")
    if not config.dimensions or any(D < 2 for D in config.dimensions):
        raise ValueError("dimensions must contain integers >= 2")
    root = Path(config.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    settings = asdict(config)
    settings["dimensions"] = list(config.dimensions)
    existing = read_json(root / "experiment.json")
    if existing is not None and existing != settings:
        raise ValueError("This folder contains another configuration; choose a new output_dir")
    atomic_json(root / "experiment.json", settings)
    module = batched if config.variant == "batched" else pointwise
    if module is batched:
        module.NUM_POINTS, module.BATCH_SIZE = config.num_points, config.batch_size
        module.gen = torch.Generator(device="cpu").manual_seed(config.seed)
    else:
        module.DISTRIBUTION = "gaussian" if config.variant == "gaussian" else "spiral"
    seed_all(config.seed)
    results, histories = {}, {}
    for D in config.dimensions:
        results[D] = {}
        for pred in PRED_TYPES:
            options = dict(D=D, pred_type=pred, steps=config.steps, lr=config.lr,
                           weight_decay=config.weight_decay, log_every=config.log_every,
                           device=config.device)
            if module is batched:
                options.update(d=2)
            else:
                options.update(batch_size=config.batch_size)
            model, projection, samples, train, val = module.run_experiment(**options)
            results[D][pred] = samples
            histories[(D, pred)] = (train, val)
            folder = root / f"dimension_{D}" / pred.replace("-", "_")
            folder.mkdir(parents=True, exist_ok=True)
            torch.save(dict(model_state_dict={k: v.cpu() for k, v in model.state_dict().items()},
                            projection=projection.cpu(), samples_2d=samples,
                            histories=dict(train=train, val=val), settings=settings), folder / "result.pt")
            del model
    seed_all(config.seed + 100000)
    if module is batched:
        reference = module.sample_underlying_data(1, device="cpu")[0]
    else:
        reference = module.sample_underlying_data(config.batch_size, device="cpu",
                                                  distribution=module.DISTRIBUTION)
    rows = [dict(D=D, prediction=pred, kind=kind, step=step, loss=loss)
            for (D, pred), values in histories.items()
            for kind, history in zip(("train", "val"), values) for step, loss in history]
    pd.DataFrame(rows).to_csv(root / "histories.csv", index=False)
    torch.save(reference, root / "reference.pt")
    return dict(results=results, histories=histories, reference=reference)
