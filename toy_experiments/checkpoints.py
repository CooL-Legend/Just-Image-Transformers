"""Atomic checkpoint generations, milestone snapshots, and compatibility checks."""

import copy
import json
import os
from pathlib import Path

import torch

from .config import scientific_settings, signature, validate_config
from .metrics import enrich_record_metrics


class IncompatibleCheckpoint(ValueError):
    pass


def read_json(path, default=None):
    path = Path(path)
    errors = []
    for candidate in (path, path.with_suffix(path.suffix + ".prev")):
        if candidate.exists():
            try:
                return json.loads(candidate.read_text())
            except (OSError, ValueError) as exc:
                errors.append(f"{candidate.name}: {exc}")
    if errors:
        raise RuntimeError("No valid JSON generation: " + "; ".join(errors))
    return copy.deepcopy(default)


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    json.loads(temp.read_text())
    if path.exists():
        try:
            json.loads(path.read_text())
        except (ValueError, OSError):
            pass  # Preserve an older good backup rather than rotating a bad current file.
        else:
            os.replace(path, path.with_suffix(path.suffix + ".prev"))
    os.replace(temp, path)


def group_dir(config, D, seed):
    return Path(config.output_dir) / f"seed_{seed}" / f"dimension_{D}"


def milestone_path(config, D, seed, step, kind="checkpoint"):
    return group_dir(config, D, seed) / "milestones" / f"{kind}_step_{step:06d}.pt"


def validate_artifact(payload, config, D, seed, kind):
    if not isinstance(payload, dict) or payload.get("version") not in (1, 2):
        raise RuntimeError("Invalid artifact structure/version")
    if payload.get("signature") != signature(config):
        raise IncompatibleCheckpoint(
            "Scientific settings/PyTorch/device type changed. Restore the original settings or use a new output directory."
        )
    if (payload.get("D"), payload.get("seed")) != (D, seed):
        raise IncompatibleCheckpoint("Artifact belongs to a different dimension or seed")
    step = payload.get("step")
    if not isinstance(step, int) or step < 0:
        raise RuntimeError("Invalid artifact step")
    if kind == "checkpoint" and step > config.steps:
        raise IncompatibleCheckpoint(
            f"Checkpoint step {step} exceeds requested target steps {config.steps}."
        )
    if kind == "checkpoint":
        required = {"params", "buffers", "optimizer", "projection", "histories", "plan"}
        if payload.get("version", 1) == 1:
            required |= {"validation_rng", "rng"}
        else:
            required |= {"train_rng"}
    else:
        required = {"records", "plan", "group"}
    if not required.issubset(payload):
        raise RuntimeError("Incomplete artifact")
    if kind == "result" and set(payload["records"]) != set(config.prediction_types):
        raise RuntimeError("Result does not match configured prediction_types")
    return payload


def _save_torch_atomic(path: Path, payload, validator):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.pt")
    torch.save(payload, temp)
    validator(torch.load(temp, map_location="cpu", weights_only=False))
    if path.exists():
        try:
            validator(torch.load(path, map_location="cpu", weights_only=False))
        except IncompatibleCheckpoint:
            raise
        except Exception:
            pass
        else:
            os.replace(path, path.with_suffix(".prev.pt"))
    os.replace(temp, path)


def load_artifact(config, D, seed, kind="checkpoint", quiet=False):
    path = group_dir(config, D, seed) / f"{kind}.pt"
    errors = []
    for candidate in (path, path.with_suffix(".prev.pt")):
        if not candidate.exists():
            continue
        try:
            # These files contain Python/NumPy/PyTorch RNG state. Load only your own artifacts.
            payload = torch.load(candidate, map_location="cpu", weights_only=False)
            validate_artifact(payload, config, D, seed, kind)
            if candidate != path and not quiet:
                print(f"Recovered previous valid {kind}: seed={seed}, D={D}, step={payload['step']}")
            return payload
        except IncompatibleCheckpoint:
            raise
        except Exception as exc:
            errors.append(f"{candidate.name}: {type(exc).__name__}: {exc}")
    if errors:
        raise RuntimeError("No valid artifact generation: " + "; ".join(errors))
    return None


def save_artifact(config, payload, kind="checkpoint"):
    D, seed = payload["D"], payload["seed"]
    validate_artifact(payload, config, D, seed, kind)
    path = group_dir(config, D, seed) / f"{kind}.pt"
    _save_torch_atomic(path, payload, lambda loaded: validate_artifact(loaded, config, D, seed, kind))


def save_milestone_artifact(config, payload, step, kind="checkpoint"):
    D, seed = payload["D"], payload["seed"]
    validate_artifact(payload, config, D, seed, kind)
    path = milestone_path(config, D, seed, step, kind=kind)
    _save_torch_atomic(path, payload, lambda loaded: validate_artifact(loaded, config, D, seed, kind))


def load_milestone_results(config):
    """Load all saved milestone result payloads for the configured seeds and dimensions."""
    rows = []
    for seed in config.seeds:
        for D in config.dimensions:
            milestone_dir = group_dir(config, D, seed) / "milestones"
            if not milestone_dir.is_dir():
                continue
            for path in sorted(milestone_dir.glob("result_step_*.pt")):
                payload = torch.load(path, map_location="cpu", weights_only=False)
                validate_artifact(payload, config, D, seed, "result")
                if "projection" in payload:
                    payload = dict(payload)
                    payload["records"] = {
                        pred: enrich_record_metrics(record, payload["projection"], config)
                        for pred, record in payload["records"].items()
                    }
                rows.append(payload)
    return rows


def prepare_output(config):
    validate_config(config)
    root = Path(config.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "experiment.json"
    manifest = read_json(manifest_path)
    if manifest and manifest.get("signature") != signature(config):
        raise IncompatibleCheckpoint(
            "This output folder contains another experiment configuration; choose a new folder."
        )
    if manifest is None or manifest.get("target_steps") != config.steps:
        atomic_json(
            manifest_path,
            dict(
                pipeline_version=config.pipeline_version,
                target_steps=config.steps,
                signature=signature(config),
                settings=scientific_settings(config),
            ),
        )
    return root


def completed_group(config, D, seed):
    payload = load_artifact(config, D, seed, "result", quiet=True)
    if payload is None:
        return None
    if payload["step"] < config.steps:
        return None  # Allows resuming a 20k run when config.steps is extended to 40k.
    if payload["step"] > config.steps:
        raise IncompatibleCheckpoint(
            f"Existing result reached step {payload['step']} > requested steps {config.steps}."
        )
    return payload


def load_results(config):
    """Read completed CPU artifacts without starting or allocating a GPU job."""
    results = {}
    for seed in config.seeds:
        for D in config.dimensions:
            payload = completed_group(config, D, seed)
            if payload is not None:
                projection = payload.get("projection")
                for pred, record in payload["records"].items():
                    enriched = enrich_record_metrics(record, projection, config) if projection is not None else record
                    results[(seed, D, pred)] = dict(enriched, group=payload["group"])
    return results
