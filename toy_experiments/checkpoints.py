"""Atomic checkpoint generations, compatibility checks, and completed-result loading."""

import copy
import json
import os
from pathlib import Path

import torch

from .config import PRED_TYPES, scientific_settings, signature, validate_config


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

def validate_artifact(payload, config, D, seed, kind):
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise RuntimeError("Invalid artifact structure/version")
    if payload.get("signature") != signature(config):
        raise IncompatibleCheckpoint("Scientific settings/PyTorch/device type changed. Restore the original settings or use a new output directory.")
    if (payload.get("D"), payload.get("seed")) != (D, seed):
        raise IncompatibleCheckpoint("Artifact belongs to a different dimension or seed")
    if not isinstance(payload.get("step"), int) or not 0 <= payload["step"] <= config.steps:
        raise RuntimeError("Invalid checkpoint step")
    required = ({"params", "buffers", "optimizer", "projection", "validation_rng", "rng", "histories", "plan"}
                if kind == "checkpoint" else {"records", "plan", "group"})
    if not required.issubset(payload):
        raise RuntimeError("Incomplete artifact")
    if kind == "result" and (payload["step"] != config.steps or set(payload["records"]) != set(PRED_TYPES)):
        raise RuntimeError("Result is not a completed three-method group")
    return payload

def load_artifact(config, D, seed, kind="checkpoint", quiet=False):
    path = group_dir(config, D, seed) / f"{kind}.pt"
    errors = []
    for candidate in (path, path.with_suffix(".prev.pt")):
        if not candidate.exists():
            continue
        try:
            # These files contain Python/NumPy RNG state. Load only your own artifacts.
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
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.pt")
    torch.save(payload, temp)
    validate_artifact(torch.load(temp, map_location="cpu", weights_only=False), config, D, seed, kind)
    if path.exists():
        try:
            validate_artifact(torch.load(path, map_location="cpu", weights_only=False), config, D, seed, kind)
        except IncompatibleCheckpoint:
            raise
        except Exception:
            pass
        else:
            os.replace(path, path.with_suffix(".prev.pt"))
    os.replace(temp, path)

def prepare_output(config):
    validate_config(config)
    root = Path(config.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "experiment.json"
    manifest = read_json(manifest_path)
    if manifest and manifest.get("signature") != signature(config):
        raise IncompatibleCheckpoint("This output folder contains another experiment configuration; choose a new folder.")
    if manifest is None:
        atomic_json(manifest_path, dict(signature=signature(config), settings=scientific_settings(config)))
    return root


def completed_group(config, D, seed):
    return load_artifact(config, D, seed, "result", quiet=True)

def load_results(config):
    """Read completed CPU artifacts without starting or allocating a GPU job."""
    results = {}
    for seed in config.seeds:
        for D in config.dimensions:
            payload = completed_group(config, D, seed)
            if payload is not None:
                for pred, record in payload["records"].items():
                    results[(seed, D, pred)] = dict(record, group=payload["group"])
    return results
