"""Device selection, precision, RNG preservation, and memory utilities."""

import copy
import gc
import hashlib
import random
from contextlib import contextmanager

import numpy as np
import torch


def configure_fp32():
    torch.set_default_dtype(torch.float32)
    # Do not mix the new and legacy precision-control API families.
    if hasattr(torch.backends, "fp32_precision"):
        torch.backends.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.fp32_precision = "ieee"
    else:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def stream_seed(base_seed: int, stream: str, *tags) -> int:
    """Derive a deterministic 63-bit integer seed for an isolated RNG stream."""
    payload = ":".join([str(int(base_seed)), stream, *(str(tag) for tag in tags)])
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def make_generator(seed: int, device: str = "cpu") -> torch.Generator:
    """Create a torch.Generator on the requested device with an explicit seed."""
    return torch.Generator(device=device).manual_seed(int(seed))

def capture_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "cpu": torch.get_rng_state().clone(),
            "mps": torch.mps.get_rng_state().clone() if torch.backends.mps.is_available() else None,
            "cuda": [x.clone() for x in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else []}

def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"].cpu())
    if state.get("mps") is not None:
        torch.mps.set_rng_state(state["mps"])
    if state["cuda"]:
        if not torch.cuda.is_available() or len(state["cuda"]) != torch.cuda.device_count():
            raise RuntimeError("Checkpoint CUDA RNG state does not match the current runtime")
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])

@contextmanager
def preserved_rng():
    state = capture_rng()
    try:
        yield
    finally:
        restore_rng(state)

def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return copy.deepcopy(value)

def synchronize(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    elif str(device) == "mps":
        torch.mps.synchronize()

def release_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()



def get_device():
    """Prefer CUDA, then Apple Silicon MPS, then CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
