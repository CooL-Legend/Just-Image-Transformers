"""Single-model reference runner, shared by notebooks and grouped parity checks."""

import torch

from .config import SEED, SweepConfig, beta1, beta2
from .data import make_projection, sample_observations
from .losses import sample_t
from .model import Model
from .runtime import seed_all
from .sampling import project_back_to_2d, sample_heun
from .training import _batch_slices, model_step, validate


def run_experiment(D: int, d: int, pred_type: str = "x-pred", steps: int = 5000,
                   lr: float = 2e-4, weight_decay: float = 0.0, log_every: int = 100,
                   device: str = "cpu", P=None, microbatch_size=None, seed: int = SEED, config=None):
    """Return the original five results, followed by ambient samples on CPU."""
    config = config or SweepConfig()
    if steps < 1 or log_every < 1:
        raise ValueError("steps and log_every must be positive")
    if d != 2:
        raise NotImplementedError("The preserved spiral generator supports only d=2")
    if pred_type not in ("x-pred", "eps-pred", "v-pred"):
        raise ValueError("Unknown pred_type")
    list(_batch_slices(config.batch_size, microbatch_size))  # Validate before allocating batches.
    seed_all(seed)  # Pair initialization and all training/validation draws across targets.
    P = make_projection(D, d=d, device=device) if P is None else P.to(device)
    if tuple(P.shape) != (D, d):
        raise ValueError("P must have shape (D, d)")
    if not torch.allclose(P.T @ P, torch.eye(d, device=device, dtype=P.dtype), atol=1e-5, rtol=1e-5):
        raise ValueError("P must have orthonormal columns")
    model = Model(D=D, hidden_dim=256).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(beta1, beta2))
    _, val_data = sample_observations(batch_size=config.batch_size, P=P, device=device, config=config)
    eps_val = torch.randn_like(val_data)
    t_val = sample_t(batch_size=config.batch_size * config.num_points, device=device).reshape(config.batch_size, config.num_points)
    train_history, val_history = [], []
    print(f"\nRunning D={D}, pred_type={pred_type}, seed={seed}, microbatch={microbatch_size or config.batch_size}")
    for step in range(1, steps + 1):
        train_loss = model_step(model, P, optimizer, pred_type, device=device, microbatch_size=microbatch_size, config=config)
        if step == 1 or step % log_every == 0 or step == steps:
            val_loss = validate(model, val_data, eps_val, t_val, pred_type, microbatch_size=microbatch_size)
            train_history.append((step, train_loss))
            val_history.append((step, val_loss))
            print(f"step={step:>5d} | train={train_loss:.4f} | val={val_loss:.4f}")
    # Dedicated sampling stream, independent of the number of training/logging calls.
    sampling_generator = torch.Generator(device="cpu").manual_seed(seed)
    gen_D = sample_heun(model, D=D, num_steps=config.sampling_steps, pred_type=pred_type,
                       device=device, generator=sampling_generator, num_points=config.num_points)
    gen_2d = project_back_to_2d(gen_D, P).cpu()
    return model.cpu(), P.cpu(), gen_2d, train_history, val_history, gen_D.cpu()
