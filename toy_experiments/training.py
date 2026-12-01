"""Sequential updates with weighted microbatch accumulation and fixed validation."""

import torch

from .config import GRAD_CLIP_ENABLED, SweepConfig, clip
from .data import sample_observations
from .losses import compute_v_loss, sample_t


def _batch_slices(batch_size, microbatch_size=None):
    size = batch_size if microbatch_size is None else microbatch_size
    if not isinstance(size, int) or isinstance(size, bool) or not 1 <= size <= batch_size:
        raise ValueError("microbatch_size must be None or an integer from 1 to batch size")
    for start in range(0, batch_size, size):
        yield slice(start, min(start + size, batch_size))


def _accumulate_v_gradients(
    model, x, noise, t, pred_type, microbatch_size=None, *, denominator_eps=1e-5
):
    # The caller zeros gradients and performs exactly one optimizer step.
    total_loss = x.new_zeros(())
    for part in _batch_slices(x.shape[0], microbatch_size):
        weight = (part.stop - part.start) / x.shape[0]
        loss = compute_v_loss(
            model, x[part], noise[part], t[part], pred_type, denominator_eps=denominator_eps
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss for {pred_type}")
        (weight * loss).backward()
        total_loss += weight * loss.detach()
    return total_loss.item()


def model_step(
    model: torch.nn.Module,
    P: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    pred_type: str = "x-pred",
    device: str = "cpu",
    microbatch_size=None,
    config=None,
    *,
    generator=None,
):
    config = config or SweepConfig()
    model.train()
    if config.pipeline_version == 1:
        _, x_train = sample_observations(batch_size=config.batch_size, P=P, device=device, config=config)
        noise = torch.randn_like(x_train)
        t = sample_t(
            batch_size=config.batch_size * config.num_points,
            mu=config.time_mu,
            sigma=config.time_sigma,
            mode="unbounded",
            device=device,
        ).reshape(config.batch_size, config.num_points)
        denom_eps = 1e-5
    else:
        _, x_train = sample_observations(
            config.batch_size, P=P, device=device, config=config, generator=generator
        )
        noise = torch.randn(x_train.shape, device=x_train.device, dtype=x_train.dtype, generator=generator)
        t = sample_t(
            config.batch_size,
            mu=config.time_mu,
            sigma=config.time_sigma,
            t_min=config.t_min,
            t_max=config.t_max,
            mode=config.t_range_mode,
            device=device,
            generator=generator,
        )
        denom_eps = 1e-12
    optimizer.zero_grad(set_to_none=True)
    loss = _accumulate_v_gradients(
        model, x_train, noise, t, pred_type, microbatch_size, denominator_eps=denom_eps
    )
    if not all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None):
        raise FloatingPointError(f"Non-finite gradients for {pred_type}")
    if GRAD_CLIP_ENABLED:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)
    optimizer.step()
    return loss


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    x_val: torch.Tensor,
    eps_val: torch.Tensor,
    t_val: torch.Tensor,
    pred_type: str = "x-pred",
    microbatch_size=None,
    *,
    denominator_eps: float = 1e-5,
):
    model.eval()
    total_loss = x_val.new_zeros(())
    for part in _batch_slices(x_val.shape[0], microbatch_size):
        loss = compute_v_loss(
            model, x_val[part], eps_val[part], t_val[part], pred_type, denominator_eps=denominator_eps
        )
        total_loss += ((part.stop - part.start) / x_val.shape[0]) * loss
    if not torch.isfinite(total_loss):
        raise FloatingPointError(f"Non-finite validation loss for {pred_type}")
    return total_loss.item()
