"""Independent single-model reference for checking the grouped trainer."""

import torch

from .config import PRED_TYPES, SEED, TARGET_OPTIMAL_SKIP_SIGNS, SweepConfig, feature_dimension
from .data import make_projection, sample_observations
from .losses import sample_t
from .model import Model
from .runtime import make_generator, seed_all, stream_seed
from .sampling import project_back_to_2d, sample_heun
from .training import _batch_slices, model_step, validate


def run_experiment(
    D: int,
    d: int | None = None,
    pred_type: str = "x-pred",
    steps: int = 5000,
    lr: float | None = None,
    weight_decay: float | None = None,
    log_every: int = 100,
    device: str = "cpu",
    P=None,
    microbatch_size=None,
    seed: int = SEED,
    config=None,
):
    """Train a single model independently with exact v1/v2 RNG parity against GroupTrainer."""
    config = config or SweepConfig()
    width = feature_dimension(config) if d is None else d
    lr = config.lr if lr is None else lr
    weight_decay = config.weight_decay if weight_decay is None else weight_decay
    if steps < 1 or log_every < 1:
        raise ValueError("steps and log_every must be positive")
    if pred_type not in PRED_TYPES:
        raise ValueError("Unknown pred_type")
    list(_batch_slices(config.batch_size, microbatch_size))

    if config.pipeline_version == 1:
        seed_all(seed)
        if P is None:
            if config.distribution == "swiss_roll":
                P = make_projection(D, D, nested=True)[:, :width].contiguous().to(device)
            else:
                P = make_projection(D, width, device=device, nested=False, per_seed=False)
        else:
            P = P.to(device)
        init_gen = None
        train_gen = None
    else:
        if P is None:
            P = make_projection(
                D,
                width,
                device=device,
                seed=seed,
                nested=config.nested_projection,
                per_seed=config.per_seed_projection,
            )
        else:
            P = P.to(device)
        init_gen = make_generator(stream_seed(seed, "init", D), device="cpu")
        train_gen = make_generator(stream_seed(seed, "train", D), device=device)

    if tuple(P.shape) != (D, width):
        raise ValueError(f"P must have shape ({D}, {width})")
    if not torch.allclose(P.T @ P, torch.eye(width, device=device, dtype=P.dtype), atol=1e-5, rtol=1e-5):
        raise ValueError("P must have orthonormal columns")

    model = Model(
        D=D,
        hidden_dim=config.hidden_dim,
        hidden_layers=config.hidden_layers,
        activation=config.activation,
        hidden_init=config.hidden_init,
        output_init=config.output_init,
        bias_init=config.bias_init,
        init_generator=init_gen,
        skip_mode=config.skip_mode,
        skip_hidden_dim=config.skip_hidden_dim,
        skip_init=config.skip_init,
        skip_denominator_eps=config.sampling_denominator_eps,
        skip_sign=(TARGET_OPTIMAL_SKIP_SIGNS[pred_type] if config.skip_mode == "target_optimal_t" else 0.0),
    ).to(device, dtype=torch.float32)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay, betas=tuple(config.betas)
    )

    if config.pipeline_version == 1:
        _, val_data = sample_observations(config.batch_size, P=P, device=device, config=config)
        eps_val = torch.randn_like(val_data)
        t_val = sample_t(
            config.batch_size * config.num_points,
            mu=config.time_mu,
            sigma=config.time_sigma,
            mode="unbounded",
            device=device,
        ).reshape(config.batch_size, config.num_points)
        val_denom_eps = 1e-5
    else:
        val_gen = make_generator(stream_seed(seed, "val", D), device=device)
        _, val_data = sample_observations(
            config.val_samples, P=P, device=device, config=config, generator=val_gen
        )
        eps_val = torch.randn(val_data.shape, device=device, dtype=val_data.dtype, generator=val_gen)
        t_val = sample_t(
            config.val_samples,
            mu=config.time_mu,
            sigma=config.time_sigma,
            t_min=config.t_min,
            t_max=config.t_max,
            mode=config.t_range_mode,
            device=device,
            generator=val_gen,
        )
        val_denom_eps = 1e-12

    train_history, val_history = [], []
    print(f"\nRunning D={D}, pred_type={pred_type}, seed={seed}, microbatch={microbatch_size or config.batch_size}")
    for step in range(1, steps + 1):
        train_loss = model_step(
            model,
            P,
            optimizer,
            pred_type,
            device=device,
            microbatch_size=microbatch_size,
            config=config,
            generator=train_gen,
        )
        if step == 1 or step % log_every == 0 or step == steps:
            val_chunk = microbatch_size or (
                config.batch_size if config.pipeline_version == 1 else config.eval_batch_size
            )
            val_loss = validate(
                model,
                val_data,
                eps_val,
                t_val,
                pred_type,
                microbatch_size=min(val_chunk, val_data.shape[0]),
                denominator_eps=val_denom_eps,
            )
            train_history.append((step, train_loss))
            val_history.append((step, val_loss))
            print(f"step={step:>5d} | train={train_loss:.4f} | val={val_loss:.4f}")

    if config.pipeline_version == 1:
        sampling_generator = torch.Generator(device="cpu").manual_seed(seed)
        gen_D = sample_heun(
            model,
            D=D,
            num_steps=config.sampling_steps,
            pred_type=pred_type,
            device=device,
            t_start=config.sampling_t_start,
            generator=sampling_generator,
            num_samples=config.num_points,
            denominator_eps=config.sampling_denominator_eps,
        )
    else:
        initial_noise = torch.randn(
            config.generated_samples, D, generator=torch.Generator(device="cpu").manual_seed(seed)
        )
        gen_D = sample_heun(
            model,
            D=D,
            num_steps=config.sampling_steps,
            pred_type=pred_type,
            device=device,
            t_start=config.sampling_t_start,
            initial_noise=initial_noise,
            num_samples=config.generated_samples,
            denominator_eps=config.sampling_denominator_eps,
            chunk_size=config.eval_batch_size,
        )
    gen_2d = project_back_to_2d(gen_D, P).cpu()
    return model.cpu(), P.cpu(), gen_2d, train_history, val_history, gen_D.cpu()
