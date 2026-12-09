"""Paired independent training, isolated RNG streams, vectorized execution, and evaluation."""

import copy

import torch
from torch import nn
import torch.nn.functional as F
from torch.func import functional_call, stack_module_state

from .config import (
    SEED,
    TARGET_OPTIMAL_SKIP_SIGNS,
    apply_config,
    feature_dimension,
    hardware_info,
    projected_samples_key,
    quality_metric,
    scientific_settings,
    signature,
)
from .data import make_projection, sample_observations, sample_underlying_data
from .losses import _prediction_to_velocity, sample_t
from .metrics import (
    denoising_metrics,
    fourier_geometry_metrics,
    in_subspace_energy,
    off_plane_rms,
    orthogonal_residual_energy,
    output_weight_spectrum,
    per_timestep_denoising_metrics,
    sliced_wasserstein_1,
    theoretical_rank_bounds,
)
from .model import Model, model_parameter_count
from .runtime import (
    capture_rng,
    cpu_tree,
    make_generator,
    preserved_rng,
    restore_rng,
    seed_all,
    stream_seed,
    synchronize,
)
from .sampling import project_back_to_2d, sample_heun
from .training import _batch_slices


_FORWARD_CACHE = {}
_FUSED_SUPPORT = {}


def fused_adam_supported(config):
    if not config.prefer_fused_adam or not config.device.startswith("cuda"):
        return False
    key = (torch.__version__, config.device)
    if key not in _FUSED_SUPPORT:
        # Probe disposable state before any scientific model is initialized.
        try:
            p = nn.Parameter(torch.ones(2, device=config.device, dtype=torch.float32))
            opt = torch.optim.Adam([p], lr=config.lr, fused=True)
            p.grad = torch.ones_like(p)
            opt.step()
            synchronize(config.device)
            _FUSED_SUPPORT[key] = bool(torch.isfinite(p).all().item())
        except (TypeError, RuntimeError, NotImplementedError) as exc:
            print(f"Fused Adam unavailable; using standard Adam: {type(exc).__name__}")
            _FUSED_SUPPORT[key] = False
    return _FUSED_SUPPORT[key]


def get_forward(base_model, D, config, mode, compiled):
    key = (
        D,
        config.device,
        mode,
        bool(compiled),
        config.hidden_dim,
        config.hidden_layers,
        config.activation,
        config.skip_mode,
        config.skip_hidden_dim if config.skip_mode == "learned_t" else None,
        config.sampling_denominator_eps if config.skip_mode in ("neg_inv_1mt", "target_optimal_t") else None,
        len(config.prediction_types),
    )
    if key not in _FORWARD_CACHE:
        stateless = copy.deepcopy(base_model).to("meta")

        def one_model(params, buffers, z, t):
            return functional_call(stateless, (params, buffers), (z, t))

        fn = (
            torch.vmap(one_model, in_dims=(0, 0, None, None))
            if mode == "vectorized"
            else one_model
        )
        if compiled:
            fn = torch.compile(fn, mode="default", fullgraph=True, dynamic=False)
        _FORWARD_CACHE[key] = fn
    return _FORWARD_CACHE[key]


def eager_plan(config, mode="sequential", microbatch=None):
    return dict(
        mode=mode,
        compiled=False,
        microbatch=microbatch or config.batch_size,
        fused=fused_adam_supported(config),
    )


def _model_kwargs(config):
    return dict(
        hidden_dim=config.hidden_dim,
        hidden_layers=config.hidden_layers,
        activation=config.activation,
        hidden_init=config.hidden_init,
        output_init=config.output_init,
        bias_init=config.bias_init,
        skip_mode=config.skip_mode,
        skip_hidden_dim=config.skip_hidden_dim,
        skip_init=config.skip_init,
        skip_denominator_eps=config.sampling_denominator_eps,
    )


class GroupTrainer:
    """Paired Adam trajectories sharing initial weights, data, noise, and timesteps."""

    def __init__(self, config, D, seed, plan):
        apply_config(config)
        self.config, self.D, self.seed = config, D, seed
        self.pred_types = tuple(config.prediction_types)
        self.num_models = len(self.pred_types)
        self.plan = dict(plan)
        self.step = 0
        self.elapsed_seconds = 0.0
        self.train_elapsed_seconds = 0.0
        self.peak_gpu_mb = 0.0
        self.last_grad_norms = None
        self.histories = {p: {"train": [], "val": [], "grad_norm": []} for p in self.pred_types}
        list(_batch_slices(config.batch_size, self.plan["microbatch"]))

        width = feature_dimension(config)
        if config.pipeline_version == 1:
            seed_all(seed)
            if config.distribution == "swiss_roll":
                self.P = make_projection(D, D, nested=True)[:, :width].contiguous().to(config.device)
            else:
                self.P = make_projection(D, width, device=config.device, nested=False, per_seed=False)
            template = Model(D, **_model_kwargs(config)).to(config.device, dtype=torch.float32)
            self.train_generator = None
            self.val_generator = None
        else:
            self.P = make_projection(
                D,
                width,
                device=config.device,
                seed=seed,
                nested=config.nested_projection,
                per_seed=config.per_seed_projection,
            )
            init_generator = make_generator(stream_seed(seed, "init", D), device="cpu")
            template = Model(D, **_model_kwargs(config), init_generator=init_generator).to(
                config.device, dtype=torch.float32
            )
            self.train_generator = make_generator(stream_seed(seed, "train", D), device=config.device)
            self.val_generator = make_generator(stream_seed(seed, "val", D), device=config.device)

        models = [copy.deepcopy(template) for _ in self.pred_types]
        if config.skip_mode == "target_optimal_t":
            for model, pred in zip(models, self.pred_types):
                model.skip_sign.fill_(TARGET_OPTIMAL_SKIP_SIGNS[pred])
        self.params, self.buffers = stack_module_state(models)
        self.forward = get_forward(template, D, config, self.plan["mode"], self.plan["compiled"])
        self.forward_eval = get_forward(template, D, config, self.plan["mode"], False)
        self.optimizer = torch.optim.Adam(
            self.params.values(),
            lr=config.lr,
            weight_decay=config.weight_decay,
            betas=tuple(config.betas),
            fused=self.plan["fused"],
        )
        self.validation_rng = capture_rng() if config.pipeline_version == 1 else None
        self.validation = self.draw_validation()

    def _draw_flow_batch(self, count: int, generator=None):
        if self.config.pipeline_version == 1:
            _, x = sample_observations(self.config.batch_size, self.P, self.config.device, config=self.config)
            noise = torch.randn_like(x)
            t = sample_t(
                self.config.batch_size * self.config.num_points,
                mu=self.config.time_mu,
                sigma=self.config.time_sigma,
                mode="unbounded",
                device=self.config.device,
            ).reshape(self.config.batch_size, self.config.num_points)
            return x, noise, t

        _, x = sample_observations(count, self.P, self.config.device, config=self.config, generator=generator)
        noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
        t = sample_t(
            count,
            mu=self.config.time_mu,
            sigma=self.config.time_sigma,
            t_min=self.config.t_min,
            t_max=self.config.t_max,
            mode=self.config.t_range_mode,
            device=self.config.device,
            generator=generator,
        )
        return x, noise, t

    def draw_batch(self):
        return self._draw_flow_batch(self.config.batch_size, generator=self.train_generator)

    def draw_validation(self):
        if self.config.pipeline_version == 1:
            return self._draw_flow_batch(self.config.batch_size)
        # Re-seed validation generator deterministically so validation is always independent & reproducible.
        val_gen = make_generator(stream_seed(self.seed, "val", self.D), device=self.config.device)
        return self._draw_flow_batch(self.config.val_samples, generator=val_gen)

    def one_prediction(self, index, z, t, forward=None):
        params = {k: p[index] for k, p in self.params.items()}
        buffers = {k: b[index] for k, b in self.buffers.items()}
        return (forward or self.forward)(params, buffers, z, t)

    def losses(self, x, noise, t, backward=False):
        total = x.new_zeros(self.num_models)
        forward = self.forward if backward else self.forward_eval
        denom_eps = 1e-5 if self.config.pipeline_version == 1 else 1e-12
        chunk_size = self.plan["microbatch"] if backward else self.config.eval_batch_size
        with torch.autocast(device_type=self.config.device.split(":")[0], enabled=False):
            for part in _batch_slices(x.shape[0], min(chunk_size, x.shape[0])):
                xp, ep, tp = x[part], noise[part], t[part]
                weight = (part.stop - part.start) / x.shape[0]
                z = tp[..., None] * xp + (1 - tp[..., None]) * ep
                target = xp - ep
                if self.plan["mode"] == "vectorized":
                    outputs = forward(self.params, self.buffers, z, tp)
                    losses = torch.stack(
                        [
                            F.mse_loss(
                                _prediction_to_velocity(outputs[i], z, tp, pred, denominator_eps=denom_eps),
                                target,
                            )
                            for i, pred in enumerate(self.pred_types)
                        ]
                    )
                    if backward:
                        # A mean across models would divide every gradient by num_models.
                        (weight * losses.sum()).backward()
                    total += weight * losses.detach()
                else:
                    for i, pred in enumerate(self.pred_types):
                        out = self.one_prediction(i, z, tp, forward)
                        loss = F.mse_loss(
                            _prediction_to_velocity(out, z, tp, pred, denominator_eps=denom_eps),
                            target,
                        )
                        if backward:
                            (weight * loss).backward()
                        total[i] += weight * loss.detach()
        return total

    def accumulate(self, batch):
        self.optimizer.zero_grad(set_to_none=True)
        losses = self.losses(*batch, backward=True)
        checks = [torch.isfinite(losses).all()]
        checks.extend(torch.isfinite(p.grad).all() for p in self.params.values() if p.grad is not None)
        if not torch.stack(checks).all().item():
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(
                f"Non-finite loss/gradient at seed={self.seed}, D={self.D}, step={self.step + 1}"
            )
        if self.config.log_grad_norms:
            norms_sq = losses.new_zeros(self.num_models)
            for p in self.params.values():
                if p.grad is not None:
                    norms_sq += p.grad.detach().reshape(self.num_models, -1).square().sum(dim=1)
            self.last_grad_norms = norms_sq.sqrt().cpu().tolist()
        return losses

    def train_step(self):
        losses = self.accumulate(self.draw_batch())
        self.optimizer.step()
        self.step += 1
        if self.config.device.startswith("cuda"):
            self.peak_gpu_mb = max(
                self.peak_gpu_mb, torch.cuda.max_memory_allocated(self.config.device) / 2**20
            )
        return losses

    @torch.no_grad()
    def validate(self):
        losses = self.losses(*self.validation)
        if not torch.isfinite(losses).all().item():
            raise FloatingPointError("Non-finite validation loss")
        return losses

    def log(self, train_losses):
        train, val = train_losses.detach().cpu().tolist(), self.validate().cpu().tolist()
        for i, pred in enumerate(self.pred_types):
            self.histories[pred]["train"].append((self.step, train[i]))
            self.histories[pred]["val"].append((self.step, val[i]))
            if self.config.log_grad_norms and self.last_grad_norms is not None:
                self.histories[pred]["grad_norm"].append((self.step, self.last_grad_norms[i]))
        return train, val

    def model(self, index):
        with preserved_rng():
            result = Model(self.D, **_model_kwargs(self.config)).to(self.config.device)
        state = {k: p[index].detach() for k, p in self.params.items()}
        state.update({k: b[index].detach() for k, b in self.buffers.items()})
        result.load_state_dict(state)
        return result

    def checkpoint(self):
        payload = dict(
            version=self.config.pipeline_version,
            signature=signature(self.config),
            settings=scientific_settings(self.config),
            D=self.D,
            seed=self.seed,
            step=self.step,
            params=cpu_tree(self.params),
            buffers=cpu_tree(self.buffers),
            optimizer=cpu_tree(self.optimizer.state_dict()),
            projection=self.P.detach().cpu(),
            histories=copy.deepcopy(self.histories),
            elapsed_seconds=self.elapsed_seconds,
            train_elapsed_seconds=self.train_elapsed_seconds,
            peak_gpu_mb=self.peak_gpu_mb,
            plan=dict(self.plan),
            hardware=hardware_info(self.config),
        )
        if self.config.pipeline_version == 1:
            payload["validation_rng"] = cpu_tree(self.validation_rng)
            payload["rng"] = cpu_tree(capture_rng())
        else:
            payload["train_rng"] = cpu_tree(self.train_generator.get_state())
        return payload

    def restore(self, checkpoint):
        if checkpoint["signature"] != signature(self.config) or (checkpoint["D"], checkpoint["seed"]) != (
            self.D,
            self.seed,
        ):
            raise ValueError("Incompatible checkpoint")
        with torch.no_grad():
            for name, p in self.params.items():
                p.copy_(checkpoint["params"][name])
            for name, b in self.buffers.items():
                b.copy_(checkpoint["buffers"][name])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        for group in self.optimizer.param_groups:
            group["fused"] = self.plan["fused"]
        self.P = checkpoint["projection"].to(self.config.device)
        if self.config.pipeline_version == 1:
            self.validation_rng = checkpoint["validation_rng"]
            restore_rng(self.validation_rng)
            self.validation = self.draw_validation()
            restore_rng(checkpoint["rng"])
        else:
            self.validation = self.draw_validation()
            self.train_generator.set_state(checkpoint["train_rng"].cpu())
        self.step, self.histories = checkpoint["step"], copy.deepcopy(checkpoint["histories"])
        self.elapsed_seconds = checkpoint["elapsed_seconds"]
        # Historical checkpoints without train_elapsed_seconds remain unavailable (None/N/A).
        self.train_elapsed_seconds = checkpoint.get("train_elapsed_seconds", None)
        self.peak_gpu_mb = checkpoint["peak_gpu_mb"]


@torch.no_grad()
def finish_group(trainer):
    config = trainer.config
    sample_key = projected_samples_key(config.distribution)
    metric_name = quality_metric(config)
    P_cpu = trainer.P.detach().cpu()
    d_lin = P_cpu.shape[1]

    if config.pipeline_version == 1:
        with preserved_rng():
            torch.random.default_generator.manual_seed(SEED + 100000)
            true = sample_underlying_data(1, d=d_lin, device="cpu", config=config)[0]
            independent = sample_underlying_data(1, d=d_lin, device="cpu", config=config)[0]
            baseline = sliced_wasserstein_1(independent, true)
            initial = torch.randn(
                1,
                config.num_points,
                trainer.D,
                generator=torch.Generator(device="cpu").manual_seed(trainer.seed),
            )
            records = {}
            for i, pred in enumerate(trainer.pred_types):
                model = trainer.model(i)
                with torch.autocast(device_type=config.device.split(":")[0], enabled=False):
                    ambient = sample_heun(
                        model,
                        trainer.D,
                        num_steps=config.sampling_steps,
                        pred_type=pred,
                        device=config.device,
                        t_start=config.sampling_t_start,
                        initial_noise=initial,
                        num_samples=config.num_points,
                        denominator_eps=config.sampling_denominator_eps,
                    ).cpu()
                projected = project_back_to_2d(ambient, P_cpu)
                records[pred] = dict(
                    seed=trainer.seed,
                    D=trainer.D,
                    prediction=pred,
                    step=trainer.step,
                    **{sample_key: projected},
                    samples_D=ambient,
                    model_state_dict=cpu_tree(model.state_dict()),
                    histories=copy.deepcopy(trainer.histories[pred]),
                    metrics={
                        metric_name: sliced_wasserstein_1(projected, true),
                        "off_plane_RMS": off_plane_rms(ambient, P_cpu),
                        "real_vs_real_W1": baseline,
                    },
                )
                del model
        return dict(
            version=1,
            signature=signature(config),
            D=trainer.D,
            seed=trainer.seed,
            step=trainer.step,
            records=records,
            projection=P_cpu,
            settings=scientific_settings(config),
            hardware=hardware_info(config),
            plan=dict(trainer.plan),
        )

    # v2 standardized evaluation using separate isolated RNG streams for denoising & generation.
    denoise_gen = make_generator(stream_seed(trainer.seed, "test_denoise", trainer.D), device="cpu")
    _, x_denoise = sample_observations(config.test_samples, P_cpu, device="cpu", config=config, generator=denoise_gen)
    eps_denoise = torch.randn(config.test_samples, trainer.D, generator=denoise_gen)
    t_denoise = sample_t(
        config.test_samples,
        mu=config.time_mu,
        sigma=config.time_sigma,
        t_min=config.t_min,
        t_max=config.t_max,
        mode=config.t_range_mode,
        device="cpu",
        generator=denoise_gen,
    )

    gen_eval_gen = make_generator(stream_seed(trainer.seed, "test_gen_ref", trainer.D), device="cpu")
    true_gen = sample_underlying_data(
        config.generated_samples, d=d_lin, device="cpu", config=config, D=trainer.D, generator=gen_eval_gen
    )
    independent_gen = sample_underlying_data(
        config.generated_samples, d=d_lin, device="cpu", config=config, D=trainer.D, generator=gen_eval_gen
    )
    baseline = sliced_wasserstein_1(independent_gen, true_gen)
    # Seed initial generation noise directly with trainer.seed so resample_saved(..., seed=seed) matches.
    initial_noise = torch.randn(
        config.generated_samples, trainer.D, generator=torch.Generator(device="cpu").manual_seed(trainer.seed)
    )

    records = {}
    for i, pred in enumerate(trainer.pred_types):
        model = trainer.model(i)
        with torch.autocast(device_type=config.device.split(":")[0], enabled=False):
            ambient = sample_heun(
                model,
                trainer.D,
                num_steps=config.sampling_steps,
                pred_type=pred,
                device=config.device,
                t_start=config.sampling_t_start,
                initial_noise=initial_noise,
                num_samples=config.generated_samples,
                denominator_eps=config.sampling_denominator_eps,
                chunk_size=config.eval_batch_size,
            ).cpu()
        projected = project_back_to_2d(ambient, P_cpu)

        denoise = denoising_metrics(
            model,
            x_denoise,
            eps_denoise,
            t_denoise,
            P_cpu,
            pred,
            batch_size=config.eval_batch_size,
            denominator_eps=config.sampling_denominator_eps,
        )
        per_t = per_timestep_denoising_metrics(
            model,
            x_denoise,
            eps_denoise,
            config.denoising_eval_times,
            P_cpu,
            pred,
            hidden_dim=config.hidden_dim,
            batch_size=config.eval_batch_size,
            denominator_eps=config.sampling_denominator_eps,
        )
        spectrum = output_weight_spectrum(model, P_cpu)
        bounds = theoretical_rank_bounds(
            trainer.D, d_lin, config.hidden_dim, pred, config.denoising_eval_times
        )
        gen_ortho_energy = orthogonal_residual_energy(ambient, P_cpu)
        gen_in_energy = in_subspace_energy(ambient, P_cpu)

        metrics = {
            metric_name: sliced_wasserstein_1(projected, true_gen),
            "real_vs_real_W1": baseline,
            "off_plane_RMS": off_plane_rms(ambient, P_cpu),
            "gen_orthogonal_residual_energy": gen_ortho_energy,
            "gen_normalized_orthogonal_residual_energy": gen_ortho_energy / float(trainer.D),
            "gen_orthogonal_energy_frac": gen_ortho_energy / max(gen_ortho_energy + gen_in_energy, 1e-12),
            "gen_in_subspace_energy": gen_in_energy,
            "gen_subspace_energy_ratio": gen_in_energy / float(trainer.D),
            **denoise,
            "denoise_normalized_orthogonal_residual_energy": denoise["denoise_orthogonal_residual_energy"] / float(trainer.D),
            **spectrum["summary"],
            "mean_theoretical_v_mse_bound": bounds["mean_theoretical_v_mse_bound"],
            "mean_theoretical_x_nmse_bound": bounds["mean_theoretical_x_nmse_bound"],
            "parameter_count": model_parameter_count(model),
        }
        if config.distribution == "fourier":
            metrics.update(fourier_geometry_metrics(ambient, projected, P_cpu, config))
        records[pred] = dict(
            seed=trainer.seed,
            D=trainer.D,
            prediction=pred,
            step=trainer.step,
            **{sample_key: projected},
            samples_D=ambient,
            model_state_dict=cpu_tree(model.state_dict()),
            histories=copy.deepcopy(trainer.histories[pred]),
            metrics=metrics,
            per_timestep=per_t,
            singular_values=spectrum,
        )
        del model

    return dict(
        version=config.pipeline_version,
        signature=signature(config),
        D=trainer.D,
        seed=trainer.seed,
        step=trainer.step,
        records=records,
        projection=P_cpu,
        settings=scientific_settings(config),
        hardware=hardware_info(config),
        plan=dict(trainer.plan),
    )
