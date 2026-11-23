"""Paired independent training, vectorized execution, and resumable optimizer state."""

import copy

import torch
from torch import nn
import torch.nn.functional as F
from torch.func import functional_call, stack_module_state

from .config import (
    PRED_TYPES,
    SEED,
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
from .metrics import off_plane_rms, sliced_wasserstein_1
from .model import Model
from .runtime import capture_rng, cpu_tree, preserved_rng, restore_rng, seed_all, synchronize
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
    key = (D, config.device, mode, bool(compiled))
    if key not in _FORWARD_CACHE:
        stateless = copy.deepcopy(base_model).to("meta")
        def one_model(params, buffers, z, t):
            return functional_call(stateless, (params, buffers), (z, t))
        fn = (torch.vmap(one_model, in_dims=(0, 0, None, None))
              if mode == "vectorized" else one_model)
        if compiled:
            fn = torch.compile(fn, mode="default", fullgraph=True, dynamic=False)
        _FORWARD_CACHE[key] = fn
    return _FORWARD_CACHE[key]

def eager_plan(config, mode="sequential", microbatch=None):
    return dict(mode=mode, compiled=False, microbatch=microbatch or config.batch_size,
                fused=fused_adam_supported(config))

class GroupTrainer:
    """Three independent Adam trajectories sharing the original random draws."""
    def __init__(self, config, D, seed, plan):
        apply_config(config)
        self.config, self.D, self.seed = config, D, seed
        self.plan = dict(plan)
        self.step = 0
        self.elapsed_seconds = 0.0
        self.peak_gpu_mb = 0.0
        self.histories = {p: {"train": [], "val": []} for p in PRED_TYPES}
        list(_batch_slices(config.batch_size, self.plan["microbatch"]))
        seed_all(seed)
        width = feature_dimension(config)
        if config.distribution == "swiss_roll":
            # A shared ambient basis keeps the Swiss-roll subspaces nested as d grows.
            self.P = make_projection(D, D)[:, :width].contiguous().to(config.device)
        else:
            self.P = make_projection(D, width, device=config.device)
        # One initialization, then exact copies: matches reseeding each original run.
        template = Model(D, hidden_dim=256).to(config.device, dtype=torch.float32)
        models = [copy.deepcopy(template) for _ in PRED_TYPES]
        self.params, self.buffers = stack_module_state(models)
        self.forward = get_forward(template, D, config, self.plan["mode"], self.plan["compiled"])
        self.forward_eval = get_forward(template, D, config, self.plan["mode"], False)
        self.optimizer = torch.optim.Adam(self.params.values(), lr=config.lr,
            weight_decay=config.weight_decay, betas=(0.9, 0.95), fused=self.plan["fused"])
        self.validation_rng = capture_rng()
        self.validation = self.draw_batch()

    def draw_batch(self):
        _, x = sample_observations(self.config.batch_size, self.P, self.config.device, config=self.config)
        noise = torch.randn_like(x)
        t = sample_t(self.config.batch_size * self.config.num_points,
                     device=self.config.device).reshape(self.config.batch_size, self.config.num_points)
        return x, noise, t

    def one_prediction(self, index, z, t, forward=None):
        params = {k: p[index] for k, p in self.params.items()}
        buffers = {k: b[index] for k, b in self.buffers.items()}
        return (forward or self.forward)(params, buffers, z, t)

    def losses(self, x, noise, t, backward=False):
        total = x.new_zeros(3)
        forward = self.forward if backward else self.forward_eval
        with torch.autocast(device_type=self.config.device.split(":")[0], enabled=False):
            for part in _batch_slices(x.shape[0], self.plan["microbatch"]):
                xp, ep, tp = x[part], noise[part], t[part]
                weight = (part.stop - part.start) / x.shape[0]
                z = tp[..., None] * xp + (1 - tp[..., None]) * ep
                target = xp - ep
                if self.plan["mode"] == "vectorized":
                    outputs = forward(self.params, self.buffers, z, tp)
                    losses = torch.stack([F.mse_loss(
                        _prediction_to_velocity(outputs[i], z, tp, pred), target)
                        for i, pred in enumerate(PRED_TYPES)])
                    if backward:
                        # A mean across models would incorrectly divide every gradient by 3.
                        (weight * losses.sum()).backward()
                    total += weight * losses.detach()
                else:
                    # Free each model's activation graph before evaluating the next one.
                    for i, pred in enumerate(PRED_TYPES):
                        out = self.one_prediction(i, z, tp, forward)
                        loss = F.mse_loss(_prediction_to_velocity(out, z, tp, pred), target)
                        if backward:
                            (weight * loss).backward()
                        total[i] += weight * loss.detach()
        return total

    def accumulate(self, batch):
        self.optimizer.zero_grad(set_to_none=True)
        losses = self.losses(*batch, backward=True)
        checks = [torch.isfinite(losses).all()]
        checks.extend(torch.isfinite(p.grad).all() for p in self.params.values() if p.grad is not None)
        # One host synchronization for all losses/gradients; no per-parameter .item().
        if not torch.stack(checks).all().item():
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(f"Non-finite loss/gradient at seed={self.seed}, D={self.D}, step={self.step + 1}")
        return losses

    def train_step(self):
        losses = self.accumulate(self.draw_batch())
        self.optimizer.step()
        self.step += 1
        if self.config.device.startswith("cuda"):
            self.peak_gpu_mb = max(self.peak_gpu_mb, torch.cuda.max_memory_allocated(self.config.device) / 2**20)
        return losses

    @torch.no_grad()
    def validate(self):
        losses = self.losses(*self.validation)
        if not torch.isfinite(losses).all().item():
            raise FloatingPointError("Non-finite validation loss")
        return losses

    def log(self, train_losses):
        train, val = train_losses.detach().cpu().tolist(), self.validate().cpu().tolist()
        for i, pred in enumerate(PRED_TYPES):
            self.histories[pred]["train"].append((self.step, train[i]))
            self.histories[pred]["val"].append((self.step, val[i]))
        return train, val

    def model(self, index):
        # Construction must not advance the training RNG stream.
        with preserved_rng():
            result = Model(self.D, hidden_dim=256).to(self.config.device)
        state = {k: p[index].detach() for k, p in self.params.items()}
        state.update({k: b[index].detach() for k, b in self.buffers.items()})
        result.load_state_dict(state)
        return result

    def checkpoint(self):
        return dict(version=1, signature=signature(self.config), settings=scientific_settings(self.config),
                    D=self.D, seed=self.seed, step=self.step, params=cpu_tree(self.params),
                    buffers=cpu_tree(self.buffers), optimizer=cpu_tree(self.optimizer.state_dict()),
                    projection=self.P.detach().cpu(), validation_rng=cpu_tree(self.validation_rng),
                    rng=cpu_tree(capture_rng()), histories=copy.deepcopy(self.histories),
                    elapsed_seconds=self.elapsed_seconds, peak_gpu_mb=self.peak_gpu_mb,
                    plan=dict(self.plan), hardware=hardware_info(self.config))

    def restore(self, checkpoint):
        if checkpoint["signature"] != signature(self.config) or (checkpoint["D"], checkpoint["seed"]) != (self.D, self.seed):
            raise ValueError("Incompatible checkpoint")
        with torch.no_grad():
            for name, p in self.params.items():
                p.copy_(checkpoint["params"][name])
            for name, b in self.buffers.items():
                b.copy_(checkpoint["buffers"][name])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        # Resume an OOM fallback with the newly selected optimizer implementation.
        for group in self.optimizer.param_groups:
            group["fused"] = self.plan["fused"]
        self.P = checkpoint["projection"].to(self.config.device)
        self.validation_rng = checkpoint["validation_rng"]
        restore_rng(self.validation_rng)
        self.validation = self.draw_batch()
        restore_rng(checkpoint["rng"])
        self.step, self.histories = checkpoint["step"], copy.deepcopy(checkpoint["histories"])
        self.elapsed_seconds = checkpoint["elapsed_seconds"]
        self.peak_gpu_mb = checkpoint["peak_gpu_mb"]

@torch.no_grad()
def finish_group(trainer):
    config = trainer.config
    sample_key = projected_samples_key(config.distribution)
    with preserved_rng():
        # Fixed held-out references preserve comparability across dimensions/seeds.
        torch.random.default_generator.manual_seed(SEED + 100000)
        true = sample_underlying_data(1, device="cpu", config=config)[0]
        independent = sample_underlying_data(1, device="cpu", config=config)[0]
        baseline = sliced_wasserstein_1(independent, true)
        initial = torch.randn(1, config.num_points, trainer.D,
                              generator=torch.Generator(device="cpu").manual_seed(trainer.seed))
        records = {}
        for i, pred in enumerate(PRED_TYPES):
            model = trainer.model(i)
            with torch.autocast(device_type=config.device.split(":")[0], enabled=False):
                ambient = sample_heun(model, trainer.D, num_steps=config.sampling_steps,
                    pred_type=pred, device=config.device, initial_noise=initial, num_points=config.num_points).cpu()
            projected = project_back_to_2d(ambient, trainer.P.cpu())
            records[pred] = dict(seed=trainer.seed, D=trainer.D, prediction=pred,
                step=trainer.step, **{sample_key: projected}, samples_D=ambient,
                model_state_dict=cpu_tree(model.state_dict()), histories=copy.deepcopy(trainer.histories[pred]),
                metrics={quality_metric(config): sliced_wasserstein_1(projected, true),
                         "off_plane_RMS": off_plane_rms(ambient, trainer.P), "real_vs_real_W1": baseline})
            del model
    return dict(version=1, signature=signature(config), D=trainer.D, seed=trainer.seed,
                step=trainer.step, records=records, projection=trainer.P.detach().cpu(),
                settings=scientific_settings(config),
                hardware=hardware_info(config), plan=dict(trainer.plan))
