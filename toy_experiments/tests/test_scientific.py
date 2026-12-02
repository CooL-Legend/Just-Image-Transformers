"""Scientific correctness, standardization, RNG isolation, and metric tests."""

import math
from dataclasses import replace

import torch

from toy_experiments.config import (
    E0_DIMENSIONS,
    E1_HARMONICS,
    SweepConfig,
    experiment_preset,
    signature,
)
from toy_experiments.data import make_projection, sample_observations, sample_underlying_data, signal_scale
from toy_experiments.grouped import GroupTrainer, eager_plan, finish_group
from toy_experiments.losses import sample_t
from toy_experiments.metrics import (
    denoising_metrics,
    output_weight_spectrum,
    theoretical_rank_bounds,
)
from toy_experiments.model import Model
from toy_experiments.run_experiments import stage_configs


def test_standardized_defaults_and_experiment_counts():
    cfg = SweepConfig()
    assert cfg.pipeline_version == 2
    assert cfg.dimensions == (512,)
    assert cfg.hidden_dim == 256
    assert cfg.hidden_layers == 4
    assert cfg.activation == "relu"
    assert cfg.hidden_init == "kaiming_uniform"
    assert cfg.output_init == "xavier_uniform"
    assert cfg.bias_init == "zeros"
    assert cfg.lr == 2e-4
    assert cfg.betas == (0.9, 0.95)
    assert cfg.weight_decay == 0.0
    assert cfg.batch_size == 512
    assert cfg.steps == 20000
    assert cfg.val_samples == 10000
    assert cfg.test_samples == 10000
    assert cfg.generated_samples == 10000
    assert cfg.time_mu == -0.8
    assert cfg.time_sigma == 0.8
    assert (cfg.t_min, cfg.t_max, cfg.t_range_mode) == (0.05, 0.95, "reject")
    assert (cfg.sampling_t_start, cfg.sampling_steps) == (0.0, 50)
    assert cfg.seeds == (42, 43, 44, 45, 46)

    e0 = stage_configs("e0")["e0"]
    assert e0.dimensions == E0_DIMENSIONS
    assert e0.prediction_types == ("x-pred", "v-pred", "eps-pred")
    assert len(e0.dimensions) * len(e0.seeds) * len(e0.prediction_types) == 105

    e1_bundle = stage_configs("e1")["e1"]
    assert tuple(e1_bundle.keys()) == E1_HARMONICS
    total_e1 = sum(
        len(c.dimensions) * len(c.seeds) * len(c.prediction_types) for c in e1_bundle.values()
    )
    assert total_e1 == 90
    assert all(c.prediction_types == ("x-pred", "v-pred") for c in e1_bundle.values())


def test_orthonormal_and_nested_per_seed_projections():
    for D in E0_DIMENSIONS:
        P = make_projection(D, 2, seed=42, nested=True, per_seed=True)
        torch.testing.assert_close(P.T @ P, torch.eye(2), atol=1e-5, rtol=1e-5)

    for seed in (42, 43):
        P_full = make_projection(512, 2 * 256, seed=seed, nested=True, per_seed=True)
        torch.testing.assert_close(P_full.T @ P_full, torch.eye(512), atol=1e-4, rtol=1e-4)
        for K in E1_HARMONICS:
            P_k = make_projection(512, 2 * K, seed=seed, nested=True, per_seed=True)
            torch.testing.assert_close(P_k, P_full[:, : 2 * K], rtol=0, atol=0)

    p42 = make_projection(512, 16, seed=42, nested=True, per_seed=True)
    p43 = make_projection(512, 16, seed=43, nested=True, per_seed=True)
    assert not torch.allclose(p42, p43)


def test_signal_energy_normalization_and_population_scaling():
    gen = torch.Generator(device="cpu").manual_seed(123)
    for D in (2, 16, 512):
        e0_cfg = replace(experiment_preset("e0_spiral"), dimensions=(D,))
        P = make_projection(D, 2, seed=42, nested=True, per_seed=True)
        _, x = sample_observations(20000, P, device="cpu", config=e0_cfg, generator=gen)
        norms_sq = x.square().sum(dim=-1)
        mean_energy = norms_sq.mean().item()
        assert abs(mean_energy - D) / D < 0.02
        # Verify population-level constant scaling (norms vary across the spiral, not fixed to sqrt(D)).
        assert norms_sq.std().item() > 0.1 * D

    for K in (1, 8, 64, 256):
        e1_cfg = replace(experiment_preset("e1_fourier"), harmonics=K)
        P = make_projection(512, 2 * K, seed=42, nested=True, per_seed=True)
        _, x = sample_observations(512, P, device="cpu", config=e1_cfg, generator=gen)
        norms_sq = x.square().sum(dim=-1)
        torch.testing.assert_close(norms_sq, torch.full((512,), 512.0), atol=1e-3, rtol=1e-4)


def test_empirical_covariance_rank_and_intrinsic_dimension():
    gen = torch.Generator(device="cpu").manual_seed(77)

    # E0 spiral: covariance rank 2 in D=512, intrinsic 1D curve when noise_std=0.
    e0_cfg = replace(experiment_preset("e0_spiral"), dimensions=(512,), noise_std=0.0)
    P_e0 = make_projection(512, 2, seed=42, nested=True, per_seed=True)
    feat_e0, x_e0 = sample_observations(4096, P_e0, device="cpu", config=e0_cfg, generator=gen)
    centered_e0 = x_e0 - x_e0.mean(dim=0, keepdim=True)
    eig_e0 = torch.linalg.eigvalsh((centered_e0.T @ centered_e0) / len(x_e0)).flip(0)
    assert eig_e0[1].item() > 1.0
    assert eig_e0[2:].abs().max().item() < 1e-4

    # Recover t along the noiseless spiral and verify 1D parametric angle relation.
    unscaled = feat_e0 / signal_scale(e0_cfg, 512)
    r = unscaled.norm(dim=-1)
    t_est = r / e0_cfg.radius
    expected_xy = e0_cfg.spiral_sign * torch.stack(
        (r * torch.cos(2 * math.pi * e0_cfg.turns * t_est), r * torch.sin(2 * math.pi * e0_cfg.turns * t_est)),
        dim=-1,
    )
    torch.testing.assert_close(unscaled, expected_xy, atol=1e-4, rtol=1e-4)

    # E1 Fourier: covariance rank 2K in D=512, intrinsic 1D curve (unit pair radii and phase k*theta_1).
    for K in (1, 4, 16):
        e1_cfg = replace(experiment_preset("e1_fourier"), harmonics=K)
        P_e1 = make_projection(512, 2 * K, seed=42, nested=True, per_seed=True)
        feat_e1, x_e1 = sample_observations(4096, P_e1, device="cpu", config=e1_cfg, generator=gen)
        eig_e1 = torch.linalg.eigvalsh((x_e1.T @ x_e1) / len(x_e1)).flip(0)
        assert eig_e1[2 * K - 1].item() > 0.5 * (512.0 / (2 * K))
        assert eig_e1[2 * K :].abs().max().item() < 1e-4

        unscaled_f = (feat_e1 / signal_scale(e1_cfg, 512)).reshape(-1, K, 2)
        pair_radii = unscaled_f.norm(dim=-1)
        torch.testing.assert_close(pair_radii, torch.full_like(pair_radii, 1.0 / math.sqrt(K)), atol=1e-4, rtol=1e-4)
        theta1 = torch.atan2(unscaled_f[:, 0, 1], unscaled_f[:, 0, 0])
        for k_idx in range(1, K):
            thetak = torch.atan2(unscaled_f[:, k_idx, 1], unscaled_f[:, k_idx, 0])
            phase_err = (1.0 - torch.cos(thetak - (k_idx + 1) * theta1)).max().item()
            assert phase_err < 1e-5


def test_model_initialization_and_truncated_logit_normal_sampling():
    model = Model(D=512, hidden_dim=256, hidden_layers=4, activation="relu")
    linears = [m for m in model.net if isinstance(m, torch.nn.Linear)]
    assert len(linears) == 5
    for idx, layer in enumerate(linears[:-1]):
        fan_in = layer.weight.shape[1]
        bound = math.sqrt(6.0 / fan_in)
        assert layer.weight.abs().max().item() <= bound + 1e-6
        empirical_var = layer.weight.var().item()
        expected_var = 2.0 / fan_in
        assert abs(empirical_var - expected_var) / expected_var < 0.1
        torch.testing.assert_close(layer.bias, torch.zeros_like(layer.bias))
    out = linears[-1]
    fan_in, fan_out = out.weight.shape[1], out.weight.shape[0]
    xavier_var = 2.0 / (fan_in + fan_out)
    assert abs(out.weight.var().item() - xavier_var) / xavier_var < 0.1
    torch.testing.assert_close(out.bias, torch.zeros_like(out.bias))

    gen = torch.Generator(device="cpu").manual_seed(99)
    t = sample_t(100000, mu=-0.8, sigma=0.8, t_min=0.05, t_max=0.95, mode="reject", generator=gen)
    assert t.shape == (100000,)
    assert t.min().item() >= 0.05
    assert t.max().item() <= 0.95
    assert abs(t.median().item() - torch.sigmoid(torch.tensor(-0.8)).item()) < 0.01


def test_isolated_rng_streams_and_signature_step_invariance(tmp_path):
    base = replace(
        experiment_preset("quick_smoke"),
        dimensions=(32,),
        steps=2,
        batch_size=16,
        val_samples=32,
        test_samples=32,
        generated_samples=32,
        eval_batch_size=16,
        denoising_eval_times=(0.2, 0.8),
        output_dir=str(tmp_path / "a"),
    )
    different_eval = replace(base, val_samples=64, test_samples=64, generated_samples=64, output_dir=str(tmp_path / "b"))

    assert signature(base) == signature(replace(base, steps=40000))
    assert signature(base) != signature(different_eval)
    assert signature(base) != signature(replace(base, t_min=0.1))

    t1 = GroupTrainer(base, 32, 42, eager_plan(base, "sequential"))
    t2 = GroupTrainer(different_eval, 32, 42, eager_plan(different_eval, "sequential"))
    torch.testing.assert_close(t1.P, t2.P, rtol=0, atol=0)
    for name in t1.params:
        torch.testing.assert_close(t1.params[name], t2.params[name], rtol=0, atol=0)

    b1 = t1.draw_batch()
    b2 = t2.draw_batch()
    for a, b in zip(b1, b2):
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    t1.train_step()
    result = finish_group(t1)
    for pred in base.prediction_types:
        metrics = result["records"][pred]["metrics"]
        for key in (
            "heldout_velocity_mse",
            "converted_x_nmse",
            "in_subspace_mse",
            "denoise_orthogonal_residual_energy",
            "denoise_normalized_orthogonal_residual_energy",
            "gen_orthogonal_residual_energy",
            "gen_normalized_orthogonal_residual_energy",
            "sv_max",
            "effective_rank",
            "in_subspace_weight_energy_frac",
            "mean_theoretical_v_mse_bound",
        ):
            assert math.isfinite(metrics[key])

    bounds_low = theoretical_rank_bounds(512, 16, 256, "x-pred", (0.5,))
    bounds_high = theoretical_rank_bounds(512, 512, 256, "x-pred", (0.5,))
    bounds_v = theoretical_rank_bounds(512, 16, 256, "v-pred", (0.5,))
    assert bounds_high["mean_theoretical_x_nmse_bound"] > bounds_low["mean_theoretical_x_nmse_bound"]
    assert bounds_v["mean_theoretical_v_mse_bound"] > 0.45
    spec = output_weight_spectrum(t1.model(0), t1.P)
    assert len(spec["singular_values"]) == 32
    dm = denoising_metrics(t1.model(0), b1[0], b1[1], b1[2], t1.P, "x-pred")
    torch.testing.assert_close(
        torch.tensor(dm["converted_x_mse"] * 32),
        torch.tensor(dm["in_subspace_mse"] + dm["denoise_orthogonal_residual_energy"]),
        rtol=1e-5,
        atol=1e-5,
    )
