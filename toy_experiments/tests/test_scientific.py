"""Scientific correctness, standardization, RNG isolation, and metric tests."""

import math
from dataclasses import replace

import matplotlib
import pandas as pd
import torch

matplotlib.use("Agg")

from toy_experiments.config import (
    E0_DIMENSIONS,
    E1_HARMONICS,
    E2_INTRINSIC_DIMS,
    E2_SKIP_MODES,
    E2_TIME_SKIP_MODES,
    TARGET_OPTIMAL_SKIP_SIGNS,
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
from toy_experiments.plotting import (
    final_validation_losses,
    plot_e0_clean_nmse_vs_timestep,
    plot_e0_generation_metrics,
    plot_e0_spiral_grid,
    plot_e0_val_velocity_mse,
    plot_e2_intrinsic_summary,
    plot_e2_skip_coefficients,
)
from toy_experiments.reporting import paired_prediction_gaps
from toy_experiments.run_experiments import (
    build_e2_configs,
    build_e2_intrinsic_configs,
    combine_e2_outputs,
    extend_e2_configs,
    run_e2_intrinsic_sweep,
    run_e2_sweep,
    stage_configs,
)
from toy_experiments.sampling import resample_saved
from toy_experiments.sweep import run_sweep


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


def test_e0_report_plotting_helpers(tmp_path):
    histories = pd.DataFrame(
        [
            {"seed": 42, "D": 2, "prediction": "x-pred", "kind": "train", "step": 1, "loss": 5.0},
            {"seed": 42, "D": 2, "prediction": "x-pred", "kind": "val", "step": 1, "loss": 2.0},
            {"seed": 42, "D": 2, "prediction": "x-pred", "kind": "val", "step": 10, "loss": 1.5},
            {"seed": 43, "D": 2, "prediction": "x-pred", "kind": "val", "step": 10, "loss": 1.7},
            {"seed": 42, "D": 256, "prediction": "eps-pred", "kind": "val", "step": 10, "loss": 11.0},
        ]
    )
    agg = final_validation_losses(histories)
    row = agg[(agg["D"] == 2) & (agg["prediction"] == "x-pred")].iloc[0]
    assert row["step_max"] == 10
    assert row["seed_count"] == 2
    assert math.isclose(row["val_loss_mean"], 1.6)

    per_t = pd.DataFrame(
        [
            {"seed": s, "D": D, "prediction": pred, "t": t, "converted_x_nmse": val}
            for s in (42, 43)
            for D in (2, 16, 256)
            for pred, base in (("x-pred", 0.1), ("v-pred", 0.3), ("eps-pred", 2.0))
            for t in (0.1, 0.5, 0.9)
            for val in (base * (1.0 - t) + (0.01 if s == 42 else 0.02),)
        ]
    )
    summary = pd.DataFrame(
        [
            {
                "D": D,
                "prediction": pred,
                "sliced_W1_2d_mean": 0.1 * D / 10.0,
                "sliced_W1_2d_std": 0.02,
                "real_vs_real_W1_mean": 0.02 * math.sqrt(D),
                "off_plane_RMS_mean": 1e-8 if D == 2 else 0.2 * math.sqrt(D),
                "off_plane_RMS_std": 1e-9 if D == 2 else 0.01,
            }
            for D in (2, 16, 256)
            for pred in ("x-pred", "v-pred", "eps-pred")
        ]
    )
    cfg = replace(experiment_preset("e0_spiral"), dimensions=(2, 16, 256), device="cpu", output_dir=str(tmp_path))
    results = {
        (42, D, pred): {"samples_2d": torch.randn(32, 2) * math.sqrt(D)}
        for D in cfg.dimensions
        for pred in cfg.prediction_types
    }
    fig_dir = tmp_path / "figures"
    plot_e0_spiral_grid(results, cfg, seed=42, save_dir=fig_dir)
    plot_e0_val_velocity_mse(histories, save_dir=fig_dir)
    plot_e0_clean_nmse_vs_timestep(per_t, save_dir=fig_dir)
    plot_e0_generation_metrics(summary, save_dir=fig_dir)
    # Single D=2 edge case must also render cleanly without failing on empty D>2 subset.
    plot_e0_generation_metrics(summary[summary["D"] == 2], save_dir=fig_dir, filename="fig4_d2_only.png")

    for name in (
        "figure_1_generated_spirals.png",
        "figure_2_val_velocity_mse.png",
        "figure_3_clean_nmse_vs_timestep.png",
        "figure_4_wasserstein_and_off_subspace_rms.png",
        "fig4_d2_only.png",
    ):
        assert (fig_dir / name).is_file()


def test_skip_connection_variants_and_signature_compat(tmp_path):
    base = SweepConfig(dimensions=(16,), device="cpu")
    assert signature(base) == signature(replace(base, skip_mode="none"))
    sigs = {
        mode: signature(replace(base, skip_mode=mode))
        for mode in ("none", "identity", "learned_t", "neg_inv_1mt", "target_optimal_t")
    }
    assert len(set(sigs.values())) == 5

    e2_pilot = stage_configs("e2_pilot", output_root=tmp_path)["e2"]
    e2_full = stage_configs("e2", output_root=tmp_path)["e2"]
    assert tuple(e2_pilot.keys()) == E2_SKIP_MODES
    assert sum(len(c.dimensions) * len(c.seeds) * len(c.prediction_types) for c in e2_pilot.values()) == 6
    assert sum(len(c.dimensions) * len(c.seeds) * len(c.prediction_types) for c in e2_full.values()) == 30

    z = torch.randn(5, 16)
    t = torch.tensor([0.1, 0.3, 0.5, 0.8, 0.99])
    models = {
        mode: Model(16, skip_mode=mode, init_generator=torch.Generator(device="cpu").manual_seed(7))
        for mode in ("none", "identity", "learned_t", "neg_inv_1mt")
    }
    models["target_optimal_v"] = Model(
        16,
        skip_mode="target_optimal_t",
        skip_sign=TARGET_OPTIMAL_SKIP_SIGNS["v-pred"],
        skip_denominator_eps=0.05,
        init_generator=torch.Generator(device="cpu").manual_seed(7),
    )
    models["target_optimal_eps"] = Model(
        16,
        skip_mode="target_optimal_t",
        skip_sign=TARGET_OPTIMAL_SKIP_SIGNS["eps-pred"],
        skip_denominator_eps=0.05,
        init_generator=torch.Generator(device="cpu").manual_seed(7),
    )
    models["target_optimal_x"] = Model(
        16,
        skip_mode="target_optimal_t",
        skip_sign=TARGET_OPTIMAL_SKIP_SIGNS["x-pred"],
        skip_denominator_eps=0.05,
        init_generator=torch.Generator(device="cpu").manual_seed(7),
    )
    for key in ("identity", "learned_t", "neg_inv_1mt", "target_optimal_v", "target_optimal_eps", "target_optimal_x"):
        for p_base, p_skip in zip(models["none"].net.parameters(), models[key].net.parameters()):
            torch.testing.assert_close(p_base, p_skip, rtol=0, atol=0)
    with torch.no_grad():
        g_out = models["none"](z, t)
        torch.testing.assert_close(models["identity"](z, t), g_out + z, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(models["learned_t"](z, t), g_out + z, rtol=1e-6, atol=1e-6)
        inv_1mt = 1.0 / (1.0 - t[:, None]).clamp_min(0.05)
        assert math.isclose(inv_1mt[-1, 0].item(), 20.0, rel_tol=1e-5)
        torch.testing.assert_close(models["neg_inv_1mt"](z, t), g_out - z * inv_1mt, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(models["target_optimal_v"](z, t), g_out - z * inv_1mt, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(models["target_optimal_eps"](z, t), g_out + z * inv_1mt, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(models["target_optimal_x"](z, t), g_out, rtol=1e-6, atol=1e-6)
        assert len(output_weight_spectrum(models["learned_t"], torch.eye(16, 2))["singular_values"]) == 16

    cfgs = build_e2_configs(
        skip_modes=("none", "identity"),
        dimensions=(16,),
        seeds=(42,),
        steps=2,
        batch_size=4,
        val_samples=8,
        test_samples=8,
        generated_samples=8,
        eval_batch_size=8,
        denoising_eval_times=(0.5, 0.99),
        milestone_steps=(),
        sampling_steps=2,
        log_every=1,
        checkpoint_every=1,
        benchmark_warmup=0,
        benchmark_steps=1,
        benchmark_repeats=1,
        device="cpu",
        output_root=tmp_path / "e2_skip",
    )
    time_cfgs = extend_e2_configs(cfgs, skip_modes=E2_TIME_SKIP_MODES)
    assert tuple(time_cfgs.keys()) == E2_TIME_SKIP_MODES
    assert time_cfgs["learned_t"].steps == 2

    base_out = run_e2_sweep(cfgs, tmp_path / "e2_skip", csv_prefix="sweep")
    time_out = run_e2_sweep(time_cfgs, tmp_path / "e2_skip", csv_prefix="time_sweep")
    combined = combine_e2_outputs(base_out, time_out, output_root=tmp_path / "e2_skip")

    for mode, cfg in {**cfgs, **time_cfgs}.items():
        out = combined["outputs"][mode]
        result_file = tmp_path / "e2_skip" / f"skip_{mode}" / "seed_42" / "dimension_16" / "result.pt"
        for pred in cfg.prediction_types:
            rec = out["results"][(42, 16, pred)]
            draws = resample_saved(result_file, pred, seed=42, num_samples=8, num_steps=2)
            torch.testing.assert_close(draws["samples_D"], rec["samples_D"], rtol=0, atol=0)
        if mode == "learned_t":
            # Verify learned_t updates skip_net weights away from the initial identity state.
            bias_v = out["results"][(42, 16, "v-pred")]["model_state_dict"]["skip_net.2.bias"].item()
            assert not math.isclose(bias_v, 1.0, abs_tol=1e-7)

    per_t = combined["per_timestep"]
    assert set(per_t["skip_mode"]) == {"none", "identity", "learned_t", "target_optimal_t"}
    assert "skip_coeff" in per_t.columns
    for pred, expected_05, expected_99 in (("x-pred", 0.0, 0.0), ("v-pred", -2.0, -20.0), ("eps-pred", 2.0, 20.0)):
        sub = per_t[(per_t["skip_mode"] == "target_optimal_t") & (per_t["prediction"] == pred)].set_index("t")
        assert math.isclose(sub.loc[0.5, "skip_coeff"], expected_05, rel_tol=1e-6, abs_tol=1e-6)
        assert math.isclose(sub.loc[0.99, "skip_coeff"], expected_99, rel_tol=1e-5, abs_tol=1e-5)
    assert (per_t.loc[per_t["skip_mode"] == "none", "skip_coeff"] == 0.0).all()
    assert (per_t.loc[per_t["skip_mode"] == "identity", "skip_coeff"] == 1.0).all()

    plot_e2_skip_coefficients(per_t, save_dir=tmp_path / "e2_skip" / "figures")
    assert (tmp_path / "e2_skip" / "figures" / "e2_learned_skip_coeffs.png").is_file()


def test_e2_intrinsic_dim_reuse_and_paired_gaps(tmp_path):
    e2i_full = stage_configs("e2_intrinsic", output_root=tmp_path)["e2_intrinsic"]
    e2i_pilot = stage_configs("e2_intrinsic_pilot", output_root=tmp_path)["e2_intrinsic"]
    e2i_conv = stage_configs("e2_intrinsic_convergence", output_root=tmp_path)["e2_intrinsic"]
    assert tuple(e2i_full.keys()) == E2_INTRINSIC_DIMS
    assert sum(len(c.dimensions) * len(c.seeds) * len(c.prediction_types) for c in e2i_full.values()) == 70
    assert sum(len(c.dimensions) * len(c.seeds) * len(c.prediction_types) for d, c in e2i_full.items() if d > 1) == 60
    assert sum(len(c.dimensions) * len(c.seeds) * len(c.prediction_types) for c in e2i_pilot.values()) == 6
    assert tuple(e2i_conv.keys()) == (1, 64) and e2i_conv[64].steps == 40000
    assert "e2_intrinsic" in stage_configs("smoke", output_root=tmp_path)
    assert "e2_intrinsic" in stage_configs("convergence", output_root=tmp_path)

    # Verify paired_prediction_gaps computes v - x (positive = x-pred advantage) and x - v across matched seeds.
    synthetic_quality = pd.DataFrame(
        [
            {"d": 1, "D": 64, "seed": 42, "prediction": "x-pred", "heldout_velocity_mse": 0.2, "converted_x_nmse": 0.1},
            {"d": 1, "D": 64, "seed": 42, "prediction": "v-pred", "heldout_velocity_mse": 0.8, "converted_x_nmse": 0.5},
            {"d": 1, "D": 64, "seed": 43, "prediction": "x-pred", "heldout_velocity_mse": 0.4, "converted_x_nmse": 0.2},
            {"d": 1, "D": 64, "seed": 43, "prediction": "v-pred", "heldout_velocity_mse": 1.2, "converted_x_nmse": 0.8},
            {"d": 4, "D": 64, "seed": 42, "prediction": "x-pred", "heldout_velocity_mse": 0.6, "converted_x_nmse": 0.3},
        ]
    )
    gaps = paired_prediction_gaps(synthetic_quality)
    assert list(gaps["d"]) == [1]
    row = gaps.iloc[0]
    assert row["seed_count"] == 2
    assert math.isclose(row["heldout_velocity_mse_v_minus_x_mean"], 0.7)
    assert math.isclose(row["heldout_velocity_mse_x_minus_v_mean"], -0.7)
    assert math.isclose(row["converted_x_nmse_v_minus_x_mean"], 0.5)

    # Verify read-only E1 baseline reuse leaves source files untouched while combining d=1 and d=4.
    e1_k16_dir = tmp_path / "e1_src" / "K_16"
    tiny_kw = dict(
        dimensions=(64,),
        seeds=(42,),
        steps=2,
        batch_size=4,
        val_samples=8,
        test_samples=8,
        generated_samples=8,
        eval_batch_size=8,
        denoising_eval_times=(0.5,),
        milestone_steps=(2,),
        sampling_steps=2,
        log_every=1,
        checkpoint_every=1,
        benchmark_warmup=0,
        benchmark_steps=1,
        benchmark_repeats=1,
        device="cpu",
    )
    e1_cfg = replace(experiment_preset("e1_fourier"), harmonics=16, output_dir=str(e1_k16_dir), **tiny_kw)
    run_sweep(e1_cfg)
    before_mtimes = {p.relative_to(e1_k16_dir): p.stat().st_mtime_ns for p in e1_k16_dir.rglob("*") if p.is_file()}

    cfgs = build_e2_intrinsic_configs(
        intrinsic_dims=(1, 4),
        harmonics=16,
        output_root=tmp_path / "e2_intrinsic",
        **tiny_kw,
    )
    assert signature(e1_cfg) == signature(cfgs[1])
    out = run_e2_intrinsic_sweep(cfgs, tmp_path / "e2_intrinsic", e1_source_dir=e1_k16_dir)
    after_mtimes = {p.relative_to(e1_k16_dir): p.stat().st_mtime_ns for p in e1_k16_dir.rglob("*") if p.is_file()}

    assert out["reused_sources"] == {1: e1_k16_dir}
    assert after_mtimes == before_mtimes
    assert not (tmp_path / "e2_intrinsic" / "d_1").exists()
    assert out["coverage"]["status"].eq("complete").all()
    assert set(out["quality"]["d"]) == {1, 4}
    assert set(out["paired_gaps"]["d"]) == {1, 4}
    assert (tmp_path / "e2_intrinsic" / "sweep_paired_gaps.csv").is_file()

    fig_dir = tmp_path / "e2_intrinsic" / "figures"
    plot_e2_intrinsic_summary(
        out["summary"],
        paired_gaps_df=out["paired_gaps"],
        per_t_df=out["per_timestep"],
        save_dir=fig_dir,
        D=64,
        harmonics=16,
    )
    for fig_name in (
        "e2_intrinsic_primary_gaps.png",
        "e2_intrinsic_scaling.png",
        "e2_intrinsic_per_timestep_nmse.png",
    ):
        assert (fig_dir / fig_name).is_file()
