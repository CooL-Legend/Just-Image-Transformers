"""Numerical, analytical, stress, convergence, parity, and caching tests for E4A Bayes benchmark."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from toy_experiments.bayes import (
    BayesSolverSettings,
    bayes_posterior_exact_rank1,
    bayes_predict_features,
    build_e4a_datasets,
    evaluate_models_against_bayes,
    reconstruct_heldout_batch,
    run_e4a_bayes_benchmark,
)
from toy_experiments.config import E1_HARMONICS, E2_INTRINSIC_DIMS, SEEDS, SweepConfig, experiment_preset, scientific_settings, signature
from toy_experiments.data import make_projection, sample_observations
from toy_experiments.losses import sample_t
from toy_experiments.model import Model
from toy_experiments.runtime import make_generator, stream_seed


def test_e4a_config_deduplication_and_priority():
    specs = build_e4a_datasets()
    assert len(specs) == 15  # 7 E2 + 9 E1 minus shared (K=64, d=1)
    keys = list(specs.keys())
    # E2 intrinsic-dimension sweep must be prioritized first.
    assert keys[:7] == [(64, d) for d in E2_INTRINSIC_DIMS]
    assert specs[(64, 1)]["sweeps"] == ["e2", "e1"]
    assert specs[(64, 1)]["priority"] == "e2_intrinsic"
    assert set(keys) == {(64, d) for d in E2_INTRINSIC_DIMS} | {(k, 1) for k in E1_HARMONICS}
    total_datasets = sum(len(s["config"].seeds) * len(s["config"].dimensions) for s in specs.values())
    assert total_datasets == 15 * len(SEEDS) == 75


@pytest.mark.parametrize("K, d", [(1, 1), (8, 8), (64, 64)])
def test_bayes_matches_analytical_bessel_single_harmonic_groups(K, d):
    D = 256 if K == 64 else 64
    cfg = SweepConfig(
        distribution="fourier",
        harmonics=K,
        fourier_latent_dim=d,
        fourier_grouping="contiguous",
        dimensions=(D,),
        seeds=(42,),
        test_samples=64,
        device="cpu",
    )
    gen = torch.Generator(device="cpu").manual_seed(1234 + K)
    P = make_projection(D, 2 * K, device="cpu", seed=42, nested=True, per_seed=True)
    feat_true, _ = sample_observations(64, P, device="cpu", config=cfg, generator=gen)
    eps_feat = torch.randn(64, 2 * K, generator=gen)
    times = torch.tensor([0.05, 0.25, 0.5, 0.8, 0.9, 0.95] * 10 + [0.05, 0.5, 0.9, 0.95], dtype=torch.float64)
    z_feat = times[:, None] * feat_true.double() + (1.0 - times[:, None]) * eps_feat.double()

    solver = BayesSolverSettings(coarse_grid=8192, grid_sizes=(2048, 4096, 8192), adaptive=True, chunk_size=32)
    out = bayes_predict_features(
        feat_true,
        times,
        cfg,
        D=D,
        eps_feat=eps_feat,
        solver=solver,
        device="cpu",
        check_grid_convergence=True,
    )
    assert out["diagnostics"]["main"]["unconverged_mask"].sum().item() == 0

    scale = math.sqrt(D)
    f_bessel = torch.empty_like(out["main"])
    for g in range(K):
        cols = slice(2 * g, 2 * (g + 1))
        f_bessel[:, cols] = bayes_posterior_exact_rank1(z_feat[:, cols], times, scale=scale, harmonics=K)

    max_err = (out["main"] - f_bessel).abs().max().item()
    assert max_err < 1e-4

    # Check MPS fp32 coarse screening + fp64 CPU refinement agrees closely when available.
    if torch.backends.mps.is_available():
        out_mps = bayes_predict_features(
            feat_true, times, cfg, D=D, eps_feat=eps_feat, solver=solver, device="mps", check_grid_convergence=False
        )
        assert out_mps["diagnostics"]["main"]["unconverged_mask"].sum().item() == 0
        assert (out_mps["main"] - f_bessel).abs().max().item() < 5e-4


def test_bayes_multi_latent_group_factorization_matches_2d_joint_integral():
    K, d, D = 8, 2, 32
    cfg = SweepConfig(
        distribution="fourier",
        harmonics=K,
        fourier_latent_dim=d,
        fourier_grouping="contiguous",
        dimensions=(D,),
        seeds=(42,),
        test_samples=16,
        device="cpu",
    )
    gen = torch.Generator(device="cpu").manual_seed(77)
    P = make_projection(D, 2 * K, device="cpu", seed=42, nested=True, per_seed=True)
    feat_true, _ = sample_observations(16, P, device="cpu", config=cfg, generator=gen)
    eps_feat = torch.randn(16, 2 * K, generator=gen)
    t_vals = torch.linspace(0.05, 0.65, 16, dtype=torch.float64)
    z_feat = t_vals[:, None] * feat_true.double() + (1.0 - t_vals[:, None]) * eps_feat.double()

    solver_unif = BayesSolverSettings(coarse_grid=256, grid_sizes=(256,), adaptive=False, chunk_size=16)
    factored_unif = bayes_predict_features(z_feat, t_vals, cfg, D=D, solver=solver_unif, device="cpu")
    solver_adapt = BayesSolverSettings(coarse_grid=2048, grid_sizes=(512, 1024, 2048), adaptive=True, chunk_size=16)
    factored_adapt = bayes_predict_features(z_feat, t_vals, cfg, D=D, solver=solver_adapt, device="cpu")
    assert factored_adapt["diagnostics"]["main"]["unconverged_mask"].sum().item() == 0

    # Brute-force 2D product-grid reference: M_1D = 256 -> 65,536 pairs (s_a, s_b) in [0, 2*pi)^2.
    M_1d = 256
    s1d = torch.arange(M_1d, dtype=torch.float64) * (2.0 * math.pi / M_1d)
    ga, gb = torch.meshgrid(s1d, s1d, indexing="ij")
    pairs = torch.stack((ga.reshape(-1), gb.reshape(-1)), dim=-1)  # (65536, 2)
    from toy_experiments.data import fourier_features

    full_grid_f = math.sqrt(D) * fourier_features(pairs, K, latent_dim=2, grouping="contiguous")  # (65536, 16)
    alpha = t_vals / (1.0 - t_vals).square()
    sq_dists = ((z_feat[:, None, :] - t_vals[:, None, None] * full_grid_f[None, :, :]).square().sum(dim=-1)) / (
        2.0 * (1.0 - t_vals[:, None]).square()
    )
    weights_2d = torch.softmax(-sq_dists, dim=-1)
    joint_f = weights_2d @ full_grid_f

    # Exact factorization identity on identical 1D/2D grid resolution and adaptive agreement for t <= 0.65.
    torch.testing.assert_close(factored_unif["main"], joint_f, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(factored_adapt["main"], joint_f, rtol=1e-4, atol=1e-4)
    # Verify exact posterior equivalence with dot-product formulation.
    alpha_dots = alpha[:, None] * (z_feat @ full_grid_f.T)
    weights_dot = torch.softmax(alpha_dots - alpha_dots.max(dim=-1, keepdim=True).values, dim=-1)
    torch.testing.assert_close(weights_2d, weights_dot, rtol=1e-10, atol=1e-10)


def test_p0_stress_k256_high_t_convergence_and_unconverged_flagging():
    K, d, D = 256, 1, 512
    cfg = replace(experiment_preset("e1_fourier"), harmonics=K, dimensions=(D,), seeds=(42,), test_samples=24, device="cpu")
    gen = torch.Generator(device="cpu").manual_seed(909)
    P = make_projection(D, 2 * K, device="cpu", seed=42, nested=True, per_seed=True)
    feat_true, _ = sample_observations(24, P, device="cpu", config=cfg, generator=gen)
    eps_feat = torch.randn(24, 2 * K, generator=gen)
    t_high = torch.full((24,), 0.95, dtype=torch.float64)
    z_feat = t_high[:, None] * feat_true.double() + (1.0 - t_high[:, None]) * eps_feat.double()

    # Check unconverged sample flagging when refinement depth is deliberately capped at max_levels=0 (M=8192 only).
    capped_solver = BayesSolverSettings(coarse_grid=8192, grid_sizes=(2048, 4096, 8192), adaptive=True, max_levels=0)
    capped_out = bayes_predict_features(
        feat_true, t_high, cfg, D=D, eps_feat=eps_feat, solver=capped_solver, device="cpu", check_grid_convergence=True
    )
    assert int(capped_out["diagnostics"]["main"]["unconverged_mask"].sum().item()) > 0

    # Full adaptive Lipschitz-certified solver at K=256, t=0.95.
    full_solver = BayesSolverSettings(coarse_grid=8192, grid_sizes=(2048, 4096, 8192), adaptive=True, max_levels=5)
    adapt_out = bayes_predict_features(
        feat_true, t_high, cfg, D=D, eps_feat=eps_feat, solver=full_solver, device="cpu", check_grid_convergence=True
    )
    assert int(adapt_out["diagnostics"]["main"]["unconverged_mask"].sum().item()) == 0
    assert float(adapt_out["diagnostics"]["main"]["max_omitted_mass_upper"].max().item()) <= full_solver.mass_tol

    # Verify (v_bayes - v_true) = (x_bayes - z_t)/(1-t) - (x_true - eps) == (f_bayes - f_true)/(1-t).
    # For K=256, d=1, t=0.95, posterior std is ~1.57e-5; uniform 8192 has substantial discretization error
    # whereas adaptive refinement closely matches continuous asymptote d/D = 1/512 and a fine local grid.
    from toy_experiments.bayes import _bayes_metrics_from_features

    v_adapt_err = (adapt_out["main"] - feat_true.double()) / 0.05
    v_unif8192_err = (adapt_out["uniform_main"][8192] - feat_true.double()) / 0.05
    mse_adapt = v_adapt_err.square().sum().item() / (24 * D)
    mse_8192 = v_unif8192_err.square().sum().item() / (24 * D)
    m_check = _bayes_metrics_from_features(adapt_out["main"], feat_true, eps_feat, t_high, D)
    assert math.isclose(m_check["bayes_velocity_mse"], mse_adapt, rel_tol=1e-12, abs_tol=1e-12)
    assert mse_8192 > 50.0 * mse_adapt
    assert abs(mse_adapt - (1.0 / D)) < 0.002

    # Compare directly against very fine 131,072-point window centered on the adaptive peak mean/argmax.
    freqs = torch.arange(1, K + 1, dtype=torch.float64)
    scale = math.sqrt(D) / math.sqrt(K)
    grid_fine = torch.arange(8192, dtype=torch.float64) * (2.0 * math.pi / 8192)
    ang0 = grid_fine[:, None] * freqs[None, :]
    F0 = scale * torch.stack((ang0.cos(), ang0.sin()), dim=-1).reshape(8192, 2 * K)
    dots0 = z_feat @ F0.T
    u_peak = grid_fine[dots0.argmax(dim=-1)]
    offsets = torch.linspace(-0.002, 0.002, 8193, dtype=torch.float64)  # step ~ 5e-7 << 1.57e-5 std
    u_dense = u_peak[:, None] + offsets[None, :]
    ang_d = u_dense[:, :, None] * freqs[None, None, :]
    F_dense = scale * torch.stack((ang_d.cos(), ang_d.sin()), dim=-1).reshape(24, 8193, 2 * K)
    alpha = 0.95 / (0.05 ** 2)
    log_d = alpha * torch.einsum("nd,nmd->nm", z_feat, F_dense)
    w_dense = torch.softmax(log_d - log_d.max(dim=-1, keepdim=True).values, dim=-1)
    f_dense = (w_dense[:, :, None] * F_dense).sum(dim=1)
    torch.testing.assert_close(adapt_out["main"], f_dense, rtol=1e-4, atol=1e-3)


def test_excess_error_identity_cross_backend_parity_and_cache_invalidation(tmp_path):
    D, K, d, n_samples = 32, 4, 2, 128
    bayes_root = tmp_path / "e4_bayes"
    specs = build_e4a_datasets(
        scope="e2",
        e2_harmonics=K,
        intrinsic_dims=(d,),
        dimensions=(D,),
        seeds=(42,),
        test_samples=n_samples,
        denoising_eval_times=(0.2, 0.8),
        output_root=bayes_root,
    )
    solver = BayesSolverSettings(coarse_grid=2048, grid_sizes=(512, 1024, 2048), adaptive=True, chunk_size=64)
    out1 = run_e4a_bayes_benchmark(specs, output_root=bayes_root, solver=solver, device="cpu")
    assert out1["manifest"]["computed_count"] == 1
    assert out1["manifest"]["reused_cache_count"] == 0
    assert (bayes_root / "bayes_summary.csv").is_file()
    assert (bayes_root / "bayes_grid_convergence.csv").is_file()

    # Second run reuses valid cache.
    out2 = run_e4a_bayes_benchmark(specs, output_root=bayes_root, solver=solver, device="cpu")
    assert out2["manifest"]["reused_cache_count"] == 1
    assert out2["manifest"]["computed_count"] == 0

    # Changing numerical tolerance invalidates cache and triggers clean recompute.
    stricter = replace(solver, lip_tol=5e-4)
    out3 = run_e4a_bayes_benchmark(specs, output_root=bayes_root, solver=stricter, device="cpu")
    assert out3["manifest"]["reused_cache_count"] == 0
    assert out3["manifest"]["computed_count"] == 1

    # Construct a synthetic CUDA result.pt on disk matching the exact CPU held-out batch.
    cfg = specs[(K, d)]["config"]
    batch = reconstruct_heldout_batch(cfg, D, 42)
    P_cpu = batch["P"]
    model = Model(D, hidden_dim=32, hidden_layers=2)
    with torch.no_grad():
        z_den = batch["t_denoise"][:, None] * batch["x_denoise"] + (1.0 - batch["t_denoise"][:, None]) * batch["eps_denoise"]
        x_out = model(z_den, batch["t_denoise"])
        v_pred = (x_out - z_den) / (1.0 - batch["t_denoise"][:, None])
        v_mse = (v_pred - (batch["x_denoise"] - batch["eps_denoise"])).square().mean().item()
        x_nmse = (x_out - batch["x_denoise"]).square().sum().item() / batch["x_denoise"].square().sum().item()

    cuda_settings = dict(
        scientific_settings(replace(cfg, hidden_dim=32, hidden_layers=2)),
        device_type="cuda",
        torch_version="2.4.0+cu121",
    )
    e2_dir = tmp_path / "e2_intrinsic_dim" / f"d_{d}" / "seed_42" / f"dimension_{D}"
    e2_dir.mkdir(parents=True, exist_ok=True)
    ckpt_payload = dict(
        version=2,
        signature="cuda-foreign-sig",
        D=D,
        seed=42,
        step=20000,
        projection=P_cpu.clone(),
        settings=cuda_settings,
        records={
            "x-pred": {
                "seed": 42,
                "D": D,
                "prediction": "x-pred",
                "step": 20000,
                "model_state_dict": model.state_dict(),
                "metrics": {"heldout_velocity_mse": v_mse, "converted_x_nmse": x_nmse},
            }
        },
    )
    torch.save(ckpt_payload, e2_dir / "result.pt")

    comp = evaluate_models_against_bayes(
        out3, results_base=tmp_path, device="cpu", solver=stricter, eval_per_t=True
    )
    assert len(comp["model_comparison"]) == 1
    row = comp["model_comparison"].iloc[0]
    assert row["source_device_type"] == "cuda"
    assert bool(row["sample_parity_ok"])
    assert row["projection_max_diff"] < 1e-6

    # Verify exact finite-sample Pythagorean + cross-term decomposition.
    lhs = row["model_velocity_mse"]
    rhs = row["bayes_velocity_mse"] + row["excess_velocity_mse"] + row["bayes_cross_term"]
    assert math.isclose(lhs, rhs, rel_tol=1e-7, abs_tol=1e-7)
    assert math.isclose(
        row["excess_velocity_mse"],
        row["excess_in_subspace_v_mse"] + row["excess_orthogonal_v_mse"],
        rel_tol=1e-7,
        abs_tol=1e-7,
    )

    # Verify projection tampering or held-out metric mismatch is caught and rejected cleanly.
    bad_proj = P_cpu.clone()
    bad_proj[0, 0] += 0.5
    ckpt_bad = dict(ckpt_payload, projection=bad_proj)
    torch.save(ckpt_bad, e2_dir / "result.pt")
    comp_bad = evaluate_models_against_bayes(out3, results_base=tmp_path, device="cpu", solver=stricter, eval_per_t=False)
    assert len(comp_bad["model_comparison"]) == 0
    assert len(comp_bad["parity_failures"]) == 1

    # Held-out metric mismatch (e.g. different RNG test set) is also rejected.
    ckpt_wrong_metric = dict(ckpt_payload)
    ckpt_wrong_metric["records"] = {
        "x-pred": {
            **ckpt_payload["records"]["x-pred"],
            "metrics": {"heldout_velocity_mse": v_mse + 0.5, "converted_x_nmse": x_nmse},
        }
    }
    torch.save(ckpt_wrong_metric, e2_dir / "result.pt")
    comp_bad2 = evaluate_models_against_bayes(out3, results_base=tmp_path, device="cpu", solver=stricter, eval_per_t=False)
    assert len(comp_bad2["model_comparison"]) == 0
    assert len(comp_bad2["parity_failures"]) == 1


def test_finite_sample_cross_term_variance_scaling():
    """Verify L_theta = L_bayes + E_theta + cross_term holds exactly and |cross_term| ~ O(1/sqrt(N))."""
    D, K, d = 32, 4, 2
    solver = BayesSolverSettings(coarse_grid=2048, grid_sizes=(2048,), adaptive=True, chunk_size=256)
    cfg_small = replace(experiment_preset("e2_intrinsic_dim"), harmonics=K, fourier_latent_dim=d, dimensions=(D,), test_samples=64, device="cpu")
    cfg_large = replace(cfg_small, test_samples=2048)

    # Smooth fixed predictor v_theta(z, t) != v_Bayes(z, t) to measure finite-N covariance term cleanly.
    cross_terms = []
    cross_ses = []
    for cfg_cur in (cfg_small, cfg_large):
        batch = reconstruct_heldout_batch(cfg_cur, D, 42)
        out = bayes_predict_features(
            batch["features_true"], batch["t_denoise"], cfg_cur, D=D, eps_feat=batch["eps_features"], solver=solver, device="cpu"
        )
        z = batch["t_denoise"][:, None] * batch["x_denoise"] + (1.0 - batch["t_denoise"][:, None]) * batch["eps_denoise"]
        x_bayes = out["main"].float() @ batch["P"].T
        v_bayes = (x_bayes - z) / (1.0 - batch["t_denoise"][:, None])
        v_true = batch["x_denoise"] - batch["eps_denoise"]
        # Perturb Bayes prediction deterministically as a measurable function of z_t alone.
        v_theta = 0.8 * v_bayes - 0.1 * z
        diff = (v_theta - v_bayes).double()
        resid = (v_bayes - v_true).double()
        per_sample_cross = 2.0 * (diff * resid).mean(dim=-1)
        cross_mean = per_sample_cross.mean().item()
        cross_se = per_sample_cross.std(unbiased=True).item() / math.sqrt(cfg_cur.test_samples)
        mse_theta = (v_theta - v_true).square().mean().item()
        mse_bayes = (v_bayes - v_true).square().mean().item()
        excess = (v_theta - v_bayes).square().mean().item()
        assert math.isclose(mse_theta, mse_bayes + excess + cross_mean, rel_tol=1e-6, abs_tol=1e-6)
        assert abs(cross_mean) <= 4.0 * max(cross_se, 1e-12)
        cross_terms.append(abs(cross_mean))
        cross_ses.append(cross_se)

    assert cross_ses[1] < cross_ses[0] * 0.3

