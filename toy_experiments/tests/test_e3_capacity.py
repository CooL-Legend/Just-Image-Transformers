"""Tests for E3 capacity scaling: grids, reuse, 20k->40k resume, metrics, CIs, interactions, and plots."""

import math
from dataclasses import replace
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest
import torch
from scipy import optimize, stats

matplotlib.use("Agg")

from toy_experiments.checkpoints import atomic_json, group_dir, load_artifact, read_json
from toy_experiments.config import (
    E3_CONVERGENCE_MILESTONES,
    E3A_HARMONICS,
    E3A_WIDTHS,
    E3B_INTRINSIC_DIMS,
    E3B_WIDTHS,
    E3C_DIMENSIONS,
    E3C_RATIOS,
    SweepConfig,
    experiment_preset,
    signature,
    width_for_ratio,
)
from toy_experiments.data import make_projection, sample_observations
from toy_experiments.grouped import GroupTrainer, eager_plan
from toy_experiments.metrics import fourier_geometry_metrics, state_dict_parameter_count
from toy_experiments.model import Model, model_parameter_count
from toy_experiments.plotting import (
    plot_e3_convergence_summary,
    plot_e3a_summary,
    plot_e3b_summary,
    plot_e3c_summary,
)
from toy_experiments.reporting import (
    aggregate_quality,
    build_reports,
    paired_factor_penalties,
    paired_prediction_gaps,
    width_rescue_contrasts,
)
from toy_experiments.run_experiments import (
    build_e2_intrinsic_configs,
    build_e3_convergence_configs,
    build_e3a_configs,
    build_e3b_configs,
    build_e3c_configs,
    run_e3_convergence_sweep,
    run_e3a_sweep,
    run_e3b_sweep,
    run_e3c_sweep,
    stage_configs,
)
from toy_experiments.sweep import run_sweep


def _tiny_kw(device="cpu", **overrides):
    kw = dict(
        steps=2,
        batch_size=4,
        val_samples=8,
        test_samples=8,
        generated_samples=8,
        eval_batch_size=4,
        denoising_eval_times=(0.5,),
        milestone_steps=(2,),
        sampling_steps=2,
        log_every=1,
        checkpoint_every=1,
        benchmark_warmup=0,
        benchmark_steps=1,
        benchmark_repeats=1,
        device=device,
    )
    kw.update(overrides)
    return kw


def test_e3_configs_run_counts_and_signature_preservation(tmp_path):
    # Existing E0/E1/E2/v1 signatures must remain unaffected by new SweepConfig fields.
    e1_ref = replace(experiment_preset("e1_fourier"), harmonics=64, device="cpu")
    assert "target_signal_energy" not in signature.__code__.co_consts
    assert signature(e1_ref) == signature(replace(e1_ref, target_signal_energy=123.0))

    e3_bundle = stage_configs("e3", output_root=tmp_path, device="cpu")
    e3a = e3_bundle["e3a"]
    e3b = e3_bundle["e3b"]
    assert len(e3a) == len(E3A_HARMONICS) * len(E3A_WIDTHS) == 16
    total_e3a = sum(len(c.seeds) * len(c.dimensions) * len(c.prediction_types) for c in e3a.values())
    new_e3a = sum(
        len(c.seeds) * len(c.dimensions) * len(c.prediction_types)
        for (_k, h), c in e3a.items()
        if h != 256
    )
    assert total_e3a == 160 and new_e3a == 120

    assert len(e3b) == len(E3B_INTRINSIC_DIMS) * len(E3B_WIDTHS) == 12
    total_e3b = sum(len(c.seeds) * len(c.dimensions) * len(c.prediction_types) for c in e3b.values())
    new_e3b = sum(
        len(c.seeds) * len(c.dimensions) * len(c.prediction_types)
        for (d, h), c in e3b.items()
        if h != 256 and d != 1
    )
    assert total_e3b == 120 and new_e3b == 60

    e3c = stage_configs("e3c", output_root=tmp_path, device="cpu")["e3c"]
    assert len(e3c) == len(E3C_DIMENSIONS) * len(E3C_RATIOS) == 12
    total_e3c = sum(len(c.seeds) * len(c.dimensions) * len(c.prediction_types) for c in e3c.values())
    new_e3c = sum(
        len(c.seeds) * len(c.dimensions) * len(c.prediction_types)
        for (D, _r), c in e3c.items()
        if not (D == 512 and c.hidden_dim == 256)
    )
    assert total_e3c == 120 and new_e3c == 110
    for (D, ratio), cfg in e3c.items():
        assert cfg.hidden_dim == width_for_ratio(D, ratio)

    conv = stage_configs("e3_convergence", output_root=tmp_path, device="cpu")["e3_convergence"]
    assert len(conv) == 6
    assert sum(len(c.seeds) * len(c.dimensions) * len(c.prediction_types) for c in conv.values()) == 12
    assert all(c.steps == 40000 and c.milestone_steps == E3_CONVERGENCE_MILESTONES for c in conv.values())


def test_fixed_total_signal_energy_control():
    gen = torch.Generator(device="cpu").manual_seed(17)
    sigs = set()
    for D in E3C_DIMENSIONS:
        for h in (64, 128):
            cfg_fe = replace(
                experiment_preset("e3c_capacity_ratio"),
                dimensions=(D,),
                hidden_dim=h,
                signal_normalization="fixed_energy",
                target_signal_energy=512.0,
                device="cpu",
            )
            cfg_uv = replace(cfg_fe, signal_normalization="unit_average_variance")
            sigs.add(signature(cfg_fe))
            assert signature(cfg_fe) != signature(cfg_uv)
            assert signature(cfg_fe) != signature(replace(cfg_fe, target_signal_energy=256.0))
        P = make_projection(D, 16, seed=42, nested=True, per_seed=True)
        _, x = sample_observations(128, P, device="cpu", config=cfg_fe, generator=gen)
        torch.testing.assert_close(x.square().sum(dim=-1), torch.full((128,), 512.0), atol=1e-2, rtol=1e-4)
    assert len(sigs) == 2


def test_fourier_geometry_metrics_and_nearest_manifold_validation():
    gen = torch.Generator(device="cpu").manual_seed(2026)
    for d in (1, 4, 16):
        K = 16
        D = 64
        cfg = SweepConfig(
            distribution="fourier",
            harmonics=K,
            fourier_latent_dim=d,
            fourier_grouping="contiguous",
            dimensions=(D,),
            device="cpu",
        )
        P = make_projection(D, 2 * K, seed=42, nested=True, per_seed=True)
        feat_true, x_true = sample_observations(256, P, device="cpu", config=cfg, generator=gen)
        m_true = fourier_geometry_metrics(x_true, feat_true, P, cfg)
        assert abs(m_true["fourier_mean_normalized_radius"] - 1.0) < 1e-5
        assert m_true["fourier_radial_mae"] < 1e-5
        assert m_true["fourier_nearest_manifold_nmse"] < 1e-6
        if d == K:
            assert math.isnan(m_true["fourier_phase_error"])
            assert math.isnan(m_true["fourier_phase_consistency"])
            assert math.isnan(m_true["fourier_valid_phase_fraction"])
        else:
            assert m_true["fourier_phase_error"] < 1e-5
            assert m_true["fourier_phase_consistency"] > 1.0 - 1e-5
            assert m_true["fourier_valid_phase_fraction"] > 0.999

        # Trivial zero prediction -> radial MAE = 1, nearest-manifold NMSE = 1.
        zeros = torch.zeros_like(x_true)
        m_zero = fourier_geometry_metrics(zeros, None, P, cfg)
        assert math.isclose(m_zero["fourier_radial_mae"], 1.0, rel_tol=1e-6)
        assert math.isclose(m_zero["fourier_nearest_manifold_nmse"], 1.0, rel_tol=1e-6)

    # Independent numerical validation of nearest-manifold NMSE against SciPy optimize_scalar (d=1 & d=2).
    for d in (1, 2):
        K = 8
        D = 32
        cfg = SweepConfig(
            distribution="fourier",
            harmonics=K,
            fourier_latent_dim=d,
            fourier_grouping="contiguous",
            dimensions=(D,),
            device="cpu",
        )
        P = make_projection(D, 2 * K, seed=43, nested=True, per_seed=True)
        _, x_clean = sample_observations(24, P, device="cpu", config=cfg, generator=gen)
        noise = 0.65 * torch.randn(x_clean.shape, generator=gen)
        x_pert = x_clean + noise
        metrics = fourier_geometry_metrics(x_pert, None, P, cfg)

        # Reference brute-force + SciPy continuous refinement.
        scale = math.sqrt(D)
        feat = (x_pert.double() @ P.double()).numpy()
        ortho_ref = ((x_pert - (x_pert @ P) @ P.T).square().sum(dim=-1).mean().item()) / float(D)
        grid_u = np.linspace(0.0, 2.0 * np.pi, 4096, endpoint=False)
        group_size = K // d
        ref_dists = []
        for row in feat:
            in_sub_dist_sq = 0.0
            for g in range(d):
                ks = np.arange(g * group_size + 1, (g + 1) * group_size + 1, dtype=np.float64)
                sub_feat = row[2 * g * group_size : 2 * (g + 1) * group_size]
                def obj(u):
                    ang = u * ks
                    phi = (scale / math.sqrt(K)) * np.stack((np.cos(ang), np.sin(ang)), axis=-1).reshape(-1)
                    return float(np.sum((sub_feat - phi) ** 2))
                best_u = float(grid_u[int(np.argmin([obj(u) for u in grid_u]))])
                res = optimize.minimize_scalar(obj, bounds=(best_u - 0.01, best_u + 0.01), method="bounded")
                in_sub_dist_sq += float(res.fun)
            ref_dists.append(in_sub_dist_sq / float(D))
        ref_in_sub = float(np.mean(ref_dists))
        assert math.isclose(metrics["fourier_in_subspace_nearest_manifold_nmse"], ref_in_sub, rel_tol=1e-4, abs_tol=1e-6)
        assert math.isclose(metrics["fourier_nearest_manifold_nmse"], ref_in_sub + ortho_ref, rel_tol=1e-4, abs_tol=1e-6)

    # Independent random phases give phase_error ~ 1.0 (consistency ~ 0.0).
    cfg_1d = SweepConfig(distribution="fourier", harmonics=8, fourier_latent_dim=1, dimensions=(32,), device="cpu")
    P_1d = make_projection(32, 16, seed=42, nested=True, per_seed=True)
    rand_angles = 2 * math.pi * torch.rand(2000, 8, generator=gen)
    rand_feat = (math.sqrt(32.0 / 8.0)) * torch.stack((rand_angles.cos(), rand_angles.sin()), dim=-1).reshape(2000, 16)
    m_rand = fourier_geometry_metrics(rand_feat @ P_1d.T, rand_feat, P_1d, cfg_1d)
    assert abs(m_rand["fourier_phase_error"] - 1.0) < 0.08
    assert abs(m_rand["fourier_phase_consistency"]) < 0.08


def test_ci95_interaction_penalties_and_missing_train_time():
    seeds = (42, 43, 44, 45, 46)
    rows = []
    for idx, s in enumerate(seeds):
        for K, h, vx, vv in (
            (1, 128, 0.05 + 0.01 * idx, 0.80 + 0.02 * idx),
            (256, 128, 1.90 + 0.03 * idx, 1.60 + 0.01 * idx),
            (1, 1024, 0.03 + 0.005 * idx, 0.70 + 0.01 * idx),
            (256, 1024, 0.40 + 0.015 * idx, 1.40 + 0.01 * idx),
        ):
            for pred, v in (("x-pred", vx), ("v-pred", vv)):
                rows.append(
                    {
                        "seed": s,
                        "D": 512,
                        "K": K,
                        "h": h,
                        "prediction": pred,
                        "heldout_velocity_mse": v,
                        "converted_x_nmse": 0.5 * v,
                    }
                )
    df = pd.DataFrame(rows)
    gaps = paired_prediction_gaps(df, group_cols=("K", "h", "D"))
    row_256_1024 = gaps[(gaps["K"] == 256) & (gaps["h"] == 1024)].iloc[0]
    diffs = np.array([(1.40 + 0.01 * i) - (0.40 + 0.015 * i) for i in range(5)])
    expected_half = float(stats.t.ppf(0.975, df=4) * np.std(diffs, ddof=1) / math.sqrt(5))
    assert math.isclose(row_256_1024["heldout_velocity_mse_v_minus_x_mean"], float(diffs.mean()), rel_tol=1e-9)
    assert math.isclose(row_256_1024["heldout_velocity_mse_v_minus_x_ci95_half"], expected_half, rel_tol=1e-9)

    per_seed_pen, pen_summary = paired_factor_penalties(df, factor_col="K", low_value=1, high_value=256)
    contrasts = width_rescue_contrasts(per_seed_pen)
    x_pen_narrow = pen_summary[(pen_summary["prediction"] == "x-pred") & (pen_summary["h"] == 128)].iloc[0]
    x_pen_wide = pen_summary[(pen_summary["prediction"] == "x-pred") & (pen_summary["h"] == 1024)].iloc[0]
    assert x_pen_wide["heldout_velocity_mse_penalty_mean"] < x_pen_narrow["heldout_velocity_mse_penalty_mean"]
    x_contrast = contrasts[contrasts["prediction"] == "x-pred"].iloc[0]
    assert x_contrast["heldout_velocity_mse_rescue_delta_mean"] < 0.0
    assert x_contrast["heldout_velocity_mse_rescue_delta_ci95_high"] < 0.0

    # Historical records lacking train_elapsed_seconds must report NaN (N/A), never elapsed_seconds.
    cfg = replace(experiment_preset("e3a_rank_width"), dimensions=(64,), seeds=(42,), device="cpu")
    model = Model(64, hidden_dim=128)
    fake_results = {
        (42, 64, "x-pred"): {
            "seed": 42,
            "D": 64,
            "prediction": "x-pred",
            "step": 20000,
            "histories": {"train": [], "val": []},
            "metrics": {"heldout_velocity_mse": 0.1, "converted_x_nmse": 0.1, "sliced_W1_features": 0.2, "off_plane_RMS": 0.1, "real_vs_real_W1": 0.1},
            "model_state_dict": model.state_dict(),
            "group": {"seed": 42, "D": 64, "elapsed_seconds": 99.5, "peak_gpu_mb": 0.0, "mode": "sequential", "compiled": False, "microbatch": 512, "fused": False, "device": "cpu"},
        }
    }
    tables, _ = build_reports(cfg, fake_results)
    assert math.isnan(tables["quality"].iloc[0]["train_elapsed_seconds"])
    assert math.isclose(tables["quality"].iloc[0]["elapsed_seconds"], 99.5)
    assert tables["quality"].iloc[0]["parameter_count"] == model_parameter_count(model) == state_dict_parameter_count(model.state_dict())
    agg = aggregate_quality(tables["quality"], "sliced_W1_features")
    assert math.isnan(agg.iloc[0]["train_elapsed_seconds_mean"])
    assert math.isnan(agg.iloc[0]["heldout_velocity_mse_ci95_half"])


def test_e3_strict_reuse_accounting_and_20k_40k_resume(tmp_path):
    kw = _tiny_kw(dimensions=(64,), seeds=(42,), milestone_steps=(2,))
    e1_root = tmp_path / "e1_fourier"
    e2_root = tmp_path / "e2_intrinsic_dim"
    e3a_root = tmp_path / "e3a_rank_width"
    e3b_root = tmp_path / "e3b_intrinsic_width"
    e3c_root = tmp_path / "e3c_capacity_ratio"
    conv_root = tmp_path / "e3_convergence"

    # Train E1 K=16, h=256 and simulate historical record lacking train_elapsed_seconds & fourier_* keys.
    e1_k16 = replace(experiment_preset("e1_fourier"), harmonics=16, hidden_dim=256, output_dir=str(e1_root / "K_16"), **kw)
    run_sweep(e1_k16)
    e1_res_path = group_dir(e1_k16, 64, 42) / "result.pt"
    e1_payload = torch.load(e1_res_path, map_location="cpu", weights_only=False)
    e1_payload["group"].pop("train_elapsed_seconds", None)
    for rec in e1_payload["records"].values():
        rec["metrics"].pop("parameter_count", None)
        for key in list(rec["metrics"]):
            if key.startswith("fourier_"):
                rec["metrics"].pop(key)
    torch.save(e1_payload, e1_res_path)

    # Train E2 d=4, K=16, h=256 and E1 K=8, h=256 (for E3C reuse), plus a mismatched-device E1 K=1 to verify strict rejection.
    e2_cfgs = build_e2_intrinsic_configs(intrinsic_dims=(4,), harmonics=16, output_root=e2_root, **kw)
    run_sweep(e2_cfgs[4])
    e1_k8 = replace(experiment_preset("e1_fourier"), harmonics=8, hidden_dim=256, output_dir=str(e1_root / "K_8"), **kw)
    run_sweep(e1_k8)
    mismatch_dir = e1_root / "K_1"
    mismatch_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(mismatch_dir / "experiment.json", dict(signature="mismatch", settings=dict(device_type="cuda")))
    before_e1_mtimes = {p.relative_to(e1_root): p.stat().st_mtime_ns for p in e1_root.rglob("*") if p.is_file()}
    before_e2_mtimes = {p.relative_to(e2_root): p.stat().st_mtime_ns for p in e2_root.rglob("*") if p.is_file()}

    # E3A: K in (1, 16), h in (64, 256) -> K=16, h=256 reuses E1; K=1, h=256 rejects CUDA mismatch & runs fresh.
    e3a_cfgs = build_e3a_configs(harmonics=(1, 16), widths=(64, 256), output_root=e3a_root, **kw)
    e3a_out = run_e3a_sweep(e3a_cfgs, e3a_root, e1_root=e1_root, e2_root=e2_root)
    assert e3a_out["reuse_summary"]["reused_external_runs"] == 2
    assert e3a_out["reuse_summary"]["newly_trained_runs"] == 6
    assert str((16, 256)) in e3a_out["reused_sources"]
    assert not (e3a_root / "K_16_h_256").exists()
    # Historical reused E1 record gets backfilled fourier_* and parameter_count, but train_elapsed_seconds stays NaN.
    reused_q = e3a_out["quality"][(e3a_out["quality"]["K"] == 16) & (e3a_out["quality"]["h"] == 256)]
    assert reused_q["fourier_nearest_manifold_nmse"].notna().all()
    assert reused_q["parameter_count"].notna().all()
    assert reused_q["train_elapsed_seconds"].isna().all()
    fresh_q = e3a_out["quality"][(e3a_out["quality"]["K"] == 1) & (e3a_out["quality"]["h"] == 64)]
    assert fresh_q["train_elapsed_seconds"].notna().all()
    assert {p.relative_to(e1_root): p.stat().st_mtime_ns for p in e1_root.rglob("*") if p.is_file()} == before_e1_mtimes

    # E3B: d in (1, 4), K=16, h in (64, 256) -> reuses d=1 from E3A (both h) and d=4, h=256 from E2 (6 reused, 2 new).
    e3b_cfgs = build_e3b_configs(intrinsic_dims=(1, 4), widths=(64, 256), harmonics=16, output_root=e3b_root, **kw)
    e3b_out = run_e3b_sweep(e3b_cfgs, e3b_root, e1_root=e1_root, e2_root=e2_root, e3a_root=e3a_root)
    assert e3b_out["reuse_summary"]["reused_external_runs"] == 6
    assert e3b_out["reuse_summary"]["newly_trained_runs"] == 2
    assert "interaction_penalties" in e3b_out
    assert {p.relative_to(e2_root): p.stat().st_mtime_ns for p in e2_root.rglob("*") if p.is_file()} == before_e2_mtimes

    # E3C: verify both unit_average_variance and fixed_energy sweeps execute cleanly.
    e3c_kw = {k: v for k, v in kw.items() if k != "dimensions"}
    e3c_cfgs = build_e3c_configs(dimensions=(64,), ratios=(1.0, 2.0), harmonics=8, output_root=e3c_root, **e3c_kw)
    e3c_out = run_e3c_sweep(e3c_cfgs, e3c_root, e1_root=e1_root)
    e3c_fe_cfgs = build_e3c_configs(
        dimensions=(64,), ratios=(1.0, 2.0), harmonics=8, signal_normalization="fixed_energy",
        target_signal_energy=512.0, output_root=tmp_path / "e3c_fe", **e3c_kw,
    )
    e3c_fe_out = run_e3c_sweep(e3c_fe_cfgs, tmp_path / "e3c_fe", reuse=False)
    assert e3c_out["coverage"]["status"].eq("complete").all()

    # 20k->40k style convergence resume (step 2 -> step 4 with milestone at 3, 4): verify exact optimizer+RNG parity!
    conv_cfgs = build_e3_convergence_configs(
        e3a_pairs=((16, 64),),
        e3b_pairs=((4, 64),),
        e3b_harmonics=16,
        dimensions=(64,),
        seeds=(42,),
        steps=4,
        milestone_steps=(2, 3, 4),
        output_root=conv_root,
        **{k: v for k, v in kw.items() if k not in ("steps", "milestone_steps", "dimensions", "seeds")},
    )
    conv_out = run_e3_convergence_sweep(
        conv_cfgs, conv_root, e1_root=e1_root, e2_root=e2_root, e3a_root=e3a_root, e3b_root=e3b_root, resume_from_step=2
    )
    assert conv_out["resume_sources"][str(("e3a", 16, 64))]["seed_42_D_64"]["status"] == "resumed_from_step_2"
    assert conv_out["resume_sources"][str(("e3b", 4, 64))]["seed_42_D_64"]["status"] == "resumed_from_step_2"
    assert set(conv_out["milestones"]["steps"]) == {2, 3, 4}

    # Uninterrupted 4-step reference for (K=16, h=64) must match resumed convergence trajectory identically.
    direct_ref = replace(e3a_cfgs[(16, 64)], steps=4, milestone_steps=(2, 3, 4), output_dir=str(tmp_path / "direct_ref"))
    ref_out = run_sweep(direct_ref)
    for pred in ("x-pred", "v-pred"):
        ref_w = ref_out["results"][(42, 64, pred)]["model_state_dict"]
        resumed_w = conv_out["outputs"][("e3a", 16, 64)]["results"][(42, 64, pred)]["model_state_dict"]
        for name, tensor in ref_w.items():
            torch.testing.assert_close(resumed_w[name], tensor, rtol=0, atol=0)

    # Verify all E3A/E3B/E3C/Convergence plotting functions generate valid PNGs.
    fig_root = tmp_path / "figs"
    plot_e3a_summary(e3a_out, save_dir=fig_root / "e3a")
    plot_e3b_summary(e3b_out, save_dir=fig_root / "e3b")
    plot_e3c_summary(e3c_out, fixed_energy_output=e3c_fe_out, save_dir=fig_root / "e3c")
    plot_e3_convergence_summary(conv_out, save_dir=fig_root / "conv")
    for path in (
        fig_root / "e3a" / "e3a_velocity_and_nmse_vs_width.png",
        fig_root / "e3a" / "e3a_prediction_gap_vs_width.png",
        fig_root / "e3a" / "e3a_interaction_penalty.png",
        fig_root / "e3a" / "e3a_heatmaps_r_h.png",
        fig_root / "e3a" / "e3a_capacity_diagnostics.png",
        fig_root / "e3a" / "e3a_fourier_diagnostics.png",
        fig_root / "e3a" / "e3a_singular_value_spectra.png",
        fig_root / "e3a" / "e3a_convergence_curves.png",
        fig_root / "e3b" / "e3b_heatmaps_d_h.png",
        fig_root / "e3b" / "e3b_interaction_penalty.png",
        fig_root / "e3c" / "e3c_ratio_scaling.png",
        fig_root / "e3c" / "e3c_normalization_comparison.png",
        fig_root / "conv" / "e3_convergence_40k.png",
    ):
        assert path.is_file() and path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
