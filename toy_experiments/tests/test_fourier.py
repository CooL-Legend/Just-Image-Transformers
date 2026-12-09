"""Fourier geometry, checkpoint compatibility, and ambient training integration."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from toy_experiments.checkpoints import IncompatibleCheckpoint, prepare_output
from toy_experiments.config import E1_PRED_TYPES, E2_INTRINSIC_DIMS, SweepConfig, experiment_preset, signature
from toy_experiments.data import fourier_features, fourier_group_indices, make_projection, sample_observations
from toy_experiments.plotting import _e1_phase_residual, _e1_sample_pairs
from toy_experiments.sampling import resample_saved
from toy_experiments.sweep import run_sweep


@pytest.mark.parametrize("K", [1, 8])
def test_fourier_geometry(K):
    u = torch.arange(256) * (2 * torch.pi / 256)
    features = fourier_features(u, K)
    P = make_projection(512, 2 * K, seed=42, nested=True, per_seed=True)
    ambient = features @ P.T
    torch.testing.assert_close(features.norm(dim=-1), torch.ones(256))
    torch.testing.assert_close(ambient @ P, features)
    torch.testing.assert_close(features.T @ features / 256, torch.eye(2 * K) / (2 * K))


@pytest.mark.parametrize("K, expected", [
    (1, [1]), (2, [1, 2]), (3, [1, 2, 3]), (64, [1, 22, 43, 64]),
    (128, [1, 43, 86, 128]), (256, [1, 86, 171, 256]),
])
def test_e1_displayed_harmonics(K, expected):
    config = SweepConfig(distribution="fourier", harmonics=K)
    phases = torch.arange(800, dtype=torch.float64) * (2 * torch.pi / 800)
    features = 512 ** 0.5 * fourier_features(phases, K)
    harmonics, pairs = _e1_sample_pairs(config, 512, 42, features, 2 * features)
    np.testing.assert_array_equal(harmonics, expected)
    assert pairs["v-pred"].shape == (700, len(expected), 2)
    np.testing.assert_allclose(pairs["x-pred"], 2 * pairs["v-pred"])
    first = pairs["v-pred"][:, 0]
    ids = np.rint(np.arctan2(first[:, 1], first[:, 0]) * 800 / (2 * np.pi)).astype(int) % 800
    assert len(np.unique(ids)) == 700 and np.any(ids >= 700)
    repeated = _e1_sample_pairs(config, 512, 42, features, 2 * features)[1]
    for name in pairs:
        np.testing.assert_array_equal(repeated[name], pairs[name])
    for name in ("Ground truth", "v-pred"):
        np.testing.assert_allclose(np.linalg.norm(pairs[name], axis=-1), 1, atol=1e-12)
        for idx, h in enumerate(expected[1:], start=1):
            phase, residual = _e1_phase_residual(pairs[name][:, 0], pairs[name][:, idx], h)
            assert len(phase) == 700
            np.testing.assert_allclose(residual, 0, atol=1e-12)


def test_e1_phase_residual_omits_small_radii_and_wraps():
    first = np.array([[-1, 0], [0.09, 0], [1, 0], [0.1, 0]])
    third = np.array([[0, 1], [1, 0], [0, 0], [0.1, 0]])
    phase, residual = _e1_phase_residual(first, third, 3)
    np.testing.assert_allclose(phase, [np.pi, 0])
    np.testing.assert_allclose(residual, [-np.pi / 2, 0])


def test_fourier_training_and_saved_sampling(tmp_path):
    config = SweepConfig(
        distribution="fourier",
        harmonics=8,
        dimensions=(512,),
        prediction_types=E1_PRED_TYPES,
        seeds=(42,),
        steps=1,
        batch_size=4,
        val_samples=8,
        test_samples=8,
        generated_samples=8,
        eval_batch_size=4,
        denoising_eval_times=(0.2, 0.8),
        milestone_steps=(),
        sampling_steps=2,
        log_every=1,
        checkpoint_every=1,
        benchmark_warmup=0,
        benchmark_steps=1,
        benchmark_repeats=1,
        device="cpu",
        output_dir=str(tmp_path),
    )
    output = run_sweep(config)
    assert output["coverage"]["status"].eq("complete").all()
    assert "sliced_W1_features" in output["quality"]
    assert "heldout_velocity_mse" in output["quality"]
    for pred in E1_PRED_TYPES:
        record = output["results"][(42, 512, pred)]
        assert record["samples_features"].shape == (8, 16)
        assert record["samples_D"].shape == (8, 512)
        draws = resample_saved(
            tmp_path / "seed_42/dimension_512/result.pt", pred, seed=42, num_samples=8, num_steps=2
        )
        torch.testing.assert_close(draws["samples_features"], record["samples_features"], rtol=0, atol=0)
    with pytest.raises(IncompatibleCheckpoint):
        prepare_output(replace(config, harmonics=7))


def test_multi_latent_fourier_geometry_and_signatures():
    assert fourier_group_indices(8, 2, "contiguous").tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert fourier_group_indices(8, 4, "contiguous").tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    assert fourier_group_indices(8, 2, "interleaved").tolist() == [0, 1, 0, 1, 0, 1, 0, 1]
    assert fourier_group_indices(8, 4, "interleaved").tolist() == [0, 1, 2, 3, 0, 1, 2, 3]

    # Exact E1 K=64 signature parity for d=1 and distinct signatures for d > 1 or alternate grouping.
    e1_k64 = replace(experiment_preset("e1_fourier"), harmonics=64)
    e2_base = experiment_preset("e2_intrinsic_dim")
    assert signature(e1_k64) == signature(e2_base)
    sigs = {signature(replace(e2_base, fourier_latent_dim=d)) for d in E2_INTRINSIC_DIMS}
    assert len(sigs) == len(E2_INTRINSIC_DIMS)
    assert signature(replace(e2_base, fourier_latent_dim=4, fourier_grouping="contiguous")) != signature(
        replace(e2_base, fourier_latent_dim=4, fourier_grouping="interleaved")
    )

    # Identical unit norm, ambient energy ||x||^2 = 512, and covariance spectrum (rank 128) across d.
    P = make_projection(512, 128, seed=42, nested=True, per_seed=True)
    cov_tops = {}
    cov_ranks = {}
    for d in (1, 8, 64):
        for grouping in ("contiguous", "interleaved") if d == 8 else ("contiguous",):
            cfg = replace(e2_base, fourier_latent_dim=d, fourier_grouping=grouping)
            gen = torch.Generator(device="cpu").manual_seed(99)
            feats, x = sample_observations(8192, P, device="cpu", config=cfg, generator=gen)
            torch.testing.assert_close(x.square().sum(dim=-1), torch.full((8192,), 512.0), atol=1e-2, rtol=1e-4)
            eig = torch.linalg.eigvalsh((x.T @ x).double() / len(x)).flip(0)
            assert eig[127].item() > 2.5
            assert eig[128:].abs().max().item() < 1e-4
            if grouping == "contiguous":
                cov_tops[d] = eig[:128].mean().item()
                cov_ranks[d] = int((eig > 1e-3).sum().item())
            assert feats.shape == (8192, 128)
    assert cov_ranks == {1: 128, 8: 128, 64: 128}
    assert abs(cov_tops[1] - 4.0) < 0.05 and abs(cov_tops[64] - 4.0) < 0.05

    # Within-group harmonics remain phase-locked while cross-group harmonics become independent.
    cfg_d2 = SweepConfig(distribution="fourier", harmonics=8, fourier_latent_dim=2, fourier_grouping="contiguous", signal_normalization="none")
    feats_d2, _ = sample_observations(512, make_projection(64, 16, seed=42, nested=True, per_seed=True), config=cfg_d2, generator=torch.Generator().manual_seed(7))
    pairs_d2 = feats_d2.reshape(512, 8, 2).numpy()
    _, same_res = _e1_phase_residual(pairs_d2[:, 0], pairs_d2[:, 1], 2)
    _, cross_res = _e1_phase_residual(pairs_d2[:, 0], pairs_d2[:, 4], 5)
    np.testing.assert_allclose(same_res, 0.0, atol=1e-5)
    assert np.std(cross_res) > 1.0
