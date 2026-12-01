"""Fourier geometry, checkpoint compatibility, and ambient training integration."""

from dataclasses import replace

import pytest
import torch

from toy_experiments.checkpoints import IncompatibleCheckpoint, prepare_output
from toy_experiments.config import E1_PRED_TYPES, SweepConfig
from toy_experiments.data import fourier_features, make_projection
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
