"""Verify the substantive numerical and persistence contracts of the codebase."""

from dataclasses import replace

import pytest
import torch

from toy_experiments.checks import run_correctness_checks
from toy_experiments.config import PRED_TYPES, SweepConfig, experiment_preset, signature
from toy_experiments.data import make_projection, sample_underlying_data
from toy_experiments.losses import _prediction_to_velocity
from toy_experiments.model import Model
from toy_experiments.runtime import preserved_rng
from toy_experiments.sampling import resample_saved, sample_heun


def test_numerical_equivalence_and_checkpoint_recovery():
    report = run_correctness_checks()
    assert len(report) == 4
    assert all(row["result"] == "PASS" for row in report)


def test_explicit_data_configuration_does_not_leak_between_runs():
    baseline = SweepConfig(
        device="cpu", dimensions=(2,), signal_normalization="none", turns=1.5, spiral_sign=-1.0
    )
    reflected = replace(baseline, spiral_sign=1.0)
    extended = replace(baseline, turns=2.5)
    with preserved_rng():
        torch.manual_seed(8)
        a = sample_underlying_data(14, config=baseline)
        torch.manual_seed(8)
        b = sample_underlying_data(14, config=reflected)
        torch.manual_seed(8)
        c = sample_underlying_data(22, config=extended)
        torch.manual_seed(8)
        repeated = sample_underlying_data(14, config=baseline)
    assert a.shape == (14, 2)
    assert c.shape == (22, 2)
    torch.testing.assert_close(a, -b, rtol=0, atol=0)
    torch.testing.assert_close(a, repeated, rtol=0, atol=0)


def test_gaussian_targets_and_checkpoint_identity():
    config = replace(
        experiment_preset("normal"),
        dimensions=(2,),
        signal_normalization="none",
        mean=(3.0, -1.0),
        std=(0.2, 0.4),
    )
    generator = torch.Generator().manual_seed(10)
    points = sample_underlying_data(20000, config=config, generator=generator)
    torch.testing.assert_close(points.mean(0), torch.tensor(config.mean), atol=0.02, rtol=0)
    torch.testing.assert_close(points.std(0), torch.tensor(config.std), atol=0.02, rtol=0)
    ring = replace(config, distribution="mixture", radius=3.0, components=4, component_std=0.001)
    points = sample_underlying_data(20000, config=ring, generator=generator)
    assert points.abs().min(dim=1).values.max() < 0.01
    torch.testing.assert_close(points.norm(dim=1).mean(), torch.tensor(3.0), atol=0.005, rtol=0)
    assert signature(config) != signature(replace(config, std=(0.3, 0.4)))
    assert signature(ring) != signature(replace(ring, components=8))


def test_original_spiral_checkpoint_signature(monkeypatch):
    # Value recorded in the pre-consolidation extended-spiral manifest (v1 preserved).
    monkeypatch.setattr(torch, "__version__", "2.15.0")
    config = replace(experiment_preset("spiral_extended"), device="mps")
    assert signature(config) == "707398535b0b24db43c9fdad51aeabbbb70ab3d97d8cf284b1cd93f59db5a997"
    assert signature(config) != signature(replace(config, radius=3.0))
    assert signature(config) != signature(replace(config, distribution="normal"))


def test_toy_geometry_model_and_velocity_identities():
    D = 16
    P = make_projection(D, 2, nested=True, per_seed=True)
    intrinsic = torch.randn(14, 2)
    x = intrinsic @ P.T
    torch.testing.assert_close(P.T @ P, torch.eye(2))
    torch.testing.assert_close(x @ P, intrinsic)
    model = Model(D)
    linear = [layer for layer in model.net if isinstance(layer, torch.nn.Linear)]
    assert [layer.out_features for layer in linear] == [256, 256, 256, 256, D]
    assert sum(isinstance(layer, torch.nn.ReLU) for layer in model.net) == 4
    assert linear[0].in_features == D + 1
    noise = torch.randn_like(x)
    t = torch.linspace(0.1, 0.9, 14)
    z = t[..., None] * x + (1 - t[..., None]) * noise
    for target, exact in zip(PRED_TYPES, (x, noise, x - noise)):
        velocity = _prediction_to_velocity(exact, z, t, target)
        torch.testing.assert_close(velocity, x - noise)


def test_sampler_integrates_constant_velocity_away_from_endpoints():
    class ConstantVelocity(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.speed = torch.nn.Parameter(torch.tensor(1.5))

        def forward(self, z, t):
            assert ((0 <= t) & (t < 1)).all()
            return self.speed.expand_as(z)

    start = torch.zeros(3, 2)
    points = sample_heun(
        ConstantVelocity(), 2, num_steps=4, pred_type="v-pred", initial_noise=start, num_samples=3, t_start=0.0
    )
    torch.testing.assert_close(points, start + 1.5)


def test_resample_standalone_model_with_custom_settings(tmp_path):
    D = 8
    settings = dict(hidden_dim=12, hidden_layers=2, activation="silu")
    model = Model(D, **settings, hidden_init="pytorch_default", output_init="pytorch_default", bias_init="pytorch_default")
    projection = make_projection(D, 2).flip((1,))
    path = tmp_path / "model.pt"
    torch.save(
        dict(
            D=D,
            prediction="eps-pred",
            model_state_dict=model.state_dict(),
            projection=projection,
            settings=dict(
                model=settings, sampling=dict(t_start=0.01), training=dict(denominator_eps=0.05)
            ),
        ),
        path,
    )
    draws = resample_saved(path, "eps-pred", seed=5, num_points=9, num_steps=3)
    expected = sample_heun(
        model,
        D,
        3,
        "eps-pred",
        t_start=0.01,
        denominator_eps=0.05,
        generator=torch.Generator(device="cpu").manual_seed(5),
        num_samples=9,
    )
    torch.testing.assert_close(draws["samples_D"], expected)
    torch.testing.assert_close(draws["samples_2d"], expected @ projection)
    with pytest.raises(ValueError, match="eps-pred"):
        resample_saved(path, "x-pred", seed=5, num_points=9, num_steps=3)
