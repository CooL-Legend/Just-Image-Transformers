"""Verify the substantive numerical and persistence contracts of the extracted code."""

from dataclasses import replace

import torch

from toy_experiments.checks import run_correctness_checks
from toy_experiments.config import SweepConfig
from toy_experiments.data import sample_underlying_data
from toy_experiments.runtime import preserved_rng


def test_numerical_equivalence_and_checkpoint_recovery():
    report = run_correctness_checks()
    assert len(report) == 4
    assert all(row["result"] == "PASS" for row in report)


def test_explicit_data_configuration_does_not_leak_between_runs():
    baseline = SweepConfig(device="cpu", num_points=7, turns=1.5, spiral_sign=-1.0)
    reflected = replace(baseline, spiral_sign=1.0)
    extended = replace(baseline, num_points=11, turns=2.5)
    with preserved_rng():
        torch.manual_seed(8)
        a = sample_underlying_data(2, config=baseline)
        torch.manual_seed(8)
        b = sample_underlying_data(2, config=reflected)
        c = sample_underlying_data(2, config=extended)
        torch.manual_seed(8)
        repeated = sample_underlying_data(2, config=baseline)
    assert a.shape == (2, 7, 2)
    assert c.shape == (2, 11, 2)
    torch.testing.assert_close(a, -b, rtol=0, atol=0)
    torch.testing.assert_close(a, repeated, rtol=0, atol=0)
