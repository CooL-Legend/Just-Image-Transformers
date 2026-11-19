"""Cover CPU/MPS metric inputs and recovery after finalization-only failures."""

from pathlib import Path

import pytest
import torch

from toy_experiments import grouped
from toy_experiments.checkpoints import group_dir, load_artifact
from toy_experiments.config import SweepConfig
from toy_experiments.metrics import off_plane_rms, sliced_wasserstein_1
from toy_experiments.sweep import run_sweep


@pytest.mark.parametrize("sample_device,projection_device", [
    ("cpu", "cpu"), ("cpu", "mps"), ("mps", "cpu"), ("mps", "mps")])
def test_metrics_with_mixed_devices(sample_device, projection_device):
    if "mps" in (sample_device, projection_device) and not torch.backends.mps.is_available():
        pytest.skip("MPS hardware is unavailable")
    ambient = torch.tensor([[1., 2., 3.], [4., 5., -3.]], device=sample_device)
    projection = torch.tensor([[1., 0.], [0., 1.], [0., 0.]], device=projection_device)
    points = ambient[:, :2]
    reference = points.detach().cpu() + torch.tensor([1., 0.])
    assert off_plane_rms(ambient, projection) == pytest.approx(3.)
    assert sliced_wasserstein_1(points, reference, num_directions=2) == pytest.approx(.5)
    assert sliced_wasserstein_1(reference, points, num_directions=2) == pytest.approx(.5)
    assert ambient.dtype == projection.dtype == torch.float32
    assert ambient.device.type == sample_device
    assert projection.device.type == projection_device


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_completed_checkpoint_finalizes_without_retraining(device, tmp_path, monkeypatch):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS hardware is unavailable")
    config = SweepConfig(dimensions=(4,), seeds=(42,), steps=1, num_points=8,
                         batch_size=2, sampling_steps=3, log_every=1, checkpoint_every=1,
                         benchmark_warmup=0, benchmark_steps=1, benchmark_repeats=1,
                         device=device, output_dir=str(tmp_path), try_compile=False,
                         prefer_fused_adam=False)

    def fail_finalization(trainer):
        raise RuntimeError("simulated metric finalization failure")

    with monkeypatch.context() as patch:
        patch.setattr("toy_experiments.sweep.finish_group", fail_finalization)
        with pytest.raises(RuntimeError, match="simulated metric"):
            run_sweep(config)
    checkpoint = load_artifact(config, 4, 42)
    assert checkpoint["step"] == config.steps

    def disallow_training(self):
        pytest.fail("A fully trained checkpoint must only sample and export on resume")

    monkeypatch.setattr(grouped.GroupTrainer, "train_step", disallow_training)
    output = run_sweep(config)
    assert len(output["results"]) == 3
    assert output["coverage"]["status"].eq("complete").all()
    assert (group_dir(config, 4, 42) / "result.pt").is_file()
    assert (Path(config.output_dir) / "quality.csv").is_file()
    for index, prediction in enumerate(("x-pred", "eps-pred", "v-pred")):
        saved = output["results"][(42, 4, prediction)]
        for name, value in saved["model_state_dict"].items():
            torch.testing.assert_close(value, checkpoint["params"][name][index], rtol=0, atol=0)
