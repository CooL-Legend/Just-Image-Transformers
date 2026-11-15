"""Exercise package imports, real image loading, train/resume, sampling, and EDA."""

from pathlib import Path

from PIL import Image

from jit import inspect_data, sample, train
from jit.config import Config


def test_image_workflow_uses_named_result_folders(tmp_path, monkeypatch):
    data = tmp_path / "data" / "images"
    for class_index in range(2):
        folder = data / f"class_{class_index}"
        folder.mkdir(parents=True)
        for image_index in range(2):
            Image.new("RGB", (8, 8), (class_index * 100, image_index * 100, 20)).save(folder / f"{image_index}.png")
    output = tmp_path / "results" / "image_transformer"
    cfg = Config(image_size=8, patch_size=4, hidden_dim=16, depth=1, num_heads=2,
                 mlp_ratio=2, bottleneck_dim=4, batch_size=2, epochs=1,
                 num_workers=0, warmup_epochs=0, max_per_class=2, log_every=1,
                 data_root=str(data), out_dir=str(output), num_sampling_steps=2,
                 sample_every_epochs=1, ckpt_every_epochs=1, sample_n=2,
                 sample_out=str(output / "samples" / "sample_grid.png"))
    monkeypatch.setattr(train, "cfg", cfg)
    monkeypatch.setattr(train, "get_device", lambda: "cpu")
    train.main()
    checkpoint = output / "checkpoints" / "epoch_0001.pt"
    assert checkpoint.is_file()
    assert (output / "samples" / "epoch_0001.png").is_file()
    cfg.resume_from, cfg.epochs = str(checkpoint), 2
    train.main()
    cfg.ckpt_path = str(output / "checkpoints" / "epoch_0002.pt")
    monkeypatch.setattr(sample, "cfg", cfg)
    monkeypatch.setattr(sample, "get_device", lambda: "cpu")
    sample.main()
    assert Path(cfg.sample_out).is_file()
    monkeypatch.setattr(inspect_data, "cfg", cfg)
    monkeypatch.setattr(inspect_data, "PROJECT_ROOT", tmp_path)
    inspect_data.main()
    assert len(list((tmp_path / "results" / "data_inspection").glob("*.png"))) == 2
