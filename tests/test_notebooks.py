"""Exercise the public notebook for each distribution, including sampling from disk."""

import ast
from dataclasses import replace
from pathlib import Path

import nbformat
import pytest
import torch

from toy_experiments.checkpoints import IncompatibleCheckpoint, prepare_output
from toy_experiments.sampling import resample_saved

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "toy_experiment.ipynb"


@pytest.mark.parametrize("preset", ["figure_2", "normal", "ring_mixture"])
def test_toy_notebook(preset, tmp_path, monkeypatch):
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    monkeypatch.chdir(NOTEBOOK.parent)
    namespace = {"__name__": "__main__"}
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        source = cell.source
        settings_cell = "experiment-settings" in cell.metadata.get("tags", [])
        if settings_cell:
            source = source.replace('PRESET = "quick_spiral"', f"PRESET = {preset!r}", 1)
        tree = ast.parse(source)
        assert not any(isinstance(node, (ast.FunctionDef, ast.ClassDef)) for node in ast.walk(tree))
        exec(compile(tree, f"{NOTEBOOK.name}/{cell.id}", "exec"), namespace)
        if settings_cell:
            assert namespace["PRESET"] == preset
            config = replace(namespace["CONFIG"], steps=1, batch_size=2, num_points=8,
                             log_every=1, device="cpu", output_dir=str(tmp_path),
                             sampling_steps=2, checkpoint_every=1, benchmark_warmup=0,
                             benchmark_steps=1, benchmark_repeats=1)
            namespace["CONFIG"] = config

    results = namespace["output"]["results"]
    assert len(results) == 3 * len(config.dimensions)
    assert namespace["output"]["coverage"]["status"].eq("complete").all()
    assert (tmp_path / "histories.csv").is_file() and (tmp_path / "quality.csv").is_file()
    assert len(list((tmp_path / "figures").glob("*.png"))) == 3
    assert len(list(tmp_path.rglob("result.pt"))) == len(config.dimensions)
    saved = torch.load(namespace["folder"] / "samples.pt", weights_only=True)
    assert saved["samples_D"].shape == (8, config.dimensions[0])
    assert saved["samples_2d"].shape == (8, 2)
    assert torch.isfinite(saved["samples_D"]).all()
    assert (namespace["folder"] / "samples.png").is_file()

    if preset == "figure_2":
        assert config.dimensions == (2, 8, 16, 512)
        for (seed, D, prediction), record in results.items():
            path = namespace["group_dir"](config, D, seed) / "result.pt"
            draws = resample_saved(path, prediction, seed=seed, num_points=8, num_steps=2)
            for key in ("samples_D", "samples_2d"):
                torch.testing.assert_close(draws[key], record[key], rtol=0, atol=0)
        namespace["plot_sweep"](results, config, view="all")
        assert (tmp_path / "figures" / "samples_seed_42_all.png").is_file()
        with pytest.raises(IncompatibleCheckpoint):
            prepare_output(replace(config, distribution="normal"))
