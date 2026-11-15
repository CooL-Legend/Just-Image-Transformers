"""Run the standalone notebooks in isolated directories without repository imports."""

import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib
import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]

# -I removes the checkout and PYTHONPATH from module discovery. Only the copied
# notebook and installed third-party dependencies are available to this process.
DRIVER = r'''
import json
from dataclasses import replace
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

plt.show = lambda: None
torch.set_num_threads(1)
notebook = json.loads(Path(sys.argv[1]).read_text())
namespace = {"__name__": "__main__"}
for index, cell in enumerate(notebook["cells"]):
    if cell["cell_type"] != "code":
        continue
    source = "".join(cell["source"])
    exec(compile(source, f"notebook:cell_{index}", "exec"), namespace)
    tags = cell["metadata"].get("tags", [])
    if "data_settings" in tags:
        namespace["PREVIEW_POINTS"] = 64
        if sys.argv[2] == "mixture":
            namespace["DATA"] = replace(namespace["DATA"], distribution="mixture")
    if "model_settings" in tags:
        namespace["MODEL"] = replace(namespace["MODEL"], hidden_dim=16, hidden_layers=2)
    if "training_settings" in tags:
        namespace["TRAIN"] = replace(namespace["TRAIN"], dimensions=(2, 8), steps=2,
            batch_size=12, validation_points=24, log_every=1, microbatch_size=5, device="cpu")
    if "sampling_settings" in tags:
        namespace["SAMPLE"] = replace(namespace["SAMPLE"], num_samples=32, num_steps=3)

folder = namespace["RUN_DIR"]
assert folder.is_relative_to(Path.cwd())
assert len(namespace["results"]) == 6
assert len(namespace["quality"]) == 6
assert len(list(folder.glob("dimension_*/*/model.pt"))) == 6
assert len(list(folder.glob("dimension_*/*/metrics.json"))) == 6
assert len(list((folder / "figures").glob("*.png"))) == 3
assert len(list(folder.glob("dimension_*/*/resampling/*/samples.pt"))) == 1
assert (folder / "quality.csv").is_file()
assert (folder / "loss_history.csv").is_file()
settings = json.loads((folder / "settings.json").read_text())
assert settings["actual_device"] == "cpu"
assert json.loads((folder / "data_settings.json").read_text()) == settings["data"]
for file in folder.rglob("metrics.json"):
    json.loads(file.read_text())
for (D, prediction), record in namespace["results"].items():
    assert record["samples_D"].shape == (32, D)
    assert record["samples_2d"].shape == (32, 2)
    assert torch.isfinite(record["samples_D"]).all()
    assert [row["step"] for row in record["histories"]] == [1, 2]
assert namespace["quality"].loc[namespace["quality"].D == 2, "off_plane_RMS"].max() < 1e-4
alternate_view = folder / "all_extent"
(alternate_view / "figures").mkdir(parents=True)
namespace["plot_results"](namespace["results"], namespace["DATA"], namespace["TRAIN"],
                          alternate_view, view="all")
assert len(list((alternate_view / "figures").glob("*.png"))) == 2

# Check editable distribution parameters against known geometry/statistics.
DataConfig, sample_data = namespace["DataConfig"], namespace["sample_data"]
if "gaussian" in sys.argv[1]:
    config = DataConfig(mean=(3.0, -1.0), std=(0.2, 0.4))
    points = sample_data(20000, config, torch.Generator().manual_seed(10))
    torch.testing.assert_close(points.mean(0), torch.tensor(config.mean), atol=.02, rtol=0)
    torch.testing.assert_close(points.std(0), torch.tensor(config.std), atol=.02, rtol=0)
    ring = sample_data(2000, replace(config, distribution="mixture", radius=3.0, component_std=.001),
                       torch.Generator().manual_seed(10))
    torch.testing.assert_close(ring.norm(dim=1).mean(), torch.tensor(3.0), atol=.005, rtol=0)
else:
    config = DataConfig(radius=3.0, noise_std=0.0)
    a = sample_data(2000, config, torch.Generator().manual_seed(10))
    b = sample_data(2000, replace(config, orientation=1.0), torch.Generator().manual_seed(10))
    torch.testing.assert_close(a, -b, atol=0, rtol=0)
    assert a.norm(dim=1).max() <= 3.0 + 1e-6
assert not any(name.startswith(("toy_experiments", "jit.")) for name in sys.modules)
print("isolated standalone checks passed")
'''


@pytest.mark.parametrize("name,distribution", [("spiral", "spiral"),
                                              ("gaussian_noise", "normal"),
                                              ("gaussian_noise", "mixture")])
def test_standalone_notebook_without_checkout(name, distribution, tmp_path):
    source = ROOT / "notebooks" / "standalone" / f"{name}.ipynb"
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        assert not cell.outputs and cell.execution_count is None
        for node in ast.walk(ast.parse(cell.source)):
            if isinstance(node, ast.ImportFrom):
                assert node.level == 0
                assert not node.module.startswith(("toy_experiments", "jit"))
            if isinstance(node, ast.Import):
                assert not any(alias.name.startswith(("toy_experiments", "jit")) for alias in node.names)
    copied = tmp_path / source.name
    shutil.copyfile(source, copied)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["MPLBACKEND"] = "Agg"
    env["MPLCONFIGDIR"] = matplotlib.get_cachedir()
    result = subprocess.run([sys.executable, "-I", "-c", DRIVER, str(copied), distribution],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "isolated standalone checks passed" in result.stdout
