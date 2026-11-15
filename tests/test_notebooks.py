"""Execute package notebooks with tiny configurations and temporary results."""

import ast
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import nbformat
import pytest

from toy_experiments.config import SweepConfig

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted(path for path in (ROOT / "notebooks").rglob("*.ipynb")
                   if "standalone" not in path.relative_to(ROOT / "notebooks").parts)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_package_notebook_executes_with_local_imports(path, tmp_path, monkeypatch):
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    namespace = {"__name__": "__main__"}
    monkeypatch.chdir(path.parent)
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != "code":
            continue
        # Saved interactive outputs do not affect whether the source executes.
        # Clear only this in-memory copy; preserve the user's notebook on disk.
        cell.outputs, cell.execution_count = [], None
        tree = ast.parse(cell.source)
        assert not any(isinstance(node, (ast.FunctionDef, ast.ClassDef)) for node in ast.walk(tree))
        exec(compile(tree, f"{path.name}:cell_{index}", "exec"), namespace)
        if "CONFIG =" in cell.source:
            config = namespace["CONFIG"]
            settings = dict(dimensions=(2,), steps=1, batch_size=2, num_points=8,
                            log_every=1, device="cpu", output_dir=str(tmp_path / path.stem))
            if isinstance(config, SweepConfig):
                settings.update(seeds=(42,), sampling_steps=2, checkpoint_every=1,
                                benchmark_warmup=0, benchmark_steps=1, benchmark_repeats=1,
                                try_compile=False, prefer_fused_adam=False)
            namespace["CONFIG"] = replace(config, **settings)
    output = Path(namespace["CONFIG"].output_dir)
    assert (output / "experiment.json").is_file()
    assert (output / "histories.csv").is_file()
    assert len(list((output / "figures").glob("*.png"))) == 2
    assert len(list(output.rglob("result.pt"))) in (1, 3)
    plt.close("all")
