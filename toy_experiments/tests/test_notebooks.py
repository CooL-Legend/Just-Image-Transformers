"""Exercise the standardized E0 and E1 notebooks inside toy_experiments."""

import ast
import re
from dataclasses import replace
from pathlib import Path

import nbformat

TOY_DIR = Path(__file__).resolve().parents[1]
E0_NOTEBOOK = TOY_DIR / "e0_spiral_experiment.ipynb"
E1_NOTEBOOK = TOY_DIR / "e1_fourier_experiment.ipynb"


def _run_notebook(notebook_path: Path, monkeypatch, *, transform_settings=None, after_settings=None):
    notebook = nbformat.read(notebook_path, as_version=4)
    nbformat.validate(notebook)
    monkeypatch.chdir(notebook_path.parent)
    namespace = {"__name__": "__main__"}
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        source = cell.source
        settings_cell = "experiment-settings" in cell.metadata.get("tags", [])
        if settings_cell and transform_settings is not None:
            source = transform_settings(source)
        tree = ast.parse(source)
        assert not any(isinstance(node, (ast.FunctionDef, ast.ClassDef)) for node in ast.walk(tree))
        exec(compile(tree, f"{notebook_path.name}/{cell.id}", "exec"), namespace)
        if settings_cell and after_settings is not None:
            after_settings(namespace)
    return namespace


def test_standardized_e0_notebook(tmp_path, monkeypatch):
    def override_e0(ns):
        ns["CONFIG"] = replace(
            ns["CONFIG"],
            dimensions=(2, 16),
            steps=2,
            batch_size=4,
            val_samples=8,
            test_samples=8,
            generated_samples=8,
            eval_batch_size=4,
            log_every=1,
            checkpoint_every=1,
            milestone_steps=(2,),
            denoising_eval_times=(0.5,),
            sampling_steps=2,
            device="cpu",
            output_dir=str(tmp_path / "e0"),
            benchmark_warmup=0,
            benchmark_steps=1,
            benchmark_repeats=1,
        )

    ns = _run_notebook(
        E0_NOTEBOOK,
        monkeypatch,
        transform_settings=lambda src: re.sub(r'^STAGE\s*=.*$', 'STAGE = "smoke"', src, count=1, flags=re.MULTILINE),
        after_settings=override_e0,
    )
    assert ns["output"]["coverage"]["status"].eq("complete").all()
    assert len(ns["output"]["results"]) == 2 * 3
    assert (tmp_path / "e0" / "per_timestep.csv").is_file()
    assert (tmp_path / "e0" / "singular_values.csv").is_file()
    assert (tmp_path / "e0" / "milestones.csv").is_file()
    assert (tmp_path / "e0" / "figures" / "e0_dimension_scaling.png").is_file()


def test_standardized_e1_notebook(tmp_path, monkeypatch):
    def override_e1(ns):
        root = tmp_path / "e1"
        ns["OUTPUT_ROOT"] = root
        ns["CONFIGS"] = {
            k: replace(
                cfg,
                steps=2,
                batch_size=4,
                val_samples=8,
                test_samples=8,
                generated_samples=8,
                eval_batch_size=4,
                log_every=1,
                checkpoint_every=1,
                milestone_steps=(2,),
                denoising_eval_times=(0.5,),
                sampling_steps=2,
                device="cpu",
                output_dir=str(root / f"K_{k}"),
                benchmark_warmup=0,
                benchmark_steps=1,
                benchmark_repeats=1,
            )
            for k, cfg in ns["CONFIGS"].items()
            if k in (1, 8)
        }

    ns = _run_notebook(
        E1_NOTEBOOK,
        monkeypatch,
        transform_settings=lambda src: re.sub(r'^STAGE\s*=.*$', 'STAGE = "smoke"', src, count=1, flags=re.MULTILINE),
        after_settings=override_e1,
    )
    assert ns["output"]["exit_code"] == 0
    assert ns["output"]["coverage"]["status"].eq("complete").all()
    assert (tmp_path / "e1" / "sweep_quality.csv").is_file()
    assert (tmp_path / "e1" / "sweep_per_timestep.csv").is_file()
    assert (tmp_path / "e1" / "sweep_singular_values.csv").is_file()
    assert (tmp_path / "e1" / "sweep_milestones.csv").is_file()
    assert (tmp_path / "e1" / "figures" / "e1_harmonic_scaling.png").is_file()
