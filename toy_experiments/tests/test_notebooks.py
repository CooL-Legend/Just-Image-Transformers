"""Exercise the standardized E0 and E1 notebooks inside toy_experiments."""

import ast
import re
from dataclasses import replace
from pathlib import Path

import nbformat

TOY_DIR = Path(__file__).resolve().parents[1]
E0_NOTEBOOK = TOY_DIR / "e0_spiral_experiment.ipynb"
E1_NOTEBOOK = TOY_DIR / "e1_fourier_experiment.ipynb"
E2_NOTEBOOK = TOY_DIR / "e2_residual_experiment.ipynb"
E2I_NOTEBOOK = TOY_DIR / "e2_intrinsic_dim_experiment.ipynb"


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
    for fig_name in (
        "e0_dimension_scaling.png",
        "figure_1_generated_spirals.png",
        "figure_2_val_velocity_mse.png",
        "figure_3_clean_nmse_vs_timestep.png",
        "figure_4_wasserstein_and_off_subspace_rms.png",
    ):
        assert (tmp_path / "e0" / "figures" / fig_name).is_file()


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
    assert ns["output"]["sample_figures"] == {
        k: tmp_path / "e1" / "figures" / f"e1_samples_K_{k}.png" for k in (1, 8)
    }
    for path in ns["output"]["sample_figures"].values():
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_standardized_e2_notebook(tmp_path, monkeypatch):
    def override_e2(ns):
        root = tmp_path / "e2"
        ns["OUTPUT_ROOT"] = root
        ns["CONFIGS"] = {
            mode: replace(
                cfg,
                dimensions=(16,),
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
                output_dir=str(root / f"skip_{mode}"),
                benchmark_warmup=0,
                benchmark_steps=1,
                benchmark_repeats=1,
            )
            for mode, cfg in ns["CONFIGS"].items()
        }

    ns = _run_notebook(
        E2_NOTEBOOK,
        monkeypatch,
        transform_settings=lambda src: re.sub(r'^STAGE\s*=.*$', 'STAGE = "smoke"', src, count=1, flags=re.MULTILINE),
        after_settings=override_e2,
    )
    assert ns["output"]["exit_code"] == 0
    assert ns["output"]["coverage"]["status"].eq("complete").all()
    assert set(ns["output"]["quality"]["skip_mode"]) == {"none", "identity"}
    assert ns["time_output"]["exit_code"] == 0
    assert set(ns["time_output"]["quality"]["skip_mode"]) == {"learned_t", "target_optimal_t"}
    assert ns["combined_output"]["exit_code"] == 0
    assert ns["combined_output"]["coverage"]["status"].eq("complete").all()
    assert set(ns["combined_output"]["quality"]["skip_mode"]) == {"none", "identity", "learned_t", "target_optimal_t"}
    assert "skip_coeff" in ns["combined_output"]["per_timestep"].columns
    for prefix in ("sweep", "time_sweep", "combined"):
        for name in (
            f"{prefix}_quality.csv",
            f"{prefix}_summary.csv",
            f"{prefix}_per_timestep.csv",
            f"{prefix}_singular_values.csv",
            f"{prefix}_milestones.csv",
            f"{prefix}_histories.csv",
        ):
            assert (tmp_path / "e2" / name).is_file()
    for fig_name in (
        "target_data.png",
        "e2_skip_comparison.png",
        "e2_per_timestep_nmse.png",
        "e2_samples_comparison.png",
        "e2_combined_skip_comparison.png",
        "e2_combined_per_timestep_nmse.png",
        "e2_combined_samples_comparison.png",
        "e2_learned_skip_coeffs.png",
    ):
        assert (tmp_path / "e2" / "figures" / fig_name).is_file()
    resample_dir = (
        tmp_path / "e2" / "skip_identity" / "seed_42" / "dimension_16" / "resampling" / "x-pred" / "seed_43_n8_steps2"
    )
    assert (resample_dir / "samples.pt").is_file()
    assert (resample_dir / "samples.png").is_file()
    time_resample_dir = (
        tmp_path / "e2" / "skip_learned_t" / "seed_42" / "dimension_16" / "resampling" / "v-pred" / "seed_43_n8_steps2"
    )
    assert (time_resample_dir / "samples.pt").is_file()
    assert (time_resample_dir / "samples.png").is_file()


def test_standardized_e2_intrinsic_notebook(tmp_path, monkeypatch):
    def override_e2i(ns):
        root = tmp_path / "e2_i"
        ns["OUTPUT_ROOT"] = root
        ns["CONFIGS"] = {
            d: replace(
                cfg,
                harmonics=16,
                dimensions=(64,),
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
                output_dir=str(root / f"d_{d}"),
                benchmark_warmup=0,
                benchmark_steps=1,
                benchmark_repeats=1,
            )
            for d, cfg in ns["CONFIGS"].items()
            if d in (1, 4)
        } | {
            16: replace(
                next(iter(ns["CONFIGS"].values())),
                harmonics=16,
                fourier_latent_dim=16,
                dimensions=(64,),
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
                output_dir=str(root / "d_16"),
                benchmark_warmup=0,
                benchmark_steps=1,
                benchmark_repeats=1,
            )
        }

    ns = _run_notebook(
        E2I_NOTEBOOK,
        monkeypatch,
        transform_settings=lambda src: re.sub(r'^STAGE\s*=.*$', 'STAGE = "smoke"', src, count=1, flags=re.MULTILINE),
        after_settings=override_e2i,
    )
    assert ns["output"]["exit_code"] == 0
    assert ns["output"]["coverage"]["status"].eq("complete").all()
    assert set(ns["output"]["quality"]["d"]) == {1, 4, 16}
    assert set(ns["output"]["paired_gaps"]["d"]) == {1, 4, 16}
    for name in (
        "sweep_quality.csv",
        "sweep_summary.csv",
        "sweep_paired_gaps.csv",
        "sweep_per_timestep.csv",
        "sweep_singular_values.csv",
        "sweep_milestones.csv",
    ):
        assert (tmp_path / "e2_i" / name).is_file()
    for fig_name in (
        "target_data.png",
        "e2_intrinsic_primary_gaps.png",
        "e2_intrinsic_scaling.png",
        "e2_intrinsic_per_timestep_nmse.png",
    ):
        assert (tmp_path / "e2_i" / "figures" / fig_name).is_file()
    resample_dir = (
        tmp_path / "e2_i" / "d_16" / "seed_42" / "dimension_64" / "resampling" / "x-pred" / "seed_43_n8_steps2"
    )
    assert (resample_dir / "samples.pt").is_file()
    assert (resample_dir / "samples.png").is_file()
