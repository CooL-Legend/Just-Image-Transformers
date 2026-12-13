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
E3_NOTEBOOK = TOY_DIR / "e3_capacity_experiment.ipynb"
E4_NOTEBOOK = TOY_DIR / "e4_bayes_benchmark.ipynb"
E4_NOTEBOOK = TOY_DIR / "e4_bayes_benchmark.ipynb"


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


def test_standardized_e3_notebook(tmp_path, monkeypatch):
    def override_e3(ns):
        tiny_kw = dict(
            dimensions=(32,),
            seeds=(42,),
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
            benchmark_warmup=0,
            benchmark_steps=1,
            benchmark_repeats=1,
        )
        ns["RESULTS_BASE"] = tmp_path
        ns["E1_ROOT"] = tmp_path / "e1_fourier"
        ns["E2_ROOT"] = tmp_path / "e2_intrinsic_dim"
        ns["E3A_ROOT"] = tmp_path / "e3a"
        ns["E3B_ROOT"] = tmp_path / "e3b"
        ns["E3C_ROOT"] = tmp_path / "e3c"
        ns["E3C_FE_ROOT"] = tmp_path / "e3c_fe"
        ns["E3_CONV_ROOT"] = tmp_path / "e3_conv"
        ns["E3_CONV_RESUME_STEP"] = 2

        # Re-build cleanly with harmonics=(1, 8) since D=32 requires 2*K <= 32.
        from toy_experiments.run_experiments import build_e3_convergence_configs, build_e3a_configs, build_e3b_configs, build_e3c_configs
        ns["E3A_CONFIGS"] = build_e3a_configs(
            harmonics=(1, 8), widths=(16, 32), output_root=ns["E3A_ROOT"], **tiny_kw
        )
        ns["E3B_CONFIGS"] = build_e3b_configs(
            intrinsic_dims=(1, 4), widths=(16, 32), harmonics=8, output_root=ns["E3B_ROOT"], **tiny_kw
        )
        ns["E3C_CONFIGS"] = build_e3c_configs(
            dimensions=(32, 64), ratios=(1.0, 2.0), harmonics=8, output_root=ns["E3C_ROOT"],
            **{k: v for k, v in tiny_kw.items() if k != "dimensions"},
        )
        ns["E3C_FE_CONFIGS"] = build_e3c_configs(
            dimensions=(32, 64), ratios=(1.0, 2.0), harmonics=8, signal_normalization="fixed_energy",
            target_signal_energy=512.0, output_root=ns["E3C_FE_ROOT"],
            **{k: v for k, v in tiny_kw.items() if k != "dimensions"},
        )
        ns["E3_CONV_CONFIGS"] = build_e3_convergence_configs(
            e3a_pairs=((8, 32),),
            e3b_pairs=((4, 32),),
            e3b_harmonics=8,
            output_root=ns["E3_CONV_ROOT"],
            **{k: v for k, v in tiny_kw.items() if k not in ("steps", "milestone_steps")},
            steps=4,
            milestone_steps=(2, 3, 4),
        )

    ns = _run_notebook(
        E3_NOTEBOOK,
        monkeypatch,
        transform_settings=lambda src: re.sub(r'^STAGE\s*=.*$', 'STAGE = "e3_smoke"', src, count=1, flags=re.MULTILINE),
        after_settings=override_e3,
    )
    assert ns["e3a_output"]["exit_code"] == 0
    assert ns["e3b_output"]["exit_code"] == 0
    assert ns["e3c_output"]["exit_code"] == 0
    assert ns["e3c_fe_output"]["exit_code"] == 0
    assert ns["e3_conv_output"]["exit_code"] == 0
    assert ns["e3b_output"]["reuse_summary"]["reused_external_runs"] == 4
    assert ns["e3_conv_output"]["resume_sources"][str(("e3a", 8, 32))]["seed_42_D_32"]["status"] == "resumed_from_step_2"
    assert (tmp_path / "e3a" / "sweep_interaction_penalties.csv").is_file()
    assert (tmp_path / "e3b" / "sweep_interaction_contrasts.csv").is_file()
    assert (tmp_path / "e3a" / "figures" / "e3a_heatmaps_r_h.png").is_file()
    assert (tmp_path / "e3b" / "figures" / "e3b_heatmaps_d_h.png").is_file()
    assert (tmp_path / "e3c" / "figures" / "e3c_normalization_comparison.png").is_file()
    assert (tmp_path / "e3_conv" / "figures" / "e3_convergence_40k.png").is_file()


def test_standardized_e4_notebook(tmp_path, monkeypatch):
    import torch
    from toy_experiments.bayes import BayesSolverSettings, build_e4a_datasets, reconstruct_heldout_batch
    from toy_experiments.config import scientific_settings
    from toy_experiments.model import Model

    def override_e4(ns):
        e4_root = tmp_path / "e4_bayes"
        solver = BayesSolverSettings(coarse_grid=1024, grid_sizes=(512, 1024), adaptive=True, chunk_size=16)
        datasets = build_e4a_datasets(
            scope="all",
            harmonics=(1, 8),
            intrinsic_dims=(1, 4),
            e2_harmonics=8,
            dimensions=(32,),
            seeds=(42,),
            test_samples=16,
            denoising_eval_times=(0.5,),
            output_root=e4_root,
        )
        # Create one synthetic MPS E1 checkpoint and one simulated Windows CUDA E3B checkpoint.
        for folder, exp_tag, K, d, h, dev_type in (
            ("e1_fourier/K_8", "mps", 8, 1, 256, "mps"),
            ("e3b_intrinsic_width/d_4_h_128", "cuda", 8, 4, 128, "cuda"),
            ("e3b_intrinsic_width/d_4_h_512", "cuda", 8, 4, 512, "cuda"),
        ):
            cfg = datasets[(K, d)]["config"]
            batch = reconstruct_heldout_batch(cfg, 32, 42)
            m = Model(32, hidden_dim=h, hidden_layers=2)
            with torch.no_grad():
                z = batch["t_denoise"][:, None] * batch["x_denoise"] + (1.0 - batch["t_denoise"][:, None]) * batch["eps_denoise"]
                v_pred = (m(z, batch["t_denoise"]) - z) / (1.0 - batch["t_denoise"][:, None])
                v_mse = (v_pred - (batch["x_denoise"] - batch["eps_denoise"])).square().mean().item()
            out_dir = tmp_path / folder / "seed_42" / "dimension_32"
            out_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                dict(
                    version=2,
                    signature="synthetic",
                    D=32,
                    seed=42,
                    step=20000,
                    projection=batch["P"],
                    settings=dict(scientific_settings(replace(cfg, hidden_dim=h, hidden_layers=2)), device_type=dev_type, torch_version="2.4.0"),
                    records={"x-pred": {"seed": 42, "D": 32, "prediction": "x-pred", "step": 20000, "model_state_dict": m.state_dict(), "metrics": {"heldout_velocity_mse": v_mse, "converted_x_nmse": v_mse * 0.5}}},
                ),
                out_dir / "result.pt",
            )

        ns["RESULTS_BASE"] = tmp_path
        ns["E4_ROOT"] = e4_root
        ns["E4_DATASETS"] = datasets
        ns["E4_SOLVER"] = solver
        ns["EVAL_DEVICE"] = "cpu"

    ns = _run_notebook(
        E4_NOTEBOOK,
        monkeypatch,
        transform_settings=lambda src: re.sub(r'^STAGE\s*=.*$', 'STAGE = "e4a_smoke"', src, count=1, flags=re.MULTILINE),
        after_settings=override_e4,
    )
    assert ns["bayes_output"]["manifest"]["datasets_count"] == 3
    assert ns["bayes_output"]["manifest"]["unconverged_total"] == 0
    assert len(ns["comp_output"]["model_comparison"]) == 3
    assert set(ns["comp_output"]["model_comparison"]["source_device_type"]) == {"mps", "cuda"}
    for name in ("bayes_summary.csv", "bayes_per_timestep_summary.csv", "bayes_grid_convergence_summary.csv", "model_comparison_summary.csv"):
        assert (tmp_path / "e4_bayes" / name).is_file()
    for fig_name in ("e4a_e2_intrinsic_dim_vs_bayes.png", "e4a_e1_rank_vs_bayes.png", "e4a_per_timestep_bayes.png", "e4a_grid_convergence.png", "e4a_excess_vs_width.png"):
        assert (tmp_path / "e4_bayes" / "figures" / fig_name).is_file()
