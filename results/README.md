# Experiment results

Each experiment writes to its own folder. Generated artifacts are ignored by Git; this index is tracked.

| Folder | Contents |
| --- | --- |
| `standalone_spiral/<run_label_timestamp>/` | Self-contained spiral notebook runs |
| `standalone_gaussian_noise/<run_label_timestamp>/` | Self-contained normal/Gaussian-mixture notebook runs |
| `spiral_baseline/` | 1.5-turn spiral, 5,000 points per batch item |
| `spiral_extended/` | 2.5-turn spiral, 10,000 points per batch item |
| `dimension_sweep/` | Seven dimensions, three targets, five seeds |
| `gaussian_mixture/` | Historical Gaussian mixture experiment |
| `image_transformer/` | Image training checkpoints and samples |
| `data_inspection/` | Per-class dataset inspection figures |
| `legacy_toy_figures/` | Original figures with unknown run provenance |
| `legacy_pointwise/`, `legacy_batched/` | Reproductions of the early algorithms |

Use a new folder name when changing scientific settings. A sweep folder holds `experiment.json`, per-seed/per-dimension checkpoints and model results, CSV reports, and `figures/`.

## Existing file migration

| Original path | Current path |
| --- | --- |
| `ToyExperiment/10K_1e5_3000Steps.png` | `results/legacy_toy_figures/10k_1e5_3000steps.png` |
| `ToyExperiment/Experiment_Output1..png` | `results/legacy_toy_figures/experiment_output1.png` |
| `ToyExperiment/Gaussian Images.png` | `results/legacy_toy_figures/gaussian_images.png` |
| `ToyExperiment/Larger_Experiment.png` | `results/legacy_toy_figures/larger_experiment.png` |
| `ToyExperiment/No_Randomness.png` | `results/legacy_toy_figures/no_randomness.png` |
| `ToyExperiment/Output_5000_Training_Steps.png` | `results/legacy_toy_figures/output_5000_training_steps.png` |
| `ToyExperiment/Output_E-10000.png` | `results/legacy_toy_figures/output_e_10000.png` |
| `ToyExperiment/output.png` | `results/legacy_toy_figures/output.png` |
| `ToyExperiment/output1.png` | `results/legacy_toy_figures/output1.png` |
| `JIT/eda_outputs/Airplane.png` | `results/data_inspection/airplane.png` |
| `JIT/eda_outputs/Blimp.png` | `results/data_inspection/blimp.png` |
| `JIT/eda_outputs/Car.png` | `results/data_inspection/car.png` |
| `JIT/eda_outputs/Cheetah.png` | `results/data_inspection/cheetah.png` |
| `JIT/eda_outputs/Dog.png` | `results/data_inspection/dog.png` |
| `JIT/eda_outputs/Football.png` | `results/data_inspection/football.png` |
| `JIT/eda_outputs/Oranges.png` | `results/data_inspection/oranges.png` |
| `JIT/eda_outputs/Penguin.png` | `results/data_inspection/penguin.png` |
| `JIT/eda_outputs/Ships.png` | `results/data_inspection/ships.png` |
| `JIT/eda_outputs/Truck.png` | `results/data_inspection/truck.png` |
