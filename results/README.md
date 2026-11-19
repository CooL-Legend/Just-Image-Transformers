# Experiment results

The [toy experiment notebook](../notebooks/toy_experiment.ipynb) writes to `results/<preset>/` by default. Each run contains `experiment.json`, CSV reports, `figures/`, and one group under `seed_<seed>/dimension_<D>/` for each completed dimension and seed. A group's `result.pt` holds all three trained models. Reloading weights saves fresh draws and a scatter plot under that model's `resampling/` directory.

| Folder | Contents |
| --- | --- |
| `quick_spiral/`, `normal/`, `ring_mixture/` | Short runs on the selected target |
| `figure_2/` | Spiral comparison at the four published dimensions |
| `spiral_baseline/`, `spiral_extended/` | Original package spiral settings and compatible checkpoints |
| `dimension_sweep/` | Seven dimensions, three predictions, five seeds |
| `image_transformer/`, `data_inspection/` | Image training checkpoints, samples, and per-class figures |

Historical pointwise and batched outputs used `legacy_pointwise/`, `legacy_batched/`, and `gaussian_mixture/`. Standalone runs used `results/standalone_<experiment>/<run_label_timestamp>/` relative to the notebook's working directory. The saved standalone Gaussian mixture run in this checkout lives under `notebooks/standalone/results/`. Choose its individual `model.pt` in the notebook to resample it. Original figures with unknown provenance are grouped under `results/legacy_toy_figures/`. The original ZIP is at `archives/toy_experiment.zip`.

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
