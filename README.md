# Just Image Transformers

Image diffusion transformers and toy experiments comparing clean-data (`x-pred`), noise (`eps-pred`), and velocity (`v-pred`) prediction.

## Local setup

```bash
conda env create -f environment.yml  # Skip if torch-mps already exists.
conda activate torch-mps
python -m ipykernel install --user --name torch-mps --display-name "Python (torch-mps)"
jupyter lab
```

Select **Python (torch-mps)** in Jupyter. Package-based notebooks import the local Python modules and can be opened from the repository root or their own folder. The two standalone notebooks contain their own implementations and can be copied elsewhere. Device selection prefers CUDA, then Apple Silicon MPS, then CPU. Training starts only when you run a training cell or command.

## Repository layout

```text
jit/                       Image transformer, diffusion, data, train/sample scripts
toy_experiments/           Shared spiral models, losses, samplers, metrics, and sweeps
  legacy/                  Original pointwise and batched algorithms
notebooks/                 Clean experiment configuration and analysis notebooks
  archive/                 Early spiral experiments, retained for comparison
  standalone/              Self-contained, editable spiral and Gaussian notebooks
data/images/               Local ImageFolder dataset (ignored by Git)
results/<experiment_name>/ Saved models, samples, histories, metrics, and figures
archives/                  Original source ZIP archive (ignored by Git)
tests/                     Reduced numerical and notebook smoke checks
environment.yml            Export of the torch-mps Conda environment
```

## Notebooks

### Standalone notebooks

- [Spiral](notebooks/standalone/spiral.ipynb): editable noisy spiral, projection, model, loss, optimizer, and sampler.
- [Gaussian noise](notebooks/standalone/gaussian_noise.ipynb): standard normal target data, with a selectable ring-shaped Gaussian mixture.

Both include all code inline, inspection plots, mathematical and gradient checks, training, quality metrics, and reloading saved models for fresh sampling. They require no repository imports or datasets and work as individual files in Jupyter or Colab. Edit the numbered sections and run the following checks. Defaults use 500 updates and modest batches for exploration; increase the settings to study convergence.

Each execution of the run-folder cell creates a timestamped folder under `<working_directory>/results/standalone_<experiment>/`. Models, generated points, settings, loss histories, metrics, and figures are saved there. Training restarts when rerun; saved model weights can be reloaded independently for sampling.

### Package-based notebooks

| Notebook | Experiment | Previous name |
| --- | --- | --- |
| [spiral_baseline](notebooks/spiral_baseline.ipynb) | Corrected 1.5-turn spiral, 5,000 points | `toy_experiment_revised` |
| [spiral_extended](notebooks/spiral_extended.ipynb) | 2.5-turn spiral, 10,000 points | `toy_experiment_improved` |
| [dimension_sweep](notebooks/dimension_sweep.ipynb) | Seven dimensions and five seeds, with resumable checkpoints | `toy_experiment_colab_sweep` |
| [gaussian_mixture](notebooks/gaussian_mixture.ipynb) | Original eight-component Gaussian mixture | `toy_experiment_gaussian` |
| [pointwise_spiral](notebooks/archive/pointwise_spiral.ipynb) | Original pointwise baseline | `toy_experiment` |
| [batched_spiral](notebooks/archive/batched_spiral.ipynb) | Original batched baseline | `toy_experiment_v2` |

The six package-based notebooks have local imports, one configuration cell, a training cell, and result displays. Full scientific defaults are retained; reduce the batch/point counts and optimizer steps explicitly for a quick run. Google Colab instructions are optional at the end of each notebook; use the same package from a full repository checkout. No automatic Drive mount or package installation runs locally.

The current spiral notebooks share the corrected velocity loss, paired random streams, endpoint-safe Heun sampler, and distribution metrics. Historical notebooks retain their original equations and clipping rules. Their results should be interpreted as separate experiment variants.

## Results

Every run has a named `results/` folder. Current spiral runs save per-seed/per-dimension checkpoints, model weights, generated samples, CSV reports, and figures. They resume interrupted work and skip completed groups. Use a new output folder when changing scientific settings or device type. Historical runs export every completed model and restart training when rerun.

Existing PNGs were preserved and renamed. Their path mapping is in [results/README.md](results/README.md); figures with unknown provenance are grouped in `results/legacy_toy_figures/`. The original ZIP is retained at `archives/toy_experiment.zip`. Generated artifacts and local datasets stay out of Git.

## Image transformer

Edit `ACTIVE` and the configuration fields in `jit/config.py`, then run from the repository root:

```bash
python -m jit.inspect_data
python -m jit.train
python -m jit.sample
```

The dataset is read from `data/images/<class_name>/`. Training writes to `results/image_transformer/`; inspection writes to `results/data_inspection/`. See [jit/README.md](jit/README.md) for model details.

## Validation

```bash
conda activate torch-mps
python -m pytest -q
```

Checks use tiny CPU batches and temporary result folders. They cover grouped versus sequential gradients and updates, uneven microbatches, exact checkpoint resume, corruption recovery, all sweep dimensions, notebook execution, and a small image-model training/sampling run. They do not run the full training experiments.

Standalone checks execute copied notebooks in isolated directories without repository imports, including both Gaussian modes, model reloading, and the close/full-extent plot views.
