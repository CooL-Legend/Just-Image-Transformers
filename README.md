# Just Image Transformers

Image diffusion transformers and toy experiments comparing clean-data (`x-pred`), noise (`eps-pred`), and velocity (`v-pred`) prediction.

## Local setup

```bash
conda env create -f environment.yml  # Skip if torch-mps already exists.
conda activate torch-mps
python -m ipykernel install --user --name torch-mps --display-name "Python (torch-mps)"
jupyter lab
```

Select **Python (torch-mps)** in Jupyter. Open the notebook from the repository root or its own folder. Device selection prefers CUDA, then Apple Silicon MPS, then CPU.

## Toy experiment

Open the [toy experiment notebook](notebooks/toy_experiment.ipynb), choose a preset, and run the cells in order. The default starts three models at each of two dimensions for 200 optimizer updates. The notebook previews the training distribution, runs or resumes training, compares generated samples, and reloads saved weights for fresh samples.

| Preset | Experiment |
| --- | --- |
| `quick_spiral` | 1.5-turn spiral at D = 2 and 16, one seed |
| `spiral_baseline` | Original package baseline, 1.5 turns and 5,000 points per batch item at D = 16 |
| `spiral_extended` | Original extended spiral, 2.5 turns and 10,000 points per batch item at D = 16 |
| `figure_2` | Spiral at D = 2, 8, 16, 512, one seed |
| `dimension_sweep` | Spiral at D = 2, 4, 8, 16, 128, 256, 512, five seeds |
| `normal` | Independent Gaussian coordinates with configurable means and standard deviations |
| `ring_mixture` | Isotropic Gaussian components arranged on a circle, eight by default |

The notebook and Python callers use the same sweep runner.

```python
from toy_experiments.config import experiment_preset
from toy_experiments.sweep import run_sweep

config = experiment_preset("quick_spiral")
output = run_sweep(config)
```

### What matches the JiT toy experiment?

The spiral experiment embeds unnormalized 2D points with a fixed random matrix whose columns are orthonormal. Each prediction target has its own five-layer ReLU MLP with width 256. It receives the noisy point and time, and predicts in the ambient dimension. All three outputs are converted to velocity and scored against the same target, `x − ε`. The notebook projects generated samples back to 2D for inspection. The `figure_2` preset uses all four published dimensions. Spiral geometry, training budget, time distribution, denominator floor, and the sampler's start at `t = 0.001` are local settings. [JiT §3.3 and Figure 2](https://arxiv.org/html/2511.13720v2#S3.SS3) · [Author clarification on data scale](https://github.com/LTH14/JiT/issues/9#issuecomment-3552759869)

In the saved extended-spiral run at D = 16 (seed 42), clean-point and velocity prediction gave projected sliced Wasserstein distances of 0.0515 and 0.0507. Their off-plane RMS errors were 0.0116 and 0.269. Noise prediction gave 0.322 and 0.519, respectively. These measurements are in the local `results/spiral_extended/quality.csv`. The recorded D = 512 run used the Gaussian mixture. Reproducing the high-dimensional spiral result still requires a trained spiral comparison at that dimension.

## Results

Each preset writes settings, per-seed/per-dimension checkpoints, model weights, samples, CSV reports, and figures to its own directory under `results/`. Rerunning a preset skips completed groups. Use a fresh output directory when changing the data, training settings, or training device type. The notebook's final cell can also load earlier standalone `model.pt` files directly. Historical output locations and the original figure mapping are in the [results index](results/README.md).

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

Tests use temporary output folders. They exercise all three toy distributions, prediction identities, grouped and sequential updates, checkpoint recovery, model reloading, notebook execution, and a small image-model run. The short training checks establish numerical and workflow correctness. Sample quality requires a trained comparison.
