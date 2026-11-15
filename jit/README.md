# JiT-B/16 — small-sample implementation

A minimal faithful reimplementation of **JiT** (Li & He, *Back to Basics: Let Denoising Generative Models Denoise*, arXiv:2511.13720). The goal is to verify the paper's core claim on a small custom dataset:

> Plain ViT operating directly on pixel patches is a strong diffusion model **when you predict the clean image** (x-prediction). ε- or v-prediction catastrophically fail at JiT-B/16's 768-dim-per-patch regime.

## What's included

- **JiT-B/16 architecture** — 12 layers in the paper (the current testing config uses 6), 768 hidden, 12 heads, patch 16, bottleneck patch embedding 768→128→768.
- **Transformer baseline** from Tab. 4: SwiGLU + RMSNorm + qk-norm + adaLN-Zero conditioning.
- **x-prediction + v-loss** training (Eq. 6, Alg. 1).
- **Logit-normal time sampling** (µ=−0.8, σ=0.8).
- **Euler sampler with CFG** (Alg. 2) combining cond/uncond x-predictions.
- **Classifier-free guidance** via class-token dropout (p=0.1).
- **Parameter EMA** with one decay.
- A `SMALL` preset (~20M params) for single-GPU iteration with the same architecture.

Deferred (additive to Tab. 4 "+RoPE" and "+in-context class tokens" rows — layer on top once the baseline works):
- 2D RoPE on patch tokens.
- In-context class tokens (32 tokens, introduced at block 4).
- Multi-decay EMA sweep.
- Heun sampler, CFG interval.

## Setup and configuration

From the repository root:

```bash
conda env create -f environment.yml  # Skip if torch-mps already exists.
conda activate torch-mps
```

Edit `ACTIVE` and the fields in `jit/config.py`. The scripts read this configuration directly.

## Data

The default dataset location is `data/images/` at the repository root, with one subfolder per class:

```text
data/images/
    airplane/
        0001.jpg
    dog/
        0001.jpg
```

The existing local dataset was moved here from `JIT/data/`. Dataset class names are preserved. Set `data_root`, `num_classes_to_use`, and `max_per_class` in the configuration to select your data.

## Run

Run from the repository root:

```bash
python -m jit.inspect_data
python -m jit.train
python -m jit.sample
```

CUDA, Apple Silicon MPS, or CPU is selected automatically. Choose `ACTIVE = SMALL` for the smaller architecture; edit its batch size and epoch count for your machine. `ACTIVE = JIT_B16` retains the existing working configuration, including its six-layer testing override.

Training writes sample grids to `results/image_transformer/samples/epoch_XXXX.png` and checkpoints to `results/image_transformer/checkpoints/epoch_XXXX.pt`. Inspection saves class figures to `results/data_inspection/`.

To generate from a checkpoint, set `ckpt_path` in `jit/config.py` to an existing file. Adjust `sample_n`, `sample_classes`, `sample_out`, `sample_seed`, `cfg_scale`, and `num_sampling_steps`, then run `python -m jit.sample`. The default standalone sample path is `results/image_transformer/samples/sample_grid.png`.

## Verifying the architecture works

Before committing to a long run, confirm three things:

1. **Loss drops smoothly.** After warmup, v-loss should fall from ~0.1 and keep decreasing. If it plateaus immediately at ~1.0, check that images are normalized to `[-1, 1]` and that `noise_scale` matches your image range.
2. **Samples are not pure noise.** By epoch ~10–20 on a small dataset, samples should have coherent colour and gross structure, even if details are poor.
3. **Compare to ε-prediction.** The paper's headline experiment (Tab. 2a): swap the network's output interpretation (or change the target) so it predicts ε instead of x. With JiT-B/16 on 768-dim patches this should fail catastrophically. That's the experiment worth reproducing — it validates why x-prediction matters here, not just that the code runs. (I left this as a follow-up since it requires only a few lines of change in `diffusion.py`.)

## Scaling to JiT-B/32 at 512×512

Per Tab. 9:
- `image_size=512`, `patch_size=32` (sequence length stays at 16×16 = 256).
- `noise_scale=2.0` to keep SNR comparable to 256×256.
- Nothing else changes.

Config:

```python
cfg = JIT_B16
cfg.image_size = 512
cfg.patch_size = 32
cfg.noise_scale = 2.0
```

## File map

```
config.py       JiT-B/16 config + SMALL preset
transformer.py  RMSNorm, SwiGLU, Attention+qk-norm, DiTBlock, sinusoidal t embed
model.py        JiT: patchify, bottleneck embed, blocks, x-pred head
diffusion.py    logit-normal t, v-loss, Euler+CFG sampler, EMA
data.py         ImageFolder wrapper with per-class subsampling
train.py        training loop
sample.py       generate grid from a checkpoint
```
