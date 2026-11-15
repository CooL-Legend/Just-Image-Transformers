# JiT-B/16 — small-sample implementation

A minimal faithful reimplementation of **JiT** (Li & He, *Back to Basics: Let Denoising Generative Models Denoise*, arXiv:2511.13720). The goal is to verify the paper's core claim on a small custom dataset:

> Plain ViT operating directly on pixel patches is a strong diffusion model **when you predict the clean image** (x-prediction). ε- or v-prediction catastrophically fail at JiT-B/16's 768-dim-per-patch regime.

## What's included

- **JiT-B/16 architecture** — 12 layers, 768 hidden, 12 heads, patch 16, bottleneck patch embedding 768→128→768.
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

## Setup

```bash
# From the repository root:
conda env create -f environment.yml
conda activate torch-mps
cd JIT
```

## Data

Point `--data_root` at any `ImageFolder`-layout directory:

```
my_small_imagenet/
    bird_goldfinch/
        000.jpg
        001.jpg
        ...
    dog_corgi/
        ...
```

Good small-sample candidates:
- **Oxford Flowers 102** — `torchvision.datasets.Flowers102` (export the split into `ImageFolder` layout), or download the raw archive.
- **Stanford Dogs** — 120 classes, natural class conditioning.
- **A 10-class ImageNet subset** — pick 10 classes from ImageNet-1k and copy ~100–500 images each.

For a smoke test, as few as 10 classes × 50 images each is enough to see the loop converge and produce non-trivial samples within an hour on a single A100.

## Run

**Sanity check** (small model, 10 classes, 50 imgs each, 20 epochs — should finish in ~30 min on a single modern GPU):

```bash
python train.py --preset small \
    --data_root ./data/my_small_imagenet \
    --num_classes_to_use 10 --max_per_class 50 \
    --epochs 20 --batch_size 32
```

**Full JiT-B/16** (131M params, batch 256, 200 epochs):

```bash
python train.py --preset jit_b16 \
    --data_root ./data/my_small_imagenet \
    --epochs 200 --batch_size 256
```

Samples are written to `./runs/jit_b16/samples/epoch_XXXX.png` every `sample_every_epochs`. Checkpoints to `./runs/jit_b16/ckpts/`.

**Generate from a checkpoint:**

```bash
python sample.py --ckpt ./runs/jit_b16/ckpts/ep_0200.pt \
    --n 16 --cfg 2.0 --steps 50
```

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
