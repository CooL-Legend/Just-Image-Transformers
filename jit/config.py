"""
JiT-B/16 configuration.

Full JiT-B/16 
  depth=12, hidden=768, heads=12, patch=16, bottleneck=128, dropout=0.

"""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Config:
    # ---- data ----
    image_size: int = 256
    in_channels: int = 3
    num_classes: int = 10              # Total number of classes in the dataset 
    class_dropout: float = 0.1         # for classifier-free guidance: Free Sampling with Classifier-Free Diffusion Models

    # ---- architecture (JiT-B/16 defaults) ----
    patch_size: int = 16                # Dimension of each patch (16 * 16 * 3) = 768 
    hidden_dim: int = 768              # Matches the dimension of the patch 
    depth: int = 6                       # Current depth of the model: Reduce it to 6 for current testing
    num_heads: int = 12               # Attention Heads: Number of heads in the attention layer
    mlp_ratio: float = 4.0             # MLP in the FFN
    bottleneck_dim: int = 128        # linear(768->128->768)
    dropout: float = 0.0              # 0 for B/L, 0.2 for H/G

    # ---- diffusion / time sampling ----
    time_mu: float = -0.8              # logit-normal mean (Tab. 3)
    time_sigma: float = 0.8
    noise_scale: float = 1.0           # 1.0 at 256, 2.0 at 512, 4.0 at 1024
    clip_one_minus_t: float = 0.05     # division stability in v computation

    # ---- training ----
    batch_size: int = 128              # We are currently using 500 images in total: so update accordingly
    lr: float = 2e-4
    betas: tuple = (0.9, 0.95)
    weight_decay: float = 0.0
    warmup_epochs: int = 5
    epochs: int = 200
    grad_clip: float = 1.0
    ema_decay: float = 0.9999
    log_every: int = 50
    sample_every_epochs: int = 10
    ckpt_every_epochs: int = 25

    # ---- sampling ----
    num_sampling_steps: int = 50
    cfg_scale: float = 2.0             # How much to adhere to the text prompt (Lower -> creativity / Higher -> Strictness)

    # # ---- io ----
    data_root: str = str(PROJECT_ROOT / "data" / "images")
    out_dir: str = str(PROJECT_ROOT / "results" / "image_transformer")
    max_per_class: int = 50          # Maximum number of samples per class to use
    num_classes_to_use: int = 10     # Max number of classes to user

    # ---- runtime (previously CLI flags on train.py) ----
    num_workers: int = 4
    compile: bool = False                 # torch.compile the model
    resume_from: Optional[str] = None     # path to a checkpoint to resume training from

    # ---- sample.py runtime knobs ----
    ckpt_path: str = str(PROJECT_ROOT / "results" / "image_transformer" / "checkpoints" / "epoch_0050.pt")
    sample_n: int = 10
    sample_classes: Optional[list] = None  # explicit class indices; None = arange(sample_n)
    sample_out: str = str(PROJECT_ROOT / "results" / "image_transformer" / "samples" / "sample_grid.png")
    sample_seed: int = 0

    @property
    def patch_dim(self) -> int:
        return self.patch_size * self.patch_size * self.in_channels

    @property
    def num_patches(self) -> int:
        return (self.image_size // self.patch_size) ** 2


# JiT-B/16 at 256x256, ImageNet-style.
# Per-patch dim is 768 = 16*16*3, which equals hidden_dim — this is exactly
# the regime where the paper shows ε/v-prediction fail and x-prediction works.
JIT_B16 = Config()

# Scaled-down variant for single-GPU iteration. ~20M params, same architecture.
# Use this to verify the pipeline before committing to full JiT-B/16 runs.
SMALL = Config(
    hidden_dim=384,
    depth=8,
    num_heads=6,
    bottleneck_dim=64,
    batch_size=64,
    epochs=50,
    sample_every_epochs=5,
)

# Single switch the rest of the codebase reads. Edit this line to swap presets.
ACTIVE = JIT_B16
