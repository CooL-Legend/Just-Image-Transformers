"""
JiT (Just image Transformer) model for diffusion with x-prediction.

Core design choices from the paper:
  * Bottleneck patch embedding: Linear(patch_dim -> d') then Linear(d' -> hidden).
    This is a low-rank reparameterisation; Fig. 4 shows d'=128 (for B/16) even
    improves FID vs. the raw 768-d embedding.
  * adaLN-Zero conditioning on (t_embed + y_embed).
  * The network directly predicts the clean image x (x-prediction). This is
    the key departure from ε- or v-prediction.
"""

import math
import torch
import torch.nn as nn

from .transformer import DiTBlock, RMSNorm, sinusoidal_time_embedding, modulate


class JiT(nn.Module):
    def __init__(
        self,
        image_size: int = 256,
        patch_size: int = 16,
        in_channels: int = 3,
        hidden_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        bottleneck_dim: int = 128,
        num_classes: int = 1000,
        class_dropout: float = 0.1,
    ):
        super().__init__()
        assert image_size % patch_size == 0, "image_size must be divisible by patch_size"

        self.image_size = image_size # 256 * 256
        self.patch_size = patch_size # 16 * 16
        self.in_channels = in_channels # 3 for RGB
        self.hidden_dim = hidden_dim # 768 for B/16
        self.num_classes = num_classes # 10 AS OF NOW
        self.class_dropout = class_dropout # WILL BE 0.1

        self.patch_dim = patch_size * patch_size * in_channels          # 768 for 16/3
        self.num_patches = (image_size // patch_size) ** 2              # 256 at 256/16

        # ---- bottleneck patch embedding ----
        ## patch_dim -> bottleneck_dim -> hidden_dim
        ## This is a low-rank reparameterization of the raw patch embedding; the paper shows it improves FID and reduces params. The bottleneck_dim is a key hyperparam.
        
        self.patch_embed = nn.Sequential( 
            nn.Linear(self.patch_dim, bottleneck_dim, bias=True),
            nn.Linear(bottleneck_dim, hidden_dim, bias=True),
        )

        # ---- learned 1D positional embedding over patches ----
        # Note: 2D RoPE would be an upgrade; learned PE is simpler and matches DiT's baseline.
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, hidden_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # ---- time embedding ----
        # TODO: UPDATE THIS AS DONE FOR THE TOY EXPERIMENT
        self.t_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # ---- class embedding with an extra "null" class for CFG ----
        self.null_class_idx = num_classes
        self.class_embed = nn.Embedding(num_classes + 1, hidden_dim)
        nn.init.trunc_normal_(self.class_embed.weight, std=0.02)

        # ---- transformer blocks ----
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_dim, num_heads, mlp_ratio) for _ in range(depth)
        ])

        # ---- final adaLN + bottleneck prediction head ----
        self.final_norm = RMSNorm(hidden_dim)
        self.final_ada = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * hidden_dim, bias=True),
        )
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)

        # Symmetric bottleneck on the output side.
        self.pred_head = nn.Sequential(
            nn.Linear(hidden_dim, bottleneck_dim, bias=True),
            nn.Linear(bottleneck_dim, self.patch_dim, bias=True),
        )
        # Zero-init the final layer so x-pred starts near zero; lets the v-loss
        # start in a sane range while adaLN gates are still zero.
        nn.init.zeros_(self.pred_head[-1].weight)
        nn.init.zeros_(self.pred_head[-1].bias)

    # -------- patch utilities --------
    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) -> (B, N, patch_dim). Row-major patch order."""
        B, C, H, W = x.shape
        p = self.patch_size
        h, w = H // p, W // p
        x = x.reshape(B, C, h, p, w, p)
        x = x.permute(0, 2, 4, 3, 5, 1)   # (B, h, w, p, p, C)
        x = x.reshape(B, h * w, p * p * C)
        return x

    def unpatchify(self, tokens: torch.Tensor) -> torch.Tensor:
        """(B, N, patch_dim) -> (B, C, H, W)."""
        B, N, D = tokens.shape
        p = self.patch_size
        C = self.in_channels
        h = w = int(round(math.sqrt(N)))
        assert h * w == N, f"token count {N} is not a perfect square"
        x = tokens.reshape(B, h, w, p, p, C)
        x = x.permute(0, 5, 1, 3, 2, 4)   # (B, C, h, p, w, p)
        x = x.reshape(B, C, h * p, w * p)
        return x

    # -------- forward --------
    def forward(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        force_null: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        z: (B, C, H, W) — noised image z_t.
        t: (B,) — time in [0, 1].
        y: (B,) long — class indices.
        force_null: (B,) bool, optional. If provided, those samples are forced to
            the null class embedding (used by the sampler to compute uncond pred).
            If None and we are in training mode, CFG dropout is applied.

        Returns x_pred of the same shape as z.
        """
        B = z.shape[0]

        # ---- classifier-free guidance: class label handling ----
        if force_null is not None:
            y_in = torch.where(force_null, torch.full_like(y, self.null_class_idx), y)
        elif self.training and self.class_dropout > 0:
            drop = torch.rand(B, device=z.device) < self.class_dropout
            y_in = torch.where(drop, torch.full_like(y, self.null_class_idx), y)
        else:
            y_in = y

        # ---- tokenize ----
        patches = self.patchify(z)                     # (B, N, patch_dim)
        h = self.patch_embed(patches)                  # (B, N, hidden)
        h = h + self.pos_embed

        # ---- conditioning ----
        t_emb = sinusoidal_time_embedding(t, self.hidden_dim)
        t_emb = self.t_proj(t_emb)                     # (B, hidden)
        y_emb = self.class_embed(y_in)                 # (B, hidden)
        c = t_emb + y_emb

        # ---- transformer ----
        for block in self.blocks:
            h = block(h, c)

        # ---- final modulated norm + head ----
        shift, scale = self.final_ada(c).chunk(2, dim=1)
        h = modulate(self.final_norm(h), shift, scale)
        out_tokens = self.pred_head(h)                 # (B, N, patch_dim)

        x_pred = self.unpatchify(out_tokens)           # (B, C, H, W)
        return x_pred


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
