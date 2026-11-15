"""
Transformer building blocks for JiT.
 
Pieces used:
  - RMSNorm (Replacement for LayerNorm)
  - SwiGLU MLP 
  - Attention with qk-norm (paper adds this as an improvement; included here).
  - DiTBlock with adaLN-Zero for time+class conditioning, per DiT/SiT.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    "Root Means Square LayerNormalization (RMSNorm)"

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # compute rms in float32 for stability, cast back to input dtype
        # Shape of x: (B, N , D)
        dtype = x.dtype
        rms = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()

        return (x * rms).to(dtype) * self.weight
    
class SwinGLU(nn.Module):
    """
        SwiGLU MLP: SiLU(W1 x) * (W2 x) -> W3.
        Hidden width is chosen so total params roughly match a standard 4x MLP.
    """

    def __init__(self, dim: int, mlp_ratio: float =  4.0):
        super().__init__()
        hidden_dim = int(dim * mlp_ratio / 2) * 3 // 4  # adjust hidden dim to keep total params ~4x
        hidden_dim = (hidden_dim + 63) // 64 * 64

        self.w1 = nn.Linear(dim, hidden_dim, bias = False)
        self.w2 = nn.Linear(dim, hidden_dim, bias = False)
        self.w3 = nn.Linear(hidden_dim, dim, bias = False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))

class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, qk_norm: bool = True):
        super().__init__()
        
        assert dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        
        self.head_dim = dim // num_heads
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias = False)
        self.out_proj = nn.Linear(dim, dim, bias = False)

        # qk Normalization: Apply RMSNorm to q and k before attention, as per paper's improvement.
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else None
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N , D = x.shape
        qkv = self.qkv(x).reshape(B , N , 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)  # (3, B, num_heads, N, head_dim)

        q,k,v = qkv[0], qkv[1], qkv[2]  # each is (B, num_heads, N, head_dim)
        q = self.q_norm(q) if self.q_norm else q
        k = self.k_norm(k) if self.k_norm else k

        #PyTorch's fused attention picks Flash / memory-efficient as available.
        x = F.scaled_dot_product_attention(q, k, v)  # (B, H, N, D/H)
        x = x.transpose(1, 2).reshape(B, N, D)
        return self.out_proj(x)
    
"""Apply adaLN-Zero modulation: x * (1 + scale) + shift. Broadcast over the sequence axis."""   
def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    "Apply modulation to x using shift and scale. Shapes: (B, 1, D) for shift/scale."
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class DiTBlock(nn.Module):
    """
    - Transformer block with adaLN-Zero conditioning (DiT/SiT style).
 
    - Conditioning vector `c` (time + class) drives six per-block modulation
    - parameters: (shift, scale, gate) for attention and MLP residuals.
    - The zero-init on the final adaLN projection means each block starts as identity, which stabilises early training.
    """

    # TODO - In-context class conditioning: prepend 32 class tokens from block 4 onward, as per the paper's improvement (+ in-context in Tab. 4). 

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = Attention(dim, num_heads)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwinGLU(dim, mlp_ratio)

        self.ada_ln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, dim * 6, bias = True) # shift/scale/gate for attn and mlp
        )
        # Zero-init so blocks start as identity.
        nn.init.zeros_(self.ada_ln[-1].weight) # Zero Init the final linear layer to start with identity modulation (shift=0, scale=0, gate=0)
        nn.init.zeros_(self.ada_ln[-1].bias)  # Zero Init the final linear layer to start with identity modulation (shift=0, scale=0, gate=0)
 
    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        s1, sc1, g1, s2, sc2, g2 = self.ada_ln(c).chunk(6, dim=1)
        x = x + g1.unsqueeze(1) * self.attn(modulate(self.norm1(x), s1, sc1))
        x = x + g2.unsqueeze(1) * self.mlp(modulate(self.norm2(x), s2, sc2))
        return x

# Positional embedding for the time conditioning scalar t. Standard sinusoidal form, scaled to cover a wide range of frequencies.
## TODO: Experiment with learned time embedding as well
## TODO: ADD 2D RoPE on the pathc tokens as per paper's improvement
def sinusoidal_time_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Standard sinusoidal embedding of a scalar t in [0, 1], scaled for spread."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    # Scale t up so that the range covers enough frequencies.
    args = (t.float() * 1000.0).unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb