"""
Diffusion math for JiT — x-prediction with v-loss.

Forward process (rectified-flow style, matching the paper's notation):
    z_t = t * x + (1 - t) * eps,    t in [0, 1]
    v   = dz/dt = x - eps

With x-prediction, the network outputs x_hat directly. We convert to v_hat:
    v_hat = (x_hat - z_t) / (1 - t)    [clip denominator at 0.05 for stability]

and optimize v-loss ||v_hat - v||^2. Tab. 2(a) shows this combination
(x-prediction + v-loss) is what works at high per-patch dimensionality.

Sampling uses Euler on the same ODE dz/dt = v, integrating from t=0 (pure
noise) to t=1 (clean data). CFG combines conditional and null-class predictions.
"""
import torch


# --------- time sampling ---------
def sample_logit_normal_t(
    batch_size: int,
    mu: float = -0.8,
    sigma: float = 0.8,
    device: torch.device = "cpu",
) -> torch.Tensor:
    """Sample t ~ sigmoid(N(mu, sigma^2)), concentrating on higher noise for mu<0."""
    s = torch.randn(batch_size, device=device) * sigma + mu
    return torch.sigmoid(s)


# --------- training step ---------
def training_loss(
    model,
    x: torch.Tensor,
    y: torch.Tensor,
    mu: float = -0.8,
    sigma: float = 0.8,
    noise_scale: float = 1.0,
    clip: float = 0.05,
) -> torch.Tensor:
    """
    One training step of x-prediction + v-loss.

    Args:
        model: JiT instance (will be called with z_t, t, y).
        x: (B, C, H, W) clean images in approx [-1, 1].
        y: (B,) class indices.
    """
    B = x.shape[0]
    device = x.device

    t = sample_logit_normal_t(B, mu, sigma, device)
    t_b = t.view(B, 1, 1, 1)

    eps = torch.randn_like(x) * noise_scale
    z_t = t_b * x + (1 - t_b) * eps
    v_target = x - eps                                   # dz/dt under this schedule

    x_pred = model(z_t, t, y)                            # x-prediction
    # Convert to v_pred using the same identity (inverted).
    denom = (1 - t_b).clamp(min=clip)
    v_pred = (x_pred - z_t) / denom

    loss = (v_pred - v_target).pow(2).mean()
    return loss


# --------- sampler ---------
@torch.no_grad()
def euler_sample(
    model,
    shape: tuple,
    y: torch.Tensor,
    num_steps: int = 50,
    cfg_scale: float = 2.0,
    noise_scale: float = 1.0,
    clip: float = 0.05,
    device: torch.device = "cuda",
) -> torch.Tensor:
    """
    Euler ODE sampler with classifier-free guidance. Integrates dz/dt = v from
    t=0 (noise) to t=1 (data). At each step we run the network twice: once
    with y (conditional) and once with the null class (unconditional), then
    combine in x-space before converting back to v for the Euler update.

    Args:
        shape: full tensor shape of a batch, e.g. (B, 3, 256, 256).
        y: (B,) target class indices.

    Returns the sample at t=1, shape = `shape`.
    """
    model.eval()
    B = shape[0]
    z = torch.randn(*shape, device=device) * noise_scale

    null_mask = torch.ones(B, dtype=torch.bool, device=device)
    cond_mask = torch.zeros(B, dtype=torch.bool, device=device)

    ts = torch.linspace(0.0, 1.0, num_steps + 1, device=device)

    for i in range(num_steps):
        t_now = ts[i]
        t_next = ts[i + 1]
        t_batch = t_now.expand(B)

        # Conditional + unconditional x-predictions.
        x_cond = model(z, t_batch, y, force_null=cond_mask)
        x_uncond = model(z, t_batch, y, force_null=null_mask)

        # CFG in x-space: x_cfg = x_uncond + s * (x_cond - x_uncond).
        # Equivalently: s=1 gives pure conditional, s>1 amplifies class signal.
        x_pred = x_uncond + cfg_scale * (x_cond - x_uncond)

        denom = max(float(1 - t_now), clip)
        v_pred = (x_pred - z) / denom

        z = z + (t_next - t_now) * v_pred

    return z


# --------- EMA ---------
class EMA:
    """Simple parameter EMA. Paper maintains several decays (0.9996/8/9); this
    keeps one for simplicity — add more if you want to sweep at inference."""

    def __init__(self, model, decay: float = 0.9999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v.detach())

    def copy_to(self, model):
        model.load_state_dict(self.shadow, strict=True)

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, sd):
        self.shadow = {k: v.clone() for k, v in sd.items()}