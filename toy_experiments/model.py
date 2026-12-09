"""Five linear layers with ReLU, explicit initialization, and per-sample time conditioning."""

import torch
from torch import nn


def _point_timesteps(t, z):
    """Canonicalize time for (B, D) or legacy (B, N, D) inputs without unintended broadcasting."""
    if z.ndim not in (2, 3):
        raise ValueError("z must have shape (B, D) or (B, N, D)")
    t = torch.as_tensor(t, device=z.device, dtype=z.dtype)
    if z.ndim == 2:
        if t.ndim == 0 or (t.ndim == 1 and t.shape[0] == 1):
            return t.reshape(1).expand(z.shape[0])
        if t.ndim == 1 and t.shape[0] == z.shape[0]:
            return t
        raise ValueError("t must be a scalar or have shape (B,) matching z")
    if t.ndim == 0 or (t.ndim == 1 and t.shape[0] == 1):
        return t.reshape(1, 1).expand(z.shape[0], z.shape[1])
    if t.ndim == 1 and t.shape[0] == z.shape[0]:
        return t[:, None].expand(-1, z.shape[1])
    if t.ndim == 2 and tuple(t.shape) == tuple(z.shape[:2]):
        return t
    raise ValueError("t must have shape (B,) or (B, N), matching z")


class Model(nn.Module):
    """Five-layer MLP with explicit bottleneck width and optional input-to-output residual skip."""

    def __init__(
        self,
        D: int,
        hidden_dim: int = 256,
        hidden_layers: int = 4,
        activation: str = "relu",
        hidden_init: str = "kaiming_uniform",
        output_init: str = "xavier_uniform",
        bias_init: str = "zeros",
        init_generator=None,
        skip_mode: str = "none",
        skip_hidden_dim: int = 32,
        skip_init: str = "identity",
        skip_denominator_eps: float = 0.05,
        skip_sign: float = 0.0,
    ):
        super().__init__()
        if skip_mode not in ("none", "identity", "learned_t", "neg_inv_1mt", "target_optimal_t"):
            raise ValueError(f"Unsupported skip_mode: {skip_mode!r}")
        if skip_hidden_dim < 1:
            raise ValueError("skip_hidden_dim must be positive")
        if skip_init not in ("identity", "zeros"):
            raise ValueError(f"Unsupported skip_init: {skip_init!r}")
        if skip_denominator_eps <= 0:
            raise ValueError("skip_denominator_eps must be positive")
        self.D = D
        self.hidden_dim = hidden_dim
        self.hidden_layers = hidden_layers
        self.activation = activation
        self.skip_mode = skip_mode
        self.skip_hidden_dim = skip_hidden_dim
        self.skip_init = skip_init
        self.skip_denominator_eps = skip_denominator_eps
        activation_type = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}[activation]
        layers = []
        width = D + 1
        for _ in range(hidden_layers):
            layers.extend((nn.Linear(width, hidden_dim), activation_type()))
            width = hidden_dim
        layers.append(nn.Linear(width, D))
        self.net = nn.Sequential(*layers)
        self._init_weights(hidden_init, output_init, bias_init, init_generator)
        self.skip_net = None
        if skip_mode == "learned_t":
            self.skip_net = nn.Sequential(
                nn.Linear(1, skip_hidden_dim),
                nn.SiLU(),
                nn.Linear(skip_hidden_dim, 1),
            )
            self._init_skip_net(skip_init, init_generator)
        elif skip_mode == "target_optimal_t":
            self.register_buffer("skip_sign", torch.tensor(float(skip_sign), dtype=torch.float32))

    def _init_weights(self, hidden_init, output_init, bias_init, generator=None):
        linear_layers = [layer for layer in self.net if isinstance(layer, nn.Linear)]
        nonlinearity = "relu" if self.activation == "relu" else "leaky_relu"
        for layer in linear_layers[:-1]:
            if hidden_init == "kaiming_uniform":
                nn.init.kaiming_uniform_(layer.weight, a=0.0, nonlinearity=nonlinearity, generator=generator)
            elif hidden_init != "pytorch_default":
                raise ValueError(f"Unsupported hidden_init: {hidden_init!r}")
            if bias_init == "zeros":
                nn.init.zeros_(layer.bias)
            elif bias_init != "pytorch_default":
                raise ValueError(f"Unsupported bias_init: {bias_init!r}")
        out_layer = linear_layers[-1]
        if output_init == "xavier_uniform":
            nn.init.xavier_uniform_(out_layer.weight, generator=generator)
        elif output_init == "kaiming_uniform":
            nn.init.kaiming_uniform_(out_layer.weight, a=0.0, nonlinearity=nonlinearity, generator=generator)
        elif output_init != "pytorch_default":
            raise ValueError(f"Unsupported output_init: {output_init!r}")
        if bias_init == "zeros":
            nn.init.zeros_(out_layer.bias)
        elif bias_init != "pytorch_default":
            raise ValueError(f"Unsupported bias_init: {bias_init!r}")

    def _init_skip_net(self, skip_init, generator=None):
        in_layer, _, out_layer = self.skip_net
        nn.init.kaiming_uniform_(in_layer.weight, a=0.0, nonlinearity="leaky_relu", generator=generator)
        nn.init.zeros_(in_layer.bias)
        nn.init.zeros_(out_layer.weight)
        nn.init.constant_(out_layer.bias, 1.0 if skip_init == "identity" else 0.0)

    def skip_coeff(self, t, z):
        """Return scalar/per-point skip weight c(t) broadcastable to z."""
        t_points = _point_timesteps(t, z)[..., None]
        if self.skip_mode == "none":
            return z.new_zeros(())
        if self.skip_mode == "identity":
            return z.new_ones(())
        if self.skip_mode == "neg_inv_1mt":
            return -1.0 / (1.0 - t_points).clamp_min(self.skip_denominator_eps)
        if self.skip_mode == "target_optimal_t":
            return self.skip_sign.to(dtype=z.dtype) / (1.0 - t_points).clamp_min(self.skip_denominator_eps)
        if self.skip_mode == "learned_t":
            return self.skip_net(t_points)
        raise ValueError(f"No skip coefficient for skip_mode={self.skip_mode!r}")

    def forward(self, z, t):
        # z: (B, D) or (B, N, D); t: scalar, (B,), or (B, N).
        t_points = _point_timesteps(t, z)
        ip_t = torch.cat([z, t_points[..., None]], dim=-1)
        out = self.net(ip_t)
        if self.skip_mode == "none":
            return out
        return out + self.skip_coeff(t_points, z) * z


def model_parameter_count(model: nn.Module) -> int:
    """Return total trainable parameter count for a model instance."""
    return sum(int(p.numel()) for p in model.parameters())
