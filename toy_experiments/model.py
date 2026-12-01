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
    """Five-layer MLP with explicit bottleneck width and no norm/dropout/residuals."""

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
    ):
        super().__init__()
        self.D = D
        self.hidden_dim = hidden_dim
        self.hidden_layers = hidden_layers
        self.activation = activation
        activation_type = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}[activation]
        layers = []
        width = D + 1
        for _ in range(hidden_layers):
            layers.extend((nn.Linear(width, hidden_dim), activation_type()))
            width = hidden_dim
        layers.append(nn.Linear(width, D))
        self.net = nn.Sequential(*layers)
        self._init_weights(hidden_init, output_init, bias_init, init_generator)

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

    def forward(self, z, t):
        # z: (B, D) or (B, N, D); t: scalar, (B,), or (B, N).
        t_points = _point_timesteps(t, z)
        ip_t = torch.cat([z, t_points[..., None]], dim=-1)
        return self.net(ip_t)
