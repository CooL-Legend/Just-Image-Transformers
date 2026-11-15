"""Historical pointwise model; use current spiral notebooks for the corrected formulation."""

import math

import torch
from torch import nn
import torch.nn.functional as F

clip = 0.05
DISTRIBUTION = "spiral"


def make_projection(D: int, d: int, seed: int=0, device = "cpu"):
    """Random column-orthogonal P in R^{D x d}: P.T @ P == I_d."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    g = torch.randn(D, d, generator=gen, device="cpu")
    P, _ = torch.linalg.qr(g)
    return P.to(device)


def sample_underlying_data(batch_size:int, d:int = 2, turns:float = 2, seed:int = 0, device:str = "cpu", noise_std:float = 0.05, distribution="spiral"):
    """Sample batch_size from the underlying 2-dim distribution (spiral)."""
    if d != 2:
        raise NotImplementedError(f"only d=2 is implemented, got d={d}")
    if distribution == "gaussian":
        component_ids = torch.randint(0, 8, (batch_size,), device=device)
        angles = 2 * math.pi * component_ids.float() / 8
        centers = 2 * torch.stack([angles.cos(), angles.sin()], dim=1)
        return centers + 0.12 * torch.randn(batch_size, 2, device=device)
    t = torch.rand(batch_size, device=device) ** 0.5
    theta = 2 * math.pi * turns * t
    r = 2.0 * t
    nx = torch.randn(batch_size, device=device) * noise_std
    ny = torch.randn(batch_size, device=device) * noise_std
    x = r * torch.cos(theta) + nx
    y = r * torch.sin(theta) + ny
    return torch.stack([-x, y], dim=1)


def sample_observations(batch_size: int, P: torch.Tensor, device:str = "cpu"):
    x = sample_underlying_data(batch_size, device=device, distribution=DISTRIBUTION)
    return (x).to(device) , (x @ P.T).to(device)


class Model(nn.Module):
    def __init__(self,D: int, hidden_dim: int = 256):
        super().__init__()
        self.D = D
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(D + 1, hidden_dim), nn.ReLU(), # To incorporate time t, we concatenate it to the input x, hence D+1
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, D),
        )

    def forward(self,z, t):
        # z: (batch_size, D), t: (batch_size,)
        ip_t = torch.cat([z,t.unsqueeze(1)], dim = 1)
        return self.net(ip_t)


def sample_t(batch_size: int = 5000, mu: float = -0.8, sigma: float = 0.8, device: str = "cpu"):
    s = mu + sigma * torch.randn(batch_size, device=device)
    return torch.sigmoid(s).clamp(clip, 1 - clip)


def compute_v_loss(model: torch.nn.Module, x: torch.Tensor, eps: torch.Tensor, t: torch.Tensor, pred_type: str = "x-pred"):
    """
    Shared loss computation for training and validation.
    x is the observed D-dimensional data.
    """
    v_target = x - eps
    z = t[:, None] * x + (1 - t)[:, None] * eps
    out = model(z, t)

    denom_1mt = (1 - t).clamp_min(clip)[:, None]
    denom_t = t.clamp_min(clip)[:, None]

    if pred_type == "x-pred":
        v_pred = (out - z) / denom_1mt
    elif pred_type == "eps-pred":
        v_pred = (z - out) / denom_t
    elif pred_type == "v-pred":
        v_pred = out
    else:
        raise ValueError("pred_type must be one of {'x-pred','eps-pred','v-pred'}")

    return F.mse_loss(v_pred, v_target)


def model_step(model: torch.nn.Module, P: torch.Tensor, optimizer: torch.optim.Optimizer, pred_type: str = "x-pred", batch_size: int = 5000, device: str = "cpu"):
    model.train()
    _, x_train = sample_observations(batch_size, P, device=device)
    eps = torch.randn_like(x_train)
    t = sample_t(batch_size=batch_size, device=device)

    loss = compute_v_loss(model, x_train, eps, t, pred_type=pred_type)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()


@torch.no_grad()
def validate(model: torch.nn.Module, x_val: torch.Tensor, eps_val: torch.Tensor, t_val: torch.Tensor, pred_type: str = "x-pred"):
    model.eval()
    return compute_v_loss(model, x_val, eps_val, t_val, pred_type=pred_type).item()


@torch.no_grad()
def velocity_from_model(model: torch.nn.Module, z: torch.Tensor, t: torch.Tensor, pred_type: str = "x-pred", device: str = "cpu"):
    """
        - pred_type in {"x-pred", "eps-pred", "v-pred"}
        - This function computes the velocity (dz/dt) (v-pred) at a given point z and time t using the model's output
    """
    model.eval()
    out = model(z, t)

    denom = (1 - t).clamp_min(clip)[:, None]  
    if pred_type == "x-pred":
        x_pred = out
        v_pred = (x_pred - z) / denom
    elif pred_type == "eps-pred":
        eps_pred = out
        v_pred = (z - eps_pred) / t[:, None].clamp_min(clip)
    elif pred_type == "v-pred":
        v_pred = out
    else:
        raise ValueError("pred_type must be one of {'x-pred','eps-pred','v-pred'}")

    return v_pred


@torch.no_grad()
def sample_heun(model: torch.nn.Module, D: int, batch_size: int, num_steps: int = 50, pred_type: str = "x-pred", device: str = "cpu"):
    """
        - Sample from the model using Heun's method to solve the ODE defined by the model's velocity field
        - This is a simple ODE solver that is more accurate than Euler's method and is commonly used in diffusion models for sampling
    """
    z = torch.randn(batch_size, D, device=device)  # Start from Gaussian noise

    dt = 1.0 / num_steps
    for i in range(num_steps):
        t = torch.full((batch_size,), i / num_steps, device=device)
        t_next = torch.full((batch_size,), (i + 1) / num_steps, device=device)

        k1 = velocity_from_model(model, z, t, pred_type)
        z_euler = z + dt * k1 # Euler step to get the intermediate step we want.
        k2 = velocity_from_model(model, z_euler, t_next, pred_type)

        z = z + 0.5 * dt * (k1 + k2)

    return z


@torch.no_grad()
def project_back_to_2d(samples_D, P):
    # Since P has orthonormal columns, x_hat_est = P^T x
    return samples_D @ P


def run_experiment(D: int, pred_type: str = "x-pred", steps: int = 5000, lr: float = 1e-3, weight_decay: float = 0.0, batch_size: int = 5000, log_every: int = 10, device: str = "cpu"):
    P = make_projection(D, d=2, device=device)

    model = Model(D=D, hidden_dim=256).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Fixed validation batch in observed D-dimensional space
    _, x_val = sample_observations(batch_size, P, device=device)
    eps_val = torch.randn_like(x_val)
    t_val = sample_t(batch_size=batch_size, device=device)

    train_history = []
    val_history = []

    print(f"\nRunning experiment with D={D}, pred_type={pred_type}")
    for step in range(steps):
        train_loss = model_step(model, P, optimizer, pred_type=pred_type, batch_size=batch_size, device=device)

        if step % log_every == 0:
            val_loss = validate(model, x_val, eps_val, t_val, pred_type=pred_type)
            train_history.append((step, train_loss))
            val_history.append((step, val_loss))
            print(f"step={step:>5d} | train={train_loss:.4f} | val={val_loss:.4f}")

    gen_D = sample_heun(model, D=D, batch_size=batch_size, num_steps=50, pred_type=pred_type, device=device)
    gen_2d = project_back_to_2d(gen_D, P).cpu()
    return model, P, gen_2d, train_history, val_history
