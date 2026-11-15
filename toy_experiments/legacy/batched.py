"""Historical batched model; use current spiral notebooks for the corrected formulation."""

import math

import torch
from torch import nn
import torch.nn.functional as F

NUM_POINTS = 10000
BATCH_SIZE = 16
SEED = 42
gen = torch.Generator(device="cpu").manual_seed(SEED)
clip = 0.05
beta1, beta2 = 0.9, 0.95


def make_projection(D: int, d: int, device = "cpu"):
    """Random column-orthogonal P in R^{D x d}: P.T @ P == I_d."""
    g = torch.randn((D, d), generator=gen, device="cpu")
    P, _ = torch.linalg.qr(g) # Return a random column orthogonal matrx
    return P.to(device)


def sample_underlying_data(batch_size: int, d:int = 2, turns:float= 2.5, noise_std:float = 0.01, device:str = "cpu"):
    """Sample NUM_POINTS from the underlying 2-dim distribution (spiral)."""
    if d != 2:
        raise NotImplementedError(f"only d=2 is implemented, got d={d}")
    t = torch.rand(batch_size, NUM_POINTS, device=device) ** 0.5
    theta = 2 * math.pi * turns * t
    r = 2.0 * t
    nx = torch.randn(batch_size, NUM_POINTS, device=device) * noise_std
    ny = torch.randn(batch_size, NUM_POINTS, device=device) * noise_std
    x = r * torch.cos(theta) + nx
    y = r * torch.sin(theta) + ny
    # print(x.shape, y.shape, torch.stack([x,y], dim = -1).shape)
    return torch.stack([x, y], dim = -1)


def sample_observations(batch_size: int, P: torch.Tensor, device:str = "cpu"):
    x = sample_underlying_data(batch_size, device=device)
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
            nn.Linear(hidden_dim, D), # Output --> D dimensional data (what we map back)
        )

    def forward(self,z, t):
        # z: (batch_size, num_points, D), t: (batch_size,)
        # Expand t to match the num_points dimension of z
        t_expanded = t[:, None, None].expand(-1, z.shape[1], -1)
        ip_t = torch.cat([z, t_expanded], dim=-1)
        return self.net(ip_t)


def sample_t(batch_size: int, mu: float = -0.8, sigma: float = 0.8, device: str = "cpu"):
    s = mu + sigma * torch.randn(batch_size, device=device)
    return torch.sigmoid(s) # return (B,) random number between (0,1)


def compute_v_loss(model: torch.nn.Module, x: torch.Tensor, eps: torch.Tensor, t: torch.Tensor, pred_type: str = "x-pred"):
    """
    Shared loss computation for training and validation.
    x is the observed D-dimensional data.
    """
    # print(t.shape, x.shape, eps.shape)
    v_target = x - eps
    z_t = t[:, None, None] * x + (1 - t)[:, None, None] * eps
    out = model(z_t, t) # Model (net_theta(z_t, t))

    denom_1mt = (1 - t).clamp_min(clip)[:, None, None]
    denom_t = t.clamp_min(clip)[:, None, None]

    if pred_type == "x-pred":
        v_pred = (out - z_t) / denom_1mt
    elif pred_type == "eps-pred":
        v_pred = (z_t - out) / denom_t
    elif pred_type == "v-pred":
        v_pred = out
    else:
        raise ValueError("pred_type must be one of {'x-pred','eps-pred','v-pred'}")

    return F.mse_loss(v_pred, v_target)


def model_step(model: torch.nn.Module, P: torch.Tensor, optimizer: torch.optim.Optimizer, pred_type: str = "x-pred", device: str = "cpu"):
    model.train()

    # Sample a batch of data from the sample generation function
    onManifold, offManifold = sample_observations(batch_size = BATCH_SIZE, P = P, device=device)
    x_train = offManifold.to(device) # Higher Dimensional Data

    eps = torch.randn_like(x_train)
    t = sample_t(batch_size = BATCH_SIZE, device=device)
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

    denom = (1 - t).clamp_min(clip)[:, None, None]
    if pred_type == "x-pred":
        x_pred = out
        v_pred = (x_pred - z) / denom
    elif pred_type == "eps-pred":
        eps_pred = out
        v_pred = (z - eps_pred) / t[:, None, None].clamp_min(clip)
    elif pred_type == "v-pred":
        v_pred = out
    else:
        raise ValueError("pred_type must be one of {'x-pred','eps-pred','v-pred'}")

    return v_pred


@torch.no_grad()
def sample_heun(model: torch.nn.Module, D: int, num_steps: int = 50, pred_type: str = "x-pred", device: str = "cpu"):
    """
        - Sample from the model using Heun's method to solve the ODE defined by the model's velocity field
        - This is a simple ODE solver that is more accurate than Euler's method and is commonly used in diffusion models for sampling
    """
    # Model expects (batch_size, NUM_POINTS, D). We use batch_size=1 for generation.
    z = torch.randn(1, NUM_POINTS, D, device=device)  # Start from Gaussian noise

    dt = 1.0 / num_steps
    for i in range(num_steps):
        t = torch.full((1,), i / num_steps, device=device)
        t_next = torch.full((1,), (i + 1) / num_steps, device=device)

        k1 = velocity_from_model(model, z, t, pred_type)
        z_euler = z + dt * k1 # Euler step to get the intermediate step we want.
        k2 = velocity_from_model(model, z_euler, t_next, pred_type)

        z = z + 0.5 * dt * (k1 + k2)

    return z[0] # Strip the batch dimension to return (NUM_POINTS, D)


@torch.no_grad()
def project_back_to_2d(samples_D, P):
    # Since P has orthonormal columns, x_hat_est = P^T x
    return samples_D @ P


def run_experiment(D: int, d:int, pred_type: str = "x-pred", steps: int = 5000, lr: float = 1e-3, weight_decay: float = 0.0, log_every: int = 10, device: str = "cpu"):
    P = make_projection(D, d = 2, device=device) # Make the projection matrci

    model = Model(D=D, hidden_dim=256).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay, betas = (beta1, beta2))

    # Fixed validation batch in observed D-dimensional space.
    _, val_data = sample_observations(batch_size = BATCH_SIZE, P = P, device=device) # Sample Validation Data (Fixed Beforehand)
    eps_val = torch.randn_like(val_data) # Noise sampling (N(0,I))
    t_val = sample_t(batch_size = BATCH_SIZE, device=device) # logit normal timestep sampling

    train_history = []
    val_history = []

    print(f"\nRunning experiment with D={D}, pred_type={pred_type}")
    for step in range(steps):
        train_loss = model_step(model, P, optimizer, pred_type=pred_type, device=device)

        if step % log_every == 0:
            val_loss = validate(model, val_data, eps_val, t_val, pred_type=pred_type)
            train_history.append((step, train_loss))
            val_history.append((step, val_loss))
            print(f"step={step:>5d} | train={train_loss:.4f} | val={val_loss:.4f}")

    gen_D = sample_heun(model, D=D, num_steps=50, pred_type=pred_type, device=device)
    gen_2d = project_back_to_2d(gen_D, P).cpu()
    return model, P, gen_2d, train_history, val_history
