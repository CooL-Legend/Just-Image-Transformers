"""Distribution, denoising, weight-spectrum, and rank-bottleneck metrics."""

import math

import torch

from .losses import _prediction_to_velocity, _prediction_to_x0


def _validate_subspace_inputs(samples_D: torch.Tensor, P: torch.Tensor):
    z = samples_D.detach().cpu().to(dtype=torch.float64)
    projection = P.detach().cpu().to(dtype=torch.float64)
    if z.ndim != 2 or projection.ndim != 2 or z.shape[1] != projection.shape[0] or len(z) == 0:
        raise ValueError("Require samples (N, D) and projection (D, d)")
    if not torch.isfinite(z).all() or not torch.isfinite(projection).all():
        raise FloatingPointError("Subspace metrics require finite inputs")
    return z, projection


@torch.no_grad()
def sliced_wasserstein_1(samples, reference, num_directions=128):
    """Mean 1D Wasserstein-1 over fixed unit directions in feature coordinates."""
    samples = torch.as_tensor(samples).detach().cpu().to(dtype=torch.float64)
    reference = torch.as_tensor(reference).detach().cpu().to(dtype=torch.float64)
    if samples.ndim != 2 or samples.shape[1] < 1 or samples.shape != reference.shape or len(samples) == 0:
        raise ValueError("Use nonempty, equally sized (N, d) samples and reference")
    if not torch.isfinite(samples).all() or not torch.isfinite(reference).all():
        raise FloatingPointError("Distribution metrics require finite samples")
    if not isinstance(num_directions, int) or num_directions < 1:
        raise ValueError("num_directions must be positive")
    if samples.shape[1] == 2:
        angles = torch.arange(num_directions, dtype=torch.float64) * (math.pi / num_directions)
        directions = torch.stack((angles.cos(), angles.sin()), dim=0)
    else:
        generator = torch.Generator().manual_seed(42)
        directions = torch.randn(samples.shape[1], num_directions, generator=generator, dtype=torch.float64)
        directions /= directions.norm(dim=0, keepdim=True)
    a = (samples @ directions).sort(dim=0).values
    b = (reference @ directions).sort(dim=0).values
    return (a - b).abs().mean().item()


@torch.no_grad()
def orthogonal_residual_energy(samples_D, P):
    """Mean squared Euclidean norm outside the embedded subspace: E[||(I - P P^T) x||^2]."""
    z, projection = _validate_subspace_inputs(samples_D, P)
    residual = z - (z @ projection) @ projection.T
    return residual.square().sum(dim=-1).mean().item()


@torch.no_grad()
def off_plane_rms(samples_D, P):
    """RMS Euclidean distance to the embedded plane, without dimension normalization."""
    return math.sqrt(orthogonal_residual_energy(samples_D, P))


@torch.no_grad()
def in_subspace_energy(samples_D, P):
    """Mean squared Euclidean norm inside the embedded subspace: E[||P^T x||^2]."""
    z, projection = _validate_subspace_inputs(samples_D, P)
    return (z @ projection).square().sum(dim=-1).mean().item()


@torch.no_grad()
def denoising_metrics(
    model: torch.nn.Module,
    x_true: torch.Tensor,
    noise: torch.Tensor,
    t: torch.Tensor,
    P: torch.Tensor,
    pred_type: str,
    *,
    batch_size: int = 1024,
    denominator_eps: float = 0.05,
):
    """Evaluate held-out velocity MSE, converted x-space NMSE, in-subspace MSE, and residual energy."""
    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    projection = P.detach().cpu().to(dtype=torch.float64)
    n_samples, D = x_true.shape
    d_lin = projection.shape[1]

    v_sq_sum = 0.0
    x_sq_sum = 0.0
    x_true_sq_sum = 0.0
    in_sub_sq_sum = 0.0
    ortho_sq_sum = 0.0

    for start in range(0, n_samples, batch_size):
        stop = min(start + batch_size, n_samples)
        xb = x_true[start:stop].to(device=device, dtype=dtype)
        eb = noise[start:stop].to(device=device, dtype=dtype)
        tb = t[start:stop].to(device=device, dtype=dtype)
        zb = tb[:, None] * xb + (1 - tb[:, None]) * eb
        vb_true = xb - eb

        out = model(zb, tb)
        v_pred = _prediction_to_velocity(out, zb, tb, pred_type, denominator_eps=denominator_eps)
        x_hat = _prediction_to_x0(out, zb, tb, pred_type, denominator_eps=denominator_eps)
        if not (torch.isfinite(v_pred).all() and torch.isfinite(x_hat).all()):
            raise FloatingPointError(f"Non-finite denoising prediction for {pred_type}")

        xb64 = xb.detach().cpu().to(torch.float64)
        vb64 = vb_true.detach().cpu().to(torch.float64)
        vp64 = v_pred.detach().cpu().to(torch.float64)
        xh64 = x_hat.detach().cpu().to(torch.float64)

        v_sq_sum += (vp64 - vb64).square().sum().item()
        x_err = xh64 - xb64
        x_sq_sum += x_err.square().sum().item()
        x_true_sq_sum += xb64.square().sum().item()
        in_sub_sq_sum += (x_err @ projection).square().sum().item()
        ortho_res = xh64 - (xh64 @ projection) @ projection.T
        ortho_sq_sum += ortho_res.square().sum().item()

    total_elems = n_samples * D
    in_subspace_mse = in_sub_sq_sum / n_samples
    return {
        "heldout_velocity_mse": v_sq_sum / total_elems,
        "converted_x_mse": x_sq_sum / total_elems,
        "converted_x_nmse": x_sq_sum / max(x_true_sq_sum, 1e-12),
        "in_subspace_mse": in_subspace_mse,
        "in_subspace_mse_per_coord": in_subspace_mse / d_lin,
        "denoise_orthogonal_residual_energy": ortho_sq_sum / n_samples,
    }


def _optimal_rank_h_bound(D: int, d_lin: int, hidden_dim: int, t: float, pred_type: str):
    """Exact rank-h linear lower bound under Sigma_x = (D/d_lin) P P^T, Sigma_eps = I_D."""
    sig_var = D / d_lin
    denom = (t ** 2) * sig_var + (1.0 - t) ** 2
    wiener_x = (sig_var * (1.0 - t) ** 2) / denom
    n_ortho = D - d_lin
    rank_cap = min(hidden_dim, D)

    if pred_type == "x-pred":
        # Orthogonal coordinates have x_perp = 0 (zero cost to drop), so all capacity goes to signal.
        kept_sig = min(rank_cap, d_lin)
        dropped_sig = d_lin - kept_sig
        x_se = kept_sig * wiener_x + dropped_sig * sig_var
        v_se = x_se / ((1.0 - t) ** 2)
        return {"theoretical_v_mse_bound": v_se / D, "theoretical_x_nmse_bound": x_se / D}

    if pred_type == "v-pred":
        # Best per-direction velocity MSE gain from keeping a signal vs orthogonal direction.
        sig_kept_v = wiener_x / ((1.0 - t) ** 2)
        sig_drop_v = sig_var + 1.0
        sig_gain = sig_drop_v - sig_kept_v
        ortho_drop_v = 1.0  # E[v_perp^2] = 1, converted x error = (1-t)^2
        ortho_gain = 1.0  # Bayes optimal v_perp = -z_perp/(1-t) achieves 0 error
        if sig_gain >= ortho_gain:
            kept_sig = min(rank_cap, d_lin)
            kept_ortho = min(rank_cap - kept_sig, n_ortho)
        else:
            kept_ortho = min(rank_cap, n_ortho)
            kept_sig = min(rank_cap - kept_ortho, d_lin)
        v_se = kept_sig * sig_kept_v + (d_lin - kept_sig) * sig_drop_v + (n_ortho - kept_ortho) * ortho_drop_v
        x_se = (
            kept_sig * wiener_x
            + (d_lin - kept_sig) * (((1.0 - t) ** 2) * (sig_var + 1.0))
            + (n_ortho - kept_ortho) * ((1.0 - t) ** 2)
        )
        return {"theoretical_v_mse_bound": v_se / D, "theoretical_x_nmse_bound": x_se / D}

    if pred_type == "eps-pred":
        # Dropping any direction sets eps_hat=0 => v error 1/t^2, x error ((1-t)/t)^2.
        sig_kept_v = wiener_x / ((1.0 - t) ** 2)
        sig_drop_v = 1.0 / (t ** 2)
        sig_gain = sig_drop_v - sig_kept_v
        ortho_drop_v = 1.0 / (t ** 2)
        if sig_gain >= ortho_drop_v:
            kept_sig = min(rank_cap, d_lin)
            kept_ortho = min(rank_cap - kept_sig, n_ortho)
        else:
            kept_ortho = min(rank_cap, n_ortho)
            kept_sig = min(rank_cap - kept_ortho, d_lin)
        v_se = kept_sig * sig_kept_v + (d_lin - kept_sig) * sig_drop_v + (n_ortho - kept_ortho) * ortho_drop_v
        drop_x_coeff = ((1.0 - t) / t) ** 2
        x_se = (
            kept_sig * wiener_x
            + (d_lin - kept_sig) * drop_x_coeff
            + (n_ortho - kept_ortho) * drop_x_coeff
        )
        return {"theoretical_v_mse_bound": v_se / D, "theoretical_x_nmse_bound": x_se / D}

    raise ValueError(f"Unknown pred_type {pred_type!r}")


def theoretical_rank_bounds(D: int, d_lin: int, hidden_dim: int, pred_type: str, t_values):
    """Return per-timestep and average theoretical rank-h linear lower bounds."""
    rows = []
    for t_val in t_values:
        bound = _optimal_rank_h_bound(D, d_lin, hidden_dim, float(t_val), pred_type)
        rows.append({"t": float(t_val), **bound})
    avg_v = sum(row["theoretical_v_mse_bound"] for row in rows) / len(rows)
    avg_x = sum(row["theoretical_x_nmse_bound"] for row in rows) / len(rows)
    return {
        "per_t": rows,
        "mean_theoretical_v_mse_bound": avg_v,
        "mean_theoretical_x_nmse_bound": avg_x,
    }


@torch.no_grad()
def per_timestep_denoising_metrics(
    model: torch.nn.Module,
    x_true: torch.Tensor,
    noise: torch.Tensor,
    times,
    P: torch.Tensor,
    pred_type: str,
    *,
    hidden_dim: int = 256,
    batch_size: int = 1024,
    denominator_eps: float = 0.05,
):
    """Evaluate denoising metrics and theoretical rank-h bounds across a fixed t grid."""
    D = x_true.shape[1]
    d_lin = P.shape[1]
    param = next(model.parameters())
    rows = []
    for t_val in times:
        t_tensor = torch.full((x_true.shape[0],), float(t_val), dtype=x_true.dtype, device=x_true.device)
        metrics = denoising_metrics(
            model, x_true, noise, t_tensor, P, pred_type,
            batch_size=batch_size, denominator_eps=denominator_eps,
        )
        if getattr(model, "skip_mode", "none") != "none" and hasattr(model, "skip_coeff"):
            t_probe = t_tensor[:1].to(device=param.device, dtype=param.dtype)
            z_probe = torch.zeros((1, D), dtype=param.dtype, device=param.device)
            metrics["skip_coeff"] = float(model.skip_coeff(t_probe, z_probe).reshape(-1)[0].item())
        bound = _optimal_rank_h_bound(D, d_lin, hidden_dim, float(t_val), pred_type)
        rows.append({"t": float(t_val), **metrics, **bound})
    return rows


@torch.no_grad()
def output_weight_spectrum(model: torch.nn.Module, P: torch.Tensor):
    """Compute singular values of W_out and its projections onto/orthogonal to span(P)."""
    linear_layers = [layer for layer in model.net if isinstance(layer, torch.nn.Linear)]
    out_weight = linear_layers[-1].weight.detach().cpu().to(dtype=torch.float64)
    projection = P.detach().cpu().to(dtype=torch.float64)
    sv = torch.linalg.svdvals(out_weight)
    w_in = projection.T @ out_weight
    sv_in = torch.linalg.svdvals(w_in)
    w_perp = out_weight - projection @ w_in
    sv_perp = torch.linalg.svdvals(w_perp)

    total_energy = out_weight.square().sum().item()
    in_energy = w_in.square().sum().item()
    sv_sq = sv.square()
    probs = sv_sq / sv_sq.sum().clamp_min(1e-12)
    nonzero = probs[probs > 1e-15]
    effective_rank = math.exp(-(nonzero * nonzero.log()).sum().item()) if nonzero.numel() > 0 else 0.0
    return {
        "singular_values": sv.tolist(),
        "in_subspace_singular_values": sv_in.tolist(),
        "orthogonal_singular_values": sv_perp.tolist(),
        "summary": {
            "sv_max": sv[0].item(),
            "sv_min": sv[-1].item(),
            "sv_median": sv.median().item(),
            "effective_rank": effective_rank,
            "in_subspace_sv_max": sv_in[0].item(),
            "perp_sv_max": sv_perp[0].item(),
            "in_subspace_weight_energy_frac": in_energy / max(total_energy, 1e-12),
        },
    }
