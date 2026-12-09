"""Distribution, denoising, weight-spectrum, and rank-bottleneck metrics."""

import math

import torch

from .data import fourier_group_indices, signal_scale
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


FOURIER_METRIC_KEYS = (
    "fourier_mean_normalized_radius",
    "fourier_radial_mae",
    "fourier_radial_rmse",
    "fourier_phase_error",
    "fourier_phase_consistency",
    "fourier_valid_phase_fraction",
    "fourier_in_subspace_nearest_manifold_nmse",
    "fourier_nearest_manifold_nmse",
)


def state_dict_parameter_count(state_dict: dict) -> int:
    """Compute parameter count from a saved Model state_dict, excluding scalar buffers."""
    return sum(int(v.numel()) for k, v in state_dict.items() if k != "skip_sign")


def _max_group_projection(c_g: torch.Tensor, s_g: torch.Tensor, freqs: torch.Tensor, *, chunk_size: int = 1024) -> torch.Tensor:
    """Return max_{u in [0, 2*pi)} sum_k (c_k cos(k u) + s_k sin(k u)) per sample."""
    n_samples = c_g.shape[0]
    if c_g.shape[1] == 1:
        return torch.hypot(c_g[:, 0], s_g[:, 0])
    max_freq = int(freqs.max().item())
    n_grid = max(1024, 16 * max_freq)
    step = 2.0 * math.pi / n_grid
    grid = torch.arange(n_grid, dtype=torch.float64) * step
    ang = grid[:, None] * freqs[None, :]
    basis = torch.stack((ang.cos(), ang.sin()), dim=-1).reshape(n_grid, -1)
    flat_g = torch.stack((c_g, s_g), dim=-1).reshape(n_samples, -1)
    offsets = torch.linspace(-1.0, 1.0, 33, dtype=torch.float64)

    out = torch.empty(n_samples, dtype=torch.float64)
    for start in range(0, n_samples, chunk_size):
        stop = min(start + chunk_size, n_samples)
        dots = flat_g[start:stop] @ basis.T
        u_best = grid[dots.argmax(dim=1)]
        cur_step = step
        cb, sb = c_g[start:stop], s_g[start:stop]
        best_vals = None
        for _ in range(2):
            cand_u = u_best[:, None] + cur_step * offsets[None, :]
            cand_ang = cand_u[:, :, None] * freqs[None, None, :]
            cand_dots = (cb[:, None, :] * cand_ang.cos() + sb[:, None, :] * cand_ang.sin()).sum(dim=-1)
            best_idx = cand_dots.argmax(dim=1)
            rows = torch.arange(stop - start)
            u_best = cand_u[rows, best_idx]
            best_vals = cand_dots[rows, best_idx]
            cur_step /= 16.0
        out[start:stop] = best_vals
    return out


@torch.no_grad()
def fourier_geometry_metrics(samples_D: torch.Tensor, samples_features: torch.Tensor | None, P: torch.Tensor, config) -> dict:
    """Compute Fourier radial error, within-group phase consistency/coverage, and nearest-manifold NMSE."""
    if config.distribution != "fourier":
        return {}
    z, projection = _validate_subspace_inputs(samples_D, P)
    K = int(config.harmonics)
    d = int(config.fourier_latent_dim)
    grouping = config.fourier_grouping
    D = projection.shape[0]
    if projection.shape[1] != 2 * K:
        raise ValueError(f"Expected projection with {2 * K} columns, got {projection.shape[1]}")
    feat = (z @ projection) if samples_features is None else samples_features.detach().cpu().to(dtype=torch.float64)
    if feat.shape != (z.shape[0], 2 * K):
        raise ValueError(f"Expected features shape ({z.shape[0]}, {2 * K}), got {tuple(feat.shape)}")
    if not torch.isfinite(feat).all():
        raise FloatingPointError("Fourier metrics require finite feature projections")

    scale = signal_scale(config, D)
    true_energy = scale ** 2
    true_radius = scale / math.sqrt(K)
    n_samples = feat.shape[0]

    pairs = feat.reshape(n_samples, K, 2) / true_radius
    radii = pairs.norm(dim=-1)
    angles = torch.atan2(pairs[..., 1], pairs[..., 0])
    valid_r = radii > 0.1

    group_idx = fourier_group_indices(K, d, grouping, device="cpu")
    group_lists = [[i for i in range(K) if int(group_idx[i].item()) == g] for g in range(d)]

    defined_errors = []
    num_pairs = 0
    total_valid = 0
    for idx_list in group_lists:
        if len(idx_list) < 2:
            continue
        i0 = idx_list[0]
        f0 = i0 + 1
        for i in idx_list[1:]:
            f = i + 1
            gcd_val = math.gcd(f0, f)
            a0, af = f0 // gcd_val, f // gcd_val
            valid = valid_r[:, i0] & valid_r[:, i]
            cnt = int(valid.sum().item())
            num_pairs += 1
            total_valid += cnt
            if cnt > 0:
                err = 1.0 - torch.cos(a0 * angles[valid, i] - af * angles[valid, i0])
                defined_errors.append(err.mean().item())

    if num_pairs == 0:
        phase_error = math.nan
        phase_consistency = math.nan
        valid_phase_fraction = math.nan
    elif not defined_errors:
        phase_error = math.nan
        phase_consistency = math.nan
        valid_phase_fraction = 0.0
    else:
        phase_error = float(sum(defined_errors) / len(defined_errors))
        phase_consistency = float(1.0 - phase_error)
        valid_phase_fraction = float(total_valid / (n_samples * num_pairs))

    feat_pairs = feat.reshape(n_samples, K, 2)
    max_dot_sum = torch.zeros(n_samples, dtype=torch.float64)
    for idx_list in group_lists:
        freqs = torch.tensor([i + 1 for i in idx_list], dtype=torch.float64)
        c_g = feat_pairs[:, idx_list, 0]
        s_g = feat_pairs[:, idx_list, 1]
        max_dot_sum += (scale / math.sqrt(K)) * _max_group_projection(c_g, s_g, freqs)

    feat_norm_sq = feat.square().sum(dim=-1)
    in_sub_dist_sq = (feat_norm_sq + true_energy - 2.0 * max_dot_sum).clamp_min(0.0)
    in_sub_nearest_nmse = in_sub_dist_sq.mean().item() / max(true_energy, 1e-12)
    ortho_energy = orthogonal_residual_energy(z, projection)
    nearest_nmse = in_sub_nearest_nmse + ortho_energy / max(true_energy, 1e-12)

    return {
        "fourier_mean_normalized_radius": radii.mean().item(),
        "fourier_radial_mae": (radii - 1.0).abs().mean().item(),
        "fourier_radial_rmse": (radii - 1.0).square().mean().sqrt().item(),
        "fourier_phase_error": phase_error,
        "fourier_phase_consistency": phase_consistency,
        "fourier_valid_phase_fraction": valid_phase_fraction,
        "fourier_in_subspace_nearest_manifold_nmse": in_sub_nearest_nmse,
        "fourier_nearest_manifold_nmse": nearest_nmse,
    }


def enrich_record_metrics(record: dict, projection: torch.Tensor, config) -> dict:
    """Return a shallow-copied record with parameter_count and Fourier geometry metrics filled in."""
    metrics = dict(record.get("metrics", {}))
    if "parameter_count" not in metrics and "model_state_dict" in record:
        metrics["parameter_count"] = state_dict_parameter_count(record["model_state_dict"])
    if (
        config.distribution == "fourier"
        and "samples_D" in record
        and any(k not in metrics for k in FOURIER_METRIC_KEYS)
    ):
        metrics.update(
            fourier_geometry_metrics(
                record["samples_D"],
                record.get("samples_features"),
                projection,
                config,
            )
        )
    updated = dict(record)
    updated["metrics"] = metrics
    return updated
