"""Bayes-optimal denoising benchmark (E4A) via factored Fourier quadrature and checkpoint comparison."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import platform
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from scipy import special

from .checkpoints import atomic_json, read_json
from .config import (
    DEFAULT_DENOISING_TIMES,
    E1_HARMONICS,
    E2_INTRINSIC_DIMS,
    E4A_DEFAULT_GRID_SIZE,
    E4A_GRID_SIZES,
    E4A_SOLVER_VERSION,
    PROJECT_ROOT,
    SEEDS,
    eps,
    experiment_preset,
)
from .data import fourier_group_indices, make_projection, sample_observations, signal_scale
from .losses import _prediction_to_velocity, _prediction_to_x0, sample_t
from .model import Model
from .reporting import aggregate_metrics_frame
from .runtime import get_device, make_generator, stream_seed, synchronize


@dataclass(frozen=True)
class BayesSolverSettings:
    """Numerical quadrature settings included in E4A cache validity checks."""

    solver_version: str = E4A_SOLVER_VERSION
    coarse_grid: int = E4A_DEFAULT_GRID_SIZE
    grid_sizes: tuple[int, ...] = E4A_GRID_SIZES
    adaptive: bool = True
    refine_factor: int = 16
    max_levels: int = 5
    lip_tol: float = 1e-3
    geom_tol: float = 1e-3
    mass_tol: float = 1e-9
    log_cutoff: float = 45.0
    max_active_points: int = 65536
    chunk_size: int = 512
    coarse_dtype: str = "auto"  # "auto" -> float64 on cpu/cuda, float32 on mps
    refine_dtype: str = "float64"

    def to_dict(self, *, resolved_coarse_dtype: str = "float64") -> dict:
        return dict(
            solver_version=self.solver_version,
            coarse_grid=int(self.coarse_grid),
            grid_sizes=[int(g) for g in self.grid_sizes],
            adaptive=bool(self.adaptive),
            refine_factor=int(self.refine_factor),
            max_levels=int(self.max_levels),
            lip_tol=float(self.lip_tol),
            geom_tol=float(self.geom_tol),
            mass_tol=float(self.mass_tol),
            log_cutoff=float(self.log_cutoff),
            max_active_points=int(self.max_active_points),
            chunk_size=int(self.chunk_size),
            coarse_dtype=resolved_coarse_dtype if self.coarse_dtype == "auto" else self.coarse_dtype,
            refine_dtype=self.refine_dtype,
        )


def detect_bayes_runtime(device: str | None = None, *, coarse_dtype: str = "auto") -> dict:
    """Detect host OS, available PyTorch backends, and precision policy."""
    chosen = get_device() if device is None else str(device)
    kind = chosen.split(":")[0]
    if kind not in ("cpu", "cuda", "mps"):
        raise ValueError(f"Unsupported device {chosen!r}")
    if kind == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable on this host")
    if kind == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable on this host")

    if coarse_dtype == "auto":
        # Apple MPS does not support float64; screen in float32 with FP margin, certify/refine in float64.
        resolved_coarse_dtype = "float32" if kind == "mps" else "float64"
    elif coarse_dtype in ("float32", "float64"):
        if kind == "mps" and coarse_dtype == "float64":
            raise ValueError("MPS backend does not support float64; use coarse_dtype='float32' or device='cpu'")
        resolved_coarse_dtype = coarse_dtype
    else:
        raise ValueError("coarse_dtype must be 'auto', 'float32', or 'float64'")

    default_roots = {
        "e2_intrinsic": PROJECT_ROOT / "results" / "e2_intrinsic_dim",
        "e3b": PROJECT_ROOT / "results" / "e3b_intrinsic_width",
        "e1": PROJECT_ROOT / "results" / "e1_fourier",
        "e3a": PROJECT_ROOT / "results" / "e3a_rank_width",
        "e3_convergence": PROJECT_ROOT / "results" / "e3_convergence",
    }
    return dict(
        os_sys=sys.platform,
        platform=platform.platform(),
        python=sys.version.split()[0],
        torch_version=torch.__version__,
        cuda_available=bool(torch.cuda.is_available()),
        mps_available=bool(torch.backends.mps.is_available()),
        device=chosen,
        coarse_device=chosen,
        coarse_dtype=resolved_coarse_dtype,
        refine_device="cuda" if kind == "cuda" else "cpu",
        refine_dtype="float64",
        available_model_roots={name: path.is_dir() for name, path in default_roots.items()},
    )


def _bayes_data_settings(config) -> dict:
    """Extract canonical manifold, normalization, time, and test-batch settings (hardware-independent)."""
    if config.distribution != "fourier":
        raise ValueError(f"E4A Bayes benchmark requires Fourier distribution, got {config.distribution!r}")
    settings = dict(
        pipeline_version=int(config.pipeline_version),
        distribution="fourier",
        harmonics=int(config.harmonics),
        fourier_latent_dim=int(config.fourier_latent_dim),
        fourier_grouping=str(config.fourier_grouping),
        dimensions=[int(d) for d in config.dimensions],
        signal_normalization=str(config.signal_normalization),
        nested_projection=bool(config.nested_projection),
        per_seed_projection=bool(config.per_seed_projection),
        test_samples=int(config.test_samples),
        time_mu=float(config.time_mu),
        time_sigma=float(config.time_sigma),
        t_min=float(config.t_min),
        t_max=float(config.t_max),
        t_range_mode=str(config.t_range_mode),
        denoising_eval_times=[float(t) for t in config.denoising_eval_times],
    )
    if config.signal_normalization == "fixed_energy":
        settings["target_signal_energy"] = float(config.target_signal_energy)
    return settings


def bayes_data_signature(config) -> str:
    """Return hardware-independent SHA-256 signature for the held-out Bayes dataset distribution."""
    return hashlib.sha256(json.dumps(_bayes_data_settings(config), sort_keys=True).encode("utf-8")).hexdigest()


def tensor_fingerprint(*tensors: torch.Tensor) -> str:
    """Compute SHA-256 fingerprint over tensor shapes, dtypes, and contiguous little-endian contents."""
    hasher = hashlib.sha256()
    for tensor in tensors:
        cpu_t = tensor.detach().cpu().contiguous()
        arr = np.ascontiguousarray(cpu_t.numpy())
        arr_le = arr.astype(arr.dtype.newbyteorder("<"), copy=False)
        hasher.update(repr(tuple(cpu_t.shape)).encode("utf-8"))
        hasher.update(str(cpu_t.dtype).encode("utf-8"))
        hasher.update(arr_le.tobytes())
    return hasher.hexdigest()


def build_e4a_datasets(
    *,
    scope: str = "all",
    harmonics=E1_HARMONICS,
    intrinsic_dims=E2_INTRINSIC_DIMS,
    e2_harmonics: int = 64,
    dimensions=(512,),
    seeds=tuple(SEEDS),
    test_samples: int = 10000,
    denoising_eval_times=DEFAULT_DENOISING_TIMES,
    output_root: Path | str | None = None,
    **overrides,
) -> dict[tuple[int, int], dict]:
    """Build ordered unique (K, d) specs with E2 priority first and deduplicated shared (64, 1)."""
    if scope not in ("all", "e2", "e1"):
        raise ValueError("scope must be 'all', 'e2', or 'e1'")
    base_e2 = experiment_preset("e2_intrinsic_dim")
    base_e1 = experiment_preset("e1_fourier")
    root = Path(output_root) if output_root is not None else PROJECT_ROOT / "results" / "e4_bayes"

    specs: dict[tuple[int, int], dict] = {}
    if scope in ("all", "e2"):
        for d in intrinsic_dims:
            key = (int(e2_harmonics), int(d))
            cfg = replace(
                base_e2,
                harmonics=key[0],
                fourier_latent_dim=key[1],
                dimensions=tuple(int(dim) for dim in dimensions),
                seeds=tuple(int(s) for s in seeds),
                test_samples=int(test_samples),
                denoising_eval_times=tuple(float(t) for t in denoising_eval_times),
                output_dir=str(root),
                device="cpu",
                **overrides,
            )
            specs[key] = dict(
                key=key,
                K=key[0],
                d=key[1],
                linear_dim=2 * key[0],
                priority="e2_intrinsic",
                sweeps=["e2"],
                config=cfg,
                data_signature=bayes_data_signature(cfg),
            )

    if scope in ("all", "e1"):
        for k in harmonics:
            key = (int(k), 1)
            if key in specs:
                if "e1" not in specs[key]["sweeps"]:
                    specs[key]["sweeps"].append("e1")
                continue
            cfg = replace(
                base_e1,
                harmonics=key[0],
                fourier_latent_dim=1,
                dimensions=tuple(int(dim) for dim in dimensions),
                seeds=tuple(int(s) for s in seeds),
                test_samples=int(test_samples),
                denoising_eval_times=tuple(float(t) for t in denoising_eval_times),
                output_dir=str(root),
                device="cpu",
                **overrides,
            )
            specs[key] = dict(
                key=key,
                K=key[0],
                d=1,
                linear_dim=2 * key[0],
                priority="e1_rank",
                sweeps=["e1"],
                config=cfg,
                data_signature=bayes_data_signature(cfg),
            )
    return specs


def reconstruct_heldout_batch(config, D: int, seed: int) -> dict:
    """Reconstruct exact CPU-seeded v2 held-out denoising tensors matching grouped.finish_group."""
    if config.distribution != "fourier":
        raise ValueError("Only Fourier distributions are supported")
    width = 2 * int(config.harmonics)
    P_cpu = make_projection(
        int(D),
        width,
        device="cpu",
        seed=int(seed),
        nested=bool(config.nested_projection),
        per_seed=bool(config.per_seed_projection),
    )
    denoise_gen = make_generator(stream_seed(int(seed), "test_denoise", int(D)), device="cpu")
    features_true, x_denoise = sample_observations(
        int(config.test_samples), P_cpu, device="cpu", config=config, generator=denoise_gen
    )
    eps_denoise = torch.randn(int(config.test_samples), int(D), generator=denoise_gen)
    t_denoise = sample_t(
        int(config.test_samples),
        mu=float(config.time_mu),
        sigma=float(config.time_sigma),
        t_min=float(config.t_min),
        t_max=float(config.t_max),
        mode=str(config.t_range_mode),
        device="cpu",
        generator=denoise_gen,
    )
    fingerprint = tensor_fingerprint(P_cpu, x_denoise, eps_denoise, t_denoise)
    return dict(
        P=P_cpu,
        features_true=features_true,
        x_denoise=x_denoise,
        eps_denoise=eps_denoise,
        t_denoise=t_denoise,
        eps_features=eps_denoise @ P_cpu,
        eval_data_fingerprint=fingerprint,
    )


def bayes_posterior_exact_rank1(
    z_tilde_g: torch.Tensor,
    t: torch.Tensor | float,
    *,
    scale: float,
    harmonics: int,
) -> torch.Tensor:
    """Closed-form analytical E[f_g(u) | z_tilde_g, t] via Bessel ratio I_1(k)/I_0(k) for |G_g| = 1."""
    z64 = z_tilde_g.detach().cpu().to(dtype=torch.float64)
    if z64.ndim != 2 or z64.shape[1] != 2:
        raise ValueError(f"Single-harmonic Bessel benchmark requires shape (N, 2), got {tuple(z64.shape)}")
    t64 = torch.as_tensor(t, dtype=torch.float64, device="cpu")
    if t64.ndim == 0:
        t64 = t64.expand(z64.shape[0])
    elif tuple(t64.shape) != (z64.shape[0],):
        raise ValueError("t must be scalar or shape (N,) matching z_tilde_g")

    r0 = float(scale) / math.sqrt(float(harmonics))
    norm_z = torch.linalg.norm(z64, dim=-1)
    denom = (1.0 - t64).square()
    kappa = (t64 * r0 * norm_z) / denom

    kappa_np = kappa.numpy()
    i0e = special.i0e(kappa_np)
    i1e = special.i1e(kappa_np)
    ratio_bessel = torch.from_numpy(np.divide(i1e, np.maximum(i0e, 1e-300))).to(dtype=torch.float64)

    radial_weight = torch.where(
        norm_z > 1e-30,
        ratio_bessel / norm_z.clamp_min(1e-30),
        0.5 * (t64 * r0) / denom,
    )
    return (r0 * radial_weight)[:, None] * z64


def _group_feature_layout(K: int, d: int, grouping: str) -> list[dict]:
    group_idx = fourier_group_indices(K, d, grouping, device="cpu")
    groups = []
    for g in range(d):
        harm_indices = [i for i in range(K) if int(group_idx[i].item()) == g]
        raw_freqs = [i + 1 for i in harm_indices]
        # Substitute theta = q_g * u mod 2pi (exact period reduction preserving Uniform(0, 2pi)).
        freq_gcd = math.gcd(*raw_freqs)
        freqs = torch.tensor([f // freq_gcd for f in raw_freqs], dtype=torch.float64)
        coord_cols = []
        for i in harm_indices:
            coord_cols.extend((2 * i, 2 * i + 1))
        groups.append(
            dict(
                group=g,
                harm_indices=harm_indices,
                freq_gcd=freq_gcd,
                freqs=freqs,
                coord_cols=torch.tensor(coord_cols, dtype=torch.long),
            )
        )
    return groups


def _eval_group_basis(
    angles: torch.Tensor,
    freqs: torch.Tensor,
    coeff: float,
    *,
    with_deriv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Evaluate Fourier group basis f_g(u) and optionally exact df_g/du in float64."""
    freqs_b = freqs.view(*([1] * angles.ndim), -1)
    theta = angles[..., None] * freqs_b
    cos_t = theta.cos()
    sin_t = theta.sin()
    feat = coeff * torch.stack((cos_t, sin_t), dim=-1).flatten(start_dim=-2)
    if not with_deriv:
        return feat, None
    scaled_freqs = coeff * freqs_b
    deriv = scaled_freqs[..., :, None] * torch.stack((-sin_t, cos_t), dim=-1)
    deriv = deriv.flatten(start_dim=-2)
    return feat, deriv


def _log_sinhc(x: torch.Tensor) -> torch.Tensor:
    """Overflow-safe float64 evaluation of log(sinh(x) / x) for x >= 0."""
    ax = x.abs()
    x2 = ax * ax
    series = x2 * (1.0 / 6.0 - x2 * (1.0 / 180.0 - x2 / 2835.0))
    safe_ax = ax.clamp_min(1e-2)
    asymp = safe_ax - torch.log(2.0 * safe_ax) + torch.log1p(-torch.exp(-2.0 * safe_ax))
    return torch.where(ax < 0.05, series, asymp)


def _eval_group_basis_full(
    angles: torch.Tensor,
    freqs: torch.Tensor,
    coeff: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate Fourier group basis f_g(u), df_g/du, and d^2 f_g/du^2 in float64."""
    freqs_b = freqs.view(*([1] * angles.ndim), -1)
    theta = angles[..., None] * freqs_b
    cos_t = theta.cos()
    sin_t = theta.sin()
    pair = torch.stack((cos_t, sin_t), dim=-1)
    feat = coeff * pair.flatten(start_dim=-2)
    scaled_freqs = coeff * freqs_b
    deriv = (scaled_freqs[..., :, None] * torch.stack((-sin_t, cos_t), dim=-1)).flatten(start_dim=-2)
    scaled_f2 = -(scaled_freqs * freqs_b)
    deriv2 = (scaled_f2[..., :, None] * pair).flatten(start_dim=-2)
    return feat, deriv, deriv2


_GL12_NODES_NP, _GL12_HALF_WEIGHTS_NP = np.polynomial.legendre.leggauss(12)
_GL12_HALF_WEIGHTS_NP = 0.5 * _GL12_HALF_WEIGHTS_NP
_GL12_TENSOR_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
_GL12_ERR0 = 1e-10
_GL12_ERR1 = 2e-10
_GL12_ERR2 = 5e-10


def _gauss_legendre_12_moments(
    s_flat: torch.Tensor,
    q_flat: torch.Tensor,
    *,
    chunk_elems: int = 250_000,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute log M0, mu1=M1/M0, mu2=M2/M0 of 0.5 int_{-1}^1 exp(s x + q x^2) dx on |s|,|q|<=2."""
    n = int(s_flat.numel())
    if n == 0:
        empty = torch.empty(0, dtype=torch.float64, device=s_flat.device)
        return empty, empty, empty
    dev_key = str(s_flat.device)
    if dev_key not in _GL12_TENSOR_CACHE:
        nodes = torch.tensor(_GL12_NODES_NP, dtype=torch.float64, device=s_flat.device)
        weights = torch.tensor(_GL12_HALF_WEIGHTS_NP, dtype=torch.float64, device=s_flat.device)
        _GL12_TENSOR_CACHE[dev_key] = (nodes, weights)
    xg, wg = _GL12_TENSOR_CACHE[dev_key]
    xg2 = xg * xg
    if n <= chunk_elems:
        arg = s_flat[:, None] * xg[None, :] + q_flat[:, None] * xg2[None, :]
        arg_m = arg.max(dim=-1, keepdim=True).values
        exp_a = torch.exp(arg - arg_m)
        w_exp = exp_a * wg[None, :]
        m0 = w_exp.sum(dim=-1)
        log_m0 = arg_m.squeeze(-1) + torch.log(m0)
        mu1 = (w_exp @ xg) / m0
        mu2 = (w_exp @ xg2) / m0
        return log_m0, mu1, mu2

    log_m0 = torch.empty(n, dtype=torch.float64, device=s_flat.device)
    mu1 = torch.empty(n, dtype=torch.float64, device=s_flat.device)
    mu2 = torch.empty(n, dtype=torch.float64, device=s_flat.device)
    for i0 in range(0, n, chunk_elems):
        i1 = min(i0 + chunk_elems, n)
        arg = s_flat[i0:i1, None] * xg[None, :] + q_flat[i0:i1, None] * xg2[None, :]
        arg_m = arg.max(dim=-1, keepdim=True).values
        exp_a = torch.exp(arg - arg_m)
        w_exp = exp_a * wg[None, :]
        m0 = w_exp.sum(dim=-1)
        log_m0[i0:i1] = arg_m.squeeze(-1) + torch.log(m0)
        mu1[i0:i1] = (w_exp @ xg) / m0
        mu2[i0:i1] = (w_exp @ xg2) / m0
    return log_m0, mu1, mu2


def _dot_group_features(
    z_vec: torch.Tensor,
    angles: torch.Tensor,
    freqs: torch.Tensor,
    coeff: float,
    *,
    with_deriv: bool = False,
    with_deriv2: bool = False,
    max_work_elems: int = 2_000_000,
):
    """Compute per-sample dot products with f_g(angles), f_g'(angles) [, f_g''(angles)] within bounded memory."""
    n_rows, n_pts = angles.shape
    feat_dim = 2 * freqs.numel()
    pt_chunk = max(64, max_work_elems // max(1, n_rows * feat_dim))
    if n_pts <= pt_chunk:
        if with_deriv2:
            feats, derivs, deriv2s = _eval_group_basis_full(angles, freqs, coeff)
            return (
                torch.einsum("nd,nmd->nm", z_vec, feats),
                torch.einsum("nd,nmd->nm", z_vec, derivs),
                torch.einsum("nd,nmd->nm", z_vec, deriv2s),
            )
        feats, derivs = _eval_group_basis(angles, freqs, coeff, with_deriv=with_deriv)
        dots = torch.einsum("nd,nmd->nm", z_vec, feats)
        deriv_dots = torch.einsum("nd,nmd->nm", z_vec, derivs) if with_deriv else None
        return dots, deriv_dots

    dots = torch.empty((n_rows, n_pts), dtype=z_vec.dtype, device=z_vec.device)
    deriv_dots = torch.empty_like(dots) if (with_deriv or with_deriv2) else None
    deriv2_dots = torch.empty_like(dots) if with_deriv2 else None
    for c0 in range(0, n_pts, pt_chunk):
        c1 = min(c0 + pt_chunk, n_pts)
        if with_deriv2:
            feats, derivs, deriv2s = _eval_group_basis_full(angles[:, c0:c1], freqs, coeff)
            dots[:, c0:c1] = torch.einsum("nd,nmd->nm", z_vec, feats)
            deriv_dots[:, c0:c1] = torch.einsum("nd,nmd->nm", z_vec, derivs)
            deriv2_dots[:, c0:c1] = torch.einsum("nd,nmd->nm", z_vec, deriv2s)
        else:
            feats, derivs = _eval_group_basis(angles[:, c0:c1], freqs, coeff, with_deriv=with_deriv)
            dots[:, c0:c1] = torch.einsum("nd,nmd->nm", z_vec, feats)
            if with_deriv:
                deriv_dots[:, c0:c1] = torch.einsum("nd,nmd->nm", z_vec, derivs)
    if with_deriv2:
        return dots, deriv_dots, deriv2_dots
    return dots, deriv_dots


def _expectation_over_angles(
    weights: torch.Tensor,
    angles: torch.Tensor,
    freqs: torch.Tensor,
    coeff: float,
    *,
    weights_d1: torch.Tensor | None = None,
    weights_d2: torch.Tensor | None = None,
    max_work_elems: int = 2_000_000,
) -> torch.Tensor:
    """Compute sum_j [w f_g(u) + w1 f_g'(u) + w2 f_g''(u)] within bounded memory."""
    n_rows, n_pts = angles.shape
    feat_dim = 2 * freqs.numel()
    need_derivs = weights_d1 is not None or weights_d2 is not None
    pt_chunk = max(64, max_work_elems // max(1, n_rows * feat_dim))
    if n_pts <= pt_chunk:
        if need_derivs:
            feats, derivs, deriv2s = _eval_group_basis_full(angles, freqs, coeff)
            acc = weights[..., None] * feats
            if weights_d1 is not None:
                acc = acc + weights_d1[..., None] * derivs
            if weights_d2 is not None:
                acc = acc + weights_d2[..., None] * deriv2s
            return acc.sum(dim=-2)
        feats, _ = _eval_group_basis(angles, freqs, coeff, with_deriv=False)
        return (weights[..., None] * feats).sum(dim=-2)

    out = torch.zeros((n_rows, feat_dim), dtype=weights.dtype, device=weights.device)
    for c0 in range(0, n_pts, pt_chunk):
        c1 = min(c0 + pt_chunk, n_pts)
        if need_derivs:
            feats, derivs, deriv2s = _eval_group_basis_full(angles[:, c0:c1], freqs, coeff)
            acc = weights[:, c0:c1, None] * feats
            if weights_d1 is not None:
                acc = acc + weights_d1[:, c0:c1, None] * derivs
            if weights_d2 is not None:
                acc = acc + weights_d2[:, c0:c1, None] * deriv2s
            out += acc.sum(dim=-2)
        else:
            feats, _ = _eval_group_basis(angles[:, c0:c1], freqs, coeff, with_deriv=False)
            out += (weights[:, c0:c1, None] * feats).sum(dim=-2)
    return out


def _build_coarse_basis(
    freqs: torch.Tensor, coeff: float, grid_size: int, *, dtype: torch.dtype, device: str
) -> torch.Tensor:
    angles = torch.arange(grid_size, dtype=torch.float64, device="cpu") * (2.0 * math.pi / grid_size)
    basis64, _ = _eval_group_basis(angles, freqs, coeff, with_deriv=False)
    return basis64.to(device=device, dtype=dtype)


def _uniform_estimates_from_dots(
    dot_full: torch.Tensor,
    alpha: torch.Tensor,
    basis_full_64: torch.Tensor,
    grid_sizes: tuple[int, ...],
    coarse_grid: int,
) -> dict[int, torch.Tensor]:
    """Evaluate exact nested uniform-grid posterior means using subsets of the coarse grid."""
    out = {}
    dot64 = dot_full.detach().cpu().to(dtype=torch.float64)
    alpha64 = alpha.detach().cpu().to(dtype=torch.float64)
    for g_size in grid_sizes:
        if g_size > coarse_grid or coarse_grid % g_size != 0:
            raise ValueError(f"Grid size {g_size} must divide coarse_grid={coarse_grid}")
        stride = coarse_grid // g_size
        sub_dot = dot64[:, ::stride]
        dot_max = sub_dot.max(dim=-1, keepdim=True).values
        logits = alpha64[:, None] * (sub_dot - dot_max)
        weights = torch.softmax(logits, dim=-1)
        out[int(g_size)] = weights @ basis_full_64[::stride]
    return out


def _refine_group_adaptive_chunk(
    z_sub: torch.Tensor,
    t_sub: torch.Tensor,
    freqs: torch.Tensor,
    *,
    coeff: float,
    coarse_grid: int,
    coarse_dot_sub: torch.Tensor,
    basis0_64: torch.Tensor,
    deriv0_64: torch.Tensor | None,
    deriv20_64: torch.Tensor | None = None,
    uniform_basis_cache: dict | None = None,
    refine_factor: int,
    max_levels: int,
    lip_tol: float,
    geom_tol: float,
    mass_tol: float,
    log_cutoff: float,
    max_active_points: int,
    coarse_used_fp32: bool,
    f_norm: float,
    fp_norm: float,
    fpp_norm: float,
    fppp_norm: float | None = None,
    refine_device: str,
) -> tuple[torch.Tensor, dict]:
    """Certify uniform Level-0 cells or adaptively subdivide intervals in float64 with GL-cubic & mass certification."""
    batch_n = z_sub.shape[0]
    dev = "cpu" if refine_device == "cpu" else refine_device
    z64 = z_sub.detach().to(device=dev, dtype=torch.float64)
    t64 = t_sub.detach().to(device=dev, dtype=torch.float64)
    freqs64 = freqs.to(device=dev, dtype=torch.float64)
    if fppp_norm is None:
        fppp_norm = float(coeff) * math.sqrt(float(freqs.pow(6).sum().item()))
    alpha = t64 / (1.0 - t64).square()
    z_norm = torch.linalg.norm(z64, dim=-1)
    L1 = alpha * z_norm * fp_norm
    L2 = alpha * z_norm * fpp_norm
    L3 = alpha * z_norm * fppp_norm

    h0 = (2.0 * math.pi) / float(coarse_grid)
    half_h0 = 0.5 * h0
    feat_dims = float(2 * freqs.numel())

    # Conservative rounding error margin for float32 MPS screening vs float64 refinement.
    u32 = float(2.0 ** -24)
    u64 = float(2.0 ** -53)
    coarse_u = u32 if coarse_used_fp32 else u64
    eps_fp0 = (4.0 * (feat_dims + 4.0) * coarse_u) * alpha * z_norm * f_norm + (1e-5 if coarse_used_fp32 else 1e-13)
    eps_fp64 = (4.0 * (feat_dims + 4.0) * u64) * alpha * z_norm * f_norm + 1e-13

    # Exact global second-order cell-integral sandwich bound for Level-0 early exit.
    l0_slope_cap = L1 * half_h0
    l0_quad = 0.5 * L2 * (half_h0 ** 2)
    l0_sinhc_ub = torch.minimum(l0_slope_cap, (l0_slope_cap * l0_slope_cap) * (1.0 / 6.0))
    l0_int_err = l0_sinhc_ub + l0_quad + eps_fp0
    geom0 = (fp_norm * half_h0) / max(f_norm, 1e-12)
    geom0_quad = (half_h0 * half_h0 / 6.0) * (fpp_norm / max(f_norm, 1e-12))
    geom0_err = geom0_quad + (geom0 / 3.0) * torch.clamp(l0_slope_cap + l0_quad, max=1.0)
    early_ok = (l0_int_err <= lip_tol) & (geom0_err <= geom_tol) & (geom0 <= 0.1)

    f_hat = torch.empty((batch_n, 2 * freqs.numel()), dtype=torch.float64, device="cpu")
    converged = torch.zeros(batch_n, dtype=torch.bool, device="cpu")
    max_level_used = torch.zeros(batch_n, dtype=torch.long, device="cpu")
    omitted_mass_ub = torch.zeros(batch_n, dtype=torch.float64, device="cpu")
    active_err_ub = l0_int_err.detach().cpu().clone()

    if early_ok.any():
        dot_early = coarse_dot_sub.detach().cpu()[early_ok.cpu()].to(dtype=torch.float64)
        a_early = alpha[early_ok].cpu()
        dot_max = dot_early.max(dim=-1, keepdim=True).values
        w_early = torch.softmax(a_early[:, None] * (dot_early - dot_max), dim=-1)
        f_hat[early_ok.cpu()] = w_early @ basis0_64.cpu()
        converged[early_ok.cpu()] = True
        omitted_mass_ub[early_ok.cpu()] = 0.0

    rem_indices = torch.nonzero(~early_ok, as_tuple=False).squeeze(-1)
    if rem_indices.numel() == 0:
        return f_hat, dict(
            converged=converged,
            max_level=max_level_used,
            omitted_mass_upper=omitted_mass_ub,
            active_err_upper=active_err_ub,
        )

    # Recompute exact float64 Level-0 likelihoods and analytic derivatives for all remaining samples.
    z_rem = z64[rem_indices]
    a_rem = alpha[rem_indices]
    l1_rem = L1[rem_indices]
    l2_rem = L2[rem_indices]
    l3_rem = L3[rem_indices]
    eps64_rem = eps_fp64[rem_indices]

    u0 = torch.arange(coarse_grid, dtype=torch.float64, device=dev) * h0
    F0 = basis0_64.to(device=dev, dtype=torch.float64)
    if deriv0_64 is None or deriv20_64 is None:
        _, F0p, F0pp = _eval_group_basis_full(u0, freqs64, coeff)
    else:
        F0p = deriv0_64.to(device=dev, dtype=torch.float64)
        F0pp = deriv20_64.to(device=dev, dtype=torch.float64)
    if uniform_basis_cache is None:
        uniform_basis_cache = {}
    uniform_basis_cache.setdefault(int(coarse_grid), (u0, F0, F0p, F0pp))
    broad_cell_threshold = 512
    sub_b = max(1, min(64, 1_500_000 // max(1, coarse_grid)))
    for s0 in range(0, rem_indices.numel(), sub_b):
        s1 = min(s0 + sub_b, rem_indices.numel())
        idx_slice = rem_indices[s0:s1]
        zr = z_rem[s0:s1]
        ar = a_rem[s0:s1]
        l1r = l1_rem[s0:s1]
        l2r = l2_rem[s0:s1]
        l3r = l3_rem[s0:s1]
        er = eps64_rem[s0:s1]
        cur_n = s1 - s0

        ell = ar[:, None] * (zr @ F0.T)
        ell_p = ar[:, None] * (zr @ F0p.T)
        ell_pp = ar[:, None] * (zr @ F0pp.T)
        u_cur = u0[None, :].expand(cur_n, coarse_grid)
        mask_cur = torch.ones((cur_n, coarse_grid), dtype=torch.bool, device=dev)
        h_cur = h0
        uniform_n = int(coarse_grid)
        f_shared: torch.Tensor | None = F0
        fp_shared: torch.Tensor | None = F0p
        fpp_shared: torch.Tensor | None = F0pp
        log_z_omit = torch.full((cur_n,), -math.inf, dtype=torch.float64, device=dev)
        ell_obs_max = ell.max(dim=-1, keepdim=True).values

        local_conv = torch.zeros(cur_n, dtype=torch.bool, device=dev)
        local_level = torch.zeros(cur_n, dtype=torch.long, device=dev)
        local_f = torch.zeros((cur_n, 2 * freqs.numel()), dtype=torch.float64, device=dev)
        local_omit = torch.zeros(cur_n, dtype=torch.float64, device=dev)
        local_act = torch.full((cur_n,), math.inf, dtype=torch.float64, device=dev)
        local_idx_map = torch.arange(cur_n, device=dev)

        for level in range(max_levels + 1):
            half_h = 0.5 * h_cur
            slope = ell_p * half_h
            lin = slope.abs()
            q_loc = 0.5 * ell_pp * (half_h ** 2)
            c3 = (1.0 / 6.0) * l3r[:, None] * (half_h ** 3)
            quad = torch.minimum(0.5 * l2r[:, None] * (half_h ** 2), q_loc.abs() + c3)
            sinhc_ub = torch.minimum(lin, (lin * lin) * (1.0 / 6.0))
            sup_shift = torch.minimum(l1r[:, None] * half_h, lin + quad) + er[:, None]
            int_up_shift = torch.minimum(sup_shift, sinhc_ub + quad + er[:, None])
            int_lo_shift = torch.minimum(l1r[:, None] * half_h, quad) + er[:, None]

            cell_sup_ub = torch.where(mask_cur, ell + sup_shift, -math.inf)
            cell_int_ub = torch.where(mask_cur, ell + int_up_shift + math.log(h_cur), -math.inf)

            # Evaluate 12-point Gauss-Legendre local quadratic moments on active cells when cubic remainder allows exit.
            gl_row_ok = (c3.squeeze(-1) + _GL12_ERR0 + er) <= lip_tol
            gl_mask = (
                gl_row_ok[:, None]
                & mask_cur
                & (lin <= 2.0)
                & (q_loc.abs() <= 2.0)
                & (cell_sup_ub >= (ell_obs_max - (log_cutoff + 4.0)))
            )
            has_gl = bool(gl_mask.any().item())
            if has_gl:
                log_m0_flat, mu1_flat, mu2_flat = _gauss_legendre_12_moments(slope[gl_mask], q_loc[gl_mask])
                log_m0 = torch.zeros_like(ell)
                mu1 = torch.zeros_like(ell)
                mu2 = torch.zeros_like(ell)
                log_m0[gl_mask] = log_m0_flat
                mu1[gl_mask] = mu1_flat
                mu2[gl_mask] = mu2_flat
                eff_ell = ell + log_m0
                gl_err = c3 + _GL12_ERR0 + er[:, None]
                eff_up_shift = torch.where(gl_mask, gl_err, int_up_shift)
                eff_lo_shift = torch.where(gl_mask, gl_err, int_lo_shift)
            else:
                mu1 = None
                mu2 = None
                eff_ell = ell
                eff_up_shift = int_up_shift
                eff_lo_shift = int_lo_shift

            log_w_pt = torch.where(mask_cur, eff_ell + math.log(h_cur), -math.inf)
            log_z_kept_pt = torch.logsumexp(log_w_pt, dim=-1)
            log_z_kept_low = torch.logsumexp(
                torch.where(mask_cur, eff_ell - eff_lo_shift + math.log(h_cur), -math.inf),
                dim=-1,
            )

            w_norm = torch.softmax(log_w_pt - log_z_kept_pt[:, None], dim=-1)
            w_norm = torch.where(mask_cur, w_norm, 0.0)
            avg_int_err = (w_norm * eff_up_shift.abs()).sum(dim=-1)

            geom_res = (fp_norm * half_h) / max(f_norm, 1e-12)
            geom_quad_fallback = (half_h * half_h / 6.0) * (fpp_norm / max(f_norm, 1e-12))
            geom_coupled_fallback = (geom_res / 3.0) * torch.clamp(lin + quad, max=1.0)
            geom_cell_fallback = geom_quad_fallback + geom_coupled_fallback
            if has_gl:
                geom_gl = (
                    2.0 * (c3 + _GL12_ERR0 + er[:, None]) * geom_res
                    + (fppp_norm * (half_h ** 3)) / max(6.0 * f_norm, 1e-12)
                    + _GL12_ERR1 * geom_res
                    + 0.5 * _GL12_ERR2 * ((fpp_norm * half_h * half_h) / max(f_norm, 1e-12))
                )
                geom_step_err = (w_norm * torch.where(gl_mask, geom_gl, geom_cell_fallback)).sum(dim=-1)
            else:
                geom_step_err = (w_norm * geom_cell_fallback).sum(dim=-1)

            p_omit_ub = torch.where(
                torch.isfinite(log_z_omit),
                torch.sigmoid(log_z_omit - log_z_kept_low),
                torch.zeros_like(log_z_kept_low),
            )
            is_conv = (
                (avg_int_err <= lip_tol)
                & (geom_step_err <= geom_tol)
                & (geom_res <= 0.1)
                & (p_omit_ub <= mass_tol)
            )

            if is_conv.any() or level == max_levels:
                done_mask = is_conv if level < max_levels else torch.ones_like(is_conv)
                orig_done = local_idx_map[done_mask]
                w_done = w_norm[done_mask]
                if f_shared is not None:
                    f_exp = w_done @ f_shared
                    if has_gl:
                        gl_done = gl_mask[done_mask]
                        if gl_done.any():
                            w1_done = torch.where(gl_done, half_h * w_done * mu1[done_mask], 0.0)
                            w2_done = torch.where(gl_done, 0.5 * (half_h ** 2) * w_done * mu2[done_mask], 0.0)
                            f_exp = f_exp + (w1_done @ fp_shared) + (w2_done @ fpp_shared)
                    local_f[orig_done] = f_exp
                else:
                    w1_arg = None
                    w2_arg = None
                    if has_gl:
                        gl_done = gl_mask[done_mask]
                        if gl_done.any():
                            w1_arg = torch.where(gl_done, half_h * w_done * mu1[done_mask], 0.0)
                            w2_arg = torch.where(gl_done, 0.5 * (half_h ** 2) * w_done * mu2[done_mask], 0.0)
                    local_f[orig_done] = _expectation_over_angles(
                        w_done,
                        u_cur[done_mask],
                        freqs64,
                        coeff,
                        weights_d1=w1_arg,
                        weights_d2=w2_arg,
                    )
                local_conv[orig_done] = is_conv[done_mask]
                local_level[orig_done] = level
                local_omit[orig_done] = p_omit_ub[done_mask]
                local_act[orig_done] = avg_int_err[done_mask]

                keep_next = ~done_mask
                if not keep_next.any() or level == max_levels:
                    break
                local_idx_map = local_idx_map[keep_next]
                zr = zr[keep_next]
                ar = ar[keep_next]
                l1r = l1r[keep_next]
                l2r = l2r[keep_next]
                l3r = l3r[keep_next]
                er = er[keep_next]
                ell = ell[keep_next]
                ell_p = ell_p[keep_next]
                ell_pp = ell_pp[keep_next]
                u_cur = u_cur[keep_next]
                mask_cur = mask_cur[keep_next]
                cell_sup_ub = cell_sup_ub[keep_next]
                cell_int_ub = cell_int_ub[keep_next]
                log_z_kept_pt = log_z_kept_pt[keep_next]
                ell_obs_max = ell_obs_max[keep_next]
                log_z_omit = log_z_omit[keep_next]

            # Dynamic candidate pruning: evaluate uniform stay condition BEFORE committing prune.
            keep_cells = mask_cur & (cell_sup_ub >= (ell_obs_max - log_cutoff))
            best_col = cell_sup_ub.argmax(dim=-1, keepdim=True)
            keep_cells.scatter_(1, best_col, True)

            max_kept = max(1, int(keep_cells.sum(dim=-1).max().item()))
            stay_uniform = (f_shared is not None) and (max_kept > broad_cell_threshold)
            if stay_uniform and uniform_n * 2 <= max_active_points:
                level_factor = 2
            else:
                stay_uniform = False
                pruned_cells = mask_cur & (~keep_cells)
                if pruned_cells.any():
                    cand_step_omit = torch.logsumexp(
                        torch.where(pruned_cells, cell_int_ub, -math.inf), dim=-1
                    )
                    cand_total_omit = torch.logaddexp(log_z_omit, cand_step_omit)
                    est_omit_frac = torch.sigmoid(cand_total_omit - (log_z_kept_pt - 1.0))
                    too_much_omit = est_omit_frac > (0.5 * mass_tol)
                    if too_much_omit.any():
                        keep_cells[too_much_omit] = mask_cur[too_much_omit] & (
                            cell_sup_ub[too_much_omit] >= (ell_obs_max[too_much_omit] - (log_cutoff + 30.0))
                        )
                        keep_cells.scatter_(1, best_col, True)
                        pruned_cells = mask_cur & (~keep_cells)
                        if pruned_cells.any():
                            row_omit = torch.logsumexp(
                                torch.where(pruned_cells, cell_int_ub, -math.inf), dim=-1
                            )
                            still_high = torch.sigmoid(torch.logaddexp(log_z_omit, row_omit) - (log_z_kept_pt - 1.0)) > (
                                0.5 * mass_tol
                            )
                            if still_high.any():
                                keep_cells[still_high] = mask_cur[still_high]
                                pruned_cells = mask_cur & (~keep_cells)
                                row_omit = torch.logsumexp(
                                    torch.where(pruned_cells, cell_int_ub, -math.inf), dim=-1
                                )
                            log_z_omit = torch.where(
                                torch.isfinite(row_omit),
                                torch.logaddexp(log_z_omit, row_omit),
                                log_z_omit,
                            )
                    else:
                        log_z_omit = cand_total_omit

                max_kept = max(1, int(keep_cells.sum(dim=-1).max().item()))
                max_sparse_cells = max(1, max_active_points // max(2, refine_factor))
                if max_kept > max_sparse_cells:
                    # Guard against blowing up per-sample ragged angle tensors on high-dim groups.
                    masked_ub = torch.where(keep_cells, cell_int_ub, -math.inf)
                    _, top_idx = torch.topk(masked_ub, k=min(max_sparse_cells, keep_cells.shape[1]), dim=-1)
                    capped = torch.zeros_like(keep_cells)
                    capped.scatter_(1, top_idx, True)
                    extra_pruned = keep_cells & (~capped)
                    if extra_pruned.any():
                        extra_omit = torch.logsumexp(torch.where(extra_pruned, cell_int_ub, -math.inf), dim=-1)
                        log_z_omit = torch.where(
                            torch.isfinite(extra_omit), torch.logaddexp(log_z_omit, extra_omit), log_z_omit
                        )
                    keep_cells = keep_cells & capped
                    max_kept = max(1, int(keep_cells.sum(dim=-1).max().item()))
                if max_kept * refine_factor <= max_active_points:
                    level_factor = refine_factor
                elif max_kept * 4 <= max_active_points:
                    level_factor = 4
                else:
                    level_factor = 2

            n_rem = u_cur.shape[0]
            counts = keep_cells.sum(dim=-1)
            sub_offsets = (
                (torch.arange(level_factor, dtype=torch.float64, device=dev) + 0.5) / float(level_factor) - 0.5
            )
            if stay_uniform:
                next_n = uniform_n * level_factor
                h_cur = (2.0 * math.pi) / float(next_n)
                uniform_n = next_n
                if next_n not in uniform_basis_cache:
                    u_u = (
                        uniform_basis_cache[next_n // level_factor][0][:, None]
                        + sub_offsets[None, :] * (h_cur * float(level_factor))
                    ).reshape(-1)
                    Fu, Fpu, Fppu = _eval_group_basis_full(u_u, freqs64, coeff)
                    uniform_basis_cache[next_n] = (u_u, Fu, Fpu, Fppu)
                u_u, f_shared, fp_shared, fpp_shared = uniform_basis_cache[next_n]
                u_cur = u_u[None, :].expand(n_rem, next_n)
                mask_cur = torch.ones((n_rem, next_n), dtype=torch.bool, device=dev)
                ell = ar[:, None] * (zr @ f_shared.T)
                ell_p = ar[:, None] * (zr @ fp_shared.T)
                ell_pp = ar[:, None] * (zr @ fpp_shared.T)
                ell_obs_max = torch.maximum(ell_obs_max, ell.max(dim=-1, keepdim=True).values)
            else:
                f_shared = None
                fp_shared = None
                fpp_shared = None
                u_next = torch.zeros((n_rem, max_kept), dtype=torch.float64, device=dev)
                m_next = torch.zeros((n_rem, max_kept), dtype=torch.bool, device=dev)
                for row_i in range(n_rem):
                    c_i = int(counts[row_i].item())
                    u_next[row_i, :c_i] = u_cur[row_i, keep_cells[row_i]]
                    m_next[row_i, :c_i] = True

                u_cur = (u_next[..., None] + sub_offsets * h_cur).reshape(n_rem, max_kept * level_factor)
                mask_cur = m_next[..., None].expand(n_rem, max_kept, level_factor).reshape(n_rem, max_kept * level_factor)
                h_cur = h_cur / float(level_factor)

                dot_new, deriv_dot_new, deriv2_dot_new = _dot_group_features(
                    zr, u_cur, freqs64, coeff, with_deriv=True, with_deriv2=True
                )
                ell = ar[:, None] * dot_new
                ell_p = ar[:, None] * deriv_dot_new
                ell_pp = ar[:, None] * deriv2_dot_new
                ell = torch.where(mask_cur, ell, -math.inf)
                ell_obs_max = torch.maximum(ell_obs_max, ell.max(dim=-1, keepdim=True).values)

        cpu_idx = idx_slice.cpu()
        f_hat[cpu_idx] = local_f.cpu()
        converged[cpu_idx] = local_conv.cpu()
        max_level_used[cpu_idx] = local_level.cpu()
        omitted_mass_ub[cpu_idx] = local_omit.cpu()
        active_err_ub[cpu_idx] = local_act.cpu()

    return f_hat, dict(
        converged=converged,
        max_level=max_level_used,
        omitted_mass_upper=omitted_mass_ub,
        active_err_upper=active_err_ub,
    )


@torch.no_grad()
def bayes_predict_features(
    z_tilde_or_x_feat: torch.Tensor,
    t: torch.Tensor | float,
    config,
    *,
    D: int | None = None,
    eps_feat: torch.Tensor | None = None,
    times_list: tuple[float, ...] | list[float] | None = None,
    solver: BayesSolverSettings | None = None,
    device: str | None = None,
    check_grid_convergence: bool = False,
) -> dict:
    """Compute Bayes-optimal feature expectations E[f(u) | z_t, t] via per-group integration."""
    solver = solver or BayesSolverSettings()
    rt = detect_bayes_runtime(device=device, coarse_dtype=solver.coarse_dtype)
    K = int(config.harmonics)
    d = int(config.fourier_latent_dim)
    ambient_D = int(D if D is not None else config.dimensions[0])
    scale = signal_scale(config, ambient_D)
    coeff = scale / math.sqrt(float(K))
    groups = _group_feature_layout(K, d, config.fourier_grouping)

    n_samples = z_tilde_or_x_feat.shape[0]
    if z_tilde_or_x_feat.ndim != 2 or z_tilde_or_x_feat.shape[1] != 2 * K:
        raise ValueError(f"Expected feature shape (N, {2 * K}), got {tuple(z_tilde_or_x_feat.shape)}")

    t_main = torch.as_tensor(t, dtype=torch.float64, device="cpu")
    if t_main.ndim == 0:
        t_main = t_main.expand(n_samples)
    elif tuple(t_main.shape) != (n_samples,):
        raise ValueError("t must be scalar or shape (N,) matching samples")

    fixed_times = [float(tv) for tv in (times_list or ())]
    if eps_feat is not None:
        x_f = z_tilde_or_x_feat.detach().cpu()
        e_f = eps_feat.detach().cpu()
        eval_schedules = [("main", t_main)] + [
            (f"t={tv}", torch.full((n_samples,), tv, dtype=torch.float64)) for tv in fixed_times
        ]
    else:
        eval_schedules = [("main", t_main)]

    coarse_dt = torch.float64 if rt["coarse_dtype"] == "float64" else torch.float32
    coarse_dev = rt["coarse_device"]
    used_fp32 = rt["coarse_dtype"] == "float32"

    preds = {name: torch.zeros((n_samples, 2 * K), dtype=torch.float64) for name, _ in eval_schedules}
    uniform_preds = (
        {
            name: {int(g_size): torch.zeros((n_samples, 2 * K), dtype=torch.float64) for g_size in solver.grid_sizes}
            for name, _ in eval_schedules
        }
        if check_grid_convergence
        else {}
    )
    diag = {
        name: dict(
            unconverged_mask=torch.zeros(n_samples, dtype=torch.bool),
            max_level=torch.zeros(n_samples, dtype=torch.long),
            max_omitted_mass_upper=torch.zeros(n_samples, dtype=torch.float64),
            max_active_err_upper=torch.zeros(n_samples, dtype=torch.float64),
        )
        for name, _ in eval_schedules
    }

    u0_cpu = torch.arange(solver.coarse_grid, dtype=torch.float64, device="cpu") * (
        2.0 * math.pi / float(solver.coarse_grid)
    )
    shared_group_bases: dict[tuple, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, dict]] = {}

    for grp in groups:
        freqs = grp["freqs"]
        cols = grp["coord_cols"]
        g_size_h = freqs.numel()
        f_norm = coeff * math.sqrt(float(g_size_h))
        fp_norm = coeff * math.sqrt(float(freqs.square().sum().item()))
        fpp_norm = coeff * math.sqrt(float(freqs.pow(4).sum().item()))
        fppp_norm = coeff * math.sqrt(float(freqs.pow(6).sum().item()))
        basis_key = tuple(int(v) for v in freqs.tolist())
        if basis_key not in shared_group_bases:
            if solver.adaptive:
                b64, d64, d2_64 = _eval_group_basis_full(u0_cpu, freqs, coeff)
            else:
                b64, d64 = _eval_group_basis(u0_cpu, freqs, coeff, with_deriv=False)
                d2_64 = None
            bc = b64.to(device=coarse_dev, dtype=coarse_dt)
            shared_group_bases[basis_key] = (b64, d64, d2_64, bc, {})
        basis_full_64, deriv_full_64, deriv2_full_64, basis_coarse, group_uniform_cache = shared_group_bases[basis_key]

        for start in range(0, n_samples, solver.chunk_size):
            stop = min(start + solver.chunk_size, n_samples)
            if eps_feat is not None:
                xb_g = x_f[start:stop, cols].to(device=coarse_dev, dtype=coarse_dt)
                eb_g = e_f[start:stop, cols].to(device=coarse_dev, dtype=coarse_dt)
                dot_x = xb_g @ basis_coarse.T
                dot_e = eb_g @ basis_coarse.T
            else:
                zb_full = z_tilde_or_x_feat[start:stop, cols]
                zb_coarse = zb_full.to(device=coarse_dev, dtype=coarse_dt)
                dot_z_only = zb_coarse @ basis_coarse.T

            for sched_name, t_vec in eval_schedules:
                tb = t_vec[start:stop]
                if eps_feat is not None:
                    tb_c = tb[:, None].to(device=coarse_dev, dtype=coarse_dt)
                    dot0 = tb_c * dot_x + (1.0 - tb_c) * dot_e
                    zb_g64 = tb[:, None] * x_f[start:stop, cols].to(torch.float64) + (
                        1.0 - tb[:, None]
                    ) * e_f[start:stop, cols].to(torch.float64)
                else:
                    dot0 = dot_z_only
                    zb_g64 = z_tilde_or_x_feat[start:stop, cols].detach().cpu().to(torch.float64)

                if check_grid_convergence:
                    alpha_chunk = tb / (1.0 - tb).square()
                    unifs = _uniform_estimates_from_dots(
                        dot0, alpha_chunk, basis_full_64, solver.grid_sizes, solver.coarse_grid
                    )
                    for g_size, f_unif in unifs.items():
                        uniform_preds[sched_name][g_size][start:stop, cols] = f_unif

                if solver.adaptive:
                    f_chunk, chunk_diag = _refine_group_adaptive_chunk(
                        zb_g64,
                        tb,
                        freqs,
                        coeff=coeff,
                        coarse_grid=solver.coarse_grid,
                        coarse_dot_sub=dot0,
                        basis0_64=basis_full_64,
                        deriv0_64=deriv_full_64,
                        deriv20_64=deriv2_full_64,
                        uniform_basis_cache=group_uniform_cache,
                        refine_factor=solver.refine_factor,
                        max_levels=solver.max_levels,
                        lip_tol=solver.lip_tol,
                        geom_tol=solver.geom_tol,
                        mass_tol=solver.mass_tol,
                        log_cutoff=solver.log_cutoff,
                        max_active_points=solver.max_active_points,
                        coarse_used_fp32=used_fp32,
                        f_norm=f_norm,
                        fp_norm=fp_norm,
                        fpp_norm=fpp_norm,
                        fppp_norm=fppp_norm,
                        refine_device=rt["refine_device"],
                    )
                    preds[sched_name][start:stop, cols] = f_chunk
                    diag[sched_name]["unconverged_mask"][start:stop] |= ~chunk_diag["converged"]
                    diag[sched_name]["max_level"][start:stop] = torch.maximum(
                        diag[sched_name]["max_level"][start:stop], chunk_diag["max_level"]
                    )
                    diag[sched_name]["max_omitted_mass_upper"][start:stop] = torch.maximum(
                        diag[sched_name]["max_omitted_mass_upper"][start:stop], chunk_diag["omitted_mass_upper"]
                    )
                    diag[sched_name]["max_active_err_upper"][start:stop] = torch.maximum(
                        diag[sched_name]["max_active_err_upper"][start:stop], chunk_diag["active_err_upper"]
                    )
                else:
                    if not check_grid_convergence:
                        alpha_chunk = tb / (1.0 - tb).square()
                        unifs = _uniform_estimates_from_dots(
                            dot0, alpha_chunk, basis_full_64, (solver.coarse_grid,), solver.coarse_grid
                        )
                        preds[sched_name][start:stop, cols] = unifs[int(solver.coarse_grid)]
                    else:
                        preds[sched_name][start:stop, cols] = uniform_preds[sched_name][int(solver.coarse_grid)][
                            start:stop, cols
                        ]

    return dict(
        main=preds["main"],
        per_t={tv: preds[f"t={tv}"] for tv in fixed_times},
        uniform_main=uniform_preds.get("main", {}),
        uniform_per_t={tv: uniform_preds[f"t={tv}"] for tv in fixed_times} if check_grid_convergence else {},
        diagnostics=diag,
        runtime=rt,
    )


def _bayes_metrics_from_features(
    f_bayes: torch.Tensor,
    x_feat_true: torch.Tensor,
    eps_feat: torch.Tensor,
    t: torch.Tensor | float,
    D: int,
) -> dict:
    """Compute exact Bayes MSE/NMSE metrics using P^T P = I_{2K} and zero orthogonal Bayes velocity error."""
    fb64 = f_bayes.detach().cpu().to(torch.float64)
    xf64 = x_feat_true.detach().cpu().to(torch.float64)
    t64 = torch.as_tensor(t, dtype=torch.float64)
    if t64.ndim == 0:
        t64 = t64.expand(fb64.shape[0])

    x_err = fb64 - xf64
    x_se_sum = x_err.square().sum().item()
    x_true_se_sum = xf64.square().sum().item()
    # Orthogonal coordinates cancel identically: (-z_perp/(1-t)) - (-eps_perp) == 0.
    v_err_feat = (fb64 - xf64) / (1.0 - t64[:, None])
    v_se_sum = v_err_feat.square().sum().item()
    n_samples = fb64.shape[0]
    total_elems = n_samples * D
    in_subspace_mse = x_se_sum / n_samples
    d_lin = fb64.shape[1]
    return dict(
        bayes_velocity_mse=v_se_sum / total_elems,
        bayes_x_mse=x_se_sum / total_elems,
        bayes_x_nmse=x_se_sum / max(x_true_se_sum, 1e-12),
        bayes_in_subspace_mse=in_subspace_mse,
        bayes_in_subspace_mse_per_coord=in_subspace_mse / max(d_lin, 1),
        bayes_orthogonal_residual_energy=0.0,
    )


def _diagnostic_summary(diag_entry: dict, *, coarse_grid: int, refine_factor: int) -> dict:
    unconv = diag_entry["unconverged_mask"]
    n_samples = int(unconv.numel())
    n_unconv = int(unconv.sum().item())
    max_lvl = int(diag_entry["max_level"].max().item()) if n_samples else 0
    return dict(
        unconverged_sample_count=n_unconv,
        unconverged_sample_frac=float(n_unconv / max(1, n_samples)),
        all_converged=(n_unconv == 0),
        max_refinement_level=max_lvl,
        max_effective_grid=int(coarse_grid * (refine_factor ** max_lvl)),
        max_omitted_mass_upper=float(diag_entry["max_omitted_mass_upper"].max().item()) if n_samples else 0.0,
        max_active_err_upper=float(diag_entry["max_active_err_upper"].max().item()) if n_samples else 0.0,
    )


def _save_torch_atomic(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        tmp = Path(temp_dir) / path.name
        torch.save(payload, tmp)
        tmp.replace(path)


def _cache_file_path(root: Path, K: int, d: int, seed: int, D: int) -> Path:
    return root / "cache" / f"K_{int(K)}_d_{int(d)}" / f"seed_{int(seed)}_D_{int(D)}.pt"


def _cache_is_valid(
    payload: dict | None,
    *,
    data_signature: str,
    eval_data_fingerprint: str,
    solver_dict: dict,
    K: int,
    d: int,
    seed: int,
    D: int,
) -> bool:
    if not isinstance(payload, dict):
        return False
    if payload.get("solver_version") != solver_dict["solver_version"]:
        return False
    if payload.get("numerical_settings") != solver_dict:
        return False
    if payload.get("data_signature") != data_signature:
        return False
    if payload.get("eval_data_fingerprint") != eval_data_fingerprint:
        return False
    if (payload.get("K"), payload.get("d"), payload.get("seed"), payload.get("D")) != (int(K), int(d), int(seed), int(D)):
        return False
    return "f_bayes_denoise" in payload and "bayes_metrics" in payload


def evaluate_bayes_dataset(
    spec: dict,
    seed: int,
    D: int,
    *,
    output_root: Path | str,
    solver: BayesSolverSettings,
    device: str | None = None,
    check_grid_convergence: bool = True,
    cache_predictions: bool = True,
    force_recompute: bool = False,
) -> dict:
    """Compute or load verified Bayes benchmark metrics & predictions for one (K, d, seed, D)."""
    cfg = spec["config"]
    K, d = int(spec["K"]), int(spec["d"])
    rt = detect_bayes_runtime(device=device, coarse_dtype=solver.coarse_dtype)
    solver_dict = solver.to_dict(resolved_coarse_dtype=rt["coarse_dtype"])
    batch = reconstruct_heldout_batch(cfg, D, seed)
    cache_path = _cache_file_path(Path(output_root), K, d, seed, D)

    if not force_recompute and cache_path.is_file():
        try:
            cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        except (OSError, RuntimeError, ValueError):
            cached = None
        if _cache_is_valid(
            cached,
            data_signature=spec["data_signature"],
            eval_data_fingerprint=batch["eval_data_fingerprint"],
            solver_dict=solver_dict,
            K=K,
            d=d,
            seed=seed,
            D=D,
        ):
            cached = dict(cached)
            cached["reused_cache"] = True
            return cached

    t0 = time.monotonic()
    pred_out = bayes_predict_features(
        batch["features_true"],
        batch["t_denoise"],
        cfg,
        D=D,
        eps_feat=batch["eps_features"],
        times_list=cfg.denoising_eval_times,
        solver=solver,
        device=rt["device"],
        check_grid_convergence=check_grid_convergence,
    )
    synchronize(rt["device"])
    elapsed = time.monotonic() - t0

    main_diag = _diagnostic_summary(
        pred_out["diagnostics"]["main"], coarse_grid=solver.coarse_grid, refine_factor=solver.refine_factor
    )
    bayes_metrics = {
        **_bayes_metrics_from_features(
            pred_out["main"], batch["features_true"], batch["eps_features"], batch["t_denoise"], D
        ),
        **main_diag,
        "elapsed_seconds": elapsed,
    }

    per_t_rows = []
    for tv in cfg.denoising_eval_times:
        tv_f = float(tv)
        m_t = _bayes_metrics_from_features(
            pred_out["per_t"][tv_f], batch["features_true"], batch["eps_features"], tv_f, D
        )
        diag_t = _diagnostic_summary(
            pred_out["diagnostics"][f"t={tv_f}"], coarse_grid=solver.coarse_grid, refine_factor=solver.refine_factor
        )
        per_t_rows.append(dict(t=tv_f, **m_t, **diag_t))

    grid_conv_rows = []
    if check_grid_convergence:
        v_ref = (pred_out["main"] - batch["features_true"].double()) / (1.0 - batch["t_denoise"].double()[:, None])
        prev_mse = None
        for g_size in sorted(solver.grid_sizes):
            f_unif = pred_out["uniform_main"][int(g_size)]
            m_g = _bayes_metrics_from_features(
                f_unif, batch["features_true"], batch["eps_features"], batch["t_denoise"], D
            )
            v_unif = (f_unif - batch["features_true"].double()) / (1.0 - batch["t_denoise"].double()[:, None])
            rms_diff_adapt = math.sqrt((v_unif - v_ref).square().sum().item() / (f_unif.shape[0] * D))
            cur_mse = m_g["bayes_velocity_mse"]
            ref_mse = bayes_metrics["bayes_velocity_mse"]
            rel_diff_adapt = abs(cur_mse - ref_mse) / max(ref_mse, 1e-12)
            delta_prev = abs(cur_mse - prev_mse) if prev_mse is not None else math.nan
            rel_prev = delta_prev / max(cur_mse, 1e-12) if prev_mse is not None else math.nan
            grid_conv_rows.append(
                dict(
                    grid_label=str(g_size),
                    grid_size=int(g_size),
                    t=math.nan,
                    scope="random_t",
                    **m_g,
                    delta_v_mse_vs_prev_grid=delta_prev,
                    rel_delta_v_mse_vs_prev_grid=rel_prev,
                    abs_diff_vs_adaptive_v_mse=abs(cur_mse - ref_mse),
                    rel_diff_vs_adaptive_v_mse=rel_diff_adapt,
                    rms_v_diff_vs_adaptive=rms_diff_adapt,
                )
            )
            prev_mse = cur_mse
        grid_conv_rows.append(
            dict(
                grid_label="adaptive",
                grid_size=int(bayes_metrics["max_effective_grid"]),
                t=math.nan,
                scope="random_t",
                bayes_velocity_mse=bayes_metrics["bayes_velocity_mse"],
                bayes_x_mse=bayes_metrics["bayes_x_mse"],
                bayes_x_nmse=bayes_metrics["bayes_x_nmse"],
                bayes_in_subspace_mse=bayes_metrics["bayes_in_subspace_mse"],
                bayes_in_subspace_mse_per_coord=bayes_metrics["bayes_in_subspace_mse_per_coord"],
                bayes_orthogonal_residual_energy=0.0,
                delta_v_mse_vs_prev_grid=abs(bayes_metrics["bayes_velocity_mse"] - prev_mse) if prev_mse is not None else math.nan,
                rel_delta_v_mse_vs_prev_grid=abs(bayes_metrics["bayes_velocity_mse"] - prev_mse) / max(bayes_metrics["bayes_velocity_mse"], 1e-12) if prev_mse is not None else math.nan,
                abs_diff_vs_adaptive_v_mse=0.0,
                rel_diff_vs_adaptive_v_mse=0.0,
                rms_v_diff_vs_adaptive=0.0,
            )
        )
        for pt_row in per_t_rows:
            tv_f = float(pt_row["t"])
            v_ref_t = (pred_out["per_t"][tv_f] - batch["features_true"].double()) / (1.0 - tv_f)
            prev_t = None
            for g_size in sorted(solver.grid_sizes):
                f_unif_t = pred_out["uniform_per_t"][tv_f][int(g_size)]
                m_gt = _bayes_metrics_from_features(
                    f_unif_t, batch["features_true"], batch["eps_features"], tv_f, D
                )
                v_unif_t = (f_unif_t - batch["features_true"].double()) / (1.0 - tv_f)
                rms_t = math.sqrt((v_unif_t - v_ref_t).square().sum().item() / (f_unif_t.shape[0] * D))
                delta_t = abs(m_gt["bayes_velocity_mse"] - prev_t) if prev_t is not None else math.nan
                rel_t = delta_t / max(m_gt["bayes_velocity_mse"], 1e-12) if prev_t is not None else math.nan
                grid_conv_rows.append(
                    dict(
                        grid_label=str(g_size),
                        grid_size=int(g_size),
                        t=tv_f,
                        scope="fixed_t",
                        **m_gt,
                        delta_v_mse_vs_prev_grid=delta_t,
                        rel_delta_v_mse_vs_prev_grid=rel_t,
                        abs_diff_vs_adaptive_v_mse=abs(m_gt["bayes_velocity_mse"] - pt_row["bayes_velocity_mse"]),
                        rel_diff_vs_adaptive_v_mse=abs(m_gt["bayes_velocity_mse"] - pt_row["bayes_velocity_mse"]) / max(pt_row["bayes_velocity_mse"], 1e-12),
                        rms_v_diff_vs_adaptive=rms_t,
                    )
                )
                prev_t = m_gt["bayes_velocity_mse"]

    payload = dict(
        solver_version=solver.solver_version,
        numerical_settings=solver_dict,
        data_signature=spec["data_signature"],
        eval_data_fingerprint=batch["eval_data_fingerprint"],
        K=K,
        d=d,
        linear_dim=2 * K,
        seed=int(seed),
        D=int(D),
        f_bayes_denoise=pred_out["main"].to(torch.float32),
        f_bayes_per_t={float(k): v.to(torch.float32) for k, v in pred_out["per_t"].items()},
        bayes_metrics=bayes_metrics,
        per_timestep=per_t_rows,
        grid_convergence=grid_conv_rows,
        runtime=dict(os_sys=rt["os_sys"], device=rt["device"], coarse_dtype=rt["coarse_dtype"]),
    )
    if cache_predictions:
        _save_torch_atomic(cache_path, payload)
    payload["reused_cache"] = False
    return payload


def _write_csv_atomic(path: Path, frame: pd.DataFrame):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        tmp = Path(temp_dir) / path.name
        frame.to_csv(tmp, index=False)
        tmp.replace(path)


def _assemble_bayes_tables(specs: dict, cached_records: dict) -> dict:
    quality_rows, per_t_rows, grid_rows = [], [], []
    for (K, d), spec in specs.items():
        cfg = spec["config"]
        for D in cfg.dimensions:
            for seed in cfg.seeds:
                key = (K, d, seed, D)
                if key not in cached_records:
                    continue
                res = cached_records[key]
                common_meta = dict(
                    K=K,
                    d=d,
                    linear_dim=2 * K,
                    priority=spec["priority"],
                    in_e1=("e1" in spec["sweeps"]),
                    in_e2=("e2" in spec["sweeps"]),
                    seed=seed,
                    D=D,
                    test_samples=int(cfg.test_samples),
                )
                quality_rows.append(dict(common_meta, **res["bayes_metrics"]))
                for row in res["per_timestep"]:
                    per_t_rows.append(dict(common_meta, **row))
                for row in res["grid_convergence"]:
                    grid_rows.append(dict(common_meta, **row))

    bayes_quality = pd.DataFrame(quality_rows)
    bayes_per_t = pd.DataFrame(per_t_rows)
    bayes_grid = pd.DataFrame(grid_rows)

    metric_cols = [
        "bayes_velocity_mse",
        "bayes_x_mse",
        "bayes_x_nmse",
        "bayes_in_subspace_mse",
        "bayes_in_subspace_mse_per_coord",
        "unconverged_sample_count",
        "unconverged_sample_frac",
        "max_effective_grid",
        "max_omitted_mass_upper",
        "max_active_err_upper",
        "elapsed_seconds",
    ]
    summary_group_cols = ["K", "d", "linear_dim", "priority", "in_e1", "in_e2", "D", "test_samples"]
    bayes_summary = aggregate_metrics_frame(bayes_quality, summary_group_cols, metric_cols)
    bayes_per_t_summary = aggregate_metrics_frame(bayes_per_t, [*summary_group_cols, "t"], metric_cols[:-1])
    if not bayes_grid.empty:
        grid_metric_cols = [
            "bayes_velocity_mse",
            "bayes_x_nmse",
            "delta_v_mse_vs_prev_grid",
            "rel_delta_v_mse_vs_prev_grid",
            "abs_diff_vs_adaptive_v_mse",
            "rel_diff_vs_adaptive_v_mse",
            "rms_v_diff_vs_adaptive",
        ]
        bayes_grid_summary = aggregate_metrics_frame(
            bayes_grid,
            [*summary_group_cols, "scope", "t", "grid_label", "grid_size"],
            grid_metric_cols,
        )
    else:
        bayes_grid_summary = pd.DataFrame()
    return dict(
        bayes_quality=bayes_quality,
        bayes_summary=bayes_summary,
        bayes_per_timestep=bayes_per_t,
        bayes_per_timestep_summary=bayes_per_t_summary,
        bayes_grid_convergence=bayes_grid,
        bayes_grid_convergence_summary=bayes_grid_summary,
    )


def load_e4a_cache(output_root: Path | str, *, scope: str = "all") -> dict:
    """Load validated E4A cached Bayes benchmark outputs directly from disk."""
    root = Path(output_root)
    manifest = read_json(root / "runtime_manifest.json", default={})
    solver_raw = manifest.get("solver", {})
    solver = BayesSolverSettings(
        solver_version=solver_raw.get("solver_version", E4A_SOLVER_VERSION),
        coarse_grid=int(solver_raw.get("coarse_grid", E4A_DEFAULT_GRID_SIZE)),
        grid_sizes=tuple(int(g) for g in solver_raw.get("grid_sizes", E4A_GRID_SIZES)),
        adaptive=bool(solver_raw.get("adaptive", True)),
        refine_factor=int(solver_raw.get("refine_factor", 16)),
        max_levels=int(solver_raw.get("max_levels", 5)),
        lip_tol=float(solver_raw.get("lip_tol", 1e-3)),
        geom_tol=float(solver_raw.get("geom_tol", 1e-3)),
        mass_tol=float(solver_raw.get("mass_tol", 1e-9)),
        log_cutoff=float(solver_raw.get("log_cutoff", 45.0)),
        max_active_points=int(solver_raw.get("max_active_points", 65536)),
        chunk_size=int(solver_raw.get("chunk_size", 512)),
        coarse_dtype=str(solver_raw.get("coarse_dtype", "float64")),
        refine_dtype=str(solver_raw.get("refine_dtype", "float64")),
    )
    quality_csv = root / "bayes_quality.csv"
    if not quality_csv.is_file():
        raise FileNotFoundError(f"No bayes_quality.csv found in {root}")
    qdf = pd.read_csv(quality_csv)
    specs = build_e4a_datasets(
        scope=scope,
        dimensions=tuple(sorted(int(v) for v in qdf["D"].unique())),
        seeds=tuple(sorted(int(v) for v in qdf["seed"].unique())),
        test_samples=int(qdf["test_samples"].iloc[0]),
        output_root=root,
    )
    records = {}
    for (K, d), spec in specs.items():
        cfg = spec["config"]
        for D in cfg.dimensions:
            for seed in cfg.seeds:
                cpath = _cache_file_path(root, K, d, seed, D)
                if not cpath.is_file():
                    continue
                payload = torch.load(cpath, map_location="cpu", weights_only=False)
                batch = reconstruct_heldout_batch(cfg, D, seed)
                if _cache_is_valid(
                    payload,
                    data_signature=spec["data_signature"],
                    eval_data_fingerprint=batch["eval_data_fingerprint"],
                    solver_dict=solver.to_dict(resolved_coarse_dtype=solver.coarse_dtype),
                    K=K,
                    d=d,
                    seed=seed,
                    D=D,
                ):
                    records[(K, d, seed, D)] = dict(payload, reused_cache=True)
    tables = _assemble_bayes_tables(specs, records)
    return dict(output_root=root, specs=specs, records=records, manifest=manifest, **tables)


def run_e4a_bayes_benchmark(
    datasets: dict | None = None,
    *,
    scope: str = "all",
    output_root: Path | str | None = None,
    device: str | None = None,
    solver: BayesSolverSettings | None = None,
    check_grid_convergence: bool = True,
    cache_predictions: bool = True,
    force_recompute: bool = False,
) -> dict:
    """Compute/load E4A Bayes-optimal benchmarks across unique (K, d, seed, D) configs and export CSVs."""
    root = Path(output_root) if output_root is not None else PROJECT_ROOT / "results" / "e4_bayes"
    root.mkdir(parents=True, exist_ok=True)
    solver = solver or BayesSolverSettings()
    specs = datasets if datasets is not None else build_e4a_datasets(scope=scope, output_root=root)
    rt = detect_bayes_runtime(device=device, coarse_dtype=solver.coarse_dtype)

    cached_records = {}
    reused_count = 0
    computed_count = 0

    for (K, d), spec in specs.items():
        cfg = spec["config"]
        for D in cfg.dimensions:
            for seed in cfg.seeds:
                res = evaluate_bayes_dataset(
                    spec,
                    seed,
                    D,
                    output_root=root,
                    solver=solver,
                    device=rt["device"],
                    check_grid_convergence=check_grid_convergence,
                    cache_predictions=cache_predictions,
                    force_recompute=force_recompute,
                )
                if res["reused_cache"]:
                    reused_count += 1
                else:
                    computed_count += 1
                cached_records[(K, d, seed, D)] = res

        print(
            f"E4A Bayes K={K}, d={d} (priority={spec['priority']}): "
            f"{len(cfg.seeds)} seeds x D={cfg.dimensions} complete."
        )

    tables = _assemble_bayes_tables(specs, cached_records)
    for name, frame in tables.items():
        _write_csv_atomic(root / f"{name}.csv", frame)

    unconv_total = (
        int(tables["bayes_quality"]["unconverged_sample_count"].sum())
        if not tables["bayes_quality"].empty
        else 0
    )
    manifest = dict(
        solver=solver.to_dict(resolved_coarse_dtype=rt["coarse_dtype"]),
        runtime=rt,
        datasets_count=len(cached_records),
        reused_cache_count=reused_count,
        computed_count=computed_count,
        unconverged_total=unconv_total,
    )
    atomic_json(root / "runtime_manifest.json", manifest)

    return dict(
        output_root=root,
        specs=specs,
        records=cached_records,
        manifest=manifest,
        **tables,
    )


def _settings_data_parity_error(settings: dict, config, D: int) -> str | None:
    """Verify scientific manifold/normalization/time settings parity (ignoring device_type/torch_version)."""
    if not isinstance(settings, dict):
        return "missing settings"
    if settings.get("distribution") != "fourier":
        return f"distribution {settings.get('distribution')!r} != 'fourier'"
    checks = [
        ("harmonics", int(settings.get("harmonics", -1)), int(config.harmonics)),
        ("dimensions_intrinsic", int(settings.get("dimensions_intrinsic", -1)), int(config.fourier_latent_dim)),
        ("dimensions_linear", int(settings.get("dimensions_linear", -1)), 2 * int(config.harmonics)),
        ("signal_normalization", settings.get("signal_normalization"), config.signal_normalization),
        ("nested_projection", bool(settings.get("nested_projection")), bool(config.nested_projection)),
        ("per_seed_projection", bool(settings.get("per_seed_projection")), bool(config.per_seed_projection)),
        ("test_samples", int(settings.get("test_samples", -1)), int(config.test_samples)),
        ("t_range_mode", settings.get("t_range_mode"), config.t_range_mode),
    ]
    for label, got, exp in checks:
        if got != exp:
            return f"{label} mismatch ({got!r} != {exp!r})"
    for f_label, s_key, c_val in (
        ("time_mu", "time_mu", float(config.time_mu)),
        ("time_sigma", "time_sigma", float(config.time_sigma)),
        ("t_min", "t_min", float(config.t_min)),
        ("t_max", "t_max", float(config.t_max)),
    ):
        if not math.isclose(float(settings.get(s_key, math.nan)), c_val, rel_tol=1e-9, abs_tol=1e-9):
            return f"{f_label} mismatch"
    if config.fourier_latent_dim > 1 and settings.get("fourier_grouping", "contiguous") != config.fourier_grouping:
        return "fourier_grouping mismatch"
    if config.signal_normalization == "fixed_energy":
        if not math.isclose(
            float(settings.get("target_signal_energy", math.nan)),
            float(config.target_signal_energy),
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            return "target_signal_energy mismatch"
    eval_times = [float(t) for t in settings.get("denoising_eval_times", ())]
    if len(eval_times) != len(config.denoising_eval_times) or any(
        not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9) for a, b in zip(eval_times, config.denoising_eval_times)
    ):
        return "denoising_eval_times mismatch"
    return None


def default_model_roots(results_base: Path | str | None = None) -> list[tuple[str, Path]]:
    base = Path(results_base) if results_base is not None else PROJECT_ROOT / "results"
    return [
        ("e2_intrinsic", base / "e2_intrinsic_dim"),
        ("e3b", base / "e3b_intrinsic_width"),
        ("e1", base / "e1_fourier"),
        ("e3a", base / "e3a_rank_width"),
    ]


def _scan_result_files(root: Path, *, max_depth: int = 4) -> list[Path]:
    if not root.is_dir():
        return []
    found = []
    for path in sorted(root.rglob("result.pt")):
        if len(path.relative_to(root).parts) <= max_depth + 1 and "milestones" not in path.parts:
            found.append(path)
    return found


def discover_compatible_checkpoints(
    bayes_specs: dict[tuple[int, int], dict],
    *,
    model_roots: list[tuple[str, Path | str]] | None = None,
    results_base: Path | str | None = None,
    include_e3_convergence: bool = False,
) -> tuple[list[dict], dict]:
    """Scan local E1/E2/E3 result.pt files matching Bayes specs by scientific parity (cross-backend)."""
    roots = list(model_roots) if model_roots is not None else default_model_roots(results_base)
    if include_e3_convergence:
        base = Path(results_base) if results_base is not None else PROJECT_ROOT / "results"
        roots.append(("e3_convergence", base / "e3_convergence"))

    discovery = {}
    candidates = []
    for exp_name, raw_root in roots:
        root_path = Path(raw_root)
        info = dict(
            experiment=exp_name,
            path=str(root_path),
            exists=root_path.is_dir(),
            scanned_files=0,
            matched_models=0,
            skipped_reasons={},
        )
        if not root_path.is_dir():
            discovery[exp_name] = info
            continue

        result_files = _scan_result_files(root_path)
        info["scanned_files"] = len(result_files)
        for res_path in result_files:
            try:
                payload = torch.load(res_path, map_location="cpu", weights_only=False)
            except (OSError, RuntimeError, ValueError) as exc:
                reason = f"load_error:{type(exc).__name__}"
                info["skipped_reasons"][reason] = info["skipped_reasons"].get(reason, 0) + 1
                continue
            try:
                if not isinstance(payload, dict) or "settings" not in payload or "records" not in payload:
                    info["skipped_reasons"]["invalid_payload"] = info["skipped_reasons"].get("invalid_payload", 0) + 1
                    continue
                settings = dict(payload["settings"])
                if settings.get("distribution") != "fourier":
                    info["skipped_reasons"]["non_fourier"] = info["skipped_reasons"].get("non_fourier", 0) + 1
                    continue
                K = int(settings["harmonics"])
                d = int(settings.get("dimensions_intrinsic", 1))
                spec = bayes_specs.get((K, d))
                if spec is None:
                    info["skipped_reasons"]["outside_e4a_grid"] = info["skipped_reasons"].get("outside_e4a_grid", 0) + 1
                    continue
                cfg = spec["config"]
                D = int(payload["D"])
                seed = int(payload["seed"])
                if D not in cfg.dimensions or seed not in cfg.seeds:
                    info["skipped_reasons"]["seed_or_dim_excluded"] = info["skipped_reasons"].get("seed_or_dim_excluded", 0) + 1
                    continue
                parity_err = _settings_data_parity_error(settings, cfg, D)
                if parity_err is not None:
                    info["skipped_reasons"][parity_err] = info["skipped_reasons"].get(parity_err, 0) + 1
                    continue

                model_cfg = settings.get("model", {})
                h = int(model_cfg.get("hidden_dim", 256))
                source_dev = str(settings.get("device_type", "unknown"))
                step_val = int(payload["step"])
                for pred in sorted(payload["records"].keys()):
                    candidates.append(
                        dict(
                            source_experiment=exp_name,
                            source_path=str(res_path),
                            source_device_type=source_dev,
                            K=K,
                            d=d,
                            linear_dim=2 * K,
                            h=h,
                            seed=seed,
                            D=D,
                            step=step_val,
                            prediction=str(pred),
                            spec=spec,
                            settings=settings,
                        )
                    )
                    info["matched_models"] += 1
            finally:
                del payload
        discovery[exp_name] = info
    return candidates, discovery


def _build_model_from_settings(D: int, settings: dict, state_dict: dict, eval_device: str) -> Model:
    model_settings = dict(settings["model"])
    denom_eps = float(settings.get("sampling_denominator_eps", eps))
    if model_settings.get("skip_mode") in ("neg_inv_1mt", "target_optimal_t"):
        model_settings.setdefault("skip_denominator_eps", denom_eps)
    with torch.device("meta"):
        model = Model(D, **model_settings)
    model.load_state_dict({k: v.detach().cpu() for k, v in state_dict.items()}, assign=True)
    return model.to(device=eval_device, dtype=torch.float32).eval()


@torch.no_grad()
def _forward_model_velocity_and_x0(
    model: Model,
    x_true: torch.Tensor,
    eps_noise: torch.Tensor,
    t: torch.Tensor | float,
    pred_type: str,
    *,
    denominator_eps: float,
    eval_batch_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    n_samples, D = x_true.shape
    t_cpu = torch.as_tensor(t, dtype=torch.float32, device="cpu")
    if t_cpu.ndim == 0:
        t_cpu = t_cpu.expand(n_samples)
    v_out = torch.empty((n_samples, D), dtype=torch.float64, device="cpu")
    x_out = torch.empty((n_samples, D), dtype=torch.float64, device="cpu")
    for start in range(0, n_samples, eval_batch_size):
        stop = min(start + eval_batch_size, n_samples)
        xb = x_true[start:stop].to(device=device, dtype=dtype)
        eb = eps_noise[start:stop].to(device=device, dtype=dtype)
        tb = t_cpu[start:stop].to(device=device, dtype=dtype)
        zb = tb[:, None] * xb + (1.0 - tb[:, None]) * eb
        out = model(zb, tb)
        vp = _prediction_to_velocity(out, zb, tb, pred_type, denominator_eps=denominator_eps)
        xp = _prediction_to_x0(out, zb, tb, pred_type, denominator_eps=denominator_eps)
        v_out[start:stop] = vp.detach().cpu().to(torch.float64)
        x_out[start:stop] = xp.detach().cpu().to(torch.float64)
    return v_out, x_out


def _comparison_stats_from_predictions(
    v_theta: torch.Tensor,
    x_theta: torch.Tensor,
    f_bayes: torch.Tensor,
    x_true: torch.Tensor,
    eps_noise: torch.Tensor,
    t: torch.Tensor | float,
    P_cpu: torch.Tensor,
) -> dict:
    """Compute matched model error, Bayes error, excess error E_theta, subspace split, and finite-N cross term."""
    P64 = P_cpu.detach().cpu().to(torch.float64)
    x64 = x_true.detach().cpu().to(torch.float64)
    e64 = eps_noise.detach().cpu().to(torch.float64)
    t64 = torch.as_tensor(t, dtype=torch.float64, device="cpu")
    if t64.ndim == 0:
        t64 = t64.expand(x64.shape[0])

    z64 = t64[:, None] * x64 + (1.0 - t64[:, None]) * e64
    v_true = x64 - e64
    x_bayes = f_bayes.detach().cpu().to(torch.float64) @ P64.T
    v_bayes = (x_bayes - z64) / (1.0 - t64[:, None])

    n_samples, D = x64.shape
    denom_elems = float(n_samples * D)
    x_true_sq = max(x64.square().sum().item(), 1e-12)

    model_v_mse = (v_theta - v_true).square().sum().item() / denom_elems
    bayes_v_mse = (v_bayes - v_true).square().sum().item() / denom_elems
    diff_v = v_theta - v_bayes
    excess_v_mse = diff_v.square().sum().item() / denom_elems
    diff_v_in_sub = diff_v @ P64
    excess_in_sub_v_mse = diff_v_in_sub.square().sum().item() / denom_elems
    excess_ortho_v_mse = (diff_v - diff_v_in_sub @ P64.T).square().sum().item() / denom_elems
    cross_term = 2.0 * (diff_v * (v_bayes - v_true)).sum().item() / denom_elems

    model_x_nmse = (x_theta - x64).square().sum().item() / x_true_sq
    bayes_x_nmse = (x_bayes - x64).square().sum().item() / x_true_sq
    excess_x_nmse = (x_theta - x_bayes).square().sum().item() / x_true_sq

    return dict(
        model_velocity_mse=model_v_mse,
        bayes_velocity_mse=bayes_v_mse,
        excess_velocity_mse=excess_v_mse,
        excess_in_subspace_v_mse=excess_in_sub_v_mse,
        excess_orthogonal_v_mse=excess_ortho_v_mse,
        bayes_cross_term=cross_term,
        bayes_variance_gap=model_v_mse - bayes_v_mse,
        bayes_explained_fraction=bayes_v_mse / max(model_v_mse, 1e-12),
        excess_to_bayes_ratio=excess_v_mse / max(bayes_v_mse, 1e-12),
        model_x_nmse=model_x_nmse,
        bayes_x_nmse=bayes_x_nmse,
        excess_x_nmse=excess_x_nmse,
    )


def _prepare_comparison_reference(
    f_bayes: torch.Tensor,
    x64: torch.Tensor,
    e64: torch.Tensor,
    v_true: torch.Tensor,
    x_true_sq: float,
    t: torch.Tensor | float,
    P64: torch.Tensor,
) -> dict:
    """Precompute Bayes target tensors once per (dataset, timestep) for reuse across all models."""
    n_samples, D = x64.shape
    t64 = torch.as_tensor(t, dtype=torch.float64, device="cpu")
    if t64.ndim == 0:
        t64 = t64.expand(n_samples)
    z64 = t64[:, None] * x64 + (1.0 - t64[:, None]) * e64
    x_bayes = f_bayes.detach().cpu().to(torch.float64) @ P64.T
    v_bayes = (x_bayes - z64) / (1.0 - t64[:, None])
    bayes_resid = v_bayes - v_true
    denom_elems = float(n_samples * D)
    bayes_v_mse = bayes_resid.square().sum().item() / denom_elems
    bayes_x_nmse = (x_bayes - x64).square().sum().item() / x_true_sq
    return dict(
        x_bayes=x_bayes,
        v_bayes=v_bayes,
        bayes_resid=bayes_resid,
        bayes_v_mse=bayes_v_mse,
        bayes_x_nmse=bayes_x_nmse,
        denom_elems=denom_elems,
        x_true_sq=x_true_sq,
    )


@torch.no_grad()
def _evaluate_model_against_reference(
    model: Model,
    x_true: torch.Tensor,
    eps_noise: torch.Tensor,
    t: torch.Tensor | float,
    pred_type: str,
    ref: dict,
    x64: torch.Tensor,
    v_true: torch.Tensor,
    P64: torch.Tensor,
    P64_T: torch.Tensor,
    *,
    denominator_eps: float,
    eval_batch_size: int = 1024,
) -> dict:
    """Stream chunked model forward passes and exact float64 excess-error sums with bounded RAM."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    n_samples = x_true.shape[0]
    t_cpu = torch.as_tensor(t, dtype=torch.float32, device="cpu")
    if t_cpu.ndim == 0:
        t_cpu = t_cpu.expand(n_samples)

    x_bayes = ref["x_bayes"]
    v_bayes = ref["v_bayes"]
    bayes_resid = ref["bayes_resid"]

    model_v_sq = 0.0
    excess_v_sq = 0.0
    excess_in_sub_sq = 0.0
    excess_ortho_sq = 0.0
    cross_dot = 0.0
    model_x_sq = 0.0
    excess_x_sq = 0.0

    for start in range(0, n_samples, eval_batch_size):
        stop = min(start + eval_batch_size, n_samples)
        xb = x_true[start:stop].to(device=device, dtype=dtype)
        eb = eps_noise[start:stop].to(device=device, dtype=dtype)
        tb = t_cpu[start:stop].to(device=device, dtype=dtype)
        zb = tb[:, None] * xb + (1.0 - tb[:, None]) * eb
        out = model(zb, tb)
        vp64 = _prediction_to_velocity(out, zb, tb, pred_type, denominator_eps=denominator_eps).detach().cpu().to(torch.float64)
        xp64 = _prediction_to_x0(out, zb, tb, pred_type, denominator_eps=denominator_eps).detach().cpu().to(torch.float64)

        v_true_b = v_true[start:stop]
        v_bayes_b = v_bayes[start:stop]
        diff_v = vp64 - v_bayes_b
        diff_v_in_sub = diff_v @ P64

        model_v_sq += (vp64 - v_true_b).square().sum().item()
        excess_v_sq += diff_v.square().sum().item()
        excess_in_sub_sq += diff_v_in_sub.square().sum().item()
        excess_ortho_sq += (diff_v - diff_v_in_sub @ P64_T).square().sum().item()
        cross_dot += (diff_v * bayes_resid[start:stop]).sum().item()

        model_x_sq += (xp64 - x64[start:stop]).square().sum().item()
        excess_x_sq += (xp64 - x_bayes[start:stop]).square().sum().item()

    denom_elems = ref["denom_elems"]
    x_true_sq = ref["x_true_sq"]
    model_v_mse = model_v_sq / denom_elems
    bayes_v_mse = ref["bayes_v_mse"]
    excess_v_mse = excess_v_sq / denom_elems
    return dict(
        model_velocity_mse=model_v_mse,
        bayes_velocity_mse=bayes_v_mse,
        excess_velocity_mse=excess_v_mse,
        excess_in_subspace_v_mse=excess_in_sub_sq / denom_elems,
        excess_orthogonal_v_mse=excess_ortho_sq / denom_elems,
        bayes_cross_term=2.0 * cross_dot / denom_elems,
        bayes_variance_gap=model_v_mse - bayes_v_mse,
        bayes_explained_fraction=bayes_v_mse / max(model_v_mse, 1e-12),
        excess_to_bayes_ratio=excess_v_mse / max(bayes_v_mse, 1e-12),
        model_x_nmse=model_x_sq / x_true_sq,
        bayes_x_nmse=ref["bayes_x_nmse"],
        excess_x_nmse=excess_x_sq / x_true_sq,
    )


def evaluate_models_against_bayes(
    bayes_output: dict | Path | str,
    *,
    model_roots: list[tuple[str, Path | str]] | None = None,
    results_base: Path | str | None = None,
    device: str | None = None,
    eval_per_t: bool = True,
    include_e3_convergence: bool = False,
    solver: BayesSolverSettings | None = None,
    parity_rel_tol: float = 1e-2,
    parity_abs_tol: float = 5e-3,
    projection_atol: float = 1e-4,
) -> dict:
    """Compare compatible E1-E3 checkpoints against matched Bayes optima, recording excess error E_theta."""
    if isinstance(bayes_output, (str, Path)):
        bayes_output = load_e4a_cache(bayes_output)
    root = Path(bayes_output["output_root"])
    specs = bayes_output["specs"]
    records = bayes_output["records"]
    solver = solver or BayesSolverSettings()
    rt = detect_bayes_runtime(device=device, coarse_dtype=solver.coarse_dtype)
    eval_device = rt["device"]

    t_start = time.monotonic()
    candidates, discovery = discover_compatible_checkpoints(
        specs,
        model_roots=model_roots,
        results_base=results_base,
        include_e3_convergence=include_e3_convergence,
    )

    by_dataset: dict[tuple[int, int, int, int], list[dict]] = {}
    for cand in candidates:
        by_dataset.setdefault((cand["K"], cand["d"], cand["seed"], cand["D"]), []).append(cand)

    active_datasets = [(ds_key, group_cands) for ds_key, group_cands in sorted(by_dataset.items()) if ds_key in records]
    print(
        f"E4A checkpoint discovery: {len(candidates)} matched models across "
        f"{len(active_datasets)}/{len(by_dataset)} cached datasets ({time.monotonic() - t_start:.1f}s)"
    )

    comp_rows = []
    comp_per_t_rows = []
    parity_failures = []

    for ds_idx, (ds_key, group_cands) in enumerate(active_datasets, start=1):
        ds_t0 = time.monotonic()
        K, d, seed, D = ds_key
        spec = specs[(K, d)]
        cfg = spec["config"]
        bayes_rec = records[ds_key]
        batch = reconstruct_heldout_batch(cfg, D, seed)
        P_cpu = batch["P"]
        f_bayes_main = bayes_rec["f_bayes_denoise"]

        f_bayes_per_t = bayes_rec.get("f_bayes_per_t")
        if eval_per_t and f_bayes_per_t is None and cfg.denoising_eval_times:
            print(
                f"E4A compare [{ds_idx}/{len(active_datasets)}] K={K}, d={d}, seed={seed}: "
                f"legacy cache missing f_bayes_per_t; computing and backfilling cache..."
            )
            per_t_out = bayes_predict_features(
                batch["features_true"],
                batch["t_denoise"],
                cfg,
                D=D,
                eps_feat=batch["eps_features"],
                times_list=cfg.denoising_eval_times,
                solver=solver,
                device=rt["device"],
                check_grid_convergence=False,
            )
            f_bayes_per_t = {float(k): v.to(torch.float32) for k, v in per_t_out["per_t"].items()}
            bayes_rec["f_bayes_per_t"] = f_bayes_per_t
            cache_path = _cache_file_path(root, K, d, seed, D)
            if cache_path.is_file():
                try:
                    cached_disk = torch.load(cache_path, map_location="cpu", weights_only=False)
                    if isinstance(cached_disk, dict) and cached_disk.get("eval_data_fingerprint") == batch["eval_data_fingerprint"]:
                        cached_disk["f_bayes_per_t"] = f_bayes_per_t
                        _save_torch_atomic(cache_path, cached_disk)
                except (OSError, RuntimeError, ValueError):
                    pass

        # Load each result.pt once for this dataset, extract only lightweight model weights/metrics,
        # and discard full sample arrays immediately to prevent multi-GB RAM growth.
        cands_by_path: dict[str, list[dict]] = {}
        for cand in group_cands:
            cands_by_path.setdefault(cand["source_path"], []).append(cand)

        loaded_models: list[dict] = []
        for src_path, path_cands in cands_by_path.items():
            payload = torch.load(src_path, map_location="cpu", weights_only=False)
            try:
                saved_proj = payload.get("projection")
                if saved_proj is None:
                    for _ in path_cands:
                        parity_failures.append(dict(source=src_path, reason="missing projection tensor"))
                    continue
                proj_diff = float((saved_proj.detach().cpu().float() - P_cpu.float()).abs().max().item())
                if proj_diff > projection_atol:
                    for _ in path_cands:
                        parity_failures.append(
                            dict(source=src_path, reason=f"projection max diff {proj_diff:.3e} > {projection_atol}")
                        )
                    continue
                for cand in path_cands:
                    record = payload["records"][cand["prediction"]]
                    metrics = record.get("metrics", {})
                    loaded_models.append(
                        dict(
                            cand=cand,
                            proj_diff=proj_diff,
                            state_dict={k: v.detach().cpu().clone() for k, v in record["model_state_dict"].items()},
                            saved_v_mse=float(metrics.get("heldout_velocity_mse", math.nan)),
                            saved_x_nmse=float(metrics.get("converted_x_nmse", math.nan)),
                        )
                    )
            finally:
                del payload

        if not loaded_models:
            continue

        P64 = P_cpu.detach().cpu().to(torch.float64)
        P64_T = P64.T.contiguous()
        x64 = batch["x_denoise"].detach().cpu().to(torch.float64)
        e64 = batch["eps_denoise"].detach().cpu().to(torch.float64)
        v_true = x64 - e64
        x_true_sq = max(x64.square().sum().item(), 1e-12)

        ref_main = _prepare_comparison_reference(
            f_bayes_main, x64, e64, v_true, x_true_sq, batch["t_denoise"], P64
        )
        passed_models: list[dict] = []
        for item in loaded_models:
            cand = item["cand"]
            model = _build_model_from_settings(D, cand["settings"], item["state_dict"], eval_device)
            denom_eps = float(cand["settings"].get("sampling_denominator_eps", 0.05))
            eval_bs = int(cand["settings"].get("eval_batch_size", 1024))
            stats = _evaluate_model_against_reference(
                model,
                batch["x_denoise"],
                batch["eps_denoise"],
                batch["t_denoise"],
                cand["prediction"],
                ref_main,
                x64,
                v_true,
                P64,
                P64_T,
                denominator_eps=denom_eps,
                eval_batch_size=eval_bs,
            )
            del model

            saved_v_mse = item["saved_v_mse"]
            saved_x_nmse = item["saved_x_nmse"]
            v_abs_diff = abs(stats["model_velocity_mse"] - saved_v_mse) if math.isfinite(saved_v_mse) else math.nan
            v_rel_diff = v_abs_diff / max(saved_v_mse, 1e-12) if math.isfinite(saved_v_mse) else math.nan
            sample_parity_ok = bool(
                not math.isfinite(saved_v_mse)
                or v_abs_diff <= parity_abs_tol
                or v_rel_diff <= parity_rel_tol
            )
            if not sample_parity_ok:
                parity_failures.append(
                    dict(
                        source=cand["source_path"],
                        prediction=cand["prediction"],
                        reason=f"recomputed v_mse={stats['model_velocity_mse']:.6f} vs saved={saved_v_mse:.6f}",
                    )
                )
                continue

            row_meta = dict(
                source_experiment=cand["source_experiment"],
                K=K,
                d=d,
                linear_dim=2 * K,
                h=cand["h"],
                seed=seed,
                D=D,
                steps=cand["step"],
                prediction=cand["prediction"],
                source_device_type=cand["source_device_type"],
                source_path=cand["source_path"],
                projection_max_diff=item["proj_diff"],
                saved_velocity_mse=saved_v_mse,
                saved_x_nmse=saved_x_nmse,
                recomputed_vs_saved_v_mse_diff=v_abs_diff,
                sample_parity_ok=sample_parity_ok,
                all_converged=bayes_rec["bayes_metrics"]["all_converged"],
                unconverged_sample_count=bayes_rec["bayes_metrics"]["unconverged_sample_count"],
            )
            comp_rows.append(dict(row_meta, **stats))
            passed_models.append(item)
        del ref_main

        if eval_per_t and f_bayes_per_t is not None and passed_models:
            for tv in cfg.denoising_eval_times:
                tv_f = float(tv)
                ref_t = _prepare_comparison_reference(
                    f_bayes_per_t[tv_f], x64, e64, v_true, x_true_sq, tv_f, P64
                )
                for item in passed_models:
                    cand = item["cand"]
                    model = _build_model_from_settings(D, cand["settings"], item["state_dict"], eval_device)
                    denom_eps = float(cand["settings"].get("sampling_denominator_eps", 0.05))
                    eval_bs = int(cand["settings"].get("eval_batch_size", 1024))
                    pt_stats = _evaluate_model_against_reference(
                        model,
                        batch["x_denoise"],
                        batch["eps_denoise"],
                        tv_f,
                        cand["prediction"],
                        ref_t,
                        x64,
                        v_true,
                        P64,
                        P64_T,
                        denominator_eps=denom_eps,
                        eval_batch_size=eval_bs,
                    )
                    del model
                    comp_per_t_rows.append(
                        dict(
                            source_experiment=cand["source_experiment"],
                            K=K,
                            d=d,
                            linear_dim=2 * K,
                            h=cand["h"],
                            seed=seed,
                            D=D,
                            steps=cand["step"],
                            prediction=cand["prediction"],
                            t=tv_f,
                            **pt_stats,
                        )
                    )
                del ref_t

        del loaded_models, passed_models, x64, e64, v_true, P64, P64_T, batch
        gc.collect()
        if eval_device.startswith("cuda"):
            torch.cuda.empty_cache()
        print(
            f"E4A compare [{ds_idx}/{len(active_datasets)}] K={K}, d={d}, seed={seed}: "
            f"{len(group_cands)} models in {time.monotonic() - ds_t0:.1f}s "
            f"(elapsed {time.monotonic() - t_start:.1f}s)"
        )

    model_comparison = pd.DataFrame(comp_rows)
    model_comparison_per_t = pd.DataFrame(comp_per_t_rows)

    comp_metric_cols = [
        "model_velocity_mse",
        "bayes_velocity_mse",
        "excess_velocity_mse",
        "excess_in_subspace_v_mse",
        "excess_orthogonal_v_mse",
        "bayes_cross_term",
        "bayes_variance_gap",
        "bayes_explained_fraction",
        "excess_to_bayes_ratio",
        "model_x_nmse",
        "bayes_x_nmse",
        "excess_x_nmse",
    ]
    comp_group_cols = ["source_experiment", "K", "d", "linear_dim", "h", "D", "steps", "prediction"]
    model_comparison_summary = aggregate_metrics_frame(model_comparison, comp_group_cols, comp_metric_cols)
    model_comparison_per_t_summary = aggregate_metrics_frame(
        model_comparison_per_t, [*comp_group_cols, "t"], comp_metric_cols
    )

    _write_csv_atomic(root / "model_comparison.csv", model_comparison)
    _write_csv_atomic(root / "model_comparison_summary.csv", model_comparison_summary)
    _write_csv_atomic(root / "model_comparison_per_t.csv", model_comparison_per_t)
    _write_csv_atomic(root / "model_comparison_per_t_summary.csv", model_comparison_per_t_summary)
    atomic_json(
        root / "checkpoint_discovery.json",
        dict(discovery=discovery, parity_failures=parity_failures, matched_rows=len(comp_rows)),
    )

    return dict(
        model_comparison=model_comparison,
        model_comparison_summary=model_comparison_summary,
        model_comparison_per_t=model_comparison_per_t,
        model_comparison_per_t_summary=model_comparison_per_t_summary,
        discovery=discovery,
        parity_failures=parity_failures,
    )
