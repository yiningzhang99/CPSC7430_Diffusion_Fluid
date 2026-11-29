"""Differentiable (PyTorch) vorticity residual r(w) and its gradient, used for physics guidance and conditioning.

Same equation and discretization as the NumPy reference shared/physics.py (see its docstring):

    r = (w_{t+1} - w_{t-1}) / (2 dt) + u . grad(w_t) - (1/Re) lap(w_t) + 0.1 w_t + 4 cos(4 y)

The only difference is that this version runs on the GPU and supports autograd, so that the
gradient of the residual with respect to the three input frames can steer the diffusion sampler.

Gradient scaling (important when using the authors' checkpoints)
-----------------------------------------------------------------
`residual_gradient` returns the gradient of each sample's OWN mean squared residual:

    g_i = d/dw_i  mean_{x,y} r(w_i)^2

The authors instead differentiate the mean over the whole batch, which divides every g_i by the
batch size B. Their conditional model was trained with B = 32, so the conditioning signal it has
learned to expect is g_i / 32, independent of the batch size used at sampling time. See
AUTHORS_TRAIN_BATCH and docs/paper_vs_code.md.
"""
from __future__ import annotations

import math

import torch

RE = 1000.0
DT = 1.0 / 32.0
DRAG = 0.1
FORCING_K = 4
AUTHORS_TRAIN_BATCH = 32     # batch size behind the authors' batch-mean gradient (see module docstring)


def _spectral_operators(n: int, device, dtype):
    """Wavenumbers kx (rows), ky (columns), |k|^2 and the forcing -4 cos(4 y) on an n x n grid."""
    k = torch.fft.fftfreq(n, d=1.0 / n, device=device, dtype=dtype)
    kx, ky = torch.meshgrid(k, k, indexing="ij")
    y = torch.arange(n, device=device, dtype=dtype) * (2.0 * math.pi / n)
    forcing = -4.0 * torch.cos(FORCING_K * y)[None, :].expand(n, n)
    return kx, ky, kx ** 2 + ky ** 2, forcing


def vorticity_residual(w: torch.Tensor, re: float = RE, dt: float = DT, drag: float = DRAG) -> torch.Tensor:
    """PDE residual at the middle frame of 3-frame windows: (..., 3, n, n) -> (..., n, n).

    w must be in physical units (undo the data normalization first). Differentiable.
    """
    if w.shape[-3] != 3:
        raise ValueError(f"expected 3 frames on dim -3, got shape {tuple(w.shape)}")
    n = w.shape[-1]
    w_prev, w_mid, w_next = w[..., 0, :, :], w[..., 1, :, :], w[..., 2, :, :]
    kx, ky, k2, forcing = _spectral_operators(n, w.device, w.dtype)

    w_h = torch.fft.fft2(w_mid)
    psi_h = w_h / torch.where(k2 == 0, torch.ones_like(k2), k2)   # lap(psi) = -w
    psi_h = psi_h * (k2 != 0)                                      # zero-mean stream function
    half = n // 2 + 1

    def to_real(spec):
        return torch.fft.irfft2(spec[..., :half], s=(n, n))

    u = to_real(1j * ky * psi_h)          # u =  d psi / dy
    v = to_real(-1j * kx * psi_h)         # v = -d psi / dx
    wx = to_real(1j * kx * w_h)
    wy = to_real(1j * ky * w_h)
    lap_w = to_real(-k2 * w_h)

    dw_dt = (w_next - w_prev) / (2.0 * dt)
    return dw_dt + u * wx + v * wy - lap_w / re - (forcing - drag * w_mid)


def mean_sq_residual(w: torch.Tensor, **kwargs) -> torch.Tensor:
    """Mean squared residual of each window: (..., 3, n, n) -> (...)."""
    return vorticity_residual(w, **kwargs).pow(2).mean(dim=(-2, -1))


def residual_gradient(w: torch.Tensor, **kwargs):
    """Per-sample gradient of the mean squared residual, and the residual itself.

    Returns (grad, msr): grad has the shape of w, msr has the leading shape of w.
    Works under torch.no_grad() (e.g. inside a sampling loop): the graph is built locally.
    """
    with torch.enable_grad():
        w = w.detach().requires_grad_(True)
        msr = mean_sq_residual(w, **kwargs)
        # summing over samples keeps each sample's gradient independent of the batch size
        (grad,) = torch.autograd.grad(msr.sum(), w)
    return grad, msr.detach()
