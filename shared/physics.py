"""Reference (NumPy) implementation of the 2D Kolmogorov-flow vorticity residual.

The flow obeys the vorticity equation (paper Eq. 10) on the periodic box (0, 2*pi)^2:

    dw/dt + u . grad(w) = (1/Re) lap(w) + f,     f = -4 cos(4 y) - 0.1 w,     Re = 1000

with the velocity u = (d psi/dy, -d psi/dx) obtained from the stream function, lap(psi) = -w.
The residual of a 3-frame window [w_{t-1}, w_t, w_{t+1}] is evaluated at the middle frame:

    r = (w_{t+1} - w_{t-1}) / (2 dt)  +  u . grad(w_t)  -  (1/Re) lap(w_t)  +  0.1 w_t  +  4 cos(4 y)

Spatial derivatives are spectral (FFT), the time derivative is a central difference (dt = 1/32).
Array convention: the last two axes are (x, y) = (row, column), i.e. the forcing varies along columns,
matching the authors' code.

This module is the independent "judge": the residuals in original/ and pidm/ are tested against it,
and the equation loss used for evaluation (paper Eq. 12, see shared/metrics.py) is computed from it.
Only NumPy is used so it also runs in the PyTorch 1.7 environment.
"""
from __future__ import annotations

import numpy as np

RE = 1000.0          # Reynolds number
DT = 1.0 / 32.0      # time between consecutive frames
DRAG = 0.1           # linear drag coefficient in the forcing term
FORCING_K = 4        # wavenumber of the Kolmogorov forcing -4 cos(4 y)


def wavenumbers(n: int):
    """Integer wavenumbers (kx, ky) of an n x n periodic grid on (0, 2*pi)^2, each of shape (n, n).

    kx varies along the row axis, ky along the column axis (FFT ordering 0, 1, ..., -1).
    """
    k = np.fft.fftfreq(n, d=1.0 / n)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    return kx, ky


def kolmogorov_forcing(n: int, k: int = FORCING_K) -> np.ndarray:
    """The steady part of the forcing, -4 cos(k y), on an n x n grid (varies along columns)."""
    y = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.broadcast_to(-4.0 * np.cos(k * y)[None, :], (n, n))


def vorticity_residual(w, re: float = RE, dt: float = DT, drag: float = DRAG) -> np.ndarray:
    """PDE residual of 3-frame windows.

    Parameters
    ----------
    w : array of shape (..., 3, n, n)
        Consecutive vorticity frames [w_{t-1}, w_t, w_{t+1}] in physical units (not normalized).

    Returns
    -------
    r : array of shape (..., n, n)
        Residual at the middle frame. Zero for an exact solution of the discretized equation.
    """
    w = np.asarray(w, dtype=np.float64)
    if w.shape[-3] != 3:
        raise ValueError(f"expected 3 frames on axis -3, got shape {w.shape}")
    n = w.shape[-1]
    w_prev, w_mid, w_next = w[..., 0, :, :], w[..., 1, :, :], w[..., 2, :, :]

    kx, ky = wavenumbers(n)
    k2 = kx ** 2 + ky ** 2
    k2_safe = np.where(k2 == 0, 1.0, k2)          # avoid 0/0 for the stream function only

    w_h = np.fft.fft2(w_mid)
    psi_h = w_h / k2_safe                          # lap(psi) = -w  ->  psi_h = w_h / |k|^2
    psi_h[..., 0, 0] = 0.0                         # zero-mean stream function
    half = n // 2 + 1                              # keep the same Nyquist handling as irfft2

    def to_real(spec):
        return np.fft.irfft2(spec[..., :half], s=(n, n))

    u = to_real(1j * ky * psi_h)                   # u =  d psi / dy
    v = to_real(-1j * kx * psi_h)                  # v = -d psi / dx
    wx = to_real(1j * kx * w_h)
    wy = to_real(1j * ky * w_h)
    lap_w = to_real(-k2 * w_h)                     # exact Laplacian (zero at k = 0)

    dw_dt = (w_next - w_prev) / (2.0 * dt)
    advection = u * wx + v * wy
    forcing = kolmogorov_forcing(n) - drag * w_mid
    return dw_dt + advection - lap_w / re - forcing


def laminar_kolmogorov_amplitude(re: float = RE, drag: float = DRAG, k: int = FORCING_K) -> float:
    """Amplitude A of the steady laminar solution w = A cos(k y).

    For a pure shear flow the advection term vanishes, so the steady equation reduces to
    0 = -(k^2 / Re) A - 4 - drag * A, i.e. A = -4 / (k^2 / Re + drag). Used as an exact test case.
    """
    return -4.0 / (k ** 2 / re + drag)
