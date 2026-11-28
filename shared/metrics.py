"""Evaluation metrics, identical for every method.

- l2_error         paper Eq. (11): RMSE over the grid points of each frame.
- equation_loss    paper Eq. (12): mean squared PDE residual of a 3-frame window, divided by the mean
                   squared vorticity of the ground truth. The paper calls the denominator "the average
                   squared L2 norm of the vorticity"; we read it as the grid average of w^2.
                   Ground truth is NOT zero: on 40 test windows we measure mean 0.56 at 256x256 and
                   3.0 at 64x64 (average pooling breaks the equation). The paper's diffusion results
                   (0.20-0.22, Table 1) are below the 256x256 ground truth, so lower is not always
                   better: always report the ground-truth value next to a method's equation loss.
- energy_spectrum  radially averaged kinetic-energy spectrum E(k).
"""
from __future__ import annotations

import numpy as np

from .physics import vorticity_residual, wavenumbers


def l2_error(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """RMSE over the last two axes; returns an array of the leading shape (e.g. per sample and frame)."""
    diff = np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64)
    return np.sqrt((diff ** 2).mean(axis=(-2, -1)))


def equation_loss(pred_windows: np.ndarray, true_windows: np.ndarray) -> np.ndarray:
    """Normalized PDE residual (Eq. 12) of predicted 3-frame windows, shape (..., 3, n, n) -> (...)."""
    r = vorticity_residual(pred_windows)
    scale = (np.asarray(true_windows, dtype=np.float64) ** 2).mean(axis=(-3, -2, -1))
    return (r ** 2).mean(axis=(-2, -1)) / scale


def energy_spectrum(w: np.ndarray):
    """Radially averaged kinetic-energy spectrum of vorticity fields (..., n, n).

    E(k) = sum over |k'| in [k - 0.5, k + 0.5) of 0.5 |u_hat|^2, with |u_hat|^2 = |w_hat|^2 / |k|^2,
    averaged over all leading axes. Returns (k, E) for k = 0 .. n/2 - 1.
    """
    w = np.asarray(w, dtype=np.float64)
    n = w.shape[-1]
    w_h = np.fft.fft2(w) / n ** 2
    kx, ky = wavenumbers(n)
    k2 = kx ** 2 + ky ** 2
    e = 0.5 * np.abs(w_h) ** 2 / np.where(k2 == 0, 1.0, k2)
    e = e.reshape(-1, n, n).mean(axis=0)
    shell = np.sqrt(k2).round().astype(int)
    k = np.arange(n // 2)
    return k, np.array([e[shell == i].sum() for i in k])
