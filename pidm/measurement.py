"""Improvement B: measurement consistency (keep the reconstruction faithful to the low-res input).

The sampler of the paper only uses the input y once, as the starting point. Afterwards nothing stops
the model from drifting away from it, which is why diffusion is no better than bicubic in L2.
Here we correct the clean estimate after every DDIM step so that, seen at low resolution, it agrees
with the input (the "range-null space" idea of DDNM, Wang et al. 2023):

    x0_hat  <-  x0_hat + lam * A_pinv( y - A(x0_hat) )

A is the observation operator (how y was made from the high-res field) and A_pinv lifts a coarse
correction back to the fine grid with A(A_pinv(r)) = r, so lam = 1 makes A(x0_hat) = y exactly while
the details the model added (invisible to A) are kept. The corrected x0_hat is then moved into x_next
with the factor sqrt(a_next), as in x0_residual_descent.

Operators (all periodic, acting on the last two axes of torch tensors):
    "avg"        A = f x f block average,   A_pinv = repeat each value f x f times
    "subsample"  A = every f-th point,      A_pinv = cubic interpolation through the kept points
"""
from __future__ import annotations

import numpy as np
import torch

from .diffusion import Diffusion


def _cubic_interp_matrix(m: int, f: int, a: float = -0.75) -> np.ndarray:
    """(m*f, m) periodic cubic-convolution matrix whose rows f*i pick coarse sample i exactly."""
    def k(s):
        s = np.abs(s)
        return np.where(s <= 1, (a + 2) * s ** 3 - (a + 3) * s ** 2 + 1,
                        np.where(s < 2, a * s ** 3 - 5 * a * s ** 2 + 8 * a * s - 4 * a, 0.0))
    src = np.arange(m * f) / f                       # fine point j sits at coarse coordinate j / f
    base = np.floor(src).astype(int)
    mat = np.zeros((m * f, m))
    for off in range(-1, 3):
        np.add.at(mat, (np.arange(m * f), (base + off) % m), k(src - base - off))
    return mat


class Observation:
    """Observation operator A and its lifting A_pinv, for a factor f and kind "avg" or "subsample"."""

    def __init__(self, kind: str, f: int):
        if kind not in ("avg", "subsample"):
            raise ValueError(f"unknown observation kind {kind!r}")
        self.kind, self.f = kind, f
        self._mats = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.f
        if self.kind == "avg":
            *lead, h, w = x.shape
            return x.reshape(*lead, h // f, f, w // f, f).mean(dim=(-3, -1))
        return x[..., ::f, ::f]

    def lift(self, r: torch.Tensor) -> torch.Tensor:
        if self.kind == "avg":
            return r.repeat_interleave(self.f, -2).repeat_interleave(self.f, -1)
        m = r.shape[-1]
        if m not in self._mats:
            self._mats[m] = torch.from_numpy(_cubic_interp_matrix(m, self.f))
        mat = self._mats[m].to(r)
        return mat @ r @ mat.T


def measurement_consistency(diffusion: Diffusion, obs: Observation, y: torch.Tensor, lam: float = 1.0,
                            stop_at: int = 0):
    """post_step hook (see pidm/sampling.py): pull x0_hat toward A(x0_hat) = y after every step.

    y must be in the same normalized units as the sampler's x (normalization is affine and A keeps
    constants, so normalizing the low-res input directly is the same as normalizing first).
    stop_at: skip the correction once t_next < stop_at, so the last denoising steps can smooth out
    the grid pattern that the coarse correction leaves behind.
    """
    def post_step(x_next, *, x0_hat, t_next, **_):
        if stop_at > 0 and t_next < stop_at:        # (the last step has t_next = -1)
            return x_next
        correction = lam * obs.lift(y - obs.forward(x0_hat))
        return x_next + diffusion.alpha_bar_at(t_next).sqrt() * correction
    return post_step
