"""Observation operators: how a low-fidelity input y = A(x) is produced from a high-res field x,
and how such an input is lifted back to the high-res grid.

Forward operators (high-res -> observation):
    avg_pool(x, f)          f x f block average (how our 64x64 data and 16x16 inputs are made)
    subsample(x, f)         every f-th grid point ("uniform downsampling" in the paper)
    random_mask(n, ratio)   random collocation points ("sparse measurements", 5% / 1.5625%)

Lifting operators (observation -> high-res grid, what the diffusion model receives):
    nearest_upsample(y, f)  repeat each coarse value f x f times
    bicubic_upsample(y, f)  periodic bicubic interpolation (baseline)
    nearest_fill(x, mask)   fill unobserved points with the value of the nearest observed point
    gaussian_smooth(x, s)   periodic Gaussian smoothing, untruncated (what the paper's text describes)
    truncated_gaussian_smooth(x, k)
                            k x k Gaussian blur with sigma = k (what the authors' code applies
                            to the 8x and 1.5625% inputs; see docs/paper_vs_code.md)

All functions act on the last two axes and accept any leading batch / channel axes.
The domain is periodic, so every operator wraps around the boundary.
"""
from __future__ import annotations

import numpy as np

# ----------------------------------------------------------------------------- forward operators


def avg_pool(x: np.ndarray, f: int) -> np.ndarray:
    """Average over non-overlapping f x f blocks: (..., n, n) -> (..., n/f, n/f)."""
    *lead, h, w = x.shape
    if h % f or w % f:
        raise ValueError(f"grid {h}x{w} is not divisible by {f}")
    return x.reshape(*lead, h // f, f, w // f, f).mean(axis=(-3, -1))


def subsample(x: np.ndarray, f: int) -> np.ndarray:
    """Keep every f-th grid point, starting at index 0: (..., n, n) -> (..., n/f, n/f)."""
    return x[..., ::f, ::f]


def random_mask(n: int, ratio: float, seed: int = 0) -> np.ndarray:
    """Boolean (n, n) mask with round(ratio * n * n) observed points chosen uniformly at random."""
    rng = np.random.default_rng(seed)
    m = int(round(ratio * n * n))
    flat = np.zeros(n * n, dtype=bool)
    flat[rng.choice(n * n, size=m, replace=False)] = True
    return flat.reshape(n, n)


# ----------------------------------------------------------------------------- lifting operators


def nearest_upsample(y: np.ndarray, f: int) -> np.ndarray:
    """Repeat each value f x f times: (..., m, m) -> (..., m*f, m*f)."""
    return np.repeat(np.repeat(y, f, axis=-2), f, axis=-1)


def _cubic_weights(t: np.ndarray, a: float) -> np.ndarray:
    """Weights of the 4 neighbours (offsets -1, 0, 1, 2) for fractional position t in [0, 1)."""
    def k(s):
        s = np.abs(s)
        return np.where(s <= 1, (a + 2) * s ** 3 - (a + 3) * s ** 2 + 1,
                        np.where(s < 2, a * s ** 3 - 5 * a * s ** 2 + 8 * a * s - 4 * a, 0.0))
    offsets = np.array([-1.0, 0.0, 1.0, 2.0])
    return k(t[:, None] - offsets[None, :])            # (n_out, 4)


def _cubic_upsample_axis(y: np.ndarray, f: int, axis: int, a: float) -> np.ndarray:
    m = y.shape[axis]
    out = np.arange(m * f)
    src = (out + 0.5) / f - 0.5                         # pixel-centre alignment (align_corners=False)
    base = np.floor(src).astype(int)
    w = _cubic_weights(src - base, a)                   # (m*f, 4)
    idx = (base[:, None] + np.arange(-1, 3)[None, :]) % m   # periodic neighbours, (m*f, 4)
    y = np.moveaxis(y, axis, -1)
    res = (y[..., idx] * w).sum(axis=-1)
    return np.moveaxis(res, -1, axis)


def bicubic_upsample(y: np.ndarray, f: int, a: float = -0.75) -> np.ndarray:
    """Periodic bicubic interpolation by an integer factor f: (..., m, m) -> (..., m*f, m*f).

    Separable cubic convolution with a = -0.75 and pixel-centre alignment, i.e. the same kernel as
    torch.nn.functional.interpolate(mode="bicubic", align_corners=False), but wrapping around the
    periodic boundary instead of clamping.
    """
    y = np.asarray(y, dtype=np.float64)
    return _cubic_upsample_axis(_cubic_upsample_axis(y, f, -1, a), f, -2, a)


def nearest_fill(x: np.ndarray, mask: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Replace unobserved points (mask == False) by the value of the nearest observed point.

    Distances are Euclidean on the periodic grid. x has shape (..., n, n), mask (n, n).
    """
    n = mask.shape[-1]
    obs = np.argwhere(mask)                              # (m, 2)
    grid = np.indices((n, n)).reshape(2, -1).T           # (n*n, 2)
    nearest = np.empty(n * n, dtype=int)
    for s in range(0, n * n, chunk):
        d = np.abs(grid[s:s + chunk, None, :] - obs[None, :, :])
        d = np.minimum(d, n - d)                         # periodic wrap
        nearest[s:s + chunk] = np.argmin((d ** 2).sum(-1), axis=1)
    src = obs[nearest]                                   # (n*n, 2)
    return x[..., src[:, 0], src[:, 1]].reshape(x.shape)


def gaussian_smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    """Periodic Gaussian smoothing with standard deviation sigma (in grid points), done exactly in Fourier space."""
    n = x.shape[-1]
    k = np.fft.fftfreq(n)                                # cycles per grid point
    g = np.exp(-2.0 * (np.pi * sigma) ** 2 * (k[:, None] ** 2 + k[None, :] ** 2))
    return np.real(np.fft.ifft2(np.fft.fft2(x) * g))


def truncated_gaussian_smooth(x: np.ndarray, size: int, sigma: float = None) -> np.ndarray:
    """Periodic Gaussian blur truncated to a size x size window (size odd), sigma defaults to size.

    This is the filter the authors' code applies to the 8x / 1.5625% inputs:
    torchvision GaussianBlur(kernel_size=size, sigma=size) after circular padding. The 1D weights
    exp(-d^2 / (2 sigma^2)), d = -(size-1)/2 .. (size-1)/2, are normalized and applied along each axis.
    """
    if size % 2 == 0:
        raise ValueError("size must be odd")
    sigma = float(size) if sigma is None else sigma
    d = np.arange(size) - (size - 1) // 2
    w = np.exp(-d ** 2 / (2.0 * sigma ** 2))
    w /= w.sum()
    x = np.asarray(x, dtype=np.float64)
    for axis in (-1, -2):
        x = sum(wi * np.roll(x, -di, axis=axis) for wi, di in zip(w, d))
    return x
