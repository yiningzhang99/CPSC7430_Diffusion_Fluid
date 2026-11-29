"""Tests for shared/: the reference PDE residual, observation operators, metrics and data windows.

They need neither the 3.4 GB dataset nor original/: the comparison with the authors' code uses the
small golden file tests/data/golden_residual_64.npz (see tests/data/make_golden.py).
"""
from pathlib import Path

import numpy as np
import pytest

from shared import data, metrics, operators, physics

GOLDEN = np.load(Path(__file__).parent / "data" / "golden_residual_64.npz")


# ----------------------------------------------------------------------------- physics


@pytest.mark.parametrize("n", [64, 256])
def test_laminar_solution_has_zero_residual(n):
    # w = A cos(4y) with A = -4 / (16/Re + 0.1) is an exact steady solution, so every term must cancel.
    y = np.linspace(0, 2 * np.pi, n, endpoint=False)
    w = np.broadcast_to(physics.laminar_kolmogorov_amplitude() * np.cos(4 * y)[None, :], (n, n))
    r = physics.vorticity_residual(np.stack([w, w, w]))
    assert np.abs(r).max() < 1e-9


def test_forcing_direction_matters():
    # The same profile along the other axis is NOT a solution: guards against swapped axes.
    n = 64
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    w = np.broadcast_to(physics.laminar_kolmogorov_amplitude() * np.cos(4 * x)[:, None], (n, n))
    assert np.abs(physics.vorticity_residual(np.stack([w, w, w]))).max() > 1.0


def test_residual_matches_authors_code():
    r = physics.vorticity_residual(GOLDEN["windows"])
    ours = (r ** 2).mean(axis=(-2, -1))
    np.testing.assert_allclose(ours, GOLDEN["mean_sq_residual"], rtol=1e-6)


def test_residual_accepts_batches():
    w = GOLDEN["windows"]
    batched = physics.vorticity_residual(w)
    single = np.stack([physics.vorticity_residual(x) for x in w])
    np.testing.assert_allclose(batched, single)


# ----------------------------------------------------------------------------- operators


def test_avg_pool_inverts_nearest_upsample():
    y = np.random.default_rng(0).normal(size=(2, 16, 16))
    np.testing.assert_allclose(operators.avg_pool(operators.nearest_upsample(y, 4), 4), y)


def test_subsample_picks_every_fth_point():
    x = np.arange(64.0).reshape(8, 8)
    np.testing.assert_array_equal(operators.subsample(x, 4), x[[0, 4]][:, [0, 4]])


@pytest.mark.parametrize("a, min_order", [(-0.75, 0.9), (-0.5, 2.9)])
def test_bicubic_converges_and_wraps_periodically(a, min_order):
    # Cubic convolution with a = -0.75 (the PyTorch / OpenCV default) is first-order accurate,
    # a = -0.5 is third-order accurate. A periodic field must be equally accurate at the boundary.
    def field(n):
        t = (np.arange(n) + 0.5) / n * 2 * np.pi        # pixel centres
        return np.sin(t)[:, None] * np.cos(2 * t)[None, :]
    errs = []
    for n_lo in (32, 64):
        e = np.abs(operators.bicubic_upsample(field(n_lo), 4, a=a) - field(4 * n_lo))
        border = max(e[:4].max(), e[-4:].max(), e[:, :4].max(), e[:, -4:].max())
        assert border <= e[8:-8, 8:-8].max() * 1.01
        errs.append(e.max())
    assert np.log2(errs[0] / errs[1]) > min_order


def test_bicubic_matches_torch_away_from_boundary():
    torch = pytest.importorskip("torch")
    y = np.random.default_rng(1).normal(size=(16, 16))
    ref = torch.nn.functional.interpolate(torch.from_numpy(y)[None, None], scale_factor=4,
                                          mode="bicubic", align_corners=False)[0, 0].numpy()
    ours = operators.bicubic_upsample(y, 4)
    np.testing.assert_allclose(ours[8:-8, 8:-8], ref[8:-8, 8:-8], atol=1e-10)


def test_random_mask_ratio_and_seed():
    m = operators.random_mask(64, 0.05, seed=3)
    assert m.sum() == round(0.05 * 64 * 64)
    np.testing.assert_array_equal(m, operators.random_mask(64, 0.05, seed=3))


def test_nearest_fill_keeps_observations_and_fills_from_neighbours():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(3, 32, 32))
    mask = operators.random_mask(32, 0.1, seed=0)
    filled = operators.nearest_fill(x, mask)
    np.testing.assert_array_equal(filled[:, mask], x[:, mask])
    values = set(np.round(x[0, mask], 12))
    assert set(np.round(filled[0].ravel(), 12)) <= values


def test_gaussian_smooth_keeps_mean_and_damps_noise():
    x = np.random.default_rng(3).normal(size=(64, 64))
    s = operators.gaussian_smooth(x, sigma=2.0)
    assert abs(s.mean() - x.mean()) < 1e-12
    assert s.std() < 0.3 * x.std()


def test_truncated_gaussian_matches_explicit_convolution():
    x = np.random.default_rng(4).normal(size=(16, 16))
    s = operators.truncated_gaussian_smooth(x, 5)
    d = np.arange(-2, 3)
    w = np.exp(-d ** 2 / 50.0)
    w2 = np.outer(w, w) / w.sum() ** 2
    i, j = 0, 15                                          # a corner point: neighbours wrap around
    expected = sum(w2[a, b] * x[(i + da) % 16, (j + db) % 16]
                   for a, da in enumerate(d) for b, db in enumerate(d))
    assert abs(s[i, j] - expected) < 1e-12


def test_truncated_gaussian_matches_authors_torchvision_call():
    torch = pytest.importorskip("torch")
    transforms = pytest.importorskip("torchvision.transforms")
    x = np.random.default_rng(5).normal(size=(2, 3, 32, 32)).astype(np.float32)
    k, p = 7, 3
    padded = torch.nn.functional.pad(torch.from_numpy(x), (p, p, p, p), mode="circular")
    ref = transforms.GaussianBlur(kernel_size=k, sigma=k)(padded)[..., p:-p, p:-p].numpy()
    np.testing.assert_allclose(operators.truncated_gaussian_smooth(x, k), ref, atol=1e-5)


# ----------------------------------------------------------------------------- metrics


def test_l2_error():
    a = np.zeros((2, 3, 8, 8))
    b = np.full((2, 3, 8, 8), 2.0)
    np.testing.assert_allclose(metrics.l2_error(a, b), np.full((2, 3), 2.0))


def test_equation_loss_is_zero_for_laminar_solution():
    n = 64
    y = np.linspace(0, 2 * np.pi, n, endpoint=False)
    w = np.broadcast_to(physics.laminar_kolmogorov_amplitude() * np.cos(4 * y)[None, :], (n, n))
    win = np.stack([w, w, w])
    assert metrics.equation_loss(win, win) < 1e-20


def test_energy_spectrum_of_single_mode():
    # w = cos(4x) has all its energy in the shell |k| = 4.
    n = 64
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    w = np.broadcast_to(np.cos(4 * x)[:, None], (n, n))
    k, e = metrics.energy_spectrum(w)
    assert np.argmax(e) == 4 and e[4] > 1e3 * np.delete(e, 4).max()


# ----------------------------------------------------------------------------- data


def test_windows_follow_authors_ordering():
    traj = np.arange(2 * 5 * 2 * 2, dtype=np.float32).reshape(2, 5, 2, 2)   # 2 trajectories, 5 frames
    assert data.num_windows(traj) == 2 * 3
    np.testing.assert_array_equal(data.window(traj, 0), traj[0, 0:3])
    np.testing.assert_array_equal(data.window(traj, 3), traj[1, 0:3])     # 4th window = 2nd trajectory
    train, test = data.split(np.zeros((40, 1, 1, 1)))
    assert train.shape[0] == 36 and test.shape[0] == 4
