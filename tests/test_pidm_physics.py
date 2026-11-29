"""Tests for pidm/physics.py: the differentiable residual must agree with the NumPy reference
(shared/physics.py) and with the gradient computed by the authors' code (golden file)."""
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pidm import physics  # noqa: E402
from shared import physics as ref  # noqa: E402

GOLDEN = np.load(Path(__file__).parent / "data" / "golden_residual_64.npz")


def test_residual_matches_numpy_reference():
    w = GOLDEN["windows"].astype(np.float64)
    ours = physics.vorticity_residual(torch.from_numpy(w)).numpy()
    np.testing.assert_allclose(ours, ref.vorticity_residual(w), rtol=1e-10, atol=1e-10)


def test_laminar_solution_has_zero_residual():
    n = 64
    y = np.linspace(0, 2 * np.pi, n, endpoint=False)
    w = np.broadcast_to(ref.laminar_kolmogorov_amplitude() * np.cos(4 * y)[None, :], (n, n))
    w = torch.from_numpy(np.stack([w, w, w]).copy())
    assert physics.vorticity_residual(w).abs().max() < 1e-9


def test_gradient_matches_authors_code():
    # The authors differentiate the BATCH mean, so their gradient is ours divided by the batch size.
    w = torch.from_numpy(GOLDEN["windows"]).double()
    grad, msr = physics.residual_gradient(w)
    np.testing.assert_allclose(msr.numpy(), GOLDEN["mean_sq_residual"], rtol=1e-6)
    authors = GOLDEN["grad_batch"]
    ours = grad.numpy() / w.shape[0]
    rel = np.abs(ours - authors).max() / np.abs(authors).max()
    assert rel < 1e-5


def test_gradient_is_independent_of_batch_size():
    w = torch.from_numpy(GOLDEN["windows"]).double()
    batched, _ = physics.residual_gradient(w)
    single, _ = physics.residual_gradient(w[:1])
    torch.testing.assert_close(batched[:1], single)


def test_gradient_against_finite_differences():
    w = torch.randn(1, 3, 16, 16, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: physics.mean_sq_residual(x), (w,))


def test_gradient_works_inside_no_grad():
    w = torch.from_numpy(GOLDEN["windows"][:1]).double()
    with torch.no_grad():
        grad, _ = physics.residual_gradient(w)
    assert grad.abs().sum() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_runs_on_gpu_in_float32():
    w = torch.from_numpy(GOLDEN["windows"])
    cpu = physics.mean_sq_residual(w.double())
    gpu = physics.mean_sq_residual(w.cuda()).double().cpu()
    torch.testing.assert_close(gpu, cpu, rtol=1e-4, atol=0)
