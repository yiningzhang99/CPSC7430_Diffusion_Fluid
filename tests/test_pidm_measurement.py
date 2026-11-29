"""Tests for pidm/measurement.py (improvement B)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pidm.diffusion import Diffusion  # noqa: E402
from pidm.measurement import Observation, measurement_consistency  # noqa: E402
from shared import operators  # noqa: E402


@pytest.mark.parametrize("kind", ["avg", "subsample"])
def test_forward_matches_numpy_and_lift_is_right_inverse(kind):
    x = torch.randn(2, 3, 32, 32, dtype=torch.float64)
    obs = Observation(kind, 4)
    ref = operators.avg_pool if kind == "avg" else operators.subsample
    np.testing.assert_allclose(obs.forward(x).numpy(), ref(x.numpy(), 4), atol=1e-12)
    r = torch.randn(2, 3, 8, 8, dtype=torch.float64)
    torch.testing.assert_close(obs.forward(obs.lift(r)), r)          # A(A_pinv(r)) = r


def test_subsample_lift_is_smooth_and_keeps_constants():
    obs = Observation("subsample", 4)
    up = obs.lift(torch.full((1, 8, 8), 2.5, dtype=torch.float64))
    torch.testing.assert_close(up, torch.full((1, 32, 32), 2.5, dtype=torch.float64))


@pytest.mark.parametrize("kind", ["avg", "subsample"])
def test_full_consistency_makes_x0_match_the_input(kind):
    d = Diffusion(device="cpu")
    obs = Observation(kind, 4)
    x0_hat = torch.randn(1, 3, 32, 32, dtype=torch.float64)
    y = torch.randn(1, 3, 8, 8, dtype=torch.float64)
    hook = measurement_consistency(d, obs, y, lam=1.0)
    out = hook(torch.zeros_like(x0_hat) + x0_hat, x0_hat=x0_hat, t_next=-1)   # last step: x_next = x0_hat
    torch.testing.assert_close(obs.forward(out), y)
