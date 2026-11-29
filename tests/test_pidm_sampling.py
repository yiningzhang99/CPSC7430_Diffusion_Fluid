"""Tests for pidm/diffusion.py, pidm/sampling.py and pidm/guidance.py.

Besides exact identities (an oracle noise predictor must give back x0), the sampler is compared
with the authors' ddim_steps / guided_ddim_steps on the same small random network.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pidm import guidance, sampling  # noqa: E402
from pidm.data import Normalizer  # noqa: E402
from pidm.diffusion import Diffusion  # noqa: E402
from pidm.unet import UNet  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
AUTHORS_STEPS = ROOT / "original" / "Diffusion-based-Fluid-Super-resolution" / "functions" / "denoising_step.py"
GOLDEN = np.load(Path(__file__).parent / "data" / "golden_residual_64.npz")
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="the authors' sampler hard-codes CUDA")


def authors_steps():
    spec = importlib.util.spec_from_file_location("authors_denoising_step", AUTHORS_STEPS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_alpha_bar_matches_authors_indexing():
    d = Diffusion()
    mod = authors_steps()
    t = torch.tensor([-1, 0, 309, 999])
    np.testing.assert_allclose(d.alpha_bar_at(t).flatten().numpy(),
                               mod.compute_alpha(d.betas, t).flatten().numpy(), rtol=1e-6)


def test_q_sample_statistics():
    d = Diffusion()
    x0 = torch.full((4000, 1, 1, 1), 2.0)
    xt = d.q_sample(x0, 500)
    a = d.alpha_bar_at(500)
    assert abs(xt.mean() - 2 * a.sqrt()) < 0.05 and abs(xt.std() - (1 - a).sqrt()) < 0.05


def test_ddim_with_oracle_noise_recovers_x0():
    d = Diffusion()
    x0 = torch.randn(2, 3, 8, 8)

    def oracle(x, t):                      # the exact noise that explains x given the known x0
        a = d.alpha_bar_at(t)
        return (x - a.sqrt() * x0) / (1 - a).sqrt()

    out = sampling.reconstruct(d, x0 + 0.5 * torch.randn_like(x0), oracle, t0=320, n_steps=32)
    torch.testing.assert_close(out, x0, rtol=1e-4, atol=1e-4)


def test_timestep_sequence_and_decay():
    assert sampling.timestep_sequence(320, 32) == list(range(0, 320, 10))
    seen = []
    d = Diffusion()
    sampling.reconstruct(d, torch.zeros(1, 3, 4, 4), lambda x, t: torch.zeros_like(x),
                         t0=160, n_steps=16, n_outer=3, callback=lambda t, **_: seen.append(t))
    # Same formula as the authors: t_k = int(160 * 0.7^k) = 160, 111 (float round-off), 78 and
    # requested steps 16, 11, 7 -> strides 10, 10, 11 -> range() gives 16, 12, 8 steps
    # (one more than requested whenever t_k is not a multiple of the step count).
    assert seen[0] == 150 and seen[16] == 110 and seen[28] == 77
    assert seen.count(0) == 3 and len(seen) == 16 + 12 + 8


SMALL = dict(resolution=32, ch=32, ch_mult=(1, 2), num_res_blocks=1, attn_resolutions=(16,))


@gpu
def test_unconditional_ddim_matches_authors():
    torch.manual_seed(0)
    model = UNet(**SMALL).cuda().eval()
    d = Diffusion(device="cuda")
    x = torch.randn(2, 3, 32, 32, device="cuda")
    seq = sampling.timestep_sequence(320, 32)
    with torch.no_grad():
        theirs = authors_steps().ddim_steps(x, seq, model, d.betas)[0][-1].cuda()
    ours = sampling.ddim_loop(d, x, seq, sampling.model_eps(model))
    torch.testing.assert_close(ours, theirs, rtol=1e-4, atol=1e-4)


@gpu
def test_guided_ddim_matches_authors():
    # Authors' conditional sampling = learned guidance + subtracting the condition every step.
    torch.manual_seed(0)
    model = UNet(conditional=True, **SMALL).cuda().eval()
    d = Diffusion(device="cuda")
    x = torch.randn(2, 3, 32, 32, device="cuda")
    seq = sampling.timestep_sequence(320, 32)
    cond = lambda z: 0.01 * torch.sin(z)            # any deterministic condition works for this test
    with torch.no_grad():
        theirs = authors_steps().guided_ddim_steps(x, seq, model, d.betas, w=0.5, dx_func=cond)[0][-1].cuda()
    ours = sampling.ddim_loop(d, x, seq, guidance.cfg_eps(model, cond, w=0.5),
                              post_step=guidance.residual_descent(cond, lam=1.0))
    torch.testing.assert_close(ours, theirs, rtol=1e-4, atol=1e-4)


def test_physics_gradient_scaling_matches_authors_convention():
    # authors: grad of the batch-mean residual of denormalized x, divided by std
    norm = Normalizer(mean=0.0, std=4.7)
    w = torch.from_numpy(GOLDEN["windows"]).double()
    c = guidance.PhysicsGradient(norm, batch_scale=w.shape[0])(norm.normalize(w))
    np.testing.assert_allclose(c.numpy(), GOLDEN["grad_batch"] / 4.7, rtol=1e-4, atol=1e-6 * np.abs(GOLDEN["grad_batch"]).max())


def test_physics_gradient_cache():
    norm = Normalizer(0.0, 1.0)
    pg = guidance.PhysicsGradient(norm)
    x = torch.from_numpy(GOLDEN["windows"][:1]).double()
    assert pg(x) is pg(x)
    assert pg(x.clone()) is not pg(x)


def test_x0_descent_lowers_residual_of_estimate():
    # one small step along -c must reduce the residual of x0_hat (sanity check of the sign)
    from pidm import physics
    norm = Normalizer(0.0, 4.7)
    d = Diffusion()
    x0_hat = norm.normalize(torch.from_numpy(GOLDEN["windows"]).double())
    step = guidance.x0_residual_descent(d, guidance.PhysicsGradient(norm, batch_scale=1), lam=1e-4)
    moved = step(x0_hat.clone(), x0_hat=x0_hat, t_next=-1)
    before = physics.mean_sq_residual(norm.denormalize(x0_hat))
    after = physics.mean_sq_residual(norm.denormalize(moved))
    assert torch.all(after < before)
