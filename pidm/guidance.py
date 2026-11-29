"""Guidance hooks for the sampler in pidm/sampling.py.

predict_eps hooks (how the noise is predicted):
    cfg_eps            classifier-free physics guidance, paper Alg. 2 line 8:
                       eps = (1 + w) eps(x_t, t, c) - w eps(x_t, t),  c = residual gradient at x_t

post_step hooks (a correction applied after each DDIM step):
    residual_descent   paper Eq. 9: x_next <- x_next - lambda * c(x_t)  (gradient at the NOISY x_t).
                       The authors' code applies this with lambda = 1 whenever the conditional
                       model is used, on top of the learned guidance.
    x0_residual_descent  improvement C: the gradient is taken at the Tweedie estimate x0_hat, where
                       the residual is meaningful, and moved into x_next with the factor sqrt(a_next).

The physics condition c is the per-sample residual gradient w.r.t. the normalized field, scaled as
in the authors' code (see PhysicsGradient).
"""
from __future__ import annotations

import torch

from . import physics
from .data import Normalizer
from .diffusion import Diffusion


class PhysicsGradient:
    """c(x) = d mean(r^2) / d w  evaluated at w = denormalize(x), divided by (std * batch_scale).

    The division by std is the authors' convention (they call it dx / scaler.scale()). batch_scale
    replaces their implicit 1/batch-size factor (see pidm/physics.py): use 32 for their conditional
    checkpoint and for models trained with our code. Results of the last call are cached so that the
    learned guidance and the gradient step can share one evaluation.
    """

    def __init__(self, normalizer: Normalizer, batch_scale: float = physics.AUTHORS_TRAIN_BATCH):
        self.normalizer, self.batch_scale = normalizer, batch_scale
        self._last = (None, None)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self._last[0] is x:
            return self._last[1]
        grad, _ = physics.residual_gradient(self.normalizer.denormalize(x))
        c = grad / (self.normalizer.std * self.batch_scale)
        self._last = (x, c)
        return c


def cfg_eps(model, condition_fn, w: float = 0.0):
    """Classifier-free guidance. w = 0 uses only the conditional prediction (authors' setting)."""
    def predict(x, t):
        tt = torch.full((x.shape[0],), float(t), device=x.device)
        eps_c = model(x, tt, condition_fn(x))
        return eps_c if w == 0 else (1 + w) * eps_c - w * model(x, tt)
    return predict


def residual_descent(condition_fn, lam: float = 1.0):
    """Paper Eq. 9: subtract lam * c(x_t) from the DDIM update."""
    def post_step(x_next, *, x_t, **_):
        return x_next - lam * condition_fn(x_t)
    return post_step


def x0_residual_descent(diffusion: Diffusion, condition_fn, lam: float = 1.0):
    """Improvement C: descend the residual of x0_hat instead of the noisy x_t.

    Moving x0_hat by -lam * c(x0_hat) moves x_next = sqrt(a_next) x0_hat + ... by sqrt(a_next) times that.
    """
    def post_step(x_next, *, x0_hat, t_next, **_):
        return x_next - lam * diffusion.alpha_bar_at(t_next).sqrt() * condition_fn(x0_hat)
    return post_step


def chain(*post_steps):
    """Apply several post_step hooks one after another."""
    def post_step(x_next, **kw):
        for f in post_steps:
            x_next = f(x_next, **kw)
        return x_next
    return post_step
