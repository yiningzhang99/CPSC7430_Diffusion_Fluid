"""DDIM sampling (sigma = 0) and the SDEdit-style reconstruction of paper Algorithm 2.

One reverse DDIM step from timestep t to t_next < t (paper Alg. 2, lines 8-10):

    eps     = predict_eps(x_t, t)                                  (plain model, or with guidance)
    x0_hat  = (x_t - sqrt(1 - a_t) eps) / sqrt(a_t)                 (a = alpha_bar)
    x_next  = sqrt(a_next) x0_hat + sqrt(1 - a_next) eps
    x_next  = post_step(x_next, ...)                               (optional correction, e.g. Eq. 9)

Reconstruction (Alg. 2): start from the low-fidelity field lifted to the high-res grid, add noise
up to a moderate level t0 (so that large scales survive), run the reverse chain to t = 0, and
repeat K times, each time starting from the previous output. Like the authors' code, both t0 and
the number of steps shrink by a factor `decay` at every outer iteration.

The two hooks keep this file free of any physics: see pidm/guidance.py for the hooks.
"""
from __future__ import annotations

from typing import Callable, List, Optional

import torch

from .diffusion import Diffusion

# predict_eps(x_t, t) -> eps;  t is a python int, the same for the whole batch
PredictEps = Callable[[torch.Tensor, int], torch.Tensor]
# post_step(x_next, x_t=..., x0_hat=..., t=..., t_next=...) -> corrected x_next
PostStep = Callable[..., torch.Tensor]


def model_eps(model) -> PredictEps:
    """predict_eps hook for a plain (unconditional, or conditional-without-condition) network."""
    def predict(x, t):
        return model(x, torch.full((x.shape[0],), float(t), device=x.device))
    return predict


def timestep_sequence(t0: int, n_steps: int) -> List[int]:
    """Evenly spaced timesteps below t0, as in the authors' code: range(0, t0, t0 // n_steps)."""
    return list(range(0, t0, max(t0 // n_steps, 1)))


@torch.no_grad()
def ddim_loop(diffusion: Diffusion, x: torch.Tensor, timesteps: List[int], predict_eps: PredictEps,
              post_step: Optional[PostStep] = None, callback: Optional[Callable] = None) -> torch.Tensor:
    """Run the reverse DDIM chain from x at timesteps[-1] down through timesteps[0] to clean data."""
    previous = [-1] + list(timesteps[:-1])
    for t, t_next in zip(reversed(timesteps), reversed(previous)):
        eps = predict_eps(x, t)
        x0_hat = diffusion.predict_x0(x, t, eps)
        a_next = diffusion.alpha_bar_at(t_next)
        x_next = a_next.sqrt() * x0_hat + (1 - a_next).sqrt() * eps
        if post_step is not None:
            x_next = post_step(x_next, x_t=x, x0_hat=x0_hat, t=t, t_next=t_next)
        if callback is not None:
            callback(t=t, x=x_next, x0_hat=x0_hat)
        x = x_next
    return x


def sample(diffusion: Diffusion, shape, predict_eps: PredictEps, n_steps: int = 100, device="cpu",
           generator: Optional[torch.Generator] = None, **kwargs) -> torch.Tensor:
    """Unconditional generation from pure noise with n_steps DDIM steps."""
    x = torch.randn(shape, device=device, generator=generator)
    return ddim_loop(diffusion, x, timestep_sequence(diffusion.num_steps, n_steps), predict_eps, **kwargs)


def reconstruct(diffusion: Diffusion, x_guide: torch.Tensor, predict_eps: PredictEps,
                t0: int = 320, n_steps: int = 32, n_outer: int = 1, decay: float = 0.7,
                post_step: Optional[PostStep] = None, noise_level: str = "first_step",
                generator: Optional[torch.Generator] = None, callback: Optional[Callable] = None,
                return_all: bool = False):
    """Paper Algorithm 2: SDEdit-style reconstruction from a (normalized) low-fidelity guide.

    t0, n_steps     noise level and number of DDIM steps of the first outer iteration
                    (paper settings: 8x -> t0 = 320, 32 steps; 4x -> t0 = 160 with n_outer = 3)
    n_outer, decay  K outer iterations; iteration k uses int(t0 * decay^k), int(n_steps * decay^k)
    noise_level     "first_step": noise the guide to alpha_bar of the first denoising step (consistent).
                    "authors": noise to alpha_bar[t0 - 1] as the authors' code does, although their
                    first step is at the largest multiple of the stride below t0 (e.g. 310 for t0 = 320).
    Returns the final reconstruction, or the list of outputs of every outer iteration if return_all.
    """
    x0, outputs = x_guide, []
    for k in range(n_outer):
        t_k = int(t0 * decay ** k)
        steps = timestep_sequence(t_k, max(int(n_steps * decay ** k), 1))
        t_noise = steps[-1] if noise_level == "first_step" else t_k - 1
        noise = torch.randn(x0.shape, device=x0.device, generator=generator)
        x = diffusion.q_sample(x0, t_noise, noise)
        x0 = ddim_loop(diffusion, x, steps, predict_eps, post_step, callback)
        outputs.append(x0)
    return outputs if return_all else x0
