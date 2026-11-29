"""Linear beta schedule, forward noising q(x_t | x_0), and the training loss (with condition dropout).

DDPM notation (paper Eqs. 1-3), with alpha_bar_t = prod_{s<=t} (1 - beta_s):

    forward:  x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) eps,     eps ~ N(0, I)
    loss:     || eps - eps_theta(x_t, t[, c]) ||^2
    Tweedie:  x0_hat = (x_t - sqrt(1 - alpha_bar_t) eps_theta) / sqrt(alpha_bar_t)

Timesteps are 0-based (t = 0 .. T-1), as in the authors' code: t = 0 is the first, least noisy step.
"""
from __future__ import annotations

from typing import Callable, Optional

import torch


class Diffusion:
    def __init__(self, num_steps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02, device="cpu"):
        self.num_steps = num_steps
        betas = torch.linspace(beta_start, beta_end, num_steps, dtype=torch.float64)
        self.betas = betas.float().to(device)
        self.alpha_bar = torch.cumprod(1.0 - betas, dim=0).float().to(device)

    def alpha_bar_at(self, t) -> torch.Tensor:
        """alpha_bar for integer timestep(s) t, with alpha_bar(-1) = 1 (the clean data).

        An int gives a scalar tensor, a (B,) tensor gives shape (B, 1, 1, 1) to broadcast over images.
        """
        t = torch.as_tensor(t, device=self.alpha_bar.device).long()
        a = torch.where(t >= 0, self.alpha_bar[t.clamp(min=0)], torch.ones((), device=t.device))
        return a.reshape(-1, 1, 1, 1) if a.dim() else a

    def q_sample(self, x0: torch.Tensor, t, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Sample x_t ~ q(x_t | x_0); t is an int or a (B,) tensor."""
        noise = torch.randn_like(x0) if noise is None else noise
        a = self.alpha_bar_at(t)
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def predict_x0(self, xt: torch.Tensor, t, eps: torch.Tensor) -> torch.Tensor:
        """Tweedie / DDIM estimate of the clean field from x_t and the predicted noise."""
        a = self.alpha_bar_at(t)
        return (xt - (1 - a).sqrt() * eps) / a.sqrt()

    def training_loss(self, model, x0: torch.Tensor,
                      condition_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
                      p_uncond: float = 0.1) -> torch.Tensor:
        """Noise-prediction loss for a batch of clean (normalized) windows x0.

        condition_fn(x_t) -> c turns on physics conditioning (paper Eq. 6): the model sees the
        residual gradient of the NOISY sample x_t. With probability p_uncond the whole batch is
        trained without the condition (as in the authors' code), which is what makes classifier-free
        guidance possible at sampling time.

        As in the authors' code the squared error is summed over channels and pixels and averaged
        over the batch, so the loss scale (and therefore the learning rate) matches theirs.
        """
        t = torch.randint(0, self.num_steps, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        if condition_fn is not None and torch.rand(()).item() >= p_uncond:
            eps = model(xt, t.float(), condition_fn(xt))
        else:
            eps = model(xt, t.float())
        return (noise - eps).pow(2).sum(dim=(1, 2, 3)).mean()
