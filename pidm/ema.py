"""Exponential moving average (EMA) of model weights, with a warm-up so short runs do not keep the random init.

    shadow <- mu_t * shadow + (1 - mu_t) * param,     mu_t = min(mu, (1 + t) / (10 + t))

The authors use a fixed mu = 0.9999 with no warm-up: the EMA weights then remember the random
initialization for ~10^4 steps, so a short training run (like our 5000-step 64x64 run in original/)
samples pure noise from its EMA weights. The warm-up (as in TensorFlow's ExponentialMovingAverage
with num_updates) makes mu small at the start and approach mu after a few thousand steps.

The shadow is a plain {name: tensor} dict over the trainable parameters, the same format as the
authors' EMAHelper.state_dict(), so checkpoints stay interchangeable.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn


class EMA:
    def __init__(self, model: nn.Module, mu: float = 0.9999, warmup: bool = True):
        self.mu, self.warmup, self.num_updates = mu, warmup, 0
        self.shadow = {k: p.detach().clone() for k, p in model.named_parameters() if p.requires_grad}

    def decay(self) -> float:
        if not self.warmup:
            return self.mu
        return min(self.mu, (1 + self.num_updates) / (10 + self.num_updates))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        mu = self.decay()
        for k, p in model.named_parameters():
            if k in self.shadow:
                self.shadow[k].mul_(mu).add_(p.detach(), alpha=1 - mu)
        self.num_updates += 1

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        """Overwrite the model's parameters with the EMA weights."""
        for k, p in model.named_parameters():
            if k in self.shadow:
                p.copy_(self.shadow[k])

    def averaged_model(self, model: nn.Module) -> nn.Module:
        """A copy of the model carrying the EMA weights (the original model is left untouched)."""
        m = copy.deepcopy(model)
        self.copy_to(m)
        return m.eval()

    def state_dict(self) -> dict:
        return {"shadow": self.shadow, "num_updates": self.num_updates, "mu": self.mu}

    def load_state_dict(self, state: dict) -> None:
        if "shadow" not in state:          # an authors' EMAHelper state: the plain {name: tensor} dict
            state = {"shadow": state, "num_updates": 10 ** 9, "mu": self.mu}
        self.shadow = {k: v.clone() for k, v in state["shadow"].items()}
        self.num_updates, self.mu = state["num_updates"], state["mu"]
