"""PopArt-style value target normalizer preserving unnormalized critic predictions (R3)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn


class PopArtNormalizer:
    """Running EMA mean/std normalizer with exact PopArt weight/bias rescaling on linear critic."""

    def __init__(self, beta: float = 0.01, min_sigma: float = 1e-2) -> None:
        self.beta = float(beta)
        self.min_sigma = float(min_sigma)
        self.mu = 0.0
        self.nu = 1.0  # E[x^2]
        self.sigma = 1.0
        self.initialized = False

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mu) / self.sigma

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.sigma + self.mu

    @torch.no_grad()
    def update(self, targets: torch.Tensor, critic: nn.Linear | None = None) -> tuple[float, float]:
        flat = targets.detach().float().reshape(-1)
        if flat.numel() == 0:
            return self.mu, self.sigma
        batch_mu = float(flat.mean().item())
        batch_nu = float((flat * flat).mean().item())
        if not (math.isfinite(batch_mu) and math.isfinite(batch_nu)):
            return self.mu, self.sigma

        old_mu = self.mu
        old_sigma = self.sigma

        if not self.initialized:
            new_mu = batch_mu
            new_nu = max(batch_nu, new_mu * new_mu)
            self.initialized = True
        else:
            b = self.beta
            new_mu = (1.0 - b) * old_mu + b * batch_mu
            new_nu = (1.0 - b) * self.nu + b * batch_nu

        var = max(0.0, new_nu - new_mu * new_mu)
        new_sigma = max(self.min_sigma, math.sqrt(var))

        self.mu = new_mu
        self.nu = new_nu
        self.sigma = new_sigma

        if critic is not None:
            scale = old_sigma / new_sigma
            critic.weight.data.mul_(scale)
            if critic.bias is not None:
                critic.bias.data.copy_((old_sigma * critic.bias.data + old_mu - new_mu) / new_sigma)

        return self.mu, self.sigma

    def state_dict(self) -> dict[str, Any]:
        return {
            "mu": self.mu,
            "nu": self.nu,
            "sigma": self.sigma,
            "beta": self.beta,
            "min_sigma": self.min_sigma,
            "initialized": self.initialized,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.mu = float(state.get("mu", self.mu))
        self.nu = float(state.get("nu", self.nu))
        self.sigma = max(self.min_sigma, float(state.get("sigma", self.sigma)))
        self.beta = float(state.get("beta", self.beta))
        self.min_sigma = float(state.get("min_sigma", self.min_sigma))
        self.initialized = bool(state.get("initialized", False))
