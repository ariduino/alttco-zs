"""Training-only domain randomization config (disabled for parity & eval)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DomainRandConfig:
    enabled: bool = False
    spawn_x_jitter: float = 2.0
    randomize_freeze_phase: bool = True
    frozen_start_prob: float = 0.10
    unfrozen_min_s: float = 1.0
    frozen_min_s: float = 1.0
    physics_jitter_pct: float = 0.01  # +/- 1% speed / jump / gravity per episode
