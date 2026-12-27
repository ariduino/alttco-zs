"""Automatic progressive curriculum (Tiers 1->4) & completion-first -> speed ramp."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np


class CurriculumController:
    """Tracks rolling unseen win rates per tier and controls difficulty & speed incentives."""

    def __init__(
        self,
        start_tier: int = 1,
        max_tier: int = 4,
        window: int = 200,
        advance_threshold: float = 0.80,
        required_consecutive_evals: int = 2,
        speed_ramp_step: float = 0.10,
        speed_pause_threshold: float = 0.70,
        seed: int = 0,
        mode: str = "gated",
        mid_tower_tiers: tuple[int, ...] = (1, 2, 3, 4),
        full_tower_prob: float = 0.15,
    ) -> None:
        self.frontier_tier = int(max(1, min(max_tier, start_tier)))
        self.max_tier = int(max_tier)
        self.window = int(window)
        self.advance_threshold = float(advance_threshold)
        self.required_consecutive_evals = int(required_consecutive_evals)
        self.speed_ramp_step = float(speed_ramp_step)
        self.speed_pause_threshold = float(speed_pause_threshold)
        self.mode = str(mode)
        self.mid_tower_tiers = tuple(max(1, min(max_tier, int(t))) for t in mid_tower_tiers) or (1, 2, 3, 4)
        self.full_tower_prob = float(max(0.0, min(1.0, full_tower_prob)))

        self.consecutive_hits = 0
        self.speed_ramp = 0.0  # 0.0 = pure completion-first, 1.0 = full speed incentive
        self.tier_speed_ramps: dict[int, float] = {t: 0.0 for t in range(1, max_tier + 1)}
        self._outcomes: dict[int, deque[int]] = {t: deque(maxlen=window) for t in range(1, max_tier + 1)}
        self._rng = np.random.default_rng(seed)

    def record_episode(self, tier: int, completed: bool) -> None:
        t = max(1, min(self.max_tier, int(tier)))
        self._outcomes[t].append(1 if completed else 0)

    def win_rate(self, tier: int) -> float:
        buf = self._outcomes.get(tier)
        if not buf:
            return 0.0
        return float(sum(buf) / len(buf))

    def all_win_rates(self) -> dict[int, float]:
        return {t: self.win_rate(t) for t in range(1, self.max_tier + 1)}

    def sample_tier(self) -> int:
        """Sample next training tier according to curriculum mode (gated / mid_tower / uniform)."""
        if self.mode == "mid_tower":
            return int(self._rng.choice(self.mid_tower_tiers))
        if self.mode == "uniform":
            return int(self._rng.integers(1, self.max_tier + 1))
        if self.frontier_tier <= 1:
            return 1
        if self._rng.random() < 0.70:
            return self.frontier_tier
        return int(self._rng.integers(1, self.frontier_tier))

    def active_tiers(self) -> list[int]:
        """Return ordered active tiers prioritized for async tower pre-generation."""
        if self.mode == "mid_tower":
            return list(self.mid_tower_tiers)
        if self.mode == "uniform":
            return list(range(1, self.max_tier + 1))
        return [self.frontier_tier] + list(range(1, self.frontier_tier))

    def step_eval(self, val_tier_win_rates: dict[int, float] | None = None) -> dict[str, Any]:
        """Called at each eval interval to potentially advance tier or ramp speed incentives."""
        frontier_wr = self.win_rate(self.frontier_tier)
        if val_tier_win_rates and self.frontier_tier in val_tier_win_rates:
            # Combine train-fresh and held-out val win rates conservatively
            if len(self._outcomes[self.frontier_tier]) >= 20:
                frontier_wr = 0.5 * frontier_wr + 0.5 * float(val_tier_win_rates[self.frontier_tier])
            else:
                frontier_wr = float(val_tier_win_rates[self.frontier_tier])

        advanced = False
        if self.frontier_tier < self.max_tier:
            if frontier_wr >= self.advance_threshold and len(self._outcomes[self.frontier_tier]) >= min(50, self.window // 4):
                self.consecutive_hits += 1
                if self.consecutive_hits >= self.required_consecutive_evals:
                    self.frontier_tier += 1
                    self.consecutive_hits = 0
                    advanced = True
            else:
                self.consecutive_hits = 0
        else:
            # Phase B: Speed Ramp once frontier Tier 4 win rate stays strong
            if frontier_wr >= self.advance_threshold:
                self.speed_ramp = min(1.0, self.speed_ramp + self.speed_ramp_step)
            elif frontier_wr < self.speed_pause_threshold:
                self.speed_ramp = max(0.0, self.speed_ramp - self.speed_ramp_step)

        # Per-tier speed curriculum (C5, §4.5): ramp speed independently once a tier is reliable
        for t in range(1, self.max_tier + 1):
            t_wr: float | None = None
            has_val = bool(val_tier_win_rates and t in val_tier_win_rates)
            has_tr = len(self._outcomes[t]) >= 20
            if has_val and has_tr:
                t_wr = 0.5 * self.win_rate(t) + 0.5 * float(val_tier_win_rates[t])  # type: ignore[index]
            elif has_val:
                t_wr = float(val_tier_win_rates[t])  # type: ignore[index]
            elif has_tr:
                t_wr = self.win_rate(t)
            if t_wr is not None:
                if t_wr >= self.advance_threshold:
                    self.tier_speed_ramps[t] = min(1.0, self.tier_speed_ramps[t] + self.speed_ramp_step)
                elif t_wr < self.speed_pause_threshold:
                    self.tier_speed_ramps[t] = max(0.0, self.tier_speed_ramps[t] - self.speed_ramp_step)

        return {
            "frontier_tier": self.frontier_tier,
            "frontier_wr": frontier_wr,
            "advanced": advanced,
            "speed_ramp": self.speed_ramp,
            "tier_speed_ramps": dict(self.tier_speed_ramps),
            "consecutive_hits": self.consecutive_hits,
        }

    def horizon_scale_for_tier(self, tier: int) -> float:
        """Shrink per-tier timeout budget smoothly (1.0x -> 0.55x) as that tier's speed ramp climbs."""
        sr = max(0.0, min(1.0, float(self.tier_speed_ramps.get(int(tier), 0.0))))
        return 1.0 - 0.45 * sr

    def time_penalty_for_tier(self, tier: int) -> float:
        sr = max(self.speed_ramp, float(self.tier_speed_ramps.get(int(tier), 0.0)))
        return -0.002 - 0.010 * sr

    def summit_bonus_par(self, elapsed_steps: int, par_steps: float, tier: int) -> float:
        sr = max(self.speed_ramp, float(self.tier_speed_ramps.get(int(tier), 0.0)))
        base = 20.0
        if sr <= 0.0 or elapsed_steps <= 0:
            return base
        ratio = max(0.0, min(2.0, float(par_steps) / max(1.0, float(elapsed_steps))))
        return base + sr * 15.0 * ratio

    def time_penalty_per_step(self) -> float:
        # Phase A: -0.002 -> Phase B (full speed ramp): -0.012
        return -0.002 - 0.010 * self.speed_ramp

    def summit_bonus(self, elapsed_steps: int, par_steps: float) -> float:
        base = 20.0
        if self.speed_ramp <= 0.0 or elapsed_steps <= 0:
            return base
        ratio = max(0.0, min(2.0, par_steps / float(elapsed_steps)))
        return base + self.speed_ramp * 15.0 * ratio

    def state_dict(self) -> dict[str, Any]:
        return {
            "frontier_tier": self.frontier_tier,
            "max_tier": self.max_tier,
            "window": self.window,
            "advance_threshold": self.advance_threshold,
            "required_consecutive_evals": self.required_consecutive_evals,
            "speed_ramp_step": self.speed_ramp_step,
            "speed_pause_threshold": self.speed_pause_threshold,
            "consecutive_hits": self.consecutive_hits,
            "speed_ramp": self.speed_ramp,
            "tier_speed_ramps": {str(t): v for t, v in self.tier_speed_ramps.items()},
            "mode": self.mode,
            "mid_tower_tiers": list(self.mid_tower_tiers),
            "full_tower_prob": self.full_tower_prob,
            "outcomes": {str(t): list(buf) for t, buf in self._outcomes.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.frontier_tier = int(state.get("frontier_tier", self.frontier_tier))
        self.consecutive_hits = int(state.get("consecutive_hits", 0))
        self.speed_ramp = float(state.get("speed_ramp", 0.0))
        tsr = state.get("tier_speed_ramps", {})
        if isinstance(tsr, dict):
            for t in range(1, self.max_tier + 1):
                if str(t) in tsr:
                    self.tier_speed_ramps[t] = float(tsr[str(t)])
                elif t in tsr:
                    self.tier_speed_ramps[t] = float(tsr[t])
        if "mode" in state:
            self.mode = str(state["mode"])
        if "mid_tower_tiers" in state and state["mid_tower_tiers"]:
            self.mid_tower_tiers = tuple(max(1, min(self.max_tier, int(t))) for t in state["mid_tower_tiers"])
        if "full_tower_prob" in state:
            self.full_tower_prob = float(max(0.0, min(1.0, float(state["full_tower_prob"]))))
        outcomes = state.get("outcomes", {})
        for t in range(1, self.max_tier + 1):
            vals = outcomes.get(str(t), outcomes.get(t, []))
            self._outcomes[t] = deque(vals, maxlen=self.window)
