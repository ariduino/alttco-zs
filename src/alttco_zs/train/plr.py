"""Prioritized Level Replay (PLR / ACCEL-style UED) buffer scored by regret / positive value loss."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..sim.level_batch import LevelSpec


@dataclass
class _PLREntry:
    spec: LevelSpec
    score: float
    last_played_update: int
    play_count: int = 1


class PrioritizedLevelReplay:
    """Bounded replay buffer mixing rank-prioritized regret scores with staleness."""

    def __init__(
        self,
        capacity: int = 512,
        replay_prob: float = 0.50,
        staleness_coef: float = 0.30,
        temperature: float = 0.50,
        min_buffer_size: int = 16,
        seed: int = 0,
    ) -> None:
        self.capacity = max(1, int(capacity))
        self.replay_prob = float(max(0.0, min(1.0, replay_prob)))
        self.staleness_coef = float(max(0.0, min(1.0, staleness_coef)))
        self.temperature = max(1e-3, float(temperature))
        self.min_buffer_size = max(1, int(min_buffer_size))
        self._rng = np.random.default_rng(seed)
        self._entries: dict[int, _PLREntry] = {}
        self._next_id = 0
        self._replays = 0

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, level_id: int | None) -> bool:
        return level_id is not None and int(level_id) in self._entries

    def add(self, spec: LevelSpec, score: float, current_update: int) -> int:
        s = max(0.0, float(score))
        if len(self._entries) >= self.capacity:
            # Evict the lowest-scoring entry
            worst_id = min(self._entries, key=lambda k: self._entries[k].score)
            if s < self._entries[worst_id].score and self._entries[worst_id].play_count >= 1:
                # Still allow replacement occasionally via small staleness protection
                del self._entries[worst_id]
            else:
                del self._entries[worst_id]
        lid = self._next_id
        self._next_id += 1
        self._entries[lid] = _PLREntry(spec=spec, score=s, last_played_update=int(current_update), play_count=1)
        return lid

    def update_score(self, level_id: int, score: float, current_update: int) -> None:
        entry = self._entries.get(int(level_id))
        if entry is None:
            return
        s = max(0.0, float(score))
        entry.score = 0.5 * entry.score + 0.5 * s
        entry.last_played_update = int(current_update)

    def should_replay(self) -> bool:
        return len(self._entries) >= self.min_buffer_size and float(self._rng.random()) < self.replay_prob

    def sample(self, current_update: int) -> tuple[int, LevelSpec]:
        if not self._entries:
            raise RuntimeError("Cannot sample from empty PrioritizedLevelReplay buffer")
        ids = list(self._entries.keys())
        n = len(ids)

        # Rank-prioritized score distribution P_S(i) proportional to rank(i)^(-1/T)
        order = sorted(range(n), key=lambda i: self._entries[ids[i]].score, reverse=True)
        ranks = np.empty(n, dtype=np.float64)
        for rank_idx, pos in enumerate(order, start=1):
            ranks[pos] = float(rank_idx)
        w_score = ranks ** (-1.0 / self.temperature)
        p_score = w_score / w_score.sum()

        # Staleness distribution P_C(i) proportional to (current_update - last_played)
        staleness = np.array(
            [max(0.0, float(current_update - self._entries[ids[i]].last_played_update)) for i in range(n)],
            dtype=np.float64,
        )
        st_sum = float(staleness.sum())
        p_stale = (staleness / st_sum) if st_sum > 0.0 else np.full(n, 1.0 / n, dtype=np.float64)

        probs = (1.0 - self.staleness_coef) * p_score + self.staleness_coef * p_stale
        probs = probs / probs.sum()
        pick = int(self._rng.choice(n, p=probs))
        lid = ids[pick]
        entry = self._entries[lid]
        entry.play_count += 1
        entry.last_played_update = int(current_update)
        self._replays += 1
        return lid, entry.spec

    def stats(self) -> dict[str, Any]:
        if not self._entries:
            return {"size": 0, "mean_score": 0.0, "max_score": 0.0, "replays": self._replays}
        scores = [e.score for e in self._entries.values()]
        return {
            "size": len(scores),
            "mean_score": round(float(np.mean(scores)), 4),
            "max_score": round(float(np.max(scores)), 4),
            "replays": self._replays,
        }
