"""Top-level procedural tower generator (70% archetypes / 30% freeform) & val suite builder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..config import VAL_SUITE_PATH, ensure_dirs
from ..sim.level_batch import LevelSpec
from .archetypes import ARCHETYPE_FNS, allowed_archetypes_for_tier
from .chunk import Chunk, DEFAULT_TOWER_WIDTH, stack_chunks_to_level
from .freeform import gen_freeform_chunk
from .verifier import verify_chunk

TIER_TARGET_HEIGHTS = {
    1: 40,
    2: 80,
    3: 160,
    4: 320,
}


class ProceduralTowerGenerator:
    """Generates verified ALTTCO-style chunks and stacked finite towers."""

    def __init__(
        self,
        seed: int = 12345,
        width: int = DEFAULT_TOWER_WIDTH,
        archetype_prob: float = 0.70,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.width = width
        self.archetype_prob = archetype_prob

    def sample_chunk(
        self,
        tier: int,
        entry_x_range: tuple[int, int] | None = None,
        archetype: str | None = None,
        max_tries: int = 25,
    ) -> Chunk:
        if entry_x_range is None:
            ex = int(self.rng.integers(12, self.width - 12))
            entry_x_range = (ex - 4, ex + 4)
        entry_mid = (entry_x_range[0] + entry_x_range[1]) // 2
        entry_mid = max(8, min(self.width - 9, entry_mid))

        allowed = allowed_archetypes_for_tier(tier)
        for _ in range(max_tries):
            if archetype is not None:
                if archetype == "freeform_constructive":
                    ch = gen_freeform_chunk(self.rng, tier, entry_mid, self.width)
                else:
                    ch = ARCHETYPE_FNS[archetype](self.rng, tier, entry_mid, self.width)
            elif self.rng.random() < self.archetype_prob:
                name = str(self.rng.choice(allowed))
                ch = ARCHETYPE_FNS[name](self.rng, tier, entry_mid, self.width)
            else:
                ch = gen_freeform_chunk(self.rng, tier, entry_mid, self.width)

            ok, _info = verify_chunk(ch)
            if ok:
                return ch

        # Safe deterministic staircase fallback that always passes verify_chunk
        for _ in range(10):
            ch = ARCHETYPE_FNS["platform_climb"](self.rng, tier, entry_mid, self.width)
            ok, _info = verify_chunk(ch)
            if ok:
                return ch
        # Guaranteed minimal vertical staircase centered at entry_mid
        h = 20
        solid = np.zeros((h, self.width), dtype=np.bool_)
        solid[:, 0] = True
        solid[:, self.width - 1] = True
        special = np.zeros((h, self.width), dtype=np.uint8)
        cx = max(6, min(self.width - 7, entry_mid))
        for r in range(h - 1, 0, -3):
            solid[r, max(1, cx - 4) : min(self.width - 1, cx + 5)] = True
        solid[1, max(1, cx - 4) : min(self.width - 1, cx + 5)] = True
        return Chunk(
            width_tiles=self.width,
            height_tiles=h,
            entry_x_range=(cx - 4, cx + 4),
            exit_x_range=(cx - 4, cx + 4),
            solid=solid,
            special=special,
            difficulty_tier=tier,
            archetype="platform_climb",
        )

    def generate_tower(
        self,
        tier: int = 1,
        target_height_tiles: int | None = None,
        name: str | None = None,
    ) -> LevelSpec:
        target_h = target_height_tiles or TIER_TARGET_HEIGHTS.get(tier, 80)
        chunks: list[Chunk] = []
        acc_h = 0
        entry_range: tuple[int, int] | None = None
        while acc_h < target_h:
            ch = self.sample_chunk(tier=tier, entry_x_range=entry_range)
            chunks.append(ch)
            acc_h += ch.height_tiles
            entry_range = ch.exit_x_range
        return stack_chunks_to_level(chunks, tier=tier, infinite=False, name=name or f"tower_t{tier}")


def build_val_suite(
    out_path: Path = VAL_SUITE_PATH,
    seed: int = 999991,
    counts: dict[int, int] | None = None,
) -> list[LevelSpec]:
    """Freeze 50 unseen validation towers across Tiers 1-4 into data/val_suite.npz."""
    ensure_dirs()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tier_counts = counts or {1: 10, 2: 10, 3: 15, 4: 15}
    gen = ProceduralTowerGenerator(seed=seed)

    specs: list[LevelSpec] = []
    save_dict: dict[str, Any] = {}
    idx = 0
    for tier in sorted(tier_counts):
        for k in range(tier_counts[tier]):
            sp = gen.generate_tower(tier=tier, name=f"val_t{tier}_{k:02d}")
            specs.append(sp)
            save_dict[f"solid_{idx}"] = sp.solid.astype(np.bool_)
            save_dict[f"special_{idx}"] = sp.special.astype(np.uint8)
            save_dict[f"min_cx_{idx}"] = np.int32(sp.min_cx)
            save_dict[f"min_cy_{idx}"] = np.int32(sp.min_cy)
            save_dict[f"spawn_xy_{idx}"] = np.array(sp.spawn_xy, dtype=np.float32)
            save_dict[f"goal_rect_{idx}"] = np.array(sp.goal_rect, dtype=np.float32)
            save_dict[f"world_bounds_{idx}"] = np.array(sp.world_bounds, dtype=np.float32)
            save_dict[f"tier_{idx}"] = np.int32(sp.tier)
            save_dict[f"chunk_ys_{idx}"] = np.array(sp.chunk_ys, dtype=np.float32)
            save_dict[f"archetypes_{idx}"] = np.array(sp.archetypes, dtype="<U32")
            idx += 1

    save_dict["num_levels"] = np.int32(idx)
    np.savez_compressed(out_path, **save_dict)
    return specs


def load_val_suite(path: Path = VAL_SUITE_PATH) -> list[LevelSpec]:
    if not path.exists():
        return build_val_suite(path)
    specs: list[LevelSpec] = []
    with np.load(path, allow_pickle=False) as z:
        n = int(z["num_levels"])
        for i in range(n):
            specs.append(
                LevelSpec(
                    solid=z[f"solid_{i}"].astype(np.bool_),
                    special=z[f"special_{i}"].astype(np.uint8),
                    min_cx=int(z[f"min_cx_{i}"]),
                    min_cy=int(z[f"min_cy_{i}"]),
                    spawn_xy=(float(z[f"spawn_xy_{i}"][0]), float(z[f"spawn_xy_{i}"][1])),
                    goal_rect=tuple(float(v) for v in z[f"goal_rect_{i}"].tolist()),  # type: ignore[arg-type]
                    world_bounds=tuple(float(v) for v in z[f"world_bounds_{i}"].tolist()),  # type: ignore[arg-type]
                    tier=int(z[f"tier_{i}"]),
                    chunk_ys=[float(v) for v in z[f"chunk_ys_{i}"].tolist()],
                    archetypes=[str(s) for s in z[f"archetypes_{i}"].tolist()],
                    infinite=False,
                    name=f"val_{i:02d}_t{int(z[f'tier_{i}'])}",
                )
            )
    return specs


if __name__ == "__main__":
    suite = build_val_suite()
    print(f"Saved {len(suite)} validation towers to {VAL_SUITE_PATH}")
