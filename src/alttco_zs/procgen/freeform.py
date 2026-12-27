"""Freeform constructive chunk generator (30% anti-overfitting mix)."""

from __future__ import annotations

import numpy as np

from ..sim.constants import TILE_CLOUD, TILE_FIREPLACE, TILE_FREEZER, TILE_SPRING, TILE_WATER
from .chunk import Chunk, DEFAULT_TOWER_WIDTH


def gen_freeform_chunk(
    rng: np.random.Generator,
    tier: int,
    entry_x: int,
    w: int = DEFAULT_TOWER_WIDTH,
) -> Chunk:
    """Build a randomized reachable waypoint spine with surrounding ledges & specials."""
    h = int(rng.integers(20, 32 if tier >= 3 else 26))
    solid = np.zeros((h, w), dtype=np.bool_)
    special = np.zeros((h, w), dtype=np.uint8)
    solid[:, 0] = True
    solid[:, w - 1] = True

    cur_x = int(max(6, min(w - 7, entry_x)))
    cur_r = h - 1
    solid[cur_r, max(1, cur_x - 4) : min(w - 1, cur_x + 5)] = True

    spine: list[tuple[int, int]] = [(cur_r, cur_x)]
    while cur_r > 4:
        use_spring = tier >= 2 and rng.random() < 0.16 and cur_r >= 10
        if use_spring:
            special[cur_r - 1, cur_x] = TILE_SPRING
            step_up = int(rng.integers(6, 9))
            step_dx = int(rng.integers(-5, 6))
        else:
            step_up = int(rng.integers(3, 6 if tier >= 3 else 5))
            step_dx = int(rng.integers(-6, 7))
            if abs(step_dx) < 2:
                step_dx = 3 if rng.random() < 0.5 else -3

        nxt_r = max(1, cur_r - step_up)
        nxt_x = int(max(5, min(w - 6, cur_x + step_dx)))
        # Sparse micro-ledges (2-5 tiles) or wider freezer-strip shelves on T3+
        if tier >= 3 and rng.random() < 0.40:
            half = int(rng.integers(1, 3))
        else:
            half = int(rng.integers(2, 6 if tier >= 3 else 5))
        c0, c1 = max(1, nxt_x - half), min(w - 2, nxt_x + half)

        if tier >= 2 and rng.random() < 0.25:
            special[nxt_r, c0 : c1 + 1] = TILE_CLOUD
        elif tier >= 2 and rng.random() < 0.20:
            special[nxt_r, c0 : c1 + 1] = TILE_WATER
            solid[nxt_r, nxt_x] = True  # safe anchor tile
        else:
            solid[nxt_r, c0 : c1 + 1] = True

        # Sprinkle official-style freezer strips on solid platforms + fireplace safe rooms
        if tier >= 3 and solid[nxt_r, nxt_x] and (c1 - c0) >= 4 and rng.random() < 0.45 and nxt_r - 1 >= 1:
            sc0, sc1 = max(2, c0 + 1), min(w - 3, c1 - 1)
            for fc in range(sc0, sc1 + 1):
                if int(special[nxt_r - 1, fc]) == 0:
                    special[nxt_r - 1, fc] = TILE_FREEZER
        elif tier >= 3 and rng.random() < 0.30 and nxt_r - 2 >= 1:
            fc = int(max(2, min(w - 3, nxt_x + int(rng.integers(-3, 4)))))
            special[nxt_r - 2, fc] = TILE_FREEZER
        elif tier >= 2 and rng.random() < 0.22 and nxt_r - 1 >= 1 and solid[nxt_r, nxt_x]:
            special[nxt_r - 1, nxt_x] = TILE_FIREPLACE

        spine.append((nxt_r, nxt_x))
        cur_r = nxt_r
        cur_x = nxt_x

    # Ensure solid exit platform at row 1
    solid[1, max(1, cur_x - 4) : min(w - 1, cur_x + 5)] = True

    # Add randomized distractor/recovery ledges & wide horizontal blocks away from spine headroom
    n_extra = int(rng.integers(4, 9))
    for _ in range(n_extra):
        er = int(rng.integers(3, h - 2))
        ex = int(rng.integers(5, w - 6))
        is_wide_block = tier >= 3 and rng.random() < 0.30
        eh = int(rng.integers(5, 8)) if is_wide_block else int(rng.integers(2, 5))
        # Avoid blocking any spine node's 2-tile headroom
        too_close = any(abs(sr - er) <= 2 and abs(sc - ex) <= eh + 1 for sr, sc in spine)
        if not too_close:
            c_lo, c_hi = max(1, ex - eh), min(w - 2, ex + eh)
            solid[er, c_lo : c_hi + 1] = True
            if tier >= 3 and rng.random() < 0.35 and er - 1 >= 1:
                for fc in range(max(2, c_lo + 1), min(w - 3, c_hi - 1) + 1):
                    if not solid[er - 1, fc] and int(special[er - 1, fc]) == 0:
                        special[er - 1, fc] = TILE_FREEZER

    # Guarantee 2-tile clear headroom above every spine point
    for sr, sc in spine:
        solid[max(0, sr - 2) : sr, max(1, sc - 1) : min(w - 1, sc + 2)] = False

    return Chunk(
        width_tiles=w,
        height_tiles=h,
        entry_x_range=(spine[0][1] - 4, spine[0][1] + 4),
        exit_x_range=(cur_x - 3, cur_x + 3),
        solid=solid,
        special=special,
        difficulty_tier=tier,
        archetype="freeform_constructive",
    )
