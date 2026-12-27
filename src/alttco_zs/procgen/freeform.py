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
        use_spring = (
            tier >= 2
            and cur_r < h - 3
            and cur_r >= 10
            and bool(solid[cur_r, cur_x])
            and rng.random() < 0.16
        )
        if use_spring:
            special[cur_r - 1, cur_x] = TILE_SPRING
            step_up = int(rng.integers(6, 9))
            step_dx = int(rng.integers(-5, 6))
        else:
            step_up = int(rng.integers(3, 5))
            s_dir = 1 if rng.random() < 0.5 else -1
            step_mag = int(rng.integers(4, 7))
            cand_x = cur_x + s_dir * step_mag
            if cand_x < 6 or cand_x > w - 7:
                s_dir *= -1
            step_dx = s_dir * step_mag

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
            solid[nxt_r, max(1, nxt_x - 1) : min(w - 1, nxt_x + 2)] = True  # 3-tile solid anchor
        else:
            solid[nxt_r, c0 : c1 + 1] = True

        # Centered freezer strips (<=3 tiles) with >=2 safe solid tiles on both sides
        if tier >= 3 and solid[nxt_r, nxt_x] and (c1 - c0) >= 6 and rng.random() < 0.45 and nxt_r - 1 >= 1:
            lo, hi = max(2, c0 + 2), min(w - 3, c1 - 2)
            span = hi - lo + 1
            if span >= 1:
                use_len = min(span, 3)
                sc0 = lo + (span - use_len) // 2
                for fc in range(sc0, sc0 + use_len):
                    if bool(solid[nxt_r, fc]) and int(special[nxt_r - 1, fc]) == 0:
                        special[nxt_r - 1, fc] = TILE_FREEZER
        elif tier >= 2 and rng.random() < 0.22 and nxt_r - 1 >= 1 and solid[nxt_r, nxt_x]:
            special[nxt_r - 1, nxt_x] = TILE_FIREPLACE

        spine.append((nxt_r, nxt_x))
        cur_r = nxt_r
        cur_x = nxt_x

    # Offset solid exit platform horizontally by 5 so it never roofs over penultimate ledge
    exit_dir = 1 if cur_x < w // 2 else -1
    exit_x = int(max(5, min(w - 6, cur_x + exit_dir * 5)))
    solid[1, max(1, exit_x - 3) : min(w - 1, exit_x + 4)] = True

    # Add randomized distractor/recovery ledges & wide horizontal blocks well clear of spine headroom
    n_extra = int(rng.integers(4, 9))
    for _ in range(n_extra):
        er = int(rng.integers(3, h - 2))
        ex = int(rng.integers(5, w - 6))
        is_wide_block = tier >= 3 and rng.random() < 0.30
        eh = int(rng.integers(5, 8)) if is_wide_block else int(rng.integers(2, 5))
        # Avoid roofing over or blocking any spine node
        too_close = any(abs(sr - er) <= 4 and abs(sc - ex) <= eh + 4 for sr, sc in spine)
        if not too_close:
            c_lo, c_hi = max(1, ex - eh), min(w - 2, ex + eh)
            solid[er, c_lo : c_hi + 1] = True
            if tier >= 3 and rng.random() < 0.55 and er - 1 >= 1:
                for fc in range(max(2, c_lo + 1), min(w - 3, c_hi - 1) + 1):
                    if not solid[er - 1, fc] and int(special[er - 1, fc]) == 0:
                        special[er - 1, fc] = TILE_FREEZER

    # Guarantee 3-tile clear headroom above every spine point
    for sr, sc in spine:
        solid[max(0, sr - 3) : sr, max(1, sc - 1) : min(w - 1, sc + 2)] = False

    return Chunk(
        width_tiles=w,
        height_tiles=h,
        entry_x_range=(spine[0][1] - 4, spine[0][1] + 4),
        exit_x_range=(exit_x - 3, exit_x + 3),
        solid=solid,
        special=special,
        difficulty_tier=tier,
        archetype="freeform_constructive",
    )
