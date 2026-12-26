"""8 parametric ALTTCO puzzle archetypes (70% of procedural chunks).

Every archetype places guaranteed-reachable stepping stones along an upward climb
from entry_x_range to exit_x_range, adds authentic ALTTCO puzzle mechanics, and
supports left/right horizontal mirroring.
"""

from __future__ import annotations

import numpy as np

from ..sim.constants import TILE_CLOUD, TILE_FIREPLACE, TILE_FREEZER, TILE_SPRING, TILE_WATER
from .chunk import Chunk, DEFAULT_TOWER_WIDTH

ARCHETYPE_NAMES = [
    "platform_climb",
    "shaft_climb",
    "cloud_puzzle",
    "water_bridge",
    "freezer_combo",
    "spring_vault",
    "fireplace_reset",
    "combo_room",
]


def _blank(h: int, w: int = DEFAULT_TOWER_WIDTH) -> tuple[np.ndarray, np.ndarray]:
    solid = np.zeros((h, w), dtype=np.bool_)
    solid[:, 0] = True
    solid[:, w - 1] = True
    special = np.zeros((h, w), dtype=np.uint8)
    return solid, special


def _ledge(solid: np.ndarray, r: int, c0: int, c1: int, thick: int = 1) -> None:
    h, w = solid.shape
    if 0 <= r < h:
        cc0 = max(1, min(w - 2, c0))
        cc1 = max(cc0, min(w - 2, c1))
        solid[r : min(h, r + thick), cc0 : cc1 + 1] = True


def _special_row(special: np.ndarray, r: int, c0: int, c1: int, tid: int) -> None:
    h, w = special.shape
    if 0 <= r < h:
        cc0 = max(1, min(w - 2, c0))
        cc1 = max(cc0, min(w - 2, c1))
        special[r, cc0 : cc1 + 1] = np.uint8(tid)


def _clear_box(solid: np.ndarray, special: np.ndarray, r0: int, r1: int, c0: int, c1: int) -> None:
    h, w = solid.shape
    rr0, rr1 = max(0, r0), min(h - 1, r1)
    cc0, cc1 = max(1, c0), min(w - 2, c1)
    if rr1 >= rr0 and cc1 >= cc0:
        solid[rr0 : rr1 + 1, cc0 : cc1 + 1] = False
        special[rr0 : rr1 + 1, cc0 : cc1 + 1] = 0


def _clamp_x(c: int, half: int = 3, w: int = DEFAULT_TOWER_WIDTH) -> int:
    return max(2 + half, min(w - 3 - half, c))


def _apply_mirror_preserving_entry(fn, rng: np.random.Generator, tier: int, entry_x: int, w: int) -> Chunk:
    """Flip BEFORE generating so after mirror_horizontal() the entry seam stays aligned with entry_x."""
    do_mirror = bool(rng.random() < 0.5)
    work_entry = (w - 1 - entry_x) if do_mirror else entry_x
    ch = fn(rng, tier, work_entry, w)
    return ch.mirror_horizontal() if do_mirror else ch


def _gen_platform_climb_raw(
    rng: np.random.Generator,
    tier: int,
    entry_x: int,
    w: int = DEFAULT_TOWER_WIDTH,
) -> Chunk:
    h = int(rng.integers(20, 28))
    solid, special = _blank(h, w)
    cur_x_start = _clamp_x(entry_x, 4, w)
    cur_x = cur_x_start
    cur_r = h - 1
    _ledge(solid, cur_r, cur_x - 4, cur_x + 4)
    direction = int(rng.choice([-1, 1]))

    while cur_r > 4:
        step_up = int(rng.integers(3, 5))  # <= 4 tiles (guaranteed normal jump)
        step_dx = int(rng.integers(4, 7)) * direction
        nxt_r = max(1, cur_r - step_up)
        nxt_x = cur_x + step_dx
        if nxt_x < 7 or nxt_x > w - 8:
            direction *= -1
            nxt_x = cur_x + int(rng.integers(4, 7)) * direction
        nxt_x = _clamp_x(nxt_x, 3, w)
        half = int(rng.integers(2, 5))
        _ledge(solid, nxt_r, nxt_x - half, nxt_x + half)
        # Optional distractor / recovery side ledge (keep reachable from floor or skip if floating dead pocket)
        if rng.random() < 0.45:
            alt_x = _clamp_x(w - 1 - nxt_x, 3, w)
            _ledge(solid, min(h - 2, nxt_r + 1), alt_x - 3, alt_x + 3)
        cur_r = nxt_r
        cur_x = nxt_x
        if rng.random() < 0.35:
            direction *= -1

    # Also give a clean exit ledge within 4 rows of the last placed platform
    _ledge(solid, 1, cur_x - 4, cur_x + 4)
    if cur_r > 5:
        _ledge(solid, max(2, cur_r - 3), cur_x - 3, cur_x + 3)
    return Chunk(w, h, (cur_x_start - 4, cur_x_start + 4), (cur_x - 3, cur_x + 3), solid, special, tier, "platform_climb")


def gen_platform_climb(
    rng: np.random.Generator,
    tier: int,
    entry_x: int,
    w: int = DEFAULT_TOWER_WIDTH,
) -> Chunk:
    return _apply_mirror_preserving_entry(_gen_platform_climb_raw, rng, tier, entry_x, w)


def _gen_shaft_climb_raw(
    rng: np.random.Generator,
    tier: int,
    entry_x: int,
    w: int = DEFAULT_TOWER_WIDTH,
) -> Chunk:
    h = int(rng.integers(22, 30))
    solid, special = _blank(h, w)
    cx = _clamp_x(entry_x, 8, w)
    # Vertical shaft walls with openings at bottom & top (width <= 16 so jumps stay <= 6 tiles)
    shaft_half = int(rng.integers(5, 8))
    left_wall = max(1, cx - shaft_half)
    right_wall = min(w - 2, cx + shaft_half)

    solid[2 : h - 3, left_wall] = True
    solid[2 : h - 3, right_wall] = True
    _ledge(solid, h - 1, left_wall, right_wall)

    cur_r = h - 4
    side = int(rng.choice([-1, 1]))
    while cur_r > 3:
        if side < 0:
            _ledge(solid, cur_r, left_wall + 1, min(right_wall - 2, left_wall + 5))
        else:
            _ledge(solid, cur_r, max(left_wall + 2, right_wall - 5), right_wall - 1)
        cur_r -= int(rng.integers(3, 5))
        side *= -1

    _ledge(solid, 1, cx - 4, cx + 4)
    _clear_box(solid, special, 0, 0, cx - 5, cx + 5)
    _ledge(solid, 1, cx - 4, cx + 4)
    return Chunk(w, h, (cx - 4, cx + 4), (cx - 4, cx + 4), solid, special, tier, "shaft_climb")


def gen_shaft_climb(
    rng: np.random.Generator,
    tier: int,
    entry_x: int,
    w: int = DEFAULT_TOWER_WIDTH,
) -> Chunk:
    return _apply_mirror_preserving_entry(_gen_shaft_climb_raw, rng, tier, entry_x, w)


def _gen_cloud_puzzle_raw(
    rng: np.random.Generator,
    tier: int,
    entry_x: int,
    w: int = DEFAULT_TOWER_WIDTH,
) -> Chunk:
    h = int(rng.integers(22, 28))
    solid, special = _blank(h, w)
    cur_x = _clamp_x(entry_x, 5, w)
    _ledge(solid, h - 1, cur_x - 5, cur_x + 5)

    # Horizontal cloud bridge midway + optional vertical cloud barrier with freezer nearby
    mid_r = h - 5
    span = int(rng.integers(7, 13))
    dir_ = 1 if cur_x < w // 2 else -1
    c0 = min(cur_x, _clamp_x(cur_x + dir_ * span, 3, w))
    c1 = max(cur_x, _clamp_x(cur_x + dir_ * span, 3, w))
    _special_row(special, mid_r, c0, c1, TILE_CLOUD)
    _ledge(solid, mid_r, c1 + 1, c1 + 4)
    _ledge(solid, mid_r, c0 - 4, c0 - 1)

    # Recovery floor below clouds
    _ledge(solid, h - 2, max(1, c0 - 3), min(w - 2, c1 + 3))

    end_x = c1 + 2 if dir_ > 0 else c0 - 2
    end_x = _clamp_x(end_x, 4, w)
    cur_r = mid_r
    while cur_r > 4:
        nxt_r = max(1, cur_r - int(rng.integers(3, 5)))
        step_dx = int(rng.integers(4, 7)) * (-dir_ if rng.random() < 0.4 else dir_)
        nxt_x = _clamp_x(end_x + step_dx, 4, w)
        if rng.random() < 0.55:
            _special_row(special, nxt_r, nxt_x - 3, nxt_x + 3, TILE_CLOUD)
        else:
            _ledge(solid, nxt_r, nxt_x - 3, nxt_x + 3)
        end_x = nxt_x
        cur_r = nxt_r

    if tier >= 3:
        # Add a freezer block slightly offset so player learns to avoid or leverage it
        special[max(2, mid_r - 2), _clamp_x(c0 + (c1 - c0) // 2, 3, w)] = TILE_FREEZER

    _ledge(solid, 1, end_x - 4, end_x + 4)
    return Chunk(w, h, (cur_x - 4, cur_x + 4), (end_x - 3, end_x + 3), solid, special, tier, "cloud_puzzle")


def gen_cloud_puzzle(
    rng: np.random.Generator,
    tier: int,
    entry_x: int,
    w: int = DEFAULT_TOWER_WIDTH,
) -> Chunk:
    return _apply_mirror_preserving_entry(_gen_cloud_puzzle_raw, rng, tier, entry_x, w)


def _gen_water_bridge_raw(
    rng: np.random.Generator,
    tier: int,
    entry_x: int,
    w: int = DEFAULT_TOWER_WIDTH,
) -> Chunk:
    h = int(rng.integers(22, 28))
    solid, special = _blank(h, w)
    cur_x = _clamp_x(entry_x, 5, w)
    dir_ = 1 if cur_x < w // 2 else -1

    # Start ledge with safety recovery floor underneath
    _ledge(solid, h - 1, 2, w - 3)
    # Build water stepping-stone bridge + guaranteed solid alternate ledges nearby
    r_base = h - 5
    span = int(rng.integers(8, 14))
    tx = _clamp_x(cur_x + dir_ * span, 4, w)
    c0, c1 = min(cur_x, tx), max(cur_x, tx)
    _special_row(special, r_base, c0, c1, TILE_WATER)
    # Landing ledge on far side
    far_x = _clamp_x(tx + dir_ * 3, 4, w)
    _ledge(solid, r_base, far_x - 3, far_x + 3)
    # Launch ledge on entry side
    _ledge(solid, r_base, cur_x - 3, cur_x + 3)
    # Freezer block right before bridge so player can freeze water deliberately
    fz_x = _clamp_x(cur_x + dir_ * 2, 3, w)
    special[r_base - 1, fz_x] = TILE_FREEZER

    # Climb to top from far side
    cur_r = r_base
    cur_x2 = far_x
    while cur_r > 4:
        nxt_r = max(1, cur_r - int(rng.integers(3, 5)))
        nxt_x = _clamp_x(cur_x2 + (-dir_) * int(rng.integers(4, 7)), 4, w)
        if rng.random() < 0.4:
            _special_row(special, nxt_r, nxt_x - 3, nxt_x + 3, TILE_WATER)
            _ledge(solid, nxt_r, nxt_x - 1, nxt_x + 1)
        else:
            _ledge(solid, nxt_r, nxt_x - 3, nxt_x + 3)
        cur_r = nxt_r
        cur_x2 = nxt_x
        dir_ *= -1

    _ledge(solid, 1, cur_x2 - 4, cur_x2 + 4)
    return Chunk(w, h, (cur_x - 4, cur_x + 4), (cur_x2 - 3, cur_x2 + 3), solid, special, tier, "water_bridge")


def gen_water_bridge(
    rng: np.random.Generator,
    tier: int,
    entry_x: int,
    w: int = DEFAULT_TOWER_WIDTH,
) -> Chunk:
    return _apply_mirror_preserving_entry(_gen_water_bridge_raw, rng, tier, entry_x, w)


def _gen_freezer_combo_raw(
    rng: np.random.Generator,
    tier: int,
    entry_x: int,
    w: int = DEFAULT_TOWER_WIDTH,
) -> Chunk:
    h = int(rng.integers(24, 32))
    solid, special = _blank(h, w)
    cur_x_start = _clamp_x(entry_x, 5, w)
    cur_x = cur_x_start
    _ledge(solid, h - 1, cur_x - 5, cur_x + 5)

    # Lower climb starting from ACTUAL entry floor (cur_r = h - 1 so first jump is <= 4 tiles!)
    cur_r = h - 1
    dir_ = 1 if cur_x < w // 2 else -1
    steps = 0
    while cur_r > 6:
        nxt_r = max(2, cur_r - int(rng.integers(3, 5)))
        nxt_x = _clamp_x(cur_x + dir_ * int(rng.integers(4, 7)), 5, w)
        _ledge(solid, nxt_r, nxt_x - 4, nxt_x + 4)
        # Freezer block floating above/beside platform (classic ALTTCO feel)
        fz_c = _clamp_x(nxt_x + int(rng.integers(-3, 4)), 3, w)
        if nxt_r - 2 >= 1:
            special[nxt_r - 2, fz_c] = TILE_FREEZER
        # Every other step place a vertical cloud nub or water side extension
        if steps % 2 == 1 and nxt_r - 3 >= 1:
            special[nxt_r - 1, _clamp_x(nxt_x + dir_ * 3, 2, w)] = TILE_CLOUD
            special[nxt_r - 2, _clamp_x(nxt_x + dir_ * 3, 2, w)] = TILE_CLOUD
        else:
            _special_row(special, nxt_r, nxt_x - 6, nxt_x - 5, TILE_WATER)
        cur_r = nxt_r
        cur_x = nxt_x
        steps += 1
        if rng.random() < 0.45:
            dir_ *= -1

    _ledge(solid, 1, cur_x - 4, cur_x + 4)
    return Chunk(w, h, (cur_x_start - 4, cur_x_start + 4), (cur_x - 3, cur_x + 3), solid, special, tier, "freezer_combo")


def gen_freezer_combo(
    rng: np.random.Generator,
    tier: int,
    entry_x: int,
    w: int = DEFAULT_TOWER_WIDTH,
) -> Chunk:
    return _apply_mirror_preserving_entry(_gen_freezer_combo_raw, rng, tier, entry_x, w)


def _gen_spring_vault_raw(
    rng: np.random.Generator,
    tier: int,
    entry_x: int,
    w: int = DEFAULT_TOWER_WIDTH,
) -> Chunk:
    h = int(rng.integers(24, 30))
    solid, special = _blank(h, w)
    cur_x = _clamp_x(entry_x, 5, w)
    _ledge(solid, h - 1, cur_x - 6, cur_x + 6)

    # First spring on entry platform launching 6-7 tiles up (offset laterally so arc clears platform underside)
    sp1_x = _clamp_x(cur_x + int(rng.integers(-2, 3)), 5, w)
    special[h - 2, sp1_x] = TILE_SPRING
    mid_r = max(9, h - int(rng.integers(6, 8)))
    dir_ = 1 if sp1_x < w // 2 else -1
    mid_x = _clamp_x(sp1_x + dir_ * int(rng.integers(5, 8)), 5, w)
    _ledge(solid, mid_r, mid_x - 3, mid_x + 3)

    # Backup stepping stone in case player misses spring
    b_x = _clamp_x(sp1_x - dir_ * 5, 3, w)
    _ledge(solid, h - 5, b_x - 3, b_x + 3)

    # Chained second spring launching laterally clear of top platform
    sp2_x = _clamp_x(mid_x + dir_ * 1, 5, w)
    special[mid_r - 1, sp2_x] = TILE_SPRING
    top_r = max(3, mid_r - int(rng.integers(6, 8)))
    end_x = _clamp_x(sp2_x - dir_ * int(rng.integers(5, 8)), 5, w)
    _ledge(solid, top_r, end_x - 3, end_x + 3)

    # Finish to top exit row with alternating zig-zag stepping stones
    cur_r = top_r
    cur_cx = end_x
    zig = -dir_
    while cur_r > 4:
        nxt_r = max(1, cur_r - int(rng.integers(3, 5)))
        nxt_x = _clamp_x(cur_cx + zig * int(rng.integers(4, 7)), 4, w)
        _ledge(solid, nxt_r, nxt_x - 3, nxt_x + 3)
        cur_r = nxt_r
        cur_cx = nxt_x
        zig *= -1
    _ledge(solid, 1, cur_cx - 4, cur_cx + 4)
    return Chunk(w, h, (cur_x - 4, cur_x + 4), (cur_cx - 3, cur_cx + 3), solid, special, tier, "spring_vault")


def gen_spring_vault(
    rng: np.random.Generator,
    tier: int,
    entry_x: int,
    w: int = DEFAULT_TOWER_WIDTH,
) -> Chunk:
    return _apply_mirror_preserving_entry(_gen_spring_vault_raw, rng, tier, entry_x, w)


def _gen_fireplace_reset_raw(
    rng: np.random.Generator,
    tier: int,
    entry_x: int,
    w: int = DEFAULT_TOWER_WIDTH,
) -> Chunk:
    h = int(rng.integers(20, 26))
    solid, special = _blank(h, w)
    cur_x_start = _clamp_x(entry_x, 6, w)
    cur_x = cur_x_start
    _ledge(solid, h - 1, cur_x - 6, cur_x + 6)
    # Fireplace safe haven at bottom platform
    special[h - 2, cur_x] = TILE_FIREPLACE

    # Start climb from ACTUAL entry floor (cur_r = h - 1 so first jump is <= 4 tiles!)
    cur_r = h - 1
    dir_ = int(rng.choice([-1, 1]))
    while cur_r > 4:
        nxt_r = max(1, cur_r - int(rng.integers(3, 5)))
        nxt_x = _clamp_x(cur_x + dir_ * int(rng.integers(4, 7)), 4, w)
        if rng.random() < 0.4:
            _special_row(special, nxt_r, nxt_x - 3, nxt_x + 3, TILE_CLOUD)
        else:
            _ledge(solid, nxt_r, nxt_x - 4, nxt_x + 4)
        cur_r = nxt_r
        cur_x = nxt_x
        if rng.random() < 0.4:
            dir_ *= -1

    # Top safe ledge with optional second fireplace on high tiers
    _ledge(solid, 1, cur_x - 4, cur_x + 4)
    if tier >= 3 and rng.random() < 0.4:
        special[0, cur_x] = TILE_FIREPLACE
    return Chunk(w, h, (cur_x_start - 4, cur_x_start + 4), (cur_x - 3, cur_x + 3), solid, special, tier, "fireplace_reset")


def gen_fireplace_reset(
    rng: np.random.Generator,
    tier: int,
    entry_x: int,
    w: int = DEFAULT_TOWER_WIDTH,
) -> Chunk:
    return _apply_mirror_preserving_entry(_gen_fireplace_reset_raw, rng, tier, entry_x, w)


def _gen_combo_room_raw(
    rng: np.random.Generator,
    tier: int,
    entry_x: int,
    w: int = DEFAULT_TOWER_WIDTH,
) -> Chunk:
    h = int(rng.integers(28, 36))
    solid, special = _blank(h, w)
    cur_x_start = _clamp_x(entry_x, 6, w)
    cur_x = cur_x_start
    _ledge(solid, h - 1, cur_x - 6, cur_x + 6)
    special[h - 2, _clamp_x(cur_x - 2, 3, w)] = TILE_FIREPLACE

    # Segment 1: stepping stones + freezer/water
    dir_ = 1 if cur_x < w // 2 else -1
    r1 = h - 5
    x1 = _clamp_x(cur_x + dir_ * 7, 5, w)
    _special_row(special, r1, min(cur_x, x1), max(cur_x, x1), TILE_WATER)
    _ledge(solid, r1, x1 - 4, x1 + 4)
    special[r1 - 1, _clamp_x(cur_x + dir_ * 2, 3, w)] = TILE_FREEZER

    # Segment 2: spring vault upward (offset landing platform so arc clears underside cleanly)
    special[r1 - 1, x1] = TILE_SPRING
    r2 = max(10, r1 - 7)
    x2 = _clamp_x(x1 - dir_ * 6, 5, w)
    _ledge(solid, r2, x2 - 3, x2 + 3)
    # Backup solid step safely offset between r1 and r2
    bs_x = _clamp_x(x1 + dir_ * 5, 4, w)
    _ledge(solid, (r1 + r2) // 2, bs_x - 3, bs_x + 3)

    # Segment 3: cloud/platform finish
    cur_r = r2
    cx = x2
    while cur_r > 4:
        nxt_r = max(1, cur_r - int(rng.integers(3, 5)))
        nxt_x = _clamp_x(cx + dir_ * int(rng.integers(4, 7)), 4, w)
        if rng.random() < 0.5:
            _special_row(special, nxt_r, nxt_x - 3, nxt_x + 3, TILE_CLOUD)
        else:
            _ledge(solid, nxt_r, nxt_x - 3, nxt_x + 3)
        if rng.random() < 0.4 and nxt_r - 2 >= 1:
            special[nxt_r - 2, nxt_x] = TILE_FREEZER
        cur_r = nxt_r
        cx = nxt_x
        dir_ *= -1

    _ledge(solid, 1, cx - 4, cx + 4)
    return Chunk(w, h, (cur_x_start - 4, cur_x_start + 4), (cx - 3, cx + 3), solid, special, tier, "combo_room")


def gen_combo_room(
    rng: np.random.Generator,
    tier: int,
    entry_x: int,
    w: int = DEFAULT_TOWER_WIDTH,
) -> Chunk:
    return _apply_mirror_preserving_entry(_gen_combo_room_raw, rng, tier, entry_x, w)


ARCHETYPE_FNS = {
    "platform_climb": gen_platform_climb,
    "shaft_climb": gen_shaft_climb,
    "cloud_puzzle": gen_cloud_puzzle,
    "water_bridge": gen_water_bridge,
    "freezer_combo": gen_freezer_combo,
    "spring_vault": gen_spring_vault,
    "fireplace_reset": gen_fireplace_reset,
    "combo_room": gen_combo_room,
}


def allowed_archetypes_for_tier(tier: int) -> list[str]:
    if tier <= 1:
        return ["platform_climb", "shaft_climb"]
    if tier == 2:
        return ["platform_climb", "shaft_climb", "spring_vault", "fireplace_reset", "cloud_puzzle", "water_bridge"]
    return list(ARCHETYPE_NAMES)
