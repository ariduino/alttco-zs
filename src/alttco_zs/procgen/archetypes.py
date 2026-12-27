"""8 parametric ALTTCO puzzle archetypes (70% of procedural chunks).

Data-hygiene note: Only aggregate statistics from ALTTCO/scenes/level.tscn
(playable width ~66 tiles, special-tile densities per 100 rows: freezer ~43.6,
cloud ~34.6, water ~24.2, fireplace ~3.6, spring ~2.7, and ledge-width /
vertical-gap histograms) guide generator parameters — never layouts.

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


def _freezer_strip(
    special: np.ndarray,
    solid: np.ndarray,
    r: int,
    c0: int,
    c1: int,
    leave_margin: int = 2,
    max_len: int = 3,
) -> None:
    """Place a centered freezer_block strip (<= max_len) with safe solid margins on both ends."""
    h, w = special.shape
    fr = r - 1
    if fr < 1 or r >= h:
        return
    if (c1 - c0) < 2 * leave_margin:
        return
    lo = max(1, c0 + leave_margin)
    hi = min(w - 2, c1 - leave_margin)
    if hi < lo:
        return
    span = hi - lo + 1
    use_len = min(span, max(1, int(max_len)))
    start = lo + (span - use_len) // 2
    for c in range(start, start + use_len):
        if bool(solid[r, c]) and not bool(solid[fr, c]) and int(special[fr, c]) == 0:
            special[fr, c] = TILE_FREEZER


def _micro_ledge(solid: np.ndarray, r: int, cx: int, width: int = 3) -> tuple[int, int]:
    """Place a sparse floating micro-ledge (2-5 tiles wide) centered near cx."""
    lw = max(2, min(5, int(width)))
    c0 = max(1, cx - lw // 2)
    c1 = min(solid.shape[1] - 2, c0 + lw - 1)
    _ledge(solid, r, c0, c1)
    return c0, c1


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
        step_up = int(rng.integers(3, 5))  # 3-4 tiles (always cleanly jumpable)
        step_dx = int(rng.integers(5, 8)) * direction
        nxt_r = max(2, cur_r - step_up)
        nxt_x = cur_x + step_dx
        if nxt_x < 7 or nxt_x > w - 8:
            direction *= -1
            nxt_x = cur_x + int(rng.integers(5, 8)) * direction
        nxt_x = _clamp_x(nxt_x, 3, w)
        if tier >= 3 and rng.random() < 0.55:
            lw = int(rng.integers(2, 6))  # sparse 2-5 tile micro-ledge
            c0, c1 = _micro_ledge(solid, nxt_r, nxt_x, lw)
        else:
            half = int(rng.integers(4, 6)) if tier >= 3 else int(rng.integers(3, 6))
            c0, c1 = max(1, nxt_x - half), min(w - 2, nxt_x + half)
            _ledge(solid, nxt_r, c0, c1)
            if tier >= 3 and rng.random() < 0.45:
                _freezer_strip(special, solid, nxt_r, c0, c1, leave_margin=2, max_len=3)
        # Optional fireplace safe haven on T3+ climb
        if tier >= 3 and rng.random() < 0.16 and nxt_r - 1 >= 1 and bool(solid[nxt_r, nxt_x]) and int(special[nxt_r - 1, nxt_x]) == 0:
            special[nxt_r - 1, nxt_x] = TILE_FIREPLACE
        # Optional distractor / wide block-around obstacle on T3+ (far off climb spine)
        if tier >= 3 and rng.random() < 0.40 and nxt_r > 4:
            bx = _clamp_x(w - 1 - nxt_x, 6, w)
            if abs(bx - nxt_x) >= 12:
                _ledge(solid, min(h - 3, nxt_r + 1), bx - 5, bx + 5, thick=2)
                _freezer_strip(special, solid, min(h - 3, nxt_r + 1), bx - 5, bx + 5, leave_margin=2, max_len=3)
        elif rng.random() < 0.45:
            alt_x = _clamp_x(w - 1 - nxt_x, 3, w)
            if abs(alt_x - nxt_x) >= 12:
                _ledge(solid, min(h - 2, nxt_r + 1), alt_x - 3, alt_x + 3)
        cur_r = nxt_r
        cur_x = nxt_x
        if rng.random() < 0.35:
            direction *= -1

    # Step up smoothly to exit ledge, offset horizontally by 5 so it never roofs over penultimate ledge
    if cur_r > 4:
        step_x = _clamp_x(cur_x - direction * 5, 4, w)
        _ledge(solid, max(2, cur_r - 3), step_x - 3, step_x + 3)
        cur_x = step_x
    exit_dir = direction if (cur_x + direction * 5 >= 5 and cur_x + direction * 5 <= w - 6) else -direction
    exit_x = _clamp_x(cur_x + exit_dir * 5, 4, w)
    _ledge(solid, 1, exit_x - 3, exit_x + 3)
    return Chunk(w, h, (cur_x_start - 4, cur_x_start + 4), (exit_x - 3, exit_x + 3), solid, special, tier, "platform_climb")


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

    solid[4 : h - 3, left_wall] = True
    solid[4 : h - 3, right_wall] = True
    _ledge(solid, h - 1, left_wall, right_wall)
    if tier >= 3 and h >= 6 and rng.random() < 0.50:
        special[h - 2, cx] = TILE_FIREPLACE

    cur_r = h - 4
    side = int(rng.choice([-1, 1]))
    last_side = side
    while cur_r > 3:
        if side < 0:
            _ledge(solid, cur_r, left_wall + 1, min(right_wall - 2, left_wall + 5))
        else:
            _ledge(solid, cur_r, max(left_wall + 2, right_wall - 5), right_wall - 1)
        last_side = side
        cur_r -= int(rng.integers(3, 5))
        side *= -1

    # Place exit ledge offset outside/opposite top interior ledge so player exits cleanly onto r=1
    exit_x = _clamp_x(cx + (5 if last_side < 0 else -5), 4, w)
    _clear_box(solid, special, 0, 0, max(1, left_wall - 2), min(w - 2, right_wall + 2))
    _ledge(solid, 1, exit_x - 3, exit_x + 3)
    return Chunk(w, h, (cx - 4, cx + 4), (exit_x - 3, exit_x + 3), solid, special, tier, "shaft_climb")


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
    # Fireplace safe room before delicate cloud bridge (tier >= 2)
    if tier >= 2 and h >= 6:
        special[h - 2, _clamp_x(cur_x - (1 if cur_x > w // 2 else -1) * 2, 2, w)] = TILE_FIREPLACE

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
        nxt_r = max(2, cur_r - int(rng.integers(3, 5)))
        step_dir = -dir_ if rng.random() < 0.4 else dir_
        nxt_x = end_x + step_dir * int(rng.integers(5, 8))
        if nxt_x < 7 or nxt_x > w - 8:
            step_dir *= -1
            nxt_x = end_x + step_dir * int(rng.integers(5, 8))
        nxt_x = _clamp_x(nxt_x, 4, w)
        if rng.random() < 0.65:
            _special_row(special, nxt_r, nxt_x - 3, nxt_x + 3, TILE_CLOUD)
        else:
            c0, c1 = max(1, nxt_x - 5), min(w - 2, nxt_x + 5)
            _ledge(solid, nxt_r, c0, c1)
            if tier >= 3:
                _freezer_strip(special, solid, nxt_r, c0, c1, leave_margin=2, max_len=3)
        end_x = nxt_x
        cur_r = nxt_r

    if tier >= 3:
        # Side solid freezer shelf well clear of the climb spine
        sx = _clamp_x(w - 1 - end_x, 6, w)
        if abs(sx - end_x) >= 12:
            sr = max(4, mid_r - 2)
            _ledge(solid, sr, sx - 5, sx + 5)
            _freezer_strip(special, solid, sr, sx - 5, sx + 5, leave_margin=2, max_len=3)

    exit_dir = dir_ if (end_x + dir_ * 5 >= 5 and end_x + dir_ * 5 <= w - 6) else -dir_
    exit_x = _clamp_x(end_x + exit_dir * 5, 4, w)
    _ledge(solid, 1, exit_x - 3, exit_x + 3)
    return Chunk(w, h, (cur_x - 4, cur_x + 4), (exit_x - 3, exit_x + 3), solid, special, tier, "cloud_puzzle")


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

    # Build water stepping-stone bridge + focused entry/recovery floor (never a full-width wall!)
    r_base = h - 5
    span = int(rng.integers(10, 16))
    tx = _clamp_x(cur_x + dir_ * span, 4, w)
    c0, c1 = min(cur_x, tx), max(cur_x, tx)
    _ledge(solid, h - 1, max(1, c0 - 5), min(w - 2, c1 + 5))
    if tier >= 2:
        special[h - 2, _clamp_x(cur_x - dir_ * 3, 2, w)] = TILE_FIREPLACE
    _special_row(special, r_base, c0, c1, TILE_WATER)
    # Solid 3-tile anchor stepping stones every 5 tiles across the water bridge
    for ac in range(c0 + 2, c1 - 1, 5):
        _ledge(solid, r_base, ac - 1, ac + 1)
    # Landing ledge on far side
    far_x = _clamp_x(tx + dir_ * 3, 4, w)
    _ledge(solid, r_base, far_x - 4, far_x + 4)
    # Launch ledge on entry side
    _ledge(solid, r_base, cur_x - 3, cur_x + 3)
    # Freezer block placed on entry floor (offset away from launch edge)
    fz_x = _clamp_x(cur_x + dir_ * 4, 4, w)
    if tier >= 3:
        _freezer_strip(special, solid, h - 1, max(2, fz_x - 3), min(w - 3, fz_x + 3), leave_margin=1, max_len=3)
    else:
        special[h - 2, fz_x] = TILE_FREEZER

    # Climb to top from far side
    cur_r = r_base
    cur_x2 = far_x
    while cur_r > 4:
        nxt_r = max(2, cur_r - int(rng.integers(3, 5)))
        step_dir = -dir_
        nxt_x = cur_x2 + step_dir * int(rng.integers(5, 8))
        if nxt_x < 7 or nxt_x > w - 8:
            step_dir *= -1
            nxt_x = cur_x2 + step_dir * int(rng.integers(5, 8))
        nxt_x = _clamp_x(nxt_x, 4, w)
        if rng.random() < 0.50:
            _special_row(special, nxt_r, nxt_x - 4, nxt_x + 4, TILE_WATER)
            _ledge(solid, nxt_r, nxt_x - 1, nxt_x + 1)
        else:
            c0_l, c1_l = max(1, nxt_x - 5), min(w - 2, nxt_x + 5)
            _ledge(solid, nxt_r, c0_l, c1_l)
            if tier >= 3:
                _freezer_strip(special, solid, nxt_r, c0_l, c1_l, leave_margin=2, max_len=3)
        cur_r = nxt_r
        cur_x2 = nxt_x
        dir_ *= -1

    exit_dir = -dir_ if (cur_x2 - dir_ * 5 >= 5 and cur_x2 - dir_ * 5 <= w - 6) else dir_
    exit_x = _clamp_x(cur_x2 + exit_dir * 5, 4, w)
    _ledge(solid, 1, exit_x - 3, exit_x + 3)
    return Chunk(w, h, (cur_x - 4, cur_x + 4), (exit_x - 3, exit_x + 3), solid, special, tier, "water_bridge")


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
    # Fireplace safe haven before freezer gauntlet (tier >= 2)
    if tier >= 2 and h >= 6 and rng.random() < 0.65:
        special[h - 2, _clamp_x(cur_x - 2, 2, w)] = TILE_FIREPLACE

    # Lower climb starting from ACTUAL entry floor (cur_r = h - 1 so first jump is <= 4 tiles!)
    cur_r = h - 1
    dir_ = 1 if cur_x < w // 2 else -1
    steps = 0
    while cur_r > 4:
        nxt_r = max(2, cur_r - int(rng.integers(3, 5)))
        nxt_x = cur_x + dir_ * int(rng.integers(5, 8))
        if nxt_x < 8 or nxt_x > w - 9:
            dir_ *= -1
            nxt_x = cur_x + dir_ * int(rng.integers(5, 8))
        nxt_x = _clamp_x(nxt_x, 6, w)
        half = 5
        c0, c1 = max(1, nxt_x - half), min(w - 2, nxt_x + half)
        _ledge(solid, nxt_r, c0, c1)
        # Signature official-style freezer strip centered with 3+ safe solid tiles on both ends
        if steps % 2 == 0 or rng.random() < 0.65:
            _freezer_strip(special, solid, nxt_r, c0, c1, leave_margin=3, max_len=3)
        # Occasional decorative freezer-topped shelf on opposite side (>=12 cols clear of spine)
        if tier >= 3 and rng.random() < 0.50 and 4 < nxt_r < h - 3:
            sx = _clamp_x(w - 1 - nxt_x, 6, w)
            if abs(sx - nxt_x) >= 12:
                _ledge(solid, nxt_r, sx - 5, sx + 5)
                _freezer_strip(special, solid, nxt_r, sx - 5, sx + 5, leave_margin=2, max_len=3)
        # Every other step place water side extensions on both ends (non-solid only)
        if steps % 2 == 0:
            for wc in range(max(1, nxt_x - half - 4), max(1, nxt_x - half)):
                if not bool(solid[nxt_r, wc]):
                    special[nxt_r, wc] = TILE_WATER
            for wc in range(min(w - 1, nxt_x + half + 1), min(w - 1, nxt_x + half + 5)):
                if not bool(solid[nxt_r, wc]):
                    special[nxt_r, wc] = TILE_WATER
        cur_r = nxt_r
        cur_x = nxt_x
        steps += 1
        if rng.random() < 0.45:
            dir_ *= -1

    exit_dir = dir_ if (cur_x + dir_ * 5 >= 5 and cur_x + dir_ * 5 <= w - 6) else -dir_
    exit_x = _clamp_x(cur_x + exit_dir * 5, 4, w)
    _ledge(solid, 1, exit_x - 3, exit_x + 3)
    return Chunk(w, h, (cur_x_start - 4, cur_x_start + 4), (exit_x - 3, exit_x + 3), solid, special, tier, "freezer_combo")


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

    # Backup stepping stone at h-4 so player can always climb up without relying on spring at seam
    b_x = _clamp_x(sp1_x - dir_ * 5, 4, w)
    _ledge(solid, h - 4, b_x - 3, b_x + 3)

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
        nxt_r = max(2, cur_r - int(rng.integers(3, 5)))
        nxt_x = _clamp_x(cur_cx + zig * int(rng.integers(4, 7)), 4, w)
        _ledge(solid, nxt_r, nxt_x - 3, nxt_x + 3)
        cur_r = nxt_r
        cur_cx = nxt_x
        zig *= -1
    exit_dir = zig if (cur_cx + zig * 5 >= 5 and cur_cx + zig * 5 <= w - 6) else -zig
    exit_x = _clamp_x(cur_cx + exit_dir * 5, 4, w)
    _ledge(solid, 1, exit_x - 3, exit_x + 3)
    return Chunk(w, h, (cur_x - 4, cur_x + 4), (exit_x - 3, exit_x + 3), solid, special, tier, "spring_vault")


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
        nxt_r = max(2, cur_r - int(rng.integers(3, 5)))
        nxt_x = _clamp_x(cur_x + dir_ * int(rng.integers(4, 7)), 4, w)
        if rng.random() < 0.4:
            _special_row(special, nxt_r, nxt_x - 3, nxt_x + 3, TILE_CLOUD)
        else:
            _ledge(solid, nxt_r, nxt_x - 4, nxt_x + 4)
        cur_r = nxt_r
        cur_x = nxt_x
        if rng.random() < 0.4:
            dir_ *= -1

    # Top safe ledge offset horizontally by 5 so it never roofs over penultimate ledge
    exit_dir = dir_ if (cur_x + dir_ * 5 >= 5 and cur_x + dir_ * 5 <= w - 6) else -dir_
    exit_x = _clamp_x(cur_x + exit_dir * 5, 4, w)
    _ledge(solid, 1, exit_x - 3, exit_x + 3)
    if tier >= 3 and rng.random() < 0.4:
        special[0, exit_x] = TILE_FIREPLACE
    return Chunk(w, h, (cur_x_start - 4, cur_x_start + 4), (exit_x - 3, exit_x + 3), solid, special, tier, "fireplace_reset")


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

    # Segment 1: stepping stones + freezer/water (3-tile solid anchor mid-bridge)
    dir_ = 1 if cur_x < w // 2 else -1
    r1 = h - 5
    x1 = _clamp_x(cur_x + dir_ * 7, 5, w)
    _special_row(special, r1, min(cur_x, x1), max(cur_x, x1), TILE_WATER)
    mid_w = (cur_x + x1) // 2
    _ledge(solid, r1, mid_w - 1, mid_w + 1)
    _ledge(solid, r1, x1 - 4, x1 + 4)
    special[h - 2, _clamp_x(cur_x + dir_ * 3, 3, w)] = TILE_FREEZER

    # Segment 2: spring vault upward (offset landing platform so arc clears underside cleanly)
    special[r1 - 1, x1] = TILE_SPRING
    r2 = max(10, r1 - 7)
    x2 = _clamp_x(x1 - dir_ * 6, 5, w)
    _ledge(solid, r2, x2 - 3, x2 + 3)
    # Backup solid step safely offset between r1 and r2
    bs_x = _clamp_x(x1 + dir_ * 5, 4, w)
    _ledge(solid, (r1 + r2) // 2, bs_x - 3, bs_x + 3)

    # Segment 3: cloud/platform finish with centered freezer strips + side freezer shelves
    cur_r = r2
    cx = x2
    while cur_r > 4:
        nxt_r = max(2, cur_r - int(rng.integers(3, 5)))
        nxt_x = cx + dir_ * int(rng.integers(5, 8))
        if nxt_x < 8 or nxt_x > w - 9:
            dir_ *= -1
            nxt_x = cx + dir_ * int(rng.integers(5, 8))
        nxt_x = _clamp_x(nxt_x, 5, w)
        if rng.random() < 0.45:
            _special_row(special, nxt_r, nxt_x - 4, nxt_x + 4, TILE_CLOUD)
        else:
            c0, c1 = max(1, nxt_x - 5), min(w - 2, nxt_x + 5)
            _ledge(solid, nxt_r, c0, c1)
            if rng.random() < 0.70:
                _freezer_strip(special, solid, nxt_r, c0, c1, leave_margin=2, max_len=3)
        if rng.random() < 0.45 and 4 < nxt_r < h - 4:
            sx = _clamp_x(w - 1 - nxt_x, 6, w)
            if abs(sx - nxt_x) >= 12:
                _ledge(solid, nxt_r, sx - 5, sx + 5)
                _freezer_strip(special, solid, nxt_r, sx - 5, sx + 5, leave_margin=2, max_len=3)
        cur_r = nxt_r
        cx = nxt_x
        dir_ *= -1

    exit_dir = dir_ if (cx + dir_ * 5 >= 5 and cx + dir_ * 5 <= w - 6) else -dir_
    exit_x = _clamp_x(cx + exit_dir * 5, 4, w)
    _ledge(solid, 1, exit_x - 3, exit_x + 3)
    return Chunk(w, h, (cur_x_start - 4, cur_x_start + 4), (exit_x - 3, exit_x + 3), solid, special, tier, "combo_room")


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
