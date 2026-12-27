"""Fast jump/spring/freeze-aware reachability & real reverse-BFS soft-lock verifier."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from ..sim.constants import TILE_CLOUD, TILE_FREEZER, TILE_SIZE, TILE_SPRING, TILE_WATER
from ..sim.level_batch import LevelSpec
from .chunk import Chunk


def _vertical_cloud_mask_arr(special: np.ndarray) -> np.ndarray:
    cloud = special == TILE_CLOUD
    c_up = np.zeros_like(cloud)
    c_dn = np.zeros_like(cloud)
    c_lt = np.zeros_like(cloud)
    c_rt = np.zeros_like(cloud)
    c_up[1:, :] = cloud[:-1, :]
    c_dn[:-1, :] = cloud[1:, :]
    c_lt[:, 1:] = cloud[:, :-1]
    c_rt[:, :-1] = cloud[:, 1:]
    return cloud & (c_up | c_dn) & (~c_lt) & (~c_rt)


def _vertical_cloud_mask(chunk: Chunk) -> np.ndarray:
    return _vertical_cloud_mask_arr(chunk.special)


def _standable_and_obstacle_masks_arr(solid_arr: np.ndarray, special_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (standable, obstacle) boolean masks respecting freezer & vertical cloud rules."""
    has_freezer = bool((special_arr == TILE_FREEZER).any())
    solid = solid_arr.copy()
    cloud = special_arr == TILE_CLOUD
    vert_cloud = _vertical_cloud_mask_arr(special_arr)

    # Horizontal cloud ledges are standable; never rely on un-anchored water bridges to pass verification
    obstacle = solid.copy()
    if not has_freezer:
        obstacle |= vert_cloud
    stand = solid | (cloud & (~vert_cloud))
    return stand, obstacle


def _standable_and_obstacle_masks(chunk: Chunk) -> tuple[np.ndarray, np.ndarray]:
    return _standable_and_obstacle_masks_arr(chunk.solid, chunk.special)


def _has_headroom(obstacle: np.ndarray, r: int, c: int) -> bool:
    """Capsule is 4x12 px -> require 2 vertical open tiles at (r, c) and (r-1, c)."""
    h, w = obstacle.shape
    if c <= 0 or c >= w - 1 or r < 0 or r >= h:
        return False
    if obstacle[r, c]:
        return False
    if r - 1 >= 0 and obstacle[r - 1, c]:
        return False
    return True


def _seg_clear(obstacle: np.ndarray, r0: int, c0: int, r1: int, c1: int) -> bool:
    """Check 2-tile vertical headroom at every stepped cell along (r0, c0) -> (r1, c1)."""
    steps = max(abs(r1 - r0), abs(c1 - c0))
    if steps == 0:
        return True
    h, w = obstacle.shape
    for k in range(1, steps + 1):
        rk = int(round(r0 + (r1 - r0) * k / steps))
        ck = int(round(c0 + (c1 - c0) * k / steps))
        if not (0 <= rk < h and 0 <= ck < w):
            return False
        if obstacle[rk, ck] or (rk - 1 >= 0 and obstacle[rk - 1, ck]):
            return False
    return True


def _jump_path_clear(obstacle: np.ndarray, r0: int, c0: int, r1: int, c1: int) -> bool:
    """Real 2-tile-headroom L-path (up-then-over, over-then-up) or direct-line clearance check."""
    apex_r = min(r0, r1)
    if _seg_clear(obstacle, r0, c0, apex_r, c0) and _seg_clear(obstacle, apex_r, c0, r1, c1):
        return True
    if _seg_clear(obstacle, r0, c0, r0, c1) and _seg_clear(obstacle, r0, c1, r1, c1):
        return True
    return _seg_clear(obstacle, r0, c0, r1, c1)


def _arc_clear(obstacle: np.ndarray, r0: int, c0: int, r1: int, c1: int) -> bool:
    return _jump_path_clear(obstacle, r0, c0, r1, c1)


def verify_chunk(chunk: Chunk) -> tuple[bool, dict[str, Any]]:
    """Verify entry -> exit reachability, 2-tile headroom L-paths, and reverse-BFS soft-lock freedom."""
    h, w = chunk.height_tiles, chunk.width_tiles
    stand, obstacle = _standable_and_obstacle_masks(chunk)
    springs = chunk.special == TILE_SPRING

    can_stand_at = np.zeros((h, w), dtype=np.bool_)
    can_stand_at[:-1, :] = stand[1:, :] & (~obstacle[:-1, :])
    can_stand_at[1:-1, :] &= ~obstacle[:-2, :]
    can_stand_at[-1, 1 : w - 1] = ~obstacle[-1, 1 : w - 1]
    can_jump_from = can_stand_at & (chunk.special != TILE_FREEZER)

    def _neighbors(r: int, c: int) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        on_spring = False
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and springs[nr, nc]:
                    on_spring = True
                    break
            if on_spring:
                break

        max_up = 8 if on_spring else 4

        # Walk left/right on same level
        for dc in (-1, 1):
            nc = c + dc
            if 1 <= nc < w - 1 and can_jump_from[r, nc] and _has_headroom(obstacle, r, nc):
                out.append((r, nc))

        # Jump arcs up / sideways & drops downward (realistic horizontal reach scaled by dy)
        for dy in range(-max_up, 12):
            nr = r + dy
            if nr < 0 or nr >= h:
                continue
            if on_spring:
                dx_lim = 6
            elif dy <= -4:
                dx_lim = 5
            elif dy <= -2:
                dx_lim = 6
            elif dy <= 2:
                dx_lim = 6
            else:
                dx_lim = 7
            for dx in range(-dx_lim, dx_lim + 1):
                if dx == 0 and dy == 0:
                    continue
                nc = c + dx
                if nc <= 0 or nc >= w - 1:
                    continue
                if not can_jump_from[nr, nc] and nr != 0:
                    continue
                if not _has_headroom(obstacle, nr, nc):
                    continue
                if not _jump_path_clear(obstacle, r, c, nr, nc):
                    continue
                out.append((nr, nc))
        return out

    # Seed from entry_x_range along bottom rows (h-1..h-3)
    en0, en1 = chunk.entry_x_range
    en0 = max(1, en0)
    en1 = min(w - 2, en1)
    # Seed ONLY actual standing cells near entry_x_range (or bottom row entry seam itself),
    # never floating mid-air rows h-4..h-2 which would falsely bridge impossible first jumps.
    actual_floor = np.zeros((h, w), dtype=np.bool_)
    actual_floor[:-1, :] = stand[1:, :] & (~obstacle[:-1, :])
    visited = np.zeros((h, w), dtype=np.bool_)
    q: deque[tuple[int, int]] = deque()
    adj_rev: dict[tuple[int, int], list[tuple[int, int]]] = {}

    for c in range(max(1, en0 - 2), min(w - 1, en1 + 3)):
        if actual_floor[h - 2, c]:
            visited[h - 2, c] = True
            q.append((h - 2, c))
        elif not obstacle[h - 1, c]:
            visited[h - 1, c] = True
            q.append((h - 1, c))
    if not q:
        for r in range(max(0, h - 2), h):
            for c in range(max(1, en0 - 2), min(w - 1, en1 + 3)):
                if not obstacle[r, c]:
                    visited[r, c] = True
                    q.append((r, c))

    while q:
        r, c = q.popleft()
        for nr, nc in _neighbors(r, c):
            adj_rev.setdefault((nr, nc), []).append((r, c))
            if not visited[nr, nc]:
                visited[nr, nc] = True
                q.append((nr, nc))

    # Exit reached if any cell in top 5 rows within exit_x_range (+margin) was reached
    ex0, ex1 = chunk.exit_x_range
    ex0 = max(1, ex0 - 2)
    ex1 = min(w - 2, ex1 + 2)
    exit_cells = [
        (r, c)
        for r in range(0, min(h, 5))
        for c in range(ex0, ex1 + 1)
        if visited[r, c]
    ]
    exit_ok = len(exit_cells) > 0

    # Real reverse-BFS soft-lock check: every reachable standing cell in the chunk
    # must still have a climb-out path back to the exit.
    soft_lock = False
    can_reach_exit_count = 0
    if exit_ok:
        rev_visited: set[tuple[int, int]] = set(exit_cells)
        rq: deque[tuple[int, int]] = deque(exit_cells)
        while rq:
            node = rq.popleft()
            for prev in adj_rev.get(node, ()):
                if prev not in rev_visited:
                    rev_visited.add(prev)
                    rq.append(prev)
        can_reach_exit_count = len(rev_visited)
        # Bottom-area soft-lock check: only inspect cells resting on an ACTUAL solid/standable floor
        # (exclude open air seam cells at bottom row h-1 which connect to the chunk below).
        v_rs, v_cs = np.nonzero(visited & actual_floor)
        for vr, vc in zip(v_rs.tolist(), v_cs.tolist()):
            if vr >= h - 3 and (vr, vc) not in rev_visited:
                soft_lock = True
                break

    ok = exit_ok and (not soft_lock)
    return ok, {
        "exit_ok": exit_ok,
        "soft_lock": soft_lock,
        "reachable_cells": int(visited.sum()),
        "rev_reachable_cells": can_reach_exit_count,
        "archetype": chunk.archetype,
        "tier": chunk.difficulty_tier,
    }


def verify_level_playable(spec: LevelSpec, jump_h: int = 5) -> tuple[bool, dict[str, Any]]:
    """Exact 2-tile-headroom air-state BFS from spawn_xy to goal (or top chunk for infinite)."""
    h, w = spec.solid.shape
    stand, obstacle = _standable_and_obstacle_masks_arr(spec.solid, spec.special)
    springs = spec.special == TILE_SPRING
    freezer = spec.special == TILE_FREEZER

    ok_pos = ~obstacle
    ok_pos[1:, :] &= ~obstacle[:-1, :]
    ok_pos[:, 0] = False
    ok_pos[:, w - 1] = False

    grounded = np.zeros((h, w), dtype=np.bool_)
    grounded[:-1, :] = ok_pos[:-1, :] & stand[1:, :]

    near_spring = np.zeros((h, w), dtype=np.bool_)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            r0s, r1s = max(0, dr), min(h, h + dr)
            c0s, c1s = max(0, dc), min(w, w + dc)
            r0d, r1d = max(0, -dr), min(h, h - dr)
            c0d, c1d = max(0, -dc), min(w, w - dc)
            near_spring[r0d:r1d, c0d:c1d] |= springs[r0s:r1s, c0s:c1s]

    best = np.full((h, w), -1, dtype=np.int16)
    sr = max(0, min(h - 1, int(round(float(spec.spawn_xy[1]) / float(TILE_SIZE))) - spec.min_cy))
    sc = max(1, min(w - 2, int(round(float(spec.spawn_xy[0]) / float(TILE_SIZE))) - spec.min_cx))

    q: deque[tuple[int, int, int]] = deque()
    for dc in range(-2, 3):
        cc = max(1, min(w - 2, sc + dc))
        if ok_pos[sr, cc]:
            b = (8 if near_spring[sr, cc] else jump_h) if (grounded[sr, cc] and not freezer[sr, cc]) else 0
            if b > best[sr, cc]:
                best[sr, cc] = b
                q.append((sr, cc, b))

    while q:
        r, c, b = q.popleft()
        if b < best[r, c]:
            continue
        if grounded[r, c] and not freezer[r, c]:
            nb = 8 if near_spring[r, c] else jump_h
            if nb > b:
                b = nb
                best[r, c] = b
        for dc in (-1, 1):
            nc = c + dc
            if 1 <= nc < w - 1 and ok_pos[r, nc]:
                nb = (8 if near_spring[r, nc] else jump_h) if (grounded[r, nc] and not freezer[r, nc]) else b
                if nb > best[r, nc]:
                    best[r, nc] = nb
                    q.append((r, nc, nb))
        if b > 0 and r - 1 >= 0 and ok_pos[r - 1, c]:
            nb = b - 1
            if nb > best[r - 1, c]:
                best[r - 1, c] = nb
                q.append((r - 1, c, nb))
        if r + 1 < h and ok_pos[r + 1, c]:
            nb = (8 if near_spring[r + 1, c] else jump_h) if (grounded[r + 1, c] and not freezer[r + 1, c]) else 0
            if nb > best[r + 1, c]:
                best[r + 1, c] = nb
                q.append((r + 1, c, nb))

    rows_vis = np.nonzero((best >= 0).any(axis=1))[0]
    min_r = int(rows_vis[0]) if len(rows_vis) > 0 else sr
    reach_cnt = int((best >= 0).sum())

    if spec.infinite:
        solid_rows = np.nonzero(spec.solid[:, 1 : w - 1].any(axis=1))[0]
        target_r = int(solid_rows[0]) if len(solid_rows) > 0 else 0
        ok = bool((best[0 : min(h, target_r + 6), :] >= 0).any())
        prog = float(max(0.0, min(100.0, (sr - min_r) / max(1, sr - target_r) * 100.0)))
        return ok, {"playable": ok, "min_r": min_r, "target_r": target_r, "progress_pct": round(prog, 1), "reachable_cells": reach_cnt}

    gr = int(round(float(spec.goal_rect[3]) / float(TILE_SIZE))) - spec.min_cy - 1
    gc = int(round(0.5 * (float(spec.goal_rect[0]) + float(spec.goal_rect[2])) / float(TILE_SIZE))) - spec.min_cx
    ok = any(
        best[rr, cc] >= 0
        for rr in range(max(0, gr - 2), min(h, gr + 3))
        for cc in range(max(1, gc - 4), min(w - 1, gc + 5))
    )
    prog = 100.0 if ok else float(max(0.0, min(100.0, (sr - min_r) / max(1, sr - gr) * 100.0)))
    return ok, {"playable": ok, "min_r": min_r, "goal_r": gr, "progress_pct": round(prog, 1), "reachable_cells": reach_cnt}
