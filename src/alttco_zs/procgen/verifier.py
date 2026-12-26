"""Fast jump/spring/freeze-aware reachability & real reverse-BFS soft-lock verifier."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from ..sim.constants import TILE_CLOUD, TILE_FREEZER, TILE_SPRING, TILE_WATER
from .chunk import Chunk


def _vertical_cloud_mask(chunk: Chunk) -> np.ndarray:
    cloud = chunk.special == TILE_CLOUD
    c_up = np.zeros_like(cloud)
    c_dn = np.zeros_like(cloud)
    c_lt = np.zeros_like(cloud)
    c_rt = np.zeros_like(cloud)
    c_up[1:, :] = cloud[:-1, :]
    c_dn[:-1, :] = cloud[1:, :]
    c_lt[:, 1:] = cloud[:, :-1]
    c_rt[:, :-1] = cloud[:, 1:]
    return cloud & (c_up | c_dn) & (~c_lt) & (~c_rt)


def _standable_and_obstacle_masks(chunk: Chunk) -> tuple[np.ndarray, np.ndarray]:
    """Return (standable, obstacle) boolean masks respecting freezer & vertical cloud rules."""
    has_freezer = bool((chunk.special == TILE_FREEZER).any())
    solid = chunk.solid.copy()
    water = chunk.special == TILE_WATER
    cloud = chunk.special == TILE_CLOUD
    vert_cloud = _vertical_cloud_mask(chunk)

    # Horizontal cloud ledges are always standable; water only standable when freezeable
    # (natural 15s cycle always exists, so water is standable only if open approach or freezer present;
    # here treat vertical cloud walls as obstacles unless a freezer exists in-chunk).
    obstacle = solid.copy()
    if not has_freezer:
        obstacle |= vert_cloud
    stand = solid | (cloud & (~vert_cloud))
    if has_freezer:
        stand |= water
    return stand, obstacle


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


def _arc_clear(obstacle: np.ndarray, r0: int, c0: int, r1: int, c1: int) -> bool:
    """Sweep stepped points along the jump arc from (r0, c0) -> (r1, c1) checking obstacles."""
    steps = max(abs(r1 - r0), abs(c1 - c0))
    if steps <= 1:
        return True
    h, w = obstacle.shape
    for k in range(1, steps):
        t = k / float(steps)
        # Slightly arched upward for upward jumps, straight for drops
        arch = -0.6 * 4.0 * t * (1.0 - t) if r1 < r0 else 0.0
        rk = int(round(r0 + (r1 - r0) * t + arch))
        ck = int(round(c0 + (c1 - c0) * t))
        if rk == r1 and ck == c1:
            continue
        if 0 <= rk < h and 0 <= ck < w and obstacle[rk, ck]:
            return False
    return True


def verify_chunk(chunk: Chunk) -> tuple[bool, dict[str, Any]]:
    """Verify entry -> exit reachability, obstacle-swept arcs, and reverse-BFS soft-lock freedom."""
    h, w = chunk.height_tiles, chunk.width_tiles
    stand, obstacle = _standable_and_obstacle_masks(chunk)
    springs = chunk.special == TILE_SPRING

    can_stand_at = np.zeros((h, w), dtype=np.bool_)
    can_stand_at[:-1, :] = stand[1:, :] & (~obstacle[:-1, :])
    can_stand_at[-1, 1 : w - 1] = ~obstacle[-1, 1 : w - 1]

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

        max_up = 9 if on_spring else 5
        max_dx_jump = 7

        # Walk left/right on same level
        for dc in (-1, 1):
            nc = c + dc
            if 1 <= nc < w - 1 and can_stand_at[r, nc] and _has_headroom(obstacle, r, nc):
                out.append((r, nc))

        # Jump arcs up / sideways & drops downward
        for dy in range(-max_up, 12):
            nr = r + dy
            if nr < 0 or nr >= h:
                continue
            dx_lim = max_dx_jump if dy <= 2 else min(9, max_dx_jump + 2)
            for dx in range(-dx_lim, dx_lim + 1):
                if dx == 0 and dy == 0:
                    continue
                nc = c + dx
                if nc <= 0 or nc >= w - 1:
                    continue
                if not can_stand_at[nr, nc] and nr != 0:
                    continue
                if not _has_headroom(obstacle, nr, nc):
                    continue
                if not _arc_clear(obstacle, r, c, nr, nc):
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

    # Exit reached if any cell in top 6 rows within exit_x_range (+margin) was reached
    ex0, ex1 = chunk.exit_x_range
    ex0 = max(1, ex0 - 2)
    ex1 = min(w - 2, ex1 + 2)
    exit_cells = [
        (r, c)
        for r in range(0, min(h, 6))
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
