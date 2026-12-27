"""Unified vertical chunk dataclass, tower stacker, and InfiniteTowerStreamer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from ..sim.constants import TILE_FIREPLACE, TILE_SIZE, TILE_SPRING
from ..sim.level_batch import LevelSpec


def _clear_seam_special(special: np.ndarray, r0: int, r1: int, c0: int, c1: int) -> None:
    """Clear blocking special tiles in a transition seam while preserving pass-through fireplaces and springs."""
    view = special[r0:r1, c0:c1]
    view[(view != TILE_FIREPLACE) & (view != TILE_SPRING)] = 0


def _apply_chunk_seam(
    solid: np.ndarray,
    special: np.ndarray,
    seam_r: int,
    en_c: int,
    width: int,
) -> None:
    """Create an un-roofed open-side step seam between chunk i-1 (row seam_r) and chunk i (row seam_r - 1)."""
    en_c = max(6, min(width - 7, int(en_c)))
    # Clear row 0 of chunk i-1 across en_c-6..en_c+6 so exit platform always has open air above it
    clr0, clr1 = max(1, en_c - 6), min(width - 2, en_c + 6)
    solid[seam_r, clr0 : clr1 + 1] = False
    _clear_seam_special(special, seam_r, seam_r + 1, clr0, clr1 + 1)

    # Pick whichever side has less solid overhead in seam_r-4..seam_r-1 (and fits in bounds)
    ov_r0 = max(0, seam_r - 4)
    ov_r1 = max(0, seam_r - 1)
    can_right = en_c + 6 < width - 1
    can_left = en_c - 6 > 0
    if can_right and can_left:
        r_ov = int(solid[ov_r0:ov_r1, en_c + 2 : en_c + 7].sum())
        l_ov = int(solid[ov_r0:ov_r1, en_c - 6 : en_c - 1].sum())
        use_right = r_ov <= l_ov
    else:
        use_right = can_right

    if use_right:
        open0, open1 = max(1, en_c - 4), min(width - 2, en_c + 1)
        pad0, pad1 = max(1, en_c + 2), min(width - 2, en_c + 6)
        outer0, outer1 = max(pad0, pad1 - 2), pad1
    else:
        open0, open1 = max(1, en_c - 1), min(width - 2, en_c + 4)
        pad0, pad1 = max(1, en_c - 6), min(width - 2, en_c - 2)
        outer0, outer1 = pad0, min(pad1, pad0 + 2)

    solid[max(0, seam_r - 2) : seam_r, open0 : open1 + 1] = False
    _clear_seam_special(special, max(0, seam_r - 2), seam_r, open0, open1 + 1)
    solid[seam_r - 1, pad0 : pad1 + 1] = True
    solid[max(0, seam_r - 3) : seam_r - 1, pad0 : pad1 + 1] = False
    _clear_seam_special(special, max(0, seam_r - 3), seam_r - 1, pad0, pad1 + 1)
    # Clear 3 air rows above the outer 3 tiles so jumping up off the seam pad never hits a roof
    solid[max(0, seam_r - 4) : seam_r - 1, outer0 : outer1 + 1] = False
    _clear_seam_special(special, max(0, seam_r - 4), seam_r - 1, outer0, outer1 + 1)

DEFAULT_TOWER_WIDTH = 66  # matches official ALTTCO playable width (528 px)


@dataclass
class Chunk:
    """Stackable vertical tower chunk in tile coordinates (row 0 = top, row H-1 = bottom)."""

    width_tiles: int
    height_tiles: int
    entry_x_range: tuple[int, int]  # inclusive col range on bottom landing area
    exit_x_range: tuple[int, int]   # inclusive col range on top exit area
    solid: np.ndarray               # (H, W) bool
    special: np.ndarray             # (H, W) uint8
    difficulty_tier: int
    archetype: str
    mirrored: bool = False

    def mirror_horizontal(self) -> "Chunk":
        w = self.width_tiles
        ex0, ex1 = self.exit_x_range
        en0, en1 = self.entry_x_range
        return Chunk(
            width_tiles=w,
            height_tiles=self.height_tiles,
            entry_x_range=(w - 1 - en1, w - 1 - en0),
            exit_x_range=(w - 1 - ex1, w - 1 - ex0),
            solid=self.solid[:, ::-1].copy(),
            special=self.special[:, ::-1].copy(),
            difficulty_tier=self.difficulty_tier,
            archetype=self.archetype,
            mirrored=not self.mirrored,
        )


def stack_chunks_to_level(
    chunks: Sequence[Chunk],
    tier: int = 1,
    infinite: bool = False,
    name: str = "procgen_tower",
) -> LevelSpec:
    """Stack bottom-to-top chunks into a playable LevelSpec with clean spawn & goal."""
    if len(chunks) == 0:
        raise ValueError("stack_chunks_to_level requires at least 1 chunk")

    width = max(c.width_tiles for c in chunks)
    # Add 16 rows of open summit sky above top chunk + 4 rows solid base below chunk 0
    sky_pad = 16
    base_pad = 4
    total_chunk_h = sum(c.height_tiles for c in chunks)
    total_h = sky_pad + total_chunk_h + base_pad

    solid = np.zeros((total_h, width), dtype=np.bool_)
    special = np.zeros((total_h, width), dtype=np.uint8)

    # Outer side walls (col 0 and col width-1)
    solid[:, 0] = True
    solid[:, width - 1] = True
    # Solid floor base below chunk 0
    base_row = total_h - base_pad
    solid[base_row:, :] = True

    # World origin: place bottom spawn floor at world y = 0 (row = base_row -> world cy = 0)
    min_cy = -base_row
    min_cx = 0

    chunk_ys: list[float] = []
    archetypes: list[str] = []

    cursor_bot = base_row
    for i, ch in enumerate(chunks):
        h = ch.height_tiles
        top = cursor_bot - h
        solid[top:cursor_bot, : ch.width_tiles] |= ch.solid
        # Keep outer walls intact
        solid[top:cursor_bot, 0] = True
        solid[top:cursor_bot, width - 1] = True
        special[top:cursor_bot, : ch.width_tiles] = ch.special

        # Un-roofed open-side step seam between chunk i-1 and chunk i
        if i > 0:
            en0, en1 = ch.entry_x_range
            _apply_chunk_seam(solid, special, cursor_bot, (en0 + en1) // 2, width)

        chunk_world_y = (top + min_cy) * float(TILE_SIZE)
        chunk_ys.append(chunk_world_y)
        archetypes.append(ch.archetype)
        cursor_bot = top

    # Spawn centered on bottom chunk's entry_x_range, standing safely on spawn floor
    en0, en1 = chunks[0].entry_x_range
    spawn_col = max(2, min(width - 3, (en0 + en1) // 2))
    # Clear spawn shaft headroom
    solid[max(0, base_row - 3) : base_row, max(1, spawn_col - 2) : min(width - 1, spawn_col + 3)] = False
    special[max(0, base_row - 3) : base_row, max(1, spawn_col - 2) : min(width - 1, spawn_col + 3)] = 0
    spawn_x = (spawn_col + 0.5) * TILE_SIZE
    spawn_y = (base_row + min_cy) * TILE_SIZE - 6.0

    # Goal ledge & GameEnd rect at top chunk's exit_x_range
    top_ch = chunks[-1]
    top_row = sky_pad
    ex0, ex1 = top_ch.exit_x_range
    goal_col = max(3, min(width - 4, (ex0 + ex1) // 2))
    # Guarantee a solid summit platform under goal
    plat_c0 = max(1, goal_col - 3)
    plat_c1 = min(width - 2, goal_col + 3)
    solid[top_row, plat_c0 : plat_c1 + 1] = True
    solid[max(0, top_row - 8) : top_row, plat_c0 : plat_c1 + 1] = False
    special[max(0, top_row - 8) : top_row, plat_c0 : plat_c1 + 1] = 0

    goal_wx = (goal_col + 0.5) * TILE_SIZE
    goal_floor_wy = (top_row + min_cy) * TILE_SIZE
    goal_rect = (
        goal_wx - 14.0,
        goal_floor_wy - 56.0,
        goal_wx + 14.0,
        goal_floor_wy,
    )

    wb_left = 0.0
    wb_right = float(width * TILE_SIZE)
    wb_bottom = float((total_h + min_cy) * TILE_SIZE + 80.0)

    return LevelSpec(
        solid=solid,
        special=special,
        min_cx=min_cx,
        min_cy=min_cy,
        spawn_xy=(spawn_x, spawn_y),
        goal_rect=goal_rect,
        world_bounds=(wb_left, wb_right, wb_bottom),
        tier=tier,
        archetypes=archetypes,
        chunk_ys=chunk_ys,
        infinite=infinite,
        name=name,
    )


def find_verified_standing_spawn(
    spec: LevelSpec,
    target_y: float,
    search_rows: int = 5,
) -> tuple[float, float] | None:
    """Locate a verified standing cell (solid below, 2 air tiles above, no specials) near target_y."""
    h, w = spec.height, spec.width
    if h < 4 or w < 5:
        return None
    r0 = int(round(float(target_y) / float(TILE_SIZE))) - spec.min_cy
    row_lo = max(2, r0 - search_rows)
    row_hi = min(h - 2, r0 + search_rows)
    if row_lo > row_hi:
        return None
    mid_c = w // 2
    rows = sorted(range(row_lo, row_hi + 1), key=lambda r: abs(r - r0))
    cols = sorted(range(2, w - 2), key=lambda c: abs(c - mid_c))
    for r in rows:
        for c in cols:
            if (
                bool(spec.solid[r + 1, c])
                and not bool(spec.solid[r, c])
                and not bool(spec.solid[r - 1, c])
                and int(spec.special[r, c]) == 0
                and int(spec.special[r - 1, c]) == 0
            ):
                wx = (c + spec.min_cx + 0.5) * float(TILE_SIZE)
                wy = (r + spec.min_cy + 1.0) * float(TILE_SIZE) - 6.0
                return (wx, wy)
    return None


def make_mid_tower_segment(
    spec: LevelSpec,
    rng: np.random.Generator,
    min_chunks: int = 2,
    max_chunks: int = 4,
) -> LevelSpec:
    """Create a mid-tower training segment preserving the full underlying tower geometry."""
    n_chunks = len(spec.chunk_ys)
    if n_chunks < min_chunks + 1:
        return spec

    start_idx = int(rng.integers(0, n_chunks - min_chunks + 1))
    span = int(rng.integers(min_chunks, max_chunks + 1))
    end_idx = min(n_chunks - 1, start_idx + span - 1)

    if start_idx == 0:
        spawn_xy = spec.spawn_xy
    else:
        found = find_verified_standing_spawn(spec, spec.chunk_ys[start_idx - 1])
        spawn_xy = found if found is not None else spec.spawn_xy

    if end_idx == n_chunks - 1:
        goal_rect = spec.goal_rect
    else:
        g_found = find_verified_standing_spawn(spec, spec.chunk_ys[end_idx])
        if g_found is not None:
            gx, gy = g_found
        else:
            gx = (spec.min_cx + spec.width * 0.5) * float(TILE_SIZE)
            gy = float(spec.chunk_ys[end_idx])
        goal_rect = (gx - 10.0, gy - 52.0, gx + 10.0, gy + 6.0)

    if spawn_xy[1] <= goal_rect[3] + 16.0:
        return spec

    goal_cy = 0.5 * (goal_rect[1] + goal_rect[3])
    seg_chunk_ys = [
        float(cy)
        for cy in spec.chunk_ys
        if float(cy) < spawn_xy[1] - float(TILE_SIZE) and float(cy) >= goal_cy - float(TILE_SIZE)
    ]
    seg_archs = spec.archetypes[start_idx : end_idx + 1] if spec.archetypes else []
    return LevelSpec(
        solid=spec.solid,
        special=spec.special,
        min_cx=spec.min_cx,
        min_cy=spec.min_cy,
        spawn_xy=spawn_xy,
        goal_rect=goal_rect,
        world_bounds=spec.world_bounds,
        tier=spec.tier,
        archetypes=seg_archs or list(spec.archetypes),
        chunk_ys=seg_chunk_ys,
        infinite=False,
        name=f"{spec.name}_mid{start_idx}_{end_idx}",
    )


class InfiniteTowerStreamer:
    """Streams endless stacked chunks upward as the player climbs."""

    def __init__(
        self,
        chunk_factory: Callable[[int, tuple[int, int]], Chunk],
        width: int = DEFAULT_TOWER_WIDTH,
        tier: int = 1,
        escalating: bool = True,
        lookahead_chunks: int = 4,
        keep_below_chunks: int = 2,
    ) -> None:
        self.chunk_factory = chunk_factory
        self.width = width
        self.base_tier = tier
        self.escalating = escalating
        self.lookahead_chunks = lookahead_chunks
        self.keep_below_chunks = keep_below_chunks

        self.chunks_generated = 0
        self.chunks_cleared = 0
        self._chunk_records: list[dict] = []  # bottom -> top: {top_cy, bot_cy, chunk}
        self._next_bot_cy = 0  # world cell y of bottom of next chunk (goes negative upward)
        self._last_exit_x: tuple[int, int] = (width // 2 - 4, width // 2 + 4)

        # Solid floor beneath cy = 0
        self._floor_cy = 0
        for _ in range(self.lookahead_chunks + 1):
            self._append_chunk()

    def _current_tier(self) -> int:
        if not self.escalating:
            return self.base_tier
        return min(4, self.base_tier + self.chunks_generated // 3)

    def _append_chunk(self) -> dict:
        from .verifier import verify_level_playable

        tier = self._current_tier()
        prev_ch: Chunk | None = self._chunk_records[-1]["chunk"] if self._chunk_records else None
        chosen: Chunk | None = None
        for _ in range(4 if prev_ch is not None else 1):
            cand = self.chunk_factory(tier, self._last_exit_x)
            chosen = cand
            if prev_ch is None:
                break
            pair_spec = stack_chunks_to_level([prev_ch, cand], tier=tier, infinite=False)
            if verify_level_playable(pair_spec)[0]:
                break
        assert chosen is not None
        ch = chosen
        bot_cy = self._next_bot_cy
        top_cy = bot_cy - ch.height_tiles
        rec = {
            "index": self.chunks_generated,
            "top_cy": top_cy,
            "bot_cy": bot_cy,
            "chunk": ch,
            "tier": tier,
        }
        self._chunk_records.append(rec)
        self._next_bot_cy = top_cy
        self._last_exit_x = ch.exit_x_range
        self.chunks_generated += 1
        return rec

    def current_chunk_info(self, player_y: float) -> dict:
        cy = player_y / TILE_SIZE
        for rec in self._chunk_records:
            if rec["top_cy"] <= cy < rec["bot_cy"]:
                return {
                    "index": rec["index"],
                    "archetype": rec["chunk"].archetype,
                    "tier": rec["tier"],
                }
        top = self._chunk_records[-1]
        return {"index": top["index"], "archetype": top["chunk"].archetype, "tier": top["tier"]}

    def update(self, player_y: float) -> bool:
        """Append chunks ahead and recycle chunks far below player. Returns True if window changed."""
        player_cy = player_y / TILE_SIZE
        changed = False

        # Ensure enough lookahead above player (more negative cy)
        while self._next_bot_cy > player_cy - self.lookahead_chunks * 28:
            self._append_chunk()
            changed = True

        # Update chunks cleared
        for rec in self._chunk_records:
            if player_cy < rec["top_cy"]:
                self.chunks_cleared = max(self.chunks_cleared, rec["index"] + 1)

        # Recycle chunks far below player while keeping at least keep_below_chunks below
        below_indices = [i for i, r in enumerate(self._chunk_records) if r["top_cy"] > player_cy]
        while len(below_indices) > self.keep_below_chunks and len(self._chunk_records) > 3:
            self._chunk_records.pop(0)
            below_indices = [i for i, r in enumerate(self._chunk_records) if r["top_cy"] > player_cy]
            changed = True

        return changed

    def build_level_spec(self, include_base_floor: bool = True) -> LevelSpec:
        """Materialize active chunk window into a single infinite LevelSpec."""
        min_cy = self._chunk_records[-1]["top_cy"] - 8
        bot_cy = self._chunk_records[0]["bot_cy"]
        # Always keep a solid safety floor at bot_cy when include_base_floor=True so falls never loop infinitely
        add_floor = bool(include_base_floor)
        max_cy = bot_cy + (3 if add_floor else 0)
        h = max_cy - min_cy
        w = self.width

        solid = np.zeros((h, w), dtype=np.bool_)
        special = np.zeros((h, w), dtype=np.uint8)
        solid[:, 0] = True
        solid[:, w - 1] = True

        if add_floor:
            solid[bot_cy - min_cy :, :] = True

        for i, rec in enumerate(self._chunk_records):
            ch: Chunk = rec["chunk"]
            r0 = rec["top_cy"] - min_cy
            r1 = rec["bot_cy"] - min_cy
            solid[r0:r1, : ch.width_tiles] |= ch.solid
            solid[r0:r1, 0] = True
            solid[r0:r1, w - 1] = True
            special[r0:r1, : ch.width_tiles] = ch.special
            if i > 0:
                en0, en1 = ch.entry_x_range
                _apply_chunk_seam(solid, special, r1, (en0 + en1) // 2, w)

        # Spawn point at bottom chunk entry (clear headroom so player never spawns embedded in chunk 0's floor)
        c0 = self._chunk_records[0]["chunk"]
        en_mid = max(2, min(w - 3, (c0.entry_x_range[0] + c0.entry_x_range[1]) // 2))
        if add_floor:
            bot_r = bot_cy - min_cy
            solid[max(0, bot_r - 3) : bot_r, max(1, en_mid - 2) : min(w - 1, en_mid + 3)] = False
            _clear_seam_special(special, max(0, bot_r - 3), bot_r, max(1, en_mid - 2), min(w - 1, en_mid + 3))
        spawn_x = (en_mid + 0.5) * TILE_SIZE
        spawn_y = bot_cy * TILE_SIZE - 6.0

        wb_bottom = float(max_cy * TILE_SIZE + 160.0)
        return LevelSpec(
            solid=solid,
            special=special,
            min_cx=0,
            min_cy=min_cy,
            spawn_xy=(spawn_x, spawn_y),
            goal_rect=(0.0, -1e9, 1.0, -1e9 + 1.0),
            world_bounds=(0.0, float(w * TILE_SIZE), wb_bottom),
            tier=self._current_tier(),
            archetypes=[r["chunk"].archetype for r in self._chunk_records],
            infinite=True,
            name="infinite_tower",
        )
