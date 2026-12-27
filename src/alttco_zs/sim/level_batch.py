"""LevelSpec dataclass and GPU-batched LevelBatch packing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .constants import (
    FIREPLACE_HALF_H,
    FIREPLACE_HALF_W,
    FIREPLACE_OFFSET_Y,
    TILE_CLOUD,
    TILE_FIREPLACE,
    TILE_FREEZER,
    TILE_SIZE,
    TILE_SPRING,
    TILE_WATER,
)


@dataclass
class LevelSpec:
    """Single level description using dense tile grids in world cell coords."""

    solid: np.ndarray               # (H, W) bool
    special: np.ndarray             # (H, W) uint8
    min_cx: int                     # world cell x at col 0
    min_cy: int                     # world cell y at row 0
    spawn_xy: tuple[float, float]   # world px
    goal_rect: tuple[float, float, float, float]  # (x0, y0, x1, y1) world px
    world_bounds: tuple[float, float, float]      # (wb_left, wb_right, wb_bottom) px
    tier: int = 0
    archetypes: list[str] = field(default_factory=list)
    chunk_ys: list[float] = field(default_factory=list)  # ascending world y boundaries (top->bottom) or descending
    infinite: bool = False
    name: str = "level"
    par_steps: float | None = None

    @property
    def height(self) -> int:
        return int(self.solid.shape[0])

    @property
    def width(self) -> int:
        return int(self.solid.shape[1])

    @classmethod
    def from_npz(cls, path: Path, name: str | None = None) -> "LevelSpec":
        with np.load(path, allow_pickle=False) as z:
            return cls(
                solid=z["solid"].astype(np.bool_),
                special=z["special"].astype(np.uint8),
                min_cx=int(z["min_cx"]),
                min_cy=int(z["min_cy"]),
                spawn_xy=(float(z["spawn_xy"][0]), float(z["spawn_xy"][1])),
                goal_rect=tuple(float(v) for v in z["goal_rect"].tolist()),  # type: ignore[arg-type]
                world_bounds=tuple(float(v) for v in z["world_bounds"].tolist()),  # type: ignore[arg-type]
                tier=int(z["tier"]) if "tier" in z.files else 0,
                archetypes=[],
                chunk_ys=[float(v) for v in z["chunk_ys"].tolist()] if "chunk_ys" in z.files else [],
                infinite=bool(int(z["infinite"])) if "infinite" in z.files else False,
                name=name or path.stem,
                par_steps=float(z["par_steps"]) if "par_steps" in z.files else None,
            )

    def to_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        save_kw = dict(
            solid=self.solid.astype(np.bool_),
            special=self.special.astype(np.uint8),
            min_cx=np.int32(self.min_cx),
            min_cy=np.int32(self.min_cy),
            spawn_xy=np.array(self.spawn_xy, dtype=np.float32),
            goal_rect=np.array(self.goal_rect, dtype=np.float32),
            world_bounds=np.array(self.world_bounds, dtype=np.float32),
            tier=np.int32(self.tier),
            chunk_ys=np.array(self.chunk_ys, dtype=np.float32),
            infinite=np.int32(1 if self.infinite else 0),
        )
        if self.par_steps is not None:
            save_kw["par_steps"] = np.float32(self.par_steps)
        np.savez_compressed(path, **save_kw)


def spec_climb_tiles(spec: LevelSpec) -> float:
    """Vertical climb in tiles from spawn to goal center (minimum 1.0)."""
    goal_y = 0.5 * (float(spec.goal_rect[1]) + float(spec.goal_rect[3]))
    return max(1.0, (float(spec.spawn_xy[1]) - goal_y) / float(TILE_SIZE))


def compute_horizon_steps(
    climb_tiles: float,
    steps_per_tile: float = 30.0,
    freeze_allowance_steps: float = 150.0,
    freeze_period_steps: float = 600.0,
    mult: float = 1.0,
    min_steps: int = 30,
) -> int:
    """Height-proportional decision-step budget (~2x official pace + freeze-cycle allowance)."""
    base = max(1.0, float(climb_tiles)) * float(steps_per_tile)
    freeze_extra = (base / float(freeze_period_steps)) * float(freeze_allowance_steps)
    return max(int(min_steps), int(round((base + freeze_extra) * float(mult))))


def _compute_fireplace_zone_mask(special: np.ndarray) -> np.ndarray:
    """Bake 48x48 offset (0, -19) fireplace warm zone into a boolean tile mask for obs."""
    h, w = special.shape
    zone = np.zeros((h, w), dtype=np.bool_)
    fys, fxs = np.nonzero(special == TILE_FIREPLACE)
    if len(fxs) == 0:
        return zone
    # Tile centers relative to origin (0, 0) -> offset by (0, -19)
    half_x_tiles = int(np.ceil(FIREPLACE_HALF_W / TILE_SIZE))
    # Upper & lower offsets from tile center
    y_min_off = int(np.floor((FIREPLACE_OFFSET_Y - FIREPLACE_HALF_H) / TILE_SIZE))
    y_max_off = int(np.ceil((FIREPLACE_OFFSET_Y + FIREPLACE_HALF_H) / TILE_SIZE))
    for fy, fx in zip(fys.tolist(), fxs.tolist()):
        r0 = max(0, fy + y_min_off)
        r1 = min(h, fy + y_max_off)
        c0 = max(0, fx - half_x_tiles)
        c1 = min(w, fx + half_x_tiles + 1)
        # Filter exact tile-center AABB overlap with 48x48 rect at (fx+0.5)*8, (fy+0.5)*8 - 19
        fcx = (fx + 0.5) * TILE_SIZE
        fcy = (fy + 0.5) * TILE_SIZE + FIREPLACE_OFFSET_Y
        for r in range(r0, r1):
            tcy = (r + 0.5) * TILE_SIZE
            if abs(tcy - fcy) <= FIREPLACE_HALF_H + TILE_SIZE * 0.5:
                for c in range(c0, c1):
                    tcx = (c + 0.5) * TILE_SIZE
                    if abs(tcx - fcx) <= FIREPLACE_HALF_W + TILE_SIZE * 0.5:
                        zone[r, c] = True
    return zone


def _compute_goal_mask(spec: LevelSpec) -> np.ndarray:
    mask = np.zeros((spec.height, spec.width), dtype=np.bool_)
    if spec.infinite:
        return mask
    gx0, gy0, gx1, gy1 = spec.goal_rect
    c0 = max(0, int(np.floor(gx0 / TILE_SIZE)) - spec.min_cx)
    c1 = min(spec.width - 1, int(np.floor(gx1 / TILE_SIZE)) - spec.min_cx)
    r0 = max(0, int(np.floor(gy0 / TILE_SIZE)) - spec.min_cy)
    r1 = min(spec.height - 1, int(np.floor(gy1 / TILE_SIZE)) - spec.min_cy)
    if c1 >= c0 and r1 >= r0:
        mask[r0 : r1 + 1, c0 : c1 + 1] = True
    return mask


class LevelBatch:
    """Packs B LevelSpec objects onto a single torch.device with padded dense grids."""

    def __init__(self, specs: Sequence[LevelSpec], device: torch.device | str = "cpu") -> None:
        if len(specs) == 0:
            raise ValueError("LevelBatch requires at least one LevelSpec")
        self.device = torch.device(device)
        self.batch_size = len(specs)
        self.specs = list(specs)
        max_h = max(s.height for s in specs)
        max_w = max(s.width for s in specs)
        self.max_h = max_h
        self.max_w = max_w

        solid_np = np.ones((self.batch_size, max_h, max_w), dtype=np.bool_)
        water_np = np.zeros((self.batch_size, max_h, max_w), dtype=np.bool_)
        cloud_np = np.zeros((self.batch_size, max_h, max_w), dtype=np.bool_)
        spring_np = np.zeros((self.batch_size, max_h, max_w), dtype=np.bool_)
        fire_np = np.zeros((self.batch_size, max_h, max_w), dtype=np.bool_)
        fire_zone_np = np.zeros((self.batch_size, max_h, max_w), dtype=np.bool_)
        freezer_np = np.zeros((self.batch_size, max_h, max_w), dtype=np.bool_)
        goal_np = np.zeros((self.batch_size, max_h, max_w), dtype=np.bool_)

        min_cx = np.zeros(self.batch_size, dtype=np.int32)
        min_cy = np.zeros(self.batch_size, dtype=np.int32)
        widths = np.zeros(self.batch_size, dtype=np.int32)
        heights = np.zeros(self.batch_size, dtype=np.int32)
        spawn_xy = np.zeros((self.batch_size, 2), dtype=np.float32)
        goal_rect = np.zeros((self.batch_size, 4), dtype=np.float32)
        world_bounds = np.zeros((self.batch_size, 3), dtype=np.float32)
        infinite = np.zeros(self.batch_size, dtype=np.bool_)
        tiers = np.zeros(self.batch_size, dtype=np.int32)

        for i, s in enumerate(specs):
            h, w = s.height, s.width
            solid_np[i, :h, :w] = s.solid
            # Out-of-bounds right/bottom padding remains solid=True;
            # above the top of a finite tower keep open sky (solid=False) handled by bounds check.
            water_np[i, :h, :w] = s.special == TILE_WATER
            cloud_np[i, :h, :w] = s.special == TILE_CLOUD
            spring_np[i, :h, :w] = s.special == TILE_SPRING
            fire_np[i, :h, :w] = s.special == TILE_FIREPLACE
            fire_zone_np[i, :h, :w] = _compute_fireplace_zone_mask(s.special)
            freezer_np[i, :h, :w] = s.special == TILE_FREEZER
            goal_np[i, :h, :w] = _compute_goal_mask(s)

            min_cx[i] = s.min_cx
            min_cy[i] = s.min_cy
            widths[i] = w
            heights[i] = h
            spawn_xy[i] = s.spawn_xy
            goal_rect[i] = s.goal_rect
            world_bounds[i] = s.world_bounds
            infinite[i] = s.infinite
            tiers[i] = s.tier

        dev = self.device
        self.solid_mask = torch.from_numpy(solid_np).to(dev)
        self.water_mask = torch.from_numpy(water_np).to(dev)
        self.cloud_mask = torch.from_numpy(cloud_np).to(dev)
        self.spring_mask = torch.from_numpy(spring_np).to(dev)
        self.fireplace_mask = torch.from_numpy(fire_np).to(dev)
        self.fireplace_zone_mask = torch.from_numpy(fire_zone_np).to(dev)
        self.freezer_mask = torch.from_numpy(freezer_np).to(dev)
        self.goal_mask = torch.from_numpy(goal_np).to(dev)

        self.min_cx = torch.from_numpy(min_cx).to(dev)
        self.min_cy = torch.from_numpy(min_cy).to(dev)
        self.widths = torch.from_numpy(widths).to(dev)
        self.heights = torch.from_numpy(heights).to(dev)
        self.spawn_xy = torch.from_numpy(spawn_xy).to(dev)
        self.goal_rect = torch.from_numpy(goal_rect).to(dev)
        self.world_bounds = torch.from_numpy(world_bounds).to(dev)
        self.infinite = torch.from_numpy(infinite).to(dev)
        self.tiers = torch.from_numpy(tiers).to(dev)
