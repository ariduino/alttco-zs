"""Read-only parser exporting ALTTCO/scenes/level.tscn to numeric data/official_level.npz.

Stores ONLY derived numeric collision/special-tile grids and geometry bounds
(zero game art, audio, or source scripts) so Colab can run fast in-sim evals.
"""

from __future__ import annotations

import base64
import math
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np

from ..config import ALTTCO_GAME_DIR, OFFICIAL_LEVEL_PATH, ensure_dirs
from .constants import SPECIAL_TILE_NAMES, TILE_SIZE


def _decode_tilemap_data(b64_str: str) -> list[tuple[int, int, int, int]]:
    raw = base64.b64decode(b64_str)
    if len(raw) < 2:
        return []
    _ver = struct.unpack_from("<H", raw, 0)[0]
    count = (len(raw) - 2) // 12
    cells: list[tuple[int, int, int, int]] = []
    for i in range(count):
        cx, cy, src_id, _atlas_x, _atlas_y, alt_id = struct.unpack_from("<hhHHHH", raw, 2 + i * 12)
        cells.append((cx, cy, src_id, alt_id))
    return cells


def _parse_vec2(text: str, pattern: str, default: tuple[float, float]) -> tuple[float, float]:
    m = re.search(pattern, text, re.S)
    if not m:
        return default
    return float(m.group(1)), float(m.group(2))


def parse_official_level(game_dir: Path | None = None) -> dict[str, Any]:
    """Parse scenes/level.tscn strictly read-only into dense numeric arrays."""
    root = (game_dir or ALTTCO_GAME_DIR).resolve()
    level_path = root / "scenes" / "level.tscn"
    if not level_path.exists():
        raise FileNotFoundError(f"Could not find official level scene at: {level_path}")
    text = level_path.read_text(encoding="utf-8")

    m_terrain = re.search(
        r'\[node name="TileMapLayer".*?tile_map_data = PackedByteArray\("([^"]+)"\)',
        text,
        re.S,
    )
    if not m_terrain:
        raise ValueError("Could not find TileMapLayer tile_map_data in level.tscn")
    terrain_cells = [(cx, cy) for cx, cy, _s, _a in _decode_tilemap_data(m_terrain.group(1))]

    m_special = re.search(
        r'\[node name="SpecialTiles".*?tile_map_data = PackedByteArray\("([^"]+)"\)',
        text,
        re.S,
    )
    if not m_special:
        raise ValueError("Could not find SpecialTiles tile_map_data in level.tscn")
    special_cells = [
        (cx, cy, alt_id)
        for cx, cy, _s, alt_id in _decode_tilemap_data(m_special.group(1))
        if alt_id in SPECIAL_TILE_NAMES
    ]

    spawn_x, spawn_y = _parse_vec2(
        text,
        r'\[node name="Player"[^\]]*\]\s*position = Vector2\(([^,]+),\s*([^)]+)\)',
        (-65.0, -3.0),
    )

    ge_x, ge_y = _parse_vec2(
        text,
        r'\[node name="GameEnd"[^\]]*\].*?position = Vector2\(([^,]+),\s*([^)]+)\)',
        (0.988007, -2941.56),
    )
    ge_off_x, ge_off_y = _parse_vec2(
        text,
        r'\[node name="CollisionShape2D" type="CollisionShape2D" parent="GameEnd"\]\s*position = Vector2\(([^,]+),\s*([^)]+)\)',
        (9.01199, -23.438),
    )
    ge_w, ge_h = _parse_vec2(
        text,
        r'\[sub_resource type="RectangleShape2D" id="RectangleShape2D_cuoqd"\]\s*size = Vector2\(([^,]+),\s*([^)]+)\)',
        (20.0, 58.0),
    )
    goal_cx = ge_x + ge_off_x
    goal_cy = ge_y + ge_off_y
    goal_rect = np.array(
        [
            goal_cx - ge_w * 0.5,
            goal_cy - ge_h * 0.5,
            goal_cx + ge_w * 0.5,
            goal_cy + ge_h * 0.5,
        ],
        dtype=np.float32,
    )

    wb_left = -304.0
    wb_right = 224.0
    m_wb1 = re.search(
        r'\[node name="CollisionShape2D" type="CollisionShape2D" parent="WorldBounds"\]\s*position = Vector2\(([^,]+),',
        text,
    )
    if m_wb1:
        wb_left = float(m_wb1.group(1))
    m_wb2 = re.search(
        r'\[node name="CollisionShape2D2" type="CollisionShape2D" parent="WorldBounds"\]\s*position = Vector2\(([^,]+),',
        text,
    )
    if m_wb2:
        wb_right = float(m_wb2.group(1))
    wb_bottom = 200.0

    # Grid bounds covering terrain, specials, spawn, goal, and world walls
    gx_min_wb = math.floor(wb_left / TILE_SIZE)
    gx_max_wb = math.ceil(wb_right / TILE_SIZE) - 1
    xs = [c[0] for c in terrain_cells] + [c[0] for c in special_cells] + [
        gx_min_wb,
        gx_max_wb,
        math.floor(spawn_x / TILE_SIZE),
        math.floor(float(goal_rect[0]) / TILE_SIZE),
        math.floor(float(goal_rect[2]) / TILE_SIZE),
    ]
    ys = [c[1] for c in terrain_cells] + [c[1] for c in special_cells] + [
        math.floor(spawn_y / TILE_SIZE),
        math.floor(float(goal_rect[1]) / TILE_SIZE),
        math.floor(float(goal_rect[3]) / TILE_SIZE),
    ]

    min_cx = min(xs) - 2
    max_cx = max(xs) + 2
    min_cy = min(ys) - 8
    max_cy = max(ys) + 4
    width = max_cx - min_cx + 1
    height = max_cy - min_cy + 1

    solid = np.zeros((height, width), dtype=np.bool_)
    for cx, cy in terrain_cells:
        solid[cy - min_cy, cx - min_cx] = True

    special = np.zeros((height, width), dtype=np.uint8)
    for cx, cy, alt_id in special_cells:
        special[cy - min_cy, cx - min_cx] = np.uint8(alt_id)

    counts = {name: int(np.sum(special == tid)) for tid, name in SPECIAL_TILE_NAMES.items()}
    return {
        "solid": solid,
        "special": special,
        "min_cx": np.int32(min_cx),
        "min_cy": np.int32(min_cy),
        "width": np.int32(width),
        "height": np.int32(height),
        "spawn_xy": np.array([spawn_x, spawn_y], dtype=np.float32),
        "goal_rect": goal_rect,
        "world_bounds": np.array([wb_left, wb_right, wb_bottom], dtype=np.float32),
        "terrain_count": np.int32(int(solid.sum())),
        "special_counts": counts,
    }


def export_official_level(
    game_dir: Path | None = None,
    out_path: Path = OFFICIAL_LEVEL_PATH,
) -> dict[str, Any]:
    """Export official level geometry to compressed NPZ (no game assets)."""
    ensure_dirs()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = parse_official_level(game_dir)
    np.savez_compressed(
        out_path,
        solid=data["solid"],
        special=data["special"],
        min_cx=data["min_cx"],
        min_cy=data["min_cy"],
        width=data["width"],
        height=data["height"],
        spawn_xy=data["spawn_xy"],
        goal_rect=data["goal_rect"],
        world_bounds=data["world_bounds"],
    )
    return data


if __name__ == "__main__":
    info = export_official_level()
    print(
        f"Exported official_level.npz: {int(info['width'])}x{int(info['height'])} "
        f"solid={int(info['terrain_count'])} specials={info['special_counts']} "
        f"spawn={info['spawn_xy'].tolist()} goal={info['goal_rect'].tolist()}"
    )
