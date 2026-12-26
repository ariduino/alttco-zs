"""Pillow-based PNG visual inspector for chunks, archetype contact sheets, and towers."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..sim.constants import (
    TILE_CLOUD,
    TILE_FIREPLACE,
    TILE_FREEZER,
    TILE_SIZE,
    TILE_SPRING,
    TILE_WATER,
)
from ..sim.level_batch import LevelSpec
from .archetypes import ARCHETYPE_NAMES
from .chunk import Chunk
from .generator import ProceduralTowerGenerator

# Clean high-contrast color palette (RGB)
COLOR_BG = (14, 18, 28)
COLOR_SOLID = (92, 108, 134)
COLOR_WATER = (46, 148, 245)
COLOR_CLOUD = (232, 240, 250)
COLOR_SPRING = (250, 204, 21)
COLOR_FIREPLACE = (249, 115, 22)
COLOR_FREEZER = (56, 228, 255)
COLOR_SPAWN = (34, 197, 94)
COLOR_GOAL = (250, 204, 21)
COLOR_LABEL = (226, 232, 240)
COLOR_BORDER = (51, 65, 85)


def render_grid_rgb(solid: np.ndarray, special: np.ndarray, scale: int = 4) -> Image.Image:
    h, w = solid.shape
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = COLOR_BG
    img[solid] = COLOR_SOLID
    img[special == TILE_WATER] = COLOR_WATER
    img[special == TILE_CLOUD] = COLOR_CLOUD
    img[special == TILE_SPRING] = COLOR_SPRING
    img[special == TILE_FIREPLACE] = COLOR_FIREPLACE
    img[special == TILE_FREEZER] = COLOR_FREEZER
    pil = Image.fromarray(img, mode="RGB")
    if scale > 1:
        pil = pil.resize((w * scale, h * scale), resample=Image.Resampling.NEAREST)
    return pil


def render_chunk(chunk: Chunk, scale: int = 4) -> Image.Image:
    pil = render_grid_rgb(chunk.solid, chunk.special, scale=scale)
    draw = ImageDraw.Draw(pil)
    # Mark entry (green bar bottom) and exit (gold bar top)
    en0, en1 = chunk.entry_x_range
    ex0, ex1 = chunk.exit_x_range
    draw.rectangle([en0 * scale, (chunk.height_tiles - 1) * scale, (en1 + 1) * scale, chunk.height_tiles * scale - 1], outline=COLOR_SPAWN, width=1)
    draw.rectangle([ex0 * scale, 0, (ex1 + 1) * scale, scale], outline=COLOR_GOAL, width=1)
    return pil


def render_level(spec: LevelSpec, scale: int = 3) -> Image.Image:
    pil = render_grid_rgb(spec.solid, spec.special, scale=scale)
    draw = ImageDraw.Draw(pil)
    # Spawn marker
    sx = int((spec.spawn_xy[0] / TILE_SIZE - spec.min_cx) * scale)
    sy = int((spec.spawn_xy[1] / TILE_SIZE - spec.min_cy) * scale)
    draw.ellipse([sx - scale, sy - scale, sx + scale, sy + scale], fill=COLOR_SPAWN)
    if not spec.infinite:
        gx0 = int((spec.goal_rect[0] / TILE_SIZE - spec.min_cx) * scale)
        gy0 = int((spec.goal_rect[1] / TILE_SIZE - spec.min_cy) * scale)
        gx1 = int((spec.goal_rect[2] / TILE_SIZE - spec.min_cx) * scale)
        gy1 = int((spec.goal_rect[3] / TILE_SIZE - spec.min_cy) * scale)
        draw.rectangle([gx0, gy0, gx1, gy1], outline=COLOR_GOAL, width=2)
    return pil


def render_archetype_contact_sheet(
    seed: int = 42,
    tier: int = 4,
    scale: int = 4,
    out_path: Path | None = None,
) -> Image.Image:
    """Render 3x3 grid showing all 8 parametric archetypes + freeform constructive."""
    gen = ProceduralTowerGenerator(seed=seed)
    names = list(ARCHETYPE_NAMES) + ["freeform_constructive"]
    tiles: list[tuple[str, Image.Image]] = []
    for name in names:
        ch = gen.sample_chunk(tier=tier, archetype=name)
        tiles.append((f"{name} (T{tier})", render_chunk(ch, scale=scale)))

    cols = 3
    rows = 3
    pad = 14
    header = 22
    cell_w = max(im.width for _, im in tiles)
    cell_h = max(im.height for _, im in tiles) + header
    canvas_w = cols * cell_w + (cols + 1) * pad
    canvas_h = rows * cell_h + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (8, 11, 18))
    draw = ImageDraw.Draw(canvas)

    for i, (label, im) in enumerate(tiles):
        r = i // cols
        c = i % cols
        x0 = pad + c * (cell_w + pad)
        y0 = pad + r * (cell_h + pad)
        draw.rectangle([x0 - 2, y0 - 2, x0 + cell_w + 1, y0 + cell_h + 1], outline=COLOR_BORDER, width=1)
        draw.text((x0 + 4, y0 + 4), label, fill=COLOR_LABEL)
        canvas.paste(im, (x0, y0 + header))

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_path, format="PNG")
    return canvas


def image_to_png_bytes(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
