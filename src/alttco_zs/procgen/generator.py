"""Top-level procedural tower generator (70% archetypes / 30% freeform) & val suite builder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..config import VAL_OOD_PATH, VAL_SUITE_PATH, ensure_dirs
from ..sim.constants import TILE_CLOUD, TILE_FIREPLACE, TILE_FREEZER, TILE_SIZE, TILE_SPRING, TILE_WATER
from ..sim.level_batch import LevelSpec
from .archetypes import ARCHETYPE_FNS, allowed_archetypes_for_tier
from .chunk import Chunk, DEFAULT_TOWER_WIDTH, make_mid_tower_segment, stack_chunks_to_level
from .freeform import gen_freeform_chunk
from .verifier import verify_chunk, verify_level_playable

DOMAIN_SALTS: dict[str, int] = {
    "train": 1000003,
    "val": 2000003,
    "ood_val": 3000007,
    "eval": 4000037,
}


def make_seed_sequence(base_seed: int, domain: str, *path: int) -> np.random.SeedSequence:
    """Create a domain-isolated SeedSequence so train/val/ood_val/eval streams never collide."""
    if domain not in DOMAIN_SALTS:
        raise ValueError(f"Unknown seed domain {domain!r}; expected one of {sorted(DOMAIN_SALTS)}")
    return np.random.SeedSequence([int(base_seed), DOMAIN_SALTS[domain], *[int(x) for x in path]])


TIER_TARGET_HEIGHTS = {
    1: 40,
    2: 80,
    3: 160,
    4: 320,
}


class ProceduralTowerGenerator:
    """Generates verified ALTTCO-style chunks and stacked finite towers."""

    def __init__(
        self,
        seed: int | np.random.SeedSequence = 12345,
        width: int = DEFAULT_TOWER_WIDTH,
        archetype_prob: float = 0.70,
        randomize_width: bool = False,
        min_width: int = 56,
        max_width: int = 72,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.width = width
        self.archetype_prob = archetype_prob
        self.randomize_width = bool(randomize_width)
        self.min_width = max(40, int(min_width))
        self.max_width = max(self.min_width, int(max_width))

    def sample_chunk(
        self,
        tier: int,
        entry_x_range: tuple[int, int] | None = None,
        archetype: str | None = None,
        max_tries: int = 25,
        width: int | None = None,
    ) -> Chunk:
        w = int(width) if width is not None else self.width
        if entry_x_range is None:
            ex = int(self.rng.integers(12, w - 12))
            entry_x_range = (ex - 4, ex + 4)
        entry_mid = (entry_x_range[0] + entry_x_range[1]) // 2
        entry_mid = max(8, min(w - 9, entry_mid))

        allowed = allowed_archetypes_for_tier(tier)
        for _ in range(max_tries):
            if archetype is not None:
                if archetype == "freeform_constructive":
                    ch = gen_freeform_chunk(self.rng, tier, entry_mid, w)
                else:
                    ch = ARCHETYPE_FNS[archetype](self.rng, tier, entry_mid, w)
            elif self.rng.random() < self.archetype_prob:
                name = str(self.rng.choice(allowed))
                ch = ARCHETYPE_FNS[name](self.rng, tier, entry_mid, w)
            else:
                ch = gen_freeform_chunk(self.rng, tier, entry_mid, w)

            ok, _info = verify_chunk(ch)
            if ok:
                return ch

        # Safe deterministic staircase fallback that always passes verify_chunk
        for _ in range(10):
            ch = ARCHETYPE_FNS["platform_climb"](self.rng, tier, entry_mid, w)
            ok, _info = verify_chunk(ch)
            if ok:
                return ch
        # Guaranteed minimal vertical staircase centered at entry_mid
        h = 20
        solid = np.zeros((h, w), dtype=np.bool_)
        solid[:, 0] = True
        solid[:, w - 1] = True
        special = np.zeros((h, w), dtype=np.uint8)
        cx = max(6, min(w - 7, entry_mid))
        for r in range(h - 1, 0, -3):
            solid[r, max(1, cx - 4) : min(w - 1, cx + 5)] = True
        solid[1, max(1, cx - 4) : min(w - 1, cx + 5)] = True
        return Chunk(
            width_tiles=w,
            height_tiles=h,
            entry_x_range=(cx - 4, cx + 4),
            exit_x_range=(cx - 4, cx + 4),
            solid=solid,
            special=special,
            difficulty_tier=tier,
            archetype="platform_climb",
        )

    def generate_tower(
        self,
        tier: int = 1,
        target_height_tiles: int | None = None,
        name: str | None = None,
        width: int | None = None,
    ) -> LevelSpec:
        target_h = target_height_tiles or TIER_TARGET_HEIGHTS.get(tier, 80)
        if width is not None:
            play_w = int(width)
        elif self.randomize_width:
            play_w = int(self.rng.integers(self.min_width, self.max_width + 1))
        else:
            play_w = self.width
        spec: LevelSpec | None = None
        for _attempt in range(5):
            chunks: list[Chunk] = []
            acc_h = 0
            entry_range: tuple[int, int] | None = None
            while acc_h < target_h:
                ch = self.sample_chunk(tier=tier, entry_x_range=entry_range, width=play_w)
                chunks.append(ch)
                acc_h += ch.height_tiles
                entry_range = ch.exit_x_range
            spec = stack_chunks_to_level(chunks, tier=tier, infinite=False, name=name or f"tower_t{tier}")
            ok, _ = verify_level_playable(spec)
            if ok:
                return spec
        assert spec is not None
        return spec

    def generate_training_episode(
        self,
        tier: int = 4,
        mid_tower: bool = False,
        full_tower_prob: float = 0.15,
        min_chunks: int = 2,
        max_chunks: int = 4,
    ) -> LevelSpec:
        """Generate a full tower or a mid-tower segment on full-mechanic geometry."""
        spec = self.generate_tower(tier=tier)
        if mid_tower and self.rng.random() >= float(full_tower_prob):
            return make_mid_tower_segment(spec, self.rng, min_chunks=min_chunks, max_chunks=max_chunks)
        return spec


def _save_specs_npz(specs: list[LevelSpec], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_dict: dict[str, Any] = {}
    for idx, sp in enumerate(specs):
        save_dict[f"solid_{idx}"] = sp.solid.astype(np.bool_)
        save_dict[f"special_{idx}"] = sp.special.astype(np.uint8)
        save_dict[f"min_cx_{idx}"] = np.int32(sp.min_cx)
        save_dict[f"min_cy_{idx}"] = np.int32(sp.min_cy)
        save_dict[f"spawn_xy_{idx}"] = np.array(sp.spawn_xy, dtype=np.float32)
        save_dict[f"goal_rect_{idx}"] = np.array(sp.goal_rect, dtype=np.float32)
        save_dict[f"world_bounds_{idx}"] = np.array(sp.world_bounds, dtype=np.float32)
        save_dict[f"tier_{idx}"] = np.int32(sp.tier)
        save_dict[f"chunk_ys_{idx}"] = np.array(sp.chunk_ys, dtype=np.float32)
        save_dict[f"archetypes_{idx}"] = np.array(sp.archetypes, dtype="<U32")
    save_dict["num_levels"] = np.int32(len(specs))
    np.savez_compressed(out_path, **save_dict)


def _build_handcrafted_ood_towers() -> list[LevelSpec]:
    """4 human-designed (never human-played) official-style test towers for OOD generalization."""
    w = DEFAULT_TOWER_WIDTH

    def _base(h: int, name: str) -> tuple[np.ndarray, np.ndarray]:
        solid = np.zeros((h, w), dtype=np.bool_)
        solid[:, 0] = True
        solid[:, w - 1] = True
        solid[-1, :] = True
        return solid, np.zeros((h, w), dtype=np.uint8)

    def _pack(solid: np.ndarray, special: np.ndarray, spawn_c: int, goal_c: int, arch: str, name: str) -> LevelSpec:
        h = solid.shape[0]
        base_r = h - 1
        min_cy = -base_r
        spawn_xy = ((spawn_c + 0.5) * TILE_SIZE, (base_r + min_cy) * TILE_SIZE - 6.0)
        solid[2, max(1, goal_c - 3) : min(w - 1, goal_c + 4)] = True
        gx = (goal_c + 0.5) * TILE_SIZE
        gy = (2 + min_cy) * TILE_SIZE
        goal_rect = (gx - 12.0, gy - 48.0, gx + 12.0, gy)
        chunk_ys = [float((r + min_cy) * TILE_SIZE) for r in range(h - 24, 1, -24)]
        archs = [arch] * max(1, len(chunk_ys))
        return LevelSpec(
            solid=solid,
            special=special,
            min_cx=0,
            min_cy=min_cy,
            spawn_xy=spawn_xy,
            goal_rect=goal_rect,
            world_bounds=(0.0, float(w * TILE_SIZE), float((h + min_cy) * TILE_SIZE + 80.0)),
            tier=4,
            archetypes=archs,
            chunk_ys=chunk_ys,
            infinite=False,
            name=name,
        )

    towers: list[LevelSpec] = []

    # 1. Freezer strips on ledges forcing planned frozen slides
    s1, p1 = _base(84, "ood_handcrafted_freezer_strips")
    r, c, d = 79, 20, 1
    while r > 4:
        c0, c1 = max(2, c - 6), min(w - 3, c + 6)
        s1[r, c0 : c1 + 1] = True
        p1[r - 1, max(2, c0 + 1) : min(w - 3, c1 - 1) + 1] = TILE_FREEZER
        r -= 4
        c = c + d * 10
        if c < 12 or c > w - 13:
            d *= -1
            c = max(12, min(w - 13, c))
    towers.append(_pack(s1, p1, 20, c, "freezer_combo", "ood_handcrafted_freezer_strips"))

    # 2. Sparse 2-4 tile micro-ledges at 4-5 tile hops + low ceilings
    s2, p2 = _base(84, "ood_handcrafted_micro_ledges")
    r, c, d = 79, 32, 1
    while r > 4:
        s2[r, max(2, c - 1) : min(w - 3, c + 2) + 1] = True
        if (r % 8) == 3 and r - 3 > 2:
            s2[r - 3, max(2, c - 2) : min(w - 3, c) + 1] = True
        r -= 4 if (r % 2 == 0) else 5
        c = c + d * 6
        if c < 10 or c > w - 11:
            d *= -1
            c = max(10, min(w - 11, c))
    towers.append(_pack(s2, p2, 32, c, "platform_climb", "ood_handcrafted_micro_ledges"))

    # 3. Cloud + water + fireplace + spring gauntlet
    s3, p3 = _base(84, "ood_handcrafted_cloud_water_gauntlet")
    p3[82, 18] = TILE_FIREPLACE
    s3[79, 14:24] = True
    p3[75, 22:34] = TILE_CLOUD
    s3[75, 34:42] = True
    p3[74, 36:40] = TILE_FREEZER
    p3[71, 26:36] = TILE_WATER
    s3[71, 20:26] = True
    p3[70, 22] = TILE_SPRING
    s3[63, 28:36] = True
    p3[62, 30] = TILE_FIREPLACE
    r, c, d = 59, 32, 1
    while r > 4:
        if (r // 4) % 3 == 0:
            p3[r, max(2, c - 4) : min(w - 3, c + 4) + 1] = TILE_CLOUD
        elif (r // 4) % 3 == 1:
            p3[r, max(2, c - 4) : min(w - 3, c + 4) + 1] = TILE_WATER
            s3[r, c] = True
        else:
            s3[r, max(2, c - 4) : min(w - 3, c + 4) + 1] = True
            p3[r - 1, max(2, c - 2) : min(w - 3, c + 2) + 1] = TILE_FREEZER
        r -= 4
        c = max(10, min(w - 11, c + d * 7))
        d *= -1
    towers.append(_pack(s3, p3, 18, c, "combo_room", "ood_handcrafted_cloud_water_gauntlet"))

    # 4. Wide horizontal blocks requiring lateral pathing around overhangs
    s4, p4 = _base(84, "ood_handcrafted_wide_block_pathing")
    r, c = 79, 33
    for step_i, block_r in enumerate((71, 55, 39, 23)):
        bx0 = 14 if step_i % 2 == 0 else 22
        bx1 = bx0 + 30
        s4[block_r : block_r + 2, bx0:bx1] = True
        # stepping stones up around open edge
        edge = bx0 - 4 if step_i % 2 == 0 else bx1 + 4
        for rr in range(block_r + 8, block_r - 5, -4):
            s4[rr, max(2, edge - 3) : min(w - 3, edge + 3) + 1] = True
        c = edge
    for rr in range(19, 3, -4):
        s4[rr, max(2, c - 4) : min(w - 3, c + 4) + 1] = True
    towers.append(_pack(s4, p4, 33, c, "freeform_constructive", "ood_handcrafted_wide_block_pathing"))
    return towers


def build_val_suite(
    out_path: Path = VAL_SUITE_PATH,
    seed: int = 999991,
    counts: dict[int, int] | None = None,
) -> list[LevelSpec]:
    """Freeze 128 unseen validation towers (32 per tier) into data/val_suite.npz using disjoint 'val' salt."""
    ensure_dirs()
    tier_counts = counts or {1: 32, 2: 32, 3: 32, 4: 32}
    gen = ProceduralTowerGenerator(seed=make_seed_sequence(seed, "val", 0))

    specs: list[LevelSpec] = []
    for tier in sorted(tier_counts):
        for k in range(tier_counts[tier]):
            specs.append(gen.generate_tower(tier=tier, name=f"val_t{tier}_{k:02d}"))

    _save_specs_npz(specs, out_path)
    return specs


def build_ood_val_suite(
    out_path: Path = VAL_OOD_PATH,
    seed: int = 888883,
    num_procgen: int = 24,
) -> list[LevelSpec]:
    """Freeze OOD validation suite: held-out width/height/density variants + 4 hand-crafted official-style towers."""
    ensure_dirs()
    gen = ProceduralTowerGenerator(
        seed=make_seed_sequence(seed, "ood_val", 0),
        randomize_width=True,
        min_width=56,
        max_width=72,
    )
    specs: list[LevelSpec] = []
    widths = (56, 60, 66, 72)
    for k in range(num_procgen):
        tier = 4 if (k % 3 != 0) else 3
        w = widths[k % len(widths)]
        h_target = 200 if k % 2 == 0 else 360
        specs.append(gen.generate_tower(tier=tier, target_height_tiles=h_target, name=f"ood_p{k:02d}_w{w}", width=w))
    specs.extend(_build_handcrafted_ood_towers())
    _save_specs_npz(specs, out_path)
    return specs


def load_ood_val_suite(path: Path = VAL_OOD_PATH) -> list[LevelSpec]:
    if not path.exists():
        return build_ood_val_suite(path)
    return load_val_suite(path)


def load_val_suite(path: Path = VAL_SUITE_PATH) -> list[LevelSpec]:
    if not path.exists():
        return build_val_suite(path)
    specs: list[LevelSpec] = []
    with np.load(path, allow_pickle=False) as z:
        n = int(z["num_levels"])
        for i in range(n):
            specs.append(
                LevelSpec(
                    solid=z[f"solid_{i}"].astype(np.bool_),
                    special=z[f"special_{i}"].astype(np.uint8),
                    min_cx=int(z[f"min_cx_{i}"]),
                    min_cy=int(z[f"min_cy_{i}"]),
                    spawn_xy=(float(z[f"spawn_xy_{i}"][0]), float(z[f"spawn_xy_{i}"][1])),
                    goal_rect=tuple(float(v) for v in z[f"goal_rect_{i}"].tolist()),  # type: ignore[arg-type]
                    world_bounds=tuple(float(v) for v in z[f"world_bounds_{i}"].tolist()),  # type: ignore[arg-type]
                    tier=int(z[f"tier_{i}"]),
                    chunk_ys=[float(v) for v in z[f"chunk_ys_{i}"].tolist()],
                    archetypes=[str(s) for s in z[f"archetypes_{i}"].tolist()],
                    infinite=False,
                    name=f"val_{i:02d}_t{int(z[f'tier_{i}'])}",
                )
            )
    return specs


if __name__ == "__main__":
    suite = build_val_suite()
    print(f"Saved {len(suite)} validation towers to {VAL_SUITE_PATH}")
