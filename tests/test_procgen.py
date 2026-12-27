"""Phase 2 tests: procgen archetypes, freeform, verifier, infinite streamer, val suite."""

from __future__ import annotations

import numpy as np

from alttco_zs.config import VAL_SUITE_PATH
from alttco_zs.procgen.archetypes import ARCHETYPE_NAMES
from alttco_zs.procgen.chunk import InfiniteTowerStreamer
from alttco_zs.procgen.generator import ProceduralTowerGenerator, build_val_suite, load_val_suite
from alttco_zs.procgen.verifier import verify_chunk
from alttco_zs.procgen.visualize import render_archetype_contact_sheet
from alttco_zs.sim.env_batch import ALTTCOBatchEnv
import torch


def test_all_archetypes_and_freeform_pass_verifier():
    gen = ProceduralTowerGenerator(seed=777)
    names = list(ARCHETYPE_NAMES) + ["freeform_constructive"]
    for name in names:
        for _ in range(15):
            ch = gen.sample_chunk(tier=4, archetype=name)
            ok, info = verify_chunk(ch)
            assert ok, f"Chunk failed verifier: {name} -> {info}"
            assert ch.width_tiles == 66
            assert ch.height_tiles >= 18


def test_stacked_towers_playable_in_sim():
    gen = ProceduralTowerGenerator(seed=101)
    towers = [gen.generate_tower(tier=t) for t in (1, 2, 3, 4)]
    env = ALTTCOBatchEnv(towers, device="cpu")
    for _ in range(30):
        sp, pr, done = env.step(torch.randint(0, 8, (4,)), frame_skip=2)
        assert sp.shape == (4, 9, 33, 33)
        assert pr.shape == (4, 18)
        assert not torch.isnan(sp).any()
        assert not torch.isnan(pr).any()


def test_infinite_tower_streamer_advances():
    gen = ProceduralTowerGenerator(seed=55)
    streamer = InfiniteTowerStreamer(
        chunk_factory=lambda tier, ex: gen.sample_chunk(tier=tier, entry_x_range=ex),
        tier=1,
        escalating=True,
    )
    init_count = streamer.chunks_generated
    spec0 = streamer.build_level_spec()
    assert spec0.infinite is True
    # Simulate climbing far upward (negative y)
    changed = streamer.update(player_y=-1600.0)
    assert changed is True
    assert streamer.chunks_generated > init_count
    assert streamer.chunks_cleared > 0
    spec1 = streamer.build_level_spec(include_base_floor=False)
    assert spec1.infinite is True
    assert spec1.solid.shape[1] == 66


def test_build_and_load_val_suite():
    specs = build_val_suite(VAL_SUITE_PATH, seed=999991)
    assert len(specs) == 128
    loaded = load_val_suite(VAL_SUITE_PATH)
    assert len(loaded) == 128
    tiers = [s.tier for s in loaded]
    assert tiers.count(1) == 32
    assert tiers.count(2) == 32
    assert tiers.count(3) == 32
    assert tiers.count(4) == 32


def test_contact_sheet_renders():
    img = render_archetype_contact_sheet(seed=42, tier=4, scale=2)
    assert img.width > 300 and img.height > 150
