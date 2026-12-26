"""Phase 1 tests: synthetic special-tile physics, real-Godot parity, and MPS throughput."""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from alttco_zs.config import ALTTCO_GAME_DIR, GAME_EVAL_DIR, GODOT_BIN, OFFICIAL_LEVEL_PATH
from alttco_zs.eval.godot_sync import sync_eval_project
from alttco_zs.sim.constants import (
    BIT_JUMP,
    BIT_LEFT,
    BIT_RIGHT,
    CLOUD_ANIM_FRAMES,
    CLOUD_PASSABLE_THRESHOLD,
    FIXED_DT,
    FROZEN_TIME,
    SPRING_CD_FRAMES,
    SPRING_POWER,
    TILE_CLOUD,
    TILE_FIREPLACE,
    TILE_FREEZER,
    TILE_SIZE,
    TILE_SPRING,
    TILE_WATER,
    UNFROZEN_TIME,
    WATER_FREEZE_FRAMES,
)
from alttco_zs.sim.env_batch import ALTTCOBatchEnv
from alttco_zs.sim.export_official import export_official_level
from alttco_zs.sim.level_batch import LevelSpec


def _make_room(w: int = 30, h: int = 20, spawn_tile: tuple[int, int] = (5, 16)) -> LevelSpec:
    solid = np.zeros((h, w), dtype=np.bool_)
    solid[-1, :] = True  # floor at row h-1
    solid[:, 0] = True
    solid[:, -1] = True
    special = np.zeros((h, w), dtype=np.uint8)
    sx = (spawn_tile[0] + 0.5) * TILE_SIZE
    sy = (spawn_tile[1] + 0.5) * TILE_SIZE
    return LevelSpec(
        solid=solid,
        special=special,
        min_cx=0,
        min_cy=0,
        spawn_xy=(sx, sy),
        goal_rect=(26 * 8, 2 * 8, 28 * 8, 8 * 8),
        world_bounds=(0.0, float(w * TILE_SIZE), float(h * TILE_SIZE + 80)),
        name="synthetic",
    )


def _run_godot_trace(actions: list[int], timeout: float = 90.0) -> list[dict]:
    sync_eval_project(force=False)
    with tempfile.TemporaryDirectory(prefix="alttco_zs_parity_") as td:
        tdir = Path(td)
        replay_path = tdir / "replay.json"
        trace_path = tdir / "trace.csv"
        replay_path.write_text(json.dumps({"actions": actions}), encoding="utf-8")
        cmd = [
            GODOT_BIN,
            "--headless",
            "--fixed-fps",
            "60",
            "--path",
            str(GAME_EVAL_DIR),
            "--scene",
            "res://zs/zs_replay_harness.tscn",
            "--",
            "--replay",
            str(replay_path),
            "--trace-out",
            str(trace_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        assert res.returncode == 0, f"Godot failed: {res.stderr[:500]}"
        rows = []
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            p = line.split(",")
            rows.append(
                {
                    "frame": int(p[0]),
                    "x": float(p[1]),
                    "y": float(p[2]),
                    "vx": float(p[3]),
                    "vy": float(p[4]),
                    "is_frozen": bool(int(p[5])),
                    "on_floor": bool(int(p[6])),
                    "on_wall": bool(int(p[7])),
                    "freeze_stopped": bool(int(p[8])),
                    "freeze_time_left": float(p[9]),
                    "completed": bool(int(p[10])),
                    "mask": int(p[11]),
                }
            )
        return rows


def test_export_official_level():
    info = export_official_level(ALTTCO_GAME_DIR, OFFICIAL_LEVEL_PATH)
    assert OFFICIAL_LEVEL_PATH.exists()
    spec = LevelSpec.from_npz(OFFICIAL_LEVEL_PATH)
    assert spec.width >= 66 and spec.height >= 370
    assert int(spec.solid.sum()) == int(info["terrain_count"])
    assert info["special_counts"]["freezer_block"] == 180
    assert info["special_counts"]["cloud_block"] == 143
    assert info["special_counts"]["water_block"] == 100
    assert info["special_counts"]["fireplace"] == 15
    assert info["special_counts"]["spring"] == 11


def test_synthetic_jump_short_hop_and_coyote():
    spec = _make_room()
    env = ALTTCOBatchEnv([spec], device="cpu")
    # Settle onto floor
    for _ in range(15):
        env.step_physics_frame(torch.tensor([0]))
    assert bool(env.on_floor[0])
    floor_y = float(env.y[0])

    # Full jump height should reach ~45 px above floor
    min_y_full = floor_y
    for f in range(45):
        env.step_physics_frame(torch.tensor([BIT_JUMP]))
        min_y_full = min(min_y_full, float(env.y[0]))
    full_h = floor_y - min_y_full
    assert 40.0 <= full_h <= 52.0, f"Unexpected full jump height: {full_h}"

    # Short-hop (release after 3 frames) should be much lower
    env.reset()
    for _ in range(15):
        env.step_physics_frame(torch.tensor([0]))
    min_y_short = float(env.y[0])
    for f in range(35):
        a = BIT_JUMP if f < 3 else 0
        env.step_physics_frame(torch.tensor([a]))
        min_y_short = min(min_y_short, float(env.y[0]))
    short_h = floor_y - min_y_short
    assert short_h < full_h * 0.55, f"Short hop not cut: short={short_h}, full={full_h}"


def test_synthetic_water_cloud_spring_fireplace_freezer():
    # 1. Freezer -> triggers freeze (5s) -> hits water -> water becomes solid for 4s
    spec = _make_room(w=30, h=20, spawn_tile=(4, 17))
    spec.special[17, 7] = TILE_FREEZER
    spec.special[18, 10] = TILE_WATER
    env = ALTTCOBatchEnv([spec], device="cpu")
    for _ in range(10):
        env.step_physics_frame(torch.tensor([0]))
    for _ in range(35):
        env.step_physics_frame(torch.tensor([BIT_RIGHT]))
    assert bool(env.is_frozen[0]), "Freezer block did not freeze player"
    assert env.freeze_timer[0].item() <= FROZEN_TIME
    # Keep sliding into water block
    water_solid_seen = False
    for _ in range(40):
        env.step_physics_frame(torch.tensor([0]))
        if env.water_frozen[0, 18, 10].item() > 0:
            water_solid_seen = True
    assert water_solid_seen, "Frozen player did not freeze water_block"

    # 2. Cloud block: solid by default, poofs when entered while frozen
    spec_c = _make_room(w=30, h=20, spawn_tile=(4, 17))
    spec_c.special[17, 6] = TILE_FREEZER
    spec_c.special[18, 9] = TILE_CLOUD
    env_c = ALTTCOBatchEnv([spec_c], device="cpu")
    for _ in range(10):
        env_c.step_physics_frame(torch.tensor([0]))
    cloud_poofed = False
    for _ in range(55):
        env_c.step_physics_frame(torch.tensor([BIT_RIGHT]))
        if env_c.cloud_poof[0, 18, 9].item() > CLOUD_PASSABLE_THRESHOLD:
            cloud_poofed = True
    assert cloud_poofed, "Frozen player did not poof cloud_block"
    # Wait past animation
    for _ in range(CLOUD_ANIM_FRAMES + 5):
        env_c.step_physics_frame(torch.tensor([0]))
    assert env_c.cloud_poof[0, 18, 9].item() == 0.0

    # 3. Spring: launches vy = -400 and enters 1s cooldown
    spec_s = _make_room(w=30, h=20, spawn_tile=(4, 17))
    spec_s.special[18, 7] = TILE_SPRING
    env_s = ALTTCOBatchEnv([spec_s], device="cpu")
    for _ in range(10):
        env_s.step_physics_frame(torch.tensor([0]))
    launched = False
    for _ in range(40):
        env_s.step_physics_frame(torch.tensor([BIT_RIGHT]))
        if env_s.vy[0].item() <= SPRING_POWER + 5.0:
            launched = True
            assert env_s.spring_cd[0, 18, 7].item() >= SPRING_CD_FRAMES - 1
            break
    assert launched, "Spring did not launch player"

    # 4. Fireplace: thaws frozen player, pauses timer, restarts 15s on exit
    spec_f = _make_room(w=30, h=20, spawn_tile=(4, 17))
    spec_f.special[17, 7] = TILE_FREEZER
    spec_f.special[18, 12] = TILE_FIREPLACE
    env_f = ALTTCOBatchEnv([spec_f], device="cpu")
    for _ in range(10):
        env_f.step_physics_frame(torch.tensor([0]))
    thawed_by_fp = False
    for _ in range(80):
        env_f.step_physics_frame(torch.tensor([BIT_RIGHT]))
        if bool(env_f.in_fireplace[0]):
            assert not bool(env_f.is_frozen[0]), "Fireplace should thaw frozen player"
            assert bool(env_f.freeze_timer_stopped[0]), "Fireplace should stop freeze timer"
            thawed_by_fp = True
            break
    assert thawed_by_fp, "Player never entered fireplace"
    # Walk RIGHT out of fireplace (away from freezer block at tile 7) -> timer resumes at 15s
    for _ in range(45):
        env_f.step_physics_frame(torch.tensor([BIT_RIGHT]))
    assert not bool(env_f.in_fireplace[0])
    assert not bool(env_f.freeze_timer_stopped[0])
    assert env_f.freeze_timer[0].item() > UNFROZEN_TIME - 1.0


@pytest.mark.skipif(not Path(GODOT_BIN).exists(), reason="Godot binary not available")
def test_real_godot_parity_official_level():
    export_official_level(ALTTCO_GAME_DIR, OFFICIAL_LEVEL_PATH)
    spec = LevelSpec.from_npz(OFFICIAL_LEVEL_PATH)

    # Tape 1: run right, jump, short-hop, run left, jump (~6 seconds = 360 frames)
    tape_move = (
        [0] * 15
        + [BIT_RIGHT] * 30
        + [BIT_RIGHT | BIT_JUMP] * 18
        + [BIT_RIGHT] * 30
        + [BIT_LEFT] * 25
        + [BIT_LEFT | BIT_JUMP] * 4
        + [BIT_LEFT] * 35
        + [BIT_RIGHT | BIT_JUMP] * 20
        + [BIT_RIGHT] * 40
        + [0] * 143
    )

    godot_rows = _run_godot_trace(tape_move)
    env = ALTTCOBatchEnv([spec], device="cpu")

    # Compare frame by frame (note: Godot trace index 0 is after first physics tick)
    max_dx = 0.0
    max_dy = 0.0
    state_agree = 0
    for i, a in enumerate(tape_move):
        if i >= len(godot_rows):
            break
        env.step_physics_frame(torch.tensor([a]))
        g = godot_rows[i]
        dx = abs(float(env.x[0]) - g["x"])
        dy = abs(float(env.y[0]) - g["y"])
        max_dx = max(max_dx, dx)
        max_dy = max(max_dy, dy)
        if bool(env.is_frozen[0]) == g["is_frozen"] and bool(env.on_floor[0]) == g["on_floor"]:
            state_agree += 1

    agree_pct = state_agree / len(godot_rows)
    assert max_dx <= 3.0, f"Horizontal parity drift too large: {max_dx:.3f} px"
    assert max_dy <= 3.0, f"Vertical parity drift too large: {max_dy:.3f} px"
    assert agree_pct >= 0.96, f"State agreement too low: {agree_pct:.3f}"


@pytest.mark.skipif(not Path(GODOT_BIN).exists(), reason="Godot binary not available")
def test_real_godot_parity_freeze_timeout_and_slide():
    spec = LevelSpec.from_npz(OFFICIAL_LEVEL_PATH)
    # Wait past 15s unfrozen timeout (900 frames) then observe frozen slide & wall bounce
    tape_freeze = [BIT_RIGHT] * 20 + [0] * 940 + [BIT_LEFT] * 40
    godot_rows = _run_godot_trace(tape_freeze)
    env = ALTTCOBatchEnv([spec], device="cpu")

    frozen_agree = 0
    max_dx_pre = 0.0
    for i, a in enumerate(tape_freeze):
        if i >= len(godot_rows):
            break
        env.step_physics_frame(torch.tensor([a]))
        g = godot_rows[i]
        if bool(env.is_frozen[0]) == g["is_frozen"]:
            frozen_agree += 1
        if i < 880:
            max_dx_pre = max(max_dx_pre, abs(float(env.x[0]) - g["x"]))
    assert frozen_agree / len(godot_rows) >= 0.98
    assert max_dx_pre <= 3.0
    # Both should be frozen around frame 920
    assert bool(godot_rows[920]["is_frozen"]) is True


def test_mps_throughput_benchmark():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    spec = LevelSpec.from_npz(OFFICIAL_LEVEL_PATH)
    B = 256
    env = ALTTCOBatchEnv([spec] * B, device=device)
    actions = torch.randint(0, 8, (B,), device=device)
    # Warmup
    for _ in range(5):
        env.step(actions, frame_skip=2)
    if device == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    steps = 40
    for _ in range(steps):
        env.step(actions, frame_skip=2)
    if device == "mps":
        torch.mps.synchronize()
    dt = time.perf_counter() - t0
    phys_fps = (B * steps * 2) / dt
    print(f"\n[{device}] B={B} throughput: {phys_fps:,.0f} physics FPS ({dt:.3f}s for {steps} 30Hz steps)")
    assert phys_fps > 5_000.0
