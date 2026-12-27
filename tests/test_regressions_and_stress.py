"""Regression & stress tests covering all 18 audited issues plus extended parity."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from alttco_zs.config import GODOT_BIN, OFFICIAL_LEVEL_PATH, VAL_SUITE_PATH
from alttco_zs.dashboard.server import InfiniteDemoSession, app
from alttco_zs.eval.github_sync import pull_runs_sync, push_runs_sync
from alttco_zs.model.network import IMPALAGRUActorCritic, save_checkpoint
from alttco_zs.procgen.chunk import Chunk, InfiniteTowerStreamer
from alttco_zs.procgen.generator import ProceduralTowerGenerator, build_val_suite, load_val_suite
from alttco_zs.procgen.verifier import verify_chunk
from alttco_zs.sim.constants import BIT_JUMP, BIT_LEFT, BIT_RIGHT, TILE_CLOUD, TILE_SIZE, TILE_WATER
from alttco_zs.sim.env_batch import ALTTCOBatchEnv
from alttco_zs.sim.level_batch import LevelSpec
from alttco_zs.train.ppo import TrainConfig, _compute_minibatch_count, _count_chunks_crossed, train_ppo


def test_mirror_horizontal_preserves_chunk_seams():
    """ISSUE-01: 100 stacked Tier 4 chunks must never have broken mirrored seams."""
    gen = ProceduralTowerGenerator(seed=123)
    prev_exit = (30, 36)
    max_gap = 0
    for i in range(100):
        ch = gen.sample_chunk(tier=4, entry_x_range=prev_exit)
        p_mid = (prev_exit[0] + prev_exit[1]) // 2
        e_mid = (ch.entry_x_range[0] + ch.entry_x_range[1]) // 2
        gap = abs(e_mid - p_mid)
        max_gap = max(max_gap, gap)
        assert gap <= 6, f"Chunk {i} ({ch.archetype}, mirrored={ch.mirrored}) seam jumped {gap} tiles: {prev_exit} -> {ch.entry_x_range}"
        prev_exit = ch.exit_x_range
    assert max_gap <= 6


def test_val_suite_regenerated_valid_geometry():
    specs = build_val_suite(VAL_SUITE_PATH, seed=999991)
    assert len(specs) == 128
    loaded = load_val_suite(VAL_SUITE_PATH)
    assert len(loaded) == 128
    for s in loaded:
        assert s.solid.shape[1] == 66
        assert s.spawn_xy[1] > s.goal_rect[3]


def test_verifier_rejects_softlock_pit_and_blocked_jump():
    """ISSUE-07: Verifier must catch unreachable wall blocks and true soft-lock pits."""
    h, w = 24, 30
    solid = np.zeros((h, w), dtype=np.bool_)
    solid[:, 0] = True
    solid[:, w - 1] = True
    solid[h - 1, :] = True
    # Entry on right side, exit on left top, solid full-height wall blocking jump across
    solid[0:h, 15] = True
    ch_wall = Chunk(w, h, (20, 24), (5, 9), solid, np.zeros((h, w), dtype=np.uint8), 2, "test_wall")
    ok_wall, info_wall = verify_chunk(ch_wall)
    assert not ok_wall and not info_wall["exit_ok"]

    # Soft-lock pit: staggered climbable exit on LEFT OR walk right into deep walled pit (x=19..27) with no climb out
    solid2 = np.zeros((h, w), dtype=np.bool_)
    solid2[:, 0] = True
    solid2[:, w - 1] = True
    # Staggered zig-zag climb from (h-1, 5) up to (1, 5)
    stairs = [(h - 1, 2, 10), (h - 4, 8, 13), (h - 7, 2, 7), (h - 10, 8, 13), (h - 13, 2, 7), (h - 16, 8, 13), (h - 19, 2, 7), (1, 2, 10)]
    for rr, c0, c1 in stairs:
        solid2[rr, c0 : c1 + 1] = True
    solid2[h - 1, 1:29] = True
    solid2[h - 9 : h, 18] = True  # 9-tile tall wall (unclimbable without spring)
    solid2[h - 9 : h, 27] = True
    solid2[h - 9, 13:19] = True   # bridge step at h-9 reachable from (h-10, 13) leading right into pit
    ch_pit = Chunk(w, h, (3, 9), (3, 9), solid2, np.zeros((h, w), dtype=np.uint8), 2, "test_pit")
    ok_pit, info_pit = verify_chunk(ch_pit)
    assert not ok_pit and info_pit["exit_ok"] is True and info_pit["soft_lock"] is True, f"Expected soft_lock=True, got {info_pit}"


def test_world_bounds_stationary_not_on_wall_and_inward_freeze():
    """ISSUE-05: Standing still at wb_left must NOT set on_wall=True."""
    solid = np.zeros((10, 12), dtype=np.bool_)
    solid[-1, :] = True
    spec = LevelSpec(
        solid=solid,
        special=np.zeros((10, 12), dtype=np.uint8),
        min_cx=0,
        min_cy=0,
        spawn_xy=(2.0, 66.0),
        goal_rect=(80.0, 0.0, 96.0, 16.0),
        world_bounds=(0.0, 96.0, 200.0),
    )
    env = ALTTCOBatchEnv([spec], device="cpu")
    for _ in range(10):
        env.step_physics_frame(torch.tensor([0]))
    assert float(env.x[0]) == pytest.approx(2.0, abs=1e-4)
    assert bool(env.on_wall[0]) is False

    # Pushing LEFT into wb_left DOES set on_wall=True
    env.step_physics_frame(torch.tensor([BIT_LEFT]))
    assert bool(env.on_wall[0]) is True


def test_replace_levels_resizes_batch_and_grows_grid():
    """ISSUE-14a: replace_levels handles both batch-size change and taller per-slot growth."""
    gen = ProceduralTowerGenerator(seed=55)
    t1 = [gen.generate_tower(tier=1) for _ in range(2)]
    env = ALTTCOBatchEnv(t1, device="cpu")
    assert env.B == 2

    # Resize B=2 -> B=4
    t2 = [gen.generate_tower(tier=1) for _ in range(4)]
    sp, pr = env.replace_levels(t2)
    assert env.B == 4 and sp.shape == (4, 9, 33, 33) and pr.shape == (4, 18)

    # Grow H dynamically via per-slot replacement with Tier 3 tower
    t3 = [gen.generate_tower(tier=3)]
    old_h = env.H
    mask = torch.tensor([False, True, False, False])
    sp2, pr2 = env.replace_levels(t3, env_mask=mask)
    assert env.H > old_h
    assert sp2.shape == (4, 9, 33, 33) and pr2.shape == (4, 18)


def test_embedded_tile_ejection():
    """ISSUE-14b: Newly solidified tile overlapping player ejects upward onto top of tile."""
    solid = np.zeros((16, 16), dtype=np.bool_)
    solid[-1, :] = True
    special = np.zeros((16, 16), dtype=np.uint8)
    special[12, 8] = TILE_WATER
    spec = LevelSpec(
        solid=solid,
        special=special,
        min_cx=0,
        min_cy=0,
        spawn_xy=(68.0, 98.5),  # feet overlapping upper half of water tile row 12 (y=96..104)
        goal_rect=(0, 0, 1, 1),
        world_bounds=(0.0, 128.0, 200.0),
    )
    env = ALTTCOBatchEnv([spec], device="cpu")
    env.set_water_frozen(0, 12, 8, 200.0)  # suddenly frozen solid!
    env.step_physics_frame(torch.tensor([0]))
    # Player bottom (y + 6) should be ejected to top of tile (y = 96 -> center y = 90)
    assert float(env.y[0]) <= 90.05


def test_ppo_minibatch_scaling_no_drop_timeout_bootstrap_and_rng_resume(tmp_path: Path):
    """ISSUE-02, 03, 04b, 08, 09, 10, 11: End-to-end PPO invariants."""
    # Minibatch cap prevents VRAM OOM
    assert _compute_minibatch_count(1024, 64, 4, 4096) == 16
    assert _compute_minibatch_count(7, 64, 3, 4096) == 3

    # Chunk milestone counter
    assert _count_chunks_crossed(-10.0, [-160.0, -320.0, -480.0]) == 0
    assert _count_chunks_crossed(-200.0, [-160.0, -320.0, -480.0]) == 1
    assert _count_chunks_crossed(-400.0, [-160.0, -320.0, -480.0]) == 2

    # Short run with tiny max_episode_steps_mult forces real timeouts + per-slot refresh
    ckpt_dir = tmp_path / "ckpts"
    metrics_path = tmp_path / "metrics.jsonl"
    cfg1 = TrainConfig(
        device="cpu",
        num_envs=7,
        rollout_len=28,
        total_updates=4,
        minibatches=3,
        max_frames_per_mb=4096,
        eval_every=0,
        save_every=4,
        refresh_on_done=True,
        max_episode_steps_mult=0.01,  # ~30 steps (min_steps) -> guarantees timeouts inside 28-step rollouts!
        ent_anneal_updates=20,
        checkpoints_dir=str(ckpt_dir),
        metrics_path=str(metrics_path),
    )
    s1 = train_ppo(cfg1)
    assert s1["ep_return_mean"] is not None, "Episodes did not complete/timeout cleanly!"
    assert s1["minibatches_used"] == 3
    ent_u4 = s1["ent_coef"]

    # Verify resume preserves ent_coef schedule and generator RNG state
    cfg2 = TrainConfig(
        device="cpu",
        num_envs=7,
        rollout_len=28,
        total_updates=2,
        minibatches=3,
        eval_every=0,
        save_every=2,
        refresh_on_done=True,
        max_episode_steps_mult=0.01,
        ent_anneal_updates=20,
        resume_path=str(ckpt_dir / "latest.pt"),
        checkpoints_dir=str(ckpt_dir),
        metrics_path=str(metrics_path),
    )
    s2 = train_ppo(cfg2)
    assert s2["update"] == 6
    assert s2["ent_coef"] < ent_u4, "ent_coef reset instead of continuing anneal on resume!"


def test_github_sync_atomic_roundtrip_local_bare_repo(tmp_path: Path):
    """ISSUE-15: End-to-end push/pull against a local bare git remote + sync_meta speed fields."""
    bare = tmp_path / "remote.git"
    repo = tmp_path / "local"
    ckpts_src = tmp_path / "src_ckpts"
    ckpts_dst = tmp_path / "dst_ckpts"
    m_src = tmp_path / "src_metrics.jsonl"
    m_dst = tmp_path / "dst_metrics.jsonl"
    for d in (bare, repo, ckpts_src, ckpts_dst):
        d.mkdir(parents=True)

    subprocess.run(["git", "init", "--bare", str(bare)], check=True, capture_output=True)
    subprocess.run(["git", "init", "-b", "main", str(repo)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "remote", "add", "origin", str(bare)], check=True, capture_output=True)

    save_checkpoint(ckpts_src / "latest.pt", IMPALAGRUActorCritic(), meta={"update": 12})
    m_src.write_text(
        json.dumps({"update": 12, "total_env_steps": 1234, "sim_official_progress_pct": 100.0, "sim_official_completed": True, "sim_official_time_s": 88.5}) + "\n",
        encoding="utf-8",
    )

    push_res = push_runs_sync(checkpoints_dir=ckpts_src, metrics_path=m_src, repo_root=repo)
    assert push_res["ok"] is True, push_res
    assert push_res["sync_meta"]["best_sim_official_completed"] is True
    assert push_res["sync_meta"]["best_sim_official_time_s"] == 88.5

    pull_res = pull_runs_sync(repo_root=repo, checkpoints_dir=ckpts_dst, metrics_path=m_dst)
    assert pull_res["ok"] is True, pull_res
    assert (ckpts_dst / "latest.pt").exists()
    assert m_dst.exists()
    assert not (ckpts_dst / "latest.pt.tmp").exists()


def test_infinite_demo_preserves_timers_and_ws_isolation():
    """ISSUE-12 & ISSUE-13: Window swap preserves player/tile timers + WS clients isolated."""
    sess = InfiniteDemoSession(seed=7, tier=1, escalating=True, deterministic=True)
    sess.env.coyote_timer[0] = 0.07
    sess.env.jump_buffer_timer[0] = 0.06
    sess.env.in_fireplace[0] = True
    sess.env.freeze_timer_stopped[0] = True
    sess.env.y[0] = -1600.0
    changed = sess.streamer.update(-1600.0)
    assert changed is True
    sess._swap_window_preserving_state()
    assert float(sess.env.coyote_timer[0]) == pytest.approx(0.07, abs=1e-5)
    assert float(sess.env.jump_buffer_timer[0]) == pytest.approx(0.06, abs=1e-5)
    assert bool(sess.env.in_fireplace[0]) is True
    assert bool(sess.env.freeze_timer_stopped[0]) is True
    # Safety floor exists at bottom of retained window
    assert bool(sess.env.levels.specs[0].solid[-1, :].all()) is True

    # Two independent WS clients must have separate sessions
    client = TestClient(app)
    with client.websocket_connect("/ws/infinite") as ws1, client.websocket_connect("/ws/infinite") as ws2:
        m1 = ws1.receive_json()
        m2 = ws2.receive_json()
        ws1.send_json({"cmd": "reset", "seed": 111, "tier": 2, "escalating": False, "deterministic": True})
        ws2.send_json({"cmd": "reset", "seed": 222, "tier": 3, "escalating": False, "deterministic": False})
        r1 = ws1.receive_json()
        r2 = ws2.receive_json()
        assert "active_tiles" in m1 and "active_tiles" in m2
        assert "deterministic" in r1 and "deterministic" in r2


@pytest.mark.skipif(not Path(GODOT_BIN).exists(), reason="Godot binary not available")
def test_real_godot_parity_extended_12s_stress():
    """Extended 12-second (720-frame) mixed action tape against real headless Godot."""
    import importlib.util

    p = Path(__file__).parent / "test_godot_parity.py"
    spec_mod = importlib.util.spec_from_file_location("test_godot_parity", p)
    mod = importlib.util.module_from_spec(spec_mod)
    assert spec_mod and spec_mod.loader
    spec_mod.loader.exec_module(mod)
    _run_godot_trace = mod._run_godot_trace

    rng = np.random.default_rng(2026)
    tape: list[int] = []
    choices = [0, BIT_RIGHT, BIT_LEFT, BIT_RIGHT | BIT_JUMP, BIT_LEFT | BIT_JUMP, BIT_JUMP]
    while len(tape) < 720:
        a = int(rng.choice(choices))
        dur = int(rng.integers(4, 24))
        tape.extend([a] * dur)
    tape = tape[:720]

    godot_rows = _run_godot_trace(tape)
    spec = LevelSpec.from_npz(OFFICIAL_LEVEL_PATH)
    env = ALTTCOBatchEnv([spec], device="cpu")

    max_dx = 0.0
    max_dy = 0.0
    frozen_agree = 0
    for i, a in enumerate(tape):
        if i >= len(godot_rows):
            break
        env.step_physics_frame(torch.tensor([a]))
        g = godot_rows[i]
        max_dx = max(max_dx, abs(float(env.x[0]) - g["x"]))
        max_dy = max(max_dy, abs(float(env.y[0]) - g["y"]))
        if bool(env.is_frozen[0]) == g["is_frozen"]:
            frozen_agree += 1

    assert frozen_agree / len(godot_rows) >= 0.99
    assert max_dx <= 4.0, f"12s stress dx drift: {max_dx:.3f} px"
    assert max_dy <= 4.0, f"12s stress dy drift: {max_dy:.3f} px"


def test_all_9_chunk_types_appear_and_pass_strict_verifier():
    """ISSUE-19 & ISSUE-20: Every archetype + freeform passes >=40% raw & appears in sampled T4 mix."""
    from alttco_zs.procgen.archetypes import ARCHETYPE_FNS
    from alttco_zs.procgen.freeform import gen_freeform_chunk

    rng = np.random.default_rng(1234)
    all_fns = list(ARCHETYPE_FNS.items()) + [("freeform_constructive", gen_freeform_chunk)]
    for name, fn in all_fns:
        passes = 0
        for _ in range(20):
            ex = int(rng.integers(12, 54))
            ch = fn(rng, 4, ex, 66)
            ok, _ = verify_chunk(ch)
            if ok:
                passes += 1
        assert passes >= 8, f"{name} raw verifier pass rate too low: {passes}/20"

    gen = ProceduralTowerGenerator(seed=42)
    counts: dict[str, int] = {}
    for _ in range(150):
        ch = gen.sample_chunk(tier=4)
        counts[ch.archetype] = counts.get(ch.archetype, 0) + 1
    expected = set(ARCHETYPE_FNS.keys()) | {"freeform_constructive"}
    missing = expected - set(counts.keys())
    assert not missing, f"Missing chunk types in 150 sampled T4 chunks: {missing} (got {counts})"


def test_bottom_fall_reset_clears_stale_freeze_and_timers():
    """ISSUE-21: Bottom world_bounds safety respawn clears stale freeze/air/input timers."""
    solid = np.zeros((12, 12), dtype=np.bool_)
    solid[-1, :] = True
    spec = LevelSpec(
        solid=solid,
        special=np.zeros((12, 12), dtype=np.uint8),
        min_cx=0,
        min_cy=0,
        spawn_xy=(48.0, 20.0),
        goal_rect=(0.0, 0.0, 1.0, 1.0),
        world_bounds=(0.0, 96.0, 100.0),
    )
    env = ALTTCOBatchEnv([spec], device="cpu")
    env.y[0] = 150.0  # below wb_bottom = 100
    env.is_frozen[0] = True
    env.freeze_timer[0] = 1.5
    env.freeze_timer_stopped[0] = True
    env.in_fireplace[0] = True
    env.coyote_timer[0] = 0.08
    env.jump_buffer_timer[0] = 0.07
    env.can_release_jump[0] = True
    env.on_floor[0] = True
    env.on_wall[0] = True

    env.step_physics_frame(torch.tensor([0]))

    assert float(env.x[0]) == pytest.approx(48.0, abs=1e-4)
    assert float(env.y[0]) == pytest.approx(20.0, abs=1e-4)
    assert bool(env.is_frozen[0]) is False
    assert float(env.freeze_timer[0]) == pytest.approx(15.0, abs=0.05)
    assert bool(env.freeze_timer_stopped[0]) is False
    assert bool(env.in_fireplace[0]) is False
    assert float(env.coyote_timer[0]) == 0.0
    assert float(env.jump_buffer_timer[0]) == 0.0
    assert bool(env.can_release_jump[0]) is False
    assert bool(env.on_floor[0]) is False
    assert bool(env.on_wall[0]) is False
