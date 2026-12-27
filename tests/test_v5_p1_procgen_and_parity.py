"""Phase 8 (v5 Stage P1) tests: procgen grammar, oracle, potential shaping, PopArt, PLR, OOD val, S1/S2/E5 parity."""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from alttco_zs.config import EVALS_DIR, GAME_EVAL_DIR, GODOT_BIN, OFFICIAL_LEVEL_PATH, VAL_OOD_PATH, VAL_SUITE_PATH
from alttco_zs.eval.godot_sync import sync_eval_project
from alttco_zs.eval.sim_eval import eval_ood_suite, eval_val_suite
from alttco_zs.model.network import IMPALAGRUActorCritic
from alttco_zs.procgen.generator import (
    ProceduralTowerGenerator,
    build_ood_val_suite,
    load_ood_val_suite,
    load_val_suite,
)
from alttco_zs.procgen.oracle import audit_verifier_false_positives, solve_chunk_oracle
from alttco_zs.sim.constants import (
    BIT_JUMP,
    BIT_LEFT,
    BIT_RIGHT,
    CLOUD_ANIM_FRAMES,
    TILE_CLOUD,
    TILE_FIREPLACE,
    TILE_FREEZER,
    TILE_SIZE,
    TILE_SPRING,
    TILE_WATER,
)
from alttco_zs.sim.domain_rand import DomainRandConfig
from alttco_zs.sim.env_batch import ALTTCOBatchEnv
from alttco_zs.sim.level_batch import LevelSpec
from alttco_zs.train.plr import PrioritizedLevelReplay
from alttco_zs.train.ppo import TrainConfig, train_ppo
from alttco_zs.train.value_norm import PopArtNormalizer


def test_procgen_grammar_official_densities_and_width_rand():
    gen = ProceduralTowerGenerator(seed=2025, randomize_width=False)
    total_rows = 0
    counts = {TILE_WATER: 0, TILE_FIREPLACE: 0, TILE_FREEZER: 0, TILE_CLOUD: 0, TILE_SPRING: 0}
    for _ in range(20):
        t4 = gen.generate_tower(tier=4, target_height_tiles=160)
        total_rows += t4.height
        for tid in counts:
            counts[tid] += int((t4.special == tid).sum())
    per_100 = {k: v * 100.0 / total_rows for k, v in counts.items()}
    print("\nT4 special densities / 100 rows:", per_100)
    assert per_100[TILE_FREEZER] >= 20.0, f"Freezer density too low: {per_100}"
    assert per_100[TILE_CLOUD] >= 18.0, f"Cloud density too low: {per_100}"
    assert per_100[TILE_WATER] >= 12.0, f"Water density too low: {per_100}"
    assert per_100[TILE_FIREPLACE] >= 1.8, f"Fireplace density too low: {per_100}"

    # Width randomization [56, 72] and playability in ALTTCOBatchEnv
    gen_w = ProceduralTowerGenerator(seed=333, randomize_width=True, min_width=56, max_width=72)
    towers = [gen_w.generate_tower(tier=3, target_height_tiles=60) for _ in range(12)]
    widths = {t.width for t in towers}
    assert all(56 <= w <= 72 for w in widths)
    assert len(widths) >= 4
    env = ALTTCOBatchEnv(towers, device="cpu")
    sp, pr, _ = env.step(torch.zeros(12, dtype=torch.long))
    assert not torch.isnan(sp).any() and not torch.isnan(pr).any()


def test_sim_oracle_solves_chunks_and_records_par_times():
    gen = ProceduralTowerGenerator(seed=404)
    ch_t1 = gen.sample_chunk(tier=1, archetype="platform_climb")
    res = solve_chunk_oracle(ch_t1, max_macro_steps=28, beam_width=18, device="cpu")
    assert "solved" in res and "par_seconds" in res and "progress_pct" in res
    assert res["progress_pct"] >= 30.0
    if res["solved"]:
        assert res["par_seconds"] is not None and res["par_seconds"] > 0.0

    audit = audit_verifier_false_positives(gen, tier=1, n_chunks=4, max_macro_steps=22, beam_width=14)
    assert audit["n_chunks"] == 4
    assert 0.0 <= audit["false_positive_rate"] <= 1.0


def test_potential_shaping_and_popart_value_preservation(tmp_path: Path):
    torch.manual_seed(17)
    model = IMPALAGRUActorCritic(gru_hidden=64, cnn_widths=(16, 32, 32))
    h = torch.randn(5, 64)
    norm = PopArtNormalizer(beta=0.5)
    with torch.no_grad():
        pred_before = norm.denormalize(model.critic(h))
    targets = torch.tensor([10.0, 25.0, 40.0, 80.0, 120.0])
    norm.update(targets, model.critic)
    with torch.no_grad():
        pred_after = norm.denormalize(model.critic(h))
    assert torch.allclose(pred_before, pred_after, atol=1e-4)

    # End-to-end short PPO run with potential shaping + PopArt + PLR + width rand
    cfg = TrainConfig(
        device="cpu",
        num_envs=8,
        rollout_len=16,
        total_updates=2,
        minibatches=2,
        ppo_epochs=1,
        gamma=0.997,
        potential_shaping_coef=0.05,
        use_popart=True,
        use_plr=True,
        plr_capacity=32,
        plr_replay_prob=0.5,
        randomize_tower_width=True,
        eval_every=0,
        save_every=2,
        sync_interval_minutes=0.0,
        async_procgen=False,
        init_tower_pool_size=4,
        gru_hidden=64,
        cnn_widths=(16, 32, 32),
        checkpoints_dir=str(tmp_path / "ckpt"),
        metrics_path=str(tmp_path / "metrics.jsonl"),
        status_path=str(tmp_path / "status.json"),
    )
    s = train_ppo(cfg)
    assert math.isfinite(float(s["value_norm_sigma"])) and float(s["value_norm_sigma"]) > 0.0
    assert int(s["plr_buffer_size"]) > 0
    assert math.isfinite(float(s["vf_loss"]))


def test_plr_prioritizes_higher_regret_and_replays():
    gen = ProceduralTowerGenerator(seed=515)
    plr = PrioritizedLevelReplay(capacity=4, replay_prob=1.0, staleness_coef=0.0, temperature=0.25, min_buffer_size=2, seed=9)
    specs = [gen.generate_tower(tier=1, target_height_tiles=40, name=f"lvl_{i}") for i in range(5)]
    for i, sp in enumerate(specs):
        plr.add(sp, score=float(i * 10.0), current_update=1)
    assert len(plr) == 4  # evicted lowest score (lvl_0)
    assert plr.should_replay()
    picks = [plr.sample(current_update=2)[1].name for _ in range(40)]
    assert picks.count("lvl_4") > picks.count("lvl_1")


def test_expanded_val_ood_suite_and_per_chunk_archetype_metrics():
    if not VAL_SUITE_PATH.exists():
        pytest.skip("val_suite.npz missing")
    val_specs = load_val_suite(VAL_SUITE_PATH)
    assert len(val_specs) == 128

    if not VAL_OOD_PATH.exists():
        build_ood_val_suite(VAL_OOD_PATH)
    ood_specs = load_ood_val_suite(VAL_OOD_PATH)
    assert len(ood_specs) == 28
    # Hand-crafted official-style towers are appended at the end (widths == 66, tier == 4)
    assert all(s.tier == 4 for s in ood_specs[-4:])

    model = IMPALAGRUActorCritic(gru_hidden=64, cnn_widths=(16, 32, 32))
    res = eval_val_suite(model, device="cpu", val_path=VAL_SUITE_PATH, max_steps_per_tier={1: 4, 2: 4, 3: 4, 4: 4})
    assert "archetype_chunk_cross_rates" in res
    assert "archetype_win_rates" in res
    assert len(res["archetype_chunk_cross_rates"]) > 0

    ood_res = eval_ood_suite(model, device="cpu", ood_path=VAL_OOD_PATH, max_steps_per_tier={1: 4, 2: 4, 3: 4, 4: 4})
    assert "overall_mean_prog_pct" in ood_res


def test_s1_cloud_ceiling_reform_no_elevator_exploit():
    solid = np.zeros((16, 16), dtype=np.bool_)
    solid[-1, :] = True
    special = np.zeros((16, 16), dtype=np.uint8)
    special[10, 8] = TILE_CLOUD  # 1-tile cloud ceiling: y in [80, 88]
    spec = LevelSpec(
        solid=solid,
        special=special,
        min_cx=0,
        min_cy=0,
        spawn_xy=(68.0, 91.5),  # head at y=85.5 penetrates ceiling (pen_down=2.5 < pen_up=17.5)
        goal_rect=(0.0, 0.0, 1.0, 1.0),
        world_bounds=(0.0, 128.0, 200.0),
    )
    env = ALTTCOBatchEnv([spec], device="cpu")
    env.vy[0] = -50.0
    env.step_physics_frame(torch.tensor([0]))
    # Must eject DOWN below tile bottom (88 + 6 = 94), NOT teleport on top (80 - 6 = 74)!
    assert float(env.y[0]) >= 93.95, f"Ceiling elevator exploit detected: y={float(env.y[0])}"
    assert bool(env.on_floor[0]) is False


def test_s2_narrow_ledge_corner_landing_and_no_wall_jump():
    # S3 check: holding jump while airborne against a vertical wall never grants a wall-jump
    solid = np.zeros((20, 20), dtype=np.bool_)
    solid[-1, :] = True
    solid[:, 12] = True  # vertical wall at x=96
    spec = LevelSpec(
        solid=solid,
        special=np.zeros((20, 20), dtype=np.uint8),
        min_cx=0,
        min_cy=0,
        spawn_xy=(90.0, 80.0),  # mid-air right beside wall
        goal_rect=(0.0, 0.0, 1.0, 1.0),
        world_bounds=(0.0, 160.0, 240.0),
    )
    env = ALTTCOBatchEnv([spec], device="cpu")
    env.vy[0] = 60.0  # falling
    for _ in range(10):
        env.step_physics_frame(torch.tensor([BIT_RIGHT | BIT_JUMP]))
    # Player must continue falling (vy > 0), never wall-jumping upward
    assert float(env.vy[0]) > 60.0
    assert float(env.y[0]) > 90.0


def test_e5_open_loop_godot_tape_replay_regression():
    tape_path = EVALS_DIR / "1798325992_best_official_sim.json"
    if not tape_path.exists():
        pytest.skip("Recorded Godot eval tape not found")
    rep = json.loads(tape_path.read_text(encoding="utf-8"))
    actions_30hz = rep.get("actions", [])
    godot_best_y = float(rep["best_y"])
    spec = LevelSpec.from_npz(OFFICIAL_LEVEL_PATH)
    env = ALTTCOBatchEnv([spec], device="cpu", domain_rand=DomainRandConfig(enabled=False))

    sim_best_y = float(env.y[0].item())
    for a in actions_30hz:
        env.step(torch.tensor([int(a)], dtype=torch.long), frame_skip=2)
        py = float(env.y[0].item())
        if py < sim_best_y:
            sim_best_y = py
    diff = abs(sim_best_y - godot_best_y)
    assert diff <= 1.0, f"Open-loop Godot tape replay drifted: sim={sim_best_y:.2f} vs godot={godot_best_y:.2f} (diff={diff:.2f}px)"


def _run_godot_trace_at(actions: list[int], start_x: float, start_y: float, timeout: float = 60.0) -> list[dict]:
    sync_eval_project(force=True)
    with tempfile.TemporaryDirectory(prefix="alttco_zs_s1s2_") as td:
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
            "--start-x",
            f"{start_x:.3f}",
            "--start-y",
            f"{start_y:.3f}",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        assert res.returncode == 0, f"Godot failed: {res.stderr[:500]}"
        rows = []
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            p = line.split(",")
            rows.append({"frame": int(p[0]), "x": float(p[1]), "y": float(p[2]), "on_floor": bool(int(p[6]))})
        return rows


@pytest.mark.skipif(not Path(GODOT_BIN).exists(), reason="Godot binary not available")
def test_s1_real_godot_cloud_ceiling_depenetration():
    """S1 real-Godot probe: head overlapping bottom of cloud tile (53, 34) never elevators player above it."""
    sx, sy = -44.0, -2628.5
    tape = [0] * 30
    godot_rows = _run_godot_trace_at(tape, sx, sy)
    spec = LevelSpec.from_npz(OFFICIAL_LEVEL_PATH)
    env = ALTTCOBatchEnv([spec], device="cpu", domain_rand=DomainRandConfig(enabled=False))
    env.x[0] = sx
    env.y[0] = sy
    env.prev_x[0] = sx
    env.prev_y[0] = sy

    for i, a in enumerate(tape):
        env.step_physics_frame(torch.tensor([a]))
        g = godot_rows[i]
        assert g["y"] > -2638.0, f"Godot elevated player above cloud ceiling at frame {i}: y={g['y']:.2f}"
        assert float(env.y[0]) > -2638.0, f"Sim elevated player above cloud ceiling at frame {i}: y={float(env.y[0]):.2f}"


@pytest.mark.skipif(not Path(GODOT_BIN).exists(), reason="Godot binary not available")
def test_s2_real_godot_narrow_ledge_corner_parity():
    """S2 real-Godot probe: 4-tile jump left onto narrow 3-wide ledge at (-300, -1424)."""
    sx, sy = -268.0, -1398.0
    tape = [0] * 10 + [BIT_LEFT | BIT_JUMP] * 18 + [BIT_LEFT] * 18 + [0] * 12
    godot_rows = _run_godot_trace_at(tape, sx, sy)
    spec = LevelSpec.from_npz(OFFICIAL_LEVEL_PATH)
    env = ALTTCOBatchEnv([spec], device="cpu", domain_rand=DomainRandConfig(enabled=False))
    env.x[0] = sx
    env.y[0] = sy
    env.prev_x[0] = sx
    env.prev_y[0] = sy

    max_dx = 0.0
    max_dy = 0.0
    for i, a in enumerate(tape):
        env.step_physics_frame(torch.tensor([a]))
        g = godot_rows[i]
        max_dx = max(max_dx, abs(float(env.x[0]) - g["x"]))
        max_dy = max(max_dy, abs(float(env.y[0]) - g["y"]))
    print(f"\nS2 narrow-ledge parity: max_dx={max_dx:.3f}px, max_dy={max_dy:.3f}px")
    assert max_dx <= 3.0, f"S2 narrow-ledge dx drift: {max_dx:.3f}px"
    assert max_dy <= 3.0, f"S2 narrow-ledge dy drift: {max_dy:.3f}px"
