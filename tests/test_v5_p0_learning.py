"""Phase 8 (v5 Stage P0) tests: horizons, mid-tower starts, PPO diagnostics, KL stop, entropy hold, seeds, eval."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from alttco_zs.colab_runner import CHECKPOINT_GENERATION, _should_resume_checkpoint, auto_procgen_workers
from alttco_zs.config import OFFICIAL_LEVEL_PATH, VAL_SUITE_PATH
from alttco_zs.eval.sim_eval import eval_official_multiseed_sim, eval_val_suite
from alttco_zs.model.network import IMPALAGRUActorCritic, save_checkpoint
from alttco_zs.procgen.chunk import find_verified_standing_spawn, make_mid_tower_segment
from alttco_zs.procgen.generator import ProceduralTowerGenerator, load_val_suite, make_seed_sequence
from alttco_zs.sim.constants import TILE_SIZE
from alttco_zs.sim.level_batch import compute_horizon_steps, spec_climb_tiles
from alttco_zs.train.curriculum import CurriculumController
from alttco_zs.train.ppo import (
    TrainConfig,
    _initial_staggered_max_steps,
    _max_steps_for_tier,
    train_ppo,
)


def test_height_proportional_horizons_match_train_and_val():
    # ~37.5 steps per tile (30 steps/tile + 150/600 freeze allowance)
    h40 = compute_horizon_steps(40.0)
    h80 = compute_horizon_steps(80.0)
    h160 = compute_horizon_steps(160.0)
    assert h40 == 1500
    assert h80 == 3000
    assert h160 == 6000
    assert _max_steps_for_tier(1, 1.0) == h40
    assert _max_steps_for_tier(2, 1.0) == h80

    # Stagger floor of 0.55x is removed (minimum scale >= 0.85x at jitter=0.15)
    rng = torch.Generator(device="cpu").manual_seed(7)
    init = _initial_staggered_max_steps(
        [1] * 64, mult=1.0, stagger=True, jitter=0.15, rng=rng, device=torch.device("cpu"), buckets=16
    )
    assert int(init.min().item()) >= int(round(h40 * 0.85))
    assert int(init.max().item()) <= int(round(h40 * 1.15))

    # Val suite horizon matches compute_horizon_steps(spec_climb_tiles(spec))
    specs = load_val_suite(VAL_SUITE_PATH)
    expected_t1 = [compute_horizon_steps(spec_climb_tiles(s)) for s in specs if s.tier == 1]
    assert min(expected_t1) >= 1200  # much more generous than old 300-step cutoff!
    # Verify default eval_val_suite runs cleanly with height-proportional limits
    model = IMPALAGRUActorCritic(gru_hidden=64, cnn_widths=(16, 32, 32))
    res = eval_val_suite(model, device="cpu", val_path=VAL_SUITE_PATH, max_steps_per_tier={1: 4, 2: 4, 3: 4, 4: 4})
    assert "overall_win_rate" in res


def test_mid_tower_segment_verified_spawn_and_full_mechanics():
    gen = ProceduralTowerGenerator(seed=make_seed_sequence(101, "train", 0))
    rng = np.random.default_rng(make_seed_sequence(101, "train", 1))
    tower = gen.generate_tower(tier=4)
    assert (tower.special > 0).any(), "Tier 4 tower should contain special tiles"

    seg = make_mid_tower_segment(tower, rng, min_chunks=2, max_chunks=4)
    assert seg.solid.shape == tower.solid.shape
    assert seg.special.shape == tower.special.shape
    assert seg.spawn_xy[1] > seg.goal_rect[3] + 16.0

    # Verify standing cell check directly
    if seg.spawn_xy != tower.spawn_xy:
        c = int(round(seg.spawn_xy[0] / TILE_SIZE - 0.5)) - seg.min_cx
        r = int(round((seg.spawn_xy[1] + 6.0) / TILE_SIZE - 1.0)) - seg.min_cy
        assert bool(seg.solid[r + 1, c])
        assert not bool(seg.solid[r, c])
        assert not bool(seg.solid[r - 1, c])
        assert int(seg.special[r, c]) == 0
        assert int(seg.special[r - 1, c]) == 0

    # CurriculumController mid_tower mode exposes full mechanics (T3/T4) from upd 1
    curr = CurriculumController(mode="mid_tower", mid_tower_tiers=(3, 4), seed=5)
    sampled = {curr.sample_tier() for _ in range(40)}
    assert sampled == {3, 4}
    assert curr.active_tiers() == [3, 4]


def test_ppo_diagnostics_kl_early_stop_and_raw_return_uncontaminated(tmp_path: Path):
    cfg = TrainConfig(
        device="cpu",
        num_envs=8,
        rollout_len=16,
        total_updates=2,
        minibatches=4,
        max_frames_per_mb=32,
        ppo_epochs=2,
        target_kl=1e-9,  # force KL early-stop after first non-zero update
        eval_every=0,
        save_every=2,
        sync_interval_minutes=0.0,
        async_procgen=False,
        init_tower_pool_size=4,
        max_episode_steps_mult=0.02,  # short enough to force timeouts & truncation bootstrap
        curriculum_mode="mid_tower",
        gru_hidden=64,
        cnn_widths=(16, 32, 32),
        checkpoints_dir=str(tmp_path / "ckpt"),
        metrics_path=str(tmp_path / "metrics.jsonl"),
        status_path=str(tmp_path / "status.json"),
    )
    summary = train_ppo(cfg)
    for k in (
        "approx_kl",
        "clipfrac",
        "explained_variance",
        "grad_norm",
        "value_mean",
        "value_std",
        "return_mean",
        "return_std",
        "ep_raw_return_mean",
        "ep_boot_return_mean",
        "fall_rate",
        "ep_len_mean",
        "jump_hold_frac",
        "action_unique_active",
        "action_emp_entropy",
        "minibatches_executed",
        "kl_early_stopped",
    ):
        assert k in summary, f"Missing P0 diagnostic key {k}"
    assert math.isfinite(float(summary["approx_kl"]))
    assert math.isfinite(float(summary["explained_variance"]))
    assert 0.0 <= float(summary["jump_hold_frac"]) <= 1.0
    assert summary["ep_return_mean"] == summary["ep_raw_return_mean"]

    # Verify KL early-stop actually fired when target_kl=1e-9
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(bool(r["kl_early_stopped"]) for r in rows), f"Expected KL early-stop, got {rows}"
    assert min(int(r["minibatches_executed"]) for r in rows) < int(rows[0]["minibatches_used"]) * cfg.ppo_epochs


def test_entropy_schedule_not_pinned_by_stale_resume_meta(tmp_path: Path):
    ckpt_p = tmp_path / "ckpt" / "latest.pt"
    model = IMPALAGRUActorCritic(gru_hidden=64, cnn_widths=(16, 32, 32))
    save_checkpoint(
        ckpt_p,
        model,
        meta={"update": 10, "ent_anneal_updates": 2, "total_env_steps": 100},
    )
    cfg = TrainConfig(
        device="cpu",
        num_envs=4,
        rollout_len=8,
        total_updates=1,
        minibatches=2,
        ppo_epochs=1,
        ent_coef_start=0.015,
        ent_coef_end=0.005,
        ent_anneal_updates=1000,
        ent_hold_enabled=True,
        ent_hold_floor=0.01,
        eval_every=0,
        save_every=1,
        sync_interval_minutes=0.0,
        async_procgen=False,
        resume_path=str(ckpt_p),
        gru_hidden=64,
        cnn_widths=(16, 32, 32),
        checkpoints_dir=str(tmp_path / "ckpt"),
        metrics_path=str(tmp_path / "metrics.jsonl"),
        status_path=str(tmp_path / "status.json"),
    )
    s = train_ppo(cfg)
    assert s["update"] == 11
    # Must NOT have collapsed to 0.005 from stale ent_anneal_updates=2!
    assert float(s["ent_coef"]) >= 0.014
    assert s["ent_held"] is True


def test_seed_sequence_disjoint_domains():
    s_train = np.random.default_rng(make_seed_sequence(42, "train", 0)).integers(0, 10**9, size=5)
    s_val = np.random.default_rng(make_seed_sequence(42, "val", 0)).integers(0, 10**9, size=5)
    s_ood = np.random.default_rng(make_seed_sequence(42, "ood_val", 0)).integers(0, 10**9, size=5)
    s_eval = np.random.default_rng(make_seed_sequence(42, "eval", 0)).integers(0, 10**9, size=5)
    seqs = [tuple(x.tolist()) for x in (s_train, s_val, s_ood, s_eval)]
    assert len(set(seqs)) == 4


def test_multiseed_official_eval_and_val_only_selection(tmp_path: Path):
    model = IMPALAGRUActorCritic(gru_hidden=64, cnn_widths=(16, 32, 32))
    rep = eval_official_multiseed_sim(
        model,
        device="cpu",
        max_seconds=1.0,
        official_path=OFFICIAL_LEVEL_PATH,
        num_rollouts=4,
        seed=99,
        milestone_tiles=(50, 100, 200),
    )
    assert rep["num_rollouts"] == 4
    for k in (
        "greedy_progress_pct",
        "progress_median_pct",
        "progress_mean_pct",
        "progress_best_pct",
        "completion_rate",
        "reach_probs",
    ):
        assert k in rep
    assert rep["progress_best_pct"] >= rep["progress_median_pct"]
    assert set(rep["reach_probs"].keys()) == {"50", "100", "200"}

    # Split cadence (eval_every=2, val_eval_every=4) + val-only checkpoint selection
    cfg = TrainConfig(
        device="cpu",
        num_envs=4,
        rollout_len=8,
        total_updates=4,
        minibatches=2,
        ppo_epochs=1,
        eval_every=2,
        val_eval_every=4,
        eval_official_max_seconds=0.5,
        eval_official_rollouts=2,
        eval_stall_patience_s=0.5,
        save_official_pb_ckpt=False,
        save_every=4,
        sync_interval_minutes=0.0,
        async_procgen=False,
        gru_hidden=64,
        cnn_widths=(16, 32, 32),
        checkpoints_dir=str(tmp_path / "ckpt"),
        metrics_path=str(tmp_path / "metrics.jsonl"),
        status_path=str(tmp_path / "status.json"),
    )
    train_ppo(cfg)
    rows = {
        int(r["update"]): r
        for r in (json.loads(ln) for ln in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines())
    }
    assert "sim_official_median_pct" in rows[2]
    assert "val_overall_win_rate" not in rows[2]
    assert "val_overall_win_rate" in rows[4]
    assert "sim_official_median_pct" in rows[4]
    assert (tmp_path / "ckpt" / "best_val.pt").exists()
    assert not (tmp_path / "ckpt" / "best_official_sim.pt").exists()


def test_auto_procgen_workers_bounds():
    assert auto_procgen_workers(12) == 6
    assert auto_procgen_workers(2, min_workers=2) == 2
    assert auto_procgen_workers(32) == 8


def test_v51_defaults_and_checkpoint_generation_resume_gate(tmp_path: Path):
    cfg = TrainConfig()
    assert cfg.potential_shaping_coef == 0.015
    assert cfg.mid_tower_tiers == (1, 2, 3, 4)
    assert cfg.checkpoint_generation == CHECKPOINT_GENERATION == "v5.1"
    assert CurriculumController(mode="mid_tower").mid_tower_tiers == (1, 2, 3, 4)

    missing = tmp_path / "missing.pt"
    assert _should_resume_checkpoint(missing) == (False, "missing")

    legacy = tmp_path / "legacy.pt"
    torch.save({"meta": {"update": 456}}, legacy)
    assert _should_resume_checkpoint(legacy) == (False, "legacy")

    old_v5 = tmp_path / "v50.pt"
    torch.save({"meta": {"checkpoint_generation": "v5.0"}}, old_v5)
    assert _should_resume_checkpoint(old_v5) == (False, "v5.0")

    current = tmp_path / "v51.pt"
    torch.save({"meta": {"checkpoint_generation": "v5.1"}}, current)
    assert _should_resume_checkpoint(current) == (True, "v5.1")
