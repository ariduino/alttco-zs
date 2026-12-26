"""Phase 3 tests: obs purity (no global coords), GRU done masking, model & checkpoint."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from alttco_zs.model.network import IMPALAGRUActorCritic, load_checkpoint, save_checkpoint
from alttco_zs.sim.constants import OBS_CHANNELS, OBS_WINDOW, PROP_DIM
from alttco_zs.sim.env_batch import ALTTCOBatchEnv
from alttco_zs.sim.level_batch import LevelSpec
from alttco_zs.train.curriculum import CurriculumController


def test_obs_translation_invariance_no_global_coord_leak():
    """Translating level + player + goal + bounds by (+800, -1200) must give identical obs."""
    h, w = 24, 30
    solid = np.zeros((h, w), dtype=np.bool_)
    solid[-1, :] = True
    solid[:, 0] = True
    solid[:, -1] = True
    solid[16, 10:18] = True
    special = np.zeros((h, w), dtype=np.uint8)
    special[15, 12] = 6  # spring
    special[15, 15] = 4  # freezer

    s1 = LevelSpec(
        solid=solid,
        special=special,
        min_cx=0,
        min_cy=0,
        spawn_xy=(100.0, 120.0),
        goal_rect=(120.0, 16.0, 140.0, 48.0),
        world_bounds=(0.0, 240.0, 260.0),
    )
    dx_t, dy_t = 100, -150
    dx, dy = dx_t * 8.0, dy_t * 8.0
    s2 = LevelSpec(
        solid=solid.copy(),
        special=special.copy(),
        min_cx=dx_t,
        min_cy=dy_t,
        spawn_xy=(100.0 + dx, 120.0 + dy),
        goal_rect=(120.0 + dx, 16.0 + dy, 140.0 + dx, 48.0 + dy),
        world_bounds=(0.0 + dx, 240.0 + dx, 260.0 + dy),
    )

    e1 = ALTTCOBatchEnv([s1], device="cpu")
    e2 = ALTTCOBatchEnv([s2], device="cpu")
    sp1, pr1 = e1.build_obs()
    sp2, pr2 = e2.build_obs()
    assert sp1.shape == (1, OBS_CHANNELS, OBS_WINDOW, OBS_WINDOW)
    assert pr1.shape == (1, PROP_DIM)
    assert torch.allclose(sp1, sp2, atol=1e-6), "Spatial obs leaked global coordinates!"
    assert torch.allclose(pr1, pr2, atol=1e-6), "Proprioception obs leaked global coordinates!"


def test_gru_done_mask_isolates_episodes():
    model = IMPALAGRUActorCritic()
    B, T = 4, 5
    sp = torch.randn(T, B, OBS_CHANNELS, OBS_WINDOW, OBS_WINDOW)
    pr = torch.randn(T, B, PROP_DIM)
    acts = torch.zeros(T, B, dtype=torch.long)
    dones_prev = torch.zeros(T, B)
    dones_prev[2, 0] = 1.0  # episode reset before step t=2 for env 0

    h_nonzero = torch.randn(1, B, 256)
    h_zero = h_nonzero.clone()
    h_zero[:, 0, :] = 0.0

    # Comparing suffix [2:] with fresh zero hidden state vs masked full sequence
    lp_full, v_full, _ = model.evaluate_sequences(sp, pr, acts, dones_prev, h_nonzero)
    dones_suf = torch.zeros(T - 2, B)
    lp_suf, v_suf, _ = model.evaluate_sequences(sp[2:], pr[2:], acts[2:], dones_suf, torch.zeros(1, B, 256))
    assert torch.allclose(lp_full[2:, 0], lp_suf[:, 0], atol=1e-5)
    assert torch.allclose(v_full[2:, 0], v_suf[:, 0], atol=1e-5)


def test_model_checkpoint_roundtrip_and_param_budget(tmp_path: Path):
    model = IMPALAGRUActorCritic()
    n_params = model.param_count()
    assert 500_000 <= n_params <= 4_000_000, f"Unexpected param count: {n_params}"

    curr = CurriculumController(start_tier=2)
    curr.record_episode(2, True)
    curr.record_episode(2, False)

    ckpt_path = tmp_path / "test_ckpt.pt"
    save_checkpoint(ckpt_path, model, curriculum_state=curr.state_dict(), meta={"update": 7})
    loaded, payload = load_checkpoint(ckpt_path, device="cpu")
    assert payload["meta"]["update"] == 7

    curr2 = CurriculumController()
    curr2.load_state_dict(payload["curriculum_state"])
    assert curr2.frontier_tier == 2
    assert curr2.win_rate(2) == 0.5

    sp = torch.randn(2, OBS_CHANNELS, OBS_WINDOW, OBS_WINDOW)
    pr = torch.randn(2, PROP_DIM)
    h = model.initial_hidden(2)
    with torch.no_grad():
        l1, v1, _ = model.forward_step(sp, pr, h)
        l2, v2, _ = loaded.forward_step(sp, pr, h)
    assert torch.allclose(l1, l2, atol=1e-6)
    assert torch.allclose(v1, v2, atol=1e-6)


def test_curriculum_advancement_and_speed_ramp():
    c = CurriculumController(start_tier=1, advance_threshold=0.8, required_consecutive_evals=2)
    for _ in range(60):
        c.record_episode(1, True)
    ev1 = c.step_eval({1: 0.9})
    assert ev1["advanced"] is False
    ev2 = c.step_eval({1: 0.9})
    assert ev2["advanced"] is True
    assert c.frontier_tier == 2

    # Force to Tier 4 and verify speed ramp triggers
    c.frontier_tier = 4
    for _ in range(60):
        c.record_episode(4, True)
    ev_sr = c.step_eval({4: 0.9})
    assert ev_sr["speed_ramp"] > 0.0
    assert c.time_penalty_per_step() < -0.002
