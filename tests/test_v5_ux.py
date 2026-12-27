"""Phase 8 (v5 Stage P2) tests: countdown, GPU telemetry, dashboards, wide view, aux heads, stride2, speedrun."""

from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import torch

from alttco_zs.dashboard import server as dash_server
from alttco_zs.model.network import IMPALAGRUActorCritic, load_checkpoint, save_checkpoint
from alttco_zs.sim.env_batch import ALTTCOBatchEnv
from alttco_zs.sim.level_batch import LevelSpec
from alttco_zs.train.curriculum import CurriculumController
from alttco_zs.train.ppo import TrainConfig, train_ppo
from alttco_zs.train.telemetry import collect_gpu_stats


def test_api_status_session_countdown_remaining_and_idle(tmp_path: Path, monkeypatch):
    s_path = tmp_path / "status.json"
    r_path = tmp_path / "remote_status.json"
    monkeypatch.setattr(dash_server, "STATUS_PATH", s_path)
    monkeypatch.setattr(dash_server, "REMOTE_STATUS_PATH", r_path)

    now = time.time()
    s_path.write_text(
        json.dumps(
            {
                "state": "training",
                "label": "Training",
                "detail": "45k phys FPS",
                "started_ts": now - 600.0,
                "updated_ts": now,
                "expected_end_ts": now + 1800.0,
            }
        ),
        encoding="utf-8",
    )
    client = TestClient(dash_server.app)
    ps = client.get("/api/status").json()["process_status"]
    assert ps["state"] == "training"
    assert ps["remaining_s"] is not None and 1700.0 <= ps["remaining_s"] <= 1810.0
    assert ps["elapsed_s"] is not None and ps["elapsed_s"] >= 595.0

    # finished -> idle with None countdown fields
    s_path.write_text(
        json.dumps(
            {
                "state": "finished",
                "label": "Done",
                "started_ts": now - 600.0,
                "updated_ts": now,
                "expected_end_ts": now + 1800.0,
            }
        ),
        encoding="utf-8",
    )
    ps_fin = client.get("/api/status").json()["process_status"]
    assert ps_fin["state"] == "idle"
    assert ps_fin["remaining_s"] is None and ps_fin["elapsed_s"] is None

    # stale -> idle with None countdown fields
    s_path.write_text(
        json.dumps(
            {
                "state": "training",
                "label": "Training",
                "started_ts": now - 2000.0,
                "updated_ts": now - 900.0,
                "expected_end_ts": now + 600.0,
            }
        ),
        encoding="utf-8",
    )
    ps_stale = client.get("/api/status").json()["process_status"]
    assert ps_stale["state"] == "idle"
    assert ps_stale["remaining_s"] is None and ps_stale["elapsed_s"] is None


def test_gpu_stats_collector_and_api_exposure(tmp_path: Path, monkeypatch):
    assert collect_gpu_stats("cpu") == {}

    # Mock CUDA + nvidia-smi CSV output
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    class _FakeCompleted:
        returncode = 0
        stdout = "92, 68.5, 61\n"

    real_run = subprocess.run
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, *a, **kw: _FakeCompleted() if (isinstance(cmd, (list, tuple)) and cmd and cmd[0] == "nvidia-smi") else real_run(cmd, *a, **kw),
    )
    gpu = collect_gpu_stats("cuda:0")
    assert gpu == {"gpu_util_pct": 92.0, "gpu_power_w": 68.5, "gpu_temp_c": 61.0}

    # Verify /api/status surfaces latest_gpu from heartbeat
    s_path = tmp_path / "status.json"
    r_path = tmp_path / "remote_status.json"
    monkeypatch.setattr(dash_server, "STATUS_PATH", s_path)
    monkeypatch.setattr(dash_server, "REMOTE_STATUS_PATH", r_path)
    s_path.write_text(
        json.dumps({"state": "training", "label": "Training", "updated_ts": time.time(), "gpu": gpu}),
        encoding="utf-8",
    )
    client = TestClient(dash_server.app)
    assert client.get("/api/status").json()["latest_gpu"] == gpu


def test_all_3_dashboards_have_countdown_gpu_and_v5_diagnostics():
    root = Path(__file__).resolve().parents[1]
    for rel in (
        "src/alttco_zs/dashboard/static/index.html",
        "src/alttco_zs/dashboard/static/monitor.html",
        "docs/monitor.html",
    ):
        html = (root / rel).read_text(encoding="utf-8")
        for token in (
            "sessionCountdown",
            "sessionProgFill",
            "gpu_util_pct",
            "approx_kl",
            "archetype_chunk_cross_rates",
        ):
            assert token in html, f"Missing {token!r} in {rel}"
        assert "innerHTML" not in html, f"Unsafe innerHTML found in {rel}"
        if "monitor.html" in rel:
            for forbidden in ("/api/sync/pull", "/api/eval/godot", "/api/watcher/toggle", "/api/infinite/reset"):
                assert forbidden not in html, f"Control endpoint leaked into read-only {rel}: {forbidden}"


def test_wide_view_10ch_obs_translation_invariant():
    h, w = 40, 40
    solid = np.zeros((h, w), dtype=np.bool_)
    solid[-1, :] = True
    solid[:, 0] = True
    solid[:, -1] = True
    solid[8, 10:15] = True  # distant ledge visible only in wide view!
    special = np.zeros((h, w), dtype=np.uint8)

    s1 = LevelSpec(
        solid=solid,
        special=special,
        min_cx=0,
        min_cy=0,
        spawn_xy=(160.0, 260.0),
        goal_rect=(160.0, 16.0, 180.0, 48.0),
        world_bounds=(0.0, 320.0, 400.0),
    )
    dx, dy = 80 * 8.0, -120 * 8.0
    s2 = LevelSpec(
        solid=solid.copy(),
        special=special.copy(),
        min_cx=80,
        min_cy=-120,
        spawn_xy=(160.0 + dx, 260.0 + dy),
        goal_rect=(160.0 + dx, 16.0 + dy, 180.0 + dx, 48.0 + dy),
        world_bounds=(dx, 320.0 + dx, 400.0 + dy),
    )
    e1 = ALTTCOBatchEnv([s1], device="cpu", wide_view=True)
    e2 = ALTTCOBatchEnv([s2], device="cpu", wide_view=True)
    sp1, pr1 = e1.build_obs()
    sp2, pr2 = e2.build_obs()
    assert sp1.shape == (1, 10, 33, 33)
    assert sp1[0, 9].sum().item() > 0.0
    assert torch.allclose(sp1, sp2, atol=1e-6)
    assert torch.allclose(pr1, pr2, atol=1e-6)


def test_aux_heads_stride2_stem_and_60hz_smoke(tmp_path: Path):
    model = IMPALAGRUActorCritic(
        in_channels=10,
        gru_hidden=64,
        cnn_widths=(16, 32, 32),
        stride2_stem=True,
        enable_aux_heads=True,
        aux_dist_bins=8,
    )
    sp = torch.randn(4, 2, 10, 33, 33)
    pr = torch.randn(4, 2, 18)
    acts = torch.zeros(4, 2, dtype=torch.long)
    dones = torch.zeros(4, 2)
    h0 = model.initial_hidden(2)
    lp, v, ent, aux = model.evaluate_sequences(sp, pr, acts, dones, h0, return_aux=True)
    assert lp.shape == (4, 2) and v.shape == (4, 2) and ent.shape == (4, 2)
    assert aux["dynamics"].shape == (4, 2, 3)
    assert aux["freeze"].shape == (4, 2)
    assert aux["rtg_logits"].shape == (4, 2, 8)

    ckpt = tmp_path / "aux_model.pt"
    save_checkpoint(ckpt, model, meta={"update": 1})
    loaded, _ = load_checkpoint(ckpt, device="cpu")
    assert loaded.stride2_stem is True and loaded.enable_aux_heads is True and loaded.in_channels == 10

    cfg = TrainConfig(
        device="cpu",
        num_envs=4,
        rollout_len=8,
        total_updates=1,
        minibatches=2,
        ppo_epochs=1,
        frame_skip=1,
        wide_view=True,
        stride2_stem=True,
        enable_aux_heads=True,
        aux_loss_coef=0.05,
        aux_dist_bins=8,
        eval_every=0,
        save_every=1,
        sync_interval_minutes=0.0,
        async_procgen=False,
        gru_hidden=64,
        cnn_widths=(16, 32, 32),
        checkpoints_dir=str(tmp_path / "ckpt"),
        metrics_path=str(tmp_path / "metrics.jsonl"),
        status_path=str(tmp_path / "status.json"),
    )
    s = train_ppo(cfg)
    assert s["decision_hz"] == 60
    assert s["aux_loss"] is not None and math.isfinite(float(s["aux_loss"]))


def test_per_tier_oracle_par_speedrun_curriculum():
    c = CurriculumController(start_tier=1, advance_threshold=0.80, speed_ramp_step=0.25)
    ev = c.step_eval({1: 0.90, 2: 0.10})
    assert ev["tier_speed_ramps"][1] == 0.25
    assert ev["tier_speed_ramps"][2] == 0.0
    assert c.horizon_scale_for_tier(1) < 1.0
    assert c.horizon_scale_for_tier(2) == 1.0
    assert c.time_penalty_for_tier(1) < c.time_penalty_for_tier(2)
    assert c.summit_bonus_par(elapsed_steps=100, par_steps=150.0, tier=1) > 20.0
    assert c.summit_bonus_par(elapsed_steps=100, par_steps=150.0, tier=2) == 20.0
