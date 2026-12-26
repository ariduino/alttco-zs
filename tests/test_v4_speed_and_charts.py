"""Phase 7 (v4) tests: segment-fused GRU, channels_last, CPU stats, fast metrics stream, interrupt save, charts."""

from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path

from fastapi.testclient import TestClient
import pytest
import torch

from alttco_zs.dashboard import server as dash_server
from alttco_zs.eval.github_sync import get_remote_branch_sha, pull_status_heartbeat, push_status_heartbeat
from alttco_zs.model.network import IMPALAGRUActorCritic
from alttco_zs.train.ppo import TrainConfig, train_ppo
from alttco_zs.train.telemetry import CpuMonitor, collect_cpu_stats


def _ref_eval_seq(
    model: IMPALAGRUActorCritic,
    sp: torch.Tensor,
    pr: torch.Tensor,
    acts: torch.Tensor,
    dones_prev: torch.Tensor,
    h0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t_len, b_sz = acts.shape
    feats = model.encode_obs_eager(
        sp.reshape(t_len * b_sz, model.in_channels, sp.shape[-2], sp.shape[-1]),
        pr.reshape(t_len * b_sz, model.prop_dim),
    ).reshape(t_len, b_sz, model.gru_hidden)
    h = h0
    outs = []
    for t in range(t_len):
        h = h * (1.0 - dones_prev[t]).reshape(1, b_sz, 1)
        out_t, h = model.gru(feats[t : t + 1], h)
        outs.append(out_t)
    seq_out = torch.cat(outs, dim=0)
    dist = torch.distributions.Categorical(logits=model.actor(seq_out))
    return dist.log_prob(acts), model.critic(seq_out).squeeze(-1), dist.entropy()


def test_segment_fused_gru_matches_step_loop_all_patterns():
    torch.manual_seed(42)
    model = IMPALAGRUActorCritic(gru_hidden=64, cnn_widths=(16, 32, 32))
    model.eval()
    T, B = 20, 8
    sp = torch.randn(T, B, 9, 33, 33)
    pr = torch.randn(T, B, 18)
    acts = torch.randint(0, 8, (T, B))
    h0 = torch.randn(1, B, 64)

    # Mix of clean envs, t=0 resets, single mid-resets, and multi/adjacent resets
    dones = torch.zeros(T, B)
    dones[0, 1] = 1.0
    dones[1, 2] = 1.0
    dones[7, 2] = 1.0
    dones[8, 4] = 1.0
    dones[9, 4] = 1.0
    dones[19, 6] = 1.0
    dones[0, 7] = 1.0
    dones[12, 7] = 1.0

    lp_r, v_r, e_r = _ref_eval_seq(model, sp, pr, acts, dones, h0)
    lp_f, v_f, e_f = model.evaluate_sequences(sp, pr, acts, dones, h0)
    assert torch.allclose(lp_f, lp_r, atol=1e-5)
    assert torch.allclose(v_f, v_r, atol=1e-5)
    assert torch.allclose(e_f, e_r, atol=1e-5)


def test_channels_last_cnn_parity():
    torch.manual_seed(9)
    m_ref = IMPALAGRUActorCritic(gru_hidden=64, cnn_widths=(16, 32, 32))
    m_cl = IMPALAGRUActorCritic(gru_hidden=64, cnn_widths=(16, 32, 32))
    m_cl.load_state_dict(m_ref.state_dict())
    m_cl.enable_channels_last(True)

    sp = torch.randn(4, 9, 33, 33)
    pr = torch.randn(4, 18)
    out_ref = m_ref.encode_obs(sp, pr)
    out_cl = m_cl.encode_obs(sp, pr)
    assert torch.allclose(out_cl, out_ref, atol=1e-4)

    # Backward gradient check
    out_ref.sum().backward()
    out_cl.sum().backward()
    assert torch.allclose(m_cl.actor.weight.grad if m_cl.actor.weight.grad is not None else torch.zeros(1),
                          m_ref.actor.weight.grad if m_ref.actor.weight.grad is not None else torch.zeros(1))
    assert torch.allclose(m_cl.cnn[0].conv.weight.grad, m_ref.cnn[0].conv.weight.grad, atol=1e-4)


def test_collect_cpu_stats_valid():
    mon = CpuMonitor()
    s1 = mon.sample()
    s2 = collect_cpu_stats()
    for s in (s1, s2):
        assert 0.0 <= float(s["cpu_util_pct"]) <= 100.0
        assert math.isfinite(float(s["cpu_load_1m"])) and float(s["cpu_load_1m"]) >= 0.0
        assert int(s["cpu_cores"]) >= 1


def test_runs_status_streams_metrics_without_touching_runs_sync(tmp_path: Path):
    bare = tmp_path / "remote.git"
    repo = tmp_path / "repo"
    bare.mkdir()
    repo.mkdir()

    def g(args, cwd):
        return subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True, text=True)

    g(["init", "--bare", "-b", "runs-sync"], bare)
    g(["init", "-b", "main"], repo)
    g(["config", "user.name", "t"], repo)
    g(["config", "user.email", "t@example.com"], repo)
    g(["remote", "add", "origin", str(bare)], repo)
    g(["commit", "--allow-empty", "-m", "seed"], repo)
    g(["push", "origin", "main:runs-sync"], repo)
    sha_before = get_remote_branch_sha("runs-sync", repo_root=repo)

    src_metrics = tmp_path / "src_metrics.jsonl"
    src_metrics.write_text('{"update": 1, "physics_fps": 12345}\n', encoding="utf-8")
    hb = {"state": "training", "label": "Training", "updated_ts": time.time(), "cpu": collect_cpu_stats()}
    assert push_status_heartbeat(hb, repo_root=repo, metrics_path=src_metrics)["ok"] is True

    dst_status = tmp_path / "remote_status.json"
    dst_metrics = tmp_path / "dst_metrics.jsonl"
    r = pull_status_heartbeat(repo_root=repo, status_path=dst_status, metrics_path=dst_metrics)
    assert r["ok"] is True and r["metrics_updated"] is True
    assert "12345" in dst_metrics.read_text(encoding="utf-8")
    assert get_remote_branch_sha("runs-sync", repo_root=repo) == sha_before


def test_keyboard_interrupt_saves_latest_checkpoint(tmp_path: Path):
    calls = {"n": 0}

    def _interrupt_after_upd1(_d: Path):
        calls["n"] += 1
        raise KeyboardInterrupt()

    cfg = TrainConfig(
        device="cpu",
        num_envs=4,
        rollout_len=8,
        total_updates=5,
        minibatches=2,
        ppo_epochs=1,
        eval_every=0,
        save_every=99,  # ensure periodic save does NOT trigger — only interrupt save!
        sync_every=1,
        sync_interval_minutes=0.0,
        async_procgen=False,
        init_tower_pool_size=2,
        gru_hidden=64,
        cnn_widths=(16, 32, 32),
        checkpoints_dir=str(tmp_path / "ckpt"),
        metrics_path=str(tmp_path / "metrics.jsonl"),
        status_path=str(tmp_path / "status.json"),
    )
    with pytest.raises(KeyboardInterrupt):
        train_ppo(cfg, sync_callback=_interrupt_after_upd1)

    ckpt_p = tmp_path / "ckpt" / "latest.pt"
    assert ckpt_p.exists(), "Expected latest.pt saved on KeyboardInterrupt!"
    row = json.loads((tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert "run_id" in row and "cpu_util_pct" in row and "cpu_cores" in row


def test_dashboard_fresh_rate_limit_cpu_and_chart_fixes(tmp_path: Path, monkeypatch):
    calls = {"count": 0}

    def _fake_poll(force_sync_check: bool = True):
        calls["count"] += 1
        with dash_server._STATE_LOCK:
            dash_server._EVAL_STATE["last_checked_ts"] = time.time()

    monkeypatch.setattr(dash_server, "_poll_remote_once", _fake_poll)
    monkeypatch.setattr(dash_server, "has_git_remote", lambda: True)
    with dash_server._STATE_LOCK:
        dash_server._EVAL_STATE["last_checked_ts"] = 0.0

    # Non-loopback LAN client can trigger rate-limited read-only ?fresh=1
    lan = TestClient(dash_server.app, client=("192.168.1.55", 50000))
    r1 = lan.get("/api/status?fresh=1")
    assert r1.status_code == 200
    assert "latest_cpu" in r1.json()
    assert calls["count"] == 1

    # Immediate second ?fresh=1 hits cooldown (no extra poll!)
    r2 = lan.get("/api/status?fresh=1")
    assert r2.status_code == 200
    assert calls["count"] == 1

    # Verify all 3 dashboards contain chronological/deduped chart helpers & CPU chart
    root = Path(__file__).resolve().parents[1]
    for rel in (
        "src/alttco_zs/dashboard/static/index.html",
        "src/alttco_zs/dashboard/static/monitor.html",
        "docs/monitor.html",
    ):
        html = (root / rel).read_text(encoding="utf-8")
        assert "buildChronoSeries" in html, rel
        assert "dedupeByUpdate" in html, rel
        assert ("cpuChart" in html or "cCpu" in html), rel
