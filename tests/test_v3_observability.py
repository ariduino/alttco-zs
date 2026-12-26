"""Phase 6 (v3) tests: zero-sync slot obs, RAM/VRAM telemetry, status heartbeat, token hardening, fast pool."""

from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path

from fastapi.testclient import TestClient
import torch

from alttco_zs.dashboard import server as dash_server
from alttco_zs.eval.github_sync import (
    _redact_secrets,
    _sanitize_token,
    get_remote_branch_sha,
    pull_status_heartbeat,
    push_status_heartbeat,
    verify_push_access,
)
from alttco_zs.procgen.generator import ProceduralTowerGenerator
from alttco_zs.sim.domain_rand import DomainRandConfig
from alttco_zs.sim.env_batch import ALTTCOBatchEnv
from alttco_zs.train.ppo import TrainConfig, _initial_staggered_max_steps, train_ppo
from alttco_zs.train.telemetry import StatusTracker, collect_memory_stats


def test_slot_only_obs_and_replace_match_full_batch():
    gen = ProceduralTowerGenerator(seed=77)
    specs = [gen.generate_tower(tier=1) for _ in range(6)]
    env = ALTTCOBatchEnv(specs, device="cpu", domain_rand=DomainRandConfig(enabled=False))

    # Advance a couple steps so slots diverge
    acts = torch.tensor([1, 2, 4, 5, 6, 0], dtype=torch.long)
    env.step(acts)
    env.step(acts)

    mask = torch.tensor([False, True, False, True, False, False], dtype=torch.bool)
    ids = torch.nonzero(mask, as_tuple=False).reshape(-1)
    new_specs = [gen.generate_tower(tier=1), gen.generate_tower(tier=1)]
    sp_slot, pr_slot = env.replace_levels(new_specs, env_mask=mask, return_only_masked=True)
    sp_full, pr_full = env.build_obs()
    assert sp_slot.shape[0] == 2 and pr_slot.shape[0] == 2
    assert torch.allclose(sp_slot, sp_full[ids], atol=1e-6)
    assert torch.allclose(pr_slot, pr_full[ids], atol=1e-6)


def test_collect_memory_stats_finite():
    stats = collect_memory_stats("cpu")
    assert "sys_ram_rss_gb" in stats
    for k, v in stats.items():
        assert math.isfinite(v) and v >= 0.0, f"Invalid memory stat {k}={v}"


def test_token_sanitization_and_regex_redaction(tmp_path: Path, monkeypatch):
    bad_tok = "github_pat_FAKE12345\ngithub_pat_FAKE12345"
    clean, err = _sanitize_token(bad_tok)
    assert clean == ""
    assert err is not None
    assert "FAKE12345" not in err

    red = _redact_secrets(
        "fatal: https://x-access-token:github_pat_ABCDEF999@github.com/u/r.git denied",
        token="github_pat_ABCDEF999",
    )
    assert "ABCDEF999" not in red
    assert "x-access-token:***" in red

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(
        ["git", "remote", "add", "origin", "https://github.com/example/repo.git"],
        cwd=str(repo),
        check=True,
        capture_output=True,
    )
    monkeypatch.setenv("GH_TOKEN", bad_tok)
    res = verify_push_access(repo_root=repo)
    assert res["ok"] is False
    assert "FAKE12345" not in res["error"]


def test_runs_status_heartbeat_roundtrip_isolated_from_runs_sync(tmp_path: Path):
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
    g(["commit", "--allow-empty", "-m", "seed runs-sync"], repo)
    g(["push", "origin", "main:runs-sync"], repo)
    sync_sha_before = get_remote_branch_sha("runs-sync", repo_root=repo)
    assert sync_sha_before is not None

    hb = {"state": "training", "label": "Training", "detail": "25k phys FPS", "updated_ts": time.time()}
    p_res = push_status_heartbeat(hb, repo_root=repo)
    assert p_res["ok"] is True

    out_p = tmp_path / "remote_status.json"
    r_res = pull_status_heartbeat(repo_root=repo, status_path=out_p)
    assert r_res["ok"] is True
    assert r_res["status"]["state"] == "training"
    assert out_p.exists()

    # Second orphan force-push (non-fast-forward) must pull cleanly via + refspec!
    hb2 = {"state": "evaluating", "label": "Evaluating", "detail": "51-env", "updated_ts": time.time() + 10.0}
    assert push_status_heartbeat(hb2, repo_root=repo)["ok"] is True
    r_res2 = pull_status_heartbeat(repo_root=repo, status_path=out_p)
    assert r_res2["ok"] is True
    assert r_res2["status"]["state"] == "evaluating"

    # runs-sync branch must remain completely untouched
    sync_sha_after = get_remote_branch_sha("runs-sync", repo_root=repo)
    assert sync_sha_after == sync_sha_before


def test_status_tracker_and_dashboard_staleness_fallback(tmp_path: Path, monkeypatch):
    s_path = tmp_path / "status.json"
    r_path = tmp_path / "remote_status.json"
    monkeypatch.setattr(dash_server, "STATUS_PATH", s_path)
    monkeypatch.setattr(dash_server, "REMOTE_STATUS_PATH", r_path)

    tracker = StatusTracker(status_path=s_path, device="cpu", gpu_name="test-cpu")
    tracker.set_state("training", "Training", detail="50k phys FPS", update=10)
    tracker.close()

    client = TestClient(dash_server.app)
    ps = client.get("/api/status").json()["process_status"]
    assert ps["state"] == "training"
    assert ps["detail"] == "50k phys FPS"

    # Simulate stale heartbeat (>10 min old) -> automatically downgrades to idle
    stale = json.loads(s_path.read_text(encoding="utf-8"))
    stale["updated_ts"] = time.time() - 900.0
    s_path.write_text(json.dumps(stale), encoding="utf-8")
    ps_stale = client.get("/api/status").json()["process_status"]
    assert ps_stale["state"] == "idle"
    assert "stale" in ps_stale["label"].lower()


def test_v3_fast_pool_bucketed_stagger_and_telemetry_metrics(tmp_path: Path):
    rng = torch.Generator(device="cpu").manual_seed(5)
    bucketed = _initial_staggered_max_steps(
        [1] * 64, mult=1.0, stagger=True, jitter=0.15, rng=rng, device=torch.device("cpu"), buckets=8
    )
    assert len(set(bucketed.tolist())) <= 8

    cfg = TrainConfig(
        device="cpu",
        num_envs=8,
        rollout_len=8,
        total_updates=2,
        minibatches=2,
        ppo_epochs=1,
        eval_every=2,
        eval_official_max_seconds=2.0,
        eval_stall_patience_s=1.0,
        save_every=2,
        sync_interval_minutes=0.0,
        async_procgen=True,
        init_tower_pool_size=3,
        timeout_stagger_buckets=4,
        gru_hidden=64,
        cnn_widths=(16, 32, 32),
        checkpoints_dir=str(tmp_path / "ckpt"),
        metrics_path=str(tmp_path / "metrics.jsonl"),
        status_path=str(tmp_path / "status.json"),
    )
    summary = train_ppo(cfg)
    for k in ("t_rollout_s", "t_replace_s", "t_ppo_s", "sys_ram_rss_gb"):
        assert k in summary, f"Missing v3 metric key {k}"
    assert (tmp_path / "status.json").exists()
    st_final = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert st_final["state"] == "finished"
