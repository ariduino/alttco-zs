"""Phase 5 (v2) tests: zero-sync chunk rewards, fused GRU fast path, async procgen, combined eval, bf16 smoke."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
import time

import pytest
import torch

from alttco_zs.colab_runner import PreflightError, run_colab_session, select_cuda_hparams

from alttco_zs.config import OFFICIAL_LEVEL_PATH, VAL_SUITE_PATH
from alttco_zs.eval.github_sync import verify_push_access
from alttco_zs.eval.sim_eval import eval_combined_sim, eval_official_sim, eval_val_suite
from alttco_zs.model.network import IMPALAGRUActorCritic
from alttco_zs.procgen.generator import ProceduralTowerGenerator
from alttco_zs.train.ppo import (
    AsyncTowerProducer,
    TrainConfig,
    _build_chunk_ys_tensor,
    _count_chunks_crossed,
    _initial_staggered_max_steps,
    _max_steps_for_tier,
    _sample_episode_max_steps,
    _update_chunk_ys_rows,
    compute_chunk_milestone_update,
    train_ppo,
)


def _reference_evaluate_sequences(
    model: IMPALAGRUActorCritic,
    spatial_seq: torch.Tensor,
    prop_seq: torch.Tensor,
    actions_seq: torch.Tensor,
    dones_prev_seq: torch.Tensor,
    h0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t_len, b_sz = actions_seq.shape
    feats = model.encode_obs(
        spatial_seq.reshape(t_len * b_sz, model.in_channels, spatial_seq.shape[-2], spatial_seq.shape[-1]),
        prop_seq.reshape(t_len * b_sz, model.prop_dim),
    ).reshape(t_len, b_sz, model.gru_hidden)
    outs = []
    h = h0
    for t in range(t_len):
        keep = (1.0 - dones_prev_seq[t]).reshape(1, b_sz, 1)
        h = h * keep
        out_t, h = model.gru(feats[t : t + 1], h)
        outs.append(out_t)
    seq_out = torch.cat(outs, dim=0)
    logits = model.actor(seq_out)
    values = model.critic(seq_out).squeeze(-1)
    dist = torch.distributions.Categorical(logits=logits)
    return dist.log_prob(actions_seq), values, dist.entropy()


def test_vectorized_chunk_milestone_matches_reference():
    gen = ProceduralTowerGenerator(seed=123)
    specs = [gen.generate_tower(tier=t) for t in (1, 2, 3, 4)]
    device = torch.device("cpu")
    chunk_ys_t = _build_chunk_ys_tensor(specs, device=device, min_cols=4)
    ep_max = torch.zeros(len(specs), dtype=torch.long)
    ref_max = [0] * len(specs)

    # Simulate descending y (climbing upward) across 60 steps
    for y_val in range(0, -3200, -55):
        ys = torch.tensor([float(y_val - i * 17) for i in range(len(specs))], dtype=torch.float32)
        gain, ep_max = compute_chunk_milestone_update(ys, chunk_ys_t, ep_max)
        for i, s in enumerate(specs):
            crossed = _count_chunks_crossed(float(ys[i].item()), s.chunk_ys)
            ref_gain = max(0, crossed - ref_max[i])
            if crossed > ref_max[i]:
                ref_max[i] = crossed
            assert int(gain[i].item()) == ref_gain
            assert int(ep_max[i].item()) == ref_max[i]

    # Test row update + dynamic column expansion
    new_t4 = [gen.generate_tower(tier=4)]
    chunk_ys_t = _update_chunk_ys_rows(chunk_ys_t, torch.tensor([0]), new_t4)
    assert chunk_ys_t.shape[1] >= max(0, len(new_t4[0].chunk_ys) - 1)


def test_fused_gru_fast_and_split_paths_match_reference():
    torch.manual_seed(7)
    model = IMPALAGRUActorCritic(gru_hidden=64, cnn_widths=(16, 32, 32))
    model.eval()
    T, B = 16, 6
    sp = torch.randn(T, B, 9, 33, 33)
    pr = torch.randn(T, B, 18)
    acts = torch.randint(0, 8, (T, B))
    h0 = torch.randn(1, B, 64)

    # Case 1: clean fast path (no mid-sequence resets, optional t=0 reset)
    dones_clean = torch.zeros(T, B)
    dones_clean[0, 1] = 1.0
    dones_clean[0, 4] = 1.0
    lp_ref, v_ref, e_ref = _reference_evaluate_sequences(model, sp, pr, acts, dones_clean, h0)
    lp_fast, v_fast, e_fast = model.evaluate_sequences(sp, pr, acts, dones_clean, h0)
    assert torch.allclose(lp_fast, lp_ref, atol=1e-5)
    assert torch.allclose(v_fast, v_ref, atol=1e-5)
    assert torch.allclose(e_fast, e_ref, atol=1e-5)

    # Case 2: mixed split path (envs 2 and 5 reset mid-window; others are clean)
    dones_mix = torch.zeros(T, B)
    dones_mix[0, 0] = 1.0
    dones_mix[5, 2] = 1.0
    dones_mix[11, 5] = 1.0
    dones_mix[14, 2] = 1.0
    lp_ref2, v_ref2, e_ref2 = _reference_evaluate_sequences(model, sp, pr, acts, dones_mix, h0)
    lp_spl, v_spl, e_spl = model.evaluate_sequences(sp, pr, acts, dones_mix, h0)
    assert torch.allclose(lp_spl, lp_ref2, atol=1e-5)
    assert torch.allclose(v_spl, v_ref2, atol=1e-5)
    assert torch.allclose(e_spl, e_ref2, atol=1e-5)


def test_async_tower_producer_lifecycle():
    producer = AsyncTowerProducer(seed=321, frontier_tier=2, buffer_per_tier=12)
    try:
        assert producer.is_alive()
        time.sleep(0.25)
        batch = producer.get_batch([1, 2, 2, 1])
        assert len(batch) == 4
        assert [s.tier for s in batch] == [1, 2, 2, 1]
        for s in batch:
            assert s.solid.any()
            assert len(s.chunk_ys) >= 1
        producer.set_frontier_tier(3)
        t3 = producer.get(3)
        assert t3.tier == 3
        assert isinstance(producer.rng_state(), dict)
    finally:
        producer.close(timeout=2.0)
    assert not producer.is_alive()


def test_eval_combined_sim_parity_and_stall_early_exit():
    torch.manual_seed(11)
    model = IMPALAGRUActorCritic(gru_hidden=64, cnn_widths=(16, 32, 32))
    model.eval()
    limits = {1: 4, 2: 5, 3: 6, 4: 8}

    val_ref = eval_val_suite(model, device="cpu", val_path=VAL_SUITE_PATH, max_steps_per_tier=limits)
    off_ref = eval_official_sim(model, device="cpu", max_seconds=0.5, official_path=OFFICIAL_LEVEL_PATH)
    val_comb, off_comb = eval_combined_sim(
        model,
        device="cpu",
        val_path=VAL_SUITE_PATH,
        official_path=OFFICIAL_LEVEL_PATH,
        max_official_seconds=0.5,
        max_steps_per_tier=limits,
        stall_patience_s=0.0,
    )
    assert val_comb == val_ref
    assert off_comb["completed"] == off_ref["completed"]
    assert off_comb["progress_pct"] == off_ref["progress_pct"]
    assert off_comb["best_y"] == off_ref["best_y"]

    # With a tiny stall patience and longer horizon, early-exit stops promptly
    val_stall, off_stall = eval_combined_sim(
        model,
        device="cpu",
        val_path=VAL_SUITE_PATH,
        official_path=OFFICIAL_LEVEL_PATH,
        max_official_seconds=60.0,
        max_steps_per_tier={1: 120, 2: 120, 3: 120, 4: 120},
        stall_patience_s=0.2,
    )
    assert "overall_win_rate" in val_stall
    assert off_stall["stalled"] is True


def test_train_ppo_v2_bfloat16_and_async_smoke(tmp_path: Path):
    cfg = TrainConfig(
        device="cpu",
        num_envs=4,
        rollout_len=8,
        total_updates=2,
        minibatches=2,
        ppo_epochs=1,
        eval_every=2,
        eval_official_max_seconds=2.0,
        eval_stall_patience_s=1.0,
        save_every=2,
        sync_every=0,
        sync_interval_minutes=0.0,
        async_procgen=True,
        sp_buf_dtype="bfloat16",
        gru_hidden=64,
        cnn_widths=(16, 32, 32),
        checkpoints_dir=str(tmp_path / "ckpt"),
        metrics_path=str(tmp_path / "metrics.jsonl"),
    )
    summary = train_ppo(cfg)
    assert summary["update"] == 2
    assert summary["sp_buf_dtype"] == "bfloat16"
    assert summary["async_procgen"] is True
    assert math.isfinite(summary["pg_loss"])
    assert math.isfinite(summary["vf_loss"])
    assert math.isfinite(summary["entropy"])
    assert (tmp_path / "ckpt" / "latest.pt").exists()


def test_staggered_timeouts_spread_and_jitter():
    rng = torch.Generator(device="cpu").manual_seed(99)
    tiers = [1] * 64
    base = _max_steps_for_tier(1, 1.0)
    init_steps = _initial_staggered_max_steps(
        tiers, mult=1.0, stagger=True, jitter=0.15, rng=rng, device=torch.device("cpu")
    )
    assert init_steps.shape == (64,)
    assert int(init_steps.min().item()) >= int(round(base * 0.50))
    assert int(init_steps.max().item()) <= int(round(base * 1.15))
    # Ensure no single-step thundering herd (grouped cleanly into discrete stagger buckets)
    assert 8 <= len(set(init_steps.tolist())) <= 16

    resamp = _sample_episode_max_steps(
        tiers, mult=1.0, jitter=0.15, rng=rng, device=torch.device("cpu")
    )
    assert int(resamp.min().item()) >= int(round(base * 0.85)) - 16
    assert int(resamp.max().item()) <= int(round(base * 1.15)) + 16


def test_verify_push_access_dry_run_preserves_remote_branch(tmp_path: Path):
    bare = tmp_path / "remote.git"
    repo = tmp_path / "repo"
    bare.mkdir()
    repo.mkdir()

    def g(args, cwd):
        return subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True, text=True)

    g(["init", "--bare", "-b", "runs-sync"], bare)
    g(["init", "-b", "main"], repo)
    g(["config", "user.name", "test"], repo)
    g(["config", "user.email", "t@example.com"], repo)
    g(["remote", "add", "origin", str(bare)], repo)
    g(["commit", "--allow-empty", "-m", "seed runs-sync"], repo)
    g(["push", "origin", "main:runs-sync"], repo)

    sha_before = g(["rev-parse", "runs-sync"], bare).stdout.strip()
    ok = verify_push_access(repo_root=repo, remote="origin")
    assert ok["ok"] is True
    sha_after = g(["rev-parse", "runs-sync"], bare).stdout.strip()
    assert sha_after == sha_before

    # Missing / invalid remote fails cleanly
    g(["remote", "set-url", "origin", str(tmp_path / "missing.git")], repo)
    bad = verify_push_access(repo_root=repo, remote="origin")
    assert bad["ok"] is False


def test_colab_runner_select_hparams():
    t4 = select_cuda_hparams(15.0, "Tesla T4", cpu_count=4)
    assert (
        t4["num_envs"] == 2048
        and t4["max_frames_per_mb"] == 2048
        and t4["procgen_workers"] == 2
        and t4["ppo_epochs"] == 1
        and t4["eval_every"] == 80
        and t4["val_eval_every"] == 160
    )

    l4 = select_cuda_hparams(22.0, "NVIDIA L4", cpu_count=12)
    assert (
        l4["num_envs"] == 4096
        and l4["max_frames_per_mb"] == 8192
        and l4["procgen_workers"] == 6
        and l4["ppo_epochs"] == 1
        and l4["eval_every"] == 80
        and l4["val_eval_every"] == 160
    )

    a100 = select_cuda_hparams(40.0, "NVIDIA A100", cpu_count=12)
    assert (
        a100["num_envs"] == 8192
        and a100["max_frames_per_mb"] == 8192
        and a100["procgen_workers"] == 6
        and a100["ppo_epochs"] == 1
        and a100["eval_every"] == 80
        and a100["val_eval_every"] == 160
    )


def test_colab_runner_preflight_error_aborts_before_training(tmp_path: Path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(
        ["git", "remote", "add", "origin", str(tmp_path / "missing.git")],
        cwd=str(repo),
        check=True,
        capture_output=True,
    )
    monkeypatch.setenv("GH_TOKEN", "dummy-token-for-test")
    with pytest.raises(PreflightError):
        run_colab_session(
            device="cpu",
            checkpoints_dir=tmp_path / "ckpt",
            metrics_path=tmp_path / "metrics.jsonl",
            repo_root=repo,
        )


def test_colab_notebook_is_valid_2_cell_launcher():
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "colab_train.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 2
    all_src = "\n".join("".join(c["source"]) for c in code_cells)
    assert "git -C {REPO_DIR} reset --hard origin/main" in all_src
    assert "run_colab_session" in all_src
    assert "PreflightError" in all_src
