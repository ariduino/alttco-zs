"""Zero-maintenance Colab session runner for ALTTCO Zero-Shot (alttco-zs v3).

Sizes NUM_ENVS / MAX_FRAMES_MB / multi-worker procgen to maximize Colab High-RAM
L4 / A100 / T4 utilization, pushes lightweight <1 KB runs-status heartbeats,
runs GH_TOKEN write preflight checks, and guarantees final runs-sync push.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

import torch

from .config import CHECKPOINTS_DIR, METRICS_PATH, PROJECT_ROOT, STATUS_PATH
from .eval.github_sync import pull_runs_sync, push_runs_sync, push_status_heartbeat, verify_push_access
from .train.ppo import TrainConfig, train_ppo
from .train.telemetry import StatusTracker


CHECKPOINT_GENERATION = "v5.1"


def _should_resume_checkpoint(
    latest_path: Path,
    expected_generation: str = CHECKPOINT_GENERATION,
) -> tuple[bool, str]:
    """Return (can_resume, detected_generation) based on checkpoint metadata generation."""
    if not latest_path.exists():
        return False, "missing"
    try:
        ckpt = torch.load(latest_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        return False, f"unreadable: {exc}"
    gen = (ckpt.get("meta") or {}).get("checkpoint_generation") if isinstance(ckpt, dict) else None
    if gen == expected_generation:
        return True, str(gen)
    return False, str(gen or "legacy")


class PreflightError(RuntimeError):
    """Raised when GH_TOKEN fails the preflight write-access check before training."""


def auto_procgen_workers(cpu_count: int | None = None, min_workers: int = 4, max_workers: int = 8) -> int:
    """Scale async procgen worker processes from CPU cores (e.g. 6 on 12-core Colab L4)."""
    cores = int(cpu_count if cpu_count is not None else (os.cpu_count() or 4))
    return min(max_workers, max(min_workers, cores // 2))


def select_cuda_hparams(vram_gb: float, gpu_name: str = "", cpu_count: int | None = None) -> dict[str, Any]:
    """Select VRAM-safe v5 rollout/minibatch/procgen settings (48-64 MB, auto workers, 40/80 eval cadence)."""
    if vram_gb >= 35.0:
        return {
            "gpu_name": gpu_name,
            "vram_gb": round(float(vram_gb), 1),
            "num_envs": 8192,
            "max_frames_per_mb": 8192,
            "ppo_epochs": 1,
            "compile_mode": "default",
            "procgen_workers": auto_procgen_workers(cpu_count, min_workers=4, max_workers=8),
            "eval_every": 80,
            "val_eval_every": 160,
        }
    if vram_gb >= 20.0:
        # L4 22.5 GB High-RAM: peaked at 12.5/22.0 GB with mb=4096, so 8192 fits comfortably
        return {
            "gpu_name": gpu_name,
            "vram_gb": round(float(vram_gb), 1),
            "num_envs": 4096,
            "max_frames_per_mb": 8192,
            "ppo_epochs": 1,
            "compile_mode": "default",
            "procgen_workers": auto_procgen_workers(cpu_count, min_workers=4, max_workers=8),
            "eval_every": 80,
            "val_eval_every": 160,
        }
    return {
        "gpu_name": gpu_name,
        "vram_gb": round(float(vram_gb), 1),
        "num_envs": 2048,
        "max_frames_per_mb": 2048,
        "ppo_epochs": 1,
        "compile_mode": "default",
        "procgen_workers": auto_procgen_workers(cpu_count, min_workers=2, max_workers=6),
        "eval_every": 80,
        "val_eval_every": 160,
    }


def run_colab_session(
    minutes: float = 60.0,
    eval_every: int | None = None,
    val_eval_every: int | None = None,
    ppo_epochs: int | None = None,
    sync_every: int = 20,
    sync_interval_minutes: float = 10.0,
    require_push_access: bool = True,
    num_envs: int | None = None,
    max_frames_per_mb: int | None = None,
    compile_mode: str | None = None,
    procgen_workers: int | None = None,
    fresh_start: bool = False,
    eval_official_rollouts: int = 16,
    target_kl: float = 0.015,
    device: str = "cuda",
    checkpoints_dir: Path = CHECKPOINTS_DIR,
    metrics_path: Path = METRICS_PATH,
    status_path: Path = STATUS_PATH,
    repo_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Run a self-contained v5 training session with pull, preflight, 30s live status+metrics, and final sync."""
    if device == "cuda":
        assert torch.cuda.is_available(), "Enable a GPU runtime (T4 / L4 / A100) in Colab!"
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        hparams = select_cuda_hparams(vram_gb, gpu_name)
    else:
        hparams = {
            "gpu_name": device,
            "vram_gb": 0.0,
            "num_envs": 128,
            "max_frames_per_mb": 4096,
            "ppo_epochs": 1,
            "compile_mode": "",
            "procgen_workers": 0,
            "eval_every": 80,
            "val_eval_every": 160,
        }

    use_num_envs = int(num_envs if num_envs is not None else hparams["num_envs"])
    use_max_mb = int(max_frames_per_mb if max_frames_per_mb is not None else hparams["max_frames_per_mb"])
    use_compile = str(compile_mode if compile_mode is not None else hparams["compile_mode"])
    use_workers = int(procgen_workers if procgen_workers is not None else hparams["procgen_workers"])
    use_eval_every = int(eval_every if eval_every is not None else hparams["eval_every"])
    use_val_eval_every = int(val_eval_every if val_eval_every is not None else hparams["val_eval_every"])
    use_ppo_epochs = int(ppo_epochs if ppo_epochs is not None else hparams["ppo_epochs"])
    hparams.update(
        {
            "num_envs": use_num_envs,
            "max_frames_per_mb": use_max_mb,
            "ppo_epochs": use_ppo_epochs,
            "compile_mode": use_compile,
            "procgen_workers": use_workers,
            "eval_every": use_eval_every,
            "val_eval_every": use_val_eval_every,
        }
    )

    print(
        f"Hardware: {hparams['gpu_name']} ({hparams['vram_gb']:.1f} GB VRAM) -> "
        f"NUM_ENVS={use_num_envs}, MAX_FRAMES_MB={use_max_mb}, ppo_epochs={use_ppo_epochs}, "
        f"compile={use_compile or 'off'}, procgen_workers={use_workers}, "
        f"eval={use_eval_every}/{use_val_eval_every}, fresh={fresh_start}",
        flush=True,
    )

    pull_res = pull_runs_sync(
        repo_root=repo_root,
        checkpoints_dir=checkpoints_dir,
        metrics_path=metrics_path,
    )
    print("pull runs-sync:", pull_res, flush=True)

    has_token = bool(os.environ.get("GH_TOKEN", "").strip())
    if has_token:
        preflight = verify_push_access(repo_root=repo_root)
        print("GH_TOKEN write preflight:", preflight, flush=True)
        if require_push_access and not preflight.get("ok"):
            raise PreflightError(
                "GH_TOKEN lacks write access to runs-sync! "
                "Fix token (Repository access: Only select repositories -> alttco-zs, "
                f"Contents: Read and write): {preflight.get('error')}"
            )
    else:
        print(
            "WARNING: GH_TOKEN not set — training will run WITHOUT pushing checkpoints to GitHub!",
            flush=True,
        )

    expected_end_ts = time.time() + minutes * 60.0
    hb_cb = (
        (lambda payload: push_status_heartbeat(payload, repo_root=repo_root, metrics_path=metrics_path))
        if has_token
        else None
    )
    tracker = StatusTracker(
        status_path=status_path,
        device=device,
        gpu_name=str(hparams["gpu_name"]),
        expected_end_ts=expected_end_ts,
        heartbeat_callback=hb_cb,
        heartbeat_interval_s=30.0,
    )
    tracker.set_state(
        "starting",
        "Starting",
        detail=f"Launching {CHECKPOINT_GENERATION} ({use_num_envs} envs, mb={use_max_mb}, {use_workers} workers)",
        force_heartbeat=True,
    )

    latest = checkpoints_dir / "latest.pt"
    if fresh_start:
        resume_path = None
    else:
        can_resume, ckpt_gen = _should_resume_checkpoint(latest, CHECKPOINT_GENERATION)
        if can_resume:
            resume_path = str(latest)
        else:
            resume_path = None
            if latest.exists():
                print(
                    f"Checkpoint {latest.name} is generation={ckpt_gen!r} "
                    f"(expected {CHECKPOINT_GENERATION!r}) — starting fresh automatically for {CHECKPOINT_GENERATION}.",
                    flush=True,
                )
    cfg = TrainConfig(
        device=device,
        num_envs=use_num_envs,
        rollout_len=64,
        max_frames_per_mb=use_max_mb,
        ppo_epochs=use_ppo_epochs,
        target_kl=target_kl,
        channels_last=True,
        total_updates=10000,
        max_duration_seconds=minutes * 60.0,
        eval_every=use_eval_every,
        val_eval_every=use_val_eval_every,
        eval_official_max_seconds=90.0,
        eval_official_rollouts=eval_official_rollouts,
        eval_stall_patience_s=20.0,
        save_official_pb_ckpt=False,
        curriculum_mode="mid_tower",
        save_every=20,
        sync_every=sync_every if has_token else 0,
        sync_interval_minutes=sync_interval_minutes if has_token else 0.0,
        async_procgen=True,
        procgen_workers=use_workers,
        init_tower_pool_size=256,
        timeout_stagger_buckets=16,
        sp_buf_dtype="auto",
        compile_mode=use_compile,
        stagger_initial_timeouts=True,
        episode_timeout_jitter=0.15,
        resume_path=resume_path,
        checkpoint_generation=CHECKPOINT_GENERATION,
        use_amp=True,
        checkpoints_dir=str(checkpoints_dir),
        metrics_path=str(metrics_path),
        status_path=str(status_path),
    )

    def _sync_cb(_d: Path) -> None:
        res = push_runs_sync(
            checkpoints_dir=checkpoints_dir,
            metrics_path=metrics_path,
            repo_root=repo_root,
        )
        tag = "sync:" if res.get("ok") else "WARNING SYNC FAILED:"
        print(tag, res, flush=True)

    summary: dict[str, Any] = {}
    final_sync: dict[str, Any] | None = None
    try:
        summary = train_ppo(cfg, sync_callback=_sync_cb if has_token else None, status_tracker=tracker)
        print("Done:", summary, flush=True)
        tracker.set_state(
            "finished",
            "Idle (last run finished)",
            detail=f"Completed at upd {summary.get('update', '?')} ({summary.get('physics_fps', 0):,.0f} phys FPS)",
            update=summary.get("update"),
            force_heartbeat=True,
        )
    except Exception as exc:
        tracker.set_state("error", "Error", detail=str(exc)[:180], force_heartbeat=True)
        raise
    finally:
        if has_token:
            final_sync = push_runs_sync(
                checkpoints_dir=checkpoints_dir,
                metrics_path=metrics_path,
                repo_root=repo_root,
            )
            tag = "final sync:" if final_sync.get("ok") else "WARNING FINAL SYNC FAILED:"
            print(tag, final_sync, flush=True)
        tracker.close(flush_timeout=5.0)

    return {
        "hparams": hparams,
        "pull": pull_res,
        "summary": summary,
        "final_sync": final_sync,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Zero-maintenance Colab runner for alttco-zs v5")
    parser.add_argument("--minutes", type=float, default=60.0)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--val-eval-every", type=int, default=None)
    parser.add_argument("--sync-every", type=int, default=20)
    parser.add_argument("--sync-interval-minutes", type=float, default=10.0)
    parser.add_argument("--fresh-start", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-require-push", action="store_true")
    args = parser.parse_args(argv)
    run_colab_session(
        minutes=args.minutes,
        eval_every=args.eval_every,
        val_eval_every=args.val_eval_every,
        sync_every=args.sync_every,
        sync_interval_minutes=args.sync_interval_minutes,
        fresh_start=args.fresh_start,
        device=args.device,
        require_push_access=not args.no_require_push,
    )


if __name__ == "__main__":
    main()
