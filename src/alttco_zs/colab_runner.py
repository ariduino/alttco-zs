"""Zero-maintenance Colab session runner for ALTTCO Zero-Shot (alttco-zs).

Keeps all GPU sizing, checkpoint pulling, GH_TOKEN write preflight checks,
v2 TrainConfig hyperparameters, and final runs-sync pushing in Git so a tiny
2-cell Drive notebook never goes stale across future upgrades.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import torch

from .config import CHECKPOINTS_DIR, METRICS_PATH, PROJECT_ROOT
from .eval.github_sync import pull_runs_sync, push_runs_sync, verify_push_access
from .train.ppo import TrainConfig, train_ppo


class PreflightError(RuntimeError):
    """Raised when GH_TOKEN fails the preflight write-access check before training."""


def select_cuda_hparams(vram_gb: float, gpu_name: str = "") -> dict[str, Any]:
    """Select VRAM-safe v2 rollout/minibatch settings for the detected Colab GPU."""
    if vram_gb >= 20.0:
        # v2 bf16 sp_buf halves VRAM -> unlocks B=2048 on L4 (22 GB) and A100
        return {
            "gpu_name": gpu_name,
            "vram_gb": round(float(vram_gb), 1),
            "num_envs": 2048,
            "max_frames_per_mb": 8192,
            "compile_mode": "default",
        }
    return {
        "gpu_name": gpu_name,
        "vram_gb": round(float(vram_gb), 1),
        "num_envs": 1024,
        "max_frames_per_mb": 4096,
        "compile_mode": "default",
    }


def run_colab_session(
    minutes: float = 60.0,
    eval_every: int = 40,
    sync_every: int = 20,
    sync_interval_minutes: float = 10.0,
    require_push_access: bool = True,
    num_envs: int | None = None,
    max_frames_per_mb: int | None = None,
    compile_mode: str | None = None,
    device: str = "cuda",
    checkpoints_dir: Path = CHECKPOINTS_DIR,
    metrics_path: Path = METRICS_PATH,
    repo_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Run a self-contained v2 training session with pull, preflight, and guaranteed final sync."""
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
            "compile_mode": "",
        }

    use_num_envs = int(num_envs if num_envs is not None else hparams["num_envs"])
    use_max_mb = int(max_frames_per_mb if max_frames_per_mb is not None else hparams["max_frames_per_mb"])
    use_compile = str(compile_mode if compile_mode is not None else hparams["compile_mode"])
    hparams["num_envs"] = use_num_envs
    hparams["max_frames_per_mb"] = use_max_mb
    hparams["compile_mode"] = use_compile

    print(
        f"Hardware: {hparams['gpu_name']} ({hparams['vram_gb']:.1f} GB VRAM) -> "
        f"NUM_ENVS={use_num_envs}, MAX_FRAMES_MB={use_max_mb}, compile={use_compile or 'off'}",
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

    latest = checkpoints_dir / "latest.pt"
    cfg = TrainConfig(
        device=device,
        num_envs=use_num_envs,
        rollout_len=64,
        max_frames_per_mb=use_max_mb,
        total_updates=10000,
        max_duration_seconds=minutes * 60.0,
        eval_every=eval_every,
        eval_official_max_seconds=180.0,
        eval_stall_patience_s=25.0,
        save_every=20,
        sync_every=sync_every if has_token else 0,
        sync_interval_minutes=sync_interval_minutes if has_token else 0.0,
        async_procgen=True,
        sp_buf_dtype="auto",
        compile_mode=use_compile,
        stagger_initial_timeouts=True,
        episode_timeout_jitter=0.15,
        resume_path=str(latest) if latest.exists() else None,
        use_amp=True,
        checkpoints_dir=str(checkpoints_dir),
        metrics_path=str(metrics_path),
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
        summary = train_ppo(cfg, sync_callback=_sync_cb if has_token else None)
        print("Done:", summary, flush=True)
    finally:
        if has_token:
            final_sync = push_runs_sync(
                checkpoints_dir=checkpoints_dir,
                metrics_path=metrics_path,
                repo_root=repo_root,
            )
            tag = "final sync:" if final_sync.get("ok") else "WARNING FINAL SYNC FAILED:"
            print(tag, final_sync, flush=True)

    return {
        "hparams": hparams,
        "pull": pull_res,
        "summary": summary,
        "final_sync": final_sync,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Zero-maintenance Colab runner for alttco-zs")
    parser.add_argument("--minutes", type=float, default=60.0)
    parser.add_argument("--eval-every", type=int, default=40)
    parser.add_argument("--sync-every", type=int, default=20)
    parser.add_argument("--sync-interval-minutes", type=float, default=10.0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-require-push", action="store_true")
    args = parser.parse_args(argv)
    run_colab_session(
        minutes=args.minutes,
        eval_every=args.eval_every,
        sync_every=args.sync_every,
        sync_interval_minutes=args.sync_interval_minutes,
        device=args.device,
        require_push_access=not args.no_require_push,
    )


if __name__ == "__main__":
    main()
