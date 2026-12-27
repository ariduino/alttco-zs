"""Typer CLI entrypoint for ALTTCO Zero-Shot (alttco-zs)."""

from __future__ import annotations

from pathlib import Path

import typer
import uvicorn
from rich.console import Console

from .config import (
    ALTTCO_GAME_DIR,
    CHECKPOINTS_DIR,
    DASHBOARD_HOST,
    DASHBOARD_PORT,
    GODOT_BIN,
    OFFICIAL_LEVEL_PATH,
    PROJECT_ROOT,
    VAL_OOD_PATH,
    VAL_SUITE_PATH,
)

app = typer.Typer(name="alttco-zs", help="ALTTCO Zero-Shot Level-Beater AI CLI")
console = Console()


@app.command()
def info() -> None:
    """Show paths, environment, and status (read-only)."""
    import torch

    console.print(f"[bold]Project root:[/bold] {PROJECT_ROOT}")
    console.print(f"[bold]ALTTCO_GAME_DIR (read-only):[/bold] {ALTTCO_GAME_DIR} (exists={ALTTCO_GAME_DIR.exists()})")
    console.print(f"[bold]Godot binary:[/bold] {GODOT_BIN} (exists={Path(GODOT_BIN).exists()})")
    console.print(f"[bold]PyTorch:[/bold] {torch.__version__} (MPS={torch.backends.mps.is_available()}, CUDA={torch.cuda.is_available()})")
    console.print(f"[bold]official_level.npz:[/bold] {OFFICIAL_LEVEL_PATH.exists()}")
    console.print(f"[bold]val_suite.npz:[/bold] {VAL_SUITE_PATH.exists()}")
    console.print(f"[bold]Dashboard port:[/bold] {DASHBOARD_PORT} (isolated from port 8000)")


@app.command("export-official")
def cmd_export_official() -> None:
    """Export official level geometry (numeric arrays only) read-only to data/official_level.npz."""
    from .sim.export_official import export_official_level

    data = export_official_level(ALTTCO_GAME_DIR, OFFICIAL_LEVEL_PATH)
    console.print(
        f"[green]Exported[/green] {OFFICIAL_LEVEL_PATH}: "
        f"{int(data['width'])}x{int(data['height'])}, solid={int(data['terrain_count'])}, specials={data['special_counts']}"
    )


@app.command("build-val-suite")
def cmd_build_val_suite(seed: int = 999991) -> None:
    """Generate and freeze 128 unseen validation towers (32/tier) into data/val_suite.npz."""
    from .procgen.generator import build_val_suite

    specs = build_val_suite(VAL_SUITE_PATH, seed=seed)
    console.print(f"[green]Saved[/green] {len(specs)} unseen towers to {VAL_SUITE_PATH}")


@app.command("build-val-ood")
def cmd_build_val_ood(seed: int = 888883, num_procgen: int = 24) -> None:
    """Generate and freeze OOD validation suite (variants + hand-crafted towers) into data/val_ood.npz."""
    from .procgen.generator import build_ood_val_suite

    specs = build_ood_val_suite(VAL_OOD_PATH, seed=seed, num_procgen=num_procgen)
    console.print(f"[green]Saved[/green] {len(specs)} OOD towers to {VAL_OOD_PATH}")


@app.command("inspect-chunks")
def cmd_inspect_chunks(
    seed: int = 42,
    tier: int = 4,
    scale: int = 4,
    out: Path = Path("evals/chunk_sheet.png"),
) -> None:
    """Render a 3x3 PNG contact sheet of all 8 archetypes + freeform constructive."""
    from .procgen.visualize import render_archetype_contact_sheet

    img = render_archetype_contact_sheet(seed=seed, tier=tier, scale=scale, out_path=out)
    console.print(f"[green]Rendered[/green] {out} ({img.width}x{img.height})")


@app.command()
def train(
    device: str = "auto",
    num_envs: int = 128,
    rollout_len: int = 64,
    total_updates: int = 100,
    start_tier: int = 1,
    eval_every: int = 10,
    eval_official_seconds: float = 180.0,
    max_frames_per_mb: int = 4096,
    save_every: int = 10,
    sync_every: int = 0,
    sync_interval_minutes: float = 10.0,
    refresh_on_done: bool = True,
    async_procgen: bool = True,
    no_async_procgen: bool = False,
    compile_mode: str = "",
    eval_stall_patience_s: float = 0.0,
    resume: str = "",
    seed: int = 42,
    max_minutes: float = 0.0,
    no_domain_rand: bool = False,
) -> None:
    """Run 30 Hz Recurrent PPO training on procedural towers."""
    from .eval.github_sync import push_runs_sync
    from .train.ppo import TrainConfig, train_ppo

    cfg = TrainConfig(
        device=device,
        num_envs=num_envs,
        rollout_len=rollout_len,
        total_updates=total_updates,
        start_tier=start_tier,
        eval_every=eval_every,
        eval_official_max_seconds=eval_official_seconds,
        eval_stall_patience_s=eval_stall_patience_s,
        max_frames_per_mb=max_frames_per_mb,
        save_every=save_every,
        sync_every=sync_every,
        sync_interval_minutes=sync_interval_minutes,
        refresh_on_done=refresh_on_done,
        async_procgen=(async_procgen and not no_async_procgen),
        compile_mode=compile_mode,
        resume_path=resume or None,
        seed=seed,
        max_duration_seconds=max_minutes * 60.0,
        domain_rand=not no_domain_rand,
    )
    cb = (lambda _d: push_runs_sync()) if (sync_every > 0 or sync_interval_minutes > 0.0) else None
    summary = train_ppo(cfg, sync_callback=cb)
    console.print(summary)


@app.command("eval-sim")
def cmd_eval_sim(
    checkpoint: Path = CHECKPOINTS_DIR / "latest.pt",
    device: str = "auto",
    max_seconds: float = 60.0,
) -> None:
    """Run fast deterministic in-sim zero-shot eval on val_suite + official_level."""
    from .eval.sim_eval import eval_official_sim, eval_val_suite
    from .model.network import load_checkpoint
    from .train.ppo import resolve_device

    dev = resolve_device(device)
    model, _ = load_checkpoint(checkpoint, device=dev)
    val_res = eval_val_suite(model, device=dev)
    off_res = eval_official_sim(model, device=dev, max_seconds=max_seconds)
    console.print("[bold]Val Suite:[/bold]", val_res)
    console.print("[bold]Official (in-sim):[/bold]", {k: v for k, v in off_res.items() if k != "trajectory"})


@app.command("eval-godot")
def cmd_eval_godot(
    checkpoint: Path = CHECKPOINTS_DIR / "latest.pt",
    max_seconds: float = 180.0,
) -> None:
    """Run authentic Frame-0 zero-shot evaluation inside real headless Godot."""
    from .eval.godot_eval import eval_official_godot

    rep = eval_official_godot(checkpoint, max_seconds=max_seconds)
    console.print("[bold]Official (Real Godot):[/bold]", {k: v for k, v in rep.items() if k not in ("actions", "trajectory")})


@app.command("sync-pull")
def cmd_sync_pull() -> None:
    """Pull checkpoints and metrics.jsonl from GitHub runs-sync branch."""
    from .eval.github_sync import pull_runs_sync

    console.print(pull_runs_sync())


@app.command("sync-push")
def cmd_sync_push() -> None:
    """Squash-push checkpoints and metrics.jsonl to GitHub runs-sync branch."""
    from .eval.github_sync import push_runs_sync

    console.print(push_runs_sync())


@app.command()
def bench(
    device: str = "auto",
    num_envs: int = 128,
    rollout_len: int = 64,
    updates: int = 5,
    compile_mode: str = "",
    sp_buf_dtype: str = "auto",
    stride2_stem: bool = False,
    small_cnn: bool = False,
) -> None:
    """Benchmark v5 training throughput in a temp dir and estimate M frames / Colab CU."""
    import tempfile

    from .train.ppo import TrainConfig, train_ppo

    widths = (16, 32, 32) if small_cnn else (32, 64, 64)
    with tempfile.TemporaryDirectory(prefix="alttco_zs_bench_") as td:
        td_path = Path(td)
        cfg = TrainConfig(
            device=device,
            num_envs=num_envs,
            rollout_len=rollout_len,
            total_updates=updates,
            eval_every=0,
            save_every=0,
            sync_every=0,
            sync_interval_minutes=0.0,
            async_procgen=True,
            compile_mode=compile_mode,
            sp_buf_dtype=sp_buf_dtype,
            stride2_stem=stride2_stem,
            cnn_widths=widths,
            checkpoints_dir=str(td_path / "ckpt"),
            metrics_path=str(td_path / "metrics.jsonl"),
            status_path=str(td_path / "status.json"),
        )
        summary = train_ppo(cfg)

    phys_fps = float(summary.get("physics_fps", 0.0))
    dec_fps = float(summary.get("decision_fps", 0.0))
    frames_per_hr = phys_fps * 3600.0
    console.print(
        f"[bold green]Bench done[/bold green] ({summary.get('device')}, B={num_envs}, T={rollout_len}, "
        f"compile={compile_mode or 'off'}, sp_buf={sp_buf_dtype}): "
        f"[bold]{phys_fps:,.0f} phys FPS[/bold] ({dec_fps:,.0f} dec FPS)"
    )
    console.print("Estimated Million physics frames / Colab Compute Unit (at this FPS):")
    for label, cu_per_hr in (
        ("T4 Standard", 1.8),
        ("L4 Standard", 4.4),
        ("L4 High-RAM", 5.1),
        ("A100", 13.5),
    ):
        mf_cu = (frames_per_hr / cu_per_hr) / 1e6
        console.print(f"  - {label:12s} (~{cu_per_hr:4.1f} CU/hr): {mf_cu:6.1f} M frames/CU")


@app.command("colab-run")
def cmd_colab_run(
    minutes: float = 60.0,
    eval_every: int = 40,
    val_eval_every: int = 80,
    sync_every: int = 20,
    sync_interval_minutes: float = 10.0,
    fresh_start: bool = False,
    device: str = "cuda",
) -> None:
    """Run a zero-maintenance v5 Colab training session (GPU sizing, preflight, sync)."""
    from .colab_runner import run_colab_session

    run_colab_session(
        minutes=minutes,
        eval_every=eval_every,
        val_eval_every=val_eval_every,
        sync_every=sync_every,
        sync_interval_minutes=sync_interval_minutes,
        fresh_start=fresh_start,
        device=device,
    )


@app.command()
def dashboard(host: str = DASHBOARD_HOST, port: int = DASHBOARD_PORT) -> None:
    """Start the standalone monitoring dashboard, phone monitor & Infinite Tower Demo (port 8001)."""
    from .dashboard.server import _detect_lan_ip

    console.print(f"[green]Starting ALTTCO Zero-Shot Dashboard[/green] at http://127.0.0.1:{port} (bound {host}:{port})")
    if host == "0.0.0.0":
        lan_ip = _detect_lan_ip()
        if lan_ip:
            console.print(f"[cyan]Read-only Phone Monitor (Wi-Fi):[/cyan] http://{lan_ip}:{port}/monitor")
    uvicorn.run("alttco_zs.dashboard.server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
