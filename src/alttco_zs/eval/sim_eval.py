"""Fast deterministic in-sim zero-shot evaluator (val_suite + official level)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..config import OFFICIAL_LEVEL_PATH, VAL_SUITE_PATH
from ..model.network import IMPALAGRUActorCritic
from ..procgen.generator import load_val_suite
from ..sim.constants import DECISION_HZ, FRAME_SKIP, PHYSICS_HZ, TILE_SIZE
from ..sim.domain_rand import DomainRandConfig
from ..sim.env_batch import ALTTCOBatchEnv
from ..sim.export_official import export_official_level
from ..sim.level_batch import LevelSpec


def _progress_pct(spawn_y: float, goal_y: float, best_y: float) -> float:
    span = max(1.0, spawn_y - goal_y)
    return float(max(0.0, min(100.0, (spawn_y - best_y) / span * 100.0)))


@torch.no_grad()
def eval_official_sim(
    model: IMPALAGRUActorCritic,
    device: torch.device | str = "cpu",
    max_seconds: float = 180.0,
    official_path: Path = OFFICIAL_LEVEL_PATH,
    deterministic: bool = True,
) -> dict[str, Any]:
    """Zero-shot Frame-0 evaluation on data/official_level.npz inside PyTorch sim."""
    if not official_path.exists():
        export_official_level(out_path=official_path)
    spec = LevelSpec.from_npz(official_path, name="official")
    env = ALTTCOBatchEnv([spec], device=device, domain_rand=DomainRandConfig(enabled=False))

    was_training = model.training
    model.eval()

    max_steps = int(max_seconds * DECISION_HZ)
    sp, pr = env.build_obs()
    h = model.initial_hidden(1, device=device)
    done_prev = torch.zeros(1, dtype=torch.bool, device=device)

    spawn_y = spec.spawn_xy[1]
    goal_y = 0.5 * (spec.goal_rect[1] + spec.goal_rect[3])
    best_y = spawn_y
    completed = False
    completion_step: int | None = None
    traj: list[list[float]] = []

    for step_idx in range(max_steps):
        action, _lp, _v, h = model.act(sp, pr, h, done_prev=done_prev, deterministic=deterministic)
        sp, pr, comp = env.step(action, frame_skip=FRAME_SKIP)
        py = float(env.y[0].item())
        px = float(env.x[0].item())
        if py < best_y:
            best_y = py
        if step_idx % 4 == 0:
            traj.append([round(px, 1), round(py, 1), 1 if bool(env.is_frozen[0]) else 0, step_idx * FRAME_SKIP])
        if bool(comp[0]):
            completed = True
            completion_step = step_idx + 1
            break

    if was_training:
        model.train()

    prog = 100.0 if completed else _progress_pct(spawn_y, goal_y, best_y)
    frames = (completion_step * FRAME_SKIP) if (completed and completion_step is not None) else (max_steps * FRAME_SKIP)
    return {
        "completed": completed,
        "progress_pct": round(prog, 2),
        "time_s": round(frames / float(PHYSICS_HZ), 2),
        "best_y": round(best_y, 2),
        "height_climbed_tiles": round(max(0.0, spawn_y - best_y) / TILE_SIZE, 2),
        "frames": int(frames),
        "trajectory": traj[-400:],
    }


@torch.no_grad()
def eval_val_suite(
    model: IMPALAGRUActorCritic,
    device: torch.device | str = "cpu",
    val_path: Path = VAL_SUITE_PATH,
    max_steps_per_tier: dict[int, int] | None = None,
    deterministic: bool = True,
) -> dict[str, Any]:
    """Zero-shot evaluation across all 50 frozen unseen towers in val_suite.npz (single batched GPU pass)."""
    specs = load_val_suite(val_path)
    step_limits = max_steps_per_tier or {1: 300, 2: 500, 3: 800, 4: 1200}

    was_training = model.training
    model.eval()

    tier_wins: dict[int, list[int]] = {1: [], 2: [], 3: [], 4: []}
    tier_progs: dict[int, list[float]] = {1: [], 2: [], 3: [], 4: []}
    arch_wins: dict[str, list[int]] = {}

    env = ALTTCOBatchEnv(specs, device=device, domain_rand=DomainRandConfig(enabled=False))
    B = len(specs)
    sp, pr = env.build_obs()
    h = model.initial_hidden(B, device=device)
    done_prev = torch.zeros(B, dtype=torch.bool, device=device)
    best_y = env.y.clone()
    spawn_y = torch.tensor([s.spawn_xy[1] for s in specs], dtype=torch.float32, device=device)
    goal_y = torch.tensor([0.5 * (s.goal_rect[1] + s.goal_rect[3]) for s in specs], dtype=torch.float32, device=device)
    limits_t = torch.tensor([int(step_limits.get(s.tier, 600)) for s in specs], dtype=torch.long, device=device)
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    active = torch.ones(B, dtype=torch.bool, device=device)
    max_s = int(limits_t.max().item())

    for step_idx in range(max_s):
        action, _lp, _v, h = model.act(sp, pr, h, done_prev=done_prev, deterministic=deterministic)
        sp, pr, comp = env.step(action, frame_skip=FRAME_SKIP)
        still_eval = active & (~finished)
        best_y = torch.where(still_eval, torch.minimum(best_y, env.y), best_y)
        finished = finished | (comp & active)
        active = step_idx + 1 < limits_t
        if (finished | (~active)).all():
            break

    spans = torch.clamp_min(spawn_y - goal_y, 1.0)
    progs = torch.clamp((spawn_y - best_y) / spans * 100.0, 0.0, 100.0)
    for i, s in enumerate(specs):
        w = 1 if bool(finished[i]) else 0
        p = 100.0 if w else float(progs[i].item())
        tier_wins[s.tier].append(w)
        tier_progs[s.tier].append(p)
        for arch in set(s.archetypes):
            arch_wins.setdefault(arch, []).append(w)

    if was_training:
        model.train()

    tier_win_rates = {t: (float(np.mean(v)) if v else 0.0) for t, v in tier_wins.items()}
    tier_mean_prog = {t: (float(np.mean(v)) if v else 0.0) for t, v in tier_progs.items()}
    all_w = [w for vs in tier_wins.values() for w in vs]
    all_p = [p for vs in tier_progs.values() for p in vs]
    arch_breakdown = {k: round(float(np.mean(v)), 3) for k, v in sorted(arch_wins.items())}
    return {
        "overall_win_rate": round(float(np.mean(all_w)) if all_w else 0.0, 4),
        "overall_mean_prog_pct": round(float(np.mean(all_p)) if all_p else 0.0, 2),
        "tier_win_rates": {k: round(v, 4) for k, v in tier_win_rates.items()},
        "tier_mean_prog_pct": {k: round(v, 2) for k, v in tier_mean_prog.items()},
        "archetype_win_rates": arch_breakdown,
    }


@torch.no_grad()
def eval_combined_sim(
    model: IMPALAGRUActorCritic,
    device: torch.device | str = "cpu",
    val_path: Path = VAL_SUITE_PATH,
    official_path: Path = OFFICIAL_LEVEL_PATH,
    max_official_seconds: float = 180.0,
    max_steps_per_tier: dict[int, int] | None = None,
    stall_patience_s: float = 0.0,
    deterministic: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Combined single-batch GPU eval over val_suite (50) + official_level (1) with optional stall early-exit."""
    if not official_path.exists():
        export_official_level(out_path=official_path)
    val_specs = load_val_suite(val_path)
    off_spec = LevelSpec.from_npz(official_path, name="official")
    specs = [*val_specs, off_spec]
    off_idx = len(val_specs)
    step_limits = max_steps_per_tier or {1: 300, 2: 500, 3: 800, 4: 1200}
    max_off_steps = int(max_official_seconds * DECISION_HZ)

    was_training = model.training
    model.eval()

    env = ALTTCOBatchEnv(specs, device=device, domain_rand=DomainRandConfig(enabled=False))
    B = len(specs)
    sp, pr = env.build_obs()
    h = model.initial_hidden(B, device=device)
    done_prev = torch.zeros(B, dtype=torch.bool, device=device)
    best_y = env.y.clone()
    spawn_y = torch.tensor([s.spawn_xy[1] for s in specs], dtype=torch.float32, device=device)
    goal_y = torch.tensor([0.5 * (s.goal_rect[1] + s.goal_rect[3]) for s in specs], dtype=torch.float32, device=device)
    limits_list = [int(step_limits.get(s.tier, 600)) for s in val_specs] + [max_off_steps]
    limits_t = torch.tensor(limits_list, dtype=torch.long, device=device)

    finished = torch.zeros(B, dtype=torch.bool, device=device)
    completion_step = torch.zeros(B, dtype=torch.long, device=device)
    stalled = torch.zeros(B, dtype=torch.bool, device=device)
    steps_since_improve = torch.zeros(B, dtype=torch.long, device=device)
    active = torch.ones(B, dtype=torch.bool, device=device)

    stall_steps = int(stall_patience_s * DECISION_HZ) if stall_patience_s > 0.0 else 0
    max_s = int(limits_t.max().item())

    for step_idx in range(max_s):
        action, _lp, _v, h = model.act(sp, pr, h, done_prev=done_prev, deterministic=deterministic)
        sp, pr, comp = env.step(action, frame_skip=FRAME_SKIP)
        still_eval = active & (~finished) & (~stalled)
        improved = still_eval & (env.y < (best_y - 1.0))
        best_y = torch.where(still_eval, torch.minimum(best_y, env.y), best_y)
        newly_done = comp & still_eval
        completion_step = torch.where(newly_done, torch.full_like(completion_step, step_idx + 1), completion_step)
        finished = finished | newly_done
        if stall_steps > 0:
            steps_since_improve = torch.where(
                improved,
                torch.zeros_like(steps_since_improve),
                steps_since_improve + still_eval.long(),
            )
            stalled = stalled | (still_eval & (~finished) & (steps_since_improve >= stall_steps))
        active = (step_idx + 1) < limits_t
        if (finished | stalled | (~active)).all():
            break

    if was_training:
        model.train()

    tier_wins: dict[int, list[int]] = {1: [], 2: [], 3: [], 4: []}
    tier_progs: dict[int, list[float]] = {1: [], 2: [], 3: [], 4: []}
    arch_wins: dict[str, list[int]] = {}
    spans = torch.clamp_min(spawn_y - goal_y, 1.0)
    progs = torch.clamp((spawn_y - best_y) / spans * 100.0, 0.0, 100.0)

    for i, s in enumerate(val_specs):
        w = 1 if bool(finished[i]) else 0
        p = 100.0 if w else float(progs[i].item())
        tier_wins[s.tier].append(w)
        tier_progs[s.tier].append(p)
        for arch in set(s.archetypes):
            arch_wins.setdefault(arch, []).append(w)

    tier_win_rates = {t: (float(np.mean(v)) if v else 0.0) for t, v in tier_wins.items()}
    tier_mean_prog = {t: (float(np.mean(v)) if v else 0.0) for t, v in tier_progs.items()}
    all_w = [w for vs in tier_wins.values() for w in vs]
    all_p = [p for vs in tier_progs.values() for p in vs]
    arch_breakdown = {k: round(float(np.mean(v)), 3) for k, v in sorted(arch_wins.items())}
    val_res = {
        "overall_win_rate": round(float(np.mean(all_w)) if all_w else 0.0, 4),
        "overall_mean_prog_pct": round(float(np.mean(all_p)) if all_p else 0.0, 2),
        "tier_win_rates": {k: round(v, 4) for k, v in tier_win_rates.items()},
        "tier_mean_prog_pct": {k: round(v, 2) for k, v in tier_mean_prog.items()},
        "archetype_win_rates": arch_breakdown,
    }

    off_completed = bool(finished[off_idx])
    off_best_y = float(best_y[off_idx].item())
    off_spawn_y = float(spawn_y[off_idx].item())
    off_goal_y = float(goal_y[off_idx].item())
    off_prog = 100.0 if off_completed else _progress_pct(off_spawn_y, off_goal_y, off_best_y)
    off_frames = (int(completion_step[off_idx].item()) * FRAME_SKIP) if off_completed else (max_off_steps * FRAME_SKIP)
    off_res = {
        "completed": off_completed,
        "progress_pct": round(off_prog, 2),
        "time_s": round(off_frames / float(PHYSICS_HZ), 2),
        "best_y": round(off_best_y, 2),
        "height_climbed_tiles": round(max(0.0, off_spawn_y - off_best_y) / TILE_SIZE, 2),
        "frames": int(off_frames),
        "trajectory": [],
        "stalled": bool(stalled[off_idx]),
    }
    return val_res, off_res
