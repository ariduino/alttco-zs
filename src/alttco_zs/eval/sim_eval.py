"""Fast deterministic in-sim zero-shot evaluator (val_suite + official level)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..config import OFFICIAL_LEVEL_PATH, VAL_OOD_PATH, VAL_SUITE_PATH
from ..model.network import IMPALAGRUActorCritic
from ..procgen.generator import load_ood_val_suite, load_val_suite
from ..sim.constants import DECISION_HZ, FRAME_SKIP, PHYSICS_HZ, TILE_SIZE
from ..sim.domain_rand import DomainRandConfig
from ..sim.env_batch import ALTTCOBatchEnv
from ..sim.export_official import export_official_level
from ..sim.level_batch import LevelSpec, compute_horizon_steps, spec_climb_tiles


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
        "trajectory": traj,
    }


@torch.no_grad()
def eval_official_multiseed_sim(
    model: IMPALAGRUActorCritic,
    device: torch.device | str = "cpu",
    max_seconds: float = 180.0,
    official_path: Path = OFFICIAL_LEVEL_PATH,
    num_rollouts: int = 16,
    seed: int = 12345,
    milestone_tiles: tuple[int, ...] = (50, 100, 200),
) -> dict[str, Any]:
    """Batched K-rollout official eval (1 greedy + K-1 stochastic), full horizon, NO stall exit."""
    if not official_path.exists():
        export_official_level(out_path=official_path)
    spec = LevelSpec.from_npz(official_path, name="official")
    k_rollouts = max(1, int(num_rollouts))
    env = ALTTCOBatchEnv([spec] * k_rollouts, device=device, domain_rand=DomainRandConfig(enabled=False))

    was_training = model.training
    model.eval()

    max_steps = int(max_seconds * DECISION_HZ)
    sp, pr = env.build_obs()
    h = model.initial_hidden(k_rollouts, device=device)
    done_prev = torch.zeros(k_rollouts, dtype=torch.bool, device=device)

    spawn_y = float(spec.spawn_xy[1])
    goal_y = 0.5 * (float(spec.goal_rect[1]) + float(spec.goal_rect[3]))
    best_y = env.y.clone()
    finished = torch.zeros(k_rollouts, dtype=torch.bool, device=device)
    completion_step = torch.zeros(k_rollouts, dtype=torch.long, device=device)
    sample_gen = torch.Generator(device="cpu").manual_seed(int(seed))

    for step_idx in range(max_steps):
        logits, _v, h = model.forward_step(sp, pr, h, done_prev=done_prev)
        if k_rollouts == 1:
            action = torch.argmax(logits, dim=-1)
        else:
            greedy_a = torch.argmax(logits[:1], dim=-1)
            probs_cpu = torch.softmax(logits[1:].float(), dim=-1).detach().cpu()
            stoch_a = torch.multinomial(probs_cpu, num_samples=1, generator=sample_gen).squeeze(-1).to(logits.device)
            action = torch.cat([greedy_a, stoch_a], dim=0)

        sp, pr, comp = env.step(action, frame_skip=FRAME_SKIP)
        still_eval = ~finished
        best_y = torch.where(still_eval, torch.minimum(best_y, env.y), best_y)
        newly_done = comp & still_eval
        completion_step = torch.where(newly_done, torch.full_like(completion_step, step_idx + 1), completion_step)
        finished = finished | newly_done
        if bool(finished.all().item()):
            break

    if was_training:
        model.train()

    best_y_list = [float(v) for v in best_y.detach().cpu().tolist()]
    fin_list = [bool(v) for v in finished.detach().cpu().tolist()]
    cstep_list = [int(v) for v in completion_step.detach().cpu().tolist()]

    prog_each = [
        100.0 if fin_list[i] else _progress_pct(spawn_y, goal_y, best_y_list[i])
        for i in range(k_rollouts)
    ]
    climbed_each = [max(0.0, (spawn_y - best_y_list[i]) / float(TILE_SIZE)) for i in range(k_rollouts)]
    reach_probs = {
        str(int(ht)): round(float(np.mean([c >= ht for c in climbed_each])), 4)
        for ht in milestone_tiles
    }
    comp_times = [
        cstep_list[i] * FRAME_SKIP / float(PHYSICS_HZ)
        for i in range(k_rollouts)
        if fin_list[i]
    ]
    prog_med = float(np.median(prog_each))
    prog_mean = float(np.mean(prog_each))
    prog_best = float(np.max(prog_each))
    t_med = float(np.median(comp_times)) if comp_times else None
    t_mean = float(np.mean(comp_times)) if comp_times else None
    t_min = float(np.min(comp_times)) if comp_times else None
    greedy_time = (cstep_list[0] * FRAME_SKIP / float(PHYSICS_HZ)) if fin_list[0] else float(max_seconds)

    return {
        "num_rollouts": k_rollouts,
        "max_seconds": float(max_seconds),
        "greedy_progress_pct": round(prog_each[0], 2),
        "greedy_completed": fin_list[0],
        "greedy_time_s": round(greedy_time, 2),
        "greedy_best_y": round(best_y_list[0], 2),
        "greedy_vs_stoch_gap": round(prog_each[0] - prog_mean, 2),
        "progress_median_pct": round(prog_med, 2),
        "progress_mean_pct": round(prog_mean, 2),
        "progress_best_pct": round(prog_best, 2),
        "progress_pct": round(prog_med, 2),
        "completion_rate": round(float(np.mean(fin_list)), 4),
        "completed": bool(comp_times),
        "time_median_s": round(t_med, 2) if t_med is not None else None,
        "time_mean_s": round(t_mean, 2) if t_mean is not None else None,
        "time_min_s": round(t_min, 2) if t_min is not None else None,
        "time_s": round(t_med, 2) if t_med is not None else round(float(max_seconds), 2),
        "best_y": round(float(min(best_y_list)), 2),
        "height_climbed_tiles": round(float(max(climbed_each)), 2),
        "reach_probs": reach_probs,
    }


@torch.no_grad()
def eval_val_suite(
    model: IMPALAGRUActorCritic,
    device: torch.device | str = "cpu",
    val_path: Path = VAL_SUITE_PATH,
    max_steps_per_tier: dict[int, int] | None = None,
    stall_patience_s: float = 0.0,
    deterministic: bool = True,
) -> dict[str, Any]:
    """Zero-shot evaluation across all frozen unseen towers in val_suite.npz (height-proportional defaults)."""
    specs = load_val_suite(val_path)

    was_training = model.training
    model.eval()

    tier_wins_vs: dict[int, list[int]] = {1: [], 2: [], 3: [], 4: []}
    tier_progs_vs: dict[int, list[float]] = {1: [], 2: [], 3: [], 4: []}
    arch_wins_vs: dict[str, list[int]] = {}
    arch_chunk_cross_vs: dict[str, list[int]] = {}

    env = ALTTCOBatchEnv(specs, device=device, domain_rand=DomainRandConfig(enabled=False))
    B = len(specs)
    sp, pr = env.build_obs()
    h = model.initial_hidden(B, device=device)
    done_prev = torch.zeros(B, dtype=torch.bool, device=device)
    best_y = env.y.clone()
    spawn_y = torch.tensor([s.spawn_xy[1] for s in specs], dtype=torch.float32, device=device)
    goal_y = torch.tensor([0.5 * (s.goal_rect[1] + s.goal_rect[3]) for s in specs], dtype=torch.float32, device=device)
    if max_steps_per_tier is not None:
        limits_list = [int(max_steps_per_tier.get(s.tier, 600)) for s in specs]
    else:
        limits_list = [compute_horizon_steps(spec_climb_tiles(s)) for s in specs]
    limits_t = torch.tensor(limits_list, dtype=torch.long, device=device)
    finished = torch.zeros(B, dtype=torch.bool, device=device)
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
        finished = finished | (comp & still_eval)
        if stall_steps > 0:
            steps_since_improve = torch.where(
                improved,
                torch.zeros_like(steps_since_improve),
                steps_since_improve + still_eval.long(),
            )
            stalled = stalled | (still_eval & (~finished) & (steps_since_improve >= stall_steps))
        active = step_idx + 1 < limits_t
        if (finished | stalled | (~active)).all():
            break

    spans = torch.clamp_min(spawn_y - goal_y, 1.0)
    progs = torch.clamp((spawn_y - best_y) / spans * 100.0, 0.0, 100.0)
    for i, s in enumerate(specs):
        w = 1 if bool(finished[i]) else 0
        p = 100.0 if w else float(progs[i].item())
        by = float(best_y[i].item())
        tier_wins_vs[s.tier].append(w)
        tier_progs_vs[s.tier].append(p)
        for arch in set(s.archetypes):
            arch_wins_vs.setdefault(arch, []).append(w)
        for cy, arch in zip(s.chunk_ys, s.archetypes):
            crossed = 1 if (w == 1 or by < float(cy)) else 0
            arch_chunk_cross_vs.setdefault(arch, []).append(crossed)

    if was_training:
        model.train()

    tier_win_rates = {t: (float(np.mean(v)) if v else 0.0) for t, v in tier_wins_vs.items()}
    tier_mean_prog = {t: (float(np.mean(v)) if v else 0.0) for t, v in tier_progs_vs.items()}
    all_w = [w for vs in tier_wins_vs.values() for w in vs]
    all_p = [p for vs in tier_progs_vs.values() for p in vs]
    arch_breakdown = {k: round(float(np.mean(v)), 3) for k, v in sorted(arch_wins_vs.items())}
    arch_chunk_breakdown = {k: round(float(np.mean(v)), 4) for k, v in sorted(arch_chunk_cross_vs.items())}
    return {
        "overall_win_rate": round(float(np.mean(all_w)) if all_w else 0.0, 4),
        "overall_mean_prog_pct": round(float(np.mean(all_p)) if all_p else 0.0, 2),
        "tier_win_rates": {k: round(v, 4) for k, v in tier_win_rates.items()},
        "tier_mean_prog_pct": {k: round(v, 2) for k, v in tier_mean_prog.items()},
        "archetype_win_rates": arch_breakdown,
        "archetype_chunk_cross_rates": arch_chunk_breakdown,
    }


@torch.no_grad()
def eval_ood_suite(
    model: IMPALAGRUActorCritic,
    device: torch.device | str = "cpu",
    ood_path: Path = VAL_OOD_PATH,
    max_steps_per_tier: dict[int, int] | None = None,
    stall_patience_s: float = 0.0,
    deterministic: bool = True,
) -> dict[str, Any]:
    """Zero-shot evaluation across the OOD validation suite (data/val_ood.npz)."""
    if not ood_path.exists():
        load_ood_val_suite(ood_path)
    return eval_val_suite(
        model,
        device=device,
        val_path=ood_path,
        max_steps_per_tier=max_steps_per_tier,
        stall_patience_s=stall_patience_s,
        deterministic=deterministic,
    )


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
    if max_steps_per_tier is not None:
        val_limits = [int(max_steps_per_tier.get(s.tier, 600)) for s in val_specs]
    else:
        val_limits = [compute_horizon_steps(spec_climb_tiles(s)) for s in val_specs]
    limits_list = val_limits + [max_off_steps]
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
    arch_chunk_cross: dict[str, list[int]] = {}
    spans = torch.clamp_min(spawn_y - goal_y, 1.0)
    progs = torch.clamp((spawn_y - best_y) / spans * 100.0, 0.0, 100.0)

    for i, s in enumerate(val_specs):
        w = 1 if bool(finished[i]) else 0
        p = 100.0 if w else float(progs[i].item())
        by = float(best_y[i].item())
        tier_wins[s.tier].append(w)
        tier_progs[s.tier].append(p)
        for arch in set(s.archetypes):
            arch_wins.setdefault(arch, []).append(w)
        for cy, arch in zip(s.chunk_ys, s.archetypes):
            crossed = 1 if (w == 1 or by < float(cy)) else 0
            arch_chunk_cross.setdefault(arch, []).append(crossed)

    tier_win_rates = {t: (float(np.mean(v)) if v else 0.0) for t, v in tier_wins.items()}
    tier_mean_prog = {t: (float(np.mean(v)) if v else 0.0) for t, v in tier_progs.items()}
    all_w = [w for vs in tier_wins.values() for w in vs]
    all_p = [p for vs in tier_progs.values() for p in vs]
    arch_breakdown = {k: round(float(np.mean(v)), 3) for k, v in sorted(arch_wins.items())}
    arch_chunk_breakdown = {k: round(float(np.mean(v)), 4) for k, v in sorted(arch_chunk_cross.items())}
    val_res = {
        "overall_win_rate": round(float(np.mean(all_w)) if all_w else 0.0, 4),
        "overall_mean_prog_pct": round(float(np.mean(all_p)) if all_p else 0.0, 2),
        "tier_win_rates": {k: round(v, 4) for k, v in tier_win_rates.items()},
        "tier_mean_prog_pct": {k: round(v, 2) for k, v in tier_mean_prog.items()},
        "archetype_win_rates": arch_breakdown,
        "archetype_chunk_cross_rates": arch_chunk_breakdown,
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
