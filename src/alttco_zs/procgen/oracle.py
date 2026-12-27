"""Sim-based batched macro-action oracle verifier & par-time estimator (G2)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from ..sim.constants import BIT_JUMP, BIT_LEFT, BIT_RIGHT, FRAME_SKIP, PHYSICS_HZ, TILE_SIZE
from ..sim.domain_rand import DomainRandConfig
from ..sim.env_batch import ALTTCOBatchEnv
from ..sim.level_batch import LevelSpec
from .chunk import Chunk, stack_chunks_to_level
from .verifier import verify_chunk

# Macro-actions: (dir_mask, jump_hold_frames, total_physics_frames)
# Covers hold-dir in {0, L, R} x jump-hold-duration in {0, 2, 4, 6, 9, 12}.
ORACLE_MACROS: tuple[tuple[int, int, int], ...] = (
    (0, 0, 12),
    (BIT_LEFT, 0, 10),
    (BIT_RIGHT, 0, 10),
    (BIT_LEFT, 0, 20),
    (BIT_RIGHT, 0, 20),
    (0, 6, 22),
    (0, 12, 22),
    (BIT_LEFT, 2, 20),
    (BIT_LEFT, 4, 20),
    (BIT_LEFT, 6, 22),
    (BIT_LEFT, 9, 22),
    (BIT_LEFT, 12, 22),
    (BIT_RIGHT, 2, 20),
    (BIT_RIGHT, 4, 20),
    (BIT_RIGHT, 6, 22),
    (BIT_RIGHT, 9, 22),
    (BIT_RIGHT, 12, 22),
)

_VEC_FIELDS = (
    "x",
    "y",
    "prev_x",
    "prev_y",
    "vx",
    "vy",
    "facing_dir",
    "slide_dir",
    "on_floor",
    "on_wall",
    "is_frozen",
    "can_release_jump",
    "freeze_timer_stopped",
    "in_fireplace",
    "prev_jump_held",
    "freeze_timer",
    "coyote_timer",
    "jump_buffer_timer",
    "completed",
    "last_action",
    "physics_frames",
)
_GRID_FIELDS = ("_water_frozen_until", "_cloud_poof_until", "_spring_cd_until")


def _snapshot_state(env: ALTTCOBatchEnv, idx: int) -> dict[str, torch.Tensor]:
    snap: dict[str, torch.Tensor] = {}
    for k in _VEC_FIELDS:
        snap[k] = getattr(env, k)[idx].detach().clone()
    for k in _GRID_FIELDS:
        snap[k] = getattr(env, k)[idx].detach().clone()
    return snap


def _load_states(env: ALTTCOBatchEnv, states: list[dict[str, torch.Tensor]]) -> None:
    for k in _VEC_FIELDS:
        setattr(env, k, torch.stack([s[k] for s in states], dim=0).to(env.device))
    for k in _GRID_FIELDS:
        setattr(env, k, torch.stack([s[k] for s in states], dim=0).to(env.device))


def solve_level_oracle(
    spec: LevelSpec,
    max_macro_steps: int = 35,
    beam_width: int = 20,
    device: str = "cpu",
    macros: tuple[tuple[int, int, int], ...] = ORACLE_MACROS,
) -> dict[str, Any]:
    """Run batched beam search over macro-actions inside ALTTCOBatchEnv to find solvability & par time."""
    dev = torch.device(device)
    base_env = ALTTCOBatchEnv([spec], device=dev, domain_rand=DomainRandConfig(enabled=False))
    init_state = _snapshot_state(base_env, 0)
    spawn_y = float(spec.spawn_xy[1])
    goal_cx = 0.5 * (float(spec.goal_rect[0]) + float(spec.goal_rect[2]))
    goal_cy = 0.5 * (float(spec.goal_rect[1]) + float(spec.goal_rect[3]))
    span = max(1.0, spawn_y - goal_cy)

    n_macros = len(macros)
    max_frames_per_macro = max(m[2] for m in macros)
    # Precompute action matrix (n_macros, max_frames_per_macro)
    act_mat = torch.zeros((n_macros, max_frames_per_macro), dtype=torch.long, device=dev)
    len_mat = torch.tensor([m[2] for m in macros], dtype=torch.long, device=dev)
    for mi, (d_mask, j_hold, tot_f) in enumerate(macros):
        for f in range(tot_f):
            act_mat[mi, f] = d_mask | (BIT_JUMP if f < j_hold else 0)

    beam: list[dict[str, torch.Tensor]] = [init_state]
    best_y = spawn_y
    best_par_frames: int | None = None
    steps_used = 0

    for m_step in range(1, max_macro_steps + 1):
        steps_used = m_step
        expanded_states = [s for s in beam for _ in range(n_macros)]
        b_exp = len(expanded_states)
        env = ALTTCOBatchEnv([spec] * b_exp, device=dev, domain_rand=DomainRandConfig(enabled=False))
        _load_states(env, expanded_states)

        macro_ids = torch.arange(n_macros, device=dev).repeat(len(beam))
        macro_lens = len_mat[macro_ids]

        for f in range(max_frames_per_macro):
            still_m = f < macro_lens
            acts = torch.where(still_m, act_mat[macro_ids, f], torch.zeros_like(macro_ids))
            was_comp = env.completed.clone()
            env.step_physics_frame(acts)
            # If a shorter macro already finished its window, keep its completed/pos state intact?
            # Simpler & exact: check completion on every frame with active macro
            newly_comp = env.completed & (~was_comp) & still_m
            if bool(newly_comp.any().item()):
                comp_frames = env.physics_frames[newly_comp]
                min_cf = int(comp_frames.min().item())
                if best_par_frames is None or min_cf < best_par_frames:
                    best_par_frames = min_cf
                    best_y = min(best_y, float(env.y[newly_comp].min().item()))
                break
            cur_min_y = float(env.y.min().item())
            if cur_min_y < best_y:
                best_y = cur_min_y

        if best_par_frames is not None:
            break

        # Score and deduplicate beam candidates in 4x4 px x frozen buckets
        xs = env.x.detach().cpu().tolist()
        ys = env.y.detach().cpu().tolist()
        frz = env.is_frozen.detach().cpu().tolist()
        scores = [(-ys[i] - 0.08 * abs(xs[i] - goal_cx)) for i in range(b_exp)]
        order = sorted(range(b_exp), key=lambda i: scores[i], reverse=True)

        seen: set[tuple[int, int, int]] = set()
        next_beam: list[dict[str, torch.Tensor]] = []
        for idx in order:
            key = (int(xs[idx] // 4.0), int(ys[idx] // 4.0), 1 if frz[idx] else 0)
            if key in seen:
                continue
            seen.add(key)
            next_beam.append(_snapshot_state(env, idx))
            if len(next_beam) >= beam_width:
                break
        beam = next_beam

    solved = best_par_frames is not None
    prog = 100.0 if solved else float(max(0.0, min(100.0, (spawn_y - best_y) / span * 100.0)))
    return {
        "solved": solved,
        "par_frames": best_par_frames,
        "par_steps": round(best_par_frames / float(FRAME_SKIP), 2) if best_par_frames is not None else None,
        "par_seconds": round(best_par_frames / float(PHYSICS_HZ), 2) if best_par_frames is not None else None,
        "best_y": round(float(best_y), 2),
        "progress_pct": round(prog, 2),
        "macro_steps_used": steps_used,
    }


def solve_chunk_oracle(
    chunk: Chunk,
    max_macro_steps: int = 30,
    beam_width: int = 20,
    device: str = "cpu",
) -> dict[str, Any]:
    """Wrap a single Chunk into a mini-tower LevelSpec and run the batched sim oracle."""
    spec = stack_chunks_to_level([chunk], tier=chunk.difficulty_tier, infinite=False, name=f"oracle_{chunk.archetype}")
    return solve_level_oracle(spec, max_macro_steps=max_macro_steps, beam_width=beam_width, device=device)


def audit_verifier_false_positives(
    gen: Any,
    tier: int = 4,
    n_chunks: int = 20,
    max_macro_steps: int = 30,
    beam_width: int = 20,
    device: str = "cpu",
) -> dict[str, Any]:
    """Sample n_chunks passing heuristic verify_chunk() and measure sim-oracle solve rate & par times."""
    solved = 0
    par_times: list[float] = []
    failures: list[str] = []
    for _ in range(n_chunks):
        ch = gen.sample_chunk(tier=tier)
        ok, _ = verify_chunk(ch)
        if not ok:
            continue
        res = solve_chunk_oracle(ch, max_macro_steps=max_macro_steps, beam_width=beam_width, device=device)
        if res["solved"]:
            solved += 1
            if res["par_seconds"] is not None:
                par_times.append(float(res["par_seconds"]))
        else:
            failures.append(ch.archetype)
    fp_rate = 1.0 - (solved / float(max(1, n_chunks)))
    return {
        "n_chunks": int(n_chunks),
        "solved": int(solved),
        "false_positive_rate": round(float(fp_rate), 4),
        "median_par_s": round(float(np.median(par_times)), 2) if par_times else None,
        "failed_archetypes": failures,
    }
