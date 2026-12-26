"""Authentic closed-loop Real-Godot Frame-0 zero-shot evaluator.

Runs IMPALAGRUActorCritic live at 30 Hz (frame_skip=2) inside real headless Godot
(read-only mirror .work/game_eval/) via TCP JSON-lines IPC. Strictly NO global (x, y)
and NO BFS GPS fed to the policy.
"""

from __future__ import annotations

import json
import math
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..config import EVALS_DIR, EVALS_HISTORY_PATH, GAME_EVAL_DIR, GODOT_BIN, OFFICIAL_LEVEL_PATH, ensure_dirs
from ..model.network import load_checkpoint
from ..sim.constants import (
    BIT_JUMP,
    BIT_LEFT,
    BIT_RIGHT,
    COYOTE_TIME,
    FRAME_SKIP,
    FROZEN_TIME,
    JUMP_BUFFER_TIME,
    OBS_CHANNELS,
    OBS_HALF,
    OBS_WINDOW,
    PHYSICS_HZ,
    PROP_DIM,
    TILE_CLOUD,
    TILE_FIREPLACE,
    TILE_FREEZER,
    TILE_SIZE,
    TILE_SPRING,
    TILE_WATER,
    UNFROZEN_TIME,
)
from ..sim.export_official import export_official_level
from ..sim.level_batch import LevelSpec, _compute_fireplace_zone_mask, _compute_goal_mask
from .godot_sync import sync_eval_project


def _build_obs_from_godot_state(
    spec: LevelSpec,
    fp_zone: np.ndarray,
    goal_mask: np.ndarray,
    st: dict[str, Any],
    last_action: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct exact (1, 9, 33, 33) + (1, 18) sight-reading obs from live Godot state."""
    x = float(st["x"])
    y = float(st["y"])
    vx = float(st["vx"])
    vy = float(st["vy"])
    cgx = math.floor(x / TILE_SIZE) - spec.min_cx
    cgy = math.floor(y / TILE_SIZE) - spec.min_cy

    # Lookup map of active mutable tile states reported by Godot
    active_map: dict[tuple[int, int, int], float] = {}
    for item in st.get("active_tiles", []):
        cx, cy, tid, val = int(item[0]), int(item[1]), int(item[2]), float(item[3])
        active_map[(cx, cy, tid)] = val

    spatial = np.zeros((OBS_CHANNELS, OBS_WINDOW, OBS_WINDOW), dtype=np.float32)
    h, w = spec.height, spec.width
    wb_l, wb_r, wb_b = spec.world_bounds

    for oy in range(-OBS_HALF, OBS_HALF + 1):
        wy = (cgy + oy + spec.min_cy + 0.5) * TILE_SIZE
        r = cgy + oy
        iy = oy + OBS_HALF
        for ox in range(-OBS_HALF, OBS_HALF + 1):
            wx = (cgx + ox + spec.min_cx + 0.5) * TILE_SIZE
            c = cgx + ox
            ix = ox + OBS_HALF
            oob = (wx <= wb_l) or (wx >= wb_r) or (wy >= wb_b)
            if oob:
                spatial[0, iy, ix] = 1.0
                continue
            if 0 <= r < h and 0 <= c < w:
                if spec.solid[r, c]:
                    spatial[0, iy, ix] = 1.0
                tid = int(spec.special[r, c])
                wcx = c + spec.min_cx
                wcy = r + spec.min_cy
                if tid == TILE_WATER:
                    spatial[1, iy, ix] = 1.0
                    spatial[2, iy, ix] = active_map.get((wcx, wcy, TILE_WATER), 0.0)
                elif tid == TILE_CLOUD:
                    spatial[3, iy, ix] = 1.0
                    spatial[4, iy, ix] = active_map.get((wcx, wcy, TILE_CLOUD), 1.0)
                elif tid == TILE_SPRING:
                    spatial[5, iy, ix] = active_map.get((wcx, wcy, TILE_SPRING), 1.0)
                elif tid == TILE_FREEZER:
                    spatial[7, iy, ix] = 1.0
                if fp_zone[r, c]:
                    spatial[6, iy, ix] = 1.0
                if goal_mask[r, c]:
                    spatial[8, iy, ix] = 1.0

    frac_x = (x - math.floor(x / TILE_SIZE) * TILE_SIZE) / TILE_SIZE
    frac_y = (y - math.floor(y / TILE_SIZE) * TILE_SIZE) / TILE_SIZE
    is_frozen = bool(st["is_frozen"])
    ft_stopped = bool(st["freeze_stopped"])
    ft_left = float(st["freeze_time_left"])
    ft_denom = FROZEN_TIME if is_frozen else UNFROZEN_TIME
    ft_norm = 1.0 if ft_stopped else max(0.0, min(1.0, ft_left / ft_denom))

    gcx = 0.5 * (spec.goal_rect[0] + spec.goal_rect[2])
    gcy = 0.5 * (spec.goal_rect[1] + spec.goal_rect[3])
    dx_g = gcx - x
    dy_g = gcy - y
    dist_g = math.hypot(dx_g, dy_g) + 1e-8

    prev_l = 1.0 if (last_action & BIT_LEFT) else 0.0
    prev_r = 1.0 if (last_action & BIT_RIGHT) else 0.0
    prev_j = 1.0 if (last_action & BIT_JUMP) else 0.0

    prop = np.array(
        [
            frac_x,
            frac_y,
            vx / 200.0,
            vy / 500.0,
            float(st.get("facing_dir", 1.0)),
            float(st.get("slide_dir", 1.0)),
            1.0 if st.get("on_floor", False) else 0.0,
            1.0 if st.get("on_wall", False) else 0.0,
            1.0 if is_frozen else 0.0,
            1.0 if st.get("can_release_jump", False) else 0.0,
            1.0 if st.get("in_fireplace", False) else 0.0,
            ft_norm,
            max(0.0, min(1.0, float(st.get("coyote_timer", 0.0)) / COYOTE_TIME)),
            max(0.0, min(1.0, float(st.get("jump_buffer_timer", 0.0)) / JUMP_BUFFER_TIME)),
            dx_g / dist_g,
            dy_g / dist_g,
            prev_r - prev_l,
            prev_j,
        ],
        dtype=np.float32,
    )
    assert prop.shape == (PROP_DIM,)
    return (
        torch.from_numpy(spatial).unsqueeze(0).to(device),
        torch.from_numpy(prop).unsqueeze(0).to(device),
    )


def _recv_json_line(conn: socket.socket, buf: bytearray) -> dict[str, Any]:
    while True:
        nl = buf.find(b"\n")
        if nl >= 0:
            line = bytes(buf[:nl])
            del buf[: nl + 1]
            return json.loads(line.decode("utf-8"))
        chunk = conn.recv(65536)
        if not chunk:
            raise EOFError("Godot IPC connection closed")
        buf.extend(chunk)


def eval_official_godot(
    checkpoint_path: Path,
    max_seconds: float = 120.0,
    device: str = "cpu",
    deterministic: bool = True,
    save_report: bool = True,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Run checkpoint live from Frame 0 inside real headless Godot."""
    ensure_dirs()
    if not Path(GODOT_BIN).exists():
        raise FileNotFoundError(f"Godot binary not found at {GODOT_BIN}")
    if not OFFICIAL_LEVEL_PATH.exists():
        export_official_level(out_path=OFFICIAL_LEVEL_PATH)
    sync_eval_project(force=False)

    dev = torch.device(device)
    model, payload = load_checkpoint(checkpoint_path, device=dev)
    model.eval()

    spec = LevelSpec.from_npz(OFFICIAL_LEVEL_PATH, name="official")
    fp_zone = _compute_fireplace_zone_mask(spec.special)
    goal_mask = _compute_goal_mask(spec)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)
    srv.settimeout(30.0)

    cmd = [
        GODOT_BIN,
        "--headless",
        "--fixed-fps",
        "60",
        "--path",
        str(GAME_EVAL_DIR),
        "--scene",
        "res://zs/zs_live_harness.tscn",
        "--",
        "--port",
        str(port),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    actions_log: list[int] = []
    traj: list[list[float]] = []

    spawn_y = spec.spawn_xy[1]
    goal_y = 0.5 * (spec.goal_rect[1] + spec.goal_rect[3])
    best_y = spawn_y
    completed = False
    frames = 0
    max_steps = int(max_seconds * (PHYSICS_HZ // FRAME_SKIP))

    try:
        conn, _ = srv.accept()
        conn.settimeout(timeout_s)
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        buf = bytearray()
        st = _recv_json_line(conn, buf)
        h = model.initial_hidden(1, device=dev)
        last_action = 0
        done_prev = torch.zeros(1, dtype=torch.bool, device=dev)

        for step_idx in range(max_steps):
            sp, pr = _build_obs_from_godot_state(spec, fp_zone, goal_mask, st, last_action, dev)
            with torch.no_grad():
                act_t, _lp, _v, h = model.act(sp, pr, h, done_prev=done_prev, deterministic=deterministic)
            action = int(act_t[0].item())
            actions_log.append(action)
            last_action = action

            conn.sendall((json.dumps({"cmd": "step", "mask": action, "repeat": FRAME_SKIP}) + "\n").encode("utf-8"))
            st = _recv_json_line(conn, buf)
            frames = int(st.get("frame", (step_idx + 1) * FRAME_SKIP))
            py = float(st["y"])
            px = float(st["x"])
            if py < best_y:
                best_y = py
            if step_idx % 4 == 0:
                traj.append([round(px, 1), round(py, 1), 1 if st["is_frozen"] else 0, frames])
            if st.get("completed", False):
                completed = True
                break

        try:
            conn.sendall(b'{"cmd":"close"}\n')
        except Exception:
            pass
        conn.close()
    finally:
        srv.close()
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()

    span = max(1.0, spawn_y - goal_y)
    prog = 100.0 if completed else float(max(0.0, min(100.0, (spawn_y - best_y) / span * 100.0)))
    meta = payload.get("meta", {})
    report = {
        "ts": round(time.time(), 2),
        "checkpoint": str(checkpoint_path.name),
        "update": int(meta.get("update", 0)),
        "total_env_steps": int(meta.get("total_env_steps", 0)),
        "completed": completed,
        "progress_pct": round(prog, 2),
        "time_s": round(frames / float(PHYSICS_HZ), 2),
        "frames": int(frames),
        "best_y": round(best_y, 2),
        "height_climbed_tiles": round(max(0.0, spawn_y - best_y) / TILE_SIZE, 2),
        "sim_official_progress_pct": meta.get("sim_official_progress_pct"),
        "sim_official_time_s": meta.get("sim_official_time_s"),
        "sim_official_completed": meta.get("sim_official_completed"),
        "trajectory": traj[-400:],
        "actions": actions_log,
    }

    if save_report:
        EVALS_DIR.mkdir(parents=True, exist_ok=True)
        tag = f"{int(time.time())}_{checkpoint_path.stem}.json"
        (EVALS_DIR / tag).write_text(json.dumps(report, indent=2), encoding="utf-8")
        # Append compact row (without full action tape) to evals/history.jsonl
        hist_row = {k: v for k, v in report.items() if k not in ("actions", "trajectory")}
        with EVALS_HISTORY_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(hist_row) + "\n")

    return report
