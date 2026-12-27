"""Standalone FastAPI Dashboard + Chunk Inspector + Infinite Tower Live Demo (Port 8001)."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response

from ..config import (
    CHECKPOINTS_DIR,
    DASHBOARD_PORT,
    EVALS_HISTORY_PATH,
    METRICS_PATH,
    OFFICIAL_LEVEL_PATH,
    REMOTE_STATUS_PATH,
    STATUS_PATH,
    ensure_dirs,
)
from ..eval.github_sync import (
    STATUS_BRANCH,
    SYNC_BRANCH,
    get_remote_branch_sha,
    has_git_remote,
    pull_runs_sync,
    pull_status_heartbeat,
)
from ..eval.godot_eval import eval_official_godot
from ..model.network import IMPALAGRUActorCritic, load_checkpoint
from ..procgen.chunk import InfiniteTowerStreamer
from ..procgen.generator import ProceduralTowerGenerator
from ..procgen.visualize import image_to_png_bytes, render_archetype_contact_sheet
from ..sim.constants import (
    CLOUD_ANIM_FRAMES,
    CLOUD_PASSABLE_THRESHOLD,
    FRAME_SKIP,
    PHYSICS_HZ,
    SPRING_CD_FRAMES,
    TILE_CLOUD,
    TILE_SIZE,
    TILE_SPRING,
    TILE_WATER,
    WATER_FREEZE_FRAMES,
)
from ..sim.domain_rand import DomainRandConfig
from ..sim.env_batch import ALTTCOBatchEnv

STATIC_DIR = Path(__file__).resolve().parent / "static"
_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}


def _detect_lan_ip() -> str | None:
    """Return local Wi-Fi/LAN IPv4 address without sending network traffic."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return str(ip)
        finally:
            s.close()
    except Exception:
        pass
    return None


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    if has_git_remote():
        _ensure_watcher_started()
    yield


app = FastAPI(title="ALTTCO Zero-Shot Dashboard", version="0.2.0", lifespan=_lifespan)


@app.middleware("http")
async def lan_readonly_guard(request: Request, call_next: Any) -> Any:
    """Allow full Control Center on localhost; enforce strict read-only monitor on LAN/phone."""
    client_host = request.client.host if request.client else ""
    is_local = client_host in _LOOPBACK_HOSTS
    if not is_local:
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            return JSONResponse(
                status_code=403,
                content={"detail": "Read-only LAN monitor: controls are only available from localhost"},
            )
        if request.url.path == "/":
            mon_path = STATIC_DIR / "monitor.html"
            return HTMLResponse(content=mon_path.read_text(encoding="utf-8"))
    return await call_next(request)


# Shared runtime state for background eval & fast SHA-gated watcher
_STATE_LOCK = threading.Lock()
_EVAL_STATE: dict[str, Any] = {
    "godot_eval_running": False,
    "last_godot_eval": None,
    "last_sync": None,
    "last_checked_ts": None,
    "last_sync_error": None,
    "last_status_sha": None,
    "last_synced_sha": None,
    "last_seen_best_sim_score": -1.0,
    "auto_sync_enabled": has_git_remote(),
    "auto_watch_enabled": False,
}
_WATCHER_THREAD: threading.Thread | None = None
_WATCH_INTERVAL_S = 25.0
_FRESH_COOLDOWN_S = 15.0
_STATUS_STALE_S = 600.0


def _read_json_file(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _compute_process_status(eval_state: dict[str, Any]) -> dict[str, Any]:
    now = time.time()
    if eval_state.get("godot_eval_running"):
        return {
            "state": "godot_eval",
            "label": "Real-Godot Eval",
            "detail": "Running headless Frame-0 official verification locally",
            "updated_ts": round(now, 2),
            "remaining_s": None,
            "elapsed_s": None,
            "source": "local",
        }
    local_s = _read_json_file(STATUS_PATH)
    remote_s = _read_json_file(REMOTE_STATUS_PATH)
    chosen: dict[str, Any] | None = None
    source = "none"
    l_ts = float(local_s.get("updated_ts", 0.0)) if local_s else -1.0
    r_ts = float(remote_s.get("updated_ts", 0.0)) if remote_s else -1.0
    if l_ts >= r_ts and local_s is not None:
        chosen, source = dict(local_s), "local"
    elif remote_s is not None:
        chosen, source = dict(remote_s), "remote"

    if chosen is None:
        return {
            "state": "idle",
            "label": "Idle",
            "detail": "No active training heartbeat",
            "updated_ts": None,
            "remaining_s": None,
            "elapsed_s": None,
            "source": "none",
        }

    st = str(chosen.get("state", "idle"))
    upd_ts = float(chosen.get("updated_ts", 0.0))
    age_s = max(0.0, now - upd_ts) if upd_ts > 0 else 1e9
    if st == "finished":
        chosen["state"] = "idle"
        chosen["label"] = "Idle (last run finished)"
    elif st not in ("idle", "error") and age_s > _STATUS_STALE_S:
        chosen["state"] = "idle"
        chosen["label"] = "Idle (heartbeat stale)"
        chosen["detail"] = f"Last seen {int(age_s // 60)}m ago: {chosen.get('detail', '')}"

    if chosen["state"] != "idle":
        st_ts = chosen.get("started_ts")
        end_ts = chosen.get("expected_end_ts")
        chosen["elapsed_s"] = round(max(0.0, now - float(st_ts)), 1) if st_ts else None
        chosen["remaining_s"] = round(max(0.0, float(end_ts) - now), 1) if end_ts else None
    else:
        chosen["elapsed_s"] = None
        chosen["remaining_s"] = None

    chosen["source"] = source
    chosen["age_s"] = round(age_s, 1) if upd_ts > 0 else None
    return chosen


def _sync_and_check_pb(sha_hint: str | None = None) -> dict[str, Any]:
    res = pull_runs_sync()
    now = round(time.time(), 2)
    with _STATE_LOCK:
        _EVAL_STATE["last_checked_ts"] = now
        _EVAL_STATE["last_sync"] = {"ts": now, **res}
        _EVAL_STATE["last_sync_error"] = None if res.get("ok") else res.get("error")
        if res.get("ok") and sha_hint:
            _EVAL_STATE["last_synced_sha"] = sha_hint
    if res.get("ok"):
        metrics = _read_jsonl(METRICS_PATH, limit=1000)
        score, _ = _best_sim_score(metrics)
        with _STATE_LOCK:
            should_eval = (
                _EVAL_STATE["auto_watch_enabled"]
                and score > _EVAL_STATE["last_seen_best_sim_score"]
                and score > 0.0
            )
            if score > _EVAL_STATE["last_seen_best_sim_score"]:
                _EVAL_STATE["last_seen_best_sim_score"] = score
        if should_eval:
            ckpt = _pick_eval_checkpoint()
            if ckpt is not None:
                threading.Thread(target=_run_godot_eval_bg, args=(ckpt, 120.0), daemon=True).start()
                res["auto_triggered_godot_eval"] = ckpt.name
    return res


def _poll_remote_once(force_sync_check: bool = True) -> None:
    with _STATE_LOCK:
        prev_status_sha = _EVAL_STATE.get("last_status_sha")
        prev_sync_sha = _EVAL_STATE.get("last_synced_sha")
        _EVAL_STATE["last_checked_ts"] = round(time.time(), 2)
    try:
        st_sha = get_remote_branch_sha(STATUS_BRANCH)
        if st_sha and st_sha != prev_status_sha:
            hb = pull_status_heartbeat(metrics_path=METRICS_PATH)
            with _STATE_LOCK:
                if hb.get("ok"):
                    _EVAL_STATE["last_status_sha"] = st_sha
                    _EVAL_STATE["last_sync_error"] = None
                elif hb.get("error") not in (None, "No runs-status branch yet"):
                    _EVAL_STATE["last_sync_error"] = hb.get("error")
        if force_sync_check:
            sha = get_remote_branch_sha(SYNC_BRANCH)
            if sha and sha != prev_sync_sha:
                _sync_and_check_pb(sha_hint=sha)
    except Exception as exc:
        with _STATE_LOCK:
            _EVAL_STATE["last_sync_error"] = str(exc)[:180]


def _auto_watcher_loop() -> None:
    while True:
        time.sleep(_WATCH_INTERVAL_S)
        with _STATE_LOCK:
            enabled = bool(_EVAL_STATE["auto_sync_enabled"] or _EVAL_STATE["auto_watch_enabled"])
        if enabled and has_git_remote():
            _poll_remote_once(force_sync_check=True)


def _ensure_watcher_started() -> None:
    global _WATCHER_THREAD
    if _WATCHER_THREAD is None or not _WATCHER_THREAD.is_alive():
        _WATCHER_THREAD = threading.Thread(target=_auto_watcher_loop, daemon=True)
        _WATCHER_THREAD.start()


def _read_jsonl(path: Path, limit: int = 500) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows[-limit:]


def _best_sim_score(metrics: list[dict[str, Any]]) -> tuple[float, dict[str, Any] | None]:
    best_score = -1.0
    best_row: dict[str, Any] | None = None
    for r in metrics:
        if "sim_official_progress_pct" not in r:
            continue
        prog = float(r.get("sim_official_progress_pct", 0.0))
        comp = bool(r.get("sim_official_completed", False))
        t_s = float(r.get("sim_official_time_s", 999.0))
        score = (1000.0 - min(999.0, t_s)) if comp else prog
        if score > best_score:
            best_score = score
            best_row = r
    return best_score, best_row


def _pick_eval_checkpoint() -> Path | None:
    for name in ("best_val.pt", "latest.pt", "best_official_sim.pt"):
        p = CHECKPOINTS_DIR / name
        if p.exists():
            return p
    return None


def _run_godot_eval_bg(ckpt_path: Path, max_seconds: float = 90.0) -> None:
    with _STATE_LOCK:
        if _EVAL_STATE["godot_eval_running"]:
            return
        _EVAL_STATE["godot_eval_running"] = True
    try:
        rep = eval_official_godot(ckpt_path, max_seconds=max_seconds, save_report=True)
        with _STATE_LOCK:
            _EVAL_STATE["last_godot_eval"] = {k: v for k, v in rep.items() if k not in ("actions", "trajectory")}
    except Exception as e:
        with _STATE_LOCK:
            _EVAL_STATE["last_godot_eval"] = {"error": str(e), "ts": round(time.time(), 2)}
    finally:
        with _STATE_LOCK:
            _EVAL_STATE["godot_eval_running"] = False


# ---- Infinite Tower Session (client-isolated, preserves ALL timers & tile states) ----
class InfiniteDemoSession:
    def __init__(
        self,
        seed: int = 2026,
        tier: int = 1,
        escalating: bool = True,
        deterministic: bool = True,
        ckpt: Path | None = None,
    ) -> None:
        self.deterministic = deterministic
        self.reset(seed=seed, tier=tier, escalating=escalating, deterministic=deterministic, ckpt=ckpt)

    def reset(
        self,
        seed: int = 2026,
        tier: int = 1,
        escalating: bool = True,
        deterministic: bool | None = None,
        ckpt: Path | None = None,
    ) -> dict[str, Any]:
        if deterministic is not None:
            self.deterministic = bool(deterministic)
        self.gen = ProceduralTowerGenerator(seed=seed)
        self.streamer = InfiniteTowerStreamer(
            chunk_factory=lambda t, ex: self.gen.sample_chunk(tier=t, entry_x_range=ex),
            tier=tier,
            escalating=escalating,
        )
        spec = self.streamer.build_level_spec(include_base_floor=True)
        self.env = ALTTCOBatchEnv([spec], device="cpu", domain_rand=DomainRandConfig(enabled=False))
        self.spawn_y = spec.spawn_xy[1]
        self.best_y = self.spawn_y
        self.step_idx = 0
        self.done_prev = torch.zeros(1, dtype=torch.bool)

        use_ckpt = ckpt or _pick_eval_checkpoint()
        if use_ckpt and Path(use_ckpt).exists():
            self.model, _ = load_checkpoint(Path(use_ckpt), device="cpu")
            self.model_name = Path(use_ckpt).name
        else:
            self.model = IMPALAGRUActorCritic()
            self.model_name = "untrained_random"
        self.model.eval()
        self.h = self.model.initial_hidden(1, device="cpu")
        return self.snapshot(include_grid=True)

    def _swap_window_preserving_state(self) -> None:
        old_env = self.env
        old_spec = old_env.levels.specs[0]
        old_min_cy = old_spec.min_cy

        # Keep safety floor at bottom of retained window so falls never loop infinitely
        new_spec = self.streamer.build_level_spec(include_base_floor=True)
        new_min_cy = new_spec.min_cy
        new_env = ALTTCOBatchEnv([new_spec], device="cpu", domain_rand=DomainRandConfig(enabled=False))

        # Copy ALL 1D player tensors cleanly
        for attr in (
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
        ):
            getattr(new_env, attr)[0] = getattr(old_env, attr)[0]

        # Transfer active mutable tile timer grids shifted by row offset (old_min_cy - new_min_cy)
        row_shift = old_min_cy - new_min_cy
        old_h, old_w = old_env.H, old_env.W
        new_h, new_w = new_env.H, new_env.W
        r_src0 = max(0, -row_shift)
        r_dst0 = max(0, row_shift)
        copy_h = min(old_h - r_src0, new_h - r_dst0)
        copy_w = min(old_w, new_w)
        if copy_h > 0 and copy_w > 0:
            for tattr in ("_water_frozen_until", "_cloud_poof_until", "_spring_cd_until"):
                getattr(new_env, tattr)[0, r_dst0 : r_dst0 + copy_h, :copy_w] = getattr(old_env, tattr)[
                    0, r_src0 : r_src0 + copy_h, :copy_w
                ]

        self.env = new_env

    def step(self) -> dict[str, Any]:
        sp, pr = self.env.build_obs()
        with torch.no_grad():
            a, _lp, _v, self.h = self.model.act(
                sp, pr, self.h, done_prev=self.done_prev, deterministic=self.deterministic
            )
        self.env.step(a, frame_skip=FRAME_SKIP)
        self.step_idx += 1
        py = float(self.env.y[0].item())
        self.best_y = min(self.best_y, py)

        grid_changed = self.streamer.update(py)
        if grid_changed:
            self._swap_window_preserving_state()

        return self.snapshot(include_grid=grid_changed)

    def _active_tile_states(self) -> list[list[float]]:
        out: list[list[float]] = []
        wf = self.env.water_frozen[0]
        cp = self.env.cloud_poof[0]
        sc = self.env.spring_cd[0]
        w_nz = torch.nonzero(wf > 0.0, as_tuple=False)
        for rc in w_nz.tolist():
            r, c = rc[0], rc[1]
            out.append([c, r, TILE_WATER, round(float(wf[r, c].item()) / WATER_FREEZE_FRAMES, 3)])
        c_nz = torch.nonzero(cp > float(CLOUD_PASSABLE_THRESHOLD), as_tuple=False)
        for rc in c_nz.tolist():
            r, c = rc[0], rc[1]
            val = (float(CLOUD_ANIM_FRAMES) - float(cp[r, c].item())) / float(CLOUD_ANIM_FRAMES - CLOUD_PASSABLE_THRESHOLD)
            out.append([c, r, TILE_CLOUD, round(max(0.0, min(1.0, val)), 3)])
        s_nz = torch.nonzero(sc > 0.0, as_tuple=False)
        for rc in s_nz.tolist():
            r, c = rc[0], rc[1]
            out.append([c, r, TILE_SPRING, round(1.0 - float(sc[r, c].item()) / SPRING_CD_FRAMES, 3)])
        return out

    def snapshot(self, include_grid: bool = False) -> dict[str, Any]:
        px = float(self.env.x[0].item())
        py = float(self.env.y[0].item())
        climbed_px = max(0.0, self.spawn_y - py)
        best_px = max(0.0, self.spawn_y - self.best_y)
        elapsed_s = max(1e-3, self.step_idx * (FRAME_SKIP / float(PHYSICS_HZ)))
        cinfo = self.streamer.current_chunk_info(py)
        spec = self.env.levels.specs[0]

        payload: dict[str, Any] = {
            "x": round(px, 1),
            "y": round(py, 1),
            "vx": round(float(self.env.vx[0].item()), 1),
            "vy": round(float(self.env.vy[0].item()), 1),
            "is_frozen": bool(self.env.is_frozen[0].item()),
            "freeze_time_left": round(float(self.env.freeze_timer[0].item()), 2),
            "in_fireplace": bool(self.env.in_fireplace[0].item()),
            "action": int(self.env.last_action[0].item()),
            "deterministic": self.deterministic,
            "altitude_tiles": round(climbed_px / TILE_SIZE, 1),
            "best_altitude_tiles": round(best_px / TILE_SIZE, 1),
            "climb_speed_tps": round((climbed_px / TILE_SIZE) / elapsed_s, 2),
            "chunks_cleared": int(self.streamer.chunks_cleared),
            "chunk_archetype": cinfo["archetype"],
            "chunk_tier": int(cinfo["tier"]),
            "model_name": self.model_name,
            "step": self.step_idx,
            "min_cy": int(spec.min_cy),
            "width": int(spec.width),
            "height": int(spec.height),
            "active_tiles": self._active_tile_states(),
        }
        if include_grid:
            payload["solid"] = np.argwhere(spec.solid).tolist()
            sp_pts = []
            rs, cs = np.nonzero(spec.special)
            for r, c in zip(rs.tolist(), cs.tolist()):
                sp_pts.append([c, r, int(spec.special[r, c])])
            payload["special"] = sp_pts
        return payload


_HTTP_DEMO_LOCK = threading.Lock()
_HTTP_DEMO_SESSION: InfiniteDemoSession | None = None


def _get_http_demo_session() -> InfiniteDemoSession:
    global _HTTP_DEMO_SESSION
    if _HTTP_DEMO_SESSION is None:
        _HTTP_DEMO_SESSION = InfiniteDemoSession()
    return _HTTP_DEMO_SESSION


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/monitor", response_class=HTMLResponse)
def monitor_index() -> HTMLResponse:
    html_path = STATIC_DIR / "monitor.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/status")
def api_status(fresh: bool = Query(default=False)) -> JSONResponse:
    ensure_dirs()
    if fresh and has_git_remote():
        with _STATE_LOCK:
            last_chk = float(_EVAL_STATE.get("last_checked_ts") or 0.0)
        if (time.time() - last_chk) >= _FRESH_COOLDOWN_S:
            _poll_remote_once(force_sync_check=False)

    metrics = _read_jsonl(METRICS_PATH, limit=1000)
    evals = _read_jsonl(EVALS_HISTORY_PATH, limit=200)
    latest = metrics[-1] if metrics else None
    sim_score, best_sim = _best_sim_score(metrics)
    best_godot = None
    for ev in evals:
        if best_godot is None:
            best_godot = ev
        elif ev.get("completed") and (
            not best_godot.get("completed") or ev.get("time_s", 1e9) < best_godot.get("time_s", 1e9)
        ):
            best_godot = ev
        elif (not best_godot.get("completed")) and ev.get("progress_pct", 0.0) > best_godot.get("progress_pct", 0.0):
            best_godot = ev

    ckpts = sorted([p.name for p in CHECKPOINTS_DIR.glob("*.pt")]) if CHECKPOINTS_DIR.exists() else []
    with _STATE_LOCK:
        es = dict(_EVAL_STATE)

    lan_ip = _detect_lan_ip()
    proc_status = _compute_process_status(es)
    latest_mem = None
    if proc_status.get("mem"):
        latest_mem = proc_status["mem"]
    elif latest:
        mem_keys = (
            "gpu_vram_alloc_gb",
            "gpu_vram_reserved_gb",
            "gpu_vram_peak_gb",
            "gpu_vram_total_gb",
            "sys_ram_rss_gb",
            "sys_ram_peak_gb",
            "sys_ram_used_gb",
            "sys_ram_total_gb",
        )
        present = {k: latest[k] for k in mem_keys if k in latest}
        if present:
            latest_mem = present

    latest_cpu = None
    if proc_status.get("cpu"):
        latest_cpu = proc_status["cpu"]
    elif latest and ("cpu_util_pct" in latest or "cpu_load_1m" in latest):
        latest_cpu = {k: latest[k] for k in ("cpu_util_pct", "cpu_load_1m", "cpu_cores") if k in latest}

    latest_gpu = None
    if proc_status.get("gpu"):
        latest_gpu = proc_status["gpu"]
    elif latest and ("gpu_util_pct" in latest or "gpu_power_w" in latest or "gpu_temp_c" in latest):
        latest_gpu = {k: latest[k] for k in ("gpu_util_pct", "gpu_power_w", "gpu_temp_c") if k in latest}

    return JSONResponse(
        {
            "ok": True,
            "decision_hz": 30,
            "dashboard_port": DASHBOARD_PORT,
            "lan_ip": lan_ip,
            "lan_monitor_url": f"http://{lan_ip}:{DASHBOARD_PORT}/monitor" if lan_ip else None,
            "official_level_exported": OFFICIAL_LEVEL_PATH.exists(),
            "has_git_remote": has_git_remote(),
            "checkpoints": ckpts,
            "latest_metric": latest,
            "latest_mem": latest_mem,
            "latest_cpu": latest_cpu,
            "latest_gpu": latest_gpu,
            "process_status": proc_status,
            "best_sim_official": best_sim,
            "best_sim_score": sim_score,
            "best_godot_official": best_godot,
            "total_metrics_rows": len(metrics),
            "total_godot_evals": len(evals),
            "eval_state": es,
        }
    )


@app.get("/api/metrics")
def api_metrics(limit: int = Query(default=300, ge=1, le=2000)) -> JSONResponse:
    return JSONResponse({"rows": _read_jsonl(METRICS_PATH, limit=limit)})


@app.get("/api/evals")
def api_evals(limit: int = Query(default=100, ge=1, le=500)) -> JSONResponse:
    return JSONResponse({"rows": _read_jsonl(EVALS_HISTORY_PATH, limit=limit)})


@app.post("/api/sync/pull")
def api_sync_pull() -> JSONResponse:
    return JSONResponse(_sync_and_check_pb())


@app.post("/api/eval/godot")
def api_eval_godot(max_seconds: float = Query(default=90.0, ge=5.0, le=300.0)) -> JSONResponse:
    ckpt = _pick_eval_checkpoint()
    if ckpt is None:
        return JSONResponse({"ok": False, "error": "No checkpoint found in checkpoints/"}, status_code=404)
    with _STATE_LOCK:
        if _EVAL_STATE["godot_eval_running"]:
            return JSONResponse({"ok": False, "error": "Real-Godot eval already running"}, status_code=409)
    threading.Thread(target=_run_godot_eval_bg, args=(ckpt, max_seconds), daemon=True).start()
    return JSONResponse({"ok": True, "started": True, "checkpoint": ckpt.name, "max_seconds": max_seconds})


@app.post("/api/watcher/toggle")
def api_watcher_toggle(enabled: bool = Query(...)) -> JSONResponse:
    with _STATE_LOCK:
        _EVAL_STATE["auto_watch_enabled"] = enabled
    if enabled:
        _ensure_watcher_started()
    return JSONResponse({"ok": True, "auto_watch_enabled": enabled})


@app.get("/api/chunks/preview.png")
def api_chunks_preview(
    seed: int = Query(default=42),
    tier: int = Query(default=4, ge=1, le=4),
    scale: int = Query(default=3, ge=1, le=6),
) -> Response:
    img = render_archetype_contact_sheet(seed=seed, tier=tier, scale=scale)
    return Response(content=image_to_png_bytes(img), media_type="image/png")


@app.post("/api/infinite/reset")
def api_infinite_reset(
    seed: int = Query(default=2026),
    tier: int = Query(default=1, ge=1, le=4),
    escalating: bool = Query(default=True),
    deterministic: bool = Query(default=True),
) -> JSONResponse:
    with _HTTP_DEMO_LOCK:
        sess = _get_http_demo_session()
        return JSONResponse(sess.reset(seed=seed, tier=tier, escalating=escalating, deterministic=deterministic))


@app.post("/api/infinite/step")
def api_infinite_step() -> JSONResponse:
    with _HTTP_DEMO_LOCK:
        sess = _get_http_demo_session()
        return JSONResponse(sess.step())


@app.websocket("/ws/infinite")
async def ws_infinite(ws: WebSocket) -> None:
    """Each WebSocket client gets its own isolated InfiniteDemoSession (localhost only)."""
    client_host = ws.client.host if ws.client else ""
    if client_host not in _LOOPBACK_HOSTS:
        await ws.close(code=1008)
        return
    await ws.accept()
    sess = InfiniteDemoSession()
    await ws.send_json(sess.snapshot(include_grid=True))
    paused = False
    try:
        while True:
            try:
                msg = await asyncio.wait_for(ws.receive_text(), timeout=0.001)
                data = json.loads(msg)
                cmd = data.get("cmd")
                if cmd == "pause":
                    paused = bool(data.get("value", True))
                elif cmd == "deterministic":
                    sess.deterministic = bool(data.get("value", True))
                elif cmd == "reset":
                    snap = sess.reset(
                        seed=int(data.get("seed", int(time.time()) % 100000)),
                        tier=int(data.get("tier", 1)),
                        escalating=bool(data.get("escalating", True)),
                        deterministic=bool(data.get("deterministic", True)),
                    )
                    await ws.send_json(snap)
            except asyncio.TimeoutError:
                pass
            if not paused:
                snap = sess.step()
                await ws.send_json(snap)
            await asyncio.sleep(1.0 / 30.0)
    except WebSocketDisconnect:
        return
