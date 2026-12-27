"""Zero-dependency RAM/VRAM telemetry & live process status tracker for alttco-zs."""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import torch

from ..config import STATUS_PATH

VALID_STATES = (
    "idle",
    "starting",
    "generating_levels",
    "compiling",
    "training",
    "evaluating",
    "syncing",
    "godot_eval",
    "finished",
    "error",
)


def _read_linux_meminfo_gb() -> tuple[float | None, float | None]:
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return None, None
    vals: dict[str, int] = {}
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].rstrip(":") in ("MemTotal", "MemAvailable"):
                vals[parts[0].rstrip(":")] = int(parts[1])
    except Exception:
        return None, None
    if "MemTotal" not in vals:
        return None, None
    total_gb = vals["MemTotal"] / (1024.0 * 1024.0)
    avail_gb = vals.get("MemAvailable", vals["MemTotal"]) / (1024.0 * 1024.0)
    return max(0.0, total_gb - avail_gb), total_gb


def _read_linux_rss_gb() -> float | None:
    status_f = Path("/proc/self/status")
    if not status_f.exists():
        return None
    try:
        for line in status_f.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) / (1024.0 * 1024.0)
    except Exception:
        return None
    return None


def collect_memory_stats(device: torch.device | str = "cpu") -> dict[str, float]:
    """Collect process/VM System RAM and GPU VRAM statistics (<0.05 ms, zero extra deps)."""
    dev = torch.device(device)
    out: dict[str, float] = {}

    # Process peak RSS (macOS reports bytes; Linux reports KiB)
    try:
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_gb = (ru / (1024.0**3)) if sys.platform == "darwin" else (ru / (1024.0**2))
        out["sys_ram_peak_gb"] = round(float(peak_gb), 2)
    except Exception:
        pass

    rss_linux = _read_linux_rss_gb()
    if rss_linux is not None:
        out["sys_ram_rss_gb"] = round(float(rss_linux), 2)
    elif "sys_ram_peak_gb" in out:
        out["sys_ram_rss_gb"] = out["sys_ram_peak_gb"]

    used_gb, total_gb = _read_linux_meminfo_gb()
    if used_gb is not None and total_gb is not None:
        out["sys_ram_used_gb"] = round(float(used_gb), 2)
        out["sys_ram_total_gb"] = round(float(total_gb), 2)
    else:
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_sz = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_sz > 0:
                out["sys_ram_total_gb"] = round((pages * page_sz) / (1024.0**3), 2)
        except Exception:
            pass

    if dev.type == "cuda" and torch.cuda.is_available():
        idx = dev.index if dev.index is not None else 0
        out["gpu_vram_alloc_gb"] = round(torch.cuda.memory_allocated(idx) / (1024.0**3), 2)
        out["gpu_vram_reserved_gb"] = round(torch.cuda.memory_reserved(idx) / (1024.0**3), 2)
        out["gpu_vram_peak_gb"] = round(torch.cuda.max_memory_allocated(idx) / (1024.0**3), 2)
        out["gpu_vram_total_gb"] = round(torch.cuda.get_device_properties(idx).total_memory / (1024.0**3), 2)
    elif dev.type == "mps" and torch.backends.mps.is_available():
        try:
            out["gpu_vram_alloc_gb"] = round(torch.mps.current_allocated_memory() / (1024.0**3), 2)
            out["gpu_vram_reserved_gb"] = round(torch.mps.driver_allocated_memory() / (1024.0**3), 2)
        except Exception:
            pass

    return out


def _read_linux_cpu_counters() -> tuple[int, int] | None:
    stat_f = Path("/proc/stat")
    if not stat_f.exists():
        return None
    try:
        first = stat_f.read_text(encoding="utf-8").splitlines()[0].split()
        if not first or first[0] != "cpu" or len(first) < 5:
            return None
        vals = [int(x) for x in first[1:9]]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        total = sum(vals)
        return total - idle, total
    except Exception:
        return None


class CpuMonitor:
    """Zero-dependency VM-wide CPU utilization monitor (/proc/stat diff on Linux, loadavg fallback on macOS)."""

    def __init__(self) -> None:
        self._cores = max(1, int(os.cpu_count() or 1))
        self._prev = _read_linux_cpu_counters()

    def sample(self) -> dict[str, float | int]:
        try:
            load1 = float(os.getloadavg()[0])
        except Exception:
            load1 = 0.0
        cur = _read_linux_cpu_counters()
        if cur is not None and self._prev is not None:
            d_busy = cur[0] - self._prev[0]
            d_total = cur[1] - self._prev[1]
            self._prev = cur
            pct = (100.0 * d_busy / d_total) if d_total > 0 else (100.0 * load1 / self._cores)
        else:
            self._prev = cur
            pct = 100.0 * load1 / self._cores
        pct = max(0.0, min(100.0, float(pct)))
        return {
            "cpu_util_pct": round(pct, 1),
            "cpu_load_1m": round(max(0.0, load1), 2),
            "cpu_cores": self._cores,
        }


def collect_cpu_stats() -> dict[str, float | int]:
    """One-shot CPU utilization/load helper."""
    return CpuMonitor().sample()


def collect_gpu_stats(device: torch.device | str = "cpu") -> dict[str, float]:
    """Collect CUDA GPU utilization %, power (W), and temperature (C) (<2 ms, zero extra deps)."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return {}
    idx = int(dev.index if dev.index is not None else 0)
    out: dict[str, float] = {}
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
                "-i",
                str(idx),
            ],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=True,
        )
        line = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            out["gpu_util_pct"] = round(float(parts[0]), 1)
            out["gpu_power_w"] = round(float(parts[1]), 1)
            out["gpu_temp_c"] = round(float(parts[2]), 1)
            return out
    except Exception:
        pass
    try:
        out["gpu_util_pct"] = round(float(torch.cuda.utilization(idx)), 1)
    except Exception:
        pass
    return out


class StatusTracker:
    """Atomic local status.json writer with optional non-blocking remote heartbeat publisher."""

    def __init__(
        self,
        status_path: Path = STATUS_PATH,
        device: torch.device | str = "cpu",
        gpu_name: str = "",
        expected_end_ts: float | None = None,
        heartbeat_callback: Callable[[dict[str, Any]], Any] | None = None,
        heartbeat_interval_s: float = 30.0,
    ) -> None:
        self.status_path = Path(status_path)
        self.device = str(device)
        self.gpu_name = gpu_name or self.device
        self.started_ts = round(time.time(), 2)
        self.expected_end_ts = round(expected_end_ts, 2) if expected_end_ts else None
        self.heartbeat_callback = heartbeat_callback
        self.heartbeat_interval_s = float(heartbeat_interval_s)
        self._cpu_mon = CpuMonitor()

        self._lock = threading.Lock()
        self._state = "idle"
        self._last_pushed_state: str | None = None
        self._last_pushed_ts = 0.0
        self._pending_payload: dict[str, Any] | None = None
        self._hb_event = threading.Event()
        self._hb_stop = threading.Event()
        self._hb_thread: threading.Thread | None = None
        if self.heartbeat_callback is not None:
            self._hb_thread = threading.Thread(target=self._hb_loop, name="alttco-zs-hb", daemon=True)
            self._hb_thread.start()

    def _hb_loop(self) -> None:
        while not self._hb_stop.is_set():
            triggered = self._hb_event.wait(timeout=0.5)
            if not triggered:
                continue
            self._hb_event.clear()
            with self._lock:
                payload = self._pending_payload
                self._pending_payload = None
            if payload is not None and self.heartbeat_callback is not None:
                try:
                    self.heartbeat_callback(payload)
                except Exception:
                    pass

    def _write_atomic(self, payload: dict[str, Any]) -> None:
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.status_path.with_suffix(self.status_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.status_path)

    def set_state(
        self,
        state: str,
        label: str,
        detail: str = "",
        progress_pct: float | None = None,
        update: int | None = None,
        mem: dict[str, float] | None = None,
        cpu: dict[str, float | int] | None = None,
        gpu: dict[str, float] | None = None,
        extra: dict[str, Any] | None = None,
        force_heartbeat: bool = False,
    ) -> dict[str, Any]:
        norm_state = state if state in VALID_STATES else "training"
        now = time.time()
        payload: dict[str, Any] = {
            "state": norm_state,
            "label": label,
            "detail": detail,
            "progress_pct": round(float(progress_pct), 1) if progress_pct is not None else None,
            "device": self.device,
            "gpu_name": self.gpu_name,
            "update": update,
            "started_ts": self.started_ts,
            "updated_ts": round(now, 2),
            "expected_end_ts": self.expected_end_ts,
            "mem": mem if mem is not None else collect_memory_stats(self.device),
            "cpu": cpu if cpu is not None else self._cpu_mon.sample(),
            "gpu": gpu if gpu is not None else collect_gpu_stats(self.device),
        }
        if extra:
            payload.update(extra)

        self._write_atomic(payload)

        if self.heartbeat_callback is not None:
            with self._lock:
                state_changed = norm_state != self._last_pushed_state
                interval_elapsed = (now - self._last_pushed_ts) >= self.heartbeat_interval_s
                self._state = norm_state
                if force_heartbeat or state_changed or interval_elapsed or norm_state in ("finished", "error"):
                    self._last_pushed_state = norm_state
                    self._last_pushed_ts = now
                    self._pending_payload = dict(payload)
                    self._hb_event.set()
        return payload

    def close(self, flush_timeout: float = 4.0) -> None:
        if self._hb_thread is None:
            return
        # Wait briefly if a final heartbeat is queued/in-flight
        deadline = time.time() + flush_timeout
        while time.time() < deadline:
            with self._lock:
                pending = self._pending_payload is not None
            if not pending:
                break
            time.sleep(0.05)
        self._hb_stop.set()
        self._hb_thread.join(timeout=flush_timeout)
