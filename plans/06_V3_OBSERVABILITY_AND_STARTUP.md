# Phase 6 Plan (v3) — Live Process Status, RAM/VRAM Telemetry, Fast Startup & Token Hardening

> **Status:** Planning only — no v3 source code modified yet (live v2 1-hour Colab L4 session is running until ~`3:45 PM CST`).
> **Target packages:** `src/alttco_zs/train/telemetry.py`, `src/alttco_zs/train/ppo.py`, `src/alttco_zs/eval/github_sync.py`, `src/alttco_zs/dashboard/server.py`, `src/alttco_zs/dashboard/static/index.html`, `src/alttco_zs/dashboard/static/monitor.html`, `docs/monitor.html`
> **Master plan:** [../PLAN.md](../PLAN.md)

## 1. Goal

Give instant visibility into **what process is running right now** (idle vs. generating levels vs. compiling vs. training vs. evaluating vs. syncing vs. real-Godot eval), log & chart **System RAM + GPU VRAM** usage across all dashboards, slash `B = 2048` initial tower startup from ~2.5 minutes down to **~10–15 seconds**, fix the throughput/sync bottlenecks observed in the live v2 L4 run, and harden `GH_TOKEN` validation/redaction so a malformed token can never leak into logs.

---

## 1.5 Observed Issues from Live v2 L4 Run (Tracked for v3)

| ID | Issue Observed | Root Cause | Planned v3 Fix |
|---|---|---|---|
| **V3-1** | `torch.compile` dynamic-shape recompilation (`7,236 phys FPS` at `upd 130`) | `torch.compile(model.encode_obs, mode="default")` defaults to `dynamic=False`, so varying `len(t_ids)` batch sizes during timeout bootstrapping trigger repeated `torch._inductor` recompiles in early updates | Compile with `dynamic=True` (or run tiny bootstrap `t_ids` batches on an eager uncompiled helper so compiled kernels only see fixed rollout/PPO batch shapes) |
| **V3-2** | Per-step `done.any()` triggering full-batch `reset()` & double `build_obs()` | Continuous per-step timeout staggering across `B = 2048` makes `done.any()` `True` on nearly every rollout step, causing `replace_levels()` → `reset(env_mask=done)` to `masked_fill_` all `(2048, H, W)` tile timers and re-run `build_obs()` across all `2,048` envs a second time every step | Add slot-only `reset_slots(done_ids)` / `build_obs(env_ids=done_ids)` in `env_batch.py` (touching only `done_ids`), and group staggered timeouts into `16–32` discrete buckets so resets batch cleanly every ~15–20 steps |
| **V3-3** | Dashboard appears frozen / slow to update (10–15 min blind window) | Colab pushes `runs-sync` (45 MB `.pt` files) only every `20` updates / `10` min, Mac's `_auto_watcher_loop()` polls only every `300s` (5 min) and silently swallows errors (`except Exception: pass`), and no live process status or "last checked / syncing" state is shown | Push `< 1 KB` `runs-status/status.json` (plus latest metric summary) on every phase transition and every `60s`; poll `runs-status` every **`30–60s`** on Mac (SHA-gating heavy `runs-sync` `.pt` pulls); surface `last_checked_ts` + visible sync errors; render live Process Status pill across all dashboards |
| **V3-4** | ~`1m 45s` sequential CPU startup for `2,048` initial towers | `train_ppo()` generates `B = 2048` towers sequentially on the main thread before GPU allocation begins | Seed a pool of `min(B, 256)` fresh verified towers with randomized spawn/freeze/bucketed timeouts (~10–15s startup) and live `generating_levels` progress, while `AsyncTowerProducer` fills unique towers on every reset |
| **V3-5** | Missing System RAM & GPU VRAM logging / charts | `metrics.jsonl` does not record CUDA/MPS VRAM or process/VM System RAM | Zero-dependency `collect_memory_stats(device)` logged every update in `metrics.jsonl` + Memory card & VRAM/RAM chart on all dashboards |
| **V3-6** | Malformed multiline `GH_TOKEN` leaked into preflight traceback | `github_sync.py` only redacted the raw token string verbatim after a newline broke the git URL | Reject tokens containing `\n`/`\r`/whitespace before constructing any git URL, and regex-redact `x-access-token:[^@\s]+` + `github_pat_[^\s@'"]+` in all git errors |
| **V3-7** | 12 CUDA→CPU syncs + 3 full `(B, H, W)` timer decrements per 60 Hz physics frame in `env_batch.py` | `step_physics_frame()`, `_move_and_slide()`, and `_handle_special_tiles()` run 12 `if mask.any():` syncs/frame (`1,536` stalls/update) and decrement `water_frozen`, `cloud_poof`, `spring_cd` across all `(B, H, W)` elements every tick | Replace decrementing timers with timestamp tensors (`_water_frozen_until`, `_cloud_poof_until`, `_spring_cd_until` vs `physics_frames`), eliminate all `.any()` syncs via unconditional `torch.where` + zero-sync `scatter_reduce_(reduce="amax")`, and log `t_rollout_s`, `t_replace_s`, `t_ppo_s` |
| **V3-8** | Under-utilized High-RAM L4 resources (`7.6 / 22.5 GB` VRAM, `8.1 / 53.0 GB` System RAM at `B=2048`) | Colab forces High-RAM on L4, yet v2 only used ~34% VRAM / ~15% System RAM and a single-thread procgen loop | Scale L4 to **`NUM_ENVS=4096, MAX_FRAMES_MB=16384`** (A100: `8192/32768`, T4: `2048/8192`) and add a `4`-worker `spawn` `ProcessPoolExecutor` procgen pool with up to `1024` cached towers/tier in System RAM |

---

## 2. Planned v3 Workstreams

### Workstream A — RAM & GPU VRAM Telemetry (`3.1`)
- **Zero-dependency telemetry helper (`src/alttco_zs/train/telemetry.py`):**
  - Implement `collect_memory_stats(device)` (`< 0.05 ms` overhead per update, no extra packages):
    - **CUDA (Colab T4 / L4 / A100):** `gpu_vram_alloc_gb`, `gpu_vram_reserved_gb`, `gpu_vram_peak_gb`, `gpu_vram_total_gb` (via `torch.cuda.memory_allocated()`, `memory_reserved()`, `max_memory_allocated()`, `get_device_properties()`).
    - **Mac MPS:** `gpu_vram_alloc_gb` (`torch.mps.current_allocated_memory()`), `gpu_vram_reserved_gb` (`torch.mps.driver_allocated_memory()`).
    - **System RAM (CPU):** `sys_ram_rss_gb`, `sys_ram_peak_gb` (`resource.getrusage` normalized KiB on Linux vs. bytes on macOS + `/proc/self/status` `VmRSS`), plus `sys_ram_used_gb`, `sys_ram_total_gb` (from `/proc/meminfo` on Linux/Colab).
- **Per-update logging (`ppo.py`):**
  - Append the memory stats snapshot to every `metrics.jsonl` row.
- **Dashboard & Phone Monitor visualization (`index.html`, `monitor.html`, `docs/monitor.html`):**
  - Add a **Memory (VRAM / RAM)** metric card (e.g., `VRAM: 8.2 / 22.0 GB (peak 9.1)` + `RAM: 3.4 / 53.0 GB`).
  - Add a **VRAM & RAM over updates** Canvas chart so memory growth/leaks are caught immediately and exact headroom for `NUM_ENVS` / VM sizing is clear.

### Workstream B — Live Process Status Indicator (`3.2`)
- **Structured state machine:**
  - States: `idle`, `starting`, `generating_levels`, `compiling`, `training`, `evaluating`, `syncing`, `godot_eval`, `finished`, `error`.
  - Schema: `{state, label, detail, progress_pct, device, gpu_name, update, started_ts, updated_ts, expected_end_ts, mem}`.
- **Local atomic status file:**
  - Write `runs/status.json` atomically (`.tmp` + `os.replace`) on every phase transition and periodically during long phases (such as initial tower generation).
- **Ultra-fast remote heartbeat (`runs-status` branch in `github_sync.py`):**
  - Add `push_status_heartbeat()` / `pull_status_heartbeat()` using a tiny dedicated orphan branch **`runs-status`** (`< 1 KB` `status.json`, `< 0.5s` push — never touches the 45 MB `.pt` checkpoints on `runs-sync`!).
  - Push on key phase transitions (`generating_levels` → `compiling` → `training` → `evaluating` → `finished` / `error`) and every ~2 minutes during training.
- **Dashboard merging & automatic staleness fallback (`server.py`):**
  - `GET /api/status` merges local process status (including `godot_eval_running`) with the latest `runs-status/status.json`.
  - Automatically falls back to **`idle`** when `updated_ts` exceeds the heartbeat TTL (e.g., `15` min) or `state == "finished"` so disconnected Colab VMs never appear stuck as "Training".
- **Color-coded UI pill & detail banner (`index.html`, `monitor.html`, `docs/monitor.html`):**
  - Clear visual pill showing the active state (e.g., green `Training`, cyan `Generating Levels`, gold `Evaluating`, purple `Compiling`, blue `Real-Godot Eval`, slate `Idle`, red `Error`), phase detail (`Generating 128/256 seed towers...`), elapsed / ETA countdown, and last-heartbeat age.
  - `docs/monitor.html` reads `https://raw.githubusercontent.com/ariduino/alttco-zs/runs-status/status.json` directly over HTTPS (zero backend).

### Workstream C — Fast Startup & Token Hardening (`3.3` & `3.4`)
- **`3.3` Fast Parallel Initial Tower Startup (`ppo.py`):**
  - Replace the sequential `2,048`-tower loop at the start of `train_ppo()` with a chunked/parallel generator seeding a pool of `min(B, 256)` freshly generated verified towers across initial slots (with randomized spawn x-offset, freeze phase, and staggered timeouts), while `AsyncTowerProducer` immediately replaces slots with 100% unique fresh towers on every reset.
  - Cuts `B = 2048` Colab startup from **~2.5 minutes down to ~10–15 seconds**, while updating live `generating_levels` progress (`progress_pct`).
- **`3.4` Hardened `GH_TOKEN` Sanitization & Redaction (`github_sync.py`):**
  - Explicitly reject tokens containing `\n`, `\r`, or internal whitespace **before** constructing any git URL (raising a clean, token-free validation error).
  - Regex-redact both `x-access-token:[^@\s]+` and `github_pat_[^\s@'"]+` in all git error strings so malformed secrets can never appear in notebook outputs or logs.

### Workstream D — Post-v2 Training Findings (Placeholder)
- After the live 1-hour v2 Colab L4 session finishes (~`3:45 PM CST`), inspect learning curves, `eval_dt_s`, FPS, and `runs-sync` checkpoints and fold any curriculum/hyperparameter adjustments here before implementing v3.

---

## 3. Verification Plan

1. **Unit tests (`tests/test_v3_observability.py`):**
   - `collect_memory_stats(device)` returns valid finite values on CPU/MPS (and mocked CUDA dict fields).
   - Status state machine writes atomic `runs/status.json`, transitions cleanly, and falls back to `idle` when heartbeat timestamp exceeds TTL or `state == "finished"`.
   - `push_status_heartbeat()` / `pull_status_heartbeat()` round-trip cleanly on a local bare git repo without disturbing `runs-sync`.
   - Multiline / whitespace `GH_TOKEN` values are rejected immediately with zero token substring leaked; regex redactor masks `github_pat_...` and `x-access-token:...`.
   - Fast initial tower startup produces valid `B`-sized env batches quickly with randomized initial offsets and staggered timeouts.
   - Dashboard `GET /api/status` exposes merged `process_status` and memory telemetry; `index.html` and `monitor.html` render the status indicator and memory card safely (`textContent`).
2. **Full regression suite:** All existing 41+ pytest tests remain green.

---

## 4. Implementation Checklist (Pending v2 Run Review)

- [ ] Review live v2 1-hour Colab L4 results (~`3:45 PM CST`) & log v2 FPS / `M frames / CU` / eval times in `plans/05_V2_THROUGHPUT_AND_SCALING.md`.
- [ ] Fold any v2 training/hyperparameter adjustments into Workstream D above.
- [x] Fix **V3-1**: `torch.compile(..., dynamic=True)` + eager uncompiled helper (`act_eager` / `encode_obs_eager`) for variable-size timeout bootstrap batches.
- [x] Fix **V3-2**: slot-only `reset(..., return_only_masked=True)` / `build_obs(env_ids)` in `env_batch.py` + `16` discrete timeout stagger buckets & quantized reset horizons in `ppo.py`.
- [x] Fix **V3-3**: 45s lightweight `runs-status` polling on Mac, SHA-gated heavy `runs-sync` `.pt` pulls, visible `last_checked_ts` + sync error reporting (no silent `except Exception: pass`).
- [x] Implement `3.1` / **V3-5** (`src/alttco_zs/train/telemetry.py` + `metrics.jsonl` logging + Memory card & chart on all dashboards).
- [x] Implement `3.2` (atomic `runs/status.json` + lightweight `runs-status` heartbeat + staleness→`idle` guard + color-coded status pill on all dashboards).
- [x] Implement `3.3` / **V3-4** (fast initial tower pool startup with live `generating_levels` progress).
- [x] Implement `3.4` / **V3-6** (strict `GH_TOKEN` newline/whitespace rejection + regex redaction in `github_sync.py`).
- [x] Fix **V3-7**: timestamp tile timer tensors + zero-sync `env_batch.py` (`torch.where` + `scatter_reduce_`) + phase timing logs (`t_rollout_s`, `t_replace_s`, `t_ppo_s`).
- [x] Fix **V3-8**: High-RAM L4 sizing (`B=4096, MAX_FRAMES_MB=16384`, A100 `8192/32768`, T4 `2048/8192`) + `4`-worker `spawn` `ProcessPoolExecutor` procgen pool (`buffer_per_tier` up to `1024`).
- [x] Fix **V3-9** (orphan force-push fetch bug!): Added leading `+` force-refspec to `pull_runs_sync()` & `pull_status_heartbeat()` so Mac dashboard never rejects orphan force-pushed `runs-sync` / `runs-status` updates (`non-fast-forward` root cause of stale dashboard!), and isolated `alttco-zs bench` `status_path` to temp dir.
- [ ] Add `tests/test_v3_observability.py` and verify full pytest suite passes.
- [ ] Push v3 to `origin/main` (auto-picked up by the zero-maintenance 2-cell `alttco_train.ipynb` Drive launcher!).
