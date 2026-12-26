# Phase 5 Plan (v2) — Training Speed, Compute-Unit Efficiency & Mobile Phone Monitor

> **Status:** v2 implemented locally (`36/36` pytest passing; dashboard live on `0.0.0.0:8001/monitor`). Live 1-hour Colab v1 L4 session left running untouched; Colab L4 v2 push & benchmark pending post-run review.
> **Target packages:** `src/alttco_zs/train/ppo.py`, `src/alttco_zs/sim/env_batch.py`, `src/alttco_zs/model/network.py`, `src/alttco_zs/eval/sim_eval.py`, `notebooks/colab_train.ipynb`, `src/alttco_zs/config.py`, `src/alttco_zs/dashboard/server.py`, `src/alttco_zs/dashboard/static/monitor.html`, `src/alttco_zs/dashboard/static/index.html`, and optional `docs/monitor.html`
> **Master plan:** [../PLAN.md](../PLAN.md)

## 1. Goal & Colab Cost Economics

Google Colab bills **Compute Units (CU)** strictly by **wall-clock reservation time × VM tier** (GPU type + Standard vs. High-RAM) — **NOT** by GPU utilization or actual VRAM/RAM usage.

- **Current v1 baseline (live NVIDIA L4 High-RAM, `B = 1024, T = 64`):** `~12,869` physics FPS.
- **v2 target (same L4 GPU, same CU/hr cost):** **`50,000 – 100,000+` physics FPS** (**4×–8× more training frames per Compute Unit**).

---

## 2. Planned v2 Workstreams

### Workstream A — Training Speed & Compute-Unit Efficiency

#### 2.1 Remove Per-Step CUDA → CPU Sync in Chunk-Milestone Check (`ppo.py`) — *Highest ROI*
- **Current bottleneck:** On every single rollout step (`64 ×` per update), `ppo.py` runs `env.y.detach().cpu().tolist()` and `ep_max_chunk.detach().cpu().tolist()` followed by a Python loop `for idx in range(B):` (1,024 iterations on L4!). This forces 64 hard GPU pipeline stalls per update.
- **v2 Fix:**
  - Store a padded GPU tensor `chunk_ys_tensor` of shape `(B, MAX_CHUNKS)` (filled with `-1e9` for unused slots).
  - Replace the entire Python loop with one vectorized GPU expression:
    ```python
    crossed = (env.y[:, None] < chunk_ys_tensor).sum(dim=1)
    gain = torch.clamp_min(crossed - ep_max_chunk, 0)
    rew = rew + cfg.chunk_milestone_bonus * gain.float()
    ep_max_chunk = torch.maximum(ep_max_chunk, crossed)
    ```
  - **Zero** GPU→CPU transfers inside the rollout loop!

#### 2.2 Asynchronous Background Procedural Level Producer (`ppo.py`) — *Eliminates CPU Stalls*
- **Current bottleneck:** Whenever `done.any()`, `ppo.py` synchronously runs `gen.generate_tower(...)` (including BFS `verify_chunk()`) on Colab's 2–4 shared vCPUs while the L4 GPU sits completely idle.
- **v2 Fix:**
  - Add a lightweight daemon producer thread (or `ProcessPoolExecutor` if CPU-bound) filling per-tier `queue.Queue` buffers of pre-verified `LevelSpec` towers **in parallel while the GPU rolls out and trains**.
  - Inside the `T`-step rollout loop, when an env finishes, pop a pre-built tower in `< 0.1 ms` (never stalling on BFS/procgen!).
  - Serialize/restore generator seed cleanly when saving checkpoints.

#### 2.3 Fast cuDNN Multi-Step GRU Path (`network.py`)
- **Current bottleneck:** `evaluate_sequences()` runs a 64-iteration Python `for t in range(T):` loop calling `self.gru(feats[t:t+1], h)` one step at a time during PPO updates.
- **v2 Fix:**
  - Add a fast path in `evaluate_sequences()`:
    - When `dones_prev_seq` is all zeros for a minibatch (which is true for most `64`-step chunks!), execute **one fused cuDNN call**: `seq_out, _ = self.gru(feats, h0)`.
    - Even when some envs reset mid-window, split along the batch dimension into `clean_envs` (fused single cuDNN call!) and `reset_envs` (masked `T`-step loop only on the few envs that actually finished inside that 2-second chunk!).
  - Bitwise / numerically identical (`atol < 1e-5`) to the masked loop.

#### 2.4 `torch.compile` / CUDA Graphs on Hot Kernels (`env_batch.py`, `network.py`)
- **Current bottleneck:** Eager PyTorch launches dozens of tiny elementwise CUDA kernels per physics frame (`_move_and_slide`, `_handle_special_tiles`, `build_obs`).
- **v2 Fix:**
  - Gate behind `compile_mode: str = ""` (off by default on CPU/MPS; enabled on CUDA L4/A100 once warmed up).
  - Compile `encode_obs()` (CNN + MLP + fusion) and static-shape physics helper kernels with `torch.compile(mode="reduce-overhead")` / `default`, keeping clean eager fallback if compilation hits any graph break.

#### 2.5 `bfloat16` / `float16` Rollout Spatial Buffer (`ppo.py`)
- **Current bottleneck:** `sp_buf` `(64, 1024, 9, 33, 33)` in `float32` consumes ~2.6 GB VRAM and doubles memory bandwidth during PPO epochs.
- **v2 Fix:**
  - Store `sp_buf` as `bfloat16` (on L4/A100) or `float16` (on T4) — all 9 channels are in `[0, 1]`, so precision loss is negligible while VRAM & bandwidth drop **2×**, unlocking **`B = 2048`** on L4 (`22 GB VRAM`).

#### 2.6 Combined GPU Eval Pass with Stall Early-Exit & Wall-Clock Sync (`sim_eval.py`, `ppo.py`)
- **Eval optimization:**
  - Combine the `50` `val_suite.npz` towers + `1` `official_level.npz` tower into a **single `51`-env batched GPU eval pass** during training.
  - Add optional `stall_patience_s = 25.0` early-exit *during training evals only*: if an env's `best_y` hasn't improved for 25 simulated seconds, mark it stalled so random/early policies finish eval in seconds instead of waiting 180s! (Full 180s no-early-exit remains default for CLI `eval-sim` and `eval-godot`.)
- **Wall-clock sync cadence:**
  - Add `sync_interval_minutes: float = 10.0` (alongside `sync_every`) so GitHub `runs-sync` pushes happen predictably every ~10 minutes regardless of how fast GPU updates fly!

#### 2.7 Colab VM Tier Benchmark (`M frames / Compute Unit`)
Once v2 optimizations land, run a 5-minute standardized benchmark comparing:

| Colab VM Tier | Est. CU / hr | v2 Physics FPS | Million Frames / CU |
|---|---:|---:|---:|
| T4 GPU (Standard) | ~1.5–2.0 | *TBD* | *TBD* |
| L4 GPU (Standard) | ~4.0–4.8 | *TBD* | *TBD* |
| L4 GPU (High-RAM) | ~4.8–5.5 | *TBD* | *TBD* |
| A100 GPU | ~12–15 | *TBD* | *TBD* |

Pick whichever VM delivers the highest **`Million Frames / Compute Unit`** (likely Standard-RAM L4 if RAM isn't needed!).

### Workstream B — Read-Only Mobile / Phone Monitor

#### 2.8 Local Wi-Fi Read-Only Phone Monitor (`/monitor` on `0.0.0.0:8001`)
Matches the proven LAN read-only monitor pattern used in `ALTTCO TAS` while remaining completely isolated on **port `8001`**:

- **Network binding (`src/alttco_zs/config.py`):**
  - Change default `DASHBOARD_HOST` from `"127.0.0.1"` to `"0.0.0.0"` (still overridable via `ALTTCO_ZS_HOST`, keeping port `8001` strictly separate from `ALTTCO TAS` on port `8000`).
- **Strict LAN read-only middleware (`src/alttco_zs/dashboard/server.py`):**
  - Add `_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}`.
  - Add `_detect_lan_ip()` using the zero-traffic UDP socket trick (`connect(("10.255.255.255", 1))` → `getsockname()[0]`).
  - Add `@app.middleware("http") async def lan_readonly_guard(request, call_next)`:
    - **Loopback clients** keep full Control Center access (`/` → `index.html`, all `POST` triggers, and WebSocket Infinite Tower controls).
    - **Non-loopback LAN clients** receive **`403 Forbidden`** (`{"detail": "Read-only LAN monitor: controls are only available from localhost"}`) on any non-`GET`/`HEAD`/`OPTIONS` request (`POST`/`PUT`/`PATCH`/`DELETE`), and `GET /` auto-serves `monitor.html`.
- **Route & status exposure (`src/alttco_zs/dashboard/server.py`, `index.html`):**
  - Add `GET /monitor` serving `src/alttco_zs/dashboard/static/monitor.html` (accessible from both phone and Mac preview).
  - Expose `lan_ip` and `lan_monitor_url` (`http://<lan_ip>:<port>/monitor`) in `GET /api/status`.
  - Display a clickable LAN Monitor URL banner/badge in the desktop Control Center (`index.html`) header.
- **Background sync freshness:**
  - Auto-enable background `runs-sync` polling (e.g., every 5 min when a git remote is configured, with a manual override toggle) so the Mac dashboard stays fresh for the phone while Colab trains.
- **Mobile-first UI (`src/alttco_zs/dashboard/static/monitor.html`):**
  - Dark responsive layout (`viewport`, safe-area padding, large readable metric cards, **zero destructive/control buttons**).
  - Battery-friendly **60-second auto-refresh** with visible countdown + manual **Refresh Now** button (no heavy 30 FPS WebSocket video stream on phone).
  - Panels & metrics:
    - Live training status & freshness badge (last Colab sync timestamp / update #)
    - Physics FPS & estimated **`M frames / CU`**
    - Frontier Tier (`T1–T4`) & Speed Ramp status
    - Official Tower PB (**In-Sim** vs. **Verified Real-Godot**)
    - 50-tower Val Win Rates
    - Policy Entropy & Value Loss
    - Lightweight inline SVG/Canvas progress charts (Official Progress %, Val Win Rate, Physics FPS)

#### 2.9 Optional Away-From-Home Cellular Monitor (Zero-Backend GitHub Pages `docs/monitor.html`)
- Because Colab pushes `metrics.jsonl` and `sync_meta.json` directly to the public `runs-sync` branch of `ariduino/alttco-zs`, provide an optional static client-side `docs/monitor.html` that fetches `https://raw.githubusercontent.com/ariduino/alttco-zs/runs-sync/metrics.jsonl` directly from GitHub in the phone browser.
- Enables live training monitoring over cellular data even when away from home Wi-Fi or when the Mac is asleep — strictly read-only, zero tokens/secrets, zero backend server.

---

## 3. Verification & Parity Plan

1. **Numerical parity tests (`tests/test_v2_throughput.py`):**
   - Vectorized GPU chunk-milestone reward matches v1 Python reference identically across random trajectories.
   - Fast fused GRU path (`clean_envs` + `reset_envs` split) matches full masked loop within `atol = 1e-5`.
   - Async level producer thread shuts down cleanly with zero leaked threads and produces 100% verified towers.
   - `bf16` `sp_buf` maintains stable PPO updates with zero `NaN`/`Inf`.
2. **Mobile Monitor & Security tests (`tests/test_dashboard_and_eval.py`):**
   - `GET /monitor` returns `200` with no control-action buttons/endpoints.
   - Simulated non-loopback LAN client: `GET /` serves `monitor.html`, `GET /api/status` and `GET /api/metrics` return `200`, and `POST /api/sync/pull`, `POST /api/eval/godot`, `POST /api/watcher/toggle`, and `POST /api/infinite/reset` all return `403 Forbidden`.
   - Loopback client (`127.0.0.1` / `testclient`) retains full Control Center access, and `GET /api/status` includes `lan_ip` and `lan_monitor_url`.
3. **Full regression suite:** All 30+ existing pytest tests (including real-Godot Frame-0 parity) must remain green.
4. **Throughput benchmark:** Log side-by-side **v1 vs. v2 physics FPS** on both **Mac MPS** and **Colab L4**.

---

## 4. Implementation Checklist (After Current 1h L4 Run Wraps Up)

- [x] Review results & curves from the live 1-hour v1 L4 session (ran `upd 128 → 281`, val prog `4.2% → 11.9%`, official in-sim `2.0% → 3.6%`, ep return `0.73 → 4.47`; caught `GH_TOKEN` missing `Contents: Write`, ~200s eval overhead, and thundering-herd timeout cliffs dropping `12,750 → 2,584 phys FPS`).
- [x] Add v2 post-run safeguards: staggered initial timeouts + `±15%` jitter (`ppo.py`), `eval_dt_s` metric logging, and non-destructive `verify_push_access()` `--dry-run` preflight check in Colab Cell 3 (`github_sync.py`, `colab_train.ipynb`, `eval_every=40`).
- [x] Add zero-maintenance 2-cell Colab launcher (`src/alttco_zs/colab_runner.py`, `alttco-zs colab-run`, permanent 2-cell `notebooks/colab_train.ipynb` keeping VM alive on `PreflightError`).
- [x] Reconcile `origin/main` commit `b1e37d3` (`Created using Colab`) cleanly with local `dcbb99f` (`sys.path` fix) before pushing v2 code.
- [x] Implement 2.1 (vectorized `chunk_ys` GPU milestone reward — zero CPU sync).
- [x] Implement 2.2 (async background level producer queue).
- [x] Implement 2.3 (fused cuDNN GRU fast path for non-resetting envs).
- [x] Implement 2.4 (optional `torch.compile` gated cleanly for CUDA).
- [x] Implement 2.5 (`bf16`/`fp16` `sp_buf` on CUDA).
- [x] Implement 2.6 (single 51-env eval with training-only stall early-exit + `sync_interval_minutes`).
- [x] Implement 2.8 (default `0.0.0.0:8001` bind, `lan_readonly_guard` `403` middleware, `/monitor` route, `monitor.html`, `lan_ip`/`lan_monitor_url` in `/api/status` & `index.html`, auto-enabled `runs-sync` polling).
- [x] Implement 2.9 (optional static GitHub Pages `docs/monitor.html` cellular viewer).
- [x] Add `tests/test_v2_throughput.py` and LAN security / `/monitor` tests in `tests/test_dashboard_and_eval.py`; verify full pytest suite passes.
- [ ] Benchmark v2 on Mac MPS + Colab L4 (Standard vs. High-RAM) and fill in the `M frames / CU` table.
