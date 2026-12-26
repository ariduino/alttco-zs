# Phase 7 Plan (v4) — Eliminating the 87.5% PPO Backward Bottleneck (`15.9k → 50k–80k+` Training FPS)

> **Status:** Planning only — live v3 Colab L4 session is actively running (`B = 4096`, `runs-status` live).
> **Root-cause proof from live v3 `runs-status/status.json` (`update 183`, `524,288` physics frames/update on NVIDIA L4):**
> - **Rollout + zero-sync physics (`r`):** **`4.12s`** → **`127,254 phys FPS`!** *(Physics goal already smashed!)*
> - **Async 4-worker procgen + slot-only replace (`rep`):** **`0.00s`!** *(Zero CPU stalls!)*
> - **PPO backward (`ppo`):** **`28.87s` (87.5% of wall time!)**
> - **VRAM:** `alloc=5.4 GB`, `peak=9.0 GB / 22.0 GB`, `reserved=14.33 GB`
> - **System RAM:** `12.8 GB / 53.0 GB` (40 GB free)

## 1. Exact v4 Optimizations (Attacking the 28.87s PPO Step)

1. **`ppo_epochs = 1` or `2` (instead of `3`) on large batches (`B = 4096`):**
   - With `262,144` decision frames (`524,288` physics frames) per update, 3 epochs does **3× full CNN backward passes** on mostly redundant early-policy gradients (`ppo_epochs = 1–2` is standard for large-batch IMPALA/PPO and cuts `28.9s → 9.6–19.2s` immediately!).
2. **`channels_last` (`NHWC`) memory format for IMPALA CNN on L4 Tensor Cores:**
   - L4 Ada Tensor Cores execute `Conv2d` in `bf16` **2×–3× faster** in `torch.channels_last` layout with zero accuracy change.
3. **Fused Adam (`torch.optim.Adam(..., fused=True)` on CUDA):**
   - Eliminates dozens of tiny per-parameter optimizer kernel launches across `1.3M` params.
4. **Compile full PPO forward loss (CNN + MLP + fusion) + avoid redundant `sp_buf.to(buf_dtype)` copy:**
   - Note: `r=4.12s` proves rollout is already blazing fast; verify `evaluate_sequences()` isn't triggering extra copies or `fp32` upcasts on `MaxPool2d`/`LayerNorm`/`Conv2d` (`torch.autocast("cuda", dtype=torch.bfloat16)`).
5. **Investigate why `update 183` ran instead of `200`:**
   - `v2` saved `best_val.pt`/`latest.pt` at `upd 199` (wait: check `meta["update"]` vs `metrics.jsonl` row `181` in `runs-sync` — `sync_meta` said `last_update: 199`, while `v3` resumed at `upd 180` because `save_every=20` saved `latest.pt` at `upd 180` and `final sync` didn't overwrite `latest.pt` before exiting on interrupt!).
   - **v4 Fix:** On `KeyboardInterrupt` / graceful stop inside `train_ppo()`, always save `latest.pt` before pushing `final sync:` so zero updates are ever lost on early interrupt!
6. **TF32 & cuDNN autotuning (Ada Tensor Core throughput):**
   - Enable `torch.set_float32_matmul_precision("high")` and `torch.backends.cudnn.benchmark = True` on CUDA so `Linear`, `GRU`, and `Conv2d` pick the fastest L4 Tensor Core kernels automatically.
7. **Eliminate the 64-step Python GRU reset loop firing on every minibatch (`~3,072` serial launches/update!):**
   - With `16` timeout buckets across `B = 4096`, nearly every minibatch contains at least one mid-window reset (`reset_idx` non-empty), forcing all `16 × 3 = 48` minibatches per update to run a 64-step Python `for t in range(64): self.gru(...)` loop.
   - *v4 Fix:* Group/partition `clean_envs` vs. `reset_envs` so the masked loop executes on packed reset-only minibatches (or runs one fused cuDNN segment call per contiguous episode chunk), cutting Python GRU launches by **10×–16×**!
8. **PPO sub-timing diagnostics (`t_cnn_s`, `t_gru_s`, `t_bwd_s`):**
   - Add optional breakdown timers inside a short diagnostic `alttco-zs bench` mode so we verify exact L4 SM/Tensor Core compute utilization (`M frames / CU`) before & after v4.
9. **Memory Target Philosophy (Maximize Compute, NOT Raw RAM %):**
   - **VRAM target:** **`~60–70%` (`13–16 GB / 22 GB`)** — leaves safe headroom when Tier 4 towers grow taller (`320+` tiles) and avoids overly huge batch sizes that hurt PPO sample efficiency.
   - **System RAM target:** **Only what keeps `rep ≈ 0.00s`** (`~12–15 GB / 53 GB` already does!). Leaving unused System RAM free costs zero speed and zero extra Compute Units — filling RAM with extra cached towers won't make PPO backward faster.
10. **Tune `eval_every` / `MAX_FRAMES_MB`:**
    - Remember `peak = 9.0 GB / 22.0 GB` (only 41% peak VRAM!), and `reserved = 14.33 GB` (allocator fragmentation from variable shapes / `torch.compile`). Keeping `max_frames_per_mb = 16384` (or testing `32768`) with `channels_last` + `ppo_epochs = 1` targets **`50,000 – 80,000+` end-to-end training FPS**!
11. **CPU Utilization & Load Telemetry on All Dashboards (`telemetry.py`, `ppo.py`, `index.html`, `monitor.html`, `docs/monitor.html`):**
    - Zero extra dependencies (`< 0.05 ms` overhead per update):
      - **Linux / Colab:** Diff `/proc/stat` aggregate `cpu` counters between updates for exact VM-wide **`cpu_util_pct`** (`0–100%` across all vCPUs — capturing both the main training process AND all `4` `ProcessPoolExecutor` procgen workers!).
      - **macOS / fallback:** `os.getloadavg()[0] / os.cpu_count() * 100.0` + `resource.getrusage()` CPU-time delta.
      - Also log **`cpu_load_1m`** (`os.getloadavg()[0]`) and **`cpu_cores`** (`os.cpu_count()`).
    - Include `cpu_util_pct`, `cpu_load_1m`, `cpu_cores` in every `metrics.jsonl` row and in live `runs-status/status.json` heartbeats.
    - Display on **Mac Control Center (`index.html`)**, **Wi-Fi Phone Monitor (`monitor.html`)**, and **GitHub Pages Cellular Monitor (`docs/monitor.html`)**:
      - Live **CPU** metric card (e.g., `42% · load 5.1 / 12c`)
      - **CPU Utilization %** chart (`0–100%`) over updates alongside VRAM/RAM and Physics FPS.
12. **Fix Backwards-Looping Charts After Resumed / Interrupted Runs (`index.html`, `monitor.html`, `docs/monitor.html`, `ppo.py`):**
    - *Root cause (seen in Phone Monitor screenshot):* When v2 was interrupted at `upd 199` while `latest.pt` was saved at `upd 180`, v3 resumed at `upd 180` and appended `upd 181..197` to `metrics.jsonl`. Plotting `[r.update, val]` in file order drew a backwards stroke from `x = 199` → `x = 181`, creating a giant triangle/loop over v2.
    - *v4 Fix (both data-side & chart-side so existing history renders cleanly):*
      - **Data-side:** Save `latest.pt` on `KeyboardInterrupt`/graceful stop (Item 5) and stamp a short `run_id` on every `metrics.jsonl` row.
      - **System Charts (Physics FPS, Memory VRAM/RAM, CPU %):** Plot chronologically by sequential index `0..N-1` (never backwards!) with subtle dashed vertical session dividers whenever `r.update <= prev.update` or `r.run_id !== prev.run_id` — clearly showing v1 → v2 → v3 → v4 left-to-right.
      - **Learning Charts (Official Progress %, Val Win Rate T1–T4):** Deduplicate by `update` (latest row wins, matching resumed checkpoint lineage) and sort ascending by `update`, plus guard `drawChart`/`drawLineChart` to break strokes (`moveTo`) instead of ever drawing backwards.
      - **Axis polish:** Add X-axis tick labels (start / mid / end) across all 3 dashboards.
13. **Fast Live Chart Updates (`metrics.jsonl` on `runs-status`) + Rate-Limited Pull-on-Refresh (`github_sync.py`, `colab_runner.py`, `server.py`, `index.html`, `monitor.html`, `docs/monitor.html`):**
    - **Split tiny `metrics.jsonl` (`~50 KB`) from heavy `.pt` checkpoints (`45 MB`):** Ship `metrics.jsonl` alongside `status.json` on the existing non-blocking background `runs-status` heartbeat every **`30–60s`** (`< 0.5s` on a spare CPU core, **0% GPU slowdown**). Heavy `.pt` checkpoints remain on `runs-sync` every ~`10 min`.
    - **Faster Mac background poll (`20–30s`):** Poll lightweight `runs-status` (`status.json` + `metrics.jsonl`) every `20–30s` (SHA-gating both `runs-status` and `runs-sync` so idle periods do almost zero work).
    - **Rate-limited Pull-on-Refresh (`GET /api/status?fresh=1`):** Tapping **Refresh** on Phone (`monitor.html`) or Mac (`index.html`) passes `?fresh=1`, triggering an immediate read-only `runs-status` pull if the last check was `>= 15s` ago (strictly rate-limited & read-only, zero LAN security compromise).
    - **GitHub Pages cellular monitor (`docs/monitor.html`):** Read `metrics.jsonl` from `runs-status` directly (falling back to `runs-sync`) so cellular charts also refresh every ~`30–60s`.

## 2. Verification & Next Steps
- [ ] Review live v3 1-hour L4 session results (~`4:30 PM CST`), including full `r`/`rep`/`ppo`/`eval_dt_s` breakdown and `runs-sync` learning curves.
- [x] Implement `save latest.pt on KeyboardInterrupt`, `channels_last` CNN, `Adam(fused=True)`, TF32/cuDNN benchmark, segment-fused `reset_envs` GRU path, and `ppo_epochs=1` on L4/A100 (`2` on T4).
- [x] Implement `collect_cpu_stats()` (`cpu_util_pct`, `cpu_load_1m`, `cpu_cores`) in `telemetry.py` + log in `metrics.jsonl` & `runs-status/status.json` + add **CPU card** and **CPU % chart** across `index.html`, `monitor.html`, and `docs/monitor.html`.
- [x] Fix backwards-looping charts (Item 12): stamp `run_id` in `ppo.py`, plot system charts chronologically with dashed session dividers, deduplicate/sort learning charts by `update`, add `moveTo` anti-backtrack guard & X-axis labels across all 3 dashboards.
- [x] Add fast live chart updates (Item 13): include `metrics.jsonl` on `runs-status` (30s non-blocking heartbeat), SHA-gate Mac `25s` polling, add rate-limited `GET /api/status?fresh=1` pull-on-refresh (`>= 15s` cooldown), and read `runs-status/metrics.jsonl` on `docs/monitor.html`.
- [x] Add unit tests (`tests/test_v4_speed_and_charts.py`) verifying segment-fused GRU, `channels_last` parity, `KeyboardInterrupt` checkpoint save, `collect_cpu_stats()`, `runs-status` `metrics.jsonl` stream, `?fresh=1` rate-limit, and chart helpers.
- [ ] Benchmark `ppo_epochs=1 vs 2` + `channels_last` on L4 and compare real `M frames / CU`.
