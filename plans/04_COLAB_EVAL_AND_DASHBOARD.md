# Phase 4 Plan — Colab GPU Sync, Dual Official Eval, Dashboard (8001) & Infinite Demo

> **Status:** Planning only — no code written yet.
> **Target packages:** `notebooks/`, `src/alttco_zs/eval/`, `src/alttco_zs/dashboard/`
> **Master plan:** [../PLAN.md](../PLAN.md)

## 1. Objective

Connect Colab GPU training (T4 / L4 / A100) to the local Mac with **GitHub-based checkpoint sync** (no Google Drive required), run **dual zero-shot Frame-0 evaluation** (fast in-sim + authentic real headless Godot), monitor everything on an isolated **Port `8001` dashboard**, and ship the playable **Infinite Tower Live Demo**.

---

## 2. GitHub-First Colab ↔ Mac Workflow (No Google Drive)

### 2.1 Repository Setup
- Initialize a dedicated **public** GitHub repository named **`alttco-zs`** inside `/Users/ari/Documents/Team Diode/TAS/ALTTCO zero-shot/` (completely separate from `ALTTCO TAS`).
- **Public-repo hygiene:** Never commit `ALTTCO/` game files/assets, scripts, audio, tokens, or secrets. Keep `ALTTCO/` strictly read-only locally via `ALTTCO_GAME_DIR`. Note that `data/official_level.npz` stores only derived numeric collision/special-tile grids (no game art, audio, or source scripts).
- **`.gitignore` keeps `main` clean:** Exclude `runs/`, `evals/`, `checkpoints/`, `__pycache__/`, `.venv/`, large MP4s, and temp files from `main`.
- Only source code, plans, `notebooks/colab_train.ipynb`, `data/official_level.npz`, and `data/val_suite.npz` live on `main` (small, clean, reproducible).

### 2.2 Rolling Checkpoint Sync Branch (`runs-sync`)
- Because `IMPALAGRUActorCritic` checkpoints are compact (~`6–14 MB`), Colab pushes artifacts to a dedicated **`runs-sync`** orphan/rolling branch (force-pushed or squashed every sync interval so repo size never balloons over multi-day runs):
  - `latest.pt` — full training state (weights + optimizer + curriculum + step count) for seamless resume across 12h Colab disconnects
  - `best_official_sim.pt` — best checkpoint so far on the in-sim held-out official tower
  - `best_val.pt` — best checkpoint on `data/val_suite.npz`
  - `metrics.jsonl` — append-only learning, curriculum, speed-ramp, and eval log
  - `milestones/` — optional small snapshot archive (weights-only `fp16` ~`3–5 MB`) for plotting speed progression across training history
- **Sync cadence:** Every `10–15` minutes (plus on every new best checkpoint and graceful shutdown).
- **Auth on Colab:** Uses a fine-grained GitHub Personal Access Token stored in **Colab Secrets** (`GH_TOKEN`), scoped strictly to the `alttco-zs` repository (`contents: write`). Never hardcode tokens in notebooks or commit them.

### 2.3 Colab Notebook (`notebooks/colab_train.ipynb`)
- Clones repo, installs minimal dependencies (`torch`, `numpy`, etc.), detects GPU tier (`T4` / `L4` / `A100`) and auto-configures:
  - Parallel env count `B` (`T4`: ~1,024; `L4`: ~2,048; `A100`: ~4,096)
  - Mixed precision (`bf16` on L4/A100, `fp16` or `fp32` on T4)
- Pulls `runs-sync` automatically if present and **resumes from `latest.pt`**.
- Runs training + periodic in-sim evaluations + periodic `runs-sync` pushes cleanly inside a single cell so re-running after a disconnect takes one click.

---

## 3. Dual Zero-Shot Official-Level Evaluation Pipeline

Every evaluation runs strictly **from Frame 0, zero retraining, zero save-states**, with domain randomization **turned OFF**.

### 3.1 Fast In-Sim Official Eval (Colab & Mac)
- Evaluates current checkpoint on `data/official_level.npz` (and `data/val_suite.npz`) inside the PyTorch simulator.
- Runs `deterministic` (`argmax`) rollout plus optional small multi-seed/freeze-jitter check (to catch brittle policies).
- Logs to `metrics.jsonl`:
  - `val_win_rate_tier1..4`, `val_mean_height_pct`
  - `sim_official_progress_pct`, `sim_official_completed`, `sim_official_time_s`, `sim_official_max_y`
- Fast enough to run every few minutes on GPU without slowing training.

### 3.2 Authentic Real-Godot Official Eval (Local Mac)
- Standalone CLI / watcher (`src/alttco_zs/eval/godot_eval.py`) pulls newly synced checkpoints from `runs-sync` and evaluates them inside **real headless Godot** against read-only `ALTTCO_GAME_DIR` (default `../ALTTCO TAS/ALTTCO`).
- **Evaluation cadence:** When the port `8001` dashboard/watcher is running on Mac, it quietly polls `runs-sync` and **automatically runs real headless Godot only when Colab sets a new in-sim official-tower Personal Best** (~5–15 s on 1 CPU core, zero impact on specialist TAS v12) — plus a manual **"Pull & Test in Real Godot"** button / CLI available anytime.
- Never edits `ALTTCO/`; uses an isolated Godot overlay/harness directory outside `ALTTCO/`.
- Verifies true zero-shot physics transfer:
  - Loads checkpoint → queries policy live from Frame 0 using observations constructed from Godot state (exact same `33×33×9` + `18` obs contract, **no global `(x, y)`**, **no BFS**).
  - Records verified `godot_official_progress_pct`, `godot_official_completed`, `godot_official_time_s`, and exact action tape (`evals/<ckpt_tag>/actions.json`).
  - Optional MP4 video rendering of new personal-best zero-shot runs (stored in `evals/`).
- Flags any **sim-to-real divergence** (e.g., if sim clears the tower but real Godot stalls on a specific tile/corner) so we can immediately tighten Phase 1 physics parity or adjust domain randomization.

---

## 4. Isolated Live Dashboard — Port `8001` (`src/alttco_zs/dashboard/`)

- Runs strictly on **`http://localhost:8001`** (never touches specialist TAS Dashboard on **port `8000`**).
- Lightweight FastAPI / standard HTTP server + auto-refreshing HTML/JS frontend reading `runs/metrics.jsonl` and `evals/`.
- **Panels:**
  1. **Training Status & Sync:** Active GPU/device, total frames, FPS, last GitHub `runs-sync` timestamp, decision rate (`30 Hz`).
  2. **Curriculum & Generalization:** Current frontier tier (`1..4`) & tower height (`40 → 320+`), rolling unseen win-rate curves per tier (train-fresh vs. held-out `val_suite.npz`).
  3. **Official Tower Zero-Shot Progression:** Side-by-side **In-Sim vs. Verified Real-Godot** progress % and **Frame-0 completion time (`s`)** over training steps — showing the AI beating the real tower faster and faster as general understanding grows.
  4. **Archetype Breakdown:** Win rate & fall rate across all 8 parametric archetypes + freeform constructive chunks (surfaces weak puzzle skills).
  5. **Action Controls:** **"Pull & Test in Real Godot"** / **"Test Now"** manual trigger (in addition to automatic PB checks), open latest replay, or launch **Infinite Tower Live Demo**.

---

## 5. Infinite Tower Live Demo

- Uses the exact same Phase 2 chunk streamer (`src/alttco_zs/procgen/`) + trained `IMPALAGRUActorCritic` checkpoint running live from Frame 0.
- **Modes:**
  - *Endless Tier 4:* Infinite mix of full-complexity ALTTCO-style rooms.
  - *Escalating Endless:* Smoothly ramps from Tier 1 → Tier 2 → Tier 3 → Tier 4+ and keeps climbing forever.
- **Real-time HUD:**
  - Current altitude (tiles & px), session best altitude, chunks cleared, climb speed (`tiles/s`), freeze timer bar & frozen indicator, current chunk archetype name, and mini sight-window preview (`33×33` CNN input overlay toggle).
- Runs locally on Mac (CPU/MPS — easily real-time `60 FPS+` for 1 agent!) using either Python/Pygame renderer or a web canvas fed from the port `8001` dashboard.

---

## 6. Optional Multi-Day Automation Loop

- Colab runs continuously up to disconnect window (~12h) while pushing `runs-sync` every 10–15 min.
- Local Mac watcher (inside the port `8001` dashboard) quietly polls `runs-sync` and automatically runs real-Godot Frame-0 evaluation whenever a **new in-sim official-tower Personal Best** appears (~5–15 s on 1 CPU core), logging verified results into `evals/` and the port `8001` dashboard.
- Optional scheduled agent check-ins (e.g., every 4–6 hours once runs are live) to inspect learning curves, spot sim-to-real gaps or weak archetypes, and adjust curriculum weights or reward shaping while keeping `30 Hz` training steady.

---

## 7. Deliverables & Exit Gate

- [ ] Dedicated GitHub repo initialized in `/Users/ari/Documents/Team Diode/TAS/ALTTCO zero-shot/` with clean `.gitignore`.
- [ ] `notebooks/colab_train.ipynb` resumes cleanly from `runs-sync` on Colab GPU and pushes `latest.pt` + `metrics.jsonl`.
- [ ] `src/alttco_zs/eval/godot_eval.py` evaluates synced checkpoints from Frame 0 inside real headless Godot without touching `ALTTCO/`.
- [ ] Dashboard on **port `8001`** live and verified completely isolated from **port `8000`**.
- [ ] Infinite Tower Live Demo runs smoothly at 60 FPS on Mac.
