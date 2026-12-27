# Phase 8 Plan (v5) — Learning-First Overhaul, Procgen Fidelity, Parity & Dashboard UX

> **Status:** **Implemented & verified locally** — all **P0**, **P1**, and **P2** stages (plus all findings from [CLAUDE_SECOND_OPINION.md](./CLAUDE_SECOND_OPINION.md)) complete, `checkpoints/v4_baseline_upd456.pt` archived, all checklist items verified. Ready to push & launch a fresh Colab L4 run.
> **Target packages:** `src/alttco_zs/train/` (`ppo.py`, `curriculum.py`, `telemetry.py`, new `plr.py`), `src/alttco_zs/procgen/` (`generator.py`, `archetypes.py`, `freeform.py`, `chunk.py`, `verifier.py`, new `oracle.py`), `src/alttco_zs/sim/` (`env_batch.py`, `level_batch.py`), `src/alttco_zs/eval/` (`sim_eval.py`, `godot_eval.py`), `src/alttco_zs/model/network.py`, `src/alttco_zs/colab_runner.py`, `src/alttco_zs/dashboard/` (`server.py`, `static/index.html`, `static/monitor.html`), `docs/monitor.html`, `tests/`
> **Master plan:** [../PLAN.md](../PLAN.md)
> **Independent audit:** [./CLAUDE_SECOND_OPINION.md](./CLAUDE_SECOND_OPINION.md)

---

## 1. Goal, Measured v4 Baseline & Audit Reconciliation

### Goal
Fix the learning, curriculum, horizon, procgen-distribution, and evaluation bottlenecks identified in [CLAUDE_SECOND_OPINION.md](./CLAUDE_SECOND_OPINION.md) so the zero-shot policy learns full *ALTTCO* mechanics (freezers, clouds, water, springs, fireplaces, narrow ledges, and fall aversion) and progresses toward reliable unseen and official-tower completion — while preserving all non-conflicting v5 UX, telemetry, and throughput improvements.

### Measured v4 Baseline (`upd 201 → 456`, `161.1M` cumulative physics frames)
- **Steady throughput:** `44,373 phys FPS` (`r = 2.90s | rep = 0.80s | ppo = 8.11s`, `CPU avg = 28.3%`, `VRAM peak = 15.43 / 22.03 GB`, `RAM = 5.58 / 52.96 GB`). One PPO epoch of `262,144` `33×33` IMPALA `(32, 64, 64)` forward+backward passes moves `~2.0 TB` (`~6.7s` theoretical floor at L4's `300 GB/s` bandwidth → already `~80–85%` saturated).
- **Learning state at `upd 456`:**
  - Frontier stuck at **Tier 1** for the entire run (`curriculum_advanced` never true; requires 80% win rate).
  - `train_win_rates['1'] = 20.0%`; Val T1 `30.0%` (`3/10` towers), Val T2–T4 `0%` (mean progress `T1 = 59.1%` peak `62.1%`, `T2 = 25.3%`, `T3 = 11.6%`, `T4 = 7.0%`).
  - **Special tiles seen in training:** **`0`** (measured T1 towers contain zero water, cloud, freezer, spring, or fireplace tiles).
  - **Total CUDA PPO optimizer steps:** `~5.3k` (`331` updates × `16` minibatches × `1` epoch).
  - **Entropy floor hit on T1:** `ent_coef = 0.00588` at `upd 456` because resume metadata pinned `ent_anneal_updates = 500`.
- **Official tower:**
  - In-sim PB (`180s` greedy, `25s` stall exit): `9.54%` (noisy `1.43% ↔ 9.54%` swings across evals; jump-spamming habit holding jump most of the time).
  - Verified Real-Godot Frame-0 PB (`90s`, no stall exit): `7.11%` (`26.32 tiles`, `best_y = -213.57`), up 5× from `1.44% / 5.32 tiles`.
- **Verified sim-to-Godot parity (open-loop replay of the recorded Godot action tape in `ALTTCOBatchEnv`):**
  - Reached **`best_y = -213.50` vs. Godot `-213.57`** (**`0.07 px`** difference, `100%` frozen-flag agreement across the climb). Sim parity is **not** the blocker right now; the headline `9.54% vs. 7.11%` gap came from comparing a `180s` sim run against a `90s` Godot run.

### Conflict Resolution Table (Original v5 vs. Claude Audit → Locked v5 Decision)

| Area | Original v5 Draft | Claude Audit Finding | Locked v5 Decision |
|---|---|---|---|
| **Weights / run continuity** | Resume from `upd 456` | Current weights are a T1 jump-spammer with annealed entropy (`P0.7`) | **Archive `latest.pt` → `v4_baseline_upd456.pt` and start a fresh v5 run** |
| **Episode & val horizons** | Align val to hard-coded `{1: 450, 2: 800, 3: 1300, 4: 2200}` | `450` steps on ~50-tile T1 + 5 s frozen slide demands ~5 tiles/s; `0.55×` stagger floor cuts it to ~8 s (`C1`, `C2`) | **Replace both train and val limits with a unified height-proportional formula** (`~30 steps/tile × climb_tiles + freeze_allowance`); remove the `0.55×` stagger floor |
| **Curriculum & speed ramp** | Keep 80% T1 hard gate & T4-gated speed ramp | Gate starves agent of all special tiles; speed ramp unreachable (`C3`, `C5`, `§4.1`) | **Mid-tower starts on full-mechanic towers (80–90%) + bottom-to-top endurance (10–20%)**, then **PLR regret replay**; per-tier/regime speed curriculum driven by **oracle par times** |
| **PPO minibatching** | Keep `16` minibatches (`16384` frames/mb) | Only `16` Adam steps/update; CNN FLOPs don't depend on mb count (`P1`) | **`48–64` minibatches (`~4,096–5,460` frames/mb) at `ppo_epochs = 1` with KL early-stopping** (`3–4×` more Adam steps/update at similar wall-clock) |
| **Official eval & model selection** | 1 greedy rollout (`180s` + `25s` stall exit); pick `best_official_sim.pt` | High variance + winner's-curse test-set selection; mismatched sim/Godot horizons (`E1`, `E2`, `E3`, `§4.3`) | **Batched `K = 16–32` rollouts (`1` greedy + `K-1` stochastic)**, unified sim/Godot horizon with **no `25s` stall exit** on official, split cadence (official every `40`, full val every `80`), **select models strictly on Val** |
| **Work sequencing** | Dashboard UX & compile fusion first | Learning-per-sample fixes have far higher leverage than +15–25% FPS or UI (`§4.3`, P2.5) | **Strict order: `P0` → `P1` → `P2`** (auto-scaled `procgen_workers` lands cheaply in `P0`; countdown, GPU card, and encoder/compile speedups stay intact in `P2`) |

> **Standing Mechanics Invariant (`S3`):** `ALTTCO/scripts/player.gd` has **no wall-jump** — only frozen-slide wall bounces. Never design curricula, archetypes, or verifiers around wall-jumps.

---

## 2. Stage P0 — Pre-GPU Blocking Fixes (Do Before Next Colab L4 Run)

Mandatory learning, optimizer, observability, and eval fixes (~1–2 days local dev, zero GPU cost).

### `5.P0.1` — Height-Proportional Train & Val Horizons (`C1`, `C2`)
- **Files:** `src/alttco_zs/train/ppo.py` (`_sample_episode_max_steps`, `_initial_staggered_max_steps`), `src/alttco_zs/eval/sim_eval.py` (`eval_val_suite`, `eval_combined_sim`).
- Add a shared helper `compute_horizon_steps(climb_tiles, steps_per_tile=30.0, freeze_allowance_steps=150, freeze_period_steps=600, mult=1.0)` (~`2×` the official eval pace plus 1 freeze-cycle allowance per `20s`).
- Use this exact formula identically in both training and validation (`eval_val_suite` and `eval_combined_sim`) — replacing both `_max_steps_for_tier`'s tight `{1: 450}` and `eval_val_suite`'s tighter `{1: 300, 2: 500, 3: 800, 4: 1200}`.
- Remove the `0.55×` floor from `_initial_staggered_max_steps`; stagger gently (e.g., `[0.85, 1.15]` or `[1.0, 1.30]`, quantized to `timeout_stagger_buckets`) so no initial episode is unfairly killed before clearing its tower.

### `5.P0.2` — Mid-Tower Starts on Full-Mechanic Towers (`C3`, `§4.1`)
- **Files:** `src/alttco_zs/train/curriculum.py`, `src/alttco_zs/procgen/chunk.py`, `src/alttco_zs/sim/level_batch.py`, `src/alttco_zs/sim/env_batch.py`, `src/alttco_zs/train/ppo.py`.
- Because observations are translation-invariant (no global `(x, y)`), spawning on a verified standing cell at a random `chunk_ys` row of a tall tower is indistinguishable from a fresh start and guarantees full mechanic exposure from update 1.
- **Training mix:**
  - **`80–90%` mid-tower segments:** generate T3/T4-style full-mechanic towers, spawn at a random `chunk_ys` row on a verified standing cell, set a sub-goal `2–4` chunks higher, and budget via `compute_horizon_steps`.
  - **`10–20%` full-tower endurance runs:** spawn at the true bottom with full height-proportional budgets to train endurance and fall recovery.
- Retain a clean non-gated multi-tier sampling fallback in `CurriculumController.sample_tier()` (never hard-gate Tier 2–4 behind an 80% Tier 1 wall).

### `5.P0.3` — `48–64` Minibatches + KL Early-Stopping & LR Check (`P1`, `P3`)
- **Files:** `src/alttco_zs/colab_runner.py` (`select_cuda_hparams`), `src/alttco_zs/train/ppo.py`.
- At `B = 4096, T = 64` (`262,144` decision frames/update), reduce L4 `max_frames_per_mb` from `16384` → `4096–5460` (`48–64` minibatches, `ppo_epochs = 1`), yielding **`3–4×` more Adam steps per update** at roughly the same `t_ppo` (CNN FLOPs per epoch are independent of minibatch count).
- Add `target_kl: float = 0.015` (configurable `0.01–0.02`) early-stopping inside the PPO minibatch loop.
- Keep `lr = 3e-4` initially; only retune after observing live `approx_kl`, `clipfrac`, and `grad_norm` (`P3`).

### `5.P0.4` — Full PPO Diagnostics, Uncontaminated Raw Return & Fall/Action Metrics (`P2`, `R4`, `R2`)
- **Files:** `src/alttco_zs/train/ppo.py`.
- **Fix `R4` (bootstrap contamination):** accumulate `ep_raw_return` **before** adding `cfg.gamma * v_boot` into `rew[t_ids]` for GAE bootstrapping so reported returns never mix real reward with critic estimates on truncated episodes.
- Log every update in `metrics.jsonl`:
  - **Optimizer health:** `approx_kl`, `clipfrac`, `explained_variance`, `grad_norm`.
  - **Value/return scale:** `value_mean`, `value_std`, `return_mean`, `return_std`, `ep_raw_return_mean` (plus separate bootstrapped `ep_return_mean` if kept for continuity).
  - **Behavior & failure:** per-tier `ep_len_mean`, per-tier `fall_rate` (fraction of episodes/steps dropping ≥ threshold tiles below `best_y`).
  - **Action diversity (`R2`):** `jump_hold_frac`, `action_entropy`, and active per-action usage counts to detect jump-spamming early.

### `5.P0.5` — Entropy Schedule Persistence Fix (`C4`)
- **Files:** `src/alttco_zs/train/ppo.py`.
- Stop letting `meta.get("ent_anneal_updates", ...)` silently pin a short `500`-update schedule across resumed runs.
- Hold `ent_coef ≈ 0.01` until curriculum mastery exceeds T2-equivalent (or anneal based on curriculum progress / global physics frames), always overridable from `TrainConfig`.

### `5.P0.6` — Multi-Seed Official Eval, Val-Only Selection, Unified Horizons & Split Cadence (`E1`, `E2`, `E3`, `§4.3`)
- **Files:** `src/alttco_zs/eval/sim_eval.py`, `src/alttco_zs/eval/godot_eval.py`, `src/alttco_zs/train/ppo.py`, `src/alttco_zs/colab_runner.py`.
- **Multi-seed official eval (`E1`):** run a single batched `K = 16–32` rollout (`1` greedy + `K-1` stochastic) on `official_level.npz`; report `median`, `mean`, and `best` progress %, `P(reach 50/100/200 tiles)`, and completion-time distribution (`median`, `mean`, `min`).
- **Val-only checkpoint selection (`E2`):** promote `best_val.pt` strictly on validation suite performance. **Hard rule:** never use the held-out official tower PB for model selection or to justify hyperparameter changes (log official numbers purely for reporting and Godot parity checks).
- **Unified horizons (`E3`):** use the exact same official eval duration in both `sim_eval.py` and `godot_eval.py` (e.g., `180s` or `120s`), with **no `25s` stall early-exit** (`stall_patience_s = 0` on official eval).
- **Split eval cadence (`§4.3`, old v5 `5.4`):** cut the `31–37s / 20 updates` (`~13%` wall-clock) eval overhead by running fast batched multi-seed official eval every **`40` updates** and full val suite every **`80` updates**.

### `5.P0.7` — Disjoint `SeedSequence` Hygiene (`G4`)
- **Files:** `src/alttco_zs/procgen/generator.py`, `src/alttco_zs/train/ppo.py` (`AsyncTowerProducer`, `_generate_initial_tower_pool`).
- Replace arithmetic seed progressions (`_seed_counter += 17`, `seed + 101 * upd + ...`) with `np.random.SeedSequence` + disjoint domain salts (`"train"`, `"val"`, `"ood_val"`, `"eval"`) so training can never collide with frozen `val_suite.npz` (`seed = 999991`).

### `5.P0.8` — Archive v4 Baseline & Start Fresh v5 Run (`P0.7`)
- Copy `checkpoints/latest.pt` → `checkpoints/v4_baseline_upd456.pt` to preserve the v4 reference.
- Launch v5 from random weights on the new curriculum, horizon, entropy, and minibatching configuration rather than fighting the T1 jump-spamming prior.

### `5.P0.9` — Auto-Scaled Procgen Workers (non-conflicting old v5 `5.2`)
- **File:** `src/alttco_zs/colab_runner.py`.
- Auto-scale `procgen_workers = min(8, max(4, (os.cpu_count() or 4) // 2))` (`6` workers on 12-core Colab L4) so `t_replace_s` stays near `0.00s` even with shorter mid-tower resets.

---

## 3. Stage P1 — Procgen Grammar, Oracle, Shaping, PLR & Parity (First 3–6 L4-Hours)

### `5.P1.1` — Procgen Grammar Upgrade & Official Aggregate Densities (`G1`, `§4.2`, `R2`)
- **Files:** `src/alttco_zs/procgen/archetypes.py`, `src/alttco_zs/procgen/freeform.py`, `src/alttco_zs/procgen/generator.py`, `src/alttco_zs/procgen/chunk.py`.
- Close the measured special-tile gap (per 100 rows):

| Tile | Official | v4 Procgen T4 | Gap |
|---|---:|---:|---|
| `freezer` | **`43.6`** | `5.5` | **8× too few** |
| `cloud` | `34.6` | `27.1` | Slight deficit |
| `water` | `24.2` | `16.5` | Deficit |
| `fireplace` | `3.6` | `0.9` | **4× too few** |
| `spring` | `2.7` | `1.1` | 2.5× too few |

- Add explicit official-style primitives:
  1. **Freezer strips on top of platforms** forcing planned frozen slides off edges.
  2. **Sparse floating micro-ledges (`2–5` tiles wide)** at near-limit `4–5`-tile vertical spacing, plus **low-ceiling micro-ledges** requiring controlled short-hops (`R2`).
  3. **Wide horizontal blocks to path around.**
  4. **Fireplace safe rooms** preceding cloud/water sequences.
- Explicitly document the data-hygiene rule: **only aggregate statistics** (tile densities per 100 rows, ledge-width & vertical-gap histograms, playable width) are referenced from `level.tscn` — never layouts.
- Add **playable width & layout randomization** (`56–72` tiles, asymmetric walls padded into the fixed tensor width) so the agent cannot memorize wall distances.

### `5.P1.2` — Sim-Based Oracle Verifier & Par Times (`G2`)
- **New file:** `src/alttco_zs/procgen/oracle.py`.
- Implement a batched beam/BFS oracle in `ALTTCOBatchEnv` over macro-actions (`hold-dir × jump-hold-duration ∈ {0, 2, 4, 6, 9, 12}` frames).
- Use the oracle to:
  - Audit heuristic `verify_chunk` false-positive rate across `~1,000` sampled chunks (accounting for the 4 px player width, near-limit 40/45 px hops, and the 5 s global freeze slide).
  - Record a **par time** per tower/segment to drive principled timeouts (`C1`) and speedrun bonuses (`§4.5`).

### `5.P1.3` — Fall-Aversion Shaping, Higher `γ` & Value Normalization (`R1`, `R2`, `R3`)
- **Files:** `src/alttco_zs/train/ppo.py`, `src/alttco_zs/model/network.py`.
- **Potential-based height shaping (`R1`):** add policy-invariant `F = γ·Φ(s') − Φ(s)` with `Φ(s) = (-y / TILE_SIZE) * c_pot` so falls incur immediate cost and re-climbs repay it; keep high-water progress as a novelty bonus.
- **Longer horizon (`R1`):** raise `γ` to `0.997–0.999` on towers taller than `80` tiles (or add a dedicated long-horizon value head).
- **Return normalization / PopArt (`R3`):** add running return normalization or a PopArt value head so critic loss remains stable across `40 → 370`-tile return scales (`~7×` growth).
- **Jump-spamming check (`R2`):** compare greedy vs. stochastic eval rollouts; add a mild action-diversity diagnostic/auxiliary term only if jump-holding persists after introducing low-ceiling micro-ledges.

### `5.P1.4` — Prioritized Level Replay (`PLR` / ACCEL-Style UED, `§4.1`)
- **New file:** `src/alttco_zs/train/plr.py` (integrated into `src/alttco_zs/train/ppo.py`).
- Maintain a bounded buffer of `(tower, start_chunk)` tasks scored by positive value loss / GAE regret.
- Sample `~50%` of episodes from the high-regret replay buffer and `~50%` freshly generated, replacing the brittle 80% gate with adaptive difficulty.

### `5.P1.5` — Expanded & OOD Val Suite + Per-Chunk Archetype Metrics (`E4`, `G3`)
- **Files:** `src/alttco_zs/procgen/generator.py`, `src/alttco_zs/eval/sim_eval.py`, `data/val_suite.npz`, new `data/val_ood.npz`.
- Expand `data/val_suite.npz` from `10` → **`32–64` towers per tier** (generated with the `"val"` `SeedSequence` salt).
- Create `data/val_ood.npz` with held-out parameter ranges (wider/narrower ledges, denser freezer strips, longer sections) plus a small set of **human-designed (not human-played)** official-style test towers.
- Fix `G3` in `sim_eval.py`: replace whole-tower `archetype_win_rates` with **per-chunk crossing rate per archetype** using `chunk_ys`.

### `5.P1.6` — Sim-to-Godot Parity Probes & Open-Loop Replay Regression (`S1`, `S2`, `E5`)
- **Files:** `src/alttco_zs/eval/godot_eval.py`, `src/alttco_zs/sim/env_batch.py`, `tests/test_godot_parity.py`.
- **`E5` (full trajectory & replay test):** save the full Frame-0 trajectory in `godot_eval.py` (not just `traj[-400:]`). Add a regression test replaying a recorded Godot eval action tape open-loop through `ALTTCOBatchEnv` asserting `|sim_best_y - godot_best_y| <= 1.0 px` up to the first fall.
- **`S1` (unconditional upward ejection probe):** test jumping into a poofed 1-tile cloud ceiling as it reforms (and water freezing around the player) against real Godot. If Godot depenetrates downward or sideways, update `_move_and_slide` ejection so no non-transferable "ceiling elevator" exploit can be learned.
- **`S2` (capsule vs. AABB corner landings):** tighten parity tests for near-limit 5-tile hops onto 2-wide ledges where Godot's `2 px` rounded capsule end caps differ from a `4×12` AABB.

---

## 4. Stage P2 — Architecture, Speedups, Speedrun Curriculum & Dashboard UX

### `5.P2.1` — Auxiliary GRU Heads & Wide Low-Res Second View (`§4.4`)
- **Files:** `src/alttco_zs/model/network.py`, `src/alttco_zs/train/ppo.py`, `src/alttco_zs/sim/env_batch.py`.
- Cheap auxiliary heads off the GRU hidden state:
  - Next-step `(Δx, Δy, on_floor)` dynamics prediction.
  - *Time-to-freeze-landing* / "on floor when frozen in `k` steps".
  - Distributional return-to-go in tiles.
- Optional **2×-downsampled `65×65` solid-only second view** for planning around wide horizontal blocks exceeding the `±16`-tile local window while staying 100% pure sight-reading.

### `5.P2.2` — Encoder & Kernel Speedups (`§4.3`, non-conflicting old v5 `5.4`)
- **Files:** `src/alttco_zs/model/network.py`, `src/alttco_zs/train/ppo.py`.
- Because v5 starts fresh (no weight-preservation constraint), benchmark:
  - **Stride-2 first conv** (replacing conv + `3×3` maxpool at `33×33`).
  - Smaller **`cnn_widths = (16, 32, 32)`** (~2.5× less VRAM activation traffic → `~75k–85k` phys FPS on L4).
  - **Compiled ResBlock fusion / full PPO step compile** in `evaluate_sequences()` (targeting `ppo: 8.1s → ~6.2s` if staying on `(32, 64, 64)`).

### `5.P2.3` — Principled Speedrun Curriculum & Deferred 60 Hz Fine-Tune (`C5`, `§4.5`)
- Trigger **only after completion is reliable** (never behind an unreachable T4-only gate):
  - Shrink per-tier/regime timeout budgets relative to **oracle par time** (`G2`).
  - Ramp per-step time cost smoothly and compute par-relative summit bonuses from oracle par (replacing `0.45 * ep_max_steps`).
  - Measure official speedrun progress as the **completion-time distribution over `K` seeded stochastic rollouts** (never a single lucky greedy run).
- Remain at **30 Hz (`frame_skip = 2`)** until official completion is reliable; defer `60 Hz` fine-tuning to the final 5–10% polish.

### `5.P2.4` — Dashboard UX, GPU Telemetry & Audit Diagnostics UI (non-conflicting old v5 `5.1`, `5.3`)
- **Live Session Time-Left Countdown & Progress Bar (`5.1`):**
  - `server.py::_compute_process_status()`: compute `remaining_s = max(0.0, expected_end_ts - now)` and `elapsed_s = max(0.0, now - started_ts)` when `state != "idle"` (else `None`).
  - `index.html`, `monitor.html`, `docs/monitor.html`: tick smoothly every **1s** client-side (`~33m 12s left · ends 4:56 PM`) with a thin subtle **session progress bar** inside the Process Status banner (`docs/monitor.html` computes directly from `runs-status/status.json`). Hide cleanly when `state == "idle"`.
- **GPU Utilization %, Power & Temperature Telemetry (`5.3`):**
  - `telemetry.py` + `ppo.py`: log `gpu_util_pct` (`0–100%`), `gpu_power_w`, and `gpu_temp_c` in every `metrics.jsonl` row and `runs-status/status.json` heartbeat via `torch.cuda.utilization(idx)` or cached `nvidia-smi` (`< 2 ms`/update, zero extra pip deps).
  - All 3 dashboards: add **GPU Utilization** metric card (`92% · 68W · 61°C`) and dual **GPU Util % (cyan) + CPU Util % (gold)** Utilization chart (`0–100%`).
- **Surface new v5 diagnostics:** display `approx_kl`, `clipfrac`, `explained_variance`, `ep_raw_return_mean`, per-chunk archetype crossing rates, and multi-seed official metrics (`median / mean / best` + `P(50/100/200 tiles)`).

---

## 5. Verification Plan

1. **`tests/test_v5_p0_learning.py`:**
   - `compute_horizon_steps` matches identically between train and val; initial stagger removes the `0.55×` floor.
   - Mid-tower starts spawn on verified standing cells with full-mechanic tiles present from update 1, plus `10–20%` bottom-to-top endurance mix.
   - `48–64` minibatches + `target_kl` early-stopping fire cleanly; `ep_raw_return_mean` excludes `gamma * v_boot`; PPO diagnostics (`approx_kl`, `clipfrac`, `explained_variance`, `grad_norm`, `fall_rate`, `jump_hold_frac`) emit finite values.
   - Entropy schedule does not get stuck at a stale resume `ent_anneal_updates` value.
   - `SeedSequence` train/val/ood_val/eval streams are disjoint.
   - Multi-seed batched official eval reports `median`/`mean`/`best` + height milestones with no `25s` stall exit; `best_val.pt` selection ignores official metrics.
2. **`tests/test_v5_p1_procgen_and_parity.py`:**
   - Upgraded procgen hits target freezer-strip/micro-ledge/fireplace densities and `56–72` width randomization without leaking `level.tscn` layouts.
   - Sim oracle (`oracle.py`) solves valid chunks, flags false positives, and records positive finite par times.
   - Potential shaping matches `γ·Φ(s') − Φ(s)`; return norm / PopArt keeps critic targets bounded.
   - PLR replay buffer prioritizes higher-regret tasks and enforces ~50/50 replay/fresh sampling.
   - Per-chunk archetype metrics score individual chunks via `chunk_ys` instead of whole towers.
   - Parity probes **`S1`** (cloud reform / water freeze ejection) and **`S2`** (capsule corner landing) pass; **`E5`** open-loop Godot tape replay matches `best_y` within `<= 1.0 px` up to the first fall.
3. **`tests/test_v5_ux.py`:**
   - `/api/status` exposes `remaining_s` and `elapsed_s` during active timed heartbeats (`None` when `idle`/stale).
   - All 3 dashboard HTML files include the countdown, session progress bar, and GPU Utilization card/chart.
   - Auto `procgen_workers` helper stays within `[4, 8]` on 12-core L4 (`>= 2` on smaller VMs).
4. **Full regression suite:** `uv run pytest -v` keeps all 53+ existing tests green.

---

## 6. Ordered Implementation Checklist

- [x] Reviewed final v4 1-hour L4 session results (`upd 456`, `161.1M` frames, `44.4k phys FPS`, `7.11%` Godot PB) & reconciled with [CLAUDE_SECOND_OPINION.md](./CLAUDE_SECOND_OPINION.md).

### P0 — Pre-GPU Blocking Fixes
- [x] `5.P0.1` Unified height-proportional horizons (`C1`, `C2`) in `train/ppo.py` & `eval/sim_eval.py`; remove `0.55×` initial stagger floor.
- [x] `5.P0.2` Mid-tower starts on full-mechanic towers (`80–90%`) + endurance runs (`10–20%`) (`C3`, `§4.1`).
- [x] `5.P0.3` `48–64` minibatches (`max_frames_per_mb = 4096–5460`, `ppo_epochs = 1`) + `target_kl` early-stopping (`P1`, `P3`).
- [x] `5.P0.4` Full PPO diagnostics, uncontaminated `ep_raw_return`, `fall_rate`, and action-diversity metrics (`P2`, `R4`, `R2`).
- [x] `5.P0.5` Fix entropy-schedule persistence across resumes (`C4`).
- [x] `5.P0.6` Multi-seed batched official eval (`K = 16–32`), unified sim/Godot horizons (no `25s` stall exit), Val-only model selection, and split eval cadence (`40`/`80`) (`E1`, `E2`, `E3`, `§4.3`).
- [x] `5.P0.7` Disjoint `np.random.SeedSequence` salts (`train`/`val`/`ood_val`/`eval`) (`G4`).
- [x] `5.P0.8` Archive `checkpoints/latest.pt` → `checkpoints/v4_baseline_upd456.pt` and start fresh v5 run (`P0.7`).
- [x] `5.P0.9` Auto-scale `procgen_workers` (`6` on 12-core L4) in `colab_runner.py` (old v5 `5.2`).
- [x] Add `tests/test_v5_p0_learning.py` and verify full pytest suite before launching the next Colab L4 run.

### P1 — Generalization, Procgen Grammar, Shaping, PLR & Parity
- [x] `5.P1.1` Procgen grammar upgrade (freezer strips, micro-ledges, low ceilings, block-arounds, fireplace safe rooms, official aggregate densities, `56–72` width randomization) (`G1`, `§4.2`, `R2`).
- [x] `5.P1.2` Sim-based oracle verifier & par times (`src/alttco_zs/procgen/oracle.py`) (`G2`).
- [x] `5.P1.3` Potential-based height shaping, higher `γ` (`0.997–0.999` on tall towers), and return normalization / PopArt (`R1`, `R2`, `R3`).
- [x] `5.P1.4` PLR / regret-prioritized replay buffer (`src/alttco_zs/train/plr.py`) (`§4.1`).
- [x] `5.P1.5` Expand `data/val_suite.npz` (`32–64`/tier), add `data/val_ood.npz`, and switch to per-chunk archetype crossing metrics (`E4`, `G3`).
- [x] `5.P1.6` Save full Frame-0 Godot trajectories, add `E5` open-loop replay test, and run `S1`/`S2` parity probes (`S1`, `S2`, `S3`, `E5`).
- [x] Add `tests/test_v5_p1_procgen_and_parity.py` and re-run full pytest suite.

### P2 — Architecture, Speedups, Speedrun & Dashboard UX
- [x] `5.P2.1` Auxiliary GRU heads (dynamics, freeze-landing, return-to-go) and optional `65×65` low-res solid-only second view (`§4.4`).
- [x] `5.P2.2` Benchmark stride-2 stem / `cnn_widths = (16, 32, 32)` and compiled ResBlock fusion in `evaluate_sequences()` (`§4.3`, old v5 `5.4`).
- [x] `5.P2.3` Oracle-par speedrun curriculum (shrinking budgets, per-step cost, par-relative bonus) & deferred `60 Hz` fine-tune (`C5`, `§4.5`).
- [x] `5.P2.4` Live session countdown + progress bar (`5.1`), GPU Util/Power/Temp telemetry card & chart (`5.3`), and new diagnostics UI across `index.html`, `monitor.html`, `docs/monitor.html`.
- [x] Add `tests/test_v5_ux.py` and verify full pytest suite.
