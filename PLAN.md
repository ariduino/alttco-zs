# ALTTCO Zero-Shot Level-Beater AI — Master Plan

> **Status:** **v5 implemented & verified locally** (`P0` + `P1` + `P2` + all [Claude audit](plans/CLAUDE_SECOND_OPINION.md) fixes complete; `76/76` pytest passing; `checkpoints/v4_baseline_upd456.pt` archived) — ready to push & launch a fresh Colab L4 run.
> **Project root:** `/Users/ari/Documents/Team Diode/TAS/ALTTCO zero-shot/`

## 1. Goal

Build a **100% pure from-scratch, Frame-0 zero-shot sight-reading AI** for *ALTTCO* that learns general platforming and puzzle-solving mechanics exclusively on procedurally generated towers with matching Godot physics and puzzle style — and then beats **brand-new unseen towers** (including the strictly held-out official `ALTTCO/scenes/level.tscn`) from **Frame 0** with zero retraining and no save-state restores, getting **faster and faster** as its general understanding improves.

A secondary showcase goal is an **Infinite Tower Live Demo**: streaming freshly generated chunks endlessly upward while the trained CNN+GRU policy climbs live with HUD telemetry.

---

## 2. Standing Rules & Isolation Guarantees

1. **`ALTTCO/` is strictly read-only.**
   - All scripts and evaluations reference the game via a configurable environment variable `ALTTCO_GAME_DIR`, defaulting locally to `../ALTTCO TAS/ALTTCO`.
   - Zero edits, temp files, or overlays are ever written inside `ALTTCO/`.
2. **100% pure from-scratch AI.**
   - Never train on human gameplay recordings or replays.
   - Never train on the official tower (`ALTTCO/scenes/level.tscn`). It is strictly held out as an out-of-distribution Frame-0 benchmark.
3. **Complete isolation from specialist TAS (`ALTTCO TAS/`).**
   - This project lives entirely under `/Users/ari/Documents/Team Diode/TAS/ALTTCO zero-shot/` (separate Git repository from `ALTTCO TAS`).
   - Note: No zero-shot code or artifacts were previously created inside `ALTTCO TAS/`, so nothing needed to be moved out of that folder.
   - Never touch, stop, or interfere with the running specialist TAS v12 training job (`train_ebeb8b`) or the specialist Dashboard on **port `8000`**.
   - The zero-shot monitoring dashboard runs independently on **port `8001`**.
4. **No code yet.** Only planning Markdown files and the directory skeleton exist until implementation is explicitly approved.

---

## 3. Directory Structure

All project files live under `/Users/ari/Documents/Team Diode/TAS/ALTTCO zero-shot/`:

```text
ALTTCO zero-shot/
├── PLAN.md                                 # This master plan
├── plans/
│   ├── 01_PHYSICS_SIM_AND_PARITY.md        # Vectorized PyTorch physics sim + Godot parity tests
│   ├── 02_PROCGEN_AND_INFINITE_TOWER.md    # 70/30 hybrid chunk generator + val suite + infinite mode
│   ├── 03_OBS_MODEL_AND_TRAINING.md        # 33x33x9 CNN+GRU obs/model, PPO, reward & curriculum
│   └── 04_COLAB_EVAL_AND_DASHBOARD.md      # GitHub Colab sync, dual eval, port 8001 dashboard & demo
├── src/
│   └── alttco_zs/
│       ├── sim/                            # GPU-vectorized ALTTCO physics clone (MPS + CUDA)
│       ├── procgen/                        # Stackable chunk generator, reachability verifier, infinite stream
│       ├── model/                          # IMPALA-style residual CNN + 256-dim GRU actor-critic
│       ├── train/                          # Recurrent PPO trainer, curriculum controller, reward scheduler
│       ├── eval/                           # Fast in-sim eval + real headless Godot Frame-0 evaluator
│       └── dashboard/                      # Standalone web dashboard (port 8001) + infinite tower viewer
├── tests/                                  # Godot parity tests, procgen solvability tests, obs/model tests
├── notebooks/                              # Self-contained Colab L4/A100 training notebook
├── data/                                   # Exported read-only official_level.npz + frozen val_suite.npz
├── checkpoints/                            # Local / synced model weights (latest.pt, best_official.pt, milestones)
├── runs/                                   # Training logs, metrics.jsonl, local summaries
└── evals/                                  # Verified real-Godot Frame-0 eval reports and optional MP4 replays
```

---

## 4. Locked-In Design Decisions

| Dimension | Decision | Rationale |
|---|---|---|
| **Simulation** | Vectorized PyTorch physics clone (`MPS` on Mac + `CUDA` on Colab) + automated real-Godot parity test suite | Enables 100k+ FPS GPU rollouts on Colab L4/A100 vs. CPU-bound headless Godot; Mac MPS handles rapid prototyping & debugging |
| **Action Space** | 3 binary buttons `{left, right, jump}` → 8 raw combinations (SOCD allowed) | Exact match to ALTTCO controls (no manual freeze button) |
| **Decision Rate** | **30 Hz (`frame_skip = 2` on 60 Hz physics)** (60 Hz fine-tune deferred / out of scope for v1) | 2× faster training and easier GRU credit assignment while staying responsive to `0.1 s` coyote/jump-buffer windows |
| **Observation Purity** | Pure local sight + coarse goal direction unit vector `(dir_x, dir_y)` (or `(0, -1)` in infinite mode) + **NO global `(x, y)`** + **NO BFS GPS at test time** | Forces genuine sight-reading generalization and works seamlessly on endless towers |
| **Spatial Window** | **`33 × 33` tile ego-centric grid (`264 × 264 px`) × `9` semantic/timer channels** | Wide enough to see full puzzle rooms, cloud barriers, springs, and fall zones |
| **Architecture** | Compact **IMPALA-style residual CNN** + proprioception MLP → **256-dim GRU** → actor/critic (~1.5M–3.5M params, ~6–14 MB `.pt`) | Balances spatial reasoning, off-screen memory/freeze-cycle timing, fast GPU throughput, and tiny checkpoint sync size |
| **Procedural Generator** | Unified **stackable vertical chunk** architecture: **70% parametric puzzle archetypes + 30% freeform constructive geometry** with reachability verifier | Matches ALTTCO puzzle style while preserving visual variety; powers both finite training towers and Infinite Tower demo |
| **Curriculum & Objective** | Progressive tower height **`40 → 80 → 160 → 320+` tiles**; **completion-first**, then smooth speed-incentive ramp once unseen Tier 4 win rate ≥ 80% | Stabilizes core skill learning before pushing speedrun times down |
| **Domain Randomization** | Exact Godot-parity physics + subtle training-only jitter (random spawn x-jitter, randomized initial freeze phase, `±1%` speed/gravity noise) | Hardens sim-to-real transfer to real Godot without distorting physics feel |
| **Colab ↔ Mac Sync** | **Public GitHub repo `alttco-zs`** + rolling squashed `runs-sync` branch for `metrics.jsonl` & compact `.pt` checkpoints (never commit `ALTTCO/` assets or tokens) | Clean Drive-free workflow; survives 12h Colab disconnects with automatic resume |
| **Monitoring & Eval** | Dual official eval (**fast in-sim** on Colab/Mac + **authentic real-Godot Frame-0** locally on Mac, auto-triggered on new in-sim official-level Personal Bests + manual "Test Now" button / CLI anytime) + standalone dashboard on **port `8001`** | Tracks true generalization and verified official-tower time progression without touching port `8000` |

---

## 5. Official Level Scale Reference (Read-Only Benchmark — Never Trained On)

Extracted read-only from `ALTTCO/scenes/level.tscn` (via `work/level_info.json`) for generator scaling and parity sanity checks only:

- **Playable width:** `x ∈ [-304.0, 224.0]` (`528 px` = `66` tiles at `8 px/tile`)
- **Spawn:** `(-65.0, -3.0)`
- **Goal (`GameEnd`):** `x ∈ [0.0, 20.0]`, `y ∈ [-2994.0, -2936.0]`, center `(10.0, -2965.0)`
- **Vertical climb:** ~`2,962 px` (~`370` tiles)
- **Bottom bound:** `y = 200.0`
- **Grid extent:** `70 × 413` cells (with padding)
- **Solid terrain tiles:** `2,699`
- **Special tiles (`449` total):**
  - `freezer_block`: `180`
  - `cloud_block`: `143`
  - `water_block`: `100`
  - `fireplace`: `15`
  - `spring`: `11`

---

## 6. Phase Roadmap & Exit Criteria

| Phase | Plan Document | Primary Deliverable | Exit Criteria |
|---|---|---|---|
| **Phase 1** | [plans/01_PHYSICS_SIM_AND_PARITY.md](plans/01_PHYSICS_SIM_AND_PARITY.md) | Vectorized PyTorch ALTTCO physics clone (`MPS` + `CUDA`) + Godot parity harness | All scripted & random input parity tests pass within tolerance against real headless Godot; MPS throughput benchmarked |
| **Phase 2** | [plans/02_PROCGEN_AND_INFINITE_TOWER.md](plans/02_PROCGEN_AND_INFINITE_TOWER.md) | 70/30 chunk generator, solvability verifier, frozen `val_suite.npz`, `official_level.npz`, chunk/infinite inspector | 100% of sampled chunks pass solvability verification; visual inspection confirms ALTTCO-like puzzle style and clean infinite streaming |
| **Phase 3** | [plans/03_OBS_MODEL_AND_TRAINING.md](plans/03_OBS_MODEL_AND_TRAINING.md) | `33×33×9` obs builder, IMPALA-CNN+GRU policy, Recurrent PPO + auto-curriculum + speed ramp | Mac MPS smoke test demonstrates clear Tier 1 (`40`-tile) learning curve and checkpoint resume |
| **Phase 4** | [plans/04_COLAB_EVAL_AND_DASHBOARD.md](plans/04_COLAB_EVAL_AND_DASHBOARD.md) | GitHub sync workflow, Colab L4/A100 notebook, dual official-level evaluator, port `8001` dashboard, Infinite Tower live demo | Colab resumes cleanly from GitHub; Mac pulls checkpoints and runs verified real-Godot Frame-0 official evals; port `8001` dashboard & Infinite Tower demo run cleanly alongside untouched port `8000` |
| **Phase 5 (v2)** | [plans/05_V2_THROUGHPUT_AND_SCALING.md](plans/05_V2_THROUGHPUT_AND_SCALING.md) | Zero-sync GPU chunk rewards, async procgen queue, fused cuDNN GRU fast path, `torch.compile`, `bf16` rollout buffer, combined stall-exiting eval, **plus read-only Mobile Phone Monitor (`0.0.0.0:8001/monitor` + optional GitHub Pages cellular viewer)** | L4 training throughput lifted from `~13k` to `50k–100k+` physics FPS (4×–8× more frames/CU); LAN read-only `403` guard & `/monitor` verified; numerical parity & all tests pass |
| **Phase 6 (v3)** | [plans/06_V3_OBSERVABILITY_AND_STARTUP.md](plans/06_V3_OBSERVABILITY_AND_STARTUP.md) | Zero-sync physics (`127k` rollout FPS!), High-RAM L4 `B=4096` + 4-worker procgen (`rep=0.00s`), RAM & VRAM telemetry, live `runs-status` heartbeat, fast initial startup, `+` refspec fix | Verified live on L4 (`127k` rollout FPS, `14.5k–15.9k` training FPS, `9.0 GB` peak VRAM, `12.8 GB` RAM); `47/47` tests green |
| **Phase 7 (v4)** | [plans/07_V4_PPO_BACKWARD_SPEEDUP.md](plans/07_V4_PPO_BACKWARD_SPEEDUP.md) | Segment-fused cuDNN GRU, `channels_last` CNN, TF32/cuDNN benchmark, fused Adam, `ppo_epochs=1` on L4/A100, `KeyboardInterrupt` checkpoint save, CPU telemetry + chart, 30s `runs-status` `metrics.jsonl` stream, `?fresh=1` refresh, chronological/deduped chart fixes | Verified live on L4 (**`44k–48.3k` training FPS**, **`180k` rollout FPS**, `ppo=7.7–8.1s`, `70%` peak VRAM, first T1 wins `12.5%`, official PB `7.11%`); `53/53` tests green |
| **Phase 8 (v5)** | [plans/08_V5_DASHBOARD_UX_AND_TUNING.md](plans/08_V5_DASHBOARD_UX_AND_TUNING.md) | **P0:** height-proportional train/val horizons, mid-tower starts on full-mechanic towers, `48–64` minibatches + KL early-stop, full PPO/fall/action diagnostics, entropy persistence fix, multi-seed official eval + Val-only selection + split `40/80` cadence, `SeedSequence` hygiene, fresh run, auto-scaled `6` procgen workers. **P1:** procgen grammar (freezer strips, micro-ledges, densities, width rand), sim oracle/par times, potential shaping + `γ` + return norm/PopArt, PLR, expanded/OOD val + per-chunk archetype metrics, `S1`/`S2`/`E5` parity probes. **P2:** aux GRU heads + wide low-res view, encoder/compile speedups, oracle-par speedrun curriculum, countdown + GPU Util/Power/Temp UX | Full mechanic exposure from upd 1; clean PPO diagnostics & Val-only selection; `S1`/`S2`/`E5` parity verified; `rep ≈ 0.00s`; countdown & GPU/CPU charts live across all 3 dashboards; all tests pass |

---

## 7. Resolved Configuration & Readiness

All planning decisions are now finalized:

1. **GitHub remote:** Public repository **`alttco-zs`** using a rolling squashed **`runs-sync`** branch for `metrics.jsonl` and compact `.pt` checkpoints (strictly excluding `ALTTCO/` game files/assets, tokens, and secrets).
2. **Real-Godot eval cadence:** Quietly poll `runs-sync` when the port `8001` dashboard/watcher is running on Mac; **auto-run real headless Godot only on new in-sim official-level Personal Bests**, plus a manual **"Test Now"** button / CLI available anytime.
3. **Decision rate:** Strictly **30 Hz (`frame_skip = 2` on 60 Hz physics)** for v1 (60 Hz fine-tune deferred / out of scope for now).

> **Ready for implementation:** Awaiting explicit go-ahead to begin Phase 1 coding.
