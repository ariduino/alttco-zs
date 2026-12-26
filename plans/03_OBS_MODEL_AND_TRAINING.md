# Phase 3 Plan — Observation Contract, CNN+GRU Model & PPO Training

> **Status:** Planning only — no code written yet.
> **Target packages:** `src/alttco_zs/model/`, `src/alttco_zs/train/`, `tests/test_model.py`
> **Master plan:** [../PLAN.md](../PLAN.md)

## 1. Objective

Design a **pure sight-reading observation contract**, a compact **IMPALA-style CNN + 256-dim GRU** actor-critic, a **Recurrent PPO** training loop, and a **completion-first → speed-ramp curriculum controller** that learns general ALTTCO mastery locally on Mac MPS (smoke test) and scales effortlessly to Colab L4/A100 GPUs.

---

## 2. Pure Sight-Reading Observation Contract

### Strict Anti-Memorization Rules
- **NO** global `(x, y)` coordinates anywhere in observations.
- **NO** BFS pathfinder distances or GPS compass gradients at test time.
- Works identically on finite training towers, the unseen official tower, and the endless Infinite Tower.

### 2.1 Spatial Tensor — `(9, 33, 33)` `float32` (`264 × 264 px`)
Centered on the player's current tile `(floor(x / 8), floor(y / 8))` (`16` tiles in each direction). Out-of-bounds areas left/right/bottom are filled as **solid (`ch0 = 1.0`)** so world walls are visually indistinguishable from tower walls.

| Channel | Name | Range | Meaning |
|---:|---|---|---|
| `0` | `solid` | `{0, 1}` | Solid static terrain & world walls |
| `1` | `water_present` | `{0, 1}` | Static `water_block` location |
| `2` | `water_frozen_timer` | `[0, 1]` | Remaining frozen solid duration (`water_frozen_frames / 240.0`); solid iff `> 0` |
| `3` | `cloud_present` | `{0, 1}` | Static `cloud_block` location |
| `4` | `cloud_state` | `[0, 1]` | `1.0` when solid; during poof/passable ramps `0.0 → 1.0` as reform nears (`1.5 s` poof) |
| `5` | `spring_ready` | `[0, 1]` | `1.0` when ready to launch; ramps `0.0 → 1.0` during `1.0 s` cooldown |
| `6` | `fireplace_zone` | `{0, 1}` | Effective `48×48` warm/thaw area (offset `(0, -19)` px baked into mask) |
| `7` | `freezer` | `{0, 1}` | Active `freezer_block` location |
| `8` | `goal` | `{0, 1}` | Goal / summit rect overlap (visible as player approaches top; all-zero in Infinite Tower) |

### 2.2 Proprioception Vector — `18` `float32` Values
Sub-pixel alignment is critical for ledge jumps and capsule edges without leaking absolute position:

| Index | Feature | Normalization |
|---:|---|---|
| `0` | `frac_x` | `(x % 8.0) / 8.0` (sub-pixel horizontal offset in tile) |
| `1` | `frac_y` | `(y % 8.0) / 8.0` (sub-pixel vertical offset in tile) |
| `2` | `vx` | `vx / 200.0` |
| `3` | `vy` | `vy / 500.0` |
| `4` | `facing_dir` | `-1.0` or `+1.0` |
| `5` | `slide_dir` | `-1.0` or `+1.0` |
| `6` | `on_floor` | `0.0` or `1.0` |
| `7` | `on_wall` | `0.0` or `1.0` |
| `8` | `is_frozen` | `0.0` or `1.0` |
| `9` | `can_release_jump` | `0.0` or `1.0` |
| `10` | `in_fireplace` | `0.0` or `1.0` |
| `11` | `freeze_time_left_norm` | `time_left / 5.0` if frozen else `time_left / 15.0` (`1.0` when timer stopped in fireplace) |
| `12` | `coyote_norm` | `coyote_timer / 0.1` clipped to `[0, 1]` |
| `13` | `jump_buffer_norm` | `jump_buffer_timer / 0.1` clipped to `[0, 1]` |
| `14` | `goal_dir_x` | Unit vector `x` toward goal center (`0.0` in Infinite Tower) |
| `15` | `goal_dir_y` | Unit vector `y` toward goal center (`-1.0` "climb up" in Infinite Tower) |
| `16` | `prev_move_dir` | Previous action horizontal component (`-1.0`, `0.0`, or `+1.0`; neutral if both L+R) |
| `17` | `prev_jump` | Previous action jump button (`0.0` or `1.0`) |

> **Why `(prev_move_dir, prev_jump)`?** At 30/60 Hz, knowing whether `jump` was held on the previous step lets the policy cleanly trigger `just_pressed` and `just_released` short-hops without needing to infer it solely from GRU history.

---

## 3. Neural Architecture (`IMPALAGRUActorCritic`)

Designed to stay **fast on GPU** and **tiny on GitHub (~6–14 MB `.pt`)**:

1. **Spatial Encoder — Compact IMPALA-Style Residual CNN**
   - Input: `(B, 9, 33, 33)`
   - Stack 1: `Conv(9 → 32)` → `MaxPool(3, s=2, p=1)` (`17×17`) → 2× `ResBlock(32)`
   - Stack 2: `Conv(32 → 64)` → `MaxPool(3, s=2, p=1)` (`9×9`) → 2× `ResBlock(64)`
   - Stack 3: `Conv(64 → 64)` → `MaxPool(3, s=2, p=1)` (`5×5`) → 2× `ResBlock(64)`
   - `ReLU` → Flatten (`64 × 5 × 5 = 1,600`) → `Linear(1600 → 256)` + `LayerNorm` + `ReLU`
   - *(Fallback lighter config `16→32→32` available if we want higher FPS during early ablation.)*
2. **Proprioception Encoder**
   - Input: `(B, 18)` → `Linear(18 → 64)` → `ReLU` → `Linear(64 → 64)` → `LayerNorm` + `ReLU`
3. **Fusion + Memory**
   - Concat `[cnn_256, prop_64]` (`320`) → `Linear(320 → 256)` → `ReLU`
   - Single-layer **`GRU(input_size=256, hidden_size=256)`**
   - Hidden state explicitly zeroed on episode `done` inside rollout sequence processing!
4. **Output Heads**
   - Actor: `Linear(256 → 8)` (categorical logits over 8 button combos)
   - Critic: `Linear(256 → 1)` (scalar value estimate; optional value clipping/normalization across variable tower heights)
5. **Estimated size:** ~`1.5M–2.5M` parameters (~`6–10 MB` in `fp32`, ~`3–5 MB` in `fp16`/`bf16` inference).

---

## 4. Decision Rate

- **Locked v1 Rate: `30 Hz` (`frame_skip = 2` on 60 Hz physics)**
  - Each policy step executes `2` exact 60 Hz physics substeps (edge triggers `just_pressed`/`just_released` fire on substep 0 and hold on substep 1).
  - Halves effective horizon of a 370-tile tower, speeds up rollout collection by ~2×, and doubles GRU memory span in game-time for the same BPTT sequence length.
  - A `60 Hz` (`frame_skip = 1`) fine-tune stage is intentionally deferred / out of scope for v1 to keep training focused and fast.

---

## 5. Reward Shaping & Speed Progression

Strictly **BFS-free** so it generalizes cleanly to any unseen procedural height and Infinite Tower:

### Phase A — Completion-First
- **High-water vertical progress (dense, non-farmable):**
  - Track `best_y` (minimum `y` reached) per episode.
  - Reward `c_prog * max(0.0, (prev_best_y - new_y) / TILE_SIZE)` — climbing back up after a fall earns `0` extra until surpassing `best_y`, eliminating up-and-down reward hacking.
- **Chunk milestone bonus:** Small bonus the first time the player enters each new stacked chunk (`best_chunk_idx` increases).
- **Summit completion bonus:** Large terminal bonus when entering `GameEnd` rect (scaled modestly so Tier 4 clears remain strongly preferred over stalling).
- **Small alive/time penalty:** Gentle negative per-step cost (e.g., `-0.002` at 30 Hz) to discourage standing still indefinitely.
- **Fall / timeout handling:** Timeout episodes truncate properly (bootstrapping critic value rather than treating as death) unless exceeding hard stall limits.

### Phase B — Speed Ramp (Auto-Triggered)
- Trigger: Rolling unseen **Tier 4 completion rate ≥ `80%`** (and confirmed non-zero/climbing official tower progress).
- Smoothly anneal:
  - Increase per-step time penalty (encouraging shorter paths, faster freeze-slides, fewer wasted pauses).
  - Add speed-scaled summit bonus: `bonus * clip(par_time / actual_time, 0.0, 2.0)`.
- Guardrail: If Tier 4 unseen win rate dips below `70%`, pause/dial back the speed ramp until reliability recovers.

---

## 6. Recurrent PPO & Automatic Curriculum Controller

### 6.1 PPO Core Hyperparameters (Starting Baseline)
- Vectorized envs `B`: `256–512` on Mac MPS (prototype); `1,024–4,096` on Colab L4/A100.
- Rollout length `T`: `64` or `128` steps (at 30 Hz = `2.1–4.3 s` per chunk).
- Sequence-chunked BPTT mini-batches (respecting `done` masks inside each `T`-step window so GRU states never bleed across episode resets).
- Discount `γ = 0.995` (at 30 Hz ≈ `6.7 s` effective horizon), GAE `λ = 0.95`.
- PPO clip `0.2`, value loss coef `0.5`, entropy coef `0.015 → 0.005` (annealed), max grad norm `0.5`, Adam `lr = 3e-4` (annealed/warmup).
- Mixed precision (`bf16`/`fp16` on CUDA) enabled cleanly around CNN+GRU forward/backward while keeping physics integration in `fp32`.

### 6.2 Automatic Curriculum & Anti-Forgetting
- Track rolling win rate on **freshly generated unseen towers** per tier (window: last `200` episodes at the current frontier tier).
- **Advance rule:** When frontier tier win rate ≥ `80%` (for at least `2` consecutive eval intervals), advance `Tier 1 → Tier 2 → Tier 3 → Tier 4`.
- **Anti-forgetting mix:** While training at Tier `k`, sample e.g. `70%` Tier `k` + `30%` spread across Tiers `1 .. k-1`.
- **Checkpoint contents:** Model weights, optimizer state, curriculum stage & height, speed-ramp factor, RNG seeds, global step count, and rolling metrics — enabling seamless 12h Colab resume.

---

## 7. Mac MPS Prototype & Smoke Test

Before launching long Colab GPU runs:
1. Run `tests/test_model.py` (obs shapes, no global-coord leak, GRU done-mask reset check, gradient flow).
2. Run a short **Mac MPS smoke test** on Tier 1 (`40`-tile towers, `B = 256` envs, ~15–30 minutes):
   - Confirm stable GPU/MPS memory, healthy FPS, entropy decay without collapse, and rising Tier 1 unseen win rate.
   - Verify checkpoint save → kill → exact resume works cleanly.
   - Verify `metrics.jsonl` logs all expected keys before moving to Phase 4.

---

## 8. Deliverables & Exit Gate

- [ ] `src/alttco_zs/model/` (`IMPALAGRUActorCritic`) and `src/alttco_zs/train/` (Recurrent PPO + auto-curriculum + speed ramp) implemented.
- [ ] `tests/test_model.py` passes (shapes, reset masking, checkpoint round-trip).
- [ ] Mac MPS smoke test demonstrates measurable learning on Tier 1 unseen towers with clean resume.
