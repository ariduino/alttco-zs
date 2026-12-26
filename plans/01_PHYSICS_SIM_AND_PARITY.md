# Phase 1 Plan — Vectorized GPU Physics Simulator & Godot Parity

> **Status:** Planning only — no code written yet.
> **Target packages:** `src/alttco_zs/sim/`, `tests/test_godot_parity.py`
> **Master plan:** [../PLAN.md](../PLAN.md)

## 1. Objective

Implement a pure **PyTorch** batched simulator capable of stepping `B` independent ALTTCO environments in parallel on **Apple Silicon MPS** (prototyping) and **Colab CUDA T4/L4/A100** (large-scale training, target 100k+ physics FPS), with verified parity against real headless Godot using read-only `ALTTCO_GAME_DIR` (default `../ALTTCO TAS/ALTTCO`).

---

## 2. Exact ALTTCO Physics Specification

All values verified read-only from `ALTTCO/scripts/player.gd`, `ALTTCO/scenes/player.tscn`, and the 5 active special tile scenes/scripts.

### 2.1 Player Constants & Collision Shape
- **Simulation step:** `PHYSICS_HZ = 60`, `FIXED_DT = 1.0 / 60.0`
- **Tile size:** `TILE_SIZE = 8` px
- **Collision shape:** `CapsuleShape2D(radius = 2.0, height = 12.0)` (4 px wide × 12 px tall total)
- **Horizontal speed:** `MOVE_SPEED = 120.0` px/s
- **Jump velocity:** `JUMP_POWER = -300.0` px/s
- **Gravity:** `GRAVITY = 1000.0` px/s²
- **Terminal fall velocity:** `TERMINAL_VEL = 500.0` px/s
- **Variable jump cut:** `JUMP_RELEASE_FACTOR = 0.1` (when `just_released("jump") && can_release_jump && vy < 0`)
- **Frozen slide speed:** `FREEZE_SLIDE_SPEED = 100.0` px/s
- **Freeze timer cycle:** `UNFROZEN_TIME = 15.0` s (`900` frames), `FROZEN_TIME = 5.0` s (`300` frames)
- **Coyote time:** `COYOTE_TIME = 0.1` s (`6` frames)
- **Jump buffer time:** `JUMP_BUFFER_TIME = 0.1` s (`6` frames)
- **Initial state on `_ready()`:** `is_frozen = false`, `facing_dir = 1`, `slide_dir = 1`, `can_release_jump = false`, `freeze_timer.start(UNFROZEN_TIME)`

### 2.2 Action Space & Edge Semantics
- 3 binary inputs: `BIT_LEFT = 1`, `BIT_RIGHT = 2`, `BIT_JUMP = 4` → `8` discrete actions (`0..7`).
- SOCD (`left + right` simultaneously) resolves via `sign(Input.get_axis("left", "right"))` → `0` (neutral).
- Track `prev_jump_held` per env to evaluate exact `is_action_just_pressed("jump")` and `is_action_just_released("jump")` on every 60 Hz substep.
- When `frame_skip = 2` (30 Hz decisions), repeat the held action across 2 physics substeps so edge triggers fire on substep 0 and stay held on substep 1 (matching player input semantics).

### 2.3 Exact `_physics_process(delta)` Ordering
1. Jump buffer update (`just_pressed` sets `0.1`, else `move_toward(0, delta)`).
2. Coyote timer update (`is_on_floor()` sets `0.1`, else `move_toward(0, delta)`).
3. Branch on `is_frozen`:
   - **Normal (`normal_movt`):**
     - If `coyote_timer > 0` and `jump_buffer_timer > 0`: `vy = JUMP_POWER`, `can_release_jump = true`, `jump_buffer_timer = 0`, `coyote_timer = 0`.
     - Else if `coyote_timer == 0`: if `just_released && can_release_jump && vy < 0`, `vy *= JUMP_RELEASE_FACTOR`, `can_release_jump = false`; else `vy = move_toward(vy, TERMINAL_VEL, delta * GRAVITY)`.
     - `vx = direction * MOVE_SPEED`; if `direction != 0`: `facing_dir = direction`.
     - *(Note: Match `player.gd`'s exact quirk where gravity is skipped on the single frame `just_released` cuts jump velocity, and when airborne with `coyote_timer > 0` without jumping.)*
   - **Frozen (`frozen_movt`):**
     - If `is_on_wall()`: `slide_dir *= -1`, `vx = slide_dir * FREEZE_SLIDE_SPEED`.
     - If `!is_on_floor()`: `vy = move_toward(vy, TERMINAL_VEL, delta * GRAVITY)`.
4. Advance `FreezeTimer` (unless stopped inside a fireplace); on timeout:
   - If frozen → `thaw()` and start `UNFROZEN_TIME (15.0 s)`.
   - If unfrozen → `freeze()`: `slide_dir = facing_dir`, `vx = slide_dir * FREEZE_SLIDE_SPEED`, `is_frozen = true`, start `FROZEN_TIME (5.0 s)`.
5. `move_and_slide()` collision resolution (update `x, y, vx, vy, on_floor, on_wall`).
6. Special tile `Area2D` overlap checks (`body_entered` / `body_exited` transitions).
7. `WorldBounds` / bottom fall handling & `GameEnd` AABB check.

### 2.4 Active Special Tile Mechanics (Exact Match to `.tscn` / `.gd`)

| Tile | Scene ID | Trigger Area | Solid Collider | Behavior |
|---|---:|---|---|---|
| `water_block` | `2` | `20×20` px (`RectangleShape2D` default) | `8×8` px (`layer=0` default) | Passable when unfrozen/thawed. On `body_entered` while `is_frozen`: turns solid (`layer=1`) for **`4.0 s` (`240` frames)**. Re-triggers on re-entry (`animator.stop(); animator.play("freeze")`). |
| `fireplace` | `3` | `48×48` px centered at `(0, -19)` relative to tile center | None | On `body_entered`: thaw if frozen + stop `FreezeTimer`. On `body_exited`: restart `FreezeTimer(15.0)`. Track overlap count per env so leaving one overlapping fireplace while still inside another is handled cleanly. |
| `freezer_block` | `4` | Circle `radius = 3.75` px | None | On `body_entered`: if `!is_frozen`, immediately call `freeze()`. |
| `cloud_block` | `5` | `20×20` px (`RectangleShape2D` default) | `8×8` px (`layer=1` default) | Solid by default. On `body_entered` while `is_frozen`: plays `poof` — becomes passable (`layer=0`) for **`1.5 s` (`90` frames)**, then reforms solid (`layer=1`) at `1.5 s` (total animation cooldown `2.0 s` / `120` frames before re-trigger). |
| `spring` | `6` | `8×8` px | None | On `body_entered`: sets `vy = -400.0` (works frozen or unfrozen) and disables `collision_mask` for **`1.0 s` (`60` frames)**. |

> **Out of scope (verified unused in `level.tscn`):** `ALTTCO/scripts/moving_platform.gd` and `ALTTCO/scripts/spike.gd` exist in the repository but are not placed anywhere in `level.tscn`, so they are excluded from the v1 simulator.

---

## 3. Vectorized PyTorch Simulator Architecture (`src/alttco_zs/sim/`)

### 3.1 Proposed Modules
- `constants.py` — Exact physics constants, tile type IDs, action bitmasks.
- `level_batch.py` — Dense GPU-friendly tensor representation of a batch of `B` levels (supports both homogeneous tower dimensions per batch and padded variable heights).
- `env_batch.py` — Main vectorized `ALTTCOBatchEnv` class with `reset()`, `reset_done()`, `step(actions)`, and `get_obs()`.
- `domain_rand.py` — Training-only domain randomization config (toggleable completely off for parity tests & eval).
- `export_official.py` — One-shot read-only parser exporting `ALTTCO/scenes/level.tscn` to `data/official_level.npz` (for fast Colab in-sim eval without needing Godot installed on Colab).

### 3.2 Tensor Layout (Zero Python Loops in Hot Path)
- **Static grids `(B, H_pad, W_pad)` on device (`mps`/`cuda`):**
  - `solid_mask` (`bool`)
  - `water_mask` (`bool`)
  - `cloud_mask` (`bool`)
  - `spring_mask` (`bool`)
  - `fireplace_mask` (`bool`) — tile centers; `48×48` offset `(0, -19)` evaluated directly or via precomputed `fireplace_zone_mask`!
  - `freezer_mask` (`bool`)
- **Dynamic mutable tile timers `(B, H_pad, W_pad)` (`float32` or `int16` frame counts):**
  - `water_frozen_frames` (`0..240`, solid iff `> 0`)
  - `cloud_poof_frames` (`0..120`, passable while `> 30` i.e. first `1.5 s` of `2.0 s` anim)
  - `spring_cd_frames` (`0..60`, active iff `== 0`)
  - Plus `prev_water_overlap`, `prev_cloud_overlap`, `prev_freezer_overlap`, `prev_fireplace_count` tracked over the small local `Area2D` neighborhood around the player (e.g., `9×9` tile patch centered on player) so overlap checks stay `O(B)` instead of `O(B · H · W)`!
- **Per-env player state `(B,)` tensors:**
  - `x, y, vx, vy` (`float32`)
  - `facing_dir, slide_dir` (`int8` / `float32`)
  - `is_frozen, on_floor, on_wall, can_release_jump, in_fireplace, prev_jump_held` (`bool`)
  - `freeze_timer, coyote_timer, jump_buffer_timer` (`float32` or frame counters matching Godot float decrements)
  - `goal_rect` `(B, 4)`, `world_bounds` `(B, 3)`, `spawn_xy` `(B, 2)`
- **Collision resolution (`move_and_slide` clone):**
  - Exact horizontal sweep then vertical sweep (or combined sub-stepping when speed is high, keeping parity checks tight).
  - Capsule vs. 8×8 tile AABB handling (including rounded capsule end-cap behavior on tile corners so ledge landings and ceiling bonks match Godot closely).
  - World boundary clamping (`left`, `right`) and fall-below-bottom reset/respawn logic matching `ALTTCO`.

### 3.3 Domain Randomization (Training Only)
Off by default for parity testing and all evaluation runs; enabled during procedural training:
- Spawn `x` jitter: `±2.0 px`
- Initial `FreezeTimer` phase: randomized across unfrozen (`1.0..15.0 s`) and optionally small probability of starting frozen (`1.0..5.0 s`)
- Subtle physics jitter per episode: `MOVE_SPEED`, `JUMP_POWER`, `GRAVITY` scaled independently by `Uniform(0.99, 1.01)` (`±1%`)
- Optional per-step timer micro-jitter check left **off** unless parity tests indicate float-rounding drift matters

---

## 4. Automated Real-Godot Parity Test Suite (`tests/test_godot_parity.py`)

Runs deterministic input tapes through **both**:
1. PyTorch `ALTTCOBatchEnv` (CPU/MPS/CUDA, domain randomization off)
2. Real headless Godot launched against read-only `ALTTCO_GAME_DIR` via an isolated temporary harness (never writing inside `ALTTCO/`)

### Test Scenarios
1. **Run, turn, jump, short-hop release** (verifies `JUMP_RELEASE_FACTOR = 0.1` and `facing_dir`).
2. **Coyote time & jump buffer** (edge departure within `0.1 s`, early press before landing within `0.1 s`).
3. **Global freeze timeout & wall bounce** (15s unfrozen → 5s frozen slide → wall bounce flips `slide_dir`).
4. **Water block freeze & thaw** (unfrozen pass-through → frozen triggers `4.0 s` solid bridge → thaw back to pass-through).
5. **Cloud block poof & reform** (solid default → frozen poofs passable for `1.5 s` → reforms solid → animation unlocks at `2.0 s`).
6. **Spring bounce & cooldown** (unfrozen & frozen launch to `vy = -400`, `1.0 s` cooldown prevents double bounce).
7. **Fireplace enter / stay / exit** (thaws frozen player, halts timer while inside `48×48` offset rect, restarts `15.0 s` on exit).
8. **Freezer block trigger** (triggers `freeze()` while unfrozen; no-op while already frozen; chains cleanly into water/cloud).
9. **Official `level.tscn` multi-second stress tapes** (10–30 second action sequences covering corners, seams, and special-tile clusters).

### Acceptance Criteria
- **State flags (`is_frozen`, `on_floor`, `on_wall`, `facing_dir`, `slide_dir`):** ≥ `99%` exact frame agreement across scripted unit tests.
- **Position error (`|Δx|, |Δy|`):** ≤ `1.5 px` max drift on `10 s` scripted mechanic tests; ≤ `4.0 px` on `30 s` chaos tapes (any systematic corner/timer divergence gets fixed before Phase 3).
- **Throughput benchmark:** Record FPS on **Mac MPS** (`B = 256, 512, 1024`) and verify target ≥ `20,000+` physics FPS locally on MPS (extrapolating `100,000+` FPS on Colab L4/A100).

---

## 5. Deliverables & Exit Gate

- [ ] `src/alttco_zs/sim/` implemented and unit-tested.
- [ ] `data/official_level.npz` exported read-only from `ALTTCO/scenes/level.tscn`.
- [ ] `tests/test_godot_parity.py` passes all 9 parity scenario groups against real headless Godot.
- [ ] MPS throughput benchmark logged before proceeding to Phase 2.
