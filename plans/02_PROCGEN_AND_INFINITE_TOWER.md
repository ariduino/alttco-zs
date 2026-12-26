# Phase 2 Plan — Chunk-Based Procedural Generator & Infinite Tower

> **Status:** Planning only — no code written yet.
> **Target packages:** `src/alttco_zs/procgen/`, `data/val_suite.npz`, `tests/test_procgen.py`
> **Master plan:** [../PLAN.md](../PLAN.md)

## 1. Objective

Build a **unified stackable vertical chunk generator** that creates ALTTCO-style climbing puzzles using a **70% parametric archetype / 30% freeform constructive** mix, filtered by a fast reachability/solvability verifier. The exact same chunk format powers:
1. Finite training towers (`40 → 80 → 160 → 320+` tiles tall)
2. Fixed held-out unseen validation towers (`data/val_suite.npz`)
3. Endless streaming **Infinite Tower Live Demo**

---

## 2. Unified Chunk Specification

### 2.1 Dimensions & Coordinate Convention
- **Default playable width:** `66` tiles (`528 px`, matching official tower's `x ∈ [-304, 224]`).
  - Optional slight training width randomization later (e.g., `56..72` tiles padded into a fixed tensor width) if needed to prevent wall-width memorization.
- **Chunk height:** Typically `20..48` tiles depending on archetype and tier.
- **Chunk struct / dict fields:**
  - `height_tiles: int`
  - `width_tiles: int`
  - `entry_x_range: tuple[int, int]` — horizontal landing zone guaranteed reachable from below
  - `exit_x_range: tuple[int, int]` — horizontal exit zone leading upward to the next chunk
  - `solid: np.ndarray` (`bool`, `(H, W)`) — solid terrain + side boundary walls
  - `special: np.ndarray` (`uint8`, `(H, W)`) — tile IDs (`0=empty, 2=water, 3=fireplace, 4=freezer, 5=cloud, 6=spring`)
  - `difficulty_tier: int` (`1..4`)
  - `archetype: str` (e.g., `"water_bridge"`, `"cloud_barrier"`, `"freeform_constructive"`)
  - `mirrored: bool`

### 2.2 Stacking Rules (Finite & Infinite Towers)
- Chunk `k + 1` attaches directly atop chunk `k` with a guaranteed clear **vertical transition seam** (`exit_x_range` of chunk `k` overlaps or is within one normal jump of `entry_x_range` of chunk `k + 1`).
- **Finite towers:** Stack chunks until reaching target height (`40`, `80`, `160`, or `320+` tiles), place a clean spawn platform at the bottom, and place a `GameEnd` goal rect (`20×58 px` equivalent, `~3×7` tiles) above the final summit ledge.
- **Infinite Tower:** Maintains a rolling ring buffer of active chunks (e.g., keep 2 chunks below + current chunk + 4 chunks ahead in GPU/CPU memory). As the player climbs past a chunk boundary, recycle bottom chunks and append newly sampled chunks seamlessly — no goal rect (`goal_dir = (0, -1)`).

---

## 3. Hybrid 70 / 30 Generation Mix

### 3.1 Parametric Puzzle Archetypes (70%)
Every archetype supports **left/right horizontal mirroring**, randomized dimensions/offsets, randomized gap/ledge spacing within verified physics bounds, and optional decorative/distractor side ledges (including recovery paths after falls).

1. **Alternating Platform Climbs (`platform_climb`)**
   - Zig-zag ledges, split forks, stepped overhangs, and short-hop low ceilings.
   - Teaches momentum control, coyote jumps, jump buffering, and variable jump height.
2. **Narrow Shafts & Wall/Ceiling Threading (`shaft_climb`)**
   - Vertical corridors with alternating nubs, staggered headroom, and bounce walls for frozen slides.
   - Teaches tight horizontal air control and recovering from accidental freeze bounces.
3. **Cloud Floor & Cloud Barrier Rooms (`cloud_puzzle`)**
   - Horizontal cloud bridges (must stay unfrozen or cross quickly before poofing) and vertical/horizontal cloud barriers (intentionally wait for freeze or hit a freezer to poof through).
   - Teaches timing around the `1.5 s` poof / `2.0 s` reform window.
4. **Water Ice-Bridge Crossings (`water_bridge`)**
   - Gaps filled with `water_block`s that must be crossed while frozen to solidify `4.0 s` stepping stones, then climbed before they thaw.
   - Includes optional safe fall-recovery ledge below so failures teach recovery instead of soft-locking.
5. **Freezer-Block Combo Rooms (`freezer_combo`)**
   - Strategically placed `freezer_block`s guarding or enabling cloud/water puzzles (e.g., hit freezer → slide into cloud wall → catch ledge / hit spring, or jump over freezer to keep cloud floor intact).
   - Mirrors the official tower's high `freezer_block` density (`180` of `449` special tiles).
6. **Spring Vaults & Chained Springs (`spring_vault`)**
   - Single and chained `spring` launches (`80 px` / `10` tiles max vertical boost) into upper alcoves or across wide voids, with mid-air obstacles and frozen-spring launch variants.
7. **Fireplace Reset & Safe Havens (`fireplace_reset`)**
   - `fireplace` zones placed before delicate unfrozen cloud/platforming sequences or after mandatory freezer sections to teach intentional thawing & `15.0 s` timer resets.
8. **Multi-Mechanic Showcase Rooms (`combo_room`)**
   - Combines 2–3 archetypes in one chunk (e.g., fireplace → water bridge → spring vault, or freezer → cloud barrier → alternating ledges), closely matching the pacing and puzzle density of the official tower.

### 3.2 Freeform Constructive Geometry (30%)
- Generates a random valid climb path spine (waypoints obeying jump/spring/freeze reach envelopes) from `entry_x` to `exit_x`, carves clear air corridors around it, then populates surrounding rooms with randomized ledges, overhangs, drop shafts, side alcoves, and context-aware special tiles (`water_block`, `cloud_block`, `spring`, `fireplace`, `freezer_block`).
- Crucial anti-overfitting role: forces the CNN+GRU policy to genuinely *read pixel geometry* rather than classify a handful of known room templates.

---

## 4. Solvability & Reachability Verifier

Every generated chunk (both parametric and freeform) **must** pass a fast automated verifier before entering training or evaluation:
- Jump envelope: max normal vertical jump `~45 px` (`5.6` tiles; require `≤ 5` tiles with safety margin) and horizontal reach `~60–80 px` (`7–10` tiles depending on elevation change).
- Spring boost envelope: `80 px` (`10` tiles; require `≤ 9` tiles vertically with margin).
- Special tile reachability rules:
  - `water_block` counts as standable *only* if reachable while frozen (either via an in-chunk `freezer_block` or natural freeze cycle, assuming open approach).
  - `cloud_block` horizontal ledges count as standable; vertical cloud barriers count as passable *only* when a freeze source or wall-approach space exists.
  - Verify capsule clearance (`4×12 px`, i.e., ≥ `2` vertical tiles = `16 px` headroom in corridors).
- **Reject & resample** any chunk whose `exit_x_range` is unreachable from `entry_x_range` (or falls into a soft-lock pit with no way back up).
- **Soft-lock prevention:** Every chunk must allow climbing back out from its lowest internal point (no inescapable holes).

---

## 5. Difficulty Tiers & Curriculum Mapping

| Tier | Tower Height | Active Mechanics | Typical Mix |
|---|---:|---|---|
| **Tier 1** | `40` tiles (~`320 px`) | Solid terrain, gaps, overhangs, natural freeze cycle survival | `platform_climb`, `shaft_climb`, simple `freeform` |
| **Tier 2** | `80` tiles (~`640 px`) | Adds `spring`, `fireplace`, basic `cloud_block` & `water_block` | Tier 1 + `spring_vault`, `fireplace_reset`, simple `cloud`/`water` |
| **Tier 3** | `160` tiles (~`1,280 px`) | Adds `freezer_block` combos, cloud barriers, water bridges, deeper fall recovery | All 8 archetypes + `freeform` |
| **Tier 4** | `320+` tiles (~`2,560+ px`) | Full official-tower density & scale, multi-mechanic rooms, chained hazards | Full 70/30 mix matched to official tile ratios |

> Target special-tile proportions in Tier 4 approximate the official tower's feel (high `freezer_block`, `cloud_block`, and `water_block` representation with rarer `fireplace` checkpoints and `spring` vaults), without ever copying layouts from `level.tscn`.

---

## 6. Frozen Validation Suite & Visual Inspector

### 6.1 Held-Out Procedural Benchmark (`data/val_suite.npz`)
- Deterministic fixed seed (never used during training!).
- `50` unseen towers: e.g., `10` Tier 1, `10` Tier 2, `15` Tier 3, `15` Tier 4.
- Used to track true **in-distribution zero-shot generalization** alongside the strictly **out-of-distribution official `level.tscn`** benchmark (`data/official_level.npz`).

### 6.2 Visual Chunk & Infinite Tower Inspector
- Lightweight standalone inspector (Pygame or static PNG/HTML sheet generator) to visually review:
  - Sampled grids for all 8 parametric archetypes + freeform constructive chunks
  - Highlighted `entry_x` / `exit_x` seams and verifier path overlay
  - A preview scroll of stacked chunks simulating the Infinite Tower
- Lets us sanity-check puzzle quality and similarity to *ALTTCO*'s style **before** burning GPU hours.

---

## 7. Deliverables & Exit Gate

- [ ] `src/alttco_zs/procgen/` chunk library, 8 archetypes, freeform generator, stacker, and infinite chunk streamer implemented.
- [ ] Fast reachability & soft-lock verifier implemented and verified (`tests/test_procgen.py`: 100% pass across 1,000+ sampled chunks).
- [ ] `data/val_suite.npz` frozen (50 unseen towers).
- [ ] Visual inspection confirms generated puzzles look fair, varied, and stylistically aligned with *ALTTCO*.
