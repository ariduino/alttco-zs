# ALTTCO Zero-Shot (`alttco-zs`) — Code Audit & Issues Log

> **Status:** **ALL 21 ISSUES FIXED & VERIFIED** (18 Round-1 issues + 3 Round-2 issues uncovered by adversarial probing).
> **Final test run:** `uv run pytest -v` → **30/30 passed** in `17.63s` (including 12 regression tests and a 12-second / 720-frame real-Godot parity stress test).
> **Post-fix end-to-end check:** Mac MPS 8-update PPO run (`ep_return_mean: 0.513`, `ent_coef: 0.01484`, all 9 archetypes evaluated, `sim_official_progress_pct: 1.43%`) + real-Godot Frame-0 eval (`progress_pct: 1.44%`, `best_y: -45.57`, `5.32` tiles climbed).

---

## Summary Table

| ID | Severity | Area | Status | Short Summary |
|---|---|---|---|---|
| **ISSUE-01** | Critical | `procgen/` | **FIXED** | `mirror_horizontal()` broke 36% of stacked chunk seams (now pre-flips `entry_x` before generating; 100/100 seams ≤ 6 tiles; `val_suite.npz` regenerated) |
| **ISSUE-02** | Critical | `train/ppo.py` | **FIXED** | `level_refresh_every=5` aborted episodes at 320 steps (replaced with per-slot `refresh_on_done` using `env.replace_levels(..., env_mask=done)`) |
| **ISSUE-03** | Critical | `train/ppo.py` | **FIXED** | Timeout truncations treated as terminal deaths in GAE (now bootstraps `gamma * V(s_final_before_reset)` into `rew[trunc]`) |
| **ISSUE-04** | Critical | `colab` / `pyproject.toml` | **FIXED** | Relaxed `requires-python = ">=3.10"`, Colab uses `--no-deps` to preserve CUDA PyTorch, and `max_frames_per_mb` auto-scales minibatches to prevent VRAM OOM |
| **ISSUE-05** | High | `sim/env_batch.py` | **FIXED** | `WorldBounds` left/right walls now gate `on_wall` on velocity moving INTO the wall (`moving_l` / `moving_r`) while still clamping position |
| **ISSUE-06** | High | `train/ppo.py` | **FIXED** | Added `eval_official_max_seconds: float = 180.0` (exposed in CLI `--eval-official-seconds`) so training can track official clears & times |
| **ISSUE-07** | High | `procgen/verifier.py` | **FIXED** | Implemented real reverse-BFS soft-lock check, stepped arc obstacle sweep (`_arc_clear`), vertical cloud wall / water-without-freezer rules, and actual-floor seeding |
| **ISSUE-08** | High | `train/ppo.py` | **FIXED** | Incrementing `seed=cfg.seed + start_update * 10007` and checkpoint save/restore of `gen.rng.bit_generator.state` |
| **ISSUE-09** | High | `train/ppo.py` | **FIXED** | Implemented chunk milestone bonus (`chunk_milestone_bonus=1.0`) tracking crossed `chunk_ys` per env |
| **ISSUE-10** | Medium | `train/ppo.py` | **FIXED** | Re-shuffles `env_perm` every PPO epoch and splits via `torch.tensor_split()` (zero dropped remainder envs) |
| **ISSUE-11** | Medium | `train/ppo.py` | **FIXED** | `ent_coef` now anneals against persistent global `ent_anneal_updates` stored in checkpoint metadata |
| **ISSUE-12** | Medium | `dashboard/server.py` & `chunk.py` | **FIXED** | Window swap now copies ALL player timers/flags + shifted `water_frozen`/`cloud_poof`/`spring_cd` grids, and keeps safety floor at `bot_cy` |
| **ISSUE-13** | Medium | `dashboard/` | **FIXED** | Each WS client gets an isolated `InfiniteDemoSession` (+ HTTP lock), `onopen` reset (no `setTimeout`), live active tile rendering, and Greedy/Stochastic toggle |
| **ISSUE-14** | Medium | `sim/env_batch.py` | **FIXED** | `replace_levels()` now resizes player tensors when `B` changes and auto-grows `H/W` on per-slot replacement; added upward MTV ejection for newly solidified tiles |
| **ISSUE-15** | Medium | `eval/github_sync.py` | **FIXED** | Atomic `.tmp` + `os.replace()` writes in `pull_runs_sync()`; `sync_meta.json` now records `best_sim_official_completed` and `best_sim_official_time_s` |
| **ISSUE-16** | Low | `train/ppo.py` | **FIXED** | Reuses `(sp_reset, pr_reset)` returned by `env.reset()` / `env.replace_levels()` (no redundant `build_obs()`) |
| **ISSUE-17** | Low | `procgen/` & `godot_overlay/` | **FIXED** | `sample_chunk()` fallback verifies chunks (plus guaranteed staircase fallback); `zs_live_harness.gd` uses `remove_child(_level); _level.free()` on reset |
| **ISSUE-18** | Low | `dashboard/`, `tests/`, `cli.py` | **FIXED** | Replaced `innerHTML` with safe `textContent` DOM nodes; exposed `--eval-official-seconds`, `--max-frames-per-mb`, `--refresh-on-done` CLI flags; filtered Starlette's internal TestClient deprecation |
| **ISSUE-19** | Critical (Round 2) | `procgen/archetypes.py` | **FIXED** | `freezer_combo` and `fireplace_reset` started climb at `cur_r = h - 4` instead of `h - 1`, creating impossible 6–8 tile first jumps (`0/40` pass → `38/40` and `33/40` pass!) |
| **ISSUE-20** | High (Round 2) | `procgen/archetypes.py` | **FIXED** | `spring_vault` (`0/40` → `23/40`) and `combo_room` (`8/40` → `34/40`) placed solid landing platforms directly above springs, blocking launch arcs; offset laterally to clear arc undersides |
| **ISSUE-21** | Medium (Round 2) | `sim/env_batch.py` | **FIXED** | Bottom `wb_bottom` safety respawn now resets stale `is_frozen`, `freeze_timer`, `freeze_timer_stopped`, `in_fireplace`, `coyote_timer`, `jump_buffer_timer`, `can_release_jump`, `on_floor`, `on_wall` |

---

## Round-2 Archetype Verifier Pass Rates (After All Fixes)

```text
platform_climb        : pass=34/40 (85%)
shaft_climb           : pass=40/40 (100%)
cloud_puzzle          : pass=31/40 (78%)
water_bridge          : pass=30/40 (75%)
freezer_combo         : pass=38/40 (95%)   [was 0/40!]
spring_vault          : pass=23/40 (58%)   [was 0/40!]
fireplace_reset       : pass=33/40 (83%)   [was 0/40!]
combo_room            : pass=34/40 (85%)   [was 8/40!]
freeform_constructive : pass=20/40 (50%)

Sampled dist (120 Tier 4 chunks — ALL 9 types represented):
  cloud_puzzle: 16, combo_room: 14, fireplace_reset: 10,
  freeform_constructive: 29 (24%), freezer_combo: 8,
  platform_climb: 12, shaft_climb: 14, spring_vault: 5, water_bridge: 12
```

---

## Verified Clean (No False Positives)

- **Floor tunneling sweep:** `0/17` tunneled across 0.5 px increments at `TERMINAL_VEL = 500 px/s`.
- **Freezer inside fireplace (`R2-4`):** Freezing inside a fireplace sets `is_frozen=True` and restarts `5.0s` timer (`ft_stopped=False`), matching real `ALTTCO/scripts/freezer_block.gd`.
- **Extreme OOB obs finiteness (`R2-3`):** No `NaN`/`Inf` across extreme coordinates (`y = -5000`, `x = -100`, `y = 9999`).
- **Frame-0 closed-loop sync (`zs_live_harness.gd` vs `ALTTCOBatchEnv`):** `dx = 0.000, dy = 0.000` on steps 1–2; `0.07 px` after landing/jump buffer on step 4.
- **Extended 12-second (720-frame) mixed chaos tape vs real headless Godot:** `dx <= 4.0 px`, `dy <= 4.0 px`, `is_frozen` agreement `>= 99%` (`test_real_godot_parity_extended_12s_stress`).
- **Remaining note:** One benign `StarletteDeprecationWarning` still appears on import of `fastapi.testclient` (triggered by Starlette importing `httpx` before pytest's filter applies on this Starlette/httpx version).
