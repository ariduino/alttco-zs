# Independent Second Opinion — `alttco-zs` (Zero-Shot ALTTCO Level-Beater)

> **Reviewer scope:** I only read code, plans and logs. I wrote nothing except this file. No training, no Colab, and I didn't touch ports 8000/8001.
> **Evidence base:** `runs/metrics.jsonl` (491 rows, upd 1→456, 161.1M physics frames), `evals/history.jsonl`, `checkpoints/sync_meta.json`, and the code paths listed at the end. I also ran three small read-only CPU scripts:
> (a) tile statistics for the official tower vs. procgen towers,
> (b) an ASCII render of the official tower around where the agent stalls, with the Godot trajectory overlaid,
> (c) an **open-loop replay of the 2,700-action Godot eval tape** (`evals/1798325992_best_official_sim.json`) through `ALTTCOBatchEnv`.

---

## 1. Executive Verdict

**The engineering is strong. The learning setup is what blocks the goal right now.** The sim, sync and eval plumbing are better than most research codebases. But the current RL and curriculum setup is not on track for zero-shot completion of the official tower, let alone speedrunning it. This is not a compute problem. The training distribution and the success criterion are both mis-specified, so more L4 hours at the current settings will mostly buy a better Tier-1 speedrunner.

Measured state at upd 456:

| Signal | Value |
|---|---|
| Frontier tier | **1** for the whole run (`curriculum_advanced` never true; needs 80%) |
| Train T1 win rate | 20% (`train_win_rates['1']`) |
| Val win rate | T1 **3/10 towers**, T2/T3/T4 **0%** (mean progress 25% / 12% / 7%) |
| Official tower (sim, 180 s, greedy) | 9.54% PB, but **noisy**: 7.11 → 1.43 → 1.43 → … → 7.11 → 4.95 → 9.54 across evals |
| Official tower (real Godot, 90 s) | 7.11% (26.3 tiles). Then the agent falls from y≈−212 back to the floor and wanders there for the rest of the run |
| Special tiles seen in training | **None** (T1 towers have 0 water/cloud/freezer/spring/fireplace tiles; measured) |
| PPO optimizer steps in total | **≈5.3k on CUDA** (331 updates × 16 minibatches × 1 epoch), plus ≈1–1.5k on MPS |

### Top 3 highest-leverage bottlenecks

1. **The T1 time limit makes winning nearly impossible, which freezes the whole curriculum.** T1 towers climb ~50 tiles (measured `climb_tiles=49.8`). The episode budget is `_max_steps_for_tier(1)=450` steps (15 s) × jitter U(0.85, 1.15). The initial stagger goes as low as 0.55×, about 8 s. With `randomize_freeze_phase` (init timer U(1, 15) s, plus a 10% frozen start), almost every episode contains a **5 s uncontrollable frozen slide**. That leaves ~10 s of control for 50 tiles, about **5 tiles/s**. That is close to expert pace for this physics: jump apex 45 px, run speed 15 tiles/s. By contrast, the official eval only asks for 370 tiles / 180 s = **2.1 tiles/s**. So the agent is being asked to *speedrun* T1 before it may see T2, while the advance gate is 80% wins (`CurriculumController.advance_threshold`). The val T1 limit is even tighter: 300 steps (10 s) in `eval_combined_sim`. This one design choice explains the plateau, the zero tier advances, and why no special tile has ever been trained on.
2. **The training distribution doesn't match the official tower.**
   - Per 100 rows, the official tower has **43.6 freezers**, 34.6 clouds, 24.2 water and 3.6 fireplaces.
   - Even procgen **T4** has 5.5 freezers (**8× too few**), and **T1 has 0 special tiles**. The agent has trained only on pure platforming plus the global freeze cycle.
   - The render shows the official layout is sparse floating ledges (2–30 tiles wide). It needs repeated near-maximum 5-tile (40 px of a 45 px apex) vertical hops onto 2–5-tile ledges, has freezer strips laid on top of platforms (e.g. y=−232, cols 33–62), and a fall costs up to hundreds of tiles.
   - Training towers are only 40 tiles, so falls are cheap and fall aversion is never learned. The Godot replay shows the result: it climbs to −212, falls, never recovers.
3. **The optimizer and the measurements are both thin.**
   - `ppo_epochs=1` with 16 minibatches of ~16k frames gives only ~5k Adam steps for 161M frames.
   - PPO time is 8.1 s of the 11.8 s update (69%). Minibatch count is nearly free to raise because CNN compute per epoch doesn't change.
   - There is **no KL, clip fraction or explained variance** in the logs, so you can't tell whether the policy is under- or over-stepping.
   - Official-tower model selection uses a single greedy rollout with a 25 s stall exit. That number has huge variance, and picking the max of it is winner's-curse selection on the *test set*.

**Good news, verified:** sim-to-Godot parity is **not** the bottleneck right now. I replayed the Godot action tape open-loop in the sim. It reached **best_y = −213.50 vs. Godot −213.57**, a 0.07 px difference, with 100% frozen-flag agreement over the recorded window. Later the replay diverges (p50 16 px, p90 154 px after frame ~2466). That is expected chaotic open-loop drift after falls, not a systematic bias. The headline "sim 9.54% vs. Godot 7.11%" gap comes from **comparing a 180 s sim run against a 90 s Godot run**, not from a parity error.

**Can this approach reach the goal?** The overall architecture can: GPU sim, procgen, CNN+GRU, PPO, held-out official tower. The current curriculum, reward and procgen distribution cannot. My realistic expectation, if you fix §5 P0 first: on the order of a few to ~10 L4-hours to clear most mid-tier procgen towers. Official-tower completion then hinges almost entirely on procgen fidelity for freezer-strip and narrow-ledge play and on fall aversion. A **speedrun** only becomes meaningful after completion is reliable.

---

## 2. What Is Going Well (keep these)

- **Physics fidelity, verified by me.** The open-loop replay of a real Godot tape matched best height to 0.07 px over the full climb. Other faithful details:
  - the `player.gd` quirks: no gravity on the jump-cut frame or during airborne coyote frames (`step_physics_frame`), the SOCD-neutral axis, and edge-triggered `just_pressed`/`just_released` per 60 Hz substep;
  - timestamp-based tile timers (`_water_frozen_until`, etc.), which avoid full-grid decrements;
  - the bottom-fall respawn state reset (ISSUE-21).
- **Obs purity.** There are no global x/y coordinates. OOB cells are rendered as solid, and timers are exposed in the obs: the freeze-timer norm in `prop[11]`, plus the water/cloud/spring ramps. Because the timers are explicit, the GRU doesn't have to count 900 frames, which is the right call.
- **Correct recurrent-PPO bookkeeping.** I checked this carefully.
  - `h0` is captured per rollout.
  - `done_prev` masks are applied identically in `act` and in `evaluate_sequences`. The segment-fused cuDNN path cuts at the correct `t+1` boundaries.
  - Truncation bootstraps `γ·V(s_T)` using the *post-step* hidden state and the *pre-reset* obs (`act_eager(sp_next[t_ids], …, h[:, t_ids])`).
  - The GAE terminal mask is applied after that.
  - There is no hidden-state bleed across resets.
- **High-water progress reward** (`0.25·Δtiles` beyond `best_y`), so up-down reward farming is impossible.
- **Throughput work.** Going from 6.8k (MPS) to 8.2k (early CUDA) to **44.3k phys FPS** steady (rollout alone ~180k), with low CPU (29%) and peak VRAM 15.4 GB, is excellent. Async procgen keeps `t_replace` at ~0.8 s.
- **Eval infrastructure.** You have a frozen val suite, a held-out official tower, a real-Godot closed-loop harness that logs the full action tape (which is what made my replay check possible), and atomic checkpoint writes. Keep all of it.
- **Discipline.** `ISSUES.md` shows real adversarial auditing. For example, ISSUE-19/20 found archetypes that were 0% solvable.

---

## 3. What Needs to Be Fixed (Bugs, Flaws, Blind Spots)

### 3.1 Curriculum, horizons and the success criterion (critical)

| # | Finding | Evidence | Fix |
|---|---|---|---|
| C1 | **T1 time limit demands ~5 tiles/s.** Winning measures speed, not competence. | `ppo.py::_max_steps_for_tier` {1: 450}. Freeze-phase domain rand guarantees a ~5 s frozen slide per episode. `_initial_staggered_max_steps` goes down to 0.55× | Size the budget from tower height, e.g. `max_steps ≈ 30 steps/tile × climb_tiles` (~2× the official eval pace) plus 1 freeze cycle per 20 s. Tighten it *later* as the speed curriculum |
| C2 | **Val limits don't match training** and are tighter still. | `eval_combined_sim` / `eval_val_suite` default `{1: 300, 2: 500, 3: 800, 4: 1200}` | Use the same height-proportional formula. (v5 §5.4 already notices this; fix it the same way as C1, not by copying 450) |
| C3 | **Gated 80% advance + a single frontier tier = zero exposure to mechanics.** | `sample_tier()` returns 1 whenever `frontier_tier<=1`. Measured T1 special-tile count = 0 | Remove the hard gate. See §4.1 (mid-tower starts on tall towers / PLR) |
| C4 | **Entropy annealing already hit its floor on T1.** | `ent_coef=0.00588` at upd 456 ⇒ `ent_anneal_updates=500`, persisted from the first run's meta. It overrides Colab's `total_updates=10000` in `train_ppo` (`meta.get("ent_anneal_updates", …)`) | Anneal on curriculum progress or frames, or hold at 0.01 until the frontier is past T2. Don't let the resume meta silently pin the schedule |
| C5 | **Speed ramp is unreachable by design.** It requires T4 ≥ 80% *and* sits behind C1 | `CurriculumController.step_eval` | Base the speed curriculum on shrinking timeouts and a per-step time cost, per tier, as soon as that tier is reliable |

### 3.2 Reward shaping and local optima

- **R1 — Falls are almost free.** High-water reward never penalizes losing height. With γ=0.995 (≈200-step / 6.7 s horizon), re-climbing 20–30 s of lost progress is barely visible to the critic. On 40-tile towers this doesn't matter. On the 370-tile official tower it is the dominant failure: the Godot tape shows a fall from −212 to ≈−40, followed by 60+ s of aimless motion.
  - *Fix:* add a **potential-based** height term `F = γ·Φ(s') − Φ(s)` with Φ = −y/8·c. It penalizes falls and repays re-climbs, and it is policy-invariant. Keep high-water as a novelty bonus.
  - Raise γ to 0.997–0.999 once towers are taller than 80 tiles, or use a separate long-horizon value head.
- **R2 — Jump-spamming habit.** The greedy official run uses only 4 of 8 actions: R+J 821, L+J 1156, R 574, L 149. It holds jump almost all the time, so it rarely re-triggers `just_pressed` and never deliberately short-hops. This is a classic PPO local optimum in platformers.
  - *Options:* compare greedy vs. stochastic eval (below), and add a small aux loss or diagnostic on action diversity.
  - The real fix is making the curriculum require precise, low-apex jumps: narrow ledges under ceilings, which the official tower has.
- **R3 — Reward scale.** Progress (~12.5 per T1 tower) plus chunk bonuses (~2–3) and a summit bonus (20). `vf_loss` rose from 0.003 to 0.29 as the return scale grew, and nothing normalizes it. With taller towers (T4 progress ≈ 85) the critic targets will grow ~7×.
  - *Fix:* use running return normalization or a PopArt-style value head before going multi-tier.
- **R4 — Contaminated metric.** `ep_return` adds the bootstrap value: `rew[t_ids] += γ·v_boot` runs *before* `ep_return += rew`. So `ep_return_mean` mixes real returns with critic estimates for truncated episodes. Log the raw return separately.

### 3.3 PPO hyperparameters and observability

- **P1 — Too few gradient steps.** B=4096, T=64 gives 262k samples per update. `max_frames_per_mb=16384` means 16 minibatches, and `ppo_epochs=1` means **16 Adam steps per update**, about 5.3k steps for the whole CUDA run.
  - CNN FLOPs per epoch don't depend on minibatch count. So **48–64 minibatches (~4–5k frames each) gives 3–4× more policy-improvement steps at roughly the same `t_ppo`.** Expect some extra GRU-segmentation and launch overhead.
  - *Guard:* log `approx_kl`/`clipfrac` and use KL early-stopping (target ~0.01–0.02).
- **P2 — Blind training.** There is no `approx_kl`, `clipfrac`, `explained_variance`, value/return scale, grad norm, or per-tier episode length or *fall rate* in `metrics_row`. These cost nothing (a few `.item()` calls per update) and are the first things to check when win rate plateaus.
- **P3 — LR.** A constant 3e-4 with grad clip 0.5 at minibatch size 16k is probably *under*-stepping. Re-check after adding KL logging, before tuning anything else.

### 3.4 Procgen fidelity and the verifier

- **G1 — Special-tile density gap** (measured, per 100 rows):

  | | water | fireplace | **freezer** | cloud | spring |
  |---|---:|---:|---:|---:|---:|
  | Official | 24.2 | 3.6 | **43.6** | 34.6 | 2.7 |
  | Procgen T2 | 23.3 | 0.4 | 0.9 | 21.4 | 1.4 |
  | Procgen T3 | 14.1 | 1.1 | 6.1 | 33.9 | 1.5 |
  | Procgen T4 | 16.5 | 0.9 | **5.5** | 27.1 | 1.1 |

  Freezers are the official tower's defining mechanic. The obvious usage pattern (freezer strips on top of ledges, forcing a frozen slide off the edge) doesn't exist as a generator primitive. `freeform.py` places single freezers at `nxt_r-2`; `freezer_combo` is one of 9 archetypes.
- **G2 — The verifier is a grid heuristic, not physics.** `verify_chunk` uses `max_up=5`, `max_dx_jump=7` (up to 9 for drops) and a parabolic `_arc_clear`. It ignores:
  - the 4 px player width at ledge edges and the near-limit 40/45 px hops;
  - the **global freeze cycle**: a 5 s slide at 100 px/s off narrow ledges;
  - **time-to-solve** vs. episode budget.

  Because of this you can't tell how much of the 80% T1 failure rate is unsolvable or too-slow levels vs. policy weakness. Archetype pass rates of 50–85% (ISSUES table) show how near-infeasible many raw samples are, and false positives probably exist too.
  - *Fix:* write a **sim-based oracle**, e.g. beam/BFS over macro-actions (hold-dir × jump-hold-duration ∈ {0, 2, 4, 6, 9, 12} frames) running batched in `ALTTCOBatchEnv`. Use it to (a) measure the heuristic's false-positive rate on ~1k chunks and (b) record a **par time per tower**. Par time then gives you both a principled timeout (C1) and a speedrun reward.
- **G3 — Archetype metric is conflated with tier.** `archetype_win_rates` credits a whole *tower* to every archetype in it, across all tiers. `platform_climb = 0.0` and `shaft_climb = 0.086` mostly reflect which T1 val towers happened to win (3 of 10). Track **per-chunk crossing rate per archetype**; `chunk_ys` already exists.
- **G4 — Seed-space hygiene (minor leakage risk).** Worker seeds are arithmetic progressions (`AsyncTowerProducer._seed_counter += 17`, starting at `seed+5000+31·upd+100003`; init pool `seed+101·upd+9001+37·k`). The val suite is `ProceduralTowerGenerator(seed=999991)` generating tiers in sequence. At ~650 towers per update, a progression could eventually land exactly on 999991 and reproduce val T1 towers. Use `np.random.SeedSequence(...).spawn()` with disjoint train/val/eval salts.

### 3.5 Eval setup

- **E1 — Single greedy rollout as the official metric.** Consecutive evals swing 1.43% ↔ 7.11%, and `best_official_sim.pt` is the max of this noise. *Fix:* run K=16–32 rollouts (stochastic plus greedy) in one batch (B=32 is trivial). Report median/mean progress, P(reach height h) for h ∈ {50, 100, 200 tiles}, and best.
- **E2 — Test-set selection.** Saving and promoting checkpoints by official PB, and steering the project by that PB, slowly turns the held-out tower into a tuning set. Select on val (expanded, below) and *report* the official number. Keep a hard rule: no hyperparameter change is justified by the official number alone.
- **E3 — Sim vs. Godot horizons differ.** Sim uses 180 s with a 25 s stall exit (`eval_stall_patience_s=25.0`); Godot uses 90 s with no stall exit. Unify them. Note the 25 s stall exit is shorter than one freeze cycle plus recovery, so the official metric is effectively "one life".
- **E4 — Val suite too small and purely in-distribution.** 10 T1 towers means 10% granularity. Make it 32–64 per tier. Add an **OOD val set**: generator variants with held-out parameter ranges (wider ledges, denser freezer strips, longer sections), plus a few **human-designed (not human-played)** test towers in the official style. Human-built levels don't violate the "no human gameplay data" rule.
- **E5 — Use the replay tool.** Every Godot eval already saves `actions`. Add my open-loop replay as a regression test (sim best_y vs. Godot best_y within 1 px up to the first fall). Store the trajectory from frame 0, not just `traj[-400:]`.

### 3.6 Sim items to verify (not confirmed bugs)

- **S1 — Unconditional upward ejection.** At the end of `_move_and_slide`, any overlap with a solid tile ejects the player to the **top** of the overlapping tile (`eject_y = min(ty0) − hh`). That covers a cloud reforming around the player, water freezing around the player, or a corner clip into a ceiling. Godot's depenetration is minimum-translation and can push down or sideways. This could become a learnable **"elevator through a 1-tile ceiling/cloud"** exploit that won't transfer. Add a Godot parity test: jump into a poofed cloud and stay inside as it reforms, with a 1-tile cloud ceiling.
- **S2 — AABB vs. capsule.** The sim uses a 4×12 AABB. Godot uses a capsule with rounded 2 px end caps, which matters at ledge corners. Today's tolerance (≤4 px over 12 s) is half a tile, and official-tower hops have ~5 px of apex margin. The best_y match suggests this is fine in practice, but tighten the parity spec for the corner-landing scenarios the official tower uses (5-tile hop onto a 2-wide ledge).
- **S3 — Game-mechanics check.** The goal statement mentions "wall-jumps", but `player.gd`, as encoded in the sim spec, has **no wall-jump**; only frozen-slide wall bounces. I found no wall-jump reference in `src/` or `player.gd`. Make sure nobody designs curricula around a mechanic the game doesn't have.

---

## 4. What Should Be Done Differently (strategy)

### 4.1 Replace the "height ladder" with mid-tower starts on full-distribution towers
The obs is translation-invariant, with no global coordinates, so **starting the agent at a random chunk boundary of a tall tower is indistinguishable from a fresh spawn.** Concretely:
- Always generate T3/T4-style towers (all mechanics, official-like densities). Spawn at a random `chunk_ys` row on a verified standing cell, with a short budget (e.g. "climb the next 2–4 chunks" in ~30 steps/tile). Randomize the freeze phase, which you already do.
- That gives you short episodes (good credit assignment, cheap resets) **and** full mechanic exposure from update 1. Run a fraction (10–20%) of episodes from the true bottom with long budgets to learn endurance and fall recovery.
- Then add **Prioritized Level Replay (PLR)** / ACCEL-style unsupervised environment design. Keep a buffer of (tower, start-chunk) pairs scored by positive value loss or regret, and replay them about 50% of the time. This is the best-supported recipe for procgen zero-shot generalization, and it replaces the brittle 80% gate.

### 4.2 Make procgen look like ALTTCO's *grammar*, not its layout
- Add primitives the official tower obviously uses:
  - **freezer strips on top of platforms**, forcing a frozen slide off the edge that you plan for;
  - **sparse floating micro-ledges** (2–5 wide) at near-maximum 5-tile vertical spacing;
  - **wide horizontal blocks to path around**;
  - fireplace "safe rooms" before cloud and water sequences.
- Match *aggregate statistics* (tile densities per 100 rows, ledge-width and vertical-gap histograms) and **write down** that this is the only information taken from `level.tscn`. You already use its width and tile counts, so make the policy explicit.
- Add **width/layout randomization** (56–72 tiles, asymmetric walls) so the agent can't memorize wall distances.

### 4.3 Sample-efficiency vs. FPS
- You're at ~80% of L4 memory bandwidth in PPO (v5 §5.4 math). Pure-FPS work (v5's compile/fusion, +15–25%) has a much lower ceiling than **learning per sample**: curriculum fixes (C1/C3/4.1), more optimizer steps (P1) and better data (PLR). Prioritize those.
- If you want a cheap FPS win anyway, the encoder dominates. Try a **stride-2 first conv instead of conv + 3×3 maxpool at 33×33**, or cnn_widths (16, 32, 32) **at a fresh start** paired with the new curriculum. You need a fresh run anyway (see P0), so there's no "preserve weights" argument.
- Cut eval overhead (31–37 s per 20 updates, about 13% of wall clock) by running a smaller, batched, multi-seed official eval every 40 updates and the full val every 80.

### 4.4 Architecture and auxiliary signals
- The current CNN+GRU is adequate. Add cheap **auxiliary heads** on the GRU output, which help a lot in sparse platformers:
  - predict next-step Δy/Δx and `on_floor` (a dynamics model);
  - predict *time-to-freeze-landing*, or "will I be on a floor when frozen in k steps";
  - predict return-to-go in tiles (a distributional value).
- Consider **frame-0 look-ahead**: the official tower needs route planning around blocks wider than the ±16-tile window. A wider but cheaper second view (e.g. a 2×-downsampled 65×65 solid-only channel) is cheap and stays pure sight-reading.

### 4.5 From completion to speedrunning
- First reach reliable completion with loose, height-proportional budgets. Then speedrun via a **time-limit curriculum**: shrink budget/par per tier, add a per-step cost, and give a **par-relative summit bonus** where par comes from the sim oracle (G2), not `0.45·ep_max_steps`.
- Stay at 30 Hz until official completion is reliable. A 60 Hz fine-tune is the last 5–10%, not the bottleneck.
- Speedrunning the held-out tower "without training on it" can only improve through general skill. Measure it as the **distribution of completion times over K seeded stochastic rollouts**, never one lucky greedy run.

---

## 5. Prioritized Recommendations (impact per L4-hour)

### P0 — do before v5 or any more GPU hours (≈1–2 days of dev, no GPU)
1. **Fix horizons (C1/C2):** make episode and val budgets height-proportional and generous (~2× the official pace, plus an allowance per freeze cycle). Remove the 0.55× initial stagger floor. Make the val budgets identical.
2. **Mid-tower starts on full-mechanic towers (4.1)** in place of the T1-only frontier. At minimum, sample tiers uniformly (or by progress) instead of the 80% hard gate.
3. **Add PPO diagnostics (P2):** `approx_kl`, `clipfrac`, `explained_variance`, grad norm, raw episode return, per-tier fall rate and episode length.
4. **Raise minibatch count to 48–64 at `ppo_epochs=1` (P1)**, with a KL early-stop. That's ~3–4× more policy-improvement steps at roughly the same wall-clock.
5. **Fix entropy-schedule persistence (C4):** hold ent_coef ≈ 0.01 until the curriculum is past T2-equivalent.
6. **Multi-seed official eval and val-based selection (E1/E2/E3):** K≥16 rollouts, identical horizons in sim and Godot, `best_*` chosen on val only.
7. **Fresh run.** The current weights are a T1 jump-spammer with annealed entropy, and the obs/curriculum changes above make a restart cheap compared to fighting that prior. Keep `latest.pt` as a baseline.

### P1 — next (first 3–6 L4-hours on the new setup)
1. **Procgen grammar upgrade (G1, 4.2):** freezer-strip-on-ledge, micro-ledge ladders, block-around paths, official-like aggregate densities, width randomization.
2. **Sim-based oracle verifier and par times (G2)** to measure false positives, set timeouts and drive the speed reward.
3. **Potential-based height shaping plus higher γ (R1)**, and **return normalization / PopArt (R3)** before training on tall towers.
4. **PLR / regret-prioritized level replay (4.1).**
5. **Larger and OOD val suite (E4)** including a few human-designed official-style towers; **per-chunk archetype metrics (G3).**
6. **Parity probes S1/S2** (cloud-reform ejection, capsule corner landings) and the **tape-replay regression test (E5).**

### P2 — later or opportunistic
1. Auxiliary dynamics/freeze-prediction heads and the wide low-res second view (4.4).
2. Encoder speedups: stride-2 stem or (16, 32, 32) widths, plus compile fusion (v5 §5.4 item 3).
3. Speed curriculum (shrinking budgets, oracle-par bonus), and the 60 Hz fine-tune once official completion is reliable.
4. Seed-space hygiene via `SeedSequence` with disjoint salts (G4). Fix the `ep_return` bootstrap contamination (R4).
5. **v5 dashboard UX** (countdown, GPU card): fine to do, but it has ~zero effect on the goal. Don't let it delay P0.

> [!IMPORTANT]
> The cheapest high-impact change is **P0.1 + P0.2**. Today the agent can't legally "pass" T1 without near-expert pace, so it never sees a single freezer, cloud or water tile, and those make up most of the official tower's special tiles.

---

### Appendix — files reviewed
`PLAN.md`, `ISSUES.md`, `plans/01`, `02`, `03`, `08`; `src/alttco_zs/config.py`, `colab_runner.py`; `sim/constants.py`, `env_batch.py`, `domain_rand.py`, `level_batch.py`; `procgen/generator.py`, `freeform.py`, `verifier.py` (and `archetypes.py`/`chunk.py` via grep); `model/network.py`; `train/ppo.py`, `curriculum.py`; `eval/sim_eval.py`, `godot_eval.py`; plus `data/official_level.npz`, `data/val_suite.npz`, `runs/metrics.jsonl`, `evals/*` (summarized via scripts only).
