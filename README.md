# ALTTCO Zero-Shot Level-Beater AI (`alttco-zs`)

A **100% pure from-scratch, Frame-0 zero-shot sight-reading AI** for *ALTTCO*. Trained exclusively on procedurally generated vertical towers with matching Godot physics and puzzle style — **no human data, no global `(x, y)` coordinates, no BFS GPS at test time, and never trained on the official tower (`ALTTCO/scenes/level.tscn`).**

## Quickstart (Mac)

```bash
cd "/Users/ari/Documents/Team Diode/TAS/ALTTCO zero-shot"
uv sync
uv run alttco-zs info
```

### Export official geometry (read-only) & build unseen val suite
```bash
uv run alttco-zs export-official
uv run alttco-zs build-val-suite
uv run alttco-zs inspect-chunks --tier 4 --out evals/chunk_sheet.png
```

### Train locally (Mac MPS prototype)
```bash
uv run alttco-zs train --num-envs 64 --rollout-len 64 --total-updates 50 --eval-every 10
```

### Evaluate zero-shot (In-Sim & Authentic Real Godot)
```bash
uv run alttco-zs eval-sim --checkpoint checkpoints/latest.pt
uv run alttco-zs eval-godot --checkpoint checkpoints/latest.pt --max-seconds 60
```

### Launch Dashboard & Infinite Tower Live Demo (Port `8001`)
```bash
uv run alttco-zs dashboard
# Open http://localhost:8001
```
Completely isolated from the specialist TAS dashboard on port `8000` and strictly read-only against `ALTTCO_GAME_DIR` (defaults to `../ALTTCO TAS/ALTTCO`).

### Run tests
```bash
uv run pytest -v
```

## Colab GPU Training (GitHub `runs-sync`, no Google Drive)
1. Push this repo (public `alttco-zs`) to GitHub. `.gitignore` ensures `ALTTCO/` assets, `.work/`, `runs/`, `evals/`, and local checkpoints never enter `main`.
2. Add a fine-grained token (`contents: write` scoped strictly to `alttco-zs`) in Colab Secrets as `GH_TOKEN`.
3. Open [notebooks/colab_train.ipynb](notebooks/colab_train.ipynb), set `REPO_URL`, and run all cells on a T4 / L4 / A100 GPU.
4. On your Mac dashboard (`http://localhost:8001`), click **Pull runs-sync** or enable **Auto-eval Real Godot on new sim PB**.

## Project Layout
- `PLAN.md` & `plans/` — Master & phase design plans
- `src/alttco_zs/sim/` — Vectorized PyTorch ALTTCO physics clone (`MPS` + `CUDA` + `CPU`)
- `src/alttco_zs/procgen/` — 70/30 hybrid chunk generator, solvability verifier, `InfiniteTowerStreamer`, PNG visualizer
- `src/alttco_zs/model/` — IMPALA-style residual CNN + 256-dim GRU (`~1.29M` params)
- `src/alttco_zs/train/` — `30 Hz` Recurrent PPO + automatic curriculum & speed ramp
- `src/alttco_zs/eval/` — Fast in-sim eval, real-Godot closed-loop Frame-0 eval, GitHub `runs-sync` helper
- `src/alttco_zs/dashboard/` — Standalone port `8001` web dashboard & Infinite Tower live demo
