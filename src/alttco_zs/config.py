"""Central configuration and filesystem paths for alttco-zs.

ALTTCO/ is strictly read-only and referenced via ALTTCO_GAME_DIR
(defaulting locally to ../ALTTCO TAS/ALTTCO).
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALTTCO_GAME_DIR = Path(
    os.environ.get(
        "ALTTCO_GAME_DIR",
        str(PROJECT_ROOT.parent / "ALTTCO TAS" / "ALTTCO"),
    )
).resolve()

WORK_DIR = PROJECT_ROOT / ".work"
GAME_EVAL_DIR = WORK_DIR / "game_eval"
DATA_DIR = PROJECT_ROOT / "data"
OFFICIAL_LEVEL_PATH = DATA_DIR / "official_level.npz"
VAL_SUITE_PATH = DATA_DIR / "val_suite.npz"
VAL_OOD_PATH = DATA_DIR / "val_ood.npz"

CHECKPOINTS_DIR = Path(os.environ.get("ALTTCO_ZS_CHECKPOINTS_DIR", str(PROJECT_ROOT / "checkpoints"))).resolve()
RUNS_DIR = Path(os.environ.get("ALTTCO_ZS_RUNS_DIR", str(PROJECT_ROOT / "runs"))).resolve()
METRICS_PATH = RUNS_DIR / "metrics.jsonl"
STATUS_PATH = RUNS_DIR / "status.json"
REMOTE_STATUS_PATH = RUNS_DIR / "remote_status.json"
EVALS_DIR = Path(os.environ.get("ALTTCO_ZS_EVALS_DIR", str(PROJECT_ROOT / "evals"))).resolve()
EVALS_HISTORY_PATH = EVALS_DIR / "history.jsonl"

GODOT_BIN = os.environ.get("ALTTCO_GODOT_BIN", "/Applications/Godot.app/Contents/MacOS/Godot")
DASHBOARD_HOST = os.environ.get("ALTTCO_ZS_HOST", "0.0.0.0")
DASHBOARD_PORT = int(os.environ.get("ALTTCO_ZS_PORT", "8001"))

GODOT_OVERLAY_DIR = Path(__file__).resolve().parent / "eval" / "godot_overlay"


def ensure_dirs() -> None:
    """Create local runtime directories (never touches ALTTCO_GAME_DIR)."""
    for d in (DATA_DIR, CHECKPOINTS_DIR, RUNS_DIR, EVALS_DIR, WORK_DIR):
        d.mkdir(parents=True, exist_ok=True)
