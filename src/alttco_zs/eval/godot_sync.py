"""Read-only mirror from ALTTCO_GAME_DIR into .work/game_eval/ for zero-shot Godot eval.

ALTTCO/ is strictly read-only: this module only reads from ALTTCO_GAME_DIR and writes
all patched scripts and harness scenes into .work/game_eval/ (gitignored).
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

from ..config import ALTTCO_GAME_DIR, GAME_EVAL_DIR, GODOT_OVERLAY_DIR, WORK_DIR

META_PATH = GAME_EVAL_DIR / ".zs_sync_meta.json"
PATCH_VERSION = 1


def _compute_core_hash(game_dir: Path) -> str:
    h = hashlib.sha256()
    for rel in ("scenes/level.tscn", "scripts/player.gd", "scripts/game_end.gd", "scripts/speedrun_timer.gd"):
        p = game_dir / rel
        if p.exists():
            h.update(rel.encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _patch_project_godot(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"^window/size/mode=\d+", "window/size/mode=0", text, flags=re.MULTILINE)
    if "worker_pool/max_threads=" in text:
        text = re.sub(r"^worker_pool/max_threads=\d+", "worker_pool/max_threads=1", text, flags=re.MULTILINE)
    elif "[threading]" in text:
        text = text.replace("[threading]", "[threading]\nworker_pool/max_threads=1", 1)
    else:
        text = text.rstrip() + "\n\n[threading]\n\nworker_pool/max_threads=1\n"
    path.write_text(text, encoding="utf-8")


def _patch_player_gd(path: Path) -> None:
    src = path.read_text(encoding="utf-8")
    if "zs_use_virtual_input" in src:
        return

    replacements = [
        ('Input.is_action_just_pressed("jump")', "_zs_just_pressed_jump()"),
        ('Input.is_action_just_released("jump")', "_zs_just_released_jump()"),
        ('Input.get_axis("left", "right")', "_zs_get_axis_lr()"),
    ]
    for old, new in replacements:
        if old not in src:
            raise ValueError(f"Expected `{old}` in player.gd")
        src = src.replace(old, new)

    hook_vars = """var can_move = true

# --- alttco-zs eval overlay hooks ---
var zs_use_virtual_input: bool = false
var zs_mask: int = 0
var zs_prev_mask: int = 0
var zs_in_fireplace: bool = false

func _zs_just_pressed_jump() -> bool:
\tif zs_use_virtual_input:
\t\treturn ((zs_mask & 4) != 0) and ((zs_prev_mask & 4) == 0)
\treturn Input.is_action_just_pressed("jump")

func _zs_just_released_jump() -> bool:
\tif zs_use_virtual_input:
\t\treturn ((zs_mask & 4) == 0) and ((zs_prev_mask & 4) != 0)
\treturn Input.is_action_just_released("jump")

func _zs_get_axis_lr() -> float:
\tif zs_use_virtual_input:
\t\tvar l := 1.0 if (zs_mask & 1) != 0 else 0.0
\t\tvar r := 1.0 if (zs_mask & 2) != 0 else 0.0
\t\treturn r - l
\treturn Input.get_axis("left", "right")
# --- end alttco-zs eval overlay hooks ---"""

    if "var can_move = true" not in src:
        raise ValueError("Expected `var can_move = true` in player.gd")
    src = src.replace("var can_move = true", hook_vars, 1)

    src = src.replace(
        "func fireplace_entered():\n\tif is_frozen:",
        "func fireplace_entered():\n\tzs_in_fireplace = true\n\tif is_frozen:",
        1,
    )
    src = src.replace(
        "func fireplace_left():\n\tfreeze_timer.start(UNFROZEN_TIME)",
        "func fireplace_left():\n\tzs_in_fireplace = false\n\tif is_inside_tree():\n\t\tfreeze_timer.start(UNFROZEN_TIME)",
        1,
    )
    path.write_text(src, encoding="utf-8")


def _patch_game_end_gd(path: Path) -> None:
    src = path.read_text(encoding="utf-8")
    if "zs_completed" in src:
        return
    src = src.replace(
        "@export var timer:Control",
        "@export var timer:Control\nvar zs_completed: bool = false",
        1,
    )
    src = src.replace(
        '\tif body.has_method("game_over"):\n',
        '\tif body.has_method("game_over"):\n\t\tzs_completed = true\n',
        1,
    )
    src = src.replace(
        '\tget_tree().change_scene_to_file("res://scenes/main_menu.tscn")',
        '\tif not get_tree().has_meta("zs_disable_scene_change"):\n\t\tget_tree().change_scene_to_file("res://scenes/main_menu.tscn")',
        1,
    )
    path.write_text(src, encoding="utf-8")


def sync_overlay_only() -> Path:
    zs_dir = GAME_EVAL_DIR / "zs"
    zs_dir.mkdir(parents=True, exist_ok=True)
    if GODOT_OVERLAY_DIR.exists():
        for src in sorted(GODOT_OVERLAY_DIR.iterdir()):
            if src.is_file():
                shutil.copy2(src, zs_dir / src.name)
    return zs_dir


def sync_eval_project(game_dir: Path | None = None, force: bool = False) -> Path:
    """Mirror read-only ALTTCO_GAME_DIR into .work/game_eval/ with eval harnesses."""
    src_dir = (game_dir or ALTTCO_GAME_DIR).resolve()
    if not (src_dir / "project.godot").exists():
        raise FileNotFoundError(f"ALTTCO project.godot not found at {src_dir}")
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    core_hash = _compute_core_hash(src_dir)

    need_copy = force or not (GAME_EVAL_DIR / "project.godot").exists()
    if not need_copy and META_PATH.exists():
        try:
            meta = json.loads(META_PATH.read_text(encoding="utf-8"))
            if meta.get("core_hash") != core_hash or int(meta.get("patch_version", 0)) < PATCH_VERSION:
                need_copy = True
        except Exception:
            need_copy = True

    if need_copy:
        if GAME_EVAL_DIR.exists():
            shutil.rmtree(GAME_EVAL_DIR)

        def _ignore(_d: str, names: list[str]) -> set[str]:
            return {n for n in names if n == ".DS_Store"}

        shutil.copytree(src_dir, GAME_EVAL_DIR, ignore=_ignore, symlinks=False)
        _patch_project_godot(GAME_EVAL_DIR / "project.godot")
        _patch_player_gd(GAME_EVAL_DIR / "scripts" / "player.gd")
        _patch_game_end_gd(GAME_EVAL_DIR / "scripts" / "game_end.gd")
        META_PATH.write_text(
            json.dumps(
                {"core_hash": core_hash, "patch_version": PATCH_VERSION, "source": str(src_dir)},
                indent=2,
            ),
            encoding="utf-8",
        )

    sync_overlay_only()
    return GAME_EVAL_DIR


def count_game_files(game_dir: Path | None = None) -> int:
    root = (game_dir or ALTTCO_GAME_DIR).resolve()
    return sum(1 for p in root.rglob("*") if p.is_file())
