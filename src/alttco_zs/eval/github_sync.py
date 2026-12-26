"""GitHub rolling runs-sync & runs-status branch helpers for Colab <-> Mac sync."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from ..config import CHECKPOINTS_DIR, METRICS_PATH, PROJECT_ROOT, REMOTE_STATUS_PATH

SYNC_BRANCH = "runs-sync"
STATUS_BRANCH = "runs-status"
SYNC_FILES = ("latest.pt", "best_val.pt", "best_official_sim.pt")

_RE_TOKEN_URL = re.compile(r"x-access-token:[^@\s]+")
_RE_GH_PAT = re.compile(r"github_pat_[^\s@'\"/?]+")
_RE_GHP = re.compile(r"ghp_[^\s@'\"/?]+")


def _run_git(args: list[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=check,
    )


def _sanitize_token(raw: str) -> tuple[str, str | None]:
    """Strip outer whitespace and reject multiline/whitespace-corrupted tokens without echoing them."""
    tok = (raw or "").strip()
    if not tok:
        return "", None
    if any(ch.isspace() for ch in tok):
        return "", (
            "GH_TOKEN contains a newline or whitespace (often caused by pasting twice). "
            "Clear the secret field (Cmd+A, Delete) and paste a single-line token."
        )
    return tok, None


def _redact_secrets(text: str, token: str = "") -> str:
    """Mask raw tokens and common GitHub token patterns from any error string."""
    out = text or ""
    if token:
        out = out.replace(token, "***")
        for line in token.splitlines():
            line_s = line.strip()
            if len(line_s) >= 8:
                out = out.replace(line_s, "***")
    out = _RE_TOKEN_URL.sub("x-access-token:***", out)
    out = _RE_GH_PAT.sub("github_pat_***", out)
    out = _RE_GHP.sub("ghp_***", out)
    return out


def has_git_remote(repo_root: Path = PROJECT_ROOT, remote: str = "origin") -> bool:
    if not (repo_root / ".git").exists():
        return False
    res = _run_git(["remote", "get-url", remote], cwd=repo_root, check=False)
    return res.returncode == 0 and bool(res.stdout.strip())


def get_remote_branch_sha(
    branch: str = SYNC_BRANCH,
    repo_root: Path = PROJECT_ROOT,
    remote: str = "origin",
) -> str | None:
    """Fast remote branch commit SHA check via git ls-remote (avoids downloading 45 MB .pt files)."""
    if not has_git_remote(repo_root, remote):
        return None
    res = _run_git(["ls-remote", remote, f"refs/heads/{branch}"], cwd=repo_root, check=False)
    if res.returncode != 0 or not res.stdout.strip():
        return None
    return res.stdout.strip().split()[0]


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, target)


def pull_runs_sync(
    repo_root: Path = PROJECT_ROOT,
    checkpoints_dir: Path = CHECKPOINTS_DIR,
    metrics_path: Path = METRICS_PATH,
    remote: str = "origin",
) -> dict[str, Any]:
    """Fetch rolling runs-sync branch and atomically write checkpoints + metrics.jsonl locally."""
    if not has_git_remote(repo_root, remote):
        return {"ok": False, "error": f"No git remote '{remote}' configured yet in {repo_root}"}

    fetch = _run_git(["fetch", remote, f"+{SYNC_BRANCH}:refs/remotes/{remote}/{SYNC_BRANCH}"], cwd=repo_root, check=False)
    if fetch.returncode != 0:
        return {"ok": False, "error": f"Could not fetch {remote}/{SYNC_BRANCH}: {_redact_secrets(fetch.stderr.strip())}"}

    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    pulled: list[str] = []
    for fname in (*SYNC_FILES, "metrics.jsonl", "sync_meta.json"):
        show = subprocess.run(
            ["git", "show", f"{remote}/{SYNC_BRANCH}:{fname}"],
            cwd=str(repo_root),
            capture_output=True,
        )
        if show.returncode == 0:
            out_p = metrics_path if fname == "metrics.jsonl" else (checkpoints_dir / fname)
            _atomic_write_bytes(out_p, show.stdout)
            pulled.append(fname)

    meta_path = checkpoints_dir / "sync_meta.json"
    sync_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return {"ok": True, "pulled": pulled, "sync_meta": sync_meta}


def pull_status_heartbeat(
    repo_root: Path = PROJECT_ROOT,
    status_path: Path = REMOTE_STATUS_PATH,
    metrics_path: Path | None = None,
    remote: str = "origin",
) -> dict[str, Any]:
    """Fetch lightweight runs-status/status.json (+ optional metrics.jsonl) without touching .pt checkpoints."""
    if not has_git_remote(repo_root, remote):
        return {"ok": False, "error": f"No git remote '{remote}' configured"}
    fetch = _run_git(
        ["fetch", remote, f"+{STATUS_BRANCH}:refs/remotes/{remote}/{STATUS_BRANCH}"],
        cwd=repo_root,
        check=False,
    )
    if fetch.returncode != 0:
        return {"ok": False, "error": f"No {STATUS_BRANCH} branch yet"}
    show = subprocess.run(
        ["git", "show", f"{remote}/{STATUS_BRANCH}:status.json"],
        cwd=str(repo_root),
        capture_output=True,
    )
    if show.returncode != 0:
        return {"ok": False, "error": f"No status.json on {STATUS_BRANCH}"}
    _atomic_write_bytes(status_path, show.stdout)
    metrics_updated = False
    if metrics_path is not None:
        m_show = subprocess.run(
            ["git", "show", f"{remote}/{STATUS_BRANCH}:metrics.jsonl"],
            cwd=str(repo_root),
            capture_output=True,
        )
        if m_show.returncode == 0 and m_show.stdout:
            _atomic_write_bytes(metrics_path, m_show.stdout)
            metrics_updated = True
    try:
        data = json.loads(show.stdout.decode("utf-8"))
    except Exception as e:
        return {"ok": False, "error": f"Invalid status.json: {e}"}
    return {"ok": True, "status": data, "metrics_updated": metrics_updated}


def _prepare_push_url(repo_root: Path, remote: str, token_env: str) -> tuple[str, str, str | None]:
    remote_url = _run_git(["remote", "get-url", remote], cwd=repo_root).stdout.strip()
    raw_token = os.environ.get(token_env, "")
    token, tok_err = _sanitize_token(raw_token)
    if tok_err:
        return "", "", tok_err
    if remote_url.startswith("https://") and not token:
        return "", "", f"{token_env} is not set"
    push_url = remote_url
    if token and remote_url.startswith("https://"):
        push_url = remote_url.replace("https://", f"https://x-access-token:{token}@", 1)
    return push_url, token, None


def verify_push_access(
    repo_root: Path = PROJECT_ROOT,
    remote: str = "origin",
    token_env: str = "GH_TOKEN",
) -> dict[str, Any]:
    """Non-destructive dry-run write check for runs-sync (catches missing Contents: Write in ~2s)."""
    if not has_git_remote(repo_root, remote):
        return {"ok": False, "error": f"No git remote '{remote}' configured"}

    push_url, token, err = _prepare_push_url(repo_root, remote, token_env)
    if err:
        return {"ok": False, "error": err}

    with tempfile.TemporaryDirectory(prefix="alttco_zs_preflight_") as td:
        stage = Path(td)
        _run_git(["init", "-b", SYNC_BRANCH], cwd=stage)
        _run_git(["config", "user.name", "alttco-zs-bot"], cwd=stage)
        _run_git(["config", "user.email", "noreply@alttco-zs.local"], cwd=stage)
        _run_git(["commit", "--allow-empty", "-m", "preflight write check"], cwd=stage)
        res = _run_git(
            ["push", "--dry-run", "--force", push_url, f"{SYNC_BRANCH}:{SYNC_BRANCH}"],
            cwd=stage,
            check=False,
        )
        if res.returncode != 0:
            return {"ok": False, "error": f"Write preflight failed: {_redact_secrets(res.stderr.strip(), token)}"}

    return {"ok": True, "remote": remote, "branch": SYNC_BRANCH}


def push_status_heartbeat(
    status_data: dict[str, Any],
    remote: str = "origin",
    token_env: str = "GH_TOKEN",
    repo_root: Path = PROJECT_ROOT,
    metrics_path: Path | None = None,
) -> dict[str, Any]:
    """Squash-publish tiny status.json (+ optional ~50 KB metrics.jsonl) onto orphan runs-status branch (<0.5s)."""
    if not has_git_remote(repo_root, remote):
        return {"ok": False, "error": f"No git remote '{remote}' configured"}

    push_url, token, err = _prepare_push_url(repo_root, remote, token_env)
    if err:
        return {"ok": False, "error": err}

    with tempfile.TemporaryDirectory(prefix="alttco_zs_status_") as td:
        stage = Path(td)
        _run_git(["init", "-b", STATUS_BRANCH], cwd=stage)
        _run_git(["config", "user.name", "alttco-zs-bot"], cwd=stage)
        _run_git(["config", "user.email", "noreply@alttco-zs.local"], cwd=stage)
        (stage / "status.json").write_text(json.dumps(status_data, indent=2), encoding="utf-8")
        files = ["status.json"]
        if metrics_path is not None and Path(metrics_path).exists():
            shutil.copy2(metrics_path, stage / "metrics.jsonl")
            files.append("metrics.jsonl")
        _run_git(["add", *files], cwd=stage)
        _run_git(["commit", "-m", f"status: {status_data.get('state', '?')}"], cwd=stage)
        res = _run_git(["push", "--force", push_url, f"{STATUS_BRANCH}:{STATUS_BRANCH}"], cwd=stage, check=False)
        if res.returncode != 0:
            return {"ok": False, "error": f"Status push failed: {_redact_secrets(res.stderr.strip(), token)}"}

    return {"ok": True, "branch": STATUS_BRANCH, "state": status_data.get("state"), "files": files}


def push_runs_sync(
    checkpoints_dir: Path = CHECKPOINTS_DIR,
    metrics_path: Path = METRICS_PATH,
    remote: str = "origin",
    token_env: str = "GH_TOKEN",
    repo_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Squash-publish checkpoints & metrics.jsonl onto orphan runs-sync branch."""
    if not has_git_remote(repo_root, remote):
        return {"ok": False, "error": f"No git remote '{remote}' configured"}

    remote_url = _run_git(["remote", "get-url", remote], cwd=repo_root).stdout.strip()
    raw_token = os.environ.get(token_env, "")
    token, tok_err = _sanitize_token(raw_token)
    if tok_err:
        return {"ok": False, "error": tok_err}
    push_url = remote_url
    if token and remote_url.startswith("https://"):
        push_url = remote_url.replace("https://", f"https://x-access-token:{token}@", 1)

    with tempfile.TemporaryDirectory(prefix="alttco_zs_push_") as td:
        stage = Path(td)
        _run_git(["init", "-b", SYNC_BRANCH], cwd=stage)
        _run_git(["config", "user.name", "alttco-zs-bot"], cwd=stage)
        _run_git(["config", "user.email", "noreply@alttco-zs.local"], cwd=stage)

        copied: list[str] = []
        for fname in SYNC_FILES:
            src = checkpoints_dir / fname
            if src.exists():
                shutil.copy2(src, stage / fname)
                copied.append(fname)
        if metrics_path.exists():
            shutil.copy2(metrics_path, stage / "metrics.jsonl")
            copied.append("metrics.jsonl")
        if not copied:
            return {"ok": False, "error": "No checkpoints or metrics.jsonl found to push"}

        meta: dict[str, Any] = {"files": copied}
        if metrics_path.exists():
            lines = [ln for ln in metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                parsed = []
                for ln in lines:
                    try:
                        parsed.append(json.loads(ln))
                    except Exception:
                        continue
                if parsed:
                    last = parsed[-1]
                    meta["last_update"] = last.get("update")
                    meta["total_env_steps"] = last.get("total_env_steps")
                    off_rows = [r for r in parsed if "sim_official_progress_pct" in r]
                    comp_rows = [r for r in off_rows if r.get("sim_official_completed")]
                    meta["best_sim_official_progress_pct"] = max(
                        (float(r.get("sim_official_progress_pct", 0.0)) for r in off_rows),
                        default=0.0,
                    )
                    meta["best_sim_official_completed"] = bool(comp_rows)
                    meta["best_sim_official_time_s"] = (
                        min(float(r.get("sim_official_time_s", 999.0)) for r in comp_rows) if comp_rows else None
                    )
        (stage / "sync_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        _run_git(["add", "."], cwd=stage)
        _run_git(["commit", "-m", f"runs-sync update {meta.get('last_update', '?')}"], cwd=stage)
        res = _run_git(["push", "--force", push_url, f"{SYNC_BRANCH}:{SYNC_BRANCH}"], cwd=stage, check=False)
        if res.returncode != 0:
            return {"ok": False, "error": f"Push failed: {_redact_secrets(res.stderr.strip(), token)}"}

    return {"ok": True, "pushed": copied, "sync_meta": meta}
