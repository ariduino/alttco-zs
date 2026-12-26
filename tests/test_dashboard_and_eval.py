"""Phase 4 tests: FastAPI dashboard routes, chunk preview PNG, Infinite Tower demo, real-Godot eval."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from alttco_zs.config import CHECKPOINTS_DIR, GODOT_BIN
from alttco_zs.dashboard.server import app
from alttco_zs.eval.godot_eval import eval_official_godot
from alttco_zs.model.network import IMPALAGRUActorCritic, save_checkpoint
import pytest


def test_dashboard_routes_and_infinite_demo_http():
    client = TestClient(app)

    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "ALTTCO Zero-Shot" in r_idx.text
    assert "8001" in r_idx.text

    r_st = client.get("/api/status")
    assert r_st.status_code == 200
    assert r_st.json()["ok"] is True
    assert r_st.json()["decision_hz"] == 30

    r_met = client.get("/api/metrics")
    assert r_met.status_code == 200
    assert "rows" in r_met.json()

    r_ev = client.get("/api/evals")
    assert r_ev.status_code == 200
    assert "rows" in r_ev.json()

    r_png = client.get("/api/chunks/preview.png?seed=7&tier=4&scale=2")
    assert r_png.status_code == 200
    assert r_png.headers["content-type"] == "image/png"
    assert r_png.content.startswith(b"\x89PNG")

    # Infinite tower demo HTTP reset + step
    r_rst = client.post("/api/infinite/reset?seed=99&tier=1&escalating=true")
    assert r_rst.status_code == 200
    d0 = r_rst.json()
    assert "solid" in d0 and "special" in d0 and d0["width"] == 66

    r_step = client.post("/api/infinite/step")
    assert r_step.status_code == 200
    d1 = r_step.json()
    assert d1["step"] == 1
    assert "altitude_tiles" in d1 and "freeze_time_left" in d1


def test_infinite_demo_websocket():
    client = TestClient(app)
    with client.websocket_connect("/ws/infinite") as ws:
        msg0 = ws.receive_json()
        assert "solid" in msg0 and msg0["width"] == 66
        msg1 = ws.receive_json()
        assert "x" in msg1 and "y" in msg1


@pytest.mark.skipif(not Path(GODOT_BIN).exists(), reason="Godot binary not available")
def test_real_godot_closed_loop_eval_smoke(tmp_path: Path):
    ckpt = CHECKPOINTS_DIR / "latest.pt"
    if not ckpt.exists():
        ckpt = tmp_path / "dummy.pt"
        save_checkpoint(ckpt, IMPALAGRUActorCritic(), meta={"update": 0})
    rep = eval_official_godot(ckpt, max_seconds=3.0, save_report=False)
    assert rep["frames"] >= 170
    assert 0.0 <= rep["progress_pct"] <= 100.0
    assert len(rep["actions"]) >= 80


def test_mobile_monitor_and_lan_readonly_guard():
    # Loopback client retains full Control Center access & gets LAN monitor URL
    local_client = TestClient(app)
    r_mon = local_client.get("/monitor")
    assert r_mon.status_code == 200
    assert "READ-ONLY PHONE" in r_mon.text
    assert "/api/sync/pull" not in r_mon.text
    assert "/api/eval/godot" not in r_mon.text
    assert "/api/watcher/toggle" not in r_mon.text
    assert "/api/infinite/reset" not in r_mon.text

    r_st = local_client.get("/api/status")
    assert r_st.status_code == 200
    st = r_st.json()
    assert "lan_ip" in st
    assert "lan_monitor_url" in st
    assert st["dashboard_port"] == 8001

    # Simulated phone / non-loopback LAN client is strictly read-only
    lan_client = TestClient(app, client=("192.168.1.50", 54321))
    r_root = lan_client.get("/")
    assert r_root.status_code == 200
    assert "READ-ONLY PHONE" in r_root.text
    assert lan_client.get("/monitor").status_code == 200
    assert lan_client.get("/api/status").status_code == 200
    assert lan_client.get("/api/metrics").status_code == 200

    for ep in (
        "/api/sync/pull",
        "/api/eval/godot",
        "/api/watcher/toggle?enabled=true",
        "/api/infinite/reset",
        "/api/infinite/step",
    ):
        r_blk = lan_client.post(ep)
        assert r_blk.status_code == 403, f"Expected 403 for LAN POST {ep}, got {r_blk.status_code}"
