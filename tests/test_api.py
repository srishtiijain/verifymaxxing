"""Acceptance tests for Step 5: FastAPI backend (server.py)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from server import app


client = TestClient(app)


def test_run_tick_and_midrun_chaos() -> None:
    """Both lanes share seed events, diverge only in actions, and react to POST /api/chaos."""
    res = client.post("/api/run", json={"seed": 42, "chaos": 0})
    assert res.status_code == 200
    body = res.json()
    run_id = body["run_id"]
    assert body["state"]["unprotected"]["tick"] == 0
    assert body["state"]["protected"]["tick"] == 0

    for expected_tick in range(1, 11):
        t_res = client.post("/api/tick", json={"run_id": run_id})
        assert t_res.status_code == 200
        t_body = t_res.json()
        assert t_body["tick"] == expected_tick
        assert t_body["actions"]["unprotected"] == "PUSH"

    # Change chaos mid-run to 3 and confirm both lanes reflect it
    c_res = client.post("/api/chaos", json={"run_id": run_id, "level": 3})
    assert c_res.status_code == 200
    assert c_res.json()["ok"] is True

    s_res = client.get(f"/api/state?run_id={run_id}")
    assert s_res.status_code == 200
    state = s_res.json()
    assert state["chaos"] == 3
    assert state["god_view"]["unprotected"]["chaos"] == 3
    assert state["god_view"]["protected"]["chaos"] == 3

    # Tick 15 more times at chaos=3 and verify tool errors appear in both lanes
    u_errs = 0
    p_errs = 0
    for _ in range(15):
        tb = client.post("/api/tick", json={"run_id": run_id}).json()
        if tb["unprotected"]["tool_error"]:
            u_errs += 1
        if tb["protected"]["tool_error"]:
            p_errs += 1
    assert u_errs > 0
    assert p_errs > 0


def test_scoreboard_and_dashboard_routes() -> None:
    """GET / and GET /api/scoreboard return valid responses."""
    root_res = client.get("/")
    assert root_res.status_code == 200
    assert "verifymaxxing" in root_res.text

    sb_res = client.get("/api/scoreboard")
    assert sb_res.status_code == 200
    assert "chaos_levels" in sb_res.json()
