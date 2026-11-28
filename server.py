"""FastAPI backend serving two synchronized JobHuntEnv lanes and eval scoreboard (§4.5)."""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rl.verifymaxxing import DEFAULT_Q_PATH, load_q_table, select_action
from sim.env import JobHuntEnv

STATIC_DIR = ROOT_DIR / "static"
RESULTS_PATH = ROOT_DIR / "assets" / "results.json"

# Locked pitch seed (§6 Step 7, §7). Update after running: python rl/eval.py --find-pitch-seed
PITCH_SEED = 42

app = FastAPI(title="VERIFYMAXXING", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class RunRequest(BaseModel):
    seed: int = 42
    chaos: int = Field(default=0, ge=0, le=3)


class TickRequest(BaseModel):
    run_id: str


class ChaosRequest(BaseModel):
    run_id: str
    level: int = Field(ge=0, le=3)


class RunSession:
    """Holds synchronized unprotected and protected env instances for one demo run."""

    def __init__(self, run_id: str, seed: int, chaos: int, q_table: dict[str, list[float]]) -> None:
        self.run_id = run_id
        self.seed = seed
        self.chaos = chaos
        self.q_table = q_table
        self.unprotected = JobHuntEnv(seed=seed, chaos=chaos)
        self.protected = JobHuntEnv(seed=seed, chaos=chaos)
        self.unprotected_obs = self.unprotected.reset()
        self.protected_obs = self.protected.reset()
        self.last_events: dict[str, list[str]] = {"unprotected": [], "protected": []}
        self.last_actions: dict[str, str | None] = {"unprotected": None, "protected": None}

    def snapshot(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "seed": self.seed,
            "chaos": self.chaos,
            "pitch_seed": PITCH_SEED,
            "tick": max(self.unprotected.tick, self.protected.tick),
            "unprotected": self.unprotected_obs,
            "protected": self.protected_obs,
            "events": self.last_events,
            "actions": self.last_actions,
            "god_view": {
                "unprotected": self.unprotected.god_view(),
                "protected": self.protected.god_view(),
            },
        }


RUNS: dict[str, RunSession] = {}


def _get_q_table() -> dict[str, list[float]]:
    if DEFAULT_Q_PATH.exists():
        return load_q_table(DEFAULT_Q_PATH)
    return {}


def _get_run(run_id: str) -> RunSession:
    session = RUNS.get(run_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Unknown run_id: {run_id}")
    return session


@app.get("/")
def serve_dashboard() -> FileResponse:
    """Serve static/index.html."""
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.post("/api/run")
def create_run(req: RunRequest) -> dict[str, Any]:
    """Create two synchronized env instances (unprotected & protected) from the same seed."""
    run_id = "r" + uuid.uuid4().hex[:5]
    q_table = _get_q_table()
    session = RunSession(run_id=run_id, seed=req.seed, chaos=req.chaos, q_table=q_table)
    RUNS[run_id] = session
    snap = session.snapshot()
    return {
        "run_id": run_id,
        "pitch_seed": PITCH_SEED,
        "state": snap,
    }


@app.post("/api/tick")
def tick_run(req: TickRequest) -> dict[str, Any]:
    """Advance both lanes by one tick and return observations, events, and god_view."""
    session = _get_run(req.run_id)

    u_events: list[str] = []
    p_events: list[str] = []
    u_action: str | None = None
    p_action: str | None = None

    if not session.unprotected.done:
        u_action = "PUSH"
        session.unprotected_obs, _, _, u_info = session.unprotected.step(u_action)
        u_events = u_info.get("events", [])
        if any("tool_unavailable" in ev for ev in u_events):
            session.unprotected_obs["tool_error"] = True

    if not session.protected.done:
        p_action = select_action(session.q_table, session.protected_obs, epsilon=0.0)
        session.protected_obs, _, _, p_info = session.protected.step(p_action)
        p_events = p_info.get("events", [])
        if any("tool_unavailable" in ev for ev in p_events):
            session.protected_obs["tool_error"] = True

    session.last_events = {"unprotected": u_events, "protected": p_events}
    session.last_actions = {"unprotected": u_action, "protected": p_action}

    return {
        "run_id": session.run_id,
        "tick": max(session.unprotected.tick, session.protected.tick),
        "chaos": session.chaos,
        "unprotected": session.unprotected_obs,
        "protected": session.protected_obs,
        "events": session.last_events,
        "actions": session.last_actions,
        "god_view": {
            "unprotected": session.unprotected.god_view(),
            "protected": session.protected.god_view(),
        },
    }


@app.post("/api/chaos")
def set_chaos(req: ChaosRequest) -> dict[str, Any]:
    """Set chaos level on both lanes from the next tick onward."""
    session = _get_run(req.run_id)
    session.chaos = req.level
    session.unprotected.set_chaos(req.level)
    session.protected.set_chaos(req.level)
    return {"ok": True, "level": req.level}


@app.get("/api/state")
def get_state(run_id: str) -> dict[str, Any]:
    """Return full current snapshot for initial render or refresh."""
    session = _get_run(run_id)
    return session.snapshot()


@app.get("/api/scoreboard")
def get_scoreboard() -> JSONResponse:
    """Serve baked evaluation output from assets/results.json."""
    if not RESULTS_PATH.exists():
        return JSONResponse(
            content={
                "status": "missing",
                "message": "Run `python rl/eval.py` to generate assets/results.json.",
                "controllers": [],
                "chaos_levels": [0, 1, 2, 3],
                "metrics": {},
            }
        )
    with RESULTS_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return JSONResponse(content=data)
