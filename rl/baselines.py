"""Fixed-schedule baseline controllers for VERIFYMAXXING (§5)."""

from __future__ import annotations

from typing import Callable

ControllerFn = Callable[[dict], str]


def _needs_posting_checkpoint(obs: dict) -> bool:
    """Save a clean anchor at the start of each 8-step posting if not already saved there."""
    if obs["step_index"] % 8 != 0:
        return False
    cps = obs.get("checkpoints", [])
    return not cps or cps[-1]["step_index"] != obs["step_index"]


def never_verify(obs: dict) -> str:
    """Unprotected baseline: always PUSH."""
    return "PUSH"


def always_verify(obs: dict) -> str:
    """Checkpoint per posting and VERIFY right before every submit."""
    if _needs_posting_checkpoint(obs):
        return "CHECKPOINT"
    if obs["next_is_submit"] and obs["since_verify"] > 0:
        return "VERIFY"
    return "PUSH"


def verify_every_8(obs: dict) -> str:
    """Checkpoint per posting, VERIFY every 8 ticks and before every submit."""
    if _needs_posting_checkpoint(obs):
        return "CHECKPOINT"
    if obs["next_is_submit"] and obs["since_verify"] > 0:
        return "VERIFY"
    if obs["since_verify"] >= 8:
        return "VERIFY"
    return "PUSH"


BASELINES: dict[str, ControllerFn] = {
    "never_verify": never_verify,
    "always_verify": always_verify,
    "verify_every_8": verify_every_8,
}
