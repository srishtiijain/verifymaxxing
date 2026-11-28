"""Acceptance tests for Step 2: two-state forward belief filter (rl/belief.py)."""

from __future__ import annotations

import pytest

from rl.belief import CLEAN_VERIFY_BELIEF, update_belief
from sim.env import JobHuntEnv


def test_hand_computed_two_tick_update() -> None:
    """Two-tick predict+update matches §4.2 exact arithmetic."""
    b0 = 0.0
    err_rate = 0.30  # h_hat = 0.30 / 3 = 0.10

    # Tick 1: alarm = 1
    b1_expected = (0.10 * 0.35) / (0.10 * 0.35 + 0.90 * 0.08)
    b1 = update_belief(b0, err_rate, alarm=True)
    assert b1 == pytest.approx(b1_expected, rel=1e-9, abs=1e-9)

    # Tick 2: alarm = 0
    b2_pred = b1_expected + (1.0 - b1_expected) * 0.10
    b2_expected = (b2_pred * 0.65) / (b2_pred * 0.65 + (1.0 - b2_pred) * 0.92)
    b2 = update_belief(b1, err_rate, alarm=False)
    assert b2 == pytest.approx(b2_expected, rel=1e-9, abs=1e-9)


def test_belief_rises_monotonically_under_alarm_streak() -> None:
    """Belief increases monotonically under sustained alarm=True stream."""
    b = 0.0
    prev = b
    for _ in range(10):
        b = update_belief(b, tool_error_rate=0.10, alarm=True)
        assert b > prev
        prev = b


def test_clean_verify_collapses_belief_to_0_02() -> None:
    """A clean VERIFY resets belief to 0.02."""
    env = JobHuntEnv(seed=42, chaos=0)
    # Force non-zero belief while staying uncorrupted
    env.belief = 0.55
    env.corrupted = False
    obs, _, _, _ = env.step("VERIFY")
    assert obs["belief"] == pytest.approx(CLEAN_VERIFY_BELIEF, abs=1e-6)


def test_rollback_restores_snapshot_belief() -> None:
    """Rollback on detected corruption restores the checkpoint's belief value."""
    env = JobHuntEnv(seed=5, chaos=0)
    env.step("PUSH")
    env.belief = 0.04
    env.step("CHECKPOINT")
    saved_belief = env.checkpoints[-1]["belief"]

    env.step("PUSH")
    env.corrupted = True
    env.rot_type = "company_drift"
    env.belief = 0.85

    for _ in range(5):
        if not env.corrupted:
            break
        env.step("VERIFY")

    assert not env.corrupted
    assert env.belief == pytest.approx(saved_belief, abs=1e-9)
