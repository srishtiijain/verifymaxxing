"""Two-state hidden-Markov forward filter over the noisy alarm stream (§4.2)."""

from __future__ import annotations

ALARM_GIVEN_CORRUPTED = 0.35
ALARM_GIVEN_CLEAN = 0.08
CLEAN_VERIFY_BELIEF = 0.02


def estimate_hazard(tool_error_rate: float) -> float:
    """Map observed rolling tool error rate onto per-step rot hazard prior."""
    return min(0.20, max(0.005, float(tool_error_rate) / 3.0))


def update_belief(b: float, tool_error_rate: float, alarm: bool | int) -> float:
    """Perform one predict + Bayes update tick of the two-state forward filter."""
    h_hat = estimate_hazard(tool_error_rate)
    b_pred = float(b) + (1.0 - float(b)) * h_hat

    if alarm:
        num = b_pred * ALARM_GIVEN_CORRUPTED
        denom = num + (1.0 - b_pred) * ALARM_GIVEN_CLEAN
    else:
        num = b_pred * (1.0 - ALARM_GIVEN_CORRUPTED)
        denom = num + (1.0 - b_pred) * (1.0 - ALARM_GIVEN_CLEAN)

    if denom <= 0.0:
        return min(1.0, max(0.0, b_pred))
    return min(1.0, max(0.0, num / denom))
