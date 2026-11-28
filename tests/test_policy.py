"""Acceptance tests for Step 4: state encoder, greedy selection, and q.json round-trip."""

from __future__ import annotations

from pathlib import Path

from rl.verifymaxxing import encode_state, load_q_table, save_q_table, select_action


def _obs(
    step_index: int = 0,
    belief: float = 0.0,
    since_checkpoint: int = 0,
    since_verify: int = 0,
    tool_error_rate: float = 0.0,
    next_is_submit: bool = False,
) -> dict:
    return {
        "step_index": step_index,
        "belief": belief,
        "since_checkpoint": since_checkpoint,
        "since_verify": since_verify,
        "tool_error_rate": tool_error_rate,
        "next_is_submit": next_is_submit,
    }


def test_state_encoder_bucket_boundaries() -> None:
    """State encoder maps every boundary value to its exact discrete bucket."""
    assert encode_state(_obs(0, 0.0, 0, 0, 0.0, False)) == "p0|b0|c0|v0|e0|s0"
    assert encode_state(_obs(3, 0.0499, 1, 2, 0.0499, False)) == "p0|b0|c1|v1|e0|s0"
    assert encode_state(_obs(4, 0.05, 2, 3, 0.05, True)) == "p1|b1|c1|v2|e1|s1"
    assert encode_state(_obs(15, 0.199, 3, 5, 0.149, False)) == "p3|b1|c2|v2|e1|s0"
    assert encode_state(_obs(16, 0.20, 5, 6, 0.15, True)) == "p4|b2|c2|v3|e2|s1"
    assert encode_state(_obs(28, 0.50, 6, 10, 0.35, False)) == "p7|b3|c3|v3|e3|s0"
    assert encode_state(_obs(39, 0.80, 12, 20, 1.0, True)) == "p9|b4|c3|v3|e3|s1"


def test_greedy_selection_and_push_tie_break() -> None:
    """Missing keys default to [0,0,0] -> PUSH; ties always break toward PUSH."""
    obs = _obs(step_index=12, belief=0.1, since_checkpoint=3, since_verify=0, tool_error_rate=0.1, next_is_submit=True)
    key = encode_state(obs)

    # Missing key -> PUSH
    assert select_action({}, obs, epsilon=0.0) == "PUSH"

    # Tie between PUSH and VERIFY -> PUSH
    q_tie = {key: [2.5, 1.0, 2.5]}
    assert select_action(q_tie, obs, epsilon=0.0) == "PUSH"

    # Strict winner VERIFY -> VERIFY
    q_verify = {key: [1.0, 0.5, 2.5]}
    assert select_action(q_verify, obs, epsilon=0.0) == "VERIFY"

    # Strict winner CHECKPOINT -> CHECKPOINT
    q_cp = {key: [1.0, 3.0, 2.5]}
    assert select_action(q_cp, obs, epsilon=0.0) == "CHECKPOINT"


def test_q_table_json_round_trip(tmp_path: Path) -> None:
    """save_q_table and load_q_table round-trip keys and float triples exactly."""
    q_orig = {
        "p0|b0|c0|v0|e0|s0": [1.25, -0.5, 0.125],
        "p3|b1|c2|v0|e1|s1": [0.0, 0.75, 2.5],
    }
    out = tmp_path / "q.json"
    save_q_table(q_orig, out)
    loaded = load_q_table(out)
    assert loaded == q_orig
