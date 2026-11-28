"""Tabular Q-learning policy, state encoder, and q.json I/O (§4.3)."""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_Q_PATH = ROOT_DIR / "q.json"

ACTIONS: tuple[str, str, str] = ("PUSH", "CHECKPOINT", "VERIFY")
ACTION_TO_IDX: dict[str, int] = {act: idx for idx, act in enumerate(ACTIONS)}


def _bucket_progress(step_index: int) -> int:
    return min(9, max(0, int(step_index) // 4))


def _bucket_belief(belief: float) -> int:
    b = float(belief)
    if b < 0.05:
        return 0
    if b < 0.20:
        return 1
    if b < 0.50:
        return 2
    if b < 0.80:
        return 3
    return 4


def _bucket_since(count: int) -> int:
    c = int(count)
    if c <= 0:
        return 0
    if c <= 2:
        return 1
    if c <= 5:
        return 2
    return 3


def _bucket_error_rate(rate: float) -> int:
    r = float(rate)
    if r < 0.05:
        return 0
    if r < 0.15:
        return 1
    if r < 0.35:
        return 2
    return 3


def remaining_budget_fraction(ticks_left: int, step_index: int) -> float:
    """Fraction of remaining slack ticks over the 20-tick verify/retry budget."""
    steps_left = max(0, 40 - int(step_index))
    slack = max(0, int(ticks_left) - steps_left)
    return max(0.0, min(1.0, slack / 20.0))


def _bucket_remaining_budget(ticks_left: int, step_index: int) -> int:
    """Bucket remaining verify budget fraction into 4 levels (0 means < 0.10)."""
    frac = remaining_budget_fraction(ticks_left, step_index)
    if frac < 0.10:
        return 0
    if frac < 0.35:
        return 1
    if frac < 0.70:
        return 2
    return 3


def encode_state(obs: dict) -> str:
    """Encode observation into discrete key string with belief, since_verify, and budget."""
    b0 = _bucket_progress(obs["step_index"])
    b1 = _bucket_belief(obs["belief"])
    b2 = _bucket_since(obs["since_checkpoint"])
    b3 = _bucket_since(obs["since_verify"])
    b4 = _bucket_error_rate(obs["tool_error_rate"])
    b5 = 1 if obs["next_is_submit"] else 0
    if "ticks_left" not in obs:
        return f"p{b0}|b{b1}|c{b2}|v{b3}|e{b4}|s{b5}"
    # Include (a) belief b1, (b) since_verify v3, (c) remaining budget fraction r6,
    # plus checkpoint existence ("n" vs "0"/"1") for dense, stable 100k convergence.
    posting_b0 = min(4, max(0, int(obs["step_index"]) // 8))
    if "checkpoints" in obs and not obs["checkpoints"]:
        cp_b2 = "n"
    elif obs["since_checkpoint"] <= 0:
        cp_b2 = "0"
    else:
        cp_b2 = "1"
    b6 = _bucket_remaining_budget(obs["ticks_left"], obs["step_index"])
    return f"p{posting_b0}|b{b1}|c{cp_b2}|v{b3}|e{b4}|s{b5}|r{b6}"


def get_q_values(q_table: dict[str, list[float]], state_key: str) -> list[float]:
    """Return [Q_push, Q_checkpoint, Q_verify], defaulting missing keys to [0.0, 0.0, 0.0]."""
    vals = q_table.get(state_key)
    if vals is None:
        return [0.0, 0.0, 0.0]
    return vals


def select_action(
    q_table: dict[str, list[float]],
    obs: dict,
    epsilon: float = 0.0,
    rng: random.Random | None = None,
) -> str:
    """Epsilon-greedy action selection; greedy breaks ties toward PUSH (index 0)."""
    if epsilon > 0.0:
        chooser = rng if rng is not None else random
        if chooser.random() < epsilon:
            return chooser.choice(ACTIONS)

    key = encode_state(obs)
    q_vals = get_q_values(q_table, key)
    best_idx = 0
    best_val = q_vals[0]
    for idx in (1, 2):
        if q_vals[idx] > best_val:
            best_val = q_vals[idx]
            best_idx = idx
    return ACTIONS[best_idx]


def save_q_table(q_table: dict[str, list[float]], path: Path | str = DEFAULT_Q_PATH) -> None:
    """Serialize Q-table to JSON with deterministic key ordering."""
    out_path = Path(path)
    serializable = {k: [round(float(x), 6) for x in v] for k, v in sorted(q_table.items())}
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)


def load_q_table(path: Path | str = DEFAULT_Q_PATH) -> dict[str, list[float]]:
    """Load Q-table from JSON file."""
    in_path = Path(path)
    with in_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return {str(k): [float(x) for x in v] for k, v in raw.items()}
