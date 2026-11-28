"""JobHuntEnv: scripted long-horizon agent simulator with stochastic rot and checkpoints."""

from __future__ import annotations

import copy
from collections import deque

from rl.belief import update_belief
from sim.tools import (
    E_BY_CHAOS,
    POSTINGS,
    STALE_POSTING,
    STEPS_PER_POSTING,
    call_tool,
    make_cover_letter,
)

TOTAL_STEPS = 40
MAX_TICKS = 60
MAX_CHECKPOINTS = 3

VALID_ACTIONS = ("PUSH", "CHECKPOINT", "VERIFY")

H_BY_CHAOS: dict[int, float] = {
    0: 0.01,
    1: 0.04,
    2: 0.08,
    3: 0.15,
}

ROT_TYPES = ("company_drift", "stale_posting", "resume_mismatch", "tracker_desync")

ALARM_RATE_CORRUPTED = 0.35
ALARM_RATE_CLEAN = 0.08
VERIFY_DETECT_PROB = 0.90

# Reward constants (§4.4)
REWARD_CLEAN_SUBMIT = 1.0
REWARD_CORRUPTED_SUBMIT = -6.0
REWARD_FINISH_BONUS = 3.0
REWARD_VERIFY = -0.15
REWARD_CHECKPOINT = -0.05
REWARD_TICK = -0.02


def _mix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def _rng_u01(seed: int, stream: int, idx: int) -> float:
    """Fast deterministic uniform [0, 1) draw keyed by (seed, stream, idx)."""
    h = _mix64(seed & 0xFFFFFFFFFFFFFFFF)
    h = _mix64(h ^ ((stream & 0xFFFFFFFFFFFFFFFF) + 0x517CC1B727220A95))
    h = _mix64(h ^ (idx & 0xFFFFFFFFFFFFFFFF))
    return (h >> 11) / 9007199254740992.0


class JobHuntEnv:
    """Supervised job-hunt environment with 5 postings x 8 steps and a 60-tick budget."""

    def __init__(self, seed: int = 0, chaos: int = 0) -> None:
        if chaos not in H_BY_CHAOS:
            raise ValueError(f"chaos must be in {{0,1,2,3}}, got {chaos}")
        self.seed = int(seed)
        self.chaos = int(chaos)
        self.reset()

    def set_chaos(self, level: int) -> None:
        """Update chaos level from the next tick onward (live dial)."""
        if level not in H_BY_CHAOS:
            raise ValueError(f"chaos level must be in {{0,1,2,3}}, got {level}")
        self.chaos = int(level)

    def reset(self) -> dict:
        """Reset episode state to tick 0, step 0 and return initial observation."""
        self.tick = 0
        self.push_count = 0
        self.step_index = 0
        self.done = False

        self.corrupted = False
        self.rot_type: str | None = None
        self.rot_onset_step: int | None = None
        self.rot_onset_tick: int | None = None
        self.rot_wrong_posting_idx: int | None = None

        self.belief = 0.0
        self.since_checkpoint = 0
        self.since_verify = 0

        self.checkpoints: list[dict] = []
        self._checkpoint_meta: list[dict] = []
        self.submissions: list[dict] = []
        self.tool_history: deque[bool] = deque(maxlen=10)

        self.last_alarm = False
        self.last_tool_error = False
        self.corrupted_ticks: list[bool] = []

        first = POSTINGS[0]
        self.agent_state: dict = {
            "active_posting_id": first["id"],
            "tailored_resume": {"posting_id": first["id"], "role": first["role"]},
            "draft_letter": {
                "posting_id": first["id"],
                "company": first["company"],
                "text": make_cover_letter(first["company"], first["role"]),
            },
            "tracker": {p["id"]: "pending" for p in POSTINGS},
        }
        return self._observe()

    def _current_posting_index(self) -> int:
        return min(self.step_index // 8, len(POSTINGS) - 1)

    def _current_step_name(self) -> str:
        if self.step_index >= TOTAL_STEPS:
            return "done"
        return STEPS_PER_POSTING[self.step_index % 8]

    def _tool_error_rate(self) -> float:
        if not self.tool_history:
            return 0.0
        return sum(1 for err in self.tool_history if err) / len(self.tool_history)

    def _observe(self) -> dict:
        next_is_submit = (self.step_index < TOTAL_STEPS) and (self.step_index % 8 == 5)
        return {
            "tick": self.tick,
            "step_index": self.step_index,
            "step_name": self._current_step_name(),
            "next_is_submit": next_is_submit,
            "posting_index": self._current_posting_index(),
            "alarm": self.last_alarm,
            "tool_error": self.last_tool_error,
            "tool_error_rate": round(self._tool_error_rate(), 4),
            "belief": round(self.belief, 6),
            "since_checkpoint": self.since_checkpoint,
            "since_verify": self.since_verify,
            "checkpoints": [
                {"tick": cp["tick"], "step_index": cp["step_index"]}
                for cp in self.checkpoints
            ],
            "submissions": copy.deepcopy(self.submissions),
            "ticks_left": max(0, MAX_TICKS - self.tick),
            "done": self.done,
        }

    def god_view(self) -> dict:
        """Return hidden ground-truth state for evaluation and dashboard x-ray only."""
        return {
            "tick": self.tick,
            "step_index": self.step_index,
            "posting_index": self._current_posting_index(),
            "corrupted": self.corrupted,
            "rot_type": self.rot_type,
            "rot_onset_step": self.rot_onset_step,
            "rot_onset_tick": self.rot_onset_tick,
            "agent_state": copy.deepcopy(self.agent_state),
            "corrupted_ticks": list(self.corrupted_ticks),
            "checkpoints": copy.deepcopy(self.checkpoints),
            "submissions": copy.deepcopy(self.submissions),
            "chaos": self.chaos,
        }

    def _apply_rot(self, posting_idx: int) -> None:
        """Sample a rot type uniformly and corrupt agent_state immediately."""
        type_u = _rng_u01(self.seed, 2, self.push_count)
        rot_idx = min(int(type_u * len(ROT_TYPES)), len(ROT_TYPES) - 1)
        rot_type = ROT_TYPES[rot_idx]

        other_u = _rng_u01(self.seed, 5, self.push_count)
        offset = 1 + min(int(other_u * (len(POSTINGS) - 1)), len(POSTINGS) - 2)
        wrong_idx = (posting_idx + offset) % len(POSTINGS)

        self.corrupted = True
        self.rot_type = rot_type
        self.rot_onset_step = self.step_index
        self.rot_onset_tick = self.tick
        self.rot_wrong_posting_idx = wrong_idx

        target = POSTINGS[posting_idx]
        wrong = POSTINGS[wrong_idx]

        if rot_type == "company_drift":
            self.agent_state["draft_letter"] = {
                "posting_id": target["id"],
                "company": wrong["company"],
                "text": make_cover_letter(wrong["company"], target["role"]),
            }
        elif rot_type == "stale_posting":
            self.agent_state["active_posting_id"] = STALE_POSTING["id"]
        elif rot_type == "resume_mismatch":
            self.agent_state["tailored_resume"] = {
                "posting_id": target["id"],
                "role": wrong["role"],
            }
        elif rot_type == "tracker_desync":
            cur_status = self.agent_state["tracker"].get(target["id"], "pending")
            self.agent_state["tracker"][target["id"]] = (
                "in_progress" if cur_status == "submitted" else "submitted"
            )

    def _save_checkpoint(self) -> dict:
        posting_idx = self._current_posting_index()
        snapshot = {
            "tick": self.tick,
            "step_index": self.step_index,
            "posting_index": posting_idx,
            "agent_state": copy.deepcopy(self.agent_state),
            "belief": float(self.belief),
            "corrupted": bool(self.corrupted),
        }
        meta = {
            "rot_type": self.rot_type,
            "rot_onset_step": self.rot_onset_step,
            "rot_onset_tick": self.rot_onset_tick,
            "rot_wrong_posting_idx": self.rot_wrong_posting_idx,
        }
        self.checkpoints.append(snapshot)
        self._checkpoint_meta.append(meta)
        if len(self.checkpoints) > MAX_CHECKPOINTS:
            self.checkpoints.pop(0)
            self._checkpoint_meta.pop(0)
        return snapshot

    def _rollback_to_latest_checkpoint(self) -> dict | None:
        if not self.checkpoints:
            return None
        snap = self.checkpoints[-1]
        meta = self._checkpoint_meta[-1]

        self.step_index = snap["step_index"]
        self.agent_state = copy.deepcopy(snap["agent_state"])
        self.belief = float(snap["belief"])
        self.corrupted = bool(snap["corrupted"])
        self.rot_type = meta["rot_type"]
        self.rot_onset_step = meta["rot_onset_step"]
        self.rot_onset_tick = meta["rot_onset_tick"]
        self.rot_wrong_posting_idx = meta["rot_wrong_posting_idx"]
        self.since_checkpoint = 0
        return snap

    def step(self, action: str) -> tuple[dict, float, bool, dict]:
        """Advance the environment by one tick under the given action."""
        if action not in VALID_ACTIONS:
            raise ValueError(f"Invalid action {action!r}; expected one of {VALID_ACTIONS}")
        if self.done:
            return self._observe(), 0.0, True, {"events": ["episode already done"]}

        self.tick += 1
        reward = REWARD_TICK
        events: list[str] = []
        self.last_alarm = False
        self.last_tool_error = False

        if action == "PUSH":
            self.push_count += 1
            self.since_checkpoint += 1
            self.since_verify += 1

            cur_step = self.step_index
            posting_idx = cur_step // 8
            step_name = STEPS_PER_POSTING[cur_step % 8]

            # Tool error check
            tool_error = _rng_u01(self.seed, 1, self.tick) < E_BY_CHAOS[self.chaos]
            self.last_tool_error = tool_error
            self.tool_history.append(tool_error)

            # Rot hazard applies on every PUSH while clean
            if not self.corrupted:
                h_t = H_BY_CHAOS[self.chaos] * (1.0 + 0.5 * cur_step / TOTAL_STEPS)
                if _rng_u01(self.seed, 0, self.push_count) < h_t:
                    self._apply_rot(posting_idx)

            if tool_error:
                events.append(f"step {cur_step}: {step_name} tool_unavailable")
            else:
                call_tool(
                    step_name=step_name,
                    posting_index=posting_idx,
                    agent_state=self.agent_state,
                    tool_error=False,
                    corrupted=self.corrupted,
                    rot_type=self.rot_type,
                    wrong_posting_index=self.rot_wrong_posting_idx,
                )
                if step_name == "submit":
                    target = POSTINGS[posting_idx]
                    clean_submit = (
                        (not self.corrupted)
                        and self.agent_state["active_posting_id"] == target["id"]
                        and self.agent_state["draft_letter"]["company"] == target["company"]
                        and self.agent_state["tailored_resume"]["role"] == target["role"]
                    )
                    self.submissions.append(
                        {
                            "posting_id": target["id"],
                            "clean": clean_submit,
                            "tick": self.tick,
                            "step_index": cur_step,
                            "company": self.agent_state["draft_letter"]["company"],
                            "expected_company": target["company"],
                        }
                    )
                    if clean_submit:
                        reward += REWARD_CLEAN_SUBMIT
                        events.append(f"SUBMIT {target['company']}: CLEAN (+1.0)")
                    else:
                        reward += REWARD_CORRUPTED_SUBMIT
                        events.append(
                            f"SUBMIT {target['company']}: CORRUPTED "
                            f"(letter={self.agent_state['draft_letter']['company']}, "
                            f"rot={self.rot_type}) (-6.0)"
                        )
                else:
                    events.append(f"step {cur_step}: {step_name} ok")

                self.step_index += 1

            # Anomaly alarm emitted after each PUSH
            p_alarm = ALARM_RATE_CORRUPTED if self.corrupted else ALARM_RATE_CLEAN
            self.last_alarm = _rng_u01(self.seed, 3, self.tick) < p_alarm
            self.belief = update_belief(self.belief, self._tool_error_rate(), self.last_alarm)

        elif action == "CHECKPOINT":
            reward += REWARD_CHECKPOINT
            self.since_checkpoint = 0
            self.since_verify += 1
            snap = self._save_checkpoint()
            events.append(f"CHECKPOINT saved @step {snap['step_index']} (tick {self.tick})")

        elif action == "VERIFY":
            reward += REWARD_VERIFY
            self.since_verify = 0
            self.since_checkpoint += 1

            if self.corrupted:
                detected = _rng_u01(self.seed, 4, self.tick) < VERIFY_DETECT_PROB
                if detected:
                    restored = self._rollback_to_latest_checkpoint()
                    if restored is not None:
                        events.append(
                            f"VERIFY detected rot -> ROLLBACK to step {restored['step_index']} "
                            f"(tick {restored['tick']})"
                        )
                    else:
                        events.append("VERIFY detected rot -> NO checkpoint to restore")
                else:
                    events.append("VERIFY missed rot (false negative)")
            else:
                self.belief = 0.02
                events.append("VERIFY clean -> belief reset to 0.02")

        self.corrupted_ticks.append(self.corrupted)

        if self.step_index >= TOTAL_STEPS:
            self.done = True
            reward += REWARD_FINISH_BONUS
            events.append(f"RUN COMPLETE in {self.tick} ticks (+3.0)")
        elif self.tick >= MAX_TICKS:
            self.done = True
            events.append(f"BUDGET EXHAUSTED at {self.tick} ticks")

        obs = self._observe()
        info = {
            "action": action,
            "events": events,
            "corrupted": self.corrupted,
            "rot_type": self.rot_type,
        }
        return obs, reward, self.done, info
