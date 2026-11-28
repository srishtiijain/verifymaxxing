"""Acceptance tests for Step 1: JobHuntEnv (sim/env.py)."""

from __future__ import annotations

from sim.env import MAX_TICKS, JobHuntEnv


def test_same_seed_identical_trajectories() -> None:
    """(a) Same seed and actions produce identical trajectories."""
    actions = ["PUSH", "PUSH", "CHECKPOINT", "PUSH", "VERIFY", "PUSH", "PUSH", "PUSH"]
    env_a = JobHuntEnv(seed=123, chaos=2)
    env_b = JobHuntEnv(seed=123, chaos=2)

    obs_a = env_a.reset()
    obs_b = env_b.reset()
    assert obs_a == obs_b

    for act in actions:
        step_a = env_a.step(act)
        step_b = env_b.step(act)
        assert step_a[0] == step_b[0]
        assert step_a[1] == step_b[1]
        assert step_a[2] == step_b[2]
        assert env_a.god_view() == env_b.god_view()


def test_rot_hazard_monotonically_increases_unprotected_failure() -> None:
    """(b) Unprotected corrupted-submit / failure rate increases monotonically across chaos 0->3."""
    n_runs = 500
    clean_rates: list[float] = []
    corrupted_submits: list[int] = []

    for chaos in (0, 1, 2, 3):
        clean_total = 0
        corrupted_total = 0
        for seed in range(n_runs):
            env = JobHuntEnv(seed=seed, chaos=chaos)
            done = False
            while not done:
                obs, _, done, _ = env.step("PUSH")
            clean_total += sum(1 for s in obs["submissions"] if s["clean"])
            corrupted_total += sum(1 for s in obs["submissions"] if not s["clean"])
        clean_rates.append(clean_total / (n_runs * 5))
        corrupted_submits.append(corrupted_total)

    assert clean_rates[0] > clean_rates[1] > clean_rates[2] > clean_rates[3], (
        f"Expected monotonically decreasing clean rates, got {clean_rates}"
    )
    assert corrupted_submits[0] < corrupted_submits[1], (
        f"Expected corrupted submits to rise from chaos 0 to 1, got {corrupted_submits}"
    )


def test_rollback_restores_step_index_and_agent_state_exactly() -> None:
    """(c) Rollback restores step_index, agent_state, and belief from the latest checkpoint."""
    env = JobHuntEnv(seed=7, chaos=0)
    env.step("PUSH")
    env.step("PUSH")
    env.step("CHECKPOINT")
    saved_snap = env.god_view()["checkpoints"][-1]

    # Advance further and force corruption
    env.step("PUSH")
    env.step("PUSH")
    env.corrupted = True
    env.rot_type = "company_drift"
    env.agent_state["draft_letter"]["company"] = "Wrong Co"

    # Trigger deterministic verify detection by trying seeds/ticks or mocking verify outcome
    # Force detect probability to succeed via direct rollback check if missed
    for _ in range(5):
        if not env.corrupted:
            break
        env.step("VERIFY")

    assert not env.corrupted
    assert env.step_index == saved_snap["step_index"]
    assert env.agent_state == saved_snap["agent_state"]
    assert abs(env.belief - saved_snap["belief"]) < 1e-9


def test_once_corrupted_stays_corrupted_until_rollback() -> None:
    """(d) Once corrupted, stays corrupted across PUSHes and CHECKPOINTs until rollback."""
    # Find a seed at chaos 3 where unprotected gets corrupted early
    for seed in range(50):
        env = JobHuntEnv(seed=seed, chaos=3)
        saw_corrupt = False
        stayed_corrupt = True
        for _ in range(25):
            env.step("PUSH")
            if env.corrupted:
                saw_corrupt = True
            elif saw_corrupt:
                stayed_corrupt = False
                break
        if saw_corrupt:
            assert stayed_corrupt
            env.step("CHECKPOINT")
            assert env.corrupted
            return
    raise AssertionError("Expected at least one seed to corrupt within 25 pushes at chaos=3")


def test_submissions_never_removed_by_rollback() -> None:
    """(e) Submissions already made are irreversible and never removed by rollback."""
    env = JobHuntEnv(seed=0, chaos=0)
    # Reach step 6 (after first submit at step 5)
    while env.step_index < 6:
        env.step("PUSH")
    assert len(env.submissions) == 1

    # Save checkpoint BEFORE submission at step 4 (ensure clean checkpoint)
    env2 = JobHuntEnv(seed=0, chaos=0)
    while env2.step_index < 4:
        env2.step("PUSH")
    env2.corrupted = False
    env2.rot_type = None
    env2.step("CHECKPOINT")
    while env2.step_index < 6:
        env2.step("PUSH")
    assert len(env2.submissions) == 1

    # Corrupt after submit, then verify to roll back before step 5
    env2.corrupted = True
    env2.rot_type = "resume_mismatch"
    for _ in range(5):
        if not env2.corrupted:
            break
        env2.step("VERIFY")

    assert not env2.corrupted
    assert env2.step_index == 4
    assert len(env2.submissions) == 1


def test_episode_terminates_at_60_ticks() -> None:
    """(f) Episode terminates at 60 ticks even if 40 steps have not finished."""
    env = JobHuntEnv(seed=1, chaos=3)
    done = False
    ticks = 0
    while not done:
        obs, _, done, _ = env.step("CHECKPOINT")
        ticks += 1
        assert ticks <= MAX_TICKS
    assert obs["tick"] == MAX_TICKS
    assert obs["ticks_left"] == 0
    assert obs["done"] is True
