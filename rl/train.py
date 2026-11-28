"""Randomized tabular Q-learning trainer with LR decay, isolated checkpointing & selection (§5)."""

from __future__ import annotations

import argparse
import copy
import random
import sys
import time
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rl.baselines import BASELINES, never_verify
from rl.verifymaxxing import (
    ACTION_TO_IDX,
    DEFAULT_Q_PATH,
    encode_state,
    remaining_budget_fraction,
    save_q_table,
    select_action,
)
from sim.env import REWARD_VERIFY, JobHuntEnv

DEFAULT_CURVE_PATH = ROOT_DIR / "assets" / "reward_curve.png"
DEFAULT_EPISODES = 200_000
DEFAULT_VERIFY_COSTS = (0.10,)


def shape_reward(
    action: str,
    obs: dict,
    env_reward: float,
    info: dict,
    verify_cost: float = 0.10,
) -> float:
    """Shape training reward while leaving sim/env.py dynamics & eval untouched.

    - Small per-verify cost (0.10)
    - Clear positive reward per clean submission (+2.0 total)
    - Dominant penalty per shipped corrupted submission (-22.0 total)
    - Explicit +2.0 catch bonus when VERIFY detects corruption and rolls back cleanly
    - Low-budget anti-spam penalty when verifying with remaining budget fraction < 0.10
    - Back-to-back redundant VERIFY / duplicate CHECKPOINT penalty
    """
    r = float(env_reward)
    events = info.get("events", ())

    if action == "VERIFY":
        r += (-float(verify_cost)) - REWARD_VERIFY
        if remaining_budget_fraction(obs["ticks_left"], obs["step_index"]) < 0.10:
            r -= 2.0
        if obs.get("since_verify", 1) == 0:
            r -= 0.5
    elif action == "CHECKPOINT":
        cps = obs.get("checkpoints", [])
        if cps and cps[-1]["step_index"] == obs["step_index"]:
            r -= 0.5

    for ev in events:
        if "CLEAN" in ev:
            r += 1.0  # +1.0 env + 1.0 shaping = +2.0
        elif "CORRUPTED" in ev:
            r -= 16.0  # -6.0 env - 16.0 shaping = -22.0
        if "ROLLBACK" in ev and not info.get("corrupted", True):
            r += 2.0  # explicit catch + clean-checkpoint recovery bonus

    return r


def _dumb_belief_policy(obs: dict) -> str:
    """Sanity-check policy: save clean posting anchors and verify whenever belief > 0.5."""
    cps = obs.get("checkpoints", [])
    if obs["step_index"] % 8 == 0 and (not cps or cps[-1]["step_index"] != obs["step_index"]):
        return "CHECKPOINT"
    if obs["belief"] > 0.5 and obs["since_verify"] > 0:
        return "VERIFY"
    return "PUSH"


def _eval_shaped_reward(
    policy_fn: Callable[[dict], str],
    chaos: int,
    verify_cost: float,
    n_seeds: int = 100,
) -> float:
    total = 0.0
    for seed in range(n_seeds):
        env = JobHuntEnv(seed=seed, chaos=chaos)
        obs = env.reset()
        done = False
        while not done:
            act = policy_fn(obs)
            next_obs, env_rew, done, info = env.step(act)
            total += shape_reward(act, obs, env_rew, info, verify_cost=verify_cost)
            obs = next_obs
    return total / n_seeds


def run_reward_sanity_check(verify_cost: float = 0.10) -> None:
    """Verify dumb belief>0.5 policy beats never_verify under shaped reward before training."""
    print(f"Running reward sanity check (verify_cost={verify_cost:.2f})...")
    dumb_scores = []
    nv_scores = []
    for chaos in (0, 1, 2, 3):
        d_rew = _eval_shaped_reward(_dumb_belief_policy, chaos=chaos, verify_cost=verify_cost)
        n_rew = _eval_shaped_reward(never_verify, chaos=chaos, verify_cost=verify_cost)
        dumb_scores.append(d_rew)
        nv_scores.append(n_rew)
        print(f"  chaos={chaos}: dumb(belief>0.5)={d_rew:7.2f} vs never_verify={n_rew:7.2f}")

    if sum(dumb_scores) <= sum(nv_scores) or any(
        dumb_scores[c] <= nv_scores[c] for c in (1, 2, 3)
    ):
        raise RuntimeError(
            "Reward sanity check FAILED: dumb(belief>0.5) did not beat never_verify. Aborting training."
        )
    print("Reward sanity check PASSED.")


def _probe_greedy_all_chaos(
    q_table: dict[str, list[float]],
    n_seeds: int = 50,
) -> dict:
    """Evaluate greedy policy on 50 fixed seeds (500..549) at each chaos level {0,1,2,3}."""
    per_chaos: dict[int, dict[str, float]] = {}
    for chaos in (0, 1, 2, 3):
        total_ticks = 0
        total_verifies = 0
        total_reward = 0.0
        for seed in range(500, 500 + n_seeds):
            env = JobHuntEnv(seed=seed, chaos=chaos)
            obs = env.reset()
            done = False
            while not done:
                act = select_action(q_table, obs, epsilon=0.0)
                total_ticks += 1
                if act == "VERIFY":
                    total_verifies += 1
                obs, reward, done, _ = env.step(act)
                total_reward += reward
        per_chaos[chaos] = {
            "verify_rate": total_verifies / max(1, total_ticks),
            "verify_calls": total_verifies / n_seeds,
            "mean_reward": total_reward / n_seeds,
        }
    avg_reward = sum(per_chaos[c]["mean_reward"] for c in (0, 1, 2, 3)) / 4.0
    return {"per_chaos": per_chaos, "avg_reward": avg_reward}


def _cost_q_path(verify_cost: float) -> Path:
    return ROOT_DIR / f"q_cost_{verify_cost:.2f}.json"


def train_single(
    episodes: int = DEFAULT_EPISODES,
    alpha_start: float = 0.1,
    alpha_end: float = 0.01,
    gamma: float = 0.98,
    eps_start: float = 1.0,
    eps_end: float = 0.01,
    verify_cost: float = 0.10,
    seed: int = 2026,
    log_every: int = 10_000,
) -> tuple[dict[str, list[float]], list[float], float]:
    """Train with LR decay and isolated per-cost checkpointing in q_cost_<value>.json."""
    run_reward_sanity_check(verify_cost=verify_cost)

    t0 = time.perf_counter()
    rng = random.Random(seed)
    q_table: dict[str, list[float]] = {}
    episode_returns: list[float] = []

    best_q_table: dict[str, list[float]] | None = None
    best_avg_reward = -1e9
    best_ep = 0
    cost_path = _cost_q_path(verify_cost)

    print(
        f"\n--- Training verify_cost={verify_cost:.2f} | episodes={episodes} | "
        f"alpha={alpha_start}->{alpha_end} | eps={eps_start}->{eps_end} | "
        f"ckpt={cost_path.name} ---"
    )

    for ep in range(1, episodes + 1):
        frac = (ep - 1) / max(1, episodes - 1)
        epsilon = eps_start + frac * (eps_end - eps_start)
        alpha = alpha_start + frac * (alpha_end - alpha_start)
        chaos = rng.randint(0, 3)

        # Train on seeds >= 10_001 so eval seeds 0..199 remain unseen out-of-sample tests.
        env = JobHuntEnv(seed=10_000 + ep, chaos=chaos)
        obs = env.reset()
        done = False
        ep_return = 0.0

        while not done:
            state_key = encode_state(obs)
            q_vals = q_table.get(state_key)
            if q_vals is None:
                q_vals = [0.0, 0.0, 0.0]
                q_table[state_key] = q_vals

            action = select_action(q_table, obs, epsilon=epsilon, rng=rng)
            act_idx = ACTION_TO_IDX[action]

            next_obs, env_reward, done, info = env.step(action)
            shaped = shape_reward(action, obs, env_reward, info, verify_cost=verify_cost)
            ep_return += env_reward

            if done:
                target = shaped
            else:
                next_key = encode_state(next_obs)
                next_q = q_table.get(next_key)
                if next_q is None:
                    next_q = [0.0, 0.0, 0.0]
                    q_table[next_key] = next_q
                target = shaped + gamma * max(next_q)

            q_vals[act_idx] += alpha * (target - q_vals[act_idx])
            obs = next_obs

        episode_returns.append(ep_return)

        if log_every > 0 and ep % log_every == 0:
            probe = _probe_greedy_all_chaos(q_table, n_seeds=50)
            pc = probe["per_chaos"]
            avg_rew = probe["avg_reward"]
            tag = ""
            if avg_rew > best_avg_reward:
                best_avg_reward = avg_rew
                best_q_table = copy.deepcopy(q_table)
                best_ep = ep
                save_q_table(best_q_table, cost_path)
                tag = " *BEST*"
            print(
                f"  [ep {ep:>6}/{episodes}] alpha={alpha:.3f} eps={epsilon:.3f} | "
                f"avg_rew={avg_rew:6.2f} | "
                f"c0(vr={pc[0]['verify_rate']:.3f}, calls={pc[0]['verify_calls']:.2f}, rew={pc[0]['mean_reward']:.2f}) | "
                f"c3(vr={pc[3]['verify_rate']:.3f}, calls={pc[3]['verify_calls']:.2f}, rew={pc[3]['mean_reward']:.2f})"
                f"{tag}"
            )

    elapsed = time.perf_counter() - t0
    chosen_q = best_q_table if best_q_table is not None else q_table
    save_q_table(chosen_q, cost_path)
    print(
        f"Finished verify_cost={verify_cost:.2f} in {elapsed:.2f}s | "
        f"selected checkpoint ep={best_ep} (avg_greedy_rew={best_avg_reward:.2f}, {len(chosen_q)} states) -> {cost_path.name}."
    )
    return chosen_q, episode_returns, best_avg_reward


def _eval_candidate(q_table: dict[str, list[float]], baseline_metrics: dict) -> dict:
    """Evaluate checkpoint Q-table on 200 seeds (0..199) across chaos 0..3 against baselines."""
    from rl.eval import CHAOS_LEVELS, check_gates, evaluate_controller

    metrics = {k: v for k, v in baseline_metrics.items()}
    policy_fn = lambda obs, qt=q_table: select_action(qt, obs, epsilon=0.0)
    metrics["verifymaxxing"] = {
        str(c): evaluate_controller(policy_fn, chaos=c, n_seeds=200)
        for c in CHAOS_LEVELS
    }
    gates = check_gates(metrics)

    av0 = metrics["always_verify"]["0"]["mean_verify_calls"]
    nv0 = metrics["never_verify"]["0"]["mean_verify_calls"]
    vm0 = metrics["verifymaxxing"]["0"]["mean_verify_calls"]
    between_c0 = nv0 < vm0 < av0

    margins = []
    for c in CHAOS_LEVELS:
        best_base = max(
            metrics[b][str(c)]["mean_reward"]
            for b in ("never_verify", "always_verify", "verify_every_8")
        )
        margins.append(metrics["verifymaxxing"][str(c)]["mean_reward"] - best_base)

    return {
        "metrics": metrics["verifymaxxing"],
        "gates": gates,
        "between_c0": between_c0,
        "verify_c0": vm0,
        "av_c0": av0,
        "margins": margins,
        "total_margin": sum(margins),
    }


def train(
    episodes: int = DEFAULT_EPISODES,
    alpha_start: float = 0.1,
    alpha_end: float = 0.01,
    gamma: float = 0.98,
    eps_start: float = 1.0,
    eps_end: float = 0.01,
    verify_costs: tuple[float, ...] = DEFAULT_VERIFY_COSTS,
    q_path: Path = DEFAULT_Q_PATH,
    curve_path: Path = DEFAULT_CURVE_PATH,
    seed: int = 2026,
) -> tuple[dict[str, list[float]], list[float]]:
    """Train isolated per-cost runs and copy winning checkpoint to q.json only at the end."""
    from rl.eval import CHAOS_LEVELS, evaluate_controller, print_table, run_eval

    baseline_metrics = {
        name: {str(c): evaluate_controller(fn, chaos=c, n_seeds=200) for c in CHAOS_LEVELS}
        for name, fn in BASELINES.items()
    }

    best_rank: tuple | None = None
    best_q: dict[str, list[float]] | None = None
    best_returns: list[float] | None = None
    best_summary: dict | None = None
    best_cost: float | None = None

    for vc in verify_costs:
        q_table, returns, _ = train_single(
            episodes=episodes,
            alpha_start=alpha_start,
            alpha_end=alpha_end,
            gamma=gamma,
            eps_start=eps_start,
            eps_end=eps_end,
            verify_cost=vc,
            seed=seed,
        )
        summary = _eval_candidate(q_table, baseline_metrics)
        gates = summary["gates"]
        print(
            f"Candidate verify_cost={vc:.2f}: "
            f"c0_verifies={summary['verify_c0']:.2f} (always_verify={summary['av_c0']:.2f}, between={summary['between_c0']}), "
            f"margins={[round(m, 2) for m in summary['margins']]}, "
            f"gates={gates}"
        )

        rank = (
            1 if all(gates.values()) else 0,
            1 if gates.get("gate_3_verifymaxxing_beats_or_ties_all", False) else 0,
            1 if summary["between_c0"] else 0,
            sum(1 for v in gates.values() if v),
            summary["total_margin"],
        )
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_q = q_table
            best_returns = returns
            best_summary = summary
            best_cost = vc

    assert best_q is not None and best_returns is not None and best_summary is not None and best_cost is not None
    # Copy winning checkpoint to q.json only after all runs finish.
    save_q_table(best_q, q_path)
    _save_reward_curve(best_returns, curve_path, verify_cost=best_cost)
    print(
        f"\nSelected verify_cost={best_cost:.2f} | gates={best_summary['gates']} | "
        f"Saved winner to {q_path} and {curve_path}."
    )
    if not best_summary["gates"].get("gate_3_verifymaxxing_beats_or_ties_all", False):
        print(
            "Note: gate_3 did not beat every baseline on mean reward; "
            "keeping best checkpoint without further sweep (per §5 honesty rule)."
        )

    payload = run_eval(q_path=q_path)
    print("\n200-seed Evaluation Table:")
    print_table(payload)
    return best_q, best_returns


def _save_reward_curve(
    returns: list[float],
    curve_path: Path,
    verify_cost: float,
) -> None:
    """Plot raw episode returns and 200-episode moving average."""
    curve_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(returns, dtype=np.float64)
    window = min(200, len(arr))
    if window >= 1:
        kernel = np.ones(window, dtype=np.float64) / window
        ma = np.convolve(arr, kernel, mode="valid")
        ma_x = np.arange(window - 1, len(arr))
    else:
        ma = arr
        ma_x = np.arange(len(arr))

    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=140)
    ax.plot(arr, alpha=0.14, color="#64748b", linewidth=0.6, label="Episode return (env)")
    ax.plot(ma_x, ma, color="#e8805f", linewidth=2.0, label="200-episode moving avg")
    ax.set_title(f"VERIFYMAXXING Q-Learning Training Curve (verify_cost={verify_cost:.2f})")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Env Reward")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(curve_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VERIFYMAXXING tabular Q-policy.")
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    parser.add_argument("--alpha-start", type=float, default=0.1)
    parser.add_argument("--alpha-end", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=0.98)
    parser.add_argument(
        "--verify-cost",
        type=float,
        default=None,
        help="Optional single verify cost; default runs verify_cost=0.10 only.",
    )
    args = parser.parse_args()
    costs = (args.verify_cost,) if args.verify_cost is not None else DEFAULT_VERIFY_COSTS
    train(
        episodes=args.episodes,
        alpha_start=args.alpha_start,
        alpha_end=args.alpha_end,
        gamma=args.gamma,
        verify_costs=costs,
    )


if __name__ == "__main__":
    main()
