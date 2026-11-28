"""200-seed x 4-chaos x 4-controller evaluation harness and gate checker (§5)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rl.baselines import BASELINES
from rl.verifymaxxing import DEFAULT_Q_PATH, load_q_table, select_action
from sim.env import TOTAL_STEPS, JobHuntEnv
from sim.tools import POSTINGS

DEFAULT_RESULTS_PATH = ROOT_DIR / "assets" / "results.json"
N_SEEDS = 200
CHAOS_LEVELS = (0, 1, 2, 3)


def evaluate_controller(
    controller_fn: Callable[[dict], str],
    chaos: int,
    n_seeds: int = N_SEEDS,
) -> dict[str, float]:
    """Run n_seeds episodes at a fixed chaos level and aggregate metrics."""
    clean_submits = 0
    corrupted_submits = 0
    finishes_in_budget = 0
    verify_calls_total = 0
    reward_total = 0.0

    for seed in range(n_seeds):
        env = JobHuntEnv(seed=seed, chaos=chaos)
        obs = env.reset()
        done = False
        ep_reward = 0.0
        while not done:
            action = controller_fn(obs)
            if action == "VERIFY":
                verify_calls_total += 1
            obs, reward, done, _ = env.step(action)
            ep_reward += reward

        reward_total += ep_reward
        if obs["step_index"] >= TOTAL_STEPS:
            finishes_in_budget += 1
        for sub in obs["submissions"]:
            if sub["clean"]:
                clean_submits += 1
            else:
                corrupted_submits += 1

    max_submits = n_seeds * len(POSTINGS)
    return {
        "clean_submit_rate": round(clean_submits / max_submits, 4),
        "corrupted_submit_rate": round(corrupted_submits / max_submits, 4),
        "finish_in_budget_rate": round(finishes_in_budget / n_seeds, 4),
        "mean_verify_calls": round(verify_calls_total / n_seeds, 4),
        "mean_reward": round(reward_total / n_seeds, 4),
    }


def run_eval(
    n_seeds: int = N_SEEDS,
    q_path: Path = DEFAULT_Q_PATH,
    results_path: Path = DEFAULT_RESULTS_PATH,
    include_verifymaxxing: bool = True,
) -> dict:
    """Run full 4x4 evaluation matrix, check §5 gates, and save results.json."""
    controllers: dict[str, Callable[[dict], str]] = dict(BASELINES)
    if include_verifymaxxing and q_path.exists():
        q_table = load_q_table(q_path)
        controllers["verifymaxxing"] = lambda obs, qt=q_table: select_action(qt, obs, epsilon=0.0)

    results: dict[str, dict[str, dict[str, float]]] = {}
    for name, fn in controllers.items():
        results[name] = {}
        for chaos in CHAOS_LEVELS:
            results[name][str(chaos)] = evaluate_controller(fn, chaos=chaos, n_seeds=n_seeds)

    gates = check_gates(results)
    payload = {
        "n_seeds": n_seeds,
        "chaos_levels": list(CHAOS_LEVELS),
        "controllers": list(controllers.keys()),
        "metrics": results,
        "gates": gates,
    }

    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def check_gates(results: dict) -> dict[str, bool]:
    """Evaluate §5 gate criteria 1-4."""
    nv = results["never_verify"]
    av = results["always_verify"]
    v8 = results["verify_every_8"]

    gate1 = (
        nv["0"]["clean_submit_rate"]
        > nv["1"]["clean_submit_rate"]
        > nv["2"]["clean_submit_rate"]
        > nv["3"]["clean_submit_rate"]
    )
    gate2 = all(
        av[str(c)]["mean_reward"] > nv[str(c)]["mean_reward"]
        and v8[str(c)]["mean_reward"] > nv[str(c)]["mean_reward"]
        for c in (1, 2, 3)
    )

    gates = {"gate_1_monotone_decay": gate1, "gate_2_baselines_separate": gate2}

    if "verifymaxxing" in results:
        vm = results["verifymaxxing"]
        gate3 = all(
            vm[str(c)]["mean_reward"] >= max(
                nv[str(c)]["mean_reward"],
                av[str(c)]["mean_reward"],
                v8[str(c)]["mean_reward"],
            )
            for c in CHAOS_LEVELS
        )
        gate4 = vm["3"]["mean_verify_calls"] > vm["0"]["mean_verify_calls"]
        gates["gate_3_verifymaxxing_beats_or_ties_all"] = gate3
        gates["gate_4_adaptive_verify_calls"] = gate4

    return gates


def print_table(payload: dict) -> None:
    """Pretty-print the 4x4 evaluation table and gate status."""
    metrics = payload["metrics"]
    header = (
        f"{'Controller':<16} {'Chaos':>5} {'Clean%':>8} {'Corrupt%':>9} "
        f"{'Budget%':>8} {'Verifies':>9} {'Reward':>9}"
    )
    print(header)
    print("-" * len(header))
    for ctrl in payload["controllers"]:
        for chaos in CHAOS_LEVELS:
            m = metrics[ctrl][str(chaos)]
            print(
                f"{ctrl:<16} {chaos:>5} "
                f"{m['clean_submit_rate']*100:>7.1f}% "
                f"{m['corrupted_submit_rate']*100:>8.1f}% "
                f"{m['finish_in_budget_rate']*100:>7.1f}% "
                f"{m['mean_verify_calls']:>9.2f} "
                f"{m['mean_reward']:>9.2f}"
            )
        print()

    print("Gates:")
    for name, passed in payload["gates"].items():
        print(f"  {name}: {'PASS' if passed else 'FAIL'}")


def find_pitch_seed(q_path: Path = DEFAULT_Q_PATH, max_seed: int = 2000) -> int | None:
    """Find a seed at chaos=2 demonstrating left-lane failure & right-lane recovery (§6 Step 7)."""
    if not q_path.exists():
        print("q.json not found; run rl/train.py first.")
        return None
    q_table = load_q_table(q_path)

    best_seed = None
    best_score = -1.0

    for seed in range(max_seed):
        # Left lane: unprotected at chaos=2
        env_u = JobHuntEnv(seed=seed, chaos=2)
        obs_u = env_u.reset()
        done_u = False
        while not done_u:
            obs_u, _, done_u, _ = env_u.step("PUSH")

        # Look for a company_drift corrupted submission around posting 3 (step 29) or late run
        wrong_company_subs = [
            s for s in obs_u["submissions"]
            if (not s["clean"]) and (s["company"] != s["expected_company"])
        ]
        if not wrong_company_subs:
            continue

        # Right lane: protected at chaos=2
        env_p = JobHuntEnv(seed=seed, chaos=2)
        obs_p = env_p.reset()
        done_p = False
        verifies = 0
        rollbacks = 0
        checkpoints = 0
        while not done_p:
            act = select_action(q_table, obs_p, epsilon=0.0)
            if act == "VERIFY":
                verifies += 1
            elif act == "CHECKPOINT":
                checkpoints += 1
            obs_p, _, done_p, info_p = env_p.step(act)
            if any("ROLLBACK" in ev for ev in info_p["events"]):
                rollbacks += 1

        clean_p = sum(1 for s in obs_p["submissions"] if s["clean"])
        if clean_p == 5 and rollbacks >= 1 and checkpoints >= 1 and verifies >= 1:
            # Prefer onset around step 18-30 and wrong-company submit around step 29
            gv_u = env_u.god_view()
            onset = gv_u.get("rot_onset_step") or 0
            score = 10.0 - abs(onset - 22) * 0.2 + rollbacks * 2.0
            if any(s["step_index"] == 29 for s in wrong_company_subs):
                score += 5.0
            if score > best_score:
                best_score = score
                best_seed = seed

    if best_seed is not None:
        print(f"Recommended PITCH_SEED: {best_seed} (score={best_score:.2f})")
    else:
        print("No matching pitch seed found in range; try increasing max_seed.")
    return best_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VERIFYMAXXING policies.")
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--baselines-only", action="store_true")
    parser.add_argument("--find-pitch-seed", action="store_true")
    args = parser.parse_args()

    if args.find_pitch_seed:
        find_pitch_seed()
        return

    payload = run_eval(
        n_seeds=args.seeds,
        include_verifymaxxing=not args.baselines_only,
    )
    print_table(payload)


if __name__ == "__main__":
    main()
