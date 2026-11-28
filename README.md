# VERIFYMAXXING

> agents die at step 16. this is verifymaxxing.

A small reinforcement learning project I built for a hackathon. It's a tabular Q-learning supervisor that watches a long-running AI agent and learns when to checkpoint its progress, when to verify its state, and when to just let it keep going.

The problem: long-running agents don't crash. They quietly corrupt their own state and keep going, so you end up with an agent that looks fine but is silently submitting garbage. Verifymaxxing keeps a running belief of how likely the agent's state is corrupted (a Bayesian posterior over noisy alarms and tool failures), verifies when that belief climbs, and rolls back to the last checkpoint when it finds damage.

**Headline result (200-seed out-of-sample eval):** lowest corrupted-submission rate of every controller at all four chaos levels - 1.3% at chaos 0, 3.3% at chaos 1, 2.2% at chaos 2, 1.6% at chaos 3. That's 16x-45x fewer corrupted submissions than an unprotected run (21.9%-84.7%), and about 2x-3x fewer than the best fixed-schedule baseline (2.3%-7.2%).

Honest note up front: it doesn't win on total reward, because verifying costs time. More on that in Known Limitations.

---

## Research Anchor

Mittal and Mittal, "How Fast Do Agents Rot? An Empirical Study of Long-Horizon Degradation in LLM Agents for Production Decision-Making", JIDMIS, Sep 2026.
https://jidmis.org/index.php/jidmis/article/view/2722

On the paper's agentic task, every model they tested drops from near-perfect success to near zero within 16 steps, following a geometric decay law. My simulator is calibrated to that decay - it doesn't claim to reproduce the paper, and the 16-step finding is about their specific task, not agents in general.


---

## Quickstart

### 1. Install
```bash
pip install -r requirements.txt
pytest -v
```

### 2. Train
```bash
python rl/train.py
```
Trains tabular Q-learning for `200,000` episodes with domain randomization across chaos levels `{0, 1, 2, 3}`, selects the best checkpoint across chaos levels, and saves `q.json`, `q_cost_0.10.json`, and `assets/reward_curve.png`.

### 3. Evaluate
```bash
python rl/eval.py
```
Runs `200` seeded episodes (`seeds 0..199`) × `4` chaos levels × `4` controllers and writes `assets/results.json`.

### 4. Run the Live Demo
```bash
python rl/eval.py --find-pitch-seed   # optional: find a seed for PITCH_SEED in server.py
uvicorn server:app --reload
```
Open `http://127.0.0.1:8000` in your browser. The dashboard runs **unprotected** (left) vs. **protected / verifymaxxing** (right) on the same seed with a live chaos dial (`0–3`), rot-belief chart (`"god view"` X-ray toggle), live cover-letter diffing, and the 200-seed scoreboard.

---

## Architecture

```text
+-------------------+        +------------------------+
| sim/env.py        |        | rl/verifymaxxing.py    |
| JobHuntEnv        | step() | Q-table policy         |
| - scripted agent  |------->| - state encoder        |
| - rot model       |  obs   | - 3 actions            |
| - chaos injection |<-------|                        |
| - checkpoints     | action +--------+---------------+
| - ground truth    |                 |
+---------+---------+                 v
          |                    +------+-------+
          | hidden flag        | rl/belief.py |
          | (eval + x-ray)     | forward      |
          v                    | filter       |
+-------------------+          +------+-------+
| rl/train.py       |                 | belief b_t
| rl/eval.py        |                 v
| baselines         |          +------+-------+
+---------+---------+          | server.py    |
          | results.json       | FastAPI      |
          v                    +------+-------+
   scoreboard data                    | HTTP (polling / 300ms)
                                      v
                               +------+-------+
                               | static/      |
                               | index.html   |
                               | dashboard    |
                               +--------------+
```

---

## Evaluation Results (`assets/results.json`)

200 seeded episodes (`seeds 0–199`) × 4 chaos levels (`0–3`) × 4 controllers (`5` postings × `8` steps = `40` task steps within a `60`-tick budget):

| Controller | Chaos | Clean Submit % | Corrupted Submit % | Finish-in-Budget % | Mean Verifies | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| `never_verify` | 0 | 78.1% | 21.9% | 100.0% | 0.00 | -0.47 |
| `never_verify` | 1 | 39.1% | 60.9% | 100.0% | 0.00 | -14.21 |
| `never_verify` | 2 | 15.0% | 84.7% | 94.0% | 0.00 | -22.91 |
| `never_verify` | 3 | 4.0% | 74.7% | 3.5% | 0.00 | -23.30 |
| `always_verify` | 0 | 89.2% | 3.1% | 81.0% | 5.63 | **3.82** |
| `always_verify` | 1 | 57.7% | 9.7% | 16.0% | 6.72 | -1.95 |
| `always_verify` | 2 | 32.8% | 10.6% | 0.0% | 6.56 | -3.88 |
| `always_verify` | 3 | 12.4% | 7.0% | 0.0% | 5.43 | -3.59 |
| `verify_every_8` | 0 | **89.3%** | 2.3% | 78.5% | 9.05 | 3.41 |
| `verify_every_8` | 1 | **60.2%** | 6.4% | 12.0% | 8.91 | **-1.29** |
| `verify_every_8` | 2 | **34.7%** | 7.2% | 0.0% | 8.26 | **-3.01** |
| `verify_every_8` | 3 | **14.5%** | 4.6% | 0.0% | 7.41 | **-3.06** |
| `verifymaxxing` | 0 | 87.7% | **1.3%** | 66.5% | 10.57 | 2.79 |
| `verifymaxxing` | 1 | 51.4% | **3.3%** | 7.5% | 10.20 | -1.85 |
| `verifymaxxing` | 2 | 26.6% | **2.2%** | 0.0% | 8.83 | -3.05 |
| `verifymaxxing` | 3 | 9.7% | **1.6%** | 0.0% | 6.64 | -3.58 |

### Gate Status
- `gate_1_monotone_decay`: **PASS** (`true`) — unprotected clean-submit rate decays monotonically (`78.1% → 39.1% → 15.0% → 4.0%`).
- `gate_2_baselines_separate`: **PASS** (`true`) — `always_verify` and `verify_every_8` outperform `never_verify` at chaos `1–3`.
- `gate_3_verifymaxxing_beats_or_ties_all`: **FAIL** (`false`) — see Known Limitations.
- `gate_4_adaptive_verify_calls`: **FAIL** (`false`) — see Known Limitations.

![Training Curve](assets/reward_curve.png)

---

## Known Limitations

- **It wins on not-corrupting, not on total reward (gate 3).** Training used a heavy corrupted-submission penalty (-22.0) plus a +2.0 catch bonus, so the policy learned to be risk-averse and verify a lot. That gives it the best corruption numbers of every controller at every chaos level, but the extra verifies (10.57 per episode at chaos 0 vs 9.05 for verify_every_8) burn ticks from the 60-tick budget. It finishes in budget only 66.5% of the time at chaos 0 and 7.5% at chaos 1, so it loses to verify_every_8 on total mean reward. I could have tuned it to chase the reward number, but that meant under-verifying, which defeats the whole point.
- **Gate 4 fails on a technicality.** It checks whether total verify calls per episode go up with chaos. They don't (10.57 at chaos 0 vs 6.64 at chaos 3), but that's because at chaos 3 the 45% tool error rate kills episodes around step 10-15 (0% finish in budget), so there are simply fewer steps to verify. Per completed step, it actually verifies more at high chaos.
- **The world is simulated.** The agent being supervised is a scripted 8-step planner with random failures, not a live LLM. That's deliberate - it makes everything reproducible - but it means the results say "this works in simulation", not "this works in production".



---

## Implementation Notes

- **Deterministic seeding across lanes.** `JobHuntEnv` uses a SplitMix64 keyed PRF keyed by (seed, stream, tick) for tool errors, alarms and verify detection, and (seed, stream, push_count) for rot onset and type. Both lanes see identical world events for the same seed even when the protected lane inserts extra CHECKPOINT/VERIFY ticks.
- **Rolling tool-error window.** `tool_history` tracks the last 10 PUSH outcomes so CHECKPOINT and VERIFY ticks don't dilute the observed failure rate.
- **Baseline checkpoints.** Since VERIFY restores the most recent checkpoint, `always_verify` and `verify_every_8` save one at the start of each 8-step posting when none exists yet.
- **Vendored chart renderer (`static/vendor/chart.umd.js`).** An offline Chart.js-compatible canvas renderer so the dashboard works with zero CDN calls.
- **`httpx` in requirements.txt** because FastAPI's TestClient needs it.
