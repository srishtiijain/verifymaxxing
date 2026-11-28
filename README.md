# VERIFYMAXXING

> *agents die at step 16. this is verifymaxxing.*

VERIFYMAXXING is a reinforcement-learned tabular Q-learning supervisor for long-horizon AI agents. It monitors a 40-step agentic run tick by tick under a tight 60-tick budget, tracks a Bayesian rot-belief posterior over noisy alarms and tool failures, and learns **when to checkpoint progress**, **when to verify state against ground truth**, and **when to push on**.

**Headline finding (200-seed out-of-sample evaluation):** VERIFYMAXXING achieves the **lowest corrupted-submission rate of every controller across all four chaos levels** (`1.3%` at chaos 0, `3.3%` at chaos 1, `2.2%` at chaos 2, `1.6%` at chaos 3) — cutting corrupted submissions by **16×–45× vs. unprotected runs** (`21.9%–84.7%`) and **~2×–3× vs. the best fixed-schedule baseline** (`2.3%–7.2%`).

To our knowledge, nobody has productized a learned checkpoint policy (our novelty sweep was indicative, not exhaustive).

---

## Research Anchor

Mittal and Mittal, "How Fast Do Agents Rot? An Empirical Study of Long-Horizon Degradation in LLM Agents for Production Decision-Making", *Journal of Intelligent Decision Making and Information Science* (JIDMIS), published 2 Sep 2026.
https://jidmis.org/index.php/jidmis/article/view/2722

On the paper's agentic tool-use task, every model tested falls from near-perfect success to near zero within 16 steps, following a geometric law in a per-step reliability parameter driven by step count rather than context length.

- The simulator ([sim/env.py](sim/env.py)) is *calibrated* to the paper's geometric decay — it does not claim to reproduce the paper.
- Failure within 16 steps applies *on the paper's agentic task*, never "all agents die at step 16".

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

- **Headline strength vs. `gate_3` (mean reward):** Because training used a dominant corrupted-submission penalty (`-22.0`) and a `+2.0` catch bonus to eliminate under-verifying, `verifymaxxing` learned a **high-precision, risk-averse policy**. It achieves the lowest corrupted-submission rate of all controllers at every chaos level (**1.3%–3.3%**, beating `verify_every_8` at `2.3%–7.2%`, `always_verify` at `3.1%–10.6%`, and `never_verify` at `21.9%–84.7%`). However, under the canonical 60-tick budget (`+3.0` finish bonus, `-0.15` per verify), its extra verifications (`10.57` at chaos 0 vs. `5.63` for `always_verify` and `9.05` for `verify_every_8`) consume ticks and lower `finish_in_budget_rate` (`66.5%` at chaos 0, `7.5%` at chaos 1), causing `verifymaxxing` to trail `verify_every_8` on total mean reward (`gate_3 = false`), even though it dramatically beats `never_verify` everywhere and beats `always_verify` at chaos 1 and 2.
- **Why `gate_4` is `false` (verify calls at chaos 3 vs. chaos 0):** `mean_verify_calls` measures *total verifies per episode* (`10.57` at chaos 0 vs. `6.64` at chaos 3), not verifies per completed step. At chaos 3, the `45%` per-call tool error rate burns most of the 60-tick budget retrying failed `PUSH` calls and rolling back, ending episodes around step ~10–15 (`0%` finish-in-budget) before later postings are reached, so raw episode verify counts are lower even though per-step verification density is higher.
- **Synthetic scripted world:** The supervised agent is a deterministic 8-step-per-posting planner with stochastic rot rather than a live LLM; tool calls and rot events are simulated in memory.

---

## Implementation Notes

- **Deterministic cross-lane seeding**: `JobHuntEnv` uses a SplitMix64 keyed PRF (`_rng_u01(seed, stream, idx)`) keyed by `(seed, stream, tick)` for tool errors, alarms, and verify detection, and `(seed, stream, push_count)` for rot onset and rot type. Both lanes share identical pre-rollback world events for the same seed even when `protected` inserts `CHECKPOINT` / `VERIFY` ticks, while allowing clean recovery after rollback.
- **Rolling `tool_error_rate` window**: `tool_history` tracks the last 10 `PUSH` tool-call outcomes so `CHECKPOINT` and `VERIFY` ticks do not dilute the observed tool failure rate `e[chaos]`.
- **Baseline checkpoints**: Because `VERIFY` restores from the most recent checkpoint, `always_verify` and `verify_every_8` save a checkpoint at the start of each 8-step posting (`step_index % 8 == 0`) when none exists at that step yet.
- **Vendored chart renderer (`static/vendor/chart.umd.js`)**: Ships with an offline Chart.js-compatible canvas UMD implementation (`new Chart(ctx, config)`) so the dashboard works with zero CDN calls.
- **`httpx` in `requirements.txt`**: Included alongside the pinned stack because FastAPI's `TestClient` requires `httpx`.
