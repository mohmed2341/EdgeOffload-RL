# Validation Report (Phase 3)

## Scope
Validation of the environment and of the integrated system (environment, agents, Q-Learning, DQN, evaluation, XAI).

## Environment contract
- Five devices by default; actions `0 = Local`, `1 = Edge`, `2 = Cloud`.
- Nine observation features in the order of `OBSERVATION_FEATURES` (`environment/config.py`).
- `reset(seed)` returns per-device observations and an info dict.
- `step(actions)` needs exactly one valid action per device and returns `(observations, rewards, terminated, truncated, info)`; `info["per_device"]` has action, latency, energy, deadline outcome and reward per device, `info["metrics"]` has average latency, total/average energy, deadline-violation rate, Edge utilization and the number of Edge tasks.
- Edge and Cloud CPU capacity is split equally among the devices that select them in the same step. Only device-side energy is modeled (local computation, radio transmission).
- `edge_utilization` is a modeled average CPU utilization over a fixed measurement window: `min(1, 0.2 + edge_work / (edge_capacity * window))`. It is not hardware telemetry and does not model queues.

## Calibration findings and fixes
| Finding (Phase 2 configuration) | Fix |
|---|---|
| Only ~55% of tasks could meet the deadline with any action; Edge/Cloud best for <10% of tasks (20 Mbps uplink, tasks up to 5 MB) | Uplink 80 Mbps, deadlines 150-1200 ms: ~86% feasible, Local/Edge/Cloud each best for 20-35% of tasks |
| Battery lost ~1% per 100 steps, so `battery_fraction` carried no information | Battery 200 J; energy penalty scaled by `1 + 2 * (1 - battery_fraction)`; energy budget 3 J |
| Q-Learning and DQN were statistically indistinguishable and both preferred Local ~75% | After the fix both clearly beat all baselines and differ significantly (see evaluation report) |
| Evaluation seeds (42-141) overlapped the Q-Learning training seeds | Evaluation uses seeds 10000-10099 |
| No single entry point, empty/duplicated documentation files, outdated README | `main.py`, `demo.py`, regenerated README and reports, empty files removed |

## Tests
`py -m unittest environment.environment_tests agents.agent_tests Q_learning.tests.q_learning_tests Person4_DQN_Evaluation.dqn_tests` -> 69 tests (environment 20, agents 25, Q-Learning 13, DQN 11), all passing. New environment tests cover the battery drain, the battery-aware reward, config feasibility and the per-device outcome fields.

## End-to-end verification
`py main.py` (no manual edits; from the project root) runs: unit tests -> evaluation -> interaction scenarios -> hybrid 3xQ-Learning + 2xDQN integration test -> end-to-end demo -> XAI (decisions, SHAP, LIME, report). Evidence: `results/end_to_end_demo.md` (task input, selected action, measured outcome for every device and step), `results/hybrid_multi_agent_results.csv`, `Person4_DQN_Evaluation/results/comparison_summary.json`, `XAI/xai_results.md`.

## Limitations
- Simplified simulation, not a calibrated physical testbed; Cloud/Edge energy is not modeled.
- One training run (seed 42) per algorithm; no confidence intervals over training seeds.
- Agents are independent learners (interaction happens only through shared Edge/Cloud contention).
- About 14% of generated tasks cannot meet their deadline with any action, so a violation-rate floor exists by construction.
