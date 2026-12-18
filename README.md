# EdgeOffload-RL
### Intelligent Task Offloading in Edge Computing Using Multi-Agent Reinforcement Learning

Five device agents decide, for every task they generate, whether to run it **Locally**, on a shared **Edge** server or in the **Cloud**. The project implements and compares multi-agent **Q-Learning** and multi-agent **DQN** in a shared simulation, evaluates them with three methods, and explains the DQN decisions with **SHAP** and **LIME**.

| Action | Meaning |
|---:|---|
| 0 | LOCAL - execute on the device |
| 1 | EDGE - offload to the shared nearby Edge server |
| 2 | CLOUD - offload to the remote Cloud server |

Each agent observes 9 features: task size, CPU demand, deadline, battery, local CPU speed, Edge load, network latency, uplink bandwidth, Cloud extra latency.

## 1. Quick start

Requires Python 3.10+ (tested with 3.12).

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt

py main.py                 # full validation, evaluation, integration, demo and XAI pipeline
py main.py --quick         # quicker check: skips DQN unit tests and uses at most 10 eval episodes
py main.py --train         # retrains Q-Learning and DQN first (time-consuming)
py demo.py                 # short task -> decision -> outcome demo
```

`main.py` sets the `PYTHONPATH` itself and runs, in order: unit tests, evaluation (Q-Learning vs DQN vs baselines with significance tests), agent-interaction scenarios, the hybrid 3xQ-Learning + 2xDQN integration test, the end-to-end demo, and the XAI pipeline (decision collection, SHAP, LIME, report). It stops at the first failure. Add `--quick` to skip the DQN unit-test module and cap evaluation at 10 episodes; this is a smoke test, not the full final evaluation.

If you want to run a single stage manually, set the path first (PowerShell: `$env:PYTHONPATH = ".;Person4_DQN_Evaluation;Q_learning"`, bash: `export PYTHONPATH=".:Person4_DQN_Evaluation:Q_learning"`).

## 2. Project structure

```text
main.py                      one-command pipeline
demo.py                      end-to-end demo (writes results/end_to_end_demo.md)
environment/                 simulation (config.py, environment.py, environment_tests.py)
agents/                      Agent, MultiAgentSystem, interaction scenarios, hybrid integration test
Q_learning/                  tabular Q-Learning (algorithms/, training/, tests/, models/, results/)
Person4_DQN_Evaluation/      DQN (dqn.py, dqn_training.py), evaluation.py, evaluation_report.md, models/, results/
XAI/                         SHAP and LIME on DQN decisions (+ xai_results.md, figures)
documentation/               environment and multi-agent documentation
results/                     interaction results, hybrid CSV, end-to-end demo
VALIDATION_REPORT.md         validation of the environment and of the integrated system
```

## 3. System overview

- **Environment** (`environment/`): `reset(seed)` returns one observation per device; `step({device: action})` returns `(observations, rewards, terminated, truncated, info)`, where `info["per_device"]` holds latency, energy, deadline outcome and reward per device and `info["metrics"]` holds average latency, total/average energy, deadline-violation rate and Edge utilization. Edge and Cloud capacity are shared by all devices choosing them in the same step, so the agents interact through contention. Details and formulas: `documentation/environment_documentation.md`.
- **Multi-agent system** (`agents/`): one independent agent per device, each with its own policy; `MultiAgentSystem` collects one action per agent, steps the environment once and hands each agent its own reward and next observation. The hybrid test runs three Q-Learning agents and two DQN agents in the same environment.
- **Q-Learning** (`Q_learning/`): tabular, discretized state, epsilon-greedy, one table per agent.
- **DQN** (`Person4_DQN_Evaluation/`): two hidden layers of 128 units, replay buffer, target network, one network per agent.
- **XAI** (`XAI/`): SHAP (KernelExplainer, global feature importance per Q-value) and LIME (local explanation of one real decision, including the outcome that decision produced).

## 4. Environment calibration (Phase 3)

The Phase 2 environment was recalibrated because it was almost unlearnable: only about 55% of tasks could meet their deadline under any action, Edge/Cloud were nearly never the best choice, and the battery lost about 1% per episode. Final changes: uplink 20 -> 80 Mbps, deadlines 100-1000 -> 150-1200 ms, battery 15000 -> 200 J, energy budget 500 -> 3 J, and the energy penalty is scaled up when the battery is low. Now about 86% of tasks are feasible and each of Local, Edge and Cloud is the fastest feasible choice for 20-35% of tasks (enforced by a unit test). See `documentation/environment_documentation.md`, section 11.

## 5. Results

100 evaluation episodes, 100 steps, 5 devices, seeds 10000-10099 (disjoint from the training seeds 42-2541), greedy policies. Full report: `Person4_DQN_Evaluation/evaluation_report.md`.

| Policy | Avg reward (5 devices) | Latency (ms) | Energy (J) | Deadline violations |
|---|---:|---:|---:|---:|
| Random | 168.90 | 415.8 | 0.821 | 25.5% |
| All-Local | 9.06 | 549.0 | 1.647 | 38.2% |
| All-Edge | 176.81 | 422.6 | 0.413 | 26.2% |
| All-Cloud | 218.54 | 380.2 | 0.413 | 22.0% |
| Greedy-Latency (rule) | 260.04 | 322.8 | 0.461 | 16.6% |
| **Q-Learning** | 263.52 | 330.9 | 0.467 | 16.1% |
| **DQN** | 260.49 | 335.3 | 0.441 | 16.0% |

| Q-Learning vs DQN | Q-Learning | DQN |
|---|---:|---:|
| Edge utilization | 22.60% | 28.76% |
| Share Local / Edge / Cloud | 17.9% / 22.3% / 59.8% | 16.9% / 60.0% / 23.1% |

**Interpretation.**
- Both learned systems clearly beat Random and every fixed policy and match the rule-based Greedy-Latency heuristic. The violation rate (about 16%) is close to the environment's floor (about 14% of tasks cannot meet their deadline with any action).
- Q-Learning obtains a slightly higher reward than DQN: difference -3.03 for DQN (about 1.2%), paired t-test p = 1.0e-12, Wilcoxon p = 1.3e-10, Cohen's d = -0.82. The difference is statistically reliable but small in practice. DQN uses less device energy; deadline violations do not differ significantly.
- The algorithms learned different strategies: Q-Learning prefers the Cloud (no contention), DQN prefers the Edge (lower latency while uncongested).
- Caveats: one training run per algorithm, a simplified simulator, and independent learners without communication.

## 6. Explainable AI

`XAI/xai_results.md` (generated from the actual outputs) contains the decision statistics, the SHAP ranking of features for Q(Local), Q(Edge), Q(Cloud) and a LIME explanation of one real decision together with its measured outcome. Figures: `XAI/shap_explanation.png`, `XAI/lime_explanation.png`. All explanations are computed on decisions that the trained DQN agent 0 actually took in 10 simulated episodes (`XAI/xai_decisions.csv`). SHAP values give magnitudes, not directions; LIME explains one decision locally and does not describe the whole policy. `battery_fraction` ranks high in the SHAP results although it varies little within an episode, so it may act partly as a proxy for the progress of the episode.

## 7. Requirement-to-evidence map

| Requirement | Where |
|---|---|
| Local / Edge / Cloud decisions in the environment | `environment/`, `results/end_to_end_demo.md` |
| Multi-agent system with demonstrated interaction | `agents/`, `results/agent_interaction_results.md`, `results/hybrid_multi_agent_results.csv` |
| Working Q-Learning and DQN | `Q_learning/`, `Person4_DQN_Evaluation/`, trained checkpoints in `models/` |
| Fair comparison | `Person4_DQN_Evaluation/evaluation_report.md`, `comparison_results.csv`, `results/comparison_summary.json` |
| At least two evaluation methods | metrics, baselines and paired significance tests (`evaluation.py`) |
| Two XAI methods on real decisions | `XAI/` (SHAP and LIME) |
| End-to-end evidence | `demo.py`, `results/end_to_end_demo.md`, `VALIDATION_REPORT.md` |
| Tests | `python -m unittest environment.environment_tests agents.agent_tests Q_learning.tests.q_learning_tests Person4_DQN_Evaluation.dqn_tests` |
