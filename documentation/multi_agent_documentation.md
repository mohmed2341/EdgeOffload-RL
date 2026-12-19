# Multi-Agent System Documentation

Owner: Person 2 (Mohamed Medhat Saer)
Files: `agents/agent.py`, `agents/multi_agent_system.py`, `agents/agent_tests.py`, `agents/run_interaction_scenarios.py`, `agents/hybrid_multi_agent_test.py`
Results: `results/agent_interaction_results.md`, `results/agent_decision_log.csv`

## 1. Purpose and scope

This component turns the shared environment into a multi-agent decision problem. Each of the five simulated devices is represented by one independent agent. Every step, each agent observes its own task and system state and chooses where to run the task: LOCAL, EDGE, or CLOUD.

This component does **not** implement the Q-Learning or DQN training algorithms themselves (those live in `Q_learning/` and `Person4_DQN_Evaluation/`). Instead, `Agent` and `MultiAgentSystem` define the `Policy` interface that both algorithms plug into. In the integrated hybrid system (matching `demo.py build_system()` and `agents/hybrid_multi_agent_test.py`), agents 0–2 run trained Q-Learning policies through `QLearningAdapter` and agents 3–4 run trained DQN policies loaded with `load_dqn_checkpoint`.

## 2. Architecture

```text
                +------------------------------+
                |   EdgeComputingEnvironment   |  (Person 1)
                |  tasks, latency, energy,     |
                |  shared Edge/Cloud CPU load  |
                +---------------+--------------+
                    observations | ^ actions {device_id: action_id}
                    rewards      | |
                                 v |
                +---------------+--+-----------+
                |       MultiAgentSystem       |  (Person 2)
                |  collects actions, calls     |
                |  env.step(), hands feedback  |
                +--+-----+-----+-----+-----+---+
                   |     |     |     |     |
                Agent0 Agent1 Agent2 Agent3 Agent4
                   |     |     |     |     |
                Q-Tab  Q-Tab  Q-Tab  DQN    DQN    (independent policies;
                (0)    (1)    (2)    (3)    (4)     adapters / checkpoints)
```

Responsibilities are split in three layers:

| Layer | Owns | Does not do |
|---|---|---|
| Environment | Tasks, latency, energy, battery drain, reward, shared Edge and Cloud capacity and Edge load | Decide actions |
| MultiAgentSystem | Gathering all actions, calling `env.step()`, distributing feedback | Compute Edge load or rewards |
| Agent + Policy | One device's observation handling and decision | Read other agents' observations, actions, or rewards |

## 3. Agent roles and independent-learner design

There are five agents with IDs 0 to 4. Agent `i` represents device `i` of the environment. All agents are **independent learners**:

- Each agent owns its own separate policy instance (separate Q-table for agents 0–2, separate DQN network for agents 3–4). There is **no** parameter sharing and **no** agent-to-agent communication.
- Each agent receives only its own observation (its own task plus the shared system state visible to its device).
- Each agent chooses one action for its own task.
- Each agent receives only its own reward and next observation.

Agents interact indirectly through the shared Edge and Cloud resources. When multiple agents select EDGE in the same step, `EdgeComputingEnvironment` divides Edge CPU capacity equally among them and increases `edge_load_fraction`, affecting latency and reward for every agent. When multiple agents select CLOUD in the same step, Cloud CPU capacity is likewise divided equally among them.

The system requires at least two agents (`MIN_NUM_DEVICES = 2`). The default configuration runs five agents (`DEFAULT_NUM_DEVICES = 5`).

## Agent Specification

The final system uses 3 Q-Learning agents and 2 DQN agents (verified in `agents/hybrid_multi_agent_test.py` and logged in `results/hybrid_multi_agent_results.csv`); the fixed and random policies are baselines.

The shared observation vector has 9 features in the exact order defined by `OBSERVATION_FEATURES` in `environment/config.py`:

`task_size_mb`, `cpu_cycles_giga`, `deadline_ms`, `battery_fraction`, `local_cpu_ghz`, `edge_load_fraction`, `edge_network_latency_ms`, `uplink_bandwidth_mbps`, `cloud_extra_latency_ms`.

| Agent | Device | Algorithm / Policy | Role | State (9 features in order) | Actions | Reward |
|---|---|---|---|---|---|---|
| 0 | Device 0 | Q-Learning via `QLearningAdapter` (`Q_learning/models/q_tables.pkl`, agent 0) | Independent learner for its own device; interacts only through shared Edge/Cloud contention | `task_size_mb`, `cpu_cycles_giga`, `deadline_ms`, `battery_fraction`, `local_cpu_ghz`, `edge_load_fraction`, `edge_network_latency_ms`, `uplink_bandwidth_mbps`, `cloud_extra_latency_ms` | `0=LOCAL`, `1=EDGE`, `2=CLOUD` | Exact formula from section 8 of `documentation/environment_documentation.md` (below) |
| 1 | Device 1 | Q-Learning via `QLearningAdapter` (`Q_learning/models/q_tables.pkl`, agent 1) | Independent learner for its own device; interacts only through shared Edge/Cloud contention | `task_size_mb`, `cpu_cycles_giga`, `deadline_ms`, `battery_fraction`, `local_cpu_ghz`, `edge_load_fraction`, `edge_network_latency_ms`, `uplink_bandwidth_mbps`, `cloud_extra_latency_ms` | `0=LOCAL`, `1=EDGE`, `2=CLOUD` | Exact formula from section 8 of `documentation/environment_documentation.md` (below) |
| 2 | Device 2 | Q-Learning via `QLearningAdapter` (`Q_learning/models/q_tables.pkl`, agent 2) | Independent learner for its own device; interacts only through shared Edge/Cloud contention | `task_size_mb`, `cpu_cycles_giga`, `deadline_ms`, `battery_fraction`, `local_cpu_ghz`, `edge_load_fraction`, `edge_network_latency_ms`, `uplink_bandwidth_mbps`, `cloud_extra_latency_ms` | `0=LOCAL`, `1=EDGE`, `2=CLOUD` | Exact formula from section 8 of `documentation/environment_documentation.md` (below) |
| 3 | Device 3 | DQN via `load_dqn_checkpoint` (`Person4_DQN_Evaluation/models/dqn_agents.pt`, agent 3) | Independent learner for its own device; interacts only through shared Edge/Cloud contention | `task_size_mb`, `cpu_cycles_giga`, `deadline_ms`, `battery_fraction`, `local_cpu_ghz`, `edge_load_fraction`, `edge_network_latency_ms`, `uplink_bandwidth_mbps`, `cloud_extra_latency_ms` | `0=LOCAL`, `1=EDGE`, `2=CLOUD` | Exact formula from section 8 of `documentation/environment_documentation.md` (below) |
| 4 | Device 4 | DQN via `load_dqn_checkpoint` (`Person4_DQN_Evaluation/models/dqn_agents.pt`, agent 4) | Independent learner for its own device; interacts only through shared Edge/Cloud contention | `task_size_mb`, `cpu_cycles_giga`, `deadline_ms`, `battery_fraction`, `local_cpu_ghz`, `edge_load_fraction`, `edge_network_latency_ms`, `uplink_bandwidth_mbps`, `cloud_extra_latency_ms` | `0=LOCAL`, `1=EDGE`, `2=CLOUD` | Exact formula from section 8 of `documentation/environment_documentation.md` (below) |

*Note:* The state, action, and reward are identical for all agents and are defined by the environment.

Reward formula (copied verbatim from section 8 of `documentation/environment_documentation.md`):

```text
latency_ratio = min(latency_ms / deadline_ms, 2.0)
energy_ratio = min(energy_j / energy_budget_j, 2.0)
deadline_violation = 1 if latency_ms > deadline_ms else 0

battery_scale = 1 + 2.0 * (1 - battery_fraction)      # low battery -> energy costs more

reward = 1
         - 0.40 * latency_ratio
         - 0.20 * battery_scale * energy_ratio
         - 1.00 * deadline_violation
         - 0.10 * edge_load_fraction
```

Role notes:
- **Agent 0 (Device 0):** Decides offloading for Device 0 using its own discretized tabular Q-Learning policy wrapped by `QLearningAdapter`.
- **Agent 1 (Device 1):** Decides offloading for Device 1 using its own discretized tabular Q-Learning policy wrapped by `QLearningAdapter`.
- **Agent 2 (Device 2):** Decides offloading for Device 2 using its own discretized tabular Q-Learning policy wrapped by `QLearningAdapter`.
- **Agent 3 (Device 3):** Decides offloading for Device 3 using its own trained PyTorch DQN policy (`DQNPolicy`) loaded from `dqn_agents.pt`.
- **Agent 4 (Device 4):** Decides offloading for Device 4 using its own trained PyTorch DQN policy (`DQNPolicy`) loaded from `dqn_agents.pt`.

In `demo.py`, `agents/run_interaction_scenarios.py` Scenario 6, and `agents/hybrid_multi_agent_test.py`, all five agents run with `explore=False` (greedy action selection). In Scenario 6, the helper `collect_episode_decisions()` in `agents/run_interaction_scenarios.py` is called with `update_policies=False` (a parameter of that helper, not of `MultiAgentSystem`), so `distribute_feedback()` is skipped and loaded policies stay frozen. In `demo.py` and `agents/hybrid_multi_agent_test.py`, `distribute_feedback()` is still called, so policies update in memory (checkpoints on disk are not overwritten).

All five devices use the same `DeviceConfig` (identical CPU, battery, bandwidth, power). Agents differ only in their algorithm (agents 0–2 Q-Learning, 3–4 DQN) and in the random tasks they receive; they interact only through shared Edge/Cloud contention.

## 4. Shared contract and Phase 3 calibrated environment

The agents use the shared contract in `environment/config.py` and `environment/environment.py` without redefining it.

**Observation (9 features, fixed order):** `OBSERVATION_FEATURES` in `environment/config.py`. `Agent.vectorize()` converts the environment's dictionary into a NumPy float vector in that exact order and raises `ValueError` if any feature is missing.

**Actions:** `0 = LOCAL`, `1 = EDGE`, `2 = CLOUD` (`OffloadAction` in `environment/config.py`). `Agent.act()` validates every returned action with `OffloadAction(...)` and raises `ValueError` for anything else.

**Reward formula (current Phase 3 implementation, `environment/environment.py`):**

Computed exclusively by `EdgeComputingEnvironment._calculate_reward(latency_ms, energy_j, deadline_ms, edge_load, battery_fraction)`:

```text
latency_ratio = min(latency_ms / deadline_ms, 2.0)
energy_ratio  = min(energy_j / energy_budget_j, 2.0)
missed        = 1.0 if latency_ms > deadline_ms else 0.0
battery_scale = 1.0 + low_battery_energy_multiplier * (1.0 - battery_fraction)
reward        = 1.0
                - 0.40 * latency_ratio
                - 0.20 * battery_scale * energy_ratio
                - 1.00 * missed
                - 0.10 * edge_load
```

where `battery_fraction` is the device's remaining battery fraction before subtracting the current task's `energy_j`, and `edge_load` is the post-step `edge_load_fraction`. Because `battery_scale = 1.0 + 2.0 * (1.0 - battery_fraction)`, energy-heavy choices become more costly as the device battery drains.

**Current default configuration values (`environment/config.py`):**

| Group | Parameter | Value |
|---|---|---|
| Simulation | `RANDOM_SEED` | `42` |
| Simulation | `DEFAULT_NUM_DEVICES` / `MIN_NUM_DEVICES` | `5` / `2` |
| Simulation | `MAX_STEPS_PER_EPISODE` | `100` |
| Device | `local_cpu_ghz` | `2.0` |
| Device | `local_power_w` | `3.0` |
| Device | `battery_capacity_j` | `200.0` |
| Device | `initial_battery_fraction` | `1.0` |
| Device | `uplink_bandwidth_mbps` | `80.0` |
| Device | `radio_power_w` | `1.5` |
| Device | `edge_network_latency_ms` | `10.0` |
| Edge | `cpu_capacity_gcycles_per_s` | `40.0` |
| Edge | `initial_load_fraction` | `0.20` |
| Edge | `measurement_window_s` | `1.0` |
| Edge | `max_load_fraction` | `1.0` |
| Cloud | `cpu_capacity_gcycles_per_s` | `100.0` |
| Cloud | `cloud_extra_latency_ms` | `40.0` |
| Task | `min_size_mb` – `max_size_mb` | `0.5` – `5.0` |
| Task | `min_cpu_cycles_giga` – `max_cpu_cycles_giga` | `0.2` – `2.0` |
| Task | `min_deadline_ms` – `max_deadline_ms` | `150.0` – `1200.0` |
| Task | `energy_budget_j` | `3.0` |
| Reward | `latency` weight | `0.40` |
| Reward | `energy` weight | `0.20` |
| Reward | `deadline_violation` weight | `1.00` |
| Reward | `edge_load` weight | `0.10` |
| Reward | `low_battery_energy_multiplier` | `2.0` |
| Caps | `LATENCY_RATIO_CAP` / `ENERGY_RATIO_CAP` | `2.0` / `2.0` |

**Environment API:**

```python
observations, info = env.reset(seed=42)
observations, rewards, terminated, truncated, info = env.step(actions)   # actions = {device_id: action_id}
```

## 5. Components

### `Transition` (`agents/agent.py`)
A frozen record of one learning sample: `state`, `action`, `reward`, `next_state`, `done`. `state` and `next_state` are NumPy vectors in the shared feature order.

### `Policy` (`agents/agent.py`)
The interface that every decision algorithm implements:

| Method | Meaning |
|---|---|
| `select_action(state, explore=True) -> int` | Return `0`, `1`, or `2` for the given state vector. Required. |
| `update(transition) -> None` | Learn from one transition. Optional; the default does nothing. |

Included baseline policies (used in unit tests and baseline scenarios):
- `RandomPolicy(seed)` picks a uniformly random action and is reproducible with a seed.
- `FixedActionPolicy(action)` always returns the same action.

### `Agent` (`agents/agent.py`)
Represents one device:

| Method | Responsibility |
|---|---|
| `vectorize(observation)` | Convert the observation dictionary into a vector in the shared order. |
| `act(observation)` | Ask the policy for an action, validate it, and remember the state and action. |
| `receive_feedback(reward, next_observation, done)` | Pair the reward with the remembered state and action, build a `Transition`, pass it to `policy.update()`, and update counters. |
| `reset_episode()` | Clear per-episode bookkeeping. The policy keeps what it learned. |

### `MultiAgentSystem` (`agents/multi_agent_system.py`)
Coordinates all agents around one environment:

| Method | Responsibility |
|---|---|
| `select_actions(observations)` | Ask each agent for its action using only its own observation. Returns `{agent_id: action}`. |
| `distribute_feedback(rewards, next_observations, done)` | Give each agent its own reward and next observation. |
| `step(env, observations)` | One full cycle: decide, call `env.step()`, give feedback. Returns a `StepResult`. |
| `run_episode(env, seed, max_steps)` | Play an episode until `terminated`, `truncated`, or `max_steps`. Returns an `EpisodeLog`. |

`StepResult` holds the actions, rewards, next observations, transitions, termination flags, the environment's `info`, and `edge_requests` (how many agents chose EDGE, for logging only). `EpisodeLog` keeps all steps and offers `cumulative_rewards()` and `summary()`, which averages the environment's own metrics.

### `QLearningAdapter` (`agents/hybrid_multi_agent_test.py`)
Wraps a `QLearningAgent` (which expects an observation dictionary) so it conforms to the `Policy` interface (which passes a 9-element NumPy vector). It reconstructs the dict using `OBSERVATION_FEATURES` before calling `select_action` and `update`.

### Interaction runner and decision logger (`agents/run_interaction_scenarios.py`)
Runs baseline scenarios (Scenarios 1–5), the trained hybrid scenario (Scenario 6: 3 Q-Learning + 2 DQN, greedy, frozen policies, 100 steps, seed 42), and three stress-test condition scenarios built with `dataclasses.replace` on `DEFAULT_CONFIG` (Scenario 7: high Edge load `initial_load_fraction=0.8`; Scenario 8: low battery `initial_battery_fraction=0.2`; Scenario 9: tight deadlines `150–400 ms`). Writes `results/agent_interaction_results.md`, and logs every step and agent decision from Scenario 6 to `results/agent_decision_log.csv` (500 rows, 19 unique columns: `step`, `agent_id`, `algorithm`, `task_size_mb`, `cpu_cycles_giga`, `deadline_ms`, `battery_fraction`, `local_cpu_ghz`, `edge_load_fraction`, `edge_network_latency_ms`, `uplink_bandwidth_mbps`, `cloud_extra_latency_ms`, `action`, `action_name`, `reward`, `latency_ms`, `energy_j`, `deadline_met`, `edge_utilization_after_step`). If checkpoints or `torch` are missing, Scenario 6 skips with a clear message instead of crashing.

## 6. Interaction flow and timing

One step works like this:

1. The system has one observation per agent (from `reset()` or the previous `step()`).
2. Each agent calls `act()` with its own observation and returns an action.
3. The system builds `{0: a0, 1: a1, 2: a2, 3: a3, 4: a4}` and calls `env.step(actions)`.
4. The environment executes all tasks simultaneously and returns rewards and the observation of the **next** task.
5. During training (or when the `collect_episode_decisions()` helper in `agents/run_interaction_scenarios.py` is called with `update_policies=True`; `update_policies` is a parameter of that helper, not of `MultiAgentSystem`), each agent receives its reward and next observation through `receive_feedback()`. During greedy evaluation in Scenario 6 (`collect_episode_decisions(..., update_policies=False)`) and `Person4_DQN_Evaluation/evaluation.py` (which only calls `system.select_actions()`), `distribute_feedback()` is skipped so loaded policies remain frozen.

**Timing rule.** The environment returns the reward for the task that was just executed, together with the observation of the next task. Each agent therefore remembers the state and action from `act()` and uses them when the reward arrives, so the transition is `(state_t, action_t, reward_t, state_t+1)`. Similarly, `results/agent_decision_log.csv` stores the pre-step observation the agent actually acted on in the 9 `OBSERVATION_FEATURES` columns (including `edge_load_fraction`), and the post-step Edge utilization in `edge_utilization_after_step`.

## 7. Shared Edge and Cloud resource handling

There is one Edge server and one Cloud server shared by all devices. The environment is the only component that computes CPU capacity sharing (`cpu_capacity / max(1, count)`), `edge_load_fraction`, and their effects on latency and reward. `MultiAgentSystem` only counts `edge_requests` for logging. The `edge_load_fraction` an agent sees in its next observation comes from the environment and is identical for all agents.

## 8. Integration with Q-Learning and DQN

Both algorithms plug into `Agent` and `MultiAgentSystem` as independent learners (one policy object per agent, no parameter sharing):

- **Q-Learning (agents 0–2):** Loaded from `Q_learning/models/q_tables.pkl` via `load_agents()`. Each agent has its own discretized Q-table (`StateDiscretizer` inside `QLearningAgent`) and is adapted to the `Policy` interface via `QLearningAdapter`.
- **DQN (agents 3–4):** Loaded from `Person4_DQN_Evaluation/models/dqn_agents.pt` via `load_dqn_checkpoint()`. Each `DQNPolicy` directly implements `Policy`, receives the raw 9-element state vector, and scales inputs internally via `feature_scales` in `DQNNetwork`.

See `demo.py` (`build_system()`) and `agents/hybrid_multi_agent_test.py` for the exact construction used in the hybrid system.

### Hybrid integration test and log file (`agents/hybrid_multi_agent_test.py`)
`agents/hybrid_multi_agent_test.py` loads `Q_learning/models/q_tables.pkl` (agents 0–2 via `QLearningAdapter`) and `Person4_DQN_Evaluation/models/dqn_agents.pt` (agents 3–4), runs one 100-step episode with `seed=42` and `explore=False`, asserts that all 5 agents participated, both algorithms selected actions, rewards are finite, and all 500 rows (`100 steps × 5 agents`) were recorded. It calls `system.distribute_feedback(...)` each step (updating Q-tables and DQN replay/training state in memory without overwriting checkpoints on disk) and writes `results/hybrid_multi_agent_results.csv` with these 10 columns:

| Column | Meaning |
|---|---|
| `step` | 1-based step index (`1..100`) |
| `agent_id` | Device/agent ID (`0..4`) |
| `algorithm` | `Q-Learning` (agents 0–2) or `DQN` (agents 3–4) |
| `action` | Chosen action ID (`0`=LOCAL, `1`=EDGE, `2`=CLOUD) |
| `reward` | Step reward returned by `env.step()` for that agent |
| `latency_ms` | Task latency from `info["per_device"][agent_id]` |
| `energy_j` | Device-side energy from `info["per_device"][agent_id]` |
| `deadline_met` | Boolean indicating whether latency met the deadline |
| `deadline_violation` | Boolean inverse of `deadline_met` |
| `edge_utilization` | Post-step `edge_load_fraction` from `info["per_device"][agent_id]` |

## 9. Testing

Current measured unit test counts (PowerShell with `$env:PYTHONPATH = ".;Person4_DQN_Evaluation;Q_learning"`):

| Test module | Tests | What is checked |
|---|---:|---|
| `environment.environment_tests` | 20 | Environment API, latency/energy/battery drain, battery-aware reward, feasibility calibration, per-device outcome fields |
| `agents.agent_tests` | 31 | `Agent`, `MultiAgentSystem` setup/decisions/Edge sharing/timing/episodes (25 tests), plus decision-log columns, unique headers matching `OBSERVATION_FEATURES`, 500-row count, acted-on observation alignment, frozen-policy evaluation, CSV writing, and missing-checkpoint skip (6 tests) |
| `Q_learning.tests.q_learning_tests` | 13 | Q-Learning discretization, updates, checkpoint save/load, and integration |
| `Person4_DQN_Evaluation.dqn_tests` | 11 | DQN network, replay buffer, training step, checkpoint save/load, and multi-agent integration |
| Total (3-module command below) | **64** | `environment.environment_tests`, `agents.agent_tests`, `Q_learning.tests.q_learning_tests` |
| Total (all 4 modules) | **75** | Adding `Person4_DQN_Evaluation.dqn_tests` |

Run from the project root:

```powershell
$env:PYTHONPATH = ".;Person4_DQN_Evaluation;Q_learning"
py -m unittest environment.environment_tests agents.agent_tests Q_learning.tests.q_learning_tests
python -m agents.run_interaction_scenarios
```

The second command regenerates `results/agent_interaction_results.md` and `results/agent_decision_log.csv` from real runs with seed 42.

## 10. Design decisions and reasons

| Decision | Reason |
|---|---|
| Agent separated from the learning algorithm through `Policy` | Q-Learning and DQN can plug into the same coordinator without modifying `Agent` or `MultiAgentSystem` |
| Independent learners (separate policy per agent, no sharing) | Matches the deployed hybrid setup (3 Q-tables + 2 DQN networks) and avoids coupling heterogeneous algorithms |
| The environment owns Edge/Cloud sharing and reward | One shared definition across all algorithms and baselines |
| Actions collected into one dictionary per step | Matches `env.step(actions)` and keeps decisions simultaneous |
| State and action remembered until feedback arrives | Pairs `reward_t` with `(state_t, action_t)` instead of `state_t+1` |
| Scenario 6 and `evaluation.py` freeze policies; `demo.py` and `hybrid_multi_agent_test.py` update only in memory | Scenario 6 (`collect_episode_decisions(..., update_policies=False)`) and `Person4_DQN_Evaluation/evaluation.py` (which only calls `system.select_actions()`) never call `distribute_feedback()`, keeping policies frozen. `demo.py` and `agents/hybrid_multi_agent_test.py` run greedily (`explore=False`) but still call `distribute_feedback()`, so `QLearningAgent.update()` updates Q-tables in memory and `DQNPolicy.update()` appends to the replay buffer and runs `train_step()` once `batch_size` (64) transitions are buffered; none of them save checkpoints to disk (`save_agents` / `save_dqn_checkpoint` are not called). |
| Separate outcome column `edge_utilization_after_step` | Keeps all 19 CSV header names unique so tools like `Import-Csv` and `pandas` parse cleanly while preserving the exact `OBSERVATION_FEATURES` names for the pre-step observation |
| Scenario results and decision log generated by scripts | Guarantees all numbers come from actual runs |

## 11. Assumptions, measured highlights, and limitations

- The agents rely on the shared contract (9 features, actions `0`/`1`/`2`, shared reward and API) defined in `environment/config.py`.
- In the regenerated single-episode runs (`results/agent_interaction_results.md`, 100 steps, seed 42):
  - **Best non-learning baseline:** **All CLOUD** (cumulative reward `223.6`, avg latency `380.6 ms`, violation rate `0.210`). By contrast, All LOCAL is now the worst baseline (`5.7` cumulative reward, `549.3 ms` avg latency, `0.388` violation rate) after the Phase 3 recalibration raised uplink bandwidth to `80.0 Mbps` and added the battery-scaled energy penalty.
  - **Trained hybrid system (Scenario 6, 3 Q-Learning + 2 DQN, greedy, frozen):** cumulative reward `274.228` (outperforming All CLOUD by `50.6` reward units on this episode), avg latency `323.0 ms`, violation rate `0.142`, avg Edge utilization `0.265`, avg agents choosing EDGE per step `2.26`. The two algorithms exhibit distinct learned preferences: Q-Learning agents (0–2) choose CLOUD 50.0%–61.0% of the time, while DQN agents (3–4) choose EDGE 74.0%–82.0% of the time. This is a single 100-step episode; over 100 evaluation episodes (seeds `10000–10099`), `Person4_DQN_Evaluation/evaluation_report.md` shows the learned policies roughly on par with the rule-based Greedy-Latency baseline (Greedy-Latency: avg reward `260.04`, latency `322.8 ms`, energy `0.461 J`, violation rate `16.6%`; Q-Learning: avg reward `263.52`, latency `330.9 ms`, energy `0.467 J`, violation rate `16.1%`; DQN: avg reward `260.49`, latency `335.3 ms`, energy `0.441 J`, violation rate `16.0%`).
  - **Condition scenarios (Scenarios 7–9, 100 steps, seed 42, baseline policies):**
    - High Edge load (`EdgeConfig.initial_load_fraction = 0.8`): **All CLOUD** highest (`193.6` reward); All EDGE dropped to `148.1` (`0.937` avg Edge utilization). In the current environment, background Edge load (initial_load_fraction) affects only the observation and the reward's edge-load penalty (0.1 x load); Edge latency depends only on how many agents share the Edge in that step. So All EDGE latency and violation rate are unchanged in Scenario 7 and the reward drop is due to the penalty term only. This is a modeling limitation of the environment.
    - Low battery (`DeviceConfig.initial_battery_fraction = 0.2`): **All CLOUD** highest (`201.6` reward); energy-intensive All LOCAL dropped to `-56.6` (`823.9 J` total energy).
    - Tight deadlines (`TaskConfig: 150–400 ms`): violation rates jumped to `0.706–0.822`; **Random (seeded)** scored highest (`-178.8` reward, `0.706` violation rate), just ahead of All CLOUD (`-179.5`, `0.754`).
- All episode results in `results/agent_interaction_results.md` (Scenarios 3 and 6–9) are single 100-step episodes with seed 42, not multi-seed statistical averages. (For 100-episode evaluation on disjoint seeds `10000–10099`, see `Person4_DQN_Evaluation/evaluation_report.md`.)
- Energy is device-side only (Edge and Cloud server energy are not modeled), and `edge_utilization` is a model-based average over the 1.0 s measurement window rather than hardware telemetry or a queue model.
- `terminated` is always `False` in the environment, so episodes end by `truncated` at `100` steps.
- Agents do not communicate directly; coordination happens only through shared Edge and Cloud contention.
- In `results/agent_decision_log.csv`, all 19 column names are unique: `edge_load_fraction` is the pre-step observation feature the agent acted on, and `edge_utilization_after_step` is the post-step Edge utilization produced by `env.step()`.
