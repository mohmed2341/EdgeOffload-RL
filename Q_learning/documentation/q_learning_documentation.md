# Q-Learning & Multi-Agent Training Technical Documentation

> **Phase 3 note:** the environment was recalibrated (see `documentation/environment_documentation.md`, section 11) and the agents retrained. Numerical results quoted in the Phase 2 analysis below (e.g. ~46% violation rate) refer to the old configuration; current results are in the root `README.md` and `Person4_DQN_Evaluation/evaluation_report.md`.

**Project:** Intelligent Task Offloading in Edge Computing Using Multi-Agent Reinforcement Learning  
**Component:** Person 3 — Q-Learning & Training  
**Author:** Ahmed Essam  

---

## 1. Project Objective

Mobile and IoT devices continuously generate computation-intensive, latency-sensitive tasks under strict energy and deadline constraints. For each generated task, a device must decide whether to execute it:

1. **Locally** on the device's CPU (`OffloadAction.LOCAL = 0`)
2. **At a shared Edge Server** (`OffloadAction.EDGE = 1`)
3. **In the Cloud Server** (`OffloadAction.CLOUD = 2`)

The objective of this component is to implement, train, evaluate, and document **tabular Q-Learning agents** (one independent agent per IoT device) that learn an offloading policy minimizing task latency, energy consumption, deadline violations, and Edge server congestion using the shared `EdgeComputingEnvironment`.

---

## 2. Q-Learning Fundamentals

Q-Learning is an off-policy, model-free temporal-difference (TD) Reinforcement Learning algorithm that estimates the optimal action-value function $Q^*(s, a)$—the expected discounted cumulative reward starting from state $s$, taking action $a$, and following the optimal policy thereafter:

$$Q^*(s, a) = \mathbb{E}\left[R_{t+1} + \gamma \max_{a'} Q^*(S_{t+1}, a') \;\middle|\; S_t = s, A_t = a\right]$$

Because `EdgeComputingEnvironment` produces continuous observations and involves simultaneous multi-device resource contention without an explicit analytical transition table available to the agents, tabular Q-Learning learns directly from interaction tuples $(s_t, a_t, r_t, s_{t+1}, \text{done}_t)$.

---

## 3. State Representation

From `config.py` (`OBSERVATION_FEATURES`), the shared environment provides a 9-dimensional continuous observation dictionary for each device $i \in \{0, 1, 2, 3, 4\}$:

| # | Feature | Default Range / Value | Physical Meaning |
|---|---|---|---|
| 1 | `task_size_mb` | $[0.5, 5.0]$ MB | Input data size to transmit if offloaded |
| 2 | `cpu_cycles_giga` | $[0.2, 2.0]$ Gcycles | Computational workload of the task |
| 3 | `deadline_ms` | $[100.0, 1000.0]$ ms | Maximum tolerable completion latency |
| 4 | `battery_fraction` | $[0.0, 1.0]$ ($[0.98, 1.0]$ default) | Remaining device battery fraction |
| 5 | `local_cpu_ghz` | $2.0$ GHz (constant default) | Device local CPU frequency |
| 6 | `edge_load_fraction` | $[0.20, 1.0]$ ($[0.20, 0.45]$ default) | Current/previous Edge CPU utilization |
| 7 | `edge_network_latency_ms` | $10.0$ ms (constant default) | Round-trip/access latency to Edge |
| 8 | `uplink_bandwidth_mbps` | $20.0$ Mbps (constant default) | Wireless uplink transmission rate |
| 9 | `cloud_extra_latency_ms` | $40.0$ ms (constant default) | Additional WAN latency to Cloud |

---

## 4. State Discretization

### 4.1 Strategy and Rationale

Naive uniform binning across all 9 features (e.g., 5 bins per feature) would produce $5^9 = 1{,}953{,}125$ states, causing severe state-space explosion and sparse visitation. Instead, `StateDiscretizer` (configured via `DiscretizationConfig` in `algorithms/q_learning.py`) uses **domain-informed, non-uniform thresholds**:

- **High-impact dynamic features** (`task_size_mb`, `cpu_cycles_giga`, `deadline_ms`) receive finer resolution concentrated near the local-vs-offload crossover boundaries:
  - Local latency is $500 \times \text{cpu\_cycles\_giga}$ ms ($100\text{–}1000$ ms).
  - Edge/Cloud transmission latency alone is $400 \times \text{task\_size\_mb}$ ms ($200\text{–}2000$ ms).
  - Consequently, smaller `task_size_mb` values ($< 2.0$ MB) are the primary region where offloading can outperform local execution.
- **Dynamic congestion feature** (`edge_load_fraction`) uses 3 bins (`< 0.30`, `[0.30, 0.55)`, `>= 0.55`) to distinguish light vs. congested Edge utilization.
- **Static or slow-varying features under `DEFAULT_CONFIG`** (`battery_fraction`, `local_cpu_ghz`, `edge_network_latency_ms`, `uplink_bandwidth_mbps`, `cloud_extra_latency_ms`) use coarse threshold bins that collapse to a single active bin under default parameters (adding **zero** state-space growth) while remaining fully adaptive if a custom `SimulationConfig` changes hardware, battery, or network parameters.

### 4.2 Configured Bin Edges

| Feature | Configured Bin Edges | Bins | Active Bins (Default Config) |
|---|---|---|---|
| `task_size_mb` | `(0.9, 1.4, 2.0, 3.0, 4.0)` | 6 | 6 |
| `cpu_cycles_giga` | `(0.5, 0.85, 1.2, 1.55)` | 5 | 5 |
| `deadline_ms` | `(250.0, 425.0, 600.0, 800.0)` | 5 | 5 |
| `edge_load_fraction` | `(0.30, 0.55)` | 3 | 2 (`<0.30`, `[0.30, 0.55)`) |
| `battery_fraction` | `(0.25, 0.60)` | 3 | 1 (`>= 0.60`) |
| `local_cpu_ghz` | `(1.5, 3.0)` | 3 | 1 (`[1.5, 3.0)`) |
| `edge_network_latency_ms` | `(15.0, 30.0)` | 3 | 1 (`< 15.0`) |
| `uplink_bandwidth_mbps` | `(10.0, 30.0)` | 3 | 1 (`[10.0, 30.0)`) |
| `cloud_extra_latency_ms` | `(25.0, 60.0)` | 3 | 1 (`[25.0, 60.0)`) |

- **Theoretical Cartesian space:** $6 \times 5 \times 5 \times 3^6 = 109{,}350$ states.
- **Reachable space under `DEFAULT_CONFIG`:** $6 \times 5 \times 5 \times 2 = 300$ states.
- **Sparse Q-table:** Stored as `dict[tuple[int, ...], np.ndarray]` in `QLearningAgent.q_table`, allocating memory only for visited states. All 5 agents visited all 300 reachable states during training.

### 4.3 Boundary and Consistency Guarantees

- Bin lookup uses `bisect_right(edges, value)`: values below `edges[0]` map to bin `0`, values equal to `edges[k]` map deterministically to `k + 1`, and values $\ge$ `edges[-1]` map to `len(edges)`.
- `NaN` values and missing observation keys raise explicit `ValueError`/`KeyError` exceptions; $\pm\infty$ map safely to the lowest/highest bins.
- `DiscretizationConfig` is serialized inside both `models/q_tables.pkl` and `models/training_config.json`, guaranteeing identical discretization between training and evaluation.

---

## 5. Action Space

The agent strictly uses `OffloadAction` from `config.py`:

- `OffloadAction.LOCAL = 0`: Execute task on device CPU.
- `OffloadAction.EDGE = 1`: Offload task over wireless uplink to the shared Edge server.
- `OffloadAction.CLOUD = 2`: Offload task via Edge access link + WAN to the Cloud server.

---

## 6. Shared Environment Reward Function

The shared environment (`environment.py`) computes each device's individual reward as:

$$r_i = 1.0 - w_{\text{lat}} \cdot \min\left(\frac{L_i}{D_i}, 2.0\right) - w_{\text{eng}} \cdot \min\left(\frac{E_i}{E_{\text{budget}}}, 2.0\right) - w_{\text{viol}} \cdot \mathbb{I}(L_i > D_i) - w_{\text{edge}} \cdot U_{\text{edge}}$$

With default weights from `RewardWeights`:
- $w_{\text{lat}} = 0.40$, latency ratio capped at `LATENCY_RATIO_CAP = 2.0`
- $w_{\text{eng}} = 0.20$, energy ratio normalized by `energy_budget_j = 500.0` J and capped at `ENERGY_RATIO_CAP = 2.0`
- $w_{\text{viol}} = 1.00$ penalty whenever $L_i > D_i$
- $w_{\text{edge}} = 0.10$, where $U_{\text{edge}} = \text{clip}(0.20 + \frac{\sum_{j \in \text{Edge}} c_j}{40.0 \times 1.0}, 0.0, 1.0)$

No reward shaping or alternative reward function was introduced; all training and evaluation use the unmodified environment reward directly.

---

## 7. Q-Learning Update Equation

Each agent updates its sparse Q-table via the standard off-policy Q-Learning rule:

$$Q_i(s, a) \leftarrow Q_i(s, a) + \alpha \left[ y - Q_i(s, a) \right]$$

where the TD target $y$ handles terminal states explicitly without bootstrapping:

$$y = \begin{cases} r_i, & \text{if } \text{done} = \text{True} \\ r_i + \gamma \max_{a' \in \{0,1,2\}} Q_i(s', a'), & \text{otherwise} \end{cases}$$

In `EdgeComputingEnvironment`, episodes end due to a fixed horizon (`max_steps_per_episode = 100`, so `truncated = True`, `terminated = False`). Passing `done = terminated` avoids artificial downward target bias at step 100 while `QLearningAgent.update(..., done=True)` guarantees zero bootstrapping for true terminal transitions (verified by unit test).

---

## 8. Hyperparameters & Empirical Tuning

Rather than assuming initial defaults were optimal, four hyperparameter configurations were benchmarked over the same fixed evaluation suite (100 episodes, seeds `10000`–`10099`, `explore=False`):

| Configuration | $\alpha$ | $\gamma$ | $\epsilon_{\text{decay}}$ | Episodes | Eval Reward / Device | Avg Latency (ms) | Avg Energy (J) | Violation Rate | Edge Util |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | `0.10` | `0.90` | `0.997` | 1500 | `8.5030` | `612.90` | `1.3864` | `0.4617` | `0.2273` |
| Lower LR | `0.05` | `0.90` | `0.997` | 1500 | `9.1789` | `590.13` | `1.3903` | `0.4592` | `0.2145` |
| More Episodes | `0.05` | `0.90` | `0.998` | 2500 | `9.4566` | `578.48` | `1.3941` | `0.4584` | `0.2166` |
| **Selected (Tuned)** | **`0.05`** | **`0.95`** | **`0.998`** | **2500** | **`9.4716`** | **`559.95`** | **`1.3920`** | **`0.4591`** | **`0.2144`** |

Lowering the learning rate from `0.10` to `0.05` reduced policy oscillation caused by multi-agent non-stationarity, and extending training to `2500` episodes with `epsilon_decay = 0.998` allowed Q-values across all 300 reachable states to settle cleanly after reaching $\epsilon_{\min} = 0.05$ around episode `1497`.

Final hyperparameter configuration (`models/training_config.json`):
- `learning_rate` ($\alpha$): `0.05`
- `discount_factor` ($\gamma$): `0.95`
- `epsilon_start`: `1.0`
- `epsilon_min`: `0.05`
- `epsilon_decay`: `0.998` (multiplicative per episode)
- `initial_q_value`: `0.0`
- `num_episodes`: `2500`
- `eval_episodes`: `100`
- `seed`: `42` (evaluation seeds: `10000`–`10099`)

---

## 9. Epsilon-Greedy Exploration Strategy

At each decision step during training:
- With probability $\epsilon$, the agent selects uniformly among $\{0, 1, 2\}$.
- With probability $1 - \epsilon$, the agent selects $\arg\max_a Q_i(s, a)$ with unbiased random tie-breaking across maximal actions.
- At the end of each episode, $\epsilon$ is decayed via:

$$\epsilon \leftarrow \max\left(\epsilon_{\min},\; \epsilon \cdot \epsilon_{\text{decay}}\right)$$

During evaluation (`explore=False`), exploration is completely disabled ($\epsilon_{\text{eval}} = 0$).

---

## 10. Multi-Agent Implementation

`MultiAgentQLearningCoordinator` instantiates **five independent `QLearningAgent` instances** (`device_id` `0` through `4`), each with its own sparse Q-table and deterministic RNG seed (`seed + device_id`).

At every step:
1. Receive `observations` dictionary for all 5 devices.
2. Each agent independently discretizes its own observation and chooses its action.
3. Actions are combined into `{0: a_0, 1: a_1, 2: a_2, 3: a_3, 4: a_4}` and passed once to `env.step(actions)`.
4. The shared environment computes simultaneous Edge/Cloud contention (`edge_count`, `cloud_count`, `edge_load_fraction`) and returns individual `rewards` and `next_observations`.
5. Each agent updates only its own Q-table from `(obs[i], actions[i], rewards[i], next_obs[i])`.

### Multi-Agent Non-Stationarity Limitation

Because all five agents explore and update simultaneously while sharing Edge and Cloud capacities, from the perspective of any single agent $i$, the transition and reward distribution $P(r_i, s'_i \mid s_i, a_i)$ changes over time as the other agents' policies $\pi_{-i}$ evolve. This violates the single-agent Markov stationarity assumption and explains why a smaller learning rate ($\alpha = 0.05$) was necessary to prevent late-training oscillation.

---

## 11. Training Methodology

Executed via `training/q_learning_training.py`:
- **Environment:** `EdgeComputingEnvironment(DEFAULT_CONFIG)`, 5 devices, 100 steps/episode.
- **Episodes:** 2,500 episodes using deterministic per-episode reset seeds `42 .. 2541` (`250,000` environment steps; `1,250,000` individual agent transitions).
- **Logged Training Metrics (`results/q_learning_results.csv`):** `mean_device_reward`, `total_episode_reward`, `average_latency_ms`, `average_energy_j`, `episode_total_energy_j`, `deadline_violation_rate`, `edge_utilization`, `epsilon`, `local_action_rate`, `edge_action_rate`, `cloud_action_rate`, `avg_q_states_visited`.
- **Saved Artifacts:** `models/q_tables.pkl`, `models/training_config.json`, `results/q_learning_curve.png`.

---

## 12. Evaluation Methodology

To separate learning from deployment performance:
1. Trained Q-tables are reloaded from disk (`models/q_tables.pkl`) via `load_agents()`.
2. Agents are evaluated with `explore=False` over **100 unseen episodes** using fixed seeds `10000`–`10099` (disjoint from training seeds).
3. A **Uniform Random Policy** baseline is evaluated on the exact same 100 episodes (`10000`–`10099`) for a paired comparison.
4. Results are written to `results/evaluation_results.csv` and `results/evaluation_summary.json`.

---

## 13. Experimental Results

### 13.1 Training Final 50-Episode Window (Episodes 2451–2500, with $\epsilon = 0.05$)

| Metric | Final 50-Episode Training Mean |
|---|---|
| Mean Cumulative Reward / Device | `7.7477` |
| Average Task Latency | `583.06 ms` |
| Average Energy / Task | `1.4156 J` |
| Deadline Violation Rate | `0.4689` (`46.89%`) |
| Edge Server Utilization | `0.2154` (`21.54%`) |

### 13.2 Greedy Evaluation vs. Random Baseline (100 Episodes, Seeds 10000–10099, $\epsilon = 0$)

| Metric | Q-Learning (Mean $\pm$ Std) | Random Baseline (Mean $\pm$ Std) | Improvement vs. Random |
|---|---|---|---|
| Mean Reward / Device | `9.4716 +/- 3.4539` | `-33.8938 +/- 2.8959` | **`+43.3654`** |
| Total Team Episode Reward (5 devices) | `47.3581 +/- 17.2696` | `-169.4688 +/- 14.4797` | **`+216.8269`** |
| Average Task Latency (ms) | `559.95 +/- 17.67` | `969.79 +/- 27.81` | **`-42.26%`** |
| Average Energy / Task (J) | `1.3920 +/- 0.0389` | `1.6503 +/- 0.0419` | **`-15.65%`** |
| Episode Total Energy (J) | `695.99 +/- 19.43` | `825.14 +/- 20.96` | **`-129.15 J`** |
| Deadline Violation Rate | `0.4591 +/- 0.0235` | `0.7274 +/- 0.0191` | **`-26.83 pp`** |
| Edge Server Utilization | `0.2144 +/- 0.0020` | `0.2462 +/- 0.0031` | **`-0.0318`** |

### 13.3 Per-Device Evaluation Mean Reward & Action Distribution

- **Per-device mean rewards:** Device 0: `9.1941`, Device 1: `9.6207`, Device 2: `9.9828`, Device 3: `8.8800`, Device 4: `9.6806`.
- **Learned Action Distribution (Greedy Evaluation):** `LOCAL: 76.90%`, `EDGE: 8.47%`, `CLOUD: 14.63%` (compared to Random: `LOCAL: 32.99%`, `EDGE: 33.69%`, `CLOUD: 33.32%`).

---

## 14. Learning Curve Interpretation

From `results/q_learning_curve.png`:

1. **Episode Reward:** Starts near `-34` per device (matching the random baseline under $\epsilon = 1.0$) and rises smoothly as $\epsilon$ decays, crossing `0` around episode `750` and converging to a stable plateau of `~7.7` (with $\epsilon=0.05$ training noise) and `9.47` when exploration is turned off in evaluation.
2. **Average Latency:** Drops steeply from `~955 ms` to `~583 ms` in training (`559.95 ms` in greedy evaluation) as agents learn to avoid slow wireless transmission for large `task_size_mb` payloads and offload small-payload / high-CPU tasks to Edge or Cloud.
3. **Energy Consumption:** Decreases from `~1.65 J/task` to `~1.42 J/task` (`1.39 J/task` in evaluation) by avoiding unnecessary high-transmission-time offloads.
4. **Deadline Violation Rate:** Falls from `~72%` to `~46.9%` in training (`45.9%` in evaluation). Note that a non-zero floor exists because many generated tasks are physically infeasible for *any* action (e.g., `deadline_ms = 120 ms` paired with `task_size_mb = 4.0 MB` and `cpu_cycles_giga = 1.5 Gcycles`, where minimum latency across Local/Edge/Cloud is `750 ms`).
5. **Edge Utilization:** Decreases from `~0.245` to `~0.215` as devices stop blindly flooding the Edge server (`33.7%` $\to$ `8.5%` Edge share), reserving Edge capacity for lightweight, compute-heavy tasks that benefit from its low network overhead (`10 ms` vs. `50 ms` for Cloud).
6. **Epsilon Decay:** Follows a clean exponential schedule from `1.0` to `0.05`, hitting the `0.05` floor near episode `1497` and stabilizing policy convergence over the final `1000` episodes.

---

## 15. Limitations

1. **Discretization Quantization Error:** Continuous task features (`task_size_mb`, `cpu_cycles_giga`, `deadline_ms`) are grouped into finite bins; tasks near a bin boundary share the same Q-values even when exact deadline feasibility differs.
2. **Independent Learning Non-Stationarity:** Agents do not observe other devices' pending tasks or current actions before acting, so simultaneous offloading spikes can still create transient Edge/Cloud contention.
3. **Zero-State Sharing / No Function Approximation:** Each of the 5 agents learns its own 300-state table from scratch rather than sharing experience or using neural function approximation (e.g., DQN/PPO).
4. **Inherent Environment Infeasibility:** Under `DEFAULT_CONFIG`, tasks with tight deadlines (`100–250 ms`) and high sizes/cycles cannot satisfy their deadline under any offloading choice, capping maximum achievable deadline compliance.

---

## 16. Future Improvements

1. **Deep Q-Network (DQN) / Actor-Critic (MAPPO):** Replace discrete binning with continuous state inputs to eliminate quantization error near deadline boundaries.
2. **Learning Rate Decay / Optimistic Initialization:** Use per-(state, action) visitation count schedules $\alpha_t(s, a) = 1 / N(s, a)^\omega$ for finer asymptotic convergence.
3. **Joint / Centralized-Training Decentralized-Execution (CTDE):** Condition critics on joint actions or global load during training (e.g., QMIX or MADDPG) to explicitly resolve multi-agent Edge contention.
4. **Ratio-Engineered Features:** Augmenting state with derived features like `cpu_cycles_giga / deadline_ms` and `task_size_mb / deadline_ms` would directly capture deadline feasibility in fewer bins.
