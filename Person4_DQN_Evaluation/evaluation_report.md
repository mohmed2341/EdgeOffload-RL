
# Performance Evaluation Report: Multi-Agent Q-Learning vs. Deep Q-Network (DQN)

**Project:** Intelligent Task Offloading in Edge Computing Using Multi-Agent Reinforcement Learning  
**Component:** Person 4 - DQN & Performance Evaluation  
**Author:** Omnya Ayman

---

## 1. Introduction

Edge Computing enables resource-constrained IoT and mobile devices to offload compute-intensive tasks to a nearby Edge server or a remote Cloud server. Each offloading decision involves a trade-off among execution latency, device energy consumption, task deadline satisfaction, and shared Edge server congestion.

This report documents the implementation, training, and empirical evaluation of a **Multi-Agent Deep Q-Network (DQN)** (`dqn.py`, `dqn_training.py`, `evaluation.py`) and compares it against the existing **Multi-Agent Tabular Q-Learning** baseline (`Q_learning/algorithms/q_learning.py`) inside the shared `EdgeComputingEnvironment`.

---

## 2. DQN Architecture

Implemented in `dqn.py` (`DQNNetwork`), each of the five device agents uses a feed-forward neural network mapping the 9-dimensional continuous observation vector to 3 action Q-values:

- **Input Layer (9 features):** `task_size_mb`, `cpu_cycles_giga`, `deadline_ms`, `battery_fraction`, `local_cpu_ghz`, `edge_load_fraction`, `edge_network_latency_ms`, `uplink_bandwidth_mbps`, `cloud_extra_latency_ms`.
- **Feature Scaling:** Element-wise division by domain-informed scale factors (`(5.0, 2.0, 1000.0, 1.0, 4.0, 1.0, 50.0, 50.0, 100.0)`) via a registered PyTorch buffer so features spanning different orders of magnitude contribute balanced gradients.
- **Hidden Layers:** Two fully connected layers of `128` neurons each with `ReLU` activations (`kaiming_uniform_` weight initialization, zero biases).
- **Output Layer (3 Q-values):** Linear layer (`xavier_uniform_` initialization) predicting `[Q(Local), Q(Edge), Q(Cloud)]`.
- **Device Support:** Automatic selection of CUDA GPU when available, with CPU execution fallback.

---

## 3. Experience Replay Explanation

Sequential transitions $(s_t, a_t, r_t, s_{t+1}, \text{done}_t)$ generated during an episode are temporally correlated. To break this correlation and improve sample efficiency, `ReplayBuffer` (`dqn.py`) stores up to `10,000` transitions in a fixed-capacity ring buffer and samples uniform random mini-batches of size `64` as PyTorch tensors. Sampling is blocked until at least `64` experiences have been collected.

---

## 4. Target Network Explanation

Computing Bellman targets from the same network being updated creates a moving-target instability. Each `DQNPolicy` maintains:

- An **Online Network** ($\theta$) updated by Adam gradient descent.
- A **Target Network** ($\theta^-$) initialized with identical weights, kept in evaluation mode, and synchronized to $\theta$ every `100` training updates.

For each mini-batch sample, the Bellman target is:

$$y = \begin{cases} r & \text{if } \text{done} = \text{True} \\ r + \gamma \max_{a'} Q_{\text{target}}(s', a'; \theta^-) & \text{if } \text{done} = \text{False} \end{cases}$$

with discount factor $\gamma = 0.95$, Smooth L1 (Huber) loss, and gradient norm clipping (`max_norm = 10.0`).

---

## 5. Epsilon-Greedy Strategy

During training, each independent agent selects a random valid action in $\{0, 1, 2\}$ with probability $\varepsilon$, and the greedy action $\arg\max_a Q_{\text{online}}(s, a; \theta)$ with probability $1 - \varepsilon$. Epsilon starts at `1.0`, decays multiplicatively by `0.998` after each episode, and floors at `0.05` (reaching `0.05` around episode 1497). During evaluation (`explore=False`), $\varepsilon$-exploration is disabled.

---

## 6. Training Configuration

From `models/dqn_training_config.json`:

| Parameter | Value |
|---|---|
| Number of Agents | 5 independent DQN agents (`0..4`) |
| Training Episodes | 2,500 (100 steps/episode) |
| Hidden Layers | `(128, 128)` with `ReLU` |
| Learning Rate | `0.001` (Adam) |
| Discount Factor ($\gamma$) | `0.95` |
| Loss Function | Smooth L1 (`smooth_l1`) |
| Gradient Clipping | `10.0` |
| Replay Buffer Capacity | `10,000` |
| Mini-Batch Size | `64` |
| Training Update Cadence | Every `5` steps (`train_every_n_steps = 5`) |
| Target Network Sync | Every `100` training updates |
| Epsilon Schedule | `1.0 -> 0.05` (decay `0.998` per episode) |
| Random Seed | `42` (agent seeds `42..46`) |

---

## 7. Evaluation Methodology

Three complementary evaluation methods are implemented in `evaluation.py`:

1. **Multi-metric performance evaluation.** Each trained system is run greedily (`explore=False`, no learning) for `100` episodes of `100` steps with `5` devices and the metrics are taken from `info["metrics"]`: cumulative reward, latency, device energy, deadline-violation rate and Edge utilization.
2. **Baseline comparison.** The same episodes are replayed with five non-learning policies: Random, All-Local, All-Edge, All-Cloud and a rule-based *Greedy-Latency* policy (picks the action with the lowest estimated contention-free latency). This shows whether learning adds value at all.
3. **Paired statistical tests.** Because Q-Learning and DQN are evaluated on identical seeds, per-episode differences are tested with a paired t-test and a Wilcoxon signed-rank test, and the effect size is reported (paired Cohen's d).

**Fairness / no leakage.** Both algorithms share the same environment configuration and the same evaluation seeds `10000..10099`. Training used seeds `42..2541`, so no evaluation episode was seen during training. The checkpoints are `Q_learning/models/q_tables.pkl` and `models/dqn_agents.pt`, both trained on the final (Phase 3) environment.

---

## 8. Results

### 8.1 Q-Learning vs. DQN

| Metric | Q-Learning | DQN |
|---|---:|---:|
| Average cumulative reward (5 devices) | 263.52 | 260.49 |
| Average latency (ms) | 330.9 | 335.3 |
| Average energy per device (J) | 0.467 | 0.441 |
| Deadline violation rate | 16.06% | 15.99% |
| Edge utilization | 22.60% | 28.76% |
| Action share Local / Edge / Cloud | 17.9% / 22.3% / 59.8% | 16.9% / 60.0% / 23.1% |

### 8.2 All policies

| Policy | Avg reward | Latency (ms) | Energy (J) | Violation rate |
|---|---:|---:|---:|---:|
| Random | 168.90 | 415.8 | 0.821 | 25.5% |
| All-Local | 9.06 | 549.0 | 1.647 | 38.2% |
| All-Edge | 176.81 | 422.6 | 0.413 | 26.2% |
| All-Cloud | 218.54 | 380.2 | 0.413 | 22.0% |
| Greedy-Latency (rule-based) | 260.04 | 322.8 | 0.461 | 16.6% |
| **Q-Learning** | 263.52 | 330.9 | 0.467 | 16.1% |
| **DQN** | 260.49 | 335.3 | 0.441 | 16.0% |

Figures: `performance_comparison.png` (Q-Learning vs DQN) and `results/baseline_comparison.png` (all policies).

### 8.3 Statistical significance (DQN minus Q-Learning, paired over 100 seeds)

| Metric | Mean difference | t-test p | Wilcoxon p | Cohen's d | Significant (both p<0.05) |
|---|---:|---:|---:|---:|---|
| average cumulative reward | -3.0344 | 1.02e-12 | 1.25e-10 | -0.82 | yes |
| average latency ms | +4.4087 | 1.34e-17 | 1.06e-13 | +1.04 | yes |
| average energy j | -0.0262 | 1.13e-46 | 3.90e-18 | -2.64 | yes |
| deadline violation rate | -0.0007 | 2.52e-01 | 2.75e-01 | -0.12 | no |

---

## 9. Comparison Tables

See sections 8.1 to 8.3; the learning curves are in `results/dqn_learning_curve.png` and `Q_learning/results/q_learning_curve.png`.

---

## 10. Performance Graph Interpretation

- Both learned systems clearly separate from Random, All-Local, All-Edge and All-Cloud (see `results/baseline_comparison.png`): their reward is about 1.5x the random policy and their violation rate falls from about 25% to about 16%.
- All-Local is by far the worst policy in the Phase 3 environment (violation rate about 38%); Local execution is only attractive for small CPU demands.
- The two algorithms reach almost identical aggregate numbers but use *different strategies* (section 11).

---

## 11. Discussion of Results

**Learning works.** Both algorithms learned a policy that is far better than any fixed or random policy, and about as good as the strong hand-crafted Greedy-Latency rule (Q-Learning +3.5 reward relative to it, DQN +0.4). The violation rate of about 16% is close to the floor set by the environment: roughly 14% of generated tasks cannot meet their deadline with any action.

**Q-Learning is slightly but significantly better in reward.** The mean reward difference is -3.03 for DQN (about 1.2% of the reward), with p < 1e-9 in both tests and a paired effect size of d = -0.82. It is statistically reliable but practically small. Q-Learning is also about 4 ms faster per task, whereas DQN uses about 6% less device energy. The deadline-violation rates are not significantly different.

**Different strategies.** Q-Learning sends most tasks to the Cloud (60%), which is contention-free; DQN prefers the Edge (60%), which is lower-latency when the Edge is not congested but more exposed to contention (Edge utilization 28.8% vs 22.6%). DQN's Edge preference is consistent with its lower energy (short radio transmissions) and slightly higher latency under contention.

**Why tabular Q-Learning is competitive.** Only three task features vary continuously (size, CPU demand, deadline) plus Edge load and battery; the other four features are constants in this simulation, so a coarse discretization captures most of the useful information and the DQN's advantage (smooth generalization over continuous inputs) has little room to show.

---

## 12. Advantages and Limitations

| | Q-Learning | DQN |
|---|---|---|
| Advantages | Fast to train (about 45 s for 2,500 episodes), transparent table, best reward here | Handles continuous state without hand-chosen bins, lower energy, scales to richer states |
| Limitations | Depends on manually chosen bins; state space grows quickly with more varying features | Slower (about 6 min), needs replay buffer and target network, less interpretable (needs SHAP/LIME) |

General limitations: a simplified simulator (device-side energy only, no queueing), independent learners (no explicit communication), one training run (one seed) per algorithm, and evaluation on the same simulator used for training.

---

## 13. Conclusion

Both Multi-Agent Q-Learning and Multi-Agent DQN learn effective Local/Edge/Cloud offloading policies in the shared Edge environment: they beat all non-learning baselines on reward, latency and deadline violations and match a strong rule-based heuristic. Q-Learning obtains a slightly higher reward (+3.0, about 1.2%, significant), DQN a lower energy use, and neither is better on deadline violations. The practical choice depends on whether reward/simplicity (Q-Learning) or energy/scalability (DQN) matters more.
