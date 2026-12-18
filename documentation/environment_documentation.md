# Environment Documentation

## 1. Purpose
The environment simulates multiple task-generating devices that choose where to execute each task: Local Device, a shared Edge Server, or Cloud Server. It returns per-device observations and rewards, and step-level performance metrics.

This is a simplified software simulation, not a physical testbed or a calibrated model of a specific deployment.

## 2. Components
- **Devices:** generate tasks and maintain a battery state.
- **Tasks:** input size, CPU demand, and deadline.
- **Local:** executes using device CPU.
- **Edge:** receives offloaded tasks and shares modeled CPU capacity among devices choosing Edge in the same step.
- **Cloud:** includes uplink, configured extra Cloud delay, and shared modeled Cloud capacity.
- **Reward:** combines latency, device-side energy, deadline misses, and the modeled Edge CPU utilization.

## 3. Observation/state space
Each device receives these nine numeric features in this exact order:

| Feature | Unit | Description |
|---|---|---|
| `task_size_mb` | MB | Input data size |
| `cpu_cycles_giga` | Giga-cycles | Required CPU work |
| `deadline_ms` | ms | Task deadline |
| `battery_fraction` | 0–1 | Remaining battery / capacity |
| `local_cpu_ghz` | GHz | Device CPU frequency |
| `edge_load_fraction` | 0–1 | Simplified current Edge load indicator |
| `edge_network_latency_ms` | ms | Device-to-Edge network latency |
| `uplink_bandwidth_mbps` | Mbps | Uplink bandwidth |
| `cloud_extra_latency_ms` | ms | Additional Cloud/backhaul latency |

The canonical order is `OBSERVATION_FEATURES` in `environment/config.py`. All team members should use the same order. `edge_load_fraction` is the previous step's modeled Edge utilization and is included in the next observation.

## 4. Action space
| ID | Enum | Meaning |
|---:|---|---|
| 0 | `OffloadAction.LOCAL` | Execute locally |
| 1 | `OffloadAction.EDGE` | Offload to shared Edge |
| 2 | `OffloadAction.CLOUD` | Offload to Cloud |

`step()` requires one valid action for every device ID.

## 5. Task generation
Tasks are sampled uniformly from the configured ranges:
- Size: 0.5–5.0 MB
- CPU demand: 0.2–2.0 Giga-cycles
- Deadline: 150–1200 ms

These are configurable simulation assumptions, not measurements from real devices.

## 6. Latency calculations
All outputs are milliseconds.

**Local**
```text
local_latency_ms = 1000 * cpu_cycles_giga / local_cpu_ghz
```

**Uplink transmission**
```text
transmission_ms = 8000 * task_size_mb / uplink_bandwidth_mbps
```
The factor 8000 converts MB to megabits and seconds to milliseconds.

**Edge**
```text
edge_execution_ms = 1000 * cpu_cycles_giga /
                    (edge_cpu_capacity / number_of_edge_tasks)
edge_latency_ms = transmission_ms + edge_network_latency_ms +
                  edge_execution_ms
```

**Cloud**
```text
cloud_execution_ms = 1000 * cpu_cycles_giga /
                     (cloud_cpu_capacity / number_of_cloud_tasks)
cloud_latency_ms = transmission_ms + edge_network_latency_ms +
                   cloud_extra_latency_ms + cloud_execution_ms
```
The model divides nominal capacity equally among tasks selecting the same destination in the simultaneous step.

## 7. Energy calculations
This version estimates **device-side energy**.

**Local**
```text
local_energy_j = local_power_w * (local_latency_ms / 1000)
```

**Edge or Cloud**
```text
offload_energy_j = radio_power_w * (transmission_ms / 1000)
```
Offloading energy includes device radio transmission only; it excludes energy consumed by Edge/Cloud data centers. Battery is reduced by modeled device-side energy and cannot fall below zero.

## 8. Reward function
Higher reward is better.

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
Weights and caps are defined in `environment/config.py`. This definition is final for Phase 3; the Q-Learning and DQN checkpoints in this repository were trained on it.

## 9. API

**Reset**
```python
observations, info = env.reset(seed=42)
```
Resets step count, Edge load indicator, and battery; generates one task per device.

**Step**
```python
observations, rewards, terminated, truncated, info = env.step(actions)
```
- `actions`: `{device_id: action_id}` for all devices.
- `observations`: next task observations.
- `rewards`: reward per device for the task just processed.
- `terminated`: currently always `False`; no natural terminal condition is defined.
- `truncated`: true when `max_steps_per_episode` is reached.
- `info["per_device"]`: action, latency, energy, deadline status, Edge load indicator, and reward.
- `info["metrics"]`: average latency, total/average device-side energy, deadline violation rate, Edge load indicator, and Edge task count.

## 10. Metrics and Edge CPU utilization

`average_latency_ms` is the mean of device task latencies for the current step. Energy metrics are device-side estimates. `deadline_violation_rate` is the fraction of tasks that missed their deadlines.

`edge_utilization` is a modeled average CPU-utilization fraction over a fixed measurement window. The default window is one second and is configurable as `EdgeConfig.measurement_window_s`.

```text
window_cpu_capacity_gcycles =
    edge_cpu_capacity_gcycles_per_s * measurement_window_s

workload_utilization =
    sum(cpu_cycles_giga for tasks assigned to Edge) /
    window_cpu_capacity_gcycles

edge_utilization =
    min(max_load_fraction,
        initial_background_utilization + workload_utilization)
```

The units are consistent: Giga-cycles divided by (Giga-cycles/second × seconds) gives a dimensionless utilization fraction. The initial utilization represents assumed background Edge workloads not generated by the simulated devices. The result is bounded between the configured initial load and maximum capacity (default 1.0, or 100%). If offered work exceeds the available CPU work in the measurement window, utilization saturates at 100%; this metric does not separately report queue length or backlog.

This is a transparent simulation estimate, not a measurement from a physical Edge server. The latency model independently shares nominal Edge CPU capacity equally among tasks assigned to Edge in the same step.

## 11. Configuration
`environment/config.py` defines default device count (5), maximum episode steps (100), random seed (42), device/Edge/Cloud/task parameters, action IDs, observation order, reward weights, and ratio caps.

Import these definitions rather than duplicating constants in other modules.

## 12. Tests
Run from the project root:
```bash
python -m unittest environment.environment_tests -v
```
Tests cover reset, observation count/order and finite values, seeded reproducibility, reward/metric output, invalid/missing actions, Edge competition, truncation, and battery reduction.

## 13. Assumptions and limitations
1. Every device generates one task per step.
2. Actions are applied simultaneously.
3. Edge and Cloud capacity are shared equally among tasks choosing the same destination in that step.
4. Task attributes are sampled independently from uniform configured ranges.
5. Offloading energy represents device radio energy only.
6. Edge utilization is a model-based estimate over a configured fixed measurement window, with an assumed background load; it is not a physical-server measurement and does not model queue backlog.
7. `terminated` remains false; episodes end via `truncated`.
8. Results in `results/environment_results.md` are one-step sample results for seed 42, not multi-episode averages.

## 11. Phase 3 calibration (final configuration)
The Phase 2 defaults made the task unlearnable: with 20 Mbps uplink and up to 5 MB tasks only ~55% of tasks could meet their deadline under *any* action, Edge/Cloud were almost never best, and the battery (15 kJ) lost ~1% per episode so `battery_fraction` carried no information. The final values are:

| Parameter | Phase 2 | Phase 3 | Why |
|---|---:|---:|---|
| `uplink_bandwidth_mbps` | 20 | 80 | Offloading must be able to meet deadlines |
| Deadline range (ms) | 100–1000 | 150–1200 | Fewer physically impossible tasks |
| `battery_capacity_j` | 15000 | 200 | Battery visibly drains within an episode |
| `energy_budget_j` | 500 | 3 | Energy term of the reward becomes non-negligible |
| `low_battery_energy_multiplier` | – | 2.0 | Makes `battery_fraction` relevant to the decision |

Check (unit test `test_most_tasks_are_feasible_and_no_action_always_wins`): ~86% of tasks can meet the deadline with at least one action, and Local, Edge and Cloud are each the fastest feasible option for 20–35% of tasks. The remaining ~14% are infeasible for every action, so a violation-rate floor exists by construction.
